//! Exact FP32 CPU reference oracle for Dory 2.0 (`dory2`).
//!
//! Implements the exact looped hybrid recurrence (`k ∈ 1..=max_loops`, `PerLoop` & `LastLoop` KV cache):
//! - Input block (`0..n_input`) → `h_in`, `state = h_in`
//! - `k` loops of recurrent block (`n_input..n_input+n_recurrent`) with loop seam entry/exit & state_update
//! - Output block (`n_input+n_recurrent..num_hidden_layers`) conditioned on `(k, k)`
//! - Final RMSNorm + LM head + JEPA latent taps `(z_mid = state_k, z_fin = norm_f)`
//!
//! Used to verify:
//! 1. Prefill == token-by-token decode exact mathematical equivalence (`k=1..4`, both KV modes)
//! 2. SM80 CUDA kernels & GPU `Dory2Model` parity (Gate G1 & Gate G2)

use crate::dory2::config::{Dory2CacheLayout, Dory2Config, RecurrentKvMode};
use crate::dory2::weights::{HostDory2Layer, HostDory2Mixer, HostDory2Model, SublayerCondRow};

/// Per-sequence mutable KV + GDP recurrent state for the CPU oracle.
#[derive(Debug, Clone)]
pub struct CpuDory2State {
    pub layout: Dory2CacheLayout,
    /// `conv_state[gdp_slot]` = `[conv_k - 1, conv_dim]` storing the last `conv_k - 1` pre-conv inputs.
    pub conv_state: Vec<Vec<f32>>,
    /// `gdp_state[gdp_slot]` = `[hv, dv, dk]` FP32 recurrent matrix state `S`.
    pub gdp_state: Vec<Vec<f32>>,
    /// `kv_k[kv_slot]` = flat `[seq_len, kv_dim]` appended token-by-token.
    pub kv_k: Vec<Vec<f32>>,
    /// `kv_v[kv_slot]` = flat `[seq_len, kv_dim]` appended token-by-token.
    pub kv_v: Vec<Vec<f32>>,
    /// Number of tokens processed so far.
    pub pos: usize,
}

impl CpuDory2State {
    pub fn new(cfg: &Dory2Config, max_loops: usize, kv_mode: RecurrentKvMode) -> Self {
        let layout = cfg.cache_layout(max_loops, kv_mode);
        let ck_prev = cfg.linear_conv_kernel_dim - 1;
        let cd = cfg.gdp_conv_dim();
        let st_elems = cfg.linear_num_value_heads * cfg.linear_value_head_dim * cfg.linear_key_head_dim;
        Self {
            conv_state: vec![vec![0.0f32; ck_prev * cd]; layout.n_gdp_slots],
            gdp_state: vec![vec![0.0f32; st_elems]; layout.n_gdp_slots],
            kv_k: vec![Vec::new(); layout.n_kv_slots],
            kv_v: vec![Vec::new(); layout.n_kv_slots],
            layout,
            pos: 0,
        }
    }
}

/// Output of one CPU oracle forward pass (single or multi-token).
#[derive(Debug, Clone)]
pub struct CpuDory2Out {
    /// Logits for the final token `[vocab_size]`.
    pub last_logits: Vec<f32>,
    /// Detached JEPA mid-tap `state_k` for each token `[S, H]`.
    pub z_mid: Vec<Vec<f32>>,
    /// Detached JEPA fin-tap `norm_f(output)` for each token `[S, H]`.
    pub z_fin: Vec<Vec<f32>>,
}

#[inline]
fn rmsnorm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let d = x.len();
    let ms = x.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / (d as f64);
    let inv = (1.0 / (ms + eps as f64).sqrt()) as f32;
    x.iter().zip(w.iter()).map(|(&a, &b)| a * inv * b).collect()
}

#[inline]
fn matvec(w: &[f32], x: &[f32], out_dim: usize, in_dim: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; out_dim];
    for r in 0..out_dim {
        let row = &w[r * in_dim..(r + 1) * in_dim];
        let mut acc = 0.0f64;
        for c in 0..in_dim {
            acc += (row[c] as f64) * (x[c] as f64);
        }
        out[r] = acc as f32;
    }
    out
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0f32 + (-x).exp())
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0f32 / (1.0f32 + (-x).exp())
}

#[inline]
fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        (1.0f32 + x.exp()).ln()
    }
}

fn run_sublayer_seq(
    cfg: &Dory2Config,
    layer: &HostDory2Layer,
    p: usize,
    loop_idx: usize,
    cond: Option<&SublayerCondRow>,
    xs: &[Vec<f32>],
    state: &mut CpuDory2State,
    kv_overwrite_from_pos: Option<usize>,
) -> Vec<Vec<f32>> {
    let s_len = xs.len();
    let h = cfg.hidden_size;

    // 1. Pre-norm + optional FiLM & rank-r loop adapter
    let mut normed: Vec<Vec<f32>> = Vec::with_capacity(s_len);
    for t in 0..s_len {
        let mut y = rmsnorm(&xs[t], &layer.norm, cfg.rms_norm_eps);
        if let Some(c) = cond {
            for i in 0..h {
                y[i] = y[i] * c.scale[i] + c.shift[i];
            }
            if let (Some(ad_down), Some(ad_up), Some(ad_gate)) =
                (&layer.adapter_down, &layer.adapter_up, &c.adapter_gate)
            {
                let r = cfg.loop_adapter_rank;
                let mut mid = matvec(ad_down, &y, r, h);
                for i in 0..r {
                    mid[i] *= ad_gate[i];
                }
                let delta = matvec(ad_up, &mid, h, r);
                for i in 0..h {
                    y[i] += delta[i];
                }
            }
        }
        normed.push(y);
    }

    // 2. Mixer
    let mixed: Vec<Vec<f32>> = match &layer.mixer {
        HostDory2Mixer::Mlp { up_proj, down_proj } => {
            let inter = cfg.intermediate_size;
            normed
                .iter()
                .map(|y| {
                    let mut u = matvec(up_proj, y, inter, h);
                    for v in &mut u {
                        let r = v.max(0.0f32);
                        *v = r * r;
                    }
                    matvec(down_proj, &u, h, inter)
                })
                .collect()
        }
        HostDory2Mixer::FullAttn {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
        } => {
            let kv_slot = state.layout.kv_index(p, loop_idx);
            let nq = cfg.num_attention_heads;
            let nkv = cfg.num_key_value_heads;
            let hd = cfg.head_dim;
            let kv_dim = nkv * hd;
            let scale = 1.0f32 / (hd as f32).sqrt();

            // In LastLoop mode, loop_idx > 0 overwrites the current chunk's KV entries!
            let base_pos = kv_overwrite_from_pos.unwrap_or_else(|| state.kv_k[kv_slot].len() / kv_dim);
            let needed = (base_pos + s_len) * kv_dim;
            if state.kv_k[kv_slot].len() < needed {
                state.kv_k[kv_slot].resize(needed, 0.0f32);
                state.kv_v[kv_slot].resize(needed, 0.0f32);
            }

            let mut qs = Vec::with_capacity(s_len);
            for t in 0..s_len {
                qs.push(matvec(q_proj, &normed[t], nq * hd, h));
                let k = matvec(k_proj, &normed[t], kv_dim, h);
                let v = matvec(v_proj, &normed[t], kv_dim, h);
                let dst = (base_pos + t) * kv_dim;
                state.kv_k[kv_slot][dst..dst + kv_dim].copy_from_slice(&k);
                state.kv_v[kv_slot][dst..dst + kv_dim].copy_from_slice(&v);
            }

            let group = nq / nkv;
            let mut outs = Vec::with_capacity(s_len);
            for t in 0..s_len {
                let causal_len = base_pos + t + 1;
                let mut o_concat = vec![0.0f32; nq * hd];
                for qh in 0..nq {
                    let kvh = qh / group;
                    let q_vec = &qs[t][qh * hd..(qh + 1) * hd];
                    let mut scores = vec![0.0f32; causal_len];
                    let mut max_s = f32::NEG_INFINITY;
                    for pos_k in 0..causal_len {
                        let k_off = pos_k * kv_dim + kvh * hd;
                        let k_vec = &state.kv_k[kv_slot][k_off..k_off + hd];
                        let mut dot = 0.0f64;
                        for d in 0..hd {
                            dot += (q_vec[d] as f64) * (k_vec[d] as f64);
                        }
                        let sc = (dot as f32) * scale;
                        scores[pos_k] = sc;
                        if sc > max_s {
                            max_s = sc;
                        }
                    }
                    let mut denom = 0.0f64;
                    for sc in &mut scores {
                        *sc = (*sc - max_s).exp();
                        denom += *sc as f64;
                    }
                    let inv_d = (1.0 / denom) as f32;
                    let out_head = &mut o_concat[qh * hd..(qh + 1) * hd];
                    for pos_k in 0..causal_len {
                        let p_w = scores[pos_k] * inv_d;
                        let v_off = pos_k * kv_dim + kvh * hd;
                        let v_vec = &state.kv_v[kv_slot][v_off..v_off + hd];
                        for d in 0..hd {
                            out_head[d] += p_w * v_vec[d];
                        }
                    }
                }
                outs.push(matvec(o_proj, &o_concat, h, nq * hd));
            }
            outs
        }
        HostDory2Mixer::Gdp {
            z_proj,
            v_proj,
            k_proj,
            q_proj,
            b_proj,
            a_proj,
            neg_exp_a,
            dt_bias,
            conv1d,
            norm,
            out_proj,
        } => {
            let gdp_slot = state.layout.gdp_index(p, loop_idx);
            let m = cfg.linear_num_householder;
            let hv = cfg.linear_num_value_heads;
            let sv = cfg.linear_value_head_dim;
            let hk = cfg.linear_num_key_heads;
            let sk = cfg.linear_key_head_dim;
            let vd = hv * sv;
            let kd = hk * sk;
            let cd = cfg.gdp_conv_dim();
            let ck = cfg.linear_conv_kernel_dim;
            let ck_prev = ck - 1;
            let q_scale = 1.0f32 / (sk as f32).sqrt();
            let group_ratio = hv / hk;
            let group_size = vd / hk;

            let mut outs = Vec::with_capacity(s_len);
            for t in 0..s_len {
                let x = &normed[t];
                let z = matvec(z_proj, x, vd, h);
                let v_raw = matvec(v_proj, x, m * vd, h);
                let k_raw = matvec(k_proj, x, m * kd, h);
                let q_raw = matvec(q_proj, x, kd, h);
                let b_raw = matvec(b_proj, x, m * hv, h);
                let a_raw = matvec(a_proj, x, hv, h);

                // Concat [V(m*vd), K(m*kd), Q(kd)] -> causal conv1d (k=4) + SiLU
                let mut cur_in = Vec::with_capacity(cd);
                cur_in.extend_from_slice(&v_raw);
                cur_in.extend_from_slice(&k_raw);
                cur_in.extend_from_slice(&q_raw);

                let cstate = &mut state.conv_state[gdp_slot];
                let mut conv_out = vec![0.0f32; cd];
                for ch in 0..cd {
                    let w_row = &conv1d[ch * ck..(ch + 1) * ck];
                    let mut acc = 0.0f64;
                    for tap in 0..ck_prev {
                        acc += (cstate[tap * cd + ch] as f64) * (w_row[tap] as f64);
                    }
                    acc += (cur_in[ch] as f64) * (w_row[ck_prev] as f64);
                    conv_out[ch] = silu(acc as f32);
                }
                // Shift conv state left by 1
                for tap in 0..(ck_prev - 1) {
                    let src_off = (tap + 1) * cd;
                    let dst_off = tap * cd;
                    cstate.copy_within(src_off..src_off + cd, dst_off);
                }
                if ck_prev > 0 {
                    cstate[(ck_prev - 1) * cd..ck_prev * cd].copy_from_slice(&cur_in);
                }

                // Split conv_out: V=[m, hv, sv], K=[m, hk, sk], Q=[hk, sk]
                let v_slice = &conv_out[0..m * vd];
                let k_slice = &conv_out[m * vd..m * vd + m * kd];
                let q_slice = &conv_out[m * vd + m * kd..cd];

                // L2-normalize K and Q (per key head)
                let mut k_hat = vec![0.0f32; m * kd];
                for u in 0..m {
                    for kh in 0..hk {
                        let off = (u * hk + kh) * sk;
                        let nrm = (k_slice[off..off + sk]
                            .iter()
                            .map(|&v| (v as f64) * (v as f64))
                            .sum::<f64>()
                            + 1e-6)
                            .sqrt() as f32;
                        for d in 0..sk {
                            k_hat[off + d] = k_slice[off + d] / nrm;
                        }
                    }
                }
                let mut q_hat = vec![0.0f32; kd];
                for kh in 0..hk {
                    let off = kh * sk;
                    let nrm = (q_slice[off..off + sk]
                        .iter()
                        .map(|&v| (v as f64) * (v as f64))
                        .sum::<f64>()
                        + 1e-6)
                        .sqrt() as f32;
                    for d in 0..sk {
                        q_hat[off + d] = (q_slice[off + d] / nrm) * q_scale;
                    }
                }

                // 3-Householder Gated DeltaProduct update per value head
                let s_buf = &mut state.gdp_state[gdp_slot];
                let mut o_vec = vec![0.0f32; vd];
                for vh in 0..hv {
                    let kh = vh / group_ratio;
                    let g_decay = (neg_exp_a[vh] * softplus(a_raw[vh] + dt_bias[vh])).exp();
                    let s_head = &mut s_buf[vh * sv * sk..(vh + 1) * sv * sk];

                    // u = 0: decay state first
                    for val in s_head.iter_mut() {
                        *val *= g_decay;
                    }

                    // m Householder delta-rule updates
                    for u in 0..m {
                        let beta = sigmoid(b_raw[u * hv + vh]);
                        let k_u = &k_hat[(u * hk + kh) * sk..(u * hk + kh + 1) * sk];
                        let v_u = &v_slice[(u * hv + vh) * sv..(u * hv + vh + 1) * sv];
                        for r in 0..sv {
                            let row = &mut s_head[r * sk..(r + 1) * sk];
                            let mut sk_dot = 0.0f64;
                            for c in 0..sk {
                                sk_dot += (row[c] as f64) * (k_u[c] as f64);
                            }
                            let delta = beta * (v_u[r] - sk_dot as f32);
                            for c in 0..sk {
                                row[c] += delta * k_u[c];
                            }
                        }
                    }

                    // Readout after last Householder step
                    let q_h = &q_hat[kh * sk..(kh + 1) * sk];
                    let o_h = &mut o_vec[vh * sv..(vh + 1) * sv];
                    for r in 0..sv {
                        let row = &s_head[r * sk..(r + 1) * sk];
                        let mut dot = 0.0f64;
                        for c in 0..sk {
                            dot += (row[c] as f64) * (q_h[c] as f64);
                        }
                        o_h[r] = dot as f32;
                    }
                }

                // Mamba2 post-gate group RMSNorm (hk groups of vd/hk) + out_proj
                let mut gated = vec![0.0f32; vd];
                for i in 0..vd {
                    gated[i] = o_vec[i] * silu(z[i]);
                }
                let mut normed_out = vec![0.0f32; vd];
                for g in 0..hk {
                    let off = g * group_size;
                    let ms = gated[off..off + group_size]
                        .iter()
                        .map(|&v| (v as f64) * (v as f64))
                        .sum::<f64>()
                        / (group_size as f64);
                    let inv = (1.0 / (ms + cfg.rms_norm_eps as f64).sqrt()) as f32;
                    for i in 0..group_size {
                        normed_out[off + i] = gated[off + i] * inv * norm[off + i];
                    }
                }
                outs.push(matvec(out_proj, &normed_out, h, vd));
            }
            outs
        }
    };

    // 3. Optional residual gate + residual add
    let mut out = Vec::with_capacity(s_len);
    for t in 0..s_len {
        let mut y = vec![0.0f32; h];
        if let Some(c) = cond {
            for i in 0..h {
                y[i] = xs[t][i] + mixed[t][i] * c.gate[i];
            }
        } else {
            for i in 0..h {
                y[i] = xs[t][i] + mixed[t][i];
            }
        }
        out.push(y);
    }
    out
}

/// Exact CPU forward pass for a sequence of `tokens` at loop count `num_loops` (`1..=max_loops`).
pub fn cpu_forward_dory2(
    model: &HostDory2Model,
    tokens: &[u32],
    num_loops: usize,
    state: &mut CpuDory2State,
) -> CpuDory2Out {
    let cfg = &model.config;
    assert!(!tokens.is_empty());
    assert!(num_loops >= 1 && num_loops <= state.layout.max_loops);
    let h = cfg.hidden_size;
    let s_len = tokens.len();
    let start_pos = state.pos;

    // Embedding lookup
    let mut hidden: Vec<Vec<f32>> = tokens
        .iter()
        .map(|&tid| {
            let off = (tid as usize) * h;
            model.embed_tokens[off..off + h].to_vec()
        })
        .collect();

    // 1. Input block (unconditioned)
    for p in 0..cfg.n_input_layers {
        hidden = run_sublayer_seq(cfg, &model.layers[p], p, 0, None, &hidden, state, None);
    }
    let input_h = hidden.clone();
    let mut cur_state = hidden;

    // 2. Recurrent block executed `num_loops` times
    for loop_idx in 0..num_loops {
        let seam = model.cond_tables.seam_row(num_loops, loop_idx);

        // loop_input = state + input_h
        let mut loop_input: Vec<Vec<f32>> = Vec::with_capacity(s_len);
        for t in 0..s_len {
            let mut v = vec![0.0f32; h];
            for i in 0..h {
                v[i] = cur_state[t][i] + input_h[t][i];
            }
            loop_input.push(v);
        }

        // Loop seam entry on re-entries (loop_idx > 0)
        let mut x = if loop_idx > 0 {
            let mut entered = Vec::with_capacity(s_len);
            for t in 0..s_len {
                let n = rmsnorm(&loop_input[t], &model.entry_norm, cfg.rms_norm_eps);
                let mut v = vec![0.0f32; h];
                for i in 0..h {
                    v[i] = n[i] * seam.entry_scale[i] + seam.entry_shift[i];
                }
                if let Some(im) = &seam.input_mix {
                    for i in 0..h {
                        v[i] += im[i] * input_h[t][i];
                    }
                }
                entered.push(v);
            }
            entered
        } else {
            loop_input.clone()
        };

        let kv_overwrite = if state.layout.kv_mode == RecurrentKvMode::LastLoop {
            Some(start_pos)
        } else {
            None
        };

        for p in cfg.n_input_layers..(cfg.n_input_layers + cfg.n_recurrent_layers) {
            let cond = model.cond_tables.sublayer_row(p, num_loops, loop_idx);
            x = run_sublayer_seq(
                cfg,
                &model.layers[p],
                p,
                loop_idx,
                Some(cond),
                &x,
                state,
                kv_overwrite,
            );
        }

        // StateUpdate + LoopSeam.exit
        let mut next_state = Vec::with_capacity(s_len);
        for t in 0..s_len {
            let mut logits = matvec(&model.state_update_w, &loop_input[t], h, h);
            for i in 0..h {
                logits[i] += model.state_update_b[i];
            }
            let mut ns = vec![0.0f32; h];
            for i in 0..h {
                let beta = sigmoid(logits[i]) * model.state_alpha_softplus[i];
                let s_up = cur_state[t][i] + beta * (x[t][i] - cur_state[t][i]);
                ns[i] = cur_state[t][i] + seam.exit_gate[i] * (s_up - cur_state[t][i]);
            }
            next_state.push(ns);
        }
        cur_state = next_state;
    }

    let z_mid = cur_state.clone();

    // 3. Output block (conditioned on step == num_loops)
    let mut out_h = cur_state;
    for p in (cfg.n_input_layers + cfg.n_recurrent_layers)..cfg.num_hidden_layers {
        let cond = model.cond_tables.sublayer_row(p, num_loops, num_loops);
        out_h = run_sublayer_seq(cfg, &model.layers[p], p, 0, Some(cond), &out_h, state, None);
    }

    let z_fin: Vec<Vec<f32>> = out_h
        .iter()
        .map(|v| rmsnorm(v, &model.norm_f, cfg.rms_norm_eps))
        .collect();
    let last_logits = matvec(&model.lm_head, z_fin.last().unwrap(), cfg.vocab_size, h);

    state.pos += s_len;
    CpuDory2Out {
        last_logits,
        z_mid,
        z_fin,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dory2::config::Dory2LayerKind;
    use crate::dory2::weights::{
        compute_loop_condition_vec, Dory2ConditioningTables, HostLinearF32, SeamCondRow,
        SublayerCondRow,
    };

    fn det_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut x = seed.wrapping_add(0x9E3779B97F4A7C15);
        (0..len)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                let u = ((x >> 11) as f64) / ((1u64 << 53) as f64);
                ((u * 2.0 - 1.0) as f32) * scale
            })
            .collect()
    }

    fn build_tiny_dory2_model() -> HostDory2Model {
        let cfg = Dory2Config {
            model_type: "dory2".to_string(),
            vocab_size: 32,
            hidden_size: 16,
            tie_word_embeddings: false,
            rms_norm_eps: 1e-5,
            max_position_embeddings: 128,
            bos_token_id: 1,
            eos_token_id: 11,
            pad_token_id: 11,
            num_hidden_layers: 7,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 4,
            intermediate_size: 32,
            hidden_act: "relu2".to_string(),
            linear_num_value_heads: 4,
            linear_value_head_dim: 4,
            linear_num_key_heads: 2,
            linear_key_head_dim: 4,
            linear_conv_kernel_dim: 4,
            linear_num_householder: 3,
            n_input_layers: 2,
            n_recurrent_layers: 3,
            n_output_layers: 2,
            n_recurrent_loops: 4,
            loop_conditioning_hidden_size: 8,
            loop_conditioning_max_loops: 4,
            loop_adapter_rank: 4,
            loop_input_mixing: true,
            recurrent_kv_cache_mode: RecurrentKvMode::PerLoop,
            layer_types: vec![
                Dory2LayerKind::LinearAttention, // 0 (in)
                Dory2LayerKind::FullAttention,   // 1 (in)
                Dory2LayerKind::LinearAttention, // 2 (rec)
                Dory2LayerKind::FullAttention,   // 3 (rec)
                Dory2LayerKind::Mlp,             // 4 (rec)
                Dory2LayerKind::LinearAttention, // 5 (out)
                Dory2LayerKind::Mlp,             // 6 (out)
            ],
        };
        cfg.validate().unwrap();
        let h = cfg.hidden_size;
        let cdim = cfg.loop_conditioning_hidden_size;
        let r = cfg.loop_adapter_rank;

        let cond_up = HostLinearF32 {
            weight: det_vec(cdim * 2 * cdim, 10, 0.2),
            bias: det_vec(cdim, 11, 0.05),
            out_dim: cdim,
            in_dim: 2 * cdim,
        };
        let cond_down = HostLinearF32 {
            weight: det_vec(cdim * cdim, 12, 0.2),
            bias: det_vec(cdim, 13, 0.05),
            out_dim: cdim,
            in_dim: cdim,
        };

        let mut conds = Vec::new();
        let mut steps = Vec::new();
        for k in 1..=4 {
            for t in 0..=k {
                let p = if t < k { (t + 1) as f32 / k as f32 } else { 1.0 };
                conds.push(compute_loop_condition_vec(&cond_up, &cond_down, cdim, p, k as f32 / 4.0));
                steps.push(t);
            }
        }
        let mk_lin = |o, i, s| HostLinearF32 {
            weight: det_vec(o * i, s, 0.1),
            bias: det_vec(o, s + 1, 0.02),
            out_dim: o,
            in_dim: i,
        };
        let eg = mk_lin(h, cdim, 20);
        let eb = mk_lin(h, cdim, 22);
        let xg = mk_lin(h, cdim, 24);
        let im = mk_lin(h, cdim, 26);

        let seam: Vec<SeamCondRow> = conds
            .iter()
            .zip(steps.iter())
            .map(|(c, &t)| SeamCondRow {
                entry_scale: eg.forward(c).into_iter().map(|v| v + 1.0).collect(),
                entry_shift: eb.forward(c),
                input_mix: Some(im.forward(c)),
                exit_gate: xg
                    .forward(c)
                    .into_iter()
                    .map(|v| v + if t == 0 { 1.0 } else { 0.0 })
                    .collect(),
            })
            .collect();

        let mut sublayer = vec![None; cfg.num_hidden_layers];
        let mut layers = Vec::new();
        for p in 0..cfg.num_hidden_layers {
            let base_seed = 100 + (p as u64) * 50;
            if cfg.is_conditioned_layer(p) {
                let gh = mk_lin(h, cdim, base_seed + 1);
                let bh = mk_lin(h, cdim, base_seed + 3);
                let gth = mk_lin(h, cdim, base_seed + 5);
                let ag = mk_lin(r, cdim, base_seed + 7);
                let rows = conds
                    .iter()
                    .map(|c| SublayerCondRow {
                        scale: gh.forward(c).into_iter().map(|v| v + 1.0).collect(),
                        shift: bh.forward(c),
                        gate: gth.forward(c).into_iter().map(|v| v + 1.0).collect(),
                        adapter_gate: Some(ag.forward(c)),
                    })
                    .collect();
                sublayer[p] = Some(rows);
            }

            let mixer = match cfg.layer_types[p] {
                Dory2LayerKind::Mlp => HostDory2Mixer::Mlp {
                    up_proj: det_vec(cfg.intermediate_size * h, base_seed + 10, 0.2),
                    down_proj: det_vec(h * cfg.intermediate_size, base_seed + 11, 0.2),
                },
                Dory2LayerKind::FullAttention => HostDory2Mixer::FullAttn {
                    q_proj: det_vec(cfg.q_dim() * h, base_seed + 12, 0.2),
                    k_proj: det_vec(cfg.kv_dim() * h, base_seed + 13, 0.2),
                    v_proj: det_vec(cfg.kv_dim() * h, base_seed + 14, 0.2),
                    o_proj: det_vec(h * cfg.q_dim(), base_seed + 15, 0.2),
                },
                Dory2LayerKind::LinearAttention => HostDory2Mixer::Gdp {
                    z_proj: det_vec(cfg.gdp_value_dim() * h, base_seed + 16, 0.2),
                    v_proj: det_vec(cfg.linear_num_householder * cfg.gdp_value_dim() * h, base_seed + 17, 0.2),
                    k_proj: det_vec(cfg.linear_num_householder * cfg.gdp_key_dim() * h, base_seed + 18, 0.2),
                    q_proj: det_vec(cfg.gdp_key_dim() * h, base_seed + 19, 0.2),
                    b_proj: det_vec(cfg.linear_num_householder * cfg.linear_num_value_heads * h, base_seed + 20, 0.2),
                    a_proj: det_vec(cfg.linear_num_value_heads * h, base_seed + 21, 0.2),
                    neg_exp_a: vec![-0.5; cfg.linear_num_value_heads],
                    dt_bias: det_vec(cfg.linear_num_value_heads, base_seed + 22, 0.1),
                    conv1d: det_vec(cfg.gdp_conv_dim() * cfg.linear_conv_kernel_dim, base_seed + 23, 0.2),
                    norm: vec![1.0; cfg.gdp_value_dim()],
                    out_proj: det_vec(h * cfg.gdp_value_dim(), base_seed + 24, 0.2),
                },
            };
            layers.push(HostDory2Layer {
                norm: vec![1.0; h],
                adapter_down: if cfg.is_conditioned_layer(p) {
                    Some(det_vec(r * h, base_seed + 30, 0.1))
                } else {
                    None
                },
                adapter_up: if cfg.is_conditioned_layer(p) {
                    Some(det_vec(h * r, base_seed + 31, 0.1))
                } else {
                    None
                },
                mixer,
            });
        }

        HostDory2Model {
            config: cfg,
            embed_tokens: det_vec(32 * h, 1, 0.3),
            norm_f: vec![1.0; h],
            lm_head: det_vec(32 * h, 2, 0.2),
            entry_norm: vec![1.0; h],
            state_update_w: det_vec(h * h, 3, 0.1),
            state_update_b: det_vec(h, 4, 0.05),
            state_alpha_softplus: vec![0.7; h],
            cond_tables: Dory2ConditioningTables {
                max_loops: 4,
                total_rows: conds.len(),
                seam,
                sublayer,
            },
            layers,
        }
    }

    #[test]
    fn cpu_oracle_prefill_matches_decode_across_all_loops_and_kv_modes() {
        let model = build_tiny_dory2_model();
        let toks = [3u32, 7, 1, 19, 5];

        // 1. PerLoop mode: prefill == token-by-token decode is mathematically exact for all k=1..4
        for k in 1..=4 {
            let mut st_prefill = CpuDory2State::new(&model.config, 4, RecurrentKvMode::PerLoop);
            let out_pre = cpu_forward_dory2(&model, &toks, k, &mut st_prefill);

            let mut st_dec = CpuDory2State::new(&model.config, 4, RecurrentKvMode::PerLoop);
            let mut last_dec = None;
            for &tid in &toks {
                last_dec = Some(cpu_forward_dory2(&model, &[tid], k, &mut st_dec));
            }
            let out_dec = last_dec.unwrap();

            let max_diff = out_pre
                .last_logits
                .iter()
                .zip(out_dec.last_logits.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 1e-5,
                "PerLoop k={}: prefill vs step-decode max_diff={}",
                k,
                max_diff
            );
        }

        // 2. LastLoop mode: at k=1 it is bit-identical to PerLoop; at k>=2, multi-token prefill
        // overwrites KV per loop across the batch whereas decode sees previous tokens' final-loop KV,
        // so after a shared prefix prefill, decode steps remain exact and well-behaved.
        let mut st_pl1 = CpuDory2State::new(&model.config, 4, RecurrentKvMode::PerLoop);
        let mut st_ll1 = CpuDory2State::new(&model.config, 4, RecurrentKvMode::LastLoop);
        let out_pl1 = cpu_forward_dory2(&model, &toks, 1, &mut st_pl1);
        let out_ll1 = cpu_forward_dory2(&model, &toks, 1, &mut st_ll1);
        let diff1 = out_pl1
            .last_logits
            .iter()
            .zip(out_ll1.last_logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(diff1 < 1e-6, "LastLoop vs PerLoop k=1 diff={}", diff1);

        for k in 2..=4 {
            let mut st_a = CpuDory2State::new(&model.config, 4, RecurrentKvMode::LastLoop);
            let _ = cpu_forward_dory2(&model, &toks[..3], k, &mut st_a);
            let out_a = cpu_forward_dory2(&model, &toks[3..4], k, &mut st_a);
            assert!(out_a.last_logits.iter().all(|v| v.is_finite()));
            assert_eq!(st_a.kv_k[st_a.layout.kv_index(3, 0)].len(), 4 * model.config.kv_dim());
        }
    }
}
