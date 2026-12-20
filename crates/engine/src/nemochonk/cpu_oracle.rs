//! Pure-CPU FP32/BF16 Reference Oracle for NemoChonk-Nano-95B (`mistral_large5`).
//!
//! Matches upstream vLLM PR #75326 (`b4ba5f85`: `wide_residual.py`, `mlp.py`,
//! `moe.py`, `gdp.py`, `indexer.py`, `sparse_mqa.py`) and the detailed equations
//! in `docs/NEMOCHONK_ARCH_SPEC.md`. Used as the deterministic numerical ground
//! truth for Phase 1 SM 8.0 CUDA kernel parity gates.

use crate::nemochonk::safetensors_ext::{fp4_e2m1_to_f32, ue8m0_to_f32, MXFP4_BLOCK_SIZE};
use crate::safetensors::round_bf16;
use rayon::prelude::*;

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
fn softplus(x: f32) -> f32 {
    if x <= 20.0 {
        (1.0 + x.exp()).ln()
    } else {
        x
    }
}

/// Row-major `Y[M, N] = X[M, K] @ W[N, K]^T` (FP64 accumulation, optional BF16 rounding).
pub fn linear_bf16(
    x: &[f32],
    w: &[f32],
    m: usize,
    n: usize,
    k: usize,
    round_out_bf16: bool,
) -> Vec<f32> {
    let mut y = vec![0.0f32; m * n];
    y.par_chunks_mut(n).enumerate().for_each(|(row_m, y_row)| {
        let xr = &x[row_m * k..(row_m + 1) * k];
        for r in 0..n {
            let wr = &w[r * k..(r + 1) * k];
            let mut acc = 0.0f64;
            for i in 0..k {
                acc += (xr[i] as f64) * (wr[i] as f64);
            }
            let v = acc as f32;
            y_row[r] = if round_out_bf16 { round_bf16(v) } else { v };
        }
    });
    y
}

/// Row-major packed MXFP4 matmul: `Y[M, N] = X[M, K] @ dequant(W_packed, W_scale)^T`.
///
/// * `w_packed`: `[N, K/2]` U8 (low nibble = even col, high nibble = odd col)
/// * `w_scale`:  `[N, K/32]` U8 UE8M0 (`2^(b - 127)`)
pub fn linear_mxfp4(
    x: &[f32],
    w_packed: &[u8],
    w_scale: &[u8],
    m: usize,
    n: usize,
    k: usize,
    round_out_bf16: bool,
) -> Vec<f32> {
    assert_eq!(k % MXFP4_BLOCK_SIZE, 0);
    let half_k = k / 2;
    let blocks = k / MXFP4_BLOCK_SIZE;
    let mut y = vec![0.0f32; m * n];
    y.par_chunks_mut(n).enumerate().for_each(|(row_m, y_row)| {
        let xr = &x[row_m * k..(row_m + 1) * k];
        for r in 0..n {
            let wp = &w_packed[r * half_k..(r + 1) * half_k];
            let ws = &w_scale[r * blocks..(r + 1) * blocks];
            let mut acc = 0.0f64;
            for b in 0..blocks {
                let sc = ue8m0_to_f32(ws[b]) as f64;
                let byte_base = b * (MXFP4_BLOCK_SIZE / 2);
                let col_base = b * MXFP4_BLOCK_SIZE;
                let mut bsum = 0.0f64;
                for j in 0..(MXFP4_BLOCK_SIZE / 2) {
                    let byte = wp[byte_base + j];
                    let w0 = fp4_e2m1_to_f32(byte & 0xF) as f64;
                    let w1 = fp4_e2m1_to_f32(byte >> 4) as f64;
                    bsum += w0 * (xr[col_base + 2 * j] as f64)
                        + w1 * (xr[col_base + 2 * j + 1] as f64);
                }
                acc += bsum * sc;
            }
            let v = acc as f32;
            y_row[r] = if round_out_bf16 { round_bf16(v) } else { v };
        }
    });
    y
}

/// Standard RMSNorm: `round_bf16(x * rsqrt(mean(x^2) + eps) * w)`.
pub fn rmsnorm(x: &[f32], weight: &[f32], m: usize, d: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; m * d];
    for r in 0..m {
        let xr = &x[r * d..(r + 1) * d];
        let sq: f64 = xr.iter().map(|&v| (v as f64) * (v as f64)).sum();
        let inv = 1.0f32 / ((sq / d as f64) as f32 + eps).sqrt();
        for i in 0..d {
            out[r * d + i] = round_bf16(xr[i] * inv * weight[i]);
        }
    }
    out
}

/// LayerNorm with weight and bias (used by DSA indexer `q_input_norm` and `k_norm`, `eps=1e-6`).
pub fn layernorm(
    x: &[f32],
    weight: &[f32],
    bias: &[f32],
    m: usize,
    d: usize,
    eps: f32,
) -> Vec<f32> {
    let mut out = vec![0.0f32; m * d];
    for r in 0..m {
        let xr = &x[r * d..(r + 1) * d];
        let mean = xr.iter().map(|&v| v as f64).sum::<f64>() / d as f64;
        let var = xr
            .iter()
            .map(|&v| {
                let df = v as f64 - mean;
                df * df
            })
            .sum::<f64>()
            / d as f64;
        let inv = 1.0f32 / (var as f32 + eps).sqrt();
        for i in 0..d {
            out[r * d + i] = round_bf16(((xr[i] - mean as f32) * inv) * weight[i] + bias[i]);
        }
    }
    out
}

// ---------------------------------------------------------------------------
// 3-Stream Wide Residual (`wide_residual.py`)
// ---------------------------------------------------------------------------

/// Repeat `[S, D]` embeddings into `[S, num_streams, D]`.
pub fn wide_residual_expand(x: &[f32], s: usize, num_streams: usize, d: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; s * num_streams * d];
    for t in 0..s {
        let src = &x[t * d..(t + 1) * d];
        for st in 0..num_streams {
            out[(t * num_streams + st) * d..(t * num_streams + st + 1) * d].copy_from_slice(src);
        }
    }
    out
}

/// Wide-residual read + RMSNorm (`WideResidualReadout.read_normed`).
pub fn wide_residual_read_rmsnorm(
    streams: &[f32],    // [S, H, D]
    read_logit: &[f32], // [H]
    norm_w: &[f32],     // [D]
    s: usize,
    num_streams: usize,
    d: usize,
    eps: f32,
) -> Vec<f32> {
    let factors: Vec<f32> = read_logit
        .iter()
        .map(|&l| round_bf16(sigmoid(l)))
        .collect();
    let mut mixed = vec![0.0f32; s * d];
    for t in 0..s {
        for i in 0..d {
            let mut acc = 0.0f32;
            for st in 0..num_streams {
                acc += factors[st] * streams[(t * num_streams + st) * d + i];
            }
            mixed[t * d + i] = round_bf16(acc);
        }
    }
    rmsnorm(&mixed, norm_w, s, d, eps)
}

/// Wide-residual write (`WideResidualConnection.write`):
/// `streams'[s] = round_bf16(streams[s] * (1 - max_forget * sigmoid(-retention_logit[s])) + update * (2 * sigmoid(write_logit[s])))`
pub fn wide_residual_write(
    streams: &[f32],         // [S, H, D]
    update: &[f32],          // [S, D]
    write_logit: &[f32],     // [H]
    retention_logit: &[f32], // [H]
    max_forget: f32,
    s: usize,
    num_streams: usize,
    d: usize,
) -> Vec<f32> {
    let write_w: Vec<f32> = write_logit.iter().map(|&l| 2.0 * sigmoid(l)).collect();
    let ret_w: Vec<f32> = retention_logit
        .iter()
        .map(|&l| 1.0 - max_forget * sigmoid(-l))
        .collect();
    let mut out = vec![0.0f32; s * num_streams * d];
    for t in 0..s {
        for st in 0..num_streams {
            let base = (t * num_streams + st) * d;
            for i in 0..d {
                let v = streams[base + i] * ret_w[st] + update[t * d + i] * write_w[st];
                out[base + i] = round_bf16(v);
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Clamped Squared ReLU (`mlp.py`)
// ---------------------------------------------------------------------------

/// `round_bf16(relu(clamp_scale * tanh(x / clamp_scale))^2)` (`clamp_scale = 16.0`).
pub fn clamped_relu2(x: &[f32], clamp_scale: f32) -> Vec<f32> {
    let inv = 1.0 / clamp_scale;
    x.iter()
        .map(|&v| {
            let c = clamp_scale * (v * inv).tanh();
            let r = c.max(0.0);
            round_bf16(r * r)
        })
        .collect()
}

// ---------------------------------------------------------------------------
// GDP — Gated DeltaProduct (`gdp.py` + `gdp_log_decay.py`)
// ---------------------------------------------------------------------------

/// Depthwise causal conv1d (`k=4`, zero-padded, no bias) + SiLU, mutating `conv_state [C, K-1]`.
pub fn causal_conv1d_silu(
    x: &[f32],          // [S, C]
    weight: &[f32],     // [C, K]
    conv_state: &mut [f32], // [C, K-1] (oldest -> newest)
    s: usize,
    c: usize,
    k: usize,
) -> Vec<f32> {
    let hist = k - 1;
    let mut out = vec![0.0f32; s * c];
    for t in 0..s {
        for ch in 0..c {
            let st = &mut conv_state[ch * hist..(ch + 1) * hist];
            let w = &weight[ch * k..(ch + 1) * k];
            let cur = x[t * c + ch];
            let mut acc = 0.0f32;
            for j in 0..hist {
                acc += st[j] * w[j];
            }
            acc += cur * w[hist];
            // Shift state left and append cur
            for j in 0..(hist - 1) {
                st[j] = st[j + 1];
            }
            if hist > 0 {
                st[hist - 1] = cur;
            }
            out[t * c + ch] = round_bf16(silu(acc));
        }
    }
    out
}

/// FP32 GDP log-decay (`[S, H]`) and update strength beta (`[S, H, U]`).
pub fn gdp_log_decay_and_beta(
    decay_raw: &[f32], // [S, H]
    beta_raw: &[f32],  // [S, H * U]
    a_log: &[f32],     // [H]
    dt_bias: &[f32],   // [H]
    lower_bound: Option<f32>,
    s: usize,
    h: usize,
    num_hh: usize,
) -> (Vec<f32>, Vec<f32>) {
    let mut g = vec![0.0f32; s * h];
    for t in 0..s {
        for head in 0..h {
            let mut ld = -a_log[head].exp() * softplus(decay_raw[t * h + head] + dt_bias[head]);
            if let Some(lb) = lower_bound {
                ld = ld.max(lb);
            }
            g[t * h + head] = ld;
        }
    }
    let beta: Vec<f32> = beta_raw[..s * h * num_hh]
        .iter()
        .map(|&b| sigmoid(b))
        .collect();
    (g, beta)
}

/// Exact GDP (Gated DeltaProduct) recurrence over `S` tokens with `num_hh` Householder
/// updates per token.
///
/// * `q`: `[S, H, d_k]`
/// * `k`: `[S, H, num_hh, d_k]`
/// * `v`: `[S, H, num_hh, d_v]`
/// * `g`: `[S, H]` FP32 log-decay (applied on `u=0` only)
/// * `beta`: `[S, H, num_hh]` FP32 update strengths
/// * `ssm_state`: `[H, d_v, d_k]` FP32 recurrent state (mutated in place)
/// Returns `[S, H, d_v]` (BF16-rounded).
pub fn gdp_recurrent(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    g: &[f32],
    beta: &[f32],
    ssm_state: &mut [f32],
    s: usize,
    h: usize,
    d_k: usize,
    d_v: usize,
    num_hh: usize,
) -> Vec<f32> {
    let l2_eps = 1e-6f32;
    let q_scale = (d_k as f32).powf(-0.5);
    let mut out = vec![0.0f32; s * h * d_v];

    for t in 0..s {
        for head in 0..h {
            let st = &mut ssm_state[head * d_v * d_k..(head + 1) * d_v * d_k];
            let decay = g[t * h + head].exp();

            // 1. Apply num_hh Householder delta-rule updates
            for u in 0..num_hh {
                let k_off = ((t * h + head) * num_hh + u) * d_k;
                let v_off = ((t * h + head) * num_hh + u) * d_v;
                let b_val = beta[(t * h + head) * num_hh + u];

                let kr = &k[k_off..k_off + d_k];
                let k_sq: f32 = kr.iter().map(|&x| x * x).sum();
                let k_inv = 1.0 / (k_sq + l2_eps).sqrt();

                if u == 0 {
                    for x in st.iter_mut() {
                        *x *= decay;
                    }
                }
                for j in 0..d_v {
                    let row = &mut st[j * d_k..(j + 1) * d_k];
                    let mut v_pred = 0.0f32;
                    for i in 0..d_k {
                        v_pred += row[i] * (kr[i] * k_inv);
                    }
                    let delta = b_val * (v[v_off + j] - v_pred);
                    for i in 0..d_k {
                        row[i] += delta * (kr[i] * k_inv);
                    }
                }
            }

            // 2. Read output with L2-normalized, scaled q after the final Householder step
            let q_off = (t * h + head) * d_k;
            let qr = &q[q_off..q_off + d_k];
            let q_sq: f32 = qr.iter().map(|&x| x * x).sum();
            let q_inv = q_scale / (q_sq + l2_eps).sqrt();

            let o_off = (t * h + head) * d_v;
            for j in 0..d_v {
                let row = &st[j * d_k..(j + 1) * d_k];
                let mut acc = 0.0f32;
                for i in 0..d_k {
                    acc += row[i] * (qr[i] * q_inv);
                }
                out[o_off + j] = round_bf16(acc);
            }
        }
    }
    out
}

/// Mamba2 gated RMSNorm (`norm_before_gate = False`, `activation = "silu"`,
/// `group_size = head_dim`, per-channel weight `[num_heads * head_dim]`).
pub fn rmsnorm_gated_mamba2(
    x: &[f32],      // [S, H * D]
    gate: &[f32],   // [S, H * D]
    weight: &[f32], // [H * D]
    s: usize,
    num_heads: usize,
    head_dim: usize,
    eps: f32,
) -> Vec<f32> {
    let total_d = num_heads * head_dim;
    let mut out = vec![0.0f32; s * total_d];
    let mut buf = vec![0.0f32; head_dim];
    for t in 0..s {
        for h in 0..num_heads {
            let off = t * total_d + h * head_dim;
            let w_off = h * head_dim;
            let mut sq = 0.0f64;
            for i in 0..head_dim {
                let u = x[off + i] * silu(gate[off + i]);
                buf[i] = u;
                sq += (u as f64) * (u as f64);
            }
            let inv = 1.0f32 / ((sq / head_dim as f64) as f32 + eps).sqrt();
            for i in 0..head_dim {
                out[off + i] = round_bf16(buf[i] * inv * weight[w_off + i]);
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// DSA Lightning Indexer & Sparse MQA (`indexer.py` + `sparse_mqa.py`)
// ---------------------------------------------------------------------------

/// NoPE Lightning Indexer causal top-K selection.
///
/// * `q_idx`: `[S, H_idx, d_idx]`
/// * `k_cache`: `[past_len + S, d_idx]` (already LayerNorm'd)
/// * `weights_raw`: `[S, H_idx]` (before `weights_scale = d_idx^-0.5 * H_idx^-0.5`)
/// Returns `[S, topk]` of global token indices (`-1` padded when `pos + 1 < topk`).
pub fn dsa_indexer_topk(
    q_idx: &[f32],
    k_cache: &[f32],
    weights_raw: &[f32],
    s: usize,
    past_len: usize,
    n_heads: usize,
    head_dim: usize,
    topk: usize,
) -> Vec<i32> {
    let w_scale = (head_dim as f32).powf(-0.5) * (n_heads as f32).powf(-0.5);
    let mut out = vec![-1i32; s * topk];

    for t in 0..s {
        let valid_len = past_len + t + 1;
        let row = &mut out[t * topk..(t + 1) * topk];
        if valid_len <= topk {
            for j in 0..valid_len {
                row[j] = j as i32;
            }
            continue;
        }
        let mut scored: Vec<(f32, i32)> = (0..valid_len)
            .into_par_iter()
            .map(|j| {
                let kr = &k_cache[j * head_dim..(j + 1) * head_dim];
                let mut total = 0.0f32;
                for h in 0..n_heads {
                    let qr = &q_idx[(t * n_heads + h) * head_dim..(t * n_heads + h + 1) * head_dim];
                    let mut dot = 0.0f32;
                    for d in 0..head_dim {
                        dot += qr[d] * kr[d];
                    }
                    let w = weights_raw[t * n_heads + h] * w_scale;
                    total += w * dot.max(0.0);
                }
                (total, j as i32)
            })
            .collect();
        scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        for k in 0..topk {
            row[k] = scored[k].1;
        }
    }
    out
}

/// Sparse MQA attention (`H_kv = 1`, NoPE):
/// * `q`: `[S, H_q, head_dim]`
/// * `k_cache`, `v_cache`: `[total_len, head_dim]`
/// * `topk_indices`: `[S, topk]` (`-1` ignored)
/// Returns `[S, H_q, head_dim]` (BF16-rounded).
pub fn sparse_mqa_attention(
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    topk_indices: &[i32],
    s: usize,
    n_heads: usize,
    head_dim: usize,
    topk: usize,
    scale: f32,
) -> Vec<f32> {
    let mut out = vec![0.0f32; s * n_heads * head_dim];
    for t in 0..s {
        let idxs = &topk_indices[t * topk..(t + 1) * topk];
        for h in 0..n_heads {
            let qr = &q[(t * n_heads + h) * head_dim..(t * n_heads + h + 1) * head_dim];
            let mut max_logit = f32::NEG_INFINITY;
            let mut logits = Vec::with_capacity(topk);
            for &j in idxs {
                if j < 0 {
                    continue;
                }
                let kr = &k_cache[j as usize * head_dim..(j as usize + 1) * head_dim];
                let mut dot = 0.0f32;
                for d in 0..head_dim {
                    dot += qr[d] * kr[d];
                }
                let l = dot * scale;
                if l > max_logit {
                    max_logit = l;
                }
                logits.push((j as usize, l));
            }
            let mut denom = 0.0f64;
            let mut acc = vec![0.0f64; head_dim];
            for &(j, l) in &logits {
                let p = ((l - max_logit) as f64).exp();
                denom += p;
                let vr = &v_cache[j * head_dim..(j + 1) * head_dim];
                for d in 0..head_dim {
                    acc[d] += p * (vr[d] as f64);
                }
            }
            let inv = if denom > 0.0 { 1.0 / denom } else { 0.0 };
            let out_row = &mut out[(t * n_heads + h) * head_dim..(t * n_heads + h + 1) * head_dim];
            for d in 0..head_dim {
                out_row[d] = round_bf16((acc[d] * inv) as f32);
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// MoE Router (`moe.py`: `sigmoid_bias_topk`)
// ---------------------------------------------------------------------------

/// Sigmoid routing with load-balancing bias (`bias_on_logits=false` for Nano `"score"` space).
/// Returns `(topk_ids [S, K], topk_weights [S, K])`.
pub fn moe_router_sigmoid_bias(
    logits: &[f32], // [S, E] FP32
    bias: &[f32],   // [E] FP32
    s: usize,
    num_experts: usize,
    topk: usize,
    routed_scale: f32,
    bias_on_logits: bool,
) -> (Vec<i32>, Vec<f32>) {
    let mut ids = vec![0i32; s * topk];
    let mut weights = vec![0.0f32; s * topk];
    for t in 0..s {
        let row = &logits[t * num_experts..(t + 1) * num_experts];
        let mut scored: Vec<(f32, usize)> = (0..num_experts)
            .map(|e| {
                let key = if bias_on_logits {
                    row[e] + bias[e]
                } else {
                    sigmoid(row[e]) + bias[e]
                };
                (key, e)
            })
            .collect();
        // Descending key, tie-break by smaller expert id
        scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let mut w_sum = 0.0f32;
        for k in 0..topk {
            let e = scored[k].1;
            let sc = sigmoid(row[e]);
            ids[t * topk + k] = e as i32;
            weights[t * topk + k] = sc;
            w_sum += sc;
        }
        let inv = if w_sum > 0.0 { routed_scale / w_sum } else { 0.0 };
        for k in 0..topk {
            weights[t * topk + k] *= inv;
        }
    }
    (ids, weights)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nemochonk::safetensors_ext::{dequant_mxfp4_to_f32, read_safetensor_raw};
    use crate::safetensors::bf16_bytes_to_f32_vec;

    #[test]
    fn wide_residual_read_and_write_math() {
        let x = vec![1.0f32, -2.0, 3.0, 4.0];
        let streams = wide_residual_expand(&x, 1, 3, 4);
        assert_eq!(streams.len(), 12);
        // write_logit=0 => write=2*0.5=1.0; retention_logit=0 => ret=1 - 0.1*0.5 = 0.95
        let updated = wide_residual_write(
            &streams,
            &[1.0, 1.0, 1.0, 1.0],
            &[0.0, 0.0, 0.0],
            &[0.0, 0.0, 0.0],
            0.1,
            1,
            3,
            4,
        );
        for st in 0..3 {
            assert!((updated[st * 4] - 1.95).abs() < 0.02);
            assert!((updated[st * 4 + 1] - (-0.9)).abs() < 0.02);
        }
        let normed = wide_residual_read_rmsnorm(
            &updated,
            &[0.0, 0.0, 0.0],
            &[1.0, 1.0, 1.0, 1.0],
            1,
            3,
            4,
            1e-5,
        );
        assert_eq!(normed.len(), 4);
        let rms = (normed.iter().map(|v| v * v).sum::<f32>() / 4.0).sqrt();
        assert!((rms - 1.0).abs() < 0.02, "rms={}", rms);
    }

    #[test]
    fn clamped_relu2_behavior() {
        let out = clamped_relu2(&[-5.0, 0.0, 2.0, 100.0], 16.0);
        assert_eq!(out[0], 0.0);
        assert_eq!(out[1], 0.0);
        let expected_2 = (16.0f32 * (2.0f32 / 16.0).tanh()).powi(2);
        assert!((out[2] - expected_2).abs() < 0.05);
        // Large positive clamps to 16^2 = 256
        assert!((out[3] - 256.0).abs() < 0.1);
    }

    #[test]
    fn rmsnorm_gated_mamba2_applies_silu_before_norm() {
        // If x = [2, 2], gate = [0, 10] (silu(0)=0, silu(10)~10),
        // norm_before_gate=False normalizes [0, ~20] -> [0, sqrt(2)] (NOT [0, ~10]!).
        let out = rmsnorm_gated_mamba2(&[2.0, 2.0], &[0.0, 10.0], &[1.0, 1.0], 1, 1, 2, 1e-5);
        assert!(out[0].abs() < 1e-4);
        assert!((out[1] - 2.0f32.sqrt()).abs() < 0.02, "got {:?}", out);
    }

    #[test]
    fn gdp_3_householder_matches_expanded_3_step_gdn() {
        // Verify that gdp_recurrent(num_hh=3) is bit-identical to running
        // gdp_recurrent(num_hh=1) on 3 expanded steps (decay on u=0 only).
        let (s, h, d_k, d_v, hh) = (2, 2, 4, 2, 3);
        let q: Vec<f32> = (0..s * h * d_k).map(|i| ((i as f32) * 0.13).sin()).collect();
        let k: Vec<f32> = (0..s * h * hh * d_k)
            .map(|i| ((i as f32) * 0.17 + 0.3).cos())
            .collect();
        let v: Vec<f32> = (0..s * h * hh * d_v)
            .map(|i| ((i as f32) * 0.23 - 0.1).sin())
            .collect();
        let g = vec![-0.2f32, -0.5, -0.1, -0.3];
        let beta = vec![0.4f32; s * h * hh];

        let mut st_fused = vec![0.0f32; h * d_v * d_k];
        let out_fused = gdp_recurrent(&q, &k, &v, &g, &beta, &mut st_fused, s, h, d_k, d_v, hh);

        // Expand into s*hh single-step tokens
        let mut q_exp = vec![0.0f32; s * hh * h * d_k];
        let mut k_exp = vec![0.0f32; s * hh * h * d_k];
        let mut v_exp = vec![0.0f32; s * hh * h * d_v];
        let mut g_exp = vec![0.0f32; s * hh * h];
        let mut b_exp = vec![0.0f32; s * hh * h];
        for t in 0..s {
            for head in 0..h {
                g_exp[(t * hh) * h + head] = g[t * h + head];
                for u in 0..hh {
                    let step = t * hh + u;
                    b_exp[step * h + head] = beta[(t * h + head) * hh + u];
                    for i in 0..d_k {
                        k_exp[(step * h + head) * d_k + i] = k[((t * h + head) * hh + u) * d_k + i];
                        if u == hh - 1 {
                            q_exp[(step * h + head) * d_k + i] = q[(t * h + head) * d_k + i];
                        }
                    }
                    for j in 0..d_v {
                        v_exp[(step * h + head) * d_v + j] = v[((t * h + head) * hh + u) * d_v + j];
                    }
                }
            }
        }
        let mut st_exp = vec![0.0f32; h * d_v * d_k];
        let out_exp = gdp_recurrent(
            &q_exp,
            &k_exp,
            &v_exp,
            &g_exp,
            &b_exp,
            &mut st_exp,
            s * hh,
            h,
            d_k,
            d_v,
            1,
        );

        assert_eq!(st_fused, st_exp, "final states must match identically");
        for t in 0..s {
            let last_step = t * hh + (hh - 1);
            let a = &out_fused[t * h * d_v..(t + 1) * h * d_v];
            let b = &out_exp[last_step * h * d_v..(last_step + 1) * h * d_v];
            assert_eq!(a, b, "token {} output mismatch", t);
        }
    }

    #[test]
    fn moe_router_normalization_and_tie_break() {
        let logits = vec![0.0f32, 0.0, 2.0, -1.0, 2.0]; // tie between expert 2 and 4
        let bias = vec![0.0f32; 5];
        let (ids, ws) = moe_router_sigmoid_bias(&logits, &bias, 1, 5, 3, 3.16, false);
        assert_eq!(ids, vec![2, 4, 0]);
        let sum: f32 = ws.iter().sum();
        assert!((sum - 3.16).abs() < 1e-5, "sum={}", sum);
    }

    #[test]
    fn linear_mxfp4_matches_dequant_linear() {
        let (m, n, k) = (2, 4, 64);
        let x: Vec<f32> = (0..m * k).map(|i| ((i as f32) * 0.11).sin()).collect();
        let packed: Vec<u8> = (0..n * (k / 2)).map(|i| ((i * 37 + 13) & 0xFF) as u8).collect();
        let scales: Vec<u8> = (0..n * (k / 32)).map(|i| 120 + (i % 8) as u8).collect();

        let w_f32 = dequant_mxfp4_to_f32(&packed, &scales, [n, k]).unwrap();
        let y_ref = linear_bf16(&x, &w_f32, m, n, k, true);
        let y_mxfp4 = linear_mxfp4(&x, &packed, &scales, m, n, k, true);
        assert_eq!(y_ref, y_mxfp4);
    }

    #[test]
    fn dsa_indexer_and_sparse_mqa_smoke() {
        let (s, h_q, d_head, h_idx, d_idx, topk) = (3, 2, 8, 2, 4, 2);
        let q_idx = vec![1.0f32; s * h_idx * d_idx];
        let k_idx = vec![
            0.1, 0.1, 0.1, 0.1, // pos 0
            2.0, 2.0, 2.0, 2.0, // pos 1 (highest score)
            1.0, 1.0, 1.0, 1.0, // pos 2 (2nd highest)
        ];
        let w_idx = vec![1.0f32; s * h_idx];
        let topk_ids = dsa_indexer_topk(&q_idx, &k_idx, &w_idx, s, 0, h_idx, d_idx, topk);
        // pos 0: [0, -1], pos 1: [0, 1], pos 2 (valid=3 > topk=2): top 2 are [1, 2]
        assert_eq!(&topk_ids[0..2], &[0, -1]);
        assert_eq!(&topk_ids[2..4], &[0, 1]);
        assert_eq!(&topk_ids[4..6], &[1, 2]);

        let q = vec![0.5f32; s * h_q * d_head];
        let k_kv = vec![0.25f32; s * d_head];
        let v_kv: Vec<f32> = (0..s * d_head).map(|i| (i as f32) * 0.01).collect();
        let out = sparse_mqa_attention(&q, &k_kv, &v_kv, &topk_ids, s, h_q, d_head, topk, 0.125);
        assert_eq!(out.len(), s * h_q * d_head);
        assert!(out.iter().all(|v| v.is_finite()));
    }

    /// Real-snapshot end-to-end CPU oracle smoke test:
    /// Exercises real weights from Block 0 (slots 0 + 1: GDP + Dense FFN) and
    /// Slot 5 (`*E`: DSA Sparse MQA + Shortcut Latent MXFP4 MoE) on 2 tokens.
    /// Run with: `cargo test -p breadgin-engine nemochonk::cpu_oracle -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn real_block0_and_slot5_oracle_smoke() {
        use std::collections::HashMap;
        use std::path::PathBuf;

        let snap = std::env::var("NEMOCHONK_SNAPSHOT").unwrap_or_else(|_| {
            "/home/chleba/.cache/huggingface/hub/models--mistralai--NemoChonk-Nano-95B-A7B-Preview/snapshots/734979ee6f2e51b194a223139ce58b00f7a6dde2".to_string()
        });
        let idx_txt = std::fs::read_to_string(format!(
            "{}/consolidated.safetensors.index.json",
            snap
        ))
        .unwrap();
        let idx_json: serde_json::Value = serde_json::from_str(&idx_txt).unwrap();
        let wm: HashMap<String, String> = idx_json["weight_map"]
            .as_object()
            .unwrap()
            .iter()
            .map(|(k, v)| (k.clone(), v.as_str().unwrap().to_string()))
            .collect();

        let load_f32 = |name: &str| -> Vec<f32> {
            let p = PathBuf::from(format!("{}/{}", snap, wm[name]));
            let (dt, _sh, raw) = read_safetensor_raw(&p, name).unwrap();
            match dt.as_str() {
                "BF16" => bf16_bytes_to_f32_vec(&raw),
                "F32" => raw
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                    .collect(),
                other => panic!("unexpected dtype {} for {}", other, name),
            }
        };
        let load_u8 = |name: &str| -> Vec<u8> {
            let p = PathBuf::from(format!("{}/{}", snap, wm[name]));
            let (dt, _sh, raw) = read_safetensor_raw(&p, name).unwrap();
            assert_eq!(dt, "U8");
            raw
        };

        // 2 synthetic normalized token embeddings [S=2, D=3072] (avoids loading 1.5 GiB embed table)
        let s = 2usize;
        let d = 3072usize;
        let x0: Vec<f32> = (0..s * d)
            .map(|i| round_bf16(((i as f32) * 0.017).sin() * 0.05))
            .collect();
        let mut streams = wide_residual_expand(&x0, s, 3, d);

        // --- Block 0: Slot 0 (GDP) + Slot 1 (Dense FFN) ---
        let mixer_in = wide_residual_read_rmsnorm(
            &streams,
            &load_f32("layers.0.attention_connection.reader.read_logit"),
            &load_f32("layers.0.attention_norm.weight"),
            s,
            3,
            d,
            1e-5,
        );
        let q_raw = linear_bf16(&mixer_in, &load_f32("layers.0.attention.wq.weight"), s, 3072, d, true);
        let k_raw = linear_bf16(&mixer_in, &load_f32("layers.0.attention.wk.weight"), s, 9216, d, true);
        let v_raw = linear_bf16(&mixer_in, &load_f32("layers.0.attention.wv.weight"), s, 4608, d, true);
        let gate = linear_bf16(&mixer_in, &load_f32("layers.0.attention.wo_gate.weight"), s, 1536, d, true);
        let decay_raw = linear_bf16(&mixer_in, &load_f32("layers.0.attention.w_decay.weight"), s, 24, d, false);
        let beta_raw = linear_bf16(&mixer_in, &load_f32("layers.0.attention.w_beta.weight"), s, 72, d, false);

        let mut st_q = vec![0.0f32; 3072 * 3];
        let mut st_k = vec![0.0f32; 9216 * 3];
        let mut st_v = vec![0.0f32; 4608 * 3];
        let q = causal_conv1d_silu(&q_raw, &load_f32("layers.0.attention.q_conv1d.weight"), &mut st_q, s, 3072, 4);
        let k = causal_conv1d_silu(&k_raw, &load_f32("layers.0.attention.k_conv1d.weight"), &mut st_k, s, 9216, 4);
        let v = causal_conv1d_silu(&v_raw, &load_f32("layers.0.attention.v_conv1d.weight"), &mut st_v, s, 4608, 4);

        let (g, beta) = gdp_log_decay_and_beta(
            &decay_raw,
            &beta_raw,
            &load_f32("layers.0.attention.decay.A_log"),
            &load_f32("layers.0.attention.decay.dt_bias"),
            None,
            s,
            24,
            3,
        );
        let mut ssm_state = vec![0.0f32; 24 * 64 * 128];
        let gdp_out = gdp_recurrent(&q, &k, &v, &g, &beta, &mut ssm_state, s, 24, 128, 64, 3);
        let gdp_normed = rmsnorm_gated_mamba2(
            &gdp_out,
            &gate,
            &load_f32("layers.0.attention.o_norm.weight"),
            s,
            24,
            64,
            1e-5,
        );
        let mixer_out = linear_bf16(&gdp_normed, &load_f32("layers.0.attention.wo.weight"), s, d, 1536, true);
        streams = wide_residual_write(
            &streams,
            &mixer_out,
            &load_f32("layers.0.attention_connection.writer.write_logit"),
            &load_f32("layers.0.attention_connection.writer.discount.retention_logit"),
            0.1,
            s,
            3,
            d,
        );

        let ffn_in = wide_residual_read_rmsnorm(
            &streams,
            &load_f32("layers.1.ffn_connection.reader.read_logit"),
            &load_f32("layers.1.ffn_norm.weight"),
            s,
            3,
            d,
            1e-5,
        );
        let h1 = clamped_relu2(
            &linear_bf16(&ffn_in, &load_f32("layers.1.ffn.ffn.w1.weight"), s, 12288, d, true),
            16.0,
        );
        let dense_out = linear_bf16(&h1, &load_f32("layers.1.ffn.ffn.w2.weight"), s, d, 12288, true);
        streams = wide_residual_write(
            &streams,
            &dense_out,
            &load_f32("layers.1.ffn_connection.writer.write_logit"),
            &load_f32("layers.1.ffn_connection.writer.discount.retention_logit"),
            0.1,
            s,
            3,
            d,
        );
        assert!(streams.iter().all(|v| v.is_finite()));

        // --- Slot 5 (`*E`): DSA Sparse MQA + Shortcut Latent MXFP4 MoE ---
        let dsa_in = wide_residual_read_rmsnorm(
            &streams,
            &load_f32("layers.5.attention_connection.reader.read_logit"),
            &load_f32("layers.5.attention_norm.weight"),
            s,
            3,
            d,
            1e-5,
        );
        let shortcut_in = wide_residual_read_rmsnorm(
            &streams,
            &load_f32("layers.5.shortcut_moe_reader.read_logit"),
            &load_f32("layers.5.shortcut_moe_pre_norm.weight"),
            s,
            3,
            d,
            1e-5,
        );
        let q_dsa = linear_bf16(&dsa_in, &load_f32("layers.5.attention.wq.weight"), s, 4096, d, true);
        let k_dsa = linear_bf16(&dsa_in, &load_f32("layers.5.attention.wk.weight"), s, 256, d, true);
        let v_dsa = linear_bf16(&dsa_in, &load_f32("layers.5.attention.wv.weight"), s, 256, d, true);
        let q_idx_in = layernorm(
            &dsa_in,
            &load_f32("layers.5.attention.indexer.q_input_norm.weight"),
            &load_f32("layers.5.attention.indexer.q_input_norm.bias"),
            s,
            d,
            1e-6,
        );
        let q_idx = linear_bf16(&q_idx_in, &load_f32("layers.5.attention.indexer.wq_b.weight"), s, 512, d, true);
        let k_idx_raw = linear_bf16(&dsa_in, &load_f32("layers.5.attention.indexer.wk.weight"), s, 128, d, true);
        let k_idx = layernorm(
            &k_idx_raw,
            &load_f32("layers.5.attention.indexer.k_norm.weight"),
            &load_f32("layers.5.attention.indexer.k_norm.bias"),
            s,
            128,
            1e-6,
        );
        let w_idx = linear_bf16(&dsa_in, &load_f32("layers.5.attention.indexer.weights_proj.weight"), s, 4, d, false);
        let topk_ids = dsa_indexer_topk(&q_idx, &k_idx, &w_idx, s, 0, 4, 128, 2048);
        let attn_out = sparse_mqa_attention(&q_dsa, &k_dsa, &v_dsa, &topk_ids, s, 16, 256, 2048, 1.0 / 16.0);
        let dsa_out = linear_bf16(&attn_out, &load_f32("layers.5.attention.wo.weight"), s, d, 4096, true);
        streams = wide_residual_write(
            &streams,
            &dsa_out,
            &load_f32("layers.5.attention_connection.writer.write_logit"),
            &load_f32("layers.5.attention_connection.writer.discount.retention_logit"),
            0.1,
            s,
            3,
            d,
        );

        let moe_shared_in = wide_residual_read_rmsnorm(
            &streams,
            &load_f32("layers.5.ffn_connection.reader.read_logit"),
            &load_f32("layers.5.ffn_norm.weight"),
            s,
            3,
            d,
            1e-5,
        );
        let router_logits = linear_bf16(&shortcut_in, &load_f32("layers.5.gate.weight"), s, 512, d, false);
        let (exp_ids, exp_w) = moe_router_sigmoid_bias(
            &router_logits,
            &load_f32("layers.5.router_biases"),
            s,
            512,
            10,
            3.16,
            false,
        );
        let z_in = linear_bf16(
            &shortcut_in,
            &load_f32("layers.5.routed_expert_down_proj.weight"),
            s,
            768,
            d,
            true,
        );
        let mut z_out = vec![0.0f32; s * 768];
        for t in 0..s {
            let xt = &z_in[t * 768..(t + 1) * 768];
            for k_i in 0..10 {
                let e = exp_ids[t * 10 + k_i] as usize;
                let w = exp_w[t * 10 + k_i];
                let w1_p = load_u8(&format!("layers.5.experts.{}.w1.weight", e));
                let w1_s = load_u8(&format!("layers.5.experts.{}.w1.weight_scale", e));
                let w2_p = load_u8(&format!("layers.5.experts.{}.w2.weight", e));
                let w2_s = load_u8(&format!("layers.5.experts.{}.w2.weight_scale", e));
                let mid = clamped_relu2(&linear_mxfp4(xt, &w1_p, &w1_s, 1, 4096, 768, true), 16.0);
                let eo = linear_mxfp4(&mid, &w2_p, &w2_s, 1, 768, 4096, false);
                for j in 0..768 {
                    z_out[t * 768 + j] += w * eo[j];
                }
            }
            for j in 0..768 {
                z_out[t * 768 + j] = round_bf16(z_out[t * 768 + j]);
            }
        }
        let z_norm = rmsnorm(&z_out, &load_f32("layers.5.routed_expert_norm.weight"), s, 768, 1e-5);
        let routed_out = linear_bf16(
            &z_norm,
            &load_f32("layers.5.routed_expert_up_proj.weight"),
            s,
            d,
            768,
            true,
        );
        let sh_mid = clamped_relu2(
            &linear_bf16(&moe_shared_in, &load_f32("layers.5.shared_experts.w1.weight"), s, 4096, d, true),
            16.0,
        );
        let shared_out = linear_bf16(&sh_mid, &load_f32("layers.5.shared_experts.w2.weight"), s, d, 4096, true);
        let combined: Vec<f32> = routed_out
            .iter()
            .zip(shared_out.iter())
            .map(|(&a, &b)| a + b)
            .collect();
        streams = wide_residual_write(
            &streams,
            &combined,
            &load_f32("layers.5.ffn_connection.writer.write_logit"),
            &load_f32("layers.5.ffn_connection.writer.discount.retention_logit"),
            0.1,
            s,
            3,
            d,
        );
        let max_abs = streams.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        assert!(streams.iter().all(|v| v.is_finite()) && max_abs > 0.0 && max_abs < 1e4);
        println!(
            "real_block0_and_slot5_oracle_smoke OK: token0 top-10 experts={:?}, final streams max_abs={:.4}",
            &exp_ids[..10],
            max_abs
        );
    }
}
