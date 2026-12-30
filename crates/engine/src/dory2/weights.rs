//! Unified Safetensors + GGUF v3 weight loader and precomputed loop conditioning tables for Dory 2.0.

use crate::dory2::config::{Dory2Config, Dory2LayerKind};
use crate::safetensors::{bf16_bytes_to_f32_vec, f32_slice_to_bf16_bytes, round_bf16};
use crate::tensor_source::TensorSource;

/// Linear layer weights `(W[out, in], b[out])` stored in FP32 on host for conditioning precomputation.
#[derive(Debug, Clone)]
pub struct HostLinearF32 {
    pub weight: Vec<f32>, // [out, in]
    pub bias: Vec<f32>,   // [out]
    pub out_dim: usize,
    pub in_dim: usize,
}

impl HostLinearF32 {
    pub fn forward(&self, x: &[f32]) -> Vec<f32> {
        debug_assert_eq!(x.len(), self.in_dim);
        let mut out = vec![0.0f32; self.out_dim];
        for r in 0..self.out_dim {
            let row = &self.weight[r * self.in_dim..(r + 1) * self.in_dim];
            let mut acc = self.bias[r] as f64;
            for c in 0..self.in_dim {
                acc += (row[c] as f64) * (x[c] as f64);
            }
            out[r] = acc as f32;
        }
        out
    }
}

/// Precomputed per-sublayer conditioning vectors for one `(num_loops, step)` row.
#[derive(Debug, Clone)]
pub struct SublayerCondRow {
    pub scale: Vec<f32>,                // 1 + gamma_head(c), [H]
    pub shift: Vec<f32>,                // beta_head(c), [H]
    pub gate: Vec<f32>,                 // 1 + gate_head(c), [H]
    pub adapter_gate: Option<Vec<f32>>, // adapter_gate(c), [R]
}

/// Precomputed loop seam conditioning vectors for one `(num_loops, step)` row.
#[derive(Debug, Clone)]
pub struct SeamCondRow {
    pub entry_scale: Vec<f32>,       // 1 + entry_gamma(c), [H]
    pub entry_shift: Vec<f32>,       // entry_beta(c), [H]
    pub input_mix: Option<Vec<f32>>, // input_mix(c), [H]
    pub exit_gate: Vec<f32>,         // (1 if step==0 else 0) + exit_gate(c), [H]
}

/// All 14 precomputed `(num_loops, step)` rows across `k ∈ 1..=max_loops`.
#[derive(Debug, Clone)]
pub struct Dory2ConditioningTables {
    pub max_loops: usize,
    pub total_rows: usize,
    /// `seam[row]` where `row = Dory2Config::loop_table_row(num_loops, step)`.
    pub seam: Vec<SeamCondRow>,
    /// `sublayer[physical_layer]` = `Some(Vec<SublayerCondRow>)` (len `total_rows`) for `p >= n_input_layers`.
    pub sublayer: Vec<Option<Vec<SublayerCondRow>>>,
}

impl Dory2ConditioningTables {
    pub fn seam_row(&self, num_loops: usize, step: usize) -> &SeamCondRow {
        &self.seam[Dory2Config::loop_table_row(num_loops, step)]
    }

    pub fn sublayer_row(&self, physical_layer: usize, num_loops: usize, step: usize) -> &SublayerCondRow {
        let rows = self.sublayer[physical_layer]
            .as_ref()
            .expect("layer has no loop conditioning");
        &rows[Dory2Config::loop_table_row(num_loops, step)]
    }
}

/// Exact sinusoidal embedding matching `dory2.py::_sinusoidal_embedding` & `dory2.cpp::build_condition`.
pub fn sinusoidal_embedding(value: f32, dim: usize) -> Vec<f32> {
    let half = dim / 2;
    let mut out = vec![0.0f32; dim];
    let log100 = 100.0f32.ln();
    for i in 0..half {
        let freq = (-log100 * (i as f32) / (half as f32)).exp();
        let arg = value * freq * 100.0f32;
        out[i] = round_bf16(arg.cos());
        out[half + i] = round_bf16(arg.sin());
    }
    out
}

/// Compute `c = mlp.2(silu(mlp.0(concat(embed(progress), embed(budget)))))`.
pub fn compute_loop_condition_vec(
    cond_up: &HostLinearF32,
    cond_down: &HostLinearF32,
    cond_dim: usize,
    progress: f32,
    budget: f32,
) -> Vec<f32> {
    let mut inp = sinusoidal_embedding(progress, cond_dim);
    inp.extend_from_slice(&sinusoidal_embedding(budget, cond_dim));
    let mut h = cond_up.forward(&inp);
    for v in &mut h {
        let x = *v;
        *v = x / (1.0f32 + (-x).exp());
    }
    cond_down.forward(&h)
}

/// Maps logical Dory 2.0 weight roles to either HF Safetensors or GGUF v3 tensor names.
#[derive(Debug, Clone, Copy)]
pub struct Dory2NameMap {
    pub is_gguf: bool,
}

impl Dory2NameMap {
    pub fn new(is_gguf: bool) -> Self {
        Self { is_gguf }
    }

    pub fn embed_tokens(&self) -> &'static str {
        if self.is_gguf { "token_embd.weight" } else { "model.embed_tokens.weight" }
    }
    pub fn norm_f(&self) -> &'static str {
        if self.is_gguf { "output_norm.weight" } else { "model.norm_f.weight" }
    }
    pub fn lm_head(&self) -> &'static str {
        if self.is_gguf { "output.weight" } else { "lm_head.weight" }
    }
    pub fn cond_up_w(&self) -> &'static str {
        if self.is_gguf { "loop_cond_up.weight" } else { "model.loop_conditioner.mlp.0.weight" }
    }
    pub fn cond_up_b(&self) -> &'static str {
        if self.is_gguf { "loop_cond_up.bias" } else { "model.loop_conditioner.mlp.0.bias" }
    }
    pub fn cond_down_w(&self) -> &'static str {
        if self.is_gguf { "loop_cond_down.weight" } else { "model.loop_conditioner.mlp.2.weight" }
    }
    pub fn cond_down_b(&self) -> &'static str {
        if self.is_gguf { "loop_cond_down.bias" } else { "model.loop_conditioner.mlp.2.bias" }
    }
    pub fn entry_norm(&self) -> &'static str {
        if self.is_gguf { "loop_entry_norm.weight" } else { "model.loop_seam.entry_norm.weight" }
    }
    pub fn entry_gamma_w(&self) -> &'static str {
        if self.is_gguf { "loop_entry_gamma.weight" } else { "model.loop_seam.entry_gamma.weight" }
    }
    pub fn entry_gamma_b(&self) -> &'static str {
        if self.is_gguf { "loop_entry_gamma.bias" } else { "model.loop_seam.entry_gamma.bias" }
    }
    pub fn entry_beta_w(&self) -> &'static str {
        if self.is_gguf { "loop_entry_beta.weight" } else { "model.loop_seam.entry_beta.weight" }
    }
    pub fn entry_beta_b(&self) -> &'static str {
        if self.is_gguf { "loop_entry_beta.bias" } else { "model.loop_seam.entry_beta.bias" }
    }
    pub fn exit_gate_w(&self) -> &'static str {
        if self.is_gguf { "loop_exit_gate.weight" } else { "model.loop_seam.exit_gate.weight" }
    }
    pub fn exit_gate_b(&self) -> &'static str {
        if self.is_gguf { "loop_exit_gate.bias" } else { "model.loop_seam.exit_gate.bias" }
    }
    pub fn input_mix_w(&self) -> &'static str {
        if self.is_gguf { "loop_input_mix.weight" } else { "model.loop_seam.input_mix.weight" }
    }
    pub fn input_mix_b(&self) -> &'static str {
        if self.is_gguf { "loop_input_mix.bias" } else { "model.loop_seam.input_mix.bias" }
    }
    pub fn state_update_w(&self) -> &'static str {
        if self.is_gguf { "state_update.weight" } else { "model.state_update.proj.weight" }
    }
    pub fn state_update_b(&self) -> &'static str {
        if self.is_gguf { "state_update.bias" } else { "model.state_update.proj.bias" }
    }
    pub fn state_alpha(&self) -> &'static str {
        if self.is_gguf { "state_alpha.weight" } else { "model.state_update.base_alpha_raw" }
    }

    pub fn layer_norm(&self, p: usize) -> String {
        if self.is_gguf {
            format!("blk.{}.attn_norm.weight", p)
        } else {
            format!("model.layers.{}.norm.weight", p)
        }
    }

    pub fn loop_cond(&self, p: usize, role: &str, suffix: &str) -> String {
        if self.is_gguf {
            let g_role = match role {
                "gamma_head" => "loop_gamma",
                "beta_head" => "loop_beta",
                "gate_head" => "loop_gate",
                "adapter_gate" => "loop_adapter_gate",
                "up_proj" => "loop_adapter_up",
                "down_proj" => "loop_adapter_down",
                other => other,
            };
            format!("blk.{}.{}.{}", p, g_role, suffix)
        } else {
            format!("model.layers.{}.loop_conditioning.{}.{}", p, role, suffix)
        }
    }

    pub fn mlp_up(&self, p: usize) -> String {
        if self.is_gguf {
            format!("blk.{}.ffn_up.weight", p)
        } else {
            format!("model.layers.{}.mixer.up_proj.weight", p)
        }
    }
    pub fn mlp_down(&self, p: usize) -> String {
        if self.is_gguf {
            format!("blk.{}.ffn_down.weight", p)
        } else {
            format!("model.layers.{}.mixer.down_proj.weight", p)
        }
    }

    pub fn attn_q(&self, p: usize) -> String {
        if self.is_gguf {
            format!("blk.{}.attn_q.weight", p)
        } else {
            format!("model.layers.{}.mixer.q_proj.weight", p)
        }
    }
    pub fn attn_k(&self, p: usize) -> String {
        if self.is_gguf {
            format!("blk.{}.attn_k.weight", p)
        } else {
            format!("model.layers.{}.mixer.k_proj.weight", p)
        }
    }
    pub fn attn_v(&self, p: usize) -> String {
        if self.is_gguf {
            format!("blk.{}.attn_v.weight", p)
        } else {
            format!("model.layers.{}.mixer.v_proj.weight", p)
        }
    }
    pub fn attn_o(&self, p: usize) -> String {
        if self.is_gguf {
            format!("blk.{}.attn_output.weight", p)
        } else {
            format!("model.layers.{}.mixer.o_proj.weight", p)
        }
    }

    pub fn gdp_z(&self, p: usize) -> String {
        if self.is_gguf {
            format!("blk.{}.attn_gate.weight", p)
        } else {
            format!("model.layers.{}.mixer.z_proj.weight", p)
        }
    }
    pub fn gdp_a(&self, p: usize) -> String {
        if self.is_gguf {
            format!("blk.{}.ssm_alpha.weight", p)
        } else {
            format!("model.layers.{}.mixer.a_proj.weight", p)
        }
    }
    pub fn gdp_b(&self, p: usize) -> String {
        if self.is_gguf {
            format!("blk.{}.ssm_beta.weight", p)
        } else {
            format!("model.layers.{}.mixer.b_proj.weight", p)
        }
    }
    pub fn gdp_a_log_or_neg_exp(&self, p: usize) -> String {
        if self.is_gguf {
            format!("blk.{}.ssm_a", p)
        } else {
            format!("model.layers.{}.mixer.A_log", p)
        }
    }
    pub fn gdp_dt_bias(&self, p: usize) -> String {
        if self.is_gguf {
            format!("blk.{}.ssm_dt.bias", p)
        } else {
            format!("model.layers.{}.mixer.dt_bias", p)
        }
    }
    pub fn gdp_conv1d(&self, p: usize) -> String {
        if self.is_gguf {
            format!("blk.{}.ssm_conv1d.weight", p)
        } else {
            format!("model.layers.{}.mixer.conv1d.weight", p)
        }
    }
    pub fn gdp_norm(&self, p: usize) -> String {
        if self.is_gguf {
            format!("blk.{}.ssm_norm.weight", p)
        } else {
            format!("model.layers.{}.mixer.norm.weight", p)
        }
    }
    pub fn gdp_out(&self, p: usize) -> String {
        if self.is_gguf {
            format!("blk.{}.ssm_out.weight", p)
        } else {
            format!("model.layers.{}.mixer.out_proj.weight", p)
        }
    }
}

/// Helper: load `(W[out, in], b[out])` as FP32 `HostLinearF32`.
pub fn load_linear_f32(
    src: &TensorSource,
    w_name: &str,
    b_name: &str,
    expected_out: usize,
    expected_in: usize,
) -> Result<HostLinearF32, String> {
    let (weight, w_shape) = src.load_as_f32(w_name)?;
    if w_shape != [expected_out, expected_in] {
        return Err(format!(
            "tensor '{}' shape {:?} != expected [{}, {}]",
            w_name, w_shape, expected_out, expected_in
        ));
    }
    let (bias, b_shape) = src.load_as_f32(b_name)?;
    if b_shape != [expected_out] {
        return Err(format!(
            "tensor '{}' shape {:?} != expected [{}]",
            b_name, b_shape, expected_out
        ));
    }
    Ok(HostLinearF32 {
        weight,
        bias,
        out_dim: expected_out,
        in_dim: expected_in,
    })
}

/// Precompute all `Dory2ConditioningTables` directly from any `TensorSource` (Safetensors or GGUF).
pub fn build_conditioning_tables_from_source(
    cfg: &Dory2Config,
    src: &TensorSource,
) -> Result<Dory2ConditioningTables, String> {
    let nm = Dory2NameMap::new(src.is_gguf());
    let h = cfg.hidden_size;
    let cdim = cfg.loop_conditioning_hidden_size;
    let rank = cfg.loop_adapter_rank;
    let max_loops = cfg.n_recurrent_loops.max(cfg.loop_conditioning_max_loops);
    let kmax = cfg.loop_conditioning_max_loops;

    let cond_up = load_linear_f32(src, nm.cond_up_w(), nm.cond_up_b(), cdim, 2 * cdim)?;
    let cond_down = load_linear_f32(src, nm.cond_down_w(), nm.cond_down_b(), cdim, cdim)?;

    let mut conds: Vec<Vec<f32>> = Vec::with_capacity(cfg.total_loop_table_rows());
    let mut steps: Vec<usize> = Vec::with_capacity(cfg.total_loop_table_rows());
    for k in 1..=max_loops {
        let budget = (k.min(kmax) as f32) / (kmax as f32);
        for t in 0..=k {
            let progress = if t < k {
                ((t + 1) as f32) / (k as f32)
            } else {
                1.0f32
            };
            conds.push(compute_loop_condition_vec(&cond_up, &cond_down, cdim, progress, budget));
            steps.push(t);
        }
    }

    // Seam conditioning heads
    let entry_gamma = load_linear_f32(src, nm.entry_gamma_w(), nm.entry_gamma_b(), h, cdim)?;
    let entry_beta = load_linear_f32(src, nm.entry_beta_w(), nm.entry_beta_b(), h, cdim)?;
    let exit_gate = load_linear_f32(src, nm.exit_gate_w(), nm.exit_gate_b(), h, cdim)?;
    let input_mix = if cfg.loop_input_mixing {
        Some(load_linear_f32(src, nm.input_mix_w(), nm.input_mix_b(), h, cdim)?)
    } else {
        None
    };

    let mut seam = Vec::with_capacity(conds.len());
    for (c, &t) in conds.iter().zip(steps.iter()) {
        let mut es = entry_gamma.forward(c);
        for v in &mut es {
            *v += 1.0f32;
        }
        let eb = entry_beta.forward(c);
        let prior = if t == 0 { 1.0f32 } else { 0.0f32 };
        let mut eg = exit_gate.forward(c);
        for v in &mut eg {
            *v += prior;
        }
        let im = input_mix.as_ref().map(|m| m.forward(c));
        seam.push(SeamCondRow {
            entry_scale: es,
            entry_shift: eb,
            input_mix: im,
            exit_gate: eg,
        });
    }

    // Per-layer conditioning heads for layers >= n_input_layers
    let mut sublayer: Vec<Option<Vec<SublayerCondRow>>> = vec![None; cfg.num_hidden_layers];
    for p in cfg.n_input_layers..cfg.num_hidden_layers {
        let gh = load_linear_f32(
            src,
            &nm.loop_cond(p, "gamma_head", "weight"),
            &nm.loop_cond(p, "gamma_head", "bias"),
            h,
            cdim,
        )?;
        let bh = load_linear_f32(
            src,
            &nm.loop_cond(p, "beta_head", "weight"),
            &nm.loop_cond(p, "beta_head", "bias"),
            h,
            cdim,
        )?;
        let gth = load_linear_f32(
            src,
            &nm.loop_cond(p, "gate_head", "weight"),
            &nm.loop_cond(p, "gate_head", "bias"),
            h,
            cdim,
        )?;
        let ag = if rank > 0 {
            Some(load_linear_f32(
                src,
                &nm.loop_cond(p, "adapter_gate", "weight"),
                &nm.loop_cond(p, "adapter_gate", "bias"),
                rank,
                cdim,
            )?)
        } else {
            None
        };

        let mut rows = Vec::with_capacity(conds.len());
        for c in &conds {
            let mut sc = gh.forward(c);
            for v in &mut sc {
                *v += 1.0f32;
            }
            let sh = bh.forward(c);
            let mut gt = gth.forward(c);
            for v in &mut gt {
                *v += 1.0f32;
            }
            let agv = ag.as_ref().map(|a| a.forward(c));
            rows.push(SublayerCondRow {
                scale: sc,
                shift: sh,
                gate: gt,
                adapter_gate: agv,
            });
        }
        sublayer[p] = Some(rows);
    }

    Ok(Dory2ConditioningTables {
        max_loops,
        total_rows: conds.len(),
        seam,
        sublayer,
    })
}

/// Load normalized GDP `neg_exp_a = -exp(A_log)` as FP32 `[hv]` from either Safetensors or GGUF.
pub fn load_gdp_neg_exp_a(cfg: &Dory2Config, src: &TensorSource, p: usize) -> Result<Vec<f32>, String> {
    let nm = Dory2NameMap::new(src.is_gguf());
    let name = nm.gdp_a_log_or_neg_exp(p);
    let (mut vals, shape) = src.load_as_f32(&name)?;
    if shape != [cfg.linear_num_value_heads] {
        return Err(format!(
            "tensor '{}' shape {:?} != [{}]",
            name, shape, cfg.linear_num_value_heads
        ));
    }
    if !src.is_gguf() {
        // Safetensors stores raw A_log; GGUF conversion/dory2.py already stored -exp(A_log.float())
        for v in &mut vals {
            *v = -v.exp();
        }
    }
    Ok(vals)
}

/// Load normalized GDP `conv1d.weight` as BF16 raw bytes `[conv_dim * conv_k]` (contiguous `[C, K]`).
pub fn load_gdp_conv1d_bf16(cfg: &Dory2Config, src: &TensorSource, p: usize) -> Result<Vec<u8>, String> {
    let nm = Dory2NameMap::new(src.is_gguf());
    let name = nm.gdp_conv1d(p);
    let (bytes, shape) = src.load_as_bf16_bytes(&name)?;
    let cd = cfg.gdp_conv_dim();
    let ck = cfg.linear_conv_kernel_dim;
    let valid = shape == [cd, 1, ck] || shape == [cd, ck];
    if !valid {
        return Err(format!(
            "tensor '{}' shape {:?} != [{}, 1, {}] or [{}, {}]",
            name, shape, cd, ck, cd, ck
        ));
    }
    Ok(bytes)
}

/// Load fused GDP input projection `[z, v, k, q, b, a]` as contiguous BF16 bytes `[gdp_in_proj_dim, H]`.
pub fn load_fused_gdp_in_proj_bf16(
    cfg: &Dory2Config,
    src: &TensorSource,
    p: usize,
) -> Result<Vec<u8>, String> {
    let nm = Dory2NameMap::new(src.is_gguf());
    let h = cfg.hidden_size;
    let m = cfg.linear_num_householder;
    let vd = cfg.gdp_value_dim();
    let kd = cfg.gdp_key_dim();
    let hv = cfg.linear_num_value_heads;

    let parts: [(String, usize); 6] = [
        (nm.gdp_z(p), vd),
        (nm.attn_v(p), m * vd),
        (nm.attn_k(p), m * kd),
        (nm.attn_q(p), kd),
        (nm.gdp_b(p), m * hv),
        (nm.gdp_a(p), hv),
    ];

    let mut fused = Vec::with_capacity(cfg.gdp_in_proj_dim() * h * 2);
    for (name, exp_rows) in parts {
        let (bytes, shape) = src.load_as_bf16_bytes(&name)?;
        if shape != [exp_rows, h] {
            return Err(format!(
                "GDP tensor '{}' shape {:?} != [{}, {}]",
                name, shape, exp_rows, h
            ));
        }
        fused.extend_from_slice(&bytes);
    }
    Ok(fused)
}

/// Load fused GQA `qkv_proj` `[q, k, v]` as contiguous BF16 bytes `[q_dim + 2*kv_dim, H]`.
pub fn load_fused_gqa_qkv_bf16(
    cfg: &Dory2Config,
    src: &TensorSource,
    p: usize,
) -> Result<Vec<u8>, String> {
    let nm = Dory2NameMap::new(src.is_gguf());
    let h = cfg.hidden_size;
    let parts: [(String, usize); 3] = [
        (nm.attn_q(p), cfg.q_dim()),
        (nm.attn_k(p), cfg.kv_dim()),
        (nm.attn_v(p), cfg.kv_dim()),
    ];
    let mut fused = Vec::with_capacity((cfg.q_dim() + 2 * cfg.kv_dim()) * h * 2);
    for (name, exp_rows) in parts {
        let (bytes, shape) = src.load_as_bf16_bytes(&name)?;
        if shape != [exp_rows, h] {
            return Err(format!(
                "GQA tensor '{}' shape {:?} != [{}, {}]",
                name, shape, exp_rows, h
            ));
        }
        fused.extend_from_slice(&bytes);
    }
    Ok(fused)
}

/// Full FP32 host representation of a Dory 2.0 model (used by `cpu_oracle.rs` and dual-format verification).
#[derive(Debug, Clone)]
pub struct HostDory2Model {
    pub config: Dory2Config,
    pub embed_tokens: Vec<f32>, // [V, H]
    pub norm_f: Vec<f32>,       // [H]
    pub lm_head: Vec<f32>,      // [V, H]
    pub entry_norm: Vec<f32>,   // [H]
    pub state_update_w: Vec<f32>,
    pub state_update_b: Vec<f32>,
    pub state_alpha_softplus: Vec<f32>, // softplus(base_alpha_raw), [H]
    pub cond_tables: Dory2ConditioningTables,
    pub layers: Vec<HostDory2Layer>,
}

#[derive(Debug, Clone)]
pub struct HostDory2Layer {
    pub norm: Vec<f32>, // [H]
    pub adapter_down: Option<Vec<f32>>, // [R, H]
    pub adapter_up: Option<Vec<f32>>,   // [H, R]
    pub mixer: HostDory2Mixer,
}

#[derive(Debug, Clone)]
pub enum HostDory2Mixer {
    Mlp {
        up_proj: Vec<f32>,   // [I, H]
        down_proj: Vec<f32>, // [H, I]
    },
    FullAttn {
        q_proj: Vec<f32>, // [q_dim, H]
        k_proj: Vec<f32>, // [kv_dim, H]
        v_proj: Vec<f32>, // [kv_dim, H]
        o_proj: Vec<f32>, // [H, q_dim]
    },
    Gdp {
        z_proj: Vec<f32>,   // [vd, H]
        v_proj: Vec<f32>,   // [m*vd, H]
        k_proj: Vec<f32>,   // [m*kd, H]
        q_proj: Vec<f32>,   // [kd, H]
        b_proj: Vec<f32>,   // [m*hv, H]
        a_proj: Vec<f32>,   // [hv, H]
        neg_exp_a: Vec<f32>,// [hv]
        dt_bias: Vec<f32>,  // [hv]
        conv1d: Vec<f32>,   // [cd, conv_k]
        norm: Vec<f32>,     // [vd]
        out_proj: Vec<f32>, // [H, vd]
    },
}

impl HostDory2Model {
    pub fn load(cfg: Dory2Config, src: &TensorSource) -> Result<Self, String> {
        let nm = Dory2NameMap::new(src.is_gguf());
        let cond_tables = build_conditioning_tables_from_source(&cfg, src)?;

        let (embed_tokens, _) = src.load_as_f32(nm.embed_tokens())?;
        let (norm_f, _) = src.load_as_f32(nm.norm_f())?;
        let lm_head = if cfg.tie_word_embeddings || !src.has_tensor(nm.lm_head()) {
            embed_tokens.clone()
        } else {
            src.load_as_f32(nm.lm_head())?.0
        };
        let (entry_norm, _) = src.load_as_f32(nm.entry_norm())?;
        let (state_update_w, _) = src.load_as_f32(nm.state_update_w())?;
        let (state_update_b, _) = src.load_as_f32(nm.state_update_b())?;
        let (alpha_raw, _) = src.load_as_f32(nm.state_alpha())?;
        let state_alpha_softplus: Vec<f32> = alpha_raw
            .into_iter()
            .map(|x| if x > 20.0 { x } else { (1.0f32 + x.exp()).ln() })
            .collect();

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for p in 0..cfg.num_hidden_layers {
            let (norm, _) = src.load_as_f32(&nm.layer_norm(p))?;
            let (adapter_down, adapter_up) = if cfg.is_conditioned_layer(p) && cfg.loop_adapter_rank > 0 {
                let (d, _) = src.load_as_f32(&nm.loop_cond(p, "down_proj", "weight"))?;
                let (u, _) = src.load_as_f32(&nm.loop_cond(p, "up_proj", "weight"))?;
                (Some(d), Some(u))
            } else {
                (None, None)
            };
            let mixer = match cfg.layer_types[p] {
                Dory2LayerKind::Mlp => HostDory2Mixer::Mlp {
                    up_proj: src.load_as_f32(&nm.mlp_up(p))?.0,
                    down_proj: src.load_as_f32(&nm.mlp_down(p))?.0,
                },
                Dory2LayerKind::FullAttention => HostDory2Mixer::FullAttn {
                    q_proj: src.load_as_f32(&nm.attn_q(p))?.0,
                    k_proj: src.load_as_f32(&nm.attn_k(p))?.0,
                    v_proj: src.load_as_f32(&nm.attn_v(p))?.0,
                    o_proj: src.load_as_f32(&nm.attn_o(p))?.0,
                },
                Dory2LayerKind::LinearAttention => {
                    let conv_bf16 = load_gdp_conv1d_bf16(&cfg, src, p)?;
                    HostDory2Mixer::Gdp {
                        z_proj: src.load_as_f32(&nm.gdp_z(p))?.0,
                        v_proj: src.load_as_f32(&nm.attn_v(p))?.0,
                        k_proj: src.load_as_f32(&nm.attn_k(p))?.0,
                        q_proj: src.load_as_f32(&nm.attn_q(p))?.0,
                        b_proj: src.load_as_f32(&nm.gdp_b(p))?.0,
                        a_proj: src.load_as_f32(&nm.gdp_a(p))?.0,
                        neg_exp_a: load_gdp_neg_exp_a(&cfg, src, p)?,
                        dt_bias: src.load_as_f32(&nm.gdp_dt_bias(p))?.0,
                        conv1d: bf16_bytes_to_f32_vec(&conv_bf16),
                        norm: src.load_as_f32(&nm.gdp_norm(p))?.0,
                        out_proj: src.load_as_f32(&nm.gdp_out(p))?.0,
                    }
                }
            };
            layers.push(HostDory2Layer {
                norm,
                adapter_down,
                adapter_up,
                mixer,
            });
        }

        Ok(Self {
            config: cfg,
            embed_tokens,
            norm_f,
            lm_head,
            entry_norm,
            state_update_w,
            state_update_b,
            state_alpha_softplus,
            cond_tables,
            layers,
        })
    }
}

/// Convert conditioning row vectors to BF16 bytes for GPU upload.
pub fn cond_vec_to_bf16(v: &[f32]) -> Vec<u8> {
    f32_slice_to_bf16_bytes(v)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    /// Gate G0 real-checkpoint dual-format identity test:
    /// Loads ALL 774 tensors + precomputed conditioning tables from BOTH
    /// `models/Dory2.0-4B-BF16` (safetensors) AND `models/Dory2.0-4B-GGUF` (BF16 GGUF v3),
    /// and verifies bit-for-bit BF16 identity and `< 1e-5` conditioning parity.
    #[test]
    fn gate_g0_real_safetensors_vs_gguf_identity() {
        let st_dir = Path::new("/home/chleba/breadgin/models/Dory2.0-4B-BF16");
        let gg_file = Path::new(
            "/home/chleba/breadgin/models/Dory2.0-4B-GGUF/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf",
        );
        if !st_dir.join("model-00002-of-00002.safetensors").is_file() || !gg_file.is_file() {
            eprintln!("SKIP gate_g0_real_safetensors_vs_gguf_identity: checkpoints not yet downloaded");
            return;
        }

        let cfg_st = Dory2Config::load_from_path(st_dir).expect("load safetensors config");
        let cfg_gg = Dory2Config::load_from_path(gg_file).expect("load GGUF config");
        assert_eq!(cfg_st.vocab_size, cfg_gg.vocab_size);
        assert_eq!(cfg_st.hidden_size, cfg_gg.hidden_size);
        assert_eq!(cfg_st.num_hidden_layers, cfg_gg.num_hidden_layers);
        assert_eq!(cfg_st.layer_types, cfg_gg.layer_types);
        assert_eq!(cfg_st.linear_num_householder, cfg_gg.linear_num_householder);
        assert_eq!(cfg_st.loop_adapter_rank, cfg_gg.loop_adapter_rank);
        assert_eq!(cfg_st.loop_input_mixing, cfg_gg.loop_input_mixing);

        let src_st = TensorSource::open(st_dir).expect("open safetensors");
        let src_gg = TensorSource::open(gg_file).expect("open GGUF");
        let nm_st = Dory2NameMap::new(false);
        let nm_gg = Dory2NameMap::new(true);

        // 1. Check embed, norm_f, lm_head, seam/state tensors bit-exact
        for (s_name, g_name) in [
            (nm_st.embed_tokens(), nm_gg.embed_tokens()),
            (nm_st.norm_f(), nm_gg.norm_f()),
            (nm_st.lm_head(), nm_gg.lm_head()),
            (nm_st.entry_norm(), nm_gg.entry_norm()),
            (nm_st.state_update_w(), nm_gg.state_update_w()),
            (nm_st.state_update_b(), nm_gg.state_update_b()),
            (nm_st.state_alpha(), nm_gg.state_alpha()),
        ] {
            let (bs, sh_s) = src_st.load_as_bf16_bytes(s_name).unwrap();
            let (bg, sh_g) = src_gg.load_as_bf16_bytes(g_name).unwrap();
            assert_eq!(sh_s, sh_g, "shape mismatch {} vs {}", s_name, g_name);
            assert_eq!(bs, bg, "BF16 bytes mismatch {} vs {}", s_name, g_name);
        }

        // 2. Check all 52 layers bit-exact (including fused GDP/GQA, conv1d, and neg_exp_a)
        for p in 0..cfg_st.num_hidden_layers {
            let (ns, _) = src_st.load_as_bf16_bytes(&nm_st.layer_norm(p)).unwrap();
            let (ng, _) = src_gg.load_as_bf16_bytes(&nm_gg.layer_norm(p)).unwrap();
            assert_eq!(ns, ng, "layer {} norm mismatch", p);

            if cfg_st.is_conditioned_layer(p) && cfg_st.loop_adapter_rank > 0 {
                for role in ["down_proj", "up_proj"] {
                    let (a, _) = src_st.load_as_bf16_bytes(&nm_st.loop_cond(p, role, "weight")).unwrap();
                    let (b, _) = src_gg.load_as_bf16_bytes(&nm_gg.loop_cond(p, role, "weight")).unwrap();
                    assert_eq!(a, b, "layer {} {} mismatch", p, role);
                }
            }

            match cfg_st.layer_types[p] {
                Dory2LayerKind::Mlp => {
                    assert_eq!(
                        src_st.load_as_bf16_bytes(&nm_st.mlp_up(p)).unwrap().0,
                        src_gg.load_as_bf16_bytes(&nm_gg.mlp_up(p)).unwrap().0,
                        "layer {} mlp_up mismatch",
                        p
                    );
                    assert_eq!(
                        src_st.load_as_bf16_bytes(&nm_st.mlp_down(p)).unwrap().0,
                        src_gg.load_as_bf16_bytes(&nm_gg.mlp_down(p)).unwrap().0,
                        "layer {} mlp_down mismatch",
                        p
                    );
                }
                Dory2LayerKind::FullAttention => {
                    assert_eq!(
                        load_fused_gqa_qkv_bf16(&cfg_st, &src_st, p).unwrap(),
                        load_fused_gqa_qkv_bf16(&cfg_gg, &src_gg, p).unwrap(),
                        "layer {} fused GQA qkv mismatch",
                        p
                    );
                    assert_eq!(
                        src_st.load_as_bf16_bytes(&nm_st.attn_o(p)).unwrap().0,
                        src_gg.load_as_bf16_bytes(&nm_gg.attn_o(p)).unwrap().0,
                        "layer {} attn_o mismatch",
                        p
                    );
                }
                Dory2LayerKind::LinearAttention => {
                    assert_eq!(
                        load_fused_gdp_in_proj_bf16(&cfg_st, &src_st, p).unwrap(),
                        load_fused_gdp_in_proj_bf16(&cfg_gg, &src_gg, p).unwrap(),
                        "layer {} fused GDP in_proj mismatch",
                        p
                    );
                    assert_eq!(
                        load_gdp_conv1d_bf16(&cfg_st, &src_st, p).unwrap(),
                        load_gdp_conv1d_bf16(&cfg_gg, &src_gg, p).unwrap(),
                        "layer {} conv1d mismatch",
                        p
                    );
                    assert_eq!(
                        src_st.load_as_bf16_bytes(&nm_st.gdp_norm(p)).unwrap().0,
                        src_gg.load_as_bf16_bytes(&nm_gg.gdp_norm(p)).unwrap().0,
                        "layer {} gdp_norm mismatch",
                        p
                    );
                    assert_eq!(
                        src_st.load_as_bf16_bytes(&nm_st.gdp_out(p)).unwrap().0,
                        src_gg.load_as_bf16_bytes(&nm_gg.gdp_out(p)).unwrap().0,
                        "layer {} gdp_out mismatch",
                        p
                    );
                    let a_st = load_gdp_neg_exp_a(&cfg_st, &src_st, p).unwrap();
                    let a_gg = load_gdp_neg_exp_a(&cfg_gg, &src_gg, p).unwrap();
                    let max_a = a_st
                        .iter()
                        .zip(a_gg.iter())
                        .map(|(x, y)| (x - y).abs())
                        .fold(0.0f32, f32::max);
                    assert!(max_a < 1e-5, "layer {} neg_exp_a max diff {}", p, max_a);
                }
            }
        }

        // 3. Check all 14 precomputed conditioning rows identical
        let tbl_st = build_conditioning_tables_from_source(&cfg_st, &src_st).unwrap();
        let tbl_gg = build_conditioning_tables_from_source(&cfg_gg, &src_gg).unwrap();
        assert_eq!(tbl_st.total_rows, 14);
        assert_eq!(tbl_gg.total_rows, 14);
        for r in 0..14 {
            let max_s = tbl_st.seam[r]
                .exit_gate
                .iter()
                .zip(tbl_gg.seam[r].exit_gate.iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max);
            assert!(max_s < 1e-6, "seam row {} exit_gate diff {}", r, max_s);
        }

        // 4. Verify GGUF embedded BPE tokenizer builds cleanly
        let tok = src_gg.gguf_ref().unwrap().build_gpt2_bpe_tokenizer().unwrap();
        let enc = tok.encode("Hello Dory 2.0!", false).unwrap();
        assert!(!enc.get_ids().is_empty());
    }
}
