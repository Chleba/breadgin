//! Native Latent JEPA (Joint-Embedding Predictive Architecture) for NemoChonk-Nano-95B.
//!
//! Zero-overhead runtime design:
//! - **Midpoint latent `z_mid` (slot 38 — exact 21/40 midpoint)**: tapped directly from the
//!   inter-stage `XferLink` pinned host RAM buffer ALREADY copied on every step in `2x PP2`
//!   and `PP4` — zero extra GPU kernels and zero extra PCIe copies!
//! - **Final latent `z_final` (slot 71 — post-RMSNorm)**: tapped from `h_verify` / `d_final_h`
//!   (`~24 KB` D2H per verify step only when JEPA is active).
//! - **Bilinear Tangent Fiber JEPA Predictor + Latent Verifier / Spiral Detector (`JepaHead`)**:
//!   ~2.08M FP32 params (`8.3 MB` safetensors), runs on CPU in `<0.2 ms` every `check_every`
//!   (64) tokens (~0.03% overhead).
//! - **Active Inference Modes**:
//!   - `Off`: completely bypassed (single atomic bool check).
//!   - `Monitor`: computes and logs live `(p_success, p_spiral, tangent_margin)` without altering decode.
//!   - `SpiralBreaker`: detects `[THINK]` spirals via JEPA (`p_spiral >= spiral_thresh` for
//!     `consecutive_hits` checkpoints past `min_think_tokens`, or remaining budget <= `reserve_answer_tokens`)
//!     and cleanly injects `[/THINK]` (token `35`) so NemoChonk emits a complete answer/code block
//!     instead of dying at the token limit.
//!   - `GuardedBo2`: dispatches 2 parallel candidates across `2x PP2` replicas, scores both with
//!     `JepaHead` at `bo2_eval_tokens` (or first `[/THINK]` closure), cancels the losing replica,
//!     and completes the winner at zero extra wall-clock latency.

use crate::safetensors::{bf16_u16_to_f32, TensorMeta};
use memmap2::Mmap;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

/// Tekken v15 `[THINK]` and `[/THINK]` special token IDs in NemoChonk-Nano-95B.
pub const NEMOCHONK_THINK_START_ID: i32 = 34;
pub const NEMOCHONK_THINK_END_ID: i32 = 35;
pub const QWEN4_THINK_START_ID: i32 = 248_068;
pub const QWEN4_THINK_END_ID: i32 = 248_069;
pub const DORY2_THINK_START_ID: i32 = 12;
pub const DORY2_THINK_END_ID: i32 = 13;

/// Encode a little-endian `f32` slice to standard base64 for fast `/v1/jepa/extract` transport.
pub fn encode_f32_slice_b64(vals: &[f32]) -> String {
    use base64::Engine as _;
    let bytes = unsafe {
        std::slice::from_raw_parts(vals.as_ptr() as *const u8, vals.len() * 4)
    };
    base64::engine::general_purpose::STANDARD.encode(bytes)
}

/// Active JEPA inference policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JepaMode {
    Off,
    Monitor,
    SpiralBreaker,
    GuardedBo2,
    LatentRewind,
}

impl JepaMode {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "" | "off" | "none" | "disabled" => Ok(JepaMode::Off),
            "monitor" | "observe" | "shadow" => Ok(JepaMode::Monitor),
            "spiral_breaker" | "spiral-breaker" | "breaker" | "active" => {
                Ok(JepaMode::SpiralBreaker)
            }
            "guarded_bo2" | "guarded-bo2" | "bo2" | "parallel" => Ok(JepaMode::GuardedBo2),
            "latent_rewind" | "latent-rewind" | "rewind" => Ok(JepaMode::LatentRewind),
            other => Err(format!(
                "unsupported jepa_mode '{}' (expected: off, monitor, spiral_breaker, guarded_bo2, latent_rewind)",
                other
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            JepaMode::Off => "off",
            JepaMode::Monitor => "monitor",
            JepaMode::SpiralBreaker => "spiral_breaker",
            JepaMode::GuardedBo2 => "guarded_bo2",
            JepaMode::LatentRewind => "latent_rewind",
        }
    }

    #[inline]
    pub fn is_active(self) -> bool {
        !matches!(self, JepaMode::Off)
    }
}

/// Configuration loaded from `jepa_config.json` alongside `jepa_head.safetensors`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JepaConfig {
    #[serde(default = "default_hidden_size")]
    pub hidden_size: usize,
    #[serde(default = "default_latent_dim")]
    pub latent_dim: usize,
    #[serde(default = "default_fiber_rank")]
    pub fiber_rank: usize,
    #[serde(default = "default_mlp_hidden")]
    pub mlp_hidden: usize,
    #[serde(default = "default_ln_eps")]
    pub ln_eps: f32,
    /// Minimum `[THINK]` tokens before JEPA spiral trigger can fire.
    #[serde(default = "default_min_think_tokens")]
    pub min_think_tokens: usize,
    /// `p_spiral` threshold for JEPA spiral trigger.
    #[serde(default = "default_spiral_thresh")]
    pub spiral_thresh: f32,
    /// Consecutive checkpoints above `spiral_thresh` required to inject `[/THINK]`.
    #[serde(default = "default_consecutive_hits")]
    pub consecutive_hits: usize,
    /// Evaluate JEPA every N tokens inside `[THINK]`.
    #[serde(default = "default_check_every")]
    pub check_every: usize,
    /// Reserve this many output tokens at the end of `max_new` if still inside `[THINK]`.
    #[serde(default = "default_reserve_answer_tokens")]
    pub reserve_answer_tokens: usize,
    /// Only enforce `reserve_answer_tokens` when `max_new >= min_budget_for_reserve`.
    #[serde(default = "default_min_budget_for_reserve")]
    pub min_budget_for_reserve: usize,
    /// Token count at which `GuardedBo2` compares candidates and prunes the loser.
    #[serde(default = "default_bo2_eval_tokens")]
    pub bo2_eval_tokens: usize,
    /// EMA smoothing factor for recent-window latent state (`win = (1-a)*win + a*h`).
    #[serde(default = "default_win_ema_alpha")]
    pub win_ema_alpha: f32,
    /// Optional metadata recorded during training (val AUROCs, dataset size, etc.).
    #[serde(default)]
    pub val_success_auroc: Option<f32>,
    #[serde(default)]
    pub val_spiral_auroc: Option<f32>,
}

fn default_hidden_size() -> usize {
    3072
}
fn default_latent_dim() -> usize {
    256
}
fn default_fiber_rank() -> usize {
    32
}
fn default_mlp_hidden() -> usize {
    256
}
fn default_ln_eps() -> f32 {
    1e-5
}
fn default_min_think_tokens() -> usize {
    1024
}
fn default_spiral_thresh() -> f32 {
    0.82
}
fn default_consecutive_hits() -> usize {
    2
}
fn default_check_every() -> usize {
    64
}
fn default_reserve_answer_tokens() -> usize {
    768
}
fn default_min_budget_for_reserve() -> usize {
    1536
}
fn default_bo2_eval_tokens() -> usize {
    768
}
fn default_win_ema_alpha() -> f32 {
    1.0 / 64.0
}

impl Default for JepaConfig {
    fn default() -> Self {
        Self {
            hidden_size: default_hidden_size(),
            latent_dim: default_latent_dim(),
            fiber_rank: default_fiber_rank(),
            mlp_hidden: default_mlp_hidden(),
            ln_eps: default_ln_eps(),
            min_think_tokens: default_min_think_tokens(),
            spiral_thresh: default_spiral_thresh(),
            consecutive_hits: default_consecutive_hits(),
            check_every: default_check_every(),
            reserve_answer_tokens: default_reserve_answer_tokens(),
            min_budget_for_reserve: default_min_budget_for_reserve(),
            bo2_eval_tokens: default_bo2_eval_tokens(),
            win_ema_alpha: default_win_ema_alpha(),
            val_success_auroc: None,
            val_spiral_auroc: None,
        }
    }
}

/// Output of a single `JepaHead::score` evaluation.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct JepaScore {
    pub p_success: f32,
    pub p_spiral: f32,
    pub tangent_margin: f32,
    pub e_pos: f32,
    pub e_neg: f32,
    pub cos_win_mid: f32,
    pub cos_win_fin: f32,
    pub think_tokens: usize,
}

impl JepaScore {
    /// Composite utility used by `GuardedBo2` to pick the winning replica candidate.
    #[inline]
    pub fn bo2_utility(&self) -> f32 {
        self.p_success - 0.55 * self.p_spiral + 0.15 * self.tangent_margin
    }
}

/// Single 64-token checkpoint along a live `[THINK]` latent trajectory (B1 Step-PRM + B3 Physics).
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct JepaTrajectoryPoint {
    pub think_tokens: usize,
    pub utility: f32,
    pub delta_u: f32,
    pub p_success: f32,
    pub p_spiral: f32,
    pub tangent_margin: f32,
    pub causal_tortuosity: f32,
    pub causal_loop_sim: f32,
    pub causal_vel: f32,
    pub is_rewind_anchor: bool,
    pub is_cliff: bool,
}

/// Latest causal B3 zero-label temporal physics & B2 rewind state for `/dashboard` & 3D Atlas.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct JepaTemporalPhysics {
    pub causal_tortuosity: f32,
    pub causal_loop_sim: f32,
    pub causal_vel: f32,
    pub zero_label_spiral_index: f32,
    pub u_ema: f32,
    pub delta_u: f32,
    pub peak_utility: f32,
    pub peak_think_tokens: usize,
    pub cliff_drop: f32,
}

/// Live server telemetry counters for JEPA.
#[derive(Default)]
pub struct JepaTelemetry {
    pub checks_run: AtomicU64,
    pub spiral_breaks_jepa: AtomicU64,
    pub spiral_breaks_reserve: AtomicU64,
    pub bo2_runs: AtomicU64,
    pub bo2_prunes: AtomicU64,
    pub extracts_run: AtomicU64,
    pub rewinds_triggered: AtomicU64,
    pub rewinds_rescued: AtomicU64,
    pub ssl_zero_label_steps: AtomicU64,
    pub last_score: Mutex<Option<JepaScore>>,
    pub last_physics: Mutex<Option<JepaTemporalPhysics>>,
    pub trajectory: Mutex<Vec<JepaTrajectoryPoint>>,
}

/// JSON status returned by `GET /v1/jepa/status` and `/health`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JepaStatus {
    pub loaded: bool,
    pub jepa_dir: Option<String>,
    pub default_mode: JepaMode,
    pub num_params: usize,
    pub load_ms: f64,
    pub config: Option<JepaConfig>,
    pub checks_run: u64,
    pub spiral_breaks_jepa: u64,
    pub spiral_breaks_reserve: u64,
    pub bo2_runs: u64,
    pub bo2_prunes: u64,
    pub extracts_run: u64,
    pub rewinds_triggered: u64,
    pub rewinds_rescued: u64,
    pub ssl_zero_label_steps: u64,
    pub last_score: Option<JepaScore>,
    pub last_physics: Option<JepaTemporalPhysics>,
    pub trajectory: Vec<JepaTrajectoryPoint>,
}

/// Dense linear layer `[out_dim, in_dim]` + optional bias `[out_dim]` in FP32.
#[derive(Clone)]
struct LinearF32 {
    weight: Vec<f32>, // row-major [out_dim, in_dim]
    bias: Vec<f32>,   // [out_dim]
    out_dim: usize,
    in_dim: usize,
}

impl LinearF32 {
    fn forward(&self, x: &[f32], out: &mut [f32]) {
        debug_assert_eq!(x.len(), self.in_dim);
        debug_assert_eq!(out.len(), self.out_dim);
        let in_d = self.in_dim;
        for (o, out_v) in out.iter_mut().enumerate() {
            let row = &self.weight[o * in_d..(o + 1) * in_d];
            let mut acc0 = 0.0f32;
            let mut acc1 = 0.0f32;
            let mut acc2 = 0.0f32;
            let mut acc3 = 0.0f32;
            let chunks = in_d / 4;
            let mut i = 0usize;
            for _ in 0..chunks {
                acc0 += row[i] * x[i];
                acc1 += row[i + 1] * x[i + 1];
                acc2 += row[i + 2] * x[i + 2];
                acc3 += row[i + 3] * x[i + 3];
                i += 4;
            }
            let mut sum = (acc0 + acc1) + (acc2 + acc3);
            while i < in_d {
                sum += row[i] * x[i];
                i += 1;
            }
            *out_v = sum + self.bias[o];
        }
    }
}

/// LayerNorm affine parameters `[dim]`.
#[derive(Clone)]
struct LayerNormF32 {
    weight: Vec<f32>,
    bias: Vec<f32>,
    eps: f32,
}

impl LayerNormF32 {
    fn forward_in_place(&self, x: &mut [f32]) {
        let n = x.len() as f32;
        let mean: f32 = x.iter().copied().sum::<f32>() / n;
        let mut var = 0.0f32;
        for &v in x.iter() {
            let d = v - mean;
            var += d * d;
        }
        var /= n;
        let inv_std = 1.0 / (var + self.eps).sqrt();
        for ((v, &w), &b) in x.iter_mut().zip(self.weight.iter()).zip(self.bias.iter()) {
            *v = (*v - mean) * inv_std * w + b;
        }
    }
}

#[inline]
fn l2_normalize(src: &[f32], dst: &mut [f32]) {
    debug_assert_eq!(src.len(), dst.len());
    let mut sq = 0.0f32;
    for &v in src {
        sq += v * v;
    }
    let inv = if sq > 1e-12 { 1.0 / sq.sqrt() } else { 0.0 };
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d = s * inv;
    }
}

#[inline]
fn l2_normalize_in_place(v: &mut [f32]) {
    let mut sq = 0.0f32;
    for &x in v.iter() {
        sq += x * x;
    }
    let inv = if sq > 1e-12 { 1.0 / sq.sqrt() } else { 0.0 };
    for x in v.iter_mut() {
        *x *= inv;
    }
}

#[inline]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut acc = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        acc += x * y;
    }
    acc
}

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn silu_f32(x: f32) -> f32 {
    x * sigmoid_f32(x)
}

/// Convert IEEE 754 half-precision (`f16`) bits to `f32`.
#[inline]
fn f16_u16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let mant = (bits & 0x03ff) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        // subnormal
        let mut m = mant;
        let mut e = 127 - 14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03ff;
        return f32::from_bits(sign | (e << 23) | (m << 13));
    } else if exp == 31 {
        return f32::from_bits(sign | (0xff << 23) | (mant << 13));
    }
    f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
}

fn read_tensor_f32(
    mmap: &[u8],
    data_start: usize,
    tensors: &HashMap<String, TensorMeta>,
    name: &str,
    expected_shape: &[usize],
) -> Result<Vec<f32>, String> {
    let meta = tensors
        .get(name)
        .ok_or_else(|| format!("jepa_head.safetensors missing tensor '{}'", name))?;
    if meta.shape.as_slice() != expected_shape {
        return Err(format!(
            "jepa tensor '{}' shape {:?} != expected {:?}",
            name, meta.shape, expected_shape
        ));
    }
    let start = data_start + meta.data_offsets[0];
    let end = data_start + meta.data_offsets[1];
    if end > mmap.len() || start > end {
        return Err(format!("jepa tensor '{}' offsets out of bounds", name));
    }
    let raw = &mmap[start..end];
    let numel: usize = expected_shape.iter().product();
    match meta.dtype.as_str() {
        "F32" => {
            if raw.len() != numel * 4 {
                return Err(format!("jepa tensor '{}' byte len mismatch", name));
            }
            let mut out = Vec::with_capacity(numel);
            for chunk in raw.chunks_exact(4) {
                out.push(f32::from_le_bytes(chunk.try_into().unwrap()));
            }
            Ok(out)
        }
        "BF16" => {
            if raw.len() != numel * 2 {
                return Err(format!("jepa tensor '{}' byte len mismatch", name));
            }
            let mut out = Vec::with_capacity(numel);
            for chunk in raw.chunks_exact(2) {
                out.push(bf16_u16_to_f32(u16::from_le_bytes(chunk.try_into().unwrap())));
            }
            Ok(out)
        }
        "F16" => {
            if raw.len() != numel * 2 {
                return Err(format!("jepa tensor '{}' byte len mismatch", name));
            }
            let mut out = Vec::with_capacity(numel);
            for chunk in raw.chunks_exact(2) {
                out.push(f16_u16_to_f32(u16::from_le_bytes(chunk.try_into().unwrap())));
            }
            Ok(out)
        }
        other => Err(format!("jepa tensor '{}' unsupported dtype '{}'", name, other)),
    }
}

/// Loaded native Rust `NemoChonkJepaHead` (exact FP32 parity with PyTorch `NemoChonkJepaHead`).
#[derive(Clone)]
pub struct JepaHead {
    pub dir: PathBuf,
    pub config: JepaConfig,
    pub num_params: usize,
    pub load_ms: f64,

    // Shared latent encoders: ℝ^D -> LayerNorm(ℝ^H)
    proj_mid: LinearF32,
    ln_mid: LayerNormF32,
    proj_fin: LinearF32,
    ln_fin: LayerNormF32,

    // Bilinear Tangent Fiber JEPA predictors (pos = success manifold, neg = spiral/fail manifold)
    u_pos: LinearF32,      // [R, H]
    v_pos: LinearF32,      // [R, H]
    w_pred_pos: LinearF32, // [H, R]
    w_skip_pos: LinearF32, // [H, H] (bias = 0)

    u_neg: LinearF32,      // [R, H]
    v_neg: LinearF32,      // [R, H]
    w_pred_neg: LinearF32, // [H, R]
    w_skip_neg: LinearF32, // [H, H] (bias = 0)

    // Joint Verifier + Spiral MLP head: ℝ^{5*H + 9} -> SiLU(ℝ^M) -> (logit_success, logit_spiral)
    mlp1: LinearF32,     // [M, 5*H + 9]
    head_out: LinearF32, // [2, M]  (row 0 = logit_success, row 1 = logit_spiral)
}

impl JepaHead {
    /// Load `jepa_head.safetensors` (+ optional `jepa_config.json`) from `dir`.
    pub fn load(dir: &Path) -> Result<Self, String> {
        let t0 = std::time::Instant::now();
        let cfg_path = dir.join("jepa_config.json");
        let config: JepaConfig = if cfg_path.is_file() {
            let txt = std::fs::read_to_string(&cfg_path)
                .map_err(|e| format!("read {}: {}", cfg_path.display(), e))?;
            serde_json::from_str(&txt)
                .map_err(|e| format!("parse {}: {}", cfg_path.display(), e))?
        } else {
            JepaConfig::default()
        };

        let st_path = dir.join("jepa_head.safetensors");
        let file = File::open(&st_path)
            .map_err(|e| format!("open {}: {}", st_path.display(), e))?;
        let mmap = unsafe {
            Mmap::map(&file).map_err(|e| format!("mmap {}: {}", st_path.display(), e))?
        };
        if mmap.len() < 8 {
            return Err(format!("{} too small", st_path.display()));
        }
        let hdr_len = u64::from_le_bytes(mmap[0..8].try_into().unwrap()) as usize;
        let data_start = 8 + hdr_len;
        if data_start > mmap.len() {
            return Err(format!("{} corrupt header", st_path.display()));
        }
        let raw_hdr: serde_json::Value = serde_json::from_slice(&mmap[8..data_start])
            .map_err(|e| format!("parse safetensors header {}: {}", st_path.display(), e))?;
        let mut tensors = HashMap::new();
        if let Some(obj) = raw_hdr.as_object() {
            for (k, v) in obj {
                if k == "__metadata__" {
                    continue;
                }
                if let Ok(meta) = serde_json::from_value::<TensorMeta>(v.clone()) {
                    tensors.insert(k.clone(), meta);
                }
            }
        }

        let d = config.hidden_size;
        let h = config.latent_dim;
        let r = config.fiber_rank;
        let m = config.mlp_hidden;
        let feat_dim = 5 * h + 9;

        let load_linear = |prefix: &str, out_d: usize, in_d: usize, has_bias: bool| -> Result<LinearF32, String> {
            let weight = read_tensor_f32(&mmap, data_start, &tensors, &format!("{}.weight", prefix), &[out_d, in_d])?;
            let bias = if has_bias {
                read_tensor_f32(&mmap, data_start, &tensors, &format!("{}.bias", prefix), &[out_d])?
            } else {
                vec![0.0f32; out_d]
            };
            Ok(LinearF32 { weight, bias, out_dim: out_d, in_dim: in_d })
        };

        let proj_mid = load_linear("proj_mid", h, d, true)?;
        let ln_mid = LayerNormF32 {
            weight: read_tensor_f32(&mmap, data_start, &tensors, "ln_mid.weight", &[h])?,
            bias: read_tensor_f32(&mmap, data_start, &tensors, "ln_mid.bias", &[h])?,
            eps: config.ln_eps,
        };
        let proj_fin = load_linear("proj_fin", h, d, true)?;
        let ln_fin = LayerNormF32 {
            weight: read_tensor_f32(&mmap, data_start, &tensors, "ln_fin.weight", &[h])?,
            bias: read_tensor_f32(&mmap, data_start, &tensors, "ln_fin.bias", &[h])?,
            eps: config.ln_eps,
        };

        let u_pos = load_linear("u_pos", r, h, true)?;
        let v_pos = load_linear("v_pos", r, h, true)?;
        let w_pred_pos = load_linear("w_pred_pos", h, r, true)?;
        let w_skip_pos = load_linear("w_skip_pos", h, h, false)?;

        let u_neg = load_linear("u_neg", r, h, true)?;
        let v_neg = load_linear("v_neg", r, h, true)?;
        let w_pred_neg = load_linear("w_pred_neg", h, r, true)?;
        let w_skip_neg = load_linear("w_skip_neg", h, h, false)?;

        let mlp1 = load_linear("mlp1", m, feat_dim, true)?;
        let head_out = load_linear("head_out", 2, m, true)?;

        let num_params = (h * d + h + 2 * h) * 2
            + (2 * (r * h + r) + (h * r + h) + h * h) * 2
            + (m * feat_dim + m)
            + (2 * m + 2);
        let load_ms = (t0.elapsed().as_secs_f64() * 1e3 * 10.0).round() / 10.0;

        Ok(Self {
            dir: dir.to_path_buf(),
            config,
            num_params,
            load_ms,
            proj_mid,
            ln_mid,
            proj_fin,
            ln_fin,
            u_pos,
            v_pos,
            w_pred_pos,
            w_skip_pos,
            u_neg,
            v_neg,
            w_pred_neg,
            w_skip_neg,
            mlp1,
            head_out,
        })
    }

    /// Build the joint feature vector `[5*H + 9]` plus the scalar geometry terms
    /// (frozen encoders + bilinear tangent fiber predictors). Shared by `score`
    /// and the online shadow micro-trainer (`jepa_online`).
    pub fn build_features(
        &self,
        z_prompt_mid: &[f32],
        z_prompt_fin: &[f32],
        z_think_mid: &[f32],
        z_think_fin: &[f32],
        z_win_mid: &[f32],
        z_win_fin: &[f32],
        think_tokens: usize,
        max_new: usize,
    ) -> JepaFeatures {
        let d = self.config.hidden_size;
        let h = self.config.latent_dim;
        let r = self.config.fiber_rank;

        let mut pm = vec![0.0f32; d];
        let mut pf = vec![0.0f32; d];
        let mut tm = vec![0.0f32; d];
        let mut tf = vec![0.0f32; d];
        let mut wm = vec![0.0f32; d];
        let mut wf = vec![0.0f32; d];
        l2_normalize(z_prompt_mid, &mut pm);
        l2_normalize(z_prompt_fin, &mut pf);
        l2_normalize(z_think_mid, &mut tm);
        l2_normalize(z_think_fin, &mut tf);
        l2_normalize(z_win_mid, &mut wm);
        l2_normalize(z_win_fin, &mut wf);

        let cos_win_mid = dot_f32(&tm, &wm);
        let cos_win_fin = dot_f32(&tf, &wf);
        let cos_prompt_mid = dot_f32(&tm, &pm);
        let cos_prompt_fin = dot_f32(&tf, &pf);

        // Shared latent encoders
        let mut u_pm = vec![0.0f32; h];
        let mut u_tm = vec![0.0f32; h];
        let mut u_wm = vec![0.0f32; h];
        self.proj_mid.forward(&pm, &mut u_pm);
        self.ln_mid.forward_in_place(&mut u_pm);
        self.proj_mid.forward(&tm, &mut u_tm);
        self.ln_mid.forward_in_place(&mut u_tm);
        self.proj_mid.forward(&wm, &mut u_wm);
        self.ln_mid.forward_in_place(&mut u_wm);

        let mut u_tf = vec![0.0f32; h];
        let mut u_wf = vec![0.0f32; h];
        self.proj_fin.forward(&tf, &mut u_tf);
        self.ln_fin.forward_in_place(&mut u_tf);
        self.proj_fin.forward(&wf, &mut u_wf);
        self.ln_fin.forward_in_place(&mut u_wf);

        // Bilinear Tangent Fiber JEPA predictors (pos & neg)
        let mut a = vec![0.0f32; r];
        let mut b = vec![0.0f32; r];
        let mut prod = vec![0.0f32; r];
        let mut pred = vec![0.0f32; h];
        let mut skip = vec![0.0f32; h];

        self.u_pos.forward(&u_tm, &mut a);
        self.v_pos.forward(&u_pm, &mut b);
        for i in 0..r {
            prod[i] = a[i] * b[i];
        }
        self.w_pred_pos.forward(&prod, &mut pred);
        self.w_skip_pos.forward(&u_tm, &mut skip);
        for i in 0..h {
            pred[i] += skip[i];
        }
        l2_normalize_in_place(&mut pred);

        let mut u_tf_norm = u_tf.clone();
        l2_normalize_in_place(&mut u_tf_norm);
        let e_pos = dot_f32(&u_tf_norm, &pred);

        self.u_neg.forward(&u_tm, &mut a);
        self.v_neg.forward(&u_pm, &mut b);
        for i in 0..r {
            prod[i] = a[i] * b[i];
        }
        self.w_pred_neg.forward(&prod, &mut pred);
        self.w_skip_neg.forward(&u_tm, &mut skip);
        for i in 0..h {
            pred[i] += skip[i];
        }
        l2_normalize_in_place(&mut pred);
        let e_neg = dot_f32(&u_tf_norm, &pred);
        let tangent_margin = e_pos - e_neg;

        let frac_budget = if max_new > 0 {
            ((think_tokens as f32) / (max_new as f32)).min(1.5)
        } else {
            0.0
        };
        let log_think = ((1.0 + think_tokens as f32).ln()) / 9.0;

        // Build joint feature vector [5*H + 9]
        let mut feat = Vec::with_capacity(5 * h + 9);
        feat.extend_from_slice(&u_tm);
        feat.extend_from_slice(&u_tf);
        for i in 0..h {
            feat.push(u_wm[i] - u_tm[i]);
        }
        for i in 0..h {
            feat.push(u_wf[i] - u_tf[i]);
        }
        for i in 0..h {
            feat.push(u_tm[i] - u_pm[i]);
        }
        feat.push(e_pos);
        feat.push(e_neg);
        feat.push(tangent_margin);
        feat.push(cos_win_mid);
        feat.push(cos_win_fin);
        feat.push(cos_prompt_mid);
        feat.push(cos_prompt_fin);
        feat.push(frac_budget);
        feat.push(log_think);

        JepaFeatures {
            feat,
            tangent_margin,
            e_pos,
            e_neg,
            cos_win_mid,
            cos_win_fin,
            cos_prompt_mid,
            cos_prompt_fin,
        }
    }

    /// Encode a single 64-token block `(z_mid, z_fin)` into a unit-normalized `2*H` latent vector
    /// matching `jepa_v3_temporal_prm.py::encode_online_block` 1:1 (used for B3 causal temporal physics).
    pub fn encode_block_unit(&self, z_mid: &[f32], z_fin: &[f32]) -> Vec<f32> {
        let d = self.config.hidden_size;
        let h = self.config.latent_dim;
        let mut bm = vec![0.0f32; d];
        let mut bf = vec![0.0f32; d];
        l2_normalize(z_mid, &mut bm);
        l2_normalize(z_fin, &mut bf);
        let mut um = vec![0.0f32; h];
        let mut uf = vec![0.0f32; h];
        self.proj_mid.forward(&bm, &mut um);
        self.ln_mid.forward_in_place(&mut um);
        self.proj_fin.forward(&bf, &mut uf);
        self.ln_fin.forward_in_place(&mut uf);
        let mut s = Vec::with_capacity(2 * h);
        s.extend_from_slice(&um);
        s.extend_from_slice(&uf);
        l2_normalize_in_place(&mut s);
        s
    }

    /// Run exact Bilinear Tangent JEPA + Verifier/Spiral forward pass on CPU (`<0.2 ms`).
    pub fn score(
        &self,
        z_prompt_mid: &[f32],
        z_prompt_fin: &[f32],
        z_think_mid: &[f32],
        z_think_fin: &[f32],
        z_win_mid: &[f32],
        z_win_fin: &[f32],
        think_tokens: usize,
        max_new: usize,
    ) -> JepaScore {
        let m = self.config.mlp_hidden;
        let f = self.build_features(
            z_prompt_mid,
            z_prompt_fin,
            z_think_mid,
            z_think_fin,
            z_win_mid,
            z_win_fin,
            think_tokens,
            max_new,
        );
        let mut h1 = vec![0.0f32; m];
        self.mlp1.forward(&f.feat, &mut h1);
        for v in h1.iter_mut() {
            *v = silu_f32(*v);
        }
        let mut logits = [0.0f32; 2];
        self.head_out.forward(&h1, &mut logits);

        JepaScore {
            p_success: sigmoid_f32(logits[0]),
            p_spiral: sigmoid_f32(logits[1]),
            tangent_margin: f.tangent_margin,
            e_pos: f.e_pos,
            e_neg: f.e_neg,
            cos_win_mid: f.cos_win_mid,
            cos_win_fin: f.cos_win_fin,
            think_tokens,
        }
    }

    /// Clone out the trainable joint-MLP weights (mlp1 + head_out) for the
    /// online shadow micro-trainer.
    pub fn mlp_params(&self) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
        (
            self.mlp1.weight.clone(),
            self.mlp1.bias.clone(),
            self.head_out.weight.clone(),
            self.head_out.bias.clone(),
        )
    }

    /// Write trained joint-MLP weights back (shape-checked).
    pub fn set_mlp_params(
        &mut self,
        mlp1_w: &[f32],
        mlp1_b: &[f32],
        head_w: &[f32],
        head_b: &[f32],
    ) -> Result<(), String> {
        let m = self.config.mlp_hidden;
        let feat_dim = 5 * self.config.latent_dim + 9;
        if mlp1_w.len() != m * feat_dim || mlp1_b.len() != m {
            return Err("set_mlp_params: mlp1 shape mismatch".to_string());
        }
        if head_w.len() != 2 * m || head_b.len() != 2 {
            return Err("set_mlp_params: head_out shape mismatch".to_string());
        }
        self.mlp1.weight.copy_from_slice(mlp1_w);
        self.mlp1.bias.copy_from_slice(mlp1_b);
        self.head_out.weight.copy_from_slice(head_w);
        self.head_out.bias.copy_from_slice(head_b);
        Ok(())
    }

    /// Serialize every head tensor back to standard safetensors at `path`
    /// (used by the online shadow trainer to write candidate heads).
    pub fn save_safetensors_to(&self, path: &Path) -> Result<(), String> {
        let h = self.config.latent_dim;
        let d = self.config.hidden_size;
        let r = self.config.fiber_rank;
        let m = self.config.mlp_hidden;
        let specs: Vec<(&str, Vec<usize>, Vec<f32>)> = vec![
            ("proj_mid.weight", vec![h, d], self.proj_mid.weight.clone()),
            ("proj_mid.bias", vec![h], self.proj_mid.bias.clone()),
            ("ln_mid.weight", vec![h], self.ln_mid.weight.clone()),
            ("ln_mid.bias", vec![h], self.ln_mid.bias.clone()),
            ("proj_fin.weight", vec![h, d], self.proj_fin.weight.clone()),
            ("proj_fin.bias", vec![h], self.proj_fin.bias.clone()),
            ("ln_fin.weight", vec![h], self.ln_fin.weight.clone()),
            ("ln_fin.bias", vec![h], self.ln_fin.bias.clone()),
            ("u_pos.weight", vec![r, h], self.u_pos.weight.clone()),
            ("u_pos.bias", vec![r], self.u_pos.bias.clone()),
            ("v_pos.weight", vec![r, h], self.v_pos.weight.clone()),
            ("v_pos.bias", vec![r], self.v_pos.bias.clone()),
            ("w_pred_pos.weight", vec![h, r], self.w_pred_pos.weight.clone()),
            ("w_pred_pos.bias", vec![h], self.w_pred_pos.bias.clone()),
            ("w_skip_pos.weight", vec![h, h], self.w_skip_pos.weight.clone()),
            ("u_neg.weight", vec![r, h], self.u_neg.weight.clone()),
            ("u_neg.bias", vec![r], self.u_neg.bias.clone()),
            ("v_neg.weight", vec![r, h], self.v_neg.weight.clone()),
            ("v_neg.bias", vec![r], self.v_neg.bias.clone()),
            ("w_pred_neg.weight", vec![h, r], self.w_pred_neg.weight.clone()),
            ("w_pred_neg.bias", vec![h], self.w_pred_neg.bias.clone()),
            ("w_skip_neg.weight", vec![h, h], self.w_skip_neg.weight.clone()),
            ("mlp1.weight", vec![m, 5 * h + 9], self.mlp1.weight.clone()),
            ("mlp1.bias", vec![m], self.mlp1.bias.clone()),
            ("head_out.weight", vec![2, m], self.head_out.weight.clone()),
            ("head_out.bias", vec![2], self.head_out.bias.clone()),
        ];
        write_f32_safetensors(path, &specs)
    }

    /// Save the full head (safetensors + config JSON) into `dir`.
    pub fn save_to(&self, dir: &Path) -> Result<(), String> {
        std::fs::create_dir_all(dir).map_err(|e| format!("create {}: {}", dir.display(), e))?;
        self.save_safetensors_to(&dir.join("jepa_head.safetensors"))?;
        let cfg_path = dir.join("jepa_config.json");
        if self.dir.join("jepa_config.json").is_file() {
            std::fs::copy(self.dir.join("jepa_config.json"), &cfg_path)
                .map_err(|e| format!("copy config: {}", e))?;
        }
        Ok(())
    }
}

/// Feature bundle returned by `JepaHead::build_features`.
pub struct JepaFeatures {
    pub feat: Vec<f32>,
    pub tangent_margin: f32,
    pub e_pos: f32,
    pub e_neg: f32,
    pub cos_win_mid: f32,
    pub cos_win_fin: f32,
    pub cos_prompt_mid: f32,
    pub cos_prompt_fin: f32,
}

/// Write `(name, shape, f32 values)` tensors as standard safetensors.
pub fn write_f32_safetensors(
    path: &Path,
    specs: &[(&str, Vec<usize>, Vec<f32>)],
) -> Result<(), String> {
    let mut header_map = serde_json::Map::new();
    let mut blob: Vec<u8> = Vec::new();
    for (name, shape, vals) in specs {
        let start = blob.len();
        for v in vals {
            blob.extend_from_slice(&v.to_le_bytes());
        }
        let end = blob.len();
        header_map.insert(
            name.to_string(),
            serde_json::json!({
                "dtype": "F32",
                "shape": shape,
                "data_offsets": [start, end],
            }),
        );
    }
    let hdr_bytes = serde_json::to_vec(&serde_json::Value::Object(header_map))
        .map_err(|e| format!("header json: {}", e))?;
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| format!("create dir: {}", e))?;
        }
    }
    let mut f = File::create(path).map_err(|e| format!("create {}: {}", path.display(), e))?;
    f.write_all(&(hdr_bytes.len() as u64).to_le_bytes())
        .map_err(|e| format!("write hdr len: {}", e))?;
    f.write_all(&hdr_bytes).map_err(|e| format!("write hdr: {}", e))?;
    f.write_all(&blob).map_err(|e| format!("write blob: {}", e))?;
    Ok(())
}

/// Shared JEPA runtime holder (swappable via `/v1/jepa/load` & `/v1/jepa/unload`).
pub struct JepaRuntime {
    head: Mutex<Option<Arc<JepaHead>>>,
    default_mode: Mutex<JepaMode>,
    pub telemetry: JepaTelemetry,
}

impl JepaRuntime {
    pub fn new(head: Option<Arc<JepaHead>>, default_mode: JepaMode) -> Self {
        Self {
            head: Mutex::new(head),
            default_mode: Mutex::new(default_mode),
            telemetry: JepaTelemetry::default(),
        }
    }

    pub fn head(&self) -> Option<Arc<JepaHead>> {
        self.head.lock().unwrap().clone()
    }

    pub fn default_mode(&self) -> JepaMode {
        *self.default_mode.lock().unwrap()
    }

    pub fn set_default_mode(&self, mode: JepaMode) {
        *self.default_mode.lock().unwrap() = mode;
    }

    pub fn load_head(&self, dir: &Path, mode: Option<JepaMode>) -> Result<JepaStatus, String> {
        let h = Arc::new(JepaHead::load(dir)?);
        *self.head.lock().unwrap() = Some(h);
        if let Some(m) = mode {
            *self.default_mode.lock().unwrap() = m;
        } else if !self.default_mode().is_active() {
            *self.default_mode.lock().unwrap() = JepaMode::SpiralBreaker;
        }
        Ok(self.status())
    }

    pub fn unload_head(&self) -> JepaStatus {
        *self.head.lock().unwrap() = None;
        *self.default_mode.lock().unwrap() = JepaMode::Off;
        self.status()
    }

    pub fn status(&self) -> JepaStatus {
        let guard = self.head.lock().unwrap();
        let mode = *self.default_mode.lock().unwrap();
        let last_score = *self.telemetry.last_score.lock().unwrap();
        let last_physics = *self.telemetry.last_physics.lock().unwrap();
        let trajectory = self.telemetry.trajectory.lock().unwrap().clone();
        let (loaded, jepa_dir, num_params, load_ms, config) = match guard.as_ref() {
            Some(h) => (
                true,
                Some(h.dir.display().to_string()),
                h.num_params,
                h.load_ms,
                Some(h.config.clone()),
            ),
            None => (false, None, 0, 0.0, None),
        };
        JepaStatus {
            loaded,
            jepa_dir,
            default_mode: mode,
            num_params,
            load_ms,
            config,
            checks_run: self.telemetry.checks_run.load(Ordering::Relaxed),
            spiral_breaks_jepa: self.telemetry.spiral_breaks_jepa.load(Ordering::Relaxed),
            spiral_breaks_reserve: self.telemetry.spiral_breaks_reserve.load(Ordering::Relaxed),
            bo2_runs: self.telemetry.bo2_runs.load(Ordering::Relaxed),
            bo2_prunes: self.telemetry.bo2_prunes.load(Ordering::Relaxed),
            extracts_run: self.telemetry.extracts_run.load(Ordering::Relaxed),
            rewinds_triggered: self.telemetry.rewinds_triggered.load(Ordering::Relaxed),
            rewinds_rescued: self.telemetry.rewinds_rescued.load(Ordering::Relaxed),
            ssl_zero_label_steps: self.telemetry.ssl_zero_label_steps.load(Ordering::Relaxed),
            last_score,
            last_physics,
            trajectory,
        }
    }
}

// ---------------------------------------------------------------------------
// Zero-Overhead Hidden-State Taps (Span Extraction & Live Decode Tracking)
// ---------------------------------------------------------------------------

/// Collapse one `[h_res, dim]` BF16 wide-residual row into FP32 mean across `h_res` streams,
/// adding directly into `dst[..dim]` (exact match to `x.mean(dim=-2)` in PyTorch).
#[inline]
pub fn add_wide_residual_bf16_mean(src_u16: &[u16], h_res: usize, dim: usize, dst: &mut [f32]) {
    let inv_h = 1.0f32 / (h_res as f32);
    for r in 0..h_res {
        let row = &src_u16[r * dim..(r + 1) * dim];
        for (d_v, &b) in dst.iter_mut().zip(row.iter()) {
            *d_v += bf16_u16_to_f32(b) * inv_h;
        }
    }
}

/// Add one `[dim]` BF16 hidden row into `dst[..dim]` in FP32.
#[inline]
pub fn add_bf16_row(src_u16: &[u16], dst: &mut [f32]) {
    for (d_v, &b) in dst.iter_mut().zip(src_u16.iter()) {
        *d_v += bf16_u16_to_f32(b);
    }
}

/// Multi-span latent collector used by `POST /v1/jepa/extract` (single pipelined prefill pass!)
/// and by `prefill_only` when capturing the `[0..prompt_len)` anchor for live JEPA decode.
pub struct JepaSpanCollector {
    pub dim: usize,
    pub spans: Vec<(usize, usize)>,
    mid_sums: Mutex<Vec<(Vec<f32>, usize)>>,
    fin_sums: Mutex<Vec<(Vec<f32>, usize)>>,
}

impl JepaSpanCollector {
    pub fn new(dim: usize, spans: Vec<(usize, usize)>) -> Self {
        let n = spans.len();
        let mid_sums = (0..n).map(|_| (vec![0.0f32; dim], 0usize)).collect();
        let fin_sums = (0..n).map(|_| (vec![0.0f32; dim], 0usize)).collect();
        Self {
            dim,
            spans,
            mid_sums: Mutex::new(mid_sums),
            fin_sums: Mutex::new(fin_sums),
        }
    }

    /// Record `[s, h_res, dim]` BF16 wide-residual rows starting at token position `past_len`.
    pub fn record_mid_wide_bf16(&self, raw_u16: &[u16], s: usize, h_res: usize, past_len: usize) {
        let chunk_end = past_len + s;
        let stride = h_res * self.dim;
        let mut guard = self.mid_sums.lock().unwrap();
        for (idx, &(sp_lo, sp_hi)) in self.spans.iter().enumerate() {
            let lo = sp_lo.max(past_len);
            let hi = sp_hi.min(chunk_end);
            if lo >= hi {
                continue;
            }
            let (ref mut sum, ref mut cnt) = guard[idx];
            for pos in lo..hi {
                let row_i = pos - past_len;
                let slice = &raw_u16[row_i * stride..(row_i + 1) * stride];
                add_wide_residual_bf16_mean(slice, h_res, self.dim, sum);
                *cnt += 1;
            }
        }
    }

    /// Record `[s, dim]` BF16 post-RMSNorm final hidden rows starting at token position `past_len`.
    pub fn record_fin_bf16(&self, raw_u16: &[u16], s: usize, past_len: usize) {
        let chunk_end = past_len + s;
        let mut guard = self.fin_sums.lock().unwrap();
        for (idx, &(sp_lo, sp_hi)) in self.spans.iter().enumerate() {
            let lo = sp_lo.max(past_len);
            let hi = sp_hi.min(chunk_end);
            if lo >= hi {
                continue;
            }
            let (ref mut sum, ref mut cnt) = guard[idx];
            for pos in lo..hi {
                let row_i = pos - past_len;
                let slice = &raw_u16[row_i * self.dim..(row_i + 1) * self.dim];
                add_bf16_row(slice, sum);
                *cnt += 1;
            }
        }
    }

    /// Return finalized mean-pooled `(z_mid, z_fin, counts)` per requested span.
    pub fn finalize(&self) -> (Vec<Vec<f32>>, Vec<Vec<f32>>, Vec<usize>) {
        let mid_g = self.mid_sums.lock().unwrap();
        let fin_g = self.fin_sums.lock().unwrap();
        let mut z_mid = Vec::with_capacity(self.spans.len());
        let mut z_fin = Vec::with_capacity(self.spans.len());
        let mut counts = Vec::with_capacity(self.spans.len());
        for i in 0..self.spans.len() {
            let (ref ms, mc) = mid_g[i];
            let (ref fs, fc) = fin_g[i];
            let mut m_mean = ms.clone();
            if mc > 0 {
                let inv = 1.0 / (mc as f32);
                for v in m_mean.iter_mut() {
                    *v *= inv;
                }
            }
            let mut f_mean = fs.clone();
            if fc > 0 {
                let inv = 1.0 / (fc as f32);
                for v in f_mean.iter_mut() {
                    *v *= inv;
                }
            }
            // If topology has 1 stage (no inter-stage XferLink), fall back cleanly to z_fin
            if mc == 0 && fc > 0 {
                m_mean.copy_from_slice(&f_mean);
            }
            z_mid.push(m_mean);
            z_fin.push(f_mean);
            counts.push(fc.max(mc));
        }
        (z_mid, z_fin, counts)
    }
}

/// Per-slot lightweight live tap shared between `NemoChonkPipeline` and its stage workers.
/// When `decode_active == false` and `span_collector` is `None`, stage workers do ZERO work.
pub struct JepaSlotTap {
    pub dim: usize,
    decode_active: AtomicBool,
    span_active: AtomicBool,
    span_collector: Mutex<Option<Arc<JepaSpanCollector>>>,
    /// Last step's tapped hidden rows (`[s, dim]` FP32, `s <= 8`) from mid & final stages.
    mid_step: Mutex<Vec<f32>>,
    fin_step: Mutex<Vec<f32>>,
    /// Cached prompt-anchor latents (`z_prompt_mid`, `z_prompt_fin`) for prefix-cache hits.
    prompt_anchor: Mutex<Option<(Vec<f32>, Vec<f32>)>>,
}

impl JepaSlotTap {
    pub fn new(dim: usize) -> Self {
        Self {
            dim,
            decode_active: AtomicBool::new(false),
            span_active: AtomicBool::new(false),
            span_collector: Mutex::new(None),
            mid_step: Mutex::new(Vec::new()),
            fin_step: Mutex::new(Vec::new()),
            prompt_anchor: Mutex::new(None),
        }
    }

    #[inline]
    pub fn is_decode_active(&self) -> bool {
        self.decode_active.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn is_span_active(&self) -> bool {
        self.span_active.load(Ordering::Relaxed)
    }

    pub fn set_decode_active(&self, active: bool) {
        self.decode_active.store(active, Ordering::Release);
    }

    pub fn set_span_collector(&self, col: Option<Arc<JepaSpanCollector>>) {
        let active = col.is_some();
        *self.span_collector.lock().unwrap() = col;
        self.span_active.store(active, Ordering::Release);
    }

    pub fn get_span_collector(&self) -> Option<Arc<JepaSpanCollector>> {
        if !self.is_span_active() {
            return None;
        }
        self.span_collector.lock().unwrap().clone()
    }

    pub fn save_prompt_anchor(&self, z_mid: Vec<f32>, z_fin: Vec<f32>) {
        *self.prompt_anchor.lock().unwrap() = Some((z_mid, z_fin));
    }

    pub fn get_prompt_anchor(&self) -> Option<(Vec<f32>, Vec<f32>)> {
        self.prompt_anchor.lock().unwrap().clone()
    }

    pub fn clear_prompt_anchor(&self) {
        *self.prompt_anchor.lock().unwrap() = None;
    }

    /// Stage `mid_stage` calls this during decode (`s <= 8`) straight from `XferLink` pinned RAM.
    pub fn write_decode_mid_wide_bf16(&self, raw_u16: &[u16], s: usize, h_res: usize) {
        let mut g = self.mid_step.lock().unwrap();
        g.clear();
        g.resize(s * self.dim, 0.0f32);
        let stride = h_res * self.dim;
        for i in 0..s {
            let slice = &raw_u16[i * stride..(i + 1) * stride];
            add_wide_residual_bf16_mean(slice, h_res, self.dim, &mut g[i * self.dim..(i + 1) * self.dim]);
        }
    }

    /// Stage `last_stage` calls this during decode (`s <= 8`) from `h_verify` / `d_final_h`.
    pub fn write_decode_fin_bf16(&self, raw_u16: &[u16], s: usize) {
        let mut g = self.fin_step.lock().unwrap();
        g.clear();
        g.resize(s * self.dim, 0.0f32);
        for i in 0..s {
            let slice = &raw_u16[i * self.dim..(i + 1) * self.dim];
            add_bf16_row(slice, &mut g[i * self.dim..(i + 1) * self.dim]);
        }
    }

    /// Read the first `n_adv` rows of `(mid_step, fin_step)` into a callback without allocating.
    pub fn consume_decode_rows<F>(&self, n_adv: usize, mut f: F)
    where
        F: FnMut(&[f32], &[f32]),
    {
        let mid_g = self.mid_step.lock().unwrap();
        let fin_g = self.fin_step.lock().unwrap();
        let d = self.dim;
        let has_mid = mid_g.len() >= n_adv * d;
        let has_fin = fin_g.len() >= n_adv * d;
        if !has_fin {
            return;
        }
        for i in 0..n_adv {
            let f_row = &fin_g[i * d..(i + 1) * d];
            let m_row = if has_mid {
                &mid_g[i * d..(i + 1) * d]
            } else {
                f_row
            };
            f(m_row, f_row);
        }
    }
}

/// Decision returned by `JepaDecodeTracker` after each verified decode step.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SpiralDecision {
    Continue,
    BreakByJepa,
    BreakByReserve,
    /// B2 Latent Rewind: roll back KV/GDP state to peak healthy checkpoint `peak_gen_len`!
    RewindToPeak {
        peak_gen_len: usize,
        peak_think_tokens: usize,
        cliff_drop: f32,
    },
}

/// Lightweight CPU snapshot of `JepaDecodeTracker` at the peak healthy checkpoint `t*` (B2 Rewind).
#[derive(Clone)]
struct JepaPeakSnapshot {
    gen_len: usize,
    think_tokens: usize,
    think_mid_sum: Vec<f32>,
    think_fin_sum: Vec<f32>,
    win_mid: Vec<f32>,
    win_fin: Vec<f32>,
    s_history_len: usize,
    cum_path: f32,
    u_ema: f32,
}

/// Stateful per-request `[THINK]` trajectory monitor + B1 Step-PRM + B2 Latent Rewind + B3 Physics.
pub struct JepaDecodeTracker {
    pub head: Arc<JepaHead>,
    pub mode: JepaMode,
    pub max_new: usize,
    pub z_prompt_mid: Vec<f32>,
    pub z_prompt_fin: Vec<f32>,
    pub think_start_id: i32,
    pub think_end_id: i32,

    pub in_think: bool,
    pub saw_think_start: bool,
    pub closed_think: bool,
    pub think_tokens: usize,

    think_mid_sum: Vec<f32>,
    think_fin_sum: Vec<f32>,
    win_mid: Vec<f32>,
    win_fin: Vec<f32>,
    win_inited: bool,

    next_check_tok: usize,
    consecutive_spiral_hits: usize,
    consecutive_cliff_hits: usize,
    pub last_score: Option<JepaScore>,

    // B1 Step-PRM + B3 Zero-Label Temporal Physics state (100% causal)
    s_history: Vec<Vec<f32>>,
    cum_path: f32,
    u_ema: f32,
    u_inited: bool,
    pub last_physics: Option<JepaTemporalPhysics>,
    pub cur_gen_len: usize,

    // B2 Latent Rewind state
    peak_u: f32,
    peak_snapshot: Option<JepaPeakSnapshot>,
    pub rewinds_used: usize,
    pub max_rewinds: usize,
    pub cliff_thresh: f32,
    started_trajectory: bool,
}

impl JepaDecodeTracker {
    pub fn new(
        head: Arc<JepaHead>,
        mode: JepaMode,
        max_new: usize,
        z_prompt_mid: Vec<f32>,
        z_prompt_fin: Vec<f32>,
        prompt_ends_in_think: bool,
    ) -> Self {
        let d = head.config.hidden_size;
        let next_check = head.config.check_every.max(16);
        Self {
            head,
            mode,
            max_new,
            z_prompt_mid,
            z_prompt_fin,
            think_start_id: NEMOCHONK_THINK_START_ID,
            think_end_id: NEMOCHONK_THINK_END_ID,
            in_think: prompt_ends_in_think,
            saw_think_start: prompt_ends_in_think,
            closed_think: false,
            think_tokens: 0,
            think_mid_sum: vec![0.0f32; d],
            think_fin_sum: vec![0.0f32; d],
            win_mid: vec![0.0f32; d],
            win_fin: vec![0.0f32; d],
            win_inited: false,
            next_check_tok: next_check,
            consecutive_spiral_hits: 0,
            consecutive_cliff_hits: 0,
            last_score: None,
            s_history: Vec::new(),
            cum_path: 0.0,
            u_ema: 0.0,
            u_inited: false,
            last_physics: None,
            cur_gen_len: 0,
            peak_u: f32::NEG_INFINITY,
            peak_snapshot: None,
            rewinds_used: 0,
            max_rewinds: 2,
            cliff_thresh: 0.28,
            started_trajectory: false,
        }
    }

    /// Override the `[THINK]` / `[/THINK]` token IDs for non-NemoChonk families (e.g. Qwen4: 248068/248069).
    pub fn with_think_ids(mut self, start_id: i32, end_id: i32) -> Self {
        self.think_start_id = start_id;
        self.think_end_id = end_id;
        self
    }

    /// Keep `cur_gen_len` synced with the decode loop so B2 peak snapshots know exact `gen_ids` cut point.
    #[inline]
    pub fn set_gen_len(&mut self, gen_len: usize) {
        self.cur_gen_len = gen_len;
    }

    /// Observe one emitted token ID (updates `[THINK]` / `[/THINK]` state machine).
    #[inline]
    pub fn observe_token(&mut self, tok: i32) {
        if tok == self.think_start_id {
            self.in_think = true;
            self.saw_think_start = true;
            self.closed_think = false;
        } else if tok == self.think_end_id {
            self.in_think = false;
            self.closed_think = true;
        }
    }

    /// Accumulate a pre-pooled `n_toks`-token thinking block `(m_mean, f_mean)` (used by segmented Qwen4 JEPA).
    pub fn accumulate_block(&mut self, m_mean: &[f32], f_mean: &[f32], n_toks: usize) {
        if !self.in_think || n_toks == 0 {
            return;
        }
        let n_f = n_toks as f32;
        self.think_tokens += n_toks;
        for (s, &v) in self.think_mid_sum.iter_mut().zip(m_mean.iter()) {
            *s += v * n_f;
        }
        for (s, &v) in self.think_fin_sum.iter_mut().zip(f_mean.iter()) {
            *s += v * n_f;
        }
        self.win_mid.copy_from_slice(m_mean);
        self.win_fin.copy_from_slice(f_mean);
        self.win_inited = true;
    }

    /// Accumulate one accepted token's `(z_mid, z_fin)` hidden state while inside `[THINK]`.
    pub fn accumulate_latent(&mut self, m_row: &[f32], f_row: &[f32]) {
        if !self.in_think {
            return;
        }
        self.think_tokens += 1;
        for (s, &v) in self.think_mid_sum.iter_mut().zip(m_row.iter()) {
            *s += v;
        }
        for (s, &v) in self.think_fin_sum.iter_mut().zip(f_row.iter()) {
            *s += v;
        }
        if !self.win_inited {
            self.win_mid.copy_from_slice(m_row);
            self.win_fin.copy_from_slice(f_row);
            self.win_inited = true;
        } else {
            let a = self.head.config.win_ema_alpha;
            let oma = 1.0 - a;
            for (w, &v) in self.win_mid.iter_mut().zip(m_row.iter()) {
                *w = oma * (*w) + a * v;
            }
            for (w, &v) in self.win_fin.iter_mut().zip(f_row.iter()) {
                *w = oma * (*w) + a * v;
            }
        }
    }

    /// Mean-pooled replay snapshots `(z_think_mid, z_think_fin, z_win_mid, z_win_fin)`
    /// for the privacy-preserving ring buffer (think sums divided by `think_tokens`).
    pub fn latent_snapshots(&self) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
        let inv = if self.think_tokens > 0 {
            1.0 / (self.think_tokens as f32)
        } else {
            0.0
        };
        let z_tm: Vec<f32> = self.think_mid_sum.iter().map(|&v| v * inv).collect();
        let z_tf: Vec<f32> = self.think_fin_sum.iter().map(|&v| v * inv).collect();
        (z_tm, z_tf, self.win_mid.clone(), self.win_fin.clone())
    }

    /// B3 Zero-Label Self-Supervised Spiral Pseudo-Label for Online JEPA (`0.957–0.982` AUROC physics!).
    /// Returns high-confidence `Some(1)` (spiral) or `Some(0)` (clean) even when no explicit label exists.
    pub fn zero_label_spiral_label(&self) -> Option<i8> {
        let phys = self.last_physics?;
        if self.s_history.len() < 4 {
            return None;
        }
        if phys.zero_label_spiral_index >= 2.85 && phys.causal_loop_sim >= 0.85 {
            Some(1)
        } else if self.closed_think && phys.zero_label_spiral_index <= 1.35 {
            Some(0)
        } else {
            None
        }
    }

    /// Apply B2 Latent Rewind back to the saved peak healthy snapshot `t*` after KV/GDP prefill rollback.
    pub fn apply_rewind(&mut self, telemetry: &JepaTelemetry) -> bool {
        let snap = match self.peak_snapshot.clone() {
            Some(s) => s,
            None => return false,
        };
        self.think_tokens = snap.think_tokens;
        self.think_mid_sum = snap.think_mid_sum;
        self.think_fin_sum = snap.think_fin_sum;
        self.win_mid = snap.win_mid;
        self.win_fin = snap.win_fin;
        self.s_history.truncate(snap.s_history_len);
        self.cum_path = snap.cum_path;
        self.u_ema = snap.u_ema;
        self.cur_gen_len = snap.gen_len;
        self.in_think = true;
        self.closed_think = false;
        self.consecutive_spiral_hits = 0;
        self.consecutive_cliff_hits = 0;
        let check_every = self.head.config.check_every.max(16);
        self.next_check_tok = self.think_tokens + check_every;
        self.rewinds_used += 1;
        telemetry.rewinds_triggered.fetch_add(1, Ordering::Relaxed);
        // Mark the anchor point in telemetry trajectory for 3D Atlas / Dashboard sparkline!
        if let Ok(mut traj) = telemetry.trajectory.lock() {
            if let Some(pt) = traj.iter_mut().rev().find(|p| p.think_tokens <= snap.think_tokens) {
                pt.is_rewind_anchor = true;
            }
        }
        true
    }

    /// Compute current `JepaScore` + B1 Step-PRM `Delta U_k` + B3 Causal Temporal Physics (`<0.25 ms`).
    pub fn evaluate_now(&mut self, telemetry: &JepaTelemetry) -> Option<JepaScore> {
        if self.think_tokens == 0 {
            return None;
        }
        let inv = 1.0 / (self.think_tokens as f32);
        let z_tm: Vec<f32> = self.think_mid_sum.iter().map(|&v| v * inv).collect();
        let z_tf: Vec<f32> = self.think_fin_sum.iter().map(|&v| v * inv).collect();
        let score = self.head.score(
            &self.z_prompt_mid,
            &self.z_prompt_fin,
            &z_tm,
            &z_tf,
            &self.win_mid,
            &self.win_fin,
            self.think_tokens,
            self.max_new,
        );

        // B3 Causal Temporal Physics on unit-normalized encoded block `s_k`
        let s_k = self.head.encode_block_unit(&self.win_mid, &self.win_fin);
        let mut causal_vel = 0.0f32;
        let mut causal_tort = 0.0f32;
        let mut causal_loop = 0.0f32;
        if let Some(prev) = self.s_history.last() {
            let dot_prev = dot_f32(&s_k, prev);
            causal_vel = (1.0 - dot_prev).max(0.0);
            let mut sq_step = 0.0f32;
            for (&a, &b) in s_k.iter().zip(prev.iter()) {
                let df = a - b;
                sq_step += df * df;
            }
            self.cum_path += sq_step.sqrt();
            if let Some(first) = self.s_history.first() {
                let mut sq_net = 0.0f32;
                for (&a, &b) in s_k.iter().zip(first.iter()) {
                    let df = a - b;
                    sq_net += df * df;
                }
                let net_d = sq_net.sqrt() + 1e-4;
                causal_tort = (1.0 + self.cum_path / net_d).ln();
            }
        }
        if self.s_history.len() >= 3 {
            let mut best = f32::NEG_INFINITY;
            for past in &self.s_history[..self.s_history.len() - 2] {
                let sim = dot_f32(&s_k, past);
                if sim > best {
                    best = sim;
                }
            }
            if best.is_finite() {
                causal_loop = best;
            }
        }
        self.s_history.push(s_k);
        let zero_lbl_spi = causal_tort + 1.5 * causal_loop - 1.0 * causal_vel;

        // B1 Step-PRM causal EMA utility & Delta-U_k
        let u_raw = score.bo2_utility();
        let prev_u = if self.u_inited { self.u_ema } else { u_raw };
        let u_now = if self.u_inited {
            0.5 * u_raw + 0.5 * self.u_ema
        } else {
            u_raw
        };
        let delta_u = if self.u_inited { u_now - prev_u } else { 0.0 };
        self.u_ema = u_now;
        self.u_inited = true;

        // Track peak healthy anchor `t*` for B2 Latent Rewind (after at least 128 think tokens)
        let mut is_new_peak = false;
        if self.think_tokens >= 128 && u_now > self.peak_u {
            self.peak_u = u_now;
            is_new_peak = true;
            self.peak_snapshot = Some(JepaPeakSnapshot {
                gen_len: self.cur_gen_len,
                think_tokens: self.think_tokens,
                think_mid_sum: self.think_mid_sum.clone(),
                think_fin_sum: self.think_fin_sum.clone(),
                win_mid: self.win_mid.clone(),
                win_fin: self.win_fin.clone(),
                s_history_len: self.s_history.len(),
                cum_path: self.cum_path,
                u_ema: u_now,
            });
        }
        let cliff_drop = if self.peak_u.is_finite() {
            (self.peak_u - u_now).max(0.0)
        } else {
            0.0
        };
        let peak_tok = self.peak_snapshot.as_ref().map(|s| s.think_tokens).unwrap_or(0);
        let phys = JepaTemporalPhysics {
            causal_tortuosity: causal_tort,
            causal_loop_sim: causal_loop,
            causal_vel,
            zero_label_spiral_index: zero_lbl_spi,
            u_ema: u_now,
            delta_u,
            peak_utility: if self.peak_u.is_finite() { self.peak_u } else { u_now },
            peak_think_tokens: peak_tok,
            cliff_drop,
        };
        self.last_physics = Some(phys);
        self.last_score = Some(score);

        telemetry.checks_run.fetch_add(1, Ordering::Relaxed);
        *telemetry.last_score.lock().unwrap() = Some(score);
        *telemetry.last_physics.lock().unwrap() = Some(phys);
        if let Ok(mut traj) = telemetry.trajectory.lock() {
            if !self.started_trajectory {
                traj.clear();
                self.started_trajectory = true;
            }
            traj.push(JepaTrajectoryPoint {
                think_tokens: self.think_tokens,
                utility: u_now,
                delta_u,
                p_success: score.p_success,
                p_spiral: score.p_spiral,
                tangent_margin: score.tangent_margin,
                causal_tortuosity: causal_tort,
                causal_loop_sim: causal_loop,
                causal_vel,
                is_rewind_anchor: is_new_peak && self.mode == JepaMode::LatentRewind,
                is_cliff: cliff_drop >= self.cliff_thresh || score.p_spiral >= self.head.config.spiral_thresh,
            });
            if traj.len() > 64 {
                let excess = traj.len() - 64;
                traj.drain(0..excess);
            }
        }
        Some(score)
    }

    /// Check whether we should rewind (`B2`) or break out of `[THINK]` right now after emitting `total_gen_tokens`.
    pub fn maybe_check_spiral(
        &mut self,
        total_gen_tokens: usize,
        telemetry: &JepaTelemetry,
    ) -> SpiralDecision {
        self.cur_gen_len = total_gen_tokens;
        if !self.in_think || self.closed_think {
            return SpiralDecision::Continue;
        }
        let check_every = self.head.config.check_every.max(16);
        let min_think_tokens = self.head.config.min_think_tokens;
        let spiral_thresh = self.head.config.spiral_thresh;
        let consecutive_hits = self.head.config.consecutive_hits.max(1);
        let min_budget_for_reserve = self.head.config.min_budget_for_reserve;
        let reserve_answer_tokens = self.head.config.reserve_answer_tokens;

        // 1. Periodic JEPA latent scoring
        if self.think_tokens >= self.next_check_tok {
            while self.next_check_tok <= self.think_tokens {
                self.next_check_tok += check_every;
            }
            if let Some(sc) = self.evaluate_now(telemetry) {
                if self.think_tokens >= min_think_tokens && sc.p_spiral >= spiral_thresh {
                    self.consecutive_spiral_hits += 1;
                } else {
                    self.consecutive_spiral_hits = 0;
                }

                // B2 Latent Rewind cliff check (only in LatentRewind mode, when past peak by >= 192 tok)
                let phys = self.last_physics.unwrap_or_default();
                let past_peak = self.think_tokens >= phys.peak_think_tokens.saturating_add(192);
                if self.mode == JepaMode::LatentRewind && past_peak && phys.cliff_drop >= self.cliff_thresh {
                    self.consecutive_cliff_hits += 1;
                } else {
                    self.consecutive_cliff_hits = 0;
                }

                let trigger_rewind = self.mode == JepaMode::LatentRewind
                    && self.rewinds_used < self.max_rewinds
                    && (self.consecutive_cliff_hits >= consecutive_hits
                        || self.consecutive_spiral_hits >= consecutive_hits)
                    && self.max_new.saturating_sub(total_gen_tokens) > reserve_answer_tokens + 384;
                if trigger_rewind {
                    if let Some(ref snap) = self.peak_snapshot {
                        if snap.gen_len < total_gen_tokens {
                            return SpiralDecision::RewindToPeak {
                                peak_gen_len: snap.gen_len,
                                peak_think_tokens: snap.think_tokens,
                                cliff_drop: phys.cliff_drop,
                            };
                        }
                    }
                }

                if matches!(
                    self.mode,
                    JepaMode::SpiralBreaker | JepaMode::GuardedBo2 | JepaMode::LatentRewind
                ) && self.consecutive_spiral_hits >= consecutive_hits
                {
                    telemetry.spiral_breaks_jepa.fetch_add(1, Ordering::Relaxed);
                    return SpiralDecision::BreakByJepa;
                }
            }
        }

        // 2. Hard reserve-answer floor (never die inside [THINK] with 0 answer tokens!)
        if matches!(
            self.mode,
            JepaMode::SpiralBreaker | JepaMode::GuardedBo2 | JepaMode::LatentRewind
        ) && self.max_new >= min_budget_for_reserve
            && self.max_new.saturating_sub(total_gen_tokens) <= reserve_answer_tokens
        {
            let _ = self.evaluate_now(telemetry);
            telemetry
                .spiral_breaks_reserve
                .fetch_add(1, Ordering::Relaxed);
            return SpiralDecision::BreakByReserve;
        }

        SpiralDecision::Continue
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::safetensors::f32_to_bf16_u16;
    use std::io::Write;

    /// Build a deterministic synthetic `JepaHead` saved as real safetensors + config JSON and
    /// verify exact load round-trip, finite probabilities, and `SpiralBreaker` state machine.
    fn write_synthetic_jepa_dir(dir: &Path, spiral_bias: f32) {
        std::fs::create_dir_all(dir).unwrap();
        let cfg = JepaConfig {
            hidden_size: 8,
            latent_dim: 4,
            fiber_rank: 2,
            mlp_hidden: 4,
            min_think_tokens: 32,
            spiral_thresh: 0.80,
            consecutive_hits: 2,
            check_every: 16,
            reserve_answer_tokens: 64,
            min_budget_for_reserve: 256,
            ..JepaConfig::default()
        };
        std::fs::write(
            dir.join("jepa_config.json"),
            serde_json::to_string_pretty(&cfg).unwrap(),
        )
        .unwrap();

        let d = cfg.hidden_size;
        let h = cfg.latent_dim;
        let r = cfg.fiber_rank;
        let m = cfg.mlp_hidden;
        let feat = 5 * h + 9;

        let mut specs: Vec<(&str, Vec<usize>, Vec<f32>)> = vec![
            (
                "proj_mid.weight",
                vec![h, d],
                (0..h * d).map(|i| 0.1 + 0.03 * ((i % 7) as f32)).collect(),
            ),
            ("proj_mid.bias", vec![h], vec![0.0; h]),
            ("ln_mid.weight", vec![h], vec![1.0; h]),
            ("ln_mid.bias", vec![h], vec![0.0; h]),
            (
                "proj_fin.weight",
                vec![h, d],
                (0..h * d).map(|i| 0.15 - 0.02 * ((i % 5) as f32)).collect(),
            ),
            ("proj_fin.bias", vec![h], vec![0.0; h]),
            ("ln_fin.weight", vec![h], vec![1.0; h]),
            ("ln_fin.bias", vec![h], vec![0.0; h]),
            ("u_pos.weight", vec![r, h], vec![0.2; r * h]),
            ("u_pos.bias", vec![r], vec![0.0; r]),
            ("v_pos.weight", vec![r, h], vec![0.2; r * h]),
            ("v_pos.bias", vec![r], vec![0.0; r]),
            ("w_pred_pos.weight", vec![h, r], vec![0.3; h * r]),
            ("w_pred_pos.bias", vec![h], vec![0.0; h]),
            ("w_skip_pos.weight", vec![h, h], vec![0.05; h * h]),
            ("u_neg.weight", vec![r, h], vec![-0.2; r * h]),
            ("u_neg.bias", vec![r], vec![0.0; r]),
            ("v_neg.weight", vec![r, h], vec![0.2; r * h]),
            ("v_neg.bias", vec![r], vec![0.0; r]),
            ("w_pred_neg.weight", vec![h, r], vec![-0.3; h * r]),
            ("w_pred_neg.bias", vec![h], vec![0.0; h]),
            ("w_skip_neg.weight", vec![h, h], vec![-0.05; h * h]),
            ("mlp1.weight", vec![m, feat], vec![0.01; m * feat]),
            ("mlp1.bias", vec![m], vec![0.0; m]),
            ("head_out.weight", vec![2, m], vec![0.0; 2 * m]),
            ("head_out.bias", vec![2], vec![0.5, spiral_bias]),
        ];

        // Serialize standard safetensors binary
        let mut header_map = serde_json::Map::new();
        let mut blob: Vec<u8> = Vec::new();
        for (name, shape, vals) in specs.drain(..) {
            let start = blob.len();
            for v in vals {
                blob.extend_from_slice(&v.to_le_bytes());
            }
            let end = blob.len();
            header_map.insert(
                name.to_string(),
                serde_json::json!({
                    "dtype": "F32",
                    "shape": shape,
                    "data_offsets": [start, end],
                }),
            );
        }
        let hdr_bytes = serde_json::to_vec(&serde_json::Value::Object(header_map)).unwrap();
        let mut f = File::create(dir.join("jepa_head.safetensors")).unwrap();
        f.write_all(&(hdr_bytes.len() as u64).to_le_bytes()).unwrap();
        f.write_all(&hdr_bytes).unwrap();
        f.write_all(&blob).unwrap();
    }

    #[test]
    fn jepa_safetensors_load_and_score() {
        let dir = std::env::temp_dir().join("breadgin_jepa_unit_test_1");
        let _ = std::fs::remove_dir_all(&dir);
        write_synthetic_jepa_dir(&dir, 2.5);
        let head = JepaHead::load(&dir).expect("load synthetic jepa");
        let z = vec![1.0, 2.0, -1.0, 0.5, 0.25, -0.5, 1.5, -0.25];
        let sc = head.score(&z, &z, &z, &z, &z, &z, 128, 4096);
        assert!((sc.p_success - sigmoid_f32(0.5)).abs() < 1e-5);
        assert!((sc.p_spiral - sigmoid_f32(2.5)).abs() < 1e-5);
        assert!(sc.tangent_margin.is_finite());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn jepa_spiral_breaker_triggers_after_two_hits_past_min_think() {
        let dir = std::env::temp_dir().join("breadgin_jepa_unit_test_2");
        let _ = std::fs::remove_dir_all(&dir);
        write_synthetic_jepa_dir(&dir, 3.0); // sigmoid(3.0) ~= 0.952 > 0.80
        let head = Arc::new(JepaHead::load(&dir).unwrap());
        let tel = JepaTelemetry::default();
        let z = vec![1.0; 8];
        let mut tr = JepaDecodeTracker::new(
            head,
            JepaMode::SpiralBreaker,
            1024,
            z.clone(),
            z.clone(),
            false,
        );
        tr.observe_token(NEMOCHONK_THINK_START_ID);
        let mut triggered_at = None;
        for step in 1..=80 {
            tr.accumulate_latent(&z, &z);
            let dec = tr.maybe_check_spiral(step, &tel);
            if dec == SpiralDecision::BreakByJepa {
                triggered_at = Some(step);
                break;
            }
        }
        // Checkpoints at 16 (<32: ignore), 32 (hit #1), 48 (hit #2 -> break!)
        assert_eq!(triggered_at, Some(48));
        assert_eq!(tel.spiral_breaks_jepa.load(Ordering::Relaxed), 1);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn jepa_span_collector_exact_multi_chunk_mean() {
        let col = JepaSpanCollector::new(4, vec![(0, 2), (1, 4)]);
        // Chunk 0: tokens 0..2, h_res=3, dim=4
        let mut chunk0_mid = Vec::new();
        for tok in 0..2 {
            for r in 0..3 {
                for c in 0..4 {
                    let val = (tok * 10 + r + c) as f32;
                    chunk0_mid.push(f32_to_bf16_u16(val));
                }
            }
        }
        let mut chunk0_fin = Vec::new();
        for tok in 0..2 {
            for c in 0..4 {
                chunk0_fin.push(f32_to_bf16_u16((tok * 100 + c) as f32));
            }
        }
        col.record_mid_wide_bf16(&chunk0_mid, 2, 3, 0);
        col.record_fin_bf16(&chunk0_fin, 2, 0);

        // Chunk 1: tokens 2..4
        let mut chunk1_mid = Vec::new();
        for tok in 2..4 {
            for r in 0..3 {
                for c in 0..4 {
                    let val = (tok * 10 + r + c) as f32;
                    chunk1_mid.push(f32_to_bf16_u16(val));
                }
            }
        }
        let mut chunk1_fin = Vec::new();
        for tok in 2..4 {
            for c in 0..4 {
                chunk1_fin.push(f32_to_bf16_u16((tok * 100 + c) as f32));
            }
        }
        col.record_mid_wide_bf16(&chunk1_mid, 2, 3, 2);
        col.record_fin_bf16(&chunk1_fin, 2, 2);

        let (zm, zf, cnts) = col.finalize();
        assert_eq!(cnts, vec![2, 3]);
        // Span (0, 2) mid col 0: tok0 mean(0,1,2)=1, tok1 mean(10,11,12)=11 -> avg = 6.0
        assert!((zm[0][0] - 6.0).abs() < 0.05);
        // Span (1, 4) fin col 0: mean(100, 200, 300) = 200.0
        assert!((zf[1][0] - 200.0).abs() < 1.0);
    }

    #[test]
    fn jepa_b2_latent_rewind_peak_snapshot_and_rollback() {
        let dir = std::env::temp_dir().join(format!(
            "breadgin_jepa_rewind_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        write_synthetic_jepa_dir(&dir, 4.0); // high p_spiral -> triggers after min_think_tokens
        let head = Arc::new(JepaHead::load(&dir).unwrap());
        let tel = JepaTelemetry::default();
        let mut tr = JepaDecodeTracker::new(
            head,
            JepaMode::LatentRewind,
            4096,
            vec![1.0; 8],
            vec![1.0; 8],
            true,
        );
        // Feed 160 tokens so peak snapshot is captured at >= 128 tok, then spiral hits fire -> RewindToPeak!
        let mut saw_rewind = None;
        for step in 1..=260 {
            let v = vec![0.5 + (step as f32) * 0.001; 8];
            tr.accumulate_latent(&v, &v);
            let dec = tr.maybe_check_spiral(step, &tel);
            if let SpiralDecision::RewindToPeak {
                peak_gen_len,
                peak_think_tokens,
                ..
            } = dec
            {
                saw_rewind = Some((peak_gen_len, peak_think_tokens));
                break;
            }
        }
        let (p_gen, p_tok) = saw_rewind.expect("LatentRewind must trigger RewindToPeak on spiral");
        assert!(p_tok >= 128 && p_gen < 260, "peak=({p_gen}, {p_tok})");
        assert!(tr.apply_rewind(&tel));
        assert_eq!(tr.rewinds_used, 1);
        assert_eq!(tr.think_tokens, p_tok);
        assert_eq!(tel.rewinds_triggered.load(Ordering::Relaxed), 1);
        let traj = tel.trajectory.lock().unwrap();
        assert!(traj.iter().any(|p| p.is_rewind_anchor));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn jepa_b3_causal_temporal_physics_and_trajectory() {
        let dir = std::env::temp_dir().join(format!(
            "breadgin_jepa_b3_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        write_synthetic_jepa_dir(&dir, -2.0);
        let head = Arc::new(JepaHead::load(&dir).unwrap());
        let tel = JepaTelemetry::default();
        let mut tr = JepaDecodeTracker::new(
            head,
            JepaMode::Monitor,
            4096,
            vec![1.0; 8],
            vec![1.0; 8],
            true,
        );
        // Feed 160 tokens of identical repeating hidden states -> high causal_loop_sim & low velocity!
        for step in 1..=160 {
            let v = vec![1.0, 0.2, -0.3, 0.4, 0.5, -0.1, 0.7, 0.2];
            tr.accumulate_latent(&v, &v);
            let _ = tr.maybe_check_spiral(step, &tel);
        }
        let phys = tr.last_physics.expect("B3 temporal physics must populate");
        assert!(phys.causal_vel.is_finite() && phys.causal_vel < 0.05);
        assert!(phys.causal_loop_sim > 0.95);
        assert!(!tel.trajectory.lock().unwrap().is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
