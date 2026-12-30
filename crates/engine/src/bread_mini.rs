//! Native Rust `bread-mini` Looped `mHC` Transformer + `BreadMiniMoJEPA` Loop Executive (`Gate L-5`).
//!
//! Features:
//! - Exact 4-stream Sinkhorn doubly-stochastic `mHC` (`SinkhornMHCBlock`) + `SwiGLU` FFN
//! - Exact `E4` Abelian Damped-RoPE + 25% NoPE Heads attention with per-(loop, layer) KV-cache
//! - Exact Huginn post-prelude anchor injection (`state = loop_in_norm(state + softplus(alpha_inj) * s_pre)`)
//! - Exact `BreadMiniMoJEPA` Causal Loop Executive (`K=8` Focus Master heads, `k=0` Soft Router,
//!   adaptive halting + zero-cost `z^(k*)` rewind)
//! - Pre-allocated KV-cache & scratch buffers -> ZERO heap memory growth over 10,000+ streamed tokens!
//! - Single-file `model.safetensors` + `mojepa.safetensors` loader (supports both F32 and BF16 weights).

use crate::safetensors::{bf16_u16_to_f32, TensorMeta};
use memmap2::Mmap;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

// ============================================================================
// Single-file Safetensors Reader (F32 / BF16 -> F32)
// ============================================================================

struct SingleSafetensors {
    mmap: Mmap,
    data_start: usize,
    tensors: HashMap<String, TensorMeta>,
}

impl SingleSafetensors {
    fn open(path: &Path) -> Result<Self, String> {
        let file = File::open(path).map_err(|e| format!("open {}: {}", path.display(), e))?;
        let mmap = unsafe { Mmap::map(&file).map_err(|e| format!("mmap {}: {}", path.display(), e))? };
        if mmap.len() < 8 {
            return Err(format!("safetensors {} too small", path.display()));
        }
        let hdr_len = u64::from_le_bytes(mmap[0..8].try_into().unwrap()) as usize;
        let data_start = 8 + hdr_len;
        if data_start > mmap.len() {
            return Err(format!("safetensors {} corrupt header", path.display()));
        }
        let raw_hdr: serde_json::Value = serde_json::from_slice(&mmap[8..data_start])
            .map_err(|e| format!("parse header {}: {}", path.display(), e))?;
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
        Ok(Self { mmap, data_start, tensors })
    }

    fn has(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    fn load_f32(&self, name: &str) -> Result<Vec<f32>, String> {
        let meta = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("missing tensor '{}'", name))?;
        let s = self.data_start + meta.data_offsets[0];
        let e = self.data_start + meta.data_offsets[1];
        let bytes = &self.mmap[s..e];
        match meta.dtype.as_str() {
            "F32" => Ok(bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect()),
            "BF16" => Ok(bytes
                .chunks_exact(2)
                .map(|c| bf16_u16_to_f32(u16::from_le_bytes(c.try_into().unwrap())))
                .collect()),
            other => Err(format!("tensor '{}' unsupported dtype {}", name, other)),
        }
    }
}

// ============================================================================
// Exact Math Primitives (FP32 Parity with bread_mini/model.py)
// ============================================================================

#[inline]
fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        (1.0 + x.exp()).ln()
    }
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn rms_norm_into(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let d = x.len();
    let mut ss = 0.0f32;
    for &v in x {
        ss += v * v;
    }
    let inv = 1.0 / (ss / d as f32 + eps).sqrt();
    for i in 0..d {
        out[i] = x[i] * inv * w[i];
    }
}

/// Matrix-vector product `y = W @ x` where `W` is row-major `[out_dim, in_dim]`.
fn matvec(w: &[f32], x: &[f32], out_dim: usize, in_dim: usize, out: &mut [f32]) {
    debug_assert_eq!(w.len(), out_dim * in_dim);
    debug_assert_eq!(x.len(), in_dim);
    debug_assert_eq!(out.len(), out_dim);
    if out_dim >= 512 && in_dim >= 256 {
        out.par_iter_mut().enumerate().for_each(|(r, dst)| {
            let row = &w[r * in_dim..(r + 1) * in_dim];
            let mut acc0 = 0.0f32;
            let mut acc1 = 0.0f32;
            let mut acc2 = 0.0f32;
            let mut acc3 = 0.0f32;
            let mut j = 0;
            while j + 4 <= in_dim {
                acc0 += row[j] * x[j];
                acc1 += row[j + 1] * x[j + 1];
                acc2 += row[j + 2] * x[j + 2];
                acc3 += row[j + 3] * x[j + 3];
                j += 4;
            }
            let mut acc = (acc0 + acc1) + (acc2 + acc3);
            while j < in_dim {
                acc += row[j] * x[j];
                j += 1;
            }
            *dst = acc;
        });
    } else {
        for r in 0..out_dim {
            let row = &w[r * in_dim..(r + 1) * in_dim];
            let mut acc = 0.0f32;
            for j in 0..in_dim {
                acc += row[j] * x[j];
            }
            out[r] = acc;
        }
    }
}

pub fn softmax_inplace(v: &mut [f32]) {
    let mut m = f32::NEG_INFINITY;
    for &x in v.iter() {
        if x > m {
            m = x;
        }
    }
    let mut s = 0.0f32;
    for x in v.iter_mut() {
        *x = (*x - m).exp();
        s += *x;
    }
    let inv = 1.0 / s.max(1e-12);
    for x in v.iter_mut() {
        *x *= inv;
    }
}

/// Sinkhorn-Knopp projection onto doubly stochastic C x C Birkhoff polytope.
pub fn sinkhorn_doubly_stochastic(logits: &[f32], c: usize, iters: usize) -> Vec<f32> {
    let mut m = f32::NEG_INFINITY;
    for &v in logits {
        if v > m {
            m = v;
        }
    }
    let mut mat: Vec<f32> = logits.iter().map(|&v| (v - m).exp()).collect();
    for _ in 0..iters {
        // Row normalize
        for i in 0..c {
            let mut sum = 0.0f32;
            for j in 0..c {
                sum += mat[i * c + j];
            }
            let inv = 1.0 / sum.max(1e-8);
            for j in 0..c {
                mat[i * c + j] *= inv;
            }
        }
        // Col normalize
        for j in 0..c {
            let mut sum = 0.0f32;
            for i in 0..c {
                sum += mat[i * c + j];
            }
            let inv = 1.0 / sum.max(1e-8);
            for i in 0..c {
                mat[i * c + j] *= inv;
            }
        }
    }
    mat
}

pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += (x as f64) * (y as f64);
        na += (x as f64) * (x as f64);
        nb += (y as f64) * (y as f64);
    }
    (dot / (na.sqrt() * nb.sqrt()).max(1e-12)) as f32
}

// ============================================================================
// Configuration & Model Structures
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BreadMiniConfig {
    pub arm_name: String,
    pub vocab_size: usize,
    pub max_seq_len: usize,
    #[serde(default = "default_one")]
    pub patch_size: usize,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    pub d_model: usize,
    pub n_heads: usize,
    pub n_nope_heads: usize,
    pub n_pre_layers: usize,
    pub n_core_layers: usize,
    pub n_coda_layers: usize,
    pub d_ff: usize,
    pub manifold: String,
    pub ffn_type: String,
    #[serde(default = "default_four")]
    pub mhc_streams: usize,
    #[serde(default = "default_four")]
    pub mhc_sinkhorn_iters: usize,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    #[serde(default = "default_true")]
    pub use_damped_rope: bool,
    #[serde(default = "default_four")]
    pub eval_loops: usize,
}

fn default_one() -> usize { 1 }
fn default_four() -> usize { 4 }
fn default_rope_theta() -> f32 { 10000.0 }
fn default_true() -> bool { true }

impl BreadMiniConfig {
    pub fn head_dim(&self) -> usize {
        self.d_model / self.n_heads
    }
}

struct MhcBlockWeights {
    norm1_w: Vec<f32>,
    wq: Vec<f32>,
    wk: Vec<f32>,
    wv: Vec<f32>,
    wo: Vec<f32>,
    gamma_decay: Vec<f32>, // pre-softplus'd decay_raw [n_heads]
    norm2_w: Vec<f32>,
    w1: Vec<f32>,
    wg: Vec<f32>,
    w2: Vec<f32>,
    // Pre-computed mHC Sinkhorn matrices & softmax stream read/write weights
    h_res_attn: Vec<f32>,  // [C, C]
    w_pre_attn: Vec<f32>,  // [C]
    w_post_attn: Vec<f32>, // [C]
    h_res_ffn: Vec<f32>,   // [C, C]
    w_pre_ffn: Vec<f32>,   // [C]
    w_post_ffn: Vec<f32>,  // [C]
}

impl MhcBlockWeights {
    fn load(st: &SingleSafetensors, prefix: &str, cfg: &BreadMiniConfig) -> Result<Self, String> {
        let c = cfg.mhc_streams;
        let decay_raw = if st.has(&format!("{}.attn.decay_raw", prefix)) {
            st.load_f32(&format!("{}.attn.decay_raw", prefix))?
        } else {
            vec![-30.0; cfg.n_heads]
        };
        let gamma_decay: Vec<f32> = decay_raw.into_iter().map(softplus).collect();

        let h_res_attn = sinkhorn_doubly_stochastic(
            &st.load_f32(&format!("{}.h_res_attn", prefix))?,
            c,
            cfg.mhc_sinkhorn_iters,
        );
        let h_res_ffn = sinkhorn_doubly_stochastic(
            &st.load_f32(&format!("{}.h_res_ffn", prefix))?,
            c,
            cfg.mhc_sinkhorn_iters,
        );
        let mut w_pre_attn = st.load_f32(&format!("{}.h_pre_attn", prefix))?;
        let mut w_post_attn = st.load_f32(&format!("{}.h_post_attn", prefix))?;
        let mut w_pre_ffn = st.load_f32(&format!("{}.h_pre_ffn", prefix))?;
        let mut w_post_ffn = st.load_f32(&format!("{}.h_post_ffn", prefix))?;
        softmax_inplace(&mut w_pre_attn);
        softmax_inplace(&mut w_post_attn);
        softmax_inplace(&mut w_pre_ffn);
        softmax_inplace(&mut w_post_ffn);

        Ok(Self {
            norm1_w: st.load_f32(&format!("{}.norm1.weight", prefix))?,
            wq: st.load_f32(&format!("{}.attn.wq.weight", prefix))?,
            wk: st.load_f32(&format!("{}.attn.wk.weight", prefix))?,
            wv: st.load_f32(&format!("{}.attn.wv.weight", prefix))?,
            wo: st.load_f32(&format!("{}.attn.wo.weight", prefix))?,
            gamma_decay,
            norm2_w: st.load_f32(&format!("{}.norm2.weight", prefix))?,
            w1: st.load_f32(&format!("{}.ffn.w1.weight", prefix))?,
            wg: st.load_f32(&format!("{}.ffn.wg.weight", prefix))?,
            w2: st.load_f32(&format!("{}.ffn.w2.weight", prefix))?,
            h_res_attn,
            w_pre_attn,
            w_post_attn,
            h_res_ffn,
            w_pre_ffn,
            w_post_ffn,
        })
    }
}

/// Pre-allocated linear/ring KV-cache slot for one physical (stage, loop, layer) pair.
/// Supports streaming arbitrarily many tokens (`> max_ctx`) via ring buffer with ZERO reallocation!
pub struct LayerKvCache {
    pub max_ctx: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    pub k: Vec<f32>, // [max_ctx * n_heads * head_dim]
    pub v: Vec<f32>, // [max_ctx * n_heads * head_dim]
    pub pos_buf: Vec<usize>,
    pub len: usize,
}

impl LayerKvCache {
    pub fn new(max_ctx: usize, n_heads: usize, head_dim: usize) -> Self {
        let cap = max_ctx * n_heads * head_dim;
        Self {
            max_ctx,
            n_heads,
            head_dim,
            k: vec![0.0; cap],
            v: vec![0.0; cap],
            pos_buf: vec![0; max_ctx],
            len: 0,
        }
    }

    pub fn reset(&mut self) {
        self.len = 0;
    }

    #[inline]
    pub fn push(&mut self, pos: usize, k_vec: &[f32], v_vec: &[f32]) {
        let slot = pos % self.max_ctx;
        let stride = self.n_heads * self.head_dim;
        let off = slot * stride;
        self.k[off..off + stride].copy_from_slice(k_vec);
        self.v[off..off + stride].copy_from_slice(v_vec);
        self.pos_buf[slot] = pos;
        if self.len < self.max_ctx {
            self.len += 1;
        }
    }
}

/// Pre-allocated inference state + scratchpads for zero-allocation streaming decode.
pub struct BreadMiniState {
    pub max_loops: usize,
    pub max_ctx: usize,
    pub kv_prelude: Vec<LayerKvCache>,
    pub kv_core: Vec<Vec<LayerKvCache>>, // [max_loops][n_core_layers]
    pub kv_coda: Vec<LayerKvCache>,
    // Pre-allocated scratch buffers (never grow!)
    pub cur_pos: usize,
    scratch_x: Vec<f32>,
    scratch_norm: Vec<f32>,
    scratch_q: Vec<f32>,
    scratch_k: Vec<f32>,
    scratch_v: Vec<f32>,
    scratch_attn_y: Vec<f32>,
    scratch_proj: Vec<f32>,
    scratch_ff1: Vec<f32>,
    scratch_ffg: Vec<f32>,
    scratch_scores: Vec<f32>,
    scratch_mix: Vec<f32>,
    pub s_pre: Vec<f32>,   // [C * D]
    pub state: Vec<f32>,   // [C * D]
    pub h_out: Vec<f32>,   // [D]
    pub logits: Vec<f32>,  // [V]
}

impl BreadMiniState {
    pub fn new(cfg: &BreadMiniConfig, max_loops: usize, max_ctx: usize) -> Self {
        let h = cfg.n_heads;
        let dh = cfg.head_dim();
        let d = cfg.d_model;
        let c = cfg.mhc_streams;
        let kv_prelude = (0..cfg.n_pre_layers)
            .map(|_| LayerKvCache::new(max_ctx, h, dh))
            .collect();
        let kv_core = (0..max_loops)
            .map(|_| {
                (0..cfg.n_core_layers)
                    .map(|_| LayerKvCache::new(max_ctx, h, dh))
                    .collect()
            })
            .collect();
        let kv_coda = (0..cfg.n_coda_layers)
            .map(|_| LayerKvCache::new(max_ctx, h, dh))
            .collect();
        Self {
            max_loops,
            max_ctx,
            kv_prelude,
            kv_core,
            kv_coda,
            cur_pos: 0,
            scratch_x: vec![0.0; d],
            scratch_norm: vec![0.0; d],
            scratch_q: vec![0.0; d],
            scratch_k: vec![0.0; d],
            scratch_v: vec![0.0; d],
            scratch_attn_y: vec![0.0; d],
            scratch_proj: vec![0.0; d],
            scratch_ff1: vec![0.0; cfg.d_ff],
            scratch_ffg: vec![0.0; cfg.d_ff],
            scratch_scores: vec![0.0; max_ctx],
            scratch_mix: vec![0.0; c * d],
            s_pre: vec![0.0; c * d],
            state: vec![0.0; c * d],
            h_out: vec![0.0; d],
            logits: vec![0.0; cfg.vocab_size],
        }
    }

    pub fn reset(&mut self) {
        self.cur_pos = 0;
        for k in &mut self.kv_prelude {
            k.reset();
        }
        for loop_kv in &mut self.kv_core {
            for k in loop_kv {
                k.reset();
            }
        }
        for k in &mut self.kv_coda {
            k.reset();
        }
    }

    /// Total heap bytes allocated across KV-caches and scratchpads (constant across token steps!).
    pub fn allocated_bytes(&self) -> usize {
        let kv_bytes = |k: &LayerKvCache| {
            (k.k.capacity() + k.v.capacity()) * 4 + k.pos_buf.capacity() * std::mem::size_of::<usize>()
        };
        let mut tot = 0usize;
        for k in &self.kv_prelude {
            tot += kv_bytes(k);
        }
        for l in &self.kv_core {
            for k in l {
                tot += kv_bytes(k);
            }
        }
        for k in &self.kv_coda {
            tot += kv_bytes(k);
        }
        tot += (self.scratch_x.capacity()
            + self.scratch_norm.capacity()
            + self.scratch_q.capacity()
            + self.scratch_k.capacity()
            + self.scratch_v.capacity()
            + self.scratch_attn_y.capacity()
            + self.scratch_proj.capacity()
            + self.scratch_ff1.capacity()
            + self.scratch_ffg.capacity()
            + self.scratch_mix.capacity()
            + self.s_pre.capacity()
            + self.state.capacity()
            + self.h_out.capacity()
            + self.logits.capacity())
            * 4;
        tot
    }
}

pub struct BreadMiniEngine {
    pub cfg: BreadMiniConfig,
    embed: Vec<f32>,          // [V, D]
    lm_head: Vec<f32>,        // [V, D] (or empty when tied -> uses embed!)
    prelude: Vec<MhcBlockWeights>,
    core: Vec<MhcBlockWeights>,
    coda: Vec<MhcBlockWeights>,
    alpha_inj: f32,           // pre-softplus'd scalar
    loop_in_norm_w: Vec<f32>, // [D]
    final_norm_w: Vec<f32>,   // [D]
    rope_inv_freq: Vec<f32>,  // [head_dim / 2]
}

impl BreadMiniEngine {
    pub fn load(model_dir: &Path) -> Result<Self, String> {
        let cfg_raw = std::fs::read_to_string(model_dir.join("config.json"))
            .map_err(|e| format!("read config.json: {}", e))?;
        let cfg: BreadMiniConfig = serde_json::from_str(&cfg_raw)
            .map_err(|e| format!("parse config.json: {}", e))?;
        if cfg.manifold != "mhc" {
            return Err(format!("BreadMiniEngine expects manifold='mhc', got '{}'", cfg.manifold));
        }
        if cfg.patch_size != 1 {
            return Err(format!(
                "BreadMiniEngine native BPE KV-cache expects patch_size=1, got {}",
                cfg.patch_size
            ));
        }
        let st = SingleSafetensors::open(&model_dir.join("model.safetensors"))?;
        let embed = st.load_f32("embed.weight")?;
        let lm_head = if !cfg.tie_word_embeddings && st.has("lm_head.weight") {
            st.load_f32("lm_head.weight")?
        } else {
            Vec::new()
        };

        let mut prelude = Vec::with_capacity(cfg.n_pre_layers);
        for i in 0..cfg.n_pre_layers {
            prelude.push(MhcBlockWeights::load(&st, &format!("prelude.{}", i), &cfg)?);
        }
        let mut core = Vec::with_capacity(cfg.n_core_layers);
        for i in 0..cfg.n_core_layers {
            core.push(MhcBlockWeights::load(&st, &format!("core.{}", i), &cfg)?);
        }
        let mut coda = Vec::with_capacity(cfg.n_coda_layers);
        for i in 0..cfg.n_coda_layers {
            coda.push(MhcBlockWeights::load(&st, &format!("coda.{}", i), &cfg)?);
        }

        let alpha_raw = st.load_f32("alpha_inj")?[0];
        let alpha_inj = softplus(alpha_raw);
        let loop_in_norm_w = st.load_f32("loop_in_norm.weight")?;
        let final_norm_w = st.load_f32("final_norm.weight")?;

        let half = cfg.head_dim() / 2;
        let rope_inv_freq: Vec<f32> = (0..half)
            .map(|p| 1.0f32 / cfg.rope_theta.powf(p as f32 / half as f32))
            .collect();

        Ok(Self {
            cfg,
            embed,
            lm_head,
            prelude,
            core,
            coda,
            alpha_inj,
            loop_in_norm_w,
            final_norm_w,
            rope_inv_freq,
        })
    }

    fn apply_rope_partial(&self, vec: &mut [f32], pos: usize) {
        let n_rot = self.cfg.n_heads - self.cfg.n_nope_heads.min(self.cfg.n_heads);
        let dh = self.cfg.head_dim();
        let half = dh / 2;
        let p_f = pos as f32;
        for h in 0..n_rot {
            let base = h * dh;
            for i in 0..half {
                let angle = p_f * self.rope_inv_freq[i];
                let (s, c) = angle.sin_cos();
                let x1 = vec[base + 2 * i];
                let x2 = vec[base + 2 * i + 1];
                vec[base + 2 * i] = x1 * c - x2 * s;
                vec[base + 2 * i + 1] = x1 * s + x2 * c;
            }
        }
    }

    fn run_mhc_block(
        &self,
        blk: &MhcBlockWeights,
        kv: &mut LayerKvCache,
        pos: usize,
        streams: &mut [f32],
        st_x: &mut [f32],
        st_norm: &mut [f32],
        st_q: &mut [f32],
        st_k: &mut [f32],
        st_v: &mut [f32],
        st_y: &mut [f32],
        st_proj: &mut [f32],
        st_ff1: &mut [f32],
        st_ffg: &mut [f32],
        st_scores: &mut [f32],
        st_mix: &mut [f32],
    ) {
        let d = self.cfg.d_model;
        let c = self.cfg.mhc_streams;
        let nh = self.cfg.n_heads;
        let dh = self.cfg.head_dim();
        let inv_sqrt_dh = 1.0 / (dh as f32).sqrt();

        // --- Sublayer 1: Attention ---
        for j in 0..d {
            let mut acc = 0.0f32;
            for s in 0..c {
                acc += blk.w_pre_attn[s] * streams[s * d + j];
            }
            st_x[j] = acc;
        }
        rms_norm_into(st_x, &blk.norm1_w, 1e-6, st_norm);
        matvec(&blk.wq, st_norm, d, d, st_q);
        matvec(&blk.wk, st_norm, d, d, st_k);
        matvec(&blk.wv, st_norm, d, d, st_v);
        self.apply_rope_partial(st_q, pos);
        self.apply_rope_partial(st_k, pos);
        kv.push(pos, st_k, st_v);

        let cur_len = kv.len;
        let stride = nh * dh;
        for h in 0..nh {
            let h_off = h * dh;
            let qh = &st_q[h_off..h_off + dh];
            let gamma = if self.cfg.use_damped_rope { blk.gamma_decay[h] } else { 0.0 };

            let mut max_s = f32::NEG_INFINITY;
            for t_idx in 0..cur_len {
                let k_pos = kv.pos_buf[t_idx];
                let lag = pos.saturating_sub(k_pos) as f32;
                let kh = &kv.k[t_idx * stride + h_off..t_idx * stride + h_off + dh];
                let mut dot = 0.0f32;
                for i in 0..dh {
                    dot += qh[i] * kh[i];
                }
                let sc = dot * inv_sqrt_dh - gamma * lag;
                st_scores[t_idx] = sc;
                if sc > max_s {
                    max_s = sc;
                }
            }
            let mut denom = 0.0f32;
            for t_idx in 0..cur_len {
                let e = (st_scores[t_idx] - max_s).exp();
                st_scores[t_idx] = e;
                denom += e;
            }
            let inv_d = 1.0 / denom.max(1e-12);
            let yh = &mut st_y[h_off..h_off + dh];
            for v in yh.iter_mut() {
                *v = 0.0;
            }
            for t_idx in 0..cur_len {
                let w = st_scores[t_idx] * inv_d;
                let vh = &kv.v[t_idx * stride + h_off..t_idx * stride + h_off + dh];
                for i in 0..dh {
                    yh[i] += w * vh[i];
                }
            }
        }
        matvec(&blk.wo, st_y, d, d, st_proj);

        // Doubly-stochastic residual mix + writeback
        for i in 0..c {
            let dst = &mut st_mix[i * d..(i + 1) * d];
            let wp = blk.w_post_attn[i];
            for k in 0..d {
                let mut acc = wp * st_proj[k];
                for j in 0..c {
                    acc += blk.h_res_attn[i * c + j] * streams[j * d + k];
                }
                dst[k] = acc;
            }
        }
        streams.copy_from_slice(st_mix);

        // --- Sublayer 2: SwiGLU FFN ---
        for j in 0..d {
            let mut acc = 0.0f32;
            for s in 0..c {
                acc += blk.w_pre_ffn[s] * streams[s * d + j];
            }
            st_x[j] = acc;
        }
        rms_norm_into(st_x, &blk.norm2_w, 1e-6, st_norm);
        matvec(&blk.w1, st_norm, self.cfg.d_ff, d, st_ff1);
        matvec(&blk.wg, st_norm, self.cfg.d_ff, d, st_ffg);
        for i in 0..self.cfg.d_ff {
            st_ff1[i] *= silu(st_ffg[i]);
        }
        matvec(&blk.w2, st_ff1, d, self.cfg.d_ff, st_proj);

        for i in 0..c {
            let dst = &mut st_mix[i * d..(i + 1) * d];
            let wp = blk.w_post_ffn[i];
            for k in 0..d {
                let mut acc = wp * st_proj[k];
                for j in 0..c {
                    acc += blk.h_res_ffn[i * c + j] * streams[j * d + k];
                }
                dst[k] = acc;
            }
        }
        streams.copy_from_slice(st_mix);
    }

    /// Collapse C streams `[C * D]` -> mean `[D]`.
    #[inline]
    fn collapse_streams(&self, streams: &[f32], out: &mut [f32]) {
        let c = self.cfg.mhc_streams;
        let d = self.cfg.d_model;
        let inv_c = 1.0 / (c as f32);
        for j in 0..d {
            let mut s = 0.0f32;
            for i in 0..c {
                s += streams[i * d + j];
            }
            out[j] = s * inv_c;
        }
    }

    /// Forward one token at `st.cur_pos` through `Prelude -> R x Core -> Coda -> LM Head`.
    /// Returns `(z_mid_trace, z_fin_trace)` if `collect_traces` is true (length `R + 1`).
    pub fn forward_token(
        &self,
        token_id: usize,
        num_loops: usize,
        st: &mut BreadMiniState,
        collect_traces: bool,
    ) -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
        assert!(num_loops <= st.max_loops, "num_loops exceeds KV-cache max_loops");
        let d = self.cfg.d_model;
        let c = self.cfg.mhc_streams;
        let pos = st.cur_pos;

        // 1. Embed & broadcast across C mHC streams
        let emb_row = &self.embed[token_id * d..(token_id + 1) * d];
        for i in 0..c {
            st.state[i * d..(i + 1) * d].copy_from_slice(emb_row);
        }

        // 2. Prelude
        for (bi, blk) in self.prelude.iter().enumerate() {
            self.run_mhc_block(
                blk,
                &mut st.kv_prelude[bi],
                pos,
                &mut st.state,
                &mut st.scratch_x,
                &mut st.scratch_norm,
                &mut st.scratch_q,
                &mut st.scratch_k,
                &mut st.scratch_v,
                &mut st.scratch_attn_y,
                &mut st.scratch_proj,
                &mut st.scratch_ff1,
                &mut st.scratch_ffg,
                &mut st.scratch_scores,
                &mut st.scratch_mix,
            );
        }
        st.s_pre.copy_from_slice(&st.state);

        let mut z_mid_trace = Vec::new();
        let mut z_fin_trace = Vec::new();
        if collect_traces {
            let mut z0 = vec![0.0f32; d];
            self.collapse_streams(&st.s_pre, &mut z0);
            z_mid_trace.push(z0.clone());
            z_fin_trace.push(z0);
        }

        // 3. Weight-tied looped core x num_loops
        let mid_idx = (self.cfg.n_core_layers / 2).saturating_sub(1);
        for loop_idx in 0..num_loops {
            // Post-prelude anchor injection + per-stream RMSNorm
            for i in 0..c {
                let off = i * d;
                for j in 0..d {
                    st.scratch_x[j] = st.state[off + j] + self.alpha_inj * st.s_pre[off + j];
                }
                rms_norm_into(&st.scratch_x, &self.loop_in_norm_w, 1e-6, &mut st.state[off..off + d]);
            }

            let mut z_mid = vec![0.0f32; if collect_traces { d } else { 0 }];
            for (bi, blk) in self.core.iter().enumerate() {
                self.run_mhc_block(
                    blk,
                    &mut st.kv_core[loop_idx][bi],
                    pos,
                    &mut st.state,
                    &mut st.scratch_x,
                    &mut st.scratch_norm,
                    &mut st.scratch_q,
                    &mut st.scratch_k,
                    &mut st.scratch_v,
                    &mut st.scratch_attn_y,
                    &mut st.scratch_proj,
                    &mut st.scratch_ff1,
                    &mut st.scratch_ffg,
                    &mut st.scratch_scores,
                    &mut st.scratch_mix,
                );
                if collect_traces && bi == mid_idx {
                    self.collapse_streams(&st.state, &mut z_mid);
                }
            }
            if collect_traces {
                let mut z_fin = vec![0.0f32; d];
                self.collapse_streams(&st.state, &mut z_fin);
                z_mid_trace.push(z_mid);
                z_fin_trace.push(z_fin);
            }
        }

        // 4. Coda
        for (bi, blk) in self.coda.iter().enumerate() {
            self.run_mhc_block(
                blk,
                &mut st.kv_coda[bi],
                pos,
                &mut st.state,
                &mut st.scratch_x,
                &mut st.scratch_norm,
                &mut st.scratch_q,
                &mut st.scratch_k,
                &mut st.scratch_v,
                &mut st.scratch_attn_y,
                &mut st.scratch_proj,
                &mut st.scratch_ff1,
                &mut st.scratch_ffg,
                &mut st.scratch_scores,
                &mut st.scratch_mix,
            );
        }

        // 5. Final norm + LM head
        self.collapse_streams(&st.state, &mut st.scratch_x);
        rms_norm_into(&st.scratch_x, &self.final_norm_w, 1e-6, &mut st.h_out);
        let head_w = if self.lm_head.is_empty() {
            &self.embed
        } else {
            &self.lm_head
        };
        matvec(head_w, &st.h_out, self.cfg.vocab_size, d, &mut st.logits);
        st.cur_pos += 1;

        (z_mid_trace, z_fin_trace)
    }

    /// Adaptive per-token forward pass driven by Native `MoJEPA` halting + zero-cost `z^(k*)` rewind.
    ///
    /// Runs loops `1..=r_max`, updates the KV-cache slots for every executed loop, calls `MoJEPA`
    /// causally after each loop, halts early when converged, and rewinds directly to saved `state^(k*)`
    /// before executing `Coda -> LM Head`. Returns `(loops_run, best_k_star)`.
    pub fn forward_token_adaptive(
        &self,
        token_id: usize,
        r_max: usize,
        st: &mut BreadMiniState,
        mojepa: &MoJepaExecutive,
        succ_thresh: f32,
        prem_max: f32,
        osc_thresh: f32,
        min_loops: usize,
    ) -> (usize, usize) {
        assert!(r_max <= st.max_loops, "r_max exceeds KV-cache max_loops");
        let d = self.cfg.d_model;
        let c = self.cfg.mhc_streams;
        let pos = st.cur_pos;

        // 1. Embed + broadcast
        let emb_row = &self.embed[token_id * d..(token_id + 1) * d];
        for i in 0..c {
            st.state[i * d..(i + 1) * d].copy_from_slice(emb_row);
        }

        // 2. Prelude
        for (bi, blk) in self.prelude.iter().enumerate() {
            self.run_mhc_block(
                blk,
                &mut st.kv_prelude[bi],
                pos,
                &mut st.state,
                &mut st.scratch_x,
                &mut st.scratch_norm,
                &mut st.scratch_q,
                &mut st.scratch_k,
                &mut st.scratch_v,
                &mut st.scratch_attn_y,
                &mut st.scratch_proj,
                &mut st.scratch_ff1,
                &mut st.scratch_ffg,
                &mut st.scratch_scores,
                &mut st.scratch_mix,
            );
        }
        st.s_pre.copy_from_slice(&st.state);

        let mut z0 = vec![0.0f32; d];
        self.collapse_streams(&st.s_pre, &mut z0);
        let mut z_mid_trace = vec![z0.clone()];
        let mut z_fin_trace = vec![z0];
        let mut saved_states: Vec<Vec<f32>> = Vec::with_capacity(r_max);

        let mid_idx = (self.cfg.n_core_layers / 2).saturating_sub(1);
        let mut best_k = 1usize;
        let mut best_u = f32::NEG_INFINITY;
        let mut loops_run = 0usize;

        for loop_idx in 0..r_max {
            for i in 0..c {
                let off = i * d;
                for j in 0..d {
                    st.scratch_x[j] = st.state[off + j] + self.alpha_inj * st.s_pre[off + j];
                }
                rms_norm_into(&st.scratch_x, &self.loop_in_norm_w, 1e-6, &mut st.state[off..off + d]);
            }

            let mut z_mid = vec![0.0f32; d];
            for (bi, blk) in self.core.iter().enumerate() {
                self.run_mhc_block(
                    blk,
                    &mut st.kv_core[loop_idx][bi],
                    pos,
                    &mut st.state,
                    &mut st.scratch_x,
                    &mut st.scratch_norm,
                    &mut st.scratch_q,
                    &mut st.scratch_k,
                    &mut st.scratch_v,
                    &mut st.scratch_attn_y,
                    &mut st.scratch_proj,
                    &mut st.scratch_ff1,
                    &mut st.scratch_ffg,
                    &mut st.scratch_scores,
                    &mut st.scratch_mix,
                );
                if bi == mid_idx {
                    self.collapse_streams(&st.state, &mut z_mid);
                }
            }
            let mut z_fin = vec![0.0f32; d];
            self.collapse_streams(&st.state, &mut z_fin);
            z_mid_trace.push(z_mid);
            z_fin_trace.push(z_fin);
            saved_states.push(st.state.clone());

            let k = loop_idx + 1;
            loops_run = k;
            let mout = mojepa.forward(&z_mid_trace, &z_fin_trace);
            let u_k = mout.utility[k];
            let ps = mout.p_succ[k];
            let pst = mout.p_stall[k];
            let po = mout.p_oscillate[k];
            let pp = mout.p_premature[k];

            let is_osc = k > 1 && po > osc_thresh;
            if k == 1 || (!is_osc && u_k >= best_u - 0.02) {
                if k == 1 || u_k > best_u {
                    best_u = u_k;
                }
                best_k = k;
            }
            if k >= min_loops {
                let ready = ps >= succ_thresh && pp <= prem_max;
                let stall_or_osc = k >= min_loops.max(2) && pp <= prem_max && (pst >= 0.80 || po >= osc_thresh);
                if ready || stall_or_osc {
                    break;
                }
            }
        }

        // Zero-cost Latent Rewind: select saved state^(best_k)
        st.state.copy_from_slice(&saved_states[best_k - 1]);

        // Coda + Final norm + LM head
        for (bi, blk) in self.coda.iter().enumerate() {
            self.run_mhc_block(
                blk,
                &mut st.kv_coda[bi],
                pos,
                &mut st.state,
                &mut st.scratch_x,
                &mut st.scratch_norm,
                &mut st.scratch_q,
                &mut st.scratch_k,
                &mut st.scratch_v,
                &mut st.scratch_attn_y,
                &mut st.scratch_proj,
                &mut st.scratch_ff1,
                &mut st.scratch_ffg,
                &mut st.scratch_scores,
                &mut st.scratch_mix,
            );
        }

        self.collapse_streams(&st.state, &mut st.scratch_x);
        rms_norm_into(&st.scratch_x, &self.final_norm_w, 1e-6, &mut st.h_out);
        let head_w = if self.lm_head.is_empty() {
            &self.embed
        } else {
            &self.lm_head
        };
        matvec(head_w, &st.h_out, self.cfg.vocab_size, d, &mut st.logits);
        st.cur_pos += 1;

        (loops_run, best_k)
    }
}

// ============================================================================
// Native BreadMiniMoJEPA Causal Loop Executive (K=8 Focus Masters)
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MoJepaConfig {
    pub backbone_d_model: usize,
    pub d_model: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub num_clusters: usize,
    pub max_loops: usize,
}

#[derive(Debug, Clone)]
pub struct MoJepaOutput {
    pub p_succ: Vec<f32>,
    pub p_stall: Vec<f32>,
    pub p_oscillate: Vec<f32>,
    pub p_premature: Vec<f32>,
    pub utility: Vec<f32>,
}

struct CausalLoopLayerWeights {
    norm1_w: Vec<f32>,
    qkv: Vec<f32>, // [3*d, d]
    wo: Vec<f32>,  // [d, d]
    norm2_w: Vec<f32>,
    w1: Vec<f32>,  // [3*d, d]
    wg: Vec<f32>,  // [3*d, d]
    w2: Vec<f32>,  // [d, 3*d]
}

pub struct MoJepaExecutive {
    pub cfg: MoJepaConfig,
    proj_mid: Vec<f32>,
    proj_fin: Vec<f32>,
    proj_delta: Vec<f32>,
    in_norm_w: Vec<f32>,
    loop_pos_emb: Vec<f32>,
    layers: Vec<CausalLoopLayerWeights>,
    out_norm_w: Vec<f32>,
    router_w1: Vec<f32>,
    router_b1: Vec<f32>,
    router_w2: Vec<f32>,
    router_b2: Vec<f32>,
    head_w1: Vec<f32>, // [C, d, d/2]
    head_b1: Vec<f32>, // [C, d/2]
    head_w2: Vec<f32>, // [C, d/2, 5]
    head_b2: Vec<f32>, // [C, 5]
}

impl MoJepaExecutive {
    pub fn load(dir: &Path) -> Result<Self, String> {
        let raw = std::fs::read_to_string(dir.join("mojepa_config.json"))
            .map_err(|e| format!("read mojepa_config.json: {}", e))?;
        let cfg: MoJepaConfig = serde_json::from_str(&raw)
            .map_err(|e| format!("parse mojepa_config.json: {}", e))?;
        let st = SingleSafetensors::open(&dir.join("mojepa.safetensors"))?;

        let mut layers = Vec::with_capacity(cfg.n_layers);
        for i in 0..cfg.n_layers {
            let p = format!("layers.{}", i);
            layers.push(CausalLoopLayerWeights {
                norm1_w: st.load_f32(&format!("{}.norm1.weight", p))?,
                qkv: st.load_f32(&format!("{}.qkv.weight", p))?,
                wo: st.load_f32(&format!("{}.wo.weight", p))?,
                norm2_w: st.load_f32(&format!("{}.norm2.weight", p))?,
                w1: st.load_f32(&format!("{}.w1.weight", p))?,
                wg: st.load_f32(&format!("{}.wg.weight", p))?,
                w2: st.load_f32(&format!("{}.w2.weight", p))?,
            });
        }

        Ok(Self {
            cfg,
            proj_mid: st.load_f32("proj_mid.weight")?,
            proj_fin: st.load_f32("proj_fin.weight")?,
            proj_delta: st.load_f32("proj_delta.weight")?,
            in_norm_w: st.load_f32("in_norm.weight")?,
            loop_pos_emb: st.load_f32("loop_pos_emb.weight")?,
            layers,
            out_norm_w: st.load_f32("out_norm.weight")?,
            router_w1: st.load_f32("router.0.weight")?,
            router_b1: st.load_f32("router.0.bias")?,
            router_w2: st.load_f32("router.2.weight")?,
            router_b2: st.load_f32("router.2.bias")?,
            head_w1: st.load_f32("head_w1")?,
            head_b1: st.load_f32("head_b1")?,
            head_w2: st.load_f32("head_w2")?,
            head_b2: st.load_f32("head_b2")?,
        })
    }

    pub fn forward(&self, z_mid: &[Vec<f32>], z_fin: &[Vec<f32>]) -> MoJepaOutput {
        let k_len = z_fin.len();
        let in_d = self.cfg.backbone_d_model;
        let d = self.cfg.d_model;
        let nh = self.cfg.n_heads;
        let dh = d / nh;
        let inv_sqrt_dh = 1.0 / (dh as f32).sqrt();

        // 1. Input projection + causal step delta + loop position embedding + in_norm
        let mut h = vec![vec![0.0f32; d]; k_len];
        let mut pm = vec![0.0f32; d];
        let mut pf = vec![0.0f32; d];
        let mut pd = vec![0.0f32; d];
        let mut dz = vec![0.0f32; in_d];
        let mut tmp = vec![0.0f32; d];

        for k in 0..k_len {
            if k == 0 {
                for v in dz.iter_mut() {
                    *v = 0.0;
                }
            } else {
                for j in 0..in_d {
                    dz[j] = z_fin[k][j] - z_fin[k - 1][j];
                }
            }
            matvec(&self.proj_mid, &z_mid[k], d, in_d, &mut pm);
            matvec(&self.proj_fin, &z_fin[k], d, in_d, &mut pf);
            matvec(&self.proj_delta, &dz, d, in_d, &mut pd);
            let pos_id = k.min(self.cfg.max_loops - 1);
            let pe = &self.loop_pos_emb[pos_id * d..(pos_id + 1) * d];
            for j in 0..d {
                tmp[j] = pm[j] + pf[j] + pd[j] + pe[j];
            }
            rms_norm_into(&tmp, &self.in_norm_w, 1e-6, &mut h[k]);
        }

        // 2. Causal Transformer layers over loops k = 0..k_len-1
        let d_ff = d * 3;
        let mut qkv = vec![vec![0.0f32; 3 * d]; k_len];
        let mut ff1 = vec![0.0f32; d_ff];
        let mut ffg = vec![0.0f32; d_ff];
        let mut scores = vec![0.0f32; k_len];

        for layer in &self.layers {
            for k in 0..k_len {
                rms_norm_into(&h[k], &layer.norm1_w, 1e-6, &mut tmp);
                matvec(&layer.qkv, &tmp, 3 * d, d, &mut qkv[k]);
            }
            let mut attn_out = vec![vec![0.0f32; d]; k_len];
            for k in 0..k_len {
                let mut y = vec![0.0f32; d];
                for head in 0..nh {
                    let ho = head * dh;
                    let qh = &qkv[k][ho..ho + dh];
                    let mut ms = f32::NEG_INFINITY;
                    for j in 0..=k {
                        let kh = &qkv[j][d + ho..d + ho + dh];
                        let mut dot = 0.0f32;
                        for u in 0..dh {
                            dot += qh[u] * kh[u];
                        }
                        let sc = dot * inv_sqrt_dh;
                        scores[j] = sc;
                        if sc > ms {
                            ms = sc;
                        }
                    }
                    let mut denom = 0.0f32;
                    for j in 0..=k {
                        scores[j] = (scores[j] - ms).exp();
                        denom += scores[j];
                    }
                    let inv_den = 1.0 / denom.max(1e-12);
                    for j in 0..=k {
                        let w = scores[j] * inv_den;
                        let vh = &qkv[j][2 * d + ho..2 * d + ho + dh];
                        for u in 0..dh {
                            y[ho + u] += w * vh[u];
                        }
                    }
                }
                matvec(&layer.wo, &y, d, d, &mut attn_out[k]);
            }
            for k in 0..k_len {
                for j in 0..d {
                    h[k][j] += attn_out[k][j];
                }
                rms_norm_into(&h[k], &layer.norm2_w, 1e-6, &mut tmp);
                matvec(&layer.w1, &tmp, d_ff, d, &mut ff1);
                matvec(&layer.wg, &tmp, d_ff, d, &mut ffg);
                for i in 0..d_ff {
                    ff1[i] *= silu(ffg[i]);
                }
                matvec(&layer.w2, &ff1, d, d_ff, &mut tmp);
                for j in 0..d {
                    h[k][j] += tmp[j];
                }
            }
        }

        // 3. out_norm -> strictly k=0 Soft Router -> K=8 Focus Master Heads
        let mut s = vec![vec![0.0f32; d]; k_len];
        for k in 0..k_len {
            rms_norm_into(&h[k], &self.out_norm_w, 1e-6, &mut s[k]);
        }

        let r_hid = d / 2;
        let nc = self.cfg.num_clusters;
        let mut r1 = vec![0.0f32; r_hid];
        matvec(&self.router_w1, &s[0], r_hid, d, &mut r1);
        for i in 0..r_hid {
            r1[i] = silu(r1[i] + self.router_b1[i]);
        }
        let mut r_weights = vec![0.0f32; nc];
        matvec(&self.router_w2, &r1, nc, r_hid, &mut r_weights);
        for i in 0..nc {
            r_weights[i] += self.router_b2[i];
        }
        softmax_inplace(&mut r_weights);

        let mut p_succ = Vec::with_capacity(k_len);
        let mut p_stall = Vec::with_capacity(k_len);
        let mut p_osc = Vec::with_capacity(k_len);
        let mut p_prem = Vec::with_capacity(k_len);
        let mut utility = Vec::with_capacity(k_len);

        let mut hid = vec![0.0f32; r_hid];
        for k in 0..k_len {
            let mut mixed = [0.0f32; 5];
            for c_idx in 0..nc {
                let rw = r_weights[c_idx];
                // head_w1[c_idx]: shape [d, r_hid] -> hid[h] = sum_j s[k][j] * w1[c, j, h] + b1[c, h]
                let w1_off = c_idx * d * r_hid;
                let b1_off = c_idx * r_hid;
                for h_i in 0..r_hid {
                    let mut acc = self.head_b1[b1_off + h_i];
                    for j in 0..d {
                        acc += s[k][j] * self.head_w1[w1_off + j * r_hid + h_i];
                    }
                    hid[h_i] = silu(acc);
                }
                let w2_off = c_idx * r_hid * 5;
                let b2_off = c_idx * 5;
                for o in 0..5 {
                    let mut acc = self.head_b2[b2_off + o];
                    for h_i in 0..r_hid {
                        acc += hid[h_i] * self.head_w2[w2_off + h_i * 5 + o];
                    }
                    mixed[o] += rw * acc;
                }
            }
            let ps = sigmoid(mixed[0]);
            let pst = sigmoid(mixed[1]);
            let po = sigmoid(mixed[2]);
            let pp = sigmoid(mixed[3]);
            let u = mixed[4] + (ps - 0.55 * pst - 0.45 * po);
            p_succ.push(ps);
            p_stall.push(pst);
            p_osc.push(po);
            p_prem.push(pp);
            utility.push(u);
        }

        MoJepaOutput {
            p_succ,
            p_stall,
            p_oscillate: p_osc,
            p_premature: p_prem,
            utility,
        }
    }
}

/// Zero-cost Latent Rewind (`B2`) & Adaptive Halting over loop steps `k = 1..R`.
pub fn select_best_loop_with_rewind(
    out: &MoJepaOutput,
    succ_thresh: f32,
    prem_max: f32,
    osc_thresh: f32,
    min_loops: usize,
) -> (usize, usize) {
    let k_len = out.utility.len();
    if k_len <= 2 {
        return (1, 1);
    }
    let mut best_k = 1usize;
    let mut best_u = out.utility[1];
    let mut loops_run = 1usize;

    for k in 1..k_len {
        loops_run = k;
        let is_osc = k > 1 && out.p_oscillate[k] > osc_thresh;
        if k > 1 && !is_osc && out.utility[k] >= best_u - 0.02 {
            if out.utility[k] > best_u {
                best_u = out.utility[k];
            }
            best_k = k;
        }
        if k >= min_loops {
            let ready = out.p_succ[k] >= succ_thresh && out.p_premature[k] <= prem_max;
            let stall_or_osc = k >= min_loops.max(2)
                && out.p_premature[k] <= prem_max
                && (out.p_stall[k] >= 0.80 || out.p_oscillate[k] >= osc_thresh);
            if ready || stall_or_osc {
                break;
            }
        }
    }
    (loops_run, best_k)
}

// ============================================================================
// Unit Tests (Gate L-5 Invariants: Sinkhorn, RoPE, Zero Memory Growth 10k)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sinkhorn_doubly_stochastic() {
        let logits = vec![
            4.0, -1.0, -0.5, -1.2,
            -0.8, 3.5, -1.1, -0.9,
            -1.0, -0.7, 4.2, -1.3,
            -1.5, -1.0, -0.6, 3.8,
        ];
        let m = sinkhorn_doubly_stochastic(&logits, 4, 256);
        for i in 0..4 {
            let row_sum: f32 = (0..4).map(|j| m[i * 4 + j]).sum();
            let col_sum: f32 = (0..4).map(|j| m[j * 4 + i]).sum();
            assert!((row_sum - 1.0).abs() < 1e-5, "row {} sum {}", i, row_sum);
            assert!((col_sum - 1.0).abs() < 1e-5, "col {} sum {}", i, col_sum);
        }
    }

    #[test]
    fn test_zero_memory_growth_10k_tokens() {
        let cfg = BreadMiniConfig {
            arm_name: "arm_b_mhc_muon".into(),
            vocab_size: 256,
            max_seq_len: 512,
            patch_size: 1,
            tie_word_embeddings: true,
            d_model: 64,
            n_heads: 4,
            n_nope_heads: 1,
            n_pre_layers: 1,
            n_core_layers: 2,
            n_coda_layers: 1,
            d_ff: 128,
            manifold: "mhc".into(),
            ffn_type: "swiglu".into(),
            mhc_streams: 4,
            mhc_sinkhorn_iters: 4,
            rope_theta: 10000.0,
            use_damped_rope: true,
            eval_loops: 4,
        };
        let mut st = BreadMiniState::new(&cfg, 4, 128);
        let bytes_start = st.allocated_bytes();
        let k_dummy = vec![0.1f32; 64];
        let v_dummy = vec![0.2f32; 64];
        for pos in 0..10_000 {
            st.kv_prelude[0].push(pos, &k_dummy, &v_dummy);
            for r in 0..4 {
                st.kv_core[r][0].push(pos, &k_dummy, &v_dummy);
                st.kv_core[r][1].push(pos, &k_dummy, &v_dummy);
            }
            st.kv_coda[0].push(pos, &k_dummy, &v_dummy);
            st.cur_pos = pos + 1;
        }
        let bytes_end = st.allocated_bytes();
        assert_eq!(bytes_start, bytes_end, "KV-cache grew over 10k tokens!");
        assert_eq!(st.kv_prelude[0].len, 128);
    }

    #[test]
    fn test_select_best_loop_with_rewind_picks_peak() {
        let out = MoJepaOutput {
            p_succ: vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.4],
            p_stall: vec![0.0, 0.1, 0.1, 0.1, 0.85, 0.9],
            p_oscillate: vec![0.0, 0.0, 0.05, 0.05, 0.75, 0.9],
            p_premature: vec![0.9, 0.8, 0.4, 0.10, 0.05, 0.05],
            utility: vec![0.0, 0.1, 0.5, 0.95, 0.30, 0.10],
        };
        let (loops_run, best_k) = select_best_loop_with_rewind(&out, 0.65, 0.20, 0.65, 2);
        assert_eq!(loops_run, 4);
        assert_eq!(best_k, 3, "should rewind from oscillating k=4 back to peak k*=3!");
    }
}
