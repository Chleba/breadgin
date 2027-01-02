//! Qwen4 end-to-end forward pass (single-GPU stage).
//!
//! Wires the five parity-tested kernel families into the decoder loop:
//! PLE n-gram inject (layer 1) -> per-layer hyper-connection residual stream
//! (branch-major [S, 4, 2048]) -> GDN / QSA attention -> hyper-connection
//! inject -> Qwen4 MoE (softmax-top8-renorm router + Marlin W4A16 experts +
//! sigmoid-gated shared expert) -> hyper_connection_mixer head -> lm_head.
//!
//! Math source of truth: notes/qwen4/{GDN,QSA,HC_PLE_ROUTER}_MATH.md and the
//! committed transformers snapshot notes/qwen4/modeling_qwen4_moe.py.
//!
//! GLM paths are NOT modified: dispatch happens in
//! `BreadginEngine::run_stage_body_raw` on `StageRunner::family_id`.

use crate::config::TextConfig;
use crate::model::{
    AttnWeights, GdnLayerState, GdnWeights, LayerState, MlpWeights, QsaLayerState, QsaWeights,
    Qwen4HcWeights, Qwen4PleWeights, HcInt8Weights, StageRunner,
};
use breadgin_kernels::{check, CublasHandle, DeviceBuf};
use breadgin_profiler::{Phase, Profiler};
use std::ffi::c_void;

/// QSA indexer selection width: 2048 block slots + up to 3 tail ranks
/// (QSA_MATH.md §3, `select_compression_indices`).
pub const QSA_NI: usize = 2051;
/// Rotary dim BAKED into the breadgin_qsa_* kernels (head_dim 256 x partial 0.25;
/// validated against the config in the family adapter).
pub const QSA_ROTARY_DIM: usize = 64;

/// Qwen4-only dims the generic TextConfig does not carry.
pub struct Qwen4Dims {
    pub hc_lowrank: usize,
    pub ple_embed_dim: usize,
}

/// Extra device scratch for the qwen4 forward (allocated only for qwen4
/// stages; GLM scratch is untouched). All buffers are static per stage —
/// graph-safe decode reads them at fixed addresses.
pub struct Qwen4Scratch {
    // Hyper-connection chain (reused across attn/ffn/mixer blocks).
    pub hc_normed: DeviceBuf, // [T, HC*D] bf16
    pub hc_low: DeviceBuf,    // [T, hc_lowrank] bf16
    pub hc_mixw: DeviceBuf,   // [T, HC*D] bf16
    pub hc_mixed: DeviceBuf,  // [T, D] bf16
    pub hc_inj: DeviceBuf,    // [T, 16] bf16 (block_inject GEMM, N=4 padded to 16)
    pub hc_inv_rms: DeviceBuf, // [T, HC] f32 (fused hc chain scratch)
    /// int8 HC chain split-K partials [KSPLIT_MAX=8, M<=8, hc_lowrank=256 + 16]
    /// f32 (BREADGIN_HC_INT8 decode path; down partials [8, 8, 256] then inj
    /// partials [8, 8, 16]; fixed address, reused every decode step ->
    /// graph-safe). ~69 KB.
    pub hc_part: DeviceBuf,
    // GDN
    pub gdn_qkv: DeviceBuf,   // [T, qkv] bf16 (in_proj_qkv out)
    pub gdn_y: DeviceBuf,     // [T, qkv] bf16 (conv out)
    pub gdn_qk: DeviceBuf,    // [T, 2*key_dim] bf16 (q||k split stage)
    pub gdn_q: DeviceBuf,     // [T, key_dim] bf16
    pub gdn_k: DeviceBuf,     // [T, key_dim] bf16
    pub gdn_v: DeviceBuf,     // [T, value_dim] bf16
    pub gdn_z: DeviceBuf,     // [T, value_dim] bf16 (in_proj_z out)
    pub gdn_a: DeviceBuf,     // [T, HV] bf16
    pub gdn_b: DeviceBuf,     // [T, HV] bf16
    pub gdn_g: DeviceBuf,     // [T, HV] f32
    pub gdn_beta: DeviceBuf,  // [T, HV] f32
    pub gdn_rec: DeviceBuf,   // [T, value_dim] bf16 (recurrent out)
    pub gdn_ng: DeviceBuf,    // [T, value_dim] bf16 (norm_gate out)
    /// int8 out_proj split-K partials [8, 8, D] f32 (BREADGIN_GDN_INT8 decode path;
    /// KSPLIT = clamp(K/128, 1, 8) = 8 at the production K=val_dim=4096; fixed
    /// address, reused every decode step -> graph-safe). 512 KB.
    pub gdn_out_part: DeviceBuf,
    // QSA
    pub qsa_qg: DeviceBuf,    // [T, 2*H*hd] bf16 (q_proj out)
    pub qsa_q: DeviceBuf,     // [T, H*hd] bf16 (de-interleaved, normed, roped)
    pub qsa_gate: DeviceBuf,  // [T, H*hd] bf16
    pub qsa_k: DeviceBuf,     // [T, HKV*hd] bf16
    pub qsa_v: DeviceBuf,     // [T, HKV*hd] bf16
    pub qsa_idxqk: DeviceBuf, // [T, (IH+1)*ID] bf16
    pub qsa_idx_q: DeviceBuf, // [T, IH*ID] bf16
    pub qsa_idx_kraw: DeviceBuf, // [T, ID] bf16
    pub qsa_indices: DeviceBuf, // [T, QSA_NI] i32
    pub qsa_attn: DeviceBuf,  // [T, H*hd] bf16
    pub qsa_cos: DeviceBuf,   // [T, R] f32 (host-staged per chunk)
    pub qsa_sin: DeviceBuf,   // [T, R] f32
    // PLE
    pub ple_emb: DeviceBuf,   // [T, ple_embed_dim] bf16
    pub ple_key: DeviceBuf,   // [T, HC*D] bf16
    pub ple_val: DeviceBuf,   // [T, D] bf16
    pub ple_gated: DeviceBuf, // [T, HC*D] bf16
    pub ple_toks: DeviceBuf,  // [3*T] i32 (cur, prev1, prev2 — host-staged)
    // MoE
    pub moe_shared: DeviceBuf, // [T, D] bf16 (shared expert down_proj out)
    pub moe_sgate: DeviceBuf,  // [T, 16] bf16 (shared_expert_gate GEMM, N=1 padded)
    /// Persistent MoE decode counters (BREADGIN_MOE_PERSIST=1): 256 u32, ZEROED
    /// once at alloc; the persistent kernel re-zeroes them at the end of every
    /// launch (graph-safe), so they stay valid across launches/replays.
    pub moe_persist_ctr: DeviceBuf, // [256] u32
}

impl Qwen4Scratch {
    pub fn new(dev: i32, t: usize, tc: &TextConfig, dims: &Qwen4Dims) -> Result<Self, String> {
        breadgin_kernels::set_device(dev)?;
        let d = tc.hidden_size;
        let hcd = tc.hc_mult * d;
        let low = dims.hc_lowrank;
        let qkv = tc.linear_num_heads * tc.linear_head_dim;
        let key_dim = (tc.linear_num_heads - tc.gdn_value_heads) / 2 * tc.linear_head_dim;
        let val_dim = tc.gdn_value_heads * tc.linear_head_dim;
        let hq = tc.num_attention_heads * tc.qk_head_dim;
        let hkv = tc.num_key_value_heads * tc.qk_head_dim;
        let idxq = tc.index_n_heads * tc.index_head_dim;
        let idxk = tc.index_head_dim;
        Ok(Self {
            hc_normed: DeviceBuf::alloc(dev, t * hcd * 2)?,
            hc_low: DeviceBuf::alloc(dev, t * low * 2)?,
            hc_mixw: DeviceBuf::alloc(dev, t * hcd * 2)?,
            hc_mixed: DeviceBuf::alloc(dev, t * d * 2)?,
            hc_inj: DeviceBuf::alloc(dev, t * 16 * 2)?,
            hc_inv_rms: DeviceBuf::alloc(dev, t * tc.hc_mult * 4)?,
            hc_part: DeviceBuf::alloc(dev, 8 * 8 * (dims.hc_lowrank + 16) * 4)?,
            gdn_qkv: DeviceBuf::alloc(dev, t * qkv * 2)?,
            gdn_y: DeviceBuf::alloc(dev, t * qkv * 2)?,
            gdn_qk: DeviceBuf::alloc(dev, t * 2 * key_dim * 2)?,
            gdn_q: DeviceBuf::alloc(dev, t * key_dim * 2)?,
            gdn_k: DeviceBuf::alloc(dev, t * key_dim * 2)?,
            gdn_v: DeviceBuf::alloc(dev, t * val_dim * 2)?,
            gdn_z: DeviceBuf::alloc(dev, t * val_dim * 2)?,
            gdn_a: DeviceBuf::alloc(dev, t * tc.gdn_value_heads * 2)?,
            gdn_b: DeviceBuf::alloc(dev, t * tc.gdn_value_heads * 2)?,
            gdn_g: DeviceBuf::alloc(dev, t * tc.gdn_value_heads * 4)?,
            gdn_beta: DeviceBuf::alloc(dev, t * tc.gdn_value_heads * 4)?,
            gdn_rec: DeviceBuf::alloc(dev, t * val_dim * 2)?,
            gdn_ng: DeviceBuf::alloc(dev, t * val_dim * 2)?,
            gdn_out_part: DeviceBuf::alloc(dev, 8 * 8 * d * 4)?,
            qsa_qg: DeviceBuf::alloc(dev, t * 2 * hq * 2)?,
            qsa_q: DeviceBuf::alloc(dev, t * hq * 2)?,
            qsa_gate: DeviceBuf::alloc(dev, t * hq * 2)?,
            qsa_k: DeviceBuf::alloc(dev, t * hkv * 2)?,
            qsa_v: DeviceBuf::alloc(dev, t * hkv * 2)?,
            qsa_idxqk: DeviceBuf::alloc(dev, t * (idxq + idxk) * 2)?,
            qsa_idx_q: DeviceBuf::alloc(dev, t * idxq * 2)?,
            qsa_idx_kraw: DeviceBuf::alloc(dev, t * idxk * 2)?,
            qsa_indices: DeviceBuf::alloc(dev, t * QSA_NI * 4)?,
            qsa_attn: DeviceBuf::alloc(dev, t * hq * 2)?,
            qsa_cos: DeviceBuf::alloc(dev, t * QSA_ROTARY_DIM * 4)?,
            qsa_sin: DeviceBuf::alloc(dev, t * QSA_ROTARY_DIM * 4)?,
            ple_emb: DeviceBuf::alloc(dev, t * dims.ple_embed_dim * 2)?,
            ple_key: DeviceBuf::alloc(dev, t * hcd * 2)?,
            ple_val: DeviceBuf::alloc(dev, t * d * 2)?,
            ple_gated: DeviceBuf::alloc(dev, t * hcd * 2)?,
            ple_toks: DeviceBuf::alloc(dev, 3 * t * 4)?,
            moe_shared: DeviceBuf::alloc(dev, t * d * 2)?,
            moe_sgate: DeviceBuf::alloc(dev, t * 16 * 2)?,
            moe_persist_ctr: DeviceBuf::alloc_zeroed(dev, 256 * 4)?,
        })
    }
}

/// Per-slot PLE state: dilated conv state [HC*D, (K-1)*DIL] BF16 plus the
/// host-side token-history mirror the hash staging needs (the CALLER owns the
/// n-gram history — eos padding + eos-boundary shift semantics per
/// modeling_qwen4_moe.py:826-846 `_shift_right_ignore_eos`).
pub struct Qwen4PleState {
    pub conv: DeviceBuf,       // [HC*D, 9] bf16 (K=4, DIL=3 -> (K-1)*DIL = 9)
    /// [MAX_SPEC_BLOCK, HC*D, 9] bf16 per-row conv-window history for the
    /// DFlash2 deferred commit (the next spec pass / flush rolls `conv` to
    /// hist[pending_accept - 1]).
    pub conv_hist: DeviceBuf,
    pub prev_host: [i32; 2],  // last 2 fed input ids (host mirror)
    pub toks_since_eos: usize, // consecutive non-eos tokens ending at the last fed id
    pub bytes: u64,
}

impl Qwen4PleState {
    pub fn new(dev: i32, tc: &TextConfig) -> Result<Self, String> {
        let c = tc.hc_mult * tc.hidden_size;
        let st_len = 9usize; // (ple_conv_kernel_size 4 - 1) * dilation 3
        let conv = DeviceBuf::alloc_zeroed(dev, c * st_len * 2)?;
        let conv_hist = DeviceBuf::alloc_zeroed(dev, crate::model::MAX_SPEC_BLOCK * c * st_len * 2)?;
        let bytes = (conv.bytes + conv_hist.bytes) as u64;
        Ok(Self { conv, conv_hist, prev_host: [0; 2], toks_since_eos: 0, bytes })
    }

    pub fn reset(&mut self) -> Result<(), String> {
        self.conv.zero()?;
        self.conv_hist.zero()?;
        self.prev_host = [0; 2];
        self.toks_since_eos = 0;
        Ok(())
    }
}

/// cos/sin tables [S, 64] f32 for absolute positions past..past+S (duplicated
/// halves; standard 1-D RoPE — M-RoPE grids identical for text, QSA_MATH §2).
pub fn qsa_rope_tables(s: usize, past: usize, theta: f64) -> (Vec<f32>, Vec<f32>) {
    let r = QSA_ROTARY_DIM;
    let inv_freq: Vec<f32> = (0..r / 2)
        .map(|i| (theta.powf(-((2 * i) as f64) / r as f64)) as f32)
        .collect();
    let mut cos = vec![0.0f32; s * r];
    let mut sin = vec![0.0f32; s * r];
    for t in 0..s {
        let pos = (past + t) as f32;
        for i in 0..r {
            let a = pos * inv_freq[i % (r / 2)];
            cos[t * r + i] = a.cos();
            sin[t * r + i] = a.sin();
        }
    }
    (cos, sin)
}

/// Build the PLE hash inputs (PLANAR layout: [cur | prev1 | prev2], each [S],
/// NEWEST FIRST per position — the breadgin_qple_hash_gather kernel takes three
/// separate arrays) for a chunk of `tokens` at absolute positions
/// past..past+S, given the slot's host history mirror. Implements
/// `_shift_right_ignore_eos` (modeling:826-846): a shifted position is valid
/// iff its source is inside the sequence AND no eos separates it from the
/// current position; otherwise the value is eos. Returns (staging, updated
/// toks_since_eos AFTER the chunk).
pub fn build_ple_token_staging(
    tokens: &[i32], past: usize, prev_host: &[i32; 2], toks_since_eos: usize, eos: i32,
) -> (Vec<i32>, usize) {
    let s = tokens.len();
    let mut cur = Vec::with_capacity(s);
    let mut prev1 = Vec::with_capacity(s);
    let mut prev2 = Vec::with_capacity(s);
    let mut since_eos = toks_since_eos;
    for (t, &tok) in tokens.iter().enumerate() {
        let abs = past + t;
        let seg = since_eos; // non-eos run ending at abs (inclusive)
        cur.push(tok);
        let (p1, p2) = if abs >= 1 && seg >= 1 {
            // prev2 source is abs-2: inside the chunk (t>=2) it is tokens[t-2];
            // at the chunk boundary it is the host mirror's SECOND-to-last
            // token for t==1 (abs-2 = past-1 = prev_host[1]) and the
            // third-to-last slot for t==0 (abs-2 = past-2 = prev_host[0]).
            // Using prev_host[0] for t==1 hashed the wrong trigram for row 1
            // of every multi-token verify pass (S-dependent PLE divergence).
            (
                if t >= 1 { tokens[t - 1] } else { prev_host[1] },
                if t >= 2 { tokens[t - 2] } else if t == 1 { prev_host[1] } else { prev_host[0] },
            )
        } else {
            (eos, eos)
        };
        let p2 = if abs >= 2 && seg >= 2 { p2 } else { eos };
        prev1.push(p1);
        prev2.push(p2);
        if tok == eos {
            since_eos = 0;
        } else {
            since_eos += 1;
        }
    }
    cur.extend(prev1);
    cur.extend(prev2);
    (cur, since_eos)
}

/// Update the slot's PLE host mirror after feeding `tokens`.
pub fn update_ple_host(state: &mut Qwen4PleState, tokens: &[i32], eos: i32) {
    if tokens.len() >= 2 {
        state.prev_host = [tokens[tokens.len() - 2], tokens[tokens.len() - 1]];
    } else if tokens.len() == 1 {
        state.prev_host = [state.prev_host[1], tokens[0]];
    }
    for &t in tokens {
        if t == eos {
            state.toks_since_eos = 0;
        } else {
            state.toks_since_eos += 1;
        }
    }
}

/// Borrowed hyper-connection block weights (per-layer blocks own DeviceBufs;
/// the top-level mixer's are looked up from top_level_extras).
pub struct HcW<'a> {
    pub hc_norm: &'a DeviceBuf,
    pub mix_down: &'a DeviceBuf,
    pub mix_up: &'a DeviceBuf,
    pub block_inject: Option<&'a DeviceBuf>,
    /// int8 W8A16 group-128 chain GEMM weights (BREADGIN_HC_INT8=1, default OFF;
    /// DP5 phase 2). None on the top-level mixer (stays BF16) and when the
    /// flag was unset at load.
    pub int8: Option<&'a HcInt8Weights>,
}

impl<'a> From<&'a Qwen4HcWeights> for HcW<'a> {
    fn from(hc: &'a Qwen4HcWeights) -> Self {
        HcW { hc_norm: &hc.hc_norm, mix_down: &hc.mix_down, mix_up: &hc.mix_up, block_inject: hc.block_inject.as_ref(), int8: hc.int8.as_ref() }
    }
}

fn lin(
    cublas: &CublasHandle, x: &DeviceBuf, w: &DeviceBuf, out: &DeviceBuf,
    s: usize, n: usize, k: usize, op: &str,
) -> Result<(), String> {
    check(
        // q4 row-invariant dispatch: row m of an M<=8 launch is bit-identical
        // to the M=1 launch (spec-decode losslessness; GLM keeps the original
        // breadgin_linear_bf16 dispatch).
        unsafe { breadgin_kernels::breadgin_linear_bf16_q4(cublas.raw, x.as_ptr(), w.as_ptr(), out.as_mut_ptr(), s as i32, n as i32, k as i32) },
        op,
    )
}

/// One qwen4 GatedResidual mix chain (hc_norm -> down/silu -> up/sigmoid ->
/// mean over branches), writing `mixed` [S, D] and (when the block has
/// block_inject) `inj` [S, 16] (2*sigmoid(inj/HC); columns [0,HC) are the
/// branch weights).
///
/// BREADGIN_HC_FUSED=1 (decode-perf DP2c) dispatches the fused two-kernel chain
/// (breadgin_qhc_fused_down + breadgin_qhc_fused_up) instead of the 7-launch chain;
/// accumulation order differs -> outputs re-baselined by design. Default OFF:
/// the DP2c perf gate FAILED (fused chain ~1.86 ms/step vs 0.89 unfused — the
/// custom GEMV is ~2x slower than the cuBLAS dispatch at D=2048/HC=4), so the
/// path stays opt-in for experimentation.
#[allow(clippy::too_many_arguments)]
fn hc_mix_chain(
    st: &StageRunner, tc: &TextConfig, hc: &HcW,
    x: &DeviceBuf, normed: &DeviceBuf, low: &DeviceBuf, mixw: &DeviceBuf,
    mixed: &DeviceBuf, inj: Option<&DeviceBuf>, inv_rms: &DeviceBuf,
    part: &DeviceBuf, s: usize,
) -> Result<(), String> {
    let cublas = &st.cublas;
    let d = tc.hidden_size;
    let hcd = tc.hc_mult * d;
    let eps = tc.rms_norm_eps;
    // BREADGIN_HC_INT8=1 (decode-perf DP5 phase 2): int8 W8A16 group-128 chain
    // GEMMs with FUSED elementwise ops — the branch RMS norm is fused into
    // the split-K x-load (normed never materialized), the reduce folds
    // silu_div (down) and sigmoid2_div (inj), and the up GEMM bakes the
    // sigmoid into its epilogue; mix_mean applies the norm inline on a wide
    // grid. 4 launches vs the BF16 path's 7 (the chain is launch-bound at
    // this shape — see PERF_ROADMAP section 4 HC_FUSED entry). Weights are
    // quantized at MODEL LOAD only when the flag is set; the call site
    // re-checks it, so unsetting at runtime falls back to the BF16 path
    // byte-identically. Decode/verify only (s <= 8); prefill keeps the BF16
    // cuBLAS dispatch. Takes PRECEDENCE over BREADGIN_HC_FUSED when both are set
    // (HC_FUSED failed its DP2c perf gate and stays opt-in). The fused ops
    // apply on the f32 accumulator with ONE bf16 round (the BF16 path rounds
    // each GEMM output before the elementwise op) -> int8-path outputs
    // re-baselined by design.
    let hc_int8_on = s <= 8
        && hc.int8.is_some()
        && crate::model::hc_int8_enabled();
    if hc_int8_on {
        let q8 = hc.int8.as_ref().unwrap();
        let has_inj = hc.block_inject.is_some() && inj.is_some();
        // down [256, hcd] + inj [16, hcd] in ONE split-K launch (17 row-tiles
        // x KSPLIT=8 K-chunks = 136 blocks) with the branch RMS norm fused
        // into the x-load, + fixed-order reduce with fused silu_div (down) /
        // sigmoid2_div (inj) epilogues. The inj GEMM only depends on the
        // normed x, so computing it here (instead of after mix_mean as in the
        // BF16 path) is hazard-free: outputs land in disjoint buffers
        // (low / inj_out).
        check(
            unsafe {
                breadgin_kernels::breadgin_qhc_down_inj_i8_splitk(
                    x.as_ptr(), hc.hc_norm.as_ptr(),
                    q8.down.as_ptr(), q8.down_s.as_ptr(),
                    q8.inj.as_ptr(), q8.inj_s.as_ptr(),
                    part.as_mut_ptr(), low.as_mut_ptr(),
                    inj.map_or(std::ptr::null_mut(), |b| b.as_mut_ptr()),
                    s as i32, hcd as i32, has_inj as i32, tc.hc_mult as f32,
                    tc.hc_mult as i32, eps,
                )
            },
            "q4_hc_down_inj_i8_splitk",
        )?;
        // up [hcd, 256] int8 mma GEMM with fused sigmoid epilogue (N=8192 ->
        // 512 row-tile blocks, K=256 needs no split).
        check(
            unsafe {
                breadgin_kernels::breadgin_qhc_up_i8(
                    low.as_ptr(), q8.up.as_ptr(), q8.up_s.as_ptr(), mixw.as_mut_ptr(),
                    s as i32, hcd as i32, 256 as i32,
                )
            },
            "q4_hc_up_i8",
        )?;
        // mix_mean with the branch RMS norm applied inline (wide grid — the
        // plain kernel's S blocks are latency-bound at decode shapes).
        check(
            unsafe {
                breadgin_kernels::breadgin_qhc_mix_mean_norm(
                    mixw.as_ptr(), x.as_ptr(), hc.hc_norm.as_ptr(), mixed.as_mut_ptr(),
                    s as i32, tc.hc_mult as i32, d as i32, eps,
                )
            },
            "q4_hc_mix_mean_norm",
        )?;
        return Ok(());
    }
    let hc_fused = std::env::var("BREADGIN_HC_FUSED").map_or(false, |v| v == "1")
        && tc.hc_mult <= 8
        && hcd % 256 == 0
        && hcd / 256 <= 32;
    if hc_fused {
        check(
            unsafe {
                breadgin_kernels::breadgin_qhc_fused_down(
                    x.as_ptr(), hc.hc_norm.as_ptr(), hc.mix_down.as_ptr(),
                    inv_rms.as_f32_mut_ptr(), normed.as_mut_ptr(), low.as_mut_ptr(),
                    s as i32, d as i32, tc.hc_mult as i32, 256, eps,
                )
            },
            "q4_hc_fused_down",
        )?;
        check(
            unsafe {
                breadgin_kernels::breadgin_qhc_fused_up(
                    normed.as_ptr(), hc.mix_up.as_ptr(),
                    hc.block_inject.map_or(std::ptr::null(), |w| w.as_ptr()),
                    low.as_ptr(), mixw.as_mut_ptr(), mixed.as_mut_ptr(),
                    inj.map_or(std::ptr::null_mut(), |b| b.as_mut_ptr()),
                    s as i32, d as i32, tc.hc_mult as i32, 256,
                )
            },
            "q4_hc_fused_up",
        )?;
        return Ok(());
    }
    check(
        unsafe { breadgin_kernels::breadgin_qhc_norm(x.as_ptr(), hc.hc_norm.as_ptr(), normed.as_mut_ptr(), s as i32, hcd as i32, d as i32, eps) },
        "q4_hc_norm",
    )?;
    lin(cublas, normed, hc.mix_down, low, s, 256, hcd, "q4_hc_down")?;
    check(
        unsafe { breadgin_kernels::breadgin_qhc_silu_div(low.as_ptr(), low.as_mut_ptr(), (s * 256) as i64, tc.hc_mult as f32) },
        "q4_hc_silu_div",
    )?;
    lin(cublas, low, hc.mix_up, mixw, s, hcd, 256, "q4_hc_up")?;
    check(
        unsafe { breadgin_kernels::breadgin_qhc_sigmoid(mixw.as_ptr(), mixw.as_mut_ptr(), (s * hcd) as i64) },
        "q4_hc_sigmoid",
    )?;
    check(
        unsafe { breadgin_kernels::breadgin_qhc_mix_mean(mixw.as_ptr(), normed.as_ptr(), mixed.as_mut_ptr(), s as i32, tc.hc_mult as i32, d as i32) },
        "q4_hc_mix_mean",
    )?;
    if let (Some(w_inj), Some(inj_out)) = (hc.block_inject, inj) {
        lin(cublas, normed, w_inj, inj_out, s, 16, hcd, "q4_hc_inj_gemm")?;
        check(
            unsafe { breadgin_kernels::breadgin_qhc_sigmoid2_div(inj_out.as_ptr(), inj_out.as_mut_ptr(), (s * 16) as i64, tc.hc_mult as f32) },
            "q4_hc_sigmoid2_div",
        )?;
    }
    Ok(())
}

/// GDN (linear_attention) layer forward on `x` -> `out` (both [S, D]).
/// In speculative mode the state commit is DEFERRED (GLM KDA pending_accept
/// machinery): the conv rolls its window from the per-row hist and writes new
/// per-row hist entries; the recurrent kernel replays the previous chunk's
/// pending rows into the committed state, steps the S candidate rows WITHOUT
/// committing, and stashes this chunk's q/k/v/g/beta for the next replay.
#[allow(clippy::too_many_arguments)]
fn run_gdn_forward(
    st: &StageRunner, q4: &Qwen4Scratch, tc: &TextConfig, g: &GdnWeights,
    gst: &GdnLayerState, x: &DeviceBuf, out: &DeviceBuf, s: usize,
    speculative: bool, d_prev_accept: *const i32,
) -> Result<(), String> {
    let cublas = &st.cublas;
    let d = tc.hidden_size;
    let hd = tc.linear_head_dim;
    let hv = tc.gdn_value_heads;
    let hk = (tc.linear_num_heads - hv) / 2;
    let qkv = tc.linear_num_heads * hd;
    let key_dim = hk * hd;
    let val_dim = hv * hd;
    let prof3 = s == 1
        && std::env::var("BREADGIN_DECODE_PROFILE").map_or(false, |v| v == "3");
    macro_rules! p3_begin {
        ($name:expr) => {
            if prof3 {
                PROF3.with(|p| p.borrow_mut().begin(st.dev, &st.stream, $name))?;
            }
        };
    }
    macro_rules! p3_end {
        () => {
            if prof3 {
                PROF3.with(|p| p.borrow_mut().end(st.dev, &st.stream))?;
            }
        };
    }

    p3_begin!("gdn_proj");
    // BREADGIN_GDN_INT8=1 (decode-perf lever 4 phase 1): int8 W8A16 group-128
    // decode projections (qkv/z via in-register dequant + the SAME mma.sync
    // bf16 accumulation as the BF16 kernel; a/b stay BF16). Weights are
    // quantized at MODEL LOAD only when the flag is set; the call site
    // re-checks it, so unsetting at runtime falls back to the BF16 path
    // byte-identically. Decode/verify only (s <= 8); prefill keeps cuBLAS BF16.
    let gdn_int8_on = s <= 8
        && g.int8.is_some()
        && crate::model::gdn_int8_enabled();
    // BREADGIN_GDN_PROJ_GROUP (decode-perf DP2c): the four in-projection GEMMs
    // in ONE launch (bit-identical per-row math; see breadgin_qgdn_proj_grouped).
    // Default ON (CLI gate: byte-identical output vs the 4-launch path;
    // profile 1.200 -> 1.056 ms/step). BREADGIN_GDN_PROJ_GROUP=0 opts out.
    let gdn_grouped = s <= 8
        && std::env::var("BREADGIN_GDN_PROJ_GROUP").map_or(true, |v| v != "0");
    if gdn_int8_on {
        let q8 = g.int8.as_ref().unwrap();
        check(
            unsafe {
                breadgin_kernels::breadgin_qgdn_proj_grouped_int8(
                    x.as_ptr(),
                    q8.qkv.as_ptr(), q8.qkv_s.as_ptr(), q4.gdn_qkv.as_mut_ptr(), qkv as i32,
                    g.in_proj_a.as_ptr(), q4.gdn_a.as_mut_ptr(), hv as i32,
                    g.in_proj_b.as_ptr(), q4.gdn_b.as_mut_ptr(), hv as i32,
                    q8.z.as_ptr(), q8.z_s.as_ptr(), q4.gdn_z.as_mut_ptr(), val_dim as i32,
                    s as i32, d as i32,
                )
            },
            "q4_gdn_proj_grouped_int8",
        )?;
    } else if gdn_grouped {
        check(
            unsafe {
                breadgin_kernels::breadgin_qgdn_proj_grouped(
                    x.as_ptr(),
                    g.in_proj_qkv.as_ptr(), q4.gdn_qkv.as_mut_ptr(), qkv as i32,
                    g.in_proj_a.as_ptr(), q4.gdn_a.as_mut_ptr(), hv as i32,
                    g.in_proj_b.as_ptr(), q4.gdn_b.as_mut_ptr(), hv as i32,
                    g.in_proj_z.as_ptr(), q4.gdn_z.as_mut_ptr(), val_dim as i32,
                    s as i32, d as i32,
                )
            },
            "q4_gdn_proj_grouped",
        )?;
    } else {
        lin(cublas, x, &g.in_proj_qkv, &q4.gdn_qkv, s, qkv, d, "q4_gdn_qkv")?;
        lin(cublas, x, &g.in_proj_a, &q4.gdn_a, s, hv, d, "q4_gdn_a")?;
        lin(cublas, x, &g.in_proj_b, &q4.gdn_b, s, hv, d, "q4_gdn_b")?;
        lin(cublas, x, &g.in_proj_z, &q4.gdn_z, s, val_dim, d, "q4_gdn_z")?;
    }
    p3_end!();

    p3_begin!("gdn_core");

    // Depthwise causal conv + SiLU (state packed [C, K-1]). Eager: state
    // updated in place. Speculative: per-row hist + deferred commit (the next
    // pass's roll / a flush commits it); y math bitwise-identical.
    if speculative {
        check(
            unsafe {
                breadgin_kernels::breadgin_qgdn_conv1d_silu_spec_d(
                    q4.gdn_qkv.as_ptr(), g.conv1d.as_ptr(),
                    gst.conv.as_mut_ptr(), gst.conv_hist.as_mut_ptr(),
                    d_prev_accept,
                    q4.gdn_y.as_mut_ptr(), s as i32, qkv as i32, tc.linear_conv_kernel_dim as i32,
                )
            },
            "q4_gdn_conv_spec",
        )?;
    } else {
        check(
            unsafe {
                breadgin_kernels::breadgin_qgdn_conv1d_silu(
                    q4.gdn_qkv.as_ptr(), g.conv1d.as_ptr(),
                    gst.conv.as_ptr(), gst.conv.as_mut_ptr(),
                    q4.gdn_y.as_mut_ptr(), s as i32, qkv as i32, tc.linear_conv_kernel_dim as i32, 1,
                )
            },
            "q4_gdn_conv",
        )?;
    }

    // DP4 fused decode paths: the recurrent kernel reads q/k/v DIRECTLY from
    // the fused conv output (per-token [q | k | v]) and folds the gating
    // (prologue) and RMSNormGated + sigmoid z gate (epilogue) — bitwise
    // identical to the unfused {split x2, gating, recurrent, norm_gate}
    // sequence, 6 -> 2 launches per layer at S==1 (conv + fused recurrent).
    // The prefill branch (non-spec S >= 2) keeps the original split + gating
    // + prefill + norm_gate sequence untouched.
    if speculative {
        if s > crate::model::MAX_SPEC_BLOCK {
            return Err("qwen4 spec GDN block exceeds MAX_SPEC_BLOCK".to_string());
        }
        // Replay the previous chunk's pending rows into the committed state,
        // step the S candidates WITHOUT committing (reading the fused conv
        // output + in-kernel gates), then stash this chunk's rows for the
        // next replay. Final output is the normed+gated y (norm_gate folded
        // into the recurrent epilogue).
        check(
            unsafe {
                breadgin_kernels::breadgin_qgdn_recurrent_fused_spec_d(
                    gst.pend_q.as_ptr(), gst.pend_k.as_ptr(), gst.pend_v.as_ptr(),
                    gst.pend_g.as_f32_ptr(), gst.pend_beta.as_f32_ptr(),
                    d_prev_accept,
                    q4.gdn_y.as_ptr(),
                    q4.gdn_a.as_ptr(), q4.gdn_b.as_ptr(),
                    g.a_log.as_f32_ptr(), g.dt_bias.as_f32_ptr(),
                    q4.gdn_z.as_ptr(), g.norm.as_ptr(),
                    s as i32,
                    gst.recurrent.as_f32_mut_ptr(), q4.gdn_ng.as_mut_ptr(),
                    1, hk as i32, hv as i32,
                )
            },
            "q4_gdn_recurrent_spec",
        )?;
        check(
            unsafe {
                breadgin_kernels::breadgin_qgdn_save_pending_fused(
                    q4.gdn_y.as_ptr(),
                    q4.gdn_a.as_ptr(), q4.gdn_b.as_ptr(),
                    g.a_log.as_f32_ptr(), g.dt_bias.as_f32_ptr(),
                    gst.pend_q.as_mut_ptr(), gst.pend_k.as_mut_ptr(), gst.pend_v.as_mut_ptr(),
                    gst.pend_g.as_f32_mut_ptr(), gst.pend_beta.as_f32_mut_ptr(),
                    s as i32, hk as i32, hv as i32,
                )
            },
            "q4_gdn_save_pending",
        )?;
    } else if s == 1 {
        check(
            unsafe {
                breadgin_kernels::breadgin_qgdn_recurrent_fused(
                    q4.gdn_y.as_ptr(),
                    q4.gdn_a.as_ptr(), q4.gdn_b.as_ptr(),
                    g.a_log.as_f32_ptr(), g.dt_bias.as_f32_ptr(),
                    q4.gdn_z.as_ptr(), g.norm.as_ptr(),
                    gst.recurrent.as_f32_mut_ptr(), q4.gdn_ng.as_mut_ptr(),
                    1, 1, hk as i32, hv as i32,
                )
            },
            "q4_gdn_recurrent_fused",
        )?;
    } else {
        // Split conv output into contiguous q/k/v (token-major [S, H, hd]).
        check(
            unsafe { breadgin_kernels::breadgin_split_2d_bf16(q4.gdn_y.as_ptr(), q4.gdn_qk.as_mut_ptr(), q4.gdn_v.as_mut_ptr(), s as i32, (2 * key_dim) as i32, val_dim as i32) },
            "q4_gdn_split_qkv",
        )?;
        check(
            unsafe { breadgin_kernels::breadgin_split_2d_bf16(q4.gdn_qk.as_ptr(), q4.gdn_q.as_mut_ptr(), q4.gdn_k.as_mut_ptr(), s as i32, key_dim as i32, key_dim as i32) },
            "q4_gdn_split_qk",
        )?;

        check(
            unsafe {
                breadgin_kernels::breadgin_qgdn_gating(
                    q4.gdn_a.as_ptr(), q4.gdn_b.as_ptr(),
                    g.a_log.as_f32_ptr(), g.dt_bias.as_f32_ptr(),
                    q4.gdn_g.as_f32_mut_ptr(), q4.gdn_beta.as_f32_mut_ptr(),
                    s as i32, hv as i32,
                )
            },
            "q4_gdn_gating",
        )?;

        check(
            unsafe {
                breadgin_kernels::breadgin_qgdn_prefill(
                    q4.gdn_q.as_ptr(), q4.gdn_k.as_ptr(), q4.gdn_v.as_ptr(),
                    q4.gdn_g.as_f32_ptr(), q4.gdn_beta.as_f32_ptr(),
                    gst.recurrent.as_f32_mut_ptr(), q4.gdn_rec.as_mut_ptr(),
                    s as i32, 1, hk as i32, hv as i32,
                )
            },
            "q4_gdn_prefill",
        )?;

        check(
            unsafe {
                breadgin_kernels::breadgin_qgdn_norm_gate(
                    q4.gdn_rec.as_ptr(), q4.gdn_z.as_ptr(), g.norm.as_ptr(),
                    q4.gdn_ng.as_mut_ptr(), s as i32, hv as i32, hd as i32,
                )
            },
            "q4_gdn_norm_gate",
        )?;
    }
    p3_end!();
    p3_begin!("gdn_out");
    if gdn_int8_on {
        // int8 out_proj SPLIT-K decode GEMM: K split into 4 chunks (512 blocks
        // vs 128 — the plain launch is occupancy-bound on 170 SMs); f32
        // partials in q4.gdn_out_part, fixed-order deterministic reduce -> bf16.
        // Replaces the cuBLAS BF16 dispatch only on the int8 decode path.
        let q8 = g.int8.as_ref().unwrap();
        check(
            unsafe {
                breadgin_kernels::breadgin_qgdn_out_i8_splitk(
                    q4.gdn_ng.as_ptr(), q8.out.as_ptr(), q8.out_s.as_ptr(),
                    q4.gdn_out_part.as_mut_ptr(), out.as_mut_ptr(),
                    s as i32, d as i32, val_dim as i32,
                )
            },
            "q4_gdn_out_i8_splitk",
        )?;
    } else {
        lin(cublas, &q4.gdn_ng, &g.out_proj, out, s, d, val_dim, "q4_gdn_out")?;
    }
    p3_end!();
    Ok(())
}

/// QSA (full_attention) layer forward on `x` -> `out` (both [S, D]).
/// cos/sin are the host-staged per-chunk tables in `q4`; the indexer pool /
/// tail / KV caches live in `qst`; the absolute past comes from
/// `sc.d_step_params[0]` (device — graph-safe). In speculative mode the tail
/// state commit is DEFERRED: the tail is rolled from the per-row hist, per-row
/// hist entries are written, and the pool/KV appends stay position-indexed
/// (abandoned rows are overwritten by later passes).
#[allow(clippy::too_many_arguments)]
fn run_qsa_forward(
    st: &StageRunner, q4: &Qwen4Scratch, tc: &TextConfig, q: &QsaWeights,
    qst: &QsaLayerState, x: &DeviceBuf, out: &DeviceBuf, s: usize,
    speculative: bool, d_prev_accept: *const i32,
) -> Result<(), String> {
    let cublas = &st.cublas;
    let d = tc.hidden_size;
    let hd = tc.qk_head_dim;
    let hq = tc.num_attention_heads;
    let hkv = tc.num_key_value_heads;
    let id = tc.index_head_dim;
    let ih = tc.index_n_heads;
    let eps = tc.rms_norm_eps;
    let max_blocks = qst.max_seq.div_ceil(tc.index_compress_ratio.max(1));
    let d_past = st.scratch.d_step_params.as_i32_ptr(); // [0] = past_len
    let prof3 = s == 1
        && std::env::var("BREADGIN_DECODE_PROFILE").map_or(false, |v| v == "3");
    macro_rules! p3_begin {
        ($name:expr) => {
            if prof3 {
                PROF3.with(|p| p.borrow_mut().begin(st.dev, &st.stream, $name))?;
            }
        };
    }
    macro_rules! p3_end {
        () => {
            if prof3 {
                PROF3.with(|p| p.borrow_mut().end(st.dev, &st.stream))?;
            }
        };
    }

    // q_proj -> de-interleave -> per-head RMSNorm (weight-multiply).
    p3_begin!("qsa_proj");
    lin(cublas, x, &q.q_proj, &q4.qsa_qg, s, 2 * hq * hd, d, "q4_qsa_qproj")?;
    check(
        unsafe { breadgin_kernels::breadgin_qsa_split_qgate(q4.qsa_qg.as_ptr(), q4.qsa_q.as_mut_ptr(), q4.qsa_gate.as_mut_ptr(), s as i32, hq as i32, hd as i32) },
        "q4_qsa_split",
    )?;
    check(
        unsafe { breadgin_kernels::breadgin_qsa_head_norm(q4.qsa_q.as_ptr(), q.q_norm.as_ptr(), q4.qsa_q.as_mut_ptr(), s as i32, hq as i32, hd as i32, eps) },
        "q4_qsa_qnorm",
    )?;
    lin(cublas, x, &q.k_proj, &q4.qsa_k, s, hkv * hd, d, "q4_qsa_kproj")?;
    lin(cublas, x, &q.v_proj, &q4.qsa_v, s, hkv * hd, d, "q4_qsa_vproj")?;
    check(
        unsafe { breadgin_kernels::breadgin_qsa_head_norm(q4.qsa_k.as_ptr(), q.k_norm.as_ptr(), q4.qsa_k.as_mut_ptr(), s as i32, hkv as i32, hd as i32, eps) },
        "q4_qsa_knorm",
    )?;
    p3_end!();

    // Indexer: q/k split, q norm (k stays RAW), rope on q.
    p3_begin!("qsa_idxproj");
    lin(cublas, x, &q.idx_qk_proj, &q4.qsa_idxqk, s, (ih + 1) * id, d, "q4_qsa_idxproj")?;
    check(
        unsafe { breadgin_kernels::breadgin_split_2d_bf16(q4.qsa_idxqk.as_ptr(), q4.qsa_idx_q.as_mut_ptr(), q4.qsa_idx_kraw.as_mut_ptr(), s as i32, (ih * id) as i32, id as i32) },
        "q4_qsa_idxsplit",
    )?;
    check(
        unsafe { breadgin_kernels::breadgin_qsa_head_norm(q4.qsa_idx_q.as_ptr(), q.idx_q_norm.as_ptr(), q4.qsa_idx_q.as_mut_ptr(), s as i32, ih as i32, id as i32, eps) },
        "q4_qsa_idxqnorm",
    )?;
    p3_end!();

    // Partial RoPE (first 64 dims, half-split) on q/k and indexer q.
    p3_begin!("qsa_pool");
    check(
        unsafe {
            breadgin_kernels::breadgin_qsa_rope(
                q4.qsa_q.as_mut_ptr(), q4.qsa_k.as_mut_ptr(),
                q4.qsa_cos.as_f32_ptr(), q4.qsa_sin.as_f32_ptr(),
                s as i32, 1, hq as i32, hkv as i32, hd as i32,
            )
        },
        "q4_qsa_rope",
    )?;
    check(
        unsafe {
            breadgin_kernels::breadgin_qsa_rope(
                q4.qsa_idx_q.as_mut_ptr(), std::ptr::null_mut(),
                q4.qsa_cos.as_f32_ptr(), q4.qsa_sin.as_f32_ptr(),
                s as i32, 1, ih as i32, 0, id as i32,
            )
        },
        "q4_qsa_idxrope",
    )?;

    // Pool append (mean -> RMSNorm(idx_k_norm) -> group-start rope) + tail rotate.
    // Speculative: roll the tail from the per-row hist FIRST (so the group-mean
    // gather sees the committed-prefix tail), write per-row tail hist entries,
    // then run the unchanged pool append (its eager tail update is discarded —
    // the next roll overwrites it).
    if speculative {
        check(
            unsafe {
                breadgin_kernels::breadgin_qsa_tail_roll_d(
                    qst.tail_hist_k.as_ptr(), qst.tail_hist_cs.as_f32_ptr(),
                    d_prev_accept,
                    qst.tail_k.as_mut_ptr(), qst.tail_cs.as_f32_mut_ptr(),
                )
            },
            "q4_qsa_tail_roll",
        )?;
        if s > crate::model::MAX_SPEC_BLOCK {
            return Err("qwen4 spec QSA block exceeds MAX_SPEC_BLOCK".to_string());
        }
        check(
            unsafe {
                breadgin_kernels::breadgin_qsa_tail_update_spec_d(
                    q4.qsa_idx_kraw.as_ptr(), q4.qsa_cos.as_f32_ptr(), q4.qsa_sin.as_f32_ptr(),
                    d_past,
                    qst.tail_k.as_ptr(), qst.tail_cs.as_f32_ptr(),
                    qst.tail_hist_k.as_mut_ptr(), qst.tail_hist_cs.as_f32_mut_ptr(),
                    s as i32, 1,
                )
            },
            "q4_qsa_tail_hist",
        )?;
    }
    check(
        unsafe {
            breadgin_kernels::breadgin_qsa_pool_append(
                q4.qsa_idx_kraw.as_ptr(), q4.qsa_cos.as_f32_ptr(), q4.qsa_sin.as_f32_ptr(),
                qst.tail_k.as_mut_ptr(), qst.tail_cs.as_f32_mut_ptr(),
                d_past, qst.pool.as_mut_ptr(), q.idx_k_norm.as_ptr(),
                s as i32, 1, max_blocks as i32,
            )
        },
        "q4_qsa_pool",
    )?;
    p3_end!();

    // Block top-k (relu-sum scores, stable, 2051 indices with -1 padding).
    // Parallel rank-count variant (BITWISE-identical selection — same blocks,
    // same order, ties -> lowest index; see the kernel comment), default ON
    // for decode (S==1): qsa_topk 2.36 -> 0.21 ms/step. BREADGIN_QSA_TOPK_PAR=0
    // opts out (shared serial-argmax kernel). Prefill and the drafter path
    // are untouched.
    p3_begin!("qsa_topk");
    let topk_par = s == 1
        && std::env::var("BREADGIN_QSA_TOPK_PAR").map_or(true, |v| v != "0");
    if topk_par {
        check(
            unsafe {
                breadgin_kernels::breadgin_qsa_indexer_topk_par(
                    q4.qsa_idx_q.as_ptr(), qst.pool.as_ptr(),
                    d_past, q4.qsa_indices.as_i32_mut_ptr(),
                    s as i32, 1, max_blocks as i32,
                )
            },
            "q4_qsa_topk_par",
        )?;
    } else {
        check(
            unsafe {
                breadgin_kernels::breadgin_qsa_indexer_topk(
                    q4.qsa_idx_q.as_ptr(), qst.pool.as_ptr(),
                    d_past, q4.qsa_indices.as_i32_mut_ptr(),
                    s as i32, 1, max_blocks as i32,
                )
            },
            "q4_qsa_topk",
        )?;
    }
    p3_end!();

    // Append roped K + V to the head-major caches.
    p3_begin!("qsa_append");
    check(
        unsafe {
            breadgin_kernels::breadgin_qsa_cache_append(
                q4.qsa_k.as_ptr(), q4.qsa_v.as_ptr(),
                qst.k_cache.as_mut_ptr(), qst.v_cache.as_mut_ptr(),
                d_past, s as i32, hkv as i32, hd as i32, qst.max_seq as i32,
            )
        },
        "q4_qsa_append",
    )?;
    p3_end!();

    // Sparse attention over the selected indices.
    // Default: the warp-per-index restructured kernel (same one the MTP
    // drafter uses; identical signature/shapes, real KV-cache layout).
    // Pass-1 scores + softmax are computed with the same per-index warp
    // reduction; pass-2 accumulates 8-dim lane slices with a cross-warp
    // partial sum, so outputs are NOT bitwise vs the old serial kernel —
    // parity <=1e-2 (bf16 output rounding dominates), re-baselined.
    // BREADGIN_QSA_ATTN_FAST=0 opts out (legacy serial kernel).
    p3_begin!("qsa_attn");
    let qsa_fast = std::env::var("BREADGIN_QSA_ATTN_FAST").map_or(true, |v| v != "0");
    if qsa_fast {
        check(
            unsafe {
                breadgin_kernels::breadgin_qsa_attn_mtp(
                    q4.qsa_q.as_ptr(), qst.k_cache.as_ptr(), qst.v_cache.as_ptr(),
                    q4.qsa_indices.as_i32_ptr(), q4.qsa_attn.as_mut_ptr(),
                    s as i32, 1, qst.max_seq as i32, hq as i32, hkv as i32,
                )
            },
            "q4_qsa_attn_fast",
        )?;
    } else {
        check(
            unsafe {
                breadgin_kernels::breadgin_qsa_attn(
                    q4.qsa_q.as_ptr(), qst.k_cache.as_ptr(), qst.v_cache.as_ptr(),
                    q4.qsa_indices.as_i32_ptr(), q4.qsa_attn.as_mut_ptr(),
                    s as i32, 1, qst.max_seq as i32, hq as i32, hkv as i32,
                )
            },
            "q4_qsa_attn",
        )?;
    };

    // Output gating: out *= sigmoid(gate) (modeling:1485-1487).
    check(
        unsafe { breadgin_kernels::breadgin_qsa_mul_sigmoid(q4.qsa_attn.as_mut_ptr(), q4.qsa_gate.as_ptr(), (s * hq * hd) as i64) },
        "q4_qsa_gate",
    )?;
    lin(cublas, &q4.qsa_attn, &q.o_proj, out, s, d, hq * hd, "q4_qsa_o")?;
    p3_end!();
    Ok(())
}

/// Qwen4 MoE forward: FP32 softmax router -> top-8-on-probs -> renorm ->
/// Marlin W4A16 grouped GEMM + sigmoid-gated shared expert ADDED
/// (modeling:732-741). RouterKind dispatch: the GLM sigmoid router kernel is
/// NOT called on this path.
#[allow(clippy::too_many_arguments)]
// BREADGIN_DECODE_PROFILE=3 fine-grained phase accumulator (qwen4 decode, eager
// mode — level >= 2 disables graph capture in forward_chunk_pipeline). Named
// segments record CUDA-event pairs from a reusable pool; elapsed times are
// accumulated per name and printed as one [decodeprof3] line per step after
// the body's final sync. Debug-only; no behavior change when the env is unset
// or a different level.
#[derive(Default)]
struct Prof3State {
    evs: Vec<breadgin_kernels::CudaEvent>,
    /// LIFO stack of open segments (name, begin event index) — nesting-safe.
    stack: Vec<(&'static str, usize)>,
    /// Closed segments (name, begin, end) — elapsed read at flush, after the
    /// body-final stream sync (events must be complete before elapsed_ms).
    done: Vec<(&'static str, usize, usize)>,
    acc: Vec<(&'static str, f32, u64)>,
    pos: usize,
}

impl Prof3State {
    fn record_ev(&mut self, dev: i32, stream: &breadgin_kernels::CudaStream) -> Result<usize, String> {
        if self.pos >= self.evs.len() {
            self.evs.push(breadgin_kernels::CudaEvent::new_timing(dev)?);
        }
        self.evs[self.pos].record(stream)?;
        self.pos += 1;
        Ok(self.pos - 1)
    }
    fn begin(&mut self, dev: i32, stream: &breadgin_kernels::CudaStream, name: &'static str) -> Result<(), String> {
        let b = self.record_ev(dev, stream)?;
        self.stack.push((name, b));
        Ok(())
    }
    fn end(&mut self, dev: i32, stream: &breadgin_kernels::CudaStream) -> Result<(), String> {
        let e = self.record_ev(dev, stream)?;
        let (name, b) = self.stack.pop().ok_or("prof3: end without begin")?;
        self.done.push((name, b, e));
        Ok(())
    }
    fn flush(&mut self, step_id: u64) {
        for (name, b, e) in &self.done {
            let ms = self.evs[*b].elapsed_ms(&self.evs[*e]).unwrap_or(0.0);
            match self.acc.iter_mut().find(|(n, _, _)| *n == *name) {
                Some((_, total, cnt)) => {
                    *total += ms;
                    *cnt += 1;
                }
                None => self.acc.push((name, ms, 1)),
            }
        }
        self.done.clear();
        let mut acc = std::mem::take(&mut self.acc);
        acc.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        let line: String = acc
            .iter()
            .map(|(n, ms, cnt)| format!("{}={:.3}({}) ", n, ms, cnt))
            .collect();
        eprintln!("[decodeprof3] step={} {}", step_id, line.trim_end());
        self.stack.clear();
        self.pos = 0;
    }
}

thread_local! {
    static PROF3: std::cell::RefCell<Prof3State> = std::cell::RefCell::new(Prof3State::default());
}

fn run_qwen4_moe_forward(
    st: &StageRunner, q4: &Qwen4Scratch, tc: &TextConfig, moe: &crate::model::MoeWeights,
    x: &DeviceBuf, out: &DeviceBuf, s: usize, layer_idx: usize, step_id: u64,
    phase: Phase, profiler: Option<&mut Profiler>,
) -> Result<(), String> {
    let cublas = &st.cublas;
    let sc = &st.scratch;
    let d = tc.hidden_size;
    let e = tc.n_routed_experts;
    let k = tc.num_experts_per_tok;
    let prof_on = profiler.as_ref().map(|p| p.is_enabled()).unwrap_or(false);
    let t0 = if prof_on { Some(std::time::Instant::now()) } else { None };
    let prof3 = s == 1
        && std::env::var("BREADGIN_DECODE_PROFILE").map_or(false, |v| v == "3");
    macro_rules! p3_begin {
        ($name:expr) => {
            if prof3 {
                PROF3.with(|p| p.borrow_mut().begin(st.dev, &st.stream, $name))?;
            }
        };
    }
    macro_rules! p3_end {
        () => {
            if prof3 {
                PROF3.with(|p| p.borrow_mut().end(st.dev, &st.stream))?;
            }
        };
    }

    // Router logits (FP32) + qwen4 softmax-top8-renorm (with expert telemetry).
    p3_begin!("moe_router");
    check(
        unsafe { breadgin_kernels::breadgin_linear_bf16_to_f32_sinv(cublas.raw, x.as_ptr(), moe.router_weight.as_ptr(), sc.router_logits.as_f32_mut_ptr(), s as i32, e as i32, d as i32) },
        "q4_router_logits",
    )?;
    check(
        unsafe {
            breadgin_kernels::breadgin_qwen4_router_topk_hist(
                sc.router_logits.as_f32_ptr(),
                sc.moe_topk_idx.as_i32_mut_ptr(), sc.moe_topk_w.as_f32_mut_ptr(),
                moe.d_expert_hist.as_mut_ptr() as *mut u32,
                s as i32, e as i32, k as i32,
            )
        },
        "q4_router_topk",
    )?;
    p3_end!();

    // Routed experts. Default: the qwen4 GEMV W4A16 path for every decode/
    // verify batch size (S <= 8 = max verify depth K=7 + 1); Marlin stays for
    // prefill (S > 8). BREADGIN_MOE_GEMV=0 opts out (Marlin everywhere).
    // Rationale: the GEMV computes each (token, topk-slot) assignment
    // independently with fixed-order FP32 accumulation, so a row's output is
    // BITWISE independent of S — decode (S=1) and verify (S=K+1) rows agree
    // exactly, which is what keeps spec-decode lossless vs the no-drafter
    // baseline (both sides GEMV; server gate mtp2/k3/k7 byte-identical). It is
    // also faster than Marlin at every S <= 8 on RTX 5090 (moe_routed segment
    // 2.06 -> 1.64 ms at S=1; mtp2 127.6 vs 125.1 tok/s, dflash2 K=7 147.7 vs
    // 143.9 tok/s). Numerics differ from the Marlin mma path (FP32 products vs
    // FP16 mma) -> temp-0 outputs re-baselined (CLI 512-token md5 7c104e94…,
    // deterministic 3x); M4 transformers parity re-validated with GEMV on
    // (max abs 0.0191 @ N=5 / 0.0162 @ N=8 <= 2e-2, argmax 4715 both sides).
    p3_begin!("moe_routed");
    if let (Some(gu_i8), Some(gu_s), Some(dn_i8), Some(dn_s)) = (
        &moe.bf16_gate_up_i8,
        &moe.bf16_gate_up_s,
        &moe.bf16_down_i8,
        &moe.bf16_down_s,
    ) {
        check(
            unsafe {
                breadgin_kernels::breadgin_agnes_moe_i8_gemv(
                    x.as_ptr(),
                    sc.moe_topk_idx.as_i32_ptr(),
                    sc.moe_topk_w.as_f32_ptr(),
                    gu_i8.as_ptr(),
                    gu_s.as_ptr(),
                    dn_i8.as_ptr(),
                    dn_s.as_ptr(),
                    sc.moe_inter_f16.as_mut_ptr(),
                    sc.moe_acc_f32.as_f32_mut_ptr(),
                    s as i32,
                    k as i32,
                    d as i32,
                    tc.moe_intermediate_size as i32,
                )
            },
            "agnes_moe_i8_gemv",
        )?;
    } else if let (Some(bf16_gu), Some(bf16_dn)) = (&moe.bf16_gate_up, &moe.bf16_down) {
        check(
            unsafe {
                breadgin_kernels::breadgin_agnes_moe_bf16_gemv(
                    x.as_ptr(),
                    sc.moe_topk_idx.as_i32_ptr(),
                    sc.moe_topk_w.as_f32_ptr(),
                    bf16_gu.as_ptr(),
                    bf16_dn.as_ptr(),
                    sc.moe_inter_f16.as_mut_ptr(),
                    sc.moe_acc_f32.as_f32_mut_ptr(),
                    s as i32,
                    k as i32,
                    d as i32,
                    tc.moe_intermediate_size as i32,
                )
            },
            "agnes_moe_bf16_gemv",
        )?;
    } else {
    let moe_gemv = s <= 8
        && std::env::var("BREADGIN_MOE_GEMV").map_or(true, |v| v != "0");
    // Lever 1 (decode-perf campaign): persistent fused MoE decode kernel —
    // ONE launch per MoE layer replacing the GEMV path's three. Opt-in via
    // BREADGIN_MOE_PERSIST=1 (default OFF: the GEMV path stays the default and
    // its behavior is untouched). Same scratch contract as the GEMV path
    // plus the persistent counter buffer (zeroed at alloc, self-resetting
    // device-side). Numerics differ from GEMV (folded reduce + same per-row
    // fixed-order discipline, different grouping) -> re-baselined when
    // enabled; determinism contract (bitwise S-invariance, run-to-run) holds.
    // S==1 only by default: at verify batch sizes S=3..4 the GEMV path already
    // fills the GPU and the persist kernel's grid barrier/handout overhead
    // regressed the drafter modes in the earlier in-server sweep (measured
    // 2026-12-13: mtp2 137.7 vs 141.4 banked, dfk3 131.1 vs 141.6 with persist
    // on for all S<=8). Plain decode (S=1) wins: 122.4 vs 118.5 tok/s.
    // BREADGIN_MOE_PERSIST modes: unset/other = OFF (GEMV path); "1" = persist at
    // S==1 only (banked opt-in); "2" = DIAGNOSTIC all-S mode (persist at every
    // S<=8, i.e. verify batches too) — for in-server A/B vs the standalone
    // production-shape bench, which shows persist COLD winning at every S.
    let moe_persist_max_s = match std::env::var("BREADGIN_MOE_PERSIST").as_deref() {
        Ok("1") => 1usize,
        Ok("2") => 8usize,
        _ => 0usize,
    };
    let moe_persist = s <= moe_persist_max_s && moe_gemv;
    if moe_persist {
        check(
            unsafe {
                breadgin_kernels::breadgin_qwen4_moe_gemv_persist(
                    x.as_ptr(),
                    sc.moe_topk_idx.as_i32_ptr(),
                    sc.moe_topk_w.as_f32_ptr(),
                    moe.d_gate_p_ptrs.as_ptr_array(),
                    moe.d_gate_s_ptrs.as_ptr_array(),
                    moe.d_up_p_ptrs.as_ptr_array(),
                    moe.d_up_s_ptrs.as_ptr_array(),
                    moe.d_down_p_ptrs.as_ptr_array(),
                    moe.d_down_s_ptrs.as_ptr_array(),
                    sc.moe_inter_f16.as_mut_ptr(),
                    sc.moe_partials_f32.as_f32_mut_ptr(),
                    sc.moe_acc_f32.as_f32_mut_ptr(),
                    q4.moe_persist_ctr.as_mut_ptr() as *mut u32,
                    s as i32, k as i32, d as i32, tc.moe_intermediate_size as i32,
                    tc.swiglu_limit,
                )
            },
            "q4_moe_persist",
        )?;
    } else if moe_gemv {
        check(
            unsafe {
                breadgin_kernels::breadgin_qwen4_moe_gemv(
                    x.as_ptr(),
                    sc.moe_topk_idx.as_i32_ptr(),
                    sc.moe_topk_w.as_f32_ptr(),
                    moe.d_gate_p_ptrs.as_ptr_array(),
                    moe.d_gate_s_ptrs.as_ptr_array(),
                    moe.d_up_p_ptrs.as_ptr_array(),
                    moe.d_up_s_ptrs.as_ptr_array(),
                    moe.d_down_p_ptrs.as_ptr_array(),
                    moe.d_down_s_ptrs.as_ptr_array(),
                    sc.moe_inter_f16.as_mut_ptr(),
                    sc.moe_partials_f32.as_f32_mut_ptr(),
                    sc.moe_acc_f32.as_f32_mut_ptr(),
                    s as i32, k as i32, d as i32, tc.moe_intermediate_size as i32,
                    tc.swiglu_limit,
                )
            },
            "q4_moe_gemv",
        )?;
    } else {
    check(
        unsafe {
            breadgin_kernels::breadgin_moe_w4a16_marlin_gpu_deterministic(
                x.as_ptr(),
                sc.moe_topk_idx.as_i32_ptr(),
                sc.moe_topk_w.as_f32_ptr(),
                moe.d_gate_p_ptrs.as_ptr_array(),
                moe.d_gate_s_ptrs.as_ptr_array(),
                moe.d_up_p_ptrs.as_ptr_array(),
                moe.d_up_s_ptrs.as_ptr_array(),
                moe.d_down_p_ptrs.as_ptr_array(),
                moe.d_down_s_ptrs.as_ptr_array(),
                sc.moe_x_f16.as_mut_ptr(),
                sc.moe_dedup_i32.as_i32_mut_ptr(),
                sc.moe_dedup_w.as_f32_mut_ptr(),
                sc.moe_inter_f16.as_mut_ptr(),
                sc.moe_partials_f32.as_f32_mut_ptr(),
                sc.moe_acc_f32.as_f32_mut_ptr(),
                s as i32, k as i32, d as i32, tc.moe_intermediate_size as i32,
                tc.swiglu_limit,
            )
        },
        "q4_moe_marlin",
    )?;
    }
    }
    p3_end!();

    // Shared expert (BF16 MLP) + sigmoid gate combine (modeling:735-741).
    p3_begin!("moe_shared");
    lin(cublas, x, &moe.shared.gate_up_proj, &sc.mlp_gate_up, s, 2 * tc.intermediate_size, d, "q4_shared_gu")?;
    check(
        unsafe { breadgin_kernels::breadgin_clamped_swiglu_fused_bf16(sc.mlp_gate_up.as_ptr(), sc.mlp_inter.as_mut_ptr(), s as i32, tc.intermediate_size as i32, tc.swiglu_limit) },
        "q4_shared_swiglu",
    )?;
    lin(cublas, &sc.mlp_inter, &moe.shared.down_proj, &q4.moe_shared, s, d, tc.intermediate_size, "q4_shared_down")?;
    let sg_w = moe.shared_gate.as_ref().ok_or("qwen4: missing shared_expert_gate")?;
    // N=1: shared_expert_gate.weight is [1, hidden]. The moe_sgate buffer is
    // [T, 16] padded capacity; qwen4_shared_gate reads gate[s] linearly, which
    // matches the contiguous [S, 1] GEMM output. (An N=16 call here reads 15
    // rows past the 1-row weight — OOB garbage/NaN in the gate.)
    lin(cublas, x, sg_w, &q4.moe_sgate, s, 1, d, "q4_shared_gate")?;
    check(
        unsafe {
            breadgin_kernels::breadgin_qwen4_shared_gate(
                q4.moe_sgate.as_ptr(), q4.moe_shared.as_ptr(), sc.moe_acc_f32.as_f32_ptr(),
                out.as_mut_ptr(), s as i32, d as i32,
            )
        },
        "q4_shared_gate",
    )?;
    p3_end!();

    if let (Some(prof), Some(start)) = (profiler, t0) {
        if prof.is_enabled() {
            let n_assign = s * k;
            let mut h_idx = vec![0i32; n_assign];
            let h_bytes = unsafe { std::slice::from_raw_parts_mut(h_idx.as_mut_ptr() as *mut u8, n_assign * 4) };
            sc.moe_topk_idx.copy_to_host(h_bytes)?;
            let dur_ns = start.elapsed().as_nanos() as u64;
            let routed: Vec<usize> = h_idx.iter().map(|&v| v as usize).collect();
            prof.record_moe_step(step_id, layer_idx, st.dev as usize, phase, &routed, moe.single_expert_bytes, dur_ns, 0, 0, 0);
        }
    }
    Ok(())
}

/// PLE n-gram inject (layer 1): hash+gather -> key/value/query projections ->
/// per-branch gate -> dilated conv + silu -> add into the hyper stream
/// (modeling:941-989; history/eos semantics in `build_ple_token_staging`).
/// In speculative mode the conv state commit is DEFERRED (per-row hist + roll,
/// mirroring the GDN conv); the HOST mirror is rolled by the caller
/// (step_dflash2_greedy / flush) since it is host state.
fn run_ple_forward(
    st: &StageRunner, q4: &Qwen4Scratch, tc: &TextConfig, ple: &Qwen4PleWeights,
    ple_state: &Qwen4PleState, x: &DeviceBuf, s: usize,
    speculative: bool, d_prev_accept: *const i32,
) -> Result<(), String> {
    let cublas = &st.cublas;
    let d = tc.hidden_size;
    let hcd = tc.hc_mult * d;
    let eps = tc.rms_norm_eps;
    // (ngram_size 3 - 1) * heads_per_ngram 8 = 16 heads of 128 dims —
    // validated by the family adapter (ple_embed_dim / ngram_heads).
    let n_heads = 16usize;
    let hpb = 8usize;
    let rd = 128usize;

    if ple.is_i8 {
        let ws = ple.weight_scale.as_ref().ok_or("agnes: INT8 PLE missing row scales")?;
        check(
            unsafe {
                breadgin_kernels::breadgin_qple_hash_gather_i8(
                    q4.ple_toks.as_i32_ptr(),
                    q4.ple_toks.as_i32_ptr().add(s),
                    q4.ple_toks.as_i32_ptr().add(2 * s),
                    ple.layer_multipliers.as_ptr() as *const u64,
                    ple.ngram_heads_vocab_sizes.as_ptr() as *const u64,
                    ple.ngram_heads_offsets.as_ptr() as *const u64,
                    ple.ngram_table.as_ptr(),
                    ws.as_ptr(),
                    q4.ple_emb.as_mut_ptr(),
                    s as i32,
                    n_heads as i32,
                    hpb as i32,
                    rd as i32,
                )
            },
            "agnes_ple_hash_i8",
        )?;
    } else if ple.is_bf16 {
        check(
            unsafe {
                breadgin_kernels::breadgin_qple_hash_gather_bf16(
                    q4.ple_toks.as_i32_ptr(),
                    q4.ple_toks.as_i32_ptr().add(s),
                    q4.ple_toks.as_i32_ptr().add(2 * s),
                    ple.layer_multipliers.as_ptr() as *const u64,
                    ple.ngram_heads_vocab_sizes.as_ptr() as *const u64,
                    ple.ngram_heads_offsets.as_ptr() as *const u64,
                    ple.ngram_table.as_ptr(),
                    q4.ple_emb.as_mut_ptr(),
                    s as i32,
                    n_heads as i32,
                    hpb as i32,
                    rd as i32,
                )
            },
            "agnes_ple_hash_bf16",
        )?;
    } else {
        let ws = ple.weight_scale.as_ref().ok_or("qwen4: FP8 PLE missing weight_scale")?;
        check(
            unsafe {
                breadgin_kernels::breadgin_qple_hash_gather(
                    q4.ple_toks.as_i32_ptr(),
                    q4.ple_toks.as_i32_ptr().add(s),
                    q4.ple_toks.as_i32_ptr().add(2 * s),
                    ple.layer_multipliers.as_ptr() as *const u64,
                    ple.ngram_heads_vocab_sizes.as_ptr() as *const u64,
                    ple.ngram_heads_offsets.as_ptr() as *const u64,
                    ple.ngram_table.as_ptr(), ws.as_ptr(),
                    q4.ple_emb.as_mut_ptr(), s as i32, n_heads as i32, hpb as i32, rd as i32,
                )
            },
            "q4_ple_hash",
        )?;
    }
    lin(cublas, &q4.ple_emb, &ple.key_proj, &q4.ple_key, s, hcd, d, "q4_ple_key")?;
    check(
        unsafe { breadgin_kernels::breadgin_qhc_norm(q4.ple_key.as_ptr(), ple.norm_key.as_ptr(), q4.hc_normed.as_mut_ptr(), s as i32, hcd as i32, d as i32, eps) },
        "q4_ple_keynorm",
    )?;
    lin(cublas, &q4.ple_emb, &ple.value_proj, &q4.ple_val, s, d, d, "q4_ple_value")?;
    check(
        unsafe { breadgin_kernels::breadgin_qhc_norm(x.as_ptr(), ple.norm_query.as_ptr(), q4.hc_mixw.as_mut_ptr(), s as i32, hcd as i32, d as i32, eps) },
        "q4_ple_querynorm",
    )?;
    check(
        unsafe {
            breadgin_kernels::breadgin_qple_gate_value(
                q4.hc_normed.as_ptr(), q4.hc_mixw.as_ptr(), q4.ple_val.as_ptr(),
                q4.ple_gated.as_mut_ptr(), s as i32, tc.hc_mult as i32, d as i32,
            )
        },
        "q4_ple_gate",
    )?;
    check(
        unsafe { breadgin_kernels::breadgin_qhc_norm(q4.ple_gated.as_ptr(), ple.norm_conv.as_ptr(), q4.hc_normed.as_mut_ptr(), s as i32, hcd as i32, d as i32, eps) },
        "q4_ple_convnorm",
    )?;
    if speculative {
        check(
            unsafe {
                breadgin_kernels::breadgin_qple_conv1d_silu_spec_d(
                    q4.hc_normed.as_ptr(), ple.conv1d.as_ptr(), ple_state.conv.as_mut_ptr(),
                    ple_state.conv_hist.as_mut_ptr(), d_prev_accept,
                    q4.ple_gated.as_ptr(), q4.ple_key.as_mut_ptr(),
                    s as i32, hcd as i32, 4, 3,
                )
            },
            "q4_ple_conv_spec",
        )?;
    } else {
        check(
            unsafe {
                breadgin_kernels::breadgin_qple_conv1d_silu(
                    q4.hc_normed.as_ptr(), ple.conv1d.as_ptr(), ple_state.conv.as_mut_ptr(),
                    q4.ple_gated.as_ptr(), q4.ple_key.as_mut_ptr(),
                    s as i32, hcd as i32, 4, 3,
                )
            },
            "q4_ple_conv",
        )?;
    }
    // hidden_states += ple_out (elementwise, in-place on the hyper stream).
    check(
        unsafe { breadgin_kernels::breadgin_add_bf16(x.as_ptr(), q4.ple_key.as_ptr(), x.as_mut_ptr(), (s * hcd) as i32) },
        "q4_ple_add",
    )?;
    Ok(())
}

/// The qwen4/agnes stage body (supports both 1-GPU DP1 and multi-GPU PP4).
/// `stage_states` holds one Gdn/Qsa state per layer PLUS one trailing `LayerState::Qwen4Ple`.
#[allow(clippy::too_many_arguments)]
pub fn run_qwen4_stage_body_raw(
    st: &StageRunner,
    is_first_stage: bool,
    is_last_stage: bool,
    stage_states: &mut [LayerState],
    tc: &TextConfig,
    s: usize,
    speculative_mode: bool,
    include_head_argmax: Option<usize>,
    step_id: u64,
    phase: Phase,
    tap_layers_0based: Option<&[usize]>,
    capture_aux: bool,
    mut profiler: Option<&mut Profiler>,
) -> Result<(), String> {
    let sc = &st.scratch;
    let q4 = sc.qwen4.as_ref().ok_or("qwen4: scratch not allocated")?;
    let s_i = s as i32;
    let d = tc.hidden_size;
    let d_i = d as i32;
    let hc_i = tc.hc_mult as i32;
    let n_layers = st.layers.len();
    let d_prev_accept = unsafe { sc.d_step_params.as_i32_ptr().add(1) };
    let mut local_tap_slot = 0usize;
    // BREADGIN_DECODE_PROFILE=2: per-phase GPU-time decomposition (attention vs
    // MoE vs other) via CUDA event pairs at phase boundaries. Eager mode only
    // (forward_chunk_pipeline disables graph capture at level 2 — event record
    // nodes must NOT be captured into the replayed graph); env-gated, no
    // behavior change. Events are read after a final sync at the end of the body.
    let prof2 = s == 1
        && !speculative_mode
        && std::env::var("BREADGIN_DECODE_PROFILE").map_or(false, |v| v == "2");
    let mut prof_evs: Vec<breadgin_kernels::CudaEvent> = Vec::new();
    let prof3 = s == 1
        && !speculative_mode
        && std::env::var("BREADGIN_DECODE_PROFILE").map_or(false, |v| v == "3");
    macro_rules! p3_begin {
        ($name:expr) => {
            if prof3 {
                PROF3.with(|p| p.borrow_mut().begin(st.dev, &st.stream, $name))?;
            }
        };
    }
    macro_rules! p3_end {
        () => {
            if prof3 {
                PROF3.with(|p| p.borrow_mut().end(st.dev, &st.stream))?;
            }
        };
    }
    macro_rules! prof_mark {
        () => {
            if prof2 {
                let ev = breadgin_kernels::CudaEvent::new_timing(st.dev)?;
                ev.record(&st.stream)?;
                prof_evs.push(ev);
            }
        };
    }
    // Intra-layer raw bisect taps (qwen4-only tooling): BREADGIN_Q4_TRACE_INTRA
    // swaps each tapped layer's single post-layer tap for 7 raw d2d copies
    // (post-PLE, post-attn-HC, post-attn, post-attn-inject, post-ffn-HC,
    // post-ffn-inject) so a chain-vs-block divergence can be localized to
    // ONE sub-step. Requires aux_slots sized 7/layer (model.rs).
    let intra_trace = capture_aux && std::env::var("BREADGIN_Q4_TRACE_INTRA").is_ok();
    let tap_raw = |slot_idx: usize, buf: &DeviceBuf, bytes: usize| -> Result<(), String> {
        check(unsafe { breadgin_kernels::breadgin_memcpy_d2d_async(st.scratch.aux_slots[slot_idx].as_mut_ptr(), buf.as_ptr(), bytes) }, "q4_intra_tap")
    };

    // Embedding + branch-major expansion (hidden.repeat(1,1,hc_count),
    // modeling:1662) into the hyper stream (stage 0 only; downstream PP stages
    // receive `sc.streams_a` directly from the previous stage).
    if is_first_stage {
        p3_begin!("embed");
        let d_toks = st.d_tokens.as_ref().unwrap();
        check(
            unsafe { breadgin_kernels::breadgin_embedding_bf16(st.embed_tokens.as_ref().unwrap().as_ptr(), d_toks.as_i32_ptr(), sc.collapsed.as_mut_ptr(), s_i, d_i) },
            "q4_embed",
        )?;
        check(
            unsafe { breadgin_kernels::breadgin_mhc_expand_bf16(sc.collapsed.as_ptr(), sc.streams_a.as_mut_ptr(), s_i, hc_i, d_i) },
            "q4_expand",
        )?;
        p3_end!();
    }

    for (li, lw) in st.layers.iter().enumerate() {
        prof_mark!();
        // PLE n-gram inject (layer index 1 only) into the hyper stream.
        let is_tapped = capture_aux && tap_layers_0based.map_or(false, |t| t.contains(&lw.layer_idx));
        if lw.qwen4_ple.is_some() {
            p3_begin!("ple");
            let ple_state = match &stage_states[n_layers] {
                LayerState::Qwen4Ple(p) => p,
                _ => return Err("qwen4: PLE state missing".to_string()),
            };
            run_ple_forward(st, q4, tc, lw.qwen4_ple.as_ref().unwrap(), ple_state, &sc.streams_a, s, speculative_mode, d_prev_accept)?;
            p3_end!();
        }
        if intra_trace && is_tapped {
            tap_raw(local_tap_slot, &sc.streams_a, s * tc.hc_mult * d * 2)?;
            local_tap_slot += 1;
        }

        // ---- attn hyper-connection: mix chain + block inject ----
        let hc_a = lw.qwen4_hc_attn.as_ref().ok_or("qwen4: missing attn HC")?;
        p3_begin!("hc_attn");
        hc_mix_chain(st, tc, &HcW::from(hc_a), &sc.streams_a, &q4.hc_normed, &q4.hc_low, &q4.hc_mixw, &q4.hc_mixed, Some(&q4.hc_inj), &q4.hc_inv_rms, &q4.hc_part, s)?;
        p3_end!();
        if intra_trace && is_tapped {
            tap_raw(local_tap_slot, &q4.hc_mixed, s * d * 2)?;
            local_tap_slot += 1;
        }

        // ---- attention ----
        prof_mark!();
        let attn_name: &'static str = if matches!(lw.attn, AttnWeights::Gdn(_)) { "attn_gdn" } else { "attn_qsa" };
        p3_begin!(attn_name);
        match (&lw.attn, &stage_states[li]) {
            (AttnWeights::Gdn(g), LayerState::Gdn(gst)) => {
                run_gdn_forward(st, q4, tc, g, gst, &q4.hc_mixed, &sc.sublayer_out, s, speculative_mode, d_prev_accept)?;
            }
        (AttnWeights::Qsa(q), LayerState::Qsa(qst)) => {
                run_qsa_forward(st, q4, tc, q, qst, &q4.hc_mixed, &sc.sublayer_out, s, speculative_mode, d_prev_accept)?;
            }
            _ => return Err(format!("qwen4: layer {} state mismatch", lw.layer_idx)),
        }
        p3_end!();
        prof_mark!();

        // ---- residual inject: hyper + attn_out * inj_w (branch-wise) ----
        p3_begin!("inj_attn");
        if intra_trace && is_tapped {
            tap_raw(local_tap_slot, &sc.sublayer_out, s * d * 2)?;
            local_tap_slot += 1;
        }
        check(
            unsafe {
                breadgin_kernels::breadgin_qhc_inject_apply(
                    sc.streams_a.as_ptr(), sc.sublayer_out.as_ptr(), q4.hc_inj.as_ptr(),
                    sc.streams_a.as_mut_ptr(), s_i, hc_i, d_i, 16,
                )
            },
            "q4_inject_attn",
        )?;
        p3_end!();
        if intra_trace && is_tapped {
            tap_raw(local_tap_slot, &sc.streams_a, s * tc.hc_mult * d * 2)?;
            local_tap_slot += 1;
        }

        // ---- ffn hyper-connection ----
        let hc_f = lw.qwen4_hc_ffn.as_ref().ok_or("qwen4: missing ffn HC")?;
        p3_begin!("hc_ffn");
        hc_mix_chain(st, tc, &HcW::from(hc_f), &sc.streams_a, &q4.hc_normed, &q4.hc_low, &q4.hc_mixw, &q4.hc_mixed, Some(&q4.hc_inj), &q4.hc_inv_rms, &q4.hc_part, s)?;
        p3_end!();
        if intra_trace && is_tapped {
            tap_raw(local_tap_slot, &q4.hc_mixed, s * d * 2)?;
            local_tap_slot += 1;
        }

        // ---- MoE ----
        prof_mark!();
        p3_begin!("moe");
        match &lw.mlp {
            MlpWeights::Moe(moe) => {
                run_qwen4_moe_forward(st, q4, tc, moe, &q4.hc_mixed, &sc.sublayer_out, s, lw.layer_idx, step_id, phase, profiler.as_deref_mut())?;
            }
            _ => return Err(format!("qwen4: layer {} expected MoE", lw.layer_idx)),
        }
        p3_end!();
        prof_mark!();

        p3_begin!("inj_ffn");
        if intra_trace && is_tapped {
            tap_raw(local_tap_slot, &sc.sublayer_out, s * d * 2)?;
            local_tap_slot += 1;
        }
        check(
            unsafe {
                breadgin_kernels::breadgin_qhc_inject_apply(
                    sc.streams_a.as_ptr(), sc.sublayer_out.as_ptr(), q4.hc_inj.as_ptr(),
                    sc.streams_a.as_mut_ptr(), s_i, hc_i, d_i, 16,
                )
            },
            "q4_inject_ffn",
        )?;
        p3_end!();

        // DFlash2 aux tap: post-layer HC-head mean into the shared aux slot
        // (same semantics as the GLM body; transfer_stage_aux_taps reads it).
        // With BREADGIN_Q4_TRACE_INTRA the final tap is the RAW post-layer stream
        // (slot 7 of this layer's intra taps).
        if capture_aux {
            if let Some(taps) = tap_layers_0based {
                if taps.contains(&lw.layer_idx) {
                    if intra_trace {
                        tap_raw(local_tap_slot, &sc.streams_a, s * tc.hc_mult * d * 2)?;
                        local_tap_slot += 1;
                    } else {
                        check(
                            unsafe {
                                breadgin_kernels::breadgin_mhc_head_mean_bf16(
                                    sc.streams_a.as_ptr(),
                                    st.scratch.aux_slots[local_tap_slot].as_mut_ptr(),
                                    s_i, hc_i, d_i,
                                )
                            },
                            "q4_aux_mean",
                        )?;
                        local_tap_slot += 1;
                    }
                }
            }
        }
    }

    // ---- head: hyper_connection_mixer (use_combine=false) -> lm_head (last stage only) ----
    if is_last_stage {
    let mixer = qwen4_mixer_weights(st)?;
    p3_begin!("head_mixer");
    hc_mix_chain(st, tc, &mixer, &sc.streams_a, &q4.hc_normed, &q4.hc_low, &q4.hc_mixw, &sc.normed, None, &q4.hc_inv_rms, &q4.hc_part, s)?;
    p3_end!();

    if let Some(n_logits) = include_head_argmax {
        p3_begin!("head_lmhead");
        let n = n_logits.min(s).max(1);
        let src = if n == 1 {
            unsafe { (sc.normed.as_ptr() as *const u8).add((s - 1) * d * 2) as *const c_void }
        } else {
            sc.normed.as_ptr()
        };
        let d_logits = st.d_logits.as_ref().ok_or("qwen4: d_logits missing")?;
        let d_argmax = st.d_argmax_ids.as_ref().ok_or("qwen4: d_argmax_ids missing")?;
        // BREADGIN_HEAD_FAST=1 (decode-perf DP2c, OPT-IN — perf gate FAILED: no
        // win vs the sinv mma dispatch, 0.905 -> 0.911 ms/step): warp-per-row
        // GEMV for the large lm_head. Row-invariant in M; accumulation order
        // differs -> logits re-baselined by design. Default OFF.
        let head_fast = n <= 8
            && d_i % 8 == 0
            && std::env::var("BREADGIN_HEAD_FAST").map_or(false, |v| v == "1");
        if head_fast {
            check(
                unsafe {
                    breadgin_kernels::breadgin_lm_head_fast(
                        src, st.lm_head.as_ref().unwrap().as_ptr(),
                        d_logits.as_f32_mut_ptr(), n as i32, tc.vocab_size as i32, d_i as i32,
                    )
                },
                "q4_lm_head_fast",
            )?;
        } else {
            check(
                unsafe {
                    breadgin_kernels::breadgin_linear_bf16_to_f32_sinv(
                        st.cublas.raw, src, st.lm_head.as_ref().unwrap().as_ptr(),
                        d_logits.as_f32_mut_ptr(), n as i32, tc.vocab_size as i32, d_i,
                    )
                },
                "q4_lm_head",
            )?;
        }
        check(
            unsafe {
                breadgin_kernels::breadgin_argmax_batch_f32_dev(
                    d_logits.as_f32_ptr(), n as i32, tc.vocab_size as i32,
                    d_argmax.as_i32_mut_ptr(),
                )
            },
            "q4_argmax",
        )?;
        p3_end!();
    }
    }
    if prof3 {
        st.stream.sync()?;
        PROF3.with(|p| p.borrow_mut().flush(step_id));
    }
    if prof2 {
        prof_mark!();
        st.stream.sync()?;
        // Segment classification: marks are [t0, (a0,a1,m0,m1) x n_layers, t_end].
        // Pair 0 = pre-attn (PLE+HC), pairs (1+4l,2+4l)=attn, (2+4l,3+4l)=mid
        // (attn inject + ffn HC), (3+4l,4+4l)=moe, (4+4l,5+4l)=post (ffn
        // inject + aux tap); final pair = head (mixer + lm_head + argmax).
        let n = prof_evs.len();
        let mut attn = 0.0f32;
        let mut moe = 0.0f32;
        let mut other = 0.0f32;
        // Marks: [t0, (a0,a1,m0,m1) x n_layers, t_end]. Pair i (0-based):
        // i=0 -> pre-attn other; per layer l: (1+4l)=attn, (2+4l)=mid other,
        // (3+4l)=moe, (4+4l)=post other; final pair = head.
        let npairs = n - 1;
        for i in 0..npairs {
            let ms = prof_evs[i].elapsed_ms(&prof_evs[i + 1]).unwrap_or(0.0);
            if i >= 1 && (i - 1) % 4 == 1 {
                attn += ms;
            } else if i >= 1 && (i - 1) % 4 == 3 {
                moe += ms;
            } else {
                other += ms;
            }
        }
        eprintln!(
            "[decodeprof2] step={} attn_ms={:.3} moe_ms={:.3} other_ms={:.3} total_ms={:.3}",
            step_id, attn, moe, other, attn + moe + other
        );
    }
    Ok(())
}

/// Borrow the top-level hyper_connection_mixer weights (use_combine=false —
/// no block_inject) from the stage's family-specific extras.
fn qwen4_mixer_weights(st: &StageRunner) -> Result<HcW<'_>, String> {
    let mut norm: Option<&DeviceBuf> = None;
    let mut down: Option<&DeviceBuf> = None;
    let mut up: Option<&DeviceBuf> = None;
    for (name, buf) in &st.top_level_extras {
        if name.ends_with("hyper_connection_mixer.hc_norm.weight") {
            norm = Some(buf);
        } else if name.ends_with("hyper_connection_mixer.input_mix_weight_down.weight") {
            down = Some(buf);
        } else if name.ends_with("hyper_connection_mixer.input_mix_weight_up.weight") {
            up = Some(buf);
        }
    }
    Ok(HcW {
        block_inject: None,
        hc_norm: norm.ok_or("qwen4: mixer hc_norm missing")?,
        mix_down: down.ok_or("qwen4: mixer mix_down missing")?,
        mix_up: up.ok_or("qwen4: mixer mix_up missing")?,
        int8: None,
    })
}

// ---- Speculative-decode state snapshots (DFlash2 verify/repair) ----
// Captures the SEQUENTIAL state a verify block advances: GDN conv+recurrent,
// QSA pool tails (tail_k/tail_cs), and the PLE conv + host mirror. KV/pool
// appends are position-indexed and idempotently overwritten by the repair
// re-run, and QSA's d_past is the shared host-managed scratch param
// (d_step_params[0]), so neither needs saving.

pub enum Qwen4LayerSnap {
    Gdn { conv: DeviceBuf, recurrent: DeviceBuf },
    Qsa { tail_k: DeviceBuf, tail_cs: DeviceBuf },
}

pub struct Qwen4PleSnap {
    pub conv: DeviceBuf,
    pub prev_host: [i32; 2],
    pub toks_since_eos: usize,
}

pub struct Qwen4SpecSnap {
    pub layers: Vec<Qwen4LayerSnap>,
    pub ple: Option<Qwen4PleSnap>,
}

fn snap_d2d(dst: &DeviceBuf, src: &DeviceBuf) -> Result<(), String> {
    breadgin_kernels::copy_between_devices(dst, src, src.bytes)
}

/// Allocate a snapshot template sized from the config + stage layer plan.
pub fn qwen4_build_spec_snap(st: &StageRunner, tc: &TextConfig) -> Result<Qwen4SpecSnap, String> {
    let qkv = tc.linear_num_heads * tc.linear_head_dim;
    let ksz = tc.linear_conv_kernel_dim;
    let v_heads = tc.gdn_value_heads;
    let hd = tc.linear_head_dim;
    let id = tc.index_head_dim;
    let rot = QSA_ROTARY_DIM;
    let mut layers = Vec::with_capacity(st.layers.len());
    for lw in &st.layers {
        match &lw.attn {
            AttnWeights::Gdn(_) => layers.push(Qwen4LayerSnap::Gdn {
                conv: DeviceBuf::alloc(st.dev, qkv * (ksz - 1) * 2)?,
                recurrent: DeviceBuf::alloc(st.dev, v_heads * hd * hd * 4)?,
            }),
            AttnWeights::Qsa(_) => layers.push(Qwen4LayerSnap::Qsa {
                tail_k: DeviceBuf::alloc(st.dev, 3 * id * 2)?,
                tail_cs: DeviceBuf::alloc(st.dev, 3 * 2 * rot * 4)?,
            }),
            _ => return Err("qwen4: unexpected attn kind in spec snap".to_string()),
        }
    }
    // Qwen4 stages always carry the trailing per-slot PLE state (index
    // st.layers.len()); allocate its snapshot unconditionally.
    let ple = Some(Qwen4PleSnap {
        conv: DeviceBuf::alloc(st.dev, tc.hc_mult * tc.hidden_size * 9 * 2)?,
        prev_host: [0; 2],
        toks_since_eos: 0,
    });
    Ok(Qwen4SpecSnap { layers, ple })
}

/// Canonical mid-depth JEPA tap layer for Qwen4-35B-A3B (center of proven Blocks 4–6 reasoning peak).
pub const QWEN4_JEPA_MID_LAYER: usize = 23;

/// Extract exact FP32 mean-pooled `(z_mid[D], z_fin[D])` residual vectors across arbitrary token
/// spans `(lo, hi)` directly on a single Qwen4 `StageRunner` (skipping `lm_head` for max throughput!).
///
/// - `z_mid`: Layer 23 post-layer `hc_count=4` collapsed mean (`st.scratch.aux_slots[0]`)
/// - `z_fin`: Layer 39 post-`hyper_connection_mixer` collapsed hidden (`st.scratch.normed`)
///
/// Returns `(z_mid_spans, z_fin_spans, counts)` matching NemoChonk's `/v1/jepa/extract` contract 1:1.
pub fn extract_qwen4_jepa_spans_on_stage(
    st: &StageRunner,
    tc: &TextConfig,
    max_chunk_tokens: usize,
    tokens: &[i32],
    spans: &[(usize, usize)],
) -> Result<(Vec<Vec<f32>>, Vec<Vec<f32>>, Vec<usize>), String> {
    if st.family_id != "qwen4" {
        return Err("extract_qwen4_jepa_spans_on_stage requires a Qwen4 StageRunner".into());
    }
    if tokens.is_empty() {
        return Err("extract_qwen4_jepa_spans: empty token sequence".into());
    }
    let d = tc.hidden_size;
    let n_tok = tokens.len();
    let max_seq = n_tok.next_multiple_of(64).max(256);

    breadgin_kernels::set_device(st.dev)?;
    breadgin_kernels::set_stream(st.stream.raw)?;

    let mut stage_states: Vec<LayerState> = Vec::with_capacity(st.layers.len() + 1);
    for lw in &st.layers {
        match lw.attn {
            AttnWeights::Gdn(_) => stage_states.push(LayerState::Gdn(GdnLayerState::new(st.dev, tc)?)),
            AttnWeights::Qsa(_) => stage_states.push(LayerState::Qsa(QsaLayerState::new(st.dev, max_seq, tc)?)),
            _ => return Err("q4_jepa: unexpected non-Qwen4 attention kind".into()),
        }
    }
    stage_states.push(LayerState::Qwen4Ple(Qwen4PleState::new(st.dev, tc)?));

    let eos = tc.eos_token_id.first().copied().unwrap_or(0);
    let max_chunk = max_chunk_tokens.min(n_tok).max(1);
    let tap_layers = [QWEN4_JEPA_MID_LAYER];

    let mut sums_mid: Vec<Vec<f64>> = vec![vec![0.0f64; d]; spans.len()];
    let mut sums_fin: Vec<Vec<f64>> = vec![vec![0.0f64; d]; spans.len()];
    let mut counts: Vec<usize> = vec![0usize; spans.len()];

    let mut raw_mid = vec![0u8; max_chunk * d * 2];
    let mut raw_fin = vec![0u8; max_chunk * d * 2];

    let mut pos = 0usize;
    let mut step_id = 0u64;
    while pos < n_tok {
        let s = (n_tok - pos).min(max_chunk);
        let chunk = &tokens[pos..pos + s];

        // Upload chunk tokens & stage PLE n-gram history + step_params `[past, 0]`
        let d_toks = st.d_tokens.as_ref().ok_or("q4_jepa: d_tokens missing")?;
        let tok_bytes = unsafe { std::slice::from_raw_parts(chunk.as_ptr() as *const u8, s * 4) };
        d_toks.copy_from_host_at(0, tok_bytes)?;
        let step_params = [pos as i32, 0i32];
        let sp_bytes = unsafe { std::slice::from_raw_parts(step_params.as_ptr() as *const u8, 8) };
        st.scratch.d_step_params.copy_from_host_at(0, sp_bytes)?;

        if let Some(LayerState::Qwen4Ple(ple_st)) = stage_states.last_mut() {
            let (planar, _) = build_ple_token_staging(chunk, pos, &ple_st.prev_host, ple_st.toks_since_eos, eos);
            let q4 = st.scratch.qwen4.as_ref().ok_or("q4_jepa: scratch missing")?;
            let p_bytes = unsafe { std::slice::from_raw_parts(planar.as_ptr() as *const u8, planar.len() * 4) };
            q4.ple_toks.copy_from_host_at(0, p_bytes)?;
            update_ple_host(ple_st, chunk, eos);
        }

        // Stage exact QSA RoPE cos/sin tables for [pos .. pos + s)
        {
            let q4 = st.scratch.qwen4.as_ref().ok_or("q4_jepa: scratch missing")?;
            let (cos, sin) = qsa_rope_tables(s, pos, st.qwen4_rope_theta);
            let cb = unsafe { std::slice::from_raw_parts(cos.as_ptr() as *const u8, cos.len() * 4) };
            let sb = unsafe { std::slice::from_raw_parts(sin.as_ptr() as *const u8, sin.len() * 4) };
            q4.qsa_cos.copy_from_host_at(0, cb)?;
            q4.qsa_sin.copy_from_host_at(0, sb)?;
        }

        breadgin_kernels::set_stream(st.stream.raw)?;
        run_qwen4_stage_body_raw(
            st,
            true,
            true,
            &mut stage_states,
            tc,
            s,
            false,
            None, // skip lm_head!
            step_id,
            Phase::Prefill,
            Some(&tap_layers),
            true,
            None,
        )?;
        st.stream.sync()?;

        let chunk_bytes = s * d * 2;
        check(
            unsafe {
                breadgin_kernels::breadgin_memcpy_d2h(
                    raw_mid.as_mut_ptr() as *mut c_void,
                    st.scratch.aux_slots[0].as_ptr(),
                    chunk_bytes,
                )
            },
            "q4_jepa_mid_d2h",
        )?;
        check(
            unsafe {
                breadgin_kernels::breadgin_memcpy_d2h(
                    raw_fin.as_mut_ptr() as *mut c_void,
                    st.scratch.normed.as_ptr(),
                    chunk_bytes,
                )
            },
            "q4_jepa_fin_d2h",
        )?;

        let c_lo = pos;
        let c_hi = pos + s;
        for (si, &(slo, shi)) in spans.iter().enumerate() {
            let ov_lo = slo.max(c_lo);
            let ov_hi = shi.min(c_hi);
            if ov_lo >= ov_hi {
                continue;
            }
            for t in ov_lo..ov_hi {
                let rel = t - c_lo;
                let base = rel * d * 2;
                let sm = &mut sums_mid[si];
                let sf = &mut sums_fin[si];
                for j in 0..d {
                    let bm = u16::from_le_bytes([raw_mid[base + 2 * j], raw_mid[base + 2 * j + 1]]);
                    let bf = u16::from_le_bytes([raw_fin[base + 2 * j], raw_fin[base + 2 * j + 1]]);
                    sm[j] += crate::safetensors::bf16_u16_to_f32(bm) as f64;
                    sf[j] += crate::safetensors::bf16_u16_to_f32(bf) as f64;
                }
                counts[si] += 1;
            }
        }

        pos = c_hi;
        step_id += 1;
    }

    let mut out_mid = Vec::with_capacity(spans.len());
    let mut out_fin = Vec::with_capacity(spans.len());
    for si in 0..spans.len() {
        let denom = counts[si].max(1) as f64;
        out_mid.push(sums_mid[si].iter().map(|&v| (v / denom) as f32).collect());
        out_fin.push(sums_fin[si].iter().map(|&v| (v / denom) as f32).collect());
    }
    Ok((out_mid, out_fin, counts))
}

/// Result of running one pipeline stage in multi-stage PP4 `/v1/jepa/extract`.
pub struct Qwen4JepaStageOut {
    pub out_streams: Vec<Vec<u8>>,
    pub mid_sums: Option<(Vec<Vec<f64>>, Vec<usize>)>,
    pub fin_sums: Option<(Vec<Vec<f64>>, Vec<usize>)>,
}

/// Run one stage (`is_first` / `is_last`) of multi-stage PP4 JEPA extraction over all chunks of `tokens`.
#[allow(clippy::too_many_arguments)]
pub fn run_qwen4_jepa_stage(
    st: &StageRunner,
    is_first: bool,
    is_last: bool,
    tc: &TextConfig,
    max_chunk_tokens: usize,
    tokens: &[i32],
    in_streams: Option<&[Vec<u8>]>,
    spans: &[(usize, usize)],
    tap_layer: usize,
) -> Result<Qwen4JepaStageOut, String> {
    if st.family_id != "qwen4" {
        return Err("run_qwen4_jepa_stage requires a Qwen4/Agnes StageRunner".into());
    }
    if tokens.is_empty() {
        return Err("run_qwen4_jepa_stage: empty token sequence".into());
    }
    let d = tc.hidden_size;
    let hcd = tc.hc_mult * d;
    let n_tok = tokens.len();
    let max_seq = n_tok.next_multiple_of(64).max(256);

    breadgin_kernels::set_device(st.dev)?;
    breadgin_kernels::set_stream(st.stream.raw)?;

    let mut stage_states: Vec<LayerState> = Vec::with_capacity(st.layers.len() + 1);
    for lw in &st.layers {
        match lw.attn {
            AttnWeights::Gdn(_) => stage_states.push(LayerState::Gdn(GdnLayerState::new(st.dev, tc)?)),
            AttnWeights::Qsa(_) => stage_states.push(LayerState::Qsa(QsaLayerState::new(st.dev, max_seq, tc)?)),
            _ => return Err("q4_jepa_pp: unexpected non-Qwen4 attention kind".into()),
        }
    }
    stage_states.push(LayerState::Qwen4Ple(Qwen4PleState::new(st.dev, tc)?));

    let has_ple = st.layers.iter().any(|l| l.qwen4_ple.is_some());
    let has_tap = st.layers.iter().any(|l| l.layer_idx == tap_layer);
    let eos = tc.eos_token_id.first().copied().unwrap_or(0);
    let max_chunk = max_chunk_tokens.min(n_tok).max(1);
    let tap_layers = [tap_layer];

    let mut sums_mid: Vec<Vec<f64>> = if has_tap { vec![vec![0.0f64; d]; spans.len()] } else { Vec::new() };
    let mut cnt_mid: Vec<usize> = if has_tap { vec![0usize; spans.len()] } else { Vec::new() };
    let mut sums_fin: Vec<Vec<f64>> = if is_last { vec![vec![0.0f64; d]; spans.len()] } else { Vec::new() };
    let mut cnt_fin: Vec<usize> = if is_last { vec![0usize; spans.len()] } else { Vec::new() };

    let mut raw_mid = if has_tap { vec![0u8; max_chunk * d * 2] } else { Vec::new() };
    let mut raw_fin = if is_last { vec![0u8; max_chunk * d * 2] } else { Vec::new() };
    let mut out_streams: Vec<Vec<u8>> = Vec::new();

    let mut pos = 0usize;
    let mut chunk_idx = 0usize;
    let mut step_id = 0u64;
    while pos < n_tok {
        let s = (n_tok - pos).min(max_chunk);
        let chunk = &tokens[pos..pos + s];

        if is_first {
            let d_toks = st.d_tokens.as_ref().ok_or("q4_jepa_pp: d_tokens missing")?;
            let tok_bytes = unsafe { std::slice::from_raw_parts(chunk.as_ptr() as *const u8, s * 4) };
            d_toks.copy_from_host_at(0, tok_bytes)?;
        } else {
            let buf = in_streams
                .and_then(|v| v.get(chunk_idx))
                .ok_or("q4_jepa_pp: missing incoming stream chunk")?;
            st.scratch.streams_a.copy_from_host_at(0, buf)?;
        }

        let step_params = [pos as i32, 0i32];
        let sp_bytes = unsafe { std::slice::from_raw_parts(step_params.as_ptr() as *const u8, 8) };
        st.scratch.d_step_params.copy_from_host_at(0, sp_bytes)?;

        if has_ple {
            if let Some(LayerState::Qwen4Ple(ple_st)) = stage_states.last_mut() {
                let (planar, _) = build_ple_token_staging(chunk, pos, &ple_st.prev_host, ple_st.toks_since_eos, eos);
                let q4 = st.scratch.qwen4.as_ref().ok_or("q4_jepa_pp: scratch missing")?;
                let p_bytes = unsafe { std::slice::from_raw_parts(planar.as_ptr() as *const u8, planar.len() * 4) };
                q4.ple_toks.copy_from_host_at(0, p_bytes)?;
                update_ple_host(ple_st, chunk, eos);
            }
        }

        {
            let q4 = st.scratch.qwen4.as_ref().ok_or("q4_jepa_pp: scratch missing")?;
            let (cos, sin) = qsa_rope_tables(s, pos, st.qwen4_rope_theta);
            let cb = unsafe { std::slice::from_raw_parts(cos.as_ptr() as *const u8, cos.len() * 4) };
            let sb = unsafe { std::slice::from_raw_parts(sin.as_ptr() as *const u8, sin.len() * 4) };
            q4.qsa_cos.copy_from_host_at(0, cb)?;
            q4.qsa_sin.copy_from_host_at(0, sb)?;
        }

        breadgin_kernels::set_stream(st.stream.raw)?;
        run_qwen4_stage_body_raw(
            st,
            is_first,
            is_last,
            &mut stage_states,
            tc,
            s,
            false,
            None,
            step_id,
            Phase::Prefill,
            if has_tap { Some(&tap_layers) } else { None },
            has_tap,
            None,
        )?;
        st.stream.sync()?;

        if !is_last {
            let mut sbuf = vec![0u8; s * hcd * 2];
            check(
                unsafe {
                    breadgin_kernels::breadgin_memcpy_d2h(
                        sbuf.as_mut_ptr() as *mut c_void,
                        st.scratch.streams_a.as_ptr(),
                        sbuf.len(),
                    )
                },
                "q4_jepa_pp_streams_d2h",
            )?;
            out_streams.push(sbuf);
        }

        let c_lo = pos;
        let c_hi = pos + s;
        let chunk_bytes = s * d * 2;
        if has_tap {
            check(
                unsafe {
                    breadgin_kernels::breadgin_memcpy_d2h(
                        raw_mid.as_mut_ptr() as *mut c_void,
                        st.scratch.aux_slots[0].as_ptr(),
                        chunk_bytes,
                    )
                },
                "q4_jepa_pp_mid_d2h",
            )?;
            for (si, &(slo, shi)) in spans.iter().enumerate() {
                let ov_lo = slo.max(c_lo);
                let ov_hi = shi.min(c_hi);
                if ov_lo >= ov_hi { continue; }
                for t in ov_lo..ov_hi {
                    let base = (t - c_lo) * d * 2;
                    let sm = &mut sums_mid[si];
                    for j in 0..d {
                        let bm = u16::from_le_bytes([raw_mid[base + 2 * j], raw_mid[base + 2 * j + 1]]);
                        sm[j] += crate::safetensors::bf16_u16_to_f32(bm) as f64;
                    }
                    cnt_mid[si] += 1;
                }
            }
        }
        if is_last {
            check(
                unsafe {
                    breadgin_kernels::breadgin_memcpy_d2h(
                        raw_fin.as_mut_ptr() as *mut c_void,
                        st.scratch.normed.as_ptr(),
                        chunk_bytes,
                    )
                },
                "q4_jepa_pp_fin_d2h",
            )?;
            for (si, &(slo, shi)) in spans.iter().enumerate() {
                let ov_lo = slo.max(c_lo);
                let ov_hi = shi.min(c_hi);
                if ov_lo >= ov_hi { continue; }
                for t in ov_lo..ov_hi {
                    let base = (t - c_lo) * d * 2;
                    let sf = &mut sums_fin[si];
                    for j in 0..d {
                        let bf = u16::from_le_bytes([raw_fin[base + 2 * j], raw_fin[base + 2 * j + 1]]);
                        sf[j] += crate::safetensors::bf16_u16_to_f32(bf) as f64;
                    }
                    cnt_fin[si] += 1;
                }
            }
        }

        pos = c_hi;
        chunk_idx += 1;
        step_id += 1;
    }

    Ok(Qwen4JepaStageOut {
        out_streams,
        mid_sums: if has_tap { Some((sums_mid, cnt_mid)) } else { None },
        fin_sums: if is_last { Some((sums_fin, cnt_fin)) } else { None },
    })
}

/// Convenience wrapper over `extract_qwen4_jepa_spans_on_stage` for direct `BreadginEngine` callers.
pub fn extract_qwen4_jepa_spans(
    engine: &crate::model::BreadginEngine,
    tokens: &[i32],
    spans: &[(usize, usize)],
) -> Result<(Vec<Vec<f32>>, Vec<Vec<f32>>, Vec<usize>), String> {
    if engine.family.id() != "qwen4" || engine.stages.len() != 1 {
        return Err("extract_qwen4_jepa_spans requires a single-stage Qwen4 BreadginEngine".into());
    }
    extract_qwen4_jepa_spans_on_stage(
        &engine.stages[0],
        &engine.config.text_config,
        engine.max_chunk_tokens,
        tokens,
        spans,
    )
}

/// Copy the current sequential state (device + PLE host mirror) into `snap`.
pub fn qwen4_capture_spec_snap(
    _st: &StageRunner,
    stage_states: &mut [LayerState],
    snap: &mut Qwen4SpecSnap,
) -> Result<(), String> {
    let n_layers = snap.layers.len();
    for (li, ls) in snap.layers.iter_mut().enumerate() {
        match (ls, &stage_states[li]) {
            (Qwen4LayerSnap::Gdn { conv, recurrent }, LayerState::Gdn(g)) => {
                snap_d2d(conv, &g.conv)?;
                snap_d2d(recurrent, &g.recurrent)?;
            }
            (Qwen4LayerSnap::Qsa { tail_k, tail_cs }, LayerState::Qsa(q)) => {
                snap_d2d(tail_k, &q.tail_k)?;
                snap_d2d(tail_cs, &q.tail_cs)?;
            }
            _ => return Err(format!("qwen4: snap layer {} state mismatch", li)),
        }
    }
    if let (Some(ps), Some(LayerState::Qwen4Ple(p))) =
        (snap.ple.as_mut(), stage_states.get_mut(n_layers))
    {
        snap_d2d(&ps.conv, &p.conv)?;
        ps.prev_host = p.prev_host;
        ps.toks_since_eos = p.toks_since_eos;
    }
    Ok(())
}

/// Restore the sequential state (device + PLE host mirror) from `snap`.
pub fn qwen4_restore_spec_snap(
    _st: &StageRunner,
    stage_states: &mut [LayerState],
    snap: &Qwen4SpecSnap,
) -> Result<(), String> {
    let n_layers = snap.layers.len();
    for (li, ls) in snap.layers.iter().enumerate() {
        match (ls, &mut stage_states[li]) {
            (Qwen4LayerSnap::Gdn { conv, recurrent }, LayerState::Gdn(g)) => {
                snap_d2d(&g.conv, conv)?;
                snap_d2d(&g.recurrent, recurrent)?;
            }
            (Qwen4LayerSnap::Qsa { tail_k, tail_cs }, LayerState::Qsa(q)) => {
                snap_d2d(&q.tail_k, tail_k)?;
                snap_d2d(&q.tail_cs, tail_cs)?;
            }
            _ => return Err(format!("qwen4: restore layer {} state mismatch", li)),
        }
    }
    if let (Some(ps), Some(LayerState::Qwen4Ple(p))) =
        (snap.ple.as_ref(), stage_states.get_mut(n_layers))
    {
        snap_d2d(&p.conv, &ps.conv)?;
        p.prev_host = ps.prev_host;
        p.toks_since_eos = ps.toks_since_eos;
    }
    Ok(())
}

#[cfg(test)]
mod ple_staging_tests {
    use super::*;

    /// Block-chunk staging must be row-identical to feeding the same tokens
    /// one at a time (sequential decode): for every row i, (cur, prev1, prev2)
    /// must match the single-token staging of the same token at the same
    /// absolute position with the same history. This is the losslessness
    /// contract for the PLE n-gram hash in spec-decode verify passes.
    #[test]
    fn block_staging_matches_sequential() {
        let eos = 151643i32;
        let cases: Vec<Vec<i32>> = vec![
            vec![198, 13],
            vec![9707, 11, 1879, 11, 7563],
            vec![5, 4, 3, 2, 1, 0],
            vec![eos, 7, 7, eos, 9],
            vec![42],
            vec![7, eos],
        ];
        for tokens in cases {
            for past in [0usize, 1, 2, 5, 16] {
                for hist in [[0, 0], [11, 13], [eos, 4991], [4991, eos]] {
                    // Starting toks_since_eos consistent with the history mirror:
                    // 0 if the last history token is eos, 1 if the second-last is,
                    // else >= 2 (any value >= 2 is equivalent for the seg checks).
                    let se0 = if hist[1] == eos { 0 } else if hist[0] == eos { 1 } else { 2 };
                    // Sequential: feed tokens one by one, threading the host mirror.
                    let mut prev_host = hist;
                    let mut since_eos = se0;
                    let mut seq_rows: Vec<(i32, i32, i32)> = Vec::new();
                    for (t, &tok) in tokens.iter().enumerate() {
                        let (st, se) = build_ple_token_staging(&[tok], past + t, &prev_host, since_eos, eos);
                        seq_rows.push((st[0], st[1], st[2]));
                        // Mirror of update_ple_host's prev_host rule (kept CPU-only;
                        // update_ple_host itself needs a GPU-backed Qwen4PleState).
                        prev_host = [prev_host[1], tok];
                        since_eos = se;
                    }
                    // Block: one call with the same starting mirror.
                    let (blk, _) = build_ple_token_staging(&tokens, past, &hist, se0, eos);
                    let s = tokens.len();
                    for i in 0..s {
                        let b = (blk[i], blk[s + i], blk[2 * s + i]);
                        assert_eq!(
                            b, seq_rows[i],
                            "tokens={tokens:?} past={past} hist={hist:?} row {i}: block {b:?} vs sequential {:?}",
                            seq_rows[i]
                        );
                    }
                }
            }
        }
    }
}
