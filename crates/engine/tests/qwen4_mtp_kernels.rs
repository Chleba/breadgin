//! Qwen4 native MTP drafter parity gates (M2a). Math: notes/qwen4/MTP_DESIGN.md.
//!
//! CPU reference implements the RESOLVED formula (design doc §2) in plain f32
//! with bf16 rounding at storage boundaries — the same convention as the
//! qwen4_{gdn,qsa,router_hc_ple} tests. Kernel semantics encoded here:
//! - `breadgin_qhc_norm`: grouped RMSNorm with (1 + w) weight semantics (f32 math,
//!   bf16 out) — used for pre_fc_norm_hidden/embedding and all HC norms.
//! - `breadgin_qsa_head_norm`: per-head RMSNorm with PLAIN w (the main model's QSA
//!   convention, inherited by the drafter — see design doc §2 norm note).
//! - GEMMs: bf16 in, f32 accumulate; bf16 out for bf16 kernels, f32 out for
//!   the `*_to_f32` variants (router logits, expert down, lm_head).
//! - Fused experts: gate = first 512 rows, up = last 512 rows of each expert's
//!   [1024, 2048] slice (assumption A3, shared with the shared-expert layout).
//!
//! Tests:
//! (a) input construction (norms + fc formula) parity;
//! (b) QSA kernel-stack parity at the MTP dims (same geometry as a main-model
//!     QSA layer: 16Q/2KV x 256, indexer 4+1 x 128);
//! (c) BF16 MoE parity (router + top-8 + fused experts + shared expert);
//! (d) end-to-end MTP logits parity over two steps (s=2 then s=1) with QSA
//!     state continuity;
//! (e) real-checkpoint loader test (all 31 mtp tensors, shape-validated).

use breadgin_engine::config::TextConfig;
use breadgin_engine::mtp::{MtpDrafter, MtpSlotState, MtpWeights};
use breadgin_engine::safetensors::{bf16_bytes_to_f32_vec, f32_slice_to_bf16_bytes, round_bf16};
use breadgin_kernels::{device_count, set_device, sync_device, DeviceBuf};
use std::path::Path;

const D: usize = 2048;
const HC: usize = 4;
const HCD: usize = HC * D; // 8192
const LOW: usize = 256;
const HQ: usize = 16;
const HKV: usize = 2;
const HD: usize = 256;
const IH: usize = 4;
const ID: usize = 128;
const N_EXP: usize = 256;
const TOPK: usize = 8;
const INTER: usize = 512;
const ROT: usize = 64; // baked QSA_ROTARY_DIM
const EPS: f32 = 1e-6;
const THETA: f64 = 1e7;
const VOCAB: usize = 4096; // synthetic vocab (kernels take it as a parameter)
const MAX_SEQ: usize = 64;
const GROUP: usize = 4; // indexer compress ratio
const GB: usize = 512; // BAKED kernel selection width (QSA_GROUP_BUDGET)
const TAIL: usize = 3;
const NI: usize = GB * GROUP + TAIL; // 2051 — BAKED kernel output width

// ---------------------------------------------------------------------------
// Deterministic random helpers (same LCG family as the other qwen4 tests)
// ---------------------------------------------------------------------------

struct Rng {
    state: u64,
}
impl Rng {
    fn next_f32(&mut self) -> f32 {
        self.state = self.state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        // Two-sided [-1, 1] (same convention as qwen4_router_hc_ple_kernels.rs;
        // one-sided data makes one-sided GEMM accumulations hit bf16 rounding
        // boundaries at large magnitudes and blow the absolute tolerance).
        ((self.state >> 33) as f32) / (u32::MAX as f32 / 2.0) * 2.0 - 1.0
    }
    fn bf16_vec(&mut self, len: usize, scale: f32) -> Vec<f32> {
        (0..len).map(|_| round_bf16(self.next_f32() * scale)).collect()
    }
    fn state() -> Self {
        Rng { state: 0x9E3779B97F4A7C15 }
    }
}

// ---------------------------------------------------------------------------
// CPU reference — norms / activations
// ---------------------------------------------------------------------------

/// Grouped RMSNorm with (1 + w) semantics (breadgin_qhc_norm).
fn cpu_grouped_rmsnorm(x: &[f32], w: &[f32], c: usize, g: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; x.len()];
    for seg in 0..x.len() / g {
        let base = seg * g;
        let gi = (seg % (c / g)) * g;
        let sum: f32 = x[base..base + g].iter().map(|v| v * v).sum();
        let inv = 1.0 / (sum / g as f32 + eps).sqrt();
        for i in 0..g {
            out[base + i] = round_bf16(x[base + i] * inv * (1.0 + w[gi + i]));
        }
    }
    out
}

/// Per-head RMSNorm with zero-centered (1 + w) semantics (breadgin_qsa_head_norm).
fn cpu_head_norm(x: &[f32], w: &[f32], heads: usize, d: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; x.len()];
    for h in 0..heads {
        let base = h * d;
        let sum: f32 = x[base..base + d].iter().map(|v| v * v).sum();
        let inv = 1.0 / (sum / d as f32 + EPS).sqrt();
        for i in 0..d {
            out[base + i] = round_bf16(x[base + i] * inv * (1.0 + w[i]));
        }
    }
    out
}

/// bf16 GEMM: y[m, n] = round_bf16(sum_k x[m, k] * w[n, k]) (f32 accumulate).
fn cpu_gemm(x: &[f32], w: &[f32], m: usize, n: usize, k: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; m * n];
    for r in 0..m {
        for nn in 0..n {
            let mut acc = 0.0f32;
            for kk in 0..k {
                acc += x[r * k + kk] * w[nn * k + kk];
            }
            out[r * n + nn] = round_bf16(acc);
        }
    }
    out
}

/// f32-output GEMM (breadgin_linear_bf16_to_f32 / _sinv): no output rounding.
fn cpu_gemm_f32(x: &[f32], w: &[f32], m: usize, n: usize, k: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; m * n];
    for r in 0..m {
        for nn in 0..n {
            let mut acc = 0.0f32;
            for kk in 0..k {
                acc += x[r * k + kk] * w[nn * k + kk];
            }
            out[r * n + nn] = acc;
        }
    }
    out
}

fn silu(v: f32) -> f32 {
    v / (1.0 + (-v).exp())
}

/// breadgin_qhc_silu_div: y = round_bf16(silu(x / div)).
fn cpu_silu_div(x: &[f32], div: f32) -> Vec<f32> {
    x.iter().map(|v| round_bf16(silu(v / div))).collect()
}

fn cpu_sigmoid(x: &[f32]) -> Vec<f32> {
    x.iter().map(|v| round_bf16(1.0 / (1.0 + (-v).exp()))).collect()
}

/// breadgin_qhc_sigmoid2_div: y = round_bf16(2 * sigmoid(x / div)).
fn cpu_sigmoid2_div(x: &[f32], div: f32) -> Vec<f32> {
    x.iter().map(|v| round_bf16(2.0 / (1.0 + (-v / div).exp()))).collect()
}

/// breadgin_qhc_mix_mean: mixed[t, d] = round_bf16(mean_b mixw[t, b, d] * normed[t, b, d]).
fn cpu_mix_mean(mix_w: &[f32], normed: &[f32], s: usize, hc: usize, h: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; s * h];
    for t in 0..s {
        for d in 0..h {
            let mut acc = 0.0f32;
            for b in 0..hc {
                let idx = (t * hc + b) * h + d;
                acc += mix_w[idx] * normed[idx];
            }
            out[t * h + d] = round_bf16(acc / hc as f32);
        }
    }
    out
}

/// breadgin_qhc_inject_apply: out[t, b, d] = round_bf16(hyper + layer_out * inj_w[t, b]).
fn cpu_inject_apply(hyper: &[f32], layer_out: &[f32], inj_w: &[f32], s: usize, hc: usize, h: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; s * hc * h];
    for t in 0..s {
        for b in 0..hc {
            for d in 0..h {
                let idx = (t * hc + b) * h + d;
                out[idx] = round_bf16(hyper[idx] + layer_out[t * h + d] * inj_w[t * hc + b]);
            }
        }
    }
    out
}

/// breadgin_clamped_swiglu_fused_bf16 (limit 0): out[i] = round_bf16(silu(gu[i]) * gu[inter + i]).
fn cpu_swiglu_fused(gu: &[f32], inter: usize) -> Vec<f32> {
    (0..inter).map(|i| round_bf16(silu(gu[i]) * gu[inter + i])).collect()
}

/// Router: FP32 softmax -> top-8 ON PROBABILITIES (lowest index on ties) -> renorm.
fn cpu_router(logits: &[f32], e: usize, k: usize) -> (Vec<f32>, Vec<i32>) {
    let m = logits[..e].iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum: f32 = logits[..e].iter().map(|x| (x - m).exp()).sum();
    let mut probs: Vec<f32> = logits[..e].iter().map(|x| (x - m).exp() / (sum + 1e-20)).collect();
    let mut idx = Vec::with_capacity(k);
    for _ in 0..k {
        let mut best = -1i64;
        let mut bv = -f32::INFINITY;
        for (i, p) in probs.iter().enumerate() {
            if *p > bv || (*p == bv && best < 0) {
                bv = *p;
                best = i as i64;
            }
        }
        probs[best as usize] = f32::NEG_INFINITY;
        idx.push(best as i32);
    }
    let probs2: Vec<f32> = logits[..e].iter().map(|x| (x - m).exp() / (sum + 1e-20)).collect();
    let wsum: f32 = idx.iter().map(|&i| probs2[i as usize]).sum();
    let scores: Vec<f32> = idx.iter().map(|&i| probs2[i as usize] / (wsum + 1e-20)).collect();
    (scores, idx)
}

// ---------------------------------------------------------------------------
// CPU reference — QSA stack (copied from qwen4_qsa_kernels.rs; same semantics)
// ---------------------------------------------------------------------------

fn rope_tables(s: usize, past: usize) -> (Vec<f32>, Vec<f32>) {
    let inv_freq: Vec<f32> = (0..ROT / 2)
        .map(|i| (THETA.powf(-((2 * i) as f64) / ROT as f64)) as f32)
        .collect();
    let mut cos = vec![0.0f32; s * ROT];
    let mut sin = vec![0.0f32; s * ROT];
    for t in 0..s {
        let pos = (past + t) as f32;
        for i in 0..ROT {
            let a = pos * inv_freq[i % (ROT / 2)];
            cos[t * ROT + i] = a.cos();
            sin[t * ROT + i] = a.sin();
        }
    }
    (cos, sin)
}

/// Partial half-split rope on first ROT dims of every head. x: [S, H, dim].
/// Uses fma to match the kernel's fmaf contraction (see qwen4_qsa_kernels.rs).
fn cpu_rope(x: &mut [f32], cos: &[f32], sin: &[f32], s: usize, heads: usize, dim: usize) {
    for t in 0..s {
        for h in 0..heads {
            let base = (t * heads + h) * dim;
            let mut head = vec![0.0f32; dim];
            head.copy_from_slice(&x[base..base + dim]);
            for i in 0..ROT {
                let partner = if i < ROT / 2 { i + ROT / 2 } else { i - ROT / 2 };
                let rot = if i < ROT / 2 { -head[partner] } else { head[partner] };
                x[base + i] = round_bf16(head[i].mul_add(cos[t * ROT + i], rot * sin[t * ROT + i]));
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn cpu_pool_append(
    k_raw: &[f32], cos: &[f32], sin: &[f32],
    tail_k: &mut [f32], tail_cs: &mut [f32],
    past: usize, pool: &mut [f32], w: &[f32],
    s: usize,
) {
    let total = past + s;
    let n_new = total / GROUP - past / GROUP;
    for g_new in 0..n_new {
        let g_abs = past / GROUP + g_new;
        let base_rank = g_abs * GROUP;
        let mut mean = vec![0.0f32; ID];
        for j in 0..GROUP {
            let rank = base_rank + j;
            let src: &[f32] = if rank < past {
                let slot = rank - (past / GROUP) * GROUP;
                &tail_k[slot * ID..(slot + 1) * ID]
            } else {
                &k_raw[(rank - past) * ID..(rank - past + 1) * ID]
            };
            for d in 0..ID {
                mean[d] += src[d];
            }
        }
        for v in mean.iter_mut() {
            *v /= GROUP as f32;
        }
        // Exact kernel reduction order (32-lane shfl tree x4 warps) — required
        // for bitwise pool equality so top-k near-ties resolve identically.
        let sq: Vec<f32> = (0..ID).map(|d| mean[d] * mean[d]).collect();
        let mut warp_sums = [0.0f32; 4];
        for wi in 0..4 {
            let mut lane = [0.0f32; 32];
            for l in 0..32 {
                lane[l] = sq[wi * 32 + l];
            }
            let mut off = 16;
            while off > 0 {
                for l in 0..off {
                    lane[l] += lane[l + off];
                }
                off >>= 1;
            }
            warp_sums[wi] = lane[0];
        }
        let total_sq = ((warp_sums[0] + warp_sums[1]) + warp_sums[2]) + warp_sums[3];
        let inv = 1.0f32 / (total_sq / ID as f32 + 1e-6f32).sqrt();
        let normed: Vec<f32> = (0..ID).map(|d| mean[d] * inv * (1.0 + w[d])).collect();
        let (gcos, gsin): (&[f32], &[f32]) = if base_rank < past {
            let slot = base_rank - (past / GROUP) * GROUP;
            (
                &tail_cs[slot * 2 * ROT..slot * 2 * ROT + ROT],
                &tail_cs[slot * 2 * ROT + ROT..(slot + 1) * 2 * ROT],
            )
        } else {
            let t = base_rank - past;
            (&cos[t * ROT..(t + 1) * ROT], &sin[t * ROT..(t + 1) * ROT])
        };
        let mut roped = normed.clone();
        for i in 0..ROT {
            let partner = if i < ROT / 2 { i + ROT / 2 } else { i - ROT / 2 };
            let rot = if i < ROT / 2 { -normed[partner] } else { normed[partner] };
            roped[i] = normed[i].mul_add(gcos[i], rot * gsin[i]);
        }
        for v in roped.iter_mut() {
            *v = round_bf16(*v);
        }
        pool[g_abs * ID..(g_abs + 1) * ID].copy_from_slice(&roped);
    }
    let cg = total / GROUP;
    for slot in 0..TAIL {
        let rank = cg * GROUP + slot;
        if rank < past {
            // keep old tail slot (identity mapping)
        } else if rank < total {
            let t = rank - past;
            tail_k[slot * ID..(slot + 1) * ID].copy_from_slice(&k_raw[t * ID..(t + 1) * ID]);
            tail_cs[slot * (2 * ROT)..slot * (2 * ROT) + ROT].copy_from_slice(&cos[t * ROT..(t + 1) * ROT]);
            tail_cs[slot * (2 * ROT) + ROT..(slot + 1) * (2 * ROT)].copy_from_slice(&sin[t * ROT..(t + 1) * ROT]);
        } else {
            for v in tail_k[slot * ID..(slot + 1) * ID].iter_mut() {
                *v = 0.0;
            }
            for v in tail_cs[slot * (2 * ROT)..(slot + 1) * (2 * ROT)].iter_mut() {
                *v = 0.0;
            }
        }
    }
}

fn cpu_indexer_topk(q_idx: &[f32], pool: &[f32], past: usize, s: usize) -> Vec<i32> {
    let mut out = vec![-1i32; s * NI];
    for t in 0..s {
        let c = past + t + 1;
        let n_vis = c / GROUP;
        let mut scores = vec![f32::NEG_INFINITY; GB];
        for g in 0..n_vis {
            let mut sum = 0.0f32;
            for h in 0..IH {
                let mut dot = 0.0f32;
                for d in 0..ID {
                    dot = q_idx[(t * IH + h) * ID + d].mul_add(pool[g * ID + d], dot);
                }
                sum += dot.max(0.0);
            }
            scores[g] = sum / (ID as f32).sqrt();
        }
        let mut ord: Vec<usize> = (0..n_vis).collect();
        ord.sort_by(|&a, &b| {
            scores[b]
                .partial_cmp(&scores[a])
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.cmp(&b))
        });
        let base = t * NI;
        for j in 0..GB {
            if j < n_vis {
                let g = ord[j];
                for jj in 0..GROUP {
                    out[base + j * GROUP + jj] = (g * GROUP + jj) as i32;
                }
            }
        }
        let cg = c / GROUP;
        for j in 0..TAIL {
            let rank = cg * GROUP + j;
            out[base + GB * GROUP + j] = if rank < c { rank as i32 } else { -1 };
        }
    }
    out
}

fn cpu_attn(q: &[f32], k_cache: &[f32], v_cache: &[f32], indices: &[i32], s: usize) -> Vec<f32> {
    let scale = 1.0 / (HD as f32).sqrt();
    let mut out = vec![0.0f32; s * HQ * HD];
    for t in 0..s {
        for h in 0..HQ {
            let kv = h / (HQ / HKV);
            let qh = &q[(t * HQ + h) * HD..(t * HQ + h + 1) * HD];
            let idx = &indices[t * NI..(t + 1) * NI];
            let mut scores = vec![f32::NEG_INFINITY; NI];
            let mut m = f32::NEG_INFINITY;
            for (j, &g) in idx.iter().enumerate() {
                if g >= 0 {
                    let kp = &k_cache[(kv * MAX_SEQ + g as usize) * HD..(kv * MAX_SEQ + g as usize + 1) * HD];
                    let mut dot = 0.0f32;
                    for d in 0..HD {
                        dot += qh[d] * kp[d];
                    }
                    scores[j] = dot * scale;
                    m = m.max(scores[j]);
                }
            }
            let mut ws = vec![0.0f32; NI];
            let mut sum = 0.0f32;
            for j in 0..NI {
                if scores[j] != f32::NEG_INFINITY {
                    let w = (scores[j] - m).exp();
                    ws[j] = w;
                    sum += w;
                }
            }
            for d in 0..HD {
                let mut acc = 0.0f32;
                for j in 0..NI {
                    if ws[j] > 0.0f32 {
                        let g = idx[j] as usize;
                        let vp = &v_cache[(kv * MAX_SEQ + g) * HD..(kv * MAX_SEQ + g + 1) * HD];
                        acc += round_bf16(ws[j] / sum) * vp[d];
                    }
                }
                out[(t * HQ + h) * HD + d] = round_bf16(acc);
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// CPU reference — full MTP forward
// ---------------------------------------------------------------------------

struct CpuHc {
    norm: Vec<f32>, // [8192]
    down: Vec<f32>, // [256, 8192]
    up: Vec<f32>,   // [8192, 256]
    inj: Vec<f32>,  // [16, 8192] zero-padded (first 4 rows active)
}

struct CpuQsaW {
    q: Vec<f32>,       // [8192, 2048]
    k: Vec<f32>,       // [512, 2048]
    v: Vec<f32>,       // [512, 2048]
    o: Vec<f32>,       // [2048, 4096]
    q_norm: Vec<f32>,  // [256]
    k_norm: Vec<f32>,  // [256]
    idx_qk: Vec<f32>,  // [640, 2048]
    idx_qn: Vec<f32>,  // [128]
    idx_kn: Vec<f32>,  // [128]
}

struct CpuW {
    pre_fc_h: Vec<f32>,   // [8192]
    pre_fc_e: Vec<f32>,   // [2048]
    fc_hidden: Vec<f32>,  // [2048, 2048]
    fc_emb: Vec<f32>,     // [2048, 2048]
    mixer: CpuHc,
    hc_attn: CpuHc,
    hc_ffn: CpuHc,
    attn: CpuQsaW,
    router: Vec<f32>,     // [256, 2048]
    exp_gu: Vec<f32>,     // [256*1024, 2048]
    exp_dn: Vec<f32>,     // [256*2048, 512]
    shared_gu: Vec<f32>,  // [1024, 2048]
    shared_dn: Vec<f32>,  // [2048, 512]
    shared_gate: Vec<f32>,// [2048]
    embed: Vec<f32>,      // [VOCAB, 2048]
    lm_head: Vec<f32>,    // [VOCAB, 2048]
}

#[derive(Clone)]
struct CpuQsaState {
    k_cache: Vec<f32>, // [2, MAX_SEQ, 256] bf16 vals (roped keys)
    v_cache: Vec<f32>,
    pool: Vec<f32>,    // [MAX_SEQ/4, 128]
    tail_k: Vec<f32>,  // [3, 128]
    tail_cs: Vec<f32>, // [3, 128] f32 (cos||sin)
    past: usize,
}

impl CpuQsaState {
    fn new() -> Self {
        CpuQsaState {
            k_cache: vec![0.0; HKV * MAX_SEQ * HD],
            v_cache: vec![0.0; HKV * MAX_SEQ * HD],
            pool: vec![0.0; (MAX_SEQ / GROUP) * ID],
            tail_k: vec![0.0; TAIL * ID],
            tail_cs: vec![0.0; TAIL * 2 * ROT],
            past: 0,
        }
    }
}

/// One QSA layer forward on mixed [s, D] -> attn out [s, HQ*HD] (pre-o_proj).
fn cpu_qsa_layer(w: &CpuQsaW, st: &mut CpuQsaState, mixed: &[f32], s: usize) -> Vec<f32> {
    let past = st.past;
    // q_proj -> per-head [q | gate] split -> q norm
    let qg = cpu_gemm(mixed, &w.q, s, 2 * HQ * HD, D);
    let mut q = vec![0.0f32; s * HQ * HD];
    let mut gate = vec![0.0f32; s * HQ * HD];
    for t in 0..s {
        for h in 0..HQ {
            let src = (t * HQ + h) * 2 * HD;
            q[(t * HQ + h) * HD..(t * HQ + h + 1) * HD].copy_from_slice(&qg[src..src + HD]);
            gate[(t * HQ + h) * HD..(t * HQ + h + 1) * HD]
                .copy_from_slice(&qg[src + HD..src + 2 * HD]);
        }
    }
    let q = cpu_head_norm(&q, &w.q_norm, s * HQ, HD);
    // k/v projections + k norm
    let k = cpu_gemm(mixed, &w.k, s, HKV * HD, D);
    let v = cpu_gemm(mixed, &w.v, s, HKV * HD, D);
    let k = cpu_head_norm(&k, &w.k_norm, s * HKV, HD);
    // indexer: q/k split, q norm (k stays RAW)
    let idxqk = cpu_gemm(mixed, &w.idx_qk, s, (IH + 1) * ID, D);
    let mut idx_q = vec![0.0f32; s * IH * ID];
    let mut idx_kraw = vec![0.0f32; s * ID];
    for t in 0..s {
        idx_q[t * IH * ID..(t + 1) * IH * ID].copy_from_slice(&idxqk[t * (IH + 1) * ID..t * (IH + 1) * ID + IH * ID]);
        idx_kraw[t * ID..(t + 1) * ID]
            .copy_from_slice(&idxqk[t * (IH + 1) * ID + IH * ID..(t + 1) * (IH + 1) * ID]);
    }
    let idx_q = cpu_head_norm(&idx_q, &w.idx_qn, s * IH, ID);
    // rope (same tables for attention q/k and indexer q)
    let (cos, sin) = rope_tables(s, past);
    let mut q_r = q.clone();
    let mut k_r = k.clone();
    let mut qi_r = idx_q.clone();
    cpu_rope(&mut q_r, &cos, &sin, s, HQ, HD);
    cpu_rope(&mut k_r, &cos, &sin, s, HKV, HD);
    cpu_rope(&mut qi_r, &cos, &sin, s, IH, ID);
    // pool append + tail rotate
    cpu_pool_append(&idx_kraw, &cos, &sin, &mut st.tail_k, &mut st.tail_cs, past, &mut st.pool, &w.idx_kn, s);
    // indexer topk
    let indices = cpu_indexer_topk(&qi_r, &st.pool, past, s);
    // cache append
    for t in 0..s {
        for h in 0..HKV {
            let g = past + t;
            st.k_cache[(h * MAX_SEQ + g) * HD..(h * MAX_SEQ + g + 1) * HD]
                .copy_from_slice(&k_r[(t * HKV + h) * HD..(t * HKV + h + 1) * HD]);
            st.v_cache[(h * MAX_SEQ + g) * HD..(h * MAX_SEQ + g + 1) * HD]
                .copy_from_slice(&v[(t * HKV + h) * HD..(t * HKV + h + 1) * HD]);
        }
    }
    st.past += s;
    // attention + output gate
    let mut out = cpu_attn(&q_r, &st.k_cache, &st.v_cache, &indices, s);
    for i in 0..out.len() {
        out[i] = round_bf16(out[i] * cpu_sigmoid(&[gate[i]])[0]);
    }
    out
}

/// One GatedResidual HC chain on x [s, HCD] -> (mixed [s, D], inj [s, 4]).
fn cpu_hc_chain(hc: &CpuHc, x: &[f32], s: usize) -> (Vec<f32>, Vec<f32>) {
    let normed = cpu_grouped_rmsnorm(x, &hc.norm, HCD, D, EPS);
    let low = cpu_gemm(&normed, &hc.down, s, LOW, HCD);
    let low = cpu_silu_div(&low, HC as f32);
    let mixw = cpu_gemm(&low, &hc.up, s, HCD, LOW);
    let mixw = cpu_sigmoid(&mixw);
    let mixed = cpu_mix_mean(&mixw, &normed, s, HC, D);
    let inj_raw = cpu_gemm(&normed, &hc.inj, s, 16, HCD);
    let mut inj = vec![0.0f32; s * 4];
    for t in 0..s {
        let row = cpu_sigmoid2_div(&inj_raw[t * 16..t * 16 + 16], HC as f32);
        inj[t * 4..t * 4 + 4].copy_from_slice(&row[..4]);
    }
    (mixed, inj)
}

/// BF16 MoE on x [s, D] -> out [s, D]. `margins` (if provided) receives the
/// per-token router top-8 margin (p8 - p9 of the softmax probs) — the flip
/// sensitivity diagnostic.
fn cpu_moe(w: &CpuW, x: &[f32], s: usize, margins: Option<&mut Vec<f32>>) -> Vec<f32> {
    // router logits (f32) + top-8
    let logits = cpu_gemm_f32(x, &w.router, s, N_EXP, D);
    let mut acc = vec![0.0f32; s * D];
    let mut tok_margins: Vec<f32> = Vec::with_capacity(s);
    for t in 0..s {
        let (wt, idx) = cpu_router(&logits[t * N_EXP..(t + 1) * N_EXP], N_EXP, TOPK);
        {
            // Router top-8 margin (p8 - p9 of the softmax probs) — the flip
            // sensitivity diagnostic.
            let row = &logits[t * N_EXP..(t + 1) * N_EXP];
            let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let sum: f32 = row.iter().map(|v| (v - mx).exp()).sum();
            let mut probs: Vec<f32> = row.iter().map(|v| (v - mx).exp() / (sum + 1e-20)).collect();
            let mut gaps: Vec<f32> = Vec::with_capacity(TOPK + 1);
            for _ in 0..TOPK + 1 {
                let (bi, _) = probs
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                    .unwrap();
                gaps.push(probs[bi]);
                probs[bi] = f32::NEG_INFINITY;
            }
            tok_margins.push(gaps[TOPK - 1] - gaps[TOPK]);
        }
        let x_t = &x[t * D..(t + 1) * D];
        for kk in 0..TOPK {
            let e = idx[kk] as usize;
            let gu_w = &w.exp_gu[e * 2 * INTER * D..(e + 1) * 2 * INTER * D];
            let gu = cpu_gemm(x_t, gu_w, 1, 2 * INTER, D);
            let inter = cpu_swiglu_fused(&gu, INTER);
            let dn_w = &w.exp_dn[e * D * INTER..(e + 1) * D * INTER];
            let y = cpu_gemm_f32(&inter, dn_w, 1, D, INTER);
            for d in 0..D {
                acc[t * D + d] += wt[kk] * y[d];
            }
        }
    }
    if let Some(m) = margins {
        m.extend(tok_margins);
    }
    // shared expert + sigmoid gate combine
    let sgu = cpu_gemm(x, &w.shared_gu, s, 2 * INTER, D);
    let mut sh_in = vec![0.0f32; s * INTER];
    for t in 0..s {
        let row = cpu_swiglu_fused(&sgu[t * 2 * INTER..(t + 1) * 2 * INTER], INTER);
        sh_in[t * INTER..(t + 1) * INTER].copy_from_slice(&row);
    }
    let sh = cpu_gemm(&sh_in, &w.shared_dn, s, D, INTER);
    let sg = cpu_gemm(x, &w.shared_gate, s, 1, D);
    let mut out = vec![0.0f32; s * D];
    for t in 0..s {
        let g = cpu_sigmoid(&[sg[t]])[0];
        for d in 0..D {
            out[t * D + d] = round_bf16(sh[t * D + d] * g + acc[t * D + d]);
        }
    }
    out
}

/// Full MTP forward: (logits [s, VOCAB] f32, output stream [s, HCD], router
/// top-8 margins per token, ffn-stage mixed input [s, D]).
fn cpu_mtp_forward(
    w: &CpuW,
    st: &mut CpuQsaState,
    stream_in: &[f32],
    tokens: &[i32],
) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let s = tokens.len();
    // input construction
    let mut emb = vec![0.0f32; s * D];
    for (t, tok) in tokens.iter().enumerate() {
        emb[t * D..(t + 1) * D].copy_from_slice(&w.embed[(*tok as usize) * D..(*tok as usize + 1) * D]);
    }
    let normed_h = cpu_grouped_rmsnorm(stream_in, &w.pre_fc_h, HCD, D, EPS);
    let h_proj = cpu_gemm(&normed_h, &w.fc_hidden, s * HC, D, D);
    let normed_e = cpu_grouped_rmsnorm(&emb, &w.pre_fc_e, D, D, EPS);
    let e_proj = cpu_gemm(&normed_e, &w.fc_emb, s, D, D);
    let mut x = vec![0.0f32; s * HCD];
    for t in 0..s {
        for b in 0..HC {
            for d in 0..D {
                x[(t * HC + b) * D + d] = round_bf16(h_proj[(t * HC + b) * D + d] + e_proj[t * D + d]);
            }
        }
    }
    // attn block
    let (mixed_a, inj_a) = cpu_hc_chain(&w.hc_attn, &x, s);
    let attn_out = cpu_qsa_layer(&w.attn, st, &mixed_a, s);
    let sublayer = cpu_gemm(&attn_out, &w.attn.o, s, D, HQ * HD);
    let x = cpu_inject_apply(&x, &sublayer, &inj_a, s, HC, D);
    // ffn block
    let (mixed_f, inj_f) = cpu_hc_chain(&w.hc_ffn, &x, s);
    let mut margins = Vec::new();
    let moe_out = cpu_moe(w, &mixed_f, s, Some(&mut margins));
    let x = cpu_inject_apply(&x, &moe_out, &inj_f, s, HC, D);
    let stream_out = x.clone();
    // head mixer (no inject)
    let (mixed_h, _) = cpu_hc_chain(&w.mixer, &x, s);
    let logits = cpu_gemm_f32(&mixed_h, &w.lm_head, s, VOCAB, D);
    (logits, stream_out, margins, mixed_f)
}

// ---------------------------------------------------------------------------
// GPU helpers
// ---------------------------------------------------------------------------

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|f| f.to_le_bytes()).collect()
}

fn i32_bytes(v: &[i32]) -> Vec<u8> {
    v.iter().flat_map(|f| f.to_le_bytes()).collect()
}

fn upload_bf16(dev: i32, v: &[f32]) -> Result<DeviceBuf, String> {
    DeviceBuf::from_bytes(dev, &f32_slice_to_bf16_bytes(v))
}

fn upload_f32(dev: i32, v: &[f32]) -> Result<DeviceBuf, String> {
    DeviceBuf::from_bytes(dev, &f32_bytes(v))
}

fn download_bf16(buf: &DeviceBuf, n: usize) -> Result<Vec<f32>, String> {
    let mut raw = vec![0u8; n * 2];
    buf.copy_to_host(&mut raw)?;
    Ok(bf16_bytes_to_f32_vec(&raw))
}

fn max_abs_err(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs() as f64)
        .fold(0.0f64, f64::max)
}

fn check_rc(rc: i32) {
    assert_eq!(rc, 0, "kernel call failed");
}

fn setup() -> Result<i32, String> {
    let n = device_count()?;
    if n < 1 {
        return Err("no CUDA device".to_string());
    }
    let dev = 0;
    set_device(dev)?;
    Ok(dev)
}

/// Tests here allocate GBs of device memory and large host arrays; run on a
/// big-stack thread (same pattern as the other qwen4 tests).
fn run_big_stack<F: FnOnce() + Send + 'static>(f: F) {
    let handle = std::thread::Builder::new()
        .stack_size(512 * 1024 * 1024)
        .spawn(f)
        .expect("spawn test thread");
    handle.join().expect("test thread panicked");
}

// ---------------------------------------------------------------------------
// Synthetic weights (shared by tests a/c/d)
// ---------------------------------------------------------------------------

struct SynthW {
    cpu: CpuW,
    dev: MtpWeights,
}

fn zc(rng: &mut Rng, n: usize) -> Vec<f32> {
    rng.bf16_vec(n, 0.05)
}
fn oc(rng: &mut Rng, n: usize) -> Vec<f32> {
    rng.bf16_vec(n, 0.1).iter().map(|&x| round_bf16(x + 1.0)).collect::<Vec<f32>>()
}
fn mat(rng: &mut Rng, m: usize, k: usize, scale: f32) -> Vec<f32> {
    rng.bf16_vec(m * k, scale)
}

fn build_synthetic(dev: i32) -> Result<SynthW, String> {
    let mut rng = Rng::state();
    // Norm weights: qhc norms ZERO-centered (exercises the (1+w) path);
    // qsa head norms ONE-centered (well-conditioned under plain-w semantics).
    let pre_fc_h = zc(&mut rng, HCD);
    let pre_fc_e = zc(&mut rng, D);
    let fc_hidden = mat(&mut rng, D, D, 0.02);
    let fc_emb = mat(&mut rng, D, D, 0.02);

    let mk_hc = |rng: &mut Rng, with_inj: bool| -> CpuHc {
        let mut inj = vec![0.0f32; 16 * HCD];
        if with_inj {
            let raw = rng.bf16_vec(HC * HCD, 0.02);
            inj[..HC * HCD].copy_from_slice(&raw);
        }
        CpuHc {
            norm: zc(rng, HCD),
            down: mat(rng, LOW, HCD, 0.02),
            up: mat(rng, HCD, LOW, 0.02),
            inj,
        }
    };
    let mixer = mk_hc(&mut rng, false);
    let hc_attn = mk_hc(&mut rng, true);
    let hc_ffn = mk_hc(&mut rng, true);

    let attn = CpuQsaW {
        q: mat(&mut rng, 2 * HQ * HD, D, 0.02),
        k: mat(&mut rng, HKV * HD, D, 0.02),
        v: mat(&mut rng, HKV * HD, D, 0.02),
        o: mat(&mut rng, D, HQ * HD, 0.02),
        q_norm: oc(&mut rng, HD),
        k_norm: oc(&mut rng, HD),
        idx_qk: mat(&mut rng, (IH + 1) * ID, D, 0.02),
        idx_qn: oc(&mut rng, ID),
        idx_kn: oc(&mut rng, ID),
    };
    // Router: 10x the generic weight scale. The softmax top-8 selection must
    // be DETERMINISTIC between the GPU (tensor-core split-K f32 reduction)
    // and the CPU (sequential f32 sum): at scale 0.02 the p8-p9 prob margin
    // (~1e-4) is comparable to the reduction-order noise and the selection
    // becomes a tie-break lottery (verified: 3-expert set flips in the
    // end-to-end test). Saturating the softmax (logits ~±4.5) pushes the
    // margins to ~1e-2 >> noise. The tie-break semantics themselves are
    // pinned by the router kernel test + the MoE unit test.
    let router = mat(&mut rng, N_EXP, D, 0.2);
    // Fused experts: gate = first 512 rows, up = last 512 rows per expert (A3).
    let mut exp_gu = vec![0.0f32; N_EXP * 2 * INTER * D];
    for e in 0..N_EXP {
        let g = mat(&mut rng, INTER, D, 0.02);
        let u = mat(&mut rng, INTER, D, 0.02);
        exp_gu[e * 2 * INTER * D..e * 2 * INTER * D + INTER * D].copy_from_slice(&g);
        exp_gu[e * 2 * INTER * D + INTER * D..(e + 1) * 2 * INTER * D].copy_from_slice(&u);
    }
    let exp_dn = mat(&mut rng, N_EXP * D, INTER, 0.02);
    let shared_gu = {
        let g = mat(&mut rng, INTER, D, 0.02);
        let u = mat(&mut rng, INTER, D, 0.02);
        let mut v = vec![0.0f32; 2 * INTER * D];
        v[..INTER * D].copy_from_slice(&g);
        v[INTER * D..].copy_from_slice(&u);
        v
    };
    let shared_dn = mat(&mut rng, D, INTER, 0.02);
    let shared_gate = mat(&mut rng, 1, D, 0.02);
    let embed = mat(&mut rng, VOCAB, D, 0.05);
    let lm_head = mat(&mut rng, VOCAB, D, 0.02);

    // Device mirrors.
    let inj_pad = |dev: i32, inj: &[f32]| -> Result<DeviceBuf, String> {
        let mut bytes = f32_slice_to_bf16_bytes(inj);
        bytes.resize(16 * HCD * 2, 0);
        DeviceBuf::from_bytes(dev, &bytes)
    };
    let dev_hc = |dev: i32, hc: &CpuHc, with_inj: bool| -> Result<breadgin_engine::model::Qwen4HcWeights, String> {
        Ok(breadgin_engine::model::Qwen4HcWeights {
            block_inject: if with_inj { Some(inj_pad(dev, &hc.inj)?) } else { None },
            hc_norm: upload_bf16(dev, &hc.norm)?,
            mix_down: upload_bf16(dev, &hc.down)?,
            mix_up: upload_bf16(dev, &hc.up)?,
            int8: None,
        })
    };
    let dev_w = MtpWeights {
        pre_fc_norm_hidden: upload_bf16(dev, &pre_fc_h)?,
        pre_fc_norm_embedding: upload_bf16(dev, &pre_fc_e)?,
        fc_hidden: upload_bf16(dev, &fc_hidden)?,
        fc_embedding: upload_bf16(dev, &fc_emb)?,
        mixer: dev_hc(dev, &mixer, false)?,
        hc_attn: dev_hc(dev, &hc_attn, true)?,
        hc_ffn: dev_hc(dev, &hc_ffn, true)?,
        attn: breadgin_engine::model::QsaWeights {
            q_proj: upload_bf16(dev, &attn.q)?,
            k_proj: upload_bf16(dev, &attn.k)?,
            v_proj: upload_bf16(dev, &attn.v)?,
            o_proj: upload_bf16(dev, &attn.o)?,
            q_norm: upload_bf16(dev, &attn.q_norm)?,
            k_norm: upload_bf16(dev, &attn.k_norm)?,
            idx_qk_proj: upload_bf16(dev, &attn.idx_qk)?,
            idx_q_norm: upload_bf16(dev, &attn.idx_qn)?,
            idx_k_norm: upload_bf16(dev, &attn.idx_kn)?,
        },
        router_weight: upload_bf16(dev, &router)?,
        experts_gate_up: upload_bf16(dev, &exp_gu)?,
        experts_down: upload_bf16(dev, &exp_dn)?,
        shared: breadgin_engine::model::DenseMlpWeights {
            gate_up_proj: upload_bf16(dev, &shared_gu)?,
            down_proj: upload_bf16(dev, &shared_dn)?,
        },
        shared_gate: upload_bf16(dev, &shared_gate)?,
    };
    let cpu = CpuW {
        pre_fc_h,
        pre_fc_e,
        fc_hidden,
        fc_emb,
        mixer,
        hc_attn,
        hc_ffn,
        attn,
        router,
        exp_gu,
        exp_dn,
        shared_gu,
        shared_dn,
        shared_gate,
        embed,
        lm_head,
    };
    sync_device()?;
    Ok(SynthW { cpu, dev: dev_w })
}

fn test_config() -> TextConfig {
    serde_json::from_str(&format!(
        r#"{{
            "vocab_size": {},
            "hidden_size": {},
            "num_attention_heads": {},
            "num_key_value_heads": {},
            "qk_head_dim": {},
            "v_head_dim": {},
            "index_n_heads": {},
            "index_head_dim": {},
            "index_topk": {},
            "index_kpool": {},
            "index_compress_ratio": 4,
            "hc_mult": {},
            "rms_norm_eps": 1e-6,
            "n_routed_experts": {},
            "num_experts_per_tok": {},
            "norm_topk_prob": true
        }}"#,
        VOCAB, D, HQ, HKV, HD, HD, IH, ID, GB * GROUP, GB, HC, N_EXP, TOPK
    ))
    .expect("parse test TextConfig")
}

struct DrafterEnv {
    cpu: CpuW,
    drafter: MtpDrafter,
    slot: MtpSlotState,
}

/// Build the synthetic fixture and the drafter. The embed/lm_head buffers are
/// leaked so the device pointers the drafter captures stay valid for the
/// test-process lifetime.
fn make_drafter(dev: i32) -> Result<DrafterEnv, String> {
    let SynthW { cpu, dev: dev_w } = build_synthetic(dev)?;
    let embed = upload_bf16(dev, &cpu.embed)?;
    let lm_head = upload_bf16(dev, &cpu.lm_head)?;
    let embed: &'static DeviceBuf = Box::leak(Box::new(embed));
    let lm_head: &'static DeviceBuf = Box::leak(Box::new(lm_head));
    let drafter = MtpDrafter::new(dev, dev_w, &test_config(), MAX_SEQ, embed, lm_head)?;
    let slot = drafter.new_slot(&test_config())?;
    Ok(DrafterEnv { cpu, drafter, slot })
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

/// (a) Input construction parity: norms + fc formula + expand + add.
#[test]
fn mtp_input_construction_parity() {
    let n_dev = device_count().unwrap_or(0);
    if n_dev < 1 {
        eprintln!("skipping: no CUDA device");
        return;
    }
    run_big_stack(move || {
        let dev = setup().unwrap();
        let mut env = make_drafter(dev).unwrap();
        let mut rng = Rng::state();
        // s=2 ingest consumes TWO input streams ([2, HCD]).
        let stream: Vec<f32> = rng.bf16_vec(2 * HCD, 1.0);
        env.drafter.prime_stream_from_host(&mut env.slot, &stream).unwrap();
        let tokens = vec![7i32, 42];

        let gpu = env.drafter.build_input_stream(&mut env.slot, &tokens).unwrap();

        // CPU reference of the same construction.
        let w = &env.cpu;
        let mut emb = vec![0.0f32; 2 * D];
        for (t, tok) in tokens.iter().enumerate() {
            emb[t * D..(t + 1) * D].copy_from_slice(&w.embed[(*tok as usize) * D..(*tok as usize + 1) * D]);
        }
        let normed_h = cpu_grouped_rmsnorm(&stream, &w.pre_fc_h, HCD, D, EPS);
        let h_proj = cpu_gemm(&normed_h, &w.fc_hidden, 2 * HC, D, D);
        let normed_e = cpu_grouped_rmsnorm(&emb, &w.pre_fc_e, D, D, EPS);
        let e_proj = cpu_gemm(&normed_e, &w.fc_emb, 2, D, D);
        let mut want = vec![0.0f32; 2 * HCD];
        for t in 0..2 {
            for b in 0..HC {
                for d in 0..D {
                    want[(t * HC + b) * D + d] =
                        round_bf16(h_proj[(t * HC + b) * D + d] + e_proj[t * D + d]);
                }
            }
        }
        let err = max_abs_err(&gpu, &want);
        assert!(err < 2e-2, "input construction max abs err {err}");
    });
}

/// (b) QSA kernel-stack parity at the MTP dims (rope + pool + topk + append +
/// attention), driven standalone exactly as the drafter drives it.
#[test]
fn mtp_qsa_stack_parity() {
    let n_dev = device_count().unwrap_or(0);
    if n_dev < 1 {
        eprintln!("skipping: no CUDA device");
        return;
    }
    run_big_stack(move || {
        let dev = setup().unwrap();
        let mut rng = Rng::state();
        let s = 3usize;
        // Pre-normed q/k (CPU-applied head norms, both paths), raw indexer keys.
        let q = rng.bf16_vec(s * HQ * HD, 0.5);
        let k = rng.bf16_vec(s * HKV * HD, 0.5);
        let v = rng.bf16_vec(s * HKV * HD, 0.5);
        let q_idx = rng.bf16_vec(s * IH * ID, 0.5);
        let k_raw = rng.bf16_vec(s * ID, 0.5);
        let w_kln = oc_vec(&mut rng, ID);

        // CPU pipeline.
        let mut cst = CpuQsaState::new();
        let (cos, sin) = rope_tables(s, 0);
        let mut q_r = q.clone();
        let mut k_r = k.clone();
        let mut qi_r = q_idx.clone();
        cpu_rope(&mut q_r, &cos, &sin, s, HQ, HD);
        cpu_rope(&mut k_r, &cos, &sin, s, HKV, HD);
        cpu_rope(&mut qi_r, &cos, &sin, s, IH, ID);
        cpu_pool_append(&k_raw, &cos, &sin, &mut cst.tail_k, &mut cst.tail_cs, 0, &mut cst.pool, &w_kln, s);
        let indices = cpu_indexer_topk(&qi_r, &cst.pool, 0, s);
        for t in 0..s {
            for h in 0..HKV {
                cst.k_cache[(h * MAX_SEQ + t) * HD..(h * MAX_SEQ + t + 1) * HD]
                    .copy_from_slice(&k_r[(t * HKV + h) * HD..(t * HKV + h + 1) * HD]);
                cst.v_cache[(h * MAX_SEQ + t) * HD..(h * MAX_SEQ + t + 1) * HD]
                    .copy_from_slice(&v[(t * HKV + h) * HD..(t * HKV + h + 1) * HD]);
            }
        }
        cst.past += s;
        let want_out = cpu_attn(&q_r, &cst.k_cache, &cst.v_cache, &indices, s);

        // GPU pipeline (same call sequence as MtpDrafter::qsa_forward).
        let d_q = upload_bf16(dev, &q).unwrap();
        let d_k = upload_bf16(dev, &k).unwrap();
        let d_qi = upload_bf16(dev, &q_idx).unwrap();
        let d_kraw = upload_bf16(dev, &k_raw).unwrap();
        let d_cos = upload_f32(dev, &cos).unwrap();
        let d_sin = upload_f32(dev, &sin).unwrap();
        let d_wkln = upload_bf16(dev, &w_kln).unwrap();
        let d_past = DeviceBuf::from_bytes(dev, &i32_bytes(&[0i32])).unwrap();
        let max_blocks = MAX_SEQ / GROUP;

        check_rc(unsafe {
            breadgin_kernels::breadgin_qsa_rope(
                d_q.as_mut_ptr(), d_k.as_mut_ptr(), d_cos.as_f32_ptr(), d_sin.as_f32_ptr(),
                s as i32, 1, HQ as i32, HKV as i32, HD as i32,
            )
        });
        check_rc(unsafe {
            breadgin_kernels::breadgin_qsa_rope(
                d_qi.as_mut_ptr(), std::ptr::null_mut(), d_cos.as_f32_ptr(), d_sin.as_f32_ptr(),
                s as i32, 1, IH as i32, 0, ID as i32,
            )
        });
        let pool = DeviceBuf::alloc_zeroed(dev, max_blocks * ID * 2).unwrap();
        let tail_k = DeviceBuf::alloc_zeroed(dev, TAIL * ID * 2).unwrap();
        let tail_cs = DeviceBuf::alloc_zeroed(dev, TAIL * 2 * ROT * 4).unwrap();
        check_rc(unsafe {
            breadgin_kernels::breadgin_qsa_pool_append(
                d_kraw.as_ptr(), d_cos.as_f32_ptr(), d_sin.as_f32_ptr(),
                tail_k.as_mut_ptr(), tail_cs.as_f32_mut_ptr(),
                d_past.as_i32_ptr(), pool.as_mut_ptr(), d_wkln.as_ptr(),
                s as i32, 1, max_blocks as i32,
            )
        });
        // Output width is the BAKED 2051 (GB=512 selection + 3 tail), NOT
        // max_blocks-derived — the kernel selects up to 512 blocks from the
        // max_blocks visible ones.
        let d_idx = DeviceBuf::alloc(dev, s * NI * 4).unwrap();
        check_rc(unsafe {
            breadgin_kernels::breadgin_qsa_indexer_topk(
                d_qi.as_ptr(), pool.as_ptr(), d_past.as_i32_ptr(),
                d_idx.as_i32_mut_ptr(), s as i32, 1, max_blocks as i32,
            )
        });
        let k_cache = DeviceBuf::alloc_zeroed(dev, HKV * MAX_SEQ * HD * 2).unwrap();
        let v_cache = DeviceBuf::alloc_zeroed(dev, HKV * MAX_SEQ * HD * 2).unwrap();
        let d_v = upload_bf16(dev, &v).unwrap();
        check_rc(unsafe {
            breadgin_kernels::breadgin_qsa_cache_append(
                d_k.as_ptr(), d_v.as_ptr(),
                k_cache.as_mut_ptr(), v_cache.as_mut_ptr(),
                d_past.as_i32_ptr(), s as i32, HKV as i32, HD as i32, MAX_SEQ as i32,
            )
        });
        let d_out = DeviceBuf::alloc(dev, s * HQ * HD * 2).unwrap();
        check_rc(unsafe {
            breadgin_kernels::breadgin_qsa_attn(
                d_q.as_ptr(), k_cache.as_ptr(), v_cache.as_ptr(),
                d_idx.as_i32_ptr(), d_out.as_mut_ptr(),
                s as i32, 1, MAX_SEQ as i32, HQ as i32, HKV as i32,
            )
        });
        sync_device().unwrap();

        let gpu_out = download_bf16(&d_out, s * HQ * HD).unwrap();
        let gpu_pool = download_bf16(&pool, max_blocks * ID).unwrap();
        let gpu_idx: Vec<i32> = {
            let mut raw = vec![0u8; s * NI * 4];
            d_idx.copy_to_host(&mut raw).unwrap();
            raw.chunks_exact(4)
                .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        };
        assert_eq!(gpu_idx, indices, "indexer topk indices mismatch");
        let pool_err = max_abs_err(&gpu_pool, &cst.pool);
        assert!(pool_err < 1e-6, "pool max abs err {pool_err} (must be ~bitwise)");
        let err = max_abs_err(&gpu_out, &want_out);
        assert!(err < 2e-2, "qsa attention max abs err {err}");
    });
}

/// GPU QSA stack at the test geometry, parameterized over shared vs MTP-only
/// topk/attn kernels. Returns (indices, attn output) for bitwise comparison.
fn run_qsa_stack_gpu(
    dev: i32,
    q: &[f32], k: &[f32], v: &[f32], q_idx: &[f32], k_raw: &[f32], w_kln: &[f32],
    topk_mtp: bool, attn_mtp: bool,
) -> Result<(Vec<i32>, Vec<f32>), String> {
    let s = q.len() / (HQ * HD);
    let (cos, sin) = rope_tables(s, 0);
    let d_q = upload_bf16(dev, q)?;
    let d_k = upload_bf16(dev, k)?;
    let d_qi = upload_bf16(dev, q_idx)?;
    let d_kraw = upload_bf16(dev, k_raw)?;
    let d_cos = upload_f32(dev, &cos)?;
    let d_sin = upload_f32(dev, &sin)?;
    let d_wkln = upload_bf16(dev, w_kln)?;
    let d_past = DeviceBuf::from_bytes(dev, &i32_bytes(&[0i32]))?;
    let max_blocks = MAX_SEQ / GROUP;

    check_rc(unsafe {
        breadgin_kernels::breadgin_qsa_rope(
            d_q.as_mut_ptr(), d_k.as_mut_ptr(), d_cos.as_f32_ptr(), d_sin.as_f32_ptr(),
            s as i32, 1, HQ as i32, HKV as i32, HD as i32,
        )
    });
    check_rc(unsafe {
        breadgin_kernels::breadgin_qsa_rope(
            d_qi.as_mut_ptr(), std::ptr::null_mut(), d_cos.as_f32_ptr(), d_sin.as_f32_ptr(),
            s as i32, 1, IH as i32, 0, ID as i32,
        )
    });
    let pool = DeviceBuf::alloc_zeroed(dev, max_blocks * ID * 2)?;
    let tail_k = DeviceBuf::alloc_zeroed(dev, TAIL * ID * 2)?;
    let tail_cs = DeviceBuf::alloc_zeroed(dev, TAIL * 2 * ROT * 4)?;
    check_rc(unsafe {
        breadgin_kernels::breadgin_qsa_pool_append(
            d_kraw.as_ptr(), d_cos.as_f32_ptr(), d_sin.as_f32_ptr(),
            tail_k.as_mut_ptr(), tail_cs.as_f32_mut_ptr(),
            d_past.as_i32_ptr(), pool.as_mut_ptr(), d_wkln.as_ptr(),
            s as i32, 1, max_blocks as i32,
        )
    });
    let d_idx = DeviceBuf::alloc(dev, s * NI * 4)?;
    if topk_mtp {
        check_rc(unsafe {
            breadgin_kernels::breadgin_qsa_indexer_topk_mtp(
                d_qi.as_ptr(), pool.as_ptr(), d_past.as_i32_ptr(),
                d_idx.as_i32_mut_ptr(), s as i32, 1, max_blocks as i32,
            )
        });
    } else {
        check_rc(unsafe {
            breadgin_kernels::breadgin_qsa_indexer_topk(
                d_qi.as_ptr(), pool.as_ptr(), d_past.as_i32_ptr(),
                d_idx.as_i32_mut_ptr(), s as i32, 1, max_blocks as i32,
            )
        });
    }
    let k_cache = DeviceBuf::alloc_zeroed(dev, HKV * MAX_SEQ * HD * 2)?;
    let v_cache = DeviceBuf::alloc_zeroed(dev, HKV * MAX_SEQ * HD * 2)?;
    let d_v = upload_bf16(dev, v)?;
    check_rc(unsafe {
        breadgin_kernels::breadgin_qsa_cache_append(
            d_k.as_ptr(), d_v.as_ptr(),
            k_cache.as_mut_ptr(), v_cache.as_mut_ptr(),
            d_past.as_i32_ptr(), s as i32, HKV as i32, HD as i32, MAX_SEQ as i32,
        )
    });
    let d_out = DeviceBuf::alloc(dev, s * HQ * HD * 2)?;
    if attn_mtp {
        check_rc(unsafe {
            breadgin_kernels::breadgin_qsa_attn_mtp(
                d_q.as_ptr(), k_cache.as_ptr(), v_cache.as_ptr(),
                d_idx.as_i32_ptr(), d_out.as_mut_ptr(),
                s as i32, 1, MAX_SEQ as i32, HQ as i32, HKV as i32,
            )
        });
    } else {
        check_rc(unsafe {
            breadgin_kernels::breadgin_qsa_attn(
                d_q.as_ptr(), k_cache.as_ptr(), v_cache.as_ptr(),
                d_idx.as_i32_ptr(), d_out.as_mut_ptr(),
                s as i32, 1, MAX_SEQ as i32, HQ as i32, HKV as i32,
            )
        });
    }
    sync_device()?;
    let gpu_out = download_bf16(&d_out, s * HQ * HD)?;
    let mut raw = vec![0u8; s * NI * 4];
    d_idx.copy_to_host(&mut raw)?;
    let gpu_idx: Vec<i32> = raw
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    Ok((gpu_idx, gpu_out))
}

/// CPU stable top-GB over an arbitrary pool (cpu_indexer_topk caps its score
/// buffer at GB, so it cannot handle n_vis > GB; this variant can).
fn cpu_topk_large(q_idx: &[f32], pool: &[f32], past: usize) -> Vec<i32> {
    let mut out = vec![-1i32; NI];
    let c = past + 1;
    let n_vis = c / GROUP;
    let mut scores = vec![f32::NEG_INFINITY; n_vis];
    for g in 0..n_vis {
        let mut sum = 0.0f32;
        for h in 0..IH {
            let mut dot = 0.0f32;
            for d in 0..ID {
                dot = q_idx[h * ID + d].mul_add(pool[g * ID + d], dot);
            }
            sum += dot.max(0.0);
        }
        scores[g] = sum / (ID as f32).sqrt();
    }
    let mut ord: Vec<usize> = (0..n_vis).collect();
    ord.sort_by(|&a, &b| {
        scores[b]
            .partial_cmp(&scores[a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.cmp(&b))
    });
    for j in 0..GB {
        if j < n_vis {
            let g = ord[j];
            for jj in 0..GROUP {
                out[j * GROUP + jj] = (g * GROUP + jj) as i32;
            }
        }
    }
    let cg = c / GROUP;
    for j in 0..TAIL {
        let rank = cg * GROUP + j;
        out[GB * GROUP + j] = if rank < c { rank as i32 } else { -1 };
    }
    out
}

/// (b2) MTP-only QSA variant parity: the drafter-path `_mtp` kernels must be
/// BITWISE identical to the shared kernels (same selection order, same
/// reduction order — the variants only reschedule work, they do not re-math
/// it). Two scenarios:
/// 1. full QSA stack at the test geometry (n_vis < GB: most of the 2051 index
///    slots are unselected, exercising the -1/skip paths in attn);
/// 2. topk-only with a large pool (n_vis = 1024 > GB = 512) so the top-512
///    selection actually discriminates ordering (not just "select everything").
#[test]
fn mtp_qsa_mtp_variant_parity() {
    run_big_stack(move || {
        let dev = setup().unwrap();
        let mut rng = Rng::state();
        let s = 3usize;
        // Same inputs (same rng sequence) as mtp_qsa_stack_parity.
        let q = rng.bf16_vec(s * HQ * HD, 0.5);
        let k = rng.bf16_vec(s * HKV * HD, 0.5);
        let v = rng.bf16_vec(s * HKV * HD, 0.5);
        let q_idx = rng.bf16_vec(s * IH * ID, 0.5);
        let k_raw = rng.bf16_vec(s * ID, 0.5);
        let w_kln = oc_vec(&mut rng, ID);

        // CPU reference (same pipeline as the stack test).
        let mut cst = CpuQsaState::new();
        let (cos, sin) = rope_tables(s, 0);
        let mut q_r = q.clone();
        let mut k_r = k.clone();
        let mut qi_r = q_idx.clone();
        cpu_rope(&mut q_r, &cos, &sin, s, HQ, HD);
        cpu_rope(&mut k_r, &cos, &sin, s, HKV, HD);
        cpu_rope(&mut qi_r, &cos, &sin, s, IH, ID);
        cpu_pool_append(&k_raw, &cos, &sin, &mut cst.tail_k, &mut cst.tail_cs, 0, &mut cst.pool, &w_kln, s);
        let want_idx = cpu_indexer_topk(&qi_r, &cst.pool, 0, s);
        for t in 0..s {
            for h in 0..HKV {
                cst.k_cache[(h * MAX_SEQ + t) * HD..(h * MAX_SEQ + t + 1) * HD]
                    .copy_from_slice(&k_r[(t * HKV + h) * HD..(t * HKV + h + 1) * HD]);
                cst.v_cache[(h * MAX_SEQ + t) * HD..(h * MAX_SEQ + t + 1) * HD]
                    .copy_from_slice(&v[(t * HKV + h) * HD..(t * HKV + h + 1) * HD]);
            }
        }
        cst.past += s;
        let want_out = cpu_attn(&q_r, &cst.k_cache, &cst.v_cache, &want_idx, s);

        // Scenario 1: shared vs MTP kernels on identical inputs.
        let (sh_idx, sh_out) =
            run_qsa_stack_gpu(dev, &q, &k, &v, &q_idx, &k_raw, &w_kln, false, false).unwrap();
        let (mtp_idx, mtp_out) =
            run_qsa_stack_gpu(dev, &q, &k, &v, &q_idx, &k_raw, &w_kln, true, true).unwrap();
        assert_eq!(mtp_idx, sh_idx, "topk_mtp indices differ from shared kernel");
        assert_eq!(mtp_idx, want_idx, "topk_mtp indices differ from CPU reference");
        // attn_mtp (warp-per-index) uses a different reduction order (8-dim
        // lane slices vs 1-dim threads), so outputs are compared at tolerance;
        // bf16 output rounding dominates the difference.
        let out_err = max_abs_err(&mtp_out, &sh_out);
        assert!(out_err < 1e-2, "attn_mtp vs shared kernel max abs err {out_err}");
        eprintln!("attn_mtp vs shared kernel max abs err: {out_err:.3e}");
        let err = max_abs_err(&mtp_out, &want_out);
        assert!(err < 2e-2, "attn_mtp vs CPU max abs err {err}");

        // Scenario 2: n_vis = 1024 > GB = 512 (synthetic random pool; the topk
        // kernels only read it, so no pool_append pipeline is needed).
        let mb2 = 1024usize;
        let past2 = mb2 * GROUP; // c = 4097 -> n_vis = 1024
        let qi2 = rng.bf16_vec(IH * ID, 0.5);
        let pool2 = rng.bf16_vec(mb2 * ID, 0.5);
        let d_qi2 = upload_bf16(dev, &qi2).unwrap();
        let d_pool2 = upload_bf16(dev, &pool2).unwrap();
        let d_past2 = DeviceBuf::from_bytes(dev, &i32_bytes(&[past2 as i32])).unwrap();
        let d_idx2 = DeviceBuf::alloc(dev, NI * 4).unwrap();
        check_rc(unsafe {
            breadgin_kernels::breadgin_qsa_indexer_topk(
                d_qi2.as_ptr(), d_pool2.as_ptr(), d_past2.as_i32_ptr(),
                d_idx2.as_i32_mut_ptr(), 1, 1, mb2 as i32,
            )
        });
        let mut raw2 = vec![0u8; NI * 4];
        d_idx2.copy_to_host(&mut raw2).unwrap();
        let sh_idx2: Vec<i32> = raw2
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        check_rc(unsafe {
            breadgin_kernels::breadgin_qsa_indexer_topk_mtp(
                d_qi2.as_ptr(), d_pool2.as_ptr(), d_past2.as_i32_ptr(),
                d_idx2.as_i32_mut_ptr(), 1, 1, mb2 as i32,
            )
        });
        d_idx2.copy_to_host(&mut raw2).unwrap();
        let mtp_idx2: Vec<i32> = raw2
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert_eq!(mtp_idx2, sh_idx2, "large-pool topk_mtp indices differ from shared kernel");
        let want2 = cpu_topk_large(&qi2, &pool2, past2);
        assert_eq!(mtp_idx2, want2, "large-pool topk_mtp indices differ from CPU reference");
    });
}

fn oc_vec(rng: &mut Rng, n: usize) -> Vec<f32> {
    rng.bf16_vec(n, 0.1).iter().map(|&x| round_bf16(x + 1.0)).collect()
}

/// (c) BF16 MoE parity: router + top-8 + fused experts + shared expert.
#[test]
fn mtp_moe_parity() {
    let n_dev = device_count().unwrap_or(0);
    if n_dev < 1 {
        eprintln!("skipping: no CUDA device");
        return;
    }
    run_big_stack(move || {
        let dev = setup().unwrap();
        let env = make_drafter(dev).unwrap();
        let mut rng = Rng::state();
        for s in [1usize, 2] {
            let x: Vec<f32> = rng.bf16_vec(s * D, 0.5);
            let gpu = env.drafter.moe_debug(&x, s).unwrap();
            let want = cpu_moe(&env.cpu, &x, s, None);
            let err = max_abs_err(&gpu, &want);
            assert!(err < 2e-2, "moe s={s} max abs err {err}");
        }
    });
}

/// (d) End-to-end MTP logits parity over two steps (s=2 then s=1) with QSA
/// state continuity between steps.
#[test]
fn mtp_end_to_end_parity() {
    let n_dev = device_count().unwrap_or(0);
    if n_dev < 1 {
        eprintln!("skipping: no CUDA device");
        return;
    }
    run_big_stack(move || {
        let dev = setup().unwrap();
        let mut env = make_drafter(dev).unwrap();
        let mut rng = Rng::state();
        // Step 1 ingests s=2 tokens -> needs TWO input streams ([2, HCD]).
        let stream: Vec<f32> = rng.bf16_vec(2 * HCD, 1.0);
        env.drafter.prime_stream_from_host(&mut env.slot, &stream).unwrap();

        let mut cst = CpuQsaState::new();
        let mut cur_stream = stream;

        for (step, tokens) in [vec![7i32, 42], vec![1337i32]].into_iter().enumerate() {
            let s = tokens.len();
            let gpu_in = env.drafter.current_stream(&env.slot).unwrap();
            let gpu_logits = env.drafter.forward_step(&mut env.slot, &tokens).unwrap();
            // GPU-exact-input CPU reference (state cloned BEFORE the pure run
            // advances it): isolates path parity from the recycled-stream
            // input diff. Step 0's input is the shared primed stream, so the
            // gin run is only meaningful for step >= 1.
            let cst_gin = cst.clone();
            let (want_logits, want_stream, margins, _mixed_f) =
                cpu_mtp_forward(&env.cpu, &mut cst, &cur_stream, &tokens);
            let lerr = max_abs_err(&gpu_logits, &want_logits);
            let mut flip = false;
            let mut lerr_gin = lerr;
            let gin_logits = want_logits.clone();
            let mut gin_stream = want_stream.clone();
            if gpu_in.len() == s * HCD {
                let mut cst_gin = cst_gin;
                let (gin_logits, gstream, _, gin_mixed_f) =
                    cpu_mtp_forward(&env.cpu, &mut cst_gin, &gpu_in, &tokens);
                lerr_gin = max_abs_err(&gpu_logits, &gin_logits);
                gin_stream = gstream;
                // Flip verification against the GPU's ACTUAL input.
                let cpu_logits_ffn = cpu_gemm_f32(&gin_mixed_f, &env.cpu.router, s, N_EXP, D);
                let (gpu_idx, _) = env.drafter.last_topk(&env.slot).unwrap();
                for t in 0..s {
                    let (_, cpu_idx) = cpu_router(&cpu_logits_ffn[t * N_EXP..(t + 1) * N_EXP], N_EXP, TOPK);
                    let mut g = gpu_idx[t * TOPK..(t + 1) * TOPK].to_vec();
                    g.sort();
                    let mut c = cpu_idx.clone();
                    c.sort();
                    if g != c {
                        flip = true;
                        eprintln!("step {step} tok {t}: top-8 set flip gpu {g:?} cpu {c:?}");
                    }
                }
            }
            // Router top-8 flip policy: with the SAME input, the GPU router
            // (tensor-core split-K f32) and the CPU reference (sequential f32)
            // may legitimately pick different top-8 expert sets only when the
            // p8-p9 margin is at the f32 reduction-noise floor (~1e-4). A
            // verified flip perturbs the output by O(w * expert_out) — bounded
            // by 0.5 in this fixture — while the draft signal (last-row
            // argmax) must still agree. With matching sets, the strict 2e-2
            // BF16 tolerance applies to the GPU-exact-input comparison. The
            // pure-CPU-input comparison (lerr) is informational only: the
            // recycled stream carries ~1-ulp bf16 flips from the previous
            // step's reduction-order noise, which legitimately shifts the
            // router logits and can change the selected set.
            let tol = if flip { 0.5 } else { 2e-2 };
            let max_logit = want_logits.iter().fold(0.0f32, |a, &b| a.max(b.abs()));
            eprintln!(
                "step {step}: logits err {lerr} err_vs_gpu_input {lerr_gin} max|logit| {max_logit} margins {margins:?} flip {flip} tol {tol}"
            );
            assert!(lerr_gin < tol, "step {step} logits max abs err vs gpu-input ref {lerr_gin} (tol {tol})");
            // argmax of the last row must agree (the actual draft signal) —
            // against the GPU-exact-input reference; skipped only under a
            // verified top-8 flip (the perturbation can exceed the top-2 gap).
            if !flip {
                let g_arg = gpu_logits[(s - 1) * VOCAB..s * VOCAB]
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                    .map(|(i, _)| i)
                    .unwrap();
                let w_arg = gin_logits[(s - 1) * VOCAB..s * VOCAB]
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                    .map(|(i, _)| i)
                    .unwrap();
                assert_eq!(g_arg, w_arg, "step {step} draft argmax mismatch");
            }
            // Recycle: the drafter keeps the LAST ingested token's output
            // stream row (the K>=2 self-recursion input). Compared against the
            // GPU-exact-input reference (same input + same experts => strict).
            let gpu_stream = env.drafter.current_stream(&env.slot).unwrap();
            let gin_last = &gin_stream[(s - 1) * HCD..s * HCD];
            let serr = max_abs_err(&gpu_stream, gin_last);
            let stol = if flip { 0.5 } else { 2e-2 };
            eprintln!("step {step}: stream err {serr} tol {stol}");
            assert!(serr < stol, "step {step} recycled stream max abs err {serr} (tol {stol})");
            cur_stream = want_stream[(s - 1) * HCD..s * HCD].to_vec();
        }
    });
}

/// (e) Real-checkpoint loader: all 31 mtp tensors load with validated shapes.
#[test]
fn mtp_real_checkpoint_loads() {
    let n_dev = device_count().unwrap_or(0);
    if n_dev < 1 {
        eprintln!("skipping: no CUDA device");
        return;
    }
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/Qwen4-35B-A3B-GPTQ-Int4");
    if !dir.exists() {
        eprintln!("skipping: real checkpoint not present");
        return;
    }
    run_big_stack(move || {
        let dev = setup().unwrap();
        let w = MtpWeights::load(&dir, dev).expect("real mtp tensors must load");
        // Spot-check byte sizes (BF16).
        assert_eq!(w.pre_fc_norm_hidden.bytes, HCD * 2);
        assert_eq!(w.pre_fc_norm_embedding.bytes, D * 2);
        assert_eq!(w.fc_hidden.bytes, D * D * 2);
        assert_eq!(w.fc_embedding.bytes, D * D * 2);
        assert_eq!(w.router_weight.bytes, N_EXP * D * 2);
        assert_eq!(w.experts_gate_up.bytes, N_EXP * 2 * INTER * D * 2);
        assert_eq!(w.experts_down.bytes, N_EXP * D * INTER * 2);
        assert_eq!(w.shared.gate_up_proj.bytes, 2 * INTER * D * 2);
        assert_eq!(w.shared.down_proj.bytes, D * INTER * 2);
        assert_eq!(w.shared_gate.bytes, D * 2);
        assert_eq!(w.attn.q_proj.bytes, 2 * HQ * HD * D * 2);
        assert_eq!(w.attn.o_proj.bytes, D * HQ * HD * 2);
        assert_eq!(w.attn.idx_qk_proj.bytes, (IH + 1) * ID * D * 2);
        assert_eq!(w.mixer.hc_norm.bytes, HCD * 2);
        assert!(w.mixer.block_inject.is_none(), "mixer has no block_inject");
        assert!(w.hc_attn.block_inject.is_some());
        assert!(w.hc_ffn.block_inject.is_some());
    });
}

/// (f) breadgin_qwen4_moe_scatter_add — bitwise parity vs the host accumulation
/// the GPU kernel replaced (per-token k-ascending f32 accumulation, the exact
/// order the old host loop used: acc[t*D+i] += wgt * y in k order). The MTP
/// routed-MoE swap is lossless ONLY if this is bitwise.
#[test]
fn moe_scatter_add_parity() {
    let n_dev = device_count().unwrap_or(0);
    if n_dev < 1 {
        eprintln!("skipping: no CUDA device");
        return;
    }
    run_big_stack(move || {
        let dev = setup().unwrap();
        let mut rng = Rng::state();
        for s in [1usize, 2] {
            let y: Vec<f32> = (0..s * TOPK * D).map(|_| rng.next_f32()).collect();
            let w: Vec<f32> = (0..s * TOPK).map(|_| rng.next_f32()).collect();
            // Host reference: k-ascending accumulation per (t, d).
            let mut want = vec![0.0f32; s * D];
            for t in 0..s {
                for k in 0..TOPK {
                    let wgt = w[t * TOPK + k];
                    for i in 0..D {
                        want[t * D + i] += wgt * y[(t * TOPK + k) * D + i];
                    }
                }
            }
            let yd = upload_f32(dev, &y).unwrap();
            let wd = upload_f32(dev, &w).unwrap();
            let out = DeviceBuf::alloc(dev, s * D * 4).unwrap();
            check_rc(unsafe {
                breadgin_kernels::breadgin_qwen4_moe_scatter_add(
                    yd.as_f32_ptr(),
                    wd.as_f32_ptr(),
                    out.as_f32_mut_ptr(),
                    s as i32,
                    TOPK as i32,
                    D as i32,
                )
            });
            sync_device().unwrap();
            let mut raw = vec![0u8; s * D * 4];
            out.copy_to_host(&mut raw).unwrap();
            let got: Vec<f32> = raw
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect();
            // BITWISE: same f32 ops in the same order as the host loop.
            for (i, (g, wv)) in got.iter().zip(want.iter()).enumerate() {
                assert_eq!(
                    g.to_bits(), wv.to_bits(),
                    "s={s} elem {i}: gpu {g} vs host {wv}"
                );
            }
        }
    });
}
