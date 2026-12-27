//! Qwen4 QSA (Qwen-Sparse-Attention) kernel parity gates + microbench.
//!
//! CPU reference implements the transformers math EXACTLY as documented in
//! notes/qwen4/QSA_MATH.md (extracted from notes/qwen4/modeling_qwen4_moe.py
//! + the checkpoint config.json) in plain f32 with bf16 rounding at storage
//! boundaries. All storage is bf16 (rounded); all math is f32.
//!
//! Layouts: q [B,S,16,256] bf16, k/v [B,S,2,256] bf16, k/v caches
//! [B,2,max_seq,256] bf16, indexer q [B,S,4,128] bf16, raw indexer keys
//! [B,S,128] bf16, pool [B,max_blocks,128] bf16, tail_k [B,3,128] bf16,
//! tail_cs [B,3,128] f32 (cos||sin), indices [B,S,2051] i32.
//!
//! Note: q_norm/k_norm (RMSNorm 256) and indexer q_layernorm (RMSNorm 128)
//! are plain per-head RMSNorms applied BEFORE rope; the parity tests apply
//! them on CPU for both paths (they are standard norm kernels, not part of
//! the required QSA kernel set).

use breadgin_engine::safetensors::{bf16_bytes_to_f32_vec, f32_slice_to_bf16_bytes, round_bf16};
use breadgin_kernels::{device_count, set_device, sync_device, DeviceBuf};

const HQ: usize = 16; // attention query heads
const HKV: usize = 2; // attention kv heads
const D: usize = 256; // attention head dim
const R: usize = 64; // rotary dim (partial_rotary_factor 0.25 * 256)
const THETA: f32 = 1e7;
const HIQ: usize = 4; // indexer query heads
const DI: usize = 128; // indexer head dim (checkpoint config)
const GROUP: usize = 4; // indexer compress ratio
const GB: usize = 512; // block budget (2048 tokens / 4)
const TAIL: usize = 3;
const NI: usize = GB * GROUP + TAIL; // 2051 indices per query

// ---------------------------------------------------------------------------
// Deterministic random helpers (same LCG family as the GDN gates)
// ---------------------------------------------------------------------------

struct Rng {
    state: u64,
}
impl Rng {
    fn next_f32(&mut self) -> f32 {
        self.state = self.state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.state >> 33) as f32) / (u32::MAX as f32 / 2.0) - 1.0
    }
    fn bf16_vec(&mut self, len: usize, scale: f32) -> Vec<f32> {
        (0..len).map(|_| round_bf16(self.next_f32() * scale)).collect()
    }
    fn state() -> Self {
        Rng { state: 0x9E3779B97F4A7C15 }
    }
}

// ---------------------------------------------------------------------------
// CPU reference (transformers math, f32 math / bf16 storage)
// ---------------------------------------------------------------------------

fn cpu_rmsnorm(x: &[f32], w: &[f32], n: usize) -> Vec<f32> {
    let var: f32 = x.iter().map(|v| v * v).sum::<f32>() / n as f32;
    let inv = 1.0 / (var + 1e-6).sqrt();
    (0..n).map(|d| round_bf16(x[d] * inv * (1.0 + w[d]))).collect()
}

/// cos/sin tables [S, 64] f32, duplicated halves (transformers layout).
/// Standard 1-D RoPE positions (M-RoPE grids identical for text — see
/// QSA_MATH.md §2).
fn rope_tables(s: usize, past: usize) -> (Vec<f32>, Vec<f32>) {
    let inv_freq: Vec<f32> = (0..R / 2)
        .map(|i| THETA.powf(-((2 * i) as f32) / R as f32))
        .collect();
    let mut cos = vec![0.0f32; s * R];
    let mut sin = vec![0.0f32; s * R];
    for t in 0..s {
        let pos = (past + t) as f32;
        for i in 0..R {
            let a = pos * inv_freq[i % (R / 2)];
            cos[t * R + i] = a.cos();
            sin[t * R + i] = a.sin();
        }
    }
    (cos, sin)
}

/// Partial half-split rope on first R dims of every head. x: [S, H, D].
/// NOTE: uses fma (mul_add) to match the CUDA kernel's fmaf contraction
/// exactly — plain mul+add differs by 1 fp32 ulp and flips bf16 rounding,
/// which reorders near-tied top-k blocks.
fn cpu_rope(x: &mut [f32], cos: &[f32], sin: &[f32], s: usize, heads: usize, dim: usize) {
    for t in 0..s {
        for h in 0..heads {
            let base = (t * heads + h) * dim;
            let mut head = vec![0.0f32; dim];
            head.copy_from_slice(&x[base..base + dim]);
            for i in 0..R {
                let partner = if i < R / 2 { i + R / 2 } else { i - R / 2 };
                let rot = if i < R / 2 { -head[partner] } else { head[partner] };
                x[base + i] = round_bf16(head[i].mul_add(cos[t * R + i], rot * sin[t * R + i]));
            }
        }
    }
}

/// Pool append (QSA_MATH.md §3.4-3.5): append raw indexer keys, emit pooled
/// keys for newly complete blocks (mean -> RMSNorm(128) -> group-start rope),
/// rotate the tail. Returns new pool entries; tail updated in place.
/// tail_k: [3,128] bf16 vals; tail_cs: [3,128] f32 (cos||sin).
#[allow(clippy::too_many_arguments)]
fn cpu_pool_append(
    k_raw: &[f32], cos: &[f32], sin: &[f32],
    tail_k: &mut [f32], tail_cs: &mut [f32],
    past: usize, pool: &mut [f32], w: &[f32],
    s: usize, max_blocks: usize,
) {
    let total = past + s;
    let n_new = total / GROUP - past / GROUP;
    for g_new in 0..n_new {
        let g_abs = past / GROUP + g_new;
        let base_rank = g_abs * GROUP;
        let mut mean = vec![0.0f32; DI];
        for j in 0..GROUP {
            let rank = base_rank + j;
            let src: &[f32] = if rank < past {
                let slot = rank - (past / GROUP) * GROUP;
                &tail_k[slot * DI..(slot + 1) * DI]
            } else {
                &k_raw[(rank - past) * DI..(rank - past + 1) * DI]
            };
            for d in 0..DI {
                mean[d] += src[d];
            }
        }
        for v in mean.iter_mut() {
            *v /= GROUP as f32;
        }
        // RMSNorm(128) replicating the kernel's EXACT reduction order:
        // per-dim square -> 32-lane shfl_down tree within each warp ->
        // 4 warp partials summed in order. Bitwise equality with the GPU
        // is required so top-k near-ties resolve identically.
        let sq: Vec<f32> = (0..DI).map(|d| mean[d] * mean[d]).collect();
        let mut warp_sums = [0.0f32; 4];
        for w in 0..4 {
            let mut lane = [0.0f32; 32];
            for l in 0..32 {
                lane[l] = sq[w * 32 + l];
            }
            let mut off = 16;
            while off > 0 {
                for l in 0..off {
                    lane[l] += lane[l + off];
                }
                off >>= 1;
            }
            warp_sums[w] = lane[0];
        }
        let total = ((warp_sums[0] + warp_sums[1]) + warp_sums[2]) + warp_sums[3];
        let inv = 1.0f32 / (total / DI as f32 + 1e-6f32).sqrt();
        // normed kept in fp32 (kernel rounds to bf16 once, below — matching
        // the transformers storage boundary at the pool write).
        let normed: Vec<f32> = (0..DI).map(|d| mean[d] * inv * (1.0 + w[d])).collect();
        // group-start rope (first R dims); group start may live in the tail
        let (gcos, gsin): (&[f32], &[f32]) = if base_rank < past {
            let slot = base_rank - (past / GROUP) * GROUP;
            (
                &tail_cs[slot * 2 * R..slot * 2 * R + R],
                &tail_cs[slot * 2 * R + R..(slot + 1) * 2 * R],
            )
        } else {
            let t = base_rank - past;
            (&cos[t * R..(t + 1) * R], &sin[t * R..(t + 1) * R])
        };
        let mut roped = normed.clone();
        for i in 0..R {
            let partner = if i < R / 2 { i + R / 2 } else { i - R / 2 };
            let rot = if i < R / 2 { -normed[partner] } else { normed[partner] };
            roped[i] = normed[i].mul_add(gcos[i], rot * gsin[i]);
        }
        // single bf16 rounding at the pool storage boundary (kernel:
        // __float2bfloat16 at the pool write)
        for v in roped.iter_mut() {
            *v = round_bf16(*v);
        }
        pool[g_abs * DI..(g_abs + 1) * DI].copy_from_slice(&roped);
        let _ = max_blocks;
    }
    // tail update: ranks total/GROUP*4 .. total-1. A rank < past persists
    // from the old tail (provably the same slot: identity mapping, see
    // QSA_MATH.md §3.4).
    let cg = total / GROUP;
    for slot in 0..TAIL {
        let rank = cg * GROUP + slot;
        if rank < past {
            // keep old tail slot (identity)
        } else if rank < total {
            let t = rank - past;
            tail_k[slot * DI..(slot + 1) * DI].copy_from_slice(&k_raw[t * DI..(t + 1) * DI]);
            tail_cs[slot * (2 * R)..slot * (2 * R) + R]
                .copy_from_slice(&cos[t * R..(t + 1) * R]);
            tail_cs[slot * (2 * R) + R..(slot + 1) * (2 * R)]
                .copy_from_slice(&sin[t * R..(t + 1) * R]);
        } else {
            for v in tail_k[slot * DI..(slot + 1) * DI].iter_mut() {
                *v = 0.0;
            }
            for v in tail_cs[slot * (2 * R)..(slot + 1) * (2 * R)].iter_mut() {
                *v = 0.0;
            }
        }
    }
}

/// Indexer scores + stable top-512 block selection (QSA_MATH.md §3.6-3.7).
/// Returns indices [S, 2051] i32 (-1 = unselected).
fn cpu_indexer_topk(
    q_idx: &[f32], pool: &[f32], past: usize, s: usize, max_blocks: usize,
) -> Vec<i32> {
    let mut out = vec![-1i32; s * NI];
    for t in 0..s {
        let c = past + t + 1;
        let n_vis = c / GROUP;
        let mut scores = vec![f32::NEG_INFINITY; max_blocks];
        for g in 0..n_vis {
            let mut sum = 0.0f32;
            for h in 0..HIQ {
                let mut dot = 0.0f32;
                for d in 0..DI {
                    // fma to match the kernel's contracted a*b+c
                    dot = q_idx[(t * HIQ + h) * DI + d].mul_add(pool[g * DI + d], dot);
                }
                sum += dot.max(0.0); // relu per head
            }
            scores[g] = sum / (DI as f32).sqrt();
        }
        // stable descending: ties -> lower block index first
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

/// Sparse attention over selected indices (QSA_MATH.md §1). q: [S,HQ,D],
/// caches [2,max_seq,D], indices [S,NI]. Returns out [S,HQ,D].
fn cpu_attn(
    q: &[f32], k_cache: &[f32], v_cache: &[f32], indices: &[i32],
    s: usize, max_seq: usize,
) -> Vec<f32> {
    let scale = 1.0 / (D as f32).sqrt();
    let mut out = vec![0.0f32; s * HQ * D];
    for t in 0..s {
        for h in 0..HQ {
            let kv = h / (HQ / HKV);
            let qh = &q[(t * HQ + h) * D..(t * HQ + h + 1) * D];
            let idx = &indices[t * NI..(t + 1) * NI];
            let mut scores = vec![f32::NEG_INFINITY; NI];
            let mut m = f32::NEG_INFINITY;
            for (j, &g) in idx.iter().enumerate() {
                if g >= 0 {
                    let kp = &k_cache[(kv * max_seq + g as usize) * D..(kv * max_seq + g as usize + 1) * D];
                    let mut dot = 0.0f32;
                    for d in 0..D {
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
            for d in 0..D {
                let mut acc = 0.0f32;
                for j in 0..NI {
                    if ws[j] > 0.0f32 {
                        let g = idx[j] as usize;
                        let vp = &v_cache[(kv * max_seq + g) * D..(kv * max_seq + g + 1) * D];
                        // softmax normalizes in fp32, THEN rounds to bf16
                        acc += round_bf16(ws[j] / sum) * vp[d];
                    }
                }
                out[(t * HQ + h) * D + d] = round_bf16(acc);
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// GPU helpers
// ---------------------------------------------------------------------------

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|f| f.to_le_bytes()).collect()
}

fn bytes_to_f32(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn i32_bytes(v: &[i32]) -> Vec<u8> {
    v.iter().flat_map(|f| f.to_le_bytes()).collect()
}

fn bytes_to_i32(b: &[u8]) -> Vec<i32> {
    b.chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn upload_bf16(dev: i32, v: &[f32]) -> Result<DeviceBuf, String> {
    DeviceBuf::from_bytes(dev, &f32_slice_to_bf16_bytes(v))
}

fn upload_f32(dev: i32, v: &[f32]) -> Result<DeviceBuf, String> {
    DeviceBuf::from_bytes(dev, &f32_bytes(v))
}

fn upload_i32(dev: i32, v: &[i32]) -> Result<DeviceBuf, String> {
    DeviceBuf::from_bytes(dev, &i32_bytes(v))
}

fn download_bf16(buf: &DeviceBuf, n: usize) -> Result<Vec<f32>, String> {
    let mut raw = vec![0u8; n * 2];
    buf.copy_to_host(&mut raw)?;
    Ok(bf16_bytes_to_f32_vec(&raw))
}

fn download_f32(buf: &DeviceBuf, n: usize) -> Result<Vec<f32>, String> {
    let mut raw = vec![0u8; n * 4];
    buf.copy_to_host(&mut raw)?;
    Ok(bytes_to_f32(&raw))
}

fn download_i32(buf: &DeviceBuf, n: usize) -> Result<Vec<i32>, String> {
    let mut raw = vec![0u8; n * 4];
    buf.copy_to_host(&mut raw)?;
    Ok(bytes_to_i32(&raw))
}

fn max_abs_err(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| ((*x as f64) - (*y as f64)).abs())
        .fold(0.0f64, f64::max)
}

fn check_rc(rc: i32) {
    assert_eq!(rc, 0, "kernel launch failed: rc={rc}");
}

fn setup() -> Result<i32, String> {
    let n = device_count()?;
    if n < 1 {
        eprintln!("skipping: no CUDA device");
        std::process::exit(0);
    }
    let dev = 0;
    set_device(dev)?;
    Ok(dev)
}

fn run_big_stack<F: FnOnce() + Send + 'static>(f: F) {
    std::thread::Builder::new()
        .stack_size(256 * 1024 * 1024)
        .spawn(f)
        .expect("spawn")
        .join()
        .expect("join");
}

// ---------------------------------------------------------------------------
// Shared pipeline fixtures
// ---------------------------------------------------------------------------

struct LayerState {
    k_cache: Vec<f32>,   // [2, max_seq, D] bf16 vals (roped keys)
    v_cache: Vec<f32>,   // [2, max_seq, D] bf16 vals
    pool: Vec<f32>,      // [max_blocks, DI] bf16 vals
    tail_k: Vec<f32>,    // [3, DI] bf16 vals
    tail_cs: Vec<f32>,   // [3, 128] f32 (cos||sin)
    past: usize,
}

const MAX_SEQ: usize = 8192;
const MAX_BLOCKS: usize = MAX_SEQ / GROUP; // 2048

/// Generate a random chunk: attention q/k/v (pre-norm), indexer q (pre-norm),
/// raw indexer keys, norm weights. Norms are applied here (CPU) for both paths.
struct Chunk {
    q: Vec<f32>,      // [S, HQ, D] normed (pre-rope)
    k: Vec<f32>,      // [S, HKV, D] normed (pre-rope)
    v: Vec<f32>,      // [S, HKV, D]
    q_idx: Vec<f32>,  // [S, HIQ, DI] normed (pre-rope)
    k_raw: Vec<f32>,  // [S, DI] raw indexer keys (no norm)
    w_qn: Vec<f32>,   // [D]
    w_kn: Vec<f32>,   // [D]
    w_qln: Vec<f32>,  // [DI] indexer q layernorm
    w_kln: Vec<f32>,  // [DI] indexer k layernorm (pool norm)
}

fn make_chunk(rng: &mut Rng, s: usize) -> Chunk {
    let q = rng.bf16_vec(s * HQ * D, 0.5);
    let k = rng.bf16_vec(s * HKV * D, 0.5);
    let v = rng.bf16_vec(s * HKV * D, 0.5);
    let q_idx_raw = rng.bf16_vec(s * HIQ * DI, 0.5);
    let k_raw = rng.bf16_vec(s * DI, 0.5);
    let w_qn: Vec<f32> = rng.bf16_vec(D, 1.0).iter().map(|&x| round_bf16(x + 1.0)).collect();
    let w_kn: Vec<f32> = rng.bf16_vec(D, 1.0).iter().map(|&x| round_bf16(x + 1.0)).collect();
    let w_qln: Vec<f32> = rng.bf16_vec(DI, 1.0).iter().map(|&x| round_bf16(x + 1.0)).collect();
    let w_kln: Vec<f32> = rng.bf16_vec(DI, 1.0).iter().map(|&x| round_bf16(x + 1.0)).collect();
    // apply per-head norms (CPU, both paths): q_norm/k_norm on attention
    // q/k, q_layernorm on indexer q. k_raw stays raw (normed only at pool
    // compression time).
    let mut q_n = vec![0.0f32; s * HQ * D];
    for t in 0..s {
        for h in 0..HQ {
            let base = (t * HQ + h) * D;
            let n = cpu_rmsnorm(&q[base..base + D], &w_qn, D);
            q_n[base..base + D].copy_from_slice(&n);
        }
    }
    let mut k_n = vec![0.0f32; s * HKV * D];
    for t in 0..s {
        for h in 0..HKV {
            let base = (t * HKV + h) * D;
            let n = cpu_rmsnorm(&k[base..base + D], &w_kn, D);
            k_n[base..base + D].copy_from_slice(&n);
        }
    }
    let mut qi_n = vec![0.0f32; s * HIQ * DI];
    for t in 0..s {
        for h in 0..HIQ {
            let base = (t * HIQ + h) * DI;
            let n = cpu_rmsnorm(&q_idx_raw[base..base + DI], &w_qln, DI);
            qi_n[base..base + DI].copy_from_slice(&n);
        }
    }
    Chunk { q: q_n, k: k_n, v, q_idx: qi_n, k_raw, w_qn, w_kn, w_qln, w_kln }
}

/// Run the full QSA pipeline on CPU for one batch: rope, pool append, indexer
/// topk, cache append, attention. Mutates state. Returns (out [S,HQ,D],
/// indices [S,NI]).
#[allow(clippy::too_many_arguments)]
fn cpu_pipeline(
    st: &mut LayerState, ch: &Chunk, s: usize,
) -> (Vec<f32>, Vec<i32>) {
    let past = st.past;
    let (cos, sin) = rope_tables(s, past);
    // rope attention q/k
    let mut q = ch.q.clone();
    let mut k = ch.k.clone();
    cpu_rope(&mut q, &cos, &sin, s, HQ, D);
    cpu_rope(&mut k, &cos, &sin, s, HKV, D);
    // rope indexer q
    let mut qi = ch.q_idx.clone();
    cpu_rope(&mut qi, &cos, &sin, s, HIQ, DI);
    // pool append
    cpu_pool_append(&ch.k_raw, &cos, &sin, &mut st.tail_k, &mut st.tail_cs, past, &mut st.pool, &ch.w_kln, s, MAX_BLOCKS);
    // indexer topk
    let indices = cpu_indexer_topk(&qi, &st.pool, past, s, MAX_BLOCKS);
    // cache append
    for t in 0..s {
        for h in 0..HKV {
            let g = past + t;
            st.k_cache[(h * MAX_SEQ + g) * D..(h * MAX_SEQ + g + 1) * D]
                .copy_from_slice(&k[(t * HKV + h) * D..(t * HKV + h + 1) * D]);
            st.v_cache[(h * MAX_SEQ + g) * D..(h * MAX_SEQ + g + 1) * D]
                .copy_from_slice(&ch.v[(t * HKV + h) * D..(t * HKV + h + 1) * D]);
        }
    }
    st.past += s;
    let out = cpu_attn(&q, &st.k_cache, &st.v_cache, &indices, s, MAX_SEQ);
    (out, indices)
}

/// GPU counterpart of cpu_pipeline for one batch (B=1 semantics; caller
/// handles batching by per-batch buffers). Mutates device state buffers.
#[allow(clippy::too_many_argument_types)]
struct GpuState {
    k_cache: DeviceBuf,
    v_cache: DeviceBuf,
    pool: DeviceBuf,
    tail_k: DeviceBuf,
    tail_cs: DeviceBuf,
    d_past: DeviceBuf,
}

#[allow(clippy::too_many_arguments)]
fn gpu_pipeline(
    dev: i32, gs: &mut GpuState, ch: &Chunk, s: usize, past: usize,
) -> Result<(Vec<f32>, Vec<i32>), String> {
    let (cos, sin) = rope_tables(s, past);
    let d_q = upload_bf16(dev, &ch.q)?;
    let d_k = upload_bf16(dev, &ch.k)?;
    let d_qi = upload_bf16(dev, &ch.q_idx)?;
    let d_kraw = upload_bf16(dev, &ch.k_raw)?;
    let d_cos = upload_f32(dev, &cos)?;
    let d_sin = upload_f32(dev, &sin)?;
    let d_wkln = upload_bf16(dev, &ch.w_kln)?;

    // rope attention q/k (in place)
    check_rc(unsafe {
        breadgin_kernels::breadgin_qsa_rope(
            d_q.as_mut_ptr(), d_k.as_mut_ptr(),
            d_cos.as_f32_ptr(), d_sin.as_f32_ptr(),
            s as i32, 1, HQ as i32, HKV as i32, D as i32,
        )
    });
    // rope indexer q (no k)
    check_rc(unsafe {
        breadgin_kernels::breadgin_qsa_rope(
            d_qi.as_mut_ptr(), std::ptr::null_mut(),
            d_cos.as_f32_ptr(), d_sin.as_f32_ptr(),
            s as i32, 1, HIQ as i32, 0, DI as i32,
        )
    });
    // pool append + tail update
    check_rc(unsafe {
        breadgin_kernels::breadgin_qsa_pool_append(
            d_kraw.as_ptr(), d_cos.as_f32_ptr(), d_sin.as_f32_ptr(),
            gs.tail_k.as_mut_ptr(), gs.tail_cs.as_f32_mut_ptr(),
            gs.d_past.as_ptr() as *const i32, gs.pool.as_mut_ptr(),
            d_wkln.as_ptr(), s as i32, 1, MAX_BLOCKS as i32,
        )
    });
    // indexer topk
    let d_idx = DeviceBuf::alloc(dev, s * NI * 4)?;
    check_rc(unsafe {
        breadgin_kernels::breadgin_qsa_indexer_topk(
            d_qi.as_ptr(), gs.pool.as_ptr(),
            gs.d_past.as_ptr() as *const i32, d_idx.as_mut_ptr() as *mut i32,
            s as i32, 1, MAX_BLOCKS as i32,
        )
    });
    sync_device()?;
    let indices = download_i32(&d_idx, s * NI)?;

    // cache append (host-side; engine uses its own cache-append path)
    let k_roped = download_bf16(&d_k, s * HKV * D)?;
    let mut kc = download_bf16(&gs.k_cache, HKV * MAX_SEQ * D)?;
    let mut vc = download_bf16(&gs.v_cache, HKV * MAX_SEQ * D)?;
    for t in 0..s {
        for h in 0..HKV {
            let g = past + t;
            kc[(h * MAX_SEQ + g) * D..(h * MAX_SEQ + g + 1) * D]
                .copy_from_slice(&k_roped[(t * HKV + h) * D..(t * HKV + h + 1) * D]);
            vc[(h * MAX_SEQ + g) * D..(h * MAX_SEQ + g + 1) * D]
                .copy_from_slice(&ch.v[(t * HKV + h) * D..(t * HKV + h + 1) * D]);
        }
    }
    gs.k_cache = upload_bf16(dev, &kc)?;
    gs.v_cache = upload_bf16(dev, &vc)?;

    // attention
    let d_out = DeviceBuf::alloc(dev, s * HQ * D * 2)?;
    check_rc(unsafe {
        breadgin_kernels::breadgin_qsa_attn(
            d_q.as_ptr(), gs.k_cache.as_ptr(), gs.v_cache.as_ptr(),
            d_idx.as_ptr() as *const i32, d_out.as_mut_ptr(),
            s as i32, 1, MAX_SEQ as i32, HQ as i32, HKV as i32,
        )
    });
    sync_device()?;
    let out = download_bf16(&d_out, s * HQ * D)?;
    Ok((out, indices))
}

fn new_gpu_state(dev: i32) -> Result<GpuState, String> {
    Ok(GpuState {
        k_cache: DeviceBuf::alloc_zeroed(dev, HKV * MAX_SEQ * D * 2)?,
        v_cache: DeviceBuf::alloc_zeroed(dev, HKV * MAX_SEQ * D * 2)?,
        pool: DeviceBuf::alloc_zeroed(dev, MAX_BLOCKS * DI * 2)?,
        tail_k: DeviceBuf::alloc_zeroed(dev, TAIL * DI * 2)?,
        tail_cs: DeviceBuf::alloc_zeroed(dev, TAIL * 2 * R * 4)?,
        d_past: DeviceBuf::from_bytes(dev, &i32_bytes(&[0i32]))?,
    })
}

fn new_cpu_state() -> LayerState {
    LayerState {
        k_cache: vec![0.0; HKV * MAX_SEQ * D],
        v_cache: vec![0.0; HKV * MAX_SEQ * D],
        pool: vec![0.0; MAX_BLOCKS * DI],
        tail_k: vec![0.0; TAIL * DI],
        tail_cs: vec![0.0; TAIL * 2 * R],
        past: 0,
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

/// (a) Prefill parity S=512, real dims, from zero state.
#[test]
fn qsa_prefill_parity() {
    run_big_stack(|| {
        let dev = setup().unwrap();
        let mut rng = Rng::state();
        let s = 512usize;
        let ch = make_chunk(&mut rng, s);

        // CPU
        let mut st = new_cpu_state();
        let (out_ref, idx_ref) = cpu_pipeline(&mut st, &ch, s);

        // GPU
        let mut gs = new_gpu_state(dev).unwrap();
        let (out_gpu, idx_gpu) = gpu_pipeline(dev, &mut gs, &ch, s, 0).unwrap();

        // diagnostics: indices and pool first
        let idx_mismatch: usize = (0..s)
            .filter(|&t| idx_gpu[t * NI..(t + 1) * NI] != idx_ref[t * NI..(t + 1) * NI])
            .count();
        let set_mismatch: usize = (0..s)
            .filter(|&t| {
                let mut a = idx_gpu[t * NI..(t + 1) * NI].to_vec();
                let mut b = idx_ref[t * NI..(t + 1) * NI].to_vec();
                a.sort();
                b.sort();
                a != b
            })
            .count();
        println!(
            "prefill idx: element-wise mismatches {idx_mismatch}/{s}, set mismatches {set_mismatch}/{s}"
        );
        let pool_gpu = download_bf16(&gs.pool, MAX_BLOCKS * DI).unwrap();
        let e_pool = max_abs_err(&pool_gpu[..(s / GROUP) * DI], &st.pool[..(s / GROUP) * DI]);
        println!("prefill pool err {e_pool:.6}");

        let e = max_abs_err(&out_gpu, &out_ref);
        assert!(e <= 2e-2, "prefill out: max abs err {e:.6} > 2e-2");
        assert_eq!(idx_gpu, idx_ref, "prefill indices differ");
        let e_pool2 = max_abs_err(&pool_gpu, &st.pool);
        assert!(e_pool2 <= 2e-2, "prefill pool: max abs err {e_pool2:.6} > 2e-2");
        println!("qsa prefill S={s}: out err {e:.6}, pool err {e_pool2:.6}, indices equal");
    });
}

/// (b) Decode parity B in {1,4} from a non-zero state (past=502, tail=2).
#[test]
fn qsa_decode_parity() {
    run_big_stack(|| {
        let dev = setup().unwrap();
        for b in [1usize, 4usize] {
            let mut rng = Rng::state();
            let past = 502usize; // 502 % 4 = 2 -> tail has 2 valid tokens
            // Build per-batch chunks: one prefill chunk to establish state
            // (CPU), then a decode token.
            let mut states = Vec::new();
            let mut chunks = Vec::new();
            for _ in 0..b {
                let mut st = new_cpu_state();
                let ch_pre = make_chunk(&mut rng, 64);
                cpu_pipeline(&mut st, &ch_pre, 64);
                // extend to past=502 with filler tokens (cache/pool content
                // random-filled to avoid re-running huge CPU prefills)
                fill_random_history(&mut rng, &mut st, past);
                states.push(st);
                chunks.push(make_chunk(&mut rng, 1));
            }

            // share the pool k_layernorm weight across batches (the GPU
            // launch takes a single w vector for all batches)
            let w_kln_shared = chunks[0].w_kln.clone();
            for ch in chunks.iter_mut() {
                ch.w_kln = w_kln_shared.clone();
            }

            // CPU decode per batch
            let mut outs_ref = Vec::new();
            let mut idxs_ref = Vec::new();
            for (st, ch) in states.iter_mut().zip(chunks.iter()) {
                let (o, i) = cpu_pipeline(st, ch, 1);
                outs_ref.push(o);
                idxs_ref.push(i);
            }

            // GPU: build device state per batch from the CPU state, then run
            // the decode pipeline with B batches in one launch.
            let mut kc = vec![0.0f32; b * HKV * MAX_SEQ * D];
            let mut vc = vec![0.0f32; b * HKV * MAX_SEQ * D];
            let mut pool = vec![0.0f32; b * MAX_BLOCKS * DI];
            let mut tail_k = vec![0.0f32; b * TAIL * DI];
            let mut tail_cs = vec![0.0f32; b * TAIL * 2 * R];
            for (bi, st) in states.iter().enumerate() {
                let o1 = bi * HKV * MAX_SEQ * D;
                kc[o1..o1 + HKV * MAX_SEQ * D].copy_from_slice(&st.k_cache);
                vc[o1..o1 + HKV * MAX_SEQ * D].copy_from_slice(&st.v_cache);
                let o2 = bi * MAX_BLOCKS * DI;
                pool[o2..o2 + MAX_BLOCKS * DI].copy_from_slice(&st.pool);
                let o3 = bi * TAIL * DI;
                tail_k[o3..o3 + TAIL * DI].copy_from_slice(&st.tail_k);
                let o4 = bi * TAIL * 2 * R;
                tail_cs[o4..o4 + TAIL * 2 * R].copy_from_slice(&st.tail_cs);
            }
            let d_kc = upload_bf16(dev, &kc).unwrap();
            let d_vc = upload_bf16(dev, &vc).unwrap();
            let d_pool = upload_bf16(dev, &pool).unwrap();
            let d_tailk = upload_bf16(dev, &tail_k).unwrap();
            let d_tailcs = upload_f32(dev, &tail_cs).unwrap();
            let d_past = upload_i32(dev, &vec![past as i32; b]).unwrap();
            let mut q_cat = vec![0.0f32; b * 1 * HQ * D];
            let mut k_cat = vec![0.0f32; b * 1 * HKV * D];
            let mut v_cat = vec![0.0f32; b * 1 * HKV * D];
            let mut qi_cat = vec![0.0f32; b * 1 * HIQ * DI];
            let mut kraw_cat = vec![0.0f32; b * 1 * DI];
            for (bi, ch) in chunks.iter().enumerate() {
                q_cat[bi * HQ * D..(bi + 1) * HQ * D].copy_from_slice(&ch.q);
                k_cat[bi * HKV * D..(bi + 1) * HKV * D].copy_from_slice(&ch.k);
                v_cat[bi * HKV * D..(bi + 1) * HKV * D].copy_from_slice(&ch.v);
                qi_cat[bi * HIQ * DI..(bi + 1) * HIQ * DI].copy_from_slice(&ch.q_idx);
                kraw_cat[bi * DI..(bi + 1) * DI].copy_from_slice(&ch.k_raw);
            }
            let (cos, sin) = rope_tables(1, past);
            let d_q = upload_bf16(dev, &q_cat).unwrap();
            let d_k = upload_bf16(dev, &k_cat).unwrap();
            let d_qi = upload_bf16(dev, &qi_cat).unwrap();
            let d_kraw = upload_bf16(dev, &kraw_cat).unwrap();
            let d_cos = upload_f32(dev, &cos).unwrap();
            let d_sin = upload_f32(dev, &sin).unwrap();
            let d_wkln = upload_bf16(dev, &chunks[0].w_kln).unwrap();

            check_rc(unsafe {
                breadgin_kernels::breadgin_qsa_rope(
                    d_q.as_mut_ptr(), d_k.as_mut_ptr(),
                    d_cos.as_f32_ptr(), d_sin.as_f32_ptr(),
                    1, b as i32, HQ as i32, HKV as i32, D as i32,
                )
            });
            check_rc(unsafe {
                breadgin_kernels::breadgin_qsa_rope(
                    d_qi.as_mut_ptr(), std::ptr::null_mut(),
                    d_cos.as_f32_ptr(), d_sin.as_f32_ptr(),
                    1, b as i32, HIQ as i32, 0, DI as i32,
                )
            });
            check_rc(unsafe {
                breadgin_kernels::breadgin_qsa_pool_append(
                    d_kraw.as_ptr(), d_cos.as_f32_ptr(), d_sin.as_f32_ptr(),
                    d_tailk.as_mut_ptr(), d_tailcs.as_f32_mut_ptr(),
                    d_past.as_ptr() as *const i32, d_pool.as_mut_ptr(),
                    d_wkln.as_ptr(), 1, b as i32, MAX_BLOCKS as i32,
                )
            });
            let d_idx = DeviceBuf::alloc(dev, b * NI * 4).unwrap();
            check_rc(unsafe {
                breadgin_kernels::breadgin_qsa_indexer_topk(
                    d_qi.as_ptr(), d_pool.as_ptr(),
                    d_past.as_ptr() as *const i32, d_idx.as_mut_ptr() as *mut i32,
                    1, b as i32, MAX_BLOCKS as i32,
                )
            });
            let d_out = DeviceBuf::alloc(dev, b * HQ * D * 2).unwrap();
            check_rc(unsafe {
                breadgin_kernels::breadgin_qsa_attn(
                    d_q.as_ptr(), d_kc.as_ptr(), d_vc.as_ptr(),
                    d_idx.as_ptr() as *const i32, d_out.as_mut_ptr(),
                    1, b as i32, MAX_SEQ as i32, HQ as i32, HKV as i32,
                )
            });
            sync_device().unwrap();

            let out_gpu = download_bf16(&d_out, b * HQ * D).unwrap();
            let idx_gpu = download_i32(&d_idx, b * NI).unwrap();
            for bi in 0..b {
                let e = max_abs_err(
                    &out_gpu[bi * HQ * D..(bi + 1) * HQ * D],
                    &outs_ref[bi],
                );
                assert!(e <= 2e-2, "decode B={b} batch {bi} out: {e:.6} > 2e-2");
                assert_eq!(
                    &idx_gpu[bi * NI..(bi + 1) * NI],
                    &idxs_ref[bi][..],
                    "decode B={b} batch {bi} indices differ"
                );
            }
            println!("qsa decode B={b}: out + indices parity ok");
        }
    });
}

/// Fill cache/pool history with random values up to `past` tokens (pool
/// entries for complete blocks, tail for the remainder). Used to establish a
/// large non-zero state cheaply; CPU and GPU share the identical values.
fn fill_random_history(rng: &mut Rng, st: &mut LayerState, past: usize) {
    for g in 0..past / GROUP {
        let e = rng.bf16_vec(DI, 0.5);
        st.pool[g * DI..(g + 1) * DI].copy_from_slice(&e);
    }
    for h in 0..HKV {
        for g in 0..past {
            let e = rng.bf16_vec(D, 0.5);
            st.k_cache[(h * MAX_SEQ + g) * D..(h * MAX_SEQ + g + 1) * D].copy_from_slice(&e);
            let e2 = rng.bf16_vec(D, 0.5);
            st.v_cache[(h * MAX_SEQ + g) * D..(h * MAX_SEQ + g + 1) * D].copy_from_slice(&e2);
        }
    }
    let tv = past % GROUP;
    for slot in 0..TAIL {
        if slot < tv {
            let e = rng.bf16_vec(DI, 0.5);
            st.tail_k[slot * DI..(slot + 1) * DI].copy_from_slice(&e);
            let c: Vec<f32> = (0..R).map(|_| round_bf16(rng.next_f32())).collect();
            let s2: Vec<f32> = (0..R).map(|_| round_bf16(rng.next_f32())).collect();
            st.tail_cs[slot * 2 * R..slot * 2 * R + R].copy_from_slice(&c);
            st.tail_cs[slot * 2 * R + R..(slot + 1) * 2 * R].copy_from_slice(&s2);
        }
    }
    st.past = past;
}

/// (c) Prefill -> decode continuity: prefill S=512 then 4 sequential decode
/// tokens, GPU state consumed across steps.
#[test]
fn qsa_prefill_decode_continuity() {
    run_big_stack(|| {
        let dev = setup().unwrap();
        let mut rng = Rng::state();
        let s_pre = 512usize;
        let n_dec = 4usize;
        let ch_pre = make_chunk(&mut rng, s_pre);
        let chs_dec: Vec<Chunk> = (0..n_dec).map(|_| make_chunk(&mut rng, 1)).collect();

        // CPU sequential
        let mut st = new_cpu_state();
        let (_, _) = cpu_pipeline(&mut st, &ch_pre, s_pre);
        let mut outs_ref = Vec::new();
        for ch in &chs_dec {
            let (o, _) = cpu_pipeline(&mut st, ch, 1);
            outs_ref.push(o);
        }

        // GPU sequential
        let mut gs = new_gpu_state(dev).unwrap();
        let mut past = 0usize;
        let (o, _) = gpu_pipeline(dev, &mut gs, &ch_pre, s_pre, past).unwrap();
        let _ = o;
        past += s_pre;
        // keep device d_past in sync
        gs.d_past = upload_i32(dev, &[past as i32]).unwrap();
        for (i, ch) in chs_dec.iter().enumerate() {
            let (o_gpu, _) = gpu_pipeline(dev, &mut gs, ch, 1, past).unwrap();
            past += 1;
            gs.d_past = upload_i32(dev, &[past as i32]).unwrap();
            let e = max_abs_err(&o_gpu, &outs_ref[i]);
            assert!(e <= 2e-2, "continuity decode {i}: out err {e:.6} > 2e-2");
        }
        println!("qsa continuity prefill {s_pre} + {n_dec} decode steps: ok");
    });
}

/// (d) Indexer selection equivalence with real sparsity: S=4096 -> 1024
/// blocks, top-512 selected. GPU index set must EQUAL the CPU reference set
/// (and order, since both use stable descending selection).
#[test]
fn qsa_indexer_selection_equivalence() {
    run_big_stack(|| {
        let dev = setup().unwrap();
        let mut rng = Rng::state();
        let s = 4096usize;
        let ch = make_chunk(&mut rng, s);
        let (cos, sin) = rope_tables(s, 0);
        let mut qi = ch.q_idx.clone();
        cpu_rope(&mut qi, &cos, &sin, s, HIQ, DI);

        // CPU
        let mut st = new_cpu_state();
        cpu_pool_append(&ch.k_raw, &cos, &sin, &mut st.tail_k, &mut st.tail_cs, 0, &mut st.pool, &ch.w_kln, s, MAX_BLOCKS);
        let idx_ref = cpu_indexer_topk(&qi, &st.pool, 0, s, MAX_BLOCKS);

        // GPU
        let d_qi = upload_bf16(dev, &qi).unwrap();
        let d_kraw = upload_bf16(dev, &ch.k_raw).unwrap();
        let d_cos = upload_f32(dev, &cos).unwrap();
        let d_sin = upload_f32(dev, &sin).unwrap();
        let d_wkln = upload_bf16(dev, &ch.w_kln).unwrap();
        let gs = new_gpu_state(dev).unwrap();
        check_rc(unsafe {
            breadgin_kernels::breadgin_qsa_pool_append(
                d_kraw.as_ptr(), d_cos.as_f32_ptr(), d_sin.as_f32_ptr(),
                gs.tail_k.as_mut_ptr(), gs.tail_cs.as_f32_mut_ptr(),
                gs.d_past.as_ptr() as *const i32, gs.pool.as_mut_ptr(),
                d_wkln.as_ptr(), s as i32, 1, MAX_BLOCKS as i32,
            )
        });
        let d_idx = DeviceBuf::alloc(dev, s * NI * 4).unwrap();
        check_rc(unsafe {
            breadgin_kernels::breadgin_qsa_indexer_topk(
                d_qi.as_ptr(), gs.pool.as_ptr(),
                gs.d_past.as_ptr() as *const i32, d_idx.as_mut_ptr() as *mut i32,
                s as i32, 1, MAX_BLOCKS as i32,
            )
        });
        sync_device().unwrap();
        let idx_gpu = download_i32(&d_idx, s * NI).unwrap();

        // element-wise equality (same stable order) + set equality per query
        assert_eq!(idx_gpu.len(), idx_ref.len());
        let mut mismatches = 0usize;
        for t in 0..s {
            if idx_gpu[t * NI..(t + 1) * NI] != idx_ref[t * NI..(t + 1) * NI] {
                mismatches += 1;
            }
        }
        assert_eq!(mismatches, 0, "{mismatches} queries with differing selections");
        // sanity: late queries must be genuinely sparse (512 of 1024 blocks).
        // Last query has c = 4096, c % 4 == 0 -> tail is EMPTY (QSA_MATH.md
        // §3.7): exactly 2048 selected slots, 3 tail slots -1.
        let last = &idx_gpu[(s - 1) * NI..(s - 1) * NI + NI];
        let n_sel = last.iter().filter(|&&g| g >= 0).count();
        assert_eq!(n_sel, GB * GROUP, "last query (c%4==0) should select exactly 512 blocks = 2048 slots, empty tail");
        assert!(last[GB * GROUP..].iter().all(|&g| g == -1), "tail slots must be -1 when c%4==0");
        let n_blocks = last.iter().filter(|&&g| g >= 0 && g % (GROUP as i32) == 0).count();
        assert_eq!(n_blocks, GB, "last query should select exactly 512 blocks");
        println!("qsa indexer selection S={s}: {mismatches} mismatches, sparsity verified");
    });
}

/// (e) Pool append across multiple appends crossing block boundaries.
#[test]
fn qsa_pool_append_multi() {
    run_big_stack(|| {
        let dev = setup().unwrap();
        let mut rng = Rng::state();
        let mut st = new_cpu_state();
        let mut gs = new_gpu_state(dev).unwrap();
        let mut past = 0usize;
        for (i, &s) in [5usize, 3, 6, 1, 4, 2].iter().enumerate() {
            let ch = make_chunk(&mut rng, s);
            let (cos, sin) = rope_tables(s, past);
            cpu_pool_append(&ch.k_raw, &cos, &sin, &mut st.tail_k, &mut st.tail_cs, past, &mut st.pool, &ch.w_kln, s, MAX_BLOCKS);
            let d_kraw = upload_bf16(dev, &ch.k_raw).unwrap();
            let d_cos = upload_f32(dev, &cos).unwrap();
            let d_sin = upload_f32(dev, &sin).unwrap();
            let d_wkln = upload_bf16(dev, &ch.w_kln).unwrap();
            check_rc(unsafe {
                breadgin_kernels::breadgin_qsa_pool_append(
                    d_kraw.as_ptr(), d_cos.as_f32_ptr(), d_sin.as_f32_ptr(),
                    gs.tail_k.as_mut_ptr(), gs.tail_cs.as_f32_mut_ptr(),
                    gs.d_past.as_ptr() as *const i32, gs.pool.as_mut_ptr(),
                    d_wkln.as_ptr(), s as i32, 1, MAX_BLOCKS as i32,
                )
            });
            sync_device().unwrap();
            past += s;
            gs.d_past = upload_i32(dev, &[past as i32]).unwrap();
            let pool_gpu = download_bf16(&gs.pool, MAX_BLOCKS * DI).unwrap();
            let tailk_gpu = download_bf16(&gs.tail_k, TAIL * DI).unwrap();
            let tailcs_gpu = download_f32(&gs.tail_cs, TAIL * 2 * R).unwrap();
            let e_pool = max_abs_err(&pool_gpu[..(past / GROUP) * DI], &st.pool[..(past / GROUP) * DI]);
            let e_tk = max_abs_err(&tailk_gpu, &st.tail_k);
            let e_tc = max_abs_err(&tailcs_gpu, &st.tail_cs);
            assert!(e_pool <= 2e-2, "append {i} (S={s}, past={past}): pool err {e_pool:.6} > 2e-2");
            assert!(e_tk <= 2e-2, "append {i}: tail_k err {e_tk:.6} > 2e-2");
            assert!(e_tc <= 1e-5, "append {i}: tail_cs err {e_tc:.6} > 1e-5");
        }
        println!("qsa pool multi-append (6 chunks, boundary crossing): ok");
    });
}

/// (f) Prefill from a NON-ZERO existing pool state (past=2000: 500 pool
/// entries, empty tail).
#[test]
fn qsa_prefill_nonzero_pool() {
    run_big_stack(|| {
        let dev = setup().unwrap();
        let mut rng = Rng::state();
        let past = 2000usize;
        let s = 512usize;
        let ch = make_chunk(&mut rng, s);

        let mut st = new_cpu_state();
        fill_random_history(&mut rng, &mut st, past);
        let (out_ref, idx_ref) = cpu_pipeline(&mut st, &ch, s);

        // GPU state from the same random history
        let mut gs = GpuState {
            k_cache: upload_bf16(dev, &st.k_cache).unwrap(),
            v_cache: upload_bf16(dev, &st.v_cache).unwrap(),
            pool: upload_bf16(dev, &st.pool).unwrap(),
            tail_k: upload_bf16(dev, &st.tail_k).unwrap(),
            tail_cs: upload_f32(dev, &st.tail_cs).unwrap(),
            d_past: upload_i32(dev, &[past as i32]).unwrap(),
        };
        let (out_gpu, idx_gpu) = gpu_pipeline(dev, &mut gs, &ch, s, past).unwrap();

        let e = max_abs_err(&out_gpu, &out_ref);
        assert!(e <= 2e-2, "nonzero-pool prefill out: {e:.6} > 2e-2");
        assert_eq!(idx_gpu, idx_ref, "nonzero-pool indices differ");
        let pool_gpu = download_bf16(&gs.pool, MAX_BLOCKS * DI).unwrap();
        let e_pool = max_abs_err(
            &pool_gpu[..(past / GROUP + s / GROUP) * DI],
            &st.pool[..(past / GROUP + s / GROUP) * DI],
        );
        assert!(e_pool <= 2e-2, "nonzero-pool pool err {e_pool:.6} > 2e-2");
        println!("qsa prefill from non-zero pool (past={past}): out err {e:.6}, indices equal");
    });
}

/// Microbench: decode tok/s at B in {1,4}; prefill tokens/s for a 512 chunk.
#[test]
fn qsa_microbench() {
    run_big_stack(|| {
        let dev = setup().unwrap();
        let mut rng = Rng::state();
        let past = 2048usize;

        for b in [1usize, 4usize] {
            let ch = make_chunk(&mut rng, 1);
            // replicate the chunk across batches (kernel expects [B,S,...])
            let q_cat: Vec<f32> = (0..b).flat_map(|_| ch.q.iter().copied()).collect();
            let k_cat: Vec<f32> = (0..b).flat_map(|_| ch.k.iter().copied()).collect();
            let qi_cat: Vec<f32> = (0..b).flat_map(|_| ch.q_idx.iter().copied()).collect();
            let kraw_cat: Vec<f32> = (0..b).flat_map(|_| ch.k_raw.iter().copied()).collect();
            let (cos, sin) = rope_tables(1, past);
            let d_q = upload_bf16(dev, &q_cat).unwrap();
            let d_k = upload_bf16(dev, &k_cat).unwrap();
            let d_qi = upload_bf16(dev, &qi_cat).unwrap();
            let d_kraw = upload_bf16(dev, &kraw_cat).unwrap();
            let d_cos = upload_f32(dev, &cos).unwrap();
            let d_sin = upload_f32(dev, &sin).unwrap();
            let d_wkln = upload_bf16(dev, &ch.w_kln).unwrap();
            let d_kc = DeviceBuf::alloc_zeroed(dev, b * HKV * MAX_SEQ * D * 2).unwrap();
            let d_vc = DeviceBuf::alloc_zeroed(dev, b * HKV * MAX_SEQ * D * 2).unwrap();
            let d_pool = DeviceBuf::alloc_zeroed(dev, b * MAX_BLOCKS * DI * 2).unwrap();
            let d_tailk = DeviceBuf::alloc_zeroed(dev, b * TAIL * DI * 2).unwrap();
            let d_tailcs = DeviceBuf::alloc_zeroed(dev, b * TAIL * 2 * R * 4).unwrap();
            let d_past = upload_i32(dev, &vec![past as i32; b]).unwrap();
            let d_idx = DeviceBuf::alloc(dev, b * NI * 4).unwrap();
            let d_out = DeviceBuf::alloc(dev, b * HQ * D * 2).unwrap();

            let step = || -> Result<(), String> {
                unsafe {
                    breadgin_kernels::breadgin_qsa_rope(
                        d_q.as_mut_ptr(), d_k.as_mut_ptr(),
                        d_cos.as_f32_ptr(), d_sin.as_f32_ptr(),
                        1, b as i32, HQ as i32, HKV as i32, D as i32,
                    );
                    breadgin_kernels::breadgin_qsa_rope(
                        d_qi.as_mut_ptr(), std::ptr::null_mut(),
                        d_cos.as_f32_ptr(), d_sin.as_f32_ptr(),
                        1, b as i32, HIQ as i32, 0, DI as i32,
                    );
                    breadgin_kernels::breadgin_qsa_pool_append(
                        d_kraw.as_ptr(), d_cos.as_f32_ptr(), d_sin.as_f32_ptr(),
                        d_tailk.as_mut_ptr(), d_tailcs.as_f32_mut_ptr(),
                        d_past.as_ptr() as *const i32, d_pool.as_mut_ptr(),
                        d_wkln.as_ptr(), 1, b as i32, MAX_BLOCKS as i32,
                    );
                    breadgin_kernels::breadgin_qsa_indexer_topk(
                        d_qi.as_ptr(), d_pool.as_ptr(),
                        d_past.as_ptr() as *const i32,
                        d_idx.as_mut_ptr() as *mut i32,
                        1, b as i32, MAX_BLOCKS as i32,
                    );
                    breadgin_kernels::breadgin_qsa_attn(
                        d_q.as_ptr(), d_kc.as_ptr(), d_vc.as_ptr(),
                        d_idx.as_ptr() as *const i32, d_out.as_mut_ptr(),
                        1, b as i32, MAX_SEQ as i32, HQ as i32, HKV as i32,
                    );
                }
                Ok(())
            };
            for _ in 0..10 {
                step().unwrap();
            }
            sync_device().unwrap();
            let iters = 200usize;
            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                step().unwrap();
            }
            sync_device().unwrap();
            let dt = t0.elapsed().as_secs_f64();
            println!(
                "qsa decode B={b}: {:.1} tok/s ({:.3} ms/step, full pipeline)",
                (iters * b) as f64 / dt,
                dt * 1000.0 / iters as f64
            );
        }

        // Prefill 512
        let s = 512usize;
        let ch = make_chunk(&mut rng, s);
        let (cos, sin) = rope_tables(s, 0);
        let d_q = upload_bf16(dev, &ch.q).unwrap();
        let d_k = upload_bf16(dev, &ch.k).unwrap();
        let d_qi = upload_bf16(dev, &ch.q_idx).unwrap();
        let d_kraw = upload_bf16(dev, &ch.k_raw).unwrap();
        let d_cos = upload_f32(dev, &cos).unwrap();
        let d_sin = upload_f32(dev, &sin).unwrap();
        let d_wkln = upload_bf16(dev, &ch.w_kln).unwrap();
        let d_kc = DeviceBuf::alloc_zeroed(dev, HKV * MAX_SEQ * D * 2).unwrap();
        let d_vc = DeviceBuf::alloc_zeroed(dev, HKV * MAX_SEQ * D * 2).unwrap();
        let d_pool = DeviceBuf::alloc_zeroed(dev, MAX_BLOCKS * DI * 2).unwrap();
        let d_tailk = DeviceBuf::alloc_zeroed(dev, TAIL * DI * 2).unwrap();
        let d_tailcs = DeviceBuf::alloc_zeroed(dev, TAIL * 2 * R * 4).unwrap();
        let d_past = upload_i32(dev, &[0i32]).unwrap();
        let d_idx = DeviceBuf::alloc(dev, s * NI * 4).unwrap();
        let d_out = DeviceBuf::alloc(dev, s * HQ * D * 2).unwrap();
        let pre = || -> Result<(), String> {
            unsafe {
                breadgin_kernels::breadgin_qsa_rope(
                    d_q.as_mut_ptr(), d_k.as_mut_ptr(),
                    d_cos.as_f32_ptr(), d_sin.as_f32_ptr(),
                    s as i32, 1, HQ as i32, HKV as i32, D as i32,
                );
                breadgin_kernels::breadgin_qsa_rope(
                    d_qi.as_mut_ptr(), std::ptr::null_mut(),
                    d_cos.as_f32_ptr(), d_sin.as_f32_ptr(),
                    s as i32, 1, HIQ as i32, 0, DI as i32,
                );
                breadgin_kernels::breadgin_qsa_pool_append(
                    d_kraw.as_ptr(), d_cos.as_f32_ptr(), d_sin.as_f32_ptr(),
                    d_tailk.as_mut_ptr(), d_tailcs.as_f32_mut_ptr(),
                    d_past.as_ptr() as *const i32, d_pool.as_mut_ptr(),
                    d_wkln.as_ptr(), s as i32, 1, MAX_BLOCKS as i32,
                );
                breadgin_kernels::breadgin_qsa_indexer_topk(
                    d_qi.as_ptr(), d_pool.as_ptr(),
                    d_past.as_ptr() as *const i32,
                    d_idx.as_mut_ptr() as *mut i32,
                    s as i32, 1, MAX_BLOCKS as i32,
                );
                breadgin_kernels::breadgin_qsa_attn(
                    d_q.as_ptr(), d_kc.as_ptr(), d_vc.as_ptr(),
                    d_idx.as_ptr() as *const i32, d_out.as_mut_ptr(),
                    s as i32, 1, MAX_SEQ as i32, HQ as i32, HKV as i32,
                );
            }
            Ok(())
        };
        for _ in 0..3 {
            pre().unwrap();
        }
        sync_device().unwrap();
        let iters = 20usize;
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            pre().unwrap();
        }
        sync_device().unwrap();
        let dt = t0.elapsed().as_secs_f64();
        println!(
            "qsa prefill S={s}: {:.1} tok/s ({:.3} ms/chunk, full pipeline)",
            (iters * s) as f64 / dt,
            dt * 1000.0 / iters as f64
        );
    });
}

/// Stage isolation (b): attention over a FIXED selected set. CPU and GPU are
/// fed IDENTICAL indices (deterministic prefix sets), identical roped q and
/// identical caches; GPU runs ONLY breadgin_qsa_attn. With identical inputs the
/// outputs must match to bf16-rounding level (kernel uses __expf and a
/// tree-ordered softmax sum, so exact equality is not guaranteed — but the
/// error must stay at the last-bf16-digit level, far below tolerance).
#[test]
fn qsa_attn_fixed_set_parity() {
    run_big_stack(|| {
        let dev = setup().unwrap();
        let mut rng = Rng::state();
        let s = 8usize;
        let ch = make_chunk(&mut rng, s);
        let (cos, sin) = rope_tables(s, 0);
        // CPU rope
        let mut q = ch.q.clone();
        let mut k = ch.k.clone();
        cpu_rope(&mut q, &cos, &sin, s, HQ, D);
        cpu_rope(&mut k, &cos, &sin, s, HKV, D);
        // CPU cache + indices
        let mut st = new_cpu_state();
        for t in 0..s {
            for h in 0..HKV {
                let g = t;
                st.k_cache[(h * MAX_SEQ + g) * D..(h * MAX_SEQ + g + 1) * D]
                    .copy_from_slice(&k[(t * HKV + h) * D..(t * HKV + h + 1) * D]);
                st.v_cache[(h * MAX_SEQ + g) * D..(h * MAX_SEQ + g + 1) * D]
                    .copy_from_slice(&ch.v[(t * HKV + h) * D..(t * HKV + h + 1) * D]);
            }
        }
        st.past = s;
        // simple deterministic indices: every query attends to ranks 0..=t
        let mut indices = vec![-1i32; s * NI];
        for t in 0..s {
            for j in 0..NI {
                indices[t * NI + j] = if j <= t { j as i32 } else { -1 };
            }
        }
        let out_ref = cpu_attn(&q, &st.k_cache, &st.v_cache, &indices, s, MAX_SEQ);

        // GPU: upload identical inputs, run only attention
        let d_q = upload_bf16(dev, &q).unwrap();
        let d_kc = upload_bf16(dev, &st.k_cache).unwrap();
        let d_vc = upload_bf16(dev, &st.v_cache).unwrap();
        let d_idx = upload_i32(dev, &indices).unwrap();
        let d_out = DeviceBuf::alloc(dev, s * HQ * D * 2).unwrap();
        check_rc(unsafe {
            breadgin_kernels::breadgin_qsa_attn(
                d_q.as_ptr(), d_kc.as_ptr(), d_vc.as_ptr(),
                d_idx.as_ptr() as *const i32, d_out.as_mut_ptr(),
                s as i32, 1, MAX_SEQ as i32, HQ as i32, HKV as i32,
            )
        });
        sync_device().unwrap();
        let out_gpu = download_bf16(&d_out, s * HQ * D).unwrap();
        let e = max_abs_err(&out_gpu, &out_ref);
        assert!(e <= 2e-2, "fixed-set attention: max abs err {e:.6} > 2e-2");
        println!("qsa attn fixed-set S={s}: out err {e:.6}");
    });
}
