//! Qwen4 router / hyper-connection / PLE kernel parity gates + microbench.
//!
//! CPU reference implements the transformers math EXACTLY as documented in
//! notes/qwen4/HC_PLE_ROUTER_MATH.md (source: notes/qwen4/modeling_qwen4_moe.py).
//! The GLM sigmoid router and GLM mHC kernels are separate families (RouterKind
//! dispatch) and are NOT exercised or modified here.
//!
//! Golden hash fixture: notes/qwen4/ple_hash_golden.json — derived by executing
//! the transformers hash functions VERBATIM with system python3 (provenance in
//! the JSON). The Rust splitmix64 derivation below must reproduce it bit-for-bit.

use breadgin_engine::safetensors::{bf16_bytes_to_f32_vec, f32_slice_to_bf16_bytes, round_bf16};
use breadgin_kernels::{device_count, set_device, sync_device, CublasHandle, DeviceBuf, HostPinnedBuf};

const E: usize = 256; // routed experts
const K: usize = 8; // top-k
const HC: usize = 4; // hc_count
const H: usize = 2048; // hidden
const HCD: usize = HC * H; // 8192 hyper-connection dim
const LOW: usize = 256; // hc_lowrank
const HEADS: usize = 16; // ngram heads ((3-1)*8)
const HPB: usize = 8; // heads per n-gram block
const RD: usize = 128; // head_dim_per_ngram
const PLE_DIM: usize = HEADS * RD; // 2048
const TABLE_ROWS: usize = 65536; // synth ngram table rows
const CONV_K: usize = 4; // ple_conv_kernel_size
const CONV_DIL: usize = 3; // dilation = ngram_size
const CONV_ST: usize = (CONV_K - 1) * CONV_DIL; // 9

// ---------------------------------------------------------------------------
// Deterministic random helpers (same LCG family as the GDN tests)
// ---------------------------------------------------------------------------

struct Rng {
    state: u64,
}
impl Rng {
    /// Symmetric uniform in [-1, 1). (The GDN test's LCG maps to [-1, 0),
    /// which makes dot products systematically one-sided; these kernels need
    /// two-sided data so sigmoid/sqrt gates don't saturate.)
    fn next_f32(&mut self) -> f32 {
        self.state = self.state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.state >> 33) as f32) / (u32::MAX as f32 / 2.0) * 2.0 - 1.0
    }
    fn bf16_vec(&mut self, len: usize, scale: f32) -> Vec<f32> {
        (0..len).map(|_| round_bf16(self.next_f32() * scale)).collect()
    }
    fn uniform(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (self.next_f32() * 0.5 + 0.5) * (hi - lo)
    }
    fn state() -> Self {
        Rng { state: 0x9E3779B97F4A7C15 }
    }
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

fn download_f32(buf: &DeviceBuf, n: usize) -> Result<Vec<f32>, String> {
    let mut raw = vec![0u8; n * 4];
    buf.copy_to_host(&mut raw)?;
    Ok(bytes_to_f32(&raw))
}

fn max_abs_err(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| ((*x as f64) - (*y as f64)).abs())
        .fold(0.0f64, f64::max)
}

fn assert_close(name: &str, a: &[f32], b: &[f32], tol: f64) {
    let e = max_abs_err(a, b);
    assert!(
        e <= tol,
        "{name}: max abs err {e:.6} > tol {tol} (len {})",
        a.len()
    );
}

fn check_rc(rc: i32) {
    assert_eq!(rc, 0, "kernel returned error {rc}");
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

// ---------------------------------------------------------------------------
// Golden hash fixture (pure Rust, no GPU): splitmix64 derivation MUST match
// notes/qwen4/ple_hash_golden.json bit-for-bit.
// ---------------------------------------------------------------------------

const SPLITMIX_GAMMA: u64 = 0x9E3779B97F4A7C15;
const SPLITMIX_M1: u64 = 0xBF58476D1CE4E5B9;
const SPLITMIX_M2: u64 = 0x94D049BB133111EB;
const PRIME_1: u64 = 10007;

/// transformers _splitmix64 (modeling_qwen4_moe.py:753-758), mod 2^64.
fn splitmix64(mut value: u64) -> u64 {
    value = value.wrapping_add(SPLITMIX_GAMMA);
    value = (value ^ (value >> 30)).wrapping_mul(SPLITMIX_M1);
    value = (value ^ (value >> 27)).wrapping_mul(SPLITMIX_M2);
    value ^ (value >> 31)
}

/// transformers _build_layer_multipliers (:760-770). One multiplier per n-gram
/// position; multiplier_max bounds the product below 2^63.
fn build_layer_multipliers(unigram_vocab_size: u64, ngram_size: usize, ple_layer_index: u64, seed: u64) -> Vec<u64> {
    let max_long = (1u64 << 63) - 1;
    let multiplier_max = max_long / unigram_vocab_size.max(1);
    let half_bound = (multiplier_max / 2).max(1);
    let base_seed = seed.wrapping_add(PRIME_1.wrapping_mul(ple_layer_index));
    (0..ngram_size)
        .map(|index| {
            let value = base_seed.wrapping_add(SPLITMIX_GAMMA.wrapping_mul(index as u64 + 1));
            2 * (splitmix64(value) % half_bound) + 1
        })
        .collect()
}

fn is_prime(value: u64) -> bool {
    if value < 2 {
        return false;
    }
    if value % 2 == 0 {
        return value == 2;
    }
    let mut d = 3u64;
    while d * d <= value {
        if value % d == 0 {
            return false;
        }
        d += 2;
    }
    true
}

/// transformers _find_nth_prime_after (:783-790).
fn find_nth_prime_after(start: u64, count: u64) -> u64 {
    let mut prime = start;
    for _ in 0..count {
        prime += 1;
        while !is_prime(prime) {
            prime += 1;
        }
    }
    prime
}

/// Per-token n-gram row indices (transformers forward :862-906). tokens are
/// NEWEST FIRST [cur, prev1, prev2] — shifted_tokens[0] is the unshifted
/// current token, so multipliers[0] applies to the CURRENT token.
/// Bigram block -> heads [0, hpb), trigram -> [hpb, heads).
fn ngram_rows(tokens: &[u64; 3], mult: &[u64], sizes: &[u64], offsets: &[u64], heads: usize, hpb: usize) -> Vec<u64> {
    let mut rows = Vec::with_capacity(heads);
    for h in 0..heads {
        let b = h / hpb; // n-gram block: 0 = bigram, 1 = trigram
        // block b mixes ngram = b+2 tokens: positions 0..=b+1 (newest first)
        let mut mixed = tokens[0].wrapping_mul(mult[0]);
        for pos in 1..(b + 2) {
            mixed ^= tokens[pos].wrapping_mul(mult[pos]);
        }
        rows.push(mixed % sizes[h] + offsets[h]);
    }
    rows
}

#[test]
fn ple_hash_golden_fixture() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../notes/qwen4/ple_hash_golden.json");
    let golden: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(path).expect("read ple_hash_golden.json"),
    )
    .expect("parse ple_hash_golden.json");

    let vocab = golden["config"]["vocab_size"].as_u64().unwrap();
    let seed = golden["config"]["seed"].as_u64().unwrap();
    let ngram: usize = golden["config"]["ngram_size"].as_u64().unwrap() as usize;
    let heads: usize = golden["config"]["ngram_heads"].as_u64().unwrap() as usize;
    let base = golden["config"]["ngram_vocab_size_base"].as_u64().unwrap();
    let divisor = golden["config"]["divisor"].as_u64().unwrap();
    let ple_layer_index = golden["config"]["ple_layer_index"].as_u64().unwrap();

    // Multipliers.
    let mult = build_layer_multipliers(vocab, ngram, ple_layer_index, seed);
    let golden_mult: Vec<u64> = golden["layer_multipliers"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap())
        .collect();
    assert_eq!(mult, golden_mult, "layer_multipliers mismatch");

    // Prime head vocab sizes + offsets + padded total.
    let mut sizes = Vec::with_capacity(heads);
    let mut offsets = Vec::with_capacity(heads);
    let mut total: u64 = 0;
    for h in 0..heads {
        let g = ple_layer_index * heads as u64 + h as u64;
        let size = find_nth_prime_after(base - 1, g + 1);
        sizes.push(size);
        offsets.push(total);
        total += size;
    }
    let golden_sizes: Vec<u64> = golden["head_vocab_sizes"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap())
        .collect();
    let golden_offsets: Vec<u64> = golden["head_offsets"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap())
        .collect();
    assert_eq!(sizes, golden_sizes, "head_vocab_sizes mismatch");
    assert_eq!(offsets, golden_offsets, "head_offsets mismatch");
    assert_eq!(total, golden["total_vocab_size"].as_u64().unwrap());
    let padded = total.div_ceil(divisor) * divisor;
    assert_eq!(padded, golden["padded_vocab_size"].as_u64().unwrap());
    assert_eq!(padded, 160_003_584, "real-checkpoint padded vocab");

    // Sample hash rows (tokens newest first).
    for sample in golden["sample_hashes"].as_array().unwrap() {
        let toks: Vec<u64> = sample["tokens"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap())
            .collect();
        let golden_rows: Vec<u64> = sample["rows"]
            .as_array()
            .unwrap()
            .iter()
            .flat_map(|row| {
                row.as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_u64().unwrap())
                    .collect::<Vec<u64>>()
            })
            .collect();
        let rows = ngram_rows(&[toks[0], toks[1], toks[2]], &mult, &sizes, &offsets, heads, HPB);
        assert_eq!(rows, golden_rows, "sample hash rows mismatch for tokens {toks:?}");
    }
}

// ---------------------------------------------------------------------------
// CPU reference: router (HC_PLE_ROUTER_MATH.md §1)
// ---------------------------------------------------------------------------

/// FP32 softmax -> top-K ON PROBABILITIES (tie-break: LOWEST index wins,
/// same convention as the kernel) -> renorm by sum of top-K (+1e-20 guard).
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
    let probs2: Vec<f32> = logits[..e]
        .iter()
        .map(|x| (x - m).exp() / (sum + 1e-20))
        .collect();
    let wsum: f32 = idx.iter().map(|&i| probs2[i as usize]).sum();
    let scores: Vec<f32> = idx.iter().map(|&i| probs2[i as usize] / (wsum + 1e-20)).collect();
    (scores, idx)
}

#[test]
fn qwen4_router_parity() {
    let dev = setup().unwrap();
    let mut rng = Rng::state();

    for (case, s) in [("random", 1usize), ("random", 7), ("random", 512), ("ties", 64)] {
        let mut logits = rng.bf16_vec(s * E, 2.0); // bf16-valued logits like a real router input
        if case == "ties" {
            // exact duplicate logits -> exactly equal probabilities -> the
            // tie-break (lowest index) must agree between CPU and GPU.
            for t in 0..s {
                logits[t * E + 5] = 1.25;
                logits[t * E + 250] = 1.25;
            }
        }
        let d_logits = upload_f32(dev, &logits).unwrap();
        let d_idx = DeviceBuf::alloc(dev, s * K * 4).unwrap();
        let d_w = DeviceBuf::alloc(dev, s * K * 4).unwrap();
        check_rc(unsafe {
            breadgin_kernels::breadgin_qwen4_router_topk(
                d_logits.as_f32_ptr(), d_idx.as_i32_mut_ptr(), d_w.as_f32_mut_ptr(),
                s as i32, E as i32, K as i32,
            )
        });
        sync_device().unwrap();

        let idx_bytes = {
            let mut raw = vec![0u8; s * K * 4];
            d_idx.copy_to_host(&mut raw).unwrap();
            raw
        };
        let gpu_idx: Vec<i32> = idx_bytes
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let gpu_w = download_f32(&d_w, s * K).unwrap();

        for t in 0..s {
            let (ref_scores, ref_idx) = cpu_router(&logits[t * E..(t + 1) * E], E, K);
            let g_idx = &gpu_idx[t * K..(t + 1) * K];
            let g_scores = &gpu_w[t * K..(t + 1) * K];
            assert_eq!(g_idx, ref_idx, "router indices mismatch case={case} t={t}");
            assert_close(
                &format!("router scores case={case} t={t}"),
                g_scores,
                &ref_scores,
                1e-6,
            );
            // scores sum to ~1 (renorm) and are sorted descending by construction
            let ssum: f32 = g_scores.iter().sum();
            assert!((ssum - 1.0).abs() < 1e-5, "renorm sum {ssum}");
        }
    }

    // Near-tied probabilities (1e-3 separation, well above expf ulp): both
    // sides must still agree on the selection order.
    let s = 8usize;
    let mut logits = vec![0.0f32; s * E];
    for t in 0..s {
        logits[t * E + 10] = 2.0;
        logits[t * E + 11] = 2.0 + 1e-3;
        logits[t * E + 12] = 2.0 - 1e-3;
    }
    let d_logits = upload_f32(dev, &logits).unwrap();
    let d_idx = DeviceBuf::alloc(dev, s * K * 4).unwrap();
    let d_w = DeviceBuf::alloc(dev, s * K * 4).unwrap();
    check_rc(unsafe {
        breadgin_kernels::breadgin_qwen4_router_topk(
            d_logits.as_f32_ptr(), d_idx.as_i32_mut_ptr(), d_w.as_f32_mut_ptr(),
            s as i32, E as i32, K as i32,
        )
    });
    sync_device().unwrap();
    let mut raw = vec![0u8; s * K * 4];
    d_idx.copy_to_host(&mut raw).unwrap();
    let gpu_idx: Vec<i32> = raw
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    for t in 0..s {
        let (_, ref_idx) = cpu_router(&logits[t * E..(t + 1) * E], E, K);
        assert_eq!(&gpu_idx[t * K..(t + 1) * K], &ref_idx[..], "near-tie t={t}");
        assert!(gpu_idx[t * K..t * K + 3].contains(&10) && gpu_idx[t * K..t * K + 3].contains(&11));
    }
}

#[test]
fn qwen4_router_hist_parity() {
    let dev = setup().unwrap();
    let mut rng = Rng::state();
    let s = 128usize;
    let logits = rng.bf16_vec(s * E, 2.0);
    let d_logits = upload_f32(dev, &logits).unwrap();
    let d_idx = DeviceBuf::alloc(dev, s * K * 4).unwrap();
    let d_w = DeviceBuf::alloc(dev, s * K * 4).unwrap();
    let d_hist = DeviceBuf::alloc_zeroed(dev, E * 4).unwrap();
    check_rc(unsafe {
        breadgin_kernels::breadgin_qwen4_router_topk_hist(
            d_logits.as_f32_ptr(), d_idx.as_i32_mut_ptr(), d_w.as_f32_mut_ptr(),
            d_hist.as_ptr() as *mut u32, s as i32, E as i32, K as i32,
        )
    });
    sync_device().unwrap();
    let mut raw = vec![0u8; E * 4];
    d_hist.copy_to_host(&mut raw).unwrap();
    let hist: Vec<u32> = raw
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    // total activations == S*K; per-expert counts match a CPU recount
    let mut ref_hist = vec![0u32; E];
    let mut raw_i = vec![0u8; s * K * 4];
    d_idx.copy_to_host(&mut raw_i).unwrap();
    for c in raw_i.chunks_exact(4) {
        let i = i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as usize;
        ref_hist[i] += 1;
    }
    assert_eq!(hist, ref_hist, "expert hist mismatch");
    assert_eq!(hist.iter().sum::<u32>(), (s * K) as u32);
}

// ---------------------------------------------------------------------------
// CPU reference: hyper-connections (HC_PLE_ROUTER_MATH.md §2)
// ---------------------------------------------------------------------------

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn cpu_grouped_rmsnorm(x: &[f32], w: &[f32], c: usize, g: usize, eps: f32) -> Vec<f32> {
    // w is [C] (per-channel, shared across tokens); group gi uses w[gi*g .. gi*g+g].
    let mut out = vec![0.0f32; x.len()];
    let segs = x.len() / c;
    for seg in 0..segs {
        for gi in 0..(c / g) {
            let base = seg * c + gi * g;
            let sq: f32 = x[base..base + g].iter().map(|v| v * v).sum();
            let inv = 1.0 / (sq / g as f32 + eps).sqrt();
            for i in 0..g {
                out[base + i] = round_bf16(x[base + i] * inv * (1.0 + w[gi * g + i]));
            }
        }
    }
    out
}

/// y[m,n] = round_bf16(sum_k x[m,k] * w[n,k]) — torch-linear convention (w is
/// [N, K] row-major), matching cuBLAS breadgin_linear_bf16.
fn cpu_linear(x: &[f32], w: &[f32], m: usize, n: usize, k: usize) -> Vec<f32> {
    let mut y = vec![0.0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut acc = 0.0f32;
            for d in 0..k {
                acc += x[i * k + d] * w[j * k + d];
            }
            y[i * n + j] = round_bf16(acc);
        }
    }
    y
}

fn cpu_silu_div(x: &[f32], div: f32) -> Vec<f32> {
    x.iter().map(|v| round_bf16(silu(v / div))).collect()
}

fn cpu_sigmoid(x: &[f32]) -> Vec<f32> {
    x.iter().map(|v| round_bf16(1.0 / (1.0 + (-v).exp()))).collect()
}

fn cpu_sigmoid2_div(x: &[f32], div: f32) -> Vec<f32> {
    x.iter().map(|v| round_bf16(2.0 / (1.0 + (-v / div).exp()))).collect()
}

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

/// Full GPU GatedResidual chain (use_combine=true) vs CPU.
/// NOTE: block_inject_weight is [HC=4, HCD] — N=4 < the GLM gemm 16-column
/// tile — so the weight is zero-padded to 16 rows for the cuBLAS call and the
/// first 4 output columns are used (GLM kernels untouched; forward wiring
/// must do the same for any N<16 linear).
fn hc_chain_gpu(
    dev: i32, cb: &CublasHandle, s: usize,
    hyper: &[f32], w_norm: &[f32], w_down: &[f32], w_up: &[f32], w_inj: &[f32],
    layer_out: &[f32],
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let d_hyper = upload_bf16(dev, hyper).unwrap();
    let d_wn = upload_bf16(dev, w_norm).unwrap();
    let d_wd = upload_bf16(dev, w_down).unwrap();
    let d_wu = upload_bf16(dev, w_up).unwrap();
    let mut w_inj_pad = vec![0.0f32; 16 * HCD];
    w_inj_pad[..w_inj.len()].copy_from_slice(w_inj);
    let d_wi = upload_bf16(dev, &w_inj_pad).unwrap();
    let d_lo = upload_bf16(dev, layer_out).unwrap();

    let d_normed = DeviceBuf::alloc(dev, s * HCD * 2).unwrap();
    check_rc(unsafe { breadgin_kernels::breadgin_qhc_norm(d_hyper.as_ptr(), d_wn.as_ptr(), d_normed.as_mut_ptr(), s as i32, HCD as i32, H as i32, 1e-6) });
    let d_dlin = DeviceBuf::alloc(dev, s * LOW * 2).unwrap();
    check_rc(unsafe { breadgin_kernels::breadgin_linear_bf16(cb.raw, d_normed.as_ptr(), d_wd.as_ptr(), d_dlin.as_mut_ptr(), s as i32, LOW as i32, HCD as i32) });
    let d_dact = DeviceBuf::alloc(dev, s * LOW * 2).unwrap();
    check_rc(unsafe { breadgin_kernels::breadgin_qhc_silu_div(d_dlin.as_ptr(), d_dact.as_mut_ptr(), (s * LOW) as i64, HC as f32) });
    let d_up = DeviceBuf::alloc(dev, s * HCD * 2).unwrap();
    check_rc(unsafe { breadgin_kernels::breadgin_linear_bf16(cb.raw, d_dact.as_ptr(), d_wu.as_ptr(), d_up.as_mut_ptr(), s as i32, HCD as i32, LOW as i32) });
    let d_mixw = DeviceBuf::alloc(dev, s * HCD * 2).unwrap();
    check_rc(unsafe { breadgin_kernels::breadgin_qhc_sigmoid(d_up.as_ptr(), d_mixw.as_mut_ptr(), (s * HCD) as i64) });
    let d_mixed = DeviceBuf::alloc(dev, s * H * 2).unwrap();
    check_rc(unsafe { breadgin_kernels::breadgin_qhc_mix_mean(d_mixw.as_ptr(), d_normed.as_ptr(), d_mixed.as_mut_ptr(), s as i32, HC as i32, H as i32) });
    let d_injlin = DeviceBuf::alloc(dev, s * 16 * 2).unwrap();
    check_rc(unsafe { breadgin_kernels::breadgin_linear_bf16(cb.raw, d_normed.as_ptr(), d_wi.as_ptr(), d_injlin.as_mut_ptr(), s as i32, 16, HCD as i32) });
    let d_injw = DeviceBuf::alloc(dev, s * 16 * 2).unwrap();
    check_rc(unsafe { breadgin_kernels::breadgin_qhc_sigmoid2_div(d_injlin.as_ptr(), d_injw.as_mut_ptr(), (s * 16) as i64, HC as f32) });
    let d_out = DeviceBuf::alloc(dev, s * HCD * 2).unwrap();
    check_rc(unsafe { breadgin_kernels::breadgin_qhc_inject_apply(d_hyper.as_ptr(), d_lo.as_ptr(), d_injw.as_ptr(), d_out.as_mut_ptr(), s as i32, HC as i32, H as i32, 16) });
    sync_device().unwrap();

    // d_injw is the padded [S,16] sigmoid2 output; de-interleave the first HC
    // columns per token (the branch weights).
    let injw_full = download_bf16(&d_injw, s * 16).unwrap();
    let g_injw: Vec<f32> = (0..s)
        .flat_map(|t| injw_full[t * 16..t * 16 + HC].iter().copied())
        .collect();
    (
        download_bf16(&d_mixed, s * H).unwrap(),
        g_injw,
        download_bf16(&d_out, s * HCD).unwrap(),
    )
}

#[test]
fn qwen4_hc_chain_parity() {
    let dev = setup().unwrap();
    let cb = CublasHandle::new(dev).unwrap();
    let mut rng = Rng::state();

    for s in [1usize, 4, 64] {
        let hyper = rng.bf16_vec(s * HCD, 0.5);
        let w_norm = rng.bf16_vec(HCD, 0.05);
        let w_down = rng.bf16_vec(LOW * HCD, 0.02);
        let w_up = rng.bf16_vec(HCD * LOW, 0.05);
        let w_inj = rng.bf16_vec(HC * HCD, 0.02);
        let layer_out = rng.bf16_vec(s * H, 0.5);

        let (g_mixed, g_injw, g_out) =
            hc_chain_gpu(dev, &cb, s, &hyper, &w_norm, &w_down, &w_up, &w_inj, &layer_out);

        // CPU reference, same rounding boundaries.
        let normed = cpu_grouped_rmsnorm(&hyper, &w_norm, HCD, H, 1e-6);
        let dlin = cpu_linear(&normed, &w_down, s, LOW, HCD);
        let dact = cpu_silu_div(&dlin, HC as f32);
        let up = cpu_linear(&dact, &w_up, s, HCD, LOW);
        let mixw = cpu_sigmoid(&up);
        let mixed = cpu_mix_mean(&mixw, &normed, s, HC, H);
        let injlin = cpu_linear(&normed, &w_inj, s, HC, HCD);
        let injw = cpu_sigmoid2_div(&injlin, HC as f32);
        let out = cpu_inject_apply(&hyper, &layer_out, &injw, s, HC, H);

        assert_close(&format!("hc mixed S={s}"), &g_mixed, &mixed, 2e-2);
        assert_close(&format!("hc inj_w S={s}"), &g_injw, &injw, 2e-2);
        assert_close(&format!("hc out S={s}"), &g_out, &out, 2e-2);
        // injection weights are in (0, 2)
        assert!(g_injw.iter().all(|v| *v > 0.0 && *v < 2.0));
    }
}

// ---------------------------------------------------------------------------
// CPU reference: PLE (HC_PLE_ROUTER_MATH.md §3)
// ---------------------------------------------------------------------------

/// FP8 E4M3 -> f32 (exact). Matches the CUDA qple_fp8_e4m3_to_f32 bit-for-bit:
/// bias 7, subnormals at e=0, NaN only at e=15&&m=7, no infinities.
fn fp8_e4m3_to_f32(b: u8) -> f32 {
    let sign = (b >> 7) & 1;
    let exp = ((b >> 3) & 0xF) as i32;
    let man = (b & 0x7) as i32;
    let v = if exp == 0 {
        (man as f32) * (2.0f32).powi(-9) // man/8 * 2^-6
    } else if exp == 15 && man == 7 {
        f32::NAN
    } else {
        (1.0 + man as f32 / 8.0) * (2.0f32).powi(exp - 7)
    };
    if sign == 1 { -v } else { v }
}

fn cpu_hash_gather(
    toks: &[[u64; 3]], mult: &[u64], sizes: &[u64], offsets: &[u64],
    table: &[u8], scale: f32, s: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; s * PLE_DIM];
    for t in 0..s {
        let rows = ngram_rows(&toks[t], mult, sizes, offsets, HEADS, HPB);
        for (h, &row) in rows.iter().enumerate() {
            for j in 0..RD {
                out[t * PLE_DIM + h * RD + j] = round_bf16(fp8_e4m3_to_f32(table[row as usize * RD + j]) * scale);
            }
        }
    }
    out
}

fn cpu_gate_value(key_n: &[f32], query_n: &[f32], value: &[f32], s: usize) -> Vec<f32> {
    let inv_sqrt_h = 1.0 / (H as f32).sqrt();
    let mut out = vec![0.0f32; s * HCD];
    for t in 0..s {
        for b in 0..HC {
            let mut dot = 0.0f32;
            for d in 0..H {
                let idx = (t * HC + b) * H + d;
                dot += key_n[idx] * query_n[idx];
            }
            let g = dot * inv_sqrt_h;
            let mag = g.abs().max(1e-6);
            let gate = if g < 0.0 { -mag.sqrt() } else { mag.sqrt() };
            let sig = 1.0 / (1.0 + (-gate).exp());
            for d in 0..H {
                out[(t * HC + b) * H + d] = round_bf16(sig * value[t * H + d]);
            }
        }
    }
    out
}

/// Dilated depthwise causal conv k=4 d=3 + silu + residual. state [C][ST]
/// (oldest first, bf16-valued f32). Returns (y [S*C], new_state [C][ST]).
fn cpu_ple_conv(
    x: &[f32], w: &[f32], state: &[[f32; CONV_ST]], residual: &[f32], s: usize, c: usize,
) -> (Vec<f32>, Vec<[f32; CONV_ST]>) {
    let mut y = vec![0.0f32; s * c];
    let mut new_state = vec![[0.0f32; CONV_ST]; c];
    for ci in 0..c {
        let mut win = [0.0f32; CONV_ST];
        for i in 0..CONV_ST {
            win[i] = state[ci][i];
        }
        for t in 0..s {
            let mut acc = 0.0f32;
            for j in 0..CONV_K {
                let src = t as i64 - ((CONV_K - 1 - j) * CONV_DIL) as i64;
                let v = if src >= 0 {
                    x[src as usize * c + ci]
                } else {
                    let idx = src + CONV_ST as i64;
                    if idx >= 0 { win[idx as usize] } else { 0.0 }
                };
                acc += v * w[ci * CONV_K + j];
            }
            let act = silu(acc);
            y[t * c + ci] = round_bf16(act + residual[t * c + ci]);
        }
        // new state = (old ++ x)[-ST:]
        for i in 0..CONV_ST {
            let fi = s as i64 + i as i64;
            new_state[ci][i] = if fi < CONV_ST as i64 { win[fi as usize] } else { x[(fi as usize - CONV_ST) * c + ci] };
        }
    }
    (y, new_state)
}

fn make_ple_table(rng: &mut Rng) -> Vec<u8> {
    // Random FP8 bytes; exclude NaN encodings (0x7F, 0xFF) so parity compares
    // finite values (NaN handling is unit-tested by construction above).
    (0..TABLE_ROWS * RD)
        .map(|_| {
            let b = (rng.next_f32() * 127.0 + 128.0) as u8; // 0..255 biased away from edge
            if b == 0x7F || b == 0xFF { 0x00 } else { b }
        })
        .collect()
}

#[test]
fn qple_hash_gather_parity() {
    let dev = setup().unwrap();
    let mut rng = Rng::state();

    // Golden multipliers (geometry-independent; the golden 160M-row offsets are
    // covered by the CPU-only ple_hash_golden_fixture test — the synth table
    // here has 65536 rows, so use synth-fitting prime head sizes).
    let mult = build_layer_multipliers(248320, 3, 0, 1234);
    let mut sizes = Vec::with_capacity(HEADS);
    let mut offsets = Vec::with_capacity(HEADS);
    let mut total: u64 = 0;
    for h in 0..HEADS {
        let size = find_nth_prime_after(4000, h as u64 + 1);
        sizes.push(size);
        offsets.push(total);
        total += size;
    }
    assert!(total <= TABLE_ROWS as u64, "synth table too small for offsets");

    let table = make_ple_table(&mut rng);
    let scale = round_bf16(0.03);
    let d_table = DeviceBuf::from_bytes(dev, &table).unwrap();
    let d_scale = upload_bf16(dev, &[scale]).unwrap();
    let d_mult = DeviceBuf::from_bytes(
        dev,
        &mult.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>(),
    )
    .unwrap();
    let d_sizes = DeviceBuf::from_bytes(
        dev,
        &sizes.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>(),
    )
    .unwrap();
    let d_offsets = DeviceBuf::from_bytes(
        dev,
        &offsets.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>(),
    )
    .unwrap();

    for s in [1usize, 7, 130, 512] {
        // tokens: newest first [cur, prev1, prev2]; ids in vocab range.
        let toks: Vec<[u64; 3]> = (0..s)
            .map(|_| {
                [
                    rng.uniform(0.0, 248320.0) as u64,
                    rng.uniform(0.0, 248320.0) as u64,
                    rng.uniform(0.0, 248320.0) as u64,
                ]
            })
            .collect();
        let flat: Vec<i32> = toks.iter().flat_map(|t| t.iter().map(|v| *v as i32)).collect();
        let d_cur = DeviceBuf::from_bytes(dev, &flat.iter().step_by(3).flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
        let d_p1 = DeviceBuf::from_bytes(dev, &flat.iter().skip(1).step_by(3).flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
        let d_p2 = DeviceBuf::from_bytes(dev, &flat.iter().skip(2).step_by(3).flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
        let d_out = DeviceBuf::alloc(dev, s * PLE_DIM * 2).unwrap();
        check_rc(unsafe {
            breadgin_kernels::breadgin_qple_hash_gather(
                d_cur.as_ptr() as *const i32, d_p1.as_ptr() as *const i32, d_p2.as_ptr() as *const i32,
                d_mult.as_ptr() as *const u64, d_sizes.as_ptr() as *const u64, d_offsets.as_ptr() as *const u64,
                d_table.as_ptr(), d_scale.as_ptr(),
                d_out.as_mut_ptr(), s as i32, HEADS as i32, HPB as i32, RD as i32,
            )
        });
        sync_device().unwrap();
        let gpu = download_bf16(&d_out, s * PLE_DIM).unwrap();
        let r#ref = cpu_hash_gather(&toks, &mult, &sizes, &offsets, &table, scale, s);
        assert_close(&format!("ple hash_gather S={s}"), &gpu, &r#ref, 1e-6);
    }
}

/// PINNED-HOST-RAM parity: the SAME gather run with the table in pinned host
/// RAM (cudaMallocHost, UVA zero-copy) must produce BYTE-IDENTICAL output to
/// the table-in-VRAM run — the kernel takes a raw pointer and cannot tell the
/// difference, but this pins that guarantee (real qwen4 table lives in host RAM).
#[test]
fn qple_hash_gather_pinned_host_parity() {
    let dev = setup().unwrap();
    let mut rng = Rng::state();

    let mult = build_layer_multipliers(248320, 3, 0, 1234);
    let mut sizes = Vec::with_capacity(HEADS);
    let mut offsets = Vec::with_capacity(HEADS);
    let mut total: u64 = 0;
    for h in 0..HEADS {
        let size = find_nth_prime_after(4000, h as u64 + 1);
        sizes.push(size);
        offsets.push(total);
        total += size;
    }

    let table = make_ple_table(&mut rng);
    let scale = round_bf16(0.03);
    // Same table bytes in VRAM and in pinned host RAM.
    let d_table_vram = DeviceBuf::from_bytes(dev, &table).unwrap();
    let h_table_pinned = HostPinnedBuf::alloc(table.len()).unwrap();
    h_table_pinned.write_at(0, &table).unwrap();
    let d_scale = upload_bf16(dev, &[scale]).unwrap();
    let d_mult = DeviceBuf::from_bytes(
        dev,
        &mult.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>(),
    )
    .unwrap();
    let d_sizes = DeviceBuf::from_bytes(
        dev,
        &sizes.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>(),
    )
    .unwrap();
    let d_offsets = DeviceBuf::from_bytes(
        dev,
        &offsets.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>(),
    )
    .unwrap();

    for s in [1usize, 7, 130, 512] {
        let toks: Vec<[u64; 3]> = (0..s)
            .map(|_| {
                [
                    rng.uniform(0.0, 248320.0) as u64,
                    rng.uniform(0.0, 248320.0) as u64,
                    rng.uniform(0.0, 248320.0) as u64,
                ]
            })
            .collect();
        let d_cur = DeviceBuf::from_bytes(dev, &toks.iter().map(|t| t[0] as i32).flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
        let d_p1 = DeviceBuf::from_bytes(dev, &toks.iter().map(|t| t[1] as i32).flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
        let d_p2 = DeviceBuf::from_bytes(dev, &toks.iter().map(|t| t[2] as i32).flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();

        // Run 1: table in VRAM. Run 2: table in pinned host RAM (zero-copy).
        let mut outs: Vec<Vec<u8>> = Vec::new();
        for table_ptr in [d_table_vram.as_ptr(), h_table_pinned.as_ptr()] {
            let d_out = DeviceBuf::alloc(dev, s * PLE_DIM * 2).unwrap();
            check_rc(unsafe {
                breadgin_kernels::breadgin_qple_hash_gather(
                    d_cur.as_ptr() as *const i32, d_p1.as_ptr() as *const i32, d_p2.as_ptr() as *const i32,
                    d_mult.as_ptr() as *const u64, d_sizes.as_ptr() as *const u64, d_offsets.as_ptr() as *const u64,
                    table_ptr, d_scale.as_ptr(),
                    d_out.as_mut_ptr(), s as i32, HEADS as i32, HPB as i32, RD as i32,
                )
            });
            sync_device().unwrap();
            let mut raw = vec![0u8; s * PLE_DIM * 2];
            d_out.copy_to_host(&mut raw).unwrap();
            outs.push(raw);
        }

        // BYTE-IDENTICAL between VRAM table and pinned-host table.
        assert_eq!(outs[0], outs[1], "pinned-host gather must be byte-identical to VRAM gather (S={s})");

        // And both match the CPU reference.
        let gpu_f32 = bf16_bytes_to_f32_vec(&outs[0]);
        let r#ref = cpu_hash_gather(&toks, &mult, &sizes, &offsets, &table, scale, s);
        assert_close(&format!("ple pinned-host hash_gather S={s}"), &gpu_f32, &r#ref, 1e-6);
    }
}

#[test]
fn qple_gate_value_parity() {
    let dev = setup().unwrap();
    let mut rng = Rng::state();
    for s in [1usize, 4, 64] {
        let key_n = rng.bf16_vec(s * HCD, 1.0);
        let query_n = rng.bf16_vec(s * HCD, 1.0);
        let value = rng.bf16_vec(s * H, 0.5);
        let d_k = upload_bf16(dev, &key_n).unwrap();
        let d_q = upload_bf16(dev, &query_n).unwrap();
        let d_v = upload_bf16(dev, &value).unwrap();
        let d_g = DeviceBuf::alloc(dev, s * HCD * 2).unwrap();
        check_rc(unsafe {
            breadgin_kernels::breadgin_qple_gate_value(
                d_k.as_ptr(), d_q.as_ptr(), d_v.as_ptr(), d_g.as_mut_ptr(),
                s as i32, HC as i32, H as i32,
            )
        });
        sync_device().unwrap();
        let gpu = download_bf16(&d_g, s * HCD).unwrap();
        let r#ref = cpu_gate_value(&key_n, &query_n, &value, s);
        assert_close(&format!("ple gate_value S={s}"), &gpu, &r#ref, 2e-2);
    }
}

#[test]
fn qple_conv1d_parity() {
    let dev = setup().unwrap();
    let mut rng = Rng::state();
    let c = HCD;

    for (s, with_state) in [(1usize, true), (3, true), (9, true), (10, true), (64, true), (512, false)] {
        let x = rng.bf16_vec(s * c, 0.5);
        let w = rng.bf16_vec(c * CONV_K, 0.5);
        let residual = rng.bf16_vec(s * c, 0.5);
        let st_cpu: Vec<[f32; CONV_ST]> = if with_state {
            (0..c).map(|_| {
                let mut r = [0.0f32; CONV_ST];
                for v in r.iter_mut() {
                    *v = round_bf16(rng.next_f32() * 0.5);
                }
                r
            })
            .collect()
        } else {
            vec![[0.0; CONV_ST]; c]
        };
        let (y_ref, st_ref) = cpu_ple_conv(&x, &w, &st_cpu, &residual, s, c);

        let d_x = upload_bf16(dev, &x).unwrap();
        let d_w = upload_bf16(dev, &w).unwrap();
        let d_res = upload_bf16(dev, &residual).unwrap();
        let d_y = DeviceBuf::alloc(dev, s * c * 2).unwrap();
        let flat_st: Vec<f32> = st_cpu.iter().flat_map(|r| r.iter().copied()).collect();
        let d_st = upload_bf16(dev, &flat_st).unwrap();
        check_rc(unsafe {
            breadgin_kernels::breadgin_qple_conv1d_silu(
                d_x.as_ptr(), d_w.as_ptr(), d_st.as_mut_ptr(), d_res.as_ptr(), d_y.as_mut_ptr(),
                s as i32, c as i32, CONV_K as i32, CONV_DIL as i32,
            )
        });
        sync_device().unwrap();

        let y_gpu = download_bf16(&d_y, s * c).unwrap();
        assert_close(&format!("ple conv y S={s} state={with_state}"), &y_gpu, &y_ref, 2e-2);
        let st_gpu = download_bf16(&d_st, c * CONV_ST).unwrap();
        let st_ref_flat: Vec<f32> = st_ref.iter().flat_map(|r| r.iter().copied()).collect();
        assert_close(&format!("ple conv state S={s}"), &st_gpu, &st_ref_flat, 1e-6);
    }

    // State continuity: S=4 then S=1 must equal one CPU pass over 5 tokens.
    let x5 = rng.bf16_vec(5 * c, 0.5);
    let w = rng.bf16_vec(c * CONV_K, 0.5);
    let res = rng.bf16_vec(5 * c, 0.5);
    let st0: Vec<[f32; CONV_ST]> = (0..c)
        .map(|_| {
            let mut r = [0.0f32; CONV_ST];
            for v in r.iter_mut() {
                *v = round_bf16(rng.next_f32() * 0.5);
            }
            r
        })
        .collect();
    let (y_ref, _) = cpu_ple_conv(&x5, &w, &st0, &res, 5, c);
    let d_w = upload_bf16(dev, &w).unwrap();
    let flat_st: Vec<f32> = st0.iter().flat_map(|r| r.iter().copied()).collect();
    let d_st = upload_bf16(dev, &flat_st).unwrap();
    let d_x4 = upload_bf16(dev, &x5[..4 * c]).unwrap();
    let d_r4 = upload_bf16(dev, &res[..4 * c]).unwrap();
    let d_y4 = DeviceBuf::alloc(dev, 4 * c * 2).unwrap();
    check_rc(unsafe {
        breadgin_kernels::breadgin_qple_conv1d_silu(
            d_x4.as_ptr(), d_w.as_ptr(), d_st.as_mut_ptr(), d_r4.as_ptr(), d_y4.as_mut_ptr(),
            4, c as i32, CONV_K as i32, CONV_DIL as i32,
        )
    });
    let d_x1 = upload_bf16(dev, &x5[4 * c..5 * c]).unwrap();
    let d_r1 = upload_bf16(dev, &res[4 * c..5 * c]).unwrap();
    let d_y1 = DeviceBuf::alloc(dev, c * 2).unwrap();
    check_rc(unsafe {
        breadgin_kernels::breadgin_qple_conv1d_silu(
            d_x1.as_ptr(), d_w.as_ptr(), d_st.as_mut_ptr(), d_r1.as_ptr(), d_y1.as_mut_ptr(),
            1, c as i32, CONV_K as i32, CONV_DIL as i32,
        )
    });
    sync_device().unwrap();
    let mut y_gpu = download_bf16(&d_y4, 4 * c).unwrap();
    y_gpu.extend(download_bf16(&d_y1, c).unwrap());
    assert_close("ple conv state continuity", &y_gpu, &y_ref, 2e-2);
}

// ---------------------------------------------------------------------------
// Microbench
// ---------------------------------------------------------------------------

fn bench<F: FnMut()>(iters: usize, mut f: F) -> f64 {
    for _ in 0..5 {
        f();
    }
    sync_device().unwrap();
    let t0 = std::time::Instant::now();
    for _ in 0..iters {
        f();
    }
    sync_device().unwrap();
    t0.elapsed().as_secs_f64() / iters as f64
}

#[test]
fn qwen4_router_hc_ple_microbench() {
    let dev = setup().unwrap();
    let cb = CublasHandle::new(dev).unwrap();
    let mut rng = Rng::state();

    // Router: M rows/step (decode M=4) and prefill chunk S=512.
    for s in [4usize, 512] {
        let logits = rng.bf16_vec(s * E, 2.0);
        let d_logits = upload_f32(dev, &logits).unwrap();
        let d_idx = DeviceBuf::alloc(dev, s * K * 4).unwrap();
        let d_w = DeviceBuf::alloc(dev, s * K * 4).unwrap();
        let d_hist = DeviceBuf::alloc_zeroed(dev, E * 4).unwrap();
        let dt = bench(200, || {
            check_rc(unsafe {
                breadgin_kernels::breadgin_qwen4_router_topk_hist(
                    d_logits.as_f32_ptr(), d_idx.as_i32_mut_ptr(), d_w.as_f32_mut_ptr(),
                    d_hist.as_ptr() as *mut u32, s as i32, E as i32, K as i32,
                )
            });
        });
        println!("qwen4 router S={s}: {:.2} us/step ({:.0} rows/s)", dt * 1e6, s as f64 / dt);
    }

    // HC: per-layer per-token chain (decode S=1) and prefill chunk S=512.
    for s in [1usize, 512] {
        let hyper = rng.bf16_vec(s * HCD, 0.5);
        let w_norm = rng.bf16_vec(HCD, 0.05);
        let w_down = rng.bf16_vec(LOW * HCD, 0.02);
        let w_up = rng.bf16_vec(HCD * LOW, 0.05);
        let w_inj = rng.bf16_vec(HC * HCD, 0.02);
        let layer_out = rng.bf16_vec(s * H, 0.5);
        // Pre-allocate all buffers once; the loop must be alloc-free (graph-safe).
        let d_hyper = upload_bf16(dev, &hyper).unwrap();
        let d_wn = upload_bf16(dev, &w_norm).unwrap();
        let d_wd = upload_bf16(dev, &w_down).unwrap();
        let d_wu = upload_bf16(dev, &w_up).unwrap();
        let mut w_inj_pad = vec![0.0f32; 16 * HCD];
        w_inj_pad[..w_inj.len()].copy_from_slice(&w_inj);
        let d_wi = upload_bf16(dev, &w_inj_pad).unwrap();
        let d_lo = upload_bf16(dev, &layer_out).unwrap();
        let d_normed = DeviceBuf::alloc(dev, s * HCD * 2).unwrap();
        let d_dlin = DeviceBuf::alloc(dev, s * LOW * 2).unwrap();
        let d_dact = DeviceBuf::alloc(dev, s * LOW * 2).unwrap();
        let d_up = DeviceBuf::alloc(dev, s * HCD * 2).unwrap();
        let d_mixw = DeviceBuf::alloc(dev, s * HCD * 2).unwrap();
        let d_mixed = DeviceBuf::alloc(dev, s * H * 2).unwrap();
        let d_injlin = DeviceBuf::alloc(dev, s * 16 * 2).unwrap();
        let d_injw = DeviceBuf::alloc(dev, s * 16 * 2).unwrap();
        let d_out = DeviceBuf::alloc(dev, s * HCD * 2).unwrap();
        let dt = bench(100, || {
            check_rc(unsafe { breadgin_kernels::breadgin_qhc_norm(d_hyper.as_ptr(), d_wn.as_ptr(), d_normed.as_mut_ptr(), s as i32, HCD as i32, H as i32, 1e-6) });
            check_rc(unsafe { breadgin_kernels::breadgin_linear_bf16(cb.raw, d_normed.as_ptr(), d_wd.as_ptr(), d_dlin.as_mut_ptr(), s as i32, LOW as i32, HCD as i32) });
            check_rc(unsafe { breadgin_kernels::breadgin_qhc_silu_div(d_dlin.as_ptr(), d_dact.as_mut_ptr(), (s * LOW) as i64, HC as f32) });
            check_rc(unsafe { breadgin_kernels::breadgin_linear_bf16(cb.raw, d_dact.as_ptr(), d_wu.as_ptr(), d_up.as_mut_ptr(), s as i32, HCD as i32, LOW as i32) });
            check_rc(unsafe { breadgin_kernels::breadgin_qhc_sigmoid(d_up.as_ptr(), d_mixw.as_mut_ptr(), (s * HCD) as i64) });
            check_rc(unsafe { breadgin_kernels::breadgin_qhc_mix_mean(d_mixw.as_ptr(), d_normed.as_ptr(), d_mixed.as_mut_ptr(), s as i32, HC as i32, H as i32) });
            check_rc(unsafe { breadgin_kernels::breadgin_linear_bf16(cb.raw, d_normed.as_ptr(), d_wi.as_ptr(), d_injlin.as_mut_ptr(), s as i32, 16, HCD as i32) });
            check_rc(unsafe { breadgin_kernels::breadgin_qhc_sigmoid2_div(d_injlin.as_ptr(), d_injw.as_mut_ptr(), (s * 16) as i64, HC as f32) });
            check_rc(unsafe { breadgin_kernels::breadgin_qhc_inject_apply(d_hyper.as_ptr(), d_lo.as_ptr(), d_injw.as_ptr(), d_out.as_mut_ptr(), s as i32, HC as i32, H as i32, 16) });
        });
        println!("qwen4 hc chain S={s}: {:.2} us/layer-step", dt * 1e6);
    }

    // PLE: per-token gather+conv decode (S=1) and 512-token chunk prefill.
    for s in [1usize, 512] {
        let table = make_ple_table(&mut rng);
        let d_table = DeviceBuf::from_bytes(dev, &table).unwrap();
        let scale = round_bf16(0.03);
        let d_scale = upload_bf16(dev, &[scale]).unwrap();
        let mult = build_layer_multipliers(248320, 3, 0, 1234);
        let mut sizes = Vec::with_capacity(HEADS);
        let mut offsets = Vec::with_capacity(HEADS);
        let mut total: u64 = 0;
        for h in 0..HEADS {
            let size = find_nth_prime_after(4000, h as u64 + 1);
            sizes.push(size);
            offsets.push(total);
            total += size;
        }
        let d_mult = DeviceBuf::from_bytes(dev, &mult.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
        let d_sizes = DeviceBuf::from_bytes(dev, &sizes.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
        let d_offsets = DeviceBuf::from_bytes(dev, &offsets.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
        let toks: Vec<i32> = (0..s * 3).map(|_| rng.uniform(0.0, 248320.0) as i32).collect();
        let d_cur = DeviceBuf::from_bytes(dev, &toks.iter().step_by(3).flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
        let d_p1 = DeviceBuf::from_bytes(dev, &toks.iter().skip(1).step_by(3).flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
        let d_p2 = DeviceBuf::from_bytes(dev, &toks.iter().skip(2).step_by(3).flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
        let d_emb = DeviceBuf::alloc(dev, s * PLE_DIM * 2).unwrap();

        let dt_gather = bench(200, || {
            check_rc(unsafe {
                breadgin_kernels::breadgin_qple_hash_gather(
                    d_cur.as_ptr() as *const i32, d_p1.as_ptr() as *const i32, d_p2.as_ptr() as *const i32,
                    d_mult.as_ptr() as *const u64, d_sizes.as_ptr() as *const u64, d_offsets.as_ptr() as *const u64,
                    d_table.as_ptr(), d_scale.as_ptr(), d_emb.as_mut_ptr(),
                    s as i32, HEADS as i32, HPB as i32, RD as i32,
                )
            });
        });
        println!("qwen4 ple hash_gather S={s}: {:.2} us ({:.0} tok/s)", dt_gather * 1e6, s as f64 / dt_gather);

        // conv decode/prefill (with residual).
        let x = rng.bf16_vec(s * HCD, 0.5);
        let w = rng.bf16_vec(HCD * CONV_K, 0.5);
        let res = rng.bf16_vec(s * HCD, 0.5);
        let d_x = upload_bf16(dev, &x).unwrap();
        let d_w = upload_bf16(dev, &w).unwrap();
        let d_res = upload_bf16(dev, &res).unwrap();
        let d_st = DeviceBuf::alloc_zeroed(dev, HCD * CONV_ST * 2).unwrap();
        let d_y = DeviceBuf::alloc(dev, s * HCD * 2).unwrap();
        let iters = if s == 1 { 200 } else { 50 };
        let dt_conv = bench(iters, || {
            check_rc(unsafe {
                breadgin_kernels::breadgin_qple_conv1d_silu(
                    d_x.as_ptr(), d_w.as_ptr(), d_st.as_mut_ptr(), d_res.as_ptr(), d_y.as_mut_ptr(),
                    s as i32, HCD as i32, CONV_K as i32, CONV_DIL as i32,
                )
            });
        });
        println!("qwen4 ple conv S={s}: {:.2} us ({:.0} tok/s)", dt_conv * 1e6, s as f64 / dt_conv);
    }
}
