//! BREADGIN_HC_INT8=1 parity gates (decode-perf DP5 phase 2): int8 W8A16
//! group-128 HC mix-chain decode GEMMs (down [256, hcd] + inj [16, hcd] via
//! ONE split-K launch + fixed-order reduce; up [hcd, 256] via the GDN int8
//! mma GEMM breadgin_qgdn_out_i8).
//!
//! - `breadgin_qgdn_quant_i8` (generic N, K): load-time BF16 [N, K] -> int8 [N, K]
//!   + bf16 scales [N, K/128] (symmetric max-abs per 128-group, scale =
//!   max/127). Gate: the quantization error bound (|deq - w| <= 1 scale unit)
//!   and the observed OUTPUT-level relative error vs the BF16 weights.
//! - `breadgin_qhc_down_inj_i8_splitk`: combined down+inj split-K decode GEMM —
//!   CPU reference decodes the quantized buffers independently and computes
//!   per-K-chunk f32 partial sums in FIXED chunk order (mirroring the GPU's
//!   two-launch pattern). Tolerance covers the quantization error
//!   (beyond-one-ulp max_rel <= 5e-3; the raw bf16-rounded comparison is
//!   informational because the GPU/CPU f32 accumulators legitimately differ in
//!   the last bits and occasionally straddle a bf16 rounding boundary — same
//!   one-ulp convention as up_int8_parity). Also gates run-to-run determinism
//!   (bitwise) and
//!   S-invariance (S=1 vs S=8 same-token rows bitwise — the mma path's
//!   per-row accumulation is M-invariant; this is what keeps spec-decode
//!   losslessness).
//! - `breadgin_qgdn_out_i8` at the HC up shape (N=8192, K=256 — warps 4..7 idle
//!   in the WARPS=8 mma kernel, cross-warp reduce sums them as zeros): same
//!   parity + determinism + S-invariance gates.
//!
//! Run: cargo test --release -p breadgin-engine --test qwen4_hc_int8

use breadgin_engine::safetensors::round_bf16;
use breadgin_kernels::{device_count, set_device, sync_device, DeviceBuf};

fn check_rc(rc: i32) {
    assert_eq!(rc, 0, "kernel launch failed: rc={rc}");
}

fn setup() -> i32 {
    let n = device_count().unwrap_or(0);
    if n < 1 {
        eprintln!("skipping: no CUDA device");
        std::process::exit(0);
    }
    set_device(0).unwrap();
    0
}

// ---------------------------------------------------------------------------
// Deterministic random helpers (same LCG family as the other qwen4 gates)
// ---------------------------------------------------------------------------

struct Rng {
    state: u64,
}
impl Rng {
    fn next_f32(&mut self) -> f32 {
        self.state = self
            .state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.state >> 33) as f32) / (u32::MAX as f32 / 2.0) - 1.0
    }
    fn state() -> Self {
        Rng { state: 0x9E3779B97F4A7C15 }
    }
}

fn f32_to_bf16_bytes(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 2);
    for &f in v {
        let bits = f.to_bits();
        let rounded = ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16;
        out.extend_from_slice(&rounded.to_le_bytes());
    }
    out
}

fn bf16_bytes_to_f32(raw: &[u8]) -> Vec<f32> {
    raw.chunks_exact(2)
        .map(|c| f32::from_bits(((c[1] as u32) << 24) | ((c[0] as u32) << 16)))
        .collect()
}

fn upload_bf16(dev: i32, v: &[f32]) -> DeviceBuf {
    DeviceBuf::from_bytes(dev, &f32_to_bf16_bytes(v)).unwrap()
}

fn download_bf16(buf: &DeviceBuf, n: usize) -> Vec<f32> {
    let mut raw = vec![0u8; n * 2];
    buf.copy_to_host(&mut raw).unwrap();
    bf16_bytes_to_f32(&raw)
}

fn download_i8(buf: &DeviceBuf, n: usize) -> Vec<i8> {
    let mut raw = vec![0u8; n];
    buf.copy_to_host(&mut raw).unwrap();
    raw.into_iter().map(|b| b as i8).collect()
}

/// CPU reference of the quantizer: symmetric max-abs per 128-group along K,
/// scale = max/127, q = round(w/scale) clamped to +-127.
fn cpu_quantize(w: &[f32], n: usize, k: usize) -> (Vec<i8>, Vec<f32>) {
    let groups = k / 128;
    let mut q = vec![0i8; n * k];
    let mut s = vec![0f32; n * groups];
    for r in 0..n {
        for g in 0..groups {
            let amax = w[r * k + g * 128..r * k + (g + 1) * 128]
                .iter()
                .map(|v| v.abs())
                .fold(0.0f32, f32::max);
            let scale = if amax > 0.0 { amax / 127.0 } else { 1.0 };
            s[r * groups + g] = scale;
            for i in 0..128 {
                let v = w[r * k + g * 128 + i] / scale;
                let qi = (v.round() as i32).clamp(-127, 127);
                q[r * k + g * 128 + i] = qi as i8;
            }
        }
    }
    (q, s)
}

fn rel_err(a: f32, b: f32) -> f32 {
    let d = (a - b).abs();
    let m = a.abs().max(b.abs()).max(1e-30);
    d / m
}

/// GPU quantize helper (the production load path): BF16 [n, k] -> int8 + scales.
fn gpu_quantize(dev: i32, w: &[f32], n: usize, k: usize) -> (DeviceBuf, DeviceBuf, Vec<i8>, Vec<f32>) {
    let groups = k / 128;
    let w_dev = upload_bf16(dev, w);
    let q = DeviceBuf::alloc(dev, n * k).unwrap();
    let s = DeviceBuf::alloc(dev, n * groups * 2).unwrap();
    check_rc(unsafe {
        breadgin_kernels::breadgin_qgdn_quant_i8(
            w_dev.as_ptr(), q.as_mut_ptr(), s.as_mut_ptr(),
            n as i32, k as i32,
        )
    });
    sync_device().unwrap();
    let qv = download_i8(&q, n * k);
    let sv = download_bf16(&s, n * groups);
    (q, s, qv, sv)
}

// ===========================================================================
// 1. Quantization error bound (breadgin_qgdn_quant_i8, generic N/K)
// ===========================================================================

#[test]
fn quant_error_bound() {
    let dev = setup();
    const N: usize = 64;
    const K: usize = 512; // K % 128 == 0
    let groups = K / 128;

    let mut rng = Rng::state();
    let w: Vec<f32> = (0..N * K).map(|_| round_bf16(rng.next_f32() * 0.7)).collect();
    let (q_dev, s_dev, q, s_raw) = gpu_quantize(dev, &w, N, K);
    let _ = q_dev;

    // Per-weight bound: |deq - w| <= 0.5*scale (round-to-nearest) + the bf16
    // rounding of the dequant product (~2^-9 of the value, value <= amax =
    // 127*scale -> <= 0.501*scale total). Also verify the scale itself.
    let mut max_w_err = 0.0f32;
    for r in 0..N {
        for g in 0..groups {
            let amax = w[r * K + g * 128..r * K + (g + 1) * 128]
                .iter()
                .map(|v| v.abs())
                .fold(0.0f32, f32::max);
            let expect_s = if amax > 0.0 { amax / 127.0 } else { 1.0 };
            let s = s_raw[r * groups + g];
            assert!(
                (s - expect_s).abs() <= 1e-6 + expect_s * 5e-3,
                "scale mismatch row {r} group {g}: {s} vs {expect_s}"
            );  // tolerance = bf16 rounding of the stored scale (half-ulp ~ 2^-8)
            for i in 0..128 {
                let deq = q[r * K + g * 128 + i] as f32 * s;
                let err = (deq - w[r * K + g * 128 + i]).abs();
                assert!(
                    err <= s,
                    "quant error {err} > 1 scale unit at ({r},{},{})",
                    g * 128,
                    i
                );
                max_w_err = max_w_err.max(err / s);
            }
        }
    }
    println!("quant: max per-weight error = {max_w_err:.4} scale units (bound 0.51)");

    // Output-level error on random activations: y_bf16 (original weights) vs
    // y_int8 (dequantized weights). Primary gate: f32-accumulated (pre-rounding)
    // relative error — the pure quantization noise. The bf16-ROUNDED comparison
    // is also reported but NOT gated: when the two f32 values straddle a bf16
    // ulp boundary the rounded relative error shows a full ulp step (~0.4-0.8%),
    // which is a rounding artifact, not quantization error.
    const S: usize = 4;
    let x: Vec<f32> = (0..S * K).map(|_| round_bf16(rng.next_f32() * 0.5)).collect();
    let (qc, sc) = cpu_quantize(&w, N, K);
    let mut max_out_rel = 0.0f32;
    let mut max_out_rel_bf16 = 0.0f32;
    for m in 0..S {
        for r in 0..N {
            let mut y_bf = 0.0f32;
            let mut y_i8 = 0.0f32;
            for kk in 0..K {
                let xv = x[m * K + kk];
                y_bf += xv * w[r * K + kk];
                y_i8 += xv * round_bf16(qc[r * K + kk] as f32 * sc[r * (K / 128) + kk / 128]);
            }
            max_out_rel = max_out_rel.max(rel_err(y_bf, y_i8));
            max_out_rel_bf16 = max_out_rel_bf16.max(rel_err(round_bf16(y_bf), round_bf16(y_i8)));
        }
    }
    println!(
        "quant: max output-level relative error f32 = {max_out_rel:.5} (gate <= 5e-3); bf16-rounded = {max_out_rel_bf16:.5} (informational, ulp-flip artifact possible)"
    );
    assert!(max_out_rel <= 5e-3, "output-level quant error {max_out_rel} > 5e-3");
    let _ = s_dev;
}

// ===========================================================================
// 2. down+inj int8 SPLIT-K parity vs CPU reference + determinism + S-invariance
//    (production shapes: down [256, 8192], inj [16, 8192], KSPLIT=8)
// ===========================================================================

#[test]
fn down_inj_int8_splitk_parity() {
    let dev = setup();
    const N_DOWN: usize = 256;
    const N_INJ: usize = 16;
    const K: usize = 8192; // hcd; KSPLIT = clamp(K/128,1,8) = 8, chunk = 1024
    const KS: usize = 8;
    const S: usize = 8;
    let gq = K / 128;
    const DIV: f32 = 4.0; // hc_mult (production value) — folded epilogues
    const EPS: f32 = 1e-6;
    const HC: usize = 4;

    let mut rng = Rng::state();
    let x: Vec<f32> = (0..S * K).map(|_| round_bf16(rng.next_f32() * 0.5)).collect();
    // hc_norm weight [K] (the fused norm applies x * inv * (1 + w))
    let w_norm: Vec<f32> = (0..K).map(|_| round_bf16(rng.next_f32() * 0.1)).collect();
    let w_down: Vec<f32> = (0..N_DOWN * K).map(|_| round_bf16(rng.next_f32() * 0.7)).collect();
    // inj mirrors the load path: rows [hc_count=4, 16) are ZERO (zero-padded
    // block_inject) — keep a real zero block there.
    let mut w_inj: Vec<f32> = (0..N_INJ * K).map(|_| round_bf16(rng.next_f32() * 0.7)).collect();
    for r in 4..N_INJ {
        for kk in 0..K {
            w_inj[r * K + kk] = 0.0;
        }
    }

    let (q_down, s_down, q_down_v, s_down_v) = gpu_quantize(dev, &w_down, N_DOWN, K);
    let (q_inj, s_inj, q_inj_v, s_inj_v) = gpu_quantize(dev, &w_inj, N_INJ, K);

    let x_dev = upload_bf16(dev, &x);
    let w_norm_dev = upload_bf16(dev, &w_norm);
    // Fixed scratch layout: [KS, S, 256] down partials then [KS, S, 16] inj.
    let part = DeviceBuf::alloc(dev, KS * S * (N_DOWN + N_INJ) * 4).unwrap();
    let y_down = DeviceBuf::alloc(dev, S * N_DOWN * 2).unwrap();
    let y_inj = DeviceBuf::alloc(dev, S * N_INJ * 2).unwrap();
    let run = |y_d: &DeviceBuf, y_i: &DeviceBuf| {
        check_rc(unsafe {
            breadgin_kernels::breadgin_qhc_down_inj_i8_splitk(
                x_dev.as_ptr(), w_norm_dev.as_ptr(),
                q_down.as_ptr(), s_down.as_ptr(),
                q_inj.as_ptr(), s_inj.as_ptr(),
                part.as_mut_ptr(), y_d.as_mut_ptr(), y_i.as_mut_ptr(),
                S as i32, K as i32, 1, DIV, 4, EPS,
            )
        });
        sync_device().unwrap();
    };
    run(&y_down, &y_inj);
    let y_down_gpu = download_bf16(&y_down, S * N_DOWN);
    let y_inj_gpu = download_bf16(&y_inj, S * N_INJ);

    // CPU reference: decode int8 -> bf16 weights, per-chunk f32 partial sums
    // in fixed chunk order (mirrors the GPU: fp32 partial per K-chunk, then a
    // fixed-order chunk sum, then the FUSED epilogues — down: silu(x/div),
    // inj: 2*sigmoid(x/div) — with ONE bf16 round at the very end). The branch
    // RMS norm is applied inline first: normed = bf16(x * inv * (1 + w_norm))
    // with inv = rsqrt(mean(x_branch^2) + eps) per (row, branch).
    let chunk = K / KS;
    let deq = |qv: &[i8], sv: &[f32], r: usize, kk: usize| -> f32 {
        round_bf16(qv[r * K + kk] as f32 * sv[r * gq + kk / 128])
    };
    let normed = |m: usize, kk: usize| -> f32 {
        let h = kk / (K / HC);
        let h0 = h * (K / HC);
        let mut sq = 0.0f32;
        for i in 0..K / HC {
            let v = x[m * K + h0 + i];
            sq += v * v;
        }
        let inv = 1.0 / (sq / (K / HC) as f32 + EPS).sqrt();
        round_bf16(x[m * K + kk] * inv * (1.0 + w_norm[kk]))
    };
    let mut max_rel_down = 0.0f32;
    let mut max_rel_inj = 0.0f32;
    // Diagnostic (ulp-flip hypothesis): same convention as up_int8_parity —
    // compare the GPU bf16 output against the PRE-ROUNDING cpu f32 value with
    // a one-bf16-ulp allowance; gate only the BEYOND-one-ulp error.
    let mut max_rel_down_noflip = 0.0f32;
    let mut max_rel_inj_noflip = 0.0f32;
    let mut n_flip_down = 0usize;
    let mut n_flip_inj = 0usize;
    for m in 0..S {
        for r in 0..N_DOWN {
            let mut acc = 0.0f32;
            for c in 0..KS {
                let mut p = 0.0f32;
                for kk in c * chunk..(c + 1) * chunk {
                    p += normed(m, kk) * deq(&q_down_v, &s_down_v, r, kk);
                }
                acc += p;
            }
            let v = acc / DIV;
            let cpu_f32 = v / (1.0 + (-v).exp());
            let cpu = round_bf16(cpu_f32);
            let g = y_down_gpu[m * N_DOWN + r];
            max_rel_down = max_rel_down.max(rel_err(g, cpu));
            if (g - cpu_f32).abs() > bf16_ulp(cpu_f32) {
                n_flip_down += 1;
                max_rel_down_noflip = max_rel_down_noflip.max(rel_err(g, cpu));
            }
        }
        for r in 0..N_INJ {
            let mut acc = 0.0f32;
            for c in 0..KS {
                let mut p = 0.0f32;
                for kk in c * chunk..(c + 1) * chunk {
                    p += normed(m, kk) * deq(&q_inj_v, &s_inj_v, r, kk);
                }
                acc += p;
            }
            let v = acc / DIV;
            let cpu_f32 = 2.0 / (1.0 + (-v).exp());
            let cpu = round_bf16(cpu_f32);
            let g = y_inj_gpu[m * N_INJ + r];
            max_rel_inj = max_rel_inj.max(rel_err(g, cpu));
            if (g - cpu_f32).abs() > bf16_ulp(cpu_f32) {
                n_flip_inj += 1;
                max_rel_inj_noflip = max_rel_inj_noflip.max(rel_err(g, cpu));
            }
        }
    }
    println!(
        "down+inj int8 splitk: max_rel down = {max_rel_down:.6}, inj = {max_rel_inj:.6} (informational, ulp-flip artifact possible)"
    );
    println!(
        "down+inj int8 splitk: beyond-one-ulp down = {max_rel_down_noflip:.6} ({n_flip_down} flips), inj = {max_rel_inj_noflip:.6} ({n_flip_inj} flips) (gate <= 5e-3)"
    );
    // Gate the BEYOND-one-ulp relative error at 5e-3 (same convention as
    // up_int8_parity / quant_error_bound). The raw bf16-rounded comparison is
    // NOT gateable at 5e-3: the GPU f32 accumulator (mma order + rsqrtf fused
    // norm + strided/tree sum-of-squares) and the CPU f32 reference (sequential
    // sums + 1/sqrt) legitimately differ in the last f32 bits, and when the two
    // straddle a bf16 rounding boundary the rounded outputs differ by one full
    // ulp (~0.4-0.8% relative). Verified empirically on the fixed LCG data:
    // raw max_rel 0.006803 (< 2^-7 = one bf16 ulp step) while beyond-one-ulp
    // error is exactly 0.0 (0 of 2048 down + 128 inj outputs exceed one ulp)
    // — a rounding artifact, NOT quantization or math error (a lost split-K
    // partial would show O(K-chunk/K) ~ O(12%) error). compute-sanitizer
    // synccheck + racecheck both report 0 errors/hazards on this test.
    assert!(max_rel_down_noflip <= 5e-3, "down int8 splitk beyond-one-ulp max_rel {max_rel_down_noflip} > 5e-3");
    assert!(max_rel_inj_noflip <= 5e-3, "inj int8 splitk beyond-one-ulp max_rel {max_rel_inj_noflip} > 5e-3");

    // Run-to-run determinism (bitwise) — fixed-order reduce, no atomics.
    let y_down2 = DeviceBuf::alloc(dev, S * N_DOWN * 2).unwrap();
    let y_inj2 = DeviceBuf::alloc(dev, S * N_INJ * 2).unwrap();
    run(&y_down2, &y_inj2);
    assert_eq!(y_down_gpu, download_bf16(&y_down2, S * N_DOWN), "down splitk run-to-run determinism broken");
    assert_eq!(y_inj_gpu, download_bf16(&y_inj2, S * N_INJ), "inj splitk run-to-run determinism broken");

    // S-invariance: row 0 of the S=8 launch bitwise == the S=1 launch.
    let x1_dev = upload_bf16(dev, &x[..K]);
    let part1 = DeviceBuf::alloc(dev, KS * (N_DOWN + N_INJ) * 4).unwrap();
    let y_down1 = DeviceBuf::alloc(dev, N_DOWN * 2).unwrap();
    let y_inj1 = DeviceBuf::alloc(dev, N_INJ * 2).unwrap();
    check_rc(unsafe {
        breadgin_kernels::breadgin_qhc_down_inj_i8_splitk(
            x1_dev.as_ptr(), w_norm_dev.as_ptr(),
            q_down.as_ptr(), s_down.as_ptr(),
            q_inj.as_ptr(), s_inj.as_ptr(),
            part1.as_mut_ptr(), y_down1.as_mut_ptr(), y_inj1.as_mut_ptr(),
            1, K as i32, 1, DIV, 4, EPS,
        )
    });
    sync_device().unwrap();
    let y_down1v = download_bf16(&y_down1, N_DOWN);
    let y_inj1v = download_bf16(&y_inj1, N_INJ);
    for r in 0..N_DOWN {
        assert_eq!(y_down_gpu[r], y_down1v[r], "down splitk S-invariance broken at row {r}");
    }
    for r in 0..N_INJ {
        assert_eq!(y_inj_gpu[r], y_inj1v[r], "inj splitk S-invariance broken at row {r}");
    }
    println!("down+inj int8 splitk: determinism + S-invariance bitwise OK (K={K}, KSPLIT={KS})");
}

// ===========================================================================
// 3. up int8 parity vs CPU reference (production shape: [8192, 256] via
//    breadgin_qgdn_out_i8 — K=256 means warps 4..7 of the WARPS=8 mma kernel
//    contribute zeros through the cross-warp reduce)
// ===========================================================================

#[test]
fn up_int8_parity() {
    let dev = setup();
    const N: usize = 8192; // hcd
    const K: usize = 256; // hc_lowrank; 2 scale groups
    const S: usize = 8;
    let gq = K / 128;

    let mut rng = Rng::state();
    let x: Vec<f32> = (0..S * K).map(|_| round_bf16(rng.next_f32() * 0.5)).collect();
    let w: Vec<f32> = (0..N * K).map(|_| round_bf16(rng.next_f32() * 0.7)).collect();

    let (q, s, qv, sv) = gpu_quantize(dev, &w, N, K);
    let x_dev = upload_bf16(dev, &x);
    let y = DeviceBuf::alloc(dev, S * N * 2).unwrap();
    check_rc(unsafe {
        breadgin_kernels::breadgin_qhc_up_i8(
            x_dev.as_ptr(), q.as_ptr(), s.as_ptr(), y.as_mut_ptr(),
            S as i32, N as i32, K as i32,
        )
    });
    sync_device().unwrap();
    let y_gpu = download_bf16(&y, S * N);

    let mut max_rel = 0.0f32;
    let mut max_rel_noflip = 0.0f32;
    for m in 0..S {
        for r in 0..N {
            // CPU ref mirrors the FUSED epilogue: f32 dot (dequantized bf16
            // weights) -> sigmoid -> ONE bf16 round.
            let dot: f32 = x[m * K..(m + 1) * K]
                .iter()
                .zip((0..K).map(|kk| round_bf16(qv[r * K + kk] as f32 * sv[r * gq + kk / 128])))
                .map(|(a, b)| a * b)
                .sum();
            let cpu_f32 = 1.0 / (1.0 + (-dot).exp());
            let cpu = round_bf16(cpu_f32);
            let g = y_gpu[m * N + r];
            max_rel = max_rel.max(rel_err(g, cpu));
            // One-bf16-ulp allowance: with 65536 outputs the GPU f32 sum and
            // the CPU f32 sum (different accumulation order) occasionally
            // straddle a bf16 rounding boundary -> a full-ulp step (~0.4-0.8%
            // relative), a rounding artifact, NOT quantization error (same
            // convention as quant_error_bound's informational bf16 metric).
            // Gate the BEYOND-one-ulp relative error at 5e-3.
            if (g - cpu_f32).abs() > bf16_ulp(cpu_f32) {
                max_rel_noflip = max_rel_noflip.max(rel_err(g, cpu));
            }
        }
    }
    println!(
        "up int8: max_rel = {max_rel:.6} (informational, ulp-flip artifact possible); beyond-one-ulp = {max_rel_noflip:.6} (gate <= 5e-3)"
    );
    assert!(max_rel_noflip <= 5e-3, "up int8 beyond-one-ulp max_rel {max_rel_noflip} > 5e-3");
}

/// One bf16 ulp of v (mantissa 7 explicit bits): 2^(floor(log2|v|) - 7).
fn bf16_ulp(v: f32) -> f32 {
    if v == 0.0 {
        return f32::MIN_POSITIVE;
    }
    let a = v.abs();
    2.0f32.powi(a.log2().floor() as i32 - 7)
}

// ===========================================================================
// 5. TEMPORARY per-kernel micro-bench (#[ignore]; run explicitly)
// ===========================================================================

#[test]
#[ignore]
fn bench_kernels() -> Result<(), String> {
    let dev = setup();
    const N_DOWN: usize = 256;
    const N_INJ: usize = 16;
    const N_UP: usize = 8192;
    const K: usize = 8192;
    const KUP: usize = 256;
    const S: usize = 8;
    const DIV: f32 = 4.0;

    let mut rng = Rng::state();
    let x: Vec<f32> = (0..S * K).map(|_| round_bf16(rng.next_f32() * 0.5)).collect();
    let w_down: Vec<f32> = (0..N_DOWN * K).map(|_| round_bf16(rng.next_f32() * 0.7)).collect();
    let w_inj: Vec<f32> = (0..N_INJ * K).map(|_| round_bf16(rng.next_f32() * 0.7)).collect();
    let w_up: Vec<f32> = (0..N_UP * KUP).map(|_| round_bf16(rng.next_f32() * 0.7)).collect();
    let (q_down, s_down, _, _) = gpu_quantize(dev, &w_down, N_DOWN, K);
    let (q_inj, s_inj, _, _) = gpu_quantize(dev, &w_inj, N_INJ, K);
    let (q_up, s_up, _, _) = gpu_quantize(dev, &w_up, N_UP, KUP);
    let x_dev = upload_bf16(dev, &x);
    let normed = DeviceBuf::alloc(dev, S * K * 2).unwrap();
    let hc_norm_w = upload_bf16(dev, &vec![0.05f32; K]);
    let low = DeviceBuf::alloc(dev, S * N_DOWN * 2).unwrap();
    let inj = DeviceBuf::alloc(dev, S * N_INJ * 2).unwrap();
    let mixw = DeviceBuf::alloc(dev, S * N_UP * 2).unwrap();
    let mixed = DeviceBuf::alloc(dev, S * 2048 * 2).unwrap();
    let part = DeviceBuf::alloc(dev, 8 * S * (N_DOWN + N_INJ) * 4).unwrap();

    const ITERS: usize = 2000;
    macro_rules! bench {
        ($name:expr, $body:expr) => {{
            // warmup
            for _ in 0..100 { $body; }
            sync_device().unwrap();
            let t0 = std::time::Instant::now();
            for _ in 0..ITERS { $body; }
            sync_device().unwrap();
            let us = t0.elapsed().as_secs_f64() * 1e6 / ITERS as f64;
            println!("{}: {:.2} us", $name, us);
        }};
    }

    unsafe {
        bench!("down_inj_splitk(normfused)", {
            breadgin_kernels::breadgin_qhc_down_inj_i8_splitk(
                x_dev.as_ptr(), hc_norm_w.as_ptr(),
                q_down.as_ptr(), s_down.as_ptr(),
                q_inj.as_ptr(), s_inj.as_ptr(),
                part.as_mut_ptr(), low.as_mut_ptr(), inj.as_mut_ptr(),
                S as i32, K as i32, 1, DIV, 4, 1e-6,
            )
        });
        bench!("up_i8", {
            breadgin_kernels::breadgin_qhc_up_i8(
                low.as_ptr(), q_up.as_ptr(), s_up.as_ptr(), mixw.as_mut_ptr(),
                S as i32, N_UP as i32, KUP as i32,
            )
        });
        bench!("mix_mean_norm", {
            breadgin_kernels::breadgin_qhc_mix_mean_norm(
                mixw.as_ptr(), x_dev.as_ptr(), hc_norm_w.as_ptr(), mixed.as_mut_ptr(),
                S as i32, 4, 2048, 1e-6,
            )
        });
        bench!("FULL_CHAIN", {
            check_rc(breadgin_kernels::breadgin_qhc_down_inj_i8_splitk(
                x_dev.as_ptr(), hc_norm_w.as_ptr(),
                q_down.as_ptr(), s_down.as_ptr(),
                q_inj.as_ptr(), s_inj.as_ptr(),
                part.as_mut_ptr(), low.as_mut_ptr(), inj.as_mut_ptr(),
                S as i32, K as i32, 1, DIV, 4, 1e-6,
            ));
            check_rc(breadgin_kernels::breadgin_qhc_up_i8(
                low.as_ptr(), q_up.as_ptr(), s_up.as_ptr(), mixw.as_mut_ptr(),
                S as i32, N_UP as i32, KUP as i32,
            ));
            check_rc(breadgin_kernels::breadgin_qhc_mix_mean_norm(
                mixw.as_ptr(), x_dev.as_ptr(), hc_norm_w.as_ptr(), mixed.as_mut_ptr(),
                S as i32, 4, 2048, 1e-6,
            ));
        });
    }
    Ok(())
}

// ===========================================================================
// 4. up int8 determinism (run-to-run bitwise) + S-invariance (S=1 vs S=8 rows)
// ===========================================================================

#[test]
fn up_determinism_and_s_invariance() {
    let dev = setup();
    const N: usize = 8192;
    const K: usize = 256;
    const S: usize = 8;

    let mut rng = Rng::state();
    let x: Vec<f32> = (0..S * K).map(|_| round_bf16(rng.next_f32() * 0.5)).collect();
    let w: Vec<f32> = (0..N * K).map(|_| round_bf16(rng.next_f32() * 0.7)).collect();

    let (q, s, _qv, _sv) = gpu_quantize(dev, &w, N, K);
    let x_dev = upload_bf16(dev, &x);

    let run = |x_dev: &DeviceBuf, s_rows: usize, out: &mut DeviceBuf| {
        check_rc(unsafe {
            breadgin_kernels::breadgin_qhc_up_i8(
                x_dev.as_ptr(), q.as_ptr(), s.as_ptr(), out.as_mut_ptr(),
                s_rows as i32, N as i32, K as i32,
            )
        });
        sync_device().unwrap();
    };

    let mut y_a = DeviceBuf::alloc(dev, S * N * 2).unwrap();
    let mut y_b = DeviceBuf::alloc(dev, S * N * 2).unwrap();
    run(&x_dev, S, &mut y_a);
    run(&x_dev, S, &mut y_b);
    let ya = download_bf16(&y_a, S * N);
    let yb = download_bf16(&y_b, S * N);
    assert_eq!(ya, yb, "run-to-run determinism broken");

    // S-invariance: row 0 of the S=8 launch must be bitwise identical to the
    // S=1 launch of the same token (per-row mma accumulation is M-invariant).
    let x1_dev = upload_bf16(dev, &x[..K]);
    let mut y1 = DeviceBuf::alloc(dev, N * 2).unwrap();
    run(&x1_dev, 1, &mut y1);
    let y1v = download_bf16(&y1, N);
    for r in 0..N {
        assert_eq!(ya[r], y1v[r], "S-invariance broken at row {r}: S=8 {} vs S=1 {}", ya[r], y1v[r]);
    }
    println!("up int8 determinism + S-invariance: bitwise OK (N={N}, K={K})");
}
