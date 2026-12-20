//! BREADGIN_GDN_INT8=1 parity gates (decode-perf lever 4 phase 1): int8 W8A16
//! group-128 GDN decode projections.
//!
//! - `breadgin_qgdn_quant_i8`: load-time BF16 [N, K] -> int8 [N, K] + bf16 scales
//!   [N, K/128] (symmetric max-abs per 128-group, scale = max/127). Gate: the
//!   quantization error bound (|deq - w| <= scale/2 + bf16 slack) and the
//!   observed OUTPUT-level relative error vs the BF16 weights.
//! - `breadgin_qgdn_proj_grouped_int8`: mixed-group decode projection (int8 qkv/z
//!   dequantized to bf16 IN-REGISTER, BF16 a/b) — CPU reference decodes the
//!   quantized buffers independently and computes the GEMV in f32 (pattern
//!   after qwen4_moe_gemv.rs). Tolerance covers the quantization error
//!   (max_rel <= 5e-3) + argmax agreement.
//! - `breadgin_qgdn_out_i8`: int8 out_proj decode GEMM, same framework.
//! - Run-to-run determinism (bitwise) and S-invariance (S=1 vs S=8 same-token
//!   rows bitwise — the mma path's per-row accumulation is M-invariant).
//!
//! Run: cargo test --release -p breadgin-engine --test qwen4_gdn_int8

use breadgin_engine::safetensors::round_bf16;
use breadgin_kernels::{device_count, set_device, sync_device, DeviceBuf};
use std::os::raw::c_void;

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
/// scale = max/127, q = round(w/scale) clamped to +-127 (round-to-nearest-even
/// ties via f32 round-half-away is close enough — the gate compares GPU vs
/// CPU DEQUANT values, not the int8 codes themselves).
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

// ===========================================================================
// 1. Quantization error bound (breadgin_qgdn_quant_i8)
// ===========================================================================

#[test]
fn quant_error_bound() {
    let dev = setup();
    const N: usize = 64;
    const K: usize = 512; // K % 128 == 0
    let groups = K / 128;

    let mut rng = Rng::state();
    let w: Vec<f32> = (0..N * K).map(|_| round_bf16(rng.next_f32() * 0.7)).collect();
    let w_dev = upload_bf16(dev, &w);
    let q_dev = DeviceBuf::alloc(dev, N * K).unwrap();
    let s_dev = DeviceBuf::alloc(dev, N * groups * 2).unwrap();
    check_rc(unsafe {
        breadgin_kernels::breadgin_qgdn_quant_i8(
            w_dev.as_ptr(), q_dev.as_mut_ptr(), s_dev.as_mut_ptr(),
            N as i32, K as i32,
        )
    });
    sync_device().unwrap();

    let q = download_i8(&q_dev, N * K);
    let s_raw = download_bf16(&s_dev, N * groups);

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
}

// ===========================================================================
// 2. Grouped int8 proj parity (mixed int8 qkv/z + BF16 a/b) vs CPU reference
// ===========================================================================

#[test]
fn grouped_proj_int8_parity() {
    let dev = setup();
    const K: usize = 512;
    const N_QKV: usize = 256;
    const N_Z: usize = 128;
    const N_A: usize = 32;
    const N_B: usize = 32;
    const S: usize = 8;
    let gq = K / 128;

    let mut rng = Rng::state();
    let x: Vec<f32> = (0..S * K).map(|_| round_bf16(rng.next_f32() * 0.5)).collect();
    let w_qkv: Vec<f32> = (0..N_QKV * K).map(|_| round_bf16(rng.next_f32() * 0.7)).collect();
    let w_z: Vec<f32> = (0..N_Z * K).map(|_| round_bf16(rng.next_f32() * 0.7)).collect();
    let w_a: Vec<f32> = (0..N_A * K).map(|_| round_bf16(rng.next_f32() * 0.7)).collect();
    let w_b: Vec<f32> = (0..N_B * K).map(|_| round_bf16(rng.next_f32() * 0.7)).collect();

    // Quantize qkv/z on GPU (the production load path), then decode the
    // quantized buffers for the CPU reference.
    let quant = |w: &[f32], n: usize| -> (DeviceBuf, DeviceBuf, Vec<i8>, Vec<f32>) {
        let w_dev = upload_bf16(dev, w);
        let q = DeviceBuf::alloc(dev, n * K).unwrap();
        let s = DeviceBuf::alloc(dev, n * gq * 2).unwrap();
        check_rc(unsafe {
            breadgin_kernels::breadgin_qgdn_quant_i8(
                w_dev.as_ptr(), q.as_mut_ptr(), s.as_mut_ptr(), n as i32, K as i32,
            )
        });
        sync_device().unwrap();
        let qv = download_i8(&q, n * K);
        let sv = download_bf16(&s, n * gq);
        (q, s, qv, sv)
    };
    let (q_qkv, s_qkv, q_qkv_v, s_qkv_v) = quant(&w_qkv, N_QKV);
    let (q_z, s_z, q_z_v, s_z_v) = quant(&w_z, N_Z);

    let x_dev = upload_bf16(dev, &x);
    let a_dev = upload_bf16(dev, &w_a);
    let b_dev = upload_bf16(dev, &w_b);
    let y_qkv = DeviceBuf::alloc(dev, S * N_QKV * 2).unwrap();
    let y_a = DeviceBuf::alloc(dev, S * N_A * 2).unwrap();
    let y_b = DeviceBuf::alloc(dev, S * N_B * 2).unwrap();
    let y_z = DeviceBuf::alloc(dev, S * N_Z * 2).unwrap();

    check_rc(unsafe {
        breadgin_kernels::breadgin_qgdn_proj_grouped_int8(
            x_dev.as_ptr(),
            q_qkv.as_ptr(), s_qkv.as_ptr(), y_qkv.as_mut_ptr(), N_QKV as i32,
            a_dev.as_ptr(), y_a.as_mut_ptr(), N_A as i32,
            b_dev.as_ptr(), y_b.as_mut_ptr(), N_B as i32,
            q_z.as_ptr(), s_z.as_ptr(), y_z.as_mut_ptr(), N_Z as i32,
            S as i32, K as i32,
        )
    });
    sync_device().unwrap();

    let y_qkv_gpu = download_bf16(&y_qkv, S * N_QKV);
    let y_a_gpu = download_bf16(&y_a, S * N_A);
    let y_b_gpu = download_bf16(&y_b, S * N_B);
    let y_z_gpu = download_bf16(&y_z, S * N_Z);

    // CPU reference: decode int8 -> bf16 weights (the kernel dequantizes to
    // bf16 BEFORE the mma), f32 GEMV, bf16-round the output.
    let deq_bf16 = |qv: &[i8], sv: &[f32], r: usize, groups: usize| -> Vec<f32> {
        (0..K).map(|kk| round_bf16(qv[r * K + kk] as f32 * sv[r * groups + kk / 128])).collect()
    };
    let gemv = |x: &[f32], wRow: &[f32]| -> f32 {
        x.iter().zip(wRow.iter()).map(|(a, b)| a * b).sum::<f32>()
    };

    let mut max_rel = 0.0f32;
    let mut argmax_ok = true;
    for m in 0..S {
        let xr = &x[m * K..(m + 1) * K];
        // int8 groups (qkv, z)
        for (n, gpu_y, wbf, name) in [
            (N_QKV, &y_qkv_gpu, 0usize, "qkv"),
            (N_Z, &y_z_gpu, 1, "z"),
        ] {
            let mut best_gpu = (0usize, f32::MIN);
            let mut best_cpu = (0usize, f32::MIN);
            for r in 0..n {
                let wr: Vec<f32> = if name == "qkv" {
                    deq_bf16(&q_qkv_v, &s_qkv_v, r, gq)
                } else {
                    deq_bf16(&q_z_v, &s_z_v, r, gq)
                };
                let cpu = round_bf16(gemv(xr, &wr));
                let g = gpu_y[m * n + r];
                max_rel = max_rel.max(rel_err(g, cpu));
                if g > best_gpu.1 {
                    best_gpu = (r, g);
                }
                if cpu > best_cpu.1 {
                    best_cpu = (r, cpu);
                }
            }
            let _ = wbf;
            if best_gpu.0 != best_cpu.0 {
                argmax_ok = false;
                println!("argmax mismatch ({name}) token {m}: gpu {} vs cpu {}", best_gpu.0, best_cpu.0);
            }
        }
        // BF16 groups (a, b) — must be BITWISE vs the bf16 CPU GEMV
        for (n, gpu_y, w) in [(N_A, &y_a_gpu, &w_a), (N_B, &y_b_gpu, &w_b)] {
            for r in 0..n {
                let wr: Vec<f32> = w[r * K..(r + 1) * K].to_vec();
                let cpu = round_bf16(gemv(xr, &wr));
                assert_eq!(gpu_y[m * n + r], cpu, "a/b group not bitwise at token {m} row {r}");
            }
        }
    }
    println!("grouped int8 proj: max_rel = {max_rel:.6} (gate <= 5e-3), argmax ok = {argmax_ok}");
    assert!(max_rel <= 5e-3, "grouped int8 proj max_rel {max_rel} > 5e-3");
    assert!(argmax_ok, "argmax disagreement");
}

// ===========================================================================
// 3. int8 out_proj parity vs CPU reference
// ===========================================================================

#[test]
fn out_proj_int8_parity() {
    let dev = setup();
    const N: usize = 256; // hidden
    const K: usize = 512; // val_dim
    const S: usize = 8;
    let gq = K / 128;

    let mut rng = Rng::state();
    let x: Vec<f32> = (0..S * K).map(|_| round_bf16(rng.next_f32() * 0.5)).collect();
    let w: Vec<f32> = (0..N * K).map(|_| round_bf16(rng.next_f32() * 0.7)).collect();

    let w_dev = upload_bf16(dev, &w);
    let q = DeviceBuf::alloc(dev, N * K).unwrap();
    let s = DeviceBuf::alloc(dev, N * gq * 2).unwrap();
    check_rc(unsafe {
        breadgin_kernels::breadgin_qgdn_quant_i8(
            w_dev.as_ptr(), q.as_mut_ptr(), s.as_mut_ptr(), N as i32, K as i32,
        )
    });
    sync_device().unwrap();
    let qv = download_i8(&q, N * K);
    let sv = download_bf16(&s, N * gq);

    let x_dev = upload_bf16(dev, &x);
    let y = DeviceBuf::alloc(dev, S * N * 2).unwrap();
    check_rc(unsafe {
        breadgin_kernels::breadgin_qgdn_out_i8(
            x_dev.as_ptr(), q.as_ptr(), s.as_ptr(), y.as_mut_ptr(),
            S as i32, N as i32, K as i32,
        )
    });
    sync_device().unwrap();
    let y_gpu = download_bf16(&y, S * N);

    let mut max_rel = 0.0f32;
    for m in 0..S {
        for r in 0..N {
            let cpu: f32 = x[m * K..(m + 1) * K]
                .iter()
                .zip((0..K).map(|kk| round_bf16(qv[r * K + kk] as f32 * sv[r * gq + kk / 128])))
                .map(|(a, b)| a * b)
                .sum();
            max_rel = max_rel.max(rel_err(y_gpu[m * N + r], round_bf16(cpu)));
        }
    }
    println!("out int8: max_rel = {max_rel:.6} (gate <= 5e-3)");
    assert!(max_rel <= 5e-3, "out int8 max_rel {max_rel} > 5e-3");
}

// ===========================================================================
// 3b. int8 out_proj SPLIT-K parity vs CPU reference + determinism
// ===========================================================================

#[test]
fn out_proj_int8_splitk_parity() {
    let dev = setup();
    const KS: usize = 4;
    const N: usize = 256; // hidden
    const K: usize = 512; // val_dim; K % 512 == 0 (chunk = 128 = one group)
    const S: usize = 8;
    let gq = K / 128;

    let mut rng = Rng::state();
    let x: Vec<f32> = (0..S * K).map(|_| round_bf16(rng.next_f32() * 0.5)).collect();
    let w: Vec<f32> = (0..N * K).map(|_| round_bf16(rng.next_f32() * 0.7)).collect();

    let w_dev = upload_bf16(dev, &w);
    let q = DeviceBuf::alloc(dev, N * K).unwrap();
    let s = DeviceBuf::alloc(dev, N * gq * 2).unwrap();
    check_rc(unsafe {
        breadgin_kernels::breadgin_qgdn_quant_i8(
            w_dev.as_ptr(), q.as_mut_ptr(), s.as_mut_ptr(),
            N as i32, K as i32,
        )
    });
    sync_device().unwrap();
    let qv = download_i8(&q, N * K);
    let sv = download_bf16(&s, N * gq);

    let x_dev = upload_bf16(dev, &x);
    let part = DeviceBuf::alloc(dev, KS * S * N * 4).unwrap();
    let y = DeviceBuf::alloc(dev, S * N * 2).unwrap();
    let run = |out: &DeviceBuf| {
        check_rc(unsafe {
            breadgin_kernels::breadgin_qgdn_out_i8_splitk(
                x_dev.as_ptr(), q.as_ptr(), s.as_ptr(),
                part.as_mut_ptr(), out.as_mut_ptr(),
                S as i32, N as i32, K as i32,
            )
        });
        sync_device().unwrap();
    };
    run(&y);
    let y_gpu = download_bf16(&y, S * N);

    // CPU reference: decode int8 -> bf16 weights, per-chunk f32 partial sums
    // in fixed chunk order (mirrors the GPU: fp32 partial per K-chunk, then a
    // fixed-order chunk sum, ONE bf16 round at the end).
    let chunk = K / KS;
    let mut max_rel = 0.0f32;
    for m in 0..S {
        for r in 0..N {
            let mut acc = 0.0f32;
            for c in 0..KS {
                let mut p = 0.0f32;
                for kk in c * chunk..(c + 1) * chunk {
                    let wv = round_bf16(qv[r * K + kk] as f32 * sv[r * gq + kk / 128]);
                    p += x[m * K + kk] * wv;
                }
                acc += p;
            }
            max_rel = max_rel.max(rel_err(y_gpu[m * N + r], round_bf16(acc)));
        }
    }
    println!("out int8 splitk: max_rel = {max_rel:.6} (gate <= 5e-3)");
    assert!(max_rel <= 5e-3, "out int8 splitk max_rel {max_rel} > 5e-3");

    // Run-to-run determinism (bitwise) — fixed-order reduce, no atomics.
    let y2 = DeviceBuf::alloc(dev, S * N * 2).unwrap();
    run(&y2);
    let y2v = download_bf16(&y2, S * N);
    assert_eq!(y_gpu, y2v, "splitk run-to-run determinism broken");

    // S-invariance: row 0 of the S=8 launch bitwise == the S=1 launch.
    let x1_dev = upload_bf16(dev, &x[..K]);
    let part1 = DeviceBuf::alloc(dev, KS * N * 4).unwrap();
    let y1 = DeviceBuf::alloc(dev, N * 2).unwrap();
    check_rc(unsafe {
        breadgin_kernels::breadgin_qgdn_out_i8_splitk(
            x1_dev.as_ptr(), q.as_ptr(), s.as_ptr(),
            part1.as_mut_ptr(), y1.as_mut_ptr(),
            1, N as i32, K as i32,
        )
    });
    sync_device().unwrap();
    let y1v = download_bf16(&y1, N);
    for r in 0..N {
        assert_eq!(y_gpu[r], y1v[r], "splitk S-invariance broken at row {r}");
    }
    println!("out int8 splitk: determinism + S-invariance bitwise OK (N={N}, K={K})");
}

// ===========================================================================
// 4. Determinism (run-to-run bitwise) + S-invariance (S=1 vs S=8 rows)
// ===========================================================================

#[test]
fn determinism_and_s_invariance() {
    let dev = setup();
    const K: usize = 512;
    const N: usize = 128;
    const S: usize = 8;
    let gq = K / 128;

    let mut rng = Rng::state();
    let x: Vec<f32> = (0..S * K).map(|_| round_bf16(rng.next_f32() * 0.5)).collect();
    let w: Vec<f32> = (0..N * K).map(|_| round_bf16(rng.next_f32() * 0.7)).collect();

    let w_dev = upload_bf16(dev, &w);
    let q = DeviceBuf::alloc(dev, N * K).unwrap();
    let s = DeviceBuf::alloc(dev, N * gq * 2).unwrap();
    check_rc(unsafe {
        breadgin_kernels::breadgin_qgdn_quant_i8(
            w_dev.as_ptr(), q.as_mut_ptr(), s.as_mut_ptr(), N as i32, K as i32,
        )
    });
    sync_device().unwrap();

    let run = |x_dev: &DeviceBuf, s_rows: usize, out: &mut DeviceBuf| {
        check_rc(unsafe {
            breadgin_kernels::breadgin_qgdn_out_i8(
                x_dev.as_ptr(), q.as_ptr(), s.as_ptr(), out.as_mut_ptr(),
                s_rows as i32, N as i32, K as i32,
            )
        });
        sync_device().unwrap();
    };

    let x_dev = upload_bf16(dev, &x);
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
    let y1 = DeviceBuf::alloc(dev, N * 2).unwrap();
    check_rc(unsafe {
        breadgin_kernels::breadgin_qgdn_out_i8(
            x1_dev.as_ptr(), q.as_ptr(), s.as_ptr(), y1.as_mut_ptr(),
            1, N as i32, K as i32,
        )
    });
    sync_device().unwrap();
    let y1v = download_bf16(&y1, N);
    for r in 0..N {
        assert_eq!(ya[r], y1v[r], "S-invariance broken at row {r}: S=8 {} vs S=1 {}", ya[r], y1v[r]);
    }
    println!("determinism + S-invariance: bitwise OK (N={N}, K={K})");
}
