//! Persistent fused MoE decode kernel gate (BREADGIN_MOE_PERSIST=1, lever 1 of
//! the qwen4 decode-perf campaign): `breadgin_qwen4_moe_gemv_persist` (ONE launch
//! per MoE layer) cross-checked against the existing 3-launch GEMV path
//! `breadgin_qwen4_moe_gemv` (tolerance — different accumulation grouping, same
//! fixed-order FP32 discipline), plus run-to-run bitwise determinism and the
//! S-invariance contract (a token's output row is bitwise identical whether
//! it runs alone at S=1 or batched at S=8, given the same topk_idx/topk_w).
//! The S-invariance runs share ONE counter buffer across calls, which also
//! exercises the kernel's device-side end-of-launch counter self-reset.
//!
//! Run: cargo test --release -p breadgin-engine --test qwen4_moe_persist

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

fn upload_bf16(dev: i32, v: &[f32]) -> DeviceBuf {
    DeviceBuf::from_bytes(dev, &f32_to_bf16_bytes(v)).unwrap()
}
fn upload_i32(dev: i32, v: &[i32]) -> DeviceBuf {
    let mut raw = Vec::with_capacity(v.len() * 4);
    for &x in v {
        raw.extend_from_slice(&x.to_le_bytes());
    }
    DeviceBuf::from_bytes(dev, &raw).unwrap()
}
fn upload_f32(dev: i32, v: &[f32]) -> DeviceBuf {
    let mut raw = Vec::with_capacity(v.len() * 4);
    for &x in v {
        raw.extend_from_slice(&x.to_le_bytes());
    }
    DeviceBuf::from_bytes(dev, &raw).unwrap()
}
fn download_f32(buf: &DeviceBuf, n: usize) -> Vec<f32> {
    let mut raw = vec![0u8; n * 4];
    buf.copy_to_host(&mut raw).unwrap();
    raw.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

// ===========================================================================
// MoE persistent kernel: GEMV cross-check + determinism + S-invariance
// ===========================================================================

const D: usize = 2048; // hidden size (K of gate/up) — production-like (K_groups=16)
const NINTER: usize = 512; // moe intermediate (K of down)
const EXPERTS: usize = 16;
const TOPK: usize = 8;
const S: usize = 8;

/// Random W4 packed [N, K/8] i32 (nibbles 0..15) + bf16 scales [N, K/128],
/// repacked through the production `breadgin_repack_w4a16_marlin` (same recipe as
/// qwen4_moe_gemv.rs).
fn make_expert(dev: i32, rng: &mut Rng, n: usize, k: usize) -> (DeviceBuf, DeviceBuf) {
    let k_words = k / 8;
    let k_groups = k / 128;
    let mut w_in: Vec<i32> = Vec::with_capacity(n * k_words);
    for _ in 0..n * k_words {
        let mut word = 0u32;
        for b in 0..8 {
            let nib = ((rng.next_f32().abs() * 16.0) as u32).min(15);
            word |= nib << (b * 4);
        }
        w_in.push(word as i32);
    }
    let scales: Vec<f32> = (0..n * k_groups).map(|_| 0.05 + 0.1 * rng.next_f32().abs()).collect();

    let w_in_buf = upload_i32(dev, &w_in);
    let s_in_buf = upload_bf16(dev, &scales);
    let w_out = DeviceBuf::alloc(dev, (n / 16) * k_groups * 64 * 16).unwrap();
    let s_out = DeviceBuf::alloc(dev, n * k_groups * 2).unwrap();
    let rc = unsafe {
        breadgin_kernels::breadgin_repack_w4a16_marlin(
            w_in_buf.as_i32_ptr(), s_in_buf.as_ptr(),
            w_out.as_mut_ptr(), s_out.as_mut_ptr(),
            n as i32, k as i32,
        )
    };
    check_rc(rc);
    (w_out, s_out)
}

#[test]
fn qwen4_moe_persist_parity_determinism_s_invariance() {
    let dev = setup();
    let mut rng = Rng::state();

    // Per-expert repacked weights + device pointer tables.
    let mut gate_w = Vec::new();
    let mut gate_s = Vec::new();
    let mut up_w = Vec::new();
    let mut up_s = Vec::new();
    let mut down_w = Vec::new();
    let mut down_s = Vec::new();
    for _ in 0..EXPERTS {
        let (w, s) = make_expert(dev, &mut rng, NINTER, D); // gate: [NINTER, D]
        gate_w.push(w);
        gate_s.push(s);
        let (w, s) = make_expert(dev, &mut rng, NINTER, D); // up: [NINTER, D]
        up_w.push(w);
        up_s.push(s);
        let (w, s) = make_expert(dev, &mut rng, D, NINTER); // down: [D, NINTER]
        down_w.push(w);
        down_s.push(s);
    }
    let to_ptr = |b: &DeviceBuf| b.as_ptr() as *const c_void;
    let gp_buf = DeviceBuf::from_ptrs(dev, &gate_w.iter().map(to_ptr).collect::<Vec<_>>()).unwrap();
    let gs_buf = DeviceBuf::from_ptrs(dev, &gate_s.iter().map(to_ptr).collect::<Vec<_>>()).unwrap();
    let up_buf = DeviceBuf::from_ptrs(dev, &up_w.iter().map(to_ptr).collect::<Vec<_>>()).unwrap();
    let us_buf = DeviceBuf::from_ptrs(dev, &up_s.iter().map(to_ptr).collect::<Vec<_>>()).unwrap();
    let dp_buf = DeviceBuf::from_ptrs(dev, &down_w.iter().map(to_ptr).collect::<Vec<_>>()).unwrap();
    let ds_buf = DeviceBuf::from_ptrs(dev, &down_s.iter().map(to_ptr).collect::<Vec<_>>()).unwrap();

    // Inputs: X [S, D] bf16, topk idx/w [S, TOPK].
    let x: Vec<f32> = (0..S * D).map(|_| rng.next_f32() * 0.5).collect();
    let x_buf = upload_bf16(dev, &x);
    let idx: Vec<i32> = (0..S * TOPK)
        .map(|_| ((rng.next_f32().abs() * EXPERTS as f32) as usize) % EXPERTS)
        .map(|v| v as i32)
        .collect();
    let wts: Vec<f32> = (0..S * TOPK).map(|_| 0.1 + rng.next_f32().abs() * 0.4).collect();
    let idx_buf = upload_i32(dev, &idx);
    let wts_buf = upload_f32(dev, &wts);

    // Scratch (same contract as the GEMV path) + ONE shared counter buffer
    // for every persist call below (exercises the device-side self-reset).
    let inter = DeviceBuf::alloc(dev, S * TOPK * NINTER * 2).unwrap();
    let partials = DeviceBuf::alloc(dev, S * TOPK * D * 4).unwrap();
    // NaN sentinel: poison partials before EVERY kernel invocation and assert
    // none remain after — proves every element of the [S*topk, K] scratch was
    // written (the fold reads whole rows; unwritten elements would survive as
    // NaN and silently corrupt the output, since production alloc is not
    // zeroed). n = number of f32 elements the run under test must cover
    // (S*TOPK*D for S=8 runs; TOPK*D for the S=1 run, which only writes its
    // own 8 slot rows).
    let nan_bytes: Vec<u8> = (0..S * TOPK * D)
        .flat_map(|_| f32::NAN.to_le_bytes())
        .collect();
    let poison_partials = |p: &DeviceBuf| p.copy_from_host(&nan_bytes).unwrap();
    let assert_partials_full = |p: &DeviceBuf, n: usize| {
        for (i, v) in download_f32(p, n).iter().enumerate() {
            assert!(!v.is_nan(), "partials[{i}] unwritten (NaN sentinel survived)");
        }
    };
    let ctr = DeviceBuf::alloc_zeroed(dev, 256 * 4).unwrap();
    let mut y_gemv = DeviceBuf::alloc(dev, S * D * 4).unwrap();
    let mut y_persist_a = DeviceBuf::alloc(dev, S * D * 4).unwrap();
    let mut y_persist_b = DeviceBuf::alloc(dev, S * D * 4).unwrap();

    let run_gemv = |y: &mut DeviceBuf| unsafe {
        check_rc(breadgin_kernels::breadgin_qwen4_moe_gemv(
            x_buf.as_ptr(), idx_buf.as_i32_ptr(), wts_buf.as_f32_ptr(),
            gp_buf.as_ptr_array(), gs_buf.as_ptr_array(),
            up_buf.as_ptr_array(), us_buf.as_ptr_array(),
            dp_buf.as_ptr_array(), ds_buf.as_ptr_array(),
            inter.as_mut_ptr(), partials.as_f32_mut_ptr(), y.as_f32_mut_ptr(),
            S as i32, TOPK as i32, D as i32, NINTER as i32, 0.0,
        ));
    };
    let run_persist = |y: &mut DeviceBuf| unsafe {
        check_rc(breadgin_kernels::breadgin_qwen4_moe_gemv_persist(
            x_buf.as_ptr(), idx_buf.as_i32_ptr(), wts_buf.as_f32_ptr(),
            gp_buf.as_ptr_array(), gs_buf.as_ptr_array(),
            up_buf.as_ptr_array(), us_buf.as_ptr_array(),
            dp_buf.as_ptr_array(), ds_buf.as_ptr_array(),
            inter.as_mut_ptr(), partials.as_f32_mut_ptr(), y.as_f32_mut_ptr(),
            ctr.as_mut_ptr() as *mut u32,
            S as i32, TOPK as i32, D as i32, NINTER as i32, 0.0,
        ));
    };

    poison_partials(&partials);
    run_gemv(&mut y_gemv);
    poison_partials(&partials);
    run_persist(&mut y_persist_a);
    poison_partials(&partials);
    run_persist(&mut y_persist_b); // determinism: bitwise (also reuses ctr)
    sync_device().unwrap();
    assert_partials_full(&partials, S * TOPK * D);

    let yg = download_f32(&y_gemv, S * D);
    let ya = download_f32(&y_persist_a, S * D);
    let yb = download_f32(&y_persist_b, S * D);

    // 2. Run-to-run determinism: bitwise identical across persist runs.
    assert_eq!(ya, yb, "persist kernel not run-to-run deterministic");

    // 1. Cross-check vs the existing GEMV path (different accumulation
    // grouping -> tolerance; argmax must agree).
    let mut max_rel = 0.0f64;
    let mut argmax_agree = 0;
    for srow in 0..S {
        let row_g = &yg[srow * D..(srow + 1) * D];
        let row_a = &ya[srow * D..(srow + 1) * D];
        let am = row_g.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0;
        let aa = row_a.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0;
        if am == aa {
            argmax_agree += 1;
        }
        for (g, a) in row_g.iter().zip(row_a.iter()) {
            let denom = g.abs().max(a.abs()).max(1e-6);
            max_rel = max_rel.max((g - a).abs() as f64 / denom as f64);
        }
    }
    println!("persist vs GEMV: max_rel={max_rel:.3e} argmax_agree={argmax_agree}/{S}");
    assert!(max_rel < 2e-2, "persist vs GEMV rel err {max_rel} >= 2e-2");
    assert_eq!(argmax_agree, S, "persist argmax disagreement vs GEMV");

    // 3. S-invariance: token 0's output row bitwise identical at S=1 vs S=8
    // (same x/idx/w for that token; the S=1 call reuses the SAME ctr buffer,
    // relying on the kernel's end-of-launch self-reset).
    let x1_buf = upload_bf16(dev, &x[..D]);
    let idx1_buf = upload_i32(dev, &idx[..TOPK]);
    let wts1_buf = upload_f32(dev, &wts[..TOPK]);
    let y_s1 = DeviceBuf::alloc(dev, D * 4).unwrap();
    poison_partials(&partials);
    unsafe {
        check_rc(breadgin_kernels::breadgin_qwen4_moe_gemv_persist(
            x1_buf.as_ptr(), idx1_buf.as_i32_ptr(), wts1_buf.as_f32_ptr(),
            gp_buf.as_ptr_array(), gs_buf.as_ptr_array(),
            up_buf.as_ptr_array(), us_buf.as_ptr_array(),
            dp_buf.as_ptr_array(), ds_buf.as_ptr_array(),
            inter.as_mut_ptr(), partials.as_f32_mut_ptr(), y_s1.as_f32_mut_ptr(),
            ctr.as_mut_ptr() as *mut u32,
            1, TOPK as i32, D as i32, NINTER as i32, 0.0,
        ));
    }
    sync_device().unwrap();
    assert_partials_full(&partials, TOPK * D); // S=1 writes only its 8 slot rows
    let y1 = download_f32(&y_s1, D);
    assert_eq!(y1[..], ya[..D], "S-invariance violated: token 0 row differs between S=1 and S=8");
    println!("S-invariance: token 0 row bitwise identical at S=1 vs S=8");
}
