//! Production-shape A/B benchmark: persistent fused MoE decode kernel
//! (`breadgin_qwen4_moe_gemv_persist`, ONE launch/layer) vs the 3-launch GEMV
//! path (`breadgin_qwen4_moe_gemv`) at verify batch sizes S=3..8 — go/no-go
//! data for "persist everywhere".
//!
//! Differences from qwen4_moe_persist.rs (the correctness gate):
//! - PRODUCTION shapes: D=2048, NINTER=512, EXPERTS=256, TOPK=8 (the
//!   correctness gate uses 16 experts — L2-resident, unrealistically warm).
//! - COLD-WEIGHT ROTATION: with 8 experts x ~1.5 MB = 12 MB per call, a
//!   fixed topk_idx is fully L2-resident on the 5090 and reports optimistic
//!   numbers. Cold mode rotates the chosen expert ids across iterations
//!   (iteration i uses base offset (i*8) % 256, so consecutive calls touch
//!   DISJOINT 8-expert sets; 256 x 1.5 MB = 384 MB >> L2), so each call's
//!   weight read streams from DRAM — matching the real decode pattern where
//!   every MoE layer/step picks different experts. Both cold and warm numbers
//!   are reported; the delta quantifies the L2 artifact.
//! - Timing: CUDA events bracketing N_ITER=200 back-to-back launches
//!   (warmup 20), mean us/call — launch-count overhead (3 vs 1 per layer)
//!   is part of the comparison, as in the real decode loop.
//! - Parity at each S (max_rel < 2e-2 + argmax agreement) with NaN-sentinel
//!   poisoning of the partials scratch (production-shape parity — the
//!   correctness gate only covers tiny shapes), plus a bitwise determinism
//!   spot-check at S=8.
//!
//! Run: cargo test --release -p breadgin-engine --test qwen4_moe_persist_bench -- --nocapture --test-threads=1

use breadgin_kernels::{device_count, set_device, sync_device, CudaEvent, CudaStream, DeviceBuf};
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
// Production-shape MoE A/B bench
// ===========================================================================

const D: usize = 2048; // hidden size (K of gate/up) — production
const NINTER: usize = 512; // moe intermediate (K of down) — production
const EXPERTS: usize = 256; // production expert count
const TOPK: usize = 8; // production top-k
const N_ITER: usize = 200; // timed iterations
const WARMUP: usize = 20;
const LAYERS: usize = 40; // qwen4 MoE layers, for the implied ms/step column

/// Random W4 packed [N, K/8] i32 (nibbles 0..15) + bf16 scales [N, K/128],
/// repacked through the production `breadgin_repack_w4a16_marlin` (same recipe as
/// qwen4_moe_persist.rs / qwen4_moe_gemv.rs).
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

/// Pre-upload `n` topk-idx device buffers; iteration i uses base offset
/// (i * TOPK) % EXPERTS for the 8 chosen ids, so consecutive iterations touch
/// disjoint 8-expert sets and the full 256-expert pool cycles every
/// EXPERTS/TOPK iterations. topk_w is shared (fixed) across everything.
fn make_rotated_idx_bufs(dev: i32, s: usize, n: usize) -> Vec<DeviceBuf> {
    (0..n)
        .map(|i| {
            let base = (i * TOPK) % EXPERTS;
            let idx: Vec<i32> = (0..s * TOPK)
                .map(|j| ((base + j) % EXPERTS) as i32)
                .collect();
            upload_i32(dev, &idx)
        })
        .collect()
}

#[test]
fn qwen4_moe_persist_bench_production_shapes() {
    let dev = setup();
    let mut rng = Rng::state();
    let stream = CudaStream::new(dev).unwrap();
    let ev_a = CudaEvent::new_timing(dev).unwrap();
    let ev_b = CudaEvent::new_timing(dev).unwrap();

    // ---------------------------------------------------------------------
    // 256 production experts, repacked through the production repacker;
    // per-expert device pointer tables built the same way as the gates.
    // ---------------------------------------------------------------------
    println!("building {EXPERTS} production experts (D={D}, NINTER={NINTER}) via breadgin_repack_w4a16_marlin ...");
    let t0 = std::time::Instant::now();
    let mut gate_w = Vec::with_capacity(EXPERTS);
    let mut gate_s = Vec::with_capacity(EXPERTS);
    let mut up_w = Vec::with_capacity(EXPERTS);
    let mut up_s = Vec::with_capacity(EXPERTS);
    let mut down_w = Vec::with_capacity(EXPERTS);
    let mut down_s = Vec::with_capacity(EXPERTS);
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
    println!("  built in {:.1} s (~{:.1} MB expert weights)",
        t0.elapsed().as_secs_f32(),
        EXPERTS as f32 * 1.5);

    // Shared ctr buffer for every persist call (kernel self-resets at end of
    // launch; back-to-back same-stream launches serialize, so this is safe).
    let ctr = DeviceBuf::alloc_zeroed(dev, 256 * 4).unwrap();

    // NaN sentinel helpers (same as qwen4_moe_persist.rs).
    let max_partials_elems = 8 * TOPK * D;
    let nan_bytes: Vec<u8> = (0..max_partials_elems)
        .flat_map(|_| f32::NAN.to_le_bytes())
        .collect();
    let poison_partials = |p: &DeviceBuf, s: usize| {
        p.copy_from_host(&nan_bytes[..s * TOPK * D * 4]).unwrap()
    };
    let assert_partials_full = |p: &DeviceBuf, n: usize| {
        for (i, v) in download_f32(p, n).iter().enumerate() {
            assert!(!v.is_nan(), "partials[{i}] unwritten (NaN sentinel survived)");
        }
    };

    println!("\n{:^72}", "path x S  (us/call, mean of 200; warmup 20)");
    println!("{:<10} {:>12} {:>12} {:>14} {:>14}",
        "S", "GEMV warm", "GEMV cold", "persist warm", "persist cold");
    println!("{:<10} {:>12} {:>12} {:>14} {:>14}",
        "", "+ms/step", "+ms/step", "+ms/step", "+ms/step");

    for &s in &[1usize, 3, 4, 8] {
        // Inputs: X [S, D] bf16 (activations stay hot in L2 — realistic);
        // topk_w fixed; topk_idx rotated (cold) or fixed (warm).
        let x: Vec<f32> = (0..s * D).map(|_| rng.next_f32() * 0.5).collect();
        let x_buf = upload_bf16(dev, &x);
        let wts: Vec<f32> = (0..s * TOPK).map(|_| 0.1 + rng.next_f32().abs() * 0.4).collect();
        let wts_buf = upload_f32(dev, &wts);
        let warm_idx = upload_i32(dev, &(0..s * TOPK).map(|j| (j % EXPERTS) as i32).collect::<Vec<_>>());
        let cold_idx_bufs = make_rotated_idx_bufs(dev, s, N_ITER);

        let inter = DeviceBuf::alloc(dev, s * TOPK * NINTER * 2).unwrap();
        let partials = DeviceBuf::alloc(dev, s * TOPK * D * 4).unwrap();
        let mut y = DeviceBuf::alloc(dev, s * D * 4).unwrap();

        let run_gemv = |idx: &DeviceBuf, y: &mut DeviceBuf| unsafe {
            check_rc(breadgin_kernels::breadgin_qwen4_moe_gemv(
                x_buf.as_ptr(), idx.as_i32_ptr(), wts_buf.as_f32_ptr(),
                gp_buf.as_ptr_array(), gs_buf.as_ptr_array(),
                up_buf.as_ptr_array(), us_buf.as_ptr_array(),
                dp_buf.as_ptr_array(), ds_buf.as_ptr_array(),
                inter.as_mut_ptr(), partials.as_f32_mut_ptr(), y.as_f32_mut_ptr(),
                s as i32, TOPK as i32, D as i32, NINTER as i32, 0.0,
            ));
        };
        let run_persist = |idx: &DeviceBuf, y: &mut DeviceBuf| unsafe {
            check_rc(breadgin_kernels::breadgin_qwen4_moe_gemv_persist(
                x_buf.as_ptr(), idx.as_i32_ptr(), wts_buf.as_f32_ptr(),
                gp_buf.as_ptr_array(), gs_buf.as_ptr_array(),
                up_buf.as_ptr_array(), us_buf.as_ptr_array(),
                dp_buf.as_ptr_array(), ds_buf.as_ptr_array(),
                inter.as_mut_ptr(), partials.as_f32_mut_ptr(), y.as_f32_mut_ptr(),
                ctr.as_mut_ptr() as *mut u32,
                s as i32, TOPK as i32, D as i32, NINTER as i32, 0.0,
            ));
        };

        // Batched CUDA-event timing (below): events bracket N_ITER
        // back-to-back launches on one stream; mean = elapsed / N_ITER.
        // Launch-count overhead (3 vs 1 per layer) is part of the
        // measurement, as in the real decode loop.

        // -------------------------------------------------------------
        // Parity + NaN-sentinel + determinism (correctness first, at this S)
        // -------------------------------------------------------------
        let mut y_gemv = DeviceBuf::alloc(dev, s * D * 4).unwrap();
        let mut y_persist_a = DeviceBuf::alloc(dev, s * D * 4).unwrap();
        let mut y_persist_b = DeviceBuf::alloc(dev, s * D * 4).unwrap();
        poison_partials(&partials, s);
        run_gemv(&warm_idx, &mut y_gemv);
        poison_partials(&partials, s);
        run_persist(&warm_idx, &mut y_persist_a);
        poison_partials(&partials, s);
        run_persist(&warm_idx, &mut y_persist_b); // determinism spot-check
        sync_device().unwrap();
        assert_partials_full(&partials, s * TOPK * D);

        let yg = download_f32(&y_gemv, s * D);
        let ya = download_f32(&y_persist_a, s * D);
        let yb = download_f32(&y_persist_b, s * D);
        assert_eq!(ya, yb, "S={s}: persist kernel not run-to-run deterministic");

        let mut max_rel = 0.0f64;
        let mut argmax_agree = 0;
        for srow in 0..s {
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
        assert!(max_rel < 2e-2, "S={s}: persist vs GEMV rel err {max_rel} >= 2e-2");
        assert_eq!(argmax_agree, s, "S={s}: persist argmax disagreement vs GEMV");
        println!("  S={s}: parity max_rel={max_rel:.3e} argmax={argmax_agree}/{s}, determinism bitwise OK, partials NaN-free");

        // -------------------------------------------------------------
        // Timed runs: warm (fixed ids, L2-resident) and cold (rotated ids,
        // DRAM streaming). Warmup first (also fills the L2 for warm mode).
        // -------------------------------------------------------------
        let warmup_idx: Vec<DeviceBuf> = (0..WARMUP).map(|i| {
            let base = (i * TOPK) % EXPERTS;
            upload_i32(dev, &(0..s * TOPK).map(|j| ((base + j) % EXPERTS) as i32).collect::<Vec<_>>())
        }).collect();

        // GEMV warm
        stream.activate().unwrap();
        for _ in 0..WARMUP { run_gemv(&warm_idx, &mut y); }
        sync_device().unwrap();
        ev_a.record(&stream).unwrap();
        for _ in 0..N_ITER { run_gemv(&warm_idx, &mut y); }
        ev_b.record(&stream).unwrap();
        sync_device().unwrap();
        let gemv_warm = ev_a.elapsed_ms(&ev_b).unwrap() * 1000.0 / N_ITER as f32;

        // GEMV cold
        for idx in &warmup_idx { run_gemv(idx, &mut y); }
        sync_device().unwrap();
        ev_a.record(&stream).unwrap();
        for idx in &cold_idx_bufs { run_gemv(idx, &mut y); }
        ev_b.record(&stream).unwrap();
        sync_device().unwrap();
        let gemv_cold = ev_a.elapsed_ms(&ev_b).unwrap() * 1000.0 / N_ITER as f32;

        // Persist warm
        for _ in 0..WARMUP { run_persist(&warm_idx, &mut y); }
        sync_device().unwrap();
        ev_a.record(&stream).unwrap();
        for _ in 0..N_ITER { run_persist(&warm_idx, &mut y); }
        ev_b.record(&stream).unwrap();
        sync_device().unwrap();
        let persist_warm = ev_a.elapsed_ms(&ev_b).unwrap() * 1000.0 / N_ITER as f32;

        // Persist cold
        for idx in &warmup_idx { run_persist(idx, &mut y); }
        sync_device().unwrap();
        ev_a.record(&stream).unwrap();
        for idx in &cold_idx_bufs { run_persist(idx, &mut y); }
        ev_b.record(&stream).unwrap();
        sync_device().unwrap();
        let persist_cold = ev_a.elapsed_ms(&ev_b).unwrap() * 1000.0 / N_ITER as f32;

        println!("{:<10} {:>9.2} {:>9.2} {:>11.2} {:>11.2}",
            s, gemv_warm, gemv_cold, persist_warm, persist_cold);
        println!("{:<10} {:>9.4} {:>9.4} {:>11.4} {:>11.4}",
            "", gemv_warm * LAYERS as f32 / 1000.0,
            gemv_cold * LAYERS as f32 / 1000.0,
            persist_warm * LAYERS as f32 / 1000.0,
            persist_cold * LAYERS as f32 / 1000.0);
    }

    println!("\nnotes: warm = fixed topk_idx (8 experts x ~1.5 MB = 12 MB, L2-resident on the 5090 — OPTIMISTIC);");
    println!("       cold = rotated topk_idx, iteration i uses base offset (i*8) % 256 -> consecutive calls touch");
    println!("       disjoint 8-expert sets, 384 MB pool >> L2, each call's 12 MB weight read streams from DRAM.");
    println!("       ms/step column = us/call x {LAYERS} MoE layers / 1000 (MoE segment only, not full step).");
}
