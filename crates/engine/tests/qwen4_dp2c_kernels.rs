//! DP2c decode-perf parity gates (qwen4-only kernel variants):
//! 1. `breadgin_qhc_fused_down` + `breadgin_qhc_fused_up` (BREADGIN_HC_FUSED=1) vs the
//!    unfused 7-launch hyper-connection mix chain: `normed` must be BITWISE
//!    identical (the fused kernel replicates qhc_norm's reduction order);
//!    low/mixw/mixed/inj within tolerance (different accumulation orders —
//!    re-baselined by design, losslessness gates are the arbiter); plus fused
//!    row-invariance (S=1 rows bitwise vs the S=4 launch) and run-to-run
//!    determinism.
//! 2. `breadgin_qgdn_proj_grouped` (BREADGIN_GDN_PROJ_GROUP=1) vs 4x
//!    `breadgin_linear_bf16_q4`: BITWISE for M=1 and M=4 (the grouped kernel runs
//!    body copies of exactly the kernels the unfused dispatch launches).
//! 3. `breadgin_lm_head_fast` (BREADGIN_HEAD_FAST=1) vs `breadgin_linear_bf16_to_f32_sinv`:
//!    tolerance + row-invariance (bitwise) + run-to-run determinism.
//!
//! Run: cargo test --release -p breadgin-engine --test qwen4_dp2c_kernels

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

fn upload_bf16(dev: i32, v: &[f32]) -> DeviceBuf {
    DeviceBuf::from_bytes(dev, &f32_to_bf16_bytes(v)).unwrap()
}

fn download_bf16(buf: &DeviceBuf, n: usize) -> Vec<u8> {
    let mut raw = vec![0u8; n * 2];
    buf.copy_to_host(&mut raw).unwrap();
    raw
}

fn download_f32(buf: &DeviceBuf, n: usize) -> Vec<f32> {
    let mut raw = vec![0u8; n * 4];
    buf.copy_to_host(&mut raw).unwrap();
    raw.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn bf16_bytes_to_f32(raw: &[u8]) -> Vec<f32> {
    raw.chunks_exact(2)
        .map(|c| f32::from_bits(((c[1] as u32) << 24) | ((c[0] as u32) << 16)))
        .collect()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

// ===========================================================================
// 1. Fused hyper-connection mix chain vs the unfused 7-launch chain
// ===========================================================================

const HC_D: usize = 2048; // hidden
const HC_HC: usize = 4; // hc_count
const HC_HCD: usize = HC_HC * HC_D; // 8192
const HC_LR: usize = 256; // hc_lowrank
const HC_EPS: f32 = 1e-6;

struct HcChainOut {
    normed: Vec<u8>,
    low: Vec<u8>,
    mixw: Vec<u8>,
    mixed: Vec<u8>,
    inj: Vec<u8>,
}

/// Unfused chain, exactly the sequence hc_mix_chain dispatches today
/// (qhc_norm -> linear_bf16_q4 down -> silu_div -> linear_bf16_q4 up ->
/// sigmoid -> mix_mean -> linear_bf16_q4 inject -> sigmoid2_div).
/// All GEMMs take the custom-kernel path (M <= 8, K % 8 == 0), so a null
/// cuBLAS handle is never dereferenced.
fn hc_chain_unfused(dev: i32, s: usize, x: &DeviceBuf, w_norm: &DeviceBuf,
                    w_down: &DeviceBuf, w_up: &DeviceBuf, w_inj: &DeviceBuf) -> HcChainOut {
    let normed = DeviceBuf::alloc(dev, s * HC_HCD * 2).unwrap();
    let low = DeviceBuf::alloc(dev, s * HC_LR * 2).unwrap();
    let mixw = DeviceBuf::alloc(dev, s * HC_HCD * 2).unwrap();
    let mixed = DeviceBuf::alloc(dev, s * HC_D * 2).unwrap();
    let inj = DeviceBuf::alloc(dev, s * 16 * 2).unwrap();
    unsafe {
        check_rc(breadgin_kernels::breadgin_qhc_norm(
            x.as_ptr(), w_norm.as_ptr(), normed.as_mut_ptr(),
            s as i32, HC_HCD as i32, HC_D as i32, HC_EPS,
        ));
        check_rc(breadgin_kernels::breadgin_linear_bf16_q4(
            std::ptr::null_mut(), normed.as_ptr(), w_down.as_ptr(), low.as_mut_ptr(),
            s as i32, HC_LR as i32, HC_HCD as i32,
        ));
        check_rc(breadgin_kernels::breadgin_qhc_silu_div(
            low.as_ptr(), low.as_mut_ptr(), (s * HC_LR) as i64, HC_HC as f32,
        ));
        check_rc(breadgin_kernels::breadgin_linear_bf16_q4(
            std::ptr::null_mut(), low.as_ptr(), w_up.as_ptr(), mixw.as_mut_ptr(),
            s as i32, HC_HCD as i32, HC_LR as i32,
        ));
        check_rc(breadgin_kernels::breadgin_qhc_sigmoid(
            mixw.as_ptr(), mixw.as_mut_ptr(), (s * HC_HCD) as i64,
        ));
        check_rc(breadgin_kernels::breadgin_qhc_mix_mean(
            mixw.as_ptr(), normed.as_ptr(), mixed.as_mut_ptr(),
            s as i32, HC_HC as i32, HC_D as i32,
        ));
        check_rc(breadgin_kernels::breadgin_linear_bf16_q4(
            std::ptr::null_mut(), normed.as_ptr(), w_inj.as_ptr(), inj.as_mut_ptr(),
            s as i32, 16, HC_HCD as i32,
        ));
        check_rc(breadgin_kernels::breadgin_qhc_sigmoid2_div(
            inj.as_ptr(), inj.as_mut_ptr(), (s * 16) as i64, HC_HC as f32,
        ));
    }
    sync_device().unwrap();
    HcChainOut {
        normed: download_bf16(&normed, s * HC_HCD),
        low: download_bf16(&low, s * HC_LR),
        mixw: download_bf16(&mixw, s * HC_HCD),
        mixed: download_bf16(&mixed, s * HC_D),
        inj: download_bf16(&inj, s * 16),
    }
}

fn hc_chain_fused(dev: i32, s: usize, x: &DeviceBuf, w_norm: &DeviceBuf,
                  w_down: &DeviceBuf, w_up: &DeviceBuf, w_inj: &DeviceBuf) -> HcChainOut {
    let normed = DeviceBuf::alloc(dev, s * HC_HCD * 2).unwrap();
    let low = DeviceBuf::alloc(dev, s * HC_LR * 2).unwrap();
    let mixw = DeviceBuf::alloc(dev, s * HC_HCD * 2).unwrap();
    let mixed = DeviceBuf::alloc(dev, s * HC_D * 2).unwrap();
    let inj = DeviceBuf::alloc(dev, s * 16 * 2).unwrap();
    let inv_rms = DeviceBuf::alloc(dev, s * HC_HC * 4).unwrap();
    unsafe {
        check_rc(breadgin_kernels::breadgin_qhc_fused_down(
            x.as_ptr(), w_norm.as_ptr(), w_down.as_ptr(),
            inv_rms.as_f32_mut_ptr(), normed.as_mut_ptr(), low.as_mut_ptr(),
            s as i32, HC_D as i32, HC_HC as i32, HC_LR as i32, HC_EPS,
        ));
        check_rc(breadgin_kernels::breadgin_qhc_fused_up(
            normed.as_ptr(), w_up.as_ptr(), w_inj.as_ptr(),
            low.as_ptr(), mixw.as_mut_ptr(), mixed.as_mut_ptr(), inj.as_mut_ptr(),
            s as i32, HC_D as i32, HC_HC as i32, HC_LR as i32,
        ));
    }
    sync_device().unwrap();
    HcChainOut {
        normed: download_bf16(&normed, s * HC_HCD),
        low: download_bf16(&low, s * HC_LR),
        mixw: download_bf16(&mixw, s * HC_HCD),
        mixed: download_bf16(&mixed, s * HC_D),
        inj: download_bf16(&inj, s * 16),
    }
}

fn assert_bf16_close(name: &str, what: &str, a: &[u8], b: &[u8], tol: f32) {
    assert_eq!(a.len(), b.len(), "{name}: {what} length mismatch");
    let fa = bf16_bytes_to_f32(a);
    let fb = bf16_bytes_to_f32(b);
    let d = max_abs_diff(&fa, &fb);
    assert!(d <= tol, "{name}: {what} max_abs_diff {d:.3e} > {tol:.3e}");
}

#[test]
fn qwen4_hc_fused_chain_parity() {
    let dev = setup();
    let mut rng = Rng::state();
    let s = 4usize;

    let x: Vec<f32> = (0..s * HC_HCD).map(|_| rng.next_f32()).collect();
    let w_norm: Vec<f32> = (0..HC_HCD).map(|_| rng.next_f32() * 0.1).collect();
    let w_down: Vec<f32> = (0..HC_LR * HC_HCD).map(|_| rng.next_f32() * 0.05).collect();
    let w_up: Vec<f32> = (0..HC_HCD * HC_LR).map(|_| rng.next_f32() * 0.05).collect();
    let w_inj: Vec<f32> = (0..16 * HC_HCD).map(|_| rng.next_f32() * 0.05).collect();
    let x_b = upload_bf16(dev, &x);
    let w_norm_b = upload_bf16(dev, &w_norm);
    let w_down_b = upload_bf16(dev, &w_down);
    let w_up_b = upload_bf16(dev, &w_up);
    let w_inj_b = upload_bf16(dev, &w_inj);

    let unf = hc_chain_unfused(dev, s, &x_b, &w_norm_b, &w_down_b, &w_up_b, &w_inj_b);
    let fus = hc_chain_fused(dev, s, &x_b, &w_norm_b, &w_down_b, &w_up_b, &w_inj_b);

    // normed: the fused kernel replicates qhc_norm's reduction order -> bitwise.
    assert_eq!(
        unf.normed, fus.normed,
        "normed buffer must be bitwise identical (qhc_norm order replicated)"
    );
    // The rest: different accumulation orders -> tolerance (re-baselined).
    assert_bf16_close("hc_fused", "low", &unf.low, &fus.low, 2e-2);
    assert_bf16_close("hc_fused", "mixw", &unf.mixw, &fus.mixw, 2e-2);
    assert_bf16_close("hc_fused", "mixed", &unf.mixed, &fus.mixed, 2e-2);
    assert_bf16_close("hc_fused", "inj", &unf.inj, &fus.inj, 2e-2);
    println!("hc fused chain parity OK (s={s})");

    // Row-invariance: each S=1 row of the fused launch must be bitwise equal
    // to a standalone S=1 fused run on the same row (spec-decode losslessness).
    for row in 0..s {
        let x_row: Vec<f32> = x[row * HC_HCD..(row + 1) * HC_HCD].to_vec();
        let x_row_b = upload_bf16(dev, &x_row);
        let solo = hc_chain_fused(dev, 1, &x_row_b, &w_norm_b, &w_down_b, &w_up_b, &w_inj_b);
        let off = row * HC_HCD * 2;
        let w = row * HC_D * 2;
        assert_eq!(
            fus.normed[off..off + HC_HCD * 2],
            solo.normed[..],
            "row {row}: normed row-invariance"
        );
        assert_eq!(
            fus.mixed[w..w + HC_D * 2],
            solo.mixed[..],
            "row {row}: mixed row-invariance"
        );
        let lo = row * HC_LR * 2;
        assert_eq!(fus.low[lo..lo + HC_LR * 2], solo.low[..], "row {row}: low row-invariance");
        let io = row * 16 * 2;
        assert_eq!(fus.inj[io..io + 16 * 2], solo.inj[..], "row {row}: inj row-invariance");
    }
    println!("hc fused chain row-invariance OK (s={s})");

    // Run-to-run determinism (bitwise).
    let fus2 = hc_chain_fused(dev, s, &x_b, &w_norm_b, &w_down_b, &w_up_b, &w_inj_b);
    assert_eq!(fus.mixed, fus2.mixed, "fused chain must be run-to-run deterministic");
}

// ===========================================================================
// 2. Grouped GDN in-projections vs 4x breadgin_linear_bf16_q4 (BITWISE)
// ===========================================================================

const GDN_K: usize = 2048;
const GDN_N_QKV: usize = 6144;
const GDN_N_A: usize = 32;
const GDN_N_B: usize = 32;
const GDN_N_Z: usize = 4096;

fn gdn_proj_case(dev: i32, m: usize, rng: &mut Rng) {
    let x: Vec<f32> = (0..m * GDN_K).map(|_| rng.next_f32()).collect();
    let w_qkv: Vec<f32> = (0..GDN_N_QKV * GDN_K).map(|_| rng.next_f32()).collect();
    let w_a: Vec<f32> = (0..GDN_N_A * GDN_K).map(|_| rng.next_f32()).collect();
    let w_b: Vec<f32> = (0..GDN_N_B * GDN_K).map(|_| rng.next_f32()).collect();
    let w_z: Vec<f32> = (0..GDN_N_Z * GDN_K).map(|_| rng.next_f32()).collect();
    let x_b = upload_bf16(dev, &x);
    let w_qkv_b = upload_bf16(dev, &w_qkv);
    let w_a_b = upload_bf16(dev, &w_a);
    let w_b_b = upload_bf16(dev, &w_b);
    let w_z_b = upload_bf16(dev, &w_z);

    // Unfused: the exact 4-launch dispatch of run_gdn_forward.
    let y_qkv_u = DeviceBuf::alloc(dev, m * GDN_N_QKV * 2).unwrap();
    let y_a_u = DeviceBuf::alloc(dev, m * GDN_N_A * 2).unwrap();
    let y_b_u = DeviceBuf::alloc(dev, m * GDN_N_B * 2).unwrap();
    let y_z_u = DeviceBuf::alloc(dev, m * GDN_N_Z * 2).unwrap();
    unsafe {
        check_rc(breadgin_kernels::breadgin_linear_bf16_q4(
            std::ptr::null_mut(), x_b.as_ptr(), w_qkv_b.as_ptr(), y_qkv_u.as_mut_ptr(),
            m as i32, GDN_N_QKV as i32, GDN_K as i32,
        ));
        check_rc(breadgin_kernels::breadgin_linear_bf16_q4(
            std::ptr::null_mut(), x_b.as_ptr(), w_a_b.as_ptr(), y_a_u.as_mut_ptr(),
            m as i32, GDN_N_A as i32, GDN_K as i32,
        ));
        check_rc(breadgin_kernels::breadgin_linear_bf16_q4(
            std::ptr::null_mut(), x_b.as_ptr(), w_b_b.as_ptr(), y_b_u.as_mut_ptr(),
            m as i32, GDN_N_B as i32, GDN_K as i32,
        ));
        check_rc(breadgin_kernels::breadgin_linear_bf16_q4(
            std::ptr::null_mut(), x_b.as_ptr(), w_z_b.as_ptr(), y_z_u.as_mut_ptr(),
            m as i32, GDN_N_Z as i32, GDN_K as i32,
        ));
    }
    // Grouped: one launch.
    let y_qkv_g = DeviceBuf::alloc(dev, m * GDN_N_QKV * 2).unwrap();
    let y_a_g = DeviceBuf::alloc(dev, m * GDN_N_A * 2).unwrap();
    let y_b_g = DeviceBuf::alloc(dev, m * GDN_N_B * 2).unwrap();
    let y_z_g = DeviceBuf::alloc(dev, m * GDN_N_Z * 2).unwrap();
    check_rc(unsafe {
        breadgin_kernels::breadgin_qgdn_proj_grouped(
            x_b.as_ptr(),
            w_qkv_b.as_ptr(), y_qkv_g.as_mut_ptr(), GDN_N_QKV as i32,
            w_a_b.as_ptr(), y_a_g.as_mut_ptr(), GDN_N_A as i32,
            w_b_b.as_ptr(), y_b_g.as_mut_ptr(), GDN_N_B as i32,
            w_z_b.as_ptr(), y_z_g.as_mut_ptr(), GDN_N_Z as i32,
            m as i32, GDN_K as i32,
        )
    });
    sync_device().unwrap();

    for (name, u, g, n) in [
        ("qkv", &y_qkv_u, &y_qkv_g, GDN_N_QKV),
        ("a", &y_a_u, &y_a_g, GDN_N_A),
        ("b", &y_b_u, &y_b_g, GDN_N_B),
        ("z", &y_z_u, &y_z_g, GDN_N_Z),
    ] {
        let ub = download_bf16(u, m * n);
        let gb = download_bf16(g, m * n);
        assert_eq!(ub, gb, "M={m}: grouped {name} output must be bitwise identical");
    }
    println!("gdn grouped bitwise OK (m={m})");
}

#[test]
fn qwen4_gdn_proj_grouped_bitwise() {
    let dev = setup();
    let mut rng = Rng::state();
    gdn_proj_case(dev, 1, &mut rng);
    gdn_proj_case(dev, 4, &mut rng);
    gdn_proj_case(dev, 8, &mut rng);
}

// ===========================================================================
// 3. lm_head fast GEMV vs breadgin_linear_bf16_to_f32_sinv
// ===========================================================================

const HEAD_N: usize = 4096; // subsampled vocab (kernel is N-generic)
const HEAD_K: usize = 2048;

fn head_case(dev: i32, m: usize, rng: &mut Rng) {
    let x: Vec<f32> = (0..m * HEAD_K).map(|_| rng.next_f32()).collect();
    let w: Vec<f32> = (0..HEAD_N * HEAD_K).map(|_| rng.next_f32()).collect();
    let x_b = upload_bf16(dev, &x);
    let w_b = upload_bf16(dev, &w);

    let y_sinv = DeviceBuf::alloc(dev, m * HEAD_N * 4).unwrap();
    check_rc(unsafe {
        breadgin_kernels::breadgin_linear_bf16_to_f32_sinv(
            std::ptr::null_mut(), x_b.as_ptr(), w_b.as_ptr(), y_sinv.as_f32_mut_ptr(),
            m as i32, HEAD_N as i32, HEAD_K as i32,
        )
    });
    let y_fast = DeviceBuf::alloc(dev, m * HEAD_N * 4).unwrap();
    check_rc(unsafe {
        breadgin_kernels::breadgin_lm_head_fast(
            x_b.as_ptr(), w_b.as_ptr(), y_fast.as_f32_mut_ptr(),
            m as i32, HEAD_N as i32, HEAD_K as i32,
        )
    });
    sync_device().unwrap();

    let a = download_f32(&y_sinv, m * HEAD_N);
    let b = download_f32(&y_fast, m * HEAD_N);
    let d = max_abs_diff(&a, &b);
    let scale = a.iter().fold(0.0f32, |acc, &v| acc.max(v)).abs().max(1.0);
    assert!(
        d <= 5e-3 * scale,
        "M={m}: lm_head fast vs sinv max_abs_diff {d:.3e} (scale {scale:.3e}) exceeds 5e-3 relative",
    );
    // Argmax agreement per row (the practical gate).
    for r in 0..m {
        let (ia, _) = a[r * HEAD_N..(r + 1) * HEAD_N]
            .iter()
            .enumerate()
            .fold((0usize, f32::MIN), |(bi, bv), (i, &v)| if v > bv { (i, v) } else { (bi, bv) });
        let (ib, _) = b[r * HEAD_N..(r + 1) * HEAD_N]
            .iter()
            .enumerate()
            .fold((0usize, f32::MIN), |(bi, bv), (i, &v)| if v > bv { (i, v) } else { (bi, bv) });
        assert_eq!(ia, ib, "M={m} row {r}: argmax mismatch ({ia} vs {ib})");
    }

    // Row-invariance: fast M=1 rows must be bitwise equal to the M=m launch.
    for row in 0..m {
        let x_row: Vec<f32> = x[row * HEAD_K..(row + 1) * HEAD_K].to_vec();
        let x_row_b = upload_bf16(dev, &x_row);
        let y_solo = DeviceBuf::alloc(dev, HEAD_N * 4).unwrap();
        check_rc(unsafe {
            breadgin_kernels::breadgin_lm_head_fast(
                x_row_b.as_ptr(), w_b.as_ptr(), y_solo.as_f32_mut_ptr(),
                1, HEAD_N as i32, HEAD_K as i32,
            )
        });
        sync_device().unwrap();
        let solo = download_f32(&y_solo, HEAD_N);
        let slice = &b[row * HEAD_N..(row + 1) * HEAD_N];
        assert_eq!(
            solo, slice,
            "M={m} row {row}: lm_head fast must be row-invariant (bitwise)"
        );
    }

    // Run-to-run determinism (bitwise).
    let y_fast2 = DeviceBuf::alloc(dev, m * HEAD_N * 4).unwrap();
    check_rc(unsafe {
        breadgin_kernels::breadgin_lm_head_fast(
            x_b.as_ptr(), w_b.as_ptr(), y_fast2.as_f32_mut_ptr(),
            m as i32, HEAD_N as i32, HEAD_K as i32,
        )
    });
    sync_device().unwrap();
    let b2 = download_f32(&y_fast2, m * HEAD_N);
    assert_eq!(b, b2, "lm_head fast must be run-to-run deterministic");
    println!("lm_head fast parity OK (m={m})");
}

#[test]
fn qwen4_lm_head_fast_parity() {
    let dev = setup();
    let mut rng = Rng::state();
    head_case(dev, 1, &mut rng);
    head_case(dev, 4, &mut rng);
}
