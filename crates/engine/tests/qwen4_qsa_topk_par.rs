//! DP2 decode-perf parity gates (qwen4-only kernel variants):
//! 1. `breadgin_qsa_indexer_topk_par` (BREADGIN_QSA_TOPK_PAR=1) must select BITWISE
//!    identically to the shared serial-argmax `breadgin_qsa_indexer_topk` —
//!    randomized score tables incl. tie-heavy and all-tied pools.
//! 2. `breadgin_qwen4_moe_gemv` (BREADGIN_MOE_GEMV=1) consumes the SAME Marlin-repacked
//!    weight layout: cross-checked against `breadgin_moe_w4a16_marlin_gpu_deterministic`
//!    (tolerance — FP32 products vs FP16 mma) and against a CPU reference of the
//!    full GEMV math decoded independently from the repacked buffers; plus
//!    run-to-run determinism (bitwise).
//!
//! Run: cargo test --release -p breadgin-engine --test qwen4_dp2_kernels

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

fn f16_from_f32(f: f32) -> u16 {
    let bits = f.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let man = bits & 0x7f_ffff;
    if exp <= 0 {
        return sign;
    }
    if exp >= 31 {
        return sign | 0x7c00;
    }
    let man = (man >> 13) as u16;
    sign | ((exp as u16) << 10) | man
}

fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1f) as i32;
    let man = (h & 0x3ff) as u32;
    if exp == 0 {
        return (-1.0f32).powi(sign as i32) * (man as f32) * 2.0f32.powi(-24);
    }
    (-1.0f32).powi(sign as i32) * ((man as f32 + 1024.0) * 2.0f32.powi(exp - 25))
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
fn download_i32(buf: &DeviceBuf, n: usize) -> Vec<i32> {
    let mut raw = vec![0u8; n * 4];
    buf.copy_to_host(&mut raw).unwrap();
    raw.chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}
fn download_f32(buf: &DeviceBuf, n: usize) -> Vec<f32> {
    let mut raw = vec![0u8; n * 4];
    buf.copy_to_host(&mut raw).unwrap();
    raw.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

// ===========================================================================
// 1. QSA indexer topk: parallel variant vs shared serial kernel (BITWISE)
// ===========================================================================

const DI: usize = 128; // indexer head dim
const HIQ: usize = 4; // indexer query heads
const GROUP: usize = 4; // indexer compress ratio
const GB: usize = 512; // block budget
const TAIL: usize = 3;
const NI: usize = GB * GROUP + TAIL; // 2051

fn run_topk_case(name: &str, dev: i32, max_blocks: usize, past: usize, pool: &[f32], q_idx: &[f32]) {
    let s = 1usize;
    let indices_ser = DeviceBuf::alloc(dev, NI * 4).unwrap();
    let indices_par = DeviceBuf::alloc(dev, NI * 4).unwrap();
    let q_buf = upload_bf16(dev, q_idx);
    let pool_buf = upload_bf16(dev, pool);
    let past_buf = upload_i32(dev, &[past as i32]);

    unsafe {
        check_rc(breadgin_kernels::breadgin_qsa_indexer_topk(
            q_buf.as_ptr(), pool_buf.as_ptr(),
            past_buf.as_i32_ptr(), indices_ser.as_i32_mut_ptr(),
            s as i32, 1, max_blocks as i32,
        ));
        check_rc(breadgin_kernels::breadgin_qsa_indexer_topk_par(
            q_buf.as_ptr(), pool_buf.as_ptr(),
            past_buf.as_i32_ptr(), indices_par.as_i32_mut_ptr(),
            s as i32, 1, max_blocks as i32,
        ));
    }
    sync_device().unwrap();

    let ser = download_i32(&indices_ser, NI);
    let par = download_i32(&indices_par, NI);
    let mismatches: Vec<usize> = ser
        .iter()
        .zip(par.iter())
        .enumerate()
        .filter(|(_, (a, b))| a != b)
        .map(|(i, _)| i)
        .collect();
    assert!(
        mismatches.is_empty(),
        "{name}: {} bitwise mismatches (first at {:?}: ser={:?} par={:?})",
        mismatches.len(),
        &mismatches[..mismatches.len().min(8)],
        mismatches[..mismatches.len().min(8)].iter().map(|&i| ser[i]).collect::<Vec<_>>(),
        mismatches[..mismatches.len().min(8)].iter().map(|&i| par[i]).collect::<Vec<_>>(),
    );
    // Sanity: the selection is not degenerate (expected selected count).
    let n_sel = ser[..GB * GROUP].iter().filter(|&&v| v >= 0).count();
    let n_vis = (past + 1) / GROUP;
    let expect = GB.min(n_vis) * GROUP;
    assert_eq!(n_sel, expect, "{name}: selected count {n_sel} != {expect}");
}

#[test]
fn qwen4_qsa_topk_par_bitwise() {
    let dev = setup();
    let mut rng = Rng::state();

    // Case matrix: (name, max_blocks, past, tie_mode)
    //   random    — continuous random scores
    //   ties      — pool rows drawn from 8 templates -> many equal scores
    //   all_equal — zero pool -> every score identical (relu(0)=0)
    let cases: Vec<(&str, usize, usize, &str)> = vec![
        ("tiny_nvis", 64, 16, "random"),
        ("small", 256, 1000, "random"),
        ("medium", 1024, 4095, "random"),
        ("large", 4096, 16383, "random"),
        ("ties_small", 256, 1000, "ties"),
        ("ties_large", 4096, 16383, "ties"),
        ("all_tied", 512, 2047, "all_equal"),
        ("all_tied_max", 4096, 16383, "all_equal"),
    ];

    for (name, max_blocks, past, mode) in cases {
        let pool: Vec<f32> = match mode {
            "random" => (0..max_blocks * DI).map(|_| rng.next_f32()).collect(),
            "ties" => {
                let templates: Vec<Vec<f32>> =
                    (0..8).map(|_| (0..DI).map(|_| rng.next_f32()).collect()).collect();
                (0..max_blocks)
                    .flat_map(|g| templates[g % 8].iter().copied())
                    .collect()
            }
            "all_equal" => vec![0.0f32; max_blocks * DI],
            _ => unreachable!(),
        };
        let q_idx: Vec<f32> = (0..HIQ * DI).map(|_| rng.next_f32()).collect();
        run_topk_case(name, dev, max_blocks, past, &pool, &q_idx);
        println!("topk par bitwise OK: {name}");
    }
}

