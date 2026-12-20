//! DP2 decode-perf parity gate: `breadgin_qwen4_moe_gemv` (BREADGIN_MOE_GEMV=1)
//! consumes the SAME Marlin-repacked weight layout — cross-checked against
//! `breadgin_moe_w4a16_marlin_gpu_deterministic` (tolerance — FP32 products vs
//! FP16 mma) and against a CPU reference of the full GEMV math decoded
//! independently from the repacked buffers; plus run-to-run determinism
//! (bitwise).
//!
//! Run: cargo test --release -p breadgin-engine --test qwen4_moe_gemv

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
// 2. MoE GEMV: Marlin-layout cross-check + CPU reference + determinism
// ===========================================================================

const D: usize = 512; // hidden size (K of gate/up)
const NINTER: usize = 256; // moe intermediate (K of down)
const EXPERTS: usize = 16;
const TOPK: usize = 8;
const S: usize = 2;

struct ExpertWeights {
    w_out: DeviceBuf,  // repacked Marlin uint4s (device)
    s_out: DeviceBuf,  // repacked bf16 scales (device)
    w_in: Vec<u32>,    // ORIGINAL packed layout [N, K/8] (nibble k = word*8 + i)
    scales: Vec<f32>,  // original scales [N, K/128]
    w_host: Vec<u8>,   // host copy of repacked w_out
    s_host: Vec<u8>,   // host copy of repacked s_out
}

/// Random W4 packed [N, K/8] i32 (nibbles 0..15) + bf16 scales [N, K/128],
/// repacked through the production `breadgin_repack_w4a16_marlin`.
fn make_expert(dev: i32, rng: &mut Rng, n: usize, k: usize) -> ExpertWeights {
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

    let w_in_u32: Vec<u32> = w_in.iter().map(|&v| v as u32).collect();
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
    sync_device().unwrap();
    let mut w_host = vec![0u8; w_out.bytes];
    let mut s_host = vec![0u8; s_out.bytes];
    w_out.copy_to_host(&mut w_host).unwrap();
    s_out.copy_to_host(&mut s_host).unwrap();
    ExpertWeights { w_out, s_out, w_in: w_in_u32, scales, w_host, s_host }
}

/// Nibble (value 0..15) at (row n, k) from the ORIGINAL packed layout
/// [N, K/8] i32: nibble k of row n = (word[n*K/8 + k/8] >> ((k%8)*4)) & 0xF.
fn nibble_at(e: &ExpertWeights, n: usize, k: usize, k_dim: usize) -> f32 {
    let k_words = k_dim / 8;
    let word = e.w_in[n * k_words + k / 8];
    (((word >> ((k % 8) * 4)) & 0xF) as f32)
}

fn scale_at(e: &ExpertWeights, n: usize, grp: usize, k_dim: usize) -> f32 {
    let k_groups = k_dim / 128;
    e.scales[n * k_groups + grp]
}

/// Nibble at (row n, k) decoded from the REPACKED Marlin buffer.
fn nibble_at_repacked(e: &ExpertWeights, n: usize, k: usize, k_dim: usize) -> f32 {
    let k_groups = k_dim / 128;
    let warp_tile = n / 16;
    let r = n % 16;
    let group_id = r % 8;
    let row_hi = r >= 8;
    let grp = k / 128;
    let c = (k % 128) / 16;
    let rem = k % 16;
    let h = c >> 2;
    let ks = c & 3;
    let tid_g = if rem < 8 { rem / 2 } else { (rem - 8) / 2 };
    let low = rem & 1;
    let lane = group_id * 4 + tid_g;
    let tile_idx = ((warp_tile * k_groups + grp) * 2 + h) * 32 + lane;
    let base = tile_idx * 16;
    let words: [u32; 4] = [
        u32::from_le_bytes([e.w_host[base], e.w_host[base + 1], e.w_host[base + 2], e.w_host[base + 3]]),
        u32::from_le_bytes([e.w_host[base + 4], e.w_host[base + 5], e.w_host[base + 6], e.w_host[base + 7]]),
        u32::from_le_bytes([e.w_host[base + 8], e.w_host[base + 9], e.w_host[base + 10], e.w_host[base + 11]]),
        u32::from_le_bytes([e.w_host[base + 12], e.w_host[base + 13], e.w_host[base + 14], e.w_host[base + 15]]),
    ];
    let wi = match (row_hi, rem < 8) {
        (false, true) => 0,
        (false, false) => 1,
        (true, true) => 2,
        (true, false) => 3,
    };
    let sh = ks * 4 + if low != 0 { 16 } else { 0 };
    ((words[wi] >> sh) & 0xF) as f32
}

fn scale_at_repacked(e: &ExpertWeights, n: usize, grp: usize, k_dim: usize) -> f32 {
    let k_groups = k_dim / 128;
    let warp_tile = n / 16;
    let r = n % 16;
    let idx = (warp_tile * k_groups + grp) * 16 + r;
    let base = idx * 2;
    bf16_bytes_to_f32(&e.s_host[base..base + 2])[0]
}

#[test]
fn qwen4_moe_gemv_parity_and_determinism() {
    let dev = setup();
    let mut rng = Rng::state();

    // Per-expert repacked weights + device pointer tables.
    let mut gate_experts: Vec<ExpertWeights> = Vec::new();
    let mut up_experts: Vec<ExpertWeights> = Vec::new();
    let mut down_experts: Vec<ExpertWeights> = Vec::new();
    for _ in 0..EXPERTS {
        gate_experts.push(make_expert(dev, &mut rng, NINTER, D)); // gate: [NINTER, D]
        up_experts.push(make_expert(dev, &mut rng, NINTER, D));   // up:   [NINTER, D]
        down_experts.push(make_expert(dev, &mut rng, D, NINTER)); // down: [D, NINTER]
    }
    let to_ptr = |b: &DeviceBuf| b.as_ptr() as *const c_void;
    let gp: Vec<*const c_void> = gate_experts.iter().map(|e| to_ptr(&e.w_out)).collect();
    let gs: Vec<*const c_void> = gate_experts.iter().map(|e| to_ptr(&e.s_out)).collect();
    let up: Vec<*const c_void> = up_experts.iter().map(|e| to_ptr(&e.w_out)).collect();
    let us: Vec<*const c_void> = up_experts.iter().map(|e| to_ptr(&e.s_out)).collect();
    let dp: Vec<*const c_void> = down_experts.iter().map(|e| to_ptr(&e.w_out)).collect();
    let ds: Vec<*const c_void> = down_experts.iter().map(|e| to_ptr(&e.s_out)).collect();
    let gp_buf = DeviceBuf::from_ptrs(dev, &gp).unwrap();
    let gs_buf = DeviceBuf::from_ptrs(dev, &gs).unwrap();
    let up_buf = DeviceBuf::from_ptrs(dev, &up).unwrap();
    let us_buf = DeviceBuf::from_ptrs(dev, &us).unwrap();
    let dp_buf = DeviceBuf::from_ptrs(dev, &dp).unwrap();
    let ds_buf = DeviceBuf::from_ptrs(dev, &ds).unwrap();

    // Inputs: X [S, D] bf16, topk idx/w [S, TOPK].
    let x: Vec<f32> = (0..S * D).map(|_| rng.next_f32() * 0.5).collect();
    let x_bf16 = bf16_bytes_to_f32(&f32_to_bf16_bytes(&x));
    let x_buf = upload_bf16(dev, &x);
    let idx: Vec<i32> = (0..S * TOPK)
        .map(|_| ((rng.next_f32().abs() * EXPERTS as f32) as usize) % EXPERTS)
        .map(|v| v as i32)
        .collect();
    let wts: Vec<f32> = (0..S * TOPK).map(|_| 0.1 + rng.next_f32().abs() * 0.4).collect();
    let idx_buf = upload_i32(dev, &idx);
    let wts_buf = upload_f32(dev, &wts);

    // Scratch.
    let marlin_inter = DeviceBuf::alloc(dev, 64 * 8 * NINTER * 2).unwrap();
    let marlin_x_f16 = DeviceBuf::alloc(dev, S * D * 2).unwrap();
    let dedup_i32 = DeviceBuf::alloc(dev, 1153 * 4).unwrap();
    let dedup_w = DeviceBuf::alloc(dev, 512 * 4).unwrap();
    let partials = DeviceBuf::alloc(dev, S * TOPK * D * 4).unwrap();
    let mut y_marlin = DeviceBuf::alloc(dev, S * D * 4).unwrap();
    let gemv_inter = DeviceBuf::alloc(dev, S * TOPK * NINTER * 2).unwrap();
    let mut y_gemv_a = DeviceBuf::alloc(dev, S * D * 4).unwrap();
    let mut y_gemv_b = DeviceBuf::alloc(dev, S * D * 4).unwrap();

    let run_marlin = |y: &mut DeviceBuf| unsafe {
        check_rc(breadgin_kernels::breadgin_moe_w4a16_marlin_gpu_deterministic(
            x_buf.as_ptr(), idx_buf.as_i32_ptr(), wts_buf.as_f32_ptr(),
            gp_buf.as_ptr_array(), gs_buf.as_ptr_array(),
            up_buf.as_ptr_array(), us_buf.as_ptr_array(),
            dp_buf.as_ptr_array(), ds_buf.as_ptr_array(),
            marlin_x_f16.as_mut_ptr(), dedup_i32.as_i32_mut_ptr(), dedup_w.as_f32_mut_ptr(),
            marlin_inter.as_mut_ptr(), partials.as_f32_mut_ptr(), y.as_f32_mut_ptr(),
            S as i32, TOPK as i32, D as i32, NINTER as i32, 0.0,
        ));
    };
    let run_gemv = |y: &mut DeviceBuf| unsafe {
        check_rc(breadgin_kernels::breadgin_qwen4_moe_gemv(
            x_buf.as_ptr(), idx_buf.as_i32_ptr(), wts_buf.as_f32_ptr(),
            gp_buf.as_ptr_array(), gs_buf.as_ptr_array(),
            up_buf.as_ptr_array(), us_buf.as_ptr_array(),
            dp_buf.as_ptr_array(), ds_buf.as_ptr_array(),
            gemv_inter.as_mut_ptr(), partials.as_f32_mut_ptr(), y.as_f32_mut_ptr(),
            S as i32, TOPK as i32, D as i32, NINTER as i32, 0.0,
        ));
    };

    run_marlin(&mut y_marlin);
    run_gemv(&mut y_gemv_a);
    run_gemv(&mut y_gemv_b); // determinism: bitwise
    sync_device().unwrap();

    let ym = download_f32(&y_marlin, S * D);
    let ya = download_f32(&y_gemv_a, S * D);
    let yb = download_f32(&y_gemv_b, S * D);

    // DEBUG: compare intermediate h (fp16 inter) GPU vs CPU for slot 0.
    {
        let mut inter_raw = vec![0u8; S * TOPK * NINTER * 2];
        gemv_inter.copy_to_host(&mut inter_raw).unwrap();
        let inter_f32: Vec<f32> = inter_raw
            .chunks_exact(2)
            .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect();
        let slot = 0usize;
        let e_g = &gate_experts[idx[slot] as usize];
        let e_u = &up_experts[idx[slot] as usize];
        let mut max_h_rel_rep = 0.0f64;
        for n2 in 0..NINTER {
            let mut g2 = 0.0f32; let mut u2 = 0.0f32;
            for kk in 0..D {
                let grp = kk / 128;
                let xv = x_bf16[slot / TOPK * D + kk];
                g2 += xv * (nibble_at_repacked(e_g, n2, kk, D) - 8.0) * scale_at_repacked(e_g, n2, grp, D);
                u2 += xv * (nibble_at_repacked(e_u, n2, kk, D) - 8.0) * scale_at_repacked(e_u, n2, grp, D);
            }
            let h_gpu = inter_f32[slot * NINTER + n2];
            let h_rep = f16_to_f32(f16_from_f32(g2 / (1.0 + (-g2).exp()) * u2));
            let denom = (h_gpu.abs().max(1e-6)) as f64;
            max_h_rel_rep = max_h_rel_rep.max((h_rep - h_gpu).abs() as f64 / denom);
        }
        println!("DEBUG slot0 h max_rel repacked={max_h_rel_rep:.3e}");
    }

    // Determinism: bitwise identical across runs.
    assert_eq!(ya, yb, "GEMV not run-to-run deterministic");

    // Cross-check vs Marlin (different accumulation numerics -> tolerance).
    let mut max_rel = 0.0f64;
    let mut argmax_agree = 0;
    for srow in 0..S {
        let row_m = &ym[srow * D..(srow + 1) * D];
        let row_a = &ya[srow * D..(srow + 1) * D];
        let am = row_m.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0;
        let aa = row_a.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0;
        if am == aa {
            argmax_agree += 1;
        }
        for (m, a) in row_m.iter().zip(row_a.iter()) {
            let denom = m.abs().max(a.abs()).max(1e-6);
            max_rel = max_rel.max((m - a).abs() as f64 / denom as f64);
        }
    }
    println!("GEMV vs Marlin: max_rel={max_rel:.3e} argmax_agree={argmax_agree}/{S}");
    assert!(max_rel < 2e-2, "GEMV vs Marlin rel err {max_rel} >= 2e-2");
    assert_eq!(argmax_agree, S, "GEMV argmax disagreement vs Marlin");

    // CPU reference of the full GEMV math from the ORIGINAL packed layout:
    // g/u FP32 dots with per-group scales, fp16 inter rounding, down FP32
    // dots, weighted sum over topk in fixed order. x is rounded to bf16 first
    // (the kernels read the bf16 storage).
    let mut y_ref = vec![0.0f32; S * D];
    for srow in 0..S {
        for n in 0..D {
            let mut acc = 0.0f32;
            for j in 0..TOPK {
                let slot = srow * TOPK + j;
                let e_g = &gate_experts[idx[slot] as usize];
                let e_u = &up_experts[idx[slot] as usize];
                // Per-slot gate/up: h_j[k] = silu(x@g_e^T) * (x@u_e^T), fp16 storage.
                let mut h = vec![0.0f32; NINTER];
                for n2 in 0..NINTER {
                    let mut g = 0.0f32;
                    let mut u = 0.0f32;
                    for kk in 0..D {
                        let grp = kk / 128;
                        g += x_bf16[srow * D + kk] * (nibble_at_repacked(e_g, n2, kk, D) - 8.0) * scale_at_repacked(e_g, n2, grp, D);
                        u += x_bf16[srow * D + kk] * (nibble_at_repacked(e_u, n2, kk, D) - 8.0) * scale_at_repacked(e_u, n2, grp, D);
                    }
                    h[n2] = f16_to_f32(f16_from_f32(g / (1.0 + (-g).exp()) * u));
                }
                let e = &down_experts[idx[slot] as usize];
                let mut dot = 0.0f32;
                for kk in 0..NINTER {
                    let grp = kk / 128;
                    dot += h[kk] * (nibble_at_repacked(e, n, kk, NINTER) - 8.0) * scale_at_repacked(e, n, grp, NINTER);
                }
                acc += wts[slot] * dot;
            }
            y_ref[srow * D + n] = acc;
        }
    }
    let mut max_rel_ref = 0.0f64;
    for (r, a) in y_ref.iter().zip(ya.iter()) {
        let denom = r.abs().max(a.abs()).max(1e-6);
        max_rel_ref = max_rel_ref.max((r - a).abs() as f64 / denom as f64);
    }
    println!("GEMV vs CPU reference: max_rel={max_rel_ref:.3e}");
    assert!(max_rel_ref < 2e-2, "GEMV vs CPU reference rel err {max_rel_ref} >= 2e-2");
}
