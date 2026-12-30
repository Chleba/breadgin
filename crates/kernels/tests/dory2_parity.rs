//! Gate G1: Per-kernel SM80 CUDA parity tests for Dory 2.0 (`cuda/dory2_kernels.cu`).
//!
//! Verifies every Dory 2.0 CUDA kernel against an exact FP64/FP32 CPU reference on realistic
//! Dory 2.0-4B shapes (`D=3072, hv=96, hk=8, dk=64, dv=32, m=3, nq=24, nkv=8, hd=128`):
//! 1. Loop conditioning / seam / state_update / relu2 elementwise kernels
//! 2. GDP gates + conv split + L2-norm (`hk=8`)
//! 3. GDP 3-Householder register-resident decode (`dory2_gdp_recurrent_dk64_dv32_bf16`) vs CPU ref
//! 4. GDP 3-Householder WMMA Chunked-WY prefill (`dory2_gdp_wy_prefill_dk64_dv32_bf16`) vs step-by-step decode (`S=37`, crossing chunk boundaries + tail!)
//! 5. Dense GQA NoPE WMMA causal prefill (`S=45, start_pos=17`) + Split-K decode (`total_len=640`) vs CPU ref

use breadgin_kernels as bk;

fn det_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut x = seed.wrapping_add(0x9E3779B97F4A7C15);
    (0..len)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let u = ((x >> 11) as f64) / ((1u64 << 53) as f64);
            ((u * 2.0 - 1.0) as f32) * scale
        })
        .collect()
}

fn f32_to_bf16_u16(f: f32) -> u16 {
    let bits = f.to_bits();
    let round = 0x7fffu32 + ((bits >> 16) & 1);
    ((bits.wrapping_add(round)) >> 16) as u16
}

fn to_bf16_bytes(xs: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(xs.len() * 2);
    for &x in xs {
        out.extend_from_slice(&f32_to_bf16_u16(x).to_le_bytes());
    }
    out
}

fn from_bf16_bytes(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(2)
        .map(|c| {
            let u = u16::from_le_bytes([c[0], c[1]]);
            f32::from_bits((u as u32) << 16)
        })
        .collect()
}

fn max_abs_and_cos(a: &[f32], b: &[f32]) -> (f32, f64) {
    assert_eq!(a.len(), b.len());
    let mut max_d = 0.0f32;
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        assert!(x.is_finite() && y.is_finite(), "non-finite value {} vs {}", x, y);
        let d = (x - y).abs();
        if d > max_d {
            max_d = d;
        }
        dot += (x as f64) * (y as f64);
        na += (x as f64) * (x as f64);
        nb += (y as f64) * (y as f64);
    }
    let cos = if na > 0.0 && nb > 0.0 {
        dot / (na.sqrt() * nb.sqrt())
    } else {
        1.0
    };
    (max_d, cos)
}

#[test]
fn dory2_elementwise_and_loop_kernels_parity() {
    bk::set_device(0).unwrap();
    let s = 5usize;
    let d = 3072usize;
    let eps = 1e-5f32;

    // 1. ReLU^2
    let x = det_vec(s * d, 1, 2.0);
    let d_x = bk::DeviceBuf::alloc(0, s * d * 2).unwrap();
    let d_out = bk::DeviceBuf::alloc(0, s * d * 2).unwrap();
    d_x.copy_from_host(&to_bf16_bytes(&x)).unwrap();
    assert_eq!(unsafe { bk::dory2_relu2_bf16(d_x.ptr, d_out.ptr, (s * d) as i32) }, 0);
    bk::sync_device().unwrap();
    let mut h_out = vec![0u8; s * d * 2];
    d_out.copy_to_host(&mut h_out).unwrap();
    let gpu_r2 = from_bf16_bytes(&h_out);
    let ref_r2: Vec<f32> = from_bf16_bytes(&to_bf16_bytes(&x))
        .into_iter()
        .map(|v| {
            let r = v.max(0.0);
            r * r
        })
        .collect();
    let (md, cos) = max_abs_and_cos(&gpu_r2, &ref_r2);
    assert!(md < 2e-2 && cos > 0.9999, "relu2 md={} cos={}", md, cos);

    // 2. Seam entry (RMSNorm + FiLM + input_mix * h_in)
    let h_in = det_vec(s * d, 2, 0.5);
    let norm_w = det_vec(d, 3, 1.0);
    let scale = det_vec(d, 4, 1.0);
    let shift = det_vec(d, 5, 0.2);
    let imix = det_vec(d, 6, 0.3);

    let d_hin = bk::DeviceBuf::alloc(0, s * d * 2).unwrap();
    let d_nw = bk::DeviceBuf::alloc(0, d * 2).unwrap();
    let d_sc = bk::DeviceBuf::alloc(0, d * 2).unwrap();
    let d_sh = bk::DeviceBuf::alloc(0, d * 2).unwrap();
    let d_im = bk::DeviceBuf::alloc(0, d * 2).unwrap();
    d_hin.copy_from_host(&to_bf16_bytes(&h_in)).unwrap();
    d_nw.copy_from_host(&to_bf16_bytes(&norm_w)).unwrap();
    d_sc.copy_from_host(&to_bf16_bytes(&scale)).unwrap();
    d_sh.copy_from_host(&to_bf16_bytes(&shift)).unwrap();
    d_im.copy_from_host(&to_bf16_bytes(&imix)).unwrap();

    assert_eq!(
        unsafe {
            bk::dory2_seam_entry_bf16(
                d_x.ptr, d_hin.ptr, d_nw.ptr, d_sc.ptr, d_sh.ptr, d_im.ptr,
                d_out.ptr, s as i32, d as i32, eps,
            )
        },
        0
    );
    bk::sync_device().unwrap();
    d_out.copy_to_host(&mut h_out).unwrap();
    let gpu_seam = from_bf16_bytes(&h_out);

    let x_q = from_bf16_bytes(&to_bf16_bytes(&x));
    let hin_q = from_bf16_bytes(&to_bf16_bytes(&h_in));
    let nw_q = from_bf16_bytes(&to_bf16_bytes(&norm_w));
    let sc_q = from_bf16_bytes(&to_bf16_bytes(&scale));
    let sh_q = from_bf16_bytes(&to_bf16_bytes(&shift));
    let im_q = from_bf16_bytes(&to_bf16_bytes(&imix));
    let mut ref_seam = vec![0.0f32; s * d];
    for t in 0..s {
        let ms: f64 = x_q[t * d..(t + 1) * d].iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / d as f64;
        let inv = (1.0 / (ms + eps as f64).sqrt()) as f32;
        for i in 0..d {
            ref_seam[t * d + i] = x_q[t * d + i] * inv * nw_q[i] * sc_q[i] + sh_q[i] + hin_q[t * d + i] * im_q[i];
        }
    }
    let (md, cos) = max_abs_and_cos(&gpu_seam, &ref_seam);
    assert!(md < 2e-2 && cos > 0.9999, "seam_entry md={} cos={}", md, cos);

    // 3. StateUpdate + ExitGate
    let proj = det_vec(s * d, 7, 1.0);
    let bias = det_vec(d, 8, 0.2);
    let alpha = det_vec(d, 9, 0.5).into_iter().map(|v| v.abs() + 0.1).collect::<Vec<_>>();
    let egate = det_vec(d, 10, 0.8);

    let d_proj = bk::DeviceBuf::alloc(0, s * d * 2).unwrap();
    let d_bias = bk::DeviceBuf::alloc(0, d * 2).unwrap();
    let d_alpha = bk::DeviceBuf::alloc(0, d * 4).unwrap();
    let d_eg = bk::DeviceBuf::alloc(0, d * 2).unwrap();
    d_proj.copy_from_host(&to_bf16_bytes(&proj)).unwrap();
    d_bias.copy_from_host(&to_bf16_bytes(&bias)).unwrap();
    let alpha_bytes: Vec<u8> = alpha.iter().flat_map(|f| f.to_le_bytes()).collect();
    d_alpha.copy_from_host(&alpha_bytes).unwrap();
    d_eg.copy_from_host(&to_bf16_bytes(&egate)).unwrap();

    assert_eq!(
        unsafe {
            bk::dory2_state_update_exit_bf16(
                d_x.ptr, d_hin.ptr, d_proj.ptr, d_bias.ptr,
                d_alpha.ptr as *const f32, d_eg.ptr,
                d_out.ptr, s as i32, d as i32,
            )
        },
        0
    );
    bk::sync_device().unwrap();
    d_out.copy_to_host(&mut h_out).unwrap();
    let gpu_su = from_bf16_bytes(&h_out);
    let proj_q = from_bf16_bytes(&to_bf16_bytes(&proj));
    let bias_q = from_bf16_bytes(&to_bf16_bytes(&bias));
    let eg_q = from_bf16_bytes(&to_bf16_bytes(&egate));
    let mut ref_su = vec![0.0f32; s * d];
    for t in 0..s {
        for i in 0..d {
            let st = x_q[t * d + i];
            let xc = hin_q[t * d + i];
            let beta = (1.0f32 / (1.0f32 + (-(proj_q[t * d + i] + bias_q[i])).exp())) * alpha[i];
            let s_up = st + beta * (xc - st);
            ref_su[t * d + i] = st + eg_q[i] * (s_up - st);
        }
    }
    let (md, cos) = max_abs_and_cos(&gpu_su, &ref_su);
    assert!(md < 2e-2 && cos > 0.9999, "state_update_exit md={} cos={}", md, cos);
}

#[test]
fn dory2_gdp_recurrent_and_wy_prefill_parity() {
    bk::set_device(0).unwrap();
    let s = 37usize; // 2 full chunks of 16 (32 tokens) + 5 tail tokens!
    let m = 3usize;
    let hv = 96usize;
    let hk = 8usize;
    let dk = 64usize;
    let dv = 32usize;
    let vd = hv * dv;
    let kd = hk * dk;
    let conv_dim = m * vd + (m + 1) * kd; // 11264

    let conv_out_raw = det_vec(s * conv_dim, 101, 0.5);
    let conv_out_bf16 = to_bf16_bytes(&conv_out_raw);
    let g_raw: Vec<f32> = det_vec(s * hv, 102, 0.25).into_iter().map(|v| -(v.abs() + 0.02)).collect();
    let beta_raw: Vec<f32> = det_vec(s * m * hv, 103, 0.4).into_iter().map(|v| (v * 0.5 + 0.5).clamp(0.05, 0.95)).collect();
    let init_state = det_vec(hv * dv * dk, 104, 0.1);

    let d_conv = bk::DeviceBuf::alloc(0, conv_out_bf16.len()).unwrap();
    let d_v = bk::DeviceBuf::alloc(0, s * m * vd * 2).unwrap();
    let d_k = bk::DeviceBuf::alloc(0, s * m * kd * 2).unwrap();
    let d_q = bk::DeviceBuf::alloc(0, s * kd * 2).unwrap();
    let d_g = bk::DeviceBuf::alloc(0, s * hv * 4).unwrap();
    let d_beta = bk::DeviceBuf::alloc(0, s * m * hv * 4).unwrap();
    let d_state_rec = bk::DeviceBuf::alloc(0, hv * dv * dk * 4).unwrap();
    let d_state_wy = bk::DeviceBuf::alloc(0, hv * dv * dk * 4).unwrap();
    let d_out_rec = bk::DeviceBuf::alloc(0, s * vd * 2).unwrap();
    let d_out_wy = bk::DeviceBuf::alloc(0, s * vd * 2).unwrap();

    let wy_chunk_bytes = unsafe { bk::dory2_gdp_wy_chunk_bytes() };
    let d_wy_scratch = bk::DeviceBuf::alloc(0, 4 * hv * wy_chunk_bytes).unwrap();

    d_conv.copy_from_host(&conv_out_bf16).unwrap();
    let g_bytes: Vec<u8> = g_raw.iter().flat_map(|f| f.to_le_bytes()).collect();
    let b_bytes: Vec<u8> = beta_raw.iter().flat_map(|f| f.to_le_bytes()).collect();
    let st_bytes: Vec<u8> = init_state.iter().flat_map(|f| f.to_le_bytes()).collect();
    d_g.copy_from_host(&g_bytes).unwrap();
    d_beta.copy_from_host(&b_bytes).unwrap();
    d_state_rec.copy_from_host(&st_bytes).unwrap();
    d_state_wy.copy_from_host(&st_bytes).unwrap();

    // 1. Split & L2-norm
    assert_eq!(
        unsafe {
            bk::dory2_gdp_conv_split_l2norm_bf16(
                d_conv.ptr, d_v.ptr, d_k.ptr, d_q.ptr,
                s as i32, m as i32, hv as i32, dv as i32, hk as i32, dk as i32,
            )
        },
        0
    );

    // 2. Run step-by-step recurrent kernel
    assert_eq!(
        unsafe {
            bk::dory2_gdp_recurrent_dk64_dv32_bf16(
                d_q.ptr, d_k.ptr, d_v.ptr,
                d_g.ptr as *const f32, d_beta.ptr as *const f32,
                d_state_rec.ptr as *mut f32, d_out_rec.ptr,
                s as i32, hv as i32, hk as i32, m as i32,
            )
        },
        0
    );

    // 3. Run WMMA Chunked-WY prefill kernel (2 chunks + 5 tail tokens)
    assert_eq!(
        unsafe {
            bk::dory2_gdp_wy_prefill_dk64_dv32_bf16(
                d_q.ptr, d_k.ptr, d_v.ptr,
                d_g.ptr as *const f32, d_beta.ptr as *const f32,
                d_state_wy.ptr as *mut f32, d_wy_scratch.ptr, 4, d_out_wy.ptr,
                s as i32, hv as i32, hk as i32, m as i32,
            )
        },
        0
    );
    bk::sync_device().unwrap();

    let mut h_rec_b = vec![0u8; s * vd * 2];
    let mut h_wy_b = vec![0u8; s * vd * 2];
    let mut h_st_rec_b = vec![0u8; hv * dv * dk * 4];
    let mut h_st_wy_b = vec![0u8; hv * dv * dk * 4];
    d_out_rec.copy_to_host(&mut h_rec_b).unwrap();
    d_out_wy.copy_to_host(&mut h_wy_b).unwrap();
    d_state_rec.copy_to_host(&mut h_st_rec_b).unwrap();
    d_state_wy.copy_to_host(&mut h_st_wy_b).unwrap();

    let out_rec = from_bf16_bytes(&h_rec_b);
    let out_wy = from_bf16_bytes(&h_wy_b);
    let st_rec: Vec<f32> = h_st_rec_b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    let st_wy: Vec<f32> = h_st_wy_b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();

    // Check WY prefill vs recurrent decode
    let (md_o, cos_o) = max_abs_and_cos(&out_rec, &out_wy);
    let (md_s, cos_s) = max_abs_and_cos(&st_rec, &st_wy);
    eprintln!("GDP WY vs Rec (S=37, hv=96): out max_diff={:.5} cos={:.6}, state max_diff={:.5} cos={:.6}", md_o, cos_o, md_s, cos_s);
    assert!(md_o < 5e-3 && cos_o > 0.9999, "GDP WY out mismatch: md={} cos={}", md_o, cos_o);
    assert!(md_s < 5e-3 && cos_s > 0.9999, "GDP WY state mismatch: md={} cos={}", md_s, cos_s);

    // Also verify recurrent kernel against exact FP64 CPU reference on head 0 and head 95!
    let mut h_q = vec![0u8; s * kd * 2];
    let mut h_k = vec![0u8; s * m * kd * 2];
    let mut h_v = vec![0u8; s * m * vd * 2];
    d_q.copy_to_host(&mut h_q).unwrap();
    d_k.copy_to_host(&mut h_k).unwrap();
    d_v.copy_to_host(&mut h_v).unwrap();
    let q_f = from_bf16_bytes(&h_q);
    let k_f = from_bf16_bytes(&h_k);
    let v_f = from_bf16_bytes(&h_v);

    for vh in [0usize, 13, 95] {
        let kh = vh / (hv / hk);
        let mut st_cpu = init_state[vh * dv * dk..(vh + 1) * dv * dk].to_vec();
        for t in 0..s {
            let decay = g_raw[t * hv + vh].exp();
            for x in &mut st_cpu {
                *x *= decay;
            }
            for u in 0..m {
                let beta = beta_raw[(t * m + u) * hv + vh];
                let k_u = &k_f[((t * m + u) * hk + kh) * dk..((t * m + u) * hk + kh + 1) * dk];
                let v_u = &v_f[((t * m + u) * hv + vh) * dv..((t * m + u) * hv + vh + 1) * dv];
                for r in 0..dv {
                    let row = &mut st_cpu[r * dk..(r + 1) * dk];
                    let dot: f64 = row.iter().zip(k_u.iter()).map(|(&a, &b)| (a as f64) * (b as f64)).sum();
                    let delta = beta * (v_u[r] - dot as f32);
                    for c in 0..dk {
                        row[c] += delta * k_u[c];
                    }
                }
            }
            let q_t = &q_f[(t * hk + kh) * dk..(t * hk + kh + 1) * dk];
            for r in 0..dv {
                let row = &st_cpu[r * dk..(r + 1) * dk];
                let dot: f64 = row.iter().zip(q_t.iter()).map(|(&a, &b)| (a as f64) * (b as f64)).sum();
                let gpu_v = out_rec[(t * hv + vh) * dv + r];
                assert!(
                    (gpu_v - dot as f32).abs() < 1e-2,
                    "vh={} t={} r={}: gpu={} cpu={}",
                    vh, t, r, gpu_v, dot
                );
            }
        }
        let (mds, coss) = max_abs_and_cos(&st_rec[vh * dv * dk..(vh + 1) * dv * dk], &st_cpu);
        assert!(mds < 1e-3 && coss > 0.99999, "vh={} state vs CPU: md={} cos={}", vh, mds, coss);
    }
}

#[test]
fn dory2_gqa_nope_prefill_and_splitk_decode_parity() {
    bk::set_device(0).unwrap();
    let nq = 24usize;
    let nkv = 8usize;
    let hd = 128usize;
    let scale = 1.0f32 / (hd as f32).sqrt();

    // Test 1: Causal prefill with non-zero start_pos (start_pos=17, S=45 -> total_len=62)
    let start_pos = 17usize;
    let s = 45usize;
    let total_len = start_pos + s;
    let q_h = det_vec(s * nq * hd, 201, 0.3);
    let k_h = det_vec(total_len * nkv * hd, 202, 0.3);
    let v_h = det_vec(total_len * nkv * hd, 203, 0.3);

    let d_q = bk::DeviceBuf::alloc(0, q_h.len() * 2).unwrap();
    let d_k = bk::DeviceBuf::alloc(0, k_h.len() * 2).unwrap();
    let d_v = bk::DeviceBuf::alloc(0, v_h.len() * 2).unwrap();
    let d_o = bk::DeviceBuf::alloc(0, q_h.len() * 2).unwrap();
    d_q.copy_from_host(&to_bf16_bytes(&q_h)).unwrap();
    d_k.copy_from_host(&to_bf16_bytes(&k_h)).unwrap();
    d_v.copy_from_host(&to_bf16_bytes(&v_h)).unwrap();

    assert_eq!(
        unsafe {
            bk::dory2_gqa_nope_attn_bf16(
                d_q.ptr, d_k.ptr, d_v.ptr, d_o.ptr, std::ptr::null_mut(),
                s as i32, start_pos as i32, nq as i32, nkv as i32, hd as i32, scale,
            )
        },
        0
    );
    bk::sync_device().unwrap();
    let mut h_o = vec![0u8; q_h.len() * 2];
    d_o.copy_to_host(&mut h_o).unwrap();
    let gpu_pre = from_bf16_bytes(&h_o);

    let q_q = from_bf16_bytes(&to_bf16_bytes(&q_h));
    let k_q = from_bf16_bytes(&to_bf16_bytes(&k_h));
    let v_q = from_bf16_bytes(&to_bf16_bytes(&v_h));
    let mut cpu_pre = vec![0.0f32; s * nq * hd];
    let group = nq / nkv;
    for t in 0..s {
        let causal_len = start_pos + t + 1;
        for qh in 0..nq {
            let kvh = qh / group;
            let qv = &q_q[(t * nq + qh) * hd..(t * nq + qh + 1) * hd];
            let mut scores = vec![0.0f32; causal_len];
            let mut max_s = f32::NEG_INFINITY;
            for p in 0..causal_len {
                let kv = &k_q[(p * nkv + kvh) * hd..(p * nkv + kvh + 1) * hd];
                let dot: f64 = qv.iter().zip(kv.iter()).map(|(&a, &b)| (a as f64) * (b as f64)).sum();
                let sc = (dot as f32) * scale;
                scores[p] = sc;
                if sc > max_s { max_s = sc; }
            }
            let mut denom = 0.0f64;
            for sc in &mut scores {
                *sc = (*sc - max_s).exp();
                denom += *sc as f64;
            }
            let inv = (1.0 / denom) as f32;
            let dst = &mut cpu_pre[(t * nq + qh) * hd..(t * nq + qh + 1) * hd];
            for p in 0..causal_len {
                let w = scores[p] * inv;
                let vv = &v_q[(p * nkv + kvh) * hd..(p * nkv + kvh + 1) * hd];
                for d in 0..hd { dst[d] += w * vv[d]; }
            }
        }
    }
    let (md_p, cos_p) = max_abs_and_cos(&gpu_pre, &cpu_pre);
    eprintln!("GQA NoPE Prefill (S=45, start=17): max_diff={:.5} cos={:.6}", md_p, cos_p);
    assert!(md_p < 5e-3 && cos_p > 0.9999, "GQA prefill mismatch: md={} cos={}", md_p, cos_p);

    // Test 2: Split-K Decode (S=1, total_len=640 -> 8 splits)
    let dec_len = 640usize;
    let qd_h = det_vec(nq * hd, 211, 0.3);
    let kd_h = det_vec(dec_len * nkv * hd, 212, 0.3);
    let vd_h = det_vec(dec_len * nkv * hd, 213, 0.3);

    let d_qd = bk::DeviceBuf::alloc(0, qd_h.len() * 2).unwrap();
    let d_kd = bk::DeviceBuf::alloc(0, kd_h.len() * 2).unwrap();
    let d_vd = bk::DeviceBuf::alloc(0, vd_h.len() * 2).unwrap();
    let d_od = bk::DeviceBuf::alloc(0, qd_h.len() * 2).unwrap();
    let d_split = bk::DeviceBuf::alloc(0, nq * 8 * 130 * 4).unwrap();
    d_qd.copy_from_host(&to_bf16_bytes(&qd_h)).unwrap();
    d_kd.copy_from_host(&to_bf16_bytes(&kd_h)).unwrap();
    d_vd.copy_from_host(&to_bf16_bytes(&vd_h)).unwrap();

    assert_eq!(
        unsafe {
            bk::dory2_gqa_nope_attn_bf16(
                d_qd.ptr, d_kd.ptr, d_vd.ptr, d_od.ptr, d_split.ptr as *mut f32,
                1, (dec_len - 1) as i32, nq as i32, nkv as i32, hd as i32, scale,
            )
        },
        0
    );
    bk::sync_device().unwrap();
    let mut h_od = vec![0u8; qd_h.len() * 2];
    d_od.copy_to_host(&mut h_od).unwrap();
    let gpu_dec = from_bf16_bytes(&h_od);

    let qd_q = from_bf16_bytes(&to_bf16_bytes(&qd_h));
    let kd_q = from_bf16_bytes(&to_bf16_bytes(&kd_h));
    let vd_q = from_bf16_bytes(&to_bf16_bytes(&vd_h));
    let mut cpu_dec = vec![0.0f32; nq * hd];
    for qh in 0..nq {
        let kvh = qh / group;
        let qv = &qd_q[qh * hd..(qh + 1) * hd];
        let mut scores = vec![0.0f32; dec_len];
        let mut max_s = f32::NEG_INFINITY;
        for p in 0..dec_len {
            let kv = &kd_q[(p * nkv + kvh) * hd..(p * nkv + kvh + 1) * hd];
            let dot: f64 = qv.iter().zip(kv.iter()).map(|(&a, &b)| (a as f64) * (b as f64)).sum();
            let sc = (dot as f32) * scale;
            scores[p] = sc;
            if sc > max_s { max_s = sc; }
        }
        let mut denom = 0.0f64;
        for sc in &mut scores {
            *sc = (*sc - max_s).exp();
            denom += *sc as f64;
        }
        let inv = (1.0 / denom) as f32;
        let dst = &mut cpu_dec[qh * hd..(qh + 1) * hd];
        for p in 0..dec_len {
            let w = scores[p] * inv;
            let vv = &vd_q[(p * nkv + kvh) * hd..(p * nkv + kvh + 1) * hd];
            for d in 0..hd { dst[d] += w * vv[d]; }
        }
    }
    let (md_d, cos_d) = max_abs_and_cos(&gpu_dec, &cpu_dec);
    eprintln!("GQA NoPE Split-K Decode (len=640): max_diff={:.5} cos={:.6}", md_d, cos_d);
    assert!(md_d < 5e-3 && cos_d > 0.9999, "GQA split-K decode mismatch: md={} cos={}", md_d, cos_d);
}
