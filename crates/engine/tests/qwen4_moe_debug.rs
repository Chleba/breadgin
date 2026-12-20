//! TEMP bisect: qwen4 MoE Marlin decode-path fault isolation.
//! Run: cargo test --release -p breadgin-engine --test qwen4_moe_debug -- --nocapture

use breadgin_engine::models::load_family_config;
use breadgin_kernels::{check, set_device, CublasHandle, DeviceBuf};
use std::path::Path;

fn bf16_vec(n: usize, seed: u64) -> Vec<u8> {
    // deterministic bf16 values in [-0.5, 0.5]
    let mut s = seed;
    let mut out = Vec::with_capacity(n * 2);
    for _ in 0..n {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let f = ((s >> 33) as f32 / (u32::MAX as f32) - 0.5) * 0.1;
        let h = f16_from_f32(f);
        out.extend_from_slice(&h.to_le_bytes());
    }
    out
}

fn f16_from_f32(f: f32) -> u16 {
    // RNE conversion via f32 bits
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

#[test]
fn qwen4_marlin_prefill_sweep() {
    let model_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../synth-qwen4").canonicalize().unwrap();
    let dev = 0;
    set_device(dev).unwrap();
    let (mut cfg, family) = load_family_config(&model_dir).unwrap();
    cfg.text_config = family.engine_text_config(&cfg).unwrap();
    let tc = &cfg.text_config;
    let plan = family.layer_plan(&cfg).unwrap();
    let shards = breadgin_engine::safetensors::ModelShards::open_for_layers(&model_dir, &[3], false, false).unwrap();
    let lw = family.load_layer_weights(&shards, dev, &cfg, tc, plan[3], 3).unwrap();
    let moe = match &lw.mlp {
        breadgin_engine::model::MlpWeights::Moe(m) => m,
        _ => panic!("expected MoE"),
    };
    let d = tc.hidden_size;
    let e = tc.n_routed_experts;
    let k = tc.num_experts_per_tok;
    println!("dims: d={} e={} k={} moe_inter={}", d, e, k, tc.moe_intermediate_size);

    // Scratch identical in shape to DeviceScratch for t=2048.
    let t = 2048usize;
    let moe_x_f16 = DeviceBuf::alloc(dev, t.max(64) * d * 2).unwrap();
    let max_tiles16 = (t.min(64) * k) / 16 + 288;
    let max_tiles32 = (t * k) / 32 + 288;
    let max_tiles64 = (t * k) / 64 + 288;
    let dedup_i32_len = (1 + 34 * max_tiles16).max(1 + 66 * max_tiles32).max(1 + 130 * max_tiles64).max(1153);
    let dedup_w_len = (16 * max_tiles16).max(32 * max_tiles32).max(64 * max_tiles64).max(512);
    let moe_inter_rows = (16 * max_tiles16).max(32 * max_tiles32).max(64 * max_tiles64).max(64 * 8);
    let moe_dedup_i32 = DeviceBuf::alloc(dev, dedup_i32_len * 4).unwrap();
    let moe_dedup_w = DeviceBuf::alloc(dev, dedup_w_len * 4).unwrap();
    let moe_inter_f16 = DeviceBuf::alloc(dev, moe_inter_rows * tc.moe_intermediate_size * 2).unwrap();
    let moe_partials_f32 = DeviceBuf::alloc(dev, t.max(64) * k * d * 4).unwrap();
    let moe_acc_f32 = DeviceBuf::alloc(dev, t * d * 4).unwrap();

    for &s in &[3usize, 9, 16, 32, 48, 63, 64, 100] {
        let x_host = bf16_vec(s * d, 42);
        let x = DeviceBuf::from_bytes(dev, &x_host).unwrap();
        // Hand-valid indices: deterministic, in [0, e).
        let idx_host: Vec<i32> = (0..s * k).map(|i| (i * 7 % e) as i32).collect();
        let w_host: Vec<f32> = vec![0.1f32; s * k];
        let topk_idx = DeviceBuf::from_bytes(dev, unsafe {
            std::slice::from_raw_parts(idx_host.as_ptr() as *const u8, idx_host.len() * 4)
        }).unwrap();
        let topk_w = DeviceBuf::from_bytes(dev, unsafe {
            std::slice::from_raw_parts(w_host.as_ptr() as *const u8, w_host.len() * 4)
        }).unwrap();
        println!("--- marlin S={} ...", s);
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            check(unsafe {
                breadgin_kernels::breadgin_moe_w4a16_marlin_gpu(
                    x.as_ptr(),
                    topk_idx.as_i32_ptr(),
                    topk_w.as_f32_ptr(),
                    moe.d_gate_p_ptrs.as_ptr_array(),
                    moe.d_gate_s_ptrs.as_ptr_array(),
                    moe.d_up_p_ptrs.as_ptr_array(),
                    moe.d_up_s_ptrs.as_ptr_array(),
                    moe.d_down_p_ptrs.as_ptr_array(),
                    moe.d_down_s_ptrs.as_ptr_array(),
                    moe_x_f16.as_mut_ptr(),
                    moe_dedup_i32.as_i32_mut_ptr(),
                    moe_dedup_w.as_f32_mut_ptr(),
                    moe_inter_f16.as_mut_ptr(),
                    moe_partials_f32.as_f32_mut_ptr(),
                    moe_acc_f32.as_f32_mut_ptr(),
                    s as i32, k as i32, d as i32, tc.moe_intermediate_size as i32,
                    tc.swiglu_limit,
                )
            }, "marlin_sweep")
        }));
        match r {
            Ok(Ok(())) => {
                breadgin_kernels::sync_device().unwrap();
                println!("--- marlin S={} OK", s);
            }
            Ok(Err(e)) => panic!("marlin S={} FAULTED: {}", s, e),
            Err(_) => panic!("marlin S={} PANICKED", s),
        }
    }
    println!("ALL S OK");
}

#[test]
fn qwen4_marlin_decode_bisect() {
    let model_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../synth-qwen4").canonicalize().unwrap();
    let dev = 0;
    set_device(dev).unwrap();
    let (mut cfg, family) = load_family_config(&model_dir).unwrap();
    cfg.text_config = family.engine_text_config(&cfg).unwrap();
    let tc = &cfg.text_config;
    let plan = family.layer_plan(&cfg).unwrap();
    let shards = breadgin_engine::safetensors::ModelShards::open_for_layers(&model_dir, &[3], false, false).unwrap();
    let lw = family.load_layer_weights(&shards, dev, &cfg, tc, plan[3], 3).unwrap();
    let moe = match &lw.mlp {
        breadgin_engine::model::MlpWeights::Moe(m) => m,
        _ => panic!("expected MoE"),
    };
    let d = tc.hidden_size;
    let e = tc.n_routed_experts;
    let k = tc.num_experts_per_tok;
    let s = 3usize;
    println!("dims: d={} e={} k={} moe_inter={}", d, e, k, tc.moe_intermediate_size);

    let cublas = CublasHandle::new(dev).unwrap();

    // Input x [s, d] bf16
    let x_host = bf16_vec(s * d, 42);
    let x = DeviceBuf::from_bytes(dev, &x_host).unwrap();

    // Router logits GEMM (same as wiring)
    let logits = DeviceBuf::alloc(dev, s * e * 4).unwrap();
    check(unsafe {
        breadgin_kernels::breadgin_linear_bf16_to_f32(
            cublas.raw, x.as_ptr(), moe.router_weight.as_ptr(),
            logits.as_f32_mut_ptr(), s as i32, e as i32, d as i32,
        )
    }, "router_logits").unwrap();
    breadgin_kernels::sync_device().unwrap();
    let mut lg_raw = vec![0u8; s * e * 4];
    logits.copy_to_host(&mut lg_raw).unwrap();
    let lg: Vec<f32> = lg_raw.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
    let lg_min = lg.iter().cloned().fold(f32::INFINITY, f32::min);
    let lg_max = lg.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    println!("router logits: min={} max={} first8={:?}", lg_min, lg_max, &lg[..8]);
    println!("router logits GEMM ok");

    // Run the REAL qwen4 router kernel on these logits and dump the indices.
    let hist = DeviceBuf::alloc_zeroed(dev, e * 4).unwrap();
    let r_idx = DeviceBuf::alloc(dev, s * k * 4).unwrap();
    let r_w = DeviceBuf::alloc(dev, s * k * 4).unwrap();
    check(unsafe {
        breadgin_kernels::breadgin_qwen4_router_topk_hist(
            logits.as_f32_ptr(), r_idx.as_i32_mut_ptr(), r_w.as_f32_mut_ptr(),
            hist.as_mut_ptr() as *mut u32, s as i32, e as i32, k as i32,
        )
    }, "router_topk").unwrap();
    breadgin_kernels::sync_device().unwrap();
    let mut idx_raw = vec![0u8; s * k * 4];
    let mut w_raw = vec![0u8; s * k * 4];
    r_idx.copy_to_host(&mut idx_raw).unwrap();
    r_w.copy_to_host(&mut w_raw).unwrap();
    let idx_out: Vec<i32> = idx_raw
        .chunks_exact(4)
        .map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    let w_out: Vec<f32> = w_raw
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    println!("router idx: {:?}", idx_out);
    println!("router w (first 8): {:?}", &w_out[..8]);
    assert!(idx_out.iter().all(|&v| v >= 0 && (v as usize) < e), "router emitted OOB expert id!");
    let bad = *idx_out.iter().max().unwrap();
    println!("max idx = {}", bad);

    // HAND-VALID topk: expert i for slot i (mod e), weight 0.1
    let idx_host: Vec<i32> = (0..s * k).map(|i| (i * 7 % e) as i32).collect();
    let w_host: Vec<f32> = vec![0.1f32; s * k];
    let topk_idx = DeviceBuf::from_bytes(dev, unsafe {
        std::slice::from_raw_parts(idx_host.as_ptr() as *const u8, idx_host.len() * 4)
    }).unwrap();
    let topk_w = DeviceBuf::from_bytes(dev, unsafe {
        std::slice::from_raw_parts(w_host.as_ptr() as *const u8, w_host.len() * 4)
    }).unwrap();

    // Scratch (same sizes as DeviceScratch for t=2048)
    let t = 2048usize;
    let moe_x_f16 = DeviceBuf::alloc(dev, t.max(64) * d * 2).unwrap();
    let max_tiles16 = (t.min(64) * k) / 16 + 288;
    let max_tiles32 = (t * k) / 32 + 288;
    let max_tiles64 = (t * k) / 64 + 288;
    let dedup_i32_len = (1 + 34 * max_tiles16).max(1 + 66 * max_tiles32).max(1 + 130 * max_tiles64).max(1153);
    let dedup_w_len = (16 * max_tiles16).max(32 * max_tiles32).max(64 * max_tiles64).max(512);
    let moe_inter_rows = (16 * max_tiles16).max(32 * max_tiles32).max(64 * max_tiles64).max(64 * 8);
    let moe_dedup_i32 = DeviceBuf::alloc(dev, dedup_i32_len * 4).unwrap();
    let moe_dedup_w = DeviceBuf::alloc(dev, dedup_w_len * 4).unwrap();
    let moe_inter_f16 = DeviceBuf::alloc(dev, moe_inter_rows * tc.moe_intermediate_size * 2).unwrap();
    let moe_partials_f32 = DeviceBuf::alloc(dev, t.max(64) * k * d * 4).unwrap();
    let moe_acc_f32 = DeviceBuf::alloc(dev, t * d * 4).unwrap();

    println!("running marlin decode S={}...", s);
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        check(unsafe {
            breadgin_kernels::breadgin_moe_w4a16_marlin_gpu(
                x.as_ptr(),
                topk_idx.as_i32_ptr(),
                topk_w.as_f32_ptr(),
                moe.d_gate_p_ptrs.as_ptr_array(),
                moe.d_gate_s_ptrs.as_ptr_array(),
                moe.d_up_p_ptrs.as_ptr_array(),
                moe.d_up_s_ptrs.as_ptr_array(),
                moe.d_down_p_ptrs.as_ptr_array(),
                moe.d_down_s_ptrs.as_ptr_array(),
                moe_x_f16.as_mut_ptr(),
                moe_dedup_i32.as_i32_mut_ptr(),
                moe_dedup_w.as_f32_mut_ptr(),
                moe_inter_f16.as_mut_ptr(),
                moe_partials_f32.as_f32_mut_ptr(),
                moe_acc_f32.as_f32_mut_ptr(),
                s as i32, k as i32, d as i32, tc.moe_intermediate_size as i32,
                tc.swiglu_limit,
            )
        }, "marlin_bisect")
    }));
    match r {
        Ok(Ok(())) => {
            breadgin_kernels::sync_device().unwrap();
            println!("MARLIN OK with hand-valid indices -> router output is the suspect");
        }
        Ok(Err(e)) => panic!("MARLIN FAULTED with valid indices -> weights/kernel bug: {}", e),
        Err(_) => panic!("MARLIN PANICKED with valid indices"),
    }
}

// ---- MoE Marlin parity at qwen4 dims vs CPU reference ----
// GPU: breadgin_moe_w4a16_marlin_gpu_deterministic (the path qwen4 forward uses)
// on REAL synth-qwen4 layer-3 expert weights. CPU: unpack the raw
// compressed-tensors W4A16 payload (8 nibbles/i32, value = nibble - 8,
// per-(row, k/128) BF16 scales) and evaluate the grouped GEMM in f32.

fn bf16_bits_from_f32(f: f32) -> u16 {
    let b = f.to_bits();
    let lsb = (b >> 16) & 1;
    ((b + 0x7FFF + lsb) >> 16) as u16
}
fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Unpack [N, K/8] i32 (8 int4 nibbles per word, low nibble first) -> f32
/// nibble values (bias -8 applied later with the scale).
fn unpack_w4_rows(w: &[u8], n: usize, k: usize) -> Vec<f32> {
    let wpr = k / 8;
    let mut out = vec![0f32; n * k];
    for r in 0..n {
        for kw in 0..wpr {
            let off = (r * wpr + kw) * 4;
            let word = u32::from_le_bytes([w[off], w[off + 1], w[off + 2], w[off + 3]]);
            for j in 0..4u32 {
                for l in 0..2u32 {
                    let nib = ((word >> (j * 8 + l * 4)) & 0xF) as i32 - 8;
                    out[r * k + (kw * 8 + (j * 2 + l) as usize)] = nib as f32;
                }
            }
        }
    }
    out
}

fn silu(f: f32) -> f32 {
    f / (1.0 + (-f).exp())
}

#[test]
fn qwen4_moe_marlin_parity_cpu_ref() {
    let model_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../synth-qwen4").canonicalize().unwrap();
    let dev = 0;
    set_device(dev).unwrap();
    let (mut cfg, family) = load_family_config(&model_dir).unwrap();
    cfg.text_config = family.engine_text_config(&cfg).unwrap();
    let tc = &cfg.text_config;
    let plan = family.layer_plan(&cfg).unwrap();
    let shards = breadgin_engine::safetensors::ModelShards::open_for_layers(&model_dir, &[3], false, false).unwrap();
    let lw = family.load_layer_weights(&shards, dev, &cfg, tc, plan[3], 3).unwrap();
    let moe = match &lw.mlp {
        breadgin_engine::model::MlpWeights::Moe(m) => m,
        _ => panic!("expected MoE"),
    };
    let d = tc.hidden_size;
    let e = tc.n_routed_experts;
    let k = tc.num_experts_per_tok;
    let inter = tc.moe_intermediate_size;
    assert_eq!(tc.swiglu_limit, 0.0, "qwen4 has no swiglu clamp");

    for &s in &[5usize, 1] {
        // Proper BF16 activations in [-0.5, 0.5] (RNE quantized; CPU uses the
        // SAME quantized values so inputs are bit-identical).
        let mut seed = 42u64;
        let mut x_f32 = vec![0f32; s * d];
        let mut x_bytes = Vec::with_capacity(s * d * 2);
        for v in x_f32.iter_mut() {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let f = ((seed >> 33) as f32 / (u32::MAX as f32) - 0.5);
            *v = bf16_to_f32(bf16_bits_from_f32(f));
        }
        for v in &x_f32 {
            x_bytes.extend_from_slice(&bf16_bits_from_f32(*v).to_le_bytes());
        }
        let x = DeviceBuf::from_bytes(dev, &x_bytes).unwrap();

        // Hand-valid routing: expert (i*7 % e), weight 0.1.
        let idx_host: Vec<i32> = (0..s * k).map(|i| (i * 7 % e) as i32).collect();
        let w_host: Vec<f32> = vec![0.1f32; s * k];
        let topk_idx = DeviceBuf::from_bytes(dev, unsafe {
            std::slice::from_raw_parts(idx_host.as_ptr() as *const u8, idx_host.len() * 4)
        }).unwrap();
        let topk_w = DeviceBuf::from_bytes(dev, unsafe {
            std::slice::from_raw_parts(w_host.as_ptr() as *const u8, w_host.len() * 4)
        }).unwrap();

        // Scratch (same shape as DeviceScratch t=2048).
        let t = 2048usize;
        let moe_x_f16 = DeviceBuf::alloc(dev, t.max(64) * d * 2).unwrap();
        let max_tiles16 = (t.min(64) * k) / 16 + 288;
        let max_tiles32 = (t * k) / 32 + 288;
        let max_tiles64 = (t * k) / 64 + 288;
        let dedup_i32_len = (1 + 34 * max_tiles16).max(1 + 66 * max_tiles32).max(1 + 130 * max_tiles64).max(1153);
        let dedup_w_len = (16 * max_tiles16).max(32 * max_tiles32).max(64 * max_tiles64).max(512);
        let moe_inter_rows = (16 * max_tiles16).max(32 * max_tiles32).max(64 * max_tiles64).max(64 * 8);
        let moe_dedup_i32 = DeviceBuf::alloc(dev, dedup_i32_len * 4).unwrap();
        let moe_dedup_w = DeviceBuf::alloc(dev, dedup_w_len * 4).unwrap();
        let moe_inter_f16 = DeviceBuf::alloc(dev, moe_inter_rows * inter * 2).unwrap();
        let moe_partials_f32 = DeviceBuf::alloc(dev, t.max(64) * k * d * 4).unwrap();
        let y_f32 = DeviceBuf::alloc(dev, t * d * 4).unwrap();

        check(unsafe {
            breadgin_kernels::breadgin_moe_w4a16_marlin_gpu_deterministic(
                x.as_ptr(),
                topk_idx.as_i32_ptr(),
                topk_w.as_f32_ptr(),
                moe.d_gate_p_ptrs.as_ptr_array(),
                moe.d_gate_s_ptrs.as_ptr_array(),
                moe.d_up_p_ptrs.as_ptr_array(),
                moe.d_up_s_ptrs.as_ptr_array(),
                moe.d_down_p_ptrs.as_ptr_array(),
                moe.d_down_s_ptrs.as_ptr_array(),
                moe_x_f16.as_mut_ptr(),
                moe_dedup_i32.as_i32_mut_ptr(),
                moe_dedup_w.as_f32_mut_ptr(),
                moe_inter_f16.as_mut_ptr(),
                moe_partials_f32.as_f32_mut_ptr(),
                y_f32.as_f32_mut_ptr(),
                s as i32, k as i32, d as i32, inter as i32,
                tc.swiglu_limit,
            )
        }, "marlin_parity").unwrap();
        breadgin_kernels::sync_device().unwrap();

        let mut gpu_raw = vec![0u8; s * d * 4];
        y_f32.copy_to_host(&mut gpu_raw).unwrap();
        let gpu: Vec<f32> = gpu_raw.chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();

        // CPU reference from the RAW checkpoint payload.
        let mp = "model.language_model.layers.3.mlp";
        let mut max_diff = 0f32;
        for tok in 0..s {
            let mut y_ref = vec![0f32; d];
            for j in 0..k {
                let eid = idx_host[tok * k + j] as usize;
                let wt = w_host[tok * k + j];
                let (gp, _) = shards.get_bytes(&format!("{mp}.experts.{eid}.gate_proj.weight_packed")).unwrap();
                let (gw, _) = shards.load_as_bf16_bytes(&format!("{mp}.experts.{eid}.gate_proj.weight_scale")).unwrap();
                let (up, _) = shards.get_bytes(&format!("{mp}.experts.{eid}.up_proj.weight_packed")).unwrap();
                let (uw, _) = shards.load_as_bf16_bytes(&format!("{mp}.experts.{eid}.up_proj.weight_scale")).unwrap();
                let (dnp, _) = shards.get_bytes(&format!("{mp}.experts.{eid}.down_proj.weight_packed")).unwrap();
                let (dw, _) = shards.load_as_bf16_bytes(&format!("{mp}.experts.{eid}.down_proj.weight_scale")).unwrap();
                let wg = unpack_w4_rows(gp, inter, d);
                let wu = unpack_w4_rows(up, inter, d);
                let wd = unpack_w4_rows(dnp, d, inter);
                let sg: Vec<f32> = gw.chunks_exact(2).map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect();
                let su: Vec<f32> = uw.chunks_exact(2).map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect();
                let sd: Vec<f32> = dw.chunks_exact(2).map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect();
                let xrow = &x_f32[tok * d..(tok + 1) * d];
                let mut h = vec![0f32; inter];
                for r in 0..inter {
                    let mut g = 0f32;
                    let mut u = 0f32;
                    for c in 0..d {
                        g += wg[r * d + c] * sg[r * (d / 128) + c / 128] * xrow[c];
                        u += wu[r * d + c] * su[r * (d / 128) + c / 128] * xrow[c];
                    }
                    h[r] = silu(g) * u;
                }
                for r2 in 0..d {
                    let mut acc = 0f32;
                    for c in 0..inter {
                        acc += wd[r2 * inter + c] * sd[r2 * (inter / 128) + c / 128] * h[c];
                    }
                    y_ref[r2] += wt * acc;
                }
            }
            for r2 in 0..d {
                max_diff = max_diff.max((gpu[tok * d + r2] - y_ref[r2]).abs());
            }
        }
        println!("qwen4 MoE parity S={s}: max_abs_diff={max_diff:.3e}");
        assert!(max_diff <= 2e-2, "qwen4 MoE Marlin parity FAILED at S={s}: max_abs_diff={max_diff}");
    }
}

// ---- S-invariance microtest (decisive bisect experiment) ----
// The SAME token row (identical x, topk_idx, topk_w) through
// breadgin_moe_w4a16_marlin_gpu_deterministic at S in {1,2,4,8}; all rows are
// duplicates of row 0 to maximize dedup-tile collisions. Row 0's f32 output
// must be BITWISE identical across batch sizes.
#[test]
fn qwen4_moe_s_invariance() {
    let model_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../synth-qwen4").canonicalize().unwrap();
    let dev = 0;
    set_device(dev).unwrap();
    let (mut cfg, family) = load_family_config(&model_dir).unwrap();
    cfg.text_config = family.engine_text_config(&cfg).unwrap();
    let tc = &cfg.text_config;
    let plan = family.layer_plan(&cfg).unwrap();
    let shards = breadgin_engine::safetensors::ModelShards::open_for_layers(&model_dir, &[3], false, false).unwrap();
    let lw = family.load_layer_weights(&shards, dev, &cfg, tc, plan[3], 3).unwrap();
    let moe = match &lw.mlp {
        breadgin_engine::model::MlpWeights::Moe(m) => m,
        _ => panic!("expected MoE"),
    };
    let d = tc.hidden_size;
    let e = tc.n_routed_experts;
    let k = tc.num_experts_per_tok;
    let inter = tc.moe_intermediate_size;
    println!("dims: d={} e={} k={} moe_inter={}", d, e, k, inter);

    // Scratch identical in shape to DeviceScratch for t=2048.
    let t = 2048usize;
    let moe_x_f16 = DeviceBuf::alloc(dev, t.max(64) * d * 2).unwrap();
    let max_tiles16 = (t.min(64) * k) / 16 + 288;
    let max_tiles32 = (t * k) / 32 + 288;
    let max_tiles64 = (t * k) / 64 + 288;
    let dedup_i32_len = (1 + 34 * max_tiles16).max(1 + 66 * max_tiles32).max(1 + 130 * max_tiles64).max(1153);
    let dedup_w_len = (16 * max_tiles16).max(32 * max_tiles32).max(64 * max_tiles64).max(512);
    let moe_inter_rows = (16 * max_tiles16).max(32 * max_tiles32).max(64 * max_tiles64).max(64 * 8);
    let moe_dedup_i32 = DeviceBuf::alloc(dev, dedup_i32_len * 4).unwrap();
    let moe_dedup_w = DeviceBuf::alloc(dev, dedup_w_len * 4).unwrap();
    let moe_inter_f16 = DeviceBuf::alloc(dev, moe_inter_rows * inter * 2).unwrap();
    let moe_partials_f32 = DeviceBuf::alloc(dev, t.max(64) * k * d * 4).unwrap();
    let y_f32 = DeviceBuf::alloc(dev, t * d * 4).unwrap();

    // Fixed row-0 input + routing (identical across all S).
    let x_row = bf16_vec(d, 42);
    let idx_row: Vec<i32> = (0..k).map(|j| (j * 7 % e) as i32).collect();
    let w_row: Vec<f32> = (0..k).map(|j| 0.1f32 + j as f32 * 0.01).collect();

    let mut baseline: Option<Vec<u8>> = None;
    for &s in &[1usize, 2, 4, 8] {
        // ALL rows are exact duplicates of row 0 (harshest dedup/reduce case).
        let mut x_host = Vec::with_capacity(s * d * 2);
        for _ in 0..s { x_host.extend_from_slice(&x_row); }
        let x = DeviceBuf::from_bytes(dev, &x_host).unwrap();
        let mut idx_host = Vec::with_capacity(s * k);
        let mut w_host = Vec::with_capacity(s * k);
        for _ in 0..s { idx_host.extend_from_slice(&idx_row); }
        for _ in 0..s { w_host.extend_from_slice(&w_row); }
        let topk_idx = DeviceBuf::from_bytes(dev, unsafe {
            std::slice::from_raw_parts(idx_host.as_ptr() as *const u8, idx_host.len() * 4)
        }).unwrap();
        let topk_w = DeviceBuf::from_bytes(dev, unsafe {
            std::slice::from_raw_parts(w_host.as_ptr() as *const u8, w_host.len() * 4)
        }).unwrap();

        check(unsafe {
            breadgin_kernels::breadgin_moe_w4a16_marlin_gpu_deterministic(
                x.as_ptr(),
                topk_idx.as_i32_ptr(),
                topk_w.as_f32_ptr(),
                moe.d_gate_p_ptrs.as_ptr_array(),
                moe.d_gate_s_ptrs.as_ptr_array(),
                moe.d_up_p_ptrs.as_ptr_array(),
                moe.d_up_s_ptrs.as_ptr_array(),
                moe.d_down_p_ptrs.as_ptr_array(),
                moe.d_down_s_ptrs.as_ptr_array(),
                moe_x_f16.as_mut_ptr(),
                moe_dedup_i32.as_i32_mut_ptr(),
                moe_dedup_w.as_f32_mut_ptr(),
                moe_inter_f16.as_mut_ptr(),
                moe_partials_f32.as_f32_mut_ptr(),
                y_f32.as_f32_mut_ptr(),
                s as i32, k as i32, d as i32, inter as i32,
                tc.swiglu_limit,
            )
        }, "moe_s_inv").unwrap();
        breadgin_kernels::sync_device().unwrap();

        let mut row = vec![0u8; d * 4];
        y_f32.copy_to_host(&mut row).unwrap(); // row 0 = first d f32
        // Also verify all rows within one run are identical to row 0.
        let mut full = vec![0u8; s * d * 4];
        y_f32.copy_to_host(&mut full).unwrap();
        for r in 1..s {
            if full[r * d * 4..(r + 1) * d * 4] != row[..] {
                panic!("S={s}: row {} differs from row 0 WITHIN the same run (intra-batch jitter)", r);
            }
        }
        let hash: u64 = row.chunks_exact(8)
            .map(|c| u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
            .fold(0xcbf29ce484222325, |h, v| (h ^ v).wrapping_mul(0x100000001b3));
        println!("S={} row0_hash={:016x}", s, hash);
        match &baseline {
            None => baseline = Some(row),
            Some(b) => {
                if b[..] != row[..] {
                    let bb: Vec<f32> = b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
                    let rr: Vec<f32> = row.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
                    let ndiff = bb.iter().zip(&rr).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                    let maxd = bb.iter().zip(&rr).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                    panic!("S-INVARIANCE VIOLATED at S={s}: row0 bitwise-diff vs S=1 ({} of {} lanes differ, max_abs={:.3e})", ndiff, d, maxd);
                }
            }
        }
    }
    println!("MOE S-INVARIANCE OK: row0 bitwise-identical for S in {{1,2,4,8}}");
}

// ---- cuBLAS GEMM S-invariance microtest ----
// The HC mix chain (breadgin_linear_bf16) and router/lm_head
// (breadgin_linear_bf16_to_f32) run at M=s. If cuBLAS picks a different kernel
// for M=1 (GEMV) vs M>=2 (GEMM), the SAME row gets a different K-reduction
// order -> bitwise-different output. This is the classic S-dependence.
#[test]
fn qwen4_gemm_s_invariance() {
    let dev = 0;
    set_device(dev).unwrap();
    let cublas = CublasHandle::new(dev).unwrap();

    // Shapes from the real layer chain: (name, n, k, to_f32)
    let shapes = [
        ("hc_down", 256usize, 8192usize, false),   // hc mix_down: [S,256] = [S,8192] x W
        ("hc_up", 8192, 256, false),               // hc mix_up
        ("router_f32", 256, 2048, true),           // router logits (f32 out)
        ("lm_head_f32", 4096, 2048, true),         // lm_head-like (f32 out)
    ];
    for (name, n, k, to_f32) in shapes {
        let x_host = bf16_vec(8 * k, 7);
        let w_host = bf16_vec(n * k, 8);
        let x8 = DeviceBuf::from_bytes(dev, &x_host).unwrap();
        let w = DeviceBuf::from_bytes(dev, &w_host).unwrap();
        let out_bytes = 8 * n * if to_f32 { 4 } else { 2 };
        let out = DeviceBuf::alloc(dev, out_bytes).unwrap();
        let mut baseline: Option<Vec<u8>> = None;
        for &m in &[1usize, 2, 4, 8] {
            if to_f32 {
                // sinv variant: the qwen4 router/lm_head path (M==1 takes the
                // same splitk kernel as M>=2).
                check(unsafe {
                    breadgin_kernels::breadgin_linear_bf16_to_f32_sinv(
                        cublas.raw, x8.as_ptr(), w.as_ptr(), out.as_f32_mut_ptr(),
                        m as i32, n as i32, k as i32,
                    )
                }, "gemm_f32").unwrap();
            } else {
                check(unsafe {
                    breadgin_kernels::breadgin_linear_bf16(
                        cublas.raw, x8.as_ptr(), w.as_ptr(), out.as_mut_ptr(),
                        m as i32, n as i32, k as i32,
                    )
                }, "gemm_bf16").unwrap();
            }
            breadgin_kernels::sync_device().unwrap();
            let row_bytes = n * if to_f32 { 4 } else { 2 };
            let mut row = vec![0u8; row_bytes];
            out.copy_to_host(&mut row).unwrap();
            let hash: u64 = row.chunks_exact(8)
                .map(|c| u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
                .fold(0xcbf29ce484222325, |h, v| (h ^ v).wrapping_mul(0x100000001b3));
            println!("{} M={} row0_hash={:016x}", name, m, hash);
            match &baseline {
                None => baseline = Some(row),
                Some(b) => assert!(b[..] == row[..], "{}: GEMM S-INVARIANCE VIOLATED at M={} (row0 bitwise-diff vs M=1)", name, m),
            }
        }
    }
    println!("GEMM S-INVARIANCE OK");
}

// ---- cuBLAS GEMM ROW-EXACTNESS microtest ----
// Row 0 invariance is not enough: the block pass needs row m (m>0) of an
// M=S GEMM to bitwise-match the SAME x row processed at M=1 (chain decode).
#[test]
fn qwen4_gemm_row_exactness() {
    let dev = 0;
    set_device(dev).unwrap();
    let cublas = CublasHandle::new(dev).unwrap();
    let shapes = [
        ("hc_down", 256usize, 8192usize, false),
        ("hc_up", 8192, 256, false),
        ("hc_inj", 16, 8192, false),
        ("shared_gate", 1, 2048, false),
        ("router_sinv_f32", 256, 2048, true),
        ("qproj", 8192, 2048, false),
        ("kproj", 1024, 2048, false),
        ("moe_shared_gu", 1024, 2048, false),
    ];
    for (name, n, k, to_f32) in shapes {
        let x_host = bf16_vec(8 * k, 7);
        let w_host = bf16_vec(n * k, 8);
        let x8 = DeviceBuf::from_bytes(dev, &x_host).unwrap();
        let w = DeviceBuf::from_bytes(dev, &w_host).unwrap();
        let out = DeviceBuf::alloc(dev, 8 * n * if to_f32 { 4 } else { 2 }).unwrap();
        let row_bytes = n * if to_f32 { 4 } else { 2 };
        let mut baseline: Vec<Vec<u8>> = Vec::new();
        for &m in &[1usize, 2, 4, 8] {
            if to_f32 {
                check(unsafe {
                    breadgin_kernels::breadgin_linear_bf16_to_f32_sinv(
                        cublas.raw, x8.as_ptr(), w.as_ptr(), out.as_f32_mut_ptr(),
                        m as i32, n as i32, k as i32,
                    )
                }, "gemm_f32").unwrap();
            } else {
                check(unsafe {
                    breadgin_kernels::breadgin_linear_bf16(
                        cublas.raw, x8.as_ptr(), w.as_ptr(), out.as_mut_ptr(),
                        m as i32, n as i32, k as i32,
                    )
                }, "gemm_bf16").unwrap();
            }
            breadgin_kernels::sync_device().unwrap();
            let mut full = vec![0u8; m * row_bytes];
            out.copy_to_host(&mut full).unwrap();
            for row in 0..m {
                let r = full[row * row_bytes..(row + 1) * row_bytes].to_vec();
                match baseline.get(row) {
                    None => baseline.push(r),
                    Some(b) => assert!(
                        b[..] == r[..],
                        "{}: GEMM ROW-EXACTNESS VIOLATED: row {} at M={} differs from M=1",
                        name, row, m
                    ),
                }
            }
        }
        println!("{} row-exact for M in {{1,2,4,8}}", name);
    }
    println!("GEMM ROW-EXACTNESS OK");
}

// ==== REAL-CHECKPOINT DIMS (decisive bisect experiment) ====
// Real checkpoint: d=2048, 256 experts, topk=8, moe_inter=512.
// K=512 -> k_groups=4 (vs K=128 -> 1 at synth dims), which changes Marlin
// tiling and the dedup/partial-reduce paths.

const REAL_MODEL: &str = "models/Qwen4-35B-A3B-GPTQ-Int4";

fn load_real_layer3() -> (
    breadgin_engine::config::RootConfig,
    breadgin_engine::model::LayerWeights,
    breadgin_engine::safetensors::ModelShards,
) {
    let model_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../").join(REAL_MODEL).canonicalize().unwrap();
    let dev = 0;
    set_device(dev).unwrap();
    let (mut cfg, family) = load_family_config(&model_dir).unwrap();
    cfg.text_config = family.engine_text_config(&cfg).unwrap();
    let tc = cfg.text_config.clone();
    let plan = family.layer_plan(&cfg).unwrap();
    let shards = breadgin_engine::safetensors::ModelShards::open_for_layers(&model_dir, &[3], false, false).unwrap();
    let lw = family.load_layer_weights(&shards, dev, &cfg, &tc, plan[3], 3).unwrap();
    (cfg, lw, shards)
}

#[test]
fn qwen4_moe_s_invariance_real() {
    let (cfg, lw, _shards) = load_real_layer3();
    let moe = match &lw.mlp {
        breadgin_engine::model::MlpWeights::Moe(m) => m,
        _ => panic!("expected MoE"),
    };
    let dev = 0;
    let tc = &cfg.text_config;
    let d = tc.hidden_size;
    let e = tc.n_routed_experts;
    let k = tc.num_experts_per_tok;
    let inter = tc.moe_intermediate_size;
    println!("REAL dims: d={} e={} k={} moe_inter={}", d, e, k, inter);
    assert_eq!((d, e, k, inter), (2048, 256, 8, 512), "unexpected real dims");

    // Scratch identical in shape to DeviceScratch for t=2048.
    let t = 2048usize;
    let moe_x_f16 = DeviceBuf::alloc(dev, t.max(64) * d * 2).unwrap();
    let max_tiles16 = (t.min(64) * k) / 16 + 288;
    let max_tiles32 = (t * k) / 32 + 288;
    let max_tiles64 = (t * k) / 64 + 288;
    let dedup_i32_len = (1 + 34 * max_tiles16).max(1 + 66 * max_tiles32).max(1 + 130 * max_tiles64).max(1153);
    let dedup_w_len = (16 * max_tiles16).max(32 * max_tiles32).max(64 * max_tiles64).max(512);
    let moe_inter_rows = (16 * max_tiles16).max(32 * max_tiles32).max(64 * max_tiles64).max(64 * 8);
    let moe_dedup_i32 = DeviceBuf::alloc(dev, dedup_i32_len * 4).unwrap();
    let moe_dedup_w = DeviceBuf::alloc(dev, dedup_w_len * 4).unwrap();
    let moe_inter_f16 = DeviceBuf::alloc(dev, moe_inter_rows * inter * 2).unwrap();
    let moe_partials_f32 = DeviceBuf::alloc(dev, t.max(64) * k * d * 4).unwrap();
    let y_f32 = DeviceBuf::alloc(dev, t * d * 4).unwrap();

    // Fixed row-0 input + routing (identical across all S).
    let x_row = bf16_vec(d, 42);
    let idx_row: Vec<i32> = (0..k).map(|j| (j * 7 % e) as i32).collect();
    let w_row: Vec<f32> = (0..k).map(|j| 0.1f32 + j as f32 * 0.01).collect();

    let mut baseline: Option<Vec<u8>> = None;
    for &s in &[1usize, 2, 4, 8] {
        // ALL rows are exact duplicates of row 0 (harshest dedup/reduce case).
        let mut x_host = Vec::with_capacity(s * d * 2);
        for _ in 0..s { x_host.extend_from_slice(&x_row); }
        let x = DeviceBuf::from_bytes(dev, &x_host).unwrap();
        let mut idx_host = Vec::with_capacity(s * k);
        let mut w_host = Vec::with_capacity(s * k);
        for _ in 0..s { idx_host.extend_from_slice(&idx_row); }
        for _ in 0..s { w_host.extend_from_slice(&w_row); }
        let topk_idx = DeviceBuf::from_bytes(dev, unsafe {
            std::slice::from_raw_parts(idx_host.as_ptr() as *const u8, idx_host.len() * 4)
        }).unwrap();
        let topk_w = DeviceBuf::from_bytes(dev, unsafe {
            std::slice::from_raw_parts(w_host.as_ptr() as *const u8, w_host.len() * 4)
        }).unwrap();

        check(unsafe {
            breadgin_kernels::breadgin_moe_w4a16_marlin_gpu_deterministic(
                x.as_ptr(),
                topk_idx.as_i32_ptr(),
                topk_w.as_f32_ptr(),
                moe.d_gate_p_ptrs.as_ptr_array(),
                moe.d_gate_s_ptrs.as_ptr_array(),
                moe.d_up_p_ptrs.as_ptr_array(),
                moe.d_up_s_ptrs.as_ptr_array(),
                moe.d_down_p_ptrs.as_ptr_array(),
                moe.d_down_s_ptrs.as_ptr_array(),
                moe_x_f16.as_mut_ptr(),
                moe_dedup_i32.as_i32_mut_ptr(),
                moe_dedup_w.as_f32_mut_ptr(),
                moe_inter_f16.as_mut_ptr(),
                moe_partials_f32.as_f32_mut_ptr(),
                y_f32.as_f32_mut_ptr(),
                s as i32, k as i32, d as i32, inter as i32,
                tc.swiglu_limit,
            )
        }, "moe_s_inv_real").unwrap();
        breadgin_kernels::sync_device().unwrap();

        let mut row = vec![0u8; d * 4];
        y_f32.copy_to_host(&mut row).unwrap();
        // Also verify all rows within one run are identical to row 0.
        let mut full = vec![0u8; s * d * 4];
        y_f32.copy_to_host(&mut full).unwrap();
        for r in 1..s {
            if full[r * d * 4..(r + 1) * d * 4] != row[..] {
                panic!("S={s}: row {} differs from row 0 WITHIN the same run (intra-batch jitter)", r);
            }
        }
        let hash: u64 = row.chunks_exact(8)
            .map(|c| u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
            .fold(0xcbf29ce484222325, |h, v| (h ^ v).wrapping_mul(0x100000001b3));
        println!("REAL S={} row0_hash={:016x}", s, hash);
        match &baseline {
            None => baseline = Some(row),
            Some(b) => {
                if b[..] != row[..] {
                    let bb: Vec<f32> = b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
                    let rr: Vec<f32> = row.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
                    let ndiff = bb.iter().zip(&rr).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                    let maxd = bb.iter().zip(&rr).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                    panic!("REAL-DIMS S-INVARIANCE VIOLATED at S={s}: row0 bitwise-diff vs S=1 ({} of {} lanes differ, max_abs={:.3e})", ndiff, d, maxd);
                }
            }
        }
    }
    println!("REAL-DIMS MOE S-INVARIANCE OK: row0 bitwise-identical for S in {{1,2,4,8}}");
}

#[test]
fn qwen4_moe_parity_real() {
    let (cfg, lw, shards) = load_real_layer3();
    let moe = match &lw.mlp {
        breadgin_engine::model::MlpWeights::Moe(m) => m,
        _ => panic!("expected MoE"),
    };
    let dev = 0;
    let tc = &cfg.text_config;
    let d = tc.hidden_size;
    let e = tc.n_routed_experts;
    let k = tc.num_experts_per_tok;
    let inter = tc.moe_intermediate_size;
    assert_eq!(tc.swiglu_limit, 0.0, "qwen4 has no swiglu clamp");

    for &s in &[5usize, 1] {
        let mut seed = 42u64;
        let mut x_f32 = vec![0f32; s * d];
        let mut x_bytes = Vec::with_capacity(s * d * 2);
        for v in x_f32.iter_mut() {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let f = ((seed >> 33) as f32 / (u32::MAX as f32) - 0.5);
            *v = bf16_to_f32(bf16_bits_from_f32(f));
        }
        for v in &x_f32 {
            x_bytes.extend_from_slice(&bf16_bits_from_f32(*v).to_le_bytes());
        }
        let x = DeviceBuf::from_bytes(dev, &x_bytes).unwrap();

        let idx_host: Vec<i32> = (0..s * k).map(|i| (i * 7 % e) as i32).collect();
        let w_host: Vec<f32> = vec![0.1f32; s * k];
        let topk_idx = DeviceBuf::from_bytes(dev, unsafe {
            std::slice::from_raw_parts(idx_host.as_ptr() as *const u8, idx_host.len() * 4)
        }).unwrap();
        let topk_w = DeviceBuf::from_bytes(dev, unsafe {
            std::slice::from_raw_parts(w_host.as_ptr() as *const u8, w_host.len() * 4)
        }).unwrap();

        let t = 2048usize;
        let moe_x_f16 = DeviceBuf::alloc(dev, t.max(64) * d * 2).unwrap();
        let max_tiles16 = (t.min(64) * k) / 16 + 288;
        let max_tiles32 = (t * k) / 32 + 288;
        let max_tiles64 = (t * k) / 64 + 288;
        let dedup_i32_len = (1 + 34 * max_tiles16).max(1 + 66 * max_tiles32).max(1 + 130 * max_tiles64).max(1153);
        let dedup_w_len = (16 * max_tiles16).max(32 * max_tiles32).max(64 * max_tiles64).max(512);
        let moe_inter_rows = (16 * max_tiles16).max(32 * max_tiles32).max(64 * max_tiles64).max(64 * 8);
        let moe_dedup_i32 = DeviceBuf::alloc(dev, dedup_i32_len * 4).unwrap();
        let moe_dedup_w = DeviceBuf::alloc(dev, dedup_w_len * 4).unwrap();
        let moe_inter_f16 = DeviceBuf::alloc(dev, moe_inter_rows * inter * 2).unwrap();
        let moe_partials_f32 = DeviceBuf::alloc(dev, t.max(64) * k * d * 4).unwrap();
        let y_f32 = DeviceBuf::alloc(dev, t * d * 4).unwrap();

        check(unsafe {
            breadgin_kernels::breadgin_moe_w4a16_marlin_gpu_deterministic(
                x.as_ptr(),
                topk_idx.as_i32_ptr(),
                topk_w.as_f32_ptr(),
                moe.d_gate_p_ptrs.as_ptr_array(),
                moe.d_gate_s_ptrs.as_ptr_array(),
                moe.d_up_p_ptrs.as_ptr_array(),
                moe.d_up_s_ptrs.as_ptr_array(),
                moe.d_down_p_ptrs.as_ptr_array(),
                moe.d_down_s_ptrs.as_ptr_array(),
                moe_x_f16.as_mut_ptr(),
                moe_dedup_i32.as_i32_mut_ptr(),
                moe_dedup_w.as_f32_mut_ptr(),
                moe_inter_f16.as_mut_ptr(),
                moe_partials_f32.as_f32_mut_ptr(),
                y_f32.as_f32_mut_ptr(),
                s as i32, k as i32, d as i32, inter as i32,
                tc.swiglu_limit,
            )
        }, "marlin_parity_real").unwrap();
        breadgin_kernels::sync_device().unwrap();

        let mut gpu_raw = vec![0u8; s * d * 4];
        y_f32.copy_to_host(&mut gpu_raw).unwrap();
        let gpu: Vec<f32> = gpu_raw.chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();

        let mp = "model.language_model.layers.3.mlp";
        let mut max_diff = 0f32;
        for tok in 0..s {
            let mut y_ref = vec![0f32; d];
            for j in 0..k {
                let eid = idx_host[tok * k + j] as usize;
                let wt = w_host[tok * k + j];
                let (gp, _) = shards.get_bytes(&format!("{mp}.experts.{eid}.gate_proj.weight_packed")).unwrap();
                let (gw, _) = shards.load_as_bf16_bytes(&format!("{mp}.experts.{eid}.gate_proj.weight_scale")).unwrap();
                let (up, _) = shards.get_bytes(&format!("{mp}.experts.{eid}.up_proj.weight_packed")).unwrap();
                let (uw, _) = shards.load_as_bf16_bytes(&format!("{mp}.experts.{eid}.up_proj.weight_scale")).unwrap();
                let (dnp, _) = shards.get_bytes(&format!("{mp}.experts.{eid}.down_proj.weight_packed")).unwrap();
                let (dw, _) = shards.load_as_bf16_bytes(&format!("{mp}.experts.{eid}.down_proj.weight_scale")).unwrap();
                let wg = unpack_w4_rows(gp, inter, d);
                let wu = unpack_w4_rows(up, inter, d);
                let wd = unpack_w4_rows(dnp, d, inter);
                let sg: Vec<f32> = gw.chunks_exact(2).map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect();
                let su: Vec<f32> = uw.chunks_exact(2).map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect();
                let sd: Vec<f32> = dw.chunks_exact(2).map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect();
                let xrow = &x_f32[tok * d..(tok + 1) * d];
                let mut h = vec![0f32; inter];
                for r in 0..inter {
                    let mut g = 0f32;
                    let mut u = 0f32;
                    for c in 0..d {
                        g += wg[r * d + c] * sg[r * (d / 128) + c / 128] * xrow[c];
                        u += wu[r * d + c] * su[r * (d / 128) + c / 128] * xrow[c];
                    }
                    h[r] = silu(g) * u;
                }
                for r2 in 0..d {
                    let mut acc = 0f32;
                    for c in 0..inter {
                        acc += wd[r2 * inter + c] * sd[r2 * (inter / 128) + c / 128] * h[c];
                    }
                    y_ref[r2] += wt * acc;
                }
            }
            for r2 in 0..d {
                max_diff = max_diff.max((gpu[tok * d + r2] - y_ref[r2]).abs());
            }
        }
        println!("qwen4 REAL MoE parity S={s}: max_abs_diff={max_diff:.3e}");
        assert!(max_diff <= 2e-2, "qwen4 REAL MoE Marlin parity FAILED at S={s}: max_abs_diff={max_diff}");
    }
}

// ---- MoE DISTINCT-ROWS S-invariance (cross-row dedup check) ----
// Row 0 is FIXED (same x, experts, weights); rows 1..s-1 use DIFFERENT
// tokens/experts. If the dedup tile layout or partial-reduce order depends
// on OTHER rows' expert assignments, row 0's output changes with S.
#[test]
fn qwen4_moe_distinct_rows_s_invariance() {
    let (cfg, lw, _shards) = load_real_layer3();
    let moe = match &lw.mlp {
        breadgin_engine::model::MlpWeights::Moe(m) => m,
        _ => panic!("expected MoE"),
    };
    let dev = 0;
    let tc = &cfg.text_config;
    let d = tc.hidden_size;
    let e = tc.n_routed_experts;
    let k = tc.num_experts_per_tok;
    let inter = tc.moe_intermediate_size;

    let t = 2048usize;
    let moe_x_f16 = DeviceBuf::alloc(dev, t.max(64) * d * 2).unwrap();
    let max_tiles16 = (t.min(64) * k) / 16 + 288;
    let max_tiles32 = (t * k) / 32 + 288;
    let max_tiles64 = (t * k) / 64 + 288;
    let dedup_i32_len = (1 + 34 * max_tiles16).max(1 + 66 * max_tiles32).max(1 + 130 * max_tiles64).max(1153);
    let dedup_w_len = (16 * max_tiles16).max(32 * max_tiles32).max(64 * max_tiles64).max(512);
    let moe_inter_rows = (16 * max_tiles16).max(32 * max_tiles32).max(64 * max_tiles64).max(64 * 8);
    let moe_dedup_i32 = DeviceBuf::alloc(dev, dedup_i32_len * 4).unwrap();
    let moe_dedup_w = DeviceBuf::alloc(dev, dedup_w_len * 4).unwrap();
    let moe_inter_f16 = DeviceBuf::alloc(dev, moe_inter_rows * inter * 2).unwrap();
    let moe_partials_f32 = DeviceBuf::alloc(dev, t.max(64) * k * d * 4).unwrap();
    let y_f32 = DeviceBuf::alloc(dev, t * d * 4).unwrap();

    // Row 0 fixed; other rows get different data + expert sets.
    let x_row = bf16_vec(d, 42);
    let idx_row: Vec<i32> = (0..k).map(|j| (j * 7 % e) as i32).collect();
    let w_row: Vec<f32> = (0..k).map(|j| 0.1f32 + j as f32 * 0.01).collect();

    let mut baseline: Option<Vec<u8>> = None;
    for &s in &[1usize, 2, 4, 8] {
        let mut x_host = Vec::with_capacity(s * d * 2);
        let mut idx_host = Vec::with_capacity(s * k);
        let mut w_host = Vec::with_capacity(s * k);
        x_host.extend_from_slice(&x_row);
        idx_host.extend_from_slice(&idx_row);
        w_host.extend_from_slice(&w_row);
        for r in 1..s {
            // Distinct row data: different seed -> different x; experts offset by r*13.
            x_host.extend_from_slice(&bf16_vec(d, 100 + r as u64));
            for j in 0..k {
                idx_host.push(((j * 7 + r * 13) % e) as i32);
                w_host.push(0.1f32 + j as f32 * 0.01);
            }
        }
        let x = DeviceBuf::from_bytes(dev, &x_host).unwrap();
        let topk_idx = DeviceBuf::from_bytes(dev, unsafe {
            std::slice::from_raw_parts(idx_host.as_ptr() as *const u8, idx_host.len() * 4)
        }).unwrap();
        let topk_w = DeviceBuf::from_bytes(dev, unsafe {
            std::slice::from_raw_parts(w_host.as_ptr() as *const u8, w_host.len() * 4)
        }).unwrap();

        check(unsafe {
            breadgin_kernels::breadgin_moe_w4a16_marlin_gpu_deterministic(
                x.as_ptr(),
                topk_idx.as_i32_ptr(),
                topk_w.as_f32_ptr(),
                moe.d_gate_p_ptrs.as_ptr_array(),
                moe.d_gate_s_ptrs.as_ptr_array(),
                moe.d_up_p_ptrs.as_ptr_array(),
                moe.d_up_s_ptrs.as_ptr_array(),
                moe.d_down_p_ptrs.as_ptr_array(),
                moe.d_down_s_ptrs.as_ptr_array(),
                moe_x_f16.as_mut_ptr(),
                moe_dedup_i32.as_i32_mut_ptr(),
                moe_dedup_w.as_f32_mut_ptr(),
                moe_inter_f16.as_mut_ptr(),
                moe_partials_f32.as_f32_mut_ptr(),
                y_f32.as_f32_mut_ptr(),
                s as i32, k as i32, d as i32, inter as i32,
                tc.swiglu_limit,
            )
        }, "moe_distinct_s_inv").unwrap();
        breadgin_kernels::sync_device().unwrap();

        let mut row = vec![0u8; d * 4];
        y_f32.copy_to_host(&mut row).unwrap();
        let hash: u64 = row.chunks_exact(8)
            .map(|c| u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
            .fold(0xcbf29ce484222325, |h, v| (h ^ v).wrapping_mul(0x100000001b3));
        println!("DISTINCT-ROWS S={} row0_hash={:016x}", s, hash);
        match &baseline {
            None => baseline = Some(row),
            Some(b) => assert!(b[..] == row[..], "MoE DISTINCT-ROWS: row0 bitwise-diff at S={s} — dedup/reduce is NOT row-independent"),
        }
    }
    println!("MOE DISTINCT-ROWS S-INVARIANCE OK");
}
