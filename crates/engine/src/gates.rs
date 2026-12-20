//! Stage 2 CPU Reference Oracle vs Stage 3 Native SM80 CUDA Kernel Gates on real GLM-5.3-Flash weights.

use crate::cpu_oracle::{
    cpu_dense_mlp, cpu_dsa_attention, cpu_linear_attention, cpu_mhc_combine, cpu_mhc_pre, cpu_moe_block,
    CpuDsaState, CpuKdaState,
};
use crate::model::{
    run_dense_mlp_forward, run_dsa_forward, run_kda_forward, run_moe_forward, AttnWeights, DeviceScratch,
    DsaLayerState, KdaLayerState, MlpWeights,
};
use crate::safetensors::{bf16_bytes_to_f32_vec, f32_slice_to_bf16_bytes, round_bf16, ModelShards};
use breadgin_kernels::{check, set_device, sync_device, CublasHandle, DeviceBuf};
use breadgin_profiler::{run_synthetic_fixture_gate, Phase};
use serde::Serialize;
use std::path::Path;

#[derive(Debug, Clone, Serialize)]
pub struct GateResult {
    pub gate: String,
    pub layer: usize,
    pub status: String,
    pub max_abs_err: f64,
    pub tol_max_abs: f64,
    pub cosine_sim: f64,
    pub tol_cosine_min: f64,
    pub detail: String,
}

fn compare_vecs(cpu: &[f32], gpu: &[f32]) -> (f64, f64) {
    assert_eq!(cpu.len(), gpu.len());
    let mut max_err = 0.0f64;
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&a, &b) in cpu.iter().zip(gpu.iter()) {
        let a64 = a as f64;
        let b64 = b as f64;
        let e = (a64 - b64).abs();
        if e > max_err {
            max_err = e;
        }
        dot += a64 * b64;
        na += a64 * a64;
        nb += b64 * b64;
    }
    let cos = if na > 0.0 && nb > 0.0 {
        dot / (na.sqrt() * nb.sqrt())
    } else {
        1.0
    };
    (max_err, cos)
}

fn make_deterministic_bf16_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut state = seed;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = ((state >> 33) as f32) / (u32::MAX as f32 / 2.0) - 1.0;
        out.push(round_bf16(u * scale));
    }
    out
}

fn download_bf16_as_f32(buf: &DeviceBuf, n_elems: usize) -> Result<Vec<f32>, String> {
    let mut raw = vec![0u8; n_elems * 2];
    buf.copy_to_host(&mut raw)?;
    Ok(bf16_bytes_to_f32_vec(&raw))
}

pub fn run_all_kernel_gates(model_dir: &Path, dev: i32) -> Result<serde_json::Value, String> {
    set_device(dev)?;
    let (cfg, family) = crate::models::load_family_config(model_dir)?;
    let tc = &cfg.text_config;

    // Stage 5 synthetic profiler fixture gate first
    let synth_res = run_synthetic_fixture_gate()?;

    // Open only shards needed for layers 0 (KDA + dense MLP + mHC) and 3 (DSA + W4A16 MoE + mHC)
    eprintln!("[gates] Opening safetensors for layers 0 and 3...");
    let shards = ModelShards::open_for_layers(model_dir, &[0, 3], false, false)?;

    let cublas = CublasHandle::new(dev)?;
    let sc = DeviceScratch::new(dev, 16, tc, family.expert_headroom(&cfg), 0, None)?; // no DFlash2 aux taps in kernel gates

    let l0 = family.load_layer_weights(&shards, dev, &cfg, tc, family.layer_plan(&cfg)?[0], 0)?;
    eprintln!("[gates] Loading Layer 0 (KDA + Dense MLP + mHC) onto GPU {}...", dev);
    eprintln!("[gates] Loading Layer 3 (DSA + W4A16 MoE + mHC) onto GPU {}...", dev);
    let l3 = family.load_layer_weights(&shards, dev, &cfg, tc, family.layer_plan(&cfg)?[3], 3)?;

    let mut results: Vec<GateResult> = Vec::new();
    let d = tc.hidden_size;
    let h = tc.hc_mult;

    // ------------------------------------------------------------------------
    // Gate 1: mHC block (layer 0 attn_hc: pre + Sinkhorn 20 + collapse + combine)
    // ------------------------------------------------------------------------
    {
        let s = 3usize;
        let streams = make_deterministic_bf16_vec(s * h * d, 101, 0.25);
        let sublayer = make_deterministic_bf16_vec(s * d, 202, 0.25);
        let (fn_w, _) = shards.load_as_f32("model.language_model.layers.0.hc_attn_fn")?;
        let (base, _) = shards.load_as_f32("model.language_model.layers.0.hc_attn_base")?;
        let (scale, _) = shards.load_as_f32("model.language_model.layers.0.hc_attn_scale")?;

        let (c_post, c_comb, c_coll) =
            cpu_mhc_pre(&streams, &fn_w, &base, &scale, s, h, d, tc.rms_norm_eps, tc.hc_eps, tc.hc_sinkhorn_iters);
        let c_out = cpu_mhc_combine(&streams, &sublayer, &c_post, &c_comb, s, h, d);

        let d_streams = DeviceBuf::from_bytes(dev, &f32_slice_to_bf16_bytes(&streams))?;
        let d_sub = DeviceBuf::from_bytes(dev, &f32_slice_to_bf16_bytes(&sublayer))?;
        let d_out = DeviceBuf::alloc(dev, s * h * d * 2)?;

        check(
            unsafe {
                breadgin_kernels::breadgin_mhc_pre(
                    d_streams.as_ptr(),
                    l0.attn_hc.as_ref().unwrap().fn_w.as_ptr(),
                    l0.attn_hc.as_ref().unwrap().base.as_f32_ptr(),
                    l0.attn_hc.as_ref().unwrap().scale.as_f32_ptr(),
                    sc.mhc_flat_f32.as_f32_mut_ptr(),
                    sc.mhc_mix_f32.as_f32_mut_ptr(),
                    sc.mhc_post_f32.as_f32_mut_ptr(),
                    sc.mhc_comb_f32.as_f32_mut_ptr(),
                    sc.collapsed.as_mut_ptr(),
                    s as i32,
                    h as i32,
                    d as i32,
                    tc.rms_norm_eps,
                    tc.hc_eps,
                    tc.hc_sinkhorn_iters as i32,
                )
            },
            "gate_mhc_pre",
        )?;
        check(
            unsafe {
                breadgin_kernels::breadgin_mhc_combine(
                    d_streams.as_ptr(),
                    d_sub.as_ptr(),
                    sc.mhc_post_f32.as_f32_ptr(),
                    sc.mhc_comb_f32.as_f32_ptr(),
                    d_out.as_mut_ptr(),
                    s as i32,
                    h as i32,
                    d as i32,
                )
            },
            "gate_mhc_combine",
        )?;
        sync_device()?;

        let g_coll = download_bf16_as_f32(&sc.collapsed, s * d)?;
        let g_out = download_bf16_as_f32(&d_out, s * h * d)?;
        let (e_c, cos_c) = compare_vecs(&c_coll, &g_coll);
        let (e_o, cos_o) = compare_vecs(&c_out, &g_out);
        let max_e = e_c.max(e_o);
        let min_cos = cos_c.min(cos_o);
        let pass = max_e <= 0.02 && min_cos >= 0.9999;
        results.push(GateResult {
            gate: "mhc_block".to_string(),
            layer: 0,
            status: if pass { "PASS" } else { "FAIL" }.to_string(),
            max_abs_err: max_e,
            tol_max_abs: 0.02,
            cosine_sim: min_cos,
            tol_cosine_min: 0.9999,
            detail: format!("S=3 collapse_err={:.3e} combine_err={:.3e}", e_c, e_o),
        });
    }

    // ------------------------------------------------------------------------
    // Gate 2: Dense MLP block (layer 0, clamped SwiGLU limit=10.0)
    // ------------------------------------------------------------------------
    {
        let s = 2usize;
        let x = make_deterministic_bf16_vec(s * d, 303, 0.25);
        let cpu_out = cpu_dense_mlp(&shards, 0, &x, s, tc)?;
        let d_x = DeviceBuf::from_bytes(dev, &f32_slice_to_bf16_bytes(&x))?;
        let d_out = DeviceBuf::alloc(dev, s * d * 2)?;
        if let MlpWeights::Dense(ref mlp) = l0.mlp {
            run_dense_mlp_forward(mlp, &cublas, &sc, tc, &d_x, &d_out, s, tc.intermediate_size)?;
        }
        sync_device()?;
        let gpu_out = download_bf16_as_f32(&d_out, s * d)?;
        let (max_e, cos) = compare_vecs(&cpu_out, &gpu_out);
        let pass = max_e <= 0.03 && cos >= 0.9998;
        results.push(GateResult {
            gate: "dense_mlp_block".to_string(),
            layer: 0,
            status: if pass { "PASS" } else { "FAIL" }.to_string(),
            max_abs_err: max_e,
            tol_max_abs: 0.03,
            cosine_sim: cos,
            tol_cosine_min: 0.9998,
            detail: format!("S=2 BF16 clamped-SwiGLU (limit={})", tc.swiglu_limit),
        });
    }

    // ------------------------------------------------------------------------
    // Gate 3: Linear Attention (KDA, layer 0) — Prefill (S=4) + Incremental Decode (S=1)
    // ------------------------------------------------------------------------
    {
        let x_pre = make_deterministic_bf16_vec(4 * d, 404, 0.25);
        let x_dec = make_deterministic_bf16_vec(1 * d, 405, 0.25);
        let mut cpu_st = CpuKdaState::new(tc);
        let cpu_pre = cpu_linear_attention(&shards, 0, &x_pre, 4, tc, &mut cpu_st)?;
        let cpu_dec = cpu_linear_attention(&shards, 0, &x_dec, 1, tc, &mut cpu_st)?;

        let mut gpu_st = KdaLayerState::new(dev, tc)?;
        let d_xpre = DeviceBuf::from_bytes(dev, &f32_slice_to_bf16_bytes(&x_pre))?;
        let d_xdec = DeviceBuf::from_bytes(dev, &f32_slice_to_bf16_bytes(&x_dec))?;
        let d_opre = DeviceBuf::alloc(dev, 4 * d * 2)?;
        let d_odec = DeviceBuf::alloc(dev, 1 * d * 2)?;

        if let AttnWeights::Kda(ref kda) = l0.attn {
            run_kda_forward(kda, &mut gpu_st, &cublas, &sc, tc, &d_xpre, &d_opre, 4)?;
            run_kda_forward(kda, &mut gpu_st, &cublas, &sc, tc, &d_xdec, &d_odec, 1)?;
        }
        sync_device()?;
        let gpu_pre = download_bf16_as_f32(&d_opre, 4 * d)?;
        let gpu_dec = download_bf16_as_f32(&d_odec, 1 * d)?;
        let (ep, cp) = compare_vecs(&cpu_pre, &gpu_pre);
        let (ed, cd) = compare_vecs(&cpu_dec, &gpu_dec);
        let max_e = ep.max(ed);
        let min_cos = cp.min(cd);
        let pass = max_e <= 0.05 && min_cos >= 0.9995;
        results.push(GateResult {
            gate: "linear_attention_kda_prefill_and_decode".to_string(),
            layer: 0,
            status: if pass { "PASS" } else { "FAIL" }.to_string(),
            max_abs_err: max_e,
            tol_max_abs: 0.05,
            cosine_sim: min_cos,
            tol_cosine_min: 0.9995,
            detail: format!("prefill(S=4) err={:.3e} cos={:.6}; decode(S=1) err={:.3e} cos={:.6}", ep, cp, ed, cd),
        });
    }

    // ------------------------------------------------------------------------
    // Gate 4: DeepSeek Sparse Attention (layer 3) — Absorbed MLA + Indexer vs Un-absorbed Eager CPU!
    // Tests prefill (S=6, spans 1 full kpool=4 + 2 tail) + incremental decode (S=1, completes pool #2!)
    // ------------------------------------------------------------------------
    {
        let x_pre = make_deterministic_bf16_vec(6 * d, 505, 0.25);
        let x_dec = make_deterministic_bf16_vec(1 * d, 506, 0.25);
        let mut cpu_st = CpuDsaState::new();
        let cpu_pre = cpu_dsa_attention(&shards, 3, &x_pre, 6, tc, &mut cpu_st)?;
        let cpu_dec = cpu_dsa_attention(&shards, 3, &x_dec, 1, tc, &mut cpu_st)?;

        let mut gpu_st = DsaLayerState::new(dev, 64, tc)?;
        let d_xpre = DeviceBuf::from_bytes(dev, &f32_slice_to_bf16_bytes(&x_pre))?;
        let d_xdec = DeviceBuf::from_bytes(dev, &f32_slice_to_bf16_bytes(&x_dec))?;
        let d_opre = DeviceBuf::alloc(dev, 6 * d * 2)?;
        let d_odec = DeviceBuf::alloc(dev, 1 * d * 2)?;

        if let AttnWeights::Dsa(ref dsa) = l3.attn {
            run_dsa_forward(dsa, &mut gpu_st, &cublas, &sc, tc, &d_xpre, &d_opre, 6, 0)?;
            run_dsa_forward(dsa, &mut gpu_st, &cublas, &sc, tc, &d_xdec, &d_odec, 1, 6)?;
        }
        sync_device()?;
        let gpu_pre = download_bf16_as_f32(&d_opre, 6 * d)?;
        let gpu_dec = download_bf16_as_f32(&d_odec, 1 * d)?;
        let (ep, cp) = compare_vecs(&cpu_pre, &gpu_pre);
        let (ed, cd) = compare_vecs(&cpu_dec, &gpu_dec);
        let max_e = ep.max(ed);
        let min_cos = cp.min(cd);
        let pass = max_e <= 0.05 && min_cos >= 0.9995;
        results.push(GateResult {
            gate: "deepseek_sparse_attention_absorbed_mla_vs_eager".to_string(),
            layer: 3,
            status: if pass { "PASS" } else { "FAIL" }.to_string(),
            max_abs_err: max_e,
            tol_max_abs: 0.05,
            cosine_sim: min_cos,
            tol_cosine_min: 0.9995,
            detail: format!("prefill(S=6) err={:.3e} cos={:.6}; decode(S=1) err={:.3e} cos={:.6}", ep, cp, ed, cd),
        });
    }

    // ------------------------------------------------------------------------
    // Gate 5: MoE Routed Block (layer 3) — FP32 sigmoid noaux_tc router + W4A16 top-8 + shared expert
    // Tests both decode (S=1) and prefill (S=3) paths!
    // ------------------------------------------------------------------------
    {
        let x_dec = make_deterministic_bf16_vec(1 * d, 606, 0.25);
        let x_pre = make_deterministic_bf16_vec(3 * d, 607, 0.25);
        let (cpu_dec, idx_dec, _) = cpu_moe_block(&shards, 3, &x_dec, 1, tc)?;
        let (cpu_pre, _, _) = cpu_moe_block(&shards, 3, &x_pre, 3, tc)?;

        let d_xdec = DeviceBuf::from_bytes(dev, &f32_slice_to_bf16_bytes(&x_dec))?;
        let d_xpre = DeviceBuf::from_bytes(dev, &f32_slice_to_bf16_bytes(&x_pre))?;
        let d_odec = DeviceBuf::alloc(dev, 1 * d * 2)?;
        let d_opre = DeviceBuf::alloc(dev, 3 * d * 2)?;

        if let MlpWeights::Moe(ref moe) = l3.mlp {
            run_moe_forward(moe, &cublas, &sc, tc, &d_xdec, &d_odec, 1, 3, dev as usize, 0, Phase::Decode, None)?;
            run_moe_forward(moe, &cublas, &sc, tc, &d_xpre, &d_opre, 3, 3, dev as usize, 1, Phase::Prefill, None)?;
        }
        sync_device()?;
        let gpu_dec = download_bf16_as_f32(&d_odec, 1 * d)?;
        let gpu_pre = download_bf16_as_f32(&d_opre, 3 * d)?;
        let (ed, cd) = compare_vecs(&cpu_dec, &gpu_dec);
        let (ep, cp) = compare_vecs(&cpu_pre, &gpu_pre);
        let max_e = ed.max(ep);
        let min_cos = cd.min(cp);
        let pass = max_e <= 0.06 && min_cos >= 0.9995;
        results.push(GateResult {
            gate: "moe_router_w4a16_top8_and_shared".to_string(),
            layer: 3,
            status: if pass { "PASS" } else { "FAIL" }.to_string(),
            max_abs_err: max_e,
            tol_max_abs: 0.06,
            cosine_sim: min_cos,
            tol_cosine_min: 0.9995,
            detail: format!(
                "decode(S=1, top8={:?}) err={:.3e} cos={:.6}; prefill(S=3) err={:.3e} cos={:.6}",
                idx_dec[0], ed, cd, ep, cp
            ),
        });
    }

    let all_pass = results.iter().all(|r| r.status == "PASS") && synth_res["status"] == "PASS";

    Ok(serde_json::json!({
        "schema_version": "0.1",
        "device_id": dev,
        "model_dir": model_dir.display().to_string(),
        "overall_status": if all_pass { "PASS" } else { "FAIL" },
        "synthetic_profiler_fixture": synth_res,
        "kernel_gates": results,
    }))
}
