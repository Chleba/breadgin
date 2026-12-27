//! Hardware Dry Tests Q1 & Q2 for Qwen4-35B-A3B `4×DP1` + HBM-resident PLE (`sm_80` / `sm_120`).
//!
//! Run with a synthetic or real Qwen4 checkpoint:
//!   BREADGIN_QWEN4_SYNTH_DIR=/tmp/synth_qwen4 \
//!   cargo test --release -p breadgin-engine --test qwen4_4xdp1_dry_tests -- --nocapture --test-threads=1

use std::path::PathBuf;
use std::sync::Arc;

use breadgin_engine::model::{BreadginEngine, SamplingParams};
use breadgin_engine::models::qwen4::PLE_LAYER_IDX;
use breadgin_engine::pipeline::PipelineEngine;
use breadgin_engine::qwen4_pool::Qwen4ReplicaPool;

fn synth_model_dir() -> Option<PathBuf> {
    let p = std::env::var("BREADGIN_QWEN4_SYNTH_DIR").ok()?;
    let pb = PathBuf::from(p);
    if pb.join("config.json").is_file() {
        Some(pb)
    } else {
        None
    }
}

fn greedy_run_single(pipe: &PipelineEngine, prompt: &[i32], max_new: usize) -> Vec<i32> {
    let mut lease = pipe.acquire_slot_for_prompt(prompt, false);
    let params = SamplingParams::default();
    let out = pipe
        .generate_slot_with_params(&mut lease, prompt, Vec::new(), max_new, &params, |_| false, |_| true)
        .expect("greedy_run_single failed");
    out.gen_ids
}

#[test]
fn dry_test_q1_hbm_ple_matches_host_uva_ple_bit_exact() {
    let Some(dir) = synth_model_dir() else {
        eprintln!("[skip] Set BREADGIN_QWEN4_SYNTH_DIR to run Dry Test Q1");
        return;
    };
    let prompt: Vec<i32> = vec![10, 42, 137, 512, 1024, 2048, 77, 99];
    let max_new = 16;

    // 1. Pinned Host-RAM UVA PLE baseline
    std::env::set_var("BREADGIN_PLE_PLACEMENT", "host");
    let eng_host = BreadginEngine::load_1gpu_on_device_with_options(&dir, None, false, 512, 512, 0)
        .expect("load host PLE");
    let ple_h = eng_host.stages[0].layers[PLE_LAYER_IDX].qwen4_ple.as_ref().unwrap();
    assert!(!ple_h.ngram_table.is_vram(), "expected HostPinned PLE");
    let pipe_host = PipelineEngine::from_engine(eng_host, 1, 512).expect("pipe_host");
    let toks_host = greedy_run_single(&pipe_host, &prompt, max_new);
    drop(pipe_host);

    // 2. Device HBM2e VRAM PLE
    std::env::set_var("BREADGIN_PLE_PLACEMENT", "vram");
    let eng_vram = BreadginEngine::load_1gpu_on_device_with_options(&dir, None, false, 512, 512, 0)
        .expect("load vram PLE");
    let ple_v = eng_vram.stages[0].layers[PLE_LAYER_IDX].qwen4_ple.as_ref().unwrap();
    assert!(ple_v.ngram_table.is_vram(), "expected DeviceVram PLE");
    let pipe_vram = PipelineEngine::from_engine(eng_vram, 1, 512).expect("pipe_vram");
    let toks_vram = greedy_run_single(&pipe_vram, &prompt, max_new);

    eprintln!("[Dry Test Q1] host_toks={:?}", toks_host);
    eprintln!("[Dry Test Q1] vram_toks={:?}", toks_vram);
    assert_eq!(toks_host.len(), max_new);
    assert_eq!(toks_vram, toks_host, "Dry Test Q1 FAILED: HBM-PLE diverged from Host-UVA PLE!");
    eprintln!("[Dry Test Q1] PASS: HBM2e-resident PLE matches Host-UVA PLE 100% bit-identically on sm_80!");
}

#[test]
fn dry_test_q2_4xdp1_concurrent_isolation_and_shared_host_ple() {
    let Some(dir) = synth_model_dir() else {
        eprintln!("[skip] Set BREADGIN_QWEN4_SYNTH_DIR to run Dry Test Q2");
        return;
    };
    let n_dev = breadgin_kernels::device_count().unwrap_or(0);
    if n_dev < 4 {
        eprintln!("[skip] Dry Test Q2 requires 4 GPUs (found {})", n_dev);
        return;
    }

    let prompts: Vec<Vec<i32>> = vec![
        vec![10, 42, 137, 512, 1024, 77],
        vec![15, 88, 200, 333, 900, 123],
        vec![21, 55, 444, 600, 1500, 222],
        vec![33, 99, 777, 811, 2040, 311],
    ];
    let max_new = 12;

    // 1. Solo reference outputs on GPU 0 (HBM-PLE)
    std::env::set_var("BREADGIN_PLE_PLACEMENT", "vram");
    let eng_ref = BreadginEngine::load_1gpu_on_device_with_options(&dir, None, false, 512, 512, 0)
        .expect("load ref GPU 0");
    let pipe_ref = PipelineEngine::from_engine(eng_ref, 1, 512).expect("pipe_ref");
    let ref_outputs: Vec<Vec<i32>> = prompts
        .iter()
        .map(|p| greedy_run_single(&pipe_ref, p, max_new))
        .collect();
    drop(pipe_ref);

    // 2. Concurrent 4xDP1 across GPUs [0, 1, 2, 3] with HBM-PLE
    let pool = Arc::new(
        Qwen4ReplicaPool::load_with_options(&dir, None, false, false, 2, 4, 512, 512, 0.85, Some("dp4"))
            .expect("load 4xDP1 pool"),
    );
    assert_eq!(pool.replicas.len(), 4);
    assert_eq!(pool.replica_devs, vec![0, 1, 2, 3]);
    assert!(pool.ple_in_vram, "expected ple_in_vram=true");

    let handles: Vec<_> = prompts
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let pool_c = pool.clone();
            let prompt_c = p.clone();
            std::thread::spawn(move || {
                // Force replica i directly to verify every single GPU 0..3 concurrently!
                let mut lease = pool_c.replicas[i].acquire_slot_for_prompt(&prompt_c, false);
                let params = SamplingParams::default();
                let out = pool_c.replicas[i]
                    .generate_slot_with_params(&mut lease, &prompt_c, Vec::new(), max_new, &params, |_| false, |_| true)
                    .expect("concurrent replica generate");
                (i, out.gen_ids)
            })
        })
        .collect();

    for h in handles {
        let (i, got) = h.join().expect("thread join");
        eprintln!("[Dry Test Q2] GPU {} got={:?} ref={:?}", i, got, ref_outputs[i]);
        assert_eq!(got, ref_outputs[i], "Dry Test Q2 FAILED: GPU {} diverged from solo GPU 0!", i);
    }
    drop(pool);

    // 3. Verify Host-RAM PLE sharing (2 replicas share 1 single Arc<HostPinnedBuf> pointer!)
    std::env::set_var("BREADGIN_PLE_PLACEMENT", "host");
    let e0 = BreadginEngine::load_1gpu_on_device_with_options(&dir, None, false, 512, 512, 0).expect("e0 host");
    let e1 = BreadginEngine::load_1gpu_on_device_with_options(&dir, None, false, 512, 512, 1).expect("e1 host");
    let ptr0 = e0.stages[0].layers[PLE_LAYER_IDX].qwen4_ple.as_ref().unwrap().ngram_table.as_ptr();
    let ptr1 = e1.stages[0].layers[PLE_LAYER_IDX].qwen4_ple.as_ref().unwrap().ngram_table.as_ptr();
    assert_eq!(ptr0, ptr1, "Shared Host-RAM PLE pointer mismatch across GPU 0 and GPU 1!");
    eprintln!("[Dry Test Q2] PASS: 4xDP1 concurrent isolation (4/4 GPUs exact!) + shared Host-RAM PLE pointer ({:?}) verified!", ptr0);
}

#[test]
fn dry_test_q3_qwen4_jepa_v3_64tok_span_parity() {
    let Some(dir) = synth_model_dir() else {
        eprintln!("[skip] Set BREADGIN_QWEN4_SYNTH_DIR to run Dry Test Q3");
        return;
    };
    std::env::set_var("BREADGIN_PLE_PLACEMENT", "vram");
    let eng = BreadginEngine::load_1gpu_on_device_with_options(&dir, None, false, 256, 1024, 0)
        .expect("load GPU 0 for Q3");

    // 512 tokens across 2 prefill chunks (max_chunk=256) testing cross-chunk span accumulation!
    let toks: Vec<i32> = (0..512).map(|i| 1 + ((100 + i * 23) % 5000)).collect();
    let p_end = 128usize;
    let mut spans: Vec<(usize, usize)> = vec![(0, p_end)];
    for k in 0..6 {
        spans.push((p_end + k * 64, p_end + (k + 1) * 64));
    }
    spans.push((p_end, p_end + 192)); // idx 7 = first 3 blocks
    spans.push((p_end, p_end + 384)); // idx 8 = all 6 blocks

    let (zm, zf, cnts) = breadgin_engine::qwen4_forward::extract_qwen4_jepa_spans(&eng, &toks, &spans)
        .expect("extract_qwen4_jepa_spans");
    assert_eq!(zm.len(), spans.len());
    assert_eq!(zf.len(), spans.len());
    assert_eq!(cnts, vec![128, 64, 64, 64, 64, 64, 64, 192, 384]);

    let d = zm[0].len();
    assert_eq!(d, 2048);
    // Verify finite non-zero latents
    let norm_mid: f32 = zm[0].iter().map(|v| v * v).sum::<f32>().sqrt();
    let norm_fin: f32 = zf[0].iter().map(|v| v * v).sum::<f32>().sqrt();
    assert!(norm_mid.is_finite() && norm_mid > 1e-3, "degenerate z_mid norm={}", norm_mid);
    assert!(norm_fin.is_finite() && norm_fin > 1e-3, "degenerate z_fin norm={}", norm_fin);

    // Reconstruct [p_end, p_end+192) from blocks 1..=3 and [p_end, p_end+384) from blocks 1..=6
    let mut max_err_m = 0.0f32;
    let mut max_err_f = 0.0f32;
    for j in 0..d {
        let rec3_m = (zm[1][j] + zm[2][j] + zm[3][j]) / 3.0;
        let rec3_f = (zf[1][j] + zf[2][j] + zf[3][j]) / 3.0;
        let rec6_m = (zm[1][j] + zm[2][j] + zm[3][j] + zm[4][j] + zm[5][j] + zm[6][j]) / 6.0;
        let rec6_f = (zf[1][j] + zf[2][j] + zf[3][j] + zf[4][j] + zf[5][j] + zf[6][j]) / 6.0;
        max_err_m = max_err_m
            .max((rec3_m - zm[7][j]).abs())
            .max((rec6_m - zm[8][j]).abs());
        max_err_f = max_err_f
            .max((rec3_f - zf[7][j]).abs())
            .max((rec6_f - zf[8][j]).abs());
    }
    let rel_err_m = max_err_m / norm_mid.max(1.0);
    let rel_err_f = max_err_f / norm_fin.max(1.0);
    eprintln!(
        "[Dry Test Q3] Layer-23 z_mid norm={:.3} (abs={:.2e}, rel={:.2e}) | Layer-39 z_fin norm={:.3} (abs={:.2e}, rel={:.2e})",
        norm_mid, max_err_m, rel_err_m, norm_fin, max_err_f, rel_err_f
    );
    assert!(rel_err_m < 1e-6, "Dry Test Q3 FAILED: z_mid rel parity err={}", rel_err_m);
    assert!(max_err_f < 1e-4 && rel_err_f < 1e-6, "Dry Test Q3 FAILED: z_fin parity err={}", max_err_f);
    eprintln!("[Dry Test Q3] PASS: Qwen4 JEPA v3 Layer-23/39 cross-chunk extraction parity < 1e-6 rel!");
}

#[test]
fn dry_test_q4_qsa_and_shared_bf16_lora_merge_and_reversible_unload() {
    let Some(dir) = synth_model_dir() else {
        eprintln!("[skip] Set BREADGIN_QWEN4_SYNTH_DIR to run Dry Test Q4");
        return;
    };
    use breadgin_engine::qwen4_lora::{load_peft_adapter, Qwen4LoraState};
    use std::io::Write;

    // 1. Create a real synthetic PEFT rsLoRA(r=16, alpha=32) targeting QSA (layer 3) + Shared Expert (layer 0)
    let lora_dir = std::env::temp_dir().join("breadgin_q4_dry_lora");
    let _ = std::fs::remove_dir_all(&lora_dir);
    std::fs::create_dir_all(&lora_dir).unwrap();
    std::fs::write(
        lora_dir.join("adapter_config.json"),
        r#"{"peft_type":"LORA","r":16,"lora_alpha":32.0,"use_rslora":true}"#,
    )
    .unwrap();

    // Shapes in Qwen4: QSA q_proj [8192, 2048], k/v_proj [512, 2048], o_proj [2048, 4096],
    // shared_expert gate/up [512, 2048], down [2048, 512]
    let specs: Vec<(&str, usize, usize)> = vec![
        ("base_model.model.model.language_model.layers.3.self_attn.q_proj", 8192, 2048),
        ("base_model.model.model.language_model.layers.3.self_attn.k_proj", 512, 2048),
        ("base_model.model.model.language_model.layers.3.self_attn.v_proj", 512, 2048),
        ("base_model.model.model.language_model.layers.3.self_attn.o_proj", 2048, 4096),
        ("base_model.model.model.language_model.layers.0.mlp.shared_expert.gate_proj", 512, 2048),
        ("base_model.model.model.language_model.layers.0.mlp.shared_expert.up_proj", 512, 2048),
        ("base_model.model.model.language_model.layers.0.mlp.shared_expert.down_proj", 2048, 512),
    ];
    let r = 16usize;
    let mut header = serde_json::Map::new();
    let mut blob: Vec<u8> = Vec::new();
    let mut seed: u64 = 1234567;
    let mut next_f32 = |scale: f32| -> f32 {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        ((seed >> 32) as f32 / (u32::MAX as f32) - 0.5) * 2.0 * scale
    };
    for &(mod_name, rows, cols) in &specs {
        for (suf, sh, sc) in [
            ("lora_A.weight", vec![r, cols], 0.08f32),
            ("lora_B.weight", vec![rows, r], 0.08f32),
        ] {
            let n = sh[0] * sh[1];
            let lo = blob.len();
            for _ in 0..n {
                blob.extend_from_slice(&next_f32(sc).to_le_bytes());
            }
            let hi = blob.len();
            header.insert(
                format!("{}.{}", mod_name, suf),
                serde_json::json!({"dtype": "F32", "shape": sh, "data_offsets": [lo, hi]}),
            );
        }
    }
    let hdr_bytes = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
    let mut f = std::fs::File::create(lora_dir.join("adapter_model.safetensors")).unwrap();
    f.write_all(&(hdr_bytes.len() as u64).to_le_bytes()).unwrap();
    f.write_all(&hdr_bytes).unwrap();
    f.write_all(&blob).unwrap();

    // 2. Load Qwen4 on GPU 0, capture untouched Base greedy tokens
    std::env::set_var("BREADGIN_PLE_PLACEMENT", "vram");
    let eng = BreadginEngine::load_1gpu_on_device_with_options(&dir, None, false, 512, 512, 0)
        .expect("load GPU 0 for Q4");
    let prompt: Vec<i32> = vec![10, 42, 137, 512, 1024, 2048, 77, 99];
    let max_new = 12;

    let eng_greedy = |eng: &BreadginEngine, prompt: &[i32], n: usize| -> Vec<i32> {
        let mut cache = eng.alloc_seq_cache(512).unwrap();
        let mut cur = eng
            .forward_tokens_greedy(prompt, &mut cache, None, 0, breadgin_profiler::Phase::Prefill, None)
            .expect("prefill greedy");
        let mut out = vec![cur];
        for step in 1..n {
            cur = eng
                .forward_tokens_greedy(&[cur], &mut cache, None, step as u64, breadgin_profiler::Phase::Decode, None)
                .expect("decode greedy");
            out.push(cur);
        }
        out
    };

    let base_toks = eng_greedy(&eng, &prompt, max_new);

    // 3. Apply QSA + Shared-Expert rsLoRA in-place on GPU 0
    let adapter = load_peft_adapter(&lora_dir).expect("parse peft adapter");
    assert_eq!(adapter.targets.len(), 7);
    let mut lora_state = Qwen4LoraState::default();
    let st_after = lora_state.apply(&eng.stages[0], &adapter).expect("apply lora");
    assert!(st_after.loaded && st_after.num_targets == 7);

    let lora_toks = eng_greedy(&eng, &prompt, max_new);
    assert_ne!(lora_toks, base_toks, "Dry Test Q4 FAILED: strong LoRA had zero effect on greedy tokens!");

    // 4. Unload LoRA -> MUST restore 100% BIT-EXACT untouched Base greedy tokens!
    lora_state.unload(&eng.stages[0]).expect("unload lora");
    assert!(!lora_state.status.loaded);
    let restored_toks = eng_greedy(&eng, &prompt, max_new);

    eprintln!("[Dry Test Q4] base    ={:?}", base_toks);
    eprintln!("[Dry Test Q4] lora    ={:?} (load_ms={:.1}ms, 7 targets)", lora_toks, st_after.load_ms);
    eprintln!("[Dry Test Q4] restored={:?}", restored_toks);
    assert_eq!(restored_toks, base_toks, "Dry Test Q4 FAILED: unload did NOT restore bit-exact Base!");
    let _ = std::fs::remove_dir_all(&lora_dir);
    eprintln!("[Dry Test Q4] PASS: Qwen4 QSA+Shared BF16 LoRA merge & bit-exact reversible unload verified!");
}
