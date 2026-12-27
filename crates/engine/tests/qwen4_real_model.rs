//! REAL Qwen4-35B-A3B-GPTQ-Int4 checkpoint smoke gate (1 GPU).
//!
//! Loads ./models/Qwen4-35B-A3B-GPTQ-Int4 (43G: 6 W4A16 shards with
//! per-expert packed experts + BF16 core, 10+1 FP8 E4M3 PLE n-gram shards
//! ~19GiB) via BreadginEngine::load_1gpu_with_options with vision/dflash2
//! disabled, then runs a fixed-token-id prefill + 8-token greedy decode.
//!
//! The PLE n-gram table (~19 GiB) must live in PINNED HOST RAM (zero-copy
//! gather) — asserted via geometry + the loader's placement (HostPinnedBuf).
//!
//! Output text is gibberish (no chat template yet) — the correctness gate is
//! FINITENESS (no NaN/Inf logits) + DETERMINISM (byte-identical token ids
//! across 3 fresh-cache runs), not coherence.
//!
//! SKIPPED cleanly when the checkpoint is absent (CI without the 43G download
//! still passes) or when no CUDA device is present.

use breadgin_engine::model::BreadginEngine;
use breadgin_kernels::{device_count, mem_get_info};
use breadgin_profiler::Phase;
use std::path::Path;
use std::time::Instant;

fn repo_root() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

const GIB: f64 = 1024.0 * 1024.0 * 1024.0;

#[test]
fn qwen4_real_model_load_and_smoke() {
    let dir = repo_root().join("models/Qwen4-35B-A3B-GPTQ-Int4");
    if !dir.exists() {
        eprintln!("skipping: real checkpoint not present at {}", dir.display());
        return;
    }
    let n_dev = device_count().unwrap_or(0);
    if n_dev < 1 {
        eprintln!("skipping: no CUDA device");
        return;
    }

    let (free0, total0) = mem_get_info(0).expect("mem_get_info before load");
    let _ = total0;
    let t0 = Instant::now();
    let engine = BreadginEngine::load_1gpu_with_options(&dir, None, false, 2048, 4096)
        .expect("real Qwen4-35B-A3B-GPTQ-Int4 must load on 1 GPU");
    let load_secs = t0.elapsed().as_secs_f64();
    let (free1, total1) = mem_get_info(0).expect("mem_get_info after load");
    let vram_weights = (free0 - free1) as f64;

    // Family + geometry.
    assert_eq!(engine.family.id(), "qwen4");
    let tc = &engine.config.text_config;
    assert_eq!(tc.num_hidden_layers, 40);
    assert_eq!(tc.n_routed_experts, 256);
    assert_eq!(tc.moe_intermediate_size, 512, "real model moe_inter=512 (synth used 128)");
    assert!(engine.dflash2.is_none(), "dflash2 must be rejected/absent for qwen4");

    // PLE n-gram table: REAL geometry, pinned host RAM (not VRAM).
    let ple = engine.stages[0].layers[1]
        .qwen4_ple
        .as_ref()
        .expect("layer 1 must carry the PLE block");
    assert_eq!(ple.ngram_rows, 160_003_584, "real padded ngram rows");
    assert_eq!(ple.row_dim, 128, "head_dim_per_ngram = 2048/16");
    let ple_host_gib = ple.ngram_table.bytes() as f64 / GIB;

    // Per-component VRAM breakdown from the loaded weights.
    let mut expert_gib = 0u64;
    let mut fixed_gib = 0u64;
    for lw in &engine.stages[0].layers {
        expert_gib += lw.expert_bytes;
        fixed_gib += lw.fixed_bytes;
    }
    let mut top_gib = 0u64;
    for (_, b) in &engine.stages[0].top_level_extras {
        top_gib += b.bytes as u64;
    }
    if let Some(e) = &engine.stages[0].embed_tokens {
        top_gib += e.bytes as u64;
    }
    if let Some(h) = &engine.stages[0].lm_head {
        top_gib += h.bytes as u64;
    }
    eprintln!(
        "[real-qwen4] load time {:.1}s | VRAM: experts {:.2} GiB + BF16 core/fixed {:.2} GiB + embed/head {:.2} GiB = {:.2} GiB | PLE table {:.2} GiB in PINNED HOST RAM (not VRAM) | device free {:.2} of {:.2} GiB",
        load_secs,
        expert_gib as f64 / GIB,
        fixed_gib as f64 / GIB,
        top_gib as f64 / GIB,
        vram_weights / GIB,
        ple_host_gib,
        free1 as f64 / GIB,
        total1 as f64 / GIB,
    );
    // Budget: ~22GB weights + KV + workspace must fit 32GB with PLE NOT on GPU.
    assert!(
        vram_weights < 28.0 * GIB,
        "VRAM weights+workspace {:.2} GiB exceeds 28 GiB budget (PLE must not be on GPU)",
        vram_weights / GIB
    );

    // Fixed token ids (no tokenizer work in this pass — ids are arbitrary but
    // deterministic and in-vocab). Prefill -> finite logits.
    let vocab = tc.vocab_size as i32;
    let prompt: Vec<i32> = [9707i32, 11, 1879, 11, 7563, 11, 311, 1510, 11, 4321, 13, 1596, 364, 1101, 4991, 13]
        .iter()
        .map(|v| v % vocab)
        .collect();
    let mut cache = engine.alloc_seq_cache(2048).expect("seq cache alloc");
    let logits = engine
        .forward_tokens(&prompt, &mut cache, 0, Phase::Prefill, None)
        .expect("real-model prefill must run");
    assert_eq!(logits.len(), tc.vocab_size);
    assert!(
        logits.iter().all(|v| v.is_finite()),
        "prefill logits must be finite (no NaN/Inf)"
    );

    // Greedy decode 8 tokens, 3 independent runs (fresh cache each) — the
    // token id sequences must be BYTE-IDENTICAL across runs.
    let mut runs: Vec<Vec<i32>> = Vec::new();
    for _run in 0..3 {
        let mut cache = engine.alloc_seq_cache(2048).expect("seq cache alloc");
        let mut step = 0u64;
        let mut seq = Vec::with_capacity(8);
        let mut tok = engine
            .forward_tokens_greedy(&prompt, &mut cache, None, step, Phase::Prefill, None)
            .expect("greedy prefill");
        seq.push(tok);
        for _ in 0..7 {
            step += 1;
            tok = engine
                .forward_tokens_greedy(&[tok], &mut cache, None, step, Phase::Decode, None)
                .expect("greedy decode step");
            assert!(tok >= 0 && tok < vocab, "decoded token {} out of vocab range", tok);
            seq.push(tok);
        }
        runs.push(seq);
    }
    eprintln!(
        "[real-qwen4] smoke tokens (gibberish expected, no chat template): run0={:?} run1={:?} run2={:?}",
        runs[0], runs[1], runs[2]
    );
    assert_eq!(runs[0], runs[1], "run 1 must be byte-identical to run 0");
    assert_eq!(runs[1], runs[2], "run 2 must be byte-identical to run 1");
}
