//! Qwen4 family registration gate: the synthetic qwen4 model must LOAD
//! completely (weights on GPU, Marlin-repacked experts, KV + GDN state +
//! scratch allocated) and then fail with a CLEAN "forward not implemented"
//! error on BOTH the engine forward path and the serve chat path
//! (PipelineEngine::prefill_only_multimodal). GLM behavior is covered by the
//! separate golden gate.
//!
//! Also asserts the synth model's TOP-LEVEL tensor name set EXACTLY equals the
//! real checkpoint's (non-layer, non-visual, non-mtp tensors from
//! models/Qwen4-35B-A3B-GPTQ-Int4/model.safetensors.index.json; hardcoded
//! fallback if the real index is not present locally).
//!
//! If ./synth-qwen4 does not exist it is regenerated with `--moe-inter 128`
//! (shrunk experts for disk speed; same loader path — validation does not pin
//! moe_intermediate_size and the Marlin constraints N%16==0/K%128==0 hold).
//! Generate the real-dim variant manually with:
//!   cargo run --release --bin gen_synth_qwen4 -- --out ./synth-qwen4
use breadgin_engine::model::{AttnWeights, BreadginEngine, LayerState, MlpWeights};
use breadgin_engine::pipeline::PipelineEngine;
use breadgin_kernels::device_count;
use std::collections::BTreeSet;
use std::path::Path;
use std::process::Command;

fn repo_root() -> std::path::PathBuf {
    // Repo root (crate is crates/engine).
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn synth_dir() -> std::path::PathBuf {
    repo_root().join("synth-qwen4")
}

/// Top-level (non-layer, non-visual, non-mtp) tensor names of the REAL
/// Qwen4-35B-A3B-GPTQ-Int4 checkpoint. Verified against
/// model.safetensors.index.json — note there is NO
/// `model.language_model.norm.weight`; the final-norm role is played by
/// hyper_connection_mixer.hc_norm.
fn real_top_level_tensors() -> BTreeSet<String> {
    let real_index = repo_root()
        .join("models/Qwen4-35B-A3B-GPTQ-Int4/model.safetensors.index.json");
    if real_index.exists() {
        let idx: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&real_index).unwrap()).unwrap();
        return idx["weight_map"]
            .as_object()
            .unwrap()
            .keys()
            .filter(|k| {
                !k.contains(".layers.")
                    && !k.starts_with("model.visual.")
                    && !k.starts_with("mtp.")
            })
            .cloned()
            .collect();
    }
    // Hardcoded fallback (captured from the real index on 2026-12-11).
    [
        "lm_head.weight",
        "model.language_model.embed_tokens.weight",
        "model.language_model.hyper_connection_mixer.hc_norm.weight",
        "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight",
        "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight",
    ]
    .into_iter()
    .map(str::to_string)
    .collect()
}

#[test]
fn qwen4_synth_loads_and_forward_runs() {
    let n_dev = device_count().unwrap_or(0);
    if n_dev < 1 {
        eprintln!("skipping: no CUDA device");
        return;
    }
    let dir = synth_dir();
    if !dir.exists() {
        eprintln!("synth-qwen4 missing; generating (--moe-inter 128 for speed)...");
        let status = Command::new(env!("CARGO_BIN_EXE_gen_synth_qwen4"))
            .args(["--out", dir.to_str().unwrap(), "--moe-inter", "128"])
            .status()
            .expect("run gen_synth_qwen4");
        assert!(status.success(), "synth generation failed");
    }

    // TOP-LEVEL TENSOR SET EQUALITY: the synth model must emit exactly the real
    // checkpoint's top-level tensor name set (no fabricated norm.weight, no
    // missing hyper_connection_mixer tensors).
    let synth_idx: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(dir.join("model.safetensors.index.json")).unwrap(),
    )
    .unwrap();
    let synth_top: BTreeSet<String> = synth_idx["weight_map"]
        .as_object()
        .unwrap()
        .keys()
        .filter(|k| {
            !k.contains(".layers.")
                && !k.starts_with("model.visual.")
                && !k.starts_with("mtp.")
        })
        .cloned()
        .collect();
    let real_top = real_top_level_tensors();
    assert!(
        !real_top.is_empty(),
        "real top-level tensor set must be non-empty"
    );
    assert_eq!(
        synth_top, real_top,
        "synth top-level tensor set must EXACTLY equal the real checkpoint's"
    );

    let engine = BreadginEngine::load_1gpu_with_options(&dir, None, false, 2048, 4096)
        .expect("qwen4 synth model must load completely");

    // Family + config mapping.
    assert_eq!(engine.family.id(), "qwen4");
    assert_eq!(engine.config.text_config.num_hidden_layers, 40);
    assert_eq!(engine.config.text_config.n_routed_experts, 256);
    assert_eq!(engine.config.text_config.num_experts_per_tok, 8);
    assert_eq!(engine.config.text_config.hc_mult, 4);
    assert_eq!(engine.config.text_config.linear_num_heads, 64); // 16 qk + 16 qk + 32 v
    assert_eq!(engine.config.text_config.gdn_value_heads, 32);
    assert_eq!(engine.config.text_config.index_kpool, 512);
    assert_eq!(engine.config.text_config.index_compress_ratio, 4);
    // Router kind must be explicit (WS-D2 dispatch branches on it).
    assert_eq!(engine.family.router_kind(), breadgin_engine::models::RouterKind::Qwen4SoftmaxTopKRenorm);
    // No dedicated final-norm tensor in qwen4 (hc_norm plays that role).
    assert_eq!(engine.family.final_norm_name(), None);

    // 40 layers, all MoE with 256 Marlin-repacked experts + 256-entry hist each.
    let st = &engine.stages[0];
    assert_eq!(st.layers.len(), 40, "expected 40 loaded layers");
    let mut n_gdn = 0usize;
    let mut n_qsa = 0usize;
    for lw in &st.layers {
        match &lw.mlp {
            MlpWeights::Moe(m) => {
                assert_eq!(m.experts.len(), 256, "layer {} experts", lw.layer_idx);
                assert_eq!(m.d_expert_hist.bytes, 256 * 4, "layer {} expert hist", lw.layer_idx);
                assert!(m.single_expert_bytes > 0);
            }
            _ => panic!("layer {} must be MoE (qwen4 has no dense layers)", lw.layer_idx),
        }
        match lw.attn {
            AttnWeights::Gdn(_) => n_gdn += 1,
            AttnWeights::Qsa(_) => n_qsa += 1,
            _ => panic!("layer {} unexpected attn kind", lw.layer_idx),
        }
    }
    assert_eq!(n_gdn, 30, "30 GDN layers");
    assert_eq!(n_qsa, 10, "10 QSA layers");
    // PLE n-gram block on layer index 1 only, with the REAL physical geometry:
    // shards [rows, head_dim_per_ngram=128] concatenated -> [total_rows, 128].
    assert!(st.layers[1].qwen4_ple.is_some(), "layer 1 must carry the PLE block");
    assert!(st.layers[0].qwen4_ple.is_none());
    let ple = st.layers[1].qwen4_ple.as_ref().unwrap();
    assert_eq!(ple.ngram_rows, 65536);
    assert_eq!(ple.row_dim, 128, "head_dim_per_ngram = 2048/16");
    assert_eq!(ple.weight_scale.as_ref().unwrap().bytes, 2, "weight_scale BF16 [1]");
    // Qwen4 top-level extras (hyper_connection_mixer) loaded on stage 0; the
    // hc_norm extra IS the final-norm-role tensor.
    assert_eq!(st.top_level_extras.len(), 3);
    assert!(st
        .top_level_extras
        .iter()
        .any(|(n, b)| n.ends_with("hyper_connection_mixer.hc_norm.weight") && b.bytes == 4 * 2048 * 2));
    // Head stage must NOT have loaded a (nonexistent) final norm tensor.
    assert!(st.final_norm.is_none(), "qwen4 has no model.language_model.norm.weight");
    assert!(st.lm_head.is_some());

    // KV + GDN state allocation for 4096 tokens.
    let max_seq = 4096usize;
    let cache = engine.alloc_seq_cache(max_seq).expect("seq cache alloc");
    assert_eq!(cache.stage_states.len(), 1);
    let states = &cache.stage_states[0];
    assert_eq!(states.len(), 41, "40 layer states + 1 trailing PLE state");
    let mut gdn_states = 0usize;
    let mut qsa_states = 0usize;
    let mut ple_states = 0usize;
    for s in states {
        match s {
            LayerState::Gdn(g) => {
                gdn_states += 1;
                // conv [8192, K-1=3] BF16 (packed, kernel stride K-1) + recurrent [32, 128, 128] FP32
                assert_eq!(g.conv.bytes, 8192 * 3 * 2);
                assert_eq!(g.recurrent.bytes, 32 * 128 * 128 * 4);
            }
            LayerState::Qsa(q) => {
                qsa_states += 1;
                // Transformers geometry (QSA_MATH.md §4): head-major KV
                // [2, max_seq, 256] BF16 each, pool ceil(max_seq/4) x 128 BF16,
                // tail 3x128 BF16 + 3x128 F32 (cos||sin), d_past [1] I32.
                assert_eq!(q.k_cache.bytes, 2 * max_seq * 256 * 2, "QSA K cache bytes");
                assert_eq!(q.v_cache.bytes, 2 * max_seq * 256 * 2, "QSA V cache bytes");
                assert_eq!(q.pool.bytes, max_seq.div_ceil(4) * 128 * 2, "QSA pool bytes");
                assert_eq!(q.tail_k.bytes, 3 * 128 * 2, "QSA tail_k bytes");
                assert_eq!(q.tail_cs.bytes, 3 * 128 * 4, "QSA tail_cs bytes");
                assert_eq!(q.d_past.bytes, 4, "QSA d_past bytes");
            }
            LayerState::Qwen4Ple(p) => {
                ple_states += 1;
                // PLE dilated conv state [HC*D=8192, (K-1)*DIL=9] BF16.
                assert_eq!(p.conv.bytes, 8192 * 9 * 2);
            }
            _ => panic!("unexpected state kind"),
        }
    }
    assert_eq!(gdn_states, 30);
    assert_eq!(qsa_states, 10);
    assert_eq!(ple_states, 1);

    // Forward is WIRED for qwen4 (single-GPU): a short prefill must run
    // cleanly end-to-end and return vocab-sized last logits.
    let mut cache = cache;
    let logits = engine
        .forward_tokens(&[1, 2, 3], &mut cache, 0, breadgin_profiler::Phase::Prefill, None)
        .expect("qwen4 forward must be wired");
    assert_eq!(logits.len(), engine.config.text_config.vocab_size);
    assert!(logits.iter().all(|v| v.is_finite()), "logits must be finite");

    // SERVE-PATH: prefill_only_multimodal is the chat entry point
    // (main.rs / backend_adapter.rs). With forward wired it must prefill
    // cleanly (no DFlash2, no vision for qwen4).
    let pipeline = PipelineEngine::from_engine(engine, 1, 2048).expect("pipeline engine");
    let prompt_ids: Vec<i32> = (1..100).collect();
    let mut lease = pipeline.acquire_slot_for_prompt(&prompt_ids, false);
    let reply = pipeline
        .prefill_only_multimodal(&mut lease, &prompt_ids, Vec::new(), false, false)
        .expect("serve chat path must prefill qwen4 cleanly");
    let _ = reply;
}
