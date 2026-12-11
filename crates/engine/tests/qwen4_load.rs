//! Qwen4 family registration gate: the synthetic qwen4 model must LOAD
//! completely (weights on GPU, Marlin-repacked experts, KV + GDN state +
//! scratch allocated) and then fail with a CLEAN "forward not implemented"
//! error. GLM behavior is covered by the separate golden gate.
//!
//! If ./synth-qwen4 does not exist it is regenerated with `--moe-inter 128`
//! (shrunk experts for disk speed; same loader path — validation does not pin
//! moe_intermediate_size and the Marlin constraints N%16==0/K%128==0 hold).
//! Generate the real-dim variant manually with:
//!   cargo run --release --bin gen_synth_qwen4 -- --out ./synth-qwen4
use glm5_engine::model::{AttnWeights, Glm5Engine, LayerState, MlpWeights};
use glm5_kernels::device_count;
use std::path::Path;
use std::process::Command;

fn synth_dir() -> std::path::PathBuf {
    // Repo root (crate is crates/engine).
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../synth-qwen4")
}

#[test]
fn qwen4_synth_loads_and_forward_is_rejected_cleanly() {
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

    let engine = Glm5Engine::load_1gpu_with_options(&dir, None, false, 2048, 4096)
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
    // PLE n-gram block on layer index 1 only.
    assert!(st.layers[1].qwen4_ple.is_some(), "layer 1 must carry the PLE block");
    assert!(st.layers[0].qwen4_ple.is_none());
    let ple = st.layers[1].qwen4_ple.as_ref().unwrap();
    assert_eq!(ple.ngram_rows, 65536);
    // Qwen4 top-level extras (hyper_connection_mixer) loaded on stage 0.
    assert_eq!(st.top_level_extras.len(), 3);

    // KV + GDN state allocation for 4096 tokens.
    let max_seq = 4096usize;
    let cache = engine.alloc_seq_cache(max_seq).expect("seq cache alloc");
    assert_eq!(cache.stage_states.len(), 1);
    let states = &cache.stage_states[0];
    assert_eq!(states.len(), 40);
    let mut gdn_states = 0usize;
    let mut qsa_states = 0usize;
    for s in states {
        match s {
            LayerState::Gdn(g) => {
                gdn_states += 1;
                // conv [8192, 4] BF16 + recurrent [32, 128, 128] FP32
                assert_eq!(g.conv.bytes, 8192 * 4 * 2);
                assert_eq!(g.recurrent.bytes, 32 * 128 * 128 * 4);
            }
            LayerState::Qsa(q) => {
                qsa_states += 1;
                // KV per token: 2 heads x 256 x (K+V) x BF16 = 2048 B
                assert_eq!(q.kv_cache.bytes, max_seq * 2048, "QSA KV cache bytes");
                assert_eq!(q.idx_k_cache.bytes, max_seq * 128 * 2);
                // 512-token blocks, compress ratio 4 -> 128 keys/block x 128 dim
                assert_eq!(q.pool_keys_cache.bytes, (max_seq / 512) * 128 * 128 * 2);
            }
            _ => panic!("unexpected state kind"),
        }
    }
    assert_eq!(gdn_states, 30);
    assert_eq!(qsa_states, 10);

    // Forward must fail CLEANLY (no kernel panic, no UB).
    let mut cache = cache;
    let err = engine
        .forward_tokens(&[1, 2, 3], &mut cache, 0, glm5_profiler::Phase::Prefill, None)
        .unwrap_err();
    assert!(
        err.contains("forward not implemented") && err.contains("qwen4"),
        "expected clean forward rejection, got: {}",
        err
    );
}
