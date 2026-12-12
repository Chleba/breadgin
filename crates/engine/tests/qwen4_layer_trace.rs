//! Qwen4 layer-trace bisect: name the FIRST layer whose post-layer hidden
//! stream diverges between an s=1 chain pass and an s=2 block pass started
//! from the SAME restored state (row-exactness of the spec verify body).
//!
//! Uses GLM5_Q4_TRACE_LAYERS=0..39 (qwen4-only aux-tap tooling in model.rs):
//! each tapped layer's post-layer HC-head mean [s, hidden] bf16 lands in
//! st.scratch.aux_slots[i]. Row 0 of the block pass (token A at position P)
//! must bitwise-match the chain pass's token-A row at every layer; likewise
//! row 1 (token B at position P+1) vs the chain's second pass.
//!
//! Run: cargo test --release -p glm5-engine --test qwen4_layer_trace -- --nocapture

use glm5_engine::model::Glm5Engine;
use glm5_engine::qwen4_forward::{
    qwen4_build_spec_snap, qwen4_capture_spec_snap, qwen4_restore_spec_snap,
};
use glm5_kernels::set_device;
use glm5_profiler::Phase;
use std::path::Path;

fn repo_root() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn tap_row_hash(engine: &Glm5Engine, row: usize, d: usize) -> u64 {
    let slot = &engine.stages[0].scratch.aux_slots[row];
    let mut head = vec![0u8; (row + 1) * d * 2];
    slot.copy_to_host(&mut head).unwrap();
    head[row * d * 2..(row + 1) * d * 2]
        .chunks_exact(8)
        .map(|c| u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
        .fold(0xcbf29ce484222325, |h, v| (h ^ v).wrapping_mul(0x100000001b3))
}

fn argmax(v: &[f32]) -> i32 {
    let mut best = 0usize;
    for (i, x) in v.iter().enumerate() {
        if *x > v[best] { best = i; }
    }
    best as i32
}

#[test]
fn qwen4_layer_trace_chain_vs_block() {
    let dir = repo_root().join("models/Qwen4-35B-A3B-GPTQ-Int4");
    if !dir.exists() {
        eprintln!("skipping: real checkpoint not present");
        return;
    }
    std::env::set_var(
        "GLM5_Q4_TRACE_LAYERS",
        (0..40).map(|i| i.to_string()).collect::<Vec<_>>().join(","),
    );
    set_device(0).unwrap();
    let engine = Glm5Engine::load_1gpu_with_options(&dir, None, false, 2048, 4096)
        .expect("real model must load");
    let tc = &engine.config.text_config;
    let d = tc.hidden_size;
    let n_layers = tc.num_hidden_layers;
    assert_eq!(n_layers, 40);

    let prompt: Vec<i32> = vec![9707, 11, 1879, 11, 7563, 11, 311, 1510, 11, 4321, 13, 1596, 364, 1101, 4991, 13];
    let mut cache = engine.alloc_seq_cache(2048).unwrap();
    let logits = engine.forward_tokens(&prompt, &mut cache, 0, Phase::Prefill, None).unwrap();
    let p0 = cache.seq_len;
    let tok_a = argmax(&logits);
    eprintln!("prefill past_len={p0} tok_a={tok_a}");

    // Snapshot the pre-chain sequential state.
    let mut snap = qwen4_build_spec_snap(&engine.stages[0], tc).unwrap();
    qwen4_capture_spec_snap(&engine.stages[0], &mut cache.stage_states[0], &mut snap).unwrap();

    // Chain pass 1: token A alone at s=1.
    let logits1 = engine.forward_tokens(&[tok_a], &mut cache, 1, Phase::Decode, None).unwrap();
    let tok_b = argmax(&logits1);
    let h_chain0: Vec<u64> = (0..n_layers).map(|i| tap_row_hash(&engine, 0, d)).collect();
    // Chain pass 2: token B alone at s=1.
    engine.forward_tokens(&[tok_b], &mut cache, 2, Phase::Decode, None).unwrap();
    let h_chain1: Vec<u64> = (0..n_layers).map(|i| tap_row_hash(&engine, 0, d)).collect();
    eprintln!("tok_b={tok_b}");

    // Restore, then ONE block pass [A, B] at s=2 from the same state.
    qwen4_restore_spec_snap(&engine.stages[0], &mut cache.stage_states[0], &snap).unwrap();
    cache.seq_len = p0;
    engine.forward_tokens(&[tok_a, tok_b], &mut cache, 3, Phase::Decode, None).unwrap();
    let h_block0: Vec<u64> = (0..n_layers).map(|i| tap_row_hash(&engine, 0, d)).collect();
    let h_block1: Vec<u64> = (0..n_layers).map(|i| tap_row_hash(&engine, 1, d)).collect();

    let mut div0 = None;
    let mut div1 = None;
    for (li, _) in h_chain0.iter().enumerate() {
        if h_chain0[li] != h_block0[li] && div0.is_none() { div0 = Some(li); }
        if h_chain1[li] != h_block1[li] && div1.is_none() { div1 = Some(li); }
    }
    eprintln!("row0 (tok A): first diverging layer = {:?}", div0.map(|l| l.to_string()).as_deref().unwrap_or("NONE (row-exact)"));
    eprintln!("row1 (tok B): first diverging layer = {:?}", div1.map(|l| l.to_string()).as_deref().unwrap_or("NONE (row-exact)"));
    for li in 0..n_layers {
        let m0 = if h_chain0[li] == h_block0[li] { "==" } else { "!=" };
        let m1 = if h_chain1[li] == h_block1[li] { "==" } else { "!=" };
        eprintln!("layer {li:2}: chain0 {:016x} {m0} block0 {:016x} | chain1 {:016x} {m1} block1 {:016x}",
            h_chain0[li], h_block0[li], h_chain1[li], h_block1[li]);
    }
    // The test PASSES as long as it produces the trace (it's a measurement tool);
    // a hard assert here would hide the printout on failure.
    assert!(div0.is_none() && div1.is_none(), "body is NOT row-exact: row0 diverged at layer {:?}, row1 at {:?}", div0, div1);
}
