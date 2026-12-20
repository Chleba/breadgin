//! Qwen4 layer-trace bisect: name the FIRST layer whose post-layer hidden
//! stream diverges between an s=1 chain pass and an s=2 block pass started
//! from the SAME restored state (row-exactness of the spec verify body).
//!
//! Uses BREADGIN_Q4_TRACE_LAYERS=0..39 (qwen4-only aux-tap tooling in model.rs):
//! each tapped layer L writes its post-layer HC-head mean [s, hidden] bf16
//! into st.scratch.aux_slots[slot_of(L)]. We snapshot ALL slots after each
//! pass and compare per (layer, sequence row).
//!
//! Run: cargo test --release -p breadgin-engine --test qwen4_layer_trace -- --nocapture

use breadgin_engine::model::BreadginEngine;
use breadgin_engine::qwen4_forward::{
    qwen4_build_spec_snap, qwen4_capture_spec_snap, qwen4_restore_spec_snap,
};
use breadgin_kernels::set_device;
use breadgin_profiler::Phase;
use std::path::Path;
use std::sync::Mutex;

/// Both tests in this binary load the full real checkpoint (~22 GiB VRAM) on
/// GPU 0. Run in parallel they exceed a 32 GiB card and one randomly dies with
/// CUDA OOM. Serialize them: only one engine may be resident at a time.
static VRAM_MUTEX: Mutex<()> = Mutex::new(());

fn repo_root() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// Snapshot the first `n_slots` aux tap slots, each truncated to `rows` rows.
fn snapshot_taps(engine: &BreadginEngine, n_slots: usize, rows: usize, d: usize) -> Vec<Vec<u8>> {
    engine.stages[0].scratch.aux_slots[..n_slots]
        .iter()
        .map(|b| {
            let mut v = vec![0u8; rows * d * 2];
            b.copy_to_host(&mut v).unwrap();
            v
        })
        .collect()
}

fn row_hash(buf: &[u8], row: usize, d: usize) -> u64 {
    buf[row * d * 2..(row + 1) * d * 2]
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
    let _gpu = VRAM_MUTEX.lock().unwrap();
    let dir = repo_root().join("models/Qwen4-35B-A3B-GPTQ-Int4");
    if !dir.exists() {
        eprintln!("skipping: real checkpoint not present");
        return;
    }
    let n_layers = 40usize;
    std::env::set_var(
        "BREADGIN_Q4_TRACE_LAYERS",
        (0..n_layers).map(|i| i.to_string()).collect::<Vec<_>>().join(","),
    );
    // The intra-trace test in this same binary sets BREADGIN_Q4_TRACE_INTRA (env
    // persists in-process); it changes aux-slot sizing/tap semantics and would
    // corrupt this test's per-layer tap layout.
    std::env::remove_var("BREADGIN_Q4_TRACE_INTRA");
    set_device(0).unwrap();
    let engine = BreadginEngine::load_1gpu_with_options(&dir, None, false, 2048, 4096)
        .expect("real model must load");
    let tc = &engine.config.text_config;
    let d = tc.hidden_size;
    assert_eq!(tc.num_hidden_layers, n_layers);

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
    let chain0 = snapshot_taps(&engine, n_layers, 1, d);
    // Chain pass 2: token B alone at s=1.
    engine.forward_tokens(&[tok_b], &mut cache, 2, Phase::Decode, None).unwrap();
    let chain1 = snapshot_taps(&engine, n_layers, 1, d);
    eprintln!("tok_b={tok_b}");

    // Restore, then ONE block pass [A, B] at s=2 from the same state.
    qwen4_restore_spec_snap(&engine.stages[0], &mut cache.stage_states[0], &snap).unwrap();
    cache.seq_len = p0;
    engine.forward_tokens(&[tok_a, tok_b], &mut cache, 3, Phase::Decode, None).unwrap();
    let block = snapshot_taps(&engine, n_layers, 2, d);

    let mut div0 = None;
    let mut div1 = None;
    for li in 0..n_layers {
        let h_c0 = row_hash(&chain0[li], 0, d);
        let h_b0 = row_hash(&block[li], 0, d);
        let h_c1 = row_hash(&chain1[li], 0, d);
        let h_b1 = row_hash(&block[li], 1, d);
        if h_c0 != h_b0 && div0.is_none() { div0 = Some(li); }
        if h_c1 != h_b1 && div1.is_none() { div1 = Some(li); }
        let m0 = if h_c0 == h_b0 { "==" } else { "!=" };
        let m1 = if h_c1 == h_b1 { "==" } else { "!=" };
        eprintln!("layer {li:2}: chain0 {h_c0:016x} {m0} block0 {h_b0:016x} | chain1 {h_c1:016x} {m1} block1 {h_b1:016x}");
    }
    eprintln!("row0 (tok A): first diverging layer = {:?}", div0.map(|l| l.to_string()).as_deref().unwrap_or("NONE (row-exact)"));
    eprintln!("row1 (tok B): first diverging layer = {:?}", div1.map(|l| l.to_string()).as_deref().unwrap_or("NONE (row-exact)"));
    // The test PASSES as long as it produces the trace (it's a measurement tool);
    // a hard assert here would hide the printout on failure.
    assert!(div0.is_none() && div1.is_none(), "body is NOT row-exact: row0 diverged at layer {:?}, row1 at {:?}", div0, div1);
}

// ---- Intra-layer bisect: localize a layer's row divergence to ONE
// sub-step. BREADGIN_Q4_TRACE_LAYERS="L" + BREADGIN_Q4_TRACE_INTRA=1 gives 7 raw
// taps per pass (BREADGIN_Q4_INTRA_LAYER selects L, default 1):
//   0: post-PLE streams_a [s, 8192]
//   1: post-attn-HC hc_mixed [s, 2048]
//   2: post-attention sublayer_out [s, 2048]
//   3: post-attn-inject streams_a [s, 8192]
//   4: post-ffn-HC hc_mixed [s, 2048]
//   5: post-MoE sublayer_out [s, 2048]
//   6: post-ffn-inject streams_a [s, 8192]  (final raw tap)
// Chain pass 2 (B alone, s=1) row 0 vs block pass ([A,B], s=2) row 1.
#[test]
fn qwen4_layer1_intra_trace() {
    let _gpu = VRAM_MUTEX.lock().unwrap();
    let dir = repo_root().join("models/Qwen4-35B-A3B-GPTQ-Int4");
    if !dir.exists() {
        eprintln!("skipping: real checkpoint not present");
        return;
    }
    let intra_layer: usize = std::env::var("BREADGIN_Q4_INTRA_LAYER").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
    std::env::set_var("BREADGIN_Q4_TRACE_LAYERS", intra_layer.to_string());
    std::env::set_var("BREADGIN_Q4_TRACE_INTRA", "1");
    set_device(0).unwrap();
    let engine = BreadginEngine::load_1gpu_with_options(&dir, None, false, 2048, 4096)
        .expect("real model must load");
    let tc = &engine.config.text_config;
    let d = tc.hidden_size;
    let hcd = tc.hc_mult * d;

    let widths = [hcd, d, d, hcd, d, d, hcd];
    let names = [
        "post-PLE", "post-attn-HC", "post-attention", "post-attn-inject",
        "post-ffn-HC", "post-MoE", "post-ffn-inject",
    ];
    let snap_n = |rows: usize| -> Vec<Vec<u8>> {
        engine.stages[0].scratch.aux_slots[..7]
            .iter()
            .zip(widths)
            .map(|(b, w)| {
                let mut v = vec![0u8; rows * w * 2];
                b.copy_to_host(&mut v).unwrap();
                v
            })
            .collect()
    };
    let bf16 = |b: &[u8]| -> f32 { f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16) };

    let prompt: Vec<i32> = vec![9707, 11, 1879, 11, 7563, 11, 311, 1510, 11, 4321, 13, 1596, 364, 1101, 4991, 13];
    let mut cache = engine.alloc_seq_cache(2048).unwrap();
    let logits = engine.forward_tokens(&prompt, &mut cache, 0, Phase::Prefill, None).unwrap();
    let p0 = cache.seq_len;
    let tok_a = argmax(&logits);
    let mut snap = qwen4_build_spec_snap(&engine.stages[0], tc).unwrap();
    qwen4_capture_spec_snap(&engine.stages[0], &mut cache.stage_states[0], &mut snap).unwrap();

    // Chain pass 1: A alone.
    let logits1 = engine.forward_tokens(&[tok_a], &mut cache, 1, Phase::Decode, None).unwrap();
    let tok_b = argmax(&logits1);
    let chain1_taps = snap_n(1);
    // Chain pass 2: B alone.
    engine.forward_tokens(&[tok_b], &mut cache, 2, Phase::Decode, None).unwrap();
    let chain2_taps = snap_n(1);

    // Block pass: [A, B] from the same restored state.
    qwen4_restore_spec_snap(&engine.stages[0], &mut cache.stage_states[0], &snap).unwrap();
    cache.seq_len = p0;
    engine.forward_tokens(&[tok_a, tok_b], &mut cache, 3, Phase::Decode, None).unwrap();
    let block_taps = snap_n(2);

    let mut first_div = None;
    for i in 0..7 {
        let w = widths[i];
        let c1 = &chain1_taps[i][..w * 2];
        let c2 = &chain2_taps[i][..w * 2];
        let b0 = &block_taps[i][..w * 2];
        let b1 = &block_taps[i][w * 2..2 * w * 2];
        let row0_ok = c1 == b0;
        let row1_ok = c2 == b1;
        let mut ndiff = 0usize;
        let mut maxd = 0f32;
        let mut first_at = None;
        for (j, (cc, bb)) in c2.chunks_exact(2).zip(b1.chunks_exact(2)).enumerate() {
            if cc != bb {
                ndiff += 1;
                let dv = (bf16(cc) - bf16(bb)).abs();
                if dv > maxd { maxd = dv; }
                if first_at.is_none() { first_at = Some(j); }
            }
        }
        eprintln!("slot {i} ({}): row0(A) {} row1(B) {} ndiff={ndiff} max_abs={maxd:.3e} first_at={first_at:?}",
            names[i], if row0_ok { "==" } else { "!=" }, if row1_ok { "==" } else { "!=" });
        if !row1_ok && first_div.is_none() { first_div = Some(i); }
    }
    eprintln!("first diverging sub-step for row 1 (tok B): {:?}", first_div.map(|i| names[i]).unwrap_or("NONE"));
    // Measurement tool: report, don't assert.
}
