//! Synthetic DFlash2 drafter generator for single-GPU smoke tests.
//!
//! Writes a drafter model dir matching EXACTLY what `crates/engine/src/dflash2.rs`
//! (`DFlash2Model::load`) reads:
//! - config.json: DFlash2Config with 5 draft layers, block_size 8 (K=7 drafted tokens),
//!   tap layers [5, 14, 24, 33, 42] (0-based post-layer indices into the 45-layer target),
//!   selector_rank 256 (hardcoded stride in the warp256 selector kernel), selector_top_k 16,
//!   conv_kernel_size 2 / conv_group_size 16 (D % 8 == 0 and group_size % 8 == 0 for the
//!   vec8 grouped-conv kernels; D <= 4096 for the fused conv_add_rmsnorm kernel),
//!   head_dim 128 (warp128 GQA fast path), sliding_window 2048.
//! - hidden_size / vocab_size match the synthetic target model (gen_synth_model: D=2048,
//!   vocab=8192) so the copied embed_tokens and the target lm_head logits line up.
//! - model.safetensors: every tensor the loader requests with exact names/dtypes/shapes,
//!   random BF16 weights (norm weights = 1.0), shrunk intermediate (1024) to keep it tiny.
//!
//! Usage: gen_synth_dflash2 --out <dir> [--seed 42]
use breadgin_engine::safetensors::f32_to_bf16_u16;
use serde_json::json;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::PathBuf;

const VOCAB: usize = 8192; // must match the synthetic target model
const D: usize = 2048; // hidden_size (must match the synthetic target model)
const INTER: usize = 1024; // draft MLP intermediate (shrunk; real: 12288)
const LAYERS: usize = 5; // draft layers
const H_Q: usize = 16; // num_attention_heads (16 * 128 = 2048 q rows)
const H_KV: usize = 8; // num_key_value_heads (kv_dim = 1024)
const HD: usize = 128; // head_dim (warp128 GQA fast path)
const TAPS: usize = 2; // conv_kernel_size
const GROUP: usize = 16; // conv_group_size (D/GROUP = 128 groups)
const CONV_PROJ: usize = 2 * TAPS * (D / GROUP); // 512
const SEL_RANK: usize = 256; // hardcoded stride in dflash2_selector_walk_warp256_kernel
const SEL_TOPK: usize = 16;
const TAP_LAYERS: [usize; 5] = [5, 14, 24, 33, 42];

struct XorShift(u64);
impl XorShift {
    fn next_f32(&mut self, scale: f32) -> f32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        ((x >> 32) as f32 / u32::MAX as f32 - 0.5) * 2.0 * scale
    }
}

struct Spec {
    name: String,
    shape: Vec<usize>,
}

fn bf16(name: &str, shape: &[usize]) -> Spec {
    Spec { name: name.to_string(), shape: shape.to_vec() }
}

fn build_specs() -> Vec<Spec> {
    let mut v = Vec::new();
    v.push(bf16("fc.weight", &[D, LAYERS * D])); // fc(5 taps * D -> D)
    v.push(bf16("hidden_norm.weight", &[D]));
    v.push(bf16("norm.weight", &[D]));
    v.push(bf16("candidate_selector.predecessor_codebook", &[VOCAB, SEL_RANK]));
    v.push(bf16("candidate_selector.successor_codebook", &[VOCAB, SEL_RANK]));
    v.push(bf16("candidate_selector.hidden_projection.weight", &[SEL_RANK, D]));
    for i in 0..LAYERS {
        let p = format!("layers.{}", i);
        v.push(bf16(&format!("{}.input_layernorm.weight", p), &[D]));
        v.push(bf16(&format!("{}.post_attention_layernorm.weight", p), &[D]));
        v.push(bf16(&format!("{}.attention_conv.base_kernel", p), &[2, TAPS, D]));
        v.push(bf16(&format!("{}.attention_conv.kernel_projection.weight", p), &[CONV_PROJ, D]));
        v.push(bf16(&format!("{}.self_attn.q_proj.weight", p), &[H_Q * HD, D]));
        v.push(bf16(&format!("{}.self_attn.k_proj.weight", p), &[H_KV * HD, D]));
        v.push(bf16(&format!("{}.self_attn.v_proj.weight", p), &[H_KV * HD, D]));
        v.push(bf16(&format!("{}.self_attn.q_norm.weight", p), &[HD]));
        v.push(bf16(&format!("{}.self_attn.k_norm.weight", p), &[HD]));
        v.push(bf16(&format!("{}.self_attn.o_proj.weight", p), &[D, H_Q * HD]));
        v.push(bf16(&format!("{}.mlp_conv.base_kernel", p), &[2, TAPS, D]));
        v.push(bf16(&format!("{}.mlp_conv.kernel_projection.weight", p), &[CONV_PROJ, D]));
        v.push(bf16(&format!("{}.mlp.gate_proj.weight", p), &[INTER, D]));
        v.push(bf16(&format!("{}.mlp.up_proj.weight", p), &[INTER, D]));
        v.push(bf16(&format!("{}.mlp.down_proj.weight", p), &[D, INTER]));
    }
    v
}

fn is_ones(name: &str) -> bool {
    name.ends_with("input_layernorm.weight")
        || name.ends_with("post_attention_layernorm.weight")
        || name.ends_with("q_norm.weight")
        || name.ends_with("k_norm.weight")
        || name == "hidden_norm.weight"
        || name == "norm.weight"
}

fn write_shard(path: &std::path::Path, specs: &[Spec], seed: u64) -> std::io::Result<u64> {
    let file = File::create(path)?;
    let mut w = BufWriter::with_capacity(1 << 20, file);
    let mut header = serde_json::Map::new();
    let mut off = 0usize;
    let mut sizes = Vec::with_capacity(specs.len());
    for s in specs {
        let n: usize = s.shape.iter().product();
        let bytes = n * 2; // BF16
        header.insert(
            s.name.clone(),
            json!({"dtype": "BF16", "shape": s.shape, "data_offsets": [off, off + bytes]}),
        );
        sizes.push(bytes);
        off += bytes;
    }
    header.insert(
        "__metadata__".to_string(),
        json!({"format": "synthetic-dflash2-smoke-test"}),
    );
    let hdr = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
    w.write_all(&(hdr.len() as u64).to_le_bytes())?;
    w.write_all(&hdr)?;

    let mut rng = XorShift(seed);
    let mut buf = vec![0u8; 1 << 20];
    let mut total = 8u64 + hdr.len() as u64;
    for (s, &bytes) in specs.iter().zip(sizes.iter()) {
        let mut remaining = bytes;
        while remaining > 0 {
            let chunk = buf.len().min(remaining);
            let n = chunk / 2;
            for k in 0..n {
                let val = if is_ones(&s.name) { 1.0f32 } else { rng.next_f32(0.02) };
                let bits = f32_to_bf16_u16(val).to_le_bytes();
                buf[k * 2..k * 2 + 2].copy_from_slice(&bits);
            }
            w.write_all(&buf[..chunk])?;
            remaining -= chunk;
        }
        total += bytes as u64;
    }
    w.flush()?;
    Ok(total)
}

fn main() {
    let mut out_dir = PathBuf::from("./synth-dflash2");
    let mut seed = 42u64;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--out" => out_dir = PathBuf::from(args.next().expect("--out needs a value")),
            "--seed" => seed = args.next().and_then(|s| s.parse().ok()).expect("--seed needs a number"),
            other => panic!("unknown arg: {}", other),
        }
    }
    std::fs::create_dir_all(&out_dir).expect("create out dir");

    let config = json!({
        "hidden_size": D,
        "intermediate_size": INTER,
        "num_hidden_layers": LAYERS,
        "num_attention_heads": H_Q,
        "num_key_value_heads": H_KV,
        "head_dim": HD,
        "rms_norm_eps": 1e-5,
        "sliding_window": 2048,
        "vocab_size": VOCAB,
        "dflash_config": {
            "block_size": 8,
            "conv_group_size": GROUP,
            "conv_kernel_size": TAPS,
            "mask_token_id": 1,
            "selector_rank": SEL_RANK,
            "selector_top_k": SEL_TOPK,
            "target_layer_ids": TAP_LAYERS
        }
    });
    let cfg_path = out_dir.join("config.json");
    std::fs::write(&cfg_path, serde_json::to_string_pretty(&config).unwrap()).expect("write config");
    println!("wrote {}", cfg_path.display());

    let specs = build_specs();
    let total = write_shard(&out_dir.join("model.safetensors"), &specs, seed).expect("write shard");
    println!(
        "wrote {} ({} tensors, {:.2} MiB, seed={})",
        out_dir.join("model.safetensors").display(),
        specs.len(),
        total as f64 / 1048576.0,
        seed
    );
}
