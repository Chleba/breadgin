//! Synthetic GLM-5.3-Flash model generator for single-GPU smoke tests.
//!
//! Writes a model dir with:
//! - config.json satisfying RootConfig::validate() EXACTLY (45 layers, DSA at 3,7,...,43,
//!   dense MLP for i<3, qk_rope_head_dim==0, hc_mult==4, 288 routed experts, top-8,
//!   norm_topk_prob, routed_scaling_factor 2.5) but with reduced expert/dense intermediate
//!   dims to keep the model ~6.5 GB.
//! - All attention head counts/dims kept at kernel-compatible values:
//!   num_attention_heads=64, qk_nope_head_dim=128, v_head_dim=128, kv_lora_rank=512 (hardcoded
//!   in the MLA sparse kernel), index_n_heads=32, index_head_dim=128 (hardcoded in the DSA
//!   indexer), linear_num_heads=32, linear_head_dim=128 (KDA fast path), hidden_size % 128 == 0
//!   and <= 4096 (mHC MMA path), moe_intermediate_size=128 (Marlin repack: N%16==0, K%128==0).
//! - tokenizer.json: minimal WordLevel tokenizer with vocab_size entries.
//! - model.safetensors.index.json + one shard with every tensor LayerWeights::load reads,
//!   with exact names/dtypes/shapes (routed experts as packed int4 + group-128 BF16 scales
//!   matching breadgin_repack_w4a16_marlin's expected N*K/8 int32 packed layout).
//!
//! Usage: gen_synth_model --out <dir> [--seed 42]
use breadgin_engine::safetensors::f32_to_bf16_u16;
use serde_json::json;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

const VOCAB: usize = 8192;
const D: usize = 2048; // hidden_size (%128, <=4096 for mHC MMA path)
const INTER: usize = 1024; // dense MLP intermediate
const MOE_INTER: usize = 128; // moe_intermediate_size (N%16==0, K%128==0 for Marlin)
const LAYERS: usize = 45;
const H_DSA: usize = 64; // num_attention_heads (MLA kernel supports H==64)
const QK_NOPE: usize = 128;
const V_DIM: usize = 128;
const Q_LORA: usize = 512;
const KV_LORA: usize = 512; // hardcoded 512 in breadgin_mla_sparse_attn
const H_LIN: usize = 32; // linear_num_heads
const HD_LIN: usize = 128; // linear_head_dim (K==128 fast path)
const KSZ: usize = 4; // linear_conv_kernel_dim
const IH: usize = 32; // index_n_heads (hardcoded 32)
const ID: usize = 128; // index_head_dim (hardcoded 128)
const TOPK: usize = 128; // index_topk (must be <= index_kpool for the DSA indexer)
const KPOOL: usize = 256; // index_kpool (both <= 512 kernel constraint; synth model is smoke-only)
const EXPERTS: usize = 288;
const HC_MIX: usize = 24; // (2 + hc_mult) * hc_mult = 24 for hc_mult=4

fn dsa_layer(i: usize) -> bool {
    i >= 3 && i <= 43 && (i - 3) % 4 == 0
}

struct XorShift(u64);
impl XorShift {
    fn next_u32(&mut self) -> u32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        (x >> 32) as u32
    }
    fn next_f32(&mut self, scale: f32) -> f32 {
        (self.next_u32() as f32 / u32::MAX as f32 - 0.5) * 2.0 * scale
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Dt {
    Bf16,
    F32,
    I32,
}
impl Dt {
    fn size(&self) -> usize {
        match self {
            Dt::Bf16 => 2,
            Dt::F32 => 4,
            Dt::I32 => 4,
        }
    }
    fn name(&self) -> &'static str {
        match self {
            Dt::Bf16 => "BF16",
            Dt::F32 => "F32",
            Dt::I32 => "I32",
        }
    }
}

struct Spec {
    name: String,
    dtype: Dt,
    shape: Vec<usize>,
}

fn bf16(name: &str, shape: &[usize]) -> Spec {
    Spec { name: name.to_string(), dtype: Dt::Bf16, shape: shape.to_vec() }
}
fn f32t(name: &str, shape: &[usize]) -> Spec {
    Spec { name: name.to_string(), dtype: Dt::F32, shape: shape.to_vec() }
}
fn i32t(name: &str, shape: &[usize]) -> Spec {
    Spec { name: name.to_string(), dtype: Dt::I32, shape: shape.to_vec() }
}

fn build_specs() -> Vec<Spec> {
    let mut v = Vec::new();
    v.push(bf16("model.language_model.embed_tokens.weight", &[VOCAB, D]));
    v.push(bf16("model.language_model.norm.weight", &[D]));
    v.push(bf16("lm_head.weight", &[VOCAB, D]));
    let qkv = H_LIN * HD_LIN;
    for i in 0..LAYERS {
        let lp = format!("model.language_model.layers.{}", i);
        let ap = format!("{}.self_attn", lp);
        let mp = format!("{}.mlp", lp);
        v.push(bf16(&format!("{}.hc_attn_fn", lp), &[HC_MIX, 4 * D]));
        v.push(f32t(&format!("{}.hc_attn_base", lp), &[HC_MIX]));
        v.push(f32t(&format!("{}.hc_attn_scale", lp), &[3]));
        v.push(bf16(&format!("{}.hc_ffn_fn", lp), &[HC_MIX, 4 * D]));
        v.push(f32t(&format!("{}.hc_ffn_base", lp), &[HC_MIX]));
        v.push(f32t(&format!("{}.hc_ffn_scale", lp), &[3]));
        v.push(bf16(&format!("{}.input_layernorm.weight", lp), &[D]));
        v.push(bf16(&format!("{}.post_attention_layernorm.weight", lp), &[D]));
        if dsa_layer(i) {
            v.push(bf16(&format!("{}.q_a_proj.weight", ap), &[Q_LORA, D]));
            v.push(bf16(&format!("{}.kv_a_proj_with_mqa.weight", ap), &[KV_LORA, D]));
            v.push(bf16(&format!("{}.indexer.wk.weight", ap), &[ID, D]));
            v.push(bf16(&format!("{}.indexer.index_kpool_compress_gate", ap), &[ID, D]));
            v.push(bf16(&format!("{}.indexer.weights_proj.weight", ap), &[IH, D]));
            v.push(bf16(&format!("{}.q_b_proj.weight", ap), &[H_DSA * QK_NOPE, Q_LORA]));
            v.push(bf16(&format!("{}.indexer.wq_b.weight", ap), &[IH * ID, Q_LORA]));
            v.push(bf16(&format!("{}.q_a_layernorm.weight", ap), &[Q_LORA]));
            v.push(bf16(&format!("{}.kv_a_layernorm.weight", ap), &[KV_LORA]));
            v.push(bf16(&format!("{}.kv_b_proj.weight", ap), &[H_DSA * (QK_NOPE + V_DIM), KV_LORA]));
            v.push(bf16(&format!("{}.o_proj.weight", ap), &[D, H_DSA * V_DIM]));
            v.push(bf16(&format!("{}.indexer.k_norm.weight", ap), &[ID]));
            v.push(bf16(&format!("{}.indexer.k_norm.bias", ap), &[ID]));
            v.push(bf16(&format!("{}.indexer.index_kpool_compress_ape", ap), &[KPOOL, ID]));
        } else {
            v.push(bf16(&format!("{}.q_proj.weight", ap), &[qkv, D]));
            v.push(bf16(&format!("{}.k_proj.weight", ap), &[qkv, D]));
            v.push(bf16(&format!("{}.v_proj.weight", ap), &[qkv, D]));
            v.push(bf16(&format!("{}.q_conv1d.weight", ap), &[qkv, KSZ]));
            v.push(bf16(&format!("{}.k_conv1d.weight", ap), &[qkv, KSZ]));
            v.push(bf16(&format!("{}.v_conv1d.weight", ap), &[qkv, KSZ]));
            v.push(bf16(&format!("{}.f_a_proj.weight", ap), &[HD_LIN, D]));
            v.push(bf16(&format!("{}.g_a_proj.weight", ap), &[HD_LIN, D]));
            v.push(bf16(&format!("{}.b_proj.weight", ap), &[H_LIN, D]));
            v.push(bf16(&format!("{}.f_b_proj.weight", ap), &[qkv, HD_LIN]));
            v.push(f32t(&format!("{}.dt_bias", ap), &[qkv]));
            v.push(f32t(&format!("{}.A_log", ap), &[H_LIN]));
            v.push(bf16(&format!("{}.g_b_proj.weight", ap), &[qkv, HD_LIN]));
            v.push(bf16(&format!("{}.o_norm.weight", ap), &[qkv]));
            v.push(bf16(&format!("{}.o_proj.weight", ap), &[D, qkv]));
        }
        if i < 3 {
            v.push(bf16(&format!("{}.gate_proj.weight", mp), &[INTER, D]));
            v.push(bf16(&format!("{}.up_proj.weight", mp), &[INTER, D]));
            v.push(bf16(&format!("{}.down_proj.weight", mp), &[D, INTER]));
        } else {
            v.push(bf16(&format!("{}.gate.weight", mp), &[EXPERTS, D]));
            v.push(f32t(&format!("{}.gate.e_score_correction_bias", mp), &[EXPERTS]));
            v.push(bf16(&format!("{}.shared_experts.gate_proj.weight", mp), &[MOE_INTER, D]));
            v.push(bf16(&format!("{}.shared_experts.up_proj.weight", mp), &[MOE_INTER, D]));
            v.push(bf16(&format!("{}.shared_experts.down_proj.weight", mp), &[D, MOE_INTER]));
            for e in 0..EXPERTS {
                let ep = format!("{}.experts.{}", mp, e);
                // Packed int4: N*K/8 int32 values (8 nibbles per i32); scales: [N, K/128] BF16
                v.push(i32t(&format!("{}.gate_proj.weight_packed", ep), &[MOE_INTER, D / 8]));
                v.push(bf16(&format!("{}.gate_proj.weight_scale", ep), &[MOE_INTER, D / 128]));
                v.push(i32t(&format!("{}.up_proj.weight_packed", ep), &[MOE_INTER, D / 8]));
                v.push(bf16(&format!("{}.up_proj.weight_scale", ep), &[MOE_INTER, D / 128]));
                v.push(i32t(&format!("{}.down_proj.weight_packed", ep), &[D, MOE_INTER / 8]));
                v.push(bf16(&format!("{}.down_proj.weight_scale", ep), &[D, MOE_INTER / 128]));
            }
        }
    }
    v
}

fn is_ones(name: &str) -> bool {
    name.ends_with("input_layernorm.weight")
        || name.ends_with("post_attention_layernorm.weight")
        || name.ends_with("o_norm.weight")
        || name.ends_with("q_a_layernorm.weight")
        || name.ends_with("kv_a_layernorm.weight")
        || name.ends_with("k_norm.weight")
        || name == "model.language_model.norm.weight"
}

/// Fill `out` (a contiguous chunk of the tensor's bytes) deterministically.
fn fill(spec: &Spec, out: &mut [u8], rng: &mut XorShift) {
    let esz = spec.dtype.size();
    let n = out.len() / esz;
    match spec.dtype {
        Dt::I32 => {
            // Random nibbles in [0,16) packed 8-per-i32 (decoded as nibble-8 by Marlin).
            for k in 0..n {
                out[k * 4..k * 4 + 4].copy_from_slice(&rng.next_u32().to_le_bytes());
            }
        }
        Dt::F32 => {
            let name = &spec.name;
            for k in 0..n {
                let val = if name.ends_with(".A_log") {
                    0.0f32 // exp(A_log)=1
                } else if name.ends_with("_base") {
                    0.0f32
                } else if name.ends_with("_scale") {
                    1.0f32
                } else if name.ends_with("e_score_correction_bias") {
                    rng.next_f32(0.001)
                } else {
                    rng.next_f32(0.01) // dt_bias
                };
                out[k * 4..k * 4 + 4].copy_from_slice(&val.to_le_bytes());
            }
        }
        Dt::Bf16 => {
            let name = &spec.name;
            for k in 0..n {
                let val = if is_ones(name) {
                    1.0f32
                } else if name.ends_with("weight_scale") {
                    0.01f32
                } else {
                    rng.next_f32(0.02)
                };
                let bits = f32_to_bf16_u16(val).to_le_bytes();
                out[k * 2..k * 2 + 2].copy_from_slice(&bits);
            }
        }
    }
}

fn write_shard(path: &Path, specs: &[Spec]) -> std::io::Result<u64> {
    let file = File::create(path)?;
    let mut w = BufWriter::with_capacity(1 << 20, file);
    // Compute offsets
    let mut header = serde_json::Map::new();
    let mut off = 0usize;
    let mut offsets = Vec::with_capacity(specs.len());
    for s in specs {
        let n: usize = s.shape.iter().product();
        let bytes = n * s.dtype.size();
        header.insert(
            s.name.clone(),
            json!({"dtype": s.dtype.name(), "shape": s.shape, "data_offsets": [off, off + bytes]}),
        );
        offsets.push(bytes);
        off += bytes;
    }
    header.insert(
        "__metadata__".to_string(),
        json!({"format": "synthetic-smoke-test"}),
    );
    let hdr = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
    w.write_all(&(hdr.len() as u64).to_le_bytes())?;
    w.write_all(&hdr)?;

    let mut rng = XorShift(0x9E3779B97F4A7C15);
    let mut buf = vec![0u8; 1 << 22];
    let mut total = 8u64 + hdr.len() as u64;
    for (s, &bytes) in specs.iter().zip(offsets.iter()) {
        let mut remaining = bytes;
        while remaining > 0 {
            let chunk = buf.len().min(remaining);
            fill(s, &mut buf[..chunk], &mut rng);
            w.write_all(&buf[..chunk])?;
            remaining -= chunk;
        }
        total += bytes as u64;
    }
    w.flush()?;
    Ok(total)
}

fn write_tokenizer(path: &Path) -> std::io::Result<()> {
    let mut vocab = serde_json::Map::new();
    vocab.insert("<unk>".to_string(), json!(0));
    vocab.insert("<s>".to_string(), json!(1));
    vocab.insert("</s>".to_string(), json!(2));
    for i in 3..VOCAB {
        vocab.insert(format!("tok{}", i), json!(i));
    }
    let tok = json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [],
        "normalizer": null,
        "pre_tokenizer": {"type": "Whitespace"},
        "post_processor": null,
        "decoder": null,
        "model": {
            "type": "WordLevel",
            "vocab": vocab,
            "unk_token": "<unk>"
        }
    });
    let mut f = BufWriter::new(File::create(path)?);
    serde_json::to_writer(&mut f, &tok)?;
    f.flush()
}

fn main() {
    let mut out_dir = PathBuf::from("./synth-model");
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

    let layer_types: Vec<String> = (0..LAYERS)
        .map(|i| if dsa_layer(i) { "deepseek_sparse_attention" } else { "linear_attention" }.to_string())
        .collect();
    let mlp_layer_types: Vec<String> = (0..LAYERS)
        .map(|i| if i < 3 { "dense" } else { "sparse" }.to_string())
        .collect();

    let config = json!({
        "architectures": ["Glm5ForCausalLM"],
        "model_type": "glm5",
        "text_config": {
            "vocab_size": VOCAB,
            "hidden_size": D,
            "intermediate_size": INTER,
            "moe_intermediate_size": MOE_INTER,
            "num_hidden_layers": LAYERS,
            "num_attention_heads": H_DSA,
            "num_key_value_heads": H_DSA,
            "q_lora_rank": Q_LORA,
            "kv_lora_rank": KV_LORA,
            "qk_nope_head_dim": QK_NOPE,
            "qk_rope_head_dim": 0,
            "qk_head_dim": QK_NOPE,
            "v_head_dim": V_DIM,
            "linear_num_heads": H_LIN,
            "linear_head_dim": HD_LIN,
            "linear_conv_kernel_dim": KSZ,
            "linear_lower_bound": 0.01,
            "index_n_heads": IH,
            "index_head_dim": ID,
            "index_topk": TOPK,
            "index_kpool": KPOOL,
            "index_kpool_always_select_tail": true,
            "hc_mult": 4,
            "hc_sinkhorn_iters": 2,
            "hc_eps": 1e-6,
            "rms_norm_eps": 1e-5,
            "swiglu_limit": 10.0,
            "n_routed_experts": EXPERTS,
            "num_experts_per_tok": 8,
            "n_shared_experts": 1,
            "norm_topk_prob": true,
            "routed_scaling_factor": 2.5,
            "layer_types": layer_types,
            "mlp_layer_types": mlp_layer_types,
            "eos_token_id": [2],
            "pad_token_id": 0
        },
        "vision_config": null,
        "quantization_config": null
    });
    let cfg_path = out_dir.join("config.json");
    std::fs::write(&cfg_path, serde_json::to_string_pretty(&config).unwrap()).expect("write config");
    println!("wrote {}", cfg_path.display());

    write_tokenizer(&out_dir.join("tokenizer.json")).expect("write tokenizer");
    println!("wrote tokenizer.json (vocab={})", VOCAB);

    let specs = build_specs();
    let shard_name = "model-00001-of-00001.safetensors";
    let total = write_shard(&out_dir.join(shard_name), &specs).expect("write shard");
    let mut weight_map = serde_json::Map::new();
    for s in &specs {
        weight_map.insert(s.name.clone(), json!(shard_name));
    }
    let index = json!({
        "metadata": {"total_size": total},
        "weight_map": weight_map
    });
    std::fs::write(
        out_dir.join("model.safetensors.index.json"),
        serde_json::to_string_pretty(&index).unwrap(),
    )
    .expect("write index");
    println!(
        "wrote {} ({} tensors, {:.2} GiB, seed={})",
        out_dir.join(shard_name).display(),
        specs.len(),
        total as f64 / 1073741824.0,
        seed
    );
}
