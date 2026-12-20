//! Synthetic Qwen4-35B-A3B model generator for single-GPU load smoke tests.
//!
//! Mirrors the REAL tensor layout/names/dtypes of
//! asf0/Qwen4-35B-A3B-GPTQ-Int4 (see notes/qwen4/) but shrunk where safe:
//! - vocab 8192 (real 248320) + WordLevel tokenizer.json
//! - ngram table 65536 total rows x 128 (head_dim_per_ngram, real) FP8 E4M3 in
//!   128 shards of [512, 128] — REAL shard geometry ([rows, 128], NOT [rows, 2048];
//!   see notes/qwen4/PLE_LAYOUT.md), plus weight_scale BF16 [1] and the
//!   [16]-entry ngram_heads_offsets / ngram_heads_vocab_sizes buffers
//! - hidden 2048, 40 layers, 3+1 linear/full pattern, hc_count 4, hc_lowrank 256,
//!   conv kernel 4: REAL
//! - attention dims REAL: GDN 16 qk / 32 v heads x 128, QSA 16 Q / 2 KV heads x 256,
//!   indexer 4+1 heads x 128
//! - 256 routed experts + 1 shared expert; moe_intermediate_size 512 by default
//!   (real; satisfies Marlin N%16==0 / K%128==0). `--moe-inter` can shrink it to
//!   128/256/384 for faster test regeneration (all satisfy the Marlin constraints).
//! - fused-per-expert W4 layout EXACTLY like the real checkpoint: per-expert
//!   gate/up/down weight_packed I32 [N, K/8] + weight_scale BF16 [N, K/128] +
//!   weight_shape I64 [2]. (The real checkpoint is per-expert, NOT fused
//!   gate_up — verified against model.safetensors.index.json.)
//! - No mtp.*, no vision tensors (both deferred).
//!
//! Usage: gen_synth_qwen4 --out <dir> [--seed 42] [--moe-inter 512]
#![recursion_limit = "512"]
use breadgin_engine::safetensors::f32_to_bf16_u16;
use serde_json::json;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

const VOCAB: usize = 8192;
const D: usize = 2048; // hidden_size (real)
const LAYERS: usize = 40; // real
const EXPERTS: usize = 256; // real
const SHARED_INTER: usize = 512; // shared_expert_intermediate_size (real)
const HC: usize = 4; // hc_count (real)
const HC_LOW: usize = 256; // hc_lowrank (real)
const HC_DIM: usize = HC * D; // 8192 hyper-connection working dim
const QK_HEADS: usize = 16; // linear_num_key_heads
const V_HEADS: usize = 32; // linear_num_value_heads
const HD: usize = 128; // linear key/value head dim
const GDN_QKV: usize = (2 * QK_HEADS + V_HEADS) * HD; // 8192
const QSA_HEADS: usize = 16;
const QSA_KV_HEADS: usize = 2;
const QSA_HD: usize = 256;
const IDX_H: usize = 4; // indexer_n_heads
const IDX_KV_H: usize = 1; // indexer_kv_heads (shared key head)
const IDX_HD: usize = 128; // indexer_head_dim
const IDX_QK: usize = (IDX_H + IDX_KV_H) * IDX_HD; // 640
const KSZ: usize = 4; // conv kernel
const NGRAM_ROWS: usize = 65536; // synth ngram table rows (real padded 160,003,584)
const NGRAM_SHARDS: usize = 128; // split_ngram_parts (real)
const PLE_HEAD_DIM: usize = 128; // head_dim_per_ngram = ple_embed_dim/ngram_heads = 2048/16 (real)

fn gdn_layer(i: usize) -> bool {
    // 10x [linear_attention x3, full_attention x1]
    (i + 1) % 4 != 0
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
    I32,
    I64,
    F8,
}
impl Dt {
    fn size(&self) -> usize {
        match self {
            Dt::Bf16 => 2,
            Dt::I32 => 4,
            Dt::I64 => 8,
            Dt::F8 => 1,
        }
    }
    fn name(&self) -> &'static str {
        match self {
            Dt::Bf16 => "BF16",
            Dt::I32 => "I32",
            Dt::I64 => "I64",
            Dt::F8 => "F8_E4M3",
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
fn i32t(name: &str, shape: &[usize]) -> Spec {
    Spec { name: name.to_string(), dtype: Dt::I32, shape: shape.to_vec() }
}
fn i64t(name: &str, shape: &[usize]) -> Spec {
    Spec { name: name.to_string(), dtype: Dt::I64, shape: shape.to_vec() }
}
fn f8(name: &str, shape: &[usize]) -> Spec {
    Spec { name: name.to_string(), dtype: Dt::F8, shape: shape.to_vec() }
}

fn build_specs(moe_inter: usize) -> Vec<Spec> {
    let mut v = Vec::new();
    // Top-level tensor set EXACTLY as in the real checkpoint (non-layer,
    // non-visual, non-mtp): embed_tokens, lm_head, hyper_connection_mixer.{
    // hc_norm, input_mix_weight_down, input_mix_weight_up }. There is NO
    // model.language_model.norm.weight in the real checkpoint.
    v.push(bf16("model.language_model.embed_tokens.weight", &[VOCAB, D]));
    v.push(bf16("lm_head.weight", &[VOCAB, D]));
    v.push(bf16("model.language_model.hyper_connection_mixer.hc_norm.weight", &[HC_DIM]));
    v.push(bf16("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight", &[HC_LOW, HC_DIM]));
    v.push(bf16("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight", &[HC_DIM, HC_LOW]));

    for i in 0..LAYERS {
        let lp = format!("model.language_model.layers.{}", i);
        // Per-layer hyper-connection blocks (attn + ffn), with block_inject.
        for p in ["attn_hyper_connection", "mlp_hyper_connection"] {
            let hp = format!("{}.{}", lp, p);
            v.push(bf16(&format!("{}.block_inject_weight.weight", hp), &[HC, HC_DIM]));
            v.push(bf16(&format!("{}.hc_norm.weight", hp), &[HC_DIM]));
            v.push(bf16(&format!("{}.input_mix_weight_down.weight", hp), &[HC_LOW, HC_DIM]));
            v.push(bf16(&format!("{}.input_mix_weight_up.weight", hp), &[HC_DIM, HC_LOW]));
        }
        if gdn_layer(i) {
            let ap = format!("{}.linear_attn", lp);
            v.push(bf16(&format!("{}.in_proj_qkv.weight", ap), &[GDN_QKV, D]));
            v.push(bf16(&format!("{}.in_proj_a.weight", ap), &[V_HEADS, D]));
            v.push(bf16(&format!("{}.in_proj_b.weight", ap), &[V_HEADS, D]));
            v.push(bf16(&format!("{}.in_proj_z.weight", ap), &[V_HEADS * HD, D]));
            v.push(bf16(&format!("{}.conv1d.weight", ap), &[GDN_QKV, 1, KSZ]));
            v.push(bf16(&format!("{}.norm.weight", ap), &[HD]));
            v.push(bf16(&format!("{}.out_proj.weight", ap), &[D, V_HEADS * HD]));
            v.push(bf16(&format!("{}.A_log", ap), &[V_HEADS]));
            v.push(bf16(&format!("{}.dt_bias", ap), &[V_HEADS]));
        } else {
            let ap = format!("{}.self_attn", lp);
            v.push(bf16(&format!("{}.q_proj.weight", ap), &[2 * QSA_HEADS * QSA_HD, D]));
            v.push(bf16(&format!("{}.k_proj.weight", ap), &[QSA_KV_HEADS * QSA_HD, D]));
            v.push(bf16(&format!("{}.v_proj.weight", ap), &[QSA_KV_HEADS * QSA_HD, D]));
            v.push(bf16(&format!("{}.o_proj.weight", ap), &[D, QSA_HEADS * QSA_HD]));
            v.push(bf16(&format!("{}.q_norm.weight", ap), &[QSA_HD]));
            v.push(bf16(&format!("{}.k_norm.weight", ap), &[QSA_HD]));
            v.push(bf16(&format!("{}.indexer.index_qk_proj.weight", ap), &[IDX_QK, D]));
            v.push(bf16(&format!("{}.indexer.q_layernorm.weight", ap), &[IDX_HD]));
            v.push(bf16(&format!("{}.indexer.k_layernorm.weight", ap), &[IDX_HD]));
        }
        // PLE n-gram block: layer index 1 only (ple_layer_ids [2] one-indexed).
        if i == 1 {
            let pp = format!("{}.ple", lp);
            v.push(bf16(&format!("{}.conv1d.weight", pp), &[HC_DIM, 1, KSZ]));
            v.push(bf16(&format!("{}.key_proj.weight", pp), &[HC_DIM, D]));
            v.push(bf16(&format!("{}.value_proj.weight", pp), &[D, D]));
            v.push(bf16(&format!("{}.norm_query.weight", pp), &[HC_DIM]));
            v.push(bf16(&format!("{}.norm_key.weight", pp), &[HC_DIM]));
            v.push(bf16(&format!("{}.norm_conv.weight", pp), &[HC_DIM]));
            v.push(i64t(&format!("{}.ple_embedding.layer_multipliers", pp), &[3]));
            v.push(i64t(&format!("{}.ple_embedding.ngram_heads_offsets", pp), &[16]));
            v.push(i64t(&format!("{}.ple_embedding.ngram_heads_vocab_sizes", pp), &[16]));
            // REAL shard geometry: [rows_per_shard, head_dim_per_ngram=128] FP8
            // E4M3; shards concatenate along dim0 into the flat embedding
            // [total_rows, 128] (see notes/qwen4/PLE_LAYOUT.md).
            let rows_per_shard = NGRAM_ROWS / NGRAM_SHARDS;
            for s in 0..NGRAM_SHARDS {
                v.push(f8(
                    &format!("{}.ple_embedding.ngram_embedding.shard_{}.weight", pp, s),
                    &[rows_per_shard, PLE_HEAD_DIM],
                ));
            }
            v.push(bf16(&format!("{}.ple_embedding.ngram_embedding.weight_scale", pp), &[1]));
        }
        // MoE: router (no bias), shared expert + shared_expert_gate, per-expert W4.
        let mp = format!("{}.mlp", lp);
        v.push(bf16(&format!("{}.gate.weight", mp), &[EXPERTS, D]));
        v.push(bf16(&format!("{}.shared_expert.gate_proj.weight", mp), &[SHARED_INTER, D]));
        v.push(bf16(&format!("{}.shared_expert.up_proj.weight", mp), &[SHARED_INTER, D]));
        v.push(bf16(&format!("{}.shared_expert.down_proj.weight", mp), &[D, SHARED_INTER]));
        v.push(bf16(&format!("{}.shared_expert_gate.weight", mp), &[1, D]));
        for e in 0..EXPERTS {
            let ep = format!("{}.experts.{}", mp, e);
            // gate/up: N=moe_inter, K=hidden; down: N=hidden, K=moe_inter.
            // Packed I32 [N, K/8], scale BF16 [N, K/128], shape I64 [2] — exactly
            // the real checkpoint's per-expert compressed-tensors pack-quantized layout.
            v.push(i32t(&format!("{}.gate_proj.weight_packed", ep), &[moe_inter, D / 8]));
            v.push(bf16(&format!("{}.gate_proj.weight_scale", ep), &[moe_inter, D / 128]));
            v.push(i64t(&format!("{}.gate_proj.weight_shape", ep), &[2]));
            v.push(i32t(&format!("{}.up_proj.weight_packed", ep), &[moe_inter, D / 8]));
            v.push(bf16(&format!("{}.up_proj.weight_scale", ep), &[moe_inter, D / 128]));
            v.push(i64t(&format!("{}.up_proj.weight_shape", ep), &[2]));
            v.push(i32t(&format!("{}.down_proj.weight_packed", ep), &[D, moe_inter / 8]));
            v.push(bf16(&format!("{}.down_proj.weight_scale", ep), &[D, moe_inter / 128]));
            v.push(i64t(&format!("{}.down_proj.weight_shape", ep), &[2]));
        }
    }
    v
}

fn is_ones(name: &str) -> bool {
    name.ends_with("hc_norm.weight")
        || name.ends_with("norm.weight")
        || name.ends_with("q_norm.weight")
        || name.ends_with("k_norm.weight")
        || name.ends_with("q_layernorm.weight")
        || name.ends_with("k_layernorm.weight")
}

fn fill(spec: &Spec, out: &mut [u8], rng: &mut XorShift) {
    // `out` is a contiguous chunk of the tensor's bytes (chunk-relative count,
    // mirroring gen_synth_model; the rng stream continues across chunks).
    let esz = spec.dtype.size();
    let n = out.len() / esz;
    match spec.dtype {
        Dt::I32 => {
            // Random packed int4 data — the Marlin repack only reshuffles bits.
            for k in 0..n {
                let val = rng.next_u32() as i32;
                out[k * 4..k * 4 + 4].copy_from_slice(&val.to_le_bytes());
            }
        }
        Dt::I64 => {
            let name = &spec.name;
            for k in 0..n {
                let val: i64 = if name.ends_with("weight_shape") {
                    0 // placeholder; real value is [N, K], loader does not read it
                } else if name.ends_with("layer_multipliers") {
                    1
                } else {
                    (k as i64 + 1) * 1024 // ngram_heads_offsets / vocab_sizes
                };
                out[k * 8..k * 8 + 8].copy_from_slice(&val.to_le_bytes());
            }
        }
        Dt::F8 => {
            // FP8 E4M3 FINITE values only. Raw random bytes include the two
            // NaN encodings 0x7F/0xFF, which poison the PLE hash-gather
            // (~2.4/256 rows NaN) and propagate NaN through the whole stream
            // (real checkpoints are properly quantized — no NaN rows).
            // Map the NaN magnitude encoding to the max finite value 0x7E
            // (448), keep the sign bit.
            for k in 0..n {
                let b = rng.next_u32() as u8;
                let mag = b & 0x7F;
                let mag = if mag == 0x7F { 0x7E } else { mag };
                out[k] = mag | (b & 0x80);
            }
        }
        Dt::Bf16 => {
            let name = &spec.name;
            for k in 0..n {
                let val = if is_ones(name) {
                    1.0f32
                } else if name.ends_with("weight_scale") {
                    0.01f32
                } else if name.ends_with("A_log") {
                    0.0f32
                } else if name.ends_with("dt_bias") {
                    0.1f32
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
    let mut w = BufWriter::with_capacity(1 << 22, file);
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
    header.insert("__metadata__".to_string(), json!({"format": "synthetic-qwen4-smoke-test"}));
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
    let mut out_dir = PathBuf::from("./synth-qwen4");
    let mut seed = 42u64;
    let mut moe_inter = 512usize; // real value; 128/256/384 also satisfy Marlin constraints
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--out" => out_dir = PathBuf::from(args.next().expect("--out needs a value")),
            "--seed" => seed = args.next().and_then(|s| s.parse().ok()).expect("--seed needs a number"),
            "--moe-inter" => {
                moe_inter = args.next().and_then(|s| s.parse().ok()).expect("--moe-inter needs a number")
            }
            other => panic!("unknown arg: {}", other),
        }
    }
    assert!(moe_inter % 16 == 0, "Marlin repack needs N%16==0 (N=moe_inter)");
    assert!(moe_inter % 128 == 0, "Marlin repack needs K%128==0 (down K=moe_inter)");
    std::fs::create_dir_all(&out_dir).expect("create out dir");

    let layer_types: Vec<String> = (0..LAYERS)
        .map(|i| if gdn_layer(i) { "linear_attention" } else { "full_attention" }.to_string())
        .collect();

    let config = json!({
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "model_type": "qwen4_moe",
        "language_model_only": true,
        "text_config": {
            "model_type": "qwen4_moe_text",
            "vocab_size": VOCAB,
            "hidden_size": D,
            "num_hidden_layers": LAYERS,
            "num_attention_heads": QSA_HEADS,
            "num_key_value_heads": QSA_KV_HEADS,
            "head_dim": QSA_HD,
            "num_experts": EXPERTS,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": moe_inter,
            "shared_expert_intermediate_size": SHARED_INTER,
            "hc_count": HC,
            "hc_lowrank": HC_LOW,
            "full_attention_interval": 4,
            "layer_types": layer_types,
            "linear_num_key_heads": QK_HEADS,
            "linear_num_value_heads": V_HEADS,
            "linear_key_head_dim": HD,
            "linear_value_head_dim": HD,
            "linear_conv_kernel_dim": KSZ,
            "indexer_n_heads": IDX_H,
            "indexer_kv_heads": IDX_KV_H,
            "indexer_head_dim": IDX_HD,
            "indexer_budget": 2048,
            "indexer_compress_ratio": 4,
            "partial_rotary_factor": 0.25,
            "rope_theta": 10000000.0,
            "rms_norm_eps": 1e-6,
            "ple_layer_ids": [2],
            "ngram_size": 3,
            "make_ngram_vocab_size_divisible_by": 512,
            "ple_embed_dim": PLE_HEAD_DIM * 16,
            "ple_conv_kernel_size": KSZ,
            "heads_per_ngram": 8,
            "ngram_vocab_size_base": NGRAM_ROWS,
            "split_ngram_parts": NGRAM_SHARDS,
            "output_gate_type": "sigmoid",
            "mamba_ssm_dtype": "float32",
            "eos_token_id": 2,
            "bos_token_id": 1,
            "tie_word_embeddings": false
        },
        "quantization_config": {
            "quant_method": "compressed-tensors",
            "format": "pack-quantized",
            "config_groups": {
                "group_0": {
                    "format": "pack-quantized",
                    "targets": ["Linear"],
                    "weights": {
                        "num_bits": 4,
                        "group_size": 128,
                        "strategy": "group",
                        "symmetric": true,
                        "type": "int"
                    }
                }
            },
            "ignore": ["lm_head", "re:.*embed_tokens.*", "re:.*\\.ple\\..*", "re:.*hyper_connection.*", "re:.*indexer.*", "re:.*\\.linear_attn\\..*", "re:.*self_attn\\..*", "re:.*shared_expert.*"]
        }
    });
    let cfg_path = out_dir.join("config.json");
    std::fs::write(&cfg_path, serde_json::to_string_pretty(&config).unwrap()).expect("write config");
    println!("wrote {}", cfg_path.display());

    write_tokenizer(&out_dir.join("tokenizer.json")).expect("write tokenizer");
    println!("wrote tokenizer.json (vocab={})", VOCAB);

    let specs = build_specs(moe_inter);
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
        "wrote {} ({} tensors, moe_inter={}, {:.2} GiB, seed={})",
        out_dir.join(shard_name).display(),
        specs.len(),
        moe_inter,
        total as f64 / 1073741824.0,
        seed
    );
}
