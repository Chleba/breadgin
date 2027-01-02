//! Qwen4-35B-A3B family adapter (model_type "qwen4_moe").
//!
//! CONFIG + LOADING knowledge only — the forward pass is NOT implemented for
//! this family yet; `run_layer_forward` rejects Gdn/Qsa layers with a clean
//! "forward not implemented" error.
//!
//! Reference: Qwen/Qwen4-35B-A3B + asf0/Qwen4-35B-A3B-GPTQ-Int4 (config.json +
//! model.safetensors.index.json snapshots under notes/qwen4/).
//!
//! Architecture facts (verified against the real config.json):
//! - 40 layers, ALL MoE; layer_types = 10x [linear_attention x3, full_attention x1]
//!   (full_attention_interval 4). No dense layers, no mlp_layer_types field.
//! - GDN (linear_attention): 16 qk heads / 32 v heads, head dim 128, conv kernel 4,
//!   FP32 SSM state, sigmoid output gate. Fused in_proj_qkv [8192, hidden]
//!   (q 2048 + k 2048 + v 4096), in_proj_a/b [32, hidden], in_proj_z [4096, hidden]
//!   (output gate), fused conv1d [8192, 1, 4], norm [128], out_proj [hidden, 4096],
//!   A_log/dt_bias [32] BF16.
//! - QSA (full_attention): 16 Q heads / 2 KV heads, head_dim 256, partial rotary 0.25,
//!   rope_theta 1e7. q_proj [8192, hidden] (2x the 16x256=4096 attention dim — exact
//!   semantics deferred to the forward pass), k/v_proj [512, hidden], o_proj [hidden, 4096],
//!   q_norm/k_norm [256]; sparse indexer: MQA 4 query heads + 1 shared key head,
//!   index_qk_proj [640, hidden] (5x128), q/k_layernorm [128], budget 2048 tokens,
//!   compress ratio 4 (512-token blocks).
//! - MoE: 256 routed experts + 1 shared expert, intermediate 512. Router is FP32
//!   softmax -> top-8 ON PROBABILITIES -> renorm; NO e_score_correction_bias, NO
//!   routed_scaling_factor. Shared expert output gated per-token by
//!   sigmoid(shared_expert_gate(h)) and ADDED to the routed output.
//! - hyper-connections: hc_count 4, hc_lowrank 256. Per layer: attn_hyper_connection +
//!   mlp_hyper_connection (block_inject_weight [4, 4*hidden], hc_norm [4*hidden],
//!   input_mix_weight_down [256, 4*hidden], input_mix_weight_up [4*hidden, 256]);
//!   top-level hyper_connection_mixer (same minus block_inject). There is NO
//!   `model.language_model.norm.weight` in the real checkpoint — the final-norm
//!   role is played by `hyper_connection_mixer.hc_norm` [8192] (branch-wise norm
//!   over the 4 hyper-connection streams).
//! - PLE n-gram embeddings at layer index 1 (ple_layer_ids [2] is ONE-INDEXED).
//!   REAL physical layout (verified against the checkpoint shards AND the
//!   transformers qwen4_moe implementation — see notes/qwen4/PLE_LAYOUT.md):
//!   ngram_heads = (ngram_size - 1) * heads_per_ngram = (3-1) * 8 = 16;
//!   head_dim_per_ngram = ple_embed_dim / ngram_heads = 2048 / 16 = 128;
//!   the embedding is nn.Embedding(padded_vocab_size, 128) with
//!   padded_vocab_size = ceil(total_vocab_size / 512) * 512 = 160,003,584
//!   (sum of 16 per-head prime vocab sizes ~10M each), stored as 128 FP8 E4M3
//!   shards [1,250,028, 128] that CONCATENATE along dim0 directly into the
//!   embedding (NO reshape to [10M, 2048] — that element count is a coincidence).
//!   A single `ngram_embedding.weight_scale` BF16 [1] accompanies the FP8 table.
//!   Buffers: layer_multipliers I64 [3] (one per n-gram position),
//!   ngram_heads_offsets / ngram_heads_vocab_sizes I64 [16].
//! - MTP: 1 layer (mtp.* tensors) — SKIPPED by the loader for now.
//! - Quant (asf0 checkpoint): compressed-tensors pack-quantized W4 group-128 symmetric;
//!   ONLY routed experts are 4-bit, as PER-EXPERT tensors (NOT fused gate_up):
//!   experts.E.{gate,up,down}_proj.weight_packed I32 [N, K/8],
//!   .weight_scale BF16 [N, K/128], .weight_shape I64 [2].
//!   Everything else BF16.

use super::{AttnKind, LayerPlan, ModelFamily, MlpKind};
use crate::config::{RootConfig, TextConfig};
use crate::model::LayerWeights;
use crate::safetensors::ModelShards;
use serde::Deserialize;

/// Structural constants of the Qwen4-35B-A3B family (validated, not assumed silently).
const N_LAYERS: usize = 40;
const FULL_ATTN_INTERVAL: usize = 4;
const N_EXPERTS: usize = 256;
const TOPK: usize = 8;
const HC_COUNT: usize = 4;
pub const PLE_LAYER_IDX: usize = 1; // ple_layer_ids [2] is one-indexed

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct Qwen4Config {
    #[serde(default)]
    pub vocab_size: usize,
    #[serde(default)]
    pub hidden_size: usize,
    #[serde(default)]
    pub num_hidden_layers: usize,
    #[serde(default)]
    pub num_attention_heads: usize,
    #[serde(default)]
    pub num_key_value_heads: usize,
    #[serde(default)]
    pub head_dim: usize,
    #[serde(default)]
    pub num_experts: usize,
    #[serde(default)]
    pub num_experts_per_tok: usize,
    #[serde(default)]
    pub moe_intermediate_size: usize,
    #[serde(default)]
    pub shared_expert_intermediate_size: usize,
    #[serde(default)]
    pub hc_count: usize,
    #[serde(default)]
    pub hc_lowrank: usize,
    #[serde(default)]
    pub full_attention_interval: usize,
    #[serde(default)]
    pub layer_types: Vec<String>,
    #[serde(default)]
    pub linear_num_key_heads: usize,
    #[serde(default)]
    pub linear_num_value_heads: usize,
    #[serde(default)]
    pub linear_key_head_dim: usize,
    #[serde(default)]
    pub linear_value_head_dim: usize,
    #[serde(default)]
    pub linear_conv_kernel_dim: usize,
    #[serde(default)]
    pub indexer_n_heads: usize,
    #[serde(default)]
    pub indexer_kv_heads: usize,
    #[serde(default)]
    pub indexer_head_dim: usize,
    #[serde(default)]
    pub indexer_budget: usize,
    #[serde(default)]
    pub indexer_compress_ratio: usize,
    #[serde(default)]
    pub partial_rotary_factor: f32,
    #[serde(default)]
    pub rope_theta: f64,
    #[serde(default)]
    pub rms_norm_eps: f32,
    #[serde(default)]
    pub ple_layer_ids: Vec<usize>,
    #[serde(default)]
    pub ngram_size: usize,
    #[serde(default)]
    pub make_ngram_vocab_size_divisible_by: usize,
    #[serde(default)]
    pub ple_embed_dim: usize,
    #[serde(default)]
    pub ple_conv_kernel_size: usize,
    #[serde(default)]
    pub heads_per_ngram: usize,
    #[serde(default)]
    pub ngram_vocab_size_base: usize,
    #[serde(default)]
    pub split_ngram_parts: usize,
    #[serde(default)]
    pub output_gate_type: String,
    #[serde(default)]
    pub mamba_ssm_dtype: String,
    #[serde(default)]
    pub eos_token_id: Option<serde_json::Value>,
    #[serde(default)]
    pub bos_token_id: Option<serde_json::Value>,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    /// rope_parameters { rope_theta, partial_rotary_factor, ... } (nested form).
    #[serde(default)]
    pub rope_parameters: Option<serde_json::Value>,
}

impl Qwen4Config {
    /// Parse from the raw `text_config` JSON object of config.json.
    pub fn from_raw(v: &serde_json::Value) -> Result<Self, String> {
        serde_json::from_value(v.clone())
            .map_err(|e| format!("parse qwen4 text_config: {} (missing text_config?)", e))
    }

    /// Effective rope theta: top-level field or rope_parameters.rope_theta.
    pub fn effective_rope_theta(&self) -> f64 {
        if self.rope_theta != 0.0 {
            return self.rope_theta;
        }
        self.rope_parameters
            .as_ref()
            .and_then(|rp| rp.get("rope_theta"))
            .and_then(|x| x.as_f64())
            .unwrap_or(0.0)
    }

    /// EOS id(s); the real config stores a plain int.
    pub fn eos_ids(&self) -> Vec<i32> {
        match self.eos_token_id.as_ref() {
            Some(serde_json::Value::Number(n)) => n
                .as_i64()
                .map(|x| vec![x as i32])
                .unwrap_or_default(),
            Some(serde_json::Value::Array(a)) => a
                .iter()
                .filter_map(|x| x.as_i64().map(|y| y as i32))
                .collect(),
            _ => Vec::new(),
        }
    }

    /// Total GDN in_proj_qkv channels: q + k (key heads) + v (value heads).
    pub fn gdn_qkv_channels(&self) -> usize {
        (2 * self.linear_num_key_heads + self.linear_num_value_heads) * self.linear_key_head_dim
    }

    /// QSA per-token KV-cache bytes: kv_heads x head_dim x (K+V) x BF16.
    pub fn qsa_kv_bytes_per_tok(&self) -> usize {
        self.num_key_value_heads * self.head_dim * 2 * 2
    }

    /// Number of PLE n-gram hash heads: (ngram_size - 1) * heads_per_ngram.
    /// Real config: (3 - 1) * 8 = 16 (matches the [16] ngram_heads_* buffers).
    pub fn ngram_heads(&self) -> usize {
        (self.ngram_size.max(2) - 1) * self.heads_per_ngram.max(1)
    }

    /// Per-head embedding dim of the PLE n-gram table: ple_embed_dim / ngram_heads.
    /// Real config: 2048 / 16 = 128 (matches the shard shape [rows, 128]).
    pub fn ple_head_dim(&self) -> usize {
        self.ple_embed_dim / self.ngram_heads().max(1)
    }

    /// PLE n-gram vocab padding divisor (make_ngram_vocab_size_divisible_by,
    /// real config: 512).
    pub fn ngram_vocab_divisor(&self) -> usize {
        if self.make_ngram_vocab_size_divisible_by == 0 {
            512
        } else {
            self.make_ngram_vocab_size_divisible_by
        }
    }
}

pub struct Qwen4Family {
    /// Parsed family config (lazily built on first use; RootConfig is available
    /// at every trait call).
    cfg: std::sync::OnceLock<Qwen4Config>,
}

impl Qwen4Family {
    pub fn factory() -> Box<dyn ModelFamily> {
        Box::new(Qwen4Family { cfg: std::sync::OnceLock::new() })
    }

    fn config(&self, root: &RootConfig) -> Result<&Qwen4Config, String> {
        if self.cfg.get().is_none() {
            let qc = Qwen4Config::from_raw(&root.raw_text_config)?;
            let _ = self.cfg.set(qc);
        }
        self.cfg.get().ok_or_else(|| "qwen4 config init".to_string())
    }
}

impl ModelFamily for Qwen4Family {
    fn id(&self) -> &'static str {
        "qwen4"
    }

    fn display_name(&self) -> &'static str {
        "Qwen4 / Agnes-3.1-Flash"
    }

    fn matches(&self, config: &RootConfig) -> bool {
        config.model_type == "qwen4_moe" || config.model_type == "agnes_moe"
    }

    fn validate_config(&self, config: &RootConfig) -> Result<(), String> {
        let qc = self.config(config)?;
        if qc.num_hidden_layers == 0 || qc.num_hidden_layers % FULL_ATTN_INTERVAL != 0 {
            return Err(format!(
                "qwen4/agnes: expected num_hidden_layers multiple of {}, got {}",
                FULL_ATTN_INTERVAL, qc.num_hidden_layers
            ));
        }
        if qc.layer_types.len() != qc.num_hidden_layers {
            return Err(format!(
                "qwen4/agnes: layer_types len {} != {}",
                qc.layer_types.len(),
                qc.num_hidden_layers
            ));
        }
        // 3x linear/delta attention + 1x full/global attention repeating pattern.
        for (i, lt) in qc.layer_types.iter().enumerate() {
            let want_full = (i + 1) % FULL_ATTN_INTERVAL == 0;
            let is_full = lt == "full_attention" || lt == "agnes_global_attention";
            let is_lin = lt == "linear_attention" || lt == "agnes_delta_attention";
            if want_full && !is_full {
                return Err(format!("qwen4/agnes: layer {} type {}, expected full/agnes_global_attention", i, lt));
            }
            if !want_full && !is_lin {
                return Err(format!("qwen4/agnes: layer {} type {}, expected linear/agnes_delta_attention", i, lt));
            }
        }
        if qc.num_experts != N_EXPERTS {
            return Err(format!("qwen4: expected {} routed experts, got {}", N_EXPERTS, qc.num_experts));
        }
        if qc.num_experts_per_tok != TOPK {
            return Err(format!("qwen4: expected top-{} routing, got {}", TOPK, qc.num_experts_per_tok));
        }
        if qc.shared_expert_intermediate_size == 0 {
            return Err("qwen4: expected 1 shared expert (shared_expert_intermediate_size > 0)".to_string());
        }
        if qc.hc_count != HC_COUNT {
            return Err(format!("qwen4: expected hc_count={}, got {}", HC_COUNT, qc.hc_count));
        }
        // PLE n-gram block must land on layer index 1 (ple_layer_ids is one-indexed).
        match qc.ple_layer_ids.first() {
            Some(&id) if id == PLE_LAYER_IDX + 1 => {}
            other => {
                return Err(format!(
                    "qwen4: expected ple_layer_ids [{}], got {:?}",
                    PLE_LAYER_IDX + 1,
                    other
                ))
            }
        }
        // QSA dims sane.
        if qc.num_attention_heads == 0 || qc.num_key_value_heads == 0 || qc.head_dim == 0 {
            return Err("qwen4: QSA head dims must be non-zero".to_string());
        }
        // The QSA kernels bake QSA_ROTARY_DIM = 64 (head_dim * partial_rotary_factor);
        // refuse configs that would silently mismatch the baked constant.
        let rotary_dim = (qc.head_dim as f32 * qc.partial_rotary_factor).round() as usize;
        if rotary_dim != 64 {
            return Err(format!(
                "qwen4: rotary dim {} (head_dim {} x partial {}) != baked QSA_ROTARY_DIM 64",
                rotary_dim, qc.head_dim, qc.partial_rotary_factor
            ));
        }
        if qc.indexer_n_heads == 0 || qc.indexer_head_dim == 0 || qc.indexer_budget == 0 {
            return Err("qwen4: QSA indexer dims must be non-zero".to_string());
        }
        // GDN dims sane.
        if qc.linear_num_key_heads == 0
            || qc.linear_num_value_heads == 0
            || qc.linear_key_head_dim == 0
            || qc.linear_value_head_dim == 0
            || qc.linear_conv_kernel_dim == 0
        {
            return Err("qwen4: GDN (linear_attention) dims must be non-zero".to_string());
        }
        if qc.output_gate_type != "sigmoid" {
            return Err(format!("qwen4: unsupported output_gate_type {} (want sigmoid)", qc.output_gate_type));
        }
        // PLE n-gram geometry: ngram_heads must divide ple_embed_dim evenly
        // (head_dim_per_ngram = ple_embed_dim / ngram_heads, real: 2048/16 = 128).
        if qc.ngram_size < 2 {
            return Err(format!("qwen4: ngram_size {} < 2 (real config: 3)", qc.ngram_size));
        }
        if qc.ple_embed_dim == 0 || qc.ple_embed_dim % qc.ngram_heads() != 0 {
            return Err(format!(
                "qwen4: ple_embed_dim {} not divisible by ngram_heads {}",
                qc.ple_embed_dim,
                qc.ngram_heads()
            ));
        }
        Ok(())
    }

    fn layer_plan(&self, config: &RootConfig) -> Result<Vec<LayerPlan>, String> {
        let qc = self.config(config)?;
        let mut plan = Vec::with_capacity(qc.num_hidden_layers);
        for lt in &qc.layer_types {
            let attn = match lt.as_str() {
                "linear_attention" | "agnes_delta_attention" => AttnKind::Gdn,
                "full_attention" | "agnes_global_attention" => AttnKind::Qsa,
                other => return Err(format!("qwen4/agnes: unknown layer_types entry '{}'", other)),
            };
            // ALL qwen4 layers are MoE (no dense layers, no mlp_layer_types field).
            plan.push(LayerPlan { attn, mlp: MlpKind::Moe });
        }
        Ok(plan)
    }

    fn n_routed_experts(&self, config: &RootConfig) -> usize {
        self.config(config).map(|c| c.num_experts).unwrap_or(N_EXPERTS)
    }

    fn expert_headroom(&self, config: &RootConfig) -> usize {
        // GLM kernels size MoE tile scratch with max(n_experts, 288); qwen4's 256
        // experts fit inside that headroom, so keep the GLM kernel constant.
        let _ = config;
        288
    }

    fn qwen4_dims(&self, config: &RootConfig) -> Option<crate::qwen4_forward::Qwen4Dims> {
        let qc = self.config(config).ok()?;
        Some(crate::qwen4_forward::Qwen4Dims {
            hc_lowrank: qc.hc_lowrank,
            ple_embed_dim: qc.ple_embed_dim,
        })
    }

    fn qwen4_rope_theta(&self, config: &RootConfig) -> f64 {
        self.config(config).map(|c| c.effective_rope_theta()).unwrap_or(0.0)
    }

    /// Map the qwen4 config onto the GLM-shaped `TextConfig` the generic engine
    /// plumbing (DeviceScratch, KV sizing, expert loading) consumes. Field
    /// mapping documented inline; GLM-only fields are zeroed (their buffers
    /// collapse to the 16-byte DeviceBuf minimum, which is fine because the
    /// qwen4 forward pass will use its own scratch).
    fn engine_text_config(&self, config: &RootConfig) -> Result<TextConfig, String> {
        let qc = self.config(config)?;
        let eos = qc.eos_ids();
        Ok(TextConfig {
            vocab_size: qc.vocab_size,
            hidden_size: qc.hidden_size,
            // No dense layers; the shared expert (inter 512) is the only dense-shaped MLP.
            intermediate_size: qc.shared_expert_intermediate_size,
            moe_intermediate_size: qc.moe_intermediate_size,
            num_hidden_layers: qc.num_hidden_layers,
            num_attention_heads: qc.num_attention_heads,
            num_key_value_heads: qc.num_key_value_heads,
            // QSA is not MLA: no low-rank compression, no nope/rope split in the cache.
            q_lora_rank: 0,
            kv_lora_rank: 0,
            qk_nope_head_dim: 0,
            qk_rope_head_dim: 0,
            qk_head_dim: qc.head_dim,
            v_head_dim: qc.head_dim,
            // Total fused GDN qkv heads (q 16 + k 16 + v 32 = 64) x head_dim 128 = 8192
            // channels, so `t * 3 * qkv` scratch covers the fused [8192, hidden] in_proj_qkv.
            linear_num_heads: qc.linear_num_key_heads * 2 + qc.linear_num_value_heads,
            linear_head_dim: qc.linear_key_head_dim,
            linear_conv_kernel_dim: qc.linear_conv_kernel_dim,
            linear_lower_bound: 0.0,
            // Qwen4-only mappings consumed by GdnLayerState / QsaLayerState.
            gdn_value_heads: qc.linear_num_value_heads,
            index_n_heads: qc.indexer_n_heads,
            index_head_dim: qc.indexer_head_dim,
            // indexer_budget 2048 tokens selected from 512-token blocks (compress ratio 4).
            // ASSUMPTION to validate against transformers semantics during the
            // forward workstream: index_kpool = indexer_budget / indexer_compress_ratio
            // = 2048 / 4 = 512 (i.e. the budget is expressed in COMPRESSED keys per
            // block selection). If transformers instead selects 2048 raw tokens from
            // 512-token blocks, this must become budget/block_tokens = 4 blocks and
            // the pool geometry changes accordingly.
            index_topk: qc.indexer_budget,
            index_kpool: qc
                .indexer_budget
                .checked_div(qc.indexer_compress_ratio.max(1))
                .unwrap_or(512),
            index_compress_ratio: qc.indexer_compress_ratio,
            index_kpool_always_select_tail: false,
            hc_mult: qc.hc_count,
            hc_sinkhorn_iters: 0,
            hc_eps: 0.0,
            rms_norm_eps: qc.rms_norm_eps,
            swiglu_limit: 0.0,
            n_routed_experts: qc.num_experts,
            num_experts_per_tok: qc.num_experts_per_tok,
            n_shared_experts: 1,
            norm_topk_prob: true,
            // Qwen4 router has NO routed_scaling_factor.
            routed_scaling_factor: 1.0,
            layer_types: qc.layer_types.clone(),
            mlp_layer_types: vec!["sparse".to_string(); qc.num_hidden_layers],
            eos_token_id: eos,
            pad_token_id: None,
        })
    }

    // ---- weight-name knowledge (exact names from the real safetensors index) ----

    fn embed_tokens_name(&self) -> &'static str {
        "model.language_model.embed_tokens.weight"
    }

    fn final_norm_name(&self) -> Option<&'static str> {
        // The real checkpoint has NO `model.language_model.norm.weight`. The
        // final-norm role is played by the top-level
        // `hyper_connection_mixer.hc_norm` [hc_count*hidden] (branch-wise norm
        // over the 4 hyper-connection streams), loaded via
        // `load_top_level_extras`. Forward math deferred to the qwen4 forward
        // workstream; the loader must simply not look for a nonexistent tensor.
        None
    }

    fn router_kind(&self) -> super::RouterKind {
        super::RouterKind::Qwen4SoftmaxTopKRenorm
    }

    fn lm_head_name(&self) -> &'static str {
        "lm_head.weight"
    }

    fn layer_prefix(&self, layer_idx: usize) -> String {
        format!("model.language_model.layers.{}", layer_idx)
    }

    fn load_layer_weights(
        &self,
        shards: &ModelShards,
        dev: i32,
        config: &RootConfig,
        tc: &TextConfig,
        plan: LayerPlan,
        layer_idx: usize,
    ) -> Result<LayerWeights, String> {
        let qc = self.config(config)?;
        LayerWeights::qwen4_load(shards, qc, tc, plan, layer_idx, dev)
    }

    fn load_top_level_extras(
        &self,
        shards: &ModelShards,
        dev: i32,
    ) -> Result<Vec<(String, breadgin_kernels::DeviceBuf)>, String> {
        crate::model::qwen4_load_top_level_extras(shards, dev)
    }
}
