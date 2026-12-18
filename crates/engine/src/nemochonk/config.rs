//! Serde configuration for NemoChonk-Nano-95B-A7B (`params.json`).
//!
//! Source of truth: `params.json` in the HF snapshot
//! `models--mistralai--NemoChonk-Nano-95B-A7B-Preview` (734979ee).
//! This module is NemoChonk-specific; the GLM `config.rs` validation is untouched.

use serde::Deserialize;
use std::path::Path;

/// The `hybrid_layer_pattern` string exactly as shipped in the snapshot's params.json.
///
/// It is a 1:1 per-slot encoding of the 72 layer slots:
/// - `M` = GDP linear-attention layer (with or without MoE)
/// - `E` = empty spacer slot (no tensors in the checkpoint)
/// - `-` = dense-FFN-only layer
/// - `*` = full-attention DSA + MoE layer (`dsa.sharing == "full"`)
pub const EXPECTED_HYBRID_PATTERN: &str =
    "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";

/// Layer slots (0-based) that carry their own full KV cache (`dsa.sharing == "full"`).
pub const EXPECTED_FULL_KV_SLOTS: [usize; 8] = [5, 12, 21, 30, 39, 48, 57, 64];

#[derive(Debug, Clone, Deserialize)]
pub struct NemoChonkConfig {
    pub dim: usize,
    pub n_layers: usize,
    pub head_dim: usize,
    pub hidden_dim: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    #[serde(default)]
    pub rope_theta: Option<f64>,
    #[serde(default)]
    pub norm_eps: Option<f64>,
    pub vocab_size: usize,
    #[serde(default)]
    pub tied_embeddings: bool,
    pub max_position_embeddings: usize,
    #[serde(default)]
    pub nope: Option<String>,
    #[serde(default)]
    pub ragged_attention: Option<serde_json::Value>,
    #[serde(default)]
    pub yarn: Option<serde_json::Value>,
    #[serde(default)]
    pub kv_sharing: Option<serde_json::Value>,
    pub dsa: DsaConfig,
    pub moe: MoeConfig,
    pub gdp: GdpConfig,
    #[serde(default)]
    pub mtp: Option<MtpConfig>,
    pub quantization: QuantizationConfig,
    #[serde(default)]
    pub vision_encoder: Option<VisionEncoderConfig>,
    pub hybrid_layer_pattern: String,
    #[serde(default)]
    pub layer_naming_convention: Option<String>,
    #[serde(default)]
    pub ffn_type: Option<String>,
    #[serde(default)]
    pub squared_relu_tanh_clamp_scale: Option<f64>,
    #[serde(default)]
    pub unemb_logits_in_fp32: bool,
    pub residual: ResidualConfig,
    #[serde(default)]
    pub converted: Option<serde_json::Value>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ResidualConfig {
    #[serde(default)]
    pub residual_discount: Option<serde_json::Value>,
    pub wide_residual: WideResidualConfig,
}

#[derive(Debug, Clone, Deserialize)]
pub struct WideResidualConfig {
    pub num_residuals: usize,
    #[serde(default)]
    pub wide_embedding: bool,
    #[serde(default)]
    pub write_init_scale: Option<f64>,
    pub retention: WideResidualRetentionConfig,
}

#[derive(Debug, Clone, Deserialize)]
pub struct WideResidualRetentionConfig {
    #[serde(default)]
    pub init: Option<f64>,
    pub max_forget: f64,
}

/// Mixer kind of a collapsed decoder block (40 blocks total for NemoChonk-Nano).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlockMixerKind {
    Gdp,
    FullDsa,
}

/// FFN kind of a collapsed decoder block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlockFfnKind {
    None,
    Dense,
    ShortcutMoe,
}

/// One collapsed decoder block (`M-`, `M`, `ME`, or `*E`) mapping back to its
/// checkpoint sublayer slot(s).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecoderBlockSpec {
    pub block_idx: usize,
    /// Checkpoint slot index holding the mixer (and shortcut MoE if `ShortcutMoe`).
    pub mixer_slot: usize,
    /// Checkpoint slot index holding the dense FFN (only for `Dense`: `mixer_slot + 1`).
    pub dense_ffn_slot: Option<usize>,
    pub mixer: BlockMixerKind,
    pub ffn: BlockFfnKind,
}

#[derive(Debug, Clone, Deserialize)]
pub struct DsaConfig {
    pub topk: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    #[serde(default)]
    pub rope_head_dim: usize,
    #[serde(default)]
    pub match_nope: bool,
    #[serde(default)]
    pub ssmax_scaling: bool,
    #[serde(default)]
    pub norm_eps: Option<f64>,
    /// Comma-separated "off"/"full" list, one entry per layer slot.
    pub sharing: Option<String>,
    #[serde(default)]
    pub fp8_indexer: bool,
    #[serde(default)]
    pub fp8_kv_cache: bool,
}

impl DsaConfig {
    /// Parsed `sharing` list (`true` = "full" = layer keeps its own full KV).
    pub fn sharing_list(&self) -> Option<Vec<bool>> {
        self.sharing.as_ref().map(|s| {
            s.split(',')
                .map(|x| x.trim() == "full")
                .collect::<Vec<bool>>()
        })
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct MoeConfig {
    #[serde(default)]
    pub expert_parallel: usize,
    #[serde(default)]
    pub expert_model_parallel: usize,
    #[serde(default)]
    pub route_every_n: usize,
    #[serde(default)]
    pub first_k_dense_replace: usize,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    #[serde(default)]
    pub num_expert_groups: Option<usize>,
    #[serde(default)]
    pub num_expert_groups_per_tok: Option<usize>,
    #[serde(default)]
    pub routed_scale: Option<f64>,
    pub expert_hidden_dim: usize,
    #[serde(default)]
    pub num_shared_experts: usize,
    pub expert_latent_dim: usize,
    #[serde(default)]
    pub expert_latent_rms_norm: bool,
    #[serde(default)]
    pub shortcut_moe_pos1: bool,
    #[serde(default)]
    pub experts_fake_quant: Option<String>,
    #[serde(default)]
    pub renorm_strategy: Option<String>,
    #[serde(default)]
    pub use_load_balancing_bias: bool,
    #[serde(default)]
    pub router_bias_space: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct GdpDecayConfig {
    #[serde(default)]
    pub activation: Option<String>,
    #[serde(default)]
    pub lower_bound: Option<serde_json::Value>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct GdpConfig {
    pub n_qk_heads: usize,
    pub n_v_heads: usize,
    pub qk_head_dim: usize,
    pub v_head_dim: usize,
    pub conv_kernel_size: usize,
    pub output_gate: String,
    #[serde(default)]
    pub decay: Option<GdpDecayConfig>,
    pub num_householder: usize,
}

#[derive(Debug, Clone, Deserialize)]
pub struct MtpDsaConfig {
    pub topk: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    #[serde(default)]
    pub rope_head_dim: usize,
    #[serde(default)]
    pub match_nope: bool,
    #[serde(default)]
    pub ssmax_scaling: bool,
    #[serde(default)]
    pub norm_eps: Option<f64>,
    #[serde(default)]
    pub sharing: Option<String>,
    #[serde(default)]
    pub fp8_indexer: bool,
    #[serde(default)]
    pub fp8_kv_cache: bool,
}

#[derive(Debug, Clone, Deserialize)]
pub struct MtpConfig {
    pub n_layers: usize,
    pub depth: usize,
    #[serde(default)]
    pub ragged_attention: Option<serde_json::Value>,
    #[serde(default)]
    pub target_activation_layers: Option<String>,
    #[serde(default)]
    pub norm_strategy: Option<String>,
    #[serde(default)]
    pub dspark: Option<serde_json::Value>,
    #[serde(default)]
    pub is_moe: bool,
    #[serde(default)]
    pub nope: Option<String>,
    #[serde(default)]
    pub shortcut_moe: bool,
    #[serde(default)]
    pub dsa: Option<MtpDsaConfig>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct QuantizationConfig {
    #[serde(default)]
    pub qscheme_act: Option<String>,
    pub qformat_weight: String,
    #[serde(default)]
    pub qdynamic_act: bool,
    #[serde(default)]
    pub qscheme_weight: Option<String>,
    pub use_ue8m0_for_qscales: bool,
    #[serde(default)]
    pub block_size_out: usize,
    pub block_size_in: usize,
    #[serde(default)]
    pub quantize_kv_a: bool,
    #[serde(default)]
    pub qformat_act: Option<String>,
    #[serde(default)]
    pub quantize_attn_projections: bool,
    #[serde(default)]
    pub quantize_indexer_q_projection: bool,
}

#[derive(Debug, Clone, Deserialize)]
pub struct VisionEncoderConfig {
    #[serde(default)]
    pub image_token_id: i64,
    #[serde(default)]
    pub image_break_token_id: i64,
    #[serde(default)]
    pub image_end_token_id: i64,
    #[serde(default)]
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    #[serde(default)]
    pub mm_projector_id: Option<String>,
    #[serde(default)]
    pub spatial_merge_size: usize,
    pub hidden_size: usize,
    #[serde(default)]
    pub num_channels: usize,
    pub image_size: usize,
    #[serde(default)]
    pub max_image_size: usize,
    pub patch_size: usize,
    #[serde(default)]
    pub rope_theta: Option<f64>,
    #[serde(default)]
    pub add_pre_mm_projector_layer_norm: bool,
    #[serde(default)]
    pub adapter_bias: bool,
    #[serde(default)]
    pub projector_gelu_tanh_approximate: bool,
}

impl NemoChonkConfig {
    pub fn load(model_dir: &Path) -> Result<Self, String> {
        let p = model_dir.join("params.json");
        let txt = std::fs::read_to_string(&p)
            .map_err(|e| format!("read {}: {}", p.display(), e))?;
        let cfg: Self =
            serde_json::from_str(&txt).map_err(|e| format!("parse {}: {}", p.display(), e))?;
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn from_json_str(txt: &str) -> Result<Self, String> {
        let cfg: Self =
            serde_json::from_str(txt).map_err(|e| format!("parse params.json: {}", e))?;
        cfg.validate()?;
        Ok(cfg)
    }

    /// Validate the NemoChonk-Nano-95B architecture invariants.
    pub fn validate(&self) -> Result<(), String> {
        // --- top-level shapes -------------------------------------------------
        if self.n_layers != 72 {
            return Err(format!("expected n_layers=72, got {}", self.n_layers));
        }
        if self.dim != 3072 {
            return Err(format!("expected dim=3072, got {}", self.dim));
        }
        if self.head_dim != 256 {
            return Err(format!("expected head_dim=256, got {}", self.head_dim));
        }
        if self.hidden_dim != 12288 {
            return Err(format!("expected hidden_dim=12288, got {}", self.hidden_dim));
        }
        if self.hidden_dim != 4 * self.dim {
            return Err(format!(
                "hidden_dim {} != 4*dim {}",
                self.hidden_dim,
                4 * self.dim
            ));
        }
        if self.n_heads != 16 {
            return Err(format!("expected n_heads=16, got {}", self.n_heads));
        }
        if self.n_kv_heads != 1 {
            return Err(format!("expected n_kv_heads=1 (MQA), got {}", self.n_kv_heads));
        }
        if self.vocab_size != 262144 {
            return Err(format!("expected vocab_size=262144, got {}", self.vocab_size));
        }
        if self.max_position_embeddings != 1048576 {
            return Err(format!(
                "expected max_position_embeddings=1048576, got {}",
                self.max_position_embeddings
            ));
        }
        if self.n_heads * self.head_dim != 4096 {
            return Err(format!(
                "n_heads*head_dim {} != 4096 (DSA q projection rows)",
                self.n_heads * self.head_dim
            ));
        }
        if self.n_kv_heads * self.head_dim != 256 {
            return Err(format!(
                "n_kv_heads*head_dim {} != 256 (MQA kv rows)",
                self.n_kv_heads * self.head_dim
            ));
        }
        if self.tied_embeddings {
            return Err("expected tied_embeddings=false".to_string());
        }
        if self.nope.as_deref() != Some("nope") {
            return Err(format!("expected nope=\"nope\", got {:?}", self.nope));
        }
        if self.layer_naming_convention.as_deref() != Some("megatron") {
            return Err(format!(
                "expected layer_naming_convention=\"megatron\", got {:?}",
                self.layer_naming_convention
            ));
        }
        if !self.unemb_logits_in_fp32 {
            return Err("expected unemb_logits_in_fp32=true".to_string());
        }

        // --- FFN activation --------------------------------------------------
        if self.ffn_type.as_deref() != Some("squared_relu") {
            return Err(format!(
                "expected ffn_type=\"squared_relu\", got {:?}",
                self.ffn_type
            ));
        }
        match self.squared_relu_tanh_clamp_scale {
            Some(s) if (s - 16.0).abs() < 1e-6 => {}
            other => {
                return Err(format!(
                    "expected squared_relu_tanh_clamp_scale=16.0, got {:?}",
                    other
                ));
            }
        }

        // --- wide residual ---------------------------------------------------
        let wr = &self.residual.wide_residual;
        if wr.num_residuals != 3 {
            return Err(format!(
                "expected wide_residual.num_residuals=3, got {}",
                wr.num_residuals
            ));
        }
        if wr.wide_embedding {
            return Err("expected wide_residual.wide_embedding=false".to_string());
        }
        if (wr.retention.max_forget - 0.1).abs() > 1e-6 {
            return Err(format!(
                "expected wide_residual.retention.max_forget=0.1, got {}",
                wr.retention.max_forget
            ));
        }

        // --- hybrid layer pattern --------------------------------------------
        if self.hybrid_layer_pattern.is_empty() {
            return Err("hybrid_layer_pattern is empty".to_string());
        }
        if !self
            .hybrid_layer_pattern
            .chars()
            .all(|c| matches!(c, 'M' | 'E' | '-' | '*'))
        {
            return Err(format!(
                "hybrid_layer_pattern {:?} contains characters outside {{M,E,-,*}}",
                self.hybrid_layer_pattern
            ));
        }
        if self.hybrid_layer_pattern != EXPECTED_HYBRID_PATTERN {
            return Err(format!(
                "hybrid_layer_pattern {:?} != expected {:?}",
                self.hybrid_layer_pattern, EXPECTED_HYBRID_PATTERN
            ));
        }
        // The pattern must decode 1:1 to exactly n_layers slots and be
        // consistent with the canonical weight-derived slot kinds
        // (`nemochonk::CANONICAL_SLOT_KINDS`).
        let pattern_len = self.hybrid_layer_pattern.chars().count();
        if pattern_len != self.n_layers {
            return Err(format!(
                "hybrid_layer_pattern has {} entries, expected n_layers={}",
                pattern_len, self.n_layers
            ));
        }
        for (i, (p, k)) in self
            .hybrid_layer_pattern
            .chars()
            .zip(crate::nemochonk::CANONICAL_SLOT_KINDS.chars())
            .enumerate()
        {
            let ok = match (p, k) {
                ('M', 'G') | ('M', 'F') => true,
                ('*', 'X') => true,
                ('E', '_') => true,
                ('-', 'D') => true,
                _ => false,
            };
            if !ok {
                return Err(format!(
                    "hybrid_layer_pattern slot {} ('{}') inconsistent with canonical kind '{}'",
                    i, p, k
                ));
            }
        }

        // --- MoE --------------------------------------------------------------
        let moe = &self.moe;
        if moe.num_experts != 512 {
            return Err(format!("expected 512 routed experts, got {}", moe.num_experts));
        }
        if moe.num_experts_per_tok != 10 {
            return Err(format!(
                "expected num_experts_per_tok=10, got {}",
                moe.num_experts_per_tok
            ));
        }
        if moe.num_shared_experts != 1 {
            return Err(format!(
                "expected num_shared_experts=1, got {}",
                moe.num_shared_experts
            ));
        }
        if moe.expert_hidden_dim != 4096 {
            return Err(format!(
                "expected expert_hidden_dim=4096, got {}",
                moe.expert_hidden_dim
            ));
        }
        if moe.expert_latent_dim != 768 {
            return Err(format!(
                "expected expert_latent_dim=768, got {}",
                moe.expert_latent_dim
            ));
        }
        if moe.experts_fake_quant.as_deref() != Some("mxfp4") {
            return Err(format!(
                "expected experts_fake_quant=mxfp4, got {:?}",
                moe.experts_fake_quant
            ));
        }
        if moe.num_experts_per_tok >= moe.num_experts {
            return Err("num_experts_per_tok must be < num_experts".to_string());
        }
        if !moe.shortcut_moe_pos1 {
            return Err("expected moe.shortcut_moe_pos1=true".to_string());
        }
        if !moe.expert_latent_rms_norm {
            return Err("expected moe.expert_latent_rms_norm=true".to_string());
        }
        if !moe.use_load_balancing_bias {
            return Err("expected moe.use_load_balancing_bias=true".to_string());
        }
        if moe.renorm_strategy.as_deref() != Some("NORMALIZED_SIGMOID") {
            return Err(format!(
                "expected moe.renorm_strategy=\"NORMALIZED_SIGMOID\", got {:?}",
                moe.renorm_strategy
            ));
        }
        if moe.router_bias_space.as_deref() != Some("score") {
            return Err(format!(
                "expected moe.router_bias_space=\"score\", got {:?}",
                moe.router_bias_space
            ));
        }
        match moe.routed_scale {
            Some(s) if (s - 3.16).abs() < 1e-6 => {}
            other => {
                return Err(format!("expected moe.routed_scale=3.16, got {:?}", other));
            }
        }

        // --- DSA --------------------------------------------------------------
        let dsa = &self.dsa;
        if dsa.topk != 2048 {
            return Err(format!("expected dsa.topk=2048, got {}", dsa.topk));
        }
        if dsa.n_heads != 4 || dsa.head_dim != 128 {
            return Err(format!(
                "expected dsa indexer 4 heads x 128, got {}x{}",
                dsa.n_heads, dsa.head_dim
            ));
        }
        if dsa.n_heads * dsa.head_dim != 512 {
            return Err("dsa indexer q dim must be 512".to_string());
        }
        if dsa.rope_head_dim != 0 {
            return Err("expected NoPE indexer (rope_head_dim=0)".to_string());
        }
        if !dsa.fp8_indexer {
            return Err("expected fp8_indexer=true".to_string());
        }
        if !dsa.fp8_kv_cache {
            return Err("expected fp8_kv_cache=true".to_string());
        }
        let sharing = dsa
            .sharing_list()
            .ok_or_else(|| "dsa.sharing missing".to_string())?;
        if sharing.len() != self.n_layers {
            return Err(format!(
                "dsa.sharing has {} entries, expected {}",
                sharing.len(),
                self.n_layers
            ));
        }
        let fulls: Vec<usize> = sharing
            .iter()
            .enumerate()
            .filter(|(_, f)| **f)
            .map(|(i, _)| i)
            .collect();
        if fulls != EXPECTED_FULL_KV_SLOTS {
            return Err(format!(
                "dsa.sharing full slots {:?} != expected {:?}",
                fulls, EXPECTED_FULL_KV_SLOTS
            ));
        }

        // --- GDP (linear attention) -------------------------------------------
        let gdp = &self.gdp;
        if gdp.n_qk_heads != 24 || gdp.n_v_heads != 24 {
            return Err(format!(
                "expected gdp 24 qk heads / 24 v heads, got {}/{}",
                gdp.n_qk_heads, gdp.n_v_heads
            ));
        }
        if gdp.qk_head_dim != 128 || gdp.v_head_dim != 64 {
            return Err(format!(
                "expected gdp qk_head_dim=128 v_head_dim=64, got {}/{}",
                gdp.qk_head_dim, gdp.v_head_dim
            ));
        }
        if gdp.conv_kernel_size != 4 {
            return Err(format!(
                "expected gdp conv_kernel_size=4, got {}",
                gdp.conv_kernel_size
            ));
        }
        if gdp.output_gate != "mamba2" {
            return Err(format!(
                "expected gdp output_gate=mamba2, got {}",
                gdp.output_gate
            ));
        }
        if gdp.num_householder != 3 {
            return Err(format!(
                "expected gdp num_householder=3, got {}",
                gdp.num_householder
            ));
        }
        if gdp.n_qk_heads * gdp.qk_head_dim != self.dim {
            return Err(format!(
                "gdp qk dim {} != dim {}",
                gdp.n_qk_heads * gdp.qk_head_dim,
                self.dim
            ));
        }
        if gdp.n_v_heads * gdp.v_head_dim != self.dim / 2 {
            return Err(format!(
                "gdp v dim {} != dim/2 {}",
                gdp.n_v_heads * gdp.v_head_dim,
                self.dim / 2
            ));
        }
        if gdp.decay.as_ref().and_then(|d| d.activation.as_deref()) != Some("softplus") {
            return Err("expected gdp decay activation=softplus".to_string());
        }

        // --- quantization -------------------------------------------------------
        let q = &self.quantization;
        if q.qformat_weight != "fp8_e4m3" {
            return Err(format!(
                "expected qformat_weight=fp8_e4m3, got {}",
                q.qformat_weight
            ));
        }
        if q.block_size_in != 32 {
            return Err(format!("expected block_size_in=32, got {}", q.block_size_in));
        }
        if !q.use_ue8m0_for_qscales {
            return Err("expected use_ue8m0_for_qscales=true".to_string());
        }

        // --- MTP ----------------------------------------------------------------
        if let Some(mtp) = &self.mtp {
            if mtp.n_layers != 1 {
                return Err(format!("expected mtp.n_layers=1, got {}", mtp.n_layers));
            }
            if mtp.depth != 3 {
                return Err(format!("expected mtp.depth=3, got {}", mtp.depth));
            }
        }

        Ok(())
    }

    /// Collapse the 72-sublayer `hybrid_layer_pattern` into the 40 decoder blocks
    /// (`M-`, `M`, `ME`, `*E`), matching vLLM PR #75326 `parse_hybrid_layer_pattern`.
    pub fn decoder_blocks(&self) -> Result<Vec<DecoderBlockSpec>, String> {
        let chars: Vec<char> = self.hybrid_layer_pattern.chars().collect();
        let mut blocks = Vec::new();
        let mut i = 0usize;
        while i < chars.len() {
            let mixer = match chars[i] {
                'M' => BlockMixerKind::Gdp,
                '*' => BlockMixerKind::FullDsa,
                other => {
                    return Err(format!(
                        "unexpected non-mixer '{}' at slot {} in hybrid_layer_pattern",
                        other, i
                    ));
                }
            };
            let mixer_slot = i;
            i += 1;
            let (ffn, dense_ffn_slot) = if i < chars.len() && chars[i] == '-' {
                let ffn_slot = i;
                i += 1;
                (BlockFfnKind::Dense, Some(ffn_slot))
            } else if i < chars.len() && chars[i] == 'E' {
                i += 1;
                (BlockFfnKind::ShortcutMoe, None)
            } else {
                (BlockFfnKind::None, None)
            };
            blocks.push(DecoderBlockSpec {
                block_idx: blocks.len(),
                mixer_slot,
                dense_ffn_slot,
                mixer,
                ffn,
            });
        }
        Ok(blocks)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const REAL_PARAMS_JSON: &str = include_str!("../../tests/fixtures/nemochonk_params.json");

    #[test]
    fn parses_and_validates_real_params_json() {
        let cfg = NemoChonkConfig::from_json_str(REAL_PARAMS_JSON).expect("params.json must parse");
        assert_eq!(cfg.n_layers, 72);
        assert_eq!(cfg.dim, 3072);
        assert_eq!(cfg.head_dim, 256);
        assert_eq!(cfg.hidden_dim, 12288);
        assert_eq!(cfg.n_heads, 16);
        assert_eq!(cfg.n_kv_heads, 1);
        assert_eq!(cfg.vocab_size, 262144);
        assert_eq!(cfg.max_position_embeddings, 1048576);
        assert_eq!(cfg.moe.num_experts, 512);
        assert_eq!(cfg.moe.num_experts_per_tok, 10);
        assert_eq!(cfg.moe.num_shared_experts, 1);
        assert_eq!(cfg.moe.expert_hidden_dim, 4096);
        assert_eq!(cfg.moe.expert_latent_dim, 768);
        assert_eq!(cfg.moe.experts_fake_quant.as_deref(), Some("mxfp4"));
        assert_eq!(cfg.dsa.topk, 2048);
        assert_eq!(cfg.dsa.n_heads, 4);
        assert_eq!(cfg.dsa.head_dim, 128);
        assert_eq!(cfg.dsa.sharing_list().unwrap().len(), 72);
        assert_eq!(cfg.gdp.n_qk_heads, 24);
        assert_eq!(cfg.gdp.qk_head_dim, 128);
        assert_eq!(cfg.gdp.v_head_dim, 64);
        assert_eq!(cfg.gdp.conv_kernel_size, 4);
        assert_eq!(cfg.gdp.num_householder, 3);
        assert_eq!(cfg.quantization.qformat_weight, "fp8_e4m3");
        assert_eq!(cfg.quantization.block_size_in, 32);
        assert!(cfg.quantization.use_ue8m0_for_qscales);
        assert!(cfg.vision_encoder.is_some());
        let vis = cfg.vision_encoder.unwrap();
        assert_eq!(vis.num_hidden_layers, 30);
        assert_eq!(vis.hidden_size, 2048);
        assert_eq!(vis.patch_size, 14);
        let mtp = cfg.mtp.as_ref().unwrap();
        assert_eq!(mtp.n_layers, 1);
        assert_eq!(mtp.depth, 3);
        assert!(mtp.is_moe);
        assert_eq!(cfg.residual.wide_residual.num_residuals, 3);
        assert!((cfg.residual.wide_residual.retention.max_forget - 0.1).abs() < 1e-9);
        assert_eq!(cfg.ffn_type.as_deref(), Some("squared_relu"));
        assert_eq!(cfg.squared_relu_tanh_clamp_scale, Some(16.0));
        assert!(cfg.moe.shortcut_moe_pos1);
        assert!(cfg.moe.expert_latent_rms_norm);
        assert_eq!(cfg.moe.routed_scale, Some(3.16));
        assert_eq!(cfg.moe.router_bias_space.as_deref(), Some("score"));
    }

    #[test]
    fn decoder_blocks_collapse_72_slots_to_40_blocks() {
        let cfg = NemoChonkConfig::from_json_str(REAL_PARAMS_JSON).unwrap();
        let blocks = cfg.decoder_blocks().unwrap();
        assert_eq!(blocks.len(), 40);
        let gdp = blocks.iter().filter(|b| b.mixer == BlockMixerKind::Gdp).count();
        let dsa = blocks.iter().filter(|b| b.mixer == BlockMixerKind::FullDsa).count();
        let dense = blocks.iter().filter(|b| b.ffn == BlockFfnKind::Dense).count();
        let moe = blocks.iter().filter(|b| b.ffn == BlockFfnKind::ShortcutMoe).count();
        let none = blocks.iter().filter(|b| b.ffn == BlockFfnKind::None).count();
        assert_eq!((gdp, dsa, dense, moe, none), (32, 8, 4, 28, 8));
        // Spot check boundaries
        assert_eq!(blocks[0].mixer_slot, 0);
        assert_eq!(blocks[0].dense_ffn_slot, Some(1));
        assert_eq!(blocks[3].mixer_slot, 5);
        assert_eq!(blocks[3].mixer, BlockMixerKind::FullDsa);
        assert_eq!(blocks[3].ffn, BlockFfnKind::ShortcutMoe);
        assert_eq!(blocks[39].mixer_slot, 70);
        assert_eq!(blocks[39].dense_ffn_slot, Some(71));
    }

    #[test]
    fn rejects_wrong_wide_residual_or_ffn_or_shortcut() {
        let mut v: serde_json::Value = serde_json::from_str(REAL_PARAMS_JSON).unwrap();
        v["residual"]["wide_residual"]["num_residuals"] = serde_json::json!(4);
        assert!(NemoChonkConfig::from_json_str(&v.to_string()).is_err());

        let mut v: serde_json::Value = serde_json::from_str(REAL_PARAMS_JSON).unwrap();
        v["ffn_type"] = serde_json::json!("swiglu");
        assert!(NemoChonkConfig::from_json_str(&v.to_string()).is_err());

        let mut v: serde_json::Value = serde_json::from_str(REAL_PARAMS_JSON).unwrap();
        v["moe"]["shortcut_moe_pos1"] = serde_json::json!(false);
        assert!(NemoChonkConfig::from_json_str(&v.to_string()).is_err());
    }

    #[test]
    fn rejects_wrong_layer_count() {
        let mut v: serde_json::Value = serde_json::from_str(REAL_PARAMS_JSON).unwrap();
        v["n_layers"] = serde_json::json!(45);
        let txt = serde_json::to_string(&v).unwrap();
        let err = NemoChonkConfig::from_json_str(&txt).unwrap_err();
        assert!(err.contains("n_layers"), "unexpected error: {}", err);
    }

    #[test]
    fn rejects_wrong_pattern() {
        let mut v: serde_json::Value = serde_json::from_str(REAL_PARAMS_JSON).unwrap();
        v["hybrid_layer_pattern"] = serde_json::json!("MMMM");
        let txt = serde_json::to_string(&v).unwrap();
        let err = NemoChonkConfig::from_json_str(&txt).unwrap_err();
        assert!(
            err.contains("hybrid_layer_pattern"),
            "unexpected error: {}",
            err
        );
    }

    #[test]
    fn rejects_bad_pattern_chars() {
        let mut v: serde_json::Value = serde_json::from_str(REAL_PARAMS_JSON).unwrap();
        v["hybrid_layer_pattern"] = serde_json::json!("M-M-X-");
        let txt = serde_json::to_string(&v).unwrap();
        let err = NemoChonkConfig::from_json_str(&txt).unwrap_err();
        assert!(
            err.contains("outside {M,E,-,*}"),
            "unexpected error: {}",
            err
        );
    }

    #[test]
    fn rejects_wrong_moe_shapes() {
        for (field, val) in [
            ("num_experts", 256usize),
            ("num_experts_per_tok", 8),
            ("num_shared_experts", 2),
            ("expert_hidden_dim", 2048),
            ("expert_latent_dim", 512),
        ] {
            let mut v: serde_json::Value = serde_json::from_str(REAL_PARAMS_JSON).unwrap();
            v["moe"][field] = serde_json::json!(val);
            let txt = serde_json::to_string(&v).unwrap();
            assert!(
                NemoChonkConfig::from_json_str(&txt).is_err(),
                "moe.{}={} should fail validation",
                field,
                val
            );
        }
    }

    #[test]
    fn rejects_wrong_dsa_sharing() {
        let mut v: serde_json::Value = serde_json::from_str(REAL_PARAMS_JSON).unwrap();
        v["dsa"]["sharing"] = serde_json::json!("off,full");
        let txt = serde_json::to_string(&v).unwrap();
        let err = NemoChonkConfig::from_json_str(&txt).unwrap_err();
        assert!(err.contains("dsa.sharing"), "unexpected error: {}", err);
    }

    #[test]
    fn rejects_wrong_gdp_shapes() {
        for (field, val) in [
            ("n_qk_heads", 12usize),
            ("qk_head_dim", 64),
            ("v_head_dim", 32),
            ("conv_kernel_size", 3),
            ("num_householder", 1),
        ] {
            let mut v: serde_json::Value = serde_json::from_str(REAL_PARAMS_JSON).unwrap();
            v["gdp"][field] = serde_json::json!(val);
            let txt = serde_json::to_string(&v).unwrap();
            assert!(
                NemoChonkConfig::from_json_str(&txt).is_err(),
                "gdp.{}={} should fail validation",
                field,
                val
            );
        }
    }
}
