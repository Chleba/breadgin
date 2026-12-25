//! GLM-5.3-Flash family adapter: config validation, layer metadata and
//! weight-name knowledge. All hard structural asserts that used to live in
//! `RootConfig::validate` moved here verbatim (zero behavior change).

use super::{AttnKind, LayerPlan, ModelFamily, MlpKind};
use crate::config::{RootConfig, TextConfig};
use crate::model::LayerWeights;
use crate::safetensors::ModelShards;

/// Tile headroom the sm_80 MoE kernels rely on: dedup/router scratch is sized
/// with `n_routed_experts.max(288)` so the static-grid kernels always have
/// enough tile slots. This is a GLM-kernel constant, not a model constant.
const EXPERT_TILE_HEADROOM: usize = 288;

pub struct Glm5Family;

impl Glm5Family {
    pub fn factory() -> Box<dyn ModelFamily> {
        Box::new(Glm5Family)
    }
}

impl ModelFamily for Glm5Family {
    fn id(&self) -> &'static str {
        "glm5"
    }

    fn display_name(&self) -> &'static str {
        "GLM-5.3-Flash"
    }

    fn matches(&self, config: &RootConfig) -> bool {
        // `model_type` is the authoritative family identifier when present.
        // Real GLM-5.3-Flash HF checkpoints use `"glm5_next"` (Glm5NextConfig),
        // while synthetic/legacy fixtures use `"glm5"`.
        // Fallback for configs that OMIT model_type entirely: accept when
        // `architectures` names Glm5 / Glm5NextForConditionalGeneration.
        // A config with a FOREIGN non-empty model_type must NOT match even if a
        // stale architectures field says Glm5 — strict rejection otherwise.
        if config.model_type == "glm5" || config.model_type == "glm5_next" {
            return true;
        }
        if config.model_type.is_empty() {
            return config
                .architectures
                .iter()
                .any(|a| a == "Glm5" || a == "Glm5NextForConditionalGeneration");
        }
        false
    }

    fn validate_config(&self, config: &RootConfig) -> Result<(), String> {
        let tc = &config.text_config;
        if tc.num_hidden_layers != 45 {
            return Err(format!("expected 45 layers, got {}", tc.num_hidden_layers));
        }
        if tc.layer_types.len() != 45 {
            return Err(format!("layer_types len {} != 45", tc.layer_types.len()));
        }
        if tc.mlp_layer_types.len() != 45 {
            return Err(format!("mlp_layer_types len {} != 45", tc.mlp_layer_types.len()));
        }
        for i in 0..45 {
            let expected_lt = if i >= 3 && (i - 3) % 4 == 0 && i <= 43 {
                "deepseek_sparse_attention"
            } else {
                "linear_attention"
            };
            if tc.layer_types[i] != expected_lt {
                return Err(format!(
                    "layer {} type mismatch: got {}, expected {}",
                    i, tc.layer_types[i], expected_lt
                ));
            }
            let expected_mlp = if i < 3 { "dense" } else { "sparse" };
            if tc.mlp_layer_types[i] != expected_mlp {
                return Err(format!(
                    "layer {} mlp mismatch: got {}, expected {}",
                    i, tc.mlp_layer_types[i], expected_mlp
                ));
            }
        }
        if tc.qk_rope_head_dim != 0 {
            return Err(format!("expected NoPE (qk_rope_head_dim=0), got {}", tc.qk_rope_head_dim));
        }
        if tc.hc_mult != 4 {
            return Err(format!("expected hc_mult=4, got {}", tc.hc_mult));
        }
        Ok(())
    }

    fn layer_plan(&self, config: &RootConfig) -> Result<Vec<LayerPlan>, String> {
        let tc = &config.text_config;
        let n = tc.num_hidden_layers;
        if tc.layer_types.len() < n || tc.mlp_layer_types.len() < n {
            return Err(format!(
                "layer_types/mlp_layer_types too short for {} layers",
                n
            ));
        }
        let mut plan = Vec::with_capacity(n);
        for i in 0..n {
            let attn = if tc.layer_types[i] == "linear_attention" {
                AttnKind::Kda
            } else {
                AttnKind::Dsa
            };
            let mlp = if tc.mlp_layer_types[i] == "dense" {
                MlpKind::Dense
            } else {
                MlpKind::Moe
            };
            plan.push(LayerPlan { attn, mlp });
        }
        Ok(plan)
    }

    fn n_routed_experts(&self, config: &RootConfig) -> usize {
        config.text_config.n_routed_experts
    }

    fn expert_headroom(&self, config: &RootConfig) -> usize {
        config.text_config.n_routed_experts.max(EXPERT_TILE_HEADROOM)
    }

    fn embed_tokens_name(&self) -> &'static str {
        "model.language_model.embed_tokens.weight"
    }

    fn final_norm_name(&self) -> Option<&'static str> {
        Some("model.language_model.norm.weight")
    }

    fn router_kind(&self) -> super::RouterKind {
        super::RouterKind::GlmSigmoidNoauxTc
    }

    fn lm_head_name(&self) -> &'static str {
        "lm_head.weight"
    }

    fn layer_prefix(&self, layer_idx: usize) -> String {
        format!("model.language_model.layers.{}", layer_idx)
    }

    fn engine_text_config(&self, config: &RootConfig) -> Result<TextConfig, String> {
        // GLM config IS the engine config — identity.
        Ok(config.text_config.clone())
    }

    fn load_layer_weights(
        &self,
        shards: &ModelShards,
        _dev: i32,
        _config: &RootConfig,
        tc: &TextConfig,
        plan: LayerPlan,
        layer_idx: usize,
    ) -> Result<LayerWeights, String> {
        crate::model::LayerWeights::glm_load(shards, tc, plan, layer_idx, _dev)
    }
}
