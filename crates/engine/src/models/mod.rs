//! Model-family adapter seam.
//!
//! A small registry + `ModelFamily` trait so a second model family can be added
//! without forking the engine. The trait owns family-specific CONFIG + LOADING
//! knowledge only:
//!
//! - family identity + detection from a parsed `config.json`
//! - family-specific structural validation (the hard asserts)
//! - per-layer kind metadata (attention / MLP kind) for splits, loading and telemetry
//! - routed-expert / MoE-layer counts feeding the profiler dims and scratch sizing
//! - top-level weight-tensor naming
//!
//! Deliberately NOT abstracted in this pass: the forward pass, kernels and
//! CUDA-graph logic. Forward dispatch stays as-is.

pub mod glm5;
pub mod qwen4;

use crate::config::{RootConfig, TextConfig};
use crate::model::LayerWeights;
use crate::safetensors::ModelShards;
use breadgin_profiler::ProfilerDims;
use std::path::Path;

/// Attention kind of a layer (drives state allocation, loading and telemetry).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttnKind {
    /// Linear/KDA attention (causal-conv + chunkwise recurrent scan).
    Kda,
    /// DeepSeek sparse attention (MLA + sparse indexer).
    Dsa,
    /// Qwen4 gated-delta-net linear attention (causal-conv + GDN recurrent state).
    Gdn,
    /// Qwen4 sparse full attention (standard MHA + sparse indexer, no MLA).
    Qsa,
}

/// MLP kind of a layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MlpKind {
    Dense,
    Moe,
}

/// Per-layer kind metadata derived from the family config.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LayerPlan {
    pub attn: AttnKind,
    pub mlp: MlpKind,
}

/// Factory fn so the registry can hand out fresh trait objects.
pub type FamilyFactory = fn() -> Box<dyn ModelFamily>;

/// Family-specific config + loading knowledge. Implementations must be cheap
/// to construct and free of GPU state: everything is derived from `RootConfig`.
pub trait ModelFamily: Send + Sync {
    /// Short family id; matches the `model_type` field in config.json.
    fn id(&self) -> &'static str;

    /// Human-readable name for logs and error messages.
    fn display_name(&self) -> &'static str;

    /// Does this family own the given parsed config? Matched on `model_type`
    /// and/or `architectures`.
    fn matches(&self, config: &RootConfig) -> bool;

    /// Family-specific structural validation. The generic JSON plumbing in
    /// `config.rs` performs NO family asserts — they live here.
    fn validate_config(&self, config: &RootConfig) -> Result<(), String>;

    /// Per-layer kind metadata, `len == num_hidden_layers`.
    fn layer_plan(&self, config: &RootConfig) -> Result<Vec<LayerPlan>, String>;

    /// Routed experts per MoE layer.
    fn n_routed_experts(&self, config: &RootConfig) -> usize;

    /// Headroom used when sizing expert-count-dependent scratch/tile buffers.
    /// GLM pads MoE tile scratch to at least 288 entries (kernel tile headroom).
    fn expert_headroom(&self, config: &RootConfig) -> usize;

    /// Dims for the family-agnostic op profiler (heatmap shape + bounds).
    /// Default: derived from `layer_plan` + `n_routed_experts`.
    fn profiler_dims(&self, config: &RootConfig) -> Result<ProfilerDims, String> {
        let plan = self.layer_plan(config)?;
        let first = plan.iter().position(|p| p.mlp == MlpKind::Moe).unwrap_or(0);
        let n_moe = plan.iter().filter(|p| p.mlp == MlpKind::Moe).count();
        Ok(ProfilerDims {
            first_routed_layer: first,
            n_routed_layers: n_moe,
            n_experts: self.n_routed_experts(config),
        })
    }

    // ---- family-specific forward plumbing (qwen4) ----

    /// Qwen4-specific forward dims (GLM: None). Drives the qwen4-only extra
    /// scratch allocation in `DeviceScratch::new`.
    fn qwen4_dims(&self, config: &RootConfig) -> Option<crate::qwen4_forward::Qwen4Dims> {
        let _ = config;
        None
    }

    /// Qwen4 rope theta for host-side cos/sin staging (GLM: 0.0).
    fn qwen4_rope_theta(&self, config: &RootConfig) -> f64 {
        let _ = config;
        0.0
    }

    // ---- weight-name knowledge (top-level tensors + per-layer prefix) ----

    /// Embedding tensor name.
    fn embed_tokens_name(&self) -> &'static str;
    /// Final norm tensor name, or `None` if the family has no dedicated final
    /// norm tensor (qwen4: the final-norm role is played by the top-level
    /// `hyper_connection_mixer.hc_norm` [hc_count*hidden], which is loaded via
    /// `load_top_level_extras` instead).
    fn final_norm_name(&self) -> Option<&'static str>;

    /// Router score function of this family. The WS-D2 MoE router kernel
    /// dispatch MUST branch on this: GLM uses FP32 sigmoid `noaux_tc` with
    /// `e_score_correction_bias` + optional `routed_scaling_factor`; qwen4 uses
    /// FP32 softmax -> top-8 ON PROBABILITIES -> renorm, with NO bias and NO
    /// scaling factor. Feeding qwen4 router logits through the GLM kernel path
    /// would produce silently wrong expert weights.
    fn router_kind(&self) -> RouterKind;
    /// LM head tensor name.
    fn lm_head_name(&self) -> &'static str;
    /// Prefix for layer-`layer_idx` tensors (e.g. `model.language_model.layers.3`).
    fn layer_prefix(&self, layer_idx: usize) -> String;

    /// Family view of the engine-facing text config. GLM returns its own
    /// `TextConfig` unchanged; families with a different schema (qwen4) map
    /// their config onto a GLM-shaped `TextConfig` so the generic allocation
    /// and loading plumbing (DeviceScratch, KV sizing, expert counts) works
    /// unchanged. Callers assign the result over `config.text_config`.
    fn engine_text_config(&self, config: &RootConfig) -> Result<TextConfig, String>;

    /// Load one layer's weights onto `dev`. GLM implements the original
    /// `LayerWeights::load` body; qwen4 implements its own tensor layout.
    fn load_layer_weights(
        &self,
        shards: &ModelShards,
        dev: i32,
        config: &RootConfig,
        tc: &TextConfig,
        plan: LayerPlan,
        layer_idx: usize,
    ) -> Result<LayerWeights, String>;

    /// Family-specific top-level tensors loaded alongside embed/head on the
    /// first/last stage (qwen4: hyper_connection_mixer). GLM: none.
    fn load_top_level_extras(
        &self,
        shards: &ModelShards,
        dev: i32,
    ) -> Result<Vec<(String, breadgin_kernels::DeviceBuf)>, String> {
        let _ = (shards, dev);
        Ok(Vec::new())
    }
}

/// Router score function, per family. See `ModelFamily::router_kind`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RouterKind {
    /// GLM-5.3-Flash: FP32 sigmoid `noaux_tc` routing with
    /// `e_score_correction_bias`, `norm_topk_prob` and `routed_scaling_factor`.
    GlmSigmoidNoauxTc,
    /// Qwen4: FP32 softmax -> top-k ON PROBABILITIES -> renorm. No
    /// `e_score_correction_bias`, no `routed_scaling_factor`.
    Qwen4SoftmaxTopKRenorm,
}

/// All registered model families.
pub fn registered_families() -> Vec<FamilyFactory> {
    vec![glm5::Glm5Family::factory, qwen4::Qwen4Family::factory]
}

/// Detect the model family from a model dir's config.json (generic parse, no
/// family asserts). Unknown families produce a clear error listing what IS
/// supported.
pub fn detect_family(model_dir: &Path) -> Result<Box<dyn ModelFamily>, String> {
    let config = RootConfig::load(model_dir)?;
    detect_from_config(&config)
}

/// Detect the family from an already-parsed config.
pub fn detect_from_config(config: &RootConfig) -> Result<Box<dyn ModelFamily>, String> {
    for factory in registered_families() {
        let family = factory();
        if family.matches(config) {
            return Ok(family);
        }
    }
    let supported = registered_families()
        .iter()
        .map(|f| f().id().to_string())
        .collect::<Vec<_>>()
        .join(", ");
    Err(format!(
        "unsupported model family: model_type='{}' architectures={:?} | supported families: {}",
        config.model_type, config.architectures, supported
    ))
}

/// Load + validate: generic JSON parse -> family detection -> family validation.
/// This is the entry point all engine load paths go through.
pub fn load_family_config(model_dir: &Path) -> Result<(RootConfig, Box<dyn ModelFamily>), String> {
    let config = RootConfig::load(model_dir)?;
    let family = detect_from_config(&config)?;
    family.validate_config(&config)?;
    Ok((config, family))
}
