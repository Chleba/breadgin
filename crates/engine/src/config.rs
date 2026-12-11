use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs;
use std::path::Path;

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct VisionConfig {
    #[serde(default = "default_vis_depth")]
    pub depth: usize,
    #[serde(default = "default_vis_hidden")]
    pub hidden_size: usize,
    #[serde(default = "default_vis_inter")]
    pub intermediate_size: usize,
    #[serde(default = "default_vis_heads")]
    pub num_heads: usize,
    #[serde(default = "default_vis_in_ch")]
    pub in_channels: usize,
    #[serde(default = "default_vis_patch")]
    pub patch_size: usize,
    #[serde(default = "default_vis_tpatch")]
    pub temporal_patch_size: usize,
    #[serde(default = "default_vis_merge")]
    pub spatial_merge_size: usize,
    #[serde(default = "default_vis_out_hidden")]
    pub out_hidden_size: usize,
    #[serde(default = "default_vis_proj_inter")]
    pub projection_intermediate_size: usize,
    #[serde(default = "default_vis_eps")]
    pub rms_norm_eps: f32,
    #[serde(default = "default_vis_swiglu")]
    pub swiglu_limit: f32,
}

fn default_vis_depth() -> usize { 24 }
fn default_vis_hidden() -> usize { 1024 }
fn default_vis_inter() -> usize { 4096 }
fn default_vis_heads() -> usize { 16 }
fn default_vis_in_ch() -> usize { 3 }
fn default_vis_patch() -> usize { 14 }
fn default_vis_tpatch() -> usize { 2 }
fn default_vis_merge() -> usize { 2 }
fn default_vis_out_hidden() -> usize { 4096 }
fn default_vis_proj_inter() -> usize { 10240 }
fn default_vis_eps() -> f32 { 1e-5 }
fn default_vis_swiglu() -> f32 { 10.0 }
fn default_img_start_id() -> i32 { 154830 }
fn default_img_end_id() -> i32 { 154831 }
fn default_img_tok_id() -> i32 { 154854 }

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct RootConfig {
    pub architectures: Vec<String>,
    /// Family discriminator. `#[serde(default)]` so configs that omit it (the
    /// registry fallback matches them via `architectures`) still parse.
    #[serde(default)]
    pub model_type: String,
    pub text_config: TextConfig,
    /// Raw `text_config` JSON as it appeared in config.json. Family adapters with
    /// their own config schema (e.g. qwen4) parse their config from this instead
    /// of the GLM-shaped `TextConfig` above.
    #[serde(default)]
    pub raw_text_config: serde_json::Value,
    #[serde(default)]
    pub vision_config: Option<VisionConfig>,
    #[serde(default = "default_img_start_id")]
    pub image_start_token_id: i32,
    #[serde(default = "default_img_end_id")]
    pub image_end_token_id: i32,
    #[serde(default = "default_img_tok_id")]
    pub image_token_id: i32,
    pub quantization_config: Option<serde_json::Value>,
}

/// GLM-shaped text config. All fields carry `#[serde(default)]` so foreign
/// model families (e.g. qwen4_moe, whose text config uses different field
/// names) still parse; family adapters validate the fields they own and either
/// map their config onto this struct (`engine_text_config`) or parse their own
/// schema from `RootConfig::raw_text_config`.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct TextConfig {
    #[serde(default)]
    pub vocab_size: usize,
    #[serde(default)]
    pub hidden_size: usize,
    #[serde(default)]
    pub intermediate_size: usize,
    #[serde(default)]
    pub moe_intermediate_size: usize,
    #[serde(default)]
    pub num_hidden_layers: usize,
    #[serde(default)]
    pub num_attention_heads: usize,
    #[serde(default)]
    pub num_key_value_heads: usize,
    #[serde(default)]
    pub q_lora_rank: usize,
    #[serde(default)]
    pub kv_lora_rank: usize,
    #[serde(default)]
    pub qk_nope_head_dim: usize,
    #[serde(default)]
    pub qk_rope_head_dim: usize,
    #[serde(default)]
    pub qk_head_dim: usize,
    #[serde(default)]
    pub v_head_dim: usize,
    #[serde(default)]
    pub linear_num_heads: usize,
    #[serde(default)]
    pub linear_head_dim: usize,
    #[serde(default)]
    pub linear_conv_kernel_dim: usize,
    #[serde(default)]
    pub linear_lower_bound: f32,
    /// Qwen4-only mapping: GDN value heads (recurrent state is per v-head).
    #[serde(default)]
    pub gdn_value_heads: usize,
    #[serde(default)]
    pub index_n_heads: usize,
    #[serde(default)]
    pub index_head_dim: usize,
    #[serde(default)]
    pub index_topk: usize,
    #[serde(default)]
    pub index_kpool: usize,
    /// Qwen4-only mapping: indexer compress ratio (tokens -> compressed keys per block).
    #[serde(default)]
    pub index_compress_ratio: usize,
    #[serde(default)]
    pub index_kpool_always_select_tail: bool,
    #[serde(default)]
    pub hc_mult: usize,
    #[serde(default)]
    pub hc_sinkhorn_iters: usize,
    #[serde(default)]
    pub hc_eps: f32,
    #[serde(default)]
    pub rms_norm_eps: f32,
    #[serde(default)]
    pub swiglu_limit: f32,
    #[serde(default)]
    pub n_routed_experts: usize,
    #[serde(default)]
    pub num_experts_per_tok: usize,
    #[serde(default)]
    pub n_shared_experts: usize,
    #[serde(default)]
    pub norm_topk_prob: bool,
    #[serde(default)]
    pub routed_scaling_factor: f32,
    #[serde(default)]
    pub layer_types: Vec<String>,
    #[serde(default)]
    pub mlp_layer_types: Vec<String>,
    #[serde(default, deserialize_with = "deserialize_eos_ids")]
    pub eos_token_id: Vec<i32>,
    #[serde(default)]
    pub pad_token_id: Option<i32>,
}

/// GLM stores eos_token_id as a list; qwen4 stores a plain int. Accept both.
fn deserialize_eos_ids<'de, D>(de: D) -> Result<Vec<i32>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let v = serde_json::Value::deserialize(de)?;
    Ok(match v {
        serde_json::Value::Number(n) => n
            .as_i64()
            .map(|x| vec![x as i32])
            .unwrap_or_default(),
        serde_json::Value::Array(a) => a
            .iter()
            .filter_map(|x| x.as_i64().map(|y| y as i32))
            .collect(),
        _ => Vec::new(),
    })
}

#[derive(Debug, Clone, Deserialize)]
pub struct SafetensorsIndex {
    pub metadata: Option<serde_json::Value>,
    pub weight_map: HashMap<String, String>,
}

impl RootConfig {
    /// Generic JSON plumbing shared by ALL model families: parse config.json.
    /// Family-specific structural validation lives in `crate::models`
    /// (`ModelFamily::validate_config`) and runs via the family registry.
    /// The raw `text_config` object is preserved verbatim for family adapters
    /// with their own schema (qwen4 etc.).
    pub fn load(model_dir: &Path) -> Result<Self, String> {
        let p = model_dir.join("config.json");
        let txt = fs::read_to_string(&p).map_err(|e| format!("read {}: {}", p.display(), e))?;
        let v: serde_json::Value =
            serde_json::from_str(&txt).map_err(|e| format!("parse {}: {}", p.display(), e))?;
        let mut cfg: Self = serde_json::from_value(v.clone())
            .map_err(|e| format!("parse {}: {}", p.display(), e))?;
        cfg.raw_text_config = v.get("text_config").cloned().unwrap_or(serde_json::Value::Null);
        Ok(cfg)
    }
}

impl SafetensorsIndex {
    pub fn load(model_dir: &Path) -> Result<Self, String> {
        let p = model_dir.join("model.safetensors.index.json");
        let txt = fs::read_to_string(&p).map_err(|e| format!("read {}: {}", p.display(), e))?;
        serde_json::from_str(&txt).map_err(|e| format!("parse {}: {}", p.display(), e))
    }
}
