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
    pub model_type: String,
    pub text_config: TextConfig,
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

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct TextConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub moe_intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub q_lora_rank: usize,
    pub kv_lora_rank: usize,
    pub qk_nope_head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub qk_head_dim: usize,
    pub v_head_dim: usize,
    pub linear_num_heads: usize,
    pub linear_head_dim: usize,
    pub linear_conv_kernel_dim: usize,
    pub linear_lower_bound: f32,
    pub index_n_heads: usize,
    pub index_head_dim: usize,
    pub index_topk: usize,
    pub index_kpool: usize,
    pub index_kpool_always_select_tail: bool,
    pub hc_mult: usize,
    pub hc_sinkhorn_iters: usize,
    pub hc_eps: f32,
    pub rms_norm_eps: f32,
    pub swiglu_limit: f32,
    pub n_routed_experts: usize,
    pub num_experts_per_tok: usize,
    pub n_shared_experts: usize,
    pub norm_topk_prob: bool,
    pub routed_scaling_factor: f32,
    pub layer_types: Vec<String>,
    pub mlp_layer_types: Vec<String>,
    #[serde(default)]
    pub eos_token_id: Vec<i32>,
    #[serde(default)]
    pub pad_token_id: Option<i32>,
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
    pub fn load(model_dir: &Path) -> Result<Self, String> {
        let p = model_dir.join("config.json");
        let txt = fs::read_to_string(&p).map_err(|e| format!("read {}: {}", p.display(), e))?;
        serde_json::from_str(&txt).map_err(|e| format!("parse {}: {}", p.display(), e))
    }
}

impl SafetensorsIndex {
    pub fn load(model_dir: &Path) -> Result<Self, String> {
        let p = model_dir.join("model.safetensors.index.json");
        let txt = fs::read_to_string(&p).map_err(|e| format!("read {}: {}", p.display(), e))?;
        serde_json::from_str(&txt).map_err(|e| format!("parse {}: {}", p.display(), e))
    }
}
