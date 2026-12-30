//! Configuration and virtual/physical layer topology for Dory 2.0 (`model_type == "dory2"`).
//!
//! Loads identically from either HuggingFace `config.json` or GGUF v3 `dory2.*` KV metadata.

use crate::gguf::GgufFile;
use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Dory2LayerKind {
    LinearAttention,
    FullAttention,
    Mlp,
}

impl Dory2LayerKind {
    pub fn from_pattern_char(c: char) -> Result<Self, String> {
        match c {
            'M' => Ok(Self::LinearAttention),
            '*' => Ok(Self::FullAttention),
            '-' => Ok(Self::Mlp),
            other => Err(format!("invalid Dory 2.0 layer_pattern char '{}'", other)),
        }
    }

    pub fn to_pattern_char(self) -> char {
        match self {
            Self::LinearAttention => 'M',
            Self::FullAttention => '*',
            Self::Mlp => '-',
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RecurrentKvMode {
    /// Each loop keeps its own independent KV cache for recurrent attention layers.
    PerLoop,
    /// Recurrent attention layers share one KV cache (overwritten each loop so it stores the last loop).
    LastLoop,
}

impl Default for RecurrentKvMode {
    fn default() -> Self {
        Self::PerLoop
    }
}

impl RecurrentKvMode {
    pub fn from_str_opt(s: &str) -> Result<Self, String> {
        match s {
            "per_loop" => Ok(Self::PerLoop),
            "last_loop" => Ok(Self::LastLoop),
            other => Err(format!(
                "invalid recurrent_kv_cache_mode '{}' (expected per_loop or last_loop)",
                other
            )),
        }
    }
}

fn default_rms_eps() -> f32 {
    1e-5
}
fn default_bos() -> u32 {
    1
}
fn default_eos() -> u32 {
    11
}
fn default_pad() -> u32 {
    11
}
fn default_max_pos() -> usize {
    262_144
}
fn default_hidden_act() -> String {
    "relu2".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Dory2Config {
    pub model_type: String,
    pub vocab_size: usize,
    pub hidden_size: usize,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    #[serde(default = "default_rms_eps")]
    pub rms_norm_eps: f32,
    #[serde(default = "default_max_pos")]
    pub max_position_embeddings: usize,
    #[serde(default = "default_bos")]
    pub bos_token_id: u32,
    #[serde(default = "default_eos")]
    pub eos_token_id: u32,
    #[serde(default = "default_pad")]
    pub pad_token_id: u32,

    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    #[serde(default = "default_hidden_act")]
    pub hidden_act: String,

    // Gated DeltaProduct (GDP) linear attention parameters
    pub linear_num_value_heads: usize,
    pub linear_value_head_dim: usize,
    pub linear_num_key_heads: usize,
    pub linear_key_head_dim: usize,
    pub linear_conv_kernel_dim: usize,
    pub linear_num_householder: usize,

    // Looped recurrence parameters
    pub n_input_layers: usize,
    pub n_recurrent_layers: usize,
    pub n_output_layers: usize,
    pub n_recurrent_loops: usize,
    pub loop_conditioning_hidden_size: usize,
    pub loop_conditioning_max_loops: usize,
    pub loop_adapter_rank: usize,
    pub loop_input_mixing: bool,
    #[serde(default)]
    pub recurrent_kv_cache_mode: RecurrentKvMode,

    pub layer_types: Vec<Dory2LayerKind>,
}

impl Dory2Config {
    /// Load from a HuggingFace checkpoint directory containing `config.json`.
    pub fn from_hf_dir(model_dir: &Path) -> Result<Self, String> {
        let path = model_dir.join("config.json");
        let txt = std::fs::read_to_string(&path)
            .map_err(|e| format!("read {}: {}", path.display(), e))?;
        let cfg: Self = serde_json::from_str(&txt)
            .map_err(|e| format!("parse {}: {}", path.display(), e))?;
        cfg.validate()?;
        Ok(cfg)
    }

    /// Load from GGUF v3 `dory2.*` KV metadata (matches `shan18/llama.cpp/src/models/dory2.cpp`).
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self, String> {
        let arch = gguf
            .arch()
            .ok_or_else(|| "GGUF missing general.architecture".to_string())?;
        if arch != "dory2" {
            return Err(format!("GGUF architecture '{}' is not 'dory2'", arch));
        }
        let req_usize = |k: &str| -> Result<usize, String> {
            gguf.get_kv(k)
                .and_then(|v| v.as_usize())
                .ok_or_else(|| format!("GGUF missing integer KV '{}'", k))
        };
        let req_f32 = |k: &str| -> Result<f32, String> {
            gguf.get_kv(k)
                .and_then(|v| v.as_f32())
                .ok_or_else(|| format!("GGUF missing float KV '{}'", k))
        };
        let req_str = |k: &str| -> Result<&str, String> {
            gguf.get_kv(k)
                .and_then(|v| v.as_str())
                .ok_or_else(|| format!("GGUF missing string KV '{}'", k))
        };

        let pattern = req_str("dory2.layer_pattern")?;
        let mut layer_types = Vec::with_capacity(pattern.len());
        for c in pattern.chars() {
            layer_types.push(Dory2LayerKind::from_pattern_char(c)?);
        }

        let n_input_layers = req_usize("dory2.input_layer_count")?;
        let n_recurrent_layers = req_usize("dory2.recurrent_layer_count")?;
        let n_output_layers = req_usize("dory2.output_layer_count")?;
        let num_hidden_layers = req_usize("dory2.block_count")?;

        let vocab_size = gguf
            .get_kv("dory2.vocab_size")
            .and_then(|v| v.as_usize())
            .or_else(|| {
                gguf.tensors
                    .get("token_embd.weight")
                    .and_then(|t| t.shape.first().copied())
            })
            .ok_or_else(|| "GGUF cannot determine vocab_size".to_string())?;

        let hidden_size = req_usize("dory2.embedding_length")?;
        let num_attention_heads = req_usize("dory2.attention.head_count")?;
        let num_key_value_heads = req_usize("dory2.attention.head_count_kv")?;
        let head_dim = gguf
            .get_kv("dory2.attention.key_length")
            .and_then(|v| v.as_usize())
            .unwrap_or(hidden_size / num_attention_heads);
        let intermediate_size = req_usize("dory2.feed_forward_length")?;

        let ssm_inner = req_usize("dory2.ssm.inner_size")?;
        let linear_num_value_heads = req_usize("dory2.ssm.time_step_rank")?;
        let linear_value_head_dim = ssm_inner / linear_num_value_heads;
        let linear_num_key_heads = req_usize("dory2.ssm.group_count")?;
        let linear_key_head_dim = req_usize("dory2.ssm.state_size")?;
        let linear_conv_kernel_dim = req_usize("dory2.ssm.conv_kernel")?;
        let linear_num_householder = req_usize("dory2.ssm.householder_count")?;

        let n_recurrent_loops = gguf
            .get_kv("dory2.num_loops")
            .and_then(|v| v.as_usize())
            .unwrap_or(4);
        let loop_conditioning_hidden_size = req_usize("dory2.loop_conditioning.hidden_size")?;
        let loop_conditioning_max_loops = req_usize("dory2.loop_conditioning.max_loops")?;
        let loop_adapter_rank = req_usize("dory2.loop_adapter_rank")?;
        let loop_input_mixing = gguf
            .get_kv("dory2.loop_input_mixing")
            .and_then(|v| v.as_bool())
            .ok_or_else(|| "GGUF missing bool KV 'dory2.loop_input_mixing'".to_string())?;
        let recurrent_kv_cache_mode = gguf
            .get_kv("dory2.recurrent_kv_cache_mode")
            .and_then(|v| v.as_str())
            .map(RecurrentKvMode::from_str_opt)
            .transpose()?
            .unwrap_or(RecurrentKvMode::PerLoop);

        let tie_word_embeddings = !gguf.tensors.contains_key("output.weight");
        let bos_token_id = gguf
            .get_kv("tokenizer.ggml.bos_token_id")
            .and_then(|v| v.as_u64())
            .unwrap_or(1) as u32;
        let eos_token_id = gguf
            .get_kv("tokenizer.ggml.eos_token_id")
            .and_then(|v| v.as_u64())
            .unwrap_or(11) as u32;
        let pad_token_id = gguf
            .get_kv("tokenizer.ggml.padding_token_id")
            .and_then(|v| v.as_u64())
            .unwrap_or(eos_token_id as u64) as u32;

        let cfg = Self {
            model_type: "dory2".to_string(),
            vocab_size,
            hidden_size,
            tie_word_embeddings,
            rms_norm_eps: req_f32("dory2.attention.layer_norm_rms_epsilon")?,
            max_position_embeddings: gguf
                .get_kv("dory2.context_length")
                .and_then(|v| v.as_usize())
                .unwrap_or(262_144),
            bos_token_id,
            eos_token_id,
            pad_token_id,
            num_hidden_layers,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            intermediate_size,
            hidden_act: "relu2".to_string(),
            linear_num_value_heads,
            linear_value_head_dim,
            linear_num_key_heads,
            linear_key_head_dim,
            linear_conv_kernel_dim,
            linear_num_householder,
            n_input_layers,
            n_recurrent_layers,
            n_output_layers,
            n_recurrent_loops,
            loop_conditioning_hidden_size,
            loop_conditioning_max_loops,
            loop_adapter_rank,
            loop_input_mixing,
            recurrent_kv_cache_mode,
            layer_types,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Detect & load Dory2Config from either a safetensors directory or a GGUF file/directory.
    pub fn load_from_path(path: &Path) -> Result<Self, String> {
        if path.is_dir() && path.join("config.json").is_file() {
            return Self::from_hf_dir(path);
        }
        let gguf = if path.is_file() {
            GgufFile::open(path)?
        } else {
            let mut ggufs: Vec<_> = std::fs::read_dir(path)
                .map_err(|e| format!("read_dir {}: {}", path.display(), e))?
                .flatten()
                .map(|e| e.path())
                .filter(|p| p.is_file() && p.extension().and_then(|e| e.to_str()) == Some("gguf"))
                .collect();
            ggufs.sort();
            if ggufs.len() != 1 {
                return Err(format!("cannot find config.json or unique .gguf in {}", path.display()));
            }
            GgufFile::open(&ggufs[0])?
        };
        Self::from_gguf(&gguf)
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.model_type != "dory2" {
            return Err(format!("expected model_type 'dory2', got '{}'", self.model_type));
        }
        if self.hidden_act != "relu2" {
            return Err(format!("Dory 2.0 requires hidden_act='relu2', got '{}'", self.hidden_act));
        }
        if self.n_input_layers + self.n_recurrent_layers + self.n_output_layers != self.num_hidden_layers {
            return Err(format!(
                "layer block counts {}+{}+{} != num_hidden_layers {}",
                self.n_input_layers, self.n_recurrent_layers, self.n_output_layers, self.num_hidden_layers
            ));
        }
        if self.layer_types.len() != self.num_hidden_layers {
            return Err(format!(
                "layer_types len {} != num_hidden_layers {}",
                self.layer_types.len(),
                self.num_hidden_layers
            ));
        }
        if self.num_attention_heads == 0
            || self.num_key_value_heads == 0
            || self.num_attention_heads % self.num_key_value_heads != 0
        {
            return Err(format!(
                "invalid GQA heads: q={} kv={}",
                self.num_attention_heads, self.num_key_value_heads
            ));
        }
        if self.linear_num_value_heads == 0
            || self.linear_num_key_heads == 0
            || self.linear_num_value_heads % self.linear_num_key_heads != 0
        {
            return Err(format!(
                "invalid GDP heads: hv={} hk={}",
                self.linear_num_value_heads, self.linear_num_key_heads
            ));
        }
        if self.linear_num_householder == 0 || self.linear_conv_kernel_dim < 2 {
            return Err(format!(
                "invalid GDP params: m={} conv_k={}",
                self.linear_num_householder, self.linear_conv_kernel_dim
            ));
        }
        if self.loop_conditioning_hidden_size == 0 || self.loop_conditioning_hidden_size % 2 != 0 {
            return Err(format!(
                "loop_conditioning_hidden_size must be positive even, got {}",
                self.loop_conditioning_hidden_size
            ));
        }
        if self.n_recurrent_loops == 0 || self.loop_conditioning_max_loops == 0 {
            return Err("loop counts must be > 0".to_string());
        }
        Ok(())
    }

    pub fn gdp_key_dim(&self) -> usize {
        self.linear_num_key_heads * self.linear_key_head_dim
    }

    pub fn gdp_value_dim(&self) -> usize {
        self.linear_num_value_heads * self.linear_value_head_dim
    }

    /// Total conv1d channels: `m * value_dim + (m + 1) * key_dim` (`= 11264` for Dory2.0-4B).
    pub fn gdp_conv_dim(&self) -> usize {
        let m = self.linear_num_householder;
        m * self.gdp_value_dim() + (m + 1) * self.gdp_key_dim()
    }

    /// Total fused GDP input projection output rows: `z + conv_dim + b + a` (`= 14720` for Dory2.0-4B).
    pub fn gdp_in_proj_dim(&self) -> usize {
        let m = self.linear_num_householder;
        self.gdp_value_dim() + self.gdp_conv_dim() + m * self.linear_num_value_heads + self.linear_num_value_heads
    }

    pub fn q_dim(&self) -> usize {
        self.num_attention_heads * self.head_dim
    }

    pub fn kv_dim(&self) -> usize {
        self.num_key_value_heads * self.head_dim
    }

    pub fn is_input_layer(&self, p: usize) -> bool {
        p < self.n_input_layers
    }

    pub fn is_recurrent_layer(&self, p: usize) -> bool {
        p >= self.n_input_layers && p < self.n_input_layers + self.n_recurrent_layers
    }

    pub fn is_output_layer(&self, p: usize) -> bool {
        p >= self.n_input_layers + self.n_recurrent_layers
    }

    pub fn is_conditioned_layer(&self, p: usize) -> bool {
        p >= self.n_input_layers
    }

    /// Row index into the precomputed conditioning tables for `(num_loops, step)`
    /// where `num_loops ∈ 1..=max_loops` and `step ∈ 0..=num_loops` (`step == num_loops` is output block).
    pub fn loop_table_row(num_loops: usize, step: usize) -> usize {
        debug_assert!(num_loops >= 1 && step <= num_loops);
        (num_loops - 1) * (num_loops + 2) / 2 + step
    }

    /// Total precomputed rows across `k = 1..=max_loops` (`= 14` when `max_loops = 4`).
    pub fn total_loop_table_rows(&self) -> usize {
        let m = self.n_recurrent_loops.max(self.loop_conditioning_max_loops);
        m * (m + 3) / 2
    }

    /// Build dense slot mappings for a given `(max_loops, kv_mode)`:
    /// returns `(n_gdp_slots, n_kv_slots, gdp_slot_map, kv_slot_map)`.
    ///
    /// - Input layers use loop slot `0`.
    /// - Recurrent layers use `loop_idx ∈ 0..max_loops` (KV shares slot `0` in `LastLoop` mode!).
    /// - Output layers use loop slot `0`.
    pub fn cache_layout(
        &self,
        max_loops: usize,
        kv_mode: RecurrentKvMode,
    ) -> Dory2CacheLayout {
        let mut gdp_slot = vec![vec![None; max_loops]; self.num_hidden_layers];
        let mut kv_slot = vec![vec![None; max_loops]; self.num_hidden_layers];
        let mut next_gdp = 0usize;
        let mut next_kv = 0usize;

        for p in 0..self.num_hidden_layers {
            let loops_for_gdp = if self.is_recurrent_layer(p) { max_loops } else { 1 };
            let loops_for_kv = if self.is_recurrent_layer(p) && kv_mode == RecurrentKvMode::PerLoop {
                max_loops
            } else {
                1
            };
            match self.layer_types[p] {
                Dory2LayerKind::LinearAttention => {
                    for l in 0..loops_for_gdp {
                        gdp_slot[p][l] = Some(next_gdp);
                        next_gdp += 1;
                    }
                }
                Dory2LayerKind::FullAttention => {
                    for l in 0..loops_for_kv {
                        kv_slot[p][l] = Some(next_kv);
                        next_kv += 1;
                    }
                    // In LastLoop mode, all loops of a recurrent attention layer share slot 0
                    if self.is_recurrent_layer(p) && kv_mode == RecurrentKvMode::LastLoop {
                        let shared = kv_slot[p][0];
                        for l in 1..max_loops {
                            kv_slot[p][l] = shared;
                        }
                    }
                }
                Dory2LayerKind::Mlp => {}
            }
        }

        Dory2CacheLayout {
            max_loops,
            kv_mode,
            n_gdp_slots: next_gdp,
            n_kv_slots: next_kv,
            gdp_slot,
            kv_slot,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Dory2CacheLayout {
    pub max_loops: usize,
    pub kv_mode: RecurrentKvMode,
    pub n_gdp_slots: usize,
    pub n_kv_slots: usize,
    /// `gdp_slot[physical_layer][loop_idx]` (loop_idx=0 for input/output layers).
    pub gdp_slot: Vec<Vec<Option<usize>>>,
    /// `kv_slot[physical_layer][loop_idx]` (shared across loops in `LastLoop` mode).
    pub kv_slot: Vec<Vec<Option<usize>>>,
}

impl Dory2CacheLayout {
    pub fn gdp_index(&self, p: usize, loop_idx: usize) -> usize {
        self.gdp_slot[p][loop_idx].expect("layer is not a GDP layer")
    }

    pub fn kv_index(&self, p: usize, loop_idx: usize) -> usize {
        self.kv_slot[p][loop_idx].expect("layer is not a FullAttention layer")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    pub(crate) fn canonical_dory2_4b_config() -> Dory2Config {
        let pat = "M-M-M*-M-M-M*-M-M-M*-M-M-M*-M-M-M*-M-M-M-M*-M-M-M-M-";
        assert_eq!(pat.len(), 52);
        Dory2Config {
            model_type: "dory2".to_string(),
            vocab_size: 131072,
            hidden_size: 3072,
            tie_word_embeddings: false,
            rms_norm_eps: 1e-5,
            max_position_embeddings: 262144,
            bos_token_id: 1,
            eos_token_id: 11,
            pad_token_id: 11,
            num_hidden_layers: 52,
            num_attention_heads: 24,
            num_key_value_heads: 8,
            head_dim: 128,
            intermediate_size: 12288,
            hidden_act: "relu2".to_string(),
            linear_num_value_heads: 96,
            linear_value_head_dim: 32,
            linear_num_key_heads: 8,
            linear_key_head_dim: 64,
            linear_conv_kernel_dim: 4,
            linear_num_householder: 3,
            n_input_layers: 14,
            n_recurrent_layers: 24,
            n_output_layers: 14,
            n_recurrent_loops: 4,
            loop_conditioning_hidden_size: 256,
            loop_conditioning_max_loops: 4,
            loop_adapter_rank: 256,
            loop_input_mixing: true,
            recurrent_kv_cache_mode: RecurrentKvMode::PerLoop,
            layer_types: pat
                .chars()
                .map(|c| Dory2LayerKind::from_pattern_char(c).unwrap())
                .collect(),
        }
    }

    #[test]
    fn canonical_4b_dims_and_cache_layout() {
        let cfg = canonical_dory2_4b_config();
        cfg.validate().unwrap();
        assert_eq!(cfg.gdp_key_dim(), 512);
        assert_eq!(cfg.gdp_value_dim(), 3072);
        assert_eq!(cfg.gdp_conv_dim(), 11264);
        assert_eq!(cfg.gdp_in_proj_dim(), 14720);
        assert_eq!(cfg.total_loop_table_rows(), 14);
        assert_eq!(Dory2Config::loop_table_row(1, 0), 0);
        assert_eq!(Dory2Config::loop_table_row(1, 1), 1);
        assert_eq!(Dory2Config::loop_table_row(2, 0), 2);
        assert_eq!(Dory2Config::loop_table_row(4, 4), 13);

        let per_loop = cfg.cache_layout(4, RecurrentKvMode::PerLoop);
        // 6 input + 11*4 recurrent + 6 output = 56 GDP slots
        assert_eq!(per_loop.n_gdp_slots, 56);
        // 2 input + 3*4 recurrent + 1 output = 15 KV slots
        assert_eq!(per_loop.n_kv_slots, 15);

        let last_loop = cfg.cache_layout(4, RecurrentKvMode::LastLoop);
        assert_eq!(last_loop.n_gdp_slots, 56);
        // 2 input + 3 shared recurrent + 1 output = 6 KV slots
        assert_eq!(last_loop.n_kv_slots, 6);
        assert_eq!(last_loop.kv_index(19, 0), last_loop.kv_index(19, 3));
    }
}
