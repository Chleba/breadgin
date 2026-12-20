//! Standard HuggingFace PEFT LoRA adapter loader & FP32-accumulated BF16 weight-space
//! merger for NemoChonk-Nano-95B (`mistral_large5`).
//!
//! Design goals:
//! - **Zero runtime decode penalty**: merges `W_live = round_bf16(f32(W_base) + scale * (B @ A))`
//!   in-place into existing GPU `DeviceBuf` buffers (including exact row slices of vertically
//!   fused `GdpWeights::w_in_fused` and `DsaMqaWeights::w_in_fused`). All GPU pointers stay
//!   unchanged, so captured CUDA Graphs, B=2 micro-batching, and MTP-3 stay 100% intact.
//! - **Zero extra disk space**: never writes a 59 GiB merged checkpoint copy to disk (only
//!   reads the ~30–100 MB PEFT adapter directory alongside the read-only base mmap).
//! - **Reversible live hot-swap**: tracks patched targets per stage and restores untouched
//!   base slices straight from the base `ConsolidatedShards` mmap before applying a new
//!   adapter or unloading back to stock base weights.
//! - **Full PEFT compatibility**: supports `r`, `lora_alpha`, `use_rslora`, heterogeneous
//!   `rank_pattern` & `alpha_pattern` (e.g. `r=24` DSA + `r=8` Shared Experts + `r=8` Latent
//!   MoE bottlenecks), `BF16` / `F16` / `F32` adapter tensors, and rejects quantized MXFP4
//!   routed expert targets with a clear diagnostic error.

use crate::nemochonk::config::NemoChonkConfig;
use crate::nemochonk::weights::{SlotKind, SlotPlan, N_SLOTS};
use crate::safetensors::{bf16_u16_to_f32, f32_to_bf16_u16, TensorMeta};
use memmap2::Mmap;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::path::{Path, PathBuf};

/// Parsed HuggingFace PEFT `adapter_config.json` (subset relevant to LoRA merging).
#[derive(Debug, Clone, Deserialize)]
pub struct PeftAdapterConfig {
    #[serde(default = "default_peft_type")]
    pub peft_type: String,
    #[serde(default = "default_r")]
    pub r: usize,
    #[serde(default = "default_alpha")]
    pub lora_alpha: f32,
    #[serde(default)]
    pub use_rslora: bool,
    #[serde(default)]
    pub rank_pattern: HashMap<String, usize>,
    #[serde(default)]
    pub alpha_pattern: HashMap<String, f32>,
    #[serde(default)]
    pub fan_in_fan_out: bool,
}

fn default_peft_type() -> String {
    "LORA".to_string()
}
fn default_r() -> usize {
    16
}
fn default_alpha() -> f32 {
    32.0
}

/// Canonical target matrix inside NemoChonk-Nano-95B that can be patched in BF16.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum LoraTarget {
    // --- GDP mixer (slots with kind G or F) ---
    GdpWq(usize),
    GdpWk(usize),
    GdpWv(usize),
    GdpWoGate(usize),
    GdpWDecay(usize),
    GdpWBeta(usize),
    GdpWo(usize),
    // --- DSA Sparse MQA mixer (slots with kind X) ---
    DsaWq(usize),
    DsaWk(usize),
    DsaWv(usize),
    DsaIdxWk(usize),
    DsaIdxWeightsProj(usize),
    DsaWo(usize),
    DsaIdxWqB(usize),
    // --- Dense FFN (slots with kind D: 1, 3, 69, 71) ---
    DenseW1(usize),
    DenseW2(usize),
    // --- Shortcut Latent MoE (slots with kind F or X) ---
    MoeSharedW1(usize),
    MoeSharedW2(usize),
    MoeDownProj(usize),
    MoeUpProj(usize),
    MoeGate(usize),
    // --- Optional Stage-3 MTP layer (`mtp_layers.0.*` / `mtp_linear`) ---
    MtpLinear,
    MtpDsaWq,
    MtpDsaWk,
    MtpDsaWv,
    MtpDsaIdxWk,
    MtpDsaIdxWeightsProj,
    MtpDsaWo,
    MtpDsaIdxWqB,
    MtpSharedW1,
    MtpSharedW2,
    MtpDownProj,
    MtpUpProj,
    MtpGate,
    // --- Optional Stage-3 LM head (`output.weight`) ---
    OutputHead,
}

impl LoraTarget {
    /// Pipeline stage (0..num_stages) owning this target tensor under arbitrary stage splits.
    pub fn stage_idx_with_splits(self, splits: &[usize]) -> usize {
        match self {
            LoraTarget::GdpWq(s)
            | LoraTarget::GdpWk(s)
            | LoraTarget::GdpWv(s)
            | LoraTarget::GdpWoGate(s)
            | LoraTarget::GdpWDecay(s)
            | LoraTarget::GdpWBeta(s)
            | LoraTarget::GdpWo(s)
            | LoraTarget::DsaWq(s)
            | LoraTarget::DsaWk(s)
            | LoraTarget::DsaWv(s)
            | LoraTarget::DsaIdxWk(s)
            | LoraTarget::DsaIdxWeightsProj(s)
            | LoraTarget::DsaWo(s)
            | LoraTarget::DsaIdxWqB(s)
            | LoraTarget::DenseW1(s)
            | LoraTarget::DenseW2(s)
            | LoraTarget::MoeSharedW1(s)
            | LoraTarget::MoeSharedW2(s)
            | LoraTarget::MoeDownProj(s)
            | LoraTarget::MoeUpProj(s)
            | LoraTarget::MoeGate(s) => SlotPlan::stage_of_slot_with(splits, s),
            LoraTarget::MtpLinear
            | LoraTarget::MtpDsaWq
            | LoraTarget::MtpDsaWk
            | LoraTarget::MtpDsaWv
            | LoraTarget::MtpDsaIdxWk
            | LoraTarget::MtpDsaIdxWeightsProj
            | LoraTarget::MtpDsaWo
            | LoraTarget::MtpDsaIdxWqB
            | LoraTarget::MtpSharedW1
            | LoraTarget::MtpSharedW2
            | LoraTarget::MtpDownProj
            | LoraTarget::MtpUpProj
            | LoraTarget::MtpGate
            | LoraTarget::OutputHead => splits.len() - 1,
        }
    }

    /// Pipeline stage (0..=3) owning this target tensor under PP4.
    pub fn stage_idx(self) -> usize {
        self.stage_idx_with_splits(&crate::nemochonk::weights::PP4_SPLITS)
    }

    /// Exact tensor name in `consolidated.safetensors.index.json` holding the base BF16 weights.
    pub fn base_tensor_name(self) -> String {
        match self {
            LoraTarget::GdpWq(s) | LoraTarget::DsaWq(s) => format!("layers.{}.attention.wq.weight", s),
            LoraTarget::GdpWk(s) | LoraTarget::DsaWk(s) => format!("layers.{}.attention.wk.weight", s),
            LoraTarget::GdpWv(s) | LoraTarget::DsaWv(s) => format!("layers.{}.attention.wv.weight", s),
            LoraTarget::GdpWoGate(s) => format!("layers.{}.attention.wo_gate.weight", s),
            LoraTarget::GdpWDecay(s) => format!("layers.{}.attention.w_decay.weight", s),
            LoraTarget::GdpWBeta(s) => format!("layers.{}.attention.w_beta.weight", s),
            LoraTarget::GdpWo(s) | LoraTarget::DsaWo(s) => format!("layers.{}.attention.wo.weight", s),
            LoraTarget::DsaIdxWk(s) => format!("layers.{}.attention.indexer.wk.weight", s),
            LoraTarget::DsaIdxWeightsProj(s) => {
                format!("layers.{}.attention.indexer.weights_proj.weight", s)
            }
            LoraTarget::DsaIdxWqB(s) => format!("layers.{}.attention.indexer.wq_b.weight", s),
            LoraTarget::DenseW1(s) => format!("layers.{}.ffn.ffn.w1.weight", s),
            LoraTarget::DenseW2(s) => format!("layers.{}.ffn.ffn.w2.weight", s),
            LoraTarget::MoeSharedW1(s) => format!("layers.{}.shared_experts.w1.weight", s),
            LoraTarget::MoeSharedW2(s) => format!("layers.{}.shared_experts.w2.weight", s),
            LoraTarget::MoeDownProj(s) => format!("layers.{}.routed_expert_down_proj.weight", s),
            LoraTarget::MoeUpProj(s) => format!("layers.{}.routed_expert_up_proj.weight", s),
            LoraTarget::MoeGate(s) => format!("layers.{}.gate.weight", s),
            LoraTarget::MtpLinear => "mtp_linear.weight".to_string(),
            LoraTarget::MtpDsaWq => "mtp_layers.0.attention.wq.weight".to_string(),
            LoraTarget::MtpDsaWk => "mtp_layers.0.attention.wk.weight".to_string(),
            LoraTarget::MtpDsaWv => "mtp_layers.0.attention.wv.weight".to_string(),
            LoraTarget::MtpDsaIdxWk => "mtp_layers.0.attention.indexer.wk.weight".to_string(),
            LoraTarget::MtpDsaIdxWeightsProj => {
                "mtp_layers.0.attention.indexer.weights_proj.weight".to_string()
            }
            LoraTarget::MtpDsaWo => "mtp_layers.0.attention.wo.weight".to_string(),
            LoraTarget::MtpDsaIdxWqB => "mtp_layers.0.attention.indexer.wq_b.weight".to_string(),
            LoraTarget::MtpSharedW1 => "mtp_layers.0.shared_experts.w1.weight".to_string(),
            LoraTarget::MtpSharedW2 => "mtp_layers.0.shared_experts.w2.weight".to_string(),
            LoraTarget::MtpDownProj => "mtp_layers.0.routed_expert_down_proj.weight".to_string(),
            LoraTarget::MtpUpProj => "mtp_layers.0.routed_expert_up_proj.weight".to_string(),
            LoraTarget::MtpGate => "mtp_layers.0.gate.weight".to_string(),
            LoraTarget::OutputHead => "output.weight".to_string(),
        }
    }

    /// Expected `[out_features, in_features]` shape for this weight matrix given `cfg`.
    pub fn expected_shape(self, cfg: &NemoChonkConfig) -> (usize, usize) {
        let d = cfg.dim;
        let q_gdp = cfg.gdp.n_qk_heads * cfg.gdp.qk_head_dim;
        let k_gdp = q_gdp * cfg.gdp.num_householder;
        let v_gdp = cfg.gdp.n_v_heads * cfg.gdp.v_head_dim * cfg.gdp.num_householder;
        let o_gdp = cfg.gdp.n_v_heads * cfg.gdp.v_head_dim;
        let h_gdp = cfg.gdp.n_v_heads;
        let b_gdp = h_gdp * cfg.gdp.num_householder;
        let q_dsa = cfg.n_heads * cfg.head_dim;
        let kv_dsa = cfg.n_kv_heads * cfg.head_dim;
        let idx_q = cfg.dsa.n_heads * cfg.dsa.head_dim;
        let idx_k = cfg.dsa.head_dim;
        let idx_h = cfg.dsa.n_heads;

        match self {
            LoraTarget::GdpWq(_) => (q_gdp, d),
            LoraTarget::GdpWk(_) => (k_gdp, d),
            LoraTarget::GdpWv(_) => (v_gdp, d),
            LoraTarget::GdpWoGate(_) => (o_gdp, d),
            LoraTarget::GdpWDecay(_) => (h_gdp, d),
            LoraTarget::GdpWBeta(_) => (b_gdp, d),
            LoraTarget::GdpWo(_) => (d, o_gdp),
            LoraTarget::DsaWq(_) | LoraTarget::MtpDsaWq => (q_dsa, d),
            LoraTarget::DsaWk(_) | LoraTarget::MtpDsaWk => (kv_dsa, d),
            LoraTarget::DsaWv(_) | LoraTarget::MtpDsaWv => (kv_dsa, d),
            LoraTarget::DsaIdxWk(_) | LoraTarget::MtpDsaIdxWk => (idx_k, d),
            LoraTarget::DsaIdxWeightsProj(_) | LoraTarget::MtpDsaIdxWeightsProj => (idx_h, d),
            LoraTarget::DsaWo(_) | LoraTarget::MtpDsaWo => (d, q_dsa),
            LoraTarget::DsaIdxWqB(_) | LoraTarget::MtpDsaIdxWqB => (idx_q, d),
            LoraTarget::DenseW1(_) => (cfg.hidden_dim, d),
            LoraTarget::DenseW2(_) => (d, cfg.hidden_dim),
            LoraTarget::MoeSharedW1(_) | LoraTarget::MtpSharedW1 => (cfg.moe.expert_hidden_dim, d),
            LoraTarget::MoeSharedW2(_) | LoraTarget::MtpSharedW2 => (d, cfg.moe.expert_hidden_dim),
            LoraTarget::MoeDownProj(_) | LoraTarget::MtpDownProj => (cfg.moe.expert_latent_dim, d),
            LoraTarget::MoeUpProj(_) | LoraTarget::MtpUpProj => (d, cfg.moe.expert_latent_dim),
            LoraTarget::MoeGate(_) | LoraTarget::MtpGate => (cfg.moe.num_experts, d),
            LoraTarget::MtpLinear => (d, 2 * d),
            LoraTarget::OutputHead => (cfg.vocab_size, d),
        }
    }

    /// If this target lives inside a vertically fused GPU matrix (`w_in_fused`),
    /// returns the starting row offset inside that fused buffer; otherwise `0`.
    pub fn fused_row_offset(self, cfg: &NemoChonkConfig) -> usize {
        let q_gdp = cfg.gdp.n_qk_heads * cfg.gdp.qk_head_dim;
        let k_gdp = q_gdp * cfg.gdp.num_householder;
        let v_gdp = cfg.gdp.n_v_heads * cfg.gdp.v_head_dim * cfg.gdp.num_householder;
        let o_gdp = cfg.gdp.n_v_heads * cfg.gdp.v_head_dim;
        let h_gdp = cfg.gdp.n_v_heads;

        let q_dsa = cfg.n_heads * cfg.head_dim;
        let kv_dsa = cfg.n_kv_heads * cfg.head_dim;
        let idx_k = cfg.dsa.head_dim;

        match self {
            // GdpWeights::w_in_fused = [wq; wk; wv; wo_gate; w_decay; w_beta]
            LoraTarget::GdpWq(_) => 0,
            LoraTarget::GdpWk(_) => q_gdp,
            LoraTarget::GdpWv(_) => q_gdp + k_gdp,
            LoraTarget::GdpWoGate(_) => q_gdp + k_gdp + v_gdp,
            LoraTarget::GdpWDecay(_) => q_gdp + k_gdp + v_gdp + o_gdp,
            LoraTarget::GdpWBeta(_) => q_gdp + k_gdp + v_gdp + o_gdp + h_gdp,
            // DsaMqaWeights::w_in_fused = [wq; wk; wv; idx_wk; idx_weights_proj]
            LoraTarget::DsaWq(_) | LoraTarget::MtpDsaWq => 0,
            LoraTarget::DsaWk(_) | LoraTarget::MtpDsaWk => q_dsa,
            LoraTarget::DsaWv(_) | LoraTarget::MtpDsaWv => q_dsa + kv_dsa,
            LoraTarget::DsaIdxWk(_) | LoraTarget::MtpDsaIdxWk => q_dsa + 2 * kv_dsa,
            LoraTarget::DsaIdxWeightsProj(_) | LoraTarget::MtpDsaIdxWeightsProj => {
                q_dsa + 2 * kv_dsa + idx_k
            }
            _ => 0,
        }
    }
}

/// One validated LoRA A/B pair ready for FP32-accumulated weight-space merge.
#[derive(Debug, Clone)]
pub struct LoraModuleDelta {
    pub module_name: String,
    pub target: LoraTarget,
    pub out_dim: usize,
    pub in_dim: usize,
    pub rank: usize,
    pub alpha: f32,
    pub scale: f32,
    /// `lora_A` in row-major `[rank, in_dim]` FP32.
    pub a: Vec<f32>,
    /// `lora_B` in row-major `[out_dim, rank]` FP32.
    pub b: Vec<f32>,
}

/// Public summary returned by `GET /v1/lora/status` and `POST /v1/lora/load`.
#[derive(Debug, Clone, Serialize)]
pub struct LoraStatus {
    pub loaded: bool,
    pub adapter_dir: Option<String>,
    pub num_targets: usize,
    pub total_lora_params: usize,
    pub ranks: Vec<usize>,
    pub use_rslora: bool,
    pub stage_counts: [usize; 4],
    pub load_ms: f64,
}

impl LoraStatus {
    pub fn empty() -> Self {
        Self {
            loaded: false,
            adapter_dir: None,
            num_targets: 0,
            total_lora_params: 0,
            ranks: Vec::new(),
            use_rslora: false,
            stage_counts: [0; 4],
            load_ms: 0.0,
        }
    }
}

/// Loaded, validated PEFT LoRA adapter ready to be applied across the 4 PP4 stages.
#[derive(Debug, Clone)]
pub struct LoraAdapter {
    pub adapter_dir: PathBuf,
    pub config: PeftAdapterConfig,
    pub modules: Vec<LoraModuleDelta>,
}

impl LoraAdapter {
    /// Load and validate a standard HuggingFace PEFT LoRA directory containing
    /// `adapter_config.json` and `adapter_model.safetensors`.
    pub fn load(adapter_dir: &Path, cfg: &NemoChonkConfig) -> Result<Self, String> {
        let cfg_path = adapter_dir.join("adapter_config.json");
        let cfg_txt = std::fs::read_to_string(&cfg_path)
            .map_err(|e| format!("read {}: {}", cfg_path.display(), e))?;
        let config: PeftAdapterConfig = serde_json::from_str(&cfg_txt)
            .map_err(|e| format!("parse {}: {}", cfg_path.display(), e))?;
        if !config.peft_type.eq_ignore_ascii_case("LORA") {
            return Err(format!(
                "unsupported peft_type '{}' in {} (only LORA is supported)",
                config.peft_type,
                cfg_path.display()
            ));
        }
        if config.fan_in_fan_out {
            return Err(format!(
                "fan_in_fan_out=true in {} is not supported (NemoChonk uses standard [out, in] Linear)",
                cfg_path.display()
            ));
        }

        let weights_path = adapter_dir.join("adapter_model.safetensors");
        let file = File::open(&weights_path)
            .map_err(|e| format!("open {}: {}", weights_path.display(), e))?;
        let mmap = unsafe {
            Mmap::map(&file).map_err(|e| format!("mmap {}: {}", weights_path.display(), e))?
        };
        if mmap.len() < 8 {
            return Err(format!("{} too small", weights_path.display()));
        }
        let hdr_len = u64::from_le_bytes(mmap[0..8].try_into().unwrap()) as usize;
        let data_start = 8 + hdr_len;
        if data_start > mmap.len() {
            return Err(format!("{} corrupt safetensors header", weights_path.display()));
        }
        let raw_hdr: serde_json::Value = serde_json::from_slice(&mmap[8..data_start])
            .map_err(|e| format!("parse header {}: {}", weights_path.display(), e))?;
        let hdr_obj = raw_hdr
            .as_object()
            .ok_or_else(|| format!("{} header is not a JSON object", weights_path.display()))?;

        // Pair up lora_A and lora_B tensors by canonical module path.
        let mut pairs: BTreeMap<String, (Option<TensorMeta>, Option<TensorMeta>)> = BTreeMap::new();
        for (raw_key, val) in hdr_obj {
            if raw_key == "__metadata__" {
                continue;
            }
            let meta: TensorMeta = serde_json::from_value(val.clone())
                .map_err(|e| format!("parse meta for '{}': {}", raw_key, e))?;
            let (mod_name, is_a) = parse_peft_lora_key(raw_key)?;
            let entry = pairs.entry(mod_name).or_insert((None, None));
            if is_a {
                if entry.0.replace(meta).is_some() {
                    return Err(format!("duplicate lora_A tensor for '{}'", raw_key));
                }
            } else if entry.1.replace(meta).is_some() {
                return Err(format!("duplicate lora_B tensor for '{}'", raw_key));
            }
        }

        if pairs.is_empty() {
            return Err(format!(
                "adapter {} contains zero LoRA A/B pairs",
                weights_path.display()
            ));
        }

        let plan = SlotPlan::from_canonical();
        let mut modules = Vec::with_capacity(pairs.len());
        for (mod_name, (a_opt, b_opt)) in pairs {
            let a_meta = a_opt.ok_or_else(|| format!("missing lora_A for '{}'", mod_name))?;
            let b_meta = b_opt.ok_or_else(|| format!("missing lora_B for '{}'", mod_name))?;
            let target = resolve_nemochonk_target(&mod_name, &plan)?;
            let (exp_out, exp_in) = target.expected_shape(cfg);

            if a_meta.shape.len() != 2 || b_meta.shape.len() != 2 {
                return Err(format!(
                    "LoRA '{}' must be 2D: got A={:?}, B={:?}",
                    mod_name, a_meta.shape, b_meta.shape
                ));
            }
            let r_a = a_meta.shape[0];
            let in_dim = a_meta.shape[1];
            let out_dim = b_meta.shape[0];
            let r_b = b_meta.shape[1];
            if r_a == 0 || r_a != r_b {
                return Err(format!(
                    "LoRA '{}' rank mismatch: A={:?}, B={:?}",
                    mod_name, a_meta.shape, b_meta.shape
                ));
            }
            if out_dim != exp_out || in_dim != exp_in {
                return Err(format!(
                    "LoRA '{}' shape mismatch: got [{} x {}], expected [{} x {}] for {}",
                    mod_name,
                    out_dim,
                    in_dim,
                    exp_out,
                    exp_in,
                    target.base_tensor_name()
                ));
            }

            let rank_cfg = resolve_pattern_usize(&mod_name, &config.rank_pattern, config.r);
            if !config.rank_pattern.is_empty() && rank_cfg != r_a {
                // Allow rank_pattern keyed by prefix/regex that didn't match suffix,
                // as long as tensor shapes are internally consistent; warn via stderr.
                eprintln!(
                    "[nemochonk-lora] note: '{}' tensor rank={} (config resolved rank={})",
                    mod_name, r_a, rank_cfg
                );
            }
            let alpha = resolve_pattern_f32(&mod_name, &config.alpha_pattern, config.lora_alpha);
            let scale = if config.use_rslora {
                alpha / (r_a as f32).sqrt()
            } else {
                alpha / (r_a as f32)
            };

            let a = decode_tensor_f32(&mmap, data_start, &a_meta, &format!("{}.lora_A", mod_name))?;
            let b = decode_tensor_f32(&mmap, data_start, &b_meta, &format!("{}.lora_B", mod_name))?;

            modules.push(LoraModuleDelta {
                module_name: mod_name,
                target,
                out_dim,
                in_dim,
                rank: r_a,
                alpha,
                scale,
                a,
                b,
            });
        }

        Ok(Self {
            adapter_dir: adapter_dir.to_path_buf(),
            config,
            modules,
        })
    }

    pub fn status(&self) -> LoraStatus {
        let mut stage_counts = [0usize; 4];
        let mut ranks: Vec<usize> = Vec::new();
        let mut total_params = 0usize;
        for m in &self.modules {
            stage_counts[m.target.stage_idx()] += 1;
            total_params += m.rank * (m.in_dim + m.out_dim);
            if !ranks.contains(&m.rank) {
                ranks.push(m.rank);
            }
        }
        ranks.sort_unstable();
        LoraStatus {
            loaded: true,
            adapter_dir: Some(self.adapter_dir.display().to_string()),
            num_targets: self.modules.len(),
            total_lora_params: total_params,
            ranks,
            use_rslora: self.config.use_rslora,
            stage_counts,
            load_ms: 0.0,
        }
    }

    /// Return all LoRA deltas owned by pipeline stage `stage_idx` under `num_stages` ∈ {1, 2, 4}.
    pub fn deltas_for_stage_with_depth(
        &self,
        stage_idx: usize,
        num_stages: usize,
    ) -> Result<Vec<&LoraModuleDelta>, String> {
        let splits = crate::nemochonk::weights::splits_for_num_stages(num_stages)?;
        Ok(self
            .modules
            .iter()
            .filter(|m| m.target.stage_idx_with_splits(splits) == stage_idx)
            .collect())
    }

    /// Return all LoRA deltas owned by pipeline stage `stage_idx` (PP4).
    pub fn deltas_for_stage(&self, stage_idx: usize) -> Vec<&LoraModuleDelta> {
        self.modules
            .iter()
            .filter(|m| m.target.stage_idx() == stage_idx)
            .collect()
    }
}

/// Strip PEFT wrapper prefixes and split a safetensors key into `(canonical_module, is_lora_A)`.
pub fn parse_peft_lora_key(raw_key: &str) -> Result<(String, bool), String> {
    let mut k = raw_key;
    for prefix in [
        "base_model.model.model.",
        "base_model.model.",
        "base_model.",
        "model.",
    ] {
        if let Some(stripped) = k.strip_prefix(prefix) {
            k = stripped;
            break;
        }
    }
    for suffix in [".lora_A.weight", ".lora_A.default.weight", ".lora_A"] {
        if let Some(mod_name) = k.strip_suffix(suffix) {
            return Ok((mod_name.to_string(), true));
        }
    }
    for suffix in [".lora_B.weight", ".lora_B.default.weight", ".lora_B"] {
        if let Some(mod_name) = k.strip_suffix(suffix) {
            return Ok((mod_name.to_string(), false));
        }
    }
    Err(format!(
        "unrecognized LoRA tensor key '{}' (expected *.lora_A.weight or *.lora_B.weight)",
        raw_key
    ))
}

/// Match PEFT `rank_pattern` / `alpha_pattern` keys (exact key or longest `.`-delimited suffix
/// or substring fallback, mirroring `peft.utils.other.get_pattern_key`).
fn resolve_pattern_usize(mod_name: &str, pattern: &HashMap<String, usize>, default: usize) -> usize {
    if let Some(&v) = pattern.get(mod_name) {
        return v;
    }
    let mut best: Option<(usize, usize)> = None;
    for (pat, &val) in pattern {
        let matched = mod_name == pat
            || mod_name.ends_with(&format!(".{}", pat))
            || mod_name.contains(pat.as_str());
        if matched && best.map(|(l, _)| pat.len() > l).unwrap_or(true) {
            best = Some((pat.len(), val));
        }
    }
    best.map(|(_, v)| v).unwrap_or(default)
}

fn resolve_pattern_f32(mod_name: &str, pattern: &HashMap<String, f32>, default: f32) -> f32 {
    if let Some(&v) = pattern.get(mod_name) {
        return v;
    }
    let mut best: Option<(usize, f32)> = None;
    for (pat, &val) in pattern {
        let matched = mod_name == pat
            || mod_name.ends_with(&format!(".{}", pat))
            || mod_name.contains(pat.as_str());
        if matched && best.map(|(l, _)| pat.len() > l).unwrap_or(true) {
            best = Some((pat.len(), val));
        }
    }
    best.map(|(_, v)| v).unwrap_or(default)
}

/// Map a canonical module name (e.g. `layers.5.attention.wq`, `layers.5.shared_experts.w1`,
/// `layers.5.routed_expert_down_proj`) to its exact `LoraTarget` and validate against `plan`.
pub fn resolve_nemochonk_target(mod_name: &str, plan: &SlotPlan) -> Result<LoraTarget, String> {
    if mod_name == "output" || mod_name == "lm_head" {
        return Ok(LoraTarget::OutputHead);
    }
    if mod_name == "mtp_linear" {
        return Ok(LoraTarget::MtpLinear);
    }
    if let Some(rest) = mod_name.strip_prefix("mtp_layers.0.") {
        return match rest {
            "attention.wq" => Ok(LoraTarget::MtpDsaWq),
            "attention.wk" => Ok(LoraTarget::MtpDsaWk),
            "attention.wv" => Ok(LoraTarget::MtpDsaWv),
            "attention.indexer.wk" => Ok(LoraTarget::MtpDsaIdxWk),
            "attention.indexer.weights_proj" => Ok(LoraTarget::MtpDsaIdxWeightsProj),
            "attention.wo" => Ok(LoraTarget::MtpDsaWo),
            "attention.indexer.wq_b" => Ok(LoraTarget::MtpDsaIdxWqB),
            "shared_experts.w1" => Ok(LoraTarget::MtpSharedW1),
            "shared_experts.w2" => Ok(LoraTarget::MtpSharedW2),
            "routed_expert_down_proj" => Ok(LoraTarget::MtpDownProj),
            "routed_expert_up_proj" => Ok(LoraTarget::MtpUpProj),
            "gate" => Ok(LoraTarget::MtpGate),
            other if other.starts_with("experts.") => Err(format!(
                "LoRA target '{}' touches quantized MXFP4 routed experts (unsupported; target BF16 shared_experts / routed_expert_{{down,up}}_proj / attention instead)",
                mod_name
            )),
            _ => Err(format!("unsupported MTP LoRA target '{}'", mod_name)),
        };
    }

    let rest = mod_name
        .strip_prefix("layers.")
        .ok_or_else(|| format!("unsupported LoRA module '{}'", mod_name))?;
    let dot = rest
        .find('.')
        .ok_or_else(|| format!("malformed layer LoRA module '{}'", mod_name))?;
    let slot: usize = rest[..dot]
        .parse()
        .map_err(|_| format!("invalid layer slot in '{}'", mod_name))?;
    if slot >= N_SLOTS {
        return Err(format!("layer slot {} out of range (0..{}) in '{}'", slot, N_SLOTS, mod_name));
    }
    let suffix = &rest[dot + 1..];
    let kind = plan.kinds[slot];

    if suffix.starts_with("experts.") {
        return Err(format!(
            "LoRA target '{}' touches quantized MXFP4 routed experts (unsupported; target BF16 DSA/GDP/shared_experts/routed_expert_{{down,up}}_proj instead)",
            mod_name
        ));
    }

    match (kind, suffix) {
        // GDP mixers (G and F slots)
        (SlotKind::Gdp | SlotKind::GdpMoe, "attention.wq") => Ok(LoraTarget::GdpWq(slot)),
        (SlotKind::Gdp | SlotKind::GdpMoe, "attention.wk") => Ok(LoraTarget::GdpWk(slot)),
        (SlotKind::Gdp | SlotKind::GdpMoe, "attention.wv") => Ok(LoraTarget::GdpWv(slot)),
        (SlotKind::Gdp | SlotKind::GdpMoe, "attention.wo_gate") => Ok(LoraTarget::GdpWoGate(slot)),
        (SlotKind::Gdp | SlotKind::GdpMoe, "attention.w_decay") => Ok(LoraTarget::GdpWDecay(slot)),
        (SlotKind::Gdp | SlotKind::GdpMoe, "attention.w_beta") => Ok(LoraTarget::GdpWBeta(slot)),
        (SlotKind::Gdp | SlotKind::GdpMoe, "attention.wo") => Ok(LoraTarget::GdpWo(slot)),
        // DSA Sparse MQA mixers (X slots)
        (SlotKind::FullDsaMoe, "attention.wq") => Ok(LoraTarget::DsaWq(slot)),
        (SlotKind::FullDsaMoe, "attention.wk") => Ok(LoraTarget::DsaWk(slot)),
        (SlotKind::FullDsaMoe, "attention.wv") => Ok(LoraTarget::DsaWv(slot)),
        (SlotKind::FullDsaMoe, "attention.indexer.wk") => Ok(LoraTarget::DsaIdxWk(slot)),
        (SlotKind::FullDsaMoe, "attention.indexer.weights_proj") => {
            Ok(LoraTarget::DsaIdxWeightsProj(slot))
        }
        (SlotKind::FullDsaMoe, "attention.wo") => Ok(LoraTarget::DsaWo(slot)),
        (SlotKind::FullDsaMoe, "attention.indexer.wq_b") => Ok(LoraTarget::DsaIdxWqB(slot)),
        // Dense FFN (D slots: 1, 3, 69, 71)
        (SlotKind::DenseFfn, "ffn.ffn.w1") => Ok(LoraTarget::DenseW1(slot)),
        (SlotKind::DenseFfn, "ffn.ffn.w2") => Ok(LoraTarget::DenseW2(slot)),
        // Shortcut Latent MoE (F and X slots)
        (SlotKind::GdpMoe | SlotKind::FullDsaMoe, "shared_experts.w1") => {
            Ok(LoraTarget::MoeSharedW1(slot))
        }
        (SlotKind::GdpMoe | SlotKind::FullDsaMoe, "shared_experts.w2") => {
            Ok(LoraTarget::MoeSharedW2(slot))
        }
        (SlotKind::GdpMoe | SlotKind::FullDsaMoe, "routed_expert_down_proj") => {
            Ok(LoraTarget::MoeDownProj(slot))
        }
        (SlotKind::GdpMoe | SlotKind::FullDsaMoe, "routed_expert_up_proj") => {
            Ok(LoraTarget::MoeUpProj(slot))
        }
        (SlotKind::GdpMoe | SlotKind::FullDsaMoe, "gate") => Ok(LoraTarget::MoeGate(slot)),
        _ => Err(format!(
            "unsupported LoRA target '{}' for slot {} (kind={:?})",
            mod_name, slot, kind
        )),
    }
}

/// Convert IEEE 754 binary16 (FP16) bits to FP32.
#[inline]
fn f16_u16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1f) as u32;
    let mant = (h & 0x03ff) as u32;
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            // Subnormal FP16 -> normalized FP32
            let mut m = mant;
            let mut e: i32 = -14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            sign | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7f80_0000 | (mant << 13)
    } else {
        sign | ((exp + 112) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

fn decode_tensor_f32(
    mmap: &Mmap,
    data_start: usize,
    meta: &TensorMeta,
    label: &str,
) -> Result<Vec<f32>, String> {
    let s = data_start + meta.data_offsets[0];
    let e = data_start + meta.data_offsets[1];
    if e > mmap.len() || s > e {
        return Err(format!("tensor '{}' offsets [{}, {}) out of bounds", label, s, e));
    }
    let bytes = &mmap[s..e];
    let n_elems: usize = meta.shape.iter().product();
    match meta.dtype.as_str() {
        "F32" => {
            if bytes.len() != n_elems * 4 {
                return Err(format!("tensor '{}' byte length mismatch", label));
            }
            let mut out = Vec::with_capacity(n_elems);
            for c in bytes.chunks_exact(4) {
                out.push(f32::from_le_bytes(c.try_into().unwrap()));
            }
            Ok(out)
        }
        "BF16" => {
            if bytes.len() != n_elems * 2 {
                return Err(format!("tensor '{}' byte length mismatch", label));
            }
            let mut out = Vec::with_capacity(n_elems);
            for c in bytes.chunks_exact(2) {
                out.push(bf16_u16_to_f32(u16::from_le_bytes(c.try_into().unwrap())));
            }
            Ok(out)
        }
        "F16" => {
            if bytes.len() != n_elems * 2 {
                return Err(format!("tensor '{}' byte length mismatch", label));
            }
            let mut out = Vec::with_capacity(n_elems);
            for c in bytes.chunks_exact(2) {
                out.push(f16_u16_to_f32(u16::from_le_bytes(c.try_into().unwrap())));
            }
            Ok(out)
        }
        other => Err(format!(
            "tensor '{}' unsupported dtype '{}' (expected BF16, F16, or F32)",
            label, other
        )),
    }
}

/// Compute `W_merged = round_bf16(f32(W_base) + scale * (B @ A))` in FP32, parallelized
/// across output rows via Rayon.
///
/// - `base_bf16`: raw little-endian BF16 bytes of `[out_dim, in_dim]`.
/// - Returns raw little-endian BF16 bytes of `[out_dim, in_dim]`.
pub fn merge_lora_bf16_slice(base_bf16: &[u8], delta: &LoraModuleDelta) -> Result<Vec<u8>, String> {
    let expected_bytes = delta.out_dim * delta.in_dim * 2;
    if base_bf16.len() != expected_bytes {
        return Err(format!(
            "base BF16 byte length {} != expected {} for '{}'",
            base_bf16.len(),
            expected_bytes,
            delta.module_name
        ));
    }

    let in_dim = delta.in_dim;
    let r = delta.rank;
    let scale = delta.scale;
    let a = &delta.a;
    let b = &delta.b;
    let row_bytes = in_dim * 2;

    let mut merged = vec![0u8; expected_bytes];
    merged
        .par_chunks_mut(row_bytes)
        .enumerate()
        .for_each(|(i, dst_row)| {
            let src_row = &base_bf16[i * row_bytes..(i + 1) * row_bytes];
            let b_row = &b[i * r..(i + 1) * r];
            // Pre-scale B[i, :] once per row and accumulate scale * sum_k B[i, k] * A[k, j]
            let mut acc = vec![0.0f32; in_dim];
            for k in 0..r {
                let bk = b_row[k] * scale;
                if bk == 0.0 {
                    continue;
                }
                let a_row = &a[k * in_dim..(k + 1) * in_dim];
                for j in 0..in_dim {
                    acc[j] += bk * a_row[j];
                }
            }
            for j in 0..in_dim {
                let u = u16::from_le_bytes([src_row[2 * j], src_row[2 * j + 1]]);
                let val = bf16_u16_to_f32(u) + acc[j];
                let out_u = f32_to_bf16_u16(val).to_le_bytes();
                dst_row[2 * j] = out_u[0];
                dst_row[2 * j + 1] = out_u[1];
            }
        });

    Ok(merged)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::safetensors::{bf16_bytes_to_f32_vec, f32_slice_to_bf16_bytes, round_bf16};
    use std::io::Write;

    fn test_config() -> NemoChonkConfig {
        let p = Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/nemochonk_params.json"
        ));
        let txt = std::fs::read_to_string(p).unwrap();
        NemoChonkConfig::from_json_str(&txt).unwrap()
    }

    fn write_safetensors(path: &Path, tensors: &[(&str, &str, &[usize], &[u8])]) {
        let mut header = serde_json::Map::new();
        let mut offset = 0usize;
        let mut payload = Vec::new();
        for &(name, dtype, shape, bytes) in tensors {
            let end = offset + bytes.len();
            header.insert(
                name.to_string(),
                serde_json::json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [offset, end]
                }),
            );
            payload.extend_from_slice(bytes);
            offset = end;
        }
        let hdr_bytes = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
        let mut f = File::create(path).unwrap();
        f.write_all(&(hdr_bytes.len() as u64).to_le_bytes()).unwrap();
        f.write_all(&hdr_bytes).unwrap();
        f.write_all(&payload).unwrap();
    }

    #[test]
    fn target_resolution_covers_all_bf16_families_and_rejects_mxfp4() {
        let plan = SlotPlan::from_canonical();
        let cfg = test_config();

        // Slot 0: GDP-only (G)
        assert_eq!(
            resolve_nemochonk_target("layers.0.attention.wq", &plan).unwrap(),
            LoraTarget::GdpWq(0)
        );
        assert_eq!(LoraTarget::GdpWk(0).fused_row_offset(&cfg), 3072);
        assert_eq!(LoraTarget::GdpWv(0).fused_row_offset(&cfg), 3072 + 9216);
        assert_eq!(
            LoraTarget::GdpWoGate(0).fused_row_offset(&cfg),
            3072 + 9216 + 4608
        );
        assert_eq!(
            LoraTarget::GdpWDecay(0).fused_row_offset(&cfg),
            3072 + 9216 + 4608 + 1536
        );
        assert_eq!(
            LoraTarget::GdpWBeta(0).fused_row_offset(&cfg),
            3072 + 9216 + 4608 + 1536 + 24
        );

        // Slot 1: Dense FFN (D)
        assert_eq!(
            resolve_nemochonk_target("layers.1.ffn.ffn.w1", &plan).unwrap(),
            LoraTarget::DenseW1(1)
        );
        assert_eq!(
            resolve_nemochonk_target("layers.1.ffn.ffn.w2", &plan).unwrap(),
            LoraTarget::DenseW2(1)
        );

        // Slot 5: Full DSA + Shortcut Latent MoE (X)
        assert_eq!(
            resolve_nemochonk_target("layers.5.attention.wq", &plan).unwrap(),
            LoraTarget::DsaWq(5)
        );
        assert_eq!(LoraTarget::DsaWk(5).fused_row_offset(&cfg), 4096);
        assert_eq!(LoraTarget::DsaWv(5).fused_row_offset(&cfg), 4096 + 256);
        assert_eq!(LoraTarget::DsaIdxWk(5).fused_row_offset(&cfg), 4096 + 512);
        assert_eq!(
            LoraTarget::DsaIdxWeightsProj(5).fused_row_offset(&cfg),
            4096 + 512 + 128
        );
        assert_eq!(
            resolve_nemochonk_target("layers.5.shared_experts.w1", &plan).unwrap(),
            LoraTarget::MoeSharedW1(5)
        );
        assert_eq!(
            resolve_nemochonk_target("layers.5.routed_expert_down_proj", &plan).unwrap(),
            LoraTarget::MoeDownProj(5)
        );
        assert_eq!(
            resolve_nemochonk_target("layers.5.routed_expert_up_proj", &plan).unwrap(),
            LoraTarget::MoeUpProj(5)
        );

        // Slot 6: Empty spacer (_) -> rejected
        assert!(resolve_nemochonk_target("layers.6.shared_experts.w1", &plan).is_err());

        // Quantized MXFP4 routed expert -> rejected with helpful error
        let err = resolve_nemochonk_target("layers.5.experts.0.w1", &plan).unwrap_err();
        assert!(err.contains("MXFP4"), "unexpected err: {}", err);
    }

    #[test]
    fn peft_key_parsing_and_merge_numerical_parity() {
        let (m, is_a) =
            parse_peft_lora_key("base_model.model.layers.5.attention.wq.lora_A.weight").unwrap();
        assert_eq!(m, "layers.5.attention.wq");
        assert!(is_a);
        let (m2, is_a2) =
            parse_peft_lora_key("layers.5.shared_experts.w2.lora_B.default.weight").unwrap();
        assert_eq!(m2, "layers.5.shared_experts.w2");
        assert!(!is_a2);

        // Exact FP32 reference merge check
        let out_dim = 4;
        let in_dim = 6;
        let rank = 2;
        let base_f32: Vec<f32> = (0..out_dim * in_dim)
            .map(|i| round_bf16((i as f32 - 10.0) * 0.125))
            .collect();
        let base_bf16 = f32_slice_to_bf16_bytes(&base_f32);
        let a: Vec<f32> = (0..rank * in_dim).map(|i| (i as f32 + 1.0) * 0.05).collect();
        let b: Vec<f32> = (0..out_dim * rank).map(|i| (i as f32 - 3.0) * 0.1).collect();
        let scale = 2.0f32;

        let delta = LoraModuleDelta {
            module_name: "layers.5.attention.wq".to_string(),
            target: LoraTarget::DsaWq(5),
            out_dim,
            in_dim,
            rank,
            alpha: 4.0,
            scale,
            a: a.clone(),
            b: b.clone(),
        };

        let merged_bytes = merge_lora_bf16_slice(&base_bf16, &delta).unwrap();
        let merged = bf16_bytes_to_f32_vec(&merged_bytes);

        for i in 0..out_dim {
            for j in 0..in_dim {
                let mut dot = 0.0f32;
                for k in 0..rank {
                    dot += b[i * rank + k] * a[k * in_dim + j];
                }
                let expected = round_bf16(base_f32[i * in_dim + j] + scale * dot);
                assert_eq!(
                    merged[i * in_dim + j], expected,
                    "mismatch at ({}, {})",
                    i, j
                );
            }
        }
    }

    #[test]
    fn peft_adapter_directory_roundtrip_with_rank_and_alpha_patterns() {
        let cfg = test_config();
        let tmp = std::env::temp_dir().join(format!(
            "nemochonk_lora_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        // Heterogeneous ranks: r=8 default (shared/latent), r=16 for DSA wq, rslora=false
        let adapter_cfg = serde_json::json!({
            "peft_type": "LORA",
            "r": 8,
            "lora_alpha": 16.0,
            "use_rslora": false,
            "rank_pattern": {
                "layers.5.attention.wq": 16
            },
            "alpha_pattern": {
                "layers.5.attention.wq": 32.0,
                "routed_expert_down_proj": 8.0
            }
        });
        std::fs::write(
            tmp.join("adapter_config.json"),
            serde_json::to_string_pretty(&adapter_cfg).unwrap(),
        )
        .unwrap();

        // Build BF16 A/B for layers.5.attention.wq ([4096, 3072], r=16) and
        // F32 A/B for layers.5.routed_expert_down_proj ([768, 3072], r=8)
        let a_wq = f32_slice_to_bf16_bytes(&vec![0.01f32; 16 * 3072]);
        let b_wq = f32_slice_to_bf16_bytes(&vec![0.02f32; 4096 * 16]);
        let a_dp: Vec<u8> = vec![0.03f32; 8 * 3072]
            .into_iter()
            .flat_map(|x| x.to_le_bytes())
            .collect();
        let b_dp: Vec<u8> = vec![0.04f32; 768 * 8]
            .into_iter()
            .flat_map(|x| x.to_le_bytes())
            .collect();

        write_safetensors(
            &tmp.join("adapter_model.safetensors"),
            &[
                (
                    "base_model.model.layers.5.attention.wq.lora_A.weight",
                    "BF16",
                    &[16, 3072],
                    &a_wq,
                ),
                (
                    "base_model.model.layers.5.attention.wq.lora_B.weight",
                    "BF16",
                    &[4096, 16],
                    &b_wq,
                ),
                (
                    "base_model.model.layers.5.routed_expert_down_proj.lora_A.weight",
                    "F32",
                    &[8, 3072],
                    &a_dp,
                ),
                (
                    "base_model.model.layers.5.routed_expert_down_proj.lora_B.weight",
                    "F32",
                    &[768, 8],
                    &b_dp,
                ),
            ],
        );

        let adapter = LoraAdapter::load(&tmp, &cfg).unwrap();
        assert_eq!(adapter.modules.len(), 2);
        let st = adapter.status();
        assert!(st.loaded);
        assert_eq!(st.num_targets, 2);
        assert_eq!(st.ranks, vec![8, 16]);
        assert_eq!(st.stage_counts, [2, 0, 0, 0]);

        let wq = adapter
            .modules
            .iter()
            .find(|m| m.target == LoraTarget::DsaWq(5))
            .unwrap();
        assert_eq!(wq.rank, 16);
        assert!((wq.scale - 2.0).abs() < 1e-6);

        let dp = adapter
            .modules
            .iter()
            .find(|m| m.target == LoraTarget::MoeDownProj(5))
            .unwrap();
        assert_eq!(dp.rank, 8);
        assert!((dp.scale - 1.0).abs() < 1e-6);

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
