//! Real-time Telemetry Hub & Modern Animated Web Dashboard (`/dashboard`, `/api/telemetry`).
//!
//! Zero external CDN dependencies (100% self-contained HTML + CSS + Canvas/SVG).
//! Zero hot-path decode overhead: GPU expert histograms are only read (~8 us/GPU) when a dashboard
//! client has actively polled within the last 5 seconds, and `nvidia-smi` runs on a 1.5s background timer.

use breadgin_engine::dory2::config::Dory2LayerKind;
use breadgin_engine::dory2::pool::Dory2ReplicaPool;
use breadgin_engine::dory2::trainer::Dory2TrainStatus;
use breadgin_engine::nemochonk::jepa::JepaStatus;
use breadgin_engine::nemochonk::lora::LoraStatus;
use breadgin_engine::nemochonk::pool::NemoChonkReplicaPool;
use breadgin_engine::pipeline::{now_epoch_ms, LayerMeta, LiveTelemetry, PipelineEngine, StageStaticMeta};
use infer_kit::orchestrator::{OrchestrationSnapshot, OrchestrationTracker};
use infer_kit::sandbox::{detect_sandbox_status, SandboxMode, SandboxStatus};
use serde::Serialize;
use std::collections::VecDeque;
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

#[derive(Debug, Clone, Serialize)]
pub struct GpuHwInfo {
    pub index: i32,
    pub name: String,
    pub mem_used_mib: u64,
    pub mem_total_mib: u64,
    pub util_pct: u64,
    pub temp_c: u64,
    pub power_w: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct HistoryPoint {
    pub ts_ms: u64,
    pub decode_tps: f64,
    pub prefill_tps: f64,
    pub active_reqs: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct StageLiveSnapshot {
    pub gpu_id: i32,
    pub replica_idx: usize,
    pub stage_in_replica: usize,
    pub pp_depth: usize,
    pub layer_start: usize,
    pub layer_end: usize,
    pub fixed_gib: f64,
    pub experts_gib: f64,
    pub total_hbm_gib: f64,
    pub has_vision: bool,
    pub has_dflash2: bool,
    pub phase: &'static str,
    pub active_now: bool,
    pub tokens_processed: u64,
    pub steps: u64,
    pub last_batch_s: usize,
    pub last_step_ms: f64,
    pub last_active_ms: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct ReplicaLiveSnapshot {
    pub replica_idx: usize,
    pub label: String,
    pub gpu_ids: Vec<i32>,
    pub stage_indices: Vec<usize>,
    pub slot_start: usize,
    pub slot_end: usize,
    pub active_requests: usize,
    pub slots_capacity: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct ModelArchSpecs {
    pub family_display: String,
    pub total_params: String,
    pub precision: String,
    pub hidden_size: usize,
    pub vocab_size: usize,
    pub num_layers: usize,
    pub num_arch_slots: usize,
    pub mixer_summary: String,
    pub moe_summary: String,
    pub vision_summary: String,
    pub spec_summary: String,
    pub extra_feature: String,
    pub supports_intelligence_tiers: bool,
    pub supports_lora: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct SlotLiveSnapshot {
    pub slot_id: usize,
    pub replica_idx: usize,
    pub phase: &'static str,
    pub seq_len: usize,
    pub max_seq: usize,
    pub cached_tokens: usize,
    pub cur_k: usize,
    pub decode_tps: f64,
    pub last_hit_kind: &'static str,
    pub live_cache_len: usize,
    pub ckpt0_cache_len: usize,
    pub ckpt1_cache_len: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct TopExpertItem {
    pub layer: usize,
    pub expert: usize,
    pub delta: u32,
    pub total: u32,
}

#[derive(Debug, Clone, Serialize)]
pub struct ExpertMatrixSnapshot {
    pub first_layer: usize,
    pub num_layers: usize,
    pub num_experts: usize,
    pub layer_ids: Vec<usize>,
    pub total_max: u32,
    pub delta_max: u32,
    pub cumulative: Vec<Vec<u32>>,
    pub delta: Vec<Vec<u32>>,
    pub top_live: Vec<TopExpertItem>,
    pub top_total: Vec<TopExpertItem>,
}

#[derive(Debug, Clone, Serialize)]
pub struct Dory2TelemetryExtra {
    pub default_loops: usize,
    pub kv_mode: String,
    pub spec_k: usize,
    pub cuda_graphs: bool,
    pub loops_requests: [u64; 4],
    pub loops_tokens: [u64; 4],
    pub spec_drafted: u64,
    pub spec_accepted: u64,
    pub spec_acceptance_pct: f64,
    pub train_status: Option<Dory2TrainStatus>,
}

#[derive(Debug, Clone, Serialize)]
pub struct TelemetryPayload {
    pub now_ms: u64,
    pub uptime_s: u64,
    pub family_id: &'static str,
    pub topology_label: String,
    pub pp_depth: usize,
    pub num_replicas: usize,
    pub model_name: String,
    pub spec_label: &'static str,
    pub arch_subtitle: String,
    pub model_specs: ModelArchSpecs,
    pub lora: Option<LoraStatus>,
    pub jepa: Option<JepaStatus>,
    pub replicas: Vec<ReplicaLiveSnapshot>,
    pub max_seq_len: usize,
    pub num_slots: usize,
    pub total_kv_tokens: usize,
    pub dflash2_enabled: bool,
    pub vision_enabled: bool,
    pub active_requests: usize,
    pub live_decode_tps: f64,
    pub live_prefill_tps: f64,
    pub peak_decode_tps: f64,
    pub last_decode_tps: f64,
    pub last_prefill_tps: f64,
    pub last_ttft_ms: f64,
    pub total_requests: u64,
    pub total_prompt_tokens: u64,
    pub total_prefilled_tokens: u64,
    pub total_cached_tokens: u64,
    pub total_generated_tokens: u64,
    pub cache_hits_live: u64,
    pub cache_hits_ckpt0: u64,
    pub cache_hits_ckpt1: u64,
    pub cache_misses: u64,
    pub dflash2_steps: u64,
    pub dflash2_accepted_drafts: u64,
    pub dflash2_mean_tok_per_step: f64,
    pub dflash2_active_now: bool,
    pub vision_images_encoded: u64,
    pub vision_last_ms: f64,
    pub vision_active_now: bool,
    pub deep_requests: u64,
    pub deep_candidates_run: u64,
    pub deep_consensus_skips: u64,
    pub deep_refinements: u64,
    pub total_vram_used_gib: f64,
    pub total_vram_capacity_gib: f64,
    pub total_gpu_power_w: f64,
    pub avg_gpu_temp_c: f64,
    pub max_gpu_temp_c: u64,
    pub avg_gpu_util_pct: f64,
    pub layers: Vec<LayerMeta>,
    pub stages: Vec<StageLiveSnapshot>,
    pub slots: Vec<SlotLiveSnapshot>,
    pub gpus: Vec<GpuHwInfo>,
    pub history: Vec<HistoryPoint>,
    pub experts: ExpertMatrixSnapshot,
    pub replica_experts: Vec<ExpertMatrixSnapshot>,
    pub orchestration: OrchestrationSnapshot,
    pub sandbox: SandboxStatus,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dory2: Option<Dory2TelemetryExtra>,
}

struct SamplerState {
    history: VecDeque<HistoryPoint>,
    live_decode_tps: f64,
    live_prefill_tps: f64,
    peak_decode_tps: f64,
    prev_experts: Vec<Vec<u32>>,
    last_experts: ExpertMatrixSnapshot,
    prev_rep_experts: Vec<Vec<Vec<u32>>>,
    last_rep_experts: Vec<ExpertMatrixSnapshot>,
    last_hist_read_ms: u64,
}

#[derive(Clone)]
enum DashboardSource {
    Glm(Arc<PipelineEngine>),
    NemoChonk(Arc<NemoChonkReplicaPool>),
    Dory2(Arc<Dory2ReplicaPool>),
}

impl DashboardSource {
    fn total_generated_tokens(&self) -> u64 {
        match self {
            Self::Glm(p) => p.telemetry.total_generated_tokens.load(Ordering::Relaxed),
            Self::NemoChonk(p) => p.telemetry.total_generated_tokens.load(Ordering::Relaxed),
            Self::Dory2(p) => p.telemetry.decode_tokens.load(Ordering::Relaxed),
        }
    }
    fn total_prefilled_tokens(&self) -> u64 {
        match self {
            Self::Glm(p) => p.telemetry.total_prefilled_tokens.load(Ordering::Relaxed),
            Self::NemoChonk(p) => p.telemetry.total_prefilled_tokens.load(Ordering::Relaxed),
            Self::Dory2(p) => p.telemetry.total_prefilled_tokens.load(Ordering::Relaxed),
        }
    }
    fn layers_meta(&self) -> Vec<LayerMeta> {
        match self {
            Self::Glm(p) => p.telemetry.layers_meta.clone(),
            Self::NemoChonk(p) => p.telemetry.layers_meta.clone(),
            Self::Dory2(p) => p
                .config
                .layer_types
                .iter()
                .enumerate()
                .map(|(i, k)| LayerMeta {
                    layer_idx: i,
                    gpu_id: p.replica_devs.first().copied().unwrap_or(0),
                    attn_type: match k {
                        Dory2LayerKind::LinearAttention => "gdp",
                        Dory2LayerKind::FullAttention => "gqa",
                        Dory2LayerKind::Mlp => "mlp",
                    },
                    mlp_type: match k {
                        Dory2LayerKind::Mlp => "dense",
                        _ => "none",
                    },
                    n_experts: 0,
                })
                .collect(),
        }
    }
    fn active_requests(&self) -> usize {
        match self {
            Self::Glm(p) => p.active_requests(),
            Self::NemoChonk(p) => p.active_requests(),
            Self::Dory2(p) => p.active_requests(),
        }
    }
    fn slot_cache_lengths(&self) -> Vec<(usize, usize, usize)> {
        match self {
            Self::Glm(p) => p.slot_cache_lengths(),
            Self::NemoChonk(p) => p.slot_cache_lengths(),
            Self::Dory2(p) => vec![(0, 0, 0); p.replica_devs.len()],
        }
    }
    fn read_expert_hist_by_replica(&self) -> Result<Vec<Vec<(usize, Vec<u32>)>>, String> {
        match self {
            Self::Glm(p) => Ok(vec![p.read_expert_hist()?]),
            Self::NemoChonk(p) => p.read_expert_hist_by_replica(),
            Self::Dory2(_) => Ok(Vec::new()),
        }
    }
    fn reset_telemetry(&self) -> Result<(), String> {
        match self {
            Self::Glm(p) => p.reset_telemetry(),
            Self::NemoChonk(p) => p.reset_telemetry(),
            Self::Dory2(p) => {
                p.reset_telemetry();
                Ok(())
            }
        }
    }
    fn num_slots(&self) -> usize {
        match self {
            Self::Glm(p) => p.num_slots,
            Self::NemoChonk(p) => p.num_slots,
            Self::Dory2(p) => p.replica_devs.len().max(1),
        }
    }
    fn max_seq_per_slot(&self) -> usize {
        match self {
            Self::Glm(p) => p.max_seq_per_slot,
            Self::NemoChonk(p) => p.max_seq_per_slot,
            Self::Dory2(p) => p.max_seq_len,
        }
    }
    fn total_kv_tokens(&self) -> usize {
        match self {
            Self::Glm(p) => p.total_kv_tokens,
            Self::NemoChonk(p) => p.num_slots * p.max_seq_per_slot,
            Self::Dory2(p) => p.replica_devs.len().max(1) * p.max_seq_len,
        }
    }
    fn spec_enabled(&self) -> bool {
        match self {
            Self::Glm(p) => p.has_dflash2 || p.has_mtp,
            Self::NemoChonk(p) => p.has_mtp,
            Self::Dory2(p) => p.spec_k > 0,
        }
    }
    fn vision_enabled(&self) -> bool {
        match self {
            Self::Glm(p) => p.vision_cfg.is_some(),
            Self::NemoChonk(p) => p.has_vision,
            Self::Dory2(_) => false,
        }
    }
    fn n_routed_experts(&self) -> usize {
        match self {
            Self::Glm(p) => p.tc.n_routed_experts.max(1),
            Self::NemoChonk(p) => p.config.moe.num_experts.max(1),
            Self::Dory2(_) => 0,
        }
    }
    fn family_id(&self) -> &'static str {
        match self {
            Self::Glm(p) if p.family_id == "qwen4" => "qwen4",
            Self::Glm(_) => "glm5",
            Self::NemoChonk(_) => "nemochonk",
            Self::Dory2(_) => "dory2",
        }
    }
    fn topology_label(&self) -> String {
        match self {
            Self::Glm(p) => {
                let n = p.telemetry.stages_meta.len().max(1);
                if n == 1 {
                    "1x GPU".to_string()
                } else {
                    format!("PP{}", n)
                }
            }
            Self::NemoChonk(p) => {
                let nr = p.replicas.len();
                let pp = p.replica_devs.first().map(|d| d.len()).unwrap_or(1);
                if nr > 1 && pp > 1 {
                    format!("{}x PP{}", nr, pp)
                } else if nr > 1 {
                    format!("{}x DP1", nr)
                } else if pp > 1 {
                    format!("PP{}", pp)
                } else {
                    "1x GPU".to_string()
                }
            }
            Self::Dory2(p) => {
                let nr = p.replica_devs.len().max(1);
                if nr > 1 {
                    format!("{}x DP1", nr)
                } else {
                    "1x GPU".to_string()
                }
            }
        }
    }
    fn pp_depth(&self) -> usize {
        match self {
            Self::Glm(p) => p.telemetry.stages_meta.len().max(1),
            Self::NemoChonk(p) => p.replica_devs.first().map(|d| d.len()).unwrap_or(1).max(1),
            Self::Dory2(_) => 1,
        }
    }
    fn num_replicas(&self) -> usize {
        match self {
            Self::Glm(_) => 1,
            Self::NemoChonk(p) => p.replicas.len().max(1),
            Self::Dory2(p) => p.replica_devs.len().max(1),
        }
    }
    fn slots_per_replica(&self) -> usize {
        match self {
            Self::Glm(p) => p.num_slots.max(1),
            Self::NemoChonk(p) => p.slots_per_replica.max(1),
            Self::Dory2(_) => 1,
        }
    }
    fn replicas_snapshot(&self) -> Vec<ReplicaLiveSnapshot> {
        match self {
            Self::Glm(p) => {
                let gpu_ids: Vec<i32> = p.telemetry.stages_meta.iter().map(|s| s.gpu_id).collect();
                let stage_indices: Vec<usize> = (0..p.telemetry.stages_meta.len()).collect();
                let label = if gpu_ids.len() <= 1 {
                    "Single-GPU Engine".to_string()
                } else {
                    format!("Pipeline (PP{})", gpu_ids.len())
                };
                vec![ReplicaLiveSnapshot {
                    replica_idx: 0,
                    label,
                    gpu_ids,
                    stage_indices,
                    slot_start: 0,
                    slot_end: p.num_slots,
                    active_requests: p.active_requests(),
                    slots_capacity: p.num_slots,
                }]
            }
            Self::NemoChonk(p) => {
                let pp = p.replica_devs.first().map(|d| d.len()).unwrap_or(1);
                p.replica_devs
                    .iter()
                    .enumerate()
                    .map(|(r_idx, devs)| {
                        let st_start = r_idx * pp;
                        let sl_start = r_idx * p.slots_per_replica;
                        let label = if p.replicas.len() == 1 {
                            format!("Replica 0 (PP{})", pp)
                        } else if pp == 1 {
                            format!("Replica {} (DP1 · GPU {})", r_idx, devs[0])
                        } else {
                            format!("Replica {} (PP{})", r_idx, pp)
                        };
                        ReplicaLiveSnapshot {
                            replica_idx: r_idx,
                            label,
                            gpu_ids: devs.clone(),
                            stage_indices: (st_start..st_start + devs.len()).collect(),
                            slot_start: sl_start,
                            slot_end: sl_start + p.slots_per_replica,
                            active_requests: p
                                .replicas
                                .get(r_idx)
                                .map(|r| r.active_requests())
                                .unwrap_or(0),
                            slots_capacity: p.slots_per_replica,
                        }
                    })
                    .collect()
            }
            Self::Dory2(p) => p
                .replica_devs
                .iter()
                .enumerate()
                .map(|(r_idx, &dev)| ReplicaLiveSnapshot {
                    replica_idx: r_idx,
                    label: format!("Replica {} (DP1 · GPU {})", r_idx, dev),
                    gpu_ids: vec![dev],
                    stage_indices: vec![r_idx],
                    slot_start: r_idx,
                    slot_end: r_idx + 1,
                    active_requests: p.telemetry.replica_active[r_idx].load(Ordering::Relaxed) as usize,
                    slots_capacity: 1,
                })
                .collect(),
        }
    }
    fn lora_status(&self) -> Option<LoraStatus> {
        match self {
            Self::Glm(_) => None,
            Self::NemoChonk(p) => Some(p.lora_status()),
            Self::Dory2(p) => {
                let d = p.lora_status();
                Some(LoraStatus {
                    loaded: d.loaded,
                    adapter_dir: d.adapter_dir,
                    num_targets: d.num_targets,
                    total_lora_params: 0,
                    ranks: if d.r > 0 { vec![d.r] } else { Vec::new() },
                    use_rslora: d.use_rslora,
                    stage_counts: [d.num_targets, 0, 0, 0],
                    load_ms: 0.0,
                })
            }
        }
    }
    fn jepa_status(&self) -> Option<JepaStatus> {
        match self {
            Self::Glm(_) => None,
            Self::NemoChonk(p) => Some(p.jepa_status()),
            Self::Dory2(p) => Some(p.jepa_status()),
        }
    }
    fn model_specs(&self) -> ModelArchSpecs {
        match self {
            Self::Glm(p) if p.family_id == "qwen4" => {
                let n_layers = p.tc.num_hidden_layers;
                let n_qsa = p.telemetry.layers_meta.iter().filter(|l| l.attn_type.eq_ignore_ascii_case("qsa")).count();
                let n_gdn = n_layers.saturating_sub(n_qsa);
                let n_moe = p.telemetry.layers_meta.iter().filter(|l| l.n_experts > 0).count();
                ModelArchSpecs {
                    family_display: "Qwen4-35B-A3B".to_string(),
                    total_params: "35B total / 3B active".to_string(),
                    precision: "W4A16 INT4 GPTQ + BF16 Mixers + FP8 PLE".to_string(),
                    hidden_size: p.tc.hidden_size,
                    vocab_size: p.tc.vocab_size,
                    num_layers: n_layers,
                    num_arch_slots: n_layers,
                    mixer_summary: format!("{} GDN Linear + {} QSA Sparse", n_gdn, n_qsa),
                    moe_summary: format!("{} MoE × {}E (top-8 + 1 shared)", n_moe, p.tc.n_routed_experts),
                    vision_summary: if p.vision_cfg.is_some() {
                        "BF16 Vision Tower".to_string()
                    } else {
                        "Disabled (--no-vision)".to_string()
                    },
                    spec_summary: if p.has_mtp {
                        format!("Native MTP (K={})", p.mtp_k)
                    } else if p.has_dflash2 {
                        "DFlash2 Sliding-Attn (K=3)".to_string()
                    } else {
                        "Disabled".to_string()
                    },
                    extra_feature: "19.07 GiB Pin-RAM UVA PLE N-Gram + Doorbell Decode".to_string(),
                    supports_intelligence_tiers: false,
                    supports_lora: false,
                }
            }
            Self::Glm(p) => {
                let n_layers = p.tc.num_hidden_layers;
                let n_dsa = p.telemetry.layers_meta.iter().filter(|l| l.attn_type.eq_ignore_ascii_case("dsa")).count();
                let n_kda = n_layers.saturating_sub(n_dsa);
                let n_moe = p.telemetry.layers_meta.iter().filter(|l| l.n_experts > 0).count();
                ModelArchSpecs {
                    family_display: "GLM-5.3-Flash".to_string(),
                    total_params: "W4A16 INT4 Sparse MoE".to_string(),
                    precision: "W4A16 Marlin MoE + BF16 KDA/DSA + BF16 ViT".to_string(),
                    hidden_size: p.tc.hidden_size,
                    vocab_size: p.tc.vocab_size,
                    num_layers: n_layers,
                    num_arch_slots: n_layers,
                    mixer_summary: format!("{} KDA Linear + {} DSA Sparse MLA", n_kda, n_dsa),
                    moe_summary: format!("{} MoE × {}E (top-8 + 1 shared)", n_moe, p.tc.n_routed_experts),
                    vision_summary: if p.vision_cfg.is_some() {
                        "24L BF16 ViT on GPU 0 (~15 ms)".to_string()
                    } else {
                        "Disabled (--no-vision)".to_string()
                    },
                    spec_summary: if p.has_dflash2 {
                        "DFlash2 Block-Diffusion (5L, K=7)".to_string()
                    } else {
                        "Disabled".to_string()
                    },
                    extra_feature: "4-Stream mHC + 3-Level Prefix Cache + 4-Tier Intelligence".to_string(),
                    supports_intelligence_tiers: true,
                    supports_lora: false,
                }
            }
            Self::NemoChonk(p) => {
                let n_blocks = p.telemetry.layers_meta.len();
                let n_dsa = p.telemetry.layers_meta.iter().filter(|l| l.attn_type.eq_ignore_ascii_case("dsa")).count();
                let n_gdp = n_blocks.saturating_sub(n_dsa);
                let n_moe = p.telemetry.layers_meta.iter().filter(|l| l.n_experts > 0).count();
                let vit_gpus: Vec<String> = p.replica_devs.iter().filter_map(|d| d.first().map(|g| format!("GPU {}", g))).collect();
                ModelArchSpecs {
                    family_display: "NemoChonk-Nano-95B".to_string(),
                    total_params: "95.2B total / 6.7B active".to_string(),
                    precision: "MXFP4 E2M1 MoE + BF16 Mixers + W4 Draft LM".to_string(),
                    hidden_size: p.config.dim,
                    vocab_size: p.config.vocab_size,
                    num_layers: n_blocks,
                    num_arch_slots: p.config.n_layers,
                    mixer_summary: format!("{} GDP (3-HH) + {} Global DSA MQA", n_gdp, n_dsa),
                    moe_summary: format!("{} Shortcut-MoE × {}E (top-{} + 1 shared)", n_moe, p.config.moe.num_experts, p.config.moe.num_experts_per_tok),
                    vision_summary: if p.has_vision {
                        format!("30L BF16 Pixtral ViT ({})", vit_gpus.join(", "))
                    } else {
                        "Disabled".to_string()
                    },
                    spec_summary: if p.has_mtp {
                        "Native MTP-3 + W4 Group-32 Draft LM Head".to_string()
                    } else {
                        "Disabled".to_string()
                    },
                    extra_feature: format!(
                        "{} Replica Pool · Shortcut-MoE ‖ Mixer Overlap · Live PEFT LoRA",
                        self.topology_label()
                    ),
                    supports_intelligence_tiers: false,
                    supports_lora: true,
                }
            }
            Self::Dory2(p) => {
                let n_layers = p.config.num_hidden_layers;
                let n_gdp = p.config.layer_types.iter().filter(|k| matches!(k, Dory2LayerKind::LinearAttention)).count();
                let n_gqa = p.config.layer_types.iter().filter(|k| matches!(k, Dory2LayerKind::FullAttention)).count();
                let n_mlp = p.config.layer_types.iter().filter(|k| matches!(k, Dory2LayerKind::Mlp)).count();
                ModelArchSpecs {
                    family_display: "Dory 2.0-4B (Looped Transformer)".to_string(),
                    total_params: "4.12B dense (52–124 virtual layers via k=1..4)".to_string(),
                    precision: "Pure BF16 (Safetensors & GGUF v3)".to_string(),
                    hidden_size: p.config.hidden_size,
                    vocab_size: p.config.vocab_size,
                    num_layers: n_layers,
                    num_arch_slots: p.config.n_input_layers + p.config.n_recurrent_layers * p.default_loops + p.config.n_output_layers,
                    mixer_summary: format!("{} GDP (3-HH) + {} NoPE GQA + {} ReLU² MLP", n_gdp, n_gqa, n_mlp),
                    moe_summary: format!("Dense Looped (14 in + 24 rec × k={} + 14 out · {:?})", p.default_loops, p.kv_mode),
                    vision_summary: "Text-Only".to_string(),
                    spec_summary: if p.spec_k > 0 {
                        format!("Native LoopDraft K={} (k=1 → k=2..4)", p.spec_k)
                    } else {
                        "Disabled".to_string()
                    },
                    extra_feature: format!(
                        "{} · CUDA Graphs {} · Latent JEPA v3 + Live PEFT LoRA",
                        self.topology_label(),
                        if p.use_cuda_graphs { "ON" } else { "OFF" }
                    ),
                    supports_intelligence_tiers: false,
                    supports_lora: true,
                }
            }
        }
    }
    fn spec_label(&self) -> &'static str {
        match self {
            Self::Glm(p) if p.has_mtp => "MTP",
            Self::Glm(_) => "DFlash2 K=7",
            Self::NemoChonk(_) => "MTP-3",
            Self::Dory2(_) => "LoopDraft",
        }
    }
    fn arch_subtitle(&self) -> String {
        match self {
            Self::Glm(p) if p.family_id == "qwen4" => "Real-time stage waves across GDN linear attention, QSA sparse attention, 256-expert MoE & MTP/DFlash2".to_string(),
            Self::Glm(_) => "Real-time stage waves across KDA linear attention, DSA sparse MLA, 288-expert MoE, Vision ViT & DFlash2".to_string(),
            Self::NemoChonk(_) => format!(
                "{} replica pool across GDP linear attention, Global DSA MQA, 512-expert MXFP4 Shortcut-MoE, Pixtral ViT & MTP-3",
                self.topology_label()
            ),
            Self::Dory2(p) => format!(
                "{} replica pool · Dory 2.0-4B Looped Transformer (14 in + 24 rec × k={} + 14 out) · 23 GDP + 23 ReLU² MLP + 6 NoPE GQA · {}",
                self.topology_label(),
                p.default_loops,
                if p.spec_k > 0 { format!("LoopDraft K={}", p.spec_k) } else { "Plain Decode".to_string() }
            ),
        }
    }
}

pub struct DashboardHub {
    source: DashboardSource,
    served_model_name: String,
    max_seq_len: usize,
    sandbox_mode: SandboxMode,
    gpu_hw: Arc<Mutex<Vec<GpuHwInfo>>>,
    sampler: Arc<Mutex<SamplerState>>,
    orchestrator: Arc<OrchestrationTracker>,
    last_viewer_ms: Arc<AtomicU64>,
    stop_flag: Arc<AtomicBool>,
}

impl DashboardHub {
    pub fn start(
        pipeline: Arc<PipelineEngine>,
        served_model_name: String,
        max_seq_len: usize,
        sandbox_mode: SandboxMode,
    ) -> Arc<Self> {
        Self::start_with_source(
            DashboardSource::Glm(pipeline),
            served_model_name,
            max_seq_len,
            sandbox_mode,
        )
    }

    pub fn start_nemochonk(
        pipeline: Arc<NemoChonkReplicaPool>,
        served_model_name: String,
        max_seq_len: usize,
        sandbox_mode: SandboxMode,
    ) -> Arc<Self> {
        Self::start_with_source(
            DashboardSource::NemoChonk(pipeline),
            served_model_name,
            max_seq_len,
            sandbox_mode,
        )
    }

    pub fn start_dory2(
        pool: Arc<Dory2ReplicaPool>,
        served_model_name: String,
        max_seq_len: usize,
        sandbox_mode: SandboxMode,
    ) -> Arc<Self> {
        Self::start_with_source(
            DashboardSource::Dory2(pool),
            served_model_name,
            max_seq_len,
            sandbox_mode,
        )
    }

    fn start_with_source(
        source: DashboardSource,
        served_model_name: String,
        max_seq_len: usize,
        sandbox_mode: SandboxMode,
    ) -> Arc<Self> {
        let n_experts = source.n_routed_experts();
        let moe_layer_ids: Vec<usize> = source
            .layers_meta()
            .iter()
            .filter(|l| l.n_experts > 0)
            .map(|l| l.layer_idx)
            .collect();
        let first_moe_layer = moe_layer_ids.first().copied().unwrap_or(0);
        let n_moe_layers = moe_layer_ids.len();

        let empty_mat = vec![vec![0u32; n_experts]; n_moe_layers];
        let n_reps = source.num_replicas().max(1);
        let empty_snap = ExpertMatrixSnapshot {
            first_layer: first_moe_layer,
            num_layers: n_moe_layers,
            num_experts: n_experts,
            layer_ids: moe_layer_ids.clone(),
            total_max: 0,
            delta_max: 0,
            cumulative: empty_mat.clone(),
            delta: empty_mat.clone(),
            top_live: Vec::new(),
            top_total: Vec::new(),
        };
        let gpu_hw = Arc::new(Mutex::new(poll_nvidia_smi()));
        let sampler = Arc::new(Mutex::new(SamplerState {
            history: VecDeque::with_capacity(64),
            live_decode_tps: 0.0,
            live_prefill_tps: 0.0,
            peak_decode_tps: 0.0,
            prev_experts: empty_mat.clone(),
            last_experts: empty_snap.clone(),
            prev_rep_experts: vec![empty_mat; n_reps],
            last_rep_experts: vec![empty_snap; n_reps],
            last_hist_read_ms: 0,
        }));
        let last_viewer_ms = Arc::new(AtomicU64::new(0));
        let stop_flag = Arc::new(AtomicBool::new(false));

        // 1. Background nvidia-smi poller (every 1.5s, never blocks HTTP handlers)
        {
            let hw_ref = gpu_hw.clone();
            let stop = stop_flag.clone();
            let _ = thread::Builder::new()
                .name("breadgin-smi-poll".into())
                .spawn(move || {
                    while !stop.load(Ordering::Relaxed) {
                        thread::sleep(Duration::from_millis(1500));
                        let snap = poll_nvidia_smi();
                        if !snap.is_empty() {
                            *hw_ref.lock().unwrap() = snap;
                        }
                    }
                });
        }

        // 2. Background 500ms speed sparkline & conditional expert-histogram sampler
        {
            let src = source.clone();
            let samp = sampler.clone();
            let viewer = last_viewer_ms.clone();
            let stop = stop_flag.clone();
            let _ = thread::Builder::new()
                .name("breadgin-tel-sampler".into())
                .spawn(move || {
                    let mut prev_gen = src.total_generated_tokens();
                    let mut prev_pre = src.total_prefilled_tokens();
                    let mut prev_t = std::time::Instant::now();
                    while !stop.load(Ordering::Relaxed) {
                        thread::sleep(Duration::from_millis(500));
                        let dt = prev_t.elapsed().as_secs_f64().max(0.1);
                        prev_t = std::time::Instant::now();
                        let now_ms = now_epoch_ms();

                        let cur_gen = src.total_generated_tokens();
                        let cur_pre = src.total_prefilled_tokens();
                        let d_gen = cur_gen.saturating_sub(prev_gen);
                        let d_pre = cur_pre.saturating_sub(prev_pre);
                        prev_gen = cur_gen;
                        prev_pre = cur_pre;

                        let dec_tps = d_gen as f64 / dt;
                        let pre_tps = d_pre as f64 / dt;
                        let active = src.active_requests();

                        // Only read GPU expert histograms if a browser dashboard tab polled in the last 5s!
                        let viewer_recent = now_ms.saturating_sub(viewer.load(Ordering::Relaxed)) <= 5000;
                        let new_hist = if viewer_recent {
                            src.read_expert_hist_by_replica().ok()
                        } else {
                            None
                        };

                        let mut g = samp.lock().unwrap();
                        g.live_decode_tps = dec_tps;
                        g.live_prefill_tps = pre_tps;
                        if dec_tps > g.peak_decode_tps {
                            g.peak_decode_tps = dec_tps;
                        }
                        if g.history.len() >= 60 {
                            g.history.pop_front();
                        }
                        g.history.push_back(HistoryPoint {
                            ts_ms: now_ms,
                            decode_tps: (dec_tps * 10.0).round() / 10.0,
                            prefill_tps: (pre_tps * 10.0).round() / 10.0,
                            active_reqs: active,
                        });

                        if let Some(rep_rows) = new_hist {
                            if !moe_layer_ids.is_empty() && n_experts > 0 {
                                update_expert_snapshots(&mut g, rep_rows, &moe_layer_ids, n_experts, now_ms);
                            }
                        }
                    }
                });
        }

        Arc::new(Self {
            source,
            served_model_name,
            max_seq_len,
            sandbox_mode,
            gpu_hw,
            sampler,
            orchestrator: OrchestrationTracker::new(),
            last_viewer_ms,
            stop_flag,
        })
    }

    pub fn orchestrator(&self) -> &Arc<OrchestrationTracker> {
        &self.orchestrator
    }

    pub fn snapshot(&self) -> TelemetryPayload {
        let now_ms = now_epoch_ms();
        self.last_viewer_ms.store(now_ms, Ordering::Relaxed);

        // If the browser just opened the page and no histogram has been read in >1s, grab one right away!
        let need_fresh_hist = {
            let g = self.sampler.lock().unwrap();
            g.last_experts.num_layers > 0
                && g.last_experts.num_experts > 0
                && now_ms.saturating_sub(g.last_hist_read_ms) > 1000
        };
        if need_fresh_hist {
            if let Ok(rep_rows) = self.source.read_expert_hist_by_replica() {
                let mut g = self.sampler.lock().unwrap();
                let layer_ids = g.last_experts.layer_ids.clone();
                let ne = g.last_experts.num_experts;
                update_expert_snapshots(&mut g, rep_rows, &layer_ids, ne, now_ms);
            }
        }

        let active_reqs = self.source.active_requests();
        let pp_depth = self.source.pp_depth();
        let (live_dec, live_pre, peak_dec, history, experts, replica_experts) = {
            let g = self.sampler.lock().unwrap();
            (
                (g.live_decode_tps * 10.0).round() / 10.0,
                (g.live_prefill_tps * 10.0).round() / 10.0,
                (g.peak_decode_tps * 10.0).round() / 10.0,
                g.history.iter().cloned().collect(),
                g.last_experts.clone(),
                g.last_rep_experts.clone(),
            )
        };
        let gpus = self.gpu_hw.lock().unwrap().clone();
        let total_vram_used_gib = (gpus.iter().map(|g| g.mem_used_mib).sum::<u64>() as f64) / 1024.0;
        let total_vram_capacity_gib =
            (gpus.iter().map(|g| g.mem_total_mib).sum::<u64>() as f64) / 1024.0;
        let total_gpu_power_w = gpus.iter().map(|g| g.power_w).sum::<f64>();
        let avg_gpu_temp_c = if gpus.is_empty() {
            0.0
        } else {
            gpus.iter().map(|g| g.temp_c as f64).sum::<f64>() / (gpus.len() as f64)
        };
        let max_gpu_temp_c = gpus.iter().map(|g| g.temp_c).max().unwrap_or(0);
        let avg_gpu_util_pct = if gpus.is_empty() {
            0.0
        } else {
            gpus.iter().map(|g| g.util_pct as f64).sum::<f64>() / (gpus.len() as f64)
        };

        if let DashboardSource::Dory2(pool) = &self.source {
            let dt = &pool.telemetry;
            let n_layers = pool.config.num_hidden_layers;
            let stages: Vec<StageLiveSnapshot> = pool
                .replica_devs
                .iter()
                .enumerate()
                .map(|(i, &gpu_id)| {
                    let last_ms = dt.replica_last_active_ms[i].load(Ordering::Relaxed);
                    let rep_act = dt.replica_active[i].load(Ordering::Relaxed) > 0;
                    let active_now = rep_act || now_ms.saturating_sub(last_ms) <= 900;
                    let phase_code = if active_now {
                        dt.replica_phase[i].load(Ordering::Relaxed)
                    } else {
                        0
                    };
                    StageLiveSnapshot {
                        gpu_id,
                        replica_idx: i,
                        stage_in_replica: 0,
                        pp_depth: 1,
                        layer_start: 0,
                        layer_end: n_layers,
                        fixed_gib: 8.24,
                        experts_gib: 0.0,
                        total_hbm_gib: 64.0,
                        has_vision: false,
                        has_dflash2: pool.spec_k > 0,
                        phase: match phase_code {
                            1 => "prefill",
                            2 => "decode",
                            _ => "idle",
                        },
                        active_now,
                        tokens_processed: dt.replica_tokens[i].load(Ordering::Relaxed),
                        steps: dt.replica_steps[i].load(Ordering::Relaxed),
                        last_batch_s: if active_now { 1 } else { 0 },
                        last_step_ms: (dt.replica_last_step_us[i].load(Ordering::Relaxed) as f64) / 1000.0,
                        last_active_ms: last_ms,
                    }
                })
                .collect();
            let slots: Vec<SlotLiveSnapshot> = pool
                .replica_devs
                .iter()
                .enumerate()
                .map(|(i, _)| {
                    let phase_code = dt.replica_phase[i].load(Ordering::Relaxed);
                    SlotLiveSnapshot {
                        slot_id: i,
                        replica_idx: i,
                        phase: match phase_code {
                            1 => "prefill",
                            2 => "decode",
                            _ => "idle",
                        },
                        seq_len: dt.replica_seq_len[i].load(Ordering::Relaxed),
                        max_seq: pool.max_seq_len,
                        cached_tokens: 0,
                        cur_k: pool.spec_k,
                        decode_tps: (dt.replica_last_tps_x10[i].load(Ordering::Relaxed) as f64) / 10.0,
                        last_hit_kind: "Fresh",
                        live_cache_len: 0,
                        ckpt0_cache_len: 0,
                        ckpt1_cache_len: 0,
                    }
                })
                .collect();

            let spec_rounds = dt.spec_rounds.load(Ordering::Relaxed);
            let spec_drafted = dt.spec_drafted.load(Ordering::Relaxed);
            let spec_accepted = dt.spec_accepted.load(Ordering::Relaxed);
            let spec_mean = if spec_rounds > 0 {
                1.0 + (spec_accepted as f64 / spec_rounds as f64)
            } else {
                0.0
            };
            let spec_acc_pct = if spec_drafted > 0 {
                ((spec_accepted as f64 / spec_drafted as f64) * 1000.0).round() / 10.0
            } else {
                0.0
            };
            let spec_active = now_ms.saturating_sub(dt.spec_last_active_ms.load(Ordering::Relaxed)) <= 900;
            let loops_requests = [
                dt.loops_requests[0].load(Ordering::Relaxed),
                dt.loops_requests[1].load(Ordering::Relaxed),
                dt.loops_requests[2].load(Ordering::Relaxed),
                dt.loops_requests[3].load(Ordering::Relaxed),
            ];
            let loops_tokens = [
                dt.loops_tokens[0].load(Ordering::Relaxed),
                dt.loops_tokens[1].load(Ordering::Relaxed),
                dt.loops_tokens[2].load(Ordering::Relaxed),
                dt.loops_tokens[3].load(Ordering::Relaxed),
            ];

            return TelemetryPayload {
                now_ms,
                uptime_s: now_ms.saturating_sub(dt.started_epoch_ms) / 1000,
                family_id: self.source.family_id(),
                topology_label: self.source.topology_label(),
                pp_depth: 1,
                num_replicas: self.source.num_replicas(),
                model_name: self.served_model_name.clone(),
                spec_label: self.source.spec_label(),
                arch_subtitle: self.source.arch_subtitle(),
                model_specs: self.source.model_specs(),
                lora: self.source.lora_status(),
                jepa: self.source.jepa_status(),
                replicas: self.source.replicas_snapshot(),
                max_seq_len: self.max_seq_len,
                num_slots: self.source.num_slots(),
                total_kv_tokens: self.source.total_kv_tokens(),
                dflash2_enabled: self.source.spec_enabled(),
                vision_enabled: false,
                active_requests: active_reqs,
                live_decode_tps: live_dec,
                live_prefill_tps: live_pre,
                peak_decode_tps: peak_dec,
                last_decode_tps: (dt.last_decode_tok_s_x100.load(Ordering::Relaxed) as f64) / 100.0,
                last_prefill_tps: (dt.last_prefill_tps_x10.load(Ordering::Relaxed) as f64) / 10.0,
                last_ttft_ms: (dt.last_ttft_ms_x10.load(Ordering::Relaxed) as f64) / 10.0,
                total_requests: dt.total_requests.load(Ordering::Relaxed),
                total_prompt_tokens: dt.prompt_tokens.load(Ordering::Relaxed),
                total_prefilled_tokens: dt.total_prefilled_tokens.load(Ordering::Relaxed),
                total_cached_tokens: 0,
                total_generated_tokens: dt.decode_tokens.load(Ordering::Relaxed),
                cache_hits_live: 0,
                cache_hits_ckpt0: 0,
                cache_hits_ckpt1: 0,
                cache_misses: dt.total_requests.load(Ordering::Relaxed),
                dflash2_steps: spec_rounds,
                dflash2_accepted_drafts: spec_accepted,
                dflash2_mean_tok_per_step: (spec_mean * 100.0).round() / 100.0,
                dflash2_active_now: spec_active,
                vision_images_encoded: 0,
                vision_last_ms: 0.0,
                vision_active_now: false,
                deep_requests: 0,
                deep_candidates_run: 0,
                deep_consensus_skips: 0,
                deep_refinements: 0,
                total_vram_used_gib: (total_vram_used_gib * 10.0).round() / 10.0,
                total_vram_capacity_gib: (total_vram_capacity_gib * 10.0).round() / 10.0,
                total_gpu_power_w: (total_gpu_power_w * 10.0).round() / 10.0,
                avg_gpu_temp_c: (avg_gpu_temp_c * 10.0).round() / 10.0,
                max_gpu_temp_c,
                avg_gpu_util_pct: (avg_gpu_util_pct * 10.0).round() / 10.0,
                layers: self.source.layers_meta(),
                stages,
                slots,
                gpus,
                history,
                experts,
                replica_experts,
                orchestration: self.orchestrator.snapshot(now_ms),
                sandbox: detect_sandbox_status(self.sandbox_mode),
                dory2: Some(Dory2TelemetryExtra {
                    default_loops: pool.default_loops,
                    kv_mode: format!("{:?}", pool.kv_mode),
                    spec_k: pool.spec_k,
                    cuda_graphs: pool.use_cuda_graphs,
                    loops_requests,
                    loops_tokens,
                    spec_drafted,
                    spec_accepted,
                    spec_acceptance_pct: spec_acc_pct,
                    train_status: Some(pool.train_status()),
                }),
            };
        }

        let tel: &Arc<LiveTelemetry> = match &self.source {
            DashboardSource::Glm(p) => &p.telemetry,
            DashboardSource::NemoChonk(p) => &p.telemetry,
            DashboardSource::Dory2(_) => unreachable!(),
        };
        let cache_lens = self.source.slot_cache_lengths();
        let slots_per_rep = self.source.slots_per_replica();
        let stages: Vec<StageLiveSnapshot> = tel
            .stages_meta
            .iter()
            .enumerate()
            .map(|(i, sm): (usize, &StageStaticMeta)| {
                let sa = &tel.stages[i];
                let last_ms = sa.last_active_ms.load(Ordering::Relaxed);
                let active_now = now_ms.saturating_sub(last_ms) <= 900;
                let phase_code = if active_now {
                    sa.phase.load(Ordering::Relaxed)
                } else {
                    0
                };
                StageLiveSnapshot {
                    gpu_id: sm.gpu_id,
                    replica_idx: i / pp_depth,
                    stage_in_replica: i % pp_depth,
                    pp_depth,
                    layer_start: sm.layer_start,
                    layer_end: sm.layer_end,
                    fixed_gib: (sm.fixed_gib * 100.0).round() / 100.0,
                    experts_gib: (sm.experts_gib * 100.0).round() / 100.0,
                    total_hbm_gib: (sm.total_hbm_gib * 100.0).round() / 100.0,
                    has_vision: sm.has_vision,
                    has_dflash2: sm.has_dflash2,
                    phase: match phase_code {
                        1 => "prefill",
                        2 => "decode",
                        3 => "vision",
                        4 => "dflash2",
                        _ => "idle",
                    },
                    active_now,
                    tokens_processed: sa.tokens_processed.load(Ordering::Relaxed),
                    steps: sa.steps.load(Ordering::Relaxed),
                    last_batch_s: sa.last_batch_s.load(Ordering::Relaxed),
                    last_step_ms: (sa.last_step_us.load(Ordering::Relaxed) as f64) / 1000.0,
                    last_active_ms: last_ms,
                }
            })
            .collect();

        let slots: Vec<SlotLiveSnapshot> = tel
            .slots
            .iter()
            .enumerate()
            .map(|(sid, sl)| {
                let (live_c, ckpt0_c, ckpt1_c) = cache_lens.get(sid).copied().unwrap_or((0, 0, 0));
                let phase_code = sl.phase.load(Ordering::Relaxed);
                let hit_code = sl.last_hit_kind.load(Ordering::Relaxed);
                SlotLiveSnapshot {
                    slot_id: sid,
                    replica_idx: sid / slots_per_rep,
                    phase: match phase_code {
                        1 => "prefill",
                        2 => "decode",
                        _ => "idle",
                    },
                    seq_len: sl.seq_len.load(Ordering::Relaxed),
                    max_seq: self.source.max_seq_per_slot(),
                    cached_tokens: sl.cached_tokens.load(Ordering::Relaxed),
                    cur_k: sl.cur_k.load(Ordering::Relaxed),
                    decode_tps: (sl.decode_tps_x10.load(Ordering::Relaxed) as f64) / 10.0,
                    last_hit_kind: match hit_code {
                        1 => "Live",
                        2 => "Ckpt[0]",
                        3 => "Ckpt[1]",
                        _ => "Miss",
                    },
                    live_cache_len: live_c,
                    ckpt0_cache_len: ckpt0_c,
                    ckpt1_cache_len: ckpt1_c,
                }
            })
            .collect();

        let df_steps = tel.dflash2_steps.load(Ordering::Relaxed);
        let df_acc = tel.dflash2_accepted_drafts.load(Ordering::Relaxed);
        let df_mean = if df_steps > 0 {
            1.0 + (df_acc as f64 / df_steps as f64)
        } else {
            0.0
        };
        let df_active = now_ms.saturating_sub(tel.dflash2_last_active_ms.load(Ordering::Relaxed)) <= 900;
        let vis_active = now_ms.saturating_sub(tel.vision_last_active_ms.load(Ordering::Relaxed)) <= 1500;

        TelemetryPayload {
            now_ms,
            uptime_s: now_ms.saturating_sub(tel.started_epoch_ms) / 1000,
            family_id: self.source.family_id(),
            topology_label: self.source.topology_label(),
            pp_depth,
            num_replicas: self.source.num_replicas(),
            model_name: self.served_model_name.clone(),
            spec_label: self.source.spec_label(),
            arch_subtitle: self.source.arch_subtitle(),
            model_specs: self.source.model_specs(),
            lora: self.source.lora_status(),
            jepa: self.source.jepa_status(),
            replicas: self.source.replicas_snapshot(),
            max_seq_len: self.max_seq_len,
            num_slots: self.source.num_slots(),
            total_kv_tokens: self.source.total_kv_tokens(),
            dflash2_enabled: self.source.spec_enabled(),
            vision_enabled: self.source.vision_enabled(),
            active_requests: active_reqs,
            live_decode_tps: live_dec,
            live_prefill_tps: live_pre,
            peak_decode_tps: peak_dec,
            last_decode_tps: (tel.last_decode_tps_x10.load(Ordering::Relaxed) as f64) / 10.0,
            last_prefill_tps: (tel.last_prefill_tps_x10.load(Ordering::Relaxed) as f64) / 10.0,
            last_ttft_ms: (tel.last_ttft_ms_x10.load(Ordering::Relaxed) as f64) / 10.0,
            total_requests: tel.total_requests.load(Ordering::Relaxed),
            total_prompt_tokens: tel.total_prompt_tokens.load(Ordering::Relaxed),
            total_prefilled_tokens: tel.total_prefilled_tokens.load(Ordering::Relaxed),
            total_cached_tokens: tel.total_cached_tokens.load(Ordering::Relaxed),
            total_generated_tokens: tel.total_generated_tokens.load(Ordering::Relaxed),
            cache_hits_live: tel.cache_hits_live.load(Ordering::Relaxed),
            cache_hits_ckpt0: tel.cache_hits_ckpt0.load(Ordering::Relaxed),
            cache_hits_ckpt1: tel.cache_hits_ckpt1.load(Ordering::Relaxed),
            cache_misses: tel.cache_misses.load(Ordering::Relaxed),
            dflash2_steps: df_steps,
            dflash2_accepted_drafts: df_acc,
            dflash2_mean_tok_per_step: (df_mean * 100.0).round() / 100.0,
            dflash2_active_now: df_active,
            vision_images_encoded: tel.vision_images_encoded.load(Ordering::Relaxed),
            vision_last_ms: (tel.vision_last_ms_x10.load(Ordering::Relaxed) as f64) / 10.0,
            vision_active_now: vis_active,
            deep_requests: tel.deep_requests.load(Ordering::Relaxed),
            deep_candidates_run: tel.deep_candidates_run.load(Ordering::Relaxed),
            deep_consensus_skips: tel.deep_consensus_skips.load(Ordering::Relaxed),
            deep_refinements: tel.deep_refinements.load(Ordering::Relaxed),
            total_vram_used_gib: (total_vram_used_gib * 10.0).round() / 10.0,
            total_vram_capacity_gib: (total_vram_capacity_gib * 10.0).round() / 10.0,
            total_gpu_power_w: (total_gpu_power_w * 10.0).round() / 10.0,
            avg_gpu_temp_c: (avg_gpu_temp_c * 10.0).round() / 10.0,
            max_gpu_temp_c,
            avg_gpu_util_pct: (avg_gpu_util_pct * 10.0).round() / 10.0,
            layers: tel.layers_meta.clone(),
            stages,
            slots,
            gpus,
            history,
            experts,
            replica_experts,
            orchestration: self.orchestrator.snapshot(now_ms),
            sandbox: detect_sandbox_status(self.sandbox_mode),
            dory2: None,
        }
    }

    pub fn reset(&self) -> Result<(), String> {
        self.source.reset_telemetry()?;
        self.orchestrator.reset();
        let mut g = self.sampler.lock().unwrap();
        g.peak_decode_tps = 0.0;
        g.history.clear();
        for row in &mut g.prev_experts {
            row.fill(0);
        }
        for row in &mut g.last_experts.cumulative {
            row.fill(0);
        }
        for row in &mut g.last_experts.delta {
            row.fill(0);
        }
        g.last_experts.total_max = 0;
        g.last_experts.delta_max = 0;
        g.last_experts.top_live.clear();
        g.last_experts.top_total.clear();
        for prev in &mut g.prev_rep_experts {
            for row in prev {
                row.fill(0);
            }
        }
        for snap in &mut g.last_rep_experts {
            for row in &mut snap.cumulative {
                row.fill(0);
            }
            for row in &mut snap.delta {
                row.fill(0);
            }
            snap.total_max = 0;
            snap.delta_max = 0;
            snap.top_live.clear();
            snap.top_total.clear();
        }
        Ok(())
    }
}

impl Drop for DashboardHub {
    fn drop(&mut self) {
        self.stop_flag.store(true, Ordering::Relaxed);
    }
}

fn build_expert_snapshot(
    prev_mat: &mut Vec<Vec<u32>>,
    rows: &[(usize, Vec<u32>)],
    layer_ids: &[usize],
    n_experts: usize,
) -> ExpertMatrixSnapshot {
    let n_layers = layer_ids.len();
    let first_layer = layer_ids.first().copied().unwrap_or(0);
    if prev_mat.len() != n_layers {
        *prev_mat = vec![vec![0u32; n_experts]; n_layers];
    }
    let mut cum = vec![vec![0u32; n_experts]; n_layers];
    let mut delta = vec![vec![0u32; n_experts]; n_layers];
    let mut total_max = 0u32;
    let mut delta_max = 0u32;
    let mut live_list: Vec<TopExpertItem> = Vec::new();
    let mut total_list: Vec<TopExpertItem> = Vec::new();

    for (layer_idx, counts) in rows {
        let Some(r) = layer_ids.iter().position(|&id| id == *layer_idx) else {
            continue;
        };
        let prev_row = &prev_mat[r];
        for (e, &c) in counts.iter().take(n_experts).enumerate() {
            let d = c.saturating_sub(prev_row[e]);
            cum[r][e] = c;
            delta[r][e] = d;
            if c > total_max {
                total_max = c;
            }
            if d > delta_max {
                delta_max = d;
            }
            if d > 0 {
                live_list.push(TopExpertItem {
                    layer: *layer_idx,
                    expert: e,
                    delta: d,
                    total: c,
                });
            }
            if c > 0 {
                total_list.push(TopExpertItem {
                    layer: *layer_idx,
                    expert: e,
                    delta: d,
                    total: c,
                });
            }
        }
    }

    live_list.sort_by(|a, b| b.delta.cmp(&a.delta).then_with(|| b.total.cmp(&a.total)));
    live_list.truncate(12);
    total_list.sort_by(|a, b| b.total.cmp(&a.total));
    total_list.truncate(12);

    *prev_mat = cum.clone();
    ExpertMatrixSnapshot {
        first_layer,
        num_layers: n_layers,
        num_experts: n_experts,
        layer_ids: layer_ids.to_vec(),
        total_max,
        delta_max,
        cumulative: cum,
        delta,
        top_live: live_list,
        top_total: total_list,
    }
}

fn update_expert_snapshots(
    g: &mut SamplerState,
    rep_rows: Vec<Vec<(usize, Vec<u32>)>>,
    layer_ids: &[usize],
    n_experts: usize,
    now_ms: u64,
) {
    let n_reps = rep_rows.len().max(1);
    let n_layers = layer_ids.len();
    if g.prev_rep_experts.len() != n_reps {
        g.prev_rep_experts = vec![vec![vec![0u32; n_experts]; n_layers]; n_reps];
    }

    let mut merged: std::collections::BTreeMap<usize, Vec<u32>> = std::collections::BTreeMap::new();
    let mut rep_snaps = Vec::with_capacity(n_reps);
    for (r_idx, rows) in rep_rows.iter().enumerate() {
        rep_snaps.push(build_expert_snapshot(
            &mut g.prev_rep_experts[r_idx],
            rows,
            layer_ids,
            n_experts,
        ));
        for (layer_idx, counts) in rows {
            merged
                .entry(*layer_idx)
                .and_modify(|acc| {
                    for (a, &b) in acc.iter_mut().zip(counts.iter()) {
                        *a = a.saturating_add(b);
                    }
                })
                .or_insert_with(|| counts.clone());
        }
    }
    let combined_rows: Vec<(usize, Vec<u32>)> = merged.into_iter().collect();
    g.last_experts = build_expert_snapshot(&mut g.prev_experts, &combined_rows, layer_ids, n_experts);
    g.last_rep_experts = rep_snaps;
    g.last_hist_read_ms = now_ms;
}

fn poll_nvidia_smi() -> Vec<GpuHwInfo> {
    let out = match Command::new("nvidia-smi")
        .args([
            "--query-gpu=index,name,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw",
            "--format=csv,noheader,nounits",
        ])
        .output()
    {
        Ok(o) if o.status.success() => o,
        _ => return Vec::new(),
    };
    let text = String::from_utf8_lossy(&out.stdout);
    let mut res = Vec::new();
    for line in text.lines() {
        let parts: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
        if parts.len() < 7 {
            continue;
        }
        let idx = parts[0].parse::<i32>().unwrap_or(0);
        let name = parts[1].to_string();
        let mem_used = parts[2].parse::<f64>().unwrap_or(0.0) as u64;
        let mem_total = parts[3].parse::<f64>().unwrap_or(0.0) as u64;
        let util = parts[4].parse::<f64>().unwrap_or(0.0) as u64;
        let temp = parts[5].parse::<f64>().unwrap_or(0.0) as u64;
        let power = parts[6].parse::<f64>().unwrap_or(0.0);
        res.push(GpuHwInfo {
            index: idx,
            name,
            mem_used_mib: mem_used,
            mem_total_mib: mem_total,
            util_pct: util,
            temp_c: temp,
            power_w: (power * 10.0).round() / 10.0,
        });
    }
    res
}

pub const DASHBOARD_HTML: &str = r##"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>BreadGin · Live Neural Engine Dashboard &amp; 3D Atlas</title>
<style>
  :root {
    --bg: #06080f;
    --bg2: #0c1222;
    --card: rgba(14, 20, 36, 0.78);
    --card-solid: #0d1323;
    --card-border: rgba(148, 163, 184, 0.15);
    --text: #e8eefc;
    --muted: #8b9bb8;
    --cyan: #22d3ee;
    --teal: #2dd4bf;
    --emerald: #10b981;
    --violet: #a78bfa;
    --fuchsia: #e879f9;
    --amber: #f59e0b;
    --rose: #f43f5e;
    --blue: #3b82f6;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    background:
      radial-gradient(1200px 640px at 14% -8%, rgba(34,211,238,0.12), transparent 60%),
      radial-gradient(960px 520px at 88% -4%, rgba(167,139,250,0.13), transparent 55%),
      radial-gradient(900px 500px at 50% 105%, rgba(16,185,129,0.07), transparent 60%),
      linear-gradient(180deg, #05070e 0%, #090e1c 100%);
    color: var(--text);
    font-family: Inter, ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    min-height: 100vh;
    padding: 18px 22px 44px;
    -webkit-font-smoothing: antialiased;
  }
  .wrap { max-width: 1580px; margin: 0 auto; display: flex; flex-direction: column; gap: 16px; }

  /* Header */
  header {
    display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 14px;
    padding: 14px 20px;
    background: var(--card); backdrop-filter: blur(16px);
    border: 1px solid var(--card-border); border-radius: 16px;
    box-shadow: 0 14px 40px rgba(0,0,0,0.38);
  }
  .brand { display: flex; align-items: center; gap: 12px; }
  .logo-dot {
    width: 12px; height: 12px; border-radius: 50%; background: var(--emerald);
    box-shadow: 0 0 14px var(--emerald); animation: pulseDot 2s infinite; flex-shrink: 0;
  }
  .logo-dot.busy { background: var(--cyan); box-shadow: 0 0 18px var(--cyan); animation: pulseDot 0.65s infinite; }
  @keyframes pulseDot {
    0%, 100% { transform: scale(1); opacity: 1; }
    50% { transform: scale(1.34); opacity: 0.62; }
  }
  .brand h1 { font-size: 18px; font-weight: 800; letter-spacing: -0.02em; }
  .brand h1 span { color: var(--cyan); font-weight: 600; }
  .sub { font-size: 12px; color: var(--muted); margin-top: 2px; font-variant-numeric: tabular-nums; }
  .pills { display: flex; align-items: center; gap: 7px; flex-wrap: wrap; }
  .pill {
    font-size: 11px; font-weight: 600; padding: 4px 10px; border-radius: 999px;
    border: 1px solid rgba(148,163,184,0.2); background: rgba(15,23,42,0.75); color: #cbd5e1;
    white-space: nowrap;
  }
  .pill.on { border-color: rgba(34,211,238,0.4); color: var(--cyan); background: rgba(34,211,238,0.09); }
  .pill.green { border-color: rgba(16,185,129,0.45); color: #6ee7b7; background: rgba(16,185,129,0.11); }
  .pill.violet { border-color: rgba(167,139,250,0.42); color: #ddd6fe; background: rgba(167,139,250,0.11); }
  .pill.amber { border-color: rgba(245,158,11,0.45); color: #fde68a; background: rgba(245,158,11,0.11); }
  .pill.rose { border-color: rgba(244,63,94,0.45); color: #fda4af; background: rgba(244,63,94,0.11); }
  .controls { display: flex; align-items: center; gap: 7px; flex-wrap: wrap; }
  button.btn {
    cursor: pointer; font-size: 11.5px; font-weight: 600; padding: 6px 11px; border-radius: 9px;
    border: 1px solid var(--card-border); background: rgba(30,41,59,0.72); color: var(--text);
    transition: all 0.16s ease; white-space: nowrap;
  }
  button.btn:hover { border-color: rgba(34,211,238,0.55); background: rgba(34,211,238,0.14); }
  button.btn.active { border-color: var(--cyan); color: var(--cyan); background: rgba(34,211,238,0.15); box-shadow: 0 0 14px rgba(34,211,238,0.15); }
  button.btn.violet-active { border-color: var(--violet); color: #ddd6fe; background: rgba(167,139,250,0.18); }

  /* Card Base */
  .card {
    background: var(--card); backdrop-filter: blur(14px);
    border: 1px solid var(--card-border); border-radius: 16px;
    padding: 15px 17px; position: relative; overflow: hidden;
    box-shadow: 0 10px 32px rgba(0,0,0,0.3);
  }
  .sec-head {
    display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 10px;
    margin-bottom: 12px;
  }
  .sec-title { font-size: 14px; font-weight: 700; letter-spacing: -0.01em; display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  .sec-sub { font-size: 12px; color: var(--muted); }

  /* Hero KPI Grid (8 cards: 4x2 desktop) */
  .kpi-grid { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; }
  @media (max-width: 1180px) { .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
  @media (max-width: 600px) { .kpi-grid { grid-template-columns: 1fr; } }
  .kpi-card {
    background: var(--card); backdrop-filter: blur(14px);
    border: 1px solid var(--card-border); border-radius: 14px;
    padding: 13px 16px; position: relative; overflow: hidden;
    box-shadow: 0 8px 26px rgba(0,0,0,0.26);
  }
  .kpi-label { font-size: 10.5px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); display: flex; justify-content: space-between; align-items: center; }
  .kpi-val {
    font-size: 26px; font-weight: 800; letter-spacing: -0.03em; margin-top: 5px;
    font-variant-numeric: tabular-nums; display: flex; align-items: baseline; gap: 6px;
  }
  .kpi-unit { font-size: 12px; font-weight: 600; color: var(--muted); }
  .kpi-sub { font-size: 11.5px; color: var(--muted); margin-top: 5px; font-variant-numeric: tabular-nums; }
  .c-cyan { color: var(--cyan); }
  .c-emerald { color: var(--emerald); }
  .c-violet { color: var(--violet); }
  .c-amber { color: var(--amber); }
  .c-rose { color: var(--rose); }

  /* ===================================================================== */
  /* INTERACTIVE 3D NEURAL ENGINE ATLAS STUDIO                             */
  /* ===================================================================== */
  .atlas-card {
    padding: 16px 18px;
    background:
      radial-gradient(700px 400px at 20% 0%, rgba(34,211,238,0.08), transparent 60%),
      radial-gradient(600px 380px at 85% 100%, rgba(167,139,250,0.09), transparent 60%),
      rgba(10, 15, 29, 0.88);
    border: 1px solid rgba(56, 189, 248, 0.24);
  }
  .atlas-topbar {
    display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 10px;
    margin-bottom: 12px; padding-bottom: 10px; border-bottom: 1px solid rgba(148,163,184,0.12);
  }
  .scene-tabs { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }
  .scene-tab {
    cursor: pointer; font-size: 11.5px; font-weight: 600; padding: 5px 11px; border-radius: 999px;
    border: 1px solid rgba(148,163,184,0.2); background: rgba(15,23,42,0.75); color: #94a3b8;
    transition: all 0.16s ease;
  }
  .scene-tab:hover { color: var(--text); border-color: rgba(34,211,238,0.5); }
  .scene-tab.active {
    color: #06121a; background: linear-gradient(90deg, var(--cyan), var(--teal));
    border-color: transparent; font-weight: 700; box-shadow: 0 0 18px rgba(34,211,238,0.3);
  }
  .slider-wrap {
    display: inline-flex; align-items: center; gap: 7px; font-size: 11px; color: var(--muted);
    background: rgba(15,23,42,0.7); border: 1px solid rgba(148,163,184,0.16);
    padding: 4px 10px; border-radius: 9px;
  }
  .slider-wrap input[type=range] { width: 78px; accent-color: var(--cyan); cursor: pointer; }
  .atlas-grid { display: grid; grid-template-columns: 1fr 348px; gap: 14px; align-items: start; }
  @media (max-width: 1160px) { .atlas-grid { grid-template-columns: 1fr; } }

  .atlas-stage {
    position: relative; width: 100%; height: 470px; border-radius: 14px; overflow: hidden;
    background:
      radial-gradient(ellipse at 50% 45%, rgba(16, 28, 56, 0.72) 0%, rgba(5, 8, 17, 0.98) 74%);
    border: 1px solid rgba(148,163,184,0.16);
    cursor: grab; user-select: none;
  }
  .atlas-stage:active { cursor: grabbing; }
  #atlasCanvas { position: absolute; inset: 0; width: 100%; height: 100%; display: block; }
  #atlasTetherSvg { position: absolute; inset: 0; width: 100%; height: 100%; pointer-events: none; z-index: 3; }
  .atlas-labels { position: absolute; inset: 0; pointer-events: none; z-index: 2; overflow: hidden; }
  .atlas-pin {
    position: absolute; transform: translate(-50%, -100%);
    font-size: 10px; font-weight: 700; letter-spacing: 0.03em;
    padding: 2px 7px; border-radius: 6px;
    background: rgba(7, 11, 22, 0.82); border: 1px solid rgba(148,163,184,0.28);
    color: #dbeafe; white-space: nowrap; backdrop-filter: blur(6px);
    box-shadow: 0 4px 14px rgba(0,0,0,0.45);
  }
  .atlas-pin.cyan { border-color: rgba(34,211,238,0.55); color: #a5f3fc; }
  .atlas-pin.emerald { border-color: rgba(16,185,129,0.55); color: #a7f3d0; }
  .atlas-pin.violet { border-color: rgba(167,139,250,0.55); color: #ddd6fe; }
  .atlas-pin.amber { border-color: rgba(245,158,11,0.55); color: #fde68a; }
  .atlas-pin.teal { border-color: rgba(45,212,191,0.55); color: #99f6e4; }
  .atlas-pin.idle { border-color: rgba(100,116,139,0.34); color: #94a3b8; background: rgba(7, 11, 22, 0.7); }

  .atlas-float-card {
    position: absolute; top: 14px; right: 14px; z-index: 4; width: 262px; max-height: 158px; overflow: hidden;
    padding: 10px 12px; border-radius: 12px;
    background: rgba(8, 13, 27, 0.94); border: 1px solid rgba(34,211,238,0.45);
    backdrop-filter: blur(12px); box-shadow: 0 12px 34px rgba(0,0,0,0.55);
    display: none; pointer-events: none;
  }
  .atlas-float-card.visible { display: block; }
  .af-meta { font-size: 9.5px; font-weight: 800; letter-spacing: 0.08em; text-transform: uppercase; color: var(--cyan); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .af-title { font-size: 12.5px; font-weight: 700; margin-top: 3px; color: var(--text); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .af-desc { font-size: 11px; color: #cbd5e1; margin-top: 4px; line-height: 1.38; display: -webkit-box; -webkit-line-clamp: 3; -webkit-box-orient: vertical; overflow: hidden; }
  .af-fact {
    margin-top: 6px; padding-top: 6px; border-top: 1px solid rgba(148,163,184,0.16);
    font-size: 10.5px; color: var(--teal); font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
  }

  .atlas-legend {
    position: absolute; left: 12px; top: 12px; z-index: 3;
    display: flex; flex-direction: column; gap: 4px;
    padding: 8px 10px; border-radius: 10px;
    background: rgba(7, 11, 22, 0.76); border: 1px solid rgba(148,163,184,0.16);
    backdrop-filter: blur(8px); font-size: 10.5px; color: #cbd5e1;
  }
  .atlas-legend-row { display: flex; align-items: center; gap: 6px; }
  .atlas-hint {
    position: absolute; left: 12px; bottom: 10px; z-index: 3;
    font-size: 10.5px; color: rgba(148,163,184,0.8);
    background: rgba(7, 11, 22, 0.7); padding: 4px 9px; border-radius: 8px;
    border: 1px solid rgba(148,163,184,0.12);
  }
  .atlas-live-hud {
    position: absolute; right: 12px; bottom: 10px; z-index: 3;
    display: flex; align-items: center; gap: 8px;
    font-size: 11px; font-weight: 600; font-variant-numeric: tabular-nums;
    background: rgba(7, 11, 22, 0.84); padding: 5px 11px; border-radius: 8px;
    border: 1px solid rgba(148,163,184,0.24); color: #dbeafe;
  }
  .atlas-live-hud.active { border-color: rgba(16,185,129,0.55); box-shadow: 0 0 14px rgba(16,185,129,0.18); }

  /* Fixed height matching .atlas-stage so hovering NEVER causes page layout shift/jumping! */
  .atlas-sidebar {
    height: 470px; overflow: hidden;
    background: rgba(9, 14, 27, 0.86); border: 1px solid rgba(148,163,184,0.15);
    border-radius: 14px; padding: 13px 14px; display: flex; flex-direction: column; gap: 8px;
    justify-content: space-between;
  }
  @media (max-width: 1160px) { .atlas-sidebar { height: auto; overflow: visible; } }
  .narr-head { height: 64px; overflow: hidden; flex-shrink: 0; }
  .narr-badge {
    display: inline-block; font-size: 10px; font-weight: 800; letter-spacing: 0.08em; text-transform: uppercase;
    padding: 3px 8px; border-radius: 999px; max-width: 100%; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
    background: rgba(34,211,238,0.14); border: 1px solid rgba(34,211,238,0.38); color: var(--cyan);
  }
  .narr-title {
    font-size: 14.5px; font-weight: 700; margin-top: 5px; line-height: 1.24;
    height: 36px; overflow: hidden; display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical;
  }
  .narr-box {
    padding: 8px 10px; border-radius: 10px; font-size: 11.5px; line-height: 1.44;
    height: 98px; overflow-y: auto; flex-shrink: 0;
    background: rgba(15,23,42,0.7); border: 1px solid rgba(148,163,184,0.12); color: #cbd5e1;
  }
  .narr-box .box-lbl {
    display: block; font-size: 9.5px; font-weight: 800; letter-spacing: 0.08em; text-transform: uppercase;
    color: var(--muted); margin-bottom: 3px;
  }
  .narr-box.tech { height: 84px; border-color: rgba(167,139,250,0.25); background: rgba(24,18,48,0.42); }
  .narr-box.tech .box-lbl { color: var(--violet); }
  .narr-chips { display: flex; flex-wrap: wrap; align-content: flex-start; gap: 5px; height: 52px; overflow: hidden; flex-shrink: 0; }
  .narr-chip {
    font-size: 10.5px; font-weight: 600; padding: 3px 8px; border-radius: 7px;
    background: rgba(30,41,59,0.8); border: 1px solid rgba(148,163,184,0.18); color: #e2e8f0;
    font-variant-numeric: tabular-nums;
  }
  .preset-row { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 6px; }

  /* Architecture Specs + LoRA/Runtime Status Row */
  .spec-row { display: grid; grid-template-columns: 1.65fr 1fr; gap: 14px; }
  @media (max-width: 1080px) { .spec-row { grid-template-columns: 1fr; } }
  .spec-grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 9px; }
  @media (max-width: 780px) { .spec-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
  .spec-cell {
    padding: 9px 11px; border-radius: 10px;
    background: rgba(10, 15, 29, 0.78); border: 1px solid rgba(148,163,184,0.12);
  }
  .spec-k { font-size: 10px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); }
  .spec-v { font-size: 12.5px; font-weight: 700; color: var(--text); margin-top: 3px; line-height: 1.3; word-break: break-word; }

  /* Replica-Grouped Multi-GPU Pipeline Visualizer */
  .replicas-wrap { display: grid; grid-template-columns: repeat(auto-fit, minmax(520px, 1fr)); gap: 14px; }
  @media (max-width: 640px) { .replicas-wrap { grid-template-columns: 1fr; } }
  .replica-box {
    background: rgba(8, 12, 24, 0.72); border: 1px solid rgba(148,163,184,0.18);
    border-radius: 14px; padding: 12px 13px; display: flex; flex-direction: column; gap: 10px;
  }
  .replica-box.active { border-color: rgba(34,211,238,0.45); box-shadow: 0 0 24px rgba(34,211,238,0.09); }
  .replica-head { display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 8px; }
  .replica-title { font-size: 12.5px; font-weight: 700; display: flex; align-items: center; gap: 8px; }
  .pipe-row { display: grid; align-items: stretch; gap: 0; }
  @media (max-width: 960px) {
    .pipe-row { grid-template-columns: 1fr !important; gap: 10px; }
    .pipe-link { display: none !important; }
  }
  .gpu-card {
    background: rgba(12, 18, 34, 0.9);
    border: 1px solid rgba(148,163,184,0.16);
    border-radius: 12px; padding: 12px; display: flex; flex-direction: column; gap: 9px;
    transition: border-color 0.25s ease, box-shadow 0.25s ease;
  }
  .gpu-card.active-prefill { border-color: rgba(34,211,238,0.7); box-shadow: 0 0 24px rgba(34,211,238,0.18), inset 0 0 16px rgba(34,211,238,0.06); }
  .gpu-card.active-decode { border-color: rgba(16,185,129,0.7); box-shadow: 0 0 24px rgba(16,185,129,0.18), inset 0 0 16px rgba(16,185,129,0.06); }
  .gpu-card.active-vision { border-color: rgba(245,158,11,0.75); box-shadow: 0 0 24px rgba(245,158,11,0.22); }
  .gpu-card.active-dflash2 { border-color: rgba(167,139,250,0.75); box-shadow: 0 0 24px rgba(167,139,250,0.22); }
  .gpu-top { display: flex; align-items: center; justify-content: space-between; gap: 6px; }
  .gpu-title { font-size: 12.5px; font-weight: 700; display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }
  .stage-badge {
    font-size: 10px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.06em;
    padding: 3px 8px; border-radius: 999px; background: rgba(100,116,139,0.22); color: var(--muted);
  }
  .stage-badge.prefill { background: rgba(34,211,238,0.18); color: var(--cyan); }
  .stage-badge.decode { background: rgba(16,185,129,0.18); color: var(--emerald); }
  .stage-badge.vision { background: rgba(245,158,11,0.22); color: var(--amber); }
  .stage-badge.dflash2 { background: rgba(167,139,250,0.22); color: var(--violet); }

  /* Animated PCIe connectors */
  .pipe-link { display: flex; flex-direction: column; align-items: center; justify-content: center; gap: 3px; position: relative; }
  .pipe-link-lbl { font-size: 8.5px; font-weight: 700; color: rgba(148,163,184,0.6); text-transform: uppercase; letter-spacing: 0.04em; }
  .pipe-rail { width: 100%; height: 4px; background: rgba(148,163,184,0.18); border-radius: 99px; position: relative; overflow: hidden; }
  .pipe-rail::after {
    content: ""; position: absolute; inset: 0;
    background: linear-gradient(90deg, transparent, var(--cyan), var(--violet), transparent);
    transform: translateX(-100%); opacity: 0;
  }
  .pipe-link.flowing .pipe-rail::after { opacity: 1; animation: flowBeam 0.65s linear infinite; }
  .pipe-link.flowing-decode .pipe-rail::after {
    background: linear-gradient(90deg, transparent, var(--emerald), var(--cyan), transparent);
    opacity: 1; animation: flowBeam 0.45s linear infinite;
  }
  @keyframes flowBeam { 0% { transform: translateX(-100%); } 100% { transform: translateX(100%); } }

  /* Special module pills */
  .mod-pill {
    display: flex; align-items: center; justify-content: space-between; gap: 6px;
    padding: 5px 9px; border-radius: 9px; font-size: 11px; font-weight: 600;
    background: rgba(30,41,59,0.58); border: 1px solid rgba(148,163,184,0.15); color: #cbd5e1;
    transition: all 0.25s ease;
  }
  .mod-pill.lit-amber { border-color: rgba(245,158,11,0.75); background: rgba(245,158,11,0.17); color: #fde68a; box-shadow: 0 0 16px rgba(245,158,11,0.24); }
  .mod-pill.lit-violet { border-color: rgba(167,139,250,0.78); background: rgba(167,139,250,0.18); color: #ddd6fe; box-shadow: 0 0 16px rgba(167,139,250,0.24); }

  /* Layer activation tiles */
  .layer-grid { display: grid; grid-template-columns: repeat(7, minmax(0, 1fr)); gap: 4px; }
  .ltile {
    position: relative; border-radius: 6px; padding: 5px 2px; text-align: center;
    background: rgba(30, 41, 59, 0.56); border: 1px solid rgba(148,163,184,0.13);
    cursor: default; overflow: hidden; transition: transform 0.14s ease, border-color 0.2s ease;
  }
  .ltile:hover { transform: translateY(-2px); border-color: rgba(255,255,255,0.5); z-index: 2; }
  .ltile .lid { font-size: 9.5px; font-weight: 700; color: #dbeafe; }
  .ltile .ltag { font-size: 8.5px; color: var(--muted); margin-top: 1px; }
  .ltile.dsa { border-color: rgba(167,139,250,0.48); background: rgba(88,28,135,0.26); }
  .ltile.qsa { border-color: rgba(232,121,249,0.48); background: rgba(112,26,117,0.26); }
  .ltile.dense { border-color: rgba(245,158,11,0.45); background: rgba(120,53,15,0.24); }
  .ltile.pulse-prefill { border-color: rgba(34,211,238,0.85); animation: layerWaveCyan 0.85s ease-in-out infinite; animation-delay: calc(var(--li) * var(--step-ms, 18ms)); }
  .ltile.pulse-decode { border-color: rgba(16,185,129,0.88); animation: layerWaveGreen 0.50s ease-in-out infinite; animation-delay: calc(var(--li) * var(--step-ms, 18ms)); }
  @keyframes layerWaveCyan {
    0%, 100% { background: rgba(34,211,238,0.10); box-shadow: none; }
    45% { background: rgba(34,211,238,0.38); box-shadow: 0 0 11px rgba(34,211,238,0.48); }
  }
  @keyframes layerWaveGreen {
    0%, 100% { background: rgba(16,185,129,0.10); box-shadow: none; }
    45% { background: rgba(16,185,129,0.38); box-shadow: 0 0 11px rgba(16,185,129,0.48); }
  }

  /* Hardware bars */
  .hw-meta { display: flex; justify-content: space-between; gap: 6px; font-size: 11px; color: var(--muted); font-variant-numeric: tabular-nums; flex-wrap: wrap; }
  .bar-bg { width: 100%; height: 6px; border-radius: 99px; background: rgba(148,163,184,0.14); overflow: hidden; }
  .bar-fill { height: 100%; border-radius: 99px; transition: width 0.45s cubic-bezier(.22,1,.36,1); }

  /* Two-column lower rows */
  .split-main { display: grid; grid-template-columns: 2.2fr 1fr; gap: 14px; }
  .split-half { display: grid; grid-template-columns: 1.25fr 1fr; gap: 14px; }
  @media (max-width: 1060px) { .split-main, .split-half { grid-template-columns: 1fr; } }

  /* Expert Heatmap + Speed Canvases */
  .canvas-box { position: relative; width: 100%; }
  #expertCanvas {
    width: 100%; height: 295px; display: block; border-radius: 10px;
    background: #060913; border: 1px solid rgba(148,163,184,0.14); cursor: crosshair;
  }
  #speedCanvas {
    width: 100%; height: 215px; display: block; border-radius: 10px;
    background: rgba(6, 9, 19, 0.72); border: 1px solid rgba(148,163,184,0.12);
  }
  .tooltip {
    position: fixed; pointer-events: none; z-index: 99; display: none;
    padding: 8px 11px; border-radius: 10px; font-size: 12px; line-height: 1.45;
    background: rgba(9, 13, 25, 0.96); border: 1px solid rgba(34,211,238,0.48);
    color: var(--text); box-shadow: 0 10px 30px rgba(0,0,0,0.55);
    font-variant-numeric: tabular-nums;
  }

  /* Top Experts list */
  .exp-list { display: flex; flex-direction: column; gap: 7px; }
  .exp-row { display: grid; grid-template-columns: 82px 1fr 66px; align-items: center; gap: 8px; font-size: 12px; font-variant-numeric: tabular-nums; }
  .exp-tag { font-weight: 700; color: #dbeafe; }
  .exp-bar-bg { height: 7px; border-radius: 99px; background: rgba(148,163,184,0.12); overflow: hidden; }
  .exp-bar { height: 100%; border-radius: 99px; background: linear-gradient(90deg, var(--cyan), var(--violet)); transition: width 0.35s ease; }

  /* Slots table */
  .slot-list { display: flex; flex-direction: column; gap: 9px; }
  .slot-item {
    padding: 10px 12px; border-radius: 11px;
    background: rgba(11,16,30,0.78); border: 1px solid rgba(148,163,184,0.13);
    display: flex; flex-direction: column; gap: 6px;
  }
  .slot-item.busy { border-color: rgba(16,185,129,0.55); box-shadow: 0 0 16px rgba(16,185,129,0.1); }
  .slot-head { display: flex; align-items: center; justify-content: space-between; font-size: 12px; gap: 6px; flex-wrap: wrap; }
  .legend { display: flex; align-items: center; gap: 12px; font-size: 11px; color: var(--muted); flex-wrap: wrap; }
  .swatch { width: 10px; height: 10px; border-radius: 3px; display: inline-block; margin-right: 4px; vertical-align: middle; }

  /* Live Intelligence & Request Orchestrator */
  .orch-mode-grid { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 10px; margin-bottom: 12px; }
  @media (max-width: 980px) { .orch-mode-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
  .mode-tile {
    cursor: pointer; text-align: left; padding: 10px 12px; border-radius: 12px;
    background: rgba(11, 16, 30, 0.72); border: 1px solid rgba(148,163,184,0.14);
    transition: all 0.18s ease; display: flex; flex-direction: column; gap: 4px;
  }
  .mode-tile:hover { border-color: rgba(34,211,238,0.45); background: rgba(18, 27, 48, 0.85); }
  .mode-tile.selected { border-color: rgba(167,139,250,0.65); box-shadow: 0 0 18px rgba(167,139,250,0.16); }
  .mode-tile-top { display: flex; align-items: center; justify-content: space-between; gap: 6px; }
  .mode-count { font-size: 18px; font-weight: 700; font-variant-numeric: tabular-nums; }
  .mode-meta { font-size: 11px; color: var(--muted); font-variant-numeric: tabular-nums; }
  .mbadge {
    display: inline-flex; align-items: center; gap: 4px;
    font-size: 10px; font-weight: 800; letter-spacing: 0.06em; text-transform: uppercase;
    padding: 2px 8px; border-radius: 999px; border: 1px solid transparent;
  }
  .mbadge.STANDARD { background: rgba(59,130,246,0.16); color: #93c5fd; border-color: rgba(59,130,246,0.35); }
  .mbadge.THINK { background: rgba(34,211,238,0.15); color: var(--cyan); border-color: rgba(34,211,238,0.38); }
  .mbadge.PRO { background: rgba(167,139,250,0.18); color: #ddd6fe; border-color: rgba(167,139,250,0.45); }
  .mbadge.VERIFY { background: rgba(16,185,129,0.17); color: #6ee7b7; border-color: rgba(16,185,129,0.45); }

  .blueprint-box {
    margin-bottom: 12px; padding: 12px 14px; border-radius: 12px;
    background: rgba(9, 14, 28, 0.88); border: 1px dashed rgba(167,139,250,0.36);
    display: none; flex-direction: column; gap: 8px;
  }
  .blueprint-box.open { display: flex; }
  .bp-flow { display: flex; align-items: center; flex-wrap: wrap; gap: 6px; font-size: 11.5px; }
  .bp-node { padding: 4px 9px; border-radius: 8px; background: rgba(30,41,59,0.75); border: 1px solid rgba(148,163,184,0.22); color: #e2e8f0; font-weight: 600; }
  .bp-arrow { color: var(--muted); font-weight: 700; }
  .bp-desc { font-size: 12px; color: #cbd5e1; line-height: 1.45; }

  .orch-body { display: grid; grid-template-columns: 1.65fr 1fr; gap: 14px; align-items: start; }
  @media (max-width: 1120px) { .orch-body { grid-template-columns: 1fr; } }
  .run-stage-card {
    background: rgba(10, 15, 29, 0.82); border: 1px solid rgba(148,163,184,0.15);
    border-radius: 13px; padding: 13px; display: flex; flex-direction: column; gap: 11px;
  }
  .run-stage-card.is-running { border-color: rgba(34,211,238,0.52); box-shadow: 0 0 24px rgba(34,211,238,0.12); }
  .run-head { display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 8px; }
  .run-title-grp { display: flex; align-items: center; flex-wrap: wrap; gap: 7px; font-size: 12.5px; }
  .run-meta-grp { display: flex; align-items: center; flex-wrap: wrap; gap: 10px; font-size: 11.5px; color: var(--muted); font-variant-numeric: tabular-nums; }
  .run-prompt {
    font-size: 12px; color: #cbd5e1; background: rgba(15, 23, 42, 0.7);
    border: 1px solid rgba(148,163,184,0.12); border-radius: 9px; padding: 7px 10px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
  }
  .phase-banner {
    display: flex; align-items: center; gap: 9px; padding: 8px 11px; border-radius: 10px;
    font-size: 12px; font-weight: 600;
    background: rgba(34,211,238,0.09); border: 1px solid rgba(34,211,238,0.28); color: #cffafe;
  }
  .phase-banner.done { background: rgba(16,185,129,0.10); border-color: rgba(16,185,129,0.32); color: #d1fae5; }
  .phase-banner.error { background: rgba(244,63,94,0.11); border-color: rgba(244,63,94,0.35); color: #ffe4e6; }
  .phase-dot { width: 8px; height: 8px; border-radius: 50%; flex-shrink: 0; background: var(--cyan); box-shadow: 0 0 10px var(--cyan); }
  .phase-dot.pulse { animation: pulseDot 0.85s infinite; }
  .phase-dot.done { background: var(--emerald); box-shadow: 0 0 8px var(--emerald); }
  .phase-dot.error { background: var(--rose); box-shadow: 0 0 8px var(--rose); }

  .stage-flow { display: flex; align-items: stretch; gap: 6px; overflow-x: auto; padding-bottom: 2px; }
  .stage-step {
    flex: 1 1 115px; min-width: 112px; padding: 8px 9px; border-radius: 10px;
    background: rgba(15, 23, 42, 0.65); border: 1px solid rgba(148,163,184,0.15);
    display: flex; flex-direction: column; gap: 3px;
  }
  .stage-step.active { border-color: rgba(34,211,238,0.8); background: rgba(34,211,238,0.12); box-shadow: 0 0 14px rgba(34,211,238,0.18); }
  .stage-step.done { border-color: rgba(59,130,246,0.42); background: rgba(30,58,138,0.18); }
  .stage-step.pass { border-color: rgba(16,185,129,0.58); background: rgba(16,185,129,0.12); }
  .stage-step.warn { border-color: rgba(245,158,11,0.55); background: rgba(245,158,11,0.11); }
  .stage-step.fail { border-color: rgba(244,63,94,0.55); background: rgba(244,63,94,0.11); }
  .stage-step.skipped { opacity: 0.52; border-style: dashed; }
  .stage-top { display: flex; align-items: center; justify-content: space-between; gap: 4px; font-size: 11px; font-weight: 700; }
  .stage-det { font-size: 10.5px; color: var(--muted); line-height: 1.3; font-variant-numeric: tabular-nums; }
  .stage-ms { font-size: 10px; color: #94a3b8; font-family: ui-monospace, monospace; }
  .stage-conn { display: flex; align-items: center; color: rgba(148,163,184,0.45); font-size: 12px; font-weight: 700; flex-shrink: 0; }

  .paths-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px; }
  @media (max-width: 720px) { .paths-grid { grid-template-columns: 1fr; } }
  .path-card {
    padding: 10px 12px; border-radius: 11px;
    background: rgba(15, 23, 42, 0.7); border: 1px solid rgba(148,163,184,0.16);
    display: flex; flex-direction: column; gap: 6px;
  }
  .path-card.running { border-color: rgba(34,211,238,0.62); }
  .path-card.winner { border-color: rgba(16,185,129,0.72); background: rgba(16,185,129,0.08); }
  .path-card.failed { border-color: rgba(244,63,94,0.48); background: rgba(244,63,94,0.06); }
  .path-card.eliminated { opacity: 0.68; }
  .path-head { display: flex; align-items: center; justify-content: space-between; gap: 6px; font-size: 12px; font-weight: 700; }
  .path-pills { display: flex; align-items: center; gap: 5px; flex-wrap: wrap; }
  .pstat { font-size: 9.5px; font-weight: 800; text-transform: uppercase; letter-spacing: 0.05em; padding: 2px 7px; border-radius: 999px; background: rgba(100,116,139,0.25); color: #cbd5e1; }
  .pstat.running { background: rgba(34,211,238,0.2); color: var(--cyan); }
  .pstat.winner { background: rgba(16,185,129,0.22); color: #6ee7b7; }
  .pstat.failed { background: rgba(244,63,94,0.22); color: #fda4af; }
  .pstat.done { background: rgba(59,130,246,0.2); color: #93c5fd; }
  .pstat.score-pos { background: rgba(16,185,129,0.18); color: #6ee7b7; }
  .pstat.score-neg { background: rgba(244,63,94,0.2); color: #fda4af; }
  .path-note { font-size: 11px; color: #cbd5e1; line-height: 1.35; }

  .orch-side { display: flex; flex-direction: column; gap: 11px; }
  .side-box {
    background: rgba(10, 15, 29, 0.78); border: 1px solid rgba(148,163,184,0.14);
    border-radius: 12px; padding: 11px 12px; display: flex; flex-direction: column; gap: 8px;
  }
  .side-title { font-size: 10.5px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); display: flex; justify-content: space-between; align-items: center; }
  .run-list { display: flex; flex-direction: column; gap: 6px; max-height: 185px; overflow-y: auto; }
  .run-row {
    cursor: pointer; padding: 7px 9px; border-radius: 9px;
    background: rgba(15, 23, 42, 0.65); border: 1px solid rgba(148,163,184,0.12);
    display: flex; flex-direction: column; gap: 3px; transition: border-color 0.15s ease;
  }
  .run-row:hover { border-color: rgba(34,211,238,0.45); }
  .run-row.selected { border-color: var(--cyan); background: rgba(34,211,238,0.09); }
  .run-row-top { display: flex; align-items: center; justify-content: space-between; gap: 6px; font-size: 11.5px; font-variant-numeric: tabular-nums; }
  .run-row-sub { font-size: 10.5px; color: var(--muted); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .ev-feed { display: flex; flex-direction: column; gap: 5px; max-height: 185px; overflow-y: auto; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 11px; }
  .ev-row { display: grid; grid-template-columns: 40px 48px 1fr; gap: 6px; align-items: baseline; line-height: 1.35; padding: 3px 4px; border-radius: 6px; background: rgba(15,23,42,0.45); }
  .ev-time { color: #64748b; font-size: 10px; text-align: right; }
  .ev-tag { font-size: 9.5px; font-weight: 800; text-align: center; padding: 1px 4px; border-radius: 4px; text-transform: uppercase; }
  .ev-tag.clone { background: rgba(167,139,250,0.2); color: #ddd6fe; }
  .ev-tag.parallel { background: rgba(34,211,238,0.2); color: var(--cyan); }
  .ev-tag.consensus, .ev-tag.pass { background: rgba(16,185,129,0.2); color: #6ee7b7; }
  .ev-tag.judge { background: rgba(59,130,246,0.22); color: #93c5fd; }
  .ev-tag.sandbox { background: rgba(245,158,11,0.22); color: #fde68a; }
  .ev-tag.repair { background: rgba(244,63,94,0.22); color: #fda4af; }
  .ev-tag.warn { background: rgba(245,158,11,0.2); color: #fcd34d; }
  .ev-tag.done { background: rgba(16,185,129,0.16); color: #a7f3d0; }
  .ev-tag.info { background: rgba(100,116,139,0.22); color: #cbd5e1; }
  .ev-msg { color: #dbeafe; word-break: break-word; }
  .help-pill {
    display: inline-flex; align-items: center; justify-content: center;
    width: 18px; height: 18px; border-radius: 50%;
    border: 1px solid rgba(56,189,248,0.45); background: rgba(34,211,238,0.10);
    color: var(--cyan); font-size: 11px; font-weight: 700; cursor: pointer;
    margin-left: 4px; vertical-align: middle; line-height: 1; padding: 0;
  }
  .help-pill:hover { background: rgba(34,211,238,0.24); border-color: var(--cyan); }
  .help-backdrop {
    position: fixed; inset: 0; z-index: 9999; display: none;
    background: rgba(2, 6, 23, 0.78); backdrop-filter: blur(6px);
    align-items: center; justify-content: center; padding: 20px;
  }
  .help-backdrop.open { display: flex; }
  .help-modal {
    width: min(820px, 96vw); max-height: 86vh; overflow: hidden;
    display: flex; flex-direction: column;
    background: #0b1224; border: 1px solid rgba(56,189,248,0.35);
    border-radius: 14px; box-shadow: 0 24px 64px rgba(0,0,0,0.65);
  }
  .help-hdr {
    display: flex; align-items: center; justify-content: space-between;
    padding: 14px 18px; border-bottom: 1px solid rgba(148,163,184,0.16);
  }
  .help-tabs {
    display: flex; gap: 6px; padding: 10px 18px; flex-wrap: wrap;
    border-bottom: 1px solid rgba(148,163,184,0.12); background: rgba(15,23,42,0.55);
  }
  .help-body {
    padding: 16px 20px; overflow-y: auto; font-size: 13px; line-height: 1.55; color: #cbd5e1;
  }
  .help-body h3 { margin: 12px 0 6px; font-size: 13.5px; color: var(--cyan); }
  .help-body h3:first-child { margin-top: 0; }
  .help-tbl { width: 100%; border-collapse: collapse; margin: 8px 0 12px; font-size: 12px; }
  .help-tbl th, .help-tbl td {
    text-align: left; padding: 7px 9px; border-bottom: 1px solid rgba(148,163,184,0.14); vertical-align: top;
  }
  .help-tbl th { color: #94a3b8; font-weight: 600; background: rgba(15,23,42,0.5); }
  .help-note {
    padding: 9px 12px; border-radius: 8px; margin: 10px 0;
    background: rgba(34,211,238,0.07); border: 1px solid rgba(34,211,238,0.25); font-size: 12.2px;
  }
  .help-code {
    font-family: ui-monospace, monospace; font-size: 11.5px; color: #a5f3fc;
    background: rgba(15,23,42,0.8); padding: 2px 5px; border-radius: 4px;
  }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div class="brand">
      <div id="liveDot" class="logo-dot"></div>
      <div>
        <h1>BreadGin <span>· Live Neural Engine &amp; 3D Atlas</span></h1>
        <div class="sub" id="subTitle">Connecting to native Rust + CUDA pipeline...</div>
      </div>
    </div>
    <div class="pills" id="featurePills"></div>
    <div class="controls">
      <button class="btn" onclick="openHelpModal('modes')" title="Open JEPA v3 &amp; Dashboard Field Guide">? Guide</button>
      <button id="btnPause" class="btn" onclick="togglePause()">Pause</button>
      <button class="btn" onclick="resetTelemetry()">Reset</button>
    </div>
  </header>

  <!-- 8-Card Hero KPI Strip -->
  <section class="kpi-grid">
    <div class="kpi-card">
      <div class="kpi-label"><span>Live Decode Speed</span><span id="kTopoBadge" class="c-cyan">—</span></div>
      <div class="kpi-val c-emerald"><span id="kDec">0.0</span><span class="kpi-unit">tok/s</span></div>
      <div class="kpi-sub">Peak: <b id="kPeak">0.0</b> · Last: <b id="kLastDec">0.0</b> tok/s</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label"><span>Prefill &amp; TTFT</span><span id="kLivePre" class="c-cyan">0 tok/s</span></div>
      <div class="kpi-val c-cyan"><span id="kTtft">0.0</span><span class="kpi-unit">ms</span></div>
      <div class="kpi-sub">Last prefill: <b id="kPre">0</b> tok/s</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label"><span id="specKpiLabel">Speculative Decoding</span><span id="kSpecAccPct" class="c-violet">—</span></div>
      <div class="kpi-val c-violet"><span id="kDfMean">0.00</span><span class="kpi-unit">tok/step</span></div>
      <div class="kpi-sub">Steps: <b id="kDfSteps">0</b> · Acc drafts: <b id="kDfAcc">0</b></div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label"><span>Prefix Cache Reuse</span><span id="kCacheMiss">0 miss</span></div>
      <div class="kpi-val c-amber"><span id="kCachePct">0.0</span><span class="kpi-unit">%</span></div>
      <div class="kpi-sub" id="kCacheSub">Live 0 · Ckpt0 0 · Ckpt1 0</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label"><span>Active Slots &amp; Replicas</span><span id="kRepDist" class="c-emerald">—</span></div>
      <div class="kpi-val"><span id="kActive">0</span><span class="kpi-unit" id="kSlotsMax">/ 4</span></div>
      <div class="kpi-sub">Requests: <b id="kReqs">0</b> · <span id="kDeepMeta">Deep: 0</span></div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label"><span>Tokens &amp; Vision ViT</span><span id="kVisMs">0.0 ms</span></div>
      <div class="kpi-val"><span id="kGenTot">0</span><span class="kpi-unit">gen</span></div>
      <div class="kpi-sub">Prompt: <b id="kPromptTot">0</b> · Cached: <b id="kCachedTot">0</b> · <b id="kVisImgs">0</b> img</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label"><span>Cluster VRAM Pool</span><span id="kKvPool" class="c-cyan">0 KV</span></div>
      <div class="kpi-val c-cyan"><span id="kVramUsed">0.0</span><span class="kpi-unit" id="kVramTot">/ 0 GiB</span></div>
      <div class="bar-bg" style="margin-top:6px;"><div id="kVramBar" class="bar-fill" style="width:0%;background:linear-gradient(90deg,var(--blue),var(--cyan));"></div></div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label"><span>Rig Power &amp; Thermals</span><span id="kGpuUtil">0% util</span></div>
      <div class="kpi-val c-amber"><span id="kPower">0</span><span class="kpi-unit">W</span></div>
      <div class="kpi-sub">Avg temp: <b id="kTempAvg">0</b>°C · Max: <b id="kTempMax">0</b>°C</div>
    </div>
  </section>

  <!-- INTERACTIVE 3D NEURAL ENGINE ATLAS (Qwen-Atlas / Breadwen Style, Live Telemetry Driven) -->
  <section class="card atlas-card">
    <div class="atlas-topbar">
      <div>
        <div class="sec-title">
          <span>Interactive 3D Neural Engine Atlas <button class="help-pill" onclick="openHelpModal('atlas')" title="How to read the 3D Atlas &amp; JEPA overlay">?</button></span>
          <span id="atlasModePill" class="stage-badge prefill">LIVE TELEMETRY</span>
        </div>
        <div class="sec-sub" id="atlasSub">Real-time 3D architecture schematic — live GPU stages, replica lanes, mixer plates, MoE expert clouds, Vision ViT &amp; drafter pulses</div>
      </div>
      <div class="scene-tabs" id="atlasSceneTabs">
        <button class="scene-tab active" data-scene="live" onclick="setAtlasScene('live')">● Live Engine</button>
        <button class="scene-tab" data-scene="nemochonk_pp2" onclick="setAtlasScene('nemochonk_pp2')">NemoChonk 2×PP2</button>
        <button class="scene-tab" data-scene="nemochonk_pp4" onclick="setAtlasScene('nemochonk_pp4')">NemoChonk PP4</button>
        <button class="scene-tab" data-scene="glm5_pp4" onclick="setAtlasScene('glm5_pp4')">GLM-5.3 PP4</button>
        <button class="scene-tab" data-scene="qwen4_1gpu" onclick="setAtlasScene('qwen4_1gpu')">Qwen4 1×GPU</button>
        <button class="scene-tab" data-scene="dory2_dp4" onclick="setAtlasScene('dory2_dp4')">Dory 2.0 4×DP1</button>
      </div>
      <div class="controls">
        <label class="slider-wrap">
          <span>Spread</span>
          <input id="atlasSpread" type="range" min="0" max="1" step="0.02" value="0.18" oninput="setAtlasSpread(this.value)" />
        </label>
        <button id="btnSimFlow" class="btn" onclick="toggleAtlasSimFlow()" title="Simulate animated token flow when idle">Sim Flow</button>
        <button id="btnTour" class="btn" onclick="toggleAtlasTour()">▶ Guided Tour</button>
        <button id="btnOrbit" class="btn" onclick="toggleAtlasOrbit()">Auto-Orbit</button>
        <button class="btn" onclick="resetAtlasCamera()">Reset View</button>
      </div>
    </div>

    <div class="atlas-grid">
      <div class="atlas-stage" id="atlasStage">
        <canvas id="atlasCanvas"></canvas>
        <div class="atlas-labels" id="atlasLabels"></div>
        <svg id="atlasTetherSvg"></svg>
        <div class="atlas-legend" id="atlasLegend"></div>
        <div class="atlas-float-card" id="atlasFloatCard">
          <div class="af-meta" id="afMeta">LAYER</div>
          <div class="af-title" id="afTitle">—</div>
          <div class="af-desc" id="afDesc">—</div>
          <div class="af-fact" id="afFact">—</div>
        </div>
        <div class="atlas-hint">Drag to orbit · Shift/Right-drag to pan · Scroll to zoom · Click any 3D plate or module</div>
        <div class="atlas-live-hud" id="atlasLiveHud">0.0 tok/s · Idle</div>
      </div>

      <aside class="atlas-sidebar">
        <div style="display:flex;flex-direction:column;gap:8px;min-height:0;">
          <div class="narr-head">
            <span class="narr-badge" id="narrBadge">LIVE ARCHITECTURE</span>
            <div class="narr-title" id="narrTitle">Loading 3D Engine Atlas…</div>
          </div>
          <div class="narr-box">
            <span class="box-lbl">What You Are Seeing</span>
            <div id="narrSimple">Real-time 3D view of every GPU stage, hybrid attention plate, MoE expert constellation, and speculative drafter inside BreadGin.</div>
          </div>
          <div class="narr-box tech">
            <span class="box-lbl">Kernel &amp; Hardware Telemetry</span>
            <div id="narrTech">Hover or click any translucent plate, GPU cage, Vision ViT prism, MoE cloud, or drafter ring to inspect exact hardware telemetry.</div>
          </div>
          <div class="narr-chips" id="narrChips"></div>
        </div>

        <div style="display:flex;flex-direction:column;gap:8px;padding-top:8px;border-top:1px solid rgba(148,163,184,0.14);">
          <div class="side-title"><span>Camera Focus Presets</span><span id="tourStepLbl">Free Orbit</span></div>
          <div class="preset-row">
            <button class="btn" onclick="flyAtlasPreset('overview')">Overview</button>
            <button class="btn" onclick="flyAtlasPreset('gpus')">Replica / GPU Split</button>
            <button class="btn" onclick="flyAtlasPreset('moe')">MoE Expert Cloud</button>
            <button class="btn" onclick="flyAtlasPreset('endpoints')">Vision &amp; Drafter</button>
          </div>
        </div>
      </aside>
    </div>
  </section>

  <!-- Model Specifications + LoRA / Runtime Specialty Strip -->
  <section class="spec-row">
    <div class="card">
      <div class="sec-head">
        <div>
          <div class="sec-title">Engine &amp; Model Architecture Specification <span id="specFamilyPill" class="stage-badge prefill">—</span></div>
          <div class="sec-sub">Exact runtime dimensions, quantization formats, hybrid attention mix &amp; memory layout</div>
        </div>
      </div>
      <div class="spec-grid" id="modelSpecGrid"></div>
    </div>

    <div class="card">
      <div class="sec-head">
        <div>
          <div class="sec-title" id="specialtyTitle">Runtime Extensions &amp; Hot-Swap Status</div>
          <div class="sec-sub" id="specialtySub">Live PEFT LoRA adapter / sandbox / accelerator status</div>
        </div>
        <span id="specialtyBadge" class="stage-badge">ready</span>
      </div>
      <div id="specialtyBody" style="display:flex;flex-direction:column;gap:9px;"></div>
    </div>
  </section>

  <!-- Native Stage 2A / 2B Training Telemetry Strip -->
  <section class="card" id="trainStripCard">
    <div class="sec-head">
      <div>
        <div class="sec-title">Native JEPA-RSI Training Telemetry <span id="trainModeBadge" class="stage-badge">Stage 2A/2B</span></div>
        <div class="sec-sub" id="trainStripSub">Live Stage 2B Rust+CUDA trainer status (Dory 2.0) &amp; Stage 2A PyTorch+breadgin_train_ops dashboard link (NemoChonk / Qwen4)</div>
      </div>
      <a id="trainDashLink" class="btn" href="http://localhost:8088/dashboard" target="_blank" rel="noopener" style="text-decoration:none;font-size:11.5px;">Open Live Training Dashboard (:8088) ↗</a>
    </div>
    <div id="trainStripBody" style="display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:10px;font-size:12px;font-variant-numeric:tabular-nums;"></div>
  </section>

  <!-- Replica-Grouped Multi-GPU Pipeline & Live Layer Activations -->
  <section class="card">
    <div class="sec-head">
      <div>
        <div class="sec-title"><span id="dimsTopology">Multi-GPU</span> Neural Pipeline &amp; Live Layer Activations (<span id="dimsLayers">—</span>)</div>
        <div class="sec-sub" id="pipeSub">Real-time stage waves across replicas, GPUs, attention mixers, Vision ViT &amp; speculative drafters</div>
      </div>
      <div class="legend">
        <span><i class="swatch" style="background:rgba(34,211,238,0.65)"></i>Prefill Wave</span>
        <span><i class="swatch" style="background:rgba(16,185,129,0.65)"></i>Decode Wave</span>
        <span><i class="swatch" style="background:rgba(167,139,250,0.65)"></i>DSA / QSA Sparse</span>
        <span><i class="swatch" style="background:rgba(245,158,11,0.65)"></i>Dense FFN / Vision</span>
        <span><i class="swatch" style="background:rgba(56,189,248,0.55)"></i>Linear Mixer (GDP/KDA/GDN)</span>
      </div>
    </div>
    <div class="replicas-wrap" id="replicasWrap"></div>
  </section>

  <!-- Live MoE Expert Heatmap + Hottest Experts -->
  <section class="split-main">
    <div class="card">
      <div class="sec-head">
        <div>
          <div class="sec-title" id="moeCardTitle">MoE Routed Expert Matrix (<span id="dimsMoe">—</span>)</div>
          <div class="sec-sub" id="moeCardSub">GPU-native zero-sync atomic counters inside CUDA Graphs (aggregated across all replicas) · Hover any cell</div>
        </div>
        <div class="controls" id="moeCardControls">
          <span id="heatReplicaTabs" style="display:inline-flex;gap:5px;"></span>
          <button id="modeLive" class="btn active" onclick="setHeatMode('live')">Live Pulse</button>
          <button id="modeCum" class="btn" onclick="setHeatMode('cum')">Cumulative</button>
        </div>
      </div>
      <div class="canvas-box">
        <canvas id="expertCanvas"></canvas>
      </div>
      <div class="legend" style="margin-top:8px; justify-content:space-between;">
        <span id="dimsAxes">X-axis: Experts · Y-axis: Routed MoE Layers</span>
        <span id="heatMeta">Waiting for expert routing activity...</span>
      </div>
    </div>

    <div class="card">
      <div class="sec-head">
        <div>
          <div class="sec-title" id="topExpTitle">Top Active Experts (Live)</div>
          <div class="sec-sub" id="topExpSub">Hottest layer/expert pairs firing across the cluster</div>
        </div>
      </div>
      <div class="exp-list" id="topExpList">
        <div class="sec-sub">Send a prompt to see routed experts light up in real time.</div>
      </div>
    </div>
  </section>

  <!-- Speed History Chart + Concurrent KV Slots & Prefix Cache -->
  <section class="split-half">
    <div class="card">
      <div class="sec-head">
        <div>
          <div class="sec-title">Live Throughput History (30s Window)</div>
          <div class="sec-sub">Aggregate decode tok/s (emerald), prefill tok/s (cyan) &amp; active concurrency bars (violet)</div>
        </div>
      </div>
      <canvas id="speedCanvas"></canvas>
    </div>

    <div class="card">
      <div class="sec-head">
        <div>
          <div class="sec-title">Concurrent KV Slots &amp; Prefix Cache State</div>
          <div class="sec-sub">Replica assignment, KV occupancy &amp; Live / Ckpt[0] / Ckpt[1] prefix cache lengths</div>
        </div>
      </div>
      <div class="slot-list" id="slotList"></div>
    </div>
  </section>

  <!-- Live Request & Intelligence Orchestrator -->
  <section class="card" id="orchSection">
    <div class="sec-head">
      <div>
        <div class="sec-title">
          Live Request &amp; Intelligence Orchestrator
          <span id="orchLiveBadge" class="stage-badge">standby</span>
        </div>
        <div class="sec-sub" id="orchSub">Real-time request routing, replica/slot telemetry, prefix-cache hits, speculative acceptance &amp; test-time scaling</div>
      </div>
      <div class="controls">
        <button id="btnAutoFollow" class="btn active" onclick="toggleAutoFollow()">Auto-Follow Live</button>
        <button id="btnBlueprints" class="btn" onclick="toggleBlueprints()">How Modes Work</button>
      </div>
    </div>
    <div class="orch-mode-grid" id="orchModeGrid"></div>
    <div class="blueprint-box" id="blueprintBox"></div>
    <div class="orch-body">
      <div id="orchMainView" class="run-stage-card">
        <div class="sec-sub">Waiting for requests… Send a chat completion to inspect live routing, prefill caching, and decode metrics here.</div>
      </div>
      <div class="orch-side">
        <div class="side-box">
          <div class="side-title"><span>Active &amp; Recent Runs</span><span id="runCountMeta">0</span></div>
          <div class="run-list" id="orchRunList"><div class="sec-sub">No runs recorded yet.</div></div>
        </div>
        <div class="side-box">
          <div class="side-title"><span>Live Decision &amp; Event Feed</span><span id="evCountMeta">0 events</span></div>
          <div class="ev-feed" id="orchEventFeed"><div class="sec-sub">Events appear here in real time.</div></div>
        </div>
      </div>
    </div>
  </section>
</div>

<div id="tooltip" class="tooltip"></div>

<script>
"use strict";

let paused = false;
let heatMode = 'live';
let heatReplica = 'all'; // 'all' | 0 | 1 | ...
let lastData = null;
let glowBuf = null;
let repGlowBufs = []; // per-replica phosphor glow buffers for 3D Atlas & per-replica heatmap!
let hoverCell = null;
let autoFollowLive = true;
let selectedRunId = null;
let showBlueprints = false;
let selectedBlueprint = 'PRO';

const MODE_BLUEPRINTS = {
  STANDARD: {
    name: 'Standard Single-Pass (Speculative Accelerated)',
    nodes: ['Prompt + Prefix Cache', 'Replica / Slot Route', 'Lossless Spec Decode (MTP / DFlash2)', 'Stream Response'],
    desc: 'Fastest single-pass path. Reuses Live / Ckpt[0] / Ckpt[1] KV snapshots (plus multimodal image hashes on NemoChonk), runs lossless MTP-3 / DFlash2 / MTP-K2 speculation, and streams incremental reasoning + tool calls.'
  },
  THINK: {
    name: 'GLM -think (Self-Verify & Refine)',
    nodes: ['Pass 1 Greedy DFlash2', 'Tools? → Anti-Loop Score', 'Pure Code/Chat → Pass 2 Live-KV Audit', 'Clean Merge'],
    desc: 'Reuses Pass 1 Live KV cache (~100ms) to audit edge cases and refine answers with zero meta-leak. On tool loops, detects duplicate tool calls and resamples cleanly from Ckpt[0].'
  },
  PRO: {
    name: 'GLM -pro (Parallel Differential Synthesis)',
    nodes: ['Single Prefill', '<0.5ms GPU KV Clone', '2-Path Parallel Race', 'Semantic Consensus Fast-Path', 'Live-KV Cross-Examining Judge'],
    desc: 'Prefills once, clones exact DSA+KDA+DFlash2 state in <0.5ms D2D to a sibling slot, and races 2 independent trajectories concurrently. Exact consensus skips the Judge immediately.'
  },
  VERIFY: {
    name: 'GLM -verify (Hardened Execution-in-the-Loop)',
    nodes: ['Prefill + KV Clone', 'R1 Parallel 2-Path Code Gen', 'Landlock + Seccomp Sandbox', '100% Pass → Early Exit', 'Else → Live-KV Repair R2..N'],
    desc: 'Runs 2 candidate solutions inside a kernel-hardened Linux Landlock + Seccomp-BPF + rlimit sandbox, feeding exact compiler/WA/TLE diffs back into prefix-cached Live-KV repair rounds.'
  }
};

function esc(s) {
  if (s === null || s === undefined) return '';
  return String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}
function fmtNum(n) {
  if (n === null || n === undefined || isNaN(n)) return '0';
  if (n >= 1e6) return (n / 1e6).toFixed(2) + 'M';
  if (n >= 1e3) return (n / 1e3).toFixed(1) + 'K';
  return String(Math.round(n));
}
function fmtMs(ms) {
  if (ms === null || ms === undefined) return '';
  return ms < 1000 ? `${Math.round(ms)}ms` : `${(ms / 1000).toFixed(2)}s`;
}
function fmtUptime(s) {
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), sec = s % 60;
  return (h > 0 ? h + 'h ' : '') + m + 'm ' + sec + 's';
}
function fmtAgo(tsMs, nowMs) {
  const s = Math.max(0, Math.floor((nowMs - tsMs) / 1000));
  if (s < 60) return `${s}s`;
  const m = Math.floor(s / 60);
  if (m < 60) return `${m}m`;
  return `${Math.floor(m / 60)}h`;
}

function togglePause() {
  paused = !paused;
  const b = document.getElementById('btnPause');
  b.textContent = paused ? 'Resume' : 'Pause';
  b.classList.toggle('active', paused);
}
async function resetTelemetry() {
  try {
    await fetch('/api/telemetry/reset', { method: 'POST' });
    glowBuf = null; selectedRunId = null; autoFollowLive = true;
    document.getElementById('btnAutoFollow').classList.add('active');
    await poll();
  } catch (e) {}
}
function setHeatMode(m) {
  heatMode = m;
  document.getElementById('modeLive').classList.toggle('active', m === 'live');
  document.getElementById('modeCum').classList.toggle('active', m === 'cum');
  document.getElementById('topExpTitle').textContent = m === 'live' ? 'Top Active Experts (Live)' : 'Top Active Experts (Cumulative)';
  if (lastData) renderTopExperts(lastData);
}
function setHeatReplica(sel) {
  heatReplica = sel;
  if (lastData) {
    renderHeatReplicaTabs(lastData);
    renderTopExperts(lastData);
    updateHeatMeta(lastData);
  }
}
function getSelectedExperts(d) {
  if (!d) return null;
  if (heatReplica !== 'all' && Array.isArray(d.replica_experts) && d.replica_experts[heatReplica]) {
    return d.replica_experts[heatReplica];
  }
  return d.experts;
}
function getSelectedGlowBuf() {
  if (heatReplica !== 'all' && repGlowBufs[heatReplica]) return repGlowBufs[heatReplica];
  return glowBuf;
}
function renderHeatReplicaTabs(d) {
  const el = document.getElementById('heatReplicaTabs');
  if (!el) return;
  const reps = d.replicas || [];
  if (reps.length <= 1) { el.innerHTML = ''; heatReplica = 'all'; return; }
  let html = `<button class="btn ${heatReplica === 'all' ? 'active' : ''}" onclick="setHeatReplica('all')">All (${reps.length}×)</button>`;
  reps.forEach(r => {
    const gTxt = (r.gpu_ids || []).join(',');
    html += `<button class="btn ${heatReplica === r.replica_idx ? 'violet-active' : ''}" onclick="setHeatReplica(${r.replica_idx})">R${r.replica_idx} (GPU ${gTxt})</button>`;
  });
  el.innerHTML = html;
}
function updateHeatMeta(d) {
  const ex = getSelectedExperts(d);
  if (!ex || !ex.num_layers) return;
  let firingNow = 0, usedEver = 0;
  const totalCells = ex.num_layers * ex.num_experts;
  for (let r = 0; r < ex.num_layers; r++) {
    for (let e = 0; e < ex.num_experts; e++) {
      if (ex.cumulative[r][e] > 0) usedEver++;
      if (ex.delta[r][e] > 0) firingNow++;
    }
  }
  const covPct = totalCells > 0 ? ((usedEver / totalCells) * 100).toFixed(1) : '0.0';
  const scope = heatReplica === 'all'
    ? ((d.num_replicas || 1) > 1 ? `All ${d.num_replicas} Replicas Sum` : 'All GPUs')
    : `Replica ${heatReplica}`;
  document.getElementById('heatMeta').textContent =
    firingNow > 0
      ? `${scope} · Live firing: ${firingNow} pairs · Max Δ +${ex.delta_max} · Coverage: ${covPct}% · Max ${fmtNum(ex.total_max)}`
      : `${scope} · Coverage: ${covPct}% (${fmtNum(usedEver)}/${fmtNum(totalCells)}) · Max hits/expert: ${fmtNum(ex.total_max)}`;
}
function toggleAutoFollow() {
  autoFollowLive = !autoFollowLive;
  document.getElementById('btnAutoFollow').classList.toggle('active', autoFollowLive);
  if (autoFollowLive) selectedRunId = null;
  if (lastData) renderOrchestrator(lastData);
}
function toggleBlueprints() {
  showBlueprints = !showBlueprints;
  document.getElementById('btnBlueprints').classList.toggle('active', showBlueprints);
  renderBlueprintBox();
}
function selectBlueprintMode(modeKey) {
  if (showBlueprints && selectedBlueprint === modeKey) showBlueprints = false;
  else { selectedBlueprint = modeKey; showBlueprints = true; }
  document.getElementById('btnBlueprints').classList.toggle('active', showBlueprints);
  renderBlueprintBox();
  if (lastData) renderOrchModeTiles(lastData);
}
function selectRun(runId) {
  selectedRunId = runId; autoFollowLive = false;
  document.getElementById('btnAutoFollow').classList.remove('active');
  if (lastData) renderOrchestrator(lastData);
}

/* =========================================================================
 * INTERACTIVE 3D NEURAL ENGINE ATLAS (Zero-CDN Pure Perspective 3D Engine)
 * Qwen-Atlas / Breadwen-35B-A3B inspired translucent glass plates, additive
 * luminous neuron dots, 3D GPU stage cages, parallel replica lanes (2x PP2 /
 * 4x DP1 / PP4 / 1x GPU), MoE expert constellations, ViT prisms, PLE host-RAM
 * bank, golden LoRA ribbons, SVG laser tethers & live telemetry animation.
 * ========================================================================= */

const ATLAS_MODELS = {
  nemochonk_pp2: {
    id: 'nemochonk', topo: '2x PP2', title: 'NemoChonk-Nano-95B · 2× PP2 Replica Pool',
    subtitle: '2 independent 2-GPU replicas ([0→1] + [2→3]) · 40 blocks (32 GDP + 8 DSA) · 512E MXFP4 Shortcut-MoE · 30L Pixtral ViT · MTP-3 + W4 Draft',
    replicas: [
      { idx: 0, label: 'Replica 0 (PP2)', gpus: [0, 1], splits: [[0, 38], [38, 72]] },
      { idx: 1, label: 'Replica 1 (PP2)', gpus: [2, 3], splits: [[0, 38], [38, 72]] },
    ],
    layers: (() => {
      const dsa = new Set([5, 12, 21, 30, 39, 48, 57, 64]);
      const dense = new Set([1, 3, 69, 71]);
      const arr = [];
      let slot = 0;
      for (let i = 0; i < 40; i++) {
        // Approximate canonical 40-block slot mapping across 0..71
        const sIdx = Math.round((i / 39) * 70);
        const isDsa = (i === 3 || i === 7 || i === 12 || i === 17 || i === 22 || i === 27 || i === 32 || i === 36);
        const isDense = (i === 0 || i === 1 || i === 38 || i === 39);
        arr.push({
          layer_idx: sIdx, attn_type: isDsa ? 'dsa' : 'gdp',
          mlp_type: isDense ? 'dense' : (i % 5 === 2 ? 'none' : 'moe'), n_experts: isDense ? 0 : 512
        });
      }
      return arr;
    })(),
    linearLabel: 'GDP (3-HH Linear)', sparseLabel: 'Global DSA (MQA)', moeLabel: '512E MXFP4 Shortcut-MoE',
    visionLabel: '30L Pixtral ViT', specLabel: 'MTP-3 + W4 Draft LM', hasPle: false, hasLora: true,
    chips: ['95.2B / 6.7B Active', '2× PP2 (1 PCIe Hop)', '512E MXFP4 MoE', '30L Pixtral ViT', 'MTP-3 + W4 Draft', 'Live PEFT LoRA'],
    simple: 'Two independent 2-GPU pipelines run side-by-side in 3D space: Replica 0 (GPU 0→1) and Replica 1 (GPU 2→3). Each holds a complete 95.2B model, cuts PCIe hops from 3→1, isolates prefills from decodes, and routes requests by prefix-cache affinity.',
    tech: 'Balanced [38, 34] slot split (~27.5 / 27.8 GiB weights/GPU). 32 GDP (3-Householder Chunkwise WY) + 8 Global DSA (262K+ parallel radix top-K) + 28 MXFP4 Shortcut-MoE overlapped on side_stream + W4 Group-32 __dp4a MTP-3 draft LM head (1,500 GB/s).'
  },
  nemochonk_pp4: {
    id: 'nemochonk', topo: 'PP4', title: 'NemoChonk-Nano-95B · 4-GPU PP4 Pipeline',
    subtitle: 'Single 4-GPU pipeline ([20, 18, 18, 16]) · 40 blocks (32 GDP + 8 DSA) · 8× 1M-ctx slots (8.39M KV tok) · Pixtral ViT · MTP-3',
    replicas: [{ idx: 0, label: 'Pipeline (PP4)', gpus: [0, 1, 2, 3], splits: [[0, 20], [20, 38], [38, 56], [56, 72]] }],
    layers: null, // shares nemochonk_pp2 layers
    linearLabel: 'GDP (3-HH Linear)', sparseLabel: 'Global DSA (MQA)', moeLabel: '512E MXFP4 Shortcut-MoE',
    visionLabel: '30L Pixtral ViT', specLabel: 'MTP-3 + W4 Draft LM', hasPle: false, hasLora: true,
    chips: ['95.2B / 6.7B Active', 'PP4 [20,18,18,16]', '8.39M KV Tokens', '30L Pixtral ViT', 'MTP-3 + W4 Draft'],
    simple: 'All 4 CMP 170HX GPUs form one deep pipeline with ~46 GiB free VRAM per GPU — unlocking up to 8× 1M-token context windows simultaneously with B=2 micro-batched CUDA Graphs.',
    tech: '3 inter-GPU PCIe Gen2 ×4 double-buffered XferLinks with zero-sync CudaEvent chaining, Shortcut-MoE ‖ Mixer overlap on side_stream, and GPU-resident Leviathan stochastic rejection sampling.'
  },
  glm5_pp4: {
    id: 'glm5', topo: 'PP4', title: 'GLM-5.3-Flash · 4-GPU PP4 + 4-Stream mHC + DFlash2',
    subtitle: '45 layers across 4 GPUs (13/11/11/10) · 34 KDA + 11 DSA Sparse MLA · 288E W4A16 Marlin MoE · 24L ViT · DFlash2 K=7',
    replicas: [{ idx: 0, label: 'Pipeline (PP4)', gpus: [0, 1, 2, 3], splits: [[0, 13], [13, 24], [24, 35], [35, 45]] }],
    layers: (() => {
      const arr = [];
      for (let i = 0; i < 45; i++) {
        const isDsa = (i % 4 === 3);
        arr.push({ layer_idx: i, attn_type: isDsa ? 'dsa' : 'kda', mlp_type: i < 3 ? 'dense' : 'moe', n_experts: i < 3 ? 0 : 288 });
      }
      return arr;
    })(),
    linearLabel: 'KDA (Linear Attn)', sparseLabel: 'DSA (Sparse MLA)', moeLabel: '288E W4A16 Marlin MoE',
    visionLabel: '24L BF16 ViT', specLabel: 'DFlash2 K=7 Drafter', hasPle: false, hasLora: false,
    chips: ['45 Layers (13/11/11/10)', '34 KDA + 11 DSA', '288E Marlin (1,502 GB/s)', '4-Stream mHC', 'DFlash2 K=7', '4-Tier -pro/-verify'],
    simple: 'Tokens enter GPU 0 (with 24L Vision ViT), flow across 45 translucent KDA/DSA layers threaded by 4 mHC hyper-connection rivers, activate 8 of 288 Marlin INT4 experts per layer, and accelerate via DFlash2 K=7 on GPU 3.',
    tech: 'Marlin W4A16 MoE at 1,502 GB/s (98.6% HBM2e ceiling), Chunkwise TC KDA (C=32), 128-pool TC DSA indexer + Split-K FlashMLA (>1M ctx), <0.5ms D2D CloneSlot for -pro/-verify parallel trajectories.'
  },
  qwen4_1gpu: {
    id: 'qwen4', topo: '1x GPU', title: 'Qwen4-35B-A3B · Single-GPU RTX 5090 + Host-RAM PLE',
    subtitle: '40 layers on 1 GPU (sm_120) · 30 GDN + 10 QSA · 256E W4A16 MoE · 19.07 GiB Pin-RAM UVA PLE · Native MTP K=2',
    replicas: [{ idx: 0, label: 'Single GPU (sm_120)', gpus: [0], splits: [[0, 40]] }],
    layers: (() => {
      const arr = [];
      for (let i = 0; i < 40; i++) {
        const isQsa = (i % 4 === 3);
        arr.push({ layer_idx: i, attn_type: isQsa ? 'qsa' : 'gdn', mlp_type: 'moe', n_experts: 256 });
      }
      return arr;
    })(),
    linearLabel: 'GDN (Gated DeltaNet)', sparseLabel: 'QSA (Sparse Attn)', moeLabel: '256E W4A16 GEMV/Marlin',
    visionLabel: 'Text-Only (--no-vision)', specLabel: 'Native MTP K=2 / DFlash2', hasPle: true, hasLora: false,
    chips: ['35B / 3B Active', '1× RTX 5090 (22.1 GiB)', '30 GDN + 10 QSA', '19.07 GiB UVA PLE', 'MTP K=2 (141.4 tok/s)', 'Doorbell Decode'],
    simple: 'All 40 layers fit on a single Blackwell GPU (22.12 GiB VRAM) with zero PCIe pipeline hops. Below Layer 1 floats the 19.07 GiB FP8 PLE N-Gram Embedding Bank in pinned host RAM streaming over UVA.',
    tech: 'Sync-free doorbell decode loop (67.5 → 118.5 tok/s plain, 141.4 tok/s lossless MTP K=2), grouped GDN in-proj GEMMs, warp-per-index QSA decode attention, register-dequant MoE GEMV for S≤8.'
  },
  dory2_dp4: {
    id: 'dory2', topo: '4x DP1', title: 'Dory 2.0-4B · 4× DP1 Looped Transformer',
    subtitle: '4 independent 1-GPU replicas (GPU 0–3, 8.24 GiB BF16 each) · 52 physical layers (14 in + 24 rec × k=1..4 + 14 out) · 23 GDP + 23 ReLU² MLP + 6 NoPE GQA · LoopDraft K=3',
    replicas: [
      { idx: 0, label: 'Replica 0 (DP1 · GPU 0)', gpus: [0], splits: [[0, 52]] },
      { idx: 1, label: 'Replica 1 (DP1 · GPU 1)', gpus: [1], splits: [[0, 52]] },
      { idx: 2, label: 'Replica 2 (DP1 · GPU 2)', gpus: [2], splits: [[0, 52]] },
      { idx: 3, label: 'Replica 3 (DP1 · GPU 3)', gpus: [3], splits: [[0, 52]] },
    ],
    layers: (() => {
      const gqa = new Set([5, 12, 19, 26, 33, 42]);
      const arr = [];
      for (let i = 0; i < 52; i++) {
        const isGqa = gqa.has(i);
        const isMlp = !isGqa && (i % 2 === 1);
        arr.push({ layer_idx: i, attn_type: isGqa ? 'gqa' : (isMlp ? 'mlp' : 'gdp'), mlp_type: isMlp ? 'dense' : 'none', n_experts: 0 });
      }
      return arr;
    })(),
    linearLabel: 'GDP (3-HH Linear)', sparseLabel: 'NoPE GQA Full Attn', moeLabel: 'Dense Looped Core (24 × k)',
    visionLabel: 'Text-Only', specLabel: 'LoopDraft K=3 (k=1→k)', hasPle: false, hasLora: true,
    chips: ['4.12B Dense BF16', '4× DP1 (0 PCIe Hops)', '52–124 Virtual Layers', 'CUDA Graphs + LoopDraft', 'Safetensors & GGUF v3', 'JEPA v3 + Live LoRA'],
    simple: 'Four independent 8.24 GiB BF16 replicas run across GPUs 0–3 with zero cross-GPU hops. Its 24 middle layers loop k=1..4 times (52–124 virtual layers) with self-speculative k=1 → k=2..4 LoopDraft verification.',
    tech: 'Pure BF16 (8.24 GiB) loaded from Safetensors or GGUF v3. 23 GDP (3-HH WY prefill + recurrent decode) + 23 ReLU² MLPs + 6 NoPE GQA (split-K decode), CUDA-graphed S=1, O(1) GDP state commit for lossless LoopDraft.'
  }
};
ATLAS_MODELS.nemochonk_pp4.layers = ATLAS_MODELS.nemochonk_pp2.layers;

const atlasState = {
  sceneMode: 'live',
  spread: 0.18,
  theta: 0.42, phi: 1.16, radius: 42,
  dTheta: 0.42, dPhi: 1.16, dRadius: 42,
  target: { x: 0, y: 0.2, z: 0 },
  dTarget: { x: 0, y: 0.2, z: 0 },
  autoOrbit: false,
  simFlow: false,
  tourActive: false,
  tourIdx: 0,
  tourTimer: 0,
  dragging: false, panning: false, px: 0, py: 0,
  mouseX: -999, mouseY: -999,
  hoveredObj: null, selectedObj: null,
  hitBoxes: [],
  stars: Array.from({ length: 240 }, () => ({
    x: (Math.random() - 0.5) * 76,
    y: (Math.random() - 0.5) * 38,
    z: (Math.random() - 0.5) * 48,
    s: 0.6 + Math.random() * 1.3
  })),
  t: 0,
};

const TOUR_STOPS = [
  {
    name: '1/5 · Full Engine Overview',
    cam: { theta: 0.42, phi: 1.16, radius: 42, target: [0, 0.2, 0] },
    badge: 'TOUR 1/5 · TOPOLOGY',
    title: 'Multi-GPU / Replica Topology Overview',
    simple: 'Every translucent glass plate is a transformer layer or decoder block. Wireframe enclosures show physical GPUs — in 2× PP2, two complete replica pipelines run side-by-side in parallel.',
    tech: 'Zero-sync CUDA Graphs + event-chained async PCIe hops (only between stages inside the same replica) keep HBM2e saturated.'
  },
  {
    name: '2/5 · Input & Vision ViT Tower',
    cam: { theta: -0.58, phi: 1.18, radius: 26, target: [-11.5, 0.8, 0] },
    badge: 'TOUR 2/5 · INPUT & VISION',
    title: 'Token Embeddings & Native BF16 Vision ViT',
    simple: 'Prompt tokens and multimodal images enter Stage 0. Native BF16 Vision ViT prisms (30L Pixtral on NemoChonk, 24L ViT on GLM) splice visual embeddings directly into the token stream.',
    tech: 'Multimodal prefix caching hashes image patches into deterministic sentinel keys so multi-turn image chats skip ViT re-encoding (0 ms).'
  },
  {
    name: '3/5 · Hybrid Linear + Sparse Mixers',
    cam: { theta: 0.12, phi: 1.26, radius: 24, target: [0, 0.5, 0] },
    badge: 'TOUR 3/5 · HYBRID MIXERS',
    title: 'Linear Recurrence + Global Sparse Attention',
    simple: 'Cyan glass plates run O(1)-memory linear recurrence (GDP / KDA / GDN), while bright magenta/violet plates run Global Sparse Attention (DSA / QSA) for exact needle retrieval up to 1M context.',
    tech: 'Chunkwise Tensor-Core WY prefill + warp-independent recurrence + multi-block parallel radix Top-K keep 128K–262K decode nearly flat.'
  },
  {
    name: '4/5 · MoE Expert Constellation',
    cam: { theta: 0.35, phi: 1.44, radius: 27, target: [0, -2.9, 0] },
    badge: 'TOUR 4/5 · SPARSE MoE',
    title: 'Live Routed Expert Constellation (256–512 Experts)',
    simple: 'Beneath the layers floats the sparse MoE constellation. Each glowing star represents a routed expert firing in real time from GPU-native atomic counters inside CUDA Graphs.',
    tech: 'NemoChonk runs 512E MXFP4 Shortcut-MoE overlapped with mixers on side_stream; GLM runs 288E Marlin W4A16 at 1,502 GB/s (98.6% HBM2e).'
  },
  {
    name: '5/5 · Speculative Drafter & LoRA',
    cam: { theta: 0.72, phi: 1.14, radius: 25, target: [11.5, 0.5, 0] },
    badge: 'TOUR 5/5 · SPECULATION & LORA',
    title: 'Lossless Speculative Drafter Ring & Live LoRA',
    simple: 'At the exit of each replica, the holographic drafter ring (MTP-3 + W4 Draft LM, DFlash2 K=7, or MTP K=2) predicts multiple future tokens per step with exact target verification.',
    tech: '100% lossless greedy & exact Leviathan stochastic rejection sampling on GPU. Golden ribbons illuminate when a PEFT LoRA adapter is hot-swapped in.'
  }
];

function getActiveAtlasConfig() {
  if (atlasState.sceneMode !== 'live') {
    const preset = ATLAS_MODELS[atlasState.sceneMode] || ATLAS_MODELS.nemochonk_pp2;
    return { ...preset, isLive: false, liveData: null };
  }
  const d = lastData;
  if (!d) return { ...ATLAS_MODELS.nemochonk_pp2, isLive: true, liveData: null };
  const fid = d.family_id || 'nemochonk';
  const base = fid === 'glm5'
    ? ATLAS_MODELS.glm5_pp4
    : (fid === 'qwen4'
        ? ATLAS_MODELS.qwen4_1gpu
        : (fid === 'dory2' ? ATLAS_MODELS.dory2_dp4 : ATLAS_MODELS.nemochonk_pp2));
  const reps = (d.replicas && d.replicas.length) ? d.replicas.map(r => {
    const stObjs = (r.stage_indices || []).map(si => d.stages[si]).filter(Boolean);
    return {
      idx: r.replica_idx,
      label: r.label,
      gpus: r.gpu_ids,
      splits: stObjs.map(st => [st.layer_start, st.layer_end]),
      stages: stObjs,
      active_requests: r.active_requests,
      slots_capacity: r.slots_capacity
    };
  }) : base.replicas;
  const specs = d.model_specs || {};
  return {
    ...base,
    isLive: true,
    liveData: d,
    id: fid,
    topo: d.topology_label || base.topo,
    title: `${d.model_name} · ${d.topology_label || base.topo}`,
    subtitle: d.arch_subtitle || base.subtitle,
    replicas: reps,
    layers: (d.layers && d.layers.length) ? d.layers : base.layers,
    visionLabel: d.vision_enabled ? (fid === 'nemochonk' ? '30L Pixtral ViT' : '24L BF16 ViT') : 'Vision Off',
    specLabel: d.dflash2_enabled ? (d.spec_label || base.specLabel) : 'Spec Off',
    hasLora: fid === 'nemochonk' || fid === 'dory2',
    loraLoaded: !!(d.lora && d.lora.loaded),
    chips: [
      specs.total_params || d.model_name,
      `${d.topology_label || base.topo} (${(d.gpus || []).length || reps.reduce((a,r)=>a+r.gpus.length,0)} GPU)`,
      specs.mixer_summary || '',
      specs.moe_summary || '',
      d.dflash2_enabled ? `${d.spec_label} (${(d.dflash2_mean_tok_per_step || 0).toFixed(2)} tok/s)` : 'Plain Decode',
      `${d.num_slots} slots × ${fmtNum(d.max_seq_len)} ctx`
    ].filter(Boolean)
  };
}

function setAtlasScene(mode) {
  atlasState.sceneMode = mode;
  atlasState.selectedObj = null;
  document.querySelectorAll('#atlasSceneTabs .scene-tab').forEach(el => {
    el.classList.toggle('active', el.dataset.scene === mode);
  });
  const cfg = getActiveAtlasConfig();
  const pill = document.getElementById('atlasModePill');
  if (mode === 'live') {
    pill.textContent = `LIVE · ${cfg.topo}`;
    pill.className = 'stage-badge decode';
  } else {
    pill.textContent = `PREVIEW · ${cfg.topo}`;
    pill.className = 'stage-badge dflash2';
  }
  refreshAtlasNarrator();
  flyAtlasPreset('overview');
}

function setAtlasSpread(v) { atlasState.spread = parseFloat(v) || 0; }
function toggleAtlasOrbit() {
  atlasState.autoOrbit = !atlasState.autoOrbit;
  document.getElementById('btnOrbit').classList.toggle('active', atlasState.autoOrbit);
}
function toggleAtlasSimFlow() {
  atlasState.simFlow = !atlasState.simFlow;
  document.getElementById('btnSimFlow').classList.toggle('active', atlasState.simFlow);
}
function toggleAtlasTour() {
  atlasState.tourActive = !atlasState.tourActive;
  const b = document.getElementById('btnTour');
  b.classList.toggle('active', atlasState.tourActive);
  b.textContent = atlasState.tourActive ? '⏸ Stop Tour' : '▶ Guided Tour';
  if (atlasState.tourActive) {
    atlasState.tourIdx = 0;
    atlasState.tourTimer = 0;
    applyTourStop(0);
  } else {
    document.getElementById('tourStepLbl').textContent = 'Free Orbit';
    refreshAtlasNarrator();
  }
}
function applyTourStop(idx) {
  const stop = TOUR_STOPS[idx % TOUR_STOPS.length];
  flyToCam(stop.cam);
  document.getElementById('tourStepLbl').textContent = stop.name;
  document.getElementById('narrBadge').textContent = stop.badge;
  document.getElementById('narrTitle').textContent = stop.title;
  document.getElementById('narrSimple').textContent = stop.simple;
  document.getElementById('narrTech').textContent = stop.tech;
}
function flyToCam(c) {
  atlasState.dTheta = c.theta;
  atlasState.dPhi = c.phi;
  atlasState.dRadius = c.radius;
  atlasState.dTarget = { x: c.target[0], y: c.target[1], z: c.target[2] };
}
function flyAtlasPreset(name) {
  atlasState.tourActive = false;
  document.getElementById('btnTour').classList.remove('active');
  document.getElementById('btnTour').textContent = '▶ Guided Tour';
  document.getElementById('tourStepLbl').textContent = name.toUpperCase();
  const cfg = getActiveAtlasConfig();
  const multiRep = (cfg.replicas || []).length > 1;
  if (name === 'overview') {
    flyToCam({ theta: multiRep ? 0.52 : 0.34, phi: multiRep ? 1.08 : 1.18, radius: multiRep ? 44 : 40, target: [0, 0.2, 0] });
  } else if (name === 'gpus') {
    flyToCam({ theta: 0.08, phi: multiRep ? 0.92 : 1.15, radius: multiRep ? 40 : 38, target: [0, 0.4, 0] });
  } else if (name === 'moe') {
    flyToCam({ theta: 0.42, phi: 1.46, radius: 29, target: [0, -2.7, 0] });
  } else if (name === 'endpoints') {
    flyToCam({ theta: 0.78, phi: 1.12, radius: 34, target: [4.5, 0.4, 0] });
  }
}
function resetAtlasCamera() {
  atlasState.selectedObj = null;
  atlasState.spread = 0.18;
  document.getElementById('atlasSpread').value = '0.18';
  atlasState.autoOrbit = false;
  document.getElementById('btnOrbit').classList.remove('active');
  flyAtlasPreset('overview');
  refreshAtlasNarrator();
}

function refreshAtlasNarrator() {
  if (atlasState.tourActive) return;
  const cfg = getActiveAtlasConfig();
  const obj = atlasState.selectedObj || atlasState.hoveredObj;
  document.getElementById('atlasSub').textContent = cfg.subtitle;
  const legendItems = [
    `<div class="atlas-legend-row"><i class="swatch" style="background:#38bdf8"></i>${esc(cfg.linearLabel)}</div>`,
    `<div class="atlas-legend-row"><i class="swatch" style="background:#e879f9"></i>${esc(cfg.sparseLabel)}</div>`,
    `<div class="atlas-legend-row"><i class="swatch" style="background:#f59e0b"></i>Dense FFN / ${esc(cfg.visionLabel)}</div>`,
    `<div class="atlas-legend-row"><i class="swatch" style="background:#a78bfa"></i>${esc(cfg.specLabel)}</div>`,
    `<div class="atlas-legend-row"><i class="swatch" style="background:#10b981"></i>${esc(cfg.moeLabel)}</div>`,
  ];
  if (cfg.hasPle) legendItems.push(`<div class="atlas-legend-row"><i class="swatch" style="background:#2dd4bf"></i>19.07 GiB Host-RAM PLE</div>`);
  if (cfg.hasLora) legendItems.push(`<div class="atlas-legend-row"><i class="swatch" style="background:${cfg.loraLoaded ? '#fbbf24' : 'rgba(251,191,36,0.35)'}"></i>Runtime PEFT LoRA ${cfg.loraLoaded ? '(ACTIVE)' : '(Baked Base · Ready)'}</div>`);
  document.getElementById('atlasLegend').innerHTML = legendItems.join('');

  if (obj) {
    document.getElementById('narrBadge').textContent = obj.meta;
    document.getElementById('narrTitle').textContent = obj.title;
    document.getElementById('narrSimple').textContent = obj.desc;
    document.getElementById('narrTech').textContent = obj.fact;
  } else {
    document.getElementById('narrBadge').textContent = cfg.isLive ? `LIVE · ${cfg.topo}` : `3D SCHEME · ${cfg.topo}`;
    document.getElementById('narrTitle').textContent = cfg.title;
    document.getElementById('narrSimple').textContent = cfg.simple;
    document.getElementById('narrTech').textContent = cfg.tech;
  }
  document.getElementById('narrChips').innerHTML = (cfg.chips || []).map(c => `<span class="narr-chip">${esc(c)}</span>`).join('');
}

// 3D math helpers
function makeCameraBasis(st) {
  const sp = Math.sin(st.phi);
  const cx = st.target.x + st.radius * sp * Math.sin(st.theta);
  const cy = st.target.y + st.radius * Math.cos(st.phi);
  const cz = st.target.z + st.radius * sp * Math.cos(st.theta);
  let fx = st.target.x - cx, fy = st.target.y - cy, fz = st.target.z - cz;
  const fl = Math.hypot(fx, fy, fz) || 1;
  fx /= fl; fy /= fl; fz /= fl;
  // right = normalize(forward x up(0,1,0))
  let rx = -fz, ry = 0, rz = fx;
  const rl = Math.hypot(rx, rz) || 1;
  rx /= rl; rz /= rl;
  // camUp = right x forward
  const ux = ry * fz - rz * fy;
  const uy = rz * fx - rx * fz;
  const uz = rx * fy - ry * fx;
  return { cx, cy, cz, fx, fy, fz, rx, ry, rz, ux, uy, uz };
}

function project3D(x, y, z, cam, W, H, fovScale) {
  const dx = x - cam.cx, dy = y - cam.cy, dz = z - cam.cz;
  const vz = dx * cam.fx + dy * cam.fy + dz * cam.fz;
  if (vz < 0.6) return null;
  const vx = dx * cam.rx + dy * cam.ry + dz * cam.rz;
  const vy = dx * cam.ux + dy * cam.uy + dz * cam.uz;
  const inv = fovScale / vz;
  return { sx: W * 0.5 + vx * inv, sy: H * 0.5 - vy * inv, depth: vz, scale: inv };
}

function drawLine3D(ctx, p0, p1, color, lw) {
  if (!p0 || !p1) return;
  ctx.strokeStyle = color;
  ctx.lineWidth = lw;
  ctx.beginPath();
  ctx.moveTo(p0.sx, p0.sy);
  ctx.lineTo(p1.sx, p1.sy);
  ctx.stroke();
}

function drawGlowDot(ctx, sx, sy, r, rgb, alpha) {
  if (r < 0.5 || alpha <= 0.01) return;
  const g = ctx.createRadialGradient(sx, sy, 0, sx, sy, r);
  g.addColorStop(0, `rgba(255,255,255,${Math.min(1, alpha * 1.15)})`);
  g.addColorStop(0.32, `rgba(${rgb},${alpha})`);
  g.addColorStop(1, `rgba(${rgb},0)`);
  ctx.fillStyle = g;
  ctx.beginPath();
  ctx.arc(sx, sy, r, 0, Math.PI * 2);
  ctx.fill();
}

function drawWireBox3D(ctx, x0, x1, y0, y1, z0, z1, cam, W, H, fov, strokeCol, fillCol, lw) {
  const corners = [
    [x0,y0,z0],[x1,y0,z0],[x1,y1,z0],[x0,y1,z0],
    [x0,y0,z1],[x1,y0,z1],[x1,y1,z1],[x0,y1,z1]
  ].map(c => project3D(c[0], c[1], c[2], cam, W, H, fov));
  if (corners.some(c => !c)) return null;
  const edges = [[0,1],[1,2],[2,3],[3,0],[4,5],[5,6],[6,7],[7,4],[0,4],[1,5],[2,6],[3,7]];
  if (fillCol) {
    ctx.fillStyle = fillCol;
    const faces = [[0,1,2,3],[4,5,6,7],[0,1,5,4],[3,2,6,7]];
    faces.forEach(f => {
      ctx.beginPath();
      ctx.moveTo(corners[f[0]].sx, corners[f[0]].sy);
      for (let i = 1; i < 4; i++) ctx.lineTo(corners[f[i]].sx, corners[f[i]].sy);
      ctx.closePath();
      ctx.fill();
    });
  }
  ctx.strokeStyle = strokeCol;
  ctx.lineWidth = lw;
  ctx.beginPath();
  edges.forEach(([a, b]) => {
    ctx.moveTo(corners[a].sx, corners[a].sy);
    ctx.lineTo(corners[b].sx, corners[b].sy);
  });
  ctx.stroke();
  return project3D((x0 + x1) * 0.5, y1 + 0.35, (z0 + z1) * 0.5, cam, W, H, fov);
}

function drawAtlas3D(dt) {
  const canvas = document.getElementById('atlasCanvas');
  const stageEl = document.getElementById('atlasStage');
  if (!canvas || !stageEl) return;

  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const rect = stageEl.getBoundingClientRect();
  const W = Math.max(320, Math.floor(rect.width * dpr));
  const H = Math.max(260, Math.floor(rect.height * dpr));
  if (canvas.width !== W || canvas.height !== H) { canvas.width = W; canvas.height = H; }
  const ctx = canvas.getContext('2d');
  ctx.clearRect(0, 0, W, H);

  atlasState.t += dt;
  if (atlasState.tourActive) {
    atlasState.tourTimer += dt;
    if (atlasState.tourTimer >= 5.5) {
      atlasState.tourTimer = 0;
      atlasState.tourIdx = (atlasState.tourIdx + 1) % TOUR_STOPS.length;
      applyTourStop(atlasState.tourIdx);
    }
  } else if (atlasState.autoOrbit && !atlasState.dragging) {
    atlasState.dTheta += dt * 0.11;
  }

  // Smooth exponential camera damping
  const k = 1 - Math.exp(-dt * 5.8);
  atlasState.theta += (atlasState.dTheta - atlasState.theta) * k;
  atlasState.phi += (atlasState.dPhi - atlasState.phi) * k;
  atlasState.radius += (atlasState.dRadius - atlasState.radius) * k;
  atlasState.target.x += (atlasState.dTarget.x - atlasState.target.x) * k;
  atlasState.target.y += (atlasState.dTarget.y - atlasState.target.y) * k;
  atlasState.target.z += (atlasState.dTarget.z - atlasState.target.z) * k;

  const cam = makeCameraBasis(atlasState);
  const fov = Math.min(W, H) * 1.18;
  const cfg = getActiveAtlasConfig();
  const d = cfg.liveData;
  const t = atlasState.t;
  const spread = atlasState.spread;

  // Live speed multiplier: 0 when truly idle in Live mode (unless user enables Sim Flow!)
  const liveDecTps = d ? (d.live_decode_tps || 0) : 0;
  const livePreTps = d ? (d.live_prefill_tps || 0) : 0;
  const simActive = atlasState.simFlow || !cfg.isLive;
  const globalActive = cfg.isLive
    ? (!!d && (d.active_requests > 0 || liveDecTps > 0.5 || livePreTps > 10 || (d.stages || []).some(s => s.active_now)))
    : atlasState.simFlow;

  // 1. Subtle 3D spatial dot-matrix lattice backdrop
  ctx.fillStyle = 'rgba(100, 116, 139, 0.28)';
  for (let i = 0; i < atlasState.stars.length; i++) {
    const s = atlasState.stars[i];
    const p = project3D(s.x, s.y, s.z, cam, W, H, fov);
    if (!p || p.sx < 0 || p.sx > W || p.sy < 0 || p.sy > H) continue;
    const rad = Math.max(0.6, s.s * dpr * (18 / p.depth));
    ctx.fillRect(p.sx, p.sy, rad, rad);
  }

  // Build render queue (depth-sorted drawables) + interactive hitboxes + projected HUD pins
  const drawables = [];
  const hitBoxes = [];
  const pins = [];
  const reps = cfg.replicas || [];
  const nReps = reps.length;
  const laneSpacingZ = (nReps === 1 ? 0 : (nReps === 2 ? 7.6 : 5.4)) * (1 + spread * 0.45);
  const layers = cfg.layers || [];
  const nLayers = layers.length;
  const baseSpanX = 21.5 * (1 + spread * 0.34);
  const hwMap = {};
  if (d && d.gpus) d.gpus.forEach(g => { hwMap[g.index] = g; });

  reps.forEach((rep, rIdx) => {
    const zCenter = (rIdx - (nReps - 1) * 0.5) * laneSpacingZ;
    const repStages = rep.stages || [];
    const splits = rep.splits || [];
    const nStages = splits.length;
    const stageGap = 1.45 + spread * 1.15;
    const totalW = baseSpanX + Math.max(0, nStages - 1) * stageGap;
    const xLeft = -totalW * 0.5;

    // Exact per-replica live activity (idle replicas stay calm & still!)
    const repStageActive = repStages.some(s => s && s.active_now);
    const repActive = atlasState.simFlow
      ? true
      : (cfg.isLive ? ((rep.active_requests || 0) > 0 || repStageActive) : false);
    const repPhase = atlasState.simFlow
      ? 'decode'
      : (repStages.find(s => s && s.active_now && s.phase !== 'idle')?.phase || ((rep.active_requests || 0) > 0 ? 'decode' : 'idle'));
    const repSparkSpeed = repActive
      ? (repPhase === 'prefill' ? 1.15 : (0.45 + Math.min(1.8, Math.max(liveDecTps, 40) / 80)))
      : 0;

    // Assign each layer an X position grouped by its GPU stage
    const layerCoords = [];
    const stageBounds = splits.map(() => ({ minX: 1e9, maxX: -1e9, count: 0 }));
    const stepX = baseSpanX / Math.max(1, nLayers - 1);

    for (let li = 0; li < nLayers; li++) {
      const l = layers[li];
      let stIdx = 0;
      for (let si = 0; si < splits.length; si++) {
        if (l.layer_idx >= splits[si][0] && l.layer_idx < splits[si][1]) { stIdx = si; break; }
      }
      const x = xLeft + li * stepX + stIdx * stageGap;
      layerCoords.push({ x, stIdx, l, li });
      if (x < stageBounds[stIdx].minX) stageBounds[stIdx].minX = x;
      if (x > stageBounds[stIdx].maxX) stageBounds[stIdx].maxX = x;
      stageBounds[stIdx].count++;
    }

    // 2. Replica GPU Stage Wireframe Enclosures + Intra-Replica PCIe Bridges
    for (let si = 0; si < nStages; si++) {
      const sb = stageBounds[si];
      if (sb.count === 0) continue;
      const stLive = repStages[si] || null;
      const gpuId = rep.gpus[si] ?? si;
      const hw = hwMap[gpuId] || null;
      const stIsHot = atlasState.simFlow ? true : !!(stLive && stLive.active_now);
      const phase = atlasState.simFlow ? 'decode' : (stIsHot ? stLive.phase : 'idle');
      const padX = 0.58;
      const bx0 = sb.minX - padX, bx1 = sb.maxX + padX;
      const by0 = -2.35, by1 = 2.45;
      const bz0 = zCenter - 2.05, bz1 = zCenter + 2.05;
      const midP = project3D((bx0 + bx1) * 0.5, 0, zCenter, cam, W, H, fov);
      const depth = midP ? midP.depth : 40;

      const phaseStroke = phase === 'prefill' ? 'rgba(34,211,238,0.88)'
        : phase === 'decode' ? 'rgba(16,185,129,0.9)'
        : phase === 'vision' ? 'rgba(245,158,11,0.88)'
        : phase === 'dflash2' ? 'rgba(167,139,250,0.88)'
        : 'rgba(100,116,139,0.28)';
      const phaseFill = phase === 'prefill' ? 'rgba(34,211,238,0.055)'
        : phase === 'decode' ? 'rgba(16,185,129,0.055)'
        : 'rgba(15,23,42,0.05)';

      drawables.push({
        depth: depth + 4,
        draw: () => {
          const topPin = drawWireBox3D(ctx, bx0, bx1, by0, by1, bz0, bz1, cam, W, H, fov, phaseStroke, phaseFill, (phase === 'idle' ? 1.0 : 2.0) * dpr);
          if (topPin) {
            const vramTxt = hw ? `${(hw.mem_used_mib/1024).toFixed(1)}G` : '';
            const phaseTxt = phase !== 'idle' ? ` · ${phase.toUpperCase()}` : ' · IDLE';
            const pinCls = phase === 'decode' ? 'emerald' : (phase === 'prefill' ? 'cyan' : (phase === 'vision' ? 'amber' : 'idle'));
            pins.push({
              x: topPin.sx / dpr, y: topPin.sy / dpr - 4,
              cls: pinCls,
              text: `${nReps > 1 ? 'R' + rIdx + ' · ' : ''}GPU ${gpuId}${vramTxt ? ' · ' + vramTxt : ''}${phaseTxt}`
            });
          }
        }
      });

      // PCIe Bridge ONLY between consecutive stages INSIDE the same replica (static when idle!)
      if (si < nStages - 1 && stageBounds[si + 1].count > 0) {
        const nx0 = stageBounds[si + 1].minX - padX;
        const nextSt = repStages[si + 1] || null;
        const linkHot = atlasState.simFlow || stIsHot || !!(nextSt && nextSt.active_now);
        const linkRgb = (phase === 'decode' || (nextSt && nextSt.phase === 'decode')) ? '16,185,129' : '34,211,238';
        drawables.push({
          depth: depth + 1,
          draw: () => {
            ctx.save();
            ctx.globalCompositeOperation = 'lighter';
            for (let b = -1; b <= 1; b++) {
              const p0 = project3D(bx1, b * 0.55, zCenter, cam, W, H, fov);
              const p1 = project3D(nx0, b * 0.55, zCenter, cam, W, H, fov);
              drawLine3D(ctx, p0, p1, linkHot ? `rgba(${linkRgb},0.72)` : 'rgba(100,116,139,0.22)', (linkHot ? 1.8 : 0.9) * dpr);
              if (linkHot) {
                const u = ((t * Math.max(0.5, repSparkSpeed) * 1.4 + b * 0.31 + rIdx * 0.4) % 1 + 1) % 1;
                const sp = project3D(bx1 + (nx0 - bx1) * u, b * 0.55, zCenter, cam, W, H, fov);
                if (sp) drawGlowDot(ctx, sp.sx, sp.sy, 6.8 * dpr, linkRgb, 0.94);
              }
            }
            ctx.restore();
          }
        });
      }
    }

    // 3. Input Orb + Vision ViT Prism (left of Stage 0 — static when idle!)
    const vitX = xLeft - 2.9;
    const vitHot = atlasState.simFlow || (!!(d && d.vision_active_now) && repActive);
    const vitP = project3D(vitX, 0.2, zCenter, cam, W, H, fov);
    if (vitP) {
      drawables.push({
        depth: vitP.depth,
        draw: () => {
          ctx.save();
          ctx.globalCompositeOperation = 'lighter';
          const col = cfg.visionLabel.includes('Off') || cfg.visionLabel.includes('Text') ? '56,189,248' : '245,158,11';
          for (let k = -1; k <= 1; k++) {
            const xk = vitX + k * 0.32;
            const c0 = project3D(xk, -1.25, zCenter - 0.95, cam, W, H, fov);
            const c1 = project3D(xk,  1.25, zCenter - 0.95, cam, W, H, fov);
            const c2 = project3D(xk,  1.25, zCenter + 0.95, cam, W, H, fov);
            const c3 = project3D(xk, -1.25, zCenter + 0.95, cam, W, H, fov);
            if (c0 && c1 && c2 && c3) {
              ctx.fillStyle = `rgba(${col},${vitHot ? 0.24 : 0.045})`;
              ctx.strokeStyle = `rgba(${col},${vitHot ? 0.95 : 0.3})`;
              ctx.lineWidth = (vitHot ? 1.5 : 0.95) * dpr;
              ctx.beginPath();
              ctx.moveTo(c0.sx, c0.sy); ctx.lineTo(c1.sx, c1.sy); ctx.lineTo(c2.sx, c2.sy); ctx.lineTo(c3.sx, c3.sy);
              ctx.closePath(); ctx.fill(); ctx.stroke();
            }
          }
          for (let f = -2; f <= 2; f++) {
            const p0 = project3D(vitX + 0.35, f * 0.45, zCenter, cam, W, H, fov);
            const p1 = project3D(xLeft, f * 0.65, zCenter, cam, W, H, fov);
            drawLine3D(ctx, p0, p1, `rgba(${col},${vitHot ? 0.72 : 0.14})`, (vitHot ? 1.3 : 0.8) * dpr);
          }
          if (vitHot) drawGlowDot(ctx, vitP.sx, vitP.sy, 14 * dpr, col, 0.9);
          ctx.restore();
          if (rIdx === 0) {
            pins.push({ x: vitP.sx / dpr, y: vitP.sy / dpr - 22, cls: vitHot ? 'amber' : 'idle', text: cfg.visionLabel });
          }
        }
      });
      hitBoxes.push({
        sx: vitP.sx / dpr, sy: vitP.sy / dpr, r: 22, depth: vitP.depth,
        data: {
          meta: `REPLICA ${rIdx} · GPU ${rep.gpus[0]} · INPUT`,
          title: `${cfg.visionLabel} & Token Embed`,
          desc: `Ingests prompt tokens and multimodal images on GPU ${rep.gpus[0]} before streaming activations into Stage 0.`,
          fact: d ? `Encoded: ${d.vision_images_encoded} img · Last ViT: ${(d.vision_last_ms || 0).toFixed(1)} ms` : `Native BF16 Vision Encoder`
        }
      });
    }

    // 4. Translucent Luminous Glass Layer Plates (calm when idle, wave-lit when active!)
    const showLora = cfg.hasLora && (cfg.loraLoaded || (!cfg.isLive && atlasState.simFlow));
    for (let i = 0; i < layerCoords.length; i++) {
      const { x, stIdx, l, li } = layerCoords[i];
      const attn = (l.attn_type || '').toLowerCase();
      const mlp = (l.mlp_type || '').toLowerCase();
      const isSparse = (attn === 'dsa' || attn === 'qsa');
      const isDense = (mlp === 'dense');
      const stLive = repStages[stIdx] || null;
      const stActive = atlasState.simFlow || !!(stLive && stLive.active_now);
      const wavePhase = stActive ? (0.5 + 0.5 * Math.sin(t * 9.5 - li * 0.55)) : 0;

      const baseRgb = isSparse ? '232,121,249' : (isDense ? '245,158,11' : '56,189,248');
      const rgb = stActive && stLive && stLive.phase === 'decode' && !isSparse ? '16,185,129' : baseRgb;
      const hHalf = isSparse ? 1.85 : 1.62;
      const wHalf = isSparse ? 1.48 : 1.32;
      const centerP = project3D(x, 0, zCenter, cam, W, H, fov);
      if (!centerP) continue;

      const isSel = (atlasState.selectedObj && atlasState.selectedObj._key === `${rIdx}-${l.layer_idx}`) ||
                    (atlasState.hoveredObj && atlasState.hoveredObj._key === `${rIdx}-${l.layer_idx}`);

      drawables.push({
        depth: centerP.depth,
        draw: () => {
          const c0 = project3D(x, -hHalf, zCenter - wHalf, cam, W, H, fov);
          const c1 = project3D(x,  hHalf, zCenter - wHalf, cam, W, H, fov);
          const c2 = project3D(x,  hHalf, zCenter + wHalf, cam, W, H, fov);
          const c3 = project3D(x, -hHalf, zCenter + wHalf, cam, W, H, fov);
          if (!c0 || !c1 || !c2 || !c3) return;
          ctx.save();
          ctx.globalCompositeOperation = 'lighter';
          const fillA = (stActive ? (isSparse ? 0.11 : 0.065) : (isSparse ? 0.05 : 0.028)) + wavePhase * 0.16 + (isSel ? 0.18 : 0);
          const edgeA = (stActive ? (isSparse ? 0.72 : 0.48) : (isSparse ? 0.42 : 0.24)) + wavePhase * 0.3 + (isSel ? 0.45 : 0);
          ctx.fillStyle = `rgba(${rgb},${Math.min(0.45, fillA)})`;
          ctx.strokeStyle = isSel ? 'rgba(255,255,255,0.95)' : `rgba(${rgb},${Math.min(1, edgeA)})`;
          ctx.lineWidth = (isSel ? 2.0 : (isSparse ? 1.2 : 0.8)) * dpr;
          ctx.beginPath();
          ctx.moveTo(c0.sx, c0.sy); ctx.lineTo(c1.sx, c1.sy); ctx.lineTo(c2.sx, c2.sy); ctx.lineTo(c3.sx, c3.sy);
          ctx.closePath(); ctx.fill(); ctx.stroke();

          // Internal neuron dots (dim static when idle, glowing when stage is active)
          const nDots = isSparse ? 5 : 3;
          for (let nd = 0; nd < nDots; nd++) {
            const fy = (((li * 17 + nd * 31) % 100) / 100 - 0.5) * (hHalf * 1.6);
            const fz = (((li * 29 + nd * 19) % 100) / 100 - 0.5) * (wHalf * 1.5);
            const dp = project3D(x, fy, zCenter + fz, cam, W, H, fov);
            if (dp) {
              const dr = (stActive ? (isSparse ? 2.8 : 2.1) : 1.5) * dpr * (28 / dp.depth);
              drawGlowDot(ctx, dp.sx, dp.sy, dr, rgb, stActive ? (0.55 + wavePhase * 0.4) : 0.22);
            }
          }

          // Golden PEFT LoRA crown ribbon ONLY when a runtime PEFT adapter is loaded
          if (showLora && (isSparse || li % 4 === 0)) {
            const la = project3D(x, hHalf + 0.16, zCenter - wHalf * 0.9, cam, W, H, fov);
            const lb = project3D(x, hHalf + 0.16, zCenter + wHalf * 0.9, cam, W, H, fov);
            drawLine3D(ctx, la, lb, 'rgba(251,191,36,0.95)', 2.4 * dpr);
          }
          ctx.restore();
        }
      });

      const gpuId = rep.gpus[stIdx] ?? stIdx;
      hitBoxes.push({
        sx: centerP.sx / dpr, sy: centerP.sy / dpr, r: Math.max(8, 12 * (34 / centerP.depth)), depth: centerP.depth,
        data: {
          _key: `${rIdx}-${l.layer_idx}`,
          meta: `${nReps > 1 ? 'REPLICA ' + rIdx + ' · ' : ''}GPU ${gpuId} · ${attn.toUpperCase()}`,
          title: `Layer / Slot L${l.layer_idx} (${isSparse ? cfg.sparseLabel : cfg.linearLabel})`,
          desc: `${isSparse ? 'Global sparse attention block with exact long-context Top-K retrieval.' : 'O(1)-memory linear recurrence mixer block.'} FFN: ${mlp.toUpperCase()}${l.n_experts ? ` (${l.n_experts} routed experts + shared)` : ''}.`,
          fact: stLive ? `GPU ${gpuId} · Phase: ${stLive.phase.toUpperCase()} · Step: ${stLive.last_step_ms.toFixed(2)} ms` : `Stage ${stIdx} on GPU ${gpuId}`
        }
      });
    }

    // 5. Horizontal Hyper-Connection / Residual Light Rivers (ZERO sparks when idle!)
    const riverCols = repPhase === 'prefill'
      ? ['34,211,238', '56,189,248', '45,212,191', '167,139,250']
      : ['16,185,129', '34,211,238', '45,212,191', '251,191,36'];
    const riverOffsets = [
      { y: -0.9, z: -0.55 }, { y: -0.3, z: 0.55 }, { y: 0.3, z: -0.55 }, { y: 0.9, z: 0.55 }
    ];
    const xRight = xLeft + totalW;
    drawables.push({
      depth: (project3D(0, 0, zCenter, cam, W, H, fov) || { depth: 36 }).depth - 0.5,
      draw: () => {
        ctx.save();
        ctx.globalCompositeOperation = 'lighter';
        riverOffsets.forEach((ro, ri) => {
          const col = riverCols[ri];
          ctx.strokeStyle = repActive ? `rgba(${col},0.34)` : 'rgba(100,116,139,0.12)';
          ctx.lineWidth = (repActive ? 1.2 : 0.75) * dpr;
          ctx.beginPath();
          let started = false;
          const phaseT = repActive ? t * 0.9 : 0;
          for (let s = 0; s <= 18; s++) {
            const u = s / 18;
            const x = xLeft + (xRight - xLeft) * u;
            const y = ro.y + Math.sin(u * Math.PI * 3 + ri + phaseT) * (repActive ? 0.16 : 0.08);
            const z = zCenter + ro.z + Math.cos(u * Math.PI * 2 + ri) * 0.1;
            const p = project3D(x, y, z, cam, W, H, fov);
            if (!p) continue;
            if (!started) { ctx.moveTo(p.sx, p.sy); started = true; } else ctx.lineTo(p.sx, p.sy);
          }
          ctx.stroke();

          // Traveling token sparks ONLY when this replica is actively computing!
          if (repActive && repSparkSpeed > 0) {
            for (let spIdx = 0; spIdx < 3; spIdx++) {
              const u = ((t * repSparkSpeed + spIdx * 0.333 + ri * 0.17 + rIdx * 0.25) % 1 + 1) % 1;
              const x = xLeft + (xRight - xLeft) * u;
              const y = ro.y + Math.sin(u * Math.PI * 3 + ri + phaseT) * 0.16;
              const z = zCenter + ro.z + Math.cos(u * Math.PI * 2 + ri) * 0.1;
              const p = project3D(x, y, z, cam, W, H, fov);
              if (p) drawGlowDot(ctx, p.sx, p.sy, 6.0 * dpr, col, 0.94);
            }
          }
        });
        ctx.restore();
      }
    });

    // 6. MoE Expert Constellation Cloud (ONLY flashes from real live GPU counters or Sim Flow!)
    const exData = (d && d.experts && d.experts.num_layers > 0) ? d.experts : null;
    const moeY = -3.35 - spread * 0.65;
    const moeCenterP = project3D(0, moeY, zCenter, cam, W, H, fov);
    if (moeCenterP) {
      drawables.push({
        depth: moeCenterP.depth,
        draw: () => {
          ctx.save();
          ctx.globalCompositeOperation = 'lighter';
          const nCols = 32, nRows = 4;
          for (let ix = 0; ix < nCols; ix++) {
            for (let iz = 0; iz < nRows; iz++) {
              const exX = xLeft + ((ix + 0.5) / nCols) * totalW;
              const exZ = zCenter + (iz - (nRows - 1) * 0.5) * 0.85;
              const p = project3D(exX, moeY, exZ, cam, W, H, fov);
              if (!p) continue;
              let hot = 0;
              if (atlasState.simFlow) {
                const pulse = Math.sin(t * 2.8 + ix * 0.9 + iz * 1.7 + rIdx * 2.1);
                hot = pulse > 0.78 ? (pulse - 0.78) * 4.2 : 0;
              } else if (cfg.isLive && exData && repActive) {
                const rBuf = (repGlowBufs[rIdx] && repGlowBufs[rIdx].length > 0) ? repGlowBufs[rIdx] : glowBuf;
                if (rBuf && rBuf.length > 0) {
                  const rr = Math.floor((ix / nCols) * rBuf.length);
                  const ee = Math.floor(((iz + (ix % 4) * nRows) / (nRows * 4)) * rBuf[0].length);
                  hot = rBuf[rr] ? (rBuf[rr][ee] || 0) : 0;
                }
              }
              if (hot > 0.12) {
                const rgb = hot > 0.55 ? '251,191,36' : '34,211,238';
                const rad = (4.2 + hot * 4.5) * dpr * (32 / p.depth);
                drawGlowDot(ctx, p.sx, p.sy, rad, rgb, 0.9);
              } else {
                const rad = 1.6 * dpr * (32 / p.depth);
                drawGlowDot(ctx, p.sx, p.sy, rad, '16,185,129', 0.16);
              }
            }
          }
          ctx.restore();
          if (rIdx === nReps - 1) {
            pins.push({ x: moeCenterP.sx / dpr, y: moeCenterP.sy / dpr + 22, cls: repActive ? 'emerald' : 'idle', text: cfg.moeLabel });
          }
        }
      });
      hitBoxes.push({
        sx: moeCenterP.sx / dpr, sy: moeCenterP.sy / dpr, r: 24, depth: moeCenterP.depth,
        data: {
          meta: `REPLICA ${rIdx} · SPARSE MoE`,
          title: cfg.moeLabel,
          desc: 'Routed sparse MoE experts firing per token with GPU-native atomic counters captured directly inside CUDA Graphs.',
          fact: exData ? `${exData.num_layers} MoE layers × ${exData.num_experts} experts · Peak delta +${exData.delta_max}` : cfg.moeLabel
        }
      });
    }

    // 7. Qwen4 Host-RAM FP8 PLE Bank (below Layer 1!)
    if (cfg.hasPle) {
      const pleX = layerCoords[Math.min(1, layerCoords.length - 1)]?.x || (xLeft + 1);
      const pleP = project3D(pleX, -4.6, zCenter, cam, W, H, fov);
      if (pleP) {
        drawables.push({
          depth: pleP.depth,
          draw: () => {
            drawWireBox3D(ctx, pleX - 1.5, pleX + 1.5, -5.0, -4.2, zCenter - 1.2, zCenter + 1.2, cam, W, H, fov, 'rgba(45,212,191,0.75)', 'rgba(45,212,191,0.08)', 1.3 * dpr);
            const p0 = project3D(pleX, -4.2, zCenter, cam, W, H, fov);
            const p1 = project3D(pleX, -1.65, zCenter, cam, W, H, fov);
            drawLine3D(ctx, p0, p1, 'rgba(45,212,191,0.55)', 1.4 * dpr);
            pins.push({ x: pleP.sx / dpr, y: pleP.sy / dpr + 22, cls: 'teal', text: '19.07 GiB Pin-RAM UVA PLE' });
          }
        });
        hitBoxes.push({
          sx: pleP.sx / dpr, sy: pleP.sy / dpr, r: 22, depth: pleP.depth,
          data: {
            meta: 'HOST RAM ZERO-COPY UVA · LAYER 1',
            title: '19.07 GiB Pin-RAM PLE N-Gram Bank',
            desc: 'Per-layer embedding n-gram table pinned in host RAM (0 GiB VRAM!). Only active batch rows stream directly to GPU Layer 1 via zero-copy UVA.',
            fact: '0.00 GiB VRAM · 19.07 GiB Pinned Host RAM'
          }
        });
      }
    }

    // 8. Speculative Drafter Holographic Ring (stationary when idle, spinning when drafting!)
    const specX = xRight + 2.85;
    const specP = project3D(specX, 0.1, zCenter, cam, W, H, fov);
    const specHot = atlasState.simFlow || (!!(d && d.dflash2_active_now) && repActive);
    if (specP) {
      drawables.push({
        depth: specP.depth,
        draw: () => {
          ctx.save();
          ctx.globalCompositeOperation = 'lighter';
          const ringR = 1.45;
          const spin = specHot ? t * 1.4 : 0;
          ctx.strokeStyle = `rgba(167,139,250,${specHot ? 0.95 : 0.28})`;
          ctx.lineWidth = (specHot ? 2.2 : 1.0) * dpr;
          ctx.beginPath();
          for (let a = 0; a <= 28; a++) {
            const ang = (a / 28) * Math.PI * 2 + spin;
            const p = project3D(specX + Math.sin(ang) * 0.35, Math.cos(ang) * ringR, zCenter + Math.sin(ang) * ringR, cam, W, H, fov);
            if (!p) continue;
            if (a === 0) ctx.moveTo(p.sx, p.sy); else ctx.lineTo(p.sx, p.sy);
          }
          ctx.stroke();
          // Draft-token satellites (only spin & glow bright while drafting!)
          for (let k = 0; k < 3; k++) {
            const ang = (specHot ? t * 2.6 : 0.4) + k * ((Math.PI * 2) / 3);
            const sp = project3D(specX + Math.sin(ang) * 0.35, Math.cos(ang) * ringR, zCenter + Math.sin(ang) * ringR, cam, W, H, fov);
            if (sp) drawGlowDot(ctx, sp.sx, sp.sy, (specHot ? 7.2 : 2.6) * dpr, '167,139,250', specHot ? 0.95 : 0.28);
          }
          const pLast = project3D(xRight, 0, zCenter, cam, W, H, fov);
          drawLine3D(ctx, pLast, specP, `rgba(167,139,250,${specHot ? 0.8 : 0.18})`, (specHot ? 1.5 : 0.9) * dpr);
          if (specHot) drawGlowDot(ctx, specP.sx, specP.sy, 14 * dpr, '167,139,250', 0.88);
          ctx.restore();
          if (rIdx === 0) {
            const meanTxt = d && d.dflash2_mean_tok_per_step > 0 ? ` (${d.dflash2_mean_tok_per_step.toFixed(2)} tok/s)` : '';
            pins.push({ x: specP.sx / dpr, y: specP.sy / dpr - 24, cls: specHot ? 'violet' : 'idle', text: `${cfg.specLabel}${meanTxt}` });
          }
        }
      });
      hitBoxes.push({
        sx: specP.sx / dpr, sy: specP.sy / dpr, r: 24, depth: specP.depth,
        data: {
          meta: `REPLICA ${rIdx} · GPU ${rep.gpus[rep.gpus.length - 1]} · SPEC DECODE`,
          title: `${cfg.specLabel} & Output LM Head`,
          desc: 'Drafts K future tokens per forward pass inside captured CUDA Graphs, verified losslessly by the exact BF16 target LM head.',
          fact: d ? `Mean: ${(d.dflash2_mean_tok_per_step || 0).toFixed(2)} tok/step · Steps: ${fmtNum(d.dflash2_steps)} · Acc: ${fmtNum(d.dflash2_accepted_drafts)}` : cfg.specLabel
        }
      });
    }

    // 9. Native Latent JEPA Bilinear Tangent Fiber Arc (Midpoint Slot 38 -> JEPA Prism -> Final Slot 71)
    if (d && d.jepa && layerCoords.length >= 2) {
      const jepa = d.jepa;
      const midEntry = layerCoords.find(c => c.l.layer_idx >= 36) || layerCoords[Math.floor(layerCoords.length / 2)];
      const finEntry = layerCoords[layerCoords.length - 1];
      const midX = midEntry.x;
      const finX = finEntry.x;
      const jepaX = (midX + finX) * 0.5;
      const jepaY = 3.55 + spread * 0.45;
      const jepaP = project3D(jepaX, jepaY, zCenter, cam, W, H, fov);
      const jepaLoaded = !!jepa.loaded;
      const jepaMode = (jepa.default_mode || 'off').toLowerCase();
      const jepaActive = jepaLoaded && jepaMode !== 'off';
      const sc = jepa.last_score || null;
      const pSuc = sc ? Number(sc.p_success || 0) : 0;
      const pSpi = sc ? Number(sc.p_spiral || 0) : 0;
      const tMargin = sc ? Number(sc.tangent_margin || 0) : 0;
      const thresh = (jepa.config && jepa.config.spiral_thresh) ? jepa.config.spiral_thresh : 0.82;
      const jepaHot = atlasState.simFlow || (jepaActive && (repActive || (jepa.checks_run || 0) > 0)) || ((jepa.extracts_run || 0) > 0 && repActive);
      const jepaRgb = !jepaLoaded ? '129,140,248'
        : (!jepaActive ? '99,102,241'
        : (pSpi >= thresh ? '244,63,94' : (pSpi >= 0.5 ? '245,158,11' : '34,211,238')));

      if (jepaP) {
        drawables.push({
          depth: jepaP.depth - 0.8,
          draw: () => {
            ctx.save();
            ctx.globalCompositeOperation = 'lighter';
            // Draw elevated parabolic tangent fiber arcs: L38 (z_mid) -> JEPA Prism -> L71 (z_fin)
            const drawArc = (x0, y0, x1, y1, ctrlY, rgbStr, alpha, widthPx, speedDir) => {
              ctx.strokeStyle = `rgba(${rgbStr},${alpha})`;
              ctx.lineWidth = widthPx * dpr;
              ctx.beginPath();
              let started = false;
              for (let s = 0; s <= 18; s++) {
                const u = s / 18;
                const omt = 1 - u;
                const ax = omt * omt * x0 + 2 * omt * u * ((x0 + x1) * 0.5) + u * u * x1;
                const ay = omt * omt * y0 + 2 * omt * u * ctrlY + u * u * y1;
                const az = zCenter + Math.sin(u * Math.PI) * 0.45;
                const pt = project3D(ax, ay, az, cam, W, H, fov);
                if (!pt) continue;
                if (!started) { ctx.moveTo(pt.sx, pt.sy); started = true; } else ctx.lineTo(pt.sx, pt.sy);
              }
              ctx.stroke();
              if (jepaHot) {
                for (let k = 0; k < 2; k++) {
                  const u = ((t * 0.95 * speedDir + k * 0.5 + rIdx * 0.3) % 1 + 1) % 1;
                  const omt = 1 - u;
                  const ax = omt * omt * x0 + 2 * omt * u * ((x0 + x1) * 0.5) + u * u * x1;
                  const ay = omt * omt * y0 + 2 * omt * u * ctrlY + u * u * y1;
                  const az = zCenter + Math.sin(u * Math.PI) * 0.45;
                  const pt = project3D(ax, ay, az, cam, W, H, fov);
                  if (pt) drawGlowDot(ctx, pt.sx, pt.sy, 6.2 * dpr, rgbStr, 0.95);
                }
              }
            };

            const arcAlpha = jepaHot ? 0.82 : (jepaLoaded ? 0.46 : 0.22);
            const arcW = jepaHot ? 2.0 : (jepaLoaded ? 1.3 : 0.9);
            drawArc(midX, 1.85, jepaX, jepaY, jepaY + 0.55, jepaRgb, arcAlpha, arcW, 1.0);
            drawArc(jepaX, jepaY, finX, 1.85, jepaY + 0.55, jepaLoaded ? '16,185,129' : jepaRgb, arcAlpha, arcW, 1.0);

            // B2 Latent Rewind 3D Overlay: gold peak t* waypoint + red cliff derailment arc + emerald rescue pulse
            const traj = Array.isArray(jepa.trajectory) ? jepa.trajectory : [];
            const hasRewind = (jepa.rewinds_triggered || 0) > 0 || traj.some(pt => pt.is_rewind_anchor);
            const hasCliff = traj.some(pt => pt.is_cliff);
            if (jepaLoaded && (jepaMode === 'latent_rewind' || hasRewind || hasCliff)) {
              if (hasCliff) {
                drawArc(jepaX, jepaY, finX, 1.85, jepaY + 1.15, '244,63,94', 0.45, 1.2, -0.7);
              }
              const starP = project3D(jepaX, jepaY + 1.05, zCenter + 0.25, cam, W, H, fov);
              if (starP) {
                drawGlowDot(ctx, starP.sx, starP.sy, (hasRewind ? 8.0 : 5.0) * dpr, '250,204,21', hasRewind ? 0.96 : 0.65);
              }
            }

            // JEPA Bilinear Tangent Octahedron / Diamond Node
            const rNode = jepaActive ? 0.72 : 0.52;
            const nTop = project3D(jepaX, jepaY + rNode, zCenter, cam, W, H, fov);
            const nBot = project3D(jepaX, jepaY - rNode, zCenter, cam, W, H, fov);
            const nL = project3D(jepaX - rNode * 1.3, jepaY, zCenter, cam, W, H, fov);
            const nR = project3D(jepaX + rNode * 1.3, jepaY, zCenter, cam, W, H, fov);
            if (nTop && nBot && nL && nR) {
              ctx.fillStyle = `rgba(${jepaRgb},${jepaActive ? 0.28 : 0.1})`;
              ctx.strokeStyle = `rgba(${jepaRgb},${jepaActive ? 0.95 : 0.45})`;
              ctx.lineWidth = (jepaActive ? 1.8 : 1.1) * dpr;
              ctx.beginPath();
              ctx.moveTo(nTop.sx, nTop.sy); ctx.lineTo(nR.sx, nR.sy);
              ctx.lineTo(nBot.sx, nBot.sy); ctx.lineTo(nL.sx, nL.sy);
              ctx.closePath(); ctx.fill(); ctx.stroke();
            }
            // Tap anchors on L38 and L71
            const pMidTop = project3D(midX, 1.85, zCenter, cam, W, H, fov);
            const pFinTop = project3D(finX, 1.85, zCenter, cam, W, H, fov);
            if (pMidTop) drawGlowDot(ctx, pMidTop.sx, pMidTop.sy, (jepaHot ? 6.5 : 3.5) * dpr, jepaRgb, jepaHot ? 0.95 : 0.45);
            if (pFinTop) drawGlowDot(ctx, pFinTop.sx, pFinTop.sy, (jepaHot ? 6.5 : 3.5) * dpr, '16,185,129', jepaHot ? 0.95 : 0.45);
            if (jepaHot) drawGlowDot(ctx, jepaP.sx, jepaP.sy, 15 * dpr, jepaRgb, 0.92);
            ctx.restore();

            if (rIdx === 0) {
              const modeTxt = jepaLoaded ? jepaMode.toUpperCase() : 'TAP READY';
              const scTxt = sc ? ` · suc ${(pSuc * 100).toFixed(0)}% / spi ${(pSpi * 100).toFixed(0)}%` : '';
              const rwTxt = (jepa.rewinds_triggered || 0) > 0 ? ` · RW ${jepa.rewinds_rescued || 0}/${jepa.rewinds_triggered}` : '';
              const pinCls = !jepaLoaded ? 'idle' : (pSpi >= thresh ? 'amber' : (jepaActive ? 'cyan' : 'idle'));
              pins.push({ x: jepaP.sx / dpr, y: jepaP.sy / dpr - 20, cls: pinCls, text: `JEPA L38→L71 · ${modeTxt}${scTxt}${rwTxt}` });
            }
          }
        });
        hitBoxes.push({
          sx: jepaP.sx / dpr, sy: jepaP.sy / dpr, r: 24, depth: jepaP.depth,
          data: {
            _key: `jepa-${rIdx}`,
            meta: `REPLICA ${rIdx} · NATIVE LATENT JEPA v3 (SLOT 38 → SLOT 71)`,
            title: `Temporal Step-PRM & Latent Rewind JEPA (${jepaLoaded ? jepaMode.toUpperCase() : 'UNLOADED · TAPS ARMED'})`,
            desc: `Zero-overhead midpoint tap (Slot 38 z_mid) + post-RMSNorm final tap (Slot 71 z_fin). Tracks live 64-tok Step-PRM ΔU_k, B3 zero-label temporal physics (tortuosity/loop-sim/velocity), SpiralBreaker, Guarded-Bo2, and B2 Latent Rewind to peak t*.`,
            fact: `Params: ${fmtNum(jepa.num_params || 0)} · Checks: ${fmtNum(jepa.checks_run || 0)} · Breaks: ${(jepa.spiral_breaks_jepa || 0)} JEPA / ${(jepa.spiral_breaks_reserve || 0)} rsv · Rewinds: ${fmtNum(jepa.rewinds_rescued || 0)}/${fmtNum(jepa.rewinds_triggered || 0)} · Zero-Label SSL: ${fmtNum(jepa.ssl_zero_label_steps || 0)} · Bo2: ${fmtNum(jepa.bo2_prunes || 0)}/${fmtNum(jepa.bo2_runs || 0)}${sc ? ` · Margin: ${tMargin >= 0 ? '+' : ''}${tMargin.toFixed(3)}` : ''}${d.jepa_replay ? ` · Replay: ${fmtNum(d.jepa_replay.total_records || 0)}/${fmtNum(d.jepa_replay.max_records || 1500)}` : ''}`
          }
        });
      }
    }
  });

  // Depth sort back-to-front (painter's algorithm)
  drawables.sort((a, b) => b.depth - a.depth);
  for (let i = 0; i < drawables.length; i++) drawables[i].draw();

  atlasState.hitBoxes = hitBoxes;

  // Update projected DOM micro-annotations
  const labelsEl = document.getElementById('atlasLabels');
  labelsEl.innerHTML = pins
    .filter(p => p.x > 16 && p.x < rect.width - 16 && p.y > 14 && p.y < rect.height - 14)
    .map(p => `<div class="atlas-pin ${p.cls}" style="left:${p.x.toFixed(1)}px;top:${p.y.toFixed(1)}px">${esc(p.text)}</div>`)
    .join('');

  // Hover hit-test & SVG laser tether to floating inspector card
  let foundHover = null;
  if (!atlasState.dragging && atlasState.mouseX >= 0) {
    let bestD = 9999;
    for (const hb of hitBoxes) {
      const dist = Math.hypot(hb.sx - atlasState.mouseX, hb.sy - atlasState.mouseY);
      if (dist <= hb.r && hb.depth < bestD) {
        bestD = hb.depth;
        foundHover = hb;
      }
    }
  }
  const prevHoverKey = atlasState.hoveredObj ? atlasState.hoveredObj.title : null;
  atlasState.hoveredObj = foundHover ? foundHover.data : null;
  if ((atlasState.hoveredObj ? atlasState.hoveredObj.title : null) !== prevHoverKey && !atlasState.selectedObj) {
    refreshAtlasNarrator();
  }

  const activePin = foundHover || (atlasState.selectedObj ? hitBoxes.find(h => h.data.title === atlasState.selectedObj.title) : null);
  const floatCard = document.getElementById('atlasFloatCard');
  const tetherSvg = document.getElementById('atlasTetherSvg');
  if (activePin) {
    document.getElementById('afMeta').textContent = activePin.data.meta;
    document.getElementById('afTitle').textContent = activePin.data.title;
    document.getElementById('afDesc').textContent = activePin.data.desc;
    document.getElementById('afFact').textContent = activePin.data.fact;
    floatCard.classList.add('visible');
    const fx = rect.width - 276, fy = 58;
    tetherSvg.innerHTML = `
      <line x1="${activePin.sx.toFixed(1)}" y1="${activePin.sy.toFixed(1)}" x2="${fx.toFixed(1)}" y2="${fy.toFixed(1)}"
            stroke="rgba(34,211,238,0.75)" stroke-width="1.3" stroke-dasharray="4 3" />
      <circle cx="${activePin.sx.toFixed(1)}" cy="${activePin.sy.toFixed(1)}" r="4.5" fill="#22d3ee" />
      <circle cx="${fx.toFixed(1)}" cy="${fy.toFixed(1)}" r="3" fill="#22d3ee" />
    `;
  } else {
    floatCard.classList.remove('visible');
    tetherSvg.innerHTML = '';
  }

  // Live HUD corner readout (crystal-clear Idle vs Prefilling vs Decoding state!)
  const hud = document.getElementById('atlasLiveHud');
  hud.classList.toggle('active', globalActive || atlasState.simFlow);
  if (atlasState.simFlow) {
    hud.innerHTML = `<span style="color:var(--violet)">● SIM FLOW</span> · <span>${esc(cfg.topo)}</span>`;
  } else if (cfg.isLive && d) {
    if (!globalActive) {
      hud.innerHTML = `<span style="color:var(--muted)">● IDLE · Standby</span> · <span>0/${d.num_slots} active</span> · <span style="color:var(--cyan)">${esc(d.topology_label)}</span>`;
    } else if (livePreTps > liveDecTps * 3 && livePreTps > 50) {
      hud.innerHTML = `<span style="color:var(--cyan)">● PREFILLING</span> · <b>${fmtNum(livePreTps)} tok/s</b> · <span>${d.active_requests}/${d.num_slots} active</span>`;
    } else {
      hud.innerHTML = `<span style="color:var(--emerald)">● DECODING</span> · <b>${liveDecTps.toFixed(1)} tok/s</b> · <span>${d.active_requests}/${d.num_slots} active</span>`;
    }
  } else {
    hud.innerHTML = `<span style="color:var(--muted)">● 3D PREVIEW (Static)</span> · <span>${esc(cfg.topo)}</span>`;
  }
}

// Mouse & touch orbit/pan/zoom/click bindings on 3D Atlas stage
(function bindAtlasControls() {
  const stage = document.getElementById('atlasStage');
  if (!stage) return;
  stage.addEventListener('mousedown', e => {
    atlasState.dragging = true;
    atlasState.panning = (e.button === 2) || e.shiftKey;
    atlasState.px = e.clientX; atlasState.py = e.clientY;
    atlasState.autoOrbit = false;
    document.getElementById('btnOrbit').classList.remove('active');
  });
  window.addEventListener('mousemove', e => {
    const r = stage.getBoundingClientRect();
    atlasState.mouseX = e.clientX - r.left;
    atlasState.mouseY = e.clientY - r.top;
    if (!atlasState.dragging) return;
    const dx = e.clientX - atlasState.px, dy = e.clientY - atlasState.py;
    atlasState.px = e.clientX; atlasState.py = e.clientY;
    if (atlasState.panning) {
      const s = atlasState.dRadius * 0.0016;
      atlasState.dTarget.x -= Math.cos(atlasState.theta) * dx * s;
      atlasState.dTarget.z += Math.sin(atlasState.theta) * dx * s;
      atlasState.dTarget.y += dy * s;
    } else {
      atlasState.dTheta -= dx * 0.0065;
      atlasState.dPhi = Math.max(0.28, Math.min(Math.PI - 0.28, atlasState.dPhi - dy * 0.006));
    }
  });
  window.addEventListener('mouseup', () => { atlasState.dragging = false; atlasState.panning = false; });
  stage.addEventListener('mouseleave', () => { atlasState.mouseX = -999; atlasState.mouseY = -999; });
  stage.addEventListener('wheel', e => {
    e.preventDefault();
    atlasState.dRadius = Math.max(12, Math.min(62, atlasState.dRadius + e.deltaY * 0.02));
  }, { passive: false });
  stage.addEventListener('contextmenu', e => e.preventDefault());
  stage.addEventListener('click', () => {
    if (atlasState.hoveredObj) {
      atlasState.selectedObj = atlasState.hoveredObj;
      refreshAtlasNarrator();
    } else if (atlasState.selectedObj) {
      atlasState.selectedObj = null;
      refreshAtlasNarrator();
    }
  });
})();

/* =========================================================================
 * ARCHITECTURE SPECS, SPECIALTY (LoRA / SANDBOX / PLE) & REPLICA PIPELINE
 * ========================================================================= */

function renderModelSpecs(d) {
  const sp = d.model_specs;
  if (!sp) return;
  document.getElementById('specFamilyPill').textContent = `${sp.family_display} · ${d.topology_label}`;
  const items = [
    ['Model Family', sp.family_display],
    ['Parallel Topology', `${d.topology_label} (${d.num_replicas} replica × PP${d.pp_depth})`],
    ['Parameter Scale', sp.total_params],
    ['Quantization / Precision', sp.precision],
    ['Dimensions', `hidden ${fmtNum(sp.hidden_size)} · vocab ${fmtNum(sp.vocab_size)}`],
    ['Hybrid Attention Mix', sp.mixer_summary],
    ['MoE Architecture', sp.moe_summary],
    ['Speculative Drafter', sp.spec_summary],
    ['Vision & Specials', `${sp.vision_summary} · ${sp.extra_feature}`],
  ];
  document.getElementById('modelSpecGrid').innerHTML = items.map(([k, v]) => `
    <div class="spec-cell">
      <div class="spec-k">${esc(k)}</div>
      <div class="spec-v">${esc(v)}</div>
    </div>
  `).join('');

  // Right specialty card (LoRA on NemoChonk, Sandbox/Tiers on GLM, PLE/Doorbell on Qwen4)
  const titleEl = document.getElementById('specialtyTitle');
  const subEl = document.getElementById('specialtySub');
  const badgeEl = document.getElementById('specialtyBadge');
  const bodyEl = document.getElementById('specialtyBody');

  if (sp.supports_lora) {
    const lora = d.lora || { loaded: false, num_targets: 0, total_lora_params: 0, ranks: [], use_rslora: false, load_ms: 0, stage_counts: [] };
    const jepa = d.jepa || { loaded: false, default_mode: 'off', num_params: 0, checks_run: 0, spiral_breaks_jepa: 0, spiral_breaks_reserve: 0, bo2_runs: 0, bo2_prunes: 0, extracts_run: 0, last_score: null, config: null };
    const jMode = (jepa.default_mode || 'off').toLowerCase();
    const sc = jepa.last_score || null;
    const pSucPct = sc ? Math.max(0, Math.min(100, sc.p_success * 100)) : 0;
    const pSpiPct = sc ? Math.max(0, Math.min(100, sc.p_spiral * 100)) : 0;
    const spiThresh = (jepa.config && jepa.config.spiral_thresh) ? jepa.config.spiral_thresh : 0.82;
    const tanMargin = sc ? Number(sc.tangent_margin || 0) : 0;

    titleEl.textContent = 'Native Latent JEPA & PEFT LoRA Control';
    subEl.textContent = d.family_id === 'dory2'
      ? 'Live Loop-State → Norm-F Tangent JEPA (z_mid[3072] → z_fin[3072]) + zero-restart BF16 LoRA merge'
      : 'Live Slot-38→Slot-71 Tangent JEPA (SpiralBreaker / Guarded-Bo2) + zero-restart BF16 LoRA merge';
    badgeEl.textContent = jepa.loaded ? `JEPA ${jMode.toUpperCase()}` : (lora.loaded ? 'LORA ACTIVE' : 'JEPA TAPS READY');
    badgeEl.className = 'stage-badge ' + (jepa.loaded && jMode !== 'off' ? 'prefill' : (lora.loaded ? 'vision' : 'decode'));

    const modeBtn = (m, lbl, tip) => `<button class="btn ${jMode === m ? 'active' : ''}" title="${esc(tip)}" style="padding:3px 8px;font-size:11px;" onclick="setJepaMode('${m}')">${lbl}</button>`;
    const jr = d.jepa_replay || null;
    const gate = d.jepa_last_gate || null;
    const headBase = jepa.jepa_dir ? String(jepa.jepa_dir).split('/').filter(Boolean).pop() : 'none';
    const onlineVer = jr ? `v${jr.updates_promoted || 0}` : 'v0';
    const valMeta = (jepa.config && jepa.config.val_success_auroc != null)
      ? ` · Val suc ${(jepa.config.val_success_auroc * 100).toFixed(1)}% / spi ${((jepa.config.val_spiral_auroc || 0) * 100).toFixed(1)}%`
      : '';
    const gateDeltas = gate && gate.anchor_suc_auroc
      ? ` · Anchor suc ${(gate.anchor_suc_auroc[0]*100).toFixed(1)}%→${(gate.anchor_suc_auroc[1]*100).toFixed(1)}%, spi ${(gate.anchor_spi_auroc[0]*100).toFixed(1)}%→${(gate.anchor_spi_auroc[1]*100).toFixed(1)}%, FPR ${(gate.pass_fpr*100).toFixed(1)}%`
      : '';
    const gateLine = gate ? ` · Last gate: <b style="color:${gate.promoted ? 'var(--emerald)' : '#fb7185'};">${gate.promoted ? 'PROMOTED' : 'REJECTED'}</b>${gate.reason ? ` (${esc(String(gate.reason))})` : ''}${gateDeltas}` : '';
    const jrBlock = jr ? `
      <div style="padding:9px 10px;border-radius:10px;background:rgba(16,185,129,0.05);border:1px solid rgba(16,185,129,0.22);display:flex;flex-direction:column;gap:8px;">
        <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap;">
          <div style="font-size:12px;font-weight:700;color:var(--emerald);">
            Online JEPA Replay (${esc(headBase)} · ${onlineVer})
            <button class="help-pill" onclick="openHelpModal('online')" title="How Online JEPA, Zero-Label SSL &amp; the Shadow Gate work">?</button>
            <span style="color:var(--muted);font-weight:500;font-size:11px;">· ${fmtNum(jr.total_records || 0)} / ${fmtNum(jr.max_records || 1500)} records</span>
          </div>
          <div style="display:flex;gap:4px;flex-wrap:wrap;">
            <button class="btn ${jr.enabled ? 'active' : ''}" style="padding:3px 8px;font-size:11px;" onclick="setJepaOnlineLog(${jr.enabled ? 'false' : 'true'})">Online Learning ${jr.enabled ? 'ON' : 'OFF'}</button>
            <button class="btn" style="padding:3px 8px;font-size:11px;" onclick="jepaUpdateNow()">Update now</button>
          </div>
        </div>
        <div class="hw-meta" style="font-size:11px;">
          <span>Labeled: spiral <b>${fmtNum(jr.labeled_spiral || 0)}</b> · success <b>${fmtNum(jr.labeled_success || 0)}</b> · Zero-Label SSL <b>${fmtNum(jepa.ssl_zero_label_steps || 0)}</b></span>
          <span>Gate: promoted <b>${fmtNum(jr.updates_promoted || 0)}</b> · rejected <b>${fmtNum(jr.updates_rejected || 0)}</b>${gateLine}</span>
        </div>
      </div>` : '';

    const phys = jepa.last_physics || null;
    const traj = Array.isArray(jepa.trajectory) ? jepa.trajectory : [];
    const buildPrmSparkline = (pts) => {
      if (!pts || pts.length < 2) {
        return `<div style="font-size:10.5px;color:var(--muted);padding:6px 0;">Awaiting 64-tok [THINK] trajectory checkpoints for live Step-PRM ΔU_k sparkline...</div>`;
      }
      const W = 320, H = 56, pad = 6;
      const us = pts.map(p => Number(p.utility || 0));
      const uMin = Math.min(-0.2, ...us), uMax = Math.max(1.15, ...us);
      const span = Math.max(0.1, uMax - uMin);
      const xy = pts.map((p, i) => [
        pad + (i / Math.max(1, pts.length - 1)) * (W - 2 * pad),
        H - pad - ((Number(p.utility || 0) - uMin) / span) * (H - 2 * pad),
        p,
      ]);
      const poly = xy.map(([x, y]) => `${x.toFixed(1)},${y.toFixed(1)}`).join(' ');
      const dots = xy.map(([x, y, p]) => {
        if (p.is_rewind_anchor) return `<polygon points="${x.toFixed(1)},${(y-4.5).toFixed(1)} ${(x+4.5).toFixed(1)},${y.toFixed(1)} ${x.toFixed(1)},${(y+4.5).toFixed(1)} ${(x-4.5).toFixed(1)},${y.toFixed(1)}" fill="#facc15" />`;
        if (p.is_cliff) return `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="3.2" fill="#f43f5e" />`;
        return '';
      }).join('');
      const lastPt = pts[pts.length - 1];
      const dU = Number(lastPt.delta_u || 0);
      return `
        <div style="display:flex;align-items:center;justify-content:space-between;font-size:10.5px;color:var(--muted);margin-bottom:2px;">
          <span>Step-PRM U(t_k) Trajectory (${pts.length}×64 tok · <span style="color:#facc15;">◆ peak t*</span> · <span style="color:#f43f5e;">● cliff</span>) <button class="help-pill" onclick="openHelpModal('metrics')" title="How to read Step-PRM U(t_k) &amp; ΔU_k">?</button></span>
          <span style="color:${dU >= 0 ? 'var(--emerald)' : '#fb7185'};font-family:ui-monospace,monospace;">ΔU=${dU >= 0 ? '+' : ''}${dU.toFixed(3)}</span>
        </div>
        <svg viewBox="0 0 ${W} ${H}" style="width:100%;height:56px;background:rgba(15,23,42,0.55);border-radius:6px;border:1px solid rgba(56,189,248,0.16);">
          <polyline fill="none" stroke="#22d3ee" stroke-width="1.8" points="${poly}" />
          ${dots}
        </svg>`;
    };

    bodyEl.innerHTML = `
      <div style="padding:9px 10px;border-radius:10px;background:rgba(34,211,238,0.06);border:1px solid rgba(34,211,238,0.22);display:flex;flex-direction:column;gap:8px;">
        <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap;">
          <div style="font-size:12px;font-weight:700;color:var(--cyan);">
            Latent JEPA v3 · ${esc(headBase)} (${onlineVer})
            <button class="help-pill" onclick="openHelpModal('modes')" title="Explain JEPA v3 Modes &amp; Metrics">?</button>
            <span style="color:var(--muted);font-weight:500;font-size:11px;">${jepa.loaded ? `· ${(jepa.num_params / 1e6).toFixed(2)}M params${valMeta}` : '· Head not loaded'}</span>
          </div>
          <div style="display:flex;gap:4px;flex-wrap:wrap;" title="Switches live engine inference policy (higher tiers stack all lower features!)">
            ${modeBtn('off', 'Off', 'Pure baked weights only — zero JEPA intervention')}
            ${modeBtn('monitor', 'Monitor', 'Observe & stream live JEPA telemetry without altering tokens')}
            ${modeBtn('spiral_breaker', 'SpiralBreaker', '1x compute: Monitor + forced [/THINK] escape on spirals & budget reserve')}
            ${modeBtn('latent_rewind', 'LatentRewind', '1x compute + rollback: Monitor + SpiralBreaker + B2 KV/GDP Rewind to peak t*')}
            ${modeBtn('guarded_bo2', 'Guarded-Bo2 (All)', '2x parallel branches pruned at 768 tok + survivor runs LatentRewind + SpiralBreaker (ALL features combined!)')}
          </div>
        </div>
        <div class="spec-grid" style="grid-template-columns:repeat(3,minmax(0,1fr));gap:6px;">
          <div class="spec-cell" title="Predicted probability that the current [THINK] trajectory will reach a verified correct final answer (higher = healthier).">
            <div class="spec-k">Live p_success</div>
            <div class="spec-v" style="color:var(--emerald);">${sc ? pSucPct.toFixed(1) + '%' : '—'}</div>
            <div class="bar-bg" style="margin-top:4px;"><div class="bar-fill" style="width:${pSucPct.toFixed(1)}%;background:var(--emerald);"></div></div>
          </div>
          <div class="spec-cell" title="Predicted probability that the model is looping or spiraling inside [THINK]. Two consecutive checks above threshold trigger Rewind or [/THINK] exit.">
            <div class="spec-k">Live p_spiral (th=${(spiThresh*100).toFixed(0)}%)</div>
            <div class="spec-v" style="color:${pSpiPct >= spiThresh*100 ? '#fb7185' : 'var(--amber)'};">${sc ? pSpiPct.toFixed(1) + '%' : '—'}</div>
            <div class="bar-bg" style="margin-top:4px;"><div class="bar-fill" style="width:${pSpiPct.toFixed(1)}%;background:${pSpiPct >= spiThresh*100 ? '#f43f5e' : 'var(--amber)'};"></div></div>
          </div>
          <div class="spec-cell" title="Contrastive Bilinear Tangent Fiber margin (e_pos − e_neg) from Slot 38 to Slot 71. Positive = aligned with solution manifold; negative = diverging.">
            <div class="spec-k">Tangent Margin (e+ − e−)</div>
            <div class="spec-v" style="color:${tanMargin >= 0 ? 'var(--cyan)' : '#fb7185'};">${sc ? (tanMargin >= 0 ? '+' : '') + tanMargin.toFixed(3) : '—'}</div>
            <div style="font-size:10.5px;color:var(--muted);margin-top:3px;">${sc ? `@ ${sc.think_tokens} think tok` : 'awaiting check'}</div>
          </div>
        </div>
        <div class="spec-grid" style="grid-template-columns:repeat(4,minmax(0,1fr));gap:6px;">
          <div class="spec-cell" title="B3 Zero-Label Temporal Physics: log(1 + path_length / net_displacement) in latent space. >1.8 means meandering in circles instead of making forward progress.">
            <div class="spec-k">B3 Tortuosity</div>
            <div class="spec-v" style="font-size:12px;color:${phys && phys.causal_tortuosity > 1.8 ? '#fb7185' : 'var(--cyan)'};">${phys ? phys.causal_tortuosity.toFixed(2) : '—'}</div>
          </div>
          <div class="spec-cell" title="B3 Zero-Label Temporal Physics: max cosine similarity between the current 64-tok block and earlier blocks (>=3 steps back). >0.85 indicates repeating earlier reasoning.">
            <div class="spec-k">B3 Loop Sim</div>
            <div class="spec-v" style="font-size:12px;color:${phys && phys.causal_loop_sim > 0.85 ? '#fb7185' : 'var(--amber)'};">${phys ? phys.causal_loop_sim.toFixed(2) : '—'}</div>
          </div>
          <div class="spec-cell" title="B3 Zero-Label Temporal Physics: 1 − cos(s_k, s_{k-1}). Measures instantaneous semantic progress per 64 tokens; collapses near 0.000 during repetition loops.">
            <div class="spec-k">B3 Velocity</div>
            <div class="spec-v" style="font-size:12px;color:var(--emerald);">${phys ? phys.causal_vel.toFixed(3) : '—'}</div>
          </div>
          <div class="spec-cell" title="B2 Latent Rewind: drop from running peak utility U(t*) to current U(t_k) (triggers rewind >=0.28 in LatentRewind / Guarded-Bo2) · rescued / triggered rewinds.">
            <div class="spec-k">B2 Cliff / Rewinds</div>
            <div class="spec-v" style="font-size:12px;color:#facc15;">${phys ? phys.cliff_drop.toFixed(2) : '—'} · ${fmtNum(jepa.rewinds_rescued || 0)}/${fmtNum(jepa.rewinds_triggered || 0)}</div>
          </div>
        </div>
        <div>${buildPrmSparkline(traj)}</div>
        <div class="hw-meta" style="font-size:11px;">
          <span>Checks: <b>${fmtNum(jepa.checks_run || 0)}</b> · Breaks: <b>${fmtNum(jepa.spiral_breaks_jepa || 0)}</b> JEPA / <b>${fmtNum(jepa.spiral_breaks_reserve || 0)}</b> rsv · Rewinds: <b>${fmtNum(jepa.rewinds_rescued || 0)}</b>/${fmtNum(jepa.rewinds_triggered || 0)}</span>
          <span>Bo2: <b>${fmtNum(jepa.bo2_prunes || 0)}</b>/${fmtNum(jepa.bo2_runs || 0)} · Extracts: <b>${fmtNum(jepa.extracts_run || 0)}</b></span>
        </div>
      </div>
      ${jrBlock}
      <div class="spec-grid" style="grid-template-columns:repeat(2,minmax(0,1fr));">
        <div class="spec-cell">
          <div class="spec-k">Runtime PEFT LoRA Overlay</div>
          <div class="spec-v" style="font-family:ui-monospace,monospace;font-size:11px;">${lora.adapter_dir ? esc(lora.adapter_dir) : 'None (Baked / Base · Ready)'}</div>
        </div>
        <div class="spec-cell">
          <div class="spec-k">LoRA Targets &amp; Swap Time</div>
          <div class="spec-v">${lora.num_targets} mats · r=${(lora.ranks && lora.ranks.length) ? esc(lora.ranks.join(',')) : '—'}${lora.use_rslora ? ' (rsLoRA)' : ''} · ${(lora.load_ms || 0).toFixed(1)} ms</div>
        </div>
      </div>
    `;
  } else if (sp.supports_intelligence_tiers) {
    const sb = d.sandbox || { enabled: false, label: 'Off' };
    titleEl.textContent = 'Test-Time Intelligence & Sandbox Security';
    subEl.textContent = '4-tier inference routing (-think / -pro / -verify) + Linux LSM execution sandbox';
    badgeEl.textContent = sb.enabled ? sb.label : 'SANDBOX OFF';
    badgeEl.className = 'stage-badge ' + (sb.enabled ? 'decode' : 'vision');
    bodyEl.innerHTML = `
      <div class="spec-grid" style="grid-template-columns:repeat(2,minmax(0,1fr));">
        <div class="spec-cell"><div class="spec-k">Deep Requests</div><div class="spec-v">${fmtNum(d.deep_requests)} total · ${fmtNum(d.deep_candidates_run)} paths</div></div>
        <div class="spec-cell"><div class="spec-k">Consensus Fast-Path</div><div class="spec-v">${fmtNum(d.deep_consensus_skips)} judge skips · ${fmtNum(d.deep_refinements)} synth</div></div>
        <div class="spec-cell"><div class="spec-k">Sandbox Mode</div><div class="spec-v">${esc(sb.label || 'auto')}</div></div>
        <div class="spec-cell"><div class="spec-k">KV Clone Cost</div><div class="spec-v">&lt; 0.5 ms GPU-local D2D</div></div>
      </div>
    `;
  } else {
    titleEl.textContent = 'Qwen4 Single-GPU Accelerator Stack';
    subEl.textContent = 'Host-RAM zero-copy UVA PLE + sync-free doorbell decode loop';
    badgeEl.textContent = 'SM120 / SINGLE GPU';
    badgeEl.className = 'stage-badge prefill';
    bodyEl.innerHTML = `
      <div class="spec-grid" style="grid-template-columns:repeat(2,minmax(0,1fr));">
        <div class="spec-cell"><div class="spec-k">PLE N-Gram Bank</div><div class="spec-v">19.07 GiB Pin-RAM (0 GiB VRAM)</div></div>
        <div class="spec-cell"><div class="spec-k">Decode Fast-Paths</div><div class="spec-v">Doorbell · MoE GEMV · Grouped GDN</div></div>
        <div class="spec-cell"><div class="spec-k">Drafter Mode</div><div class="spec-v">${esc(sp.spec_summary)}</div></div>
        <div class="spec-cell"><div class="spec-k">Max Seq Cap</div><div class="spec-v">${fmtNum(d.max_seq_len)} tokens / slot</div></div>
      </div>
    `;
  }
}

function renderPipeline(d) {
  const wrap = document.getElementById('replicasWrap');
  const hwMap = {};
  (d.gpus || []).forEach(g => { hwMap[g.index] = g; });

  const reps = (d.replicas && d.replicas.length) ? d.replicas : [{
    replica_idx: 0, label: d.topology_label || 'Pipeline',
    gpu_ids: d.stages.map(s => s.gpu_id),
    stage_indices: d.stages.map((_, i) => i),
    slot_start: 0, slot_end: d.num_slots,
    active_requests: d.active_requests, slots_capacity: d.num_slots
  }];

  wrap.innerHTML = reps.map(rep => {
    const repStages = (rep.stage_indices || []).map(idx => d.stages[idx]).filter(Boolean);
    const nSt = repStages.length;
    const colsCss = repStages.map((_, i) => i < nSt - 1 ? '1fr 34px' : '1fr').join(' ');
    const repBusy = rep.active_requests > 0 || repStages.some(s => s.active_now);

    let pipeHtml = '';
    repStages.forEach((st, idx) => {
      const hw = hwMap[st.gpu_id] || {};
      const vramUsed = hw.mem_used_mib ? (hw.mem_used_mib / 1024).toFixed(1) : (st.fixed_gib + st.experts_gib).toFixed(1);
      const vramTot = hw.mem_total_mib ? (hw.mem_total_mib / 1024).toFixed(1) : st.total_hbm_gib.toFixed(1);
      const vramPct = hw.mem_total_mib ? Math.min(100, (hw.mem_used_mib / hw.mem_total_mib) * 100) : 0;
      const util = hw.util_pct ?? 0;
      const temp = hw.temp_c ?? 0;
      const power = hw.power_w ? hw.power_w.toFixed(0) + 'W' : '—';

      const cardCls = st.active_now ? ('active-' + st.phase) : '';
      const pulseCls = st.active_now ? (st.phase === 'prefill' ? 'pulse-prefill' : 'pulse-decode') : '';

      let modHtml = '';
      if (st.has_vision) {
        const vitLabel = d.family_id === 'nemochonk' ? 'Pixtral ViT (30L BF16)' : 'Vision ViT (24L BF16)';
        modHtml += `<div class="mod-pill ${d.vision_active_now ? 'lit-amber' : ''}">
          <span>${vitLabel}</span>
          <span>${d.vision_images_encoded} img · ${d.vision_last_ms.toFixed(1)} ms</span>
        </div>`;
      }
      if (st.has_dflash2) {
        const specModLabel = d.family_id === 'nemochonk'
          ? 'MTP-3 + W4 Draft LM'
          : (d.family_id === 'dory2'
              ? `LoopDraft K=${(d.dory2 && d.dory2.spec_k) || 3} (k=1→k)`
              : (d.spec_label === 'MTP' ? 'Native MTP Drafter' : 'DFlash2 Drafter (5L, K=7)'));
        modHtml += `<div class="mod-pill ${d.dflash2_active_now ? 'lit-violet' : ''}">
          <span>${specModLabel}</span>
          <span>${d.dflash2_mean_tok_per_step.toFixed(2)} tok/step</span>
        </div>`;
      }

      // FIXED FOR 2x PP2 / 4x DP1: select layers by stage's layer_start..layer_end range
      // instead of LayerMeta.gpu_id (which only held Replica 0 GPUs!).
      const stageLayers = (d.layers || []).filter(l => l.layer_idx >= st.layer_start && l.layer_idx < st.layer_end);
      // Scale wave stagger so all layers (e.g. 52 on Dory 2.0) sweep cleanly within the 500ms poll cycle!
      const stepMs = Math.max(4, Math.min(18, Math.floor(320 / Math.max(1, stageLayers.length))));
      const tiles = stageLayers.map((l, li) => {
        const attnUp = (l.attn_type || '').toUpperCase();
        const mlpLow = (l.mlp_type || '').toLowerCase();
        const isDoryRec = d.family_id === 'dory2' && l.layer_idx >= 14 && l.layer_idx < 38;
        const cls = [
          'ltile',
          attnUp === 'DSA' ? 'dsa' : ((attnUp === 'QSA' || attnUp === 'GQA') ? 'qsa' : ''),
          mlpLow === 'dense' ? 'dense' : '',
          pulseCls
        ].filter(Boolean).join(' ');
        const zone = d.family_id === 'dory2' ? (l.layer_idx < 14 ? 'Input' : (l.layer_idx < 38 ? 'Recurrent ×k' : 'Output')) : '';
        const title = `Slot/Layer L${l.layer_idx}${zone ? ' [' + zone + ']' : ''} · Replica ${rep.replica_idx} · GPU ${st.gpu_id} · ${attnUp} + ${l.mlp_type}${l.n_experts ? ' (' + l.n_experts + 'E)' : ''}`;
        return `<div class="${cls}" style="--li:${li};--step-ms:${stepMs}ms;${isDoryRec ? 'box-shadow:inset 0 0 0 1px rgba(168,85,247,0.42);' : ''}" title="${title}">
          <div class="lid">L${l.layer_idx}</div>
          <div class="ltag">${attnUp}</div>
        </div>`;
      }).join('');

      pipeHtml += `<div class="gpu-card ${cardCls}">
        <div class="gpu-top">
          <div class="gpu-title">
            GPU ${st.gpu_id}
            <span style="color:var(--muted);font-weight:500;font-size:11px;">L${st.layer_start}..L${st.layer_end - 1} (${stageLayers.length} blk)</span>
          </div>
          <span class="stage-badge ${st.phase}">${st.phase}${st.active_now && st.last_batch_s ? ' · S=' + st.last_batch_s : ''}</span>
        </div>
        ${modHtml}
        <div class="layer-grid">${tiles}</div>
        <div>
          <div class="hw-meta">
            <span>VRAM <b>${vramUsed}</b> / ${vramTot} GiB (${vramPct.toFixed(0)}%)</span>
            <span>Util <b>${util}%</b> · ${temp}°C · ${power}</span>
          </div>
          <div class="bar-bg" style="margin-top:4px;">
            <div class="bar-fill" style="width:${vramPct.toFixed(1)}%;background:linear-gradient(90deg,var(--blue),var(--cyan));"></div>
          </div>
        </div>
        <div class="hw-meta">
          <span>Step: <b>${st.last_step_ms.toFixed(2)} ms</b> (${fmtNum(st.steps)} steps)</span>
          <span>Tokens: <b>${fmtNum(st.tokens_processed)}</b></span>
        </div>
      </div>`;

      if (idx < nSt - 1) {
        const nextSt = repStages[idx + 1];
        const flow = st.active_now || nextSt.active_now;
        const linkCls = flow ? (st.phase === 'decode' || nextSt.phase === 'decode' ? 'flowing-decode' : 'flowing') : '';
        pipeHtml += `<div class="pipe-link ${linkCls}"><div class="pipe-rail"></div><span class="pipe-link-lbl">PCIe</span></div>`;
      }
    });

    const slotRangeTxt = rep.slot_end > rep.slot_start + 1
      ? `Slots ${rep.slot_start}–${rep.slot_end - 1}`
      : `Slot ${rep.slot_start}`;
    return `<div class="replica-box ${repBusy ? 'active' : ''}">
      <div class="replica-head">
        <div class="replica-title">
          <span class="pill ${repBusy ? 'green' : 'on'}">${esc(rep.label)}</span>
          <span style="color:var(--muted);font-size:11.5px;">GPUs [${rep.gpu_ids.join(', ')}] · ${slotRangeTxt}</span>
        </div>
        <div style="font-size:11.5px;color:var(--muted);font-variant-numeric:tabular-nums;">
          Active: <b style="color:${rep.active_requests > 0 ? 'var(--emerald)' : 'var(--text)'}">${rep.active_requests} / ${rep.slots_capacity}</b>
        </div>
      </div>
      <div class="pipe-row" style="grid-template-columns:${colsCss};">${pipeHtml}</div>
    </div>`;
  }).join('');
}

/* =========================================================================
 * ORCHESTRATOR, EXPERTS, SLOTS & SPEED CHART
 * ========================================================================= */

function renderBlueprintBox() {
  const box = document.getElementById('blueprintBox');
  if (!box) return;
  box.classList.toggle('open', showBlueprints);
  if (!showBlueprints) return;
  const bp = MODE_BLUEPRINTS[selectedBlueprint] || MODE_BLUEPRINTS.STANDARD;
  const flowHtml = bp.nodes.map((n, i) =>
    `<span class="bp-node">${esc(n)}</span>${i < bp.nodes.length - 1 ? '<span class="bp-arrow">→</span>' : ''}`
  ).join('');
  box.innerHTML = `
    <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap;">
      <div style="display:flex;align-items:center;gap:8px;">
        <span class="mbadge ${selectedBlueprint}">${selectedBlueprint}</span>
        <b style="font-size:12.5px;">${esc(bp.name)}</b>
      </div>
      <span style="font-size:11px;color:var(--muted);">Zero-hot-path telemetry</span>
    </div>
    <div class="bp-flow">${flowHtml}</div>
    <div class="bp-desc">${esc(bp.desc)}</div>
  `;
}

function renderOrchModeTiles(d) {
  const el = document.getElementById('orchModeGrid');
  if (!el || !d || !d.orchestration) return;
  const supportsTiers = !!(d.model_specs && d.model_specs.supports_intelligence_tiers);
  if (!supportsTiers) {
    el.style.display = 'none';
    return;
  }
  el.style.display = 'grid';
  const st = d.orchestration.stats;
  const tiles = [
    { key: 'STANDARD', label: `${d.model_name}`, count: st.standard_reqs, meta: 'Single-pass speculative · adaptive think cap' },
    { key: 'THINK', label: '-think · Self-Verify', count: st.think_reqs, meta: `Audits & recoveries: ${fmtNum(st.agent_recoveries)}` },
    { key: 'PRO', label: '-pro · Parallel Synth', count: st.pro_reqs, meta: `${fmtNum(st.kv_clones)} KV clones · ${fmtNum(st.consensus_skips)} consensus · ${fmtNum(st.judge_syntheses)} synth` },
    { key: 'VERIFY', label: '-verify · Exec Sandbox', count: st.verify_reqs, meta: `R1 green: ${fmtNum(st.verify_pass_r1)} · Repaired: ${fmtNum(st.verify_pass_repaired)} · ${fmtNum(st.sandbox_runs)} runs` }
  ];
  el.innerHTML = tiles.map(t => `
    <button type="button" class="mode-tile ${showBlueprints && selectedBlueprint === t.key ? 'selected' : ''}" onclick="selectBlueprintMode('${t.key}')">
      <div class="mode-tile-top"><span class="mbadge ${t.key}">${t.key}</span><span class="mode-count">${fmtNum(t.count)}</span></div>
      <div style="font-size:12px;font-weight:600;color:var(--text);">${esc(t.label)}</div>
      <div class="mode-meta">${esc(t.meta)}</div>
    </button>
  `).join('');
}

function stageIcon(status) {
  switch (status) {
    case 'active': return '●'; case 'pass': case 'done': return '✓';
    case 'skipped': return '↷'; case 'warn': return '⚠'; case 'fail': return '✕';
    default: return '○';
  }
}

function renderOrchestrator(d) {
  const o = d.orchestration;
  if (!o) return;
  renderOrchModeTiles(d);
  renderBlueprintBox();

  const active = o.active_runs || [];
  const recent = o.recent_runs || [];
  const allRuns = [...active, ...recent];

  const badge = document.getElementById('orchLiveBadge');
  if (active.length > 0) {
    const first = active[0];
    badge.textContent = active.length > 1 ? `live · ${active.length} active` : `live · ${first.mode_badge}`;
    badge.className = 'stage-badge ' + (first.mode_badge === 'VERIFY' ? 'decode' : first.mode_badge === 'PRO' ? 'dflash2' : 'prefill');
  } else if (recent.length > 0) {
    badge.textContent = `idle · last #${recent[0].run_id}`;
    badge.className = 'stage-badge';
  } else {
    badge.textContent = 'standby';
    badge.className = 'stage-badge';
  }

  let curRun = null;
  if (autoFollowLive) curRun = active[0] || recent[0] || null;
  else if (selectedRunId !== null) curRun = allRuns.find(r => r.run_id === selectedRunId) || active[0] || recent[0] || null;
  else curRun = active[0] || recent[0] || null;

  const mainEl = document.getElementById('orchMainView');
  if (!curRun) {
    mainEl.className = 'run-stage-card';
    mainEl.innerHTML = `<div class="sec-sub">Waiting for requests… Send a prompt to <b>${esc(d.model_name)}</b> to inspect live replica routing, prefix cache hits, and speculative decoding steps.</div>`;
  } else {
    const isRun = curRun.status === 'running';
    mainEl.className = 'run-stage-card' + (isRun ? ' is-running' : '');
    const cacheStr = curRun.prompt_tokens > 0 ? `${fmtNum(curRun.cached_tokens)}/${fmtNum(curRun.prompt_tokens)} cached` : 'preparing';
    const stagesHtml = (curRun.stages || []).map((st, idx) => `
      <div class="stage-step ${esc(st.status)}">
        <div class="stage-top">
          <span>${stageIcon(st.status)} ${esc(st.title)}</span>
          ${st.elapsed_ms !== null && st.elapsed_ms !== undefined ? `<span class="stage-ms">${fmtMs(st.elapsed_ms)}</span>` : ''}
        </div>
        <div class="stage-det">${esc(st.detail || (st.status === 'pending' ? 'Queued' : st.status))}</div>
      </div>
      ${idx < curRun.stages.length - 1 ? '<div class="stage-conn">→</div>' : ''}
    `).join('');

    const pathsHtml = (curRun.paths || []).map(p => {
      const tps = p.elapsed_ms > 150 && p.tokens_generated > 0 ? (p.tokens_generated / (p.elapsed_ms / 1000)).toFixed(1) + ' tok/s' : '';
      const slotPill = p.slot_id !== null && p.slot_id !== undefined ? `<span class="pstat">Slot ${p.slot_id}</span>` : '';
      const statusLabel = p.status === 'winner' ? '✓ DONE' : p.status.toUpperCase();
      const budgetPct = p.tokens_generated > 0 ? Math.min(100, Math.log10(p.tokens_generated + 10) * 28) : 0;
      return `<div class="path-card ${esc(p.status)}">
        <div class="path-head"><span>${esc(p.label)}</span><div class="path-pills">${slotPill}<span class="pstat ${esc(p.status)}">${esc(statusLabel)}</span></div></div>
        <div class="hw-meta"><span>${esc(p.sampling_desc)}</span><span><b>${fmtNum(p.tokens_generated)} tok</b> · ${fmtMs(p.elapsed_ms)}${tps ? ' · ' + tps : ''}</span></div>
        <div class="bar-bg"><div class="bar-fill" style="width:${budgetPct.toFixed(1)}%;background:linear-gradient(90deg,var(--emerald),var(--cyan));"></div></div>
        ${p.note ? `<div class="path-note">${esc(p.note)}</div>` : ''}
      </div>`;
    }).join('');

    const bannerCls = isRun ? '' : (curRun.status === 'error' ? 'error' : 'done');
    const dotCls = isRun ? 'pulse' : (curRun.status === 'error' ? 'error' : 'done');
    mainEl.innerHTML = `
      <div class="run-head">
        <div class="run-title-grp">
          <b>#${curRun.run_id}</b>
          <span class="mbadge ${esc(curRun.mode_badge)}">${esc(curRun.mode_badge)}</span>
          <span style="font-weight:600;color:#dbeafe;">${esc(curRun.model)}</span>
          <span class="pill ${curRun.has_tools ? 'amber' : 'on'}">${curRun.has_tools ? 'Tools' : 'Chat/Code'}</span>
        </div>
        <div class="run-meta-grp">
          <span>Effort: <b>${esc(curRun.effort)}</b></span>
          <span>KV: <b>${cacheStr}</b></span>
          <span>Out: <b>${fmtNum(curRun.completion_tokens)} tok</b></span>
          <span>Time: <b>${fmtMs(curRun.elapsed_ms)}</b></span>
        </div>
      </div>
      ${curRun.prompt_preview ? `<div class="run-prompt" title="${esc(curRun.prompt_preview)}">❯ ${esc(curRun.prompt_preview)}</div>` : ''}
      <div class="phase-banner ${bannerCls}"><span class="phase-dot ${dotCls}"></span><span>${esc(isRun ? curRun.current_phase : (curRun.outcome || curRun.current_phase))}</span></div>
      <div class="stage-flow">${stagesHtml}</div>
      ${pathsHtml ? `<div class="paths-grid">${pathsHtml}</div>` : ''}
    `;
  }

  document.getElementById('runCountMeta').textContent = `${active.length} live · ${recent.length} recent`;
  const runListEl = document.getElementById('orchRunList');
  runListEl.innerHTML = !allRuns.length ? '<div class="sec-sub">No runs recorded yet.</div>' : allRuns.map(r => {
    const sel = curRun && curRun.run_id === r.run_id;
    const liveMark = r.status === 'running' ? '<span style="color:var(--cyan);font-weight:800;">● LIVE</span>' : fmtMs(r.elapsed_ms);
    return `<div class="run-row ${sel ? 'selected' : ''}" onclick="selectRun(${r.run_id})">
      <div class="run-row-top">
        <div style="display:flex;align-items:center;gap:6px;"><b>#${r.run_id}</b><span class="mbadge ${esc(r.mode_badge)}">${esc(r.mode_badge)}</span></div>
        <span style="color:var(--muted);">${liveMark} · ${fmtNum(r.completion_tokens)} tok</span>
      </div>
      <div class="run-row-sub">${esc(r.status === 'running' ? r.current_phase : (r.outcome || r.prompt_preview))}</div>
    </div>`;
  }).join('');

  const evs = o.events || [];
  document.getElementById('evCountMeta').textContent = `${evs.length} events`;
  const evEl = document.getElementById('orchEventFeed');
  evEl.innerHTML = !evs.length ? '<div class="sec-sub">Events appear here as requests execute.</div>' : evs.slice(0, 30).map(ev => `
    <div class="ev-row">
      <span class="ev-time">${fmtAgo(ev.ts_ms, d.now_ms)}</span>
      <span class="ev-tag ${esc(ev.kind)}">${esc(ev.kind)}</span>
      <span class="ev-msg"><b style="color:var(--muted);">#${ev.run_id}</b> ${esc(ev.message)}</span>
    </div>
  `).join('');
}

function renderTopExperts(d) {
  const el = document.getElementById('topExpList');
  if (d.family_id === 'dory2' && d.dory2) {
    const d2 = d.dory2;
    const reqs = d2.loops_requests || [0, 0, 0, 0];
    const toks = d2.loops_tokens || [0, 0, 0, 0];
    const maxTok = Math.max(1, ...toks);
    let html = [1, 2, 3, 4].map(k => {
      const r = reqs[k - 1] || 0;
      const t = toks[k - 1] || 0;
      const pct = t > 0 ? Math.max(6, (t / maxTok) * 100) : 0;
      const vLayers = 28 + 24 * k;
      return `<div class="exp-row">
        <span class="exp-tag">k=${k} (${vLayers}L)</span>
        <div class="exp-bar-bg"><div class="exp-bar" style="width:${pct.toFixed(1)}%"></div></div>
        <span style="text-align:right;color:${t > 0 ? 'var(--cyan)' : 'var(--muted)'}">${fmtNum(t)} tok · ${r} req</span>
      </div>`;
    }).join('');
    html += `<div class="hw-meta" style="margin-top:8px;font-size:11px;">
      <span>LoopDraft K=${d2.spec_k} · Acc: <b>${(d2.spec_acceptance_pct || 0).toFixed(1)}%</b> (${fmtNum(d2.spec_accepted)}/${fmtNum(d2.spec_drafted)})</span>
      <span>Graphs: <b>${d2.cuda_graphs ? 'ON' : 'OFF'}</b> · KV: <b>${esc(d2.kv_mode)}</b></span>
    </div>`;
    el.innerHTML = html;
    return;
  }
  const ex = getSelectedExperts(d);
  if (!ex) return;
  const list = heatMode === 'live'
    ? (ex.top_live.length ? ex.top_live : ex.top_total)
    : ex.top_total;
  if (!list || !list.length) {
    el.innerHTML = '<div class="sec-sub">Send a request to watch routed experts fire in real time.</div>';
    return;
  }
  const maxVal = Math.max(1, ...list.map(x => heatMode === 'live' && x.delta > 0 ? x.delta : x.total));
  el.innerHTML = list.map(x => {
    const useDelta = heatMode === 'live' && x.delta > 0;
    const val = useDelta ? x.delta : x.total;
    const pct = Math.max(4, (val / maxVal) * 100);
    return `<div class="exp-row">
      <span class="exp-tag">L${x.layer} · E${x.expert}</span>
      <div class="exp-bar-bg"><div class="exp-bar" style="width:${pct.toFixed(1)}%"></div></div>
      <span style="text-align:right;color:${useDelta ? 'var(--cyan)' : 'var(--muted)'}">${useDelta ? '+' + fmtNum(x.delta) : fmtNum(x.total)}</span>
    </div>`;
  }).join('');
}

function renderSlots(d) {
  const el = document.getElementById('slotList');
  const multiRep = (d.num_replicas || 1) > 1;
  el.innerHTML = (d.slots || []).map(s => {
    const pct = s.max_seq > 0 ? Math.min(100, (s.seq_len / s.max_seq) * 100) : 0;
    const busy = s.phase !== 'idle';
    const repTag = multiRep ? `<span class="pill ${s.replica_idx % 2 === 0 ? 'on' : 'violet'}" style="padding:1px 7px;font-size:10px;">R${s.replica_idx}</span>` : '';
    return `<div class="slot-item ${busy ? 'busy' : ''}">
      <div class="slot-head">
        <div style="display:flex;align-items:center;gap:6px;">${repTag}<b>Slot ${s.slot_id}</b><span class="stage-badge ${s.phase}">${s.phase}</span></div>
        <div style="color:var(--muted);font-variant-numeric:tabular-nums;">
          ${s.cur_k > 0 ? 'K=' + s.cur_k + ' · ' : ''}${s.decode_tps > 0 ? '<b style="color:var(--emerald)">' + s.decode_tps.toFixed(1) + ' tok/s</b>' : '—'}
        </div>
      </div>
      <div class="hw-meta">
        <span>KV <b>${fmtNum(s.seq_len)}</b> / ${fmtNum(s.max_seq)} (${pct.toFixed(2)}%)</span>
        <span>Last hit: <b>${s.last_hit_kind}</b> (${fmtNum(s.cached_tokens)})</span>
      </div>
      <div class="bar-bg">
        <div class="bar-fill" style="width:${Math.max(pct, s.seq_len > 0 ? 1.2 : 0).toFixed(2)}%;background:linear-gradient(90deg,var(--emerald),var(--cyan));"></div>
      </div>
      <div class="hw-meta" style="font-size:10.5px;">
        <span>Cached: Live <b>${fmtNum(s.live_cache_len)}</b> · Ckpt[0] <b>${fmtNum(s.ckpt0_cache_len)}</b> · Ckpt[1] <b>${fmtNum(s.ckpt1_cache_len)}</b></span>
      </div>
    </div>`;
  }).join('');
}

function colorForHeat(t) {
  if (t <= 0.001) return [10, 15, 30];
  if (t < 0.35) { const u = t / 0.35; return [Math.round(14 + 20 * u), Math.round(30 + 181 * u), Math.round(70 + 168 * u)]; }
  if (t < 0.7) { const u = (t - 0.35) / 0.35; return [Math.round(34 + 211 * u), Math.round(211 - 53 * u), Math.round(238 - 227 * u)]; }
  const u = (t - 0.7) / 0.3;
  return [Math.round(245 + 10 * u), Math.round(158 + 97 * u), Math.round(11 + 235 * u)];
}

function drawExpertCanvas() {
  const c = document.getElementById('expertCanvas');
  if (!c) return;
  if (lastData && lastData.family_id === 'dory2' && lastData.dory2) {
    const d2 = lastData.dory2;
    const dpr = window.devicePixelRatio || 1;
    const rect = c.getBoundingClientRect();
    const W = Math.max(300, Math.floor(rect.width * dpr));
    const H = Math.max(180, Math.floor(rect.height * dpr));
    if (c.width !== W || c.height !== H) { c.width = W; c.height = H; }
    const ctx = c.getContext('2d');
    ctx.clearRect(0, 0, W, H);
    const toks = d2.loops_tokens || [0, 0, 0, 0];
    const reqs = d2.loops_requests || [0, 0, 0, 0];
    const maxV = Math.max(1, ...toks);
    const padL = 68 * dpr, padR = 24 * dpr, padT = 24 * dpr, padB = 24 * dpr;
    const gw = W - padL - padR, gh = H - padT - padB;
    const rowH = gh / 4;
    const colors = ['#22d3ee', '#38bdf8', '#a855f7', '#10b981'];
    ctx.font = `${11 * dpr}px ui-monospace, monospace`;
    for (let i = 0; i < 4; i++) {
      const y = padT + i * rowH + rowH * 0.16;
      const bh = rowH * 0.62;
      const bw = Math.max(toks[i] > 0 ? 6 * dpr : 0, (toks[i] / maxV) * gw);
      ctx.fillStyle = 'rgba(148,163,184,0.12)';
      ctx.fillRect(padL, y, gw, bh);
      if (bw > 0) {
        ctx.fillStyle = colors[i];
        ctx.fillRect(padL, y, bw, bh);
      }
      ctx.fillStyle = '#e2e8f0';
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      ctx.fillText(`k=${i + 1} (${28 + 24 * (i + 1)}L)`, padL - 8 * dpr, y + bh / 2);
      ctx.fillStyle = '#94a3b8';
      ctx.textAlign = 'left';
      ctx.fillText(`${toks[i]} tok · ${reqs[i]} req`, padL + Math.min(bw + 8 * dpr, gw - 120 * dpr), y + bh / 2);
    }
    ctx.fillStyle = '#94a3b8';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'top';
    ctx.fillText(`Dense Looped Core (Dory 2.0-4B) · LoopDraft K=${d2.spec_k} · Acc ${(d2.spec_acceptance_pct || 0).toFixed(1)}% · Graphs ${d2.cuda_graphs ? 'ON' : 'OFF'}`, padL, 5 * dpr);
    return;
  }
  const ex = getSelectedExperts(lastData);
  if (!ex) return;
  const nl = ex.num_layers, ne = ex.num_experts;
  if (!nl || !ne) return;

  const dpr = window.devicePixelRatio || 1;
  const rect = c.getBoundingClientRect();
  const W = Math.max(300, Math.floor(rect.width * dpr));
  const H = Math.max(180, Math.floor(rect.height * dpr));
  if (c.width !== W || c.height !== H) { c.width = W; c.height = H; }
  const ctx = c.getContext('2d');
  ctx.clearRect(0, 0, W, H);

  const padL = Math.round(36 * dpr), padT = Math.round(8 * dpr), padR = Math.round(8 * dpr), padB = Math.round(18 * dpr);
  const gw = W - padL - padR, gh = H - padT - padB;
  const cw = gw / ne, ch = gh / nl;

  if (!glowBuf || glowBuf.length !== nl || glowBuf[0].length !== ne) {
    glowBuf = Array.from({ length: nl }, () => new Float32Array(ne));
  }
  if (heatMode === 'live') {
    for (let r = 0; r < nl; r++) {
      const row = glowBuf[r];
      for (let e = 0; e < ne; e++) row[e] *= 0.92;
    }
    for (let ri = 0; ri < repGlowBufs.length; ri++) {
      const rb = repGlowBufs[ri];
      if (!rb || rb.length !== nl) continue;
      for (let r = 0; r < nl; r++) {
        const row = rb[r];
        for (let e = 0; e < ne; e++) row[e] *= 0.92;
      }
    }
  }
  const activeGlow = getSelectedGlowBuf() || glowBuf;
  const maxTot = Math.max(1, ex.total_max);
  for (let r = 0; r < nl; r++) {
    const y = padT + r * ch;
    for (let e = 0; e < ne; e++) {
      let t = 0;
      if (heatMode === 'live') {
        const g = activeGlow[r] ? activeGlow[r][e] : 0;
        const base = ex.cumulative[r][e] > 0 ? Math.sqrt(ex.cumulative[r][e] / maxTot) * 0.24 : 0;
        t = Math.min(1, Math.max(base, g));
      } else {
        t = ex.cumulative[r][e] > 0 ? Math.sqrt(ex.cumulative[r][e] / maxTot) : 0;
      }
      if (t <= 0.005) continue;
      const [R, G, B] = colorForHeat(t);
      ctx.fillStyle = `rgb(${R},${G},${B})`;
      ctx.fillRect(padL + e * cw, y, Math.ceil(cw + 0.2), Math.ceil(ch + 0.2));
    }
  }

  const layerIds = (ex.layer_ids && ex.layer_ids.length === nl) ? ex.layer_ids : Array.from({ length: nl }, (_, i) => ex.first_layer + i);
  const stageIdxOfLayer = l => {
    const pp = lastData.pp_depth || (lastData.stages || []).length;
    for (let i = 0; i < Math.min(pp, (lastData.stages || []).length); i++) {
      const st = lastData.stages[i];
      if (l >= st.layer_start && l < st.layer_end) return i;
    }
    return 0;
  };
  const gpusForStageIdx = sIdx => {
    const stages = (lastData.stages || []).filter(st => st.stage_in_replica === sIdx && (heatReplica === 'all' || st.replica_idx === heatReplica));
    if (!stages.length) return '';
    return 'GPU ' + stages.map(s => s.gpu_id).join(',');
  };
  ctx.strokeStyle = 'rgba(148,163,184,0.35)';
  ctx.lineWidth = Math.max(1, dpr);
  const yTicks = [0];
  const bandStarts = [{ r: 0, sIdx: stageIdxOfLayer(layerIds[0]) }];
  for (let r = 1; r < nl; r++) {
    const sCur = stageIdxOfLayer(layerIds[r]);
    if (sCur !== stageIdxOfLayer(layerIds[r - 1])) {
      const y = padT + r * ch;
      ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(W - padR, y); ctx.stroke();
      yTicks.push(r);
      bandStarts.push({ r, sIdx: sCur });
    }
  }
  if (nl > 1) yTicks.push(nl - 1);

  // Subtle right-edge GPU band badges so user immediately sees which GPUs own each row band!
  ctx.font = `700 ${Math.round(9.5 * dpr)}px ui-monospace, SFMono-Regular, monospace`;
  ctx.textAlign = 'right';
  ctx.fillStyle = 'rgba(203,213,225,0.68)';
  bandStarts.forEach(b => {
    const lbl = gpusForStageIdx(b.sIdx);
    if (lbl) ctx.fillText(lbl, W - padR - 5 * dpr, padT + b.r * ch + 11 * dpr);
  });

  ctx.fillStyle = '#8b9bb8';
  ctx.font = `${Math.round(10 * dpr)}px ui-monospace, SFMono-Regular, monospace`;
  ctx.textAlign = 'right';
  yTicks.forEach(r => ctx.fillText('L' + layerIds[r], padL - 5 * dpr, padT + (r + 0.75) * ch));
  ctx.textAlign = 'center';
  [0, Math.floor(ne / 4), Math.floor(ne / 2), Math.floor((3 * ne) / 4), ne - 1].forEach(e => {
    ctx.fillText('E' + e, padL + (e + 0.5) * cw, H - 4 * dpr);
  });
  if (hoverCell) {
    ctx.strokeStyle = '#ffffff'; ctx.lineWidth = 1.5 * dpr;
    ctx.strokeRect(padL + hoverCell.e * cw, padT + hoverCell.r * ch, Math.max(3 * dpr, cw), Math.max(4 * dpr, ch));
  }
}

function drawSpeedChart(d) {
  const c = document.getElementById('speedCanvas');
  if (!c) return;
  const dpr = window.devicePixelRatio || 1;
  const rect = c.getBoundingClientRect();
  const W = Math.max(260, Math.floor(rect.width * dpr));
  const H = Math.max(140, Math.floor(rect.height * dpr));
  if (c.width !== W || c.height !== H) { c.width = W; c.height = H; }
  const ctx = c.getContext('2d');
  ctx.clearRect(0, 0, W, H);

  const hist = d.history || [];
  const padL = 44 * dpr, padR = 12 * dpr, padT = 14 * dpr, padB = 22 * dpr;
  const gw = W - padL - padR, gh = H - padT - padB;
  const maxDec = Math.max(20, ...hist.map(p => p.decode_tps)) * 1.15;

  ctx.strokeStyle = 'rgba(148,163,184,0.12)';
  ctx.fillStyle = '#8b9bb8';
  ctx.font = `${Math.round(10 * dpr)}px ui-monospace, monospace`;
  ctx.textAlign = 'right';
  for (let i = 0; i <= 4; i++) {
    const y = padT + (gh * i) / 4;
    ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(W - padR, y); ctx.stroke();
    ctx.fillText((maxDec * (1 - i / 4)).toFixed(0), padL - 6 * dpr, y + 3 * dpr);
  }
  if (hist.length < 2) return;

  const stepX = gw / Math.max(1, hist.length - 1);
  // Active concurrency subtle background bars
  const maxSlots = Math.max(1, d.num_slots || 4);
  hist.forEach((p, i) => {
    if (p.active_reqs > 0) {
      const bh = (Math.min(1, p.active_reqs / maxSlots)) * gh * 0.32;
      ctx.fillStyle = 'rgba(167,139,250,0.14)';
      ctx.fillRect(padL + i * stepX - stepX * 0.4, padT + gh - bh, Math.max(2 * dpr, stepX * 0.8), bh);
    }
  });

  // Decode area + stroke
  ctx.beginPath();
  hist.forEach((p, i) => {
    const x = padL + i * stepX;
    const y = padT + gh * (1 - Math.min(1, p.decode_tps / maxDec));
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  });
  ctx.strokeStyle = '#10b981'; ctx.lineWidth = 2.2 * dpr; ctx.stroke();
  ctx.lineTo(padL + (hist.length - 1) * stepX, padT + gh);
  ctx.lineTo(padL, padT + gh);
  ctx.closePath();
  const grad = ctx.createLinearGradient(0, padT, 0, padT + gh);
  grad.addColorStop(0, 'rgba(16,185,129,0.32)');
  grad.addColorStop(1, 'rgba(16,185,129,0.0)');
  ctx.fillStyle = grad; ctx.fill();

  // Prefill normalized indicator pulses
  const maxPre = Math.max(500, ...hist.map(p => p.prefill_tps));
  ctx.beginPath();
  hist.forEach((p, i) => {
    const x = padL + i * stepX;
    const y = padT + gh * (1 - Math.min(1, (p.prefill_tps / maxPre) * 0.88));
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  });
  ctx.strokeStyle = 'rgba(34,211,238,0.75)'; ctx.lineWidth = 1.5 * dpr; ctx.stroke();
}

function updateDims(d) {
  const topo = document.getElementById('dimsTopology');
  const gpuName = (d.gpus && d.gpus.length) ? d.gpus[0].name : 'CUDA';
  if (topo) topo.textContent = `${d.topology_label || 'Multi-GPU'} · ${(d.gpus || []).length || (d.stages || []).length}-GPU (${gpuName})`;
  const ex = d.experts;
  if (ex && ex.num_layers && ex.num_experts) {
    const layers = document.getElementById('dimsLayers');
    if (layers && Array.isArray(d.layers)) {
      const sp = d.model_specs || {};
      const archNote = sp.num_arch_slots && sp.num_arch_slots !== d.layers.length ? ` / ${sp.num_arch_slots} Slots` : '';
      layers.textContent = `${d.layers.length} Blocks${archNote}`;
    }
    const moe = document.getElementById('dimsMoe');
    if (moe) moe.textContent = `${ex.num_layers} MoE Layers × ${ex.num_experts} Experts`;
    const firstL = (ex.layer_ids && ex.layer_ids.length) ? ex.layer_ids[0] : ex.first_layer;
    const lastL = (ex.layer_ids && ex.layer_ids.length) ? ex.layer_ids[ex.layer_ids.length - 1] : (ex.first_layer + ex.num_layers - 1);
    const axes = document.getElementById('dimsAxes');
    if (axes) axes.textContent = `X-axis: Experts E0 → E${ex.num_experts - 1} · Y-axis: Routed Layers L${firstL} → L${lastL}`;
  } else if (d.family_id === 'dory2' && d.dory2) {
    const layers = document.getElementById('dimsLayers');
    if (layers) layers.textContent = `52 Physical (${28 + 24 * d.dory2.default_loops} Virtual @ k=${d.dory2.default_loops})`;
    const mt = document.getElementById('moeCardTitle');
    if (mt) mt.innerHTML = `Recurrent Loop Distribution — Dense Model (<span id="dimsMoe">No MoE · 0 Experts</span>)`;
    const ms = document.getElementById('moeCardSub');
    if (ms) ms.textContent = `Dory 2.0-4B is a dense looped transformer (23 GDP + 23 ReLU² MLP + 6 NoPE GQA) · Per-loop k=1..4 token share`;
    const mc = document.getElementById('moeCardControls');
    if (mc) mc.style.display = 'none';
    const tt = document.getElementById('topExpTitle');
    if (tt) tt.textContent = 'Loop Depth & Speculation Breakdown';
    const ts = document.getElementById('topExpSub');
    if (ts) ts.textContent = 'Live token & request counts across k=1..4 (52..124 virtual layers) + CUDA Graphs & LoopDraft';
    const axes = document.getElementById('dimsAxes');
    if (axes) axes.textContent = `Per-Loop Decode Breakdown (k=1..4) · LoopDraft K=${d.dory2.spec_k} · CUDA Graphs ${d.dory2.cuda_graphs ? 'ON' : 'OFF'}`;
    const hm = document.getElementById('heatMeta');
    if (hm) hm.textContent = `Dense Looped Architecture · 4.12B BF16 · Default k=${d.dory2.default_loops} (${d.dory2.kv_mode}) · LoopDraft ${(d.dory2.spec_acceptance_pct || 0).toFixed(1)}% acc`;
  }
}

function updateUI(d) {
  const firstLoad = !lastData;
  lastData = d;
  updateDims(d);
  document.getElementById('liveDot').classList.toggle('busy', d.active_requests > 0);
  document.getElementById('subTitle').textContent =
    `${d.model_name} · ${d.topology_label} · ${d.num_slots} slots × ${fmtNum(d.max_seq_len)} ctx (${fmtNum(d.total_kv_tokens)} KV) · Uptime ${fmtUptime(d.uptime_s)}`;

  const sp = d.model_specs || {};
  const specLbl = d.spec_label || 'Spec';
  const pills = [
    `<span class="pill green">${esc(d.topology_label)}</span>`,
    `<span class="pill on">Prefix Cache</span>`,
    `<span class="pill on">Tool Calling</span>`,
  ];
  if (d.dflash2_enabled) pills.push(`<span class="pill violet">${esc(specLbl)}</span>`);
  if (d.vision_enabled) pills.push(`<span class="pill amber">${d.family_id === 'nemochonk' ? 'Pixtral ViT' : 'Vision ViT'}</span>`);
  if (sp.supports_lora) {
    const loraOn = d.lora && d.lora.loaded;
    pills.push(`<span class="pill ${loraOn ? 'amber' : 'on'}">${loraOn ? 'LoRA Active' : 'LoRA Ready'}</span>`);
  }
  if (sp.supports_intelligence_tiers) {
    pills.push(`<span class="pill violet">-think / -pro / -verify</span>`);
    if (d.sandbox) pills.push(`<span class="pill ${d.sandbox.enabled ? 'green' : 'amber'}">Sandbox: ${esc(d.sandbox.label)}</span>`);
  }
  document.getElementById('featurePills').innerHTML = pills.join('');

  // Hero KPIs
  document.getElementById('kTopoBadge').textContent = d.topology_label || '';
  document.getElementById('kDec').textContent = d.live_decode_tps.toFixed(1);
  document.getElementById('kPeak').textContent = d.peak_decode_tps.toFixed(1);
  document.getElementById('kLastDec').textContent = d.last_decode_tps.toFixed(1);
  document.getElementById('kLivePre').textContent = `${fmtNum(d.live_prefill_tps)} tok/s live`;
  document.getElementById('kTtft').textContent = d.last_ttft_ms.toFixed(1);
  document.getElementById('kPre').textContent = fmtNum(d.last_prefill_tps);

  document.getElementById('specKpiLabel').textContent = `${specLbl} Speculation`;
  document.getElementById('kDfMean').textContent = d.dflash2_mean_tok_per_step.toFixed(2);
  document.getElementById('kDfSteps').textContent = fmtNum(d.dflash2_steps);
  document.getElementById('kDfAcc').textContent = fmtNum(d.dflash2_accepted_drafts);
  const maxK = d.family_id === 'glm5' ? 7 : (d.family_id === 'qwen4' ? 2 : (d.dory2 ? Math.max(1, d.dory2.spec_k || 3) : 3));
  const accPct = d.dflash2_steps > 0 ? Math.min(100, ((d.dflash2_accepted_drafts / (d.dflash2_steps * maxK)) * 100)) : 0;
  document.getElementById('kSpecAccPct').textContent = d.dflash2_steps > 0 ? `${accPct.toFixed(0)}% acc` : 'idle';

  const cachePct = d.total_prompt_tokens > 0 ? (d.total_cached_tokens / d.total_prompt_tokens) * 100 : 0;
  document.getElementById('kCachePct').textContent = cachePct.toFixed(1);
  document.getElementById('kCacheMiss').textContent = `${fmtNum(d.cache_misses)} miss`;
  document.getElementById('kCacheSub').textContent = `Live ${d.cache_hits_live} · Ckpt0 ${d.cache_hits_ckpt0} · Ckpt1 ${d.cache_hits_ckpt1}`;

  document.getElementById('kActive').textContent = d.active_requests;
  document.getElementById('kSlotsMax').textContent = `/ ${d.num_slots}`;
  document.getElementById('kReqs').textContent = fmtNum(d.total_requests);
  const repDist = (d.replicas || []).map(r => `R${r.replica_idx}:${r.active_requests}/${r.slots_capacity}`).join(' · ');
  document.getElementById('kRepDist').textContent = repDist || '—';
  document.getElementById('kDeepMeta').textContent = sp.supports_intelligence_tiers
    ? `Deep: ${fmtNum(d.deep_requests)} (${fmtNum(d.deep_refinements)} syn)`
    : `${d.num_replicas} replica × PP${d.pp_depth}`;

  document.getElementById('kGenTot').textContent = fmtNum(d.total_generated_tokens);
  document.getElementById('kPromptTot').textContent = fmtNum(d.total_prompt_tokens);
  document.getElementById('kCachedTot').textContent = fmtNum(d.total_cached_tokens);
  document.getElementById('kVisImgs').textContent = d.vision_images_encoded;
  document.getElementById('kVisMs').textContent = `${(d.vision_last_ms || 0).toFixed(1)} ms ViT`;

  document.getElementById('kVramUsed').textContent = (d.total_vram_used_gib || 0).toFixed(1);
  document.getElementById('kVramTot').textContent = `/ ${(d.total_vram_capacity_gib || 0).toFixed(0)} GiB`;
  document.getElementById('kKvPool').textContent = `${fmtNum(d.total_kv_tokens)} KV`;
  const vramPct = d.total_vram_capacity_gib > 0 ? Math.min(100, (d.total_vram_used_gib / d.total_vram_capacity_gib) * 100) : 0;
  document.getElementById('kVramBar').style.width = `${vramPct.toFixed(1)}%`;

  document.getElementById('kPower').textContent = Math.round(d.total_gpu_power_w || 0);
  document.getElementById('kGpuUtil').textContent = `${Math.round(d.avg_gpu_util_pct || 0)}% avg util`;
  document.getElementById('kTempAvg').textContent = Math.round(d.avg_gpu_temp_c || 0);
  document.getElementById('kTempMax').textContent = d.max_gpu_temp_c || 0;

  if (d.arch_subtitle) document.getElementById('pipeSub').textContent = d.arch_subtitle;
  if (atlasState.sceneMode === 'live') {
    const pill = document.getElementById('atlasModePill');
    pill.textContent = `LIVE · ${d.topology_label}`;
    pill.className = 'stage-badge ' + (d.active_requests > 0 ? 'decode' : 'prefill');
  }

  // Inject fresh delta flashes into combined + per-replica phosphor glow buffers
  const ex = d.experts;
  if (ex && ex.num_layers > 0) {
    if (!glowBuf || glowBuf.length !== ex.num_layers || glowBuf[0].length !== ex.num_experts) {
      glowBuf = Array.from({ length: ex.num_layers }, () => new Float32Array(ex.num_experts));
    }
    const dMax = Math.max(1, ex.delta_max);
    for (let r = 0; r < ex.num_layers; r++) {
      for (let e = 0; e < ex.num_experts; e++) {
        const dv = ex.delta[r][e];
        if (dv > 0) {
          glowBuf[r][e] = Math.min(1.0, Math.max(glowBuf[r][e], 0.45 + 0.55 * Math.sqrt(dv / dMax)));
        }
      }
    }
    const repList = d.replica_experts || [];
    while (repGlowBufs.length < repList.length) {
      repGlowBufs.push(Array.from({ length: ex.num_layers }, () => new Float32Array(ex.num_experts)));
    }
    repList.forEach((rex, ri) => {
      if (!rex || !rex.num_layers) return;
      if (!repGlowBufs[ri] || repGlowBufs[ri].length !== rex.num_layers || repGlowBufs[ri][0].length !== rex.num_experts) {
        repGlowBufs[ri] = Array.from({ length: rex.num_layers }, () => new Float32Array(rex.num_experts));
      }
      const rdMax = Math.max(1, rex.delta_max);
      for (let r = 0; r < rex.num_layers; r++) {
        for (let e = 0; e < rex.num_experts; e++) {
          const dv = rex.delta[r][e];
          if (dv > 0) {
            repGlowBufs[ri][r][e] = Math.min(1.0, Math.max(repGlowBufs[ri][r][e], 0.45 + 0.55 * Math.sqrt(dv / rdMax)));
          }
        }
      }
    });
    renderHeatReplicaTabs(d);
    updateHeatMeta(d);
  }

  if (firstLoad) refreshAtlasNarrator();
  renderModelSpecs(d);
  renderPipeline(d);
  renderTopExperts(d);
  renderSlots(d);
  drawSpeedChart(d);
  renderOrchestrator(d);
}

// Interactive tooltip on MoE Expert Canvas
const expCanvas = document.getElementById('expertCanvas');
const tip = document.getElementById('tooltip');
expCanvas.addEventListener('mousemove', ev => {
  const ex = getSelectedExperts(lastData);
  if (!ex || !ex.num_layers || !ex.num_experts) return;
  const rect = expCanvas.getBoundingClientRect();
  const x = ev.clientX - rect.left, y = ev.clientY - rect.top;
  const padL = 36, padT = 8, padR = 8, padB = 18;
  const gw = rect.width - padL - padR, gh = rect.height - padT - padB;
  if (x < padL || x > padL + gw || y < padT || y > padT + gh) {
    hoverCell = null; tip.style.display = 'none'; return;
  }
  const e = Math.min(ex.num_experts - 1, Math.max(0, Math.floor(((x - padL) / gw) * ex.num_experts)));
  const r = Math.min(ex.num_layers - 1, Math.max(0, Math.floor(((y - padT) / gh) * ex.num_layers)));
  hoverCell = { r, e };
  const layer = (ex.layer_ids && ex.layer_ids.length > r) ? ex.layer_ids[r] : (ex.first_layer + r);
  const gpus = (lastData.stages || [])
    .filter(st => layer >= st.layer_start && layer < st.layer_end && (heatReplica === 'all' || st.replica_idx === heatReplica))
    .map(st => st.gpu_id);
  const gpuLabel = gpus.length > 1 ? `GPUs ${gpus.join(', ')}` : `GPU ${gpus[0] ?? 0}`;
  const repNote = heatReplica === 'all' ? ((lastData.num_replicas || 1) > 1 ? 'All Replicas' : '') : `Replica ${heatReplica}`;
  tip.innerHTML = `<b>Layer L${layer} · Expert E${e}</b> (${gpuLabel}${repNote ? ' · ' + repNote : ''})<br/>Live delta: <b style="color:var(--cyan)">+${ex.delta[r][e]}</b><br/>Total hits: <b>${ex.cumulative[r][e]}</b>`;
  tip.style.left = (ev.clientX + 14) + 'px';
  tip.style.top = (ev.clientY + 14) + 'px';
  tip.style.display = 'block';
});
expCanvas.addEventListener('mouseleave', () => { hoverCell = null; tip.style.display = 'none'; });

async function setJepaMode(mode) {
  try {
    const r = await fetch('/v1/jepa/mode', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ mode }),
    });
    if (r.ok) poll();
  } catch (e) {}
}

async function setJepaOnlineLog(on) {
  try {
    const r = await fetch('/v1/jepa/online_log', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ enabled: on }),
    });
    if (r.ok) poll();
  } catch (e) {}
}

async function jepaUpdateNow() {
  try {
    const r = await fetch('/v1/jepa/update_now', { method: 'POST' });
    if (r.ok) poll();
  } catch (e) {}
}

async function poll() {
  if (paused) return;
  try {
    const r = await fetch('/api/telemetry');
    if (r.ok) {
      const payload = await r.json();
      updateUI(payload);
      renderTrainStrip(payload);
    }
  } catch (e) {}
}

function renderTrainStrip(d) {
  const link = document.getElementById('trainDashLink');
  if (link) link.href = `${window.location.protocol}//${window.location.hostname}:8088/dashboard`;
  const badge = document.getElementById('trainModeBadge');
  const body = document.getElementById('trainStripBody');
  if (!body) return;
  const ts = d.dory2 && d.dory2.train_status ? d.dory2.train_status : null;
  if (ts && ts.initialized) {
    if (badge) { badge.textContent = `Stage 2B LIVE · Step ${ts.step}`; badge.className = 'stage-badge prefill'; }
    const stepMs = ts.last_step_ms ? `${Number(ts.last_step_ms).toFixed(0)} ms` : '—';
    const loss = ts.last_loss !== null && ts.last_loss !== undefined ? Number(ts.last_loss).toFixed(4) : '—';
    const gn = ts.last_grad_norm !== null && ts.last_grad_norm !== undefined ? Number(ts.last_grad_norm).toFixed(3) : '—';
    body.innerHTML = `
      <div style="background:#080f1d;border:1px solid #17233a;border-radius:9px;padding:8px 10px;"><div style="color:var(--muted);font-size:10.5px;">STEP / LR</div><div style="font-size:16px;font-weight:700;color:var(--cyan);">${ts.step} · ${Number(ts.lr).toExponential(1)}</div></div>
      <div style="background:#080f1d;border:1px solid #17233a;border-radius:9px;padding:8px 10px;"><div style="color:var(--muted);font-size:10.5px;">LAST LOSS / GRAD NORM</div><div style="font-size:16px;font-weight:700;color:var(--emerald);">${loss} · ${gn}</div></div>
      <div style="background:#080f1d;border:1px solid #17233a;border-radius:9px;padding:8px 10px;"><div style="color:var(--muted);font-size:10.5px;">STEP TIME / TOKENS</div><div style="font-size:16px;font-weight:700;color:var(--amber);">${stepMs} · ${Number(ts.total_tokens_trained||0).toLocaleString()}</div></div>
      <div style="background:#080f1d;border:1px solid #17233a;border-radius:9px;padding:8px 10px;"><div style="color:var(--muted);font-size:10.5px;">rsLoRA TARGETS</div><div style="font-size:16px;font-weight:700;color:var(--violet);">${ts.num_targets} (${(ts.trainable_params/1e6).toFixed(2)}M · r=${ts.r})</div></div>
    `;
  } else {
    if (badge) { badge.textContent = d.family_id === 'dory2' ? 'Stage 2B Ready' : 'Stage 2A Ops Ready'; badge.className = 'stage-badge'; }
    body.innerHTML = `
      <div style="background:#080f1d;border:1px solid #17233a;border-radius:9px;padding:8px 10px;"><div style="color:var(--muted);font-size:10.5px;">STAGE 2A KERNELS</div><div style="font-size:13px;font-weight:700;color:var(--emerald);">MXFP4 WMMA (14.9×) · SM80 GDP (23.5×)</div></div>
      <div style="background:#080f1d;border:1px solid #17233a;border-radius:9px;padding:8px 10px;"><div style="color:var(--muted);font-size:10.5px;">LIVE PYTORCH MONITOR</div><div style="font-size:13px;font-weight:700;color:var(--cyan);">Auto-served on :8088 during RFT/DPO</div></div>
      <div style="background:#080f1d;border:1px solid #17233a;border-radius:9px;padding:8px 10px;"><div style="color:var(--muted);font-size:10.5px;">STAGE 2B NATIVE RUST</div><div style="font-size:13px;font-weight:700;color:var(--muted);">${d.family_id === 'dory2' ? 'POST /v1/train/init_lora to start' : 'Available on Dory 2.0-4B'}</div></div>
    `;
  }
}

let lastAnimTs = performance.now();
function animLoop(now) {
  const dt = Math.min(0.05, Math.max(0.004, (now - lastAnimTs) / 1000));
  lastAnimTs = now;
  drawAtlas3D(dt);
  drawExpertCanvas();
  requestAnimationFrame(animLoop);
}

poll();
setInterval(poll, 500);
requestAnimationFrame(animLoop);

// Interactive JEPA v3 & Dashboard Field Guide Modal
const HELP_CONTENT = {
  modes: `
    <h3>JEPA Mode Switcher — Live Engine Policy (Not Just a UI Filter!)</h3>
    <div class="help-note">Clicking any mode button calls <span class="help-code">POST /v1/jepa/mode</span> and changes how BreadGin runs inference immediately (zero restart). <b>Higher tiers automatically stack all lower features together!</b></div>
    <table class="help-tbl">
      <tr><th>Mode</th><th>Compute</th><th>Active Stack</th><th>Best For</th></tr>
      <tr><td><b>Off</b></td><td>1×</td><td>Pure baked model weights only (zero JEPA intervention)</td><td>Pure-weight baseline &amp; reproducible evals</td></tr>
      <tr><td><b>Monitor</b></td><td>1×</td><td>Streams live telemetry, Step-PRM sparkline, B3 physics &amp; 3D Atlas without altering tokens</td><td>Passive observation</td></tr>
      <tr><td><b>SpiralBreaker</b></td><td>1×</td><td>Monitor + injects <span class="help-code">[/THINK]</span> on confirmed spirals or budget reserve floor</td><td>Fast coding &amp; math (prevents token-cap truncation)</td></tr>
      <tr><td><b>LatentRewind</b></td><td>1× (+~150ms on cliff)</td><td><b>Monitor + SpiralBreaker + B2 Latent Rewind</b> — rolls KV/GDP back to peak <span class="help-code">t*</span> (up to 2×) before falling back to SpiralBreaker</td><td><b>Recommended daily default</b> (all single-stream intelligence together)</td></tr>
      <tr><td><b>Guarded-Bo2 (All)</b></td><td>2× parallel (pruned @ 768 tok)</td><td><b>Monitor + Guarded-Bo2 + LatentRewind + SpiralBreaker</b> — runs 2 branches across both replicas, prunes weaker branch at 768 tok, survivor keeps Rewind + Breaker</td><td>Maximum quality on hard reasoning, debugging &amp; creative 3D</td></tr>
    </table>
    <p style="font-size:12px;color:#94a3b8;">Tip: You can also override mode per request via <span class="help-code">"jepa_mode": "off" | "monitor" | "spiral_breaker" | "latent_rewind" | "guarded_bo2"</span> in <span class="help-code">/v1/chat/completions</span>.</p>
  `,
  metrics: `
    <h3>Core JEPA Readouts (Evaluated Every 64 [THINK] Tokens)</h3>
    <table class="help-tbl">
      <tr><th>Metric</th><th>What It Measures</th><th>Healthy vs. Warning</th></tr>
      <tr><td><b>Live p_success</b></td><td>Predicted probability that the current reasoning trace ends in a verified correct answer</td><td>&gt; 65% healthy · &lt; 35% likely off-track</td></tr>
      <tr><td><b>Live p_spiral</b></td><td>Predicted probability of circular looping or budget-death spiraling</td><td>&lt; 40% clean · 2 consecutive checks ≥ threshold triggers Rewind / <span class="help-code">[/THINK]</span></td></tr>
      <tr><td><b>Tangent Margin (e+ − e−)</b></td><td>Contrastive Bilinear Tangent Fiber alignment from Slot 38 (<span class="help-code">z_mid</span>) to Slot 71 (<span class="help-code">z_fin</span>)</td><td>Positive (+0.1 to +1.2) = on solution manifold · Negative = diverging</td></tr>
    </table>
    <h3>B3 Zero-Label Temporal Physics &amp; B1/B2 Step-PRM Sparkline</h3>
    <table class="help-tbl">
      <tr><th>Signal</th><th>Meaning</th><th>How to Read It</th></tr>
      <tr><td><b>B3 Tortuosity</b></td><td><span class="help-code">ln(1 + path_len / net_disp)</span> in unit latent space (zero labels required!)</td><td>&lt; 1.5 direct progress · &gt; 1.8 meandering in circles</td></tr>
      <tr><td><b>B3 Loop Sim</b></td><td>Max cosine similarity to earlier 64-tok blocks (≥3 steps back)</td><td>&lt; 0.75 fresh reasoning · &gt; 0.85 revisiting old loops</td></tr>
      <tr><td><b>B3 Velocity</b></td><td><span class="help-code">1 − cos(s_k, s_{k-1})</span> — instantaneous semantic progress per 64 tok</td><td>&gt; 0.05 moving forward · ~0.000 stuck / repeating</td></tr>
      <tr><td><b>B2 Cliff / Rewinds</b></td><td>Drop <span class="help-code">U(t*) − U(t_k)</span> from peak healthy state · <span class="help-code">rescued / triggered</span></td><td>Cliff ≥ 0.28 for 2 hits triggers KV/GDP rollback to peak <span class="help-code">t*</span></td></tr>
      <tr><td><b>Step-PRM Sparkline</b></td><td>Live EMA-smoothed utility <span class="help-code">U(t_k)</span> &amp; step change <span class="help-code">ΔU_k = U_k − U_{k-1}</span></td><td><b style="color:#22d3ee;">Cyan line</b> = U(t_k) · <b style="color:#facc15;">◆ Gold</b> = peak t* anchor · <b style="color:#f43f5e;">● Red</b> = cliff/spiral</td></tr>
    </table>
  `,
  online: `
    <h3>Progressive Online JEPA — Safe, Private, Shadow-Gated Adaptation</h3>
    <div class="help-note"><b>Privacy guarantee:</b> <span class="help-code">jepa_replay_ring.bin</span> stores <b>ONLY anonymous pooled float vectors</b> and scalar counts — <b>zero raw prompts, zero completions, zero PII</b>.</div>
    <h3>How Each Control Works</h3>
    <table class="help-tbl">
      <tr><th>Control / Stat</th><th>What It Does</th></tr>
      <tr><td><b>Online Learning OFF / ON</b></td><td><b>OFF by default</b> at startup. Click to toggle live (<span class="help-code">POST /v1/jepa/online_log</span>). When ON, every completed chat pushes 1 anonymous latent snapshot into the 1,500-slot circular ring buffer.</td></tr>
      <tr><td><b>Labeled vs. Zero-Label SSL</b></td><td><b>Spiral / Success</b> count objective outcomes (caps, breaks, cancellations, feedback). <b>Zero-Label SSL</b> automatically labels unlabeled chats using B3 temporal physics (0.96–0.98 AUROC spiral geometry!).</td></tr>
      <tr><td><b>Update now</b></td><td>Runs a ~5–10s CPU shadow micro-update (<span class="help-code">POST /v1/jepa/update_now</span>) mixing <b>50% verified offline Anchor Pack</b> (<span class="help-code">jepa_anchor.safetensors</span>) + <b>50% live replay</b>.</td></tr>
      <tr><td><b>Shadow Gate &amp; Version (v0→vN)</b></td><td><b>PROMOTED</b> (auto-backs up <span class="help-code">jepa_head.prev.safetensors</span> and bumps <span class="help-code">v0→v1</span>) ONLY IF Anchor Val success &amp; spiral AUROCs stay within tolerance, live spiral AUROC improves, AND Pass FPR ≤ 3.0%. Otherwise safely <b>REJECTED</b>!</td></tr>
    </table>
    <h3>Quick Test Recipe</h3>
    <p>1. Click <b>Online Learning ON</b> · 2. Send normal prompts (code/reasoning/your domain) and watch <b>records</b> &amp; <b>Zero-Label SSL</b> grow · 3. Click <b>Update now</b> to inspect the live before→after Anchor AUROC &amp; FPR gate decision.</p>
  `,
  atlas: `
    <h3>How to Read the Interactive 3D Neural Engine Atlas</h3>
    <table class="help-tbl">
      <tr><th>3D Element</th><th>What It Represents</th></tr>
      <tr><td><b>Replica Lanes &amp; GPU Stages</b></td><td>Your physical <span class="help-code">dp2-pp2</span> replicas (GPUs 0–1 &amp; GPUs 2–3), glowing brighter as prefill/decode tokens flow across stages.</td></tr>
      <tr><td><b>Mixer Plates &amp; MoE Clouds</b></td><td>72 canonical NemoChonk slots (32 GDP linear attention, 8 Global DSA sparse attention, 28 Shortcut Latent MXFP4 MoE expert clouds with 512 routed experts).</td></tr>
      <tr><td><b>JEPA Octahedron Prism (Slot 38 → 71)</b></td><td>Elevated diamond prism tapping midpoint <span class="help-code">z_mid</span> (Slot 38) and final <span class="help-code">z_fin</span> (Slot 71). Color shifts <b style="color:#22d3ee;">Cyan</b> (healthy) → <b style="color:#f59e0b;">Amber</b> (elevated) → <b style="color:#f43f5e;">Red</b> (spiral alert).</td></tr>
      <tr><td><b>Gold Star · Red Arc · Emerald Pulse</b></td><td>In <span class="help-code">LatentRewind</span> / cliff events: <b style="color:#facc15;">Gold star</b> = peak healthy <span class="help-code">t*</span> rewind anchor · <b style="color:#f43f5e;">Elevated red arc</b> = detected cliff/derailment branch · <b style="color:#10b981;">Emerald arc</b> = clean forward/rescued trajectory.</td></tr>
    </table>
    <p style="font-size:12px;color:#94a3b8;">Controls: Drag to orbit · Shift/Right-drag to pan · Scroll to zoom · Click any 3D plate or the JEPA prism to inspect live counters.</p>
  `
};

let helpCurTab = 'modes';
function renderHelpTab(tab) {
  helpCurTab = tab;
  document.querySelectorAll('.help-tab-btn').forEach(b => {
    b.classList.toggle('active', b.dataset.tab === tab);
  });
  const body = document.getElementById('helpModalBody');
  if (body) body.innerHTML = HELP_CONTENT[tab] || HELP_CONTENT.modes;
}
function openHelpModal(tab) {
  const el = document.getElementById('helpBackdrop');
  if (!el) return;
  renderHelpTab(tab || helpCurTab || 'modes');
  el.classList.add('open');
}
function closeHelpModal() {
  const el = document.getElementById('helpBackdrop');
  if (el) el.classList.remove('open');
}
document.addEventListener('keydown', e => { if (e.key === 'Escape') closeHelpModal(); });
</script>
<div id="helpBackdrop" class="help-backdrop" onclick="if(event.target===this) closeHelpModal()">
  <div class="help-modal" role="dialog" aria-modal="true" aria-label="BreadGin JEPA v3 Guide">
    <div class="help-hdr">
      <div style="font-size:14px;font-weight:700;color:#e2e8f0;">BreadGin · JEPA v3 &amp; Dashboard Field Guide</div>
      <button class="btn" style="padding:3px 10px;" onclick="closeHelpModal()">✕ Close</button>
    </div>
    <div class="help-tabs">
      <button class="btn help-tab-btn" data-tab="modes" onclick="renderHelpTab('modes')">1. JEPA Modes</button>
      <button class="btn help-tab-btn" data-tab="metrics" onclick="renderHelpTab('metrics')">2. Metrics &amp; Step-PRM</button>
      <button class="btn help-tab-btn" data-tab="online" onclick="renderHelpTab('online')">3. Online JEPA &amp; Gate</button>
      <button class="btn help-tab-btn" data-tab="atlas" onclick="renderHelpTab('atlas')">4. 3D Atlas Legend</button>
    </div>
    <div id="helpModalBody" class="help-body"></div>
  </div>
</div>
</body>
</html>
"##;
