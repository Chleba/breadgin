//! Real-time Telemetry Hub & Modern Animated Web Dashboard (`/dashboard`, `/api/telemetry`).
//!
//! Zero external CDN dependencies (100% self-contained HTML + CSS + Canvas/SVG).
//! Zero hot-path decode overhead: GPU expert histograms are only read (~8 us/GPU) when a dashboard
//! client has actively polled within the last 5 seconds, and `nvidia-smi` runs on a 1.5s background timer.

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
pub struct SlotLiveSnapshot {
    pub slot_id: usize,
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
pub struct TelemetryPayload {
    pub now_ms: u64,
    pub uptime_s: u64,
    pub model_name: String,
    pub spec_label: &'static str,
    pub arch_subtitle: String,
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
    pub layers: Vec<LayerMeta>,
    pub stages: Vec<StageLiveSnapshot>,
    pub slots: Vec<SlotLiveSnapshot>,
    pub gpus: Vec<GpuHwInfo>,
    pub history: Vec<HistoryPoint>,
    pub experts: ExpertMatrixSnapshot,
    pub orchestration: OrchestrationSnapshot,
    pub sandbox: SandboxStatus,
}

struct SamplerState {
    history: VecDeque<HistoryPoint>,
    live_decode_tps: f64,
    live_prefill_tps: f64,
    peak_decode_tps: f64,
    prev_experts: Vec<Vec<u32>>,
    last_experts: ExpertMatrixSnapshot,
    last_hist_read_ms: u64,
}

#[derive(Clone)]
enum DashboardSource {
    Glm(Arc<PipelineEngine>),
    NemoChonk(Arc<NemoChonkReplicaPool>),
}

impl DashboardSource {
    fn telemetry(&self) -> &Arc<LiveTelemetry> {
        match self {
            Self::Glm(p) => &p.telemetry,
            Self::NemoChonk(p) => &p.telemetry,
        }
    }
    fn active_requests(&self) -> usize {
        match self {
            Self::Glm(p) => p.active_requests(),
            Self::NemoChonk(p) => p.active_requests(),
        }
    }
    fn slot_cache_lengths(&self) -> Vec<(usize, usize, usize)> {
        match self {
            Self::Glm(p) => p.slot_cache_lengths(),
            Self::NemoChonk(p) => p.slot_cache_lengths(),
        }
    }
    fn read_expert_hist(&self) -> Result<Vec<(usize, Vec<u32>)>, String> {
        match self {
            Self::Glm(p) => p.read_expert_hist(),
            Self::NemoChonk(p) => p.read_expert_hist(),
        }
    }
    fn reset_telemetry(&self) -> Result<(), String> {
        match self {
            Self::Glm(p) => p.reset_telemetry(),
            Self::NemoChonk(p) => p.reset_telemetry(),
        }
    }
    fn num_slots(&self) -> usize {
        match self {
            Self::Glm(p) => p.num_slots,
            Self::NemoChonk(p) => p.num_slots,
        }
    }
    fn max_seq_per_slot(&self) -> usize {
        match self {
            Self::Glm(p) => p.max_seq_per_slot,
            Self::NemoChonk(p) => p.max_seq_per_slot,
        }
    }
    fn total_kv_tokens(&self) -> usize {
        match self {
            Self::Glm(p) => p.total_kv_tokens,
            Self::NemoChonk(p) => p.num_slots * p.max_seq_per_slot,
        }
    }
    fn spec_enabled(&self) -> bool {
        match self {
            Self::Glm(p) => p.has_dflash2 || p.has_mtp,
            Self::NemoChonk(p) => p.has_mtp,
        }
    }
    fn vision_enabled(&self) -> bool {
        match self {
            Self::Glm(p) => p.vision_cfg.is_some(),
            Self::NemoChonk(p) => p.has_vision,
        }
    }
    fn n_routed_experts(&self) -> usize {
        match self {
            Self::Glm(p) => p.tc.n_routed_experts.max(1),
            Self::NemoChonk(p) => p.config.moe.num_experts.max(1),
        }
    }
    fn spec_label(&self) -> &'static str {
        match self {
            Self::Glm(p) if p.has_mtp => "MTP",
            Self::Glm(_) => "DFlash2 K=7",
            Self::NemoChonk(_) => "MTP-3",
        }
    }
    fn arch_subtitle(&self) -> String {
        match self {
            Self::Glm(p) if p.family_id == "qwen4" => "Real-time stage waves across GDN linear attention, QSA sparse attention, 256-expert MoE & MTP/DFlash2".to_string(),
            Self::Glm(_) => "Real-time stage waves across KDA linear attention, DSA sparse MLA, 288-expert MoE, Vision ViT & DFlash2".to_string(),
            Self::NemoChonk(_) => "Real-time stage waves across GDP linear attention, DSA sparse MQA, 512-expert MXFP4 MoE, Pixtral ViT & MTP-3".to_string(),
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

    fn start_with_source(
        source: DashboardSource,
        served_model_name: String,
        max_seq_len: usize,
        sandbox_mode: SandboxMode,
    ) -> Arc<Self> {
        let n_experts = source.n_routed_experts();
        let moe_layer_ids: Vec<usize> = source
            .telemetry()
            .layers_meta
            .iter()
            .filter(|l| l.n_experts > 0)
            .map(|l| l.layer_idx)
            .collect();
        let first_moe_layer = moe_layer_ids.first().copied().unwrap_or(0);
        let n_moe_layers = moe_layer_ids.len();

        let empty_mat = vec![vec![0u32; n_experts]; n_moe_layers];
        let gpu_hw = Arc::new(Mutex::new(poll_nvidia_smi()));
        let sampler = Arc::new(Mutex::new(SamplerState {
            history: VecDeque::with_capacity(64),
            live_decode_tps: 0.0,
            live_prefill_tps: 0.0,
            peak_decode_tps: 0.0,
            prev_experts: empty_mat.clone(),
            last_experts: ExpertMatrixSnapshot {
                first_layer: first_moe_layer,
                num_layers: n_moe_layers,
                num_experts: n_experts,
                layer_ids: moe_layer_ids.clone(),
                total_max: 0,
                delta_max: 0,
                cumulative: empty_mat.clone(),
                delta: empty_mat,
                top_live: Vec::new(),
                top_total: Vec::new(),
            },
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
                    let mut prev_gen = src.telemetry().total_generated_tokens.load(Ordering::Relaxed);
                    let mut prev_pre = src.telemetry().total_prefilled_tokens.load(Ordering::Relaxed);
                    let mut prev_t = std::time::Instant::now();
                    while !stop.load(Ordering::Relaxed) {
                        thread::sleep(Duration::from_millis(500));
                        let dt = prev_t.elapsed().as_secs_f64().max(0.1);
                        prev_t = std::time::Instant::now();
                        let now_ms = now_epoch_ms();

                        let cur_gen = src.telemetry().total_generated_tokens.load(Ordering::Relaxed);
                        let cur_pre = src.telemetry().total_prefilled_tokens.load(Ordering::Relaxed);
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
                            src.read_expert_hist().ok()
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

                        if let Some(rows) = new_hist {
                            update_expert_snapshot(&mut g, rows, &moe_layer_ids, n_experts, now_ms);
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
            now_ms.saturating_sub(g.last_hist_read_ms) > 1000
        };
        if need_fresh_hist {
            if let Ok(rows) = self.source.read_expert_hist() {
                let mut g = self.sampler.lock().unwrap();
                let layer_ids = g.last_experts.layer_ids.clone();
                let ne = g.last_experts.num_experts;
                update_expert_snapshot(&mut g, rows, &layer_ids, ne, now_ms);
            }
        }

        let tel = self.source.telemetry();
        let active_reqs = self.source.active_requests();
        let cache_lens = self.source.slot_cache_lengths();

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

        let (live_dec, live_pre, peak_dec, history, experts) = {
            let g = self.sampler.lock().unwrap();
            (
                (g.live_decode_tps * 10.0).round() / 10.0,
                (g.live_prefill_tps * 10.0).round() / 10.0,
                (g.peak_decode_tps * 10.0).round() / 10.0,
                g.history.iter().cloned().collect(),
                g.last_experts.clone(),
            )
        };
        let gpus = self.gpu_hw.lock().unwrap().clone();

        TelemetryPayload {
            now_ms,
            uptime_s: now_ms.saturating_sub(tel.started_epoch_ms) / 1000,
            model_name: self.served_model_name.clone(),
            spec_label: self.source.spec_label(),
            arch_subtitle: self.source.arch_subtitle(),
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
            layers: tel.layers_meta.clone(),
            stages,
            slots,
            gpus,
            history,
            experts,
            orchestration: self.orchestrator.snapshot(now_ms),
            sandbox: detect_sandbox_status(self.sandbox_mode),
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
        Ok(())
    }
}

impl Drop for DashboardHub {
    fn drop(&mut self) {
        self.stop_flag.store(true, Ordering::Relaxed);
    }
}

fn update_expert_snapshot(
    g: &mut SamplerState,
    rows: Vec<(usize, Vec<u32>)>,
    layer_ids: &[usize],
    n_experts: usize,
    now_ms: u64,
) {
    let n_layers = layer_ids.len();
    let first_layer = layer_ids.first().copied().unwrap_or(0);
    let mut cum = vec![vec![0u32; n_experts]; n_layers];
    let mut delta = vec![vec![0u32; n_experts]; n_layers];
    let mut total_max = 0u32;
    let mut delta_max = 0u32;
    let mut live_list: Vec<TopExpertItem> = Vec::new();
    let mut total_list: Vec<TopExpertItem> = Vec::new();

    for (layer_idx, counts) in rows {
        let Some(r) = layer_ids.iter().position(|&id| id == layer_idx) else {
            continue;
        };
        let prev_row = &g.prev_experts[r];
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
                    layer: layer_idx,
                    expert: e,
                    delta: d,
                    total: c,
                });
            }
            if c > 0 {
                total_list.push(TopExpertItem {
                    layer: layer_idx,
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

    g.prev_experts = cum.clone();
    g.last_experts = ExpertMatrixSnapshot {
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
    };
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
<title>BreadGin · Live Neural Engine Dashboard</title>
<style>
  :root {
    --bg: #07090f;
    --bg2: #0d1220;
    --card: rgba(16, 22, 38, 0.72);
    --card-border: rgba(148, 163, 184, 0.14);
    --text: #e8eefc;
    --muted: #8b9bb8;
    --cyan: #22d3ee;
    --emerald: #10b981;
    --violet: #a78bfa;
    --amber: #f59e0b;
    --rose: #f43f5e;
    --blue: #3b82f6;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    background:
      radial-gradient(1200px 600px at 15% -10%, rgba(34,211,238,0.11), transparent 60%),
      radial-gradient(900px 500px at 88% 0%, rgba(167,139,250,0.12), transparent 55%),
      linear-gradient(180deg, #06080f 0%, #0a0f1d 100%);
    color: var(--text);
    font-family: Inter, ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    min-height: 100vh;
    padding: 20px 24px 40px;
    -webkit-font-smoothing: antialiased;
  }
  .wrap { max-width: 1520px; margin: 0 auto; display: flex; flex-direction: column; gap: 18px; }

  /* Header */
  header {
    display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 14px;
    padding: 14px 20px;
    background: var(--card); backdrop-filter: blur(14px);
    border: 1px solid var(--card-border); border-radius: 16px;
    box-shadow: 0 12px 40px rgba(0,0,0,0.35);
  }
  .brand { display: flex; align-items: center; gap: 12px; }
  .logo-dot {
    width: 12px; height: 12px; border-radius: 50%; background: var(--emerald);
    box-shadow: 0 0 14px var(--emerald); animation: pulseDot 2s infinite;
  }
  .logo-dot.busy { background: var(--cyan); box-shadow: 0 0 18px var(--cyan); animation: pulseDot 0.7s infinite; }
  @keyframes pulseDot {
    0%, 100% { transform: scale(1); opacity: 1; }
    50% { transform: scale(1.32); opacity: 0.65; }
  }
  .brand h1 { font-size: 18px; font-weight: 700; letter-spacing: -0.02em; }
  .brand h1 span { color: var(--cyan); font-weight: 600; }
  .sub { font-size: 12px; color: var(--muted); margin-top: 2px; }
  .pills { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  .pill {
    font-size: 11px; font-weight: 600; padding: 4px 10px; border-radius: 999px;
    border: 1px solid rgba(148,163,184,0.2); background: rgba(15,23,42,0.7); color: #cbd5e1;
  }
  .pill.on { border-color: rgba(34,211,238,0.38); color: var(--cyan); background: rgba(34,211,238,0.09); }
  .pill.violet { border-color: rgba(167,139,250,0.4); color: var(--violet); background: rgba(167,139,250,0.1); }
  .pill.amber { border-color: rgba(245,158,11,0.4); color: var(--amber); background: rgba(245,158,11,0.1); }
  .controls { display: flex; align-items: center; gap: 8px; }
  button.btn {
    cursor: pointer; font-size: 12px; font-weight: 600; padding: 6px 12px; border-radius: 10px;
    border: 1px solid var(--card-border); background: rgba(30,41,59,0.65); color: var(--text);
    transition: all 0.16s ease;
  }
  button.btn:hover { border-color: rgba(34,211,238,0.5); background: rgba(34,211,238,0.14); }
  button.btn.active { border-color: var(--cyan); color: var(--cyan); background: rgba(34,211,238,0.14); }

  /* KPI Grid */
  .kpi-grid { display: grid; grid-template-columns: repeat(6, minmax(0, 1fr)); gap: 14px; }
  @media (max-width: 1200px) { .kpi-grid { grid-template-columns: repeat(3, minmax(0, 1fr)); } }
  @media (max-width: 680px) { .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
  .card {
    background: var(--card); backdrop-filter: blur(14px);
    border: 1px solid var(--card-border); border-radius: 16px;
    padding: 16px 18px; position: relative; overflow: hidden;
    box-shadow: 0 10px 30px rgba(0,0,0,0.28);
  }
  .kpi-label { font-size: 11px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); }
  .kpi-val {
    font-size: 28px; font-weight: 700; letter-spacing: -0.03em; margin-top: 6px;
    font-variant-numeric: tabular-nums; display: flex; align-items: baseline; gap: 6px;
  }
  .kpi-unit { font-size: 13px; font-weight: 500; color: var(--muted); }
  .kpi-sub { font-size: 12px; color: var(--muted); margin-top: 6px; font-variant-numeric: tabular-nums; }
  .c-cyan { color: var(--cyan); }
  .c-emerald { color: var(--emerald); }
  .c-violet { color: var(--violet); }
  .c-amber { color: var(--amber); }

  /* Section header */
  .sec-head {
    display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 10px;
    margin-bottom: 14px;
  }
  .sec-title { font-size: 14px; font-weight: 700; letter-spacing: -0.01em; display: flex; align-items: center; gap: 8px; }
  .sec-sub { font-size: 12px; color: var(--muted); }

  /* 4-GPU Pipeline Visualizer */
  .pipe-row {
    display: grid;
    grid-template-columns: 1fr 28px 1fr 28px 1fr 28px 1fr;
    align-items: stretch; gap: 0;
  }
  @media (max-width: 1120px) {
    .pipe-row { grid-template-columns: 1fr 1fr; gap: 14px; }
    .pipe-link { display: none !important; }
  }
  .gpu-card {
    background: rgba(11, 16, 30, 0.85);
    border: 1px solid rgba(148,163,184,0.16);
    border-radius: 14px; padding: 14px; display: flex; flex-direction: column; gap: 10px;
    transition: border-color 0.25s ease, box-shadow 0.25s ease;
  }
  .gpu-card.active-prefill {
    border-color: rgba(34,211,238,0.65);
    box-shadow: 0 0 26px rgba(34,211,238,0.18), inset 0 0 18px rgba(34,211,238,0.06);
  }
  .gpu-card.active-decode {
    border-color: rgba(16,185,129,0.65);
    box-shadow: 0 0 26px rgba(16,185,129,0.18), inset 0 0 18px rgba(16,185,129,0.06);
  }
  .gpu-card.active-vision {
    border-color: rgba(245,158,11,0.7);
    box-shadow: 0 0 26px rgba(245,158,11,0.22);
  }
  .gpu-card.active-dflash2 {
    border-color: rgba(167,139,250,0.7);
    box-shadow: 0 0 26px rgba(167,139,250,0.22);
  }
  .gpu-top { display: flex; align-items: center; justify-content: space-between; }
  .gpu-title { font-size: 13px; font-weight: 700; display: flex; align-items: center; gap: 8px; }
  .stage-badge {
    font-size: 10px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.06em;
    padding: 3px 8px; border-radius: 999px; background: rgba(100,116,139,0.2); color: var(--muted);
  }
  .stage-badge.prefill { background: rgba(34,211,238,0.18); color: var(--cyan); }
  .stage-badge.decode { background: rgba(16,185,129,0.18); color: var(--emerald); }
  .stage-badge.vision { background: rgba(245,158,11,0.22); color: var(--amber); }
  .stage-badge.dflash2 { background: rgba(167,139,250,0.22); color: var(--violet); }

  /* Animated PCIe connectors */
  .pipe-link {
    display: flex; align-items: center; justify-content: center; position: relative;
  }
  .pipe-rail {
    width: 100%; height: 4px; background: rgba(148,163,184,0.16); border-radius: 99px;
    position: relative; overflow: hidden;
  }
  .pipe-rail::after {
    content: ""; position: absolute; inset: 0;
    background: linear-gradient(90deg, transparent, var(--cyan), var(--violet), transparent);
    transform: translateX(-100%); opacity: 0;
  }
  .pipe-link.flowing .pipe-rail::after {
    opacity: 1; animation: flowBeam 0.65s linear infinite;
  }
  .pipe-link.flowing-decode .pipe-rail::after {
    background: linear-gradient(90deg, transparent, var(--emerald), var(--cyan), transparent);
    opacity: 1; animation: flowBeam 0.45s linear infinite;
  }
  @keyframes flowBeam {
    0% { transform: translateX(-100%); }
    100% { transform: translateX(100%); }
  }

  /* Special module pills (Vision / DFlash2) */
  .mod-pill {
    display: flex; align-items: center; justify-content: space-between;
    padding: 6px 10px; border-radius: 10px; font-size: 11px; font-weight: 600;
    background: rgba(30,41,59,0.55); border: 1px solid rgba(148,163,184,0.14); color: #cbd5e1;
    transition: all 0.25s ease;
  }
  .mod-pill.lit-amber {
    border-color: rgba(245,158,11,0.7); background: rgba(245,158,11,0.16); color: #fde68a;
    box-shadow: 0 0 18px rgba(245,158,11,0.24);
  }
  .mod-pill.lit-violet {
    border-color: rgba(167,139,250,0.75); background: rgba(167,139,250,0.16); color: #ddd6fe;
    box-shadow: 0 0 18px rgba(167,139,250,0.25);
  }

  /* Layer activation tiles */
  .layer-grid {
    display: grid; grid-template-columns: repeat(6, minmax(0, 1fr)); gap: 5px;
  }
  .ltile {
    position: relative; border-radius: 7px; padding: 6px 4px; text-align: center;
    background: rgba(30, 41, 59, 0.55); border: 1px solid rgba(148,163,184,0.12);
    cursor: default; overflow: hidden; transition: transform 0.15s ease, border-color 0.2s ease;
  }
  .ltile:hover { transform: translateY(-2px); border-color: rgba(255,255,255,0.4); z-index: 2; }
  .ltile .lid { font-size: 10px; font-weight: 700; color: #dbeafe; }
  .ltile .ltag { font-size: 9px; color: var(--muted); margin-top: 1px; }
  .ltile.dsa { border-color: rgba(59,130,246,0.34); background: rgba(30,58,138,0.24); }
  .ltile.dense { border-color: rgba(245,158,11,0.32); }
  .ltile.pulse-prefill {
    border-color: rgba(34,211,238,0.8);
    animation: layerWaveCyan 0.85s ease-in-out infinite;
    animation-delay: calc(var(--li) * 32ms);
  }
  .ltile.pulse-decode {
    border-color: rgba(16,185,129,0.85);
    animation: layerWaveGreen 0.55s ease-in-out infinite;
    animation-delay: calc(var(--li) * 20ms);
  }
  @keyframes layerWaveCyan {
    0%, 100% { background: rgba(34,211,238,0.10); box-shadow: none; }
    45% { background: rgba(34,211,238,0.36); box-shadow: 0 0 12px rgba(34,211,238,0.45); }
  }
  @keyframes layerWaveGreen {
    0%, 100% { background: rgba(16,185,129,0.10); box-shadow: none; }
    45% { background: rgba(16,185,129,0.36); box-shadow: 0 0 12px rgba(16,185,129,0.45); }
  }

  /* Hardware bars */
  .hw-meta { display: flex; justify-content: space-between; font-size: 11px; color: var(--muted); font-variant-numeric: tabular-nums; }
  .bar-bg { width: 100%; height: 6px; border-radius: 99px; background: rgba(148,163,184,0.14); overflow: hidden; }
  .bar-fill { height: 100%; border-radius: 99px; transition: width 0.45s cubic-bezier(.22,1,.36,1); }

  /* Two-column lower rows */
  .split-main { display: grid; grid-template-columns: 2.2fr 1fr; gap: 16px; }
  .split-half { display: grid; grid-template-columns: 1.25fr 1fr; gap: 16px; }
  @media (max-width: 1060px) { .split-main, .split-half { grid-template-columns: 1fr; } }

  /* Expert Heatmap Canvas */
  .canvas-box { position: relative; width: 100%; }
  #expertCanvas {
    width: 100%; height: 290px; display: block; border-radius: 10px;
    background: #060913; border: 1px solid rgba(148,163,184,0.14); cursor: crosshair;
  }
  #speedCanvas {
    width: 100%; height: 205px; display: block; border-radius: 10px;
    background: rgba(6, 9, 19, 0.7); border: 1px solid rgba(148,163,184,0.12);
  }
  .tooltip {
    position: fixed; pointer-events: none; z-index: 99; display: none;
    padding: 8px 11px; border-radius: 10px; font-size: 12px; line-height: 1.45;
    background: rgba(9, 13, 25, 0.95); border: 1px solid rgba(34,211,238,0.45);
    color: var(--text); box-shadow: 0 10px 30px rgba(0,0,0,0.5);
    font-variant-numeric: tabular-nums;
  }

  /* Top Experts list */
  .exp-list { display: flex; flex-direction: column; gap: 7px; }
  .exp-row { display: grid; grid-template-columns: 76px 1fr 64px; align-items: center; gap: 8px; font-size: 12px; font-variant-numeric: tabular-nums; }
  .exp-tag { font-weight: 700; color: #dbeafe; }
  .exp-bar-bg { height: 7px; border-radius: 99px; background: rgba(148,163,184,0.12); overflow: hidden; }
  .exp-bar { height: 100%; border-radius: 99px; background: linear-gradient(90deg, var(--cyan), var(--violet)); transition: width 0.35s ease; }

  /* Slots table */
  .slot-list { display: flex; flex-direction: column; gap: 10px; }
  .slot-item {
    padding: 11px 13px; border-radius: 12px;
    background: rgba(11,16,30,0.75); border: 1px solid rgba(148,163,184,0.13);
    display: flex; flex-direction: column; gap: 7px;
  }
  .slot-item.busy { border-color: rgba(16,185,129,0.5); }
  .slot-head { display: flex; align-items: center; justify-content: space-between; font-size: 12px; }
  .legend { display: flex; align-items: center; gap: 12px; font-size: 11px; color: var(--muted); flex-wrap: wrap; }
  .swatch { width: 10px; height: 10px; border-radius: 3px; display: inline-block; margin-right: 4px; vertical-align: middle; }

  /* Live Intelligence & Reasoning Orchestrator */
  .orch-mode-grid {
    display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 10px; margin-bottom: 14px;
  }
  @media (max-width: 980px) { .orch-mode-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
  .mode-tile {
    cursor: pointer; text-align: left;
    padding: 10px 12px; border-radius: 12px;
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
    margin-bottom: 14px; padding: 12px 14px; border-radius: 12px;
    background: rgba(9, 14, 28, 0.88); border: 1px dashed rgba(167,139,250,0.36);
    display: none; flex-direction: column; gap: 8px;
  }
  .blueprint-box.open { display: flex; }
  .bp-flow { display: flex; align-items: center; flex-wrap: wrap; gap: 6px; font-size: 11.5px; }
  .bp-node {
    padding: 4px 9px; border-radius: 8px; background: rgba(30,41,59,0.75);
    border: 1px solid rgba(148,163,184,0.22); color: #e2e8f0; font-weight: 600;
  }
  .bp-arrow { color: var(--muted); font-weight: 700; }
  .bp-desc { font-size: 12px; color: #cbd5e1; line-height: 1.45; }

  .orch-body { display: grid; grid-template-columns: 1.68fr 1fr; gap: 14px; align-items: start; }
  @media (max-width: 1120px) { .orch-body { grid-template-columns: 1fr; } }

  .run-stage-card {
    background: rgba(10, 15, 29, 0.82); border: 1px solid rgba(148,163,184,0.15);
    border-radius: 14px; padding: 14px; display: flex; flex-direction: column; gap: 12px;
  }
  .run-stage-card.is-running {
    border-color: rgba(34,211,238,0.5);
    box-shadow: 0 0 26px rgba(34,211,238,0.11), inset 0 0 18px rgba(34,211,238,0.04);
  }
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
    font-size: 12.5px; font-weight: 600;
    background: rgba(34,211,238,0.09); border: 1px solid rgba(34,211,238,0.28); color: #cffafe;
  }
  .phase-banner.done {
    background: rgba(16,185,129,0.10); border-color: rgba(16,185,129,0.32); color: #d1fae5;
  }
  .phase-banner.error {
    background: rgba(244,63,94,0.11); border-color: rgba(244,63,94,0.35); color: #ffe4e6;
  }
  .phase-dot { width: 8px; height: 8px; border-radius: 50%; flex-shrink: 0; background: var(--cyan); box-shadow: 0 0 10px var(--cyan); }
  .phase-dot.pulse { animation: pulseDot 0.85s infinite; }
  .phase-dot.done { background: var(--emerald); box-shadow: 0 0 8px var(--emerald); }
  .phase-dot.error { background: var(--rose); box-shadow: 0 0 8px var(--rose); }

  /* Horizontal Stage Flow */
  .stage-flow { display: flex; align-items: stretch; gap: 6px; overflow-x: auto; padding-bottom: 2px; }
  .stage-step {
    flex: 1 1 115px; min-width: 112px; padding: 8px 9px; border-radius: 10px;
    background: rgba(15, 23, 42, 0.65); border: 1px solid rgba(148,163,184,0.15);
    display: flex; flex-direction: column; gap: 3px; position: relative;
    transition: border-color 0.2s ease, background 0.2s ease;
  }
  .stage-step.active {
    border-color: rgba(34,211,238,0.8); background: rgba(34,211,238,0.12);
    box-shadow: 0 0 16px rgba(34,211,238,0.18);
  }
  .stage-step.done { border-color: rgba(59,130,246,0.42); background: rgba(30,58,138,0.18); }
  .stage-step.pass { border-color: rgba(16,185,129,0.58); background: rgba(16,185,129,0.12); }
  .stage-step.warn { border-color: rgba(245,158,11,0.55); background: rgba(245,158,11,0.11); }
  .stage-step.fail { border-color: rgba(244,63,94,0.55); background: rgba(244,63,94,0.11); }
  .stage-step.skipped { opacity: 0.52; border-style: dashed; }
  .stage-top { display: flex; align-items: center; justify-content: space-between; gap: 4px; font-size: 11px; font-weight: 700; }
  .stage-det { font-size: 10.5px; color: var(--muted); line-height: 1.3; font-variant-numeric: tabular-nums; }
  .stage-ms { font-size: 10px; color: #94a3b8; font-family: ui-monospace, monospace; }
  .stage-conn { display: flex; align-items: center; color: rgba(148,163,184,0.45); font-size: 12px; font-weight: 700; flex-shrink: 0; }

  /* Parallel Paths Comparison Grid */
  .paths-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px; }
  @media (max-width: 720px) { .paths-grid { grid-template-columns: 1fr; } }
  .path-card {
    padding: 10px 12px; border-radius: 11px;
    background: rgba(15, 23, 42, 0.7); border: 1px solid rgba(148,163,184,0.16);
    display: flex; flex-direction: column; gap: 6px;
  }
  .path-card.running { border-color: rgba(34,211,238,0.62); box-shadow: 0 0 18px rgba(34,211,238,0.13); }
  .path-card.winner { border-color: rgba(16,185,129,0.72); background: rgba(16,185,129,0.08); box-shadow: 0 0 18px rgba(16,185,129,0.12); }
  .path-card.failed { border-color: rgba(244,63,94,0.48); background: rgba(244,63,94,0.06); }
  .path-card.eliminated { opacity: 0.68; }
  .path-head { display: flex; align-items: center; justify-content: space-between; gap: 6px; font-size: 12px; font-weight: 700; }
  .path-pills { display: flex; align-items: center; gap: 5px; flex-wrap: wrap; }
  .pstat {
    font-size: 9.5px; font-weight: 800; text-transform: uppercase; letter-spacing: 0.05em;
    padding: 2px 7px; border-radius: 999px; background: rgba(100,116,139,0.25); color: #cbd5e1;
  }
  .pstat.running { background: rgba(34,211,238,0.2); color: var(--cyan); }
  .pstat.winner { background: rgba(16,185,129,0.22); color: #6ee7b7; }
  .pstat.failed { background: rgba(244,63,94,0.22); color: #fda4af; }
  .pstat.done { background: rgba(59,130,246,0.2); color: #93c5fd; }
  .pstat.score-pos { background: rgba(16,185,129,0.18); color: #6ee7b7; }
  .pstat.score-neg { background: rgba(244,63,94,0.2); color: #fda4af; }
  .path-note { font-size: 11px; color: #cbd5e1; line-height: 1.35; }

  /* Right Sidebar: Recent Runs + Live Event Feed */
  .orch-side { display: flex; flex-direction: column; gap: 12px; }
  .side-box {
    background: rgba(10, 15, 29, 0.78); border: 1px solid rgba(148,163,184,0.14);
    border-radius: 12px; padding: 11px 12px; display: flex; flex-direction: column; gap: 8px;
  }
  .side-title { font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); display: flex; justify-content: space-between; align-items: center; }
  .run-list { display: flex; flex-direction: column; gap: 6px; max-height: 195px; overflow-y: auto; }
  .run-row {
    cursor: pointer; padding: 7px 9px; border-radius: 9px;
    background: rgba(15, 23, 42, 0.65); border: 1px solid rgba(148,163,184,0.12);
    display: flex; flex-direction: column; gap: 3px; transition: border-color 0.15s ease;
  }
  .run-row:hover { border-color: rgba(34,211,238,0.45); }
  .run-row.selected { border-color: var(--cyan); background: rgba(34,211,238,0.09); }
  .run-row-top { display: flex; align-items: center; justify-content: space-between; gap: 6px; font-size: 11.5px; font-variant-numeric: tabular-nums; }
  .run-row-sub { font-size: 10.5px; color: var(--muted); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }

  .ev-feed { display: flex; flex-direction: column; gap: 5px; max-height: 200px; overflow-y: auto; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 11px; }
  .ev-row { display: grid; grid-template-columns: 44px 48px 1fr; gap: 6px; align-items: baseline; line-height: 1.35; padding: 3px 4px; border-radius: 6px; background: rgba(15,23,42,0.45); }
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
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div class="brand">
      <div id="liveDot" class="logo-dot"></div>
      <div>
        <h1>BreadGin <span>· Live Engine Dashboard</span></h1>
        <div class="sub" id="subTitle">Connecting to native Rust + CUDA SM80 pipeline...</div>
      </div>
    </div>
    <div class="pills" id="featurePills"></div>
    <div class="controls">
      <button id="btnPause" class="btn" onclick="togglePause()">Pause</button>
      <button class="btn" onclick="resetTelemetry()">Reset</button>
    </div>
  </header>

  <!-- Hero KPI Strip -->
  <section class="kpi-grid">
    <div class="card">
      <div class="kpi-label">Live Decode Speed</div>
      <div class="kpi-val c-emerald"><span id="kDec">0.0</span><span class="kpi-unit">tok/s</span></div>
      <div class="kpi-sub">Peak: <b id="kPeak">0.0</b> · Last: <b id="kLastDec">0.0</b> tok/s</div>
    </div>
    <div class="card">
      <div class="kpi-label">Prefill &amp; TTFT</div>
      <div class="kpi-val c-cyan"><span id="kTtft">0.0</span><span class="kpi-unit">ms</span></div>
      <div class="kpi-sub">Last prefill: <b id="kPre">0</b> tok/s</div>
    </div>
    <div class="card">
      <div class="kpi-label" id="specKpiLabel">Speculative Decoding</div>
      <div class="kpi-val c-violet"><span id="kDfMean">0.00</span><span class="kpi-unit">tok/step</span></div>
      <div class="kpi-sub">Steps: <b id="kDfSteps">0</b> · Acc drafts: <b id="kDfAcc">0</b></div>
    </div>
    <div class="card">
      <div class="kpi-label">Prefix Cache Reuse</div>
      <div class="kpi-val c-amber"><span id="kCachePct">0.0</span><span class="kpi-unit">%</span></div>
      <div class="kpi-sub" id="kCacheSub">Live 0 · Ckpt0 0 · Ckpt1 0</div>
    </div>
    <div class="card">
      <div class="kpi-label">Active Slots &amp; Deep Mode</div>
      <div class="kpi-val"><span id="kActive">0</span><span class="kpi-unit" id="kSlotsMax">/ 4</span></div>
      <div class="kpi-sub">Reqs: <b id="kReqs">0</b> · Deep: <b id="kDeepReqs">0</b> (<b id="kDeepRef">0</b> syn)</div>
    </div>
    <div class="card">
      <div class="kpi-label">Tokens Processed</div>
      <div class="kpi-val"><span id="kGenTot">0</span><span class="kpi-unit">gen</span></div>
      <div class="kpi-sub">Cached: <b id="kCachedTot">0</b> · Vision: <b id="kVisImgs">0</b> img</div>
    </div>
  </section>

  <!-- Live Intelligence & Reasoning Orchestrator (-think / -pro / -verify / standard) -->
  <section class="card" id="orchSection">
    <div class="sec-head">
      <div>
        <div class="sec-title">
          Live Intelligence &amp; Reasoning Orchestrator
          <span id="orchLiveBadge" class="stage-badge">standby</span>
        </div>
        <div class="sec-sub">Real-time view of test-time scaling logic: GPU KV clones, parallel 2-path racing, consensus skips, anti-loop scoring, Live-KV judges &amp; sandboxed self-debug repair</div>
      </div>
      <div class="controls">
        <button id="btnAutoFollow" class="btn active" onclick="toggleAutoFollow()">Auto-Follow Live</button>
        <button id="btnBlueprints" class="btn" onclick="toggleBlueprints()">How Modes Work</button>
      </div>
    </div>

    <!-- 4-Mode Counter Strip (click any mode to inspect its architecture blueprint) -->
    <div class="orch-mode-grid" id="orchModeGrid"></div>

    <!-- Collapsible Educational Architecture Blueprint -->
    <div class="blueprint-box" id="blueprintBox"></div>

    <!-- Active/Selected Run Visualizer + Recent Runs & Decision Stream -->
    <div class="orch-body">
      <div id="orchMainView" class="run-stage-card">
        <div class="sec-sub">Waiting for requests… Send a prompt to <b>glm-5.3-flash</b>, <b>-think</b>, <b>-pro</b>, or <b>-verify</b> (or click a mode card above to inspect its logic blueprint).</div>
      </div>
      <div class="orch-side">
        <div class="side-box">
          <div class="side-title">
            <span>Active &amp; Recent Runs</span>
            <span id="runCountMeta">0</span>
          </div>
          <div class="run-list" id="orchRunList">
            <div class="sec-sub">No runs recorded yet.</div>
          </div>
        </div>
        <div class="side-box">
          <div class="side-title">
            <span>Live Logic Decision Feed</span>
            <span id="evCountMeta">0 events</span>
          </div>
          <div class="ev-feed" id="orchEventFeed">
            <div class="sec-sub">Decisions (KV clones, consensus fast-paths, sandbox evals, repairs) appear here in real time.</div>
          </div>
        </div>
      </div>
    </div>
  </section>

  <!-- 4-GPU Pipeline & Animated Layer Activation Flow -->
  <section class="card">
    <div class="sec-head">
      <div>
        <div class="sec-title"><span id="dimsTopology">4-GPU</span> Neural Pipeline &amp; Live Layer Activations (<span id="dimsLayers">45 Layers</span>)</div>
        <div class="sec-sub" id="pipeSub">Real-time stage waves across KDA linear attention, DSA sparse MLA, 288-expert MoE, Vision ViT &amp; DFlash2</div>
      </div>
      <div class="legend">
        <span><i class="swatch" style="background:rgba(34,211,238,0.55)"></i>Prefill Wave</span>
        <span><i class="swatch" style="background:rgba(16,185,129,0.55)"></i>Decode Wave</span>
        <span><i class="swatch" style="background:rgba(59,130,246,0.55)"></i>DSA Sparse Attn</span>
        <span><i class="swatch" style="background:rgba(245,158,11,0.55)"></i>Dense MLP / Vision</span>
        <span><i class="swatch" style="background:rgba(167,139,250,0.55)"></i><span id="specLegend">Spec Drafter</span></span>
      </div>
    </div>
    <div class="pipe-row" id="pipeRow"></div>
  </section>

  <!-- Live MoE Expert Heatmap + Hottest Experts -->
  <section class="split-main">
    <div class="card">
      <div class="sec-head">
        <div>
          <div class="sec-title">MoE Routed Expert Matrix (<span id="dimsMoe">42 Layers × 288 Experts</span>)</div>
          <div class="sec-sub">GPU-native zero-sync atomic counters inside CUDA Graphs · Hover any cell to inspect</div>
        </div>
        <div class="controls">
          <button id="modeLive" class="btn active" onclick="setHeatMode('live')">Live Pulse</button>
          <button id="modeCum" class="btn" onclick="setHeatMode('cum')">Cumulative</button>
        </div>
      </div>
      <div class="canvas-box">
        <canvas id="expertCanvas"></canvas>
      </div>
      <div class="legend" style="margin-top:8px; justify-content:space-between;">
        <span id="dimsAxes">X-axis: Experts E0 → E287 · Y-axis: Routed Layers L3 → L44</span>
        <span id="heatMeta">Waiting for expert routing activity...</span>
      </div>
    </div>

    <div class="card">
      <div class="sec-head">
        <div>
          <div class="sec-title" id="topExpTitle">Top Active Experts (Live)</div>
          <div class="sec-sub">Hottest layer/expert pairs firing across the 4 GPUs</div>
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
          <div class="sec-sub">Aggregate decode tok/s (emerald) &amp; prefill tok/s (cyan)</div>
        </div>
      </div>
      <canvas id="speedCanvas"></canvas>
    </div>

    <div class="card">
      <div class="sec-head">
        <div>
          <div class="sec-title">Concurrent KV Slots &amp; Prefix Cache State</div>
          <div class="sec-sub">Live, Prompt-End (Ckpt[0]) &amp; System+Tools (Ckpt[1]) snapshots per slot</div>
        </div>
      </div>
      <div class="slot-list" id="slotList"></div>
    </div>
  </section>
</div>

<div id="tooltip" class="tooltip"></div>

<script>
let paused = false;
let heatMode = 'live';
let lastData = null;
// Smooth phosphor decay buffer for Live Pulse mode (42 x 288 floats in 0..1)
let glowBuf = null;
let hoverCell = null;
let autoFollowLive = true;
let selectedRunId = null;
let showBlueprints = false;
let selectedBlueprint = 'PRO';

const MODE_BLUEPRINTS = {
  STANDARD: {
    name: 'glm-5.3-flash (Standard)',
    nodes: ['Prompt + Prefix Cache', 'Single-Pass Decode (DFlash2 K=7)', 'Adaptive Think Budget + Spiral Guard', 'Stream Response'],
    desc: 'Fastest single-pass path. Reuses Live / Ckpt[0] / Ckpt[1] KV snapshots, runs lossless DFlash2 K=7 block-diffusion speculation when greedy, and reserves answer tokens via the Adaptive Thinking-Budget Controller.'
  },
  THINK: {
    name: 'glm-5.3-flash-think (Self-Verify & Refine)',
    nodes: ['Pass 1 Greedy DFlash2', 'Tools? → Anti-Loop Score (≥20 OK / <20 Ckpt[0] Retry)', 'No Tools? → Pass 2 Live-KV Edge-Case Audit', 'Clean Merge (Zero Meta-Leak)'],
    desc: 'For pure coding/chat, reuses Pass 1’s Live KV cache (~100ms prefill) to audit off-by-one/edge cases and merges the refined answer with Pass 1’s authentic reasoning. In agent tool loops, detects duplicate tool calls and resamples cleanly from Ckpt[0].'
  },
  PRO: {
    name: 'glm-5.3-flash-pro (Parallel Differential Synthesis)',
    nodes: ['Single Prefill', '<0.5ms GPU KV+KDA Clone', '2-Path Parallel Race (Greedy vs Diverse)', 'Smart Consensus (\\boxed{} / Code / Tools)? → Fast-Path!', 'Diverged → Anti-Loop/1-Tok Selector OR Live-KV Judge'],
    desc: 'Prefills once, clones exact DSA+KDA+DFlash2 state in <0.5ms D2D to a sibling slot, and decodes 2 independent trajectories concurrently. Semantic consensus (exact tool calls, normalized \\boxed{} math answers, or identical fenced code blocks) skips the Judge immediately; divergent paths invoke a Live-KV cross-examining Judge or ~25ms silent 1-token selector on Ckpt[0].'
  },
  VERIFY: {
    name: 'glm-5.3-flash-verify (Hardened Execution-in-the-Loop)',
    nodes: ['Prefill + <0.5ms KV Clone', 'R1 Parallel 2-Path Code Gen', 'Kernel-Hardened Sandbox (Landlock + Seccomp + rlimit)', '100% Green? → Early Exit!', 'Else → Live-KV Self-Debug Repair (R2..N)'],
    desc: 'Generates 2 parallel candidate solutions and runs both inside a kernel-enforced Linux sandbox (Landlock LSM filesystem/TCP allowlist + Seccomp-BPF network/syscall deny-list + rlimits + killpg). Any 100% pass exits immediately; failures feed exact compiler/WA/TLE diffs back into prefix-cached Live-KV repair rounds.'
  }
};

function esc(s) {
  if (s === null || s === undefined) return '';
  return String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}

function fmtMs(ms) {
  if (ms === null || ms === undefined) return '';
  if (ms < 1000) return `${Math.round(ms)}ms`;
  return `${(ms / 1000).toFixed(2)}s`;
}

function fmtAgo(tsMs, nowMs) {
  const s = Math.max(0, Math.floor((nowMs - tsMs) / 1000));
  if (s < 60) return `${s}s`;
  const m = Math.floor(s / 60);
  if (m < 60) return `${m}m`;
  return `${Math.floor(m / 60)}h`;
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
  if (showBlueprints && selectedBlueprint === modeKey) {
    showBlueprints = false;
  } else {
    selectedBlueprint = modeKey;
    showBlueprints = true;
  }
  document.getElementById('btnBlueprints').classList.toggle('active', showBlueprints);
  renderBlueprintBox();
  if (lastData) renderOrchModeTiles(lastData.orchestration);
}

function selectRun(runId) {
  selectedRunId = runId;
  autoFollowLive = false;
  document.getElementById('btnAutoFollow').classList.remove('active');
  if (lastData) renderOrchestrator(lastData);
}

function renderBlueprintBox() {
  const box = document.getElementById('blueprintBox');
  if (!box) return;
  box.classList.toggle('open', showBlueprints);
  if (!showBlueprints) return;
  const bp = MODE_BLUEPRINTS[selectedBlueprint] || MODE_BLUEPRINTS.PRO;
  const flowHtml = bp.nodes.map((n, i) =>
    `<span class="bp-node">${esc(n)}</span>${i < bp.nodes.length - 1 ? '<span class="bp-arrow">→</span>' : ''}`
  ).join('');
  box.innerHTML = `
    <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap;">
      <div style="display:flex;align-items:center;gap:8px;">
        <span class="mbadge ${selectedBlueprint}">${selectedBlueprint}</span>
        <b style="font-size:12.5px;">${esc(bp.name)}</b>
      </div>
      <span style="font-size:11px;color:var(--muted);">Zero-hot-path telemetry · click another mode card to compare</span>
    </div>
    <div class="bp-flow">${flowHtml}</div>
    <div class="bp-desc">${esc(bp.desc)}</div>
  `;
}

function renderOrchModeTiles(o) {
  const el = document.getElementById('orchModeGrid');
  if (!el || !o) return;
  const st = o.stats;
  const tiles = [
    {
      key: 'STANDARD',
      label: 'glm-5.3-flash',
      count: st.standard_reqs,
      meta: `Single-pass DFlash2 · adaptive think cap`
    },
    {
      key: 'THINK',
      label: '-think · Self-Verify',
      count: st.think_reqs,
      meta: `Audits & recoveries: ${fmtNum(st.agent_recoveries)} recov`
    },
    {
      key: 'PRO',
      label: '-pro · Parallel Synth',
      count: st.pro_reqs,
      meta: `${fmtNum(st.kv_clones)} KV clones · ${fmtNum(st.consensus_skips)} consensus · ${fmtNum(st.judge_syntheses)} synth · ${fmtNum(st.agent_score_picks + st.agent_selector_calls)} agent`
    },
    {
      key: 'VERIFY',
      label: '-verify · Exec Sandbox',
      count: st.verify_reqs,
      meta: `R1 green: ${fmtNum(st.verify_pass_r1)} · Repaired: ${fmtNum(st.verify_pass_repaired)} · ${fmtNum(st.sandbox_runs)} sandboxes`
    }
  ];
  el.innerHTML = tiles.map(t => `
    <button type="button" class="mode-tile ${showBlueprints && selectedBlueprint === t.key ? 'selected' : ''}" onclick="selectBlueprintMode('${t.key}')">
      <div class="mode-tile-top">
        <span class="mbadge ${t.key}">${t.key}</span>
        <span class="mode-count">${fmtNum(t.count)}</span>
      </div>
      <div style="font-size:12px;font-weight:600;color:var(--text);">${esc(t.label)}</div>
      <div class="mode-meta">${esc(t.meta)}</div>
    </button>
  `).join('');
}

function stageIcon(status) {
  switch (status) {
    case 'active': return '●';
    case 'pass': return '✓';
    case 'done': return '✓';
    case 'skipped': return '↷';
    case 'warn': return '⚠';
    case 'fail': return '✕';
    default: return '○';
  }
}

function renderOrchestrator(d) {
  const o = d.orchestration;
  if (!o) return;
  renderOrchModeTiles(o);
  renderBlueprintBox();

  const active = o.active_runs || [];
  const recent = o.recent_runs || [];
  const allRuns = [...active, ...recent];

  // Header live badge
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

  // Pick which run to display in the main inspector
  let curRun = null;
  if (autoFollowLive) {
    curRun = active[0] || recent[0] || null;
  } else if (selectedRunId !== null) {
    curRun = allRuns.find(r => r.run_id === selectedRunId) || active[0] || recent[0] || null;
  } else {
    curRun = active[0] || recent[0] || null;
  }

  // Main inspector card
  const mainEl = document.getElementById('orchMainView');
  if (!curRun) {
    mainEl.className = 'run-stage-card';
    mainEl.innerHTML = `<div class="sec-sub">Waiting for requests… Send a prompt to <b>${esc(d.model_name)}</b>, <b>-think</b>, <b>-pro</b>, or <b>-verify</b> — or click any mode card above to explore its architecture blueprint.</div>`;
  } else {
    const isRun = curRun.status === 'running';
    mainEl.className = 'run-stage-card' + (isRun ? ' is-running' : '');
    const cacheStr = curRun.prompt_tokens > 0
      ? `${fmtNum(curRun.cached_tokens)}/${fmtNum(curRun.prompt_tokens)} cached`
      : 'preparing';
    const thinkStr = curRun.think_budget === 0
      ? 'uncapped (spiral-guard)'
      : (curRun.think_budget ? `${fmtNum(curRun.think_budget)} think cap` : 'no cap');
    const verifyMeta = curRun.mode === 'execution-verify'
      ? `<span class="pill on">${esc(curRun.language || 'auto')} · ${esc(curRun.tests_spec || 'checks')} · R${curRun.round}/${curRun.max_rounds}</span>`
      : '';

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
      const tps = p.elapsed_ms > 150 && p.tokens_generated > 0
        ? (p.tokens_generated / (p.elapsed_ms / 1000)).toFixed(1) + ' tok/s'
        : '';
      const scorePill = p.score !== null && p.score !== undefined
        ? `<span class="pstat ${p.score >= 20 ? 'score-pos' : 'score-neg'}">Score ${p.score >= 0 ? '+' : ''}${p.score}</span>`
        : '';
      const testPill = p.test_total !== null && p.test_total !== undefined
        ? `<span class="pstat ${p.test_status === 'PASS' ? 'winner' : 'failed'}">${p.test_passed ?? 0}/${p.test_total} ${esc(p.test_status || '')}</span>`
        : '';
      const slotPill = p.slot_id !== null && p.slot_id !== undefined
        ? `<span class="pstat">Slot ${p.slot_id}</span>`
        : '';
      const statusLabel = p.status === 'winner' ? '★ WINNER' : p.status.toUpperCase();
      const budgetPct = p.think_budget && p.think_budget > 0
        ? Math.min(100, (p.tokens_generated / (p.think_budget + 1024)) * 100)
        : (p.tokens_generated > 0 ? Math.min(100, Math.log10(p.tokens_generated + 10) * 28) : 0);
      return `<div class="path-card ${esc(p.status)}">
        <div class="path-head">
          <span>${esc(p.label)}</span>
          <div class="path-pills">
            ${slotPill}
            ${scorePill}
            ${testPill}
            <span class="pstat ${esc(p.status)}">${esc(statusLabel)}</span>
          </div>
        </div>
        <div class="hw-meta">
          <span>${esc(p.sampling_desc)}${p.think_budget ? ' · cap ' + fmtNum(p.think_budget) : ''}</span>
          <span><b>${fmtNum(p.tokens_generated)} tok</b> · ${fmtMs(p.elapsed_ms)}${tps ? ' · ' + tps : ''}</span>
        </div>
        <div class="bar-bg">
          <div class="bar-fill" style="width:${budgetPct.toFixed(1)}%;background:${p.status === 'winner' ? 'linear-gradient(90deg,var(--emerald),var(--cyan))' : p.status === 'failed' ? 'var(--rose)' : 'linear-gradient(90deg,var(--violet),var(--cyan))'};"></div>
        </div>
        ${p.note ? `<div class="path-note">${esc(p.note)}</div>` : ''}
      </div>`;
    }).join('');

    const bannerCls = isRun ? '' : (curRun.status === 'error' ? 'error' : 'done');
    const dotCls = isRun ? 'pulse' : (curRun.status === 'error' ? 'error' : 'done');
    const bannerTxt = isRun ? curRun.current_phase : (curRun.outcome || curRun.current_phase);

    mainEl.innerHTML = `
      <div class="run-head">
        <div class="run-title-grp">
          <b>#${curRun.run_id}</b>
          <span class="mbadge ${esc(curRun.mode_badge)}">${esc(curRun.mode_badge)}</span>
          <span style="font-weight:600;color:#dbeafe;">${esc(curRun.model)}</span>
          <span class="pill ${curRun.has_tools ? 'amber' : 'on'}">${curRun.has_tools ? 'Agent Tools' : 'Pure Code/Chat'}</span>
          ${verifyMeta}
        </div>
        <div class="run-meta-grp">
          <span>Effort: <b>${esc(curRun.effort)}</b> (${esc(thinkStr)})</span>
          <span>KV: <b>${cacheStr}</b></span>
          <span>Out: <b>${fmtNum(curRun.completion_tokens)} tok</b></span>
          <span>Time: <b>${fmtMs(curRun.elapsed_ms)}</b></span>
        </div>
      </div>
      ${curRun.prompt_preview ? `<div class="run-prompt" title="${esc(curRun.prompt_preview)}">❯ ${esc(curRun.prompt_preview)}</div>` : ''}
      <div class="phase-banner ${bannerCls}">
        <span class="phase-dot ${dotCls}"></span>
        <span>${esc(bannerTxt)}</span>
      </div>
      <div class="stage-flow">${stagesHtml}</div>
      ${pathsHtml ? `<div class="paths-grid">${pathsHtml}</div>` : ''}
    `;
  }

  // Recent Runs Sidebar
  document.getElementById('runCountMeta').textContent = `${active.length} live · ${recent.length} recent`;
  const runListEl = document.getElementById('orchRunList');
  if (!allRuns.length) {
    runListEl.innerHTML = '<div class="sec-sub">No runs recorded yet.</div>';
  } else {
    runListEl.innerHTML = allRuns.map(r => {
      const sel = curRun && curRun.run_id === r.run_id;
      const liveMark = r.status === 'running' ? '<span style="color:var(--cyan);font-weight:800;">● LIVE</span>' : fmtMs(r.elapsed_ms);
      return `<div class="run-row ${sel ? 'selected' : ''}" onclick="selectRun(${r.run_id})">
        <div class="run-row-top">
          <div style="display:flex;align-items:center;gap:6px;">
            <b>#${r.run_id}</b>
            <span class="mbadge ${esc(r.mode_badge)}">${esc(r.mode_badge)}</span>
            ${r.has_tools ? '<span style="font-size:10px;color:var(--amber);">tools</span>' : ''}
          </div>
          <span style="color:var(--muted);">${liveMark} · ${fmtNum(r.completion_tokens)} tok</span>
        </div>
        <div class="run-row-sub">${esc(r.status === 'running' ? r.current_phase : (r.outcome || r.prompt_preview))}</div>
      </div>`;
    }).join('');
  }

  // Live Logic Decision Feed
  const evs = o.events || [];
  document.getElementById('evCountMeta').textContent = `${evs.length} events`;
  const evEl = document.getElementById('orchEventFeed');
  if (!evs.length) {
    evEl.innerHTML = '<div class="sec-sub">Decisions appear here as requests execute.</div>';
  } else {
    evEl.innerHTML = evs.slice(0, 30).map(ev => `
      <div class="ev-row">
        <span class="ev-time">${fmtAgo(ev.ts_ms, d.now_ms)}</span>
        <span class="ev-tag ${esc(ev.kind)}">${esc(ev.kind)}</span>
        <span class="ev-msg"><b style="color:var(--muted);">#${ev.run_id}</b> ${esc(ev.message)}</span>
      </div>
    `).join('');
  }
}

function fmtNum(n) {
  if (n >= 1e6) return (n / 1e6).toFixed(2) + 'M';
  if (n >= 1e3) return (n / 1e3).toFixed(1) + 'K';
  return String(Math.round(n));
}

function fmtUptime(s) {
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), sec = s % 60;
  return (h > 0 ? h + 'h ' : '') + m + 'm ' + sec + 's';
}

function setHeatMode(m) {
  heatMode = m;
  document.getElementById('modeLive').classList.toggle('active', m === 'live');
  document.getElementById('modeCum').classList.toggle('active', m === 'cum');
  document.getElementById('topExpTitle').textContent = m === 'live' ? 'Top Active Experts (Live)' : 'Top Active Experts (Cumulative)';
  if (lastData) renderTopExperts(lastData);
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
    glowBuf = null;
    selectedRunId = null;
    autoFollowLive = true;
    document.getElementById('btnAutoFollow').classList.add('active');
    await poll();
  } catch (e) {}
}

function renderPipeline(d) {
  const row = document.getElementById('pipeRow');
  const hwMap = {};
  (d.gpus || []).forEach(g => { hwMap[g.index] = g; });
  const layersByGpu = [[], [], [], []];
  (d.layers || []).forEach(l => {
    if (l.gpu_id >= 0 && l.gpu_id < 4) layersByGpu[l.gpu_id].push(l);
  });

  let html = '';
  d.stages.forEach((st, idx) => {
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
      const vitLabel = (d.spec_label === 'MTP-3') ? 'Pixtral ViT (30L BF16)' : 'Vision ViT (24L BF16)';
      modHtml += `<div class="mod-pill ${d.vision_active_now ? 'lit-amber' : ''}">
        <span>${vitLabel}</span>
        <span>${d.vision_images_encoded} img · ${d.vision_last_ms.toFixed(1)} ms</span>
      </div>`;
    }
    if (st.has_dflash2) {
      const specModLabel = (d.spec_label === 'MTP-3') ? 'MTP-3 Drafter (1L, K=3)' : 'DFlash2 Drafter (5L, K=7)';
      modHtml += `<div class="mod-pill ${d.dflash2_active_now ? 'lit-violet' : ''}">
        <span>${specModLabel}</span>
        <span>${d.dflash2_mean_tok_per_step.toFixed(2)} tok/step</span>
      </div>`;
    }

    const tiles = layersByGpu[st.gpu_id].map((l, li) => {
      const attnUp = (l.attn_type || '').toUpperCase();
      const mlpLow = (l.mlp_type || '').toLowerCase();
      const cls = [
        'ltile',
        attnUp === 'DSA' ? 'dsa' : '',
        mlpLow === 'dense' ? 'dense' : '',
        pulseCls
      ].filter(Boolean).join(' ');
      const title = `Layer L${l.layer_idx} · GPU ${l.gpu_id} · ${attnUp} + ${l.mlp_type}${l.n_experts ? ' (' + l.n_experts + 'E)' : ''}`;
      return `<div class="${cls}" style="--li:${li}" title="${title}">
        <div class="lid">L${l.layer_idx}</div>
        <div class="ltag">${attnUp}</div>
      </div>`;
    }).join('');

    html += `<div class="gpu-card ${cardCls}">
      <div class="gpu-top">
        <div class="gpu-title">GPU ${st.gpu_id} <span style="color:var(--muted);font-weight:500">L${st.layer_start}..L${st.layer_end - 1}</span></div>
        <span class="stage-badge ${st.phase}">${st.phase}${st.active_now && st.last_batch_s ? ' · S=' + st.last_batch_s : ''}</span>
      </div>
      ${modHtml}
      <div class="layer-grid">${tiles}</div>
      <div>
        <div class="hw-meta">
          <span>VRAM ${vramUsed} / ${vramTot} GiB</span>
          <span>Util ${util}% · ${temp}°C · ${power}</span>
        </div>
        <div class="bar-bg" style="margin-top:5px;">
          <div class="bar-fill" style="width:${vramPct.toFixed(1)}%;background:linear-gradient(90deg,var(--blue),var(--cyan));"></div>
        </div>
      </div>
      <div class="hw-meta">
        <span>Step: <b>${st.last_step_ms.toFixed(2)} ms</b></span>
        <span>Tokens: <b>${fmtNum(st.tokens_processed)}</b></span>
      </div>
    </div>`;

    if (idx < d.stages.length - 1) {
      const nextSt = d.stages[idx + 1];
      const flow = st.active_now || nextSt.active_now;
      const linkCls = flow ? (st.phase === 'decode' || nextSt.phase === 'decode' ? 'flowing-decode' : 'flowing') : '';
      html += `<div class="pipe-link ${linkCls}"><div class="pipe-rail"></div></div>`;
    }
  });
  row.innerHTML = html;
}

function renderTopExperts(d) {
  const list = heatMode === 'live'
    ? (d.experts.top_live.length ? d.experts.top_live : d.experts.top_total)
    : d.experts.top_total;
  const el = document.getElementById('topExpList');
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
  el.innerHTML = d.slots.map(s => {
    const pct = s.max_seq > 0 ? Math.min(100, (s.seq_len / s.max_seq) * 100) : 0;
    const busy = s.phase !== 'idle';
    return `<div class="slot-item ${busy ? 'busy' : ''}">
      <div class="slot-head">
        <div><b>Slot ${s.slot_id}</b> &nbsp;<span class="stage-badge ${s.phase}">${s.phase}</span></div>
        <div style="color:var(--muted);font-variant-numeric:tabular-nums;">
          ${s.cur_k > 0 ? 'K=' + s.cur_k + ' · ' : ''}${s.decode_tps > 0 ? '<b style="color:var(--emerald)">' + s.decode_tps.toFixed(1) + ' tok/s</b>' : '—'}
        </div>
      </div>
      <div class="hw-meta">
        <span>KV ${fmtNum(s.seq_len)} / ${fmtNum(s.max_seq)} (${pct.toFixed(1)}%)</span>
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
  // t in 0..1 -> smooth neon indigo -> cyan -> emerald -> amber -> white
  if (t <= 0.001) return [10, 15, 30];
  if (t < 0.35) {
    const u = t / 0.35;
    return [Math.round(14 + 20 * u), Math.round(30 + 181 * u), Math.round(70 + 168 * u)];
  }
  if (t < 0.7) {
    const u = (t - 0.35) / 0.35;
    return [Math.round(34 + 211 * u), Math.round(211 - 53 * u), Math.round(238 - 227 * u)];
  }
  const u = (t - 0.7) / 0.3;
  return [Math.round(245 + 10 * u), Math.round(158 + 97 * u), Math.round(11 + 235 * u)];
}

function drawExpertCanvas() {
  const c = document.getElementById('expertCanvas');
  if (!c || !lastData || !lastData.experts) return;
  const ex = lastData.experts;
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

  if (!glowBuf || glowBuf.length !== nl) {
    glowBuf = Array.from({ length: nl }, () => new Float32Array(ne));
  }

  // Smooth exponential fade for Live Pulse mode
  if (heatMode === 'live') {
    for (let r = 0; r < nl; r++) {
      const row = glowBuf[r];
      for (let e = 0; e < ne; e++) row[e] *= 0.91;
    }
  }

  const maxTot = Math.max(1, ex.total_max);
  for (let r = 0; r < nl; r++) {
    const y = padT + r * ch;
    for (let e = 0; e < ne; e++) {
      let t = 0;
      if (heatMode === 'live') {
        const g = glowBuf[r][e];
        const base = ex.cumulative[r][e] > 0 ? Math.sqrt(ex.cumulative[r][e] / maxTot) * 0.22 : 0;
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

  const layerIds = (ex.layer_ids && ex.layer_ids.length === nl)
    ? ex.layer_ids
    : Array.from({ length: nl }, (_, i) => ex.first_layer + i);
  const gpuOfLayer = l => {
    for (const st of (lastData.stages || [])) {
      if (l >= st.layer_start && l < st.layer_end) return st.gpu_id;
    }
    return 0;
  };

  // GPU stage horizontal dividers
  ctx.strokeStyle = 'rgba(148,163,184,0.28)';
  ctx.lineWidth = Math.max(1, dpr);
  const yTicks = [0];
  for (let r = 1; r < nl; r++) {
    if (gpuOfLayer(layerIds[r]) !== gpuOfLayer(layerIds[r - 1])) {
      const y = padT + r * ch;
      ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(W - padR, y); ctx.stroke();
      yTicks.push(r);
    }
  }
  if (nl > 1) yTicks.push(nl - 1);

  // Axis labels
  ctx.fillStyle = '#8b9bb8';
  ctx.font = `${Math.round(10 * dpr)}px ui-monospace, SFMono-Regular, monospace`;
  ctx.textAlign = 'right';
  yTicks.forEach(r => {
    ctx.fillText('L' + layerIds[r], padL - 5 * dpr, padT + (r + 0.75) * ch);
  });
  ctx.textAlign = 'center';
  const xTicks = [0, Math.floor(ne / 4), Math.floor(ne / 2), Math.floor((3 * ne) / 4), ne - 1];
  xTicks.forEach(e => {
    ctx.fillText('E' + e, padL + (e + 0.5) * cw, H - 4 * dpr);
  });

  // Hover highlight
  if (hoverCell) {
    ctx.strokeStyle = '#ffffff';
    ctx.lineWidth = 1.5 * dpr;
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

  // Gridlines
  ctx.strokeStyle = 'rgba(148,163,184,0.12)';
  ctx.fillStyle = '#8b9bb8';
  ctx.font = `${Math.round(10 * dpr)}px ui-monospace, monospace`;
  ctx.textAlign = 'right';
  for (let i = 0; i <= 4; i++) {
    const y = padT + (gh * i) / 4;
    ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(W - padR, y); ctx.stroke();
    const val = maxDec * (1 - i / 4);
    ctx.fillText(val.toFixed(0), padL - 6 * dpr, y + 3 * dpr);
  }
  if (hist.length < 2) return;

  // Decode area + stroke
  const stepX = gw / Math.max(1, hist.length - 1);
  ctx.beginPath();
  hist.forEach((p, i) => {
    const x = padL + i * stepX;
    const y = padT + gh * (1 - Math.min(1, p.decode_tps / maxDec));
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  });
  ctx.strokeStyle = '#10b981';
  ctx.lineWidth = 2.2 * dpr;
  ctx.stroke();

  ctx.lineTo(padL + (hist.length - 1) * stepX, padT + gh);
  ctx.lineTo(padL, padT + gh);
  ctx.closePath();
  const grad = ctx.createLinearGradient(0, padT, 0, padT + gh);
  grad.addColorStop(0, 'rgba(16,185,129,0.32)');
  grad.addColorStop(1, 'rgba(16,185,129,0.0)');
  ctx.fillStyle = grad;
  ctx.fill();

  // Prefill normalized indicator pulses (cyan)
  const maxPre = Math.max(500, ...hist.map(p => p.prefill_tps));
  ctx.beginPath();
  hist.forEach((p, i) => {
    const x = padL + i * stepX;
    const y = padT + gh * (1 - Math.min(1, (p.prefill_tps / maxPre) * 0.9));
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  });
  ctx.strokeStyle = 'rgba(34,211,238,0.75)';
  ctx.lineWidth = 1.5 * dpr;
  ctx.stroke();
}

// Config-driven dims text: replace the static GLM defaults (45 layers /
// 42x288) with the loaded engine's actual topology. Works for any family.
function updateDims(d) {
  const topo = document.getElementById('dimsTopology');
  if (topo && Array.isArray(d.gpus) && d.gpus.length) {
    topo.textContent = `${d.gpus.length}-GPU (${d.gpus[0].name})`;
  }
  const ex = d.experts;
  if (ex && ex.num_layers && ex.num_experts) {
    const layers = document.getElementById('dimsLayers');
    if (layers && Array.isArray(d.layers)) layers.textContent = `${d.layers.length} Layers`;
    const moe = document.getElementById('dimsMoe');
    if (moe) moe.textContent = `${ex.num_layers} Layers × ${ex.num_experts} Experts`;
    const firstL = (ex.layer_ids && ex.layer_ids.length) ? ex.layer_ids[0] : ex.first_layer;
    const lastL = (ex.layer_ids && ex.layer_ids.length) ? ex.layer_ids[ex.layer_ids.length - 1] : (ex.first_layer + ex.num_layers - 1);
    const axes = document.getElementById('dimsAxes');
    if (axes) axes.textContent = `X-axis: Experts E0 → E${ex.num_experts - 1} · Y-axis: Routed Layers L${firstL} → L${lastL}`;
  }
}

function updateUI(d) {
  lastData = d;
  updateDims(d);
  document.getElementById('liveDot').classList.toggle('busy', d.active_requests > 0);
  document.getElementById('subTitle').textContent =
    `${d.model_name} · ${d.num_slots} slots × ${fmtNum(d.max_seq_len)} ctx (${fmtNum(d.total_kv_tokens)} KV) · Uptime ${fmtUptime(d.uptime_s)}`;

  const sb = d.sandbox;
  const sbPill = sb
    ? (sb.enabled
        ? `<span class="pill on" title="Kernel-enforced sandbox isolation for -verify">Sandbox: ${esc(sb.label)}</span>`
        : `<span class="pill amber" title="Code execution sandbox disabled (--sandbox off)">Sandbox: Disabled</span>`)
    : '';
  const specLbl = d.spec_label || 'DFlash2 K=7';
  document.getElementById('specKpiLabel').textContent = `${specLbl} Speculation`;
  document.getElementById('specLegend').textContent = `${specLbl} Drafter`;
  if (d.arch_subtitle) {
    document.getElementById('pipeSub').textContent = d.arch_subtitle;
  }
  document.getElementById('featurePills').innerHTML = [
    `<span class="pill on">Tool Calling</span>`,
    `<span class="pill on">Prefix Cache</span>`,
    `<span class="pill on">-think Self-Verify</span>`,
    `<span class="pill violet">-pro Parallel Synth</span>`,
    sbPill,
    d.dflash2_enabled ? `<span class="pill violet">${esc(specLbl)}</span>` : '',
    d.vision_enabled ? `<span class="pill amber">Vision ViT</span>` : '',
  ].join('');

  document.getElementById('kDec').textContent = d.live_decode_tps.toFixed(1);
  document.getElementById('kPeak').textContent = d.peak_decode_tps.toFixed(1);
  document.getElementById('kLastDec').textContent = d.last_decode_tps.toFixed(1);
  document.getElementById('kTtft').textContent = d.last_ttft_ms.toFixed(1);
  document.getElementById('kPre').textContent = fmtNum(d.last_prefill_tps);
  document.getElementById('kDfMean').textContent = d.dflash2_mean_tok_per_step.toFixed(2);
  document.getElementById('kDfSteps').textContent = fmtNum(d.dflash2_steps);
  document.getElementById('kDfAcc').textContent = fmtNum(d.dflash2_accepted_drafts);

  const cachePct = d.total_prompt_tokens > 0 ? (d.total_cached_tokens / d.total_prompt_tokens) * 100 : 0;
  document.getElementById('kCachePct').textContent = cachePct.toFixed(1);
  document.getElementById('kCacheSub').textContent =
    `Live ${d.cache_hits_live} · Ckpt0 ${d.cache_hits_ckpt0} · Ckpt1 ${d.cache_hits_ckpt1}`;

  document.getElementById('kActive').textContent = d.active_requests;
  document.getElementById('kSlotsMax').textContent = `/ ${d.num_slots}`;
  document.getElementById('kReqs').textContent = fmtNum(d.total_requests);
  document.getElementById('kDeepReqs').textContent = fmtNum(d.deep_requests || 0);
  document.getElementById('kDeepRef').textContent = fmtNum(d.deep_refinements || 0);
  document.getElementById('kGenTot').textContent = fmtNum(d.total_generated_tokens);
  document.getElementById('kCachedTot').textContent = fmtNum(d.total_cached_tokens);
  document.getElementById('kVisImgs').textContent = d.vision_images_encoded;

  // Inject fresh delta flashes into phosphor glowBuf
  const ex = d.experts;
  if (ex && ex.num_layers > 0) {
    if (!glowBuf || glowBuf.length !== ex.num_layers || glowBuf[0].length !== ex.num_experts) {
      glowBuf = Array.from({ length: ex.num_layers }, () => new Float32Array(ex.num_experts));
    }
    const dMax = Math.max(1, ex.delta_max);
    let firingNow = 0;
    for (let r = 0; r < ex.num_layers; r++) {
      for (let e = 0; e < ex.num_experts; e++) {
        const dv = ex.delta[r][e];
        if (dv > 0) {
          firingNow++;
          glowBuf[r][e] = Math.min(1.0, Math.max(glowBuf[r][e], 0.45 + 0.55 * Math.sqrt(dv / dMax)));
        }
      }
    }
    document.getElementById('heatMeta').textContent =
      firingNow > 0
        ? `Live firing: ${firingNow} layer-expert pairs · Max delta +${ex.delta_max} · Max total ${fmtNum(ex.total_max)}`
        : `Total max hits/expert: ${fmtNum(ex.total_max)} · Idle`;
  }

  renderOrchestrator(d);
  renderPipeline(d);
  renderTopExperts(d);
  renderSlots(d);
  drawSpeedChart(d);
}

// Interactive tooltip on MoE Expert Canvas
const expCanvas = document.getElementById('expertCanvas');
const tip = document.getElementById('tooltip');
expCanvas.addEventListener('mousemove', ev => {
  if (!lastData || !lastData.experts) return;
  const ex = lastData.experts;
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
  let gpu = 0;
  for (const st of (lastData.stages || [])) {
    if (layer >= st.layer_start && layer < st.layer_end) { gpu = st.gpu_id; break; }
  }
  tip.innerHTML = `<b>Layer L${layer} · Expert E${e}</b> (GPU ${gpu})<br/>Live delta: <b style="color:var(--cyan)">+${ex.delta[r][e]}</b><br/>Total hits: <b>${ex.cumulative[r][e]}</b>`;
  tip.style.left = (ev.clientX + 14) + 'px';
  tip.style.top = (ev.clientY + 14) + 'px';
  tip.style.display = 'block';
});
expCanvas.addEventListener('mouseleave', () => { hoverCell = null; tip.style.display = 'none'; });

async function poll() {
  if (paused) return;
  try {
    const r = await fetch('/api/telemetry');
    if (r.ok) updateUI(await r.json());
  } catch (e) {}
}

// 30fps smooth canvas animation loop for live expert afterglow fade
function animLoop() {
  drawExpertCanvas();
  requestAnimationFrame(animLoop);
}

poll();
setInterval(poll, 500);
requestAnimationFrame(animLoop);
</script>
</body>
</html>
"##;
