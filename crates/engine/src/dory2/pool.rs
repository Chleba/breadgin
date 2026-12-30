//! Multi-GPU Data-Parallel (`4×DP1` / `2×DP1` / `1×DP1`) replica pool for Dory 2.0-4B (`dory2`).
//!
//! Because Dory 2.0-4B is only 8.24 GiB in pure BF16, each 64 GiB CMP 170HX holds a complete
//! independent replica (`dp4` on 4 GPUs) with ~54 GiB free VRAM and zero PCIe cross-GPU traffic.
//! Integrates natively with `breadgin`'s existing `JepaRuntime` (`in_dim = 3072`) and BF16 LoRA hot-swap.

use crate::dory2::chat::{split_dory2_reasoning, DORY2_IM_END_ID, DORY2_THINK_END_ID, DORY2_THINK_START_ID};
use crate::dory2::config::{Dory2Config, RecurrentKvMode};
use crate::dory2::lora::{
    load_dory2_peft_adapter, merge_dory2_lora_into_model, restore_dory2_base_targets,
    Dory2LoraStatus, Dory2LoraTarget,
};
use crate::dory2::model::{Dory2GpuModel, Dory2SlotState, Dory2SpecHistory};
use crate::dory2::trainer::{
    Dory2ReplicaTrainer, Dory2TrainConfig, Dory2TrainSample, Dory2TrainStatus, Dory2TrainStepReport,
};
use crate::nemochonk::jepa::{
    encode_f32_slice_b64, JepaDecodeTracker, JepaMode, JepaRuntime, JepaStatus, SpiralDecision,
};
use crate::pipeline::now_epoch_ms;
use crate::tensor_source::TensorSource;
use breadgin_kernels::device_count;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use serde::Serialize;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dory2ParallelTopology {
    Dp1,
    Dp2,
    Dp4,
}

impl Dory2ParallelTopology {
    pub fn parse(spec: &str) -> Result<Self, String> {
        match spec.trim().to_ascii_lowercase().as_str() {
            "dp1" | "1" | "single" | "1x1" => Ok(Self::Dp1),
            "dp2" | "2" | "2xdp1" => Ok(Self::Dp2),
            "dp4" | "4" | "4xdp1" => Ok(Self::Dp4),
            other => Err(format!(
                "unsupported Dory2 --parallel '{}' (expected auto, dp1, dp2, or dp4)",
                other
            )),
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Dp1 => "dp1",
            Self::Dp2 => "dp2",
            Self::Dp4 => "dp4",
        }
    }

    pub fn devices(self) -> Vec<i32> {
        match self {
            Self::Dp1 => vec![0],
            Self::Dp2 => vec![0, 1],
            Self::Dp4 => vec![0, 1, 2, 3],
        }
    }
}

#[derive(Debug, Clone)]
pub struct Dory2SamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub min_p: f32,
    pub repetition_penalty: f32,
    pub seed: Option<u64>,
    pub stop_token_ids: Vec<u32>,
    /// Optional adaptive per-token loop convergence threshold (`0.0` = disabled / fixed `k`).
    pub loop_halt_tol: f32,
}

impl Default for Dory2SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            repetition_penalty: 1.0,
            seed: None,
            stop_token_ids: vec![DORY2_IM_END_ID],
            loop_halt_tol: 0.0,
        }
    }
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct Dory2JepaTraceMeta {
    pub mode: String,
    pub p_success: Option<f32>,
    pub p_spiral: Option<f32>,
    pub tangent_margin: Option<f32>,
    pub bo2_utility: Option<f32>,
    pub spiral_broken: bool,
    pub break_reason: Option<String>,
    pub rewinds_used: usize,
    pub think_tokens: usize,
}

#[derive(Debug, Clone)]
pub struct Dory2GenerateResult {
    pub token_ids: Vec<u32>,
    pub raw_text: String,
    pub reasoning: Option<String>,
    pub content: String,
    pub finish_reason: String,
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub num_loops: usize,
    pub elapsed_secs: f64,
    pub jepa_meta: Option<Dory2JepaTraceMeta>,
}

#[derive(Debug, Clone, Serialize)]
pub struct Dory2JepaSpanExtract {
    pub start: usize,
    pub end: usize,
    pub count: usize,
    pub z_mid_b64: String,
    pub z_fin_b64: String,
    /// Per-loop mean-pooled states `z^(1)..z^(k)` (populated when `include_loops == true`).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub z_loops_b64: Vec<String>,
    /// Relative loop-to-loop convergence deltas `||z^(l)-z^(l-1)|| / ||z^(l)||` for `l=1..k-1`.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub loop_deltas: Vec<f32>,
}

/// Lock-free live telemetry counters for Dory 2.0 (`/api/telemetry` & `/dashboard`).
pub struct Dory2LiveTelemetry {
    pub started_epoch_ms: u64,
    pub total_requests: AtomicU64,
    pub active_requests: AtomicU64,
    pub prompt_tokens: AtomicU64,
    pub total_prefilled_tokens: AtomicU64,
    pub decode_tokens: AtomicU64,
    pub loops_requests: [AtomicU64; 4],
    pub loops_tokens: [AtomicU64; 4],
    pub spec_rounds: AtomicU64,
    pub spec_drafted: AtomicU64,
    pub spec_accepted: AtomicU64,
    pub spec_last_active_ms: AtomicU64,
    pub last_decode_tok_s_x100: AtomicU64,
    pub last_prefill_tps_x10: AtomicU64,
    pub last_ttft_ms_x10: AtomicU64,
    pub replica_tokens: Vec<AtomicU64>,
    pub replica_active: Vec<AtomicU64>,
    pub replica_steps: Vec<AtomicU64>,
    pub replica_last_step_us: Vec<AtomicU64>,
    pub replica_last_active_ms: Vec<AtomicU64>,
    pub replica_phase: Vec<AtomicU64>, // 0=idle, 1=prefill, 2=decode
    pub replica_seq_len: Vec<AtomicUsize>,
    pub replica_last_tps_x10: Vec<AtomicU64>,
}

impl Dory2LiveTelemetry {
    pub fn new(n_replicas: usize) -> Self {
        Self {
            started_epoch_ms: now_epoch_ms(),
            total_requests: AtomicU64::new(0),
            active_requests: AtomicU64::new(0),
            prompt_tokens: AtomicU64::new(0),
            total_prefilled_tokens: AtomicU64::new(0),
            decode_tokens: AtomicU64::new(0),
            loops_requests: [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)],
            loops_tokens: [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)],
            spec_rounds: AtomicU64::new(0),
            spec_drafted: AtomicU64::new(0),
            spec_accepted: AtomicU64::new(0),
            spec_last_active_ms: AtomicU64::new(0),
            last_decode_tok_s_x100: AtomicU64::new(0),
            last_prefill_tps_x10: AtomicU64::new(0),
            last_ttft_ms_x10: AtomicU64::new(0),
            replica_tokens: (0..n_replicas).map(|_| AtomicU64::new(0)).collect(),
            replica_active: (0..n_replicas).map(|_| AtomicU64::new(0)).collect(),
            replica_steps: (0..n_replicas).map(|_| AtomicU64::new(0)).collect(),
            replica_last_step_us: (0..n_replicas).map(|_| AtomicU64::new(0)).collect(),
            replica_last_active_ms: (0..n_replicas).map(|_| AtomicU64::new(0)).collect(),
            replica_phase: (0..n_replicas).map(|_| AtomicU64::new(0)).collect(),
            replica_seq_len: (0..n_replicas).map(|_| AtomicUsize::new(0)).collect(),
            replica_last_tps_x10: (0..n_replicas).map(|_| AtomicU64::new(0)).collect(),
        }
    }

    pub fn reset(&self) {
        self.total_requests.store(0, Ordering::Relaxed);
        self.prompt_tokens.store(0, Ordering::Relaxed);
        self.total_prefilled_tokens.store(0, Ordering::Relaxed);
        self.decode_tokens.store(0, Ordering::Relaxed);
        for a in &self.loops_requests { a.store(0, Ordering::Relaxed); }
        for a in &self.loops_tokens { a.store(0, Ordering::Relaxed); }
        self.spec_rounds.store(0, Ordering::Relaxed);
        self.spec_drafted.store(0, Ordering::Relaxed);
        self.spec_accepted.store(0, Ordering::Relaxed);
        self.spec_last_active_ms.store(0, Ordering::Relaxed);
        self.last_decode_tok_s_x100.store(0, Ordering::Relaxed);
        self.last_prefill_tps_x10.store(0, Ordering::Relaxed);
        self.last_ttft_ms_x10.store(0, Ordering::Relaxed);
        for a in &self.replica_tokens { a.store(0, Ordering::Relaxed); }
        for a in &self.replica_steps { a.store(0, Ordering::Relaxed); }
        for a in &self.replica_last_step_us { a.store(0, Ordering::Relaxed); }
        for a in &self.replica_last_tps_x10 { a.store(0, Ordering::Relaxed); }
    }
}

struct Dory2Replica {
    replica_idx: usize,
    model: Dory2GpuModel,
    slot: Dory2SlotState,
    draft_slot: Option<Dory2SlotState>,
    target_hist: Option<Dory2SpecHistory>,
    draft_hist: Option<Dory2SpecHistory>,
    patched_lora: Vec<Dory2LoraTarget>,
    trainer: Option<Dory2ReplicaTrainer>,
}

pub struct Dory2ReplicaPool {
    pub model_path: PathBuf,
    pub config: Dory2Config,
    pub topology: Dory2ParallelTopology,
    pub replica_devs: Vec<i32>,
    pub default_loops: usize,
    pub spec_k: usize,
    pub use_cuda_graphs: bool,
    pub kv_mode: RecurrentKvMode,
    pub max_seq_len: usize,
    pub tokenizer: Arc<tokenizers::Tokenizer>,
    pub jepa: Arc<JepaRuntime>,
    pub telemetry: Arc<Dory2LiveTelemetry>,
    base_src: Arc<TensorSource>,
    replicas: Vec<Arc<Mutex<Dory2Replica>>>,
    lora_status: Mutex<Dory2LoraStatus>,
    train_status: Mutex<Dory2TrainStatus>,
    rr_counter: AtomicUsize,
}

fn load_dory2_tokenizer(model_path: &Path, src: &TensorSource) -> Result<tokenizers::Tokenizer, String> {
    if model_path.is_dir() && model_path.join("tokenizer.json").is_file() {
        return tokenizers::Tokenizer::from_file(model_path.join("tokenizer.json"))
            .map_err(|e| format!("load tokenizer.json: {}", e));
    }
    if let Some(parent) = model_path.parent() {
        if parent.join("tokenizer.json").is_file() {
            return tokenizers::Tokenizer::from_file(parent.join("tokenizer.json"))
                .map_err(|e| format!("load sibling tokenizer.json: {}", e));
        }
    }
    if let Some(gguf) = src.gguf_ref() {
        return gguf.build_gpt2_bpe_tokenizer();
    }
    Err(format!(
        "no tokenizer.json found and checkpoint {} is not GGUF",
        model_path.display()
    ))
}

fn sample_token(
    logits: &mut [f32],
    recent_ids: &[u32],
    params: &Dory2SamplingParams,
    rng: &mut StdRng,
) -> u32 {
    if (params.repetition_penalty - 1.0).abs() > 1e-6 && !recent_ids.is_empty() {
        let rp = params.repetition_penalty;
        for &tid in recent_ids {
            let idx = tid as usize;
            if idx < logits.len() {
                if logits[idx] > 0.0 {
                    logits[idx] /= rp;
                } else {
                    logits[idx] *= rp;
                }
            }
        }
    }

    if params.temperature <= 1e-6 {
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        return best_i as u32;
    }

    let inv_t = 1.0f32 / params.temperature;
    let mut max_l = f32::NEG_INFINITY;
    for &v in logits.iter() {
        if v > max_l {
            max_l = v;
        }
    }

    // Collect candidates
    let mut cands: Vec<(u32, f32)> = logits
        .iter()
        .enumerate()
        .map(|(i, &v)| (i as u32, ((v - max_l) * inv_t).exp()))
        .collect();
    let mut sum_p: f64 = cands.iter().map(|&(_, p)| p as f64).sum();
    if sum_p <= 0.0 || !sum_p.is_finite() {
        return 0;
    }
    let inv_sum = (1.0 / sum_p) as f32;
    for (_, p) in &mut cands {
        *p *= inv_sum;
    }

    cands.sort_by(|a, b| b.1.total_cmp(&a.1));

    if params.top_k > 0 && params.top_k < cands.len() {
        cands.truncate(params.top_k);
    }
    if params.min_p > 0.0 && !cands.is_empty() {
        let thresh = cands[0].1 * params.min_p;
        cands.retain(|&(_, p)| p >= thresh);
    }
    if params.top_p < 1.0 && !cands.is_empty() {
        let mut cum = 0.0f32;
        let mut keep = 0usize;
        for &(_, p) in &cands {
            cum += p;
            keep += 1;
            if cum >= params.top_p {
                break;
            }
        }
        cands.truncate(keep.max(1));
    }

    sum_p = cands.iter().map(|&(_, p)| p as f64).sum();
    let mut u = rng.gen::<f64>() * sum_p;
    for &(tid, p) in &cands {
        u -= p as f64;
        if u <= 0.0 {
            return tid;
        }
    }
    cands.first().map(|&(tid, _)| tid).unwrap_or(0)
}

impl Dory2ReplicaPool {
    pub fn resolve_topology(requested: Option<&str>) -> Result<(Dory2ParallelTopology, Vec<i32>), String> {
        let env_override = std::env::var("BREADGIN_DORY2_PARALLEL").ok();
        let spec = requested
            .map(|s| s.trim())
            .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("auto"))
            .or_else(|| {
                env_override
                    .as_deref()
                    .map(|s| s.trim())
                    .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("auto"))
            });
        let n_dev = device_count()? as usize;
        let topo = if let Some(name) = spec {
            Dory2ParallelTopology::parse(name)?
        } else if n_dev >= 4 {
            Dory2ParallelTopology::Dp4
        } else if n_dev >= 2 {
            Dory2ParallelTopology::Dp2
        } else {
            Dory2ParallelTopology::Dp1
        };
        let devs = topo.devices();
        if devs.len() > n_dev {
            return Err(format!(
                "requested topology {} needs {} GPUs but only {} detected",
                topo.label(),
                devs.len(),
                n_dev
            ));
        }
        Ok((topo, devs))
    }

    pub fn load(
        model_path: &Path,
        requested_parallel: Option<&str>,
        default_loops: usize,
        kv_mode: RecurrentKvMode,
        max_seq_len: usize,
        max_chunk_tokens: usize,
        jepa: Arc<JepaRuntime>,
    ) -> Result<Self, String> {
        let t0 = Instant::now();
        let (topology, replica_devs) = Self::resolve_topology(requested_parallel)?;
        let config = Dory2Config::load_from_path(model_path)?;
        let max_loops = config.n_recurrent_loops.max(config.loop_conditioning_max_loops);
        let default_loops = default_loops.clamp(1, max_loops);
        let base_src = Arc::new(TensorSource::open(model_path)?);
        let tokenizer = Arc::new(load_dory2_tokenizer(model_path, &base_src)?);

        let eff_max_seq = if max_seq_len == 0 { 32_768 } else { max_seq_len.min(config.max_position_embeddings) };
        let eff_chunk = max_chunk_tokens.clamp(64, 1024);
        // LoopDraft self-speculation (k=1 drafts -> k=2..4 batched verify): opt-in via
        // BREADGIN_DORY2_SPEC_K=3|4 (gives +9% single-stream latency speedup at k=4, while
        // plain CUDA Graphs are faster at k=1..3 and 4xDP4 throughput).
        let spec_k: usize = std::env::var("BREADGIN_DORY2_SPEC_K")
            .ok()
            .and_then(|s| s.trim().parse().ok())
            .unwrap_or(0)
            .min(5);
        let enable_spec = spec_k > 0 && kv_mode == RecurrentKvMode::PerLoop;

        eprintln!(
            "[dory2] loading {} ({}) topology={} devs={:?} loops={} spec_k={} kv_mode={:?} max_seq={}",
            model_path.display(),
            if base_src.is_gguf() { "GGUF BF16" } else { "Safetensors BF16" },
            topology.label(),
            replica_devs,
            default_loops,
            if enable_spec { spec_k } else { 0 },
            kv_mode,
            eff_max_seq
        );

        // Load all replicas in parallel across GPUs!
        let mut results: Vec<Result<Dory2Replica, String>> = std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(replica_devs.len());
            for (ridx, &dev) in replica_devs.iter().enumerate() {
                let cfg_c = config.clone();
                let src_c = Arc::clone(&base_src);
                handles.push(s.spawn(move || -> Result<Dory2Replica, String> {
                    let model = Dory2GpuModel::load_from_source(cfg_c.clone(), &src_c, dev, eff_chunk)?;
                    let slot = Dory2SlotState::alloc(dev, &cfg_c, eff_max_seq, max_loops, kv_mode)?;
                    let (draft_slot, target_hist, draft_hist) = if enable_spec {
                        let ds = Dory2SlotState::alloc(dev, &cfg_c, eff_max_seq, 1, RecurrentKvMode::PerLoop)?;
                        let th = Dory2SpecHistory::alloc(dev, &cfg_c, slot.layout.n_gdp_slots, spec_k + 1)?;
                        let dh = Dory2SpecHistory::alloc(dev, &cfg_c, ds.layout.n_gdp_slots, spec_k)?;
                        (Some(ds), Some(th), Some(dh))
                    } else {
                        (None, None, None)
                    };
                    Ok(Dory2Replica {
                        replica_idx: ridx,
                        model,
                        slot,
                        draft_slot,
                        target_hist,
                        draft_hist,
                        patched_lora: Vec::new(),
                        trainer: None,
                    })
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });

        let mut replicas = Vec::with_capacity(replica_devs.len());
        for res in results.drain(..) {
            replicas.push(Arc::new(Mutex::new(res?)));
        }

        let use_cuda_graphs = replicas[0].lock().unwrap().model.use_cuda_graphs;
        eprintln!(
            "[dory2] loaded {} replica(s) in {:.2}s (cuda_graphs={}, loop_draft_k={})",
            replicas.len(),
            t0.elapsed().as_secs_f64(),
            use_cuda_graphs,
            if enable_spec { spec_k } else { 0 },
        );

        let telemetry = Arc::new(Dory2LiveTelemetry::new(replicas.len()));
        Ok(Self {
            model_path: model_path.to_path_buf(),
            config,
            topology,
            replica_devs,
            default_loops,
            spec_k: if enable_spec { spec_k } else { 0 },
            use_cuda_graphs,
            kv_mode,
            max_seq_len: eff_max_seq,
            tokenizer,
            jepa,
            telemetry,
            base_src,
            replicas,
            lora_status: Mutex::new(Dory2LoraStatus::default()),
            train_status: Mutex::new(Dory2TrainStatus::default()),
            rr_counter: AtomicUsize::new(0),
        })
    }

    pub fn active_requests(&self) -> usize {
        self.telemetry.active_requests.load(Ordering::Relaxed) as usize
    }

    pub fn reset_telemetry(&self) {
        self.telemetry.reset();
    }

    fn pick_replica(&self) -> Arc<Mutex<Dory2Replica>> {
        // Prefer an idle replica first, else round-robin
        let start = self.rr_counter.fetch_add(1, Ordering::Relaxed) % self.replicas.len();
        for off in 0..self.replicas.len() {
            let idx = (start + off) % self.replicas.len();
            if self.replicas[idx].try_lock().is_ok() {
                return Arc::clone(&self.replicas[idx]);
            }
        }
        Arc::clone(&self.replicas[start])
    }

    pub fn lora_status(&self) -> Dory2LoraStatus {
        self.lora_status.lock().unwrap().clone()
    }

    pub fn jepa_status(&self) -> JepaStatus {
        self.jepa.status()
    }

    pub fn load_lora(&self, adapter_dir: &Path) -> Result<Dory2LoraStatus, String> {
        let lora = load_dory2_peft_adapter(&self.config, adapter_dir)?;
        let mut last_status = Dory2LoraStatus::default();
        for rep_arc in &self.replicas {
            let mut rep = rep_arc.lock().unwrap();
            rep.model.stream.activate()?;
            if !rep.patched_lora.is_empty() {
                let prev = std::mem::take(&mut rep.patched_lora);
                restore_dory2_base_targets(&rep.model, &self.base_src, &prev)?;
            }
            let (patched, st) = merge_dory2_lora_into_model(&rep.model, &self.base_src, &lora)?;
            rep.patched_lora = patched;
            last_status = st;
        }
        *self.lora_status.lock().unwrap() = last_status.clone();
        Ok(last_status)
    }

    pub fn unload_lora(&self) -> Result<Dory2LoraStatus, String> {
        for rep_arc in &self.replicas {
            let mut rep = rep_arc.lock().unwrap();
            rep.model.stream.activate()?;
            if !rep.patched_lora.is_empty() {
                let prev = std::mem::take(&mut rep.patched_lora);
                restore_dory2_base_targets(&rep.model, &self.base_src, &prev)?;
            }
        }
        let st = Dory2LoraStatus::default();
        *self.lora_status.lock().unwrap() = st.clone();
        Ok(st)
    }

    /// Extract mean-pooled `(z_mid[3072], z_fin[3072])` (and optional per-loop `z_loops[0..k]`)
    /// over requested `[start, end)` token spans in a single prefill pass (`POST /v1/jepa/extract`).
    pub fn extract_jepa_spans(
        &self,
        token_ids: &[u32],
        num_loops: Option<usize>,
        spans: &[(usize, usize)],
    ) -> Result<Vec<Dory2JepaSpanExtract>, String> {
        self.extract_jepa_spans_ex(token_ids, num_loops, spans, false)
    }

    pub fn extract_jepa_spans_ex(
        &self,
        token_ids: &[u32],
        num_loops: Option<usize>,
        spans: &[(usize, usize)],
        include_loops: bool,
    ) -> Result<Vec<Dory2JepaSpanExtract>, String> {
        let k = num_loops.unwrap_or(self.default_loops).clamp(1, self.config.n_recurrent_loops);
        let rep_arc = self.pick_replica();
        let mut rep = rep_arc.lock().unwrap();
        let rep_ref = &mut *rep;
        rep_ref.model.stream.activate()?;
        rep_ref.slot.reset()?;
        let out = rep_ref
            .model
            .forward_tokens_ex(&mut rep_ref.slot, token_ids, k, false, true, include_loops, 0.0)?;
        let h = self.config.hidden_size;
        let n = token_ids.len();

        let mut results = Vec::with_capacity(spans.len());
        for &(s0, e0) in spans {
            let s = s0.min(n);
            let e = e0.min(n).max(s);
            let cnt = e - s;
            let mut zm = vec![0.0f32; h];
            let mut zf = vec![0.0f32; h];
            let mut z_loops_b64 = Vec::new();
            let mut loop_deltas = Vec::new();
            if cnt > 0 {
                for t in s..e {
                    for i in 0..h {
                        zm[i] += out.z_mid[t][i];
                        zf[i] += out.z_fin[t][i];
                    }
                }
                let inv = 1.0f32 / (cnt as f32);
                for i in 0..h {
                    zm[i] *= inv;
                    zf[i] *= inv;
                }
                if include_loops && !out.z_loops.is_empty() {
                    let mut prev_mean: Option<Vec<f32>> = None;
                    for lp_toks in &out.z_loops {
                        let mut zl = vec![0.0f32; h];
                        for t in s..e {
                            for i in 0..h {
                                zl[i] += lp_toks[t][i];
                            }
                        }
                        for i in 0..h {
                            zl[i] *= inv;
                        }
                        if let Some(pm) = &prev_mean {
                            let mut d2 = 0.0f64;
                            let mut n2 = 0.0f64;
                            for i in 0..h {
                                let d = (zl[i] - pm[i]) as f64;
                                d2 += d * d;
                                n2 += (zl[i] as f64) * (zl[i] as f64);
                            }
                            loop_deltas.push((d2.sqrt() / (n2.sqrt() + 1e-6)) as f32);
                        }
                        z_loops_b64.push(encode_f32_slice_b64(&zl));
                        prev_mean = Some(zl);
                    }
                }
            }
            results.push(Dory2JepaSpanExtract {
                start: s,
                end: e,
                count: cnt,
                z_mid_b64: encode_f32_slice_b64(&zm),
                z_fin_b64: encode_f32_slice_b64(&zf),
                z_loops_b64,
                loop_deltas,
            });
        }
        Ok(results)
    }

    /// Generate completion tokens on an available GPU replica with optional streaming callback & JEPA v3.
    pub fn generate<F>(
        &self,
        prompt_ids: &[u32],
        max_tokens: usize,
        num_loops: Option<usize>,
        sampling: &Dory2SamplingParams,
        jepa_mode_override: Option<JepaMode>,
        thinking_started: bool,
        mut on_token: F,
    ) -> Result<Dory2GenerateResult, String>
    where
        F: FnMut(u32, &str) -> bool,
    {
        if prompt_ids.is_empty() {
            return Err("empty prompt_ids".to_string());
        }
        let k = num_loops.unwrap_or(self.default_loops).clamp(1, self.config.n_recurrent_loops);
        let max_new = max_tokens.min(self.max_seq_len.saturating_sub(prompt_ids.len()));
        if max_new == 0 {
            return Err("prompt exceeds max_seq_len".to_string());
        }

        let jepa_mode = jepa_mode_override.unwrap_or_else(|| self.jepa.default_mode());
        let jepa_head = if jepa_mode.is_active() {
            self.jepa.head()
        } else {
            None
        };
        let capture_jepa = jepa_head.is_some();

        let t0 = Instant::now();
        self.telemetry.total_requests.fetch_add(1, Ordering::Relaxed);
        self.telemetry.active_requests.fetch_add(1, Ordering::Relaxed);
        self.telemetry.prompt_tokens.fetch_add(prompt_ids.len() as u64, Ordering::Relaxed);
        if k >= 1 && k <= 4 {
            self.telemetry.loops_requests[k - 1].fetch_add(1, Ordering::Relaxed);
        }

        let rep_arc = self.pick_replica();
        let mut rep = rep_arc.lock().unwrap();
        let rep_ref = &mut *rep;
        let ridx = rep_ref.replica_idx;
        self.telemetry.replica_active[ridx].fetch_add(1, Ordering::Relaxed);
        self.telemetry.replica_phase[ridx].store(1, Ordering::Relaxed);
        self.telemetry.replica_last_active_ms[ridx].store(now_epoch_ms(), Ordering::Relaxed);

        struct ActiveGuard<'a> {
            tel: &'a Dory2LiveTelemetry,
            ridx: usize,
        }
        impl Drop for ActiveGuard<'_> {
            fn drop(&mut self) {
                self.tel.active_requests.fetch_sub(1, Ordering::Relaxed);
                self.tel.replica_active[self.ridx].fetch_sub(1, Ordering::Relaxed);
                self.tel.replica_phase[self.ridx].store(0, Ordering::Relaxed);
            }
        }
        let _active_guard = ActiveGuard { tel: &self.telemetry, ridx };

        rep_ref.model.stream.activate()?;
        rep_ref.slot.reset()?;

        // 1. Prefill prompt
        let t_pre = Instant::now();
        let pre = rep_ref
            .model
            .forward_tokens(&mut rep_ref.slot, prompt_ids, k, true, capture_jepa)?;
        let pre_s = t_pre.elapsed().as_secs_f64();
        self.telemetry.total_prefilled_tokens.fetch_add(prompt_ids.len() as u64, Ordering::Relaxed);
        self.telemetry.replica_tokens[ridx].fetch_add(prompt_ids.len() as u64, Ordering::Relaxed);
        self.telemetry.replica_steps[ridx].fetch_add(1, Ordering::Relaxed);
        self.telemetry.replica_last_step_us[ridx].store((pre_s * 1e6) as u64, Ordering::Relaxed);
        self.telemetry.replica_seq_len[ridx].store(rep_ref.slot.pos, Ordering::Relaxed);
        self.telemetry.replica_last_active_ms[ridx].store(now_epoch_ms(), Ordering::Relaxed);
        self.telemetry.replica_phase[ridx].store(2, Ordering::Relaxed);
        self.telemetry.last_ttft_ms_x10.store((pre_s * 1000.0 * 10.0) as u64, Ordering::Relaxed);
        if pre_s > 1e-5 {
            self.telemetry
                .last_prefill_tps_x10
                .store(((prompt_ids.len() as f64 / pre_s) * 10.0) as u64, Ordering::Relaxed);
        }
        let t_dec_start = Instant::now();
        let mut logits = pre.last_logits.unwrap();

        let use_loop_draft = k >= 2
            && self.spec_k > 0
            && self.kv_mode == RecurrentKvMode::PerLoop
            && sampling.temperature <= 1e-6
            && (sampling.repetition_penalty - 1.0).abs() <= 1e-6
            && sampling.loop_halt_tol <= 0.0
            && !capture_jepa
            && rep_ref.draft_slot.is_some()
            && rep_ref.target_hist.is_some()
            && rep_ref.draft_hist.is_some();

        let mut tracker = if let Some(head) = jepa_head {
            let h = self.config.hidden_size;
            let n = pre.z_mid.len().max(1);
            let mut zm_mean = vec![0.0f32; h];
            let mut zf_mean = vec![0.0f32; h];
            for t in 0..pre.z_mid.len() {
                for i in 0..h {
                    zm_mean[i] += pre.z_mid[t][i];
                    zf_mean[i] += pre.z_fin[t][i];
                }
            }
            let inv = 1.0f32 / (n as f32);
            for i in 0..h {
                zm_mean[i] *= inv;
                zf_mean[i] *= inv;
            }
            Some(
                JepaDecodeTracker::new(head, jepa_mode, max_new, zm_mean, zf_mean, thinking_started)
                    .with_think_ids(DORY2_THINK_START_ID as i32, DORY2_THINK_END_ID as i32),
            )
        } else {
            None
        };

        let mut rng = match sampling.seed {
            Some(s) => StdRng::seed_from_u64(s),
            None => StdRng::from_entropy(),
        };

        let mut gen_ids: Vec<u32> = Vec::with_capacity(max_new.min(4096));
        let mut finish_reason = "length".to_string();
        let mut spiral_broken = false;
        let mut break_reason: Option<String> = None;

        // 2A. Fast Lossless `loop_draft` Self-Speculative Decode (k=1 drafts -> k=2..4 batched verify!)
        if use_loop_draft {
            let first_tok = sample_token(&mut logits, &[], sampling, &mut rng);
            if sampling.stop_token_ids.contains(&first_tok) {
                finish_reason = "stop".to_string();
            } else {
                gen_ids.push(first_tok);
                self.telemetry.decode_tokens.fetch_add(1, Ordering::Relaxed);
                self.telemetry.replica_tokens[ridx].fetch_add(1, Ordering::Relaxed);
                if k >= 1 && k <= 4 {
                    self.telemetry.loops_tokens[k - 1].fetch_add(1, Ordering::Relaxed);
                }
                let piece = self.tokenizer.decode(&[first_tok], false).unwrap_or_default();
                let mut keep_going = on_token(first_tok, &piece);
                if !keep_going {
                    finish_reason = "stop".to_string();
                } else if gen_ids.len() < max_new {
                    let draft_slot = rep_ref.draft_slot.as_mut().unwrap();
                    let target_hist = rep_ref.target_hist.as_ref().unwrap();
                    let draft_hist = rep_ref.draft_hist.as_ref().unwrap();
                    draft_slot.reset()?;
                    // Prefill draft slot at k=1 (fast!)
                    let _ = rep_ref.model.forward_tokens(draft_slot, prompt_ids, 1, false, false)?;

                    let mut cur_tok = first_tok;
                    let mut drafts = vec![0u32; self.spec_k];
                    let mut verify_toks = Vec::with_capacity(self.spec_k + 1);

                    while gen_ids.len() < max_new && keep_going {
                        let rem = max_new - gen_ids.len();
                        let kk = self.spec_k.min(rem.saturating_sub(1));
                        if kk == 0 {
                            let o = rep_ref.model.forward_tokens(&mut rep_ref.slot, &[cur_tok], k, true, false)?;
                            let mut lv = o.last_logits.unwrap();
                            let nxt = sample_token(&mut lv, &[], sampling, &mut rng);
                            if sampling.stop_token_ids.contains(&nxt) {
                                finish_reason = "stop".to_string();
                            } else {
                                gen_ids.push(nxt);
                                self.telemetry.decode_tokens.fetch_add(1, Ordering::Relaxed);
                                self.telemetry.replica_tokens[ridx].fetch_add(1, Ordering::Relaxed);
                                if k >= 1 && k <= 4 {
                                    self.telemetry.loops_tokens[k - 1].fetch_add(1, Ordering::Relaxed);
                                }
                                let p = self.tokenizer.decode(&[nxt], false).unwrap_or_default();
                                if !on_token(nxt, &p) {
                                    finish_reason = "stop".to_string();
                                }
                            }
                            break;
                        }

                        // Step A: Draft `kk` tokens with CUDA-graphed k=1
                        let old_pos = rep_ref.slot.pos;
                        let mut d_in = cur_tok;
                        for i in 0..kk {
                            let o = rep_ref.model.forward_tokens(draft_slot, &[d_in], 1, true, false)?;
                            draft_hist.snapshot_from_slot(draft_slot, i, &rep_ref.model.stream)?;
                            let mut lv = o.last_logits.unwrap();
                            let d_nxt = sample_token(&mut lv, &[], sampling, &mut rng);
                            drafts[i] = d_nxt;
                            d_in = d_nxt;
                        }

                        // Step B: Batched target verify at `k` (`S = kk + 1`)
                        verify_toks.clear();
                        verify_toks.push(cur_tok);
                        verify_toks.extend_from_slice(&drafts[..kk]);
                        let (mut logits_all, _, _) = rep_ref.model.forward_spec_verify(
                            &rep_ref.slot,
                            target_hist,
                            &verify_toks,
                            k,
                            false,
                        )?;

                        // Step C: Exact greedy verification + O(1) state commit
                        let mut accepted = 0usize;
                        let mut bonus_tok = 0u32;
                        for i in 0..kk {
                            let t_i = sample_token(&mut logits_all[i], &[], sampling, &mut rng);
                            if t_i == drafts[i] {
                                accepted += 1;
                            } else {
                                bonus_tok = t_i;
                                break;
                            }
                        }
                        if accepted == kk {
                            bonus_tok = sample_token(&mut logits_all[kk], &[], sampling, &mut rng);
                        }

                        self.telemetry.spec_rounds.fetch_add(1, Ordering::Relaxed);
                        self.telemetry.spec_drafted.fetch_add(kk as u64, Ordering::Relaxed);
                        self.telemetry.spec_accepted.fetch_add(accepted as u64, Ordering::Relaxed);
                        let now_m = now_epoch_ms();
                        self.telemetry.spec_last_active_ms.store(now_m, Ordering::Relaxed);
                        self.telemetry.replica_last_active_ms[ridx].store(now_m, Ordering::Relaxed);
                        self.telemetry.replica_steps[ridx].fetch_add(1, Ordering::Relaxed);
                        self.telemetry.replica_seq_len[ridx].store(old_pos + accepted + 1, Ordering::Relaxed);

                        let new_pos = old_pos + accepted + 1;
                        target_hist.commit_to_slot(&mut rep_ref.slot, accepted, new_pos, &rep_ref.model.stream)?;
                        if accepted < kk {
                            draft_hist.commit_to_slot(draft_slot, accepted, new_pos, &rep_ref.model.stream)?;
                        } else {
                            // All kk drafts accepted: advance draft_slot by the final draft token
                            let _ = rep_ref.model.forward_tokens(draft_slot, &[drafts[kk - 1]], 1, true, false)?;
                        }

                        // Emit accepted drafts + bonus token
                        let mut emitted_this_round = 0u64;
                        for &tok in drafts[..accepted].iter().chain(std::iter::once(&bonus_tok)) {
                            if sampling.stop_token_ids.contains(&tok) {
                                finish_reason = "stop".to_string();
                                keep_going = false;
                                break;
                            }
                            gen_ids.push(tok);
                            emitted_this_round += 1;
                            let p = self.tokenizer.decode(&[tok], false).unwrap_or_default();
                            if !on_token(tok, &p) {
                                finish_reason = "stop".to_string();
                                keep_going = false;
                                break;
                            }
                            if gen_ids.len() >= max_new {
                                break;
                            }
                        }
                        if emitted_this_round > 0 {
                            self.telemetry.decode_tokens.fetch_add(emitted_this_round, Ordering::Relaxed);
                            self.telemetry.replica_tokens[ridx].fetch_add(emitted_this_round, Ordering::Relaxed);
                            if k >= 1 && k <= 4 {
                                self.telemetry.loops_tokens[k - 1].fetch_add(emitted_this_round, Ordering::Relaxed);
                            }
                            let dec_s = t_dec_start.elapsed().as_secs_f64();
                            if dec_s > 1e-4 {
                                let cur_tps = (gen_ids.len() as f64) / dec_s;
                                self.telemetry.replica_last_tps_x10[ridx].store((cur_tps * 10.0) as u64, Ordering::Relaxed);
                            }
                        }
                        cur_tok = bonus_tok;
                    }
                }
            }
        } else {
        // 2B. Standard CUDA-graphed `S == 1` autoregressive decode loop (with optional JEPA v3)
        for step in 0..max_new {
            let recent_start = gen_ids.len().saturating_sub(64);
            let mut tok = sample_token(&mut logits, &gen_ids[recent_start..], sampling, &mut rng);

            // JEPA SpiralBreaker / LatentRewind check
            if let Some(tr) = tracker.as_mut() {
                tr.set_gen_len(gen_ids.len());
                match tr.maybe_check_spiral(gen_ids.len(), &self.jepa.telemetry) {
                    SpiralDecision::Continue => {}
                    SpiralDecision::BreakByJepa => {
                        tok = DORY2_THINK_END_ID;
                        spiral_broken = true;
                        break_reason = Some("jepa_spiral".to_string());
                    }
                    SpiralDecision::BreakByReserve => {
                        tok = DORY2_THINK_END_ID;
                        spiral_broken = true;
                        break_reason = Some("budget_reserve".to_string());
                    }
                    SpiralDecision::RewindToPeak { peak_gen_len, .. } => {
                        if tr.apply_rewind(&self.jepa.telemetry) && peak_gen_len < gen_ids.len() {
                            gen_ids.truncate(peak_gen_len);
                            // Bit-exact B2 rollback via reset + re-prefill!
                            let mut prefix = Vec::with_capacity(prompt_ids.len() + gen_ids.len() + 1);
                            prefix.extend_from_slice(prompt_ids);
                            prefix.extend_from_slice(&gen_ids);
                            prefix.push(DORY2_THINK_END_ID);
                            rep_ref.slot.reset()?;
                            let rb = rep_ref
                                .model
                                .forward_tokens(&mut rep_ref.slot, &prefix, k, true, false)?;
                            gen_ids.push(DORY2_THINK_END_ID);
                            tr.observe_token(DORY2_THINK_END_ID as i32);
                            logits = rb.last_logits.unwrap();
                            spiral_broken = true;
                            break_reason = Some(format!("latent_rewind_to_{}", peak_gen_len));
                            continue;
                        }
                    }
                }
            }

            if sampling.stop_token_ids.contains(&tok) {
                finish_reason = "stop".to_string();
                break;
            }

            gen_ids.push(tok);
            self.telemetry.decode_tokens.fetch_add(1, Ordering::Relaxed);
            self.telemetry.replica_tokens[ridx].fetch_add(1, Ordering::Relaxed);
            if k >= 1 && k <= 4 {
                self.telemetry.loops_tokens[k - 1].fetch_add(1, Ordering::Relaxed);
            }
            let piece = self.tokenizer.decode(&[tok], false).unwrap_or_default();
            if !on_token(tok, &piece) {
                finish_reason = "stop".to_string();
                break;
            }

            if step + 1 >= max_new {
                break;
            }

            let t_st = Instant::now();
            let out = rep_ref.model.forward_tokens_ex(
                &mut rep_ref.slot,
                &[tok],
                k,
                true,
                capture_jepa,
                false,
                sampling.loop_halt_tol,
            )?;
            let st_us = t_st.elapsed().as_micros() as u64;
            if sampling.loop_halt_tol > 0.0 && out.loops_used != k && out.loops_used >= 1 && out.loops_used <= 4 {
                // Re-attribute this token from nominal k to actual halted loop depth!
                if k >= 1 && k <= 4 {
                    self.telemetry.loops_tokens[k - 1].fetch_sub(1, Ordering::Relaxed);
                }
                self.telemetry.loops_tokens[out.loops_used - 1].fetch_add(1, Ordering::Relaxed);
            }
            self.telemetry.replica_steps[ridx].fetch_add(1, Ordering::Relaxed);
            self.telemetry.replica_last_step_us[ridx].store(st_us, Ordering::Relaxed);
            self.telemetry.replica_last_active_ms[ridx].store(now_epoch_ms(), Ordering::Relaxed);
            self.telemetry.replica_seq_len[ridx].store(rep_ref.slot.pos, Ordering::Relaxed);
            let dec_s = t_dec_start.elapsed().as_secs_f64();
            if dec_s > 1e-4 {
                self.telemetry.replica_last_tps_x10[ridx].store(((gen_ids.len() as f64 / dec_s) * 10.0) as u64, Ordering::Relaxed);
            }
            logits = out.last_logits.unwrap();
            if let Some(tr) = tracker.as_mut() {
                tr.observe_token(tok as i32);
                if let (Some(zm), Some(zf)) = (out.z_mid.first(), out.z_fin.first()) {
                    tr.accumulate_latent(zm, zf);
                }
            }
        }
        }

        let elapsed = t0.elapsed().as_secs_f64();
        let dec_elapsed = t_dec_start.elapsed().as_secs_f64();
        let n_gen = gen_ids.len() as u64;
        if dec_elapsed > 1e-4 && n_gen > 0 {
            let tps = ((n_gen as f64) / dec_elapsed * 100.0) as u64;
            self.telemetry.last_decode_tok_s_x100.store(tps, Ordering::Relaxed);
            self.telemetry.replica_last_tps_x10[ridx].store(((n_gen as f64 / dec_elapsed) * 10.0) as u64, Ordering::Relaxed);
        }

        let raw_text = self.tokenizer.decode(&gen_ids, false).unwrap_or_default();
        let (reasoning, content) = split_dory2_reasoning(&raw_text, thinking_started);
        let jepa_meta = tracker.map(|tr| {
            let sc = tr.last_score;
            Dory2JepaTraceMeta {
                mode: jepa_mode.as_str().to_string(),
                p_success: sc.map(|s| s.p_success),
                p_spiral: sc.map(|s| s.p_spiral),
                tangent_margin: sc.map(|s| s.tangent_margin),
                bo2_utility: sc.map(|s| s.bo2_utility()),
                spiral_broken,
                break_reason,
                rewinds_used: tr.rewinds_used,
                think_tokens: tr.think_tokens,
            }
        });

        Ok(Dory2GenerateResult {
            prompt_tokens: prompt_ids.len(),
            completion_tokens: gen_ids.len(),
            token_ids: gen_ids,
            raw_text,
            reasoning,
            content,
            finish_reason,
            num_loops: k,
            elapsed_secs: elapsed,
            jepa_meta,
        })
    }

    // ========================================================================
    // Stage 2B: Native Rust+CUDA 4×DP Live LoRA Trainer (Zero-Restart!)
    // ========================================================================

    pub fn train_status(&self) -> Dory2TrainStatus {
        self.train_status.lock().unwrap().clone()
    }

    /// Initialize (or reset) FP32 `rsLoRA` trainer state across all replicas in parallel.
    pub fn train_init_lora(&self, cfg: Dory2TrainConfig) -> Result<Dory2TrainStatus, String> {
        let mut guards: Vec<_> = self.replicas.iter().map(|r| r.lock().unwrap()).collect();
        let results: Vec<Result<Dory2ReplicaTrainer, String>> = std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(guards.len());
            for (idx, g) in guards.iter().enumerate() {
                let c = cfg.clone();
                let m = &g.model;
                handles.push(s.spawn(move || Dory2ReplicaTrainer::init(m, c, idx == 0)));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let mut num_targets = 0usize;
        let mut trainable_params = 0usize;
        for (g, res) in guards.iter_mut().zip(results.into_iter()) {
            let tr = res?;
            num_targets = tr.params.len();
            trainable_params = tr.trainable_param_count();
            g.trainer = Some(tr);
            g.slot.decode_graphs = [None, None, None, None];
        }
        let st = Dory2TrainStatus {
            initialized: true,
            step: 0,
            num_targets,
            trainable_params,
            r: cfg.r,
            lora_alpha: cfg.lora_alpha,
            use_rslora: cfg.use_rslora,
            lr: cfg.lr,
            last_loss: None,
            last_grad_norm: None,
            last_step_ms: None,
            total_tokens_trained: 0,
        };
        *self.train_status.lock().unwrap() = st.clone();
        Ok(st)
    }

    /// Execute one native `N×DP` RFT gradient step across all GPUs, step FP32 AdamW on master,
    /// live-merge updated BF16 weights onto every replica, and invalidate stale CUDA graphs!
    pub fn train_rft_step(
        &self,
        samples: &[Dory2TrainSample],
        lr_override: Option<f32>,
    ) -> Result<Dory2TrainStepReport, String> {
        if samples.is_empty() {
            return Err("train_rft_step requires at least 1 sample".into());
        }
        let t0 = Instant::now();
        let mut guards: Vec<_> = self.replicas.iter().map(|r| r.lock().unwrap()).collect();
        for g in guards.iter() {
            if g.trainer.is_none() {
                return Err("trainer not initialized; call POST /v1/train/init_lora first".into());
            }
        }
        let n_rep = guards.len();
        let n_samples = samples.len();
        let total_tokens: usize = samples.iter().map(|s| s.input_ids.len()).sum();
        let inv_n = 1.0f32 / (n_samples as f32);

        // 1. Shard samples round-robin across all replicas and run forward+backward in parallel!
        let mut shards: Vec<Vec<&Dory2TrainSample>> = vec![Vec::new(); n_rep];
        for (i, smp) in samples.iter().enumerate() {
            shards[i % n_rep].push(smp);
        }

        let per_rep: Vec<Result<(f64, usize, Option<Vec<(Vec<f32>, Vec<f32>)>>), String>> = std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(n_rep);
            for (g, shard) in guards.iter_mut().zip(shards.into_iter()) {
                let rep: &mut Dory2Replica = &mut *g;
                handles.push(s.spawn(move || -> Result<(f64, usize, Option<Vec<(Vec<f32>, Vec<f32>)>>), String> {
                    if shard.is_empty() {
                        return Ok((0.0, 0, None));
                    }
                    let model = &rep.model;
                    let tr = rep.trainer.as_mut().unwrap();
                    tr.zero_grads(model)?;
                    let mut loss_sum = 0.0f64;
                    for smp in &shard {
                        let l = tr.forward_backward_sample(model, smp, inv_n)?;
                        loss_sum += l as f64;
                    }
                    let grads = tr.download_grads_host(model)?;
                    Ok((loss_sum, shard.len(), Some(grads)))
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });

        // 2. Sum pre-scaled gradients across active replicas on CPU (`< 8 ms` for 13.2M FP32 params!)
        let mut avg_grads: Option<Vec<(Vec<f32>, Vec<f32>)>> = None;
        let mut loss_tot = 0.0f64;
        let mut count_tot = 0usize;
        for res in per_rep {
            let (ls, cnt, g_opt) = res?;
            loss_tot += ls;
            count_tot += cnt;
            if let Some(gs) = g_opt {
                match avg_grads.as_mut() {
                    None => avg_grads = Some(gs),
                    Some(acc) => {
                        for ((aa, ab), (ga, gb)) in acc.iter_mut().zip(gs.iter()) {
                            for (x, &y) in aa.iter_mut().zip(ga.iter()) { *x += y; }
                            for (x, &y) in ab.iter_mut().zip(gb.iter()) { *x += y; }
                        }
                    }
                }
            }
        }
        let avg_grads = avg_grads.ok_or_else(|| "no gradients produced".to_string())?;
        let mean_loss = (loss_tot / count_tot.max(1) as f64) as f32;

        // 3. Step FP32 AdamW on master replica 0 + broadcast & live-merge BF16 onto all replicas!
        let next_step = {
            let st = self.train_status.lock().unwrap();
            st.step + 1
        };
        let (grad_norm, updated_weights, eff_lr) = {
            let rep0: &mut Dory2Replica = &mut *guards[0];
            let model = &rep0.model;
            let tr0 = rep0.trainer.as_mut().unwrap();
            let lr_used = lr_override.unwrap_or(tr0.cfg.lr);
            let (gn, w) = tr0.master_adamw_step(model, &avg_grads, next_step, lr_override)?;
            rep0.slot.decode_graphs = [None, None, None, None];
            (gn, w, lr_used)
        };

        if guards.len() > 1 {
            let w_ref = &updated_weights;
            let bcast_res: Vec<Result<(), String>> = std::thread::scope(|s| {
                let mut handles = Vec::with_capacity(guards.len() - 1);
                for g in guards.iter_mut().skip(1) {
                    let rep: &mut Dory2Replica = &mut *g;
                    handles.push(s.spawn(move || -> Result<(), String> {
                        let model = &rep.model;
                        let tr = rep.trainer.as_ref().unwrap();
                        tr.apply_master_weights(model, w_ref)?;
                        rep.slot.decode_graphs = [None, None, None, None];
                        Ok(())
                    }));
                }
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });
            for r in bcast_res {
                r?;
            }
        }

        let step_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let tok_per_sec = (total_tokens as f64) / (step_ms / 1000.0).max(1e-6);

        {
            let mut st = self.train_status.lock().unwrap();
            st.step = next_step;
            st.lr = eff_lr;
            st.last_loss = Some(mean_loss);
            st.last_grad_norm = Some(grad_norm);
            st.last_step_ms = Some(step_ms);
            st.total_tokens_trained += total_tokens as u64;
        }

        Ok(Dory2TrainStepReport {
            step: next_step,
            loss: mean_loss,
            grad_norm,
            num_samples: n_samples,
            total_tokens,
            step_ms,
            tok_per_sec,
            lr: eff_lr,
        })
    }

    /// Export trained LoRA adapter from master replica to standard HuggingFace PEFT format.
    pub fn train_save_lora(&self, out_dir: &Path, base_model_id: &str) -> Result<String, String> {
        let g0 = self.replicas[0].lock().unwrap();
        let tr = g0
            .trainer
            .as_ref()
            .ok_or_else(|| "trainer not initialized".to_string())?;
        tr.save_peft_adapter(&g0.model, out_dir, base_model_id)?;
        Ok(out_dir.display().to_string())
    }
}
