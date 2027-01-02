//! 4-GPU Dedicated Worker Thread Pipeline Engine for GLM-5.3-Flash (PP4 + Multi-Slot Concurrency + Pipelined Prefill).
//!
//! Architecture:
//! - 4 persistent OS threads, each pinned to GPU `stage_idx` (`0..3`) and exclusively owning its `StageRunner`,
//!   per-slot `LayerState`s, and per-slot CUDA Graphs (`S=1` and adaptive DFlash2 `S in {4, 6, 8}`).
//! - Ping-pong receive buffers (`recv_bufs[2]`) between adjacent GPUs with immediate post-D2D release acks so
//!   GPU `i` computes the next micro-batch / concurrent user while GPU `i+1` computes the previous one.
//! - Pipelined micro-batched prefill streams `max_chunk_tokens` chunks across all 4 GPUs in strict causal order
//!   (100% bit-exact, ~3.8x prefill speedup).
//! - Multi-slot concurrent decode (`num_slots` independent KV/KDA/DFlash2 slots from auto-sized full-VRAM pool)
//!   keeps all 4 GPUs saturated across concurrent users (~3.5-3.8x aggregate decode speedup).

use crate::config::{TextConfig, VisionConfig};
use crate::dflash2::{DFlash2Cache, DFlash2Model, DFlash2Snapshot};
// Online-JEPA completion labeling (defined in nemochonk/jepa_replay.rs, kept
// minimal here: re-export + one Option field on GenerateOutput).
pub use crate::nemochonk::jepa_replay::JepaCompletionLabel;
use crate::mtp::{MtpDrafter, MtpSlotState};
use crate::qwen4_forward::{extract_qwen4_jepa_spans_on_stage, run_qwen4_jepa_stage, Qwen4JepaStageOut, QWEN4_JEPA_MID_LAYER};
use crate::qwen4_lora::{ParsedQwen4Adapter, Qwen4LoraState, Qwen4LoraStatus};
use crate::model::{
    sample_token_with_params, AttnWeights, BatchSlice, DsaLayerState, GdnLayerState, BreadginEngine,
    KdaLayerState, KdaStateSnapshot, LayerState, MlpWeights, QsaLayerState, SamplingParams,
    StageRunner,
};
use crate::vision::{PreparedImage, VisionEncoder};
use breadgin_kernels::{
    capture_graph, check, set_device, set_stream, sync_device, CudaEvent, CudaGraphExec, CudaStream,
    DeviceBuf, DoorbellBuf,
};
use breadgin_profiler::Phase;
use serde::Serialize;
use std::collections::{HashMap, HashSet, VecDeque};
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, SyncSender};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

pub fn now_epoch_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

#[derive(Debug, Clone, Serialize)]
pub struct LayerMeta {
    pub layer_idx: usize,
    pub gpu_id: i32,
    pub attn_type: &'static str,
    pub mlp_type: &'static str,
    pub n_experts: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct StageStaticMeta {
    pub gpu_id: i32,
    pub layer_start: usize,
    pub layer_end: usize,
    pub fixed_gib: f64,
    pub experts_gib: f64,
    pub total_hbm_gib: f64,
    pub has_vision: bool,
    pub has_dflash2: bool,
}

#[derive(Default)]
pub struct StageLiveAtomics {
    /// 0=idle, 1=prefill, 2=decode, 3=vision, 4=dflash2
    pub phase: AtomicUsize,
    pub tokens_processed: AtomicU64,
    pub steps: AtomicU64,
    pub last_active_ms: AtomicU64,
    pub last_batch_s: AtomicUsize,
    pub last_step_us: AtomicU64,
}

#[derive(Default)]
pub struct SlotLiveAtomics {
    /// 0=idle, 1=prefill, 2=decode
    pub phase: AtomicUsize,
    pub seq_len: AtomicUsize,
    pub cached_tokens: AtomicUsize,
    pub cur_k: AtomicUsize,
    pub decode_tps_x10: AtomicU64,
    /// 0=miss, 1=live, 2=ckpt0, 3=ckpt1
    pub last_hit_kind: AtomicUsize,
    pub last_active_ms: AtomicU64,
}

pub struct LiveTelemetry {
    pub started_epoch_ms: u64,
    pub layers_meta: Vec<LayerMeta>,
    pub stages_meta: Vec<StageStaticMeta>,
    pub stages: Vec<StageLiveAtomics>,
    pub slots: Vec<SlotLiveAtomics>,
    pub total_requests: AtomicU64,
    pub total_prompt_tokens: AtomicU64,
    pub total_prefilled_tokens: AtomicU64,
    pub total_cached_tokens: AtomicU64,
    pub total_generated_tokens: AtomicU64,
    pub cache_hits_live: AtomicU64,
    pub cache_hits_ckpt0: AtomicU64,
    pub cache_hits_ckpt1: AtomicU64,
    pub cache_misses: AtomicU64,
    pub dflash2_steps: AtomicU64,
    pub dflash2_accepted_drafts: AtomicU64,
    pub dflash2_last_active_ms: AtomicU64,
    pub vision_images_encoded: AtomicU64,
    pub vision_last_ms_x10: AtomicU64,
    pub vision_last_active_ms: AtomicU64,
    pub last_ttft_ms_x10: AtomicU64,
    pub last_prefill_tps_x10: AtomicU64,
    pub last_decode_tps_x10: AtomicU64,
    pub deep_requests: AtomicU64,
    pub deep_candidates_run: AtomicU64,
    pub deep_consensus_skips: AtomicU64,
    pub deep_refinements: AtomicU64,
}

impl LiveTelemetry {
    pub fn new(
        num_slots: usize,
        layers_meta: Vec<LayerMeta>,
        stages_meta: Vec<StageStaticMeta>,
    ) -> Self {
        Self {
            started_epoch_ms: now_epoch_ms(),
            layers_meta,
            stages: (0..stages_meta.len()).map(|_| StageLiveAtomics::default()).collect(),
            stages_meta,
            slots: (0..num_slots).map(|_| SlotLiveAtomics::default()).collect(),
            total_requests: AtomicU64::new(0),
            total_prompt_tokens: AtomicU64::new(0),
            total_prefilled_tokens: AtomicU64::new(0),
            total_cached_tokens: AtomicU64::new(0),
            total_generated_tokens: AtomicU64::new(0),
            cache_hits_live: AtomicU64::new(0),
            cache_hits_ckpt0: AtomicU64::new(0),
            cache_hits_ckpt1: AtomicU64::new(0),
            cache_misses: AtomicU64::new(0),
            dflash2_steps: AtomicU64::new(0),
            dflash2_accepted_drafts: AtomicU64::new(0),
            dflash2_last_active_ms: AtomicU64::new(0),
            vision_images_encoded: AtomicU64::new(0),
            vision_last_ms_x10: AtomicU64::new(0),
            vision_last_active_ms: AtomicU64::new(0),
            last_ttft_ms_x10: AtomicU64::new(0),
            last_prefill_tps_x10: AtomicU64::new(0),
            last_decode_tps_x10: AtomicU64::new(0),
            deep_requests: AtomicU64::new(0),
            deep_candidates_run: AtomicU64::new(0),
            deep_consensus_skips: AtomicU64::new(0),
            deep_refinements: AtomicU64::new(0),
        }
    }

    pub fn reset_counters(&self) {
        for s in &self.stages {
            s.tokens_processed.store(0, Ordering::Relaxed);
            s.steps.store(0, Ordering::Relaxed);
        }
        self.total_requests.store(0, Ordering::Relaxed);
        self.total_prompt_tokens.store(0, Ordering::Relaxed);
        self.total_prefilled_tokens.store(0, Ordering::Relaxed);
        self.total_cached_tokens.store(0, Ordering::Relaxed);
        self.total_generated_tokens.store(0, Ordering::Relaxed);
        self.cache_hits_live.store(0, Ordering::Relaxed);
        self.cache_hits_ckpt0.store(0, Ordering::Relaxed);
        self.cache_hits_ckpt1.store(0, Ordering::Relaxed);
        self.cache_misses.store(0, Ordering::Relaxed);
        self.dflash2_steps.store(0, Ordering::Relaxed);
        self.dflash2_accepted_drafts.store(0, Ordering::Relaxed);
        self.vision_images_encoded.store(0, Ordering::Relaxed);
        self.deep_requests.store(0, Ordering::Relaxed);
        self.deep_candidates_run.store(0, Ordering::Relaxed);
        self.deep_consensus_skips.store(0, Ordering::Relaxed);
        self.deep_refinements.store(0, Ordering::Relaxed);
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GpuSampleParams {
    pub temp: f32,
    pub min_p: f32,
    pub top_k: i32,
    pub top_p: f32,
    pub seeds: [u64; 8],
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum HeadMode {
    None,
    Argmax(usize),
    SampleGpu(usize, GpuSampleParams),
    FullLogitsLast,
}

pub enum ForwardReply {
    Ack,
    Argmax(Vec<i32>),
    /// Sync-free doorbell decode (qwen4 DP1): the worker launched the graph +
    /// doorbell kernel and replied WITHOUT syncing; the payload is the seq the
    /// host must spin for on the slot's pinned doorbell (token + eos read
    /// zero-copy once the GPU publishes it).
    DoorbellSeq(u64),
    SpecVerifyAndDraft {
        target_preds: Vec<i32>,
        next_drafts: Vec<i32>,
    },
    SpecVerifyAndDraftStochastic {
        target_preds: Vec<i32>,
        accepted_drafts: usize,
        next_drafts: Vec<i32>,
    },
    Logits(Vec<f32>),
}

/// Per-slot sync-free decode doorbell (qwen4 DP1, server pipeline path). The
/// device writes {seq, token, eos} (or b argmax rows) into mapped pinned host
/// memory at the end of each doorbell job; consumers spin on `seq` instead of
/// cudaStreamSynchronize. Per-SLOT (not global): concurrent slots' jobs
/// interleave on the stage worker, so each slot needs its own counter +
/// doorbell to avoid cross-talk.
pub struct SlotDoorbell {
    pub host: DoorbellBuf,
    /// Device u64 execution counter (incremented by the doorbell kernel).
    pub d_ctr: DeviceBuf,
    /// Host-side count of doorbell executions for this slot (worker increments
    /// at launch; the reply carries the expected seq to the spinner).
    pub execs: AtomicU64,
    /// True while the slot's next input token is already in d_tokens[0]
    /// (self-fed by the previous doorbell kernel) — the worker skips the
    /// per-job token write. Cleared by any non-doorbell job (prefill etc.).
    pub self_fed: AtomicBool,
}

struct ForwardJob {
    slot_id: usize,
    tokens: Vec<i32>,
    s: usize,
    past_len: usize,
    pending_accept: usize,
    speculative_mode: bool,
    capture_aux: bool,
    ingest_aux_prefill: bool,
    advance_df_ctx_only: bool,
    aux_seq: u64,
    spec_verify_drafts: Option<Vec<i32>>,
    visual_buf: Option<Arc<DeviceBuf>>,
    visual_splices: Vec<(usize, usize, usize)>,
    head_mode: HeadMode,
    /// Doorbell mode (qwen4 DP1): Some(1) = self-feed decode step (worker
    /// skips the token write when self_fed, publishes {seq,token,eos}, replies
    /// DoorbellSeq WITHOUT syncing). Some(b>1) = spec verify readout (worker
    /// publishes b argmax rows and spins itself before the fused drafter
    /// realign). None = legacy copy+sync reply.
    doorbell: Option<usize>,
    reply: Option<SyncSender<Result<ForwardReply, String>>>,
}

enum StageMsg {
    Forward {
        job: ForwardJob,
        in_ping: usize,
    },
    ForwardBatch {
        jobs: Vec<ForwardJob>,
        in_ping: usize,
    },
    EncodeImages {
        images: Vec<PreparedImage>,
        reply: SyncSender<Result<Arc<DeviceBuf>, String>>,
    },
    ResetSlot {
        slot_id: usize,
        ack: Option<SyncSender<Result<(), String>>>,
    },
    SaveSnapshot {
        slot_id: usize,
        ckpt_idx: usize,
        ack: Option<SyncSender<Result<(), String>>>,
    },
    RestoreSnapshot {
        slot_id: usize,
        ckpt_idx: usize,
        ack: Option<SyncSender<Result<(), String>>>,
    },
    /// GPU-local D2D broadcast of `[0..seq_len)` DSA KV + KDA + optional DFlash2 state from `src_slot` to `dst_slot`.
    CloneSlot {
        src_slot: usize,
        dst_slot: usize,
        seq_len: usize,
        include_dflash: bool,
        ack: Option<SyncSender<Result<(), String>>>,
    },
    FlushPendingKda {
        slot_id: usize,
        seq_len: usize,
        pending_accept: usize,
        ack: Option<SyncSender<Result<(), String>>>,
    },
    /// Sent directly to the last stage for DFlash2 ingest + next-block draft in 1 GPU round-trip!
    DFlash2IngestAndDraft {
        slot_id: usize,
        accept_len: usize,
        next_anchor: Option<i32>,
        reply: SyncSender<Result<Vec<i32>, String>>,
    },
    /// Sent directly to the last stage: (re)init the per-slot qwen4 MTP drafter
    /// state (reset + ingest the full prompt via self-recursion), prime the
    /// recycled stream from the prefill's final pre-mixer row, and draft the
    /// first K tokens — 1 GPU round-trip.
    MtpBeginAndDraft {
        slot_id: usize,
        prompt_ids: Vec<i32>,
        prime_row: usize,
        anchor: i32,
        k: usize,
        sample_params: Option<GpuSampleParams>,
        reply: SyncSender<Result<Vec<i32>, String>>,
    },
    ReadExpertHist {
        acc: Vec<(usize, Vec<u32>)>,
        reply: SyncSender<Result<Vec<(usize, Vec<u32>)>, String>>,
    },
    ResetExpertHist {
        ack: Option<SyncSender<Result<(), String>>>,
    },
    LoadQwen4Lora {
        adapter: Arc<ParsedQwen4Adapter>,
        reply: SyncSender<Result<Qwen4LoraStatus, String>>,
    },
    UnloadQwen4Lora {
        reply: SyncSender<Result<Qwen4LoraStatus, String>>,
    },
    ExtractQwen4Jepa {
        tokens: Vec<i32>,
        spans: Vec<(usize, usize)>,
        max_chunk: usize,
        reply: SyncSender<Result<(Vec<Vec<f32>>, Vec<Vec<f32>>, Vec<usize>), String>>,
    },
    RunQwen4JepaStage {
        tokens: Vec<i32>,
        in_streams: Option<Vec<Vec<u8>>>,
        spans: Vec<(usize, usize)>,
        max_chunk: usize,
        tap_layer: usize,
        reply: SyncSender<Result<Qwen4JepaStageOut, String>>,
    },
    Shutdown,
}

#[derive(Clone)]
struct AuxDstTarget {
    dst_ptr: usize,
    dst_dev: i32,
}

enum XferPayload {
    Single(ForwardJob),
    Batch(Vec<ForwardJob>),
}

struct XferJob {
    payload: XferPayload,
    ping: usize,
    stream_bytes: usize,
    tap_bytes: usize,
}

struct XferLink {
    tx: SyncSender<Option<XferJob>>,
    send_bufs: [DeviceBuf; 2],
    aux_send_bufs: [Vec<DeviceBuf>; 2],
    send_free_rx: [Receiver<()>; 2],
    send_ready_ev: [Arc<CudaEvent>; 2],
    xfer_done_ev: [Arc<CudaEvent>; 2],
}

pub struct SlotMeta {
    pub slot_id: usize,
    pub max_seq: usize,
    pub seq_len: usize,
    pub pending_accept: usize,
    pub ema_acc: f32,
    pub ema_rej: f32,
    pub cur_k: usize,
    pub aux_seq: u64,
}

fn choose_adaptive_k(ema_p: f32, cur_k: usize, active: usize, max_draft: usize) -> usize {
    let k_cap = if active >= 3 {
        3usize
    } else if active == 2 {
        5usize
    } else {
        7usize
    }
    .min(max_draft);
    if k_cap <= 3 {
        return k_cap;
    }
    // Calibrated v6 relative step costs for K = 3, 4, 5, 6, 7 (S = 4, 5, 6, 7, 8) on 4x CMP 170HX
    const COSTS: [f32; 5] = [1.00, 1.09, 1.17, 1.24, 1.31];
    let p = ema_p.clamp(0.10, 0.995);
    let score = |k: usize| -> f32 {
        let e_tok = if p >= 0.994 {
            (k + 1) as f32
        } else {
            (1.0 - p.powi((k + 1) as i32)) / (1.0 - p)
        };
        e_tok / COSTS[k - 3]
    };
    let clamped_cur = cur_k.clamp(3, k_cap);
    let cur_sc = score(clamped_cur);
    let mut best_k = clamped_cur;
    let mut best_sc = cur_sc;
    for k in 3..=k_cap {
        let sc = score(k);
        if sc > best_sc {
            best_sc = sc;
            best_k = k;
        }
    }
    if best_k != clamped_cur && best_sc > cur_sc * 1.03 {
        best_k
    } else {
        clamped_cur
    }
}

/// Token ID for `<|user|>` in GLM-5.3 tokenizer, used to locate the System+Tools preamble boundary.
const USER_ROLE_TOKEN_ID: i32 = 154827;
/// Token ID for `</think>` in GLM-5.3 tokenizer, used by the Adaptive Thinking-Budget Controller.
const END_THINK_TOKEN_ID: i32 = 154842;

/// Detect runaway repetition spirals inside `<think>` (same 24-token phrase repeated >=3 times in last 360 tokens).
fn has_thinking_loop(gen_ids: &[i32]) -> bool {
    const PAT_LEN: usize = 24;
    const WIN_LEN: usize = 360;
    let n = gen_ids.len();
    if n < 300 {
        return false;
    }
    let pat = &gen_ids[n - PAT_LEN..n];
    let win_start = n.saturating_sub(WIN_LEN);
    let win = &gen_ids[win_start..n];
    let mut count = 0usize;
    let mut i = 0usize;
    while i + PAT_LEN <= win.len() {
        if &win[i..i + PAT_LEN] == pat {
            count += 1;
            if count >= 3 {
                return true;
            }
            i += PAT_LEN;
        } else {
            i += 1;
        }
    }
    false
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrefixMatch {
    None,
    Live(usize),
    Ckpt(usize, usize),
}

impl PrefixMatch {
    pub fn matched_len(self) -> usize {
        match self {
            PrefixMatch::None => 0,
            PrefixMatch::Live(n) | PrefixMatch::Ckpt(_, n) => n,
        }
    }
}

#[derive(Clone, Default)]
pub struct SlotCacheState {
    pub live_tokens: Vec<i32>,
    pub live_has_dflash: bool,
    pub ckpt_tokens: [Vec<i32>; 2],
    pub ckpt_has_dflash: [bool; 2],
    pub last_used_tick: u64,
}

impl SlotCacheState {
    pub fn best_match(
        &self,
        prompt_ids: &[i32],
        want_dflash: bool,
        image_token_id: i32,
    ) -> PrefixMatch {
        if prompt_ids.len() <= 1 {
            return PrefixMatch::None;
        }
        // Never match at or past the first image placeholder token, since different images share the same ID.
        let first_img = prompt_ids
            .iter()
            .position(|&id| id == image_token_id)
            .unwrap_or(prompt_ids.len());
        // Strict prefix only: we always need >= 1 suffix token to produce next-token logits.
        let max_len = first_img.min(prompt_ids.len() - 1);
        if max_len == 0 {
            return PrefixMatch::None;
        }

        let is_valid = |toks: &[i32], has_df: bool| -> bool {
            !toks.is_empty()
                && toks.len() <= max_len
                && (!want_dflash || has_df)
                && prompt_ids[..toks.len()] == *toks
        };

        let mut best = PrefixMatch::None;
        let mut best_len = 0usize;

        if is_valid(&self.live_tokens, self.live_has_dflash) {
            best = PrefixMatch::Live(self.live_tokens.len());
            best_len = self.live_tokens.len();
        }
        for idx in 0..2 {
            if is_valid(&self.ckpt_tokens[idx], self.ckpt_has_dflash[idx])
                && self.ckpt_tokens[idx].len() > best_len
            {
                best = PrefixMatch::Ckpt(idx, self.ckpt_tokens[idx].len());
                best_len = self.ckpt_tokens[idx].len();
            }
        }
        best
    }

    /// Invalidate live state and any checkpoint whose token length exceeds `write_pos`
    /// (since DSA KV cache at `>= write_pos` is about to be overwritten).
    pub fn invalidate_above(&mut self, write_pos: usize) {
        self.live_tokens.clear();
        self.live_has_dflash = false;
        for idx in 0..2 {
            if self.ckpt_tokens[idx].len() > write_pos {
                self.ckpt_tokens[idx].clear();
                self.ckpt_has_dflash[idx] = false;
            }
        }
    }

    pub fn clear_all(&mut self) {
        self.live_tokens.clear();
        self.live_has_dflash = false;
        for idx in 0..2 {
            self.ckpt_tokens[idx].clear();
            self.ckpt_has_dflash[idx] = false;
        }
    }
}

struct SlotPoolInner {
    free: Vec<usize>,
    caches: Vec<SlotCacheState>,
    tick: u64,
}

pub struct SlotPool {
    inner: Mutex<SlotPoolInner>,
    cv: Condvar,
}

impl SlotPool {
    pub(crate) fn new(num_slots: usize) -> Self {
        Self {
            inner: Mutex::new(SlotPoolInner {
                free: (0..num_slots).rev().collect(),
                caches: (0..num_slots).map(|_| SlotCacheState::default()).collect(),
                tick: 0,
            }),
            cv: Condvar::new(),
        }
    }

    pub fn acquire_best(
        &self,
        prompt_ids: &[i32],
        want_dflash: bool,
        image_token_id: i32,
    ) -> (usize, PrefixMatch, SlotCacheState) {
        let mut g = self.inner.lock().unwrap();
        loop {
            if !g.free.is_empty() {
                let mut best_pos = 0usize;
                let mut best_match = PrefixMatch::None;
                let mut best_len = 0usize;
                let mut best_is_live = false;
                let mut best_tick = 0u64;

                for (pos, &slot_id) in g.free.iter().enumerate() {
                    let st = &g.caches[slot_id];
                    let m = st.best_match(prompt_ids, want_dflash, image_token_id);
                    let mlen = m.matched_len();
                    let is_live = matches!(m, PrefixMatch::Live(_));
                    if mlen > best_len
                        || (mlen > 0
                            && mlen == best_len
                            && (is_live && !best_is_live
                                || (is_live == best_is_live && st.last_used_tick > best_tick)))
                    {
                        best_pos = pos;
                        best_match = m;
                        best_len = mlen;
                        best_is_live = is_live;
                        best_tick = st.last_used_tick;
                    }
                }

                // On a miss, evict the least-recently-used free slot (preferring cold/empty slots first)
                if best_len == 0 {
                    let mut lru_pos = 0usize;
                    let mut lru_key = (usize::MAX, u64::MAX);
                    for (pos, &slot_id) in g.free.iter().enumerate() {
                        let st = &g.caches[slot_id];
                        let stored = st
                            .live_tokens
                            .len()
                            .max(st.ckpt_tokens[0].len())
                            .max(st.ckpt_tokens[1].len());
                        let key = (if stored == 0 { 0 } else { 1 }, st.last_used_tick);
                        if key < lru_key {
                            lru_key = key;
                            lru_pos = pos;
                        }
                    }
                    best_pos = lru_pos;
                }

                let slot_id = g.free.swap_remove(best_pos);
                let cache_state = std::mem::take(&mut g.caches[slot_id]);
                return (slot_id, best_match, cache_state);
            }
            g = self.cv.wait(g).unwrap();
        }
    }

    pub fn try_acquire_lru(&self) -> Option<(usize, SlotCacheState)> {
        let mut g = self.inner.lock().unwrap();
        if g.free.is_empty() {
            return None;
        }
        let mut lru_pos = 0usize;
        let mut lru_key = (usize::MAX, u64::MAX);
        for (pos, &slot_id) in g.free.iter().enumerate() {
            let st = &g.caches[slot_id];
            let stored = st
                .live_tokens
                .len()
                .max(st.ckpt_tokens[0].len())
                .max(st.ckpt_tokens[1].len());
            let key = (if stored == 0 { 0 } else { 1 }, st.last_used_tick);
            if key < lru_key {
                lru_key = key;
                lru_pos = pos;
            }
        }
        let slot_id = g.free.swap_remove(lru_pos);
        let cache_state = std::mem::take(&mut g.caches[slot_id]);
        Some((slot_id, cache_state))
    }

    pub fn release_with_state(&self, id: usize, mut state: SlotCacheState) {
        let mut g = self.inner.lock().unwrap();
        g.tick = g.tick.wrapping_add(1);
        state.last_used_tick = g.tick;
        g.caches[id] = state;
        g.free.push(id);
        self.cv.notify_one();
    }

    pub fn cache_lengths(&self) -> Vec<(usize, usize, usize)> {
        let g = self.inner.lock().unwrap();
        g.caches
            .iter()
            .map(|c| (c.live_tokens.len(), c.ckpt_tokens[0].len(), c.ckpt_tokens[1].len()))
            .collect()
    }

    /// Non-blocking peek used by multi-replica routers to find `(free_slots, best_live_match_len)`
    /// without mutating slot state. Checks free slots first, then all slots (so busy cache owners
    /// can still be identified when all replicas are saturated).
    pub fn peek_best_prefix_match(&self, prompt_ids: &[i32], image_token_id: i32) -> (usize, usize) {
        let g = self.inner.lock().unwrap();
        let free_cnt = g.free.len();
        let mut best_free = 0usize;
        for &slot_id in &g.free {
            let m = g.caches[slot_id].best_match(prompt_ids, false, image_token_id);
            best_free = best_free.max(m.matched_len());
        }
        if free_cnt > 0 {
            return (free_cnt, best_free);
        }
        let mut best_any = 0usize;
        for st in &g.caches {
            let m = st.best_match(prompt_ids, false, image_token_id);
            best_any = best_any.max(m.matched_len());
        }
        (0, best_any)
    }

    /// Clear all stored KV prefix metadata across every slot (used when live weights
    /// change via LoRA load/unload so stale KV caches are never reused).
    pub fn invalidate_all_caches(&self) {
        let mut g = self.inner.lock().unwrap();
        for c in &mut g.caches {
            *c = SlotCacheState::default();
        }
    }
}

pub struct SlotLease {
    pool: Arc<SlotPool>,
    active_requests: Arc<AtomicUsize>,
    pub meta: SlotMeta,
    pub prefix_match: PrefixMatch,
    pub cache_state: SlotCacheState,
    pub committed: bool,
}

impl SlotLease {
    pub(crate) fn new(
        pool: Arc<SlotPool>,
        active_requests: Arc<AtomicUsize>,
        meta: SlotMeta,
        prefix_match: PrefixMatch,
        cache_state: SlotCacheState,
    ) -> Self {
        Self {
            pool,
            active_requests,
            meta,
            prefix_match,
            cache_state,
            committed: false,
        }
    }
}

impl Drop for SlotLease {
    fn drop(&mut self) {
        self.active_requests.fetch_sub(1, Ordering::Relaxed);
        let mut state = std::mem::take(&mut self.cache_state);
        if !self.committed {
            state.live_tokens.clear();
            state.live_has_dflash = false;
        }
        self.pool.release_with_state(self.meta.slot_id, state);
    }
}

pub struct GenerateOutput {
    pub gen_ids: Vec<i32>,
    pub finish_reason: &'static str,
    pub prefill_ms: f64,
    pub spec_steps: usize,
    pub accepted_drafts: usize,
    pub cached_tokens: usize,
    /// Online-JEPA replay labeling payload — populated ONLY by the NemoChonk
    /// JEPA decode path when a JEPA head is loaded; `None` everywhere else.
    pub jepa_label: Option<JepaCompletionLabel>,
}

#[derive(Clone)]
pub struct PrefillReady {
    pub first_argmax: Option<i32>,
    pub first_logits: Option<Arc<Vec<f32>>>,
    pub prefill_ms: f64,
    pub cached_tokens: usize,
    pub has_images: bool,
    pub has_dflash: bool,
    /// Scratch row of the LAST prefill chunk's final pre-mixer stream (the
    /// hidden that produced first_tok) — the qwen4 MTP drafter junction prime.
    pub mtp_prime_row: usize,
}

pub struct PipelineEngine {
    pub tc: TextConfig,
    /// Family id of the loaded model ("glm5" / "qwen4"); forward entry points
    /// reject non-GLM families with a clean error.
    pub family_id: String,
    /// Sync-free decode doorbell available (qwen4 single-stage only).
    pub doorbell_enabled: bool,
    /// Per-slot doorbells (empty for GLM / multi-stage pipelines).
    pub slot_doorbells: Vec<Arc<SlotDoorbell>>,
    pub vision_cfg: Option<VisionConfig>,
    pub image_token_id: i32,
    pub max_chunk_tokens: usize,
    pub max_seq_per_slot: usize,
    pub total_kv_tokens: usize,
    pub num_slots: usize,
    pub has_dflash2: bool,
    pub dflash2_sliding_window: usize,
    /// qwen4 native MTP drafter wired into the last-stage worker (alternative
    /// to DFlash2; GLM never sets this).
    pub has_mtp: bool,
    /// MTP draft depth K (fixed per request; no adaptive shortening).
    pub mtp_k: usize,
    stage0_tx: SyncSender<StageMsg>,
    stage3_tx: SyncSender<StageMsg>,
    stage_txs: Vec<SyncSender<StageMsg>>,
    pool: Arc<SlotPool>,
    active_requests: Arc<AtomicUsize>,
    next_aux_seq: AtomicU64,
    pub telemetry: Arc<LiveTelemetry>,
    workers: Vec<JoinHandle<()>>,
}

impl PipelineEngine {
    /// Convert a loaded `BreadginEngine` into a pipelined worker engine with `num_slots` concurrent KV slots.
    pub fn from_engine(
        engine: BreadginEngine,
        num_slots: usize,
        max_seq_per_slot: usize,
    ) -> Result<Self, String> {
        let num_stages = engine.stages.len();
        assert!(num_stages >= 1, "PipelineEngine expects at least 1 stage");
        let tc = engine.config.text_config.clone();
        let engine_family_id = engine.family.id().to_string();
        let vision_cfg = if engine.vision.is_some() {
            engine.config.vision_config.clone()
        } else {
            None
        };
        let image_token_id = engine.config.image_token_id;
        let max_chunk_tokens = engine.max_chunk_tokens;
        let has_dflash2 = engine.dflash2.is_some();
        let dflash2_sliding_window = engine.dflash2.as_ref().map(|d| d.cfg.sliding_window).unwrap_or(0);
        let tap_layers: Option<Vec<usize>> = engine.dflash2.as_ref().map(|d| d.tap_layers_0based.clone());
        let dflash_dev = engine.dflash2.as_ref().map(|d| d.dev).unwrap_or(0);
        let mtp_opt = engine.mtp;
        let has_mtp = mtp_opt.is_some();

        // Snapshot static layer & GPU topology for live dashboard telemetry before moving stages into workers
        let mut layers_meta: Vec<LayerMeta> = Vec::with_capacity(tc.num_hidden_layers);
        let mut stages_meta: Vec<StageStaticMeta> = Vec::with_capacity(num_stages);
        for (stage_idx, st) in engine.stages.iter().enumerate() {
            stages_meta.push(StageStaticMeta {
                gpu_id: st.dev,
                layer_start: st.layer_start,
                layer_end: st.layer_end,
                fixed_gib: st.fixed_bytes as f64 / 1073741824.0,
                experts_gib: st.expert_bytes as f64 / 1073741824.0,
                total_hbm_gib: st.total_hbm_bytes as f64 / 1073741824.0,
                has_vision: stage_idx == 0 && engine.vision.is_some(),
                has_dflash2: stage_idx + 1 == num_stages && engine.dflash2.is_some(),
            });
            for lw in &st.layers {
                let attn_type = match lw.attn {
                    AttnWeights::Kda(_) => "KDA",
                    AttnWeights::Dsa(_) => "DSA",
                    AttnWeights::Gdn(_) => "GDN",
                    AttnWeights::Qsa(_) => "QSA",
                };
                let (mlp_type, n_experts) = match &lw.mlp {
                    MlpWeights::Dense(_) => ("Dense", 0),
                    MlpWeights::Moe(m) => ("MoE", m.experts.len()),
                };
                layers_meta.push(LayerMeta {
                    layer_idx: lw.layer_idx,
                    gpu_id: st.dev,
                    attn_type,
                    mlp_type,
                    n_experts,
                });
            }
        }
        let telemetry = Arc::new(LiveTelemetry::new(num_slots, layers_meta, stages_meta));

        // Allocate per-slot DFlash2Caches + 2 prefix-cache snapshots on the DFlash2 device (last stage) first so upstream stages know exact tap destination pointers!
        let mut slot_df_caches: Vec<Option<DFlash2Cache>> = Vec::with_capacity(num_slots);
        let mut slot_df_snaps: Vec<[Option<DFlash2Snapshot>; 2]> = Vec::with_capacity(num_slots);
        if let Some(ref df) = engine.dflash2 {
            set_device(df.dev)?;
            set_stream(std::ptr::null_mut())?;
            for _ in 0..num_slots {
                slot_df_caches.push(Some(DFlash2Cache::new(df.dev, max_seq_per_slot, max_chunk_tokens, &df.cfg)?));
                slot_df_snaps.push([
                    Some(DFlash2Snapshot::new(df.dev, &df.cfg)?),
                    Some(DFlash2Snapshot::new(df.dev, &df.cfg)?),
                ]);
            }
            sync_device()?;
        } else {
            for _ in 0..num_slots {
                slot_df_caches.push(None);
                slot_df_snaps.push([None, None]);
            }
        }

        // Per-slot qwen4 MTP drafter states (last-stage device; ~1.5 KiB tails
        // + QSA KV pool per slot). Allocated here so the worker owns them like
        // the DFlash2 caches.
        let mut slot_mtp_states: Vec<MtpSlotState> = Vec::new();
        if let Some(ref m) = mtp_opt {
            for _ in 0..num_slots {
                slot_mtp_states.push(m.new_slot(&tc)?);
            }
            sync_device()?;
        }

        // Per-slot sync-free decode doorbells (qwen4 DP1, single-stage only):
        // mapped pinned {seq,token,eos} + device u64 counter per slot. The
        // last-stage worker launches the doorbell kernel after each doorbell
        // job's body; the host spins on seq (zero-copy) instead of syncing.
        let doorbell_enabled = engine_family_id == "qwen4" && num_stages == 1;
        let mut slot_doorbells: Vec<Arc<SlotDoorbell>> = Vec::new();
        if doorbell_enabled {
            let dev = engine.stages.last().unwrap().dev;
            set_device(dev)?;
            for _ in 0..num_slots {
                slot_doorbells.push(Arc::new(SlotDoorbell {
                    host: DoorbellBuf::alloc(0)?,
                    d_ctr: DeviceBuf::alloc_zeroed(dev, 8)?,
                    execs: AtomicU64::new(0),
                    self_fed: AtomicBool::new(false),
                }));
            }
            sync_device()?;
        }

        // Pre-compute per-stage aux tap destination pointers for every slot
        let mut stage_aux_targets: Vec<Vec<Vec<AuxDstTarget>>> = Vec::with_capacity(num_stages);
        for st in &engine.stages {
            let mut per_slot = Vec::with_capacity(num_slots);
            for slot_id in 0..num_slots {
                let mut local_targets = Vec::new();
                if let (Some(ref taps), Some(ref dfc)) = (&tap_layers, &slot_df_caches[slot_id]) {
                    for lw in &st.layers {
                        if let Some(global_idx) = taps.iter().position(|&t| t == lw.layer_idx) {
                            local_targets.push(AuxDstTarget {
                                dst_ptr: dfc.aux_tap_bufs[global_idx].as_mut_ptr() as usize,
                                dst_dev: dflash_dev,
                            });
                        }
                    }
                }
                per_slot.push(local_targets);
            }
            stage_aux_targets.push(per_slot);
        }

        // Allocate per-stage per-slot LayerStates, 2x KDA prefix-cache snapshots, and ping-pong receive buffers
        let stream_buf_bytes = max_chunk_tokens * tc.hc_mult * tc.hidden_size * 2;
        let mut all_stage_slot_states: Vec<Vec<Vec<LayerState>>> = Vec::with_capacity(num_stages);
        let mut all_stage_slot_kda_snaps: Vec<Vec<[Vec<Option<KdaStateSnapshot>>; 2]>> =
            Vec::with_capacity(num_stages);
        let mut all_stage_recv_bufs: Vec<Option<[DeviceBuf; 2]>> = Vec::with_capacity(num_stages);
        let mut recv_ptrs_by_stage: Vec<[usize; 2]> = vec![[0, 0]; num_stages];

        for (stage_idx, st) in engine.stages.iter().enumerate() {
            set_device(st.dev)?;
            set_stream(std::ptr::null_mut())?;
            if stage_idx > 0 {
                let b0 = DeviceBuf::alloc(st.dev, stream_buf_bytes)?;
                let b1 = DeviceBuf::alloc(st.dev, stream_buf_bytes)?;
                recv_ptrs_by_stage[stage_idx] = [b0.as_mut_ptr() as usize, b1.as_mut_ptr() as usize];
                all_stage_recv_bufs.push(Some([b0, b1]));
            } else {
                all_stage_recv_bufs.push(None);
            }
            let mut per_slot = Vec::with_capacity(num_slots);
            let mut per_slot_snaps = Vec::with_capacity(num_slots);
            for _ in 0..num_slots {
                let mut local = Vec::with_capacity(st.layers.len());
                let mut snap0 = Vec::with_capacity(st.layers.len());
                let mut snap1 = Vec::with_capacity(st.layers.len());
                for lw in &st.layers {
                    match lw.attn {
                        AttnWeights::Kda(_) => {
                            local.push(LayerState::Kda(KdaLayerState::new(st.dev, &tc)?));
                            snap0.push(Some(KdaStateSnapshot::new(st.dev, &tc)?));
                            snap1.push(Some(KdaStateSnapshot::new(st.dev, &tc)?));
                        }
                        AttnWeights::Dsa(_) => {
                            local.push(LayerState::Dsa(DsaLayerState::new(st.dev, max_seq_per_slot, &tc)?));
                            snap0.push(None);
                            snap1.push(None);
                        }
                        AttnWeights::Gdn(_) => {
                            local.push(LayerState::Gdn(GdnLayerState::new(st.dev, &tc)?));
                            snap0.push(None);
                            snap1.push(None);
                        }
                        AttnWeights::Qsa(_) => {
                            local.push(LayerState::Qsa(QsaLayerState::new(st.dev, max_seq_per_slot, &tc)?));
                            snap0.push(None);
                            snap1.push(None);
                        }
                    }
                }
                // Qwen4: trailing per-slot PLE n-gram state (see
                // BreadginEngine::alloc_seq_cache) — index `st.layers.len()`.
                if st.family_id == "qwen4" {
                    local.push(LayerState::Qwen4Ple(
                        crate::qwen4_forward::Qwen4PleState::new(st.dev, &tc)?,
                    ));
                }
                per_slot.push(local);
                per_slot_snaps.push([snap0, snap1]);
            }
            sync_device()?;
            all_stage_slot_states.push(per_slot);
            all_stage_slot_kda_snaps.push(per_slot_snaps);
        }

        // Create stage channels (0 -> 1 -> 2 -> 3) and ping-pong buffer-free channels (i+1 -> i)
        let mut stage_txs: Vec<SyncSender<StageMsg>> = Vec::with_capacity(num_stages);
        let mut stage_rxs: Vec<Option<Receiver<StageMsg>>> = Vec::with_capacity(num_stages);
        for _ in 0..num_stages {
            let (tx, rx) = mpsc::sync_channel::<StageMsg>(64);
            stage_txs.push(tx);
            stage_rxs.push(Some(rx));
        }

        let mut free_txs: Vec<Option<[SyncSender<()>; 2]>> = (0..num_stages).map(|_| None).collect();
        let mut free_rxs: Vec<Option<[Receiver<()>; 2]>> = (0..num_stages).map(|_| None).collect();
        let mut stage_peer_ready_evs: Vec<Option<[Arc<CudaEvent>; 2]>> = (0..num_stages).map(|_| None).collect();
        let mut stage_recv_done_evs: Vec<Option<[Arc<CudaEvent>; 2]>> = (0..num_stages).map(|_| None).collect();
        let mut xfer_peer_ready_evs: Vec<Option<[Arc<CudaEvent>; 2]>> = (0..num_stages).map(|_| None).collect();
        let mut xfer_recv_done_evs: Vec<Option<[Arc<CudaEvent>; 2]>> = (0..num_stages).map(|_| None).collect();
        for stage_idx in 0..(num_stages - 1) {
            let (tx0, rx0) = mpsc::sync_channel::<()>(2);
            let (tx1, rx1) = mpsc::sync_channel::<()>(2);
            // Pre-populate both ping-pong buffers as free!
            tx0.send(()).unwrap();
            tx1.send(()).unwrap();
            free_txs[stage_idx + 1] = Some([tx0, tx1]);
            free_rxs[stage_idx] = Some([rx0, rx1]);
            let src_dev = engine.stages[stage_idx].dev;
            let dst_dev = engine.stages[stage_idx + 1].dev;
            let pr = [
                Arc::new(CudaEvent::new(src_dev)?),
                Arc::new(CudaEvent::new(src_dev)?),
            ];
            let rd = [
                Arc::new(CudaEvent::new(dst_dev)?),
                Arc::new(CudaEvent::new(dst_dev)?),
            ];
            xfer_peer_ready_evs[stage_idx] = Some([pr[0].clone(), pr[1].clone()]);
            stage_peer_ready_evs[stage_idx + 1] = Some(pr);
            xfer_recv_done_evs[stage_idx] = Some([rd[0].clone(), rd[1].clone()]);
            stage_recv_done_evs[stage_idx + 1] = Some(rd);
        }

        let stage0_tx = stage_txs[0].clone();
        let stage3_tx = stage_txs[num_stages - 1].clone();

        // Spawn 4 dedicated per-GPU worker threads + 3 dedicated async PCIe transfer threads (100% compute/PCIe overlap!)
        let mut stages_iter = engine.stages.into_iter();
        let mut states_iter = all_stage_slot_states.into_iter();
        let mut kda_snaps_iter = all_stage_slot_kda_snaps.into_iter();
        let mut recv_iter = all_stage_recv_bufs.into_iter();
        let mut aux_iter = stage_aux_targets.into_iter();
        let mut dflash2_opt = engine.dflash2;
        let mut mtp_take = mtp_opt;
        let mut vision_opt = engine.vision;
        let mut df_caches_opt = Some(slot_df_caches);
        let mut df_snaps_opt = Some(slot_df_snaps);
        let mut workers = Vec::with_capacity(num_stages * 2);

        let active_requests = Arc::new(AtomicUsize::new(0));
        let aux_ready_seq: Arc<Vec<[AtomicU64; 3]>> = Arc::new(
            (0..num_slots)
                .map(|_| [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)])
                .collect(),
        );
        let hidden_bytes = tc.hidden_size * 2;

        for stage_idx in 0..num_stages {
            let st = stages_iter.next().unwrap();
            let slot_states = states_iter.next().unwrap();
            let slot_kda_snaps = kda_snaps_iter.next().unwrap();
            let recv_bufs = recv_iter.next().unwrap();
            let aux_targets = aux_iter.next().unwrap();
            let rx = stage_rxs[stage_idx].take().unwrap();
            let prev_free_tx = free_txs[stage_idx].take();
            let prev_peer_ready_ev = stage_peer_ready_evs[stage_idx].take();
            let prev_recv_done_ev = stage_recv_done_evs[stage_idx].take();
            let is_first = stage_idx == 0;
            let is_last = stage_idx + 1 == num_stages;

            let xfer_link = if !is_last {
                set_device(st.dev)?;
                set_stream(std::ptr::null_mut())?;
                let sb0 = DeviceBuf::alloc(st.dev, stream_buf_bytes)?;
                let sb1 = DeviceBuf::alloc(st.dev, stream_buf_bytes)?;
                let send_ptrs = [sb0.as_ptr() as usize, sb1.as_ptr() as usize];
                let n_local_taps = aux_targets.first().map(|v| v.len()).unwrap_or(0);
                let tap_max_bytes = max_chunk_tokens * tc.hidden_size * 2;
                let mut aux_sb0 = Vec::with_capacity(n_local_taps);
                let mut aux_sb1 = Vec::with_capacity(n_local_taps);
                let mut aux_send_ptrs = [Vec::with_capacity(n_local_taps), Vec::with_capacity(n_local_taps)];
                for _ in 0..n_local_taps {
                    let a0 = DeviceBuf::alloc(st.dev, tap_max_bytes)?;
                    let a1 = DeviceBuf::alloc(st.dev, tap_max_bytes)?;
                    aux_send_ptrs[0].push(a0.as_ptr() as usize);
                    aux_send_ptrs[1].push(a1.as_ptr() as usize);
                    aux_sb0.push(a0);
                    aux_sb1.push(a1);
                }
                let send_ready_ev = [
                    Arc::new(CudaEvent::new(st.dev)?),
                    Arc::new(CudaEvent::new(st.dev)?),
                ];
                let xfer_done_ev = [
                    Arc::new(CudaEvent::new(st.dev)?),
                    Arc::new(CudaEvent::new(st.dev)?),
                ];
                sync_device()?;

                let (xfer_tx, xfer_rx) = mpsc::sync_channel::<Option<XferJob>>(8);
                let (sfree_tx0, sfree_rx0) = mpsc::sync_channel::<()>(2);
                let (sfree_tx1, sfree_rx1) = mpsc::sync_channel::<()>(2);
                sfree_tx0.send(()).unwrap();
                sfree_tx1.send(()).unwrap();
                let send_free_tx = [sfree_tx0, sfree_tx1];

                let next_tx = stage_txs[stage_idx + 1].clone();
                let next_recv_ptrs = recv_ptrs_by_stage[stage_idx + 1];
                let next_free_rx = free_rxs[stage_idx].take().unwrap();
                let src_dev = st.dev;
                let dst_dev = (stage_idx + 1) as i32;
                let aux_targets_xfer = aux_targets.clone();
                let aux_ready_xfer = aux_ready_seq.clone();
                let send_ready_ev_x = [send_ready_ev[0].clone(), send_ready_ev[1].clone()];
                let xfer_done_ev_x = [xfer_done_ev[0].clone(), xfer_done_ev[1].clone()];
                let peer_ready_ev_x = xfer_peer_ready_evs[stage_idx].take().unwrap();
                let recv_done_ev_x = xfer_recv_done_evs[stage_idx].take().unwrap();

                let xh = thread::Builder::new()
                    .name(format!("breadgin-xfer{}to{}", src_dev, dst_dev))
                    .spawn(move || {
                        let xfer_stream = match CudaStream::new(src_dev) {
                            Ok(s) => s,
                            Err(e) => {
                                eprintln!("[breadgin-xfer{}to{}] stream init failed: {}", src_dev, dst_dev, e);
                                return;
                            }
                        };
                        while let Ok(Some(xj)) = xfer_rx.recv() {
                            let p = xj.ping;
                            let mut err_msg: Option<String> = None;
                            // Wait on GPU event (NO CPU sync!) for src stage's D2D copy into send_bufs[p]
                            if let Err(e) = send_ready_ev_x[p].wait_on(&xfer_stream) {
                                err_msg = Some(format!("wait send_ready_ev failed: {}", e));
                            }
                            // For decode (not prefill ingest), send streams_a FIRST and wake next GPU immediately,
                            // overlapping aux_tap PCIe copy 100% with downstream GPU compute!
                            let defer_aux = match &xj.payload {
                                XferPayload::Single(job) => job.capture_aux && !job.ingest_aux_prefill,
                                XferPayload::Batch(_) => true,
                            };
                            let mut deferred_aux_items: Vec<(usize, usize, usize, u64)> = Vec::new();
                            if err_msg.is_none() {
                                if defer_aux {
                                    match &xj.payload {
                                        XferPayload::Single(job) => {
                                            deferred_aux_items.push((job.slot_id, 0, xj.tap_bytes, job.aux_seq));
                                        }
                                        XferPayload::Batch(jobs) => {
                                            let mut tok_off = 0usize;
                                            for job in jobs {
                                                if job.capture_aux {
                                                    deferred_aux_items.push((job.slot_id, tok_off, job.s * hidden_bytes, job.aux_seq));
                                                }
                                                tok_off += job.s;
                                            }
                                        }
                                    }
                                } else if let XferPayload::Single(job) = &xj.payload {
                                    if job.capture_aux {
                                        let sid = job.slot_id;
                                        for (k, tgt) in aux_targets_xfer[sid].iter().enumerate() {
                                            let rc = unsafe {
                                                breadgin_kernels::breadgin_memcpy_peer_async(
                                                    tgt.dst_ptr as *mut c_void,
                                                    tgt.dst_dev,
                                                    aux_send_ptrs[p][k] as *const c_void,
                                                    src_dev,
                                                    xj.tap_bytes,
                                                    xfer_stream.raw,
                                                )
                                            };
                                            if rc != 0 {
                                                err_msg = Some(format!("aux peer async failed: {}", rc));
                                                break;
                                            }
                                        }
                                    }
                                }
                            }
                            if err_msg.is_none() {
                                if next_free_rx[p].recv().is_err() {
                                    break;
                                }
                                // Wait on GPU event (NO CPU sync!) for dst stage to finish reading previous recv_bufs[p]
                                if let Err(e) = recv_done_ev_x[p].wait_on(&xfer_stream) {
                                    err_msg = Some(format!("wait recv_done_ev failed: {}", e));
                                } else {
                                    let rc = unsafe {
                                        breadgin_kernels::breadgin_memcpy_peer_async(
                                            next_recv_ptrs[p] as *mut c_void,
                                            dst_dev,
                                            send_ptrs[p] as *const c_void,
                                            src_dev,
                                            xj.stream_bytes,
                                            xfer_stream.raw,
                                        )
                                    };
                                    if rc != 0 {
                                        err_msg = Some(format!("stage peer async failed: {}", rc));
                                    } else if let Err(e) = peer_ready_ev_x[p].record(&xfer_stream) {
                                        err_msg = Some(format!("record peer_ready_ev failed: {}", e));
                                    }
                                }
                            }
                            if let Some(e) = err_msg {
                                let _ = xfer_done_ev_x[p].record(&xfer_stream);
                                let _ = send_free_tx[p].send(());
                                match xj.payload {
                                    XferPayload::Single(job) => {
                                        if let Some(rep) = job.reply {
                                            let _ = rep.send(Err(e));
                                        }
                                    }
                                    XferPayload::Batch(jobs) => {
                                        for job in jobs {
                                            if let Some(rep) = job.reply {
                                                let _ = rep.send(Err(e.clone()));
                                            }
                                        }
                                    }
                                }
                            } else {
                                // Wake next GPU IMMEDIATELY (ZERO xfer_stream.sync() on critical path!) so next GPU
                                // pre-queues recv_d2d + CUDA Graph on hardware behind peer_ready_ev_x[p]!
                                let msg = match xj.payload {
                                    XferPayload::Single(job) => StageMsg::Forward { job, in_ping: p },
                                    XferPayload::Batch(jobs) => StageMsg::ForwardBatch { jobs, in_ping: p },
                                };
                                let _ = next_tx.send(msg);
                                if !deferred_aux_items.is_empty() {
                                    let _ = set_device(src_dev);
                                    for &(sid, tok_off, bytes, _seq) in &deferred_aux_items {
                                        for (k, tgt) in aux_targets_xfer[sid].iter().enumerate() {
                                            let src_ptr = (aux_send_ptrs[p][k] + tok_off * hidden_bytes) as *const c_void;
                                            let _ = unsafe {
                                                breadgin_kernels::breadgin_memcpy_peer_async(
                                                    tgt.dst_ptr as *mut c_void,
                                                    tgt.dst_dev,
                                                    src_ptr,
                                                    src_dev,
                                                    bytes,
                                                    xfer_stream.raw,
                                                )
                                            };
                                        }
                                    }
                                    let _ = xfer_done_ev_x[p].record(&xfer_stream);
                                    let _ = xfer_stream.sync();
                                    for &(sid, _, _, seq) in &deferred_aux_items {
                                        if seq > 0 && stage_idx < 3 {
                                            aux_ready_xfer[sid][stage_idx].store(seq, Ordering::Release);
                                        }
                                    }
                                } else {
                                    let _ = xfer_done_ev_x[p].record(&xfer_stream);
                                }
                                let _ = send_free_tx[p].send(());
                            }
                        }
                    })
                    .map_err(|e| format!("spawn xfer thread: {}", e))?;
                workers.push(xh);

                Some(XferLink {
                    tx: xfer_tx,
                    send_bufs: [sb0, sb1],
                    aux_send_bufs: [aux_sb0, aux_sb1],
                    send_free_rx: [sfree_rx0, sfree_rx1],
                    send_ready_ev,
                    xfer_done_ev,
                })
            } else {
                None
            };

            let next_ctrl_tx = if !is_last {
                Some(stage_txs[stage_idx + 1].clone())
            } else {
                None
            };
            let tc_w = tc.clone();
            let taps_w = tap_layers.clone();
            let df_model = if is_last { dflash2_opt.take() } else { None };
            let mtp_model = if is_last { mtp_take.take() } else { None };
            let mtp_slots = if is_last { std::mem::take(&mut slot_mtp_states) } else { Vec::new() };
            let db_slots = if is_last { slot_doorbells.clone() } else { Vec::new() };
            let vis_model = if is_first { vision_opt.take() } else { None };
            let df_caches = if is_last { df_caches_opt.take().unwrap() } else { Vec::new() };
            let df_snaps = if is_last { df_snaps_opt.take().unwrap() } else { Vec::new() };
            let active_w = active_requests.clone();
            let aux_ready_w = aux_ready_seq.clone();
            let tel_w = telemetry.clone();

            let handle = thread::Builder::new()
                .name(format!("breadgin-gpu{}", st.dev))
                .spawn(move || {
                    stage_worker_loop(
                        stage_idx,
                        is_first,
                        is_last,
                        st,
                        tc_w,
                        taps_w,
                        recv_bufs,
                        slot_states,
                        slot_kda_snaps,
                        aux_targets,
                        rx,
                        prev_free_tx,
                        prev_peer_ready_ev,
                        prev_recv_done_ev,
                        xfer_link,
                        next_ctrl_tx,
                        vis_model,
                        df_model,
                        df_caches,
                        df_snaps,
                        mtp_model,
                        mtp_slots,
                        db_slots,
                        active_w,
                        aux_ready_w,
                        tel_w,
                    );
                })
                .map_err(|e| format!("spawn gpu{} worker: {}", stage_idx, e))?;
            workers.push(handle);
        }

        let total_kv_tokens = max_seq_per_slot * num_slots;
        eprintln!(
            "[breadgin-pipeline] {}-stage worker pipeline ONLINE: {} concurrent slots x {} max_seq = {} total KV tokens (max_chunk={}, async PCIe xfer, multi-user batching)",
            num_stages, num_slots, max_seq_per_slot, total_kv_tokens, max_chunk_tokens
        );

        Ok(Self {
            tc,
            family_id: engine_family_id,
            doorbell_enabled,
            slot_doorbells,
            vision_cfg,
            image_token_id,
            max_chunk_tokens,
            max_seq_per_slot,
            total_kv_tokens,
            num_slots,
            has_dflash2,
            dflash2_sliding_window,
            has_mtp,
            mtp_k: 2,
            stage0_tx,
            stage3_tx,
            stage_txs,
            pool: Arc::new(SlotPool::new(num_slots)),
            active_requests,
            next_aux_seq: AtomicU64::new(1),
            telemetry,
            workers,
        })
    }

    pub fn active_requests(&self) -> usize {
        self.active_requests.load(Ordering::Relaxed)
    }

    /// Clean rejection for families whose forward pass is not implemented yet.
    /// Qwen4 forward is wired (single-GPU) and DFlash2 speculative decoding is
    /// supported for qwen4 (RadixArk drafter); vision input stays GLM-only.
    fn ensure_forward_supported(&self) -> Result<(), String> {
        match self.family_id.as_str() {
            "glm5" | "qwen4" => {
                if self.family_id == "qwen4" && self.vision_cfg.is_some() {
                    return Err("vision input is not supported for qwen4".to_string());
                }
                Ok(())
            }
            other => Err(format!(
                "forward not implemented for family '{}' — model loads but cannot generate yet",
                other
            )),
        }
    }

    pub fn slot_cache_lengths(&self) -> Vec<(usize, usize, usize)> {
        self.pool.cache_lengths()
    }

    /// Read live GPU-side MoE expert activation counts (`(layer_idx, Vec<u32>)` for all 42 MoE layers).
    /// Copies only ~11 KiB per GPU (~8 us) with zero impact on CUDA Graphs.
    pub fn read_expert_hist(&self) -> Result<Vec<(usize, Vec<u32>)>, String> {
        let (tx, rx) = mpsc::sync_channel(1);
        self.stage0_tx
            .send(StageMsg::ReadExpertHist {
                acc: Vec::with_capacity(self.tc.num_hidden_layers),
                reply: tx,
            })
            .map_err(|_| "pipeline closed".to_string())?;
        rx.recv().map_err(|_| "expert hist reply dropped".to_string())?
    }

    /// Reset GPU-side MoE expert activation histograms and global telemetry counters.
    pub fn reset_telemetry(&self) -> Result<(), String> {
        self.telemetry.reset_counters();
        let (tx, rx) = mpsc::sync_channel(1);
        self.stage0_tx
            .send(StageMsg::ResetExpertHist { ack: Some(tx) })
            .map_err(|_| "pipeline closed".to_string())?;
        rx.recv().map_err(|_| "reset expert hist ack dropped".to_string())??;
        Ok(())
    }

    /// Hot-load a parsed Qwen4/Agnes BF16 LoRA adapter across all stages and invalidate KV caches.
    pub fn load_qwen4_lora(&self, adapter: Arc<ParsedQwen4Adapter>) -> Result<Qwen4LoraStatus, String> {
        if self.family_id != "qwen4" {
            return Err("load_qwen4_lora is only supported for Qwen4/Agnes pipelines".to_string());
        }
        let mut last_status = Qwen4LoraStatus::default();
        let mut total_ms = 0.0f64;
        for st_tx in &self.stage_txs {
            let (tx, rx) = mpsc::sync_channel(1);
            st_tx
                .send(StageMsg::LoadQwen4Lora { adapter: Arc::clone(&adapter), reply: tx })
                .map_err(|_| "pipeline closed".to_string())?;
            let st = rx.recv().map_err(|_| "load_qwen4_lora reply dropped".to_string())??;
            total_ms += st.load_ms;
            last_status = st;
        }
        last_status.load_ms = total_ms;
        self.pool.invalidate_all_caches();
        Ok(last_status)
    }

    /// Restore untouched base Qwen4/Agnes BF16 weights across all stages and invalidate KV caches.
    pub fn unload_qwen4_lora(&self) -> Result<Qwen4LoraStatus, String> {
        if self.family_id != "qwen4" {
            return Err("unload_qwen4_lora is only supported for Qwen4/Agnes pipelines".to_string());
        }
        let mut last_status = Qwen4LoraStatus::default();
        for st_tx in &self.stage_txs {
            let (tx, rx) = mpsc::sync_channel(1);
            st_tx
                .send(StageMsg::UnloadQwen4Lora { reply: tx })
                .map_err(|_| "pipeline closed".to_string())?;
            last_status = rx.recv().map_err(|_| "unload_qwen4_lora reply dropped".to_string())??;
        }
        self.pool.invalidate_all_caches();
        Ok(last_status)
    }

    /// Extract Qwen4/Agnes Layer-23 (`z_mid`) + Final (`z_fin`) mean-pooled FP32 latents across spans
    /// (supports both 1-stage DP1 and multi-stage PP4 pipelines).
    pub fn extract_qwen4_jepa(
        &self,
        tokens: Vec<i32>,
        spans: Vec<(usize, usize)>,
    ) -> Result<(Vec<Vec<f32>>, Vec<Vec<f32>>, Vec<usize>), String> {
        if self.family_id != "qwen4" {
            return Err("extract_qwen4_jepa is only supported for Qwen4/Agnes pipelines".to_string());
        }
        if self.stage_txs.len() == 1 {
            let (tx, rx) = mpsc::sync_channel(1);
            self.stage0_tx
                .send(StageMsg::ExtractQwen4Jepa {
                    tokens,
                    spans,
                    max_chunk: self.max_chunk_tokens,
                    reply: tx,
                })
                .map_err(|_| "pipeline closed".to_string())?;
            return rx.recv().map_err(|_| "extract_qwen4_jepa reply dropped".to_string())?;
        }
        let mut streams: Option<Vec<Vec<u8>>> = None;
        let mut mid_res: Option<(Vec<Vec<f64>>, Vec<usize>)> = None;
        let mut fin_res: Option<(Vec<Vec<f64>>, Vec<usize>)> = None;
        for st_tx in &self.stage_txs {
            let (tx, rx) = mpsc::sync_channel(1);
            st_tx
                .send(StageMsg::RunQwen4JepaStage {
                    tokens: tokens.clone(),
                    in_streams: streams.take(),
                    spans: spans.clone(),
                    max_chunk: self.max_chunk_tokens,
                    tap_layer: QWEN4_JEPA_MID_LAYER,
                    reply: tx,
                })
                .map_err(|_| "pipeline closed".to_string())?;
            let out = rx.recv().map_err(|_| "run_qwen4_jepa_stage reply dropped".to_string())??;
            streams = Some(out.out_streams);
            if out.mid_sums.is_some() {
                mid_res = out.mid_sums;
            }
            if out.fin_sums.is_some() {
                fin_res = out.fin_sums;
            }
        }
        let (sums_mid, counts) = mid_res.ok_or("extract_qwen4_jepa: mid tap layer not found on any stage")?;
        let (sums_fin, _) = fin_res.ok_or("extract_qwen4_jepa: final stage missing")?;
        let mut out_mid = Vec::with_capacity(spans.len());
        let mut out_fin = Vec::with_capacity(spans.len());
        for si in 0..spans.len() {
            let denom = counts[si].max(1) as f64;
            out_mid.push(sums_mid[si].iter().map(|&v| (v / denom) as f32).collect());
            out_fin.push(sums_fin[si].iter().map(|&v| (v / denom) as f32).collect());
        }
        Ok((out_mid, out_fin, counts))
    }

    pub fn acquire_slot(&self) -> SlotLease {
        self.acquire_slot_for_prompt(&[], false)
    }

    /// Acquire the free slot with the longest exact KV/KDA/DFlash2 prefix match for `prompt_ids`
    /// (falling back to the least-recently-used slot on a miss).
    pub fn acquire_slot_for_prompt(&self, prompt_ids: &[i32], want_dflash: bool) -> SlotLease {
        let eff_dflash = want_dflash && self.has_dflash2;
        let (slot_id, prefix_match, cache_state) =
            self.pool.acquire_best(prompt_ids, eff_dflash, self.image_token_id);
        self.active_requests.fetch_add(1, Ordering::Relaxed);
        SlotLease {
            pool: self.pool.clone(),
            active_requests: self.active_requests.clone(),
            meta: SlotMeta {
                slot_id,
                max_seq: self.max_seq_per_slot,
                seq_len: 0,
                pending_accept: 0,
                ema_acc: 3.0,
                ema_rej: 1.0,
                cur_k: 5,
                aux_seq: 0,
            },
            prefix_match,
            cache_state,
            committed: false,
        }
    }

    /// Non-blocking LRU slot acquisition for parallel test-time compute (100% deadlock-free).
    pub fn try_acquire_extra_slot(&self) -> Option<SlotLease> {
        let (slot_id, cache_state) = self.pool.try_acquire_lru()?;
        self.active_requests.fetch_add(1, Ordering::Relaxed);
        Some(SlotLease {
            pool: self.pool.clone(),
            active_requests: self.active_requests.clone(),
            meta: SlotMeta {
                slot_id,
                max_seq: self.max_seq_per_slot,
                seq_len: 0,
                pending_accept: 0,
                ema_acc: 3.0,
                ema_rej: 1.0,
                cur_k: 5,
                aux_seq: 0,
            },
            prefix_match: PrefixMatch::None,
            cache_state,
            committed: false,
        })
    }

    pub fn save_snapshot(&self, slot_id: usize, ckpt_idx: usize) -> Result<(), String> {
        let (tx, rx) = mpsc::sync_channel(1);
        self.stage0_tx
            .send(StageMsg::SaveSnapshot {
                slot_id,
                ckpt_idx,
                ack: Some(tx),
            })
            .map_err(|_| "pipeline closed".to_string())?;
        rx.recv().map_err(|_| "save snapshot ack dropped".to_string())??;
        Ok(())
    }

    pub fn restore_snapshot(&self, slot_id: usize, ckpt_idx: usize) -> Result<(), String> {
        let (tx, rx) = mpsc::sync_channel(1);
        self.stage0_tx
            .send(StageMsg::RestoreSnapshot {
                slot_id,
                ckpt_idx,
                ack: Some(tx),
            })
            .map_err(|_| "pipeline closed".to_string())?;
        rx.recv().map_err(|_| "restore snapshot ack dropped".to_string())??;
        Ok(())
    }

    /// GPU-local D2D broadcast of `[0..seq_len)` DSA KV + KDA + optional DFlash2 state from `src_slot`
    /// into `dst_slot` across all 4 GPUs (< 0.5 ms even at 32K context — zero duplicate prefill!).
    pub fn clone_slot_prefix(
        &self,
        src: &SlotLease,
        dst: &mut SlotLease,
        include_dflash: bool,
    ) -> Result<(), String> {
        let seq_len = src.meta.seq_len;
        let (tx, rx) = mpsc::sync_channel(1);
        self.stage0_tx
            .send(StageMsg::CloneSlot {
                src_slot: src.meta.slot_id,
                dst_slot: dst.meta.slot_id,
                seq_len,
                include_dflash: include_dflash && self.has_dflash2,
                ack: Some(tx),
            })
            .map_err(|_| "pipeline closed".to_string())?;
        rx.recv().map_err(|_| "clone slot ack dropped".to_string())??;
        dst.cache_state.clear_all();
        dst.meta.seq_len = seq_len;
        dst.meta.pending_accept = 0;
        dst.meta.ema_acc = 3.0;
        dst.meta.ema_rej = 1.0;
        dst.meta.cur_k = 5;
        dst.committed = false;
        Ok(())
    }

    pub fn reset_slot(&self, slot: &mut SlotMeta) -> Result<(), String> {
        let (tx, rx) = mpsc::sync_channel(1);
        self.stage0_tx
            .send(StageMsg::ResetSlot {
                slot_id: slot.slot_id,
                ack: Some(tx),
            })
            .map_err(|_| "pipeline closed".to_string())?;
        rx.recv().map_err(|_| "reset ack dropped".to_string())??;
        slot.seq_len = 0;
        slot.pending_accept = 0;
        slot.ema_acc = 3.0;
        slot.ema_rej = 1.0;
        slot.cur_k = 5;
        Ok(())
    }

    pub fn flush_pending_kda(&self, slot: &mut SlotMeta) -> Result<(), String> {
        if slot.pending_accept == 0 {
            return Ok(());
        }
        let (tx, rx) = mpsc::sync_channel(1);
        self.stage0_tx
            .send(StageMsg::FlushPendingKda {
                slot_id: slot.slot_id,
                seq_len: slot.seq_len,
                pending_accept: slot.pending_accept,
                ack: Some(tx),
            })
            .map_err(|_| "pipeline closed".to_string())?;
        rx.recv().map_err(|_| "flush ack dropped".to_string())??;
        slot.pending_accept = 0;
        Ok(())
    }

    /// Encode one or more prepared images on GPU 0 via the native SM80 `VisionEncoder`.
    pub fn encode_images(&self, images: Vec<PreparedImage>) -> Result<Arc<DeviceBuf>, String> {
        let (tx, rx) = mpsc::sync_channel(1);
        self.stage0_tx
            .send(StageMsg::EncodeImages { images, reply: tx })
            .map_err(|_| "pipeline closed".to_string())?;
        rx.recv().map_err(|_| "vision encode reply dropped".to_string())?
    }

    /// Pipelined multi-chunk prefill across all 4 GPUs concurrently (supports optional spliced visual embeddings!).
    /// Returns either `ForwardReply::Argmax([first_tok])` (greedy) or `ForwardReply::Logits(vec)` (sampling).
    pub fn forward_prefill_pipelined(
        &self,
        slot: &mut SlotMeta,
        prompt_ids: &[i32],
        use_dflash: bool,
        greedy: bool,
    ) -> Result<ForwardReply, String> {
        self.ensure_forward_supported()?;
        self.forward_prefill_pipelined_multimodal(slot, prompt_ids, None, use_dflash, greedy)
    }

    pub fn forward_prefill_pipelined_multimodal(
        &self,
        slot: &mut SlotMeta,
        prompt_ids: &[i32],
        visual_buf: Option<Arc<DeviceBuf>>,
        use_dflash: bool,
        greedy: bool,
    ) -> Result<ForwardReply, String> {
        let final_head = if greedy {
            HeadMode::Argmax(1)
        } else {
            HeadMode::FullLogitsLast
        };
        self.forward_prefill_segment(slot, prompt_ids, visual_buf, use_dflash, final_head)
    }

    fn forward_prefill_segment(
        &self,
        slot: &mut SlotMeta,
        prompt_ids: &[i32],
        visual_buf: Option<Arc<DeviceBuf>>,
        use_dflash: bool,
        final_head: HeadMode,
    ) -> Result<ForwardReply, String> {
        if prompt_ids.is_empty() {
            return Err("empty prompt".to_string());
        }
        if slot.pending_accept > 0 {
            self.flush_pending_kda(slot)?;
        }
        let total_len = prompt_ids.len();
        if slot.seq_len + total_len > slot.max_seq {
            return Err(format!(
                "KV cache overflow: {} + {} > {}",
                slot.seq_len, total_len, slot.max_seq
            ));
        }

        let expected_vis_tokens = visual_buf
            .as_ref()
            .map(|b| b.bytes / (self.tc.hidden_size * 2))
            .unwrap_or(0);
        if expected_vis_tokens > 0 {
            let found_img_toks = prompt_ids.iter().filter(|&&id| id == self.image_token_id).count();
            if found_img_toks != expected_vis_tokens {
                return Err(format!(
                    "image token count mismatch: prompt has {} placeholders, vision encoder produced {} tokens",
                    found_img_toks, expected_vis_tokens
                ));
            }
        }

        let mut in_flight: VecDeque<Receiver<Result<ForwardReply, String>>> = VecDeque::new();
        let mut cur_past = slot.seq_len;
        let mut vis_cursor = 0usize;
        let mut prev_need_aux = false;
        let mut last_reply = ForwardReply::Ack;

        for (ci, chunk) in prompt_ids.chunks(self.max_chunk_tokens).enumerate() {
            let s = chunk.len();
            let chunk_end = ci * self.max_chunk_tokens + s;
            let is_last = chunk_end >= total_len;
            let need_aux = use_dflash
                && self.has_dflash2
                && (chunk_end + self.dflash2_sliding_window >= total_len);

            // Prevent concurrent overwrites of this slot's aux_tap_bufs on the final <=2 sliding-window chunks
            if need_aux && prev_need_aux {
                while let Some(rx) = in_flight.pop_front() {
                    last_reply = rx.recv().map_err(|_| "pipeline reply dropped".to_string())??;
                }
            }

            let mut chunk_splices: Vec<(usize, usize, usize)> = Vec::new();
            if expected_vis_tokens > 0 {
                let mut i = 0usize;
                while i < s {
                    if chunk[i] == self.image_token_id {
                        let start = i;
                        while i < s && chunk[i] == self.image_token_id {
                            i += 1;
                        }
                        let cnt = i - start;
                        chunk_splices.push((start, vis_cursor, cnt));
                        vis_cursor += cnt;
                    } else {
                        i += 1;
                    }
                }
            }
            let chunk_vis_buf = if chunk_splices.is_empty() {
                None
            } else {
                visual_buf.clone()
            };

            let head_mode = if is_last {
                final_head
            } else {
                HeadMode::None
            };

            let (tx, rx) = mpsc::sync_channel(1);
            let job = ForwardJob {
                slot_id: slot.slot_id,
                tokens: chunk.to_vec(),
                s,
                past_len: cur_past,
                pending_accept: 0,
                speculative_mode: false,
                capture_aux: need_aux,
                ingest_aux_prefill: need_aux,
                advance_df_ctx_only: use_dflash && self.has_dflash2 && !need_aux,
                aux_seq: 0,
                spec_verify_drafts: None,
                visual_buf: chunk_vis_buf,
                visual_splices: chunk_splices,
                head_mode,
                doorbell: None,
                reply: Some(tx),
            };
            self.stage0_tx
                .send(StageMsg::Forward { job, in_ping: 0 })
                .map_err(|_| "pipeline closed".to_string())?;
            in_flight.push_back(rx);
            cur_past += s;
            prev_need_aux = need_aux;

            // Keep up to 5 chunks in flight so all 4 GPUs stay 100% saturated without unbounded queuing
            if in_flight.len() >= 5 {
                if let Some(old_rx) = in_flight.pop_front() {
                    last_reply = old_rx.recv().map_err(|_| "pipeline reply dropped".to_string())??;
                }
            }
        }

        while let Some(rx) = in_flight.pop_front() {
            last_reply = rx.recv().map_err(|_| "pipeline reply dropped".to_string())??;
        }
        slot.seq_len = cur_past;
        Ok(last_reply)
    }

    /// Single-token non-speculative decode step through the 4-GPU pipeline.
    pub fn forward_decode_single(
        &self,
        slot: &mut SlotMeta,
        tok: i32,
        greedy: bool,
    ) -> Result<ForwardReply, String> {
        // Gate BEFORE any slot mutation / KDA flush / FFI: qwen4 loads but has
        // no forward pass; the chat path reaches here via generate_slot*.
        self.ensure_forward_supported()?;
        if slot.pending_accept > 0 {
            self.flush_pending_kda(slot)?;
        }
        if slot.seq_len + 1 > slot.max_seq {
            return Err("KV cache overflow".to_string());
        }
        let (tx, rx) = mpsc::sync_channel(1);
        let job = ForwardJob {
            slot_id: slot.slot_id,
            tokens: vec![tok],
            s: 1,
            past_len: slot.seq_len,
            pending_accept: 0,
            speculative_mode: false,
            capture_aux: false,
            ingest_aux_prefill: false,
            advance_df_ctx_only: false,
            aux_seq: 0,
            spec_verify_drafts: None,
            visual_buf: None,
            visual_splices: Vec::new(),
            head_mode: if greedy {
                HeadMode::Argmax(1)
            } else {
                HeadMode::FullLogitsLast
            },
            // Sync-free doorbell decode (qwen4 DP1): the worker replies
            // DoorbellSeq immediately after launching; the host spins on the
            // slot's pinned doorbell instead of the worker syncing per job.
            doorbell: if greedy && self.doorbell_enabled { Some(1) } else { None },
            reply: Some(tx),
        };
        self.stage0_tx
            .send(StageMsg::Forward { job, in_ping: 0 })
            .map_err(|_| "pipeline closed".to_string())?;
        let rep = rx.recv().map_err(|_| "pipeline reply dropped".to_string())??;
        slot.seq_len += 1;
        Ok(rep)
    }

    fn forward_decode_single_gpu_sample(
        &self,
        slot: &mut SlotMeta,
        token: i32,
        sp: GpuSampleParams,
    ) -> Result<i32, String> {
        let (tx, rx) = mpsc::sync_channel(1);
        let job = ForwardJob {
            slot_id: slot.slot_id,
            tokens: vec![token],
            s: 1,
            past_len: slot.seq_len,
            pending_accept: 0,
            speculative_mode: false,
            capture_aux: false,
            ingest_aux_prefill: false,
            advance_df_ctx_only: false,
            aux_seq: 0,
            spec_verify_drafts: None,
            visual_buf: None,
            visual_splices: Vec::new(),
            head_mode: HeadMode::SampleGpu(1, sp),
            doorbell: None,
            reply: Some(tx),
        };
        self.stage0_tx
            .send(StageMsg::Forward { job, in_ping: 0 })
            .map_err(|_| "pipeline closed".to_string())?;
        let rep = rx.recv().map_err(|_| "pipeline reply dropped".to_string())??;
        slot.seq_len += 1;
        match rep {
            ForwardReply::Argmax(v) => Ok(v[0]),
            _ => Err("unexpected GPU sample decode reply".to_string()),
        }
    }

    /// Spin-wait on a slot's pinned doorbell until `seq` is published, then
    /// read the argmax token (zero-copy — no cudaStreamSynchronize, no D2H).
    fn doorbell_wait_token(&self, slot_id: usize, seq: u64) -> Result<i32, String> {
        let db = self
            .slot_doorbells
            .get(slot_id)
            .ok_or("doorbell wait without slot doorbell")?;
        db.host.spin_until(seq)?;
        Ok(db.host.token())
    }

    /// Direct DFlash2 context ingest (on the DFlash2 device) + draft next 7 candidate tokens in 1 round-trip!
    pub fn dflash2_ingest_and_draft(
        &self,
        slot_id: usize,
        accept_len: usize,
        next_anchor: Option<i32>,
    ) -> Result<Vec<i32>, String> {
        let (tx, rx) = mpsc::sync_channel(1);
        self.stage3_tx
            .send(StageMsg::DFlash2IngestAndDraft {
                slot_id,
                accept_len,
                next_anchor,
                reply: tx,
            })
            .map_err(|_| "stage3 closed".to_string())?;
        rx.recv().map_err(|_| "dflash2 reply dropped".to_string())?
    }

    /// qwen4 MTP junction: reset the slot's drafter state, ingest the full
    /// prompt (self-recursion), prime the recycled stream from the prefill's
    /// final pre-mixer row, and draft the first K tokens (1 GPU round-trip).
    pub fn mtp_begin_and_draft(
        &self,
        slot_id: usize,
        prompt_ids: &[i32],
        prime_row: usize,
        anchor: i32,
        k: usize,
    ) -> Result<Vec<i32>, String> {
        self.mtp_begin_and_draft_ext(slot_id, prompt_ids, prime_row, anchor, k, None)
    }

    pub fn mtp_begin_and_draft_ext(
        &self,
        slot_id: usize,
        prompt_ids: &[i32],
        prime_row: usize,
        anchor: i32,
        k: usize,
        sample_params: Option<GpuSampleParams>,
    ) -> Result<Vec<i32>, String> {
        let (tx, rx) = mpsc::sync_channel(1);
        self.stage3_tx
            .send(StageMsg::MtpBeginAndDraft {
                slot_id,
                prompt_ids: prompt_ids.to_vec(),
                prime_row,
                anchor,
                k,
                sample_params,
                reply: tx,
            })
            .map_err(|_| "stage3 closed".to_string())?;
        rx.recv().map_err(|_| "mtp begin reply dropped".to_string())?
    }

    /// Unified pipelined generation for one request on an acquired `SlotLease` (text-only convenience wrapper).
    #[allow(clippy::too_many_arguments)]
    pub fn generate_slot<F, EosF>(
        &self,
        lease: &mut SlotLease,
        prompt_ids: &[i32],
        max_new: usize,
        temperature: f32,
        top_p: f32,
        is_eos: EosF,
        on_new_tokens: F,
    ) -> Result<GenerateOutput, String>
    where
        F: FnMut(&[i32]) -> bool,
        EosF: Fn(i32) -> bool,
    {
        self.generate_slot_multimodal(
            lease,
            prompt_ids,
            Vec::new(),
            max_new,
            temperature,
            top_p,
            is_eos,
            on_new_tokens,
        )
    }

    /// Unified pipelined multimodal (text + images) generation with exact KV + KDA + DFlash2 prefix caching.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_slot_multimodal<F, EosF>(
        &self,
        lease: &mut SlotLease,
        prompt_ids: &[i32],
        images: Vec<PreparedImage>,
        max_new: usize,
        temperature: f32,
        top_p: f32,
        is_eos: EosF,
        on_new_tokens: F,
    ) -> Result<GenerateOutput, String>
    where
        F: FnMut(&[i32]) -> bool,
        EosF: Fn(i32) -> bool,
    {
        let params = SamplingParams {
            temperature,
            top_p,
            min_p: if temperature > 1e-5 { 0.05 } else { 0.0 },
            top_k: 0,
            repetition_penalty: 1.0,
            seed: None,
            think_budget: None,
        };
        self.generate_slot_with_params(lease, prompt_ids, images, max_new, &params, is_eos, on_new_tokens)
    }

    /// Full multimodal generation with `SamplingParams` (`min_p`, `top_k`, `top_p`, `repetition_penalty`, `seed`).
    #[allow(clippy::too_many_arguments)]
    pub fn generate_slot_with_params<F, EosF>(
        &self,
        lease: &mut SlotLease,
        prompt_ids: &[i32],
        images: Vec<PreparedImage>,
        max_new: usize,
        params: &SamplingParams,
        is_eos: EosF,
        on_new_tokens: F,
    ) -> Result<GenerateOutput, String>
    where
        F: FnMut(&[i32]) -> bool,
        EosF: Fn(i32) -> bool,
    {
        let use_dflash = params.is_greedy() && self.has_dflash2;
        let need_full_logits = !params.is_greedy() || (params.repetition_penalty - 1.0).abs() > 1e-4;
        let pre = self.prefill_only_multimodal(lease, prompt_ids, images, use_dflash, need_full_logits)?;
        self.decode_from_prefilled(lease, prompt_ids, &pre, max_new, params, is_eos, on_new_tokens)
    }

    /// Run prefix-cache-aware prefill ONCE on `lease` (can then be cloned to sibling slots in <0.5 ms via `clone_slot_prefix`!).
    pub fn prefill_only_multimodal(
        &self,
        lease: &mut SlotLease,
        prompt_ids: &[i32],
        images: Vec<PreparedImage>,
        populate_dflash: bool,
        return_full_logits: bool,
    ) -> Result<PrefillReady, String> {
        // Gate FIRST: qwen4 loads but has no forward pass. This is the serve
        // chat entry point (main.rs / backend_adapter.rs) and the prefill half
        // of generate_slot_with_params — without this gate a qwen4 chat request
        // panics on layer.attn_hc.unwrap() inside run_layer_forward_d.
        self.ensure_forward_supported()?;
        let use_dflash = populate_dflash && self.has_dflash2;
        let has_images = !images.is_empty() || prompt_ids.contains(&self.image_token_id);

        // Verify the slot's prefix match is still valid for the exact `use_dflash` mode & `prompt_ids`
        let pmatch = lease
            .cache_state
            .best_match(prompt_ids, use_dflash, self.image_token_id);
        let matched = pmatch.matched_len();
        lease.committed = false;

        let sid = lease.meta.slot_id;
        let slot_tel = &self.telemetry.slots[sid];
        self.telemetry.total_requests.fetch_add(1, Ordering::Relaxed);
        self.telemetry.total_prompt_tokens.fetch_add(prompt_ids.len() as u64, Ordering::Relaxed);
        self.telemetry.total_cached_tokens.fetch_add(matched as u64, Ordering::Relaxed);
        self.telemetry.total_prefilled_tokens.fetch_add((prompt_ids.len() - matched) as u64, Ordering::Relaxed);
        slot_tel.phase.store(1, Ordering::Relaxed);
        slot_tel.cached_tokens.store(matched, Ordering::Relaxed);
        slot_tel.seq_len.store(matched, Ordering::Relaxed);
        slot_tel.last_active_ms.store(now_epoch_ms(), Ordering::Relaxed);

        let t_pre = std::time::Instant::now();
        match pmatch {
            PrefixMatch::Live(m) => {
                self.telemetry.cache_hits_live.fetch_add(1, Ordering::Relaxed);
                slot_tel.last_hit_kind.store(1, Ordering::Relaxed);
                lease.cache_state.invalidate_above(m);
                lease.meta.seq_len = m;
                lease.meta.pending_accept = 0;
                lease.meta.ema_acc = 3.0;
                lease.meta.ema_rej = 1.0;
                lease.meta.cur_k = 5;
                eprintln!(
                    "[prefix-cache] slot={} HIT Live ({}/{} tokens reused, prefill={})",
                    lease.meta.slot_id,
                    m,
                    prompt_ids.len(),
                    prompt_ids.len() - m
                );
            }
            PrefixMatch::Ckpt(idx, m) => {
                if idx == 0 {
                    self.telemetry.cache_hits_ckpt0.fetch_add(1, Ordering::Relaxed);
                    slot_tel.last_hit_kind.store(2, Ordering::Relaxed);
                } else {
                    self.telemetry.cache_hits_ckpt1.fetch_add(1, Ordering::Relaxed);
                    slot_tel.last_hit_kind.store(3, Ordering::Relaxed);
                }
                lease.cache_state.invalidate_above(m);
                self.restore_snapshot(lease.meta.slot_id, idx)?;
                lease.meta.seq_len = m;
                lease.meta.pending_accept = 0;
                lease.meta.ema_acc = 3.0;
                lease.meta.ema_rej = 1.0;
                lease.meta.cur_k = 5;
                eprintln!(
                    "[prefix-cache] slot={} HIT Ckpt[{}] ({}/{} tokens reused, prefill={})",
                    lease.meta.slot_id,
                    idx,
                    m,
                    prompt_ids.len(),
                    prompt_ids.len() - m
                );
            }
            PrefixMatch::None => {
                self.telemetry.cache_misses.fetch_add(1, Ordering::Relaxed);
                slot_tel.last_hit_kind.store(0, Ordering::Relaxed);
                lease.cache_state.clear_all();
                self.reset_slot(&mut lease.meta)?;
            }
        }

        let visual_buf = if !images.is_empty() {
            Some(self.encode_images(images)?)
        } else {
            None
        };

        // Locate System+Tools preamble boundary (right after first `<|user|>` token) for ckpt[1] caching.
        let sys_end = prompt_ids
            .iter()
            .position(|&id| id == USER_ROLE_TOKEN_ID)
            .map(|p| p + 1)
            .filter(|&e| {
                e >= 64
                    && e < prompt_ids.len()
                    && e > matched
                    && !prompt_ids[..e].contains(&self.image_token_id)
            });

        let final_head = if return_full_logits {
            HeadMode::FullLogitsLast
        } else {
            HeadMode::Argmax(1)
        };

        let pre_rep = if let Some(se) = sys_end {
            self.forward_prefill_segment(
                &mut lease.meta,
                &prompt_ids[matched..se],
                None,
                use_dflash,
                HeadMode::None,
            )?;
            self.save_snapshot(lease.meta.slot_id, 1)?;
            lease.cache_state.ckpt_tokens[1] = prompt_ids[..se].to_vec();
            lease.cache_state.ckpt_has_dflash[1] = use_dflash;

            self.forward_prefill_segment(
                &mut lease.meta,
                &prompt_ids[se..],
                visual_buf,
                use_dflash,
                final_head,
            )?
        } else {
            self.forward_prefill_segment(
                &mut lease.meta,
                &prompt_ids[matched..],
                visual_buf,
                use_dflash,
                final_head,
            )?
        };

        // Save ckpt[0] (Prompt-End Snapshot) for pure-text prompts >= 32 tokens
        if !has_images && prompt_ids.len() >= 32 {
            self.save_snapshot(lease.meta.slot_id, 0)?;
            lease.cache_state.ckpt_tokens[0] = prompt_ids.to_vec();
            lease.cache_state.ckpt_has_dflash[0] = use_dflash;
        }
        let prefill_ms = t_pre.elapsed().as_secs_f64() * 1000.0;
        // qwen4 MTP junction prime row: the LAST prefill chunk's final pre-mixer
        // stream row (the hidden that produced first_tok). The last segment is
        // prompt_ids[se..] (system-preamble split) or prompt_ids[matched..]; its
        // final chunk has s_last = seg_len % max_chunk (or max_chunk) rows.
        let mtp_seg = if let Some(se) = sys_end { &prompt_ids[se..] } else { &prompt_ids[matched..] };
        let mtp_prime_row = if self.has_mtp && !mtp_seg.is_empty() {
            let s_last = if mtp_seg.len() % self.max_chunk_tokens == 0 {
                self.max_chunk_tokens
            } else {
                mtp_seg.len() % self.max_chunk_tokens
            };
            s_last - 1
        } else {
            0
        };
        let prefilled_cnt = (prompt_ids.len() - matched).max(1) as f64;
        self.telemetry.last_ttft_ms_x10.store((prefill_ms * 10.0) as u64, Ordering::Relaxed);
        let prefill_tps = prefilled_cnt / (prefill_ms / 1000.0).max(1e-4);
        self.telemetry.last_prefill_tps_x10.store((prefill_tps * 10.0) as u64, Ordering::Relaxed);
        slot_tel.seq_len.store(lease.meta.seq_len, Ordering::Relaxed);
        slot_tel.last_active_ms.store(now_epoch_ms(), Ordering::Relaxed);

        let (first_argmax, first_logits) = match pre_rep {
            ForwardReply::Argmax(v) => (Some(v[0]), None),
            ForwardReply::Logits(v) => {
                let mut best_i = 0usize;
                let mut best_v = f32::NEG_INFINITY;
                for (i, &x) in v.iter().enumerate() {
                    if x > best_v {
                        best_v = x;
                        best_i = i;
                    }
                }
                (Some(best_i as i32), Some(Arc::new(v)))
            }
            _ => return Err("unexpected prefill reply".to_string()),
        };

        Ok(PrefillReady {
            first_argmax,
            first_logits,
            prefill_ms,
            cached_tokens: matched,
            has_images,
            has_dflash: use_dflash,
            mtp_prime_row,
        })
    }

    /// Decode tokens on an already-prefilled (or `clone_slot_prefix`-ed) `lease`.
    #[allow(clippy::too_many_arguments)]
    pub fn decode_from_prefilled<F, EosF>(
        &self,
        lease: &mut SlotLease,
        prompt_ids: &[i32],
        pre: &PrefillReady,
        max_new: usize,
        params: &SamplingParams,
        is_eos: EosF,
        mut on_new_tokens: F,
    ) -> Result<GenerateOutput, String>
    where
        F: FnMut(&[i32]) -> bool,
        EosF: Fn(i32) -> bool,
    {
        let sid = lease.meta.slot_id;
        let slot_tel = &self.telemetry.slots[sid];
        struct SlotPhaseGuard<'a>(&'a SlotLiveAtomics);
        impl<'a> Drop for SlotPhaseGuard<'a> {
            fn drop(&mut self) {
                self.0.phase.store(0, Ordering::Relaxed);
                self.0.last_active_ms.store(now_epoch_ms(), Ordering::Relaxed);
            }
        }
        let _slot_guard = SlotPhaseGuard(slot_tel);
        slot_tel.phase.store(2, Ordering::Relaxed);
        slot_tel.seq_len.store(lease.meta.seq_len, Ordering::Relaxed);
        slot_tel.cur_k.store(lease.meta.cur_k, Ordering::Relaxed);
        slot_tel.last_active_ms.store(now_epoch_ms(), Ordering::Relaxed);
        let t_dec = std::time::Instant::now();

        let has_images = pre.has_images;
        let rep_active = (params.repetition_penalty - 1.0).abs() > 1e-4;
        let use_dflash = params.is_greedy() && !rep_active && pre.has_dflash && self.has_dflash2;
        let use_mtp = !rep_active && self.has_mtp && self.mtp_k > 0;
        let mtp_stochastic = use_mtp && !params.is_greedy();
        let greedy_no_rep = params.is_greedy() && !rep_active;
        let mut rng_state = params.seed.unwrap_or(0x517cc1b727220a95u64);
        let next_gpu_seeds = |rng: &mut u64| -> [u64; 8] {
            let mut seeds = [0u64; 8];
            for s in seeds.iter_mut() {
                *rng = rng.wrapping_add(0x9e3779b97f4a7c15);
                let mut z = *rng;
                z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
                *s = z ^ (z >> 31);
            }
            seeds
        };

        let mut fed_tokens: Vec<i32> = if !has_images {
            let mut v = Vec::with_capacity(prompt_ids.len() + max_new);
            v.extend_from_slice(prompt_ids);
            v
        } else {
            Vec::new()
        };

        let mut gen_ids = Vec::with_capacity(max_new);
        let mut finish_reason = "length";
        let mut spec_steps = 0usize;
        let mut total_accepted_drafts = 0usize;
        let (in_think_init, think_cap) = match params.think_budget {
            Some(0) => {
                // Explicit uncapped thinking (`think_budget: 0`): allow deep reasoning while
                // keeping spiral-loop detection active and reserving room for the final answer.
                let reserve = 256.min(max_new / 4).max(16);
                let soft_cap = max_new.saturating_sub(reserve);
                (soft_cap > 32, if soft_cap > 32 { Some(soft_cap) } else { None })
            }
            Some(c) if c + 16 < max_new => (true, Some(c)),
            _ => (false, None),
        };
        let end_think_id: i32 = if self.family_id == "qwen4" {
            crate::nemochonk::jepa::QWEN4_THINK_END_ID
        } else {
            END_THINK_TOKEN_ID
        };
        let mut in_think = in_think_init;
        let mut forced_close_think = false;
        // BREADGIN_SPEC_PROFILE: per-phase wall-time lines for the spec-decode step
        // (drafter forward / verify pass / repair / total) and the plain greedy
        // decode step. BREADGIN_DFLASH2_K: fixed verify depth K (1..=7), bypassing
        // choose_adaptive_k (qwen4 drafter K override is applied at load).
        let spec_prof = std::env::var("BREADGIN_SPEC_PROFILE").is_ok();
        let forced_k: Option<usize> = std::env::var("BREADGIN_DFLASH2_K")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|k| (1..=7).contains(k));

        if use_mtp {
            // qwen4 native MTP drafter (supports BOTH greedy lossless argmax AND
            // exact lossless Leviathan/Chen stochastic rejection sampling at temp > 0!).
            let first_tok = if mtp_stochastic {
                let fl = pre.first_logits.as_ref().ok_or("missing first logits for stochastic MTP")?;
                sample_token_with_params(fl.as_slice(), &gen_ids, params, &mut rng_state)
            } else {
                pre.first_argmax.ok_or("missing first argmax")?
            };
            if is_eos(first_tok) {
                finish_reason = "stop";
            } else {
                if first_tok == end_think_id {
                    in_think = false;
                }
                gen_ids.push(first_tok);
                self.telemetry.total_generated_tokens.fetch_add(1, Ordering::Relaxed);
                let should_continue = on_new_tokens(&[first_tok]) && gen_ids.len() < max_new;
                if !should_continue {
                    finish_reason = if gen_ids.len() >= max_new { "length" } else { "stop" };
                } else {
                    let k_draft = self.mtp_k.max(1);
                    let mut anchor = first_tok;
                    let init_sp = if mtp_stochastic {
                        Some(GpuSampleParams {
                            temp: params.temperature,
                            min_p: params.min_p,
                            top_k: params.top_k as i32,
                            top_p: params.top_p,
                            seeds: next_gpu_seeds(&mut rng_state),
                        })
                    } else {
                        None
                    };
                    let t_mb0 = std::time::Instant::now();
                    let mut drafts = self.mtp_begin_and_draft_ext(
                        lease.meta.slot_id,
                        prompt_ids,
                        pre.mtp_prime_row,
                        anchor,
                        k_draft,
                        init_sp,
                    )?;
                    let mut last_draft_ms = t_mb0.elapsed().as_secs_f64() * 1e3;

                    while gen_ids.len() < max_new {
                        spec_steps += 1;
                        let t_step = std::time::Instant::now();
                        let draft_ms = last_draft_ms;
                        // Debug hook: force every draft to be rejected so every
                        // step takes the rollback/replay realignment path.
                        if std::env::var("BREADGIN_SPEC_REJECT_ALL").is_ok() {
                            for d in drafts.iter_mut() {
                                *d = -1;
                            }
                        }
                        let k_ver = k_draft.min(drafts.len());
                        let b = k_ver + 1;
                        if lease.meta.seq_len + b > lease.meta.max_seq {
                            finish_reason = "length";
                            break;
                        }
                        let mut verify_block = Vec::with_capacity(b);
                        verify_block.push(anchor);
                        verify_block.extend_from_slice(&drafts[..k_ver]);

                        let aux_seq = self.next_aux_seq.fetch_add(1, Ordering::Relaxed);
                        lease.meta.aux_seq = aux_seq;
                        let (tx, rx) = mpsc::sync_channel(1);
                        let t_verify = std::time::Instant::now();
                        let head_mode = if mtp_stochastic {
                            HeadMode::SampleGpu(
                                b,
                                GpuSampleParams {
                                    temp: params.temperature,
                                    min_p: params.min_p,
                                    top_k: params.top_k as i32,
                                    top_p: params.top_p,
                                    seeds: next_gpu_seeds(&mut rng_state),
                                },
                            )
                        } else {
                            HeadMode::Argmax(b)
                        };
                        let job = ForwardJob {
                            slot_id: lease.meta.slot_id,
                            tokens: verify_block.clone(),
                            s: b,
                            past_len: lease.meta.seq_len,
                            pending_accept: lease.meta.pending_accept,
                            speculative_mode: true,
                            capture_aux: false,
                            ingest_aux_prefill: false,
                            advance_df_ctx_only: false,
                            aux_seq,
                            spec_verify_drafts: Some(drafts[..k_ver].to_vec()),
                            visual_buf: None,
                            visual_splices: Vec::new(),
                            head_mode,
                            doorbell: if !mtp_stochastic && self.doorbell_enabled { Some(b) } else { None },
                            reply: Some(tx),
                        };
                        self.stage0_tx
                            .send(StageMsg::Forward { job, in_ping: 0 })
                            .map_err(|_| "pipeline closed".to_string())?;
                        let (target_preds, pre_drafted, stoch_acc) = match rx
                            .recv()
                            .map_err(|_| "verify reply dropped".to_string())??
                        {
                            ForwardReply::SpecVerifyAndDraft { target_preds, next_drafts } => {
                                (target_preds, Some(next_drafts), None)
                            }
                            ForwardReply::SpecVerifyAndDraftStochastic {
                                target_preds,
                                accepted_drafts,
                                next_drafts,
                            } => (target_preds, Some(next_drafts), Some(accepted_drafts)),
                            ForwardReply::Argmax(v) => (v, None, None),
                            _ => return Err("unexpected mtp verify reply".to_string()),
                        };
                        let verify_ms = t_verify.elapsed().as_secs_f64() * 1e3;

                        let (accepted_drafts, emitted) = if let Some(acc) = stoch_acc {
                            let mut em = Vec::with_capacity(acc + 1);
                            for i in 0..acc {
                                em.push(drafts[i]);
                            }
                            em.push(target_preds[acc]);
                            (acc, em)
                        } else {
                            let mut acc = 0usize;
                            let mut em = Vec::with_capacity(b);
                            for i in 0..k_ver {
                                if target_preds[i] == drafts[i] {
                                    em.push(drafts[i]);
                                    acc += 1;
                                } else {
                                    em.push(target_preds[i]);
                                    break;
                                }
                            }
                            if acc == k_ver {
                                em.push(target_preds[k_ver]);
                            }
                            (acc, em)
                        };
                        total_accepted_drafts += accepted_drafts;
                        if std::env::var("BREADGIN_SPEC_DEBUG").is_ok() {
                            eprintln!(
                                "[mtpdbg] step={} k_ver={} acc={} accept_len={} drafts={:?} preds={:?} emitted={:?}",
                                spec_steps, k_ver, accepted_drafts, accepted_drafts + 1,
                                &drafts[..k_ver], &target_preds, emitted
                            );
                        }

                        let rej = if accepted_drafts < k_ver { 1.0f32 } else { 0.0f32 };
                        lease.meta.ema_acc = 0.80 * lease.meta.ema_acc + 0.20 * (accepted_drafts as f32);
                        lease.meta.ema_rej = 0.80 * lease.meta.ema_rej + 0.20 * rej;

                        let accept_len = accepted_drafts + 1;
                        lease.meta.seq_len += accept_len;
                        // Deferred spec commit (identical protocol to DFlash2).
                        lease.meta.pending_accept = accept_len;
                        if !has_images {
                            fed_tokens.extend_from_slice(&verify_block[..accept_len]);
                        }
                        self.telemetry.dflash2_steps.fetch_add(1, Ordering::Relaxed);
                        self.telemetry.dflash2_accepted_drafts.fetch_add(accepted_drafts as u64, Ordering::Relaxed);
                        self.telemetry.dflash2_last_active_ms.store(now_epoch_ms(), Ordering::Relaxed);
                        slot_tel.seq_len.store(lease.meta.seq_len, Ordering::Relaxed);
                        slot_tel.cur_k.store(k_ver, Ordering::Relaxed);
                        slot_tel.last_active_ms.store(now_epoch_ms(), Ordering::Relaxed);

                        let mut chunk_emit = Vec::new();
                        let mut hit_stop = false;
                        for &t in &emitted {
                            if is_eos(t) {
                                finish_reason = "stop";
                                hit_stop = true;
                                break;
                            }
                            if t == end_think_id {
                                in_think = false;
                            }
                            gen_ids.push(t);
                            chunk_emit.push(t);
                            if gen_ids.len() >= max_new {
                                hit_stop = true;
                                break;
                            }
                        }
                        if !chunk_emit.is_empty() {
                            self.telemetry.total_generated_tokens.fetch_add(chunk_emit.len() as u64, Ordering::Relaxed);
                            let dec_s = t_dec.elapsed().as_secs_f64().max(1e-3);
                            let tps10 = ((gen_ids.len() as f64 / dec_s) * 10.0) as u64;
                            slot_tel.decode_tps_x10.store(tps10, Ordering::Relaxed);
                            self.telemetry.last_decode_tps_x10.store(tps10, Ordering::Relaxed);
                            if !on_new_tokens(&chunk_emit) {
                                hit_stop = true;
                            }
                        }
                        if hit_stop {
                            break;
                        }
                        if let Some(cap) = think_cap {
                            if in_think && (gen_ids.len() >= cap || has_thinking_loop(&gen_ids)) {
                                forced_close_think = true;
                                break;
                            }
                        }
                        anchor = *emitted.last().unwrap();
                        let t_redraft = std::time::Instant::now();
                        drafts = match pre_drafted {
                            // The MTP realign + next-K draft was fused into the
                            // verify round-trip on the last stage (full AND partial
                            // acceptance; the deferred-commit protocol needs no
                            // repair re-run). Its cost is inside verify_ms.
                            Some(nd) => {
                                last_draft_ms = 0.0;
                                nd
                            }
                            None => return Err("mtp verify reply missing fused drafts".to_string()),
                        };
                        let redraft_ms = t_redraft.elapsed().as_secs_f64() * 1e3;
                        if spec_prof {
                            let step_ms = t_step.elapsed().as_secs_f64() * 1e3;
                            eprintln!(
                                "[specprof] mtp step={} k_ver={} acc={} draft_ms={:.2} verify_ms={:.2} redraft_ms={:.2} step_ms={:.2}",
                                spec_steps, k_ver, accepted_drafts, draft_ms, verify_ms, redraft_ms, step_ms
                            );
                        }
                    }
                }
            }
        } else if use_dflash {
            let first_tok = pre.first_argmax.ok_or("missing first argmax")?;
            if is_eos(first_tok) {
                finish_reason = "stop";
            } else {
                if first_tok == END_THINK_TOKEN_ID {
                    in_think = false;
                }
                gen_ids.push(first_tok);
                self.telemetry.total_generated_tokens.fetch_add(1, Ordering::Relaxed);
                let should_continue = on_new_tokens(&[first_tok]) && gen_ids.len() < max_new;
                if !should_continue {
                    finish_reason = if gen_ids.len() >= max_new { "length" } else { "stop" };
                } else {
                    let mut anchor = first_tok;
                    let t_df0 = std::time::Instant::now();
                    let mut drafts = self.dflash2_ingest_and_draft(lease.meta.slot_id, 0, Some(anchor))?;
                    let mut last_draft_ms = t_df0.elapsed().as_secs_f64() * 1e3;

                    while gen_ids.len() < max_new {
                        spec_steps += 1;
                        let t_step = std::time::Instant::now();
                        // Drafter cost that produced THIS step's drafts (separate
                        // forward at the end of the previous step, or the initial
                        // draft above; 0 when fused into the verify round-trip).
                        let draft_ms = last_draft_ms;
                        // Debug hook (all draft sources): force every draft to be
                        // rejected so every step takes the repair path. Used to
                        // bisect losslessness (repair path vs acceptance path).
                        if std::env::var("BREADGIN_SPEC_REJECT_ALL").is_ok() {
                            for d in drafts.iter_mut() {
                                *d = -1;
                            }
                        }
                        let active = self.active_requests.load(Ordering::Relaxed);
                        let ema_p = lease.meta.ema_acc / (lease.meta.ema_acc + lease.meta.ema_rej).max(1e-4);
                        let k_ver = match forced_k {
                            Some(k) => k.min(drafts.len()),
                            None => choose_adaptive_k(ema_p, lease.meta.cur_k, active, drafts.len().min(7)),
                        };
                        lease.meta.cur_k = k_ver;
                        let b = k_ver + 1;
                        if lease.meta.seq_len + b > lease.meta.max_seq {
                            finish_reason = "length";
                            break;
                        }
                        let mut verify_block = Vec::with_capacity(b);
                        verify_block.push(anchor);
                        verify_block.extend_from_slice(&drafts[..k_ver]);

                        let aux_seq = self.next_aux_seq.fetch_add(1, Ordering::Relaxed);
                        lease.meta.aux_seq = aux_seq;
                        let (tx, rx) = mpsc::sync_channel(1);
                        let t_verify = std::time::Instant::now();
                        let job = ForwardJob {
                            slot_id: lease.meta.slot_id,
                            tokens: verify_block.clone(),
                            s: b,
                            past_len: lease.meta.seq_len,
                            pending_accept: lease.meta.pending_accept,
                            speculative_mode: true,
                            capture_aux: true,
                            ingest_aux_prefill: false,
                            advance_df_ctx_only: false,
                            aux_seq,
                            spec_verify_drafts: Some(drafts[..k_ver].to_vec()),
                            visual_buf: None,
                            visual_splices: Vec::new(),
                            head_mode: HeadMode::Argmax(b),
                            // Doorbell verify readout (see the MTP site above).
                            doorbell: if self.doorbell_enabled { Some(b) } else { None },
                            reply: Some(tx),
                        };
                        self.stage0_tx
                            .send(StageMsg::Forward { job, in_ping: 0 })
                            .map_err(|_| "pipeline closed".to_string())?;
                        let (target_preds, pre_drafted) = match rx.recv().map_err(|_| "verify reply dropped".to_string())?? {
                            ForwardReply::SpecVerifyAndDraft { target_preds, next_drafts } => (target_preds, Some(next_drafts)),
                            ForwardReply::Argmax(v) => (v, None),
                            _ => return Err("unexpected verify reply".to_string()),
                        };
                        let verify_ms = t_verify.elapsed().as_secs_f64() * 1e3;

                        let mut accepted_drafts = 0usize;
                        let mut emitted = Vec::with_capacity(b);
                        for i in 0..k_ver {
                            if target_preds[i] == drafts[i] {
                                emitted.push(drafts[i]);
                                accepted_drafts += 1;
                            } else {
                                emitted.push(target_preds[i]);
                                break;
                            }
                        }
                        if accepted_drafts == k_ver {
                            emitted.push(target_preds[k_ver]);
                        }
                        total_accepted_drafts += accepted_drafts;
                        if std::env::var("BREADGIN_SPEC_DEBUG").is_ok() {
                            eprintln!(
                                "[specdbg] step={} k_ver={} acc={} accept_len={} repair={} drafts={:?} preds={:?} emitted={:?}",
                                spec_steps, k_ver, accepted_drafts, accepted_drafts + 1, accepted_drafts < k_ver,
                                &drafts[..k_ver], &target_preds, emitted
                            );
                        }

                        let rej = if accepted_drafts < k_ver { 1.0f32 } else { 0.0f32 };
                        lease.meta.ema_acc = 0.80 * lease.meta.ema_acc + 0.20 * (accepted_drafts as f32);
                        lease.meta.ema_rej = 0.80 * lease.meta.ema_rej + 0.20 * rej;

                        let accept_len = accepted_drafts + 1;
                        lease.meta.seq_len += accept_len;
                        // Deferred spec commit (GLM and qwen4 alike): the verify
                        // body left the accepted rows in per-row histories (KDA
                        // conv/recurrent pend; qwen4 GDN conv/recurrent pend, QSA
                        // tail hists, PLE conv hist) instead of committing them
                        // eagerly. The NEXT spec pass rolls them into the
                        // committed state via d_step_params[1] = pending_accept;
                        // non-spec passes flush first (FlushPendingKda). The
                        // qwen4 PLE host mirror is folded over the accepted
                        // prefix at acceptance time in the worker (host state,
                        // no device roll).
                        lease.meta.pending_accept = accept_len;
                        if !has_images {
                            fed_tokens.extend_from_slice(&verify_block[..accept_len]);
                        }
                        self.telemetry.dflash2_steps.fetch_add(1, Ordering::Relaxed);
                        self.telemetry.dflash2_accepted_drafts.fetch_add(accepted_drafts as u64, Ordering::Relaxed);
                        self.telemetry.dflash2_last_active_ms.store(now_epoch_ms(), Ordering::Relaxed);
                        slot_tel.seq_len.store(lease.meta.seq_len, Ordering::Relaxed);
                        slot_tel.cur_k.store(k_ver, Ordering::Relaxed);
                        slot_tel.last_active_ms.store(now_epoch_ms(), Ordering::Relaxed);

                        let mut chunk_emit = Vec::new();
                        let mut hit_stop = false;
                        for &t in &emitted {
                            if is_eos(t) {
                                finish_reason = "stop";
                                hit_stop = true;
                                break;
                            }
                            if t == end_think_id {
                                in_think = false;
                            }
                            gen_ids.push(t);
                            chunk_emit.push(t);
                            if gen_ids.len() >= max_new {
                                hit_stop = true;
                                break;
                            }
                        }
                        if !chunk_emit.is_empty() {
                            self.telemetry.total_generated_tokens.fetch_add(chunk_emit.len() as u64, Ordering::Relaxed);
                            let dec_s = t_dec.elapsed().as_secs_f64().max(1e-3);
                            let tps10 = ((gen_ids.len() as f64 / dec_s) * 10.0) as u64;
                            slot_tel.decode_tps_x10.store(tps10, Ordering::Relaxed);
                            self.telemetry.last_decode_tps_x10.store(tps10, Ordering::Relaxed);
                            if !on_new_tokens(&chunk_emit) {
                                hit_stop = true;
                            }
                        }
                        if hit_stop {
                            break;
                        }
                        if let Some(cap) = think_cap {
                            if in_think && (gen_ids.len() >= cap || has_thinking_loop(&gen_ids)) {
                                forced_close_think = true;
                                break;
                            }
                        }
                        anchor = *emitted.last().unwrap();
                        let t_redraft = std::time::Instant::now();
                        let mut fused = false;
                        drafts = if let Some(nd) = pre_drafted {
                            // Draft was fused into the verify round-trip on the
                            // last stage — for full AND partial acceptance (the
                            // deferred-commit protocol needs no repair re-run:
                            // the next verify pass rolls the accepted rows from
                            // the per-row histories). Its cost is inside
                            // verify_ms.
                            fused = true;
                            last_draft_ms = 0.0;
                            nd
                        } else {
                            let t_df = std::time::Instant::now();
                            let d = self.dflash2_ingest_and_draft(lease.meta.slot_id, accept_len, Some(anchor))?;
                            last_draft_ms = t_df.elapsed().as_secs_f64() * 1e3;
                            d
                        };
                        let redraft_ms = t_redraft.elapsed().as_secs_f64() * 1e3;
                        if spec_prof {
                            let step_ms = t_step.elapsed().as_secs_f64() * 1e3;
                            eprintln!(
                                "[specprof] step={} k_ver={} acc={} fused={} draft_ms={:.2} verify_ms={:.2} redraft_ms={:.2} step_ms={:.2}",
                                spec_steps, k_ver, accepted_drafts, fused as u8,
                                draft_ms, verify_ms, redraft_ms, step_ms
                            );
                        }
                    }
                }
            }
        } else if greedy_no_rep {
            let mut next_tok = pre.first_argmax.ok_or("missing first argmax")?;
            for step in 0..max_new {
                if is_eos(next_tok) {
                    finish_reason = "stop";
                    break;
                }
                if next_tok == end_think_id {
                    in_think = false;
                }
                gen_ids.push(next_tok);
                self.telemetry.total_generated_tokens.fetch_add(1, Ordering::Relaxed);
                slot_tel.seq_len.store(lease.meta.seq_len, Ordering::Relaxed);
                slot_tel.cur_k.store(0, Ordering::Relaxed);
                slot_tel.last_active_ms.store(now_epoch_ms(), Ordering::Relaxed);
                if gen_ids.len() > 1 {
                    let dec_s = t_dec.elapsed().as_secs_f64().max(1e-3);
                    let tps10 = ((gen_ids.len() as f64 / dec_s) * 10.0) as u64;
                    slot_tel.decode_tps_x10.store(tps10, Ordering::Relaxed);
                    self.telemetry.last_decode_tps_x10.store(tps10, Ordering::Relaxed);
                }
                if !on_new_tokens(&[next_tok]) {
                    break;
                }
                if let Some(cap) = think_cap {
                    if in_think && (gen_ids.len() >= cap || has_thinking_loop(&gen_ids)) {
                        forced_close_think = true;
                        break;
                    }
                }
                if step + 1 < max_new {
                    let t_fwd = std::time::Instant::now();
                    next_tok = match self.forward_decode_single(&mut lease.meta, next_tok, true)? {
                        ForwardReply::Argmax(v) => {
                            if !has_images {
                                fed_tokens.push(next_tok);
                            }
                            v[0]
                        }
                        ForwardReply::DoorbellSeq(seq) => {
                            // Sync-free doorbell decode: spin on the slot's
                            // pinned doorbell for the GPU-published token
                            // (zero-copy read — no stream sync, no D2H).
                            if !has_images {
                                fed_tokens.push(next_tok);
                            }
                            self.doorbell_wait_token(lease.meta.slot_id, seq)?
                        }
                        _ => return Err("unexpected greedy decode reply".to_string()),
                    };
                    if spec_prof {
                        eprintln!(
                            "[specprof] plain step={} fwd_ms={:.2}",
                            step,
                            t_fwd.elapsed().as_secs_f64() * 1e3
                        );
                    }
                }
            }
        } else if !rep_active && self.family_id == "qwen4" {
            // Fast GPU-side stochastic sampling (zero 1 MiB logit D2H + CUDA graph S=1!).
            let first_logits_ref = pre
                .first_logits
                .as_ref()
                .ok_or("missing full logits for sampling")?;
            let mut next_tok = sample_token_with_params(
                first_logits_ref.as_slice(),
                &gen_ids,
                params,
                &mut rng_state,
            );
            for step in 0..max_new {
                if is_eos(next_tok) {
                    finish_reason = "stop";
                    break;
                }
                if next_tok == end_think_id {
                    in_think = false;
                }
                gen_ids.push(next_tok);
                self.telemetry.total_generated_tokens.fetch_add(1, Ordering::Relaxed);
                slot_tel.seq_len.store(lease.meta.seq_len, Ordering::Relaxed);
                slot_tel.cur_k.store(0, Ordering::Relaxed);
                slot_tel.last_active_ms.store(now_epoch_ms(), Ordering::Relaxed);
                if gen_ids.len() > 1 {
                    let dec_s = t_dec.elapsed().as_secs_f64().max(1e-3);
                    let tps10 = ((gen_ids.len() as f64 / dec_s) * 10.0) as u64;
                    slot_tel.decode_tps_x10.store(tps10, Ordering::Relaxed);
                    self.telemetry.last_decode_tps_x10.store(tps10, Ordering::Relaxed);
                }
                if !on_new_tokens(&[next_tok]) {
                    break;
                }
                if let Some(cap) = think_cap {
                    if in_think && (gen_ids.len() >= cap || has_thinking_loop(&gen_ids)) {
                        forced_close_think = true;
                        break;
                    }
                }
                if step + 1 < max_new {
                    let sp = GpuSampleParams {
                        temp: params.temperature,
                        min_p: params.min_p,
                        top_k: params.top_k as i32,
                        top_p: params.top_p,
                        seeds: next_gpu_seeds(&mut rng_state),
                    };
                    let sampled = self.forward_decode_single_gpu_sample(&mut lease.meta, next_tok, sp)?;
                    if !has_images {
                        fed_tokens.push(next_tok);
                    }
                    next_tok = sampled;
                }
            }
        } else {
            let first_logits_ref = pre
                .first_logits
                .as_ref()
                .ok_or("missing full logits for sampling")?;
            let mut owned_logits: Option<Vec<f32>> = None;
            for step in 0..max_new {
                let cur_logits: &[f32] = match &owned_logits {
                    Some(v) => v.as_slice(),
                    None => first_logits_ref.as_slice(),
                };
                let next_tok = sample_token_with_params(cur_logits, &gen_ids, params, &mut rng_state);
                if is_eos(next_tok) {
                    finish_reason = "stop";
                    break;
                }
                if next_tok == end_think_id {
                    in_think = false;
                }
                gen_ids.push(next_tok);
                self.telemetry.total_generated_tokens.fetch_add(1, Ordering::Relaxed);
                slot_tel.seq_len.store(lease.meta.seq_len, Ordering::Relaxed);
                slot_tel.cur_k.store(0, Ordering::Relaxed);
                slot_tel.last_active_ms.store(now_epoch_ms(), Ordering::Relaxed);
                if gen_ids.len() > 1 {
                    let dec_s = t_dec.elapsed().as_secs_f64().max(1e-3);
                    let tps10 = ((gen_ids.len() as f64 / dec_s) * 10.0) as u64;
                    slot_tel.decode_tps_x10.store(tps10, Ordering::Relaxed);
                    self.telemetry.last_decode_tps_x10.store(tps10, Ordering::Relaxed);
                }
                if !on_new_tokens(&[next_tok]) {
                    break;
                }
                if let Some(cap) = think_cap {
                    if in_think && (gen_ids.len() >= cap || has_thinking_loop(&gen_ids)) {
                        forced_close_think = true;
                        break;
                    }
                }
                if step + 1 < max_new {
                    owned_logits = match self.forward_decode_single(&mut lease.meta, next_tok, false)? {
                        ForwardReply::Logits(v) => {
                            if !has_images {
                                fed_tokens.push(next_tok);
                            }
                            Some(v)
                        }
                        _ => return Err("unexpected sampling decode reply".to_string()),
                    };
                }
            }
        }

        // Flush any pending speculative KDA state
        if lease.meta.pending_accept > 0 {
            self.flush_pending_kda(&mut lease.meta)?;
        }

        // Graceful `</think>` closing: if the thinking cap or spiral detector triggered before `</think>`,
        // feed the 1 un-fed token + `</think>` (154842) in ~12ms and continue decoding the actual answer!
        if forced_close_think && gen_ids.len() + 4 < max_new {
            let already_fed = lease.meta.seq_len.saturating_sub(prompt_ids.len());
            let mut bridge_tokens: Vec<i32> = Vec::with_capacity(4);
            if already_fed < gen_ids.len() {
                bridge_tokens.extend_from_slice(&gen_ids[already_fed..]);
            }
            if self.family_id == "qwen4" {
                // Agnes / Qwen4 native closure sequence: `\n` (198) + `</think>` (248069) + `\n\n` (271)
                bridge_tokens.push(198);
                bridge_tokens.push(end_think_id);
                gen_ids.push(198);
                gen_ids.push(end_think_id);
                self.telemetry.total_generated_tokens.fetch_add(2, Ordering::Relaxed);
                let _cont = on_new_tokens(&[198, end_think_id]);
                if _cont && lease.meta.seq_len + bridge_tokens.len() < lease.meta.max_seq {
                    let final_head = if greedy_no_rep {
                        HeadMode::Argmax(1)
                    } else {
                        HeadMode::FullLogitsLast
                    };
                    let br_rep = self.forward_prefill_segment(
                        &mut lease.meta,
                        &bridge_tokens,
                        None,
                        use_dflash,
                        final_head,
                    )?;
                    let (br_argmax, br_logits) = match br_rep {
                        ForwardReply::Argmax(v) => (Some(v[0]), None),
                        ForwardReply::Logits(v) => {
                            let mut bi = 0usize;
                            let mut bv = f32::NEG_INFINITY;
                            for (i, &x) in v.iter().enumerate() {
                                if x > bv {
                                    bv = x;
                                    bi = i;
                                }
                            }
                            (Some(bi as i32), Some(Arc::new(v)))
                        }
                        _ => return Err("unexpected think-bridge reply".to_string()),
                    };
                    let mut full_prefix = Vec::with_capacity(prompt_ids.len() + gen_ids.len());
                    full_prefix.extend_from_slice(prompt_ids);
                    full_prefix.extend_from_slice(&gen_ids);
                    let bridge_pre = PrefillReady {
                        first_argmax: br_argmax,
                        first_logits: br_logits,
                        prefill_ms: pre.prefill_ms,
                        cached_tokens: pre.cached_tokens,
                        has_images,
                        has_dflash: use_dflash,
                        mtp_prime_row: bridge_tokens.len() - 1,
                    };
                    let mut params2 = *params;
                    params2.think_budget = None;
                    let rem_max = max_new.saturating_sub(gen_ids.len());
                    drop(_slot_guard);
                    let out2 = self.decode_from_prefilled(
                        lease,
                        &full_prefix,
                        &bridge_pre,
                        rem_max,
                        &params2,
                        is_eos,
                        on_new_tokens,
                    )?;
                    gen_ids.extend_from_slice(&out2.gen_ids);
                    return Ok(GenerateOutput {
                        gen_ids,
                        finish_reason: out2.finish_reason,
                        prefill_ms: pre.prefill_ms,
                        spec_steps: spec_steps + out2.spec_steps,
                        accepted_drafts: total_accepted_drafts + out2.accepted_drafts,
                        cached_tokens: pre.cached_tokens,
                        jepa_label: None,
                    });
                }
            } else {
            bridge_tokens.push(end_think_id);
            gen_ids.push(end_think_id);
            self.telemetry.total_generated_tokens.fetch_add(1, Ordering::Relaxed);
            if on_new_tokens(&[end_think_id]) && lease.meta.seq_len + bridge_tokens.len() < lease.meta.max_seq {
                let final_head = if greedy_no_rep {
                    HeadMode::Argmax(1)
                } else {
                    HeadMode::FullLogitsLast
                };
                let br_rep = self.forward_prefill_segment(
                    &mut lease.meta,
                    &bridge_tokens,
                    None,
                    use_dflash,
                    final_head,
                )?;
                let (br_argmax, br_logits) = match br_rep {
                    ForwardReply::Argmax(v) => (Some(v[0]), None),
                    ForwardReply::Logits(v) => {
                        let mut bi = 0usize;
                        let mut bv = f32::NEG_INFINITY;
                        for (i, &x) in v.iter().enumerate() {
                            if x > bv {
                                bv = x;
                                bi = i;
                            }
                        }
                        (Some(bi as i32), Some(Arc::new(v)))
                    }
                    _ => return Err("unexpected think-bridge reply".to_string()),
                };
                let mut full_prefix = Vec::with_capacity(prompt_ids.len() + gen_ids.len());
                full_prefix.extend_from_slice(prompt_ids);
                full_prefix.extend_from_slice(&gen_ids);
                let bridge_pre = PrefillReady {
                    first_argmax: br_argmax,
                    first_logits: br_logits,
                    prefill_ms: pre.prefill_ms,
                    cached_tokens: pre.cached_tokens,
                    has_images,
                    has_dflash: use_dflash,
                    // The bridge segment IS the last prefill chunk (<=4 tokens).
                    mtp_prime_row: bridge_tokens.len() - 1,
                };
                let mut params2 = *params;
                params2.think_budget = None;
                let rem_max = max_new.saturating_sub(gen_ids.len());
                drop(_slot_guard);
                let out2 = self.decode_from_prefilled(
                    lease,
                    &full_prefix,
                    &bridge_pre,
                    rem_max,
                    &params2,
                    is_eos,
                    on_new_tokens,
                )?;
                gen_ids.extend_from_slice(&out2.gen_ids);
                return Ok(GenerateOutput {
                    gen_ids,
                    finish_reason: out2.finish_reason,
                    prefill_ms: pre.prefill_ms,
                    spec_steps: spec_steps + out2.spec_steps,
                    accepted_drafts: total_accepted_drafts + out2.accepted_drafts,
                    cached_tokens: pre.cached_tokens,
                    jepa_label: None,
                });
            }
            }
        }

        if !has_images && fed_tokens.len() == lease.meta.seq_len && !fed_tokens.is_empty() {
            lease.cache_state.live_tokens = fed_tokens;
            lease.cache_state.live_has_dflash = use_dflash;
        } else {
            lease.cache_state.live_tokens.clear();
            lease.cache_state.live_has_dflash = false;
        }
        lease.committed = true;

        Ok(GenerateOutput {
            gen_ids,
            finish_reason,
            prefill_ms: pre.prefill_ms,
            spec_steps,
            accepted_drafts: total_accepted_drafts,
            cached_tokens: pre.cached_tokens,
            jepa_label: None,
        })
    }
}

impl Drop for PipelineEngine {
    fn drop(&mut self) {
        let _ = self.stage0_tx.send(StageMsg::Shutdown);
        for h in self.workers.drain(..) {
            let _ = h.join();
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn stage_worker_loop(
    stage_idx: usize,
    is_first: bool,
    is_last: bool,
    st: StageRunner,
    tc: TextConfig,
    tap_layers: Option<Vec<usize>>,
    recv_bufs: Option<[DeviceBuf; 2]>,
    mut slot_states: Vec<Vec<LayerState>>,
    slot_kda_snaps: Vec<[Vec<Option<KdaStateSnapshot>>; 2]>,
    aux_targets: Vec<Vec<AuxDstTarget>>,
    rx: Receiver<StageMsg>,
    prev_free_tx: Option<[SyncSender<()>; 2]>,
    prev_peer_ready_ev: Option<[Arc<CudaEvent>; 2]>,
    prev_recv_done_ev: Option<[Arc<CudaEvent>; 2]>,
    xfer_link: Option<XferLink>,
    next_ctrl_tx: Option<SyncSender<StageMsg>>,
    vision: Option<VisionEncoder>,
    dflash2: Option<DFlash2Model>,
    mut slot_df_caches: Vec<Option<DFlash2Cache>>,
    mut slot_df_snaps: Vec<[Option<DFlash2Snapshot>; 2]>,
    mtp: Option<MtpDrafter>,
    mut slot_mtp_states: Vec<MtpSlotState>,
    slot_doorbells: Vec<Arc<SlotDoorbell>>,
    active_requests: Arc<AtomicUsize>,
    aux_ready_seq: Arc<Vec<[AtomicU64; 3]>>,
    telemetry: Arc<LiveTelemetry>,
) {
    if let Err(e) = st.stream.activate() {
        eprintln!("[breadgin-gpu{}] failed to activate stream: {}", st.dev, e);
        return;
    }

    let num_slots = slot_states.len();
    let mut slot_warmed_s1 = vec![false; num_slots];
    let mut slot_warmed_s1_body = vec![false; num_slots];
    let mut slot_warmed_spec = vec![[false; 5]; num_slots];
    let mut slot_warmed_mtp = vec![[false; 3]; num_slots];
    let mut slot_graphs_s1: Vec<Option<CudaGraphExec>> = (0..num_slots).map(|_| None).collect();
    let mut slot_graphs_s1_body: Vec<Option<CudaGraphExec>> = (0..num_slots).map(|_| None).collect();
    let mut slot_graphs_spec: Vec<[Option<CudaGraphExec>; 5]> =
        (0..num_slots).map(|_| [None, None, None, None, None]).collect();
    let mut slot_graphs_mtp: Vec<[Option<CudaGraphExec>; 3]> =
        (0..num_slots).map(|_| [None, None, None]).collect();
    let (d_gpu_sample_scratch, d_gpu_sample_seeds, d_gpu_sample_out, d_gpu_sample_acc) =
        if is_last && st.family_id == "qwen4" {
            match (
                DeviceBuf::alloc(st.dev, 16 * 36 * 1024),
                DeviceBuf::alloc_zeroed(st.dev, 16 * 8),
                DeviceBuf::alloc_zeroed(st.dev, 16 * 4),
                DeviceBuf::alloc_zeroed(st.dev, 16 * 4),
            ) {
                (Ok(a), Ok(b), Ok(c), Ok(d)) => (Some(a), Some(b), Some(c), Some(d)),
                _ => (None, None, None, None),
            }
        } else {
            (None, None, None, None)
        };
    let mut batch_warmed: HashSet<(usize, usize, usize, usize)> = HashSet::new();
    let mut batch_graphs: HashMap<(usize, usize, usize, usize), CudaGraphExec> = HashMap::new();
    let mut qwen4_lora = Qwen4LoraState::default();
    let mut out_seq = 0usize;
    let mut deferred: VecDeque<StageMsg> = VecDeque::new();

    loop {
        let mut msg = if let Some(m) = deferred.pop_front() {
            m
        } else {
            match rx.recv() {
                Ok(m) => m,
                Err(_) => break,
            }
        };

        // Stage 0 multi-user micro-batch coalescing under load (active >= 3):
        // Pairs 2 concurrent decode requests (e.g. 2 x S=4 = S_tot=8) into ONE shared forward pass!
        // GLM-only: qwen4's per-slot sequential states (GDN/QSA pool/PLE) and
        // per-slot host staging cannot share one batched body pass.
        if is_first && active_requests.load(Ordering::Relaxed) >= 3 && st.family_id == "glm5" {
            if let StageMsg::Forward { job, in_ping } = msg {
                if job.speculative_mode && job.capture_aux && job.s <= 4 && matches!(job.head_mode, HeadMode::Argmax(_)) {
                    let mut batch = vec![job];
                    let mut total_s = batch[0].s;
                    let deadline = std::time::Instant::now() + Duration::from_micros(1200);
                    while batch.len() < 2 && total_s + 4 <= 8 {
                        let next_opt = if let Ok(m2) = rx.try_recv() {
                            Some(m2)
                        } else {
                            let rem = deadline.saturating_duration_since(std::time::Instant::now());
                            if rem.is_zero() {
                                None
                            } else {
                                rx.recv_timeout(rem).ok()
                            }
                        };
                        match next_opt {
                            Some(StageMsg::Forward { job: j2, in_ping: p2 }) => {
                                let dup = batch.iter().any(|b| b.slot_id == j2.slot_id);
                                if !dup
                                    && j2.speculative_mode
                                    && j2.capture_aux
                                    && total_s + j2.s <= 8
                                    && matches!(j2.head_mode, HeadMode::Argmax(_))
                                {
                                    total_s += j2.s;
                                    batch.push(j2);
                                } else {
                                    deferred.push_back(StageMsg::Forward { job: j2, in_ping: p2 });
                                    break;
                                }
                            }
                            Some(other) => {
                                deferred.push_back(other);
                                break;
                            }
                            None => break,
                        }
                    }
                    msg = if batch.len() >= 2 {
                        StageMsg::ForwardBatch { jobs: batch, in_ping }
                    } else {
                        StageMsg::Forward { job: batch.pop().unwrap(), in_ping }
                    };
                } else {
                    msg = StageMsg::Forward { job, in_ping };
                }
            }
        }

        match msg {
            StageMsg::EncodeImages { images, reply } => {
                let n_imgs = images.len() as u64;
                let t_vis = std::time::Instant::now();
                telemetry.stages[stage_idx].phase.store(3, Ordering::Relaxed);
                telemetry.stages[stage_idx].last_active_ms.store(now_epoch_ms(), Ordering::Relaxed);
                let res = (|| -> Result<Arc<DeviceBuf>, String> {
                    let vis = vision
                        .as_ref()
                        .ok_or_else(|| "vision encoder not loaded on GPU 0".to_string())?;
                    let buf = vis.encode_images(&st.stream, &st.cublas, &images)?;
                    Ok(Arc::new(buf))
                })();
                let vis_ms10 = (t_vis.elapsed().as_secs_f64() * 10000.0) as u64;
                telemetry.vision_images_encoded.fetch_add(n_imgs, Ordering::Relaxed);
                telemetry.vision_last_ms_x10.store(vis_ms10, Ordering::Relaxed);
                telemetry.vision_last_active_ms.store(now_epoch_ms(), Ordering::Relaxed);
                telemetry.stages[stage_idx].last_step_us.store(t_vis.elapsed().as_micros() as u64, Ordering::Relaxed);
                telemetry.stages[stage_idx].last_active_ms.store(now_epoch_ms(), Ordering::Relaxed);
                let _ = reply.send(res);
            }
            StageMsg::ReadExpertHist { mut acc, reply } => {
                let res = (|| -> Result<(), String> {
                    st.stream.activate()?;
                    for lw in &st.layers {
                        if let MlpWeights::Moe(ref moe) = lw.mlp {
                            let n_e = moe.experts.len();
                            let mut counts = vec![0u32; n_e];
                            let bytes = unsafe {
                                std::slice::from_raw_parts_mut(counts.as_mut_ptr() as *mut u8, n_e * 4)
                            };
                            moe.d_expert_hist.copy_to_host_async(bytes)?;
                            acc.push((lw.layer_idx, counts));
                        }
                    }
                    st.stream.sync()
                })();
                if is_last {
                    let _ = reply.send(res.map(|_| acc));
                } else if let Some(ref ntx) = next_ctrl_tx {
                    if let Err(e) = res {
                        let _ = reply.send(Err(e));
                    } else {
                        let _ = ntx.send(StageMsg::ReadExpertHist { acc, reply });
                    }
                }
            }
            StageMsg::ResetExpertHist { ack } => {
                let res = (|| -> Result<(), String> {
                    st.stream.activate()?;
                    for lw in &st.layers {
                        if let MlpWeights::Moe(ref moe) = lw.mlp {
                            moe.d_expert_hist.zero()?;
                        }
                    }
                    st.stream.sync()
                })();
                if is_last {
                    if let Some(tx) = ack {
                        let _ = tx.send(res);
                    }
                } else if let Some(ref ntx) = next_ctrl_tx {
                    if res.is_err() {
                        if let Some(tx) = ack {
                            let _ = tx.send(res);
                        }
                    } else {
                        let _ = ntx.send(StageMsg::ResetExpertHist { ack });
                    }
                }
            }
            StageMsg::LoadQwen4Lora { adapter, reply } => {
                let res = qwen4_lora.apply(&st, &adapter);
                if res.is_ok() {
                    slot_warmed_s1.fill(false);
                    slot_warmed_s1_body.fill(false);
                    slot_warmed_spec.fill([false; 5]);
                    for g in &mut slot_graphs_s1 { *g = None; }
                    for g in &mut slot_graphs_s1_body { *g = None; }
                    for gs in &mut slot_graphs_spec { *gs = [None, None, None, None, None]; }
                    batch_warmed.clear();
                    batch_graphs.clear();
                }
                let _ = reply.send(res);
            }
            StageMsg::UnloadQwen4Lora { reply } => {
                let res = qwen4_lora.unload(&st).map(|()| qwen4_lora.status.clone());
                if res.is_ok() {
                    slot_warmed_s1.fill(false);
                    slot_warmed_s1_body.fill(false);
                    slot_warmed_spec.fill([false; 5]);
                    for g in &mut slot_graphs_s1 { *g = None; }
                    for g in &mut slot_graphs_s1_body { *g = None; }
                    for gs in &mut slot_graphs_spec { *gs = [None, None, None, None, None]; }
                    batch_warmed.clear();
                    batch_graphs.clear();
                }
                let _ = reply.send(res);
            }
            StageMsg::ExtractQwen4Jepa { tokens, spans, max_chunk, reply } => {
                let res = extract_qwen4_jepa_spans_on_stage(&st, &tc, max_chunk, &tokens, &spans);
                let _ = reply.send(res);
            }
            StageMsg::RunQwen4JepaStage { tokens, in_streams, spans, max_chunk, tap_layer, reply } => {
                let res = run_qwen4_jepa_stage(
                    &st,
                    is_first,
                    is_last,
                    &tc,
                    max_chunk,
                    &tokens,
                    in_streams.as_deref(),
                    &spans,
                    tap_layer,
                );
                let _ = reply.send(res);
            }
            StageMsg::Shutdown => {
                if let Some(ref xl) = xfer_link {
                    let _ = xl.tx.send(None);
                }
                if let Some(ref ntx) = next_ctrl_tx {
                    let _ = ntx.send(StageMsg::Shutdown);
                }
                break;
            }
            StageMsg::ResetSlot { slot_id, ack } => {
                let mut res = st.stream.activate();
                if res.is_ok() {
                    for ls in &mut slot_states[slot_id] {
                        let r = match ls {
                            LayerState::Kda(k) => k.reset(),
                            LayerState::Dsa(d) => d.reset(),
                            LayerState::Gdn(g) => g.reset(),
                            LayerState::Qsa(q) => q.reset(),
                            LayerState::Qwen4Ple(p) => p.reset(),
                        };
                        if let Err(e) = r {
                            res = Err(e);
                            break;
                        }
                    }
                    if res.is_ok() {
                        res = st.stream.sync();
                    }
                }
                if is_last {
                    if let Some(ref mut dfc) = slot_df_caches[slot_id] {
                        dfc.reset();
                    }
                    if let (Some(ref m), Some(slot)) = (&mtp, slot_mtp_states.get_mut(slot_id)) {
                        if let Err(e) = m.reset_slot(slot) {
                            res = Err(e);
                        }
                    }
                    if let Some(tx) = ack {
                        let _ = tx.send(res);
                    }
                } else if let Some(ref ntx) = next_ctrl_tx {
                    if res.is_err() {
                        if let Some(tx) = ack {
                            let _ = tx.send(res);
                        }
                    } else {
                        let _ = ntx.send(StageMsg::ResetSlot { slot_id, ack });
                    }
                }
            }
            StageMsg::SaveSnapshot { slot_id, ckpt_idx, ack } => {
                let res = (|| -> Result<(), String> {
                    st.stream.activate()?;
                    for (li, ls) in slot_states[slot_id].iter().enumerate() {
                        // Qwen4 appends a trailing family-specific state
                        // (Qwen4Ple) with no KDA snapshot — skip it.
                        if li >= slot_kda_snaps[slot_id][ckpt_idx].len() {
                            break;
                        }
                        if let (LayerState::Kda(k), Some(ref snap)) =
                            (ls, &slot_kda_snaps[slot_id][ckpt_idx][li])
                        {
                            k.save_to(snap)?;
                        }
                    }
                    if is_last {
                        if let (Some(ref dfc), Some(ref mut df_snap)) =
                            (&slot_df_caches[slot_id], &mut slot_df_snaps[slot_id][ckpt_idx])
                        {
                            dfc.save_to(df_snap)?;
                        }
                    }
                    st.stream.sync()
                })();
                if is_last {
                    if let Some(tx) = ack {
                        let _ = tx.send(res);
                    }
                } else if let Some(ref ntx) = next_ctrl_tx {
                    if res.is_err() {
                        if let Some(tx) = ack {
                            let _ = tx.send(res);
                        }
                    } else {
                        let _ = ntx.send(StageMsg::SaveSnapshot { slot_id, ckpt_idx, ack });
                    }
                }
            }
            StageMsg::RestoreSnapshot { slot_id, ckpt_idx, ack } => {
                let res = (|| -> Result<(), String> {
                    st.stream.activate()?;
                    for (li, ls) in slot_states[slot_id].iter_mut().enumerate() {
                        // Qwen4 appends a trailing family-specific state
                        // (Qwen4Ple) with no KDA snapshot — skip it.
                        if li >= slot_kda_snaps[slot_id][ckpt_idx].len() {
                            break;
                        }
                        if let (LayerState::Kda(k), Some(ref snap)) =
                            (ls, &slot_kda_snaps[slot_id][ckpt_idx][li])
                        {
                            k.restore_from(snap)?;
                        }
                    }
                    if is_last {
                        if let (Some(ref mut dfc), Some(ref df_snap)) =
                            (&mut slot_df_caches[slot_id], &slot_df_snaps[slot_id][ckpt_idx])
                        {
                            dfc.restore_from(df_snap)?;
                        }
                    }
                    st.stream.sync()
                })();
                if is_last {
                    if let Some(tx) = ack {
                        let _ = tx.send(res);
                    }
                } else if let Some(ref ntx) = next_ctrl_tx {
                    if res.is_err() {
                        if let Some(tx) = ack {
                            let _ = tx.send(res);
                        }
                    } else {
                        let _ = ntx.send(StageMsg::RestoreSnapshot { slot_id, ckpt_idx, ack });
                    }
                }
            }
            StageMsg::CloneSlot {
                src_slot,
                dst_slot,
                seq_len,
                include_dflash,
                ack,
            } => {
                let res = (|| -> Result<(), String> {
                    st.stream.activate()?;
                    if src_slot != dst_slot {
                        let (src_layers, dst_layers) = if src_slot < dst_slot {
                            let (left, right) = slot_states.split_at_mut(dst_slot);
                            (&left[src_slot], &mut right[0])
                        } else {
                            let (left, right) = slot_states.split_at_mut(src_slot);
                            (&right[0], &mut left[dst_slot])
                        };
                        for (sl, dl) in src_layers.iter().zip(dst_layers.iter_mut()) {
                            match (sl, dl) {
                                (LayerState::Kda(sk), LayerState::Kda(dk)) => sk.copy_to(dk)?,
                                (LayerState::Dsa(sd), LayerState::Dsa(dd)) => {
                                    sd.copy_prefix_to(dd, seq_len, &tc)?
                                }
                                (LayerState::Gdn(sg), LayerState::Gdn(dg)) => {
                                    // GDN state copy: conv + recurrent D2D.
                                    unsafe {
                                        check(
                                            breadgin_kernels::breadgin_memcpy_d2d_async(
                                                dg.conv.as_mut_ptr(), sg.conv.as_ptr(), sg.conv.bytes,
                                            ),
                                            "gdn_copy_conv",
                                        )?;
                                        check(
                                            breadgin_kernels::breadgin_memcpy_d2d_async(
                                                dg.recurrent.as_mut_ptr(), sg.recurrent.as_ptr(), sg.recurrent.bytes,
                                            ),
                                            "gdn_copy_rec",
                                        )?;
                                    }
                                }
                                (LayerState::Qsa(sq), LayerState::Qsa(dq)) => {
                                    let n = seq_len.min(sq.max_seq).min(dq.max_seq);
                                    if n > 0 {
                                        // Head-major [hkv, max_seq, head_dim] K/V: copy the
                                        // first n token rows per head. Pool: n/4 complete
                                        // blocks. Tail + d_past copied whole (tail slots only
                                        // hold tokens < n by construction).
                                        let hd = tc.qk_head_dim;
                                        let hkv = tc.num_key_value_heads;
                                        let row_b = hd * 2;
                                        let id = tc.index_head_dim;
                                        unsafe {
                                            for h in 0..hkv {
                                                let off = h * sq.max_seq * row_b;
                                                check(
                                                    breadgin_kernels::breadgin_memcpy_d2d_async(
                                                        (dq.k_cache.as_mut_ptr() as *mut u8).add(off) as *mut c_void,
                                                        (sq.k_cache.as_ptr() as *const u8).add(off) as *const c_void,
                                                        n * row_b,
                                                    ),
                                                    "qsa_copy_k",
                                                )?;
                                                check(
                                                    breadgin_kernels::breadgin_memcpy_d2d_async(
                                                        (dq.v_cache.as_mut_ptr() as *mut u8).add(off) as *mut c_void,
                                                        (sq.v_cache.as_ptr() as *const u8).add(off) as *const c_void,
                                                        n * row_b,
                                                    ),
                                                    "qsa_copy_v",
                                                )?;
                                            }
                                            let pool_b = (n / tc.index_compress_ratio.max(1)) * id * 2;
                                            if pool_b > 0 {
                                                check(
                                                    breadgin_kernels::breadgin_memcpy_d2d_async(
                                                        dq.pool.as_mut_ptr(), sq.pool.as_ptr(), pool_b,
                                                    ),
                                                    "qsa_copy_pool",
                                                )?;
                                            }
                                            check(
                                                breadgin_kernels::breadgin_memcpy_d2d_async(
                                                    dq.tail_k.as_mut_ptr(), sq.tail_k.as_ptr(), sq.tail_k.bytes,
                                                ),
                                                "qsa_copy_tail_k",
                                            )?;
                                            check(
                                                breadgin_kernels::breadgin_memcpy_d2d_async(
                                                    dq.tail_cs.as_mut_ptr(), sq.tail_cs.as_ptr(), sq.tail_cs.bytes,
                                                ),
                                                "qsa_copy_tail_cs",
                                            )?;
                                            check(
                                                breadgin_kernels::breadgin_memcpy_d2d_async(
                                                    dq.d_past.as_mut_ptr(), sq.d_past.as_ptr(), 4,
                                                ),
                                                "qsa_copy_d_past",
                                            )?;
                                        }
                                    }
                                }
                                (LayerState::Qwen4Ple(sp), LayerState::Qwen4Ple(dp)) => {
                                    // PLE conv state D2D + host history mirror.
                                    unsafe {
                                        check(
                                            breadgin_kernels::breadgin_memcpy_d2d_async(
                                                dp.conv.as_mut_ptr(), sp.conv.as_ptr(), sp.conv.bytes,
                                            ),
                                            "ple_copy_conv",
                                        )?;
                                    }
                                    dp.prev_host = sp.prev_host;
                                    dp.toks_since_eos = sp.toks_since_eos;
                                }
                                _ => {}
                            }
                        }
                        if is_last && include_dflash {
                            let (src_df, dst_df) = if src_slot < dst_slot {
                                let (left, right) = slot_df_caches.split_at_mut(dst_slot);
                                (&left[src_slot], &mut right[0])
                            } else {
                                let (left, right) = slot_df_caches.split_at_mut(src_slot);
                                (&right[0], &mut left[dst_slot])
                            };
                            if let (Some(ref s), Some(ref mut d)) = (src_df, dst_df) {
                                s.copy_to(d)?;
                            }
                        }
                    }
                    st.stream.sync()
                })();
                if is_last {
                    if let Some(tx) = ack {
                        let _ = tx.send(res);
                    }
                } else if let Some(ref ntx) = next_ctrl_tx {
                    if res.is_err() {
                        if let Some(tx) = ack {
                            let _ = tx.send(res);
                        }
                    } else {
                        let _ = ntx.send(StageMsg::CloneSlot {
                            src_slot,
                            dst_slot,
                            seq_len,
                            include_dflash,
                            ack,
                        });
                    }
                }
            }
            StageMsg::FlushPendingKda {
                slot_id,
                seq_len,
                pending_accept,
                ack,
            } => {
                let res = (|| -> Result<(), String> {
                    st.stream.activate()?;
                    if st.family_id == "qwen4" {
                        // Qwen4 deferred-commit flush: run the spec kernels with
                        // S=0 so they commit exactly the pending_accept rows
                        // (GDN conv + recurrent, QSA tails, PLE conv). Mirrors
                        // BreadginEngine::flush_pending_qwen4 (engine path). The PLE
                        // host mirror is NOT touched here: it is folded at
                        // acceptance time in the verify reply path, so it is
                        // already at the committed prefix.
                        let q4 = st.scratch.qwen4.as_ref().ok_or("qwen4: scratch not allocated")?;
                        let qkv_q = (tc.linear_num_heads * tc.linear_head_dim) as i32;
                        let ksz = tc.linear_conv_kernel_dim as i32;
                        let v_heads = tc.gdn_value_heads as i32;
                        let hk = ((tc.linear_num_heads - tc.gdn_value_heads) / 2) as i32;
                        let hcd = (tc.hc_mult * tc.hidden_size) as i32;
                        let params: [i32; 2] = [seq_len as i32, pending_accept as i32];
                        let p_bytes = unsafe { std::slice::from_raw_parts(params.as_ptr() as *const u8, 8) };
                        st.scratch.d_step_params.copy_from_host_async(p_bytes)?;
                        let d_prev = unsafe { st.scratch.d_step_params.as_i32_ptr().add(1) };
                        for (li, lw) in st.layers.iter().enumerate() {
                            match (&lw.attn, &mut slot_states[slot_id][li]) {
                                (AttnWeights::Gdn(g), LayerState::Gdn(gst)) => {
                                    check(unsafe {
                                        breadgin_kernels::breadgin_qgdn_conv1d_silu_spec_d(
                                            q4.gdn_qkv.as_ptr(), g.conv1d.as_ptr(),
                                            gst.conv.as_mut_ptr(), gst.conv_hist.as_mut_ptr(),
                                            d_prev, q4.gdn_y.as_mut_ptr(), 0, qkv_q, ksz,
                                        )
                                    }, "flush_q4_gdn_conv")?;
                                    check(unsafe {
                                        breadgin_kernels::breadgin_qgdn_recurrent_fused_spec_d(
                                            gst.pend_q.as_ptr(), gst.pend_k.as_ptr(), gst.pend_v.as_ptr(),
                                            gst.pend_g.as_f32_ptr(), gst.pend_beta.as_f32_ptr(),
                                            d_prev,
                                            q4.gdn_y.as_ptr(),
                                            q4.gdn_a.as_ptr(), q4.gdn_b.as_ptr(),
                                            g.a_log.as_f32_ptr(), g.dt_bias.as_f32_ptr(),
                                            q4.gdn_z.as_ptr(), g.norm.as_ptr(),
                                            0,
                                            gst.recurrent.as_f32_mut_ptr(), q4.gdn_ng.as_mut_ptr(),
                                            1, hk, v_heads,
                                        )
                                    }, "flush_q4_gdn_rec")?;
                                }
                                (AttnWeights::Qsa(_), LayerState::Qsa(qst)) => {
                                    check(unsafe {
                                        breadgin_kernels::breadgin_qsa_tail_roll_d(
                                            qst.tail_hist_k.as_ptr(), qst.tail_hist_cs.as_f32_ptr(),
                                            d_prev,
                                            qst.tail_k.as_mut_ptr(), qst.tail_cs.as_f32_mut_ptr(),
                                        )
                                    }, "flush_q4_qsa_tail")?;
                                }
                                _ => {}
                            }
                        }
                        // PLE conv roll (S=0): layer index 1 owns the PLE state.
                        let n_layers = st.layers.len();
                        if let (Some(lw), Some(LayerState::Qwen4Ple(p))) =
                            (st.layers.get(1), slot_states[slot_id].get_mut(n_layers))
                        {
                            if let Some(ple) = &lw.qwen4_ple {
                                check(unsafe {
                                    breadgin_kernels::breadgin_qple_conv1d_silu_spec_d(
                                        q4.hc_normed.as_ptr(), ple.conv1d.as_ptr(), p.conv.as_mut_ptr(),
                                        p.conv_hist.as_mut_ptr(), d_prev,
                                        q4.ple_gated.as_ptr(), q4.ple_key.as_mut_ptr(),
                                        0, hcd, 4, 3,
                                    )
                                }, "flush_q4_ple_conv")?;
                            }
                        }
                        return st.stream.sync();
                    }
                    let h_i = tc.linear_num_heads as i32;
                    let hd_i = tc.linear_head_dim as i32;
                    let qkv_i = h_i * hd_i;
                    let ksz = tc.linear_conv_kernel_dim as i32;
                    let params: [i32; 2] = [seq_len as i32, pending_accept as i32];
                    let p_bytes = unsafe { std::slice::from_raw_parts(params.as_ptr() as *const u8, 8) };
                    st.scratch.d_step_params.copy_from_host_async(p_bytes)?;
                    let d_prev = unsafe { st.scratch.d_step_params.as_i32_ptr().add(1) };
                    for (li, lw) in st.layers.iter().enumerate() {
                        if let (AttnWeights::Kda(kda), LayerState::Kda(kst)) =
                            (&lw.attn, &mut slot_states[slot_id][li])
                        {
                            check(
                                unsafe {
                                    breadgin_kernels::breadgin_causal_conv1d_silu_qkv_spec_d_bf16(
                                        st.scratch.qkv_fused.as_ptr(),
                                        kda.q_conv1d.as_ptr(),
                                        kda.k_conv1d.as_ptr(),
                                        kda.v_conv1d.as_ptr(),
                                        kst.conv_q.as_mut_ptr(),
                                        kst.conv_k.as_mut_ptr(),
                                        kst.conv_v.as_mut_ptr(),
                                        kst.conv_hist_q.as_mut_ptr(),
                                        kst.conv_hist_k.as_mut_ptr(),
                                        kst.conv_hist_v.as_mut_ptr(),
                                        d_prev,
                                        st.scratch.qkv_d.as_mut_ptr(),
                                        st.scratch.qkv_e.as_mut_ptr(),
                                        st.scratch.qkv_f.as_mut_ptr(),
                                        0,
                                        qkv_i,
                                        ksz,
                                    )
                                },
                                "flush_cqkv",
                            )?;
                            check(
                                unsafe {
                                    breadgin_kernels::breadgin_kda_recurrent_spec_d(
                                        kst.pend_q.as_ptr(),
                                        kst.pend_k.as_ptr(),
                                        kst.pend_v.as_ptr(),
                                        kst.pend_g.as_f32_ptr(),
                                        kst.pend_beta.as_f32_ptr(),
                                        d_prev,
                                        st.scratch.qkv_d.as_ptr(),
                                        st.scratch.qkv_e.as_ptr(),
                                        st.scratch.qkv_f.as_ptr(),
                                        st.scratch.g_f32.as_f32_ptr(),
                                        st.scratch.beta_f32.as_f32_ptr(),
                                        0,
                                        kst.recurrent.as_f32_mut_ptr(),
                                        st.scratch.qkv_c.as_mut_ptr(),
                                        h_i,
                                        hd_i,
                                    )
                                },
                                "flush_kda_rec",
                            )?;
                        }
                    }
                    st.stream.sync()
                })();
                if is_last {
                    if let Some(tx) = ack {
                        let _ = tx.send(res);
                    }
                } else if let Some(ref ntx) = next_ctrl_tx {
                    if res.is_err() {
                        if let Some(tx) = ack {
                            let _ = tx.send(res);
                        }
                    } else {
                        let _ = ntx.send(StageMsg::FlushPendingKda {
                            slot_id,
                            seq_len,
                            pending_accept,
                            ack,
                        });
                    }
                }
            }
            StageMsg::DFlash2IngestAndDraft {
                slot_id,
                accept_len,
                next_anchor,
                reply,
            } => {
                telemetry.stages[stage_idx].phase.store(4, Ordering::Relaxed);
                telemetry.dflash2_last_active_ms.store(now_epoch_ms(), Ordering::Relaxed);
                let res = (|| -> Result<Vec<i32>, String> {
                    let df = dflash2.as_ref().ok_or("DFlash2 not loaded")?;
                    let dfc = slot_df_caches[slot_id]
                        .as_mut()
                        .ok_or("DFlash2 cache missing")?;
                    st.stream.activate()?;
                    if accept_len > 0 {
                        df.pack_and_ingest_context_kv(&st.stream, &st.cublas, dfc, accept_len)?;
                    }
                    if let Some(anchor) = next_anchor {
                        df.draft_block(
                            &st.stream,
                            &st.cublas,
                            st.lm_head.as_ref().unwrap(),
                            dfc,
                            anchor,
                        )
                    } else {
                        st.stream.sync()?;
                        Ok(Vec::new())
                    }
                })();
                let _ = reply.send(res);
            }
            StageMsg::MtpBeginAndDraft {
                slot_id,
                prompt_ids,
                prime_row,
                anchor,
                k,
                sample_params,
                reply,
            } => {
                let res = (|| -> Result<Vec<i32>, String> {
                    let m = mtp.as_ref().ok_or("MTP drafter not loaded")?;
                    let slot = slot_mtp_states.get_mut(slot_id).ok_or("MTP slot state missing")?;
                    st.stream.activate()?;
                    m.reset_slot(slot)?;
                    m.ingest_tokens(slot, &prompt_ids)?;
                    m.prime_stream(slot, &st.scratch.streams_a, prime_row, 1)?;
                    st.stream.sync()?;
                    // Snapshot the post-begin state (pre-draft) so the FIRST
                    // fused verify can roll back the uncommitted draft ingests.
                    let snap = m.snapshot_state(slot)?;
                    let drafts = if let Some(sp) = sample_params {
                        m.draft_k_sampled(
                            slot,
                            anchor,
                            k,
                            sp.temp,
                            sp.min_p,
                            sp.top_k,
                            sp.top_p,
                            &sp.seeds[..k],
                        )?
                    } else {
                        m.draft_k(slot, anchor, k)?
                    };
                    slot.snap = Some(snap);
                    Ok(drafts)
                })();
                let _ = reply.send(res);
            }
            StageMsg::Forward { job, in_ping } => {
                let t_stage = std::time::Instant::now();
                let phase_code = if job.s > 8 { 1 } else { 2 };
                telemetry.stages[stage_idx].phase.store(phase_code, Ordering::Relaxed);
                telemetry.stages[stage_idx].last_batch_s.store(job.s, Ordering::Relaxed);
                telemetry.stages[stage_idx].last_active_ms.store(now_epoch_ms(), Ordering::Relaxed);
                let job_s_u64 = job.s as u64;
                let stream_bytes = job.s * tc.hc_mult * tc.hidden_size * 2;
                let res = (|| -> Result<Option<ForwardReply>, String> {
                    st.stream.activate()?;

                    // Doorbell bookkeeping: a non-doorbell job (prefill, sampling,
                    // bridge) stages its own tokens, so the self-feed flag must
                    // reset. GLM has no slot doorbells (empty vec -> no-op).
                    if job.doorbell.is_none() {
                        if let Some(d) = slot_doorbells.get(job.slot_id) {
                            d.self_fed.store(false, Ordering::Release);
                        }
                    }

                    // 1. Wait on GPU peer event -> async D2D copy from recv_bufs -> record recv_done_ev -> release ping (ZERO host sync!)
                    if !is_first {
                        if let Some(ref pevs) = prev_peer_ready_ev {
                            pevs[in_ping].wait_on(&st.stream)?;
                        }
                        let rb = &recv_bufs.as_ref().unwrap()[in_ping];
                        check(
                            unsafe {
                                breadgin_kernels::breadgin_memcpy_d2d_async(
                                    st.scratch.streams_a.as_mut_ptr(),
                                    rb.as_ptr(),
                                    stream_bytes,
                                )
                            },
                            "pipe_recv_d2d",
                        )?;
                        if let Some(ref revs) = prev_recv_done_ev {
                            revs[in_ping].record(&st.stream)?;
                        }
                        if let Some(ref ptx) = prev_free_tx {
                            let _ = ptx[in_ping].send(());
                        }
                    } else if job.s <= 8 {
                        // Doorbell self-feed (qwen4 DP1): the previous pass's
                        // doorbell kernel already wrote the next input token into
                        // d_tokens[0] — skip the per-job token write entirely.
                        let db_self = job.doorbell == Some(1)
                            && slot_doorbells
                                .get(job.slot_id)
                                .map_or(false, |d| d.self_fed.load(Ordering::Acquire));
                        if !db_self {
                            let mut v = [0i32; 8];
                            for (idx, &t) in job.tokens.iter().take(8).enumerate() {
                                v[idx] = t;
                            }
                            check(
                                unsafe {
                                    breadgin_kernels::breadgin_write_i32_8(
                                        st.d_tokens.as_ref().unwrap().as_i32_mut_ptr(),
                                        job.s as i32,
                                        v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7],
                                    )
                                },
                                "pipe_write_tokens",
                            )?;
                        }
                    } else {
                        let tok_bytes = unsafe {
                            std::slice::from_raw_parts(job.tokens.as_ptr() as *const u8, job.s * 4)
                        };
                        st.d_tokens.as_ref().unwrap().copy_from_host_async(tok_bytes)?;
                    }

                    // 2. Upload [past_len, pending_accept] by-value on stream (ZERO pageable H2D sync!)
                    let prev_acc = if job.speculative_mode {
                        job.pending_accept as i32
                    } else {
                        0
                    };
                    check(
                        unsafe {
                            breadgin_kernels::breadgin_write_i32_2(
                                st.scratch.d_step_params.as_i32_mut_ptr(),
                                job.past_len as i32,
                                prev_acc,
                            )
                        },
                        "pipe_write_params",
                    )?;

                    // Qwen4 per-job host staging (the engine-path equivalent
                    // lives in forward_chunk_pipeline). Speculative verify
                    // passes leave the PLE host mirror at the committed prefix
                    // (deferred commit): the accepted prefix is folded at
                    // acceptance time in the Argmax reply path below; non-spec
                    // jobs commit eagerly here.
                    if st.family_id == "qwen4" {
                        let sid0 = job.slot_id;
                        if let Some(q4) = st.scratch.qwen4.as_ref() {
                            let has_ple = st.layers.iter().any(|l| l.qwen4_ple.is_some());
                            if has_ple {
                                let n_layers = st.layers.len();
                                if let LayerState::Qwen4Ple(p) = &mut slot_states[sid0][n_layers] {
                                    let eos = tc.eos_token_id.first().copied().unwrap_or(0);
                                    let (staging, _) = crate::qwen4_forward::build_ple_token_staging(
                                        &job.tokens,
                                        job.past_len,
                                        &p.prev_host,
                                        p.toks_since_eos,
                                        eos,
                                    );
                                    if staging.len() <= 24 {
                                        check(
                                            unsafe {
                                                breadgin_kernels::breadgin_write_ple_toks_small(
                                                    q4.ple_toks.as_i32_mut_ptr(),
                                                    staging.len() as i32,
                                                    staging.as_ptr(),
                                                )
                                            },
                                            "pipe_write_ple_toks_small",
                                        )?;
                                    } else {
                                        let sb: &[u8] = unsafe {
                                            std::slice::from_raw_parts(staging.as_ptr() as *const u8, staging.len() * 4)
                                        };
                                        q4.ple_toks.copy_from_host_async(sb)?;
                                    }
                                    if !job.speculative_mode {
                                        crate::qwen4_forward::update_ple_host(p, &job.tokens, eos);
                                    }
                                }
                            }
                            // Zero-sync on-GPU QSA RoPE table computation (replaces pageable host Vec H2D copy
                            // that stalled host threads across all PP2/PP4 stages on every decode token!).
                            check(
                                unsafe {
                                    breadgin_kernels::breadgin_qsa_rope_tables_gpu(
                                        st.scratch.d_step_params.as_i32_ptr(),
                                        q4.qsa_cos.as_f32_mut_ptr(),
                                        q4.qsa_sin.as_f32_mut_ptr(),
                                        job.s as i32,
                                        st.qwen4_rope_theta,
                                    )
                                },
                                "pipe_qsa_rope_gpu",
                            )?;
                        }
                    }

                    let include_head_argmax = match job.head_mode {
                        HeadMode::Argmax(n) | HeadMode::SampleGpu(n, _) => Some(n),
                        _ => None,
                    };

                    // BREADGIN_DECODE_PROFILE=2/3 records CUDA events inside the stage
                    // body — event-record nodes must never be captured into the
                    // replayed graph ("operation not permitted when stream is
                    // capturing"), so profiling forces eager, mirroring the
                    // forward_chunk guards in model.rs. BREADGIN_NO_GRAPH likewise.
                    let dprof_level = std::env::var("BREADGIN_DECODE_PROFILE")
                        .ok()
                        .and_then(|v| v.parse::<u32>().ok())
                        .unwrap_or(0);
                    let no_graph = std::env::var("BREADGIN_NO_GRAPH").is_ok();
                    let use_graph_s1 = !job.speculative_mode
                        && !job.capture_aux
                        && job.visual_buf.is_none()
                        && job.s == 1
                        && include_head_argmax == Some(1)
                        && !no_graph
                        && dprof_level < 2;
                    let use_graph_s1_body = !job.speculative_mode
                        && !job.capture_aux
                        && job.visual_buf.is_none()
                        && job.s == 1
                        && matches!(job.head_mode, HeadMode::FullLogitsLast)
                        && !no_graph
                        && dprof_level < 2;
                    let spec_slot = if job.speculative_mode
                        && job.capture_aux
                        && job.visual_buf.is_none()
                        && include_head_argmax == Some(job.s)
                    {
                        // Slot arrays are [..; 3] and forward_chunk_pipeline only captures graphs for
                        // s in {4, 6, 8} — a drafter emitting 5/7-token verify batches must not map to
                        // an out-of-range slot index.
                        if matches!(job.s, 4 | 6 | 8) {
                            Some(job.s - 4)
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    let mtp_slot = if job.speculative_mode
                        && !job.capture_aux
                        && job.visual_buf.is_none()
                        && include_head_argmax == Some(job.s)
                        && st.family_id == "qwen4"
                        && (2..=4).contains(&job.s)
                        && !no_graph
                        && dprof_level < 2
                    {
                        Some(job.s - 2)
                    } else {
                        None
                    };

                    // 3. Lazy per-slot CUDA Graph capture (after 1 eager warmup!)
                    let sid = job.slot_id;
                    if use_graph_s1 && slot_warmed_s1[sid] && slot_graphs_s1[sid].is_none() {
                        st.stream.sync()?;
                        let g = capture_graph(&st.stream, || {
                            BreadginEngine::run_stage_body_raw(
                                &st,
                                is_first,
                                is_last,
                                &tc,
                                tap_layers.as_deref(),
                                &mut slot_states[sid],
                                1,
                                false,
                                false,
                                Some(1),
                                0,
                                Phase::Decode,
                                None,
                                None,
                            )
                        })?;
                        slot_graphs_s1[sid] = Some(g);
                    }
                    if use_graph_s1_body
                        && slot_warmed_s1_body[sid]
                        && slot_graphs_s1_body[sid].is_none()
                    {
                        st.stream.sync()?;
                        let g = capture_graph(&st.stream, || {
                            BreadginEngine::run_stage_body_raw(
                                &st,
                                is_first,
                                is_last,
                                &tc,
                                tap_layers.as_deref(),
                                &mut slot_states[sid],
                                1,
                                false,
                                false,
                                None,
                                0,
                                Phase::Decode,
                                None,
                                None,
                            )
                        })?;
                        slot_graphs_s1_body[sid] = Some(g);
                    }
                    if let Some(si) = spec_slot {
                        if slot_warmed_spec[sid][si] && slot_graphs_spec[sid][si].is_none() {
                            st.stream.sync()?;
                            let g = capture_graph(&st.stream, || {
                                BreadginEngine::run_stage_body_raw(
                                    &st,
                                    is_first,
                                    is_last,
                                    &tc,
                                    tap_layers.as_deref(),
                                    &mut slot_states[sid],
                                    job.s,
                                    true,
                                    true,
                                    Some(job.s),
                                    0,
                                    Phase::Decode,
                                    None,
                                    None,
                                )
                            })?;
                            slot_graphs_spec[sid][si] = Some(g);
                        }
                    }
                    if let Some(mi) = mtp_slot {
                        if slot_warmed_mtp[sid][mi] && slot_graphs_mtp[sid][mi].is_none() {
                            st.stream.sync()?;
                            let g = capture_graph(&st.stream, || {
                                BreadginEngine::run_stage_body_raw(
                                    &st,
                                    is_first,
                                    is_last,
                                    &tc,
                                    tap_layers.as_deref(),
                                    &mut slot_states[sid],
                                    job.s,
                                    true,
                                    false,
                                    Some(job.s),
                                    0,
                                    Phase::Decode,
                                    None,
                                    None,
                                )
                            })?;
                            slot_graphs_mtp[sid][mi] = Some(g);
                        }
                    }

                    // 4. Launch graph or eager body
                    let vis_arg = job
                        .visual_buf
                        .as_deref()
                        .map(|b| (b, job.visual_splices.as_slice()));
                    if use_graph_s1 && slot_graphs_s1[sid].is_some() {
                        slot_graphs_s1[sid].as_ref().unwrap().launch(&st.stream)?;
                    } else if use_graph_s1_body && slot_graphs_s1_body[sid].is_some() {
                        slot_graphs_s1_body[sid].as_ref().unwrap().launch(&st.stream)?;
                    } else if let Some(si) =
                        spec_slot.filter(|&si| slot_graphs_spec[sid][si].is_some())
                    {
                        slot_graphs_spec[sid][si]
                            .as_ref()
                            .unwrap()
                            .launch(&st.stream)?;
                    } else if let Some(mi) =
                        mtp_slot.filter(|&mi| slot_graphs_mtp[sid][mi].is_some())
                    {
                        slot_graphs_mtp[sid][mi]
                            .as_ref()
                            .unwrap()
                            .launch(&st.stream)?;
                    } else {
                        BreadginEngine::run_stage_body_raw(
                            &st,
                            is_first,
                            is_last,
                            &tc,
                            tap_layers.as_deref(),
                            &mut slot_states[sid],
                            job.s,
                            job.speculative_mode,
                            job.capture_aux,
                            include_head_argmax,
                            0,
                            if job.s > 8 { Phase::Prefill } else { Phase::Decode },
                            vis_arg,
                            None,
                        )?;
                    }

                    if use_graph_s1 {
                        slot_warmed_s1[sid] = true;
                    }
                    if use_graph_s1_body {
                        slot_warmed_s1_body[sid] = true;
                    }
                    if let Some(si) = spec_slot {
                        slot_warmed_spec[sid][si] = true;
                    }
                    if let Some(mi) = mtp_slot {
                        slot_warmed_mtp[sid][mi] = true;
                    }

                    // 5. Stage 3 handles local aux tap copy + prefill DFlash2 KV ingest + reply;
                    //    Stages 0..2 stage outputs via fast D2D (25 us) to dedicated PCIe transfer thread!
                    let tap_bytes = job.s * tc.hidden_size * 2;
                    if is_last {
                        if job.capture_aux {
                            for (local_slot, tgt) in aux_targets[sid].iter().enumerate() {
                                check(
                                    unsafe {
                                        breadgin_kernels::breadgin_memcpy_d2d_async(
                                            tgt.dst_ptr as *mut c_void,
                                            st.scratch.aux_slots[local_slot].as_ptr(),
                                            tap_bytes,
                                        )
                                    },
                                    "pipe_aux_d2d",
                                )?;
                            }
                        }
                        if let (Some(ref df), Some(ref mut dfc)) =
                            (&dflash2, &mut slot_df_caches[sid])
                        {
                            if job.ingest_aux_prefill {
                                df.pack_and_ingest_context_kv(&st.stream, &st.cublas, dfc, job.s)?;
                            } else if job.advance_df_ctx_only {
                                dfc.ctx_len += job.s;
                            }
                        }
                        let rep = match job.head_mode {
                            HeadMode::None => {
                                st.stream.sync()?;
                                ForwardReply::Ack
                            }
                            HeadMode::Argmax(n) => {
                                // Doorbell readout (qwen4 DP1) or legacy D2H+sync.
                                let ids: Vec<i32> = if let Some(rows) = job.doorbell {
                                    let db = slot_doorbells
                                        .get(job.slot_id)
                                        .ok_or("doorbell job without slot doorbell")?;
                                    let expected = db.execs.fetch_add(1, Ordering::AcqRel) + 1;
                                    let d_argmax = st.d_argmax_ids.as_ref().unwrap();
                                    if rows == 1 {
                                        let d_toks = st.d_tokens.as_ref().unwrap();
                                        check(
                                            unsafe {
                                                breadgin_kernels::breadgin_doorbell_write(
                                                    d_argmax.as_ptr(),
                                                    d_toks.as_i32_mut_ptr() as *mut c_void,
                                                    tc.eos_token_id.first().copied().unwrap_or(0),
                                                    db.d_ctr.as_mut_ptr(),
                                                    db.host.as_mut_ptr(),
                                                )
                                            },
                                            "pipe_doorbell_write",
                                        )?;
                                        db.self_fed.store(true, Ordering::Release);
                                        // Sync-free reply: the host spins on the slot
                                        // doorbell (zero-copy) instead of this worker
                                        // blocking in cudaStreamSynchronize. The next
                                        // job for this slot can be staged + launched
                                        // while the GPU finishes (stream-ordered).
                                        return Ok(Some(ForwardReply::DoorbellSeq(expected)));
                                    } else {
                                        check(
                                            unsafe {
                                                breadgin_kernels::breadgin_doorbell_write_b(
                                                    d_argmax.as_ptr(),
                                                    rows as i32,
                                                    db.d_ctr.as_mut_ptr(),
                                                    db.host.as_mut_ptr(),
                                                )
                                            },
                                            "pipe_doorbell_write_b",
                                        )?;
                                        // The fused drafter realign below needs the
                                        // argmax rows NOW — the worker spins on the
                                        // doorbell itself (replaces copy_to_host +
                                        // stream.sync; wakes when the verify graph's
                                        // doorbell kernel publishes the rows).
                                        db.host.spin_until(expected)?;
                                        db.host.tokens(rows)
                                    }
                                } else {
                                    let mut ids = vec![0i32; n];
                                    let b = unsafe {
                                        std::slice::from_raw_parts_mut(
                                            ids.as_mut_ptr() as *mut u8,
                                            n * 4,
                                        )
                                    };
                                    st.d_argmax_ids.as_ref().unwrap().copy_to_host_async(b)?;
                                    st.stream.sync()?;
                                    ids
                                };
                                // Fused GPU-3 Verify + Drafter Ingest + Draft (eliminates 1 CPU round-trip & queue wait!)
                                if let Some(ref ver_drafts) = job.spec_verify_drafts {
                                    let k_ver = ver_drafts.len();
                                    let mut acc = 0usize;
                                    let mut anchor = ids[0];
                                    for i in 0..k_ver {
                                        if ids[i] == ver_drafts[i] {
                                            anchor = ver_drafts[i];
                                            acc += 1;
                                        } else {
                                            anchor = ids[i];
                                            break;
                                        }
                                    }
                                    if acc == k_ver && k_ver < ids.len() {
                                        anchor = ids[k_ver];
                                    }
                                    let accept_len = acc + 1;
                                    // Qwen4 deferred commit: fold the PLE host
                                    // mirror over the accepted prefix only (host
                                    // state; the device sequential states commit
                                    // lazily via pending_accept on the next pass
                                    // or a FlushPendingKda). Same discipline as
                                    // step_dflash2_greedy's commit.
                                    if st.family_id == "qwen4" {
                                        if let Some(LayerState::Qwen4Ple(p)) =
                                            slot_states[sid].get_mut(st.layers.len())
                                        {
                                            let eos =
                                                tc.eos_token_id.first().copied().unwrap_or(0);
                                            crate::qwen4_forward::update_ple_host(
                                                p,
                                                &job.tokens[..accept_len],
                                                eos,
                                            );
                                        }
                                    }
                                    let next_drafts = if let (Some(ref m), Some(mslot)) =
                                        (mtp.as_ref(), slot_mtp_states.get_mut(sid))
                                    {
                                        // qwen4 MTP: realign the drafter state to the
                                        // committed prefix using the verify pass's
                                        // pre-mixer streams (streams_a[row] = target
                                        // hidden that predicted row's successor), then
                                        // draft the next K tokens. The pre-draft QSA
                                        // snapshot (slot.snap) enables K>=2 rollback.
                                        (|| -> Result<Vec<i32>, String> {
                                            let snap = mslot
                                                .snap
                                                .take()
                                                .ok_or("MTP slot snapshot missing")?;
                                            if acc == k_ver {
                                                // Full accept: anchor+drafts already
                                                // ingested (all committed except the
                                                // bonus); prime the next stream from row
                                                // k_ver (the hidden that predicted the
                                                // bonus anchor).
                                                m.prime_stream(
                                                    mslot,
                                                    &st.scratch.streams_a,
                                                    k_ver,
                                                    1,
                                                )?;
                                            } else {
                                                // Partial/reject: roll back the
                                                // uncommitted draft ingests, replay the
                                                // accepted drafts with TARGET streams,
                                                // prime row acc for the corrected token.
                                                m.restore_state(mslot, &snap)?;
                                                let mut off = 0usize;
                                                while off < acc {
                                                    let n = (acc - off).min(2);
                                                    m.prime_stream(
                                                        mslot,
                                                        &st.scratch.streams_a,
                                                        off,
                                                        n,
                                                    )?;
                                                    m.ingest_tokens(
                                                        mslot,
                                                        &ver_drafts[off..off + n],
                                                    )?;
                                                    off += n;
                                                }
                                                m.prime_stream(mslot, &st.scratch.streams_a, acc, 1)?;
                                            }
                                            let new_snap = m.snapshot_state(mslot)?;
                                            let nd = m.draft_k(mslot, anchor, k_ver)?;
                                            mslot.snap = Some(new_snap);
                                            Ok(nd)
                                        })()?
                                    } else if let (Some(ref df), Some(ref mut dfc)) =
                                        (&dflash2, slot_df_caches[sid].as_mut())
                                    {
                                        if job.aux_seq > 0 {
                                            for st_i in 0..stage_idx.min(3) {
                                                while aux_ready_seq[sid][st_i].load(Ordering::Acquire) < job.aux_seq {
                                                    std::hint::spin_loop();
                                                }
                                            }
                                        }
                                        // Both full and partial acceptance ingest the
                                        // FIRST accept_len aux rows (row-exact: the
                                        // verify pass captured rows 0..b-1) and re-draft
                                        // from the new anchor — no repair re-run.
                                        df.pack_and_ingest_context_kv(&st.stream, &st.cublas, dfc, accept_len)?;
                                        df.draft_block(
                                            &st.stream,
                                            &st.cublas,
                                            st.lm_head.as_ref().unwrap(),
                                            dfc,
                                            anchor,
                                        )?
                                    } else {
                                        return Err(
                                            "spec verify drafts but no drafter loaded".to_string(),
                                        );
                                    };
                                    ForwardReply::SpecVerifyAndDraft {
                                        target_preds: ids,
                                        next_drafts,
                                    }
                                } else {
                                    ForwardReply::Argmax(ids)
                                }
                            }
                            HeadMode::SampleGpu(n, sp) => {
                                let d_logits = st.d_logits.as_ref().ok_or("d_logits missing")?;
                                let d_scratch = d_gpu_sample_scratch
                                    .as_ref()
                                    .ok_or("gpu sample scratch missing")?;
                                let d_seeds = d_gpu_sample_seeds
                                    .as_ref()
                                    .ok_or("gpu sample seeds missing")?;
                                let d_out = d_gpu_sample_out
                                    .as_ref()
                                    .ok_or("gpu sample out missing")?;
                                let d_acc = d_gpu_sample_acc
                                    .as_ref()
                                    .ok_or("gpu sample acc missing")?;
                                let seed_bytes = unsafe {
                                    std::slice::from_raw_parts(
                                        sp.seeds.as_ptr() as *const u8,
                                        n * 8,
                                    )
                                };
                                d_seeds.copy_from_host_async(seed_bytes)?;

                                if let Some(ref ver_drafts) = job.spec_verify_drafts {
                                    let k_ver = ver_drafts.len();
                                    let (m, mslot) = match (mtp.as_ref(), slot_mtp_states.get_mut(sid)) {
                                        (Some(m), Some(ms)) => (m, ms),
                                        _ => return Err("stochastic spec verify requires MTP drafter".to_string()),
                                    };
                                    check(
                                        unsafe {
                                            breadgin_kernels::nemochonk_spec_reject_sample_f32_dev(
                                                d_logits.as_f32_ptr(),
                                                mslot.d_draft_logits.as_f32_ptr(),
                                                mslot.d_draft_ids.as_i32_ptr(),
                                                mslot.d_draft_q_meta.as_f32_ptr(),
                                                mslot.d_draft_q_tid.as_i32_ptr(),
                                                d_scratch.as_mut_ptr(),
                                                n as i32,
                                                k_ver as i32,
                                                tc.vocab_size as i32,
                                                sp.temp,
                                                sp.min_p,
                                                sp.top_k,
                                                sp.top_p,
                                                d_seeds.as_ptr() as *const u64,
                                                d_out.as_i32_mut_ptr(),
                                                d_acc.as_i32_mut_ptr(),
                                            )
                                        },
                                        "q4_spec_reject_sample_gpu",
                                    )?;
                                    let mut out_toks = vec![0i32; n];
                                    let mut acc_flags = vec![0i32; k_ver];
                                    let out_b = unsafe {
                                        std::slice::from_raw_parts_mut(
                                            out_toks.as_mut_ptr() as *mut u8,
                                            n * 4,
                                        )
                                    };
                                    let acc_b = unsafe {
                                        std::slice::from_raw_parts_mut(
                                            acc_flags.as_mut_ptr() as *mut u8,
                                            k_ver * 4,
                                        )
                                    };
                                    d_out.copy_to_host_async(out_b)?;
                                    d_acc.copy_to_host_async(acc_b)?;
                                    st.stream.sync()?;

                                    let mut acc = 0usize;
                                    while acc < k_ver && acc_flags[acc] != 0 {
                                        acc += 1;
                                    }
                                    let anchor = out_toks[acc];
                                    let accept_len = acc + 1;
                                    if st.family_id == "qwen4" {
                                        if let Some(LayerState::Qwen4Ple(p)) =
                                            slot_states[sid].get_mut(st.layers.len())
                                        {
                                            let eos = tc.eos_token_id.first().copied().unwrap_or(0);
                                            crate::qwen4_forward::update_ple_host(
                                                p,
                                                &job.tokens[..accept_len],
                                                eos,
                                            );
                                        }
                                    }
                                    let snap = mslot
                                        .snap
                                        .take()
                                        .ok_or("MTP slot snapshot missing")?;
                                    if acc == k_ver {
                                        m.prime_stream(mslot, &st.scratch.streams_a, k_ver, 1)?;
                                    } else {
                                        m.restore_state(mslot, &snap)?;
                                        let mut off = 0usize;
                                        while off < acc {
                                            let cnt = (acc - off).min(2);
                                            m.prime_stream(mslot, &st.scratch.streams_a, off, cnt)?;
                                            m.ingest_tokens(mslot, &ver_drafts[off..off + cnt])?;
                                            off += cnt;
                                        }
                                        m.prime_stream(mslot, &st.scratch.streams_a, acc, 1)?;
                                    }
                                    let new_snap = m.snapshot_state(mslot)?;
                                    let mut next_seeds = [0u64; 8];
                                    for i in 0..k_ver {
                                        next_seeds[i] = sp.seeds[i]
                                            .wrapping_add((i as u64 + 1).wrapping_mul(0x9e3779b97f4a7c15))
                                            ^ 0xbf58476d1ce4e5b9;
                                    }
                                    let next_drafts = m.draft_k_sampled(
                                        mslot,
                                        anchor,
                                        k_ver,
                                        sp.temp,
                                        sp.min_p,
                                        sp.top_k,
                                        sp.top_p,
                                        &next_seeds[..k_ver],
                                    )?;
                                    mslot.snap = Some(new_snap);
                                    ForwardReply::SpecVerifyAndDraftStochastic {
                                        target_preds: out_toks,
                                        accepted_drafts: acc,
                                        next_drafts,
                                    }
                                } else {
                                    check(
                                        unsafe {
                                            breadgin_kernels::nemochonk_sample_batch_f32_dev(
                                                d_logits.as_f32_ptr(),
                                                d_scratch.as_mut_ptr(),
                                                n as i32,
                                                tc.vocab_size as i32,
                                                sp.temp,
                                                sp.min_p,
                                                sp.top_k,
                                                sp.top_p,
                                                d_seeds.as_ptr() as *const u64,
                                                d_out.as_i32_mut_ptr(),
                                                std::ptr::null_mut(),
                                                std::ptr::null_mut(),
                                            )
                                        },
                                        "q4_sample_batch_gpu",
                                    )?;
                                    let mut out_toks = vec![0i32; n];
                                    let out_b = unsafe {
                                        std::slice::from_raw_parts_mut(
                                            out_toks.as_mut_ptr() as *mut u8,
                                            n * 4,
                                        )
                                    };
                                    d_out.copy_to_host_async(out_b)?;
                                    st.stream.sync()?;
                                    ForwardReply::Argmax(out_toks)
                                }
                            }
                            HeadMode::FullLogitsLast => {
                                let last_tok_ptr = unsafe {
                                    (st.scratch.normed.as_ptr() as *const u8)
                                        .add((job.s - 1) * tc.hidden_size * 2)
                                        as *const c_void
                                };
                                let d_logits = st.d_logits.as_ref().unwrap();
                                check(
                                    unsafe {
                                        breadgin_kernels::breadgin_linear_bf16_to_f32(
                                            st.cublas.raw,
                                            last_tok_ptr,
                                            st.lm_head.as_ref().unwrap().as_ptr(),
                                            d_logits.as_f32_mut_ptr(),
                                            1,
                                            tc.vocab_size as i32,
                                            tc.hidden_size as i32,
                                        )
                                    },
                                    "pipe_lm_head",
                                )?;
                                let mut logits = vec![0.0f32; tc.vocab_size];
                                let lb = unsafe {
                                    std::slice::from_raw_parts_mut(
                                        logits.as_mut_ptr() as *mut u8,
                                        tc.vocab_size * 4,
                                    )
                                };
                                d_logits.copy_to_host_async(lb)?;
                                st.stream.sync()?;
                                ForwardReply::Logits(logits)
                            }
                        };
                        Ok(Some(rep))
                    } else {
                        // Upstream stage: async D2D copy into ping-pong send_bufs -> record send_ready_ev (ZERO host sync!)
                        if let Some(ref xl) = xfer_link {
                            let out_ping = out_seq & 1;
                            if xl.send_free_rx[out_ping].recv().is_err() {
                                return Err("xfer channel closed".to_string());
                            }
                            xl.xfer_done_ev[out_ping].wait_on(&st.stream)?;
                            check(
                                unsafe {
                                    breadgin_kernels::breadgin_memcpy_d2d_async(
                                        xl.send_bufs[out_ping].as_mut_ptr(),
                                        st.scratch.streams_a.as_ptr(),
                                        stream_bytes,
                                    )
                                },
                                "pipe_stage_send_d2d",
                            )?;
                            if job.capture_aux {
                                for (k, buf) in xl.aux_send_bufs[out_ping].iter().enumerate() {
                                    check(
                                        unsafe {
                                            breadgin_kernels::breadgin_memcpy_d2d_async(
                                                buf.as_mut_ptr(),
                                                st.scratch.aux_slots[k].as_ptr(),
                                                tap_bytes,
                                            )
                                        },
                                        "pipe_aux_send_d2d",
                                    )?;
                                }
                            }
                            xl.send_ready_ev[out_ping].record(&st.stream)?;
                        }
                        Ok(None)
                    }
                })();

                match res {
                    Ok(Some(rep)) => {
                        if let Some(tx) = job.reply {
                            let _ = tx.send(Ok(rep));
                        }
                    }
                    Ok(None) => {
                        if let Some(ref xl) = xfer_link {
                            let out_ping = out_seq & 1;
                            out_seq += 1;
                            let tap_bytes = job.s * tc.hidden_size * 2;
                            let _ = xl.tx.send(Some(XferJob {
                                payload: XferPayload::Single(job),
                                ping: out_ping,
                                stream_bytes,
                                tap_bytes,
                            }));
                        }
                    }
                    Err(e) => {
                        if let Some(tx) = job.reply {
                            let _ = tx.send(Err(e));
                        }
                    }
                }
                telemetry.stages[stage_idx].tokens_processed.fetch_add(job_s_u64, Ordering::Relaxed);
                telemetry.stages[stage_idx].steps.fetch_add(1, Ordering::Relaxed);
                telemetry.stages[stage_idx].last_step_us.store(t_stage.elapsed().as_micros() as u64, Ordering::Relaxed);
                telemetry.stages[stage_idx].last_active_ms.store(now_epoch_ms(), Ordering::Relaxed);
            }
            StageMsg::ForwardBatch { jobs, in_ping } => {
                let t_stage = std::time::Instant::now();
                let total_s: usize = jobs.iter().map(|j| j.s).sum();
                telemetry.stages[stage_idx].phase.store(2, Ordering::Relaxed);
                telemetry.stages[stage_idx].last_batch_s.store(total_s, Ordering::Relaxed);
                telemetry.stages[stage_idx].last_active_ms.store(now_epoch_ms(), Ordering::Relaxed);
                let stream_bytes = total_s * tc.hc_mult * tc.hidden_size * 2;
                let tap_bytes = total_s * tc.hidden_size * 2;
                let hidden_bytes = tc.hidden_size * 2;
                let slices: Vec<BatchSlice> = jobs.iter().map(|j| BatchSlice { slot_id: j.slot_id, s: j.s }).collect();

                let res = (|| -> Result<Option<Vec<i32>>, String> {
                    st.stream.activate()?;

                    if !is_first {
                        if let Some(ref pevs) = prev_peer_ready_ev {
                            pevs[in_ping].wait_on(&st.stream)?;
                        }
                        let rb = &recv_bufs.as_ref().unwrap()[in_ping];
                        check(
                            unsafe {
                                breadgin_kernels::breadgin_memcpy_d2d_async(
                                    st.scratch.streams_a.as_mut_ptr(),
                                    rb.as_ptr(),
                                    stream_bytes,
                                )
                            },
                            "pipe_batch_recv_d2d",
                        )?;
                        if let Some(ref revs) = prev_recv_done_ev {
                            revs[in_ping].record(&st.stream)?;
                        }
                        if let Some(ref ptx) = prev_free_tx {
                            let _ = ptx[in_ping].send(());
                        }
                    } else {
                        let mut v = [0i32; 8];
                        let mut idx = 0usize;
                        for j in &jobs {
                            for &t in &j.tokens {
                                if idx < 8 {
                                    v[idx] = t;
                                }
                                idx += 1;
                            }
                        }
                        check(
                            unsafe {
                                breadgin_kernels::breadgin_write_i32_8(
                                    st.d_tokens.as_ref().unwrap().as_i32_mut_ptr(),
                                    total_s as i32,
                                    v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7],
                                )
                            },
                            "pipe_batch_write_tokens",
                        )?;
                    }

                    // Upload [past_len_0, prev_acc_0, past_len_1, prev_acc_1] by-value on stream
                    let mut p = [0i32; 4];
                    for (bi, j) in jobs.iter().take(2).enumerate() {
                        p[bi * 2] = j.past_len as i32;
                        p[bi * 2 + 1] = j.pending_accept as i32;
                    }
                    check(
                        unsafe {
                            breadgin_kernels::breadgin_write_i32_4(
                                st.scratch.d_step_params.as_i32_mut_ptr(),
                                p[0], p[1], p[2], p[3],
                            )
                        },
                        "pipe_batch_write_params",
                    )?;

                    // Lazy per-pair CUDA Graph capture for 2-user ForwardBatch (eliminates ~5ms eager launch overhead!)
                    let batch_key = if slices.len() == 2 {
                        Some((slices[0].slot_id, slices[0].s, slices[1].slot_id, slices[1].s))
                    } else {
                        None
                    };
                    if let Some(bk) = batch_key {
                        if batch_warmed.contains(&bk) && !batch_graphs.contains_key(&bk) {
                            st.stream.sync()?;
                            let g = capture_graph(&st.stream, || {
                                BreadginEngine::run_stage_batch_body(
                                    &st,
                                    is_first,
                                    is_last,
                                    &tc,
                                    tap_layers.as_deref(),
                                    &mut slot_states,
                                    &slices,
                                    total_s,
                                    true,
                                )
                            })?;
                            batch_graphs.insert(bk, g);
                        }
                    }
                    if let Some(g) = batch_key.and_then(|bk| batch_graphs.get(&bk)) {
                        g.launch(&st.stream)?;
                    } else {
                        BreadginEngine::run_stage_batch_body(
                            &st,
                            is_first,
                            is_last,
                            &tc,
                            tap_layers.as_deref(),
                            &mut slot_states,
                            &slices,
                            total_s,
                            true,
                        )?;
                    }
                    if let Some(bk) = batch_key {
                        batch_warmed.insert(bk);
                    }

                    if is_last {
                        // Scatter local aux taps per user
                        let mut tok_off = 0usize;
                        for j in &jobs {
                            let u_bytes = j.s * hidden_bytes;
                            for (local_slot, tgt) in aux_targets[j.slot_id].iter().enumerate() {
                                let src = unsafe {
                                    (st.scratch.aux_slots[local_slot].as_ptr() as *const u8)
                                        .add(tok_off * hidden_bytes)
                                        as *const c_void
                                };
                                check(
                                    unsafe {
                                        breadgin_kernels::breadgin_memcpy_d2d_async(
                                            tgt.dst_ptr as *mut c_void,
                                            src,
                                            u_bytes,
                                        )
                                    },
                                    "pipe_batch_aux_d2d",
                                )?;
                            }
                            tok_off += j.s;
                        }
                        let mut ids = vec![0i32; total_s];
                        let b = unsafe {
                            std::slice::from_raw_parts_mut(ids.as_mut_ptr() as *mut u8, total_s * 4)
                        };
                        st.d_argmax_ids.as_ref().unwrap().copy_to_host_async(b)?;
                        st.stream.sync()?;
                        Ok(Some(ids))
                    } else {
                        if let Some(ref xl) = xfer_link {
                            let out_ping = out_seq & 1;
                            if xl.send_free_rx[out_ping].recv().is_err() {
                                return Err("xfer channel closed".to_string());
                            }
                            xl.xfer_done_ev[out_ping].wait_on(&st.stream)?;
                            check(
                                unsafe {
                                    breadgin_kernels::breadgin_memcpy_d2d_async(
                                        xl.send_bufs[out_ping].as_mut_ptr(),
                                        st.scratch.streams_a.as_ptr(),
                                        stream_bytes,
                                    )
                                },
                                "pipe_batch_send_d2d",
                            )?;
                            for (k, buf) in xl.aux_send_bufs[out_ping].iter().enumerate() {
                                check(
                                    unsafe {
                                        breadgin_kernels::breadgin_memcpy_d2d_async(
                                            buf.as_mut_ptr(),
                                            st.scratch.aux_slots[k].as_ptr(),
                                            tap_bytes,
                                        )
                                    },
                                    "pipe_batch_aux_send_d2d",
                                )?;
                            }
                            xl.send_ready_ev[out_ping].record(&st.stream)?;
                        }
                        Ok(None)
                    }
                })();

                match res {
                    Ok(Some(all_ids)) => {
                        let mut off = 0usize;
                        for j in jobs {
                            let slice = all_ids[off..off + j.s].to_vec();
                            off += j.s;
                            // Fused GPU-3 Verify + Drafter Ingest + Draft per user in ForwardBatch,
                            // replying to user 0 IMMEDIATELY before drafting user 1 (pipelining GPU 0 with GPU 3)!
                            let rep = if let Some(ref ver_drafts) = j.spec_verify_drafts {
                                let k_ver = ver_drafts.len();
                                let mut acc = 0usize;
                                let mut anchor = slice[0];
                                for i in 0..k_ver {
                                    if slice[i] == ver_drafts[i] {
                                        anchor = ver_drafts[i];
                                        acc += 1;
                                    } else {
                                        anchor = slice[i];
                                        break;
                                    }
                                }
                                if acc == k_ver && k_ver < slice.len() {
                                    anchor = slice[k_ver];
                                }
                                let accept_len = acc + 1;
                                // qwen4 deferred commit: fold the PLE host mirror
                                // over the accepted prefix (MTP arm; the DFlash2
                                // batch arm predates qwen4 batch verify and does not
                                // fold — the single-job verify path is the qwen4 one).
                                if st.family_id == "qwen4" {
                                    if let Some(LayerState::Qwen4Ple(p)) =
                                        slot_states[j.slot_id].get_mut(st.layers.len())
                                    {
                                        let eos = tc.eos_token_id.first().copied().unwrap_or(0);
                                        crate::qwen4_forward::update_ple_host(
                                            p,
                                            &j.tokens[..accept_len],
                                            eos,
                                        );
                                    }
                                }
                                let next_drafts = (|| -> Result<Vec<i32>, String> {
                                    if let (Some(ref m), Some(mslot)) =
                                        (mtp.as_ref(), slot_mtp_states.get_mut(j.slot_id))
                                    {
                                        // qwen4 MTP realign + draft (see the single-job
                                        // Forward handler for the full state discipline).
                                        let snap = mslot.snap.take().ok_or("MTP slot snapshot missing")?;
                                        if acc == k_ver {
                                            m.prime_stream(mslot, &st.scratch.streams_a, k_ver, 1)?;
                                        } else {
                                            m.restore_state(mslot, &snap)?;
                                            let mut off = 0usize;
                                            while off < acc {
                                                let n = (acc - off).min(2);
                                                m.prime_stream(mslot, &st.scratch.streams_a, off, n)?;
                                                m.ingest_tokens(mslot, &ver_drafts[off..off + n])?;
                                                off += n;
                                            }
                                            m.prime_stream(mslot, &st.scratch.streams_a, acc, 1)?;
                                        }
                                        let new_snap = m.snapshot_state(mslot)?;
                                        let nd = m.draft_k(mslot, anchor, k_ver)?;
                                        mslot.snap = Some(new_snap);
                                        Ok(nd)
                                    } else if let (Some(ref df), Some(ref mut dfc)) =
                                        (&dflash2, slot_df_caches[j.slot_id].as_mut())
                                    {
                                        if j.aux_seq > 0 {
                                            for st_i in 0..stage_idx.min(3) {
                                                while aux_ready_seq[j.slot_id][st_i].load(Ordering::Acquire) < j.aux_seq {
                                                    std::hint::spin_loop();
                                                }
                                            }
                                        }
                                        st.stream.activate()?;
                                        df.pack_and_ingest_context_kv(&st.stream, &st.cublas, dfc, accept_len)?;
                                        df.draft_block(
                                            &st.stream,
                                            &st.cublas,
                                            st.lm_head.as_ref().unwrap(),
                                            dfc,
                                            anchor,
                                        )
                                    } else {
                                        Err("spec verify drafts but no drafter loaded".to_string())
                                    }
                                })();
                                next_drafts.map(|nd| ForwardReply::SpecVerifyAndDraft {
                                    target_preds: slice,
                                    next_drafts: nd,
                                })
                            } else {
                                Ok(ForwardReply::Argmax(slice))
                            };
                            if let Some(tx) = j.reply {
                                let _ = tx.send(rep);
                            }
                        }
                    }
                    Ok(None) => {
                        if let Some(ref xl) = xfer_link {
                            let out_ping = out_seq & 1;
                            out_seq += 1;
                            let _ = xl.tx.send(Some(XferJob {
                                payload: XferPayload::Batch(jobs),
                                ping: out_ping,
                                stream_bytes,
                                tap_bytes,
                            }));
                        }
                    }
                    Err(e) => {
                        for j in jobs {
                            if let Some(tx) = j.reply {
                                let _ = tx.send(Err(e.clone()));
                            }
                        }
                    }
                }
                telemetry.stages[stage_idx].tokens_processed.fetch_add(total_s as u64, Ordering::Relaxed);
                telemetry.stages[stage_idx].steps.fetch_add(1, Ordering::Relaxed);
                telemetry.stages[stage_idx].last_step_us.store(t_stage.elapsed().as_micros() as u64, Ordering::Relaxed);
                telemetry.stages[stage_idx].last_active_ms.store(now_epoch_ms(), Ordering::Relaxed);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_slot_cache_state_matching_and_invalidation() {
        const IMG: i32 = 154854;
        let mut st = SlotCacheState::default();
        st.ckpt_tokens[1] = vec![1, 2, 3, 4];
        st.ckpt_has_dflash[1] = true;
        st.ckpt_tokens[0] = vec![1, 2, 3, 4, 5, 6, 7];
        st.ckpt_has_dflash[0] = true;
        st.live_tokens = vec![1, 2, 3, 4, 5, 6, 7, 8, 9];
        st.live_has_dflash = true;

        // 1. Live hit beats ckpt[0] and ckpt[1]
        assert_eq!(
            st.best_match(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10], true, IMG),
            PrefixMatch::Live(9)
        );
        // 2. Exact full-length prompt cannot match (must leave >=1 suffix token)
        assert_eq!(
            st.best_match(&[1, 2, 3, 4, 5, 6, 7, 8, 9], true, IMG),
            PrefixMatch::Ckpt(0, 7)
        );
        // 3. Thinking-stripped Turn 2 diverges after prompt_end -> hits ckpt[0]
        assert_eq!(
            st.best_match(&[1, 2, 3, 4, 5, 6, 7, 99, 100], true, IMG),
            PrefixMatch::Ckpt(0, 7)
        );
        // 4. New chat with same system+tools preamble -> hits ckpt[1]
        assert_eq!(
            st.best_match(&[1, 2, 3, 4, 55, 66], true, IMG),
            PrefixMatch::Ckpt(1, 4)
        );
        // 5. Image placeholder blocks matching at or past image token, while pure-text ckpt[1] before image still matches!
        assert_eq!(
            st.best_match(&[1, 2, 3, 4, 5, IMG, 7, 8, 9, 10], true, IMG),
            PrefixMatch::Ckpt(1, 4)
        );
        assert_eq!(
            st.best_match(&[1, 2, IMG, 4, 5, 6, 7, 8, 9, 10], true, IMG),
            PrefixMatch::None
        );
        // 6. DFlash2 mismatch guard: state built without DFlash2 is only reused when !want_dflash
        st.live_has_dflash = false;
        assert_eq!(
            st.best_match(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10], true, IMG),
            PrefixMatch::Ckpt(0, 7)
        );
        assert_eq!(
            st.best_match(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10], false, IMG),
            PrefixMatch::Live(9)
        );
        // 7. Invalidation above write_pos preserves ckpt[1] (len 4 <= 4) and clears ckpt[0] (len 7 > 4) + live
        st.invalidate_above(4);
        assert!(st.live_tokens.is_empty());
        assert!(st.ckpt_tokens[0].is_empty());
        assert_eq!(st.ckpt_tokens[1], vec![1, 2, 3, 4]);
    }

    #[test]
    fn test_thinking_loop_detector() {
        let non_loop: Vec<i32> = (0..400).collect();
        assert!(!has_thinking_loop(&non_loop));
        let mut looped: Vec<i32> = (0..300).collect();
        let phrase: Vec<i32> = (9000..9024).collect();
        looped.extend_from_slice(&phrase);
        looped.extend_from_slice(&phrase);
        looped.extend_from_slice(&phrase);
        assert!(has_thinking_loop(&looped));
    }
}
