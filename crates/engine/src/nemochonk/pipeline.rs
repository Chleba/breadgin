//! 4-GPU Pipeline-Parallel (PP4) serving engine & tokenizer for NemoChonk-Nano-95B.
//!
//! Uses the MoE-balanced `[20, 16, 16, 20]` slot split across GPUs 0..3 (7 MoE +
//! 2 DSA layers per GPU), pinned-host XferLinks (PCIe Gen2 x4, no P2P required),
//! native packed-MXFP4 routed experts, and BF16 Sparse-MQA KV cache (supports up
//! to full 1,048,576 context on day one).

use crate::model::{sample_token_with_params, SamplingParams};
use crate::nemochonk::config::{BlockFfnKind, BlockMixerKind, NemoChonkConfig};
use crate::nemochonk::jepa::{
    JepaDecodeTracker, JepaHead, JepaMode, JepaRuntime, JepaSlotTap, JepaSpanCollector, JepaStatus,
    SpiralDecision, NEMOCHONK_THINK_END_ID, NEMOCHONK_THINK_START_ID,
};
// Completion-labeling exposure for the online JEPA replay ring (defined in
// jepa_replay.rs, re-exported here + from crate::pipeline for the server).
pub use crate::nemochonk::jepa_replay::JepaCompletionLabel;
use crate::nemochonk::lora::{LoraAdapter, LoraStatus};
use crate::nemochonk::model::{
    run_block_forward_with_side, run_block_forward_batch2_spec_dev, run_block_forward_dev,
    run_block_forward_spec_dev, run_mtp_forward, ConsolidatedShards, NemoChonkStage,
    MTP_DEFAULT_DEPTH, MTP_MAX_DEPTH, MTP_MAX_VERIFY,
};
use crate::nemochonk::vision::{PreparedPixtralImage, PIXTRAL_IMG_TOKEN_ID};
use crate::nemochonk::weights::SlotPlan;
use crate::pipeline::{
    now_epoch_ms, GenerateOutput, LayerMeta, LiveTelemetry, PrefillReady, PrefixMatch, SlotLease,
    SlotMeta, SlotPool, StageStaticMeta,
};
use breadgin_kernels::*;
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

// ---------------------------------------------------------------------------
// Tekken v15 HF Tokenizer Wrapper (`tokenizer.json`)
// ---------------------------------------------------------------------------

pub const NEMOCHONK_BOS_ID: i32 = 1;
pub const NEMOCHONK_EOS_ID: i32 = 2;

pub struct NemoChonkTokenizer {
    inner: tokenizers::Tokenizer,
}

impl NemoChonkTokenizer {
    /// Load `tokenizer.json` from `model_dir/tokenizer.json`, falling back to
    /// `NEMOCHONK_TOKENIZER_PATH` env var or `metadata/nemochonk/tokenizer.json`.
    pub fn load(model_dir: &Path) -> Result<Self, String> {
        let mut candidates: Vec<PathBuf> = vec![model_dir.join("tokenizer.json")];
        if let Ok(env_p) = std::env::var("NEMOCHONK_TOKENIZER_PATH") {
            candidates.push(PathBuf::from(env_p));
        }
        candidates.push(PathBuf::from("metadata/nemochonk/tokenizer.json"));
        candidates.push(PathBuf::from(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../metadata/nemochonk/tokenizer.json"
        )));

        for p in &candidates {
            if p.exists() {
                let inner = tokenizers::Tokenizer::from_file(p)
                    .map_err(|e| format!("load NemoChonk tokenizer {}: {}", p.display(), e))?;
                return Ok(Self { inner });
            }
        }
        Err(format!(
            "NemoChonk tokenizer.json not found (searched: {:?}). Run tools/tekken_to_tokenizer.py.",
            candidates
        ))
    }

    pub fn encode(&self, text: &str) -> Result<Vec<i32>, String> {
        let enc = self
            .inner
            .encode(text, false)
            .map_err(|e| format!("nemochonk encode: {}", e))?;
        Ok(enc.get_ids().iter().map(|&id| id as i32).collect())
    }

    pub fn decode(&self, ids: &[i32]) -> Result<String, String> {
        let u32s: Vec<u32> = ids.iter().map(|&id| id as u32).collect();
        self.inner
            .decode(&u32s, false)
            .map_err(|e| format!("nemochonk decode: {}", e))
    }

    #[inline]
    pub fn is_eos(&self, id: i32) -> bool {
        id == NEMOCHONK_EOS_ID
    }
}

// ---------------------------------------------------------------------------
// Stage Worker Protocol & Pinned-Host Transfer Link
// ---------------------------------------------------------------------------

struct HostPinnedBuf {
    ptr: *mut std::ffi::c_void,
}

unsafe impl Send for HostPinnedBuf {}
unsafe impl Sync for HostPinnedBuf {}

impl HostPinnedBuf {
    fn alloc(bytes: usize) -> Result<Self, String> {
        let mut ptr: *mut std::ffi::c_void = std::ptr::null_mut();
        check(unsafe { breadgin_malloc_host(&mut ptr, bytes.max(16)) }, "malloc_host")?;
        Ok(Self { ptr })
    }
}

impl Drop for HostPinnedBuf {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                let _ = breadgin_free_host(self.ptr);
            }
            self.ptr = std::ptr::null_mut();
        }
    }
}

/// Double-buffered pinned host transfer link between adjacent pipeline stages.
/// Backpressure channels (`free_txs`/`free_rxs`) guarantee Stage `k` never overwrites
/// `bufs[buf_idx]` before Stage `k+1` finishes consuming it, while allowing all 4 GPUs
/// to execute different requests simultaneously in parallel!
struct XferLink {
    bufs: [HostPinnedBuf; 2],
    free_txs: [mpsc::SyncSender<()>; 2],
    free_rxs: [Mutex<mpsc::Receiver<()>>; 2],
}

impl XferLink {
    fn alloc(bytes: usize) -> Result<Self, String> {
        let (tx0, rx0) = mpsc::sync_channel(1);
        let (tx1, rx1) = mpsc::sync_channel(1);
        let _ = tx0.send(());
        let _ = tx1.send(());
        Ok(Self {
            bufs: [HostPinnedBuf::alloc(bytes)?, HostPinnedBuf::alloc(bytes)?],
            free_txs: [tx0, tx1],
            free_rxs: [Mutex::new(rx0), Mutex::new(rx1)],
        })
    }

    fn acquire_write(&self, buf_idx: usize) {
        let _ = self.free_rxs[buf_idx].lock().unwrap().recv();
    }

    fn release_read(&self, buf_idx: usize) {
        let _ = self.free_txs[buf_idx].try_send(());
    }
}

/// Quantized adaptive MTP draft depth (`K ∈ {3, 4}` -> `S ∈ {4, 5}`):
/// Empirically tuned for NemoChonk's 1-step `mtp_layers.0` head (which achieves ~3.38 tok/step
/// at K=3 while drifting past K=4). Keeping K ∈ {3, 4} also gives near-100% B=2 pairing hit rate
/// (`s_total = 8`, directly hitting WMMA Tensor Core MXFP4 + Tensor Core LM Head!).
#[inline]
fn choose_adaptive_k(ema_acc: f64, ema_rej: f64) -> usize {
    let p = (ema_acc + 2.5) / (ema_acc + ema_rej + 4.0);
    if p >= 0.86 {
        4
    } else {
        3
    }
}

#[derive(Clone, Copy)]
struct GpuSampleCfg {
    temperature: f32,
    min_p: f32,
    top_k: i32,
    top_p: f32,
    repetition_penalty: f32,
    recent: [i32; 64],
    recent_len: usize,
    seeds: [u64; MTP_MAX_VERIFY],
    /// True when MTP drafted stochastically (MtpSlotState holds d_draft_logits/q_meta on Stage 3)
    stochastic_reject: bool,
    draft_ids: [i32; MTP_MAX_DEPTH],
    /// Seed base for the next stochastic MTP draft step inside fused Stage-3 verify+draft
    next_draft_seed: u64,
}

#[inline]
fn next_rng_u64(state: &mut u64) -> u64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    z ^ (z >> 31)
}

fn make_gpu_sample_cfg(
    params: &SamplingParams,
    recent: &[i32],
    rng_state: &mut u64,
    s: usize,
    stochastic_reject: bool,
    draft_ids: [i32; MTP_MAX_DEPTH],
) -> GpuSampleCfg {
    let mut uniq = [0i32; 64];
    let mut n_uniq = 0usize;
    if (params.repetition_penalty - 1.0).abs() > 1e-4 {
        let start = recent.len().saturating_sub(64);
        for &tok in &recent[start..] {
            if !uniq[..n_uniq].contains(&tok) && n_uniq < 64 {
                uniq[n_uniq] = tok;
                n_uniq += 1;
            }
        }
    }
    let mut seeds = [0u64; MTP_MAX_VERIFY];
    for i in 0..s.min(MTP_MAX_VERIFY) {
        seeds[i] = next_rng_u64(rng_state);
    }
    let next_draft_seed = next_rng_u64(rng_state);
    let is_greedy = params.is_greedy();
    GpuSampleCfg {
        temperature: if is_greedy { 1e-5 } else { params.temperature.max(1e-5) },
        min_p: if is_greedy { 0.0 } else { params.min_p.clamp(0.0, 0.99) },
        top_k: if is_greedy { 1 } else { params.top_k as i32 },
        top_p: if is_greedy { 1.0 } else { params.top_p.clamp(0.01, 1.0) },
        repetition_penalty: params.repetition_penalty,
        recent: uniq,
        recent_len: n_uniq,
        seeds,
        stochastic_reject: stochastic_reject && !is_greedy,
        draft_ids,
        next_draft_seed,
    }
}

#[derive(Clone, Copy)]
struct FusedDraftPlan {
    verify_toks: [i32; MTP_MAX_VERIFY],
    s: usize, // k + 1 (4, 5, ...)
    ema_acc: f64,
    ema_rej: f64,
    max_emit: usize,
    eos_id: i32,
    seq_len_before: usize,
    max_seq: usize,
    /// Some(cfg) for GPU-sampled / stochastic rejection verification; None for exact greedy argmax
    sample_cfg: Option<GpuSampleCfg>,
}

struct PendingVerify {
    slot_id: usize,
    s: usize,
    tokens: [i32; MTP_MAX_VERIFY],
    past_len: usize,
    prev_accept: i32,
    fused: FusedDraftPlan,
    reply_tx: mpsc::SyncSender<Result<StepOutput, String>>,
}

enum StepOutput {
    Argmax(i32),
    Logits(Vec<f32>),
    VerifyArgmax([i32; MTP_MAX_VERIFY]),
    VerifyAndDraft {
        target_toks: [i32; MTP_MAX_VERIFY],
        accepted_count: usize,
        next_drafts: Option<[i32; MTP_MAX_DEPTH]>,
        next_k: usize,
    },
    VerifyLogits(Vec<f32>),
    Drafts([i32; MTP_MAX_DEPTH]),
    None,
}

/// Max consecutive decode steps allowed to bypass a waiting prefill chunk before
/// one prefill chunk is guaranteed a slot (prevents prefill starvation under heavy decode load).
const MAX_DECODES_BEFORE_PREFILL: usize = 4;
/// Global in-flight prefill chunks across the 4-stage pipeline when no decoders are active.
const PREFILL_INFLIGHT_IDLE: usize = 6;
/// Global in-flight prefill chunks when >= 1 decoder is active (keeps decode steps responsive
/// instead of queuing behind 6x512-token prefill chunks). Override via
/// `NEMOCHONK_PREFILL_INFLIGHT_WITH_DECODE`.
const DEFAULT_PREFILL_INFLIGHT_WITH_DECODE: usize = 2;
/// Prefill chunk size when >= 1 decoder is active (shrinks per-stage prefill bubble from ~135 ms
/// to ~35 ms while staying well inside WMMA MXFP4 Tensor Core S>=8 regime). Override via
/// `NEMOCHONK_PREFILL_CHUNK_WITH_DECODE`.
const DEFAULT_PREFILL_CHUNK_WITH_DECODE: usize = 128;

struct SchedState {
    active_decoders: usize,
    waiting_decode: usize,
    inflight_prefill: usize,
    decodes_since_prefill: usize,
}

/// Lockstep-safe decode-priority prefill scheduler shared across all slots in `NemoChonkPipeline`.
///
/// Never nests locks with `enqueue_mu`: callers acquire/release `PrefillScheduler` strictly
/// before or after `enqueue_mu`, and Stage 3 drops `PrefillPermit` automatically upon chunk
/// completion — making self-deadlock and lock-ordering deadlocks impossible.
struct PrefillScheduler {
    state: Mutex<SchedState>,
    cv: Condvar,
    inflight_with_decode: usize,
}

struct PrefillPermit {
    sched: Arc<PrefillScheduler>,
}

impl Drop for PrefillPermit {
    fn drop(&mut self) {
        let mut g = self.sched.state.lock().unwrap();
        g.inflight_prefill = g.inflight_prefill.saturating_sub(1);
        self.sched.cv.notify_all();
    }
}

struct DecoderGuard {
    sched: Arc<PrefillScheduler>,
}

impl Drop for DecoderGuard {
    fn drop(&mut self) {
        let mut g = self.sched.state.lock().unwrap();
        g.active_decoders = g.active_decoders.saturating_sub(1);
        self.sched.cv.notify_all();
    }
}

struct DecodeEnqueueGuard {
    sched: Arc<PrefillScheduler>,
}

impl Drop for DecodeEnqueueGuard {
    fn drop(&mut self) {
        let mut g = self.sched.state.lock().unwrap();
        g.waiting_decode = g.waiting_decode.saturating_sub(1);
        g.decodes_since_prefill = g.decodes_since_prefill.saturating_add(1);
        self.sched.cv.notify_all();
    }
}

impl PrefillScheduler {
    fn new(inflight_with_decode: usize) -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(SchedState {
                active_decoders: 0,
                waiting_decode: 0,
                inflight_prefill: 0,
                decodes_since_prefill: 0,
            }),
            cv: Condvar::new(),
            inflight_with_decode: inflight_with_decode.max(1),
        })
    }

    fn active_decoders(&self) -> usize {
        self.state.lock().unwrap().active_decoders
    }

    fn enter_decoder(self: &Arc<Self>) -> DecoderGuard {
        let mut g = self.state.lock().unwrap();
        g.active_decoders += 1;
        drop(g);
        DecoderGuard {
            sched: Arc::clone(self),
        }
    }

    fn begin_decode_enqueue(self: &Arc<Self>) -> DecodeEnqueueGuard {
        let mut g = self.state.lock().unwrap();
        g.waiting_decode += 1;
        drop(g);
        DecodeEnqueueGuard {
            sched: Arc::clone(self),
        }
    }

    /// Block until a global prefill chunk slot is available. Yields to waiting decoders
    /// (up to `MAX_DECODES_BEFORE_PREFILL` consecutive decode steps for fairness) and caps
    /// global in-flight prefill chunks to `inflight_with_decode` whenever any decoder is active.
    /// Returns `(permit, decoders_active_now)`.
    fn acquire_prefill_permit(self: &Arc<Self>) -> (PrefillPermit, bool) {
        let mut g = self.state.lock().unwrap();
        loop {
            let dec_active = g.active_decoders > 0;
            let cap = if dec_active {
                self.inflight_with_decode
            } else {
                PREFILL_INFLIGHT_IDLE
            };
            let yield_to_decode =
                g.waiting_decode > 0 && g.decodes_since_prefill < MAX_DECODES_BEFORE_PREFILL;
            if g.inflight_prefill < cap && !yield_to_decode {
                g.inflight_prefill += 1;
                g.decodes_since_prefill = 0;
                drop(g);
                return (
                    PrefillPermit {
                        sched: Arc::clone(self),
                    },
                    dec_active,
                );
            }
            g = self.cv.wait(g).unwrap();
        }
    }
}

enum StageMsg {
    RunChunk {
        slot_id: usize,
        buf_idx: usize,
        tokens: Option<Vec<i32>>,     // Some on stage 0 (and last stage for MTP prefill sync)
        img_idx: Option<Vec<i32>>,    // Stage 0 multimodal scatter indices (-1 for text, >=0 for image row)
        s: usize,
        past_len: usize,
        want_output: WantOutput,
        sync_mtp: bool,
        reply: Option<mpsc::SyncSender<Result<StepOutput, String>>>,
        next_ready: Option<mpsc::SyncSender<Result<(), String>>>,
        prev_ready: Option<mpsc::Receiver<Result<(), String>>>,
        prefill_permit: Option<PrefillPermit>, // Last stage only: released on chunk completion
    },
    EncodeImages {
        slot_id: usize,
        images: Vec<PreparedPixtralImage>,
        reply: mpsc::SyncSender<Result<(), String>>,
    },
    ClearImages {
        slot_id: usize,
        reply: mpsc::SyncSender<Result<(), String>>,
    },
    RunVerify {
        slot_id: usize,
        buf_idx: usize,
        s: usize, // k + 1 (3..=8)
        tokens: Option<[i32; MTP_MAX_VERIFY]>, // Some on stage 0
        past_len: usize,
        prev_accept: i32,
        want_output: WantOutput,
        fused_draft: Option<FusedDraftPlan>, // Stage 3 greedy fused verify + draft!
        reply: Option<mpsc::SyncSender<Result<StepOutput, String>>>,
        next_ready: Option<mpsc::SyncSender<Result<(), String>>>,
        prev_ready: Option<mpsc::Receiver<Result<(), String>>>,
    },
    RunVerifyBatch2 {
        slot_ids: [usize; 2], // canonicalized slot_ids[0] < slot_ids[1]
        buf_idx: usize,
        s_each: usize, // 4, 6, or 8 -> s_total = 2 * s_each
        tokens: Option<[[i32; MTP_MAX_VERIFY]; 2]>, // Some on stage 0
        past_lens: [usize; 2],
        prev_accepts: [i32; 2],
        fused_drafts: Option<[FusedDraftPlan; 2]>, // Some on stage 3
        replies: Option<[mpsc::SyncSender<Result<StepOutput, String>>; 2]>, // Some on stage 3
        next_ready: Option<mpsc::SyncSender<Result<(), String>>>,
        prev_ready: Option<mpsc::Receiver<Result<(), String>>>,
    },
    MtpDraft {
        slot_id: usize,
        feed_tokens: Vec<i32>,
        from_verify_h: bool,
        k: usize, // 2..=7
        stochastic: Option<GpuSampleCfg>,
        reply: mpsc::SyncSender<Result<StepOutput, String>>,
    },
    CommitSpec {
        slot_id: usize,
        step_idx: usize,
        new_past_len: usize,
        mtp_tail_tokens: Option<Vec<i32>>, // Stage 3 only: tokens to keep mtp_slot synced on early stop
        reply: mpsc::SyncSender<Result<(), String>>,
    },
    SaveMtpLastH {
        slot_id: usize,
        reply: mpsc::SyncSender<Result<(), String>>,
    },
    ResetSlot {
        slot_id: usize,
        reply: mpsc::SyncSender<Result<(), String>>,
    },
    CloneSlot {
        src_slot: usize,
        dst_slot: usize,
        reply: mpsc::SyncSender<Result<(), String>>,
    },
    ReadExpertHist {
        reply: mpsc::SyncSender<Result<Vec<(usize, Vec<u32>)>, String>>,
    },
    ResetExpertHist {
        reply: mpsc::SyncSender<Result<(), String>>,
    },
    ApplyLora {
        adapter: Arc<LoraAdapter>,
        reply: mpsc::SyncSender<Result<usize, String>>,
    },
    UnloadLora {
        reply: mpsc::SyncSender<Result<usize, String>>,
    },
    Shutdown,
}

#[derive(Clone, Copy)]
enum WantOutput {
    None,
    Argmax,
    Logits,
    GpuSample(GpuSampleCfg),
}

impl WantOutput {
    #[inline]
    fn is_none(&self) -> bool {
        matches!(self, WantOutput::None)
    }
    #[inline]
    fn is_argmax(&self) -> bool {
        matches!(self, WantOutput::Argmax)
    }
}

// ---------------------------------------------------------------------------
// 4-Stage Pipeline Engine
// ---------------------------------------------------------------------------

pub struct NemoChonkPipeline {
    pub config: NemoChonkConfig,
    pub num_stages: usize,
    pub device_ids: Vec<i32>,
    pub num_slots: usize,
    pub max_seq_per_slot: usize,
    pub max_chunk_tokens: usize,
    pub has_mtp: bool,
    pub has_vision: bool,
    pub telemetry: Arc<LiveTelemetry>,
    tel_stage_offset: usize,
    tel_slot_offset: usize,
    pool: Arc<SlotPool>,
    active_requests: Arc<AtomicUsize>,
    /// Serializes stage channel pushes + alternates double-buffer index (0/1)
    /// so all stages process concurrent requests in identical FIFO order with zero deadlocks.
    enqueue_mu: Mutex<usize>,
    /// Opportunistic 2-user micro-batcher for concurrent MTP verify (zero B=1 overhead!)
    batch_mu: Mutex<Option<PendingVerify>>,
    batch_cv: Condvar,
    /// Decode-priority prefill scheduler (prevents long prefills from starving active decoders)
    sched: Arc<PrefillScheduler>,
    prefill_chunk_with_decode: usize,
    /// Metadata for the currently active PEFT LoRA adapter (if any)
    active_lora: Mutex<LoraStatus>,
    /// Shared native Latent JEPA runtime (head + mode + telemetry)
    pub jepa: Arc<JepaRuntime>,
    /// Per-slot zero-overhead hidden-state taps shared with stage workers
    jepa_taps: Arc<Vec<JepaSlotTap>>,
    /// Shared read-only shard mmaps (used to drop page-cache RSS after loads & LoRA swaps)
    base_shards: Arc<ConsolidatedShards>,
    stage_txs: Vec<mpsc::Sender<StageMsg>>,
    _links: Vec<Arc<XferLink>>,
    _workers: Vec<JoinHandle<()>>,
}

impl NemoChonkPipeline {
    /// Load NemoChonk-Nano-95B across 4 GPUs (compute+VRAM balanced `[20, 18, 18, 16]` split).
    /// If `max_seq_len == 0`, auto-sizes BF16 KV cache per slot from free VRAM up to 1,048,576.
    pub fn load(
        model_dir: &Path,
        num_slots: usize,
        max_seq_len: usize,
        max_chunk_tokens: usize,
        gpu_mem_util: f64,
    ) -> Result<Self, String> {
        Self::load_with_lora(
            model_dir,
            None,
            num_slots,
            max_seq_len,
            max_chunk_tokens,
            gpu_mem_util,
        )
    }

    /// Load NemoChonk-Nano-95B across 4 GPUs (`[0,1,2,3]`), optionally applying a PEFT LoRA.
    pub fn load_with_lora(
        model_dir: &Path,
        lora_dir: Option<&Path>,
        num_slots: usize,
        max_seq_len: usize,
        max_chunk_tokens: usize,
        gpu_mem_util: f64,
    ) -> Result<Self, String> {
        Self::load_on_devices(
            model_dir,
            lora_dir,
            &[0, 1, 2, 3],
            num_slots,
            max_seq_len,
            max_chunk_tokens,
            gpu_mem_util,
            None,
            None,
            None,
            0,
            0,
        )
    }

    /// Generalized loader supporting `PP1` (`devs.len()==1`), `PP2` (`devs.len()==2`), or
    /// `PP4` (`devs.len()==4`) on explicit CUDA device IDs (e.g. `[0,1]` and `[2,3]` for `2x PP2`).
    #[allow(clippy::too_many_arguments)]
    pub fn load_on_devices(
        model_dir: &Path,
        lora_dir: Option<&Path>,
        devs: &[i32],
        num_slots: usize,
        max_seq_len: usize,
        max_chunk_tokens: usize,
        gpu_mem_util: f64,
        shared_shards: Option<Arc<ConsolidatedShards>>,
        shared_telemetry: Option<Arc<LiveTelemetry>>,
        shared_jepa: Option<Arc<JepaRuntime>>,
        tel_stage_offset: usize,
        tel_slot_offset: usize,
    ) -> Result<Self, String> {
        let t0 = Instant::now();
        let cfg = NemoChonkConfig::load(model_dir)?;
        let num_stages = devs.len();
        let splits = crate::nemochonk::weights::splits_for_num_stages(num_stages)?;
        let n_dev = device_count()?;
        for &d in devs {
            if d < 0 || d >= n_dev {
                return Err(format!(
                    "NemoChonkPipeline requested GPU {} but only {} GPU(s) detected",
                    d, n_dev
                ));
            }
        }
        let num_slots = num_slots.max(1);
        let max_chunk_tokens = max_chunk_tokens.clamp(16, 4096);

        let own_shards = shared_shards.is_none();
        let shards = match shared_shards {
            Some(s) => s,
            None => Arc::new(ConsolidatedShards::open(model_dir, None)?),
        };

        let will_load_mtp = cfg.mtp.is_some()
            && std::env::var("NEMOCHONK_NO_MTP").ok().as_deref() != Some("1");
        let will_load_vision = cfg.vision_encoder.is_some()
            && std::env::var("NEMOCHONK_NO_VISION").ok().as_deref() != Some("1");
        let per_tok_1_dsa = (2 * cfg.n_kv_heads * cfg.head_dim + cfg.dsa.head_dim) * 2;
        let all_blocks = cfg.decoder_blocks()?;

        // Compute per-stage DSA counts & fixed weight estimates dynamically from `splits`
        let mut stage_dsa = Vec::with_capacity(num_stages);
        let mut stage_fixed_gib = Vec::with_capacity(num_stages);
        for st_idx in 0..num_stages {
            let (lo, hi) = SlotPlan::slots_for_stage_with(splits, st_idx);
            let mut n_dsa = 0usize;
            let mut n_moe = 0usize;
            for b in &all_blocks {
                if b.mixer_slot >= lo && b.mixer_slot < hi {
                    if b.mixer == BlockMixerKind::FullDsa {
                        n_dsa += 1;
                    }
                    if b.ffn == BlockFfnKind::ShortcutMoe {
                        n_moe += 1;
                    }
                }
            }
            if st_idx + 1 == num_stages && will_load_mtp {
                n_dsa += 1;
            }
            // Fixed GiB: ~1.9 GiB per MoE block + ~0.4 GiB other blocks + embed/ViT/LM/MTP + scratch
            let mut fixed = ((n_moe as f64) * 1.90 + 2.5) as usize;
            if st_idx == 0 {
                fixed += 2 + if will_load_vision { 3 } else { 0 };
            }
            if st_idx + 1 == num_stages {
                fixed += 2 + if will_load_mtp { 3 } else { 0 };
            }
            stage_dsa.push(n_dsa);
            stage_fixed_gib.push(fixed);
        }

        let eff_max_seq = if max_seq_len > 0 {
            max_seq_len.min(cfg.max_position_embeddings)
        } else {
            let mut min_per_slot = usize::MAX;
            let gdp_state_reserve = num_slots * (56 / num_stages.max(1)).max(16) * 1024 * 1024;
            for (st_idx, &dev) in devs.iter().enumerate() {
                let (free, _tot) = mem_get_info(dev)?;
                let budget = ((free as f64) * gpu_mem_util) as usize;
                let fixed = stage_fixed_gib[st_idx] * 1024 * 1024 * 1024;
                let kv_budget = budget.saturating_sub(fixed + gdp_state_reserve);
                let per_slot_toks =
                    kv_budget / (num_slots * stage_dsa[st_idx] * per_tok_1_dsa).max(1);
                min_per_slot = min_per_slot.min(per_slot_toks);
            }
            min_per_slot.clamp(4096, cfg.max_position_embeddings)
        };

        eprintln!(
            "[nemochonk] Loading 40 blocks (72 slots, PP{} splits {:?}, GPUs {:?}, native MXFP4+BF16): \
             num_slots={}, max_seq_per_slot={}, max_chunk_tokens={}",
            num_stages, splits, devs, num_slots, eff_max_seq, max_chunk_tokens
        );

        let initial_lora = match lora_dir {
            Some(dir) => Some(Arc::new(LoraAdapter::load(dir, &cfg)?)),
            None => None,
        };

        let mut loaded_stages: Vec<Option<NemoChonkStage>> = (0..num_stages).map(|_| None).collect();
        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for (st_idx, &dev) in devs.iter().enumerate() {
                let shards_c = Arc::clone(&shards);
                let cfg_c = cfg.clone();
                let lora_c = initial_lora.as_ref().map(Arc::clone);
                handles.push(scope.spawn(move || {
                    let mut st = NemoChonkStage::load_stage_with_depth(
                        shards_c,
                        &cfg_c,
                        st_idx,
                        num_stages,
                        dev,
                        max_chunk_tokens,
                        eff_max_seq,
                        num_slots,
                    )?;
                    if let Some(adapter) = lora_c {
                        st.apply_lora(&adapter, &cfg_c)?;
                    }
                    Ok::<NemoChonkStage, String>(st)
                }));
            }
            for (st_idx, h) in handles.into_iter().enumerate() {
                let res = h
                    .join()
                    .map_err(|_| format!("stage {} loader panicked", st_idx))?;
                loaded_stages[st_idx] = Some(res?);
            }
            Ok::<(), String>(())
        })?;

        let mut stages: Vec<NemoChonkStage> = loaded_stages
            .into_iter()
            .map(|s| s.unwrap())
            .collect();
        for (st_idx, st) in stages.iter_mut().enumerate() {
            st.tel_stage_idx = tel_stage_offset + st_idx;
        }

        if own_shards {
            shards.release_page_cache();
        }

        // Build telemetry metadata (or attach to caller-supplied multi-replica shared telemetry)
        let telemetry = if let Some(shared) = shared_telemetry {
            shared
        } else {
            let mut layers_meta = Vec::with_capacity(all_blocks.len());
            for b in &all_blocks {
                let st_idx = SlotPlan::stage_of_slot_with(splits, b.mixer_slot);
                layers_meta.push(LayerMeta {
                    layer_idx: b.mixer_slot,
                    gpu_id: devs[st_idx],
                    attn_type: match b.mixer {
                        BlockMixerKind::Gdp => "gdp",
                        BlockMixerKind::FullDsa => "dsa",
                    },
                    mlp_type: match b.ffn {
                        BlockFfnKind::None => "none",
                        BlockFfnKind::Dense => "dense",
                        BlockFfnKind::ShortcutMoe => "moe",
                    },
                    n_experts: if b.ffn == BlockFfnKind::ShortcutMoe {
                        cfg.moe.num_experts
                    } else {
                        0
                    },
                });
            }
            let mut stages_meta = Vec::with_capacity(num_stages);
            for st_idx in 0..num_stages {
                let (lo, hi) = SlotPlan::slots_for_stage_with(splits, st_idx);
                let dev = devs[st_idx];
                let (free, tot) = mem_get_info(dev).unwrap_or((0, 0));
                let n_moe = stages[st_idx]
                    .blocks
                    .iter()
                    .filter(|b| b.spec.ffn == BlockFfnKind::ShortcutMoe)
                    .count();
                let experts_gib = (n_moe as f64) * 1.594;
                let used_gib = (tot.saturating_sub(free) as f64) / (1024.0 * 1024.0 * 1024.0);
                let total_gib = (tot as f64) / (1024.0 * 1024.0 * 1024.0);
                stages_meta.push(StageStaticMeta {
                    gpu_id: dev,
                    layer_start: lo,
                    layer_end: hi,
                    fixed_gib: (used_gib - experts_gib).max(0.0),
                    experts_gib,
                    total_hbm_gib: total_gib,
                    has_vision: stages[st_idx].vision.is_some(),
                    has_dflash2: stages[st_idx].mtp.is_some(),
                });
            }
            Arc::new(LiveTelemetry::new(num_slots, layers_meta, stages_meta))
        };

        let stream_bytes = max_chunk_tokens * cfg.residual.wide_residual.num_residuals * cfg.dim * 2;
        let mut links = Vec::with_capacity(num_stages.saturating_sub(1));
        for _ in 0..num_stages.saturating_sub(1) {
            links.push(Arc::new(XferLink::alloc(stream_bytes)?));
        }

        let has_vision = stages[0].vision.is_some();
        let has_mtp = stages[num_stages - 1].mtp.is_some();

        let jepa_runtime = match shared_jepa {
            Some(j) => j,
            None => {
                if model_dir.join("jepa_head.safetensors").is_file() {
                    let head = Arc::new(JepaHead::load(model_dir)?);
                    Arc::new(JepaRuntime::new(Some(head), JepaMode::SpiralBreaker))
                } else {
                    Arc::new(JepaRuntime::new(None, JepaMode::Off))
                }
            }
        };
        let jepa_taps = Arc::new(
            (0..num_slots)
                .map(|_| JepaSlotTap::new(cfg.dim))
                .collect::<Vec<_>>(),
        );

        let mut txs = Vec::with_capacity(num_stages);
        let mut workers = Vec::with_capacity(num_stages);
        for (st_idx, stage) in stages.into_iter().enumerate() {
            let (tx, rx) = mpsc::channel::<StageMsg>();
            txs.push(tx);
            let prev_link = if st_idx > 0 {
                Some(Arc::clone(&links[st_idx - 1]))
            } else {
                None
            };
            let next_link = if st_idx + 1 < num_stages {
                Some(Arc::clone(&links[st_idx]))
            } else {
                None
            };
            let cfg_c = cfg.clone();
            let telem_c = Arc::clone(&telemetry);
            let taps_c = Arc::clone(&jepa_taps);
            let dev_tag = stage.dev;
            let h = std::thread::Builder::new()
                .name(format!("nemochonk-g{}-st{}", dev_tag, st_idx))
                .spawn(move || {
                    stage_worker_loop(stage, rx, prev_link, next_link, cfg_c, telem_c, taps_c);
                })
                .map_err(|e| format!("spawn stage {} worker: {}", st_idx, e))?;
            workers.push(h);
        }

        let prefill_inflight_with_decode = std::env::var("NEMOCHONK_PREFILL_INFLIGHT_WITH_DECODE")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(DEFAULT_PREFILL_INFLIGHT_WITH_DECODE)
            .clamp(1, PREFILL_INFLIGHT_IDLE);
        let prefill_chunk_with_decode = std::env::var("NEMOCHONK_PREFILL_CHUNK_WITH_DECODE")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(DEFAULT_PREFILL_CHUNK_WITH_DECODE)
            .clamp(16, max_chunk_tokens);

        let initial_lora_status = initial_lora
            .as_ref()
            .map(|a| a.status())
            .unwrap_or_else(LoraStatus::empty);
        let lora_banner = if initial_lora_status.loaded {
            format!(
                " + LoRA({} targets, ranks={:?})",
                initial_lora_status.num_targets, initial_lora_status.ranks
            )
        } else {
            String::new()
        };

        eprintln!(
            "[nemochonk] Ready in {:.2}s (PP{} GPUs {:?}, 53.94 GiB{}{}{} native MXFP4+BF16, max_seq={}, decode-prio prefill={}x{})",
            t0.elapsed().as_secs_f64(),
            num_stages,
            devs,
            if has_vision { " + ViT" } else { "" },
            if has_mtp { " + MTP/W4" } else { "" },
            lora_banner,
            eff_max_seq,
            prefill_inflight_with_decode,
            prefill_chunk_with_decode,
        );

        Ok(Self {
            config: cfg,
            num_stages,
            device_ids: devs.to_vec(),
            num_slots,
            max_seq_per_slot: eff_max_seq,
            max_chunk_tokens,
            has_mtp,
            has_vision,
            telemetry,
            tel_stage_offset,
            tel_slot_offset,
            pool: Arc::new(SlotPool::new(num_slots)),
            active_requests: Arc::new(AtomicUsize::new(0)),
            enqueue_mu: Mutex::new(0),
            batch_mu: Mutex::new(None),
            batch_cv: Condvar::new(),
            sched: PrefillScheduler::new(prefill_inflight_with_decode),
            prefill_chunk_with_decode,
            active_lora: Mutex::new(initial_lora_status),
            jepa: jepa_runtime,
            jepa_taps,
            base_shards: shards,
            stage_txs: txs,
            _links: links,
            _workers: workers,
        })
    }

    /// Return status of the currently active PEFT LoRA adapter (if any).
    pub fn lora_status(&self) -> LoraStatus {
        self.active_lora.lock().unwrap().clone()
    }

    /// Return status of the native Latent JEPA runtime.
    pub fn jepa_status(&self) -> JepaStatus {
        self.jepa.status()
    }

    /// Hot-load a trained `jepa_head.safetensors` directory (zero lock/drain, zero KV invalidation!).
    pub fn load_jepa(&self, dir: &Path, mode: Option<JepaMode>) -> Result<JepaStatus, String> {
        self.jepa.load_head(dir, mode)
    }

    /// Unload the active JEPA head and disable JEPA interventions.
    pub fn unload_jepa(&self) -> JepaStatus {
        self.jepa.unload_head()
    }

    /// Fast pipelined latent extractor (`~3,500–4,500 tok/s`, skips MTP & LM-head!):
    /// runs one chunked prefill pass on `slot` over `tokens` and returns exact mean-pooled
    /// `(z_mid[3072], z_fin[3072], counts, elapsed_ms)` for every requested `[start, end)` span.
    pub fn extract_jepa_latents(
        &self,
        slot: &mut SlotLease,
        tokens: &[i32],
        spans: &[(usize, usize)],
    ) -> Result<(Vec<Vec<f32>>, Vec<Vec<f32>>, Vec<usize>, f64), String> {
        if tokens.is_empty() {
            return Err("extract_jepa_latents: empty tokens".to_string());
        }
        if tokens.len() >= self.max_seq_per_slot {
            return Err(format!(
                "extract_jepa_latents: len {} >= max_seq_per_slot {}",
                tokens.len(),
                self.max_seq_per_slot
            ));
        }
        let t0 = Instant::now();
        let sid = slot.meta.slot_id;
        self.reset_slot(&mut slot.meta)?;
        slot.cache_state.live_tokens.clear();
        slot.committed = false;

        let collector = Arc::new(JepaSpanCollector::new(self.config.dim, spans.to_vec()));
        struct SpanGuard<'a>(&'a JepaSlotTap);
        impl<'a> Drop for SpanGuard<'a> {
            fn drop(&mut self) {
                self.0.set_span_collector(None);
            }
        }
        self.jepa_taps[sid].set_span_collector(Some(Arc::clone(&collector)));
        let _guard = SpanGuard(&self.jepa_taps[sid]);

        let idle_large_chunk = if self.num_stages <= 2 { 1024 } else { 512 };
        let mut offset = 0usize;
        let mut enq_seq = 0usize;
        let mut pending: VecDeque<mpsc::Receiver<Result<StepOutput, String>>> = VecDeque::new();

        while offset < tokens.len() {
            while let Some(prx) = pending.front() {
                match prx.try_recv() {
                    Ok(res) => {
                        let _ = pending.pop_front();
                        let _ = res?;
                    }
                    Err(mpsc::TryRecvError::Empty) => break,
                    Err(mpsc::TryRecvError::Disconnected) => {
                        return Err("extract_jepa_latents: stage reply dropped".to_string());
                    }
                }
            }
            let (permit, decoders_active) = self.sched.acquire_prefill_permit();
            let pipe_chunk = if decoders_active {
                self.prefill_chunk_with_decode
            } else {
                self.max_chunk_tokens.min(idle_large_chunk)
            };
            let chunk_len = (tokens.len() - offset).min(pipe_chunk);
            let rx = self.enqueue_chunk(
                sid,
                &tokens[offset..offset + chunk_len],
                None,
                enq_seq,
                WantOutput::None,
                false,
                Some(permit),
            )?;
            enq_seq += chunk_len;
            offset += chunk_len;
            pending.push_back(rx);
        }
        while let Some(prx) = pending.pop_front() {
            let _ = prx
                .recv()
                .map_err(|_| "extract_jepa_latents: stage reply dropped".to_string())??;
        }
        drop(_guard);

        self.jepa.telemetry.extracts_run.fetch_add(1, Ordering::Relaxed);
        let (zm, zf, cnts) = collector.finalize();
        let ms = (t0.elapsed().as_secs_f64() * 1e3 * 10.0).round() / 10.0;
        Ok((zm, zf, cnts, ms))
    }

    /// Hot-load (or hot-swap) a HuggingFace PEFT LoRA adapter directory in-place across all
    /// 4 PP4 stages and invalidate all KV prefix caches. Callers on the HTTP server must
    /// drain in-flight requests (acquire all admission permits) before calling this.
    pub fn load_lora(&self, lora_dir: &Path) -> Result<LoraStatus, String> {
        let t0 = Instant::now();
        let adapter = Arc::new(LoraAdapter::load(lora_dir, &self.config)?);
        let status = adapter.status();

        // Dispatch ApplyLora to all stage workers in parallel and collect replies.
        let mut rxs = Vec::with_capacity(self.num_stages);
        for st in 0..self.num_stages {
            let (tx, rx) = mpsc::sync_channel(1);
            self.stage_txs[st]
                .send(StageMsg::ApplyLora {
                    adapter: Arc::clone(&adapter),
                    reply: tx,
                })
                .map_err(|_| format!("stage {} channel closed", st))?;
            rxs.push(rx);
        }
        let mut first_err: Option<String> = None;
        let mut total_patched = 0usize;
        for (st, rx) in rxs.into_iter().enumerate() {
            match rx.recv() {
                Ok(Ok(n)) => total_patched += n,
                Ok(Err(e)) => {
                    if first_err.is_none() {
                        first_err = Some(format!("stage {}: {}", st, e));
                    }
                }
                Err(_) => {
                    if first_err.is_none() {
                        first_err = Some(format!("stage {} ApplyLora reply dropped", st));
                    }
                }
            }
        }
        if let Some(err) = first_err {
            // Roll back all stages to clean base weights so stages never diverge.
            let _ = self.unload_lora();
            return Err(err);
        }

        // Invalidate KV prefix metadata & reset every slot's GPU state (weights changed!).
        self.base_shards.release_page_cache();
        self.invalidate_all_slots()?;
        let mut status = status;
        status.load_ms = (t0.elapsed().as_secs_f64() * 1e3 * 10.0).round() / 10.0;
        *self.active_lora.lock().unwrap() = status.clone();
        eprintln!(
            "[nemochonk-lora] Hot-loaded {} ({} targets patched across 4 stages in {:.1} ms, ranks={:?})",
            lora_dir.display(),
            total_patched,
            status.load_ms,
            status.ranks
        );
        Ok(status)
    }

    /// Unload any active PEFT LoRA adapter across all 4 PP4 stages (restoring exact untouched
    /// base BF16 weights from mmap) and invalidate all KV prefix caches.
    pub fn unload_lora(&self) -> Result<LoraStatus, String> {
        let t0 = Instant::now();
        let mut rxs = Vec::with_capacity(self.num_stages);
        for st in 0..self.num_stages {
            let (tx, rx) = mpsc::sync_channel(1);
            self.stage_txs[st]
                .send(StageMsg::UnloadLora { reply: tx })
                .map_err(|_| format!("stage {} channel closed", st))?;
            rxs.push(rx);
        }
        let mut total_restored = 0usize;
        for (st, rx) in rxs.into_iter().enumerate() {
            let n = rx
                .recv()
                .map_err(|_| format!("stage {} UnloadLora reply dropped", st))??;
            total_restored += n;
        }
        self.base_shards.release_page_cache();
        self.invalidate_all_slots()?;
        let empty = LoraStatus::empty();
        *self.active_lora.lock().unwrap() = empty.clone();
        if total_restored > 0 {
            eprintln!(
                "[nemochonk-lora] Unloaded LoRA ({} tensors restored to base BF16 in {:.1} ms)",
                total_restored,
                t0.elapsed().as_secs_f64() * 1e3
            );
        }
        Ok(empty)
    }

    fn invalidate_all_slots(&self) -> Result<(), String> {
        self.pool.invalidate_all_caches();
        for slot_id in 0..self.num_slots {
            for st in 0..self.num_stages {
                let (tx, rx) = mpsc::sync_channel(1);
                self.stage_txs[st]
                    .send(StageMsg::ResetSlot { slot_id, reply: tx })
                    .map_err(|_| format!("stage {} channel closed", st))?;
                rx.recv()
                    .map_err(|_| format!("stage {} reset dropped", st))??;
            }
        }
        Ok(())
    }

    pub fn active_requests(&self) -> usize {
        self.active_requests.load(Ordering::Relaxed)
    }

    pub fn slot_cache_lengths(&self) -> Vec<(usize, usize, usize)> {
        self.pool.cache_lengths()
    }

    pub fn peek_prefix_match(&self, key_ids: &[i32], image_token_id: i32) -> (usize, usize) {
        self.pool.peek_best_prefix_match(key_ids, image_token_id)
    }

    /// Fast deterministic FNV-1a 64-bit hash of a preprocessed Pixtral image, used to build
    /// collision-free negative sentinel token IDs for live prefix-cache matching on multimodal prompts.
    fn hash_pixtral_image(im: &PreparedPixtralImage) -> u64 {
        let mut h: u64 = 0xcbf29ce484222325;
        for &v in &[
            im.ph as u64,
            im.pw as u64,
            im.ht as u64,
            im.wt as u64,
            im.patches_bf16.len() as u64,
        ] {
            h ^= v;
            h = h.wrapping_mul(0x100000001b3);
        }
        let bytes = &im.patches_bf16;
        let mut i = 0usize;
        while i + 8 <= bytes.len() {
            let w = u64::from_le_bytes(bytes[i..i + 8].try_into().unwrap());
            h ^= w;
            h = h.wrapping_mul(0x100000001b3);
            i += 8;
        }
        for &b in &bytes[i..] {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
        h
    }

    /// Locate contiguous `[start, end)` token spans in `prompt_ids` for each image in `images`,
    /// validating that the total number of `PIXTRAL_IMG_TOKEN_ID` placeholders matches.
    pub fn compute_multimodal_image_spans(
        prompt_ids: &[i32],
        images: &[PreparedPixtralImage],
    ) -> Result<Vec<(usize, usize)>, String> {
        let expected_img_toks: usize = images.iter().map(|im| im.num_img_embeds()).sum();
        let mut img_spans: Vec<(usize, usize)> = Vec::with_capacity(images.len());
        let mut cur_img = 0usize;
        let mut cur_img_seen = 0usize;
        let mut cur_img_start = 0usize;
        let mut total_img_toks = 0usize;
        for (pos, &id) in prompt_ids.iter().enumerate() {
            if id == PIXTRAL_IMG_TOKEN_ID {
                total_img_toks += 1;
                if cur_img < images.len() {
                    if cur_img_seen == 0 {
                        cur_img_start = pos;
                    }
                    cur_img_seen += 1;
                    if cur_img_seen == images[cur_img].num_img_embeds() {
                        img_spans.push((cur_img_start, pos + 1));
                        cur_img += 1;
                        cur_img_seen = 0;
                    }
                }
            }
        }
        if total_img_toks != expected_img_toks || img_spans.len() != images.len() {
            return Err(format!(
                "vision token mismatch: prompt has {} [IMG] tokens, images produce {} embeddings",
                total_img_toks, expected_img_toks
            ));
        }
        Ok(img_spans)
    }

    /// Decide which completed prefix of `cache_key` can be safely committed to `live_tokens`
    /// when a prefill is cancelled after `done_seq` tokens. Returns `None` when `done_seq == 0`
    /// or when `done_seq` lands strictly inside an image placeholder span.
    pub fn select_cancelled_prefix(
        cache_key: &[i32],
        img_spans: &[(usize, usize)],
        done_seq: usize,
    ) -> Option<Vec<i32>> {
        let done = done_seq.min(cache_key.len());
        let splits_image = img_spans.iter().any(|&(s, e)| s < done && done < e);
        if done > 0 && !splits_image {
            Some(cache_key[..done].to_vec())
        } else {
            None
        }
    }

    /// Build a prefix-cache key vector for a multimodal prompt: text tokens keep their real
    /// non-negative vocab IDs while each `[IMG]` token position is replaced by a deterministic
    /// negative hash `(img_hash, patch_offset)` so identical image prefixes hit the live KV/SSM
    /// cache and distinct images never collide.
    pub fn build_multimodal_cache_key(
        prompt_ids: &[i32],
        images: &[PreparedPixtralImage],
    ) -> Vec<i32> {
        if images.is_empty() {
            return prompt_ids.to_vec();
        }
        let img_hashes: Vec<u64> = images.iter().map(Self::hash_pixtral_image).collect();
        let img_counts: Vec<usize> = images.iter().map(|im| im.num_img_embeds()).collect();
        let mut key = Vec::with_capacity(prompt_ids.len());
        let mut img_i = 0usize;
        let mut patch_in_img = 0usize;
        for &id in prompt_ids {
            if id == PIXTRAL_IMG_TOKEN_ID && img_i < img_hashes.len() {
                let mut x =
                    img_hashes[img_i] ^ (patch_in_img as u64).wrapping_mul(0x9E3779B97F4A7C15);
                x ^= x >> 33;
                x = x.wrapping_mul(0xff51afd7ed558ccd);
                x ^= x >> 33;
                let neg = -((x & 0x7FFF_FFFE) as i32) - 1;
                key.push(neg);
                patch_in_img += 1;
                if patch_in_img >= img_counts[img_i] {
                    img_i += 1;
                    patch_in_img = 0;
                }
            } else {
                key.push(id);
            }
        }
        key
    }

    pub fn acquire_slot_for_prompt(&self, prompt_ids: &[i32]) -> SlotLease {
        // Vision image_token_id = 10 in NemoChonk tekken.json
        let (slot_id, prefix_match, cache_state) = self.pool.acquire_best(prompt_ids, false, 10);
        self.active_requests.fetch_add(1, Ordering::Relaxed);
        let seq_len = match prefix_match {
            PrefixMatch::Live(n) => n,
            _ => 0,
        };
        SlotLease::new(
            Arc::clone(&self.pool),
            Arc::clone(&self.active_requests),
            SlotMeta {
                slot_id,
                max_seq: self.max_seq_per_slot,
                seq_len,
                pending_accept: 0,
                ema_acc: 0.0,
                ema_rej: 0.0,
                cur_k: 0,
                aux_seq: 0,
            },
            prefix_match,
            cache_state,
        )
    }

    pub fn acquire_slot_for_multimodal(
        &self,
        prompt_ids: &[i32],
        images: &[PreparedPixtralImage],
    ) -> SlotLease {
        if images.is_empty() {
            return self.acquire_slot_for_prompt(prompt_ids);
        }
        let key_ids = Self::build_multimodal_cache_key(prompt_ids, images);
        // Sentinel `i32::MIN` never appears in `key_ids`, enabling exact live-prefix matching
        // across hashed image spans while preventing false hits across distinct images.
        let (slot_id, prefix_match, cache_state) =
            self.pool.acquire_best(&key_ids, false, i32::MIN);
        self.active_requests.fetch_add(1, Ordering::Relaxed);
        let seq_len = match prefix_match {
            PrefixMatch::Live(n) => n,
            _ => 0,
        };
        SlotLease::new(
            Arc::clone(&self.pool),
            Arc::clone(&self.active_requests),
            SlotMeta {
                slot_id,
                max_seq: self.max_seq_per_slot,
                seq_len,
                pending_accept: 0,
                ema_acc: 0.0,
                ema_rej: 0.0,
                cur_k: 0,
                aux_seq: 0,
            },
            prefix_match,
            cache_state,
        )
    }

    pub fn try_acquire_extra_slot(&self) -> Option<SlotLease> {
        let (slot_id, cache_state) = self.pool.try_acquire_lru()?;
        self.active_requests.fetch_add(1, Ordering::Relaxed);
        Some(SlotLease::new(
            Arc::clone(&self.pool),
            Arc::clone(&self.active_requests),
            SlotMeta {
                slot_id,
                max_seq: self.max_seq_per_slot,
                seq_len: 0,
                pending_accept: 0,
                ema_acc: 0.0,
                ema_rej: 0.0,
                cur_k: 0,
                aux_seq: 0,
            },
            PrefixMatch::None,
            cache_state,
        ))
    }

    pub fn reset_slot(&self, slot: &mut SlotMeta) -> Result<(), String> {
        self.jepa_taps[slot.slot_id].clear_prompt_anchor();
        for st in 0..self.num_stages {
            let (tx, rx) = mpsc::sync_channel(1);
            self.stage_txs[st]
                .send(StageMsg::ResetSlot {
                    slot_id: slot.slot_id,
                    reply: tx,
                })
                .map_err(|_| format!("stage {} channel closed", st))?;
            rx.recv().map_err(|_| format!("stage {} reset dropped", st))??;
        }
        slot.seq_len = 0;
        Ok(())
    }

    pub fn clone_slot_prefix(&self, src: &SlotLease, dst: &mut SlotLease) -> Result<(), String> {
        for st in 0..self.num_stages {
            let (tx, rx) = mpsc::sync_channel(1);
            self.stage_txs[st]
                .send(StageMsg::CloneSlot {
                    src_slot: src.meta.slot_id,
                    dst_slot: dst.meta.slot_id,
                    reply: tx,
                })
                .map_err(|_| format!("stage {} channel closed", st))?;
            rx.recv().map_err(|_| format!("stage {} clone dropped", st))??;
        }
        dst.meta.seq_len = src.meta.seq_len;
        dst.cache_state.live_tokens = src.cache_state.live_tokens.clone();
        dst.cache_state.live_has_dflash = false;
        dst.committed = true;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn enqueue_chunk(
        &self,
        slot_id: usize,
        tokens: &[i32],
        img_idx: Option<&[i32]>,
        past_len: usize,
        want_output: WantOutput,
        sync_mtp: bool,
        prefill_permit: Option<PrefillPermit>,
    ) -> Result<mpsc::Receiver<Result<StepOutput, String>>, String> {
        let s = tokens.len();
        let (out_tx, out_rx) = mpsc::sync_channel(1);
        let last = self.num_stages - 1;
        let mut permit = prefill_permit;
        let mut out_tx_opt = Some(out_tx);
        let mut want_opt = Some(want_output);

        {
            let _decode_prio = if permit.is_none() {
                Some(self.sched.begin_decode_enqueue())
            } else {
                None
            };
            let mut parity = self.enqueue_mu.lock().unwrap();
            let buf_idx = *parity;
            *parity ^= 1;

            let mut prev_rx: Option<mpsc::Receiver<Result<(), String>>> = None;
            for st in 0..self.num_stages {
                let is_first = st == 0;
                let is_last = st == last;
                let next_tx = if !is_last {
                    let (ntx, nrx) = mpsc::sync_channel(1);
                    let cur_prev = prev_rx.replace(nrx);
                    self.stage_txs[st]
                        .send(StageMsg::RunChunk {
                            slot_id,
                            buf_idx,
                            tokens: if is_first { Some(tokens.to_vec()) } else { None },
                            img_idx: if is_first { img_idx.map(|sl| sl.to_vec()) } else { None },
                            s,
                            past_len,
                            want_output: WantOutput::None,
                            sync_mtp: false,
                            reply: None,
                            next_ready: Some(ntx),
                            prev_ready: cur_prev,
                            prefill_permit: None,
                        })
                        .map_err(|_| format!("stage {} closed", st))?;
                    continue;
                } else {
                    None
                };
                self.stage_txs[st]
                    .send(StageMsg::RunChunk {
                        slot_id,
                        buf_idx,
                        tokens: if is_first || (self.has_mtp && sync_mtp) {
                            Some(tokens.to_vec())
                        } else {
                            None
                        },
                        img_idx: if is_first { img_idx.map(|sl| sl.to_vec()) } else { None },
                        s,
                        past_len,
                        want_output: want_opt.take().unwrap(),
                        sync_mtp: self.has_mtp && sync_mtp,
                        reply: out_tx_opt.take(),
                        next_ready: next_tx,
                        prev_ready: prev_rx.take(),
                        prefill_permit: permit.take(),
                    })
                    .map_err(|_| format!("stage {} closed", st))?;
            }
        }

        Ok(out_rx)
    }

    fn run_chunk(
        &self,
        slot_id: usize,
        tokens: &[i32],
        img_idx: Option<&[i32]>,
        past_len: usize,
        want_output: WantOutput,
        sync_mtp: bool,
    ) -> Result<StepOutput, String> {
        let out_rx =
            self.enqueue_chunk(slot_id, tokens, img_idx, past_len, want_output, sync_mtp, None)?;
        out_rx.recv().map_err(|_| "last stage reply dropped".to_string())?
    }

    #[allow(clippy::too_many_arguments)]
    fn run_verify_single(
        &self,
        slot_id: usize,
        s: usize,
        tokens: [i32; MTP_MAX_VERIFY],
        past_len: usize,
        prev_accept: i32,
        want_output: WantOutput,
        fused_draft: Option<FusedDraftPlan>,
    ) -> Result<StepOutput, String> {
        let (out_tx, out_rx) = mpsc::sync_channel(1);
        let last = self.num_stages - 1;
        let mut out_tx_opt = Some(out_tx);
        let mut want_opt = Some(want_output);
        let mut fused_opt = fused_draft;

        {
            let _decode_prio = self.sched.begin_decode_enqueue();
            let mut parity = self.enqueue_mu.lock().unwrap();
            let buf_idx = *parity;
            *parity ^= 1;

            let mut prev_rx: Option<mpsc::Receiver<Result<(), String>>> = None;
            for st in 0..self.num_stages {
                let is_first = st == 0;
                let is_last = st == last;
                if !is_last {
                    let (ntx, nrx) = mpsc::sync_channel(1);
                    let cur_prev = prev_rx.replace(nrx);
                    self.stage_txs[st]
                        .send(StageMsg::RunVerify {
                            slot_id,
                            buf_idx,
                            s,
                            tokens: if is_first { Some(tokens) } else { None },
                            past_len,
                            prev_accept,
                            want_output: WantOutput::None,
                            fused_draft: None,
                            reply: None,
                            next_ready: Some(ntx),
                            prev_ready: cur_prev,
                        })
                        .map_err(|_| format!("stage {} closed", st))?;
                } else {
                    self.stage_txs[st]
                        .send(StageMsg::RunVerify {
                            slot_id,
                            buf_idx,
                            s,
                            tokens: if is_first { Some(tokens) } else { None },
                            past_len,
                            prev_accept,
                            want_output: want_opt.take().unwrap(),
                            fused_draft: fused_opt.take(),
                            reply: out_tx_opt.take(),
                            next_ready: None,
                            prev_ready: prev_rx.take(),
                        })
                        .map_err(|_| format!("stage {} closed", st))?;
                }
            }
        }

        out_rx.recv().map_err(|_| "last stage verify reply dropped".to_string())?
    }

    fn enqueue_verify_batch2(&self, mut a: PendingVerify, mut b: PendingVerify) -> Result<(), String> {
        if a.slot_id > b.slot_id {
            std::mem::swap(&mut a, &mut b);
        }
        let s_each = a.s;
        let slot_ids = [a.slot_id, b.slot_id];
        let past_lens = [a.past_len, b.past_len];
        let prev_accepts = [a.prev_accept, b.prev_accept];
        let tokens = [a.tokens, b.tokens];
        let mut fused_drafts = Some([a.fused, b.fused]);
        let mut replies = Some([a.reply_tx, b.reply_tx]);
        let last = self.num_stages - 1;

        let _decode_prio = self.sched.begin_decode_enqueue();
        let mut parity = self.enqueue_mu.lock().unwrap();
        let buf_idx = *parity;
        *parity ^= 1;

        let mut prev_rx: Option<mpsc::Receiver<Result<(), String>>> = None;
        for st in 0..self.num_stages {
            let is_first = st == 0;
            let is_last = st == last;
            if !is_last {
                let (ntx, nrx) = mpsc::sync_channel(1);
                let cur_prev = prev_rx.replace(nrx);
                self.stage_txs[st]
                    .send(StageMsg::RunVerifyBatch2 {
                        slot_ids,
                        buf_idx,
                        s_each,
                        tokens: if is_first { Some(tokens) } else { None },
                        past_lens,
                        prev_accepts,
                        fused_drafts: None,
                        replies: None,
                        next_ready: Some(ntx),
                        prev_ready: cur_prev,
                    })
                    .map_err(|_| format!("stage {} closed", st))?;
            } else {
                self.stage_txs[st]
                    .send(StageMsg::RunVerifyBatch2 {
                        slot_ids,
                        buf_idx,
                        s_each,
                        tokens: if is_first { Some(tokens) } else { None },
                        past_lens,
                        prev_accepts,
                        fused_drafts: fused_drafts.take(),
                        replies: replies.take(),
                        next_ready: None,
                        prev_ready: prev_rx.take(),
                    })
                    .map_err(|_| format!("stage {} closed", st))?;
            }
        }
        Ok(())
    }

    /// Opportunistically pairs 2 concurrent greedy MTP verify requests (sharing the same `s`)
    /// into a single `RunVerifyBatch2` CUDA Graph (2x BF16 weight reuse + grouped MXFP4!).
    /// Zero overhead for B=1 (`active_requests <= 1` bypasses the batcher immediately).
    #[allow(clippy::too_many_arguments)]
    fn run_verify(
        &self,
        slot_id: usize,
        s: usize,
        tokens: [i32; MTP_MAX_VERIFY],
        past_len: usize,
        prev_accept: i32,
        want_output: WantOutput,
        fused_draft: Option<FusedDraftPlan>,
    ) -> Result<StepOutput, String> {
        let can_batch = (want_output.is_argmax() || matches!(want_output, WantOutput::GpuSample(_)))
            && fused_draft.is_some()
            && self.sched.active_decoders() >= 2;
        if !can_batch {
            return self.run_verify_single(
                slot_id,
                s,
                tokens,
                past_len,
                prev_accept,
                want_output,
                fused_draft,
            );
        }

        let plan = fused_draft.unwrap();
        let (my_tx, my_rx) = mpsc::sync_channel(1);
        let me = PendingVerify {
            slot_id,
            s,
            tokens,
            past_len,
            prev_accept,
            fused: plan,
            reply_tx: my_tx,
        };

        let mut guard = self.batch_mu.lock().unwrap();
        if let Some(ref peer) = *guard {
            if peer.s == s && peer.slot_id != slot_id {
                let peer = guard.take().unwrap();
                self.batch_cv.notify_all();
                drop(guard);
                self.enqueue_verify_batch2(peer, me)?;
                return my_rx
                    .recv()
                    .map_err(|_| "stage 3 batch2 reply dropped".to_string())?;
            }
            // Different bucket size waiting -> don't stall, run B=1 immediately
            drop(guard);
            return self.run_verify_single(
                slot_id,
                s,
                tokens,
                past_len,
                prev_accept,
                want_output,
                Some(plan),
            );
        }

        // Wait up to 1.5 ms for a concurrent sibling with the same `s` bucket
        *guard = Some(me);
        let (mut guard, _) = self
            .batch_cv
            .wait_timeout(guard, Duration::from_micros(1500))
            .unwrap();
        if guard.as_ref().map(|p| p.slot_id) == Some(slot_id) {
            // Timed out unpaired -> reclaim and run B=1 immediately
            let _ = guard.take();
            drop(guard);
            return self.run_verify_single(
                slot_id,
                s,
                tokens,
                past_len,
                prev_accept,
                want_output,
                Some(plan),
            );
        }
        // Paired by sibling thread -> await our Stage 3 reply!
        drop(guard);
        my_rx
            .recv()
            .map_err(|_| "stage 3 batch2 reply dropped".to_string())?
    }

    fn mtp_draft(
        &self,
        slot_id: usize,
        feed_tokens: &[i32],
        from_verify_h: bool,
        k: usize,
        stochastic: Option<GpuSampleCfg>,
    ) -> Result<[i32; MTP_MAX_DEPTH], String> {
        let (tx, rx) = mpsc::sync_channel(1);
        self.stage_txs[self.num_stages - 1]
            .send(StageMsg::MtpDraft {
                slot_id,
                feed_tokens: feed_tokens.to_vec(),
                from_verify_h,
                k,
                stochastic,
                reply: tx,
            })
            .map_err(|_| "last stage closed".to_string())?;
        match rx.recv().map_err(|_| "last stage mtp draft dropped".to_string())?? {
            StepOutput::Drafts(d) => Ok(d),
            _ => Err("unexpected mtp_draft output".to_string()),
        }
    }

    fn commit_spec(
        &self,
        slot_id: usize,
        step_idx: usize,
        new_past_len: usize,
        mtp_tail_tokens: Vec<i32>,
    ) -> Result<(), String> {
        let last = self.num_stages - 1;
        for st in 0..self.num_stages {
            let (tx, rx) = mpsc::sync_channel(1);
            self.stage_txs[st]
                .send(StageMsg::CommitSpec {
                    slot_id,
                    step_idx,
                    new_past_len,
                    mtp_tail_tokens: if st == last {
                        Some(mtp_tail_tokens.clone())
                    } else {
                        None
                    },
                    reply: tx,
                })
                .map_err(|_| format!("stage {} closed", st))?;
            rx.recv()
                .map_err(|_| format!("stage {} commit_spec dropped", st))??;
        }
        Ok(())
    }

    fn save_mtp_last_h(&self, slot_id: usize) -> Result<(), String> {
        let (tx, rx) = mpsc::sync_channel(1);
        self.stage_txs[self.num_stages - 1]
            .send(StageMsg::SaveMtpLastH { slot_id, reply: tx })
            .map_err(|_| "last stage closed".to_string())?;
        rx.recv()
            .map_err(|_| "last stage save_mtp_last_h dropped".to_string())?
    }

    pub fn prefill_only(
        &self,
        slot: &mut SlotLease,
        prompt_ids: &[i32],
        want_logits: bool,
    ) -> Result<PrefillReady, String> {
        self.prefill_only_cancellable(slot, prompt_ids, want_logits, || false)
    }

    /// Chunked text prefill with live cancellation check (`is_cancelled`) between chunks.
    /// When the HTTP/SSE client disconnects mid-prefill, stops enqueuing new chunks immediately,
    /// drains only the already-in-flight chunks cleanly, and preserves the completed prefix in
    /// `slot.cache_state.live_tokens` so an immediate client retry resumes where it left off!
    pub fn prefill_only_cancellable<CancelF>(
        &self,
        slot: &mut SlotLease,
        prompt_ids: &[i32],
        want_logits: bool,
        mut is_cancelled: CancelF,
    ) -> Result<PrefillReady, String>
    where
        CancelF: FnMut() -> bool,
    {
        if prompt_ids.is_empty() {
            return Err("empty prompt".to_string());
        }
        if prompt_ids.len() >= self.max_seq_per_slot {
            return Err(format!(
                "prompt len {} >= max_seq_per_slot {}",
                prompt_ids.len(),
                self.max_seq_per_slot
            ));
        }

        let t0 = Instant::now();
        let sid = slot.meta.slot_id;
        let sl_tel = &self.telemetry.slots[self.tel_slot_offset + sid];
        sl_tel.phase.store(1, Ordering::Relaxed);
        self.telemetry.total_requests.fetch_add(1, Ordering::Relaxed);
        self.telemetry
            .total_prompt_tokens
            .fetch_add(prompt_ids.len() as u64, Ordering::Relaxed);

        // Check live prefix hit (cannot rewind GDP recurrent state, so only exact live prefix hits reuse)
        let mut cached_tokens = 0usize;
        if let PrefixMatch::Live(matched) = slot.prefix_match {
            if matched > 0 && matched < prompt_ids.len() && matched == slot.cache_state.live_tokens.len() {
                cached_tokens = matched;
                slot.meta.seq_len = matched;
                self.telemetry.cache_hits_live.fetch_add(1, Ordering::Relaxed);
                self.telemetry
                    .total_cached_tokens
                    .fetch_add(matched as u64, Ordering::Relaxed);
                sl_tel.last_hit_kind.store(1, Ordering::Relaxed);
            }
        }
        if cached_tokens == 0 {
            self.reset_slot(&mut slot.meta)?;
            slot.cache_state.live_tokens.clear();
            self.telemetry.cache_misses.fetch_add(1, Ordering::Relaxed);
            sl_tel.last_hit_kind.store(0, Ordering::Relaxed);
        }
        sl_tel.cached_tokens.store(cached_tokens, Ordering::Relaxed);

        let to_prefill = &prompt_ids[cached_tokens..];
        let jepa_prompt_col = if self.jepa.head().is_some()
            && (cached_tokens == 0 || self.jepa_taps[sid].get_prompt_anchor().is_none())
        {
            let col = Arc::new(JepaSpanCollector::new(
                self.config.dim,
                vec![(cached_tokens, prompt_ids.len())],
            ));
            self.jepa_taps[sid].set_span_collector(Some(Arc::clone(&col)));
            Some(col)
        } else {
            None
        };
        struct PromptTapGuard<'a>(&'a JepaSlotTap, bool);
        impl<'a> Drop for PromptTapGuard<'a> {
            fn drop(&mut self) {
                if self.1 {
                    self.0.set_span_collector(None);
                }
            }
        }
        let _jepa_prompt_guard = PromptTapGuard(&self.jepa_taps[sid], jepa_prompt_col.is_some());
        let mut offset = 0usize;
        let mut final_out = StepOutput::None;
        let mut pending: VecDeque<(usize, mpsc::Receiver<Result<StepOutput, String>>)> =
            VecDeque::new();
        let mut enq_seq = slot.meta.seq_len;
        let mut cancelled = false;
        let idle_large_chunk = if self.num_stages <= 2 { 1024 } else { 512 };

        while offset < to_prefill.len() {
            // Non-blocking drain of already-completed chunks so live seq_len stays fresh
            while let Some((_, prx)) = pending.front() {
                match prx.try_recv() {
                    Ok(res) => {
                        let (done_seq, _) = pending.pop_front().unwrap();
                        final_out = res?;
                        slot.meta.seq_len = done_seq;
                        sl_tel.seq_len.store(done_seq, Ordering::Relaxed);
                    }
                    Err(mpsc::TryRecvError::Empty) => break,
                    Err(mpsc::TryRecvError::Disconnected) => {
                        return Err("last stage prefill reply dropped".to_string());
                    }
                }
            }
            if is_cancelled() {
                cancelled = true;
                break;
            }

            let (permit, decoders_active) = self.sched.acquire_prefill_permit();
            if is_cancelled() {
                drop(permit);
                cancelled = true;
                break;
            }
            let pipe_chunk = if decoders_active {
                self.prefill_chunk_with_decode
            } else if to_prefill.len() >= 4096 {
                self.max_chunk_tokens.min(idle_large_chunk)
            } else if to_prefill.len() >= 768 {
                self.max_chunk_tokens.min(256)
            } else {
                self.max_chunk_tokens
            };
            let chunk_len = (to_prefill.len() - offset).min(pipe_chunk);
            let is_last = offset + chunk_len == to_prefill.len();
            let want = if is_last {
                if want_logits {
                    WantOutput::Logits
                } else {
                    WantOutput::Argmax
                }
            } else {
                WantOutput::None
            };
            let rx = self.enqueue_chunk(
                slot.meta.slot_id,
                &to_prefill[offset..offset + chunk_len],
                None,
                enq_seq,
                want,
                true,
                Some(permit),
            )?;
            enq_seq += chunk_len;
            offset += chunk_len;
            pending.push_back((enq_seq, rx));
        }
        while let Some((done_seq, prx)) = pending.pop_front() {
            final_out = prx.recv().map_err(|_| "last stage prefill reply dropped".to_string())??;
            slot.meta.seq_len = done_seq;
            sl_tel.seq_len.store(done_seq, Ordering::Relaxed);
        }
        sl_tel.phase.store(0, Ordering::Relaxed);

        let actual_prefilled = slot.meta.seq_len.saturating_sub(cached_tokens);
        self.telemetry
            .total_prefilled_tokens
            .fetch_add(actual_prefilled as u64, Ordering::Relaxed);

        if cancelled {
            if let Some(prefix) = Self::select_cancelled_prefix(prompt_ids, &[], slot.meta.seq_len) {
                slot.cache_state.live_tokens = prefix;
                slot.committed = true;
            } else {
                slot.cache_state.live_tokens.clear();
                slot.committed = false;
            }
            return Err("prefill cancelled: client disconnected".to_string());
        }

        slot.cache_state.live_tokens = prompt_ids.to_vec();
        slot.committed = true;
        drop(_jepa_prompt_guard);
        if let Some(col) = jepa_prompt_col {
            let (mut zm, mut zf, cnts) = col.finalize();
            if cnts.first().copied().unwrap_or(0) > 0 {
                self.jepa_taps[sid].save_prompt_anchor(zm.remove(0), zf.remove(0));
            }
        }

        let prefill_ms = t0.elapsed().as_secs_f64() * 1000.0;
        self.telemetry
            .last_ttft_ms_x10
            .store((prefill_ms * 10.0) as u64, Ordering::Relaxed);
        if prefill_ms > 0.0 {
            let tps = (to_prefill.len() as f64) / (prefill_ms / 1000.0);
            self.telemetry
                .last_prefill_tps_x10
                .store((tps * 10.0) as u64, Ordering::Relaxed);
        }

        let (first_argmax, first_logits) = match final_out {
            StepOutput::Argmax(id) => (Some(id), None),
            StepOutput::Logits(v) => (None, Some(Arc::new(v))),
            _ => (None, None),
        };

        Ok(PrefillReady {
            first_argmax,
            first_logits,
            prefill_ms,
            cached_tokens,
            has_images: false,
            has_dflash: self.has_mtp,
            mtp_prime_row: 0,
        })
    }

    /// Multimodal prefill: encodes all `PreparedPixtralImage`s on GPU 0 via `NemoChonkVision`,
    /// scatters projected `[3072]` embeddings at every `[IMG]` (ID 10) token position on Stage 0,
    /// and runs chunked prefill across all 4 GPUs.
    pub fn prefill_only_multimodal(
        &self,
        slot: &mut SlotLease,
        prompt_ids: &[i32],
        images: &[PreparedPixtralImage],
        want_logits: bool,
    ) -> Result<PrefillReady, String> {
        self.prefill_only_multimodal_cancellable(slot, prompt_ids, images, want_logits, || false)
    }

    /// Multimodal prefill with live prefix-cache reuse, delta ViT encoding, MTP-3 sync, and
    /// live cancellation check between chunks!
    pub fn prefill_only_multimodal_cancellable<CancelF>(
        &self,
        slot: &mut SlotLease,
        prompt_ids: &[i32],
        images: &[PreparedPixtralImage],
        want_logits: bool,
        mut is_cancelled: CancelF,
    ) -> Result<PrefillReady, String>
    where
        CancelF: FnMut() -> bool,
    {
        if images.is_empty() {
            return self.prefill_only_cancellable(slot, prompt_ids, want_logits, is_cancelled);
        }
        if !self.has_vision {
            return Err("vision encoder is not loaded on this server".to_string());
        }
        if prompt_ids.is_empty() {
            return Err("empty prompt".to_string());
        }
        if prompt_ids.len() >= self.max_seq_per_slot {
            return Err(format!(
                "prompt len {} >= max_seq_per_slot {}",
                prompt_ids.len(),
                self.max_seq_per_slot
            ));
        }

        // Build exact per-image token spans and prefix-cache key vector.
        let img_spans = Self::compute_multimodal_image_spans(prompt_ids, images)?;
        let cache_key = Self::build_multimodal_cache_key(prompt_ids, images);

        let t0 = Instant::now();
        let sid = slot.meta.slot_id;
        let sl_tel = &self.telemetry.slots[self.tel_slot_offset + sid];
        sl_tel.phase.store(1, Ordering::Relaxed);
        self.telemetry.total_requests.fetch_add(1, Ordering::Relaxed);
        self.telemetry
            .total_prompt_tokens
            .fetch_add(prompt_ids.len() as u64, Ordering::Relaxed);

        // Live prefix-cache reuse for multimodal prompts (skips BOTH ViT re-encoding of cached
        // images AND re-prefilling cached KV/SSM tokens!).
        let mut cached_tokens = 0usize;
        if let PrefixMatch::Live(matched) = slot.prefix_match {
            if matched > 0
                && matched < cache_key.len()
                && matched == slot.cache_state.live_tokens.len()
                && slot.cache_state.live_tokens[..matched] == cache_key[..matched]
            {
                let splits_image = img_spans.iter().any(|&(s, e)| s < matched && matched < e);
                if !splits_image {
                    cached_tokens = matched;
                    slot.meta.seq_len = matched;
                    self.telemetry.cache_hits_live.fetch_add(1, Ordering::Relaxed);
                    self.telemetry
                        .total_cached_tokens
                        .fetch_add(matched as u64, Ordering::Relaxed);
                    sl_tel.last_hit_kind.store(1, Ordering::Relaxed);
                }
            }
        }
        if cached_tokens == 0 {
            self.reset_slot(&mut slot.meta)?;
            slot.cache_state.live_tokens.clear();
            self.telemetry.cache_misses.fetch_add(1, Ordering::Relaxed);
            sl_tel.last_hit_kind.store(0, Ordering::Relaxed);
        }
        sl_tel.cached_tokens.store(cached_tokens, Ordering::Relaxed);

        let to_prefill = &prompt_ids[cached_tokens..];
        let idle_large_chunk = if self.num_stages <= 2 { 1024 } else { 512 };

        // Encode ONLY images whose [IMG] span lies in the uncached suffix `prompt_ids[cached_tokens..]`.
        let new_images: Vec<PreparedPixtralImage> = images
            .iter()
            .zip(img_spans.iter())
            .filter(|&(_, &(s, _))| s >= cached_tokens)
            .map(|(im, _)| im.clone())
            .collect();
        let has_new_images = !new_images.is_empty();
        let mut suffix_img_idx_map: Option<Vec<i32>> = None;
        if has_new_images {
            let mut map = Vec::with_capacity(to_prefill.len());
            let mut cursor = 0i32;
            for &id in to_prefill {
                if id == PIXTRAL_IMG_TOKEN_ID {
                    map.push(cursor);
                    cursor += 1;
                } else {
                    map.push(-1);
                }
            }
            suffix_img_idx_map = Some(map);

            let tv = Instant::now();
            self.telemetry.stages[self.tel_stage_offset].phase.store(3, Ordering::Relaxed);
            self.telemetry.stages[self.tel_stage_offset]
                .last_active_ms
                .store(now_epoch_ms(), Ordering::Relaxed);
            self.telemetry
                .vision_last_active_ms
                .store(now_epoch_ms(), Ordering::Relaxed);
            let n_new_imgs = new_images.len() as u64;
            let (tx, rx) = mpsc::sync_channel(1);
            self.stage_txs[0]
                .send(StageMsg::EncodeImages {
                    slot_id: sid,
                    images: new_images,
                    reply: tx,
                })
                .map_err(|_| "stage 0 closed".to_string())?;
            rx.recv().map_err(|_| "stage 0 encode_images dropped".to_string())??;
            let vis_ms = tv.elapsed().as_secs_f64() * 1000.0;
            self.telemetry
                .vision_images_encoded
                .fetch_add(n_new_imgs, Ordering::Relaxed);
            self.telemetry
                .vision_last_ms_x10
                .store((vis_ms * 10.0) as u64, Ordering::Relaxed);
            self.telemetry
                .vision_last_active_ms
                .store(now_epoch_ms(), Ordering::Relaxed);
        }

        let mut offset = 0usize;
        let mut final_out = StepOutput::None;
        let mut cancelled = false;
        let run_res: Result<(), String> = (|| {
            let mut pending: VecDeque<(usize, mpsc::Receiver<Result<StepOutput, String>>)> =
                VecDeque::new();
            let mut enq_seq = slot.meta.seq_len;
            while offset < to_prefill.len() {
                while let Some((_, prx)) = pending.front() {
                    match prx.try_recv() {
                        Ok(res) => {
                            let (done_seq, _) = pending.pop_front().unwrap();
                            final_out = res?;
                            slot.meta.seq_len = done_seq;
                            sl_tel.seq_len.store(done_seq, Ordering::Relaxed);
                        }
                        Err(mpsc::TryRecvError::Empty) => break,
                        Err(mpsc::TryRecvError::Disconnected) => {
                            return Err("last stage mm prefill dropped".to_string());
                        }
                    }
                }
                if is_cancelled() {
                    cancelled = true;
                    break;
                }
                let (permit, decoders_active) = self.sched.acquire_prefill_permit();
                if is_cancelled() {
                    drop(permit);
                    cancelled = true;
                    break;
                }
                let pipe_chunk = if decoders_active {
                    self.prefill_chunk_with_decode
                } else if to_prefill.len() >= 4096 {
                    self.max_chunk_tokens.min(idle_large_chunk)
                } else if to_prefill.len() >= 768 {
                    self.max_chunk_tokens.min(256)
                } else {
                    self.max_chunk_tokens
                };
                let chunk_len = (to_prefill.len() - offset).min(pipe_chunk);
                let is_last = offset + chunk_len == to_prefill.len();
                let want = if is_last {
                    if want_logits {
                        WantOutput::Logits
                    } else {
                        WantOutput::Argmax
                    }
                } else {
                    WantOutput::None
                };
                let map_slice = suffix_img_idx_map
                    .as_ref()
                    .map(|m| &m[offset..offset + chunk_len]);
                let rx = self.enqueue_chunk(
                    slot.meta.slot_id,
                    &to_prefill[offset..offset + chunk_len],
                    map_slice,
                    enq_seq,
                    want,
                    self.has_mtp, // Sync MTP on multimodal prompts too so MTP-3 works!
                    Some(permit),
                )?;
                enq_seq += chunk_len;
                offset += chunk_len;
                pending.push_back((enq_seq, rx));
            }
            while let Some((done_seq, prx)) = pending.pop_front() {
                final_out = prx.recv().map_err(|_| "last stage mm prefill dropped".to_string())??;
                slot.meta.seq_len = done_seq;
                sl_tel.seq_len.store(done_seq, Ordering::Relaxed);
            }
            Ok(())
        })();

        // Free transient encoded image embeddings on GPU 0 if we encoded any new images
        if has_new_images {
            let (ctx, crx) = mpsc::sync_channel(1);
            let _ = self.stage_txs[0].send(StageMsg::ClearImages {
                slot_id: sid,
                reply: ctx,
            });
            let _ = crx.recv();
        }
        run_res?;
        sl_tel.phase.store(0, Ordering::Relaxed);

        let actual_prefilled = slot.meta.seq_len.saturating_sub(cached_tokens);
        self.telemetry
            .total_prefilled_tokens
            .fetch_add(actual_prefilled as u64, Ordering::Relaxed);

        if cancelled {
            if let Some(prefix) =
                Self::select_cancelled_prefix(&cache_key, &img_spans, slot.meta.seq_len)
            {
                slot.cache_state.live_tokens = prefix;
                slot.committed = true;
            } else {
                slot.cache_state.live_tokens.clear();
                slot.committed = false;
            }
            return Err("prefill cancelled: client disconnected".to_string());
        }

        slot.cache_state.live_tokens = cache_key;
        slot.committed = true;

        let prefill_ms = t0.elapsed().as_secs_f64() * 1000.0;
        self.telemetry
            .last_ttft_ms_x10
            .store((prefill_ms * 10.0) as u64, Ordering::Relaxed);
        if prefill_ms > 0.0 {
            let tps = (to_prefill.len() as f64) / (prefill_ms / 1000.0);
            self.telemetry
                .last_prefill_tps_x10
                .store((tps * 10.0) as u64, Ordering::Relaxed);
        }

        let (first_argmax, first_logits) = match final_out {
            StepOutput::Argmax(id) => (Some(id), None),
            StepOutput::Logits(v) => (None, Some(Arc::new(v))),
            _ => (None, None),
        };

        Ok(PrefillReady {
            first_argmax,
            first_logits,
            prefill_ms,
            cached_tokens,
            has_images: true,
            has_dflash: self.has_mtp,
            mtp_prime_row: 0,
        })
    }

    pub fn decode_from_prefilled<EosF, TokF>(
        &self,
        slot: &mut SlotLease,
        prompt_ids: &[i32],
        prefill: &PrefillReady,
        max_new: usize,
        params: &SamplingParams,
        is_eos: EosF,
        on_tokens: TokF,
    ) -> Result<GenerateOutput, String>
    where
        EosF: Fn(i32) -> bool,
        TokF: FnMut(&[i32]) -> bool,
    {
        self.decode_from_prefilled_jepa(
            slot,
            prompt_ids,
            prefill,
            max_new,
            params,
            None,
            is_eos,
            on_tokens,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn decode_from_prefilled_jepa<EosF, TokF>(
        &self,
        slot: &mut SlotLease,
        prompt_ids: &[i32],
        prefill: &PrefillReady,
        max_new: usize,
        params: &SamplingParams,
        jepa_mode_override: Option<JepaMode>,
        is_eos: EosF,
        mut on_tokens: TokF,
        mut on_jepa_step: Option<&mut dyn FnMut(&mut JepaDecodeTracker, usize) -> bool>,
    ) -> Result<GenerateOutput, String>
    where
        EosF: Fn(i32) -> bool,
        TokF: FnMut(&[i32]) -> bool,
    {
        let _decoder_guard = self.sched.enter_decoder();
        let mut rng_state = params
            .seed
            .unwrap_or_else(|| now_epoch_ms().wrapping_mul(6364136223846793005).wrapping_add(1));
        let mut gen_ids = Vec::with_capacity(max_new.min(4096));
        let mut recent = prompt_ids[prompt_ids.len().saturating_sub(64)..].to_vec();

        // Set up live JEPA decode tracker if a JEPA head is loaded and mode != Off
        let eff_jepa_mode = jepa_mode_override.unwrap_or_else(|| self.jepa.default_mode());
        let sid = slot.meta.slot_id;
        let mut jepa_tracker: Option<JepaDecodeTracker> = if eff_jepa_mode.is_active() {
            if let Some(head) = self.jepa.head() {
                let d = head.config.hidden_size;
                let (z_pm, z_pf) = self.jepa_taps[sid]
                    .get_prompt_anchor()
                    .unwrap_or_else(|| (vec![0.0f32; d], vec![0.0f32; d]));
                let mut prompt_in_think = false;
                for &tid in prompt_ids.iter().rev().take(64) {
                    if tid == NEMOCHONK_THINK_END_ID {
                        prompt_in_think = false;
                        break;
                    }
                    if tid == NEMOCHONK_THINK_START_ID {
                        prompt_in_think = true;
                        break;
                    }
                }
                self.jepa_taps[sid].set_decode_active(true);
                Some(JepaDecodeTracker::new(
                    head,
                    eff_jepa_mode,
                    max_new,
                    z_pm,
                    z_pf,
                    prompt_in_think,
                ))
            } else {
                None
            }
        } else {
            None
        };
        struct DecodeTapGuard<'a>(&'a JepaSlotTap, bool);
        impl<'a> Drop for DecodeTapGuard<'a> {
            fn drop(&mut self) {
                if self.1 {
                    self.0.set_decode_active(false);
                }
            }
        }
        let _jepa_decode_guard = DecodeTapGuard(&self.jepa_taps[sid], jepa_tracker.is_some());

        if max_new == 0 {
            return Ok(GenerateOutput {
                gen_ids,
                finish_reason: "length",
                prefill_ms: prefill.prefill_ms,
                spec_steps: 0,
                accepted_drafts: 0,
                cached_tokens: prefill.cached_tokens,
                jepa_label: None,
            });
        }

        let mut next_tok = if let Some(ref logits) = prefill.first_logits {
            sample_token_with_params(logits, &recent, params, &mut rng_state)
        } else if let Some(id) = prefill.first_argmax {
            id
        } else {
            return Err("PrefillReady has neither argmax nor logits".to_string());
        };

        let decode_t0 = Instant::now();
        let sl_tel = &self.telemetry.slots[self.tel_slot_offset + slot.meta.slot_id];
        sl_tel.phase.store(2, Ordering::Relaxed);
        sl_tel.cur_k.store(
            if self.has_mtp && prefill.has_dflash {
                MTP_DEFAULT_DEPTH
            } else {
                0
            },
            Ordering::Relaxed,
        );
        let finish_reason;
        let is_pure_greedy =
            params.is_greedy() && (params.repetition_penalty - 1.0).abs() <= 1e-4;
        let mut spec_steps = 0usize;
        let mut accepted_drafts = 0usize;
        // Online-JEPA replay labeling trackers (plan §1.3): client cancellations
        // and objective spiral breaks, consumed at the final GenerateOutput.
        let mut client_cancelled_any = false;
        let mut spiral_break: Option<u8> = None; // 1=jepa, 2=reserve

        // Adaptive MTP speculative decoding (greedy OR exact Leviathan stochastic rejection on GPU!)
        let use_mtp = self.has_mtp
            && prefill.has_dflash
            && max_new >= 2
            && slot.meta.seq_len + MTP_MAX_VERIFY + 2 < self.max_seq_per_slot;

        if use_mtp {
            // Emit the first token sampled right after prefill
            if is_eos(next_tok) {
                finish_reason = "stop";
            } else {
                gen_ids.push(next_tok);
                recent.push(next_tok);
                if recent.len() > 64 {
                    recent.remove(0);
                }
                if let Some(tr) = jepa_tracker.as_mut() {
                    tr.observe_token(next_tok);
                }
                self.telemetry
                    .total_generated_tokens
                    .fetch_add(1, Ordering::Relaxed);
                let keep_going = on_tokens(&[next_tok]);
                if !keep_going {
                    finish_reason = "stop";
                    client_cancelled_any = true;
                } else if gen_ids.len() >= max_new {
                    finish_reason = "length";
                } else {
                    // Start at K=3; expands to K=4 on ultra-high-acceptance code/repetition!
                    let mut ema_acc = 2.0f64;
                    let mut ema_rej = 1.0f64;
                    let mut cur_k = choose_adaptive_k(ema_acc, ema_rej);
                    sl_tel.cur_k.store(cur_k, Ordering::Relaxed);

                    // Initial MTP draft: feed (first_tok, H_target[L-1]) -> [d1..d_k]
                    let init_stoch = if !params.is_greedy() {
                        Some(make_gpu_sample_cfg(
                            params,
                            &recent,
                            &mut rng_state,
                            cur_k,
                            false,
                            [0; MTP_MAX_DEPTH],
                        ))
                    } else {
                        None
                    };
                    let mut drafts = self.mtp_draft(
                        slot.meta.slot_id,
                        &[next_tok],
                        false,
                        cur_k,
                        init_stoch,
                    )?;
                    let mut cur_base = next_tok;
                    let mut prev_accept: i32 = 0;

                    loop {
                        let s_ver = cur_k + 1;
                        if slot.meta.seq_len + MTP_MAX_VERIFY + 2 >= self.max_seq_per_slot {
                            if prev_accept > 0 {
                                self.commit_spec(
                                    slot.meta.slot_id,
                                    (prev_accept - 1) as usize,
                                    slot.meta.seq_len,
                                    Vec::new(),
                                )?;
                            }
                            finish_reason = "length";
                            break;
                        }

                        let mut verify_toks = [0i32; MTP_MAX_VERIFY];
                        verify_toks[0] = cur_base;
                        for i in 0..cur_k {
                            verify_toks[1 + i] = drafts[i];
                        }

                        let (want_step, sample_cfg) = if is_pure_greedy {
                            (WantOutput::Argmax, None)
                        } else {
                            let scfg = make_gpu_sample_cfg(
                                params,
                                &recent,
                                &mut rng_state,
                                s_ver,
                                !params.is_greedy(),
                                drafts,
                            );
                            (WantOutput::GpuSample(scfg), Some(scfg))
                        };

                        let fused_plan = Some(FusedDraftPlan {
                            verify_toks,
                            s: s_ver,
                            ema_acc,
                            ema_rej,
                            max_emit: max_new - gen_ids.len(),
                            eos_id: NEMOCHONK_EOS_ID,
                            seq_len_before: slot.meta.seq_len,
                            max_seq: self.max_seq_per_slot,
                            sample_cfg,
                        });

                        let v_out = self.run_verify(
                            slot.meta.slot_id,
                            s_ver,
                            verify_toks,
                            slot.meta.seq_len,
                            prev_accept,
                            want_step,
                            fused_plan,
                        )?;
                        spec_steps += 1;

                        let mut precomputed_next: Option<([i32; MTP_MAX_DEPTH], usize)> = None;
                        let (target_toks, a): ([i32; MTP_MAX_VERIFY], usize) = match v_out {
                            StepOutput::VerifyAndDraft {
                                target_toks,
                                accepted_count,
                                next_drafts,
                                next_k,
                            } => {
                                if let Some(nd) = next_drafts {
                                    precomputed_next = Some((nd, next_k));
                                }
                                (target_toks, accepted_count)
                            }
                            StepOutput::VerifyArgmax(arr) => {
                                let mut acc = 0usize;
                                while acc < cur_k && drafts[acc] == arr[acc] {
                                    acc += 1;
                                }
                                (arr, acc)
                            }
                            StepOutput::VerifyLogits(all_logits) => {
                                let v_size = self.config.vocab_size;
                                let mut arr = [0i32; MTP_MAX_VERIFY];
                                let mut tmp_recent = recent.clone();
                                for i in 0..s_ver {
                                    let row = &all_logits[i * v_size..(i + 1) * v_size];
                                    let tok = sample_token_with_params(
                                        row,
                                        &tmp_recent,
                                        params,
                                        &mut rng_state,
                                    );
                                    arr[i] = tok;
                                    if i < cur_k && tok == drafts[i] {
                                        tmp_recent.push(tok);
                                        if tmp_recent.len() > 64 {
                                            tmp_recent.remove(0);
                                        }
                                    } else {
                                        break;
                                    }
                                }
                                let mut acc = 0usize;
                                while acc < cur_k && drafts[acc] == arr[acc] {
                                    acc += 1;
                                }
                                (arr, acc)
                            }
                            _ => return Err("unexpected run_verify output".to_string()),
                        };

                        let n_adv = a + 1; // 1..=(cur_k + 1) verified tokens
                        let mut emitted = [0i32; MTP_MAX_VERIFY];
                        for i in 0..a {
                            emitted[i] = drafts[i];
                        }
                        emitted[a] = target_toks[a];

                        // Emit accepted + bonus tokens one by one, handling EOS / max_new / cancel cleanly
                        let mut stopped_at: Option<(usize, &'static str)> = None;
                        let mut client_cancelled = false;
                        let mut pushed_this_step = 0usize;
                        for k in 0..n_adv {
                            let tok = emitted[k];
                            if is_eos(tok) {
                                stopped_at = Some((k, "stop"));
                                break;
                            }
                            gen_ids.push(tok);
                            pushed_this_step += 1;
                            recent.push(tok);
                            if recent.len() > 64 {
                                recent.remove(0);
                            }
                            self.telemetry
                                .total_generated_tokens
                                .fetch_add(1, Ordering::Relaxed);
                            if !on_tokens(&[tok]) {
                                stopped_at = Some((k, "stop"));
                                client_cancelled = true;
                                client_cancelled_any = true;
                                break;
                            }
                            if gen_ids.len() >= max_new {
                                stopped_at = Some((k, "length"));
                                break;
                            }
                        }
                        accepted_drafts += pushed_this_step.saturating_sub(1);

                        if let Some((stop_k, reason)) = stopped_at {
                            if client_cancelled && precomputed_next.is_some() {
                                // Stage 3 already advanced MTP past_len for the full step -> invalidate prefix cache cleanly
                                slot.cache_state.live_tokens.clear();
                                slot.committed = false;
                            } else {
                                let committed_n = stop_k + 1;
                                slot.meta.seq_len += committed_n;
                                slot.cache_state
                                    .live_tokens
                                    .extend_from_slice(&verify_toks[..committed_n]);
                                self.commit_spec(
                                    slot.meta.slot_id,
                                    stop_k,
                                    slot.meta.seq_len,
                                    verify_toks[1..committed_n].to_vec(),
                                )?;
                            }
                            finish_reason = reason;
                            break;
                        }

                        // Update geometric-MLE EMA and adaptive K
                        ema_acc = ema_acc * 0.85 + (a as f64);
                        ema_rej = ema_rej * 0.85 + if a < cur_k { 1.0 } else { 0.0 };

                        slot.meta.seq_len += n_adv;
                        slot.cache_state
                            .live_tokens
                            .extend_from_slice(&verify_toks[..n_adv]);
                        prev_accept = n_adv as i32;
                        cur_base = emitted[n_adv - 1];

                        // Native Latent JEPA monitoring, Bo2 pruning, and Spiral-Breaker [/THINK] injection!
                        let mut jepa_cancelled = false;
                        let mut spiral_dec = SpiralDecision::Continue;
                        if let Some(tr) = jepa_tracker.as_mut() {
                            let mut row_i = 0usize;
                            self.jepa_taps[sid].consume_decode_rows(n_adv, |m_row, f_row| {
                                tr.observe_token(emitted[row_i]);
                                tr.accumulate_latent(m_row, f_row);
                                row_i += 1;
                            });
                            while row_i < n_adv {
                                tr.observe_token(emitted[row_i]);
                                row_i += 1;
                            }
                            if let Some(cb) = on_jepa_step.as_deref_mut() {
                                if !cb(tr, gen_ids.len()) {
                                    jepa_cancelled = true;
                                }
                            }
                            if !jepa_cancelled {
                                spiral_dec = tr.maybe_check_spiral(gen_ids.len(), &self.jepa.telemetry);
                            }
                        }

                        if jepa_cancelled {
                            if precomputed_next.is_some() {
                                slot.cache_state.live_tokens.clear();
                                slot.committed = false;
                            } else {
                                self.commit_spec(
                                    slot.meta.slot_id,
                                    n_adv - 1,
                                    slot.meta.seq_len,
                                    verify_toks[1..n_adv].to_vec(),
                                )?;
                            }
                            finish_reason = "stop";
                            break;
                        }

                        if let SpiralDecision::RewindToPeak {
                            peak_gen_len, ..
                        } = spiral_dec
                        {
                            if peak_gen_len < gen_ids.len() {
                                // B2 Latent Rewind (0 extra VRAM, 100% bit-exact KV+GDP rollback via prefill_only!)
                                gen_ids.truncate(peak_gen_len);
                                recent.clear();
                                let tail_lo = gen_ids.len().saturating_sub(64);
                                recent.extend_from_slice(&gen_ids[tail_lo..]);
                                let mut rewind_prefix = Vec::with_capacity(prompt_ids.len() + gen_ids.len());
                                rewind_prefix.extend_from_slice(prompt_ids);
                                rewind_prefix.extend_from_slice(&gen_ids);
                                self.reset_slot(&mut slot.meta)?;
                                slot.cache_state.live_tokens.clear();
                                slot.committed = false;
                                slot.prefix_match = PrefixMatch::None;
                                let want_l = !params.is_greedy() || (params.repetition_penalty - 1.0).abs() > 1e-4;
                                let rew_pre = self.prefill_only(slot, &rewind_prefix, want_l)?;
                                if let Some(tr) = jepa_tracker.as_mut() {
                                    tr.apply_rewind(&self.jepa.telemetry);
                                    rng_state ^= 0x9E37_79B9_7F4A_7C15u64
                                        .wrapping_mul((tr.rewinds_used as u64) + 1);
                                }
                                let rew_tok = if let Some(ref logits) = rew_pre.first_logits {
                                    sample_token_with_params(logits, &recent, params, &mut rng_state)
                                } else if let Some(id) = rew_pre.first_argmax {
                                    id
                                } else {
                                    NEMOCHONK_THINK_END_ID
                                };
                                if is_eos(rew_tok) {
                                    finish_reason = "stop";
                                    break;
                                }
                                gen_ids.push(rew_tok);
                                recent.push(rew_tok);
                                if recent.len() > 64 {
                                    recent.remove(0);
                                }
                                if let Some(tr) = jepa_tracker.as_mut() {
                                    tr.observe_token(rew_tok);
                                }
                                cur_k = choose_adaptive_k(ema_acc, ema_rej);
                                let next_stoch = if !params.is_greedy() {
                                    Some(make_gpu_sample_cfg(
                                        params,
                                        &recent,
                                        &mut rng_state,
                                        cur_k,
                                        false,
                                        [0; MTP_MAX_DEPTH],
                                    ))
                                } else {
                                    None
                                };
                                drafts = self.mtp_draft(
                                    slot.meta.slot_id,
                                    &[rew_tok],
                                    false,
                                    cur_k,
                                    next_stoch,
                                )?;
                                cur_base = rew_tok;
                                prev_accept = 0;
                                sl_tel.cur_k.store(cur_k, Ordering::Relaxed);
                                continue;
                            }
                        }

                        if spiral_dec != SpiralDecision::Continue
                            && gen_ids.len() + 2 < max_new
                            && slot.meta.seq_len + 4 < self.max_seq_per_slot
                        {
                            spiral_break = Some(if spiral_dec == SpiralDecision::BreakByReserve {
                                2
                            } else {
                                1
                            });
                            // Exact KV + MTP-aligned forced [/THINK] injection:
                            // 1) Commit speculative target state up to `slot.meta.seq_len`
                            let mtp_tail = if precomputed_next.is_some() {
                                Vec::new()
                            } else {
                                verify_toks[1..n_adv].to_vec()
                            };
                            self.commit_spec(
                                slot.meta.slot_id,
                                n_adv - 1,
                                slot.meta.seq_len,
                                mtp_tail,
                            )?;
                            // 2) Run target on `cur_base` (`emitted[n_adv - 1]`) so H[cur_base] is computed
                            let _ = self.run_chunk(
                                slot.meta.slot_id,
                                &[cur_base],
                                None,
                                slot.meta.seq_len,
                                WantOutput::Argmax,
                                precomputed_next.is_none(),
                            )?;
                            slot.meta.seq_len += 1;
                            slot.cache_state.live_tokens.push(cur_base);
                            if precomputed_next.is_some() && self.has_mtp {
                                self.save_mtp_last_h(slot.meta.slot_id)?;
                            }
                            // 3) Emit forced [/THINK] (token 35)
                            let close_tok = NEMOCHONK_THINK_END_ID;
                            gen_ids.push(close_tok);
                            recent.push(close_tok);
                            if recent.len() > 64 {
                                recent.remove(0);
                            }
                            if let Some(tr) = jepa_tracker.as_mut() {
                                tr.observe_token(close_tok);
                            }
                            self.telemetry
                                .total_generated_tokens
                                .fetch_add(1, Ordering::Relaxed);
                            if !on_tokens(&[close_tok]) {
                                finish_reason = "stop";
                                client_cancelled_any = true;
                                break;
                            }
                            if gen_ids.len() >= max_new {
                                finish_reason = "length";
                                break;
                            }
                            // 4) Fresh MTP drafts conditioned on (H[cur_base], [/THINK]) and resume full MTP-3!
                            cur_k = choose_adaptive_k(ema_acc, ema_rej);
                            let next_stoch = if !params.is_greedy() {
                                Some(make_gpu_sample_cfg(
                                    params,
                                    &recent,
                                    &mut rng_state,
                                    cur_k,
                                    false,
                                    [0; MTP_MAX_DEPTH],
                                ))
                            } else {
                                None
                            };
                            drafts = self.mtp_draft(
                                slot.meta.slot_id,
                                &[close_tok],
                                false,
                                cur_k,
                                next_stoch,
                            )?;
                            cur_base = close_tok;
                            prev_accept = 0;
                            sl_tel.cur_k.store(cur_k, Ordering::Relaxed);
                            continue;
                        }

                        if let Some((nd, nk)) = precomputed_next {
                            drafts = nd;
                            cur_k = nk;
                        } else {
                            cur_k = choose_adaptive_k(ema_acc, ema_rej);
                            let next_stoch = if !params.is_greedy() {
                                Some(make_gpu_sample_cfg(
                                    params,
                                    &recent,
                                    &mut rng_state,
                                    cur_k,
                                    false,
                                    [0; MTP_MAX_DEPTH],
                                ))
                            } else {
                                None
                            };
                            drafts = self.mtp_draft(
                                slot.meta.slot_id,
                                &emitted[..n_adv],
                                true,
                                cur_k,
                                next_stoch,
                            )?;
                        }
                        sl_tel.cur_k.store(cur_k, Ordering::Relaxed);
                    }
                }
            }
        } else {
            loop {
                if is_eos(next_tok) {
                    finish_reason = "stop";
                    break;
                }
                gen_ids.push(next_tok);
                recent.push(next_tok);
                if recent.len() > 64 {
                    recent.remove(0);
                }
                self.telemetry
                    .total_generated_tokens
                    .fetch_add(1, Ordering::Relaxed);

                if !on_tokens(&[next_tok]) {
                    finish_reason = "stop";
                    client_cancelled_any = true;
                    break;
                }
                if gen_ids.len() >= max_new || slot.meta.seq_len + 1 >= self.max_seq_per_slot {
                    finish_reason = "length";
                    break;
                }

                let want_s1 = if is_pure_greedy {
                    WantOutput::Argmax
                } else {
                    WantOutput::GpuSample(make_gpu_sample_cfg(
                        params,
                        &recent,
                        &mut rng_state,
                        1,
                        false,
                        [0; MTP_MAX_DEPTH],
                    ))
                };
                let step_out = self.run_chunk(
                    slot.meta.slot_id,
                    &[next_tok],
                    None,
                    slot.meta.seq_len,
                    want_s1,
                    self.has_mtp,
                )?;
                slot.meta.seq_len += 1;
                slot.cache_state.live_tokens.push(next_tok);

                let mut s1_force_close = false;
                let mut s1_jepa_cancel = false;
                if let Some(tr) = jepa_tracker.as_mut() {
                    tr.observe_token(next_tok);
                    self.jepa_taps[sid].consume_decode_rows(1, |m_row, f_row| {
                        tr.accumulate_latent(m_row, f_row);
                    });
                    if let Some(cb) = on_jepa_step.as_deref_mut() {
                        if !cb(tr, gen_ids.len()) {
                            s1_jepa_cancel = true;
                        }
                    }
                    if !s1_jepa_cancel {
                        let s1_dec = tr.maybe_check_spiral(gen_ids.len(), &self.jepa.telemetry);
                        if let SpiralDecision::RewindToPeak { peak_gen_len, .. } = s1_dec {
                            if peak_gen_len < gen_ids.len() {
                                gen_ids.truncate(peak_gen_len);
                                recent.clear();
                                let tail_lo = gen_ids.len().saturating_sub(64);
                                recent.extend_from_slice(&gen_ids[tail_lo..]);
                                let mut rewind_prefix = Vec::with_capacity(prompt_ids.len() + gen_ids.len());
                                rewind_prefix.extend_from_slice(prompt_ids);
                                rewind_prefix.extend_from_slice(&gen_ids);
                                self.reset_slot(&mut slot.meta)?;
                                slot.cache_state.live_tokens.clear();
                                slot.committed = false;
                                slot.prefix_match = PrefixMatch::None;
                                let want_l = !params.is_greedy() || (params.repetition_penalty - 1.0).abs() > 1e-4;
                                let rew_pre = self.prefill_only(slot, &rewind_prefix, want_l)?;
                                tr.apply_rewind(&self.jepa.telemetry);
                                rng_state ^= 0x9E37_79B9_7F4A_7C15u64
                                    .wrapping_mul((tr.rewinds_used as u64) + 1);
                                next_tok = if let Some(ref logits) = rew_pre.first_logits {
                                    sample_token_with_params(logits, &recent, params, &mut rng_state)
                                } else if let Some(id) = rew_pre.first_argmax {
                                    id
                                } else {
                                    NEMOCHONK_THINK_END_ID
                                };
                                continue;
                            }
                        } else if s1_dec == SpiralDecision::BreakByJepa {
                            s1_force_close = true;
                            spiral_break = Some(1);
                        } else if s1_dec == SpiralDecision::BreakByReserve {
                            s1_force_close = true;
                            spiral_break = Some(2);
                        }
                    }
                }
                if s1_jepa_cancel {
                    finish_reason = "stop";
                    break;
                }

                next_tok = if s1_force_close {
                    NEMOCHONK_THINK_END_ID
                } else {
                    match step_out {
                        StepOutput::Argmax(id) => id,
                        StepOutput::Logits(logits) => {
                            sample_token_with_params(&logits, &recent, params, &mut rng_state)
                        }
                        _ => return Err("missing decode step output".to_string()),
                    }
                };
            }
        }

        let decode_s = decode_t0.elapsed().as_secs_f64();
        sl_tel.seq_len.store(slot.meta.seq_len, Ordering::Relaxed);
        sl_tel.phase.store(0, Ordering::Relaxed);
        if decode_s > 0.0 && !gen_ids.is_empty() {
            let tps = (gen_ids.len() as f64) / decode_s;
            self.telemetry
                .last_decode_tps_x10
                .store((tps * 10.0) as u64, Ordering::Relaxed);
            sl_tel.decode_tps_x10.store((tps * 10.0) as u64, Ordering::Relaxed);
        }
        if spec_steps > 0 {
            self.telemetry
                .dflash2_steps
                .fetch_add(spec_steps as u64, Ordering::Relaxed);
            self.telemetry
                .dflash2_accepted_drafts
                .fetch_add(accepted_drafts as u64, Ordering::Relaxed);
        }

        // Online-JEPA replay labeling: populate ONLY when a JEPA head was
        // loaded (tracker exists) — mean-pooled latents + §1.3 label signals + B3 zero-label SSL.
        let jepa_label = jepa_tracker.as_ref().map(|tr| {
            if tr.rewinds_used > 0 && tr.closed_think && finish_reason == "stop" {
                self.jepa.telemetry.rewinds_rescued.fetch_add(1, Ordering::Relaxed);
            }
            let z_lbl_spi = tr.zero_label_spiral_label();
            if z_lbl_spi.is_some() {
                self.jepa.telemetry.ssl_zero_label_steps.fetch_add(1, Ordering::Relaxed);
            }
            let (z_tm, z_tf, z_wm, z_wf) = tr.latent_snapshots();
            JepaCompletionLabel {
                finish_reason: finish_reason.to_string(),
                gen_tokens: gen_ids.len(),
                max_new,
                think_tokens: tr.think_tokens,
                closed_think: tr.closed_think,
                in_think: tr.in_think,
                spiral_break,
                client_cancelled: client_cancelled_any,
                zero_label_spiral: z_lbl_spi,
                z_prompt_mid: Some(tr.z_prompt_mid.clone()),
                z_prompt_fin: Some(tr.z_prompt_fin.clone()),
                z_think_mid: Some(z_tm),
                z_think_fin: Some(z_tf),
                z_win_mid: Some(z_wm),
                z_win_fin: Some(z_wf),
            }
        });

        Ok(GenerateOutput {
            gen_ids,
            finish_reason,
            prefill_ms: prefill.prefill_ms,
            spec_steps,
            accepted_drafts,
            cached_tokens: prefill.cached_tokens,
            jepa_label,
        })
    }

    pub fn generate_slot<EosF, TokF>(
        &self,
        slot: &mut SlotLease,
        prompt_ids: &[i32],
        max_new: usize,
        params: &SamplingParams,
        is_eos: EosF,
        on_tokens: TokF,
    ) -> Result<GenerateOutput, String>
    where
        EosF: Fn(i32) -> bool,
        TokF: FnMut(&[i32]) -> bool,
    {
        let want_logits = !params.is_greedy() || (params.repetition_penalty - 1.0).abs() > 1e-4;
        let pre = self.prefill_only(slot, prompt_ids, want_logits)?;
        self.decode_from_prefilled(slot, prompt_ids, &pre, max_new, params, is_eos, on_tokens)
    }

    pub fn generate_slot_multimodal<EosF, TokF>(
        &self,
        slot: &mut SlotLease,
        prompt_ids: &[i32],
        images: &[PreparedPixtralImage],
        max_new: usize,
        params: &SamplingParams,
        is_eos: EosF,
        on_tokens: TokF,
    ) -> Result<GenerateOutput, String>
    where
        EosF: Fn(i32) -> bool,
        TokF: FnMut(&[i32]) -> bool,
    {
        self.generate_slot_multimodal_cancellable(
            slot,
            prompt_ids,
            images,
            max_new,
            params,
            is_eos,
            on_tokens,
            || false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn generate_slot_multimodal_cancellable<EosF, TokF, CancelF>(
        &self,
        slot: &mut SlotLease,
        prompt_ids: &[i32],
        images: &[PreparedPixtralImage],
        max_new: usize,
        params: &SamplingParams,
        is_eos: EosF,
        on_tokens: TokF,
        is_cancelled: CancelF,
    ) -> Result<GenerateOutput, String>
    where
        EosF: Fn(i32) -> bool,
        TokF: FnMut(&[i32]) -> bool,
        CancelF: FnMut() -> bool,
    {
        let want_logits = !params.is_greedy() || (params.repetition_penalty - 1.0).abs() > 1e-4;
        let pre = self.prefill_only_multimodal_cancellable(
            slot,
            prompt_ids,
            images,
            want_logits,
            is_cancelled,
        )?;
        self.decode_from_prefilled(slot, prompt_ids, &pre, max_new, params, is_eos, on_tokens)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn generate_slot_multimodal_cancellable_jepa<EosF, TokF, CancelF>(
        &self,
        slot: &mut SlotLease,
        prompt_ids: &[i32],
        images: &[PreparedPixtralImage],
        max_new: usize,
        params: &SamplingParams,
        jepa_mode_override: Option<JepaMode>,
        is_eos: EosF,
        on_tokens: TokF,
        is_cancelled: CancelF,
        on_jepa_step: Option<&mut dyn FnMut(&mut JepaDecodeTracker, usize) -> bool>,
    ) -> Result<GenerateOutput, String>
    where
        EosF: Fn(i32) -> bool,
        TokF: FnMut(&[i32]) -> bool,
        CancelF: FnMut() -> bool,
    {
        let want_logits = !params.is_greedy() || (params.repetition_penalty - 1.0).abs() > 1e-4;
        let pre = self.prefill_only_multimodal_cancellable(
            slot,
            prompt_ids,
            images,
            want_logits,
            is_cancelled,
        )?;
        self.decode_from_prefilled_jepa(
            slot,
            prompt_ids,
            &pre,
            max_new,
            params,
            jepa_mode_override,
            is_eos,
            on_tokens,
            on_jepa_step,
        )
    }

    pub fn read_expert_hist(&self) -> Result<Vec<(usize, Vec<u32>)>, String> {
        let mut all = Vec::new();
        for st in 0..self.num_stages {
            let (tx, rx) = mpsc::sync_channel(1);
            self.stage_txs[st]
                .send(StageMsg::ReadExpertHist { reply: tx })
                .map_err(|_| format!("stage {} closed", st))?;
            let part = rx.recv().map_err(|_| format!("stage {} hist dropped", st))??;
            all.extend(part);
        }
        all.sort_by_key(|(layer_idx, _)| *layer_idx);
        Ok(all)
    }

    pub fn reset_telemetry(&self) -> Result<(), String> {
        self.telemetry.reset_counters();
        for st in 0..self.num_stages {
            let (tx, rx) = mpsc::sync_channel(1);
            self.stage_txs[st]
                .send(StageMsg::ResetExpertHist { reply: tx })
                .map_err(|_| format!("stage {} closed", st))?;
            rx.recv().map_err(|_| format!("stage {} reset hist dropped", st))??;
        }
        Ok(())
    }
}

impl Drop for NemoChonkPipeline {
    fn drop(&mut self) {
        for tx in &self.stage_txs {
            let _ = tx.send(StageMsg::Shutdown);
        }
        for h in self._workers.drain(..) {
            let _ = h.join();
        }
    }
}

fn stage_worker_loop(
    mut stage: NemoChonkStage,
    rx: mpsc::Receiver<StageMsg>,
    prev_link: Option<Arc<XferLink>>,
    next_link: Option<Arc<XferLink>>,
    cfg: NemoChonkConfig,
    telemetry: Arc<LiveTelemetry>,
    jepa_taps: Arc<Vec<JepaSlotTap>>,
) {
    let _ = set_device(stage.dev);
    let _ = stage.stream.activate();
    let h_res = cfg.residual.wide_residual.num_residuals;
    let d = cfg.dim;
    let rms_eps = cfg.norm_eps.unwrap_or(1e-5) as f32;
    let is_last_stage = stage.stage_idx + 1 == stage.num_stages;
    // Exact midpoint stage (slot 38 exit = 21/40 blocks): Stage 0 for 2x PP2, Stage 1 for PP4
    let is_mid_stage = stage.num_stages >= 2 && stage.stage_idx + 1 == (stage.num_stages / 2);
    // Lazily allocated CPU staging buffer for last_stage JEPA final-hidden D2H (0 bytes when off)
    let mut jepa_fin_buf: Vec<u16> = Vec::new();
    // Pinned host staging buffer (256 bytes = 64 i32s):
    // [0..2]=past_len[2], [2..4]=prev_accept[2], [4..20]=tokens[16],
    // [20..36]=argmax_out[16], [36..44]=mtp_past[8]
    let h_scalars = HostPinnedBuf::alloc(1024).expect("alloc pinned scalars");

    while let Ok(msg) = rx.recv() {
        match msg {
            StageMsg::Shutdown => break,
            StageMsg::ResetSlot { slot_id, reply } => {
                let res = set_device(stage.dev)
                    .and_then(|_| stage.stream.activate())
                    .and_then(|_| {
                        stage.slots[slot_id].reset()?;
                        if let Some(ms) = stage.mtp_slots.get_mut(slot_id) {
                            ms.reset()?;
                        }
                        Ok(())
                    });
                let _ = reply.send(res);
            }
            StageMsg::CloneSlot {
                src_slot,
                dst_slot,
                reply,
            } => {
                let res = set_device(stage.dev)
                    .and_then(|_| stage.stream.activate())
                    .and_then(|_| {
                        if src_slot == dst_slot {
                            return Ok(());
                        }
                        let (src, dst) = if src_slot < dst_slot {
                            let (left, right) = stage.slots.split_at_mut(dst_slot);
                            (&left[src_slot], &mut right[0])
                        } else {
                            let (left, right) = stage.slots.split_at_mut(src_slot);
                            (&right[0], &mut left[dst_slot])
                        };
                        src.copy_to(dst, &cfg)?;
                        if !stage.mtp_slots.is_empty() {
                            let (msrc, mdst) = if src_slot < dst_slot {
                                let (left, right) = stage.mtp_slots.split_at_mut(dst_slot);
                                (&left[src_slot], &mut right[0])
                            } else {
                                let (left, right) = stage.mtp_slots.split_at_mut(src_slot);
                                (&right[0], &mut left[dst_slot])
                            };
                            msrc.copy_to(mdst, &cfg)?;
                        }
                        stage.stream.sync()
                    });
                let _ = reply.send(res);
            }
            StageMsg::CommitSpec {
                slot_id,
                step_idx,
                new_past_len,
                mtp_tail_tokens,
                reply,
            } => {
                let res = set_device(stage.dev)
                    .and_then(|_| stage.stream.activate())
                    .and_then(|_| {
                        stage.slots[slot_id].commit_spec(step_idx, &cfg)?;
                        stage.slots[slot_id].past_len = new_past_len;
                        if is_last_stage {
                            if let (Some(mtp), Some(mtp_sc), Some(tail)) = (
                                stage.mtp.as_ref(),
                                stage.mtp_scratch.as_ref(),
                                mtp_tail_tokens.as_ref(),
                            ) {
                                let fh_ptr = stage.mtp_slots[slot_id].h_verify.ptr;
                                let h_last_ptr = stage.mtp_slots[slot_id].h_last_target.ptr;
                                if !tail.is_empty() {
                                    let t_bytes = unsafe {
                                        std::slice::from_raw_parts(
                                            tail.as_ptr() as *const u8,
                                            tail.len() * 4,
                                        )
                                    };
                                    mtp_sc.d_tok_ids.copy_from_host_async(t_bytes)?;
                                    let side = stage.side_exec();
                                    let cur_past = stage.mtp_slots[slot_id].past_len;
                                    run_mtp_forward(
                                        &stage.cublas,
                                        mtp,
                                        &stage.mtp_slots[slot_id],
                                        mtp_sc,
                                        &stage.scratch,
                                        mtp_sc.d_tok_ids.ptr as *const i32,
                                        fh_ptr,
                                        mtp_sc.out_h.ptr,
                                        tail.len(),
                                        cur_past,
                                        None,
                                        Some(&side),
                                        &cfg,
                                    )?;
                                    stage.mtp_slots[slot_id].past_len += tail.len();
                                }
                                let src_last = unsafe {
                                    (fh_ptr as *const u8).add(step_idx * d * 2) as *const _
                                };
                                check(
                                    unsafe {
                                        breadgin_memcpy_d2d_async(
                                            h_last_ptr,
                                            src_last,
                                            d * 2,
                                        )
                                    },
                                    "nc_mtp_save_last_h",
                                )?;
                            }
                        }
                        stage.stream.sync()
                    });
                let _ = reply.send(res);
            }
            StageMsg::SaveMtpLastH { slot_id, reply } => {
                let res = set_device(stage.dev)
                    .and_then(|_| stage.stream.activate())
                    .and_then(|_| {
                        if is_last_stage {
                            if let (Some(fh), Some(ms)) =
                                (stage.d_final_h.as_ref(), stage.mtp_slots.get(slot_id))
                            {
                                check(
                                    unsafe {
                                        breadgin_memcpy_d2d_async(
                                            ms.h_last_target.ptr,
                                            fh.ptr,
                                            d * 2,
                                        )
                                    },
                                    "nc_save_mtp_last_h",
                                )?;
                                stage.stream.sync()?;
                            }
                        }
                        Ok(())
                    });
                let _ = reply.send(res);
            }
            StageMsg::MtpDraft {
                slot_id,
                feed_tokens,
                from_verify_h,
                k,
                stochastic,
                reply,
            } => {
                let res = run_mtp_draft_on_stage3(
                    &mut stage,
                    slot_id,
                    &feed_tokens,
                    from_verify_h,
                    k,
                    stochastic.as_ref(),
                    &h_scalars,
                    &cfg,
                    &telemetry,
                )
                .map(StepOutput::Drafts);
                let _ = reply.send(res);
            }
            StageMsg::RunVerify {
                slot_id,
                buf_idx,
                s,
                tokens,
                past_len,
                prev_accept,
                want_output,
                fused_draft,
                reply,
                next_ready,
                prev_ready,
            } => {
                let mut got_prev = false;
                let mut acquired_next = false;
                let res: Result<StepOutput, String> = (|| {
                    let t_st = Instant::now();
                    let sa = &telemetry.stages[stage.tel_stage_idx];
                    sa.phase.store(2, Ordering::Relaxed);
                    sa.last_batch_s.store(s, Ordering::Relaxed);
                    sa.last_active_ms.store(now_epoch_ms(), Ordering::Relaxed);
                    set_device(stage.dev)?;
                    stage.stream.activate()?;
                    let stream_bytes = s * h_res * d * 2;
                    let sc_ptr = h_scalars.ptr as *mut i32;

                    unsafe {
                        *sc_ptr.add(0) = past_len as i32;
                        *sc_ptr.add(2) = prev_accept;
                    }
                    check(
                        unsafe { breadgin_memcpy_h2d_async(stage.d_past_len.ptr, sc_ptr as *const _, 4) },
                        "nc_v_past_h2d",
                    )?;
                    check(
                        unsafe {
                            breadgin_memcpy_h2d_async(
                                stage.d_prev_accept.ptr,
                                sc_ptr.add(2) as *const _,
                                4,
                            )
                        },
                        "nc_v_pa_h2d",
                    )?;

                    if stage.stage_idx == 0 {
                        let toks = tokens.ok_or("stage 0 verify missing tokens")?;
                        for i in 0..s {
                            unsafe { *sc_ptr.add(4 + i) = toks[i]; }
                        }
                        let d_tok = stage.d_tokens.as_ref().unwrap();
                        check(
                            unsafe {
                                breadgin_memcpy_h2d_async(d_tok.ptr, sc_ptr.add(4) as *const _, s * 4)
                            },
                            "nc_v_toks_h2d",
                        )?;
                    } else {
                        if let Some(prev_rx) = prev_ready {
                            prev_rx
                                .recv()
                                .map_err(|_| format!("stage {} prev closed", stage.stage_idx))??;
                            got_prev = true;
                        }
                        let plink = prev_link.as_ref().unwrap();
                        check(
                            unsafe {
                                breadgin_memcpy_h2d_async(
                                    stage.d_streams.ptr,
                                    plink.bufs[buf_idx].ptr,
                                    stream_bytes,
                                )
                            },
                            "nc_v_stage_h2d",
                        )?;
                    }

                    let g_idx = s - 1;
                    let need_argmax = is_last_stage && want_output.is_argmax();
                    let need_capture = {
                        let sc = &stage.slots[slot_id];
                        if need_argmax {
                            sc.graph_verify_argmax[g_idx].is_none()
                        } else {
                            sc.graph_verify_logits[g_idx].is_none()
                        }
                    };
                    if need_capture {
                        stage.stream.sync()?;
                        let side = stage.side_exec();
                        let graph = capture_graph(&stage.stream, || {
                            if stage.stage_idx == 0 {
                                let d_tok = stage.d_tokens.as_ref().unwrap();
                                let emb = stage.tok_embeddings.as_ref().unwrap();
                                let emb_tmp = stage.d_embed_tmp.as_ref().unwrap();
                                check(
                                    unsafe {
                                        breadgin_embedding_bf16(
                                            emb.ptr,
                                            d_tok.ptr as *const i32,
                                            emb_tmp.ptr,
                                            s as i32,
                                            d as i32,
                                        )
                                    },
                                    "nc_v_emb_g",
                                )?;
                                check(
                                    unsafe {
                                        breadgin_mhc_expand_bf16(
                                            emb_tmp.ptr,
                                            stage.d_streams.ptr,
                                            s as i32,
                                            h_res as i32,
                                            d as i32,
                                        )
                                    },
                                    "nc_v_expand_g",
                                )?;
                            }
                            let slot_states = &stage.slots[slot_id].states;
                            for (blk, st) in stage.blocks.iter().zip(slot_states.iter()) {
                                run_block_forward_spec_dev(
                                    &stage.cublas,
                                    blk,
                                    st,
                                    &stage.scratch,
                                    &stage.d_streams,
                                    s,
                                    &stage.d_past_len,
                                    &stage.d_prev_accept,
                                    Some(&side),
                                    &cfg,
                                )?;
                            }
                            if is_last_stage {
                                let readout = stage.readout_logit.as_ref().unwrap();
                                let fnorm = stage.final_norm.as_ref().unwrap();
                                let out_w = stage.output_weight.as_ref().unwrap();
                                let fh_ptr = stage
                                    .mtp_slots
                                    .get(slot_id)
                                    .map(|ms| ms.h_verify.ptr)
                                    .unwrap_or_else(|| stage.d_final_h.as_ref().unwrap().ptr);
                                let d_logits = stage.d_logits.as_ref().unwrap();
                                check(
                                    unsafe {
                                        nemochonk_wide_residual_read_rmsnorm_bf16(
                                            stage.d_streams.ptr,
                                            readout.ptr,
                                            fnorm.ptr,
                                            fh_ptr,
                                            s as i32,
                                            h_res as i32,
                                            d as i32,
                                            rms_eps,
                                        )
                                    },
                                    "nc_v_readout_g",
                                )?;
                                // SM80 BF16 Tensor Core lm_head (~1.15 ms for S=1..8!) + 20 us dev argmax
                                check(
                                    unsafe {
                                        breadgin_linear_bf16_to_f32(
                                            stage.cublas.raw,
                                            fh_ptr,
                                            out_w.ptr,
                                            d_logits.ptr as *mut f32,
                                            s as i32,
                                            cfg.vocab_size as i32,
                                            d as i32,
                                        )
                                    },
                                    "nc_v_lm_head_g",
                                )?;
                                if need_argmax {
                                    let d_am = stage.d_argmax.as_ref().unwrap();
                                    check(
                                        unsafe {
                                            breadgin_argmax_batch_f32_dev(
                                                d_logits.ptr as *const f32,
                                                s as i32,
                                                cfg.vocab_size as i32,
                                                d_am.ptr as *mut i32,
                                            )
                                        },
                                        "nc_v_argmax_g",
                                    )?;
                                }
                            }
                            Ok(())
                        })?;
                        if need_argmax {
                            stage.slots[slot_id].graph_verify_argmax[g_idx] = Some(graph);
                        } else {
                            stage.slots[slot_id].graph_verify_logits[g_idx] = Some(graph);
                        }
                    }

                    {
                        let sc = &stage.slots[slot_id];
                        let graph = if need_argmax {
                            sc.graph_verify_argmax[g_idx].as_ref().unwrap()
                        } else {
                            sc.graph_verify_logits[g_idx].as_ref().unwrap()
                        };
                        graph.launch(&stage.stream)?;
                    }

                    telemetry.stages[stage.tel_stage_idx]
                        .tokens_processed
                        .fetch_add(s as u64, Ordering::Relaxed);
                    telemetry.stages[stage.tel_stage_idx]
                        .steps
                        .fetch_add(1, Ordering::Relaxed);

                    if !is_last_stage {
                        let nlink = next_link.as_ref().unwrap();
                        nlink.acquire_write(buf_idx);
                        acquired_next = true;
                        check(
                            unsafe {
                                breadgin_memcpy_d2h_async(
                                    nlink.bufs[buf_idx].ptr,
                                    stage.d_streams.ptr,
                                    stream_bytes,
                                )
                            },
                            "nc_v_d2h",
                        )?;
                        stage.stream.sync()?;
                        if is_mid_stage && jepa_taps[slot_id].is_decode_active() {
                            let raw_u16 = unsafe {
                                std::slice::from_raw_parts(
                                    nlink.bufs[buf_idx].ptr as *const u16,
                                    s * h_res * d,
                                )
                            };
                            jepa_taps[slot_id].write_decode_mid_wide_bf16(raw_u16, s, h_res);
                        }
                        telemetry.stages[stage.tel_stage_idx]
                            .last_step_us
                            .store(t_st.elapsed().as_micros() as u64, Ordering::Relaxed);
                        Ok(StepOutput::None)
                    } else if need_argmax {
                        let d_am = stage.d_argmax.as_ref().unwrap();
                        check(
                            unsafe {
                                breadgin_memcpy_d2h_async(sc_ptr.add(20) as *mut _, d_am.ptr, s * 4)
                            },
                            "nc_v_argmax_d2h",
                        )?;
                        stage.stream.sync()?;
                        if jepa_taps[slot_id].is_decode_active() {
                            let fh_ptr = stage
                                .mtp_slots
                                .get(slot_id)
                                .map(|ms| ms.h_verify.ptr)
                                .unwrap_or_else(|| stage.d_final_h.as_ref().unwrap().ptr);
                            let n_u16 = s * d;
                            if jepa_fin_buf.len() < n_u16 {
                                jepa_fin_buf.resize(n_u16, 0);
                            }
                            check(
                                unsafe {
                                    breadgin_memcpy_d2h_async(
                                        jepa_fin_buf.as_mut_ptr() as *mut _,
                                        fh_ptr,
                                        n_u16 * 2,
                                    )
                                },
                                "nc_v_jepa_fin_d2h",
                            )?;
                            stage.stream.sync()?;
                            jepa_taps[slot_id].write_decode_fin_bf16(&jepa_fin_buf[..n_u16], s);
                        }
                        // Release prev_link right after sync so Stage 2 can immediately proceed while we draft!
                        if got_prev {
                            prev_link.as_ref().unwrap().release_read(buf_idx);
                            got_prev = false;
                        }
                        let mut out = [0i32; MTP_MAX_VERIFY];
                        for i in 0..s {
                            out[i] = unsafe { *sc_ptr.add(20 + i) };
                        }
                        telemetry.stages[stage.tel_stage_idx]
                            .last_step_us
                            .store(t_st.elapsed().as_micros() as u64, Ordering::Relaxed);
                        if let Some(plan) = fused_draft {
                            maybe_run_fused_draft(
                                &mut stage,
                                slot_id,
                                out,
                                None,
                                &plan,
                                &h_scalars,
                                &cfg,
                                &telemetry,
                            )
                        } else {
                            Ok(StepOutput::VerifyArgmax(out))
                        }
                    } else if let WantOutput::GpuSample(scfg) = want_output {
                        let extra_toks = fused_draft.as_ref().map(|p| &p.verify_toks[..s]);
                        let (out, acc_cnt) = run_gpu_sample_verify_on_stage3(
                            &stage,
                            slot_id,
                            s,
                            0,
                            &scfg,
                            extra_toks,
                            &h_scalars,
                            &cfg,
                        )?;
                        if jepa_taps[slot_id].is_decode_active() {
                            let fh_ptr = stage
                                .mtp_slots
                                .get(slot_id)
                                .map(|ms| ms.h_verify.ptr)
                                .unwrap_or_else(|| stage.d_final_h.as_ref().unwrap().ptr);
                            let n_u16 = s * d;
                            if jepa_fin_buf.len() < n_u16 {
                                jepa_fin_buf.resize(n_u16, 0);
                            }
                            check(
                                unsafe {
                                    breadgin_memcpy_d2h_async(
                                        jepa_fin_buf.as_mut_ptr() as *mut _,
                                        fh_ptr,
                                        n_u16 * 2,
                                    )
                                },
                                "nc_vs_jepa_fin_d2h",
                            )?;
                            stage.stream.sync()?;
                            jepa_taps[slot_id].write_decode_fin_bf16(&jepa_fin_buf[..n_u16], s);
                        }
                        if got_prev {
                            prev_link.as_ref().unwrap().release_read(buf_idx);
                            got_prev = false;
                        }
                        telemetry.stages[stage.tel_stage_idx]
                            .last_step_us
                            .store(t_st.elapsed().as_micros() as u64, Ordering::Relaxed);
                        if let Some(plan) = fused_draft {
                            maybe_run_fused_draft(
                                &mut stage,
                                slot_id,
                                out,
                                Some(acc_cnt),
                                &plan,
                                &h_scalars,
                                &cfg,
                                &telemetry,
                            )
                        } else {
                            Ok(StepOutput::VerifyAndDraft {
                                target_toks: out,
                                accepted_count: acc_cnt,
                                next_drafts: None,
                                next_k: 0,
                            })
                        }
                    } else {
                        stage.stream.sync()?;
                        telemetry.stages[stage.tel_stage_idx]
                            .last_step_us
                            .store(t_st.elapsed().as_micros() as u64, Ordering::Relaxed);
                        let d_logits = stage.d_logits.as_ref().unwrap();
                        let mut host_logits = vec![0.0f32; s * cfg.vocab_size];
                        let lbytes = unsafe {
                            std::slice::from_raw_parts_mut(
                                host_logits.as_mut_ptr() as *mut u8,
                                s * cfg.vocab_size * 4,
                            )
                        };
                        d_logits.copy_to_host(lbytes)?;
                        Ok(StepOutput::VerifyLogits(host_logits))
                    }
                })();

                if res.is_err() {
                    let _ = stage.stream.sync();
                    if acquired_next {
                        if let Some(nlink) = next_link.as_ref() {
                            nlink.release_read(buf_idx);
                        }
                    }
                }
                if got_prev {
                    if let Some(plink) = prev_link.as_ref() {
                        plink.release_read(buf_idx);
                    }
                }
                if let Some(ntx) = next_ready {
                    let _ = ntx.send(res.as_ref().map(|_| ()).map_err(|e| e.clone()));
                }
                if let Some(rtx) = reply {
                    let _ = rtx.send(res);
                }
            }
            StageMsg::RunVerifyBatch2 {
                slot_ids,
                buf_idx,
                s_each,
                tokens,
                past_lens,
                prev_accepts,
                fused_drafts,
                replies,
                next_ready,
                prev_ready,
            } => {
                let mut got_prev = false;
                let mut acquired_next = false;
                let s_total = 2 * s_each;
                let res_pair: Result<(StepOutput, StepOutput), String> = (|| {
                    let t_st = Instant::now();
                    let sa = &telemetry.stages[stage.tel_stage_idx];
                    sa.phase.store(2, Ordering::Relaxed);
                    sa.last_batch_s.store(s_total, Ordering::Relaxed);
                    sa.last_active_ms.store(now_epoch_ms(), Ordering::Relaxed);
                    set_device(stage.dev)?;
                    stage.stream.activate()?;
                    let stream_bytes = s_total * h_res * d * 2;
                    let sc_ptr = h_scalars.ptr as *mut i32;

                    unsafe {
                        *sc_ptr.add(0) = past_lens[0] as i32;
                        *sc_ptr.add(1) = past_lens[1] as i32;
                        *sc_ptr.add(2) = prev_accepts[0];
                        *sc_ptr.add(3) = prev_accepts[1];
                    }
                    check(
                        unsafe { breadgin_memcpy_h2d_async(stage.d_past_len.ptr, sc_ptr as *const _, 8) },
                        "nc_b2_past_h2d",
                    )?;
                    check(
                        unsafe {
                            breadgin_memcpy_h2d_async(
                                stage.d_prev_accept.ptr,
                                sc_ptr.add(2) as *const _,
                                8,
                            )
                        },
                        "nc_b2_pa_h2d",
                    )?;

                    if stage.stage_idx == 0 {
                        let toks = tokens.ok_or("stage 0 batch2 missing tokens")?;
                        for i in 0..s_each {
                            unsafe {
                                *sc_ptr.add(4 + i) = toks[0][i];
                                *sc_ptr.add(4 + s_each + i) = toks[1][i];
                            }
                        }
                        let d_tok = stage.d_tokens.as_ref().unwrap();
                        check(
                            unsafe {
                                breadgin_memcpy_h2d_async(d_tok.ptr, sc_ptr.add(4) as *const _, s_total * 4)
                            },
                            "nc_b2_toks_h2d",
                        )?;
                    } else {
                        if let Some(prev_rx) = prev_ready {
                            prev_rx
                                .recv()
                                .map_err(|_| format!("stage {} prev closed", stage.stage_idx))??;
                            got_prev = true;
                        }
                        let plink = prev_link.as_ref().unwrap();
                        check(
                            unsafe {
                                breadgin_memcpy_h2d_async(
                                    stage.d_streams.ptr,
                                    plink.bufs[buf_idx].ptr,
                                    stream_bytes,
                                )
                            },
                            "nc_b2_stage_h2d",
                        )?;
                    }

                    let any_sample = is_last_stage
                        && fused_drafts
                            .as_ref()
                            .map_or(false, |p| p[0].sample_cfg.is_some() || p[1].sample_cfg.is_some());
                    let b2_argmax = !any_sample;
                    let g_key = (slot_ids[0], slot_ids[1], s_each, b2_argmax);
                    if !stage.batch2_graphs.contains_key(&g_key) {
                        stage.stream.sync()?;
                        if stage.batch2_graphs.len() >= 16 {
                            stage.batch2_graphs.clear();
                        }
                        let side = stage.side_exec();
                        let s0 = slot_ids[0];
                        let s1 = slot_ids[1];
                        let graph = capture_graph(&stage.stream, || {
                            if stage.stage_idx == 0 {
                                let d_tok = stage.d_tokens.as_ref().unwrap();
                                let emb = stage.tok_embeddings.as_ref().unwrap();
                                let emb_tmp = stage.d_embed_tmp.as_ref().unwrap();
                                check(
                                    unsafe {
                                        breadgin_embedding_bf16(
                                            emb.ptr,
                                            d_tok.ptr as *const i32,
                                            emb_tmp.ptr,
                                            s_total as i32,
                                            d as i32,
                                        )
                                    },
                                    "nc_b2_emb_g",
                                )?;
                                check(
                                    unsafe {
                                        breadgin_mhc_expand_bf16(
                                            emb_tmp.ptr,
                                            stage.d_streams.ptr,
                                            s_total as i32,
                                            h_res as i32,
                                            d as i32,
                                        )
                                    },
                                    "nc_b2_expand_g",
                                )?;
                            }
                            let st0_list = &stage.slots[s0].states;
                            let st1_list = &stage.slots[s1].states;
                            for ((blk, st0), st1) in stage.blocks.iter().zip(st0_list.iter()).zip(st1_list.iter()) {
                                run_block_forward_batch2_spec_dev(
                                    &stage.cublas,
                                    blk,
                                    st0,
                                    st1,
                                    &stage.scratch,
                                    &stage.d_streams,
                                    s_each,
                                    &stage.d_past_len,
                                    &stage.d_prev_accept,
                                    Some(&side),
                                    &cfg,
                                )?;
                            }
                            if is_last_stage {
                                let readout = stage.readout_logit.as_ref().unwrap();
                                let fnorm = stage.final_norm.as_ref().unwrap();
                                let out_w = stage.output_weight.as_ref().unwrap();
                                let fh = stage.d_final_h.as_ref().unwrap();
                                let d_logits = stage.d_logits.as_ref().unwrap();
                                let d_am = stage.d_argmax.as_ref().unwrap();
                                check(
                                    unsafe {
                                        nemochonk_wide_residual_read_rmsnorm_bf16(
                                            stage.d_streams.ptr,
                                            readout.ptr,
                                            fnorm.ptr,
                                            fh.ptr,
                                            s_total as i32,
                                            h_res as i32,
                                            d as i32,
                                            rms_eps,
                                        )
                                    },
                                    "nc_b2_readout_g",
                                )?;
                                // Save per-slot h_verify slices for fused MTP drafting
                                let slice_bytes = s_each * d * 2;
                                if let Some(ms0) = stage.mtp_slots.get(s0) {
                                    check(
                                        unsafe { breadgin_memcpy_d2d_async(ms0.h_verify.ptr, fh.ptr, slice_bytes) },
                                        "nc_b2_hv0",
                                    )?;
                                }
                                if let Some(ms1) = stage.mtp_slots.get(s1) {
                                    let src1 = unsafe { (fh.ptr as *const u8).add(slice_bytes) as *const _ };
                                    check(
                                        unsafe { breadgin_memcpy_d2d_async(ms1.h_verify.ptr, src1, slice_bytes) },
                                        "nc_b2_hv1",
                                    )?;
                                }
                                check(
                                    unsafe {
                                        breadgin_linear_bf16_to_f32(
                                            stage.cublas.raw,
                                            fh.ptr,
                                            out_w.ptr,
                                            d_logits.ptr as *mut f32,
                                            s_total as i32,
                                            cfg.vocab_size as i32,
                                            d as i32,
                                        )
                                    },
                                    "nc_b2_lm_head_g",
                                )?;
                                if b2_argmax {
                                    check(
                                        unsafe {
                                            breadgin_argmax_batch_f32_dev(
                                                d_logits.ptr as *const f32,
                                                s_total as i32,
                                                cfg.vocab_size as i32,
                                                d_am.ptr as *mut i32,
                                            )
                                        },
                                        "nc_b2_argmax_g",
                                    )?;
                                }
                            }
                            Ok(())
                        })?;
                        stage.batch2_graphs.insert(g_key, graph);
                    }

                    stage.batch2_graphs.get(&g_key).unwrap().launch(&stage.stream)?;

                    telemetry.stages[stage.tel_stage_idx]
                        .tokens_processed
                        .fetch_add(s_total as u64, Ordering::Relaxed);
                    telemetry.stages[stage.tel_stage_idx]
                        .steps
                        .fetch_add(1, Ordering::Relaxed);

                    if !is_last_stage {
                        let nlink = next_link.as_ref().unwrap();
                        nlink.acquire_write(buf_idx);
                        acquired_next = true;
                        check(
                            unsafe {
                                breadgin_memcpy_d2h_async(
                                    nlink.bufs[buf_idx].ptr,
                                    stage.d_streams.ptr,
                                    stream_bytes,
                                )
                            },
                            "nc_b2_d2h",
                        )?;
                        stage.stream.sync()?;
                        if is_mid_stage {
                            let row_u16 = s_each * h_res * d;
                            let raw_all = unsafe {
                                std::slice::from_raw_parts(
                                    nlink.bufs[buf_idx].ptr as *const u16,
                                    2 * row_u16,
                                )
                            };
                            for bi in 0..2 {
                                if jepa_taps[slot_ids[bi]].is_decode_active() {
                                    jepa_taps[slot_ids[bi]].write_decode_mid_wide_bf16(
                                        &raw_all[bi * row_u16..(bi + 1) * row_u16],
                                        s_each,
                                        h_res,
                                    );
                                }
                            }
                        }
                        telemetry.stages[stage.tel_stage_idx]
                            .last_step_us
                            .store(t_st.elapsed().as_micros() as u64, Ordering::Relaxed);
                        Ok((StepOutput::None, StepOutput::None))
                    } else if b2_argmax {
                        let d_am = stage.d_argmax.as_ref().unwrap();
                        check(
                            unsafe {
                                breadgin_memcpy_d2h_async(sc_ptr.add(20) as *mut _, d_am.ptr, s_total * 4)
                            },
                            "nc_b2_argmax_d2h",
                        )?;
                        stage.stream.sync()?;
                        if jepa_taps[slot_ids[0]].is_decode_active()
                            || jepa_taps[slot_ids[1]].is_decode_active()
                        {
                            let fh = stage.d_final_h.as_ref().unwrap();
                            let n_u16 = s_total * d;
                            if jepa_fin_buf.len() < n_u16 {
                                jepa_fin_buf.resize(n_u16, 0);
                            }
                            check(
                                unsafe {
                                    breadgin_memcpy_d2h_async(
                                        jepa_fin_buf.as_mut_ptr() as *mut _,
                                        fh.ptr,
                                        n_u16 * 2,
                                    )
                                },
                                "nc_b2_jepa_fin_d2h",
                            )?;
                            stage.stream.sync()?;
                            let each_u16 = s_each * d;
                            for bi in 0..2 {
                                if jepa_taps[slot_ids[bi]].is_decode_active() {
                                    jepa_taps[slot_ids[bi]].write_decode_fin_bf16(
                                        &jepa_fin_buf[bi * each_u16..(bi + 1) * each_u16],
                                        s_each,
                                    );
                                }
                            }
                        }
                        if got_prev {
                            prev_link.as_ref().unwrap().release_read(buf_idx);
                            got_prev = false;
                        }
                        let mut out0 = [0i32; MTP_MAX_VERIFY];
                        let mut out1 = [0i32; MTP_MAX_VERIFY];
                        for i in 0..s_each {
                            out0[i] = unsafe { *sc_ptr.add(20 + i) };
                            out1[i] = unsafe { *sc_ptr.add(20 + s_each + i) };
                        }
                        telemetry.stages[stage.tel_stage_idx]
                            .last_step_us
                            .store(t_st.elapsed().as_micros() as u64, Ordering::Relaxed);
                        let plans = fused_drafts.unwrap();
                        maybe_run_fused_draft_batch2_greedy(
                            &mut stage,
                            slot_ids,
                            [out0, out1],
                            &plans,
                            &h_scalars,
                            &cfg,
                            &telemetry,
                        )
                    } else {
                        let plans = fused_drafts.unwrap();
                        let mut outs = [[0i32; MTP_MAX_VERIFY]; 2];
                        let mut accs: [Option<usize>; 2] = [None, None];
                        for bi in 0..2 {
                            let row_off = bi * s_each;
                            if let Some(scfg) = plans[bi].sample_cfg {
                                let (toks_b, acc_b) = run_gpu_sample_verify_on_stage3(
                                    &stage,
                                    slot_ids[bi],
                                    s_each,
                                    row_off,
                                    &scfg,
                                    Some(&plans[bi].verify_toks[..s_each]),
                                    &h_scalars,
                                    &cfg,
                                )?;
                                outs[bi] = toks_b;
                                accs[bi] = Some(acc_b);
                            } else {
                                let d_logits = stage.d_logits.as_ref().unwrap();
                                let d_am = stage.d_argmax.as_ref().unwrap();
                                let row_ptr = unsafe {
                                    (d_logits.ptr as *const f32).add(row_off * cfg.vocab_size)
                                };
                                check(
                                    unsafe {
                                        breadgin_argmax_batch_f32_dev(
                                            row_ptr,
                                            s_each as i32,
                                            cfg.vocab_size as i32,
                                            d_am.ptr as *mut i32,
                                        )
                                    },
                                    "nc_b2_mixed_am",
                                )?;
                                check(
                                    unsafe {
                                        breadgin_memcpy_d2h_async(
                                            sc_ptr.add(20) as *mut _,
                                            d_am.ptr,
                                            s_each * 4,
                                        )
                                    },
                                    "nc_b2_mixed_am_d2h",
                                )?;
                                stage.stream.sync()?;
                                for i in 0..s_each {
                                    outs[bi][i] = unsafe { *sc_ptr.add(20 + i) };
                                }
                            }
                        }
                        if got_prev {
                            prev_link.as_ref().unwrap().release_read(buf_idx);
                            got_prev = false;
                        }
                        if jepa_taps[slot_ids[0]].is_decode_active()
                            || jepa_taps[slot_ids[1]].is_decode_active()
                        {
                            let fh = stage.d_final_h.as_ref().unwrap();
                            let n_u16 = s_total * d;
                            if jepa_fin_buf.len() < n_u16 {
                                jepa_fin_buf.resize(n_u16, 0);
                            }
                            check(
                                unsafe {
                                    breadgin_memcpy_d2h_async(
                                        jepa_fin_buf.as_mut_ptr() as *mut _,
                                        fh.ptr,
                                        n_u16 * 2,
                                    )
                                },
                                "nc_b2s_jepa_fin_d2h",
                            )?;
                            stage.stream.sync()?;
                            let each_u16 = s_each * d;
                            for bi in 0..2 {
                                if jepa_taps[slot_ids[bi]].is_decode_active() {
                                    jepa_taps[slot_ids[bi]].write_decode_fin_bf16(
                                        &jepa_fin_buf[bi * each_u16..(bi + 1) * each_u16],
                                        s_each,
                                    );
                                }
                            }
                        }
                        telemetry.stages[stage.tel_stage_idx]
                            .last_step_us
                            .store(t_st.elapsed().as_micros() as u64, Ordering::Relaxed);
                        let r0 = maybe_run_fused_draft(
                            &mut stage,
                            slot_ids[0],
                            outs[0],
                            accs[0],
                            &plans[0],
                            &h_scalars,
                            &cfg,
                            &telemetry,
                        )?;
                        let r1 = maybe_run_fused_draft(
                            &mut stage,
                            slot_ids[1],
                            outs[1],
                            accs[1],
                            &plans[1],
                            &h_scalars,
                            &cfg,
                            &telemetry,
                        )?;
                        Ok((r0, r1))
                    }
                })();

                if res_pair.is_err() {
                    let _ = stage.stream.sync();
                    if acquired_next {
                        if let Some(nlink) = next_link.as_ref() {
                            nlink.release_read(buf_idx);
                        }
                    }
                }
                if got_prev {
                    if let Some(plink) = prev_link.as_ref() {
                        plink.release_read(buf_idx);
                    }
                }
                if let Some(ntx) = next_ready {
                    let _ = ntx.send(res_pair.as_ref().map(|_| ()).map_err(|e| e.clone()));
                }
                if let Some([rtx0, rtx1]) = replies {
                    match res_pair {
                        Ok((r0, r1)) => {
                            let _ = rtx0.send(Ok(r0));
                            let _ = rtx1.send(Ok(r1));
                        }
                        Err(e) => {
                            let _ = rtx0.send(Err(e.clone()));
                            let _ = rtx1.send(Err(e));
                        }
                    }
                }
            }
            StageMsg::EncodeImages {
                slot_id,
                images,
                reply,
            } => {
                let res = set_device(stage.dev)
                    .and_then(|_| stage.stream.activate())
                    .and_then(|_| {
                        let vis = stage
                            .vision
                            .as_ref()
                            .ok_or_else(|| "vision encoder not loaded on stage 0".to_string())?;
                        let emb = vis.encode_images(&stage.cublas, &images)?;
                        stage.stream.sync()?;
                        stage.slots[slot_id].active_img_embeds = Some(emb);
                        Ok(())
                    });
                let _ = reply.send(res);
            }
            StageMsg::ClearImages { slot_id, reply } => {
                stage.slots[slot_id].active_img_embeds = None;
                let _ = reply.send(Ok(()));
            }
            StageMsg::ReadExpertHist { reply } => {
                let _ = reply.send(stage.read_expert_hist(cfg.moe.num_experts));
            }
            StageMsg::ResetExpertHist { reply } => {
                let _ = reply.send(stage.reset_expert_hist());
            }
            StageMsg::ApplyLora { adapter, reply } => {
                let _ = reply.send(stage.apply_lora(&adapter, &cfg));
            }
            StageMsg::UnloadLora { reply } => {
                let _ = reply.send(stage.unload_lora(&cfg));
            }
            StageMsg::RunChunk {
                slot_id,
                buf_idx,
                tokens,
                img_idx,
                s,
                past_len,
                want_output,
                sync_mtp,
                reply,
                next_ready,
                prev_ready,
                prefill_permit: _prefill_permit,
            } => {
                let mut got_prev = false;
                let mut acquired_next = false;
                let res: Result<StepOutput, String> = (|| {
                    let t_st = Instant::now();
                    let sa = &telemetry.stages[stage.tel_stage_idx];
                    sa.phase.store(if s > 1 { 1 } else { 2 }, Ordering::Relaxed);
                    sa.last_batch_s.store(s, Ordering::Relaxed);
                    sa.last_active_ms.store(now_epoch_ms(), Ordering::Relaxed);
                    set_device(stage.dev)?;
                    stage.stream.activate()?;
                    let stream_bytes = s * h_res * d * 2;

                    // Fast CUDA-Graph decode path for S == 1 (all stages; 0..1M ctx!)
                    let use_graph = s == 1
                        && img_idx.is_none()
                        && (!is_last_stage || !want_output.is_none());
                    if use_graph {
                        // Stage 0..3: stage dynamic 4-byte past_len (+ 1 token on stage 0) via pinned DMA
                        let sc_ptr = h_scalars.ptr as *mut i32;
                        unsafe { *sc_ptr.add(0) = past_len as i32; }
                        check(
                            unsafe { breadgin_memcpy_h2d_async(stage.d_past_len.ptr, sc_ptr as *const _, 4) },
                            "nc_past_len_h2d",
                        )?;
                        if stage.stage_idx == 0 {
                            let toks = tokens.as_ref().ok_or("stage 0 missing tokens")?;
                            unsafe { *sc_ptr.add(1) = toks[0]; }
                            let d_tok = stage.d_tokens.as_ref().unwrap();
                            check(
                                unsafe { breadgin_memcpy_h2d_async(d_tok.ptr, sc_ptr.add(1) as *const _, 4) },
                                "nc_tok_h2d",
                            )?;
                        } else {
                            if let Some(prev_rx) = prev_ready {
                                prev_rx
                                    .recv()
                                    .map_err(|_| format!("stage {} prev closed", stage.stage_idx))??;
                                got_prev = true;
                            }
                            let plink = prev_link.as_ref().unwrap();
                            check(
                                unsafe {
                                    breadgin_memcpy_h2d_async(
                                        stage.d_streams.ptr,
                                        plink.bufs[buf_idx].ptr,
                                        stream_bytes,
                                    )
                                },
                                "nc_stage_h2d",
                            )?;
                        }

                        // Ensure per-slot S=1 CUDA Graph is captured, then launch in 1 call!
                        let need_argmax_graph = is_last_stage && want_output.is_argmax();
                        let need_capture = {
                            let sc = &stage.slots[slot_id];
                            if need_argmax_graph {
                                sc.graph_s1_argmax.is_none()
                            } else {
                                sc.graph_s1_logits.is_none()
                            }
                        };
                        if need_capture {
                            stage.stream.sync()?;
                            let side = stage.side_exec();
                            let graph = capture_graph(&stage.stream, || {
                                if stage.stage_idx == 0 {
                                    let d_tok = stage.d_tokens.as_ref().unwrap();
                                    let emb = stage.tok_embeddings.as_ref().unwrap();
                                    let emb_tmp = stage.d_embed_tmp.as_ref().unwrap();
                                    check(
                                        unsafe {
                                            breadgin_embedding_bf16(
                                                emb.ptr,
                                                d_tok.ptr as *const i32,
                                                emb_tmp.ptr,
                                                1,
                                                d as i32,
                                            )
                                        },
                                        "nc_embedding_g",
                                    )?;
                                    check(
                                        unsafe {
                                            breadgin_mhc_expand_bf16(
                                                emb_tmp.ptr,
                                                stage.d_streams.ptr,
                                                1,
                                                h_res as i32,
                                                d as i32,
                                            )
                                        },
                                        "nc_wide_expand_g",
                                    )?;
                                }
                                let slot_states = &stage.slots[slot_id].states;
                                for (blk, st) in stage.blocks.iter().zip(slot_states.iter()) {
                                    run_block_forward_dev(
                                        &stage.cublas,
                                        blk,
                                        st,
                                        &stage.scratch,
                                        &stage.d_streams,
                                        1,
                                        &stage.d_past_len,
                                        Some(&side),
                                        &cfg,
                                    )?;
                                }
                                if is_last_stage {
                                    let readout = stage.readout_logit.as_ref().unwrap();
                                    let fnorm = stage.final_norm.as_ref().unwrap();
                                    let out_w = stage.output_weight.as_ref().unwrap();
                                    let fh = stage.d_final_h.as_ref().unwrap();
                                    let d_logits = stage.d_logits.as_ref().unwrap();
                                    check(
                                        unsafe {
                                            nemochonk_wide_residual_read_rmsnorm_bf16(
                                                stage.d_streams.ptr,
                                                readout.ptr,
                                                fnorm.ptr,
                                                fh.ptr,
                                                1,
                                                h_res as i32,
                                                d as i32,
                                                rms_eps,
                                            )
                                        },
                                        "nc_final_readout_g",
                                    )?;
                                    check(
                                        unsafe {
                                            breadgin_linear_bf16_to_f32(
                                                stage.cublas.raw,
                                                fh.ptr,
                                                out_w.ptr,
                                                d_logits.ptr as *mut f32,
                                                1,
                                                cfg.vocab_size as i32,
                                                d as i32,
                                            )
                                        },
                                        "nc_lm_head_g",
                                    )?;
                                    if need_argmax_graph {
                                        let d_am = stage.d_argmax.as_ref().unwrap();
                                        check(
                                            unsafe {
                                                breadgin_argmax_batch_f32_dev(
                                                    d_logits.ptr as *const f32,
                                                    1,
                                                    cfg.vocab_size as i32,
                                                    d_am.ptr as *mut i32,
                                                )
                                            },
                                            "nc_argmax_dev_g",
                                        )?;
                                    }
                                }
                                Ok(())
                            })?;
                            if need_argmax_graph {
                                stage.slots[slot_id].graph_s1_argmax = Some(graph);
                            } else {
                                stage.slots[slot_id].graph_s1_logits = Some(graph);
                            }
                        }

                        {
                            let sc = &stage.slots[slot_id];
                            let graph = if need_argmax_graph {
                                sc.graph_s1_argmax.as_ref().unwrap()
                            } else {
                                sc.graph_s1_logits.as_ref().unwrap()
                            };
                            graph.launch(&stage.stream)?;
                        }
                        stage.slots[slot_id].past_len = past_len + 1;

                        telemetry.stages[stage.tel_stage_idx]
                            .tokens_processed
                            .fetch_add(1, Ordering::Relaxed);
                        telemetry.stages[stage.tel_stage_idx]
                            .steps
                            .fetch_add(1, Ordering::Relaxed);
                        telemetry.stages[stage.tel_stage_idx]
                            .last_step_us
                            .store(t_st.elapsed().as_micros() as u64, Ordering::Relaxed);

                        if !is_last_stage {
                            let nlink = next_link.as_ref().unwrap();
                            nlink.acquire_write(buf_idx);
                            acquired_next = true;
                            check(
                                unsafe {
                                    breadgin_memcpy_d2h_async(
                                        nlink.bufs[buf_idx].ptr,
                                        stage.d_streams.ptr,
                                        stream_bytes,
                                    )
                                },
                                "nc_stage_d2h",
                            )?;
                            stage.stream.sync()?;
                            if is_mid_stage {
                                if jepa_taps[slot_id].is_decode_active() {
                                    let raw_u16 = unsafe {
                                        std::slice::from_raw_parts(
                                            nlink.bufs[buf_idx].ptr as *const u16,
                                            h_res * d,
                                        )
                                    };
                                    jepa_taps[slot_id].write_decode_mid_wide_bf16(raw_u16, 1, h_res);
                                }
                                if let Some(col) = jepa_taps[slot_id].get_span_collector() {
                                    let raw_u16 = unsafe {
                                        std::slice::from_raw_parts(
                                            nlink.bufs[buf_idx].ptr as *const u16,
                                            h_res * d,
                                        )
                                    };
                                    col.record_mid_wide_bf16(raw_u16, 1, h_res, past_len);
                                }
                            }
                            return Ok(StepOutput::None);
                        } else if need_argmax_graph {
                            if jepa_taps[slot_id].is_decode_active()
                                || jepa_taps[slot_id].is_span_active()
                            {
                                let fh = stage.d_final_h.as_ref().unwrap();
                                if jepa_fin_buf.len() < d {
                                    jepa_fin_buf.resize(d, 0);
                                }
                                check(
                                    unsafe {
                                        breadgin_memcpy_d2h_async(
                                            jepa_fin_buf.as_mut_ptr() as *mut _,
                                            fh.ptr,
                                            d * 2,
                                        )
                                    },
                                    "nc_s1_jepa_fin_d2h",
                                )?;
                                stage.stream.sync()?;
                                if jepa_taps[slot_id].is_decode_active() {
                                    jepa_taps[slot_id].write_decode_fin_bf16(&jepa_fin_buf[..d], 1);
                                }
                                if let Some(col) = jepa_taps[slot_id].get_span_collector() {
                                    col.record_fin_bf16(&jepa_fin_buf[..d], 1, past_len);
                                }
                            }
                            if sync_mtp {
                                if let Some(toks) = tokens.as_ref() {
                                    sync_mtp_after_target_chunk(&mut stage, slot_id, toks, past_len, &cfg)?;
                                }
                            }
                            let d_am = stage.d_argmax.as_ref().unwrap();
                            check(
                                unsafe {
                                    breadgin_memcpy_d2h_async(sc_ptr.add(2) as *mut _, d_am.ptr, 4)
                                },
                                "nc_argmax_d2h",
                            )?;
                            stage.stream.sync()?;
                            let best_id = unsafe { *sc_ptr.add(2) };
                            return Ok(StepOutput::Argmax(best_id));
                        } else if let WantOutput::GpuSample(scfg) = want_output {
                            if jepa_taps[slot_id].is_decode_active()
                                || jepa_taps[slot_id].is_span_active()
                            {
                                let fh = stage.d_final_h.as_ref().unwrap();
                                if jepa_fin_buf.len() < d {
                                    jepa_fin_buf.resize(d, 0);
                                }
                                check(
                                    unsafe {
                                        breadgin_memcpy_d2h_async(
                                            jepa_fin_buf.as_mut_ptr() as *mut _,
                                            fh.ptr,
                                            d * 2,
                                        )
                                    },
                                    "nc_s1g_jepa_fin_d2h",
                                )?;
                                stage.stream.sync()?;
                                if jepa_taps[slot_id].is_decode_active() {
                                    jepa_taps[slot_id].write_decode_fin_bf16(&jepa_fin_buf[..d], 1);
                                }
                                if let Some(col) = jepa_taps[slot_id].get_span_collector() {
                                    col.record_fin_bf16(&jepa_fin_buf[..d], 1, past_len);
                                }
                            }
                            if sync_mtp {
                                if let Some(toks) = tokens.as_ref() {
                                    sync_mtp_after_target_chunk(&mut stage, slot_id, toks, past_len, &cfg)?;
                                }
                            }
                            let (out, _) = run_gpu_sample_verify_on_stage3(
                                &stage,
                                slot_id,
                                1,
                                0,
                                &scfg,
                                None,
                                &h_scalars,
                                &cfg,
                            )?;
                            return Ok(StepOutput::Argmax(out[0]));
                        } else {
                            if sync_mtp {
                                if let Some(toks) = tokens.as_ref() {
                                    sync_mtp_after_target_chunk(&mut stage, slot_id, toks, past_len, &cfg)?;
                                }
                            }
                            stage.stream.sync()?;
                            let d_logits = stage.d_logits.as_ref().unwrap();
                            let mut host_logits = vec![0.0f32; cfg.vocab_size];
                            let lbytes = unsafe {
                                std::slice::from_raw_parts_mut(
                                    host_logits.as_mut_ptr() as *mut u8,
                                    cfg.vocab_size * 4,
                                )
                            };
                            d_logits.copy_to_host(lbytes)?;
                            return Ok(StepOutput::Logits(host_logits));
                        }
                    }

                    // Eager chunked prefill path (S > 1, or stage 3 WantOutput::None)
                    // 1. Obtain input wide-residual streams [S, 3, 3072] BF16
                    if stage.stage_idx == 0 {
                        let toks = tokens.as_ref().ok_or("stage 0 missing tokens")?;
                        let d_tok = stage.d_tokens.as_ref().unwrap();
                        let tok_bytes = unsafe {
                            std::slice::from_raw_parts(toks.as_ptr() as *const u8, toks.len() * 4)
                        };
                        d_tok.copy_from_host_async(tok_bytes)?;
                        let emb = stage.tok_embeddings.as_ref().unwrap();
                        let emb_tmp = stage.d_embed_tmp.as_ref().unwrap();
                        check(
                            unsafe {
                                breadgin_embedding_bf16(
                                    emb.ptr,
                                    d_tok.ptr as *const i32,
                                    emb_tmp.ptr,
                                    s as i32,
                                    d as i32,
                                )
                            },
                            "nc_embedding",
                        )?;
                        if let (Some(idxs), Some(img_emb), Some(d_idx)) = (
                            img_idx.as_ref(),
                            stage.slots[slot_id].active_img_embeds.as_ref(),
                            stage.d_img_idx.as_ref(),
                        ) {
                            let idx_bytes = unsafe {
                                std::slice::from_raw_parts(
                                    idxs.as_ptr() as *const u8,
                                    idxs.len() * 4,
                                )
                            };
                            d_idx.copy_from_host_async(idx_bytes)?;
                            check(
                                unsafe {
                                    nemochonk_scatter_img_embeds_bf16(
                                        emb_tmp.ptr,
                                        img_emb.ptr,
                                        d_idx.ptr as *const i32,
                                        s as i32,
                                        d as i32,
                                    )
                                },
                                "nc_scatter_img_embeds",
                            )?;
                        }
                        check(
                            unsafe {
                                breadgin_mhc_expand_bf16(
                                    emb_tmp.ptr,
                                    stage.d_streams.ptr,
                                    s as i32,
                                    h_res as i32,
                                    d as i32,
                                )
                            },
                            "nc_wide_expand",
                        )?;
                    } else {
                        if let Some(prev_rx) = prev_ready {
                            prev_rx
                                .recv()
                                .map_err(|_| format!("stage {} prev closed", stage.stage_idx))??;
                            got_prev = true;
                        }
                        let plink = prev_link.as_ref().unwrap();
                        check(
                            unsafe {
                                breadgin_memcpy_h2d_async(
                                    stage.d_streams.ptr,
                                    plink.bufs[buf_idx].ptr,
                                    stream_bytes,
                                )
                            },
                            "nc_stage_h2d",
                        )?;
                    }

                    // 2. Run all blocks owned by this stage (with Shortcut-MoE || Mixer overlap!)
                    let side = stage.side_exec();
                    let slot_states = &stage.slots[slot_id].states;
                    for (blk, st) in stage.blocks.iter().zip(slot_states.iter()) {
                        run_block_forward_with_side(
                            &stage.cublas,
                            blk,
                            st,
                            &stage.scratch,
                            &stage.d_streams,
                            s,
                            past_len,
                            Some(&side),
                            &cfg,
                        )?;
                    }
                    drop(side);
                    stage.slots[slot_id].past_len = past_len + s;

                    telemetry.stages[stage.tel_stage_idx]
                        .tokens_processed
                        .fetch_add(s as u64, Ordering::Relaxed);
                    telemetry.stages[stage.tel_stage_idx]
                        .steps
                        .fetch_add(1, Ordering::Relaxed);
                    telemetry.stages[stage.tel_stage_idx]
                        .last_step_us
                        .store(t_st.elapsed().as_micros() as u64, Ordering::Relaxed);

                    // 3. Hand off streams to next stage OR compute final logits on last stage
                    if !is_last_stage {
                        let nlink = next_link.as_ref().unwrap();
                        nlink.acquire_write(buf_idx);
                        acquired_next = true;
                        check(
                            unsafe {
                                breadgin_memcpy_d2h_async(
                                    nlink.bufs[buf_idx].ptr,
                                    stage.d_streams.ptr,
                                    stream_bytes,
                                )
                            },
                            "nc_stage_d2h",
                        )?;
                        stage.stream.sync()?;
                        if is_mid_stage {
                            if let Some(col) = jepa_taps[slot_id].get_span_collector() {
                                let raw_u16 = unsafe {
                                    std::slice::from_raw_parts(
                                        nlink.bufs[buf_idx].ptr as *const u16,
                                        s * h_res * d,
                                    )
                                };
                                col.record_mid_wide_bf16(raw_u16, s, h_res, past_len);
                            }
                        }
                        Ok(StepOutput::None)
                    } else {
                        // If MTP sync OR JEPA span collection is active, read out ALL `s` tokens
                        // into d_final_h[0..s] so both MTP KV and JEPA span pooling are 100% exact.
                        let jepa_col = jepa_taps[slot_id].get_span_collector();
                        let need_all_fh = (stage.mtp.is_some() && sync_mtp && tokens.is_some())
                            || jepa_col.is_some();
                        if need_all_fh {
                            {
                                let readout = stage.readout_logit.as_ref().unwrap();
                                let fnorm = stage.final_norm.as_ref().unwrap();
                                let fh = stage.d_final_h.as_ref().unwrap();
                                check(
                                    unsafe {
                                        nemochonk_wide_residual_read_rmsnorm_bf16(
                                            stage.d_streams.ptr,
                                            readout.ptr,
                                            fnorm.ptr,
                                            fh.ptr,
                                            s as i32,
                                            h_res as i32,
                                            d as i32,
                                            rms_eps,
                                        )
                                    },
                                    "nc_final_readout_all",
                                )?;
                            }
                            if let Some(col) = jepa_col {
                                let fh = stage.d_final_h.as_ref().unwrap();
                                let n_u16 = s * d;
                                if jepa_fin_buf.len() < n_u16 {
                                    jepa_fin_buf.resize(n_u16, 0);
                                }
                                check(
                                    unsafe {
                                        breadgin_memcpy_d2h_async(
                                            jepa_fin_buf.as_mut_ptr() as *mut _,
                                            fh.ptr,
                                            n_u16 * 2,
                                        )
                                    },
                                    "nc_prefill_jepa_fin_d2h",
                                )?;
                                stage.stream.sync()?;
                                col.record_fin_bf16(&jepa_fin_buf[..n_u16], s, past_len);
                            }
                            if stage.mtp.is_some() && sync_mtp && tokens.is_some() {
                                let toks = tokens.as_ref().unwrap();
                                sync_mtp_after_target_chunk(&mut stage, slot_id, toks, past_len, &cfg)?;
                            }
                        }

                        match want_output {
                            WantOutput::None => {
                                stage.stream.sync()?;
                                Ok(StepOutput::None)
                            }
                            WantOutput::Argmax | WantOutput::Logits | WantOutput::GpuSample(_) => {
                                let readout = stage.readout_logit.as_ref().unwrap();
                                let fnorm = stage.final_norm.as_ref().unwrap();
                                let fh = stage.d_final_h.as_ref().unwrap();
                                let out_w = stage.output_weight.as_ref().unwrap();
                                let d_logits = stage.d_logits.as_ref().unwrap();

                                let last_fh_ptr = if need_all_fh {
                                    unsafe { (fh.ptr as *const u8).add((s - 1) * d * 2) as *const _ }
                                } else {
                                    let last_tok_ptr = unsafe {
                                        (stage.d_streams.ptr as *const u8)
                                            .add((s - 1) * h_res * d * 2)
                                            as *const std::ffi::c_void
                                    };
                                    check(
                                        unsafe {
                                            nemochonk_wide_residual_read_rmsnorm_bf16(
                                                last_tok_ptr,
                                                readout.ptr,
                                                fnorm.ptr,
                                                fh.ptr,
                                                1,
                                                h_res as i32,
                                                d as i32,
                                                rms_eps,
                                            )
                                        },
                                        "nc_final_readout",
                                    )?;
                                    fh.ptr as *const _
                                };

                                check(
                                    unsafe {
                                        breadgin_linear_bf16_to_f32(
                                            stage.cublas.raw,
                                            last_fh_ptr,
                                            out_w.ptr,
                                            d_logits.ptr as *mut f32,
                                            1,
                                            cfg.vocab_size as i32,
                                            d as i32,
                                        )
                                    },
                                    "nc_lm_head",
                                )?;

                                if want_output.is_argmax() {
                                    let mut best_id = 0i32;
                                    let d_am = stage.d_argmax.as_ref().unwrap();
                                    check(
                                        unsafe {
                                            breadgin_argmax_batch_f32(
                                                d_logits.ptr as *const f32,
                                                1,
                                                cfg.vocab_size as i32,
                                                d_am.ptr as *mut i32,
                                                &mut best_id,
                                            )
                                        },
                                        "nc_argmax",
                                    )?;
                                    stage.stream.sync()?;
                                    Ok(StepOutput::Argmax(best_id))
                                } else if let WantOutput::GpuSample(scfg) = want_output {
                                    let (out, _) = run_gpu_sample_verify_on_stage3(
                                        &stage,
                                        slot_id,
                                        1,
                                        0,
                                        &scfg,
                                        None,
                                        &h_scalars,
                                        &cfg,
                                    )?;
                                    Ok(StepOutput::Argmax(out[0]))
                                } else {
                                    stage.stream.sync()?;
                                    let mut host_logits = vec![0.0f32; cfg.vocab_size];
                                    let lbytes = unsafe {
                                        std::slice::from_raw_parts_mut(
                                            host_logits.as_mut_ptr() as *mut u8,
                                            cfg.vocab_size * 4,
                                        )
                                    };
                                    d_logits.copy_to_host(lbytes)?;
                                    Ok(StepOutput::Logits(host_logits))
                                }
                            }
                        }
                    }
                })();

                if res.is_err() {
                    let _ = stage.stream.sync();
                    if acquired_next {
                        if let Some(nlink) = next_link.as_ref() {
                            nlink.release_read(buf_idx);
                        }
                    }
                }
                if got_prev {
                    if let Some(plink) = prev_link.as_ref() {
                        plink.release_read(buf_idx);
                    }
                }
                if let Some(ntx) = next_ready {
                    let _ = ntx.send(res.as_ref().map(|_| ()).map_err(|e| e.clone()));
                }
                if let Some(rtx) = reply {
                    let _ = rtx.send(res);
                }
            }
        }
    }
}

/// Sync Stage 3's MTP KV cache after target prefill / S=1 step for `toks[0..s]` at `past_len`.
/// Assumes `stage.d_final_h[0..s]` already holds the target's post-`norm` hidden states for this chunk.
fn sync_mtp_after_target_chunk(
    stage: &mut NemoChonkStage,
    slot_id: usize,
    toks: &[i32],
    past_len: usize,
    cfg: &NemoChonkConfig,
) -> Result<(), String> {
    let (Some(mtp), Some(mtp_sc)) = (stage.mtp.as_ref(), stage.mtp_scratch.as_ref()) else {
        return Ok(());
    };
    let s = toks.len();
    if s == 0 {
        return Ok(());
    }
    let d = cfg.dim;
    let fh = stage.d_final_h.as_ref().unwrap();
    let h_last_ptr = stage.mtp_slots[slot_id].h_last_target.ptr;
    let mut cur_past = stage.mtp_slots[slot_id].past_len;

    // If continuing past position 0, pair carried H[past_len - 1] with toks[0]
    {
        let side = stage.side_exec();
        if past_len > 0 {
            let t0 = toks[0].to_le_bytes();
            mtp_sc.d_tok_ids.copy_from_host_async(&t0)?;
            run_mtp_forward(
                &stage.cublas,
                mtp,
                &stage.mtp_slots[slot_id],
                mtp_sc,
                &stage.scratch,
                mtp_sc.d_tok_ids.ptr as *const i32,
                h_last_ptr,
                mtp_sc.out_h.ptr,
                1,
                cur_past,
                None,
                Some(&side),
                cfg,
            )?;
            cur_past += 1;
        }

        // Pair toks[1..s] with d_final_h[0..s-1]
        if s > 1 {
            let tail = &toks[1..s];
            let t_bytes = unsafe {
                std::slice::from_raw_parts(tail.as_ptr() as *const u8, tail.len() * 4)
            };
            mtp_sc.d_tok_ids.copy_from_host_async(t_bytes)?;
            run_mtp_forward(
                &stage.cublas,
                mtp,
                &stage.mtp_slots[slot_id],
                mtp_sc,
                &stage.scratch,
                mtp_sc.d_tok_ids.ptr as *const i32,
                fh.ptr,
                mtp_sc.out_h.ptr,
                s - 1,
                cur_past,
                None,
                Some(&side),
                cfg,
            )?;
            cur_past += s - 1;
        }
    }
    stage.mtp_slots[slot_id].past_len = cur_past;

    // Save last token's target hidden state d_final_h[s - 1] -> mtp_slot.h_last_target
    let last_h = unsafe { (fh.ptr as *const u8).add((s - 1) * d * 2) as *const _ };
    check(
        unsafe { breadgin_memcpy_d2d_async(h_last_ptr, last_h, d * 2) },
        "nc_mtp_save_chunk_h",
    )
}

/// Helper: invoke the Stage-3 draft LM head argmax (W4 group-32 __dp4a by default, or INT8 opt-in).
#[inline]
unsafe fn launch_draft_lm_argmax(
    stage: &NemoChonkStage,
    x_bf16: *const std::ffi::c_void,
    out_argmax: *mut i32,
    s: i32,
    vocab: i32,
    dim: i32,
) -> Result<(), String> {
    let d_logits = stage.d_logits.as_ref().unwrap();
    if stage.use_w4_draft {
        let out_w4 = stage.output_weight_w4.as_ref().unwrap();
        let out_w4_sc = stage.output_weight_w4_scale.as_ref().unwrap();
        check(
            nemochonk_lm_head_w4_argmax_bf16(
                x_bf16,
                out_w4.ptr as *const u8,
                out_w4_sc.ptr,
                d_logits.ptr,
                out_argmax,
                s,
                vocab,
                dim,
            ),
            "nc_mtp_lm_w4_am",
        )
    } else {
        let out_i8 = stage.output_weight_i8.as_ref().unwrap();
        let out_sc = stage.output_weight_i8_scale.as_ref().unwrap();
        check(
            nemochonk_lm_head_i8_argmax_bf16(
                x_bf16,
                out_i8.ptr as *const i8,
                out_sc.ptr as *const f32,
                d_logits.ptr,
                out_argmax,
                s,
                vocab,
                dim,
            ),
            "nc_mtp_lm_i8_am",
        )
    }
}

/// GPU-side repetition penalty + batch sampling (or exact Leviathan stochastic rejection sampling!)
/// on Stage 3 `d_logits[logits_row_off .. logits_row_off + s]`. Zero 4.2 MiB PCIe D2H!
#[allow(clippy::too_many_arguments)]
fn run_gpu_sample_verify_on_stage3(
    stage: &NemoChonkStage,
    slot_id: usize,
    s: usize,
    logits_row_off: usize,
    scfg: &GpuSampleCfg,
    verify_toks: Option<&[i32]>,
    h_scalars: &HostPinnedBuf,
    cfg: &NemoChonkConfig,
) -> Result<([i32; MTP_MAX_VERIFY], usize), String> {
    let v = cfg.vocab_size;
    let d_logits = stage.d_logits.as_ref().unwrap();
    let d_scratch = stage.d_sample_scratch.as_ref().unwrap();
    let d_seeds = stage.d_sample_seeds.as_ref().unwrap();
    let d_recent = stage.d_sample_recent.as_ref().unwrap();
    let d_extra = stage.d_sample_extra_toks.as_ref().unwrap();
    let d_out_toks = stage.d_sample_out_toks.as_ref().unwrap();
    let d_accepted = stage.d_sample_accepted.as_ref().unwrap();

    // Stage seeds + recent + extra_toks in pinned h_scalars (bytes 256..768)
    let h_base = h_scalars.ptr as *mut u8;
    unsafe {
        let seeds_h = h_base.add(256) as *mut u64;
        for i in 0..s {
            *seeds_h.add(i) = scfg.seeds[i];
        }
        check(
            breadgin_memcpy_h2d_async(d_seeds.ptr, seeds_h as *const _, s * 8),
            "nc_samp_seeds_h2d",
        )?;
        let use_rep = (scfg.repetition_penalty - 1.0).abs() > 1e-4;
        if use_rep {
            if scfg.recent_len > 0 {
                let rec_h = h_base.add(384) as *mut i32;
                std::ptr::copy_nonoverlapping(scfg.recent.as_ptr(), rec_h, scfg.recent_len);
                check(
                    breadgin_memcpy_h2d_async(d_recent.ptr, rec_h as *const _, scfg.recent_len * 4),
                    "nc_samp_rec_h2d",
                )?;
            }
            let extra_ptr = if let Some(vt) = verify_toks {
                if vt.len() > 1 {
                    // For verify row t > 0, tokens vt[1..=t] were emitted before row t
                    let ext_h = h_base.add(640) as *mut i32;
                    for i in 0..(vt.len() - 1) {
                        *ext_h.add(i) = vt[1 + i];
                    }
                    check(
                        breadgin_memcpy_h2d_async(d_extra.ptr, ext_h as *const _, (vt.len() - 1) * 4),
                        "nc_samp_ext_h2d",
                    )?;
                    d_extra.ptr as *const i32
                } else {
                    std::ptr::null()
                }
            } else {
                std::ptr::null()
            };
            let logits_ptr = (d_logits.ptr as *mut f32).add(logits_row_off * v);
            check(
                nemochonk_apply_rep_penalty_f32_dev(
                    logits_ptr,
                    d_recent.ptr as *const i32,
                    scfg.recent_len as i32,
                    extra_ptr,
                    s as i32,
                    v as i32,
                    scfg.repetition_penalty,
                ),
                "nc_samp_rep_pen",
            )?;
        }

        let logits_ptr = (d_logits.ptr as *const f32).add(logits_row_off * v);
        let do_reject = scfg.stochastic_reject && s > 1 && stage.mtp_slots.get(slot_id).is_some();
        if do_reject {
            let ms = &stage.mtp_slots[slot_id];
            let num_drafts = (s - 1) as i32;
            check(
                nemochonk_spec_reject_sample_f32_dev(
                    logits_ptr,
                    ms.d_draft_logits.ptr as *const f32,
                    ms.d_draft_ids.ptr as *const i32,
                    ms.d_draft_q_meta.ptr as *const f32,
                    ms.d_draft_q_tid.ptr as *const i32,
                    d_scratch.ptr,
                    s as i32,
                    num_drafts,
                    v as i32,
                    scfg.temperature,
                    scfg.min_p,
                    scfg.top_k,
                    scfg.top_p,
                    d_seeds.ptr as *const u64,
                    d_out_toks.ptr as *mut i32,
                    d_accepted.ptr as *mut i32,
                ),
                "nc_samp_spec_reject",
            )?;
            let out_h = h_base.add(704) as *mut i32;
            let acc_h = h_base.add(768) as *mut i32;
            check(
                breadgin_memcpy_d2h_async(out_h as *mut _, d_out_toks.ptr, s * 4),
                "nc_samp_out_d2h",
            )?;
            check(
                breadgin_memcpy_d2h_async(acc_h as *mut _, d_accepted.ptr, (s - 1) * 4),
                "nc_samp_acc_d2h",
            )?;
            stage.stream.sync()?;
            let mut out = [0i32; MTP_MAX_VERIFY];
            for i in 0..s {
                out[i] = *out_h.add(i);
            }
            let mut a = 0usize;
            while a < s - 1 && *acc_h.add(a) != 0 {
                a += 1;
            }
            Ok((out, a))
        } else {
            check(
                nemochonk_sample_batch_f32_dev(
                    logits_ptr,
                    d_scratch.ptr,
                    s as i32,
                    v as i32,
                    scfg.temperature,
                    scfg.min_p,
                    scfg.top_k,
                    scfg.top_p,
                    d_seeds.ptr as *const u64,
                    d_out_toks.ptr as *mut i32,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                ),
                "nc_samp_batch",
            )?;
            let out_h = h_base.add(704) as *mut i32;
            check(
                breadgin_memcpy_d2h_async(out_h as *mut _, d_out_toks.ptr, s * 4),
                "nc_samp_out_d2h",
            )?;
            stage.stream.sync()?;
            let mut out = [0i32; MTP_MAX_VERIFY];
            for i in 0..s {
                out[i] = *out_h.add(i);
            }
            let mut a = 0usize;
            if s > 1 {
                while a < s - 1 && out[a] == scfg.draft_ids[a] {
                    a += 1;
                }
            }
            Ok((out, a))
        }
    }
}

/// Adaptive MTP drafter (`k ∈ 2..=7`) on Stage 3:
/// - Greedy (`stochastic == None`): 100% CUDA-Graphed using W4 group-32 __dp4a LM head (~300 us/draft!)
/// - Stochastic (`stochastic == Some(scfg)`): W4 __dp4a logits + GPU sampler saving exact draft
///   distributions `d_draft_logits / q_meta` on GPU 3 for lossless Leviathan rejection sampling!
#[allow(clippy::too_many_arguments)]
fn run_mtp_draft_on_stage3(
    stage: &mut NemoChonkStage,
    slot_id: usize,
    feed_tokens: &[i32],
    from_verify_h: bool,
    k: usize,
    stochastic: Option<&GpuSampleCfg>,
    h_scalars: &HostPinnedBuf,
    cfg: &NemoChonkConfig,
    telemetry: &LiveTelemetry,
) -> Result<[i32; MTP_MAX_DEPTH], String> {
    let t_st = Instant::now();
    let sa = &telemetry.stages[stage.tel_stage_idx];
    let now_m = now_epoch_ms();
    sa.phase.store(4, Ordering::Relaxed);
    sa.last_active_ms.store(now_m, Ordering::Relaxed);
    telemetry.dflash2_last_active_ms.store(now_m, Ordering::Relaxed);
    set_device(stage.dev)?;
    stage.stream.activate()?;

    let d = cfg.dim;
    let v = cfg.vocab_size;
    let k = k.clamp(2, MTP_MAX_DEPTH);
    let n_feed = feed_tokens.len().clamp(1, MTP_MAX_VERIFY);
    let mtp = stage.mtp.as_ref().ok_or("MTP not loaded on stage 3")?;
    let mtp_sc = stage.mtp_scratch.as_ref().unwrap();
    let d_am = stage.d_argmax.as_ref().unwrap();
    let sc_ptr = h_scalars.ptr as *mut i32;

    let cur_mtp_past = stage.mtp_slots[slot_id].past_len;
    let committed_mtp_past = cur_mtp_past + n_feed;

    // Stage feed_tokens[0..n_feed] and mtp_past[0..k] in pinned memory -> async H2D
    for i in 0..n_feed {
        unsafe { *sc_ptr.add(4 + i) = feed_tokens[i]; }
    }
    unsafe { *sc_ptr.add(36) = cur_mtp_past as i32; }
    for step in 1..k {
        unsafe { *sc_ptr.add(36 + step) = (committed_mtp_past + step - 1) as i32; }
    }
    check(
        unsafe { breadgin_memcpy_h2d_async(mtp_sc.d_tok_ids.ptr, sc_ptr.add(4) as *const _, n_feed * 4) },
        "nc_mtp_toks_h2d",
    )?;
    check(
        unsafe { breadgin_memcpy_h2d_async(mtp_sc.d_mtp_past.ptr, sc_ptr.add(36) as *const _, k * 4) },
        "nc_mtp_past_h2d",
    )?;

    // Stochastic drafting path (temperature > 0): saves exact q_j logits & q_meta into MtpSlotState!
    if let Some(scfg) = stochastic {
        let out_w4 = stage.output_weight_w4.as_ref().unwrap();
        let out_w4_sc = stage.output_weight_w4_scale.as_ref().unwrap();
        let d_scratch = stage.d_sample_scratch.as_ref().unwrap();
        let d_seeds = stage.d_sample_seeds.as_ref().unwrap();
        let side = stage.side_exec();

        // Stage k independent draft seeds in pinned memory
        let mut rng_s = scfg.next_draft_seed ^ (cur_mtp_past as u64).wrapping_mul(0x9E3779B97F4A7C15);
        unsafe {
            let seeds_h = (h_scalars.ptr as *mut u8).add(256) as *mut u64;
            for step in 0..k {
                *seeds_h.add(step) = next_rng_u64(&mut rng_s);
            }
            check(
                breadgin_memcpy_h2d_async(d_seeds.ptr, seeds_h as *const _, k * 8),
                "nc_mtp_stoch_seeds",
            )?;
        }

        let ms = &stage.mtp_slots[slot_id];
        let h_in_ptr = if from_verify_h {
            ms.h_verify.ptr as *const _
        } else {
            ms.h_last_target.ptr as *const _
        };
        // Step 0
        run_mtp_forward(
            &stage.cublas,
            mtp,
            ms,
            mtp_sc,
            &stage.scratch,
            mtp_sc.d_tok_ids.ptr as *const i32,
            h_in_ptr,
            mtp_sc.out_h.ptr,
            n_feed,
            cur_mtp_past,
            None,
            Some(&side),
            cfg,
        )?;
        let last_out_h = unsafe { (mtp_sc.out_h.ptr as *const u8).add((n_feed - 1) * d * 2) as *const _ };
        check(
            unsafe { breadgin_memcpy_d2d_async(mtp_sc.h_carry.ptr, last_out_h, d * 2) },
            "nc_mtp_stoch_h_carry",
        )?;
        unsafe {
            check(
                nemochonk_lm_head_w4_logits_bf16(
                    mtp_sc.h_carry.ptr,
                    out_w4.ptr as *const u8,
                    out_w4_sc.ptr,
                    ms.d_draft_logits.ptr as *mut f32,
                    1,
                    v as i32,
                    d as i32,
                ),
                "nc_mtp_w4_log_0",
            )?;
            check(
                nemochonk_sample_batch_f32_dev(
                    ms.d_draft_logits.ptr as *const f32,
                    d_scratch.ptr,
                    1,
                    v as i32,
                    scfg.temperature,
                    scfg.min_p,
                    scfg.top_k,
                    scfg.top_p,
                    d_seeds.ptr as *const u64,
                    ms.d_draft_ids.ptr as *mut i32,
                    ms.d_draft_q_meta.ptr as *mut f32,
                    ms.d_draft_q_tid.ptr as *mut i32,
                ),
                "nc_mtp_stoch_samp_0",
            )?;
        }

        // Steps 1..k
        for step in 1..k {
            let tok_in_ptr = unsafe { (ms.d_draft_ids.ptr as *const i32).add(step - 1) };
            let tok_out_ptr = unsafe { (ms.d_draft_ids.ptr as *mut i32).add(step) };
            let log_out_ptr = unsafe { (ms.d_draft_logits.ptr as *mut f32).add(step * v) };
            let qm_out_ptr = unsafe { (ms.d_draft_q_meta.ptr as *mut f32).add(step * 4) };
            let qt_out_ptr = unsafe { (ms.d_draft_q_tid.ptr as *mut i32).add(step) };
            let seed_ptr = unsafe { (d_seeds.ptr as *const u64).add(step) };
            run_mtp_forward(
                &stage.cublas,
                mtp,
                ms,
                mtp_sc,
                &stage.scratch,
                tok_in_ptr,
                mtp_sc.h_carry.ptr,
                mtp_sc.h_carry.ptr,
                1,
                committed_mtp_past + step - 1,
                None,
                Some(&side),
                cfg,
            )?;
            unsafe {
                check(
                    nemochonk_lm_head_w4_logits_bf16(
                        mtp_sc.h_carry.ptr,
                        out_w4.ptr as *const u8,
                        out_w4_sc.ptr,
                        log_out_ptr,
                        1,
                        v as i32,
                        d as i32,
                    ),
                    "nc_mtp_w4_log_s",
                )?;
                check(
                    nemochonk_sample_batch_f32_dev(
                        log_out_ptr as *const f32,
                        d_scratch.ptr,
                        1,
                        v as i32,
                        scfg.temperature,
                        scfg.min_p,
                        scfg.top_k,
                        scfg.top_p,
                        seed_ptr,
                        tok_out_ptr,
                        qm_out_ptr,
                        qt_out_ptr,
                    ),
                    "nc_mtp_stoch_samp_s",
                )?;
            }
        }
        stage.mtp_slots[slot_id].past_len = committed_mtp_past;
        check(
            unsafe { breadgin_memcpy_d2h_async(sc_ptr.add(20) as *mut _, stage.mtp_slots[slot_id].d_draft_ids.ptr, k * 4) },
            "nc_mtp_stoch_d2h",
        )?;
        stage.stream.sync()?;
        let mut drafts = [0i32; MTP_MAX_DEPTH];
        for step in 0..k {
            drafts[step] = unsafe { *sc_ptr.add(20 + step) };
        }
        telemetry.stages[stage.tel_stage_idx]
            .last_step_us
            .store(t_st.elapsed().as_micros() as u64, Ordering::Relaxed);
        return Ok(drafts);
    }

    // Greedy path: 100% CUDA-Graphed Step 0 + Steps 1..k with W4 __dp4a LM head + SideExec!
    let side = stage.side_exec();
    if from_verify_h {
        let g0_idx = n_feed - 1;
        if stage.mtp_slots[slot_id].graph_draft_step0[g0_idx].is_none() {
            stage.stream.sync()?;
            let h_verify_ptr = stage.mtp_slots[slot_id].h_verify.ptr as *const _;
            let last_out_h = unsafe {
                (mtp_sc.out_h.ptr as *const u8).add((n_feed - 1) * d * 2) as *const _
            };
            let graph = capture_graph(&stage.stream, || {
                run_mtp_forward(
                    &stage.cublas,
                    mtp,
                    &stage.mtp_slots[slot_id],
                    mtp_sc,
                    &stage.scratch,
                    mtp_sc.d_tok_ids.ptr as *const i32,
                    h_verify_ptr,
                    mtp_sc.out_h.ptr,
                    n_feed,
                    0,
                    Some(&mtp_sc.d_mtp_past),
                    Some(&side),
                    cfg,
                )?;
                check(
                    unsafe { breadgin_memcpy_d2d_async(mtp_sc.h_carry.ptr, last_out_h, d * 2) },
                    "nc_mtp_h_carry_g0",
                )?;
                unsafe {
                    launch_draft_lm_argmax(
                        stage,
                        mtp_sc.h_carry.ptr,
                        d_am.ptr as *mut i32,
                        1,
                        v as i32,
                        d as i32,
                    )
                }
            })?;
            stage.mtp_slots[slot_id].graph_draft_step0[g0_idx] = Some(graph);
        }
        stage.mtp_slots[slot_id].graph_draft_step0[g0_idx]
            .as_ref()
            .unwrap()
            .launch(&stage.stream)?;
    } else {
        // Initial post-prefill draft (once per request): reads h_last_target
        let h_last_ptr = stage.mtp_slots[slot_id].h_last_target.ptr as *const _;
        run_mtp_forward(
            &stage.cublas,
            mtp,
            &stage.mtp_slots[slot_id],
            mtp_sc,
            &stage.scratch,
            mtp_sc.d_tok_ids.ptr as *const i32,
            h_last_ptr,
            mtp_sc.out_h.ptr,
            n_feed,
            cur_mtp_past,
            None,
            Some(&side),
            cfg,
        )?;
        let last_out_h = unsafe {
            (mtp_sc.out_h.ptr as *const u8).add((n_feed - 1) * d * 2) as *const _
        };
        check(
            unsafe { breadgin_memcpy_d2d_async(mtp_sc.h_carry.ptr, last_out_h, d * 2) },
            "nc_mtp_h_carry",
        )?;
        unsafe {
            launch_draft_lm_argmax(
                stage,
                mtp_sc.h_carry.ptr,
                d_am.ptr as *mut i32,
                1,
                v as i32,
                d as i32,
            )?;
        }
    }
    stage.mtp_slots[slot_id].past_len = committed_mtp_past;

    // Steps 1..k: 100% CUDA-Graphed autoregressive draft chain!
    let gt_idx = k - 1;
    if stage.mtp_slots[slot_id].graph_draft_tail[gt_idx].is_none() {
        stage.stream.sync()?;
        let mut past_views: Vec<DeviceBuf> = Vec::with_capacity(k);
        for step in 0..k {
            past_views.push(DeviceBuf {
                dev: stage.dev,
                ptr: unsafe { (mtp_sc.d_mtp_past.ptr as *mut u8).add(step * 4) as *mut _ },
                bytes: 4,
            });
        }
        let side = stage.side_exec();
        let graph = capture_graph(&stage.stream, || {
            for step in 1..k {
                let tok_in_ptr = unsafe { (d_am.ptr as *const i32).add(step - 1) };
                let tok_out_ptr = unsafe { (d_am.ptr as *mut i32).add(step) };
                run_mtp_forward(
                    &stage.cublas,
                    mtp,
                    &stage.mtp_slots[slot_id],
                    mtp_sc,
                    &stage.scratch,
                    tok_in_ptr,
                    mtp_sc.h_carry.ptr,
                    mtp_sc.h_carry.ptr,
                    1,
                    0,
                    Some(&past_views[step]),
                    Some(&side),
                    cfg,
                )?;
                unsafe {
                    launch_draft_lm_argmax(
                        stage,
                        mtp_sc.h_carry.ptr,
                        tok_out_ptr,
                        1,
                        v as i32,
                        d as i32,
                    )?;
                }
            }
            Ok(())
        });
        for v in past_views {
            std::mem::forget(v);
        }
        stage.mtp_slots[slot_id].graph_draft_tail[gt_idx] = Some(graph?);
    }

    stage.mtp_slots[slot_id].graph_draft_tail[gt_idx]
        .as_ref()
        .unwrap()
        .launch(&stage.stream)?;
    check(
        unsafe { breadgin_memcpy_d2h_async(sc_ptr.add(20) as *mut _, d_am.ptr, k * 4) },
        "nc_mtp_drafts_d2h",
    )?;
    stage.stream.sync()?;

    let mut drafts = [0i32; MTP_MAX_DEPTH];
    for step in 0..k {
        drafts[step] = unsafe { *sc_ptr.add(20 + step) };
    }
    telemetry.stages[stage.tel_stage_idx]
        .last_step_us
        .store(t_st.elapsed().as_micros() as u64, Ordering::Relaxed);
    Ok(drafts)
}

/// Evaluates acceptance inline on Stage 3 right after `RunVerify` / `RunVerifyBatch2`
/// (supports BOTH greedy AND exact stochastic rejection sampling!) and immediately runs
/// the next MTP draft on GPU 3 (zero extra round-trip!).
#[allow(clippy::too_many_arguments)]
fn maybe_run_fused_draft(
    stage: &mut NemoChonkStage,
    slot_id: usize,
    target_toks: [i32; MTP_MAX_VERIFY],
    accepted_override: Option<usize>,
    plan: &FusedDraftPlan,
    h_scalars: &HostPinnedBuf,
    cfg: &NemoChonkConfig,
    telemetry: &LiveTelemetry,
) -> Result<StepOutput, String> {
    let cur_k = plan.s - 1;
    let a = if let Some(acc) = accepted_override {
        acc.min(cur_k)
    } else {
        let mut c = 0usize;
        while c < cur_k && plan.verify_toks[1 + c] == target_toks[c] {
            c += 1;
        }
        c
    };
    let n_adv = a + 1;
    let mut emitted = [0i32; MTP_MAX_VERIFY];
    for i in 0..a {
        emitted[i] = plan.verify_toks[1 + i];
    }
    emitted[a] = target_toks[a];

    let hits_eos = emitted[..n_adv].contains(&plan.eos_id);
    let hits_len = n_adv >= plan.max_emit
        || (plan.seq_len_before + n_adv + MTP_MAX_VERIFY + 2 >= plan.max_seq);

    if hits_eos || hits_len || stage.mtp.is_none() {
        return Ok(StepOutput::VerifyAndDraft {
            target_toks,
            accepted_count: a,
            next_drafts: None,
            next_k: 0,
        });
    }

    let new_ema_acc = plan.ema_acc * 0.85 + (a as f64);
    let new_ema_rej = plan.ema_rej * 0.85 + if a < cur_k { 1.0 } else { 0.0 };
    let next_k = choose_adaptive_k(new_ema_acc, new_ema_rej);
    let stoch_draft = plan
        .sample_cfg
        .as_ref()
        .filter(|sc| sc.stochastic_reject);
    let next_drafts = run_mtp_draft_on_stage3(
        stage,
        slot_id,
        &emitted[..n_adv],
        true,
        next_k,
        stoch_draft,
        h_scalars,
        cfg,
        telemetry,
    )?;
    Ok(StepOutput::VerifyAndDraft {
        target_toks,
        accepted_count: a,
        next_drafts: Some(next_drafts),
        next_k,
    })
}

/// Batched B=2 greedy fused MTP draft on Stage 3: when both slots continue with the same `next_k`
/// and W4 draft LM head is active, shares `nemochonk_lm_head_w4_argmax_bf16(..., S=2)` across BOTH
/// slots (halves Stage-3 draft LM-head HBM reads under concurrent load!).
#[allow(clippy::too_many_arguments)]
fn maybe_run_fused_draft_batch2_greedy(
    stage: &mut NemoChonkStage,
    slot_ids: [usize; 2],
    target_toks: [[i32; MTP_MAX_VERIFY]; 2],
    plans: &[FusedDraftPlan; 2],
    h_scalars: &HostPinnedBuf,
    cfg: &NemoChonkConfig,
    telemetry: &LiveTelemetry,
) -> Result<(StepOutput, StepOutput), String> {
    let mut a_arr = [0usize; 2];
    let mut n_adv = [0usize; 2];
    let mut emitted = [[0i32; MTP_MAX_VERIFY]; 2];
    let mut cont = [false; 2];
    let mut next_k = [0usize; 2];

    for bi in 0..2 {
        let cur_k = plans[bi].s - 1;
        let mut a = 0usize;
        while a < cur_k && plans[bi].verify_toks[1 + a] == target_toks[bi][a] {
            a += 1;
        }
        a_arr[bi] = a;
        n_adv[bi] = a + 1;
        for i in 0..a {
            emitted[bi][i] = plans[bi].verify_toks[1 + i];
        }
        emitted[bi][a] = target_toks[bi][a];
        let hits_eos = emitted[bi][..n_adv[bi]].contains(&plans[bi].eos_id);
        let hits_len = n_adv[bi] >= plans[bi].max_emit
            || (plans[bi].seq_len_before + n_adv[bi] + MTP_MAX_VERIFY + 2 >= plans[bi].max_seq);
        if !hits_eos && !hits_len && stage.mtp.is_some() {
            let new_ema_acc = plans[bi].ema_acc * 0.85 + (a as f64);
            let new_ema_rej = plans[bi].ema_rej * 0.85 + if a < cur_k { 1.0 } else { 0.0 };
            next_k[bi] = choose_adaptive_k(new_ema_acc, new_ema_rej);
            cont[bi] = true;
        }
    }

    // Fast path: both continue with same next_k and W4 draft LM head -> share S=2 W4 LM head!
    if cont[0] && cont[1] && next_k[0] == next_k[1] && stage.use_w4_draft {
        let k = next_k[0].clamp(2, MTP_MAX_DEPTH);
        let d = cfg.dim;
        let v = cfg.vocab_size;
        let mtp = stage.mtp.as_ref().unwrap();
        let mtp_sc = stage.mtp_scratch.as_ref().unwrap();
        let d_am = stage.d_argmax.as_ref().unwrap();
        let side = stage.side_exec();
        let sc_ptr = h_scalars.ptr as *mut i32;

        // Step 0 for both slots -> copy each slot's final out_h into h_carry2[0..2] -> ONE S=2 W4 LM head!
        let mut comm_past = [0usize; 2];
        for bi in 0..2 {
            let sid = slot_ids[bi];
            let nf = n_adv[bi];
            let cur_p = stage.mtp_slots[sid].past_len;
            comm_past[bi] = cur_p + nf;
            for i in 0..nf {
                unsafe { *sc_ptr.add(4 + i) = emitted[bi][i]; }
            }
            check(
                unsafe { breadgin_memcpy_h2d_async(mtp_sc.d_tok_ids.ptr, sc_ptr.add(4) as *const _, nf * 4) },
                "nc_b2_mtp_t0",
            )?;
            let ms = &stage.mtp_slots[sid];
            run_mtp_forward(
                &stage.cublas,
                mtp,
                ms,
                mtp_sc,
                &stage.scratch,
                mtp_sc.d_tok_ids.ptr as *const i32,
                ms.h_verify.ptr,
                mtp_sc.out_h.ptr,
                nf,
                cur_p,
                None,
                Some(&side),
                cfg,
            )?;
            let src_h = unsafe { (mtp_sc.out_h.ptr as *const u8).add((nf - 1) * d * 2) as *const _ };
            let dst_h = unsafe { (mtp_sc.h_carry2.ptr as *mut u8).add(bi * d * 2) as *mut _ };
            check(
                unsafe { breadgin_memcpy_d2d_async(dst_h, src_h, d * 2) },
                "nc_b2_mtp_hc0",
            )?;
        }
        // Single S=2 W4 LM head writes d_am[0] (slot 0, step 0) and d_am[1] (slot 1, step 0)
        unsafe {
            launch_draft_lm_argmax(
                stage,
                mtp_sc.h_carry2.ptr,
                d_am.ptr as *mut i32,
                2,
                v as i32,
                d as i32,
            )?;
        }

        // Steps 1..k: run MTP forward per slot using d_am[(step-1)*2 + bi], then ONE S=2 W4 LM head!
        for step in 1..k {
            for bi in 0..2 {
                let sid = slot_ids[bi];
                let tok_in = unsafe { (d_am.ptr as *const i32).add((step - 1) * 2 + bi) };
                let hc_ptr = unsafe { (mtp_sc.h_carry2.ptr as *mut u8).add(bi * d * 2) as *mut _ };
                run_mtp_forward(
                    &stage.cublas,
                    mtp,
                    &stage.mtp_slots[sid],
                    mtp_sc,
                    &stage.scratch,
                    tok_in,
                    hc_ptr as *const _,
                    hc_ptr,
                    1,
                    comm_past[bi] + step - 1,
                    None,
                    Some(&side),
                    cfg,
                )?;
            }
            let am_out = unsafe { (d_am.ptr as *mut i32).add(step * 2) };
            unsafe {
                launch_draft_lm_argmax(
                    stage,
                    mtp_sc.h_carry2.ptr,
                    am_out,
                    2,
                    v as i32,
                    d as i32,
                )?;
            }
        }
        drop(side);
        for bi in 0..2 {
            stage.mtp_slots[slot_ids[bi]].past_len = comm_past[bi];
        }
        check(
            unsafe { breadgin_memcpy_d2h_async(sc_ptr.add(20) as *mut _, d_am.ptr, 2 * k * 4) },
            "nc_b2_mtp_d2h",
        )?;
        stage.stream.sync()?;

        let mut d0 = [0i32; MTP_MAX_DEPTH];
        let mut d1 = [0i32; MTP_MAX_DEPTH];
        for step in 0..k {
            d0[step] = unsafe { *sc_ptr.add(20 + step * 2) };
            d1[step] = unsafe { *sc_ptr.add(20 + step * 2 + 1) };
        }
        return Ok((
            StepOutput::VerifyAndDraft {
                target_toks: target_toks[0],
                accepted_count: a_arr[0],
                next_drafts: Some(d0),
                next_k: k,
            },
            StepOutput::VerifyAndDraft {
                target_toks: target_toks[1],
                accepted_count: a_arr[1],
                next_drafts: Some(d1),
                next_k: k,
            },
        ));
    }

    // Fallback: independent per-slot fused draft
    let r0 = maybe_run_fused_draft(
        stage,
        slot_ids[0],
        target_toks[0],
        Some(a_arr[0]),
        &plans[0],
        h_scalars,
        cfg,
        telemetry,
    )?;
    let r1 = maybe_run_fused_draft(
        stage,
        slot_ids[1],
        target_toks[1],
        Some(a_arr[1]),
        &plans[1],
        h_scalars,
        cfg,
        telemetry,
    )?;
    Ok((r0, r1))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::thread;

    #[test]
    fn prefill_scheduler_throttles_with_active_decoders_and_restores_idle_cap() {
        let sched = PrefillScheduler::new(2);

        // Idle mode: up to PREFILL_INFLIGHT_IDLE (6) permits admitted immediately
        let mut idle_permits = Vec::new();
        for _ in 0..PREFILL_INFLIGHT_IDLE {
            let (p, dec_active) = sched.acquire_prefill_permit();
            assert!(!dec_active);
            idle_permits.push(p);
        }
        assert_eq!(sched.state.lock().unwrap().inflight_prefill, PREFILL_INFLIGHT_IDLE);
        idle_permits.clear();
        assert_eq!(sched.state.lock().unwrap().inflight_prefill, 0);

        // Active decoder mode: cap drops to 2 and decoders_active == true
        let dec = sched.enter_decoder();
        assert_eq!(sched.active_decoders(), 1);
        let (p1, a1) = sched.acquire_prefill_permit();
        let (p2, a2) = sched.acquire_prefill_permit();
        assert!(a1 && a2);
        assert_eq!(sched.state.lock().unwrap().inflight_prefill, 2);

        // A 3rd prefill thread must block until a permit drops or decoder exits
        let sched_c = Arc::clone(&sched);
        let (tx, rx) = mpsc::sync_channel(1);
        let h = thread::spawn(move || {
            let (_p3, dec_active) = sched_c.acquire_prefill_permit();
            let _ = tx.send(dec_active);
        });
        assert!(rx.recv_timeout(Duration::from_millis(25)).is_err());

        // Dropping 1 permit unblocks the waiting prefiller (still under decode mode)
        drop(p1);
        assert_eq!(rx.recv_timeout(Duration::from_secs(1)).unwrap(), true);
        h.join().unwrap();
        drop(p2);

        // Exiting decoder restores idle mode immediately
        drop(dec);
        assert_eq!(sched.active_decoders(), 0);
        let (_p4, dec_active) = sched.acquire_prefill_permit();
        assert!(!dec_active);
    }

    #[test]
    fn prefill_scheduler_yields_to_waiting_decoder_without_starving_prefill() {
        let sched = PrefillScheduler::new(2);
        let _dec = sched.enter_decoder();

        // While a decoder is waiting to enqueue (and fairness count < MAX_DECODES_BEFORE_PREFILL),
        // prefill yields to the decoder.
        let dq = sched.begin_decode_enqueue();
        let sched_c = Arc::clone(&sched);
        let (tx, rx) = mpsc::sync_channel(1);
        let h = thread::spawn(move || {
            let (_p, _) = sched_c.acquire_prefill_permit();
            let _ = tx.send(());
        });
        assert!(rx.recv_timeout(Duration::from_millis(25)).is_err());

        // Once the decode enqueue finishes, prefill proceeds immediately
        drop(dq);
        rx.recv_timeout(Duration::from_secs(1)).unwrap();
        h.join().unwrap();

        // Fairness bound: after MAX_DECODES_BEFORE_PREFILL consecutive decode enqueues,
        // prefill is NOT starved even while another decoder is waiting.
        for _ in 0..MAX_DECODES_BEFORE_PREFILL {
            let _g = sched.begin_decode_enqueue();
        }
        let _dq_hold = sched.begin_decode_enqueue();
        let (_p_fair, dec_active) = sched.acquire_prefill_permit();
        assert!(dec_active);
    }

    fn fake_pixtral_image(seed: u8, wt: usize, ht: usize) -> PreparedPixtralImage {
        let mut patches = vec![seed; 64];
        patches[0] = seed.wrapping_add(1);
        PreparedPixtralImage {
            ph: ht * 2,
            pw: wt * 2,
            ht,
            wt,
            patches_bf16: patches,
            tokens: vec![PIXTRAL_IMG_TOKEN_ID; wt * ht],
        }
    }

    #[test]
    fn multimodal_cache_key_hits_identical_images_and_misses_changed_images() {
        let img_a = fake_pixtral_image(0x2A, 2, 2); // 4 embeddings
        let mut img_a_changed = img_a.clone();
        img_a_changed.patches_bf16[37] ^= 0x01; // 1-bit flip, identical dimensions!

        // Turn 1 prompt: [1, 100, IMG x4, 200, 201]
        let turn1_ids = vec![1, 100, 10, 10, 10, 10, 200, 201];
        let turn1_key = NemoChonkPipeline::build_multimodal_cache_key(&turn1_ids, &[img_a.clone()]);
        assert_eq!(turn1_key.len(), turn1_ids.len());
        assert!(turn1_key[2..6].iter().all(|&id| id < 0 && id != i32::MIN));
        assert_eq!(turn1_key[0..2], [1, 100]);
        assert_eq!(turn1_key[6..8], [200, 201]);

        let pool = SlotPool::new(2);
        let (sid, m0, mut st) = pool.acquire_best(&turn1_key, false, i32::MIN);
        assert_eq!(m0, PrefixMatch::None);
        // Simulate Turn 1 prefill + 2 generated assistant tokens [300, 301]
        st.live_tokens = turn1_key.clone();
        st.live_tokens.extend_from_slice(&[300, 301]);
        pool.release_with_state(sid, st);

        // Turn 2: SAME image in history + Turn 1 reply + new user text [400, 401] -> FULL LIVE HIT!
        let mut turn2_same_ids = turn1_ids.clone();
        turn2_same_ids.extend_from_slice(&[300, 301, 400, 401]);
        let turn2_same_key =
            NemoChonkPipeline::build_multimodal_cache_key(&turn2_same_ids, &[img_a.clone()]);
        let (sid2, m_hit, st2) = pool.acquire_best(&turn2_same_key, false, i32::MIN);
        assert_eq!(sid2, sid);
        assert_eq!(m_hit, PrefixMatch::Live(10));
        pool.release_with_state(sid2, st2);

        // Turn 2 with a 1-bit modified image (same dimensions & token positions) -> MUST MISS!
        let turn2_diff_key =
            NemoChonkPipeline::build_multimodal_cache_key(&turn2_same_ids, &[img_a_changed]);
        let (sid3, m_miss, st3) = pool.acquire_best(&turn2_diff_key, false, i32::MIN);
        assert_eq!(m_miss, PrefixMatch::None);
        pool.release_with_state(sid3, st3);

        // Turn 3: same history + second image appended in suffix -> STILL HITS full cached prefix!
        let img_b = fake_pixtral_image(0x7F, 1, 2); // 2 embeddings
        let mut turn3_ids = turn2_same_ids.clone();
        turn3_ids.extend_from_slice(&[10, 10, 500]);
        let turn3_key =
            NemoChonkPipeline::build_multimodal_cache_key(&turn3_ids, &[img_a, img_b]);
        let (_sid4, m_hit2, st4) = pool.acquire_best(&turn3_key, false, i32::MIN);
        assert_eq!(m_hit2, PrefixMatch::Live(10));
        pool.release_with_state(_sid4, st4);
    }

    #[test]
    fn prefill_cancel_preserves_clean_prefix_and_rejects_mid_image_split() {
        let img = fake_pixtral_image(0x55, 2, 2); // 4 embeddings at positions [2..6)
        let prompt_ids = vec![1, 100, 10, 10, 10, 10, 200, 201, 202];
        let spans =
            NemoChonkPipeline::compute_multimodal_image_spans(&prompt_ids, &[img.clone()]).unwrap();
        assert_eq!(spans, vec![(2, 6)]);
        let key = NemoChonkPipeline::build_multimodal_cache_key(&prompt_ids, &[img]);

        // Cancel before any chunk finishes -> None
        assert_eq!(NemoChonkPipeline::select_cancelled_prefix(&key, &spans, 0), None);
        // Cancel cleanly before image starts (done_seq == 2) -> preserved!
        assert_eq!(
            NemoChonkPipeline::select_cancelled_prefix(&key, &spans, 2),
            Some(key[..2].to_vec())
        );
        // Cancel strictly inside image span (done_seq == 3, 4, 5) -> rejected cleanly!
        for mid in 3..6 {
            assert_eq!(
                NemoChonkPipeline::select_cancelled_prefix(&key, &spans, mid),
                None,
                "mid-image done_seq={} must not commit partial image",
                mid
            );
        }
        // Cancel cleanly at or after image end (done_seq == 6, 7) -> preserved!
        assert_eq!(
            NemoChonkPipeline::select_cancelled_prefix(&key, &spans, 6),
            Some(key[..6].to_vec())
        );
        assert_eq!(
            NemoChonkPipeline::select_cancelled_prefix(&key, &spans, 7),
            Some(key[..7].to_vec())
        );
        // Text-only prompt cancellation preserves any completed prefix > 0
        let text_ids = vec![1, 2, 3, 4, 5];
        assert_eq!(
            NemoChonkPipeline::select_cancelled_prefix(&text_ids, &[], 3),
            Some(vec![1, 2, 3])
        );
    }
}
