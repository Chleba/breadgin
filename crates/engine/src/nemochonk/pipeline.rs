//! 4-GPU Pipeline-Parallel (PP4) serving engine & tokenizer for NemoChonk-Nano-95B.
//!
//! Uses the MoE-balanced `[20, 16, 16, 20]` slot split across GPUs 0..3 (7 MoE +
//! 2 DSA layers per GPU), pinned-host XferLinks (PCIe Gen2 x4, no P2P required),
//! native packed-MXFP4 routed experts, and BF16 Sparse-MQA KV cache (supports up
//! to full 1,048,576 context on day one).

use crate::model::{sample_token_with_params, SamplingParams};
use crate::nemochonk::config::{BlockFfnKind, BlockMixerKind, NemoChonkConfig};
use crate::nemochonk::model::{run_block_forward, ConsolidatedShards, NemoChonkStage};
use crate::nemochonk::weights::SlotPlan;
use crate::pipeline::{
    now_epoch_ms, GenerateOutput, LayerMeta, LiveTelemetry, PrefillReady, PrefixMatch, SlotLease,
    SlotMeta, SlotPool, StageStaticMeta,
};
use glm5_kernels::*;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{mpsc, Arc};
use std::thread::JoinHandle;
use std::time::Instant;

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
        check(unsafe { glm5_malloc_host(&mut ptr, bytes.max(16)) }, "malloc_host")?;
        Ok(Self { ptr })
    }
}

impl Drop for HostPinnedBuf {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                let _ = glm5_free_host(self.ptr);
            }
            self.ptr = std::ptr::null_mut();
        }
    }
}

struct XferLink {
    host_buf: HostPinnedBuf,
}

enum StepOutput {
    Argmax(i32),
    Logits(Vec<f32>),
    None,
}

enum StageMsg {
    RunChunk {
        slot_id: usize,
        tokens: Option<Vec<i32>>, // Some on stage 0, None on stages 1..3
        s: usize,
        past_len: usize,
        want_output: WantOutput,
        reply: Option<mpsc::SyncSender<Result<StepOutput, String>>>,
        next_ready: Option<mpsc::SyncSender<Result<(), String>>>,
        prev_ready: Option<mpsc::Receiver<Result<(), String>>>,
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
    Shutdown,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum WantOutput {
    None,
    Argmax,
    Logits,
}

// ---------------------------------------------------------------------------
// 4-Stage Pipeline Engine
// ---------------------------------------------------------------------------

pub struct NemoChonkPipeline {
    pub config: NemoChonkConfig,
    pub num_slots: usize,
    pub max_seq_per_slot: usize,
    pub max_chunk_tokens: usize,
    pub telemetry: Arc<LiveTelemetry>,
    pool: Arc<SlotPool>,
    active_requests: Arc<AtomicUsize>,
    stage_txs: [mpsc::Sender<StageMsg>; 4],
    _links: [Arc<XferLink>; 3],
    _workers: Vec<JoinHandle<()>>,
}

impl NemoChonkPipeline {
    /// Load NemoChonk-Nano-95B across 4 GPUs (balanced `[20, 16, 16, 20]` split).
    /// If `max_seq_len == 0`, auto-sizes BF16 KV cache per slot from free VRAM up to 1,048,576.
    pub fn load(
        model_dir: &Path,
        num_slots: usize,
        max_seq_len: usize,
        max_chunk_tokens: usize,
        gpu_mem_util: f64,
    ) -> Result<Self, String> {
        let t0 = Instant::now();
        let cfg = NemoChonkConfig::load(model_dir)?;
        let n_dev = device_count()?;
        if n_dev < 4 {
            return Err(format!("NemoChonkPipeline requires 4 GPUs, found {}", n_dev));
        }
        let num_slots = num_slots.max(1);
        let max_chunk_tokens = max_chunk_tokens.clamp(16, 4096);

        // Estimate per-token KV bytes on each GPU (every stage has exactly 2 DSA layers):
        // 2 layers * (256 K + 256 V + 128 idx_K) * 2 B = 2,560 bytes/token/GPU.
        let kv_bytes_per_tok_per_gpu =
            2 * (2 * cfg.n_kv_heads * cfg.head_dim + cfg.dsa.head_dim) * 2;

        // Open consolidated shards mmap once (shared across 4 parallel loader threads).
        let shards = Arc::new(ConsolidatedShards::open(model_dir, None)?);

        // Determine max_seq_per_slot: reserve ~15 GiB weights + 1.5 GiB scratch/context per GPU
        // when auto-sizing before loading, or honor explicit user max_seq_len.
        let eff_max_seq = if max_seq_len > 0 {
            max_seq_len.min(cfg.max_position_embeddings)
        } else {
            let mut min_free = usize::MAX;
            for dev in 0..4 {
                let (free, _tot) = mem_get_info(dev)?;
                min_free = min_free.min(free);
            }
            let budget = ((min_free as f64) * gpu_mem_util) as usize;
            let weight_and_scratch_reserve = 17usize * 1024 * 1024 * 1024; // ~14.5 GiB MXFP4 weights + scratch
            let kv_budget = budget.saturating_sub(weight_and_scratch_reserve);
            let per_slot_toks = kv_budget / (num_slots * kv_bytes_per_tok_per_gpu).max(1);
            per_slot_toks.clamp(4096, cfg.max_position_embeddings)
        };

        eprintln!(
            "[nemochonk] Loading 40 blocks (72 slots, balanced 20/16/16/20, native MXFP4+BF16) \
             across 4 GPUs: num_slots={}, max_seq_per_slot={}, max_chunk_tokens={}",
            num_slots, eff_max_seq, max_chunk_tokens
        );

        // Load all 4 stages in parallel across GPUs 0..3
        let mut loaded_stages: Vec<Option<NemoChonkStage>> = vec![None, None, None, None];
        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for st_idx in 0..4 {
                let shards_c = Arc::clone(&shards);
                let cfg_c = cfg.clone();
                handles.push(scope.spawn(move || {
                    NemoChonkStage::load_stage(
                        &shards_c,
                        &cfg_c,
                        st_idx,
                        st_idx as i32,
                        max_chunk_tokens,
                        eff_max_seq,
                        num_slots,
                    )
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

        let stages: [NemoChonkStage; 4] = [
            loaded_stages[0].take().unwrap(),
            loaded_stages[1].take().unwrap(),
            loaded_stages[2].take().unwrap(),
            loaded_stages[3].take().unwrap(),
        ];

        // Build telemetry metadata
        let all_blocks = cfg.decoder_blocks()?;
        let mut layers_meta = Vec::with_capacity(all_blocks.len());
        for b in &all_blocks {
            let stage = SlotPlan::stage_of_slot(b.mixer_slot);
            layers_meta.push(LayerMeta {
                layer_idx: b.mixer_slot,
                gpu_id: stage as i32,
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
        let mut stages_meta = Vec::with_capacity(4);
        for st_idx in 0..4 {
            let (lo, hi) = SlotPlan::slots_for_stage(st_idx);
            let (free, tot) = mem_get_info(st_idx as i32).unwrap_or((0, 0));
            let n_moe = stages[st_idx]
                .blocks
                .iter()
                .filter(|b| b.spec.ffn == BlockFfnKind::ShortcutMoe)
                .count();
            let experts_gib = (n_moe as f64) * 1.594; // 512 MXFP4 experts + scales per MoE layer
            let used_gib = (tot.saturating_sub(free) as f64) / (1024.0 * 1024.0 * 1024.0);
            let total_gib = (tot as f64) / (1024.0 * 1024.0 * 1024.0);
            stages_meta.push(StageStaticMeta {
                gpu_id: st_idx as i32,
                layer_start: lo,
                layer_end: hi,
                fixed_gib: (used_gib - experts_gib).max(0.0),
                experts_gib,
                total_hbm_gib: total_gib,
                has_vision: false,
                has_dflash2: false,
            });
        }
        let telemetry = Arc::new(LiveTelemetry::new(num_slots, layers_meta, stages_meta));

        // 3 pinned host transfer buffers for wide-residual streams [max_chunk_tokens, 3, 3072] BF16
        let stream_bytes = max_chunk_tokens * cfg.residual.wide_residual.num_residuals * cfg.dim * 2;
        let links: [Arc<XferLink>; 3] = [
            Arc::new(XferLink {
                host_buf: HostPinnedBuf::alloc(stream_bytes)?,
            }),
            Arc::new(XferLink {
                host_buf: HostPinnedBuf::alloc(stream_bytes)?,
            }),
            Arc::new(XferLink {
                host_buf: HostPinnedBuf::alloc(stream_bytes)?,
            }),
        ];

        // Spawn 4 dedicated stage worker threads
        let mut txs = Vec::with_capacity(4);
        let mut workers = Vec::with_capacity(4);
        for (st_idx, stage) in stages.into_iter().enumerate() {
            let (tx, rx) = mpsc::channel::<StageMsg>();
            txs.push(tx);
            let prev_link = if st_idx > 0 {
                Some(Arc::clone(&links[st_idx - 1]))
            } else {
                None
            };
            let next_link = if st_idx < 3 {
                Some(Arc::clone(&links[st_idx]))
            } else {
                None
            };
            let cfg_c = cfg.clone();
            let telem_c = Arc::clone(&telemetry);
            let h = std::thread::Builder::new()
                .name(format!("nemochonk-stage-{}", st_idx))
                .spawn(move || {
                    stage_worker_loop(stage, rx, prev_link, next_link, cfg_c, telem_c);
                })
                .map_err(|e| format!("spawn stage {} worker: {}", st_idx, e))?;
            workers.push(h);
        }

        let stage_txs: [mpsc::Sender<StageMsg>; 4] = txs.try_into().unwrap();
        eprintln!(
            "[nemochonk] Ready in {:.2}s (4 stages, 53.94 GiB native MXFP4+BF16, max_seq={})",
            t0.elapsed().as_secs_f64(),
            eff_max_seq
        );

        Ok(Self {
            config: cfg,
            num_slots,
            max_seq_per_slot: eff_max_seq,
            max_chunk_tokens,
            telemetry,
            pool: Arc::new(SlotPool::new(num_slots)),
            active_requests: Arc::new(AtomicUsize::new(0)),
            stage_txs,
            _links: links,
            _workers: workers,
        })
    }

    pub fn active_requests(&self) -> usize {
        self.active_requests.load(Ordering::Relaxed)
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
        for st in 0..4 {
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
        for st in 0..4 {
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

    fn run_chunk(
        &self,
        slot_id: usize,
        tokens: &[i32],
        past_len: usize,
        want_output: WantOutput,
    ) -> Result<StepOutput, String> {
        let s = tokens.len();
        let (r01_tx, r01_rx) = mpsc::sync_channel(1);
        let (r12_tx, r12_rx) = mpsc::sync_channel(1);
        let (r23_tx, r23_rx) = mpsc::sync_channel(1);
        let (out_tx, out_rx) = mpsc::sync_channel(1);

        self.stage_txs[0]
            .send(StageMsg::RunChunk {
                slot_id,
                tokens: Some(tokens.to_vec()),
                s,
                past_len,
                want_output: WantOutput::None,
                reply: None,
                next_ready: Some(r01_tx),
                prev_ready: None,
            })
            .map_err(|_| "stage 0 closed".to_string())?;
        self.stage_txs[1]
            .send(StageMsg::RunChunk {
                slot_id,
                tokens: None,
                s,
                past_len,
                want_output: WantOutput::None,
                reply: None,
                next_ready: Some(r12_tx),
                prev_ready: Some(r01_rx),
            })
            .map_err(|_| "stage 1 closed".to_string())?;
        self.stage_txs[2]
            .send(StageMsg::RunChunk {
                slot_id,
                tokens: None,
                s,
                past_len,
                want_output: WantOutput::None,
                reply: None,
                next_ready: Some(r23_tx),
                prev_ready: Some(r12_rx),
            })
            .map_err(|_| "stage 2 closed".to_string())?;
        self.stage_txs[3]
            .send(StageMsg::RunChunk {
                slot_id,
                tokens: None,
                s,
                past_len,
                want_output,
                reply: Some(out_tx),
                next_ready: None,
                prev_ready: Some(r23_rx),
            })
            .map_err(|_| "stage 3 closed".to_string())?;

        out_rx.recv().map_err(|_| "stage 3 reply dropped".to_string())?
    }

    pub fn prefill_only(
        &self,
        slot: &mut SlotLease,
        prompt_ids: &[i32],
        want_logits: bool,
    ) -> Result<PrefillReady, String> {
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
            }
        }
        if cached_tokens == 0 {
            self.reset_slot(&mut slot.meta)?;
            slot.cache_state.live_tokens.clear();
            self.telemetry.cache_misses.fetch_add(1, Ordering::Relaxed);
        }

        let to_prefill = &prompt_ids[cached_tokens..];
        self.telemetry
            .total_prefilled_tokens
            .fetch_add(to_prefill.len() as u64, Ordering::Relaxed);

        let mut offset = 0usize;
        let mut final_out = StepOutput::None;
        while offset < to_prefill.len() {
            let chunk_len = (to_prefill.len() - offset).min(self.max_chunk_tokens);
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
            final_out = self.run_chunk(
                slot.meta.slot_id,
                &to_prefill[offset..offset + chunk_len],
                slot.meta.seq_len,
                want,
            )?;
            slot.meta.seq_len += chunk_len;
            offset += chunk_len;
        }

        slot.cache_state.live_tokens = prompt_ids.to_vec();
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
            StepOutput::None => (None, None),
        };

        Ok(PrefillReady {
            first_argmax,
            first_logits,
            prefill_ms,
            cached_tokens,
            has_images: false,
            has_dflash: false,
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
        mut on_tokens: TokF,
    ) -> Result<GenerateOutput, String>
    where
        EosF: Fn(i32) -> bool,
        TokF: FnMut(&[i32]) -> bool,
    {
        let mut rng_state = params
            .seed
            .unwrap_or_else(|| now_epoch_ms().wrapping_mul(6364136223846793005).wrapping_add(1));
        let mut gen_ids = Vec::with_capacity(max_new.min(4096));
        let mut recent = prompt_ids[prompt_ids.len().saturating_sub(64)..].to_vec();

        if max_new == 0 {
            return Ok(GenerateOutput {
                gen_ids,
                finish_reason: "length",
                prefill_ms: prefill.prefill_ms,
                spec_steps: 0,
                accepted_drafts: 0,
                cached_tokens: prefill.cached_tokens,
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
        let finish_reason;
        let want_decode = if params.is_greedy() && (params.repetition_penalty - 1.0).abs() <= 1e-4 {
            WantOutput::Argmax
        } else {
            WantOutput::Logits
        };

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
                break;
            }
            if gen_ids.len() >= max_new || slot.meta.seq_len + 1 >= self.max_seq_per_slot {
                finish_reason = "length";
                break;
            }

            let step_out = self.run_chunk(
                slot.meta.slot_id,
                &[next_tok],
                slot.meta.seq_len,
                want_decode,
            )?;
            slot.meta.seq_len += 1;
            slot.cache_state.live_tokens.push(next_tok);

            next_tok = match step_out {
                StepOutput::Argmax(id) => id,
                StepOutput::Logits(logits) => {
                    sample_token_with_params(&logits, &recent, params, &mut rng_state)
                }
                StepOutput::None => return Err("missing decode step output".to_string()),
            };
        }

        let decode_s = decode_t0.elapsed().as_secs_f64();
        if decode_s > 0.0 && !gen_ids.is_empty() {
            let tps = (gen_ids.len() as f64) / decode_s;
            self.telemetry
                .last_decode_tps_x10
                .store((tps * 10.0) as u64, Ordering::Relaxed);
        }

        Ok(GenerateOutput {
            gen_ids,
            finish_reason,
            prefill_ms: prefill.prefill_ms,
            spec_steps: 0,
            accepted_drafts: 0,
            cached_tokens: prefill.cached_tokens,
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

    pub fn read_expert_hist(&self) -> Result<Vec<(usize, Vec<u32>)>, String> {
        let mut all = Vec::new();
        for st in 0..4 {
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
        for st in 0..4 {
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
) {
    let _ = set_device(stage.dev);
    let _ = stage.stream.activate();
    let h_res = cfg.residual.wide_residual.num_residuals;
    let d = cfg.dim;
    let rms_eps = cfg.norm_eps.unwrap_or(1e-5) as f32;

    while let Ok(msg) = rx.recv() {
        match msg {
            StageMsg::Shutdown => break,
            StageMsg::ResetSlot { slot_id, reply } => {
                let res = set_device(stage.dev)
                    .and_then(|_| stage.stream.activate())
                    .and_then(|_| stage.slots[slot_id].reset());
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
                        stage.stream.sync()
                    });
                let _ = reply.send(res);
            }
            StageMsg::ReadExpertHist { reply } => {
                let _ = reply.send(stage.read_expert_hist(cfg.moe.num_experts));
            }
            StageMsg::ResetExpertHist { reply } => {
                let _ = reply.send(stage.reset_expert_hist());
            }
            StageMsg::RunChunk {
                slot_id,
                tokens,
                s,
                past_len,
                want_output,
                reply,
                next_ready,
                prev_ready,
            } => {
                let res: Result<StepOutput, String> = (|| {
                    set_device(stage.dev)?;
                    stage.stream.activate()?;
                    let stream_bytes = s * h_res * d * 2;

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
                                glm5_embedding_bf16(
                                    emb.ptr,
                                    d_tok.ptr as *const i32,
                                    emb_tmp.ptr,
                                    s as i32,
                                    d as i32,
                                )
                            },
                            "nc_embedding",
                        )?;
                        check(
                            unsafe {
                                glm5_mhc_expand_bf16(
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
                        }
                        let plink = prev_link.as_ref().unwrap();
                        check(
                            unsafe {
                                glm5_memcpy_h2d_async(
                                    stage.d_streams.ptr,
                                    plink.host_buf.ptr,
                                    stream_bytes,
                                )
                            },
                            "nc_stage_h2d",
                        )?;
                    }

                    // 2. Run all blocks owned by this stage
                    let slot_cache = &mut stage.slots[slot_id];
                    for (blk, st) in stage.blocks.iter().zip(slot_cache.states.iter()) {
                        run_block_forward(
                            &stage.cublas,
                            blk,
                            st,
                            &stage.scratch,
                            &stage.d_streams,
                            s,
                            past_len,
                            &cfg,
                        )?;
                    }
                    slot_cache.past_len = past_len + s;

                    telemetry.stages[stage.stage_idx]
                        .tokens_processed
                        .fetch_add(s as u64, Ordering::Relaxed);
                    telemetry.stages[stage.stage_idx]
                        .steps
                        .fetch_add(1, Ordering::Relaxed);

                    // 3. Hand off streams to next stage OR compute final logits on stage 3
                    if stage.stage_idx < 3 {
                        let nlink = next_link.as_ref().unwrap();
                        check(
                            unsafe {
                                glm5_memcpy_d2h_async(
                                    nlink.host_buf.ptr,
                                    stage.d_streams.ptr,
                                    stream_bytes,
                                )
                            },
                            "nc_stage_d2h",
                        )?;
                        stage.stream.sync()?;
                        Ok(StepOutput::None)
                    } else {
                        match want_output {
                            WantOutput::None => {
                                stage.stream.sync()?;
                                Ok(StepOutput::None)
                            }
                            WantOutput::Argmax | WantOutput::Logits => {
                                // Read final token's wide residual stream [1, 3, 3072] -> [1, 3072] BF16
                                let last_tok_ptr = unsafe {
                                    (stage.d_streams.ptr as *const u8)
                                        .add((s - 1) * h_res * d * 2)
                                        as *const std::ffi::c_void
                                };
                                let readout = stage.readout_logit.as_ref().unwrap();
                                let fnorm = stage.final_norm.as_ref().unwrap();
                                let out_w = stage.output_weight.as_ref().unwrap();
                                let fh = stage.d_final_h.as_ref().unwrap();
                                let d_logits = stage.d_logits.as_ref().unwrap();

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
                                check(
                                    unsafe {
                                        glm5_linear_bf16_to_f32(
                                            stage.cublas.raw,
                                            fh.ptr,
                                            out_w.ptr,
                                            d_logits.ptr as *mut f32,
                                            1,
                                            cfg.vocab_size as i32,
                                            d as i32,
                                        )
                                    },
                                    "nc_lm_head",
                                )?;

                                if want_output == WantOutput::Argmax {
                                    let mut best_id = 0i32;
                                    let d_am = stage.d_argmax.as_ref().unwrap();
                                    check(
                                        unsafe {
                                            glm5_argmax_batch_f32(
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
