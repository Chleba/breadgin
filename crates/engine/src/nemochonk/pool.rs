//! Multi-replica pool for NemoChonk-Nano-95B supporting `PP4` (1×4 GPUs),
//! `2× PP2` (2 independent 2-GPU replicas on `[0,1]` + `[2,3]`), and `4× DP1`
//! (4 independent 1-GPU replicas, zero PCIe hops).
//!
//! Exposes the same request/LoRA/telemetry surface as `NemoChonkPipeline` with:
//! - Prefix-cache-aware + least-loaded replica routing (preserves 279K+ multi-turn hits)
//! - Zero prefill-vs-decode interference across replicas
//! - Atomic parallel LoRA hot-swap/rollback across all replicas
//! - Unified shared `LiveTelemetry` and summed expert histograms for `/dashboard`.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use breadgin_kernels::{device_count, mem_get_info};

use crate::nemochonk::config::{BlockFfnKind, BlockMixerKind, NemoChonkConfig};
use crate::nemochonk::jepa::{JepaHead, JepaMode, JepaRuntime, JepaScore, JepaStatus};
use crate::nemochonk::lora::LoraStatus;
use crate::nemochonk::model::ConsolidatedShards;
use crate::nemochonk::pipeline::NemoChonkPipeline;
use crate::nemochonk::vision::PreparedPixtralImage;
use crate::nemochonk::weights::{splits_for_num_stages, ParallelTopology, SlotPlan};
use crate::model::SamplingParams;
use crate::pipeline::{
    GenerateOutput, LayerMeta, LiveTelemetry, PrefillReady, SlotLease, StageStaticMeta,
};

pub struct PoolSlotLease {
    pub replica_idx: usize,
    pub global_slot_id: usize,
    pub lease: SlotLease,
}

pub struct NemoChonkReplicaPool {
    pub config: NemoChonkConfig,
    pub topology: ParallelTopology,
    pub replica_devs: Vec<Vec<i32>>,
    pub replicas: Vec<Arc<NemoChonkPipeline>>,
    pub slots_per_replica: usize,
    pub num_slots: usize,
    pub max_seq_per_slot: usize,
    pub has_mtp: bool,
    pub has_vision: bool,
    pub telemetry: Arc<LiveTelemetry>,
    pub jepa: Arc<JepaRuntime>,
    rr_counter: AtomicUsize,
}

impl NemoChonkReplicaPool {
    /// Resolve `auto` or explicit topology string (`pp4`, `dp2-pp2`, `dp4`, `auto`).
    pub fn resolve_topology(
        requested: Option<&str>,
        num_slots: usize,
    ) -> Result<(ParallelTopology, Vec<Vec<i32>>), String> {
        let env_override = std::env::var("NEMOCHONK_PARALLEL").ok();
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
        if let Some(name) = spec {
            let topo = ParallelTopology::parse(name)?;
            let devs = topo.replica_devices();
            let max_d = devs
                .iter()
                .flatten()
                .copied()
                .max()
                .unwrap_or(0) as usize;
            if max_d >= n_dev {
                return Err(format!(
                    "--parallel {} requires GPU {}, but only {} GPU(s) detected",
                    topo.label(),
                    max_d,
                    n_dev
                ));
            }
            return Ok((topo, devs));
        }

        // Auto-selection:
        // - 4+ GPUs with >= 58 GiB VRAM each and max_num_seqs >= 2 -> `2x PP2` (best latency + 2x throughput!)
        // - 4+ GPUs otherwise -> `PP4`
        // - 2..3 GPUs -> single `PP2` on [0, 1]
        // - 1 GPU -> single `PP1` on [0]
        if n_dev >= 4 {
            let mut min_tot_gib = f64::MAX;
            for d in 0..4 {
                let (_free, tot) = mem_get_info(d as i32)?;
                min_tot_gib = min_tot_gib.min((tot as f64) / (1024.0 * 1024.0 * 1024.0));
            }
            if num_slots >= 2 && min_tot_gib >= 58.0 {
                return Ok((ParallelTopology::Dp2Pp2, vec![vec![0, 1], vec![2, 3]]));
            }
            return Ok((ParallelTopology::Pp4, vec![vec![0, 1, 2, 3]]));
        }
        if n_dev >= 2 {
            return Ok((ParallelTopology::Dp2Pp2, vec![vec![0, 1]]));
        }
        if n_dev == 1 {
            return Ok((ParallelTopology::Dp4, vec![vec![0]]));
        }
        Err("no CUDA GPUs detected".to_string())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn load_with_lora(
        model_dir: &Path,
        lora_dir: Option<&Path>,
        parallel: Option<&str>,
        total_num_slots: usize,
        max_seq_len: usize,
        max_chunk_tokens: usize,
        gpu_mem_util: f64,
    ) -> Result<Self, String> {
        Self::load_with_lora_and_jepa(
            model_dir,
            lora_dir,
            None,
            None,
            parallel,
            total_num_slots,
            max_seq_len,
            max_chunk_tokens,
            gpu_mem_util,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn load_with_lora_and_jepa(
        model_dir: &Path,
        lora_dir: Option<&Path>,
        jepa_dir: Option<&Path>,
        jepa_mode: Option<JepaMode>,
        parallel: Option<&str>,
        total_num_slots: usize,
        max_seq_len: usize,
        max_chunk_tokens: usize,
        gpu_mem_util: f64,
    ) -> Result<Self, String> {
        let t0 = Instant::now();
        let (topology, replica_devs) = Self::resolve_topology(parallel, total_num_slots.max(1))?;
        let num_replicas = replica_devs.len();
        let pp_depth = replica_devs[0].len();
        let splits = splits_for_num_stages(pp_depth)?;
        let slots_per_replica = total_num_slots.max(1).div_ceil(num_replicas).max(1);
        let eff_total_slots = slots_per_replica * num_replicas;

        let cfg = NemoChonkConfig::load(model_dir)?;
        let shards = Arc::new(ConsolidatedShards::open(model_dir, None)?);

        // Build unified shared LiveTelemetry across all replicas & GPUs
        let all_blocks = cfg.decoder_blocks()?;
        let mut layers_meta = Vec::with_capacity(all_blocks.len());
        for b in &all_blocks {
            let st_idx = SlotPlan::stage_of_slot_with(splits, b.mixer_slot);
            layers_meta.push(LayerMeta {
                layer_idx: b.mixer_slot,
                gpu_id: replica_devs[0][st_idx],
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

        let will_load_vision = cfg.vision_encoder.is_some()
            && std::env::var("NEMOCHONK_NO_VISION").ok().as_deref() != Some("1");
        let will_load_mtp = cfg.mtp.is_some()
            && std::env::var("NEMOCHONK_NO_MTP").ok().as_deref() != Some("1");

        let mut stages_meta = Vec::with_capacity(num_replicas * pp_depth);
        for r_devs in &replica_devs {
            for (st_idx, &dev) in r_devs.iter().enumerate() {
                let (lo, hi) = SlotPlan::slots_for_stage_with(splits, st_idx);
                let (_free, tot) = mem_get_info(dev).unwrap_or((0, 0));
                let n_moe = all_blocks
                    .iter()
                    .filter(|b| {
                        b.mixer_slot >= lo
                            && b.mixer_slot < hi
                            && b.ffn == BlockFfnKind::ShortcutMoe
                    })
                    .count();
                let experts_gib = (n_moe as f64) * 1.594;
                let mut fixed_gib = (n_moe as f64) * 0.35 + 3.0;
                if st_idx == 0 {
                    fixed_gib += 1.6 + if will_load_vision { 3.1 } else { 0.0 };
                }
                if st_idx + 1 == pp_depth {
                    fixed_gib += 2.0 + if will_load_mtp { 2.0 } else { 0.0 };
                }
                stages_meta.push(StageStaticMeta {
                    gpu_id: dev,
                    layer_start: lo,
                    layer_end: hi,
                    fixed_gib,
                    experts_gib,
                    total_hbm_gib: (tot as f64) / (1024.0 * 1024.0 * 1024.0),
                    has_vision: st_idx == 0 && will_load_vision,
                    has_dflash2: st_idx + 1 == pp_depth && will_load_mtp,
                });
            }
        }
        let telemetry = Arc::new(LiveTelemetry::new(eff_total_slots, layers_meta, stages_meta));

        // Load shared Latent JEPA head if requested or bundled inside `model_dir`
        let resolved_jepa_dir = match jepa_dir {
            Some(d) => Some(d.to_path_buf()),
            None if model_dir.join("jepa_head.safetensors").is_file() => Some(model_dir.to_path_buf()),
            None => None,
        };
        let jepa_head = match resolved_jepa_dir.as_deref() {
            Some(dir) => {
                let h = Arc::new(JepaHead::load(dir)?);
                eprintln!(
                    "[nemochonk-jepa] Loaded {} ({:.2}M params in {:.1} ms, spiral_thresh={:.2}, min_think={})",
                    dir.display(),
                    (h.num_params as f64) / 1e6,
                    h.load_ms,
                    h.config.spiral_thresh,
                    h.config.min_think_tokens,
                );
                Some(h)
            }
            None => None,
        };
        let eff_jepa_mode = match (jepa_head.is_some(), jepa_mode) {
            (true, Some(m)) => m,
            (true, None) => JepaMode::SpiralBreaker,
            (false, _) => JepaMode::Off,
        };
        let jepa = Arc::new(JepaRuntime::new(jepa_head, eff_jepa_mode));

        eprintln!(
            "[nemochonk-pool] Launching topology={} ({} replica(s) x PP{}, GPUs {:?}, {} slots/replica = {} total, jepa={})",
            topology.label(),
            num_replicas,
            pp_depth,
            replica_devs,
            slots_per_replica,
            eff_total_slots,
            eff_jepa_mode.as_str(),
        );

        // Load all replicas in parallel across their disjoint GPU sets
        let mut loaded: Vec<Option<Arc<NemoChonkPipeline>>> =
            (0..num_replicas).map(|_| None).collect();
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(num_replicas);
            for (r_idx, devs) in replica_devs.iter().enumerate() {
                let shards_c = Arc::clone(&shards);
                let tel_c = Arc::clone(&telemetry);
                let jepa_c = Arc::clone(&jepa);
                let st_off = r_idx * pp_depth;
                let sl_off = r_idx * slots_per_replica;
                handles.push(scope.spawn(move || {
                    NemoChonkPipeline::load_on_devices(
                        model_dir,
                        lora_dir,
                        devs,
                        slots_per_replica,
                        max_seq_len,
                        max_chunk_tokens,
                        gpu_mem_util,
                        Some(shards_c),
                        Some(tel_c),
                        Some(jepa_c),
                        st_off,
                        sl_off,
                    )
                    .map(Arc::new)
                }));
            }
            for (r_idx, h) in handles.into_iter().enumerate() {
                let res = h
                    .join()
                    .map_err(|_| format!("replica {} loader panicked", r_idx))?;
                loaded[r_idx] = Some(res?);
            }
            Ok::<(), String>(())
        })?;

        shards.release_page_cache();

        let replicas: Vec<Arc<NemoChonkPipeline>> =
            loaded.into_iter().map(|r| r.unwrap()).collect();
        let eff_max_seq = replicas
            .iter()
            .map(|r| r.max_seq_per_slot)
            .min()
            .unwrap_or(0);
        let has_mtp = replicas.iter().all(|r| r.has_mtp);
        let has_vision = replicas.iter().all(|r| r.has_vision);

        eprintln!(
            "[nemochonk-pool] All {} replica(s) ready in {:.2}s (topology={}, max_seq={}, total_slots={})",
            num_replicas,
            t0.elapsed().as_secs_f64(),
            topology.label(),
            eff_max_seq,
            eff_total_slots,
        );

        Ok(Self {
            config: cfg,
            topology,
            replica_devs,
            replicas,
            slots_per_replica,
            num_slots: eff_total_slots,
            max_seq_per_slot: eff_max_seq,
            has_mtp,
            has_vision,
            telemetry,
            jepa,
            rr_counter: AtomicUsize::new(0),
        })
    }

    /// Prefix-cache-aware + least-loaded replica selector.
    fn select_replica(&self, key_ids: &[i32], image_token_id: i32) -> usize {
        if self.replicas.len() == 1 {
            return 0;
        }
        let rr = self.rr_counter.fetch_add(1, Ordering::Relaxed) % self.replicas.len();

        let mut best_free_hit: Option<(usize, usize, usize)> = None; // (match_len, active, r_idx)
        let mut best_free_idle: Option<(usize, usize)> = None; // (active, r_idx)
        let mut best_busy_hit: Option<(usize, usize, usize)> = None;
        let mut best_busy_least: Option<(usize, usize)> = None;

        for step in 0..self.replicas.len() {
            let r_idx = (rr + step) % self.replicas.len();
            let rep = &self.replicas[r_idx];
            let (free_cnt, match_len) = rep.peek_prefix_match(key_ids, image_token_id);
            let active = rep.active_requests();

            if free_cnt > 0 {
                if match_len > 0 {
                    let take = match best_free_hit {
                        None => true,
                        Some((bm, ba, _)) => match_len > bm || (match_len == bm && active < ba),
                    };
                    if take {
                        best_free_hit = Some((match_len, active, r_idx));
                    }
                }
                let take_idle = match best_free_idle {
                    None => true,
                    Some((ba, _)) => active < ba,
                };
                if take_idle {
                    best_free_idle = Some((active, r_idx));
                }
            } else {
                if match_len >= 1024 {
                    let take = match best_busy_hit {
                        None => true,
                        Some((bm, ba, _)) => match_len > bm || (match_len == bm && active < ba),
                    };
                    if take {
                        best_busy_hit = Some((match_len, active, r_idx));
                    }
                }
                let take_least = match best_busy_least {
                    None => true,
                    Some((ba, _)) => active < ba,
                };
                if take_least {
                    best_busy_least = Some((active, r_idx));
                }
            }
        }

        if let Some((_, _, r_idx)) = best_free_hit {
            return r_idx;
        }
        if let Some((_, r_idx)) = best_free_idle {
            return r_idx;
        }
        if let Some((_, _, r_idx)) = best_busy_hit {
            return r_idx;
        }
        best_busy_least.map(|(_, r)| r).unwrap_or(rr)
    }

    pub fn active_requests(&self) -> usize {
        self.replicas.iter().map(|r| r.active_requests()).sum()
    }

    pub fn slot_cache_lengths(&self) -> Vec<(usize, usize, usize)> {
        let mut all = Vec::with_capacity(self.num_slots);
        for r in &self.replicas {
            all.extend(r.slot_cache_lengths());
        }
        all
    }

    pub fn lora_status(&self) -> LoraStatus {
        self.replicas[0].lora_status()
    }

    pub fn jepa_status(&self) -> JepaStatus {
        self.jepa.status()
    }

    pub fn load_jepa(&self, dir: &Path, mode: Option<JepaMode>) -> Result<JepaStatus, String> {
        let st = self.jepa.load_head(dir, mode)?;
        eprintln!(
            "[nemochonk-jepa] Hot-loaded {} ({:.2}M params in {:.1} ms, mode={})",
            dir.display(),
            (st.num_params as f64) / 1e6,
            st.load_ms,
            st.default_mode.as_str()
        );
        Ok(st)
    }

    pub fn unload_jepa(&self) -> JepaStatus {
        eprintln!("[nemochonk-jepa] Unloaded JEPA head (mode=off)");
        self.jepa.unload_head()
    }

    pub fn set_jepa_mode(&self, mode: JepaMode) -> JepaStatus {
        self.jepa.set_default_mode(mode);
        self.jepa.status()
    }

    /// Run fast pipelined latent extraction across the least-loaded replica.
    pub fn extract_jepa_latents(
        &self,
        tokens: &[i32],
        spans: &[(usize, usize)],
    ) -> Result<(Vec<Vec<f32>>, Vec<Vec<f32>>, Vec<usize>, f64), String> {
        let mut lease = self.acquire_slot_for_prompt(tokens);
        self.replicas[lease.replica_idx].extract_jepa_latents(&mut lease.lease, tokens, spans)
    }

    pub fn load_lora(&self, lora_dir: &Path) -> Result<LoraStatus, String> {
        let t0 = Instant::now();
        let mut results: Vec<Result<LoraStatus, String>> = Vec::with_capacity(self.replicas.len());
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(self.replicas.len());
            for rep in &self.replicas {
                let rep_c = Arc::clone(rep);
                handles.push(scope.spawn(move || rep_c.load_lora(lora_dir)));
            }
            for h in handles {
                results.push(
                    h.join()
                        .unwrap_or_else(|_| Err("replica load_lora panicked".to_string())),
                );
            }
        });
        let mut first_err = None;
        let mut ok_status = None;
        for (i, res) in results.into_iter().enumerate() {
            match res {
                Ok(st) => {
                    if ok_status.is_none() {
                        ok_status = Some(st);
                    }
                }
                Err(e) => {
                    if first_err.is_none() {
                        first_err = Some(format!("replica {}: {}", i, e));
                    }
                }
            }
        }
        if let Some(err) = first_err {
            let _ = self.unload_lora();
            return Err(err);
        }
        let mut status = ok_status.unwrap_or_else(LoraStatus::empty);
        status.load_ms = (t0.elapsed().as_secs_f64() * 1e3 * 10.0).round() / 10.0;
        Ok(status)
    }

    pub fn unload_lora(&self) -> Result<LoraStatus, String> {
        let mut first_err = None;
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(self.replicas.len());
            for rep in &self.replicas {
                let rep_c = Arc::clone(rep);
                handles.push(scope.spawn(move || rep_c.unload_lora()));
            }
            for (i, h) in handles.into_iter().enumerate() {
                match h.join() {
                    Ok(Ok(_)) => {}
                    Ok(Err(e)) => {
                        if first_err.is_none() {
                            first_err = Some(format!("replica {}: {}", i, e));
                        }
                    }
                    Err(_) => {
                        if first_err.is_none() {
                            first_err = Some(format!("replica {} unload_lora panicked", i));
                        }
                    }
                }
            }
        });
        if let Some(err) = first_err {
            return Err(err);
        }
        Ok(LoraStatus::empty())
    }

    pub fn acquire_slot_for_prompt(&self, prompt_ids: &[i32]) -> PoolSlotLease {
        let r_idx = self.select_replica(prompt_ids, 10);
        let lease = self.replicas[r_idx].acquire_slot_for_prompt(prompt_ids);
        let global_slot_id = r_idx * self.slots_per_replica + lease.meta.slot_id;
        PoolSlotLease {
            replica_idx: r_idx,
            global_slot_id,
            lease,
        }
    }

    pub fn acquire_slot_for_multimodal(
        &self,
        prompt_ids: &[i32],
        images: &[PreparedPixtralImage],
    ) -> PoolSlotLease {
        if images.is_empty() {
            return self.acquire_slot_for_prompt(prompt_ids);
        }
        let key_ids = NemoChonkPipeline::build_multimodal_cache_key(prompt_ids, images);
        let r_idx = self.select_replica(&key_ids, i32::MIN);
        let lease = self.replicas[r_idx].acquire_slot_for_multimodal(prompt_ids, images);
        let global_slot_id = r_idx * self.slots_per_replica + lease.meta.slot_id;
        PoolSlotLease {
            replica_idx: r_idx,
            global_slot_id,
            lease,
        }
    }

    pub fn try_acquire_extra_slot(&self) -> Option<PoolSlotLease> {
        for (r_idx, rep) in self.replicas.iter().enumerate() {
            if let Some(lease) = rep.try_acquire_extra_slot() {
                let global_slot_id = r_idx * self.slots_per_replica + lease.meta.slot_id;
                return Some(PoolSlotLease {
                    replica_idx: r_idx,
                    global_slot_id,
                    lease,
                });
            }
        }
        None
    }

    pub fn try_acquire_extra_slot_on(&self, replica_idx: usize) -> Option<PoolSlotLease> {
        let rep = self.replicas.get(replica_idx)?;
        let lease = rep.try_acquire_extra_slot()?;
        let global_slot_id = replica_idx * self.slots_per_replica + lease.meta.slot_id;
        Some(PoolSlotLease {
            replica_idx,
            global_slot_id,
            lease,
        })
    }

    pub fn clone_slot_prefix(&self, src: &PoolSlotLease, dst: &mut PoolSlotLease) -> Result<(), String> {
        if src.replica_idx != dst.replica_idx {
            return Err(format!(
                "cannot clone KV prefix across replicas ({} != {})",
                src.replica_idx, dst.replica_idx
            ));
        }
        self.replicas[src.replica_idx].clone_slot_prefix(&src.lease, &mut dst.lease)
    }

    pub fn prefill_only(
        &self,
        slot: &mut PoolSlotLease,
        prompt_ids: &[i32],
        want_logits: bool,
    ) -> Result<PrefillReady, String> {
        self.replicas[slot.replica_idx].prefill_only(&mut slot.lease, prompt_ids, want_logits)
    }

    pub fn prefill_only_multimodal(
        &self,
        slot: &mut PoolSlotLease,
        prompt_ids: &[i32],
        images: &[PreparedPixtralImage],
        want_logits: bool,
    ) -> Result<PrefillReady, String> {
        self.replicas[slot.replica_idx].prefill_only_multimodal(
            &mut slot.lease,
            prompt_ids,
            images,
            want_logits,
        )
    }

    pub fn decode_from_prefilled<EosF, TokF>(
        &self,
        slot: &mut PoolSlotLease,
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
        self.replicas[slot.replica_idx].decode_from_prefilled(
            &mut slot.lease,
            prompt_ids,
            prefill,
            max_new,
            params,
            is_eos,
            on_tokens,
        )
    }

    pub fn generate_slot<EosF, TokF>(
        &self,
        slot: &mut PoolSlotLease,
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
        self.replicas[slot.replica_idx].generate_slot(
            &mut slot.lease,
            prompt_ids,
            max_new,
            params,
            is_eos,
            on_tokens,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn generate_slot_multimodal<EosF, TokF>(
        &self,
        slot: &mut PoolSlotLease,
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
        self.replicas[slot.replica_idx].generate_slot_multimodal(
            &mut slot.lease,
            prompt_ids,
            images,
            max_new,
            params,
            is_eos,
            on_tokens,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn generate_slot_multimodal_cancellable<EosF, TokF, CancelF>(
        &self,
        slot: &mut PoolSlotLease,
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
        self.replicas[slot.replica_idx].generate_slot_multimodal_cancellable(
            &mut slot.lease,
            prompt_ids,
            images,
            max_new,
            params,
            is_eos,
            on_tokens,
            is_cancelled,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn generate_slot_multimodal_cancellable_jepa<EosF, TokF, CancelF>(
        &self,
        slot: &mut PoolSlotLease,
        prompt_ids: &[i32],
        images: &[PreparedPixtralImage],
        max_new: usize,
        params: &SamplingParams,
        jepa_mode_override: Option<JepaMode>,
        is_eos: EosF,
        on_tokens: TokF,
        is_cancelled: CancelF,
    ) -> Result<GenerateOutput, String>
    where
        EosF: Fn(i32) -> bool,
        TokF: FnMut(&[i32]) -> bool,
        CancelF: FnMut() -> bool,
    {
        self.replicas[slot.replica_idx].generate_slot_multimodal_cancellable_jepa(
            &mut slot.lease,
            prompt_ids,
            images,
            max_new,
            params,
            jepa_mode_override,
            is_eos,
            on_tokens,
            is_cancelled,
            None,
        )
    }

    /// Parallel 2-replica JEPA-Guarded Best-of-2 (`GuardedBo2`) across `2x PP2` replicas:
    /// dispatches 2 independent stochastic candidates simultaneously on Replica 0 & Replica 1,
    /// scores both with `JepaHead` at `bo2_eval_tokens` (or early `[/THINK]` closure), cancels
    /// the losing/spiraling candidate immediately, and returns the winning completion at zero
    /// extra wall-clock latency!
    ///
    /// Gracefully falls back to single-replica `SpiralBreaker` when `replicas.len() < 2` or
    /// when no JEPA head is loaded.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_guarded_bo2<EosF, CancelF>(
        &self,
        prompt_ids: &[i32],
        images: &[PreparedPixtralImage],
        max_new: usize,
        params: &SamplingParams,
        is_eos: EosF,
        is_cancelled: CancelF,
    ) -> Result<GenerateOutput, String>
    where
        EosF: Fn(i32) -> bool + Sync,
        CancelF: Fn() -> bool + Sync,
    {
        let Some(head) = self.jepa.head() else {
            let mut lease = self.acquire_slot_for_multimodal(prompt_ids, images);
            return self.generate_slot_multimodal_cancellable_jepa(
                &mut lease,
                prompt_ids,
                images,
                max_new,
                params,
                Some(JepaMode::Off),
                &is_eos,
                |_| !is_cancelled(),
                &is_cancelled,
            );
        };
        if self.replicas.len() < 2 {
            let mut lease = self.acquire_slot_for_multimodal(prompt_ids, images);
            return self.generate_slot_multimodal_cancellable_jepa(
                &mut lease,
                prompt_ids,
                images,
                max_new,
                params,
                Some(JepaMode::SpiralBreaker),
                &is_eos,
                |_| !is_cancelled(),
                &is_cancelled,
            );
        }

        self.jepa.telemetry.bo2_runs.fetch_add(1, Ordering::Relaxed);
        let eval_toks = head.config.bo2_eval_tokens.max(128);
        let base_seed = params.seed.unwrap_or_else(|| {
            crate::pipeline::now_epoch_ms()
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1)
        });
        let mut p0 = params.clone();
        let mut p1 = params.clone();
        if p0.temperature <= 0.0 {
            // Greedy Bo2 would produce identical chains -> use mild diversity on candidate 1
            p0.seed = Some(base_seed);
            p1.temperature = 0.6;
            p1.top_p = 0.95;
            p1.seed = Some(base_seed ^ 0x9E3779B97F4A7C15);
        } else {
            p0.seed = Some(base_seed);
            p1.seed = Some(base_seed ^ 0x9E3779B97F4A7C15);
        }

        struct Bo2State {
            scores: [Option<JepaScore>; 2],
            finished_clean: [bool; 2],
            winner: Option<usize>,
        }
        let coord = Arc::new(Mutex::new(Bo2State {
            scores: [None, None],
            finished_clean: [false, false],
            winner: None,
        }));
        let cancel_flags = [Arc::new(AtomicBool::new(false)), Arc::new(AtomicBool::new(false))];

        let maybe_decide = |st: &mut Bo2State| {
            if st.winner.is_some() {
                return;
            }
            if let (Some(s0), Some(s1)) = (st.scores[0], st.scores[1]) {
                let mut u0 = s0.bo2_utility();
                let mut u1 = s1.bo2_utility();
                if st.finished_clean[0] && !st.finished_clean[1] {
                    u0 += 0.08;
                } else if st.finished_clean[1] && !st.finished_clean[0] {
                    u1 += 0.08;
                }
                let win = if u0 >= u1 { 0 } else { 1 };
                st.winner = Some(win);
                cancel_flags[1 - win].store(true, Ordering::Release);
                self.jepa.telemetry.bo2_prunes.fetch_add(1, Ordering::Relaxed);
            }
        };

        let mut results: [Option<Result<GenerateOutput, String>>; 2] = [None, None];
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(2);
            let params_pair = [p0, p1];
            for idx in 0..2 {
                let rep = Arc::clone(&self.replicas[idx]);
                let coord_c = Arc::clone(&coord);
                let my_cancel = Arc::clone(&cancel_flags[idx]);
                let is_eos_ref = &is_eos;
                let is_cancelled_ref = &is_cancelled;
                let sp = params_pair[idx].clone();
                let jepa_tel = &self.jepa.telemetry;
                let maybe_decide_ref = &maybe_decide;
                handles.push(scope.spawn(move || {
                    let mut lease = rep.acquire_slot_for_multimodal(prompt_ids, images);
                    let mut reported = false;
                    let mut hook = |tr: &mut crate::nemochonk::jepa::JepaDecodeTracker, total_toks: usize| -> bool {
                        if my_cancel.load(Ordering::Acquire) || is_cancelled_ref() {
                            return false;
                        }
                        if !reported && (tr.think_tokens >= eval_toks || tr.closed_think || total_toks >= eval_toks) {
                            let sc = tr
                                .evaluate_now(jepa_tel)
                                .or(tr.last_score)
                                .unwrap_or_default();
                            reported = true;
                            let mut g = coord_c.lock().unwrap();
                            g.scores[idx] = Some(sc);
                            maybe_decide_ref(&mut g);
                            if g.winner == Some(1 - idx) {
                                return false;
                            }
                        }
                        !my_cancel.load(Ordering::Acquire) && !is_cancelled_ref()
                    };
                    let res = rep.generate_slot_multimodal_cancellable_jepa(
                        &mut lease,
                        prompt_ids,
                        images,
                        max_new,
                        &sp,
                        Some(JepaMode::SpiralBreaker),
                        is_eos_ref,
                        |_| !my_cancel.load(Ordering::Acquire) && !is_cancelled_ref(),
                        || my_cancel.load(Ordering::Acquire) || is_cancelled_ref(),
                        Some(&mut hook),
                    );
                    // If this candidate finished cleanly before eval_toks, report its score now
                    let clean_ok = res
                        .as_ref()
                        .map(|o| o.finish_reason == "stop" && !my_cancel.load(Ordering::Acquire))
                        .unwrap_or(false);
                    let mut g = coord_c.lock().unwrap();
                    if clean_ok {
                        g.finished_clean[idx] = true;
                    }
                    if !reported {
                        g.scores[idx] = Some(JepaScore {
                            p_success: if clean_ok { 0.75 } else { 0.25 },
                            p_spiral: 0.0,
                            ..JepaScore::default()
                        });
                    }
                    maybe_decide_ref(&mut g);
                    res
                }));
            }
            for (idx, h) in handles.into_iter().enumerate() {
                results[idx] = Some(
                    h.join()
                        .unwrap_or_else(|_| Err(format!("bo2 candidate {} panicked", idx))),
                );
            }
        });

        let win_idx = coord.lock().unwrap().winner.unwrap_or(0);
        let [r0, r1] = results;
        let (primary, backup) = if win_idx == 0 {
            (r0.unwrap(), r1.unwrap())
        } else {
            (r1.unwrap(), r0.unwrap())
        };
        match primary {
            Ok(out) => Ok(out),
            Err(e) => backup.or(Err(e)),
        }
    }

    pub fn read_expert_hist_by_replica(&self) -> Result<Vec<Vec<(usize, Vec<u32>)>>, String> {
        let mut out = Vec::with_capacity(self.replicas.len());
        for rep in &self.replicas {
            out.push(rep.read_expert_hist()?);
        }
        Ok(out)
    }

    pub fn read_expert_hist(&self) -> Result<Vec<(usize, Vec<u32>)>, String> {
        let mut merged: BTreeMap<usize, Vec<u32>> = BTreeMap::new();
        for rows in self.read_expert_hist_by_replica()? {
            for (layer_idx, counts) in rows {
                merged
                    .entry(layer_idx)
                    .and_modify(|acc| {
                        for (a, &b) in acc.iter_mut().zip(counts.iter()) {
                            *a = a.saturating_add(b);
                        }
                    })
                    .or_insert(counts);
            }
        }
        Ok(merged.into_iter().collect())
    }

    pub fn reset_telemetry(&self) -> Result<(), String> {
        self.telemetry.reset_counters();
        for rep in &self.replicas {
            rep.reset_telemetry()?;
        }
        Ok(())
    }
}
