//! Multi-replica `4×DP1` / `2×DP1` / `1×DP1` Data-Parallel Pool for Qwen4-35B-A3B.
//!
//! Because Qwen4-35B-A3B W4A16 fits completely on a single 32–64 GiB GPU (~21 GiB weights,
//! plus either 19.07 GiB HBM2e-resident PLE on 64 GiB GPUs or a single shared 19.07 GiB
//! pinned Host-RAM UVA PLE table across all replicas), `4×DP1` gives:
//! - 4 completely independent single-GPU replicas on 4× CMP 170HX (zero PCIe pipeline hops!)
//! - 2× higher parallelism than `2×PP2` with zero pipeline bubbles
//! - Prefix-cache-aware + least-loaded replica routing across all slots
//! - Full support for native MTP / DFlash2 drafters per replica.

use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use breadgin_kernels::device_count;

use crate::model::{BreadginEngine, SamplingParams};
use crate::nemochonk::jepa::{
    JepaDecodeTracker, JepaHead, JepaMode, JepaRuntime, JepaScore, JepaStatus, SpiralDecision,
    QWEN4_THINK_END_ID, QWEN4_THINK_START_ID,
};
use crate::pipeline::{GenerateOutput, PipelineEngine, SlotLease};
use crate::qwen4_lora::{load_peft_adapter, Qwen4LoraStatus};
use crate::vision::PreparedImage;
use serde::Serialize;

#[derive(Debug, Clone, Default, Serialize)]
pub struct Qwen4JepaTraceMeta {
    pub mode: String,
    pub p_success: Option<f32>,
    pub p_spiral: Option<f32>,
    pub tangent_margin: Option<f32>,
    pub bo2_utility: Option<f32>,
    pub spiral_broken: bool,
    pub break_reason: Option<String>,
    pub rewinds_used: usize,
    pub rewind_peak_think_tokens: Option<usize>,
    pub bo2_pruned: bool,
    pub think_tokens: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Qwen4ParallelTopology {
    Dp1,
    Dp2,
    Dp4,
    Pp2,
    Dp2Pp2,
    Pp4,
}

impl Qwen4ParallelTopology {
    pub fn parse(spec: &str) -> Result<Self, String> {
        match spec.trim().to_ascii_lowercase().as_str() {
            "dp1" | "1" | "single" | "1x1" => Ok(Self::Dp1),
            "dp2" | "2" | "2xdp1" => Ok(Self::Dp2),
            "dp4" | "4" | "4xdp1" => Ok(Self::Dp4),
            "pp2" | "1xpp2" | "2gpu" => Ok(Self::Pp2),
            "dp2_pp2" | "dp2-pp2" | "2xpp2" | "pp2x2" => Ok(Self::Dp2Pp2),
            "pp4" | "4gpu" | "1xpp4" => Ok(Self::Pp4),
            other => Err(format!(
                "unsupported Qwen4/Agnes --parallel '{}' (expected auto, dp1, dp2, dp4, pp2, dp2_pp2, or pp4)",
                other
            )),
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Dp1 => "dp1",
            Self::Dp2 => "dp2",
            Self::Dp4 => "dp4",
            Self::Pp2 => "pp2",
            Self::Dp2Pp2 => "dp2_pp2",
            Self::Pp4 => "pp4",
        }
    }

    pub fn devices(self) -> Vec<i32> {
        match self {
            Self::Dp1 => vec![0],
            Self::Dp2 | Self::Pp2 => vec![0, 1],
            Self::Dp4 | Self::Pp4 | Self::Dp2Pp2 => vec![0, 1, 2, 3],
        }
    }
}

pub struct Qwen4PoolSlotLease {
    pub replica_idx: usize,
    pub global_slot_id: usize,
    pub lease: SlotLease,
}

pub struct Qwen4ReplicaPool {
    pub topology: Qwen4ParallelTopology,
    pub replica_devs: Vec<i32>,
    pub replicas: Vec<Arc<PipelineEngine>>,
    pub slots_per_replica: usize,
    pub num_slots: usize,
    pub max_seq_per_slot: usize,
    pub ple_in_vram: bool,
    pub has_mtp: bool,
    pub mtp_k: usize,
    pub jepa: Arc<JepaRuntime>,
    lora_status: Mutex<Qwen4LoraStatus>,
    rr_counter: AtomicUsize,
}

impl Qwen4ReplicaPool {
    /// Resolve `auto` or explicit topology (`dp1`, `dp2`, `dp4`) against detected CUDA GPUs.
    pub fn resolve_topology(requested: Option<&str>) -> Result<(Qwen4ParallelTopology, Vec<i32>), String> {
        let env_override = std::env::var("BREADGIN_QWEN4_PARALLEL").ok();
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
            Qwen4ParallelTopology::parse(name)?
        } else if n_dev >= 4 {
            Qwen4ParallelTopology::Dp4
        } else if n_dev >= 2 {
            Qwen4ParallelTopology::Dp2
        } else {
            Qwen4ParallelTopology::Dp1
        };

        let devs = topo.devices();
        let max_d = devs.iter().copied().max().unwrap_or(0) as usize;
        if max_d >= n_dev {
            return Err(format!(
                "Qwen4 --parallel {} requires GPU {}, but only {} GPU(s) detected",
                topo.label(),
                max_d,
                n_dev
            ));
        }
        Ok((topo, devs))
    }

    /// Load `1..=4` independent single-GPU Qwen4 replicas cleanly across `replica_devs`.
    #[allow(clippy::too_many_arguments)]
    pub fn load_with_options(
        model_dir: &Path,
        dflash2_dir: Option<&Path>,
        enable_vision: bool,
        use_mtp: bool,
        mtp_k: usize,
        total_slots: usize,
        max_seq_len: usize,
        max_chunk_tokens: usize,
        gpu_memory_utilization: f64,
        parallel: Option<&str>,
    ) -> Result<Self, String> {
        Self::load_with_jepa_options(
            model_dir,
            dflash2_dir,
            enable_vision,
            use_mtp,
            mtp_k,
            total_slots,
            max_seq_len,
            max_chunk_tokens,
            gpu_memory_utilization,
            parallel,
            None,
            None,
        )
    }

    /// Load `1..=4` independent single-GPU Qwen4 replicas with optional native JEPA v3 head.
    #[allow(clippy::too_many_arguments)]
    pub fn load_with_jepa_options(
        model_dir: &Path,
        dflash2_dir: Option<&Path>,
        enable_vision: bool,
        use_mtp: bool,
        mtp_k: usize,
        total_slots: usize,
        max_seq_len: usize,
        max_chunk_tokens: usize,
        gpu_memory_utilization: f64,
        parallel: Option<&str>,
        jepa_dir: Option<&Path>,
        jepa_mode: Option<JepaMode>,
    ) -> Result<Self, String> {
        let t0 = Instant::now();
        let is_agnes_bf16 = std::fs::read_to_string(model_dir.join("config.json"))
            .ok()
            .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
            .and_then(|v| v.get("model_type").and_then(|m| m.as_str()).map(|s| s.eq_ignore_ascii_case("agnes_moe")))
            .unwrap_or(false);
        let n_dev_avail = device_count().unwrap_or(1) as usize;
        let eff_parallel = match parallel {
            Some(s) if !s.trim().is_empty() && !s.trim().eq_ignore_ascii_case("auto") => Some(s),
            _ if is_agnes_bf16 && crate::model::agnes_int8_master() && n_dev_avail >= 4 => Some("dp2_pp2"),
            _ if is_agnes_bf16 && crate::model::agnes_int8_master() && n_dev_avail >= 2 => Some("pp2"),
            _ if is_agnes_bf16 => Some("pp4"),
            other => other,
        };
        let (topology, replica_devs) = Self::resolve_topology(eff_parallel)?;
        let n_rep = match topology {
            Qwen4ParallelTopology::Pp4 | Qwen4ParallelTopology::Pp2 => 1,
            Qwen4ParallelTopology::Dp2Pp2 => 2,
            _ => replica_devs.len(),
        };
        let slots_per_replica = total_slots.max(n_rep).div_ceil(n_rep).max(1);

        eprintln!(
            "[qwen4-pool] Launching topology={} ({} replica(s), GPUs {:?}, {} slot(s)/replica = {} total)",
            topology.label(),
            n_rep,
            replica_devs,
            slots_per_replica,
            n_rep * slots_per_replica
        );

        let mut replicas = Vec::with_capacity(n_rep);
        let mut eff_max_seq = usize::MAX;
        let mut ple_in_vram = false;

        if matches!(topology, Qwen4ParallelTopology::Pp2 | Qwen4ParallelTopology::Dp2Pp2) {
            let pairs: Vec<[i32; 2]> = if topology == Qwen4ParallelTopology::Dp2Pp2 {
                vec![[0, 1], [2, 3]]
            } else {
                vec![[0, 1]]
            };
            for (ri, pair) in pairs.into_iter().enumerate() {
                let mut engine = BreadginEngine::load_2gpu_agnes_with_options(
                    model_dir,
                    dflash2_dir,
                    enable_vision,
                    max_chunk_tokens,
                    max_seq_len,
                    pair,
                )?;
                if engine.family.id() != "qwen4" {
                    return Err(format!(
                        "Qwen4ReplicaPool expected family 'qwen4', found '{}'",
                        engine.family.id()
                    ));
                }
                if ri == 0 {
                    ple_in_vram = engine.stages[0]
                        .layers
                        .iter()
                        .find(|lw| lw.layer_idx == crate::models::qwen4::PLE_LAYER_IDX)
                        .and_then(|lw| lw.qwen4_ple.as_ref())
                        .map(|p| p.ngram_table.is_vram())
                        .unwrap_or(false);
                }
                let (rep_max_seq, _tot_kv) =
                    engine.compute_auto_kv_capacity(gpu_memory_utilization, slots_per_replica, max_seq_len)?;
                eff_max_seq = eff_max_seq.min(rep_max_seq);
                if use_mtp {
                    engine.load_mtp_drafter(model_dir, rep_max_seq)?;
                }
                let mut pipe = PipelineEngine::from_engine(engine, slots_per_replica, rep_max_seq)?;
                pipe.has_mtp = use_mtp;
                pipe.mtp_k = mtp_k.max(1);
                replicas.push(Arc::new(pipe));
            }
        } else if topology == Qwen4ParallelTopology::Pp4 {
            let mut engine = BreadginEngine::load_4gpu_with_options(
                model_dir,
                dflash2_dir,
                enable_vision,
                max_chunk_tokens,
                max_seq_len,
            )?;
            if engine.family.id() != "qwen4" {
                return Err(format!(
                    "Qwen4ReplicaPool expected family 'qwen4', found '{}'",
                    engine.family.id()
                ));
            }
            ple_in_vram = engine.stages[0]
                .layers
                .iter()
                .find(|lw| lw.layer_idx == crate::models::qwen4::PLE_LAYER_IDX)
                .and_then(|lw| lw.qwen4_ple.as_ref())
                .map(|p| p.ngram_table.is_vram())
                .unwrap_or(false);
            let (rep_max_seq, _tot_kv) =
                engine.compute_auto_kv_capacity(gpu_memory_utilization, slots_per_replica, max_seq_len)?;
            eff_max_seq = rep_max_seq;
            if use_mtp {
                engine.load_mtp_drafter(model_dir, rep_max_seq)?;
            }
            let mut pipe = PipelineEngine::from_engine(engine, slots_per_replica, rep_max_seq)?;
            pipe.has_mtp = use_mtp;
            pipe.mtp_k = mtp_k.max(1);
            replicas.push(Arc::new(pipe));
        } else {
        for (ri, &dev) in replica_devs.iter().enumerate() {
            let mut engine = BreadginEngine::load_1gpu_on_device_with_options(
                model_dir,
                dflash2_dir,
                enable_vision,
                max_chunk_tokens,
                max_seq_len,
                dev,
            )?;
            if engine.family.id() != "qwen4" {
                return Err(format!(
                    "Qwen4ReplicaPool expected family 'qwen4', found '{}'",
                    engine.family.id()
                ));
            }
            if ri == 0 {
                ple_in_vram = engine.stages[0]
                    .layers
                    .get(crate::models::qwen4::PLE_LAYER_IDX)
                    .and_then(|lw| lw.qwen4_ple.as_ref())
                    .map(|p| p.ngram_table.is_vram())
                    .unwrap_or(false);
            }
            let (rep_max_seq, _tot_kv) =
                engine.compute_auto_kv_capacity(gpu_memory_utilization, slots_per_replica, max_seq_len)?;
            eff_max_seq = eff_max_seq.min(rep_max_seq);
            if use_mtp {
                engine.load_mtp_drafter(model_dir, rep_max_seq)?;
            }
            let mut pipe = PipelineEngine::from_engine(engine, slots_per_replica, rep_max_seq)?;
            pipe.has_mtp = use_mtp;
            pipe.mtp_k = mtp_k.max(1);
            replicas.push(Arc::new(pipe));
        }
        }

        let resolved_jepa_dir = match jepa_dir {
            Some(d) => Some(d.to_path_buf()),
            None if model_dir.join("jepa_head.safetensors").is_file() => Some(model_dir.to_path_buf()),
            None => None,
        };
        let jepa_head = match resolved_jepa_dir.as_deref() {
            Some(dir) => {
                let h = Arc::new(JepaHead::load(dir)?);
                eprintln!(
                    "[qwen4-pool] Loaded native Latent JEPA head from {} ({} params, hidden={}, {:.1} ms)",
                    dir.display(),
                    h.num_params,
                    h.config.hidden_size,
                    h.load_ms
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

        let num_slots = n_rep * slots_per_replica;
        eprintln!(
            "[qwen4-pool] All {} replica(s) ready in {:.2}s (topology={}, ple_in_vram={}, max_seq={}, total_slots={}, jepa_mode={})",
            n_rep,
            t0.elapsed().as_secs_f64(),
            topology.label(),
            ple_in_vram,
            eff_max_seq,
            num_slots,
            eff_jepa_mode.as_str()
        );

        Ok(Self {
            topology,
            replica_devs,
            replicas,
            slots_per_replica,
            num_slots,
            max_seq_per_slot: eff_max_seq,
            ple_in_vram,
            has_mtp: use_mtp,
            mtp_k: mtp_k.max(1),
            jepa,
            lora_status: Mutex::new(Qwen4LoraStatus::default()),
            rr_counter: AtomicUsize::new(0),
        })
    }

    /// Least-loaded round-robin replica selection (zero prefill-vs-decode interference across GPUs).
    pub fn acquire_slot_for_prompt(&self, prompt_ids: &[i32], want_dflash: bool) -> Qwen4PoolSlotLease {
        let start = self.rr_counter.fetch_add(1, Ordering::Relaxed) % self.replicas.len();
        let mut best_idx = start;
        let mut best_load = usize::MAX;
        for step in 0..self.replicas.len() {
            let idx = (start + step) % self.replicas.len();
            let load = self.replicas[idx].active_requests();
            if load < best_load {
                best_load = load;
                best_idx = idx;
                if load == 0 {
                    break;
                }
            }
        }
        let lease = self.replicas[best_idx].acquire_slot_for_prompt(prompt_ids, want_dflash);
        let global_slot_id = best_idx * self.slots_per_replica + lease.meta.slot_id;
        Qwen4PoolSlotLease {
            replica_idx: best_idx,
            global_slot_id,
            lease,
        }
    }

    pub fn generate_slot_with_params<F, EosF>(
        &self,
        pool_lease: &mut Qwen4PoolSlotLease,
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
        self.replicas[pool_lease.replica_idx].generate_slot_with_params(
            &mut pool_lease.lease,
            prompt_ids,
            images,
            max_new,
            params,
            is_eos,
            on_new_tokens,
        )
    }

    pub fn jepa_status(&self) -> JepaStatus {
        self.jepa.status()
    }

    pub fn set_jepa_mode(&self, mode: JepaMode) -> JepaStatus {
        self.jepa.set_default_mode(mode);
        self.jepa.status()
    }

    pub fn load_jepa(&self, dir: &Path, mode: Option<JepaMode>) -> Result<JepaStatus, String> {
        self.jepa.load_head(dir, mode)
    }

    pub fn unload_jepa(&self) -> JepaStatus {
        self.jepa.unload_head()
    }

    /// Generate a completion with optional native Qwen4 Latent JEPA steering
    /// (`Monitor`, `SpiralBreaker`, `LatentRewind`, `GuardedBo2`).
    ///
    /// When `eff_mode == Off`, `head` is unloaded, or `!started_think`, delegates directly to
    /// `generate_slot_with_params` with zero overhead.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_slot_with_jepa<EosF>(
        &self,
        pool_lease: &mut Qwen4PoolSlotLease,
        prompt_ids: &[i32],
        max_new: usize,
        params: &SamplingParams,
        started_think: bool,
        jepa_mode_override: Option<JepaMode>,
        is_eos: EosF,
    ) -> Result<(GenerateOutput, Option<Qwen4JepaTraceMeta>), String>
    where
        EosF: Fn(i32) -> bool + Copy,
    {
        let eff_mode = jepa_mode_override.unwrap_or_else(|| self.jepa.default_mode());
        let head = match self.jepa.head() {
            Some(h) if eff_mode.is_active() && started_think => h,
            _ => {
                let out = self.generate_slot_with_params(
                    pool_lease,
                    prompt_ids,
                    Vec::new(),
                    max_new,
                    params,
                    is_eos,
                    |_| true,
                )?;
                return Ok((out, None));
            }
        };

        let rep = &self.replicas[pool_lease.replica_idx];
        let prompt_len = prompt_ids.len();
        let stride = head.config.check_every.max(64);
        let seg_tokens = (stride * 16).max(1024); // 1024-tok thinking segments (still scores every 64-tok block!)

        let mut gen_ids: Vec<i32> = Vec::new();
        let mut cur_params = params.clone();
        let mut bo2_pruned = false;
        let mut spiral_broken = false;
        let mut break_reason: Option<String> = None;
        let mut rewind_peak_think_tokens: Option<usize> = None;
        let mut finish_reason: &'static str = "length";
        let mut cached_tokens = 0usize;

        // 0. Guarded-Bo2: generate 2 short prefixes up to `bo2_eval_tokens`, score both, keep winner!
        if eff_mode == JepaMode::GuardedBo2 && max_new > head.config.bo2_eval_tokens + 256 {
            self.jepa.telemetry.bo2_runs.fetch_add(1, Ordering::Relaxed);
            let bo2_len = head.config.bo2_eval_tokens.min(max_new);
            let sp0 = cur_params.clone();
            let mut sp1 = cur_params.clone();
            if sp1.is_greedy() {
                sp1.temperature = 0.7;
                sp1.min_p = 0.05;
            }
            sp1.seed = Some(sp0.seed.unwrap_or(42).wrapping_add(0x9e3779b9));
            let o0 = rep.generate_slot_with_params(
                &mut pool_lease.lease,
                prompt_ids,
                Vec::new(),
                bo2_len,
                &sp0,
                is_eos,
                |_| true,
            )?;
            let o1 = rep.generate_slot_with_params(
                &mut pool_lease.lease,
                prompt_ids,
                Vec::new(),
                bo2_len,
                &sp1,
                is_eos,
                |_| true,
            )?;
            let score_cand = |cand: &[i32]| -> Result<f32, String> {
                let mut full = Vec::with_capacity(prompt_len + cand.len());
                full.extend_from_slice(prompt_ids);
                full.extend_from_slice(cand);
                let t_end = cand
                    .iter()
                    .position(|&t| t == QWEN4_THINK_END_ID)
                    .map(|p| prompt_len + p)
                    .unwrap_or(full.len());
                let t_len = t_end.saturating_sub(prompt_len);
                if t_len == 0 {
                    return Ok(0.5);
                }
                let win_lo = t_end.saturating_sub(128).max(prompt_len);
                let spans = vec![(0, prompt_len), (prompt_len, t_end), (win_lo, t_end)];
                let (zm, zf, _) = rep.extract_qwen4_jepa(full, spans)?;
                let sc: JepaScore = head.score(&zm[0], &zf[0], &zm[1], &zf[1], &zm[2], &zf[2], t_len, max_new);
                Ok(sc.bo2_utility())
            };
            let u0 = score_cand(&o0.gen_ids).unwrap_or(0.0);
            let u1 = score_cand(&o1.gen_ids).unwrap_or(0.0);
            self.jepa.telemetry.bo2_prunes.fetch_add(1, Ordering::Relaxed);
            bo2_pruned = true;
            if u1 > u0 {
                gen_ids = o1.gen_ids;
                finish_reason = o1.finish_reason;
                cur_params = sp1;
            } else {
                gen_ids = o0.gen_ids;
                finish_reason = o0.finish_reason;
                cur_params = sp0;
            }
            if finish_reason == "stop" {
                let meta = Qwen4JepaTraceMeta {
                    mode: eff_mode.as_str().to_string(),
                    bo2_pruned,
                    think_tokens: gen_ids.len(),
                    ..Default::default()
                };
                return Ok((
                    GenerateOutput {
                        gen_ids,
                        finish_reason,
                        prefill_ms: 0.0,
                        cached_tokens,
                        spec_steps: 0,
                        accepted_drafts: 0,
                        jepa_label: None,
                    },
                    Some(meta),
                ));
            }
        }

        // 1. Initialize prompt anchor `(z_prompt_mid, z_prompt_fin)` via exact Qwen4 Layer-23/39 extract
        let (pm_v, pf_v, _) = rep.extract_qwen4_jepa(prompt_ids.to_vec(), vec![(0, prompt_len)])?;
        let mut tracker = JepaDecodeTracker::new(
            Arc::clone(&head),
            eff_mode,
            max_new,
            pm_v[0].clone(),
            pf_v[0].clone(),
            true,
        )
        .with_think_ids(QWEN4_THINK_START_ID, QWEN4_THINK_END_ID);
        let mut scored_think_toks = 0usize;

        // Observe any prefix already generated by GuardedBo2
        for &t in &gen_ids {
            tracker.observe_token(t);
        }

        // 2. Segmented in-think loop with exact 64-tok block evaluation + SpiralBreaker + B2 LatentRewind
        let mut total_prefill_ms = 0.0f64;
        let mut total_spec_steps = 0usize;
        let mut total_accepted_drafts = 0usize;

        while gen_ids.len() < max_new {
            let rem = max_new - gen_ids.len();
            let in_think_now = tracker.in_think && !tracker.closed_think;
            let step_budget = if in_think_now {
                // Respect reserve_answer_tokens floor so we never run past the reserve boundary inside <think>
                let reserve = head.config.reserve_answer_tokens;
                let max_before_reserve = if max_new >= head.config.min_budget_for_reserve && rem > reserve {
                    (rem - reserve).max(1)
                } else {
                    rem
                };
                let first_seg = head.config.min_think_tokens.min(seg_tokens).max(1024);
                let target_seg = if gen_ids.is_empty() { first_seg } else { seg_tokens };
                target_seg.min(max_before_reserve)
            } else {
                // Already exited </think>: finish entire answer in ONE uninterrupted full-speed pass!
                rem
            };

            let mut cur_input = Vec::with_capacity(prompt_len + gen_ids.len());
            cur_input.extend_from_slice(prompt_ids);
            cur_input.extend_from_slice(&gen_ids);

            let mut saw_close_in_seg = false;
            let out = rep.generate_slot_with_params(
                &mut pool_lease.lease,
                &cur_input,
                Vec::new(),
                step_budget,
                &cur_params,
                is_eos,
                |toks| {
                    if in_think_now && toks.iter().any(|&t| t == QWEN4_THINK_END_ID) {
                        saw_close_in_seg = true;
                        return false;
                    }
                    true
                },
            )?;
            total_prefill_ms += out.prefill_ms;
            total_spec_steps += out.spec_steps;
            total_accepted_drafts += out.accepted_drafts;
            cached_tokens = cached_tokens.max(out.cached_tokens);

            for &t in &out.gen_ids {
                gen_ids.push(t);
                tracker.observe_token(t);
            }
            if out.gen_ids.last().copied().map(is_eos).unwrap_or(false)
                || (out.finish_reason == "stop" && !saw_close_in_seg)
            {
                finish_reason = "stop";
                break;
            }
            if gen_ids.len() >= max_new {
                finish_reason = "length";
                break;
            }
            if !tracker.in_think || tracker.closed_think {
                // Naturally exited </think>; loop will now run ONE full-speed answer pass
                continue;
            }

            // Still inside <think>: extract exact 64-tok blocks for new thinking tokens & evaluate JEPA!
            let cur_think_total = gen_ids.len();
            if cur_think_total > scored_think_toks {
                let mut spans: Vec<(usize, usize)> = Vec::new();
                let mut pos = scored_think_toks;
                while pos < cur_think_total {
                    let hi = (pos + stride).min(cur_think_total);
                    spans.push((prompt_len + pos, prompt_len + hi));
                    pos = hi;
                }
                let mut full = Vec::with_capacity(prompt_len + gen_ids.len());
                full.extend_from_slice(prompt_ids);
                full.extend_from_slice(&gen_ids);
                self.jepa.telemetry.extracts_run.fetch_add(1, Ordering::Relaxed);
                let (bm, bf, bcnt) = rep.extract_qwen4_jepa(full, spans)?;
                let mut decision = SpiralDecision::Continue;
                let mut sim_gen_len = scored_think_toks;
                for i in 0..bcnt.len() {
                    if bcnt[i] == 0 {
                        continue;
                    }
                    tracker.accumulate_block(&bm[i], &bf[i], bcnt[i]);
                    sim_gen_len += bcnt[i];
                    decision = tracker.maybe_check_spiral(sim_gen_len, &self.jepa.telemetry);
                    if !matches!(decision, SpiralDecision::Continue) {
                        break;
                    }
                }
                scored_think_toks = cur_think_total;

                match decision {
                    SpiralDecision::RewindToPeak {
                        peak_gen_len,
                        peak_think_tokens,
                        cliff_drop: _,
                    } => {
                        if peak_gen_len < gen_ids.len() && tracker.apply_rewind(&self.jepa.telemetry) {
                            gen_ids.truncate(peak_gen_len);
                            scored_think_toks = peak_gen_len;
                            rewind_peak_think_tokens = Some(peak_think_tokens);
                            let base_seed = cur_params.seed.unwrap_or(42);
                            cur_params.seed = Some(base_seed.wrapping_add(7919 * (tracker.rewinds_used as u64)));
                            if cur_params.is_greedy() {
                                cur_params.temperature = 0.7;
                                cur_params.min_p = 0.05;
                            }
                            continue;
                        }
                    }
                    SpiralDecision::BreakByJepa => {
                        spiral_broken = true;
                        break_reason = Some("jepa_spiral".to_string());
                        gen_ids.push(QWEN4_THINK_END_ID);
                        tracker.observe_token(QWEN4_THINK_END_ID);
                        continue;
                    }
                    SpiralDecision::BreakByReserve => {
                        spiral_broken = true;
                        break_reason = Some("reserve_floor".to_string());
                        gen_ids.push(QWEN4_THINK_END_ID);
                        tracker.observe_token(QWEN4_THINK_END_ID);
                        continue;
                    }
                    SpiralDecision::Continue => {}
                }
            }
        }

        if tracker.rewinds_used > 0 && finish_reason == "stop" && tracker.closed_think {
            self.jepa.telemetry.rewinds_rescued.fetch_add(1, Ordering::Relaxed);
        }

        let sc = tracker.last_score;
        let meta = Qwen4JepaTraceMeta {
            mode: eff_mode.as_str().to_string(),
            p_success: sc.map(|s| s.p_success),
            p_spiral: sc.map(|s| s.p_spiral),
            tangent_margin: sc.map(|s| s.tangent_margin),
            bo2_utility: sc.map(|s| s.bo2_utility()),
            spiral_broken,
            break_reason,
            rewinds_used: tracker.rewinds_used,
            rewind_peak_think_tokens,
            bo2_pruned,
            think_tokens: tracker.think_tokens,
        };

        Ok((
            GenerateOutput {
                gen_ids,
                finish_reason,
                prefill_ms: total_prefill_ms,
                cached_tokens,
                spec_steps: total_spec_steps,
                accepted_drafts: total_accepted_drafts,
                jepa_label: None,
            },
            Some(meta),
        ))
    }

    pub fn active_requests(&self) -> usize {
        self.replicas
            .iter()
            .map(|r| r.active_requests())
            .sum()
    }

    pub fn lora_status(&self) -> Qwen4LoraStatus {
        self.lora_status.lock().unwrap().clone()
    }

    /// Parse a HuggingFace PEFT Qwen4 adapter once and merge in parallel across all DP replicas.
    pub fn load_lora(&self, adapter_dir: &Path) -> Result<Qwen4LoraStatus, String> {
        let t0 = Instant::now();
        let adapter = Arc::new(load_peft_adapter(adapter_dir)?);
        let mut last_status: Option<Qwen4LoraStatus> = None;
        std::thread::scope(|s| -> Result<(), String> {
            let mut handles = Vec::with_capacity(self.replicas.len());
            for rep in &self.replicas {
                let ad = Arc::clone(&adapter);
                handles.push(s.spawn(move || rep.load_qwen4_lora(ad)));
            }
            for h in handles {
                let st = h
                    .join()
                    .map_err(|_| "qwen4 load_lora replica thread panicked".to_string())??;
                last_status = Some(st);
            }
            Ok(())
        })?;
        let mut status = last_status.unwrap_or_default();
        status.load_ms = t0.elapsed().as_secs_f64() * 1000.0;
        *self.lora_status.lock().unwrap() = status.clone();
        Ok(status)
    }

    /// Restore untouched base BF16 QSA + Shared-Expert weights across all DP replicas in parallel.
    pub fn unload_lora(&self) -> Result<Qwen4LoraStatus, String> {
        std::thread::scope(|s| -> Result<(), String> {
            let mut handles = Vec::with_capacity(self.replicas.len());
            for rep in &self.replicas {
                handles.push(s.spawn(move || rep.unload_qwen4_lora()));
            }
            for h in handles {
                h.join()
                    .map_err(|_| "qwen4 unload_lora replica thread panicked".to_string())??;
            }
            Ok(())
        })?;
        let status = Qwen4LoraStatus::default();
        *self.lora_status.lock().unwrap() = status.clone();
        Ok(status)
    }

    /// Dispatch a single-pass Layer-23/39 JEPA latent extraction to the least-loaded DP replica.
    pub fn extract_jepa_latents(
        &self,
        tokens: &[i32],
        spans: &[(usize, usize)],
    ) -> Result<(Vec<Vec<f32>>, Vec<Vec<f32>>, Vec<usize>, f64), String> {
        let t0 = Instant::now();
        let start = self.rr_counter.fetch_add(1, Ordering::Relaxed) % self.replicas.len();
        let mut best_idx = start;
        let mut best_load = usize::MAX;
        for step in 0..self.replicas.len() {
            let idx = (start + step) % self.replicas.len();
            let load = self.replicas[idx].active_requests();
            if load < best_load {
                best_load = load;
                best_idx = idx;
                if load == 0 {
                    break;
                }
            }
        }
        let (z_mid, z_fin, counts) =
            self.replicas[best_idx].extract_qwen4_jepa(tokens.to_vec(), spans.to_vec())?;
        Ok((z_mid, z_fin, counts, t0.elapsed().as_secs_f64() * 1000.0))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::PlePlacement;

    #[test]
    fn test_qwen4_topology_parse() {
        assert_eq!(Qwen4ParallelTopology::parse("dp4").unwrap(), Qwen4ParallelTopology::Dp4);
        assert_eq!(Qwen4ParallelTopology::parse("4xdp1").unwrap(), Qwen4ParallelTopology::Dp4);
        assert_eq!(Qwen4ParallelTopology::parse("dp2").unwrap(), Qwen4ParallelTopology::Dp2);
        assert_eq!(Qwen4ParallelTopology::parse("dp1").unwrap(), Qwen4ParallelTopology::Dp1);
        assert_eq!(Qwen4ParallelTopology::Dp4.devices(), vec![0, 1, 2, 3]);
        assert!(Qwen4ParallelTopology::parse("pp4").is_err());
    }

    #[test]
    fn test_ple_placement_parse() {
        assert_eq!(PlePlacement::parse("auto").unwrap(), PlePlacement::Auto);
        assert_eq!(PlePlacement::parse("vram").unwrap(), PlePlacement::Vram);
        assert_eq!(PlePlacement::parse("hbm").unwrap(), PlePlacement::Vram);
        assert_eq!(PlePlacement::parse("host").unwrap(), PlePlacement::Host);
        assert!(PlePlacement::parse("invalid").is_err());
    }
}
