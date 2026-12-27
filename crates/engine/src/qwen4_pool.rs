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
use crate::pipeline::{GenerateOutput, PipelineEngine, SlotLease};
use crate::qwen4_lora::{load_peft_adapter, Qwen4LoraStatus};
use crate::vision::PreparedImage;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Qwen4ParallelTopology {
    Dp1,
    Dp2,
    Dp4,
}

impl Qwen4ParallelTopology {
    pub fn parse(spec: &str) -> Result<Self, String> {
        match spec.trim().to_ascii_lowercase().as_str() {
            "dp1" | "1" | "single" | "1x1" => Ok(Self::Dp1),
            "dp2" | "2" | "2xdp1" => Ok(Self::Dp2),
            "dp4" | "4" | "4xdp1" => Ok(Self::Dp4),
            other => Err(format!(
                "unsupported Qwen4 --parallel '{}' (expected auto, dp1, dp2, or dp4)",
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
        let t0 = Instant::now();
        let (topology, replica_devs) = Self::resolve_topology(parallel)?;
        let n_rep = replica_devs.len();
        let slots_per_replica = total_slots.max(n_rep).div_ceil(n_rep).max(1);

        eprintln!(
            "[qwen4-pool] Launching topology={} ({} independent 1-GPU replica(s), GPUs {:?}, {} slot(s)/replica = {} total)",
            topology.label(),
            n_rep,
            replica_devs,
            slots_per_replica,
            n_rep * slots_per_replica
        );

        let mut replicas = Vec::with_capacity(n_rep);
        let mut eff_max_seq = usize::MAX;
        let mut ple_in_vram = false;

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

        let num_slots = n_rep * slots_per_replica;
        eprintln!(
            "[qwen4-pool] All {} replica(s) ready in {:.2}s (topology={}, ple_in_vram={}, max_seq={}, total_slots={})",
            n_rep,
            t0.elapsed().as_secs_f64(),
            topology.label(),
            ple_in_vram,
            eff_max_seq,
            num_slots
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
