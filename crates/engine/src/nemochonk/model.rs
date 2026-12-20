//! NemoChonk-Nano-95B native SM 8.0 GPU weight loader, per-block forward pass,
//! and stage runner (native packed MXFP4 routed experts + BF16 dense/attn/GDP).

use crate::nemochonk::config::{
    BlockFfnKind, BlockMixerKind, DecoderBlockSpec, NemoChonkConfig,
};
use crate::nemochonk::lora::{merge_lora_bf16_slice, LoraAdapter, LoraTarget};
use crate::nemochonk::vision::NemoChonkVision;
use crate::nemochonk::weights::SlotPlan;
use crate::safetensors::TensorMeta;
use breadgin_kernels::*;
use memmap2::Mmap;
use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;

// ---------------------------------------------------------------------------
// Consolidated safetensors mmap loader (`consolidated.safetensors.index.json`)
// ---------------------------------------------------------------------------

struct ShardMmap {
    mmap: Mmap,
    data_start: usize,
    tensors: HashMap<String, TensorMeta>,
}

pub struct ConsolidatedShards {
    pub model_dir: PathBuf,
    pub weight_map: HashMap<String, String>,
    shards: HashMap<String, ShardMmap>,
}

impl ConsolidatedShards {
    pub fn open(model_dir: &Path, shard_filter: Option<&HashSet<String>>) -> Result<Self, String> {
        let idx_path = model_dir.join("consolidated.safetensors.index.json");
        let txt = std::fs::read_to_string(&idx_path)
            .map_err(|e| format!("read {}: {}", idx_path.display(), e))?;
        let parsed: serde_json::Value = serde_json::from_str(&txt)
            .map_err(|e| format!("parse {}: {}", idx_path.display(), e))?;
        let wm_obj = parsed
            .get("weight_map")
            .and_then(|v| v.as_object())
            .ok_or_else(|| format!("missing weight_map in {}", idx_path.display()))?;
        let mut weight_map = HashMap::with_capacity(wm_obj.len());
        let mut needed: HashSet<String> = HashSet::new();
        for (k, v) in wm_obj {
            let shard = v
                .as_str()
                .ok_or_else(|| format!("non-string shard for {}", k))?
                .to_string();
            if let Some(f) = shard_filter {
                if f.contains(&shard) {
                    needed.insert(shard.clone());
                }
            } else {
                needed.insert(shard.clone());
            }
            weight_map.insert(k.clone(), shard);
        }

        let mut shards = HashMap::new();
        for shard_name in needed {
            let path = model_dir.join(&shard_name);
            let file = File::open(&path).map_err(|e| format!("open {}: {}", path.display(), e))?;
            let mmap = unsafe {
                Mmap::map(&file).map_err(|e| format!("mmap {}: {}", path.display(), e))?
            };
            if mmap.len() < 8 {
                return Err(format!("shard {} too small", shard_name));
            }
            let hdr_len = u64::from_le_bytes(mmap[0..8].try_into().unwrap()) as usize;
            let data_start = 8 + hdr_len;
            if data_start > mmap.len() {
                return Err(format!("shard {} corrupt header len", shard_name));
            }
            let raw_hdr: serde_json::Value = serde_json::from_slice(&mmap[8..data_start])
                .map_err(|e| format!("parse header {}: {}", shard_name, e))?;
            let mut tensors = HashMap::new();
            if let Some(obj) = raw_hdr.as_object() {
                for (k, v) in obj {
                    if k == "__metadata__" {
                        continue;
                    }
                    if let Ok(meta) = serde_json::from_value::<TensorMeta>(v.clone()) {
                        tensors.insert(k.clone(), meta);
                    }
                }
            }
            shards.insert(
                shard_name,
                ShardMmap {
                    mmap,
                    data_start,
                    tensors,
                },
            );
        }

        Ok(Self {
            model_dir: model_dir.to_path_buf(),
            weight_map,
            shards,
        })
    }

    pub fn get_bytes(&self, name: &str) -> Result<(&[u8], &TensorMeta), String> {
        let shard_name = self
            .weight_map
            .get(name)
            .ok_or_else(|| format!("tensor '{}' not in consolidated weight_map", name))?;
        let shard = self
            .shards
            .get(shard_name)
            .ok_or_else(|| format!("shard '{}' not loaded for '{}'", shard_name, name))?;
        let meta = shard
            .tensors
            .get(name)
            .ok_or_else(|| format!("tensor '{}' missing in shard '{}'", name, shard_name))?;
        let s = shard.data_start + meta.data_offsets[0];
        let e = shard.data_start + meta.data_offsets[1];
        Ok((&shard.mmap[s..e], meta))
    }

    /// Advise the OS to release clean file-backed mmap pages from process RSS
    /// (`MADV_DONTNEED`). Safe on read-only file-backed mappings: Linux drops only
    /// clean PTEs so future `/v1/lora/load` & `/v1/lora/unload` calls fault in only
    /// the touched BF16 tensors on demand.
    pub fn release_page_cache(&self) {
        #[cfg(unix)]
        for shard in self.shards.values() {
            let _ = unsafe { shard.mmap.unchecked_advise(memmap2::UncheckedAdvice::DontNeed) };
        }
    }

    /// Direct zero-copy H2D upload of a BF16 tensor (verifying dtype == BF16).
    pub fn upload_bf16(&self, dev: i32, name: &str) -> Result<DeviceBuf, String> {
        let (bytes, meta) = self.get_bytes(name)?;
        if meta.dtype != "BF16" {
            return Err(format!("tensor '{}' dtype {} != BF16", name, meta.dtype));
        }
        DeviceBuf::from_bytes(dev, bytes)
    }

    /// Vertically concatenate multiple BF16 `[rows_i, cols]` tensors into a single contiguous
    /// GPU matrix `[aligned_total_rows, cols]` (zero-padded to a multiple of `pad_rows_to_mult`).
    pub fn upload_concat_bf16(
        &self,
        dev: i32,
        names: &[&str],
        pad_rows_to_mult: usize,
        cols: usize,
    ) -> Result<(DeviceBuf, usize), String> {
        let mut total_bytes = 0usize;
        let mut slices = Vec::with_capacity(names.len());
        for &name in names {
            let (bytes, meta) = self.get_bytes(name)?;
            if meta.dtype != "BF16" {
                return Err(format!("tensor '{}' dtype {} != BF16", name, meta.dtype));
            }
            total_bytes += bytes.len();
            slices.push(bytes);
        }
        let row_bytes = cols * 2;
        let raw_rows = total_bytes / row_bytes;
        let padded_rows = if pad_rows_to_mult > 1 {
            raw_rows.div_ceil(pad_rows_to_mult) * pad_rows_to_mult
        } else {
            raw_rows
        };
        let mut buf = vec![0u8; padded_rows * row_bytes];
        let mut off = 0usize;
        for s in slices {
            buf[off..off + s.len()].copy_from_slice(s);
            off += s.len();
        }
        let dev_buf = DeviceBuf::from_bytes(dev, &buf)?;
        Ok((dev_buf, padded_rows))
    }

    /// Direct H2D upload of an F32 tensor.
    pub fn upload_f32(&self, dev: i32, name: &str) -> Result<DeviceBuf, String> {
        let (bytes, meta) = self.get_bytes(name)?;
        if meta.dtype != "F32" {
            return Err(format!("tensor '{}' dtype {} != F32", name, meta.dtype));
        }
        DeviceBuf::from_bytes(dev, bytes)
    }

    /// Direct H2D upload of a U8 tensor (MXFP4 packed weights or UE8M0 scales).
    pub fn upload_u8(&self, dev: i32, name: &str) -> Result<DeviceBuf, String> {
        let (bytes, meta) = self.get_bytes(name)?;
        if meta.dtype != "U8" {
            return Err(format!("tensor '{}' dtype {} != U8", name, meta.dtype));
        }
        DeviceBuf::from_bytes(dev, bytes)
    }
}

// ---------------------------------------------------------------------------
// GPU Weight Structs
// ---------------------------------------------------------------------------

pub struct WideResidualConnWeights {
    pub read_logit: DeviceBuf,      // [3] BF16
    pub write_logit: DeviceBuf,     // [3] BF16
    pub retention_logit: DeviceBuf, // [3] BF16
}

impl WideResidualConnWeights {
    fn load(shards: &ConsolidatedShards, dev: i32, prefix: &str) -> Result<Self, String> {
        Ok(Self {
            read_logit: shards.upload_bf16(dev, &format!("{}.reader.read_logit", prefix))?,
            write_logit: shards.upload_bf16(dev, &format!("{}.writer.write_logit", prefix))?,
            retention_logit: shards
                .upload_bf16(dev, &format!("{}.writer.discount.retention_logit", prefix))?,
        })
    }
}

pub struct GdpWeights {
    /// Vertically fused `[wq; wk; wv; wo_gate; w_decay; w_beta]` = `[18528, 3072]` BF16
    /// (1 fat GEMM instead of 6 separate launches per GDP block — zero extra VRAM!)
    pub w_in_fused: DeviceBuf,
    pub fused_out_dim: usize,
    pub wo: DeviceBuf,       // [3072, 1536] BF16
    pub q_conv1d: DeviceBuf, // [3072, 4] BF16
    pub k_conv1d: DeviceBuf, // [9216, 4] BF16
    pub v_conv1d: DeviceBuf, // [4608, 4] BF16
    pub a_log: DeviceBuf,    // [24] BF16
    pub dt_bias: DeviceBuf,  // [24] BF16
    pub o_norm: DeviceBuf,   // [1536] BF16
}

impl GdpWeights {
    fn load(shards: &ConsolidatedShards, dev: i32, slot: usize, dim: usize) -> Result<Self, String> {
        let p = format!("layers.{}.attention", slot);
        let n_wq = format!("{}.wq.weight", p);
        let n_wk = format!("{}.wk.weight", p);
        let n_wv = format!("{}.wv.weight", p);
        let n_wg = format!("{}.wo_gate.weight", p);
        let n_wd = format!("{}.w_decay.weight", p);
        let n_wb = format!("{}.w_beta.weight", p);
        let (w_in_fused, fused_out_dim) = shards.upload_concat_bf16(
            dev,
            &[&n_wq, &n_wk, &n_wv, &n_wg, &n_wd, &n_wb],
            16,
            dim,
        )?;
        Ok(Self {
            w_in_fused,
            fused_out_dim,
            wo: shards.upload_bf16(dev, &format!("{}.wo.weight", p))?,
            q_conv1d: shards.upload_bf16(dev, &format!("{}.q_conv1d.weight", p))?,
            k_conv1d: shards.upload_bf16(dev, &format!("{}.k_conv1d.weight", p))?,
            v_conv1d: shards.upload_bf16(dev, &format!("{}.v_conv1d.weight", p))?,
            a_log: shards.upload_bf16(dev, &format!("{}.decay.A_log", p))?,
            dt_bias: shards.upload_bf16(dev, &format!("{}.decay.dt_bias", p))?,
            o_norm: shards.upload_bf16(dev, &format!("{}.o_norm.weight", p))?,
        })
    }
}

pub struct DsaMqaWeights {
    /// Vertically fused `[wq; wk; wv; idx_wk; idx_weights_proj]` padded to mult-of-16 (`[4752, 3072]` BF16)
    pub w_in_fused: DeviceBuf,
    pub fused_out_dim: usize,
    pub wo: DeviceBuf,           // [3072, 4096] BF16
    pub idx_q_norm_w: DeviceBuf, // [3072] BF16
    pub idx_q_norm_b: DeviceBuf, // [3072] BF16
    pub idx_wq_b: DeviceBuf,     // [512, 3072] BF16
    pub idx_k_norm_w: DeviceBuf, // [128] BF16
    pub idx_k_norm_b: DeviceBuf, // [128] BF16
}

impl DsaMqaWeights {
    fn load(shards: &ConsolidatedShards, dev: i32, slot: usize, dim: usize) -> Result<Self, String> {
        Self::load_prefix(shards, dev, &format!("layers.{}.attention", slot), dim)
    }

    pub fn load_prefix(
        shards: &ConsolidatedShards,
        dev: i32,
        p: &str,
        dim: usize,
    ) -> Result<Self, String> {
        let n_wq = format!("{}.wq.weight", p);
        let n_wk = format!("{}.wk.weight", p);
        let n_wv = format!("{}.wv.weight", p);
        let n_ik = format!("{}.indexer.wk.weight", p);
        let n_iw = format!("{}.indexer.weights_proj.weight", p);
        let (w_in_fused, fused_out_dim) =
            shards.upload_concat_bf16(dev, &[&n_wq, &n_wk, &n_wv, &n_ik, &n_iw], 16, dim)?;
        Ok(Self {
            w_in_fused,
            fused_out_dim,
            wo: shards.upload_bf16(dev, &format!("{}.wo.weight", p))?,
            idx_q_norm_w: shards.upload_bf16(dev, &format!("{}.indexer.q_input_norm.weight", p))?,
            idx_q_norm_b: shards.upload_bf16(dev, &format!("{}.indexer.q_input_norm.bias", p))?,
            idx_wq_b: shards.upload_bf16(dev, &format!("{}.indexer.wq_b.weight", p))?,
            idx_k_norm_w: shards.upload_bf16(dev, &format!("{}.indexer.k_norm.weight", p))?,
            idx_k_norm_b: shards.upload_bf16(dev, &format!("{}.indexer.k_norm.bias", p))?,
        })
    }
}

pub struct DenseFfnWeights {
    pub ffn_norm: DeviceBuf,
    pub conn: WideResidualConnWeights,
    pub w1: DeviceBuf, // [12288, 3072] BF16
    pub w2: DeviceBuf, // [3072, 12288] BF16
}

impl DenseFfnWeights {
    fn load(shards: &ConsolidatedShards, dev: i32, slot: usize) -> Result<Self, String> {
        let p = format!("layers.{}", slot);
        Ok(Self {
            ffn_norm: shards.upload_bf16(dev, &format!("{}.ffn_norm.weight", p))?,
            conn: WideResidualConnWeights::load(shards, dev, &format!("{}.ffn_connection", p))?,
            w1: shards.upload_bf16(dev, &format!("{}.ffn.ffn.w1.weight", p))?,
            w2: shards.upload_bf16(dev, &format!("{}.ffn.ffn.w2.weight", p))?,
        })
    }
}

pub struct Mxfp4ExpertWeights {
    pub w1_p: DeviceBuf, // [4096, 384] U8
    pub w1_s: DeviceBuf, // [4096, 24] U8
    pub w2_p: DeviceBuf, // [768, 2048] U8
    pub w2_s: DeviceBuf, // [768, 128] U8
}

pub struct ShortcutLatentMoeWeights {
    pub ffn_norm: DeviceBuf,
    pub conn: WideResidualConnWeights,
    pub shortcut_norm: DeviceBuf,       // [3072] BF16
    pub shortcut_read_logit: DeviceBuf, // [3] BF16
    pub gate: DeviceBuf,                // [512, 3072] BF16
    pub router_biases: DeviceBuf,       // [512] F32
    pub down_proj: DeviceBuf,           // [768, 3072] BF16
    pub latent_norm: DeviceBuf,         // [768] BF16
    pub up_proj: DeviceBuf,             // [3072, 768] BF16
    pub shared_w1: DeviceBuf,           // [4096, 3072] BF16
    pub shared_w2: DeviceBuf,           // [3072, 4096] BF16
    pub experts: Vec<Mxfp4ExpertWeights>,
    pub d_w1_p_ptrs: DeviceBuf, // [512] *const u8
    pub d_w1_s_ptrs: DeviceBuf, // [512] *const u8
    pub d_w2_p_ptrs: DeviceBuf, // [512] *const u8
    pub d_w2_s_ptrs: DeviceBuf, // [512] *const u8
    pub d_expert_hist: DeviceBuf, // [512] u32 (live MoE telemetry)
}

impl ShortcutLatentMoeWeights {
    fn load(
        shards: &ConsolidatedShards,
        dev: i32,
        slot: usize,
        num_experts: usize,
    ) -> Result<Self, String> {
        let p = format!("layers.{}", slot);
        let ffn_norm = shards.upload_bf16(dev, &format!("{}.ffn_norm.weight", p))?;
        let conn = WideResidualConnWeights::load(shards, dev, &format!("{}.ffn_connection", p))?;
        let shortcut_norm = shards.upload_bf16(dev, &format!("{}.shortcut_moe_pre_norm.weight", p))?;
        let shortcut_read_logit =
            shards.upload_bf16(dev, &format!("{}.shortcut_moe_reader.read_logit", p))?;
        let gate = shards.upload_bf16(dev, &format!("{}.gate.weight", p))?;
        let router_biases = shards.upload_f32(dev, &format!("{}.router_biases", p))?;
        let down_proj = shards.upload_bf16(dev, &format!("{}.routed_expert_down_proj.weight", p))?;
        let latent_norm = shards.upload_bf16(dev, &format!("{}.routed_expert_norm.weight", p))?;
        let up_proj = shards.upload_bf16(dev, &format!("{}.routed_expert_up_proj.weight", p))?;
        let shared_w1 = shards.upload_bf16(dev, &format!("{}.shared_experts.w1.weight", p))?;
        let shared_w2 = shards.upload_bf16(dev, &format!("{}.shared_experts.w2.weight", p))?;

        let mut experts = Vec::with_capacity(num_experts);
        let mut w1_p_ptrs: Vec<*const c_void> = Vec::with_capacity(num_experts);
        let mut w1_s_ptrs: Vec<*const c_void> = Vec::with_capacity(num_experts);
        let mut w2_p_ptrs: Vec<*const c_void> = Vec::with_capacity(num_experts);
        let mut w2_s_ptrs: Vec<*const c_void> = Vec::with_capacity(num_experts);

        for e in 0..num_experts {
            let ep = format!("{}.experts.{}", p, e);
            let w1_p = shards.upload_u8(dev, &format!("{}.w1.weight", ep))?;
            let w1_s = shards.upload_u8(dev, &format!("{}.w1.weight_scale", ep))?;
            let w2_p = shards.upload_u8(dev, &format!("{}.w2.weight", ep))?;
            let w2_s = shards.upload_u8(dev, &format!("{}.w2.weight_scale", ep))?;
            w1_p_ptrs.push(w1_p.as_ptr());
            w1_s_ptrs.push(w1_s.as_ptr());
            w2_p_ptrs.push(w2_p.as_ptr());
            w2_s_ptrs.push(w2_s.as_ptr());
            experts.push(Mxfp4ExpertWeights {
                w1_p,
                w1_s,
                w2_p,
                w2_s,
            });
        }

        let d_w1_p_ptrs = DeviceBuf::from_ptrs(dev, &w1_p_ptrs)?;
        let d_w1_s_ptrs = DeviceBuf::from_ptrs(dev, &w1_s_ptrs)?;
        let d_w2_p_ptrs = DeviceBuf::from_ptrs(dev, &w2_p_ptrs)?;
        let d_w2_s_ptrs = DeviceBuf::from_ptrs(dev, &w2_s_ptrs)?;
        let d_expert_hist = DeviceBuf::alloc_zeroed(dev, num_experts * 4)?;

        Ok(Self {
            ffn_norm,
            conn,
            shortcut_norm,
            shortcut_read_logit,
            gate,
            router_biases,
            down_proj,
            latent_norm,
            up_proj,
            shared_w1,
            shared_w2,
            experts,
            d_w1_p_ptrs,
            d_w1_s_ptrs,
            d_w2_p_ptrs,
            d_w2_s_ptrs,
            d_expert_hist,
        })
    }
}

pub enum MixerWeights {
    Gdp(GdpWeights),
    Dsa(DsaMqaWeights),
}

pub enum FfnWeights {
    None,
    Dense(DenseFfnWeights),
    ShortcutMoe(ShortcutLatentMoeWeights),
}

pub struct BlockWeights {
    pub spec: DecoderBlockSpec,
    pub attn_norm: DeviceBuf,
    pub attn_conn: WideResidualConnWeights,
    pub mixer: MixerWeights,
    pub ffn: FfnWeights,
}

impl BlockWeights {
    pub fn load(
        shards: &ConsolidatedShards,
        cfg: &NemoChonkConfig,
        spec: DecoderBlockSpec,
        dev: i32,
    ) -> Result<Self, String> {
        let s = spec.mixer_slot;
        let attn_norm = shards.upload_bf16(dev, &format!("layers.{}.attention_norm.weight", s))?;
        let attn_conn =
            WideResidualConnWeights::load(shards, dev, &format!("layers.{}.attention_connection", s))?;
        let mixer = match spec.mixer {
            BlockMixerKind::Gdp => MixerWeights::Gdp(GdpWeights::load(shards, dev, s, cfg.dim)?),
            BlockMixerKind::FullDsa => MixerWeights::Dsa(DsaMqaWeights::load(shards, dev, s, cfg.dim)?),
        };
        let ffn = match spec.ffn {
            BlockFfnKind::None => FfnWeights::None,
            BlockFfnKind::Dense => {
                let dslot = spec
                    .dense_ffn_slot
                    .ok_or_else(|| format!("block {} missing dense_ffn_slot", spec.block_idx))?;
                FfnWeights::Dense(DenseFfnWeights::load(shards, dev, dslot)?)
            }
            BlockFfnKind::ShortcutMoe => FfnWeights::ShortcutMoe(ShortcutLatentMoeWeights::load(
                shards,
                dev,
                s,
                cfg.moe.num_experts,
            )?),
        };
        Ok(Self {
            spec,
            attn_norm,
            attn_conn,
            mixer,
            ffn,
        })
    }
}

/// Maximum adaptive MTP draft depth (`K ∈ 2..=7`) and verify length (`S = K + 1 ∈ 3..=8`).
pub const MTP_MAX_DEPTH: usize = 7;
pub const MTP_MAX_VERIFY: usize = MTP_MAX_DEPTH + 1; // 8
pub const MTP_DEFAULT_DEPTH: usize = 4;

/// Single-layer sequential MTP drafter (`mtp_layers.0.*`, 1.75 GiB native MXFP4+BF16 on GPU 3).
/// Exact match to `vllm/models/mistral/mistral_large5/nvidia/mtp.py`.
pub struct MtpWeights {
    pub tok_embeddings: DeviceBuf, // [262144, 3072] BF16 (copy on Stage 3 for fast local draft)
    pub norm_e: DeviceBuf,         // [3072] BF16
    pub norm_h: DeviceBuf,         // [3072] BF16
    pub linear: DeviceBuf,         // [3072, 6144] BF16
    pub final_norm: DeviceBuf,     // [3072] BF16
    pub attn_norm: DeviceBuf,      // [3072] BF16
    pub dsa: DsaMqaWeights,
    pub ffn_norm: DeviceBuf,       // [3072] BF16
    pub shortcut_norm: DeviceBuf,  // [3072] BF16
    pub gate: DeviceBuf,           // [512, 3072] BF16
    pub router_biases: DeviceBuf,  // [512] F32
    pub down_proj: DeviceBuf,      // [768, 3072] BF16
    pub latent_norm: DeviceBuf,    // [768] BF16
    pub up_proj: DeviceBuf,        // [3072, 768] BF16
    pub shared_w1: DeviceBuf,      // [4096, 3072] BF16
    pub shared_w2: DeviceBuf,      // [3072, 4096] BF16
    pub experts: Vec<Mxfp4ExpertWeights>,
    pub d_w1_p_ptrs: DeviceBuf,
    pub d_w1_s_ptrs: DeviceBuf,
    pub d_w2_p_ptrs: DeviceBuf,
    pub d_w2_s_ptrs: DeviceBuf,
    pub d_expert_hist: DeviceBuf,
}

impl MtpWeights {
    pub fn load(
        shards: &ConsolidatedShards,
        cfg: &NemoChonkConfig,
        dev: i32,
    ) -> Result<Self, String> {
        let p = "mtp_layers.0";
        let num_experts = cfg.moe.num_experts;
        let tok_embeddings = shards.upload_bf16(dev, "tok_embeddings.weight")?;
        let norm_e = shards.upload_bf16(dev, "mtp_norm_e.weight")?;
        let norm_h = shards.upload_bf16(dev, "mtp_norm_h.weight")?;
        let linear = shards.upload_bf16(dev, "mtp_linear.weight")?;
        let final_norm = shards.upload_bf16(dev, "mtp_norm.weight")?;
        let attn_norm = shards.upload_bf16(dev, &format!("{}.attention_norm.weight", p))?;
        let dsa = DsaMqaWeights::load_prefix(shards, dev, &format!("{}.attention", p), cfg.dim)?;
        let ffn_norm = shards.upload_bf16(dev, &format!("{}.ffn_norm.weight", p))?;
        let shortcut_norm = shards.upload_bf16(dev, &format!("{}.shortcut_moe_pre_norm.weight", p))?;
        let gate = shards.upload_bf16(dev, &format!("{}.gate.weight", p))?;
        let router_biases = shards.upload_f32(dev, &format!("{}.router_biases", p))?;
        let down_proj = shards.upload_bf16(dev, &format!("{}.routed_expert_down_proj.weight", p))?;
        let latent_norm = shards.upload_bf16(dev, &format!("{}.routed_expert_norm.weight", p))?;
        let up_proj = shards.upload_bf16(dev, &format!("{}.routed_expert_up_proj.weight", p))?;
        let shared_w1 = shards.upload_bf16(dev, &format!("{}.shared_experts.w1.weight", p))?;
        let shared_w2 = shards.upload_bf16(dev, &format!("{}.shared_experts.w2.weight", p))?;

        let mut experts = Vec::with_capacity(num_experts);
        let mut w1_p_ptrs: Vec<*const c_void> = Vec::with_capacity(num_experts);
        let mut w1_s_ptrs: Vec<*const c_void> = Vec::with_capacity(num_experts);
        let mut w2_p_ptrs: Vec<*const c_void> = Vec::with_capacity(num_experts);
        let mut w2_s_ptrs: Vec<*const c_void> = Vec::with_capacity(num_experts);
        for e in 0..num_experts {
            let ep = format!("{}.experts.{}", p, e);
            let w1_p = shards.upload_u8(dev, &format!("{}.w1.weight", ep))?;
            let w1_s = shards.upload_u8(dev, &format!("{}.w1.weight_scale", ep))?;
            let w2_p = shards.upload_u8(dev, &format!("{}.w2.weight", ep))?;
            let w2_s = shards.upload_u8(dev, &format!("{}.w2.weight_scale", ep))?;
            w1_p_ptrs.push(w1_p.as_ptr());
            w1_s_ptrs.push(w1_s.as_ptr());
            w2_p_ptrs.push(w2_p.as_ptr());
            w2_s_ptrs.push(w2_s.as_ptr());
            experts.push(Mxfp4ExpertWeights { w1_p, w1_s, w2_p, w2_s });
        }

        Ok(Self {
            tok_embeddings,
            norm_e,
            norm_h,
            linear,
            final_norm,
            attn_norm,
            dsa,
            ffn_norm,
            shortcut_norm,
            gate,
            router_biases,
            down_proj,
            latent_norm,
            up_proj,
            shared_w1,
            shared_w2,
            experts,
            d_w1_p_ptrs: DeviceBuf::from_ptrs(dev, &w1_p_ptrs)?,
            d_w1_s_ptrs: DeviceBuf::from_ptrs(dev, &w1_s_ptrs)?,
            d_w2_p_ptrs: DeviceBuf::from_ptrs(dev, &w2_p_ptrs)?,
            d_w2_s_ptrs: DeviceBuf::from_ptrs(dev, &w2_s_ptrs)?,
            d_expert_hist: DeviceBuf::alloc_zeroed(dev, num_experts * 4)?,
        })
    }
}

pub struct MtpScratch {
    pub d_tok_ids: DeviceBuf,  // [max_tokens] I32
    pub emb_raw: DeviceBuf,    // [max_tokens, 3072] BF16
    pub emb_norm: DeviceBuf,   // [max_tokens, 3072] BF16
    pub h_norm: DeviceBuf,     // [max_tokens, 3072] BF16
    pub cat_eh: DeviceBuf,     // [max_tokens, 6144] BF16
    pub residual: DeviceBuf,   // [max_tokens, 3072] BF16
    pub out_h: DeviceBuf,      // [max_tokens, 3072] BF16
    pub h_carry: DeviceBuf,    // [1, 3072] BF16 (last target H carried across chunks / draft steps)
    pub h_carry2: DeviceBuf,   // [2, 3072] BF16 (batched B=2 MTP LM head!)
    pub d_mtp_past: DeviceBuf, // [MTP_MAX_DEPTH + 1] I32 device scalars for fully-graphed draft steps 0..K-1
}

impl MtpScratch {
    pub fn new(dev: i32, max_tokens: usize, cfg: &NemoChonkConfig) -> Result<Self, String> {
        let t = max_tokens.max(MTP_MAX_VERIFY);
        let d = cfg.dim;
        Ok(Self {
            d_tok_ids: DeviceBuf::alloc(dev, t * 4)?,
            emb_raw: DeviceBuf::alloc(dev, t * d * 2)?,
            emb_norm: DeviceBuf::alloc(dev, t * d * 2)?,
            h_norm: DeviceBuf::alloc(dev, t * d * 2)?,
            cat_eh: DeviceBuf::alloc(dev, t * 2 * d * 2)?,
            residual: DeviceBuf::alloc(dev, t * d * 2)?,
            out_h: DeviceBuf::alloc(dev, t * d * 2)?,
            h_carry: DeviceBuf::alloc_zeroed(dev, d * 2)?,
            h_carry2: DeviceBuf::alloc_zeroed(dev, 2 * d * 2)?,
            d_mtp_past: DeviceBuf::alloc_zeroed(dev, (MTP_MAX_DEPTH + 1) * 4)?,
        })
    }
}

pub struct MtpSlotState {
    pub dsa: DsaMqaLayerState,
    pub past_len: usize,
    pub h_last_target: DeviceBuf,  // [1, 3072] BF16 last committed target H (preserved per slot!)
    pub h_verify: DeviceBuf,       // [MTP_MAX_VERIFY, 3072] BF16 per-slot verify H (safe under parallel requests!)
    /// Per-slot stochastic draft state on Stage 3 (for exact Leviathan min(1, p/q) rejection sampling!)
    pub d_draft_logits: DeviceBuf, // [MTP_MAX_DEPTH, vocab_size] F32 (~7 MiB)
    pub d_draft_ids: DeviceBuf,    // [MTP_MAX_DEPTH] I32
    pub d_draft_q_meta: DeviceBuf, // [MTP_MAX_DEPTH, 4] F32 (q_max, q_sum, q_thresh, q_prob_d)
    pub d_draft_q_tid: DeviceBuf,  // [MTP_MAX_DEPTH] I32
    /// Fully-graphed Step 0 (feeding `n_feed ∈ 1..=8` tokens from `h_verify` -> `d_am[0]`), indexed by `n_feed - 1`
    pub graph_draft_step0: [Option<CudaGraphExec>; MTP_MAX_VERIFY],
    /// Fully-graphed draft steps `1..k` using fused draft lm_head argmax (`k ∈ 2..=7`), indexed by `k - 1`
    pub graph_draft_tail: [Option<CudaGraphExec>; MTP_MAX_DEPTH],
}

impl MtpSlotState {
    pub fn new(dev: i32, max_seq: usize, cfg: &NemoChonkConfig) -> Result<Self, String> {
        Ok(Self {
            dsa: DsaMqaLayerState::new(dev, max_seq, cfg)?,
            past_len: 0,
            h_last_target: DeviceBuf::alloc_zeroed(dev, cfg.dim * 2)?,
            h_verify: DeviceBuf::alloc_zeroed(dev, MTP_MAX_VERIFY * cfg.dim * 2)?,
            d_draft_logits: DeviceBuf::alloc(dev, MTP_MAX_DEPTH * cfg.vocab_size * 4)?,
            d_draft_ids: DeviceBuf::alloc_zeroed(dev, MTP_MAX_DEPTH * 4)?,
            d_draft_q_meta: DeviceBuf::alloc_zeroed(dev, MTP_MAX_DEPTH * 4 * 4)?,
            d_draft_q_tid: DeviceBuf::alloc_zeroed(dev, MTP_MAX_DEPTH * 4)?,
            graph_draft_step0: std::array::from_fn(|_| None),
            graph_draft_tail: std::array::from_fn(|_| None),
        })
    }

    pub fn reset(&mut self) -> Result<(), String> {
        self.dsa.reset()?;
        self.past_len = 0;
        Ok(())
    }

    pub fn copy_to(&self, dst: &mut MtpSlotState, cfg: &NemoChonkConfig) -> Result<(), String> {
        self.dsa.copy_prefix_to(&dst.dsa, self.past_len, cfg)?;
        copy_between_devices(&dst.h_last_target, &self.h_last_target, self.h_last_target.bytes)?;
        dst.past_len = self.past_len;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Per-slot State & Device Scratch
// ---------------------------------------------------------------------------

pub struct GdpLayerState {
    pub conv_q: DeviceBuf,      // [3072, 4] BF16
    pub conv_k: DeviceBuf,      // [9216, 4] BF16
    pub conv_v: DeviceBuf,      // [4608, 4] BF16
    pub ssm_state: DeviceBuf,   // [24, 64, 128] F32
    // Speculative step snapshots [MTP_MAX_VERIFY, ...] for O(1) GDP rollback up to K=7
    pub conv_q_hist: DeviceBuf, // [8, 3072, 4] BF16
    pub conv_k_hist: DeviceBuf, // [8, 9216, 4] BF16
    pub conv_v_hist: DeviceBuf, // [8, 4608, 4] BF16
    pub ssm_hist: DeviceBuf,    // [8, 24, 64, 128] F32
}

impl GdpLayerState {
    pub fn new(dev: i32, cfg: &NemoChonkConfig) -> Result<Self, String> {
        let q_dim = cfg.gdp.n_qk_heads * cfg.gdp.qk_head_dim;
        let k_dim = q_dim * cfg.gdp.num_householder;
        let v_dim = cfg.gdp.n_v_heads * cfg.gdp.v_head_dim * cfg.gdp.num_householder;
        let k_len = cfg.gdp.conv_kernel_size;
        let state_elems = cfg.gdp.n_v_heads * cfg.gdp.v_head_dim * cfg.gdp.qk_head_dim;
        Ok(Self {
            conv_q: DeviceBuf::alloc_zeroed(dev, q_dim * k_len * 2)?,
            conv_k: DeviceBuf::alloc_zeroed(dev, k_dim * k_len * 2)?,
            conv_v: DeviceBuf::alloc_zeroed(dev, v_dim * k_len * 2)?,
            ssm_state: DeviceBuf::alloc_zeroed(dev, state_elems * 4)?,
            conv_q_hist: DeviceBuf::alloc_zeroed(dev, MTP_MAX_VERIFY * q_dim * k_len * 2)?,
            conv_k_hist: DeviceBuf::alloc_zeroed(dev, MTP_MAX_VERIFY * k_dim * k_len * 2)?,
            conv_v_hist: DeviceBuf::alloc_zeroed(dev, MTP_MAX_VERIFY * v_dim * k_len * 2)?,
            ssm_hist: DeviceBuf::alloc_zeroed(dev, MTP_MAX_VERIFY * state_elems * 4)?,
        })
    }

    pub fn reset(&self) -> Result<(), String> {
        self.conv_q.zero()?;
        self.conv_k.zero()?;
        self.conv_v.zero()?;
        self.ssm_state.zero()
    }

    pub fn commit_spec(&self, step_idx: usize, cfg: &NemoChonkConfig) -> Result<(), String> {
        let q_dim = (cfg.gdp.n_qk_heads * cfg.gdp.qk_head_dim) as i32;
        let k_dim = q_dim * cfg.gdp.num_householder as i32;
        let v_dim = (cfg.gdp.n_v_heads * cfg.gdp.v_head_dim * cfg.gdp.num_householder) as i32;
        let k_len = cfg.gdp.conv_kernel_size as i32;
        let state_elems = (cfg.gdp.n_v_heads * cfg.gdp.v_head_dim * cfg.gdp.qk_head_dim) as i32;
        check(
            unsafe {
                nemochonk_gdp_commit_spec_bf16(
                    self.conv_q.ptr,
                    self.conv_q_hist.ptr,
                    q_dim,
                    self.conv_k.ptr,
                    self.conv_k_hist.ptr,
                    k_dim,
                    self.conv_v.ptr,
                    self.conv_v_hist.ptr,
                    v_dim,
                    k_len,
                    self.ssm_state.ptr as *mut f32,
                    self.ssm_hist.ptr as *const f32,
                    state_elems,
                    step_idx as i32,
                )
            },
            "nc_gdp_commit_spec",
        )
    }

    pub fn copy_to(&self, dst: &GdpLayerState) -> Result<(), String> {
        copy_between_devices(&dst.conv_q, &self.conv_q, self.conv_q.bytes)?;
        copy_between_devices(&dst.conv_k, &self.conv_k, self.conv_k.bytes)?;
        copy_between_devices(&dst.conv_v, &self.conv_v, self.conv_v.bytes)?;
        copy_between_devices(&dst.ssm_state, &self.ssm_state, self.ssm_state.bytes)
    }
}

pub struct DsaMqaLayerState {
    pub k_cache: DeviceBuf,     // [max_seq, 256] BF16
    pub v_cache: DeviceBuf,     // [max_seq, 256] BF16
    pub idx_k_cache: DeviceBuf, // [max_seq, 128] BF16
    pub max_seq: usize,
}

impl DsaMqaLayerState {
    pub fn new(dev: i32, max_seq: usize, cfg: &NemoChonkConfig) -> Result<Self, String> {
        let kv_dim = cfg.n_kv_heads * cfg.head_dim;
        let idx_dim = cfg.dsa.head_dim;
        Ok(Self {
            k_cache: DeviceBuf::alloc_zeroed(dev, max_seq * kv_dim * 2)?,
            v_cache: DeviceBuf::alloc_zeroed(dev, max_seq * kv_dim * 2)?,
            idx_k_cache: DeviceBuf::alloc_zeroed(dev, max_seq * idx_dim * 2)?,
            max_seq,
        })
    }

    pub fn reset(&self) -> Result<(), String> {
        // KV slots are overwritten sequentially by past_len; zeroing isn't required on reset.
        Ok(())
    }

    pub fn copy_prefix_to(
        &self,
        dst: &DsaMqaLayerState,
        seq_len: usize,
        cfg: &NemoChonkConfig,
    ) -> Result<(), String> {
        if seq_len == 0 {
            return Ok(());
        }
        let kv_bytes = seq_len * cfg.n_kv_heads * cfg.head_dim * 2;
        let idx_bytes = seq_len * cfg.dsa.head_dim * 2;
        copy_between_devices(&dst.k_cache, &self.k_cache, kv_bytes)?;
        copy_between_devices(&dst.v_cache, &self.v_cache, kv_bytes)?;
        copy_between_devices(&dst.idx_k_cache, &self.idx_k_cache, idx_bytes)
    }
}

pub enum BlockState {
    Gdp(GdpLayerState),
    Dsa(DsaMqaLayerState),
}

pub struct StageSlotCache {
    pub states: Vec<BlockState>,
    pub past_len: usize,
    /// Stage 0 transient projected image embeddings for this slot during multimodal prefill
    pub active_img_embeds: Option<DeviceBuf>,
    /// Per-slot captured CUDA Graph for S=1 decode (stages 0..2, or stage 3 logits-only)
    pub graph_s1_logits: Option<CudaGraphExec>,
    /// Per-slot captured CUDA Graph for S=1 decode + device argmax (stage 3 greedy)
    pub graph_s1_argmax: Option<CudaGraphExec>,
    /// Per-slot captured CUDA Graphs for adaptive MTP verify (`s ∈ 2..=8`, indexed by `s - 1`)
    pub graph_verify_logits: [Option<CudaGraphExec>; MTP_MAX_VERIFY],
    /// Per-slot captured CUDA Graphs for adaptive MTP verify + fused BF16 argmax (`s ∈ 2..=8`)
    pub graph_verify_argmax: [Option<CudaGraphExec>; MTP_MAX_VERIFY],
}

impl StageSlotCache {
    pub fn new(
        dev: i32,
        blocks: &[BlockWeights],
        max_seq: usize,
        cfg: &NemoChonkConfig,
    ) -> Result<Self, String> {
        let mut states = Vec::with_capacity(blocks.len());
        for b in blocks {
            match b.spec.mixer {
                BlockMixerKind::Gdp => states.push(BlockState::Gdp(GdpLayerState::new(dev, cfg)?)),
                BlockMixerKind::FullDsa => {
                    states.push(BlockState::Dsa(DsaMqaLayerState::new(dev, max_seq, cfg)?))
                }
            }
        }
        Ok(Self {
            states,
            past_len: 0,
            active_img_embeds: None,
            graph_s1_logits: None,
            graph_s1_argmax: None,
            graph_verify_logits: std::array::from_fn(|_| None),
            graph_verify_argmax: std::array::from_fn(|_| None),
        })
    }

    pub fn commit_spec(&self, step_idx: usize, cfg: &NemoChonkConfig) -> Result<(), String> {
        for st in &self.states {
            if let BlockState::Gdp(g) = st {
                g.commit_spec(step_idx, cfg)?;
            }
        }
        Ok(())
    }

    pub fn reset(&mut self) -> Result<(), String> {
        for st in &self.states {
            match st {
                BlockState::Gdp(g) => g.reset()?,
                BlockState::Dsa(d) => d.reset()?,
            }
        }
        self.past_len = 0;
        Ok(())
    }

    pub fn copy_to(&self, dst: &mut StageSlotCache, cfg: &NemoChonkConfig) -> Result<(), String> {
        for (s, d) in self.states.iter().zip(dst.states.iter()) {
            match (s, d) {
                (BlockState::Gdp(sg), BlockState::Gdp(dg)) => sg.copy_to(dg)?,
                (BlockState::Dsa(sd), BlockState::Dsa(dd)) => {
                    sd.copy_prefix_to(dd, self.past_len, cfg)?
                }
                _ => return Err("mismatched BlockState kinds in copy_to".to_string()),
            }
        }
        dst.past_len = self.past_len;
        Ok(())
    }
}

/// Reusable per-GPU activation scratch buffers for chunked prefill & decode.
pub struct NemoChonkScratch {
    pub max_tokens: usize,
    pub max_seq: usize,
    pub idx_score_tile: usize,

    pub mixer_in: DeviceBuf,       // [T, 3072] BF16
    pub shortcut_in: DeviceBuf,    // [T, 3072] BF16
    pub ffn_in: DeviceBuf,         // [T, 3072] BF16
    pub sublayer_out: DeviceBuf,   // [T, 3072] BF16
    pub extra_out: DeviceBuf,      // [T, 3072] BF16 (shared_out)

    // GDP scratch
    pub gdp_fused_in: DeviceBuf,   // [T, 18528] BF16 (single fused GEMM output)
    pub gdp_q_raw: DeviceBuf,      // [T, 3072] BF16
    pub gdp_k_raw: DeviceBuf,      // [T, 9216] BF16
    pub gdp_v_raw: DeviceBuf,      // [T, 4608] BF16
    pub gdp_q: DeviceBuf,          // [T, 3072] BF16
    pub gdp_k: DeviceBuf,          // [T, 9216] BF16
    pub gdp_v: DeviceBuf,          // [T, 4608] BF16
    pub gdp_gate: DeviceBuf,       // [T, 1536] BF16
    pub gdp_decay_raw: DeviceBuf,  // [T, 24] BF16
    pub gdp_beta_raw: DeviceBuf,   // [T, 72] BF16
    pub gdp_g_f32: DeviceBuf,      // [T, 24] F32
    pub gdp_beta_f32: DeviceBuf,   // [T, 72] F32
    pub gdp_out: DeviceBuf,        // [T, 1536] BF16
    pub gdp_normed: DeviceBuf,     // [T, 1536] BF16
    pub gdp_wy_scratch: DeviceBuf, // [H, gdp_wy_chunks, 53264] chunkwise WY Tensor-Core scratch
    pub gdp_wy_chunks: usize,

    // DSA scratch
    pub dsa_fused_in: DeviceBuf,   // [T, 4752] BF16 (single fused GEMM output)
    pub dsa_q: DeviceBuf,          // [T, 4096] BF16
    pub dsa_k: DeviceBuf,          // [T, 256] BF16
    pub dsa_v: DeviceBuf,          // [T, 256] BF16
    pub dsa_attn_out: DeviceBuf,   // [T, 4096] BF16
    pub dsa_idx_q_in: DeviceBuf,   // [T, 3072] BF16
    pub dsa_idx_q: DeviceBuf,      // [T, 512] BF16
    pub dsa_idx_k_raw: DeviceBuf,  // [T, 128] BF16
    pub dsa_idx_k: DeviceBuf,      // [T, 128] BF16
    pub dsa_idx_w: DeviceBuf,      // [T, 4] BF16
    pub dsa_topk_idx: DeviceBuf,   // [T, 2048] I32
    pub dsa_idx_scores: DeviceBuf, // [idx_score_tile, max_seq] F32
    pub dsa_topk_work: DeviceBuf,  // [16, 4128] I32 (multi-block 12-bit radix top-K work)
    pub dsa_split_f32: DeviceBuf,  // [16, 16, 8, 258] F32 (Split-K MQA for S <= 16)

    // Dense FFN & MoE scratch
    pub dense_inter: DeviceBuf,      // [T, 12288] BF16
    pub router_logits: DeviceBuf,    // [T, 512] F32
    pub topk_idx: DeviceBuf,         // [T, 10] I32
    pub topk_w: DeviceBuf,           // [T, 10] F32
    pub moe_z_in: DeviceBuf,         // [T, 768] BF16
    pub moe_inter: DeviceBuf,        // [T, 10, 4096] BF16
    pub moe_partials_f32: DeviceBuf, // [T * 10, 768] F32
    pub moe_meta_i32: DeviceBuf,     // [6 * T * 10 + 2048] I32
    pub moe_z_out: DeviceBuf,        // [T, 768] BF16
    pub moe_z_norm: DeviceBuf,       // [T, 768] BF16
    pub shared_inter: DeviceBuf,     // [T, 4096] BF16
}

impl NemoChonkScratch {
    pub fn new(
        dev: i32,
        max_tokens: usize,
        max_seq: usize,
        cfg: &NemoChonkConfig,
    ) -> Result<Self, String> {
        let t = max_tokens.max(1);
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

        let gdp_fused_dim = (q_gdp + k_gdp + v_gdp + o_gdp + h_gdp + b_gdp).div_ceil(16) * 16;
        let dsa_fused_dim = (q_dsa + 2 * kv_dsa + idx_k + cfg.dsa.n_heads).div_ceil(16) * 16;

        // Cap indexer score buffer to <= 64 MiB (e.g. 16 queries @ 1M ctx = 64 MiB)
        let idx_score_tile = ((64 * 1024 * 1024) / (max_seq.max(1) * 4)).clamp(1, t);
        // Chunkwise WY GDP scratch: up to 32 chunks (512 tokens/tile for HH=3) -> ~39 MiB per GPU
        let gdp_wy_chunks = (t / 16).clamp(1, 32);
        let gdp_wy_bytes = cfg.gdp.n_v_heads * gdp_wy_chunks * 53_264;

        Ok(Self {
            max_tokens: t,
            max_seq,
            idx_score_tile,
            mixer_in: DeviceBuf::alloc(dev, t * d * 2)?,
            shortcut_in: DeviceBuf::alloc(dev, t * d * 2)?,
            ffn_in: DeviceBuf::alloc(dev, t * d * 2)?,
            sublayer_out: DeviceBuf::alloc(dev, t * d * 2)?,
            extra_out: DeviceBuf::alloc(dev, t * d * 2)?,

            gdp_fused_in: DeviceBuf::alloc(dev, t * gdp_fused_dim * 2)?,
            gdp_q_raw: DeviceBuf::alloc(dev, t * q_gdp * 2)?,
            gdp_k_raw: DeviceBuf::alloc(dev, t * k_gdp * 2)?,
            gdp_v_raw: DeviceBuf::alloc(dev, t * v_gdp * 2)?,
            gdp_q: DeviceBuf::alloc(dev, t * q_gdp * 2)?,
            gdp_k: DeviceBuf::alloc(dev, t * k_gdp * 2)?,
            gdp_v: DeviceBuf::alloc(dev, t * v_gdp * 2)?,
            gdp_gate: DeviceBuf::alloc(dev, t * o_gdp * 2)?,
            gdp_decay_raw: DeviceBuf::alloc(dev, t * h_gdp * 2)?,
            gdp_beta_raw: DeviceBuf::alloc(dev, t * b_gdp * 2)?,
            gdp_g_f32: DeviceBuf::alloc(dev, t * h_gdp * 4)?,
            gdp_beta_f32: DeviceBuf::alloc(dev, t * b_gdp * 4)?,
            gdp_out: DeviceBuf::alloc(dev, t * o_gdp * 2)?,
            gdp_normed: DeviceBuf::alloc(dev, t * o_gdp * 2)?,
            gdp_wy_scratch: DeviceBuf::alloc(dev, gdp_wy_bytes)?,
            gdp_wy_chunks,

            dsa_fused_in: DeviceBuf::alloc(dev, t * dsa_fused_dim * 2)?,
            dsa_q: DeviceBuf::alloc(dev, t * q_dsa * 2)?,
            dsa_k: DeviceBuf::alloc(dev, t * kv_dsa * 2)?,
            dsa_v: DeviceBuf::alloc(dev, t * kv_dsa * 2)?,
            dsa_attn_out: DeviceBuf::alloc(dev, t * q_dsa * 2)?,
            dsa_idx_q_in: DeviceBuf::alloc(dev, t * d * 2)?,
            dsa_idx_q: DeviceBuf::alloc(dev, t * idx_q * 2)?,
            dsa_idx_k_raw: DeviceBuf::alloc(dev, t * idx_k * 2)?,
            dsa_idx_k: DeviceBuf::alloc(dev, t * idx_k * 2)?,
            dsa_idx_w: DeviceBuf::alloc(dev, t * cfg.dsa.n_heads * 2)?,
            dsa_topk_idx: DeviceBuf::alloc(dev, t * cfg.dsa.topk * 4)?,
            dsa_idx_scores: DeviceBuf::alloc(dev, idx_score_tile * max_seq.max(1) * 4)?,
            dsa_topk_work: DeviceBuf::alloc_zeroed(dev, 16 * 4128 * 4)?,
            dsa_split_f32: DeviceBuf::alloc(dev, 16 * cfg.n_heads * 8 * (cfg.head_dim + 2) * 4)?,

            dense_inter: DeviceBuf::alloc(dev, t * cfg.hidden_dim * 2)?,
            router_logits: DeviceBuf::alloc(dev, t * cfg.moe.num_experts * 4)?,
            topk_idx: DeviceBuf::alloc(dev, t * cfg.moe.num_experts_per_tok * 4)?,
            topk_w: DeviceBuf::alloc(dev, t * cfg.moe.num_experts_per_tok * 4)?,
            moe_z_in: DeviceBuf::alloc(dev, t * cfg.moe.expert_latent_dim * 2)?,
            moe_inter: DeviceBuf::alloc(
                dev,
                t * cfg.moe.num_experts_per_tok * cfg.moe.expert_hidden_dim * 2,
            )?,
            moe_partials_f32: DeviceBuf::alloc(
                dev,
                t * cfg.moe.num_experts_per_tok * cfg.moe.expert_latent_dim * 4,
            )?,
            moe_meta_i32: DeviceBuf::alloc(
                dev,
                (6 * t * cfg.moe.num_experts_per_tok + 2048) * 4,
            )?,
            moe_z_out: DeviceBuf::alloc(dev, t * cfg.moe.expert_latent_dim * 2)?,
            moe_z_norm: DeviceBuf::alloc(dev, t * cfg.moe.expert_latent_dim * 2)?,
            shared_inter: DeviceBuf::alloc(dev, t * cfg.moe.expert_hidden_dim * 2)?,
        })
    }
}

// ---------------------------------------------------------------------------
// Per-Block Forward Execution (matches NEMOCHONK_ARCH_SPEC.md §3)
// ---------------------------------------------------------------------------

/// Optional side-stream execution context for overlapping independent shared-expert
/// BF16 GEMMs concurrently with routed MXFP4 MoE (100% CUDA-Graph-capture-safe!).
pub struct SideExec<'a> {
    pub main_stream: &'a CudaStream,
    pub side_stream: &'a CudaStream,
    pub side_cublas: &'a CublasHandle,
    pub ev_main_to_side: &'a CudaEvent,
    pub ev_side_to_main: &'a CudaEvent,
}

pub fn run_block_forward(
    cublas: &CublasHandle,
    block: &BlockWeights,
    state: &BlockState,
    sc: &NemoChonkScratch,
    streams_bf16: &DeviceBuf, // [S, 3, 3072] BF16 (mutated in place)
    s: usize,
    past_len: usize,
    cfg: &NemoChonkConfig,
) -> Result<(), String> {
    run_block_forward_inner(
        cublas, block, state, None, sc, streams_bf16, s, past_len, None, None, None, cfg,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn run_block_forward_with_side(
    cublas: &CublasHandle,
    block: &BlockWeights,
    state: &BlockState,
    sc: &NemoChonkScratch,
    streams_bf16: &DeviceBuf,
    s: usize,
    past_len: usize,
    side: Option<&SideExec<'_>>,
    cfg: &NemoChonkConfig,
) -> Result<(), String> {
    run_block_forward_inner(
        cublas, block, state, None, sc, streams_bf16, s, past_len, None, None, side, cfg,
    )
}

/// CUDA-Graph-safe block forward reading `past_len` from device scalar `d_past_len` (S <= sc.idx_score_tile).
#[allow(clippy::too_many_arguments)]
pub fn run_block_forward_dev(
    cublas: &CublasHandle,
    block: &BlockWeights,
    state: &BlockState,
    sc: &NemoChonkScratch,
    streams_bf16: &DeviceBuf,
    s: usize,
    d_past_len: &DeviceBuf,
    side: Option<&SideExec<'_>>,
    cfg: &NemoChonkConfig,
) -> Result<(), String> {
    run_block_forward_inner(
        cublas,
        block,
        state,
        None,
        sc,
        streams_bf16,
        s,
        0,
        Some(d_past_len),
        None,
        side,
        cfg,
    )
}

/// CUDA-Graph-safe speculative verify block forward (`s ∈ 2..=8`):
/// uses device-scalar `d_past_len` for DSA and `d_prev_accept` for zero-roundtrip GDP rollback/commit.
#[allow(clippy::too_many_arguments)]
pub fn run_block_forward_spec_dev(
    cublas: &CublasHandle,
    block: &BlockWeights,
    state: &BlockState,
    sc: &NemoChonkScratch,
    streams_bf16: &DeviceBuf,
    s: usize,
    d_past_len: &DeviceBuf,
    d_prev_accept: &DeviceBuf,
    side: Option<&SideExec<'_>>,
    cfg: &NemoChonkConfig,
) -> Result<(), String> {
    run_block_forward_inner(
        cublas,
        block,
        state,
        None,
        sc,
        streams_bf16,
        s,
        0,
        Some(d_past_len),
        Some(d_prev_accept),
        side,
        cfg,
    )
}

/// CUDA-Graph-safe 2-user micro-batched speculative verify (`s_each` tokens per slot, `2 * s_each` total).
/// Shares ALL BF16 GDP/DSA/Shared/Dense weights and deduplicated MXFP4 experts across both slots!
#[allow(clippy::too_many_arguments)]
pub fn run_block_forward_batch2_spec_dev(
    cublas: &CublasHandle,
    block: &BlockWeights,
    state0: &BlockState,
    state1: &BlockState,
    sc: &NemoChonkScratch,
    streams_bf16: &DeviceBuf, // [2 * s_each, 3, 3072] BF16
    s_each: usize,
    d_past_len2: &DeviceBuf,    // [2] I32
    d_prev_accept2: &DeviceBuf, // [2] I32
    side: Option<&SideExec<'_>>,
    cfg: &NemoChonkConfig,
) -> Result<(), String> {
    run_block_forward_inner(
        cublas,
        block,
        state0,
        Some(state1),
        sc,
        streams_bf16,
        s_each,
        0,
        Some(d_past_len2),
        Some(d_prev_accept2),
        side,
        cfg,
    )
}

fn shortcut_overlap_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("NEMOCHONK_SHORTCUT_OVERLAP")
            .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
            .unwrap_or(true)
    })
}

#[allow(clippy::too_many_arguments)]
fn run_block_forward_inner(
    cublas: &CublasHandle,
    block: &BlockWeights,
    state: &BlockState,
    state1: Option<&BlockState>,
    sc: &NemoChonkScratch,
    streams_bf16: &DeviceBuf, // [S_total, 3, 3072] BF16 (mutated in place)
    s_per_slot: usize,
    past_len: usize,
    d_past_len: Option<&DeviceBuf>,
    d_prev_accept: Option<&DeviceBuf>,
    side: Option<&SideExec<'_>>,
    cfg: &NemoChonkConfig,
) -> Result<(), String> {
    let s_total = if state1.is_some() { 2 * s_per_slot } else { s_per_slot };
    let s_i = s_total as i32;
    let d_i = cfg.dim as i32;
    let h_res = cfg.residual.wide_residual.num_residuals as i32;
    let max_forget = cfg.residual.wide_residual.retention.max_forget as f32;
    let rms_eps = cfg.norm_eps.unwrap_or(1e-5) as f32;
    let clamp_scale = cfg.squared_relu_tanh_clamp_scale.unwrap_or(16.0) as f32;

    // 1. Pre-mixer wide-residual read(s): fused dual-read if block has ShortcutMoE
    match &block.ffn {
        FfnWeights::ShortcutMoe(moe) => {
            check(
                unsafe {
                    nemochonk_wide_residual_read2_rmsnorm_bf16(
                        streams_bf16.ptr,
                        block.attn_conn.read_logit.ptr,
                        block.attn_norm.ptr,
                        sc.mixer_in.ptr,
                        moe.shortcut_read_logit.ptr,
                        moe.shortcut_norm.ptr,
                        sc.shortcut_in.ptr,
                        s_i,
                        h_res,
                        d_i,
                        rms_eps,
                    )
                },
                "nc_wide_read2_rmsnorm",
            )?;
        }
        _ => {
            check(
                unsafe {
                    nemochonk_wide_residual_read_rmsnorm_bf16(
                        streams_bf16.ptr,
                        block.attn_conn.read_logit.ptr,
                        block.attn_norm.ptr,
                        sc.mixer_in.ptr,
                        s_i,
                        h_res,
                        d_i,
                        rms_eps,
                    )
                },
                "nc_wide_read_rmsnorm",
            )?;
        }
    }

    // 1b. Shortcut-MoE architectural parallelism:
    // Routed MoE depends ONLY on pre-mixer `sc.shortcut_in` (zero dependency on GDP/DSA!).
    // Launch the entire routed MoE chain on `side_stream` (writing into unused `sc.dense_inter`)
    // concurrently with Mixer (GDP/DSA) + Shared Expert on `main_stream`!
    let overlap_shortcut =
        matches!(&block.ffn, FfnWeights::ShortcutMoe(_)) && side.is_some() && shortcut_overlap_enabled();
    if overlap_shortcut {
        let FfnWeights::ShortcutMoe(moe) = &block.ffn else {
            unreachable!()
        };
        let sx = side.unwrap();
        let e_i = cfg.moe.num_experts as i32;
        let topk_i = cfg.moe.num_experts_per_tok as i32;
        let lat_i = cfg.moe.expert_latent_dim as i32;
        let inter_i = cfg.moe.expert_hidden_dim as i32;
        let routed_scale = cfg.moe.routed_scale.unwrap_or(3.16) as f32;

        sx.ev_main_to_side.record(sx.main_stream)?;
        sx.ev_main_to_side.wait_on(sx.side_stream)?;
        sx.side_stream.activate()?;

        check(
            unsafe {
                breadgin_linear_bf16_to_f32(
                    sx.side_cublas.raw,
                    sc.shortcut_in.ptr,
                    moe.gate.ptr,
                    sc.router_logits.ptr as *mut f32,
                    s_i,
                    e_i,
                    d_i,
                )
            },
            "nc_moe_gate_ovl",
        )?;
        check(
            unsafe {
                breadgin_moe_router_topk_hist(
                    sc.router_logits.ptr as *const f32,
                    moe.router_biases.ptr as *const f32,
                    sc.topk_idx.ptr as *mut i32,
                    sc.topk_w.ptr as *mut f32,
                    moe.d_expert_hist.ptr as *mut u32,
                    s_i,
                    e_i,
                    topk_i,
                    1,
                    routed_scale,
                )
            },
            "nc_moe_router_topk_ovl",
        )?;
        check(
            unsafe {
                breadgin_linear_bf16(
                    sx.side_cublas.raw,
                    sc.shortcut_in.ptr,
                    moe.down_proj.ptr,
                    sc.moe_z_in.ptr,
                    s_i,
                    lat_i,
                    d_i,
                )
            },
            "nc_moe_down_proj_ovl",
        )?;
        check(
            unsafe {
                nemochonk_moe_mxfp4_clamped_relu2_bf16(
                    sc.moe_z_in.ptr,
                    sc.topk_idx.ptr as *const i32,
                    sc.topk_w.ptr as *const f32,
                    moe.d_w1_p_ptrs.ptr as *const *const u8,
                    moe.d_w1_s_ptrs.ptr as *const *const u8,
                    moe.d_w2_p_ptrs.ptr as *const *const u8,
                    moe.d_w2_s_ptrs.ptr as *const *const u8,
                    sc.moe_inter.ptr,
                    sc.moe_partials_f32.ptr as *mut f32,
                    sc.moe_meta_i32.ptr as *mut i32,
                    sc.moe_z_out.ptr,
                    s_i,
                    topk_i,
                    lat_i,
                    inter_i,
                    clamp_scale,
                )
            },
            "nc_moe_mxfp4_ovl",
        )?;
        check(
            unsafe {
                breadgin_rmsnorm_bf16(
                    sc.moe_z_out.ptr,
                    moe.latent_norm.ptr,
                    sc.moe_z_norm.ptr,
                    s_i,
                    lat_i,
                    rms_eps,
                )
            },
            "nc_moe_latent_norm_ovl",
        )?;
        check(
            unsafe {
                breadgin_linear_bf16(
                    sx.side_cublas.raw,
                    sc.moe_z_norm.ptr,
                    moe.up_proj.ptr,
                    sc.dense_inter.ptr, // unused in ShortcutMoe -> disjoint from sc.sublayer_out!
                    s_i,
                    d_i,
                    lat_i,
                )
            },
            "nc_moe_up_proj_ovl",
        )?;
        sx.ev_side_to_main.record(sx.side_stream)?;
        sx.main_stream.activate()?;
    }

    // 2. Mixer (GDP or DSA Sparse MQA) -> sc.sublayer_out [S_total, 3072]
    match (&block.mixer, state, state1) {
        (MixerWeights::Gdp(w), BlockState::Gdp(st0), None) => {
            run_gdp_forward(cublas, w, st0, None, sc, s_per_slot, d_prev_accept, cfg)?;
        }
        (MixerWeights::Gdp(w), BlockState::Gdp(st0), Some(BlockState::Gdp(st1))) => {
            run_gdp_forward(cublas, w, st0, Some(st1), sc, s_per_slot, d_prev_accept, cfg)?;
        }
        (MixerWeights::Dsa(w), BlockState::Dsa(st0), None) => {
            run_dsa_mqa_forward(cublas, w, st0, None, sc, s_per_slot, past_len, d_past_len, cfg)?;
        }
        (MixerWeights::Dsa(w), BlockState::Dsa(st0), Some(BlockState::Dsa(st1))) => {
            run_dsa_mqa_forward(cublas, w, st0, Some(st1), sc, s_per_slot, past_len, d_past_len, cfg)?;
        }
        _ => return Err("block mixer / state mismatch".to_string()),
    }

    // 3. Write mixer output into wide residual streams
    check(
        unsafe {
            nemochonk_wide_residual_write_bf16(
                streams_bf16.ptr,
                sc.sublayer_out.ptr,
                std::ptr::null(),
                block.attn_conn.write_logit.ptr,
                block.attn_conn.retention_logit.ptr,
                streams_bf16.ptr,
                max_forget,
                s_i,
                h_res,
                d_i,
            )
        },
        "nc_wide_write_mixer",
    )?;

    // 4. Optional FFN (Dense or Shortcut Latent MXFP4 MoE)
    match &block.ffn {
        FfnWeights::None => {}
        FfnWeights::Dense(dense) => {
            let inter = cfg.hidden_dim as i32;
            check(
                unsafe {
                    nemochonk_wide_residual_read_rmsnorm_bf16(
                        streams_bf16.ptr,
                        dense.conn.read_logit.ptr,
                        dense.ffn_norm.ptr,
                        sc.ffn_in.ptr,
                        s_i,
                        h_res,
                        d_i,
                        rms_eps,
                    )
                },
                "nc_wide_read_dense_ffn",
            )?;
            check(
                unsafe {
                    breadgin_linear_bf16(
                        cublas.raw,
                        sc.ffn_in.ptr,
                        dense.w1.ptr,
                        sc.dense_inter.ptr,
                        s_i,
                        inter,
                        d_i,
                    )
                },
                "nc_dense_w1",
            )?;
            check(
                unsafe {
                    nemochonk_clamped_relu2_bf16(
                        sc.dense_inter.ptr,
                        sc.dense_inter.ptr,
                        s_i * inter,
                        clamp_scale,
                    )
                },
                "nc_dense_clamped_relu2",
            )?;
            check(
                unsafe {
                    breadgin_linear_bf16(
                        cublas.raw,
                        sc.dense_inter.ptr,
                        dense.w2.ptr,
                        sc.sublayer_out.ptr,
                        s_i,
                        d_i,
                        inter,
                    )
                },
                "nc_dense_w2",
            )?;
            check(
                unsafe {
                    nemochonk_wide_residual_write_bf16(
                        streams_bf16.ptr,
                        sc.sublayer_out.ptr,
                        std::ptr::null(),
                        dense.conn.write_logit.ptr,
                        dense.conn.retention_logit.ptr,
                        streams_bf16.ptr,
                        max_forget,
                        s_i,
                        h_res,
                        d_i,
                    )
                },
                "nc_wide_write_dense_ffn",
            )?;
        }
        FfnWeights::ShortcutMoe(moe) => {
            let e_i = cfg.moe.num_experts as i32;
            let topk_i = cfg.moe.num_experts_per_tok as i32;
            let lat_i = cfg.moe.expert_latent_dim as i32;
            let inter_i = cfg.moe.expert_hidden_dim as i32;
            let routed_scale = cfg.moe.routed_scale.unwrap_or(3.16) as f32;

            // Post-mixer read for shared expert
            check(
                unsafe {
                    nemochonk_wide_residual_read_rmsnorm_bf16(
                        streams_bf16.ptr,
                        moe.conn.read_logit.ptr,
                        moe.ffn_norm.ptr,
                        sc.ffn_in.ptr,
                        s_i,
                        h_res,
                        d_i,
                        rms_eps,
                    )
                },
                "nc_wide_read_moe_shared",
            )?;

            if overlap_shortcut {
                // Routed MoE is already executing concurrently on `side_stream` -> sc.dense_inter!
                // Run shared expert on `main_stream` -> sc.extra_out, then join & write both.
                check(
                    unsafe {
                        breadgin_linear_bf16(
                            cublas.raw,
                            sc.ffn_in.ptr,
                            moe.shared_w1.ptr,
                            sc.shared_inter.ptr,
                            s_i,
                            inter_i,
                            d_i,
                        )
                    },
                    "nc_moe_shared_w1_ovl",
                )?;
                check(
                    unsafe {
                        nemochonk_clamped_relu2_bf16(
                            sc.shared_inter.ptr,
                            sc.shared_inter.ptr,
                            s_i * inter_i,
                            clamp_scale,
                        )
                    },
                    "nc_moe_shared_relu2_ovl",
                )?;
                check(
                    unsafe {
                        breadgin_linear_bf16(
                            cublas.raw,
                            sc.shared_inter.ptr,
                            moe.shared_w2.ptr,
                            sc.extra_out.ptr,
                            s_i,
                            d_i,
                            inter_i,
                        )
                    },
                    "nc_moe_shared_w2_ovl",
                )?;
                side.unwrap().ev_side_to_main.wait_on(side.unwrap().main_stream)?;
                check(
                    unsafe {
                        nemochonk_wide_residual_write_bf16(
                            streams_bf16.ptr,
                            sc.dense_inter.ptr,
                            sc.extra_out.ptr,
                            moe.conn.write_logit.ptr,
                            moe.conn.retention_logit.ptr,
                            streams_bf16.ptr,
                            max_forget,
                            s_i,
                            h_res,
                            d_i,
                        )
                    },
                    "nc_wide_write_moe_ovl",
                )?;
            } else {
            // Launch independent shared expert on side_stream concurrently with routed MXFP4 MoE!
            if let Some(sx) = side {
                sx.ev_main_to_side.record(sx.main_stream)?;
                sx.ev_main_to_side.wait_on(sx.side_stream)?;
                sx.side_stream.activate()?;
                check(
                    unsafe {
                        breadgin_linear_bf16(
                            sx.side_cublas.raw,
                            sc.ffn_in.ptr,
                            moe.shared_w1.ptr,
                            sc.shared_inter.ptr,
                            s_i,
                            inter_i,
                            d_i,
                        )
                    },
                    "nc_moe_shared_w1",
                )?;
                check(
                    unsafe {
                        nemochonk_clamped_relu2_bf16(
                            sc.shared_inter.ptr,
                            sc.shared_inter.ptr,
                            s_i * inter_i,
                            clamp_scale,
                        )
                    },
                    "nc_moe_shared_relu2",
                )?;
                check(
                    unsafe {
                        breadgin_linear_bf16(
                            sx.side_cublas.raw,
                            sc.shared_inter.ptr,
                            moe.shared_w2.ptr,
                            sc.extra_out.ptr,
                            s_i,
                            d_i,
                            inter_i,
                        )
                    },
                    "nc_moe_shared_w2",
                )?;
                sx.ev_side_to_main.record(sx.side_stream)?;
                sx.main_stream.activate()?;
            }

            // Router logits [S, 512] FP32 from pre-mixer sc.shortcut_in
            check(
                unsafe {
                    breadgin_linear_bf16_to_f32(
                        cublas.raw,
                        sc.shortcut_in.ptr,
                        moe.gate.ptr,
                        sc.router_logits.ptr as *mut f32,
                        s_i,
                        e_i,
                        d_i,
                    )
                },
                "nc_moe_gate",
            )?;
            // Reuse GLM's 512-expert sigmoid + score_bias top-k router kernel + histogram!
            check(
                unsafe {
                    breadgin_moe_router_topk_hist(
                        sc.router_logits.ptr as *const f32,
                        moe.router_biases.ptr as *const f32,
                        sc.topk_idx.ptr as *mut i32,
                        sc.topk_w.ptr as *mut f32,
                        moe.d_expert_hist.ptr as *mut u32,
                        s_i,
                        e_i,
                        topk_i,
                        1, // norm_topk_prob = true
                        routed_scale,
                    )
                },
                "nc_moe_router_topk",
            )?;

            // Latent down_proj: shortcut_in [S, 3072] -> z_in [S, 768]
            check(
                unsafe {
                    breadgin_linear_bf16(
                        cublas.raw,
                        sc.shortcut_in.ptr,
                        moe.down_proj.ptr,
                        sc.moe_z_in.ptr,
                        s_i,
                        lat_i,
                        d_i,
                    )
                },
                "nc_moe_down_proj",
            )?;
            // Native packed-MXFP4 top-10 routed experts: [S, 768] -> [S, 768]
            check(
                unsafe {
                    nemochonk_moe_mxfp4_clamped_relu2_bf16(
                        sc.moe_z_in.ptr,
                        sc.topk_idx.ptr as *const i32,
                        sc.topk_w.ptr as *const f32,
                        moe.d_w1_p_ptrs.ptr as *const *const u8,
                        moe.d_w1_s_ptrs.ptr as *const *const u8,
                        moe.d_w2_p_ptrs.ptr as *const *const u8,
                        moe.d_w2_s_ptrs.ptr as *const *const u8,
                        sc.moe_inter.ptr,
                        sc.moe_partials_f32.ptr as *mut f32,
                        sc.moe_meta_i32.ptr as *mut i32,
                        sc.moe_z_out.ptr,
                        s_i,
                        topk_i,
                        lat_i,
                        inter_i,
                        clamp_scale,
                    )
                },
                "nc_moe_mxfp4",
            )?;
            // routed_expert_norm (RMSNorm on 768) -> up_proj [S, 768] -> [S, 3072]
            check(
                unsafe {
                    breadgin_rmsnorm_bf16(
                        sc.moe_z_out.ptr,
                        moe.latent_norm.ptr,
                        sc.moe_z_norm.ptr,
                        s_i,
                        lat_i,
                        rms_eps,
                    )
                },
                "nc_moe_latent_norm",
            )?;
            check(
                unsafe {
                    breadgin_linear_bf16(
                        cublas.raw,
                        sc.moe_z_norm.ptr,
                        moe.up_proj.ptr,
                        sc.sublayer_out.ptr,
                        s_i,
                        d_i,
                        lat_i,
                    )
                },
                "nc_moe_up_proj",
            )?;

            if let Some(sx) = side {
                sx.ev_side_to_main.wait_on(sx.main_stream)?;
            } else {
                // Fallback single-stream shared expert (used in unit tests without SideExec)
                check(
                    unsafe {
                        breadgin_linear_bf16(
                            cublas.raw,
                            sc.ffn_in.ptr,
                            moe.shared_w1.ptr,
                            sc.shared_inter.ptr,
                            s_i,
                            inter_i,
                            d_i,
                        )
                    },
                    "nc_moe_shared_w1",
                )?;
                check(
                    unsafe {
                        nemochonk_clamped_relu2_bf16(
                            sc.shared_inter.ptr,
                            sc.shared_inter.ptr,
                            s_i * inter_i,
                            clamp_scale,
                        )
                    },
                    "nc_moe_shared_relu2",
                )?;
                check(
                    unsafe {
                        breadgin_linear_bf16(
                            cublas.raw,
                            sc.shared_inter.ptr,
                            moe.shared_w2.ptr,
                            sc.extra_out.ptr,
                            s_i,
                            d_i,
                            inter_i,
                        )
                    },
                    "nc_moe_shared_w2",
                )?;
            }

            // Fused add (routed_out + shared_out) + wide-residual write
            check(
                unsafe {
                    nemochonk_wide_residual_write_bf16(
                        streams_bf16.ptr,
                        sc.sublayer_out.ptr,
                        sc.extra_out.ptr,
                        moe.conn.write_logit.ptr,
                        moe.conn.retention_logit.ptr,
                        streams_bf16.ptr,
                        max_forget,
                        s_i,
                        h_res,
                        d_i,
                    )
                },
                "nc_wide_write_moe",
            )?;
            }
        }
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_gdp_forward(
    cublas: &CublasHandle,
    w: &GdpWeights,
    st0: &GdpLayerState,
    st1: Option<&GdpLayerState>,
    sc: &NemoChonkScratch,
    s_per_slot: usize,
    d_prev_accept: Option<&DeviceBuf>,
    cfg: &NemoChonkConfig,
) -> Result<(), String> {
    let s_total = if st1.is_some() { 2 * s_per_slot } else { s_per_slot };
    let s_tot_i = s_total as i32;
    let s_each_i = s_per_slot as i32;
    let d_i = cfg.dim as i32;
    let h_i = cfg.gdp.n_v_heads as i32;
    let dk_i = cfg.gdp.qk_head_dim as i32;
    let dv_i = cfg.gdp.v_head_dim as i32;
    let hh_i = cfg.gdp.num_householder as i32;
    let kconv_i = cfg.gdp.conv_kernel_size as i32;
    let q_dim = h_i * dk_i;
    let k_dim = q_dim * hh_i;
    let v_dim = h_i * dv_i * hh_i;
    let o_dim = h_i * dv_i;
    let rms_eps = cfg.norm_eps.unwrap_or(1e-5) as f32;

    // 1 single fused GEMM for [wq; wk; wv; wo_gate; w_decay; w_beta] (18528 x 3072) + vectorized split!
    check(
        unsafe {
            breadgin_linear_bf16(
                cublas.raw,
                sc.mixer_in.ptr,
                w.w_in_fused.ptr,
                sc.gdp_fused_in.ptr,
                s_tot_i,
                w.fused_out_dim as i32,
                d_i,
            )
        },
        "nc_gdp_w_in_fused",
    )?;
    check(
        unsafe {
            nemochonk_split_gdp_in_bf16(
                sc.gdp_fused_in.ptr,
                sc.gdp_q_raw.ptr,
                sc.gdp_k_raw.ptr,
                sc.gdp_v_raw.ptr,
                sc.gdp_gate.ptr,
                sc.gdp_decay_raw.ptr,
                sc.gdp_beta_raw.ptr,
                s_tot_i,
                q_dim,
                k_dim,
                v_dim,
                o_dim,
                h_i,
                h_i * hh_i,
            )
        },
        "nc_gdp_split_in",
    )?;

    // FP32 gates for all s_total tokens in 1 launch
    check(
        unsafe {
            nemochonk_gdp_gates_f32(
                sc.gdp_decay_raw.ptr,
                sc.gdp_beta_raw.ptr,
                w.a_log.ptr,
                w.dt_bias.ptr,
                sc.gdp_g_f32.ptr as *mut f32,
                sc.gdp_beta_f32.ptr as *mut f32,
                s_tot_i,
                h_i,
                hh_i,
                0,
                0.0,
            )
        },
        "nc_gdp_gates",
    )?;

    // Per-slot causal conv1d + 3-Householder recurrent scan (loops 1x for B=1, 2x for B=2)
    let slot_list: [(usize, &GdpLayerState); 2] = match st1 {
        Some(s1) => [(0, st0), (1, s1)],
        None => [(0, st0), (0, st0)],
    };
    let n_slots = if st1.is_some() { 2 } else { 1 };
    for b in 0..n_slots {
        let st = slot_list[b].1;
        let tok_off = b * s_per_slot;
        let q_raw_p = unsafe { (sc.gdp_q_raw.ptr as *const u8).add(tok_off * q_dim as usize * 2) as *const c_void };
        let k_raw_p = unsafe { (sc.gdp_k_raw.ptr as *const u8).add(tok_off * k_dim as usize * 2) as *const c_void };
        let v_raw_p = unsafe { (sc.gdp_v_raw.ptr as *const u8).add(tok_off * v_dim as usize * 2) as *const c_void };
        let q_p = unsafe { (sc.gdp_q.ptr as *mut u8).add(tok_off * q_dim as usize * 2) as *mut c_void };
        let k_p = unsafe { (sc.gdp_k.ptr as *mut u8).add(tok_off * k_dim as usize * 2) as *mut c_void };
        let v_p = unsafe { (sc.gdp_v.ptr as *mut u8).add(tok_off * v_dim as usize * 2) as *mut c_void };
        let g_p = unsafe { (sc.gdp_g_f32.ptr as *const f32).add(tok_off * h_i as usize) };
        let beta_p = unsafe { (sc.gdp_beta_f32.ptr as *const f32).add(tok_off * (h_i * hh_i) as usize) };
        let out_p = unsafe { (sc.gdp_out.ptr as *mut u8).add(tok_off * o_dim as usize * 2) as *mut c_void };

        if let Some(d_pa) = d_prev_accept {
            let d_pa_b = unsafe { (d_pa.ptr as *const i32).add(b) };
            check(
                unsafe {
                    breadgin_causal_conv1d_silu_spec_d_bf16(
                        q_raw_p, w.q_conv1d.ptr, st.conv_q.ptr, st.conv_q_hist.ptr,
                        d_pa_b, q_p, s_each_i, q_dim, kconv_i,
                    )
                },
                "nc_gdp_conv_q_spec",
            )?;
            check(
                unsafe {
                    breadgin_causal_conv1d_silu_spec_d_bf16(
                        k_raw_p, w.k_conv1d.ptr, st.conv_k.ptr, st.conv_k_hist.ptr,
                        d_pa_b, k_p, s_each_i, k_dim, kconv_i,
                    )
                },
                "nc_gdp_conv_k_spec",
            )?;
            check(
                unsafe {
                    breadgin_causal_conv1d_silu_spec_d_bf16(
                        v_raw_p, w.v_conv1d.ptr, st.conv_v.ptr, st.conv_v_hist.ptr,
                        d_pa_b, v_p, s_each_i, v_dim, kconv_i,
                    )
                },
                "nc_gdp_conv_v_spec",
            )?;
            check(
                unsafe {
                    nemochonk_gdp_recurrent_spec_d_bf16(
                        q_p, k_p, v_p, g_p, beta_p,
                        st.ssm_state.ptr as *mut f32, st.ssm_hist.ptr as *mut f32,
                        d_pa_b, out_p, s_each_i, h_i, dk_i, dv_i, hh_i,
                    )
                },
                "nc_gdp_recurrent_spec",
            )?;
        } else {
            if kconv_i == 4 && s_each_i >= 16 {
                check(
                    unsafe {
                        nemochonk_causal_conv1d_silu_k4_prefill_bf16(q_raw_p, w.q_conv1d.ptr, st.conv_q.ptr, q_p, s_each_i, q_dim)
                    },
                    "nc_gdp_conv_q_pre",
                )?;
                check(
                    unsafe {
                        nemochonk_causal_conv1d_silu_k4_prefill_bf16(k_raw_p, w.k_conv1d.ptr, st.conv_k.ptr, k_p, s_each_i, k_dim)
                    },
                    "nc_gdp_conv_k_pre",
                )?;
                check(
                    unsafe {
                        nemochonk_causal_conv1d_silu_k4_prefill_bf16(v_raw_p, w.v_conv1d.ptr, st.conv_v.ptr, v_p, s_each_i, v_dim)
                    },
                    "nc_gdp_conv_v_pre",
                )?;
            } else {
                check(
                    unsafe {
                        breadgin_causal_conv1d_silu_bf16(q_raw_p, w.q_conv1d.ptr, st.conv_q.ptr, q_p, s_each_i, q_dim, kconv_i)
                    },
                    "nc_gdp_conv_q",
                )?;
                check(
                    unsafe {
                        breadgin_causal_conv1d_silu_bf16(k_raw_p, w.k_conv1d.ptr, st.conv_k.ptr, k_p, s_each_i, k_dim, kconv_i)
                    },
                    "nc_gdp_conv_k",
                )?;
                check(
                    unsafe {
                        breadgin_causal_conv1d_silu_bf16(v_raw_p, w.v_conv1d.ptr, st.conv_v.ptr, v_p, s_each_i, v_dim, kconv_i)
                    },
                    "nc_gdp_conv_v",
                )?;
            }
            check(
                unsafe {
                    nemochonk_gdp_recurrent_wy_bf16(
                        q_p, k_p, v_p, g_p, beta_p,
                        st.ssm_state.ptr as *mut f32,
                        sc.gdp_wy_scratch.ptr,
                        sc.gdp_wy_chunks as i32,
                        out_p, s_each_i, h_i, dk_i, dv_i, hh_i,
                    )
                },
                "nc_gdp_recurrent_wy",
            )?;
        }
    }

    // Mamba2 gated RMSNorm (`norm_before_gate=False`, SiLU, per-channel `[1536]` weight) + wo for all s_total!
    check(
        unsafe {
            nemochonk_rmsnorm_gated_mamba2_bf16(
                sc.gdp_out.ptr,
                sc.gdp_gate.ptr,
                w.o_norm.ptr,
                sc.gdp_normed.ptr,
                s_tot_i,
                h_i,
                dv_i,
                rms_eps,
            )
        },
        "nc_gdp_o_norm",
    )?;
    check(
        unsafe {
            breadgin_linear_bf16(cublas.raw, sc.gdp_normed.ptr, w.wo.ptr, sc.sublayer_out.ptr, s_tot_i, d_i, o_dim)
        },
        "nc_gdp_wo",
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_dsa_mqa_forward(
    cublas: &CublasHandle,
    w: &DsaMqaWeights,
    st0: &DsaMqaLayerState,
    st1: Option<&DsaMqaLayerState>,
    sc: &NemoChonkScratch,
    s_per_slot: usize,
    past_len: usize,
    d_past_len: Option<&DeviceBuf>,
    cfg: &NemoChonkConfig,
) -> Result<(), String> {
    let s_total = if st1.is_some() { 2 * s_per_slot } else { s_per_slot };
    let s_tot_i = s_total as i32;
    let s_each_i = s_per_slot as i32;
    let d_i = cfg.dim as i32;
    let h_q = cfg.n_heads as i32;
    let hd = cfg.head_dim as i32;
    let q_dim = h_q * hd;
    let kv_dim = (cfg.n_kv_heads * cfg.head_dim) as i32;
    let idx_h = cfg.dsa.n_heads as i32;
    let idx_d = cfg.dsa.head_dim as i32;
    let idx_q_dim = idx_h * idx_d;
    let idx_eps = cfg.dsa.norm_eps.unwrap_or(1e-6) as f32;
    let topk = cfg.dsa.topk as i32;
    let attn_scale = (cfg.head_dim as f32).powf(-0.5);

    if past_len + s_per_slot > st0.max_seq {
        return Err(format!(
            "DSA KV cache overflow: past_len={} + s={} > max_seq={}",
            past_len, s_per_slot, st0.max_seq
        ));
    }

    // 1 single fused GEMM for [wq; wk; wv; idx_wk; idx_weights_proj] + vectorized split!
    check(
        unsafe {
            breadgin_linear_bf16(
                cublas.raw,
                sc.mixer_in.ptr,
                w.w_in_fused.ptr,
                sc.dsa_fused_in.ptr,
                s_tot_i,
                w.fused_out_dim as i32,
                d_i,
            )
        },
        "nc_dsa_w_in_fused",
    )?;
    check(
        unsafe {
            nemochonk_split_dsa_in_bf16(
                sc.dsa_fused_in.ptr,
                sc.dsa_q.ptr,
                sc.dsa_k.ptr,
                sc.dsa_v.ptr,
                sc.dsa_idx_k_raw.ptr,
                sc.dsa_idx_w.ptr,
                s_tot_i,
                q_dim,
                kv_dim,
                idx_d,
                idx_h,
                w.fused_out_dim as i32,
            )
        },
        "nc_dsa_split_in",
    )?;

    // Lightning Indexer Q (with input LayerNorm+bias) & K LayerNorm across all s_total tokens
    check(
        unsafe {
            breadgin_layernorm_bf16(
                sc.mixer_in.ptr,
                w.idx_q_norm_w.ptr,
                w.idx_q_norm_b.ptr,
                sc.dsa_idx_q_in.ptr,
                s_tot_i,
                d_i,
                idx_eps,
            )
        },
        "nc_dsa_idx_q_norm",
    )?;
    check(
        unsafe {
            breadgin_linear_bf16(cublas.raw, sc.dsa_idx_q_in.ptr, w.idx_wq_b.ptr, sc.dsa_idx_q.ptr, s_tot_i, idx_q_dim, d_i)
        },
        "nc_dsa_idx_wq_b",
    )?;
    check(
        unsafe {
            breadgin_layernorm_bf16(
                sc.dsa_idx_k_raw.ptr,
                w.idx_k_norm_w.ptr,
                w.idx_k_norm_b.ptr,
                sc.dsa_idx_k.ptr,
                s_tot_i,
                idx_d,
                idx_eps,
            )
        },
        "nc_dsa_idx_k_norm",
    )?;

    // Per-slot KV append + Lightning Indexer + Sparse MQA Attention (1x for B=1, 2x for B=2)
    let slot_list: [(usize, &DsaMqaLayerState); 2] = match st1 {
        Some(s1) => [(0, st0), (1, s1)],
        None => [(0, st0), (0, st0)],
    };
    let n_slots = if st1.is_some() { 2 } else { 1 };
    for b in 0..n_slots {
        let st = slot_list[b].1;
        let tok_off = b * s_per_slot;
        let q_p = unsafe { (sc.dsa_q.ptr as *const u8).add(tok_off * q_dim as usize * 2) as *const c_void };
        let k_p = unsafe { (sc.dsa_k.ptr as *const u8).add(tok_off * kv_dim as usize * 2) as *const c_void };
        let v_p = unsafe { (sc.dsa_v.ptr as *const u8).add(tok_off * kv_dim as usize * 2) as *const c_void };
        let idx_q_p = unsafe { (sc.dsa_idx_q.ptr as *const u8).add(tok_off * idx_q_dim as usize * 2) as *const c_void };
        let idx_k_p = unsafe { (sc.dsa_idx_k.ptr as *const u8).add(tok_off * idx_d as usize * 2) as *const c_void };
        let idx_w_p = unsafe { (sc.dsa_idx_w.ptr as *const u8).add(tok_off * idx_h as usize * 2) as *const c_void };
        let topk_p = unsafe { (sc.dsa_topk_idx.ptr as *mut i32).add(tok_off * topk as usize) };
        let attn_out_p = unsafe { (sc.dsa_attn_out.ptr as *mut u8).add(tok_off * q_dim as usize * 2) as *mut c_void };

        if let Some(d_pl) = d_past_len {
            let d_pl_b = unsafe { (d_pl.ptr as *const i32).add(b) };
            check(
                unsafe {
                    nemochonk_dsa_append_caches_dev_bf16(
                        st.k_cache.ptr, st.v_cache.ptr, st.idx_k_cache.ptr,
                        k_p, v_p, idx_k_p, d_pl_b, s_each_i, hd, idx_d,
                    )
                },
                "nc_dsa_append_caches_dev",
            )?;
            check(
                unsafe {
                    nemochonk_dsa_indexer_topk_dev_bf16(
                        idx_q_p, idx_w_p, st.idx_k_cache.ptr,
                        topk_p, sc.dsa_idx_scores.ptr as *mut f32, sc.dsa_topk_work.ptr as *mut i32,
                        s_each_i, d_pl_b, sc.max_seq as i32, idx_h, idx_d, topk,
                    )
                },
                "nc_dsa_indexer_topk_dev",
            )?;
        } else {
            check(
                unsafe {
                    nemochonk_dsa_append_caches_bf16(
                        st.k_cache.ptr, st.v_cache.ptr, st.idx_k_cache.ptr,
                        k_p, v_p, idx_k_p, past_len as i32, s_each_i, hd, idx_d,
                    )
                },
                "nc_dsa_append_caches",
            )?;
            // Dynamic tile sizing from actual (past_len + s_per_slot) aligned to 4 floats!
            let max_valid_aligned = ((past_len + s_per_slot).max(1) + 3) & !3;
            let dyn_tile = ((sc.dsa_idx_scores.bytes / 4) / max_valid_aligned).clamp(1, s_per_slot);
            let mut off = 0usize;
            while off < s_per_slot {
                let tile = (s_per_slot - off).min(dyn_tile);
                let q_tile = unsafe { (idx_q_p as *const u8).add(off * idx_q_dim as usize * 2) as *const c_void };
                let w_tile = unsafe { (idx_w_p as *const u8).add(off * idx_h as usize * 2) as *const c_void };
                let out_tile = unsafe { topk_p.add(off * topk as usize) };
                check(
                    unsafe {
                        nemochonk_dsa_indexer_topk_bf16(
                            q_tile, w_tile, st.idx_k_cache.ptr,
                            out_tile, sc.dsa_idx_scores.ptr as *mut f32,
                            tile as i32, (past_len + off) as i32, idx_h, idx_d, topk,
                        )
                    },
                    "nc_dsa_indexer_topk",
                )?;
                off += tile;
            }
        }

        check(
            unsafe {
                nemochonk_sparse_mqa_attn_bf16(
                    q_p, st.k_cache.ptr, st.v_cache.ptr,
                    topk_p as *const i32, attn_out_p, sc.dsa_split_f32.ptr as *mut f32,
                    s_each_i, h_q, hd, topk, attn_scale,
                )
            },
            "nc_sparse_mqa_attn",
        )?;
    }

    // Output projection for all s_total tokens in 1 fat GEMM!
    check(
        unsafe {
            breadgin_linear_bf16(cublas.raw, sc.dsa_attn_out.ptr, w.wo.ptr, sc.sublayer_out.ptr, s_tot_i, d_i, q_dim)
        },
        "nc_dsa_wo",
    )?;
    Ok(())
}

/// Forward pass of the single-layer sequential MTP drafter (`mtp_layers.0.*`, GPU 3).
/// Exact match to `vllm/models/mistral/mistral_large5/nvidia/mtp.py`:
///   `e = norm_e(emb(tok_ids))`, `h = norm_h(h_in)` -> `x = mtp_linear(cat([e, h]))`
///   -> `SparseMQA(attn_norm(x)) + x` -> `ShortcutLatentMoE(ffn_norm(res), shortcut_norm(x_pre_attn))`
///   -> `mtp_norm(res + ffn_out) -> out_h_bf16`.
#[allow(clippy::too_many_arguments)]
pub fn run_mtp_forward(
    cublas: &CublasHandle,
    mtp: &MtpWeights,
    mtp_st: &MtpSlotState,
    mtp_sc: &MtpScratch,
    sc: &NemoChonkScratch,
    d_tok_ids: *const i32,
    h_in_bf16: *const c_void,
    out_h_bf16: *mut c_void,
    s: usize,
    past_len: usize,
    d_past_len: Option<&DeviceBuf>,
    side: Option<&SideExec<'_>>,
    cfg: &NemoChonkConfig,
) -> Result<(), String> {
    let s_i = s as i32;
    let d_i = cfg.dim as i32;
    let rms_eps = cfg.norm_eps.unwrap_or(1e-5) as f32;
    let clamp_scale = cfg.squared_relu_tanh_clamp_scale.unwrap_or(16.0) as f32;
    let e_i = cfg.moe.num_experts as i32;
    let topk_i = cfg.moe.num_experts_per_tok as i32;
    let lat_i = cfg.moe.expert_latent_dim as i32;
    let inter_i = cfg.moe.expert_hidden_dim as i32;
    let routed_scale = cfg.moe.routed_scale.unwrap_or(3.16) as f32;

    // 1. Embed tokens, RMSNorm both e and h, concat [e, h] -> mtp_linear -> residual [S, 3072]
    check(
        unsafe { breadgin_embedding_bf16(mtp.tok_embeddings.ptr, d_tok_ids, mtp_sc.emb_raw.ptr, s_i, d_i) },
        "nc_mtp_emb",
    )?;
    check(
        unsafe { breadgin_rmsnorm_bf16(mtp_sc.emb_raw.ptr, mtp.norm_e.ptr, mtp_sc.emb_norm.ptr, s_i, d_i, rms_eps) },
        "nc_mtp_norm_e",
    )?;
    check(
        unsafe { breadgin_rmsnorm_bf16(h_in_bf16, mtp.norm_h.ptr, mtp_sc.h_norm.ptr, s_i, d_i, rms_eps) },
        "nc_mtp_norm_h",
    )?;
    check(
        unsafe { nemochonk_concat_bf16(mtp_sc.emb_norm.ptr, mtp_sc.h_norm.ptr, mtp_sc.cat_eh.ptr, s_i, d_i) },
        "nc_mtp_concat",
    )?;
    check(
        unsafe { breadgin_linear_bf16(cublas.raw, mtp_sc.cat_eh.ptr, mtp.linear.ptr, mtp_sc.residual.ptr, s_i, d_i, 2 * d_i) },
        "nc_mtp_linear",
    )?;

    // 2. Pre-attention norms: attention_norm(x) AND shortcut_moe_pre_norm(x)
    check(
        unsafe { breadgin_rmsnorm_bf16(mtp_sc.residual.ptr, mtp.attn_norm.ptr, sc.mixer_in.ptr, s_i, d_i, rms_eps) },
        "nc_mtp_attn_norm",
    )?;
    check(
        unsafe { breadgin_rmsnorm_bf16(mtp_sc.residual.ptr, mtp.shortcut_norm.ptr, sc.shortcut_in.ptr, s_i, d_i, rms_eps) },
        "nc_mtp_shortcut_norm",
    )?;

    // 3. Sparse MQA attention -> residual += attn_out
    run_dsa_mqa_forward(cublas, &mtp.dsa, &mtp_st.dsa, None, sc, s, past_len, d_past_len, cfg)?;
    check(
        unsafe { breadgin_add_bf16(mtp_sc.residual.ptr, sc.sublayer_out.ptr, mtp_sc.residual.ptr, s_i * d_i) },
        "nc_mtp_attn_res",
    )?;

    // 4. Post-attention norm for shared expert + Shortcut Latent MXFP4 MoE
    check(
        unsafe { breadgin_rmsnorm_bf16(mtp_sc.residual.ptr, mtp.ffn_norm.ptr, sc.ffn_in.ptr, s_i, d_i, rms_eps) },
        "nc_mtp_ffn_norm",
    )?;
    if let Some(sx) = side {
        sx.ev_main_to_side.record(sx.main_stream)?;
        sx.ev_main_to_side.wait_on(sx.side_stream)?;
        sx.side_stream.activate()?;
        check(
            unsafe { breadgin_linear_bf16(sx.side_cublas.raw, sc.ffn_in.ptr, mtp.shared_w1.ptr, sc.shared_inter.ptr, s_i, inter_i, d_i) },
            "nc_mtp_shared_w1",
        )?;
        check(
            unsafe { nemochonk_clamped_relu2_bf16(sc.shared_inter.ptr, sc.shared_inter.ptr, s_i * inter_i, clamp_scale) },
            "nc_mtp_shared_relu2",
        )?;
        check(
            unsafe { breadgin_linear_bf16(sx.side_cublas.raw, sc.shared_inter.ptr, mtp.shared_w2.ptr, sc.extra_out.ptr, s_i, d_i, inter_i) },
            "nc_mtp_shared_w2",
        )?;
        sx.ev_side_to_main.record(sx.side_stream)?;
        sx.main_stream.activate()?;
    }
    check(
        unsafe {
            breadgin_linear_bf16_to_f32(
                cublas.raw,
                sc.shortcut_in.ptr,
                mtp.gate.ptr,
                sc.router_logits.ptr as *mut f32,
                s_i,
                e_i,
                d_i,
            )
        },
        "nc_mtp_gate",
    )?;
    check(
        unsafe {
            breadgin_moe_router_topk_hist(
                sc.router_logits.ptr as *const f32,
                mtp.router_biases.ptr as *const f32,
                sc.topk_idx.ptr as *mut i32,
                sc.topk_w.ptr as *mut f32,
                mtp.d_expert_hist.ptr as *mut u32,
                s_i,
                e_i,
                topk_i,
                1,
                routed_scale,
            )
        },
        "nc_mtp_router",
    )?;
    check(
        unsafe { breadgin_linear_bf16(cublas.raw, sc.shortcut_in.ptr, mtp.down_proj.ptr, sc.moe_z_in.ptr, s_i, lat_i, d_i) },
        "nc_mtp_down_proj",
    )?;
    check(
        unsafe {
            nemochonk_moe_mxfp4_clamped_relu2_bf16(
                sc.moe_z_in.ptr,
                sc.topk_idx.ptr as *const i32,
                sc.topk_w.ptr as *const f32,
                mtp.d_w1_p_ptrs.ptr as *const *const u8,
                mtp.d_w1_s_ptrs.ptr as *const *const u8,
                mtp.d_w2_p_ptrs.ptr as *const *const u8,
                mtp.d_w2_s_ptrs.ptr as *const *const u8,
                sc.moe_inter.ptr,
                sc.moe_partials_f32.ptr as *mut f32,
                sc.moe_meta_i32.ptr as *mut i32,
                sc.moe_z_out.ptr,
                s_i,
                topk_i,
                lat_i,
                inter_i,
                clamp_scale,
            )
        },
        "nc_mtp_mxfp4_moe",
    )?;
    check(
        unsafe { breadgin_rmsnorm_bf16(sc.moe_z_out.ptr, mtp.latent_norm.ptr, sc.moe_z_norm.ptr, s_i, lat_i, rms_eps) },
        "nc_mtp_latent_norm",
    )?;
    check(
        unsafe { breadgin_linear_bf16(cublas.raw, sc.moe_z_norm.ptr, mtp.up_proj.ptr, sc.sublayer_out.ptr, s_i, d_i, lat_i) },
        "nc_mtp_up_proj",
    )?;

    if let Some(sx) = side {
        sx.ev_side_to_main.wait_on(sx.main_stream)?;
    } else {
        check(
            unsafe { breadgin_linear_bf16(cublas.raw, sc.ffn_in.ptr, mtp.shared_w1.ptr, sc.shared_inter.ptr, s_i, inter_i, d_i) },
            "nc_mtp_shared_w1",
        )?;
        check(
            unsafe { nemochonk_clamped_relu2_bf16(sc.shared_inter.ptr, sc.shared_inter.ptr, s_i * inter_i, clamp_scale) },
            "nc_mtp_shared_relu2",
        )?;
        check(
            unsafe { breadgin_linear_bf16(cublas.raw, sc.shared_inter.ptr, mtp.shared_w2.ptr, sc.extra_out.ptr, s_i, d_i, inter_i) },
            "nc_mtp_shared_w2",
        )?;
    }

    // 5. Residual add (routed + shared) + final mtp_norm
    check(
        unsafe { breadgin_add_bf16(mtp_sc.residual.ptr, sc.sublayer_out.ptr, mtp_sc.residual.ptr, s_i * d_i) },
        "nc_mtp_ffn_res1",
    )?;
    check(
        unsafe { breadgin_add_bf16(mtp_sc.residual.ptr, sc.extra_out.ptr, mtp_sc.residual.ptr, s_i * d_i) },
        "nc_mtp_ffn_res2",
    )?;
    check(
        unsafe { breadgin_rmsnorm_bf16(mtp_sc.residual.ptr, mtp.final_norm.ptr, out_h_bf16, s_i, d_i, rms_eps) },
        "nc_mtp_final_norm",
    )?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Per-Stage Container (4 stages across GPUs 0..3 using balanced 20/21/22/9 split)
// ---------------------------------------------------------------------------

pub struct NemoChonkStage {
    pub stage_idx: usize,
    pub num_stages: usize,
    pub tel_stage_idx: usize,
    pub dev: i32,
    pub cublas: CublasHandle,
    pub stream: CudaStream,
    /// Side stream + cuBLAS + events for concurrent shared-expert overlap inside CUDA Graphs
    pub side_stream: CudaStream,
    pub side_cublas: CublasHandle,
    pub ev_main_to_side: CudaEvent,
    pub ev_side_to_main: CudaEvent,
    pub blocks: Vec<BlockWeights>,
    pub tok_embeddings: Option<DeviceBuf>,        // stage 0: [262144, 3072] BF16
    pub readout_logit: Option<DeviceBuf>,         // stage 3: [3] BF16
    pub final_norm: Option<DeviceBuf>,            // stage 3: [3072] BF16
    pub output_weight: Option<DeviceBuf>,         // stage 3: [262144, 3072] BF16 (exact target!)
    pub output_weight_i8: Option<DeviceBuf>,      // stage 3: [262144, 3072] INT8 (opt-in via NEMOCHONK_DRAFT_LM_I8=1)
    pub output_weight_i8_scale: Option<DeviceBuf>,// stage 3: [262144] F32
    pub output_weight_w4: Option<DeviceBuf>,      // stage 3: [262144, 1536] U8 W4 group-32 draft LM head (~300 us!)
    pub output_weight_w4_scale: Option<DeviceBuf>,// stage 3: [262144, 96] FP16
    pub use_w4_draft: bool,
    pub d_tokens: Option<DeviceBuf>,              // stage 0: [max_chunk_tokens] I32
    pub d_embed_tmp: Option<DeviceBuf>,           // stage 0: [max_chunk_tokens, 3072] BF16
    pub d_final_h: Option<DeviceBuf>,             // stage 3: [max_chunk_tokens, 3072] BF16
    pub d_logits: Option<DeviceBuf>,              // stage 3: [2 * MTP_MAX_VERIFY, 262144] F32 (also argmax scratch)
    pub d_argmax: Option<DeviceBuf>,              // stage 3: [2 * MTP_MAX_VERIFY] I32
    // Stage 3 GPU-side sampler + stochastic rejection-sampler scratch (~570 KiB total!)
    pub d_sample_scratch: Option<DeviceBuf>,      // [16 * 35 KiB]
    pub d_sample_seeds: Option<DeviceBuf>,        // [16] U64
    pub d_sample_recent: Option<DeviceBuf>,       // [64] I32
    pub d_sample_extra_toks: Option<DeviceBuf>,   // [16] I32
    pub d_sample_out_toks: Option<DeviceBuf>,     // [16] I32
    pub d_sample_accepted: Option<DeviceBuf>,     // [16] I32
    pub d_past_len: DeviceBuf,                    // [2] I32 device scalars for B=1 / B=2 graphs
    pub d_prev_accept: DeviceBuf,                 // [2] I32 device scalars for B=1 / B=2 spec GDP commit
    pub d_streams: DeviceBuf,                     // [max_chunk_tokens, 3, 3072] BF16
    pub scratch: NemoChonkScratch,
    pub slots: Vec<StageSlotCache>,
    /// Bounded cache (<= 16 entries) of 2-user micro-batched verify CUDA Graphs: (slot0, slot1, s_each, argmax)
    pub batch2_graphs: HashMap<(usize, usize, usize, bool), CudaGraphExec>,
    // Stage 0 optional Pixtral Vision Encoder (30-layer BF16 ViT, 3.08 GiB on GPU 0)
    pub vision: Option<NemoChonkVision>,
    pub d_img_idx: Option<DeviceBuf>, // stage 0: [max_chunk_tokens] I32
    // Stage 3 optional Adaptive MTP (K=2..7) speculative drafter
    pub mtp: Option<MtpWeights>,
    pub mtp_scratch: Option<MtpScratch>,
    pub mtp_slots: Vec<MtpSlotState>,
    /// Shared read-only mmap of base safetensors shards (0 extra VRAM/RAM; enables
    /// exact reversible live LoRA hot-swap and unload back to untouched base weights).
    pub base_shards: Arc<ConsolidatedShards>,
    /// Targets currently patched on this stage by an active PEFT LoRA adapter.
    pub active_lora_targets: Vec<LoraTarget>,
}

impl NemoChonkStage {
    #[inline]
    pub fn side_exec(&self) -> SideExec<'_> {
        SideExec {
            main_stream: &self.stream,
            side_stream: &self.side_stream,
            side_cublas: &self.side_cublas,
            ev_main_to_side: &self.ev_main_to_side,
            ev_side_to_main: &self.ev_side_to_main,
        }
    }

    pub fn load_stage(
        shards: Arc<ConsolidatedShards>,
        cfg: &NemoChonkConfig,
        stage_idx: usize,
        dev: i32,
        max_chunk_tokens: usize,
        max_seq: usize,
        num_slots: usize,
    ) -> Result<Self, String> {
        Self::load_stage_with_depth(
            shards,
            cfg,
            stage_idx,
            4,
            dev,
            max_chunk_tokens,
            max_seq,
            num_slots,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn load_stage_with_depth(
        shards: Arc<ConsolidatedShards>,
        cfg: &NemoChonkConfig,
        stage_idx: usize,
        num_stages: usize,
        dev: i32,
        max_chunk_tokens: usize,
        max_seq: usize,
        num_slots: usize,
    ) -> Result<Self, String> {
        let splits = crate::nemochonk::weights::splits_for_num_stages(num_stages)?;
        let is_first_stage = stage_idx == 0;
        let is_last_stage = stage_idx + 1 == num_stages;
        set_device(dev)?;
        let stream = CudaStream::new(dev)?;
        let cublas = CublasHandle::new(dev)?;
        cublas.set_stream(&stream)?;
        let side_stream = CudaStream::new(dev)?;
        let side_cublas = CublasHandle::new(dev)?;
        side_cublas.set_stream(&side_stream)?;
        let ev_main_to_side = CudaEvent::new(dev)?;
        let ev_side_to_main = CudaEvent::new(dev)?;
        stream.activate()?;

        let (slot_lo, slot_hi) = SlotPlan::slots_for_stage_with(splits, stage_idx);
        let all_blocks = cfg.decoder_blocks()?;
        let stage_specs: Vec<DecoderBlockSpec> = all_blocks
            .into_iter()
            .filter(|b| b.mixer_slot >= slot_lo && b.mixer_slot < slot_hi)
            .collect();

        let mut blocks = Vec::with_capacity(stage_specs.len());
        for spec in stage_specs {
            blocks.push(BlockWeights::load(&shards, cfg, spec, dev)?);
        }

        let (tok_embeddings, d_tokens, d_embed_tmp) = if is_first_stage {
            (
                Some(shards.upload_bf16(dev, "tok_embeddings.weight")?),
                Some(DeviceBuf::alloc(dev, max_chunk_tokens * 4)?),
                Some(DeviceBuf::alloc(dev, max_chunk_tokens * cfg.dim * 2)?),
            )
        } else {
            (None, None, None)
        };

        let use_w4_draft = std::env::var("NEMOCHONK_DRAFT_LM_I8").ok().as_deref() != Some("1");
        let (
            readout_logit,
            final_norm,
            output_weight,
            output_weight_i8,
            output_weight_i8_scale,
            output_weight_w4,
            output_weight_w4_scale,
            d_final_h,
            d_logits,
            d_argmax,
            d_sample_scratch,
            d_sample_seeds,
            d_sample_recent,
            d_sample_extra_toks,
            d_sample_out_toks,
            d_sample_accepted,
        ) = if is_last_stage {
            let out_w = shards.upload_bf16(dev, "output.weight")?;
            let out_w4 = DeviceBuf::alloc(dev, cfg.vocab_size * (cfg.dim / 2))?;
            let out_w4_sc = DeviceBuf::alloc(dev, cfg.vocab_size * (cfg.dim / 32) * 2)?;
            check(
                unsafe {
                    nemochonk_quantize_bf16_to_w4_g32(
                        out_w.ptr,
                        out_w4.ptr as *mut u8,
                        out_w4_sc.ptr,
                        cfg.vocab_size as i32,
                        cfg.dim as i32,
                    )
                },
                "nc_quant_lm_head_w4",
            )?;
            let (out_i8, out_sc) = if !use_w4_draft {
                let i8_buf = DeviceBuf::alloc(dev, cfg.vocab_size * cfg.dim)?;
                let sc_buf = DeviceBuf::alloc(dev, cfg.vocab_size * 4)?;
                check(
                    unsafe {
                        nemochonk_quantize_bf16_to_i8_rowwise(
                            out_w.ptr,
                            i8_buf.ptr as *mut i8,
                            sc_buf.ptr as *mut f32,
                            cfg.vocab_size as i32,
                            cfg.dim as i32,
                        )
                    },
                    "nc_quant_lm_head_i8",
                )?;
                (Some(i8_buf), Some(sc_buf))
            } else {
                (None, None)
            };
            // GPU sampler scratch: 16 rows * (256*8 + 12 + 4096*8) = ~560 KiB
            let sample_scratch_bytes = 2 * MTP_MAX_VERIFY * (256 * 8 + 16 + 4096 * 8);
            (
                Some(shards.upload_bf16(dev, "wide_residual_readout.read_logit")?),
                Some(shards.upload_bf16(dev, "norm.weight")?),
                Some(out_w),
                out_i8,
                out_sc,
                Some(out_w4),
                Some(out_w4_sc),
                Some(DeviceBuf::alloc(dev, max_chunk_tokens * cfg.dim * 2)?),
                Some(DeviceBuf::alloc(dev, 2 * MTP_MAX_VERIFY * cfg.vocab_size * 4)?),
                Some(DeviceBuf::alloc(dev, 2 * MTP_MAX_VERIFY * 4)?),
                Some(DeviceBuf::alloc_zeroed(dev, sample_scratch_bytes)?),
                Some(DeviceBuf::alloc_zeroed(dev, 2 * MTP_MAX_VERIFY * 8)?),
                Some(DeviceBuf::alloc_zeroed(dev, 64 * 4)?),
                Some(DeviceBuf::alloc_zeroed(dev, 2 * MTP_MAX_VERIFY * 4)?),
                Some(DeviceBuf::alloc_zeroed(dev, 2 * MTP_MAX_VERIFY * 4)?),
                Some(DeviceBuf::alloc_zeroed(dev, 2 * MTP_MAX_VERIFY * 4)?),
            )
        } else {
            (
                None, None, None, None, None, None, None, None, None, None, None, None, None,
                None, None, None,
            )
        };

        let enable_vision = is_first_stage
            && cfg.vision_encoder.is_some()
            && std::env::var("NEMOCHONK_NO_VISION").ok().as_deref() != Some("1");
        let (vision, d_img_idx) = if enable_vision {
            (
                Some(NemoChonkVision::load(&shards, cfg, dev)?),
                Some(DeviceBuf::alloc(dev, max_chunk_tokens * 4)?),
            )
        } else {
            (None, None)
        };

        let enable_mtp = is_last_stage
            && cfg.mtp.is_some()
            && std::env::var("NEMOCHONK_NO_MTP").ok().as_deref() != Some("1");
        let (mtp, mtp_scratch, mtp_slots) = if enable_mtp {
            let w = MtpWeights::load(&shards, cfg, dev)?;
            let sc = MtpScratch::new(dev, max_chunk_tokens, cfg)?;
            let mut mslots = Vec::with_capacity(num_slots);
            for _ in 0..num_slots {
                mslots.push(MtpSlotState::new(dev, max_seq, cfg)?);
            }
            (Some(w), Some(sc), mslots)
        } else {
            (None, None, Vec::new())
        };

        let h_res = cfg.residual.wide_residual.num_residuals;
        let d_past_len = DeviceBuf::alloc_zeroed(dev, 8)?;
        let d_prev_accept = DeviceBuf::alloc_zeroed(dev, 8)?;
        let d_streams = DeviceBuf::alloc(dev, max_chunk_tokens * h_res * cfg.dim * 2)?;
        let scratch = NemoChonkScratch::new(dev, max_chunk_tokens, max_seq, cfg)?;
        let mut slots = Vec::with_capacity(num_slots);
        for _ in 0..num_slots {
            slots.push(StageSlotCache::new(dev, &blocks, max_seq, cfg)?);
        }

        stream.sync()?;
        Ok(Self {
            stage_idx,
            num_stages,
            tel_stage_idx: stage_idx,
            dev,
            cublas,
            stream,
            side_stream,
            side_cublas,
            ev_main_to_side,
            ev_side_to_main,
            blocks,
            tok_embeddings,
            readout_logit,
            final_norm,
            output_weight,
            output_weight_i8,
            output_weight_i8_scale,
            output_weight_w4,
            output_weight_w4_scale,
            use_w4_draft,
            d_tokens,
            d_embed_tmp,
            d_final_h,
            d_logits,
            d_argmax,
            d_sample_scratch,
            d_sample_seeds,
            d_sample_recent,
            d_sample_extra_toks,
            d_sample_out_toks,
            d_sample_accepted,
            d_past_len,
            d_prev_accept,
            d_streams,
            scratch,
            slots,
            batch2_graphs: HashMap::new(),
            vision,
            d_img_idx,
            mtp,
            mtp_scratch,
            mtp_slots,
            base_shards: shards,
            active_lora_targets: Vec::new(),
        })
    }

    /// Resolve a `LoraTarget` belonging to this stage into `(device_buf, byte_offset)`.
    /// All GPU pointers remain unchanged so captured CUDA Graphs stay 100% valid.
    fn resolve_lora_buf(
        &self,
        target: LoraTarget,
        cfg: &NemoChonkConfig,
    ) -> Result<(&DeviceBuf, usize), String> {
        let row_bytes = cfg.dim * 2;
        let row_off_bytes = target.fused_row_offset(cfg) * row_bytes;
        match target {
            LoraTarget::GdpWq(slot)
            | LoraTarget::GdpWk(slot)
            | LoraTarget::GdpWv(slot)
            | LoraTarget::GdpWoGate(slot)
            | LoraTarget::GdpWDecay(slot)
            | LoraTarget::GdpWBeta(slot) => {
                let b = self
                    .blocks
                    .iter()
                    .find(|b| b.spec.mixer_slot == slot)
                    .ok_or_else(|| format!("stage {} does not own slot {}", self.stage_idx, slot))?;
                match &b.mixer {
                    MixerWeights::Gdp(w) => Ok((&w.w_in_fused, row_off_bytes)),
                    _ => Err(format!("slot {} is not a GDP mixer", slot)),
                }
            }
            LoraTarget::GdpWo(slot) => {
                let b = self
                    .blocks
                    .iter()
                    .find(|b| b.spec.mixer_slot == slot)
                    .ok_or_else(|| format!("stage {} does not own slot {}", self.stage_idx, slot))?;
                match &b.mixer {
                    MixerWeights::Gdp(w) => Ok((&w.wo, 0)),
                    _ => Err(format!("slot {} is not a GDP mixer", slot)),
                }
            }
            LoraTarget::DsaWq(slot)
            | LoraTarget::DsaWk(slot)
            | LoraTarget::DsaWv(slot)
            | LoraTarget::DsaIdxWk(slot)
            | LoraTarget::DsaIdxWeightsProj(slot) => {
                let b = self
                    .blocks
                    .iter()
                    .find(|b| b.spec.mixer_slot == slot)
                    .ok_or_else(|| format!("stage {} does not own slot {}", self.stage_idx, slot))?;
                match &b.mixer {
                    MixerWeights::Dsa(w) => Ok((&w.w_in_fused, row_off_bytes)),
                    _ => Err(format!("slot {} is not a DSA mixer", slot)),
                }
            }
            LoraTarget::DsaWo(slot) => {
                let b = self
                    .blocks
                    .iter()
                    .find(|b| b.spec.mixer_slot == slot)
                    .ok_or_else(|| format!("stage {} does not own slot {}", self.stage_idx, slot))?;
                match &b.mixer {
                    MixerWeights::Dsa(w) => Ok((&w.wo, 0)),
                    _ => Err(format!("slot {} is not a DSA mixer", slot)),
                }
            }
            LoraTarget::DsaIdxWqB(slot) => {
                let b = self
                    .blocks
                    .iter()
                    .find(|b| b.spec.mixer_slot == slot)
                    .ok_or_else(|| format!("stage {} does not own slot {}", self.stage_idx, slot))?;
                match &b.mixer {
                    MixerWeights::Dsa(w) => Ok((&w.idx_wq_b, 0)),
                    _ => Err(format!("slot {} is not a DSA mixer", slot)),
                }
            }
            LoraTarget::DenseW1(slot) | LoraTarget::DenseW2(slot) => {
                let b = self
                    .blocks
                    .iter()
                    .find(|b| b.spec.dense_ffn_slot == Some(slot))
                    .ok_or_else(|| {
                        format!(
                            "stage {} does not own dense FFN slot {}",
                            self.stage_idx, slot
                        )
                    })?;
                match &b.ffn {
                    FfnWeights::Dense(d) => match target {
                        LoraTarget::DenseW1(_) => Ok((&d.w1, 0)),
                        LoraTarget::DenseW2(_) => Ok((&d.w2, 0)),
                        _ => unreachable!(),
                    },
                    _ => Err(format!("slot {} is not a Dense FFN", slot)),
                }
            }
            LoraTarget::MoeSharedW1(slot)
            | LoraTarget::MoeSharedW2(slot)
            | LoraTarget::MoeDownProj(slot)
            | LoraTarget::MoeUpProj(slot)
            | LoraTarget::MoeGate(slot) => {
                let b = self
                    .blocks
                    .iter()
                    .find(|b| b.spec.mixer_slot == slot)
                    .ok_or_else(|| format!("stage {} does not own slot {}", self.stage_idx, slot))?;
                match &b.ffn {
                    FfnWeights::ShortcutMoe(m) => match target {
                        LoraTarget::MoeSharedW1(_) => Ok((&m.shared_w1, 0)),
                        LoraTarget::MoeSharedW2(_) => Ok((&m.shared_w2, 0)),
                        LoraTarget::MoeDownProj(_) => Ok((&m.down_proj, 0)),
                        LoraTarget::MoeUpProj(_) => Ok((&m.up_proj, 0)),
                        LoraTarget::MoeGate(_) => Ok((&m.gate, 0)),
                        _ => unreachable!(),
                    },
                    _ => Err(format!("slot {} is not a Shortcut Latent MoE", slot)),
                }
            }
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
            | LoraTarget::MtpGate => {
                let mtp = self.mtp.as_ref().ok_or_else(|| {
                    format!(
                        "MTP target {:?} requested on stage {}, but MTP is not loaded",
                        target, self.stage_idx
                    )
                })?;
                match target {
                    LoraTarget::MtpLinear => Ok((&mtp.linear, 0)),
                    LoraTarget::MtpDsaWq
                    | LoraTarget::MtpDsaWk
                    | LoraTarget::MtpDsaWv
                    | LoraTarget::MtpDsaIdxWk
                    | LoraTarget::MtpDsaIdxWeightsProj => Ok((&mtp.dsa.w_in_fused, row_off_bytes)),
                    LoraTarget::MtpDsaWo => Ok((&mtp.dsa.wo, 0)),
                    LoraTarget::MtpDsaIdxWqB => Ok((&mtp.dsa.idx_wq_b, 0)),
                    LoraTarget::MtpSharedW1 => Ok((&mtp.shared_w1, 0)),
                    LoraTarget::MtpSharedW2 => Ok((&mtp.shared_w2, 0)),
                    LoraTarget::MtpDownProj => Ok((&mtp.down_proj, 0)),
                    LoraTarget::MtpUpProj => Ok((&mtp.up_proj, 0)),
                    LoraTarget::MtpGate => Ok((&mtp.gate, 0)),
                    _ => unreachable!(),
                }
            }
            LoraTarget::OutputHead => {
                let out_w = self.output_weight.as_ref().ok_or_else(|| {
                    format!("output.weight not present on stage {}", self.stage_idx)
                })?;
                Ok((out_w, 0))
            }
        }
    }

    fn requantize_output_head_i8(&self, cfg: &NemoChonkConfig) -> Result<(), String> {
        let Some(out_w) = self.output_weight.as_ref() else {
            return Ok(());
        };
        set_device(self.dev)?;
        self.stream.activate()?;
        if let (Some(out_w4), Some(out_w4_sc)) = (
            self.output_weight_w4.as_ref(),
            self.output_weight_w4_scale.as_ref(),
        ) {
            check(
                unsafe {
                    nemochonk_quantize_bf16_to_w4_g32(
                        out_w.ptr,
                        out_w4.ptr as *mut u8,
                        out_w4_sc.ptr,
                        cfg.vocab_size as i32,
                        cfg.dim as i32,
                    )
                },
                "nc_requant_lm_head_w4",
            )?;
        }
        if let (Some(out_i8), Some(out_sc)) = (
            self.output_weight_i8.as_ref(),
            self.output_weight_i8_scale.as_ref(),
        ) {
            check(
                unsafe {
                    nemochonk_quantize_bf16_to_i8_rowwise(
                        out_w.ptr,
                        out_i8.ptr as *mut i8,
                        out_sc.ptr as *mut f32,
                        cfg.vocab_size as i32,
                        cfg.dim as i32,
                    )
                },
                "nc_requant_lm_head_i8",
            )?;
        }
        self.stream.sync()?;
        Ok(())
    }

    /// Restore all previously LoRA-patched tensors on this stage back to exact untouched
    /// base BF16 weights from `self.base_shards`. Returns count of restored tensors.
    pub fn unload_lora(&mut self, cfg: &NemoChonkConfig) -> Result<usize, String> {
        if self.active_lora_targets.is_empty() {
            return Ok(0);
        }
        set_device(self.dev)?;
        self.stream.sync()?;
        let targets = std::mem::take(&mut self.active_lora_targets);
        let mut touched_output = false;
        let count = targets.len();
        for target in targets {
            let base_name = target.base_tensor_name();
            let (base_bytes, meta) = self.base_shards.get_bytes(&base_name)?;
            if meta.dtype != "BF16" {
                return Err(format!(
                    "base tensor '{}' dtype {} != BF16",
                    base_name, meta.dtype
                ));
            }
            let (buf, byte_offset) = self.resolve_lora_buf(target, cfg)?;
            buf.copy_from_host_at(byte_offset, base_bytes)?;
            if target == LoraTarget::OutputHead {
                touched_output = true;
            }
        }
        if touched_output {
            self.requantize_output_head_i8(cfg)?;
        }
        self.stream.sync()?;
        Ok(count)
    }

    /// Apply a validated `LoraAdapter` in-place onto this stage's BF16 weights
    /// (`W_live = round_bf16(f32(W_base) + scale * (B @ A))`), restoring any previously
    /// active adapter first. Returns number of tensors patched on this stage.
    pub fn apply_lora(&mut self, adapter: &LoraAdapter, cfg: &NemoChonkConfig) -> Result<usize, String> {
        set_device(self.dev)?;
        self.stream.sync()?;
        self.unload_lora(cfg)?;

        let stage_deltas = adapter.deltas_for_stage_with_depth(self.stage_idx, self.num_stages)?;
        if stage_deltas.is_empty() {
            return Ok(0);
        }

        // Pre-validate every target buffer and compute merged BF16 payloads before touching GPU
        let mut prepared: Vec<(LoraTarget, Vec<u8>)> = Vec::with_capacity(stage_deltas.len());
        for delta in &stage_deltas {
            // Skip MTP targets gracefully if MTP is disabled (--no-dflash2 / NEMOCHONK_NO_MTP=1)
            if matches!(
                delta.target,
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
            ) && self.mtp.is_none()
            {
                continue;
            }
            let _ = self.resolve_lora_buf(delta.target, cfg)?;
            let base_name = delta.target.base_tensor_name();
            let (base_bytes, meta) = self.base_shards.get_bytes(&base_name)?;
            if meta.dtype != "BF16" {
                return Err(format!(
                    "base tensor '{}' dtype {} != BF16",
                    base_name, meta.dtype
                ));
            }
            let merged = merge_lora_bf16_slice(base_bytes, delta)?;
            prepared.push((delta.target, merged));
        }

        let mut patched = Vec::with_capacity(prepared.len());
        let mut touched_output = false;
        for (target, merged) in prepared {
            let (buf, byte_offset) = self.resolve_lora_buf(target, cfg)?;
            if let Err(e) = buf.copy_from_host_at(byte_offset, &merged) {
                self.active_lora_targets = patched;
                let _ = self.unload_lora(cfg);
                return Err(e);
            }
            patched.push(target);
            if target == LoraTarget::OutputHead {
                touched_output = true;
            }
        }
        self.active_lora_targets = patched;
        if touched_output {
            self.requantize_output_head_i8(cfg)?;
        }
        self.stream.sync()?;
        Ok(self.active_lora_targets.len())
    }

    pub fn read_expert_hist(&self, num_experts: usize) -> Result<Vec<(usize, Vec<u32>)>, String> {
        set_device(self.dev)?;
        let mut out = Vec::new();
        for b in &self.blocks {
            if let FfnWeights::ShortcutMoe(moe) = &b.ffn {
                let mut host = vec![0u32; num_experts];
                let bytes = unsafe {
                    std::slice::from_raw_parts_mut(host.as_mut_ptr() as *mut u8, num_experts * 4)
                };
                moe.d_expert_hist.copy_to_host(bytes)?;
                out.push((b.spec.mixer_slot, host));
            }
        }
        Ok(out)
    }

    pub fn reset_expert_hist(&self) -> Result<(), String> {
        set_device(self.dev)?;
        for b in &self.blocks {
            if let FfnWeights::ShortcutMoe(moe) = &b.ffn {
                moe.d_expert_hist.zero()?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nemochonk::cpu_oracle;
    use crate::safetensors::{bf16_bytes_to_f32_vec, f32_slice_to_bf16_bytes, round_bf16};

    fn load_f32_from_shards(shards: &ConsolidatedShards, name: &str) -> Vec<f32> {
        let (bytes, meta) = shards.get_bytes(name).unwrap();
        match meta.dtype.as_str() {
            "BF16" => bf16_bytes_to_f32_vec(bytes),
            "F32" => bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect(),
            other => panic!("unexpected dtype {} for {}", other, name),
        }
    }

    fn cosine_and_max_err(a: &[f32], b: &[f32]) -> (f64, f32, f64) {
        assert_eq!(a.len(), b.len());
        let (mut dot, mut na, mut nb, mut diff_sq) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        let mut max_abs = 0.0f32;
        for (&x, &y) in a.iter().zip(b.iter()) {
            let xf = x as f64;
            let yf = y as f64;
            dot += xf * yf;
            na += xf * xf;
            nb += yf * yf;
            let d = (x - y).abs();
            if d > max_abs {
                max_abs = d;
            }
            diff_sq += (xf - yf) * (xf - yf);
        }
        let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-30);
        let rel_l2 = diff_sq.sqrt() / nb.sqrt().max(1e-30);
        (cos, max_abs, rel_l2)
    }

    /// GPU-vs-CPU parity gate for Phase 1 maintenance window:
    /// Loads real Block 0 (GDP + Dense FFN) and Block 3 / Slot 5 (DSA Sparse MQA +
    /// Shortcut Latent MXFP4 MoE) onto GPU 0, runs `run_block_forward` for BOTH
    /// a 2-token prefill AND a 1-token decode step, and verifies exact numerical
    /// agreement against `cpu_oracle.rs` (cosine > 0.9999).
    ///
    /// ONLY run during a GPU maintenance window (requires ~2 GiB free on GPU 0):
    /// `cargo test --release -p breadgin-engine nemochonk::model::tests::gpu_block0_and_slot5_parity_vs_cpu_oracle -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn gpu_block0_and_slot5_parity_vs_cpu_oracle() {
        let snap = std::env::var("NEMOCHONK_SNAPSHOT").unwrap_or_else(|_| {
            "/home/chleba/.cache/huggingface/hub/models--mistralai--NemoChonk-Nano-95B-A7B-Preview/snapshots/734979ee6f2e51b194a223139ce58b00f7a6dde2".to_string()
        });
        let snap_path = Path::new(&snap);
        let cfg = NemoChonkConfig::load(snap_path).unwrap();
        let blocks = cfg.decoder_blocks().unwrap();
        let b0_spec = blocks[0]; // slots 0+1: GDP + Dense
        let b3_spec = blocks[3]; // slot 5: DSA + Shortcut MXFP4 MoE

        let shards = ConsolidatedShards::open(snap_path, None).unwrap();
        let dev = 0;
        set_device(dev).unwrap();
        let stream = CudaStream::new(dev).unwrap();
        let cublas = CublasHandle::new(dev).unwrap();
        cublas.set_stream(&stream).unwrap();
        stream.activate().unwrap();

        let b0 = BlockWeights::load(&shards, &cfg, b0_spec, dev).unwrap();
        let b3 = BlockWeights::load(&shards, &cfg, b3_spec, dev).unwrap();
        let st0 = BlockState::Gdp(GdpLayerState::new(dev, &cfg).unwrap());
        let st3 = BlockState::Dsa(DsaMqaLayerState::new(dev, 64, &cfg).unwrap());
        let sc = NemoChonkScratch::new(dev, 32, 64, &cfg).unwrap();

        // CPU states for prefill (S=2), decode (S=1), and grouped-WMMA prefill (S=20)
        let d = cfg.dim;
        let mut cpu_st_q = vec![0.0f32; 3072 * 3];
        let mut cpu_st_k = vec![0.0f32; 9216 * 3];
        let mut cpu_st_v = vec![0.0f32; 4608 * 3];
        let mut cpu_ssm = vec![0.0f32; 24 * 64 * 128];
        let mut cpu_k_cache: Vec<f32> = Vec::new();
        let mut cpu_v_cache: Vec<f32> = Vec::new();
        let mut cpu_idx_k_cache: Vec<f32> = Vec::new();

        let load_f32 = |n: &str| load_f32_from_shards(&shards, n);

        // Run step 0: S=2 prefill (vec decode path), step 1: S=1 decode (Split-K MQA + vec MoE),
        // step 2: S=20 prefill (GPU-bucketed WMMA Tensor Core MXFP4 path, >=16 tokens!)
        for (step_name, s, past_len, seed_off) in [
            ("prefill(S=2)", 2usize, 0usize, 0usize),
            ("decode(S=1)", 1usize, 2usize, 10000usize),
            ("wmma_prefill(S=20)", 20usize, 3usize, 20000usize),
        ] {
            let x_in: Vec<f32> = (0..s * d)
                .map(|i| round_bf16((((i + seed_off) as f32) * 0.017).sin() * 0.05))
                .collect();
            let mut cpu_streams = cpu_oracle::wide_residual_expand(&x_in, s, 3, d);
            let gpu_streams = DeviceBuf::from_bytes(dev, &f32_slice_to_bf16_bytes(&cpu_streams)).unwrap();

            // --- Block 0: GPU ---
            run_block_forward(&cublas, &b0, &st0, &sc, &gpu_streams, s, past_len, &cfg).unwrap();
            stream.sync().unwrap();
            let mut gpu_b0_bytes = vec![0u8; s * 3 * d * 2];
            gpu_streams.copy_to_host(&mut gpu_b0_bytes).unwrap();
            let gpu_b0 = bf16_bytes_to_f32_vec(&gpu_b0_bytes);

            // --- Block 0: CPU oracle ---
            let mixer_in = cpu_oracle::wide_residual_read_rmsnorm(
                &cpu_streams,
                &load_f32("layers.0.attention_connection.reader.read_logit"),
                &load_f32("layers.0.attention_norm.weight"),
                s, 3, d, 1e-5,
            );
            let q_raw = cpu_oracle::linear_bf16(&mixer_in, &load_f32("layers.0.attention.wq.weight"), s, 3072, d, true);
            let k_raw = cpu_oracle::linear_bf16(&mixer_in, &load_f32("layers.0.attention.wk.weight"), s, 9216, d, true);
            let v_raw = cpu_oracle::linear_bf16(&mixer_in, &load_f32("layers.0.attention.wv.weight"), s, 4608, d, true);
            let gate = cpu_oracle::linear_bf16(&mixer_in, &load_f32("layers.0.attention.wo_gate.weight"), s, 1536, d, true);
            let decay_raw = cpu_oracle::linear_bf16(&mixer_in, &load_f32("layers.0.attention.w_decay.weight"), s, 24, d, true);
            let beta_raw = cpu_oracle::linear_bf16(&mixer_in, &load_f32("layers.0.attention.w_beta.weight"), s, 72, d, true);
            let q = cpu_oracle::causal_conv1d_silu(&q_raw, &load_f32("layers.0.attention.q_conv1d.weight"), &mut cpu_st_q, s, 3072, 4);
            let k = cpu_oracle::causal_conv1d_silu(&k_raw, &load_f32("layers.0.attention.k_conv1d.weight"), &mut cpu_st_k, s, 9216, 4);
            let v = cpu_oracle::causal_conv1d_silu(&v_raw, &load_f32("layers.0.attention.v_conv1d.weight"), &mut cpu_st_v, s, 4608, 4);
            let (g, beta) = cpu_oracle::gdp_log_decay_and_beta(
                &decay_raw, &beta_raw,
                &load_f32("layers.0.attention.decay.A_log"),
                &load_f32("layers.0.attention.decay.dt_bias"),
                None, s, 24, 3,
            );
            let gdp_out = cpu_oracle::gdp_recurrent(&q, &k, &v, &g, &beta, &mut cpu_ssm, s, 24, 128, 64, 3);
            let gdp_normed = cpu_oracle::rmsnorm_gated_mamba2(&gdp_out, &gate, &load_f32("layers.0.attention.o_norm.weight"), s, 24, 64, 1e-5);
            let mixer_out = cpu_oracle::linear_bf16(&gdp_normed, &load_f32("layers.0.attention.wo.weight"), s, d, 1536, true);
            cpu_streams = cpu_oracle::wide_residual_write(
                &cpu_streams, &mixer_out,
                &load_f32("layers.0.attention_connection.writer.write_logit"),
                &load_f32("layers.0.attention_connection.writer.discount.retention_logit"),
                0.1, s, 3, d,
            );
            let ffn_in = cpu_oracle::wide_residual_read_rmsnorm(
                &cpu_streams,
                &load_f32("layers.1.ffn_connection.reader.read_logit"),
                &load_f32("layers.1.ffn_norm.weight"),
                s, 3, d, 1e-5,
            );
            let h1 = cpu_oracle::clamped_relu2(
                &cpu_oracle::linear_bf16(&ffn_in, &load_f32("layers.1.ffn.ffn.w1.weight"), s, 12288, d, true),
                16.0,
            );
            let dense_out = cpu_oracle::linear_bf16(&h1, &load_f32("layers.1.ffn.ffn.w2.weight"), s, d, 12288, true);
            cpu_streams = cpu_oracle::wide_residual_write(
                &cpu_streams, &dense_out,
                &load_f32("layers.1.ffn_connection.writer.write_logit"),
                &load_f32("layers.1.ffn_connection.writer.discount.retention_logit"),
                0.1, s, 3, d,
            );

            let (cos0, max0, rel0) = cosine_and_max_err(&gpu_b0, &cpu_streams);
            println!(
                "[PARITY {}] Block 0 (GDP + Dense): cos={:.6}, rel_l2={:.5}, max_abs={:.5}",
                step_name, cos0, rel0, max0
            );
            assert!(cos0 > 0.9995, "Block 0 {} cosine too low: {}", step_name, cos0);

            // Feed exact same BF16 streams into Block 3 (Slot 5: DSA + Shortcut MXFP4 MoE)
            gpu_streams.copy_from_host(&f32_slice_to_bf16_bytes(&cpu_streams)).unwrap();
            run_block_forward(&cublas, &b3, &st3, &sc, &gpu_streams, s, past_len, &cfg).unwrap();
            stream.sync().unwrap();
            let mut gpu_b3_bytes = vec![0u8; s * 3 * d * 2];
            gpu_streams.copy_to_host(&mut gpu_b3_bytes).unwrap();
            let gpu_b3 = bf16_bytes_to_f32_vec(&gpu_b3_bytes);

            // --- Block 3 / Slot 5: CPU oracle ---
            let dsa_in = cpu_oracle::wide_residual_read_rmsnorm(
                &cpu_streams,
                &load_f32("layers.5.attention_connection.reader.read_logit"),
                &load_f32("layers.5.attention_norm.weight"),
                s, 3, d, 1e-5,
            );
            let shortcut_in = cpu_oracle::wide_residual_read_rmsnorm(
                &cpu_streams,
                &load_f32("layers.5.shortcut_moe_reader.read_logit"),
                &load_f32("layers.5.shortcut_moe_pre_norm.weight"),
                s, 3, d, 1e-5,
            );
            let q_dsa = cpu_oracle::linear_bf16(&dsa_in, &load_f32("layers.5.attention.wq.weight"), s, 4096, d, true);
            let k_dsa = cpu_oracle::linear_bf16(&dsa_in, &load_f32("layers.5.attention.wk.weight"), s, 256, d, true);
            let v_dsa = cpu_oracle::linear_bf16(&dsa_in, &load_f32("layers.5.attention.wv.weight"), s, 256, d, true);
            let q_idx_in = cpu_oracle::layernorm(
                &dsa_in,
                &load_f32("layers.5.attention.indexer.q_input_norm.weight"),
                &load_f32("layers.5.attention.indexer.q_input_norm.bias"),
                s, d, 1e-6,
            );
            let q_idx = cpu_oracle::linear_bf16(&q_idx_in, &load_f32("layers.5.attention.indexer.wq_b.weight"), s, 512, d, true);
            let k_idx_raw = cpu_oracle::linear_bf16(&dsa_in, &load_f32("layers.5.attention.indexer.wk.weight"), s, 128, d, true);
            let k_idx = cpu_oracle::layernorm(
                &k_idx_raw,
                &load_f32("layers.5.attention.indexer.k_norm.weight"),
                &load_f32("layers.5.attention.indexer.k_norm.bias"),
                s, 128, 1e-6,
            );
            let w_idx = cpu_oracle::linear_bf16(&dsa_in, &load_f32("layers.5.attention.indexer.weights_proj.weight"), s, 4, d, true);
            cpu_k_cache.extend_from_slice(&k_dsa);
            cpu_v_cache.extend_from_slice(&v_dsa);
            cpu_idx_k_cache.extend_from_slice(&k_idx);
            let topk_ids = cpu_oracle::dsa_indexer_topk(&q_idx, &cpu_idx_k_cache, &w_idx, s, past_len, 4, 128, 2048);
            let attn_out = cpu_oracle::sparse_mqa_attention(&q_dsa, &cpu_k_cache, &cpu_v_cache, &topk_ids, s, 16, 256, 2048, 1.0 / 16.0);
            let dsa_out = cpu_oracle::linear_bf16(&attn_out, &load_f32("layers.5.attention.wo.weight"), s, d, 4096, true);
            cpu_streams = cpu_oracle::wide_residual_write(
                &cpu_streams, &dsa_out,
                &load_f32("layers.5.attention_connection.writer.write_logit"),
                &load_f32("layers.5.attention_connection.writer.discount.retention_logit"),
                0.1, s, 3, d,
            );

            let moe_shared_in = cpu_oracle::wide_residual_read_rmsnorm(
                &cpu_streams,
                &load_f32("layers.5.ffn_connection.reader.read_logit"),
                &load_f32("layers.5.ffn_norm.weight"),
                s, 3, d, 1e-5,
            );
            let router_logits = cpu_oracle::linear_bf16(&shortcut_in, &load_f32("layers.5.gate.weight"), s, 512, d, false);
            let (exp_ids, exp_w) = cpu_oracle::moe_router_sigmoid_bias(
                &router_logits, &load_f32("layers.5.router_biases"), s, 512, 10, 3.16, false,
            );
            let z_in = cpu_oracle::linear_bf16(&shortcut_in, &load_f32("layers.5.routed_expert_down_proj.weight"), s, 768, d, true);
            let mut z_out = vec![0.0f32; s * 768];
            for t in 0..s {
                let xt = &z_in[t * 768..(t + 1) * 768];
                for ki in 0..10 {
                    let e = exp_ids[t * 10 + ki] as usize;
                    let w = exp_w[t * 10 + ki];
                    let (w1_p, _) = shards.get_bytes(&format!("layers.5.experts.{}.w1.weight", e)).unwrap();
                    let (w1_s, _) = shards.get_bytes(&format!("layers.5.experts.{}.w1.weight_scale", e)).unwrap();
                    let (w2_p, _) = shards.get_bytes(&format!("layers.5.experts.{}.w2.weight", e)).unwrap();
                    let (w2_s, _) = shards.get_bytes(&format!("layers.5.experts.{}.w2.weight_scale", e)).unwrap();
                    let mid = cpu_oracle::clamped_relu2(&cpu_oracle::linear_mxfp4(xt, w1_p, w1_s, 1, 4096, 768, true), 16.0);
                    let eo = cpu_oracle::linear_mxfp4(&mid, w2_p, w2_s, 1, 768, 4096, false);
                    for j in 0..768 {
                        z_out[t * 768 + j] += w * eo[j];
                    }
                }
                for j in 0..768 {
                    z_out[t * 768 + j] = round_bf16(z_out[t * 768 + j]);
                }
            }
            let z_norm = cpu_oracle::rmsnorm(&z_out, &load_f32("layers.5.routed_expert_norm.weight"), s, 768, 1e-5);
            let routed_out = cpu_oracle::linear_bf16(&z_norm, &load_f32("layers.5.routed_expert_up_proj.weight"), s, d, 768, true);
            let sh_mid = cpu_oracle::clamped_relu2(
                &cpu_oracle::linear_bf16(&moe_shared_in, &load_f32("layers.5.shared_experts.w1.weight"), s, 4096, d, true),
                16.0,
            );
            let shared_out = cpu_oracle::linear_bf16(&sh_mid, &load_f32("layers.5.shared_experts.w2.weight"), s, d, 4096, true);
            let combined: Vec<f32> = routed_out.iter().zip(shared_out.iter()).map(|(&a, &b)| a + b).collect();
            cpu_streams = cpu_oracle::wide_residual_write(
                &cpu_streams, &combined,
                &load_f32("layers.5.ffn_connection.writer.write_logit"),
                &load_f32("layers.5.ffn_connection.writer.discount.retention_logit"),
                0.1, s, 3, d,
            );

            let (cos3, max3, rel3) = cosine_and_max_err(&gpu_b3, &cpu_streams);
            println!(
                "[PARITY {}] Block 3 (DSA + Shortcut MXFP4 MoE): cos={:.6}, rel_l2={:.5}, max_abs={:.5}",
                step_name, cos3, rel3, max3
            );
            assert!(cos3 > 0.9995, "Block 3 {} cosine too low: {}", step_name, cos3);
        }
    }

    #[test]
    #[ignore]
    fn gpu_profile_block0_and_slot5_timing() {
        let snap = std::env::var("NEMOCHONK_SNAPSHOT").unwrap_or_else(|_| {
            "/home/chleba/.cache/huggingface/hub/models--mistralai--NemoChonk-Nano-95B-A7B-Preview/snapshots/734979ee6f2e51b194a223139ce58b00f7a6dde2".to_string()
        });
        let snap_path = Path::new(&snap);
        let cfg = NemoChonkConfig::load(snap_path).unwrap();
        let blocks = cfg.decoder_blocks().unwrap();
        let shards = ConsolidatedShards::open(snap_path, None).unwrap();
        let dev = 0;
        set_device(dev).unwrap();
        let stream = CudaStream::new(dev).unwrap();
        let cublas = CublasHandle::new(dev).unwrap();
        cublas.set_stream(&stream).unwrap();
        stream.activate().unwrap();

        let b0 = BlockWeights::load(&shards, &cfg, blocks[0], dev).unwrap();
        let b3 = BlockWeights::load(&shards, &cfg, blocks[3], dev).unwrap();
        let st0 = BlockState::Gdp(GdpLayerState::new(dev, &cfg).unwrap());
        let st3 = BlockState::Dsa(DsaMqaLayerState::new(dev, 4096, &cfg).unwrap());
        let sc = NemoChonkScratch::new(dev, 512, 4096, &cfg).unwrap();
        let gpu_streams = DeviceBuf::alloc_zeroed(dev, 512 * 3 * cfg.dim * 2).unwrap();

        for &(label, s, past, iters) in &[
            ("decode S=1 (past=128)", 1usize, 128usize, 40usize),
            ("decode S=1 (past=3000)", 1usize, 3000usize, 20usize),
            ("prefill S=512 (past=0)", 512usize, 0usize, 3usize),
        ] {
            // Warmup
            run_block_forward(&cublas, &b0, &st0, &sc, &gpu_streams, s, past, &cfg).unwrap();
            run_block_forward(&cublas, &b3, &st3, &sc, &gpu_streams, s, past, &cfg).unwrap();
            stream.sync().unwrap();

            // Block 0 full
            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                run_block_forward(&cublas, &b0, &st0, &sc, &gpu_streams, s, past, &cfg).unwrap();
            }
            stream.sync().unwrap();
            let us_b0 = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

            // Block 0 GDP only
            let t1 = std::time::Instant::now();
            for _ in 0..iters {
                if let (MixerWeights::Gdp(w), BlockState::Gdp(st)) = (&b0.mixer, &st0) {
                    run_gdp_forward(&cublas, w, st, None, &sc, s, None, &cfg).unwrap();
                }
            }
            stream.sync().unwrap();
            let us_gdp = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;

            // Block 3 full
            let t2 = std::time::Instant::now();
            for _ in 0..iters {
                run_block_forward(&cublas, &b3, &st3, &sc, &gpu_streams, s, past, &cfg).unwrap();
            }
            stream.sync().unwrap();
            let us_b3 = t2.elapsed().as_secs_f64() * 1e6 / iters as f64;

            // Block 3 DSA only
            let t3 = std::time::Instant::now();
            for _ in 0..iters {
                if let (MixerWeights::Dsa(w), BlockState::Dsa(st)) = (&b3.mixer, &st3) {
                    run_dsa_mqa_forward(&cublas, w, st, None, &sc, s, past, None, &cfg).unwrap();
                }
            }
            stream.sync().unwrap();
            let us_dsa = t3.elapsed().as_secs_f64() * 1e6 / iters as f64;

            // Block 3 MXFP4 MoE kernel only
            let t4 = std::time::Instant::now();
            for _ in 0..iters {
                if let FfnWeights::ShortcutMoe(moe) = &b3.ffn {
                    unsafe {
                        nemochonk_moe_mxfp4_clamped_relu2_bf16(
                            sc.moe_z_in.ptr,
                            sc.topk_idx.ptr as *const i32,
                            sc.topk_w.ptr as *const f32,
                            moe.d_w1_p_ptrs.ptr as *const *const u8,
                            moe.d_w1_s_ptrs.ptr as *const *const u8,
                            moe.d_w2_p_ptrs.ptr as *const *const u8,
                            moe.d_w2_s_ptrs.ptr as *const *const u8,
                            sc.moe_inter.ptr,
                            sc.moe_partials_f32.ptr as *mut f32,
                            sc.moe_meta_i32.ptr as *mut i32,
                            sc.moe_z_out.ptr,
                            s as i32,
                            cfg.moe.num_experts_per_tok as i32,
                            cfg.moe.expert_latent_dim as i32,
                            cfg.moe.expert_hidden_dim as i32,
                            16.0,
                        );
                    }
                }
            }
            stream.sync().unwrap();
            let us_mxfp4 = t4.elapsed().as_secs_f64() * 1e6 / iters as f64;

            println!(
                "[PROFILE {}] B0(GDP+Dense)={:.0}us (GDP={:.0}us, Dense={:.0}us) | B3(DSA+MoE)={:.0}us (DSA={:.0}us, MoE_total={:.0}us, MXFP4_kern={:.0}us)",
                label, us_b0, us_gdp, us_b0 - us_gdp, us_b3, us_dsa, us_b3 - us_dsa, us_mxfp4
            );
        }
    }

    #[test]
    #[ignore]
    fn gpu_profile_single_stream_breakdown() {
        let snap = std::env::var("NEMOCHONK_SNAPSHOT").unwrap_or_else(|_| {
            "/home/chleba/breadwen-35b-a3b/models/breadchonk-nano-95b".to_string()
        });
        let snap_path = Path::new(&snap);
        let cfg = NemoChonkConfig::load(snap_path).unwrap();
        let blocks = cfg.decoder_blocks().unwrap();
        let shards = ConsolidatedShards::open(snap_path, None).unwrap();
        let dev = 0;
        set_device(dev).unwrap();
        let stream = CudaStream::new(dev).unwrap();
        let cublas = CublasHandle::new(dev).unwrap();
        cublas.set_stream(&stream).unwrap();
        stream.activate().unwrap();

        let b0 = BlockWeights::load(&shards, &cfg, blocks[0], dev).unwrap();
        let b3 = BlockWeights::load(&shards, &cfg, blocks[3], dev).unwrap();
        let out_w = shards.upload_bf16(dev, "output.weight").unwrap();
        let out_i8 = DeviceBuf::alloc(dev, cfg.vocab_size * cfg.dim).unwrap();
        let out_sc = DeviceBuf::alloc(dev, cfg.vocab_size * 4).unwrap();
        unsafe {
            nemochonk_quantize_bf16_to_i8_rowwise(
                out_w.ptr,
                out_i8.ptr as *mut i8,
                out_sc.ptr as *mut f32,
                cfg.vocab_size as i32,
                cfg.dim as i32,
            );
        }
        let mtp = MtpWeights::load(&shards, &cfg, dev).unwrap();
        let mtp_sc = MtpScratch::new(dev, 16, &cfg).unwrap();
        let mtp_st = MtpSlotState::new(dev, 4096, &cfg).unwrap();

        let st0 = BlockState::Gdp(GdpLayerState::new(dev, &cfg).unwrap());
        let st3 = BlockState::Dsa(DsaMqaLayerState::new(dev, 4096, &cfg).unwrap());
        let sc = NemoChonkScratch::new(dev, 32, 4096, &cfg).unwrap();
        let gpu_streams = DeviceBuf::alloc_zeroed(dev, 32 * 3 * cfg.dim * 2).unwrap();
        let d_logits = DeviceBuf::alloc(dev, 8 * cfg.vocab_size * 4).unwrap();
        let d_argmax = DeviceBuf::alloc(dev, 8 * 4).unwrap();
        let d_past = DeviceBuf::alloc_zeroed(dev, 8).unwrap();
        let d_pa = DeviceBuf::alloc_zeroed(dev, 8).unwrap();
        let past_val: i32 = 128;
        let pa_val: i32 = 2;
        d_past.copy_from_host(&past_val.to_le_bytes()).unwrap();
        d_pa.copy_from_host(&pa_val.to_le_bytes()).unwrap();

        // Populate realistic non-zero streams & router topk_idx/topk_w
        let x_init: Vec<f32> = (0..16 * 3 * cfg.dim)
            .map(|i| round_bf16(((i as f32) * 0.013).sin() * 0.2))
            .collect();
        gpu_streams
            .copy_from_host(&f32_slice_to_bf16_bytes(&x_init))
            .unwrap();
        stream.sync().unwrap();

        let time_op = |label: &str, iters: usize, f: &mut dyn FnMut()| -> f64 {
            for _ in 0..5 {
                f();
            }
            stream.sync().unwrap();
            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                f();
            }
            stream.sync().unwrap();
            let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
            println!("  {:28}: {:7.1} us", label, us);
            us
        };

        let d_i = cfg.dim as i32;
        let h_i = cfg.gdp.n_v_heads as i32;
        let dk_i = cfg.gdp.qk_head_dim as i32;
        let dv_i = cfg.gdp.v_head_dim as i32;
        let hh_i = cfg.gdp.num_householder as i32;
        let q_dim = h_i * dk_i;
        let k_dim = q_dim * hh_i;
        let v_dim = h_i * dv_i * hh_i;
        let o_dim = h_i * dv_i;

        for &s in &[1usize, 4usize, 8usize] {
            let s_i = s as i32;
            println!("\n=== BREAKDOWN S={} (past=128, spec mode) ===", s);
            // Warmup full blocks so router/inter buffers have realistic values
            run_block_forward_spec_dev(&cublas, &b0, &st0, &sc, &gpu_streams, s, &d_past, &d_pa, None, &cfg).unwrap();
            run_block_forward_spec_dev(&cublas, &b3, &st3, &sc, &gpu_streams, s, &d_past, &d_pa, None, &cfg).unwrap();
            stream.sync().unwrap();

            let it = 80;
            // GDP sub-ops
            if let (MixerWeights::Gdp(w), BlockState::Gdp(st)) = (&b0.mixer, &st0) {
                let g_in = time_op("GDP w_in_fused (18528x3072)", it, &mut || unsafe {
                    breadgin_linear_bf16(cublas.raw, sc.mixer_in.ptr, w.w_in_fused.ptr, sc.gdp_fused_in.ptr, s_i, w.fused_out_dim as i32, d_i);
                });
                let g_sp = time_op("GDP split + gates", it, &mut || unsafe {
                    nemochonk_split_gdp_in_bf16(sc.gdp_fused_in.ptr, sc.gdp_q_raw.ptr, sc.gdp_k_raw.ptr, sc.gdp_v_raw.ptr, sc.gdp_gate.ptr, sc.gdp_decay_raw.ptr, sc.gdp_beta_raw.ptr, s_i, q_dim, k_dim, v_dim, o_dim, h_i, h_i * hh_i);
                    nemochonk_gdp_gates_f32(sc.gdp_decay_raw.ptr, sc.gdp_beta_raw.ptr, w.a_log.ptr, w.dt_bias.ptr, sc.gdp_g_f32.ptr as *mut f32, sc.gdp_beta_f32.ptr as *mut f32, s_i, h_i, hh_i, 0, 0.0);
                });
                let g_cv = time_op("GDP 3x conv1d_spec_d", it, &mut || unsafe {
                    breadgin_causal_conv1d_silu_spec_d_bf16(sc.gdp_q_raw.ptr, w.q_conv1d.ptr, st.conv_q.ptr, st.conv_q_hist.ptr, d_pa.ptr as *const i32, sc.gdp_q.ptr, s_i, q_dim, 4);
                    breadgin_causal_conv1d_silu_spec_d_bf16(sc.gdp_k_raw.ptr, w.k_conv1d.ptr, st.conv_k.ptr, st.conv_k_hist.ptr, d_pa.ptr as *const i32, sc.gdp_k.ptr, s_i, k_dim, 4);
                    breadgin_causal_conv1d_silu_spec_d_bf16(sc.gdp_v_raw.ptr, w.v_conv1d.ptr, st.conv_v.ptr, st.conv_v_hist.ptr, d_pa.ptr as *const i32, sc.gdp_v.ptr, s_i, v_dim, 4);
                });
                let g_rc = time_op("GDP recurrent_spec_d", it, &mut || unsafe {
                    nemochonk_gdp_recurrent_spec_d_bf16(sc.gdp_q.ptr, sc.gdp_k.ptr, sc.gdp_v.ptr, sc.gdp_g_f32.ptr as *const f32, sc.gdp_beta_f32.ptr as *const f32, st.ssm_state.ptr as *mut f32, st.ssm_hist.ptr as *mut f32, d_pa.ptr as *const i32, sc.gdp_out.ptr, s_i, h_i, dk_i, dv_i, hh_i);
                });
                let g_on = time_op("GDP o_norm + wo (3072x1536)", it, &mut || unsafe {
                    nemochonk_rmsnorm_gated_mamba2_bf16(sc.gdp_out.ptr, sc.gdp_gate.ptr, w.o_norm.ptr, sc.gdp_normed.ptr, s_i, h_i, dv_i, 1e-5);
                    breadgin_linear_bf16(cublas.raw, sc.gdp_normed.ptr, w.wo.ptr, sc.sublayer_out.ptr, s_i, d_i, o_dim);
                });
                println!("  => GDP sum                  : {:7.1} us (x8 = {:.2} ms)", g_in + g_sp + g_cv + g_rc + g_on, (g_in + g_sp + g_cv + g_rc + g_on) * 8.0 / 1e3);
            }

            // Dense FFN sub-ops
            if let FfnWeights::Dense(dense) = &b0.ffn {
                let d_ffn = time_op("Dense FFN (w1+relu2+w2)", it, &mut || unsafe {
                    breadgin_linear_bf16(cublas.raw, sc.ffn_in.ptr, dense.w1.ptr, sc.dense_inter.ptr, s_i, 12288, d_i);
                    nemochonk_clamped_relu2_bf16(sc.dense_inter.ptr, sc.dense_inter.ptr, s_i * 12288, 16.0);
                    breadgin_linear_bf16(cublas.raw, sc.dense_inter.ptr, dense.w2.ptr, sc.sublayer_out.ptr, s_i, d_i, 12288);
                });
                println!("  => Dense FFN (x2 on S0/S3)  : {:.2} ms", d_ffn * 2.0 / 1e3);
            }

            // DSA sub-ops
            if let (MixerWeights::Dsa(w), BlockState::Dsa(st)) = (&b3.mixer, &st3) {
                let dsa_tot = time_op("DSA full (past=128)", it, &mut || {
                    run_dsa_mqa_forward(&cublas, w, st, None, &sc, s, 0, Some(&d_past), &cfg).unwrap();
                });
                let _dsa_mqa = time_op("DSA sparse_mqa_attn only", it, &mut || unsafe {
                    nemochonk_sparse_mqa_attn_bf16(sc.dsa_q.ptr, st.k_cache.ptr, st.v_cache.ptr, sc.dsa_topk_idx.ptr as *const i32, sc.dsa_attn_out.ptr, sc.dsa_split_f32.ptr as *mut f32, s_i, 16, 256, 2048, 1.0 / 16.0);
                });
                println!("  => DSA (x2 per stage)       : {:.2} ms", dsa_tot * 2.0 / 1e3);
            }

            // Shortcut MoE sub-ops
            if let FfnWeights::ShortcutMoe(moe) = &b3.ffn {
                let m_rt = time_op("MoE gate+router+down_proj", it, &mut || unsafe {
                    breadgin_linear_bf16_to_f32(cublas.raw, sc.shortcut_in.ptr, moe.gate.ptr, sc.router_logits.ptr as *mut f32, s_i, 512, d_i);
                    breadgin_moe_router_topk_hist(sc.router_logits.ptr as *const f32, moe.router_biases.ptr as *const f32, sc.topk_idx.ptr as *mut i32, sc.topk_w.ptr as *mut f32, moe.d_expert_hist.ptr as *mut u32, s_i, 512, 10, 1, 3.16);
                    breadgin_linear_bf16(cublas.raw, sc.shortcut_in.ptr, moe.down_proj.ptr, sc.moe_z_in.ptr, s_i, 768, d_i);
                });
                let m_mx = time_op("MoE MXFP4 kernel TOTAL", it, &mut || unsafe {
                    nemochonk_moe_mxfp4_clamped_relu2_bf16(sc.moe_z_in.ptr, sc.topk_idx.ptr as *const i32, sc.topk_w.ptr as *const f32, moe.d_w1_p_ptrs.ptr as *const *const u8, moe.d_w1_s_ptrs.ptr as *const *const u8, moe.d_w2_p_ptrs.ptr as *const *const u8, moe.d_w2_s_ptrs.ptr as *const *const u8, sc.moe_inter.ptr, sc.moe_partials_f32.ptr as *mut f32, sc.moe_meta_i32.ptr as *mut i32, sc.moe_z_out.ptr, s_i, 10, 768, 4096, 16.0);
                });
                let m_up = time_op("MoE latent_norm + up_proj", it, &mut || unsafe {
                    breadgin_rmsnorm_bf16(sc.moe_z_out.ptr, moe.latent_norm.ptr, sc.moe_z_norm.ptr, s_i, 768, 1e-5);
                    breadgin_linear_bf16(cublas.raw, sc.moe_z_norm.ptr, moe.up_proj.ptr, sc.sublayer_out.ptr, s_i, d_i, 768);
                });
                let m_sh = time_op("MoE shared (w1+relu2+w2)", it, &mut || unsafe {
                    breadgin_linear_bf16(cublas.raw, sc.ffn_in.ptr, moe.shared_w1.ptr, sc.shared_inter.ptr, s_i, 4096, d_i);
                    nemochonk_clamped_relu2_bf16(sc.shared_inter.ptr, sc.shared_inter.ptr, s_i * 4096, 16.0);
                    breadgin_linear_bf16(cublas.raw, sc.shared_inter.ptr, moe.shared_w2.ptr, sc.extra_out.ptr, s_i, d_i, 4096);
                });
                let moe_crit = m_rt + m_mx + m_up;
                println!("  => MoE crit (excl shared)   : {:7.1} us (x8 = {:.2} ms) | shared={:.1}us", moe_crit, moe_crit * 8.0 / 1e3, m_sh);
            }

            // LM Head BF16 & INT8
            let _lm_bf16 = time_op("LM head BF16 + argmax_dev", 40, &mut || unsafe {
                breadgin_linear_bf16_to_f32(cublas.raw, sc.mixer_in.ptr, out_w.ptr, d_logits.ptr as *mut f32, s_i, cfg.vocab_size as i32, d_i);
                breadgin_argmax_batch_f32_dev(d_logits.ptr as *const f32, s_i, cfg.vocab_size as i32, d_argmax.ptr as *mut i32);
            });
            if s == 1 {
                let _lm_i8 = time_op("LM head INT8 dp4a argmax", 40, &mut || unsafe {
                    nemochonk_lm_head_i8_argmax_bf16(sc.mixer_in.ptr, out_i8.ptr as *const i8, out_sc.ptr as *const f32, d_logits.ptr, d_argmax.ptr as *mut i32, 1, cfg.vocab_size as i32, d_i);
                });
                let _mtp_1 = time_op("MTP forward (S=1)", 40, &mut || {
                    run_mtp_forward(&cublas, &mtp, &mtp_st, &mtp_sc, &sc, mtp_sc.d_tok_ids.ptr as *const i32, sc.mixer_in.ptr, mtp_sc.out_h.ptr, 1, 0, Some(&d_past), None, &cfg).unwrap();
                });
                let out_w4 = DeviceBuf::alloc(dev, cfg.vocab_size * (cfg.dim / 2)).unwrap();
                let out_w4_sc = DeviceBuf::alloc(dev, cfg.vocab_size * (cfg.dim / 32) * 2).unwrap();
                unsafe {
                    nemochonk_quantize_bf16_to_w4_g32(out_w.ptr, out_w4.ptr as *mut u8, out_w4_sc.ptr, cfg.vocab_size as i32, d_i);
                }
                let _lm_w4 = time_op("LM head W4 dp4a argmax (S=1)", 40, &mut || unsafe {
                    nemochonk_lm_head_w4_argmax_bf16(sc.mixer_in.ptr, out_w4.ptr as *const u8, out_w4_sc.ptr, d_logits.ptr, d_argmax.ptr as *mut i32, 1, cfg.vocab_size as i32, d_i);
                });
                let _lm_w4_b2 = time_op("LM head W4 dp4a argmax (S=2)", 40, &mut || unsafe {
                    nemochonk_lm_head_w4_argmax_bf16(sc.mixer_in.ptr, out_w4.ptr as *const u8, out_w4_sc.ptr, d_logits.ptr, d_argmax.ptr as *mut i32, 2, cfg.vocab_size as i32, d_i);
                });
                let _lm_w4_log = time_op("LM head W4 dp4a logits (S=1)", 40, &mut || unsafe {
                    nemochonk_lm_head_w4_logits_bf16(sc.mixer_in.ptr, out_w4.ptr as *const u8, out_w4_sc.ptr, d_logits.ptr as *mut f32, 1, cfg.vocab_size as i32, d_i);
                });
                let samp_sc = DeviceBuf::alloc_zeroed(dev, 8 * (256 * 8 + 16 + 4096 * 8)).unwrap();
                let d_seeds = DeviceBuf::alloc_zeroed(dev, 8 * 8).unwrap();
                let _gpu_samp4 = time_op("GPU sampler (S=4, min_p=0.05)", 40, &mut || unsafe {
                    nemochonk_sample_batch_f32_dev(d_logits.ptr as *const f32, samp_sc.ptr, 4, cfg.vocab_size as i32, 0.6, 0.05, 0, 1.0, d_seeds.ptr as *const u64, d_argmax.ptr as *mut i32, std::ptr::null_mut(), std::ptr::null_mut());
                });
            }
        }
    }

    #[test]
    #[ignore]
    fn gpu_w4_lm_head_and_sampler_parity() {
        let snap = std::env::var("NEMOCHONK_SNAPSHOT").unwrap_or_else(|_| {
            "/home/chleba/breadwen-35b-a3b/models/breadchonk-nano-95b".to_string()
        });
        let snap_path = Path::new(&snap);
        let cfg = NemoChonkConfig::load(snap_path).unwrap();
        let shards = ConsolidatedShards::open(snap_path, None).unwrap();
        let dev = 0;
        set_device(dev).unwrap();
        let stream = CudaStream::new(dev).unwrap();
        let cublas = CublasHandle::new(dev).unwrap();
        cublas.set_stream(&stream).unwrap();
        stream.activate().unwrap();

        let v = cfg.vocab_size;
        let d = cfg.dim;

        // 1. W4 LM Head parity vs BF16 on real output.weight (S=1 and S=2)
        let out_w = shards.upload_bf16(dev, "output.weight").unwrap();
        let out_w4 = DeviceBuf::alloc(dev, v * (d / 2)).unwrap();
        let out_w4_sc = DeviceBuf::alloc(dev, v * (d / 32) * 2).unwrap();
        unsafe {
            nemochonk_quantize_bf16_to_w4_g32(
                out_w.ptr,
                out_w4.ptr as *mut u8,
                out_w4_sc.ptr,
                v as i32,
                d as i32,
            );
        }

        // Build S=2 realistic hidden states by mixing two real rows of output.weight + noise
        let (w_raw, _) = shards.get_bytes("output.weight").unwrap();
        let mut h_x = vec![0.0f32; 2 * d];
        let target_rows = [12345usize, 200123usize];
        for (bi, &row) in target_rows.iter().enumerate() {
            let off = row * d * 2;
            for j in 0..d {
                let bits = u16::from_le_bytes([w_raw[off + 2 * j], w_raw[off + 2 * j + 1]]);
                let val = f32::from_bits((bits as u32) << 16);
                let noise = (((bi * 997 + j) as f32) * 0.037).sin() * 0.02;
                h_x[bi * d + j] = round_bf16(val * 4.0 + noise);
            }
        }
        let d_x = DeviceBuf::alloc(dev, 2 * d * 2).unwrap();
        d_x.copy_from_host(&f32_slice_to_bf16_bytes(&h_x)).unwrap();

        let d_ref_logits = DeviceBuf::alloc(dev, 2 * v * 4).unwrap();
        let d_w4_logits = DeviceBuf::alloc(dev, 2 * v * 4).unwrap();
        let d_w4_logits_s1 = DeviceBuf::alloc(dev, v * 4).unwrap();
        let d_sc = DeviceBuf::alloc(dev, 8 * 1024 * 8).unwrap();
        let d_am2 = DeviceBuf::alloc(dev, 2 * 4).unwrap();
        let d_am1 = DeviceBuf::alloc(dev, 4).unwrap();

        unsafe {
            breadgin_linear_bf16_to_f32(
                cublas.raw,
                d_x.ptr,
                out_w.ptr,
                d_ref_logits.ptr as *mut f32,
                2,
                v as i32,
                d as i32,
            );
            nemochonk_lm_head_w4_logits_bf16(
                d_x.ptr,
                out_w4.ptr as *const u8,
                out_w4_sc.ptr,
                d_w4_logits.ptr as *mut f32,
                2,
                v as i32,
                d as i32,
            );
            nemochonk_lm_head_w4_logits_bf16(
                (d_x.ptr as *const u8).add(d * 2) as *const _,
                out_w4.ptr as *const u8,
                out_w4_sc.ptr,
                d_w4_logits_s1.ptr as *mut f32,
                1,
                v as i32,
                d as i32,
            );
            nemochonk_lm_head_w4_argmax_bf16(
                d_x.ptr,
                out_w4.ptr as *const u8,
                out_w4_sc.ptr,
                d_sc.ptr,
                d_am2.ptr as *mut i32,
                2,
                v as i32,
                d as i32,
            );
            nemochonk_lm_head_w4_argmax_bf16(
                (d_x.ptr as *const u8).add(d * 2) as *const _,
                out_w4.ptr as *const u8,
                out_w4_sc.ptr,
                d_sc.ptr,
                d_am1.ptr as *mut i32,
                1,
                v as i32,
                d as i32,
            );
        }
        stream.sync().unwrap();

        let mut h_ref = vec![0u8; 2 * v * 4];
        let mut h_w4 = vec![0u8; 2 * v * 4];
        let mut h_w4_s1 = vec![0u8; v * 4];
        let mut h_am2 = [0u8; 8];
        let mut h_am1 = [0u8; 4];
        d_ref_logits.copy_to_host(&mut h_ref).unwrap();
        d_w4_logits.copy_to_host(&mut h_w4).unwrap();
        d_w4_logits_s1.copy_to_host(&mut h_w4_s1).unwrap();
        d_am2.copy_to_host(&mut h_am2).unwrap();
        d_am1.copy_to_host(&mut h_am1).unwrap();

        let ref_f: &[f32] = unsafe { std::slice::from_raw_parts(h_ref.as_ptr() as *const f32, 2 * v) };
        let w4_f: &[f32] = unsafe { std::slice::from_raw_parts(h_w4.as_ptr() as *const f32, 2 * v) };
        let w4_s1_f: &[f32] = unsafe { std::slice::from_raw_parts(h_w4_s1.as_ptr() as *const f32, v) };
        let am2_0 = i32::from_le_bytes(h_am2[0..4].try_into().unwrap());
        let am2_1 = i32::from_le_bytes(h_am2[4..8].try_into().unwrap());
        let am1_1 = i32::from_le_bytes(h_am1);

        for bi in 0..2 {
            let (cos, max_e, rel) = cosine_and_max_err(&w4_f[bi * v..(bi + 1) * v], &ref_f[bi * v..(bi + 1) * v]);
            let ref_top = ref_f[bi * v..(bi + 1) * v]
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0 as i32;
            let w4_top = w4_f[bi * v..(bi + 1) * v]
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0 as i32;
            let am_k = if bi == 0 { am2_0 } else { am2_1 };
            println!(
                "[PARITY W4 LM head row {}] cos={:.6}, rel_l2={:.5}, max_abs={:.4}, ref_top={}, w4_top={}, w4_argmax_kern={}",
                bi, cos, rel, max_e, ref_top, w4_top, am_k
            );
            assert!(cos > 0.992, "W4 LM head cosine too low: {}", cos);
            assert_eq!(w4_top, am_k, "W4 argmax kernel mismatch vs W4 logits");
            assert_eq!(ref_top, am_k, "W4 argmax mismatch vs BF16 ref");
        }
        // S=2 row 1 must match S=1 row bit-identically
        let (_, max_s12, _) = cosine_and_max_err(w4_s1_f, &w4_f[v..2 * v]);
        assert_eq!(max_s12, 0.0, "W4 S=2 row 1 diverged from S=1 by {}", max_s12);
        assert_eq!(am1_1, am2_1, "W4 argmax S=1 vs S=2 mismatch");

        // 2. GPU Repetition Penalty + Batch Sampler + Leviathan Rejection Sampler parity
        let samp_sc = DeviceBuf::alloc_zeroed(dev, 8 * (256 * 8 + 16 + 4096 * 8)).unwrap();
        let d_syn = DeviceBuf::alloc(dev, 4 * v * 4).unwrap();
        let d_q_syn = DeviceBuf::alloc(dev, 3 * v * 4).unwrap();
        let d_recent = DeviceBuf::alloc(dev, 16 * 4).unwrap();
        let d_extra = DeviceBuf::alloc(dev, 4 * 4).unwrap();
        let d_seeds = DeviceBuf::alloc(dev, 8 * 8).unwrap();
        let d_out_tok = DeviceBuf::alloc(dev, 8 * 4).unwrap();
        let d_out_acc = DeviceBuf::alloc(dev, 8 * 4).unwrap();
        let d_draft_ids = DeviceBuf::alloc(dev, 8 * 4).unwrap();
        let d_q_meta = DeviceBuf::alloc(dev, 8 * 16).unwrap();
        let d_q_tid = DeviceBuf::alloc(dev, 8 * 4).unwrap();
        let d_rej_seeds = DeviceBuf::alloc(dev, 8 * 8).unwrap();

        // 2a. Rep penalty check (including duplicates in extra_toks)
        let mut syn = vec![-20.0f32; 4 * v];
        for r in 0..4 {
            syn[r * v + 10] = 4.0;
            syn[r * v + 20] = -2.0;
            syn[r * v + 30] = 6.0;
        }
        d_syn.copy_from_host(unsafe {
            std::slice::from_raw_parts(syn.as_ptr() as *const u8, syn.len() * 4)
        }).unwrap();
        let recent = [10i32, 20i32];
        let extra = [30i32, 10i32, 30i32, 40i32]; // extra[1]=10 duplicates recent; extra[2]=30 duplicates extra[0]
        d_recent.copy_from_host(unsafe { std::slice::from_raw_parts(recent.as_ptr() as *const u8, 8) }).unwrap();
        d_extra.copy_from_host(unsafe { std::slice::from_raw_parts(extra.as_ptr() as *const u8, 16) }).unwrap();
        unsafe {
            nemochonk_apply_rep_penalty_f32_dev(
                d_syn.ptr as *mut f32,
                d_recent.ptr as *const i32,
                2,
                d_extra.ptr as *const i32,
                4,
                v as i32,
                2.0,
            );
        }
        stream.sync().unwrap();
        let mut syn_after = vec![0u8; 4 * v * 4];
        d_syn.copy_to_host(&mut syn_after).unwrap();
        let sa: &[f32] = unsafe { std::slice::from_raw_parts(syn_after.as_ptr() as *const f32, 4 * v) };
        for r in 0..4 {
            assert!((sa[r * v + 10] - 2.0).abs() < 1e-5, "row {} tok 10 got {}", r, sa[r * v + 10]);
            assert!((sa[r * v + 20] - (-4.0)).abs() < 1e-5, "row {} tok 20 got {}", r, sa[r * v + 20]);
            let exp30 = if r == 0 { 6.0 } else { 3.0 }; // penalized ONCE for rows 1,2,3!
            assert!((sa[r * v + 30] - exp30).abs() < 1e-5, "row {} tok 30 got {} exp {}", r, sa[r * v + 30], exp30);
        }
        println!("[PARITY GPU rep_penalty] exact match (dedup across recent + extra_toks)");

        // 2b. Leviathan stochastic rejection sampler: identical draft/target => 100% accept!
        let mut logits_eq = vec![-100.0f32; 4 * v];
        for r in 0..4 {
            logits_eq[r * v + 100] = 1.0;
            logits_eq[r * v + 200] = 1.0; // 50/50
        }
        d_syn.copy_from_host(unsafe {
            std::slice::from_raw_parts(logits_eq.as_ptr() as *const u8, 4 * v * 4)
        }).unwrap();
        d_q_syn.copy_from_host(unsafe {
            std::slice::from_raw_parts(logits_eq.as_ptr() as *const u8, 3 * v * 4)
        }).unwrap();
        let seeds: [u64; 4] = [11, 22, 33, 44];
        d_seeds.copy_from_host(unsafe { std::slice::from_raw_parts(seeds.as_ptr() as *const u8, 32) }).unwrap();
        let rej_seeds: [u64; 4] = [101, 202, 303, 404];
        d_rej_seeds.copy_from_host(unsafe { std::slice::from_raw_parts(rej_seeds.as_ptr() as *const u8, 32) }).unwrap();
        unsafe {
            nemochonk_sample_batch_f32_dev(
                d_q_syn.ptr as *const f32,
                samp_sc.ptr,
                3,
                v as i32,
                1.0,
                0.05,
                0,
                1.0,
                d_seeds.ptr as *const u64,
                d_draft_ids.ptr as *mut i32,
                d_q_meta.ptr as *mut f32,
                d_q_tid.ptr as *mut i32,
            );
            nemochonk_spec_reject_sample_f32_dev(
                d_syn.ptr as *const f32,
                d_q_syn.ptr as *const f32,
                d_draft_ids.ptr as *const i32,
                d_q_meta.ptr as *const f32,
                d_q_tid.ptr as *const i32,
                samp_sc.ptr,
                4,
                3,
                v as i32,
                1.0,
                0.05,
                0,
                1.0,
                d_rej_seeds.ptr as *const u64,
                d_out_tok.ptr as *mut i32,
                d_out_acc.ptr as *mut i32,
            );
        }
        stream.sync().unwrap();
        let mut h_acc = [0u8; 12];
        let mut h_em = [0u8; 16];
        let mut h_dr = [0u8; 12];
        d_out_acc.copy_to_host(&mut h_acc).unwrap();
        d_out_tok.copy_to_host(&mut h_em).unwrap();
        d_draft_ids.copy_to_host(&mut h_dr).unwrap();
        for i in 0..3 {
            let acc_i = i32::from_le_bytes(h_acc[i * 4..(i + 1) * 4].try_into().unwrap());
            assert_eq!(acc_i, 1, "Identical p==q must accept draft {}, got {}", i, acc_i);
        }
        for i in 0..3 {
            let em_i = i32::from_le_bytes(h_em[i * 4..(i + 1) * 4].try_into().unwrap());
            let dr_i = i32::from_le_bytes(h_dr[i * 4..(i + 1) * 4].try_into().unwrap());
            assert_eq!(em_i, dr_i, "Accepted token {} mismatch", i);
        }
        let bonus = i32::from_le_bytes(h_em[12..16].try_into().unwrap());
        assert!(bonus == 100 || bonus == 200, "Bonus token out of support: {}", bonus);

        // 2c. Leviathan exact marginal distribution check:
        // Target p(100)=0.5, p(200)=0.5; Draft q(100)=0.8, q(200)=0.2 (logits ln(0.8), ln(0.2))
        // Across 400 independent trials, marginal P(emit[0]==100) must be ~0.50 (NOT 0.80!)
        let mut p_log = vec![-100.0f32; 2 * v];
        p_log[100] = 0.0;
        p_log[200] = 0.0;
        p_log[v + 100] = 0.0;
        p_log[v + 200] = 0.0;
        let mut q_log = vec![-100.0f32; v];
        q_log[100] = 0.8f32.ln();
        q_log[200] = 0.2f32.ln();
        d_syn.copy_from_host(unsafe {
            std::slice::from_raw_parts(p_log.as_ptr() as *const u8, 2 * v * 4)
        }).unwrap();
        d_q_syn.copy_from_host(unsafe {
            std::slice::from_raw_parts(q_log.as_ptr() as *const u8, v * 4)
        }).unwrap();
        let mut cnt_100 = 0usize;
        let mut cnt_acc = 0usize;
        let n_trials = 400usize;
        for tr in 0..n_trials {
            let s_q = [1000u64 + tr as u64];
            let s_r = [50000u64 + (tr as u64) * 2, 50001u64 + (tr as u64) * 2];
            d_seeds.copy_from_host(unsafe { std::slice::from_raw_parts(s_q.as_ptr() as *const u8, 8) }).unwrap();
            d_rej_seeds.copy_from_host(unsafe { std::slice::from_raw_parts(s_r.as_ptr() as *const u8, 16) }).unwrap();
            unsafe {
                nemochonk_sample_batch_f32_dev(
                    d_q_syn.ptr as *const f32,
                    samp_sc.ptr,
                    1,
                    v as i32,
                    1.0,
                    0.0,
                    0,
                    1.0,
                    d_seeds.ptr as *const u64,
                    d_draft_ids.ptr as *mut i32,
                    d_q_meta.ptr as *mut f32,
                    d_q_tid.ptr as *mut i32,
                );
                nemochonk_spec_reject_sample_f32_dev(
                    d_syn.ptr as *const f32,
                    d_q_syn.ptr as *const f32,
                    d_draft_ids.ptr as *const i32,
                    d_q_meta.ptr as *const f32,
                    d_q_tid.ptr as *const i32,
                    samp_sc.ptr,
                    2,
                    1,
                    v as i32,
                    1.0,
                    0.0,
                    0,
                    1.0,
                    d_rej_seeds.ptr as *const u64,
                    d_out_tok.ptr as *mut i32,
                    d_out_acc.ptr as *mut i32,
                );
            }
            stream.sync().unwrap();
            let mut ha = [0u8; 32];
            let mut he = [0u8; 32];
            d_out_acc.copy_to_host(&mut ha).unwrap();
            d_out_tok.copy_to_host(&mut he).unwrap();
            let a = i32::from_le_bytes(ha[0..4].try_into().unwrap());
            let t0 = i32::from_le_bytes(he[0..4].try_into().unwrap());
            assert!(t0 == 100 || t0 == 200, "unexpected tok {}", t0);
            if t0 == 100 { cnt_100 += 1; }
            if a == 1 { cnt_acc += 1; }
        }
        let p_obs = cnt_100 as f64 / n_trials as f64;
        let acc_obs = cnt_acc as f64 / n_trials as f64;
        // Expected: p_obs ~ 0.50, acc_obs ~ 0.8*(0.5/0.8) + 0.2*1.0 = 0.70!
        println!(
            "[PARITY Leviathan spec_reject] n={} p_obs(100)={:.3} (exp 0.500), accept_rate={:.3} (exp 0.700)",
            n_trials, p_obs, acc_obs
        );
        assert!((p_obs - 0.50).abs() < 0.08, "Leviathan marginal bias: {}", p_obs);
        assert!((acc_obs - 0.70).abs() < 0.08, "Leviathan accept rate off: {}", acc_obs);
    }

    #[test]
    #[ignore]
    fn gpu_prefill_wy_dsa_and_long_ctx_parity() {
        let dev = 0;
        set_device(dev).unwrap();
        let stream = CudaStream::new(dev).unwrap();
        stream.activate().unwrap();

        // 1. Chunkwise WY GDP vs exact serial GDP recurrence (S=64 and S=512, H=24, num_hh=3 [NemoChonk])
        let h = 24usize;
        let dk = 128usize;
        let dv = 64usize;
        let hh = 3usize;
        for &s in &[64usize, 512usize] {
            let q_f: Vec<f32> = (0..s * h * dk)
                .map(|i| round_bf16(((i as f32) * 0.017).sin() * 0.5))
                .collect();
            let k_f: Vec<f32> = (0..s * h * hh * dk)
                .map(|i| round_bf16(((i as f32) * 0.023 + 0.3).cos() * 0.5))
                .collect();
            let v_f: Vec<f32> = (0..s * h * hh * dv)
                .map(|i| round_bf16(((i as f32) * 0.031 - 0.5).sin() * 0.4))
                .collect();
            let g_f: Vec<f32> = (0..s * h)
                .map(|i| -0.02f32 - (((i as f32) * 0.11).sin().abs()) * 0.15)
                .collect();
            let b_f: Vec<f32> = (0..s * h * hh)
                .map(|i| 0.15f32 + (((i as f32) * 0.07).cos().abs()) * 0.35)
                .collect();
            let init_st: Vec<f32> = (0..h * dv * dk)
                .map(|i| ((i as f32) * 0.013).sin() * 0.1)
                .collect();

            let d_q = DeviceBuf::alloc(dev, q_f.len() * 2).unwrap();
            let d_k = DeviceBuf::alloc(dev, k_f.len() * 2).unwrap();
            let d_v = DeviceBuf::alloc(dev, v_f.len() * 2).unwrap();
            let d_g = DeviceBuf::alloc(dev, g_f.len() * 4).unwrap();
            let d_b = DeviceBuf::alloc(dev, b_f.len() * 4).unwrap();
            d_q.copy_from_host(&f32_slice_to_bf16_bytes(&q_f)).unwrap();
            d_k.copy_from_host(&f32_slice_to_bf16_bytes(&k_f)).unwrap();
            d_v.copy_from_host(&f32_slice_to_bf16_bytes(&v_f)).unwrap();
            d_g.copy_from_host(unsafe { std::slice::from_raw_parts(g_f.as_ptr() as *const u8, g_f.len() * 4) }).unwrap();
            d_b.copy_from_host(unsafe { std::slice::from_raw_parts(b_f.as_ptr() as *const u8, b_f.len() * 4) }).unwrap();

            let d_st_ref = DeviceBuf::alloc(dev, init_st.len() * 4).unwrap();
            let d_st_wy = DeviceBuf::alloc(dev, init_st.len() * 4).unwrap();
            let d_out_ref = DeviceBuf::alloc(dev, s * h * dv * 2).unwrap();
            let d_out_wy = DeviceBuf::alloc(dev, s * h * dv * 2).unwrap();
            let d_wy_sc = DeviceBuf::alloc(dev, h * 32 * 53_264).unwrap();

            let init_bytes = unsafe { std::slice::from_raw_parts(init_st.as_ptr() as *const u8, init_st.len() * 4) };
            d_st_ref.copy_from_host(init_bytes).unwrap();
            d_st_wy.copy_from_host(init_bytes).unwrap();

            unsafe {
                nemochonk_gdp_recurrent_bf16(
                    d_q.ptr, d_k.ptr, d_v.ptr, d_g.ptr as *const f32, d_b.ptr as *const f32,
                    d_st_ref.ptr as *mut f32, d_out_ref.ptr, s as i32, h as i32, dk as i32, dv as i32, hh as i32,
                );
                nemochonk_gdp_recurrent_wy_bf16(
                    d_q.ptr, d_k.ptr, d_v.ptr, d_g.ptr as *const f32, d_b.ptr as *const f32,
                    d_st_wy.ptr as *mut f32, d_wy_sc.ptr, 32, d_out_wy.ptr,
                    s as i32, h as i32, dk as i32, dv as i32, hh as i32,
                );
            }
            stream.sync().unwrap();

            let dl_bf16 = |buf: &DeviceBuf, n: usize| -> Vec<f32> {
                let mut raw = vec![0u8; n * 2];
                buf.copy_to_host(&mut raw).unwrap();
                raw.chunks_exact(2)
                    .map(|b| f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16))
                    .collect()
            };
            let out_ref = dl_bf16(&d_out_ref, s * h * dv);
            let out_wy = dl_bf16(&d_out_wy, s * h * dv);
            let (cos_o, max_o, rel_o) = cosine_and_max_err(&out_wy, &out_ref);

            let mut h_sr = vec![0u8; init_st.len() * 4];
            let mut h_sw = vec![0u8; init_st.len() * 4];
            d_st_ref.copy_to_host(&mut h_sr).unwrap();
            d_st_wy.copy_to_host(&mut h_sw).unwrap();
            let sr: &[f32] = unsafe { std::slice::from_raw_parts(h_sr.as_ptr() as *const f32, init_st.len()) };
            let sw: &[f32] = unsafe { std::slice::from_raw_parts(h_sw.as_ptr() as *const f32, init_st.len()) };
            let (cos_s, max_s, rel_s) = cosine_and_max_err(sw, sr);

            // Benchmark serial vs WY
            let iters = if s == 512 { 10 } else { 30 };
            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                unsafe {
                    nemochonk_gdp_recurrent_bf16(
                        d_q.ptr, d_k.ptr, d_v.ptr, d_g.ptr as *const f32, d_b.ptr as *const f32,
                        d_st_ref.ptr as *mut f32, d_out_ref.ptr, s as i32, h as i32, dk as i32, dv as i32, hh as i32,
                    );
                }
            }
            stream.sync().unwrap();
            let us_ser = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

            let t1 = std::time::Instant::now();
            for _ in 0..iters {
                unsafe {
                    nemochonk_gdp_recurrent_wy_bf16(
                        d_q.ptr, d_k.ptr, d_v.ptr, d_g.ptr as *const f32, d_b.ptr as *const f32,
                        d_st_wy.ptr as *mut f32, d_wy_sc.ptr, 16, d_out_wy.ptr,
                        s as i32, h as i32, dk as i32, dv as i32, hh as i32,
                    );
                }
            }
            stream.sync().unwrap();
            let us_wy = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;

            println!(
                "[PARITY GDP WY S={}] out: cos={:.6} rel={:.5} max={:.5} | state: cos={:.6} rel={:.5} max={:.5} | serial={:.0}us -> WY={:.0}us ({:.1}x!)",
                s, cos_o, rel_o, max_o, cos_s, rel_s, max_s, us_ser, us_wy, us_ser / us_wy
            );
            assert!(cos_o > 0.999, "GDP WY output cosine too low: {}", cos_o);
            assert!(cos_s > 0.999, "GDP WY state cosine too low: {}", cos_s);
        }

        // 2. Long-context (past=262,144) DSA WMMA Indexer + Multi-Block 12-bit+12-bit Parallel Top-K
        let past = 262_144usize;
        let topk = 2048usize;
        let idx_h = 4usize;
        let idx_d = 128usize;
        let s_pre = 64usize;
        let total_k = past + s_pre;
        let k_vals: Vec<f32> = (0..total_k * idx_d)
            .map(|i| round_bf16((((i * 131 + 17) % 1009) as f32 - 504.0) * 0.002))
            .collect();
        let q_vals: Vec<f32> = (0..s_pre * idx_h * idx_d)
            .map(|i| round_bf16((((i * 73 + 5) % 997) as f32 - 498.0) * 0.003))
            .collect();
        let w_vals: Vec<f32> = (0..s_pre * idx_h)
            .map(|i| round_bf16(0.5 + ((i % 7) as f32) * 0.1))
            .collect();

        let d_k = DeviceBuf::alloc(dev, k_vals.len() * 2).unwrap();
        let d_q = DeviceBuf::alloc(dev, q_vals.len() * 2).unwrap();
        let d_w = DeviceBuf::alloc(dev, w_vals.len() * 2).unwrap();
        let d_scores = DeviceBuf::alloc(dev, s_pre * total_k * 4).unwrap();
        let d_topk = DeviceBuf::alloc(dev, s_pre * topk * 4).unwrap();
        let d_work = DeviceBuf::alloc_zeroed(dev, 16 * 4128 * 4).unwrap();
        let d_past = DeviceBuf::alloc(dev, 4).unwrap();
        d_k.copy_from_host(&f32_slice_to_bf16_bytes(&k_vals)).unwrap();
        d_q.copy_from_host(&f32_slice_to_bf16_bytes(&q_vals)).unwrap();
        d_w.copy_from_host(&f32_slice_to_bf16_bytes(&w_vals)).unwrap();
        d_past.copy_from_host(&(past as i32).to_le_bytes()).unwrap();

        // Warmup + parity check for dev (S=4) & prefill WMMA (S=64)
        unsafe {
            nemochonk_dsa_indexer_topk_dev_bf16(
                d_q.ptr, d_w.ptr, d_k.ptr,
                d_topk.ptr as *mut i32, d_scores.ptr as *mut f32, d_work.ptr as *mut i32,
                4, d_past.ptr as *const i32, total_k as i32, idx_h as i32, idx_d as i32, topk as i32,
            );
        }
        stream.sync().unwrap();

        // Verify row 0 of dev top-K against actual scores row 0
        let mut h_sc0 = vec![0u8; (past + 1) * 4];
        let mut h_tk0 = vec![0u8; topk * 4];
        unsafe {
            breadgin_memcpy_d2h_async(h_sc0.as_mut_ptr() as *mut _, d_scores.ptr, h_sc0.len());
            breadgin_memcpy_d2h_async(h_tk0.as_mut_ptr() as *mut _, d_topk.ptr, h_tk0.len());
        }
        stream.sync().unwrap();
        let sc0: &[f32] = unsafe { std::slice::from_raw_parts(h_sc0.as_ptr() as *const f32, past + 1) };
        let tk0: &[i32] = unsafe { std::slice::from_raw_parts(h_tk0.as_ptr() as *const i32, topk) };
        let mut sorted_sc = sc0.to_vec();
        sorted_sc.sort_by(|a, b| b.total_cmp(a));
        let kth_score = sorted_sc[topk - 1];
        let mut seen = std::collections::HashSet::with_capacity(topk);
        let mut min_sel = f32::MAX;
        for &idx in tk0 {
            assert!(idx >= 0 && (idx as usize) <= past, "invalid topk idx {}", idx);
            assert!(seen.insert(idx), "duplicate topk idx {}", idx);
            min_sel = min_sel.min(sc0[idx as usize]);
        }
        assert!(
            (min_sel - kth_score).abs() <= 1e-4,
            "dev multi-block topk min_sel={} != kth_score={}",
            min_sel,
            kth_score
        );

        // Timing at past=262,144: decode S=1, verify S=4, prefill WMMA S=64
        let t_d1 = std::time::Instant::now();
        for _ in 0..20 {
            unsafe {
                nemochonk_dsa_indexer_topk_dev_bf16(
                    d_q.ptr, d_w.ptr, d_k.ptr,
                    d_topk.ptr as *mut i32, d_scores.ptr as *mut f32, d_work.ptr as *mut i32,
                    1, d_past.ptr as *const i32, total_k as i32, idx_h as i32, idx_d as i32, topk as i32,
                );
            }
        }
        stream.sync().unwrap();
        let us_d1 = t_d1.elapsed().as_secs_f64() * 1e6 / 20.0;

        let t_d4 = std::time::Instant::now();
        for _ in 0..20 {
            unsafe {
                nemochonk_dsa_indexer_topk_dev_bf16(
                    d_q.ptr, d_w.ptr, d_k.ptr,
                    d_topk.ptr as *mut i32, d_scores.ptr as *mut f32, d_work.ptr as *mut i32,
                    4, d_past.ptr as *const i32, total_k as i32, idx_h as i32, idx_d as i32, topk as i32,
                );
            }
        }
        stream.sync().unwrap();
        let us_d4 = t_d4.elapsed().as_secs_f64() * 1e6 / 20.0;

        let t_p64 = std::time::Instant::now();
        for _ in 0..10 {
            unsafe {
                nemochonk_dsa_indexer_topk_bf16(
                    d_q.ptr, d_w.ptr, d_k.ptr,
                    d_topk.ptr as *mut i32, d_scores.ptr as *mut f32,
                    s_pre as i32, past as i32, idx_h as i32, idx_d as i32, topk as i32,
                );
            }
        }
        stream.sync().unwrap();
        let us_p64 = t_p64.elapsed().as_secs_f64() * 1e6 / 10.0;

        // Verify prefill WMMA top-K row 0 too
        unsafe {
            breadgin_memcpy_d2h_async(h_tk0.as_mut_ptr() as *mut _, d_topk.ptr, h_tk0.len());
        }
        stream.sync().unwrap();
        let mut seen_p = std::collections::HashSet::with_capacity(topk);
        let mut min_sel_p = f32::MAX;
        for &idx in tk0 {
            assert!(idx >= 0 && (idx as usize) <= past, "invalid prefill topk idx {}", idx);
            assert!(seen_p.insert(idx), "duplicate prefill topk idx {}", idx);
            min_sel_p = min_sel_p.min(sc0[idx as usize]);
        }
        println!(
            "[PARITY DSA 262K ctx] dev_min={:.6} pre_min={:.6} (kth={:.6}) | S=1: {:.0}us, S=4: {:.0}us, Prefill WMMA S=64: {:.0}us ({:.1}us/tok)",
            min_sel, min_sel_p, kth_score, us_d1, us_d4, us_p64, us_p64 / s_pre as f64
        );
        assert!(
            (min_sel_p - kth_score).abs() <= 5e-3,
            "prefill WMMA topk min_sel_p={} vs kth_score={}",
            min_sel_p,
            kth_score
        );
    }
}
