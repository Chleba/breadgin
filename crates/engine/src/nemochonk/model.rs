//! NemoChonk-Nano-95B native SM 8.0 GPU weight loader, per-block forward pass,
//! and stage runner (native packed MXFP4 routed experts + BF16 dense/attn/GDP).

use crate::nemochonk::config::{
    BlockFfnKind, BlockMixerKind, DecoderBlockSpec, NemoChonkConfig,
};
use crate::nemochonk::vision::NemoChonkVision;
use crate::nemochonk::weights::SlotPlan;
use crate::safetensors::TensorMeta;
use glm5_kernels::*;
use memmap2::Mmap;
use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
use std::fs::File;
use std::path::{Path, PathBuf};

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

    /// Direct zero-copy H2D upload of a BF16 tensor (verifying dtype == BF16).
    pub fn upload_bf16(&self, dev: i32, name: &str) -> Result<DeviceBuf, String> {
        let (bytes, meta) = self.get_bytes(name)?;
        if meta.dtype != "BF16" {
            return Err(format!("tensor '{}' dtype {} != BF16", name, meta.dtype));
        }
        DeviceBuf::from_bytes(dev, bytes)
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
    pub wq: DeviceBuf,       // [3072, 3072] BF16
    pub wk: DeviceBuf,       // [9216, 3072] BF16
    pub wv: DeviceBuf,       // [4608, 3072] BF16
    pub wo_gate: DeviceBuf,  // [1536, 3072] BF16
    pub wo: DeviceBuf,       // [3072, 1536] BF16
    pub w_decay: DeviceBuf,  // [24, 3072] BF16
    pub w_beta: DeviceBuf,   // [72, 3072] BF16
    pub q_conv1d: DeviceBuf, // [3072, 4] BF16
    pub k_conv1d: DeviceBuf, // [9216, 4] BF16
    pub v_conv1d: DeviceBuf, // [4608, 4] BF16
    pub a_log: DeviceBuf,    // [24] BF16
    pub dt_bias: DeviceBuf,  // [24] BF16
    pub o_norm: DeviceBuf,   // [1536] BF16
}

impl GdpWeights {
    fn load(shards: &ConsolidatedShards, dev: i32, slot: usize) -> Result<Self, String> {
        let p = format!("layers.{}.attention", slot);
        Ok(Self {
            wq: shards.upload_bf16(dev, &format!("{}.wq.weight", p))?,
            wk: shards.upload_bf16(dev, &format!("{}.wk.weight", p))?,
            wv: shards.upload_bf16(dev, &format!("{}.wv.weight", p))?,
            wo_gate: shards.upload_bf16(dev, &format!("{}.wo_gate.weight", p))?,
            wo: shards.upload_bf16(dev, &format!("{}.wo.weight", p))?,
            w_decay: shards.upload_bf16(dev, &format!("{}.w_decay.weight", p))?,
            w_beta: shards.upload_bf16(dev, &format!("{}.w_beta.weight", p))?,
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
    pub wq: DeviceBuf,             // [4096, 3072] BF16
    pub wk: DeviceBuf,             // [256, 3072] BF16
    pub wv: DeviceBuf,             // [256, 3072] BF16
    pub wo: DeviceBuf,             // [3072, 4096] BF16
    pub idx_q_norm_w: DeviceBuf,   // [3072] BF16
    pub idx_q_norm_b: DeviceBuf,   // [3072] BF16
    pub idx_wq_b: DeviceBuf,       // [512, 3072] BF16
    pub idx_wk: DeviceBuf,         // [128, 3072] BF16
    pub idx_k_norm_w: DeviceBuf,   // [128] BF16
    pub idx_k_norm_b: DeviceBuf,   // [128] BF16
    pub idx_weights_proj: DeviceBuf, // [4, 3072] BF16
}

impl DsaMqaWeights {
    fn load(shards: &ConsolidatedShards, dev: i32, slot: usize) -> Result<Self, String> {
        Self::load_prefix(shards, dev, &format!("layers.{}.attention", slot))
    }

    pub fn load_prefix(shards: &ConsolidatedShards, dev: i32, p: &str) -> Result<Self, String> {
        Ok(Self {
            wq: shards.upload_bf16(dev, &format!("{}.wq.weight", p))?,
            wk: shards.upload_bf16(dev, &format!("{}.wk.weight", p))?,
            wv: shards.upload_bf16(dev, &format!("{}.wv.weight", p))?,
            wo: shards.upload_bf16(dev, &format!("{}.wo.weight", p))?,
            idx_q_norm_w: shards.upload_bf16(dev, &format!("{}.indexer.q_input_norm.weight", p))?,
            idx_q_norm_b: shards.upload_bf16(dev, &format!("{}.indexer.q_input_norm.bias", p))?,
            idx_wq_b: shards.upload_bf16(dev, &format!("{}.indexer.wq_b.weight", p))?,
            idx_wk: shards.upload_bf16(dev, &format!("{}.indexer.wk.weight", p))?,
            idx_k_norm_w: shards.upload_bf16(dev, &format!("{}.indexer.k_norm.weight", p))?,
            idx_k_norm_b: shards.upload_bf16(dev, &format!("{}.indexer.k_norm.bias", p))?,
            idx_weights_proj: shards
                .upload_bf16(dev, &format!("{}.indexer.weights_proj.weight", p))?,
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
            BlockMixerKind::Gdp => MixerWeights::Gdp(GdpWeights::load(shards, dev, s)?),
            BlockMixerKind::FullDsa => MixerWeights::Dsa(DsaMqaWeights::load(shards, dev, s)?),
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

pub const MTP_DEPTH: usize = 3;
pub const MTP_VERIFY_TOKENS: usize = MTP_DEPTH + 1;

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
        let dsa = DsaMqaWeights::load_prefix(shards, dev, &format!("{}.attention", p))?;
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
    pub d_tok_ids: DeviceBuf,   // [max_tokens] I32
    pub emb_raw: DeviceBuf,     // [max_tokens, 3072] BF16
    pub emb_norm: DeviceBuf,    // [max_tokens, 3072] BF16
    pub h_norm: DeviceBuf,      // [max_tokens, 3072] BF16
    pub cat_eh: DeviceBuf,      // [max_tokens, 6144] BF16
    pub residual: DeviceBuf,    // [max_tokens, 3072] BF16
    pub out_h: DeviceBuf,       // [max_tokens, 3072] BF16
    pub h_carry: DeviceBuf,     // [1, 3072] BF16 (last target H carried across chunks / draft steps)
    pub d_mtp_past: DeviceBuf,  // [2] I32 device scalars for draft steps 1 & 2 CUDA Graph
}

impl MtpScratch {
    pub fn new(dev: i32, max_tokens: usize, cfg: &NemoChonkConfig) -> Result<Self, String> {
        let t = max_tokens.max(MTP_VERIFY_TOKENS);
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
            d_mtp_past: DeviceBuf::alloc_zeroed(dev, 8)?,
        })
    }
}

pub struct MtpSlotState {
    pub dsa: DsaMqaLayerState,
    pub past_len: usize,
    pub h_last_target: DeviceBuf, // [1, 3072] BF16 last committed target H (preserved per slot!)
    pub h_verify: DeviceBuf,      // [MTP_VERIFY_TOKENS, 3072] BF16 per-slot verify H (safe under parallel requests!)
    pub graph_s1_draft: Option<CudaGraphExec>,
}

impl MtpSlotState {
    pub fn new(dev: i32, max_seq: usize, cfg: &NemoChonkConfig) -> Result<Self, String> {
        Ok(Self {
            dsa: DsaMqaLayerState::new(dev, max_seq, cfg)?,
            past_len: 0,
            h_last_target: DeviceBuf::alloc_zeroed(dev, cfg.dim * 2)?,
            h_verify: DeviceBuf::alloc_zeroed(dev, MTP_VERIFY_TOKENS * cfg.dim * 2)?,
            graph_s1_draft: None,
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
    // Speculative step snapshots [MTP_VERIFY_TOKENS, ...] for O(1) GDP rollback
    pub conv_q_hist: DeviceBuf, // [4, 3072, 4] BF16
    pub conv_k_hist: DeviceBuf, // [4, 9216, 4] BF16
    pub conv_v_hist: DeviceBuf, // [4, 4608, 4] BF16
    pub ssm_hist: DeviceBuf,    // [4, 24, 64, 128] F32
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
            conv_q_hist: DeviceBuf::alloc_zeroed(dev, MTP_VERIFY_TOKENS * q_dim * k_len * 2)?,
            conv_k_hist: DeviceBuf::alloc_zeroed(dev, MTP_VERIFY_TOKENS * k_dim * k_len * 2)?,
            conv_v_hist: DeviceBuf::alloc_zeroed(dev, MTP_VERIFY_TOKENS * v_dim * k_len * 2)?,
            ssm_hist: DeviceBuf::alloc_zeroed(dev, MTP_VERIFY_TOKENS * state_elems * 4)?,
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
    /// Per-slot captured CUDA Graph for S=4 MTP verify (stages 0..2, or stage 3 logits)
    pub graph_s4_verify_logits: Option<CudaGraphExec>,
    /// Per-slot captured CUDA Graph for S=4 MTP verify + device argmax[4] (stage 3 greedy)
    pub graph_s4_verify_argmax: Option<CudaGraphExec>,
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
            graph_s4_verify_logits: None,
            graph_s4_verify_argmax: None,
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

    // DSA scratch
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
    pub dsa_split_f32: DeviceBuf,  // [4, 16, 8, 258] F32 (Split-K MQA for S <= 4)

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

        // Cap indexer score buffer to <= 64 MiB (e.g. 16 queries @ 1M ctx = 64 MiB)
        let idx_score_tile = ((64 * 1024 * 1024) / (max_seq.max(1) * 4)).clamp(1, t);

        Ok(Self {
            max_tokens: t,
            max_seq,
            idx_score_tile,
            mixer_in: DeviceBuf::alloc(dev, t * d * 2)?,
            shortcut_in: DeviceBuf::alloc(dev, t * d * 2)?,
            ffn_in: DeviceBuf::alloc(dev, t * d * 2)?,
            sublayer_out: DeviceBuf::alloc(dev, t * d * 2)?,
            extra_out: DeviceBuf::alloc(dev, t * d * 2)?,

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
            dsa_split_f32: DeviceBuf::alloc(dev, 4 * cfg.n_heads * 8 * (cfg.head_dim + 2) * 4)?,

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
    run_block_forward_inner(cublas, block, state, sc, streams_bf16, s, past_len, None, None, cfg)
}

/// CUDA-Graph-safe block forward reading `past_len` from device scalar `d_past_len` (S <= sc.idx_score_tile).
pub fn run_block_forward_dev(
    cublas: &CublasHandle,
    block: &BlockWeights,
    state: &BlockState,
    sc: &NemoChonkScratch,
    streams_bf16: &DeviceBuf,
    s: usize,
    d_past_len: &DeviceBuf,
    cfg: &NemoChonkConfig,
) -> Result<(), String> {
    run_block_forward_inner(cublas, block, state, sc, streams_bf16, s, 0, Some(d_past_len), None, cfg)
}

/// CUDA-Graph-safe speculative verify block forward (S = MTP_VERIFY_TOKENS = 4):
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
    cfg: &NemoChonkConfig,
) -> Result<(), String> {
    run_block_forward_inner(
        cublas,
        block,
        state,
        sc,
        streams_bf16,
        s,
        0,
        Some(d_past_len),
        Some(d_prev_accept),
        cfg,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_block_forward_inner(
    cublas: &CublasHandle,
    block: &BlockWeights,
    state: &BlockState,
    sc: &NemoChonkScratch,
    streams_bf16: &DeviceBuf, // [S, 3, 3072] BF16 (mutated in place)
    s: usize,
    past_len: usize,
    d_past_len: Option<&DeviceBuf>,
    d_prev_accept: Option<&DeviceBuf>,
    cfg: &NemoChonkConfig,
) -> Result<(), String> {
    let s_i = s as i32;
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

    // 2. Mixer (GDP or DSA Sparse MQA) -> sc.sublayer_out [S, 3072]
    match (&block.mixer, state) {
        (MixerWeights::Gdp(w), BlockState::Gdp(st)) => {
            run_gdp_forward(cublas, w, st, sc, s, d_prev_accept, cfg)?;
        }
        (MixerWeights::Dsa(w), BlockState::Dsa(st)) => {
            run_dsa_mqa_forward(cublas, w, st, sc, s, past_len, d_past_len, cfg)?;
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
                    glm5_linear_bf16(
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
                    glm5_linear_bf16(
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

            // Router logits [S, 512] FP32 from pre-mixer sc.shortcut_in
            check(
                unsafe {
                    glm5_linear_bf16_to_f32(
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
                    glm5_moe_router_topk_hist(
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
                    glm5_linear_bf16(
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
                    glm5_rmsnorm_bf16(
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
                    glm5_linear_bf16(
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

            // Shared expert: ffn_in [S, 3072] -> [S, 4096] -> clamped_relu2 -> [S, 3072]
            check(
                unsafe {
                    glm5_linear_bf16(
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
                    glm5_linear_bf16(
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

    Ok(())
}

fn run_gdp_forward(
    cublas: &CublasHandle,
    w: &GdpWeights,
    st: &GdpLayerState,
    sc: &NemoChonkScratch,
    s: usize,
    d_prev_accept: Option<&DeviceBuf>,
    cfg: &NemoChonkConfig,
) -> Result<(), String> {
    let s_i = s as i32;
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

    // Input projections
    check(
        unsafe { glm5_linear_bf16(cublas.raw, sc.mixer_in.ptr, w.wq.ptr, sc.gdp_q_raw.ptr, s_i, q_dim, d_i) },
        "nc_gdp_wq",
    )?;
    check(
        unsafe { glm5_linear_bf16(cublas.raw, sc.mixer_in.ptr, w.wk.ptr, sc.gdp_k_raw.ptr, s_i, k_dim, d_i) },
        "nc_gdp_wk",
    )?;
    check(
        unsafe { glm5_linear_bf16(cublas.raw, sc.mixer_in.ptr, w.wv.ptr, sc.gdp_v_raw.ptr, s_i, v_dim, d_i) },
        "nc_gdp_wv",
    )?;
    check(
        unsafe { glm5_linear_bf16(cublas.raw, sc.mixer_in.ptr, w.wo_gate.ptr, sc.gdp_gate.ptr, s_i, o_dim, d_i) },
        "nc_gdp_wo_gate",
    )?;
    check(
        unsafe { glm5_linear_bf16(cublas.raw, sc.mixer_in.ptr, w.w_decay.ptr, sc.gdp_decay_raw.ptr, s_i, h_i, d_i) },
        "nc_gdp_w_decay",
    )?;
    check(
        unsafe { glm5_linear_bf16(cublas.raw, sc.mixer_in.ptr, w.w_beta.ptr, sc.gdp_beta_raw.ptr, s_i, h_i * hh_i, d_i) },
        "nc_gdp_w_beta",
    )?;

    // Independent causal conv1d + SiLU on Q, K, V (widths differ: 3072 / 9216 / 4608)
    if let Some(d_pa) = d_prev_accept {
        check(
            unsafe {
                glm5_causal_conv1d_silu_spec_d_bf16(
                    sc.gdp_q_raw.ptr,
                    w.q_conv1d.ptr,
                    st.conv_q.ptr,
                    st.conv_q_hist.ptr,
                    d_pa.ptr as *const i32,
                    sc.gdp_q.ptr,
                    s_i,
                    q_dim,
                    kconv_i,
                )
            },
            "nc_gdp_conv_q_spec",
        )?;
        check(
            unsafe {
                glm5_causal_conv1d_silu_spec_d_bf16(
                    sc.gdp_k_raw.ptr,
                    w.k_conv1d.ptr,
                    st.conv_k.ptr,
                    st.conv_k_hist.ptr,
                    d_pa.ptr as *const i32,
                    sc.gdp_k.ptr,
                    s_i,
                    k_dim,
                    kconv_i,
                )
            },
            "nc_gdp_conv_k_spec",
        )?;
        check(
            unsafe {
                glm5_causal_conv1d_silu_spec_d_bf16(
                    sc.gdp_v_raw.ptr,
                    w.v_conv1d.ptr,
                    st.conv_v.ptr,
                    st.conv_v_hist.ptr,
                    d_pa.ptr as *const i32,
                    sc.gdp_v.ptr,
                    s_i,
                    v_dim,
                    kconv_i,
                )
            },
            "nc_gdp_conv_v_spec",
        )?;
    } else {
        check(
            unsafe {
                glm5_causal_conv1d_silu_bf16(sc.gdp_q_raw.ptr, w.q_conv1d.ptr, st.conv_q.ptr, sc.gdp_q.ptr, s_i, q_dim, kconv_i)
            },
            "nc_gdp_conv_q",
        )?;
        check(
            unsafe {
                glm5_causal_conv1d_silu_bf16(sc.gdp_k_raw.ptr, w.k_conv1d.ptr, st.conv_k.ptr, sc.gdp_k.ptr, s_i, k_dim, kconv_i)
            },
            "nc_gdp_conv_k",
        )?;
        check(
            unsafe {
                glm5_causal_conv1d_silu_bf16(sc.gdp_v_raw.ptr, w.v_conv1d.ptr, st.conv_v.ptr, sc.gdp_v.ptr, s_i, v_dim, kconv_i)
            },
            "nc_gdp_conv_v",
        )?;
    }

    // FP32 gates + 3-Householder register-resident recurrence
    check(
        unsafe {
            nemochonk_gdp_gates_f32(
                sc.gdp_decay_raw.ptr,
                sc.gdp_beta_raw.ptr,
                w.a_log.ptr,
                w.dt_bias.ptr,
                sc.gdp_g_f32.ptr as *mut f32,
                sc.gdp_beta_f32.ptr as *mut f32,
                s_i,
                h_i,
                hh_i,
                0,
                0.0,
            )
        },
        "nc_gdp_gates",
    )?;
    if let Some(d_pa) = d_prev_accept {
        check(
            unsafe {
                nemochonk_gdp_recurrent_spec_d_bf16(
                    sc.gdp_q.ptr,
                    sc.gdp_k.ptr,
                    sc.gdp_v.ptr,
                    sc.gdp_g_f32.ptr as *const f32,
                    sc.gdp_beta_f32.ptr as *const f32,
                    st.ssm_state.ptr as *mut f32,
                    st.ssm_hist.ptr as *mut f32,
                    d_pa.ptr as *const i32,
                    sc.gdp_out.ptr,
                    s_i,
                    h_i,
                    dk_i,
                    dv_i,
                    hh_i,
                )
            },
            "nc_gdp_recurrent_spec",
        )?;
    } else {
        check(
            unsafe {
                nemochonk_gdp_recurrent_bf16(
                    sc.gdp_q.ptr,
                    sc.gdp_k.ptr,
                    sc.gdp_v.ptr,
                    sc.gdp_g_f32.ptr as *const f32,
                    sc.gdp_beta_f32.ptr as *const f32,
                    st.ssm_state.ptr as *mut f32,
                    sc.gdp_out.ptr,
                    s_i,
                    h_i,
                    dk_i,
                    dv_i,
                    hh_i,
                )
            },
            "nc_gdp_recurrent",
        )?;
    }

    // Mamba2 gated RMSNorm (`norm_before_gate=False`, SiLU, per-channel `[1536]` weight) + wo
    check(
        unsafe {
            nemochonk_rmsnorm_gated_mamba2_bf16(
                sc.gdp_out.ptr,
                sc.gdp_gate.ptr,
                w.o_norm.ptr,
                sc.gdp_normed.ptr,
                s_i,
                h_i,
                dv_i,
                rms_eps,
            )
        },
        "nc_gdp_o_norm",
    )?;
    check(
        unsafe {
            glm5_linear_bf16(cublas.raw, sc.gdp_normed.ptr, w.wo.ptr, sc.sublayer_out.ptr, s_i, d_i, o_dim)
        },
        "nc_gdp_wo",
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_dsa_mqa_forward(
    cublas: &CublasHandle,
    w: &DsaMqaWeights,
    st: &DsaMqaLayerState,
    sc: &NemoChonkScratch,
    s: usize,
    past_len: usize,
    d_past_len: Option<&DeviceBuf>,
    cfg: &NemoChonkConfig,
) -> Result<(), String> {
    let s_i = s as i32;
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

    if past_len + s > st.max_seq {
        return Err(format!(
            "DSA KV cache overflow: past_len={} + s={} > max_seq={}",
            past_len, s, st.max_seq
        ));
    }

    // Main QKV projections
    check(
        unsafe { glm5_linear_bf16(cublas.raw, sc.mixer_in.ptr, w.wq.ptr, sc.dsa_q.ptr, s_i, q_dim, d_i) },
        "nc_dsa_wq",
    )?;
    check(
        unsafe { glm5_linear_bf16(cublas.raw, sc.mixer_in.ptr, w.wk.ptr, sc.dsa_k.ptr, s_i, kv_dim, d_i) },
        "nc_dsa_wk",
    )?;
    check(
        unsafe { glm5_linear_bf16(cublas.raw, sc.mixer_in.ptr, w.wv.ptr, sc.dsa_v.ptr, s_i, kv_dim, d_i) },
        "nc_dsa_wv",
    )?;

    // Lightning Indexer Q, K (with LayerNorm+bias), and head weights
    check(
        unsafe {
            glm5_layernorm_bf16(
                sc.mixer_in.ptr,
                w.idx_q_norm_w.ptr,
                w.idx_q_norm_b.ptr,
                sc.dsa_idx_q_in.ptr,
                s_i,
                d_i,
                idx_eps,
            )
        },
        "nc_dsa_idx_q_norm",
    )?;
    check(
        unsafe {
            glm5_linear_bf16(cublas.raw, sc.dsa_idx_q_in.ptr, w.idx_wq_b.ptr, sc.dsa_idx_q.ptr, s_i, idx_q_dim, d_i)
        },
        "nc_dsa_idx_wq_b",
    )?;
    check(
        unsafe {
            glm5_linear_bf16(cublas.raw, sc.mixer_in.ptr, w.idx_wk.ptr, sc.dsa_idx_k_raw.ptr, s_i, idx_d, d_i)
        },
        "nc_dsa_idx_wk",
    )?;
    check(
        unsafe {
            glm5_layernorm_bf16(
                sc.dsa_idx_k_raw.ptr,
                w.idx_k_norm_w.ptr,
                w.idx_k_norm_b.ptr,
                sc.dsa_idx_k.ptr,
                s_i,
                idx_d,
                idx_eps,
            )
        },
        "nc_dsa_idx_k_norm",
    )?;
    check(
        unsafe {
            glm5_linear_bf16(cublas.raw, sc.mixer_in.ptr, w.idx_weights_proj.ptr, sc.dsa_idx_w.ptr, s_i, idx_h, d_i)
        },
        "nc_dsa_idx_w",
    )?;

    // Append K, V, and idx_K into BF16 caches + run Lightning Indexer top-2048
    if let Some(d_pl) = d_past_len {
        check(
            unsafe {
                nemochonk_dsa_append_caches_dev_bf16(
                    st.k_cache.ptr,
                    st.v_cache.ptr,
                    st.idx_k_cache.ptr,
                    sc.dsa_k.ptr,
                    sc.dsa_v.ptr,
                    sc.dsa_idx_k.ptr,
                    d_pl.ptr as *const i32,
                    s_i,
                    hd,
                    idx_d,
                )
            },
            "nc_dsa_append_caches_dev",
        )?;
        check(
            unsafe {
                nemochonk_dsa_indexer_topk_dev_bf16(
                    sc.dsa_idx_q.ptr,
                    sc.dsa_idx_w.ptr,
                    st.idx_k_cache.ptr,
                    sc.dsa_topk_idx.ptr as *mut i32,
                    sc.dsa_idx_scores.ptr as *mut f32,
                    s_i,
                    d_pl.ptr as *const i32,
                    sc.max_seq as i32,
                    idx_h,
                    idx_d,
                    topk,
                )
            },
            "nc_dsa_indexer_topk_dev",
        )?;
    } else {
        check(
            unsafe {
                nemochonk_dsa_append_caches_bf16(
                    st.k_cache.ptr,
                    st.v_cache.ptr,
                    st.idx_k_cache.ptr,
                    sc.dsa_k.ptr,
                    sc.dsa_v.ptr,
                    sc.dsa_idx_k.ptr,
                    past_len as i32,
                    s_i,
                    hd,
                    idx_d,
                )
            },
            "nc_dsa_append_caches",
        )?;

        // Run indexer top-k in tiles <= sc.idx_score_tile so score scratch stays bounded (<=64 MiB)
        let mut off = 0usize;
        while off < s {
            let tile = (s - off).min(sc.idx_score_tile);
            let q_ptr = unsafe { (sc.dsa_idx_q.ptr as *const u8).add(off * idx_q_dim as usize * 2) as *const c_void };
            let w_ptr = unsafe { (sc.dsa_idx_w.ptr as *const u8).add(off * idx_h as usize * 2) as *const c_void };
            let out_ptr = unsafe { (sc.dsa_topk_idx.ptr as *mut i32).add(off * topk as usize) };
            check(
                unsafe {
                    nemochonk_dsa_indexer_topk_bf16(
                        q_ptr,
                        w_ptr,
                        st.idx_k_cache.ptr,
                        out_ptr,
                        sc.dsa_idx_scores.ptr as *mut f32,
                        tile as i32,
                        (past_len + off) as i32,
                        idx_h,
                        idx_d,
                        topk,
                    )
                },
                "nc_dsa_indexer_topk",
            )?;
            off += tile;
        }
    }

    // Sparse MQA attention over selected top-2048 indices + wo
    check(
        unsafe {
            nemochonk_sparse_mqa_attn_bf16(
                sc.dsa_q.ptr,
                st.k_cache.ptr,
                st.v_cache.ptr,
                sc.dsa_topk_idx.ptr as *const i32,
                sc.dsa_attn_out.ptr,
                sc.dsa_split_f32.ptr as *mut f32,
                s_i,
                h_q,
                hd,
                topk,
                attn_scale,
            )
        },
        "nc_sparse_mqa_attn",
    )?;
    check(
        unsafe {
            glm5_linear_bf16(cublas.raw, sc.dsa_attn_out.ptr, w.wo.ptr, sc.sublayer_out.ptr, s_i, d_i, q_dim)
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
        unsafe { glm5_embedding_bf16(mtp.tok_embeddings.ptr, d_tok_ids, mtp_sc.emb_raw.ptr, s_i, d_i) },
        "nc_mtp_emb",
    )?;
    check(
        unsafe { glm5_rmsnorm_bf16(mtp_sc.emb_raw.ptr, mtp.norm_e.ptr, mtp_sc.emb_norm.ptr, s_i, d_i, rms_eps) },
        "nc_mtp_norm_e",
    )?;
    check(
        unsafe { glm5_rmsnorm_bf16(h_in_bf16, mtp.norm_h.ptr, mtp_sc.h_norm.ptr, s_i, d_i, rms_eps) },
        "nc_mtp_norm_h",
    )?;
    check(
        unsafe { nemochonk_concat_bf16(mtp_sc.emb_norm.ptr, mtp_sc.h_norm.ptr, mtp_sc.cat_eh.ptr, s_i, d_i) },
        "nc_mtp_concat",
    )?;
    check(
        unsafe { glm5_linear_bf16(cublas.raw, mtp_sc.cat_eh.ptr, mtp.linear.ptr, mtp_sc.residual.ptr, s_i, d_i, 2 * d_i) },
        "nc_mtp_linear",
    )?;

    // 2. Pre-attention norms: attention_norm(x) AND shortcut_moe_pre_norm(x)
    check(
        unsafe { glm5_rmsnorm_bf16(mtp_sc.residual.ptr, mtp.attn_norm.ptr, sc.mixer_in.ptr, s_i, d_i, rms_eps) },
        "nc_mtp_attn_norm",
    )?;
    check(
        unsafe { glm5_rmsnorm_bf16(mtp_sc.residual.ptr, mtp.shortcut_norm.ptr, sc.shortcut_in.ptr, s_i, d_i, rms_eps) },
        "nc_mtp_shortcut_norm",
    )?;

    // 3. Sparse MQA attention -> residual += attn_out
    run_dsa_mqa_forward(cublas, &mtp.dsa, &mtp_st.dsa, sc, s, past_len, d_past_len, cfg)?;
    check(
        unsafe { glm5_add_bf16(mtp_sc.residual.ptr, sc.sublayer_out.ptr, mtp_sc.residual.ptr, s_i * d_i) },
        "nc_mtp_attn_res",
    )?;

    // 4. Post-attention norm for shared expert + Shortcut Latent MXFP4 MoE
    check(
        unsafe { glm5_rmsnorm_bf16(mtp_sc.residual.ptr, mtp.ffn_norm.ptr, sc.ffn_in.ptr, s_i, d_i, rms_eps) },
        "nc_mtp_ffn_norm",
    )?;
    check(
        unsafe {
            glm5_linear_bf16_to_f32(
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
            glm5_moe_router_topk_hist(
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
        unsafe { glm5_linear_bf16(cublas.raw, sc.shortcut_in.ptr, mtp.down_proj.ptr, sc.moe_z_in.ptr, s_i, lat_i, d_i) },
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
        unsafe { glm5_rmsnorm_bf16(sc.moe_z_out.ptr, mtp.latent_norm.ptr, sc.moe_z_norm.ptr, s_i, lat_i, rms_eps) },
        "nc_mtp_latent_norm",
    )?;
    check(
        unsafe { glm5_linear_bf16(cublas.raw, sc.moe_z_norm.ptr, mtp.up_proj.ptr, sc.sublayer_out.ptr, s_i, d_i, lat_i) },
        "nc_mtp_up_proj",
    )?;

    // Shared expert
    check(
        unsafe { glm5_linear_bf16(cublas.raw, sc.ffn_in.ptr, mtp.shared_w1.ptr, sc.shared_inter.ptr, s_i, inter_i, d_i) },
        "nc_mtp_shared_w1",
    )?;
    check(
        unsafe { nemochonk_clamped_relu2_bf16(sc.shared_inter.ptr, sc.shared_inter.ptr, s_i * inter_i, clamp_scale) },
        "nc_mtp_shared_relu2",
    )?;
    check(
        unsafe { glm5_linear_bf16(cublas.raw, sc.shared_inter.ptr, mtp.shared_w2.ptr, sc.extra_out.ptr, s_i, d_i, inter_i) },
        "nc_mtp_shared_w2",
    )?;

    // 5. Residual add (routed + shared) + final mtp_norm
    check(
        unsafe { glm5_add_bf16(mtp_sc.residual.ptr, sc.sublayer_out.ptr, mtp_sc.residual.ptr, s_i * d_i) },
        "nc_mtp_ffn_res1",
    )?;
    check(
        unsafe { glm5_add_bf16(mtp_sc.residual.ptr, sc.extra_out.ptr, mtp_sc.residual.ptr, s_i * d_i) },
        "nc_mtp_ffn_res2",
    )?;
    check(
        unsafe { glm5_rmsnorm_bf16(mtp_sc.residual.ptr, mtp.final_norm.ptr, out_h_bf16, s_i, d_i, rms_eps) },
        "nc_mtp_final_norm",
    )?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Per-Stage Container (4 stages across GPUs 0..3 using balanced 20/16/16/20 split)
// ---------------------------------------------------------------------------

pub struct NemoChonkStage {
    pub stage_idx: usize,
    pub dev: i32,
    pub cublas: CublasHandle,
    pub stream: CudaStream,
    pub blocks: Vec<BlockWeights>,
    pub tok_embeddings: Option<DeviceBuf>, // stage 0: [262144, 3072] BF16
    pub readout_logit: Option<DeviceBuf>,  // stage 3: [3] BF16
    pub final_norm: Option<DeviceBuf>,     // stage 3: [3072] BF16
    pub output_weight: Option<DeviceBuf>,  // stage 3: [262144, 3072] BF16
    pub d_tokens: Option<DeviceBuf>,       // stage 0: [max_chunk_tokens] I32
    pub d_embed_tmp: Option<DeviceBuf>,    // stage 0: [max_chunk_tokens, 3072] BF16
    pub d_final_h: Option<DeviceBuf>,      // stage 3: [max_chunk_tokens, 3072] BF16
    pub d_logits: Option<DeviceBuf>,       // stage 3: [MTP_VERIFY_TOKENS, 262144] F32
    pub d_argmax: Option<DeviceBuf>,       // stage 3: [MTP_VERIFY_TOKENS] I32
    pub d_past_len: DeviceBuf,             // [1] I32 device scalar for CUDA Graph decode/verify
    pub d_prev_accept: DeviceBuf,          // [1] I32 device scalar for zero-roundtrip GDP spec commit
    pub d_streams: DeviceBuf,              // [max_chunk_tokens, 3, 3072] BF16
    pub scratch: NemoChonkScratch,
    pub slots: Vec<StageSlotCache>,
    // Stage 0 optional Pixtral Vision Encoder (30-layer BF16 ViT, 3.08 GiB on GPU 0)
    pub vision: Option<NemoChonkVision>,
    pub d_img_idx: Option<DeviceBuf>, // stage 0: [max_chunk_tokens] I32
    // Stage 3 optional MTP depth-3 speculative drafter
    pub mtp: Option<MtpWeights>,
    pub mtp_scratch: Option<MtpScratch>,
    pub mtp_slots: Vec<MtpSlotState>,
}

impl NemoChonkStage {
    pub fn load_stage(
        shards: &ConsolidatedShards,
        cfg: &NemoChonkConfig,
        stage_idx: usize,
        dev: i32,
        max_chunk_tokens: usize,
        max_seq: usize,
        num_slots: usize,
    ) -> Result<Self, String> {
        set_device(dev)?;
        let stream = CudaStream::new(dev)?;
        let cublas = CublasHandle::new(dev)?;
        cublas.set_stream(&stream)?;
        stream.activate()?;

        let (slot_lo, slot_hi) = SlotPlan::slots_for_stage(stage_idx);
        let all_blocks = cfg.decoder_blocks()?;
        let stage_specs: Vec<DecoderBlockSpec> = all_blocks
            .into_iter()
            .filter(|b| b.mixer_slot >= slot_lo && b.mixer_slot < slot_hi)
            .collect();

        let mut blocks = Vec::with_capacity(stage_specs.len());
        for spec in stage_specs {
            blocks.push(BlockWeights::load(shards, cfg, spec, dev)?);
        }

        let (tok_embeddings, d_tokens, d_embed_tmp) = if stage_idx == 0 {
            (
                Some(shards.upload_bf16(dev, "tok_embeddings.weight")?),
                Some(DeviceBuf::alloc(dev, max_chunk_tokens * 4)?),
                Some(DeviceBuf::alloc(dev, max_chunk_tokens * cfg.dim * 2)?),
            )
        } else {
            (None, None, None)
        };

        let (readout_logit, final_norm, output_weight, d_final_h, d_logits, d_argmax) =
            if stage_idx == 3 {
                (
                    Some(shards.upload_bf16(dev, "wide_residual_readout.read_logit")?),
                    Some(shards.upload_bf16(dev, "norm.weight")?),
                    Some(shards.upload_bf16(dev, "output.weight")?),
                    Some(DeviceBuf::alloc(dev, max_chunk_tokens * cfg.dim * 2)?),
                    Some(DeviceBuf::alloc(dev, MTP_VERIFY_TOKENS * cfg.vocab_size * 4)?),
                    Some(DeviceBuf::alloc(dev, MTP_VERIFY_TOKENS * 4)?),
                )
            } else {
                (None, None, None, None, None, None)
            };

        let enable_vision = stage_idx == 0
            && cfg.vision_encoder.is_some()
            && std::env::var("NEMOCHONK_NO_VISION").ok().as_deref() != Some("1");
        let (vision, d_img_idx) = if enable_vision {
            (
                Some(NemoChonkVision::load(shards, cfg, dev)?),
                Some(DeviceBuf::alloc(dev, max_chunk_tokens * 4)?),
            )
        } else {
            (None, None)
        };

        let enable_mtp = stage_idx == 3
            && cfg.mtp.is_some()
            && std::env::var("NEMOCHONK_NO_MTP").ok().as_deref() != Some("1");
        let (mtp, mtp_scratch, mtp_slots) = if enable_mtp {
            let w = MtpWeights::load(shards, cfg, dev)?;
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
        let d_past_len = DeviceBuf::alloc_zeroed(dev, 4)?;
        let d_prev_accept = DeviceBuf::alloc_zeroed(dev, 4)?;
        let d_streams = DeviceBuf::alloc(dev, max_chunk_tokens * h_res * cfg.dim * 2)?;
        let scratch = NemoChonkScratch::new(dev, max_chunk_tokens, max_seq, cfg)?;
        let mut slots = Vec::with_capacity(num_slots);
        for _ in 0..num_slots {
            slots.push(StageSlotCache::new(dev, &blocks, max_seq, cfg)?);
        }

        stream.sync()?;
        Ok(Self {
            stage_idx,
            dev,
            cublas,
            stream,
            blocks,
            tok_embeddings,
            readout_logit,
            final_norm,
            output_weight,
            d_tokens,
            d_embed_tmp,
            d_final_h,
            d_logits,
            d_argmax,
            d_past_len,
            d_prev_accept,
            d_streams,
            scratch,
            slots,
            vision,
            d_img_idx,
            mtp,
            mtp_scratch,
            mtp_slots,
        })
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
    /// `cargo test --release -p glm5-engine nemochonk::model::tests::gpu_block0_and_slot5_parity_vs_cpu_oracle -- --ignored --nocapture`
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
                    run_gdp_forward(&cublas, w, st, &sc, s, None, &cfg).unwrap();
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
                    run_dsa_mqa_forward(&cublas, w, st, &sc, s, past, None, &cfg).unwrap();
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
}
