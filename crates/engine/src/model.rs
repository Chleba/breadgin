use crate::config::{RootConfig, TextConfig, VisionConfig};
use crate::dflash2::{DFlash2Cache, DFlash2Config, DFlash2Model};
use crate::mtp::{MtpDrafter, MtpSlotState};
use crate::models::{AttnKind, LayerPlan, MlpKind, ModelFamily};
use crate::safetensors::ModelShards;
use crate::vision::VisionEncoder;
use breadgin_kernels::{
    capture_graph, check, copy_between_devices, device_count, mem_get_info, set_device, set_stream,
    sync_device, CublasHandle, CudaEvent, CudaGraphExec, CudaStream, DeviceBuf, HostPinnedBuf,
};
use breadgin_profiler::{DeviceMemoryLedger, Phase, Profiler, ProfilerLevel};
use rand::Rng;
use std::ffi::c_void;
use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

// Optimal 13/11/11/10 partition (Stage 0 has 3 Dense + 10 MoE; Stage 3 has 10 MoE + lm_head + DFlash2 -> +3.8 GiB KV & balanced concurrency!)
pub const DEFAULT_SPLITS_4GPU: [(usize, usize); 4] = [(0, 13), (13, 24), (24, 35), (35, 45)];
/// Balanced 4-GPU PP4 split for Agnes-3.1-Flash (48L + PLE at Layer 1):
/// GPU 0 holds Layers 0..8 (~13.8 GB + 0.6 GB embed + 38.2 GB BF16 PLE = ~53 GB, 11 GiB free;
/// or ~28 GB in BREADGIN_AGNES_INT8=1), GPUs 1..3 hold 13/13/14 layers (~23-25 GB BF16).
pub const DEFAULT_SPLITS_AGNES_4GPU: [(usize, usize); 4] = [(0, 8), (8, 21), (21, 34), (34, 48)];
/// Balanced 2-GPU PP2 split for Agnes-3.1-Flash in INT8 mode (`BREADGIN_AGNES_INT8=1`, `2xPP2` DP2):
/// Compute-balanced from [decodeprof3]: GPU 0 holds Layers 0..26 + 19.37 GiB INT8 PLE (~43.4 GiB, 8.7 ms);
/// GPU 1 holds Layers 26..48 + lm_head + MTP (~25.5 GiB, 8.7 ms).
pub const DEFAULT_SPLITS_AGNES_2GPU: [(usize, usize); 2] = [(0, 26), (26, 48)];

/// Master toggle for Agnes-3.1-Flash load-time W8A16 INT8 acceleration (GDN + HC + Routed MoE + PLE).
pub fn agnes_int8_master() -> bool {
    std::env::var("BREADGIN_AGNES_INT8").map_or(false, |v| v == "1")
}

fn env_flag_or(key: &str, default_val: bool) -> bool {
    match std::env::var(key) {
        Ok(v) if v == "1" => true,
        Ok(v) if v == "0" => false,
        _ => default_val,
    }
}

pub fn hc_int8_enabled() -> bool {
    env_flag_or("BREADGIN_HC_INT8", agnes_int8_master())
}

pub fn gdn_int8_enabled() -> bool {
    env_flag_or("BREADGIN_GDN_INT8", agnes_int8_master())
}

pub fn agnes_moe_int8_enabled() -> bool {
    env_flag_or("BREADGIN_AGNES_MOE_INT8", agnes_int8_master())
}

pub fn agnes_ple_int8_enabled() -> bool {
    env_flag_or("BREADGIN_AGNES_PLE_INT8", agnes_int8_master())
}
pub const MAX_SPEC_BLOCK: usize = 8;

/// Side-stream overlap handle for running MoE shared expert concurrently with routed experts (CUDA-Graph compatible!).
pub struct SideOverlap<'a> {
    pub main_stream: &'a CudaStream,
    pub side_stream: &'a CudaStream,
    pub side_cublas: &'a CublasHandle,
    pub ev_fork: &'a CudaEvent,
    pub ev_join: &'a CudaEvent,
}

#[derive(Debug, Clone, Copy)]
pub struct BatchSlice {
    pub slot_id: usize,
    pub s: usize,
}

pub struct MhcWeights {
    pub fn_w: DeviceBuf,
    pub base: DeviceBuf,
    pub scale: DeviceBuf,
}

pub struct KdaWeights {
    pub qkv_proj: DeviceBuf, // Fused [3*qkv, hidden] BF16
    pub q_conv1d: DeviceBuf,
    pub k_conv1d: DeviceBuf,
    pub v_conv1d: DeviceBuf,
    pub fgb_proj: DeviceBuf, // Fused [hd + hd + h, hidden] BF16 (f_a + g_a + b)
    pub f_b_proj: DeviceBuf,
    pub dt_bias: DeviceBuf,
    pub a_log: DeviceBuf,
    pub g_b_proj: DeviceBuf,
    pub o_norm: DeviceBuf,
    pub o_proj: DeviceBuf,
}

pub struct DsaWeights {
    pub in_proj: DeviceBuf,      // Fused [q_rank + kv_rank + id + id + ih, hidden] BF16
    pub qb_idxq_proj: DeviceBuf, // Fused [H*qk_dim + ih*id, q_rank] BF16 (q_b + idx_wq_b)
    pub q_a_layernorm: DeviceBuf,
    pub kv_a_layernorm: DeviceBuf,
    pub kv_b_proj: DeviceBuf,
    pub o_proj: DeviceBuf,
    pub idx_k_norm_w: DeviceBuf,
    pub idx_k_norm_b: DeviceBuf,
    pub idx_compress_ape: DeviceBuf,
}

pub enum AttnWeights {
    Kda(KdaWeights),
    Dsa(DsaWeights),
    Gdn(GdnWeights),
    Qsa(QsaWeights),
}

/// Qwen4 GDN (linear_attention) weights. All BF16. Names/shapes from the real
/// Qwen4-35B-A3B safetensors index (notes/qwen4/).
pub struct GdnWeights {
    pub in_proj_qkv: DeviceBuf, // [q+k+v channels, hidden] BF16 (q 16x128 + k 16x128 + v 32x128 = 8192)
    pub in_proj_a: DeviceBuf,   // [v_heads, hidden] BF16
    pub in_proj_b: DeviceBuf,   // [v_heads, hidden] BF16
    pub in_proj_z: DeviceBuf,   // [v_heads*head_dim, hidden] BF16 (sigmoid output gate)
    pub conv1d: DeviceBuf,      // [qkv_channels, 1, kernel] BF16 (fused over all channels)
    pub norm: DeviceBuf,        // [key_head_dim] BF16 (gated norm)
    pub out_proj: DeviceBuf,   // [hidden, v_heads*head_dim] BF16
    pub a_log: DeviceBuf,       // [v_heads] BF16
    pub dt_bias: DeviceBuf,     // [v_heads] BF16
    /// int8 W8A16 group-128 decode variants of qkv/z/out_proj (BREADGIN_GDN_INT8=1,
    /// default OFF). Quantized at LOAD from the BF16 originals above (which stay
    /// loaded — prefill keeps reading BF16; dual format ~+0.9 GB VRAM over the
    /// 30 GDN layers). None when the flag is unset at load.
    pub int8: Option<GdnInt8Weights>,
}

/// int8 W8A16 group-128 GDN projection weights (decode-perf lever 4 phase 1).
/// Symmetric max-abs per 128-group along K: weights int8 [N, K], scales bf16
/// [N, K/128] (scale = max/127). Quantized on-GPU at load by breadgin_qgdn_quant_i8.
pub struct GdnInt8Weights {
    pub qkv: DeviceBuf,   // [n_qkv, hidden] int8
    pub qkv_s: DeviceBuf, // [n_qkv, hidden/128] bf16 scales
    pub z: DeviceBuf,     // [val_dim, hidden] int8
    pub z_s: DeviceBuf,   // [val_dim, hidden/128] bf16 scales
    pub out: DeviceBuf,   // [hidden, val_dim] int8
    pub out_s: DeviceBuf, // [hidden, val_dim/128] bf16 scales
}

/// Qwen4 QSA (full_attention) weights. All BF16. q_proj is [8192, hidden] in the
/// real checkpoint (2x the 16x256 attention dim) — exact semantics deferred to
/// the forward pass; loaded verbatim.
pub struct QsaWeights {
    pub q_proj: DeviceBuf,       // [8192, hidden] BF16
    pub k_proj: DeviceBuf,       // [kv_heads*head_dim, hidden] BF16
    pub v_proj: DeviceBuf,       // [kv_heads*head_dim, hidden] BF16
    pub o_proj: DeviceBuf,       // [hidden, heads*head_dim] BF16
    pub q_norm: DeviceBuf,       // [head_dim] BF16
    pub k_norm: DeviceBuf,       // [head_dim] BF16
    pub idx_qk_proj: DeviceBuf,  // [(indexer_n_heads + 1) * indexer_head_dim, hidden] BF16
    pub idx_q_norm: DeviceBuf,   // [indexer_head_dim] BF16
    pub idx_k_norm: DeviceBuf,   // [indexer_head_dim] BF16
}

/// Qwen4 hyper-connection block (attn_hyper_connection / mlp_hyper_connection /
/// top-level hyper_connection_mixer). BF16, plus optional int8 W8A16 group-128
/// decode variants of the chain GEMMs (BREADGIN_HC_INT8=1, dual format).
pub struct Qwen4HcWeights {
    /// [hc_count, hc_count*hidden] BF16 — present on per-layer blocks, absent on
    /// the top-level mixer.
    pub block_inject: Option<DeviceBuf>,
    pub hc_norm: DeviceBuf,  // [hc_count*hidden] BF16
    pub mix_down: DeviceBuf, // [hc_lowrank, hc_count*hidden] BF16
    pub mix_up: DeviceBuf,   // [hc_count*hidden, hc_lowrank] BF16
    /// int8 W8A16 group-128 decode variants of the chain GEMMs (BREADGIN_HC_INT8=1,
    /// default OFF; DP5 phase 2). Quantized at LOAD from the BF16 originals
    /// above (which stay loaded — prefill keeps reading BF16; dual format
    /// ~+330 MiB over the 40 layers x 2 chains). None when the flag is unset
    /// at load. The top-level mixer is NOT loaded through this struct (raw
    /// top_level_extras buffers) and stays BF16 (one chain/step, negligible).
    pub int8: Option<HcInt8Weights>,
}

/// int8 W8A16 group-128 HC mix-chain GEMM weights (decode-perf DP5 phase 2).
/// Symmetric max-abs per 128-group along K: weights int8 [N, K], scales bf16
/// [N, K/128] (scale = max/127). Quantized on-GPU at load by breadgin_qgdn_quant_i8
/// (generic in N, K). down = mix_down [hc_lowrank, hcd], up = mix_up
/// [hcd, hc_lowrank], inj = zero-padded block_inject [16, hcd].
pub struct HcInt8Weights {
    pub down: DeviceBuf,   // [hc_lowrank, hcd] int8
    pub down_s: DeviceBuf, // [hc_lowrank, hcd/128] bf16 scales
    pub up: DeviceBuf,     // [hcd, hc_lowrank] int8
    pub up_s: DeviceBuf,   // [hcd, hc_lowrank/128] bf16 scales
    pub inj: DeviceBuf,    // [16, hcd] int8 (zero-padded rows [hc_count, 16))
    pub inj_s: DeviceBuf,  // [16, hcd/128] bf16 scales
}

/// Storage placement policy for Qwen4's Layer-1 FP8 PLE n-gram table (~19.07 GiB on real 35B).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlePlacement {
    /// Automatic: use GPU HBM2e when GPU has >=48 GiB total VRAM and >=ngram_bytes+28 GiB free
    /// (e.g. 64 GiB CMP 170HX -> 1.5 TB/s HBM gather, zero PCIe stalls); otherwise shared pinned Host RAM
    /// (e.g. 32 GiB RTX 5090).
    Auto,
    /// Force PLE table into GPU VRAM (`DeviceBuf`) on every replica.
    Vram,
    /// Force PLE table into pinned Host RAM (`Arc<HostPinnedBuf>`, shared read-only across replicas!).
    Host,
}

impl PlePlacement {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "" | "auto" => Ok(Self::Auto),
            "vram" | "hbm" | "gpu" | "device" => Ok(Self::Vram),
            "host" | "ram" | "uva" | "cpu" => Ok(Self::Host),
            other => Err(format!("unknown --ple-placement '{}' (expected auto, vram, or host)", other)),
        }
    }

    pub fn from_env() -> Self {
        std::env::var("BREADGIN_PLE_PLACEMENT")
            .ok()
            .and_then(|s| Self::parse(&s).ok())
            .unwrap_or(Self::Auto)
    }
}

/// Backing memory for Qwen4's FP8 PLE n-gram lookup table.
pub enum PleTableStorage {
    /// Pinned Host RAM (cudaMallocHost, UVA device-visible) — shared across all DP replicas via Arc!
    HostPinned(Arc<HostPinnedBuf>),
    /// GPU HBM / VRAM — 1.5 TB/s device-local gather, zero PCIe Gen2x4 stall, zero Host-RAM pressure!
    DeviceVram(DeviceBuf),
}

impl PleTableStorage {
    pub fn as_ptr(&self) -> *const c_void {
        match self {
            Self::HostPinned(b) => b.as_ptr(),
            Self::DeviceVram(b) => b.as_ptr(),
        }
    }

    pub fn bytes(&self) -> usize {
        match self {
            Self::HostPinned(b) => b.bytes,
            Self::DeviceVram(b) => b.bytes,
        }
    }

    pub fn is_vram(&self) -> bool {
        matches!(self, Self::DeviceVram(_))
    }
}

/// Process-wide cache of the shared read-only pinned Host-RAM PLE table so multi-GPU DP replicas
/// running in `Host` mode allocate 19.07 GiB ONCE instead of N x 19.07 GiB!
static SHARED_HOST_PLE: OnceLock<Mutex<Option<(usize, u64, std::sync::Weak<HostPinnedBuf>)>>> = OnceLock::new();

/// Qwen4 PLE n-gram block (layer index 1 only). ngram table is FP8 E4M3 loaded
/// as raw bytes.
pub struct Qwen4PleWeights {
    pub conv1d: DeviceBuf,      // [hc_count*hidden, 1, ple_conv_kernel] BF16
    pub key_proj: DeviceBuf,    // [hc_count*hidden, hidden] BF16
    pub value_proj: DeviceBuf,  // [hidden, hidden] BF16
    pub norm_query: DeviceBuf,  // [hc_count*hidden] BF16
    pub norm_key: DeviceBuf,    // [hc_count*hidden] BF16
    pub norm_conv: DeviceBuf,   // [hc_count*hidden] BF16
    /// Concatenated ngram_embedding shards, FP8 E4M3 bytes as-is
    /// [total_padded_rows, head_dim_per_ngram] (real: [160,003,584, 128];
    /// shards concatenate along dim0 directly — see notes/qwen4/PLE_LAYOUT.md).
    /// Stored in GPU HBM2e (`DeviceVram`) on 64 GiB+ GPUs or shared `HostPinned` UVA RAM on 32 GiB GPUs.
    pub ngram_table: PleTableStorage,
    pub ngram_rows: usize,
    /// Per-head embedding dim (ple_embed_dim / ngram_heads; real: 128).
    pub row_dim: usize,
    /// True when PLE n-gram table is raw BF16 (Agnes-3.1-Flash); false when FP8 E4M3 (Qwen4) or INT8.
    pub is_bf16: bool,
    /// True when BF16 PLE was quantized at load to per-row INT8 (`weight_scale` holds `[ngram_rows]` BF16 scales).
    pub is_i8: bool,
    /// ngram_embedding.weight_scale BF16 ([1] for FP8, [ngram_rows] for INT8, None for raw BF16).
    pub weight_scale: Option<DeviceBuf>,
    pub layer_multipliers: DeviceBuf,       // [ngram_size] I64
    pub ngram_heads_offsets: DeviceBuf,     // [ngram_heads] I64
    pub ngram_heads_vocab_sizes: DeviceBuf, // [ngram_heads] I64
}

pub struct DenseMlpWeights {
    pub gate_up_proj: DeviceBuf, // Fused [2*inter, hidden] BF16
    pub down_proj: DeviceBuf,
}

pub struct W4ExpertWeights {
    pub gate_packed: DeviceBuf,
    pub gate_scale: DeviceBuf,
    pub up_packed: DeviceBuf,
    pub up_scale: DeviceBuf,
    pub down_packed: DeviceBuf,
    pub down_scale: DeviceBuf,
}

impl W4ExpertWeights {
    pub fn byte_size(&self) -> u64 {
        (self.gate_packed.bytes
            + self.gate_scale.bytes
            + self.up_packed.bytes
            + self.up_scale.bytes
            + self.down_packed.bytes
            + self.down_scale.bytes) as u64
    }
}

pub struct MoeWeights {
    pub router_weight: DeviceBuf,
    /// GLM: e_score_correction_bias F32. Qwen4 routers have NO bias -> None
    /// (kernel call sites pass a null pointer; forward is rejected for qwen4).
    pub router_bias: Option<DeviceBuf>,
    /// Qwen4: shared_expert_gate.weight [1, hidden] BF16 — output gated by
    /// sigmoid(gate) before being ADDED to the routed output (GLM: None —
    /// shared expert is added unconditionally).
    pub shared_gate: Option<DeviceBuf>,
    pub shared: DenseMlpWeights,
    pub experts: Vec<W4ExpertWeights>,
    /// Optional fused 3D BF16 routed experts (Agnes-3.1-Flash):
    /// gate_up [E, 2*inter, hidden] BF16, down [E, hidden, inter] BF16.
    pub bf16_gate_up: Option<DeviceBuf>,
    pub bf16_down: Option<DeviceBuf>,
    /// Optional W8A16 group-128 INT8 routed experts (Agnes-3.1-Flash `BREADGIN_AGNES_INT8=1`):
    /// gate_up_i8 [E, 2*inter, hidden] int8 + gate_up_s [E, 2*inter, hidden/128] bf16,
    /// down_i8    [E, hidden, inter] int8   + down_s    [E, hidden, inter/128] bf16.
    pub bf16_gate_up_i8: Option<DeviceBuf>,
    pub bf16_gate_up_s: Option<DeviceBuf>,
    pub bf16_down_i8: Option<DeviceBuf>,
    pub bf16_down_s: Option<DeviceBuf>,
    // Device pointer tables [288] for ZERO-SYNC GPU-driven all-8-experts W4A16 dispatch!
    pub d_gate_p_ptrs: DeviceBuf,
    pub d_gate_s_ptrs: DeviceBuf,
    pub d_up_p_ptrs: DeviceBuf,
    pub d_up_s_ptrs: DeviceBuf,
    pub d_down_p_ptrs: DeviceBuf,
    pub d_down_s_ptrs: DeviceBuf,
    /// Graph-safe live per-expert activation counter `[n_routed_experts]` (u32, ~1.15 KiB)
    pub d_expert_hist: DeviceBuf,
    pub single_expert_bytes: u64,
}

pub enum MlpWeights {
    Dense(DenseMlpWeights),
    Moe(MoeWeights),
}

pub struct LayerWeights {
    pub layer_idx: usize,
    pub dev: i32,
    /// GLM mHC sublayer streams (qwen4: None — uses qwen4_hc_* instead).
    pub attn_hc: Option<MhcWeights>,
    pub ffn_hc: Option<MhcWeights>,
    pub input_layernorm: Option<DeviceBuf>,
    pub post_attention_layernorm: Option<DeviceBuf>,
    /// Qwen4 per-layer hyper-connection blocks (GLM: None).
    pub qwen4_hc_attn: Option<Qwen4HcWeights>,
    pub qwen4_hc_ffn: Option<Qwen4HcWeights>,
    /// Qwen4 PLE n-gram block (layer index 1 only, qwen4: else None).
    pub qwen4_ple: Option<Qwen4PleWeights>,
    pub attn: AttnWeights,
    pub mlp: MlpWeights,
    pub fixed_bytes: u64,
    pub expert_bytes: u64,
}

fn load_bf16_buf(shards: &ModelShards, dev: i32, name: &str) -> Result<DeviceBuf, String> {
    let (raw, meta) = shards.get_bytes(name)?;
    if meta.dtype == "BF16" {
        DeviceBuf::from_bytes(dev, raw)
    } else {
        let (bytes, _) = shards.load_as_bf16_bytes(name)?;
        DeviceBuf::from_bytes(dev, &bytes)
    }
}

fn load_bf16_concat(shards: &ModelShards, dev: i32, names: &[String]) -> Result<DeviceBuf, String> {
    let mut owned: Vec<Vec<u8>> = Vec::new();
    let mut parts: Vec<(&[u8], Option<usize>)> = Vec::with_capacity(names.len());
    let mut total = 0usize;
    for name in names {
        let (raw, meta) = shards.get_bytes(name)?;
        if meta.dtype == "BF16" {
            total += raw.len();
            parts.push((raw, None));
        } else {
            let (bytes, _) = shards.load_as_bf16_bytes(name)?;
            total += bytes.len();
            let idx = owned.len();
            owned.push(bytes);
            parts.push((&[], Some(idx)));
        }
    }
    let buf = DeviceBuf::alloc(dev, total)?;
    let mut off = 0usize;
    for (raw, owned_idx) in parts {
        let slice = match owned_idx {
            Some(i) => owned[i].as_slice(),
            None => raw,
        };
        unsafe {
            let dst = (buf.as_mut_ptr() as *mut u8).add(off) as *mut c_void;
            check(breadgin_kernels::breadgin_memcpy_h2d(dst, slice.as_ptr() as *const c_void, slice.len()), "concat_bf16_h2d")?;
        }
        off += slice.len();
    }
    Ok(buf)
}

fn load_f32_buf(shards: &ModelShards, dev: i32, name: &str) -> Result<DeviceBuf, String> {
    let (vals, _) = shards.load_as_f32(name)?;
    let bytes: &[u8] =
        unsafe { std::slice::from_raw_parts(vals.as_ptr() as *const u8, vals.len() * 4) };
    DeviceBuf::from_bytes(dev, bytes)
}

fn load_marlin_w4(
    shards: &ModelShards,
    dev: i32,
    name_p: &str,
    name_s: &str,
    n: usize,
    k: usize,
    tmp_p: &DeviceBuf,
    tmp_s: &DeviceBuf,
) -> Result<(DeviceBuf, DeviceBuf), String> {
    let (raw_p, _) = shards.get_bytes(name_p)?;
    let (raw_s, meta_s) = shards.get_bytes(name_s)?;
    tmp_p.copy_from_host(raw_p)?;
    if meta_s.dtype == "BF16" {
        tmp_s.copy_from_host(raw_s)?;
    } else {
        let (bf16_s, _) = shards.load_as_bf16_bytes(name_s)?;
        tmp_s.copy_from_host(&bf16_s)?;
    }
    let w_out = DeviceBuf::alloc(dev, raw_p.len())?;
    let s_out = DeviceBuf::alloc(dev, n * (k / 128) * 2)?;
    check(
        unsafe {
            breadgin_kernels::breadgin_repack_w4a16_marlin(
                tmp_p.as_i32_ptr(),
                tmp_s.as_ptr(),
                w_out.as_mut_ptr(),
                s_out.as_mut_ptr(),
                n as i32,
                k as i32,
            )
        },
        "repack_w4a16_marlin",
    )?;
    Ok((w_out, s_out))
}

impl LayerWeights {
    /// GLM-5.3-Flash layer loading (family adapter delegates here).
    pub(crate) fn glm_load(
        shards: &ModelShards,
        tc: &TextConfig,
        plan: LayerPlan,
        layer_idx: usize,
        dev: i32,
    ) -> Result<Self, String> {
        set_device(dev)?;
        let lp = format!("model.language_model.layers.{}", layer_idx);

        let attn_hc = MhcWeights {
            fn_w: load_bf16_buf(shards, dev, &format!("{}.hc_attn_fn", lp))?,
            base: load_f32_buf(shards, dev, &format!("{}.hc_attn_base", lp))?,
            scale: load_f32_buf(shards, dev, &format!("{}.hc_attn_scale", lp))?,
        };
        let ffn_hc = MhcWeights {
            fn_w: load_bf16_buf(shards, dev, &format!("{}.hc_ffn_fn", lp))?,
            base: load_f32_buf(shards, dev, &format!("{}.hc_ffn_base", lp))?,
            scale: load_f32_buf(shards, dev, &format!("{}.hc_ffn_scale", lp))?,
        };
        let input_layernorm = load_bf16_buf(shards, dev, &format!("{}.input_layernorm.weight", lp))?;
        let post_attention_layernorm =
            load_bf16_buf(shards, dev, &format!("{}.post_attention_layernorm.weight", lp))?;

        let mut fixed_bytes = (attn_hc.fn_w.bytes
            + attn_hc.base.bytes
            + attn_hc.scale.bytes
            + ffn_hc.fn_w.bytes
            + ffn_hc.base.bytes
            + ffn_hc.scale.bytes
            + input_layernorm.bytes
            + post_attention_layernorm.bytes) as u64;
        let attn_hc = Some(attn_hc);
        let ffn_hc = Some(ffn_hc);
        let input_layernorm = Some(input_layernorm);
        let post_attention_layernorm = Some(post_attention_layernorm);

        let ap = format!("{}.self_attn", lp);
        let attn = if plan.attn == AttnKind::Kda {
            let kda = KdaWeights {
                qkv_proj: load_bf16_concat(shards, dev, &[
                    format!("{}.q_proj.weight", ap),
                    format!("{}.k_proj.weight", ap),
                    format!("{}.v_proj.weight", ap),
                ])?,
                q_conv1d: load_bf16_buf(shards, dev, &format!("{}.q_conv1d.weight", ap))?,
                k_conv1d: load_bf16_buf(shards, dev, &format!("{}.k_conv1d.weight", ap))?,
                v_conv1d: load_bf16_buf(shards, dev, &format!("{}.v_conv1d.weight", ap))?,
                fgb_proj: load_bf16_concat(shards, dev, &[
                    format!("{}.f_a_proj.weight", ap),
                    format!("{}.g_a_proj.weight", ap),
                    format!("{}.b_proj.weight", ap),
                ])?,
                f_b_proj: load_bf16_buf(shards, dev, &format!("{}.f_b_proj.weight", ap))?,
                dt_bias: load_f32_buf(shards, dev, &format!("{}.dt_bias", ap))?,
                a_log: load_f32_buf(shards, dev, &format!("{}.A_log", ap))?,
                g_b_proj: load_bf16_buf(shards, dev, &format!("{}.g_b_proj.weight", ap))?,
                o_norm: load_bf16_buf(shards, dev, &format!("{}.o_norm.weight", ap))?,
                o_proj: load_bf16_buf(shards, dev, &format!("{}.o_proj.weight", ap))?,
            };
            fixed_bytes += (kda.qkv_proj.bytes + kda.q_conv1d.bytes + kda.k_conv1d.bytes + kda.v_conv1d.bytes
                + kda.fgb_proj.bytes + kda.f_b_proj.bytes + kda.dt_bias.bytes + kda.a_log.bytes
                + kda.g_b_proj.bytes + kda.o_norm.bytes + kda.o_proj.bytes) as u64;
            AttnWeights::Kda(kda)
        } else {
            let dsa = DsaWeights {
                in_proj: load_bf16_concat(shards, dev, &[
                    format!("{}.q_a_proj.weight", ap),
                    format!("{}.kv_a_proj_with_mqa.weight", ap),
                    format!("{}.indexer.wk.weight", ap),
                    format!("{}.indexer.index_kpool_compress_gate", ap),
                    format!("{}.indexer.weights_proj.weight", ap),
                ])?,
                qb_idxq_proj: load_bf16_concat(shards, dev, &[
                    format!("{}.q_b_proj.weight", ap),
                    format!("{}.indexer.wq_b.weight", ap),
                ])?,
                q_a_layernorm: load_bf16_buf(shards, dev, &format!("{}.q_a_layernorm.weight", ap))?,
                kv_a_layernorm: load_bf16_buf(shards, dev, &format!("{}.kv_a_layernorm.weight", ap))?,
                kv_b_proj: load_bf16_buf(shards, dev, &format!("{}.kv_b_proj.weight", ap))?,
                o_proj: load_bf16_buf(shards, dev, &format!("{}.o_proj.weight", ap))?,
                idx_k_norm_w: load_bf16_buf(shards, dev, &format!("{}.indexer.k_norm.weight", ap))?,
                idx_k_norm_b: load_bf16_buf(shards, dev, &format!("{}.indexer.k_norm.bias", ap))?,
                idx_compress_ape: load_bf16_buf(shards, dev, &format!("{}.indexer.index_kpool_compress_ape", ap))?,
            };
            fixed_bytes += (dsa.in_proj.bytes + dsa.qb_idxq_proj.bytes
                + dsa.q_a_layernorm.bytes + dsa.kv_a_layernorm.bytes + dsa.kv_b_proj.bytes
                + dsa.o_proj.bytes + dsa.idx_k_norm_w.bytes + dsa.idx_k_norm_b.bytes
                + dsa.idx_compress_ape.bytes) as u64;
            AttnWeights::Dsa(dsa)
        };

        let mp = format!("{}.mlp", lp);
        let mut expert_bytes = 0u64;
        let mlp = if plan.mlp == MlpKind::Dense {
            let d = DenseMlpWeights {
                gate_up_proj: load_bf16_concat(shards, dev, &[
                    format!("{}.gate_proj.weight", mp),
                    format!("{}.up_proj.weight", mp),
                ])?,
                down_proj: load_bf16_buf(shards, dev, &format!("{}.down_proj.weight", mp))?,
            };
            fixed_bytes += (d.gate_up_proj.bytes + d.down_proj.bytes) as u64;
            MlpWeights::Dense(d)
        } else {
            let router_weight = load_bf16_buf(shards, dev, &format!("{}.gate.weight", mp))?;
            let router_bias = Some(load_f32_buf(shards, dev, &format!("{}.gate.e_score_correction_bias", mp))?);
            let sp = format!("{}.shared_experts", mp);
            let shared = DenseMlpWeights {
                gate_up_proj: load_bf16_concat(shards, dev, &[
                    format!("{}.gate_proj.weight", sp),
                    format!("{}.up_proj.weight", sp),
                ])?,
                down_proj: load_bf16_buf(shards, dev, &format!("{}.down_proj.weight", sp))?,
            };
            fixed_bytes += (router_weight.bytes + router_bias.as_ref().map(|b| b.bytes).unwrap_or(0)
                + shared.gate_up_proj.bytes + shared.down_proj.bytes) as u64;

            let mut experts = Vec::with_capacity(tc.n_routed_experts);
            let mut gp_ptrs = Vec::with_capacity(tc.n_routed_experts);
            let mut gs_ptrs = Vec::with_capacity(tc.n_routed_experts);
            let mut up_ptrs = Vec::with_capacity(tc.n_routed_experts);
            let mut us_ptrs = Vec::with_capacity(tc.n_routed_experts);
            let mut dp_ptrs = Vec::with_capacity(tc.n_routed_experts);
            let mut ds_ptrs = Vec::with_capacity(tc.n_routed_experts);

            let max_p_bytes = (tc.hidden_size * tc.moe_intermediate_size) / 2;
            let max_s_bytes = (tc.hidden_size.max(tc.moe_intermediate_size)) * (tc.hidden_size.max(tc.moe_intermediate_size) / 128) * 2;
            let tmp_p = DeviceBuf::alloc(dev, max_p_bytes)?;
            let tmp_s = DeviceBuf::alloc(dev, max_s_bytes)?;

            for e in 0..tc.n_routed_experts {
                let ep = format!("{}.experts.{}", mp, e);
                let (gate_packed, gate_scale) = load_marlin_w4(
                    shards, dev,
                    &format!("{}.gate_proj.weight_packed", ep),
                    &format!("{}.gate_proj.weight_scale", ep),
                    tc.moe_intermediate_size, tc.hidden_size, &tmp_p, &tmp_s,
                )?;
                let (up_packed, up_scale) = load_marlin_w4(
                    shards, dev,
                    &format!("{}.up_proj.weight_packed", ep),
                    &format!("{}.up_proj.weight_scale", ep),
                    tc.moe_intermediate_size, tc.hidden_size, &tmp_p, &tmp_s,
                )?;
                let (down_packed, down_scale) = load_marlin_w4(
                    shards, dev,
                    &format!("{}.down_proj.weight_packed", ep),
                    &format!("{}.down_proj.weight_scale", ep),
                    tc.hidden_size, tc.moe_intermediate_size, &tmp_p, &tmp_s,
                )?;
                let ew = W4ExpertWeights {
                    gate_packed, gate_scale, up_packed, up_scale, down_packed, down_scale,
                };
                gp_ptrs.push(ew.gate_packed.as_ptr());
                gs_ptrs.push(ew.gate_scale.as_ptr());
                up_ptrs.push(ew.up_packed.as_ptr());
                us_ptrs.push(ew.up_scale.as_ptr());
                dp_ptrs.push(ew.down_packed.as_ptr());
                ds_ptrs.push(ew.down_scale.as_ptr());
                expert_bytes += ew.byte_size();
                experts.push(ew);
            }
            sync_device()?;
            let single_expert_bytes = experts.first().map(|e| e.byte_size()).unwrap_or(0);
            let d_gate_p_ptrs = DeviceBuf::from_ptrs(dev, &gp_ptrs)?;
            let d_gate_s_ptrs = DeviceBuf::from_ptrs(dev, &gs_ptrs)?;
            let d_up_p_ptrs = DeviceBuf::from_ptrs(dev, &up_ptrs)?;
            let d_up_s_ptrs = DeviceBuf::from_ptrs(dev, &us_ptrs)?;
            let d_down_p_ptrs = DeviceBuf::from_ptrs(dev, &dp_ptrs)?;
            let d_down_s_ptrs = DeviceBuf::from_ptrs(dev, &ds_ptrs)?;
            let d_expert_hist = DeviceBuf::alloc_zeroed(dev, tc.n_routed_experts * 4)?;

            MlpWeights::Moe(MoeWeights {
                router_weight,
                router_bias,
                shared_gate: None,
                shared,
                experts,
                bf16_gate_up: None,
                bf16_down: None,
                bf16_gate_up_i8: None,
                bf16_gate_up_s: None,
                bf16_down_i8: None,
                bf16_down_s: None,
                d_gate_p_ptrs,
                d_gate_s_ptrs,
                d_up_p_ptrs,
                d_up_s_ptrs,
                d_down_p_ptrs,
                d_down_s_ptrs,
                d_expert_hist,
                single_expert_bytes,
            })
        };

        Ok(Self {
            layer_idx,
            dev,
            attn_hc,
            ffn_hc,
            input_layernorm,
            post_attention_layernorm,
            qwen4_hc_attn: None,
            qwen4_hc_ffn: None,
            qwen4_ple: None,
            attn,
            mlp,
            fixed_bytes,
            expert_bytes,
        })
    }

    /// Qwen4-35B-A3B layer loading. Tensor names/shapes mirror the real
    /// asf0/Qwen4-35B-A3B-GPTQ-Int4 checkpoint exactly (see notes/qwen4/):
    /// per-expert W4 packed tensors repacked via the existing Marlin path,
    /// everything else BF16, PLE n-gram table FP8 E4M3 loaded as raw bytes.
    pub(crate) fn qwen4_load(
        shards: &ModelShards,
        qc: &crate::models::qwen4::Qwen4Config,
        tc: &TextConfig,
        plan: LayerPlan,
        layer_idx: usize,
        dev: i32,
    ) -> Result<Self, String> {
        set_device(dev)?;
        let lp = format!("model.language_model.layers.{}", layer_idx);
        let hc_w = qc.hc_count * qc.hidden_size; // 4*2048 = 8192 working dim

        let load_hc = |prefix: String| -> Result<(Qwen4HcWeights, u64), String> {
            // block_inject_weight is [HC=4, 4*hidden] — N=4 < the GLM gemm
            // 16-column tile — so zero-pad to [16, 4*hidden] at load; the GEMM
            // writes [S,16] and inject kernels read columns [0,HC) (same
            // convention as the HC parity tests).
            let inj_raw = load_bf16_buf(shards, dev, &format!("{}.block_inject_weight.weight", prefix))?;
            let inj_cols = qc.hc_count * qc.hidden_size;
            let inj_pad = DeviceBuf::alloc_zeroed(dev, 16 * inj_cols * 2)?;
            unsafe {
                check(breadgin_kernels::breadgin_memcpy_d2d_async(
                    inj_pad.as_mut_ptr(), inj_raw.as_ptr(), (qc.hc_count * inj_cols * 2) as usize,
                ), "qwen4_inj_pad")?;
            }
            sync_device()?;
            let mut hc = Qwen4HcWeights {
                block_inject: Some(inj_pad),
                hc_norm: load_bf16_buf(shards, dev, &format!("{}.hc_norm.weight", prefix))?,
                mix_down: load_bf16_buf(shards, dev, &format!("{}.input_mix_weight_down.weight", prefix))?,
                mix_up: load_bf16_buf(shards, dev, &format!("{}.input_mix_weight_up.weight", prefix))?,
                int8: None,
            };
            // BREADGIN_HC_INT8=1 (decode-perf DP5 phase 2): quantize the three
            // chain GEMMs (down/up/inj) to int8 W8A16 group-128 at load.
            // Decode-only use (the hc_mix_chain call site re-checks the flag);
            // prefill keeps reading the BF16 originals -> dual format, ~+330
            // MiB over the 40 layers x 2 chains (documented, accepted). The
            // top-level mixer is not loaded here and stays BF16.
            if hc_int8_enabled() {
                let n_low = qc.hc_lowrank;                  // 256
                let k_hcd = qc.hc_count * qc.hidden_size;   // 8192
                let quant = |w: &DeviceBuf, n: usize, k: usize, op: &str| -> Result<(DeviceBuf, DeviceBuf), String> {
                    let q = DeviceBuf::alloc(dev, n * k)?;
                    let s = DeviceBuf::alloc(dev, n * (k / 128) * 2)?;
                    check(
                        unsafe { breadgin_kernels::breadgin_qgdn_quant_i8(w.as_ptr(), q.as_mut_ptr(), s.as_mut_ptr(), n as i32, k as i32) },
                        op,
                    )?;
                    Ok((q, s))
                };
                let (down_i8, down_s) = quant(&hc.mix_down, n_low, k_hcd, "q4_hc_quant_down")?;
                let (up_i8, up_s) = quant(&hc.mix_up, k_hcd, n_low, "q4_hc_quant_up")?;
                let (inj_i8, inj_s) = quant(
                    hc.block_inject.as_ref().ok_or("qwen4: HC int8 requires block_inject")?,
                    16, k_hcd, "q4_hc_quant_inj",
                )?;
                sync_device()?;
                hc.int8 = Some(HcInt8Weights { down: down_i8, down_s, up: up_i8, up_s, inj: inj_i8, inj_s });
            }
            let mut b = hc.block_inject.as_ref().unwrap().bytes
                + hc.hc_norm.bytes + hc.mix_down.bytes + hc.mix_up.bytes;
            if let Some(q8) = &hc.int8 {
                b += q8.down.bytes + q8.down_s.bytes + q8.up.bytes
                    + q8.up_s.bytes + q8.inj.bytes + q8.inj_s.bytes;
            }
            Ok((hc, b as u64))
        };
        let (qwen4_hc_attn, hc_attn_b) = load_hc(format!("{}.attn_hyper_connection", lp))?;
        let (qwen4_hc_ffn, hc_ffn_b) = load_hc(format!("{}.mlp_hyper_connection", lp))?;
        let mut fixed_bytes = hc_attn_b + hc_ffn_b;

        let ap = format!("{}.self_attn", lp);
        let attn = match plan.attn {
            AttnKind::Gdn => {
                let in_proj_qkv = load_bf16_buf(shards, dev, &format!("{}.linear_attn.in_proj_qkv.weight", lp))?;
                let in_proj_a = load_bf16_buf(shards, dev, &format!("{}.linear_attn.in_proj_a.weight", lp))?;
                let in_proj_b = load_bf16_buf(shards, dev, &format!("{}.linear_attn.in_proj_b.weight", lp))?;
                let in_proj_z = load_bf16_buf(shards, dev, &format!("{}.linear_attn.in_proj_z.weight", lp))?;
                let conv1d = load_bf16_buf(shards, dev, &format!("{}.linear_attn.conv1d.weight", lp))?;
                let norm = load_bf16_buf(shards, dev, &format!("{}.linear_attn.norm.weight", lp))?;
                let out_proj = load_bf16_buf(shards, dev, &format!("{}.linear_attn.out_proj.weight", lp))?;
                // F32 on device: breadgin_qgdn_gating consumes f32 A_log/dt_bias
                // (checkpoint stores BF16 [32]; converted at load).
                let a_log = load_f32_buf(shards, dev, &format!("{}.linear_attn.A_log", lp))?;
                let dt_bias = load_f32_buf(shards, dev, &format!("{}.linear_attn.dt_bias", lp))?;
                // BREADGIN_GDN_INT8=1 (decode-perf lever 4 phase 1): quantize
                // qkv/z/out_proj to int8 W8A16 group-128 at load. Decode-only
                // use (the decode call site re-checks the flag); prefill keeps
                // reading the BF16 originals -> dual format, ~+0.9 GB VRAM
                // over the 30 GDN layers (documented, accepted for phase 1).
                let int8 = if gdn_int8_enabled() {
                    let d = tc.hidden_size;
                    let n_qkv = tc.linear_num_heads * tc.linear_head_dim;
                    let val_dim = tc.gdn_value_heads * tc.linear_head_dim;
                    let quant = |w: &DeviceBuf, n: usize, k: usize, op: &str| -> Result<(DeviceBuf, DeviceBuf), String> {
                        let q = DeviceBuf::alloc(dev, n * k)?;
                        let s = DeviceBuf::alloc(dev, n * (k / 128) * 2)?;
                        check(
                            unsafe { breadgin_kernels::breadgin_qgdn_quant_i8(w.as_ptr(), q.as_mut_ptr(), s.as_mut_ptr(), n as i32, k as i32) },
                            op,
                        )?;
                        Ok((q, s))
                    };
                    let (qkv_i8, qkv_s) = quant(&in_proj_qkv, n_qkv, d, "q4_gdn_quant_qkv")?;
                    let (z_i8, z_s) = quant(&in_proj_z, val_dim, d, "q4_gdn_quant_z")?;
                    let (out_i8, out_s) = quant(&out_proj, d, val_dim, "q4_gdn_quant_out")?;
                    sync_device()?;
                    Some(GdnInt8Weights { qkv: qkv_i8, qkv_s, z: z_i8, z_s, out: out_i8, out_s })
                } else {
                    None
                };
                let gdn = GdnWeights {
                    in_proj_qkv,
                    in_proj_a,
                    in_proj_b,
                    in_proj_z,
                    conv1d,
                    norm,
                    out_proj,
                    a_log,
                    dt_bias,
                    int8,
                };
                fixed_bytes += (gdn.in_proj_qkv.bytes + gdn.in_proj_a.bytes + gdn.in_proj_b.bytes
                    + gdn.in_proj_z.bytes + gdn.conv1d.bytes + gdn.norm.bytes
                    + gdn.out_proj.bytes + gdn.a_log.bytes + gdn.dt_bias.bytes) as u64;
                if let Some(q8) = &gdn.int8 {
                    fixed_bytes += (q8.qkv.bytes + q8.qkv_s.bytes + q8.z.bytes
                        + q8.z_s.bytes + q8.out.bytes + q8.out_s.bytes) as u64;
                }
                AttnWeights::Gdn(gdn)
            }
            AttnKind::Qsa => {
                let qsa = QsaWeights {
                    q_proj: load_bf16_buf(shards, dev, &format!("{}.q_proj.weight", ap))?,
                    k_proj: load_bf16_buf(shards, dev, &format!("{}.k_proj.weight", ap))?,
                    v_proj: load_bf16_buf(shards, dev, &format!("{}.v_proj.weight", ap))?,
                    o_proj: load_bf16_buf(shards, dev, &format!("{}.o_proj.weight", ap))?,
                    q_norm: load_bf16_buf(shards, dev, &format!("{}.q_norm.weight", ap))?,
                    k_norm: load_bf16_buf(shards, dev, &format!("{}.k_norm.weight", ap))?,
                    idx_qk_proj: load_bf16_buf(shards, dev, &format!("{}.indexer.index_qk_proj.weight", ap))?,
                    idx_q_norm: load_bf16_buf(shards, dev, &format!("{}.indexer.q_layernorm.weight", ap))?,
                    idx_k_norm: load_bf16_buf(shards, dev, &format!("{}.indexer.k_layernorm.weight", ap))?,
                };
                fixed_bytes += (qsa.q_proj.bytes + qsa.k_proj.bytes + qsa.v_proj.bytes
                    + qsa.o_proj.bytes + qsa.q_norm.bytes + qsa.k_norm.bytes
                    + qsa.idx_qk_proj.bytes + qsa.idx_q_norm.bytes + qsa.idx_k_norm.bytes) as u64;
                AttnWeights::Qsa(qsa)
            }
            other => return Err(format!("qwen4: unexpected attn kind {:?} at layer {}", other, layer_idx)),
        };

        // PLE n-gram block: layer index 1 only (ple_layer_ids [2] is one-indexed).
        let qwen4_ple = if layer_idx == crate::models::qwen4::PLE_LAYER_IDX {
            let pp = format!("{}.ple", lp);
            // Real physical geometry (verified vs transformers qwen4_moe — see
            // notes/qwen4/PLE_LAYOUT.md): each shard is [rows, head_dim_per_ngram]
            // FP8 E4M3; the 128 shards concatenate along dim0 directly into
            // nn.Embedding(padded_vocab_size, head_dim_per_ngram).
            let head_dim = qc.ple_head_dim();
            let shard_names: Vec<String> = (0..qc.split_ngram_parts)
                .map(|s| format!("{}.ple_embedding.ngram_embedding.shard_{}.weight", pp, s))
                .collect();
            let mut total_rows = 0usize;
            let mut raw_parts: Vec<(&[u8], usize)> = Vec::new();
            let mut ple_is_bf16 = false;
            for (si, name) in shard_names.iter().enumerate() {
                let (raw, meta) = shards.get_bytes(name)?;
                if si == 0 {
                    ple_is_bf16 = meta.dtype == "BF16";
                }
                let expected_dt = if ple_is_bf16 { "BF16" } else { "F8_E4M3" };
                if meta.dtype != expected_dt {
                    return Err(format!("qwen4/agnes: {} dtype {} != {}", name, meta.dtype, expected_dt));
                }
                let rows = meta.shape.first().copied().unwrap_or(0);
                let dim = meta.shape.get(1).copied().unwrap_or(0);
                if dim != head_dim {
                    return Err(format!(
                        "qwen4/agnes: {} dim {} != head_dim_per_ngram {} (ple_embed_dim {}/ngram_heads {})",
                        name,
                        dim,
                        head_dim,
                        qc.ple_embed_dim,
                        qc.ngram_heads()
                    ));
                }
                total_rows += rows;
                raw_parts.push((raw, raw.len()));
            }
            if total_rows % qc.ngram_vocab_divisor() != 0 {
                return Err(format!(
                    "qwen4/agnes: ngram rows {} not divisible by make_ngram_vocab_size_divisible_by {}",
                    total_rows,
                    qc.ngram_vocab_divisor()
                ));
            }
            let ple_want_i8 = ple_is_bf16 && agnes_ple_int8_enabled();
            let elem_bytes = if ple_is_bf16 && !ple_want_i8 { 2usize } else { 1usize };
            let ngram_bytes = total_rows * head_dim * elem_bytes;
            let ple_policy = PlePlacement::from_env();
            let (free_vram, total_vram) = mem_get_info(dev)?;
            const GIB: usize = 1024 * 1024 * 1024;
            let min_headroom_gib = if ple_want_i8 { 16 * GIB } else if ple_is_bf16 { 10 * GIB } else { 28 * GIB };
            let use_vram = match ple_policy {
                PlePlacement::Vram => true,
                PlePlacement::Host => false,
                PlePlacement::Auto => {
                    total_vram >= 48 * GIB && free_vram >= ngram_bytes.saturating_add(min_headroom_gib)
                }
            };
            let ple_is_i8 = ple_want_i8 && use_vram;
            let dtype_label = if ple_is_i8 { "INT8(per-row)" } else if ple_is_bf16 { "BF16" } else { "FP8" };
            let mut ple_i8_scales: Option<DeviceBuf> = None;
            let ngram_table = if use_vram {
                if ple_is_i8 {
                    let dev_i8 = DeviceBuf::alloc(dev, total_rows * head_dim)?;
                    let dev_s = DeviceBuf::alloc(dev, total_rows * 2)?;
                    let max_part_bytes = raw_parts.iter().map(|(_, len)| *len).max().unwrap_or(0);
                    let tmp_bf16 = DeviceBuf::alloc(dev, max_part_bytes)?;
                    let mut row_off = 0usize;
                    for (raw, len) in &raw_parts {
                        let part_rows = len / (head_dim * 2);
                        tmp_bf16.copy_from_host_at(0, raw)?;
                        check(
                            unsafe {
                                breadgin_kernels::breadgin_qgdn_quant_i8(
                                    tmp_bf16.as_ptr(),
                                    (dev_i8.as_mut_ptr() as *mut u8).add(row_off * head_dim) as *mut c_void,
                                    (dev_s.as_mut_ptr() as *mut u8).add(row_off * 2) as *mut c_void,
                                    part_rows as i32,
                                    head_dim as i32,
                                )
                            },
                            "agnes_ple_quant_i8",
                        )?;
                        row_off += part_rows;
                    }
                    sync_device()?;
                    drop(tmp_bf16);
                    eprintln!(
                        "[breadgin-engine] qwen4/agnes PLE n-gram table (GPU {}): {} rows x {} {} = {:.2} GiB + {:.2} GiB scales in HBM2e VRAM (policy={:?})",
                        dev,
                        total_rows,
                        head_dim,
                        dtype_label,
                        dev_i8.bytes as f64 / (GIB as f64),
                        dev_s.bytes as f64 / (GIB as f64),
                        ple_policy
                    );
                    ple_i8_scales = Some(dev_s);
                    PleTableStorage::DeviceVram(dev_i8)
                } else {
                    let dev_buf = DeviceBuf::alloc(dev, ngram_bytes)?;
                    let mut off = 0usize;
                    for (raw, _len) in &raw_parts {
                        dev_buf.copy_from_host_at(off, raw)?;
                        off += raw.len();
                    }
                    eprintln!(
                        "[breadgin-engine] qwen4/agnes PLE n-gram table (GPU {}): {} rows x {} {} = {:.2} GiB in HBM2e VRAM (device-local gather, policy={:?})",
                        dev,
                        total_rows,
                        head_dim,
                        dtype_label,
                        ngram_bytes as f64 / (GIB as f64),
                        ple_policy
                    );
                    PleTableStorage::DeviceVram(dev_buf)
                }
            } else {
                // Host-pinned fallback always keeps original checkpoint dtype (BF16 or FP8).
                let host_bytes: usize = raw_parts.iter().map(|(_, l)| *l).sum();
                let mut fp = host_bytes as u64;
                if let Some((first, _)) = raw_parts.first() {
                    for &b in first.iter().take(256) {
                        fp = fp.wrapping_mul(131).wrapping_add(b as u64);
                    }
                }
                let cache = SHARED_HOST_PLE.get_or_init(|| Mutex::new(None));
                let mut guard = cache.lock().unwrap();
                let reused = guard.as_ref().and_then(|(sz, tag, wk)| {
                    if *sz == host_bytes && *tag == fp {
                        wk.upgrade()
                    } else {
                        None
                    }
                });
                let host_arc = if let Some(arc) = reused {
                    eprintln!(
                        "[breadgin-engine] qwen4/agnes PLE n-gram table (GPU {}): REUSING shared {:.2} GiB PINNED HOST RAM table (0 extra host RAM!)",
                        dev,
                        host_bytes as f64 / (GIB as f64)
                    );
                    arc
                } else {
                    let buf = HostPinnedBuf::alloc(host_bytes)?;
                    let mut off = 0usize;
                    for (raw, _len) in &raw_parts {
                        buf.write_at(off, raw)?;
                        off += raw.len();
                    }
                    let arc = Arc::new(buf);
                    *guard = Some((host_bytes, fp, Arc::downgrade(&arc)));
                    eprintln!(
                        "[breadgin-engine] qwen4/agnes PLE n-gram table (GPU {}): {} rows x {} {} = {:.2} GiB in PINNED HOST RAM (zero-copy UVA gather, policy={:?})",
                        dev,
                        total_rows,
                        head_dim,
                        if ple_is_bf16 { "BF16" } else { "FP8" },
                        host_bytes as f64 / (GIB as f64),
                        ple_policy
                    );
                    arc
                };
                PleTableStorage::HostPinned(host_arc)
            };
            let weight_scale = if ple_is_i8 {
                ple_i8_scales
            } else if ple_is_bf16 {
                None
            } else {
                Some(load_bf16_buf(shards, dev, &format!("{}.ple_embedding.ngram_embedding.weight_scale", pp))?)
            };
            let ple = Qwen4PleWeights {
                conv1d: load_bf16_buf(shards, dev, &format!("{}.conv1d.weight", pp))?,
                key_proj: load_bf16_buf(shards, dev, &format!("{}.key_proj.weight", pp))?,
                value_proj: load_bf16_buf(shards, dev, &format!("{}.value_proj.weight", pp))?,
                norm_query: load_bf16_buf(shards, dev, &format!("{}.norm_query.weight", pp))?,
                norm_key: load_bf16_buf(shards, dev, &format!("{}.norm_key.weight", pp))?,
                norm_conv: load_bf16_buf(shards, dev, &format!("{}.norm_conv.weight", pp))?,
                ngram_table,
                ngram_rows: total_rows,
                row_dim: head_dim,
                is_bf16: ple_is_bf16 && !ple_is_i8,
                is_i8: ple_is_i8,
                weight_scale,
                layer_multipliers: load_i64_buf(shards, dev, &format!("{}.ple_embedding.layer_multipliers", pp))?,
                ngram_heads_offsets: load_i64_buf(shards, dev, &format!("{}.ple_embedding.ngram_heads_offsets", pp))?,
                ngram_heads_vocab_sizes: load_i64_buf(shards, dev, &format!("{}.ple_embedding.ngram_heads_vocab_sizes", pp))?,
            };
            fixed_bytes += (ple.conv1d.bytes + ple.key_proj.bytes + ple.value_proj.bytes
                + ple.norm_query.bytes + ple.norm_key.bytes + ple.norm_conv.bytes
                + ple.weight_scale.as_ref().map(|b| b.bytes).unwrap_or(0)
                + ple.layer_multipliers.bytes
                + ple.ngram_heads_offsets.bytes + ple.ngram_heads_vocab_sizes.bytes) as u64;
            if ple.ngram_table.is_vram() {
                fixed_bytes += ple.ngram_table.bytes() as u64;
            }
            Some(ple)
        } else {
            None
        };

        // MoE: router (NO bias), shared expert (gate+up fused), shared_expert_gate,
        // 256 per-expert W4 packed tensors repacked via the existing Marlin path.
        let mp = format!("{}.mlp", lp);
        let mut expert_bytes = 0u64;
        let router_weight = load_bf16_buf(shards, dev, &format!("{}.gate.weight", mp))?;
        let sp = format!("{}.shared_expert", mp);
        let shared = DenseMlpWeights {
            gate_up_proj: load_bf16_concat(shards, dev, &[
                format!("{}.gate_proj.weight", sp),
                format!("{}.up_proj.weight", sp),
            ])?,
            down_proj: load_bf16_buf(shards, dev, &format!("{}.down_proj.weight", sp))?,
        };
        let shared_gate = load_bf16_buf(shards, dev, &format!("{}.shared_expert_gate.weight", mp))?;
        fixed_bytes += (router_weight.bytes + shared.gate_up_proj.bytes
            + shared.down_proj.bytes + shared_gate.bytes) as u64;

        let bf16_gu_name = format!("{}.experts.gate_up_proj", mp);
        let bf16_dn_name = format!("{}.experts.down_proj", mp);
        let mlp = if shards.has(&bf16_gu_name) && shards.has(&bf16_dn_name) {
            // Agnes-3.1-Flash native BF16 fused 3D routed experts:
            // gate_up_proj [E, 2*inter, hidden] BF16, down_proj [E, hidden, inter] BF16.
            let dummy = || DeviceBuf::alloc_zeroed(dev, 16);
            let d_expert_hist = DeviceBuf::alloc_zeroed(dev, qc.num_experts * 4)?;
            if agnes_moe_int8_enabled() {
                let n_gu = qc.num_experts * 2 * qc.moe_intermediate_size;
                let k_gu = qc.hidden_size;
                let n_dn = qc.num_experts * qc.hidden_size;
                let k_dn = qc.moe_intermediate_size;
                let quant_drop = |name: &str, n: usize, k: usize, op: &str| -> Result<(DeviceBuf, DeviceBuf), String> {
                    let w_bf16 = load_bf16_buf(shards, dev, name)?;
                    let q = DeviceBuf::alloc(dev, n * k)?;
                    let s = DeviceBuf::alloc(dev, n * (k / 128) * 2)?;
                    check(
                        unsafe {
                            breadgin_kernels::breadgin_qgdn_quant_i8(
                                w_bf16.as_ptr(),
                                q.as_mut_ptr(),
                                s.as_mut_ptr(),
                                n as i32,
                                k as i32,
                            )
                        },
                        op,
                    )?;
                    sync_device()?;
                    drop(w_bf16);
                    Ok((q, s))
                };
                let (gu_i8, gu_s) = quant_drop(&bf16_gu_name, n_gu, k_gu, "agnes_moe_quant_gu")?;
                let (dn_i8, dn_s) = quant_drop(&bf16_dn_name, n_dn, k_dn, "agnes_moe_quant_dn")?;
                let tot = (gu_i8.bytes + gu_s.bytes + dn_i8.bytes + dn_s.bytes) as u64;
                expert_bytes += tot;
                let single_expert_bytes = tot / qc.num_experts.max(1) as u64;
                MlpWeights::Moe(MoeWeights {
                    router_weight,
                    router_bias: None,
                    shared_gate: Some(shared_gate),
                    shared,
                    experts: Vec::new(),
                    bf16_gate_up: None,
                    bf16_down: None,
                    bf16_gate_up_i8: Some(gu_i8),
                    bf16_gate_up_s: Some(gu_s),
                    bf16_down_i8: Some(dn_i8),
                    bf16_down_s: Some(dn_s),
                    d_gate_p_ptrs: dummy()?,
                    d_gate_s_ptrs: dummy()?,
                    d_up_p_ptrs: dummy()?,
                    d_up_s_ptrs: dummy()?,
                    d_down_p_ptrs: dummy()?,
                    d_down_s_ptrs: dummy()?,
                    d_expert_hist,
                    single_expert_bytes,
                })
            } else {
                let gu = load_bf16_buf(shards, dev, &bf16_gu_name)?;
                let dn = load_bf16_buf(shards, dev, &bf16_dn_name)?;
                expert_bytes += (gu.bytes + dn.bytes) as u64;
                let single_expert_bytes = ((gu.bytes + dn.bytes) / qc.num_experts.max(1)) as u64;
                MlpWeights::Moe(MoeWeights {
                    router_weight,
                    router_bias: None,
                    shared_gate: Some(shared_gate),
                    shared,
                    experts: Vec::new(),
                    bf16_gate_up: Some(gu),
                    bf16_down: Some(dn),
                    bf16_gate_up_i8: None,
                    bf16_gate_up_s: None,
                    bf16_down_i8: None,
                    bf16_down_s: None,
                    d_gate_p_ptrs: dummy()?,
                    d_gate_s_ptrs: dummy()?,
                    d_up_p_ptrs: dummy()?,
                    d_up_s_ptrs: dummy()?,
                    d_down_p_ptrs: dummy()?,
                    d_down_s_ptrs: dummy()?,
                    d_expert_hist,
                    single_expert_bytes,
                })
            }
        } else {
            let mut experts = Vec::with_capacity(qc.num_experts);
            let mut gp_ptrs = Vec::with_capacity(qc.num_experts);
            let mut gs_ptrs = Vec::with_capacity(qc.num_experts);
            let mut up_ptrs = Vec::with_capacity(qc.num_experts);
            let mut us_ptrs = Vec::with_capacity(qc.num_experts);
            let mut dp_ptrs = Vec::with_capacity(qc.num_experts);
            let mut ds_ptrs = Vec::with_capacity(qc.num_experts);

            let max_p_bytes = (qc.hidden_size * qc.moe_intermediate_size) / 2;
            let max_s_bytes = (qc.hidden_size.max(qc.moe_intermediate_size))
                * (qc.hidden_size.max(qc.moe_intermediate_size) / 128) * 2;
            let tmp_p = DeviceBuf::alloc(dev, max_p_bytes)?;
            let tmp_s = DeviceBuf::alloc(dev, max_s_bytes)?;

            for e in 0..qc.num_experts {
                let ep = format!("{}.experts.{}", mp, e);
                // Real checkpoint layout: per-expert gate/up/down, packed I32 [N, K/8],
                // scale BF16 [N, K/128], shape I64 [2]. Marlin constraints N%16==0,
                // K%128==0 hold for N,K in {512, 2048}.
                let (gate_packed, gate_scale) = load_marlin_w4(
                    shards, dev,
                    &format!("{}.gate_proj.weight_packed", ep),
                    &format!("{}.gate_proj.weight_scale", ep),
                    qc.moe_intermediate_size, qc.hidden_size, &tmp_p, &tmp_s,
                )?;
                let (up_packed, up_scale) = load_marlin_w4(
                    shards, dev,
                    &format!("{}.up_proj.weight_packed", ep),
                    &format!("{}.up_proj.weight_scale", ep),
                    qc.moe_intermediate_size, qc.hidden_size, &tmp_p, &tmp_s,
                )?;
                let (down_packed, down_scale) = load_marlin_w4(
                    shards, dev,
                    &format!("{}.down_proj.weight_packed", ep),
                    &format!("{}.down_proj.weight_scale", ep),
                    qc.hidden_size, qc.moe_intermediate_size, &tmp_p, &tmp_s,
                )?;
                let ew = W4ExpertWeights {
                    gate_packed, gate_scale, up_packed, up_scale, down_packed, down_scale,
                };
                gp_ptrs.push(ew.gate_packed.as_ptr());
                gs_ptrs.push(ew.gate_scale.as_ptr());
                up_ptrs.push(ew.up_packed.as_ptr());
                us_ptrs.push(ew.up_scale.as_ptr());
                dp_ptrs.push(ew.down_packed.as_ptr());
                ds_ptrs.push(ew.down_scale.as_ptr());
                expert_bytes += ew.byte_size();
                experts.push(ew);
            }
            sync_device()?;
            let single_expert_bytes = experts.first().map(|e| e.byte_size()).unwrap_or(0);
            let d_gate_p_ptrs = DeviceBuf::from_ptrs(dev, &gp_ptrs)?;
            let d_gate_s_ptrs = DeviceBuf::from_ptrs(dev, &gs_ptrs)?;
            let d_up_p_ptrs = DeviceBuf::from_ptrs(dev, &up_ptrs)?;
            let d_up_s_ptrs = DeviceBuf::from_ptrs(dev, &us_ptrs)?;
            let d_down_p_ptrs = DeviceBuf::from_ptrs(dev, &dp_ptrs)?;
            let d_down_s_ptrs = DeviceBuf::from_ptrs(dev, &ds_ptrs)?;
            let d_expert_hist = DeviceBuf::alloc_zeroed(dev, qc.num_experts * 4)?;

            MlpWeights::Moe(MoeWeights {
                router_weight,
                router_bias: None, // qwen4 router has no e_score_correction_bias
                shared_gate: Some(shared_gate),
                shared,
                experts,
                bf16_gate_up: None,
                bf16_down: None,
                bf16_gate_up_i8: None,
                bf16_gate_up_s: None,
                bf16_down_i8: None,
                bf16_down_s: None,
                d_gate_p_ptrs,
                d_gate_s_ptrs,
                d_up_p_ptrs,
                d_up_s_ptrs,
                d_down_p_ptrs,
                d_down_s_ptrs,
                d_expert_hist,
                single_expert_bytes,
            })
        };
        let _ = tc;
        let _ = hc_w;

        Ok(Self {
            layer_idx,
            dev,
            attn_hc: None,
            ffn_hc: None,
            input_layernorm: None,
            post_attention_layernorm: None,
            qwen4_hc_attn: Some(qwen4_hc_attn),
            qwen4_hc_ffn: Some(qwen4_hc_ffn),
            qwen4_ple,
            attn,
            mlp,
            fixed_bytes,
            expert_bytes,
        })
    }
}

/// Load an I64 tensor (small metadata vectors) to GPU as raw bytes.
fn load_i64_buf(shards: &ModelShards, dev: i32, name: &str) -> Result<DeviceBuf, String> {
    let (raw, meta) = shards.get_bytes(name)?;
    if meta.dtype != "I64" {
        return Err(format!("tensor '{}' dtype {} != I64", name, meta.dtype));
    }
    DeviceBuf::from_bytes(dev, raw)
}

/// Qwen4 top-level extras: the hyper_connection_mixer block (loaded alongside
/// embed/head on the first/last stage). GLM: empty.
pub(crate) fn qwen4_load_top_level_extras(
    shards: &ModelShards,
    dev: i32,
) -> Result<Vec<(String, DeviceBuf)>, String> {
    let base = "model.language_model.hyper_connection_mixer";
    Ok(vec![
        (format!("{}.hc_norm.weight", base), load_bf16_buf(shards, dev, &format!("{}.hc_norm.weight", base))?),
        (format!("{}.input_mix_weight_down.weight", base), load_bf16_buf(shards, dev, &format!("{}.input_mix_weight_down.weight", base))?),
        (format!("{}.input_mix_weight_up.weight", base), load_bf16_buf(shards, dev, &format!("{}.input_mix_weight_up.weight", base))?),
    ])
}

pub struct DeviceScratch {
    pub dev: i32,
    pub max_tokens: usize,
    pub streams_a: DeviceBuf,
    pub streams_b: DeviceBuf,
    pub aux_slots: Vec<DeviceBuf>, // [n_aux][T, hidden] BF16 for on-device DFlash2 aux taps inside CUDA Graphs
                                   // (n_aux = max(2, DFlash2 tap layers in this stage): 4-GPU splits hold <= 2 taps
                                   // per stage, a 1-GPU stage holds all 5)
    pub d_step_params: DeviceBuf,  // [2] I32: [past_len, pending_accept]
    pub mhc_flat_f32: DeviceBuf,
    pub mhc_mix_f32: DeviceBuf,
    pub mhc_post_f32: DeviceBuf,
    pub mhc_comb_f32: DeviceBuf,
    pub collapsed: DeviceBuf,
    pub normed: DeviceBuf,
    pub sublayer_out: DeviceBuf,
    pub qkv_fused: DeviceBuf, // [T, 3*qkv] BF16
    pub qkv_a: DeviceBuf,
    pub qkv_b: DeviceBuf,
    pub qkv_c: DeviceBuf,
    pub qkv_d: DeviceBuf,
    pub qkv_e: DeviceBuf,
    pub qkv_f: DeviceBuf,
    pub fgb_fused: DeviceBuf, // [T, 2*hd + h] BF16
    pub f_mid: DeviceBuf,
    pub g_mid: DeviceBuf,
    pub b_raw: DeviceBuf,
    pub g_f32: DeviceBuf,
    pub beta_f32: DeviceBuf,
    pub dsa_in_fused: DeviceBuf, // [T, q_rank + kv_rank + 2*id + ih] BF16
    pub dsa_qb_idxq: DeviceBuf,  // [T, H*qk_dim + ih*id] BF16
    pub q_resid: DeviceBuf,
    pub q_b: DeviceBuf,
    pub kv_a_norm: DeviceBuf,
    pub q_abs: DeviceBuf,
    pub latent_out: DeviceBuf,
    pub dsa_attn_out: DeviceBuf,
    pub idx_q: DeviceBuf,
    pub idx_k: DeviceBuf,
    pub idx_gate: DeviceBuf,
    pub idx_w: DeviceBuf,
    pub topk_idx_dsa: DeviceBuf,
    pub mlp_gate_up: DeviceBuf, // [T, 2*inter] BF16
    pub mlp_inter: DeviceBuf,
    pub moe_x_f16: DeviceBuf,      // [8, 4096] FP16 for Marlin mma.sync MoE
    pub moe_dedup_i32: DeviceBuf,  // [1153] I32
    pub moe_dedup_w: DeviceBuf,    // [512] F32
    pub moe_inter_f16: DeviceBuf,  // [64, 8, 2048] FP16 (2 MiB)
    pub moe_partials_f32: DeviceBuf, // [8, 8, 4096] F32 (1 MiB, deterministic MoE reduction)
    pub router_logits: DeviceBuf,
    pub moe_topk_idx: DeviceBuf,
    pub moe_topk_w: DeviceBuf,
    pub moe_acc_f32: DeviceBuf,
    /// Qwen4-only extra scratch (GLM: None).
    pub qwen4: Option<crate::qwen4_forward::Qwen4Scratch>,
    pub total_bytes: u64,
}

impl DeviceScratch {
    pub fn new(
        dev: i32,
        max_tokens: usize,
        tc: &TextConfig,
        expert_headroom: usize,
        aux_taps_in_stage: usize,
        qwen4_dims: Option<&crate::qwen4_forward::Qwen4Dims>,
    ) -> Result<Self, String> {
        set_device(dev)?;
        let t = max_tokens;
        let d = tc.hidden_size;
        let h = tc.hc_mult;
        let qkv = tc.linear_num_heads * tc.linear_head_dim;
        let dsa_h = tc.num_attention_heads;
        let kv_r = tc.kv_lora_rank;
        let dsa_topk_w = tc.index_topk + tc.index_kpool - 1;

        let streams_a = DeviceBuf::alloc(dev, t * h * d * 2)?;
        let streams_b = DeviceBuf::alloc(dev, t * h * d * 2)?;
        // One aux slot per DFlash2 tap layer captured in this stage (floor of 2 keeps the
        // historical 4-GPU topology byte-identical; a 1-GPU stage needs all 5 tap slots).
        let n_aux = aux_taps_in_stage.max(2);
        let aux_slots = (0..n_aux)
            .map(|_| DeviceBuf::alloc(dev, t * d * 2))
            .collect::<Result<Vec<_>, _>>()?;
        let d_step_params = DeviceBuf::alloc_zeroed(dev, 16 * 4)?;
        let mhc_flat_f32 = DeviceBuf::alloc(dev, t * h * d * 4)?;
        let mhc_mix_f32 = DeviceBuf::alloc(dev, t * (2 + h) * h * 4)?;
        let mhc_post_f32 = DeviceBuf::alloc(dev, t * h * 4)?;
        let mhc_comb_f32 = DeviceBuf::alloc(dev, t * h * h * 4)?;
        let collapsed = DeviceBuf::alloc(dev, t * d * 2)?;
        let normed = DeviceBuf::alloc(dev, t * d * 2)?;
        let sublayer_out = DeviceBuf::alloc(dev, t * d * 2)?;

        let qkv_fused = DeviceBuf::alloc(dev, t * 3 * qkv * 2)?;
        let qkv_a = DeviceBuf::alloc(dev, t * qkv * 2)?;
        let qkv_b = DeviceBuf::alloc(dev, t * qkv * 2)?;
        let qkv_c = DeviceBuf::alloc(dev, t * qkv * 2)?;
        let qkv_d = DeviceBuf::alloc(dev, t * qkv * 2)?;
        let qkv_e = DeviceBuf::alloc(dev, t * qkv * 2)?;
        let qkv_f = DeviceBuf::alloc(dev, t * qkv * 2)?;
        let fgb_fused = DeviceBuf::alloc(dev, t * (2 * tc.linear_head_dim + tc.linear_num_heads) * 2)?;
        let f_mid = DeviceBuf::alloc(dev, t * tc.linear_head_dim * 2)?;
        let g_mid = DeviceBuf::alloc(dev, t * tc.linear_head_dim * 2)?;
        let b_raw = DeviceBuf::alloc(dev, t * tc.linear_num_heads * 2)?;
        let g_f32 = DeviceBuf::alloc(dev, t * qkv * 4)?;
        let beta_f32 = DeviceBuf::alloc(dev, t * tc.linear_num_heads * 4)?;

        let dsa_in_dim = tc.q_lora_rank + kv_r + 2 * tc.index_head_dim + tc.index_n_heads;
        let dsa_qb_idxq_dim = dsa_h * tc.qk_nope_head_dim + tc.index_n_heads * tc.index_head_dim;
        let dsa_in_fused = DeviceBuf::alloc(dev, t * dsa_in_dim * 2)?;
        let dsa_qb_idxq = DeviceBuf::alloc(dev, t * dsa_qb_idxq_dim * 2)?;
        let q_resid = DeviceBuf::alloc(dev, t * tc.q_lora_rank * 2)?;
        let q_b = DeviceBuf::alloc(dev, t * dsa_h * tc.qk_nope_head_dim * 2)?;
        let kv_a_norm = DeviceBuf::alloc(dev, t * kv_r * 2)?;
        let q_abs = DeviceBuf::alloc(dev, t * dsa_h * kv_r * 2)?;
        let latent_out = DeviceBuf::alloc(dev, t * dsa_h * kv_r * 2)?;
        let dsa_attn_out = DeviceBuf::alloc(dev, t * dsa_h * tc.v_head_dim * 2)?;
        let idx_q = DeviceBuf::alloc(dev, t * tc.index_n_heads * tc.index_head_dim * 2)?;
        let idx_k = DeviceBuf::alloc(dev, t * tc.index_head_dim * 2)?;
        let idx_gate = DeviceBuf::alloc(dev, t * tc.index_head_dim * 2)?;
        let idx_w = DeviceBuf::alloc(dev, t * tc.index_n_heads * 2)?;
        let topk_idx_dsa = DeviceBuf::alloc(dev, t * dsa_topk_w * 4)?;

        let mlp_gate_up = DeviceBuf::alloc(dev, t * 2 * tc.intermediate_size * 2)?;
        let mlp_inter = DeviceBuf::alloc(dev, t * tc.intermediate_size * 2)?;
        let max_tiles16 = (t.min(64) * tc.num_experts_per_tok) / 16 + expert_headroom;
        let max_tiles32 = (t * tc.num_experts_per_tok) / 32 + expert_headroom;
        let max_tiles64 = (t * tc.num_experts_per_tok) / 64 + expert_headroom;
        let dedup_i32_len = (1 + 34 * max_tiles16)
            .max(1 + 66 * max_tiles32)
            .max(1 + 130 * max_tiles64)
            .max(1153);
        let dedup_w_len = (16 * max_tiles16)
            .max(32 * max_tiles32)
            .max(64 * max_tiles64)
            .max(512);
        let moe_inter_rows = (16 * max_tiles16)
            .max(32 * max_tiles32)
            .max(64 * max_tiles64)
            .max(64 * MAX_SPEC_BLOCK);
        let moe_x_f16 = DeviceBuf::alloc(dev, t.max(MAX_SPEC_BLOCK) * d * 2)?;
        let moe_dedup_i32 = DeviceBuf::alloc(dev, dedup_i32_len * 4)?;
        let moe_dedup_w = DeviceBuf::alloc(dev, dedup_w_len * 4)?;
        let moe_inter_f16 = DeviceBuf::alloc(dev, moe_inter_rows * tc.moe_intermediate_size * 2)?;
        let moe_partials_f32 = DeviceBuf::alloc(dev, t.max(MAX_SPEC_BLOCK) * tc.num_experts_per_tok * d * 4)?;
        let router_logits = DeviceBuf::alloc(dev, t * tc.n_routed_experts * 4)?;
        let moe_topk_idx = DeviceBuf::alloc(dev, t * tc.num_experts_per_tok * 4)?;
        let moe_topk_w = DeviceBuf::alloc(dev, t * tc.num_experts_per_tok * 4)?;
        let moe_acc_f32 = DeviceBuf::alloc(dev, t * d * 4)?;

        let qwen4 = match qwen4_dims {
            Some(dims) => Some(crate::qwen4_forward::Qwen4Scratch::new(dev, t, tc, dims)?),
            None => None,
        };

        let aux_b: usize = aux_slots.iter().map(|b| b.bytes).sum();
        let total_bytes = (streams_a.bytes + streams_b.bytes + aux_b + d_step_params.bytes
            + mhc_flat_f32.bytes + mhc_mix_f32.bytes + mhc_post_f32.bytes + mhc_comb_f32.bytes
            + collapsed.bytes + normed.bytes + sublayer_out.bytes
            + qkv_fused.bytes + qkv_a.bytes + qkv_b.bytes + qkv_c.bytes + qkv_d.bytes + qkv_e.bytes + qkv_f.bytes
            + fgb_fused.bytes + f_mid.bytes + g_mid.bytes + b_raw.bytes + g_f32.bytes + beta_f32.bytes
            + dsa_in_fused.bytes + dsa_qb_idxq.bytes
            + q_resid.bytes + q_b.bytes + kv_a_norm.bytes + q_abs.bytes + latent_out.bytes
            + dsa_attn_out.bytes + idx_q.bytes + idx_k.bytes + idx_gate.bytes + idx_w.bytes
            + topk_idx_dsa.bytes + mlp_gate_up.bytes + mlp_inter.bytes
            + moe_x_f16.bytes + moe_dedup_i32.bytes + moe_dedup_w.bytes + moe_inter_f16.bytes + moe_partials_f32.bytes
            + router_logits.bytes + moe_topk_idx.bytes + moe_topk_w.bytes + moe_acc_f32.bytes) as u64;

        Ok(Self {
            dev, max_tokens, streams_a, streams_b, aux_slots, d_step_params,
            mhc_flat_f32, mhc_mix_f32, mhc_post_f32, mhc_comb_f32,
            collapsed, normed, sublayer_out,
            qkv_fused, qkv_a, qkv_b, qkv_c, qkv_d, qkv_e, qkv_f, fgb_fused, f_mid, g_mid, b_raw, g_f32, beta_f32,
            dsa_in_fused, dsa_qb_idxq, q_resid, q_b, kv_a_norm, q_abs, latent_out, dsa_attn_out,
            idx_q, idx_k, idx_gate, idx_w, topk_idx_dsa,
            mlp_gate_up, mlp_inter, moe_x_f16, moe_dedup_i32, moe_dedup_w, moe_inter_f16, moe_partials_f32,
            router_logits, moe_topk_idx, moe_topk_w, moe_acc_f32, qwen4, total_bytes,
        })
    }
}

/// Separate per-layer KDA state + zero-overhead speculative rollback buffers!
pub struct KdaLayerState {
    pub conv_q: DeviceBuf,
    pub conv_k: DeviceBuf,
    pub conv_v: DeviceBuf,
    pub recurrent: DeviceBuf,
    // Speculative rollback buffers (only ~1.9 MiB/layer!)
    pub conv_hist_q: DeviceBuf, // [MAX_SPEC_BLOCK, 8192, 4] BF16
    pub conv_hist_k: DeviceBuf,
    pub conv_hist_v: DeviceBuf,
    pub pend_q: DeviceBuf,      // [MAX_SPEC_BLOCK, 8192] BF16
    pub pend_k: DeviceBuf,
    pub pend_v: DeviceBuf,
    pub pend_g: DeviceBuf,      // [MAX_SPEC_BLOCK, 8192] F32
    pub pend_beta: DeviceBuf,   // [MAX_SPEC_BLOCK, 64] F32
    pub pending_accept: usize,
    pub bytes: u64,
}

impl KdaLayerState {
    pub fn new(dev: i32, tc: &TextConfig) -> Result<Self, String> {
        let qkv = tc.linear_num_heads * tc.linear_head_dim;
        let ksz = tc.linear_conv_kernel_dim;
        let conv_q = DeviceBuf::alloc_zeroed(dev, qkv * ksz * 2)?;
        let conv_k = DeviceBuf::alloc_zeroed(dev, qkv * ksz * 2)?;
        let conv_v = DeviceBuf::alloc_zeroed(dev, qkv * ksz * 2)?;
        let recurrent = DeviceBuf::alloc_zeroed(dev, tc.linear_num_heads * tc.linear_head_dim * tc.linear_head_dim * 4)?;
        let conv_hist_q = DeviceBuf::alloc_zeroed(dev, MAX_SPEC_BLOCK * qkv * ksz * 2)?;
        let conv_hist_k = DeviceBuf::alloc_zeroed(dev, MAX_SPEC_BLOCK * qkv * ksz * 2)?;
        let conv_hist_v = DeviceBuf::alloc_zeroed(dev, MAX_SPEC_BLOCK * qkv * ksz * 2)?;
        let pend_q = DeviceBuf::alloc_zeroed(dev, MAX_SPEC_BLOCK * qkv * 2)?;
        let pend_k = DeviceBuf::alloc_zeroed(dev, MAX_SPEC_BLOCK * qkv * 2)?;
        let pend_v = DeviceBuf::alloc_zeroed(dev, MAX_SPEC_BLOCK * qkv * 2)?;
        let pend_g = DeviceBuf::alloc_zeroed(dev, MAX_SPEC_BLOCK * qkv * 4)?;
        let pend_beta = DeviceBuf::alloc_zeroed(dev, MAX_SPEC_BLOCK * tc.linear_num_heads * 4)?;
        let bytes = (conv_q.bytes + conv_k.bytes + conv_v.bytes + recurrent.bytes
            + conv_hist_q.bytes + conv_hist_k.bytes + conv_hist_v.bytes
            + pend_q.bytes + pend_k.bytes + pend_v.bytes + pend_g.bytes + pend_beta.bytes) as u64;
        Ok(Self {
            conv_q, conv_k, conv_v, recurrent,
            conv_hist_q, conv_hist_k, conv_hist_v,
            pend_q, pend_k, pend_v, pend_g, pend_beta,
            pending_accept: 0,
            bytes,
        })
    }

    pub fn reset(&mut self) -> Result<(), String> {
        self.pending_accept = 0;
        set_device(self.conv_q.dev)?;
        self.conv_q.zero()?;
        self.conv_k.zero()?;
        self.conv_v.zero()?;
        self.recurrent.zero()?;
        Ok(())
    }

    /// Async D2D snapshot of the live KDA recurrent + causal conv state onto the active CUDA stream.
    /// Caller must ensure `pending_accept == 0` (flushed).
    pub fn save_to(&self, snap: &KdaStateSnapshot) -> Result<(), String> {
        unsafe {
            check(breadgin_kernels::breadgin_memcpy_d2d_async(snap.conv_q.as_mut_ptr(), self.conv_q.as_ptr(), self.conv_q.bytes), "kda_save_cq")?;
            check(breadgin_kernels::breadgin_memcpy_d2d_async(snap.conv_k.as_mut_ptr(), self.conv_k.as_ptr(), self.conv_k.bytes), "kda_save_ck")?;
            check(breadgin_kernels::breadgin_memcpy_d2d_async(snap.conv_v.as_mut_ptr(), self.conv_v.as_ptr(), self.conv_v.bytes), "kda_save_cv")?;
            check(breadgin_kernels::breadgin_memcpy_d2d_async(snap.recurrent.as_mut_ptr(), self.recurrent.as_ptr(), self.recurrent.bytes), "kda_save_rec")?;
        }
        Ok(())
    }

    /// Async D2D restore of a previously saved KDA snapshot onto the active CUDA stream.
    pub fn restore_from(&mut self, snap: &KdaStateSnapshot) -> Result<(), String> {
        self.pending_accept = 0;
        unsafe {
            check(breadgin_kernels::breadgin_memcpy_d2d_async(self.conv_q.as_mut_ptr(), snap.conv_q.as_ptr(), self.conv_q.bytes), "kda_rest_cq")?;
            check(breadgin_kernels::breadgin_memcpy_d2d_async(self.conv_k.as_mut_ptr(), snap.conv_k.as_ptr(), self.conv_k.bytes), "kda_rest_ck")?;
            check(breadgin_kernels::breadgin_memcpy_d2d_async(self.conv_v.as_mut_ptr(), snap.conv_v.as_ptr(), self.conv_v.bytes), "kda_rest_cv")?;
            check(breadgin_kernels::breadgin_memcpy_d2d_async(self.recurrent.as_mut_ptr(), snap.recurrent.as_ptr(), self.recurrent.bytes), "kda_rest_rec")?;
        }
        Ok(())
    }

    /// Async GPU-local D2D clone of live KDA state directly into another slot (for zero-prefill parallel branching).
    pub fn copy_to(&self, dst: &mut KdaLayerState) -> Result<(), String> {
        dst.pending_accept = 0;
        unsafe {
            check(breadgin_kernels::breadgin_memcpy_d2d_async(dst.conv_q.as_mut_ptr(), self.conv_q.as_ptr(), self.conv_q.bytes), "kda_clone_cq")?;
            check(breadgin_kernels::breadgin_memcpy_d2d_async(dst.conv_k.as_mut_ptr(), self.conv_k.as_ptr(), self.conv_k.bytes), "kda_clone_ck")?;
            check(breadgin_kernels::breadgin_memcpy_d2d_async(dst.conv_v.as_mut_ptr(), self.conv_v.as_ptr(), self.conv_v.bytes), "kda_clone_cv")?;
            check(breadgin_kernels::breadgin_memcpy_d2d_async(dst.recurrent.as_mut_ptr(), self.recurrent.as_ptr(), self.recurrent.bytes), "kda_clone_rec")?;
        }
        Ok(())
    }
}

/// Compact GPU-resident KDA state snapshot (~4.19 MiB/layer) for exact multi-turn prefix caching.
/// Qwen4-only layer-trace bisect tooling: BREADGIN_Q4_TRACE_LAYERS="0,1,2,..."
/// turns on post-layer aux taps (HC-head mean) for the listed layers on the
/// engine path, WITHOUT requiring the dflash2 drafter. Used by the
/// chain-vs-block per-layer divergence test.
fn qwen4_trace_layers() -> Option<Vec<usize>> {
    let v = std::env::var("BREADGIN_Q4_TRACE_LAYERS").ok()?;
    Some(
        v.split(',')
            .filter_map(|x| x.trim().parse::<usize>().ok())
            .collect(),
    )
}

pub struct KdaStateSnapshot {
    pub conv_q: DeviceBuf,
    pub conv_k: DeviceBuf,
    pub conv_v: DeviceBuf,
    pub recurrent: DeviceBuf,
}

impl KdaStateSnapshot {
    pub fn new(dev: i32, tc: &TextConfig) -> Result<Self, String> {
        let qkv = tc.linear_num_heads * tc.linear_head_dim;
        let ksz = tc.linear_conv_kernel_dim;
        Ok(Self {
            conv_q: DeviceBuf::alloc_zeroed(dev, qkv * ksz * 2)?,
            conv_k: DeviceBuf::alloc_zeroed(dev, qkv * ksz * 2)?,
            conv_v: DeviceBuf::alloc_zeroed(dev, qkv * ksz * 2)?,
            recurrent: DeviceBuf::alloc_zeroed(dev, tc.linear_num_heads * tc.linear_head_dim * tc.linear_head_dim * 4)?,
        })
    }
}

pub struct DsaLayerState {
    pub max_seq: usize,
    pub kv_cache: DeviceBuf,
    pub idx_k_cache: DeviceBuf,
    pub idx_gate_cache: DeviceBuf,
    pub pool_keys_cache: DeviceBuf,
    pub bytes: u64,
}

impl DsaLayerState {
    pub fn new(dev: i32, max_seq: usize, tc: &TextConfig) -> Result<Self, String> {
        let kv_cache = DeviceBuf::alloc_zeroed(dev, max_seq * tc.kv_lora_rank * 2)?;
        let idx_k_cache = DeviceBuf::alloc_zeroed(dev, max_seq * tc.index_head_dim * 2)?;
        let idx_gate_cache = DeviceBuf::alloc_zeroed(dev, max_seq * tc.index_head_dim * 2)?;
        let max_pools = (max_seq / tc.index_kpool).max(1);
        let pool_keys_cache = DeviceBuf::alloc_zeroed(dev, max_pools * tc.index_head_dim * 2)?;
        let bytes = (kv_cache.bytes + idx_k_cache.bytes + idx_gate_cache.bytes + pool_keys_cache.bytes) as u64;
        Ok(Self { max_seq, kv_cache, idx_k_cache, idx_gate_cache, pool_keys_cache, bytes })
    }

    pub fn reset(&self) -> Result<(), String> {
        // No-op: DSA caches are written sequentially at [0..past_len+s) and attention/indexer strictly masks to < past_len+s.
        // Avoids gigabyte-scale cudaMemset at 1M context!
        Ok(())
    }

    /// Async GPU-local D2D copy of `[0..seq_len)` KV/indexer/pool caches into another slot (zero-prefill parallel branching).
    pub fn copy_prefix_to(&self, dst: &DsaLayerState, seq_len: usize, tc: &TextConfig) -> Result<(), String> {
        if seq_len == 0 {
            return Ok(());
        }
        let n = seq_len.min(self.max_seq).min(dst.max_seq);
        let kv_b = n * tc.kv_lora_rank * 2;
        let ik_b = n * tc.index_head_dim * 2;
        let n_pools = n / tc.index_kpool.max(1);
        let pool_b = n_pools * tc.index_head_dim * 2;
        unsafe {
            check(breadgin_kernels::breadgin_memcpy_d2d_async(dst.kv_cache.as_mut_ptr(), self.kv_cache.as_ptr(), kv_b), "dsa_clone_kv")?;
            check(breadgin_kernels::breadgin_memcpy_d2d_async(dst.idx_k_cache.as_mut_ptr(), self.idx_k_cache.as_ptr(), ik_b), "dsa_clone_ik")?;
            check(breadgin_kernels::breadgin_memcpy_d2d_async(dst.idx_gate_cache.as_mut_ptr(), self.idx_gate_cache.as_ptr(), ik_b), "dsa_clone_ig")?;
            if pool_b > 0 {
                check(breadgin_kernels::breadgin_memcpy_d2d_async(dst.pool_keys_cache.as_mut_ptr(), self.pool_keys_cache.as_ptr(), pool_b), "dsa_clone_pool")?;
            }
        }
        Ok(())
    }
}

/// Qwen4 GDN per-sequence recurrent state (mirrors KdaLayerState minus the
/// speculative rollback buffers, which are forward-pass machinery deferred to
/// the qwen4 forward workstream).
pub struct GdnLayerState {
    /// [qkv_channels, kernel] BF16 causal-conv state (fused over q+k+v channels).
    pub conv: DeviceBuf,
    /// [v_heads, head_dim, head_dim] FP32 GDN recurrent state.
    pub recurrent: DeviceBuf,
    // ---- DFlash2 spec-decode deferred commit (qwen4-only) ----
    /// [MAX_SPEC_BLOCK, qkv, K-1] BF16 per-row conv-window history; the next
    /// spec pass / flush rolls `conv` to hist[pending_accept - 1].
    pub conv_hist: DeviceBuf,
    /// Pending rows for the next pass's recurrent replay:
    /// pend_q/pend_k [MAX_SPEC_BLOCK, HK*hd] BF16, pend_v [MAX_SPEC_BLOCK, HV*hd]
    /// BF16, pend_g/pend_beta [MAX_SPEC_BLOCK, HV] F32.
    pub pend_q: DeviceBuf,
    pub pend_k: DeviceBuf,
    pub pend_v: DeviceBuf,
    pub pend_g: DeviceBuf,
    pub pend_beta: DeviceBuf,
    pub bytes: u64,
}

impl GdnLayerState {
    pub fn new(dev: i32, tc: &TextConfig) -> Result<Self, String> {
        let qkv = tc.linear_num_heads * tc.linear_head_dim; // total fused q+k+v channels
        let ksz = tc.linear_conv_kernel_dim;
        let v_heads = tc.gdn_value_heads;
        let hd = tc.linear_head_dim;
        let hk = (tc.linear_num_heads - v_heads) / 2;
        // Conv state is PACKED [C, K-1] (breadgin_qgdn_conv1d_silu indexes
        // st[(b*C+c)*(K-1) + j]) — NOT [C, K].
        let conv = DeviceBuf::alloc_zeroed(dev, qkv * (ksz - 1) * 2)?;
        let recurrent = DeviceBuf::alloc_zeroed(dev, v_heads * hd * hd * 4)?;
        let conv_hist = DeviceBuf::alloc_zeroed(dev, MAX_SPEC_BLOCK * qkv * (ksz - 1) * 2)?;
        let pend_q = DeviceBuf::alloc_zeroed(dev, MAX_SPEC_BLOCK * hk * hd * 2)?;
        let pend_k = DeviceBuf::alloc_zeroed(dev, MAX_SPEC_BLOCK * hk * hd * 2)?;
        let pend_v = DeviceBuf::alloc_zeroed(dev, MAX_SPEC_BLOCK * v_heads * hd * 2)?;
        let pend_g = DeviceBuf::alloc_zeroed(dev, MAX_SPEC_BLOCK * v_heads * 4)?;
        let pend_beta = DeviceBuf::alloc_zeroed(dev, MAX_SPEC_BLOCK * v_heads * 4)?;
        let bytes = (conv.bytes + recurrent.bytes + conv_hist.bytes
            + pend_q.bytes + pend_k.bytes + pend_v.bytes + pend_g.bytes + pend_beta.bytes) as u64;
        Ok(Self { conv, recurrent, conv_hist, pend_q, pend_k, pend_v, pend_g, pend_beta, bytes })
    }

    pub fn reset(&mut self) -> Result<(), String> {
        set_device(self.conv.dev)?;
        self.conv.zero()?;
        self.recurrent.zero()?;
        self.conv_hist.zero()?;
        self.pend_q.zero()?;
        self.pend_k.zero()?;
        self.pend_v.zero()?;
        self.pend_g.zero()?;
        self.pend_beta.zero()?;
        Ok(())
    }
}

/// Qwen4 QSA per-sequence KV + sparse-indexer state.
///
/// Geometry per notes/qwen4/QSA_MATH.md §4 (transformers `Qwen4MoeTextQSAIndexer`):
/// full K/V for every token (head-major [kv_heads, max_seq, head_dim], the layout
/// `breadgin_qsa_attn` gathers from), ONE pooled+normed+roped indexer key per
/// COMPLETE 4-token block (ceil(max_seq/4) entries x 128 dims), and the raw
/// state of the incomplete block as a 3-slot tail (k 128 BF16 + cos||sin 128 F32
/// per slot). `d_past` is the device-side absolute token count consumed by the
/// graph-safe QSA kernels.
pub struct QsaLayerState {
    pub max_seq: usize,
    /// [kv_heads, max_seq, head_dim] BF16 — K rows per token, head-major.
    pub k_cache: DeviceBuf,
    /// [kv_heads, max_seq, head_dim] BF16 — V rows per token, head-major.
    pub v_cache: DeviceBuf,
    /// [ceil(max_seq/4), indexer_head_dim] BF16 compressed block keys.
    pub pool: DeviceBuf,
    /// [3, indexer_head_dim] BF16 raw (un-normed, un-roped) tail keys.
    pub tail_k: DeviceBuf,
    /// [3, 2*rotary_dim] F32 tail cos||sin (rotary_dim = head_dim*partial_rotary_factor = 64).
    pub tail_cs: DeviceBuf,
    /// [1] I32 device past-token count (graph-safe kernel input).
    pub d_past: DeviceBuf,
    // ---- DFlash2 spec-decode deferred commit (qwen4-only) ----
    /// [MAX_SPEC_BLOCK, indexer_head_dim] BF16 stash of this chunk's raw
    /// indexer keys (idx_kraw is a shared scratch overwritten by later layers).
    pub idx_kraw_stash: DeviceBuf,
    /// [MAX_SPEC_BLOCK, 3, indexer_head_dim] BF16 per-row tail-key history.
    pub tail_hist_k: DeviceBuf,
    /// [MAX_SPEC_BLOCK, 3, 2*rotary_dim] F32 per-row tail cos||sin history.
    pub tail_hist_cs: DeviceBuf,
    pub bytes: u64,
}

impl QsaLayerState {
    pub fn new(dev: i32, max_seq: usize, tc: &TextConfig) -> Result<Self, String> {
        let hd = tc.qk_head_dim; // 256
        let hkv = tc.num_key_value_heads; // 2
        let id = tc.index_head_dim; // 128
        // Rotary dim is BAKED into the QSA kernels (QSA_ROTARY_DIM 64 =
        // head_dim 256 * partial_rotary_factor 0.25; validated in the family
        // adapter). tail_cs row = cos||sin duplicated halves = 2*64 f32.
        const QSA_ROTARY_DIM: usize = 64;
        let tail_cs_row = 2 * QSA_ROTARY_DIM;
        let k_cache = DeviceBuf::alloc_zeroed(dev, hkv * max_seq * hd * 2)?;
        let v_cache = DeviceBuf::alloc_zeroed(dev, hkv * max_seq * hd * 2)?;
        let pool_entries = max_seq.div_ceil(tc.index_compress_ratio.max(1));
        let pool = DeviceBuf::alloc_zeroed(dev, pool_entries * id * 2)?;
        let tail_k = DeviceBuf::alloc_zeroed(dev, 3 * id * 2)?;
        let tail_cs = DeviceBuf::alloc_zeroed(dev, 3 * tail_cs_row * 4)?;
        let d_past = DeviceBuf::alloc_zeroed(dev, 4)?;
        let idx_kraw_stash = DeviceBuf::alloc_zeroed(dev, MAX_SPEC_BLOCK * id * 2)?;
        let tail_hist_k = DeviceBuf::alloc_zeroed(dev, MAX_SPEC_BLOCK * 3 * id * 2)?;
        let tail_hist_cs = DeviceBuf::alloc_zeroed(dev, MAX_SPEC_BLOCK * 3 * tail_cs_row * 4)?;
        let bytes = (k_cache.bytes + v_cache.bytes + pool.bytes + tail_k.bytes + tail_cs.bytes + d_past.bytes
            + idx_kraw_stash.bytes + tail_hist_k.bytes + tail_hist_cs.bytes) as u64;
        Ok(Self { max_seq, k_cache, v_cache, pool, tail_k, tail_cs, d_past, idx_kraw_stash, tail_hist_k, tail_hist_cs, bytes })
    }

    pub fn reset(&self) -> Result<(), String> {
        // Full zeroing (not just < past_len masking): QSA pool/tail state is
        // block-boundary sensitive, so a reused slot must start from a clean slate.
        self.k_cache.zero()?;
        self.v_cache.zero()?;
        self.pool.zero()?;
        self.tail_k.zero()?;
        self.tail_cs.zero()?;
        self.d_past.zero()?;
        self.idx_kraw_stash.zero()?;
        self.tail_hist_k.zero()?;
        self.tail_hist_cs.zero()?;
        Ok(())
    }
}

pub enum LayerState {
    Kda(KdaLayerState),
    Dsa(DsaLayerState),
    Gdn(GdnLayerState),
    Qsa(QsaLayerState),
    /// Qwen4 layer-1 PLE n-gram state (conv state + host history mirror).
    /// Appended as an EXTRA per-slot entry after the layer states (index
    /// `st.layers.len()`); only meaningful on the stage owning layer 1.
    Qwen4Ple(crate::qwen4_forward::Qwen4PleState),
}

/// Graph-captureable layer forward: reads `past_len` from `sc.d_step_params[0]` and `pending_accept` from `sc.d_step_params[1]`.
#[allow(clippy::too_many_arguments)]
pub fn run_layer_forward_d(
    layer: &LayerWeights,
    state: &mut LayerState,
    cublas: &CublasHandle,
    sc: &DeviceScratch,
    tc: &TextConfig,
    in_streams: &DeviceBuf,
    out_streams: &DeviceBuf,
    s: usize,
    step_id: u64,
    phase: Phase,
    speculative_mode: bool,
    overlap: Option<&SideOverlap<'_>>,
    mut profiler: Option<&mut Profiler>,
) -> Result<(), String> {
    let s_i = s as i32;
    let d_i = tc.hidden_size as i32;
    let h_i = tc.hc_mult as i32;
    let d_past_len = sc.d_step_params.as_i32_ptr();
    let d_prev_accept = unsafe { sc.d_step_params.as_i32_ptr().add(1) };

    check(
        unsafe {
            breadgin_kernels::breadgin_mhc_pre_norm(
                cublas.raw,
                in_streams.as_ptr(), layer.attn_hc.as_ref().unwrap().fn_w.as_ptr(),
                layer.attn_hc.as_ref().unwrap().base.as_f32_ptr(), layer.attn_hc.as_ref().unwrap().scale.as_f32_ptr(),
                layer.input_layernorm.as_ref().unwrap().as_ptr(),
                sc.mhc_flat_f32.as_f32_mut_ptr(), sc.mhc_mix_f32.as_f32_mut_ptr(),
                sc.mhc_post_f32.as_f32_mut_ptr(), sc.mhc_comb_f32.as_f32_mut_ptr(),
                sc.collapsed.as_mut_ptr(), sc.normed.as_mut_ptr(),
                s_i, h_i, d_i, tc.rms_norm_eps, tc.hc_eps, tc.hc_sinkhorn_iters as i32,
            )
        },
        "mhc_pre_norm_attn",
    )?;

    match (&layer.attn, state) {
        (AttnWeights::Kda(kda), LayerState::Kda(kst)) => {
            run_kda_forward_d(kda, kst, cublas, sc, tc, &sc.normed, &sc.sublayer_out, s, speculative_mode, d_prev_accept)?;
        }
        (AttnWeights::Dsa(dsa), LayerState::Dsa(dst)) => {
            run_dsa_forward_d(dsa, dst, cublas, sc, tc, &sc.normed, &sc.sublayer_out, s, d_past_len)?;
        }
        _ => return Err(format!("layer {} state type mismatch", layer.layer_idx)),
    }

    check(
        unsafe {
            breadgin_kernels::breadgin_mhc_combine(
                in_streams.as_ptr(), sc.sublayer_out.as_ptr(),
                sc.mhc_post_f32.as_f32_ptr(), sc.mhc_comb_f32.as_f32_ptr(),
                out_streams.as_mut_ptr(), s_i, h_i, d_i,
            )
        },
        "mhc_combine_attn",
    )?;

    check(
        unsafe {
            breadgin_kernels::breadgin_mhc_pre_norm(
                cublas.raw,
                out_streams.as_ptr(), layer.ffn_hc.as_ref().unwrap().fn_w.as_ptr(),
                layer.ffn_hc.as_ref().unwrap().base.as_f32_ptr(), layer.ffn_hc.as_ref().unwrap().scale.as_f32_ptr(),
                layer.post_attention_layernorm.as_ref().unwrap().as_ptr(),
                sc.mhc_flat_f32.as_f32_mut_ptr(), sc.mhc_mix_f32.as_f32_mut_ptr(),
                sc.mhc_post_f32.as_f32_mut_ptr(), sc.mhc_comb_f32.as_f32_mut_ptr(),
                sc.collapsed.as_mut_ptr(), sc.normed.as_mut_ptr(),
                s_i, h_i, d_i, tc.rms_norm_eps, tc.hc_eps, tc.hc_sinkhorn_iters as i32,
            )
        },
        "mhc_pre_norm_ffn",
    )?;

    match &layer.mlp {
        MlpWeights::Dense(mlp) => {
            run_dense_mlp_forward(mlp, cublas, sc, tc, &sc.normed, &sc.sublayer_out, s, tc.intermediate_size)?;
        }
        MlpWeights::Moe(moe) => {
            run_moe_forward_ov(
                moe, cublas, sc, tc, &sc.normed, &sc.sublayer_out, s,
                layer.layer_idx, layer.dev as usize, step_id, phase, overlap, profiler.as_deref_mut(),
            )?;
        }
    }

    check(
        unsafe {
            breadgin_kernels::breadgin_mhc_combine(
                out_streams.as_ptr(), sc.sublayer_out.as_ptr(),
                sc.mhc_post_f32.as_f32_ptr(), sc.mhc_comb_f32.as_f32_ptr(),
                in_streams.as_mut_ptr(), s_i, h_i, d_i,
            )
        },
        "mhc_combine_ffn",
    )?;
    Ok(())
}

pub fn run_dense_mlp_forward(
    mlp: &DenseMlpWeights, cublas: &CublasHandle, sc: &DeviceScratch, tc: &TextConfig,
    x: &DeviceBuf, out: &DeviceBuf, s: usize, inter_size: usize,
) -> Result<(), String> {
    let (s_i, d_i, i_i) = (s as i32, tc.hidden_size as i32, inter_size as i32);
    check(unsafe { breadgin_kernels::breadgin_linear_bf16(cublas.raw, x.as_ptr(), mlp.gate_up_proj.as_ptr(), sc.mlp_gate_up.as_mut_ptr(), s_i, 2 * i_i, d_i) }, "mlp_gate_up")?;
    check(unsafe { breadgin_kernels::breadgin_clamped_swiglu_fused_bf16(sc.mlp_gate_up.as_ptr(), sc.mlp_inter.as_mut_ptr(), s_i, i_i, tc.swiglu_limit) }, "mlp_swiglu_fused")?;
    check(unsafe { breadgin_kernels::breadgin_linear_bf16(cublas.raw, sc.mlp_inter.as_ptr(), mlp.down_proj.as_ptr(), out.as_mut_ptr(), s_i, d_i, i_i) }, "mlp_down")?;
    Ok(())
}

pub fn run_kda_forward(
    kda: &KdaWeights, kst: &mut KdaLayerState, cublas: &CublasHandle, sc: &DeviceScratch,
    tc: &TextConfig, x: &DeviceBuf, out: &DeviceBuf, s: usize,
) -> Result<(), String> {
    run_kda_forward_d(kda, kst, cublas, sc, tc, x, out, s, false, std::ptr::null())
}

#[allow(clippy::too_many_arguments)]
pub fn run_kda_forward_d(
    kda: &KdaWeights, kst: &mut KdaLayerState, cublas: &CublasHandle, sc: &DeviceScratch,
    tc: &TextConfig, x: &DeviceBuf, out: &DeviceBuf, s: usize, speculative_mode: bool, d_prev_accept: *const i32,
) -> Result<(), String> {
    let s_i = s as i32;
    let d_i = tc.hidden_size as i32;
    let h_i = tc.linear_num_heads as i32;
    let hd_i = tc.linear_head_dim as i32;
    let qkv_i = h_i * hd_i;
    let ksz = tc.linear_conv_kernel_dim as i32;

    // 1 fused Q+K+V GEMM + 1 fused Q/K/V causal conv1d+SiLU launch!
    check(unsafe { breadgin_kernels::breadgin_linear_bf16(cublas.raw, x.as_ptr(), kda.qkv_proj.as_ptr(), sc.qkv_fused.as_mut_ptr(), s_i, 3 * qkv_i, d_i) }, "kda_qkv")?;
    if speculative_mode {
        check(unsafe {
            breadgin_kernels::breadgin_causal_conv1d_silu_qkv_spec_d_bf16(
                sc.qkv_fused.as_ptr(),
                kda.q_conv1d.as_ptr(), kda.k_conv1d.as_ptr(), kda.v_conv1d.as_ptr(),
                kst.conv_q.as_mut_ptr(), kst.conv_k.as_mut_ptr(), kst.conv_v.as_mut_ptr(),
                kst.conv_hist_q.as_mut_ptr(), kst.conv_hist_k.as_mut_ptr(), kst.conv_hist_v.as_mut_ptr(),
                d_prev_accept, sc.qkv_d.as_mut_ptr(), sc.qkv_e.as_mut_ptr(), sc.qkv_f.as_mut_ptr(),
                s_i, qkv_i, ksz,
            )
        }, "kda_conv_qkv_spec_d")?;
    } else {
        check(unsafe {
            breadgin_kernels::breadgin_causal_conv1d_silu_qkv_bf16(
                sc.qkv_fused.as_ptr(),
                kda.q_conv1d.as_ptr(), kda.k_conv1d.as_ptr(), kda.v_conv1d.as_ptr(),
                kst.conv_q.as_mut_ptr(), kst.conv_k.as_mut_ptr(), kst.conv_v.as_mut_ptr(),
                sc.qkv_d.as_mut_ptr(), sc.qkv_e.as_mut_ptr(), sc.qkv_f.as_mut_ptr(),
                s_i, qkv_i, ksz,
            )
        }, "kda_conv_qkv")?;
    }

    // 1 fused f_a + g_a + b GEMM -> split -> f_b, g_b!
    let fgb_i = 2 * hd_i + h_i;
    check(unsafe { breadgin_kernels::breadgin_linear_bf16(cublas.raw, x.as_ptr(), kda.fgb_proj.as_ptr(), sc.fgb_fused.as_mut_ptr(), s_i, fgb_i, d_i) }, "kda_fgb")?;
    check(unsafe { breadgin_kernels::breadgin_split_fgb_bf16(sc.fgb_fused.as_ptr(), sc.f_mid.as_mut_ptr(), sc.g_mid.as_mut_ptr(), sc.b_raw.as_mut_ptr(), s_i, hd_i, h_i) }, "kda_split_fgb")?;
    check(unsafe { breadgin_kernels::breadgin_linear_bf16(cublas.raw, sc.f_mid.as_ptr(), kda.f_b_proj.as_ptr(), sc.qkv_a.as_mut_ptr(), s_i, qkv_i, hd_i) }, "kda_fb")?;
    check(
        unsafe {
            breadgin_kernels::breadgin_kda_forget_beta(
                sc.qkv_a.as_ptr(), kda.dt_bias.as_f32_ptr(), kda.a_log.as_f32_ptr(),
                sc.b_raw.as_ptr(), sc.g_f32.as_f32_mut_ptr(), sc.beta_f32.as_f32_mut_ptr(),
                s_i, h_i, hd_i, tc.linear_lower_bound,
            )
        },
        "kda_forget_beta",
    )?;

    if speculative_mode {
        check(
            unsafe {
                breadgin_kernels::breadgin_kda_recurrent_spec_d(
                    kst.pend_q.as_ptr(), kst.pend_k.as_ptr(), kst.pend_v.as_ptr(),
                    kst.pend_g.as_f32_ptr(), kst.pend_beta.as_f32_ptr(), d_prev_accept,
                    sc.qkv_d.as_ptr(), sc.qkv_e.as_ptr(), sc.qkv_f.as_ptr(),
                    sc.g_f32.as_f32_ptr(), sc.beta_f32.as_f32_ptr(), s_i,
                    kst.recurrent.as_f32_mut_ptr(), sc.qkv_c.as_mut_ptr(), h_i, hd_i,
                )
            },
            "kda_recurrent_spec_d",
        )?;
        check(
            unsafe {
                breadgin_kernels::breadgin_kda_save_pending(
                    sc.qkv_d.as_ptr(), sc.qkv_e.as_ptr(), sc.qkv_f.as_ptr(),
                    sc.g_f32.as_f32_ptr(), sc.beta_f32.as_f32_ptr(),
                    kst.pend_q.as_mut_ptr(), kst.pend_k.as_mut_ptr(), kst.pend_v.as_mut_ptr(),
                    kst.pend_g.as_f32_mut_ptr(), kst.pend_beta.as_f32_mut_ptr(),
                    s_i, qkv_i, h_i,
                )
            },
            "kda_save_pending",
        )?;
    } else {
        check(
            unsafe {
                breadgin_kernels::breadgin_kda_recurrent(
                    sc.qkv_d.as_ptr(), sc.qkv_e.as_ptr(), sc.qkv_f.as_ptr(),
                    sc.g_f32.as_f32_ptr(), sc.beta_f32.as_f32_ptr(),
                    kst.recurrent.as_f32_mut_ptr(), sc.qkv_c.as_mut_ptr(), s_i, h_i, hd_i,
                )
            },
            "kda_recurrent",
        )?;
    }

    check(unsafe { breadgin_kernels::breadgin_linear_bf16(cublas.raw, sc.g_mid.as_ptr(), kda.g_b_proj.as_ptr(), sc.qkv_b.as_mut_ptr(), s_i, qkv_i, hd_i) }, "kda_gb")?;
    check(unsafe { breadgin_kernels::breadgin_rmsnorm_gated_bf16(sc.qkv_c.as_ptr(), sc.qkv_b.as_ptr(), kda.o_norm.as_ptr(), sc.qkv_d.as_mut_ptr(), s_i, h_i, hd_i, tc.rms_norm_eps) }, "kda_onorm")?;
    check(unsafe { breadgin_kernels::breadgin_linear_bf16(cublas.raw, sc.qkv_d.as_ptr(), kda.o_proj.as_ptr(), out.as_mut_ptr(), s_i, d_i, qkv_i) }, "kda_o")?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn run_dsa_forward(
    dsa: &DsaWeights, dst: &mut DsaLayerState, cublas: &CublasHandle, sc: &DeviceScratch,
    tc: &TextConfig, x: &DeviceBuf, out: &DeviceBuf, s: usize, past_len: usize,
) -> Result<(), String> {
    if past_len + s > dst.max_seq {
        return Err(format!("DSA KV cache overflow: {} + {} > {}", past_len, s, dst.max_seq));
    }
    let params: [i32; 2] = [past_len as i32, 0];
    let p_bytes = unsafe { std::slice::from_raw_parts(params.as_ptr() as *const u8, 8) };
    sc.d_step_params.copy_from_host_async(p_bytes)?;
    run_dsa_forward_d(dsa, dst, cublas, sc, tc, x, out, s, sc.d_step_params.as_i32_ptr())
}

#[allow(clippy::too_many_arguments)]
pub fn run_dsa_forward_d(
    dsa: &DsaWeights, dst: &mut DsaLayerState, cublas: &CublasHandle, sc: &DeviceScratch,
    tc: &TextConfig, x: &DeviceBuf, out: &DeviceBuf, s: usize, d_past_len: *const i32,
) -> Result<(), String> {
    let (s_i, d_i, h_i) = (s as i32, tc.hidden_size as i32, tc.num_attention_heads as i32);
    let (q_rank, kv_rank) = (tc.q_lora_rank as i32, tc.kv_lora_rank as i32);
    let (qk_dim, v_dim) = (tc.qk_nope_head_dim as i32, tc.v_head_dim as i32);
    let (ih, id, kpool) = (tc.index_n_heads as i32, tc.index_head_dim as i32, tc.index_kpool as i32);

    let in_dim = q_rank + kv_rank + 2 * id + ih;
    let qb_dim = h_i * qk_dim;
    let idxq_dim = ih * id;
    check(unsafe { breadgin_kernels::breadgin_linear_bf16(cublas.raw, x.as_ptr(), dsa.in_proj.as_ptr(), sc.dsa_in_fused.as_mut_ptr(), s_i, in_dim, d_i) }, "dsa_in_proj")?;
    check(unsafe {
        breadgin_kernels::breadgin_dsa_split_norm_bf16(
            sc.dsa_in_fused.as_ptr(),
            dsa.q_a_layernorm.as_ptr(), dsa.kv_a_layernorm.as_ptr(),
            dsa.idx_k_norm_w.as_ptr(), dsa.idx_k_norm_b.as_ptr(),
            sc.q_resid.as_mut_ptr(), sc.kv_a_norm.as_mut_ptr(), sc.idx_k.as_mut_ptr(), sc.idx_gate.as_mut_ptr(), sc.idx_w.as_mut_ptr(),
            s_i, q_rank, kv_rank, id, ih, tc.rms_norm_eps, 1e-6,
        )
    }, "dsa_split_norm")?;
    check(unsafe { breadgin_kernels::breadgin_linear_bf16(cublas.raw, sc.q_resid.as_ptr(), dsa.qb_idxq_proj.as_ptr(), sc.dsa_qb_idxq.as_mut_ptr(), s_i, qb_dim + idxq_dim, q_rank) }, "dsa_qb_idxq")?;
    check(unsafe { breadgin_kernels::breadgin_split_2d_bf16(sc.dsa_qb_idxq.as_ptr(), sc.q_b.as_mut_ptr(), sc.idx_q.as_mut_ptr(), s_i, qb_dim, idxq_dim) }, "dsa_qb_idxq_split")?;

    check(unsafe {
        breadgin_kernels::breadgin_dsa_append_caches_d(
            dst.kv_cache.as_mut_ptr(), dst.idx_k_cache.as_mut_ptr(), dst.idx_gate_cache.as_mut_ptr(),
            sc.kv_a_norm.as_ptr(), sc.idx_k.as_ptr(), sc.idx_gate.as_ptr(),
            d_past_len, s_i, kv_rank, id,
        )
    }, "dsa_append_caches_d")?;

    check(unsafe {
        breadgin_kernels::breadgin_dsa_compress_pools_d(
            dst.idx_k_cache.as_ptr(), dst.idx_gate_cache.as_ptr(),
            dsa.idx_compress_ape.as_ptr(), dst.pool_keys_cache.as_mut_ptr(),
            d_past_len, s_i, kpool, id,
        )
    }, "dsa_compress_pools_d")?;

    check(unsafe {
        breadgin_kernels::breadgin_dsa_indexer_topk_d(
            sc.idx_q.as_ptr(), sc.idx_w.as_ptr(), dst.pool_keys_cache.as_ptr(),
            sc.topk_idx_dsa.as_i32_mut_ptr(), s_i, d_past_len, ih, id, kpool, tc.index_topk as i32,
        )
    }, "dsa_indexer_topk_d")?;

    check(unsafe { breadgin_kernels::breadgin_mla_absorb_q(cublas.raw, sc.q_b.as_ptr(), dsa.kv_b_proj.as_ptr(), sc.q_abs.as_mut_ptr(), s_i, h_i, qk_dim, v_dim, kv_rank) }, "mla_absorb_q")?;
    let scale = 1.0f32 / (tc.qk_nope_head_dim as f32).sqrt();
    let topk_w = (tc.index_topk + tc.index_kpool - 1) as i32;
    check(unsafe { breadgin_kernels::breadgin_mla_sparse_attn(sc.q_abs.as_ptr(), dst.kv_cache.as_ptr(), sc.topk_idx_dsa.as_i32_ptr(), sc.latent_out.as_mut_ptr(), s_i, h_i, kv_rank, topk_w, scale) }, "mla_sparse_attn")?;
    check(unsafe { breadgin_kernels::breadgin_mla_unabsorb_v(cublas.raw, sc.latent_out.as_ptr(), dsa.kv_b_proj.as_ptr(), sc.dsa_attn_out.as_mut_ptr(), s_i, h_i, qk_dim, v_dim, kv_rank) }, "mla_unabsorb_v")?;
    check(unsafe { breadgin_kernels::breadgin_linear_bf16(cublas.raw, sc.dsa_attn_out.as_ptr(), dsa.o_proj.as_ptr(), out.as_mut_ptr(), s_i, d_i, h_i * v_dim) }, "dsa_o_proj")?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn run_moe_forward(
    moe: &MoeWeights, cublas: &CublasHandle, sc: &DeviceScratch, tc: &TextConfig,
    x: &DeviceBuf, out: &DeviceBuf, s: usize, layer_idx: usize, dev_id: usize,
    step_id: u64, phase: Phase, profiler: Option<&mut Profiler>,
) -> Result<(), String> {
    run_moe_forward_ov(moe, cublas, sc, tc, x, out, s, layer_idx, dev_id, step_id, phase, None, profiler)
}

#[allow(clippy::too_many_arguments)]
pub fn run_moe_forward_ov(
    moe: &MoeWeights, cublas: &CublasHandle, sc: &DeviceScratch, tc: &TextConfig,
    x: &DeviceBuf, out: &DeviceBuf, s: usize, layer_idx: usize, dev_id: usize,
    step_id: u64, phase: Phase, overlap: Option<&SideOverlap<'_>>, profiler: Option<&mut Profiler>,
) -> Result<(), String> {
    let prof_on = profiler.as_ref().map(|p| p.is_enabled()).unwrap_or(false);
    let t0 = if prof_on { Some(Instant::now()) } else { None };
    let (s_i, d_i, e_i, k_i) = (s as i32, tc.hidden_size as i32, tc.n_routed_experts as i32, tc.num_experts_per_tok as i32);

    // Overlap shared expert on side_stream concurrently with routed MoE (100% CUDA-Graph captureable!)
    if let Some(ov) = overlap.filter(|_| !prof_on) {
        ov.ev_fork.record(ov.main_stream)?;
        ov.ev_fork.wait_on(ov.side_stream)?;
        ov.side_stream.activate()?;
        run_dense_mlp_forward(&moe.shared, ov.side_cublas, sc, tc, x, out, s, tc.moe_intermediate_size)?;
        ov.ev_join.record(ov.side_stream)?;
        ov.main_stream.activate()?;
    }

    check(unsafe { breadgin_kernels::breadgin_linear_bf16_to_f32(cublas.raw, x.as_ptr(), moe.router_weight.as_ptr(), sc.router_logits.as_f32_mut_ptr(), s_i, e_i, d_i) }, "moe_router_logits")?;
    check(unsafe {
        breadgin_kernels::breadgin_moe_router_topk_hist(
            sc.router_logits.as_f32_ptr(),
            moe.router_bias.as_ref().map(|b| b.as_f32_ptr()).unwrap_or(std::ptr::null()),
            sc.moe_topk_idx.as_i32_mut_ptr(), sc.moe_topk_w.as_f32_mut_ptr(),
            moe.d_expert_hist.as_mut_ptr() as *mut u32,
            s_i, e_i, k_i, if tc.norm_topk_prob { 1 } else { 0 }, tc.routed_scaling_factor,
        )
    }, "moe_router_topk_hist")?;

    // MARLIN-REPACKED NATIVE sm_80 TENSOR CORE (mma.sync.m16n8k16) W4A16 MoE (~1.25 TB/s!)
    // Deduplicates experts on GPU, fuses gate+up+SwiGLU, 100% static grid -> CUDA Graph compatible!
    check(
        unsafe {
            breadgin_kernels::breadgin_moe_w4a16_marlin_gpu(
                x.as_ptr(),
                sc.moe_topk_idx.as_i32_ptr(),
                sc.moe_topk_w.as_f32_ptr(),
                moe.d_gate_p_ptrs.as_ptr_array(),
                moe.d_gate_s_ptrs.as_ptr_array(),
                moe.d_up_p_ptrs.as_ptr_array(),
                moe.d_up_s_ptrs.as_ptr_array(),
                moe.d_down_p_ptrs.as_ptr_array(),
                moe.d_down_s_ptrs.as_ptr_array(),
                sc.moe_x_f16.as_mut_ptr(),
                sc.moe_dedup_i32.as_i32_mut_ptr(),
                sc.moe_dedup_w.as_f32_mut_ptr(),
                sc.moe_inter_f16.as_mut_ptr(),
                sc.moe_partials_f32.as_f32_mut_ptr(),
                sc.moe_acc_f32.as_f32_mut_ptr(),
                s_i,
                k_i,
                d_i,
                tc.moe_intermediate_size as i32,
                tc.swiglu_limit,
            )
        },
        "moe_w4a16_marlin_gpu",
    )?;

    if let Some(ov) = overlap.filter(|_| !prof_on) {
        ov.ev_join.wait_on(ov.main_stream)?;
    } else {
        run_dense_mlp_forward(&moe.shared, cublas, sc, tc, x, out, s, tc.moe_intermediate_size)?;
    }
    check(unsafe { breadgin_kernels::breadgin_add_f32_bf16_to_bf16(sc.moe_acc_f32.as_f32_ptr(), out.as_ptr(), out.as_mut_ptr(), s_i * d_i) }, "moe_add_shared")?;

    if let (Some(prof), Some(start)) = (profiler, t0) {
        let n_assign = s * tc.num_experts_per_tok;
        let mut h_idx = vec![0i32; n_assign];
        let h_idx_bytes = unsafe { std::slice::from_raw_parts_mut(h_idx.as_mut_ptr() as *mut u8, n_assign * 4) };
        sc.moe_topk_idx.copy_to_host(h_idx_bytes)?;
        let dur_ns = if prof.level() == ProfilerLevel::Trace {
            sync_device()?;
            start.elapsed().as_nanos() as u64
        } else {
            start.elapsed().as_nanos() as u64
        };
        let routed_usize: Vec<usize> = h_idx.iter().map(|&v| v as usize).collect();
        prof.record_moe_step(step_id, layer_idx, dev_id, phase, &routed_usize, moe.single_expert_bytes, dur_ns, 0, 0, 0);
    }
    Ok(())
}

pub struct StageRunner {
    pub dev: i32,
    /// Model family served by this stage ("glm5" / "qwen4") — forward dispatch.
    pub family_id: &'static str,
    /// Qwen4 rope theta (GLM: 0.0). Used for host-side cos/sin staging.
    pub qwen4_rope_theta: f64,
    pub layer_start: usize,
    pub layer_end: usize,
    pub stream: CudaStream,
    pub cublas: CublasHandle,
    pub side_stream: CudaStream,
    pub side_cublas: CublasHandle,
    pub ev_fork: CudaEvent,
    pub ev_join: CudaEvent,
    pub scratch: DeviceScratch,
    pub layers: Vec<LayerWeights>,
    /// Family-specific top-level tensors (qwen4: hyper_connection_mixer),
    /// loaded on the stage that owns embed/head.
    pub top_level_extras: Vec<(String, DeviceBuf)>,
    pub embed_tokens: Option<DeviceBuf>,
    pub final_norm: Option<DeviceBuf>,
    pub lm_head: Option<DeviceBuf>,
    pub d_tokens: Option<DeviceBuf>,
    pub d_logits: Option<DeviceBuf>,      // [MAX_SPEC_BLOCK, vocab_size] F32 on GPU 3
    pub d_argmax_ids: Option<DeviceBuf>,  // [MAX_SPEC_BLOCK] I32 on GPU 3
    pub fixed_bytes: u64,
    pub expert_bytes: u64,
    pub total_hbm_bytes: u64,
}

/// Sync-free decode doorbell state (qwen4 DP1). The device writes
/// {seq, token, eos} into mapped pinned host memory at the end of each
/// doorbell-mode decode pass; the host spins on `seq` (zero-copy read) instead
/// of cudaStreamSynchronize. Allocated lazily on the first doorbell decode
/// step of a SeqCache; qwen4-only (single stage, single stream).
pub struct Qwen4Doorbell {
    pub host: std::sync::Arc<breadgin_kernels::DoorbellBuf>,
    /// Device u64 execution counter (incremented by the doorbell kernel).
    pub d_ctr: DeviceBuf,
    pub eos_id: i32,
    /// Host-side count of doorbell kernel executions (1 per doorbell-mode
    /// forward pass). After pass N, spin_until(N) wakes exactly when that
    /// pass's doorbell kernel has published its token.
    pub execs: u64,
    /// True after a self-feed pass (rows==1): the next decode step's input
    /// token is already in d_tokens[0] (written by the doorbell kernel), so
    /// the per-step 4-byte H2D is skipped. Reset by the host whenever it
    /// stages a token itself.
    pub self_fed: bool,
}

pub struct SeqCache {
    pub max_seq: usize,
    pub seq_len: usize,
    pub pending_accept: usize,
    pub ema_accept: f32,
    pub stage_states: Vec<Vec<LayerState>>,
    pub kda_bytes_per_dev: Vec<u64>,
    pub dsa_bytes_per_dev: Vec<u64>,
    pub warmed_s1: bool,
    pub warmed_spec: [bool; 3], // S = 4, 6, 8
    pub graphs_s1: Option<Vec<CudaGraphExec>>,
    pub graphs_spec: [Option<Vec<CudaGraphExec>>; 3], // S = 4, 6, 8
    /// Qwen4 speculative-decode state snapshots (lazily allocated on the first
    /// spec step when the DFlash2 drafter is loaded; None otherwise).
    pub qwen4_spec_snap: Option<crate::qwen4_forward::Qwen4SpecSnap>,
    /// Sync-free decode doorbell (qwen4 DP1; None until the first doorbell
    /// decode step — GLM never allocates it).
    pub doorbell: Option<Qwen4Doorbell>,
}

impl SeqCache {
    pub fn reset(&mut self) -> Result<(), String> {
        self.seq_len = 0;
        self.pending_accept = 0;
        self.ema_accept = 4.5;
        for st_vec in &mut self.stage_states {
            for ls in st_vec {
                match ls {
                    LayerState::Kda(k) => k.reset()?,
                    LayerState::Dsa(d) => d.reset()?,
                    LayerState::Gdn(g) => g.reset()?,
                    LayerState::Qsa(q) => q.reset()?,
                    LayerState::Qwen4Ple(p) => p.reset()?,
                }
            }
        }
        Ok(())
    }
}

pub struct BreadginEngine {
    pub config: RootConfig,
    /// Model-family adapter (config + loading knowledge for the loaded family).
    pub family: Box<dyn ModelFamily>,
    pub stages: Vec<StageRunner>,
    pub dflash2: Option<DFlash2Model>,
    /// Qwen4 native MTP drafter (alternative to DFlash2; GLM never loads it).
    /// Owns the ~1.7 GiB BF16 weights; per-request state lives in MtpSlotState.
    pub mtp: Option<MtpDrafter>,
    pub vision: Option<VisionEncoder>,
    pub max_chunk_tokens: usize,
    pub max_seq_len: usize,
}

impl BreadginEngine {
    /// Clean rejection for families whose forward pass is not implemented yet
    /// (qwen4 loads fully and runs; DFlash2 speculative decoding is supported
    /// for qwen4 via the RadixArk drafter). Called at every forward entry point.
    fn ensure_forward_supported(&self) -> Result<(), String> {
        match self.family.id() {
            "glm5" | "qwen4" => {
                // Vision stays GLM-only for qwen4 (loader already gates it; this
                // is the belt-and-suspenders engine-level check).
                if self.family.id() == "qwen4" && self.vision.is_some() {
                    return Err("vision input is not supported for qwen4".to_string());
                }
                Ok(())
            }
            other => Err(format!(
                "forward not implemented for family '{}' ({}) — model loads but cannot generate yet",
                other,
                self.family.display_name()
            )),
        }
    }

    /// EOS token ids from the loaded family config (server-facing accessor so
    /// the server crate never touches family config internals directly).
    pub fn eos_token_ids(&self) -> Vec<i32> {
        self.config.text_config.eos_token_id.clone()
    }

    /// Vision config if the model ships one (server-facing accessor).
    pub fn vision_config(&self) -> Option<&VisionConfig> {
        self.config.vision_config.as_ref()
    }

    /// Runtime profiler dims for the loaded family (feeds the op profiler).
    pub fn profiler_dims(&self) -> Result<breadgin_profiler::ProfilerDims, String> {
        self.family.profiler_dims(&self.config)
    }
    pub fn load_4gpu(
        model_dir: &Path,
        dflash2_dir: Option<&Path>,
        max_chunk_tokens: usize,
        max_seq_len: usize,
    ) -> Result<Self, String> {
        Self::load_4gpu_with_options(model_dir, dflash2_dir, true, max_chunk_tokens, max_seq_len)
    }

    pub fn load_2gpu_agnes_with_options(
        model_dir: &Path,
        dflash2_dir: Option<&Path>,
        enable_vision: bool,
        max_chunk_tokens: usize,
        max_seq_len: usize,
        devs: [i32; 2],
    ) -> Result<Self, String> {
        Self::load_with_splits(
            model_dir,
            dflash2_dir,
            enable_vision,
            max_chunk_tokens,
            max_seq_len,
            &DEFAULT_SPLITS_AGNES_2GPU,
            &devs,
            2,
            "2-GPU Agnes PP2",
            "2-GPU PP2",
            "2-GPU PP2",
        )
    }

    pub fn load_4gpu_with_options(
        model_dir: &Path,
        dflash2_dir: Option<&Path>,
        enable_vision: bool,
        max_chunk_tokens: usize,
        max_seq_len: usize,
    ) -> Result<Self, String> {
        let (cfg_probe, fam_probe) = crate::models::load_family_config(model_dir)?;
        let tc_probe = fam_probe.engine_text_config(&cfg_probe)?;
        let splits: &[(usize, usize)] = if fam_probe.id() == "qwen4" && tc_probe.num_hidden_layers == 48 {
            &DEFAULT_SPLITS_AGNES_4GPU
        } else {
            &DEFAULT_SPLITS_4GPU
        };
        Self::load_with_splits(
            model_dir,
            dflash2_dir,
            enable_vision,
            max_chunk_tokens,
            max_seq_len,
            splits,
            &[0, 1, 2, 3],
            4,
            "4 SM80 GPUs",
            "4x CMP 170HX",
            "4 GPUs",
        )
    }

    pub fn load_1gpu(
        model_dir: &Path,
        dflash2_dir: Option<&Path>,
        max_chunk_tokens: usize,
        max_seq_len: usize,
    ) -> Result<Self, String> {
        Self::load_1gpu_with_options(model_dir, dflash2_dir, true, max_chunk_tokens, max_seq_len)
    }

    /// Single-GPU load path: all layers on device 0 with embed + head included.
    pub fn load_1gpu_with_options(
        model_dir: &Path,
        dflash2_dir: Option<&Path>,
        enable_vision: bool,
        max_chunk_tokens: usize,
        max_seq_len: usize,
    ) -> Result<Self, String> {
        Self::load_1gpu_on_device_with_options(
            model_dir,
            dflash2_dir,
            enable_vision,
            max_chunk_tokens,
            max_seq_len,
            0,
        )
    }

    /// Single-GPU load path pinned to an explicit CUDA device `dev` (used by `Qwen4ReplicaPool` `4xDP1`).
    pub fn load_1gpu_on_device_with_options(
        model_dir: &Path,
        dflash2_dir: Option<&Path>,
        enable_vision: bool,
        max_chunk_tokens: usize,
        max_seq_len: usize,
        dev: i32,
    ) -> Result<Self, String> {
        let n_layers = crate::models::load_family_config(model_dir)?.0.text_config.num_hidden_layers;
        let splits = [(0usize, n_layers)];
        let devs = [dev];
        let desc = format!("GPU {}", dev);
        Self::load_with_splits(
            model_dir,
            dflash2_dir,
            enable_vision,
            max_chunk_tokens,
            max_seq_len,
            &splits,
            &devs,
            (dev as usize) + 1,
            &format!("CUDA device {}", dev),
            &desc,
            &desc,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn load_with_splits(
        model_dir: &Path,
        dflash2_dir: Option<&Path>,
        enable_vision: bool,
        max_chunk_tokens: usize,
        max_seq_len: usize,
        splits: &[(usize, usize)],
        stage_devs: &[i32],
        min_devices: usize,
        min_devices_desc: &str,
        topology_desc: &str,
        done_desc: &str,
    ) -> Result<Self, String> {
        let n_dev = device_count()?;
        if (n_dev as usize) < min_devices {
            return Err(format!("expected {}, found {}", min_devices_desc, n_dev));
        }
        if stage_devs.len() != splits.len() {
            return Err(format!("stage_devs len {} != splits len {}", stage_devs.len(), splits.len()));
        }
        let (config, family) = crate::models::load_family_config(model_dir)?;
        // Family view of the engine-facing text config: GLM = identity, qwen4 =
        // its own schema mapped onto the GLM-shaped TextConfig.
        let mut config = config;
        config.text_config = family.engine_text_config(&config)?;

        let t0 = Instant::now();
        eprintln!(
            "[breadgin-engine] Loading {} W4A16 (Marlin-repacked sm_80, vision={}) across {} (splits={:?}, devs={:?})...",
            family.display_name(),
            enable_vision && config.vision_config.is_some(),
            topology_desc,
            splits,
            stage_devs
        );

        let tc = &config.text_config;
        let layer_plans = family.layer_plan(&config)?;
        let expert_headroom = family.expert_headroom(&config);
        let mut stages = Vec::with_capacity(splits.len());
        // Load stages sequentially so single SATA SSD reads sequentially without 4-way seek thrashing
        for (stage_idx, &(lo, hi)) in splits.iter().enumerate() {
            let dev = stage_devs[stage_idx];
            set_device(dev)?;
            set_stream(std::ptr::null_mut())?;
            let (_, total_hbm) = mem_get_info(dev)?;
            let layers_list: Vec<usize> = (lo..hi).collect();
            let include_embed = stage_idx == 0;
            let include_head = stage_idx + 1 == splits.len();
            let shards = ModelShards::open_for_layers(model_dir, &layers_list, include_embed, include_head)?;

            let stream = CudaStream::new(dev)?;
            let cublas = CublasHandle::new(dev)?;
            cublas.set_stream(&stream)?;
            let side_stream = CudaStream::new(dev)?;
            let side_cublas = CublasHandle::new(dev)?;
            side_cublas.set_stream(&side_stream)?;
            let ev_fork = CudaEvent::new(dev)?;
            let ev_join = CudaEvent::new(dev)?;
            // Count DFlash2 tap layers landing in this stage's [lo, hi) range so aux_slots is
            // sized correctly (4-GPU splits hold <= 2 taps per stage; 1 GPU holds all 5).
            // BREADGIN_Q4_TRACE_LAYERS=0,1,... overrides: one aux slot per traced layer
            // (qwen4-only layer-trace bisect tooling, no dflash2 required).
            let df_taps_in_stage = dflash2_dir
                .map(|dir| -> Result<usize, String> {
                    let cfg_txt = std::fs::read_to_string(dir.join("config.json"))
                        .map_err(|e| format!("read dflash2 config: {}", e))?;
                    let df_cfg: DFlash2Config = serde_json::from_str(&cfg_txt)
                        .map_err(|e| format!("parse dflash2 config: {}", e))?;
                    Ok(df_cfg
                        .dflash_config
                        .target_layer_ids
                        .iter()
                        .filter(|&&t| t >= lo && t < hi)
                        .count())
                })
                .transpose()?
                .unwrap_or(0);
            let aux_taps_in_stage = qwen4_trace_layers()
                .map(|t| if std::env::var("BREADGIN_Q4_TRACE_INTRA").is_ok() { t.len() * 7 } else { t.len() })
                .unwrap_or(df_taps_in_stage);
            // Always reserve >=1 aux tap slot on Qwen4 (~8 MiB) for native JEPA v3 Layer-23 extraction!
            let aux_taps_in_stage = if family.id() == "qwen4" {
                aux_taps_in_stage.max(1)
            } else {
                aux_taps_in_stage
            };
            let scratch = DeviceScratch::new(
                dev,
                max_chunk_tokens,
                tc,
                expert_headroom,
                aux_taps_in_stage,
                family.qwen4_dims(&config).as_ref(),
            )?;

            let mut fixed_bytes = 0u64;
            let mut expert_bytes = 0u64;

            let embed_tokens = if include_embed {
                let b = load_bf16_buf(&shards, dev, family.embed_tokens_name())?;
                fixed_bytes += b.bytes as u64;
                Some(b)
            } else {
                None
            };
            let d_tokens = if include_embed {
                Some(DeviceBuf::alloc(dev, max_chunk_tokens * 4)?)
            } else {
                None
            };

            let mut layers = Vec::with_capacity(hi - lo);
            for li in lo..hi {
                let lw = family.load_layer_weights(&shards, dev, &config, tc, layer_plans[li], li)?;
                fixed_bytes += lw.fixed_bytes;
                expert_bytes += lw.expert_bytes;
                layers.push(lw);
            }

            let (final_norm, lm_head, d_logits, d_argmax_ids) = if include_head {
                // Families without a dedicated final-norm tensor (qwen4: the role
                // is played by hyper_connection_mixer.hc_norm, loaded as a
                // top-level extra) leave final_norm empty here.
                let fn_b = match family.final_norm_name() {
                    Some(name) => Some(load_bf16_buf(&shards, dev, name)?),
                    None => None,
                };
                let lh_b = load_bf16_buf(&shards, dev, family.lm_head_name())?;
                let dl = DeviceBuf::alloc(dev, MAX_SPEC_BLOCK * tc.vocab_size * 4)?;
                let da = DeviceBuf::alloc(dev, MAX_SPEC_BLOCK * 4)?;
                fixed_bytes += (fn_b.as_ref().map(|b| b.bytes).unwrap_or(0) + lh_b.bytes) as u64;
                (fn_b, Some(lh_b), Some(dl), Some(da))
            } else {
                (None, None, None, None)
            };

            // Family-specific top-level tensors (qwen4/agnes: hyper_connection_mixer)
            // live on the head stage (which is also stage 0 in 1-GPU mode).
            let top_level_extras = if include_head {
                let extras = family.load_top_level_extras(&shards, dev)?;
                fixed_bytes += extras.iter().map(|(_, b)| b.bytes as u64).sum::<u64>();
                extras
            } else {
                Vec::new()
            };

            sync_device()?;
            let (free_after, _) = mem_get_info(dev)?;
            eprintln!(
                "[breadgin-engine] GPU {} ready: layers {}..{} | fixed={:.2} GiB experts={:.2} GiB free={:.2} GiB",
                dev, lo, hi - 1,
                fixed_bytes as f64 / 1073741824.0,
                expert_bytes as f64 / 1073741824.0,
                free_after as f64 / 1073741824.0,
            );

            stages.push(StageRunner {
                dev,
                family_id: family.id(),
                qwen4_rope_theta: family.qwen4_rope_theta(&config),
                layer_start: lo, layer_end: hi, stream, cublas, side_stream, side_cublas, ev_fork, ev_join, scratch, layers,
                top_level_extras,
                embed_tokens, final_norm, lm_head, d_tokens, d_logits, d_argmax_ids,
                fixed_bytes, expert_bytes, total_hbm_bytes: total_hbm as u64,
            });
        }

        let vision = if enable_vision {
            if let Some(ref vcfg) = config.vision_config {
                let first_dev = stages[0].dev;
                set_device(first_dev)?;
                set_stream(std::ptr::null_mut())?;
                let vis = VisionEncoder::load(model_dir, vcfg, first_dev)?;
                sync_device()?;
                Some(vis)
            } else {
                None
            }
        } else {
            None
        };

        let dflash2 = if let Some(df_dir) = dflash2_dir {
            let emb0 = stages[0].embed_tokens.as_ref().unwrap();
            let last_dev = stages.last().unwrap().dev;
            set_device(last_dev)?;
            set_stream(std::ptr::null_mut())?;
            // Qwen4-only drafter K override (BREADGIN_DFLASH2_K, 1..=7): GLM drafter
            // path is untouched (force_k = None).
            let force_k = if family.id() == "qwen4" {
                std::env::var("BREADGIN_DFLASH2_K")
                    .ok()
                    .and_then(|v| v.parse::<usize>().ok())
                    .filter(|k| (1..=7).contains(k))
            } else {
                None
            };
            let df = DFlash2Model::load(df_dir, emb0, last_dev, max_chunk_tokens, force_k)?;
            sync_device()?;
            Some(df)
        } else {
            None
        };

        eprintln!("[breadgin-engine] All {} loaded in {:.2}s!", done_desc, t0.elapsed().as_secs_f64());
        Ok(Self { config, family, stages, dflash2, mtp: None, vision, max_chunk_tokens, max_seq_len })
    }

    /// Compute exact max context length per slot and total KV pool capacity from actual free VRAM across all 4 GPUs.
    /// `gpu_memory_utilization` (e.g. 0.90) controls how much of total GPU HBM may be used.
    /// If `requested_max_seq == 0`, maximizes context length per slot up to the VRAM ceiling (capped at 1,048,576 by default if > 1M, or exact pool).
    /// Family-specific hard cap on per-slot max_seq. Qwen4's QSA indexer
    /// kernel keeps its per-block score table in STATIC shared memory
    /// (QSA_MAX_BLOCKS 4096 in breadgin_kernels.cu); with indexer_compress_ratio 4
    /// that bounds the addressable sequence at 16384 tokens. GLM: uncapped.
    pub fn family_max_seq_cap(&self) -> Option<usize> {
        if self.family.id() == "qwen4" {
            let tc = &self.config.text_config;
            Some(4096usize * tc.index_compress_ratio.max(1))
        } else {
            None
        }
    }

    pub fn compute_auto_kv_capacity(
        &self,
        gpu_memory_utilization: f64,
        num_slots: usize,
        requested_max_seq: usize,
    ) -> Result<(usize, usize), String> {
        let tc = &self.config.text_config;
        let slots = num_slots.max(1);
        let util = gpu_memory_utilization.clamp(0.50, 0.96);
        let bytes_per_tok_per_dsa = tc.kv_lora_rank * 2
            + tc.index_head_dim * 2
            + tc.index_head_dim * 2
            + (tc.index_head_dim * 2) / tc.index_kpool.max(1); // 1600 B/tok
        let qkv = tc.linear_num_heads * tc.linear_head_dim;
        let ksz = tc.linear_conv_kernel_dim;
        let kda_snap_bytes = 3 * qkv * ksz * 2
            + tc.linear_num_heads * tc.linear_head_dim * tc.linear_head_dim * 4;
        // Include 2 per-slot KDA prefix-cache snapshots (prompt-end + system+tools preamble)
        let kda_layer_bytes = kda_snap_bytes * 3
            + 3 * MAX_SPEC_BLOCK * qkv * ksz * 2
            + 3 * MAX_SPEC_BLOCK * qkv * 2
            + MAX_SPEC_BLOCK * qkv * 4
            + MAX_SPEC_BLOCK * tc.linear_num_heads * 4;
        let dflash_cache_bytes = if self.dflash2.is_some() {
            let ring_b = 40 * 1024 * 1024;
            let tap_b = 5 * self.max_chunk_tokens * tc.hidden_size * 2;
            // Live ring + 2 prefix-cache snapshots
            ring_b * 3 + tap_b + 8 * 1024 * 1024
        } else {
            0
        };

        let mut min_slot_max_seq = usize::MAX;
        for (stage_idx, st) in self.stages.iter().enumerate() {
            let (free_b, total_b) = mem_get_info(st.dev)?;
            let vision_scratch_reserve = if stage_idx == 0 && self.vision.is_some() {
                512 * 1024 * 1024
            } else {
                0
            };
            let reserve_b = (((1.0 - util) * total_b as f64) as usize).max(768 * 1024 * 1024) + vision_scratch_reserve;
            let usable_b = free_b.saturating_sub(reserve_b);
            let n_kda = st.layers.iter().filter(|l| matches!(l.attn, AttnWeights::Kda(_))).count();
            let n_dsa = st.layers.iter().filter(|l| matches!(l.attn, AttnWeights::Dsa(_))).count();
            let n_gdn = st.layers.iter().filter(|l| matches!(l.attn, AttnWeights::Gdn(_))).count();
            let n_qsa = st.layers.iter().filter(|l| matches!(l.attn, AttnWeights::Qsa(_))).count();
            // Qwen4 GDN fixed per-slot state: fused conv [qkv, ksz] BF16 + recurrent
            // [v_heads, head_dim, head_dim] FP32.
            let gdn_layer_bytes = tc.linear_num_heads * tc.linear_head_dim * (tc.linear_conv_kernel_dim - 1) * 2
                + tc.gdn_value_heads * tc.linear_head_dim * tc.linear_head_dim * 4;
            // Qwen4 QSA per-token bytes: KV (kv_heads x head_dim x K+V, BF16,
            // head-major) + pooled indexer keys (1 per compress_ratio tokens,
            // indexer_head_dim BF16). Fixed per-layer tail: 3 raw keys BF16 +
            // 3 cos||sin F32 rows + d_past (QSA_MATH.md §4 geometry).
            let qsa_bytes_per_tok = tc.num_key_value_heads * tc.qk_head_dim * 2 * 2
                + tc.index_head_dim * 2 / tc.index_compress_ratio.max(1);
            let qsa_fixed_bytes = 3 * tc.index_head_dim * 2 + 3 * tc.qk_head_dim * 2 * 4 + 4;
            let fixed_slots_b = slots * (n_kda * kda_layer_bytes + n_gdn * gdn_layer_bytes
                + n_qsa * qsa_fixed_bytes
                + if stage_idx + 1 == self.stages.len() { dflash_cache_bytes } else { 0 });
            let kv_budget_b = usable_b.saturating_sub(fixed_slots_b);
            let mut max_toks_dev = usize::MAX;
            if n_dsa > 0 {
                max_toks_dev = max_toks_dev.min(kv_budget_b / (n_dsa * bytes_per_tok_per_dsa * slots));
            }
            if n_qsa > 0 {
                max_toks_dev = max_toks_dev.min(kv_budget_b / (n_qsa * qsa_bytes_per_tok * slots));
            }
            if n_dsa == 0 && n_qsa == 0 {
                continue;
            }
            min_slot_max_seq = min_slot_max_seq.min(max_toks_dev);
        }
        // Align down to 4096 tokens cleanly
        let max_vram_seq_per_slot = (min_slot_max_seq / 4096) * 4096;
        let eff_max_seq = if requested_max_seq == 0 {
            max_vram_seq_per_slot
        } else {
            requested_max_seq.min(max_vram_seq_per_slot)
        };
        let eff_max_seq = match self.family_max_seq_cap() {
            Some(c) => eff_max_seq.min(c),
            None => eff_max_seq,
        };
        if max_vram_seq_per_slot < 4096 || eff_max_seq < 64 {
            return Err(format!(
                "Insufficient VRAM for {} slots at util={:.2} (only {} tokens/slot fit)",
                slots, util, max_vram_seq_per_slot
            ));
        }
        Ok((eff_max_seq, eff_max_seq * slots))
    }

    pub fn alloc_seq_cache(&self, max_seq: usize) -> Result<SeqCache, String> {
        let tc = &self.config.text_config;
        let eff_max = if self.max_seq_len == 0 { max_seq } else { max_seq.min(self.max_seq_len) };
        // Qwen4 QSA indexer shared-memory bound (see family_max_seq_cap).
        let eff_max = match self.family_max_seq_cap() {
            Some(c) => eff_max.min(c),
            None => eff_max,
        };
        let mut stage_states = Vec::with_capacity(self.stages.len());
        let mut kda_bytes_per_dev = Vec::with_capacity(self.stages.len());
        let mut dsa_bytes_per_dev = Vec::with_capacity(self.stages.len());

        for st in &self.stages {
            set_device(st.dev)?;
            set_stream(std::ptr::null_mut())?;
            let mut local = Vec::with_capacity(st.layers.len());
            let (mut kda_b, mut dsa_b) = (0u64, 0u64);
            for lw in &st.layers {
                match lw.attn {
                    AttnWeights::Kda(_) => {
                        let ks = KdaLayerState::new(st.dev, tc)?;
                        kda_b += ks.bytes;
                        local.push(LayerState::Kda(ks));
                    }
                    AttnWeights::Dsa(_) => {
                        let ds = DsaLayerState::new(st.dev, eff_max, tc)?;
                        dsa_b += ds.bytes;
                        local.push(LayerState::Dsa(ds));
                    }
                    AttnWeights::Gdn(_) => {
                        let gs = GdnLayerState::new(st.dev, tc)?;
                        kda_b += gs.bytes; // recurrent-state ledger bucket
                        local.push(LayerState::Gdn(gs));
                    }
                    AttnWeights::Qsa(_) => {
                        let qs = QsaLayerState::new(st.dev, eff_max, tc)?;
                        dsa_b += qs.bytes; // KV+indexer ledger bucket
                        local.push(LayerState::Qsa(qs));
                    }
                }
            }
            // Qwen4: one trailing per-slot PLE n-gram state (layer-1 conv state
            // + host history mirror), indexed `st.layers.len()` by the qwen4
            // stage body.
            if st.family_id == "qwen4" {
                let ps = crate::qwen4_forward::Qwen4PleState::new(st.dev, tc)?;
                dsa_b += ps.bytes;
                local.push(LayerState::Qwen4Ple(ps));
            }
            sync_device()?;
            stage_states.push(local);
            kda_bytes_per_dev.push(kda_b);
            dsa_bytes_per_dev.push(dsa_b);
        }
        Ok(SeqCache {
            max_seq: eff_max,
            seq_len: 0,
            pending_accept: 0,
            ema_accept: 4.5,
            stage_states,
            kda_bytes_per_dev,
            dsa_bytes_per_dev,
            warmed_s1: false,
            warmed_spec: [false, false, false],
            graphs_s1: None,
            doorbell: None,
            graphs_spec: [None, None, None],
            qwen4_spec_snap: None,
        })
    }

    pub fn alloc_dflash2_cache(&self, max_seq: usize) -> Result<Option<DFlash2Cache>, String> {
        if let Some(ref df) = self.dflash2 {
            set_device(df.dev)?;
            set_stream(std::ptr::null_mut())?;
            let eff_max = if self.max_seq_len == 0 { max_seq } else { max_seq.min(self.max_seq_len) };
            let c = DFlash2Cache::new(df.dev, eff_max, self.max_chunk_tokens, &df.cfg)?;
            sync_device()?;
            Ok(Some(c))
        } else {
            Ok(None)
        }
    }

    pub fn populate_profiler_ledgers(&self, profiler: &mut Profiler, cache: &SeqCache) {
        for (i, st) in self.stages.iter().enumerate() {
            let kda_b = cache.kda_bytes_per_dev[i];
            let dsa_b = cache.dsa_bytes_per_dev[i];
            let ws_b = st.scratch.total_bytes;
            let reserved = st.fixed_bytes + st.expert_bytes + kda_b + dsa_b + ws_b;
            profiler.set_device_ledger(DeviceMemoryLedger {
                device_id: st.dev as usize,
                fixed_weights_bytes: st.fixed_bytes,
                expert_weights_bytes: st.expert_bytes,
                kda_state_bytes: kda_b,
                dsa_kv_index_bytes: dsa_b,
                staging_workspace_bytes: ws_b,
                active_bytes: reserved,
                reserved_bytes: reserved,
                total_hbm_bytes: st.total_hbm_bytes,
                physical_link_counters: "UNAVAILABLE (not probed; Stage 1 measured PCIe Gen2 x4 ~1.60 GB/s via host)".to_string(),
            });
        }
    }

    /// Flush any uncommitted speculative KDA accept before running non-speculative forward.
    fn flush_pending_kda(&self, cache: &mut SeqCache) -> Result<(), String> {
        if cache.pending_accept == 0 {
            return Ok(());
        }
        let tc = &self.config.text_config;
        let h_i = tc.linear_num_heads as i32;
        let hd_i = tc.linear_head_dim as i32;
        let qkv_i = h_i * hd_i;
        let ksz = tc.linear_conv_kernel_dim as i32;
        let params: [i32; 2] = [cache.seq_len as i32, cache.pending_accept as i32];
        let p_bytes = unsafe { std::slice::from_raw_parts(params.as_ptr() as *const u8, 8) };

        for (stage_idx, st) in self.stages.iter().enumerate() {
            st.stream.activate()?;
            st.scratch.d_step_params.copy_from_host_async(p_bytes)?;
            let d_prev = unsafe { st.scratch.d_step_params.as_i32_ptr().add(1) };
            for (li, lw) in st.layers.iter().enumerate() {
                if let (AttnWeights::Kda(kda), LayerState::Kda(kst)) = (&lw.attn, &mut cache.stage_states[stage_idx][li]) {
                    check(unsafe {
                        breadgin_kernels::breadgin_causal_conv1d_silu_qkv_spec_d_bf16(
                            st.scratch.qkv_fused.as_ptr(),
                            kda.q_conv1d.as_ptr(), kda.k_conv1d.as_ptr(), kda.v_conv1d.as_ptr(),
                            kst.conv_q.as_mut_ptr(), kst.conv_k.as_mut_ptr(), kst.conv_v.as_mut_ptr(),
                            kst.conv_hist_q.as_mut_ptr(), kst.conv_hist_k.as_mut_ptr(), kst.conv_hist_v.as_mut_ptr(),
                            d_prev, st.scratch.qkv_d.as_mut_ptr(), st.scratch.qkv_e.as_mut_ptr(), st.scratch.qkv_f.as_mut_ptr(),
                            0, qkv_i, ksz,
                        )
                    }, "flush_cqkv")?;
                    check(unsafe {
                        breadgin_kernels::breadgin_kda_recurrent_spec_d(
                            kst.pend_q.as_ptr(), kst.pend_k.as_ptr(), kst.pend_v.as_ptr(),
                            kst.pend_g.as_f32_ptr(), kst.pend_beta.as_f32_ptr(), d_prev,
                            st.scratch.qkv_d.as_ptr(), st.scratch.qkv_e.as_ptr(), st.scratch.qkv_f.as_ptr(),
                            st.scratch.g_f32.as_f32_ptr(), st.scratch.beta_f32.as_f32_ptr(), 0,
                            kst.recurrent.as_f32_mut_ptr(), st.scratch.qkv_c.as_mut_ptr(), h_i, hd_i,
                        )
                    }, "flush_kda_rec")?;
                }
            }
            st.stream.sync()?;
        }
        cache.pending_accept = 0;
        Ok(())
    }

    /// Flush any uncommitted speculative qwen4 state (deferred commit) before
    /// running a non-speculative forward: rolls GDN conv/recurrent, QSA tails
    /// and PLE conv from the per-row histories using d_step_params[1] =
    /// pending_accept (the spec kernels with S=0 commit exactly the accepted
    /// prefix — the same kernels the next verify pass would run). The PLE host
    /// mirror is already at the committed prefix (step_dflash2_greedy folds it
    /// in at commit time; spec passes never advance it).
    fn flush_pending_qwen4(&self, cache: &mut SeqCache) -> Result<(), String> {
        if cache.pending_accept == 0 {
            return Ok(());
        }
        let tc = &self.config.text_config;
        let qkv = (tc.linear_num_heads * tc.linear_head_dim) as i32;
        let ksz = tc.linear_conv_kernel_dim as i32;
        let v_heads = tc.gdn_value_heads as i32;
        let hk = ((tc.linear_num_heads - tc.gdn_value_heads) / 2) as i32;
        let hcd = (tc.hc_mult * tc.hidden_size) as i32;
        let params: [i32; 2] = [cache.seq_len as i32, cache.pending_accept as i32];
        let p_bytes = unsafe { std::slice::from_raw_parts(params.as_ptr() as *const u8, 8) };
        for (stage_idx, st) in self.stages.iter().enumerate() {
            if st.family_id != "qwen4" {
                continue;
            }
            st.stream.activate()?;
            st.scratch.d_step_params.copy_from_host_async(p_bytes)?;
            let d_prev = unsafe { st.scratch.d_step_params.as_i32_ptr().add(1) };
            let q4 = st.scratch.qwen4.as_ref().ok_or("qwen4: scratch not allocated")?;
            for (li, lw) in st.layers.iter().enumerate() {
                match (&lw.attn, &mut cache.stage_states[stage_idx][li]) {
                    (AttnWeights::Gdn(g), LayerState::Gdn(gst)) => {
                        check(unsafe {
                            breadgin_kernels::breadgin_qgdn_conv1d_silu_spec_d(
                                q4.gdn_qkv.as_ptr(), g.conv1d.as_ptr(),
                                gst.conv.as_mut_ptr(), gst.conv_hist.as_mut_ptr(),
                                d_prev, q4.gdn_y.as_mut_ptr(), 0, qkv, ksz,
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
            if let (Some(lw), Some(crate::model::LayerState::Qwen4Ple(p))) =
                (st.layers.get(1), cache.stage_states[stage_idx].get_mut(n_layers))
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
            st.stream.sync()?;
        }
        cache.pending_accept = 0;
        Ok(())
    }

    /// Execute one stage's entire GPU body on `st.stream` (100% CUDA-Graph captureable when `profiler` is None!).
    #[allow(clippy::too_many_arguments)]
    pub fn run_stage_body_raw(
        st: &StageRunner,
        is_first_stage: bool,
        is_last_stage: bool,
        tc: &TextConfig,
        tap_layers_0based: Option<&[usize]>,
        stage_states: &mut [LayerState],
        s: usize,
        speculative_mode: bool,
        capture_aux: bool,
        include_head_argmax: Option<usize>, // Some(1) for last-token greedy, Some(b) for all-b spec verify
        step_id: u64,
        phase: Phase,
        visual_splices: Option<(&DeviceBuf, &[(usize, usize, usize)])>,
        mut profiler: Option<&mut Profiler>,
    ) -> Result<(), String> {
        let s_i = s as i32;
        let d_i = tc.hidden_size as i32;
        let h_i = tc.hc_mult as i32;

        // Non-GLM families dispatch to their own stage body (supports both 1-GPU DP1 and 4-GPU PP4).
        if st.family_id != "glm5" {
            return crate::qwen4_forward::run_qwen4_stage_body_raw(
                st,
                is_first_stage,
                is_last_stage,
                stage_states,
                tc,
                s,
                speculative_mode,
                include_head_argmax,
                step_id,
                phase,
                tap_layers_0based,
                capture_aux,
                profiler,
            );
        }

        if is_first_stage {
            let d_toks = st.d_tokens.as_ref().unwrap();
            check(unsafe { breadgin_kernels::breadgin_embedding_bf16(st.embed_tokens.as_ref().unwrap().as_ptr(), d_toks.as_i32_ptr(), st.scratch.collapsed.as_mut_ptr(), s_i, d_i) }, "embedding")?;
            if let Some((vis_buf, splices)) = visual_splices {
                let row_bytes = tc.hidden_size * 2;
                for &(chunk_off, vis_off, cnt) in splices {
                    let dst = unsafe { (st.scratch.collapsed.as_mut_ptr() as *mut u8).add(chunk_off * row_bytes) as *mut c_void };
                    let src = unsafe { (vis_buf.as_ptr() as *const u8).add(vis_off * row_bytes) as *const c_void };
                    check(unsafe { breadgin_kernels::breadgin_memcpy_d2d_async(dst, src, cnt * row_bytes) }, "visual_splice_d2d")?;
                }
            }
            check(unsafe { breadgin_kernels::breadgin_mhc_expand_bf16(st.scratch.collapsed.as_ptr(), st.scratch.streams_a.as_mut_ptr(), s_i, h_i, d_i) }, "mhc_expand")?;
        }

        let overlap = SideOverlap {
            main_stream: &st.stream,
            side_stream: &st.side_stream,
            side_cublas: &st.side_cublas,
            ev_fork: &st.ev_fork,
            ev_join: &st.ev_join,
        };
        let mut local_tap_slot = 0usize;
        for (li, lw) in st.layers.iter().enumerate() {
            run_layer_forward_d(
                lw,
                &mut stage_states[li],
                &st.cublas,
                &st.scratch,
                tc,
                &st.scratch.streams_a,
                &st.scratch.streams_b,
                s,
                step_id,
                phase,
                speculative_mode,
                Some(&overlap),
                profiler.as_deref_mut(),
            )?;
            if capture_aux {
                if let Some(taps) = tap_layers_0based {
                    if taps.contains(&lw.layer_idx) {
                        check(unsafe {
                            breadgin_kernels::breadgin_mhc_head_mean_bf16(
                                st.scratch.streams_a.as_ptr(),
                                st.scratch.aux_slots[local_tap_slot].as_mut_ptr(),
                                s_i, h_i, d_i,
                            )
                        }, "aux_mhc_mean")?;
                        local_tap_slot += 1;
                    }
                }
            }
        }

        if is_last_stage {
            check(unsafe { breadgin_kernels::breadgin_mhc_head_mean_bf16(st.scratch.streams_a.as_ptr(), st.scratch.collapsed.as_mut_ptr(), s_i, h_i, d_i) }, "mhc_head_mean")?;
            check(unsafe { breadgin_kernels::breadgin_rmsnorm_bf16(st.scratch.collapsed.as_ptr(), st.final_norm.as_ref().unwrap().as_ptr(), st.scratch.normed.as_mut_ptr(), s_i, d_i, tc.rms_norm_eps) }, "final_norm")?;
            if let Some(n_logits) = include_head_argmax {
                let d_logits = st.d_logits.as_ref().unwrap();
                let d_argmax = st.d_argmax_ids.as_ref().unwrap();
                let src_ptr = if n_logits == 1 {
                    unsafe { (st.scratch.normed.as_ptr() as *const u8).add((s - 1) * tc.hidden_size * 2) as *const c_void }
                } else {
                    st.scratch.normed.as_ptr()
                };
                check(unsafe {
                    breadgin_kernels::breadgin_linear_bf16_to_f32(
                        st.cublas.raw, src_ptr, st.lm_head.as_ref().unwrap().as_ptr(),
                        d_logits.as_f32_mut_ptr(), n_logits as i32, tc.vocab_size as i32, d_i,
                    )
                }, "lm_head")?;
                check(unsafe {
                    breadgin_kernels::breadgin_argmax_batch_f32_dev(
                        d_logits.as_f32_ptr(), n_logits as i32, tc.vocab_size as i32, d_argmax.as_i32_mut_ptr(),
                    )
                }, "argmax_dev")?;
            }
        }
        Ok(())
    }

    /// True Multi-User Micro-Batched Stage Execution (`slices.len() >= 2`, e.g. 2 users x S=4 = S_tot=8)!
    /// Shares 100% of KDA/DSA/Dense/Shared/mHC/lm_head BF16 weights AND overlapping MoE experts across all users
    /// in the micro-batch while keeping every user's KDA state and DSA KV cache strictly isolated by `slot_id`!
    /// Caller must upload `[past_len_0, prev_acc_0, past_len_1, prev_acc_1, ...]` into `st.scratch.d_step_params`.
    #[allow(clippy::too_many_arguments)]
    pub fn run_stage_batch_body(
        st: &StageRunner,
        is_first_stage: bool,
        is_last_stage: bool,
        tc: &TextConfig,
        tap_layers_0based: Option<&[usize]>,
        all_slot_states: &mut [Vec<LayerState>],
        slices: &[BatchSlice],
        total_s: usize,
        capture_aux: bool,
    ) -> Result<(), String> {
        let s_i = total_s as i32;
        let d_i = tc.hidden_size as i32;
        let h_i = tc.hc_mult as i32;
        let sc = &st.scratch;
        let cublas = &st.cublas;
        let overlap = SideOverlap {
            main_stream: &st.stream,
            side_stream: &st.side_stream,
            side_cublas: &st.side_cublas,
            ev_fork: &st.ev_fork,
            ev_join: &st.ev_join,
        };

        if is_first_stage {
            let d_toks = st.d_tokens.as_ref().unwrap();
            check(unsafe { breadgin_kernels::breadgin_embedding_bf16(st.embed_tokens.as_ref().unwrap().as_ptr(), d_toks.as_i32_ptr(), sc.collapsed.as_mut_ptr(), s_i, d_i) }, "b_embed")?;
            check(unsafe { breadgin_kernels::breadgin_mhc_expand_bf16(sc.collapsed.as_ptr(), sc.streams_a.as_mut_ptr(), s_i, h_i, d_i) }, "b_mhc_exp")?;
        }

        let lin_h = tc.linear_num_heads as i32;
        let lin_hd = tc.linear_head_dim as i32;
        let qkv_i = lin_h * lin_hd;
        let ksz = tc.linear_conv_kernel_dim as i32;
        let fgb_i = 2 * lin_hd + lin_h;

        let dsa_h = tc.num_attention_heads as i32;
        let q_rank = tc.q_lora_rank as i32;
        let kv_rank = tc.kv_lora_rank as i32;
        let qk_dim = tc.qk_nope_head_dim as i32;
        let v_dim = tc.v_head_dim as i32;
        let ih = tc.index_n_heads as i32;
        let id = tc.index_head_dim as i32;
        let kpool = tc.index_kpool as i32;
        let in_dim = q_rank + kv_rank + 2 * id + ih;
        let qb_dim = dsa_h * qk_dim;
        let idxq_dim = ih * id;
        let dsa_scale = 1.0f32 / (tc.qk_nope_head_dim as f32).sqrt();
        let topk_w = (tc.index_topk + tc.index_kpool - 1) as i32;

        let mut local_tap_slot = 0usize;
        for (li, lw) in st.layers.iter().enumerate() {
            // 1. Batched mHC pre + input layernorm
            check(unsafe {
                breadgin_kernels::breadgin_mhc_pre(
                    sc.streams_a.as_ptr(), lw.attn_hc.as_ref().unwrap().fn_w.as_ptr(),
                    lw.attn_hc.as_ref().unwrap().base.as_f32_ptr(), lw.attn_hc.as_ref().unwrap().scale.as_f32_ptr(),
                    sc.mhc_flat_f32.as_f32_mut_ptr(), sc.mhc_mix_f32.as_f32_mut_ptr(),
                    sc.mhc_post_f32.as_f32_mut_ptr(), sc.mhc_comb_f32.as_f32_mut_ptr(),
                    sc.collapsed.as_mut_ptr(), s_i, h_i, d_i, tc.rms_norm_eps, tc.hc_eps, tc.hc_sinkhorn_iters as i32,
                )
            }, "b_mhc_pre_a")?;
            check(unsafe { breadgin_kernels::breadgin_rmsnorm_bf16(sc.collapsed.as_ptr(), lw.input_layernorm.as_ref().unwrap().as_ptr(), sc.normed.as_mut_ptr(), s_i, d_i, tc.rms_norm_eps) }, "b_in_ln")?;

            // 2. Attention: batched projections + per-slot stateful recurrence / sparse MLA
            match &lw.attn {
                AttnWeights::Gdn(_) | AttnWeights::Qsa(_) => {
                    return Err(format!(
                        "forward not implemented for family 'qwen4' (layer {} Gdn/Qsa)",
                        lw.layer_idx
                    ));
                }
                AttnWeights::Kda(kda) => {
                    check(unsafe { breadgin_kernels::breadgin_linear_bf16(cublas.raw, sc.normed.as_ptr(), kda.qkv_proj.as_ptr(), sc.qkv_fused.as_mut_ptr(), s_i, 3 * qkv_i, d_i) }, "b_kda_qkv")?;
                    check(unsafe { breadgin_kernels::breadgin_linear_bf16(cublas.raw, sc.normed.as_ptr(), kda.fgb_proj.as_ptr(), sc.fgb_fused.as_mut_ptr(), s_i, fgb_i, d_i) }, "b_kda_fgb")?;
                    check(unsafe { breadgin_kernels::breadgin_split_fgb_bf16(sc.fgb_fused.as_ptr(), sc.f_mid.as_mut_ptr(), sc.g_mid.as_mut_ptr(), sc.b_raw.as_mut_ptr(), s_i, lin_hd, lin_h) }, "b_kda_sfgb")?;
                    check(unsafe { breadgin_kernels::breadgin_linear_bf16(cublas.raw, sc.f_mid.as_ptr(), kda.f_b_proj.as_ptr(), sc.qkv_a.as_mut_ptr(), s_i, qkv_i, lin_hd) }, "b_kda_fb")?;
                    check(unsafe {
                        breadgin_kernels::breadgin_kda_forget_beta(
                            sc.qkv_a.as_ptr(), kda.dt_bias.as_f32_ptr(), kda.a_log.as_f32_ptr(),
                            sc.b_raw.as_ptr(), sc.g_f32.as_f32_mut_ptr(), sc.beta_f32.as_f32_mut_ptr(),
                            s_i, lin_h, lin_hd, tc.linear_lower_bound,
                        )
                    }, "b_kda_fb_act")?;

                    let mut tok_off = 0usize;
                    for (ui, sl) in slices.iter().enumerate() {
                        let su_i = sl.s as i32;
                        let d_prev = unsafe { sc.d_step_params.as_i32_ptr().add(ui * 2 + 1) };
                        let LayerState::Kda(kst) = &mut all_slot_states[sl.slot_id][li] else {
                            return Err("batch KDA state mismatch".to_string());
                        };
                        let qkv_u = unsafe { (sc.qkv_fused.as_ptr() as *const u8).add(tok_off * (3 * qkv_i as usize) * 2) as *const c_void };
                        let qd_u = unsafe { (sc.qkv_d.as_mut_ptr() as *mut u8).add(tok_off * (qkv_i as usize) * 2) as *mut c_void };
                        let qe_u = unsafe { (sc.qkv_e.as_mut_ptr() as *mut u8).add(tok_off * (qkv_i as usize) * 2) as *mut c_void };
                        let qf_u = unsafe { (sc.qkv_f.as_mut_ptr() as *mut u8).add(tok_off * (qkv_i as usize) * 2) as *mut c_void };
                        let qc_u = unsafe { (sc.qkv_c.as_mut_ptr() as *mut u8).add(tok_off * (qkv_i as usize) * 2) as *mut c_void };
                        let g_u = unsafe { sc.g_f32.as_f32_ptr().add(tok_off * (qkv_i as usize)) };
                        let b_u = unsafe { sc.beta_f32.as_f32_ptr().add(tok_off * (lin_h as usize)) };

                        check(unsafe {
                            breadgin_kernels::breadgin_causal_conv1d_silu_qkv_spec_d_bf16(
                                qkv_u, kda.q_conv1d.as_ptr(), kda.k_conv1d.as_ptr(), kda.v_conv1d.as_ptr(),
                                kst.conv_q.as_mut_ptr(), kst.conv_k.as_mut_ptr(), kst.conv_v.as_mut_ptr(),
                                kst.conv_hist_q.as_mut_ptr(), kst.conv_hist_k.as_mut_ptr(), kst.conv_hist_v.as_mut_ptr(),
                                d_prev, qd_u, qe_u, qf_u, su_i, qkv_i, ksz,
                            )
                        }, "b_kda_conv")?;
                        check(unsafe {
                            breadgin_kernels::breadgin_kda_recurrent_spec_d(
                                kst.pend_q.as_ptr(), kst.pend_k.as_ptr(), kst.pend_v.as_ptr(),
                                kst.pend_g.as_f32_ptr(), kst.pend_beta.as_f32_ptr(), d_prev,
                                qd_u, qe_u, qf_u, g_u, b_u, su_i,
                                kst.recurrent.as_f32_mut_ptr(), qc_u, lin_h, lin_hd,
                            )
                        }, "b_kda_rec")?;
                        check(unsafe {
                            breadgin_kernels::breadgin_kda_save_pending(
                                qd_u, qe_u, qf_u, g_u, b_u,
                                kst.pend_q.as_mut_ptr(), kst.pend_k.as_mut_ptr(), kst.pend_v.as_mut_ptr(),
                                kst.pend_g.as_f32_mut_ptr(), kst.pend_beta.as_f32_mut_ptr(),
                                su_i, qkv_i, lin_h,
                            )
                        }, "b_kda_pend")?;
                        tok_off += sl.s;
                    }

                    check(unsafe { breadgin_kernels::breadgin_linear_bf16(cublas.raw, sc.g_mid.as_ptr(), kda.g_b_proj.as_ptr(), sc.qkv_b.as_mut_ptr(), s_i, qkv_i, lin_hd) }, "b_kda_gb")?;
                    check(unsafe { breadgin_kernels::breadgin_rmsnorm_gated_bf16(sc.qkv_c.as_ptr(), sc.qkv_b.as_ptr(), kda.o_norm.as_ptr(), sc.qkv_d.as_mut_ptr(), s_i, lin_h, lin_hd, tc.rms_norm_eps) }, "b_kda_onorm")?;
                    check(unsafe { breadgin_kernels::breadgin_linear_bf16(cublas.raw, sc.qkv_d.as_ptr(), kda.o_proj.as_ptr(), sc.sublayer_out.as_mut_ptr(), s_i, d_i, qkv_i) }, "b_kda_o")?;
                }
                AttnWeights::Dsa(dsa) => {
                    check(unsafe { breadgin_kernels::breadgin_linear_bf16(cublas.raw, sc.normed.as_ptr(), dsa.in_proj.as_ptr(), sc.dsa_in_fused.as_mut_ptr(), s_i, in_dim, d_i) }, "b_dsa_in")?;
                    check(unsafe {
                        breadgin_kernels::breadgin_dsa_split_norm_bf16(
                            sc.dsa_in_fused.as_ptr(), dsa.q_a_layernorm.as_ptr(), dsa.kv_a_layernorm.as_ptr(),
                            dsa.idx_k_norm_w.as_ptr(), dsa.idx_k_norm_b.as_ptr(),
                            sc.q_resid.as_mut_ptr(), sc.kv_a_norm.as_mut_ptr(), sc.idx_k.as_mut_ptr(), sc.idx_gate.as_mut_ptr(), sc.idx_w.as_mut_ptr(),
                            s_i, q_rank, kv_rank, id, ih, tc.rms_norm_eps, 1e-6,
                        )
                    }, "b_dsa_sn")?;
                    check(unsafe { breadgin_kernels::breadgin_linear_bf16(cublas.raw, sc.q_resid.as_ptr(), dsa.qb_idxq_proj.as_ptr(), sc.dsa_qb_idxq.as_mut_ptr(), s_i, qb_dim + idxq_dim, q_rank) }, "b_dsa_qb")?;
                    check(unsafe { breadgin_kernels::breadgin_split_2d_bf16(sc.dsa_qb_idxq.as_ptr(), sc.q_b.as_mut_ptr(), sc.idx_q.as_mut_ptr(), s_i, qb_dim, idxq_dim) }, "b_dsa_s2")?;
                    check(unsafe { breadgin_kernels::breadgin_mla_absorb_q(cublas.raw, sc.q_b.as_ptr(), dsa.kv_b_proj.as_ptr(), sc.q_abs.as_mut_ptr(), s_i, dsa_h, qk_dim, v_dim, kv_rank) }, "b_dsa_abs")?;

                    let mut tok_off = 0usize;
                    for (ui, sl) in slices.iter().enumerate() {
                        let su_i = sl.s as i32;
                        let d_past = unsafe { sc.d_step_params.as_i32_ptr().add(ui * 2) };
                        let LayerState::Dsa(dst) = &mut all_slot_states[sl.slot_id][li] else {
                            return Err("batch DSA state mismatch".to_string());
                        };
                        let kva_u = unsafe { (sc.kv_a_norm.as_ptr() as *const u8).add(tok_off * (kv_rank as usize) * 2) as *const c_void };
                        let ik_u = unsafe { (sc.idx_k.as_ptr() as *const u8).add(tok_off * (id as usize) * 2) as *const c_void };
                        let ig_u = unsafe { (sc.idx_gate.as_ptr() as *const u8).add(tok_off * (id as usize) * 2) as *const c_void };
                        let iq_u = unsafe { (sc.idx_q.as_ptr() as *const u8).add(tok_off * (idxq_dim as usize) * 2) as *const c_void };
                        let iw_u = unsafe { (sc.idx_w.as_ptr() as *const u8).add(tok_off * (ih as usize) * 2) as *const c_void };
                        let tk_u = unsafe { sc.topk_idx_dsa.as_i32_mut_ptr().add(tok_off * (topk_w as usize)) };
                        let qa_u = unsafe { (sc.q_abs.as_ptr() as *const u8).add(tok_off * (dsa_h as usize) * (kv_rank as usize) * 2) as *const c_void };
                        let lo_u = unsafe { (sc.latent_out.as_mut_ptr() as *mut u8).add(tok_off * (dsa_h as usize) * (kv_rank as usize) * 2) as *mut c_void };

                        check(unsafe { breadgin_kernels::breadgin_dsa_append_caches_d(dst.kv_cache.as_mut_ptr(), dst.idx_k_cache.as_mut_ptr(), dst.idx_gate_cache.as_mut_ptr(), kva_u, ik_u, ig_u, d_past, su_i, kv_rank, id) }, "b_dsa_app")?;
                        check(unsafe { breadgin_kernels::breadgin_dsa_compress_pools_d(dst.idx_k_cache.as_ptr(), dst.idx_gate_cache.as_ptr(), dsa.idx_compress_ape.as_ptr(), dst.pool_keys_cache.as_mut_ptr(), d_past, su_i, kpool, id) }, "b_dsa_cmp")?;
                        check(unsafe { breadgin_kernels::breadgin_dsa_indexer_topk_d(iq_u, iw_u, dst.pool_keys_cache.as_ptr(), tk_u, su_i, d_past, ih, id, kpool, tc.index_topk as i32) }, "b_dsa_idx")?;
                        check(unsafe { breadgin_kernels::breadgin_mla_sparse_attn(qa_u, dst.kv_cache.as_ptr(), tk_u, lo_u, su_i, dsa_h, kv_rank, topk_w, dsa_scale) }, "b_dsa_mla")?;
                        tok_off += sl.s;
                    }

                    check(unsafe { breadgin_kernels::breadgin_mla_unabsorb_v(cublas.raw, sc.latent_out.as_ptr(), dsa.kv_b_proj.as_ptr(), sc.dsa_attn_out.as_mut_ptr(), s_i, dsa_h, qk_dim, v_dim, kv_rank) }, "b_dsa_unabs")?;
                    check(unsafe { breadgin_kernels::breadgin_linear_bf16(cublas.raw, sc.dsa_attn_out.as_ptr(), dsa.o_proj.as_ptr(), sc.sublayer_out.as_mut_ptr(), s_i, d_i, dsa_h * v_dim) }, "b_dsa_o")?;
                }
            }

            // 3. Batched mHC combine + FFN mHC pre + post-attn layernorm
            check(unsafe { breadgin_kernels::breadgin_mhc_combine(sc.streams_a.as_ptr(), sc.sublayer_out.as_ptr(), sc.mhc_post_f32.as_f32_ptr(), sc.mhc_comb_f32.as_f32_ptr(), sc.streams_b.as_mut_ptr(), s_i, h_i, d_i) }, "b_mhc_ca")?;
            check(unsafe {
                breadgin_kernels::breadgin_mhc_pre(
                    sc.streams_b.as_ptr(), lw.ffn_hc.as_ref().unwrap().fn_w.as_ptr(),
                    lw.ffn_hc.as_ref().unwrap().base.as_f32_ptr(), lw.ffn_hc.as_ref().unwrap().scale.as_f32_ptr(),
                    sc.mhc_flat_f32.as_f32_mut_ptr(), sc.mhc_mix_f32.as_f32_mut_ptr(),
                    sc.mhc_post_f32.as_f32_mut_ptr(), sc.mhc_comb_f32.as_f32_mut_ptr(),
                    sc.collapsed.as_mut_ptr(), s_i, h_i, d_i, tc.rms_norm_eps, tc.hc_eps, tc.hc_sinkhorn_iters as i32,
                )
            }, "b_mhc_pre_f")?;
            check(unsafe { breadgin_kernels::breadgin_rmsnorm_bf16(sc.collapsed.as_ptr(), lw.post_attention_layernorm.as_ref().unwrap().as_ptr(), sc.normed.as_mut_ptr(), s_i, d_i, tc.rms_norm_eps) }, "b_post_ln")?;

            // 4. Batched Dense MLP or Routed+Overlapped-Shared MoE (100% shared weights across users!)
            match &lw.mlp {
                MlpWeights::Dense(mlp) => {
                    run_dense_mlp_forward(mlp, cublas, sc, tc, &sc.normed, &sc.sublayer_out, total_s, tc.intermediate_size)?;
                }
                MlpWeights::Moe(moe) => {
                    run_moe_forward_ov(
                        moe, cublas, sc, tc, &sc.normed, &sc.sublayer_out, total_s,
                        lw.layer_idx, lw.dev as usize, 0, Phase::Decode, Some(&overlap), None,
                    )?;
                }
            }

            check(unsafe { breadgin_kernels::breadgin_mhc_combine(sc.streams_b.as_ptr(), sc.sublayer_out.as_ptr(), sc.mhc_post_f32.as_f32_ptr(), sc.mhc_comb_f32.as_f32_ptr(), sc.streams_a.as_mut_ptr(), s_i, h_i, d_i) }, "b_mhc_cf")?;
            if capture_aux {
                if let Some(taps) = tap_layers_0based {
                    if taps.contains(&lw.layer_idx) {
                        check(unsafe {
                            breadgin_kernels::breadgin_mhc_head_mean_bf16(
                                sc.streams_a.as_ptr(),
                                sc.aux_slots[local_tap_slot].as_mut_ptr(),
                                s_i, h_i, d_i,
                            )
                        }, "b_aux_mean")?;
                        local_tap_slot += 1;
                    }
                }
            }
        }

        if is_last_stage {
            check(unsafe { breadgin_kernels::breadgin_mhc_head_mean_bf16(sc.streams_a.as_ptr(), sc.collapsed.as_mut_ptr(), s_i, h_i, d_i) }, "b_head_mean")?;
            check(unsafe { breadgin_kernels::breadgin_rmsnorm_bf16(sc.collapsed.as_ptr(), st.final_norm.as_ref().unwrap().as_ptr(), sc.normed.as_mut_ptr(), s_i, d_i, tc.rms_norm_eps) }, "b_final_norm")?;
            let d_logits = st.d_logits.as_ref().unwrap();
            let d_argmax = st.d_argmax_ids.as_ref().unwrap();
            check(unsafe {
                breadgin_kernels::breadgin_linear_bf16_to_f32(
                    cublas.raw, sc.normed.as_ptr(), st.lm_head.as_ref().unwrap().as_ptr(),
                    d_logits.as_f32_mut_ptr(), s_i, tc.vocab_size as i32, d_i,
                )
            }, "b_lm_head")?;
            check(unsafe {
                breadgin_kernels::breadgin_argmax_batch_f32_dev(
                    d_logits.as_f32_ptr(), s_i, tc.vocab_size as i32, d_argmax.as_i32_mut_ptr(),
                )
            }, "b_argmax")?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_stage_body(
        &self,
        stage_idx: usize,
        stage_states: &mut [LayerState],
        s: usize,
        speculative_mode: bool,
        capture_aux: bool,
        include_head_argmax: Option<usize>,
        step_id: u64,
        phase: Phase,
        profiler: Option<&mut Profiler>,
    ) -> Result<(), String> {
        let q4_trace = qwen4_trace_layers();
        let taps: Option<&[usize]> = match &q4_trace {
            Some(t) => Some(t.as_slice()),
            None => self.dflash2.as_ref().map(|d| d.tap_layers_0based.as_slice()),
        };
        Self::run_stage_body_raw(
            &self.stages[stage_idx],
            stage_idx == 0,
            stage_idx + 1 == self.stages.len(),
            &self.config.text_config,
            taps,
            stage_states,
            s,
            speculative_mode,
            capture_aux,
            include_head_argmax,
            step_id,
            phase,
            None,
            profiler,
        )
    }

    /// Copy all captured local aux slots on `stage_idx` in 1 contiguous transfer per tap to GPU 3 `df_cache.aux_tap_bufs`.
    fn transfer_stage_aux_taps(&self, stage_idx: usize, s: usize, df_cache: Option<&DFlash2Cache>) -> Result<(), String> {
        let (df, dfc) = match (&self.dflash2, df_cache) {
            (Some(d), Some(c)) => (d, c),
            _ => return Ok(()),
        };
        let st = &self.stages[stage_idx];
        let tap_bytes = s * self.config.text_config.hidden_size * 2;
        let mut local_slot = 0usize;
        for lw in &st.layers {
            if let Some(global_tap_idx) = df.tap_layers_0based.iter().position(|&t| t == lw.layer_idx) {
                copy_between_devices(&dfc.aux_tap_bufs[global_tap_idx], &st.scratch.aux_slots[local_slot], tap_bytes)?;
                local_slot += 1;
            }
        }
        Ok(())
    }

    /// Internal pipeline forward for a single chunk `tokens` (len <= max_chunk_tokens).
    /// Automatically uses captured per-GPU CUDA Graphs for `S=1` greedy decode and `S=8` DFlash2 verify when profiler is off!
    #[allow(clippy::too_many_arguments)]
    fn forward_chunk_pipeline(
        &self,
        tokens: &[i32],
        cache: &mut SeqCache,
        df_cache: Option<&DFlash2Cache>,
        step_id: u64,
        phase: Phase,
        speculative_mode: bool,
        capture_aux: bool,
        include_head_argmax: Option<usize>,
        // Doorbell mode (qwen4 DP1): Some(1) = single-token self-feed decode
        // step (skips the d_tokens H2D — the previous pass's doorbell kernel
        // already wrote the token — and the per-stage sync; publishes
        // {seq, token, eos} to mapped pinned host memory). Some(b>1) = spec
        // verify readout (publishes b argmax rows; tokens are H2D'd
        // normally). None = legacy sync path. GLM never passes Some(_).
        doorbell: Option<usize>,
        mut profiler: Option<&mut Profiler>,
    ) -> Result<(), String> {
        let tc = &self.config.text_config;
        let s = tokens.len();
        if !speculative_mode && cache.pending_accept > 0 {
            // flush_pending_kda clears pending_accept unconditionally (correct
            // for GLM), so only the matching family's flush may run.
            if self.family.id() == "qwen4" {
                self.flush_pending_qwen4(cache)?;
            } else {
                self.flush_pending_kda(cache)?;
            }
        }
        let past_len = cache.seq_len;
        if past_len + s > cache.max_seq {
            return Err(format!("KV cache overflow: {} + {} > {}", past_len, s, cache.max_seq));
        }

        let prof_on = profiler.as_ref().map(|p| p.is_enabled()).unwrap_or(false);
        // BREADGIN_SPEC_PARITY_DBG: force eager execution (no graph capture/replay)
        // so the parity checker's temp DeviceBuf allocs are legal and every
        // M in 2..8 op is checked on the exact dispatch the spec path uses.
        let parity_dbg = std::env::var("BREADGIN_SPEC_PARITY_DBG").is_ok() || std::env::var("BREADGIN_SPEC_TRACE").is_ok();
        // BREADGIN_DECODE_PROFILE=2 records CUDA events inside the stage body —
        // event-record nodes must never be captured into the replayed graph,
        // so level 2 forces eager (profiling-only; default path unaffected).
        let dprof_level = std::env::var("BREADGIN_DECODE_PROFILE")
            .ok()
            .and_then(|v| v.parse::<u32>().ok())
            .unwrap_or(0);
        let use_graph_s1 = !prof_on && !speculative_mode && !capture_aux && s == 1 && include_head_argmax == Some(1) && std::env::var("BREADGIN_NO_GRAPH").is_err() && !parity_dbg && dprof_level < 2;
        // Doorbell mode requires: explicit request + qwen4 (single-GPU
        // single-stage single-stream — cross-stage syncs stay mandatory for
        // GLM) + profiler off. The doorbell kernel is launched EAGERLY after
        // the graph/body launch on the same stream (identical ordering to an
        // in-capture node, without baking it into the captured graph — so
        // graphs stay doorbell-free and shared with the legacy path).
        let db_mode = doorbell.filter(|_| {
            self.family.id() == "qwen4"
                && self.stages.len() == 1
                && !prof_on
                && cache.doorbell.is_some()
        });
        let spec_slot = if !prof_on && !parity_dbg && speculative_mode && capture_aux && include_head_argmax == Some(s) {
            match s {
                4 => Some(0usize),
                6 => Some(1usize),
                8 => Some(2usize),
                _ => None,
            }
        } else {
            None
        };

        let params: [i32; 2] = [past_len as i32, if speculative_mode { cache.pending_accept as i32 } else { 0 }];
        let p_bytes = unsafe { std::slice::from_raw_parts(params.as_ptr() as *const u8, 8) };
        let tok_bytes = unsafe { std::slice::from_raw_parts(tokens.as_ptr() as *const u8, s * 4) };
        let stream_bytes = s * tc.hc_mult * tc.hidden_size * 2;

        // Capture CUDA Graphs on step 1 (after 1 eager warmup step has already initialized cuBLAS workspaces!)
        if use_graph_s1 && cache.warmed_s1 && cache.graphs_s1.is_none() {
            let mut graphs = Vec::with_capacity(self.stages.len());
            for stage_idx in 0..self.stages.len() {
                let st = &self.stages[stage_idx];
                let g = capture_graph(&st.stream, || {
                    self.run_stage_body(stage_idx, &mut cache.stage_states[stage_idx], 1, false, false, Some(1), 0, Phase::Decode, None)
                })?;
                graphs.push(g);
            }
            cache.graphs_s1 = Some(graphs);
        }
        if let Some(si) = spec_slot {
            if cache.warmed_spec[si] && cache.graphs_spec[si].is_none() {
                let mut graphs = Vec::with_capacity(self.stages.len());
                for stage_idx in 0..self.stages.len() {
                    let st = &self.stages[stage_idx];
                    let g = capture_graph(&st.stream, || {
                        self.run_stage_body(stage_idx, &mut cache.stage_states[stage_idx], s, true, true, Some(s), 0, Phase::Decode, None)
                    })?;
                    graphs.push(g);
                }
                cache.graphs_spec[si] = Some(graphs);
            }
        }

        let dprof_on = std::env::var("BREADGIN_DECODE_PROFILE").is_ok();
        for stage_idx in 0..self.stages.len() {
            let st = &self.stages[stage_idx];
            st.stream.activate()?;
            // BREADGIN_DECODE_PROFILE: per-phase wall-time decomposition of the
            // decode step (staging H2D / graph-or-eager launch / stream sync /
            // GPU-side forward via CUDA events). Env-gated; behavior unchanged.
            let dprof = dprof_on && s == 1 && !speculative_mode;
            let t_stage = if dprof { Some(Instant::now()) } else { None };
            let db_active = db_mode.is_some();
            let db_self_feed = db_mode == Some(1);
            if stage_idx == 0 {
                if !db_self_feed {
                    st.d_tokens.as_ref().unwrap().copy_from_host_async(tok_bytes)?;
                }
            }
            st.scratch.d_step_params.copy_from_host_async(p_bytes)?;

            // Qwen4 per-chunk host staging (outside any graph capture, same
            // discipline as d_tokens): PLE n-gram hash inputs (planar
            // cur/prev1/prev2 with _shift_right_ignore_eos semantics; the host
            // mirror lives in the slot's trailing Qwen4Ple state) and QSA
            // cos/sin tables for absolute positions past..past+s.
            if st.family_id == "qwen4" {
                if let Some(q4) = st.scratch.qwen4.as_ref() {
                    if st.layers.iter().any(|l| l.qwen4_ple.is_some()) {
                        let n_layers = st.layers.len();
                        if let LayerState::Qwen4Ple(p) = &mut cache.stage_states[stage_idx][n_layers] {
                            let eos = tc.eos_token_id.first().copied().unwrap_or(0);
                            let (staging, _) = crate::qwen4_forward::build_ple_token_staging(
                                tokens,
                                past_len,
                                &p.prev_host,
                                p.toks_since_eos,
                                eos,
                            );
                            if std::env::var("BREADGIN_Q4_DEBUG_PLE").is_ok() {
                                eprintln!("[ple-debug] past={past_len} prev_host={:?} since_eos={} tokens={:?} staging={:?}",
                                    p.prev_host, p.toks_since_eos, tokens, staging);
                            }
                            let sb: &[u8] = unsafe {
                                std::slice::from_raw_parts(staging.as_ptr() as *const u8, staging.len() * 4)
                            };
                            q4.ple_toks.copy_from_host_async(sb)?;
                            if !speculative_mode {
                                crate::qwen4_forward::update_ple_host(p, tokens, eos);
                            }
                        }
                    }
                    let (cos, sin) =
                        crate::qwen4_forward::qsa_rope_tables(s, past_len, st.qwen4_rope_theta);
                    let (cb, sb2) = unsafe { (
                        std::slice::from_raw_parts(cos.as_ptr() as *const u8, cos.len() * 4),
                        std::slice::from_raw_parts(sin.as_ptr() as *const u8, sin.len() * 4),
                    ) };
                    q4.qsa_cos.copy_from_host_async(cb)?;
                    q4.qsa_sin.copy_from_host_async(sb2)?;
                }
            }
            let t_launch = if dprof { Some(Instant::now()) } else { None };
            let ev0 = if dprof { Some(CudaEvent::new_timing(st.dev)?) } else { None };
            let ev1 = if dprof { Some(CudaEvent::new_timing(st.dev)?) } else { None };
            if let Some(ev) = ev0.as_ref() { ev.record(&st.stream)?; }

            if use_graph_s1 && cache.graphs_s1.is_some() {
                cache.graphs_s1.as_ref().unwrap()[stage_idx].launch(&st.stream)?;
            } else if let Some(si) = spec_slot.filter(|&si| cache.graphs_spec[si].is_some()) {
                cache.graphs_spec[si].as_ref().unwrap()[stage_idx].launch(&st.stream)?;
            } else {
                self.run_stage_body(
                    stage_idx,
                    &mut cache.stage_states[stage_idx],
                    s,
                    speculative_mode,
                    capture_aux,
                    include_head_argmax,
                    step_id,
                    phase,
                    profiler.as_deref_mut(),
                )?;
            }
            if let Some(ev) = ev1.as_ref() { ev.record(&st.stream)?; }
            let t_sync = if dprof { Some(Instant::now()) } else { None };
            if !db_active {
                st.stream.sync()?;
            }
            if dprof {
                let t_end = Instant::now();
                let gpu_ms = match (&ev0, &ev1) {
                    (Some(a), Some(b)) => a.elapsed_ms(b).unwrap_or(-1.0),
                    _ => -1.0,
                };
                eprintln!(
                    "[decodeprof] step={} stage={} stage_ms={:.3} launch_ms={:.3} sync_ms={:.3} gpu_ms={:.3} db={}",
                    step_id, stage_idx,
                    t_launch.unwrap().duration_since(t_stage.unwrap()).as_secs_f64() * 1e3,
                    t_sync.unwrap().duration_since(t_launch.unwrap()).as_secs_f64() * 1e3,
                    t_end.duration_since(t_sync.unwrap()).as_secs_f64() * 1e3,
                    gpu_ms,
                    db_active as u8
                );
            }

            // Doorbell publish (last stage only, after the graph/body launch —
            // stream-ordered behind the argmax kernel). rows==1 self-feeds the
            // argmax token into d_tokens[0] for the next pass; rows==b>1
            // publishes the whole verify block's argmax rows.
            if let Some(rows) = db_mode {
                if stage_idx + 1 == self.stages.len() {
                    let db = cache.doorbell.as_mut().ok_or("doorbell mode without doorbell state")?;
                    let d_argmax = st.d_argmax_ids.as_ref().unwrap();
                    let d_ctr = db.d_ctr.as_mut_ptr();
                    let host_ptr = db.host.as_mut_ptr();
                    if rows == 1 {
                        let d_toks = st.d_tokens.as_ref().unwrap();
                        check(
                            unsafe {
                                breadgin_kernels::breadgin_doorbell_write(
                                    d_argmax.as_ptr(),
                                    d_toks.as_i32_mut_ptr() as *mut c_void,
                                    db.eos_id,
                                    d_ctr,
                                    host_ptr,
                                )
                            },
                            "doorbell_write",
                        )?;
                    } else {
                        check(
                            unsafe {
                                breadgin_kernels::breadgin_doorbell_write_b(
                                    d_argmax.as_ptr(),
                                    rows as i32,
                                    d_ctr,
                                    host_ptr,
                                )
                            },
                            "doorbell_write_b",
                        )?;
                    }
                    db.execs += 1;
                }
            }

            if capture_aux {
                self.transfer_stage_aux_taps(stage_idx, s, df_cache)?;
            }

            if stage_idx + 1 < self.stages.len() {
                let next_st = &self.stages[stage_idx + 1];
                let t_xfer = Instant::now();
                copy_between_devices(&next_st.scratch.streams_a, &st.scratch.streams_a, stream_bytes)?;
                if let Some(prof) = profiler.as_deref_mut() {
                    if prof.is_enabled() {
                        if prof.level() == ProfilerLevel::Trace {
                            sync_device()?;
                        }
                        prof.record_stage_transfer(step_id, st.dev as usize, next_st.dev as usize, stream_bytes as u64, t_xfer.elapsed().as_nanos() as u64, 0);
                    }
                }
            }
        }

        if use_graph_s1 { cache.warmed_s1 = true; }
        if let Some(si) = spec_slot { cache.warmed_spec[si] = true; }
        if !speculative_mode {
            cache.seq_len += s;
        } else {
            cache.pending_accept = 0;
        }
        Ok(())
    }

    /// Standard non-speculative forward returning full FP32 logits [vocab_size] for the LAST token.
    pub fn forward_tokens(
        &self,
        tokens: &[i32],
        cache: &mut SeqCache,
        step_id: u64,
        phase: Phase,
        mut profiler: Option<&mut Profiler>,
    ) -> Result<Vec<f32>, String> {
        if tokens.is_empty() { return Err("empty tokens".to_string()); }
        self.ensure_forward_supported()?;
        let tc = &self.config.text_config;
        let mut last_logits = Vec::new();
        // Qwen4 layer-trace bisect: capture post-layer aux taps on this path too
        // (transfer_stage_aux_taps no-ops without a dflash2 cache).
        let q4_trace_on = qwen4_trace_layers().is_some();

        for (ci, chunk) in tokens.chunks(self.max_chunk_tokens).enumerate() {
            let s = chunk.len();
            let is_last = (ci + 1) * self.max_chunk_tokens >= tokens.len();
            self.forward_chunk_pipeline(chunk, cache, None, step_id, phase, false, q4_trace_on, None, None, profiler.as_deref_mut())?;
            if is_last {
                let last_st = self.stages.last().unwrap();
                last_st.stream.activate()?;
                let last_tok_ptr = unsafe { (last_st.scratch.normed.as_ptr() as *const u8).add((s - 1) * tc.hidden_size * 2) as *const c_void };
                let d_logits = last_st.d_logits.as_ref().unwrap();
                check(unsafe {
                    breadgin_kernels::breadgin_linear_bf16_to_f32(
                        last_st.cublas.raw, last_tok_ptr, last_st.lm_head.as_ref().unwrap().as_ptr(),
                        d_logits.as_f32_mut_ptr(), 1, tc.vocab_size as i32, tc.hidden_size as i32,
                    )
                }, "lm_head")?;
                last_logits = vec![0.0f32; tc.vocab_size];
                let lb = unsafe { std::slice::from_raw_parts_mut(last_logits.as_mut_ptr() as *mut u8, tc.vocab_size * 4) };
                d_logits.copy_to_host_async(lb)?;
                last_st.stream.sync()?;
            }
        }
        Ok(last_logits)
    }

    /// Fast GPU-argmax greedy forward (uses CUDA Graphs for S=1 decode!).
    pub fn forward_tokens_greedy(
        &self,
        tokens: &[i32],
        cache: &mut SeqCache,
        mut dflash_cache: Option<&mut DFlash2Cache>,
        step_id: u64,
        phase: Phase,
        mut profiler: Option<&mut Profiler>,
    ) -> Result<i32, String> {
        if tokens.is_empty() { return Err("empty tokens".to_string()); }
        self.ensure_forward_supported()?;
        let q4_trace_on = qwen4_trace_layers().is_some();
        let capture_aux = (dflash_cache.is_some() && self.dflash2.is_some()) || q4_trace_on;
        let mut next_tok = 0i32;

        let total_len = tokens.len();
        for (ci, chunk) in tokens.chunks(self.max_chunk_tokens).enumerate() {
            let s = chunk.len();
            let chunk_end = ci * self.max_chunk_tokens + s;
            let is_last = chunk_end >= total_len;
            let head_opt = if is_last { Some(1) } else { None };
            // DFlash2 only attends to the last `sliding_window` (2048) tokens -> skip aux taps on earlier chunks!
            let need_aux = capture_aux
                && (q4_trace_on
                    || match &self.dflash2 {
                        Some(df) => chunk_end + df.cfg.sliding_window >= total_len,
                        None => false,
                    });
            self.forward_chunk_pipeline(chunk, cache, dflash_cache.as_deref(), step_id, phase, false, need_aux, head_opt, None, profiler.as_deref_mut())?;
            if let (Some(ref df), Some(df_c)) = (&self.dflash2, dflash_cache.as_deref_mut()) {
                if need_aux {
                    let last_st = self.stages.last().unwrap();
                    df.pack_and_ingest_context_kv(&last_st.stream, &last_st.cublas, df_c, s)?;
                    last_st.stream.sync()?;
                } else {
                    df_c.ctx_len += s;
                }
            }
            if is_last {
                let last_st = self.stages.last().unwrap();
                last_st.stream.activate()?;
                let dprof = std::env::var("BREADGIN_DECODE_PROFILE").is_ok();
                let t_ro = if dprof && tokens.len() == 1 { Some(Instant::now()) } else { None };
                let out_b = unsafe { std::slice::from_raw_parts_mut(&mut next_tok as *mut i32 as *mut u8, 4) };
                last_st.d_argmax_ids.as_ref().unwrap().copy_to_host_async(out_b)?;
                last_st.stream.sync()?;
                if let Some(t0) = t_ro {
                    eprintln!("[decodeprof] step={} readout_ms={:.3}", step_id, t0.elapsed().as_secs_f64() * 1e3);
                }
                // BREADGIN_DUMP_LOGITS debug env: on the FIRST forward, dump the
                // last-position logits (f32 LE, [vocab_size]) plus the input
                // token ids (i32 LE sidecar `<path>.tokens`) for offline logit
                // comparison (e.g. M4 transformers CPU-reference parity).
                if let Ok(dump_path) = std::env::var("BREADGIN_DUMP_LOGITS") {
                    if !dump_path.is_empty() {
                        static DUMPED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
                        if !DUMPED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                            let tc = &self.config.text_config;
                            last_st.stream.activate()?;
                            let last_tok_ptr = unsafe { (last_st.scratch.normed.as_ptr() as *const u8).add((s - 1) * tc.hidden_size * 2) as *const c_void };
                            let d_logits = last_st.d_logits.as_ref().unwrap();
                            check(unsafe {
                                breadgin_kernels::breadgin_linear_bf16_to_f32(
                                    last_st.cublas.raw, last_tok_ptr, last_st.lm_head.as_ref().unwrap().as_ptr(),
                                    d_logits.as_f32_mut_ptr(), 1, tc.vocab_size as i32, tc.hidden_size as i32,
                                )
                            }, "lm_head")?;
                            let mut lg = vec![0.0f32; tc.vocab_size];
                            let lb = unsafe { std::slice::from_raw_parts_mut(lg.as_mut_ptr() as *mut u8, tc.vocab_size * 4) };
                            d_logits.copy_to_host_async(lb)?;
                            last_st.stream.sync()?;
                            let bytes: Vec<u8> = lg.iter().flat_map(|f| f.to_le_bytes()).collect();
                            let _ = std::fs::write(&dump_path, &bytes);
                            let tb: Vec<u8> = tokens.iter().flat_map(|t| t.to_le_bytes()).collect();
                            let _ = std::fs::write(format!("{dump_path}.tokens"), &tb);
                            eprintln!("[breadgin-engine] BREADGIN_DUMP_LOGITS: wrote {} logits + {} tokens to {}", lg.len(), tokens.len(), dump_path);
                        }
                    }
                }
            }
        }
        Ok(next_tok)
    }

    /// ONE sync-free qwen4 decode step (qwen4 DP1 doorbell path): feeds `tok`,
    /// runs the s=1 decode pass, and reads the argmax token + EOS flag from the
    /// mapped pinned doorbell (host spin on seq — NO cudaStreamSynchronize, NO
    /// per-step D2H). From the second call onward the input token is already
    /// on-device (the previous pass's doorbell kernel self-fed d_tokens[0]), so
    /// the 4-byte H2D is skipped too. Returns (next_token, is_eos).
    /// GLM never calls this (single-stage qwen4 only).
    pub fn decode_step_doorbell(
        &self,
        tok: i32,
        cache: &mut SeqCache,
        step_id: u64,
        mut profiler: Option<&mut Profiler>,
    ) -> Result<(i32, bool), String> {
        self.ensure_forward_supported()?;
        // GLM (or any non-single-stage pipeline): no doorbell — fall back to
        // the legacy sync+D2H readout so shared callers stay family-agnostic.
        // Same when the profiler is enabled: forward_chunk_pipeline only arms
        // the doorbell kernel when !prof_on (db_mode filter), so spinning here
        // would read a never-published doorbell — use the legacy readout.
        let prof_on = profiler.as_ref().map(|p| p.is_enabled()).unwrap_or(false);
        if self.family.id() != "qwen4" || self.stages.len() != 1 || prof_on {
            let t = self.forward_tokens_greedy(&[tok], cache, None, step_id, Phase::Decode, profiler.as_deref_mut())?;
            let eos_id = self.config.text_config.eos_token_id.first().copied().unwrap_or(0);
            return Ok((t, t == eos_id));
        }
        // Lazily allocate the doorbell state on the first doorbell decode step
        // of this cache (device counter zeroed; host doorbell starts at seq 0).
        self.ensure_doorbell(cache)?;
        let self_fed = cache.doorbell.as_ref().unwrap().self_fed;
        if !self_fed {
            // First doorbell step after a prefill (or after any host-staged
            // token): stage the input token into d_tokens[0] ourselves.
            let st = self.stages.last().unwrap();
            st.stream.activate()?;
            let tb = unsafe { std::slice::from_raw_parts(&tok as *const i32 as *const u8, 4) };
            st.d_tokens.as_ref().unwrap().copy_from_host_async(tb)?;
        }
        self.forward_chunk_pipeline(
            &[tok], cache, None, step_id, Phase::Decode,
            false, false, Some(1), Some(1), profiler.as_deref_mut(),
        )?;
        let (tok_out, eos) = {
            let db = cache.doorbell.as_ref().unwrap();
            let expected = db.execs;
            db.host.spin_until(expected)?;
            (db.host.token(), db.host.eos() != 0)
        };
        // BREADGIN_DUMP_LOGITS_DECODE (qwen4-only diagnostic; value = output path):
        // on the FIRST s=1 decode step that follows a prefill, dump the step's
        // pre-sampling logits — SAME binary format as BREADGIN_DUMP_LOGITS (f32 LE
        // [vocab_size] + i32 LE `.tokens` sidecar holding the decode input
        // token). The seq_len >= 2 guard excludes the degenerate single-token-
        // prompt position-0 forward (HF is self-inconsistent there; see
        // notes/qwen4/M4_TRANSFORMERS_PARITY.md). Unset => no behavior change.
        // GLM never reaches this branch (doorbell path is qwen4 single-stage
        // only); the decode-step logits predict position cache.seq_len (0-
        // indexed), i.e. HF's last-position logits on prompt + first_tok.
        if let Ok(ddump) = std::env::var("BREADGIN_DUMP_LOGITS_DECODE") {
            if !ddump.is_empty() {
                static DUMPED_DECODE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
                if !DUMPED_DECODE.swap(true, std::sync::atomic::Ordering::Relaxed) && cache.seq_len >= 2 {
                    let dst = self.stages.last().unwrap();
                    dst.stream.activate()?;
                    let tc = &self.config.text_config;
                    let last_tok_ptr = dst.scratch.normed.as_ptr() as *const u8 as *const c_void;
                    let d_logits = dst.d_logits.as_ref().unwrap();
                    check(unsafe {
                        breadgin_kernels::breadgin_linear_bf16_to_f32(
                            dst.cublas.raw, last_tok_ptr, dst.lm_head.as_ref().unwrap().as_ptr(),
                            d_logits.as_f32_mut_ptr(), 1, tc.vocab_size as i32, tc.hidden_size as i32,
                        )
                    }, "lm_head")?;
                    let mut lg = vec![0.0f32; tc.vocab_size];
                    let lb = unsafe { std::slice::from_raw_parts_mut(lg.as_mut_ptr() as *mut u8, tc.vocab_size * 4) };
                    d_logits.copy_to_host_async(lb)?;
                    dst.stream.sync()?;
                    let bytes: Vec<u8> = lg.iter().flat_map(|f| f.to_le_bytes()).collect();
                    let _ = std::fs::write(&ddump, &bytes);
                    let tb: Vec<u8> = tok.to_le_bytes().to_vec();
                    let _ = std::fs::write(format!("{ddump}.tokens"), &tb);
                    eprintln!("[breadgin-engine] BREADGIN_DUMP_LOGITS_DECODE: wrote {} logits (predicts position {}) + 1 token to {}", lg.len(), cache.seq_len, ddump);
                }
            }
        }
        cache.doorbell.as_mut().unwrap().self_fed = true;
        Ok((tok_out, eos))
    }

    /// Lazily allocate the SeqCache's doorbell state (qwen4 single-stage only;
    /// no-op if it already exists or the family is GLM).
    fn ensure_doorbell(&self, cache: &mut SeqCache) -> Result<(), String> {
        if cache.doorbell.is_some() || self.family.id() != "qwen4" || self.stages.len() != 1 {
            return Ok(());
        }
        let st = self.stages.last().unwrap();
        st.stream.activate()?;
        let host = std::sync::Arc::new(breadgin_kernels::DoorbellBuf::alloc(0)?);
        let d_ctr = DeviceBuf::alloc_zeroed(st.dev, 8)?;
        let eos_id = self.config.text_config.eos_token_id.first().copied().unwrap_or(0);
        cache.doorbell = Some(Qwen4Doorbell { host, d_ctr, eos_id, execs: 0, self_fed: false });
        Ok(())
    }

    /// Spin-wait on the doorbell for the LAST pass's b argmax rows (spec verify
    /// readout). The verify forward_chunk_pipeline call must have run with
    /// doorbell = Some(b) so the doorbell kernel published the rows.
    fn doorbell_read_rows(&self, cache: &mut SeqCache, b: usize) -> Result<Vec<i32>, String> {
        if cache.doorbell.is_none() {
            // Legacy readout (GLM spec paths, or any run where the doorbell
            // kernel did not launch — db_mode requires qwen4 + single stage +
            // !prof_on + allocated doorbell state): D2H copy + stream sync,
            // identical contract to the pre-doorbell code.
            let last_st = self.stages.last().unwrap();
            last_st.stream.activate()?;
            let mut target_preds = vec![0i32; b];
            let pred_bytes = unsafe {
                std::slice::from_raw_parts_mut(target_preds.as_mut_ptr() as *mut u8, b * 4)
            };
            last_st
                .d_argmax_ids
                .as_ref()
                .unwrap()
                .copy_to_host_async(pred_bytes)?;
            last_st.stream.sync()?;
            return Ok(target_preds);
        }
        let db = cache.doorbell.as_ref().ok_or("doorbell readout without doorbell state")?;
        let expected = db.execs;
        db.host.spin_until(expected)?;
        Ok(db.host.tokens(b))
    }

    /// Run one s=1 plain-decode pass with argmax readout (BREADGIN_SPEC_ROWTEST
    /// helper). speculative_mode=false so seq_len advances (normal decode
    /// commit); the pass's aux tap is ingested immediately (normal decode
    /// drafter-feeding discipline).
    fn rowtest_s1(
        &self,
        tok: i32,
        cache: &mut SeqCache,
        mut df_cache: Option<&mut DFlash2Cache>,
        step_id: u64,
        mut profiler: Option<&mut Profiler>,
    ) -> Result<i32, String> {
        let last_st = self.stages.last().unwrap();
        self.forward_chunk_pipeline(
            &[tok], cache, df_cache.as_deref(), step_id, Phase::Decode,
            false, df_cache.is_some(), Some(1), None, profiler.as_deref_mut(),
        )?;
        let mut t = [0i32; 1];
        last_st.stream.activate()?;
        let tb = unsafe { std::slice::from_raw_parts_mut(t.as_mut_ptr() as *mut u8, 4) };
        last_st.d_argmax_ids.as_ref().unwrap().copy_to_host_async(tb)?;
        last_st.stream.sync()?;
        if let (Some(df), Some(df_c)) = (&self.dflash2, df_cache.as_deref_mut()) {
            df.pack_and_ingest_context_kv(&last_st.stream, &last_st.cublas, df_c, 1)?;
            last_st.stream.sync()?;
        }
        Ok(t[0])
    }

    /// Execute ONE DFlash2 speculative step (CUDA-Graphed draft + CUDA-Graphed 4-GPU Marlin verify!):
    /// Returns `(emitted_tokens, accepted_draft_count)`.
    pub fn step_dflash2_greedy(
        &self,
        anchor_token: i32,
        cache: &mut SeqCache,
        df_cache: &mut DFlash2Cache,
        step_id: u64,
        mut profiler: Option<&mut Profiler>,
    ) -> Result<(Vec<i32>, usize), String> {
        let df = self.dflash2.as_ref().ok_or("DFlash2 model not loaded")?;
        let last_st = self.stages.last().unwrap();
        // Doorbell verify readout needs the doorbell state before the verify
        // pass runs (the pass publishes the rows only if the state exists).
        self.ensure_doorbell(cache)?;

        // BREADGIN_SPEC_PROFILE: per-phase wall-time instrumentation (drafter
        // forward / verify pass / repair / commit+ingest). Env-gated; behavior
        // is unchanged when unset.
        let prof_on = std::env::var("BREADGIN_SPEC_PROFILE").is_ok();
        let t_step = std::time::Instant::now();
        // 1. Draft 7 candidate tokens on GPU 3 (1 CUDA Graph launch!)
        let t_draft = std::time::Instant::now();
        let mut drafts = df.draft_block(&last_st.stream, &last_st.cublas, last_st.lm_head.as_ref().unwrap(), df_cache, anchor_token)?;
        let draft_ms = t_draft.elapsed().as_secs_f64() * 1e3;
        // Adaptive lossless verification depth S in {4, 6, 8} based on EMA acceptance!
        // Cuts unique active MoE experts in half on low-acceptance prose while staying at S=8 on code/structured!
        // BREADGIN_DFLASH2_K (qwen4 K sweep): fixed verify depth K, bypassing the
        // EMA heuristic. Lossless: truncating K only changes how many drafts
        // are proposed, never the emitted tokens (verify still checks every
        // draft against the target argmax).
        let forced_k = std::env::var("BREADGIN_DFLASH2_K")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|k| (1..=7).contains(k));
        let k_ver = if let Some(k) = forced_k {
            k.min(drafts.len())
        } else if std::env::var("BREADGIN_SPEC_K1").is_ok() { 1usize } else if cache.ema_accept < 1.6 {
            3usize
        } else if cache.ema_accept < 3.0 {
            5usize
        } else {
            drafts.len().min(7)
        };
        let b = k_ver + 1;
        if std::env::var("BREADGIN_SPEC_REJECT_ALL").is_ok() { for d in drafts.iter_mut() { *d = -1; } }
        let mut verify_block = Vec::with_capacity(b);
        verify_block.push(anchor_token);
        verify_block.extend_from_slice(&drafts[..k_ver]);

        // Qwen4 deferred state commit: the verify pass advances per-row
        // histories (conv hist / recurrent pend / tail hist / PLE hist), NOT
        // the committed state, so no pre-verify device snapshot is needed on
        // the accepted path — the repair re-run is gone. The ROWTEST debug
        // path still needs a true sequential snapshot: flush the deferred
        // commit and capture before the verify pass.
        let is_q4 = self.family.id() == "qwen4";
        let rowtest = is_q4
            .then(|| std::env::var("BREADGIN_SPEC_ROWTEST").ok())
            .flatten()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|n| (2..=8).contains(n));
        if is_q4 && rowtest.is_some() {
            self.flush_pending_qwen4(cache)?;
            if cache.qwen4_spec_snap.is_none() {
                cache.qwen4_spec_snap = Some(crate::qwen4_forward::qwen4_build_spec_snap(last_st, &self.config.text_config)?);
            }
            let snap = cache.qwen4_spec_snap.as_mut().unwrap();
            crate::qwen4_forward::qwen4_capture_spec_snap(last_st, &mut cache.stage_states[0], snap)?;
        }

        // 2. Target parallel verification on B in {4, 6, 8} tokens (4 CUDA Graph launches incl. lm_head + argmax!)
        let t_verify = std::time::Instant::now();
        self.forward_chunk_pipeline(&verify_block, cache, Some(df_cache), step_id, Phase::Decode, true, true, Some(b), Some(b), profiler.as_deref_mut())?;

        // 3. Read the b argmax rows via the sync-free doorbell (zero-copy
        //    pinned read + spin on seq — no cudaStreamSynchronize, no D2H).
        let target_preds = self.doorbell_read_rows(cache, b)?;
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
        // Debug hook: cap the accepted-draft count so every step takes the
        // repair path with a controlled block size (accept_len = cap + 1).
        // Bisects S-dependence of the repair re-run (0 = reject-all).
        if let Ok(cap) = std::env::var("BREADGIN_SPEC_ACCEPT_MAX") {
            if let Ok(cap) = cap.parse::<usize>() {
                if accepted_drafts > cap {
                    accepted_drafts = cap;
                    emitted.clear();
                    emitted.extend_from_slice(&drafts[..cap]);
                    emitted.push(target_preds[cap]);
                }
            }
        }
        // Update adaptive depth EMA (fast step-up when hitting full block acceptance!)
        let dbg = std::env::var("BREADGIN_SPEC_DEBUG").is_ok();
        if dbg { eprintln!("[specdbg] step={} k_ver={} acc={} accept_len={} repair={} drafts={:?} preds={:?} emitted={:?}", step_id, k_ver, accepted_drafts, accepted_drafts + 1, accepted_drafts < k_ver, &drafts[..k_ver], &target_preds, emitted); }
        if accepted_drafts == k_ver && k_ver < 7 {
            cache.ema_accept = (cache.ema_accept + 2.5).min(7.0);
        } else {
            cache.ema_accept = 0.70 * cache.ema_accept + 0.30 * (accepted_drafts as f32);
        }

        // 5. Commit exact state with ZERO KDA GPU copies! (KDA conv+recurrent commits lazily inside next step's CUDA Graph!)
        let accept_len = accepted_drafts + 1;
        // Row-exactness measurement mode (BREADGIN_SPEC_ROWTEST=N, qwen4 only):
        // (1) restore the pre-verify snapshot, (2) collect N true continuation
        // tokens via proven-exact s=1 decode passes, (3) restore again, (4) run
        // ONE body pass at s=N on [anchor, true_0..true_{N-2}] and log every
        // row's argmax against the sequential truth, (5) restore + re-run the
        // s=1 chain so the committed state and emitted stream stay baseline-
        // exact. Any row mismatch proves the s=N body is not row-invariant.
        if let Some(n) = rowtest {
            let p0 = cache.seq_len; // pre-verify past_len
            cache.pending_accept = 0; // snapshot restore = eager sequential state
            // (1)+(2): sequential chain (no drafter interaction), collecting N
            // true tokens.
            crate::qwen4_forward::qwen4_restore_spec_snap(
                last_st, &mut cache.stage_states[0], cache.qwen4_spec_snap.as_ref().unwrap(),
            )?;
            let mut true_toks = Vec::with_capacity(n);
            let mut prev = anchor_token;
            for _ in 0..n {
                prev = self.rowtest_s1(prev, cache, None, step_id, profiler.as_deref_mut())?;
                true_toks.push(prev);
            }
            // (3)+(4): restore, reset past_len, one s=N body pass on
            // [anchor, true_0..true_{n-2}] (spec mode: no seq_len advance).
            crate::qwen4_forward::qwen4_restore_spec_snap(
                last_st, &mut cache.stage_states[0], cache.qwen4_spec_snap.as_ref().unwrap(),
            )?;
            cache.seq_len = p0;
            let mut block = Vec::with_capacity(n);
            block.push(anchor_token);
            block.extend_from_slice(&true_toks[..n - 1]);
            self.forward_chunk_pipeline(
                &block, cache, Some(df_cache), step_id, Phase::Decode,
                true, true, Some(n), None, profiler.as_deref_mut(),
            )?;
            let mut rp = vec![0i32; n];
            last_st.stream.activate()?;
            let rb = unsafe { std::slice::from_raw_parts_mut(rp.as_mut_ptr() as *mut u8, n * 4) };
            last_st.d_argmax_ids.as_ref().unwrap().copy_to_host_async(rb)?;
            last_st.stream.sync()?;
            let mism: Vec<usize> = (0..n).filter(|i| rp[*i] != true_toks[*i]).collect();
            if dbg {
                eprintln!(
                    "[rowtest] step={} n={} block={:?} seq_preds={:?} sN_preds={:?} mism_rows={:?}",
                    step_id, n, &block, &true_toks, &rp, &mism
                );
            }
            // (5): restore + sequential commit (n s=1 passes, each ingesting
            // its own aux tap); emitted stream = true tokens.
            crate::qwen4_forward::qwen4_restore_spec_snap(
                last_st, &mut cache.stage_states[0], cache.qwen4_spec_snap.as_ref().unwrap(),
            )?;
            cache.seq_len = p0;
            prev = anchor_token;
            for _ in 0..n {
                prev = self.rowtest_s1(prev, cache, Some(&mut *df_cache), step_id, profiler.as_deref_mut())?;
            }
            emitted.clear();
            emitted.extend_from_slice(&true_toks);
            accepted_drafts = n - 1;
            return Ok((emitted, accepted_drafts));
        }
        // Qwen4 deferred state commit: NO repair re-run. The verify pass
        // already computed argmax at every row (d_logits is [MAX_SPEC_BLOCK,
        // vocab]); the bonus token is target_preds[accepted_drafts] — the
        // standard spec-decode bonus. The committed state is folded in lazily:
        // the next spec pass's kernels roll GDN conv/recurrent, QSA tails and
        // PLE conv from the per-row histories using d_step_params[1] =
        // pending_accept; QSA KV/pool rows beyond the committed prefix are
        // position-indexed and simply get overwritten. The PLE HOST mirror is
        // folded here (host state, no device roll needed).
        let repair_ms = 0.0f64;
        let t_commit = std::time::Instant::now();
        cache.seq_len += accept_len;
        if is_q4 {
            cache.pending_accept = accept_len;
            let n_layers = last_st.layers.len();
            if let Some(crate::model::LayerState::Qwen4Ple(p)) = cache.stage_states[0].get_mut(n_layers) {
                let eos = self.config.text_config.eos_token_id.first().copied().unwrap_or(0);
                crate::qwen4_forward::update_ple_host(p, &verify_block[..accept_len], eos);
            }
        } else {
            cache.pending_accept = accept_len;
        }

        // 6. Pack & ingest only the `accept_len` accepted target aux hidden states on GPU 3!
        df.pack_and_ingest_context_kv(&last_st.stream, &last_st.cublas, df_cache, accept_len)?;
        last_st.stream.sync()?;
        let commit_ms = t_commit.elapsed().as_secs_f64() * 1e3;
        if prof_on {
            eprintln!(
                "[specprof] step={} k_ver={} acc={} draft_ms={:.2} verify_ms={:.2} repair_ms={:.2} commit_ms={:.2} step_ms={:.2}",
                step_id, k_ver, accepted_drafts, draft_ms, verify_ms, repair_ms, commit_ms,
                t_step.elapsed().as_secs_f64() * 1e3
            );
        }

        Ok((emitted, accepted_drafts))
    }

    /// Load the qwen4 native MTP drafter from the MAIN checkpoint dir (no
    /// separate drafter dir). qwen4 is single-stage: embed_tokens + lm_head
    /// live on the drafter's GPU and the stage keeps ownership (only device
    /// pointers are captured). GLM never calls this.
    pub fn load_mtp_drafter(&mut self, model_dir: &Path, max_seq: usize) -> Result<(), String> {
        if self.family.id() != "qwen4" {
            return Err("mtp drafter is qwen4-only".to_string());
        }
        let last_st = self.stages.last().ok_or("no stages")?;
        let lm_head = last_st.lm_head.as_ref().ok_or("last stage lm_head missing")?;
        let drafter = if self.stages.len() == 1 {
            let embed = last_st.embed_tokens.as_ref().ok_or("stage embed_tokens missing")?;
            MtpDrafter::load(
                model_dir,
                last_st.dev,
                &self.config.text_config,
                max_seq,
                embed,
                lm_head,
            )?
        } else {
            // Multi-stage PP2/PP4 (Agnes-3.1-Flash): MTP runs on last_st.dev alongside lm_head & streams_a,
            // owning a local copy of embed_tokens (~600 MB) since P2P is disabled.
            MtpDrafter::load_owned_embed(
                model_dir,
                last_st.dev,
                &self.config.text_config,
                max_seq,
                lm_head,
            )?
        };
        self.mtp = Some(drafter);
        Ok(())
    }

    /// (Re-)initialize the per-request MTP state for a new generation: reset
    /// the QSA state, ingest the prompt via self-recursion (zero h_prev at
    /// sequence start; the target's hiddens are only available at the prefill
    /// junction), then prime the first draft's stream from the prefill's LAST
    /// pre-mixer row (target hidden at the last prompt position — the hidden
    /// that produced first_tok). Call AFTER the prefill forward.
    pub fn mtp_begin_spec(&self, slot: &mut MtpSlotState, prompt_ids: &[i32]) -> Result<(), String> {
        let mtp = self.mtp.as_ref().ok_or("MTP drafter not loaded")?;
        mtp.reset_slot(slot)?;
        mtp.ingest_tokens(slot, prompt_ids)?;
        let last_st = self.stages.last().unwrap();
        let total = prompt_ids.len();
        let mct = self.max_chunk_tokens;
        let s_last = if total == 0 {
            0
        } else if total % mct == 0 {
            mct
        } else {
            total % mct
        };
        if s_last == 0 {
            return Err("mtp: empty prompt".to_string());
        }
        mtp.prime_stream(slot, &last_st.scratch.streams_a, s_last - 1, 1)?;
        last_st.stream.sync()?;
        Ok(())
    }

    /// Execute ONE MTP speculative step (qwen4-only alternative to
    /// step_dflash2_greedy): draft k tokens recursively with the MTP drafter,
    /// verify [anchor] + drafts with the target, commit with the SAME deferred
    /// protocol, then realign the MTP state to the committed prefix using the
    /// verify pass's pre-mixer streams (streams_a[row] = target hidden at
    /// block position p+row):
    /// - full accept: MTP already ingested anchor+drafts (all committed);
    ///   prime the next draft's stream from row k (hidden at the last draft's
    ///   position, i.e. one before the bonus token).
    /// - partial accept OR full reject: restore the pre-draft QSA snapshot
    ///   (rolls back the uncommitted draft ingests; for K>=2 draft_k already
    ///   ingested anchor + drafts[0..k-2] into the MTP QSA state, so WITHOUT
    ///   the restore the state would drift +(k-1) per rejected step), replay
    ///   the accepted drafts with TARGET hiddens (rows 0..acc-1), prime row
    ///   acc for the corrected token. Full reject (acc == 0) replays zero
    ///   rows: just restore + prime row 0.
    ///
    /// State asymmetry (draft-quality only, never losslessness): on FULL
    /// accept the MTP drafter keeps its self-recursion hiddens (the drafts'
    /// own hidden states stay in the QSA state, since every ingested token
    /// was committed); on PARTIAL accept / reject the state is rebuilt by
    /// replaying accepted drafts from the TARGET's pre-mixer streams
    /// (streams_a), so the drafter's next-draft hiddens come from target
    /// forwards rather than its own recursion. Acceptance is decided by the
    /// target's argmax only, so either way the committed output is identical.
    /// Returns `(emitted_tokens, accepted_draft_count)` — identical contract
    /// to step_dflash2_greedy.
    pub fn step_mtp_greedy(
        &self,
        anchor_token: i32,
        cache: &mut SeqCache,
        mtp_slot: &mut MtpSlotState,
        k_draft: usize,
        step_id: u64,
        mut profiler: Option<&mut Profiler>,
    ) -> Result<(Vec<i32>, usize), String> {
        let mtp = self.mtp.as_ref().ok_or("MTP drafter not loaded")?;
        let last_st = self.stages.last().unwrap();
        // Doorbell verify readout needs the doorbell state before the verify
        // pass runs (see step_dflash2_greedy).
        self.ensure_doorbell(cache)?;
        let is_q4 = self.family.id() == "qwen4";
        let prof_on = std::env::var("BREADGIN_SPEC_PROFILE").is_ok();
        let t_step = std::time::Instant::now();

        // 1. Pre-draft QSA snapshot for K>=2 rollback (~1.5 KiB D2D).
        let snap = mtp.snapshot_state(mtp_slot)?;
        // 2. Draft k tokens recursively (anchor ingest consumes the primed
        //    stream; recursion self-recycles per ASSUMPTION A2).
        let t_draft = std::time::Instant::now();
        let mut drafts = mtp.draft_k(mtp_slot, anchor_token, k_draft)?;
        let draft_ms = t_draft.elapsed().as_secs_f64() * 1e3;
        // Debug hook (parity with step_dflash2_greedy and the server paths):
        // force every draft to be rejected so every step takes the
        // restore/replay realignment path. Token ids are >= 0, so -1 never
        // matches the target argmax; acceptance stays target-side (lossless).
        if std::env::var("BREADGIN_SPEC_REJECT_ALL").is_ok() {
            for d in drafts.iter_mut() {
                *d = -1;
            }
        }

        // 3. Target parallel verification on k+1 rows (same machinery as
        //    DFlash2: deferred commit, argmax at every row).
        let b = k_draft + 1;
        let mut verify_block = Vec::with_capacity(b);
        verify_block.push(anchor_token);
        verify_block.extend_from_slice(&drafts[..k_draft]);
        let t_verify = std::time::Instant::now();
        self.forward_chunk_pipeline(
            &verify_block,
            cache,
            None,
            step_id,
            Phase::Decode,
            true,
            false,
            Some(b),
            Some(b),
            profiler.as_deref_mut(),
        )?;
        // Sync-free doorbell readout of the b verify argmax rows (no D2H, no
        // stream sync — identical contract to the legacy copy_to_host path).
        let target_preds = self.doorbell_read_rows(cache, b)?;
        let verify_ms = t_verify.elapsed().as_secs_f64() * 1e3;

        // 4. Accept loop (identical to DFlash2).
        let mut accepted_drafts = 0usize;
        let mut emitted = Vec::with_capacity(b);
        for i in 0..k_draft {
            if target_preds[i] == drafts[i] {
                emitted.push(drafts[i]);
                accepted_drafts += 1;
            } else {
                emitted.push(target_preds[i]);
                break;
            }
        }
        if accepted_drafts == k_draft {
            emitted.push(target_preds[k_draft]);
        }
        let dbg = std::env::var("BREADGIN_SPEC_DEBUG").is_ok();
        if dbg {
            eprintln!(
                "[mtpdbg] step={} k={} acc={} accept_len={} drafts={:?} preds={:?} emitted={:?}",
                step_id, k_draft, accepted_drafts, accepted_drafts + 1, drafts, target_preds, emitted
            );
        }

        // 5. Commit (deferred, qwen4 protocol — identical to DFlash2).
        let accept_len = accepted_drafts + 1;
        cache.seq_len += accept_len;
        cache.pending_accept = accept_len;
        if is_q4 {
            let n_layers = last_st.layers.len();
            if let Some(crate::model::LayerState::Qwen4Ple(p)) = cache.stage_states[0].get_mut(n_layers) {
                let eos = self.config.text_config.eos_token_id.first().copied().unwrap_or(0);
                crate::qwen4_forward::update_ple_host(p, &verify_block[..accept_len], eos);
            }
        }

        // 6. MTP realignment to the committed prefix (see doc comment).
        let t_align = std::time::Instant::now();
        if accepted_drafts == k_draft {
            mtp.prime_stream(mtp_slot, &last_st.scratch.streams_a, k_draft, 1)?;
        } else {
            // Partial accept OR full reject (acc == 0): restore the pre-draft
            // snapshot — for K>=2 draft_k ingested anchor + drafts[0..k-2]
            // beyond the anchor, so skipping the restore on reject would drift
            // the QSA state +(k-1) per rejected step (stale rejected rows stay
            // readable and past eventually exceeds max_seq). Then replay the
            // accepted drafts with TARGET hiddens; a full reject replays zero
            // rows (restore + prime row 0 only). Mirrors the server paths
            // (pipeline.rs fused + batched), which restore whenever
            // acc < k_ver including acc == 0.
            mtp.restore_state(mtp_slot, &snap)?;
            let acc = accepted_drafts;
            let mut off = 0usize;
            while off < acc {
                let n = (acc - off).min(2);
                mtp.prime_stream(mtp_slot, &last_st.scratch.streams_a, off, n)?;
                mtp.ingest_tokens(mtp_slot, &drafts[off..off + n])?;
                off += n;
            }
            mtp.prime_stream(mtp_slot, &last_st.scratch.streams_a, acc, 1)?;
        }
        last_st.stream.sync()?;
        if dbg {
            // Drift check: past must track the committed seq_len with a
            // CONSTANT offset (un-ingested pending anchor/bonus only). A
            // growing delta means rejected draft ingests leaked into the
            // QSA state (the pre-fix reject-branch bug).
            eprintln!(
                "[mtpdbg] step={} realign past={} seq_len={} delta={}",
                step_id,
                mtp.past_len(mtp_slot),
                cache.seq_len,
                mtp.past_len(mtp_slot) as i64 - cache.seq_len as i64
            );
        }
        let align_ms = t_align.elapsed().as_secs_f64() * 1e3;
        if prof_on {
            eprintln!(
                "[specprof] mtp step={} k={} acc={} draft_ms={:.2} verify_ms={:.2} align_ms={:.2} step_ms={:.2}",
                step_id,
                k_draft,
                accepted_drafts,
                draft_ms,
                verify_ms,
                align_ms,
                t_step.elapsed().as_secs_f64() * 1e3
            );
        }
        Ok((emitted, accepted_drafts))
    }
}

#[derive(Debug, Clone, Copy)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub min_p: f32,
    pub top_k: usize,
    pub repetition_penalty: f32,
    pub seed: Option<u64>,
    /// Optional token cap for `<think>` phase: if `</think>` (154842) is not emitted within
    /// `think_budget` tokens (or a thinking spiral is detected), smoothly inject `</think>`
    /// into KV/KDA/DFlash2 state and continue generating the final answer!
    pub think_budget: Option<usize>,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 0.95,
            min_p: 0.05,
            top_k: 0,
            repetition_penalty: 1.0,
            seed: None,
            think_budget: None,
        }
    }
}

impl SamplingParams {
    pub fn is_greedy(&self) -> bool {
        self.temperature <= 1e-5
    }
}

#[inline]
fn splitmix64_next_f32(state: &mut u64) -> f32 {
    *state = state.wrapping_add(0x9e3779b97f4a7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^= z >> 31;
    // Map top 24 bits to [0, 1)
    ((z >> 40) as f32) * (1.0 / 16777216.0)
}

/// High-speed, high-quality token sampler with `min_p` pre-filtering (avoids sorting 154K logits!),
/// `top_k`, `top_p`, `repetition_penalty`, and optional deterministic `seed`.
pub fn sample_token_with_params(
    logits: &[f32],
    recent_tokens: &[i32],
    params: &SamplingParams,
    rng_state: &mut u64,
) -> i32 {
    if logits.is_empty() {
        return 0;
    }
    let use_rep = (params.repetition_penalty - 1.0).abs() > 1e-4 && !recent_tokens.is_empty();
    let rep_window_start = recent_tokens.len().saturating_sub(64);
    let rep_slice = &recent_tokens[rep_window_start..];
    let adj_logit = |i: usize, mut v: f32| -> f32 {
        if use_rep {
            let id = i as i32;
            if rep_slice.contains(&id) {
                if v > 0.0 {
                    v /= params.repetition_penalty;
                } else {
                    v *= params.repetition_penalty;
                }
            }
        }
        v
    };

    if params.is_greedy() {
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &raw) in logits.iter().enumerate() {
            let v = adj_logit(i, raw);
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        return best_i as i32;
    }

    let temp = params.temperature.max(1e-5);
    let inv_t = 1.0 / temp;
    let mut max_l = f32::NEG_INFINITY;
    for (i, &raw) in logits.iter().enumerate() {
        let v = adj_logit(i, raw);
        if v > max_l {
            max_l = v;
        }
    }

    // Logit-space min_p cutoff: exp((v - max_l)/T) >= min_p  <=>  v >= max_l + T * ln(min_p).
    // Even with min_p = 0, skip tokens with exp(...) < 1e-6 (-13.8 * T) -> eliminates 99.9% of vocab!
    let eff_min_p = params.min_p.clamp(0.0, 0.99);
    let min_l = if eff_min_p > 0.0 {
        max_l + temp * eff_min_p.ln()
    } else {
        max_l - 14.0 * temp
    };

    let mut cands: Vec<(usize, f32)> = Vec::with_capacity(128);
    for (i, &raw) in logits.iter().enumerate() {
        let v = adj_logit(i, raw);
        if v >= min_l {
            cands.push((i, ((v - max_l) * inv_t).exp()));
        }
    }
    if cands.is_empty() {
        return sample_token(logits, 0.0, 1.0);
    }
    cands.sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    if params.top_k > 0 && cands.len() > params.top_k {
        cands.truncate(params.top_k);
    }

    let sum_all: f32 = cands.iter().map(|x| x.1).sum();
    let inv_sum = 1.0 / sum_all.max(1e-20);
    let top_p = params.top_p.clamp(0.01, 1.0);
    let mut cum = 0.0f32;
    let mut cutoff = cands.len();
    for (idx, x) in cands.iter_mut().enumerate() {
        x.1 *= inv_sum;
        cum += x.1;
        if cum >= top_p {
            cutoff = idx + 1;
            break;
        }
    }
    let slice = &cands[..cutoff.max(1)];
    let norm: f32 = slice.iter().map(|x| x.1).sum();
    let u = if params.seed.is_some() {
        splitmix64_next_f32(rng_state)
    } else {
        let mut rng = rand::thread_rng();
        rng.gen::<f32>()
    };
    let r = u * norm;
    let mut acc = 0.0f32;
    for &(tok, p) in slice {
        acc += p;
        if acc >= r {
            return tok as i32;
        }
    }
    slice.last().map(|x| x.0 as i32).unwrap_or(0)
}

pub fn sample_token(logits: &[f32], temperature: f32, top_p: f32) -> i32 {
    let mut dummy_rng = 0x517cc1b727220a95u64;
    let params = SamplingParams {
        temperature,
        top_p,
        min_p: if temperature > 1e-5 { 0.05 } else { 0.0 },
        top_k: 0,
        repetition_penalty: 1.0,
        seed: None,
        think_budget: None,
    };
    sample_token_with_params(logits, &[], &params, &mut dummy_rng)
}
