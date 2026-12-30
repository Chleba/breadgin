//! Single-GPU SM80 CUDA inference engine for NVIDIA Nemotron-Labs Dory 2.0-4B (`dory2`).
//!
//! Pure dense BF16 (~8.24 GiB weights/GPU):
//! - Loads identically from HuggingFace Safetensors (`Dory2.0-4B-BF16`) OR GGUF v3 (`Dory2.0-4B-BF16.gguf`)
//! - Supports dynamic per-request loop count `num_loops ∈ 1..=max_loops`
//! - Supports both `PerLoop` (15 KV layers @ k=4) and `LastLoop` (6 KV layers) KV cache modes
//! - Exposes detached JEPA latent taps `z_mid[3072]` (`state_k` after recurrent block) & `z_fin[3072]` (`norm_f`)

use crate::dory2::config::{Dory2CacheLayout, Dory2Config, Dory2LayerKind, RecurrentKvMode};
use crate::dory2::weights::{
    build_conditioning_tables_from_source, cond_vec_to_bf16, load_fused_gdp_in_proj_bf16,
    load_fused_gqa_qkv_bf16, load_gdp_conv1d_bf16, load_gdp_neg_exp_a, Dory2ConditioningTables,
    Dory2NameMap,
};
use crate::safetensors::bf16_bytes_to_f32_vec;
use crate::tensor_source::TensorSource;
use breadgin_kernels as bk;
use std::ffi::c_void;
use std::path::Path;

fn f32_slice_to_bytes(xs: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(xs.len() * 4);
    for &x in xs {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

#[inline]
fn check_k(rc: i32, op: &str) -> Result<(), String> {
    if rc == 0 {
        Ok(())
    } else {
        Err(format!("dory2 CUDA kernel '{}' failed with rc={}", op, rc))
    }
}

/// GPU-resident precomputed 14-row conditioning tables (packed BF16 `[total_rows, dim]`).
pub struct Dory2GpuSeamTable {
    pub entry_scale: bk::DeviceBuf,       // [rows, H] BF16
    pub entry_shift: bk::DeviceBuf,       // [rows, H] BF16
    pub input_mix: Option<bk::DeviceBuf>, // [rows, H] BF16
    pub exit_gate: bk::DeviceBuf,         // [rows, H] BF16
    pub hidden_size: usize,
}

impl Dory2GpuSeamTable {
    fn row_ptr(buf: &bk::DeviceBuf, row: usize, dim: usize) -> *const c_void {
        unsafe { (buf.ptr as *const u8).add(row * dim * 2) as *const c_void }
    }
    pub fn entry_scale_ptr(&self, row: usize) -> *const c_void {
        Self::row_ptr(&self.entry_scale, row, self.hidden_size)
    }
    pub fn entry_shift_ptr(&self, row: usize) -> *const c_void {
        Self::row_ptr(&self.entry_shift, row, self.hidden_size)
    }
    pub fn input_mix_ptr(&self, row: usize) -> *const c_void {
        match &self.input_mix {
            Some(b) => Self::row_ptr(b, row, self.hidden_size),
            None => std::ptr::null(),
        }
    }
    pub fn exit_gate_ptr(&self, row: usize) -> *const c_void {
        Self::row_ptr(&self.exit_gate, row, self.hidden_size)
    }
}

pub struct Dory2GpuSublayerCond {
    pub scale: bk::DeviceBuf,                // [rows, H] BF16
    pub shift: bk::DeviceBuf,                // [rows, H] BF16
    pub gate: bk::DeviceBuf,                 // [rows, H] BF16
    pub adapter_gate: Option<bk::DeviceBuf>, // [rows, R] BF16
    pub adapter_down: Option<bk::DeviceBuf>, // [R, H] BF16
    pub adapter_up: Option<bk::DeviceBuf>,   // [H, R] BF16
    pub hidden_size: usize,
    pub adapter_rank: usize,
}

impl Dory2GpuSublayerCond {
    fn row_ptr(buf: &bk::DeviceBuf, row: usize, dim: usize) -> *const c_void {
        unsafe { (buf.ptr as *const u8).add(row * dim * 2) as *const c_void }
    }
    pub fn scale_ptr(&self, row: usize) -> *const c_void {
        Self::row_ptr(&self.scale, row, self.hidden_size)
    }
    pub fn shift_ptr(&self, row: usize) -> *const c_void {
        Self::row_ptr(&self.shift, row, self.hidden_size)
    }
    pub fn gate_ptr(&self, row: usize) -> *const c_void {
        Self::row_ptr(&self.gate, row, self.hidden_size)
    }
    pub fn adapter_gate_ptr(&self, row: usize) -> *const c_void {
        match &self.adapter_gate {
            Some(b) => Self::row_ptr(b, row, self.adapter_rank),
            None => std::ptr::null(),
        }
    }
}

pub enum Dory2GpuMixer {
    Mlp {
        up_proj: bk::DeviceBuf,   // [I, H] BF16
        down_proj: bk::DeviceBuf, // [H, I] BF16
    },
    FullAttn {
        qkv_proj: bk::DeviceBuf, // [q_dim + 2*kv_dim, H] BF16
        o_proj: bk::DeviceBuf,   // [H, q_dim] BF16
    },
    Gdp {
        in_proj: bk::DeviceBuf,   // [gdp_in_proj_dim, H] BF16 (fused z,v,k,q,b,a)
        conv1d: bk::DeviceBuf,    // [cd, 4] BF16
        neg_exp_a: bk::DeviceBuf, // [hv] F32
        dt_bias: bk::DeviceBuf,   // [hv] F32
        norm: bk::DeviceBuf,      // [vd] BF16
        out_proj: bk::DeviceBuf,  // [H, vd] BF16
    },
}

pub struct Dory2GpuLayer {
    pub norm: bk::DeviceBuf, // [H] BF16
    pub cond: Option<Dory2GpuSublayerCond>,
    pub mixer: Dory2GpuMixer,
}

/// Per-sequence mutable KV + GDP cache on GPU (plus captured `S == 1` decode CUDA graphs per `k`).
pub struct Dory2SlotState {
    pub dev: i32,
    pub max_seq_len: usize,
    pub layout: Dory2CacheLayout,
    /// `gdp_conv_state[gdp_slot]`: `[conv_dim, 4]` BF16 (matches `nemochonk_causal_conv1d_silu_k4_prefill_bf16`).
    pub gdp_conv_state: Vec<bk::DeviceBuf>,
    /// `gdp_ssm_state[gdp_slot]`: `[hv, dv, dk]` FP32 (`96 * 32 * 64 * 4 = 786,432` B).
    pub gdp_ssm_state: Vec<bk::DeviceBuf>,
    /// `kv_k[kv_slot]`: `[max_seq_len, kv_dim]` BF16.
    pub kv_k: Vec<bk::DeviceBuf>,
    /// `kv_v[kv_slot]`: `[max_seq_len, kv_dim]` BF16.
    pub kv_v: Vec<bk::DeviceBuf>,
    pub pos: usize,
    /// Captured `S == 1` decode CUDA graphs indexed by `num_loops - 1` (`0..4`).
    pub decode_graphs: [Option<bk::CudaGraphExec>; 4],
}

impl Dory2SlotState {
    pub fn alloc(
        dev: i32,
        cfg: &Dory2Config,
        max_seq_len: usize,
        max_loops: usize,
        kv_mode: RecurrentKvMode,
    ) -> Result<Self, String> {
        bk::set_device(dev)?;
        let layout = cfg.cache_layout(max_loops, kv_mode);
        let conv_bytes = cfg.gdp_conv_dim() * cfg.linear_conv_kernel_dim * 2;
        let ssm_bytes = cfg.linear_num_value_heads * cfg.linear_value_head_dim * cfg.linear_key_head_dim * 4;
        let kv_bytes = max_seq_len * cfg.kv_dim() * 2;

        let mut gdp_conv_state = Vec::with_capacity(layout.n_gdp_slots);
        let mut gdp_ssm_state = Vec::with_capacity(layout.n_gdp_slots);
        for _ in 0..layout.n_gdp_slots {
            gdp_conv_state.push(bk::DeviceBuf::alloc_zeroed(dev, conv_bytes)?);
            gdp_ssm_state.push(bk::DeviceBuf::alloc_zeroed(dev, ssm_bytes)?);
        }
        let mut kv_k = Vec::with_capacity(layout.n_kv_slots);
        let mut kv_v = Vec::with_capacity(layout.n_kv_slots);
        for _ in 0..layout.n_kv_slots {
            kv_k.push(bk::DeviceBuf::alloc(dev, kv_bytes)?);
            kv_v.push(bk::DeviceBuf::alloc(dev, kv_bytes)?);
        }

        Ok(Self {
            dev,
            max_seq_len,
            layout,
            gdp_conv_state,
            gdp_ssm_state,
            kv_k,
            kv_v,
            pos: 0,
            decode_graphs: [None, None, None, None],
        })
    }

    pub fn reset(&mut self) -> Result<(), String> {
        bk::set_device(self.dev)?;
        for b in &self.gdp_conv_state {
            b.zero()?;
        }
        for b in &self.gdp_ssm_state {
            b.zero()?;
        }
        self.pos = 0;
        Ok(())
    }
}

/// Per-step GDP history buffers for O(1) lossless `loop_draft` speculative commit/rollback.
pub struct Dory2SpecHistory {
    pub dev: i32,
    pub max_steps: usize,
    pub conv_bytes: usize,
    pub ssm_bytes: usize,
    /// `conv_hist[gdp_slot]`: `[max_steps, conv_dim, 4]` BF16.
    pub conv_hist: Vec<bk::DeviceBuf>,
    /// `ssm_hist[gdp_slot]`: `[max_steps, hv, dv, dk]` FP32.
    pub ssm_hist: Vec<bk::DeviceBuf>,
}

impl Dory2SpecHistory {
    pub fn alloc(dev: i32, cfg: &Dory2Config, n_gdp_slots: usize, max_steps: usize) -> Result<Self, String> {
        bk::set_device(dev)?;
        let conv_bytes = cfg.gdp_conv_dim() * cfg.linear_conv_kernel_dim * 2;
        let ssm_bytes = cfg.linear_num_value_heads * cfg.linear_value_head_dim * cfg.linear_key_head_dim * 4;
        let mut conv_hist = Vec::with_capacity(n_gdp_slots);
        let mut ssm_hist = Vec::with_capacity(n_gdp_slots);
        for _ in 0..n_gdp_slots {
            conv_hist.push(bk::DeviceBuf::alloc(dev, max_steps * conv_bytes)?);
            ssm_hist.push(bk::DeviceBuf::alloc(dev, max_steps * ssm_bytes)?);
        }
        Ok(Self {
            dev,
            max_steps,
            conv_bytes,
            ssm_bytes,
            conv_hist,
            ssm_hist,
        })
    }

    /// Snapshot `slot`'s current GDP states into `step_idx` of this history buffer (async D2D).
    pub fn snapshot_from_slot(
        &self,
        slot: &Dory2SlotState,
        step_idx: usize,
        stream: &bk::CudaStream,
    ) -> Result<(), String> {
        debug_assert!(step_idx < self.max_steps);
        stream.activate()?;
        for (i, (c_src, s_src)) in slot.gdp_conv_state.iter().zip(slot.gdp_ssm_state.iter()).enumerate() {
            let c_dst = unsafe { (self.conv_hist[i].ptr as *mut u8).add(step_idx * self.conv_bytes) as *mut c_void };
            let s_dst = unsafe { (self.ssm_hist[i].ptr as *mut u8).add(step_idx * self.ssm_bytes) as *mut c_void };
            check_k(
                unsafe { bk::breadgin_memcpy_d2d_async(c_dst, c_src.ptr, self.conv_bytes) },
                "spec_snap_conv",
            )?;
            check_k(
                unsafe { bk::breadgin_memcpy_d2d_async(s_dst, s_src.ptr, self.ssm_bytes) },
                "spec_snap_ssm",
            )?;
        }
        Ok(())
    }

    /// Commit `step_idx` from this history buffer into `slot`'s active GDP states (async D2D).
    pub fn commit_to_slot(
        &self,
        slot: &mut Dory2SlotState,
        step_idx: usize,
        new_pos: usize,
        stream: &bk::CudaStream,
    ) -> Result<(), String> {
        debug_assert!(step_idx < self.max_steps);
        stream.activate()?;
        for (i, (c_dst, s_dst)) in slot.gdp_conv_state.iter().zip(slot.gdp_ssm_state.iter()).enumerate() {
            let c_src = unsafe { (self.conv_hist[i].ptr as *const u8).add(step_idx * self.conv_bytes) as *const c_void };
            let s_src = unsafe { (self.ssm_hist[i].ptr as *const u8).add(step_idx * self.ssm_bytes) as *const c_void };
            check_k(
                unsafe { bk::breadgin_memcpy_d2d_async(c_dst.ptr, c_src, self.conv_bytes) },
                "spec_commit_conv",
            )?;
            check_k(
                unsafe { bk::breadgin_memcpy_d2d_async(s_dst.ptr, s_src, self.ssm_bytes) },
                "spec_commit_ssm",
            )?;
        }
        slot.pos = new_pos;
        Ok(())
    }
}

/// Reusable GPU scratch buffers sized for up to `max_chunk_tokens` tokens per forward chunk.
pub struct Dory2Scratch {
    pub max_chunk: usize,
    pub wy_max_chunks: usize,
    pub tok_ids: bk::DeviceBuf,      // [S] I32
    pub h_in: bk::DeviceBuf,         // [S, H] BF16
    pub state: bk::DeviceBuf,        // [S, H] BF16
    pub loop_in: bk::DeviceBuf,      // [S, H] BF16
    pub x: bk::DeviceBuf,            // [S, H] BF16
    pub norm: bk::DeviceBuf,         // [S, H] BF16
    pub branch: bk::DeviceBuf,       // [S, H] BF16
    pub su_logits: bk::DeviceBuf,    // [S, H] BF16
    pub ad_mid: bk::DeviceBuf,       // [S, R] BF16
    pub mlp_inter: bk::DeviceBuf,    // [S, I] BF16
    pub gdp_fused: bk::DeviceBuf,    // [S, gdp_in_proj_dim] BF16
    pub gdp_z: bk::DeviceBuf,        // [S, vd] BF16
    pub gdp_conv_in: bk::DeviceBuf,  // [S, cd] BF16
    pub gdp_conv_out: bk::DeviceBuf, // [S, cd] BF16
    pub gdp_b_raw: bk::DeviceBuf,    // [S, m*hv] BF16
    pub gdp_a_raw: bk::DeviceBuf,    // [S, hv] BF16
    pub gdp_v: bk::DeviceBuf,        // [S, m*vd] BF16
    pub gdp_k: bk::DeviceBuf,        // [S, m*kd] BF16
    pub gdp_q: bk::DeviceBuf,        // [S, kd] BF16
    pub gdp_g_f32: bk::DeviceBuf,    // [S, hv] F32
    pub gdp_beta_f32: bk::DeviceBuf, // [S, m*hv] F32
    pub gdp_o: bk::DeviceBuf,        // [S, vd] BF16
    pub gdp_norm_o: bk::DeviceBuf,   // [S, vd] BF16
    pub wy_scratch: bk::DeviceBuf,   // [wy_max_chunks, hv, chunk_bytes]
    pub gqa_qkv: bk::DeviceBuf,      // [S, q_dim + 2*kv_dim] BF16
    pub gqa_q: bk::DeviceBuf,        // [S, q_dim] BF16
    pub gqa_o: bk::DeviceBuf,        // [S, q_dim] BF16
    pub gqa_split_f32: bk::DeviceBuf,// [nq * 8 * 130] F32
    pub logits_f32: bk::DeviceBuf,   // [V] F32
    pub logits_spec_f32: bk::DeviceBuf, // [8, V] F32 (batched loop_draft verify)
    pub d_pos: bk::DeviceBuf,        // [1] I32 (CUDA-graph decode position scalar)
    pub z_mid_saved: bk::DeviceBuf,  // [H] BF16 (CUDA-graph JEPA z_mid tap)
}

impl Dory2Scratch {
    pub fn alloc(dev: i32, cfg: &Dory2Config, max_chunk: usize) -> Result<Self, String> {
        bk::set_device(dev)?;
        let s = max_chunk.max(1);
        let h = cfg.hidden_size;
        let r = cfg.loop_adapter_rank.max(1);
        let inter = cfg.intermediate_size;
        let m = cfg.linear_num_householder;
        let hv = cfg.linear_num_value_heads;
        let vd = cfg.gdp_value_dim();
        let kd = cfg.gdp_key_dim();
        let cd = cfg.gdp_conv_dim();
        let wy_max_chunks = (s / 16).clamp(1, 32);
        let wy_chunk_bytes = unsafe { bk::dory2_gdp_wy_chunk_bytes() };

        Ok(Self {
            max_chunk: s,
            wy_max_chunks,
            tok_ids: bk::DeviceBuf::alloc(dev, s * 4)?,
            h_in: bk::DeviceBuf::alloc(dev, s * h * 2)?,
            state: bk::DeviceBuf::alloc(dev, s * h * 2)?,
            loop_in: bk::DeviceBuf::alloc(dev, s * h * 2)?,
            x: bk::DeviceBuf::alloc(dev, s * h * 2)?,
            norm: bk::DeviceBuf::alloc(dev, s * h * 2)?,
            branch: bk::DeviceBuf::alloc(dev, s * h * 2)?,
            su_logits: bk::DeviceBuf::alloc(dev, s * h * 2)?,
            ad_mid: bk::DeviceBuf::alloc(dev, s * r * 2)?,
            mlp_inter: bk::DeviceBuf::alloc(dev, s * inter * 2)?,
            gdp_fused: bk::DeviceBuf::alloc(dev, s * cfg.gdp_in_proj_dim() * 2)?,
            gdp_z: bk::DeviceBuf::alloc(dev, s * vd * 2)?,
            gdp_conv_in: bk::DeviceBuf::alloc(dev, s * cd * 2)?,
            gdp_conv_out: bk::DeviceBuf::alloc(dev, s * cd * 2)?,
            gdp_b_raw: bk::DeviceBuf::alloc(dev, s * m * hv * 2)?,
            gdp_a_raw: bk::DeviceBuf::alloc(dev, s * hv * 2)?,
            gdp_v: bk::DeviceBuf::alloc(dev, s * m * vd * 2)?,
            gdp_k: bk::DeviceBuf::alloc(dev, s * m * kd * 2)?,
            gdp_q: bk::DeviceBuf::alloc(dev, s * kd * 2)?,
            gdp_g_f32: bk::DeviceBuf::alloc(dev, s * hv * 4)?,
            gdp_beta_f32: bk::DeviceBuf::alloc(dev, s * m * hv * 4)?,
            gdp_o: bk::DeviceBuf::alloc(dev, s * vd * 2)?,
            gdp_norm_o: bk::DeviceBuf::alloc(dev, s * vd * 2)?,
            wy_scratch: bk::DeviceBuf::alloc(dev, wy_max_chunks * hv * wy_chunk_bytes)?,
            gqa_qkv: bk::DeviceBuf::alloc(dev, s * (cfg.q_dim() + 2 * cfg.kv_dim()) * 2)?,
            gqa_q: bk::DeviceBuf::alloc(dev, s * cfg.q_dim() * 2)?,
            gqa_o: bk::DeviceBuf::alloc(dev, s * cfg.q_dim() * 2)?,
            gqa_split_f32: bk::DeviceBuf::alloc(dev, cfg.num_attention_heads * 8 * 130 * 4)?,
            logits_f32: bk::DeviceBuf::alloc(dev, cfg.vocab_size * 4)?,
            logits_spec_f32: bk::DeviceBuf::alloc(dev, 8 * cfg.vocab_size * 4)?,
            d_pos: bk::DeviceBuf::alloc_zeroed(dev, 16)?,
            z_mid_saved: bk::DeviceBuf::alloc(dev, h * 2)?,
        })
    }
}

/// Output from one GPU forward call.
pub struct Dory2ForwardOut {
    pub last_logits: Option<Vec<f32>>,
    /// Per-token detached `state_k[H]` (populated only when `capture_jepa == true`).
    pub z_mid: Vec<Vec<f32>>,
    /// Per-token detached `norm_f[H]` (populated only when `capture_jepa == true`).
    pub z_fin: Vec<Vec<f32>>,
    /// Optional per-loop detached states `z_loops[loop_idx][tok][H]` (populated only when `capture_loops == true`).
    pub z_loops: Vec<Vec<Vec<f32>>>,
    /// Actual loop depth selected for the output block (`1..=num_loops`, <= `num_loops` when adaptive halt triggers).
    pub loops_used: usize,
}

/// Complete single-GPU Dory 2.0-4B engine.
pub struct Dory2GpuModel {
    pub dev: i32,
    pub config: Dory2Config,
    pub cublas: bk::CublasHandle,
    pub embed_tokens: bk::DeviceBuf,       // [V, H] BF16
    pub norm_f: bk::DeviceBuf,             // [H] BF16
    pub lm_head: Option<bk::DeviceBuf>,    // [V, H] BF16 (None if tied to embed_tokens)
    pub entry_norm: bk::DeviceBuf,         // [H] BF16
    pub state_update_w: bk::DeviceBuf,     // [H, H] BF16
    pub state_update_b: bk::DeviceBuf,     // [H] BF16
    pub state_alpha_sp_f32: bk::DeviceBuf, // [H] F32
    pub seam_table: Dory2GpuSeamTable,
    pub layers: Vec<Dory2GpuLayer>,
    pub scratch: Dory2Scratch,
    pub use_cuda_graphs: bool,
    pub stream: bk::CudaStream,
}

impl Drop for Dory2GpuModel {
    fn drop(&mut self) {
        let _ = bk::set_device(self.dev);
        let _ = self.stream.sync();
        let _ = bk::set_stream(std::ptr::null_mut());
    }
}

fn upload_cond_tables(
    dev: i32,
    cfg: &Dory2Config,
    tbl: &Dory2ConditioningTables,
) -> Result<(Dory2GpuSeamTable, Vec<Option<(bk::DeviceBuf, bk::DeviceBuf, bk::DeviceBuf, Option<bk::DeviceBuf>)>>), String> {
    let h = cfg.hidden_size;
    let r = cfg.loop_adapter_rank;
    let rows = tbl.total_rows;

    let mut es_bytes = Vec::with_capacity(rows * h * 2);
    let mut eb_bytes = Vec::with_capacity(rows * h * 2);
    let mut eg_bytes = Vec::with_capacity(rows * h * 2);
    let mut im_bytes = if cfg.loop_input_mixing {
        Some(Vec::with_capacity(rows * h * 2))
    } else {
        None
    };

    for row in &tbl.seam {
        es_bytes.extend_from_slice(&cond_vec_to_bf16(&row.entry_scale));
        eb_bytes.extend_from_slice(&cond_vec_to_bf16(&row.entry_shift));
        eg_bytes.extend_from_slice(&cond_vec_to_bf16(&row.exit_gate));
        if let (Some(dst), Some(src)) = (&mut im_bytes, &row.input_mix) {
            dst.extend_from_slice(&cond_vec_to_bf16(src));
        }
    }

    let seam_gpu = Dory2GpuSeamTable {
        entry_scale: bk::DeviceBuf::from_bytes(dev, &es_bytes)?,
        entry_shift: bk::DeviceBuf::from_bytes(dev, &eb_bytes)?,
        input_mix: match im_bytes {
            Some(b) => Some(bk::DeviceBuf::from_bytes(dev, &b)?),
            None => None,
        },
        exit_gate: bk::DeviceBuf::from_bytes(dev, &eg_bytes)?,
        hidden_size: h,
    };

    let mut layer_tables = Vec::with_capacity(cfg.num_hidden_layers);
    for p in 0..cfg.num_hidden_layers {
        if let Some(sub_rows) = &tbl.sublayer[p] {
            let mut sc = Vec::with_capacity(rows * h * 2);
            let mut sh = Vec::with_capacity(rows * h * 2);
            let mut gt = Vec::with_capacity(rows * h * 2);
            let mut ag = if r > 0 {
                Some(Vec::with_capacity(rows * r * 2))
            } else {
                None
            };
            for row in sub_rows {
                sc.extend_from_slice(&cond_vec_to_bf16(&row.scale));
                sh.extend_from_slice(&cond_vec_to_bf16(&row.shift));
                gt.extend_from_slice(&cond_vec_to_bf16(&row.gate));
                if let (Some(dst), Some(src)) = (&mut ag, &row.adapter_gate) {
                    dst.extend_from_slice(&cond_vec_to_bf16(src));
                }
            }
            let d_sc = bk::DeviceBuf::from_bytes(dev, &sc)?;
            let d_sh = bk::DeviceBuf::from_bytes(dev, &sh)?;
            let d_gt = bk::DeviceBuf::from_bytes(dev, &gt)?;
            let d_ag = match ag {
                Some(b) => Some(bk::DeviceBuf::from_bytes(dev, &b)?),
                None => None,
            };
            layer_tables.push(Some((d_sc, d_sh, d_gt, d_ag)));
        } else {
            layer_tables.push(None);
        }
    }
    Ok((seam_gpu, layer_tables))
}

impl Dory2GpuModel {
    /// Load Dory 2.0-4B directly onto `dev` from either a Safetensors directory or a GGUF file.
    pub fn load(path: &Path, dev: i32, max_chunk_tokens: usize) -> Result<Self, String> {
        let cfg = Dory2Config::load_from_path(path)?;
        let src = TensorSource::open(path)?;
        Self::load_from_source(cfg, &src, dev, max_chunk_tokens)
    }

    pub fn load_from_source(
        cfg: Dory2Config,
        src: &TensorSource,
        dev: i32,
        max_chunk_tokens: usize,
    ) -> Result<Self, String> {
        bk::set_device(dev)?;
        let stream = bk::CudaStream::new(dev)?;
        let cublas = bk::CublasHandle::new(dev)?;
        cublas.set_stream(&stream)?;

        let nm = Dory2NameMap::new(src.is_gguf());
        let cond_tbl = build_conditioning_tables_from_source(&cfg, src)?;
        let (seam_table, mut layer_cond_bufs) = upload_cond_tables(dev, &cfg, &cond_tbl)?;

        let embed_tokens = bk::DeviceBuf::from_bytes(dev, &src.load_as_bf16_bytes(nm.embed_tokens())?.0)?;
        let norm_f = bk::DeviceBuf::from_bytes(dev, &src.load_as_bf16_bytes(nm.norm_f())?.0)?;
        let lm_head = if cfg.tie_word_embeddings || !src.has_tensor(nm.lm_head()) {
            None
        } else {
            Some(bk::DeviceBuf::from_bytes(dev, &src.load_as_bf16_bytes(nm.lm_head())?.0)?)
        };
        let entry_norm = bk::DeviceBuf::from_bytes(dev, &src.load_as_bf16_bytes(nm.entry_norm())?.0)?;
        let state_update_w = bk::DeviceBuf::from_bytes(dev, &src.load_as_bf16_bytes(nm.state_update_w())?.0)?;
        let state_update_b = bk::DeviceBuf::from_bytes(dev, &src.load_as_bf16_bytes(nm.state_update_b())?.0)?;
        let (alpha_raw, _) = src.load_as_f32(nm.state_alpha())?;
        let alpha_sp: Vec<f32> = alpha_raw
            .into_iter()
            .map(|x| if x > 20.0 { x } else { (1.0f32 + x.exp()).ln() })
            .collect();
        let state_alpha_sp_f32 = bk::DeviceBuf::from_bytes(dev, &f32_slice_to_bytes(&alpha_sp))?;

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for p in 0..cfg.num_hidden_layers {
            let norm = bk::DeviceBuf::from_bytes(dev, &src.load_as_bf16_bytes(&nm.layer_norm(p))?.0)?;
            let cond = if let Some((scale, shift, gate, adapter_gate)) = layer_cond_bufs[p].take() {
                let (adapter_down, adapter_up) = if cfg.loop_adapter_rank > 0 {
                    let d = bk::DeviceBuf::from_bytes(
                        dev,
                        &src.load_as_bf16_bytes(&nm.loop_cond(p, "down_proj", "weight"))?.0,
                    )?;
                    let u = bk::DeviceBuf::from_bytes(
                        dev,
                        &src.load_as_bf16_bytes(&nm.loop_cond(p, "up_proj", "weight"))?.0,
                    )?;
                    (Some(d), Some(u))
                } else {
                    (None, None)
                };
                Some(Dory2GpuSublayerCond {
                    scale,
                    shift,
                    gate,
                    adapter_gate,
                    adapter_down,
                    adapter_up,
                    hidden_size: cfg.hidden_size,
                    adapter_rank: cfg.loop_adapter_rank,
                })
            } else {
                None
            };

            let mixer = match cfg.layer_types[p] {
                Dory2LayerKind::Mlp => Dory2GpuMixer::Mlp {
                    up_proj: bk::DeviceBuf::from_bytes(dev, &src.load_as_bf16_bytes(&nm.mlp_up(p))?.0)?,
                    down_proj: bk::DeviceBuf::from_bytes(dev, &src.load_as_bf16_bytes(&nm.mlp_down(p))?.0)?,
                },
                Dory2LayerKind::FullAttention => Dory2GpuMixer::FullAttn {
                    qkv_proj: bk::DeviceBuf::from_bytes(dev, &load_fused_gqa_qkv_bf16(&cfg, src, p)?)?,
                    o_proj: bk::DeviceBuf::from_bytes(dev, &src.load_as_bf16_bytes(&nm.attn_o(p))?.0)?,
                },
                Dory2LayerKind::LinearAttention => {
                    let neg_exp_a = load_gdp_neg_exp_a(&cfg, src, p)?;
                    let (dt_bias, _) = src.load_as_f32(&nm.gdp_dt_bias(p))?;
                    Dory2GpuMixer::Gdp {
                        in_proj: bk::DeviceBuf::from_bytes(dev, &load_fused_gdp_in_proj_bf16(&cfg, src, p)?)?,
                        conv1d: bk::DeviceBuf::from_bytes(dev, &load_gdp_conv1d_bf16(&cfg, src, p)?)?,
                        neg_exp_a: bk::DeviceBuf::from_bytes(dev, &f32_slice_to_bytes(&neg_exp_a))?,
                        dt_bias: bk::DeviceBuf::from_bytes(dev, &f32_slice_to_bytes(&dt_bias))?,
                        norm: bk::DeviceBuf::from_bytes(dev, &src.load_as_bf16_bytes(&nm.gdp_norm(p))?.0)?,
                        out_proj: bk::DeviceBuf::from_bytes(dev, &src.load_as_bf16_bytes(&nm.gdp_out(p))?.0)?,
                    }
                }
            };
            layers.push(Dory2GpuLayer { norm, cond, mixer });
        }

        let scratch = Dory2Scratch::alloc(dev, &cfg, max_chunk_tokens)?;
        let use_cuda_graphs = std::env::var("BREADGIN_NO_GRAPH")
            .map(|v| v != "1" && !v.eq_ignore_ascii_case("true"))
            .unwrap_or(true);
        Ok(Self {
            dev,
            config: cfg,
            stream,
            cublas,
            embed_tokens,
            norm_f,
            lm_head,
            entry_norm,
            state_update_w,
            state_update_b,
            state_alpha_sp_f32,
            seam_table,
            layers,
            scratch,
            use_cuda_graphs,
        })
    }

    pub fn lm_head_ptr(&self) -> *const c_void {
        match &self.lm_head {
            Some(b) => b.ptr,
            None => self.embed_tokens.ptr,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_sublayer_gpu(
        &self,
        p: usize,
        loop_idx: usize,
        cond_row: Option<usize>,
        x_in_ptr: *const c_void,
        x_out_ptr: *mut c_void,
        s: usize,
        kv_pos: usize,
        d_pos_ptr: Option<*const i32>,
        spec_hist: Option<&Dory2SpecHistory>,
        slot: &Dory2SlotState,
    ) -> Result<(), String> {
        let cfg = &self.config;
        let layer = &self.layers[p];
        let h = cfg.hidden_size as i32;
        let s_i = s as i32;
        let sc = &self.scratch;

        // 1. Pre-norm (+ optional FiLM + rank-r loop adapter)
        if let (Some(c), Some(row)) = (&layer.cond, cond_row) {
            check_k(
                unsafe {
                    bk::dory2_rmsnorm_film_bf16(
                        x_in_ptr,
                        layer.norm.ptr,
                        c.scale_ptr(row),
                        c.shift_ptr(row),
                        sc.norm.ptr,
                        s_i,
                        h,
                        cfg.rms_norm_eps,
                    )
                },
                "rmsnorm_film",
            )?;
            if let (Some(ad_down), Some(ad_up)) = (&c.adapter_down, &c.adapter_up) {
                let r = cfg.loop_adapter_rank as i32;
                check_k(
                    unsafe {
                        bk::breadgin_linear_bf16(
                            self.cublas.raw,
                            sc.norm.ptr,
                            ad_down.ptr,
                            sc.ad_mid.ptr,
                            s_i,
                            r,
                            h,
                        )
                    },
                    "adapter_down",
                )?;
                check_k(
                    unsafe {
                        bk::dory2_vec_mul_row_bf16(
                            sc.ad_mid.ptr,
                            c.adapter_gate_ptr(row),
                            sc.ad_mid.ptr,
                            s_i,
                            r,
                        )
                    },
                    "adapter_gate",
                )?;
                check_k(
                    unsafe {
                        bk::breadgin_linear_bf16(
                            self.cublas.raw,
                            sc.ad_mid.ptr,
                            ad_up.ptr,
                            sc.branch.ptr,
                            s_i,
                            h,
                            r,
                        )
                    },
                    "adapter_up",
                )?;
                check_k(
                    unsafe {
                        bk::dory2_add_bf16(sc.norm.ptr, sc.branch.ptr, sc.norm.ptr, s_i * h)
                    },
                    "adapter_add",
                )?;
            }
        } else {
            check_k(
                unsafe {
                    bk::breadgin_rmsnorm_bf16(
                        x_in_ptr,
                        layer.norm.ptr,
                        sc.norm.ptr,
                        s_i,
                        h,
                        cfg.rms_norm_eps,
                    )
                },
                "rmsnorm",
            )?;
        }

        // 2. Mixer -> sc.branch [S, H]
        match &layer.mixer {
            Dory2GpuMixer::Mlp { up_proj, down_proj } => {
                let inter = cfg.intermediate_size as i32;
                check_k(
                    unsafe {
                        bk::breadgin_linear_bf16(
                            self.cublas.raw,
                            sc.norm.ptr,
                            up_proj.ptr,
                            sc.mlp_inter.ptr,
                            s_i,
                            inter,
                            h,
                        )
                    },
                    "mlp_up",
                )?;
                check_k(
                    unsafe { bk::dory2_relu2_bf16(sc.mlp_inter.ptr, sc.mlp_inter.ptr, s_i * inter) },
                    "mlp_relu2",
                )?;
                check_k(
                    unsafe {
                        bk::breadgin_linear_bf16(
                            self.cublas.raw,
                            sc.mlp_inter.ptr,
                            down_proj.ptr,
                            sc.branch.ptr,
                            s_i,
                            h,
                            inter,
                        )
                    },
                    "mlp_down",
                )?;
            }
            Dory2GpuMixer::FullAttn { qkv_proj, o_proj } => {
                let kv_slot = slot.layout.kv_index(p, loop_idx);
                let q_dim = cfg.q_dim() as i32;
                let kv_dim = cfg.kv_dim() as i32;
                let qkv_dim = q_dim + 2 * kv_dim;
                check_k(
                    unsafe {
                        bk::breadgin_linear_bf16(
                            self.cublas.raw,
                            sc.norm.ptr,
                            qkv_proj.ptr,
                            sc.gqa_qkv.ptr,
                            s_i,
                            qkv_dim,
                            h,
                        )
                    },
                    "gqa_qkv",
                )?;
                if let Some(d_pos) = d_pos_ptr {
                    check_k(
                        unsafe {
                            bk::dory2_split_gqa_qkv_append_dev_bf16(
                                sc.gqa_qkv.ptr,
                                sc.gqa_q.ptr,
                                slot.kv_k[kv_slot].ptr,
                                slot.kv_v[kv_slot].ptr,
                                s_i,
                                d_pos,
                                q_dim,
                                kv_dim,
                            )
                        },
                        "gqa_split_append_dev",
                    )?;
                    let scale = 1.0f32 / (cfg.head_dim as f32).sqrt();
                    check_k(
                        unsafe {
                            bk::dory2_gqa_nope_decode_dev_bf16(
                                sc.gqa_q.ptr,
                                slot.kv_k[kv_slot].ptr,
                                slot.kv_v[kv_slot].ptr,
                                sc.gqa_o.ptr,
                                sc.gqa_split_f32.ptr as *mut f32,
                                d_pos,
                                cfg.num_attention_heads as i32,
                                cfg.num_key_value_heads as i32,
                                cfg.head_dim as i32,
                                scale,
                            )
                        },
                        "gqa_nope_decode_dev",
                    )?;
                } else {
                    check_k(
                        unsafe {
                            bk::dory2_split_gqa_qkv_append_bf16(
                                sc.gqa_qkv.ptr,
                                sc.gqa_q.ptr,
                                slot.kv_k[kv_slot].ptr,
                                slot.kv_v[kv_slot].ptr,
                                s_i,
                                kv_pos as i32,
                                q_dim,
                                kv_dim,
                            )
                        },
                        "gqa_split_append",
                    )?;
                    let scale = 1.0f32 / (cfg.head_dim as f32).sqrt();
                    check_k(
                        unsafe {
                            bk::dory2_gqa_nope_attn_bf16(
                                sc.gqa_q.ptr,
                                slot.kv_k[kv_slot].ptr,
                                slot.kv_v[kv_slot].ptr,
                                sc.gqa_o.ptr,
                                sc.gqa_split_f32.ptr as *mut f32,
                                s_i,
                                kv_pos as i32,
                                cfg.num_attention_heads as i32,
                                cfg.num_key_value_heads as i32,
                                cfg.head_dim as i32,
                                scale,
                            )
                        },
                        "gqa_nope_attn",
                    )?;
                }
                check_k(
                    unsafe {
                        bk::breadgin_linear_bf16(
                            self.cublas.raw,
                            sc.gqa_o.ptr,
                            o_proj.ptr,
                            sc.branch.ptr,
                            s_i,
                            h,
                            q_dim,
                        )
                    },
                    "gqa_o",
                )?;
            }
            Dory2GpuMixer::Gdp {
                in_proj,
                conv1d,
                neg_exp_a,
                dt_bias,
                norm,
                out_proj,
            } => {
                let gdp_slot = slot.layout.gdp_index(p, loop_idx);
                let m = cfg.linear_num_householder as i32;
                let hv = cfg.linear_num_value_heads as i32;
                let dv = cfg.linear_value_head_dim as i32;
                let hk = cfg.linear_num_key_heads as i32;
                let dk = cfg.linear_key_head_dim as i32;
                let vd = cfg.gdp_value_dim() as i32;
                let cd = cfg.gdp_conv_dim() as i32;
                let in_dim = cfg.gdp_in_proj_dim() as i32;

                check_k(
                    unsafe {
                        bk::breadgin_linear_bf16(
                            self.cublas.raw,
                            sc.norm.ptr,
                            in_proj.ptr,
                            sc.gdp_fused.ptr,
                            s_i,
                            in_dim,
                            h,
                        )
                    },
                    "gdp_in_proj",
                )?;
                check_k(
                    unsafe {
                        bk::dory2_split_gdp_in_bf16(
                            sc.gdp_fused.ptr,
                            sc.gdp_z.ptr,
                            sc.gdp_conv_in.ptr,
                            sc.gdp_b_raw.ptr,
                            sc.gdp_a_raw.ptr,
                            s_i,
                            vd,
                            cd,
                            m * hv,
                            hv,
                        )
                    },
                    "gdp_split_in",
                )?;
                check_k(
                    unsafe {
                        bk::dory2_gdp_gates_f32(
                            sc.gdp_a_raw.ptr,
                            sc.gdp_b_raw.ptr,
                            neg_exp_a.ptr as *const f32,
                            dt_bias.ptr as *const f32,
                            sc.gdp_g_f32.ptr as *mut f32,
                            sc.gdp_beta_f32.ptr as *mut f32,
                            s_i,
                            hv,
                            m,
                        )
                    },
                    "gdp_gates",
                )?;
                if let Some(hist) = spec_hist {
                    check_k(
                        unsafe {
                            bk::dory2_conv1d_silu_k4_spec_bf16(
                                sc.gdp_conv_in.ptr,
                                conv1d.ptr,
                                slot.gdp_conv_state[gdp_slot].ptr,
                                sc.gdp_conv_out.ptr,
                                hist.conv_hist[gdp_slot].ptr,
                                s_i,
                                cd,
                            )
                        },
                        "gdp_conv1d_spec",
                    )?;
                } else {
                    check_k(
                        unsafe {
                            bk::nemochonk_causal_conv1d_silu_k4_prefill_bf16(
                                sc.gdp_conv_in.ptr,
                                conv1d.ptr,
                                slot.gdp_conv_state[gdp_slot].ptr,
                                sc.gdp_conv_out.ptr,
                                s_i,
                                cd,
                            )
                        },
                        "gdp_conv1d",
                    )?;
                }
                check_k(
                    unsafe {
                        bk::dory2_gdp_conv_split_l2norm_bf16(
                            sc.gdp_conv_out.ptr,
                            sc.gdp_v.ptr,
                            sc.gdp_k.ptr,
                            sc.gdp_q.ptr,
                            s_i,
                            m,
                            hv,
                            dv,
                            hk,
                            dk,
                        )
                    },
                    "gdp_conv_split_l2norm",
                )?;
                if let Some(hist) = spec_hist {
                    check_k(
                        unsafe {
                            bk::dory2_gdp_recurrent_spec_dk64_dv32_bf16(
                                sc.gdp_q.ptr,
                                sc.gdp_k.ptr,
                                sc.gdp_v.ptr,
                                sc.gdp_g_f32.ptr as *const f32,
                                sc.gdp_beta_f32.ptr as *const f32,
                                slot.gdp_ssm_state[gdp_slot].ptr as *const f32,
                                hist.ssm_hist[gdp_slot].ptr as *mut f32,
                                sc.gdp_o.ptr,
                                s_i,
                                hv,
                                hk,
                                m,
                            )
                        },
                        "gdp_recurrent_spec",
                    )?;
                } else if s >= 16 && m == 3 {
                    check_k(
                        unsafe {
                            bk::dory2_gdp_wy_prefill_dk64_dv32_bf16(
                                sc.gdp_q.ptr,
                                sc.gdp_k.ptr,
                                sc.gdp_v.ptr,
                                sc.gdp_g_f32.ptr as *const f32,
                                sc.gdp_beta_f32.ptr as *const f32,
                                slot.gdp_ssm_state[gdp_slot].ptr as *mut f32,
                                sc.wy_scratch.ptr,
                                sc.wy_max_chunks as i32,
                                sc.gdp_o.ptr,
                                s_i,
                                hv,
                                hk,
                                m,
                            )
                        },
                        "gdp_wy_prefill",
                    )?;
                } else {
                    check_k(
                        unsafe {
                            bk::dory2_gdp_recurrent_dk64_dv32_bf16(
                                sc.gdp_q.ptr,
                                sc.gdp_k.ptr,
                                sc.gdp_v.ptr,
                                sc.gdp_g_f32.ptr as *const f32,
                                sc.gdp_beta_f32.ptr as *const f32,
                                slot.gdp_ssm_state[gdp_slot].ptr as *mut f32,
                                sc.gdp_o.ptr,
                                s_i,
                                hv,
                                hk,
                                m,
                            )
                        },
                        "gdp_recurrent",
                    )?;
                }
                // Mamba2 post-gate group RMSNorm: hk groups of (vd / hk)
                check_k(
                    unsafe {
                        bk::nemochonk_rmsnorm_gated_mamba2_bf16(
                            sc.gdp_o.ptr,
                            sc.gdp_z.ptr,
                            norm.ptr,
                            sc.gdp_norm_o.ptr,
                            s_i,
                            hk,
                            vd / hk,
                            cfg.rms_norm_eps,
                        )
                    },
                    "gdp_rmsnorm_gated",
                )?;
                check_k(
                    unsafe {
                        bk::breadgin_linear_bf16(
                            self.cublas.raw,
                            sc.gdp_norm_o.ptr,
                            out_proj.ptr,
                            sc.branch.ptr,
                            s_i,
                            h,
                            vd,
                        )
                    },
                    "gdp_out_proj",
                )?;
            }
        }

        // 3. Optional residual gate + residual add -> x_out_ptr
        let gate_ptr = match (&layer.cond, cond_row) {
            (Some(c), Some(row)) => c.gate_ptr(row),
            _ => std::ptr::null(),
        };
        check_k(
            unsafe {
                bk::dory2_residual_gate_add_bf16(x_in_ptr, sc.branch.ptr, gate_ptr, x_out_ptr, s_i, h)
            },
            "residual_gate_add",
        )?;
        Ok(())
    }

    /// Enqueue the full `S == 1` decode graph body onto `self.stream` (100% graph-capture safe).
    fn launch_decode_s1_body(&self, slot: &Dory2SlotState, num_loops: usize) -> Result<(), String> {
        let h = self.config.hidden_size;
        let h_i = h as i32;
        let d_pos = Some(self.scratch.d_pos.ptr as *const i32);

        check_k(
            unsafe {
                bk::dory2_embed_lookup_bf16(
                    self.embed_tokens.ptr,
                    self.scratch.tok_ids.ptr as *const i32,
                    self.scratch.h_in.ptr,
                    1,
                    h_i,
                )
            },
            "embed_lookup_s1",
        )?;

        for p in 0..self.config.n_input_layers {
            self.run_sublayer_gpu(
                p, 0, None,
                self.scratch.h_in.ptr, self.scratch.h_in.ptr,
                1, 0, d_pos, None, slot,
            )?;
        }

        bk::copy_between_devices_async(&self.scratch.state, &self.scratch.h_in, h * 2, &self.stream)?;

        let rec_start = self.config.n_input_layers;
        let rec_end = rec_start + self.config.n_recurrent_layers;
        for loop_idx in 0..num_loops {
            let row = Dory2Config::loop_table_row(num_loops, loop_idx);
            check_k(
                unsafe {
                    bk::dory2_add_bf16(
                        self.scratch.state.ptr,
                        self.scratch.h_in.ptr,
                        self.scratch.loop_in.ptr,
                        h_i,
                    )
                },
                "loop_input_add_s1",
            )?;
            if loop_idx > 0 {
                check_k(
                    unsafe {
                        bk::dory2_seam_entry_bf16(
                            self.scratch.loop_in.ptr,
                            self.scratch.h_in.ptr,
                            self.entry_norm.ptr,
                            self.seam_table.entry_scale_ptr(row),
                            self.seam_table.entry_shift_ptr(row),
                            self.seam_table.input_mix_ptr(row),
                            self.scratch.x.ptr,
                            1,
                            h_i,
                            self.config.rms_norm_eps,
                        )
                    },
                    "seam_entry_s1",
                )?;
            } else {
                bk::copy_between_devices_async(&self.scratch.x, &self.scratch.loop_in, h * 2, &self.stream)?;
            }
            for p in rec_start..rec_end {
                self.run_sublayer_gpu(
                    p, loop_idx, Some(row),
                    self.scratch.x.ptr, self.scratch.x.ptr,
                    1, 0, d_pos, None, slot,
                )?;
            }
            check_k(
                unsafe {
                    bk::breadgin_linear_bf16(
                        self.cublas.raw,
                        self.scratch.loop_in.ptr,
                        self.state_update_w.ptr,
                        self.scratch.su_logits.ptr,
                        1,
                        h_i,
                        h_i,
                    )
                },
                "state_update_proj_s1",
            )?;
            check_k(
                unsafe {
                    bk::dory2_state_update_exit_bf16(
                        self.scratch.state.ptr,
                        self.scratch.x.ptr,
                        self.scratch.su_logits.ptr,
                        self.state_update_b.ptr,
                        self.state_alpha_sp_f32.ptr as *const f32,
                        self.seam_table.exit_gate_ptr(row),
                        self.scratch.state.ptr,
                        1,
                        h_i,
                    )
                },
                "state_update_exit_s1",
            )?;
        }

        // Preserve z_mid = state_k inside static scratch (6 KiB D2D, graph-safe!)
        bk::copy_between_devices_async(&self.scratch.z_mid_saved, &self.scratch.state, h * 2, &self.stream)?;

        let out_row = Dory2Config::loop_table_row(num_loops, num_loops);
        for p in rec_end..self.config.num_hidden_layers {
            self.run_sublayer_gpu(
                p, 0, Some(out_row),
                self.scratch.state.ptr, self.scratch.state.ptr,
                1, 0, d_pos, None, slot,
            )?;
        }

        check_k(
            unsafe {
                bk::breadgin_rmsnorm_bf16(
                    self.scratch.state.ptr,
                    self.norm_f.ptr,
                    self.scratch.norm.ptr,
                    1,
                    h_i,
                    self.config.rms_norm_eps,
                )
            },
            "norm_f_s1",
        )?;

        check_k(
            unsafe {
                bk::breadgin_linear_bf16_to_f32(
                    self.cublas.raw,
                    self.scratch.norm.ptr,
                    self.lm_head_ptr(),
                    self.scratch.logits_f32.ptr as *mut f32,
                    1,
                    self.config.vocab_size as i32,
                    h_i,
                )
            },
            "lm_head_s1",
        )?;
        Ok(())
    }

    /// Fast CUDA-graphed `S == 1` decode step (captures once per `num_loops` on `slot`, replays at zero launch cost).
    fn forward_decode_s1_graphed(
        &mut self,
        slot: &mut Dory2SlotState,
        tok: u32,
        num_loops: usize,
        capture_jepa: bool,
    ) -> Result<Dory2ForwardOut, String> {
        self.stream.activate()?;
        let tok_i32 = tok as i32;
        let pos_i32 = slot.pos as i32;
        self.scratch.tok_ids.copy_from_host_async(&tok_i32.to_le_bytes())?;
        self.scratch.d_pos.copy_from_host_async(&pos_i32.to_le_bytes())?;

        let g_idx = num_loops - 1;
        if slot.decode_graphs[g_idx].is_none() {
            // Warmup once outside capture so cuBLAS initializes any internal workspaces cleanly
            self.launch_decode_s1_body(slot, num_loops)?;
            self.stream.sync()?;
            // Now capture for all subsequent decode steps!
            let graph = bk::capture_graph(&self.stream, || self.launch_decode_s1_body(slot, num_loops))?;
            slot.decode_graphs[g_idx] = Some(graph);
        } else {
            let graph = slot.decode_graphs[g_idx].as_ref().unwrap();
            graph.launch(&self.stream)?;
            self.stream.sync()?;
        }

        let mut raw = vec![0u8; self.config.vocab_size * 4];
        self.scratch.logits_f32.copy_to_host(&mut raw)?;
        let logits: Vec<f32> = raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();

        let (z_mid, z_fin) = if capture_jepa {
            let h = self.config.hidden_size;
            let mut bm = vec![0u8; h * 2];
            let mut bf = vec![0u8; h * 2];
            self.scratch.z_mid_saved.copy_to_host(&mut bm)?;
            self.scratch.norm.copy_to_host(&mut bf)?;
            (vec![bf16_bytes_to_f32_vec(&bm)], vec![bf16_bytes_to_f32_vec(&bf)])
        } else {
            (Vec::new(), Vec::new())
        };

        slot.pos += 1;
        Ok(Dory2ForwardOut {
            last_logits: Some(logits),
            z_mid,
            z_fin,
            z_loops: Vec::new(),
            loops_used: num_loops,
        })
    }

    /// Batched speculative verification pass for `loop_draft` (`S = tokens.len() <= 8`).
    /// Writes per-step post-token GDP states into `hist` without mutating `slot`'s GDP state;
    /// caller commits accepted step `step_idx` via `hist.commit_to_slot(slot, step_idx, old_pos + step_idx + 1, &model.stream)`.
    pub fn forward_spec_verify(
        &mut self,
        slot: &Dory2SlotState,
        hist: &Dory2SpecHistory,
        tokens: &[u32],
        num_loops: usize,
        capture_jepa: bool,
    ) -> Result<(Vec<Vec<f32>>, Vec<Vec<f32>>, Vec<Vec<f32>>), String> {
        let s = tokens.len();
        if s == 0 || s > 8 || s > hist.max_steps {
            return Err(format!("forward_spec_verify: invalid S={} (max_steps={})", s, hist.max_steps));
        }
        if slot.pos + s > slot.max_seq_len {
            return Err("forward_spec_verify: exceeds max_seq_len".to_string());
        }
        self.stream.activate()?;
        let h = self.config.hidden_size;
        let s_i = s as i32;
        let h_i = h as i32;
        let start_pos = slot.pos;

        let ids_i32: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
        let ids_bytes = unsafe { std::slice::from_raw_parts(ids_i32.as_ptr() as *const u8, s * 4) };
        self.scratch.tok_ids.copy_from_host_async(ids_bytes)?;

        check_k(
            unsafe {
                bk::dory2_embed_lookup_bf16(
                    self.embed_tokens.ptr,
                    self.scratch.tok_ids.ptr as *const i32,
                    self.scratch.h_in.ptr,
                    s_i,
                    h_i,
                )
            },
            "embed_lookup_spec",
        )?;

        for p in 0..self.config.n_input_layers {
            self.run_sublayer_gpu(
                p, 0, None,
                self.scratch.h_in.ptr, self.scratch.h_in.ptr,
                s, start_pos, None, Some(hist), slot,
            )?;
        }

        bk::copy_between_devices_async(&self.scratch.state, &self.scratch.h_in, s * h * 2, &self.stream)?;

        let rec_start = self.config.n_input_layers;
        let rec_end = rec_start + self.config.n_recurrent_layers;
        for loop_idx in 0..num_loops {
            let row = Dory2Config::loop_table_row(num_loops, loop_idx);
            check_k(
                unsafe {
                    bk::dory2_add_bf16(
                        self.scratch.state.ptr,
                        self.scratch.h_in.ptr,
                        self.scratch.loop_in.ptr,
                        s_i * h_i,
                    )
                },
                "loop_input_add_spec",
            )?;
            if loop_idx > 0 {
                check_k(
                    unsafe {
                        bk::dory2_seam_entry_bf16(
                            self.scratch.loop_in.ptr,
                            self.scratch.h_in.ptr,
                            self.entry_norm.ptr,
                            self.seam_table.entry_scale_ptr(row),
                            self.seam_table.entry_shift_ptr(row),
                            self.seam_table.input_mix_ptr(row),
                            self.scratch.x.ptr,
                            s_i,
                            h_i,
                            self.config.rms_norm_eps,
                        )
                    },
                    "seam_entry_spec",
                )?;
            } else {
                bk::copy_between_devices_async(&self.scratch.x, &self.scratch.loop_in, s * h * 2, &self.stream)?;
            }
            for p in rec_start..rec_end {
                self.run_sublayer_gpu(
                    p, loop_idx, Some(row),
                    self.scratch.x.ptr, self.scratch.x.ptr,
                    s, start_pos, None, Some(hist), slot,
                )?;
            }
            check_k(
                unsafe {
                    bk::breadgin_linear_bf16(
                        self.cublas.raw,
                        self.scratch.loop_in.ptr,
                        self.state_update_w.ptr,
                        self.scratch.su_logits.ptr,
                        s_i,
                        h_i,
                        h_i,
                    )
                },
                "state_update_proj_spec",
            )?;
            check_k(
                unsafe {
                    bk::dory2_state_update_exit_bf16(
                        self.scratch.state.ptr,
                        self.scratch.x.ptr,
                        self.scratch.su_logits.ptr,
                        self.state_update_b.ptr,
                        self.state_alpha_sp_f32.ptr as *const f32,
                        self.seam_table.exit_gate_ptr(row),
                        self.scratch.state.ptr,
                        s_i,
                        h_i,
                    )
                },
                "state_update_exit_spec",
            )?;
        }

        let mut z_mid_out = Vec::new();
        if capture_jepa {
            self.stream.sync()?;
            let mut bm = vec![0u8; s * h * 2];
            self.scratch.state.copy_to_host(&mut bm)?;
            let f = bf16_bytes_to_f32_vec(&bm);
            for t in 0..s {
                z_mid_out.push(f[t * h..(t + 1) * h].to_vec());
            }
        }

        let out_row = Dory2Config::loop_table_row(num_loops, num_loops);
        for p in rec_end..self.config.num_hidden_layers {
            self.run_sublayer_gpu(
                p, 0, Some(out_row),
                self.scratch.state.ptr, self.scratch.state.ptr,
                s, start_pos, None, Some(hist), slot,
            )?;
        }

        check_k(
            unsafe {
                bk::breadgin_rmsnorm_bf16(
                    self.scratch.state.ptr,
                    self.norm_f.ptr,
                    self.scratch.norm.ptr,
                    s_i,
                    h_i,
                    self.config.rms_norm_eps,
                )
            },
            "norm_f_spec",
        )?;

        // Batched LM head for ALL S positions [S, V]
        check_k(
            unsafe {
                bk::breadgin_linear_bf16_to_f32(
                    self.cublas.raw,
                    self.scratch.norm.ptr,
                    self.lm_head_ptr(),
                    self.scratch.logits_spec_f32.ptr as *mut f32,
                    s_i,
                    self.config.vocab_size as i32,
                    h_i,
                )
            },
            "lm_head_spec",
        )?;
        self.stream.sync()?;

        let v = self.config.vocab_size;
        let mut raw = vec![0u8; s * v * 4];
        self.scratch.logits_spec_f32.copy_to_host(&mut raw)?;
        let mut logits_all = Vec::with_capacity(s);
        for t in 0..s {
            let slice = &raw[t * v * 4..(t + 1) * v * 4];
            logits_all.push(
                slice
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                    .collect(),
            );
        }

        let mut z_fin_out = Vec::new();
        if capture_jepa {
            let mut bf = vec![0u8; s * h * 2];
            self.scratch.norm.copy_to_host(&mut bf)?;
            let f = bf16_bytes_to_f32_vec(&bf);
            for t in 0..s {
                z_fin_out.push(f[t * h..(t + 1) * h].to_vec());
            }
        }

        Ok((logits_all, z_mid_out, z_fin_out))
    }

    /// Run a forward pass over `tokens` (uses CUDA Graph automatically for `S == 1` decode,
    /// and automatically chunks if `tokens.len() > scratch.max_chunk`).
    pub fn forward_tokens(
        &mut self,
        slot: &mut Dory2SlotState,
        tokens: &[u32],
        num_loops: usize,
        compute_logits: bool,
        capture_jepa: bool,
    ) -> Result<Dory2ForwardOut, String> {
        self.forward_tokens_ex(slot, tokens, num_loops, compute_logits, capture_jepa, false, 0.0)
    }

    /// Extended forward pass supporting per-loop latent trajectory capture (`z_loops[0..k]`)
    /// and adaptive per-token loop halting / zero-cost loop selection (`halt_tol > 0.0`).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_tokens_ex(
        &mut self,
        slot: &mut Dory2SlotState,
        tokens: &[u32],
        num_loops: usize,
        compute_logits: bool,
        capture_jepa: bool,
        capture_loops: bool,
        halt_tol: f32,
    ) -> Result<Dory2ForwardOut, String> {
        if tokens.is_empty() {
            return Err("forward_tokens: empty token slice".to_string());
        }
        if num_loops == 0 || num_loops > slot.layout.max_loops {
            return Err(format!(
                "num_loops={} out of range 1..={}",
                num_loops, slot.layout.max_loops
            ));
        }
        if slot.pos + tokens.len() > slot.max_seq_len {
            return Err(format!(
                "sequence length {} + {} exceeds slot max_seq_len {}",
                slot.pos,
                tokens.len(),
                slot.max_seq_len
            ));
        }

        // Fast CUDA-graphed path for single-token decode (when loop capture & adaptive halt are OFF)!
        if tokens.len() == 1
            && compute_logits
            && self.use_cuda_graphs
            && num_loops <= 4
            && !capture_loops
            && halt_tol <= 0.0
        {
            return self.forward_decode_s1_graphed(slot, tokens[0], num_loops, capture_jepa);
        }

        self.stream.activate()?;
        let h = self.config.hidden_size;
        let max_c = self.scratch.max_chunk;

        let mut all_z_mid: Vec<Vec<f32>> = Vec::new();
        let mut all_z_fin: Vec<Vec<f32>> = Vec::new();
        let mut all_z_loops: Vec<Vec<Vec<f32>>> = if capture_loops {
            (0..num_loops).map(|_| Vec::new()).collect()
        } else {
            Vec::new()
        };
        let mut last_logits: Option<Vec<f32>> = None;
        let mut final_loops_used = num_loops;

        let total = tokens.len();
        let mut offset = 0usize;
        while offset < total {
            let end = (offset + max_c).min(total);
            let is_last_chunk = end == total;
            let chunk = &tokens[offset..end];
            let s = chunk.len();
            let s_i = s as i32;
            let h_i = h as i32;
            let start_pos = slot.pos;

            // Upload token IDs
            let ids_i32: Vec<i32> = chunk.iter().map(|&t| t as i32).collect();
            let ids_bytes = unsafe {
                std::slice::from_raw_parts(ids_i32.as_ptr() as *const u8, ids_i32.len() * 4)
            };
            self.scratch.tok_ids.copy_from_host_async(ids_bytes)?;

            // Embedding lookup -> sc.h_in
            check_k(
                unsafe {
                    bk::dory2_embed_lookup_bf16(
                        self.embed_tokens.ptr,
                        self.scratch.tok_ids.ptr as *const i32,
                        self.scratch.h_in.ptr,
                        s_i,
                        h_i,
                    )
                },
                "embed_lookup",
            )?;

            // 1. Input block (layers 0..n_input_layers) in-place on sc.h_in
            for p in 0..self.config.n_input_layers {
                self.run_sublayer_gpu(
                    p,
                    0,
                    None,
                    self.scratch.h_in.ptr,
                    self.scratch.h_in.ptr,
                    s,
                    start_pos,
                    None,
                    None,
                    slot,
                )?;
            }

            // state = h_in
            bk::copy_between_devices_async(
                &self.scratch.state,
                &self.scratch.h_in,
                s * h * 2,
                &self.stream,
            )?;

            // 2. Recurrent block executed `num_loops` times (with optional per-loop capture & adaptive halting)
            let rec_start = self.config.n_input_layers;
            let rec_end = rec_start + self.config.n_recurrent_layers;
            let can_early_break = s == 1 && halt_tol > 0.0 && num_loops >= 2 && slot.layout.kv_mode == RecurrentKvMode::LastLoop;
            let can_zero_cost_select = s == 1 && halt_tol > 0.0 && num_loops >= 2 && slot.layout.kv_mode == RecurrentKvMode::PerLoop;
            let mut prev_state_f32: Option<Vec<f32>> = None;
            let mut selected_state_bf16: Option<Vec<u8>> = None;
            let mut used_loops = num_loops;

            for loop_idx in 0..num_loops {
                let row = Dory2Config::loop_table_row(num_loops, loop_idx);
                // loop_in = state + h_in
                check_k(
                    unsafe {
                        bk::dory2_add_bf16(
                            self.scratch.state.ptr,
                            self.scratch.h_in.ptr,
                            self.scratch.loop_in.ptr,
                            s_i * h_i,
                        )
                    },
                    "loop_input_add",
                )?;

                // x = seam.entry(loop_in, h_in) if loop_idx > 0 else loop_in
                if loop_idx > 0 {
                    check_k(
                        unsafe {
                            bk::dory2_seam_entry_bf16(
                                self.scratch.loop_in.ptr,
                                self.scratch.h_in.ptr,
                                self.entry_norm.ptr,
                                self.seam_table.entry_scale_ptr(row),
                                self.seam_table.entry_shift_ptr(row),
                                self.seam_table.input_mix_ptr(row),
                                self.scratch.x.ptr,
                                s_i,
                                h_i,
                                self.config.rms_norm_eps,
                            )
                        },
                        "seam_entry",
                    )?;
                } else {
                    bk::copy_between_devices_async(
                        &self.scratch.x,
                        &self.scratch.loop_in,
                        s * h * 2,
                        &self.stream,
                    )?;
                }

                for p in rec_start..rec_end {
                    self.run_sublayer_gpu(
                        p,
                        loop_idx,
                        Some(row),
                        self.scratch.x.ptr,
                        self.scratch.x.ptr,
                        s,
                        start_pos,
                        None,
                        None,
                        slot,
                    )?;
                }

                // state_update_logits = W_su @ loop_in
                check_k(
                    unsafe {
                        bk::breadgin_linear_bf16(
                            self.cublas.raw,
                            self.scratch.loop_in.ptr,
                            self.state_update_w.ptr,
                            self.scratch.su_logits.ptr,
                            s_i,
                            h_i,
                            h_i,
                        )
                    },
                    "state_update_proj",
                )?;
                // state = seam.exit(state, state_update(state, x, loop_in))
                check_k(
                    unsafe {
                        bk::dory2_state_update_exit_bf16(
                            self.scratch.state.ptr,
                            self.scratch.x.ptr,
                            self.scratch.su_logits.ptr,
                            self.state_update_b.ptr,
                            self.state_alpha_sp_f32.ptr as *const f32,
                            self.seam_table.exit_gate_ptr(row),
                            self.scratch.state.ptr,
                            s_i,
                            h_i,
                        )
                    },
                    "state_update_exit",
                )?;

                if capture_loops || can_early_break || can_zero_cost_select {
                    self.stream.sync()?;
                    let mut buf = vec![0u8; s * h * 2];
                    self.scratch.state.copy_to_host(&mut buf)?;
                    let cur_f = bf16_bytes_to_f32_vec(&buf);
                    if capture_loops {
                        for t in 0..s {
                            all_z_loops[loop_idx].push(cur_f[t * h..(t + 1) * h].to_vec());
                        }
                    }
                    if (can_early_break || can_zero_cost_select) && selected_state_bf16.is_none() {
                        if let Some(prev) = &prev_state_f32 {
                            let mut diff_sq = 0.0f64;
                            let mut norm_sq = 0.0f64;
                            for i in 0..h {
                                let d = (cur_f[i] - prev[i]) as f64;
                                diff_sq += d * d;
                                norm_sq += (cur_f[i] as f64) * (cur_f[i] as f64);
                            }
                            let rel_delta = (diff_sq.sqrt() / (norm_sq.sqrt() + 1e-6)) as f32;
                            if rel_delta <= halt_tol {
                                used_loops = loop_idx + 1;
                                if can_early_break {
                                    break;
                                } else {
                                    // PerLoop KV safety: keep advancing remaining loop caches, then zero-cost select z^(k*)!
                                    selected_state_bf16 = Some(buf);
                                }
                            }
                        }
                        prev_state_f32 = Some(cur_f);
                    }
                }
            }

            if let Some(sel_buf) = selected_state_bf16 {
                self.scratch.state.copy_from_host_async(&sel_buf)?;
            }
            final_loops_used = used_loops;

            // Capture z_mid = state_k if requested
            if capture_jepa {
                self.stream.sync()?;
                let mut buf = vec![0u8; s * h * 2];
                self.scratch.state.copy_to_host(&mut buf)?;
                let f = bf16_bytes_to_f32_vec(&buf);
                for t in 0..s {
                    all_z_mid.push(f[t * h..(t + 1) * h].to_vec());
                }
            }

            // 3. Output block (conditioned on step == used_loops)
            let out_row = Dory2Config::loop_table_row(used_loops, used_loops);
            for p in rec_end..self.config.num_hidden_layers {
                self.run_sublayer_gpu(
                    p,
                    0,
                    Some(out_row),
                    self.scratch.state.ptr,
                    self.scratch.state.ptr,
                    s,
                    start_pos,
                    None,
                    None,
                    slot,
                )?;
            }

            // Final RMSNorm -> sc.norm [S, H]
            check_k(
                unsafe {
                    bk::breadgin_rmsnorm_bf16(
                        self.scratch.state.ptr,
                        self.norm_f.ptr,
                        self.scratch.norm.ptr,
                        s_i,
                        h_i,
                        self.config.rms_norm_eps,
                    )
                },
                "norm_f",
            )?;

            if capture_jepa {
                self.stream.sync()?;
                let mut buf = vec![0u8; s * h * 2];
                self.scratch.norm.copy_to_host(&mut buf)?;
                let f = bf16_bytes_to_f32_vec(&buf);
                for t in 0..s {
                    all_z_fin.push(f[t * h..(t + 1) * h].to_vec());
                }
            }

            // LM head on final token of the final chunk
            if is_last_chunk && compute_logits {
                let last_h_ptr = unsafe {
                    (self.scratch.norm.ptr as *const u8).add((s - 1) * h * 2) as *const c_void
                };
                check_k(
                    unsafe {
                        bk::breadgin_linear_bf16_to_f32(
                            self.cublas.raw,
                            last_h_ptr,
                            self.lm_head_ptr(),
                            self.scratch.logits_f32.ptr as *mut f32,
                            1,
                            self.config.vocab_size as i32,
                            h_i,
                        )
                    },
                    "lm_head",
                )?;
                self.stream.sync()?;
                let mut raw = vec![0u8; self.config.vocab_size * 4];
                self.scratch.logits_f32.copy_to_host(&mut raw)?;
                let logits: Vec<f32> = raw
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                    .collect();
                last_logits = Some(logits);
            }

            slot.pos += s;
            offset = end;
        }

        if last_logits.is_none() && !capture_jepa {
            self.stream.sync()?;
        }

        Ok(Dory2ForwardOut {
            last_logits,
            z_mid: all_z_mid,
            z_fin: all_z_fin,
            z_loops: all_z_loops,
            loops_used: final_loops_used,
        })
    }
}
