//! Native SM80 DFlash2 Block-Diffusion Speculative Drafter for GLM-5.3-Flash.
//! Runs entirely on the last GPU (GPU 3) alongside `lm_head` (~2.18 GiB weights + ~1.21 GiB embed_tokens).
//! Drafts K=7 tokens in ONE parallel CUDA-Graph forward pass using target hidden states after 0-indexed
//! decoder layers [5, 14, 24, 33, 42] (matching vLLM eagle3_utils: layer_ids = [i+1], if idx+1 in layer_ids).

use crate::safetensors::TensorMeta;
use breadgin_kernels::{capture_graph, check, set_device, CublasHandle, CudaGraphExec, CudaStream, DeviceBuf};
use memmap2::Mmap;
use serde::Deserialize;
use std::collections::HashMap;
use std::ffi::c_void;
use std::fs::{self, File};
use std::path::Path;

#[derive(Debug, Clone, Deserialize)]
pub struct DFlash2SubConfig {
    pub block_size: usize,
    pub conv_group_size: usize,
    pub conv_kernel_size: usize,
    pub mask_token_id: i32,
    pub selector_rank: usize,
    pub selector_top_k: usize,
    pub target_layer_ids: Vec<usize>, // 0-based post-layer indices: [5, 14, 24, 33, 42]
}

fn default_dflash2_rope_theta() -> f32 {
    10000.0
}

#[derive(Debug, Clone, Deserialize)]
pub struct DFlash2Config {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub rms_norm_eps: f32,
    pub sliding_window: usize,
    pub vocab_size: usize,
    /// NeoX RoPE base for the drafter's K/Q rotary. GLM drafter configs omit
    /// this field (kernel call sites historically hardcoded 10000.0); the
    /// RadixArk qwen4 drafter uses 1e7 full rotary. The default keeps the GLM
    /// path byte-identical.
    #[serde(default = "default_dflash2_rope_theta")]
    pub rope_theta: f32,
    pub dflash_config: DFlash2SubConfig,
}

pub struct DFlash2LayerWeights {
    pub input_layernorm: DeviceBuf,
    pub post_attention_layernorm: DeviceBuf,
    pub attn_conv_base: DeviceBuf, // [2, 2, 4096] BF16
    pub attn_conv_proj: DeviceBuf, // [1024, 4096] BF16
    pub qkv_proj: DeviceBuf,       // Fused [4096 + 1024 + 1024 = 6144, 4096] BF16 (kv_proj starts at q_bytes!)
    pub q_bytes: usize,
    pub q_norm: DeviceBuf,         // [128] BF16
    pub k_norm: DeviceBuf,         // [128] BF16
    pub o_proj: DeviceBuf,         // [4096, 4096] BF16
    pub mlp_conv_base: DeviceBuf,  // [2, 2, 4096] BF16
    pub mlp_conv_proj: DeviceBuf,  // [1024, 4096] BF16
    pub gate_up_proj: DeviceBuf,   // Fused [24576, 4096] BF16
    pub down_proj: DeviceBuf,      // [4096, 12288] BF16
}

pub struct DFlash2Model {
    pub dev: i32,
    pub cfg: DFlash2Config,
    /// 0-based target decoder layer indices whose post-layer mHC mean hidden state is tapped: [5, 14, 24, 33, 42]
    pub tap_layers_0based: Vec<usize>,
    pub embed_tokens: DeviceBuf,   // [154880, 4096] BF16 (copied from target GPU 0)
    pub fc: DeviceBuf,             // [4096, 20480] BF16
    pub hidden_norm: DeviceBuf,    // [4096] BF16
    pub norm: DeviceBuf,           // [4096] BF16
    pub pred_codebook: DeviceBuf,  // [154880, 256] BF16
    pub succ_codebook: DeviceBuf,  // [154880, 256] BF16
    pub sel_hidden_proj: DeviceBuf,// [256, 4096] BF16
    pub layers: Vec<DFlash2LayerWeights>,
    pub scratch: DFlash2Scratch,
}

pub struct DFlash2Scratch {
    pub max_ctx_chunk: usize,
    pub d_block_ids: DeviceBuf,        // [8] I32
    pub d_draft_params: DeviceBuf,     // [4] I32: [block_start_pos, ctx_start, ctx_len, anchor_token_id]
    pub aux_concat: DeviceBuf,         // [max_ctx_chunk, 20480] BF16
    pub ctx_h: DeviceBuf,            // [max_ctx_chunk, 4096] BF16
    pub ctx_kv_tmp: DeviceBuf,       // [max_ctx_chunk, 2048] BF16 (fused K+V)
    pub ctx_k_tmp: DeviceBuf,        // [max_ctx_chunk, 1024] BF16
    pub ctx_v_tmp: DeviceBuf,        // [max_ctx_chunk, 1024] BF16
    pub h_a: DeviceBuf,              // [8, 4096] BF16
    pub h_b: DeviceBuf,              // [8, 4096] BF16
    pub conv_coeffs: DeviceBuf,      // [8, 1024] BF16
    pub conv_out: DeviceBuf,         // [8, 4096] BF16
    pub qkv_blk: DeviceBuf,          // [8, 6144] BF16 (fused Q+K+V)
    pub q_blk: DeviceBuf,            // [8, 4096] BF16
    pub k_blk: DeviceBuf,            // [8, 1024] BF16
    pub v_blk: DeviceBuf,            // [8, 1024] BF16
    pub attn_out: DeviceBuf,         // [8, 4096] BF16
    pub mlp_gate_up: DeviceBuf,      // [8, 24576] BF16 (fused gate+up)
    pub mlp_inter: DeviceBuf,        // [8, 12288] BF16
    pub draft_logits: DeviceBuf,     // [7, 154880] F32
    pub h_sel: DeviceBuf,            // [7, 256] BF16
    pub cand_ids: DeviceBuf,         // [7, 16] I32
    pub cand_logits: DeviceBuf,      // [7, 16] F32
    pub out_ids: DeviceBuf,          // [7] I32
}

pub struct DFlash2Cache {
    pub ring_cap: usize,       // Fixed sliding_window (2048) -> 40 MiB constant even at 1M context!
    pub ctx_len: usize,
    pub k_ctx: Vec<DeviceBuf>, // [5][ring_cap, 8, 128] BF16
    pub v_ctx: Vec<DeviceBuf>, // [5][ring_cap, 8, 128] BF16
    pub aux_tap_bufs: Vec<DeviceBuf>, // [5][max_ctx_chunk, 4096] BF16 per-slot tap targets on GPU 3
    pub draft_graph: Option<CudaGraphExec>,
}

impl DFlash2Cache {
    pub fn new(dev: i32, _max_seq: usize, max_ctx_chunk: usize, cfg: &DFlash2Config) -> Result<Self, String> {
        set_device(dev)?;
        let ring_cap = cfg.sliding_window.max(2048).next_power_of_two();
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let mut k_ctx = Vec::with_capacity(cfg.num_hidden_layers);
        let mut v_ctx = Vec::with_capacity(cfg.num_hidden_layers);
        for _ in 0..cfg.num_hidden_layers {
            k_ctx.push(DeviceBuf::alloc_zeroed(dev, ring_cap * kv_dim * 2)?);
            v_ctx.push(DeviceBuf::alloc_zeroed(dev, ring_cap * kv_dim * 2)?);
        }
        let n_taps = cfg.dflash_config.target_layer_ids.len();
        let mut aux_tap_bufs = Vec::with_capacity(n_taps);
        for _ in 0..n_taps {
            aux_tap_bufs.push(DeviceBuf::alloc(dev, max_ctx_chunk * cfg.hidden_size * 2)?);
        }
        Ok(Self { ring_cap, ctx_len: 0, k_ctx, v_ctx, aux_tap_bufs, draft_graph: None })
    }

    pub fn reset(&mut self) {
        self.ctx_len = 0;
    }

    pub fn save_to(&self, snap: &mut DFlash2Snapshot) -> Result<(), String> {
        snap.ctx_len = self.ctx_len;
        for i in 0..self.k_ctx.len() {
            unsafe {
                check(
                    breadgin_kernels::breadgin_memcpy_d2d_async(
                        snap.k_ctx[i].as_mut_ptr(),
                        self.k_ctx[i].as_ptr(),
                        self.k_ctx[i].bytes,
                    ),
                    "df_save_k",
                )?;
                check(
                    breadgin_kernels::breadgin_memcpy_d2d_async(
                        snap.v_ctx[i].as_mut_ptr(),
                        self.v_ctx[i].as_ptr(),
                        self.v_ctx[i].bytes,
                    ),
                    "df_save_v",
                )?;
            }
        }
        Ok(())
    }

    pub fn restore_from(&mut self, snap: &DFlash2Snapshot) -> Result<(), String> {
        self.ctx_len = snap.ctx_len;
        for i in 0..self.k_ctx.len() {
            unsafe {
                check(
                    breadgin_kernels::breadgin_memcpy_d2d_async(
                        self.k_ctx[i].as_mut_ptr(),
                        snap.k_ctx[i].as_ptr(),
                        self.k_ctx[i].bytes,
                    ),
                    "df_rest_k",
                )?;
                check(
                    breadgin_kernels::breadgin_memcpy_d2d_async(
                        self.v_ctx[i].as_mut_ptr(),
                        snap.v_ctx[i].as_ptr(),
                        self.v_ctx[i].bytes,
                    ),
                    "df_rest_v",
                )?;
            }
        }
        Ok(())
    }

    /// Async GPU-local D2D copy of DFlash2 sliding-window ring buffer directly into another slot.
    pub fn copy_to(&self, dst: &mut DFlash2Cache) -> Result<(), String> {
        dst.ctx_len = self.ctx_len;
        for i in 0..self.k_ctx.len() {
            unsafe {
                check(
                    breadgin_kernels::breadgin_memcpy_d2d_async(
                        dst.k_ctx[i].as_mut_ptr(),
                        self.k_ctx[i].as_ptr(),
                        self.k_ctx[i].bytes,
                    ),
                    "df_clone_k",
                )?;
                check(
                    breadgin_kernels::breadgin_memcpy_d2d_async(
                        dst.v_ctx[i].as_mut_ptr(),
                        self.v_ctx[i].as_ptr(),
                        self.v_ctx[i].bytes,
                    ),
                    "df_clone_v",
                )?;
            }
        }
        Ok(())
    }
}

/// GPU-resident snapshot of DFlash2's 2048-token sliding-window KV ring buffer (40 MiB) for exact prefix caching.
pub struct DFlash2Snapshot {
    pub ctx_len: usize,
    pub k_ctx: Vec<DeviceBuf>,
    pub v_ctx: Vec<DeviceBuf>,
}

impl DFlash2Snapshot {
    pub fn new(dev: i32, cfg: &DFlash2Config) -> Result<Self, String> {
        set_device(dev)?;
        let ring_cap = cfg.sliding_window.max(2048).next_power_of_two();
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let mut k_ctx = Vec::with_capacity(cfg.num_hidden_layers);
        let mut v_ctx = Vec::with_capacity(cfg.num_hidden_layers);
        for _ in 0..cfg.num_hidden_layers {
            k_ctx.push(DeviceBuf::alloc_zeroed(dev, ring_cap * kv_dim * 2)?);
            v_ctx.push(DeviceBuf::alloc_zeroed(dev, ring_cap * kv_dim * 2)?);
        }
        Ok(Self { ctx_len: 0, k_ctx, v_ctx })
    }
}

impl DFlash2Model {
    pub fn load(
        dflash_dir: &Path,
        target_embed_on_gpu0: &DeviceBuf,
        dev: i32,
        max_ctx_chunk: usize,
        force_k: Option<usize>,
    ) -> Result<Self, String> {
        set_device(dev)?;
        let cfg_txt = fs::read_to_string(dflash_dir.join("config.json"))
            .map_err(|e| format!("read dflash2 config: {}", e))?;
        let mut cfg: DFlash2Config =
            serde_json::from_str(&cfg_txt).map_err(|e| format!("parse dflash2 config: {}", e))?;
        // Qwen4-only K override (BREADGIN_DFLASH2_K, wired from model.rs for qwen4
        // family only): shrink the drafter block to K+1 rows so the drafter
        // proposes exactly K tokens per step. Lossless by construction: the
        // verify pass still checks every draft against target argmax, so
        // truncating K only changes how many candidates are proposed.
        if let Some(k) = force_k {
            let k = k.clamp(1, cfg.dflash_config.block_size.saturating_sub(1));
            cfg.dflash_config.block_size = k + 1;
        }

        let sf_path = dflash_dir.join("model.safetensors");
        let file = File::open(&sf_path).map_err(|e| format!("open {}: {}", sf_path.display(), e))?;
        let mmap = unsafe { Mmap::map(&file).map_err(|e| format!("mmap {}: {}", sf_path.display(), e))? };
        let hdr_len = u64::from_le_bytes(mmap[0..8].try_into().unwrap()) as usize;
        let data_start = 8 + hdr_len;
        let raw_hdr: serde_json::Value =
            serde_json::from_slice(&mmap[8..data_start]).map_err(|e| format!("parse dflash2 hdr: {}", e))?;
        let mut metas: HashMap<String, TensorMeta> = HashMap::new();
        if let Some(obj) = raw_hdr.as_object() {
            for (k, v) in obj {
                if k == "__metadata__" { continue; }
                if let Ok(m) = serde_json::from_value::<TensorMeta>(v.clone()) {
                    metas.insert(k.clone(), m);
                }
            }
        }

        let load_t = |name: &str| -> Result<DeviceBuf, String> {
            let m = metas.get(name).ok_or_else(|| format!("dflash2 tensor '{}' missing", name))?;
            let s = data_start + m.data_offsets[0];
            let e = data_start + m.data_offsets[1];
            DeviceBuf::from_bytes(dev, &mmap[s..e])
        };
        let load_concat = |names: &[String]| -> Result<(DeviceBuf, Vec<usize>), String> {
            let mut slices: Vec<&[u8]> = Vec::with_capacity(names.len());
            let mut lens: Vec<usize> = Vec::with_capacity(names.len());
            let mut total = 0usize;
            for name in names {
                let m = metas.get(name).ok_or_else(|| format!("dflash2 tensor '{}' missing", name))?;
                let s = data_start + m.data_offsets[0];
                let e = data_start + m.data_offsets[1];
                let sl = &mmap[s..e];
                lens.push(sl.len());
                total += sl.len();
                slices.push(sl);
            }
            let buf = DeviceBuf::alloc(dev, total)?;
            let mut off = 0usize;
            for sl in slices {
                unsafe {
                    let dst = (buf.as_mut_ptr() as *mut u8).add(off) as *mut c_void;
                    check(breadgin_kernels::breadgin_memcpy_h2d(dst, sl.as_ptr() as *const c_void, sl.len()), "df_concat_h2d")?;
                }
                off += sl.len();
            }
            Ok((buf, lens))
        };

        // Copy embed_tokens from GPU 0 to GPU `dev`
        let embed_tokens = DeviceBuf::alloc(dev, target_embed_on_gpu0.bytes)?;
        breadgin_kernels::copy_between_devices(&embed_tokens, target_embed_on_gpu0, target_embed_on_gpu0.bytes)?;

        let fc = load_t("fc.weight")?;
        let hidden_norm = load_t("hidden_norm.weight")?;
        let norm = load_t("norm.weight")?;
        let pred_codebook = load_t("candidate_selector.predecessor_codebook")?;
        let succ_codebook = load_t("candidate_selector.successor_codebook")?;
        let sel_hidden_proj = load_t("candidate_selector.hidden_projection.weight")?;

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            let p = format!("layers.{}", i);
            let (qkv_proj, qkv_lens) = load_concat(&[
                format!("{}.self_attn.q_proj.weight", p),
                format!("{}.self_attn.k_proj.weight", p),
                format!("{}.self_attn.v_proj.weight", p),
            ])?;
            let (gate_up_proj, _) = load_concat(&[
                format!("{}.mlp.gate_proj.weight", p),
                format!("{}.mlp.up_proj.weight", p),
            ])?;
            layers.push(DFlash2LayerWeights {
                input_layernorm: load_t(&format!("{}.input_layernorm.weight", p))?,
                post_attention_layernorm: load_t(&format!("{}.post_attention_layernorm.weight", p))?,
                attn_conv_base: load_t(&format!("{}.attention_conv.base_kernel", p))?,
                attn_conv_proj: load_t(&format!("{}.attention_conv.kernel_projection.weight", p))?,
                qkv_proj,
                q_bytes: qkv_lens[0],
                q_norm: load_t(&format!("{}.self_attn.q_norm.weight", p))?,
                k_norm: load_t(&format!("{}.self_attn.k_norm.weight", p))?,
                o_proj: load_t(&format!("{}.self_attn.o_proj.weight", p))?,
                mlp_conv_base: load_t(&format!("{}.mlp_conv.base_kernel", p))?,
                mlp_conv_proj: load_t(&format!("{}.mlp_conv.kernel_projection.weight", p))?,
                gate_up_proj,
                down_proj: load_t(&format!("{}.mlp.down_proj.weight", p))?,
            });
        }

        let b = cfg.dflash_config.block_size;
        let d = cfg.hidden_size;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let n_taps = cfg.dflash_config.target_layer_ids.len();
        let conv_proj_dim = 2 * cfg.dflash_config.conv_kernel_size * (d / cfg.dflash_config.conv_group_size);
        let num_steps = b - 1;

        let scratch = DFlash2Scratch {
            max_ctx_chunk,
            d_block_ids: DeviceBuf::alloc(dev, b * 4)?,
            d_draft_params: DeviceBuf::alloc_zeroed(dev, 4 * 4)?,
            aux_concat: DeviceBuf::alloc(dev, max_ctx_chunk * n_taps * d * 2)?,
            ctx_h: DeviceBuf::alloc(dev, max_ctx_chunk * d * 2)?,
            ctx_kv_tmp: DeviceBuf::alloc(dev, max_ctx_chunk * 2 * kv_dim * 2)?,
            ctx_k_tmp: DeviceBuf::alloc(dev, max_ctx_chunk * kv_dim * 2)?,
            ctx_v_tmp: DeviceBuf::alloc(dev, max_ctx_chunk * kv_dim * 2)?,
            h_a: DeviceBuf::alloc(dev, b * d * 2)?,
            h_b: DeviceBuf::alloc(dev, b * d * 2)?,
            conv_coeffs: DeviceBuf::alloc(dev, b * conv_proj_dim * 2)?,
            conv_out: DeviceBuf::alloc(dev, b * d * 2)?,
            qkv_blk: DeviceBuf::alloc(dev, b * (cfg.num_attention_heads * cfg.head_dim + 2 * kv_dim) * 2)?,
            q_blk: DeviceBuf::alloc(dev, b * cfg.num_attention_heads * cfg.head_dim * 2)?,
            k_blk: DeviceBuf::alloc(dev, b * kv_dim * 2)?,
            v_blk: DeviceBuf::alloc(dev, b * kv_dim * 2)?,
            attn_out: DeviceBuf::alloc(dev, b * d * 2)?,
            mlp_gate_up: DeviceBuf::alloc(dev, b * 2 * cfg.intermediate_size * 2)?,
            mlp_inter: DeviceBuf::alloc(dev, b * cfg.intermediate_size * 2)?,
            draft_logits: DeviceBuf::alloc(dev, num_steps * cfg.vocab_size * 4)?,
            h_sel: DeviceBuf::alloc(dev, num_steps * cfg.dflash_config.selector_rank * 2)?,
            cand_ids: DeviceBuf::alloc(dev, num_steps * cfg.dflash_config.selector_top_k * 4)?,
            cand_logits: DeviceBuf::alloc(dev, num_steps * cfg.dflash_config.selector_top_k * 4)?,
            out_ids: DeviceBuf::alloc(dev, num_steps * 4)?,
        };

        // Exact match to vLLM eagle3_utils.py: layer_ids = [i + 1 for i in target_layer_ids], tapped when idx + 1 in layer_ids
        // => 0-based post-layer indices are [5, 14, 24, 33, 42]!
        let tap_layers_0based: Vec<usize> = cfg.dflash_config.target_layer_ids.clone();
        eprintln!(
            "[dflash2] Loaded DFlash2 drafter on GPU {} ({} layers, hidden {}, block_size={}, tap_layers_0based={:?}, rope_theta={})",
            dev, cfg.num_hidden_layers, cfg.hidden_size, b, tap_layers_0based, cfg.rope_theta
        );

        Ok(Self {
            dev,
            cfg,
            tap_layers_0based,
            embed_tokens,
            fc,
            hidden_norm,
            norm,
            pred_codebook,
            succ_codebook,
            sel_hidden_proj,
            layers,
            scratch,
        })
    }

    /// Pack 5 contiguous tap buffers (`aux_tap_bufs[0..5]`, each `[S, 4096]`) for `n_new` accepted tokens
    /// into `aux_concat [n_new, 20480]` and ingest into DFlash2's 5-layer context KV cache!
    pub fn pack_and_ingest_context_kv(
        &self,
        stream: &CudaStream,
        cublas: &CublasHandle,
        cache: &mut DFlash2Cache,
        n_new: usize,
    ) -> Result<(), String> {
        if n_new == 0 {
            return Ok(());
        }
        stream.activate()?;
        let n_i = n_new as i32;
        let d_i = self.cfg.hidden_size as i32;
        let fc_in = (self.tap_layers_0based.len() * self.cfg.hidden_size) as i32;
        let kv_dim = self.cfg.num_key_value_heads * self.cfg.head_dim;
        let kv_i = kv_dim as i32;
        let start_pos = cache.ctx_len as i32;
        let ring_cap = cache.ring_cap;

        // 0. Vectorized GPU pack of 5 tap buffers -> aux_concat [n_new, 5*4096]
        check(
            unsafe {
                breadgin_kernels::breadgin_dflash2_pack_aux5(
                    cache.aux_tap_bufs[0].as_ptr(),
                    cache.aux_tap_bufs[1].as_ptr(),
                    cache.aux_tap_bufs[2].as_ptr(),
                    cache.aux_tap_bufs[3].as_ptr(),
                    cache.aux_tap_bufs[4].as_ptr(),
                    self.scratch.aux_concat.as_mut_ptr(),
                    n_i,
                    d_i,
                )
            },
            "dflash2_pack_aux5",
        )?;

        // 1. fc(aux_concat) -> hidden_norm -> ctx_h [n_new, 4096]
        check(
            unsafe {
                breadgin_kernels::breadgin_linear_bf16(
                    cublas.raw,
                    self.scratch.aux_concat.as_ptr(),
                    self.fc.as_ptr(),
                    self.scratch.ctx_h.as_mut_ptr(),
                    n_i,
                    d_i,
                    fc_in,
                )
            },
            "dflash2_fc",
        )?;
        check(
            unsafe {
                breadgin_kernels::breadgin_rmsnorm_bf16(
                    self.scratch.ctx_h.as_ptr(),
                    self.hidden_norm.as_ptr(),
                    self.scratch.ctx_h.as_mut_ptr(),
                    n_i,
                    d_i,
                    self.cfg.rms_norm_eps,
                )
            },
            "dflash2_hidden_norm",
        )?;

        // 2. Project K & V + fused K-RMSNorm + NeoX RoPE + ring-buffer store in 2 launches/layer (instead of 5)!
        let keep_off = n_new.saturating_sub(ring_cap);
        let keep_n = n_new - keep_off;
        let kv_row_bytes = 2 * kv_dim * 2;
        for (li, lw) in self.layers.iter().enumerate() {
            let kv_w_ptr = unsafe { (lw.qkv_proj.as_ptr() as *const u8).add(lw.q_bytes) as *const c_void };
            check(
                unsafe {
                    breadgin_kernels::breadgin_linear_bf16(
                        cublas.raw,
                        self.scratch.ctx_h.as_ptr(),
                        kv_w_ptr,
                        self.scratch.ctx_kv_tmp.as_mut_ptr(),
                        n_i,
                        2 * kv_i,
                        d_i,
                    )
                },
                "dflash2_ctx_kv",
            )?;
            let kv_src = unsafe {
                (self.scratch.ctx_kv_tmp.as_ptr() as *const u8).add(keep_off * kv_row_bytes) as *const c_void
            };
            check(
                unsafe {
                    breadgin_kernels::breadgin_dflash2_ctx_kv_rope_ring_store(
                        kv_src,
                        lw.k_norm.as_ptr(),
                        cache.k_ctx[li].as_mut_ptr(),
                        cache.v_ctx[li].as_mut_ptr(),
                        keep_n as i32,
                        start_pos + keep_off as i32,
                        ring_cap as i32,
                        self.cfg.num_key_value_heads as i32,
                        self.cfg.head_dim as i32,
                        self.cfg.rms_norm_eps,
                        self.cfg.rope_theta,
                    )
                },
                "dflash2_ctx_kv_rope_ring",
            )?;
        }
        cache.ctx_len += n_new;
        Ok(())
    }

    /// Internal graph-captureable body of `draft_block` (all dynamic scalars read from `d_draft_params`).
    fn run_draft_graph_body(
        &self,
        cublas: &CublasHandle,
        lm_head: &DeviceBuf,
        cache: &DFlash2Cache,
    ) -> Result<(), String> {
        let b = self.cfg.dflash_config.block_size; // 8
        let num_steps = b - 1; // 7
        let b_i = b as i32;
        let d_i = self.cfg.hidden_size as i32;
        let inter_i = self.cfg.intermediate_size as i32;
        let q_i = (self.cfg.num_attention_heads * self.cfg.head_dim) as i32;
        let kv_i = (self.cfg.num_key_value_heads * self.cfg.head_dim) as i32;
        let gs = self.cfg.dflash_config.conv_group_size as i32;
        let taps = self.cfg.dflash_config.conv_kernel_size as i32;
        let conv_proj_dim = (2 * self.cfg.dflash_config.conv_kernel_size * (self.cfg.hidden_size / self.cfg.dflash_config.conv_group_size)) as i32;
        let d_params = self.scratch.d_draft_params.as_i32_ptr();
        let d_anchor = unsafe { d_params.add(3) };

        check(
            unsafe {
                breadgin_kernels::breadgin_embedding_bf16(
                    self.embed_tokens.as_ptr(),
                    self.scratch.d_block_ids.as_i32_ptr(),
                    self.scratch.h_a.as_mut_ptr(),
                    b_i,
                    d_i,
                )
            },
            "dflash2_embed",
        )?;

        let qkv_i = q_i + 2 * kv_i;
        let n_layers = self.layers.len();
        check(unsafe { breadgin_kernels::breadgin_rmsnorm_bf16(self.scratch.h_a.as_ptr(), self.layers[0].input_layernorm.as_ptr(), self.scratch.h_b.as_mut_ptr(), b_i, d_i, self.cfg.rms_norm_eps) }, "df_in_ln0")?;
        for (li, lw) in self.layers.iter().enumerate() {
            check(unsafe { breadgin_kernels::breadgin_linear_bf16(cublas.raw, self.scratch.h_b.as_ptr(), lw.attn_conv_proj.as_ptr(), self.scratch.conv_coeffs.as_mut_ptr(), b_i, conv_proj_dim, d_i) }, "df_aconv_p")?;
            check(unsafe { breadgin_kernels::breadgin_dflash2_grouped_conv(self.scratch.h_b.as_ptr(), self.scratch.conv_coeffs.as_ptr(), lw.attn_conv_base.as_ptr(), self.scratch.conv_out.as_mut_ptr(), b_i, d_i, gs, taps, 0) }, "df_aconv_0")?;

            check(unsafe { breadgin_kernels::breadgin_linear_bf16(cublas.raw, self.scratch.conv_out.as_ptr(), lw.qkv_proj.as_ptr(), self.scratch.qkv_blk.as_mut_ptr(), b_i, qkv_i, d_i) }, "df_qkv")?;
            check(unsafe {
                breadgin_kernels::breadgin_dflash2_split_qkv_rope_d_bf16(
                    self.scratch.qkv_blk.as_ptr(), lw.q_norm.as_ptr(), lw.k_norm.as_ptr(), d_params,
                    self.scratch.q_blk.as_mut_ptr(), self.scratch.k_blk.as_mut_ptr(), self.scratch.v_blk.as_mut_ptr(),
                    b_i, self.cfg.num_attention_heads as i32, self.cfg.num_key_value_heads as i32, self.cfg.head_dim as i32,
                    self.cfg.rms_norm_eps, self.cfg.rope_theta,
                )
            }, "df_qkv_rope")?;
            check(
                unsafe {
                    breadgin_kernels::breadgin_dflash2_gqa_attn_d_bf16(
                        self.scratch.q_blk.as_ptr(),
                        cache.k_ctx[li].as_ptr(),
                        cache.v_ctx[li].as_ptr(),
                        self.scratch.k_blk.as_ptr(),
                        self.scratch.v_blk.as_ptr(),
                        self.scratch.attn_out.as_mut_ptr(),
                        b_i,
                        d_params,
                        self.cfg.num_attention_heads as i32,
                        self.cfg.num_key_value_heads as i32,
                        self.cfg.head_dim as i32,
                    )
                },
                "df_gqa",
            )?;
            // Write o_proj into conv_out so conv_add_rmsnorm reads conv_out (non-aliasing!) and outputs normed h_b!
            check(unsafe { breadgin_kernels::breadgin_linear_bf16(cublas.raw, self.scratch.attn_out.as_ptr(), lw.o_proj.as_ptr(), self.scratch.conv_out.as_mut_ptr(), b_i, d_i, q_i) }, "df_o")?;
            check(unsafe {
                breadgin_kernels::breadgin_dflash2_conv_add_rmsnorm(
                    self.scratch.conv_out.as_ptr(), self.scratch.conv_coeffs.as_ptr(), lw.attn_conv_base.as_ptr(),
                    self.scratch.h_a.as_mut_ptr(), lw.post_attention_layernorm.as_ptr(), self.scratch.h_b.as_mut_ptr(),
                    b_i, d_i, gs, taps, self.cfg.rms_norm_eps,
                )
            }, "df_aconv1_add_ln")?;

            check(unsafe { breadgin_kernels::breadgin_linear_bf16(cublas.raw, self.scratch.h_b.as_ptr(), lw.mlp_conv_proj.as_ptr(), self.scratch.conv_coeffs.as_mut_ptr(), b_i, conv_proj_dim, d_i) }, "df_mconv_p")?;
            check(unsafe { breadgin_kernels::breadgin_dflash2_grouped_conv(self.scratch.h_b.as_ptr(), self.scratch.conv_coeffs.as_ptr(), lw.mlp_conv_base.as_ptr(), self.scratch.conv_out.as_mut_ptr(), b_i, d_i, gs, taps, 0) }, "df_mconv_0")?;
            check(unsafe { breadgin_kernels::breadgin_linear_bf16(cublas.raw, self.scratch.conv_out.as_ptr(), lw.gate_up_proj.as_ptr(), self.scratch.mlp_gate_up.as_mut_ptr(), b_i, 2 * inter_i, d_i) }, "df_mgu")?;
            check(unsafe { breadgin_kernels::breadgin_clamped_swiglu_fused_bf16(self.scratch.mlp_gate_up.as_ptr(), self.scratch.mlp_inter.as_mut_ptr(), b_i, inter_i, 0.0) }, "df_mswiglu")?;
            check(unsafe { breadgin_kernels::breadgin_linear_bf16(cublas.raw, self.scratch.mlp_inter.as_ptr(), lw.down_proj.as_ptr(), self.scratch.conv_out.as_mut_ptr(), b_i, d_i, inter_i) }, "df_md")?;
            let next_norm_ptr = if li + 1 < n_layers {
                self.layers[li + 1].input_layernorm.as_ptr()
            } else {
                self.norm.as_ptr()
            };
            check(unsafe {
                breadgin_kernels::breadgin_dflash2_conv_add_rmsnorm(
                    self.scratch.conv_out.as_ptr(), self.scratch.conv_coeffs.as_ptr(), lw.mlp_conv_base.as_ptr(),
                    self.scratch.h_a.as_mut_ptr(), next_norm_ptr, self.scratch.h_b.as_mut_ptr(),
                    b_i, d_i, gs, taps, self.cfg.rms_norm_eps,
                )
            }, "df_mconv1_add_ln")?;
        }

        let masked_h_ptr = unsafe { (self.scratch.h_b.as_ptr() as *const u8).add(self.cfg.hidden_size * 2) as *const c_void };

        check(
            unsafe {
                breadgin_kernels::breadgin_linear_bf16_to_f32(
                    cublas.raw,
                    masked_h_ptr,
                    lm_head.as_ptr(),
                    self.scratch.draft_logits.as_f32_mut_ptr(),
                    num_steps as i32,
                    self.cfg.vocab_size as i32,
                    d_i,
                )
            },
            "df_lm_head",
        )?;
        check(
            unsafe {
                breadgin_kernels::breadgin_linear_bf16(
                    cublas.raw,
                    masked_h_ptr,
                    self.sel_hidden_proj.as_ptr(),
                    self.scratch.h_sel.as_mut_ptr(),
                    num_steps as i32,
                    self.cfg.dflash_config.selector_rank as i32,
                    d_i,
                )
            },
            "df_sel_proj",
        )?;
        check(
            unsafe {
                breadgin_kernels::breadgin_dflash2_select_tokens_d(
                    self.scratch.draft_logits.as_f32_ptr(),
                    self.scratch.h_sel.as_ptr(),
                    self.pred_codebook.as_ptr(),
                    self.succ_codebook.as_ptr(),
                    d_anchor,
                    num_steps as i32,
                    self.cfg.vocab_size as i32,
                    self.cfg.dflash_config.selector_rank as i32,
                    self.cfg.dflash_config.selector_top_k as i32,
                    self.scratch.cand_ids.as_i32_mut_ptr(),
                    self.scratch.cand_logits.as_f32_mut_ptr(),
                    self.scratch.out_ids.as_i32_mut_ptr(),
                )
            },
            "df_select_tokens_d",
        )?;
        Ok(())
    }

    /// Draft `K = block_size - 1` (7) speculative tokens in ONE CUDA-Graph launch on GPU 3!
    pub fn draft_block(
        &self,
        stream: &CudaStream,
        cublas: &CublasHandle,
        lm_head: &DeviceBuf,
        cache: &mut DFlash2Cache,
        anchor_token_id: i32,
    ) -> Result<Vec<i32>, String> {
        stream.activate()?;
        let b = self.cfg.dflash_config.block_size; // 8
        let num_steps = b - 1; // 7
        let block_start_pos = cache.ctx_len as i32;
        let win = self.cfg.sliding_window;
        let (ctx_start, ctx_len) = if cache.ctx_len > win {
            ((cache.ctx_len - win) as i32, win as i32)
        } else {
            (0i32, cache.ctx_len as i32)
        };

        // Upload 32-byte block IDs and 16-byte dynamic params by-value on GPU 3 stream (ZERO pageable H2D sync!)
        let mask_id = self.cfg.dflash_config.mask_token_id;
        check(
            unsafe {
                breadgin_kernels::breadgin_write_i32_8(
                    self.scratch.d_block_ids.as_i32_mut_ptr(),
                    b as i32,
                    anchor_token_id, mask_id, mask_id, mask_id, mask_id, mask_id, mask_id, mask_id,
                )
            },
            "df_write_block_ids",
        )?;
        check(
            unsafe {
                breadgin_kernels::breadgin_write_i32_4(
                    self.scratch.d_draft_params.as_i32_mut_ptr(),
                    block_start_pos, ctx_start, ctx_len, anchor_token_id,
                )
            },
            "df_write_params",
        )?;

        // Capture CUDA Graph on first draft step (after 1 eager warmup so cuBLAS workspaces are allocated!)
        if cache.draft_graph.is_none() {
            self.run_draft_graph_body(cublas, lm_head, cache)?;
            stream.sync()?;
            let graph = capture_graph(stream, || self.run_draft_graph_body(cublas, lm_head, cache))?;
            cache.draft_graph = Some(graph);
        } else {
            cache.draft_graph.as_ref().unwrap().launch(stream)?;
        }

        let mut draft_ids = vec![0i32; num_steps];
        let out_bytes = unsafe { std::slice::from_raw_parts_mut(draft_ids.as_mut_ptr() as *mut u8, num_steps * 4) };
        self.scratch.out_ids.copy_to_host_async(out_bytes)?;
        stream.sync()?;
        Ok(draft_ids)
    }
}
