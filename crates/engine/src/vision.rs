//! Native SM80 Vision Encoder (`glm5_next_vision`) + Pure-Rust Image Preprocessor for GLM-5.3-Flash.
//!
//! Matches `Glm5NextImageProcessorPil` and `Glm5NextVisionModel` in HuggingFace `transformers`:
//! - Smart dynamic aspect-ratio resize + zero-pad + CLIP normalize + block-major patchify (`14x14`, `2x2` spatial merge)
//! - 24-layer BF16 ViT on GPU 0 (~1.05 GiB weights) with per-head Q/K RMSNorm, axial 2D RoPE (`theta=10000`),
//!   native `sm_80` Tensor Core FlashAttention-2 (`D=64`, bidirectional), clamped SwiGLU (`limit=10`),
//!   `2x2` Conv2d downsample, and GELU + SwiGLU patch merger -> `[num_image_tokens, 4096]` BF16 embeddings!

use crate::config::VisionConfig;
use crate::safetensors::ModelShards;
use base64::Engine as _;
use breadgin_kernels::{check, set_device, CublasHandle, CudaStream, DeviceBuf};
use image::imageops::FilterType;
use std::ffi::c_void;
use std::fs;
use std::path::Path;
use std::process::Command;

const CLIP_MEAN: [f32; 3] = [0.48145466, 0.4578275, 0.40821073];
const CLIP_STD: [f32; 3] = [0.26862954, 0.26130258, 0.27577711];

#[inline]
fn f32_to_bf16_u16(x: f32) -> u16 {
    let bits = x.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x7fffu32 + lsb;
    ((bits.wrapping_add(rounding_bias)) >> 16) as u16
}

/// Prepared single image ready for `VisionEncoder::encode_image` on GPU 0.
#[derive(Clone)]
pub struct PreparedImage {
    /// Flat BF16 patch tensor `[num_patches, 3 * 2 * 14 * 14 = 1176]` in block-major `(bh, bw, mh, mw)` order.
    pub patches_bf16: Vec<u8>,
    /// Flat `[num_patches, 2]` i32 `(h_pos, w_pos)` axial 2D RoPE coordinates.
    pub pos_hw: Vec<i32>,
    pub grid_h: usize,
    pub grid_w: usize,
    pub num_patches: usize,
    pub num_tokens: usize,
}

/// Exact port of `transformers.models.glm5_next.image_processing_pil_glm5_next.smart_resize`.
pub fn smart_resize(
    num_frames: usize,
    height: usize,
    width: usize,
    temporal_factor: usize,
    factor: usize,
    min_pixels: usize,
    max_pixels: usize,
) -> Result<(usize, usize), String> {
    if height == 0 || width == 0 {
        return Err("image has zero dimension".to_string());
    }
    let pixels_per_token = temporal_factor * factor * factor;
    let min_p = min_pixels * pixels_per_token;
    let max_p = max_pixels * pixels_per_token;

    let align = |v: usize, f: usize| -> usize { v.div_ceil(f) * f };

    let aligned_frames = temporal_factor.max(
        ((num_frames as f64 / temporal_factor as f64).round() as usize) * temporal_factor,
    );
    let mut aligned_h = align(height, factor);
    let mut aligned_w = align(width, factor);
    let mut aligned_budget = aligned_frames * aligned_h * aligned_w;

    if aligned_budget < min_p {
        let scale = (min_p as f64 / (num_frames * height * width) as f64).sqrt();
        aligned_h = align(((height as f64 * scale).ceil() as usize).max(1), factor);
        aligned_w = align(((width as f64 * scale).ceil() as usize).max(1), factor);
        aligned_budget = aligned_frames * aligned_h * aligned_w;
    }

    if aligned_budget > max_p {
        let minimum_pixels = aligned_frames * factor * factor;
        if max_p < minimum_pixels {
            return Err(format!("max_pixels={} too small for one aligned patch", max_p));
        }
        let mut low = 1usize;
        let mut high = height;
        let mut best_h = factor;
        let mut best_w = factor;
        while low <= high {
            let content_h = (low + high) / 2;
            let content_w = ((width as f64 * content_h as f64 / height as f64).floor() as usize).max(1);
            let cand_h = align(content_h, factor);
            let cand_w = align(content_w, factor);
            if aligned_frames * cand_h * cand_w <= max_p {
                best_h = cand_h;
                best_w = cand_w;
                low = content_h + 1;
            } else {
                if content_h == 0 {
                    break;
                }
                high = content_h - 1;
            }
        }
        aligned_h = best_h;
        aligned_w = best_w;
    }

    Ok((aligned_h, aligned_w))
}

/// Load raw image bytes from `data:image/...;base64,...`, local path (`file://...` or `/...`), `http(s)://`, or raw base64.
pub fn load_image_source(url: &str) -> Result<Vec<u8>, String> {
    let trimmed = url.trim();
    if let Some(rest) = trimmed.strip_prefix("data:") {
        let comma = rest
            .find(',')
            .ok_or_else(|| "invalid data URI: missing comma".to_string())?;
        let header = &rest[..comma];
        let payload = &rest[comma + 1..];
        if !header.contains(";base64") {
            return Err("only base64 data URIs are supported for images".to_string());
        }
        let clean: String = payload.chars().filter(|c| !c.is_whitespace()).collect();
        base64::engine::general_purpose::STANDARD
            .decode(&clean)
            .map_err(|e| format!("base64 decode image failed: {}", e))
    } else if let Some(path) = trimmed.strip_prefix("file://") {
        fs::read(path).map_err(|e| format!("read image '{}': {}", path, e))
    } else if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
        let out = Command::new("curl")
            .args(["-fsSL", "--max-time", "15", trimmed])
            .output()
            .map_err(|e| format!("failed to fetch image URL via curl: {}", e))?;
        if !out.status.success() {
            return Err(format!(
                "failed to fetch image URL (exit {:?}): {}",
                out.status.code(),
                String::from_utf8_lossy(&out.stderr).trim()
            ));
        }
        Ok(out.stdout)
    } else if Path::new(trimmed).is_file() {
        fs::read(trimmed).map_err(|e| format!("read image '{}': {}", trimmed, e))
    } else {
        // Fallback: try raw base64 payload
        let clean: String = trimmed.chars().filter(|c| !c.is_whitespace()).collect();
        base64::engine::general_purpose::STANDARD
            .decode(&clean)
            .map_err(|e| format!("invalid image source (not data URI, file, URL, or base64): {}", e))
    }
}

/// Decode, smart-resize, pad, normalize, and patchify an image into GLM-5.3-Flash ViT input format.
pub fn prepare_image_bytes(raw_bytes: &[u8], cfg: &VisionConfig) -> Result<PreparedImage, String> {
    let dyn_img = image::load_from_memory(raw_bytes)
        .map_err(|e| format!("failed to decode image: {}", e))?;
    let rgb = dyn_img.to_rgb8();
    let (w, h) = (rgb.width() as usize, rgb.height() as usize);

    let patch_size = cfg.patch_size;
    let merge_size = cfg.spatial_merge_size;
    let t_patch = cfg.temporal_patch_size;
    let factor = patch_size * merge_size;
    let min_tokens = 16usize;
    let max_tokens = 8000usize;

    let (target_h, target_w) = smart_resize(t_patch, h, w, t_patch, factor, min_tokens, max_tokens)?;
    let pixels_per_token = t_patch * factor * factor;
    let mut scale = (target_h as f64 / h as f64).min(target_w as f64 / w as f64);
    if t_patch * h * w >= pixels_per_token * min_tokens {
        scale = scale.min(1.0);
    }
    let content_h = ((h as f64 * scale).floor() as usize).clamp(1, target_h);
    let content_w = ((w as f64 * scale).floor() as usize).clamp(1, target_w);

    let resized = if (content_h, content_w) != (h, w) {
        image::imageops::resize(&rgb, content_w as u32, content_h as u32, FilterType::CatmullRom)
    } else {
        rgb
    };

    // Build zero-padded, rescaled, CLIP-normalized [3, target_h, target_w] f32 tensor
    let hw = target_h * target_w;
    let mut canvas = vec![0.0f32; 3 * hw];
    for c in 0..3 {
        let pad_val = (0.0f32 - CLIP_MEAN[c]) / CLIP_STD[c];
        canvas[c * hw..(c + 1) * hw].fill(pad_val);
    }
    for y in 0..content_h {
        for x in 0..content_w {
            let px = resized.get_pixel(x as u32, y as u32).0;
            let idx = y * target_w + x;
            for c in 0..3 {
                canvas[c * hw + idx] = (px[c] as f32 / 255.0 - CLIP_MEAN[c]) / CLIP_STD[c];
            }
        }
    }

    let grid_h = target_h / patch_size;
    let grid_w = target_w / patch_size;
    let num_patches = grid_h * grid_w;
    let num_tokens = num_patches / (merge_size * merge_size);
    let patch_dim = cfg.in_channels * t_patch * patch_size * patch_size;

    let mut patches_bf16 = Vec::with_capacity(num_patches * patch_dim * 2);
    let mut pos_hw = Vec::with_capacity(num_patches * 2);

    for bh in 0..(grid_h / merge_size) {
        for bw in 0..(grid_w / merge_size) {
            for mh in 0..merge_size {
                for mw in 0..merge_size {
                    let ph_idx = bh * merge_size + mh;
                    let pw_idx = bw * merge_size + mw;
                    pos_hw.push(ph_idx as i32);
                    pos_hw.push(pw_idx as i32);

                    let y0 = ph_idx * patch_size;
                    let x0 = pw_idx * patch_size;
                    for c in 0..cfg.in_channels {
                        let c_off = c * hw;
                        for _t in 0..t_patch {
                            for dy in 0..patch_size {
                                let row_off = c_off + (y0 + dy) * target_w + x0;
                                for dx in 0..patch_size {
                                    let b16 = f32_to_bf16_u16(canvas[row_off + dx]);
                                    patches_bf16.extend_from_slice(&b16.to_le_bytes());
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    Ok(PreparedImage {
        patches_bf16,
        pos_hw,
        grid_h,
        grid_w,
        num_patches,
        num_tokens,
    })
}

pub struct VisionBlockWeights {
    pub norm1: DeviceBuf,        // [1024] BF16
    pub norm2: DeviceBuf,        // [1024] BF16
    pub qkv_w: DeviceBuf,        // [3072, 1024] BF16
    pub qkv_b: DeviceBuf,        // [3072] BF16
    pub q_norm: DeviceBuf,       // [64] BF16
    pub k_norm: DeviceBuf,       // [64] BF16
    pub proj_w: DeviceBuf,       // [1024, 1024] BF16
    pub proj_b: DeviceBuf,       // [1024] BF16
    pub gate_w: DeviceBuf,       // [4096, 1024] BF16
    pub gate_b: DeviceBuf,       // [4096] BF16
    pub up_w: DeviceBuf,         // [4096, 1024] BF16
    pub up_b: DeviceBuf,         // [4096] BF16
    pub down_w: DeviceBuf,       // [1024, 4096] BF16
    pub down_b: DeviceBuf,       // [1024] BF16
}

pub struct VisionEncoder {
    pub dev: i32,
    pub cfg: VisionConfig,
    pub patch_embed_w: DeviceBuf,      // [1024, 1176] BF16
    pub patch_embed_b: DeviceBuf,      // [1024] BF16
    pub blocks: Vec<VisionBlockWeights>,
    pub post_layernorm: DeviceBuf,     // [1024] BF16
    /// Permuted from `[4096, 1024, 2, 2]` -> `[4096, 2, 2, 1024]` (`[4096, 4096]`) for zero-copy GEMM!
    pub downsample_w: DeviceBuf,
    pub downsample_b: DeviceBuf,       // [4096] BF16
    pub merger_proj_w: DeviceBuf,      // [4096, 4096] BF16
    pub merger_norm_w: DeviceBuf,      // [4096] BF16
    pub merger_norm_b: DeviceBuf,      // [4096] BF16
    pub merger_gate_w: DeviceBuf,      // [10240, 4096] BF16
    pub merger_up_w: DeviceBuf,        // [10240, 4096] BF16
    pub merger_down_w: DeviceBuf,      // [4096, 10240] BF16
}

impl VisionEncoder {
    pub fn load(model_dir: &Path, cfg: &VisionConfig, dev: i32) -> Result<Self, String> {
        let shards = ModelShards::open_for_vision(model_dir)?;
        Self::load_from_shards(&shards, cfg, dev)
    }

    pub fn load_from_shards(shards: &ModelShards, cfg: &VisionConfig, dev: i32) -> Result<Self, String> {
        set_device(dev)?;
        let load_t = |name: &str| -> Result<DeviceBuf, String> {
            let (bytes, _) = shards.get_bytes(name)?;
            DeviceBuf::from_bytes(dev, bytes)
        };

        let patch_embed_w = load_t("model.visual.patch_embed.proj.weight")?;
        let patch_embed_b = load_t("model.visual.patch_embed.proj.bias")?;
        let post_layernorm = load_t("model.visual.post_layernorm.weight")?;

        // Permute downsample.weight [out_d=4096, in_d=1024, mh=2, mw=2] -> [4096, mh=2, mw=2, 1024]
        let (ds_raw, ds_meta) = shards.get_bytes("model.visual.downsample.weight")?;
        let out_d = cfg.out_hidden_size;
        let in_d = cfg.hidden_size;
        let ms = cfg.spatial_merge_size;
        if ds_meta.shape != [out_d, in_d, ms, ms] {
            return Err(format!(
                "unexpected downsample.weight shape {:?}, expected [{},{},{},{}]",
                ds_meta.shape, out_d, in_d, ms, ms
            ));
        }
        let mut ds_perm = vec![0u8; ds_raw.len()];
        let row_in_elems = in_d * ms * ms;
        for o in 0..out_d {
            let src_o = o * row_in_elems;
            let dst_o = o * row_in_elems;
            for c in 0..in_d {
                for mh in 0..ms {
                    for mw in 0..ms {
                        let s_idx = (src_o + (c * ms + mh) * ms + mw) * 2;
                        let d_idx = (dst_o + (mh * ms + mw) * in_d + c) * 2;
                        ds_perm[d_idx] = ds_raw[s_idx];
                        ds_perm[d_idx + 1] = ds_raw[s_idx + 1];
                    }
                }
            }
        }
        let downsample_w = DeviceBuf::from_bytes(dev, &ds_perm)?;
        let downsample_b = load_t("model.visual.downsample.bias")?;

        let merger_proj_w = load_t("model.visual.merger.proj.weight")?;
        let merger_norm_w = load_t("model.visual.merger.post_projection_norm.weight")?;
        let merger_norm_b = load_t("model.visual.merger.post_projection_norm.bias")?;
        let merger_gate_w = load_t("model.visual.merger.gate_proj.weight")?;
        let merger_up_w = load_t("model.visual.merger.up_proj.weight")?;
        let merger_down_w = load_t("model.visual.merger.down_proj.weight")?;

        let mut blocks = Vec::with_capacity(cfg.depth);
        for i in 0..cfg.depth {
            let p = format!("model.visual.blocks.{}", i);
            blocks.push(VisionBlockWeights {
                norm1: load_t(&format!("{}.norm1.weight", p))?,
                norm2: load_t(&format!("{}.norm2.weight", p))?,
                qkv_w: load_t(&format!("{}.attn.qkv.weight", p))?,
                qkv_b: load_t(&format!("{}.attn.qkv.bias", p))?,
                q_norm: load_t(&format!("{}.attn.q_norm.weight", p))?,
                k_norm: load_t(&format!("{}.attn.k_norm.weight", p))?,
                proj_w: load_t(&format!("{}.attn.proj.weight", p))?,
                proj_b: load_t(&format!("{}.attn.proj.bias", p))?,
                gate_w: load_t(&format!("{}.mlp.gate_proj.weight", p))?,
                gate_b: load_t(&format!("{}.mlp.gate_proj.bias", p))?,
                up_w: load_t(&format!("{}.mlp.up_proj.weight", p))?,
                up_b: load_t(&format!("{}.mlp.up_proj.bias", p))?,
                down_w: load_t(&format!("{}.mlp.down_proj.weight", p))?,
                down_b: load_t(&format!("{}.mlp.down_proj.bias", p))?,
            });
        }

        eprintln!(
            "[vision] Loaded GLM-5.3-Flash VisionEncoder on GPU {} ({} layers, hidden={}, heads={}, out_hidden={})",
            dev, cfg.depth, cfg.hidden_size, cfg.num_heads, cfg.out_hidden_size
        );

        Ok(Self {
            dev,
            cfg: cfg.clone(),
            patch_embed_w,
            patch_embed_b,
            blocks,
            post_layernorm,
            downsample_w,
            downsample_b,
            merger_proj_w,
            merger_norm_w,
            merger_norm_b,
            merger_gate_w,
            merger_up_w,
            merger_down_w,
        })
    }

    /// Encode a single prepared image on GPU `self.dev` -> `DeviceBuf` of shape `[img.num_tokens, 4096]` BF16.
    pub fn encode_image(
        &self,
        stream: &CudaStream,
        cublas: &CublasHandle,
        img: &PreparedImage,
    ) -> Result<DeviceBuf, String> {
        stream.activate()?;
        let n = img.num_patches;
        let n_tok = img.num_tokens;
        let n_i = n as i32;
        let nt_i = n_tok as i32;
        let d = self.cfg.hidden_size;
        let d_i = d as i32;
        let inter = self.cfg.intermediate_size;
        let inter_i = inter as i32;
        let h_i = self.cfg.num_heads as i32;
        let hd_i = (d / self.cfg.num_heads) as i32;
        let out_d = self.cfg.out_hidden_size;
        let out_d_i = out_d as i32;
        let proj_inter = self.cfg.projection_intermediate_size;
        let proj_inter_i = proj_inter as i32;
        let patch_dim = self.cfg.in_channels * self.cfg.temporal_patch_size * self.cfg.patch_size * self.cfg.patch_size;
        let eps = self.cfg.rms_norm_eps;
        let limit = self.cfg.swiglu_limit;
        let scale = 1.0f32 / (hd_i as f32).sqrt();

        // Upload patches & 2D axial position IDs
        let d_patches = DeviceBuf::alloc(self.dev, img.patches_bf16.len())?;
        d_patches.copy_from_host_async(&img.patches_bf16)?;
        let d_pos = DeviceBuf::alloc(self.dev, img.pos_hw.len() * 4)?;
        let pos_bytes = unsafe { std::slice::from_raw_parts(img.pos_hw.as_ptr() as *const u8, img.pos_hw.len() * 4) };
        d_pos.copy_from_host_async(pos_bytes)?;

        // Dynamic scratch buffers for this image
        let d_x = DeviceBuf::alloc(self.dev, n * d * 2)?;
        let d_norm = DeviceBuf::alloc(self.dev, n * d * 2)?;
        let d_qkv = DeviceBuf::alloc(self.dev, n * 3 * d * 2)?;
        let d_q = DeviceBuf::alloc(self.dev, n * d * 2)?;
        let d_k = DeviceBuf::alloc(self.dev, n * d * 2)?;
        let d_v = DeviceBuf::alloc(self.dev, n * d * 2)?;
        let d_attn_out = DeviceBuf::alloc(self.dev, n * d * 2)?;
        let d_proj_out = DeviceBuf::alloc(self.dev, n * d * 2)?;
        let d_gate = DeviceBuf::alloc(self.dev, n * inter * 2)?;
        let d_up = DeviceBuf::alloc(self.dev, n * inter * 2)?;

        // 1. Patch embedding: [N, 1176] @ [1024, 1176]^T + bias
        check(unsafe { breadgin_kernels::breadgin_linear_bf16(cublas.raw, d_patches.as_ptr(), self.patch_embed_w.as_ptr(), d_x.as_mut_ptr(), n_i, d_i, patch_dim as i32) }, "vis_patch_embed")?;
        check(unsafe { breadgin_kernels::breadgin_add_bias_bf16(d_x.as_mut_ptr(), self.patch_embed_b.as_ptr(), n_i, d_i) }, "vis_patch_bias")?;

        // 2. 24 Vision Transformer blocks
        for blk in &self.blocks {
            check(unsafe { breadgin_kernels::breadgin_rmsnorm_bf16(d_x.as_ptr(), blk.norm1.as_ptr(), d_norm.as_mut_ptr(), n_i, d_i, eps) }, "vis_norm1")?;
            check(unsafe { breadgin_kernels::breadgin_linear_bf16(cublas.raw, d_norm.as_ptr(), blk.qkv_w.as_ptr(), d_qkv.as_mut_ptr(), n_i, 3 * d_i, d_i) }, "vis_qkv")?;
            check(unsafe { breadgin_kernels::breadgin_add_bias_bf16(d_qkv.as_mut_ptr(), blk.qkv_b.as_ptr(), n_i, 3 * d_i) }, "vis_qkv_b")?;
            check(unsafe {
                breadgin_kernels::breadgin_vision_qkv_norm_rope_bf16(
                    d_qkv.as_ptr(), blk.q_norm.as_ptr(), blk.k_norm.as_ptr(), d_pos.as_i32_ptr(),
                    d_q.as_mut_ptr(), d_k.as_mut_ptr(), d_v.as_mut_ptr(),
                    n_i, h_i, hd_i, eps, 10000.0,
                )
            }, "vis_qkv_rope")?;
            check(unsafe {
                breadgin_kernels::breadgin_vision_flash_attn_d64_bf16(
                    d_q.as_ptr(), d_k.as_ptr(), d_v.as_ptr(), d_attn_out.as_mut_ptr(),
                    n_i, h_i, hd_i, scale,
                )
            }, "vis_flash_attn")?;
            check(unsafe { breadgin_kernels::breadgin_linear_bf16(cublas.raw, d_attn_out.as_ptr(), blk.proj_w.as_ptr(), d_proj_out.as_mut_ptr(), n_i, d_i, d_i) }, "vis_proj")?;
            check(unsafe { breadgin_kernels::breadgin_add_bias_bf16(d_proj_out.as_mut_ptr(), blk.proj_b.as_ptr(), n_i, d_i) }, "vis_proj_b")?;
            check(unsafe { breadgin_kernels::breadgin_add_bf16(d_x.as_ptr(), d_proj_out.as_ptr(), d_x.as_mut_ptr(), n_i * d_i) }, "vis_res1")?;

            check(unsafe { breadgin_kernels::breadgin_rmsnorm_bf16(d_x.as_ptr(), blk.norm2.as_ptr(), d_norm.as_mut_ptr(), n_i, d_i, eps) }, "vis_norm2")?;
            check(unsafe { breadgin_kernels::breadgin_linear_bf16(cublas.raw, d_norm.as_ptr(), blk.gate_w.as_ptr(), d_gate.as_mut_ptr(), n_i, inter_i, d_i) }, "vis_gate")?;
            check(unsafe { breadgin_kernels::breadgin_add_bias_bf16(d_gate.as_mut_ptr(), blk.gate_b.as_ptr(), n_i, inter_i) }, "vis_gate_b")?;
            check(unsafe { breadgin_kernels::breadgin_linear_bf16(cublas.raw, d_norm.as_ptr(), blk.up_w.as_ptr(), d_up.as_mut_ptr(), n_i, inter_i, d_i) }, "vis_up")?;
            check(unsafe { breadgin_kernels::breadgin_add_bias_bf16(d_up.as_mut_ptr(), blk.up_b.as_ptr(), n_i, inter_i) }, "vis_up_b")?;
            check(unsafe { breadgin_kernels::breadgin_clamped_swiglu_bf16(d_gate.as_ptr(), d_up.as_ptr(), d_gate.as_mut_ptr(), n_i * inter_i, limit) }, "vis_swiglu")?;
            check(unsafe { breadgin_kernels::breadgin_linear_bf16(cublas.raw, d_gate.as_ptr(), blk.down_w.as_ptr(), d_proj_out.as_mut_ptr(), n_i, d_i, inter_i) }, "vis_down")?;
            check(unsafe { breadgin_kernels::breadgin_add_bias_bf16(d_proj_out.as_mut_ptr(), blk.down_b.as_ptr(), n_i, d_i) }, "vis_down_b")?;
            check(unsafe { breadgin_kernels::breadgin_add_bf16(d_x.as_ptr(), d_proj_out.as_ptr(), d_x.as_mut_ptr(), n_i * d_i) }, "vis_res2")?;
        }

        // 3. Post-LayerNorm (RMSNorm) -> 2x2 spatial downsample Conv2d (via permuted GEMM!)
        check(unsafe { breadgin_kernels::breadgin_rmsnorm_bf16(d_x.as_ptr(), self.post_layernorm.as_ptr(), d_norm.as_mut_ptr(), n_i, d_i, eps) }, "vis_post_ln")?;

        let d_ds = DeviceBuf::alloc(self.dev, n_tok * out_d * 2)?;
        let d_mproj = DeviceBuf::alloc(self.dev, n_tok * out_d * 2)?;
        let d_mgate = DeviceBuf::alloc(self.dev, n_tok * proj_inter * 2)?;
        let d_mup = DeviceBuf::alloc(self.dev, n_tok * proj_inter * 2)?;
        let d_out = DeviceBuf::alloc(self.dev, n_tok * out_d * 2)?;

        let ds_in_dim = (self.cfg.spatial_merge_size * self.cfg.spatial_merge_size * d) as i32;
        check(unsafe { breadgin_kernels::breadgin_linear_bf16(cublas.raw, d_norm.as_ptr(), self.downsample_w.as_ptr(), d_ds.as_mut_ptr(), nt_i, out_d_i, ds_in_dim) }, "vis_downsample")?;
        check(unsafe { breadgin_kernels::breadgin_add_bias_bf16(d_ds.as_mut_ptr(), self.downsample_b.as_ptr(), nt_i, out_d_i) }, "vis_downsample_b")?;

        // 4. PatchMerger: proj -> LayerNorm -> GELU -> clamped SwiGLU -> down_proj
        check(unsafe { breadgin_kernels::breadgin_linear_bf16(cublas.raw, d_ds.as_ptr(), self.merger_proj_w.as_ptr(), d_mproj.as_mut_ptr(), nt_i, out_d_i, out_d_i) }, "vis_mproj")?;
        check(unsafe { breadgin_kernels::breadgin_layernorm_bf16(d_mproj.as_ptr(), self.merger_norm_w.as_ptr(), self.merger_norm_b.as_ptr(), d_ds.as_mut_ptr(), nt_i, out_d_i, 1e-5) }, "vis_mnorm")?;
        check(unsafe { breadgin_kernels::breadgin_gelu_exact_bf16(d_ds.as_mut_ptr(), nt_i * out_d_i) }, "vis_mgelu")?;
        check(unsafe { breadgin_kernels::breadgin_linear_bf16(cublas.raw, d_ds.as_ptr(), self.merger_gate_w.as_ptr(), d_mgate.as_mut_ptr(), nt_i, proj_inter_i, out_d_i) }, "vis_mgate")?;
        check(unsafe { breadgin_kernels::breadgin_linear_bf16(cublas.raw, d_ds.as_ptr(), self.merger_up_w.as_ptr(), d_mup.as_mut_ptr(), nt_i, proj_inter_i, out_d_i) }, "vis_mup")?;
        check(unsafe { breadgin_kernels::breadgin_clamped_swiglu_bf16(d_mgate.as_ptr(), d_mup.as_ptr(), d_mgate.as_mut_ptr(), nt_i * proj_inter_i, limit) }, "vis_mswiglu")?;
        check(unsafe { breadgin_kernels::breadgin_linear_bf16(cublas.raw, d_mgate.as_ptr(), self.merger_down_w.as_ptr(), d_out.as_mut_ptr(), nt_i, out_d_i, proj_inter_i) }, "vis_mdown")?;

        // Sync before freeing temporary scratch buffers owned by this function!
        stream.sync()?;
        Ok(d_out)
    }

    /// Encode multiple images and concatenate into one contiguous GPU 0 `DeviceBuf` `[sum(num_tokens), 4096]` BF16.
    pub fn encode_images(
        &self,
        stream: &CudaStream,
        cublas: &CublasHandle,
        images: &[PreparedImage],
    ) -> Result<DeviceBuf, String> {
        if images.is_empty() {
            return Err("encode_images called with empty list".to_string());
        }
        if images.len() == 1 {
            return self.encode_image(stream, cublas, &images[0]);
        }
        let total_tokens: usize = images.iter().map(|im| im.num_tokens).sum();
        let row_bytes = self.cfg.out_hidden_size * 2;
        let out = DeviceBuf::alloc(self.dev, total_tokens * row_bytes)?;
        let mut off_bytes = 0usize;
        for im in images {
            let single = self.encode_image(stream, cublas, im)?;
            stream.activate()?;
            let dst = unsafe { (out.as_mut_ptr() as *mut u8).add(off_bytes) as *mut c_void };
            check(unsafe { breadgin_kernels::breadgin_memcpy_d2d_async(dst, single.as_ptr(), single.bytes) }, "vis_concat_d2d")?;
            stream.sync()?;
            off_bytes += single.bytes;
        }
        Ok(out)
    }
}
