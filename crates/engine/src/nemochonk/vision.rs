//! Native SM 8.0 Pixtral Vision Encoder (`vision_encoder.*`, `patch_merger`,
//! `pre_mm_projector_norm`, `vision_language_adapter`) + Pure-Rust Image Preprocessor
//! for NemoChonk-Nano-95B (`mistral_large5`).
//!
//! Matches `mistral-common` `ImageEncoder` and vLLM `pixtral.py` exactly:
//! - RGB conversion (alpha composited over white), aspect-ratio-preserving resize
//!   bounded by `max_image_size=1540` aligned to `patch_size * spatial_merge_size = 28`
//! - CLIP normalization: mean=(0.48145466, 0.4578275, 0.40821073), std=(0.26862954, 0.26130258, 0.27577711)
//! - Prompt token layout: `([IMG]*wt + [IMG_BREAK])*ht` with last `[IMG_BREAK]` replaced by `[IMG_END]`
//! - 30-layer BF16 ViT on GPU 0 (3.08 GiB): `d=2048, H=16, d_head=128, inter=6144` SwiGLU,
//!   2D interleaved complex RoPE (`theta=10000`), bidirectional MHA, `pre_mm_projector_norm`,
//!   `[D, 2, 2]` unfold `patch_merger` (`8192 -> 2048`), tanh-GELU `vision_language_adapter` (`2048 -> 3072`).

use crate::nemochonk::config::NemoChonkConfig;
use crate::nemochonk::model::ConsolidatedShards;
use base64::Engine as _;
use breadgin_kernels::*;
use image::imageops::FilterType;
use std::fs;
use std::path::Path;
use std::process::Command;

pub const PIXTRAL_IMG_TOKEN_ID: i32 = 10;
pub const PIXTRAL_IMG_BREAK_TOKEN_ID: i32 = 12;
pub const PIXTRAL_IMG_END_TOKEN_ID: i32 = 13;

const DATASET_MEAN: [f32; 3] = [0.48145466, 0.4578275, 0.40821073];
const DATASET_STD: [f32; 3] = [0.26862954, 0.26130258, 0.27577711];

#[inline]
fn f32_to_bf16_u16(x: f32) -> u16 {
    let bits = x.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x7fffu32 + lsb;
    ((bits.wrapping_add(rounding_bias)) >> 16) as u16
}

/// Preprocessed image ready for `NemoChonkVision::encode_images` on GPU 0.
#[derive(Clone)]
pub struct PreparedPixtralImage {
    /// Flat BF16 patches `[ph * pw, 3 * 14 * 14]` in `(C, 14, 14)` order per patch.
    pub patches_bf16: Vec<u8>,
    /// Patch grid height (`ht * 2`) and width (`wt * 2`).
    pub ph: usize,
    pub pw: usize,
    /// Merged token grid height `ht` and width `wt` (`ht * wt` `[IMG]` embeddings).
    pub ht: usize,
    pub wt: usize,
    /// Exact `mistral-common` special token sequence: `([IMG]*wt + [IMG_BREAK])*ht` ending in `[IMG_END]`.
    pub tokens: Vec<i32>,
}

impl PreparedPixtralImage {
    pub fn num_img_embeds(&self) -> usize {
        self.ht * self.wt
    }
}

/// Exact `mistral-common` `ImageEncoder._image_to_num_tokens`.
pub fn image_to_num_tokens(
    width: usize,
    height: usize,
    max_image_size: usize,
    patch_size: usize,
    spatial_merge_size: usize,
) -> Result<(usize, usize), String> {
    if width == 0 || height == 0 {
        return Err("image has zero dimension".to_string());
    }
    let max_sz = max_image_size as f64;
    let ratio = (height as f64 / max_sz).max(width as f64 / max_sz);
    let (w, h) = if ratio > 1.0 {
        (
            ((width as f64 / ratio).round() as usize).max(1),
            ((height as f64 / ratio).round() as usize).max(1),
        )
    } else {
        (width, height)
    };
    let mult = patch_size * spatial_merge_size;
    let wt = (w - 1) / mult + 1;
    let ht = (h - 1) / mult + 1;
    Ok((wt, ht))
}

/// Build the exact `mistral-common` token ID sequence for a `(wt, ht)` merged image grid.
pub fn pixtral_image_tokens(wt: usize, ht: usize) -> Vec<i32> {
    let mut out = Vec::with_capacity((wt + 1) * ht);
    for _ in 0..ht {
        for _ in 0..wt {
            out.push(PIXTRAL_IMG_TOKEN_ID);
        }
        out.push(PIXTRAL_IMG_BREAK_TOKEN_ID);
    }
    if let Some(last) = out.last_mut() {
        *last = PIXTRAL_IMG_END_TOKEN_ID;
    }
    out
}

/// Decode raw image bytes (PNG/JPEG/WebP/etc.) and preprocess into `PreparedPixtralImage`.
pub fn preprocess_image_bytes(
    bytes: &[u8],
    max_image_size: usize,
    patch_size: usize,
    spatial_merge_size: usize,
) -> Result<PreparedPixtralImage, String> {
    let dyn_img = image::load_from_memory(bytes).map_err(|e| format!("decode image: {}", e))?;
    // Convert RGBA -> RGB composited on white background (matches mistral-common `_convert_to_rgb`)
    let rgba = dyn_img.to_rgba8();
    let (orig_w, orig_h) = rgba.dimensions();
    let mut rgb_buf = image::RgbImage::new(orig_w, orig_h);
    for (x, y, px) in rgba.enumerate_pixels() {
        let a = px[3] as f32 / 255.0;
        let r = (px[0] as f32 * a + 255.0 * (1.0 - a)).round().clamp(0.0, 255.0) as u8;
        let g = (px[1] as f32 * a + 255.0 * (1.0 - a)).round().clamp(0.0, 255.0) as u8;
        let b = (px[2] as f32 * a + 255.0 * (1.0 - a)).round().clamp(0.0, 255.0) as u8;
        rgb_buf.put_pixel(x, y, image::Rgb([r, g, b]));
    }

    let (wt, ht) = image_to_num_tokens(
        orig_w as usize,
        orig_h as usize,
        max_image_size,
        patch_size,
        spatial_merge_size,
    )?;
    let ph = ht * spatial_merge_size;
    let pw = wt * spatial_merge_size;
    let new_w = (pw * patch_size) as u32;
    let new_h = (ph * patch_size) as u32;

    let resized = if orig_w == new_w && orig_h == new_h {
        rgb_buf
    } else {
        image::imageops::resize(&rgb_buf, new_w, new_h, FilterType::Triangle)
    };

    // Pack patches in [ph * pw, 3, patch_size, patch_size] BF16
    let patch_elems = 3 * patch_size * patch_size;
    let mut patches_bf16 = Vec::with_capacity(ph * pw * patch_elems * 2);
    for r in 0..ph {
        for c in 0..pw {
            let y0 = r * patch_size;
            let x0 = c * patch_size;
            for ch in 0..3usize {
                let mean = DATASET_MEAN[ch];
                let inv_std = 1.0f32 / DATASET_STD[ch];
                for dy in 0..patch_size {
                    for dx in 0..patch_size {
                        let px = resized.get_pixel((x0 + dx) as u32, (y0 + dy) as u32);
                        let val = (px[ch] as f32 / 255.0 - mean) * inv_std;
                        patches_bf16.extend_from_slice(&f32_to_bf16_u16(val).to_le_bytes());
                    }
                }
            }
        }
    }

    Ok(PreparedPixtralImage {
        patches_bf16,
        ph,
        pw,
        ht,
        wt,
        tokens: pixtral_image_tokens(wt, ht),
    })
}

/// Load raw image bytes from `data:image/...;base64,...`, `file://...`, local path, or `http(s)://`.
pub fn load_image_bytes_from_url(url: &str) -> Result<Vec<u8>, String> {
    if let Some(rest) = url.strip_prefix("data:") {
        let Some(comma) = rest.find(',') else {
            return Err("invalid data: URL (missing comma)".to_string());
        };
        let header = &rest[..comma];
        let payload = &rest[comma + 1..];
        if !header.contains(";base64") {
            return Err("only base64 data: image URLs are supported".to_string());
        }
        let cleaned: String = payload.chars().filter(|c| !c.is_whitespace()).collect();
        return base64::engine::general_purpose::STANDARD
            .decode(cleaned.as_bytes())
            .map_err(|e| format!("base64 decode image: {}", e));
    }
    if let Some(path) = url.strip_prefix("file://") {
        return fs::read(path).map_err(|e| format!("read {}: {}", path, e));
    }
    if url.starts_with("http://") || url.starts_with("https://") {
        let out = Command::new("curl")
            .args(["-fsSL", "--max-time", "20", url])
            .output()
            .map_err(|e| format!("curl fetch image: {}", e))?;
        if !out.status.success() {
            return Err(format!("curl image download failed: status {}", out.status));
        }
        return Ok(out.stdout);
    }
    if Path::new(url).is_file() {
        return fs::read(url).map_err(|e| format!("read {}: {}", url, e));
    }
    Err(format!("unsupported image source: {}", &url[..url.len().min(64)]))
}

// ---------------------------------------------------------------------------
// GPU Pixtral Vision Encoder (30 layers, BF16, GPU 0, ~3.08 GiB)
// ---------------------------------------------------------------------------

struct VitLayerWeights {
    attn_norm: DeviceBuf, // [2048] BF16
    wq: DeviceBuf,        // [2048, 2048] BF16
    wk: DeviceBuf,        // [2048, 2048] BF16
    wv: DeviceBuf,        // [2048, 2048] BF16
    wo: DeviceBuf,        // [2048, 2048] BF16
    ffn_norm: DeviceBuf,  // [2048] BF16
    w1: DeviceBuf,        // [6144, 2048] BF16 (gate)
    w2: DeviceBuf,        // [2048, 6144] BF16 (down)
    w3: DeviceBuf,        // [6144, 2048] BF16 (up)
}

pub struct NemoChonkVision {
    pub dev: i32,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub patch_size: usize,
    pub spatial_merge_size: usize,
    pub max_image_size: usize,
    pub rope_theta: f32,
    pub text_dim: usize,

    patch_conv: DeviceBuf,            // [2048, 588] BF16
    ln_pre: DeviceBuf,                // [2048] BF16
    layers: Vec<VitLayerWeights>,     // 30 layers
    pre_mm_projector_norm: DeviceBuf, // [2048] BF16
    patch_merger_w: DeviceBuf,        // [2048, 8192] BF16
    adapter_w_in: DeviceBuf,          // [3072, 2048] BF16
    adapter_w_out: DeviceBuf,         // [3072, 3072] BF16
}

impl NemoChonkVision {
    pub fn load(
        shards: &ConsolidatedShards,
        cfg: &NemoChonkConfig,
        dev: i32,
    ) -> Result<Self, String> {
        let vc = cfg
            .vision_encoder
            .as_ref()
            .ok_or_else(|| "params.json missing vision_encoder config".to_string())?;
        set_device(dev)?;

        let hidden_size = vc.hidden_size;
        let intermediate_size = vc.intermediate_size;
        let num_heads = vc.num_attention_heads;
        let head_dim = hidden_size / num_heads;
        if head_dim != 128 {
            return Err(format!("NemoChonkVision expects head_dim=128, got {}", head_dim));
        }

        let patch_conv = shards.upload_bf16(dev, "vision_encoder.patch_conv.weight")?;
        let ln_pre = shards.upload_bf16(dev, "vision_encoder.ln_pre.weight")?;
        let mut layers = Vec::with_capacity(vc.num_hidden_layers);
        for i in 0..vc.num_hidden_layers {
            let p = format!("vision_encoder.transformer.layers.{}", i);
            layers.push(VitLayerWeights {
                attn_norm: shards.upload_bf16(dev, &format!("{}.attention_norm.weight", p))?,
                wq: shards.upload_bf16(dev, &format!("{}.attention.wq.weight", p))?,
                wk: shards.upload_bf16(dev, &format!("{}.attention.wk.weight", p))?,
                wv: shards.upload_bf16(dev, &format!("{}.attention.wv.weight", p))?,
                wo: shards.upload_bf16(dev, &format!("{}.attention.wo.weight", p))?,
                ffn_norm: shards.upload_bf16(dev, &format!("{}.ffn_norm.weight", p))?,
                w1: shards.upload_bf16(dev, &format!("{}.feed_forward.w1.weight", p))?,
                w2: shards.upload_bf16(dev, &format!("{}.feed_forward.w2.weight", p))?,
                w3: shards.upload_bf16(dev, &format!("{}.feed_forward.w3.weight", p))?,
            });
        }
        let pre_mm_projector_norm = shards.upload_bf16(dev, "pre_mm_projector_norm.weight")?;
        let patch_merger_w = shards.upload_bf16(dev, "patch_merger.merging_layer.weight")?;
        let adapter_w_in = shards.upload_bf16(dev, "vision_language_adapter.w_in.weight")?;
        let adapter_w_out = shards.upload_bf16(dev, "vision_language_adapter.w_out.weight")?;

        Ok(Self {
            dev,
            hidden_size,
            intermediate_size,
            num_heads,
            head_dim,
            patch_size: vc.patch_size,
            spatial_merge_size: vc.spatial_merge_size,
            max_image_size: vc.max_image_size,
            rope_theta: vc.rope_theta.unwrap_or(10000.0) as f32,
            text_dim: cfg.dim,
            patch_conv,
            ln_pre,
            layers,
            pre_mm_projector_norm,
            patch_merger_w,
            adapter_w_in,
            adapter_w_out,
        })
    }

    /// Encode one or more preprocessed images into a contiguous `[total_img_tokens, text_dim]` BF16 DeviceBuf on GPU 0.
    pub fn encode_images(
        &self,
        cublas: &CublasHandle,
        images: &[PreparedPixtralImage],
    ) -> Result<DeviceBuf, String> {
        set_device(self.dev)?;
        let total_tokens: usize = images.iter().map(|im| im.num_img_embeds()).sum();
        if total_tokens == 0 {
            return DeviceBuf::alloc(self.dev, self.text_dim * 2);
        }

        let d = self.hidden_size;
        let inter = self.intermediate_size;
        let td = self.text_dim;
        let patch_dim = 3 * self.patch_size * self.patch_size;
        let attn_scale = 1.0f32 / (self.head_dim as f32).sqrt();

        let out_all = DeviceBuf::alloc(self.dev, total_tokens * td * 2)?;
        let mut tok_cursor = 0usize;

        for img in images {
            let n_p = img.ph * img.pw;
            let n_m = img.ht * img.wt;

            let d_patches = DeviceBuf::from_bytes(self.dev, &img.patches_bf16)?;
            let d_x = DeviceBuf::alloc(self.dev, n_p * d * 2)?;
            let d_norm = DeviceBuf::alloc(self.dev, n_p * d * 2)?;
            let d_q = DeviceBuf::alloc(self.dev, n_p * d * 2)?;
            let d_k = DeviceBuf::alloc(self.dev, n_p * d * 2)?;
            let d_v = DeviceBuf::alloc(self.dev, n_p * d * 2)?;
            let d_attn = DeviceBuf::alloc(self.dev, n_p * d * 2)?;
            let d_proj = DeviceBuf::alloc(self.dev, n_p * d * 2)?;
            let d_g = DeviceBuf::alloc(self.dev, n_p * inter * 2)?;
            let d_u = DeviceBuf::alloc(self.dev, n_p * inter * 2)?;

            // 1. patch_conv linear + ln_pre RMSNorm
            check(
                unsafe {
                    breadgin_linear_bf16(
                        cublas.raw,
                        d_patches.ptr,
                        self.patch_conv.ptr,
                        d_proj.ptr,
                        n_p as i32,
                        d as i32,
                        patch_dim as i32,
                    )
                },
                "nc_vit_patch_conv",
            )?;
            check(
                unsafe {
                    breadgin_rmsnorm_bf16(d_proj.ptr, self.ln_pre.ptr, d_x.ptr, n_p as i32, d as i32, 1e-5)
                },
                "nc_vit_ln_pre",
            )?;

            // 2. 30 ViT Transformer blocks
            for layer in &self.layers {
                check(
                    unsafe {
                        breadgin_rmsnorm_bf16(d_x.ptr, layer.attn_norm.ptr, d_norm.ptr, n_p as i32, d as i32, 1e-5)
                    },
                    "nc_vit_attn_norm",
                )?;
                check(
                    unsafe { breadgin_linear_bf16(cublas.raw, d_norm.ptr, layer.wq.ptr, d_q.ptr, n_p as i32, d as i32, d as i32) },
                    "nc_vit_wq",
                )?;
                check(
                    unsafe { breadgin_linear_bf16(cublas.raw, d_norm.ptr, layer.wk.ptr, d_k.ptr, n_p as i32, d as i32, d as i32) },
                    "nc_vit_wk",
                )?;
                check(
                    unsafe { breadgin_linear_bf16(cublas.raw, d_norm.ptr, layer.wv.ptr, d_v.ptr, n_p as i32, d as i32, d as i32) },
                    "nc_vit_wv",
                )?;
                check(
                    unsafe {
                        nemochonk_vit_rope_2d_bf16(
                            d_q.ptr,
                            d_k.ptr,
                            img.ph as i32,
                            img.pw as i32,
                            self.num_heads as i32,
                            self.head_dim as i32,
                            self.rope_theta,
                        )
                    },
                    "nc_vit_rope_2d",
                )?;
                check(
                    unsafe {
                        nemochonk_vit_mha_d128_bf16(
                            d_q.ptr,
                            d_k.ptr,
                            d_v.ptr,
                            d_attn.ptr,
                            n_p as i32,
                            self.num_heads as i32,
                            attn_scale,
                        )
                    },
                    "nc_vit_mha",
                )?;
                check(
                    unsafe { breadgin_linear_bf16(cublas.raw, d_attn.ptr, layer.wo.ptr, d_proj.ptr, n_p as i32, d as i32, d as i32) },
                    "nc_vit_wo",
                )?;
                check(
                    unsafe { breadgin_add_bf16(d_x.ptr, d_proj.ptr, d_x.ptr, (n_p * d) as i32) },
                    "nc_vit_res1",
                )?;

                check(
                    unsafe {
                        breadgin_rmsnorm_bf16(d_x.ptr, layer.ffn_norm.ptr, d_norm.ptr, n_p as i32, d as i32, 1e-5)
                    },
                    "nc_vit_ffn_norm",
                )?;
                check(
                    unsafe { breadgin_linear_bf16(cublas.raw, d_norm.ptr, layer.w1.ptr, d_g.ptr, n_p as i32, inter as i32, d as i32) },
                    "nc_vit_w1",
                )?;
                check(
                    unsafe { breadgin_linear_bf16(cublas.raw, d_norm.ptr, layer.w3.ptr, d_u.ptr, n_p as i32, inter as i32, d as i32) },
                    "nc_vit_w3",
                )?;
                check(
                    unsafe { breadgin_swiglu_bf16(d_g.ptr, d_u.ptr, d_g.ptr, (n_p * inter) as i32) },
                    "nc_vit_swiglu",
                )?;
                check(
                    unsafe { breadgin_linear_bf16(cublas.raw, d_g.ptr, layer.w2.ptr, d_proj.ptr, n_p as i32, d as i32, inter as i32) },
                    "nc_vit_w2",
                )?;
                check(
                    unsafe { breadgin_add_bf16(d_x.ptr, d_proj.ptr, d_x.ptr, (n_p * d) as i32) },
                    "nc_vit_res2",
                )?;
            }

            // 3. pre_mm_projector_norm -> patch_merger ([D, 2, 2] unfold + linear) -> vision_language_adapter (tanh-GELU)
            check(
                unsafe {
                    breadgin_rmsnorm_bf16(
                        d_x.ptr,
                        self.pre_mm_projector_norm.ptr,
                        d_norm.ptr,
                        n_p as i32,
                        d as i32,
                        1e-5,
                    )
                },
                "nc_vit_pre_mm_norm",
            )?;
            let d_unfold = DeviceBuf::alloc(self.dev, n_m * 4 * d * 2)?;
            check(
                unsafe {
                    nemochonk_patch_merger_unfold_bf16(
                        d_norm.ptr,
                        d_unfold.ptr,
                        img.ph as i32,
                        img.pw as i32,
                        d as i32,
                    )
                },
                "nc_vit_patch_unfold",
            )?;
            let d_merged = DeviceBuf::alloc(self.dev, n_m * d * 2)?;
            check(
                unsafe {
                    breadgin_linear_bf16(
                        cublas.raw,
                        d_unfold.ptr,
                        self.patch_merger_w.ptr,
                        d_merged.ptr,
                        n_m as i32,
                        d as i32,
                        (4 * d) as i32,
                    )
                },
                "nc_vit_patch_merge",
            )?;
            let d_ad_mid = DeviceBuf::alloc(self.dev, n_m * td * 2)?;
            check(
                unsafe {
                    breadgin_linear_bf16(
                        cublas.raw,
                        d_merged.ptr,
                        self.adapter_w_in.ptr,
                        d_ad_mid.ptr,
                        n_m as i32,
                        td as i32,
                        d as i32,
                    )
                },
                "nc_vit_adapter_in",
            )?;
            check(
                unsafe { nemochonk_gelu_tanh_bf16(d_ad_mid.ptr, d_ad_mid.ptr, (n_m * td) as i32) },
                "nc_vit_adapter_gelu",
            )?;
            let dst_ptr = unsafe { (out_all.ptr as *mut u8).add(tok_cursor * td * 2) as *mut _ };
            check(
                unsafe {
                    breadgin_linear_bf16(
                        cublas.raw,
                        d_ad_mid.ptr,
                        self.adapter_w_out.ptr,
                        dst_ptr,
                        n_m as i32,
                        td as i32,
                        td as i32,
                    )
                },
                "nc_vit_adapter_out",
            )?;
            tok_cursor += n_m;
        }

        Ok(out_all)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn image_to_num_tokens_and_layout() {
        assert_eq!(image_to_num_tokens(448, 336, 1540, 14, 2).unwrap(), (16, 12));
        assert_eq!(image_to_num_tokens(28, 28, 1540, 14, 2).unwrap(), (1, 1));
        assert_eq!(image_to_num_tokens(3080, 1540, 1540, 14, 2).unwrap(), (55, 28));

        let toks = pixtral_image_tokens(3, 2);
        assert_eq!(toks, vec![10, 10, 10, 12, 10, 10, 10, 13]);
    }
}
