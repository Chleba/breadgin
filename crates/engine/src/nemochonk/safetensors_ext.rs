//! Extended safetensors dtype support for NemoChonk.
//!
//! The consolidated shards use:
//! - **MXFP4** for routed experts: `U8` tensors with 2 fp4 values packed per byte
//!   (low nibble first) plus a separate `*.weight_scale` `U8` tensor holding one
//!   e8m0 scale byte per 32-element block along the input dim.
//! - **FP8 e4m3 block-quant** (block 32, ue8m0 scales) per `params.json`
//!   `quantization`. Note: in the current consolidated shards the non-expert
//!   weights are stored BF16 with F32 `qscale_weight` sidecars (used for dynamic
//!   FP8 *activation* quant); the FP8 weight path here is provided for Phase 1
//!   (FP8 KV cache / indexer) and for checkpoints that ship fp8 weights.
//!
//! All dequantization targets BF16 (LE byte pairs), matching the engine's
//! BF16-dequant load path (port plan §5.1).

/// OCP MX block size for MXFP4.
pub const MXFP4_BLOCK_SIZE: usize = 32;
/// FP8 block-quant size from params.json (`quantization.block_size_in`).
pub const FP8_BLOCK_SIZE: usize = 32;

/// e2m1 decode LUT indexed by the 4-bit code's low 3 bits (exp<<1 | mantissa).
/// Values: 0, 0.5, 1, 1.5, 2, 3, 4, 6 (sign bit handled separately).
const FP4_E2M1_LUT: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

/// Decode an e8m0 byte (U8 scale) to f32: `2^(byte - 127)` per the OCP MX spec.
/// The all-ones byte (255) is NaN per the OCP MX specification.
#[inline]
pub fn ue8m0_to_f32(b: u8) -> f32 {
    if b == 255 {
        f32::NAN
    } else {
        2.0f32.powi(b as i32 - 127)
    }
}

/// Decode one fp4 e2m1 nibble to f32.
#[inline]
pub fn fp4_e2m1_to_f32(nibble: u8) -> f32 {
    let sign = (nibble >> 3) & 1;
    let code = (nibble & 0x7) as usize;
    let v = FP4_E2M1_LUT[code];
    if sign == 1 {
        -v
    } else {
        v
    }
}

/// Decode one fp8 e4m3 byte (FN layout: S1111111 = NaN, max finite 448) to f32.
#[inline]
pub fn fp8_e4m3_to_f32(b: u8) -> f32 {
    let sign = (b >> 7) & 1;
    let exp = (b >> 3) & 0xF;
    let man = (b & 0x7) as u32;
    let val = if exp == 0 {
        // subnormal: 0.mant * 2^(1-bias) = (man/8) * 2^-6
        (man as f32) / 8.0 * 2.0f32.powi(-6)
    } else if exp == 15 && man == 7 {
        // e4m3fn NaN
        f32::NAN
    } else {
        (1.0 + (man as f32) / 8.0) * 2.0f32.powi(exp as i32 - 7)
    };
    if sign == 1 {
        -val
    } else {
        val
    }
}

/// Dequantize a packed MXFP4 tensor to BF16 bytes.
///
/// * `packed`: row-major `[rows, in_dim/2]`, low nibble = even element.
/// * `scales`: row-major `[rows, in_dim/32]` of e8m0 bytes.
/// * `shape`: logical `[rows, in_dim]`.
///
/// Returns BF16 LE bytes of shape `[rows, in_dim]`.
pub fn dequant_mxfp4_to_bf16(
    packed: &[u8],
    scales: &[u8],
    shape: [usize; 2],
) -> Result<Vec<u8>, String> {
    let [rows, in_dim] = shape;
    if in_dim % MXFP4_BLOCK_SIZE != 0 {
        return Err(format!("in_dim {} not a multiple of {}", in_dim, MXFP4_BLOCK_SIZE));
    }
    let expect_packed = rows * (in_dim / 2);
    if packed.len() != expect_packed {
        return Err(format!(
            "packed len {} != rows*in_dim/2 = {}",
            packed.len(),
            expect_packed
        ));
    }
    let blocks_per_row = in_dim / MXFP4_BLOCK_SIZE;
    if scales.len() != rows * blocks_per_row {
        return Err(format!(
            "scales len {} != rows*in_dim/32 = {}",
            scales.len(),
            rows * blocks_per_row
        ));
    }
    let mut out = Vec::with_capacity(rows * in_dim * 2);
    for r in 0..rows {
        let row_packed = &packed[r * (in_dim / 2)..(r + 1) * (in_dim / 2)];
        let row_scales = &scales[r * blocks_per_row..(r + 1) * blocks_per_row];
        for (b, &sb) in row_scales.iter().enumerate() {
            let scale = ue8m0_to_f32(sb);
            let base = b * (MXFP4_BLOCK_SIZE / 2);
            for byte in &row_packed[base..base + MXFP4_BLOCK_SIZE / 2] {
                let lo = fp4_e2m1_to_f32(byte & 0xF) * scale;
                let hi = fp4_e2m1_to_f32(byte >> 4) * scale;
                out.extend_from_slice(&crate::safetensors::f32_to_bf16_u16(lo).to_le_bytes());
                out.extend_from_slice(&crate::safetensors::f32_to_bf16_u16(hi).to_le_bytes());
            }
        }
    }
    Ok(out)
}

/// Dequantize an FP8 e4m3 block-quant tensor to BF16 bytes.
///
/// * `data`: row-major `[rows, cols]` of e4m3 bytes.
/// * `scales`: one scale per 32-element block along the columns. Either
///   `F32` LE bytes (`[rows, cols/32] * 4`) or `U8` ue8m0 bytes
///   (`[rows, cols/32]`), per `quantization.use_ue8m0_for_qscales`.
/// * `scales_are_ue8m0`: select the scale encoding.
///
/// Returns BF16 LE bytes of shape `[rows, cols]`.
pub fn dequant_fp8_e4m3_block_to_bf16(
    data: &[u8],
    scales: &[u8],
    shape: [usize; 2],
    scales_are_ue8m0: bool,
) -> Result<Vec<u8>, String> {
    let [rows, cols] = shape;
    if cols % FP8_BLOCK_SIZE != 0 {
        return Err(format!("cols {} not a multiple of {}", cols, FP8_BLOCK_SIZE));
    }
    if data.len() != rows * cols {
        return Err(format!("data len {} != rows*cols = {}", data.len(), rows * cols));
    }
    let blocks_per_row = cols / FP8_BLOCK_SIZE;
    let scale_elem = if scales_are_ue8m0 { 1 } else { 4 };
    if scales.len() != rows * blocks_per_row * scale_elem {
        return Err(format!(
            "scales len {} != rows*cols/32 * {} = {}",
            scales.len(),
            scale_elem,
            rows * blocks_per_row * scale_elem
        ));
    }
    let mut out = Vec::with_capacity(rows * cols * 2);
    for r in 0..rows {
        let row = &data[r * cols..(r + 1) * cols];
        let row_scales = &scales[r * blocks_per_row * scale_elem..(r + 1) * blocks_per_row * scale_elem];
        for b in 0..blocks_per_row {
            let scale = if scales_are_ue8m0 {
                ue8m0_to_f32(row_scales[b])
            } else {
                f32::from_le_bytes(
                    row_scales[b * 4..b * 4 + 4]
                        .try_into()
                        .map_err(|_| "scale slice".to_string())?,
                )
            };
            for byte in &row[b * FP8_BLOCK_SIZE..(b + 1) * FP8_BLOCK_SIZE] {
                let v = fp8_e4m3_to_f32(*byte) * scale;
                out.extend_from_slice(&crate::safetensors::f32_to_bf16_u16(v).to_le_bytes());
            }
        }
    }
    Ok(out)
}

/// Dequantize to an f32 vector instead of BF16 bytes (convenience for tests).
pub fn dequant_mxfp4_to_f32(packed: &[u8], scales: &[u8], shape: [usize; 2]) -> Result<Vec<f32>, String> {
    let bf = dequant_mxfp4_to_bf16(packed, scales, shape)?;
    Ok(crate::safetensors::bf16_bytes_to_f32_vec(&bf))
}

pub fn dequant_fp8_e4m3_block_to_f32(
    data: &[u8],
    scales: &[u8],
    shape: [usize; 2],
    scales_are_ue8m0: bool,
) -> Result<Vec<f32>, String> {
    let bf = dequant_fp8_e4m3_block_to_bf16(data, scales, shape, scales_are_ue8m0)?;
    Ok(crate::safetensors::bf16_bytes_to_f32_vec(&bf))
}

/// Streaming safetensors tensor slice reader: reads ONLY the JSON header and
/// the requested tensor's byte range via seek (never loads a whole 18 GiB shard).
pub fn read_safetensor_raw(
    shard_path: &std::path::Path,
    tensor_name: &str,
) -> Result<(String, Vec<usize>, Vec<u8>), String> {
    use std::io::{Read, Seek, SeekFrom};
    let mut f = std::fs::File::open(shard_path)
        .map_err(|e| format!("open {}: {}", shard_path.display(), e))?;
    let mut len_buf = [0u8; 8];
    f.read_exact(&mut len_buf)
        .map_err(|e| format!("read header len {}: {}", shard_path.display(), e))?;
    let hl = u64::from_le_bytes(len_buf);
    let mut hdr_buf = vec![0u8; hl as usize];
    f.read_exact(&mut hdr_buf)
        .map_err(|e| format!("read header {}: {}", shard_path.display(), e))?;
    let hdr: serde_json::Value = serde_json::from_slice(&hdr_buf)
        .map_err(|e| format!("parse header {}: {}", shard_path.display(), e))?;
    let meta = hdr
        .get(tensor_name)
        .ok_or_else(|| format!("tensor '{}' not found in {}", tensor_name, shard_path.display()))?;
    let dtype = meta["dtype"]
        .as_str()
        .ok_or_else(|| format!("missing dtype for '{}'", tensor_name))?
        .to_string();
    let shape: Vec<usize> = meta["shape"]
        .as_array()
        .ok_or_else(|| format!("missing shape for '{}'", tensor_name))?
        .iter()
        .map(|v| v.as_u64().unwrap_or(0) as usize)
        .collect();
    let offs = meta["data_offsets"]
        .as_array()
        .ok_or_else(|| format!("missing data_offsets for '{}'", tensor_name))?;
    let start = offs[0].as_u64().ok_or("bad start offset")?;
    let end = offs[1].as_u64().ok_or("bad end offset")?;
    f.seek(SeekFrom::Start(8 + hl + start))
        .map_err(|e| format!("seek '{}': {}", tensor_name, e))?;
    let mut raw = vec![0u8; (end - start) as usize];
    f.read_exact(&mut raw)
        .map_err(|e| format!("read '{}': {}", tensor_name, e))?;
    Ok((dtype, shape, raw))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ue8m0_scales() {
        assert_eq!(ue8m0_to_f32(127), 1.0);
        assert_eq!(ue8m0_to_f32(120), 2.0f32.powi(-7));
        assert_eq!(ue8m0_to_f32(0), 2.0f32.powi(-127));
        assert_eq!(ue8m0_to_f32(254), 2.0f32.powi(127));
    }

    #[test]
    fn fp4_e2m1_values() {
        // Positive codes 0..7: 0, 0.5, 1, 1.5, 2, 3, 4, 6
        for (i, expected) in [0.0f32, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0].iter().enumerate() {
            assert_eq!(fp4_e2m1_to_f32(i as u8), *expected, "code {}", i);
            assert_eq!(fp4_e2m1_to_f32(0x8 | i as u8), -expected, "code {}", i);
        }
    }

    #[test]
    fn fp8_e4m3_values() {
        assert_eq!(fp8_e4m3_to_f32(0x00), 0.0);
        assert_eq!(fp8_e4m3_to_f32(0x80), 0.0); // -0.0 == 0.0 in f32 cmp
        assert_eq!(fp8_e4m3_to_f32(0x38), 1.0); // 0 0111 000
        assert_eq!(fp8_e4m3_to_f32(0xB8), -1.0);
        assert_eq!(fp8_e4m3_to_f32(0x3C), 1.5); // 0 0111 100
        assert_eq!(fp8_e4m3_to_f32(0x40), 2.0); // 0 1000 000
        assert_eq!(fp8_e4m3_to_f32(0x44), 3.0); // 0 1000 100
        assert_eq!(fp8_e4m3_to_f32(0x48), 4.0); // 0 1001 000
        assert_eq!(fp8_e4m3_to_f32(0x7E), 448.0); // max finite
        assert_eq!(fp8_e4m3_to_f32(0x08), 2.0f32.powi(-6)); // min normal
        assert_eq!(fp8_e4m3_to_f32(0x01), 2.0f32.powi(-9)); // min subnormal
        assert!(fp8_e4m3_to_f32(0x7F).is_nan());
        assert!(fp8_e4m3_to_f32(0xFF).is_nan());
    }

    #[test]
    fn mxfp4_synthetic_roundtrip() {
        // One row, 64 elements = 2 blocks. Block 0: all 16 codes twice (lo,hi pairs).
        // Block 1: alternating known values.
        let mut packed = Vec::new();
        for i in 0..16u8 {
            packed.push(i | (i << 4)); // lo=i, hi=i
        }
        for i in 0..16u8 {
            packed.push(((i + 1) & 0xF) | (((i + 3) & 0xF) << 4));
        }
        // scales: 2^-7 and 2^3
        let scales = [120u8, 130u8];
        let out = dequant_mxfp4_to_f32(&packed, &scales, [1, 64]).unwrap();
        assert_eq!(out.len(), 64);
        let s0 = 2.0f32.powi(-7);
        let s1 = 2.0f32.powi(3);
        for i in 0..16 {
            assert_eq!(out[2 * i], fp4_e2m1_to_f32(i as u8) * s0);
            assert_eq!(out[2 * i + 1], fp4_e2m1_to_f32(i as u8) * s0);
        }
        for i in 0..16 {
            assert_eq!(out[32 + 2 * i], fp4_e2m1_to_f32(((i + 1) & 0xF) as u8) * s1);
            assert_eq!(out[32 + 2 * i + 1], fp4_e2m1_to_f32(((i + 3) & 0xF) as u8) * s1);
        }
    }

    #[test]
    fn mxfp4_multi_row_layout() {
        // 2 rows x 32 elements; row 1 uses different scale; ensure row stride handled.
        let packed = [
            0x01u8, 0x23, 0x45, 0x67, 0x89, 0xAB, 0xCD, 0xEF, 0xFE, 0xDC, 0xBA, 0x98, 0x76, 0x54,
            0x32, 0x10, 0x0F, 0x1E, 0x2D, 0x3C, 0x4B, 0x5A, 0x69, 0x78, 0x87, 0x96, 0xA5, 0xB4,
            0xC3, 0xD2, 0xE1, 0xF0,
        ];
        let scales = [127u8, 121u8];
        let out = dequant_mxfp4_to_f32(&packed, &scales, [2, 32]).unwrap();
        assert_eq!(out.len(), 64);
        // row 0 scale 1.0
        assert_eq!(out[0], fp4_e2m1_to_f32(1));
        assert_eq!(out[1], fp4_e2m1_to_f32(0));
        assert_eq!(out[2], fp4_e2m1_to_f32(3));
        assert_eq!(out[3], fp4_e2m1_to_f32(2));
        // row 1 scale 2^-6; row 1 starts with byte 0x0F (lo=0xF, hi=0x0)
        let s = 2.0f32.powi(-6);
        assert_eq!(out[32], fp4_e2m1_to_f32(0xF) * s);
        assert_eq!(out[33], fp4_e2m1_to_f32(0x0) * s);
        // row 1 ends with byte 0xF0 (lo=0x0, hi=0xF)
        assert_eq!(out[62], fp4_e2m1_to_f32(0x0) * s);
        assert_eq!(out[63], fp4_e2m1_to_f32(0xF) * s);
    }

    #[test]
    fn mxfp4_bf16_output_is_bf16() {
        let packed = [0x00u8; 16]; // 32 elements: all 0
        let scales = [127u8];
        let bf = dequant_mxfp4_to_bf16(&packed, &scales, [1, 32]).unwrap();
        assert_eq!(bf.len(), 64);
        assert!(bf.iter().all(|&b| b == 0));
    }

    #[test]
    fn mxfp4_rejects_bad_shapes() {
        assert!(dequant_mxfp4_to_bf16(&[0u8; 16], &[127u8; 1], [1, 31]).is_err());
        assert!(dequant_mxfp4_to_bf16(&[0u8; 15], &[127u8; 1], [1, 32]).is_err());
        assert!(dequant_mxfp4_to_bf16(&[0u8; 16], &[127u8; 2], [1, 32]).is_err());
    }

    #[test]
    fn fp8_block_synthetic_ue8m0_scales() {
        // 1 row x 64 cols, 2 blocks. Block 0 all 1.0 (0x38), scale 2^2.
        let data = [0x38u8; 64];
        let scales = [129u8, 120u8]; // 2^2, 2^-7
        let out = dequant_fp8_e4m3_block_to_f32(&data, &scales, [1, 64], true).unwrap();
        assert_eq!(out.len(), 64);
        for v in &out[..32] {
            assert_eq!(*v, 4.0);
        }
        for v in &out[32..] {
            assert_eq!(*v, 2.0f32.powi(-7));
        }
    }

    #[test]
    fn fp8_block_synthetic_f32_scales() {
        let data = [0x38u8; 32];
        let mut scales = Vec::new();
        scales.extend_from_slice(&0.5f32.to_le_bytes());
        let out = dequant_fp8_e4m3_block_to_f32(&data, &scales, [1, 32], false).unwrap();
        assert_eq!(out.len(), 32);
        assert!(out.iter().all(|v| *v == 0.5));
    }

    #[test]
    fn fp8_block_multi_row() {
        let data = [0x38u8; 64]; // 2 rows x 32
        let scales = [127u8, 130u8];
        let out = dequant_fp8_e4m3_block_to_f32(&data, &scales, [2, 32], true).unwrap();
        assert_eq!(out[0], 1.0);
        assert_eq!(out[32], 8.0);
    }

    #[test]
    fn fp8_block_rejects_bad_shapes() {
        assert!(dequant_fp8_e4m3_block_to_bf16(&[0x38; 31], &[127u8; 1], [1, 31], true).is_err());
        assert!(dequant_fp8_e4m3_block_to_bf16(&[0x38; 32], &[127u8; 2], [1, 32], true).is_err());
    }

    #[test]
    fn fp8_all_codes_dequantize_finite_except_nan() {
        let data: Vec<u8> = (0..=255u8).collect();
        let scales = [127u8; 8]; // 256 cols = 8 blocks, scale 1
        let out = dequant_fp8_e4m3_block_to_f32(&data, &scales, [1, 256], true).unwrap();
        assert_eq!(out.len(), 256);
        for (i, v) in out.iter().enumerate() {
            let b = i as u8;
            if b & 0x7F == 0x7F {
                assert!(v.is_nan(), "byte {:#x} should be NaN", b);
            } else {
                assert!(v.is_finite(), "byte {:#x} should be finite, got {}", b, v);
            }
        }
        assert_eq!(out[0x38], 1.0);
        assert_eq!(out[0x7E], 448.0);
    }

    /// Real-snapshot check: dequantize one routed expert from the downloaded
    /// shards and verify MXFP4 statistics. Run with:
    /// `cargo test -p breadgin-engine nemochonk -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn mxfp4_real_expert_block_max_matches_scale() {
        let snap = std::env::var("NEMOCHONK_SNAPSHOT").unwrap_or_else(|_| {
            "/home/chleba/.cache/huggingface/hub/models--mistralai--NemoChonk-Nano-95B-A7B-Preview/snapshots/734979ee6f2e51b194a223139ce58b00f7a6dde2".to_string()
        });
        let index: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(format!("{}/consolidated.safetensors.index.json", snap)).unwrap(),
        )
        .unwrap();
        let wm = index["weight_map"].as_object().unwrap();
        let wname = "layers.12.experts.0.w1.weight";
        let sname = "layers.12.experts.0.w1.weight_scale";
        let shard = wm[wname].as_str().unwrap();
        let shard_path = std::path::PathBuf::from(format!("{}/{}", snap, shard));
        let (dt_w, shape_w, packed) = read_safetensor_raw(&shard_path, wname).unwrap();
        let (dt_s, shape_s, scales) = read_safetensor_raw(&shard_path, sname).unwrap();
        assert_eq!(dt_w, "U8");
        assert_eq!(dt_s, "U8");
        assert_eq!(shape_w, vec![4096, 384]); // 768 fp4 values per row, packed
        assert_eq!(shape_s, vec![4096, 24]);

        // Dequantize just the first row (24 blocks = 768 elements).
        let row_packed = &packed[..384];
        let row_scales = &scales[..24];
        let out = dequant_mxfp4_to_f32(row_packed, row_scales, [1, 768]).unwrap();
        assert_eq!(out.len(), 768);
        assert!(out.iter().all(|v| v.is_finite()));

        // Per-block check: with an e8m0 scale derived from the block absmax,
        // the max dequantized code must stay within the fp4 e2m1 range and
        // close to the top codes (observed on the real snapshot: max code is
        // exactly 4.0 or 6.0 per 32-block; all-zero blocks have scale 2^-127).
        let mut in_range = 0usize;
        for b in 0..24 {
            let scale = ue8m0_to_f32(row_scales[b]);
            let block = &out[b * 32..(b + 1) * 32];
            let max_abs = block.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            let max_code = if scale > 0.0 { max_abs / scale } else { 0.0 };
            if max_code == 0.0 || (3.9..=6.01).contains(&max_code) {
                in_range += 1;
            }
            assert!(scale.is_finite() && scale >= 0.0, "bad scale {}", scale);
        }
        println!(
            "mxfp4 real check: {}/24 blocks have max code in [4,6] (or zero block)",
            in_range
        );
        assert_eq!(in_range, 24, "block max normalization violated");
    }
}
