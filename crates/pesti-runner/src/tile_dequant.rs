//! Tile-by-tile dequantization for memory-efficient inference.
//!
//! Instead of loading entire quantized weight matrices into f32, this module
//! provides functions to dequantize small tiles on-demand during GEMM operations.
//! This reduces peak memory usage relative to full-tensor f32 dequantization (the "4-8x" figure previously quoted here was never measured).
//!
//! # Block geometry and formulas: single source of truth (F-10)
//!
//! K-family formats (Q4_K/Q5_K/Q6_K) delegate to the canonical ggml superblock
//! decoders in [`crate::gguf_weight_loader`] — 256-element blocks of 144/176/210
//! bytes, cross-checked against vendored ggml-quants.c. Legacy formats (Q4_0/Q8_0)
//! use the local 32-element decoders below, which match `crate::dequantize` (the
//! loader's Q4_0/Q8_0 path). The previous K-family implementations here parsed a
//! fabricated 28B/16-elem layout matching no real GGUF file — see F-10 in
//! `crates/pesti-conformance/CONFORMANCE.md`.
//!
//! # Tile semantics: flat tensor offsets
//!
//! `data` is the **whole-tensor** raw quantized payload; `start_idx` is a **flat
//! element offset** into that tensor (row-major `[out_features][in_features]`,
//! GGUF ne0-first storage — the same layout `Linear::forward_cpu` consumes).
//! Each function decodes every block intersecting `[start_idx, start_idx +
//! tile_size)` and returns exactly `tile_size` elements. Rows may begin
//! mid-superblock when `in_features % 256 != 0` (e.g. Qwen2.5-0.5B hidden=896);
//! block coverage + slicing handles that transparently.

use crate::error::{Result, RunnerError};
use half::f16;

/// Quantization dtype enumeration
// Q4_0/Q4_K/etc. are domain-standard ggml quantization identifiers, not typos.
#[allow(non_camel_case_types)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantDtype {
    Q4_0,
    Q4_1,
    Q8_0,
    Q4_K,
    Q5_K,
    Q6_K,
}

impl QuantDtype {
    /// Elements per quantization block (canonical ggml).
    pub const fn block_elems(&self) -> usize {
        match self {
            Self::Q4_0 | Self::Q4_1 | Self::Q8_0 => 32,
            Self::Q4_K | Self::Q5_K | Self::Q6_K => 256,
        }
    }

    /// Bytes per quantization block (canonical ggml; verified against
    /// sizeof(block_*) in ggml-common.h — the same static_asserts cited by
    /// `gguf_weight_loader::dequantize_tensor`).
    pub const fn block_bytes(&self) -> usize {
        match self {
            Self::Q4_0 => 18,
            Self::Q4_1 => 20,
            Self::Q8_0 => 34,
            Self::Q4_K => 144,
            Self::Q5_K => 176,
            Self::Q6_K => 210,
        }
    }

    /// Bytes per element (fractional — size estimation only).
    pub fn bytes_per_element(&self) -> f32 {
        self.block_bytes() as f32 / self.block_elems() as f32
    }
}

/// Get the number of blocks needed to cover `element_count` elements.
pub fn num_blocks(dtype: &QuantDtype, element_count: usize) -> usize {
    element_count.div_ceil(dtype.block_elems())
}

// ─────────────────────────────────────────────────────────────────────────
// Legacy 32-element block decoders (canonical; match crate::dequantize)
// ─────────────────────────────────────────────────────────────────────────

/// Dequantize a single Q4_0 block (32 elements) to f32
#[inline]
pub fn dequantize_q4_0_block(data: &[u8]) -> [f32; 32] {
    let mut result = [0.0f32; 32];

    // Parse scale (f16)
    let scale_f16 = u16::from_le_bytes([data[0], data[1]]);
    let scale = f16::from_bits(scale_f16).to_f32();

    // Extract nibbles and dequantize
    for i in 0..32 {
        let nibble = (data[2 + i / 2] >> (4 * (i & 1))) & 0x0F;
        let q = nibble as i32 - 8;
        result[i] = scale * q as f32;
    }

    result
}

/// Dequantize a single Q4_1 block (32 elements) to f32
#[inline]
pub fn dequantize_q4_1_block(data: &[u8]) -> [f32; 32] {
    let mut result = [0.0f32; 32];

    // Parse scale and min
    let scale_f16 = u16::from_le_bytes([data[0], data[1]]);
    let scale = f16::from_bits(scale_f16).to_f32();

    let min_f16 = u16::from_le_bytes([data[2], data[3]]);
    let min = f16::from_bits(min_f16).to_f32();

    // Extract nibbles: dequantized = scale * q + min
    for i in 0..32 {
        let nibble = (data[4 + i / 2] >> (4 * (i & 1))) & 0x0F;
        let q = nibble as f32;
        result[i] = scale * q + min;
    }

    result
}

/// Dequantize a single Q8_0 block (32 elements) to f32
#[inline]
pub fn dequantize_q8_0_block(data: &[u8]) -> [f32; 32] {
    let mut result = [0.0f32; 32];

    // Parse scale
    let scale_f16 = u16::from_le_bytes([data[0], data[1]]);
    let scale = f16::from_bits(scale_f16).to_f32();

    // Extract int8 values: dequantized = scale * quantized_value
    for i in 0..32 {
        let q = data[2 + i] as i8 as f32;
        result[i] = scale * q;
    }

    result
}

// ─────────────────────────────────────────────────────────────────────────
// Flat-offset tile decoding
// ─────────────────────────────────────────────────────────────────────────

/// Decode `tile_size` elements starting at flat element offset `start_idx`
/// from a 32-element-block format. Decodes every block intersecting the range,
/// then slices to the requested window. Fails loudly on short data (F-8).
fn decode_small_tile(
    data: &[u8],
    start_idx: usize,
    tile_size: usize,
    block_bytes: usize,
    fmt: &str,
    mut decode_block: impl FnMut(&[u8], &mut Vec<f32>),
) -> Result<Vec<f32>> {
    if tile_size == 0 {
        return Ok(Vec::new());
    }
    const BLOCK_ELEMS: usize = 32;
    let first_block = start_idx / BLOCK_ELEMS;
    let offset_in_block = start_idx % BLOCK_ELEMS;
    let num_blocks = (start_idx + tile_size).div_ceil(BLOCK_ELEMS) - first_block;
    let needed = (first_block + num_blocks) * block_bytes;
    if data.len() < needed {
        return Err(RunnerError::Internal(format!(
            "{fmt} tile too small: have {} bytes, need {} for elements {}..{}",
            data.len(),
            needed,
            start_idx,
            start_idx + tile_size
        )));
    }
    let mut all = Vec::with_capacity(num_blocks * BLOCK_ELEMS);
    for b in first_block..first_block + num_blocks {
        decode_block(&data[b * block_bytes..(b + 1) * block_bytes], &mut all);
    }
    // offset_in_block + tile_size <= num_blocks*32 by construction of num_blocks.
    Ok(all[offset_in_block..offset_in_block + tile_size].to_vec())
}

/// Dequantize a tile of Q4_0 weights (flat tensor element offsets).
pub fn dequantize_q4_0_tile(data: &[u8], start_idx: usize, tile_size: usize) -> Result<Vec<f32>> {
    decode_small_tile(data, start_idx, tile_size, 18, "Q4_0", |block, out| {
        let scale = f16::from_bits(u16::from_le_bytes([block[0], block[1]])).to_f32();
        for i in 0..32 {
            let nibble = (block[2 + i / 2] >> (4 * (i & 1))) & 0x0F;
            out.push(scale * (nibble as i32 - 8) as f32);
        }
    })
}

/// Dequantize a tile of Q8_0 weights (flat tensor element offsets).
pub fn dequantize_q8_0_tile(data: &[u8], start_idx: usize, tile_size: usize) -> Result<Vec<f32>> {
    decode_small_tile(data, start_idx, tile_size, 34, "Q8_0", |block, out| {
        let scale = f16::from_bits(u16::from_le_bytes([block[0], block[1]])).to_f32();
        for i in 0..32 {
            out.push(scale * block[2 + i] as i8 as f32);
        }
    })
}

/// Decode `tile_size` elements starting at flat element offset `start_idx`
/// from a K-family format by delegating to the loader's canonical superblock
/// decoder (144/176/210 B per 256 elems). The loader bounds-checks loudly.
fn decode_k_tile(
    data: &[u8],
    start_idx: usize,
    tile_size: usize,
    decode_blocks: fn(&[u8], usize, usize) -> Result<Vec<f32>>,
) -> Result<Vec<f32>> {
    if tile_size == 0 {
        return Ok(Vec::new());
    }
    const BLOCK_ELEMS: usize = 256;
    let first_block = start_idx / BLOCK_ELEMS;
    let offset_in_block = start_idx % BLOCK_ELEMS;
    let num_blocks = (start_idx + tile_size).div_ceil(BLOCK_ELEMS) - first_block;
    let all = decode_blocks(data, first_block, num_blocks)?;
    // offset_in_block + tile_size <= num_blocks*256 by construction.
    Ok(all[offset_in_block..offset_in_block + tile_size].to_vec())
}

/// Dequantize a tile of Q4_K weights (flat tensor element offsets).
/// Canonical ggml superblock layout via [`crate::gguf_weight_loader`].
pub fn dequantize_q4_k_tile(data: &[u8], start_idx: usize, tile_size: usize) -> Result<Vec<f32>> {
    decode_k_tile(
        data,
        start_idx,
        tile_size,
        crate::gguf_weight_loader::dequantize_q4_k_blocks,
    )
}

/// Dequantize a tile of Q5_K weights (flat tensor element offsets).
pub fn dequantize_q5_k_tile(data: &[u8], start_idx: usize, tile_size: usize) -> Result<Vec<f32>> {
    decode_k_tile(
        data,
        start_idx,
        tile_size,
        crate::gguf_weight_loader::dequantize_q5_k_blocks,
    )
}

/// Dequantize a tile of Q6_K weights (flat tensor element offsets).
pub fn dequantize_q6_k_tile(data: &[u8], start_idx: usize, tile_size: usize) -> Result<Vec<f32>> {
    decode_k_tile(
        data,
        start_idx,
        tile_size,
        crate::gguf_weight_loader::dequantize_q6_k_blocks,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Zero-filled payload covering `elems` elements of a 256-elem-block format.
    fn k_bytes(elems: usize, block_bytes: usize) -> Vec<u8> {
        vec![0u8; elems.div_ceil(256) * block_bytes]
    }

    #[test]
    fn test_zero_data_sanity() {
        // All-zero blocks decode to all zeros in every canonical layout
        // (d=0/dmin=0/scales=0/qs=0 for K-quants; scale=0 for legacy).
        let q4_0 = vec![0u8; 18];
        for i in 0..32 {
            assert_eq!(dequantize_q4_0_block(&q4_0)[i], 0.0);
        }
        let q8_0 = vec![0u8; 34];
        for i in 0..32 {
            assert_eq!(dequantize_q8_0_block(&q8_0)[i], 0.0);
        }
        for (fmt, bytes) in [
            ("Q4_K", k_bytes(512, 144)),
            ("Q5_K", k_bytes(512, 176)),
            ("Q6_K", k_bytes(512, 210)),
        ] {
            let out = match fmt {
                "Q4_K" => dequantize_q4_k_tile(&bytes, 0, 512).unwrap(),
                "Q5_K" => dequantize_q5_k_tile(&bytes, 0, 512).unwrap(),
                _ => dequantize_q6_k_tile(&bytes, 0, 512).unwrap(),
            };
            assert_eq!(out.len(), 512);
            assert!(out.iter().all(|&v| v == 0.0), "{fmt} zero data nonzero");
        }
    }

    #[test]
    fn test_tile_sizes_and_offsets() {
        // Canonical geometry: exact sizes for aligned and mid-block starts
        // (rows begin mid-superblock when in_features % 256 != 0).
        let q4_k = k_bytes(1024, 144);
        assert_eq!(dequantize_q4_k_tile(&q4_k, 0, 512).unwrap().len(), 512);
        assert_eq!(dequantize_q4_k_tile(&q4_k, 64, 448).unwrap().len(), 448);
        assert_eq!(dequantize_q4_k_tile(&q4_k, 255, 2).unwrap().len(), 2);
        let q6_k = k_bytes(1280, 210); // covers elements up to 1280 (5 superblocks)
        assert_eq!(dequantize_q6_k_tile(&q6_k, 896, 300).unwrap().len(), 300);
        let q5_k = k_bytes(1024, 176);
        assert_eq!(dequantize_q5_k_tile(&q5_k, 128, 384).unwrap().len(), 384);
        let q4_0 = vec![0u8; 18 * 8];
        assert_eq!(dequantize_q4_0_tile(&q4_0, 0, 50).unwrap().len(), 50);
        assert_eq!(dequantize_q4_0_tile(&q4_0, 17, 31).unwrap().len(), 31);
    }

    #[test]
    fn test_offset_consistency() {
        // Overlapping windows must agree element-wise — catches coverage /
        // slicing off-by-ones independent of the decode formulas.
        let mut data = k_bytes(1024, 144);
        // Non-zero content: d=1.0 f16 in every superblock + varied qs.
        for blk in 0..4 {
            let base = blk * 144;
            data[base] = 0x00;
            data[base + 1] = 0x3C; // f16(1.0)
            for j in 0..128 {
                data[base + 16 + j] = ((j * 7 + blk) & 0xFF) as u8;
            }
        }
        let full = dequantize_q4_k_tile(&data, 0, 1024).unwrap();
        for &(start, len) in &[(64usize, 448usize), (255, 700), (512, 256)] {
            let win = dequantize_q4_k_tile(&data, start, len).unwrap();
            assert_eq!(win.len(), len);
            for (i, &v) in win.iter().enumerate() {
                assert!(
                    (v - full[start + i]).abs() < 1e-6,
                    "offset {start}+{i}: {} vs {}",
                    v,
                    full[start + i]
                );
            }
        }
    }

    #[test]
    fn test_short_data_fails_loudly() {
        // F-8: truncated payloads must error, not return zeros.
        let short = vec![0u8; 100]; // < one 144 B Q4_K superblock
        assert!(dequantize_q4_k_tile(&short, 0, 256).is_err());
        assert!(dequantize_q6_k_tile(&short, 0, 256).is_err());
        let short40 = vec![0u8; 10]; // < one 18 B Q4_0 block
        assert!(dequantize_q4_0_tile(&short40, 0, 32).is_err());
    }

    #[test]
    fn test_geometry_matches_ggml() {
        // Canonical sizes cited in F-10 / gguf_weight_loader static_asserts.
        assert_eq!(QuantDtype::Q4_0.block_bytes(), 18);
        assert_eq!(QuantDtype::Q4_1.block_bytes(), 20);
        assert_eq!(QuantDtype::Q8_0.block_bytes(), 34);
        assert_eq!(QuantDtype::Q4_K.block_bytes(), 144);
        assert_eq!(QuantDtype::Q5_K.block_bytes(), 176);
        assert_eq!(QuantDtype::Q6_K.block_bytes(), 210);
        // Real-file cross-check (qwen2.5-coder-1.5b Q4_K_M): attn_q
        // [1536x1536] Q4_K stored 1,327,104 B = 0.5625 B/elem = 144/256.
        let bpe = QuantDtype::Q4_K.bytes_per_element();
        assert!((bpe - 0.5625).abs() < 1e-6);
        // num_blocks uses canonical geometry now (K: /256, legacy: /32).
        assert_eq!(num_blocks(&QuantDtype::Q4_K, 256), 1);
        assert_eq!(num_blocks(&QuantDtype::Q4_K, 257), 2);
        assert_eq!(num_blocks(&QuantDtype::Q8_0, 32), 1);
    }

    #[test]
    fn test_q4_0_block_nonzero() {
        // scale = f16(1.0) = 0x3C00 LE; byte i holds nibbles (i, i) repeated.
        let mut data = vec![0u8; 18];
        data[0] = 0x00;
        data[1] = 0x3C;
        for i in 0..16 {
            data[2 + i] = (i as u8) << 4 | (i as u8);
        }
        let out = dequantize_q4_0_block(&data);
        // Element 0: low nibble of byte 0 = 0 → q = -8 → -8.0
        assert!((out[0] - (-8.0)).abs() < 1e-6, "got {}", out[0]);
        // Element 1: high nibble of byte 0 = 0 → -8.0
        assert!((out[1] - (-8.0)).abs() < 1e-6, "got {}", out[1]);
        // Element 2: low nibble of byte 1 = 1 → q = -7 → -7.0
        assert!((out[2] - (-7.0)).abs() < 1e-6, "got {}", out[2]);
    }
}
