//! GGUF weight loading with dequantization.
//!
//! Loads tensors from a GGUF file into memory, dequantizing Q4_0 and converting
//! F16/BF16 to f32. Returns a `GgufWeights` struct that can be fed directly into
//! the inference engine.
//!
//! ## Supported dtypes
//!
//! - F32 — passthrough
//! - F16 / BF16 — convert to f32
//! - Q4_0 — dequantize to f32 (32 elements per block)
//! - Q4_1 — dequantize to f32
//! - Q8_0 — dequantize to f32
//! - I8 / I16 / I32 / I64 — passthrough
//!

use std::collections::HashMap;
use std::path::Path;

use pesti_gguf::parser::{extract_tensor_bytes_from_path, parse_gguf};
use pesti_gguf::split::{SplitGguf, parse_gguf_split};
use pesti_gguf::types::{GgufDtype, GgufHeader, GgufTensorInfo};

use crate::dequantize::{
    dequantize_q4_0_ggml, dequantize_q4_1_ggml, dequantize_q5_0, dequantize_q5_1,
    dequantize_q8_0_ggml,
};
use crate::error::{Result, RunnerError};
use half::f16;

/// A loaded GGUF model's tensors in memory.
#[derive(Debug, Clone)]
pub struct GgufWeights {
    /// Parsed GGUF header with model config.
    pub header: GgufHeader,
    /// Tensor data: name → dequantized f32 bytes.
    pub tensors: HashMap<String, Vec<u8>>,
    /// Raw quantized tensor bytes (before dequantization).
    /// Used by QuantizedLinear for tile-by-tile dequantization.
    pub raw_tensors: HashMap<String, Vec<u8>>,
}

impl GgufWeights {
    /// Get the dtype name of a tensor (e.g., "Q4K_M", "F32").
    pub fn tensor_dtype(&self, name: &str) -> Option<String> {
        self.header.has_tensor(name).then(|| {
            let dtype = pesti_gguf::types::GgufDtype::from_u32(
                self.header
                    .tensors
                    .iter()
                    .find(|t| t.name == name)
                    .map(|t| t.dtype)
                    .unwrap_or(0),
            );
            format!("{:?}", dtype)
        })
    }

    /// Get the shape of a tensor as `(in_features, out_features)`.
    ///
    /// GGUF stores weight tensors as `[in_features, out_features]`.
    /// Returns `(0, 0)` if the tensor is not found or has wrong ndims.
    pub fn tensor_shape(&self, name: &str) -> (usize, usize) {
        self.header
            .tensors
            .iter()
            .find(|t| t.name == name)
            .and_then(|t| {
                if t.shape.len() >= 2 {
                    Some((t.shape[0] as usize, t.shape[1] as usize))
                } else {
                    None
                }
            })
            .unwrap_or((0, 0))
    }

    /// Get the full shape of a tensor as a slice of dimensions.
    /// Returns empty slice if not found.
    pub fn tensor_full_shape(&self, name: &str) -> &[u64] {
        self.header
            .tensors
            .iter()
            .find(|t| t.name == name)
            .map(|t| t.shape.as_slice())
            .unwrap_or(&[])
    }
}

/// Total memory footprint if every tensor were eagerly materialized as f32:
/// `(f32_bytes, stored_bytes)`. `f32_bytes` = Σ element_count × 4 (what
/// [`dequantize_tensor`] produces); `stored_bytes` = Σ on-disk payload size
/// (retained by [`load_gguf_weights`] alongside the f32 map).
pub fn estimate_eager_footprint_tensors(tensors: &[GgufTensorInfo]) -> Result<(u64, u64)> {
    let mut f32_total: u64 = 0;
    let mut stored_total: u64 = 0;
    for t in tensors {
        f32_total = f32_total
            .checked_add(t.element_count().saturating_mul(4))
            .ok_or_else(|| RunnerError::ModelLoad("f32 footprint estimate overflow".into()))?;
        stored_total = stored_total
            .checked_add(t.stored_size()?)
            .ok_or_else(|| RunnerError::ModelLoad("stored footprint estimate overflow".into()))?;
    }
    Ok((f32_total, stored_total))
}

/// [`estimate_eager_footprint_tensors`] over a parsed (split) GGUF.
pub fn estimate_eager_footprint(split: &SplitGguf) -> Result<(u64, u64)> {
    estimate_eager_footprint_tensors(&split.header.tensors)
}

/// MemAvailable from /proc/meminfo in bytes; None if unreadable (non-Linux).
fn available_ram_bytes() -> Option<u64> {
    let meminfo = std::fs::read_to_string("/proc/meminfo").ok()?;
    for line in meminfo.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            let kb: u64 = rest.trim().trim_end_matches("kB").trim().parse().ok()?;
            return Some(kb.saturating_mul(1024));
        }
    }
    None
}

/// Fail-fast guard against eager f32 materialization (stage 0c).
///
/// Loading a model whose f32 footprint exceeds available RAM gets OOM-killed
/// mid-load today — Qwen4-exp UD-Q2_K_XL measures 225 GB f32 (+28 GB raw
/// retained) vs 62 GB on jambo. Reject up front with a pointer to the
/// streaming design instead of dying in the tensor loop.
///
/// `retain_raw` adds the stored-bytes term ([`load_gguf_weights`] keeps raw
/// quantized payloads alongside the f32 map; `_f32_only` does not).
///
/// Escape hatch: `PESTI_ALLOW_BIG_LOAD=1` skips the check (e.g. when the
/// operator knows more memory will be free by load time, or has swap headroom).
fn guard_eager_materialization(split: &SplitGguf, retain_raw: bool) -> Result<()> {
    if std::env::var("PESTI_ALLOW_BIG_LOAD").as_deref() == Ok("1") {
        return Ok(());
    }
    let (f32_total, stored_total) = estimate_eager_footprint(split)?;
    let needed = if retain_raw {
        f32_total.saturating_add(stored_total)
    } else {
        f32_total
    };
    if let Some(avail) = available_ram_bytes() {
        if needed > avail {
            let raw_note = if retain_raw {
                format!(" + {:.1} GB raw retained", stored_total as f64 / 1e9)
            } else {
                String::new()
            };
            return Err(RunnerError::ModelLoad(format!(
                "eager f32 materialization needs {:.1} GB ({:.1} GB f32{raw_note}), \
                 only {:.1} GB available — this model requires the streaming/lazy load \
                 path (design: docs/spec-qwen4-native-reference.md §8; override: \
                 PESTI_ALLOW_BIG_LOAD=1)",
                needed as f64 / 1e9,
                f32_total as f64 / 1e9,
                avail as f64 / 1e9,
            )));
        }
        if needed.saturating_mul(2) > avail {
            tracing::warn!(
                needed_gb = needed as f64 / 1e9,
                available_gb = avail as f64 / 1e9,
                "eager materialization uses >50% of available RAM — expect page-cache pressure"
            );
        }
    }
    Ok(())
}

/// Load all tensors from a GGUF file into memory (split-aware).
///
/// Handles `-0000N-of-0000M` part sets transparently: each tensor is read
/// from the part that declares it, at that part's own data-section offset.
/// Non-split files behave exactly as before (single segment).
pub fn load_gguf_weights(gguf_path: &Path) -> Result<GgufWeights> {
    let split = parse_gguf_split(gguf_path)?;
    guard_eager_materialization(&split, true)?;
    let SplitGguf {
        mut header,
        segments,
        tensor_segments,
    } = split;
    let mut tensors = HashMap::with_capacity(header.tensors.len());
    let mut raw_tensors = HashMap::with_capacity(header.tensors.len());

    let tensor_infos = std::mem::take(&mut header.tensors);
    for (i, tensor) in tensor_infos.iter().enumerate() {
        let seg_idx = *tensor_segments.get(i).ok_or_else(|| {
            RunnerError::Gguf(pesti_gguf::GgufError::InvalidTensor(format!(
                "missing segment for tensor {}",
                tensor.name
            )))
        })? as usize;
        let segment = segments.get(seg_idx).ok_or_else(|| {
            RunnerError::Gguf(pesti_gguf::GgufError::InvalidTensor(format!(
                "segment {seg_idx} out of range"
            )))
        })?;
        let stored_size = tensor.stored_size()? as usize;
        let file_offset = segment.data_section_start.saturating_add(tensor.offset);
        let raw_data = extract_tensor_bytes_from_path(&segment.path, file_offset, stored_size)?;
        // Store raw quantized bytes for QuantizedLinear
        raw_tensors.insert(tensor.name.clone(), raw_data.clone());
        let dequantized = dequantize_tensor(tensor, &raw_data)?;
        tensors.insert(tensor.name.clone(), dequantized);
    }
    header.tensors = tensor_infos;

    Ok(GgufWeights {
        header,
        tensors,
        raw_tensors,
    })
}

/// Load all tensors as dequantized f32 **without** retaining the raw quantized
/// bytes (`raw_tensors` comes back empty).
///
/// Use when only f32 weights are needed (e.g. the native Qwen3.5 reference
/// forward): peak resident memory is the f32 map alone instead of f32 + raw,
/// which matters for multi-GB models on memory-constrained hosts.
pub fn load_gguf_weights_f32_only(gguf_path: &Path) -> Result<GgufWeights> {
    let split = parse_gguf_split(gguf_path)?;
    guard_eager_materialization(&split, false)?;
    let SplitGguf {
        mut header,
        segments,
        tensor_segments,
    } = split;
    let mut tensors = HashMap::with_capacity(header.tensors.len());

    let tensor_infos = std::mem::take(&mut header.tensors);
    for (i, tensor) in tensor_infos.iter().enumerate() {
        let seg_idx = *tensor_segments.get(i).ok_or_else(|| {
            RunnerError::Gguf(pesti_gguf::GgufError::InvalidTensor(format!(
                "missing segment for tensor {}",
                tensor.name
            )))
        })? as usize;
        let segment = segments.get(seg_idx).ok_or_else(|| {
            RunnerError::Gguf(pesti_gguf::GgufError::InvalidTensor(format!(
                "segment {seg_idx} out of range"
            )))
        })?;
        let stored_size = tensor.stored_size()? as usize;
        let file_offset = segment.data_section_start.saturating_add(tensor.offset);
        let raw_data = extract_tensor_bytes_from_path(&segment.path, file_offset, stored_size)?;
        let dequantized = dequantize_tensor(tensor, &raw_data)?;
        tensors.insert(tensor.name.clone(), dequantized);
    }
    header.tensors = tensor_infos;

    Ok(GgufWeights {
        header,
        tensors,
        raw_tensors: HashMap::new(),
    })
}

/// Load a single tensor from a GGUF file.
pub fn load_gguf_tensor(gguf_path: &Path, tensor_name: &str) -> Result<(GgufHeader, Vec<u8>)> {
    let header = parse_gguf(gguf_path)?;
    let tensor = header
        .tensors
        .iter()
        .find(|t| t.name == tensor_name)
        .ok_or_else(|| {
            RunnerError::Gguf(pesti_gguf::GgufError::InvalidTensor(format!(
                "tensor '{tensor_name}' not found in file"
            )))
        })?;

    let stored_size = tensor.stored_size()? as usize;
    let file_offset = header.data_section_start + tensor.offset;
    let raw_data = extract_tensor_bytes_from_path(gguf_path, file_offset, stored_size)?;
    let dequantized = dequantize_tensor(tensor, &raw_data)?;

    Ok((header, dequantized))
}

/// Dequantize tensor data to f32 bytes based on GGUF dtype.
fn dequantize_tensor(tensor: &GgufTensorInfo, raw_data: &[u8]) -> Result<Vec<u8>> {
    let dtype = GgufDtype::from_u32(tensor.dtype);
    let claimed_element_count = tensor.element_count() as usize;

    // Detect dtype mismatch: reverse inference for K-family and IQ quant types
    let (inferred_dtype, inferred_element_count) = if matches!(
        dtype,
        GgufDtype::Q4_K
            | GgufDtype::Q5_K
            | GgufDtype::Q6_K
            | GgufDtype::Q8_K
            | GgufDtype::Q2_K
            | GgufDtype::Q3_K
            | GgufDtype::IQ3_XXS
            | GgufDtype::IQ3_S
            | GgufDtype::IQ4_XS
            | GgufDtype::IQ4_NL
    ) {
        // For K/IQ-family, use the claimed dtype but recalculate element count from data size.
        // Canonical ggml block sizes (bytes per block), from ggml-common.h
        // static_asserts: Q2_K=84, Q3_K=110, Q4_K=144, Q5_K=176, Q6_K=210, Q8_K=292;
        // IQ3_XXS=98/256, IQ3_S=110/256, IQ4_XS=136/256, IQ4_NL=18/32.
        let (block_size, elements_per_block) = match dtype {
            // All Q4_K variants share the block_q4_K layout (144 B / 256 elem)
            GgufDtype::Q4_K => (144, 256),
            GgufDtype::Q5_K => (176, 256),
            GgufDtype::Q6_K => (210, 256),
            GgufDtype::Q8_K => (292, 256),
            GgufDtype::Q2_K => (84, 256),
            GgufDtype::Q3_K => (110, 256),
            GgufDtype::IQ3_XXS => (98, 256),
            GgufDtype::IQ3_S => (110, 256),
            GgufDtype::IQ4_XS => (136, 256),
            GgufDtype::IQ4_NL => (18, 32),
            // Non-K/IQ-family quant types - shouldn't reach here but just in case
            _ => return dequantize_tensor(tensor, raw_data),
        };

        let num_blocks = raw_data.len() / block_size;
        let inferred_count = num_blocks * elements_per_block;

        // Use inferred count from actual data size for K/IQ-family types
        // This handles GGUF files with incorrect tensor shape claims
        tracing::debug!(
            tensor = %tensor.name,
            inferred = inferred_count,
            claimed = claimed_element_count,
            "K/IQ-family — using inferred element count: {} blocks × {} elem/block",
            num_blocks, elements_per_block
        );
        (dtype, inferred_count)
    } else {
        // Non-K-family types - use claimed values
        (dtype, claimed_element_count)
    };

    tracing::debug!(
        tensor = %tensor.name,
        dtype = ?dtype,
        elements = claimed_element_count,
        bytes = raw_data.len(),
        "Dequantizing tensor"
    );
    if inferred_dtype != dtype || inferred_element_count != claimed_element_count {
        tracing::warn!(
            inferred_dtype = ?inferred_dtype,
            inferred_elements = inferred_element_count,
            claimed_dtype = ?dtype,
            claimed_elements = claimed_element_count,
            "Dtype/element count mismatch — using inferred values from data size"
        );
    }

    match inferred_dtype {
        GgufDtype::F32 => Ok(raw_data.to_vec()),
        GgufDtype::F16 => {
            let f32_data = half_f32(raw_data);
            Ok(f32_data.into_iter().flat_map(|v| v.to_le_bytes()).collect())
        }
        GgufDtype::BF16 => {
            let f32_data = bf16_f32(raw_data);
            Ok(f32_data.into_iter().flat_map(|v| v.to_le_bytes()).collect())
        }
        GgufDtype::Q4_0 => {
            let dequantized = dequantize_q4_0_ggml(raw_data, inferred_element_count)
                .map_err(|e| RunnerError::Dequant(tensor.name.clone(), e.to_string()))?;
            Ok(dequantized
                .into_iter()
                .flat_map(|v| v.to_le_bytes())
                .collect())
        }
        GgufDtype::Q4_1 => {
            let dequantized = dequantize_q4_1_ggml(raw_data, inferred_element_count)
                .map_err(|e| RunnerError::Dequant(tensor.name.clone(), e.to_string()))?;
            Ok(dequantized
                .into_iter()
                .flat_map(|v| v.to_le_bytes())
                .collect())
        }
        GgufDtype::Q5_0 => {
            let dequantized = dequantize_q5_0(raw_data, inferred_element_count)
                .map_err(|e| RunnerError::Dequant(tensor.name.clone(), e.to_string()))?;
            Ok(dequantized
                .into_iter()
                .flat_map(|v| v.to_le_bytes())
                .collect())
        }
        GgufDtype::Q5_1 => {
            let dequantized = dequantize_q5_1(raw_data, inferred_element_count)
                .map_err(|e| RunnerError::Dequant(tensor.name.clone(), e.to_string()))?;
            Ok(dequantized
                .into_iter()
                .flat_map(|v| v.to_le_bytes())
                .collect())
        }
        GgufDtype::Q8_0 => {
            let dequantized = dequantize_q8_0_ggml(raw_data, inferred_element_count)
                .map_err(|e| RunnerError::Dequant(tensor.name.clone(), e.to_string()))?;
            Ok(dequantized
                .into_iter()
                .flat_map(|v| v.to_le_bytes())
                .collect())
        }
        GgufDtype::Q2_K => {
            let dequantized = dequantize_q2_k(raw_data, inferred_element_count)
                .map_err(|e| RunnerError::Dequant(tensor.name.clone(), e.to_string()))?;
            Ok(dequantized
                .into_iter()
                .flat_map(|v| v.to_le_bytes())
                .collect())
        }
        GgufDtype::Q3_K => {
            let dequantized = dequantize_q3_k(raw_data, inferred_element_count)
                .map_err(|e| RunnerError::Dequant(tensor.name.clone(), e.to_string()))?;
            Ok(dequantized
                .into_iter()
                .flat_map(|v| v.to_le_bytes())
                .collect())
        }
        GgufDtype::Q4_K => {
            let dequantized = dequantize_q4_k(raw_data, inferred_element_count)
                .map_err(|e| RunnerError::Dequant(tensor.name.clone(), e.to_string()))?;
            Ok(dequantized
                .into_iter()
                .flat_map(|v| v.to_le_bytes())
                .collect())
        }
        GgufDtype::Q5_K => {
            let dequantized = dequantize_q5_k(raw_data, inferred_element_count)
                .map_err(|e| RunnerError::Dequant(tensor.name.clone(), e.to_string()))?;
            Ok(dequantized
                .into_iter()
                .flat_map(|v| v.to_le_bytes())
                .collect())
        }
        GgufDtype::Q6_K => {
            let dequantized = dequantize_q6_k(raw_data, inferred_element_count)
                .map_err(|e| RunnerError::Dequant(tensor.name.clone(), e.to_string()))?;
            Ok(dequantized
                .into_iter()
                .flat_map(|v| v.to_le_bytes())
                .collect())
        }
        GgufDtype::Q8_K => {
            let dequantized = dequantize_q8_k(raw_data, inferred_element_count)
                .map_err(|e| RunnerError::Dequant(tensor.name.clone(), e.to_string()))?;
            Ok(dequantized
                .into_iter()
                .flat_map(|v| v.to_le_bytes())
                .collect())
        }
        // IQ-family (stage 0b): pure-Rust ports of llama.cpp master's
        // dequantize_row_iq* — bit-exact vs the C reference harness.
        GgufDtype::IQ3_XXS => Ok(crate::iq_dequant::dequantize_iq3_xxs(raw_data)
            .map_err(|e| RunnerError::Dequant(tensor.name.clone(), e.to_string()))?
            .into_iter()
            .flat_map(|v| v.to_le_bytes())
            .collect()),
        GgufDtype::IQ3_S => Ok(crate::iq_dequant::dequantize_iq3_s(raw_data)
            .map_err(|e| RunnerError::Dequant(tensor.name.clone(), e.to_string()))?
            .into_iter()
            .flat_map(|v| v.to_le_bytes())
            .collect()),
        GgufDtype::IQ4_XS => Ok(crate::iq_dequant::dequantize_iq4_xs(raw_data)
            .map_err(|e| RunnerError::Dequant(tensor.name.clone(), e.to_string()))?
            .into_iter()
            .flat_map(|v| v.to_le_bytes())
            .collect()),
        GgufDtype::IQ4_NL => Ok(crate::iq_dequant::dequantize_iq4_nl(raw_data)
            .map_err(|e| RunnerError::Dequant(tensor.name.clone(), e.to_string()))?
            .into_iter()
            .flat_map(|v| v.to_le_bytes())
            .collect()),
        GgufDtype::I8 | GgufDtype::I16 | GgufDtype::I32 | GgufDtype::I64 => Ok(raw_data.to_vec()),
        GgufDtype::Unknown(_) => Err(RunnerError::Gguf(pesti_gguf::GgufError::Io(format!(
            "Unknown GGUF dtype {} for tensor '{}'",
            tensor.dtype, tensor.name
        )))),
        _ => Err(RunnerError::Gguf(pesti_gguf::GgufError::Io(format!(
            "Unsupported GGUF dtype {} for tensor '{}'",
            tensor.dtype, tensor.name
        )))),
    }
}

// ── K-family dequantization implementations ─────────────────────────

// Canonical ggml K-quant dequantizers (256-element super-blocks).
// Ported from llama.cpp ggml/src/ggml-quants.c (dequantize_row_qX_K) and
// ggml/src/ggml-common.h block layouts. Every K-quant block holds QK_K = 256
// elements. Block byte sizes: Q2_K=84, Q3_K=110, Q4_K=144, Q5_K=176, Q6_K=210,
// Q8_K=292.
//
// NOTE on offsets: the C reference advances pointers (q, ql, qh, sc) each
// iteration. Here we fold those advances into explicit byte offsets so the
// Rust slices stay fixed. `chunk` indexes the 128- (or 64-) element sub-blocks
// within a 256-element super-block.

/// Extract a 6-bit scale and 6-bit min from the 12-byte K-scale field.
/// Mirrors ggml `get_scale_min_k4`.
pub(crate) fn get_scale_min_k4(j: usize, scales: &[u8]) -> (u8, u8) {
    if j < 4 {
        (scales[j] & 63, scales[j + 4] & 63)
    } else {
        (
            (scales[j + 4] & 0x0F) | (((scales[j - 4] >> 6) & 0x03) << 4),
            (scales[j + 4] >> 4) | (((scales[j] >> 6) & 0x03) << 4),
        )
    }
}

fn dequantize_q2_k(data: &[u8], element_count: usize) -> Result<Vec<f32>> {
    // block_q2_K (84 B / 256 elem):
    //   [0..16)   scales[16]  (4-bit scale + 4-bit min per 16-elem group)
    //   [16..80)  qs[64]      (2-bit quants)
    //   [82..84)  d (f16)
    //   [84..86)  dmin (f16)
    const BLOCK: usize = 84;
    const ELEM: usize = 256;
    let num_blocks = element_count / ELEM;
    let remaining = element_count % ELEM;
    let expected = num_blocks * BLOCK + if remaining > 0 { BLOCK } else { 0 };
    if data.len() < expected {
        return Err(RunnerError::Gguf(pesti_gguf::GgufError::Io(format!(
            "Q2K data too small: got {} bytes, need {}",
            data.len(),
            expected
        ))));
    }

    let dequant_block = |base: usize, limit: usize, out: &mut Vec<f32>| {
        let scales = &data[base..base + 16];
        let qs = &data[base + 16..base + 80];
        let d = f16_to_f32(&data[base + 82..base + 84]);
        let dmin = f16_to_f32(&data[base + 84..base + 86]);
        for chunk in 0..2 {
            let qs_base = chunk * 32;
            let sc_base = chunk * 8;
            let mut shift = 0usize;
            for j in 0..4 {
                let sc = scales[sc_base + 2 * j];
                let dl = d * (sc & 0x0F) as f32;
                let ml = dmin * (sc >> 4) as f32;
                for l in 0..16 {
                    if chunk * 128 + l < limit {
                        out.push(dl * ((qs[qs_base + l] >> shift) & 0x03) as f32 - ml);
                    }
                }
                let sc = scales[sc_base + 2 * j + 1];
                let dl = d * (sc & 0x0F) as f32;
                let ml = dmin * (sc >> 4) as f32;
                for l in 0..16 {
                    if chunk * 128 + 16 + l < limit {
                        out.push(dl * ((qs[qs_base + 16 + l] >> shift) & 0x03) as f32 - ml);
                    }
                }
                shift += 2;
            }
        }
    };

    let mut result = Vec::with_capacity(element_count);
    for b in 0..num_blocks {
        dequant_block(b * BLOCK, ELEM, &mut result);
    }
    if remaining > 0 {
        dequant_block(num_blocks * BLOCK, remaining, &mut result);
    }
    Ok(result)
}

fn dequantize_q3_k(data: &[u8], element_count: usize) -> Result<Vec<f32>> {
    // block_q3_K (110 B / 256 elem):
    //   [0..32)   hmask[32]   (high bit per element, global)
    //   [32..96)  qs[64]      (2-bit low quants)
    //   [96..108) scales[12]  (6-bit scales, packed)
    //   [108..110) d (f16)
    const BLOCK: usize = 110;
    const ELEM: usize = 256;
    let num_blocks = element_count / ELEM;
    let remaining = element_count % ELEM;
    let expected = num_blocks * BLOCK + if remaining > 0 { BLOCK } else { 0 };
    if data.len() < expected {
        return Err(RunnerError::Gguf(pesti_gguf::GgufError::Io(format!(
            "Q3K data too small: got {} bytes, need {}",
            data.len(),
            expected
        ))));
    }

    let kmask1: u32 = 0x0303_0303;
    let kmask2: u32 = 0x0F0F_0F0F;

    let dequant_block = |base: usize, limit: usize, out: &mut Vec<f32>| {
        let d_all = f16_to_f32(&data[base + 108..base + 110]);
        let hmask = &data[base..base + 32];
        let qs = &data[base + 32..base + 96];
        let scales_raw = &data[base + 96..base + 108];

        // Decode 16 six-bit scales from the 12-byte packed field.
        // The C reference does `memcpy(aux, scales, 12)` into a `uint32_t aux[4]`,
        // so only the first 12 bytes (aux[0..3]) are read; aux[3] is overwritten
        // before use. We mirror that: read 12 bytes, leave aux[3] = 0.
        let mut aux = [0u32; 4];
        for i in 0..3 {
            aux[i] = u32::from_le_bytes([
                scales_raw[4 * i],
                scales_raw[4 * i + 1],
                scales_raw[4 * i + 2],
                scales_raw[4 * i + 3],
            ]);
        }
        let tmp = aux[2];
        aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
        aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
        aux[0] = (aux[0] & kmask2) | ((tmp & kmask1) << 4);
        aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
        let mut scales = [0i8; 16];
        for i in 0..4 {
            let bytes = aux[i].to_le_bytes();
            for k in 0..4 {
                scales[4 * i + k] = bytes[k] as i8;
            }
        }

        for chunk in 0..2 {
            let qs_base = chunk * 32;
            let sc_base = chunk * 8;
            let mut shift = 0usize;
            let mut m: u8 = 1 << (chunk * 4);
            for j in 0..4 {
                let dl = d_all * (scales[sc_base + 2 * j] as f32 - 32.0);
                for l in 0..16 {
                    if chunk * 128 + l < limit {
                        let q = ((qs[qs_base + l] >> shift) & 0x03) as i8;
                        let hb = if hmask[l] & m != 0 { 0 } else { 4 };
                        out.push(dl * (q - hb) as f32);
                    }
                }
                let dl = d_all * (scales[sc_base + 2 * j + 1] as f32 - 32.0);
                for l in 0..16 {
                    if chunk * 128 + 16 + l < limit {
                        let q = ((qs[qs_base + 16 + l] >> shift) & 0x03) as i8;
                        let hb = if hmask[16 + l] & m != 0 { 0 } else { 4 };
                        out.push(dl * (q - hb) as f32);
                    }
                }
                shift += 2;
                m <<= 1;
            }
        }
    };

    let mut result = Vec::with_capacity(element_count);
    for b in 0..num_blocks {
        dequant_block(b * BLOCK, ELEM, &mut result);
    }
    if remaining > 0 {
        dequant_block(num_blocks * BLOCK, remaining, &mut result);
    }
    Ok(result)
}

// ============================================================================
// AVX2 K-quant block decoders (2026-12-28)
// ============================================================================
//
// q4_k/q6_k block dequantization accounted for ~56% of native decode time
// (perf record 2026-12-27: q4_k 42.5% + q6_k 13.4%). Dequant is a per-element
// lane-independent transform — each output f32 is a fixed IEEE op sequence on
// one quantized value and two broadcast constants — so the AVX2 variants here
// mirror the scalar op sequences exactly (separate mul/sub, no FMA
// contraction; identical conversion points) and are bit-identical lane-for-
// lane. Parity is gated by unit tests (random + structured blocks, exact
// equality) and by the numpy golden vectors in tests/k_quant_golden.rs, which
// flow through this dispatch.
//
// The scalar decoders remain the reference for non-AVX2 hosts and partial
// blocks (limit < 256). Dispatch lives in q4_k_dequant_block /
// q6_k_dequant_block and is hoisted into the dequantize_q{4,6}_k_blocks
// loops so the per-block check stays off the hot tile path.

/// True once per process if this CPU supports AVX2 (cached cpuid).
#[cfg(target_arch = "x86_64")]
fn avx2_supported() -> bool {
    use std::sync::OnceLock;
    static SUPPORTED: OnceLock<bool> = OnceLock::new();
    *SUPPORTED.get_or_init(|| std::arch::is_x86_feature_detected!("avx2"))
}

/// True once per process if this CPU supports AVX2+FMA (cached cpuid).
#[cfg(target_arch = "x86_64")]
fn avx2_fma_supported() -> bool {
    use std::sync::OnceLock;
    static SUPPORTED: OnceLock<bool> = OnceLock::new();
    *SUPPORTED.get_or_init(|| {
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
    })
}

/// Quantized-GEMM dot products route through the AVX2+FMA kernel by default.
/// `PESTI_SIMD_DOT=0` opts back out to the scalar sequential reference.
///
/// The default flipped on 2026-12-28 after measurement (CONFORMANCE.md "SIMD
/// dot"): 1.74× decode / 4.1× short-prompt prefill, and zero drift — native
/// output token-identical to both the scalar path and the llama.cpp FFI arm at
/// every budget/prompt tested (8/16 on a 570-token prompt, 64 short).
///
/// The escape hatch stays because the vector path changes accumulation order
/// twice over (lane-split partial sums combined at the end; FMA's single
/// rounding per element), so it is NOT bit-identical to scalar sequential —
/// bit-exact A/B work against the historical reference sets PESTI_SIMD_DOT=0.
/// Non-AVX2+FMA hosts fall back to scalar regardless of env.
pub(crate) fn simd_dot_enabled() -> bool {
    use std::sync::OnceLock;
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("PESTI_SIMD_DOT").as_deref() != Ok("0"))
}

/// Dot product of two equal-length f32 slices. On an AVX2+FMA host this is the
/// vector kernel by default (NOT bit-identical to scalar — see
/// [`simd_dot_enabled`]); with PESTI_SIMD_DOT=0, or on hosts without AVX2+FMA,
/// it is the scalar sequential reference, which callers may rely on for
/// bit-exactness.
pub(crate) fn dot_product(x: &[f32], w: &[f32]) -> f32 {
    debug_assert_eq!(x.len(), w.len());
    #[cfg(target_arch = "x86_64")]
    if simd_dot_enabled() && avx2_fma_supported() {
        return unsafe { dot_avx2::dot_f32_avx2(x, w) };
    }
    let mut dot = 0.0f32;
    for i in 0..x.len() {
        dot += x[i] * w[i];
    }
    dot
}

/// AVX2+FMA f32 dot product for the quantized GEMM hot loop (see
/// [`simd_dot_enabled`] for why it is env-gated and not bit-identical).
#[cfg(target_arch = "x86_64")]
mod dot_avx2 {
    use std::arch::x86_64::*;

    #[inline(always)]
    unsafe fn hsum256(v: __m256) -> f32 {
        // v = [v0..v7]: fold the 128-bit halves, then adjacent pairs, then
        // lane0 + lane1. Shuffle immediates: 0x4E swaps 128-bit halves,
        // 0x55 broadcasts lane 1.
        unsafe {
            let lo = _mm256_castps256_ps128(v);
            let hi = _mm256_extractf128_ps::<1>(v);
            let s = _mm_add_ps(lo, hi); // [v0+v4, v1+v5, v2+v6, v3+v7]
            let swapped = _mm_shuffle_ps::<0x4E>(s, s); // [v2+v6, v3+v7, v0+v4, v1+v5]
            let pairwise = _mm_add_ps(s, swapped); // lanes 0/1 hold the two half-sums
            let total = _mm_add_ss(pairwise, _mm_shuffle_ps::<0x55>(pairwise, pairwise));
            _mm_cvtss_f32(total)
        }
    }

    /// 8-wide FMA dot product: two vector accumulators (16 elements/iter) to
    /// hide vfmadd latency across the two FMA ports. Accumulation order is
    /// lane-split — NOT bit-identical to scalar sequential accumulation.
    /// Tail (< 8 elements) runs scalar after the vector sum. Caller must have
    /// verified avx2+fma support.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn dot_f32_avx2(x: &[f32], w: &[f32]) -> f32 {
        unsafe {
            let n = x.len().min(w.len());
            let mut acc0 = _mm256_setzero_ps();
            let mut acc1 = _mm256_setzero_ps();
            let mut i = 0;
            while i + 16 <= n {
                acc0 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(x.as_ptr().add(i)),
                    _mm256_loadu_ps(w.as_ptr().add(i)),
                    acc0,
                );
                acc1 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(x.as_ptr().add(i + 8)),
                    _mm256_loadu_ps(w.as_ptr().add(i + 8)),
                    acc1,
                );
                i += 16;
            }
            while i + 8 <= n {
                acc0 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(x.as_ptr().add(i)),
                    _mm256_loadu_ps(w.as_ptr().add(i)),
                    acc0,
                );
                i += 8;
            }
            let mut sum = hsum256(_mm256_add_ps(acc0, acc1));
            while i < n {
                sum += x[i] * w[i];
                i += 1;
            }
            sum
        }
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod dot_avx2_tests {
    use super::{avx2_fma_supported, dot_avx2};

    /// Deterministic xorshift64* — same family as the k-quant parity tests.
    struct Rng(u64);
    impl Rng {
        fn next_u32(&mut self) -> u32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 32) as u32
        }
    }

    /// The vector kernel must track the scalar sequential reference within
    /// accumulated-rounding tolerance (lane-split order + FMA single-rounding
    /// differ by ~n*eps relative). NOT a bit-identity gate — that contract
    /// belongs to the dequant kernels, where it holds exactly.
    #[test]
    fn dot_f32_avx2_tracks_scalar_within_tolerance() {
        let mut rng = Rng(0x5EED_DADA_1234_5678);
        for len in [0usize, 1, 7, 8, 9, 63, 512, 513] {
            let x: Vec<f32> = (0..len)
                .map(|_| rng.next_u32() as f64 / u32::MAX as f64 * 4.0 - 2.0)
                .map(|v| v as f32)
                .collect();
            let w: Vec<f32> = (0..len)
                .map(|_| rng.next_u32() as f64 / u32::MAX as f64 * 4.0 - 2.0)
                .map(|v| v as f32)
                .collect();

            let mut scalar = 0.0f32;
            for i in 0..len {
                scalar += x[i] * w[i];
            }

            if !avx2_fma_supported() {
                continue;
            }
            let vec = unsafe { dot_avx2::dot_f32_avx2(&x, &w) };
            let scale = scalar.abs().max(1.0);
            assert!(
                (vec - scalar).abs() <= 1e-4 * scale,
                "len {len}: vector {vec} vs scalar {scalar}"
            );
        }
    }
}

// ============================================================================
// int8 GEMV for decode (m=1): q4_K/q6_K weights × int8-quantized activations.
//
// Motivation (perf record 2026-12-28): the f32 dot kernel runs at ~77% of its
// L1 load-bandwidth ceiling — 8 bytes loaded per MAC (weight f32 + activation
// f32). An int8 path loads 2 bytes per MAC via `_mm256_maddubs_epi16` and
// consumes q4_K weight BYTES directly, eliminating the per-token dequant pass
// and its f32 tile materialization entirely. This mirrors the design of
// llama.cpp's ggml_gemv_q4_K_8x8_q8_K — the kernel class that lets FFI run
// 35-42 tok/s decode on hardware where pesti's f32 path ran ~19.
//
// Math per 32-element sub-block s (q4_K: value = A_s·q − B_s with
// A_s = d·sc_s, B_s = dmin·m_s, q the unsigned nibble):
//
//   Σ_i w_i·x_i  ≈  A_s·sx·p − B_s·sx·t
//   p = Σ q_i·nx_i   (exact i32; |p| ≤ 15·127·32 = 60960)
//   t = Σ nx_i       (per activation block, shared across all output rows)
//
// where x_i ≈ sx·nx_i is the int8 quantization of the activation. Requires
// k % 32 == 0 so row-local activation blocks align with q4_K sub-blocks
// (rows then never straddle a sub-block boundary). The bias term needs only
// the block sums t — one cheap pass per GEMM call, reused by every row.
//
// Q6_K (same design class, symmetric — value = d·s_g·(q − 32) with q the
// unsigned 6-bit code and s_g an int8 scale per 16-element group; block
// layout ql[128]/qh[64]/scales[16]/d at +208):
//
//   Σ_i w_i·x_i  ≈  d·sx·[ s_a·(p_a − 32·t_a) + s_b·(p_b − 32·t_b) ]
//
// per 32-element activation block, where (p_a, t_a) / (p_b, t_b) are the
// exact integer dot / activation sums over the block's two 16-element
// halves. Q6_K's scale groups are 16 wide, so activations keep the SAME
// 32-element quantization blocks as q4_K but carry per-half sums; the
// zero-point (−32) folds into t exactly like q4_K's B_s term.
//
// Numerics: NOT bit-identical to the f32 path — activations carry int8
// quantization error (~0.5% relative per element at per-32 absmax scaling),
// the same approximation llama.cpp's q8_K GEMV makes. Default ON after a
// 9-configuration A/B battery (IDs + texts IDENTICAL vs FFI); PESTI_INT8_GEMV=0
// opts out back to the f32 reference path. AVX2 and scalar kernels compute the
// same exact integer partials in the same f32 order, so they agree to rounding.
// ============================================================================

/// Env gate for the int8 decode GEMV: default ON, `PESTI_INT8_GEMV=0` opts out.
/// Flipped default-on after the A/B conformance battery: token IDs + full texts
/// IDENTICAL vs llama.cpp FFI across 9 configurations (budgets 8/16/32/64/128 ×
/// short and ~570-token prompts) — activation quantization error flipped zero
/// tokens. This path changes the error class (activations carry int8
/// quantization error — the same approximation llama.cpp's q8_K GEMV makes),
/// not just accumulation order; the f32 path remains available via the opt-out.
pub(crate) fn int8_gemv_enabled() -> bool {
    use std::sync::OnceLock;
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("PESTI_INT8_GEMV").as_deref() != Ok("0"))
}

/// Full call-site gate: single token (m=1), K-quant weights with an int8 GEMV
/// kernel (Q4_K, Q6_K), k a multiple of 32, env enabled, AVX2 host.
pub(crate) fn int8_gemv_usable(m: usize, k: usize, dtype_supported: bool) -> bool {
    m == 1 && dtype_supported && k % 32 == 0 && int8_gemv_enabled() && avx2_supported()
}

/// One output row of the q4_K GEMV against pre-quantized activations.
/// Dispatches to the AVX2 kernel on capable hosts, scalar reference otherwise.
pub(crate) fn gemv_q4k_row(
    raw: &[u8],
    k: usize,
    o: usize,
    nx: &[i8],
    act_scales: &[f32],
    act_sums: &[i32],
) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if avx2_supported() {
        return unsafe { gemv_i8_avx2::gemv_q4k_row_avx2(raw, k, o, nx, act_scales, act_sums) };
    }
    gemv_i8::gemv_q4k_row_scalar(raw, k, o, nx, act_scales, act_sums)
}

/// One output row of the Q6_K GEMV against pre-quantized activations.
/// `half_sums` carries per-16-element activation sums (Q6_K scale groups are
/// 16 wide). Dispatches to the AVX2 kernel on capable hosts, scalar reference
/// otherwise.
pub(crate) fn gemv_q6k_row(
    raw: &[u8],
    k: usize,
    o: usize,
    nx: &[i8],
    act_scales: &[f32],
    half_sums: &[i32],
) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if avx2_supported() {
        return unsafe { gemv_i8_avx2::gemv_q6k_row_avx2(raw, k, o, nx, act_scales, half_sums) };
    }
    gemv_i8::gemv_q6k_row_scalar(raw, k, o, nx, act_scales, half_sums)
}

/// Portable int8 GEMV pieces: activation quantization + scalar reference kernel.
pub(crate) mod gemv_i8 {
    /// Geometry of row-local 32-element block `j` of output row `o`:
    /// (superblock index, qs chunk within the superblock, nibble half,
    /// global sub-block index). Requires k % 32 == 0 so a block never straddles
    /// a q4_K sub-block boundary. Derived from the layout the dequant decoders
    /// consume: element e_local of a superblock lives in qs chunk e_local/64,
    /// nibble half (e_local%64)/32, at byte chunk*32 + (e_local%32).
    #[inline]
    pub(crate) fn block_geom(o: usize, k: usize, j: usize) -> (usize, usize, usize, usize) {
        let g0 = o * k + j * 32; // first flat element of the block (multiple of 32)
        let sb = g0 / 256;
        let e_local = g0 % 256;
        (sb, e_local / 64, (e_local % 64) / 32, g0 / 32)
    }

    /// Quantize activations in 32-element blocks (aligned with q4_K sub-blocks):
    /// per-block absmax → scale, int8 values clamped to ±127. Also returns the
    /// per-block sum of the int8 values — the q4_K bias term (−B_s·Σx) needs it
    /// and it is shared across all output rows of the GEMV.
    pub fn quantize_activations_i8(x: &[f32]) -> (Vec<i8>, Vec<f32>, Vec<i32>) {
        debug_assert!(x.len() % 32 == 0);
        let nb = x.len() / 32;
        let mut nx = vec![0i8; x.len()];
        let mut scales = vec![0f32; nb];
        let mut sums = vec![0i32; nb];
        for j in 0..nb {
            let blk = &x[j * 32..(j + 1) * 32];
            let absmax = blk.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            // All-zero block: every nx is 0 regardless of scale; keep 1.0 to
            // avoid a division by zero producing NaN.
            let scale = if absmax > 0.0 { absmax / 127.0 } else { 1.0 };
            let mut sum = 0i32;
            for (i, &v) in blk.iter().enumerate() {
                let q = (v / scale).round().clamp(-127.0, 127.0) as i8;
                nx[j * 32 + i] = q;
                sum += q as i32;
            }
            scales[j] = scale;
            sums[j] = sum;
        }
        (nx, scales, sums)
    }

    /// Scalar reference kernel — also the path for non-AVX2 hosts. Mirrors the
    /// AVX2 kernel's math and f32 accumulation order exactly (integer partials
    /// are exact in both), so the two agree to rounding.
    pub fn gemv_q4k_row_scalar(
        raw: &[u8],
        k: usize,
        o: usize,
        nx: &[i8],
        act_scales: &[f32],
        act_sums: &[i32],
    ) -> f32 {
        let nb = k / 32;
        debug_assert_eq!(nx.len(), k);
        debug_assert_eq!(act_scales.len(), nb);
        debug_assert_eq!(act_sums.len(), nb);
        let mut acc = 0.0f32;
        for j in 0..nb {
            let (sb, chunk, sub, s_idx) = block_geom(o, k, j);
            let hdr = sb * 144;
            let d = super::f16_to_f32(&raw[hdr..hdr + 2]);
            let dmin = super::f16_to_f32(&raw[hdr + 2..hdr + 4]);
            let (sc, m) = super::get_scale_min_k4(s_idx % 8, &raw[hdr + 4..hdr + 16]);
            let a_s = d * sc as f32;
            let b_s = dmin * m as f32;
            let qs_base = hdr + 16 + chunk * 32;
            let nx_base = j * 32;
            let mut p = 0i32;
            for g in 0..32 {
                let byte = raw[qs_base + g];
                let q = if sub == 0 { byte & 0x0F } else { byte >> 4 } as i32;
                p += q * nx[nx_base + g] as i32;
            }
            let sx = act_scales[j];
            acc += (a_s * sx) * p as f32 - (b_s * sx) * act_sums[j] as f32;
        }
        acc
    }

    /// Q6_K variant of [`quantize_activations_i8`]: activations are quantized
    /// in the SAME 32-element blocks (identical error class to the q4_K path —
    /// same absmax scaling, same clamp), but sums are reported per 16-element
    /// half. Q6_K's scale groups are 16 elements wide, so the zero-point term
    /// −32·Σx must be split at group boundaries inside each 32-element block.
    pub fn quantize_activations_i8_q6k(x: &[f32]) -> (Vec<i8>, Vec<f32>, Vec<i32>) {
        debug_assert!(x.len() % 32 == 0);
        let nb = x.len() / 32;
        let mut nx = vec![0i8; x.len()];
        let mut scales = vec![0f32; nb];
        let mut half_sums = vec![0i32; nb * 2];
        for j in 0..nb {
            let blk = &x[j * 32..(j + 1) * 32];
            let absmax = blk.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            // All-zero block: keep 1.0 to avoid a division by zero producing
            // NaN (same convention as the 32-sum variant).
            let scale = if absmax > 0.0 { absmax / 127.0 } else { 1.0 };
            let mut sums = [0i32; 2];
            for (i, &v) in blk.iter().enumerate() {
                let q = (v / scale).round().clamp(-127.0, 127.0) as i8;
                nx[j * 32 + i] = q;
                sums[i / 16] += q as i32;
            }
            scales[j] = scale;
            half_sums[2 * j] = sums[0];
            half_sums[2 * j + 1] = sums[1];
        }
        (nx, scales, half_sums)
    }

    /// Scalar reference kernel for Q6_K — mirrors the AVX2 kernel's math and
    /// f32 accumulation order exactly (integer partials are exact in both),
    /// so the two agree to rounding.
    ///
    /// Geometry: with k % 32 == 0, a 32-element activation block always
    /// aligns with one 32-element region of one 128-element chunk inside a
    /// superblock (regions cycle 0..4 per chunk; chunks 0..2 per superblock).
    /// Each region spans TWO Q6_K scale groups (16 elements each) — hence the
    /// pa/pb split and the per-half sums. Element layout within a region (from
    /// the dequant decoders): ql run = chunk*64 + (region&1)*32, low nibble
    /// for regions 0/1 and high for 2/3; qh byte l holds region r's upper two
    /// bits at bit pair 2r; scales at chunk*8 + region*2 (+1).
    pub fn gemv_q6k_row_scalar(
        raw: &[u8],
        k: usize,
        o: usize,
        nx: &[i8],
        act_scales: &[f32],
        half_sums: &[i32],
    ) -> f32 {
        let nb = k / 32;
        debug_assert_eq!(nx.len(), k);
        debug_assert_eq!(act_scales.len(), nb);
        debug_assert_eq!(half_sums.len(), nb * 2);
        let mut acc = 0.0f32;
        for j in 0..nb {
            let g0 = o * k + j * 32; // first flat element of the block (multiple of 32)
            let sb = g0 / 256;
            let e_local = g0 % 256;
            let chunk = e_local / 128;
            let region = (e_local % 128) / 32; // [0, 4)
            let hdr = sb * 210;
            let d = super::f16_to_f32(&raw[hdr + 208..hdr + 210]);
            // Region r covers scale groups 2r (first half) and 2r+1 (second).
            let s_a = raw[hdr + 192 + chunk * 8 + region * 2] as i8 as f32;
            let s_b = raw[hdr + 192 + chunk * 8 + region * 2 + 1] as i8 as f32;
            let ql_base = hdr + chunk * 64 + (region & 1) * 32;
            let qh_base = hdr + 128 + chunk * 32;
            let hi_nibble = region >= 2;
            let qh_shift = region * 2;
            let nx_base = j * 32;
            let mut pa = 0i32; // first scale group (elements 0..16 of the block)
            let mut pb = 0i32; // second scale group (elements 16..32)
            for g in 0..32 {
                let ql = raw[ql_base + g];
                let qlo = if hi_nibble { ql >> 4 } else { ql & 0x0F };
                let qhi = (raw[qh_base + g] >> qh_shift) & 0x03;
                let q = (qlo | (qhi << 4)) as i32; // unsigned 6-bit code, 0..63
                let n = nx[nx_base + g] as i32;
                if g < 16 {
                    pa += q * n;
                } else {
                    pb += q * n;
                }
            }
            let sx = act_scales[j];
            // value = d·s·(q − 32)  ⇒  block contribution
            //   ≈ d·sx·[ s_a·(pa − 32·t_a) + s_b·(pb − 32·t_b) ]
            let pa_t = (pa - 32 * half_sums[2 * j]) as f32;
            let pb_t = (pb - 32 * half_sums[2 * j + 1]) as f32;
            acc += (d * sx) * (s_a * pa_t + s_b * pb_t);
        }
        acc
    }
}

/// AVX2 int8 GEMV kernel. Per 32-element block: nibble extraction (1-2 ops —
/// the high half shifts within 16-bit lanes then masks, killing cross-byte
/// bleed), `_mm256_maddubs_epi16` (u8×i8 → 16 i16 pair sums, |·| ≤ 3810 — no
/// saturation), `_mm256_madd_epi16` against ones (→ 8 i32, |·| ≤ 7620), then
/// an integer horizontal sum (|p| ≤ 60960, exact in i32). The f32 scale
/// accumulation mirrors the scalar kernel's op order.
#[cfg(target_arch = "x86_64")]
mod gemv_i8_avx2 {
    use std::arch::x86_64::*;

    #[inline(always)]
    unsafe fn hsum_i32_256(v: __m256i) -> i32 {
        unsafe {
            // [a0..a7] → Σa. Fold the 128-bit halves, then adjacent dword pairs
            // (0x4E swaps them), then lane0 + lane1 — the integer twin of
            // dot_avx2::hsum256's idiom.
            let lo = _mm256_castsi256_si128(v);
            let hi = _mm256_extracti128_si256::<1>(v);
            let s = _mm_add_epi32(lo, hi); // [a0+a4, a1+a5, a2+a6, a3+a7]
            let swapped = _mm_shuffle_epi32::<0x4E>(s); // [a2+a6, a3+a7, a0+a4, a1+a5]
            let pairwise = _mm_add_epi32(s, swapped); // lanes 0/1 hold the two half-sums
            let total = _mm_add_epi32(pairwise, _mm_shuffle_epi32::<0x55>(pairwise));
            _mm_cvtsi128_si32(total)
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn gemv_q4k_row_avx2(
        raw: &[u8],
        k: usize,
        o: usize,
        nx: &[i8],
        act_scales: &[f32],
        act_sums: &[i32],
    ) -> f32 {
        unsafe {
            let nb = k / 32;
            debug_assert_eq!(nx.len(), k);
            let mut acc = 0.0f32;
            let mask_0f = _mm256_set1_epi8(0x0F);
            let ones = _mm256_set1_epi16(1);

            // Walk superblocks: d/dmin decode once per superblock (constant across
            // its 8 sub-blocks) and offsets advance incrementally — no per-block
            // geometry recomputation, no repeated f16 conversion. The f32
            // accumulation stays in ascending block order, so results are identical
            // to the scalar reference (integer partials are exact either way).
            let mut j = 0; // global 32-element block index within the row
            while j < nb {
                // First block of this superblock crossed by the row: local block
                // index l = (flat element % 256) / 32 ∈ [0, 8).
                let g0 = o * k + j * 32;
                let sb = g0 / 256;
                let start_l = (g0 % 256) / 32;
                let hdr = sb * 144;
                let d = super::f16_to_f32(&raw[hdr..hdr + 2]);
                let dmin = super::f16_to_f32(&raw[hdr + 2..hdr + 4]);
                let scales12 = &raw[hdr + 4..hdr + 16];
                // Sub-blocks of this superblock the row still needs. The global
                // sub-block index satisfies s_idx % 8 == l, so get_scale_min_k4
                // takes the local index directly.
                let take = (8 - start_l).min(nb - j);
                for li in 0..take {
                    let l = start_l + li; // local block within the superblock [0, 8)
                    let chunk = l / 2; // qs 32-byte run holding this sub-block
                    let half = l % 2; // nibble half: 0 = low, 1 = high
                    let (sc, m) = super::get_scale_min_k4(l, scales12);
                    let a_s = d * sc as f32;
                    let b_s = dmin * m as f32;

                    let wbytes = _mm256_loadu_si256(
                        raw.as_ptr().add(hdr + 16 + chunk * 32) as *const __m256i
                    );
                    // High half: shift within 16-bit lanes then mask, killing
                    // cross-byte bleed (same extraction the dequant decoder uses).
                    let w = if half == 0 {
                        _mm256_and_si256(wbytes, mask_0f)
                    } else {
                        _mm256_and_si256(_mm256_srli_epi16::<4>(wbytes), mask_0f)
                    };
                    let xv = _mm256_loadu_si256(nx.as_ptr().add((j + li) * 32) as *const __m256i);
                    let pairs = _mm256_maddubs_epi16(w, xv); // u8 × i8 → i16 pair sums
                    let wide = _mm256_madd_epi16(pairs, ones); // → 8 × i32
                    let p = hsum_i32_256(wide);

                    let sx = act_scales[j + li];
                    acc += (a_s * sx) * p as f32 - (b_s * sx) * act_sums[j + li] as f32;
                }
                j += take;
            }
            acc
        }
    }

    /// Horizontal sum of four i32 lanes ([a0..a3] → Σa): adjacent dword pairs
    /// (0x4E swaps them), then lane0 + lane1 — the 128-bit twin of
    /// [`hsum_i32_256`].
    #[inline(always)]
    unsafe fn hsum_i32x4(v: __m128i) -> i32 {
        unsafe {
            let s = _mm_add_epi32(v, _mm_shuffle_epi32::<0x4E>(v));
            let t = _mm_add_epi32(s, _mm_shuffle_epi32::<0x55>(s));
            _mm_cvtsi128_si32(t)
        }
    }

    /// AVX2 Q6_K GEMV kernel. Per 32-element block (one region of one chunk):
    /// the qh bit pair is extracted with `_mm256_srlv_epi32` — a per-dword
    /// variable shift is safe because all four bytes of a dword share the
    /// region's shift count, and the per-byte 0x03 mask keeps exactly the
    /// wanted pair (bleed from the neighboring byte lands in masked-off
    /// bits). Then `_mm256_maddubs_epi16` (u8×i8 → 16 i16 pair sums, |·| ≤
    /// 16002 — no saturation), `_mm256_madd_epi16` against ones (→ 8 i32),
    /// and a SPLIT horizontal sum: maddubs lanes 0..8 covered elements 0..15
    /// (first scale group), lanes 8..16 elements 16..31 (second) — the two
    /// 128-bit halves of the i32 result are the two groups' partials. The f32
    /// scale accumulation mirrors the scalar kernel's op order.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn gemv_q6k_row_avx2(
        raw: &[u8],
        k: usize,
        o: usize,
        nx: &[i8],
        act_scales: &[f32],
        half_sums: &[i32],
    ) -> f32 {
        unsafe {
            let nb = k / 32;
            debug_assert_eq!(nx.len(), k);
            let mut acc = 0.0f32;
            let mask_0f = _mm256_set1_epi8(0x0F);
            let mask_03 = _mm256_set1_epi8(0x03);
            let ones = _mm256_set1_epi16(1);

            // Walk superblocks: d decodes once per superblock (constant across its
            // 8 blocks) — same structure as the q4_K kernel. The f32 accumulation
            // stays in ascending block order, so results are identical to the
            // scalar reference (integer partials are exact either way).
            let mut j = 0;
            while j < nb {
                let g0 = o * k + j * 32;
                let sb = g0 / 256;
                let start_l = (g0 % 256) / 32; // local block within the superblock [0, 8)
                let hdr = sb * 210;
                let d = super::f16_to_f32(&raw[hdr + 208..hdr + 210]);
                let take = (8 - start_l).min(nb - j);
                for li in 0..take {
                    let l = start_l + li; // local 32-element block within the superblock
                    let chunk = l / 4; // 128-element chunk: four blocks of 32 per chunk
                    let region = l % 4; // 32-element region within the chunk [0, 4)
                    let s_a = raw[hdr + 192 + chunk * 8 + region * 2] as i8 as f32;
                    let s_b = raw[hdr + 192 + chunk * 8 + region * 2 + 1] as i8 as f32;
                    let ql_base = hdr + chunk * 64 + (region & 1) * 32;
                    let qh_base = hdr + 128 + chunk * 32;

                    let qlv = _mm256_loadu_si256(raw.as_ptr().add(ql_base) as *const __m256i);
                    let qhv = _mm256_loadu_si256(raw.as_ptr().add(qh_base) as *const __m256i);
                    // Lower four bits: regions 0/1 take the low nibble, 2/3 the
                    // high (shift within 16-bit lanes then mask — kills cross-byte
                    // bleed, same extraction the q4_K kernel uses).
                    let w_ql = if region < 2 {
                        _mm256_and_si256(qlv, mask_0f)
                    } else {
                        _mm256_and_si256(_mm256_srli_epi16::<4>(qlv), mask_0f)
                    };
                    // Upper two bits: bit pair [2·region, 2·region+1] of every
                    // byte, then ×16 into the high-nibble position.
                    let w_qh = _mm256_slli_epi16::<4>(_mm256_and_si256(
                        _mm256_srlv_epi32(qhv, _mm256_set1_epi32((region * 2) as i32)),
                        mask_03,
                    ));
                    let w = _mm256_or_si256(w_ql, w_qh); // u8 values 0..63

                    let xv = _mm256_loadu_si256(nx.as_ptr().add((j + li) * 32) as *const __m256i);
                    let pairs = _mm256_maddubs_epi16(w, xv); // u8 × i8 → i16 pair sums
                    let wide = _mm256_madd_epi16(pairs, ones); // → 8 × i32
                    let pa = hsum_i32x4(_mm256_castsi256_si128(wide));
                    let pb = hsum_i32x4(_mm256_extracti128_si256::<1>(wide));

                    let sx = act_scales[j + li];
                    let pa_t = (pa - 32 * half_sums[2 * (j + li)]) as f32;
                    let pb_t = (pb - 32 * half_sums[2 * (j + li) + 1]) as f32;
                    acc += (d * sx) * (s_a * pa_t + s_b * pb_t);
                }
                j += take;
            }
            acc
        }
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod gemv_i8_tests {
    use super::gemv_i8::{
        gemv_q4k_row_scalar, gemv_q6k_row_scalar, quantize_activations_i8,
        quantize_activations_i8_q6k,
    };
    use super::{gemv_i8_avx2, gemv_q4k_row, gemv_q6k_row, q4_k_dequant_block, q6_k_dequant_block};

    /// Deterministic xorshift64* — same family as the dot/k-quant tests.
    struct Rng(u64);
    impl Rng {
        fn next_u32(&mut self) -> u32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 32) as u32
        }
        fn next_u8(&mut self) -> u8 {
            (self.next_u32() & 0xFF) as u8
        }
    }

    /// Synthetic q4_K tensor: `n_sb` superblocks with the given f16 d/dmin byte
    /// pairs and 12 scale bytes, random 128-byte nibble payloads.
    fn make_q4k_raw(
        n_sb: usize,
        d: [u8; 2],
        dmin: [u8; 2],
        scales: [u8; 12],
        rng: &mut Rng,
    ) -> Vec<u8> {
        let mut raw = Vec::with_capacity(n_sb * 144);
        for _ in 0..n_sb {
            raw.extend_from_slice(&d);
            raw.extend_from_slice(&dmin);
            raw.extend_from_slice(&scales);
            for _ in 0..128 {
                raw.push(rng.next_u8());
            }
        }
        raw
    }

    /// Ground truth: dequantize the whole stream with the existing scalar
    /// decoder, then exact f64 dot of row `o` against `x`.
    fn reference_row(_raw: &[u8], k: usize, o: usize, w_stream: &[f32], x: &[f32]) -> f64 {
        let mut acc = 0.0f64;
        for i in 0..k {
            acc += w_stream[o * k + i] as f64 * x[i] as f64;
        }
        acc
    }

    fn dequant_stream(raw: &[u8], total_elems: usize) -> Vec<f32> {
        let mut w = Vec::with_capacity(total_elems);
        let mut base = 0;
        while base + 144 <= raw.len() && w.len() < total_elems {
            q4_k_dequant_block(raw, base, 256, &mut w);
            base += 144;
        }
        w.truncate(total_elems);
        w
    }

    #[test]
    fn quantize_activations_bounds_error_and_sums() {
        let mut rng = Rng(0x1234_5678_9ABC_DEF1);
        // 4 blocks of random data in [-2,2]; block 2 gets an outlier; block 3
        // is all zeros.
        let mut x: Vec<f32> = (0..128)
            .map(|_| (rng.next_u32() as f64 / u32::MAX as f64 * 4.0 - 2.0) as f32)
            .collect();
        x[64] = 50.0; // outlier — exercises the absmax scale path
        for i in 96..128 {
            x[i] = 0.0;
        }
        let (nx, scales, sums) = quantize_activations_i8(&x);
        assert_eq!(nx.len(), 128);
        assert_eq!(scales.len(), 4);
        assert_eq!(sums.len(), 4);
        for j in 0..4 {
            let mut sum = 0i32;
            let mut max_err = 0.0f32;
            for i in 0..32 {
                let q = nx[j * 32 + i];
                assert!((-127..=127).contains(&q), "block {j}: q out of range");
                sum += q as i32;
                let dequant = q as f32 * scales[j];
                max_err = max_err.max((dequant - x[j * 32 + i]).abs());
            }
            assert_eq!(sum, sums[j], "block {j}: sum mismatch");
            // Rounding bound: |v − q·scale| ≤ scale/2 (modulo f32 division slack).
            assert!(
                max_err <= scales[j] * 0.5 + 1e-6,
                "block {j}: max_err {max_err} > step/2 {}",
                scales[j] * 0.5
            );
        }
        // Zero block: all nx zero, scale finite (no NaN from 0/0).
        assert!(scales[3].is_finite() && scales[3] > 0.0);
        for i in 96..128 {
            assert_eq!(nx[i], 0);
        }
        assert_eq!(sums[3], 0);
    }

    #[test]
    fn gemv_q4k_row_matches_dequant_reference() {
        let mut rng = Rng(0xABCD_1234_5678_9EF0);
        // k=288 → row 1 starts at flat element 288 (mid-superblock, high-nibble
        // half), row 2 at 576 — exercises the general block geometry, not just
        // the superblock-aligned case.
        let k = 288usize;
        let n_rows = 3usize;
        let total = k * n_rows; // 864 elements
        let n_sb = (total + 255) / 256; // 4 superblocks cover 1024 elements
        // d=1.0, dmin=0.5 in f16 (exact encodings); scale bytes chosen so both
        // get_scale_min_k4 paths (j<4 and j>=4) see nonzero scales/mins.
        let raw = make_q4k_raw(
            n_sb,
            [0x00, 0x3C], // d = 1.0
            [0x00, 0x38], // dmin = 0.5
            [
                0x21, 0x22, 0x23, 0x24, 0x11, 0x12, 0x13, 0x14, 0x05, 0x06, 0x07, 0x08,
            ],
            &mut rng,
        );
        let w_stream = dequant_stream(&raw, total);
        let x: Vec<f32> = (0..k)
            .map(|_| (rng.next_u32() as f64 / u32::MAX as f64 * 4.0 - 2.0) as f32)
            .collect();
        let (nx, act_scales, act_sums) = quantize_activations_i8(&x);
        let x_norm: f64 = (0..k)
            .map(|i| f64::from(x[i]) * f64::from(x[i]))
            .sum::<f64>()
            .sqrt();

        for o in 0..n_rows {
            let expected = reference_row(&raw, k, o, &w_stream, &x);
            // Cauchy-Schwarz normalization: error bound stays meaningful even
            // when the row dot nearly cancels (|expected| → 0).
            let w_norm: f64 = (0..k)
                .map(|i| {
                    let w = f64::from(w_stream[o * k + i]);
                    w * w
                })
                .sum::<f64>()
                .sqrt();
            let norm = (w_norm * x_norm).max(1e-9);

            let scalar = gemv_q4k_row_scalar(&raw, k, o, &nx, &act_scales, &act_sums);
            let rel = (f64::from(scalar) - expected).abs() / norm;
            assert!(
                rel < 0.02,
                "row {o}: scalar {scalar} vs reference {expected} (rel {rel} ≥ 0.02)"
            );

            if super::avx2_supported() {
                let vec = unsafe {
                    gemv_i8_avx2::gemv_q4k_row_avx2(&raw, k, o, &nx, &act_scales, &act_sums)
                };
                // Integer partials are exact in both kernels and the f32 scale
                // accumulation order mirrors — only conversion-level slack.
                let rel_vs_scalar = (vec - scalar).abs() / scalar.abs().max(1.0);
                assert!(
                    rel_vs_scalar < 1e-5,
                    "row {o}: avx2 {vec} vs scalar {scalar}"
                );
                // Dispatcher routes to the AVX2 kernel on this host.
                let dispatched = gemv_q4k_row(&raw, k, o, &nx, &act_scales, &act_sums);
                assert!((dispatched - vec).abs() <= 1e-6 * vec.abs().max(1.0));
            } else {
                // Non-AVX2 host: dispatcher must fall back to the scalar kernel.
                let dispatched = gemv_q4k_row(&raw, k, o, &nx, &act_scales, &act_sums);
                assert!((dispatched - scalar).abs() <= 1e-6 * scalar.abs().max(1.0));
            }
        }
    }

    #[test]
    fn gemv_q4k_row_zero_activations_is_exact_zero() {
        let mut rng = Rng(0x0F0F_1234_5678_9ABC);
        let raw = make_q4k_raw(2, [0x00, 0x3C], [0x00, 0x38], [0x21; 12], &mut rng);
        let k = 64usize; // two activation blocks, inside superblock 0
        let x = vec![0.0f32; k];
        let (nx, act_scales, act_sums) = quantize_activations_i8(&x);
        assert!(nx.iter().all(|&q| q == 0));
        assert!(act_sums.iter().all(|&t| t == 0));
        let got = gemv_q4k_row_scalar(&raw, k, 0, &nx, &act_scales, &act_sums);
        assert_eq!(got, 0.0);
    }

    /// Synthetic Q6_K tensor: `n_sb` superblocks (210 B each) with cycling d
    /// encodings (1.0, −1.0, 2.0, 0.5 — sign and magnitude variation across
    /// the stream), random int8 scale bytes, and random ql/qh payloads.
    fn make_q6k_raw(n_sb: usize, rng: &mut Rng) -> Vec<u8> {
        let d_vals: [[u8; 2]; 4] = [
            [0x00, 0x3C], //  1.0 (f16 LE)
            [0x00, 0xBC], // -1.0
            [0x00, 0x40], //  2.0
            [0x00, 0x38], //  0.5
        ];
        let mut raw = Vec::with_capacity(n_sb * 210);
        for sb in 0..n_sb {
            for _ in 0..128 {
                raw.push(rng.next_u8()); // ql
            }
            for _ in 0..64 {
                raw.push(rng.next_u8()); // qh
            }
            for _ in 0..16 {
                raw.push(rng.next_u8()); // scales — int8, any byte pattern valid
            }
            raw.extend_from_slice(&d_vals[sb % 4]);
        }
        raw
    }

    fn dequant_stream_q6k(raw: &[u8], total_elems: usize) -> Vec<f32> {
        let mut w = Vec::with_capacity(total_elems);
        let mut base = 0;
        while base + 210 <= raw.len() && w.len() < total_elems {
            q6_k_dequant_block(raw, base, 256, &mut w);
            base += 210;
        }
        w.truncate(total_elems);
        w
    }

    #[test]
    fn gemv_q6k_row_matches_dequant_reference() {
        let mut rng = Rng(0xC0FF_EE12_3456_789A);
        // k=288 → row 1 starts at flat element 288 (mid-superblock), row 2 at
        // 576 — exercises the general block geometry, not just the
        // superblock-aligned case. Same shape as the q4_K parity test.
        let k = 288usize;
        let n_rows = 3usize;
        let total = k * n_rows; // 864 elements
        let n_sb = (total + 255) / 256; // 4 superblocks cover 1024 elements
        let raw = make_q6k_raw(n_sb, &mut rng);
        let w_stream = dequant_stream_q6k(&raw, total);
        let x: Vec<f32> = (0..k)
            .map(|_| (rng.next_u32() as f64 / u32::MAX as f64 * 4.0 - 2.0) as f32)
            .collect();
        let (nx, act_scales, half_sums) = quantize_activations_i8_q6k(&x);

        // The q6_K quantizer must agree with the shared 32-block quantizer on
        // nx and scales; its half sums must reconstruct the 32-block sums.
        let (nx_ref, scales_ref, sums_ref) = quantize_activations_i8(&x);
        assert_eq!(nx, nx_ref);
        assert_eq!(act_scales, scales_ref);
        for j in 0..k / 32 {
            assert_eq!(half_sums[2 * j] + half_sums[2 * j + 1], sums_ref[j]);
        }

        let x_norm: f64 = (0..k)
            .map(|i| f64::from(x[i]) * f64::from(x[i]))
            .sum::<f64>()
            .sqrt();

        for o in 0..n_rows {
            let expected = reference_row(&raw, k, o, &w_stream, &x);
            // Cauchy-Schwarz normalization (same discipline as the q4_K test).
            let w_norm: f64 = (0..k)
                .map(|i| {
                    let w = f64::from(w_stream[o * k + i]);
                    w * w
                })
                .sum::<f64>()
                .sqrt();
            let norm = (w_norm * x_norm).max(1e-9);

            let scalar = gemv_q6k_row_scalar(&raw, k, o, &nx, &act_scales, &half_sums);
            let rel = (f64::from(scalar) - expected).abs() / norm;
            assert!(
                rel < 0.02,
                "row {o}: scalar {scalar} vs reference {expected} (rel {rel} ≥ 0.02)"
            );

            if super::avx2_supported() {
                let vec = unsafe {
                    gemv_i8_avx2::gemv_q6k_row_avx2(&raw, k, o, &nx, &act_scales, &half_sums)
                };
                // Integer partials are exact in both kernels and the f32 scale
                // accumulation order mirrors — only conversion-level slack.
                let rel_vs_scalar = (vec - scalar).abs() / scalar.abs().max(1.0);
                assert!(
                    rel_vs_scalar < 1e-5,
                    "row {o}: avx2 {vec} vs scalar {scalar}"
                );
                // Dispatcher routes to the AVX2 kernel on this host.
                let dispatched = gemv_q6k_row(&raw, k, o, &nx, &act_scales, &half_sums);
                assert!((dispatched - vec).abs() <= 1e-6 * vec.abs().max(1.0));
            } else {
                // Non-AVX2 host: dispatcher must fall back to the scalar kernel.
                let dispatched = gemv_q6k_row(&raw, k, o, &nx, &act_scales, &half_sums);
                assert!((dispatched - scalar).abs() <= 1e-6 * scalar.abs().max(1.0));
            }
        }
    }

    #[test]
    fn gemv_q6k_row_zero_activations_is_exact_zero() {
        let mut rng = Rng(0x0F0F_9876_5432_10BA);
        let raw = make_q6k_raw(2, &mut rng);
        let k = 64usize; // two activation blocks, inside superblock 0
        let x = vec![0.0f32; k];
        let (nx, act_scales, half_sums) = quantize_activations_i8_q6k(&x);
        assert!(nx.iter().all(|&q| q == 0));
        assert!(half_sums.iter().all(|&t| t == 0));
        let got = gemv_q6k_row_scalar(&raw, k, 0, &nx, &act_scales, &half_sums);
        assert_eq!(got, 0.0);
    }
}

#[cfg(target_arch = "x86_64")]
mod k_quant_avx2 {
    use super::{f16_to_f32, get_scale_min_k4};
    use std::arch::x86_64::*;

    /// AVX2 Q4_K superblock decoder — full blocks only (limit == 256); the
    /// caller must have verified [`super::avx2_supported`]. Mirrors
    /// `q4_k_dequant_block_scalar`: per sub-block, `d1 * (qs & 0xF) as f32 -
    /// m1` with separate mul/sub (no FMA), same conversion points.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn q4_k_dequant_block_avx2(data: &[u8], base: usize, out: &mut Vec<f32>) {
        let d = f16_to_f32(&data[base..base + 2]);
        let dmin = f16_to_f32(&data[base + 2..base + 4]);
        let scales = &data[base + 4..base + 16];
        let qs = &data[base + 16..base + 144];

        let mut buf = [0.0f32; 256];
        unsafe {
            let mask_0f = _mm256_set1_epi32(0x0F);
            for chunk in 0..4 {
                let qs_base = chunk * 32;
                // Two 32-element sub-blocks per chunk: low nibbles, then high.
                for sub in 0..2 {
                    let (sc, m) = get_scale_min_k4(chunk * 2 + sub, scales);
                    let d_vec = _mm256_set1_ps(d * sc as f32);
                    let m_vec = _mm256_set1_ps(dmin * m as f32);
                    for g in 0..4 {
                        let b = _mm_loadl_epi64(qs.as_ptr().add(qs_base + g * 8) as *const __m128i);
                        let q = _mm256_cvtepu8_epi32(b);
                        // Low sub-block: mask low nibble. High sub-block: >>4
                        // (u8 >> 4 is already <= 15, matching the scalar path).
                        let q = if sub == 0 {
                            _mm256_and_si256(q, mask_0f)
                        } else {
                            _mm256_srli_epi32(q, 4)
                        };
                        let qf = _mm256_cvtepi32_ps(q);
                        let r = _mm256_sub_ps(_mm256_mul_ps(d_vec, qf), m_vec);
                        let off = chunk * 64 + sub * 32 + g * 8;
                        _mm256_storeu_ps(buf[off..].as_mut_ptr(), r);
                    }
                }
            }
        }
        out.extend_from_slice(&buf);
    }

    /// AVX2 Q6_K superblock decoder — full blocks only (limit == 256); the
    /// caller must have verified [`super::avx2_supported`]. Mirrors
    /// `q6_k_dequant_block_scalar`: per element `(d * scale) * q` with q in
    /// -32..31. The d*scale product is hoisted per 16-element group — f32 mul
    /// is deterministic, so the hoisted value has the same bits as the scalar
    /// decoder's per-element recomputation.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn q6_k_dequant_block_avx2(data: &[u8], base: usize, out: &mut Vec<f32>) {
        let d = f16_to_f32(&data[base + 208..base + 210]);
        let ql = &data[base..base + 128];
        let qh = &data[base + 128..base + 192];
        // scales are int8 in ggml — sign matters for bytes >= 128 (same note
        // as the scalar path).
        let scales = &data[base + 192..base + 208];

        let mut ds = [0.0f32; 16];
        for j in 0..16 {
            ds[j] = d * scales[j] as i8 as f32;
        }

        let mut buf = [0.0f32; 256];
        unsafe {
            let m0f = _mm256_set1_epi32(0x0F);
            let m03 = _mm256_set1_epi32(0x03);
            let c32 = _mm256_set1_epi32(32);
            for chunk in 0..2 {
                let ql_base = chunk * 64;
                let qh_base = chunk * 32;
                let sc_base = chunk * 8;
                let chunk_start = chunk * 128;
                // Each 128-element chunk emits four interleaved 32-element
                // runs (q1..q4) — the same layout the scalar decoder fills
                // its `buf` with before pushing in order.
                for g in 0..4 {
                    let l = g * 8; // first element index within the chunk's l loop
                    let is = l / 16; // scale-group half (0 or 1)
                    let ql_lo = _mm_loadl_epi64(ql.as_ptr().add(ql_base + l) as *const __m128i);
                    let ql_hi =
                        _mm_loadl_epi64(ql.as_ptr().add(ql_base + l + 32) as *const __m128i);
                    let qh_b = _mm_loadl_epi64(qh.as_ptr().add(qh_base + l) as *const __m128i);
                    let ql_lo32 = _mm256_cvtepu8_epi32(ql_lo);
                    let ql_hi32 = _mm256_cvtepu8_epi32(ql_hi);
                    let qh32 = _mm256_cvtepu8_epi32(qh_b);

                    // Six-bit combinations — identical masks/shifts to scalar.
                    let q1 = _mm256_or_si256(
                        _mm256_and_si256(ql_lo32, m0f),
                        _mm256_slli_epi32(_mm256_and_si256(qh32, m03), 4),
                    );
                    let q2 = _mm256_or_si256(
                        _mm256_and_si256(ql_hi32, m0f),
                        _mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(qh32, 2), m03), 4),
                    );
                    let q3 = _mm256_or_si256(
                        _mm256_srli_epi32(ql_lo32, 4),
                        _mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(qh32, 4), m03), 4),
                    );
                    let q4 = _mm256_or_si256(
                        _mm256_srli_epi32(ql_hi32, 4),
                        _mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(qh32, 6), m03), 4),
                    );

                    for (p, qcomb) in [q1, q2, q3, q4].into_iter().enumerate() {
                        // Scalar: ((ql..)|(..<<4)) as i8 - 32 → signed f32.
                        let qf = _mm256_cvtepi32_ps(_mm256_sub_epi32(qcomb, c32));
                        let ds_vec = _mm256_set1_ps(ds[sc_base + is + 2 * p]);
                        let r = _mm256_mul_ps(ds_vec, qf);
                        let off = chunk_start + p * 32 + l;
                        _mm256_storeu_ps(buf[off..].as_mut_ptr(), r);
                    }
                }
            }
        }
        out.extend_from_slice(&buf);
    }
}

/// Dequantize one Q4_K superblock (144 B → up to 256 f32) at byte offset `base`.
/// `limit` caps emitted elements (trailing partial blocks in malformed tensors).
/// Canonical ggml layout, cross-checked against vendored ggml-quants.c
/// `dequantize_row_q4_K` (llama-cpp-sys-2 0.1.161). Single source of truth for
/// Q4_K decoding — F-10.
fn q4_k_dequant_block(data: &[u8], base: usize, limit: usize, out: &mut Vec<f32>) {
    // AVX2 fast path for full blocks (the decode-loop hot case). Partial
    // blocks and non-AVX2 hosts fall through to the scalar reference.
    #[cfg(target_arch = "x86_64")]
    {
        if limit == 256 && avx2_supported() {
            unsafe { k_quant_avx2::q4_k_dequant_block_avx2(data, base, out) }
            return;
        }
    }
    q4_k_dequant_block_scalar(data, base, limit, out)
}

/// Scalar reference decoder — also the path for partial blocks (limit < 256)
/// and non-AVX2 hosts. The AVX2 variant in [`k_quant_avx2`] must stay
/// bit-identical to this; parity is unit-tested with exact equality.
fn q4_k_dequant_block_scalar(data: &[u8], base: usize, limit: usize, out: &mut Vec<f32>) {
    let d = f16_to_f32(&data[base..base + 2]);
    let dmin = f16_to_f32(&data[base + 2..base + 4]);
    let scales = &data[base + 4..base + 16];
    let qs = &data[base + 16..base + 144];
    for chunk in 0..4 {
        let qs_base = chunk * 32;
        let (sc1, m1) = get_scale_min_k4(chunk * 2, scales);
        let d1 = d * sc1 as f32;
        let m1 = dmin * m1 as f32;
        let (sc2, m2) = get_scale_min_k4(chunk * 2 + 1, scales);
        let d2 = d * sc2 as f32;
        let m2 = dmin * m2 as f32;
        for l in 0..32 {
            if chunk * 64 + l < limit {
                out.push(d1 * (qs[qs_base + l] & 0x0F) as f32 - m1);
            }
        }
        for l in 0..32 {
            if chunk * 64 + 32 + l < limit {
                out.push(d2 * (qs[qs_base + l] >> 4) as f32 - m2);
            }
        }
    }
}

/// Dequantize blocks [`first_block`, `first_block + num_blocks`) of a Q4_K
/// tensor's raw bytes. Canonical ggml layout: 144 B per 256-element block.
///
/// Tile-level access for fused dequant+GEMM (`tile_dequant`); the load-time
/// whole-tensor dequantizer below shares the same block decoder.
pub fn dequantize_q4_k_blocks(
    data: &[u8],
    first_block: usize,
    num_blocks: usize,
) -> Result<Vec<f32>> {
    const BLOCK: usize = 144;
    let needed = (first_block + num_blocks) * BLOCK;
    if data.len() < needed {
        return Err(RunnerError::Gguf(pesti_gguf::GgufError::Io(format!(
            "Q4K block range too small: have {} bytes, need {} for blocks {}..{}",
            data.len(),
            needed,
            first_block,
            first_block + num_blocks
        ))));
    }
    let mut out = Vec::with_capacity(num_blocks * 256);
    // Hoist the AVX2 check out of the per-block dispatch (hot tile path).
    #[cfg(target_arch = "x86_64")]
    if avx2_supported() {
        for b in first_block..first_block + num_blocks {
            unsafe { k_quant_avx2::q4_k_dequant_block_avx2(data, b * BLOCK, &mut out) }
        }
        return Ok(out);
    }
    for b in first_block..first_block + num_blocks {
        q4_k_dequant_block(data, b * BLOCK, 256, &mut out);
    }
    Ok(out)
}

pub fn dequantize_q4_k(data: &[u8], element_count: usize) -> Result<Vec<f32>> {
    // block_q4_K (144 B / 256 elem):
    //   [0..2)    d (f16)
    //   [2..4)    dmin (f16)
    //   [4..16)   scales[12]   (6-bit scale + 6-bit min, packed)
    //   [16..144) qs[128]      (4-bit quants)
    const BLOCK: usize = 144;
    const ELEM: usize = 256;
    let num_blocks = element_count / ELEM;
    let remaining = element_count % ELEM;
    let expected = num_blocks * BLOCK + if remaining > 0 { BLOCK } else { 0 };
    if data.len() < expected {
        return Err(RunnerError::Gguf(pesti_gguf::GgufError::Io(format!(
            "Q4K data too small: got {} bytes, need {}",
            data.len(),
            expected
        ))));
    }

    let mut result = Vec::with_capacity(element_count);
    for b in 0..num_blocks {
        q4_k_dequant_block(data, b * BLOCK, ELEM, &mut result);
    }
    if remaining > 0 {
        q4_k_dequant_block(data, num_blocks * BLOCK, remaining, &mut result);
    }
    Ok(result)
}

/// Dequantize one Q5_K superblock (176 B → up to 256 f32) at byte offset `base`.
fn q5_k_dequant_block(data: &[u8], base: usize, limit: usize, out: &mut Vec<f32>) {
    let d = f16_to_f32(&data[base..base + 2]);
    let dmin = f16_to_f32(&data[base + 2..base + 4]);
    let scales = &data[base + 4..base + 16];
    let qh = &data[base + 16..base + 48];
    let qs = &data[base + 48..base + 176];
    for chunk in 0..4 {
        let qs_base = chunk * 32;
        let (sc1, m1) = get_scale_min_k4(chunk * 2, scales);
        let d1 = d * sc1 as f32;
        let m1 = dmin * m1 as f32;
        let (sc2, m2) = get_scale_min_k4(chunk * 2 + 1, scales);
        let d2 = d * sc2 as f32;
        let m2 = dmin * m2 as f32;
        let u1 = 1u8 << (chunk * 2);
        let u2 = 2u8 << (chunk * 2);
        for l in 0..32 {
            if chunk * 64 + l < limit {
                let q1 = (qs[qs_base + l] & 0x0F) + if qh[l] & u1 != 0 { 16 } else { 0 };
                out.push(d1 * q1 as f32 - m1);
            }
        }
        for l in 0..32 {
            if chunk * 64 + 32 + l < limit {
                let q2 = (qs[qs_base + l] >> 4) + if qh[l] & u2 != 0 { 16 } else { 0 };
                out.push(d2 * q2 as f32 - m2);
            }
        }
    }
}

/// Dequantize blocks [`first_block`, `first_block + num_blocks`) of a Q5_K
/// tensor's raw bytes. Canonical ggml layout: 176 B per 256-element block.
pub fn dequantize_q5_k_blocks(
    data: &[u8],
    first_block: usize,
    num_blocks: usize,
) -> Result<Vec<f32>> {
    const BLOCK: usize = 176;
    let needed = (first_block + num_blocks) * BLOCK;
    if data.len() < needed {
        return Err(RunnerError::Gguf(pesti_gguf::GgufError::Io(format!(
            "Q5K block range too small: have {} bytes, need {} for blocks {}..{}",
            data.len(),
            needed,
            first_block,
            first_block + num_blocks
        ))));
    }
    let mut out = Vec::with_capacity(num_blocks * 256);
    for b in first_block..first_block + num_blocks {
        q5_k_dequant_block(data, b * BLOCK, 256, &mut out);
    }
    Ok(out)
}

fn dequantize_q5_k(data: &[u8], element_count: usize) -> Result<Vec<f32>> {
    // block_q5_K (176 B / 256 elem):
    //   [0..2)    d (f16)
    //   [2..4)    dmin (f16)
    //   [4..16)   scales[12]   (6-bit scale + 6-bit min, packed)
    //   [16..48)  qh[32]       (high bit per element)
    //   [48..176) qs[128]      (4-bit low quants)
    const BLOCK: usize = 176;
    const ELEM: usize = 256;
    let num_blocks = element_count / ELEM;
    let remaining = element_count % ELEM;
    let expected = num_blocks * BLOCK + if remaining > 0 { BLOCK } else { 0 };
    if data.len() < expected {
        return Err(RunnerError::Gguf(pesti_gguf::GgufError::Io(format!(
            "Q5K data too small: got {} bytes, need {}",
            data.len(),
            expected
        ))));
    }

    let mut result = Vec::with_capacity(element_count);
    for b in 0..num_blocks {
        q5_k_dequant_block(data, b * BLOCK, ELEM, &mut result);
    }
    if remaining > 0 {
        q5_k_dequant_block(data, num_blocks * BLOCK, remaining, &mut result);
    }
    Ok(result)
}

/// Dequantize one Q6_K superblock (210 B → up to 256 f32) at byte offset `base`.
fn q6_k_dequant_block(data: &[u8], base: usize, limit: usize, out: &mut Vec<f32>) {
    // AVX2 fast path for full blocks (the decode-loop hot case). Partial
    // blocks and non-AVX2 hosts fall through to the scalar reference.
    #[cfg(target_arch = "x86_64")]
    {
        if limit == 256 && avx2_supported() {
            unsafe { k_quant_avx2::q6_k_dequant_block_avx2(data, base, out) }
            return;
        }
    }
    q6_k_dequant_block_scalar(data, base, limit, out)
}

/// Scalar reference decoder — also the path for partial blocks (limit < 256)
/// and non-AVX2 hosts. The AVX2 variant in [`k_quant_avx2`] must stay
/// bit-identical to this; parity is unit-tested with exact equality.
fn q6_k_dequant_block_scalar(data: &[u8], base: usize, limit: usize, out: &mut Vec<f32>) {
    let d = f16_to_f32(&data[base + 208..base + 210]);
    let ql = &data[base..base + 128];
    let qh = &data[base + 128..base + 192];
    // scales are int8_t in ggml (block_q6_K.scales) — sign matters for
    // bytes >= 128. Reading them as u8 mis-decodes ~half the groups.
    let scales = &data[base + 192..base + 208];
    for chunk in 0..2 {
        let ql_base = chunk * 64;
        let qh_base = chunk * 32;
        let sc_base = chunk * 8;
        let chunk_start = chunk * 128;
        // ggml writes y[l], y[l+32], y[l+64], y[l+96] per l — i.e. each
        // 128-elem chunk is laid out as q1[0..32], q2[0..32], q3[0..32],
        // q4[0..32]. Fill a buffer by index, then emit in order (the old
        // code pushed q1,q2,q3,q4 per l, scrambling element order).
        let mut buf = [0.0f32; 128];
        for l in 0..32 {
            let is = l / 16;
            let q1 = ((ql[ql_base + l] & 0x0F) | ((qh[qh_base + l] & 0x03) << 4)) as i8 - 32;
            let q2 =
                ((ql[ql_base + l + 32] & 0x0F) | (((qh[qh_base + l] >> 2) & 0x03) << 4)) as i8 - 32;
            let q3 = ((ql[ql_base + l] >> 4) | (((qh[qh_base + l] >> 4) & 0x03) << 4)) as i8 - 32;
            let q4 =
                ((ql[ql_base + l + 32] >> 4) | (((qh[qh_base + l] >> 6) & 0x03) << 4)) as i8 - 32;
            let s0 = scales[sc_base + is] as i8 as f32;
            let s2 = scales[sc_base + is + 2] as i8 as f32;
            let s4 = scales[sc_base + is + 4] as i8 as f32;
            let s6 = scales[sc_base + is + 6] as i8 as f32;
            buf[l] = d * s0 * q1 as f32;
            buf[l + 32] = d * s2 * q2 as f32;
            buf[l + 64] = d * s4 * q3 as f32;
            buf[l + 96] = d * s6 * q4 as f32;
        }
        let take = if limit > chunk_start {
            (limit - chunk_start).min(128)
        } else {
            0
        };
        for v in buf.iter().take(take) {
            out.push(*v);
        }
    }
}

/// Dequantize blocks [`first_block`, `first_block + num_blocks`) of a Q6_K
/// tensor's raw bytes. Canonical ggml layout: 210 B per 256-element block.
pub fn dequantize_q6_k_blocks(
    data: &[u8],
    first_block: usize,
    num_blocks: usize,
) -> Result<Vec<f32>> {
    const BLOCK: usize = 210;
    let needed = (first_block + num_blocks) * BLOCK;
    if data.len() < needed {
        return Err(RunnerError::Gguf(pesti_gguf::GgufError::Io(format!(
            "Q6K block range too small: have {} bytes, need {} for blocks {}..{}",
            data.len(),
            needed,
            first_block,
            first_block + num_blocks
        ))));
    }
    let mut out = Vec::with_capacity(num_blocks * 256);
    // Hoist the AVX2 check out of the per-block dispatch (hot tile path).
    #[cfg(target_arch = "x86_64")]
    if avx2_supported() {
        for b in first_block..first_block + num_blocks {
            unsafe { k_quant_avx2::q6_k_dequant_block_avx2(data, b * BLOCK, &mut out) }
        }
        return Ok(out);
    }
    for b in first_block..first_block + num_blocks {
        q6_k_dequant_block(data, b * BLOCK, 256, &mut out);
    }
    Ok(out)
}

fn dequantize_q6_k(data: &[u8], element_count: usize) -> Result<Vec<f32>> {
    // block_q6_K (210 B / 256 elem):
    //   [0..128)   ql[128]    (lower 4 bits)
    //   [128..192) qh[64]     (upper 2 bits)
    //   [192..208) scales[16] (int8, one per 16-elem group)
    //   [208..210) d (f16)
    const BLOCK: usize = 210;
    const ELEM: usize = 256;
    let num_blocks = element_count / ELEM;
    let remaining = element_count % ELEM;
    let expected = num_blocks * BLOCK + if remaining > 0 { BLOCK } else { 0 };
    if data.len() < expected {
        return Err(RunnerError::Gguf(pesti_gguf::GgufError::Io(format!(
            "Q6K data too small: got {} bytes, need {}",
            data.len(),
            expected
        ))));
    }

    let mut result = Vec::with_capacity(element_count);
    for b in 0..num_blocks {
        q6_k_dequant_block(data, b * BLOCK, ELEM, &mut result);
    }
    if remaining > 0 {
        q6_k_dequant_block(data, num_blocks * BLOCK, remaining, &mut result);
    }
    Ok(result)
}

fn dequantize_q8_k(data: &[u8], element_count: usize) -> Result<Vec<f32>> {
    // block_q8_K (292 B / 256 elem):
    //   [0..4)    d (f32)
    //   [4..260)  qs[256]   (int8 quants)
    //   [260..292) bsums[16] (int16, unused by dequant)
    const BLOCK: usize = 292;
    const ELEM: usize = 256;
    let num_blocks = element_count / ELEM;
    let remaining = element_count % ELEM;
    let expected = num_blocks * BLOCK + if remaining > 0 { BLOCK } else { 0 };
    if data.len() < expected {
        return Err(RunnerError::Gguf(pesti_gguf::GgufError::Io(format!(
            "Q8K data too small: got {} bytes, need {}",
            data.len(),
            expected
        ))));
    }

    let mut result = Vec::with_capacity(element_count);
    for b in 0..num_blocks {
        let base = b * BLOCK;
        let d = f32::from_le_bytes([data[base], data[base + 1], data[base + 2], data[base + 3]]);
        for j in 0..ELEM {
            result.push(d * data[base + 4 + j] as i8 as f32);
        }
    }
    if remaining > 0 {
        let base = num_blocks * BLOCK;
        let d = f32::from_le_bytes([data[base], data[base + 1], data[base + 2], data[base + 3]]);
        for j in 0..remaining {
            result.push(d * data[base + 4 + j] as i8 as f32);
        }
    }
    Ok(result)
}

fn half_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(2)
        .map(|b| f16::from_le_bytes([b[0], b[1]]).to_f32())
        .collect()
}

fn bf16_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(2)
        .map(|b| {
            // BF16 is the top 16 bits of an f32, stored little-endian:
            // byte[0] = low mantissa byte, byte[1] = sign/exponent/high-mantissa.
            let bits = u16::from_le_bytes([b[0], b[1]]);
            f32::from_bits((bits as u32) << 16)
        })
        .collect()
}

fn f16_to_f32(bytes: &[u8]) -> f32 {
    // GGML stores f16 scales little-endian (ggml_half).
    f16::from_le_bytes([bytes[0], bytes[1]]).to_f32()
}

/// Transpose a 2D weight tensor from [in_features, out_features] to [out_features, in_features].
/// GGUF stores weights as [in_features, out_features], but Linear expects [out_features, in_features] row-major.
pub fn transpose_weight(weight: &[f32], in_features: usize, out_features: usize) -> Vec<f32> {
    let mut transposed = vec![0.0f32; out_features * in_features];
    for i in 0..in_features {
        for j in 0..out_features {
            // GGUF: weight[i * out_features + j] (row-major [in, out])
            // Transposed: weight[j * in_features + i] (row-major [out, in])
            transposed[j * in_features + i] = weight[i * out_features + j];
        }
    }
    transposed
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_f32_decodes_little_endian() {
        // GGUF/GGML stores f16 little-endian. Regression: this decoder used
        // to read big-endian, byte-swapping every F16 tensor.
        // -0.0f16 = 0x8000 → LE bytes [0x00, 0x80].
        assert_eq!(half_f32(&[0x00, 0x80]), vec![-0.0f32]);
        // 1.0f16 = 0x3C00 → LE bytes [0x00, 0x3C].
        assert_eq!(half_f32(&[0x00, 0x3C]), vec![1.0f32]);
        // -2.5f16 = 0xC100 → LE bytes [0x00, 0xC1].
        assert_eq!(half_f32(&[0x00, 0xC1]), vec![-2.5f32]);
        // Smallest positive subnormal: 0x0001 → 2^-24 = f32 0x33800000.
        assert_eq!(half_f32(&[0x01, 0x00]), vec![f32::from_bits(0x33800000)]);
    }

    #[test]
    fn bf16_f32_decodes_little_endian_top_half() {
        // 1.0f32 = 0x3F800000 → bf16 0x3F80 → LE bytes [0x80, 0x3F].
        let bytes = [0x80u8, 0x3F];
        assert_eq!(bf16_f32(&bytes), vec![1.0f32]);

        // -2.5f32 = 0xC0200000 → bf16 0xC020 → LE bytes [0x20, 0xC0].
        let bytes = [0x20u8, 0xC0];
        assert_eq!(bf16_f32(&bytes), vec![-2.5f32]);

        // Zero and a small normal value (0x0010 bf16 → 2^-119 ≈ 1.5e-36... use
        // exact patterns instead): 0x3C00 bf16 = 0x3C000000 f32 ≈ 0.0078125.
        let bytes = [0x00u8, 0x3C];
        let out = bf16_f32(&bytes);
        assert!((out[0] - 0.0078125f32).abs() < 1e-9, "got {}", out[0]);

        // Multi-element: the historical bug placed byte[1] in the f32 low
        // mantissa byte, producing denormal-scale garbage for typical weights.
        let bytes = [0xCBu8, 0x3C, 0x2A, 0x3C]; // bf16 0x3CCB, 0x3C2A
        let out = bf16_f32(&bytes);
        assert_eq!(out.len(), 2);
        for v in &out {
            assert!(
                v.abs() > 1e-4 && v.abs() < 1.0,
                "denormal-scale garbage: {v}"
            );
        }
        // Exact expected values.
        assert!((out[0] - f32::from_bits(0x3CCB0000)).abs() < 1e-12);
        assert!((out[1] - f32::from_bits(0x3C2A0000)).abs() < 1e-12);
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod avx2_parity_tests {
    //! The AVX2 K-quant decoders must be bit-identical to the scalar
    //! reference — exact equality, not tolerance. The vector path mirrors the
    //! scalar op sequence lane-for-lane (separate mul/sub, no FMA), so any
    //! divergence is a bug in one of them. Random blocks exercise every f16
    //! exponent class (incl. NaN/Inf payloads); structured blocks cover the
    //! realistic-magnitude path the numpy golden vectors check end-to-end
    //! through the public API (tests/k_quant_golden.rs).
    use super::k_quant_avx2::{q4_k_dequant_block_avx2, q6_k_dequant_block_avx2};
    use super::{avx2_supported, q4_k_dequant_block_scalar, q6_k_dequant_block_scalar};

    /// Deterministic xorshift64* — reproducible blocks without a rand dep.
    struct Rng(u64);
    impl Rng {
        fn next_u8(&mut self) -> u8 {
            let mut x = self.0;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            self.0 = x;
            (x.wrapping_mul(0x2545F4914F6CDD1D) >> 33) as u8
        }
    }

    fn random_bytes(rng: &mut Rng, len: usize) -> Vec<u8> {
        (0..len).map(|_| rng.next_u8()).collect()
    }

    /// Bit-pattern equality — the strictest useful comparison. f32 `==` would
    /// reject matching NaNs (NaN != NaN); to_bits also catches signed-zero
    /// and payload differences, which is exactly the "bit-identical" contract.
    fn bits_eq(a: &[f32], b: &[f32]) -> bool {
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
    }

    #[test]
    fn q4_k_avx2_bit_identical_to_scalar_random() {
        if !avx2_supported() {
            eprintln!("skip: AVX2 not supported on this host");
            return;
        }
        let mut rng = Rng(0x1234_5678_9ABC_DEF1);
        for i in 0..2048 {
            let block = random_bytes(&mut rng, 144);
            let mut want = Vec::new();
            q4_k_dequant_block_scalar(&block, 0, 256, &mut want);
            let mut got = Vec::new();
            unsafe { q4_k_dequant_block_avx2(&block, 0, &mut got) };
            assert!(bits_eq(&want, &got), "Q4_K parity mismatch, block {i}");
        }
    }

    #[test]
    fn q4_k_avx2_bit_identical_to_scalar_structured() {
        if !avx2_supported() {
            return;
        }
        // Realistic magnitudes: d = 0.5 (f16 0x3800), dmin = -0.25 (0xB400),
        // random scales/qs.
        let mut rng = Rng(0xDEAD_BEEF_CAFE_1234);
        for i in 0..512 {
            let mut block = random_bytes(&mut rng, 144);
            block[0..2].copy_from_slice(&0x3800u16.to_le_bytes());
            block[2..4].copy_from_slice(&0xB400u16.to_le_bytes());
            let mut want = Vec::new();
            q4_k_dequant_block_scalar(&block, 0, 256, &mut want);
            let mut got = Vec::new();
            unsafe { q4_k_dequant_block_avx2(&block, 0, &mut got) };
            assert!(
                bits_eq(&want, &got),
                "Q4_K structured parity mismatch, block {i}"
            );
        }
    }

    #[test]
    fn q6_k_avx2_bit_identical_to_scalar_random() {
        if !avx2_supported() {
            return;
        }
        let mut rng = Rng(0x0F0F_0F0F_F0F0_F0F0);
        for i in 0..2048 {
            let block = random_bytes(&mut rng, 210);
            let mut want = Vec::new();
            q6_k_dequant_block_scalar(&block, 0, 256, &mut want);
            let mut got = Vec::new();
            unsafe { q6_k_dequant_block_avx2(&block, 0, &mut got) };
            assert!(bits_eq(&want, &got), "Q6_K parity mismatch, block {i}");
        }
    }

    #[test]
    fn q6_k_avx2_bit_identical_to_scalar_structured() {
        if !avx2_supported() {
            return;
        }
        // d = 1.0 (f16 0x3C00) at [208..210); scales stay random (int8).
        let mut rng = Rng(0x1234_5678_8765_4321);
        for i in 0..512 {
            let mut block = random_bytes(&mut rng, 210);
            block[208..210].copy_from_slice(&0x3C00u16.to_le_bytes());
            let mut want = Vec::new();
            q6_k_dequant_block_scalar(&block, 0, 256, &mut want);
            let mut got = Vec::new();
            unsafe { q6_k_dequant_block_avx2(&block, 0, &mut got) };
            assert!(
                bits_eq(&want, &got),
                "Q6_K structured parity mismatch, block {i}"
            );
        }
    }
}

#[cfg(test)]
mod eager_guard_tests {
    use super::*;
    use pesti_gguf::types::GgufTensorInfo;

    fn ti(name: &str, shape: Vec<u64>, dtype: u32) -> GgufTensorInfo {
        GgufTensorInfo {
            name: name.into(),
            shape,
            offset: 0,
            dtype,
        }
    }

    #[test]
    fn estimate_sums_f32_and_stored() {
        // F32 (dtype 0): 4 B/elem stored AND f32. F16 (dtype 1): 2 B stored, 4 B f32.
        let tensors = vec![ti("a", vec![1024], 0), ti("b", vec![512], 1)];
        let (f32_total, stored_total) = estimate_eager_footprint_tensors(&tensors).unwrap();
        assert_eq!(f32_total, 1024 * 4 + 512 * 4);
        assert_eq!(stored_total, 1024 * 4 + 512 * 2);
    }

    #[test]
    fn estimate_handles_3d_expert_shape() {
        // Fused 3D expert tensor [2048, 512, 256] F32 → 268435456 elems.
        let tensors = vec![ti("blk.0.ffn_gate_exps.weight", vec![2048, 512, 256], 0)];
        let (f32_total, stored_total) = estimate_eager_footprint_tensors(&tensors).unwrap();
        assert_eq!(f32_total, 2048 * 512 * 256 * 4);
        assert_eq!(stored_total, f32_total);
    }

    #[test]
    fn estimate_empty_is_zero() {
        let (f, s) = estimate_eager_footprint_tensors(&[]).unwrap();
        assert_eq!((f, s), (0, 0));
    }

    #[test]
    fn available_ram_parses_on_linux() {
        // /proc/meminfo exists on the fleet; parse must yield a plausible value.
        if std::path::Path::new("/proc/meminfo").exists() {
            let avail = available_ram_bytes().expect("meminfo readable");
            assert!(
                avail > 100 * 1024 * 1024,
                "implausible MemAvailable: {avail}"
            );
        }
    }

    /// Real-file guard check (stage 0c): Qwen4-exp UD-Q2_K_XL must be rejected
    /// up front on RAM-short hosts instead of OOM-killing mid-load. Header-only
    /// parse — no tensor data touched, zero OOM risk. Skips when the real file
    /// is absent or the host has >200 GB available (guard would not fire there).
    #[test]
    fn qwen4_exp_guard_rejects_when_ram_short() {
        let path = std::path::Path::new(
            "/home/crombo/models/hf/hub/qwen4-35b-a3b-ud-q2-k-xl-00001-of-00002.gguf",
        );
        if !path.exists() {
            return;
        }
        let avail = available_ram_bytes().unwrap_or(0);
        if avail == 0 || avail > 200 * 1024 * 1024 * 1024 {
            eprintln!("skip: host RAM not in the guard-fires range (avail={avail})");
            return;
        }
        let split = parse_gguf_split(path).expect("header parse");
        let err = guard_eager_materialization(&split, true)
            .expect_err("guard must reject 253 GB eager footprint on this host");
        let msg = format!("{err}");
        assert!(
            msg.contains("streaming/lazy load path"),
            "unexpected error: {msg}"
        );
    }
}
