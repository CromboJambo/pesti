//! Quantized linear layer that stores raw quantized bytes and dequantizes on-demand.
//!
//! Instead of pre-dequantizing weights to f32, QuantizedLinear keeps the original
//! quantized bytes and dequantizes rows during forward pass, reducing weight
//! bandwidth by the compression ratio (e.g. ~7x for Q4_K vs f32).
//!
//! Block geometry is canonical ggml (via [`crate::tile_dequant`], which delegates
//! K-family formats to [`crate::gguf_weight_loader`]'s verified decoders — F-10).

use crate::error::Result;
use crate::error::RunnerError;
use crate::tile_dequant::{self, QuantDtype};

/// A linear layer backed by quantized (compressed) weight data.
pub struct QuantizedLinear {
    /// Raw quantized weight bytes, row-major [out_features, ...] per row.
    pub data: Vec<u8>,
    /// Quantization dtype.
    pub dtype: QuantDtype,
    /// Number of input features.
    pub in_features: usize,
    /// Number of output features.
    pub out_features: usize,
    /// Optional bias vector.
    pub bias: Option<Vec<f32>>,
}

impl QuantizedLinear {
    /// Create a new QuantizedLinear from raw quantized bytes.
    pub fn new(
        data: Vec<u8>,
        dtype: QuantDtype,
        in_features: usize,
        out_features: usize,
        bias: Option<Vec<f32>>,
    ) -> Self {
        Self {
            data,
            dtype,
            in_features,
            out_features,
            bias,
        }
    }

    /// Create from a GGUF dtype name string.
    pub fn from_quantized(
        data: Vec<u8>,
        gguf_dtype: &str,
        in_features: usize,
        out_features: usize,
        bias: Option<Vec<f32>>,
    ) -> Result<Self> {
        let dtype = match gguf_dtype {
            "Q4_0" => QuantDtype::Q4_0,
            "Q4_1" => QuantDtype::Q4_1,
            "Q8_0" => QuantDtype::Q8_0,
            "Q4_K" | "Q4_K_M" | "Q4_K_S" => QuantDtype::Q4_K,
            "Q5_K" | "Q5_K_M" | "Q5_K_S" => QuantDtype::Q5_K,
            "Q6_K" | "Q6_K_S" => QuantDtype::Q6_K,
            _ => {
                return Err(RunnerError::Internal(format!(
                    "Unsupported quantization type for QuantizedLinear: {}",
                    gguf_dtype
                )));
            }
        };

        Ok(Self::new(data, dtype, in_features, out_features, bias))
    }

    /// Memory footprint of quantized data in bytes.
    pub fn memory_bytes(&self) -> usize {
        self.data.len() + self.bias.as_ref().map_or(0, |b| b.len() * 4)
    }

    /// Equivalent f32 memory footprint.
    pub fn f32_memory_bytes(&self) -> usize {
        self.in_features * self.out_features * 4 + self.bias.as_ref().map_or(0, |b| b.len() * 4)
    }

    /// Memory savings ratio (f32 / quantized).
    pub fn memory_savings(&self) -> f64 {
        self.f32_memory_bytes() as f64 / self.memory_bytes() as f64
    }

    /// Forward pass: fused dequantize+GEMM (dequantize on-the-fly, not full matrix).
    ///
    /// y = x @ W^T + bias, where W is stored in quantized format.
    /// Dequantizes each weight row just-in-time during GEMM to minimize memory bandwidth.
    /// Fails loudly on dequantization errors (F-8) — never silently zeroes rows.
    pub fn forward(&self, x: &[f32], batch_size: usize) -> Result<Vec<f32>> {
        let m = batch_size;
        let k = self.in_features;
        let n = self.out_features;
        let mut output = vec![0.0f32; m * n];

        // Fused dequantize+GEMM: dequantize each weight row just-in-time
        for b in 0..m {
            let x_row = &x[b * k..(b + 1) * k];
            for o in 0..n {
                // Dequantize just this weight row on-the-fly
                let w_row = self.dequantize_row(o, k)?;

                // Dot product with fused dequantized weights
                let mut acc = 0.0f32;
                for i in 0..k {
                    acc += x_row[i] * w_row[i];
                }
                output[b * n + o] = acc;
            }
        }

        // Apply bias if present
        if let Some(ref bias) = self.bias {
            for b in 0..batch_size {
                for o in 0..self.out_features {
                    output[b * self.out_features + o] += bias[o];
                }
            }
        }

        Ok(output)
    }

    /// Dequantize a single weight row (just-in-time for GEMM).
    ///
    /// Flat tensor offsets: row `o` starts at element `o * in_features` of the
    /// row-major `[out_features][in_features]` payload (GGUF ne0-first storage).
    fn dequantize_row(&self, row: usize, len: usize) -> Result<Vec<f32>> {
        let flat_start = row * self.in_features;
        match self.dtype {
            QuantDtype::Q4_0 => tile_dequant::dequantize_q4_0_tile(&self.data, flat_start, len),
            QuantDtype::Q8_0 => tile_dequant::dequantize_q8_0_tile(&self.data, flat_start, len),
            QuantDtype::Q4_K => tile_dequant::dequantize_q4_k_tile(&self.data, flat_start, len),
            // Q5_K previously (and silently) called the Q4_K decoder — F-10 audit.
            QuantDtype::Q5_K => tile_dequant::dequantize_q5_k_tile(&self.data, flat_start, len),
            QuantDtype::Q6_K => tile_dequant::dequantize_q6_k_tile(&self.data, flat_start, len),
            QuantDtype::Q4_1 => Err(RunnerError::Internal(
                "Q4_1 not yet supported in QuantizedLinear".into(),
            )),
        }
    }
}
