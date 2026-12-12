//! Format-agnostic weight storage backends for weight-space sessions.
//!
//! [`WeightBackend`] abstracts over the two model file formats pesti can
//! load into a weight-space session (GGUF and HF safetensors). Both loaders
//! normalize tensor data to f32 little-endian bytes, so every edit/stat/
//! snapshot operation in [`crate::session`] works identically on either.

use std::collections::HashMap;

use pesti_gguf::types::GgufDtype;
use pesti_runner::gguf_weight_loader::GgufWeights;
use pesti_runner::safetensors_weight_loader::SafetensorsWeights;

/// In-memory model weights, regardless of source file format.
#[derive(Debug)]
pub enum WeightBackend {
    /// Weights loaded from a GGUF file (dequantized to f32).
    Gguf(GgufWeights),
    /// Weights loaded from an HF safetensors file (f16/bf16 upcast to f32).
    Safetensors(SafetensorsWeights),
}

impl WeightBackend {
    /// Source format identifier ("gguf" or "safetensors").
    pub fn format(&self) -> &'static str {
        match self {
            Self::Gguf(_) => "gguf",
            Self::Safetensors(_) => "safetensors",
        }
    }

    /// Number of tensors held in memory.
    pub fn tensor_count(&self) -> usize {
        match self {
            Self::Gguf(g) => g.tensors.len(),
            Self::Safetensors(s) => s.tensors.len(),
        }
    }

    /// Tensor data: name → f32 little-endian bytes.
    pub fn tensors(&self) -> &HashMap<String, Vec<u8>> {
        match self {
            Self::Gguf(g) => &g.tensors,
            Self::Safetensors(s) => &s.tensors,
        }
    }

    /// Mutable access to tensor data (for bulk operations).
    pub fn tensors_mut(&mut self) -> &mut HashMap<String, Vec<u8>> {
        match self {
            Self::Gguf(g) => &mut g.tensors,
            Self::Safetensors(s) => &mut s.tensors,
        }
    }

    /// Shape of a tensor (row-major dims), or `None` if the tensor is unknown.
    pub fn shape(&self, name: &str) -> Option<Vec<usize>> {
        match self {
            Self::Gguf(g) => g
                .header
                .tensors
                .iter()
                .find(|t| t.name == name)
                .map(|t| t.shape.iter().map(|&d| d as usize).collect()),
            Self::Safetensors(s) => s.metadata.get(name).map(|(shape, _, _)| shape.clone()),
        }
    }

    /// Source dtype label for a tensor (e.g. "BF16", "Q4_K", "F32"),
    /// or `None` if the tensor is unknown. Reports the dtype in the *source
    /// file* — in-memory data is always normalized to f32.
    pub fn dtype(&self, name: &str) -> Option<String> {
        match self {
            Self::Gguf(g) => g
                .header
                .tensors
                .iter()
                .find(|t| t.name == name)
                .map(|t| format!("{:?}", GgufDtype::from_u32(t.dtype))),
            Self::Safetensors(s) => s.metadata.get(name).map(|(_, dt, _)| dt.clone()),
        }
    }

    /// All tensor names, sorted for deterministic iteration.
    pub fn sorted_names(&self) -> Vec<String> {
        let mut names: Vec<String> = self.tensors().keys().cloned().collect();
        names.sort();
        names
    }
}
