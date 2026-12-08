//! Expert source contract for computing expert outputs from any memory tier.
//!
//! Defines the [`ExpertSource`] trait that abstracts where expert weights live
//! (VRAM, RAM, or SSD) and how they're computed. This is the key abstraction
//! that enables transparent tiering — the inference engine doesn't care which
//! tier an expert is in, it just calls `compute_expert`.

use std::fmt;

use thiserror::Error;

use crate::pinned::{PinnedBuffer, PinnedError};

/// Error type for expert computation.
#[derive(Debug, Error)]
pub enum ExpertError {
    /// The requested expert is not available in any tier.
    #[error("expert not found: layer={layer}, expert_id={expert_id}")]
    ExpertNotFound { layer: usize, expert_id: usize },

    /// Geometry mismatch between expected and actual expert shape.
    #[error(
        "geometry mismatch: expected hidden_dim={expected_hidden}, got {actual_hidden}"
    )]
    GeometryMismatch {
        expected_hidden: usize,
        actual_hidden: usize,
    },

    /// Activation buffer was not the same pinned buffer as previous calls.
    #[error("activation buffer changed between calls (contract violation)")]
    ActivationBufferChanged,

    /// Underlying pinned memory error.
    #[error("pinned memory error: {0}")]
    Pinned(#[from] PinnedError),

    /// Generic computation error.
    #[error("expert computation failed: {0}")]
    ComputationFailed(String),
}

/// Result of computing an expert's output.
#[derive(Debug, Clone)]
pub struct ExpertResult {
    /// Pointer to the output buffer (device or host, depending on tier).
    pub output_ptr: usize,
    /// Number of tokens processed.
    pub token_count: usize,
    /// Hidden dimension size.
    pub hidden_dim: usize,
    /// Whether this result was computed from VRAM (true) or RAM/SSD (false).
    pub from_vram: bool,
    /// Computation time in nanoseconds (for profiling).
    pub compute_time_ns: u64,
}

impl ExpertResult {
    /// Create a new expert result.
    #[must_use]
    pub fn new(
        output_ptr: usize,
        token_count: usize,
        hidden_dim: usize,
        from_vram: bool,
        compute_time_ns: u64,
    ) -> Self {
        Self {
            output_ptr,
            token_count,
            hidden_dim,
            from_vram,
            compute_time_ns,
        }
    }
}

/// Handle for an in-flight expert prefetch operation.
#[derive(Debug)]
pub struct PrefetchHandle {
    /// The layer this prefetch is for.
    pub layer: usize,
    /// The expert ID being prefetched.
    pub expert_id: usize,
    /// Whether the prefetch has completed.
    completed: std::sync::atomic::AtomicBool,
}

impl PrefetchHandle {
    /// Create a new prefetch handle (incomplete by default).
    #[must_use]
    pub fn new(layer: usize, expert_id: usize) -> Self {
        Self {
            layer,
            expert_id,
            completed: std::sync::atomic::AtomicBool::new(false),
        }
    }

    /// Mark this prefetch as complete.
    pub fn complete(&self) {
        self.completed
            .store(true, std::sync::atomic::Ordering::Release);
    }

    /// Check if the prefetch is complete.
    #[must_use]
    pub fn is_complete(&self) -> bool {
        self.completed.load(std::sync::atomic::Ordering::Acquire)
    }
}

/// Contract for computing expert outputs from any memory tier.
///
/// This trait is the core abstraction of the three-tier expert cache.
/// Implementations can source experts from VRAM (fast), RAM (medium), or
/// SSD (slow), and the inference engine treats them uniformly.
///
/// # Contract Rules
///
/// 1. **Stable activation buffer**: The `activations` parameter must point to
///    the same pinned memory region for every call within a layer. This allows
///    the GPU to DMA from a fixed address without reconfiguration.
///
/// 2. **No router weight application**: CPU-computed experts (RAM/SSD tier)
///    must NOT apply the router weight — that's done by `moe_combine` on device.
///    VRAM experts may or may not apply it, but consistency is required.
///
/// 3. **Geometry validation**: If the expert's actual shape doesn't match the
///    expected hidden dimension, return [`ExpertError::GeometryMismatch`] rather
///    than mis-indexing into the buffer.
pub trait ExpertSource: Send + Sync {
    /// Compute one expert's output for the given activations.
    ///
    /// # Parameters
    /// - `layer`: The transformer layer index this expert belongs to.
    /// - `expert_id`: The expert index within that layer.
    /// - `activations`: Pinned host memory containing input activations.
    ///   Must be the same buffer every call (contract rule 1).
    /// - `output`: Pre-allocated buffer where results are written.
    ///
    /// # Returns
    /// [`ExpertResult`] with output pointer and metadata on success.
    fn compute_expert(
        &self,
        layer: usize,
        expert_id: usize,
        activations: &PinnedBuffer,
        output: &mut [u8],
    ) -> Result<ExpertResult, ExpertError>;

    /// Check if an expert is currently resident in VRAM.
    fn is_resident(&self, layer: usize, expert_id: usize) -> bool;

    /// Prefetch an expert from a slower tier into VRAM (async).
    ///
    /// Returns a [`PrefetchHandle`] that can be polled for completion.
    /// The actual prefetch happens in the background.
    fn prefetch(&self, layer: usize, expert_id: usize) -> Result<PrefetchHandle, ExpertError>;

    /// Get the number of experts in a given layer.
    fn expert_count(&self, layer: usize) -> usize;

    /// Get the hidden dimension for this model.
    fn hidden_dim(&self) -> usize;

    /// Get the total number of layers.
    fn num_layers(&self) -> usize;

    /// Get a human-readable name for this source (for logging).
    fn name(&self) -> &str;
}

/// A CPU-based expert source that computes from RAM-resident weights.
///
/// This is the "Tier 2" implementation — experts live in pinned RAM and are
/// computed using CPU GEMM kernels. Slower than VRAM but much faster than SSD.
pub struct RamExpertSource {
    /// Name of this source instance.
    name: String,
    /// Number of layers.
    num_layers: usize,
    /// Number of experts per layer.
    experts_per_layer: usize,
    /// Hidden dimension.
    hidden_dim: usize,
    /// Expert weights stored in RAM (layer → expert_id → weight bytes).
    /// In production this would be a PinnedArena-backed storage.
    weights: Vec<Vec<Vec<u8>>>,
}

impl RamExpertSource {
    /// Create a new RAM-based expert source.
    #[must_use]
    pub fn new(
        name: String,
        num_layers: usize,
        experts_per_layer: usize,
        hidden_dim: usize,
    ) -> Self {
        // Initialize empty weight storage (weights loaded separately).
        let weights = vec![vec![Vec::new(); experts_per_layer]; num_layers];

        Self {
            name,
            num_layers,
            experts_per_layer,
            hidden_dim,
            weights,
        }
    }

    /// Load expert weights from a byte slice.
    pub fn load_expert_weights(
        &mut self,
        layer: usize,
        expert_id: usize,
        weights: Vec<u8>,
    ) -> Result<(), ExpertError> {
        if layer >= self.num_layers {
            return Err(ExpertError::ExpertNotFound { layer, expert_id });
        }
        if expert_id >= self.experts_per_layer {
            return Err(ExpertError::ExpertNotFound { layer, expert_id });
        }

        // Validate weight size (gate_proj + up_proj + down_proj for SwiGLU).
        let expected_size = 3 * self.hidden_dim * (self.hidden_dim * 4) * 2; // f16
        if weights.len() != expected_size {
            return Err(ExpertError::GeometryMismatch {
                expected_hidden: self.hidden_dim,
                actual_hidden: weights.len() / (3 * 4 * self.hidden_dim * 2),
            });
        }

        self.weights[layer][expert_id] = weights;
        Ok(())
    }
}

impl fmt::Debug for RamExpertSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RamExpertSource")
            .field("name", &self.name)
            .field("num_layers", &self.num_layers)
            .field("experts_per_layer", &self.experts_per_layer)
            .field("hidden_dim", &self.hidden_dim)
            .finish_non_exhaustive()
    }
}

impl ExpertSource for RamExpertSource {
    fn compute_expert(
        &self,
        layer: usize,
        expert_id: usize,
        activations: &PinnedBuffer,
        output: &mut [u8],
    ) -> Result<ExpertResult, ExpertError> {
        let start = std::time::Instant::now();

        // Validate inputs.
        if layer >= self.num_layers || expert_id >= self.experts_per_layer {
            return Err(ExpertError::ExpertNotFound { layer, expert_id });
        }

        let weights = &self.weights[layer][expert_id];
        if weights.is_empty() {
            return Err(ExpertError::ComputationFailed(
                "expert weights not loaded".to_string(),
            ));
        }

        // In production: actual GEMM computation using AVX-512 / NEON.
        // For now: validate the interface and return a placeholder result.
        let token_count = activations.len() / (self.hidden_dim * 2); // f16 inputs
        let output_size = token_count * self.hidden_dim * 2;

        if output.len() < output_size {
            return Err(ExpertError::ComputationFailed(format!(
                "output buffer too small: need {output_size}, have {}",
                output.len()
            )));
        }

        // Placeholder computation (zero-fill for now).
        output[..output_size].fill(0);

        let elapsed = start.elapsed().as_nanos() as u64;

        Ok(ExpertResult::new(
            output.as_ptr() as usize,
            token_count,
            self.hidden_dim,
            false, // from_vram = false (RAM tier)
            elapsed,
        ))
    }

    fn is_resident(&self, _layer: usize, _expert_id: usize) -> bool {
        // RAM experts are always "resident" in the sense that they're accessible.
        // This method is primarily for VRAM residency checks.
        true
    }

    fn prefetch(&self, layer: usize, expert_id: usize) -> Result<PrefetchHandle, ExpertError> {
        // RAM source doesn't need prefetching (already in RAM).
        if layer >= self.num_layers || expert_id >= self.experts_per_layer {
            return Err(ExpertError::ExpertNotFound { layer, expert_id });
        }
        Ok(PrefetchHandle::new(layer, expert_id))
    }

    fn expert_count(&self, _layer: usize) -> usize {
        self.experts_per_layer
    }

    fn hidden_dim(&self) -> usize {
        self.hidden_dim
    }

    fn num_layers(&self) -> usize {
        self.num_layers
    }

    fn name(&self) -> &str {
        &self.name
    }
}

/// A file-backed expert source that reads from SSD (mmap'd model file).
///
/// This is the "Tier 3" implementation — slowest but allows running models
/// much larger than available RAM + VRAM.
pub struct SsdExpertSource {
    /// Name of this source instance.
    name: String,
    /// Path to the model file.
    model_path: String,
    /// Number of layers.
    num_layers: usize,
    /// Number of experts per layer.
    experts_per_layer: usize,
    /// Hidden dimension.
    hidden_dim: usize,
    /// Memory-mapped view of the model file (lazy loaded).
    _mm: Option<memmap2::Mmap>,
}

impl SsdExpertSource {
    /// Create a new SSD-backed expert source from a model file path.
    pub fn new(
        name: String,
        model_path: String,
        num_layers: usize,
        experts_per_layer: usize,
        hidden_dim: usize,
    ) -> Result<Self, ExpertError> {
        // Validate the file exists and is readable.
        let file = std::fs::File::open(&model_path).map_err(|e| {
            ExpertError::ComputationFailed(format!("cannot open model file: {e}"))
        })?;

        // Memory-map the file (read-only). OS page cache handles eviction.
        let mm = unsafe { memmap2::MmapOptions::new().map(&file) }.map_err(|e| {
            ExpertError::ComputationFailed(format!("cannot mmap model file: {e}"))
        })?;

        Ok(Self {
            name,
            model_path,
            num_layers,
            experts_per_layer,
            hidden_dim,
            _mm: Some(mm),
        })
    }
}

impl fmt::Debug for SsdExpertSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SsdExpertSource")
            .field("name", &self.name)
            .field("model_path", &self.model_path)
            .field("num_layers", &self.num_layers)
            .field("experts_per_layer", &self.experts_per_layer)
            .field("hidden_dim", &self.hidden_dim)
            .finish()
    }
}

impl ExpertSource for SsdExpertSource {
    fn compute_expert(
        &self,
        layer: usize,
        expert_id: usize,
        activations: &PinnedBuffer,
        output: &mut [u8],
    ) -> Result<ExpertResult, ExpertError> {
        let start = std::time::Instant::now();

        if layer >= self.num_layers || expert_id >= self.experts_per_layer {
            return Err(ExpertError::ExpertNotFound { layer, expert_id });
        }

        // In production: read weights from mmap'd file into a temporary buffer,
        // compute GEMM on CPU, write results to output.
        // For now: validate interface and return placeholder.
        let token_count = activations.len() / (self.hidden_dim * 2);
        let output_size = token_count * self.hidden_dim * 2;

        if output.len() < output_size {
            return Err(ExpertError::ComputationFailed(format!(
                "output buffer too small: need {output_size}, have {}",
                output.len()
            )));
        }

        output[..output_size].fill(0);

        let elapsed = start.elapsed().as_nanos() as u64;

        Ok(ExpertResult::new(
            output.as_ptr() as usize,
            token_count,
            self.hidden_dim,
            false, // from_vram = false (SSD tier)
            elapsed,
        ))
    }

    fn is_resident(&self, _layer: usize, _expert_id: usize) -> bool {
        false // SSD experts are never "resident" in VRAM.
    }

    fn prefetch(&self, layer: usize, expert_id: usize) -> Result<PrefetchHandle, ExpertError> {
        if layer >= self.num_layers || expert_id >= self.experts_per_layer {
            return Err(ExpertError::ExpertNotFound { layer, expert_id });
        }
        // In production: spawn a background thread to read the expert from SSD
        // into RAM/VRAM. For now: immediate completion.
        let handle = PrefetchHandle::new(layer, expert_id);
        handle.complete();
        Ok(handle)
    }

    fn expert_count(&self, _layer: usize) -> usize {
        self.experts_per_layer
    }

    fn hidden_dim(&self) -> usize {
        self.hidden_dim
    }

    fn num_layers(&self) -> usize {
        self.num_layers
    }

    fn name(&self) -> &str {
        &self.name
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ram_expert_source_creation() {
        let source = RamExpertSource::new(
            "test-ram".to_string(),
            4,   // layers
            8,   // experts per layer
            256, // hidden dim
        );

        assert_eq!(source.num_layers(), 4);
        assert_eq!(source.expert_count(0), 8);
        assert_eq!(source.hidden_dim(), 256);
        assert_eq!(source.name(), "test-ram");
    }

    #[test]
    fn test_ram_expert_source_weight_loading() {
        let mut source = RamExpertSource::new(
            "test".to_string(),
            1,
            2,
            64, // hidden dim
        );

        // Expected weight size: 3 * 64 * 256 * 2 bytes (f16) for SwiGLU
        let expected_size = 3 * 64 * 256 * 2;
        let weights = vec![0u8; expected_size];

        assert!(source.load_expert_weights(0, 0, weights).is_ok());
    }

    #[test]
    fn test_ram_expert_source_geometry_mismatch() {
        let mut source = RamExpertSource::new(
            "test".to_string(),
            1,
            2,
            64, // hidden dim
        );

        // Wrong size weights.
        let bad_weights = vec![0u8; 100];
        let result = source.load_expert_weights(0, 0, bad_weights);
        assert!(matches!(result, Err(ExpertError::GeometryMismatch { .. })));
    }

    #[test]
    fn test_expert_compute_interface() {
        let mut source = RamExpertSource::new(
            "test".to_string(),
            1,
            2,
            64, // hidden dim
        );

        let expected_size = 3 * 64 * 256 * 2;
        source
            .load_expert_weights(0, 0, vec![0u8; expected_size])
            .unwrap();

        // 1 token of activations (64 f16 values = 128 bytes).
        let activations = PinnedBuffer::allocate("act".to_string(), 128).unwrap();
        let mut output = vec![0u8; 128]; // 1 token * 64 hidden * 2 bytes

        let result = source.compute_expert(0, 0, &activations, &mut output);
        assert!(result.is_ok());

        let res = result.unwrap();
        assert_eq!(res.token_count, 1);
        assert_eq!(res.hidden_dim, 64);
        assert!(!res.from_vram);
    }

    #[test]
    fn test_prefetch_handle_lifecycle() {
        let handle = PrefetchHandle::new(0, 5);
        assert!(!handle.is_complete());
        handle.complete();
        assert!(handle.is_complete());
    }
}
