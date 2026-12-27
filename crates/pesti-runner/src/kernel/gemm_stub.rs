//! Stub GEMM module for CPU-only builds.
//!
//! Provides stub implementations of GEMM types to allow compilation
//! without CUDA dependencies.

use crate::kernel::device_buf::DeviceBuffer;
use half::f16;

/// Stub tensor core architecture selection
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GemmArch {
    /// WGMMA — warp group matrix multiply (sm_120, consumer Blackwell)
    Wgmma,
    /// tcgen05 — tensor core with tensor memory (sm_100, datacenter Blackwell)
    #[default]
    Tcgen05,
}

impl GemmArch {
    pub fn name(&self) -> &'static str {
        match self {
            Self::Wgmma => "wgmma",
            Self::Tcgen05 => "tcgen05",
        }
    }

    pub fn supports_tma(&self) -> bool {
        true
    }

    pub fn tile_size(&self) -> usize {
        match self {
            Self::Wgmma => 64,
            Self::Tcgen05 => 128,
        }
    }
}

/// Stub configuration for a GEMM kernel launch
#[derive(Debug, Clone)]
pub struct GemmConfig {
    /// Target architecture
    pub arch: GemmArch,
    /// Whether to use TMA for async GMEM->SMEM copies
    pub use_tma: bool,
    /// Custom block size override (0 = use arch default)
    pub block_size: usize,
}

impl Default for GemmConfig {
    fn default() -> Self {
        Self {
            arch: GemmArch::default(),
            use_tma: true,
            block_size: 0,
        }
    }
}

impl GemmConfig {
    pub fn effective_block_size(&self) -> usize {
        if self.block_size > 0 {
            self.block_size
        } else {
            self.arch.tile_size()
        }
    }

    pub fn with_arch(mut self, arch: GemmArch) -> Self {
        self.arch = arch;
        self
    }

    pub fn with_tma(mut self, use_tma: bool) -> Self {
        self.use_tma = use_tma;
        self
    }

    pub fn with_block_size(mut self, block_size: usize) -> Self {
        self.block_size = block_size;
        self
    }
}

// --- Stub GemmKernel Trait ---

/// Stub trait for GEMM (matrix multiply) kernels.
pub trait GemmKernel: Send + Sync {
    /// Perform GEMM: C = alpha * A @ B + beta * C
    fn matmul(
        &self,
        _alpha: f32,
        _a: &DeviceBuffer<f16>,
        _b: &DeviceBuffer<f16>,
        _beta: f32,
        _c: &mut DeviceBuffer<f32>,
        _m: usize,
        _n: usize,
        _k: usize,
    ) -> Result<(), GemmError>;

    /// Check if the kernel is available on the current device.
    fn is_available(&self) -> bool;

    /// Get the target architecture.
    fn arch(&self) -> GemmArch;
}

// --- Stub CPU Implementation (Fallback) ---

/// Simple CPU GEMM implementation for testing and fallback.
pub struct CpuGemmKernel;

impl CpuGemmKernel {
    pub fn new() -> Self {
        Self
    }
}

impl Default for CpuGemmKernel {
    fn default() -> Self {
        Self::new()
    }
}

impl GemmKernel for CpuGemmKernel {
    fn matmul(
        &self,
        alpha: f32,
        a: &DeviceBuffer<f16>,
        b: &DeviceBuffer<f16>,
        beta: f32,
        c: &mut DeviceBuffer<f32>,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<(), GemmError> {
        // F-2 fix (conformance register): this was a silent no-op returning
        // Ok(()) — InferenceEngine.gemm is this stub in CPU-only builds, so
        // every engine GEMM produced zeros. Now computes the naive single-pass
        // reference: pre-scale C by beta, then accumulate alpha * A @ B with
        // f32 accumulation (same structure as the blocked kernel's F-1-fixed
        // path, without tiling).
        let a_host = a.as_slice().ok_or(GemmError::BufferSizeMismatch {
            expected: m * k,
            got: 0,
        })?;
        let b_host = b.as_slice().ok_or(GemmError::BufferSizeMismatch {
            expected: k * n,
            got: 0,
        })?;
        let c_host = c.as_mut_slice().ok_or(GemmError::BufferSizeMismatch {
            expected: m * n,
            got: 0,
        })?;

        // Convert f16->f32 once (not per-multiply).
        let mut a_f32 = vec![0.0f32; m * k];
        for (dst, src) in a_f32.iter_mut().zip(a_host.iter()) {
            *dst = src.to_f32();
        }
        let mut b_f32 = vec![0.0f32; k * n];
        for (dst, src) in b_f32.iter_mut().zip(b_host.iter()) {
            *dst = src.to_f32();
        }

        if beta == 0.0 {
            c_host.fill(0.0);
        } else if beta != 1.0 {
            for val in c_host.iter_mut() {
                *val *= beta;
            }
        }

        for i in 0..m {
            for j in 0..n {
                let mut sum = 0.0f32;
                for l in 0..k {
                    sum += a_f32[i * k + l] * b_f32[l * n + j];
                }
                c_host[i * n + j] += alpha * sum;
            }
        }

        Ok(())
    }

    fn is_available(&self) -> bool {
        true
    }

    fn arch(&self) -> GemmArch {
        GemmArch::default()
    }
}

impl CpuGemmKernel {
    /// Direct f32 GEMM with transpose on B: C = alpha * A @ B^T + beta * C
    /// A: [m x k] f32, B: [n x k] f32 (treated as transposed), C: [m x n] f32
    pub fn gemm_f32_t(
        &self,
        a: &[f32],
        b: &[f32],
        c: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        beta: f32,
    ) -> Result<(), GemmError> {
        if a.len() < m * k || b.len() < n * k || c.len() < m * n {
            return Err(GemmError::BufferSizeMismatch {
                expected: m * k,
                got: a.len().min(m * k),
            });
        }

        for i in 0..m {
            for j in 0..n {
                let mut sum = 0.0f32;
                for l in 0..k {
                    sum += a[i * k + l] * b[j * k + l];
                }
                c[i * n + j] = alpha * sum + beta * c[i * n + j];
            }
        }

        Ok(())
    }

    /// Direct f32 GEMM for testing: C = alpha * A @ B + beta * C
    /// A: [m x k] f32, B: [k x n] f32, C: [m x n] f32
    pub fn gemm_f32(
        &self,
        a: &[f32],
        b: &[f32],
        c: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        beta: f32,
    ) -> Result<(), GemmError> {
        if a.len() < m * k || b.len() < k * n || c.len() < m * n {
            return Err(GemmError::BufferSizeMismatch {
                expected: m * k,
                got: a.len().min(m * k),
            });
        }

        for i in 0..m {
            for j in 0..n {
                let mut sum = 0.0f32;
                for l in 0..k {
                    sum += a[i * k + l] * b[l * n + j];
                }
                c[i * n + j] = alpha * sum + beta * c[i * n + j];
            }
        }

        Ok(())
    }
}

// --- Stub Error Types ---

/// Errors that can occur during GEMM execution.
#[derive(Debug, thiserror::Error)]
pub enum GemmError {
    #[error("buffer size mismatch: expected {expected}, got {got}")]
    BufferSizeMismatch { expected: usize, got: usize },

    #[error("unsupported architecture: {0}")]
    UnsupportedArch(String),

    #[error("CUDA error: {0}")]
    Cuda(String),

    #[error("launch failed: {0}")]
    LaunchFailed(String),

    #[error("PTX compilation failed: {0}")]
    PtxCompile(String),

    #[error("not available")]
    NotAvailable,

    #[error("invalid dimensions: {m}x{n} vs {k}")]
    InvalidDimensions { m: usize, n: usize, k: usize },
}
