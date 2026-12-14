//! Stub error types for CPU-only builds.

use thiserror::Error;

/// Dummy CUDA error
#[derive(Debug, Error)]
pub enum CudaError {
    #[error("CUDA not available")]
    NotAvailable,
    #[error("CUDA not initialized: {0}")]
    NotInitialized(String),
    #[error("CUDA error: {0}")]
    Other(String),
}

/// Dummy attention error (kept since it's used by CPU kernels too)
#[derive(Debug, Error)]
pub enum AttentionError {
    #[error("kernel launch failed: {0}")]
    LaunchFailed(String),
    #[error("attention not available")]
    NotAvailable,
}

/// Stub RunnerError without CUDA dependency
#[derive(Debug, Error)]
pub enum RunnerError {
    #[error("GEMM error ({arch}, {m}x{n}x{k}): {detail}")]
    Gemm {
        arch: String,
        m: usize,
        n: usize,
        k: usize,
        #[source]
        detail: crate::kernel::GemmError,
    },

    #[error("attention error (heads={num_heads}, dim={head_dim}, seq={seq}): {detail}")]
    Attention {
        num_heads: usize,
        head_dim: usize,
        seq: usize,
        #[source]
        detail: AttentionError,
    },

    #[error("tensor computation error: {0}")]
    Tensor(String),

    #[error("CUDA error: {0}")]
    Cuda(#[from] CudaError),

    #[error("model error: {0}")]
    Model(String),

    #[error("model loading error: {0}")]
    ModelLoad(String),

    #[error("tokenizer error: {0}")]
    Tokenizer(String),

    #[error("remote discovery error: {0}")]
    Remote(String),

    #[error("GGUF header missing required field: {0}")]
    MissingHeaderField(String),

    #[error("GGUF parse error: {0}")]
    Gguf(#[from] pesti_gguf::GgufError),

    #[error("unspecified internal error: {0}")]
    Internal(String),

    #[error("kernel error: {0}")]
    Kernel(String),
}

impl From<crate::error::RunnerError> for RunnerError {
    fn from(e: crate::error::RunnerError) -> Self {
        match e {
            crate::error::RunnerError::Gemm {
                arch,
                m,
                n,
                k,
                detail,
            } => RunnerError::Gemm {
                arch,
                m,
                n,
                k,
                detail,
            },
            crate::error::RunnerError::Attention {
                num_heads,
                head_dim,
                seq,
                detail,
            } => RunnerError::Attention {
                num_heads,
                head_dim,
                seq,
                detail: AttentionError::LaunchFailed(detail.to_string()),
            },
            crate::error::RunnerError::Kernel(s) => RunnerError::Kernel(s),
            crate::error::RunnerError::Cuda(e) => {
                RunnerError::Cuda(CudaError::Other(e.to_string()))
            }
            crate::error::RunnerError::ModelLoad(s) => RunnerError::ModelLoad(s),
            crate::error::RunnerError::Tokenizer(s) => RunnerError::Tokenizer(s),
            crate::error::RunnerError::Device(s) => RunnerError::Internal(s),
            crate::error::RunnerError::Protocol(e) => RunnerError::Internal(e.to_string()),
            crate::error::RunnerError::Sqlite(e) => RunnerError::Internal(e.to_string()),
            crate::error::RunnerError::Json(e) => RunnerError::Internal(e.to_string()),
            crate::error::RunnerError::Gguf(e) => RunnerError::Gguf(e),
            crate::error::RunnerError::Asset(s) => RunnerError::Internal(s),
            crate::error::RunnerError::Internal(s) => RunnerError::Internal(s),
            crate::error::RunnerError::Dequant(name, msg) => {
                RunnerError::Internal(format!("dequant error for '{}': {}", name, msg))
            }
            crate::error::RunnerError::MissingHeaderField(s) => RunnerError::MissingHeaderField(s),
            crate::error::RunnerError::Dispatch(e) => RunnerError::Kernel(e.to_string()),
        }
    }
}

impl From<crate::kernel::DispatchError> for RunnerError {
    fn from(e: crate::kernel::DispatchError) -> Self {
        match e {
            crate::kernel::DispatchError::CudaNotAvailable => {
                RunnerError::Internal("CUDA not available".to_string())
            }
            crate::kernel::DispatchError::Transfer(s) => {
                RunnerError::Kernel(format!("buffer transfer failed: {}", s))
            }
            crate::kernel::DispatchError::Kernel(s) => RunnerError::Kernel(s),
            crate::kernel::DispatchError::ShapeMismatch { expected, got } => RunnerError::Internal(
                format!("shape mismatch: expected {}, got {}", expected, got),
            ),
            crate::kernel::DispatchError::Memory(s) => {
                RunnerError::Internal(format!("memory allocation failed: {}", s))
            }
            crate::kernel::DispatchError::GpuKernel(s) => RunnerError::Kernel(s),
        }
    }
}

pub type Result<T> = std::result::Result<T, RunnerError>;
