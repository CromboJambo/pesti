//! Kernel dispatch: bridges the tensor kernel layer to the transformer layer.
//!
//! The transformer layer (Linear, Attention, TransformerLayer) currently uses
//! raw `Vec<f32>` on the host. This module provides a dispatch context that
//! can route GEMM and attention operations to GPU or CPU based on availability,
//! handling buffer allocation, data transfers, and fallback transparently.
//!
//! ## Architecture
//!
//! ```text
//! TransformerLayer (CPU path)
//!     │
//!     ▼
//! DispatchContext  ← holds InferenceEngine + MemoryManager
//!     │
//!     ├── dispatch_linear()  → GPU GEMM or CPU fallback
//!     ├── dispatch_attention() → GPU attention or CPU fallback
//!     └── dispatch_gemm()    → raw GEMM with auto-transfer
//! ```
//!
//! ## Usage
//!
//! ```text
//! let ctx = DispatchContext::new(MemoryManager::new());
//!
//! // GPU-backed linear: weights go to device, matmul on GPU, result back to host
//! let out = ctx.dispatch_linear(&input, &weights, batch_size)?;
//!
//! // Explicit CPU fallback
//! let out = ctx.dispatch_linear_cpu(&input, &weights, batch_size)?;
//! ```

use super::delta_kvcache::DeltaKvCache;
use crate::error::RunnerError;
use crate::inference_engine::InferenceEngine;
#[cfg(feature = "cuda")]
use crate::kernel::attention::{
    AttentionArch, AttentionConfig, AttentionKernel, CpuAttentionKernel,
};
#[cfg(not(feature = "cuda"))]
use crate::kernel::attention_stub::{
    AttentionArch, AttentionConfig, AttentionKernel, CpuAttentionKernel,
};
use crate::kernel::candle_bridge;
#[cfg(feature = "cuda")]
use crate::kernel::cuda_bridge::CudaBridge;
use crate::kernel::device_buf::DeviceBuffer;
#[cfg(feature = "cuda")]
use crate::kernel::gemm::{CpuGemmKernel, GemmArch};
#[cfg(not(feature = "cuda"))]
use crate::kernel::gemm_stub::{CpuGemmKernel, GemmArch};
#[cfg(feature = "cuda")]
use crate::kernel::kvcache::Kvcache;
#[cfg(not(feature = "cuda"))]
use crate::kernel::kvcache_stub::Kvcache;
#[cfg(feature = "cuda")]
use crate::kernel::memory::MemoryManager;
#[cfg(not(feature = "cuda"))]
use crate::kernel::memory_stub::MemoryManager;
#[cfg(feature = "cuda")]
use crate::kernel::rope::CudaRopeKernel;
use crate::kernel::selector::ComputeArch;
use std::sync::Arc;

use candle_core::{DType, Device, Tensor};
use half::f16;
use tracing::{debug, warn};

// ── Execution Mode (Phase 2: Complexity Architecture) ──────────────────────

/// Resolved execution mode — determined once at init, not per-call.
///
/// Replaces the scattered `prefer_gpu && gpu_available()` checks that were
/// duplicated across every dispatch method. The mode is resolved at
/// construction time and only changes via explicit `re_detect_mode()`.
#[derive(Debug, Clone)]
pub enum ExecutionMode {
    /// CPU-only execution (no GPU detected or user disabled it)
    Cpu,
    /// GPU execution with specified backend and architecture
    Gpu {
        /// The GPU backend in use
        backend: GpuBackend,
        /// The detected compute architecture
        arch: ComputeArch,
    },
}

/// Available GPU backends.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuBackend {
    /// candle_bridge with CUDA feature (cuBLAS via Candle)
    CandleBridge,
    /// Direct CUDA calls (future)
    DirectCuda,
}

impl ExecutionMode {
    /// Get the compute architecture for kernel selection requests.
    pub fn arch(&self) -> ComputeArch {
        match self {
            ExecutionMode::Cpu => ComputeArch::Cpu,
            ExecutionMode::Gpu { arch, .. } => *arch,
        }
    }

    /// Whether this mode uses GPU execution.
    pub fn is_gpu(&self) -> bool {
        matches!(self, ExecutionMode::Gpu { .. })
    }
}

// ── Error types ────────────────────────────────────────────────────────────

/// Errors specific to the dispatch layer.
#[derive(Debug, thiserror::Error)]
pub enum DispatchError {
    #[error("CUDA not available")]
    CudaNotAvailable,

    #[error("buffer transfer failed: {0}")]
    Transfer(String),

    #[error("kernel dispatch failed: {0}")]
    Kernel(String),

    #[error("shape mismatch: expected {expected}, got {got}")]
    ShapeMismatch { expected: usize, got: usize },

    #[error("memory allocation failed: {0}")]
    Memory(String),

    #[error("GPU kernel returned error: {0}")]
    GpuKernel(String),
}

impl From<RunnerError> for DispatchError {
    fn from(e: RunnerError) -> Self {
        match e {
            RunnerError::Gemm {
                arch,
                m,
                n,
                k,
                detail,
            } => DispatchError::GpuKernel(format!(
                "GEMM(arch={arch}, m={m}, n={n}, k={k}): {detail}"
            )),
            RunnerError::Attention {
                num_heads,
                head_dim,
                seq,
                detail,
            } => DispatchError::GpuKernel(format!(
                "Attention(heads={num_heads}, dim={head_dim}, seq={seq}): {detail}"
            )),
            RunnerError::Kernel(msg) => DispatchError::Kernel(msg),
            other => DispatchError::Kernel(other.to_string()),
        }
    }
}

// ── DispatchContext ────────────────────────────────────────────────────────

/// Context that bridges the transformer layer to GPU/CPU tensor kernels.
///
/// Holds an `InferenceEngine` (with its GEMM + attention kernels) and a
/// `MemoryManager` for buffer allocation. Provides high-level dispatch
/// methods that handle buffer allocation, data transfer, kernel invocation,
/// and CPU fallback automatically.
pub struct DispatchContext {
    /// The inference engine with its GEMM and attention kernels.
    engine: InferenceEngine,
    /// Memory manager for device buffer allocation.
    memory: MemoryManager,
    /// Whether GPU path is preferred (true) or CPU-only (false).
    #[allow(dead_code)] // Retained for backward compat; `mode` is the source of truth
    prefer_gpu: bool,
    /// Resolved execution mode — determined once at init (Phase 2).
    /// Source of truth for arch selection in kernel requests.
    pub mode: ExecutionMode,
    /// Cached CPU attention kernel for fallback.
    cpu_attention: CpuAttentionKernel,
    /// Number of times a GPU op failed and fell back to CPU. Non-zero after a
    /// run means the GPU path is NOT fully working (e.g. OOM on a shared GPU)
    /// and results may be a CPU/GPU mix — check before trusting "GPU" numbers.
    gpu_fallback_count: std::sync::atomic::AtomicU32,
    /// Direct CUDA cuBLAS bridge for true F16 inference (Phase 1 of F16 spec).
    #[cfg(feature = "cuda")]
    cuda_bridge: Option<CudaBridge>,
    /// Memoized kernel selector — centralizes all "which kernel?" decisions.
    /// Adding a new kernel = one registry entry, not N dispatch method edits.
    kernel_selector: crate::kernel::selector::KernelSelector,
}

impl DispatchContext {
    /// Create a new dispatch context, auto-detecting GPU availability.
    ///
    /// When the `cuda` feature is enabled and a GPU is present, this builds a
    /// `Device::Cuda` engine (which initializes the CUDA runtime + GEMM kernel)
    /// and a CUDA-backed `MemoryManager` on the SAME stream the engine uses.
    /// Otherwise it falls back to a CPU-only engine and memory backend.
    pub fn new() -> Self {
        let device = Self::detect_device();
        let engine = InferenceEngine::new(device, DType::F32);
        let prefer_gpu = engine.gpu_available();
        let backend_desc = engine.backend_description();
        tracing::info!(backend = %backend_desc, "DispatchContext initialized");

        // The memory manager MUST share the engine's CUDA stream. Using a
        // separate stream (or the CPU backend) makes H2D/D2H race with kernel
        // launches and silently corrupts results.
        let memory = Self::build_memory(&engine);

        // Initialize direct CUDA cuBLAS bridge for true F16 inference (Phase 1)
        #[cfg(feature = "cuda")]
        let cuda_bridge = if prefer_gpu {
            match CudaBridge::new() {
                Ok(bridge) => {
                    tracing::info!("Direct CUDA cuBLAS bridge initialized (F16 inference enabled)");
                    Some(bridge)
                }
                Err(e) => {
                    tracing::warn!(error = %e, "Failed to init direct CUDA bridge, falling back to candle_bridge");
                    None
                }
            }
        } else {
            None
        };

        // Build the kernel selector with detected capabilities.
        // The SM version drives which CUDA kernels are registered.
        let cuda_sm = Self::detect_cuda_sm(&engine);
        let registry = crate::kernel::selector::KernelRegistry::detect(cuda_sm);
        let kernel_selector = crate::kernel::selector::KernelSelector::new(registry);

        // Phase 2: Resolve execution mode once at init.
        let mode = if prefer_gpu {
            ExecutionMode::Gpu {
                backend: GpuBackend::CandleBridge,
                arch: ComputeArch::Cuda {
                    sm: cuda_sm.unwrap_or(86),
                },
            }
        } else {
            ExecutionMode::Cpu
        };

        Self {
            engine,
            memory,
            prefer_gpu,
            mode,
            cpu_attention: CpuAttentionKernel::new(AttentionArch::Cpu),
            gpu_fallback_count: std::sync::atomic::AtomicU32::new(0),
            #[cfg(feature = "cuda")]
            cuda_bridge,
            kernel_selector,
        }
    }

    /// Detect the CUDA compute capability (SM version) if a GPU is available.
    /// Returns `None` for CPU-only builds or when detection fails.
    fn detect_cuda_sm(engine: &InferenceEngine) -> Option<u16> {
        #[cfg(feature = "cuda")]
        {
            if let Some(info) = engine.cuda_device_info() {
                let (major, minor) = info.compute_capability;
                return Some((major * 10 + minor) as u16);
            }
            None
        }
        #[cfg(not(feature = "cuda"))]
        {
            None
        }
    }

    /// Pick the target device: CUDA when the feature is on and a GPU exists.
    fn detect_device() -> Device {
        #[cfg(feature = "cuda")]
        {
            use crate::cuda_runtime::is_available;
            if is_available() {
                match Device::new_cuda(0) {
                    Ok(dev) => return dev,
                    Err(e) => {
                        tracing::warn!(error = %e, "CUDA device creation failed, using CPU");
                    }
                }
            }
            Device::Cpu
        }
        #[cfg(not(feature = "cuda"))]
        {
            Device::Cpu
        }
    }

    /// Build a memory manager that matches the engine's backend.
    fn build_memory(engine: &InferenceEngine) -> MemoryManager {
        #[cfg(feature = "cuda")]
        {
            if let (Some(stream), Some(info)) = (engine.cuda_stream(), engine.cuda_device_info())
                && let Some(rt) = engine.cuda_runtime()
            {
                // F-6: the backend must own the context its stream belongs to —
                // raw driver calls bind it before every operation, and the
                // ordinal travels with the device info.
                return MemoryManager::Cuda(
                    crate::kernel::memory::CudaMemoryBackend::with_device_info(
                        rt.context().clone(),
                        stream.clone(),
                        info.ordinal,
                        info.clone(),
                    ),
                );
            }
        }
        MemoryManager::Cpu(crate::kernel::CpuMemoryBackend::new(1024 * 1024))
    }

    /// Create a dispatch context with explicit GPU preference.
    pub fn with_gpu_preference(prefer_gpu: bool) -> Self {
        let engine = InferenceEngine::new(Device::Cpu, DType::F32);
        let backend_desc = engine.backend_description();
        tracing::info!(backend = %backend_desc, prefer_gpu, "DispatchContext initialized with GPU preference");

        #[cfg(feature = "cuda")]
        let cuda_bridge = if prefer_gpu {
            match CudaBridge::new() {
                Ok(bridge) => Some(bridge),
                Err(e) => {
                    tracing::warn!(error = %e, "Failed to init direct CUDA bridge");
                    None
                }
            }
        } else {
            None
        };

        // Phase 2: Resolve execution mode once at init.
        let mode = if prefer_gpu {
            let sm = Self::detect_cuda_sm(&engine);
            ExecutionMode::Gpu {
                backend: GpuBackend::CandleBridge,
                arch: ComputeArch::Cuda {
                    sm: sm.unwrap_or(86),
                },
            }
        } else {
            ExecutionMode::Cpu
        };

        Self {
            engine,
            memory: crate::kernel::MemoryManager::Cpu(crate::kernel::CpuMemoryBackend::new(
                1024 * 1024,
            )),
            prefer_gpu,
            mode,
            cpu_attention: CpuAttentionKernel::new(AttentionArch::Cpu),
            gpu_fallback_count: std::sync::atomic::AtomicU32::new(0),
            #[cfg(feature = "cuda")]
            cuda_bridge,
            kernel_selector: crate::kernel::selector::KernelSelector::new(
                crate::kernel::selector::KernelRegistry::detect(None),
            ),
        }
    }

    /// Create from an existing inference engine.
    pub fn from_engine(engine: InferenceEngine) -> Self {
        let prefer_gpu = engine.gpu_available();
        tracing::info!(gpu = %prefer_gpu, "DispatchContext::from_engine initialized");

        // Build a proper memory backend that matches the engine's GPU/CPU state
        let memory = Self::build_memory_from_engine(&engine);

        #[cfg(feature = "cuda")]
        let cuda_bridge = if prefer_gpu {
            match CudaBridge::new() {
                Ok(bridge) => Some(bridge),
                Err(e) => {
                    tracing::warn!(error = %e, "Failed to init direct CUDA bridge");
                    None
                }
            }
        } else {
            None
        };

        // Detect capabilities before moving engine into the struct.
        let cuda_sm = Self::detect_cuda_sm(&engine);
        let kernel_selector = crate::kernel::selector::KernelSelector::new(
            crate::kernel::selector::KernelRegistry::detect(cuda_sm),
        );

        Self {
            engine,
            memory,
            prefer_gpu,
            mode: if prefer_gpu {
                ExecutionMode::Gpu {
                    backend: GpuBackend::CandleBridge,
                    arch: ComputeArch::Cuda {
                        sm: cuda_sm.unwrap_or(86),
                    },
                }
            } else {
                ExecutionMode::Cpu
            },
            cpu_attention: CpuAttentionKernel::new(AttentionArch::Cpu),
            gpu_fallback_count: std::sync::atomic::AtomicU32::new(0),
            #[cfg(feature = "cuda")]
            cuda_bridge,
            kernel_selector,
        }
    }

    /// Build memory manager from an existing engine (mirrors build_memory logic).
    fn build_memory_from_engine(engine: &InferenceEngine) -> MemoryManager {
        #[cfg(feature = "cuda")]
        {
            if let (Some(stream), Some(info)) = (engine.cuda_stream(), engine.cuda_device_info())
                && let Some(rt) = engine.cuda_runtime()
            {
                // F-6: the backend must own the context its stream belongs to —
                // raw driver calls bind it before every operation, and the
                // ordinal travels with the device info.
                return MemoryManager::Cuda(
                    crate::kernel::memory::CudaMemoryBackend::with_device_info(
                        rt.context().clone(),
                        stream.clone(),
                        info.ordinal,
                        info.clone(),
                    ),
                );
            }
        }
        MemoryManager::Cpu(crate::kernel::CpuMemoryBackend::new(1024 * 1024))
    }

    /// Whether GPU path is preferred.
    pub fn prefer_gpu(&self) -> bool {
        self.prefer_gpu
    }

    /// Set GPU preference.
    pub fn set_prefer_gpu(&mut self, prefer_gpu: bool) {
        self.prefer_gpu = prefer_gpu;
    }

    /// Whether GPU is actually available (not just preferred).
    pub fn gpu_available(&self) -> bool {
        self.engine.gpu_available()
    }

    /// Re-detect execution mode and rebuild the kernel selector.
    /// Use this for explicit GPU state recovery (e.g., after driver crash or OOM).
    /// This is the only supported way to change execution mode at runtime —
    /// dispatch methods never re-check hardware state on their own.
    pub fn re_detect_mode(&mut self) {
        let prefer_gpu = self.engine.gpu_available();
        let mode = if prefer_gpu {
            #[cfg(feature = "cuda")]
            {
                let sm = Self::detect_cuda_sm(&self.engine);
                ExecutionMode::Gpu {
                    backend: GpuBackend::CandleBridge,
                    arch: ComputeArch::Cuda {
                        sm: sm.unwrap_or(86),
                    },
                }
            }
            #[cfg(not(feature = "cuda"))]
            {
                ExecutionMode::Cpu
            }
        } else {
            ExecutionMode::Cpu
        };
        self.mode = mode;
        // Rebuild the kernel registry and selector for the new mode.
        let cuda_sm = match &self.mode {
            ExecutionMode::Cpu => None,
            ExecutionMode::Gpu { arch, .. } => match arch {
                ComputeArch::Cuda { sm } => Some(*sm),
                _ => None,
            },
        };
        let registry = crate::kernel::selector::KernelRegistry::detect(cuda_sm);
        self.kernel_selector = crate::kernel::selector::KernelSelector::new(registry);
    }

    /// Whether the direct CUDA cuBLAS bridge for F16 inference is available.
    #[cfg(feature = "cuda")]
    pub fn cuda_bridge_available(&self) -> bool {
        self.cuda_bridge.is_some()
    }

    /// Get a reference to the CUDA bridge if available.
    #[cfg(feature = "cuda")]
    pub fn cuda_bridge(&self) -> Option<&CudaBridge> {
        self.cuda_bridge.as_ref()
    }

    /// Number of times a GPU operation failed and fell back to CPU since this
    /// context was created. A non-zero value after a run means the GPU path is
    /// not fully working (e.g. OOM on a busy GPU) and the results are a
    /// CPU/GPU mix — do not treat them as pure-GPU numbers.
    pub fn gpu_fallback_count(&self) -> u32 {
        self.gpu_fallback_count
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Get the GEMM architecture.
    pub fn gemm_arch(&self) -> GemmArch {
        self.engine.gemm_arch()
    }

    /// Get a reference to the kernel selector for dispatch decisions.
    pub fn kernel_selector(&self) -> &crate::kernel::selector::KernelSelector {
        &self.kernel_selector
    }

    // ── Core dispatch: GEMM ──────────────────────────────────────────────

    /// Dispatch a GEMM operation: C = alpha * A @ B + beta * C.
    ///
    /// A: [m x k] f16, B: [k x n] f16, C: [m x n] f32
    ///
    /// If GPU is preferred and available:
    ///   1. Allocate device buffers for A, B, C
    ///   2. Transfer A and B to device
    ///   3. Launch GPU GEMM kernel
    ///   4. Transfer result C back to host
    ///
    /// Falls back to CPU if GPU is unavailable or fails.
    pub fn dispatch_gemm(
        &self,
        a_host: &[f16],
        b_host: &[f16],
        c_init: Option<&[f32]>,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        beta: f32,
    ) -> Result<Vec<f32>, DispatchError> {
        use crate::kernel::selector::{ComputeArch, KernelDType, KernelId, KernelRequest};
        use crate::profiler;

        let c_len = m * n;

        // Phase 2: Use ExecutionMode instead of per-call GPU availability checks.
        let arch = self.mode.arch();

        let req = KernelRequest::gemm(arch, KernelDType::F16, m, n, k);
        let selected = self.kernel_selector.select_ref(&req);
        debug!(m, n, k, selected = %selected, "GEMM: kernel selected");

        match selected {
            KernelId::CudaDirectHgemm | KernelId::CudaCublasHgemm => {} // GPU path below
            _ => return self.dispatch_gemm_cpu(a_host, b_host, c_init, m, n, k, alpha, beta),
        }

        // GPU path: allocate device buffers
        let a_bytes = std::mem::size_of_val(a_host);
        let b_bytes = std::mem::size_of_val(b_host);
        let c_bytes = c_len * std::mem::size_of::<f32>();

        let _alloc_timer = profiler::time(profiler::KernelCategory::Alloc);
        let a_handle = self
            .memory
            .alloc(a_bytes)
            .map_err(|e| DispatchError::Memory(format!("alloc A: {e}")))?;
        let b_handle = self
            .memory
            .alloc(b_bytes)
            .map_err(|e| DispatchError::Memory(format!("alloc B: {e}")))?;
        let c_handle = self
            .memory
            .alloc(c_bytes)
            .map_err(|e| DispatchError::Memory(format!("alloc C: {e}")))?;
        drop(_alloc_timer);

        let a_buf = DeviceBuffer::<f16>::from_backend(a_handle, a_host.len());
        let b_buf = DeviceBuffer::<f16>::from_backend(b_handle, b_host.len());
        let mut c_buf = DeviceBuffer::<f32>::from_backend(c_handle, c_len);

        // Transfer inputs to device
        let a_bytes_raw: &[u8] =
            unsafe { std::slice::from_raw_parts(a_host.as_ptr() as *const u8, a_bytes) };
        let _h2d_timer = profiler::time(profiler::KernelCategory::H2DTransfer);
        self.memory
            .h2d(a_bytes_raw, a_handle)
            .map_err(|e| DispatchError::Transfer(format!("H2D A: {e}")))?;

        let b_bytes_raw: &[u8] =
            unsafe { std::slice::from_raw_parts(b_host.as_ptr() as *const u8, b_bytes) };
        self.memory
            .h2d(b_bytes_raw, b_handle)
            .map_err(|e| DispatchError::Transfer(format!("H2D B: {e}")))?;
        drop(_h2d_timer);

        // Initialize C if provided
        if let Some(c_init_data) = c_init {
            let c_init_bytes: &[u8] = unsafe {
                std::slice::from_raw_parts(
                    c_init_data.as_ptr() as *const u8,
                    std::mem::size_of_val(c_init_data),
                )
            };
            self.memory
                .h2d(c_init_bytes, c_handle)
                .map_err(|e| DispatchError::Transfer(format!("H2D C init: {e}")))?;
        }

        // Dispatch to GPU. If the matmul fails (e.g. OOM on a shared GPU, or a
        // kernel-launch error), fall back to the CPU GEMM rather than reading
        // back an allocated-but-never-written C buffer as zeros — a silently
        // zeroed output would corrupt the logits with no indication that the
        // GPU path failed. (Previously this was `let _result = matmul(...)`,
        // which swallowed the error and returned zeros.)
        let _gemm_timer = profiler::time(profiler::KernelCategory::Gemm);
        let matmul_ok = self
            .engine
            .matmul(alpha, &a_buf, &b_buf, beta, &mut c_buf, m, n, k)
            .is_ok();
        drop(_gemm_timer);

        // Transfer result back to host (only meaningful if the matmul ran).
        let mut c_host = vec![0.0f32; c_len];
        let mut d2h_ok = false;
        if matmul_ok {
            let c_bytes_out: &mut [u8] =
                unsafe { std::slice::from_raw_parts_mut(c_host.as_mut_ptr() as *mut u8, c_bytes) };
            let _d2h_timer = profiler::time(profiler::KernelCategory::D2HTransfer);
            d2h_ok = self.memory.d2h(c_handle, c_bytes_out).is_ok();
            drop(_d2h_timer);

            if d2h_ok {
                let _sync_timer = profiler::time(profiler::KernelCategory::Sync);
                if self.memory.sync().is_err() {
                    d2h_ok = false;
                }
                drop(_sync_timer);
            }
        }

        // Free device buffers. `RawHandle` has no Drop, so every GEMM call
        // leaked A+B+C (~1 GB for the output head) — the source of the
        // CUDA_ERROR_OUT_OF_MEMORY during multi-token generation.
        let _ = self.memory.free(a_handle);
        let _ = self.memory.free(b_handle);
        let _ = self.memory.free(c_handle);

        if !matmul_ok || !d2h_ok {
            self.gpu_fallback_count
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            warn!(
                matmul_ok,
                d2h_ok, "GEMM dispatch: GPU path failed, falling back to CPU GEMM"
            );
            return self.dispatch_gemm_cpu(a_host, b_host, c_init, m, n, k, alpha, beta);
        }

        Ok(c_host)
    }

    /// CPU-only GEMM dispatch.
    ///
    /// Computes C = alpha * A @ B + beta * C where:
    ///   A: [m x k] f16, B: [k x n] f16, C: [m x n] f32
    pub fn dispatch_gemm_cpu(
        &self,
        a_host: &[f16],
        b_host: &[f16],
        c_init: Option<&[f32]>,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        beta: f32,
    ) -> Result<Vec<f32>, DispatchError> {
        let c_len = m * n;
        let mut c = if let Some(c_init_data) = c_init {
            c_init_data.to_vec()
        } else {
            vec![0.0f32; c_len]
        };

        // Direct f16→f32 GEMM: C[i,j] = alpha * sum_k(A[i,k] * B[k,j]) + beta * C[i,j]
        for i in 0..m {
            for j in 0..n {
                let mut sum = 0.0f32;
                for kk in 0..k {
                    sum += a_host[i * k + kk].to_f32() * b_host[kk * n + j].to_f32();
                }
                c[i * n + j] = alpha * sum + beta * c[i * n + j];
            }
        }
        Ok(c)
    }

    // ── Core dispatch: Linear ────────────────────────────────────────────

    /// Dispatch a linear layer forward pass: y = x @ W^T + bias.
    ///
    /// x: [batch_size, in_features] f32
    /// W: [out_features, in_features] f16 (weight matrix)
    /// bias: [out_features] f32 (optional)
    /// weight_t_gpu: optional pre-built GPU tensor of the transposed weight
    ///   matrix [in_features, out_features] (see `LinearDispatch`). When
    ///   provided, the per-call host transpose + full weight re-upload to the
    ///   device is skipped — decode steps become kernel-only.
    ///
    /// Returns: [batch_size, out_features] f32
    ///
    /// Automatically dispatches to GPU if available, falls back to CPU.
    /// When GPU is available, uses `candle_bridge::gemm` for GPU-accelerated
    /// matrix multiplication via candle-core's CUDA backend.
    #[cfg(feature = "cuda")]
    /// Dispatch linear layer using the kernel selector.
    ///
    /// Selection logic: query the kernel registry for the best GEMM kernel
    /// matching (arch, dtype) constraints, then execute that path.
    #[cfg(feature = "cuda")]
    pub fn dispatch_linear(
        &self,
        x: &[f32],
        weights: &[f16],
        bias: Option<&[f32]>,
        in_features: usize,
        out_features: usize,
        batch_size: usize,
        #[cfg(feature = "cuda")] weight_t_gpu: Option<&Tensor>,
    ) -> Result<Vec<f32>, DispatchError> {
        use crate::kernel::selector::{ComputeArch, KernelDType, KernelId, KernelRequest};

        let m = batch_size;
        let k = in_features;
        let n = out_features;

        // Validate weight shape
        assert_eq!(
            weights.len(),
            n * k,
            "Weight shape mismatch: expected {} elements ({}×{}), got {}",
            n * k,
            n,
            k,
            weights.len()
        );

        // Convert input to f16 for GPU
        let x_f16: Vec<f16> = x.iter().map(|v| f16::from_f32(*v)).collect();

        // Phase 2: Use ExecutionMode instead of per-call GPU availability checks.
        let arch = self.mode.arch();

        // Query the kernel selector for the best GEMM kernel
        let req = KernelRequest::linear(arch, KernelDType::F16, m, k, n);
        let selected = self.kernel_selector.select_ref(&req);
        debug!(m, n, k, selected = %selected, "Linear: kernel selected");

        // Execute the selected kernel path
        let result = match selected {
            KernelId::CudaDirectHgemm => {
                if let Some(bridge) = self.cuda_bridge() {
                    bridge
                        .gemm_f16(&x_f16, weights, m, n, k)
                        .map(|r| r.to_vec())
                        .map_err(|e| DispatchError::Kernel(format!("cuda_bridge::gemm_f16: {e}")))?
                } else {
                    // Bridge unavailable at runtime — fall back to CPU path
                    self.dispatch_linear_cpu_path(&x_f16, weights, m, n, k)?
                }
            }
            KernelId::CudaCublasHgemm => {
                self.dispatch_linear_candle_bridge(&x_f16, weights, m, n, k, weight_t_gpu)?
            }
            _ => {
                // CPU baseline (or fallback from failed GPU selection)
                self.dispatch_linear_cpu_path(&x_f16, weights, m, n, k)?
            }
        };

        Ok(self.add_bias(result, bias, batch_size, out_features))
    }

    /// CPU fallback path for linear (shared between CUDA and non-CUDA builds).
    fn dispatch_linear_cpu_path(
        &self,
        x_f16: &[f16],
        weights: &[f16],
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<Vec<f32>, DispatchError> {
        debug!(m, n, k, "Linear: using CPU GEMM");
        let w_t = Self::transpose_weights(weights, k, n);
        Ok(self.dispatch_gemm_cpu(x_f16, &w_t, None, m, n, k, 1.0, 0.0)?)
    }

    /// Candle bridge GPU path for linear.
    #[cfg(feature = "cuda")]
    fn dispatch_linear_candle_bridge(
        &self,
        x_f16: &[f16],
        weights: &[f16],
        m: usize,
        n: usize,
        k: usize,
        weight_t_gpu: Option<&Tensor>,
    ) -> Result<Vec<f32>, DispatchError> {
        debug!(m, n, k, "Linear: using candle_bridge::gemm (GPU)");
        let a_t = Tensor::from_vec(
            x_f16.iter().map(|&v| v.to_f32()).collect::<Vec<_>>(),
            (m, k),
            crate::kernel::candle_bridge::bridge_device(),
        )
        .map_err(|e| DispatchError::Kernel(format!("x tensor: {e}")))?;

        if let Some(b_t) = weight_t_gpu {
            candle_bridge::gemm_with_tensors(&a_t, b_t, None, m, k, n, 1.0, 0.0).map_err(|e| {
                DispatchError::Kernel(format!("candle_bridge::gemm_with_tensors: {e}"))
            })
        } else {
            let w_t = Self::transpose_weights(weights, k, n);
            candle_bridge::gemm(x_f16, &w_t, None, m, k, n, 1.0, 0.0)
                .map_err(|e| DispatchError::Kernel(format!("candle_bridge::gemm: {e}")))
        }
    }

    /// Add bias to result in-place. Returns the modified vector.
    fn add_bias(
        &self,
        mut result: Vec<f32>,
        bias: Option<&[f32]>,
        batch_size: usize,
        out_features: usize,
    ) -> Vec<f32> {
        if let Some(b) = bias {
            for b_idx in 0..batch_size {
                for o in 0..out_features {
                    result[b_idx * out_features + o] += b[o];
                }
            }
        }
        result
    }

    /// Transpose weights from [out, in] layout to [in, out] for GEMM.
    fn transpose_weights(weights: &[f16], k: usize, n: usize) -> Vec<f16> {
        let mut out = Vec::with_capacity(k * n);
        for i in 0..k {
            for j in 0..n {
                out.push(weights[j * k + i]);
            }
        }
        out
    }

    /// Get the detected CUDA SM version (defaults to 86 if unknown).
    fn cuda_sm(&self) -> u16 {
        #[cfg(feature = "cuda")]
        {
            self.engine
                .cuda_device_info()
                .map(|info| {
                    let (major, minor) = info.compute_capability;
                    (major as u16) * 10 + (minor as u16)
                })
                .unwrap_or(86)
        }
        #[cfg(not(feature = "cuda"))]
        {
            0
        }
    }

    #[cfg(not(feature = "cuda"))]
    pub fn dispatch_linear(
        &self,
        x: &[f32],
        weights: &[f16],
        bias: Option<&[f32]>,
        in_features: usize,
        out_features: usize,
        batch_size: usize,
    ) -> Result<Vec<f32>, DispatchError> {
        let m = batch_size;
        let k = in_features;
        let n = out_features;

        // Convert input to f16 for GPU
        let x_f16: Vec<f16> = x.iter().map(|v| f16::from_f32(*v)).collect();

        // Transpose weights: W is [out, in], need [in, out] for GEMM
        // W^T[i,j] = W[j,i]
        let w_t: Vec<f16> = {
            let mut out = Vec::with_capacity(k * n);
            for i in 0..k {
                for j in 0..n {
                    out.push(weights[j * k + i]);
                }
            }
            out
        };

        // CPU-only path (non-CUDA build) — no GPU dispatch needed
        debug!(m, n, k, "Linear: using CPU GEMM");
        let mut result = self.dispatch_gemm_cpu(&x_f16, &w_t, None, m, n, k, 1.0, 0.0)?;

        // Add bias if present
        if let Some(b) = bias {
            for b_idx in 0..batch_size {
                for o in 0..out_features {
                    result[b_idx * out_features + o] += b[o];
                }
            }
        }

        Ok(result)
    }

    /// CPU-only linear forward pass.
    pub fn dispatch_linear_cpu(
        &self,
        x: &[f32],
        weights: &[f32],
        bias: Option<&[f32]>,
        in_features: usize,
        out_features: usize,
        batch_size: usize,
    ) -> Result<Vec<f32>, DispatchError> {
        let mut output = vec![0.0f32; batch_size * out_features];

        for b in 0..batch_size {
            let x_start = b * in_features;
            for o in 0..out_features {
                let mut sum = 0.0f32;
                for i in 0..in_features {
                    sum += x[x_start + i] * weights[o * in_features + i];
                }
                if let Some(bias) = bias {
                    sum += bias[o];
                }
                output[b * out_features + o] = sum;
            }
        }

        Ok(output)
    }

    // ── Core dispatch: Attention ─────────────────────────────────────────

    /// Dispatch attention: softmax(Q @ K^T / sqrt(head_dim)) @ V.
    ///
    /// query: [query_seq_len, num_heads * head_dim] f16
    /// key_cache: KV cache containing K
    /// value_cache: KV cache containing V
    ///
    /// Returns: [query_seq_len, num_heads * head_dim] f32
    pub fn dispatch_attention(
        &self,
        query: &[f16],
        key_cache: &Kvcache,
        value_cache: &Kvcache,
        num_heads: usize,
        head_dim: usize,
        max_seq: usize,
    ) -> Result<Vec<f32>, DispatchError> {
        let query_seq_len = query.len() / (num_heads * head_dim);
        let config = AttentionConfig {
            num_heads,
            head_dim,
            max_seq,
            arch: AttentionArch::default(),
            use_tma: true,
            block_size: 0,
            rope_base: 10000.0,
            max_pos: 32768,
            scale: 1.0 / (head_dim as f32).sqrt(),
        };

        // CPU-only path to eliminate H2D overhead and precision loss from repeated transfers
        debug!(
            m = query_seq_len * num_heads,
            n = max_seq,
            "Attention dispatch: CPU path (no H2D)"
        );

        // Allocate device buffer for query only (one-way transfer), then pull result back once
        let query_bytes = std::mem::size_of_val(query);
        let query_handle = self
            .memory
            .alloc(query_bytes)
            .map_err(|e| DispatchError::Memory(format!("alloc query: {e}")))?;

        // One H2D transfer (no D2H intermediate for softmax)
        let query_bytes_raw: &[u8] =
            unsafe { std::slice::from_raw_parts(query.as_ptr() as *const u8, query_bytes) };
        self.memory
            .h2d(query_bytes_raw, query_handle)
            .map_err(|e| DispatchError::Transfer(format!("H2D query: {e}")))?;

        let query_buf = DeviceBuffer::<f16>::from_backend(query_handle, query.len());

        // Run CPU attention (still expects device buffer, but extracts to host internally)
        let result_buf = self
            .cpu_attention
            .forward(&query_buf, key_cache, value_cache, None, &config)
            .map_err(|e| DispatchError::Kernel(format!("CPU attention: {e}")))?;

        // One final D2H transfer to get Vec<f32> output (no intermediate softmax H2D)
        let out_dim = num_heads * head_dim;
        let result_len = query_seq_len * out_dim;
        let mut result_host = vec![0.0f32; result_len];
        let result_bytes: &mut [u8] = unsafe {
            std::slice::from_raw_parts_mut(result_host.as_mut_ptr() as *mut u8, result_len * 4)
        };
        self.memory
            .d2h(result_buf.handle(), result_bytes)
            .map_err(|e| DispatchError::Transfer(format!("D2H attention: {e}")))?;

        Ok(result_host)
    }

    // ── Utility ──────────────────────────────────────────────────────────

    /// Get device info string.
    pub fn device_info(&self) -> String {
        self.engine
            .full_device_info()
            .unwrap_or_else(|_| "unknown".to_string())
    }

    /// List available devices.
    #[cfg(feature = "cuda")]
    pub fn list_devices(&self) -> Vec<crate::cuda_runtime::CudaDeviceInfo> {
        crate::cuda_runtime::enumerate_devices().unwrap_or_default()
    }
}

impl Default for DispatchContext {
    fn default() -> Self {
        Self::new()
    }
}

// ── LinearDispatch: GPU-aware linear layer ─────────────────────────────────

/// A linear layer that can dispatch to GPU or CPU.
///
/// Wraps weight matrix + bias and provides `forward()` that automatically
/// picks the best backend. Uses the trait-based LinearLayer API internally.
pub struct LinearDispatch {
    inner: Box<dyn crate::kernel::linear::LinearLayer>,
}

impl Clone for LinearDispatch {
    fn clone(&self) -> Self {
        Self {
            inner: self.inner.clone_layer(),
        }
    }
}

impl LinearDispatch {
    pub fn new(
        _weights_f16: Vec<f16>,
        weights_f32: Vec<f32>,
        bias: Option<Vec<f32>>,
        in_features: usize,
        out_features: usize,
    ) -> Self {
        use crate::kernel::linear::new_linear_layer;
        // Use f32 weights directly (no precision loss from f32→f16→f32 round-trip)
        let inner = new_linear_layer(weights_f32, bias, in_features, out_features);
        Self { inner }
    }

    /// Forward pass — delegates to the underlying LinearLayer trait object.
    pub fn forward(
        &self,
        _ctx: &DispatchContext,
        x: &[f32],
        batch_size: usize,
    ) -> Result<Vec<f32>, DispatchError> {
        self.inner
            .forward(x, batch_size)
            .map_err(|e| DispatchError::Kernel(e.to_string()))
    }

    pub fn in_features(&self) -> usize {
        self.inner.in_features()
    }

    pub fn out_features(&self) -> usize {
        self.inner.out_features()
    }
}

// ── AttentionDispatch: GPU-aware attention layer ───────────────────────────

/// An attention layer that can dispatch to GPU or CPU.
#[derive(Clone)]
pub struct AttentionDispatch {
    pub wq: LinearDispatch,
    pub wk: LinearDispatch,
    pub wv: LinearDispatch,
    pub wo: LinearDispatch,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub kv_dim: usize,
    /// RoPE base (theta). Qwen2.5 uses 1e6, not the 1e4 LLaMA default —
    /// must come from the model config, never hardcoded.
    pub rope_base: f32,
    /// Optional fused attention kernel for GPU acceleration (set after construction).
    #[cfg(feature = "cuda")]
    pub fused_kernel: Option<crate::kernel::fused_attention_conformant::FusedAttentionKernel>,
    /// Phase 1 fused decode attention kernel (single-query softmax + weighted sum).
    #[cfg(feature = "cuda")]
    pub fused_decode_kernel:
        Option<crate::kernel::fused_decode_attention::FusedDecodeAttentionKernel>,
    /// Route C delta-aware fused decode attention kernel (reads i8 deltas directly).
    #[cfg(feature = "cuda")]
    pub delta_decode_kernel:
        Option<crate::kernel::fused_decode_attention_delta::DeltaFusedDecodeAttentionKernel>,
    /// Pre-compiled CUDA rope kernel for GPU acceleration (set after construction).
    #[cfg(feature = "cuda")]
    pub rope_kernel: Option<Arc<CudaRopeKernel>>,
    /// Q4_K quantized KV cache (enables compressed KV storage during decode).
    #[cfg(feature = "cuda")]
    pub q4k_kvcache: Option<crate::kernel::q4k_kvcache::Q4KVCache>,
}

impl AttentionDispatch {
    /// Create a new AttentionDispatch with optional fused attention kernel.
    pub fn new(
        wq: LinearDispatch,
        wk: LinearDispatch,
        wv: LinearDispatch,
        wo: LinearDispatch,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        rope_base: f32,
    ) -> Self {
        let kv_dim = num_kv_heads * head_dim;
        #[cfg(feature = "cuda")]
        let fused_kernel = None; // Will be set via set_fused_kernel() after CUDA init
        #[cfg(feature = "cuda")]
        let fused_decode_kernel = None; // Will be set via set_fused_decode_kernel() after CUDA init
        #[cfg(feature = "cuda")]
        let delta_decode_kernel = None; // Will be set via set_delta_decode_kernel() after CUDA init

        Self {
            wq,
            wk,
            wv,
            wo,
            num_heads,
            num_kv_heads,
            head_dim,
            kv_dim,
            rope_base,
            #[cfg(feature = "cuda")]
            fused_kernel,
            #[cfg(feature = "cuda")]
            fused_decode_kernel,
            #[cfg(feature = "cuda")]
            delta_decode_kernel,
            #[cfg(feature = "cuda")]
            rope_kernel: None,
            #[cfg(feature = "cuda")]
            q4k_kvcache: None,
        }
    }

    /// Set the fused attention kernel for GPU acceleration.
    #[cfg(feature = "cuda")]
    pub fn set_fused_kernel(
        &mut self,
        kernel: crate::kernel::fused_attention_conformant::FusedAttentionKernel,
    ) {
        self.fused_kernel = Some(kernel);
    }

    /// Set the Phase 1 fused decode attention kernel (single-query softmax + weighted sum).
    #[cfg(feature = "cuda")]
    pub fn set_fused_decode_kernel(
        &mut self,
        kernel: crate::kernel::fused_decode_attention::FusedDecodeAttentionKernel,
    ) {
        self.fused_decode_kernel = Some(kernel);
    }

    /// Set the Route C delta-aware fused decode attention kernel.
    #[cfg(feature = "cuda")]
    pub fn set_delta_decode_kernel(
        &mut self,
        kernel: crate::kernel::fused_decode_attention_delta::DeltaFusedDecodeAttentionKernel,
    ) {
        self.delta_decode_kernel = Some(kernel);
    }

    /// Check if the delta-aware decode kernel is available.
    #[cfg(feature = "cuda")]
    pub fn has_delta_decode_kernel(&self) -> bool {
        self.delta_decode_kernel.is_some()
    }

    /// Set the pre-compiled CUDA rope kernel for GPU acceleration.
    #[cfg(feature = "cuda")]
    pub fn set_rope_kernel(&mut self, kernel: Arc<CudaRopeKernel>) {
        self.rope_kernel = Some(kernel);
    }

    /// Set Q4_K quantized KV cache (enables compressed KV storage during decode).
    #[cfg(feature = "cuda")]
    pub fn set_q4k_kvcache(&mut self, cache: crate::kernel::q4k_kvcache::Q4KVCache) {
        self.q4k_kvcache = Some(cache);
    }

    /// Check if fused attention kernel is available.
    #[cfg(feature = "cuda")]
    fn has_fused_kernel(&self) -> bool {
        self.fused_kernel.is_some()
    }

    /// Check if Phase 1 fused decode attention kernel is available.
    #[cfg(feature = "cuda")]
    fn has_fused_decode_kernel(&self) -> bool {
        self.fused_decode_kernel.is_some()
    }

    /// Check if fused attention kernel is available (CPU builds always false).
    #[cfg(not(feature = "cuda"))]
    fn has_fused_kernel(&self) -> bool {
        false
    }
    /// Compute scaled dot-product attention with dispatch.
    ///
    /// 1. Q/K/V projections (GPU or CPU via dispatch context)
    /// 2. RoPE on Q and K
    /// 3. softmax(Q @ K^T / sqrt(head_dim)) @ V
    /// 4. Output projection (wo)
    ///
    /// Takes `&self`: the KV caches are passed in as `&mut Kvcache`, so the
    /// dispatch layer itself is not mutated. (Relaxed from `&mut self` so the
    /// pre-built cached layers can be borrowed immutably across decode steps.)
    pub fn forward(
        &self,
        ctx: &DispatchContext,
        x: &[f32],
        batch_size: usize,
        seq_len: usize,
        start_pos: usize,
        key_cache: &mut Kvcache,
        value_cache: &mut Kvcache,
        delta_cache: &mut Option<DeltaKvCache>,
    ) -> Result<Vec<f32>, DispatchError> {
        let embed_dim = self.num_heads * self.head_dim;
        let scale = 1.0 / (self.head_dim as f32).sqrt();

        // Q/K/V projections (GPU or CPU)
        let effective_batch = batch_size * seq_len;
        let q = self.wq.forward(ctx, x, effective_batch)?;
        let k = self.wk.forward(ctx, x, effective_batch)?;
        let v = self.wv.forward(ctx, x, effective_batch)?;

        // Selector-based dispatch: decide GPU vs CPU attention via the kernel registry.
        use crate::kernel::selector::{ComputeArch, KernelDType, KernelId, KernelRequest};

        // Phase 2: Use ExecutionMode instead of per-call GPU availability checks.
        let arch = ctx.mode.arch();

        let req = KernelRequest::attention(arch, KernelDType::F16, seq_len, start_pos);
        let selected = ctx.kernel_selector().select_ref(&req);
        debug!(seq_len, cache_len = start_pos, selected = %selected, "Attention: kernel selected");

        match selected {
            KernelId::CudaAttentionFused | KernelId::CudaAttentionDecodeFused => {
                return self.forward_gpu(
                    ctx,
                    &q,
                    &k,
                    &v,
                    batch_size,
                    seq_len,
                    start_pos,
                    key_cache,
                    value_cache,
                    delta_cache,
                    scale,
                );
            }
            _ => {} // CPU path below
        }

        // CPU fallback: RoPE + manual SDPA
        let mut q_rope = q.clone();
        let mut k_rope = k.clone();
        self.apply_rope(&mut q_rope, &mut k_rope, seq_len, start_pos);

        let kv_dim = self.num_kv_heads * self.head_dim;
        for pos in 0..seq_len {
            let global_pos = start_pos + pos;
            let k_start = pos * kv_dim;
            let k_row: Vec<f16> = k_rope[k_start..(k_start + kv_dim)]
                .iter()
                .map(|&v| half::f16::from_f32(v))
                .collect();
            let v_start = pos * kv_dim;
            let v_row: Vec<f16> = v[v_start..(v_start + kv_dim)]
                .iter()
                .map(|&v| half::f16::from_f32(v))
                .collect();
            // Write each tensor into its OWN cache's OWN region only.
            // Do NOT use write_kv_at here: it writes K AND V into one buffer,
            // and with separate key/value caches that cross-contaminates each
            // cache's unused region (harmless to region-selective CPU readers,
            // corrupting to whole-buffer GPU readers). See Kvcache::write_kv_at
            // docs and the `kv_write_no_cross_contamination` regression test.
            key_cache.write_k_at(global_pos, &k_row).map_err(|e| {
                DispatchError::Kernel(format!("KV cache K write at pos {global_pos}: {e}"))
            })?;
            value_cache.write_v_at(global_pos, &v_row).map_err(|e| {
                DispatchError::Kernel(format!("KV cache V write at pos {global_pos}: {e}"))
            })?;
        }

        let mut output = vec![0.0f32; batch_size * seq_len * embed_dim];
        let cache_len = start_pos + seq_len;
        let heads_per_group = self.num_heads / self.num_kv_heads;

        // Flash attention optimization: use blocked GEMM for score computation
        // instead of scalar dot products. Extract K/V matrices per KV head once,
        // then compute scores via Q @ K^T and output via scores @ V.
        let gemm = CpuGemmKernel::new();

        for b in 0..batch_size {
            // For each KV head group, extract the full K and V matrices from cache.
            // Layout: [cache_len × head_dim] — row j is position j's vector.
            let mut k_matrices: Vec<Vec<f32>> = Vec::with_capacity(self.num_kv_heads);
            let mut v_matrices: Vec<Vec<f32>> = Vec::with_capacity(self.num_kv_heads);

            for group in 0..self.num_kv_heads {
                let mut k_mat = vec![0.0f32; cache_len * self.head_dim];
                let mut v_mat = vec![0.0f32; cache_len * self.head_dim];
                for j in 0..cache_len {
                    let k_slice =
                        Self::extract_head_slice(key_cache, true, group, j, self.head_dim);
                    let v_slice =
                        Self::extract_head_slice(value_cache, false, group, j, self.head_dim);
                    if k_slice.len() == self.head_dim {
                        for d in 0..self.head_dim {
                            k_mat[j * self.head_dim + d] = k_slice[d].to_f32();
                        }
                    }
                    if v_slice.len() == self.head_dim {
                        for d in 0..self.head_dim {
                            v_mat[j * self.head_dim + d] = v_slice[d].to_f32();
                        }
                    }
                }
                k_matrices.push(k_mat);
                v_matrices.push(v_mat);
            }

            // For each position in the chunk, compute attention using GEMM.
            for pos in 0..seq_len {
                let q_idx = (b * seq_len + pos) * embed_dim;
                let mut attn_output = vec![0.0f32; self.num_heads * self.head_dim];

                // Causal mask: position `pos` can only attend to 0..(start_pos + pos)
                let max_causal_j = (start_pos + pos).min(cache_len - 1);

                for h in 0..self.num_heads {
                    let group = h / heads_per_group;
                    let q_head =
                        &q_rope[q_idx + h * self.head_dim..q_idx + (h + 1) * self.head_dim];
                    let k_mat = &k_matrices[group];
                    let v_mat = &v_matrices[group];

                    // scores[j] = scale * dot(q_head, k_mat[j]) for j in 0..=max_causal_j
                    // Use GEMM: [1 × head_dim] @ [cache_len × head_dim]^T → [1 × cache_len]
                    let mut scores = vec![f32::NEG_INFINITY; cache_len];
                    // Compute scores for all causal positions (including position 0).
                    // max_causal_j is always >= 0 here since cache_len >= 1.
                    {
                        // Extract causal portion of K matrix
                        let k_causal = &k_mat[..(max_causal_j + 1) * self.head_dim];
                        gemm.gemm_f32_t(
                            q_head,
                            k_causal,
                            &mut scores[..max_causal_j + 1],
                            1,
                            max_causal_j + 1,
                            self.head_dim,
                            scale,
                            0.0,
                        )
                        .ok();
                    }

                    // Per-head numerically-stable softmax (only over causal positions).
                    let causal_scores = &mut scores[..max_causal_j + 1];
                    let max_val = causal_scores
                        .iter()
                        .cloned()
                        .fold(f32::NEG_INFINITY, f32::max);
                    let exp_sum: f32 = causal_scores.iter().map(|w| (*w - max_val).exp()).sum();
                    let inv_sum = if exp_sum > 0.0 {
                        1.0 / exp_sum
                    } else {
                        1.0 / (max_causal_j + 1) as f32
                    };

                    // Normalize scores in-place to get attention weights.
                    for w in causal_scores.iter_mut() {
                        *w = (*w - max_val).exp() * inv_sum;
                    }

                    // attn_out[d] = sum_j weights[j] * v_mat[j][d]
                    // Use GEMM: [1 × (max_causal_j+1)] @ [(max_causal_j+1) × head_dim] → [1 × head_dim]
                    let v_causal = &v_mat[..(max_causal_j + 1) * self.head_dim];
                    gemm.gemm_f32(
                        causal_scores,
                        v_causal,
                        &mut attn_output[h * self.head_dim..(h + 1) * self.head_dim],
                        1,
                        self.head_dim,
                        max_causal_j + 1,
                        1.0,
                        0.0,
                    )
                    .ok();
                }

                let wo_output = self.wo.forward(ctx, &attn_output, 1)?;
                for i in 0..embed_dim {
                    output[(b * seq_len + pos) * embed_dim + i] = wo_output[i];
                }
            }
        }

        Ok(output)
    }

    /// Apply RoPE (Rotary Positional Embeddings) to Q and K.
    fn apply_rope(&self, q: &mut [f32], k: &mut [f32], seq_len: usize, start_pos: usize) {
        let dim = self.head_dim;
        // inv_freq[i] = rope_base^(-2i/dim). Base comes from the model config
        // (Qwen2.5 = 1e6); hardcoding 1e4 here silently corrupted attention.
        let inv_freq: Vec<f32> = (0..dim / 2)
            .map(|i| 1.0 / self.rope_base.powf(2.0 * i as f32 / dim as f32))
            .collect();

        for pos in 0..seq_len {
            let global_pos = start_pos + pos;
            for head in 0..self.num_heads {
                let q_start = head * dim;
                for i in 0..dim / 2 {
                    let freq = inv_freq[i] * global_pos as f32;
                    let cos = freq.cos();
                    let sin = freq.sin();
                    let q0_idx = q_start + i;
                    let q1_idx = q0_idx + dim / 2;
                    let q0 = q[q0_idx];
                    let q1 = q[q1_idx];
                    q[q0_idx] = q0 * cos - q1 * sin;
                    q[q1_idx] = q0 * sin + q1 * cos;
                }
            }

            for head in 0..self.num_kv_heads {
                let k_start = head * dim;
                for i in 0..dim / 2 {
                    let freq = inv_freq[i] * global_pos as f32;
                    let cos = freq.cos();
                    let sin = freq.sin();
                    let k0_idx = k_start + i;
                    let k1_idx = k0_idx + dim / 2;
                    let k0 = k[k0_idx];
                    let k1 = k[k1_idx];
                    k[k0_idx] = k0 * cos - k1 * sin;
                    k[k1_idx] = k0 * sin + k1 * cos;
                }
            }
        }
    }

    /// Extract a head's slice from a Kvcache buffer.
    fn extract_head_slice(
        cache: &Kvcache,
        is_key: bool,
        head_idx: usize,
        seq_pos: usize,
        head_dim: usize,
    ) -> Vec<f16> {
        let num_heads = cache.num_heads();
        let max_seq = cache.max_seq();
        let head_stride = num_heads * head_dim;
        let head_offset = head_idx * head_dim;
        let v_base = head_stride * max_seq;
        let base = if is_key { 0 } else { v_base };

        let src = cache.buffer().as_slice().unwrap_or(&[]);
        let row_start = base + head_stride * seq_pos + head_offset;
        let mut result = Vec::with_capacity(head_dim);
        for d in 0..head_dim {
            let idx = row_start + d;
            if idx < src.len() {
                result.push(src[idx]);
            }
        }
        result
    }

    // ── GPU-accelerated helpers ────────────────────────────────────────

    /// Apply RoPE to Q [1, seq_len, num_heads, head_dim] and K
    /// Apply RoPE using pesti's own CUDA kernel instead of candle tensor ops.
    /// This avoids runtime PTX compilation on older GPUs (e.g., RTX 3070 Ti).
    fn rope_tensors(
        &self,
        q: &Tensor,
        k: &Tensor,
        seq_len: usize,
        start_pos: usize,
    ) -> Result<(Tensor, Tensor), DispatchError> {
        #[cfg(feature = "cuda")]
        {
            // Use pesti's rope kernel for GPU path
            let head_dim = self.head_dim;

            // Convert tensors to f32 flat arrays
            let q_f32 = candle_bridge::tensor_to_f32_flat(q)
                .map_err(|e| DispatchError::Kernel(format!("q tensor to f32: {e}")))?;
            let k_f32 = candle_bridge::tensor_to_f32_flat(k)
                .map_err(|e| DispatchError::Kernel(format!("k tensor to f32: {e}")))?;

            // Use cached rope kernel if available, otherwise build it or fall back to CPU
            use crate::kernel::rope::CudaRopeKernelBuilder;
            let rope_kernel = match &self.rope_kernel {
                Some(k) => Arc::clone(k),
                None => {
                    // Try to build from fused kernel's context/stream as fallback
                    let fused = self.fused_kernel.as_ref();
                    if fused.is_none() {
                        // No fused kernel available — fall back to CPU RoPE immediately
                        println!("[WARN] No fused attention kernel, falling back to CPU RoPE");
                        return self.rope_tensors_cpu(q, k, seq_len, start_pos);
                    }

                    match CudaRopeKernelBuilder::new(
                        Arc::clone(fused.unwrap().context()),
                        Arc::clone(fused.unwrap().stream()),
                    )
                    .build()
                    {
                        Ok(built) => Arc::new(built),
                        Err(e) => {
                            // GPU rope kernel failed to build — fall back to CPU RoPE via candle
                            println!(
                                "[WARN] GPU rope kernel build failed ({e}), falling back to CPU RoPE"
                            );
                            return self.rope_tensors_cpu(q, k, seq_len, start_pos);
                        }
                    }
                }
            };

            // Allocate device buffers for Q and K using cuda_shim directly
            // Allocate device buffers from host data
            use crate::kernel::device_buf::DeviceBuffer;
            let mut q_buf = DeviceBuffer::from_host(q_f32);
            let mut k_buf = DeviceBuffer::from_host(k_f32);

            // Apply RoPE kernel in-place on GPU
            rope_kernel
                .apply_gpu(
                    &mut q_buf,
                    &mut k_buf,
                    self.num_heads,
                    seq_len,
                    start_pos,
                    head_dim,
                    self.rope_base,
                )
                .map_err(|e| DispatchError::Kernel(format!("rope kernel apply: {e}")))?;

            // Copy results back to host
            let q_out_f32 = q_buf.to_host();
            let k_out_f32 = k_buf.to_host();

            // Convert back to tensors using f16 intermediate (avoids f32 tensor creation)
            let q_f16: Vec<f16> = q_out_f32.iter().map(|&v| f16::from_f32(v)).collect();
            let k_f16: Vec<f16> = k_out_f32.iter().map(|&v| f16::from_f32(v)).collect();

            let q_shape = q.dims();
            let k_shape = k.dims();
            let q_out = candle_bridge::f16_to_tensor(&q_f16, &q_shape, None)
                .map_err(|e| DispatchError::Kernel(format!("q tensor from f16: {e}")))?;
            let k_out = candle_bridge::f16_to_tensor(&k_f16, &k_shape, None)
                .map_err(|e| DispatchError::Kernel(format!("k tensor from f16: {e}")))?;

            Ok((q_out, k_out))
        }

        #[cfg(not(feature = "cuda"))]
        {
            // CPU fallback using candle tensor operations
            let hd = self.head_dim;
            let half = hd / 2;
            let (cos, sin) = candle_bridge::rope_embeddings(seq_len, hd, self.rope_base, start_pos)
                .map_err(|e| DispatchError::Kernel(format!("rope_embeddings: {e}")))?;

            // rope_embeddings returns [seq_len, half] in f32. Match q/k dtype.
            let dt = q.dtype();
            let cos = cos
                .to_dtype(dt)
                .map_err(|e| DispatchError::Kernel(format!("cos cast: {e}")))?;
            let sin = sin
                .to_dtype(dt)
                .map_err(|e| DispatchError::Kernel(format!("sin cast: {e}")))?;

            // q/k layout is [batch, seq_len, heads, head_dim]. After chunking on last dim,
            // we get [batch, seq_len, heads, half]. cos/sin are [seq_len, half] — need to
            // broadcast to match. Use expand instead of relying on implicit broadcasting.
            let q_chunks = q
                .chunk(2, q.dims().len() - 1)
                .map_err(|e| DispatchError::Kernel(format!("q chunk: {e}")))?;
            let k_chunks = k
                .chunk(2, k.dims().len() - 1)
                .map_err(|e| DispatchError::Kernel(format!("k chunk: {e}")))?;
            let q0 = q_chunks[0].clone();
            let q1 = q_chunks[1].clone();
            let k0 = k_chunks[0].clone();
            let k1 = k_chunks[1].clone();

            // Expand cos/sin from [seq, half] to match Q shape [batch, seq, heads, half]
            let q_shape = q.dims();
            let batch_q = q_shape[0];
            let seq_q = q_shape[1];
            let heads_q = q_shape[2];

            // cos/sin: [seq, half] -> unsqueeze(0) -> [1, seq, half]
            let cos_q = cos
                .unsqueeze(0)
                .map_err(|e| DispatchError::Kernel(format!("cos unsqueeze q: {e}")))?;
            // Expand to [batch, seq, half]
            let cos_q = cos_q
                .expand(&[batch_q, seq_q, half])
                .map_err(|e| DispatchError::Kernel(format!("cos expand q batch/seq: {e}")))?;
            // Unsqueeze for heads dim: [batch, seq, 1, half]
            let cos_q = cos_q
                .unsqueeze(2)
                .map_err(|e| DispatchError::Kernel(format!("cos unsqueeze q heads: {e}")))?;
            // Expand to match all heads: [batch, seq, heads, half]
            let cos_q = cos_q
                .expand(&[batch_q, seq_q, heads_q, half])
                .map_err(|e| DispatchError::Kernel(format!("cos expand q heads: {e}")))?;

            let sin_q = sin
                .clone()
                .unsqueeze(0)
                .map_err(|e| DispatchError::Kernel(format!("sin unsqueeze q: {e}")))?;
            let sin_q = sin_q
                .expand(&[batch_q, seq_q, half])
                .map_err(|e| DispatchError::Kernel(format!("sin expand q batch/seq: {e}")))?;
            let sin_q = sin_q
                .unsqueeze(2)
                .map_err(|e| DispatchError::Kernel(format!("sin unsqueeze q heads: {e}")))?;
            let sin_q = sin_q
                .expand(&[batch_q, seq_q, heads_q, half])
                .map_err(|e| DispatchError::Kernel(format!("sin expand q heads: {e}")))?;

            // Same for K (different head count)
            let k_shape = k.dims();
            let batch_k = k_shape[0];
            let seq_k = k_shape[1];
            let heads_k = k_shape[2];

            let cos_k = cos
                .clone()
                .unsqueeze(0)
                .map_err(|e| DispatchError::Kernel(format!("cos unsqueeze k: {e}")))?;
            let cos_k = cos_k
                .expand(&[batch_k, seq_k, half])
                .map_err(|e| DispatchError::Kernel(format!("cos expand k batch/seq: {e}")))?;
            let cos_k = cos_k
                .unsqueeze(2)
                .map_err(|e| DispatchError::Kernel(format!("cos unsqueeze k heads: {e}")))?;
            let cos_k = cos_k
                .expand(&[batch_k, seq_k, heads_k, half])
                .map_err(|e| DispatchError::Kernel(format!("cos expand k heads: {e}")))?;

            let sin_k = sin
                .clone()
                .unsqueeze(0)
                .map_err(|e| DispatchError::Kernel(format!("sin unsqueeze k: {e}")))?;
            let sin_k = sin_k
                .expand(&[batch_k, seq_k, half])
                .map_err(|e| DispatchError::Kernel(format!("sin expand k batch/seq: {e}")))?;
            let sin_k = sin_k
                .unsqueeze(2)
                .map_err(|e| DispatchError::Kernel(format!("sin unsqueeze k heads: {e}")))?;
            let sin_k = sin_k
                .expand(&[batch_k, seq_k, heads_k, half])
                .map_err(|e| DispatchError::Kernel(format!("sin expand k heads: {e}")))?;

            // Apply RoPE to Q: q_rot[i] = q[i]*cos - q'[i]*sin, q_rot[i'] = q'[i]*cos + q[i]*sin
            let q0r =
                (&q0 * &cos_q).map_err(|e| DispatchError::Kernel(format!("rope mul q0: {e}")))?;
            let q1s =
                (&q1 * &sin_q).map_err(|e| DispatchError::Kernel(format!("rope mul q1: {e}")))?;
            let qr0 =
                (&q0r - &q1s).map_err(|e| DispatchError::Kernel(format!("rope sub q: {e}")))?;
            let q1c =
                (&q1 * &cos_q).map_err(|e| DispatchError::Kernel(format!("rope mul q1c: {e}")))?;
            let q0s =
                (&q0 * &sin_q).map_err(|e| DispatchError::Kernel(format!("rope mul q0s: {e}")))?;
            let qr1 =
                (&q1c + &q0s).map_err(|e| DispatchError::Kernel(format!("rope add q: {e}")))?;

            // Apply RoPE to K
            let k0r =
                (&k0 * &cos_k).map_err(|e| DispatchError::Kernel(format!("rope mul k0: {e}")))?;
            let k1s =
                (&k1 * &sin_k).map_err(|e| DispatchError::Kernel(format!("rope mul k1: {e}")))?;
            let kr0 =
                (&k0r - &k1s).map_err(|e| DispatchError::Kernel(format!("rope sub k: {e}")))?;
            let k1c =
                (&k1 * &cos_k).map_err(|e| DispatchError::Kernel(format!("rope mul k1c: {e}")))?;
            let k0s =
                (&k0 * &sin_k).map_err(|e| DispatchError::Kernel(format!("rope mul k0s: {e}")))?;
            let kr1 =
                (&k1c + &k0s).map_err(|e| DispatchError::Kernel(format!("rope add k: {e}")))?;

            let last_dim = q.dims().len() - 1;
            let q_out = Tensor::cat(&[&qr0, &qr1], last_dim)
                .map_err(|e| DispatchError::Kernel(format!("rope cat q: {e}")))?;
            let k_out = Tensor::cat(&[&kr0, &kr1], last_dim)
                .map_err(|e| DispatchError::Kernel(format!("rope cat k: {e}")))?;

            Ok((q_out, k_out))
        }
    }

    /// CPU RoPE fallback using candle tensor operations.
    /// Computes on CPU to minimize GPU memory pressure, then moves results back.
    fn rope_tensors_cpu(
        &self,
        q: &Tensor,
        k: &Tensor,
        seq_len: usize,
        start_pos: usize,
    ) -> Result<(Tensor, Tensor), DispatchError> {
        use candle_core::Device;

        eprintln!(
            "[DEBUG] rope_tensors_cpu called: q dims={:?}, dtype={:?}, device={:?}",
            q.dims(),
            q.dtype(),
            q.device()
        );
        eprintln!(
            "[DEBUG] rope_tensors_cpu called: k dims={:?}, dtype={:?}, device={:?}",
            k.dims(),
            k.dtype(),
            k.device()
        );

        let head_dim = self.head_dim;
        let num_heads_q = q.dims()[2];
        let num_heads_k = k.dims()[2];

        // Move Q/K to CPU for RoPE computation
        let q_cpu = q
            .to_device(&Device::Cpu)
            .map_err(|e| DispatchError::Kernel(format!("rope q to cpu: {e}")))?;
        let k_cpu = k
            .to_device(&Device::Cpu)
            .map_err(|e| DispatchError::Kernel(format!("rope k to cpu: {e}")))?;

        // Convert to F32 for computation precision
        let q_f32 = q_cpu
            .to_dtype(DType::F32)
            .map_err(|e| DispatchError::Kernel(format!("rope q to f32: {e}")))?;
        let k_f32 = k_cpu
            .to_dtype(DType::F32)
            .map_err(|e| DispatchError::Kernel(format!("rope k to f32: {e}")))?;

        // Build position indices for RoPE on CPU
        let positions: Vec<i64> = (start_pos as i64..(start_pos + seq_len) as i64).collect();
        let pos_tensor = Tensor::from_vec(positions, seq_len, &Device::Cpu)
            .map_err(|e| DispatchError::Kernel(format!("rope pos tensor: {e}")))?
            .to_dtype(DType::F32)
            .map_err(|e| DispatchError::Kernel(format!("rope pos to f32: {e}")))?;

        // Compute theta values for RoPE frequencies
        let inv_freq: Vec<f32> = (0..head_dim / 2)
            .map(|i| {
                let idx = i as f32 * 2.0 / head_dim as f32;
                1.0 / self.rope_base.powf(idx)
            })
            .collect();

        // Compute frequencies: pos * inv_freq on CPU
        let freq_tensor = Tensor::from_vec(inv_freq.clone(), head_dim / 2, &Device::Cpu)
            .map_err(|e| DispatchError::Kernel(format!("rope freq tensor: {e}")))?;
        let angles = pos_tensor
            .unsqueeze(1)
            .map_err(|e| DispatchError::Kernel(format!("rope unsqueeze: {e}")))?
            .broadcast_mul(&freq_tensor)
            .map_err(|e| DispatchError::Kernel(format!("rope broadcast_mul: {e}")))?;

        // Compute sin and cos on CPU
        let cos = angles
            .cos()
            .map_err(|e| DispatchError::Kernel(format!("rope cos: {e}")))?;
        let sin = angles
            .sin()
            .map_err(|e| DispatchError::Kernel(format!("rope sin: {e}")))?;

        // Convert to match input dtype (F16) before moving back to GPU
        let q_dtype = q.dtype();

        // Expand cos/sin for Q heads using unsqueeze + expand (same pattern as GPU code)
        let cos_q = cos
            .unsqueeze(0)
            .map_err(|e| DispatchError::Kernel(format!("rope cos unsqueeze q: {e}")))?
            .unsqueeze(2)
            .map_err(|e| DispatchError::Kernel(format!("rope cos unsqueeze2 q: {e}")))?
            .expand(&[1, seq_len, num_heads_q, head_dim / 2])
            .map_err(|e| DispatchError::Kernel(format!("rope cos expand q: {e}")))?;
        let sin_q = sin
            .unsqueeze(0)
            .map_err(|e| DispatchError::Kernel(format!("rope sin unsqueeze q: {e}")))?
            .unsqueeze(2)
            .map_err(|e| DispatchError::Kernel(format!("rope sin unsqueeze2 q: {e}")))?
            .expand(&[1, seq_len, num_heads_q, head_dim / 2])
            .map_err(|e| DispatchError::Kernel(format!("rope sin expand q: {e}")))?;

        // Expand cos/sin for K heads using unsqueeze + expand
        let cos_k = cos
            .unsqueeze(0)
            .map_err(|e| DispatchError::Kernel(format!("rope cos unsqueeze k: {e}")))?
            .unsqueeze(2)
            .map_err(|e| DispatchError::Kernel(format!("rope cos unsqueeze2 k: {e}")))?
            .expand(&[1, seq_len, num_heads_k, head_dim / 2])
            .map_err(|e| DispatchError::Kernel(format!("rope cos expand k: {e}")))?;
        let sin_k = sin
            .unsqueeze(0)
            .map_err(|e| DispatchError::Kernel(format!("rope sin unsqueeze k: {e}")))?
            .unsqueeze(2)
            .map_err(|e| DispatchError::Kernel(format!("rope sin unsqueeze2 k: {e}")))?
            .expand(&[1, seq_len, num_heads_k, head_dim / 2])
            .map_err(|e| DispatchError::Kernel(format!("rope sin expand k: {e}")))?;

        // Split Q into halves for RoPE rotation on CPU
        let q0 = q_f32
            .narrow(q_f32.dims().len() - 1, 0, head_dim / 2)
            .map_err(|e| DispatchError::Kernel(format!("rope q narrow: {e}")))?;
        let q1 = q_f32
            .narrow(q_f32.dims().len() - 1, head_dim / 2, head_dim / 2)
            .map_err(|e| DispatchError::Kernel(format!("rope q narrow2: {e}")))?;

        // Apply RoPE to Q on CPU
        let q0r = (&q0 * &cos_q).map_err(|e| DispatchError::Kernel(format!("rope mul q0: {e}")))?;
        let q1s = (&q1 * &sin_q).map_err(|e| DispatchError::Kernel(format!("rope mul q1: {e}")))?;
        let qr0 = (&q0r - &q1s).map_err(|e| DispatchError::Kernel(format!("rope sub q: {e}")))?;
        let q1c =
            (&q1 * &cos_q).map_err(|e| DispatchError::Kernel(format!("rope mul q1c: {e}")))?;
        let q0s =
            (&q0 * &sin_q).map_err(|e| DispatchError::Kernel(format!("rope mul q0s: {e}")))?;
        let qr1 = (&q1c + &q0s).map_err(|e| DispatchError::Kernel(format!("rope add q: {e}")))?;

        // Apply RoPE to K on CPU
        let k0 = k_f32
            .narrow(k_f32.dims().len() - 1, 0, head_dim / 2)
            .map_err(|e| DispatchError::Kernel(format!("rope k narrow: {e}")))?;
        let k1 = k_f32
            .narrow(k_f32.dims().len() - 1, head_dim / 2, head_dim / 2)
            .map_err(|e| DispatchError::Kernel(format!("rope k narrow2: {e}")))?;

        let k0r = (&k0 * &cos_k).map_err(|e| DispatchError::Kernel(format!("rope mul k0: {e}")))?;
        let k1s = (&k1 * &sin_k).map_err(|e| DispatchError::Kernel(format!("rope mul k1: {e}")))?;
        let kr0 = (&k0r - &k1s).map_err(|e| DispatchError::Kernel(format!("rope sub k: {e}")))?;
        let k1c =
            (&k1 * &cos_k).map_err(|e| DispatchError::Kernel(format!("rope mul k1c: {e}")))?;
        let k0s =
            (&k0 * &sin_k).map_err(|e| DispatchError::Kernel(format!("rope mul k0s: {e}")))?;
        let kr1 = (&k1c + &k0s).map_err(|e| DispatchError::Kernel(format!("rope add k: {e}")))?;

        let last_dim = q.dims().len() - 1;
        let q_out_cpu = Tensor::cat(&[&qr0, &qr1], last_dim)
            .map_err(|e| DispatchError::Kernel(format!("rope cat q: {e}")))?;
        let k_out_cpu = Tensor::cat(&[&kr0, &kr1], last_dim)
            .map_err(|e| DispatchError::Kernel(format!("rope cat k: {e}")))?;

        // Convert back to original dtype and move to GPU
        let q_out = q_out_cpu
            .to_dtype(q_dtype)
            .map_err(|e| DispatchError::Kernel(format!("rope q out dtype: {e}")))?
            .to_device(q.device())
            .map_err(|e| DispatchError::Kernel(format!("rope q out to gpu: {e}")))?;
        let k_out = k_out_cpu
            .to_dtype(k.dtype())
            .map_err(|e| DispatchError::Kernel(format!("rope k out dtype: {e}")))?
            .to_device(k.device())
            .map_err(|e| DispatchError::Kernel(format!("rope k out to gpu: {e}")))?;

        Ok((q_out, k_out))
    }

    /// GPU-accelerated full attention path: RoPE + KV write + SDPA via
    /// candle_bridge. Mirrors the CPU fallback's semantics exactly (RoPE on
    /// K before caching, per-position cache writes, GQA head expansion,
    /// causal mask offset by start_pos).
    fn forward_gpu(
        &self,
        ctx: &DispatchContext,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        batch_size: usize,
        seq_len: usize,
        start_pos: usize,
        key_cache: &mut Kvcache,
        value_cache: &mut Kvcache,
        delta_cache: &mut Option<DeltaKvCache>,
        scale: f32,
    ) -> Result<Vec<f32>, DispatchError> {
        #[allow(unused_variables)]
        let embed_dim = self.num_heads * self.head_dim;
        #[allow(unused_variables)]
        let cache_len = start_pos + seq_len;

        // Q/K/V as tensors: [1, seq_len, heads, head_dim]
        let q_t = candle_bridge::f16_to_tensor(
            &q.iter()
                .map(|&x| half::f16::from_f32(x))
                .collect::<Vec<_>>(),
            &[1, seq_len, self.num_heads, self.head_dim],
            None,
        )
        .map_err(|e| DispatchError::Kernel(format!("f16_to_tensor(q): {e}")))?;
        let k_t = candle_bridge::f16_to_tensor(
            &k.iter()
                .map(|&x| half::f16::from_f32(x))
                .collect::<Vec<_>>(),
            &[1, seq_len, self.num_kv_heads, self.head_dim],
            None,
        )
        .map_err(|e| DispatchError::Kernel(format!("f16_to_tensor(k): {e}")))?;
        let v_t = candle_bridge::f16_to_tensor(
            &v.iter()
                .map(|&x| half::f16::from_f32(x))
                .collect::<Vec<_>>(),
            &[1, seq_len, self.num_kv_heads, self.head_dim],
            None,
        )
        .map_err(|e| DispatchError::Kernel(format!("f16_to_tensor(v): {e}")))?;

        // RoPE on Q and K (global positions start_pos..start_pos+seq_len)
        let (q_rope_t, k_rope_t) = self.rope_tensors(&q_t, &k_t, seq_len, start_pos)?;

        // Write RoPE'd K / V rows into the KV cache at global positions.
        let kv_dim = self.num_kv_heads * self.head_dim;
        let k_rows: Vec<f32> = candle_bridge::tensor_to_f32_flat(&k_rope_t)
            .map_err(|e| DispatchError::Kernel(format!("k rows to f32: {e}")))?;
        let v_rows: Vec<f32> = candle_bridge::tensor_to_f32_flat(&v_t)
            .map_err(|e| DispatchError::Kernel(format!("v rows to f32: {e}")))?;
        for pos in 0..seq_len {
            let global_pos = start_pos + pos;
            let k_row: Vec<half::f16> = k_rows[pos * kv_dim..(pos + 1) * kv_dim]
                .iter()
                .map(|&x| half::f16::from_f32(x))
                .collect();
            let v_row: Vec<half::f16> = v_rows[pos * kv_dim..(pos + 1) * kv_dim]
                .iter()
                .map(|&x| half::f16::from_f32(x))
                .collect();
            // Write each tensor into its OWN cache's OWN region only.
            key_cache.write_k_at(global_pos, &k_row).map_err(|e| {
                DispatchError::Kernel(format!("KV cache K write at pos {global_pos}: {e}"))
            })?;
            value_cache.write_v_at(global_pos, &v_row).map_err(|e| {
                DispatchError::Kernel(format!("KV cache V write at pos {global_pos}: {e}"))
            })?;
        }

        // Route C: Push RoPE'd K/V into delta cache for incremental encoding.
        // This is O(d) per head — replaces the O(n*d) rebuild in forward_gpu_decode_delta.
        #[cfg(feature = "cuda")]
        if let Some(dc) = delta_cache.as_mut() {
            dc.append(&k_rows, &v_rows)
                .map_err(|e| DispatchError::Kernel(format!("delta cache push: {e}")))?;
        }

        // Route C: Use delta-aware decode attention kernel for single-token decode.
        // Reads i8 deltas directly on GPU — ~4x less KV bandwidth than full vectors.
        // Takes priority over standard fused decode when available (3x faster).
        // Bounded by the PTX shared-array capacity (F-7): beyond MAX_SEQ_LEN the
        // kernel would write out of bounds, so fall through to the non-delta fused
        // kernel below — correct results, no fixed-capacity hazard.
        #[cfg(feature = "cuda")]
        if self.has_delta_decode_kernel()
            && batch_size == 1
            && seq_len == 1
            && start_pos + 1 >= 2
            && start_pos + 1
                <= crate::kernel::fused_decode_attention_delta::DeltaFusedDecodeAttentionKernel::MAX_SEQ_LEN
        {
            return self.forward_gpu_decode_delta(
                ctx,
                &q_rope_t,
                key_cache,
                value_cache,
                delta_cache,
                start_pos,
                scale,
            );
        }

        // Use fused attention kernel if available and we have enough context.
        // The fused kernel requires seq_k >= 2 for proper causal masking.
        #[cfg(feature = "cuda")]
        if self.has_fused_kernel() && cache_len >= 2 {
            return self.forward_gpu_fused(
                ctx,
                &q_rope_t,
                key_cache,
                value_cache,
                batch_size,
                seq_len,
                start_pos,
                scale,
            );
        }

        // Phase 1: Use fused decode attention kernel for single-token decode.
        #[cfg(feature = "cuda")]
        if self.has_fused_decode_kernel() && batch_size == 1 && seq_len == 1 {
            return self.forward_gpu_decode_fused(
                ctx,
                &q_rope_t,
                key_cache,
                value_cache,
                start_pos,
                scale,
            );
        }

        // Fall back to manual per-head attention for small sequences or when fused kernel unavailable.
        self.forward_gpu_manual(
            ctx,
            &q_rope_t,
            key_cache,
            value_cache,
            batch_size,
            seq_len,
            start_pos,
            scale,
        )
    }

    /// GPU-accelerated attention using the fused RoPE+attention kernel.
    #[cfg(feature = "cuda")]
    fn forward_gpu_fused(
        &self,
        ctx: &DispatchContext,
        q_rope_t: &Tensor,
        key_cache: &Kvcache,
        value_cache: &Kvcache,
        batch_size: usize,
        seq_len: usize,
        start_pos: usize,
        scale: f32,
    ) -> Result<Vec<f32>, DispatchError> {
        let embed_dim = self.num_heads * self.head_dim;
        let cache_len = start_pos + seq_len;

        // Extract Q values from RoPE'd tensor.
        let q_f32: Vec<f32> = candle_bridge::tensor_to_f32_flat(q_rope_t)
            .map_err(|e| DispatchError::Kernel(format!("q rope to f32: {e}")))?;

        // For GQA, expand K/V to match Q's head count for the fused kernel.
        let g = self.num_heads / self.num_kv_heads;

        // Allocate output buffer on host.
        let mut output = vec![0.0f32; batch_size * seq_len * embed_dim];

        // Process each query position separately (fused kernel works per-query).
        for b in 0..batch_size {
            for pos in 0..seq_len {
                // Extract Q row for this position: [num_heads, head_dim] -> f16
                let q_offset = ((b * seq_len + pos) * self.num_heads) * self.head_dim;
                let q_row_f32 = &q_f32[q_offset..q_offset + embed_dim];
                let q_row_f16: Vec<half::f16> =
                    q_row_f32.iter().map(|&x| half::f16::from_f32(x)).collect();

                // Build expanded K/V tensors for GQA (repeat each KV head g times).
                let mut k_expanded: Vec<half::f16> = Vec::with_capacity(cache_len * embed_dim);
                let mut v_expanded: Vec<half::f16> = Vec::with_capacity(cache_len * embed_dim);

                for j in 0..cache_len {
                    // For each KV position, expand all heads to match Q's head count.
                    for h in 0..self.num_heads {
                        let kv_h = h / g;
                        let k_slice =
                            Self::extract_head_slice(key_cache, true, kv_h, j, self.head_dim);
                        let v_slice =
                            Self::extract_head_slice(value_cache, false, kv_h, j, self.head_dim);
                        k_expanded.extend_from_slice(&k_slice);
                        v_expanded.extend_from_slice(&v_slice);
                    }
                }

                // Allocate device buffers for Q, K, V, and output.
                let q_bytes = std::mem::size_of_val(&q_row_f16[0]) * embed_dim;
                let k_bytes = std::mem::size_of_val(&k_expanded[0]) * cache_len * embed_dim;
                let v_bytes = std::mem::size_of_val(&v_expanded[0]) * cache_len * embed_dim;
                let out_bytes = 4 * embed_dim; // f32 output

                let q_handle = ctx
                    .memory
                    .alloc(q_bytes)
                    .map_err(|e| DispatchError::Memory(format!("alloc q: {e}")))?;
                let k_handle = ctx
                    .memory
                    .alloc(k_bytes)
                    .map_err(|e| DispatchError::Memory(format!("alloc k: {e}")))?;
                let v_handle = ctx
                    .memory
                    .alloc(v_bytes)
                    .map_err(|e| DispatchError::Memory(format!("alloc v: {e}")))?;
                let out_handle = ctx
                    .memory
                    .alloc(out_bytes)
                    .map_err(|e| DispatchError::Memory(format!("alloc out: {e}")))?;

                // Transfer Q, K, V to device.
                let q_ptr = std::ptr::addr_of!(q_row_f16[0]) as *const u8;
                ctx.memory
                    .h2d(
                        unsafe { std::slice::from_raw_parts(q_ptr, q_bytes) },
                        q_handle,
                    )
                    .map_err(|e| DispatchError::Transfer(format!("H2D q: {e}")))?;

                let k_ptr = std::ptr::addr_of!(k_expanded[0]) as *const u8;
                ctx.memory
                    .h2d(
                        unsafe { std::slice::from_raw_parts(k_ptr, k_bytes) },
                        k_handle,
                    )
                    .map_err(|e| DispatchError::Transfer(format!("H2D k: {e}")))?;

                let v_ptr = std::ptr::addr_of!(v_expanded[0]) as *const u8;
                ctx.memory
                    .h2d(
                        unsafe { std::slice::from_raw_parts(v_ptr, v_bytes) },
                        v_handle,
                    )
                    .map_err(|e| DispatchError::Transfer(format!("H2D v: {e}")))?;

                // Launch fused attention kernel.
                if let Some(ref kernel) = self.fused_kernel {
                    kernel
                        .launch(
                            scale,
                            q_ptr as u64,
                            k_ptr as u64,
                            v_ptr as u64,
                            out_handle.as_ptr() as u64,
                            1, // seq_q = 1 (single query position)
                            cache_len,
                            self.num_heads,
                            self.head_dim,
                            self.rope_base,
                            cache_len,
                        )
                        .map_err(|e| DispatchError::Kernel(format!("fused kernel launch: {e}")))?;
                }

                // Synchronize and read back result.
                ctx.memory
                    .sync()
                    .map_err(|e| DispatchError::Kernel(format!("sync: {e}")))?;

                let mut out_f32 = vec![0.0f32; embed_dim];
                let out_ptr = std::ptr::addr_of_mut!(out_f32[0]) as *mut u8;
                ctx.memory
                    .d2h(out_handle, unsafe {
                        std::slice::from_raw_parts_mut(out_ptr, out_bytes)
                    })
                    .map_err(|e| DispatchError::Transfer(format!("D2H out: {e}")))?;

                // Free device buffers.
                let _ = ctx.memory.free(q_handle);
                let _ = ctx.memory.free(k_handle);
                let _ = ctx.memory.free(v_handle);
                let _ = ctx.memory.free(out_handle);

                // Output projection.
                let wo_output = self.wo.forward(ctx, &out_f32, 1)?;
                let out_start = (b * seq_len + pos) * embed_dim;
                output[out_start..out_start + embed_dim].copy_from_slice(&wo_output);
            }
        }

        Ok(output)
    }

    /// Phase 1 fused decode attention: single-query (batch=1, seq=1) softmax + weighted sum.
    /// Uses the optimized fused_decode_attention kernel that computes
    /// softmax(q @ K^T / sqrt(d)) @ V in one kernel launch per query head.
    #[cfg(feature = "cuda")]
    fn forward_gpu_decode_fused(
        &self,
        ctx: &DispatchContext,
        q_rope_t: &Tensor,
        key_cache: &Kvcache,
        value_cache: &Kvcache,
        start_pos: usize,
        scale: f32,
    ) -> Result<Vec<f32>, DispatchError> {
        let embed_dim = self.num_heads * self.head_dim;
        let cache_len = start_pos + 1; // decode: one new token

        // Extract Q values from RoPE'd tensor [1, 1, num_heads, head_dim]
        let q_f32: Vec<f32> = candle_bridge::tensor_to_f32_flat(q_rope_t)
            .map_err(|e| DispatchError::Kernel(format!("q rope to f32: {e}")))?;

        // Process each query head independently (GQA: multiple Q heads per KV head)
        let mut attn_concat = Vec::with_capacity(self.num_heads);
        for q_h in 0..self.num_heads {
            let kv_h = q_h / (self.num_heads / self.num_kv_heads);

            // Extract Q row for this head from RoPE'd tensor [head_dim]
            let q_offset = q_h * self.head_dim;
            let q_row = &q_f32[q_offset..q_offset + self.head_dim];

            // Build expanded K/V tensors for this KV head group: [cache_len, head_dim] f16
            let mut k_expanded: Vec<half::f16> = Vec::with_capacity(cache_len * self.head_dim);
            let mut v_expanded: Vec<half::f16> = Vec::with_capacity(cache_len * self.head_dim);

            for j in 0..cache_len {
                let k_slice = Self::extract_head_slice(key_cache, true, kv_h, j, self.head_dim);
                let v_slice = Self::extract_head_slice(value_cache, false, kv_h, j, self.head_dim);
                k_expanded.extend_from_slice(&k_slice);
                v_expanded.extend_from_slice(&v_slice);
            }

            // Allocate device buffers for this head
            let q_bytes = std::mem::size_of::<f32>() * self.head_dim;
            let k_bytes = std::mem::size_of::<half::f16>() * cache_len * self.head_dim;
            let v_bytes = std::mem::size_of::<half::f16>() * cache_len * self.head_dim;
            let out_bytes = std::mem::size_of::<f32>() * self.head_dim;

            let q_handle = ctx
                .memory
                .alloc(q_bytes)
                .map_err(|e| DispatchError::Memory(format!("alloc q: {e}")))?;
            let k_handle = ctx
                .memory
                .alloc(k_bytes)
                .map_err(|e| DispatchError::Memory(format!("alloc k: {e}")))?;
            let v_handle = ctx
                .memory
                .alloc(v_bytes)
                .map_err(|e| DispatchError::Memory(format!("alloc v: {e}")))?;
            let out_handle = ctx
                .memory
                .alloc(out_bytes)
                .map_err(|e| DispatchError::Memory(format!("alloc out: {e}")))?;

            // Transfer Q (f32 -> f16 on device), K, V to device
            let q_f16: Vec<half::f16> = q_row.iter().map(|&x| half::f16::from_f32(x)).collect();
            let q_bytes_raw: &[u8] =
                unsafe { std::slice::from_raw_parts(q_f16.as_ptr() as *const u8, q_bytes) };
            ctx.memory
                .h2d(q_bytes_raw, q_handle)
                .map_err(|e| DispatchError::Transfer(format!("H2D q: {e}")))?;

            let k_bytes_raw: &[u8] =
                unsafe { std::slice::from_raw_parts(k_expanded.as_ptr() as *const u8, k_bytes) };
            ctx.memory
                .h2d(k_bytes_raw, k_handle)
                .map_err(|e| DispatchError::Transfer(format!("H2D k: {e}")))?;

            let v_bytes_raw: &[u8] =
                unsafe { std::slice::from_raw_parts(v_expanded.as_ptr() as *const u8, v_bytes) };
            ctx.memory
                .h2d(v_bytes_raw, v_handle)
                .map_err(|e| DispatchError::Transfer(format!("H2D v: {e}")))?;

            // Launch fused decode attention kernel for this head
            if let Some(ref kernel) = self.fused_decode_kernel {
                kernel
                    .launch(
                        q_handle.as_ptr() as u64,
                        k_handle.as_ptr() as u64,
                        v_handle.as_ptr() as u64,
                        scale,
                        cache_len,
                        self.head_dim,
                        out_handle.as_ptr() as u64,
                    )
                    .map_err(|e| DispatchError::Kernel(format!("fused decode kernel: {e}")))?;
            }

            // Synchronize and read back result for this head
            ctx.memory
                .sync()
                .map_err(|e| DispatchError::Kernel(format!("sync: {e}")))?;

            let mut out_f32 = vec![0.0f32; self.head_dim];
            let out_ptr = unsafe { std::ptr::addr_of_mut!(out_f32[0]) as *mut u8 };
            ctx.memory
                .d2h(out_handle, unsafe {
                    std::slice::from_raw_parts_mut(out_ptr, out_bytes)
                })
                .map_err(|e| DispatchError::Transfer(format!("D2H out: {e}")))?;

            // Free device buffers for this head
            let _ = ctx.memory.free(q_handle);
            let _ = ctx.memory.free(k_handle);
            let _ = ctx.memory.free(v_handle);
            let _ = ctx.memory.free(out_handle);

            attn_concat.push(out_f32);
        }

        // Flatten all heads back to [num_heads * head_dim]
        let mut flat_attn = Vec::with_capacity(embed_dim);
        for row in attn_concat {
            flat_attn.extend(row);
        }

        // Output projection
        let wo_output = self.wo.forward(ctx, &flat_attn, 1)?;
        Ok(wo_output)
    }

    /// GPU-accelerated decode attention using the Route C delta-aware kernel.
    ///
    /// Instead of transferring full K/V vectors to device, this builds base + i8 delta
    /// representations on host and lets the kernel compute attention directly from deltas,
    /// reducing memory bandwidth by ~4x for the KV data.
    #[cfg(feature = "cuda")]
    fn forward_gpu_decode_delta(
        &self,
        ctx: &DispatchContext,
        q_rope_t: &Tensor,
        key_cache: &Kvcache,
        value_cache: &Kvcache,
        delta_cache: &mut Option<DeltaKvCache>,
        start_pos: usize,
        scale: f32,
    ) -> Result<Vec<f32>, DispatchError> {
        let embed_dim = self.num_heads * self.head_dim;
        let cache_len = start_pos + 1; // decode: one new token

        if cache_len < 2 {
            return Err(DispatchError::Kernel(
                "delta decode requires cache_len >= 2".to_string(),
            ));
        }

        // Extract Q values from RoPE'd tensor [1, 1, num_heads, head_dim]
        let q_f32: Vec<f32> = candle_bridge::tensor_to_f32_flat(q_rope_t)
            .map_err(|e| DispatchError::Kernel(format!("q rope to f32: {e}")))?;

        // Delta quantization parameters (tunable per-layer in future)
        let k_step = 0.05f32;
        let v_step = 0.05f32;

        // Process each query head independently (GQA: multiple Q heads per KV head)
        let mut attn_concat = Vec::with_capacity(self.num_heads);
        for q_h in 0..self.num_heads {
            let kv_h = q_h / (self.num_heads / self.num_kv_heads);

            // Extract Q row for this head from RoPE'd tensor [head_dim]
            let q_offset = q_h * self.head_dim;
            let q_row = &q_f32[q_offset..q_offset + self.head_dim];

            // Build K base + deltas from delta cache (incremental O(d)) or rebuild from KV cache.
            let (k_base, k_deltas) = if let Some(dc) = delta_cache.as_ref() {
                if dc.seq_len() == cache_len {
                    // Fast path: read pre-computed deltas (O(d) per head)
                    (
                        dc.k_base_head(kv_h).to_vec(),
                        dc.k_deltas_head_flat(kv_h).to_vec(),
                    )
                } else {
                    // Fallback: delta cache out of sync, rebuild from KV cache
                    let mut k_base: Vec<f32> = Vec::with_capacity(self.head_dim);
                    let mut k_deltas: Vec<i8> = Vec::with_capacity((cache_len - 1) * self.head_dim);
                    let k_base_slice =
                        Self::extract_head_slice(key_cache, true, kv_h, 0, self.head_dim);
                    k_base.extend_from_slice(
                        &k_base_slice
                            .iter()
                            .map(|&x| x.to_f32())
                            .collect::<Vec<f32>>(),
                    );
                    let mut prev_k: Vec<f32> = k_base.clone();
                    for j in 1..cache_len {
                        let k_slice =
                            Self::extract_head_slice(key_cache, true, kv_h, j, self.head_dim);
                        let k_cur: Vec<f32> = k_slice.iter().map(|&x| x.to_f32()).collect();
                        for i in 0..self.head_dim {
                            let delta = k_cur[i] - prev_k[i];
                            let q_delta = (delta / k_step).round().clamp(-127.0, 127.0) as i8;
                            k_deltas.push(q_delta);
                        }
                        prev_k = k_cur;
                    }
                    (k_base, k_deltas)
                }
            } else {
                // No delta cache: rebuild from KV cache
                let mut k_base: Vec<f32> = Vec::with_capacity(self.head_dim);
                let mut k_deltas: Vec<i8> = Vec::with_capacity((cache_len - 1) * self.head_dim);
                let k_base_slice =
                    Self::extract_head_slice(key_cache, true, kv_h, 0, self.head_dim);
                k_base.extend_from_slice(
                    &k_base_slice
                        .iter()
                        .map(|&x| x.to_f32())
                        .collect::<Vec<f32>>(),
                );
                let mut prev_k: Vec<f32> = k_base.clone();
                for j in 1..cache_len {
                    let k_slice = Self::extract_head_slice(key_cache, true, kv_h, j, self.head_dim);
                    let k_cur: Vec<f32> = k_slice.iter().map(|&x| x.to_f32()).collect();
                    for i in 0..self.head_dim {
                        let delta = k_cur[i] - prev_k[i];
                        let q_delta = (delta / k_step).round().clamp(-127.0, 127.0) as i8;
                        k_deltas.push(q_delta);
                    }
                    prev_k = k_cur;
                }
                (k_base, k_deltas)
            };

            // Build V base + deltas from delta cache or rebuild from KV cache.
            let (v_base, v_deltas) = if let Some(dc) = delta_cache.as_ref() {
                if dc.seq_len() == cache_len {
                    (
                        dc.v_base_head(kv_h).to_vec(),
                        dc.v_deltas_head_flat(kv_h).to_vec(),
                    )
                } else {
                    let mut v_base: Vec<f32> = Vec::with_capacity(self.head_dim);
                    let mut v_deltas: Vec<i8> = Vec::with_capacity((cache_len - 1) * self.head_dim);
                    let v_base_slice =
                        Self::extract_head_slice(value_cache, false, kv_h, 0, self.head_dim);
                    v_base.extend_from_slice(
                        &v_base_slice
                            .iter()
                            .map(|&x| x.to_f32())
                            .collect::<Vec<f32>>(),
                    );
                    let mut prev_v: Vec<f32> = v_base.clone();
                    for j in 1..cache_len {
                        let v_slice =
                            Self::extract_head_slice(value_cache, false, kv_h, j, self.head_dim);
                        let v_cur: Vec<f32> = v_slice.iter().map(|&x| x.to_f32()).collect();
                        for i in 0..self.head_dim {
                            let delta = v_cur[i] - prev_v[i];
                            let q_delta = (delta / v_step).round().clamp(-127.0, 127.0) as i8;
                            v_deltas.push(q_delta);
                        }
                        prev_v = v_cur;
                    }
                    (v_base, v_deltas)
                }
            } else {
                let mut v_base: Vec<f32> = Vec::with_capacity(self.head_dim);
                let mut v_deltas: Vec<i8> = Vec::with_capacity((cache_len - 1) * self.head_dim);
                let v_base_slice =
                    Self::extract_head_slice(value_cache, false, kv_h, 0, self.head_dim);
                v_base.extend_from_slice(
                    &v_base_slice
                        .iter()
                        .map(|&x| x.to_f32())
                        .collect::<Vec<f32>>(),
                );
                let mut prev_v: Vec<f32> = v_base.clone();
                for j in 1..cache_len {
                    let v_slice =
                        Self::extract_head_slice(value_cache, false, kv_h, j, self.head_dim);
                    let v_cur: Vec<f32> = v_slice.iter().map(|&x| x.to_f32()).collect();
                    for i in 0..self.head_dim {
                        let delta = v_cur[i] - prev_v[i];
                        let q_delta = (delta / v_step).round().clamp(-127.0, 127.0) as i8;
                        v_deltas.push(q_delta);
                    }
                    prev_v = v_cur;
                }
                (v_base, v_deltas)
            };

            // Allocate device buffers
            let q_bytes = std::mem::size_of::<f32>() * self.head_dim;
            let base_bytes = std::mem::size_of::<f32>() * self.head_dim;
            let delta_bytes = std::mem::size_of::<i8>() * (cache_len - 1) * self.head_dim;
            let out_bytes = std::mem::size_of::<f32>() * self.head_dim;

            let q_handle = ctx
                .memory
                .alloc(q_bytes)
                .map_err(|e| DispatchError::Memory(format!("alloc q: {e}")))?;
            let k_base_handle = ctx
                .memory
                .alloc(base_bytes)
                .map_err(|e| DispatchError::Memory(format!("alloc k_base: {e}")))?;
            let v_base_handle = ctx
                .memory
                .alloc(base_bytes)
                .map_err(|e| DispatchError::Memory(format!("alloc v_base: {e}")))?;
            let k_delta_handle = ctx
                .memory
                .alloc(delta_bytes)
                .map_err(|e| DispatchError::Memory(format!("alloc k_deltas: {e}")))?;
            let v_delta_handle = ctx
                .memory
                .alloc(delta_bytes)
                .map_err(|e| DispatchError::Memory(format!("alloc v_deltas: {e}")))?;
            let out_handle = ctx
                .memory
                .alloc(out_bytes)
                .map_err(|e| DispatchError::Memory(format!("alloc out: {e}")))?;

            // Transfer Q (f32) to device
            let q_raw = unsafe { std::slice::from_raw_parts(q_row.as_ptr() as *const u8, q_bytes) };
            ctx.memory
                .h2d(q_raw, q_handle)
                .map_err(|e| DispatchError::Transfer(format!("H2D q: {e}")))?;

            // Transfer K base + deltas
            let k_base_raw =
                unsafe { std::slice::from_raw_parts(k_base.as_ptr() as *const u8, base_bytes) };
            ctx.memory
                .h2d(k_base_raw, k_base_handle)
                .map_err(|e| DispatchError::Transfer(format!("H2D k_base: {e}")))?;

            let v_base_raw =
                unsafe { std::slice::from_raw_parts(v_base.as_ptr() as *const u8, base_bytes) };
            ctx.memory
                .h2d(v_base_raw, v_base_handle)
                .map_err(|e| DispatchError::Transfer(format!("H2D v_base: {e}")))?;

            let k_delta_raw =
                unsafe { std::slice::from_raw_parts(k_deltas.as_ptr() as *const u8, delta_bytes) };
            ctx.memory
                .h2d(k_delta_raw, k_delta_handle)
                .map_err(|e| DispatchError::Transfer(format!("H2D k_deltas: {e}")))?;

            let v_delta_raw =
                unsafe { std::slice::from_raw_parts(v_deltas.as_ptr() as *const u8, delta_bytes) };
            ctx.memory
                .h2d(v_delta_raw, v_delta_handle)
                .map_err(|e| DispatchError::Transfer(format!("H2D v_deltas: {e}")))?;

            // Launch delta-aware fused decode attention kernel
            if let Some(ref kernel) = self.delta_decode_kernel {
                kernel
                    .launch(
                        q_handle.as_ptr() as u64,
                        k_base_handle.as_ptr() as u64,
                        v_base_handle.as_ptr() as u64,
                        k_delta_handle.as_ptr() as u64,
                        v_delta_handle.as_ptr() as u64,
                        k_step,
                        v_step,
                        scale,
                        cache_len,
                        self.head_dim,
                        out_handle.as_ptr() as u64,
                    )
                    .map_err(|e| DispatchError::Kernel(format!("delta decode kernel: {e}")))?;
            }

            // Synchronize and read back
            ctx.memory
                .sync()
                .map_err(|e| DispatchError::Kernel(format!("sync: {e}")))?;

            let mut out_f32 = vec![0.0f32; self.head_dim];
            let out_ptr = unsafe { std::ptr::addr_of_mut!(out_f32[0]) as *mut u8 };
            ctx.memory
                .d2h(out_handle, unsafe {
                    std::slice::from_raw_parts_mut(out_ptr, out_bytes)
                })
                .map_err(|e| DispatchError::Transfer(format!("D2H out: {e}")))?;

            // Free device buffers
            let _ = ctx.memory.free(q_handle);
            let _ = ctx.memory.free(k_base_handle);
            let _ = ctx.memory.free(v_base_handle);
            let _ = ctx.memory.free(k_delta_handle);
            let _ = ctx.memory.free(v_delta_handle);
            let _ = ctx.memory.free(out_handle);

            attn_concat.push(out_f32);
        }

        // Flatten all heads and apply output projection
        let mut flat_attn = Vec::with_capacity(embed_dim);
        for row in attn_concat {
            flat_attn.extend(row);
        }
        let wo_output = self.wo.forward(ctx, &flat_attn, 1)?;
        Ok(wo_output)
    }

    /// Manual per-head attention fallback for small sequences or when fused kernel unavailable.
    fn forward_gpu_manual(
        &self,
        ctx: &DispatchContext,
        q_rope_t: &Tensor,
        key_cache: &Kvcache,
        value_cache: &Kvcache,
        batch_size: usize,
        seq_len: usize,
        start_pos: usize,
        scale: f32,
    ) -> Result<Vec<f32>, DispatchError> {
        let embed_dim = self.num_heads * self.head_dim;
        let cache_len = start_pos + seq_len;

        // Extract RoPE'd Q values as f32 for manual per-head attention.
        let q_f32: Vec<f32> = candle_bridge::tensor_to_f32_flat(q_rope_t)
            .map_err(|e| DispatchError::Kernel(format!("q rope to f32: {e}")))?;

        // Process each query position and head.
        let mut output = vec![0.0f32; batch_size * seq_len * embed_dim];
        for b in 0..batch_size {
            for pos in 0..seq_len {
                // Compute attention for each query head at this position.
                let mut attn_concat = Vec::with_capacity(self.num_heads);
                for q_h in 0..self.num_heads {
                    let kv_h = q_h / (self.num_heads / self.num_kv_heads);

                    // Extract Q row for this head from RoPE'd tensor: [head_dim]
                    let q_offset = ((b * seq_len + pos) * self.num_heads + q_h) * self.head_dim;
                    let q_row = &q_f32[q_offset..q_offset + self.head_dim];

                    // Compute Q @ K^T for this head against its KV group.
                    let mut scores = vec![f32::NEG_INFINITY; cache_len];
                    for j in 0..cache_len {
                        let k_slice =
                            Self::extract_head_slice(key_cache, true, kv_h, j, self.head_dim);
                        if k_slice.len() == self.head_dim {
                            let mut dot = 0.0f32;
                            for d in 0..self.head_dim {
                                dot += q_row[d] * k_slice[d].to_f32();
                            }
                            scores[j] = dot * scale;

                            // Causal mask: can't attend to future positions.
                            let global_q_pos = start_pos + pos;
                            if j > global_q_pos {
                                scores[j] = f32::NEG_INFINITY;
                            }
                        }
                    }

                    // Softmax over scores.
                    let max_s = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                    let exp_scores: Vec<f32> = scores.iter().map(|&s| (s - max_s).exp()).collect();
                    let sum_exp: f32 = exp_scores.iter().sum();
                    let attn_weights: Vec<f32> = exp_scores.iter().map(|&e| e / sum_exp).collect();

                    // Weighted sum of V values for this group.
                    let mut out_row = vec![0.0f32; self.head_dim];
                    for (j, &w) in attn_weights.iter().enumerate() {
                        let v_slice =
                            Self::extract_head_slice(value_cache, false, kv_h, j, self.head_dim);
                        if !v_slice.is_empty() {
                            for d in 0..self.head_dim {
                                out_row[d] += w * v_slice[d].to_f32();
                            }
                        }
                    }

                    attn_concat.push(out_row);
                }

                // Flatten all heads back to [num_heads * head_dim].
                let mut flat_attn = Vec::with_capacity(self.num_heads * self.head_dim);
                for row in attn_concat {
                    flat_attn.extend(row);
                }

                // Output projection.
                let wo_output = self.wo.forward(ctx, &flat_attn, 1)?;
                let out_start = (b * seq_len + pos) * embed_dim;
                output[out_start..out_start + embed_dim].copy_from_slice(&wo_output);
            }
        }

        Ok(output)
    }
}

// ── LayerDispatch: GPU-aware transformer layer ─────────────────────────────

/// A transformer layer that can dispatch to GPU or CPU.
#[derive(Clone)]
pub struct LayerDispatch {
    pub attention: AttentionDispatch,
    pub feed_forward: FeedForwardDispatch,
    pub attention_norm: RmsNormDispatch,
    pub ffn_norm: RmsNormDispatch,
}

impl LayerDispatch {
    /// Forward pass through one transformer layer with dispatch.
    ///
    /// Takes `&self`: the KV caches are passed in as `&mut Kvcache`, so the
    /// layer is not mutated. Relaxed from `&mut self` so the pre-built cached
    /// layers can be borrowed immutably across decode steps.
    pub fn forward(
        &self,
        ctx: &DispatchContext,
        x: &[f32],
        batch_size: usize,
        seq_len: usize,
        start_pos: usize,
        key_cache: &mut Kvcache,
        value_cache: &mut Kvcache,
        delta_cache: &mut Option<DeltaKvCache>,
    ) -> Result<Vec<f32>, DispatchError> {
        use crate::profiler;

        // When seq_len > 1, x is [batch_size × seq_len × embed_dim]
        // Treat each position as a separate token for norms/FFN
        let effective_batch = batch_size * seq_len;
        let embed_dim = x.len() / effective_batch;

        // Attention sub-layer: x + attn(RMSNorm(x))
        let normed = self.attention_norm.forward(x, effective_batch)?;

        let mut h = vec![0.0f32; effective_batch * embed_dim];
        {
            let _timer = profiler::time(profiler::KernelCategory::Attention);
            let attn_out = self.attention.forward(
                ctx,
                &normed,
                batch_size,
                seq_len,
                start_pos,
                key_cache,
                value_cache,
                delta_cache,
            )?;

            // Residual: x + attn_out
            for i in 0..h.len() {
                h[i] = x[i] + attn_out[i];
            }
        }

        // FFN sub-layer: h + ffn(RMSNorm(h))
        let normed_ffn = self.ffn_norm.forward(&h, effective_batch)?;

        {
            let _timer = profiler::time(profiler::KernelCategory::Gemm);
            let ffn_out = self
                .feed_forward
                .forward(ctx, &normed_ffn, effective_batch)?;

            // Residual: h + ffn_out
            for i in 0..h.len() {
                h[i] += ffn_out[i];
            }
        }

        Ok(h)
    }
}

// ── FeedForwardDispatch ────────────────────────────────────────────────────

#[derive(Clone)]
pub struct FeedForwardDispatch {
    pub w1: LinearDispatch,
    pub w2: LinearDispatch,
    pub w3: LinearDispatch,
    pub intermediate_dim: usize,
}

impl FeedForwardDispatch {
    pub fn forward(
        &self,
        ctx: &DispatchContext,
        x: &[f32],
        batch_size: usize,
    ) -> Result<Vec<f32>, DispatchError> {
        // Gate and Up projections
        let gate = self.w1.forward(ctx, x, batch_size)?;
        let up = self.w3.forward(ctx, x, batch_size)?;

        // SwiGLU: silu(gate) * up
        let swiglu_out = swiglu_dispatch(&gate, &up, self.intermediate_dim);

        // Down projection
        self.w2.forward(ctx, &swiglu_out, batch_size)
    }
}

/// SwiGLU activation: silu(x) * y
fn swiglu_dispatch(x: &[f32], y: &[f32], size: usize) -> Vec<f32> {
    let mut output = vec![0.0f32; size];
    for i in 0..size {
        // sigmoid(x), numerically stable:
        //   x >= 0 : 1 / (1 + e^{-x})
        //   x <  0 : e^{x} / (1 + e^{x})
        // (The previous else branch computed silu(x) instead of sigmoid(x),
        // corrupting output[i] = x^2*sigmoid(x)*y for x<0.)
        let sigmoid = if x[i] >= 0.0 {
            1.0 / (1.0 + (-x[i]).exp())
        } else {
            x[i].exp() / (1.0 + x[i].exp())
        };
        output[i] = sigmoid * x[i] * y[i];
    }
    output
}

// ── RmsNormDispatch ─────────────────────────────────────────────────────────

#[derive(Clone)]
pub struct RmsNormDispatch {
    weight: Vec<f32>,
    eps: f32,
}

impl RmsNormDispatch {
    pub fn new(weight: Vec<f32>, eps: f32) -> Self {
        Self { weight, eps }
    }

    pub fn forward(&self, x: &[f32], batch_size: usize) -> Result<Vec<f32>, DispatchError> {
        // RMSNorm is simple enough to do on CPU — no GPU dispatch needed
        let embed_dim = x.len() / batch_size;
        let weight_len = self.weight.len();

        // Ensure embed_dim matches weight length
        if embed_dim != weight_len {
            return Err(DispatchError::Kernel(format!(
                "RMSNorm embed_dim={} doesn't match weight_len={}",
                embed_dim, weight_len
            )));
        }

        let mut output = vec![0.0f32; x.len()];

        for b in 0..batch_size {
            let start = b * embed_dim;
            let mut rms_sum = 0.0f32;
            for i in start..start + embed_dim {
                rms_sum += x[i] * x[i];
            }
            let rms = (rms_sum / embed_dim as f32 + self.eps).sqrt();
            let inv_rms = 1.0 / rms;
            for i in start..start + embed_dim {
                output[i] = x[i] * inv_rms * self.weight[i - start];
            }
        }

        Ok(output)
    }
}

// ── Tests ──────────────────────────────────────────────────────────────────
