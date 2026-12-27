//! Attention kernel interface and configuration for Blackwell tensor cores.
//!
//! **Current implementation**: Uses GEMM-based approach (Option A)
//! - Q @ K^T via existing mma.sync GEMM kernel  
//! - Softmax on CPU (transfer to host, softmax, back to device or use directly)
//! - V @ S^T via another GEMM
//!
//! **Future optimization** (Option B): Dedicated WGMMA/tcgen05 attention PTX
//! - Single-kernel softmax + fused multiply-add
//! - Better for very long sequences
//!
use crate::kernel::device_buf::DeviceBuffer;
use crate::kernel::gemm::{CpuGemmKernel, CudaGemmKernel, GemmArch, GemmKernel};
use crate::kernel::softmax::SoftmaxKernel;
use half::f16;

/// Attention architecture selector.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AttentionArch {
    /// CPU-only attention (reference implementation).
    #[default]
    Cpu,
    /// WGMMA-based attention for Blackwell tensor cores.
    Wgmma,
    /// Tcgen05-based attention for Blackwell tensor cores.
    Tcgen05,
}

impl AttentionArch {
    pub fn name(&self) -> &'static str {
        match self {
            Self::Cpu => "CPU",
            Self::Wgmma => "WGMMA",
            Self::Tcgen05 => "tcgen05",
        }
    }
}

// Serialize/Deserialize support
impl serde::Serialize for AttentionArch {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        match self {
            Self::Cpu => "cpu".serialize(serializer),
            Self::Wgmma => "wgmma".serialize(serializer),
            Self::Tcgen05 => "tcgen05".serialize(serializer),
        }
    }
}

impl<'de> serde::Deserialize<'de> for AttentionArch {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        use serde::de::Error;
        let s = String::deserialize(deserializer)?;
        match s.as_str() {
            "cpu" => Ok(Self::Cpu),
            "wgmma" => Ok(Self::Wgmma),
            "tcgen05" => Ok(Self::Tcgen05),
            _ => Err(Error::custom(format!("Unknown AttentionArch: {}", s))),
        }
    }
}

// Conversion from GemmArch to AttentionArch
impl From<GemmArch> for AttentionArch {
    fn from(arch: GemmArch) -> Self {
        match arch {
            GemmArch::Wgmma => Self::Wgmma,
            GemmArch::Tcgen05 => Self::Tcgen05,
            GemmArch::Mma => Self::Cpu, // Fallback to CPU for mma.sync
        }
    }
}

/// Configuration for attention computation.
#[derive(Debug)]
pub struct AttentionConfig {
    pub arch: AttentionArch,
    pub use_tma: bool,
    pub num_heads: usize,
    pub head_dim: usize,
    pub max_seq: usize,
    pub block_size: usize,
    pub rope_base: f32,
    pub max_pos: usize,
    pub scale: f32, // Pre-computed scaling factor (1/sqrt(head_dim))
}

impl AttentionConfig {
    /// Create a new attention config with standard scaled dot-product scaling.
    pub fn new(num_heads: usize, head_dim: usize) -> Self {
        let scale = 1.0 / (head_dim as f32).sqrt();
        Self {
            arch: AttentionArch::Cpu,
            use_tma: true,
            num_heads,
            head_dim,
            max_seq: 4096,
            block_size: 128,
            rope_base: 10000.0,
            max_pos: 4096,
            scale,
        }
    }

    /// Default config with standard dimensions.
    pub fn default() -> Self {
        Self::new(32, 64)
    }

    pub fn with_num_heads(mut self, num_heads: usize) -> Self {
        self.num_heads = num_heads;
        self
    }

    pub fn with_head_dim(mut self, head_dim: usize) -> Self {
        self.head_dim = head_dim;
        self
    }

    pub fn with_max_seq(mut self, max_seq: usize) -> Self {
        self.max_seq = max_seq;
        self
    }

    pub fn with_arch(mut self, arch: AttentionArch) -> Self {
        self.arch = arch;
        self
    }

    pub fn with_tma(mut self, use_tma: bool) -> Self {
        self.use_tma = use_tma;
        self
    }

    pub fn with_scale(mut self, scale: f32) -> Self {
        self.scale = scale;
        self
    }
}

/// Attention kernel trait - implemented by CPU and GPU backends.
pub trait AttentionKernel: Send + Sync {
    fn forward(
        &self,
        query: &DeviceBuffer<f16>,
        key_cache: &Kvcache,
        value_cache: &Kvcache,
        mask: Option<&DeviceBuffer<f32>>,
        config: &AttentionConfig,
    ) -> Result<DeviceBuffer<f32>, AttentionError>;

    fn is_available(&self) -> bool;

    fn arch(&self) -> AttentionArch;
}

/// CPU-based attention kernel (reference implementation).
pub struct CpuAttentionKernel {
    pub arch: AttentionArch,
}

impl CpuAttentionKernel {
    pub fn new(arch: AttentionArch) -> Self {
        Self { arch }
    }
}

impl AttentionKernel for CpuAttentionKernel {
    fn forward(
        &self,
        query: &DeviceBuffer<f16>,
        key_cache: &Kvcache,
        value_cache: &Kvcache,
        _mask: Option<&DeviceBuffer<f32>>,
        config: &AttentionConfig,
    ) -> Result<DeviceBuffer<f32>, AttentionError> {
        // Extract host data from device buffers
        let q_host: Vec<f32> = query.to_host().iter().map(|&x| f16::to_f32(x)).collect();
        let k_host: Vec<f32> = key_cache
            .buffer()
            .to_host()
            .iter()
            .map(|&x| f16::to_f32(x))
            .collect();
        let v_host: Vec<f32> = value_cache
            .buffer()
            .to_host()
            .iter()
            .map(|&x| f16::to_f32(x))
            .collect();

        let num_heads = config.num_heads;
        let head_dim = config.head_dim;
        let n = key_cache.seq_len();
        let query_seq_len = q_host.len() / (num_heads * head_dim);

        // Step 1: Q @ K^T -> scores [query_seq_len, num_heads, cache_seq_len]
        // Use optimized blocked GEMM with transpose for better cache performance
        let gemm = CpuGemmKernel::new();
        let mut scores = vec![0.0f32; query_seq_len * num_heads * n];

        for h in 0..num_heads {
            // Compute Q_h @ K_h^T where each has shape [query_seq_len, head_dim] and [n, head_dim]
            let q_h = &q_host[h * query_seq_len * head_dim..(h + 1) * query_seq_len * head_dim];
            let k_h = &k_host[h * n * head_dim..(h + 1) * n * head_dim];

            // Transpose K_h for efficient GEMM: scores = Q @ K^T
            gemm.gemm_f32_t(
                q_h,
                k_h,
                &mut scores[h * query_seq_len * n..],
                query_seq_len,
                n,
                head_dim,
                1.0,
                0.0,
            )
            .map_err(AttentionError::Gemm)?;

            // Apply scaling factor after GEMM
            let scores_h = &mut scores[h * query_seq_len * n..(h + 1) * query_seq_len * n];
            for s in scores_h.iter_mut() {
                *s *= config.scale;
            }
        }

        // Step 2: Softmax on cache_seq_len dimension (optimized with logsumexp)
        let mut softmax_scores = vec![0.0f32; scores.len()];
        for qs in 0..query_seq_len {
            for h in 0..num_heads {
                let start = (qs * num_heads + h) * n;
                let softmax_row = &scores[start..start + n];

                // Logsumexp trick: find max first for numerical stability
                let max_val = softmax_row
                    .iter()
                    .cloned()
                    .fold(f32::NEG_INFINITY, f32::max);

                // Compute exp(x - max) and accumulate sum in one pass
                let mut sum = 0.0f32;
                for i in 0..n {
                    let exp_val = (softmax_row[i] - max_val).exp();
                    softmax_scores[start + i] = exp_val;
                    sum += exp_val;
                }

                // Normalize by dividing by sum
                if sum > 0.0 {
                    let inv_sum = 1.0 / sum;
                    for i in 0..n {
                        softmax_scores[start + i] *= inv_sum;
                    }
                }
            }
        }

        // Step 3: Softmax @ V -> output [query_seq_len, num_heads, head_dim]
        let mut output = vec![0.0f32; query_seq_len * num_heads * head_dim];

        for h in 0..num_heads {
            // Compute S_h @ V_h where each has shape [query_seq_len, n] and [n, head_dim]
            let s_h = &softmax_scores[h * query_seq_len * n..(h + 1) * query_seq_len * n];
            let v_h = &v_host[h * n * head_dim..(h + 1) * n * head_dim];

            gemm.gemm_f32(
                s_h,
                v_h,
                &mut output[h * query_seq_len * head_dim..],
                query_seq_len,
                head_dim,
                n,
                1.0,
                0.0,
            )
            .map_err(AttentionError::Gemm)?;
        }

        // Convert back to device buffer
        Ok(DeviceBuffer::from_host(output))
    }

    fn is_available(&self) -> bool {
        true
    }

    fn arch(&self) -> AttentionArch {
        self.arch
    }
}

/// Slice of KV cache for attention computation (stub for now).
#[derive(Debug, Clone)]
pub struct AttentionSlice {
    /// Base device pointer for the entire K+V buffer.
    pub gmem_addr: u64,
    /// Number of heads in the cache.
    pub num_heads: usize,
    /// Dimension per head.
    pub head_dim: usize,
    /// Maximum sequence length (needed for V base calculation).
    pub max_seq: usize,
    /// Head index (0..num_heads).
    pub head_idx: usize,
    /// Sequence start position.
    pub seq_start: usize,
    /// Number of sequence positions (box Y).
    pub seq_len: usize,
    /// Whether this is the K tensor (true) or V tensor (false).
    pub is_key: bool,
}

impl AttentionSlice {
    pub fn new(
        gmem_addr: u64,
        num_heads: usize,
        head_dim: usize,
        max_seq: usize,
        head_idx: usize,
        seq_start: usize,
        seq_len: usize,
        is_key: bool,
    ) -> Self {
        Self {
            gmem_addr,
            num_heads,
            head_dim,
            max_seq,
            head_idx,
            seq_start,
            seq_len,
            is_key,
        }
    }

    pub fn base_addr(&self) -> u64 {
        let head_stride = self.num_heads * self.head_dim;
        let head_offset = self.head_idx * self.head_dim;
        if self.is_key {
            self.gmem_addr + (head_stride * head_offset) as u64 * 2
        } else {
            self.gmem_addr + (head_stride * self.max_seq + head_stride * head_offset) as u64 * 2
        }
    }
}

/// **Option B**: Dedicated WGMMA/tcgen05 attention kernel (future optimization).
pub struct CudaAttentionKernel {
    arch: AttentionArch,
}

impl CudaAttentionKernel {
    pub fn new(arch: AttentionArch) -> Self {
        Self { arch }
    }
}

impl AttentionKernel for CudaAttentionKernel {
    fn forward(
        &self,
        _query: &DeviceBuffer<f16>,
        _key_cache: &Kvcache,
        _value_cache: &Kvcache,
        _mask: Option<&DeviceBuffer<f32>>,
        _config: &AttentionConfig,
    ) -> Result<DeviceBuffer<f32>, AttentionError> {
        // F-5: this placeholder used to return zeros while is_available()
        // claimed true — silently wrong output. Error until the real WGMMA
        // integration lands (Option B). The honest stub pattern already exists
        // in attention_stub.rs, though its cfg gating excludes it from every
        // build; this impl now matches that pattern.
        Err(AttentionError::NotAvailable)
    }

    fn is_available(&self) -> bool {
        // F-5: honest availability. WGMMA/tcgen05 integration is future work;
        // flip to a real device probe (sm_12.0 Blackwell consumer or sm_10.x
        // datacenter) when the kernel exists.
        false
    }

    fn arch(&self) -> AttentionArch {
        self.arch
    }
}

/// Builder for WGMMA attention kernels.
pub struct CudaAttentionKernelBuilder {
    arch: AttentionArch,
    context: std::sync::Arc<cudarc::driver::safe::CudaContext>,
    stream: std::sync::Arc<cudarc::driver::safe::CudaStream>,
    device_info: crate::cuda_runtime::CudaDeviceInfo,
}

impl CudaAttentionKernelBuilder {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        arch: AttentionArch,
        context: std::sync::Arc<cudarc::driver::safe::CudaContext>,
        stream: std::sync::Arc<cudarc::driver::safe::CudaStream>,
        device_info: crate::cuda_runtime::CudaDeviceInfo,
    ) -> Self {
        println!(
            "WGMMA builder created for {} (sm_{}.{}), {} MiB free",
            device_info.name,
            device_info.compute_capability.0,
            device_info.compute_capability.1,
            device_info.free_memory / (1024 * 1024)
        );

        Self {
            arch,
            context,
            stream,
            device_info,
        }
    }

    pub fn build(self) -> Result<CudaAttentionKernel, AttentionError> {
        println!(
            "Building WGMMA kernel for {} architecture",
            self.arch.name()
        );

        Ok(CudaAttentionKernel::new(self.arch))
    }
}

/// **Option A**: GEMM-based attention using existing mma.sync kernel.
pub struct GemmBasedAttentionKernel {
    gemm_kernel: CudaGemmKernel,
    backend: std::sync::Arc<crate::kernel::memory::CudaMemoryBackend>,
    softmax_kernel: Box<dyn SoftmaxKernel>,
}

impl GemmBasedAttentionKernel {
    pub fn new(
        gemm_kernel: CudaGemmKernel,
        backend: std::sync::Arc<crate::kernel::memory::CudaMemoryBackend>,
        softmax_kernel: Box<dyn SoftmaxKernel>,
    ) -> Self {
        Self {
            gemm_kernel,
            backend,
            softmax_kernel,
        }
    }

    /// Forward pass for GEMM-based attention.
    pub fn forward(
        &self,
        query: &DeviceBuffer<f16>,
        key_cache: &Kvcache,
        value_cache: &Kvcache,
        _mask: Option<&DeviceBuffer<f32>>,
        config: &AttentionConfig,
    ) -> Result<DeviceBuffer<f32>, AttentionError> {
        let num_heads = config.num_heads;
        let head_dim = config.head_dim;
        let n = key_cache.seq_len();
        let query_seq_len = query.len() / (num_heads * head_dim);

        println!(
            "GEMM attention: Q[{}, {}] x K[{}, {}] -> scores[{}, {}]",
            query_seq_len, num_heads, n, num_heads, query_seq_len, n
        );

        // Step 1: Q @ K^T -> scores [query_seq_len * num_heads, n]
        let q_m = query_seq_len * num_heads;
        let q_k = head_dim;
        let k_n = n;

        // Allocate scores buffer on device
        let mut scores_buffer = DeviceBuffer::<f32>::zeros_device(&*self.backend, q_m * k_n)
            .map_err(|e| AttentionError::Cuda(format!("scores alloc: {e}")))?;

        // Launch Q @ K^T via GEMM (mma.sync tensor cores)
        self.gemm_kernel
            .matmul(
                1.0, // alpha
                query,
                key_cache.buffer(),
                0.0, // beta (don't accumulate)
                &mut scores_buffer,
                q_m, // m = query_seq_len * num_heads
                k_n, // n = cache_seq_len (K is transposed)
                q_k, // k = head_dim
            )
            .map_err(AttentionError::Gemm)?;

        // Synchronize stream to ensure GEMM completes (event-based: see
        // cuda_shim::stream_synchronize for why cuStreamSynchronize alone
        // is not a reliable blocking wait).
        crate::cuda_shim::stream_synchronize(self.gemm_kernel.stream())
            .map_err(|e| AttentionError::Cuda(format!("synchronize: {e}")))?;

        // Step 2: Read back scores and apply softmax on CPU
        let mut scores_host = scores_buffer
            .to_host_vec(&*self.backend)
            .map_err(AttentionError::Transfer)?;

        // Apply scaling factor (1/sqrt(head_dim))
        for score in scores_host.iter_mut() {
            *score *= config.scale;
        }

        // Step 3: Softmax on cache_seq_len dimension
        let softmax_scores = self.softmax_1d(&scores_host, query_seq_len * num_heads, n);

        // Step 4: S @ V -> output [query_seq_len, num_heads, head_dim]
        let s_m = query_seq_len * num_heads;
        let s_k = n;
        let v_n = head_dim;

        // Convert softmax scores to f16 and allocate on device
        let softmax_scores_f16: Vec<f16> =
            softmax_scores.iter().map(|&x| f16::from_f32(x)).collect();
        let softmax_buf = DeviceBuffer::from_host_device(&*self.backend, &softmax_scores_f16)
            .map_err(|e| AttentionError::Cuda(format!("softmax buf alloc: {e}")))?;

        let mut output_buffer = DeviceBuffer::<f32>::zeros_device(&*self.backend, s_m * v_n)
            .map_err(|e| AttentionError::Cuda(format!("output alloc: {e}")))?;

        // Launch S @ V via GEMM (V is transposed)
        self.gemm_kernel
            .matmul(
                1.0,                  // alpha
                &softmax_buf,         // S (f16)
                value_cache.buffer(), // V (f16)
                0.0,                  // beta
                &mut output_buffer,
                s_m, // m = query_seq_len * num_heads
                v_n, // n = head_dim
                s_k, // k = cache_seq_len (V is transposed)
            )
            .map_err(AttentionError::Gemm)?;

        // Synchronize before returning (event-based: see
        // cuda_shim::stream_synchronize for why cuStreamSynchronize alone
        // is not a reliable blocking wait).
        crate::cuda_shim::stream_synchronize(self.gemm_kernel.stream())
            .map_err(|e| AttentionError::Cuda(format!("synchronize: {e}")))?;

        Ok(output_buffer)
    }

    /// 1D softmax along the last dimension - optimized with logsumexp trick.
    fn softmax_1d(&self, scores: &[f32], batch_size: usize, seq_len: usize) -> Vec<f32> {
        let mut output = vec![0.0f32; batch_size * seq_len];

        // Process each row independently (already parallelizable across rows)
        for b in 0..batch_size {
            let start = b * seq_len;
            let softmax_row = &scores[start..start + seq_len];

            // Logsumexp trick: find max first for numerical stability
            let max_val = softmax_row
                .iter()
                .cloned()
                .fold(f32::NEG_INFINITY, f32::max);

            // Compute exp(x - max) and accumulate sum in one pass
            let mut sum = 0.0f32;
            for i in 0..seq_len {
                let exp_val = (softmax_row[i] - max_val).exp();
                output[start + i] = exp_val;
                sum += exp_val;
            }

            // Normalize by dividing by sum
            if sum > 0.0 {
                let inv_sum = 1.0 / sum;
                for i in 0..seq_len {
                    output[start + i] *= inv_sum;
                }
            }
        }

        output
    }
}

impl AttentionKernel for GemmBasedAttentionKernel {
    fn forward(
        &self,
        query: &DeviceBuffer<f16>,
        key_cache: &Kvcache,
        value_cache: &Kvcache,
        mask: Option<&DeviceBuffer<f32>>,
        config: &AttentionConfig,
    ) -> Result<DeviceBuffer<f32>, AttentionError> {
        self.forward(query, key_cache, value_cache, mask, config)
    }

    fn is_available(&self) -> bool {
        true
    }

    fn arch(&self) -> AttentionArch {
        AttentionArch::Wgmma
    }
}

/// Attention errors.
#[derive(Debug, thiserror::Error)]
pub enum AttentionError {
    #[error("attention config invalid: num_heads={num_heads}, head_dim={head_dim}")]
    InvalidConfig { num_heads: usize, head_dim: usize },

    #[error("buffer size mismatch: expected={expected}, got={got}")]
    BufferSizeMismatch { expected: usize, got: usize },

    #[error("invalid dimensions: num_heads={num_heads}, head_dim={head_dim}")]
    InvalidDimensions {
        num_heads: usize,
        head_dim: usize,
        seq_len: usize,
    },

    #[error("GEMM error: {0}")]
    Gemm(#[from] crate::kernel::gemm::GemmError),

    #[error("kernel launch failed: {detail}")]
    KernelLaunchFailed { detail: String },

    #[error("attention not available")]
    NotAvailable,

    #[error("kernel launch failed: {0}")]
    LaunchFailed(String),

    #[error("transfer error: {0}")]
    Transfer(#[from] crate::kernel::device_buf::DeviceBufferError),

    #[error("softmax error: {0}")]
    Softmax(#[from] crate::kernel::softmax::SoftmaxError),

    #[error("unsupported architecture: {0}")]
    UnsupportedArch(String),

    #[error("CUDA not available")]
    CudaNotAvailable,

    #[error("CUDA error: {0}")]
    Cuda(String),
}

// Import Kvcache here to avoid circular dependency issues
use crate::kernel::kvcache::Kvcache;
