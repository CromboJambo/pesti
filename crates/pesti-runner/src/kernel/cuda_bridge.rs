//! cuBLAS-based F16 GEMM bridge for PESTI.
//! Thin wrapper over cudarc's cuBLAS bindings, using hgemm (F16 matmul).
//! Uses cudarc's safe API: CudaBlas + Gemm trait with CudaSlice memory management.

#[cfg(feature = "cuda")]
use cudarc::cublas::safe::{CudaBlas, Gemm, GemmConfig};
#[cfg(feature = "cuda")]
use cudarc::driver::{CudaContext, CudaStream, DevicePtr, DevicePtrMut};
use half::f16;
#[cfg(feature = "cuda")]
use std::sync::Arc;

/// CUDA bridge that manages cuBLAS handle and device context.
pub struct CudaBridge {
    #[cfg(feature = "cuda")]
    ctx: Arc<CudaContext>,
    #[cfg(feature = "cuda")]
    blas: Arc<CudaBlas>,
    #[cfg(feature = "cuda")]
    stream: Arc<CudaStream>,
}

impl CudaBridge {
    /// Get a reference to the CUDA context (for building kernels).
    #[cfg(feature = "cuda")]
    pub fn context(&self) -> &Arc<CudaContext> {
        &self.ctx
    }

    /// Get a reference to the CUDA stream (for weight uploads etc.)
    #[cfg(feature = "cuda")]
    pub fn stream(&self) -> &Arc<CudaStream> {
        &self.stream
    }

    /// Create a new CUDA bridge with cuBLAS handle.
    pub fn new() -> Result<Self, String> {
        #[cfg(feature = "cuda")]
        {
            let ctx = CudaContext::new(0).map_err(|e| format!("CUDA init failed: {:?}", e))?;
            let stream = ctx.default_stream();
            let blas = Arc::new(
                CudaBlas::new(stream.clone())
                    .map_err(|e| format!("cuBLAS create failed: {}", e))?,
            );
            Ok(Self { ctx, blas, stream })
        }

        #[cfg(not(feature = "cuda"))]
        Err("CUDA feature not enabled".to_string())
    }

    /// Execute F32 GEMM: y = x @ W^T where x is [m,k], W is [n,k] -> y is [m,n]
    pub fn gemm_f32(
        &self,
        x: &[f32],
        weights: &[f32],
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<Vec<f32>, String> {
        #[cfg(feature = "cuda")]
        {
            use cudarc::cublas::sys;

            let stream = &self.stream;

            // Allocate device memory for f32 data
            let mut x_dev = unsafe { stream.alloc(x.len()) }
                .map_err(|e| format!("cudaMalloc X (f32) failed: {:?}", e))?;
            let mut w_dev = unsafe { stream.alloc(weights.len()) }
                .map_err(|e| format!("cudaMalloc W (f32) failed: {:?}", e))?;
            let mut y_dev = unsafe { stream.alloc(m * n) }
                .map_err(|e| format!("cudaMalloc Y (f32) failed: {:?}", e))?;

            // Copy input to device
            stream
                .memcpy_htod(x, &mut x_dev)
                .map_err(|e| format!("cudaMemcpy H2D X (f32) failed: {:?}", e))?;
            stream
                .memcpy_htod(weights, &mut w_dev)
                .map_err(|e| format!("cudaMemcpy H2D W (f32) failed: {:?}", e))?;

            // Compute C = X @ W^T using f32 cuBLAS (sgemm)
            // Same layout as f16 version but with f32 alpha/beta
            let alpha = 1.0f32;
            let beta = 0.0f32;

            unsafe {
                self.blas
                    .gemm(
                        GemmConfig {
                            transa: sys::cublasOperation_t::CUBLAS_OP_T,
                            transb: sys::cublasOperation_t::CUBLAS_OP_N,
                            m: n as i32,
                            n: m as i32,
                            k: k as i32,
                            alpha,
                            lda: k as i32,
                            ldb: k as i32,
                            beta,
                            ldc: n as i32,
                        },
                        &w_dev,
                        &x_dev,
                        &mut y_dev,
                    )
                    .map_err(|e| format!("cuBLAS sgemm (f32) failed: {:?}", e))?;
            }

            // Copy result back to host
            let mut y_host = vec![0.0f32; m * n];
            stream
                .memcpy_dtoh(&y_dev, &mut y_host)
                .map_err(|e| format!("cudaMemcpy D2H Y (f32) failed: {:?}", e))?;

            drop(x_dev);
            drop(w_dev);
            drop(y_dev);

            Ok(y_host)
        }

        #[cfg(not(feature = "cuda"))]
        {
            Err("CUDA feature not enabled".to_string())
        }
    }

    /// Execute F16 GEMM: y = x @ W^T where x is [m,k], W is [n,k] -> y is [m,n]
    pub fn gemm_f16(
        &self,
        x: &[f16],
        weights: &[f16],
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<Vec<f32>, String> {
        #[cfg(feature = "cuda")]
        {
            use cudarc::cublas::sys;

            let stream = &self.stream;

            // Allocate device memory using cudarc's safe slice API
            let mut x_dev = unsafe { stream.alloc(x.len()) }
                .map_err(|e| format!("cudaMalloc X failed: {:?}", e))?;
            let mut w_dev = unsafe { stream.alloc(weights.len()) }
                .map_err(|e| format!("cudaMalloc W failed: {:?}", e))?;
            let mut y_dev = unsafe { stream.alloc(m * n) }
                .map_err(|e| format!("cudaMalloc Y failed: {:?}", e))?;

            // Copy input to device using cudarc's safe copy API
            stream
                .memcpy_htod(x, &mut x_dev)
                .map_err(|e| format!("cudaMemcpy H2D X failed: {:?}", e))?;
            stream
                .memcpy_htod(weights, &mut w_dev)
                .map_err(|e| format!("cudaMemcpy H2D W failed: {:?}", e))?;

            // Compute C = X @ W^T where X is [m,k] row-major, W is [n,k] row-major -> C is [m,n]
            // cuBLAS is column-major. In col-major terms: C_colmajor[n,m] = W @ X^T
            //   - A=W stored as row-major[n,k]=col-major[k,n], use transa=T, lda=k
            //   - B=X stored as row-major[m,k]=col-major[k,m], use transb=N, ldb=k
            //   - C=[n,m] col-major, ldc=n (for batch_size=1 flat output is identical)
            let alpha = f16::from_f32(1.0);
            let beta = f16::from_f32(0.0);

            unsafe {
                self.blas
                    .gemm(
                        GemmConfig {
                            transa: sys::cublasOperation_t::CUBLAS_OP_T,
                            transb: sys::cublasOperation_t::CUBLAS_OP_N,
                            m: n as i32,
                            n: m as i32,
                            k: k as i32,
                            alpha,
                            lda: k as i32,
                            ldb: k as i32,
                            beta,
                            ldc: n as i32,
                        },
                        &w_dev,
                        &x_dev,
                        &mut y_dev,
                    )
                    .map_err(|e| format!("cuBLAS hgemm (f16) failed: {:?}", e))?;
            }

            // Don't sync here — caller will sync once at end of forward pass
            // stream.synchronize() removed to eliminate per-GEMM serialization

            // Copy result back to host using cudarc's safe copy API
            let mut y_host = vec![f16::from_f32(0.0); m * n];
            stream
                .memcpy_dtoh(&y_dev, &mut y_host)
                .map_err(|e| format!("cudaMemcpy D2H Y failed: {:?}", e))?;

            // Free device memory (drop releases CudaSlice)
            drop(x_dev);
            drop(w_dev);
            drop(y_dev);

            // Convert F16 results to F32
            Ok(y_host.iter().map(|v| v.to_f32()).collect())
        }

        #[cfg(not(feature = "cuda"))]
        {
            Err("CUDA feature not enabled".to_string())
        }
    }

    /// Execute GEMM with pre-uploaded device weights (persistent buffer).
    pub fn gemm_f16_with_device_weights(
        &self,
        x: &[f16],
        w_dev: &cudarc::driver::CudaSlice<f16>,
        m: usize,
        n: usize,
        k: usize,
    ) -> crate::error::Result<Vec<f32>> {
        #[cfg(feature = "cuda")]
        {
            use cudarc::cublas::sys;

            let stream = &self.stream;

            // Allocate device memory for input and output only (weights already on GPU)
            let mut x_dev = unsafe { stream.alloc(x.len()) }.map_err(|e| {
                crate::error::RunnerError::Kernel(format!("cudaMalloc X failed: {:?}", e))
            })?;
            let mut y_dev = unsafe { stream.alloc(m * n) }.map_err(|e| {
                crate::error::RunnerError::Kernel(format!("cudaMalloc Y failed: {:?}", e))
            })?;

            // Copy input to device
            stream.memcpy_htod(x, &mut x_dev).map_err(|e| {
                crate::error::RunnerError::Kernel(format!("cudaMemcpy H2D X failed: {:?}", e))
            })?;

            // Compute C = X @ W^T where X is [m,k] row-major, W is [n,k] row-major -> C is [m,n]
            // cuBLAS is column-major. In col-major terms: C_colmajor[n,m] = W @ X^T
            //   - A=W stored as row-major[n,k]=col-major[k,n], use transa=T, lda=k
            //   - B=X stored as row-major[m,k]=col-major[k,m], use transb=N, ldb=k
            //   - C=[n,m] col-major, ldc=n (for batch_size=1 flat output is identical)
            let alpha = f16::from_f32(1.0);
            let beta = f16::from_f32(0.0);

            unsafe {
                self.blas
                    .gemm(
                        GemmConfig {
                            transa: sys::cublasOperation_t::CUBLAS_OP_T,
                            transb: sys::cublasOperation_t::CUBLAS_OP_N,
                            m: n as i32,
                            n: m as i32,
                            k: k as i32,
                            alpha,
                            lda: k as i32,
                            ldb: k as i32,
                            beta,
                            ldc: n as i32,
                        },
                        w_dev,
                        &x_dev,
                        &mut y_dev,
                    )
                    .map_err(|e| {
                        crate::error::RunnerError::Kernel(format!(
                            "cuBLAS gemm (f16, device weights) failed: {:?}",
                            e
                        ))
                    })?;
            }

            // Copy result back to host (no sync — caller will sync once at end of forward pass)
            let mut y_host = vec![f16::from_f32(0.0); m * n];
            stream.memcpy_dtoh(&y_dev, &mut y_host).map_err(|e| {
                crate::error::RunnerError::Kernel(format!("cudaMemcpy D2H Y failed: {:?}", e))
            })?;

            // Free device memory
            drop(x_dev);
            drop(y_dev);

            // Convert F16 results to F32
            Ok(y_host.iter().map(|v| v.to_f32()).collect())
        }

        #[cfg(not(feature = "cuda"))]
        {
            Err(crate::error::RunnerError::Kernel(
                "CUDA feature not enabled".to_string(),
            ))
        }
    }
}

/// Shared singleton CUDA bridge (one cuBLAS handle for the whole process).
pub fn get_bridge() -> &'static CudaBridge {
    static BRIDGE: std::sync::OnceLock<CudaBridge> = std::sync::OnceLock::new();
    BRIDGE.get_or_init(|| match CudaBridge::new() {
        Ok(b) => b,
        Err(e) => panic!("CUDA bridge init failed: {}", e),
    })
}

impl CudaBridge {
    /// Execute F32 GEMM with pre-uploaded device weights (persistent buffer).
    pub fn gemm_f32_with_device_weights(
        &self,
        x: &[f32],
        w_dev: &cudarc::driver::CudaSlice<f32>,
        m: usize,
        n: usize,
        k: usize,
    ) -> crate::error::Result<Vec<f32>> {
        #[cfg(feature = "cuda")]
        {
            use cudarc::cublas::sys;

            let stream = &self.stream;

            // Allocate device memory for input and output only (weights already on GPU)
            let mut x_dev = unsafe { stream.alloc(x.len()) }.map_err(|e| {
                crate::error::RunnerError::Kernel(format!("cudaMalloc X f32 failed: {:?}", e))
            })?;
            let mut y_dev = unsafe { stream.alloc(m * n) }.map_err(|e| {
                crate::error::RunnerError::Kernel(format!("cudaMalloc Y f32 failed: {:?}", e))
            })?;

            // Copy input to device
            stream.memcpy_htod(x, &mut x_dev).map_err(|e| {
                crate::error::RunnerError::Kernel(format!("cudaMemcpy H2D X f32 failed: {:?}", e))
            })?;

            // Compute C = X @ W^T using f32 (sgemm)
            let alpha = 1.0f32;
            let beta = 0.0f32;

            unsafe {
                self.blas
                    .gemm(
                        GemmConfig {
                            transa: sys::cublasOperation_t::CUBLAS_OP_T,
                            transb: sys::cublasOperation_t::CUBLAS_OP_N,
                            m: n as i32,
                            n: m as i32,
                            k: k as i32,
                            alpha,
                            lda: k as i32,
                            ldb: k as i32,
                            beta,
                            ldc: n as i32,
                        },
                        w_dev,
                        &x_dev,
                        &mut y_dev,
                    )
                    .map_err(|e| {
                        crate::error::RunnerError::Kernel(format!(
                            "cuBLAS gemm (f32, device weights) failed: {:?}",
                            e
                        ))
                    })?;
            }

            // Copy result back to host (no sync — caller will sync once at end of forward pass)
            let mut y_host = vec![0.0f32; m * n];
            stream.memcpy_dtoh(&y_dev, &mut y_host).map_err(|e| {
                crate::error::RunnerError::Kernel(format!("cudaMemcpy D2H Y f32 failed: {:?}", e))
            })?;

            // Free device memory
            drop(x_dev);
            drop(y_dev);

            Ok(y_host)
        }

        #[cfg(not(feature = "cuda"))]
        {
            Err(crate::error::RunnerError::Kernel(
                "CUDA feature not enabled".to_string(),
            ))
        }
    }

    /// Execute F16 GEMM entirely on GPU: y_dev = x_dev @ W_dev^T.
    /// No host round-trip — all data stays in VRAM. This is the key optimization
    /// for decode performance: eliminates H2D/D2H transfers for intermediate results.
    ///
    /// Layout: x_dev is [m, k] row-major (f16), W_dev is [n, k] row-major (f16),
    /// y_dev is [m, n] row-major (f16). cuBLAS column-major equivalent:
    /// C_colmajor[n,m] = W_colmajor[k,n]^T @ X_colmajor[k,m]
    pub fn gemm_f16_d2d(
        &self,
        x_dev: &cudarc::driver::CudaSlice<f16>,
        w_dev: &cudarc::driver::CudaSlice<f16>,
        y_dev: &mut cudarc::driver::CudaSlice<f16>,
        m: usize,
        n: usize,
        k: usize,
    ) -> crate::error::Result<()> {
        #[cfg(feature = "cuda")]
        {
            use cudarc::cublas::sys;

            let alpha = f16::from_f32(1.0);
            let beta = f16::from_f32(0.0);

            unsafe {
                self.blas
                    .gemm(
                        GemmConfig {
                            transa: sys::cublasOperation_t::CUBLAS_OP_T,
                            transb: sys::cublasOperation_t::CUBLAS_OP_N,
                            m: n as i32,
                            n: m as i32,
                            k: k as i32,
                            alpha,
                            lda: k as i32,
                            ldb: k as i32,
                            beta,
                            ldc: n as i32,
                        },
                        w_dev,
                        x_dev,
                        y_dev,
                    )
                    .map_err(|e| {
                        crate::error::RunnerError::Kernel(format!(
                            "cuBLAS gemm (f16 d2d) failed: {:?}",
                            e
                        ))
                    })?;
            }

            Ok(())
        }

        #[cfg(not(feature = "cuda"))]
        {
            let _ = (x_dev, w_dev, y_dev, m, n, k);
            Err(crate::error::RunnerError::Kernel(
                "CUDA feature not enabled".to_string(),
            ))
        }
    }

    /// Execute F32 GEMM entirely on GPU: y_dev = x_dev @ W_dev^T.
    pub fn gemm_f32_d2d(
        &self,
        x_dev: &cudarc::driver::CudaSlice<f32>,
        w_dev: &cudarc::driver::CudaSlice<f32>,
        y_dev: &mut cudarc::driver::CudaSlice<f32>,
        m: usize,
        n: usize,
        k: usize,
    ) -> crate::error::Result<()> {
        #[cfg(feature = "cuda")]
        {
            use cudarc::cublas::sys;

            let alpha = 1.0f32;
            let beta = 0.0f32;

            unsafe {
                self.blas
                    .gemm(
                        GemmConfig {
                            transa: sys::cublasOperation_t::CUBLAS_OP_T,
                            transb: sys::cublasOperation_t::CUBLAS_OP_N,
                            m: n as i32,
                            n: m as i32,
                            k: k as i32,
                            alpha,
                            lda: k as i32,
                            ldb: k as i32,
                            beta,
                            ldc: n as i32,
                        },
                        w_dev,
                        x_dev,
                        y_dev,
                    )
                    .map_err(|e| {
                        crate::error::RunnerError::Kernel(format!(
                            "cuBLAS gemm (f32 d2d) failed: {:?}",
                            e
                        ))
                    })?;
            }

            Ok(())
        }

        #[cfg(not(feature = "cuda"))]
        {
            let _ = (x_dev, w_dev, y_dev, m, n, k);
            Err(crate::error::RunnerError::Kernel(
                "CUDA feature not enabled".to_string(),
            ))
        }
    }

    /// Allocate a device buffer of `count` f16 elements.
    pub fn alloc_f16(&self, count: usize) -> crate::error::Result<cudarc::driver::CudaSlice<f16>> {
        #[cfg(feature = "cuda")]
        {
            let buf = unsafe { self.stream.alloc(count) }.map_err(|e| {
                crate::error::RunnerError::Kernel(format!(
                    "cudaMalloc f16[{}] failed: {:?}",
                    count, e
                ))
            })?;
            Ok(buf)
        }

        #[cfg(not(feature = "cuda"))]
        {
            let _ = count;
            Err(crate::error::RunnerError::Kernel(
                "CUDA feature not enabled".to_string(),
            ))
        }
    }

    /// Allocate a device buffer of `count` f32 elements.
    pub fn alloc_f32(&self, count: usize) -> crate::error::Result<cudarc::driver::CudaSlice<f32>> {
        #[cfg(feature = "cuda")]
        {
            let buf = unsafe { self.stream.alloc(count) }.map_err(|e| {
                crate::error::RunnerError::Kernel(format!(
                    "cudaMalloc f32[{}] failed: {:?}",
                    count, e
                ))
            })?;
            Ok(buf)
        }

        #[cfg(not(feature = "cuda"))]
        {
            let _ = count;
            Err(crate::error::RunnerError::Kernel(
                "CUDA feature not enabled".to_string(),
            ))
        }
    }

    /// Copy f32 host data to a device buffer.
    pub fn h2d_f32(
        &self,
        src: &[f32],
        dst: &mut cudarc::driver::CudaSlice<f32>,
    ) -> crate::error::Result<()> {
        #[cfg(feature = "cuda")]
        {
            self.stream.memcpy_htod(src, dst).map_err(|e| {
                crate::error::RunnerError::Kernel(format!("cudaMemcpy H2D f32 failed: {:?}", e))
            })?;
            Ok(())
        }

        #[cfg(not(feature = "cuda"))]
        {
            let _ = (src, dst);
            Err(crate::error::RunnerError::Kernel(
                "CUDA feature not enabled".to_string(),
            ))
        }
    }

    /// Copy f16 host data to a device buffer.
    pub fn h2d_f16(
        &self,
        src: &[f16],
        dst: &mut cudarc::driver::CudaSlice<f16>,
    ) -> crate::error::Result<()> {
        #[cfg(feature = "cuda")]
        {
            self.stream.memcpy_htod(src, dst).map_err(|e| {
                crate::error::RunnerError::Kernel(format!("cudaMemcpy H2D f16 failed: {:?}", e))
            })?;
            Ok(())
        }

        #[cfg(not(feature = "cuda"))]
        {
            let _ = (src, dst);
            Err(crate::error::RunnerError::Kernel(
                "CUDA feature not enabled".to_string(),
            ))
        }
    }

    /// Copy f32 data from device to host.
    pub fn d2h_f32(
        &self,
        src: &cudarc::driver::CudaSlice<f32>,
        dst: &mut [f32],
    ) -> crate::error::Result<()> {
        #[cfg(feature = "cuda")]
        {
            self.stream.memcpy_dtoh(src, dst).map_err(|e| {
                crate::error::RunnerError::Kernel(format!("cudaMemcpy D2H f32 failed: {:?}", e))
            })?;
            Ok(())
        }

        #[cfg(not(feature = "cuda"))]
        {
            let _ = (src, dst);
            Err(crate::error::RunnerError::Kernel(
                "CUDA feature not enabled".to_string(),
            ))
        }
    }

    /// Copy f16 data from device to host.
    pub fn d2h_f16(
        &self,
        src: &cudarc::driver::CudaSlice<f16>,
        dst: &mut [f16],
    ) -> crate::error::Result<()> {
        #[cfg(feature = "cuda")]
        {
            self.stream.memcpy_dtoh(src, dst).map_err(|e| {
                crate::error::RunnerError::Kernel(format!("cudaMemcpy D2H f16 failed: {:?}", e))
            })?;
            Ok(())
        }

        #[cfg(not(feature = "cuda"))]
        {
            let _ = (src, dst);
            Err(crate::error::RunnerError::Kernel(
                "CUDA feature not enabled".to_string(),
            ))
        }
    }

    /// Synchronize the CUDA stream (wait for all pending operations).
    pub fn sync(&self) -> crate::error::Result<()> {
        #[cfg(feature = "cuda")]
        {
            self.stream.synchronize().map_err(|e| {
                crate::error::RunnerError::Kernel(format!("cudaStreamSynchronize failed: {:?}", e))
            })?;
            Ok(())
        }

        #[cfg(not(feature = "cuda"))]
        {
            Err(crate::error::RunnerError::Kernel(
                "CUDA feature not enabled".to_string(),
            ))
        }
    }
}

/// Free function wrapper for GEMM (f16 input/output, returns f32).
/// Uses plain cuBLAS with per-call GPU allocation. No weight caching.
pub fn gemm_f16(
    x: &[half::f16],
    weights: &[half::f16],
    m: usize,
    n: usize,
    k: usize,
) -> crate::error::Result<Vec<f32>> {
    let bridge = get_bridge();

    // Upload weights to GPU for this call (no caching - avoids OOM on 8GB VRAM cards)
    let stream = &bridge.stream;
    let mut w_dev = unsafe { stream.alloc(weights.len()) }
        .map_err(|e| crate::error::RunnerError::Kernel(format!("cudaMalloc W failed: {:?}", e)))?;
    stream.memcpy_htod(weights, &mut w_dev).map_err(|e| {
        crate::error::RunnerError::Kernel(format!("cudaMemcpy H2D W failed: {:?}", e))
    })?;

    bridge.gemm_f16_with_device_weights(x, &w_dev, m, n, k)
}

/// Free function wrapper for GEMM with persistent GPU weight buffer.
/// Weights are uploaded once and reused across forward passes (eliminates per-call H2D transfer).
pub fn gemm_f16_with_persistent_weights(
    x: &[half::f16],
    w_dev: &cudarc::driver::CudaSlice<half::f16>,
    m: usize,
    n: usize,
    k: usize,
) -> crate::error::Result<Vec<f32>> {
    let bridge = get_bridge();
    bridge.gemm_f16_with_device_weights(x, w_dev, m, n, k)
}

/// cuBLASLt-based GEMM with shape-optimized algorithm selection.
/// Uses cublasLtMatmul via cudarc's safe API for optimal kernel dispatch.
/// This is the Week 28 CUTLASS integration path — cuBLASLt uses CUTLASS kernels internally.
pub fn gemm_f16_cublaslt(
    x: &[half::f16],
    w_dev: &cudarc::driver::CudaSlice<half::f16>,
    m: usize,
    n: usize,
    k: usize,
) -> crate::error::Result<Vec<f32>> {
    use cudarc::cublaslt::{result, sys};

    let bridge = get_bridge();

    // Create cublasLt handle per-call (not thread-safe across calls in cudarc's safe API)
    let handle = result::create_handle().map_err(|e| {
        crate::error::RunnerError::Kernel(format!("cublasLt handle creation failed: {}", e))
    })?;

    // Allocate device memory for input and output
    let stream = &bridge.stream;
    let mut x_dev = unsafe { stream.alloc(x.len()) }
        .map_err(|e| crate::error::RunnerError::Kernel(format!("cudaMalloc X failed: {:?}", e)))?;
    let mut y_dev: cudarc::driver::CudaSlice<half::f16> = unsafe { stream.alloc(m * n) }
        .map_err(|e| crate::error::RunnerError::Kernel(format!("cudaMalloc Y failed: {:?}", e)))?;

    // Copy input to device
    stream.memcpy_htod(x, &mut x_dev).map_err(|e| {
        crate::error::RunnerError::Kernel(format!("cudaMemcpy H2D X failed: {:?}", e))
    })?;

    // Create matrix layouts via cudarc's safe API (handles all attributes internally)
    let a_layout = result::create_matrix_layout(
        sys::cudaDataType_t::CUDA_R_16F,
        n as u64,
        k as u64,
        n as i64,
    )
    .map_err(|e| {
        crate::error::RunnerError::Kernel(format!("cublasLtMatrixLayoutCreate A failed: {}", e))
    })?;
    let b_layout = result::create_matrix_layout(
        sys::cudaDataType_t::CUDA_R_16F,
        k as u64,
        m as u64,
        k as i64,
    )
    .map_err(|e| {
        crate::error::RunnerError::Kernel(format!("cublasLtMatrixLayoutCreate B failed: {}", e))
    })?;
    let c_layout = result::create_matrix_layout(
        sys::cudaDataType_t::CUDA_R_16F,
        n as u64,
        m as u64,
        n as i64,
    )
    .map_err(|e| {
        crate::error::RunnerError::Kernel(format!("cublasLtMatrixLayoutCreate C failed: {}", e))
    })?;

    // Create matmul descriptor with F16 compute type
    let matmul_desc = result::create_matmul_desc(
        sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
        sys::cudaDataType_t::CUDA_R_32F,
    )
    .map_err(|e| {
        crate::error::RunnerError::Kernel(format!("cublasLtMatmulDescCreate failed: {}", e))
    })?;

    // Set up preference with 4MB workspace limit
    let pref = result::create_matmul_pref().map_err(|e| {
        crate::error::RunnerError::Kernel(format!("cublasLtMatmulPreferenceCreate failed: {}", e))
    })?;
    let workspace_size: usize = 4 * 1024 * 1024;

    // Get optimal algorithm for this shape via heuristic search (requires unsafe block)
    let algo = unsafe {
        result::get_matmul_algo_heuristic(
            handle,
            matmul_desc,
            a_layout,
            b_layout,
            c_layout,
            c_layout,
            pref,
        )
    }
    .map_err(|e| {
        crate::error::RunnerError::Kernel(format!("cublasLtMatmulAlgoGetHeuristic failed: {}", e))
    })?;

    // Allocate workspace for the chosen algorithm (as u8 slice)
    let mut ws_dev: cudarc::driver::CudaSlice<u8> = unsafe { stream.alloc(workspace_size) }
        .map_err(|e| {
            crate::error::RunnerError::Kernel(format!("cudaMalloc workspace failed: {:?}", e))
        })?;

    // Run cublasLtMatmul with the selected algorithm
    let alpha_f32: f32 = 1.0;
    let beta_f32: f32 = 0.0;
    unsafe {
        let (x_ptr_u64, _sync_x) = x_dev.device_ptr(stream);
        let (w_ptr_u64, _sync_w) = w_dev.device_ptr(stream);
        let (y_ptr_u64, _sync_y) = y_dev.device_ptr_mut(stream);
        let (ws_ptr_u64, _sync_ws) = ws_dev.device_ptr_mut(stream);

        // Convert u64 device pointers to raw pointers for cublasLt API
        let x_ptr: *const half::f16 = (x_ptr_u64 as usize) as *const half::f16;
        let w_ptr: *const half::f16 = (w_ptr_u64 as usize) as *const half::f16;
        let y_ptr: *mut half::f16 = (y_ptr_u64 as usize) as *mut half::f16;
        let ws_ptr: *mut u8 = (ws_ptr_u64 as usize) as *mut u8;

        result::matmul(
            handle,
            matmul_desc,
            (&alpha_f32) as *const _ as *const _,
            x_ptr as *const _,
            w_ptr as *const _,
            b_layout,
            (&beta_f32) as *const _ as *const _,
            a_layout,
            y_ptr as *mut _,
            c_layout,
            y_ptr as *mut _,
            c_layout,
            (&algo.algo) as *const _,
            ws_ptr as *mut _,
            workspace_size,
            stream.cu_stream() as *mut _,
        )
        .map_err(|e| crate::error::RunnerError::Kernel(format!("cublasLtMatmul failed: {}", e)))?;
    }

    // Synchronize
    stream
        .synchronize()
        .map_err(|e| crate::error::RunnerError::Kernel(format!("streamSync failed: {:?}", e)))?;

    // Copy result back to host
    let mut y_host = vec![half::f16::from_f32(0.0); m * n];
    stream.memcpy_dtoh(&y_dev, &mut y_host).map_err(|e| {
        crate::error::RunnerError::Kernel(format!("cudaMemcpy D2H Y failed: {:?}", e))
    })?;

    // Cleanup layouts and descriptors
    unsafe {
        result::destroy_matrix_layout(a_layout).ok();
        result::destroy_matrix_layout(b_layout).ok();
        result::destroy_matrix_layout(c_layout).ok();
        result::destroy_matmul_desc(matmul_desc).ok();
        result::destroy_matmul_pref(pref).ok();
        result::destroy_handle(handle).ok();
    }

    // Free device memory
    drop(x_dev);
    drop(y_dev);
    drop(ws_dev);

    // Convert F16 results to F32
    Ok(y_host.iter().map(|v| v.to_f32()).collect())
}

/// Upload weights to GPU once for persistent caching. Returns the device buffer handle.
pub fn upload_weights_to_gpu(
    weights: &[half::f16],
) -> crate::error::Result<cudarc::driver::CudaSlice<half::f16>> {
    let bridge = get_bridge();

    let stream = &bridge.stream;
    let mut w_dev = unsafe { stream.alloc(weights.len()) }
        .map_err(|e| crate::error::RunnerError::Kernel(format!("cudaMalloc W failed: {:?}", e)))?;
    stream.memcpy_htod(weights, &mut w_dev).map_err(|e| {
        crate::error::RunnerError::Kernel(format!("cudaMemcpy H2D W failed: {:?}", e))
    })?;

    Ok(w_dev)
}

/// Get a reference to the shared CUDA stream for weight uploads.
#[cfg(feature = "cuda")]
pub fn get_stream() -> std::sync::Arc<CudaStream> {
    let bridge = get_bridge();
    bridge.stream.clone()
}

/// Check if CUDA bridge is available.
pub fn cuda_bridge_available() -> bool {
    #[cfg(feature = "cuda")]
    {
        use cudarc::driver::CudaContext;
        CudaContext::new(0).is_ok()
    }
    #[cfg(not(feature = "cuda"))]
    {
        false
    }
}
