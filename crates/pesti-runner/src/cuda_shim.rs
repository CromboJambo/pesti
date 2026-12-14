//! CUDA shim: provides types that mirror cuda-oxide's API but backed by cudarc.
//!
//! This enables a mechanical migration from cuda-oxide (nightly-only) to cudarc (stable-compatible).
//! The shim provides a PTX loading path using `cuModuleLoadData` and kernel launch via `cuLaunchKernel`.

use cudarc::driver::result::{self, DriverError};
use cudarc::driver::safe::{CudaContext, CudaStream};
use cudarc::driver::sys;
use std::sync::Arc;

/// Thin wrapper around a loaded CUDA module (PTX/cubin).
#[derive(Debug)]
pub struct CudaModule {
    pub(crate) cu_module: sys::CUmodule,
    pub(crate) ctx: Arc<CudaContext>,
}

unsafe impl Send for CudaModule {}
unsafe impl Sync for CudaModule {}

impl Drop for CudaModule {
    fn drop(&mut self) {
        self.ctx.record_err(self.ctx.bind_to_thread());
        self.ctx
            .record_err(unsafe { result::module::unload(self.cu_module) });
    }
}

impl CudaModule {
    /// Load a module from a PTX source string.
    pub fn load_from_ptx(ctx: &Arc<CudaContext>, ptx: &str) -> Result<Arc<Self>, DriverError> {
        ctx.bind_to_thread()?;
        let cstring = std::ffi::CString::new(ptx)
            .map_err(|_| DriverError(sys::CUresult::CUDA_ERROR_INVALID_VALUE))?;

        eprintln!("cuda_shim: Loading PTX module ({} bytes)", ptx.len());
        let cu_module =
            match unsafe { result::module::load_data(cstring.as_ptr() as *const std::ffi::c_void) }
            {
                Ok(m) => {
                    eprintln!("cuda_shim: PTX module loaded successfully");
                    m
                }
                Err(e) => {
                    eprintln!("cuda_shim: PTX load FAILED: {:?}", e);
                    return Err(e);
                }
            };

        Ok(Arc::new(Self {
            cu_module,
            ctx: ctx.clone(),
        }))
    }

    /// Load a module from a pre-compiled CUBIN file path.
    pub fn load_from_cubin(
        ctx: &Arc<CudaContext>,
        cubin_path: &std::path::Path,
    ) -> Result<Arc<Self>, DriverError> {
        ctx.bind_to_thread()?;
        let path_str = cubin_path.to_string_lossy().to_string();
        let cstring = std::ffi::CString::new(path_str.as_bytes())
            .map_err(|_| DriverError(sys::CUresult::CUDA_ERROR_INVALID_VALUE))?;

        eprintln!(
            "cuda_shim: Loading CUBIN module from {}",
            cubin_path.display()
        );
        let cu_module = match unsafe { result::module::load(cstring) } {
            Ok(m) => {
                eprintln!("cuda_shim: CUBIN module loaded successfully");
                m
            }
            Err(e) => {
                eprintln!("cuda_shim: CUBIN load FAILED: {:?}", e);
                return Err(e);
            }
        };

        Ok(Arc::new(Self {
            cu_module,
            ctx: ctx.clone(),
        }))
    }

    /// Load a kernel function from this module.
    pub fn load_function(&self, name: &str) -> Result<CudaFunction, DriverError> {
        let cname = std::ffi::CString::new(name).unwrap();
        let cu_function = unsafe { result::module::get_function(self.cu_module, cname) }?;
        Ok(CudaFunction {
            cu_function,
            _module: (),
        })
    }
}

/// Thin wrapper around a CUDA function handle.
#[derive(Debug, Clone)]
pub struct CudaFunction {
    pub(crate) cu_function: sys::CUfunction,
    #[allow(dead_code)]
    pub(crate) _module: (),
}

unsafe impl Send for CudaFunction {}
unsafe impl Sync for CudaFunction {}

impl CudaFunction {
    /// Get the raw CUfunction handle.
    pub fn cu_function(&self) -> sys::CUfunction {
        self.cu_function
    }
}

/// Launch a CUDA kernel (mirrors cuda-oxide's launch_kernel).
pub unsafe fn launch_kernel(
    function: sys::CUfunction,
    grid_dims: (u32, u32, u32),
    block_dims: (u32, u32, u32),
    shared_mem: u32,
    stream: sys::CUstream,
    params: &mut [*mut std::ffi::c_void],
) -> Result<(), DriverError> {
    unsafe { result::launch_kernel(function, grid_dims, block_dims, shared_mem, stream, params) }
}

/// Get the raw CUstream from a CudaStream.
pub fn cu_stream(stream: &Arc<CudaStream>) -> sys::CUstream {
    stream.cu_stream()
}

/// Synchronize a CUDA stream (block until all queued work completes).
pub fn stream_synchronize(stream: &Arc<CudaStream>) -> Result<(), DriverError> {
    stream.synchronize()
}

/// Synchronize the whole CUDA context (block until ALL streams' work completes).
///
/// Use this when ordering against work on the legacy default stream is
/// required — e.g. a synchronous `cuMemsetD8_v2` (which runs on the default
/// stream) must complete before a kernel on a non-blocking stream reads the
/// memset region. `stream_synchronize` on the kernel stream cannot order
/// against the default stream; only a context-wide wait can.
pub fn context_synchronize() -> Result<(), DriverError> {
    unsafe { cudarc::driver::sys::cuCtxSynchronize().result() }
}
