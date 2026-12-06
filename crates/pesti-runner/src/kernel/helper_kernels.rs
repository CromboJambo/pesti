//! Helper kernels for GPU-resident forward pass.
//!
//! Element-wise operations needed for transformer layer computation:
//! - Vector addition (residual connections)
//! - SwiGLU activation (FFN gating)

use std::sync::Arc;

#[cfg(feature = "cuda")]
use cudarc::driver::safe::{CudaContext, CudaStream};

/// Helper kernels for GPU-resident forward pass.
#[cfg(feature = "cuda")]
#[derive(Clone)]
pub struct HelperKernels {
    context: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    vec_add_module: Arc<crate::cuda_shim::CudaModule>,
    vec_add_fn: crate::cuda_shim::CudaFunction,
    swiglu_module: Arc<crate::cuda_shim::CudaModule>,
    swiglu_fn: crate::cuda_shim::CudaFunction,
}

#[cfg(feature = "cuda")]
impl HelperKernels {
    /// Build helper kernels from PTX sources.
    pub fn new(context: Arc<CudaContext>, stream: Arc<CudaStream>) -> Result<Self, String> {
        // Load vector add kernel
        let vec_add_ptx = include_str!("ptx/vec_add_f16.ptx");
        let vec_add_module = crate::cuda_shim::CudaModule::load_from_ptx(&context, vec_add_ptx)
            .map_err(|e| format!("vec_add PTX load failed: {:?}", e))?;
        let vec_add_fn = vec_add_module
            .load_function("vec_add_f16")
            .map_err(|e| format!("vec_add function lookup failed: {:?}", e))?;

        // Load SwiGLU kernel
        let swiglu_ptx = include_str!("ptx/swiglu_f16.ptx");
        let swiglu_module = crate::cuda_shim::CudaModule::load_from_ptx(&context, swiglu_ptx)
            .map_err(|e| format!("swiglu PTX load failed: {:?}", e))?;
        let swiglu_fn = swiglu_module
            .load_function("swiglu_f16")
            .map_err(|e| format!("swiglu function lookup failed: {:?}", e))?;

        Ok(HelperKernels {
            context,
            stream,
            vec_add_module,
            vec_add_fn,
            swiglu_module,
            swiglu_fn,
        })
    }

    /// Element-wise f16 vector addition: out[i] = a[i] + b[i]
    ///
    /// Used for residual connections in transformer layers.
    pub fn vec_add_f16(&self, out: u64, a: u64, b: u64, n: usize) -> Result<(), String> {
        let mut out_v: u64 = out;
        let mut a_v: u64 = a;
        let mut b_v: u64 = b;
        let mut n_v: u32 = n as u32;

        let mut params = [
            &mut out_v as *mut u64 as *mut std::ffi::c_void,
            &mut a_v as *mut u64 as *mut std::ffi::c_void,
            &mut b_v as *mut u64 as *mut std::ffi::c_void,
            &mut n_v as *mut u32 as *mut std::ffi::c_void,
        ];

        let block_size = 256u32;
        let grid_size = ((n as u32 + block_size - 1) / block_size).max(1);

        unsafe {
            crate::cuda_shim::launch_kernel(
                self.vec_add_fn.cu_function(),
                (grid_size, 1, 1),
                (block_size, 1, 1),
                0u32,
                crate::cuda_shim::cu_stream(&self.stream),
                &mut params,
            )
            .map_err(|e| format!("vec_add launch failed: {:?}", e))?;
        }

        Ok(())
    }

    /// SwiGLU activation: out[i] = silu(gate[i]) * up[i]
    /// where silu(x) = x / (1 + exp(-x))
    ///
    /// Used for FFN gating in transformer layers.
    pub fn swiglu_f16(&self, out: u64, gate: u64, up: u64) -> Result<(), String> {
        let mut out_v: u64 = out;
        let mut gate_v: u64 = gate;
        let mut up_v: u64 = up;

        let mut params = [
            &mut out_v as *mut u64 as *mut std::ffi::c_void,
            &mut gate_v as *mut u64 as *mut std::ffi::c_void,
            &mut up_v as *mut u64 as *mut std::ffi::c_void,
        ];

        // Grid/block sizing determines n_elements = gridDim.x * blockDim.x
        let block_size = 256u32;
        let grid_size = 1u32; // Caller should size appropriately for the actual buffer

        unsafe {
            crate::cuda_shim::launch_kernel(
                self.swiglu_fn.cu_function(),
                (grid_size, 1, 1),
                (block_size, 1, 1),
                0u32,
                crate::cuda_shim::cu_stream(&self.stream),
                &mut params,
            )
            .map_err(|e| format!("swiglu launch failed: {:?}", e))?;
        }

        Ok(())
    }

    /// SwiGLU activation with explicit element count.
    pub fn swiglu_f16_n(&self, out: u64, gate: u64, up: u64, n: usize) -> Result<(), String> {
        let mut out_v: u64 = out;
        let mut gate_v: u64 = gate;
        let mut up_v: u64 = up;

        let mut params = [
            &mut out_v as *mut u64 as *mut std::ffi::c_void,
            &mut gate_v as *mut u64 as *mut std::ffi::c_void,
            &mut up_v as *mut u64 as *mut std::ffi::c_void,
        ];

        let block_size = 256u32;
        let grid_size = ((n as u32 + block_size - 1) / block_size).max(1);

        unsafe {
            crate::cuda_shim::launch_kernel(
                self.swiglu_fn.cu_function(),
                (grid_size, 1, 1),
                (block_size, 1, 1),
                0u32,
                crate::cuda_shim::cu_stream(&self.stream),
                &mut params,
            )
            .map_err(|e| format!("swiglu launch failed: {:?}", e))?;
        }

        Ok(())
    }
}
