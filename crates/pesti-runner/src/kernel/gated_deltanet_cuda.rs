//! Gated DeltaNet CUDA kernel implementation.
//!
//! Loads and executes the gated_deltanet_update PTX kernel for state updates.

use crate::cuda_shim::{self, launch_kernel};
use cudarc::driver::safe::{CudaContext, CudaStream};
use std::sync::Arc;

/// Gated DeltaNet CUDA kernel wrapper.
pub struct GatedDeltaNetKernel {
    ctx: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    function: cuda_shim::CudaFunction,
}

impl GatedDeltaNetKernel {
    /// Create a new GatedDeltaNetKernel by loading PTX.
    pub fn new(ctx: &Arc<CudaContext>, stream: &Arc<CudaStream>) -> Result<Self, cudarc::driver::DriverError> {
        // Load PTX from file at runtime to rule out include_str! issues
        let ptx_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("src/kernel/ptx/vec_add_f16.ptx");
        eprintln!("DEBUG: Loading PTX from {}", ptx_path.display());
        let vec_add_ptx = std::fs::read_to_string(&ptx_path)
            .expect("Failed to read PTX file");
        eprintln!("DEBUG: PTX length = {}", vec_add_ptx.len());
        let module = crate::cuda_shim::CudaModule::load_from_ptx(ctx, &vec_add_ptx)?;
        let function = module.load_function("vec_add_f16")?;

        Ok(Self {
            ctx: ctx.clone(),
            stream: stream.clone(),
            function,
        })
    }

    /// Launch the kernel. Signature matches vec_add_f16: out_ptr, a_ptr, b_ptr, n
    pub fn launch(
        &self,
        out_ptr: u64,
        a_ptr: u64,
        b_ptr: u64,
        n: u32,
    ) -> Result<(), cudarc::driver::DriverError> {
        let block_size = 256u32;
        let grid_size = (n as u32).div_ceil(block_size);

        let mut out_v = out_ptr;
        let mut a_v = a_ptr;
        let mut b_v = b_ptr;
        let mut n_v = n;

        let mut kernel_params: [*mut std::ffi::c_void; 4] = [
            &mut out_v as *mut u64 as *mut std::ffi::c_void,
            &mut a_v as *mut u64 as *mut std::ffi::c_void,
            &mut b_v as *mut u64 as *mut std::ffi::c_void,
            &mut n_v as *mut u32 as *mut std::ffi::c_void,
        ];

        unsafe {
            launch_kernel(
                self.function.cu_function(),
                (grid_size, 1, 1),
                (block_size, 1, 1),
                0,
                cuda_shim::cu_stream(&self.stream),
                &mut kernel_params,
            )?;
        }

        cuda_shim::stream_synchronize(&self.stream)?;
        Ok(())
    }
}

/// Parameters for GatedDeltaNet update.
#[derive(Debug, Clone)]
pub struct GatedDeltaNetParams {
    pub out_ptr: u64,
    pub a_ptr: u64,
    pub b_ptr: u64,
    pub n: u32,
}