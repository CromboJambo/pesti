//! Gated DeltaNet CUDA kernel implementation.
//!
//! Implements the recurrent state update for Gated DeltaNet layers using PTX,
//! following Phase 2 of the integration spec (specs/GATED-DELTANET-INTEGRATION-SPEC.md).
//!
//! ## Kernel Design
//!
//! Each head h has a recurrent state matrix S[h] of shape [d_state × d_head].
//! The delta rule update for each element is:
//!
//!     S[h][i][j] = alpha[h][i] * S[h][i][j] + beta[h][i] * k[h][i] * v[h][j]
//!
//! where:
//!   - h ∈ [0, n_heads): head index
//!   - i ∈ [0, d_state): state dimension index (row)
//!   - j ∈ [0, d_head):  head dimension index (column)
//!
//! Thread mapping: one thread per state element per head.
//!   - blockIdx.x = h (head index)
//!   - threadIdx.y = i (state dim)
//!   - threadIdx.x = j (head dim)
//!
//! Memory layout (all row-major, flattened):
//!   - state: [n_heads × d_state × d_head]
//!   - alpha/beta/k: [n_heads × d_state]
//!   - v: [n_heads × d_head]

use crate::cuda_shim::{self, launch_kernel};
use cudarc::driver::result::DriverError;
use cudarc::driver::sys;
use cudarc::driver::safe::{CudaContext, CudaStream};
use std::sync::Arc;

/// Gated DeltaNet CUDA kernel wrapper.
pub struct GatedDeltaNetKernel {
    module: Arc<crate::cuda_shim::CudaModule>,
    function: crate::cuda_shim::CudaFunction,
}

impl GatedDeltaNetKernel {
    /// Create a new GatedDeltaNetKernel by loading PTX or CUBIN.
    pub fn new(ctx: &Arc<CudaContext>, _stream: &Arc<CudaStream>) -> Result<Self, DriverError> {
        let ptx_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("src/kernel/ptx/gated_deltanet_update.ptx");

        // Try CUBIN first (pre-compiled), fall back to PTX JIT
        let cubin_path = ptx_path.with_extension("cubin");
        let module = if cubin_path.exists() {
            crate::cuda_shim::CudaModule::load_from_cubin(ctx, &cubin_path)?
        } else {
            let ptx = std::fs::read_to_string(&ptx_path)
                .map_err(|_| DriverError(sys::CUresult::CUDA_ERROR_INVALID_VALUE))?;
            crate::cuda_shim::CudaModule::load_from_ptx(ctx, &ptx)?
        };

        let function = module.load_function("gated_deltanet_update")?;

        Ok(Self { module, function })
    }

    /// Launch the delta rule state update kernel for all heads.
    ///
    /// # Arguments
    /// * `state` - Device pointer to recurrent state [n_heads × d_state × d_head] (in-place)
    /// * `alpha` - Device pointer to decay gates [n_heads × d_state]
    /// * `beta`  - Device pointer to write gates [n_heads × d_state]
    /// * `k`     - Device pointer to normalized keys [n_heads × d_state]
    /// * `v`     - Device pointer to values [n_heads × d_head]
    /// * `d_state` - State dimension size
    /// * `d_head`  - Head dimension size
    pub fn launch(
        &self,
        state: u64,
        alpha: u64,
        beta: u64,
        k: u64,
        v: u64,
        d_state: u32,
        d_head: u32,
    ) -> Result<(), DriverError> {
        // One block per head; one thread per state element within a head.
        let n_heads = 1u32; // Derived from grid below; actual count set by caller via grid
        let block_dims = (d_head, d_state, 1u32);

        // Build parameter array (pointers to values passed by value)
        let mut state_v: u64 = state;
        let mut alpha_v: u64 = alpha;
        let mut beta_v: u64 = beta;
        let mut k_v: u64 = k;
        let mut v_v: u64 = v;
        let mut d_state_v: u32 = d_state;
        let mut d_head_v: u32 = d_head;

        let mut params: [*mut std::ffi::c_void; 7] = [
            &mut state_v as *mut u64 as *mut std::ffi::c_void,
            &mut alpha_v as *mut u64 as *mut std::ffi::c_void,
            &mut beta_v as *mut u64 as *mut std::ffi::c_void,
            &mut k_v as *mut u64 as *mut std::ffi::c_void,
            &mut v_v as *mut u64 as *mut std::ffi::c_void,
            &mut d_state_v as *mut u32 as *mut std::ffi::c_void,
            &mut d_head_v as *mut u32 as *mut std::ffi::c_void,
        ];

        // Grid: one block per head. Caller determines n_heads from data layout.
        // For now we launch with grid.x = 1 (single head) and the caller can
        // extend by relaunching or we add an n_heads parameter later.
        let grid_dims = (n_heads, 1u32, 1u32);

        unsafe {
            launch_kernel(
                self.function.cu_function(),
                grid_dims,
                block_dims,
                0,
                std::ptr::null_mut(), // legacy default stream; caller should sync
                &mut params,
            )
        }
    }

    /// Launch the delta rule state update kernel for all heads (explicit count).
    ///
    /// Same as `launch` but accepts an explicit `n_heads` to set grid.x.
    pub fn launch_multi(
        &self,
        state: u64,
        alpha: u64,
        beta: u64,
        k: u64,
        v: u64,
        d_state: u32,
        d_head: u32,
        n_heads: u32,
    ) -> Result<(), DriverError> {
        let block_dims = (d_head, d_state, 1u32);
        let grid_dims = (n_heads, 1u32, 1u32);

        let mut state_v: u64 = state;
        let mut alpha_v: u64 = alpha;
        let mut beta_v: u64 = beta;
        let mut k_v: u64 = k;
        let mut v_v: u64 = v;
        let mut d_state_v: u32 = d_state;
        let mut d_head_v: u32 = d_head;

        let mut params: [*mut std::ffi::c_void; 7] = [
            &mut state_v as *mut u64 as *mut std::ffi::c_void,
            &mut alpha_v as *mut u64 as *mut std::ffi::c_void,
            &mut beta_v as *mut u64 as *mut std::ffi::c_void,
            &mut k_v as *mut u64 as *mut std::ffi::c_void,
            &mut v_v as *mut u64 as *mut std::ffi::c_void,
            &mut d_state_v as *mut u32 as *mut std::ffi::c_void,
            &mut d_head_v as *mut u32 as *mut std::ffi::c_void,
        ];

        unsafe {
            launch_kernel(
                self.function.cu_function(),
                grid_dims,
                block_dims,
                0,
                std::ptr::null_mut(), // legacy default stream; caller should sync
                &mut params,
            )
        }
    }
}

impl Drop for GatedDeltaNetKernel {
    fn drop(&mut self) {
        // Module is dropped automatically (Arc), which unloads it.
    }
}
