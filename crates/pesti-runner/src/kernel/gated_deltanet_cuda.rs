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

use crate::cuda_shim::launch_kernel;
use cudarc::driver::result::DriverError;
use cudarc::driver::sys;
use cudarc::driver::{
    DevicePtr,
    safe::{CudaContext, CudaStream},
};
use std::sync::Arc;

/// Gated DeltaNet CUDA kernel wrapper.
pub struct GatedDeltaNetKernel {
    // Lifetime anchor, never read back: CudaFunction does not own its module
    // (`_module` is a ZST); dropping this would unload the CUDA module under
    // live function handles.
    #[allow(dead_code)]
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

/// Persistent VRAM state manager for Gated DeltaNet autoregressive decoding.
///
/// Allocates the recurrent state buffer on GPU once and updates it in-place
/// across decode steps. This is the "VRAM state management" deliverable from
/// Phase 2 of the integration spec.
///
/// Memory layout (all f32, row-major, head-outermost):
///   - state: [n_heads × d_state × d_head] — persistent, updated in-place
///   - alpha/beta/k: [n_heads × d_state] — per-step temporary
///   - v: [n_heads × d_head] — per-step temporary
pub struct GatedDeltaNetCudaState {
    kernel: GatedDeltaNetKernel,
    stream: Arc<CudaStream>,

    /// Persistent recurrent state on GPU: [n_heads × d_state × d_head] f32.
    state_dev: cudarc::driver::CudaSlice<f32>,

    /// Per-step temporary buffers (reused across decode steps).
    alpha_dev: cudarc::driver::CudaSlice<f32>,
    beta_dev: cudarc::driver::CudaSlice<f32>,
    k_dev: cudarc::driver::CudaSlice<f32>,
    v_dev: cudarc::driver::CudaSlice<f32>,

    /// Configuration.
    pub n_heads: usize,
    pub d_state: usize,
    pub d_head: usize,
}

impl GatedDeltaNetCudaState {
    /// Create a new persistent state manager with zero-initialized state.
    ///
    /// # Arguments
    /// * `stream` — CUDA stream for kernel launches and memory operations
    /// * `n_heads` — Number of heads (qk heads in GDN terminology)
    /// * `d_state` — State dimension (key/query space size)
    /// * `d_head`  — Head dimension (value space size)
    pub fn new(
        stream: &Arc<CudaStream>,
        n_heads: usize,
        d_state: usize,
        d_head: usize,
    ) -> Result<Self, DriverError> {
        // Get context from the stream's parent (needed for kernel module loading)
        let ctx = super::cuda_bridge::get_bridge().context().clone();
        let kernel = GatedDeltaNetKernel::new(&ctx, stream)?;

        let state_size = n_heads * d_state * d_head;
        let gate_size = n_heads * d_state;
        let v_size = n_heads * d_head;

        // Allocate persistent buffers on GPU (zero-initialized)
        let zeros_state = vec![0.0f32; state_size];
        let zeros_gate = vec![0.0f32; gate_size];
        let zeros_v = vec![0.0f32; v_size];

        let mut state_dev = unsafe { stream.alloc(state_size) }
            .map_err(|_| DriverError(sys::CUresult::CUDA_ERROR_INVALID_VALUE))?;
        let mut alpha_dev = unsafe { stream.alloc(gate_size) }
            .map_err(|_| DriverError(sys::CUresult::CUDA_ERROR_INVALID_VALUE))?;
        let mut beta_dev = unsafe { stream.alloc(gate_size) }
            .map_err(|_| DriverError(sys::CUresult::CUDA_ERROR_INVALID_VALUE))?;
        let mut k_dev = unsafe { stream.alloc(gate_size) }
            .map_err(|_| DriverError(sys::CUresult::CUDA_ERROR_INVALID_VALUE))?;
        let mut v_dev = unsafe { stream.alloc(v_size) }
            .map_err(|_| DriverError(sys::CUresult::CUDA_ERROR_INVALID_VALUE))?;

        // Zero-initialize all buffers
        stream
            .memcpy_htod(&zeros_state, &mut state_dev)
            .map_err(|_| DriverError(sys::CUresult::CUDA_ERROR_INVALID_VALUE))?;
        stream
            .memcpy_htod(&zeros_gate, &mut alpha_dev)
            .map_err(|_| DriverError(sys::CUresult::CUDA_ERROR_INVALID_VALUE))?;
        stream
            .memcpy_htod(&zeros_gate, &mut beta_dev)
            .map_err(|_| DriverError(sys::CUresult::CUDA_ERROR_INVALID_VALUE))?;
        stream
            .memcpy_htod(&zeros_gate, &mut k_dev)
            .map_err(|_| DriverError(sys::CUresult::CUDA_ERROR_INVALID_VALUE))?;
        stream
            .memcpy_htod(&zeros_v, &mut v_dev)
            .map_err(|_| DriverError(sys::CUresult::CUDA_ERROR_INVALID_VALUE))?;
        stream
            .synchronize()
            .map_err(|_| DriverError(sys::CUresult::CUDA_ERROR_INVALID_VALUE))?;

        Ok(Self {
            kernel,
            stream: stream.clone(),
            state_dev,
            alpha_dev,
            beta_dev,
            k_dev,
            v_dev,
            n_heads,
            d_state,
            d_head,
        })
    }

    /// Perform one decode step: update recurrent state in-place.
    ///
    /// Uploads per-step parameters (alpha, beta, k, v) to GPU and launches
    /// the multi-head delta rule kernel. The persistent state buffer is
    /// updated in-place on GPU.
    ///
    /// # Arguments
    /// * `alpha` — Decay gates [n_heads × d_state] (host memory)
    /// * `beta`  — Write gates [n_heads × d_state] (host memory)
    /// * `k`     — Normalized keys [n_heads × d_state] (host memory)
    /// * `v`     — Values [n_heads × d_head] (host memory)
    pub fn decode_step(
        &mut self,
        alpha: &[f32],
        beta: &[f32],
        k: &[f32],
        v: &[f32],
    ) -> Result<(), DriverError> {
        let gate_size = self.n_heads * self.d_state;
        let v_size = self.n_heads * self.d_head;

        assert_eq!(alpha.len(), gate_size, "alpha size mismatch");
        assert_eq!(beta.len(), gate_size, "beta size mismatch");
        assert_eq!(k.len(), gate_size, "k size mismatch");
        assert_eq!(v.len(), v_size, "v size mismatch");

        // Upload per-step parameters to persistent temporary buffers
        self.stream
            .memcpy_htod(alpha, &mut self.alpha_dev)
            .map_err(|_| DriverError(sys::CUresult::CUDA_ERROR_INVALID_VALUE))?;
        self.stream
            .memcpy_htod(beta, &mut self.beta_dev)
            .map_err(|_| DriverError(sys::CUresult::CUDA_ERROR_INVALID_VALUE))?;
        self.stream
            .memcpy_htod(k, &mut self.k_dev)
            .map_err(|_| DriverError(sys::CUresult::CUDA_ERROR_INVALID_VALUE))?;
        self.stream
            .memcpy_htod(v, &mut self.v_dev)
            .map_err(|_| DriverError(sys::CUresult::CUDA_ERROR_INVALID_VALUE))?;

        // Get device pointers
        let (state_ptr, _) = (&self.state_dev).device_ptr(&self.stream);
        let (alpha_ptr, _) = (&self.alpha_dev).device_ptr(&self.stream);
        let (beta_ptr, _) = (&self.beta_dev).device_ptr(&self.stream);
        let (k_ptr, _) = (&self.k_dev).device_ptr(&self.stream);
        let (v_ptr, _) = (&self.v_dev).device_ptr(&self.stream);

        // Launch multi-head kernel (updates state in-place on GPU)
        self.kernel.launch_multi(
            state_ptr as u64,
            alpha_ptr as u64,
            beta_ptr as u64,
            k_ptr as u64,
            v_ptr as u64,
            self.d_state as u32,
            self.d_head as u32,
            self.n_heads as u32,
        )?;

        // Sync to ensure update completes before next step
        self.stream
            .synchronize()
            .map_err(|_| DriverError(sys::CUresult::CUDA_ERROR_INVALID_VALUE))?;
        Ok(())
    }

    /// Reset the recurrent state to zero (e.g., between generations).
    pub fn reset_state(&mut self) -> Result<(), DriverError> {
        let zeros = vec![0.0f32; self.n_heads * self.d_state * self.d_head];
        self.stream
            .memcpy_htod(&zeros, &mut self.state_dev)
            .map_err(|_| DriverError(sys::CUresult::CUDA_ERROR_INVALID_VALUE))?;
        self.stream
            .synchronize()
            .map_err(|_| DriverError(sys::CUresult::CUDA_ERROR_INVALID_VALUE))?;
        Ok(())
    }

    /// Read the current state back to host memory (for validation/debugging).
    pub fn read_state(&self) -> Result<Vec<f32>, DriverError> {
        let size = self.n_heads * self.d_state * self.d_head;
        let mut result = vec![0.0f32; size];
        self.stream
            .memcpy_dtoh(&self.state_dev, &mut result)
            .map_err(|_| DriverError(sys::CUresult::CUDA_ERROR_INVALID_VALUE))?;
        self.stream
            .synchronize()
            .map_err(|_| DriverError(sys::CUresult::CUDA_ERROR_INVALID_VALUE))?;
        Ok(result)
    }

    /// Get the total VRAM usage in bytes for this state manager.
    pub fn vram_usage_bytes(&self) -> usize {
        let f32_size = std::mem::size_of::<f32>();
        (self.n_heads * self.d_state * self.d_head
            + 2 * self.n_heads * self.d_state
            + self.n_heads * self.d_head)
            * f32_size
    }
}
