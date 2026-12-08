//! Validation tests for Gated DeltaNet CUDA implementation.
//!
//! Phase 2: Verify PTX kernel loads correctly on GPU.

use pesti_runner::kernel::gated_deltanet_cuda::GatedDeltaNetKernel;
use pesti_runner::kernel::cuda_bridge::get_bridge;

mod tests {
    use super::*;

    /// Test that the GatedDeltaNet PTX kernel loads successfully on GPU.
    #[test]
    fn test_ptx_loads_on_gpu() {
        // Use the shared CUDA bridge (same as all other GPU code in pesti-runner)
        let bridge = get_bridge();
        
        // This is the critical test — does PTX load without INVALID_PTX?
        let kernel = GatedDeltaNetKernel::new(bridge.context(), bridge.stream())
            .expect("Failed to build GatedDeltaNetKernel (PTX load failed)");

        println!("SUCCESS: GatedDeltaNet PTX kernel loaded on GPU!");
        drop(kernel);
    }
}
