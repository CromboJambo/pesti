//! Validation tests for Gated DeltaNet CUDA implementation.
//!
//! Phase 2: Verify PTX kernel produces correct delta rule updates
//! matching the CPU reference within tolerance (< 1e-5).

#[cfg(feature = "cuda")]
mod tests {
    use cudarc::driver::DevicePtr;
    use pesti_runner::kernel::cuda_bridge::get_bridge;
    use pesti_runner::kernel::gated_deltanet_cuda::GatedDeltaNetKernel;

    /// Simple deterministic PRNG for reproducible test data (xorshift32).
    struct XorShift(u32);
    impl XorShift {
        fn new(seed: u32) -> Self {
            Self(seed)
        }
        fn next_f32(&mut self) -> f32 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            self.0 = x;
            ((x as f32) / (u32::MAX as f32)) * 2.0 - 1.0
        }
    }

    /// CPU reference: compute expected state after one delta rule update step.
    fn cpu_delta_rule_update(
        state: &[f32],
        alpha: &[f32],
        beta: &[f32],
        k: &[f32],
        v: &[f32],
        d_state: usize,
        d_head: usize,
    ) -> Vec<f32> {
        let mut new_state = vec![0.0f32; d_state * d_head];
        for i in 0..d_state {
            for j in 0..d_head {
                let idx = i * d_head + j;
                new_state[idx] = alpha[i] * state[idx] + beta[i] * k[i] * v[j];
            }
        }
        new_state
    }

    /// Test that the GatedDeltaNet PTX kernel loads successfully on GPU.
    #[test]
    fn test_ptx_loads_on_gpu() {
        let bridge = get_bridge();
        let kernel = GatedDeltaNetKernel::new(bridge.context(), bridge.stream())
            .expect("Failed to build GatedDeltaNetKernel (PTX load failed)");
        println!("SUCCESS: GatedDeltaNet PTX kernel loaded on GPU!");
        drop(kernel);
    }

    /// Validate delta rule state update against CPU reference.
    ///
    /// This is the critical correctness test: runs the same computation on
    /// CPU and GPU, then compares element-wise with < 1e-5 tolerance.
    #[test]
    fn test_delta_rule_matches_cpu_reference() {
        let bridge = get_bridge();
        let kernel = GatedDeltaNetKernel::new(bridge.context(), bridge.stream())
            .expect("Failed to build GatedDeltaNetKernel");

        // Small dimensions for fast validation
        let d_state = 8usize;
        let d_head = 8usize;
        let n_elems = d_state * d_head;

        // Generate deterministic test data
        let mut rng = XorShift::new(42);
        let state_init: Vec<f32> = (0..n_elems).map(|_| rng.next_f32()).collect();
        let alpha: Vec<f32> = (0..d_state).map(|_| 0.9 + rng.next_f32() * 0.1).collect();
        let beta: Vec<f32> = (0..d_state).map(|_| 0.5 + rng.next_f32() * 0.5).collect();
        let k: Vec<f32> = (0..d_state).map(|_| rng.next_f32()).collect();
        let v: Vec<f32> = (0..d_head).map(|_| rng.next_f32()).collect();

        // CPU reference computation
        let expected = cpu_delta_rule_update(&state_init, &alpha, &beta, &k, &v, d_state, d_head);

        // GPU computation using stream alloc/memcpy API
        let stream = bridge.stream();

        // Allocate device memory and upload data
        let mut state_dev = unsafe { stream.alloc(n_elems) }
            .expect("alloc state");
        let mut alpha_dev = unsafe { stream.alloc(d_state) }
            .expect("alloc alpha");
        let mut beta_dev = unsafe { stream.alloc(d_state) }
            .expect("alloc beta");
        let mut k_dev = unsafe { stream.alloc(d_state) }
            .expect("alloc k");
        let mut v_dev = unsafe { stream.alloc(d_head) }
            .expect("alloc v");

        // Copy data to device
        stream.memcpy_htod(&state_init, &mut state_dev).expect("H2D state");
        stream.memcpy_htod(&alpha, &mut alpha_dev).expect("H2D alpha");
        stream.memcpy_htod(&beta, &mut beta_dev).expect("H2D beta");
        stream.memcpy_htod(&k, &mut k_dev).expect("H2D k");
        stream.memcpy_htod(&v, &mut v_dev).expect("H2D v");

        // Launch kernel (in-place update on state)
        let (state_ptr, _) = (&state_dev).device_ptr(stream);
        let (alpha_ptr, _) = (&alpha_dev).device_ptr(stream);
        let (beta_ptr, _) = (&beta_dev).device_ptr(stream);
        let (k_ptr, _) = (&k_dev).device_ptr(stream);
        let (v_ptr, _) = (&v_dev).device_ptr(stream);

        kernel
            .launch(
                state_ptr,
                alpha_ptr,
                beta_ptr,
                k_ptr,
                v_ptr,
                d_state as u32,
                d_head as u32,
            )
            .expect("kernel launch failed");

        // Sync and copy result back
        stream.synchronize().expect("stream sync failed");

        let mut gpu_result = vec![0.0f32; n_elems];
        stream.memcpy_dtoh(&state_dev, &mut gpu_result).expect("D2H state");

        // Compare
        let max_diff = expected
            .iter()
            .zip(gpu_result.iter())
            .map(|(e, g)| (e - g).abs())
            .fold(0.0f32, f32::max);

        println!("Max element-wise diff (GPU vs CPU): {}", max_diff);
        assert!(
            max_diff < 1e-5,
            "GPU/CPU mismatch: max diff = {} (tolerance 1e-5)",
            max_diff
        );

        // Cleanup (drop releases CudaSlice)
        drop(state_dev);
        drop(alpha_dev);
        drop(beta_dev);
        drop(k_dev);
        drop(v_dev);

        println!(
            "SUCCESS: GPU delta rule matches CPU reference (max diff = {})",
            max_diff
        );
    }
}

#[cfg(not(feature = "cuda"))]
mod tests {
    #[test]
    fn skip_no_cuda() {
        eprintln!("Skipping GDN validation: cuda feature not enabled");
    }
}
