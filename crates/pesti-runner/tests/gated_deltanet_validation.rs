//! Validation tests for Gated DeltaNet CUDA implementation.
//!
//! Phase 2: Verify PTX kernel produces correct delta rule updates
//! matching the CPU reference within tolerance (< 1e-5).

#[cfg(feature = "cuda")]
mod tests {
    use cudarc::driver::DevicePtr;
    use pesti_runner::kernel::cuda_bridge::get_bridge;
    use pesti_runner::kernel::gated_deltanet_cuda::{GatedDeltaNetCudaState, GatedDeltaNetKernel};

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
        let mut state_dev = unsafe { stream.alloc(n_elems) }.expect("alloc state");
        let mut alpha_dev = unsafe { stream.alloc(d_state) }.expect("alloc alpha");
        let mut beta_dev = unsafe { stream.alloc(d_state) }.expect("alloc beta");
        let mut k_dev = unsafe { stream.alloc(d_state) }.expect("alloc k");
        let mut v_dev = unsafe { stream.alloc(d_head) }.expect("alloc v");

        // Copy data to device
        stream
            .memcpy_htod(&state_init, &mut state_dev)
            .expect("H2D state");
        stream
            .memcpy_htod(&alpha, &mut alpha_dev)
            .expect("H2D alpha");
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
        stream
            .memcpy_dtoh(&state_dev, &mut gpu_result)
            .expect("D2H state");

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
    /// Validate delta rule state update against CPU reference (multi-head).
    ///
    /// Tests the full multi-head kernel with grid.x = n_heads, matching the
    /// layout used in real Qwen3.8-27B hybrid models.
    #[test]
    fn test_multi_head_delta_rule_matches_cpu_reference() {
        let bridge = get_bridge();
        let kernel = GatedDeltaNetKernel::new(bridge.context(), bridge.stream())
            .expect("Failed to build GatedDeltaNetKernel");

        // Dimensions matching a realistic DeltaNet config (scaled down for speed)
        let n_heads = 4usize;
        let d_state = 8usize;
        let d_head = 8usize;

        let state_size = n_heads * d_state * d_head;
        let gate_size = n_heads * d_state;
        let v_size = n_heads * d_head;

        // Generate deterministic test data
        let mut rng = XorShift::new(123);
        let state_init: Vec<f32> = (0..state_size).map(|_| rng.next_f32()).collect();
        let alpha: Vec<f32> = (0..gate_size).map(|_| 0.9 + rng.next_f32() * 0.1).collect();
        let beta: Vec<f32> = (0..gate_size).map(|_| 0.5 + rng.next_f32() * 0.5).collect();
        let k: Vec<f32> = (0..gate_size).map(|_| rng.next_f32()).collect();
        let v: Vec<f32> = (0..v_size).map(|_| rng.next_f32()).collect();

        // CPU reference: compute expected state for all heads
        let mut expected = vec![0.0f32; state_size];
        for h in 0..n_heads {
            for i in 0..d_state {
                for j in 0..d_head {
                    let s_idx = h * d_state * d_head + i * d_head + j;
                    let g_idx = h * d_state + i;
                    let v_idx = h * d_head + j;
                    expected[s_idx] =
                        alpha[g_idx] * state_init[s_idx] + beta[g_idx] * k[g_idx] * v[v_idx];
                }
            }
        }

        // GPU computation
        let stream = bridge.stream();

        let mut state_dev = unsafe { stream.alloc(state_size) }.expect("alloc state");
        let mut alpha_dev = unsafe { stream.alloc(gate_size) }.expect("alloc alpha");
        let mut beta_dev = unsafe { stream.alloc(gate_size) }.expect("alloc beta");
        let mut k_dev = unsafe { stream.alloc(gate_size) }.expect("alloc k");
        let mut v_dev = unsafe { stream.alloc(v_size) }.expect("alloc v");

        stream
            .memcpy_htod(&state_init, &mut state_dev)
            .expect("H2D state");
        stream
            .memcpy_htod(&alpha, &mut alpha_dev)
            .expect("H2D alpha");
        stream.memcpy_htod(&beta, &mut beta_dev).expect("H2D beta");
        stream.memcpy_htod(&k, &mut k_dev).expect("H2D k");
        stream.memcpy_htod(&v, &mut v_dev).expect("H2D v");

        let (state_ptr, _) = (&state_dev).device_ptr(stream);
        let (alpha_ptr, _) = (&alpha_dev).device_ptr(stream);
        let (beta_ptr, _) = (&beta_dev).device_ptr(stream);
        let (k_ptr, _) = (&k_dev).device_ptr(stream);
        let (v_ptr, _) = (&v_dev).device_ptr(stream);

        kernel
            .launch_multi(
                state_ptr,
                alpha_ptr,
                beta_ptr,
                k_ptr,
                v_ptr,
                d_state as u32,
                d_head as u32,
                n_heads as u32,
            )
            .expect("kernel launch failed");

        stream.synchronize().expect("stream sync failed");

        let mut gpu_result = vec![0.0f32; state_size];
        stream
            .memcpy_dtoh(&state_dev, &mut gpu_result)
            .expect("D2H state");

        // Compare
        let max_diff = expected
            .iter()
            .zip(gpu_result.iter())
            .map(|(e, g)| (e - g).abs())
            .fold(0.0f32, f32::max);

        println!(
            "Multi-head ({}) max element-wise diff: {}",
            n_heads, max_diff
        );

        assert!(
            max_diff < 1e-5,
            "GPU/CPU multi-head mismatch: max diff = {} (tolerance 1e-5)",
            max_diff
        );

        println!(
            "SUCCESS: Multi-head GPU delta rule matches CPU reference (max diff = {})",
            max_diff
        );
    }

    /// Validate multi-step autoregressive decoding with persistent VRAM state.
    ///
    /// This is the key stability test for Phase 2: verifies that
    /// GatedDeltaNetCudaState correctly maintains recurrent state across
    /// multiple decode steps without re-allocation, matching a CPU reference
    /// that applies the same updates sequentially.
    #[test]
    fn test_autoregressive_decode_persistent_state() {
        let bridge = get_bridge();

        // Small dimensions for fast validation
        let n_heads = 2usize;
        let d_state = 4usize;
        let d_head = 4usize;
        let steps = 5usize;

        // Create persistent state manager (zero-initialized)
        let mut state_mgr = GatedDeltaNetCudaState::new(bridge.stream(), n_heads, d_state, d_head)
            .expect("Failed to create GatedDeltaNetCudaState");

        println!(
            "VRAM usage: {} bytes for {} heads × {} state × {} head_dim",
            state_mgr.vram_usage_bytes(),
            n_heads,
            d_state,
            d_head
        );

        // Generate deterministic per-step data and track CPU reference
        let mut rng = XorShift::new(777);
        let gate_size = n_heads * d_state;
        let v_size = n_heads * d_head;
        let state_size = n_heads * d_state * d_head;

        // CPU reference state (starts at zero, same as GPU)
        let mut cpu_state = vec![0.0f32; state_size];

        for step in 0..steps {
            // Generate deterministic per-step parameters
            let alpha: Vec<f32> = (0..gate_size).map(|_| 0.8 + rng.next_f32() * 0.2).collect();
            let beta: Vec<f32> = (0..gate_size).map(|_| 0.3 + rng.next_f32() * 0.7).collect();
            let k: Vec<f32> = (0..gate_size).map(|_| rng.next_f32()).collect();
            let v: Vec<f32> = (0..v_size).map(|_| rng.next_f32()).collect();

            // CPU reference: apply delta rule sequentially
            for h in 0..n_heads {
                for i in 0..d_state {
                    for j in 0..d_head {
                        let s_idx = h * d_state * d_head + i * d_head + j;
                        let g_idx = h * d_state + i;
                        let v_idx = h * d_head + j;
                        cpu_state[s_idx] =
                            alpha[g_idx] * cpu_state[s_idx] + beta[g_idx] * k[g_idx] * v[v_idx];
                    }
                }
            }

            // GPU: decode step (updates persistent state in-place)
            state_mgr
                .decode_step(&alpha, &beta, &k, &v)
                .unwrap_or_else(|e| panic!("decode_step {} failed: {:?}", step, e));

            // Verify after each step
            let gpu_state = state_mgr.read_state().expect("read_state failed");
            let max_diff = cpu_state
                .iter()
                .zip(gpu_state.iter())
                .map(|(c, g)| (c - g).abs())
                .fold(0.0f32, f32::max);

            assert!(
                max_diff < 1e-5 * (step as f32 + 1.0),
                "Step {}: GPU/CPU mismatch after {} steps: max diff = {} (tolerance scaled)",
                step,
                step + 1,
                max_diff
            );

            println!(
                "Step {}: max diff = {:.8e} (accumulated over {} steps)",
                step,
                max_diff,
                step + 1
            );
        }

        // Test state reset
        state_mgr.reset_state().expect("reset_state failed");
        let reset_state = state_mgr
            .read_state()
            .expect("read_state after reset failed");
        let max_abs = reset_state.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
        assert!(
            max_abs < 1e-7,
            "State not zero after reset: max abs = {}",
            max_abs
        );

        println!(
            "SUCCESS: {}-step autoregressive decode with persistent VRAM state (final max diff < tolerance)",
            steps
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
