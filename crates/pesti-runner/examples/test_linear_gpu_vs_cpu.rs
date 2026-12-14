//! Compare GpuLinearLayer vs CpuLinearLayer outputs for the same input.
//! This isolates whether the GPU GEMM path produces correct results.

use pesti_runner::kernel::linear::{LinearLayer, new_linear_layer};

fn main() {
    // Create a simple test: 4 inputs -> 3 outputs
    let in_features = 4;
    let out_features = 3;
    let batch_size = 2;

    // Random-ish weights (deterministic for reproducibility)
    let mut weight = Vec::with_capacity(out_features * in_features);
    for i in 0..(out_features * in_features) {
        weight.push((i as f32) * 0.1 - 0.5);
    }

    // Random-ish input
    let mut x = Vec::with_capacity(batch_size * in_features);
    for i in 0..(batch_size * in_features) {
        x.push((i as f32) * 0.2 - 0.4);
    }

    let bias: Option<Vec<f32>> = Some(vec![0.1, 0.2, 0.3]);

    // CPU layer
    let cpu_layer = new_linear_layer(weight.clone(), bias.clone(), in_features, out_features);
    let cpu_result = cpu_layer
        .forward(&x, batch_size)
        .expect("CPU forward failed");

    println!("CPU result: {:?}", cpu_result);

    // GPU layer (if CUDA available)
    #[cfg(feature = "cuda")]
    {
        if pesti_runner::cuda_runtime::is_available() {
            let gpu_layer =
                new_linear_layer(weight.clone(), bias.clone(), in_features, out_features);
            match gpu_layer.forward(&x, batch_size) {
                Ok(gpu_result) => {
                    println!("GPU result: {:?}", gpu_result);

                    // Compare
                    let max_diff = cpu_result
                        .iter()
                        .zip(gpu_result.iter())
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    println!("Max diff: {}", max_diff);

                    if max_diff > 1.0 {
                        println!("ERROR: GPU and CPU results differ significantly!");
                        for (i, (c, g)) in cpu_result.iter().zip(gpu_result.iter()).enumerate() {
                            println!(
                                "  [{}] CPU={:.6} GPU={:.6} diff={:.6}",
                                i,
                                c,
                                g,
                                (c - g).abs()
                            );
                        }
                    } else if max_diff > 0.01 {
                        println!("WARNING: Small numerical differences (expected with F16)");
                    } else {
                        println!("OK: Results match within F16 precision");
                    }
                }
                Err(e) => eprintln!("GPU forward failed: {}", e),
            }
        } else {
            println!("CUDA not available, skipping GPU test");
        }
    }
}
