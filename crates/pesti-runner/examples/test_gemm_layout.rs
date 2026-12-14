//! Test cuBLAS GEMM layout correctness.

use half::f16;
use std::error::Error;

fn main() -> Result<(), Box<dyn Error>> {
    // Small test: 2x3 @ 3x4 = 2x4
    let m = 2; // batch_size (rows of X)
    let k = 3; // in_features
    let n = 4; // out_features

    // X is [m, k] row-major: [[1,2,3],[4,5,6]]
    let x_f32 = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];

    // W is [n, k] row-major (out_features x in_features):
    // [[1,0,0],[0,1,0],[0,0,1],[1,1,1]]
    let w_f32 = vec![
        1.0, 0.0, 0.0, // output 0: [1,0,0]
        0.0, 1.0, 0.0, // output 1: [0,1,0]
        0.0, 0.0, 1.0, // output 2: [0,0,1]
        1.0, 1.0, 1.0, // output 3: [1,1,1]
    ];

    // Expected: X @ W^T = [[1*1+2*0+3*0, 1*0+2*1+3*0, 1*0+2*0+3*1, 1*1+2*1+3*1],
    //                      [4*1+5*0+6*0, 4*0+5*1+6*0, 4*0+5*0+6*1, 4*1+5*1+6*1]]
    //                  = [[1, 2, 3, 6], [4, 5, 6, 15]]
    let expected = vec![1.0, 2.0, 3.0, 6.0, 4.0, 5.0, 6.0, 15.0];

    // Convert to f16
    let x_f16: Vec<f16> = x_f32.iter().map(|v| f16::from_f32(*v)).collect();
    let w_f16: Vec<f16> = w_f32.iter().map(|v| f16::from_f32(*v)).collect();

    // GPU GEMM via cuda_bridge
    use pesti_runner::kernel::cuda_bridge::{
        gemm_f16_with_persistent_weights, upload_weights_to_gpu,
    };
    let w_dev = upload_weights_to_gpu(&w_f16)?;
    let result = gemm_f16_with_persistent_weights(&x_f16, &w_dev, m, n, k)?;

    println!("Expected: {:?}", expected);
    println!("GPU result: {:?}", result);

    let max_diff = result
        .iter()
        .zip(expected.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    println!("Max diff: {:.6e}", max_diff);

    if max_diff < 0.1 {
        println!("PASS: GPU GEMM layout is correct");
    } else {
        println!("FAIL: GPU GEMM layout is WRONG (transpose issue?)");
    }

    Ok(())
}
