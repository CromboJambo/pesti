//! Compare Wq projection between CPU and GPU paths for a single token.

use pesti_runner::transformer::{LlamaModel, SamplingConfig};
use rand::SeedableRng;
use rand::rngs::StdRng;
use std::error::Error;
use std::path::Path;

fn main() -> Result<(), Box<dyn Error>> {
    let model_path = Path::new("conformance-corpus/qwen2.5-0.5b-instruct-q4_k_m.gguf");
    if !model_path.exists() {
        eprintln!("Model not found: {:?}", model_path);
        return Ok(());
    }

    println!("Loading model...");
    let mut model = LlamaModel::load_gguf(model_path)?;

    let prompt_token = 785u32; // "The"
    let hidden_in = model.embed(prompt_token, 0)?;
    println!(
        "Input norm: {:.4}",
        hidden_in.iter().map(|v| v * v).sum::<f32>().sqrt()
    );

    // Get layer 0's attention Wq weight
    let layer0 = &model.layers[0];
    let wq = &layer0.attention.wq;
    println!(
        "Wq: in_features={}, out_features={}",
        wq.in_features, wq.out_features
    );

    // CPU forward through Wq (manual GEMM)
    let num_heads = layer0.attention.num_heads;
    let head_dim = layer0.attention.head_dim;
    let q_size = num_heads * head_dim;
    println!(
        "Expected Q size: {} ({} heads x {} dim)",
        q_size, num_heads, head_dim
    );

    // Manual CPU GEMM: q[i] = sum_j hidden[j] * Wq[i*in+j]
    let mut cpu_q = vec![0.0f32; q_size];
    for i in 0..q_size {
        let mut sum = 0.0f32;
        for j in 0..hidden_in.len() {
            sum += hidden_in[j] * wq.weight[i * hidden_in.len() + j];
        }
        cpu_q[i] = sum;
    }
    println!(
        "CPU Q norm: {:.4}",
        cpu_q.iter().map(|v| v * v).sum::<f32>().sqrt()
    );
    println!("CPU Q head[0..8]: {:?}", &cpu_q[..8]);

    // GPU forward through Wq via LinearDispatch
    if let Some(ref mut dispatch_layers) = model.dispatch_layers {
        let layer_dispatch = &dispatch_layers[0];
        let q_gpu = layer_dispatch.attention.wq.forward(
            &pesti_runner::kernel::dispatch::DispatchContext::default(),
            &hidden_in,
            1,
        )?;
        println!("GPU Q size: {}", q_gpu.len());
        if !q_gpu.is_empty() {
            // Convert f16 back to f32 for comparison
            let gpu_q_f32 = q_gpu.clone();
            println!(
                "GPU Q norm: {:.4}",
                gpu_q_f32.iter().map(|v| v * v).sum::<f32>().sqrt()
            );
            println!(
                "GPU Q head[0..8]: {:?}",
                &gpu_q_f32[..8.min(gpu_q_f32.len())]
            );

            let max_diff = cpu_q
                .iter()
                .zip(gpu_q_f32.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let mean_diff = cpu_q
                .iter()
                .zip(gpu_q_f32.iter())
                .map(|(a, b)| (a - b).abs())
                .sum::<f32>()
                / q_size as f32;
            println!(
                "Q comparison: max_diff={:.6e} mean_diff={:.6e}",
                max_diff, mean_diff
            );
        }
    } else {
        println!("No dispatch layers available");
    }

    Ok(())
}
