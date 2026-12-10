//! Compare GPU linear layer output with manual f32 computation using same f16 weights.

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

    // Get layer 0's attention Wq weight (original f32)
    let layer0 = &model.layers[0];
    let wq_f32 = &layer0.attention.wq.weight;
    let in_features = layer0.attention.wq.in_features;
    let out_features = layer0.attention.wq.out_features;
    println!(
        "Wq: {}x{} (in={}, out={})",
        wq_f32.len(),
        in_features,
        in_features,
        out_features
    );

    // Convert to f16 the same way build_layer_dispatch does
    let wq_f16: Vec<half::f16> = wq_f32.iter().map(|&v| half::f16::from_f32(v)).collect();

    // Manual computation using f16 weights (converted back to f32 for comparison)
    let wq_f16_as_f32: Vec<f32> = wq_f16.iter().map(|&v| v.to_f32()).collect();

    // Manual GEMM with f16-quantized weights
    let mut manual_q = vec![0.0f32; out_features];
    for i in 0..out_features {
        let mut sum = 0.0f32;
        for j in 0..in_features {
            sum += hidden_in[j] * wq_f16_as_f32[i * in_features + j];
        }
        manual_q[i] = sum;
    }
    println!(
        "Manual (f16 weights) Q norm: {:.4}",
        manual_q.iter().map(|v| v * v).sum::<f32>().sqrt()
    );

    // Manual GEMM with original f32 weights
    let mut cpu_q = vec![0.0f32; out_features];
    for i in 0..out_features {
        let mut sum = 0.0f32;
        for j in 0..in_features {
            sum += hidden_in[j] * wq_f32[i * in_features + j];
        }
        cpu_q[i] = sum;
    }
    println!(
        "Manual (f32 weights) Q norm: {:.4}",
        cpu_q.iter().map(|v| v * v).sum::<f32>().sqrt()
    );

    // Manual GEMM with f16-quantized input AND f16 weights (simulating GPU)
    let hidden_in_f16_as_f32: Vec<f32> = hidden_in
        .iter()
        .map(|&v| half::f16::from_f32(v).to_f32())
        .collect();
    let mut gpu_sim_q = vec![0.0f32; out_features];
    for i in 0..out_features {
        let mut sum = 0.0f32;
        for j in 0..in_features {
            sum += hidden_in_f16_as_f32[j] * wq_f16_as_f32[i * in_features + j];
        }
        gpu_sim_q[i] = sum;
    }
    println!(
        "Simulated GPU (f16 in+f16 w) Q norm: {:.4}",
        gpu_sim_q.iter().map(|v| v * v).sum::<f32>().sqrt()
    );

    // GPU computation via LinearDispatch
    if let Some(ref mut dispatch_layers) = model.dispatch_layers {
        let layer_dispatch = &dispatch_layers[0];
        let q_gpu = layer_dispatch.attention.wq.forward(
            &pesti_runner::kernel::dispatch::DispatchContext::default(),
            &hidden_in,
            1,
        )?;
        println!(
            "GPU Q norm: {:.4}",
            q_gpu.iter().map(|v| v * v).sum::<f32>().sqrt()
        );

        // Compare GPU vs simulated (f16 in + f16 w)
        let max_diff_sim = gpu_sim_q
            .iter()
            .zip(q_gpu.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let mean_diff_sim = gpu_sim_q
            .iter()
            .zip(q_gpu.iter())
            .map(|(a, b)| (a - b).abs())
            .sum::<f32>()
            / out_features as f32;
        println!(
            "GPU vs Simulated(f16in+f16w): max_diff={:.6e} mean_diff={:.6e}",
            max_diff_sim, mean_diff_sim
        );

        // Compare GPU vs manual (f16 weights)
        let max_diff_f16 = manual_q
            .iter()
            .zip(q_gpu.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let mean_diff_f16 = manual_q
            .iter()
            .zip(q_gpu.iter())
            .map(|(a, b)| (a - b).abs())
            .sum::<f32>()
            / out_features as f32;
        println!(
            "GPU vs Manual(f16 weights): max_diff={:.6e} mean_diff={:.6e}",
            max_diff_f16, mean_diff_f16
        );

        // Compare GPU vs manual (f32 weights)
        let max_diff_f32 = cpu_q
            .iter()
            .zip(q_gpu.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let mean_diff_f32 = cpu_q
            .iter()
            .zip(q_gpu.iter())
            .map(|(a, b)| (a - b).abs())
            .sum::<f32>()
            / out_features as f32;
        println!(
            "GPU vs Manual(f32 weights): max_diff={:.6e} mean_diff={:.6e}",
            max_diff_f32, mean_diff_f32
        );
    }

    Ok(())
}
