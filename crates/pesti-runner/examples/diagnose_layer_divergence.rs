//! Per-layer divergence diagnostic: compare CPU vs GPU hidden states after each layer.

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

    println!("Loading CPU model...");
    let mut cpu_model = LlamaModel::load_gguf(model_path)?;
    cpu_model.dispatch = None; // Force CPU-only

    println!("Loading GPU model...");
    let mut gpu_model = LlamaModel::load_gguf(model_path)?;
    // dispatch_layers should already be set by load_gguf

    let prompt_token = 785u32; // "The"

    // Embed the token (identical in both paths)
    let hidden_in = cpu_model.embed(prompt_token, 0)?;
    println!(
        "\nInput embedding norm: {:.4}",
        hidden_in.iter().map(|v| v * v).sum::<f32>().sqrt()
    );

    // === GPU PATH with per-layer capture ===
    gpu_model.capture_per_layer = Some(Vec::new());
    let gpu_logits = gpu_model.forward_with_dispatch_opt(&hidden_in, 0, true)?;
    let gpu_layers = gpu_model.capture_per_layer.take().unwrap();
    println!("GPU captured {} layer outputs", gpu_layers.len());

    // === CPU PATH with per-layer capture ===
    let mut cpu_layers = Vec::new();
    {
        let mut h = hidden_in.clone();
        // Initialize CPU KV caches
        if cpu_model.cpu_kv_caches.is_none() {
            cpu_model.forward_layers_with_cache(&hidden_in, 0)?;
            cpu_model.reset_cpu_kv_caches();
        }
        for (i, layer) in cpu_model.layers.iter_mut().enumerate() {
            h = layer.forward_with_cache_delta(
                &h,
                &mut cpu_model.cpu_kv_caches.as_mut().unwrap()[i],
                0,
                &mut cpu_model.delta_kv_caches[i],
            );
            cpu_layers.push(h.clone());
        }
    }

    // Apply final norm to CPU output
    if let Some(ref norm) = cpu_model.final_norm {
        let last = cpu_layers.last_mut().unwrap();
        *last = norm.forward(last, 1);
    }
    let cpu_logits = cpu_model.apply_output_head(cpu_layers.last().unwrap())?;

    println!("\n=== PER-LAYER COMPARISON ===");
    for (i, (cpu_h, gpu_h)) in cpu_layers.iter().zip(gpu_layers.iter()).enumerate() {
        if cpu_h.len() != gpu_h.len() {
            println!(
                "  Layer {:2}: LENGTH MISMATCH cpu={} gpu={}",
                i,
                cpu_h.len(),
                gpu_h.len()
            );
            continue;
        }
        let max_diff = cpu_h
            .iter()
            .zip(gpu_h.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let mean_diff = cpu_h
            .iter()
            .zip(gpu_h.iter())
            .map(|(a, b)| (a - b).abs())
            .sum::<f32>()
            / cpu_h.len() as f32;
        let cpu_norm: f32 = cpu_h.iter().map(|v| v * v).sum::<f32>().sqrt();
        let gpu_norm: f32 = gpu_h.iter().map(|v| v * v).sum::<f32>().sqrt();
        println!(
            "  Layer {:2}: max_diff={:.6e} mean_diff={:.6e} cpu_norm={:.4} gpu_norm={:.4}",
            i, max_diff, mean_diff, cpu_norm, gpu_norm
        );
    }

    // Compare logits
    let max_logit_diff = cpu_logits
        .iter()
        .zip(gpu_logits.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    println!("\nLogits: max_diff={:.6e}", max_logit_diff);

    // Top-5 tokens
    let mut cpu_top: Vec<(f32, usize)> = cpu_logits
        .iter()
        .enumerate()
        .map(|(i, &v)| (v, i))
        .collect();
    let mut gpu_top: Vec<(f32, usize)> = gpu_logits
        .iter()
        .enumerate()
        .map(|(i, &v)| (v, i))
        .collect();
    cpu_top.sort_by(|a, b| b.0.total_cmp(&a.0));
    gpu_top.sort_by(|a, b| b.0.total_cmp(&a.0));

    let decode = |model: &LlamaModel, token: u32| -> String {
        model
            .tokenizer
            .as_ref()
            .and_then(|t| t.decode(&[token]).ok())
            .unwrap_or_else(|| format!("<{}>", token))
    };

    println!(
        "\nCPU top-5:  {}",
        cpu_top
            .iter()
            .take(5)
            .map(|(v, i)| format!("{}({})", decode(&cpu_model, *i as u32), i))
            .collect::<Vec<_>>()
            .join(", ")
    );
    println!(
        "GPU top-5:  {}",
        gpu_top
            .iter()
            .take(5)
            .map(|(v, i)| format!("{}({})", decode(&gpu_model, *i as u32), i))
            .collect::<Vec<_>>()
            .join(", ")
    );

    Ok(())
}
