//! Minimal GPU vs CPU comparison: load model once, switch modes.
//! Uses much less memory than diagnose_gpu_cpu_divergence (one model instance).

use pesti_runner::kernel::dispatch::DispatchContext;
use pesti_runner::transformer::{LlamaModel, SamplingConfig};
use rand::SeedableRng;
use rand::rngs::StdRng;
use std::path::Path;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Accept optional model path as first argument
    let args: Vec<String> = std::env::args().collect();
    let model_path = if args.len() > 1 {
        Path::new(&args[1])
    } else {
        Path::new("conformance-corpus/qwen2.5-0.5b-instruct-q4_k_m.gguf")
    };
    if !model_path.exists() {
        eprintln!("Model not found: {:?}", model_path);
        return Err("Model file not found".into());
    }

    let prompt_text = "The";
    let max_tokens = 8;
    let sampling = SamplingConfig {
        temperature: 0.0,
        top_p: 1.0,
        top_k: 0,
        seed: Some(42),
    };

    // Load model ONCE (with CUDA, this auto-builds dispatch layers)
    println!("Loading model...");
    let mut model = LlamaModel::load_gguf(model_path)?;
    println!("Dispatch available: {}", model.dispatch.is_some());
    println!(
        "Dispatch layers built: {}",
        model.dispatch_layers.as_ref().map(|l| l.len()).unwrap_or(0)
    );

    let prompt_tokens = if let Some(ref tokenizer) = model.tokenizer {
        tokenizer.encode(prompt_text)?
    } else {
        eprintln!("No tokenizer available");
        return Err("No tokenizer".into());
    };
    println!("Prompt: {:?} -> tokens: {:?}", prompt_text, prompt_tokens);

    // === CPU Generation (dispatch = None) ===
    println!("\n=== CPU Generation ===");
    let saved_dispatch = model.dispatch.take();
    model.reset_cpu_kv_caches();
    let mut cpu_rng = StdRng::seed_from_u64(42);
    let mut cpu_hidden_states: Vec<(usize, Vec<f32>)> = Vec::new();
    let cpu_tokens = model.generate_with_hook(
        &prompt_tokens,
        max_tokens,
        &sampling,
        &mut cpu_rng,
        &[],
        |pos, hidden| {
            cpu_hidden_states.push((pos, hidden.to_vec()));
        },
    )?;
    println!("CPU tokens: {:?}", cpu_tokens);
    if let Some(ref tokenizer) = model.tokenizer {
        println!("CPU text: {:?}", tokenizer.decode(&cpu_tokens));
    }

    // === GPU Generation (dispatch enabled) ===
    println!("\n=== GPU Generation ===");
    model.dispatch = Some(saved_dispatch.unwrap_or_else(DispatchContext::new));
    if model.dispatch.is_none() {
        eprintln!("Failed to enable GPU dispatch");
        return Err("No GPU dispatch".into());
    }
    model.reset_cpu_kv_caches();
    let mut gpu_rng = StdRng::seed_from_u64(42);
    let mut gpu_hidden_states: Vec<(usize, Vec<f32>)> = Vec::new();
    let gpu_tokens = model.generate_with_hook(
        &prompt_tokens,
        max_tokens,
        &sampling,
        &mut gpu_rng,
        &[],
        |pos, hidden| {
            gpu_hidden_states.push((pos, hidden.to_vec()));
        },
    )?;
    println!("GPU tokens: {:?}", gpu_tokens);
    if let Some(ref tokenizer) = model.tokenizer {
        println!("GPU text: {:?}", tokenizer.decode(&gpu_tokens));
    }

    // === Comparison ===
    println!("\n=== COMPARISON ===");
    let match_count = cpu_tokens
        .iter()
        .zip(gpu_tokens.iter())
        .take_while(|(a, b)| a == b)
        .count();
    println!("Matching prefix: {} / {} tokens", match_count, max_tokens);

    if !cpu_hidden_states.is_empty() && !gpu_hidden_states.is_empty() {
        println!("\n=== HIDDEN STATE COMPARISON ===");
        for (i, ((cpu_pos, cpu_h), (gpu_pos, gpu_h))) in cpu_hidden_states
            .iter()
            .zip(gpu_hidden_states.iter())
            .enumerate()
        {
            if cpu_pos != gpu_pos {
                println!(
                    "Position mismatch at step {}: CPU={} GPU={}",
                    i, cpu_pos, gpu_pos
                );
                break;
            }
            let dim = cpu_h.len().min(gpu_h.len());
            let max_diff = (0..dim)
                .map(|j| (cpu_h[j] - gpu_h[j]).abs())
                .fold(0.0f32, f32::max);
            let mean_diff = (0..dim).map(|j| (cpu_h[j] - gpu_h[j]).abs()).sum::<f32>() / dim as f32;
            println!(
                "  Step {} (pos {}): max_diff={:.6e} mean_diff={:.6e}",
                i, cpu_pos, max_diff, mean_diff
            );
        }
    }

    Ok(())
}
