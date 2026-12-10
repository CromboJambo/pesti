//! Diagnose GPU vs CPU output divergence
use pesti_runner::transformer::{LlamaModel, SamplingConfig};
use rand::SeedableRng;
use rand::rngs::StdRng;
use std::path::Path;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model_path = Path::new("conformance-corpus/qwen2.5-0.5b-instruct-q4_k_m.gguf");
    if !model_path.exists() {
        eprintln!("Model not found: {:?}", model_path);
        return Err("Model file not found".into());
    }

    let prompt_text = "The";

    // Load model for CPU path
    println!("Loading model for CPU...");
    let mut cpu_model = LlamaModel::load_gguf(model_path)?;
    cpu_model.dispatch = None;

    let prompt_tokens = if let Some(ref tokenizer) = cpu_model.tokenizer {
        tokenizer.encode(prompt_text)?
    } else {
        eprintln!("No tokenizer available");
        return Err("No tokenizer".into());
    };

    println!("Prompt: {:?}", prompt_text);
    println!(
        "Prompt tokens ({}): {:?}",
        prompt_tokens.len(),
        &prompt_tokens[..8.min(prompt_tokens.len())]
    );

    // Load model for GPU path
    println!("Loading model for GPU...");
    let mut gpu_model = LlamaModel::load_gguf(model_path)?;

    // Compare embeddings
    println!("\n=== EMBEDDING COMPARISON ===");
    {
        let prompt_token = prompt_tokens[0] as usize;
        let embed_dim = cpu_model.config.embed_dim;
        let cpu_embed = if let Some(ref emb) = cpu_model.token_embeddings {
            &emb.weight[prompt_token * embed_dim..(prompt_token + 1) * embed_dim]
        } else {
            println!("CPU: no token embeddings");
            return Ok(());
        };
        let gpu_embed = if let Some(ref emb) = gpu_model.token_embeddings {
            &emb.weight[prompt_token * embed_dim..(prompt_token + 1) * embed_dim]
        } else {
            println!("GPU: no token embeddings");
            return Ok(());
        };
        let max_diff = (0..embed_dim)
            .map(|j| (cpu_embed[j] - gpu_embed[j]).abs())
            .fold(0.0f32, f32::max);
        println!(
            "Token {} embedding: max_diff={:.6e}",
            prompt_tokens[0], max_diff
        );
        println!("  CPU first 8: {:?}", &cpu_embed[..8]);
        println!("  GPU first 8: {:?}", &gpu_embed[..8]);
    }

    let sampling = SamplingConfig {
        temperature: 0.0,
        top_p: 1.0,
        top_k: 0,
        seed: Some(42),
    };

    let max_tokens = 16;
    let mut cpu_rng = StdRng::seed_from_u64(42);
    let mut gpu_rng = StdRng::seed_from_u64(42);

    println!("\nGenerating {} tokens on CPU...", max_tokens);
    let mut cpu_hidden_states: Vec<(usize, Vec<f32>)> = Vec::new();
    let cpu_tokens = cpu_model.generate_with_hook(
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
    if let Some(ref tokenizer) = cpu_model.tokenizer {
        let cpu_text = tokenizer.decode(&cpu_tokens);
        println!("CPU text: {:?}", cpu_text);
    }

    println!("\nGenerating {} tokens on GPU...", max_tokens);
    let mut gpu_hidden_states: Vec<(usize, Vec<f32>)> = Vec::new();
    let gpu_tokens = gpu_model.generate_with_hook(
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
    if let Some(ref tokenizer) = gpu_model.tokenizer {
        let gpu_text = tokenizer.decode(&gpu_tokens);
        println!("GPU text: {:?}", gpu_text);
    }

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
            if i < 3 || max_diff > 0.01 {
                println!(
                    "  Step {} (pos {}): max_diff={:.6e} mean_diff={:.6e}",
                    i, cpu_pos, max_diff, mean_diff
                );
            }
        }
    }

    Ok(())
}
