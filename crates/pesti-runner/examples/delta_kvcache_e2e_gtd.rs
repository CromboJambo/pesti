//! End-to-end validation of GTD-aware KV cache compression during actual generation.
//!
//! Compares text generated with uniform quantization vs GTD-aware per-dimension
//! quantization at aggressive compression levels (step=0.02).
//!
//! Usage:
//!   cargo run -p pesti-runner --features cuda --example delta_kvcache_e2e_gtd --release \
//!     -- /path/to/model.gguf

use pesti_runner::transformer::{LlamaModel, SamplingConfig, TokenizerBackend};
use rand::SeedableRng;
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let model_path = if args.len() > 1 {
        args[1].clone()
    } else {
        "conformance-corpus/qwen2.5-0.5b-instruct-q4_k_m.gguf".to_string()
    };

    let prompt = if args.len() > 2 {
        args[2].clone()
    } else {
        "Explain how transformers use attention to process text:".to_string()
    };

    let step = 0.02f32; // Aggressive compression where GTD-aware helps
    let max_tokens = 64;

    println!("======================================================================");
    println!("GTD-Aware KV Cache Compression — End-to-End Validation");
    println!("======================================================================");
    println!();
    println!("Model: {}", model_path);
    println!("Prompt: \"{}\"", prompt);
    println!("Max tokens: {}", max_tokens);
    println!("Quantization step: {} (aggressive)", step);
    println!();

    // Load model once
    let t0 = Instant::now();
    let weights = pesti_runner::load_gguf_weights(std::path::Path::new(&model_path))?;
    let mut model = LlamaModel::from_gguf_weights(weights)?;
    println!("Loaded model in {:.2}s", t0.elapsed().as_secs_f64());

    // Force CPU-only inference path so KV caches get populated during generation.
    model.dispatch = None;
    model.dispatch_layers = None;

    // Load tokenizer
    let (_, tokenizer) = pesti_runner::transformer::load_tokenizer_from_gguf(
        std::path::Path::new(&model_path),
        TokenizerBackend::MistralRs,
    )?;

    // Tokenize prompt
    let prompt_tokens = tokenizer.encode(&prompt)?;
    println!("Prompt tokens: {}", prompt_tokens.len());

    // Set aggressive uniform steps for all layers
    let num_layers = model.config.num_layers;
    model.set_delta_steps(vec![[step, step]; num_layers]);
    println!(
        "Set delta_steps to [{}, {}] for {} layers",
        step, step, num_layers
    );
    println!();

    // --- Test 1: Uniform quantization (baseline) ---
    println!("--- Test 1: Uniform Quantization (baseline) ---");
    model.disable_gtd_aware();
    model.reset_cpu_kv_caches();

    let sampling_config = SamplingConfig {
        temperature: 0.7,
        top_p: 0.9,
        top_k: 40,
        seed: Some(42),
    };

    let t1 = Instant::now();
    let uniform_tokens = model.generate(
        &prompt_tokens,
        max_tokens,
        &sampling_config,
        &mut rand::rngs::StdRng::seed_from_u64(42),
        &[0],
    )?;
    let uniform_time = t1.elapsed().as_secs_f64();

    let uniform_text = tokenizer.decode(&uniform_tokens)?;
    println!(
        "Generated {} tokens in {:.2}s ({:.1} tok/s)",
        uniform_tokens.len(),
        uniform_time,
        uniform_tokens.len() as f64 / uniform_time
    );
    println!("Output: \"{}\"", truncate(&uniform_text, 300));
    println!();

    // --- Test 2: GTD-aware quantization ---
    println!("--- Test 2: GTD-Aware Quantization (adapt_interval=16) ---");
    model.enable_gtd_aware(16); // Adapt every 16 positions
    model.reset_cpu_kv_caches();

    let t2 = Instant::now();
    let gtd_tokens = model.generate(
        &prompt_tokens,
        max_tokens,
        &sampling_config,
        &mut rand::rngs::StdRng::seed_from_u64(42),
        &[0],
    )?;
    let gtd_time = t2.elapsed().as_secs_f64();

    let gtd_text = tokenizer.decode(&gtd_tokens)?;
    println!(
        "Generated {} tokens in {:.2}s ({:.1} tok/s)",
        gtd_tokens.len(),
        gtd_time,
        gtd_tokens.len() as f64 / gtd_time
    );
    println!("Output: \"{}\"", truncate(&gtd_text, 300));
    println!();

    // --- Comparison ---
    println!("======================================================================");
    println!("COMPARISON");
    println!("======================================================================");

    let identical = uniform_tokens == gtd_tokens;
    println!("Token sequences identical: {}", identical);

    if !identical {
        // Find first difference
        for (i, (a, b)) in uniform_tokens.iter().zip(gtd_tokens.iter()).enumerate() {
            if a != b {
                let a_text = tokenizer.decode(&[uniform_tokens[i]])?;
                let b_text = tokenizer.decode(&[gtd_tokens[i]])?;
                println!("First token difference at position {}:", i);
                println!("  Uniform: \"{}\" (token {})", a_text, uniform_tokens[i]);
                println!("  GTD:     \"{}\" (token {})", b_text, gtd_tokens[i]);
                break;
            }
        }

        // Token-level similarity
        let common = uniform_tokens
            .iter()
            .zip(gtd_tokens.iter())
            .take_while(|(a, b)| a == b)
            .count();
        let max_len = uniform_tokens.len().max(gtd_tokens.len());
        let similarity = common as f32 / max_len.max(1) as f32;
        println!("Token-level prefix similarity: {:.1}%", similarity * 100.0);
    }

    // Report on GTD adaptation
    if let Some(cache) = model.delta_kv_caches.first().and_then(|c| c.as_ref()) {
        if cache.is_gtd_aware() {
            println!();
            println!("GTD Adaptation Report (Layer 0):");
            if let Some(steps) = cache.k_perdim_steps() {
                let min_step = steps.iter().cloned().fold(f32::INFINITY, f32::min);
                let max_step = steps.iter().cloned().fold(0.0f32, f32::max);
                let avg_step = steps.iter().sum::<f32>() / steps.len() as f32;
                println!(
                    "  K per-dim steps: min={:.6}, max={:.6}, avg={:.6}",
                    min_step, max_step, avg_step
                );
                println!(
                    "  Step spread (max/min): {:.2}x",
                    max_step / min_step.max(1e-10)
                );
            }
            let k_metric = cache.k_metric();
            if k_metric.is_warm() {
                let moments = k_metric.moments().to_vec();
                let cv = coefficient_of_variation(&moments);
                println!("  K metric diagonal CV: {:.3}", cv);
                println!("  Metric estimator count: {}", k_metric.count());
            }
        }
    }

    println!();
    println!("======================================================================");
    if identical {
        println!("RESULT: PASS — GTD-aware and uniform produce identical outputs");
    } else {
        // Check if the difference is minor (first 50% of tokens match)
        let common = uniform_tokens
            .iter()
            .zip(gtd_tokens.iter())
            .take_while(|(a, b)| a == b)
            .count();
        let max_len = uniform_tokens.len().max(gtd_tokens.len());
        let similarity = common as f32 / max_len.max(1) as f32;

        if similarity > 0.5 {
            println!(
                "RESULT: PASS — GTD-aware outputs are highly similar (prefix match: {:.1}%)",
                similarity * 100.0
            );
        } else {
            println!("RESULT: WARN — Significant divergence between modes");
        }
    }
    println!("======================================================================");

    Ok(())
}

fn truncate(s: &str, max_len: usize) -> String {
    if s.len() <= max_len {
        s.to_string()
    } else {
        format!("{}...", &s[..max_len])
    }
}

fn coefficient_of_variation(values: &[f32]) -> f32 {
    if values.is_empty() {
        return 0.0;
    }
    let mean = values.iter().sum::<f32>() / values.len() as f32;
    if mean == 0.0 {
        return 0.0;
    }
    let variance = values.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / values.len() as f32;
    (variance.sqrt() / mean).abs()
}
