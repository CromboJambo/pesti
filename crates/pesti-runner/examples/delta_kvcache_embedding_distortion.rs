//! Extension 2: Embedding Distortion Measurement
//!
//! Measures how KV cache compression affects the downstream embedding space
//! rather than just raw K/V values. The key insight from GTD is that what
//! matters is the effect on attention patterns and final representations,
//! not the absolute K/V values.
//!
//! Methodology:
//! 1. Generate with no compression (reference) - capture hidden states via hook
//! 2. Generate with compressed KV cache - capture hidden states via hook
//! 3. Compare using cosine similarity and L2 distance in embedding space
//!
//! Usage:
//!   cargo run -p pesti-runner --features cuda --example delta_kvcache_embedding_distortion --release \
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

    let max_tokens = 32;
    let steps_to_test = vec![0.05f32, 0.03f32, 0.02f32];

    println!("======================================================================");
    println!("Extension 2: Embedding Distortion Measurement");
    println!("======================================================================");
    println!();
    println!("Model: {}", model_path);
    println!("Prompt: \"{}\"", prompt);
    println!("Max tokens: {}", max_tokens);
    println!("Steps to test: {:?}", steps_to_test);
    println!();

    // Load model once
    let t0 = Instant::now();
    let weights = pesti_runner::load_gguf_weights(std::path::Path::new(&model_path))?;
    let mut model = LlamaModel::from_gguf_weights(weights)?;
    println!("Loaded model in {:.2}s", t0.elapsed().as_secs_f64());

    // Force CPU-only inference path so we can capture hidden states.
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

    let sampling_config = SamplingConfig {
        temperature: 0.7,
        top_p: 0.9,
        top_k: 40,
        seed: Some(42),
    };

    // --- Reference: No compression (use very small step) ---
    println!("--- Reference Generation (step=0.001, effectively lossless) ---");
    let num_layers = model.config.num_layers;
    model.set_delta_steps(vec![[0.001f32, 0.001f32]; num_layers]);
    model.disable_gtd_aware();

    let mut ref_hidden_states: Vec<Vec<f32>> = Vec::new();
    let t1 = Instant::now();
    let ref_tokens = model.generate_with_hook(
        &prompt_tokens,
        max_tokens,
        &sampling_config,
        &mut rand::rngs::StdRng::seed_from_u64(42),
        &[0],
        |pos, hidden| {
            if pos >= prompt_tokens.len() {
                // Only capture generated tokens
                ref_hidden_states.push(hidden.to_vec());
            }
        },
    )?;
    let ref_time = t1.elapsed().as_secs_f64();
    let ref_text = tokenizer.decode(&ref_tokens)?;
    println!("Generated {} tokens in {:.2}s", ref_tokens.len(), ref_time);
    println!("Reference: \"{}\"", truncate(&ref_text, 200));
    println!(
        "Captured {} hidden states (dim={})",
        ref_hidden_states.len(),
        ref_hidden_states.first().map(|v| v.len()).unwrap_or(0)
    );
    println!();

    // --- Test each compression level ---
    let mut results = Vec::new();

    for &step in &steps_to_test {
        println!("--- Testing step={} ---", step);
        model.set_delta_steps(vec![[step, step]; num_layers]);
        model.disable_gtd_aware();

        let mut comp_hidden_states: Vec<Vec<f32>> = Vec::new();
        let t2 = Instant::now();
        let comp_tokens = model.generate_with_hook(
            &prompt_tokens,
            max_tokens,
            &sampling_config,
            &mut rand::rngs::StdRng::seed_from_u64(42),
            &[0],
            |pos, hidden| {
                if pos >= prompt_tokens.len() {
                    comp_hidden_states.push(hidden.to_vec());
                }
            },
        )?;
        let comp_time = t2.elapsed().as_secs_f64();
        let comp_text = tokenizer.decode(&comp_tokens)?;

        // Token-level comparison
        let common = ref_tokens
            .iter()
            .zip(comp_tokens.iter())
            .take_while(|(a, b)| a == b)
            .count();
        let token_sim = common as f32 / max(ref_tokens.len(), comp_tokens.len()).max(1) as f32;

        // Compare hidden states
        let (cos_sim, l2_dist) = compare_hidden_states(&ref_hidden_states, &comp_hidden_states);

        println!(
            "  Tokens: {} in {:.2}s (prefix match: {:.1}%)",
            comp_tokens.len(),
            comp_time,
            token_sim * 100.0
        );
        println!("  Hidden state cosine similarity: {:.6}", cos_sim);
        println!("  Hidden state L2 distance: {:.6}", l2_dist);
        println!("  Output: \"{}\"", truncate(&comp_text, 150));
        println!();

        results.push((step, token_sim, cos_sim, l2_dist));
    }

    // --- GTD-aware comparison at aggressive step ---
    println!("--- GTD-Aware Comparison (step=0.02, adapt_interval=32) ---");
    model.set_delta_steps(vec![[0.02f32, 0.02f32]; num_layers]);
    model.enable_gtd_aware(32);

    let mut gtd_hidden_states: Vec<Vec<f32>> = Vec::new();
    let t3 = Instant::now();
    let gtd_tokens = model.generate_with_hook(
        &prompt_tokens,
        max_tokens,
        &sampling_config,
        &mut rand::rngs::StdRng::seed_from_u64(42),
        &[0],
        |pos, hidden| {
            if pos >= prompt_tokens.len() {
                gtd_hidden_states.push(hidden.to_vec());
            }
        },
    )?;
    let gtd_time = t3.elapsed().as_secs_f64();
    let gtd_text = tokenizer.decode(&gtd_tokens)?;

    let gtd_common = ref_tokens
        .iter()
        .zip(gtd_tokens.iter())
        .take_while(|(a, b)| a == b)
        .count();
    let gtd_token_sim = gtd_common as f32 / max(ref_tokens.len(), gtd_tokens.len()).max(1) as f32;

    let (gtd_cos_sim, gtd_l2_dist) = compare_hidden_states(&ref_hidden_states, &gtd_hidden_states);

    println!(
        "  Tokens: {} in {:.2}s (prefix match: {:.1}%)",
        gtd_tokens.len(),
        gtd_time,
        gtd_token_sim * 100.0
    );
    println!("  Hidden state cosine similarity: {:.6}", gtd_cos_sim);
    println!("  Hidden state L2 distance: {:.6}", gtd_l2_dist);
    println!("  Output: \"{}\"", truncate(&gtd_text, 150));
    println!();

    // --- Summary Table ---
    println!("======================================================================");
    println!("SUMMARY: Embedding Distortion vs Compression Level");
    println!("======================================================================");
    println!(
        "{:<12} {:<12} {:<18} {:<16}",
        "Mode", "Token Sim", "Hidden Cos Sim", "Hidden L2 Dist"
    );
    println!("{}", "-".repeat(60));

    // Reference row
    println!(
        "{:<12} {:<12} {:<18} {:<16}",
        "ref (0.001)", "100.0%", "1.000000", "0.000000"
    );

    for &(step, token_sim, cos_sim, l2_dist) in &results {
        println!(
            "{:<12} {:<12} {:<18} {:<16}",
            format!("uniform {}", step),
            format!("{:.1}%", token_sim * 100.0),
            format!("{:.6}", cos_sim),
            format!("{:.6}", l2_dist)
        );
    }

    println!(
        "{:<12} {:<12} {:<18} {:<16}",
        "GTD 0.02",
        format!("{:.1}%", gtd_token_sim * 100.0),
        format!("{:.6}", gtd_cos_sim),
        format!("{:.6}", gtd_l2_dist)
    );

    println!();
    println!("======================================================================");
    println!("INTERPRETATION");
    println!("======================================================================");
    println!();
    println!("Key metrics:");
    println!("  - Token Sim: Fraction of tokens matching reference (prefix match)");
    println!("  - Hidden Cos Sim: Mean cosine similarity of hidden states across positions");
    println!("  - Hidden L2 Dist: Mean Euclidean distance in embedding space");
    println!();
    println!("GTD-aware should show HIGHER hidden cos sim and LOWER L2 dist than");
    println!("uniform at the same compression level, because it allocates bits");
    println!("according to local manifold geometry rather than treating all");
    println!("dimensions equally.");

    Ok(())
}

/// Compare two sequences of hidden states.
fn compare_hidden_states(ref_states: &[Vec<f32>], comp_states: &[Vec<f32>]) -> (f32, f32) {
    let n = ref_states.len().min(comp_states.len());
    if n == 0 {
        return (1.0, 0.0);
    }

    let mut total_cos_sim = 0.0f64;
    let mut total_l2_dist = 0.0f64;
    let mut count = 0;

    for i in 0..n {
        let ref_vec = &ref_states[i];
        let comp_vec = &comp_states[i];

        if ref_vec.len() != comp_vec.len() || ref_vec.is_empty() {
            continue;
        }

        // Cosine similarity
        let dot: f64 = ref_vec
            .iter()
            .zip(comp_vec.iter())
            .map(|(a, b)| (*a as f64) * (*b as f64))
            .sum();
        let ref_norm: f64 = ref_vec
            .iter()
            .map(|v| (*v as f64).powi(2))
            .sum::<f64>()
            .sqrt();
        let comp_norm: f64 = comp_vec
            .iter()
            .map(|v| (*v as f64).powi(2))
            .sum::<f64>()
            .sqrt();

        if ref_norm > 1e-10 && comp_norm > 1e-10 {
            total_cos_sim += dot / (ref_norm * comp_norm);
            count += 1;
        }

        // L2 distance
        let l2: f64 = ref_vec
            .iter()
            .zip(comp_vec.iter())
            .map(|(a, b)| {
                let d = (*a as f64) - (*b as f64);
                d * d
            })
            .sum::<f64>()
            .sqrt();
        total_l2_dist += l2;
    }

    if count == 0 {
        return (1.0, 0.0);
    }

    (
        (total_cos_sim / count as f64) as f32,
        (total_l2_dist / n as f64) as f32,
    )
}

fn truncate(s: &str, max_len: usize) -> String {
    if s.len() <= max_len {
        s.to_string()
    } else {
        format!("{}...", &s[..max_len])
    }
}

fn max(a: usize, b: usize) -> usize {
    if a > b { a } else { b }
}
