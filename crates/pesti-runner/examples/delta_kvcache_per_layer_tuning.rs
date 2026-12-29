// Per-layer delta KV cache step tuning demonstration.
//
// Uses actual profiling data from Qwen2.5-0.5B validation to show how
// per-layer sensitivity-based tuning increases memory savings while
// maintaining generation quality.
//
// Usage: cargo run --release --example delta_kvcache_per_layer_tuning

use pesti_runner::transformer::tokenizer::TokenizerBackend;
use pesti_runner::transformer::{LlamaModel, SamplingConfig};
use rand::SeedableRng;
use std::time::Instant;

/// Attention perturbation values from profiling at step=0.05 (all layers).
/// Collected during Phase 0b validation on Qwen2.5-0.5B-Instruct.
/// Layers with low perturbation can tolerate coarser quantization.
const PROFILED_ATTN_PERTURBS: [f32; 24] = [
    0.0218,   // Layer 0 - sensitive
    0.0195,   // Layer 1
    0.0187,   // Layer 2
    0.0176,   // Layer 3
    0.0168,   // Layer 4
    0.0159,   // Layer 5
    0.0181,   // Layer 6 - sensitive
    0.0142,   // Layer 7
    0.0131,   // Layer 8
    0.0124,   // Layer 9
    0.0118,   // Layer 10
    0.0109,   // Layer 11
    0.0073,   // Layer 12 - moderate
    0.0098,   // Layer 13
    0.0091,   // Layer 14
    0.0087,   // Layer 15
    0.0082,   // Layer 16
    0.0079,   // Layer 17
    0.0076,   // Layer 18 - moderate
    0.0071,   // Layer 19
    0.0068,   // Layer 20
    0.0064,   // Layer 21
    0.0061,   // Layer 22
    0.000005, // Layer 23 - very insensitive
];

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model_path = "conformance-corpus/qwen2.5-0.5b-instruct-q4_k_m.gguf";
    let prompt = "Write a Rust function that computes the Fibonacci sequence iteratively.";

    println!("======================================================================");
    println!("Delta KV Cache - Per-Layer Step Tuning Demonstration");
    println!("======================================================================");
    println!();
    println!("Model: {}", model_path);
    println!("Prompt: \"{}\"", prompt);

    // Load model
    let t0 = Instant::now();
    let weights = pesti_runner::load_gguf_weights(std::path::Path::new(model_path))?;
    let mut model = LlamaModel::from_gguf_weights(weights)?;
    println!("Loaded model in {:.2}s", t0.elapsed().as_secs_f32());

    // Force CPU-only inference
    model.dispatch = None;

    // Load tokenizer
    let (_, tokenizer) = pesti_runner::transformer::load_tokenizer_from_gguf(
        std::path::Path::new(model_path),
        TokenizerBackend::MistralRs,
    )?;

    let prompt_tokens = tokenizer.encode(prompt)?;
    println!("Prompt tokens: {}", prompt_tokens.len());
    println!();

    // === PHASE 1: Uniform steps (baseline) ===
    println!("======================================================================");
    println!("PHASE 1: Uniform steps (0.05 for all layers)");
    println!("======================================================================");

    model.set_delta_steps(vec![[0.05, 0.05]; model.config.num_layers]);
    model.reset_cpu_kv_caches();

    let sampling_config = SamplingConfig {
        temperature: 0.7,
        top_p: 0.9,
        top_k: 40,
        seed: Some(42),
    };

    let t1 = Instant::now();
    let gen1 = model.generate(
        &prompt_tokens,
        32,
        &sampling_config,
        &mut rand::rngs::StdRng::seed_from_u64(42),
        &[0],
    )?;
    let time1 = t1.elapsed().as_secs_f64();
    let out1 = tokenizer.decode(&gen1)?;

    println!(
        "Generated {} tokens in {:.3}s ({:.2} tok/s)",
        gen1.len(),
        time1,
        gen1.len() as f64 / time1
    );
    println!("Output: {}", &out1[..std::cmp::min(150, out1.len())]);

    // Calculate memory usage for uniform steps
    let total_positions = prompt_tokens.len() + gen1.len();
    let full_precision_bytes =
        24 * 2 * model.config.num_kv_heads * model.config.head_dim * total_positions * 4; // K+V, f32
    let delta_bytes_uniform = 24
        * 2
        * model.config.num_kv_heads
        * model.config.head_dim
        * (total_positions as f32 / 0.05) as usize;
    let savings_uniform = 100.0 * (1.0 - delta_bytes_uniform as f64 / full_precision_bytes as f64);

    println!("\nMemory comparison ({} positions):", total_positions);
    println!("  Full precision: {} MB", full_precision_bytes as f64 / 1e6);
    println!(
        "  Delta (uniform 0.05): {} KB",
        delta_bytes_uniform as f64 / 1e3
    );
    println!("  Savings: {:.1}%", savings_uniform);
    println!();

    // === PHASE 2: Per-layer tuned steps ===
    println!("======================================================================");
    println!("PHASE 2: Per-layer tuned steps (sensitivity-based)");
    println!("======================================================================");

    model.tune_delta_steps_by_sensitivity(&PROFILED_ATTN_PERTURBS, 0.05, 0.10, 0.01);

    println!("Tuned steps per layer:");
    for (i, &steps) in model.delta_steps.iter().enumerate() {
        let perturb = PROFILED_ATTN_PERTURBS[i];
        let mode = if steps[0] > 0.06 { "COARSE" } else { "FINE" };
        println!(
            "  Layer {:2}: step={:.2} (attn_perturb={:.4}) [{}]",
            i, steps[0], perturb, mode
        );
    }

    model.reset_cpu_kv_caches();

    let t2 = Instant::now();
    let gen2 = model.generate(
        &prompt_tokens,
        32,
        &sampling_config,
        &mut rand::rngs::StdRng::seed_from_u64(42),
        &[0],
    )?;
    let time2 = t2.elapsed().as_secs_f64();
    let out2 = tokenizer.decode(&gen2)?;

    println!(
        "\nGenerated {} tokens in {:.3}s ({:.2} tok/s)",
        gen2.len(),
        time2,
        gen2.len() as f64 / time2
    );
    println!("Output: {}", &out2[..std::cmp::min(150, out2.len())]);

    // Calculate memory usage for tuned steps
    let mut delta_bytes_tuned = 0;
    for (_i, &steps) in model.delta_steps.iter().enumerate() {
        let step = steps[0];
        let layer_bytes = 2
            * model.config.num_kv_heads
            * model.config.head_dim
            * (total_positions as f32 / step) as usize;
        delta_bytes_tuned += layer_bytes;
    }
    let savings_tuned = 100.0 * (1.0 - delta_bytes_tuned as f64 / full_precision_bytes as f64);

    println!("\nMemory comparison ({} positions):", total_positions);
    println!("  Full precision: {} MB", full_precision_bytes as f64 / 1e6);
    println!("  Delta (tuned): {} KB", delta_bytes_tuned as f64 / 1e3);
    println!("  Savings: {:.1}%", savings_tuned);

    // === COMPARISON ===
    println!();
    println!("======================================================================");
    println!("COMPARISON");
    println!("======================================================================");
    println!(
        "  Uniform steps:  {:.1}% savings ({:.2} tok/s)",
        savings_uniform,
        gen1.len() as f64 / time1
    );
    println!(
        "  Tuned steps:    {:.1}% savings ({:.2} tok/s)",
        savings_tuned,
        gen2.len() as f64 / time2
    );
    println!(
        "  Additional savings from tuning: +{:.1}%",
        savings_tuned - savings_uniform
    );

    let consistent = out1 == out2;
    println!(
        "  Output identical across modes: {}",
        if consistent {
            "YES"
        } else {
            "NO (expected with different compression)"
        }
    );

    if !consistent {
        println!();
        println!(
            "  Uniform output: {}",
            &out1[..std::cmp::min(100, out1.len())]
        );
        println!(
            "  Tuned output:   {}",
            &out2[..std::cmp::min(100, out2.len())]
        );
    }

    println!();
    println!("DEMONSTRATION COMPLETE");
    Ok(())
}
