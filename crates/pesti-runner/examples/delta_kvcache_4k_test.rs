// Delta-KV cache validation at 4K context — where memory savings become meaningful.
//
// Usage:
//   cargo run --release -p pesti-runner --example delta_kvcache_4k_test [model_path] [target_ctx] [gpu]

use pesti_runner::transformer::tokenizer::TokenizerBackend;
use pesti_runner::transformer::{LlamaModel, SamplingConfig};
use rand::SeedableRng;
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let model_path = args
        .get(1)
        .cloned()
        .unwrap_or_else(|| "conformance-corpus/qwen2.5-0.5b-instruct-q4_k_m.gguf".to_string());
    let target_ctx: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(4096);
    let use_gpu = args.iter().any(|a| a == "gpu");

    println!("======================================================================");
    println!("Delta-KV Cache — 4K Context Memory Validation");
    println!("======================================================================");
    println!("Model: {}", model_path);
    println!("Target context: {} tokens", target_ctx);
    println!("Device: {}", if use_gpu { "GPU (CUDA)" } else { "CPU" });

    // Load model
    let t0 = Instant::now();
    let weights = pesti_runner::load_gguf_weights(std::path::Path::new(&model_path))?;
    let mut model = LlamaModel::from_gguf_weights(weights)?;
    println!("Model loaded in {:.2}s", t0.elapsed().as_secs_f32());

    // Set device
    if !use_gpu {
        model.dispatch = None;
    }

    let num_layers = model.config.num_layers as usize;
    let kv_heads = model.config.num_kv_heads as usize;
    let head_dim = model.config.head_dim as usize;

    println!(
        "Config: {} layers, {} heads, {} kv_heads, head_dim={}",
        num_layers, model.config.num_heads, kv_heads, head_dim
    );

    // Load tokenizer
    let (_, tokenizer) = pesti_runner::transformer::load_tokenizer_from_gguf(
        std::path::Path::new(&model_path),
        TokenizerBackend::MistralRs,
    )?;

    // Build a long prompt to fill target context
    let base_text = "The transformer architecture uses self-attention mechanisms to process sequences of tokens. Attention weights are computed as the softmax of scaled dot products between query and key vectors. ";
    let mut prompt_text = String::new();
    while tokenizer.encode(&prompt_text)?.len() < target_ctx {
        prompt_text.push_str(base_text);
    }
    let mut prompt_tokens = tokenizer.encode(&prompt_text)?;
    if prompt_tokens.len() > target_ctx {
        prompt_tokens.truncate(target_ctx);
    }
    println!("Prompt: {} tokens", prompt_tokens.len());

    // Calculate expected memory sizes
    let full_kv_bytes =
        (target_ctx as u64) * (num_layers as u64) * 2 * (kv_heads as u64) * (head_dim as u64) * 4;
    println!("\nExpected KV cache at {} tokens:", target_ctx);
    println!("  Full precision: {:.2} MB", full_kv_bytes as f64 / 1e6);
    println!(
        "  Delta-KV (est, 75% savings): {:.2} KB",
        full_kv_bytes as f64 / 4e3
    );

    let sampling_config = SamplingConfig {
        temperature: 0.7,
        top_p: 0.9,
        top_k: 40,
        seed: Some(42),
    };

    // TEST 1: Full precision baseline
    println!("\n======================================================================");
    println!("TEST 1: Full precision KV cache (baseline)");
    println!("======================================================================");
    model.reset_cpu_kv_caches();
    let start = Instant::now();
    let result1 = model.generate(
        &prompt_tokens,
        2,
        &sampling_config,
        &mut rand::rngs::StdRng::seed_from_u64(42),
        &[0],
    )?;
    let baseline_time = start.elapsed().as_secs_f64();
    let baseline_speed = 8.0 / baseline_time;
    println!(
        "Generated {} tokens in {:.3}s ({:.2} tok/s)",
        result1.len(),
        baseline_time,
        baseline_speed
    );
    let out1 = tokenizer.decode(&result1)?;
    println!("Output: {}", &out1[..std::cmp::min(100, out1.len())]);

    // Get actual KV cache size from CPU caches
    let mut full_cache_size = 0u64;
    if let Some(caches) = &model.cpu_kv_caches {
        for cache in caches {
            let positions = cache.seq_len();
            full_cache_size += (positions as u64) * 2 * (kv_heads as u64) * (head_dim as u64) * 4;
        }
    }
    println!(
        "Actual KV cache size (full precision): {:.2} MB",
        full_cache_size as f64 / 1e6
    );

    let baseline_output = out1;

    // TEST 2: Delta-KV cache
    println!("\n======================================================================");
    println!("TEST 2: Delta-KV cache (step=0.05)");
    println!("======================================================================");
    model.set_delta_steps(vec![[0.05, 0.05]; num_layers]);
    model.reset_cpu_kv_caches();
    let start = Instant::now();
    let result2 = model.generate(
        &prompt_tokens,
        2,
        &sampling_config,
        &mut rand::rngs::StdRng::seed_from_u64(42),
        &[0],
    )?;
    let delta_time = start.elapsed().as_secs_f64();
    let delta_speed = 8.0 / delta_time;
    println!(
        "Generated {} tokens in {:.3}s ({:.2} tok/s)",
        result2.len(),
        delta_time,
        delta_speed
    );
    let out2 = tokenizer.decode(&result2)?;
    println!("Output: {}", &out2[..std::cmp::min(100, out2.len())]);

    // Get actual delta cache size
    let mut delta_cache_size = 0u64;
    for cache in &model.delta_kv_caches {
        if let Some(c) = cache {
            delta_cache_size += c.memory_bytes() as u64;
        }
    }
    println!(
        "Actual KV cache size (delta): {:.2} KB",
        delta_cache_size as f64 / 1e3
    );

    let identical = baseline_output == out2;
    println!(
        "\nOutput identical to baseline: {}",
        if identical { "YES" } else { "NO" }
    );
    if !identical {
        println!(
            "  Baseline: {}",
            &baseline_output[..std::cmp::min(100, baseline_output.len())]
        );
        println!("  Delta:    {}", &out2[..std::cmp::min(100, out2.len())]);
    }

    let speedup = delta_speed / baseline_speed;
    println!(
        "\nSpeed: baseline {:.2} tok/s vs delta {:.2} tok/s ({:.2}x)",
        baseline_speed, delta_speed, speedup
    );

    // SUMMARY
    println!("\n======================================================================");
    println!("SUMMARY — 4K Context Validation");
    println!("======================================================================");
    println!("  Model: {}", model_path);
    println!(
        "  Context: {} tokens + 8 generated = {} total positions",
        prompt_tokens.len(),
        prompt_tokens.len() + 8
    );
    println!("  Device: {}", if use_gpu { "GPU" } else { "CPU" });
    println!(
        "  Full precision KV cache: {:.2} MB",
        full_cache_size as f64 / 1e6
    );
    println!(
        "  Delta KV cache (actual): {:.2} KB",
        delta_cache_size as f64 / 1e3
    );
    let savings = if full_cache_size > 0 {
        100.0 * (1.0 - delta_cache_size as f64 / full_cache_size as f64)
    } else {
        0.0
    };
    println!(
        "  Memory savings: {:.2} MB ({:.1}%)",
        (full_cache_size - delta_cache_size) as f64 / 1e6,
        savings
    );
    println!("  Baseline speed: {:.2} tok/s", baseline_speed);
    println!("  Delta speed: {:.2} tok/s ({:.2}x)", delta_speed, speedup);
    println!(
        "  Output quality: {}",
        if identical { "identical" } else { "DIFFERENT" }
    );
    println!("\n4K CONTEXT TEST COMPLETE");

    Ok(())
}
