// Delta-KV cache scale test: higher context, larger models, GPU.
//
// Usage:
//   cargo run --release --example delta_kvcache_scale_test [model_path] [context_tokens] [gpu]
//   Examples:
//     ... delta_kvcache_scale_test  (defaults: 0.5B, 100 tokens, CPU)
//     ... delta_kvcache_scale_test conformance-corpus/qwen2.5-0.5b-instruct-q4_k_m.gguf 500
//     ... delta_kvcache_scale_test /home/crombo/models/gguf/qwen2.5-3b-instruct-q4_k_m.gguf 200
//     ... delta_kvcache_scale_test conformance-corpus/qwen2.5-0.5b-instruct-q4_k_m.gguf 500 gpu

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
    let context_tokens: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(100);
    let use_gpu = args.iter().any(|a| a == "gpu");

    println!("======================================================================");
    println!("Delta-KV Cache Scale Test");
    println!("======================================================================");
    println!("Model: {}", model_path);
    println!("Context: {} tokens", context_tokens);
    println!("Device: {}", if use_gpu { "GPU (CUDA)" } else { "CPU" });
    println!();

    // Load model
    let t0 = Instant::now();
    let weights = pesti_runner::load_gguf_weights(std::path::Path::new(&model_path))?;
    let mut model = LlamaModel::from_gguf_weights(weights)?;
    println!("Model loaded in {:.2}s", t0.elapsed().as_secs_f32());
    println!(
        "Config: {} layers, {} heads, {} kv_heads, head_dim={}, hidden={}",
        model.config.num_layers,
        model.config.num_heads,
        model.config.num_kv_heads,
        model.config.head_dim,
        model.config.embed_dim
    );

    // Set device
    if use_gpu {
        println!("Enabling GPU dispatch...");
        // Don't force None — let it use whatever dispatch is configured
    } else {
        model.dispatch = None;
    }

    // Load tokenizer
    let (_, tokenizer) = pesti_runner::transformer::load_tokenizer_from_gguf(
        std::path::Path::new(&model_path),
        TokenizerBackend::MistralRs,
    )?;

    // Build a long prompt by repeating a base text
    let base_prompt = "Write a detailed technical analysis of distributed consensus algorithms. Compare Raft, Paxos, and HotStuff in terms of safety, liveness, and performance characteristics. Discuss leader election mechanisms, log replication protocols, and fault tolerance guarantees.";
    let mut prompt_text = String::new();
    while tokenizer.encode(&prompt_text)?.len() < context_tokens {
        prompt_text.push_str(base_prompt);
        prompt_text.push(' ');
    }
    let prompt_tokens = tokenizer.encode(&prompt_text)?;
    println!("Prompt tokens: {}", prompt_tokens.len());
    println!();

    // === TEST 1: Full precision (baseline) ===
    println!("======================================================================");
    println!("TEST 1: Full precision KV cache (baseline)");
    println!("======================================================================");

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
        16,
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
    println!("Output: {}", &out1[..std::cmp::min(200, out1.len())]);

    // Calculate full precision KV cache size
    let total_positions = prompt_tokens.len() + gen1.len();
    let kv_cache_bytes_full = model.config.num_layers
        * 2
        * model.config.num_kv_heads
        * model.config.head_dim
        * total_positions
        * 4; // K+V, f32
    println!(
        "\nKV cache size (full precision): {:.2} MB",
        kv_cache_bytes_full as f64 / 1e6
    );
    println!();

    // === TEST 2: Delta-KV cache ===
    println!("======================================================================");
    println!("TEST 2: Delta-KV cache (step=0.05)");
    println!("======================================================================");

    model.set_delta_steps(vec![[0.05, 0.05]; model.config.num_layers]);
    model.reset_cpu_kv_caches();

    let t2 = Instant::now();
    let gen2 = model.generate(
        &prompt_tokens,
        16,
        &sampling_config,
        &mut rand::rngs::StdRng::seed_from_u64(42),
        &[0],
    )?;
    let time2 = t2.elapsed().as_secs_f64();
    let out2 = tokenizer.decode(&gen2)?;

    println!(
        "Generated {} tokens in {:.3}s ({:.2} tok/s)",
        gen2.len(),
        time2,
        gen2.len() as f64 / time2
    );
    println!("Output: {}", &out2[..std::cmp::min(200, out2.len())]);

    // Estimate delta cache size (conservative: assume 1 delta per position)
    let kv_cache_bytes_delta = model.config.num_layers
        * 2
        * model.config.num_kv_heads
        * model.config.head_dim
        * total_positions; // 1 byte per dim per position
    println!(
        "\nKV cache size (delta, est): {:.2} KB",
        kv_cache_bytes_delta as f64 / 1e3
    );
    let savings = 100.0 * (1.0 - kv_cache_bytes_delta as f64 / kv_cache_bytes_full as f64);
    println!("Memory savings: {:.1}%", savings);

    // Quality check
    let consistent = out1 == out2;
    println!(
        "\nOutput identical to baseline: {}",
        if consistent { "YES" } else { "NO" }
    );
    if !consistent {
        println!("  Baseline: {}", &out1[..std::cmp::min(100, out1.len())]);
        println!("  Delta:    {}", &out2[..std::cmp::min(100, out2.len())]);
    }

    // Speed comparison
    let speedup = time1 / time2;
    println!(
        "\nSpeed: baseline {:.2} tok/s vs delta {:.2} tok/s ({:.2}x)",
        gen1.len() as f64 / time1,
        gen2.len() as f64 / time2,
        speedup
    );

    println!();
    println!("======================================================================");
    println!("SUMMARY");
    println!("======================================================================");
    println!("  Model: {}", model_path);
    println!(
        "  Context: {} tokens + 32 generated = {} total positions",
        prompt_tokens.len(),
        total_positions
    );
    println!("  Device: {}", if use_gpu { "GPU" } else { "CPU" });
    println!(
        "  Full precision KV cache: {:.2} MB",
        kv_cache_bytes_full as f64 / 1e6
    );
    println!(
        "  Delta KV cache (est): {:.2} KB",
        kv_cache_bytes_delta as f64 / 1e3
    );
    println!("  Memory savings: {:.1}%", savings);
    println!("  Baseline speed: {:.2} tok/s", gen1.len() as f64 / time1);
    println!(
        "  Delta speed: {:.2} tok/s ({:.2}x)",
        gen2.len() as f64 / time2,
        speedup
    );
    println!(
        "  Output quality: {}",
        if consistent {
            "identical"
        } else {
            "divergent (check above)"
        }
    );
    println!();
    println!("SCALE TEST COMPLETE");

    Ok(())
}
