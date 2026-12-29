//! Test anchor interval functionality with real model data.
//!
//! Compares reconstruction quality with and without periodic anchors at various intervals.
//! Usage: cargo run -p pesti-runner --features cuda --example delta_kvcache_anchor_test --release [-- <model_path>] [-- <prompt>] [-- <max_tokens>]

use pesti_runner::kernel::delta_kvcache::DeltaKvCache;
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
        "Explain how Rust ownership works.".to_string()
    };

    let max_tokens = if args.len() > 3 {
        args[3].parse().unwrap_or(128)
    } else {
        128
    };

    println!("Loading model: {}", model_path);
    let weights = pesti_runner::load_gguf_weights(std::path::Path::new(&model_path))?;
    let mut model = LlamaModel::from_gguf_weights(weights)?;
    let num_layers = model.config.num_layers;
    let head_dim = model.config.head_dim;
    let num_kv_heads = model.config.num_kv_heads;

    println!(
        "  Layers: {}, Head dim: {}, KV heads: {}",
        num_layers, head_dim, num_kv_heads
    );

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
    println!("  Prompt tokens: {}", prompt_tokens.len());

    // Reset KV caches and generate
    model.reset_cpu_kv_caches();
    let sampling_config = SamplingConfig {
        temperature: 0.7,
        top_p: 0.9,
        top_k: 40,
        seed: Some(42),
    };

    println!(
        "\nRunning inference with prompt: \"{}\"",
        &prompt[..std::cmp::min(40, prompt.len())]
    );
    let start = Instant::now();
    let generated = model.generate(
        &prompt_tokens,
        max_tokens,
        &sampling_config,
        &mut rand::rngs::StdRng::seed_from_u64(42),
        &[0],
    )?;
    let elapsed = start.elapsed();

    // Extract original K vectors from delta caches (these are the "ground truth")
    let layer_idx = 0;
    let head_idx = 0;
    let mut original_k_vectors: Vec<Vec<f32>> = Vec::new();

    if layer_idx < model.delta_kv_caches.len() {
        if let Some(delta_cache) = model.delta_kv_caches[layer_idx].as_ref() {
            let k_all = delta_cache.k_head_all_positions(head_idx);
            let seq_len = delta_cache.seq_len();
            for pos in 0..seq_len {
                let start = pos * head_dim;
                if start + head_dim <= k_all.len() {
                    original_k_vectors.push(k_all[start..start + head_dim].to_vec());
                }
            }
        } else {
            println!("Warning: No delta cache for layer {}", layer_idx);
        }
    }

    if original_k_vectors.is_empty() {
        eprintln!("No K vectors extracted");
        return Err("No K vectors extracted".into());
    }

    let seq_len = original_k_vectors.len();
    println!(
        "  Generated {} tokens in {:.2}s ({:.2} tok/s)",
        generated.len(),
        elapsed.as_secs_f64(),
        generated.len() as f64 / elapsed.as_secs_f64()
    );
    println!("  Total positions: {}", seq_len);

    // Test different anchor intervals
    let delta_step = 0.05;
    let test_intervals = vec![1usize, 2, 4, 8, 16];

    println!("\nAnchor Interval Validation (δ = {:.3})", delta_step);
    println!(
        "{:<18} {:<12} {:<12} {:<12} {:<10}",
        "Interval", "Anchors", "Max Error", "Avg Error", "In Bound?"
    );
    println!("{}", "-".repeat(64));

    for &interval in &test_intervals {
        // Create a new DeltaKvCache with this anchor interval
        let mut cache = DeltaKvCache::with_anchor_interval(
            1,
            head_dim,
            seq_len + 10,
            delta_step,
            delta_step,
            interval,
        );

        // Feed in the original K vectors (using zeros for V since we're only testing K)
        let zero_v = vec![0.0f32; head_dim];
        for pos in 0..seq_len {
            let k_vec = &original_k_vectors[pos]; // Use first layer as representative
            cache.append(k_vec, &zero_v)?;
        }

        // Measure reconstruction error vs original
        let mut max_errors = Vec::with_capacity(seq_len);
        let mut sum_errors = 0.0f32;

        for pos in 0..seq_len {
            let (recon_k, _) = cache.reconstruct_at(pos)?;
            let orig_k = &original_k_vectors[pos];

            // Compute max error across all dimensions for this position
            let mut pos_max_err = 0.0f32;
            for i in 0..head_dim {
                let err = (recon_k[i] - orig_k[i]).abs();
                if err > pos_max_err {
                    pos_max_err = err;
                }
                sum_errors += err;
            }
            max_errors.push(pos_max_err);
        }

        let measured_max = *max_errors
            .iter()
            .max_by(|a, b| f32::total_cmp(a, b))
            .unwrap();
        let measured_avg = sum_errors / (seq_len as f32 * head_dim as f32);

        // Theoretical bound: (interval - 1) * δ/2
        let lean_bound = if interval == 1 {
            0.0
        } else {
            (interval - 1) as f32 * delta_step / 2.0
        };

        let in_bound = measured_max <= lean_bound + 1e-6;
        let num_anchors = cache.num_anchors();

        println!(
            "{:<18} {:<12} {:<12.6} {:<12.6} {}",
            format!("A={}", interval),
            num_anchors,
            measured_max,
            measured_avg,
            if in_bound { "YES" } else { "NO!" }
        );

        // Show error distribution for this interval
        let mut errors_by_dist = std::collections::HashMap::new();
        for pos in 0..seq_len {
            let dist_from_anchor = if interval == 1 { 0 } else { pos % interval };
            let entry = errors_by_dist
                .entry(dist_from_anchor)
                .or_insert_with(Vec::new);
            entry.push(max_errors[pos]);
        }

        // Print error by distance from anchor (first few intervals)
        if interval <= 8 {
            println!("  Error by distance from anchor:");
            for dist in 0..std::cmp::min(interval, seq_len) {
                if let Some(errs) = errors_by_dist.get(&dist) {
                    let max_e = *errs.iter().max_by(|a, b| f32::total_cmp(a, b)).unwrap();
                    let avg_e = errs.iter().sum::<f32>() / errs.len() as f32;
                    println!(
                        "    dist={}: max={:.6}, avg={:.6} (n={})",
                        dist,
                        max_e,
                        avg_e,
                        errs.len()
                    );
                }
            }
        }
    }

    // Memory comparison
    println!("\nMemory Comparison:");
    let _channels = num_kv_heads * head_dim;
    let f32_bytes = 2 * seq_len * head_dim * 4;

    for &interval in &test_intervals {
        let mut cache = DeltaKvCache::with_anchor_interval(
            1,
            head_dim,
            seq_len + 10,
            delta_step,
            delta_step,
            interval,
        );
        let zero_v = vec![0.0f32; head_dim];
        for pos in 0..seq_len {
            let k_vec = &original_k_vectors[pos];
            cache.append(k_vec, &zero_v)?;
        }
        let current_bytes = cache.memory_bytes();
        let savings = ((f32_bytes as f32 - current_bytes as f32) / f32_bytes as f32) * 100.0;
        println!(
            "  A={:<3}: {:>8} bytes ({:.1}% of f32, {:.1}% saved)",
            interval,
            current_bytes,
            (current_bytes as f32 / f32_bytes as f32) * 100.0,
            savings
        );
    }

    println!("\nDone.");
    Ok(())
}
