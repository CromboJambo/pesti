//! delta_kvcache_real_validation.rs - Phase 0b: Validate DeltaKvCache with REAL model data.
//!
//! Loads a GGUF model, runs generation to populate the KV cache,
//! then extracts real K vectors and validates delta compression quality.
//!
//! Usage:
//!   cargo run -p pesti-runner --features cuda --example delta_kvcache_real_validation
//!   cargo run -p pesti-runner --features cuda --example delta_kvcache_real_validation -- <model_path> <prompt>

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
        "Write a Rust function that computes the Fibonacci sequence iteratively.".to_string()
    };

    println!("======================================================================");
    println!("KV Cache Compression - Phase 0b: REAL MODEL VALIDATION");
    println!("======================================================================");
    println!();
    println!("Model: {}", model_path);
    println!("Prompt: \"{}\"", prompt);

    // Load model
    let t0 = Instant::now();
    let weights = pesti_runner::load_gguf_weights(std::path::Path::new(&model_path))?;
    let mut model = LlamaModel::from_gguf_weights(weights)?;
    println!("Loaded model in {:.2}s", t0.elapsed().as_secs_f32());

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

    // Reset KV caches and generate
    model.reset_cpu_kv_caches();
    let max_tokens = if args.len() > 3 {
        args[3].parse().unwrap_or(64)
    } else {
        64
    };
    let sampling_config = SamplingConfig {
        temperature: 0.7,
        top_p: 0.9,
        top_k: 40,
        seed: Some(42),
    };

    let t1 = Instant::now();
    let generated = model.generate(
        &prompt_tokens,
        max_tokens,
        &sampling_config,
        &mut rand::rngs::StdRng::seed_from_u64(42),
        &[0],
    )?;
    let gen_time = t1.elapsed().as_secs_f64();

    println!(
        "Generated {} tokens in {:.3}s ({:.2} tok/s)",
        generated.len(),
        gen_time,
        generated.len() as f64 / gen_time
    );

    let decoded = tokenizer.decode(&generated)?;
    println!(
        "\nOutput (first 200 chars): {}",
        &decoded[..std::cmp::min(200, decoded.len())]
    );

    // Extract KV cache data from delta caches
    let total_positions = prompt_tokens.len() + generated.len();
    println!();
    println!("======================================================================");
    println!("EXTRACTING REAL KV CACHE DATA (from delta-encoded caches)");
    println!("======================================================================");
    println!(
        "Total positions: {} (prompt: {}, generated: {})",
        total_positions,
        prompt_tokens.len(),
        generated.len()
    );

    let n_layers = model.delta_kv_caches.len();
    if n_layers == 0 {
        return Err("No delta KV caches available".into());
    }

    println!("Layers with KV data: {}", n_layers);

    // Analyze representative layers (first, quarter, half, three-quarter, last)
    let sample_layers: Vec<usize> = if n_layers >= 5 {
        vec![
            0,
            n_layers / 4,
            n_layers / 2,
            3 * n_layers / 4,
            n_layers - 1,
        ]
    } else {
        (0..n_layers).collect()
    };

    let mut all_corr_values = Vec::new();
    let mut all_mean_deltas = Vec::new();
    let mut total_clips = 0usize;

    for &layer_idx in &sample_layers {
        let delta_cache = model.delta_kv_caches[layer_idx]
            .as_ref()
            .ok_or("No delta cache for layer")?;
        let seq_len = delta_cache.seq_len();
        let num_heads = model.layers[layer_idx].attention.num_kv_heads;
        let head_dim = model.layers[layer_idx].attention.head_dim;

        println!();
        println!("--- Layer {} ---", layer_idx);
        println!(
            "  Seq len: {}, Heads: {}, Head dim: {}",
            seq_len, num_heads, head_dim
        );
        println!(
            "  Total clips in this layer: {}",
            delta_cache.total_clipped()
        );
        total_clips += delta_cache.total_clipped();

        if seq_len < 2 {
            println!("  Insufficient sequence length for analysis");
            continue;
        }

        // Sample heads from this layer
        let sample_heads: Vec<usize> = if num_heads >= 3 {
            vec![0, num_heads / 2, num_heads - 1]
        } else {
            (0..num_heads).collect()
        };

        for &head in &sample_heads {
            if head >= num_heads {
                continue;
            }

            // Get reconstructed K vectors for all positions from delta cache
            let k_data = delta_cache.k_head_all_positions(head);
            if k_data.len() < seq_len * head_dim {
                println!(
                    "  Head {}: insufficient data ({} expected, {} got)",
                    head,
                    seq_len * head_dim,
                    k_data.len()
                );
                continue;
            }

            // Reshape into [seq_len][head_dim]
            let mut k_vectors: Vec<Vec<f32>> = Vec::with_capacity(seq_len);
            for pos in 0..seq_len {
                let start = pos * head_dim;
                let k_vec = k_data[start..start + head_dim].to_vec();
                k_vectors.push(k_vec);
            }

            // Compute temporal correlation (cosine similarity of consecutive positions)
            let mut total_corr = 0.0f32;
            let mut count = 0;
            for t in 1..seq_len {
                let dot: f32 = k_vectors[t - 1]
                    .iter()
                    .zip(&k_vectors[t])
                    .map(|(a, b)| a * b)
                    .sum();
                let norm_prev: f32 = k_vectors[t - 1].iter().map(|x| x * x).sum::<f32>().sqrt();
                let norm_curr: f32 = k_vectors[t].iter().map(|x| x * x).sum::<f32>().sqrt();
                if norm_prev > 1e-8 && norm_curr > 1e-8 {
                    total_corr += dot / (norm_prev * norm_curr);
                    count += 1;
                }
            }
            let mean_corr = if count > 0 {
                total_corr / count as f32
            } else {
                0.0
            };
            all_corr_values.push(mean_corr);

            // Compute delta stats (absolute differences between consecutive positions)
            let mut deltas = Vec::new();
            for t in 1..seq_len {
                for d in 0..head_dim {
                    let diff = (k_vectors[t][d] - k_vectors[t - 1][d]).abs();
                    if diff.is_finite() {
                        deltas.push(diff);
                    }
                }
            }
            if !deltas.is_empty() {
                let mut sorted_deltas = deltas;
                sorted_deltas.sort_by(f32::total_cmp);
                let mean_delta = sorted_deltas.iter().sum::<f32>() / sorted_deltas.len() as f32;
                let median_delta = sorted_deltas[sorted_deltas.len() / 2];
                let p99_delta = sorted_deltas[(sorted_deltas.len() as f32 * 0.99) as usize];
                all_mean_deltas.push(mean_delta);

                println!("  Head {}:", head);
                println!("    Cosine sim (consecutive): {:.4}", mean_corr);
                println!(
                    "    Delta stats: mean={:.6}, median={:.6}, p99={:.6}",
                    mean_delta, median_delta, p99_delta
                );

                // Test delta compression at a few step sizes on the extracted data
                for &step in &[0.01, 0.025, 0.05] {
                    let mut test_cache = DeltaKvCache::new(1, head_dim, seq_len, step, step);
                    for pos in 0..seq_len {
                        let k = &k_vectors[pos];
                        test_cache.append(k, k).ok();
                    }

                    if let Ok((k_recon, _)) = test_cache.reconstruct_at(seq_len - 1) {
                        let k_true = &k_vectors[seq_len - 1];
                        let mut total_err = 0.0f32;
                        for d in 0..head_dim {
                            total_err += (k_recon[d] - k_true[d]).abs();
                        }
                        let mae = total_err / head_dim as f32;

                        // Attention perturbation with a random query
                        let mut rng_state = 42u64 + head as u64;
                        let mut rand_f32 = || -> f32 {
                            rng_state = rng_state
                                .wrapping_mul(6364136223846793005)
                                .wrapping_add(1442695040888963407);
                            ((rng_state >> 33) as f32) / (u64::MAX as f32)
                        };
                        let query: Vec<f32> =
                            (0..head_dim).map(|_| rand_f32() * 2.0 - 1.0).collect();
                        let scale = 1.0 / (head_dim as f32).sqrt();
                        let score_true: f32 = query
                            .iter()
                            .zip(k_true.iter())
                            .map(|(a, b)| a * b)
                            .sum::<f32>()
                            * scale;
                        let score_recon: f32 = query
                            .iter()
                            .zip(k_recon.iter())
                            .map(|(a, b)| a * b)
                            .sum::<f32>()
                            * scale;
                        let attn_perturb = (score_true - score_recon).abs();

                        println!(
                            "    step={:<6}: MAE={:.8}, attn_perturb={:.8}, clips={}",
                            step,
                            mae,
                            attn_perturb,
                            test_cache.total_clipped()
                        );
                    }
                }
            }
        }
    }

    // Summary statistics
    if !all_corr_values.is_empty() {
        let mean_corr = all_corr_values.iter().sum::<f32>() / all_corr_values.len() as f32;
        println!();
        println!("======================================================================");
        println!(
            "SUMMARY ({} sampled heads across {} layers)",
            all_corr_values.len(),
            sample_layers.len()
        );
        println!("======================================================================");
        println!("Mean consecutive cosine similarity: {:.4}", mean_corr);
        if !all_mean_deltas.is_empty() {
            let mean_delta = all_mean_deltas.iter().sum::<f32>() / all_mean_deltas.len() as f32;
            println!("Mean absolute delta (per dim): {:.6}", mean_delta);
        }
        println!(
            "Total clipped deltas across sampled layers: {}",
            total_clips
        );
    }

    // Memory comparison
    let avg_head_dim = 64; // Qwen2.5-0.5B default
    let avg_heads = if !model.layers.is_empty() {
        model
            .layers
            .iter()
            .map(|l| l.attention.num_kv_heads)
            .sum::<usize>()
            / model.layers.len()
    } else {
        1
    };
    let bytes_f32 = total_positions as f64 * avg_head_dim as f64 * 4.0;
    let bytes_delta_i8 = total_positions as f64 * avg_head_dim as f64 * 1.0;
    let total_kv_f32 = bytes_f32 * n_layers as f64 * avg_heads as f64 * 2.0;
    let total_kv_delta = bytes_delta_i8 * n_layers as f64 * avg_heads as f64 * 2.0;

    println!();
    println!("======================================================================");
    println!(
        "MEMORY COMPARISON (real model, {} positions)",
        total_positions
    );
    println!("======================================================================");
    println!("Full KV cache (all layers, all heads, K+V):");
    println!("  FP32:  {:>10.2} MB", total_kv_f32 / 1_000_000.0);
    println!("  Delta: {:>10.2} MB", total_kv_delta / 1_000_000.0);
    println!(
        "  Savings: {:.1}% ({:.2} MB)",
        (1.0 - total_kv_delta / total_kv_f32) * 100.0,
        (total_kv_f32 - total_kv_delta) / 1_000_000.0
    );

    println!();
    println!("======================================================================");
    println!("VALIDATION COMPLETE");
    println!("======================================================================");

    Ok(())
}
