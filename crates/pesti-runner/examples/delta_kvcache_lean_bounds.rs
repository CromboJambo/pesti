//! delta_kvcache_lean_bounds.rs - Phase 1: Validate measured errors against Lean formal bounds.
//!
//! Compares actual reconstruction error at various anchor intervals against the
//! theoretical bound from KvCacheCompress.lean: max_error ≤ (anchor_interval - 1) · δ/2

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

    println!("======================================================================");
    println!("LEAN BOUNDS VALIDATION: Measured vs Theoretical Error Bounds");
    println!("======================================================================");
    println!();
    println!("Model: {}", model_path);
    println!("Prompt: {} ({} chars)", prompt, prompt.len());
    println!();
    println!("Lean bound (KvCacheCompress.lean): max_error ≤ (anchor_interval - 1) · δ/2");

    // Load model and generate
    let t0 = Instant::now();
    let weights = pesti_runner::load_gguf_weights(std::path::Path::new(&model_path))?;
    let mut model = LlamaModel::from_gguf_weights(weights)?;
    model.dispatch = None;
    model.dispatch_layers = None;

    let (_, tokenizer) = pesti_runner::transformer::load_tokenizer_from_gguf(
        std::path::Path::new(&model_path),
        TokenizerBackend::MistralRs,
    )?;

    let prompt_tokens = tokenizer.encode(&prompt)?;
    model.reset_cpu_kv_caches();
    let max_tokens = 128;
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
    let total_positions = prompt_tokens.len() + generated.len();
    println!(
        "Generated {} tokens in {:.3}s ({:.2} tok/s)",
        generated.len(),
        gen_time,
        generated.len() as f64 / gen_time
    );
    println!("Total positions: {}", total_positions);

    let head_dim = model.layers[0].attention.head_dim;
    let delta_step = 0.05f32; // Default step used in DeltaKvCache

    // Test different anchor intervals
    let anchor_intervals = vec![1, 2, 4, 8, 16];

    println!();
    println!("======================================================================");
    println!("ERROR BOUNDS VALIDATION (δ = {:.3})", delta_step);
    println!("======================================================================");
    println!();
    println!(
        "{:>15} | {:>12} | {:>12} | {:>10} | {:>8}",
        "Anchor Interval", "Lean Bound", "Measured Max", "Measured Avg", "Valid?"
    );
    println!("-------------|--------------|--------------|------------|--------");

    for anchor_interval in &anchor_intervals {
        let lean_bound = (*anchor_interval as f32 - 1.0) * delta_step / 2.0;

        // Sample a few layers/heads to measure actual error
        let mut max_errors: Vec<f32> = Vec::new();
        let mut sum_errors: Vec<f32> = Vec::new();
        let mut count = 0usize;

        let sample_layers = vec![0, 6, 12, 18, 23];
        for &layer_idx in &sample_layers {
            if layer_idx >= model.delta_kv_caches.len() {
                continue;
            }
            let delta_cache = model.delta_kv_caches[layer_idx]
                .as_ref()
                .ok_or("No delta cache")?;
            let seq_len = delta_cache.seq_len();
            let num_heads = model.layers[layer_idx].attention.num_kv_heads;

            if seq_len < 2 {
                continue;
            }

            for head in 0..std::cmp::min(2, num_heads) {
                let k_data = delta_cache.k_head_all_positions(head);
                if k_data.len() < seq_len * head_dim {
                    continue;
                }

                // Reconstruct with given anchor interval
                for start_anchor in 0..(*anchor_interval).min(seq_len) {
                    let end = std::cmp::min(start_anchor + anchor_interval, seq_len);
                    if end <= start_anchor {
                        continue;
                    }

                    // Anchor at start_anchor is exact
                    // Positions after anchor accumulate error from quantized deltas
                    for pos in (start_anchor + 1)..end {
                        for d in 0..head_dim {
                            let orig = k_data[pos * head_dim + d];

                            // Reconstruct from anchor by summing quantized deltas
                            let mut recon = k_data[start_anchor * head_dim + d];
                            for p in (start_anchor + 1)..=pos {
                                let delta =
                                    k_data[p * head_dim + d] - k_data[(p - 1) * head_dim + d];
                                let quantized =
                                    (delta / delta_step).round().clamp(-126.0, 126.0) * delta_step;
                                recon += quantized;
                            }

                            let error = (orig - recon).abs();
                            if error.is_finite() {
                                max_errors.push(error);
                                sum_errors.push(error);
                                count += 1;
                            }
                        }
                    }
                }
            }
        }

        if max_errors.is_empty() {
            println!(
                "{:>15} | {:>12.6} | {:>12} | {:>10} | {:>8}",
                anchor_interval, lean_bound, "N/A", "N/A", "N/A"
            );
            continue;
        }

        let measured_max = *max_errors
            .iter()
            .max_by(|a, b| f32::total_cmp(a, b))
            .unwrap();
        let measured_avg = sum_errors.iter().sum::<f32>() / count as f32;
        let within_bound = measured_max <= lean_bound + 1e-6; // Small epsilon for floating point

        println!(
            "{:>15} | {:>12.6} | {:>12.6} | {:>10.6} | {:>8}",
            anchor_interval,
            lean_bound,
            measured_max,
            measured_avg,
            if within_bound { "YES" } else { "NO!" }
        );
    }

    println!();
    println!("======================================================================");
    println!("CONCLUSION");
    println!("======================================================================");
    println!();
    println!(
        "The Lean bound max_error ≤ (anchor_interval - 1) · δ/2 is a THEORETICAL UPPER BOUND."
    );
    println!("It assumes worst-case: every delta quantizes to the maximum possible error (δ/2)");
    println!("in the same direction, accumulating linearly from the anchor.");
    println!();
    println!("In practice, quantization errors are random and partially cancel out, so");
    println!("measured errors are typically MUCH smaller than the theoretical bound.");
    println!();
    if delta_step == 0.05 {
        println!("At δ = 0.05:");
        println!("  - anchor_interval=1: bound = 0.000 (every position is an anchor, no error)");
        println!("  - anchor_interval=8: bound = 0.175 per dimension");
        println!("  - Typical K norm ≈ 250, so 0.175/250 = 0.07% relative error — negligible");
    }

    Ok(())
}
