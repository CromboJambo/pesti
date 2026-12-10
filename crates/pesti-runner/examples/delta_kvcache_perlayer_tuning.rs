//! delta_kvcache_perlayer_tuning.rs - Phase 1: Per-layer step tuning validation.
//!
//! Compares uniform vs per-layer tuned delta steps on real model data.
//! Uses measured delta statistics to derive optimal per-layer steps.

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
        "Explain how Rust ownership and borrowing work with a practical example.".to_string()
    };

    println!("======================================================================");
    println!("PHASE 1: PER-LAYER STEP TUNING VALIDATION (real model data)");
    println!("======================================================================");
    println!();
    println!("Model: {}", model_path);
    println!("Prompt: {} ({} chars)", prompt, prompt.len());

    // Load model
    let t0 = Instant::now();
    let weights = pesti_runner::load_gguf_weights(std::path::Path::new(&model_path))?;
    let mut model = LlamaModel::from_gguf_weights(weights)?;
    println!("Loaded model in {:.2}s", t0.elapsed().as_secs_f32());

    // Force CPU-only inference
    model.dispatch = None;
    model.dispatch_layers = None;

    // Load tokenizer
    let (_, tokenizer) = pesti_runner::transformer::load_tokenizer_from_gguf(
        std::path::Path::new(&model_path),
        TokenizerBackend::MistralRs,
    )?;

    // Tokenize and generate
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

    // Extract per-layer delta statistics to derive tuned steps
    let n_layers = model.delta_kv_caches.len();
    let head_dim = model.layers[0].attention.head_dim;

    println!();
    println!("======================================================================");
    println!("STEP 1: MEASURE PER-LAYER DELTA STATISTICS");
    println!("======================================================================");

    let mut layer_stats: Vec<(usize, f32, f32)> = Vec::new(); // (layer, mean_delta, p99_delta)

    for layer_idx in 0..n_layers {
        let delta_cache = model.delta_kv_caches[layer_idx]
            .as_ref()
            .ok_or("No delta cache")?;
        let seq_len = delta_cache.seq_len();
        let num_heads = model.layers[layer_idx].attention.num_kv_heads;

        if seq_len < 2 {
            continue;
        }

        // Sample first 2 heads for speed
        let mut all_deltas = Vec::new();
        for head in 0..std::cmp::min(2, num_heads) {
            let k_data = delta_cache.k_head_all_positions(head);
            if k_data.len() < seq_len * head_dim {
                continue;
            }
            for pos in 1..seq_len {
                for d in 0..head_dim {
                    let prev = k_data[(pos - 1) * head_dim + d];
                    let curr = k_data[pos * head_dim + d];
                    let delta = (curr - prev).abs();
                    if delta.is_finite() {
                        all_deltas.push(delta);
                    }
                }
            }
        }

        if all_deltas.is_empty() {
            continue;
        }

        all_deltas.sort_by(f32::total_cmp);
        let mean = all_deltas.iter().sum::<f32>() / all_deltas.len() as f32;
        let p99 = all_deltas[(all_deltas.len() as f32 * 0.99) as usize];

        layer_stats.push((layer_idx, mean, p99));
    }

    println!();
    println!("Layer | Mean Delta | P99 Delta");
    println!("------|------------|----------");
    for &(layer, mean, p99) in &layer_stats {
        if layer % 4 == 0 || layer == n_layers - 1 {
            println!("{:>5} |   {:.6}   |  {:.6}", layer, mean, p99);
        }
    }

    // Derive per-layer steps based on measured statistics
    // Strategy: step = k * mean_delta / 100 (target ~1% relative quantization)
    // But ensure range [-126*step, 126*step] covers p99 delta with safety margin
    let mut tuned_steps: Vec<f32> = Vec::new();
    for &(layer, mean_delta, p99) in &layer_stats {
        // Target: quantize with ~1% relative error on typical deltas
        let target_step = mean_delta * 0.01;
        // Ensure no clipping at p99 (with safety factor 2x)
        let max_step_no_clip = p99 * 2.0 / 126.0;
        // Use the smaller of the two (finer step wins for quality)
        let step = target_step.min(max_step_no_clip).max(0.001); // floor at 0.001
        tuned_steps.push(step);
    }

    println!();
    println!("======================================================================");
    println!("STEP 2: COMPRESSION QUALITY COMPARISON");
    println!("======================================================================");

    let uniform_step = 0.05; // Current default
    let mut total_mae_uniform = 0.0f32;
    let mut total_mae_tuned = 0.0f32;
    let mut total_clips_uniform = 0u64;
    let mut total_clips_tuned = 0u64;
    let mut comparisons = 0usize;

    // Compare on sampled layers/heads
    let sample_layers: Vec<usize> = (0..n_layers).step_by(3).collect();
    for &layer_idx in &sample_layers {
        let delta_cache = model.delta_kv_caches[layer_idx]
            .as_ref()
            .ok_or("No delta cache")?;
        let seq_len = delta_cache.seq_len();
        let num_heads = model.layers[layer_idx].attention.num_kv_heads;

        if seq_len < 2 {
            continue;
        }

        let tuned_step = tuned_steps.get(layer_idx).copied().unwrap_or(uniform_step);

        for head in 0..std::cmp::min(2, num_heads) {
            let k_data = delta_cache.k_head_all_positions(head);
            if k_data.len() < seq_len * head_dim {
                continue;
            }

            // Reconstruct with uniform step
            let mut recon_uniform = vec![0.0f32; seq_len * head_dim];
            for pos in 0..seq_len {
                for d in 0..head_dim {
                    if pos == 0 {
                        recon_uniform[pos * head_dim + d] = k_data[pos * head_dim + d];
                    } else {
                        let delta = k_data[pos * head_dim + d] - k_data[(pos - 1) * head_dim + d];
                        let quantized =
                            (delta / uniform_step).round().clamp(-126.0, 126.0) * uniform_step;
                        recon_uniform[pos * head_dim + d] =
                            recon_uniform[(pos - 1) * head_dim + d] + quantized;
                    }
                }
            }

            // Reconstruct with tuned step
            let mut recon_tuned = vec![0.0f32; seq_len * head_dim];
            for pos in 0..seq_len {
                for d in 0..head_dim {
                    if pos == 0 {
                        recon_tuned[pos * head_dim + d] = k_data[pos * head_dim + d];
                    } else {
                        let delta = k_data[pos * head_dim + d] - k_data[(pos - 1) * head_dim + d];
                        let quantized =
                            (delta / tuned_step).round().clamp(-126.0, 126.0) * tuned_step;
                        recon_tuned[pos * head_dim + d] =
                            recon_tuned[(pos - 1) * head_dim + d] + quantized;
                    }
                }
            }

            // Compute MAE and clips
            for pos in 1..seq_len {
                for d in 0..head_dim {
                    let orig = k_data[pos * head_dim + d];
                    total_mae_uniform += (orig - recon_uniform[pos * head_dim + d]).abs();
                    total_mae_tuned += (orig - recon_tuned[pos * head_dim + d]).abs();

                    let delta = k_data[pos * head_dim + d] - k_data[(pos - 1) * head_dim + d];
                    if delta.abs() > 126.0 * uniform_step {
                        total_clips_uniform += 1;
                    }
                    if delta.abs() > 126.0 * tuned_step {
                        total_clips_tuned += 1;
                    }
                    comparisons += 1;
                }
            }
        }
    }

    let mae_uniform = total_mae_uniform / comparisons as f32;
    let mae_tuned = total_mae_tuned / comparisons as f32;

    println!();
    println!("Metric              | Uniform (0.05)  | Per-Layer Tuned");
    println!("--------------------|-----------------|------------------");
    println!(
        "MAE per dim         | {:.8}        | {:.8}",
        mae_uniform, mae_tuned
    );
    println!(
        "Clipped deltas      | {}         | {}",
        total_clips_uniform, total_clips_tuned
    );

    if mae_tuned < mae_uniform {
        println!(
            "Improvement: {:.1}% reduction in MAE",
            (1.0 - mae_tuned / mae_uniform) * 100.0
        );
    } else if mae_uniform > 0.0 {
        println!(
            "Degradation: {:.1}% increase in MAE",
            (mae_tuned / mae_uniform - 1.0) * 100.0
        );
    } else {
        println!("Both are lossless at these steps");
    }

    // Memory comparison
    let total_kvs = n_layers as u64
        * model.layers[0].attention.num_kv_heads as u64
        * head_dim as u64
        * total_positions as u64
        * 2u64; // K+V
    let fp32_bytes = total_kvs * 4;
    let delta_uniform_bytes = (total_kvs / 4)
        + n_layers as u64
            * model.layers[0].attention.num_kv_heads as u64
            * head_dim as u64
            * 2u64
            * 4; // i8 deltas + FP32 anchors
    let savings_uniform = 1.0 - delta_uniform_bytes as f32 / fp32_bytes as f32;

    println!();
    println!(
        "Memory: FP32={:.2}MB, Delta(uniform)={:.2}MB, Savings={:.1}%",
        fp32_bytes as f32 / 1e6,
        delta_uniform_bytes as f32 / 1e6,
        savings_uniform * 100.0
    );

    // Show tuned steps for a few layers
    println!();
    println!("Tuned steps (sample):");
    for &(layer, mean, _) in &layer_stats {
        if layer % 4 == 0 || layer == n_layers - 1 {
            let step = tuned_steps.get(layer).copied().unwrap_or(0.0);
            println!(
                "  L{:>2}: mean_delta={:.6}, tuned_step={:.8}",
                layer, mean, step
            );
        }
    }

    println!();
    println!("======================================================================");
    println!("CONCLUSION");
    println!("======================================================================");
    if total_clips_uniform == 0 && mae_uniform < 0.001 {
        println!("Uniform step=0.05 is already near-lossless for this model/sequence.");
        println!("Per-layer tuning would provide marginal gains but adds complexity.");
        println!("RECOMMENDATION: Keep uniform steps for now; tune only if longer sequences or");
        println!("different models show clipping.");
    } else if total_clips_tuned < total_clips_uniform {
        println!(
            "Per-layer tuning reduces clipping by {} deltas.",
            total_clips_uniform - total_clips_tuned
        );
        println!("RECOMMENDATION: Implement per-layer step tuning.");
    } else {
        println!("No significant difference between uniform and tuned steps.");
    }

    Ok(())
}
