//! delta_kvcache_rope_analysis.rs - Phase 1: Per-dimension delta analysis for RoPE-aware steps.
//!
//! Extracts real K vectors and computes per-dimension delta statistics to determine
//! whether RoPE-aware (per-dimension) step sizes would improve compression quality.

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
        "Explain how transformer attention mechanisms work.".to_string()
    };

    println!("======================================================================");
    println!("PHASE 1: RoPE-AWARE STEP SIZE ANALYSIS (real model data)");
    println!("======================================================================");
    println!();
    println!("Model: {}", model_path);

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
    println!(
        "Generated {} tokens in {:.3}s ({:.2} tok/s)",
        generated.len(),
        gen_time,
        generated.len() as f64 / gen_time
    );

    // Extract K vectors and compute per-dimension delta stats
    let total_positions = prompt_tokens.len() + generated.len();
    let n_layers = model.delta_kv_caches.len();
    if n_layers == 0 {
        return Err("No delta KV caches available".into());
    }

    // Sample a few layers and heads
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

    println!();
    println!("======================================================================");
    println!("PER-DIMENSION DELTA ANALYSIS");
    println!("======================================================================");

    // Collect per-dimension stats across all sampled heads/layers
    let head_dim = model.layers[0].attention.head_dim;
    let mut dim_deltas: Vec<Vec<f32>> = vec![Vec::new(); head_dim];

    for &layer_idx in &sample_layers {
        let delta_cache = model.delta_kv_caches[layer_idx]
            .as_ref()
            .ok_or("No delta cache")?;
        let seq_len = delta_cache.seq_len();
        let num_heads = model.layers[layer_idx].attention.num_kv_heads;

        if seq_len < 2 {
            continue;
        }

        for head in 0..num_heads {
            let k_data = delta_cache.k_head_all_positions(head);
            if k_data.len() < seq_len * head_dim {
                continue;
            }

            // Compute per-dimension deltas between consecutive positions
            for pos in 1..seq_len {
                for d in 0..head_dim {
                    let prev = k_data[(pos - 1) * head_dim + d];
                    let curr = k_data[pos * head_dim + d];
                    let delta = (curr - prev).abs();
                    if delta.is_finite() {
                        dim_deltas[d].push(delta);
                    }
                }
            }
        }
    }

    // Compute stats per dimension
    println!();
    println!("Dimension | Mean Delta | Median Delta | P99 Delta | RoPE θ (10000^(-2d/64))");
    println!("----------|------------|--------------|-----------|---------------------------");

    let mut dim_stats: Vec<(usize, f32, f32, f32)> = Vec::new();
    for d in 0..head_dim {
        if dim_deltas[d].is_empty() {
            continue;
        }
        let mut sorted = dim_deltas[d].clone();
        sorted.sort_by(f32::total_cmp);
        let mean = sorted.iter().sum::<f32>() / sorted.len() as f32;
        let median = sorted[sorted.len() / 2];
        let p99 = sorted[(sorted.len() as f32 * 0.99) as usize];

        // RoPE frequency for this dimension
        let theta = 10000f32.powf(-2.0 * d as f32 / head_dim as f32);

        dim_stats.push((d, mean, median, p99));

        if d < 8 || d >= head_dim - 4 {
            println!(
                "  {:>6}   |   {:.6}   |    {:.6}    |  {:.6}  |  {:.8}",
                d, mean, median, p99, theta
            );
        } else if d == 8 {
            println!("  ...     |    ...    |     ...      |   ...   |  ...");
        }
    }

    // Sort dimensions by mean delta to see the spread
    let mut sorted_by_delta = dim_stats.clone();
    sorted_by_delta.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());

    println!();
    println!("======================================================================");
    println!("DIMENSION SPREAD ANALYSIS");
    println!("======================================================================");
    let max_mean = sorted_by_delta[0].1;
    let min_mean = sorted_by_delta.last().map(|x| x.1).unwrap_or(0.0);
    let ratio = if min_mean > 0.0 {
        max_mean / min_mean
    } else {
        f32::MAX
    };

    println!(
        "Fastest dimension (highest mean delta): dim {} with mean={:.6}",
        sorted_by_delta[0].0, max_mean
    );
    println!(
        "Slowest dimension (lowest mean delta):  dim {} with mean={:.6}",
        sorted_by_delta.last().unwrap().0,
        min_mean
    );
    println!("Ratio (fast/slow): {:.2}x", ratio);

    // Top 5 and bottom 5 dimensions by delta magnitude
    println!();
    println!("Top 5 fastest-rotating dimensions:");
    for &(d, mean, _, _) in &sorted_by_delta[..5] {
        let theta = 10000f32.powf(-2.0 * d as f32 / head_dim as f32);
        println!("  dim {:>3}: mean_delta={:.6}, θ={:.8}", d, mean, theta);
    }
    println!();
    println!("Bottom 5 slowest-rotating dimensions:");
    for &(d, mean, _, _) in sorted_by_delta.iter().rev().take(5) {
        let theta = 10000f32.powf(-2.0 * d as f32 / head_dim as f32);
        println!("  dim {:>3}: mean_delta={:.6}, θ={:.8}", d, mean, theta);
    }

    // Compute what RoPE-aware steps would look like vs uniform
    println!();
    println!("======================================================================");
    println!("STEP SIZE COMPARISON: Uniform vs RoPE-Aware");
    println!("======================================================================");

    // Estimate K norm bound from data
    let mut k_norms = Vec::new();
    for &layer_idx in &sample_layers {
        if let Some(dc) = model.delta_kv_caches[layer_idx].as_ref() {
            let seq_len = dc.seq_len();
            if seq_len > 0 {
                let k_data = dc.k_head_all_positions(0);
                for pos in 0..std::cmp::min(seq_len, 10) {
                    let norm: f32 = (0..head_dim)
                        .map(|d| k_data[pos * head_dim + d].powi(2))
                        .sum::<f32>()
                        .sqrt();
                    if norm.is_finite() {
                        k_norms.push(norm);
                    }
                }
            }
        }
    }
    let k_norm_bound = if k_norms.is_empty() {
        1.0
    } else {
        let mut sorted = k_norms;
        sorted.sort_by(f32::total_cmp);
        sorted[(sorted.len() as f32 * 0.95) as usize] // 95th percentile
    };
    println!(
        "Estimated K norm bound (95th percentile): {:.4}",
        k_norm_bound
    );

    // Uniform step that prevents clipping at 128 positions with safety factor 2.0
    let max_seq = 128;
    let safety = 2.0;
    let uniform_step =
        2.0 * k_norm_bound * (std::f32::consts::PI / max_seq as f32) * safety / 126.0;
    println!("Uniform step (no-clip, n={}): {:.8}", max_seq, uniform_step);

    // RoPE-aware steps
    let rope_steps = pesti_runner::kernel::delta_kvcache::DeltaQuantizer::rope_aware_step_sizes(
        head_dim,
        k_norm_bound,
        safety,
    );
    println!("RoPE-aware steps (first 5): {:?}", &rope_steps[..5]);
    println!(
        "RoPE-aware steps (last 5):  {:?}",
        &rope_steps[head_dim - 5..]
    );
    let (min_idx, min_step) = rope_steps
        .iter()
        .enumerate()
        .min_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .unwrap();
    let (max_idx, max_step) = rope_steps
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .unwrap();
    println!("Min RoPE step: {:.8} (dim {})", min_step, min_idx);
    println!("Max RoPE step: {:.8} (dim {})", max_step, max_idx);

    let avg_rope_step: f32 = rope_steps.iter().sum::<f32>() / head_dim as f32;
    println!("Average RoPE step: {:.8}", avg_rope_step);
    let min_rope = rope_steps
        .iter()
        .cloned()
        .fold(f32::MAX, |m, x| if x < m { x } else { m });
    println!(
        "Uniform/Min-RoPE ratio: {:.2}x (uniform wastes this much precision on slow dims)",
        uniform_step / min_rope
    );

    println!();
    println!("======================================================================");
    println!("CONCLUSION");
    println!("======================================================================");
    if ratio > 2.0 {
        println!(
            "RoPE-aware steps would provide {:.1}x better precision distribution.",
            ratio
        );
        println!("RECOMMENDATION: Implement per-dimension step sizes.");
    } else {
        println!(
            "Dimension variation is modest ({:.1}x). Uniform steps are likely sufficient.",
            ratio
        );
        println!("RECOMMENDATION: Keep uniform steps for now; revisit with longer sequences.");
    }

    Ok(())
}
