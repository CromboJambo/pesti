//! GTD-Aware Per-Dimension Quantization Validation
//!
//! Compares uniform vs metric-aware (per-dimension) quantization on real
//! KV cache data from Qwen2.5-0.5B inference.
//!
//! Hypothesis: Per-dimension steps derived from local metric diagonal
//! (second moment of deltas) will improve quality at same compression ratio
//! by allocating bits according to local manifold geometry.
//!
//! Reference: arXiv:2612.02345, Section 2.3

use pesti_runner::kernel::delta_kvcache::MetricEstimator;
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
        "Explain the concept of quantum entanglement in simple terms:".to_string()
    };

    println!("======================================================================");
    println!("GTD-Aware Per-Dimension Quantization Validation");
    println!("======================================================================");
    println!();
    println!("Model: {}", model_path);
    println!("Prompt: {}", prompt);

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

    // Extract KV cache data from delta caches
    let total_positions = prompt_tokens.len() + generated.len();
    println!();
    println!("======================================================================");
    println!("COMPARING UNIFORM VS METRIC-AWARE QUANTIZATION");
    println!("======================================================================");
    println!(
        "Total positions: {} (prompt: {}, generated: {})",
        total_positions,
        prompt_tokens.len(),
        generated.len()
    );

    let num_layers = model.delta_kv_caches.len();
    let mut uniform_mse_sum = 0.0f64;
    let mut metric_mse_sum = 0.0f64;
    let mut total_samples = 0usize;
    let mut layer_results = Vec::new();

    println!();
    // Test a subset of layers to stay within time budget
    let test_layers: Vec<usize> = (0..num_layers).step_by(3).collect();
    let head_to_test = 0;
    let uniform_step = if args.len() > 4 {
        args[4].parse().unwrap_or(0.02)
    } else {
        0.02f32
    };

    for layer_idx in &test_layers {
        if let Some(cache) = model.delta_kv_caches[*layer_idx].as_ref() {
            let seq_len = cache.seq_len();
            if seq_len < 10 {
                continue;
            }

            // Get num_heads and head_dim from the layer's attention config
            let num_heads = model.layers[*layer_idx].attention.num_kv_heads;
            let head_dim = model.layers[*layer_idx].attention.head_dim;

            // Extract K values for the test head across all positions
            let k_all_positions = cache.k_head_all_positions(head_to_test);
            if k_all_positions.len() < seq_len * head_dim {
                continue;
            }

            // Split into positions
            let mut positions: Vec<Vec<f32>> = Vec::with_capacity(seq_len);
            for pos in 0..seq_len {
                let start = pos * head_dim;
                positions.push(k_all_positions[start..start + head_dim].to_vec());
            }

            // Compute deltas between consecutive positions
            let mut deltas: Vec<Vec<f32>> = Vec::with_capacity(seq_len - 1);
            for t in 0..(seq_len - 1) {
                let delta: Vec<f32> = (0..head_dim)
                    .map(|i| positions[t + 1][i] - positions[t][i])
                    .collect();
                deltas.push(delta);
            }

            if deltas.is_empty() {
                continue;
            }

            // Build metric estimator from these deltas
            let mut estimator = MetricEstimator::new(head_dim).with_warmup(5);
            for delta in &deltas {
                estimator.update(delta);
            }

            // Test 1: Uniform quantization
            let mut layer_uniform_mse = 0.0f64;
            for delta in &deltas {
                for d in delta.iter() {
                    let code = ((*d / uniform_step + 0.5).floor()).clamp(-127.0, 127.0) as i8;
                    let recon = (code as f32) * uniform_step;
                    let err = (*d - recon) as f64;
                    layer_uniform_mse += err * err;
                }
            }

            // Test 2: Metric-aware per-dimension quantization
            let mut layer_metric_mse = 0.0f64;
            if let Some(steps) = estimator.get_steps(uniform_step) {
                for delta in &deltas {
                    for (i, d) in delta.iter().enumerate() {
                        let step = steps[i];
                        let code = ((*d / step + 0.5).floor()).clamp(-127.0, 127.0) as i8;
                        let recon = (code as f32) * step;
                        let err = (*d - recon) as f64;
                        layer_metric_mse += err * err;
                    }
                }
            } else {
                // Fallback to uniform if not warm
                layer_metric_mse = layer_uniform_mse;
            }

            let num_samples = (seq_len - 1) * head_dim;
            let avg_uniform = layer_uniform_mse / num_samples as f64;
            let avg_metric = layer_metric_mse / num_samples as f64;
            let std_cv = estimator.std_cv();

            uniform_mse_sum += layer_uniform_mse;
            metric_mse_sum += layer_metric_mse;
            total_samples += 1;

            println!(
                "Layer {:2}: seq={}, CV(σ)={:.3}, uniform_MSE={:.8}, metric_MSE={:.8}",
                layer_idx, seq_len, std_cv, avg_uniform, avg_metric
            );

            layer_results.push(serde_json::json!({
                "layer": layer_idx,
                "seq_len": seq_len,
                "std_cv": std_cv,
                "uniform_mse": avg_uniform,
                "metric_mse": avg_metric,
            }));
        }
    }

    let avg_uniform = if total_samples > 0 {
        uniform_mse_sum / (total_samples as f64 * 1000.0)
    } else {
        0.0
    };
    let avg_metric = if total_samples > 0 {
        metric_mse_sum / (total_samples as f64 * 1000.0)
    } else {
        0.0
    };
    let improvement = if avg_uniform > 0.0 {
        (avg_uniform - avg_metric) / avg_uniform * 100.0
    } else {
        0.0
    };

    println!();
    println!("=== RESULTS ===");
    println!("Layers tested: {}", total_samples);
    println!("Average uniform MSE: {:.8}", avg_uniform);
    println!("Average metric-aware MSE: {:.8}", avg_metric);
    println!("MSE improvement: {:.2}%", improvement);

    if improvement > 5.0 {
        println!();
        println!("✓ METRIC-AWARE QUANTIZATION SHOWS MEASURABLE IMPROVEMENT");
        println!("  Target was ≥5% MSE reduction — ACHIEVED");
    } else if improvement > 0.0 {
        println!();
        println!(
            "~ Metric-aware shows slight improvement ({:.2}%)",
            improvement
        );
        println!("  Below 5% target but in the right direction");
    } else {
        println!();
        println!("✗ No improvement from metric-aware quantization");
        println!("  Uniform steps are sufficient for this model/data");
    }

    // Save results to JSON
    let results = serde_json::json!({
        "test_id": "gtd_metric_aware_comparison",
        "date": "2026-12-06",
        "model": model_path,
        "prompt": prompt,
        "uniform_step": uniform_step,
        "layers_tested": total_samples,
        "avg_uniform_mse": avg_uniform,
        "avg_metric_mse": avg_metric,
        "mse_improvement_pct": improvement,
        "layer_results": layer_results,
        "conclusion": if improvement > 5.0 {
            "Metric-aware quantization shows significant improvement"
        } else if improvement > 0.0 {
            "Slight improvement from metric-aware quantization"
        } else {
            "No improvement from metric-aware quantization"
        }
    });

    let json = serde_json::to_string_pretty(&results)?;
    std::fs::write(
        "/home/crombo/projects/active/pesti/compression_results/gtd_metric_aware_comparison.json",
        &json,
    )?;

    println!();
    println!("Results saved to compression_results/gtd_metric_aware_comparison.json");
    Ok(())
}
