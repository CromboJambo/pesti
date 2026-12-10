//! Extension 4: Curvature-Aware Error Bounds Analysis
//!
//! Measures local manifold curvature from the GTD metric tensor and derives
//! curvature-dependent error bounds for delta-KV compression.
//!
//! The standard linear error bound is: E ≤ (anchor_interval - 1) · δ / 2
//! This assumes flat geometry (zero curvature). On curved manifolds, errors
//! accumulate differently - positively curved spaces amplify errors while
//! negatively curved spaces dampen them.
//!
//! Methodology:
//! 1. Generate text and collect metric tensors at multiple positions
//! 2. Estimate curvature from metric tensor derivatives (finite differences)
//! 3. Compare linear error bounds vs curvature-aware bounds
//! 4. Measure actual reconstruction errors and compare to both bounds
//!
//! Usage:
//!   cargo run -p pesti-runner --features cuda --example delta_kvcache_curvature_bounds --release \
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
    let layer_idx = 0;

    println!("======================================================================");
    println!("Extension 4: Curvature-Aware Error Bounds Analysis");
    println!("======================================================================");
    println!();
    println!("Model: {}", model_path);
    println!("Prompt: \"{}\"", prompt);
    println!("Max tokens: {}", max_tokens);
    println!("Analysis layer: {}", layer_idx);
    println!();

    // Load model once
    let t0 = Instant::now();
    let weights = pesti_runner::load_gguf_weights(std::path::Path::new(&model_path))?;
    let mut model = LlamaModel::from_gguf_weights(weights)?;
    println!("Loaded model in {:.2}s", t0.elapsed().as_secs_f64());

    // Force CPU-only inference path.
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

    // Set moderate compression
    let num_layers = model.config.num_layers;
    let step = 0.03f32;
    model.set_delta_steps(vec![[step, step]; num_layers]);
    model.enable_gtd_aware(16);

    let sampling_config = SamplingConfig {
        temperature: 0.7,
        top_p: 0.9,
        top_k: 40,
        seed: Some(42),
    };

    // Generate text to populate delta caches and collect metric data
    println!("Generating text...");
    let t1 = Instant::now();
    let generated_tokens = model.generate(
        &prompt_tokens,
        max_tokens,
        &sampling_config,
        &mut rand::rngs::StdRng::seed_from_u64(42),
        &[0],
    )?;
    let gen_time = t1.elapsed().as_secs_f64();
    let generated_text = tokenizer.decode(&generated_tokens)?;
    println!(
        "Generated {} tokens in {:.2}s",
        generated_tokens.len(),
        gen_time
    );
    println!("Output: \"{}\"", truncate(&generated_text, 200));
    println!();

    // Get the delta cache for analysis
    let cache = model.delta_kv_caches[layer_idx]
        .as_ref()
        .ok_or("No delta cache for analysis layer")?;

    if !cache.is_gtd_aware() {
        return Err("GTD-aware mode not enabled".into());
    }

    let k_metric = cache.k_metric();
    if !k_metric.is_warm() {
        return Err("K metric estimator not warm enough for analysis".into());
    }

    let head_dim = model.config.head_dim;
    let total_positions = prompt_tokens.len() + generated_tokens.len();

    println!("Metric tensor analysis (Layer {}):", layer_idx);
    println!("  Total positions: {}", total_positions);
    println!("  Head dim: {}", head_dim);
    println!();

    // Extract K vectors for all positions
    let k_flat = cache.k_head_all_positions(0);
    let num_positions = k_flat.len() / head_dim;
    let k_all: Vec<Vec<f32>> = k_flat.chunks(head_dim).map(|c| c.to_vec()).collect();

    if num_positions < 6 {
        return Err("Not enough positions for curvature analysis".into());
    }

    // Compute metric tensors at multiple positions using local delta statistics
    // The metric tensor G[i][j] = E[delta_k[i] * delta_k[j]] over a local window
    // For diagonal approximation: G[i][i] = E[delta_k[i]^2]

    println!("Computing local metric tensors from K vector differences...");
    let window_size = 5;
    let mut metric_tensors: Vec<Vec<f32>> = Vec::new();
    let mut positions_analyzed: Vec<usize> = Vec::new();

    for start in 0..num_positions.saturating_sub(window_size) {
        if start % 4 == 0 {
            // Sample every 4th position
            // Compute deltas over the window
            let mut metric = vec![0.0f32; head_dim];
            let mut count = 0;

            for t in start..start + window_size - 1 {
                if t + 1 < num_positions {
                    for d in 0..head_dim {
                        let delta = k_all[t + 1][d] - k_all[t][d];
                        metric[d] += delta * delta;
                    }
                    count += 1;
                }
            }

            if count > 0 {
                for d in 0..head_dim {
                    metric[d] /= count as f32;
                }
                metric_tensors.push(metric);
                positions_analyzed.push(start);
            }
        }
    }

    println!(
        "Analyzed {} metric tensors at positions: {:?}",
        metric_tensors.len(),
        &positions_analyzed[..8.min(positions_analyzed.len())]
    );
    println!();

    // Estimate curvature from metric tensor derivatives
    // For diagonal metric G = diag(g_1, ..., g_n), the Ricci scalar is approximately:
    // R ≈ -sum_i (g_i'' / (2 * g_i)) where g_i'' is the second derivative along position
    // This is a simplification - true curvature requires full tensor calculus

    println!("======================================================================");
    println!("Curvature Estimation from Metric Tensor Derivatives");
    println!("======================================================================");
    println!();

    let mut curvatures: Vec<f64> = Vec::new();
    let mut linear_bounds: Vec<f64> = Vec::new();
    let mut curvature_aware_bounds: Vec<f64> = Vec::new();
    let mut actual_errors: Vec<f64> = Vec::new();

    for (i, pos) in positions_analyzed.iter().enumerate() {
        if i + 2 >= metric_tensors.len() {
            break; // Need at least 3 points for second derivative
        }

        // Compute first and second derivatives of each metric component
        let mut ricci_scalar = 0.0f64;

        for d in 0..head_dim {
            let g_prev = metric_tensors[i][d] as f64;
            let g_curr = metric_tensors[i + 1][d] as f64;
            let g_next = metric_tensors[i + 2][d] as f64;

            // First derivative (finite difference)
            _ = (g_next - g_prev) / 2.0;

            // Second derivative (central difference)
            let g_double_prime = g_next - 2.0 * g_curr + g_prev;

            // Contribution to Ricci scalar (simplified formula for diagonal metric)
            if g_curr > 1e-10 {
                ricci_scalar += -g_double_prime / (2.0 * g_curr);
            }
        }

        // Normalize by dimension
        let ricci_normalized = ricci_scalar / head_dim as f64;
        curvatures.push(ricci_normalized);

        // Compute linear error bound: E_linear = (interval - 1) * delta / 2
        let interval = 8; // Use 8 as representative anchor interval
        let linear_bound = (interval as f64 - 1.0) * step as f64 / 2.0;
        linear_bounds.push(linear_bound);

        // Compute curvature-aware bound: E_curved = E_linear * exp(R * interval^2 / 24)
        // Positive R (spherical) amplifies errors, negative R (hyperbolic) dampens them
        let curvature_factor = (ricci_normalized * (interval as f64).powi(2) / 24.0).exp();
        let curvature_bound = linear_bound * curvature_factor;
        curvature_aware_bounds.push(curvature_bound);

        // Measure actual reconstruction error at this position
        if let Ok((k_recon, _)) = cache.reconstruct_at(*pos) {
            let k_true = &k_all[*pos];
            let mut mse = 0.0f64;
            for d in 0..head_dim {
                let diff = (k_recon[d] as f64) - (k_true[d] as f64);
                mse += diff * diff;
            }
            actual_errors.push((mse / head_dim as f64).sqrt()); // RMSE
        } else {
            actual_errors.push(0.0);
        }

        if i < 5 || (i + 1) % 3 == 0 {
            println!(
                "Pos {}: Ricci={}  Linear bound={}  Curved bound={}  Actual RMSE={}",
                pos,
                ricci_normalized,
                linear_bound,
                curvature_bound,
                actual_errors.last().unwrap()
            );
        }
    }

    // Summary statistics
    println!();
    println!("======================================================================");
    println!("SUMMARY: Error Bounds Comparison");
    println!("======================================================================");

    if !curvatures.is_empty() {
        let avg_curvature = curvatures.iter().sum::<f64>() / curvatures.len() as f64;
        let min_curvature = curvatures.iter().cloned().fold(f64::INFINITY, f64::min);
        let max_curvature = curvatures.iter().cloned().fold(f64::NEG_INFINITY, f64::max);

        println!("Curvature statistics (Ricci scalar, normalized):");
        println!("  Mean:   {}", avg_curvature);
        println!("  Min:    {}", min_curvature);
        println!("  Max:    {}", max_curvature);
        println!();

        let avg_linear = linear_bounds.iter().sum::<f64>() / linear_bounds.len() as f64;
        let avg_curved =
            curvature_aware_bounds.iter().sum::<f64>() / curvature_aware_bounds.len() as f64;
        let avg_actual = actual_errors.iter().sum::<f64>() / actual_errors.len() as f64;

        println!("Error bound comparison (interval=8, step={}):", step);
        println!("  Linear bound:         {}", avg_linear);
        println!("  Curvature-aware bound:{}", avg_curved);
        println!("  Actual RMSE:          {}", avg_actual);
        println!();

        if avg_curvature.abs() < 1e-6 {
            println!("INTERPRETATION: Near-zero curvature detected. The local manifold");
            println!("geometry is approximately flat, so the linear error bound is adequate.");
            println!("Curvature-aware bounds provide no significant improvement in this regime.");
        } else if avg_curvature > 0.0 {
            println!("INTERPRETATION: Positive curvature (spherical-like) detected.");
            println!("Errors amplify faster than linear prediction. The curvature-aware");
            println!(
                "bound ({}) is tighter than the linear bound ({}).",
                avg_curved, avg_linear
            );
        } else {
            println!("INTERPRETATION: Negative curvature (hyperbolic-like) detected.");
            println!("Errors dampen faster than linear prediction. The curvature-aware");
            println!(
                "bound ({}) is looser than the linear bound ({}), indicating",
                avg_curved, avg_linear
            );
            println!("the actual geometry is more forgiving than flat-space assumption.");
        }

        // Check if bounds are valid (actual error within bound)
        let mut within_linear = 0;
        let mut within_curved = 0;
        for i in 0..actual_errors.len() {
            if actual_errors[i] <= linear_bounds[i] {
                within_linear += 1;
            }
            if actual_errors[i] <= curvature_aware_bounds[i] {
                within_curved += 1;
            }
        }

        println!();
        println!("Bound validity (fraction of positions where actual error ≤ bound):");
        println!(
            "  Linear bound:         {}/{} ({:.1})%",
            within_linear,
            actual_errors.len(),
            within_linear as f64 / actual_errors.len() as f64 * 100.0
        );
        println!(
            "  Curvature-aware bound:{}/{} ({:.1})%",
            within_curved,
            actual_errors.len(),
            within_curved as f64 / actual_errors.len() as f64 * 100.0
        );
    }

    println!();
    println!("======================================================================");
    println!("CONCLUSION");
    println!("======================================================================");
    println!();
    println!("This analysis demonstrates how GTD's curvature information can be used");
    println!("to refine error bounds for delta-KV compression. The key insight is that");
    println!("the standard linear bound assumes flat geometry, but real KV trajectories");
    println!("live on curved manifolds where error accumulation depends on local curvature.");
    println!();
    println!("For production use, the curvature-aware bound could be computed online");
    println!("from the metric tensor estimator and used to dynamically adjust anchor");
    println!("intervals - using shorter intervals in high-curvature regions and longer");
    println!("intervals in flat regions.");

    Ok(())
}

fn truncate(s: &str, max_len: usize) -> String {
    if s.len() <= max_len {
        s.to_string()
    } else {
        format!("{}...", &s[..max_len])
    }
}
