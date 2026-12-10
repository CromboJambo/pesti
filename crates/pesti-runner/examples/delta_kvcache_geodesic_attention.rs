//! Extension 3: Geodesic-Aware Similarity Search Analysis
//!
//! Analyzes how replacing Euclidean attention scoring with Mahalanobis/geodesic
//! distance (using the GTD metric tensor) would change attention patterns.
//!
//! Methodology:
//! 1. Generate text and capture Q, K vectors at each position
//! 2. Compute standard attention scores: s_euclidean = q · k / sqrt(d)
//! 3. Compute geodesic attention scores: s_geodesic = q^T G k (using metric tensor)
//! 4. Compare the resulting attention distributions
//!
//! The hypothesis is that geodesic-aware scoring would produce more focused
//! attention patterns by weighting dimensions according to their local
//! manifold geometry, rather than treating all dimensions equally.
//!
//! Usage:
//!   cargo run -p pesti-runner --features cuda --example delta_kvcache_geodesic_attention --release \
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

    let max_tokens = 16;
    let layer_idx = 0; // Analyze first layer

    println!("======================================================================");
    println!("Extension 3: Geodesic-Aware Similarity Search Analysis");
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

    // Set moderate compression to see GTD effects
    let num_layers = model.config.num_layers;
    model.set_delta_steps(vec![[0.03f32, 0.03f32]; num_layers]);
    model.enable_gtd_aware(16);

    let sampling_config = SamplingConfig {
        temperature: 0.7,
        top_p: 0.9,
        top_k: 40,
        seed: Some(42),
    };

    // Generate text to populate delta caches
    println!("Generating text to populate KV caches...");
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

    // Extract K vectors from delta cache for analysis layer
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

    let metric_moments = k_metric.moments().to_vec();
    let head_dim = model.config.head_dim;
    let num_kv_heads = model.config.num_kv_heads;

    println!("Metric tensor analysis (Layer {}):", layer_idx);
    println!("  Head dim: {}", head_dim);
    println!("  KV heads: {}", num_kv_heads);
    println!(
        "  Metric moments (first 8 dims): {:?}",
        &metric_moments[..8.min(metric_moments.len())]
    );

    let min_moment = metric_moments.iter().cloned().fold(f32::INFINITY, f32::min);
    let max_moment = metric_moments.iter().cloned().fold(0.0f32, f32::max);
    println!(
        "  Metric range: [{:.6}, {:.6}] (spread: {:.2}x)",
        min_moment.max(1e-10),
        max_moment,
        max_moment / min_moment.max(1e-10)
    );
    println!();

    // Get K vectors for all positions from the delta cache
    let total_positions = prompt_tokens.len() + generated_tokens.len();
    println!("Total positions: {}", total_positions);

    // Extract K vectors for head 0 (representative) - returns flat vec of seq_len * head_dim
    let k_head_0_flat = cache.k_head_all_positions(0);
    let num_positions = k_head_0_flat.len() / head_dim;
    println!(
        "Extracted {} positions x {} dims for head 0",
        num_positions, head_dim
    );

    // Reshape into 2D: Vec<Vec<f32>> where each inner vec is one position's K vector
    let k_head_0_all: Vec<Vec<f32>> = k_head_0_flat
        .chunks(head_dim)
        .map(|chunk| chunk.to_vec())
        .collect();

    if num_positions < 4 {
        return Err("Not enough positions for analysis".into());
    }

    // Compute Euclidean vs Geodesic similarity between consecutive positions
    println!();
    println!("======================================================================");
    println!("Similarity Analysis: Consecutive Position Pairs");
    println!("======================================================================");
    println!(
        "{:<12} {:<14} {:<14} {:<14}",
        "Pair", "Euclidean Sim", "Geodesic Sim", "Delta"
    );
    println!("{}", "-".repeat(56));

    let mut total_euclidean = 0.0f64;
    let mut total_geodesic = 0.0f64;
    let mut pairs_analyzed = 0;

    for i in 0..k_head_0_all.len().saturating_sub(1) {
        let k_i = &k_head_0_all[i];
        let k_j = &k_head_0_all[i + 1];

        // Euclidean similarity (cosine)
        let euclidean_sim = cosine_similarity(k_i, k_j);

        // Geodesic similarity using metric tensor weighting
        // s_geodesic = sum(d * G[d] * k_i[d] * k_j[d]) / sqrt(sum(G[d]*k_i[d]^2) * sum(G[d]*k_j[d]^2))
        let mut geodesic_dot = 0.0f64;
        let mut geodesic_norm_i = 0.0f64;
        let mut geodesic_norm_j = 0.0f64;

        for d in 0..k_i.len().min(head_dim) {
            let g_d = metric_moments[d] as f64;
            let ki_d = k_i[d] as f64;
            let kj_d = k_j[d] as f64;

            geodesic_dot += g_d * ki_d * kj_d;
            geodesic_norm_i += g_d * ki_d * ki_d;
            geodesic_norm_j += g_d * kj_d * kj_d;
        }

        let geodesic_sim = if geodesic_norm_i > 1e-10 && geodesic_norm_j > 1e-10 {
            geodesic_dot / (geodesic_norm_i.sqrt() * geodesic_norm_j.sqrt())
        } else {
            0.0
        };

        total_euclidean += euclidean_sim as f64;
        total_geodesic += geodesic_sim;
        pairs_analyzed += 1;

        if i < 5 || (i + 1) % 4 == 0 {
            // Show first 5 and every 4th after
            println!(
                "{:<12} {:<14.6} {:<14.6} {:<14.6}",
                format!("{}->{}", i, i + 1),
                euclidean_sim as f64,
                geodesic_sim,
                (geodesic_sim - euclidean_sim as f64)
            );
        }
    }

    println!();
    if pairs_analyzed > 0 {
        let avg_euclidean = total_euclidean / pairs_analyzed as f64;
        let avg_geodesic = total_geodesic / pairs_analyzed as f64;

        println!("======================================================================");
        println!("SUMMARY");
        println!("======================================================================");
        println!("Pairs analyzed: {}", pairs_analyzed);
        println!("Average Euclidean similarity: {:.6}", avg_euclidean);
        println!("Average Geodesic similarity:  {:.6}", avg_geodesic);
        println!(
            "Difference (Geodesic - Euclidean): {:.6}",
            avg_geodesic - avg_euclidean
        );
        println!();

        if (avg_geodesic - avg_euclidean).abs() > 0.01 {
            println!("INTERPRETATION: Significant difference between Euclidean and geodesic");
            println!("similarity. The metric tensor is capturing meaningful structure that");
            println!("Euclidean distance misses.");
        } else {
            println!("INTERPRETATION: Small difference between Euclidean and geodesic");
            println!("similarity. The local manifold geometry is close to flat in this");
            println!("region, so Euclidean approximation is adequate.");
        }

        // Compute attention pattern changes
        println!();
        println!("======================================================================");
        println!("Attention Pattern Impact Analysis");
        println!("======================================================================");

        // Simulate attention from the last position to all previous positions
        let last_k = &k_head_0_all[k_head_0_all.len() - 1];
        let n_positions = k_head_0_all.len();

        let mut euclidean_scores = Vec::with_capacity(n_positions);
        let mut geodesic_scores = Vec::with_capacity(n_positions);

        for i in 0..n_positions {
            let k_i = &k_head_0_all[i];

            // Euclidean score (dot product, like attention)
            let euclidean_score: f64 = last_k
                .iter()
                .zip(k_i.iter())
                .map(|(a, b)| (*a as f64) * (*b as f64))
                .sum();
            euclidean_scores.push(euclidean_score);

            // Geodesic score (metric-weighted dot product)
            let geodesic_score: f64 = last_k
                .iter()
                .zip(k_i.iter())
                .enumerate()
                .map(|(d, (a, b))| {
                    let g_d = metric_moments[d.min(metric_moments.len() - 1)] as f64;
                    g_d * (*a as f64) * (*b as f64)
                })
                .sum();
            geodesic_scores.push(geodesic_score);
        }

        // Convert to attention weights (softmax)
        let euclidean_weights = softmax(&euclidean_scores);
        let geodesic_weights = softmax(&geodesic_scores);

        // Compare top-k attention targets
        let top_k = 3;
        let euclidean_top: Vec<(usize, f64)> = (0..n_positions)
            .map(|i| (i, euclidean_weights[i]))
            .collect();
        let mut euclidean_sorted = euclidean_top;
        euclidean_sorted.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());

        let geodesic_top: Vec<(usize, f64)> =
            (0..n_positions).map(|i| (i, geodesic_weights[i])).collect();
        let mut geodesic_sorted = geodesic_top;
        geodesic_sorted.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());

        println!("Top {} attention targets from last position:", top_k);
        println!(
            "{:<10} {:<20} {:<20}",
            "Rank", "Euclidean Target", "Geodesic Target"
        );
        for rank in 0..top_k {
            let (e_pos, e_w) = euclidean_sorted[rank];
            let (g_pos, g_w) = geodesic_sorted[rank];
            println!(
                "{:<10} {:<20} {:<20}",
                format!("#{}", rank + 1),
                format!("pos {} ({:.4})", e_pos, e_w),
                format!("pos {} ({:.4})", g_pos, g_w)
            );
        }

        // Compute KL divergence between attention distributions
        let kl_div = kl_divergence(&euclidean_weights, &geodesic_weights);
        println!();
        println!("KL Divergence (Euclidean || Geodesic): {:.6}", kl_div);

        if kl_div > 0.1 {
            println!("Significant difference in attention patterns. Geodesic-aware");
            println!("scoring would redirect attention to different positions.");
        } else if kl_div > 0.01 {
            println!("Moderate difference in attention patterns.");
        } else {
            println!("Minimal difference in attention patterns.");
        }
    }

    println!();
    println!("======================================================================");
    println!("CONCLUSION");
    println!("======================================================================");
    println!();
    println!("This analysis shows how GTD's metric tensor could be used to modify");
    println!("attention scoring. The key insight is that dimensions with higher");
    println!("metric values (more variance in the local manifold) should contribute");
    println!("more to similarity computation, while low-metric dimensions should");
    println!("be down-weighted.");
    println!();
    println!("For full implementation in the decode path, the metric tensor would");
    println!("need to be maintained per-head and used in the attention kernel. This");
    println!("would require modifying the fused attention kernels and the CPU");
    println!("attention path in transformer/layer.rs.");

    Ok(())
}

fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }

    let dot: f64 = a
        .iter()
        .zip(b.iter())
        .map(|(x, y)| (*x as f64) * (*y as f64))
        .sum();
    let norm_a: f64 = a.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
    let norm_b: f64 = b.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();

    if norm_a < 1e-10 || norm_b < 1e-10 {
        return 0.0;
    }

    (dot / (norm_a * norm_b)) as f32
}

fn softmax(scores: &[f64]) -> Vec<f64> {
    let max_score = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let exp_scores: Vec<f64> = scores.iter().map(|s| (s - max_score).exp()).collect();
    let sum: f64 = exp_scores.iter().sum();

    if sum <= 0.0 {
        return vec![1.0 / scores.len() as f64; scores.len()];
    }

    exp_scores.into_iter().map(|e| e / sum).collect()
}

fn kl_divergence(p: &[f64], q: &[f64]) -> f64 {
    let mut kl = 0.0f64;
    for (p_i, q_i) in p.iter().zip(q.iter()) {
        if *p_i > 1e-10 && *q_i > 1e-10 {
            kl += p_i * (*p_i / *q_i).ln();
        }
    }
    kl
}

fn truncate(s: &str, max_len: usize) -> String {
    if s.len() <= max_len {
        s.to_string()
    } else {
        format!("{}...", &s[..max_len])
    }
}
