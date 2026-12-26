//! Tok/s benchmark for pesti-runner using real model generation.

use pesti_runner::transformer::tokenizer::{TokenizerBackend, load_tokenizer_from_gguf};
use pesti_runner::{LlamaModel, load_gguf_weights};
use rand::SeedableRng;
use std::path::Path;
use std::time::Instant;

fn main() {
    let model_path = "conformance-corpus/qwen2.5-0.5b-instruct-q4_k_m.gguf";

    if !Path::new(model_path).exists() {
        println!("Model not found at {}", model_path);
        std::process::exit(1);
    }

    println!("=== PESTI tok/s Benchmark ===");
    println!("Model: qwen2.5-0.5b-instruct-q4_k_m");
    println!();

    // Load model
    let t_load = Instant::now();
    let weights = load_gguf_weights(Path::new(model_path)).expect("Failed to load GGUF weights");
    let mut model = LlamaModel::from_gguf_weights(weights).expect("Failed to build model");
    println!("Model loaded in {:.2}s", t_load.elapsed().as_secs_f64());

    // Set up CUDA kernels for GPU acceleration
    #[cfg(feature = "cuda")]
    {
        use pesti_runner::kernel::cuda_bridge::get_bridge;
        let bridge = get_bridge();

        // Build and attach fused decode attention kernel using bridge's context/stream
        match pesti_runner::kernel::fused_decode_attention::build_fused_decode_attention_kernel(
            bridge.context().clone(),
            bridge.stream().clone(),
        ) {
            Ok(kernel) => {
                model.set_fused_decode_kernel(kernel);
                println!("Attached CUDA fused decode attention kernel");
            }
            Err(e) => {
                eprintln!("Warning: Failed to create fused decode kernel: {}", e);
            }
        }

        // Build and attach GPU RoPE kernel (eliminates CPU RoPE fallback)
        match pesti_runner::kernel::rope::CudaRopeKernelBuilder::new(
            bridge.context().clone(),
            bridge.stream().clone(),
        )
        .build()
        {
            Ok(rope_kernel) => {
                model.set_rope_kernel(std::sync::Arc::new(rope_kernel));
                println!("Attached CUDA RoPE kernel");
            }
            Err(e) => {
                eprintln!("Warning: Failed to create RoPE kernel: {}", e);
            }
        }
    }

    // Load tokenizer from GGUF file
    let (_config, tokenizer) =
        load_tokenizer_from_gguf(Path::new(model_path), TokenizerBackend::MistralRs)
            .expect("Failed to load tokenizer");

    // Benchmark prompt
    let prompt = "Write a haiku about programming.";
    let max_tokens = 16;

    // Tokenize
    let t_encode = Instant::now();
    let prompt_tokens = tokenizer.encode(prompt).expect("Failed to encode");
    println!(
        "Encoded {} tokens in {:.2}s",
        prompt_tokens.len(),
        t_encode.elapsed().as_secs_f64()
    );

    // Sampling config for greedy decoding (fastest, deterministic)
    let sampling = pesti_runner::transformer::SamplingConfig {
        temperature: 0.0,
        top_p: 1.0,
        top_k: 0,
        seed: Some(42),
    };

    // Warmup run (not measured)
    println!("Running warmup...");
    let mut rng = rand::rngs::StdRng::seed_from_u64(42);
    model
        .generate(&prompt_tokens, 8, &sampling, &mut rng, &[])
        .expect("Warmup generation failed");

    // Timed run
    println!("Running benchmark...");
    let t_gen = Instant::now();
    rng = rand::rngs::StdRng::seed_from_u64(42);
    let result_tokens = model
        .generate(&prompt_tokens, max_tokens, &sampling, &mut rng, &[151663])
        .expect("Generation failed");
    let gen_time = t_gen.elapsed().as_secs_f64();

    println!();
    println!("=== Results ===");
    println!(
        "Generated {} tokens in {:.2}s",
        result_tokens.len(),
        gen_time
    );

    if !result_tokens.is_empty() {
        let tok_per_sec = result_tokens.len() as f64 / gen_time;
        println!("Decode speed: {:.2} tok/s", tok_per_sec);
        println!("Avg time per token: {:.0}ms", 1000.0 / tok_per_sec);
    }

    // Decode output (tokenizer is optional — weights-only load paths have none)
    let generated_text = match model.tokenizer.as_ref() {
        Some(tok) => tok.decode(&result_tokens).expect("Failed to decode"),
        None => format!(
            "<no tokenizer attached; {} token ids: {:?}>",
            result_tokens.len(),
            &result_tokens[..result_tokens.len().min(16)]
        ),
    };
    println!();
    println!(
        "Output: {}",
        &generated_text[..generated_text.len().min(200)]
    );
}
