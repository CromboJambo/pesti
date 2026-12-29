//! Native (pure-Rust) vs FFI (llama.cpp) CPU decode benchmark — A/B harness.
//!
//! Answers the PURE_RUST_INFERENCE.md success-criteria question with a real
//! number: how does the native transformer stack compare to the llama.cpp FFI
//! baseline on identical hardware, model, prompt, and greedy sampling?
//!
//! Both arms run CPU-only:
//!   - FFI:    LlamaRunnerBuilder::n_gpu_layers(0)
//!   - Native: model.dispatch = None (forces the CPU forward path even in
//!             cuda-enabled builds; quantized GEMM stays active via
//!             apply_quantized_weights wired in from_gguf_weights)
//!
//! Metrics per arm:
//!   - end-to-end tok/s  (wall time of the full generate() call)
//!   - prefill tok/s     (FFI: internal prompt_eval_ms; native: timed
//!                        max_tokens=0 pass, decomposed from total)
//!   - decode tok/s      (FFI: internal eval_ms; native: total − prefill)
//!
//! Usage:
//!   cargo run -p pesti-runner --features cuda --release --example benchmark_native_vs_ffi \
//!       [-- <model.gguf> <max_tokens> <prompt>]

use pesti_runner::llama::{LlamaRunnerBuilder, SamplingConfig as FfiSamplingConfig};
use pesti_runner::transformer::tokenizer::{TokenizerBackend, load_tokenizer_from_gguf};
use pesti_runner::{LlamaModel, load_gguf_weights};
use rand::SeedableRng;
use std::path::Path;
use std::time::Instant;

const DEFAULT_MODEL: &str = "/home/crombo/.cache/huggingface/hub/models--Qwen--Qwen2.5-Coder-1.5B-Instruct-GGUF/snapshots/f86cb2c1fa58255f8052cc32aeede1b7482d4361/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf";
const DEFAULT_PROMPT: &str = "Write a haiku about programming.";

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let model_path = args
        .get(1)
        .cloned()
        .unwrap_or_else(|| DEFAULT_MODEL.to_string());
    let max_tokens: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(64);
    let prompt = args
        .get(3)
        .cloned()
        .unwrap_or_else(|| DEFAULT_PROMPT.to_string());

    if !Path::new(&model_path).exists() {
        eprintln!("Model not found: {}", model_path);
        std::process::exit(1);
    }

    println!("=== PESTI native-vs-FFI CPU benchmark ===");
    println!("model:    {}", model_path);
    println!("prompt:   {:?}", prompt);
    println!("max_tok:  {}", max_tokens);
    println!(
        "cores:    {}",
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(0)
    );
    println!();

    // ─────────────────────────────────────────────────────────────────────
    // Arm 1: FFI (llama.cpp), CPU-only — skippable via PESTI_BENCH_NATIVE_ONLY=1
    // for clean native profiling / perf-regression runs (the FFI arm's load
    // phase and machine-load variance otherwise pollute native-only numbers).
    // ─────────────────────────────────────────────────────────────────────
    let native_only = std::env::var("PESTI_BENCH_NATIVE_ONLY").as_deref() == Ok("1");
    let mut ffi_decode_tps = 0.0f64;
    let mut ffi_prefill_tps = 0.0f64;
    let mut ffi_e2e_tps = 0.0f64;
    let mut ffi_gen = 0usize;
    let mut ffi_text = String::new();
    let mut ffi_ids: Vec<String> = Vec::new();
    if native_only {
        println!("--- FFI arm SKIPPED (PESTI_BENCH_NATIVE_ONLY=1) ---");
        println!();
    } else {
        println!("--- FFI arm (llama.cpp, n_gpu_layers=0) ---");
        let t0 = Instant::now();
        let runner = LlamaRunnerBuilder::new(&model_path)
            .n_gpu_layers(0)
            .build()
            .expect("FFI: failed to build LlamaRunner");
        println!("load: {:.2}s", t0.elapsed().as_secs_f64());

        let mut ffi_cfg = FfiSamplingConfig::greedy();
        ffi_cfg.max_tokens = 8; // warmup
        let _ = runner
            .generate(&prompt, &ffi_cfg)
            .expect("FFI: warmup generation failed");

        let mut ffi_cfg = FfiSamplingConfig::greedy();
        ffi_cfg.max_tokens = max_tokens as u32;
        let t_ffi = Instant::now();
        let ffi_result = runner
            .generate(&prompt, &ffi_cfg)
            .expect("FFI: generation failed");
        let ffi_wall = t_ffi.elapsed().as_secs_f64();

        ffi_gen = ffi_result.generated_tokens;
        ffi_decode_tps = if ffi_result.eval_ms > 0.0 {
            ffi_gen as f64 / (ffi_result.eval_ms / 1000.0)
        } else {
            0.0
        };
        ffi_prefill_tps = if ffi_result.prompt_eval_ms > 0.0 {
            ffi_result.prompt_tokens as f64 / (ffi_result.prompt_eval_ms / 1000.0)
        } else {
            0.0
        };
        ffi_e2e_tps = ffi_gen as f64 / ffi_wall;
        println!(
            "FFI: {} gen tokens | decode {:.2} tok/s (eval_ms={:.0}) | prefill {:.1} tok/s | e2e {:.2} tok/s",
            ffi_gen, ffi_decode_tps, ffi_result.eval_ms, ffi_prefill_tps, ffi_e2e_tps
        );
        println!(
            "FFI text: {:?}",
            &ffi_result.text[..ffi_result.text.floor_char_boundary(480)]
        );
        // Token IDs, not just text: text comparison conflates sampling divergence
        // with decoder rendering edges (mistral-rs decode vs llama.cpp detokenize
        // can differ on trailing fragments). Equal IDs + different text ⇒ decoders.
        // `tokens` includes the prompt; keep only the generated tail.
        let gen_start = ffi_result
            .tokens
            .len()
            .saturating_sub(ffi_result.generated_tokens);
        ffi_ids = ffi_result.tokens[gen_start..]
            .iter()
            .map(|t| t.to_string())
            .collect();
        ffi_text = ffi_result.text.clone();
        println!("FFI tokens: {:?}", &ffi_result.tokens[gen_start..]);
        println!();
    }

    // ─────────────────────────────────────────────────────────────────────
    // Arm 2: Native pure-Rust stack, CPU-only
    // ─────────────────────────────────────────────────────────────────────
    println!("--- Native arm (pure Rust, dispatch=None) ---");
    let t0 = Instant::now();
    let weights = load_gguf_weights(Path::new(&model_path)).expect("Native: weight load failed");
    let mut model = LlamaModel::from_gguf_weights(weights).expect("Native: model build failed");
    // Force the CPU path: from_gguf_weights defaults dispatch to Some(...)
    // even in cpu-only intent; null it (and dispatch_layers) so every op
    // routes through forward_layers_with_cache.
    model.dispatch = None;
    #[cfg(feature = "cuda")]
    {
        model.dispatch_layers = None;
    }
    println!("load: {:.2}s", t0.elapsed().as_secs_f64());

    let (tok_cfg, tokenizer) =
        load_tokenizer_from_gguf(Path::new(&model_path), TokenizerBackend::MistralRs)
            .expect("Native: tokenizer load failed");
    // Mirror llama.cpp's EOS stopping: pass all declared special token IDs
    // (EOS + BOS + padding) so native halts where FFI's is_eog() would fire.
    // For Qwen2.5 instruct models, the model generates <|im_end|> (151643,
    // which is also bos_token_id/padding_token_id) — not just <|endoftext|>
    // (151645, the declared eos_token_id). Found via Qwen2.5-3B breadth test.
    let stop_tokens = tok_cfg.eog_token_ids();
    let prompt_tokens = tokenizer.encode(&prompt).expect("Native: encode failed");
    println!("prompt tokens (native tokenizer): {}", prompt_tokens.len());

    let sampling = pesti_runner::transformer::SamplingConfig {
        temperature: 0.0, // greedy → argmax path
        top_p: 1.0,
        top_k: 0,
        seed: Some(42),
    };

    // Warmup (8 tokens, unmeasured)
    let mut rng = rand::rngs::StdRng::seed_from_u64(42);
    model
        .generate(&prompt_tokens, 8, &sampling, &mut rng, &stop_tokens)
        .expect("Native: warmup failed");

    // Prefill-only pass (max_tokens=0 runs prefill, returns empty) — gives a
    // native prefill estimate so decode can be decomposed from total.
    let mut rng = rand::rngs::StdRng::seed_from_u64(42);
    let t_prefill = Instant::now();
    model
        .generate(&prompt_tokens, 0, &sampling, &mut rng, &stop_tokens)
        .expect("Native: prefill-only pass failed");
    let native_prefill_s = t_prefill.elapsed().as_secs_f64();

    // Timed full run
    let mut rng = rand::rngs::StdRng::seed_from_u64(42);
    let t_nat = Instant::now();
    let native_tokens = model
        .generate(
            &prompt_tokens,
            max_tokens,
            &sampling,
            &mut rng,
            &stop_tokens,
        )
        .expect("Native: generation failed");
    let native_wall = t_nat.elapsed().as_secs_f64();

    let native_gen = native_tokens.len();
    let native_decode_s = (native_wall - native_prefill_s).max(1e-9);
    let native_decode_tps = native_gen as f64 / native_decode_s;
    let native_prefill_tps = prompt_tokens.len() as f64 / native_prefill_s.max(1e-9);
    let native_e2e_tps = native_gen as f64 / native_wall;

    println!(
        "Native: {} gen tokens | decode {:.2} tok/s (decomposed) | prefill {:.1} tok/s | e2e {:.2} tok/s",
        native_gen, native_decode_tps, native_prefill_tps, native_e2e_tps
    );
    let native_text = tokenizer
        .decode(&native_tokens)
        .expect("Native: decode failed");
    println!(
        "Native text: {:?}",
        &native_text[..native_text.floor_char_boundary(480)]
    );
    println!("Native tokens: {:?}", native_tokens);
    println!();

    // ─────────────────────────────────────────────────────────────────────
    // Summary
    // ─────────────────────────────────────────────────────────────────────
    if native_only {
        println!("=== NATIVE-ONLY SUMMARY ===");
        println!("decode tok/s:  NATIVE {:.2}", native_decode_tps);
        println!("prefill tok/s: NATIVE {:.1}", native_prefill_tps);
        println!("e2e tok/s:     NATIVE {:.2}", native_e2e_tps);
    } else {
        let ratio = if ffi_decode_tps > 0.0 {
            native_decode_tps / ffi_decode_tps
        } else {
            0.0
        };
        println!("=== A/B SUMMARY (CPU, greedy) ===");
        println!(
            "decode tok/s:  FFI {:.2}  |  NATIVE {:.2}  |  ratio native/ffi {:.3}",
            ffi_decode_tps, native_decode_tps, ratio
        );
        println!(
            "prefill tok/s: FFI {:.1}  |  NATIVE {:.1}",
            ffi_prefill_tps, native_prefill_tps
        );
        println!(
            "e2e tok/s:     FFI {:.2}  |  NATIVE {:.2}",
            ffi_e2e_tps, native_e2e_tps
        );

        // Token-ID agreement is the conformance signal; text can differ even with
        // equal IDs because the two decoders (mistral-rs decode vs llama.cpp
        // detokenize) render token boundaries differently — measured 2026-12-28:
        // identical 64-token ID sequences still produced a text divergence at
        // char 307 from decoder rendering alone. Report both.
        let native_ids_s: Vec<String> = native_tokens.iter().map(|t| t.to_string()).collect();
        let ids_agree = ffi_ids == native_ids_s;
        println!(
            "token-ID agreement: {} ({} vs {} generated)",
            if ids_agree { "IDENTICAL" } else { "DIVERGE" },
            ffi_ids.len(),
            native_ids_s.len()
        );

        let common = native_text.len().min(ffi_text.len());
        let div = native_text
            .char_indices()
            .zip(ffi_text.char_indices())
            .position(|(a, b)| a.1 != b.1)
            .unwrap_or(common);
        // div == common does NOT mean "divergence at common" — it means no differing
        // char exists in the common span (texts equal, or one is a prefix of the
        // other). The old wording printed "first divergence at char {common}" for
        // that case, which read as a real divergence and produced phantom reports
        // (e.g. "char 307") in historical logs. State the three cases explicitly.
        if div < common {
            println!(
                "text agreement: DIVERGE at char {} (common prefix {:?}){}",
                div,
                &native_text[..native_text.floor_char_boundary(div.min(40))],
                if ids_agree {
                    "  <- IDs identical: decoder rendering difference, not sampling"
                } else {
                    ""
                }
            );
        } else if native_text.len() == ffi_text.len() {
            println!("text agreement: IDENTICAL ({} chars)", common);
        } else {
            println!(
                "text agreement: one text is a prefix of the other — common {} chars, FFI={} Native={}",
                common,
                ffi_text.len(),
                native_text.len()
            );
        }
    }
}
