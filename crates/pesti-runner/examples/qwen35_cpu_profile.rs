//! Stage 5 profiling: where does the native Qwen3.5 CPU decode step spend time?
//!
//! Runs greedy free-run decode on a fixed prompt with per-op-class wall-clock
//! accumulation (`Qwen35NativeModel::forward_step_timed`) and prints a
//! breakdown to direct GPU dispatch effort (stage 5 of
//! docs/spec-qwen35-native-reference.md).
//!
//! Usage:
//!   cargo run --release -p pesti-runner --example qwen35_cpu_profile -- \
//!     ~/models/gguf/Qwen3.5-4B-BF16.gguf [n_steps]

use std::path::Path;
use std::time::Instant;

use pesti_runner::transformer::qwen35_native::{Qwen35NativeModel, StepTiming};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let gguf = args
        .get(1)
        .cloned()
        .unwrap_or_else(|| "/home/crombo/models/gguf/Qwen3.5-4B-BF16.gguf".into());
    let n_steps: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(16);

    // Same prompt as the stage 4 conformance run.
    let prompt = [760u32, 6511, 314, 9338, 369];

    eprintln!("loading {} ...", gguf);
    let t0 = Instant::now();
    let mut model = Qwen35NativeModel::from_gguf(Path::new(&gguf), 512).expect("load native model");
    eprintln!("loaded in {:.1}s", t0.elapsed().as_secs_f64());

    // Prompt pass (untimed — fills KV cache / GDN state).
    for &t in &prompt {
        model.forward_step(t);
    }

    // Warmup: 2 steps so first-touch page faults / allocator growth don't skew.
    let mut next = prompt[prompt.len() - 1];
    for _ in 0..2 {
        let (logits, _) = model.forward_step_timed(next);
        next = argmax(&logits);
    }

    // Timed free-run greedy decode.
    let mut total = StepTiming::default();
    let wall = Instant::now();
    for _ in 0..n_steps {
        let (logits, step) = model.forward_step_timed(next);
        total.accumulate(&step);
        next = argmax(&logits);
    }
    let wall_s = wall.elapsed().as_secs_f64();

    let n = total.total_ns().max(1) as f64;
    let per_step_ms = wall_s * 1000.0 / n_steps as f64;
    println!("\n=== Qwen3.5-4B native CPU decode profile ===");
    println!(
        "steps: {}   wall: {:.2}s   {:.2} ms/step   ({:.2} tok/s)",
        n_steps,
        wall_s,
        per_step_ms,
        n_steps as f64 / wall_s
    );
    println!(
        "\n{:<10} {:>12} {:>12} {:>8}",
        "class", "total ms", "ms/step", "share"
    );
    let rows = [
        ("FFN", total.ffn_ns),
        ("GDN", total.gdn_ns),
        ("attn", total.attn_ns),
        ("head", total.head_ns),
        ("norm", total.norm_ns),
        ("other", total.other_ns),
    ];
    for (name, ns) in rows {
        let f = ns as f64 / n;
        println!(
            "{:<10} {:>12.1} {:>12.3} {:>7.1}%",
            name,
            ns as f64 / 1e6,
            ns as f64 / 1e6 / n_steps as f64,
            f * 100.0
        );
    }
    println!(
        "{:<10} {:>12.1} {:>12.3} {:>7.1}%",
        "TOTAL",
        total.total_ns() as f64 / 1e6,
        per_step_ms,
        100.0
    );

    // Weight-traffic context: bytes touched per step vs measured time.
    let cfg = model.config();
    println!(
        "\ncontext: n_layer={} n_embd={} ffn={} vocab={}",
        cfg.n_layer, cfg.n_embd, cfg.ffn_dim, cfg.vocab_size
    );
}

fn argmax(logits: &[f32]) -> u32 {
    logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(i, _)| i as u32)
        .unwrap_or(0)
}
