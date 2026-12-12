//! Stage 5a numerical + performance gate: device-resident f16 FFN/LM head vs
//! pure-CPU native decode on the same prompt.
//!
//! Runs greedy free-run decode twice in one process (CPU phase, then GPU
//! phase after attaching `Qwen35GpuFfn`) and reports top-1 token agreement
//! plus tok/s for each phase. BF16→f16 weight conversion is exact in the
//! normal range and cuBLAS hgemm accumulates in f32, so expected agreement
//! is ~100%; any divergence localizes to accumulation-order noise near
//! argmax ties.
//!
//! Usage:
//!   cargo run --release -p pesti-runner --features cuda --example qwen35_gpu_ffn_gate -- \
//!     ~/models/gguf/Qwen3.5-4B-BF16.gguf [n_steps]

use std::path::Path;
use std::time::Instant;

use pesti_runner::transformer::qwen35_native::Qwen35NativeModel;

#[cfg(not(feature = "cuda"))]
fn main() {
    eprintln!("this gate requires --features cuda");
    std::process::exit(1);
}

#[cfg(feature = "cuda")]
fn main() {
    use pesti_runner::kernel::qwen35_gpu_ffn::Qwen35GpuFfn;

    let args: Vec<String> = std::env::args().collect();
    let gguf = args
        .get(1)
        .cloned()
        .unwrap_or_else(|| "/home/crombo/models/gguf/Qwen3.5-4B-BF16.gguf".into());
    let n_steps: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(32);

    // Same prompt as the stage 4 conformance run.
    let prompt = [760u32, 6511, 314, 9338, 369];

    eprintln!("loading {} ...", gguf);
    let t0 = Instant::now();
    let mut model = Qwen35NativeModel::from_gguf(Path::new(&gguf), 512).expect("load native model");
    eprintln!("loaded in {:.1}s", t0.elapsed().as_secs_f64());

    // --- Phase 1: pure CPU ---
    let (cpu_tokens, cpu_secs) = greedy_decode(&mut model, &prompt, n_steps);
    let cpu_tps = n_steps as f64 / cpu_secs;
    println!(
        "\nCPU phase:  {:.2}s  ({:.2} tok/s, {:.1} ms/step)",
        cpu_secs,
        cpu_tps,
        cpu_secs * 1000.0 / n_steps as f64
    );

    // --- Attach device-resident f16 FFN + LM head ---
    let cfg = model.config();
    let t1 = Instant::now();
    let session = Qwen35GpuFfn::new(
        cfg.n_layer,
        cfg.n_embd,
        cfg.ffn_dim,
        cfg.vocab_size,
        |li| model.layer_ffn(li),
        model.lm_head_weights(),
    )
    .expect("build GPU FFN session");
    eprintln!(
        "GPU weights uploaded in {:.1}s ({} MiB resident)",
        t1.elapsed().as_secs_f64(),
        session.resident_weight_bytes() / (1 << 20)
    );
    model.attach_gpu_ffn(session);

    // --- Phase 2: GPU FFN + head, CPU norms/attn/GDN ---
    let (gpu_tokens, gpu_secs) = greedy_decode(&mut model, &prompt, n_steps);
    let gpu_tps = n_steps as f64 / gpu_secs;
    println!(
        "GPU phase:  {:.2}s  ({:.2} tok/s, {:.1} ms/step)",
        gpu_secs,
        gpu_tps,
        gpu_secs * 1000.0 / n_steps as f64
    );

    // --- Gate: top-1 agreement ---
    let agree = cpu_tokens
        .iter()
        .zip(gpu_tokens.iter())
        .filter(|(a, b)| a == b)
        .count();
    let total = cpu_tokens.len().min(gpu_tokens.len());
    println!(
        "\ntop-1 agreement: {}/{} ({:.1}%)   speedup: {:.2}x",
        agree,
        total,
        100.0 * agree as f64 / total as f64,
        gpu_tps / cpu_tps
    );
    if agree < total {
        for (i, (a, b)) in cpu_tokens.iter().zip(gpu_tokens.iter()).enumerate() {
            if a != b {
                println!("  first divergence at step {}: cpu={} gpu={}", i, a, b);
                break;
            }
        }
    }
    println!("cpu tokens: {:?}", &cpu_tokens[..total.min(16)]);
    println!("gpu tokens: {:?}", &gpu_tokens[..total.min(16)]);

    // Stage 5a gate: >=95% top-1 agreement (expect ~100%).
    let pass = total > 0 && agree as f64 / total as f64 >= 0.95;
    println!("\ngate: {}", if pass { "PASS" } else { "FAIL" });
    if !pass {
        std::process::exit(1);
    }
}

#[cfg(feature = "cuda")]
fn greedy_decode(model: &mut Qwen35NativeModel, prompt: &[u32], n_steps: usize) -> (Vec<u32>, f64) {
    model.reset();
    // Untimed prompt pass; keep the last position's logits.
    let mut logits = Vec::new();
    for &t in prompt {
        logits = model.forward_step(t);
    }
    let wall = Instant::now();
    let mut tokens = Vec::with_capacity(n_steps);
    let mut next = argmax(&logits);
    for _ in 0..n_steps {
        tokens.push(next);
        logits = model.forward_step(next);
        next = argmax(&logits);
    }
    (tokens, wall.elapsed().as_secs_f64())
}

#[cfg(feature = "cuda")]
fn argmax(logits: &[f32]) -> u32 {
    logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(i, _)| i as u32)
        .unwrap_or(0)
}
