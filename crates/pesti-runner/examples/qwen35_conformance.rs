//! Stage 4 conformance: pesti native Qwen3.5 forward vs llama.cpp (FFI).
//!
//! Two phases in separate processes — `LlamaRunner` leaks its model
//! allocation, so running both engines in one process would stack ~10 GB
//! (llama.cpp) + ~17 GB (native f32 weights) of resident memory:
//!
//! ```text
//! cargo run -p pesti-runner --release --example qwen35_conformance -- \
//!     <gguf> llama  <artifact.bin> [n_gen]
//! cargo run -p pesti-runner --release --example qwen35_conformance -- \
//!     <gguf> native <artifact.bin> [n_gen]
//! ```
//!
//! Phase `llama` greedy-decodes the fixed prompt through llama.cpp and writes
//! prompt tokens, generated tokens, and per-step logits to `artifact.bin`.
//! Phase `native` runs the pesti reference engine (free-run + teacher-forced
//! replay of the llama.cpp token sequence) and prints the agreement report.
//!
//! Gate (docs/spec-qwen35-native-reference.md stage 4): top-1 token agreement
//! ≥ 95% under teacher forcing, with logit correlation reported alongside.

use std::io::{Read, Write};
use std::path::Path;

use pesti_runner::llama::LlamaRunner;
use pesti_runner::transformer::qwen35_native::Qwen35NativeModel;

const PROMPT: &str = "The capital of France is";
const MAGIC: &[u8; 8] = b"P35CONF1";

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    assert!(
        args.len() >= 3,
        "usage: qwen35_conformance <gguf> <llama|native> <artifact.bin> [n_gen]"
    );
    let gguf = args[0].clone();
    let phase = args[1].as_str();
    let artifact = args[2].clone();
    let n_gen: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(64);

    match phase {
        "llama" => phase_llama(&gguf, &artifact, n_gen),
        "native" => phase_native(&gguf, &artifact),
        other => panic!("unknown phase '{other}' (want llama|native)"),
    }
}

// ---------------------------------------------------------------------------
// Phase 1: llama.cpp reference run
// ---------------------------------------------------------------------------

fn phase_llama(gguf: &str, artifact: &str, n_gen: usize) {
    println!("=== phase llama: {} ===", gguf);
    let runner = LlamaRunner::builder(gguf)
        .n_ctx(512)
        .n_gpu_layers(0) // CPU-only: deterministic conformance baseline
        .build()
        .expect("load model via llama.cpp");

    let info = runner.model_info();
    println!(
        "llama.cpp: n_layer={} n_embd={} n_head={} n_vocab={} rope={}",
        info.n_layer, info.n_embd, info.n_head, info.n_vocab, info.rope_type
    );

    // add_bos=false matches the GGUF metadata (tokenizer.ggml.add_bos_token=False).
    let prompt_tokens: Vec<u32> = runner
        .encode(PROMPT, false)
        .expect("encode prompt")
        .iter()
        .map(|t| t.0 as u32)
        .collect();
    println!(
        "prompt {:?} -> {} tokens {:?}",
        PROMPT,
        prompt_tokens.len(),
        prompt_tokens
    );
    let (_bos, eos, _nl) = runner.special_tokens();
    let eos_id: u32 = eos.0 as u32;
    println!("eos token = {eos_id}");

    runner.clear_kv_cache().expect("clear kv");

    // Prefill the whole prompt in one batch.
    use llama_cpp_2::llama_batch::LlamaBatch;
    use llama_cpp_2::token::LlamaToken;
    let mut prefill = LlamaBatch::new(prompt_tokens.len(), 1);
    for (i, tok) in prompt_tokens.iter().enumerate() {
        prefill
            .add(LlamaToken(*tok as i32), i as i32, &[0], true)
            .expect("add prompt token");
    }
    runner.decode(&mut prefill).expect("prefill decode");

    // Greedy loop recording the logits that produce each generated token.
    let mut gen_tokens: Vec<u32> = Vec::new();
    let mut all_logits: Vec<f32> = Vec::with_capacity(n_gen * info.n_vocab as usize);
    let mut last = runner
        .get_logits_ith((prompt_tokens.len() - 1) as i32)
        .expect("prefill logits");

    let mut decode_batch = LlamaBatch::new(1, 1);
    for step in 0..n_gen {
        let next = argmax(&last);
        gen_tokens.push(next);
        all_logits.extend_from_slice(&last);

        // Human-readable trace.
        let piece = runner
            .token_to_piece(LlamaToken(next as i32))
            .unwrap_or_default();
        println!("  step {step:2}: token {next} {:?}", piece);

        if next == eos_id {
            println!("EOS at step {step}; stopping early");
            break;
        }
        decode_batch.clear();
        decode_batch
            .add(
                LlamaToken(next as i32),
                (prompt_tokens.len() + step) as i32,
                &[0],
                true,
            )
            .expect("add decode token");
        runner.decode(&mut decode_batch).expect("decode step");
        last = runner.get_logits_ith(0).expect("step logits");
    }

    write_artifact(artifact, &prompt_tokens, eos_id, &gen_tokens, &all_logits);
    println!("wrote {} ({} gen tokens)", artifact, gen_tokens.len());
}

// ---------------------------------------------------------------------------
// Phase 2: pesti native run + comparison
// ---------------------------------------------------------------------------

fn phase_native(gguf: &str, artifact: &str) {
    println!("=== phase native: {} ===", gguf);
    let (prompt_tokens, eos, llama_tokens, llama_logits) = read_artifact(artifact);
    let n_gen = llama_tokens.len();
    let vocab = llama_logits.len() / n_gen.max(1);
    println!(
        "artifact: {} prompt tokens, {} gen tokens, vocab {}",
        prompt_tokens.len(),
        n_gen,
        vocab
    );

    let mut model = Qwen35NativeModel::from_gguf(Path::new(gguf), 512).expect("load native model");
    let cfg = model.config();
    println!(
        "native: n_layer={} n_embd={} vocab={} head_dim={} n_rot={} rope_base={}",
        cfg.n_layer, cfg.n_embd, cfg.vocab_size, cfg.head_dim, cfg.n_rot, cfg.rope_base
    );

    // --- divergence probe: trace the first prompt token layer by layer ---
    {
        model.reset();
        let (logits, trace) = model.forward_step_with_trace(prompt_tokens[0]);
        let nan_ct = logits.iter().filter(|v| v.is_nan()).count();
        let inf_ct = logits.iter().filter(|v| v.is_infinite()).count();
        let mut mx = f32::NEG_INFINITY;
        let mut mn = f32::INFINITY;
        for v in &logits {
            if *v > mx {
                mx = *v;
            }
            if *v < mn {
                mn = *v;
            }
        }
        println!(
            "probe token {}: logits nan={} inf={} min={:.3} max={:.3}",
            prompt_tokens[0], nan_ct, inf_ct, mn, mx
        );
        for (i, n) in trace.iter().enumerate() {
            let layer = i / 2;
            let sub = if i % 2 == 0 { "attn/gdn" } else { "ffn   " };
            println!("  layer {layer:2} {sub} |h| = {n:.4}");
        }
    }

    // --- free run: native generates its own continuation ---
    let t0 = std::time::Instant::now();
    let free = model.greedy_decode(&prompt_tokens, n_gen, Some(eos));
    let elapsed = t0.elapsed();
    println!(
        "native free-run: {} tokens in {:.1}s ({:.2} tok/s)",
        free.tokens.len(),
        elapsed.as_secs_f64(),
        free.tokens.len() as f64 / elapsed.as_secs_f64().max(1e-9)
    );

    let mut agree = 0usize;
    let mut first_div: Option<usize> = None;
    for s in 0..n_gen.min(free.tokens.len()) {
        if free.tokens[s] == llama_tokens[s] {
            agree += 1;
        } else if first_div.is_none() {
            first_div = Some(s);
        }
    }
    println!(
        "free-run top-1 agreement: {}/{}{}",
        agree,
        n_gen,
        match first_div {
            Some(d) => format!(" (first divergence at step {d})"),
            None => " (no divergence)".into(),
        }
    );

    // --- teacher-forced replay of the llama.cpp token sequence ---
    model.reset();
    let mut tf_agree = 0usize;
    let mut pearson_sum = 0.0f64;
    let mut pearson_min = f64::MAX;
    let mut cosine_min = f32::MAX as f64;
    let mut last: Vec<f32> = Vec::new();
    for &t in &prompt_tokens {
        last = model.forward_step(t);
    }
    for s in 0..n_gen {
        let llama_l = &llama_logits[s * vocab..(s + 1) * vocab];
        let (r, cos) = correlation(&last, llama_l);
        pearson_sum += r as f64;
        pearson_min = pearson_min.min(r as f64);
        cosine_min = cosine_min.min(cos as f64);
        if argmax_f32(&last) == llama_tokens[s] {
            tf_agree += 1;
        } else {
            println!(
                "  TF mismatch step {s}: native {} vs llama {}",
                argmax_f32(&last),
                llama_tokens[s]
            );
        }
        if s + 1 < n_gen {
            last = model.forward_step(llama_tokens[s]);
        }
    }

    println!(
        "teacher-forced top-1 agreement: {}/{} ({:.1}%)",
        tf_agree,
        n_gen,
        100.0 * tf_agree as f64 / n_gen as f64
    );
    println!(
        "logit pearson r: mean={:.4} min={:.4}; cosine min={:.4}",
        pearson_sum / n_gen as f64,
        pearson_min,
        cosine_min
    );

    let gate = tf_agree as f64 / n_gen as f64 >= 0.95;
    println!(
        "GATE (top-1 agreement ≥ 95%): {}",
        if gate { "PASS" } else { "FAIL" }
    );
    if !gate {
        std::process::exit(1);
    }
}

// ---------------------------------------------------------------------------
// Artifact I/O
// ---------------------------------------------------------------------------

fn write_artifact(path: &str, prompt: &[u32], eos: u32, tokens: &[u32], logits: &[f32]) {
    let mut f = std::fs::File::create(path).expect("create artifact");
    f.write_all(MAGIC).expect("write magic");
    f.write_all(&(prompt.len() as u32).to_le_bytes())
        .expect("w");
    for t in prompt {
        f.write_all(&t.to_le_bytes()).expect("w");
    }
    f.write_all(&eos.to_le_bytes()).expect("w");
    f.write_all(&(tokens.len() as u32).to_le_bytes())
        .expect("w");
    for t in tokens {
        f.write_all(&t.to_le_bytes()).expect("w");
    }
    let mut buf = Vec::with_capacity(logits.len() * 4);
    for v in logits {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    f.write_all(&buf).expect("w");
}

fn read_artifact(path: &str) -> (Vec<u32>, u32, Vec<u32>, Vec<f32>) {
    let mut buf = Vec::new();
    std::fs::File::open(path)
        .expect("open artifact")
        .read_to_end(&mut buf)
        .expect("read artifact");
    let mut off = 0usize;
    let mut magic = [0u8; 8];
    magic.copy_from_slice(&buf[off..off + 8]);
    off += 8;
    assert_eq!(&magic, MAGIC, "bad artifact magic");

    let read_u32s = |bytes: &[u8]| -> Vec<u32> {
        bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    };

    let n_prompt = read_u32s(&buf[off..off + 4])[0] as usize;
    off += 4;
    let prompt = read_u32s(&buf[off..off + n_prompt * 4]);
    off += n_prompt * 4;
    let eos = read_u32s(&buf[off..off + 4])[0];
    off += 4;
    let n_gen = read_u32s(&buf[off..off + 4])[0] as usize;
    off += 4;
    let tokens = read_u32s(&buf[off..off + n_gen * 4]);
    off += n_gen * 4;

    let logits: Vec<f32> = buf[off..]
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();

    (prompt, eos, tokens, logits)
}

// ---------------------------------------------------------------------------
// Metrics
// ---------------------------------------------------------------------------

fn argmax(logits: &[f32]) -> u32 {
    argmax_f32(logits)
}

fn argmax_f32(logits: &[f32]) -> u32 {
    let mut best = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best = i;
        }
    }
    best as u32
}

/// Pearson correlation + cosine similarity between two equal-length vectors.
fn correlation(a: &[f32], b: &[f32]) -> (f32, f32) {
    assert_eq!(a.len(), b.len());
    let n = a.len() as f64;
    let ma: f64 = a.iter().map(|v| *v as f64).sum::<f64>() / n;
    let mb: f64 = b.iter().map(|v| *v as f64).sum::<f64>() / n;
    let mut cov = 0.0f64;
    let mut va = 0.0f64;
    let mut vb = 0.0f64;
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (x, y) in a.iter().zip(b.iter()) {
        let (x, y) = (*x as f64, *y as f64);
        let dx = x - ma;
        let dy = y - mb;
        cov += dx * dy;
        va += dx * dx;
        vb += dy * dy;
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    let r = cov / (va.sqrt() * vb.sqrt()).max(1e-30);
    let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-30);
    (r as f32, cos as f32)
}
