//! Stage 4e-iii conformance: pesti native Qwen4-exp vs llama.cpp (FFI),
//! teacher-forced on fixed token ids.
//!
//! Two phases in separate processes (LlamaRunner leaks its model allocation,
//! same reason as qwen35_conformance):
//!
//! ```text
//! cargo run -p pesti-runner --release --example qwen4exp_conformance -- \
//!     <gguf> llama  <artifact.bin>
//! cargo run -p pesti-runner --release --example qwen4exp_conformance -- \
//!     <gguf> native <artifact.bin>
//! ```
//!
//! Phase `llama` prefills a fixed token sequence through the vendored
//! llama.cpp (CPU-only, deterministic baseline) and writes per-position
//! logits to `artifact.bin`. Phase `native` replays the same ids through
//! [`load_qwen4exp_model`] + `decode_step` and prints the agreement report:
//! per-position top-1 match, Pearson r over the full vocab logit vector,
//! and max |Δlogit|.
//!
//! Numerical conformance only — no tokenizer involved (fixed ids feed both
//! engines identically), no sampling. Accumulation-order noise between
//! llama.cpp's batched prefill kernels and pesti's sequential GEMV path is
//! expected; the gate is top-1 agreement, correlation reported alongside.

use std::io::{Read, Write};
use std::path::Path;

use pesti_runner::llama::LlamaRunner;
use pesti_runner::transformer::qwen4exp_gguf::load_qwen4exp_model;
use pesti_runner::transformer::qwen4exp_model::{LayerTrace, Qwen4ExpState, phase_timing};

const MAGIC: &[u8; 8] = b"P4XCONF1";
/// Fixed teacher-forced sequence (arbitrary valid ids < vocab; includes no
/// special tokens — ple_eos is 248046).
const TOKENS: [u32; 6] = [11, 2083, 198, 752, 304, 617];

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    assert!(
        args.len() >= 3,
        "usage: qwen4exp_conformance <gguf> <llama|native> <artifact.bin>"
    );
    let gguf = args[0].clone();
    let phase = args[1].as_str();
    let artifact = args[2].clone();

    match phase {
        "llama" => phase_llama(&gguf, &artifact),
        "native" => phase_native(&gguf, &artifact),
        other => panic!("unknown phase '{other}' (want llama|native)"),
    }
}

// ---------------------------------------------------------------------------
// Phase 1: llama.cpp reference run (prefill, per-position logits)
// ---------------------------------------------------------------------------

fn phase_llama(gguf: &str, artifact: &str) {
    println!("=== phase llama: {} ===", gguf);
    let runner = LlamaRunner::builder(gguf)
        .n_ctx(512)
        .n_gpu_layers(0) // CPU-only: deterministic conformance baseline
        .build()
        .expect("load model via llama.cpp");

    runner.clear_kv_cache().expect("clear kv");

    // Prefill the whole fixed sequence in one batch; row i of the output
    // holds the logits at position i (causal — same math as sequential).
    use llama_cpp_2::llama_batch::LlamaBatch;
    use llama_cpp_2::token::LlamaToken;
    let mut prefill = LlamaBatch::new(TOKENS.len(), 1);
    for (i, tok) in TOKENS.iter().enumerate() {
        prefill
            .add(LlamaToken(*tok as i32), i as i32, &[0], true)
            .expect("add token");
    }
    runner.decode(&mut prefill).expect("prefill decode");

    let mut all_logits: Vec<f32> = Vec::with_capacity(TOKENS.len() * 65536);
    for i in 0..TOKENS.len() {
        let row = runner.get_logits_ith(i as i32).expect("position logits");
        println!(
            "  pos {i} tok {:>5}: vocab {} logit[0]={:.4}",
            TOKENS[i],
            row.len(),
            row.first().copied().unwrap_or(f32::NAN)
        );
        all_logits.extend_from_slice(&row);
    }

    write_artifact(artifact, &TOKENS, &all_logits);
    println!("wrote {} ({} positions)", artifact, TOKENS.len());
}

// ---------------------------------------------------------------------------
// Phase 2: pesti native replay + agreement report
// ---------------------------------------------------------------------------

fn phase_native(gguf: &str, artifact: &str) {
    println!("=== phase native: {} ===", gguf);
    let (tokens, llama_logits) = read_artifact(artifact);
    let n_pos = tokens.len();
    let vocab = llama_logits.len() / n_pos;
    println!("artifact: {} positions, vocab {}", n_pos, vocab);

    let model = load_qwen4exp_model(Path::new(gguf)).expect("load native model");
    assert_eq!(model.cfg.vocab_size, vocab, "artifact vocab != model vocab");
    println!(
        "native: {} layers, vocab {}, hc {}×{}",
        model.cfg.n_layer, model.cfg.vocab_size, model.cfg.hc_count, model.cfg.hc_low_rank
    );

    let mut state = Qwen4ExpState::new(&model).expect("state");
    let t0 = std::time::Instant::now();

    let mut agree = 0usize;
    let mut pearson_sum = 0.0f64;
    let mut pearson_min = f64::MAX;
    let mut max_delta = 0.0f32;
    // per-position layer traces for the master-activation bisect comparison
    let mut all_traces: Vec<Vec<LayerTrace>> = Vec::with_capacity(n_pos);

    for (i, &tok) in tokens.iter().enumerate() {
        let mut traces: Vec<LayerTrace> = Vec::new();
        let out = model
            .decode_step(&mut state, tok as i64, Some(&mut traces))
            .unwrap_or_else(|e| panic!("native decode pos {i}: {e}"));
        all_traces.push(traces);
        let logits = out.logits.as_ref().expect("output_w loaded");
        assert_eq!(logits.len(), vocab, "native vocab != artifact vocab");

        let llama_row = &llama_logits[i * vocab..(i + 1) * vocab];
        let (r, _cos) = correlation(logits, llama_row);
        pearson_sum += r as f64;
        pearson_min = pearson_min.min(r as f64);

        let native_arg = argmax(logits);
        let llama_arg = argmax(llama_row);
        let hit = native_arg == llama_arg;
        agree += hit as usize;

        // max |Δ| over the vocab (cheap two-pass, no alloc)
        for j in 0..vocab {
            let d = (logits[j] - llama_row[j]).abs();
            if d > max_delta {
                max_delta = d;
            }
        }

        println!(
            "  pos {i} tok {tok:>5}: native argmax={native_arg:>6} llama argmax={llama_arg:>6} \
             {} r={r:.6}",
            if hit { "MATCH" } else { "DIVERGE" },
        );
    }

    let elapsed = t0.elapsed();
    if std::env::var_os("PESTI_Q4_PHASE_TIMING").is_some() {
        eprintln!("phase timing (cumulative over {n_pos} steps):");
        for (name, secs) in phase_timing::report() {
            eprintln!(
                "  {name:<12} {secs:>8.3}s total  {:>7.3}s/step",
                secs / n_pos as f64
            );
        }
        eprintln!(
            "  {:<12} {:>8.3}s wall (phase sums exclude trace collection)",
            "wall",
            elapsed.as_secs_f64()
        );
    }
    if let Some(c) = model.expert_cache.as_ref() {
        let (h, m, ev, bytes) = c.stats();
        eprintln!(
            "expert cache: hits={h} misses={m} evictions={ev} resident={:.0}MB/{:.0}MB",
            bytes as f64 / 1e6,
            c.budget_bytes() as f64 / 1e6
        );
    }
    write_trace(&format!("{artifact}.trace"), &all_traces);
    let mean_r = pearson_sum / n_pos as f64;
    println!(
        "\nreport: top-1 agreement {agree}/{n_pos} ({:.1}%)  mean r={mean_r:.6}  min r={pearson_min:.6}  \
         max|Δlogit|={max_delta:.4}  ({:.1}s native)",
        100.0 * agree as f64 / n_pos as f64,
        elapsed.as_secs_f64(),
    );
    // Stage 5 gate (spec §7): teacher-forced top-1 ≥95% AND logit r ≥0.99.
    if agree * 100 >= 95 * n_pos && mean_r >= 0.99 {
        println!(
            "GATE: PASS — top-1 {:.1}% ≥ 95%, mean r={mean_r:.6} ≥ 0.99",
            100.0 * agree as f64 / n_pos as f64
        );
    } else {
        println!(
            "GATE: FAIL — top-1 {agree}/{n_pos} ({:.1}%), mean r={mean_r:.6}, min r={pearson_min:.6}",
            100.0 * agree as f64 / n_pos as f64
        );
        std::process::exit(1);
    }
}

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

fn argmax(v: &[f32]) -> usize {
    let mut best = 0usize;
    let mut bv = f32::NEG_INFINITY;
    for (i, &x) in v.iter().enumerate() {
        if x > bv {
            bv = x;
            best = i;
        }
    }
    best
}

/// Pearson correlation + cosine similarity between two logit vectors.
fn correlation(a: &[f32], b: &[f32]) -> (f32, f32) {
    let n = a.len().min(b.len());
    let (ma, mb): (f64, f64) = (
        a[..n].iter().map(|&x| x as f64).sum::<f64>() / n as f64,
        b[..n].iter().map(|&x| x as f64).sum::<f64>() / n as f64,
    );
    let (mut cov, mut va, mut vb, mut dot) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for i in 0..n {
        let (da, db) = (a[i] as f64 - ma, b[i] as f64 - mb);
        cov += da * db;
        va += da * da;
        vb += db * db;
        dot += a[i] as f64 * b[i] as f64;
    }
    let r = cov / (va.sqrt() * vb.sqrt()).max(1e-30);
    let na: f64 = a[..n].iter().map(|&x| x as f64 * x as f64).sum();
    let nb: f64 = b[..n].iter().map(|&x| x as f64 * x as f64).sum();
    let cos = dot / (na * nb).sqrt().max(1e-30);
    (r as f32, cos as f32)
}

/// Per-position layer trace dump for the master-activation bisect:
/// u32 n_pos; per pos: u32 n_layers; per layer: i32 il + three
/// length-prefixed f32 vectors (attn_input, ffn_input, trunk_after).
fn write_trace(path: &str, all_traces: &[Vec<LayerTrace>]) {
    let mut buf: Vec<u8> = Vec::new();
    buf.extend_from_slice(&(all_traces.len() as u32).to_le_bytes());
    for traces in all_traces {
        buf.extend_from_slice(&(traces.len() as u32).to_le_bytes());
        for t in traces {
            buf.extend_from_slice(&(t.il as i32).to_le_bytes());
            for v in [&t.attn_input, &t.ffn_input, &t.trunk_after] {
                buf.extend_from_slice(&(v.len() as u32).to_le_bytes());
                for x in v {
                    buf.extend_from_slice(&x.to_le_bytes());
                }
            }
        }
    }
    std::fs::File::create(path)
        .expect("create trace")
        .write_all(&buf)
        .expect("w");
    println!("wrote trace dump {path} ({} bytes)", buf.len());
}

fn write_artifact(path: &str, tokens: &[u32], logits: &[f32]) {
    let mut f = std::fs::File::create(path).expect("create artifact");
    f.write_all(MAGIC).expect("write magic");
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

fn read_artifact(path: &str) -> (Vec<u32>, Vec<f32>) {
    let mut buf = Vec::new();
    std::fs::File::open(path)
        .expect("open artifact")
        .read_to_end(&mut buf)
        .expect("read artifact");
    assert!(buf.starts_with(MAGIC), "bad artifact magic");
    let mut o = MAGIC.len();
    let n = u32::from_le_bytes(buf[o..o + 4].try_into().unwrap()) as usize;
    o += 4;
    let tokens: Vec<u32> = buf[o..o + 4 * n]
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    o += 4 * n;
    let logits: Vec<f32> = buf[o..]
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    (tokens, logits)
}
