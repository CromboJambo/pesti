//! Qwen4-exp native load probe (stage 4e-ii wiring smoke).
//!
//! Loads the real UD-Q2_K_XL split set through [`load_qwen4exp_model`] and
//! runs a few teacher-forced decode steps, reporting per-step logits stats
//! and RSS. This is the seam the 4e-iii strata/master trace comparison will
//! hang off (LayerTrace sink).
//!
//! Usage: `cargo run -p pesti-runner --example qwen4exp_load_probe -- [path]`
//! Default path: `~/models/hf/hub/qwen4-35b-a3b-ud-q2-k-xl-00001-of-00002.gguf`.

use std::time::Instant;

use pesti_runner::transformer::qwen4exp_gguf::load_qwen4exp_model;
use pesti_runner::transformer::qwen4exp_model::{LayerTrace, Qwen4ExpState};

fn rss_kb() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    status
        .lines()
        .find_map(|l| l.strip_prefix("VmRSS:"))
        .and_then(|v| v.split_whitespace().next())
        .and_then(|v| v.parse().ok())
}

fn expand_tilde(p: &str) -> std::path::PathBuf {
    if let Some(rest) = p.strip_prefix("~/") {
        if let Ok(home) = std::env::var("HOME") {
            return std::path::PathBuf::from(home).join(rest);
        }
    }
    std::path::PathBuf::from(p)
}

fn main() {
    let path = std::env::args()
        .nth(1)
        .map(|p| expand_tilde(&p))
        .unwrap_or_else(|| {
            expand_tilde("~/models/hf/hub/qwen4-35b-a3b-ud-q2-k-xl-00001-of-00002.gguf")
        });

    let t0 = Instant::now();
    let model = match load_qwen4exp_model(&path) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("load failed: {e}");
            std::process::exit(1);
        }
    };
    let cfg = &model.cfg;
    let n_gdn = model.layers.iter().filter(|l| l.is_recr).count();
    println!(
        "loaded in {:.1}s (RSS {} MiB): {} layers ({} GDN / {} attn), \
         vocab {}, hc {}×{}, ple_layers {:?}",
        t0.elapsed().as_secs_f64(),
        rss_kb().unwrap_or(0) / 1024,
        cfg.n_layer,
        n_gdn,
        cfg.n_layer - n_gdn,
        cfg.vocab_size,
        cfg.hc_count,
        cfg.hc_low_rank,
        cfg.ple_layers,
    );

    // Teacher-forced steps on arbitrary valid token ids (tokenizer wiring is
    // a separate seam; the probe only needs finite, non-degenerate logits).
    let mut state = Qwen4ExpState::new(&model).expect("state");
    for (step, tok) in [11i64, 2083, 198].into_iter().enumerate() {
        let t1 = Instant::now();
        let mut traces: Vec<LayerTrace> = Vec::new();
        let out = match model.decode_step(&mut state, tok, Some(&mut traces)) {
            Ok(o) => o,
            Err(e) => {
                eprintln!("decode step {step} (token {tok}) failed: {e}");
                std::process::exit(1);
            }
        };
        let logits = out.logits.as_ref().expect("output_w loaded");
        let finite = logits.iter().all(|v| v.is_finite());
        let mut top: Vec<(usize, f32)> = logits.iter().enumerate().map(|(i, &v)| (i, v)).collect();
        top.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        let trunk_norm: f32 = out.trunk_final.iter().map(|v| v * v).sum::<f32>().sqrt();
        println!(
            "step {step} tok {tok:>5}: {:.2}s  argmax={} top3={:?}  finite={finite}  \
             trunk‖·‖={trunk_norm:.3}  RSS {} MiB",
            t1.elapsed().as_secs_f64(),
            top[0].0,
            &top[..3]
                .iter()
                .map(|(i, v)| (*i, format!("{v:.3}")))
                .collect::<Vec<_>>(),
            rss_kb().unwrap_or(0) / 1024,
        );
        if !finite {
            eprintln!("NON-FINITE LOGITS at step {step}");
            std::process::exit(1);
        }
    }
    println!("probe OK");
}
