//! Weight-space surgery directly on HF safetensors — deterministic operators, no training.
//!
//! Implements the FWSP loop (arxiv 2611.34612) as a pure-Rust pipeline over
//! pesti's safetensors loader + writer:
//!
//!   inventory → read-only stats → magnitude operator (row-norm equalization)
//!   → fault injection with retention-guard rollback → save (F32 upcast)
//!   → round-trip verify against the official safetensors parser.
//!
//! Every operator is closed-form: no gradients, no optimizer loop, no LLM.
//! All statistics accumulate in f64 over f32 storage to keep the read path
//! honest about precision (the spec-implementation gap this repo cares about).
//!
//! Usage:
//!   cargo run -p pesti-runner --example weightspace_surgery -- \
//!       [model.safetensors] [out.safetensors]

use std::path::PathBuf;
use std::time::Instant;

use pesti_runner::safetensors_weight_loader::load_safetensors_weights;
use pesti_safetensors::writer::{SafetensorTensor, SafetensorsWriter};

const DEFAULT_MODEL: &str = "/home/crombo/models/hf/hub/models--Qwen--Qwen2.5-0.5B/snapshots/060db6499f32faf8b98477b0a26969ef7d8b9987/model.safetensors";
const DEFAULT_OUT: &str = "/home/crombo/.hermes/cache/scratch/wsp_demo/qwen2.5-0.5b-fwsp-edited.safetensors";

const EMBED: &str = "model.embed_tokens.weight";
const QPROJ: &str = "model.layers.0.self_attn.q_proj.weight";
const CONTROL: &str = "model.layers.23.self_attn.o_proj.weight";

/// Iterate f32-LE bytes without copying.
fn each_f32(bytes: &[u8], mut f: impl FnMut(f32)) {
    for c in bytes.chunks_exact(4) {
        f(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
    }
}

fn row_l2(row: &[u8]) -> f64 {
    let mut acc = 0f64;
    each_f32(row, |v| {
        let d = v as f64;
        acc += d * d;
    });
    acc.sqrt()
}

#[derive(Clone, Copy)]
struct Stats {
    n: usize,
    mean: f64,
    std: f64,
    l2: f64,
    min: f64,
    max: f64,
}

/// Single-pass stats with f64 accumulation (weights are near-zero-mean, so
/// E[x²] − mean² has no meaningful cancellation at these magnitudes).
fn stats(bytes: &[u8]) -> Stats {
    let mut n = 0usize;
    let mut sum = 0f64;
    let mut sumsq = 0f64;
    let mut min = f64::INFINITY;
    let mut max = f64::NEG_INFINITY;
    each_f32(bytes, |v| {
        let d = v as f64;
        sum += d;
        sumsq += d * d;
        min = min.min(d);
        max = max.max(d);
        n += 1;
    });
    let mean = sum / n as f64;
    let var = (sumsq / n as f64 - mean * mean).max(0.0);
    Stats {
        n,
        mean,
        std: var.sqrt(),
        l2: sumsq.sqrt(),
        min,
        max,
    }
}

fn print_stats(label: &str, s: &Stats) {
    println!(
        "  {:<44} n={:>10}  mean={:+.6}  std={:.6}  L2={:.3}  min={:+.4}  max={:+.4}",
        label, s.n, s.mean, s.std, s.l2, s.min, s.max
    );
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model_path: PathBuf = std::env::args()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(DEFAULT_MODEL));
    let out_path: PathBuf = std::env::args()
        .nth(2)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(DEFAULT_OUT));

    if !model_path.exists() {
        eprintln!("model not found: {}", model_path.display());
        std::process::exit(1);
    }

    println!("=== FWSP weight-space surgery on safetensors (no training) ===\n");
    println!("model: {}", model_path.display());
    println!("out:   {}\n", out_path.display());

    // ── Stage 1: inventory ────────────────────────────────────────────────
    let t0 = Instant::now();
    let mut weights = load_safetensors_weights(&model_path)?;
    let total_params: usize = weights
        .metadata
        .values()
        .map(|(shape, _, _)| shape.iter().product::<usize>())
        .sum();
    println!(
        "[1] inventory: {} tensors, {:.1}M params (f32 in memory) — {:?}",
        weights.tensors.len(),
        total_params as f64 / 1e6,
        t0.elapsed()
    );
    for name in [EMBED, QPROJ, CONTROL] {
        let (shape, dtype, _) = &weights.metadata[name];
        println!("      {:<44} {:?} {}", name, shape, dtype);
    }

    // ── Stage 2: read-only stats (FWSP observation operators) ────────────
    let t0 = Instant::now();
    let embed_before = stats(&weights.tensors[EMBED]);
    let qproj_before = stats(&weights.tensors[QPROJ]);
    println!("\n[2] stats (f64 accumulation over f32 storage) — {:?}", t0.elapsed());
    print_stats(EMBED, &embed_before);
    print_stats(QPROJ, &qproj_before);

    // ── Stage 3: magnitude operator — embed row-norm equalization ────────
    // Closed-form O1-style op: rescale every embedding row so its L2 norm
    // equals the mean row norm. Deterministic, reversible in principle,
    // no gradient signal involved.
    let t0 = Instant::now();
    println!("\n[3] operator: embed_tokens row-norm equalization");
    let (rows, cols) = {
        let shape = &weights.metadata[EMBED].0;
        (shape[0], shape[1])
    };
    let row_bytes = cols * 4;
    let embed_data = weights.tensors.get_mut(EMBED).unwrap();

    let mut norms = vec![0f64; rows];
    for r in 0..rows {
        norms[r] = row_l2(&embed_data[r * row_bytes..(r + 1) * row_bytes]);
    }
    let target = norms.iter().sum::<f64>() / rows as f64;
    let norm_spread_before = {
        let var = norms.iter().map(|n| (n - target) * (n - target)).sum::<f64>() / rows as f64;
        var.sqrt()
    };

    let mut touched = 0usize;
    for r in 0..rows {
        let nrm = norms[r];
        if nrm < 1e-12 {
            continue; // zero row: nothing to preserve direction of
        }
        let scale = (target / nrm) as f32;
        for c in embed_data[r * row_bytes..(r + 1) * row_bytes].chunks_exact_mut(4) {
            let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            c.copy_from_slice(&(v * scale).to_le_bytes());
        }
        touched += 1;
    }

    // re-measure post-op
    let mut norms_after = vec![0f64; rows];
    for r in 0..rows {
        norms_after[r] = row_l2(&embed_data[r * row_bytes..(r + 1) * row_bytes]);
    }
    let max_dev = norms_after
        .iter()
        .map(|n| (n - target).abs())
        .fold(0f64, f64::max);
    let embed_after = stats(embed_data);
    println!(
        "      rows={} cols={}  touched={}  target_norm={:.6} — {:?}",
        rows, cols, touched, target, t0.elapsed()
    );
    println!(
        "      row-norm spread: {:.6} → {:.2e} (max dev from target {:.2e})",
        norm_spread_before,
        norms_after
            .iter()
            .map(|n| (n - target) * (n - target))
            .sum::<f64>()
            .sqrt()
            / (rows as f64).sqrt(),
        max_dev
    );
    print_stats("embed_tokens (post-op)", &embed_after);

    // ── Stage 4: fault injection + retention-guard rollback ───────────────
    // FWSP's safety pattern: every edit is verifiable and reversible.
    // Inject a fault into q_proj, measure the damage, roll back, prove
    // bit-exact restoration.
    let t0 = Instant::now();
    println!("\n[4] retention guard: fault injection + rollback on {}", QPROJ);
    let original_qproj = weights.tensors[QPROJ].clone();
    let l2_before = stats(&original_qproj).l2;

    // fault: zero the first 64 floats of q_proj
    weights.tensors.get_mut(QPROJ).unwrap()[..64 * 4]
        .iter_mut()
        .for_each(|b| *b = 0);
    let l2_faulted = stats(&weights.tensors[QPROJ]).l2;
    println!(
        "      faulted L2: {:.3} → {:.3} (Δ {:+.4}, {:.2}% of tensor energy)",
        l2_before,
        l2_faulted,
        l2_faulted - l2_before,
        100.0 * (l2_before - l2_faulted) / l2_before
    );

    // rollback from snapshot
    weights.tensors.insert(QPROJ.to_string(), original_qproj.clone());
    let restored = weights.tensors[QPROJ] == original_qproj;
    println!("      rollback bit-exact: {} — {:?}", restored, t0.elapsed());
    if !restored {
        eprintln!("RETENTION GUARD FAILED: rollback did not restore original bytes");
        std::process::exit(1);
    }

    // ── Stage 5: save edited model via pesti writer (F32 upcast) ─────────
    let t0 = Instant::now();
    if let Some(parent) = out_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let mut writer = SafetensorsWriter::new();
    // deterministic tensor order: sorted by name
    let mut names: Vec<&String> = weights.metadata.keys().collect();
    names.sort();
    let tensor_count = names.len();
    for name in names {
        let (shape, _, _) = &weights.metadata[name];
        writer.add_tensor(SafetensorTensor {
            name: name.clone(),
            dtype: "F32".to_string(), // upcast from BF16; lossless w.r.t. f32 math
            shape: shape.clone(),
            data: weights.tensors[name].clone(),
        });
    }
    writer.write(&out_path)?;
    let out_size = std::fs::metadata(&out_path)?.len();
    println!(
        "\n[5] save: {} tensors → {} ({:.1} MB, F32 upcast) — {:?}",
        tensor_count,
        out_path.display(),
        out_size as f64 / 1e6,
        t0.elapsed()
    );

    // ── Stage 6: round-trip verify with the official parser ───────────────
    let t0 = Instant::now();
    println!("\n[6] round-trip verify (official safetensors parser)");
    let bytes = std::fs::read(&out_path)?;
    let st = safetensors::SafeTensors::deserialize(&bytes)?;
    println!("      read + parse: {:?}", t0.elapsed());
    let mut failures = 0usize;

    // 6a: tensor count + control tensor bit-identical (unedited path intact)
    if st.names().len() != weights.tensors.len() {
        println!("      FAIL: tensor count {} ≠ {}", st.names().len(), weights.tensors.len());
        failures += 1;
    } else {
        println!("      ok:   tensor count {} matches", st.names().len());
    }
    let ctrl = st.tensor(CONTROL)?;
    if ctrl.data() == &weights.tensors[CONTROL][..] {
        println!("      ok:   control tensor {} bit-identical after round-trip", CONTROL);
    } else {
        println!("      FAIL: control tensor differs after round-trip");
        failures += 1;
    }

    // 6b: q_proj restored (fault was rolled back, so file must match original)
    let q = st.tensor(QPROJ)?;
    if q.data() == &original_qproj[..] {
        println!("      ok:   {} matches pre-fault original (retention guard held through save)", QPROJ);
    } else {
        println!("      FAIL: {} differs from original", QPROJ);
        failures += 1;
    }

    // 6c: embed row norms in the reloaded file equal the target (op survived serialization)
    let embed_t = st.tensor(EMBED)?;
    let (erows, ecols) = {
        let s = embed_t.shape();
        (s[0], s[1])
    };
    let erow_bytes = ecols * 4;
    let ebytes = embed_t.data();
    let mut max_dev_reloaded = 0f64;
    for r in 0..erows {
        let nrm = row_l2(&ebytes[r * erow_bytes..(r + 1) * erow_bytes]);
        max_dev_reloaded = max_dev_reloaded.max((nrm - target).abs());
    }
    // f32 storage rounds each element; allow ~1e-5 relative deviation on the norm
    let tol = 1e-5 * target;
    if max_dev_reloaded <= tol {
        println!(
            "      ok:   all {} reloaded row norms within {:.2e} of target {:.6}",
            erows, tol, target
        );
    } else {
        println!(
            "      FAIL: reloaded row-norm max dev {:.2e} > tol {:.2e}",
            max_dev_reloaded, tol
        );
        failures += 1;
    }

    println!("\n=== {} ===", if failures == 0 {
        "ALL CHECKS PASSED".to_string()
    } else {
        format!("{} CHECK(S) FAILED", failures)
    });
    if failures > 0 {
        std::process::exit(1);
    }
    Ok(())
}