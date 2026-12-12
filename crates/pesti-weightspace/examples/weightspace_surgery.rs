//! Weight-space surgery directly on HF safetensors — deterministic operators, no training.
//!
//! Implements the FWSP loop (arxiv 2611.34612) as a pure-Rust pipeline over
//! pesti's `WeightSpaceSession` (safetensors backend):
//!
//!   inventory → read-only stats → magnitude operator (row-norm equalization)
//!   → fault injection with retention-guard rollback → save (F32 upcast)
//!   → round-trip verify against the official safetensors parser.
//!
//! Every operator is closed-form: no gradients, no optimizer loop, no LLM.
//! All weight access goes through the session API — typed reads
//! (`read_tensor`), atomic edits (`apply_edits` / `write_tensor`), and
//! snapshot/rollback for the retention guard. Statistics accumulate in f64
//! over f32 storage (`compute_stat`) to keep the read path honest about
//! precision (the spec-implementation gap this repo cares about).
//!
//! Usage:
//!   cargo run -p pesti-weightspace --example weightspace_surgery -- \
//!       [model.safetensors] [out.safetensors]

use std::path::PathBuf;
use std::time::Instant;

use pesti_weightspace::stats::StatType;
use pesti_weightspace::{WeightEdit, WeightSpaceSession, WeightStatOp};

const DEFAULT_MODEL: &str = "/home/crombo/models/hf/hub/models--Qwen--Qwen2.5-0.5B/snapshots/060db6499f32faf8b98477b0a26969ef7d8b9987/model.safetensors";
const DEFAULT_OUT: &str =
    "/home/crombo/.hermes/cache/scratch/wsp_demo/qwen2.5-0.5b-fwsp-edited.safetensors";

const EMBED: &str = "model.embed_tokens.weight";
const QPROJ: &str = "model.layers.0.self_attn.q_proj.weight";
const CONTROL: &str = "model.layers.23.self_attn.o_proj.weight";

/// Compute one statistic through the session (f64 accumulation over f32 storage).
fn stat(session: &WeightSpaceSession, param: &str, kind: StatType) -> f64 {
    session
        .compute_stat(&WeightStatOp {
            param: param.to_string(),
            stat_type: kind,
        })
        .expect("stat on loaded tensor")
        .value
}

fn print_stats(label: &str, param: &str, session: &WeightSpaceSession) {
    let mean = session
        .compute_stat(&WeightStatOp {
            param: param.to_string(),
            stat_type: StatType::Mean,
        })
        .expect("stat on loaded tensor");
    println!(
        "  {:<44} n={:>10}  mean={:+.6}  std={:.6}  L2={:.3}  min={:+.4}  max={:+.4}",
        label,
        mean.element_count,
        mean.value,
        stat(session, param, StatType::StdDev),
        stat(session, param, StatType::L2Norm),
        stat(session, param, StatType::Min),
        stat(session, param, StatType::Max),
    );
}

/// L2 norm of one row, accumulated in f64.
fn row_l2(row: &[f32]) -> f64 {
    row.iter()
        .map(|&v| (v as f64) * (v as f64))
        .sum::<f64>()
        .sqrt()
}

/// Parse f32-LE bytes from the official parser into typed values.
fn parse_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect()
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

    // ── Stage 1: inventory — open through the session ─────────────────────
    let t0 = Instant::now();
    let mut session = WeightSpaceSession::open_safetensors(&model_path)?;
    let total_params: usize = session
        .tensor_names()
        .iter()
        .filter_map(|n| session.tensor_shape(n).ok())
        .map(|s| s.iter().product::<usize>())
        .sum();
    println!(
        "[1] inventory: {} tensors ({}), {:.1}M params (f32 in memory) — {:?}",
        session.weights().tensor_count(),
        session.weights().format(),
        total_params as f64 / 1e6,
        t0.elapsed()
    );
    for name in [EMBED, QPROJ, CONTROL] {
        let shape = session.tensor_shape(name)?;
        let dtype = session.weights().dtype(name).unwrap_or_else(|| "?".into());
        println!("      {:<44} {:?} {}", name, shape, dtype);
    }

    // ── Stage 2: read-only stats (FWSP observation operators) ────────────
    let t0 = Instant::now();
    println!("\n[2] stats (session compute_stat, f64 accumulation over f32 storage)");
    print_stats(EMBED, EMBED, &session);
    print_stats(QPROJ, QPROJ, &session);
    println!("      (stats computed in {:?})", t0.elapsed());

    // ── Stage 3: magnitude operator — embed row-norm equalization ────────
    // Closed-form O1-style op: rescale every embedding row so its L2 norm
    // equals the mean row norm. Deterministic, reversible in principle,
    // no gradient signal involved. Typed end-to-end: read_tensor → f64 row
    // norms → scaled rebuild → write_tensor.
    let t0 = Instant::now();
    println!("\n[3] operator: embed_tokens row-norm equalization");
    let shape = session.tensor_shape(EMBED)?;
    let (rows, cols) = (shape[0], shape[1]);

    // Observe: the immutable borrow ends when this block does.
    let (norms, target, norm_spread_before) = {
        let embed = session.read_tensor(EMBED)?;
        let mut norms = vec![0f64; rows];
        for r in 0..rows {
            norms[r] = row_l2(&embed[r * cols..(r + 1) * cols]);
        }
        let target = norms.iter().sum::<f64>() / rows as f64;
        let spread = {
            let var = norms
                .iter()
                .map(|n| (n - target) * (n - target))
                .sum::<f64>()
                / rows as f64;
            var.sqrt()
        };
        (norms, target, spread)
    };

    // Act: rebuild scaled values and write the whole tensor back.
    let mut touched = 0usize;
    {
        let embed = session.read_tensor(EMBED)?;
        let mut scaled: Vec<f32> = Vec::with_capacity(embed.len());
        for r in 0..rows {
            let nrm = norms[r];
            if nrm < 1e-12 {
                // zero row: nothing to preserve direction of — copy through
                scaled.extend_from_slice(&embed[r * cols..(r + 1) * cols]);
                continue;
            }
            let scale = (target / nrm) as f32;
            for &v in &embed[r * cols..(r + 1) * cols] {
                scaled.push(v * scale);
            }
            touched += 1;
        }
        session.write_tensor(EMBED, &scaled)?;
    }

    // re-measure post-op
    let norms_after: Vec<f64> = {
        let embed = session.read_tensor(EMBED)?;
        (0..rows)
            .map(|r| row_l2(&embed[r * cols..(r + 1) * cols]))
            .collect()
    };
    let max_dev = norms_after
        .iter()
        .map(|n| (n - target).abs())
        .fold(0f64, f64::max);
    println!(
        "      rows={} cols={}  touched={}  target_norm={:.6} — {:?}",
        rows,
        cols,
        touched,
        target,
        t0.elapsed()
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
    print_stats("embed_tokens (post-op)", EMBED, &session);

    // ── Stage 4: fault injection + retention-guard rollback ───────────────
    // FWSP's safety pattern: every edit is verifiable and reversible.
    // Snapshot the session, inject a fault through the typed edit API,
    // measure the damage, roll back, prove bit-exact restoration.
    let t0 = Instant::now();
    println!(
        "\n[4] retention guard: fault injection + rollback on {}",
        QPROJ
    );

    // Typed pre-fault copy for the bit-exactness check (q_proj is small).
    let original_qproj: Vec<f32> = session.read_tensor(QPROJ)?.to_vec();
    let l2_before = stat(&session, QPROJ, StatType::L2Norm);

    // Retention guard: snapshot the whole session. (Clones all tensors —
    // ~2 GB for this model; the hand-rolled version only cloned one.)
    session.snapshot();

    // Fault via apply_edits: zero an entire row of q_proj — one dead output
    // channel. Structurally meaningful (a killed attention head direction),
    // and large enough to show up clearly in the energy accounting.
    // (q_proj is rank-2 [out, in] for this model family.)
    let qproj_cols = session.tensor_shape(QPROJ)?[1];
    let row0_l2_before = row_l2(&original_qproj[..qproj_cols]);
    let edits: Vec<WeightEdit> = (0..qproj_cols)
        .map(|c| WeightEdit {
            param: QPROJ.to_string(),
            index: vec![0, c],
            value: 0.0,
        })
        .collect();
    session.apply_edits(edits)?;

    let l2_faulted = stat(&session, QPROJ, StatType::L2Norm);
    let row0_l2_after = {
        let q = session.read_tensor(QPROJ)?;
        row_l2(&q[..qproj_cols])
    };
    // One row of 896 is a tiny slice of the Frobenius energy, so report the
    // damage relative to the faulted row (100% by construction) and keep the
    // tensor-level Δ for scale. Adaptive precision: small-but-real percentages
    // must not render as "0.00%".
    println!(
        "      faulted L2: {:.3} → {:.3} (Δ {:+.4}, {:.4}% of tensor energy)",
        l2_before,
        l2_faulted,
        l2_faulted - l2_before,
        100.0 * (l2_before - l2_faulted) / l2_before
    );
    println!(
        "      row-0 L2: {:.4} → {:.4} — {:.1}% of the faulted row's energy destroyed ({} elements zeroed via apply_edits)",
        row0_l2_before,
        row0_l2_after,
        100.0 * (row0_l2_before - row0_l2_after) / row0_l2_before,
        qproj_cols
    );

    // Rollback restores the snapshot point — bit-exact by construction.
    session.rollback()?;
    let restored = session.read_tensor(QPROJ)?.to_vec() == original_qproj;
    println!(
        "      rollback bit-exact: {} — {:?}",
        restored,
        t0.elapsed()
    );
    if !restored {
        eprintln!("RETENTION GUARD FAILED: rollback did not restore original weights");
        std::process::exit(1);
    }

    // ── Stage 5: save edited model through the session (F32 upcast) ──────
    let t0 = Instant::now();
    if let Some(parent) = out_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    session.save_edited_model(&out_path)?;
    let out_size = std::fs::metadata(&out_path)?.len();
    println!(
        "\n[5] save: {} tensors → {} ({:.1} MB, F32 upcast) — {:?}",
        session.weights().tensor_count(),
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
    if st.names().len() != session.weights().tensor_count() {
        println!(
            "      FAIL: tensor count {} ≠ {}",
            st.names().len(),
            session.weights().tensor_count()
        );
        failures += 1;
    } else {
        println!("      ok:   tensor count {} matches", st.names().len());
    }
    let ctrl = parse_f32(st.tensor(CONTROL)?.data());
    if ctrl.as_slice() == session.read_tensor(CONTROL)? {
        println!(
            "      ok:   control tensor {} bit-identical after round-trip",
            CONTROL
        );
    } else {
        println!("      FAIL: control tensor differs after round-trip");
        failures += 1;
    }

    // 6b: q_proj restored (fault was rolled back, so file must match original)
    let q = parse_f32(st.tensor(QPROJ)?.data());
    if q == original_qproj {
        println!(
            "      ok:   {} matches pre-fault original (retention guard held through save)",
            QPROJ
        );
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
    let evals = parse_f32(embed_t.data());
    let mut max_dev_reloaded = 0f64;
    for r in 0..erows {
        let nrm = row_l2(&evals[r * ecols..(r + 1) * ecols]);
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

    println!(
        "\n=== {}",
        if failures == 0 {
            "ALL CHECKS PASSED".to_string()
        } else {
            format!("{} CHECK(S) FAILED", failures)
        }
    );
    if failures > 0 {
        std::process::exit(1);
    }
    Ok(())
}
