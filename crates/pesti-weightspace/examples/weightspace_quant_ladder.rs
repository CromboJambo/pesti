//! Quantization-ladder surgery study — one FWSP operator across GGUF precision levels.
//!
//! Question 1: does storage quantization induce row-norm anisotropy, and does a
//! closed-form weight-space operator (row-norm equalization) behave identically
//! at every precision?
//!
//! Question 2 (requantization transparency): after surgery, can the edited
//! weights be snapped back onto the Q4_K grid without *extra* drift beyond the
//! baseline snap-to-grid cost of an unedited tensor? Measured with pesti's own
//! quantize/dequant kernel pair:
//!   baseline: rel-L2 of  dequant(quantize(W0)) vs W0
//!   surgery:  rel-L2 of  dequant(quantize(W1)) vs W1,  W1 = equalized W0
//!
//! Ladder (Qwen2.5-0.5B instruct GGUFs, descending precision):
//!   F16 → Q8_0 → Q6_K → Q5_K → Q4_K_M → Q4_0 → Q3_K → Q2_K
//!
//! Per level, through the session API only:
//!   1. open — GGUF backend dequantizes to f32 on load (lossless w.r.t. stored values)
//!   2. inventory — tensor count + storage dtype of embed_tokens / q_proj
//!   3. observe — row-norm spread σ of embed_tokens (f64 accumulation over f32 storage)
//!   4. operate — row-norm equalization (read_tensor → scale rows → write_tensor);
//!      movement cost via the exact identity  L2² = Σ_r (s_r − 1)² · n_r²
//!   5. retention guard — snapshot → zero q_proj row-0 → rollback → bit-exact check
//!
//! Q4_K_M level extras:
//!   6. save edited model (F32 safetensors) + round-trip verify (official parser)
//!   7. requantization drift on sampled Q4_K tensors (question 2 above)
//!
//! Usage:
//!   cargo run -p pesti-weightspace --example weightspace_quant_ladder -- \
//!       [models_dir] [out_dir]
//!   defaults: $HOME/models/gguf  and  $HOME/.hermes/cache/scratch/wsp_demo

use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

use pesti_runner::gguf_weight_loader::dequantize_q4_k;
use pesti_runner::kernel::q4k_quantize::quantize_q4k;
use pesti_weightspace::{WeightEdit, WeightSpaceSession};

/// Ladder in descending precision order: (label, filename).
/// Note: `qwen2.5-0.5b-instruct-f16.gguf` on disk is a 15-byte broken
/// download ("Entry not found") and `-q4_k_m.gguf` is a truncated header —
/// both are skipped by the validity guard below. The Q4_K_M rung uses the
/// real `Qwen2.5-0.5B-Q4_K_M.gguf` (same architecture, llama.cpp naming).
const LADDER: &[(&str, &str)] = &[
    ("F16", "qwen2.5-0.5b-instruct-f16.gguf"),
    ("Q8_0", "qwen2.5-0.5b-instruct-q8_0.gguf"),
    ("Q6_K", "qwen2.5-0.5b-instruct-q6_k.gguf"),
    ("Q5_K", "qwen2.5-0.5b-instruct-q5_k.gguf"),
    ("Q4_K_M", "Qwen2.5-0.5B-Q4_K_M.gguf"),
    ("Q4_0", "qwen2.5-0.5b-instruct-q4_0.gguf"),
    ("Q3_K", "qwen2.5-0.5b-instruct-q3_k.gguf"),
    ("Q2_K", "qwen2.5-0.5b-instruct-q2_k.gguf"),
];

/// GGUF files carry llama.cpp-native tensor names, not HF names
/// (note: Qwen2's output projection is `attn_output`, not `attn_o`).
const EMBED: &str = "token_embd.weight";
const QPROJ: &str = "blk.0.attn_q.weight";
const CONTROL: &str = "blk.23.attn_output.weight";

/// Requant sampling caps — documented engineering choices, not physics:
/// - rank-2 tensors only (the row operator needs rows)
/// - element count a multiple of 256 (Q4_K block size; avoids padded-tail
///   mismatch between quantize output and dequant element count)
/// - ≤ 16M elements (keeps the debug-mode requant stage at minutes, not tens;
///   excludes embed_tokens — its equalization is measured in the main sweep)
const REQUANT_MAX_ELEMS: usize = 16 * 1024 * 1024;
const REQUANT_SAMPLES: usize = 8;

struct LevelReport {
    label: &'static str,
    embed_dtype: String,
    tensor_count: usize,
    spread_pre: f64,
    spread_post: f64,
    movement_l2: f64,
    guard_ok: bool,
    /// Some(true/false) only for the level that ran save + round-trip verify.
    save_verified: Option<bool>,
    requant_note: Option<String>,
    secs: f64,
}

fn row_l2(row: &[f32]) -> f64 {
    row.iter()
        .map(|&v| (v as f64) * (v as f64))
        .sum::<f64>()
        .sqrt()
}

/// Row norms of a rank-2 tensor, plus target (mean norm) and spread (std of
/// norms), all accumulated in f64 over f32 storage.
fn norm_stats(w: &[f32], rows: usize, cols: usize) -> (Vec<f64>, f64, f64) {
    let mut norms = Vec::with_capacity(rows);
    for r in 0..rows {
        norms.push(row_l2(&w[r * cols..(r + 1) * cols]));
    }
    let target = norms.iter().sum::<f64>() / rows as f64;
    let var = norms
        .iter()
        .map(|n| (n - target) * (n - target))
        .sum::<f64>()
        / rows as f64;
    (norms, target, var.sqrt())
}

/// Row-norm equalization: scale every row so its L2 norm equals `target`.
/// Returns the edited tensor and the exact movement cost
/// L2(W1 − W0) = sqrt(Σ_r (s_r − 1)² · n_r²), accumulated in f64.
fn apply_equalization(
    w: &[f32],
    rows: usize,
    cols: usize,
    norms: &[f64],
    target: f64,
) -> (Vec<f32>, f64) {
    let mut scaled = Vec::with_capacity(w.len());
    let mut movement_sq = 0f64;
    for r in 0..rows {
        let row = &w[r * cols..(r + 1) * cols];
        let nrm = norms[r];
        if nrm < 1e-12 {
            scaled.extend_from_slice(row); // zero row: nothing to equalize
            continue;
        }
        let s = target / nrm;
        let d = s - 1.0;
        movement_sq += d * d * nrm * nrm;
        let sf = s as f32;
        scaled.extend(row.iter().map(|&v| v * sf));
    }
    (scaled, movement_sq.sqrt())
}

/// Relative L2 error of `actual` vs `expected` (denominator = expected energy).
fn rel_l2(actual: &[f32], expected: &[f32]) -> f64 {
    let mut num = 0f64;
    let mut den = 0f64;
    for (&a, &e) in actual.iter().zip(expected.iter()) {
        let d = (a as f64) - (e as f64);
        num += d * d;
        den += (e as f64) * (e as f64);
    }
    if den < 1e-24 { 0.0 } else { (num / den).sqrt() }
}

fn parse_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn process_level(
    label: &'static str,
    path: &Path,
    out_dir: &Path,
) -> Result<LevelReport, Box<dyn std::error::Error>> {
    let t_all = Instant::now();

    // ── 1. open (GGUF backend dequantizes to f32 on load) ──────────────────
    let t0 = Instant::now();
    let mut session = WeightSpaceSession::open(path)?;
    let open_secs = t0.elapsed();

    let embed_dtype = session.weights().dtype(EMBED).unwrap_or_else(|| "?".into());
    let qproj_dtype = session.weights().dtype(QPROJ).unwrap_or_else(|| "?".into());
    println!(
        "  [open]   {} backend, {} tensors — {:.1}s",
        session.weights().format(),
        session.weights().tensor_count(),
        open_secs.as_secs_f64()
    );
    println!("           embed: {EMBED} dtype={embed_dtype}");
    println!("           qproj: {QPROJ} dtype={qproj_dtype}");

    // ── 2. observe + operate on embed_tokens ────────────────────────────────
    let t0 = Instant::now();
    let shape = session.tensor_shape(EMBED)?;
    if shape.len() != 2 {
        return Err(format!("{EMBED} is rank {}, expected 2", shape.len()).into());
    }
    let (rows, cols) = (shape[0], shape[1]);

    let (norms, target, spread_pre) = {
        let e = session.read_tensor(EMBED)?;
        norm_stats(e, rows, cols)
    };
    let (scaled, movement_l2) = {
        let e = session.read_tensor(EMBED)?;
        apply_equalization(e, rows, cols, &norms, target)
    };
    session.write_tensor(EMBED, &scaled)?;
    let spread_post = {
        let e = session.read_tensor(EMBED)?;
        norm_stats(e, rows, cols).2
    };
    println!(
        "  [op]     embed row-norm equalization: σ(norms) {:.6} → {:.1e} (target {:.6}), movement L2 = {:.2} — {:.1}s",
        spread_pre,
        spread_post,
        target,
        movement_l2,
        t0.elapsed().as_secs_f64()
    );

    // ── 3. retention guard: fault + rollback on q_proj ─────────────────────
    let t0 = Instant::now();
    let original_qproj: Vec<f32> = session.read_tensor(QPROJ)?.to_vec();
    session.snapshot();
    let qcols = session.tensor_shape(QPROJ)?[1];
    let edits: Vec<WeightEdit> = (0..qcols)
        .map(|c| WeightEdit {
            param: QPROJ.to_string(),
            index: vec![0, c],
            value: 0.0,
        })
        .collect();
    session.apply_edits(edits)?;
    session.rollback()?;
    let guard_ok = session.read_tensor(QPROJ)?.to_vec() == original_qproj;
    println!(
        "  [guard]  fault q_proj row-0 → rollback bit-exact: {} — {:.1}s",
        if guard_ok { "✓" } else { "FAILED" },
        t0.elapsed().as_secs_f64()
    );

    // ── Q4_K_M extras: save + round-trip verify, then requantization drift ─
    let mut save_verified = None;
    let mut requant_note = None;
    if label == "Q4_K_M" {
        save_verified = Some(save_and_verify(
            &mut session,
            out_dir,
            &original_qproj,
            target,
        )?);

        match requant_stage(&session) {
            Ok(note) => {
                println!("  [requant] {note}");
                requant_note = Some(note);
            }
            Err(e) => {
                println!("  [requant] SKIPPED: {e}");
            }
        }
    }

    Ok(LevelReport {
        label,
        embed_dtype,
        tensor_count: session.weights().tensor_count(),
        spread_pre,
        spread_post,
        movement_l2,
        guard_ok,
        save_verified,
        requant_note,
        secs: t_all.elapsed().as_secs_f64(),
    })
}

/// Save the edited model as F32 safetensors and verify the round-trip with
/// the official parser: tensor count, control bit-identical, q_proj restored
/// (guard held through save), embed row norms at target.
fn save_and_verify(
    session: &mut WeightSpaceSession,
    out_dir: &Path,
    original_qproj: &[f32],
    target: f64,
) -> Result<bool, Box<dyn std::error::Error>> {
    let t0 = Instant::now();
    let out_path = out_dir.join("qwen2.5-0.5b-q4_k_m-fwsp-edited.safetensors");
    std::fs::create_dir_all(out_dir)?;
    session.save_edited_model(&out_path)?;
    let out_size = std::fs::metadata(&out_path)?.len();
    println!(
        "  [save]   {} tensors → {} ({:.1} MB, F32 upcast) — {:.1}s",
        session.weights().tensor_count(),
        out_path.display(),
        out_size as f64 / 1e6,
        t0.elapsed().as_secs_f64()
    );

    let t0 = Instant::now();
    println!("  [verify] round-trip (official safetensors parser)");
    let bytes = std::fs::read(&out_path)?;
    let st = safetensors::SafeTensors::deserialize(&bytes)?;
    let mut ok = true;

    if st.names().len() != session.weights().tensor_count() {
        println!(
            "      FAIL: tensor count {} ≠ {}",
            st.names().len(),
            session.weights().tensor_count()
        );
        ok = false;
    } else {
        println!("      ok:   tensor count {} matches", st.names().len());
    }

    let ctrl = parse_f32(st.tensor(CONTROL)?.data());
    if ctrl.as_slice() == session.read_tensor(CONTROL)? {
        println!("      ok:   control tensor {CONTROL} bit-identical after round-trip");
    } else {
        println!("      FAIL: control tensor differs after round-trip");
        ok = false;
    }

    let q = parse_f32(st.tensor(QPROJ)?.data());
    if q == original_qproj {
        println!(
            "      ok:   {QPROJ} matches pre-fault original (retention guard held through save)"
        );
    } else {
        println!("      FAIL: {QPROJ} differs from original");
        ok = false;
    }

    let embed_t = st.tensor(EMBED)?;
    let s = embed_t.shape();
    let (erows, ecols) = (s[0], s[1]);
    let evals = parse_f32(embed_t.data());
    let mut max_dev = 0f64;
    for r in 0..erows {
        let nrm = row_l2(&evals[r * ecols..(r + 1) * ecols]);
        max_dev = max_dev.max((nrm - target).abs());
    }
    // f32 storage rounds each element; allow ~1e-5 relative deviation on the norm
    let tol = 1e-5 * target;
    if max_dev <= tol {
        println!(
            "      ok:   all {erows} reloaded row norms within {:.2e} of target {target:.6}",
            tol
        );
    } else {
        println!("      FAIL: reloaded row-norm max dev {max_dev:.2e} > tol {tol:.2e}");
        ok = false;
    }

    println!(
        "      verify {}: {:.1}s",
        if ok { "PASSED" } else { "FAILED" },
        t0.elapsed().as_secs_f64()
    );
    Ok(ok)
}

/// Requantization transparency: sample Q4_K tensors spread across the model,
/// and for each compare baseline snap-to-grid drift against post-surgery
/// drift. Prints one line per sample and returns a summary note.
fn requant_stage(session: &WeightSpaceSession) -> Result<String, Box<dyn std::error::Error>> {
    let t0 = Instant::now();
    let candidates: Vec<String> = session
        .weights()
        .sorted_names()
        .into_iter()
        .filter(|name| {
            if session.weights().dtype(name).as_deref() != Some("Q4_K") {
                return false;
            }
            match session.tensor_shape(name) {
                Ok(s) if s.len() == 2 => {
                    let n: usize = s.iter().product();
                    n % 256 == 0 && n <= REQUANT_MAX_ELEMS
                }
                _ => false,
            }
        })
        .collect();

    if candidates.is_empty() {
        return Ok("no Q4_K tensors matched sampling criteria — stage skipped".into());
    }

    let step = (candidates.len() / REQUANT_SAMPLES).max(1);
    let sampled: Vec<&String> = candidates
        .iter()
        .step_by(step)
        .take(REQUANT_SAMPLES)
        .collect();
    println!(
        "  [requant] Q4_K snap-to-grid drift: {} candidates, {} sampled (evenly spaced), cap {}M elems",
        candidates.len(),
        sampled.len(),
        REQUANT_MAX_ELEMS / 1_000_000
    );

    let mut max_delta_pp = 0f64;
    for name in &sampled {
        let shape = session.tensor_shape(name)?;
        let (rows, cols) = (shape[0], shape[1]);
        let w0: Vec<f32> = session.read_tensor(name)?.to_vec();

        // baseline: how much does the Q4_K grid cost an unedited tensor?
        let b0 = quantize_q4k(&w0);
        let w0d = dequantize_q4_k(&b0, w0.len())?;
        let drift_base = rel_l2(&w0d, &w0);

        // surgery: equalize rows, then snap the edited tensor to the same grid
        let (norms, target, _) = norm_stats(&w0, rows, cols);
        let (w1, _) = apply_equalization(&w0, rows, cols, &norms, target);
        let b1 = quantize_q4k(&w1);
        let w1d = dequantize_q4_k(&b1, w1.len())?;
        let drift_surg = rel_l2(&w1d, &w1);

        let delta_pp = 100.0 * (drift_surg - drift_base);
        max_delta_pp = max_delta_pp.max(delta_pp.abs());
        println!(
            "      {:<48} n={:>9}  base {:.3}%  surg {:.3}%  Δ {:+.3}pp",
            name,
            w0.len(),
            100.0 * drift_base,
            100.0 * drift_surg,
            delta_pp
        );
    }

    let verdict = if max_delta_pp <= 0.05 {
        "surgery is requant-transparent at this precision".to_string()
    } else {
        format!("surgery shifts snap-to-grid error by up to {max_delta_pp:.3}pp — not transparent")
    };
    Ok(format!(
        "{} samples in {:.1}s → max |Δ| {:.3}pp: {verdict}",
        sampled.len(),
        t0.elapsed().as_secs_f64(),
        max_delta_pp
    ))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let home = std::env::var("HOME").unwrap_or_else(|_| "/home/crombo".to_string());
    let models_dir = PathBuf::from(
        args.first()
            .map(String::as_str)
            .unwrap_or(&format!("{home}/models/gguf")),
    );
    let out_dir = PathBuf::from(
        args.get(1)
            .map(String::as_str)
            .unwrap_or(&format!("{home}/.hermes/cache/scratch/wsp_demo")),
    );

    println!("=== quantization-ladder surgery study ===\n");
    println!("models dir: {}", models_dir.display());
    println!("out dir:    {}\n", out_dir.display());

    let mut reports: Vec<LevelReport> = Vec::new();
    let mut load_failures = 0usize;

    for (label, fname) in LADDER {
        let path = models_dir.join(fname);
        if !path.exists() {
            println!("── {label} ({fname}): file missing — skipped\n");
            continue;
        }
        // Validity guard: broken downloads exist on disk (a 15-byte
        // "Entry not found" text file and a truncated header-only GGUF).
        // Require the GGUF magic before attempting a load.
        let mut magic = [0u8; 4];
        let magic_ok = std::fs::File::open(&path)
            .and_then(|mut f| std::io::Read::read_exact(&mut f, &mut magic).map(|_| true))
            .unwrap_or(false)
            && &magic == b"GGUF";
        if !magic_ok {
            println!(
                "── {label} ({fname}): not a valid GGUF ({} bytes) — skipped",
                std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0)
            );
            continue;
        }
        println!("\n──── {label}  ({fname}) ────");
        match process_level(label, &path, &out_dir) {
            Ok(rep) => reports.push(rep),
            Err(e) => {
                eprintln!("  LEVEL FAILED: {e}");
                load_failures += 1;
            }
        }
        // Flush per level so partial progress survives an interrupted run.
        std::io::stdout().flush()?;
    }

    // ── summary table ───────────────────────────────────────────────────────
    println!("\n=== ladder summary ===");
    println!(
        "{:<8} | {:<11} | {:>7} | {:>10} | {:>10} | {:>10} | {:<6} | {:>7}",
        "level", "embed dt", "tensors", "pre σ", "post σ", "move L2", "guard", "time"
    );
    for r in &reports {
        println!(
            "{:<8} | {:<11} | {:>7} | {:>10.6} | {:>10.1e} | {:>10.2} | {:<6} | {:>6.0}s",
            r.label,
            r.embed_dtype,
            r.tensor_count,
            r.spread_pre,
            r.spread_post,
            r.movement_l2,
            if r.guard_ok { "ok" } else { "FAIL" },
            r.secs
        );
    }

    let soft_failures = reports.iter().filter(|r| !r.guard_ok).count()
        + reports
            .iter()
            .filter(|r| r.save_verified == Some(false))
            .count();

    if let Some(note) = reports.iter().find_map(|r| r.requant_note.as_ref()) {
        println!("\nrequantization verdict: {note}");
    }

    println!(
        "\n=== {} — {} levels ok, {} load failure(s), {} guard/save failure(s) ===",
        if load_failures + soft_failures == 0 {
            "ALL LEVELS PASSED"
        } else {
            "FAILURES PRESENT"
        },
        reports.len(),
        load_failures,
        soft_failures
    );
    if load_failures + soft_failures > 0 {
        std::process::exit(1);
    }
    Ok(())
}
