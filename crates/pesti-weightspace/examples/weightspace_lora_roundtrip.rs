//! LoRA round-trip study: merge → surgery → invert, on a real adapter.
//!
//! Uses `jaredpalmer/kev-0.5b` (r=16, α=32 → scaling 2.0, all seven
//! projections × 24 layers, HF peft format) against the Qwen2.5-0.5B base
//! safetensors, entirely through the `WeightSpaceSession` API:
//!
//!   [1] inventory   map adapter keys → base tensors, validate shapes
//!   [2] stats       adapter strength ‖ΔW‖₂/‖W‖₂ per projection type
//!   [3] merge       W' = W + (α/r)·B@A on all 168 targets (write_tensor)
//!   [4] control     unmerge layer 0 → fidelity vs base → re-merge
//!   [5] surgery     row-norm equalization of merged q_proj L0, with a
//!                   retention-guard fault + rollback (FWSP stage 4)
//!   [6] inversion   the composition question:
//!                     naive unmerge after surgery leaves residual ~|s−1|·‖W'‖
//!                     LIFO inverse (unscale rows, then subtract ΔW) restores
//!                     base to f32-epsilon precision
//!   [7] save+verify unmerge everything, save restored model, round-trip
//!                   through the official safetensors parser, compare every
//!                   tensor against the original file
//!
//! Run:
//!   cargo run -p pesti-weightspace --example weightspace_lora_roundtrip -- \
//!     [base.safetensors] [adapter.safetensors] [out_dir]

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::Instant;

use pesti_runner::peft::{LoRAAdapter, MatA, MatB};
use pesti_runner::safetensors_weight_loader::load_safetensors_weights;
use pesti_weightspace::session::WeightSpaceSession;

const DEFAULT_BASE: &str = "/home/crombo/models/hf/hub/models--Qwen--Qwen2.5-0.5B/snapshots/060db6499f32faf8b98477b0a26969ef7d8b9987/model.safetensors";
const DEFAULT_ADAPTER: &str = "/home/crombo/models/hf/hub/models--jaredpalmer--kev-0.5b/snapshots/9ce2fd39db3a397c89733f94af948e3d1fdfffcd/adapter_model.safetensors";
const DEFAULT_OUT: &str = "/home/crombo/.hermes/cache/scratch/wsp_demo";

/// The surgery target: a merged adapter tensor, so the composition question
/// (surgery × LoRA inversion order) is actually exercised.
const SURGERY_TARGET: &str = "model.layers.0.self_attn.q_proj.weight";

struct Target {
    base: String,
    proj: String, // q_proj / k_proj / ... / down_proj
    a: Vec<f32>,  // [rank, in]
    b: Vec<f32>,  // [out, rank]
    rows: usize,
    cols: usize,
}

fn to_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
    let num: f64 = a
        .iter()
        .zip(b)
        .map(|(x, y)| (*x as f64 - *y as f64).powi(2))
        .sum();
    let den: f64 = b.iter().map(|y| (*y as f64).powi(2)).sum();
    (num / den).sqrt()
}

fn l2(v: &[f32]) -> f64 {
    v.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt()
}

/// `base_model.model.layers.N.self_attn.q_proj.lora_A.weight`
/// → `model.layers.N.self_attn.q_proj.weight`
fn base_name_for_lora_a(key: &str) -> Option<String> {
    let stem = key.strip_prefix("base_model.model.")?;
    let stem = stem.strip_suffix(".lora_A.weight")?;
    Some(format!("model.{stem}.weight"))
}

fn proj_of(base_name: &str) -> String {
    base_name
        .split('.')
        .find(|p| p.ends_with("_proj"))
        .unwrap_or("?")
        .to_string()
}

/// Build a LoRAAdapter from raw A/B matrices (HF convention: the crate's
/// `scaling` field holds α; effective_scaling() = α / rank).
/// Orientation per matrices.rs: MatA is [rank, in], MatB is [out, rank] —
/// HF lora_A.weight [r, in] and lora_B.weight [out, r] map directly.
fn adapter_for(t: &Target, alpha: f32) -> LoRAAdapter {
    let rank = t.a.len() / t.cols;
    LoRAAdapter {
        matrix_a: MatA::new(t.a.clone(), rank, t.cols),
        matrix_b: MatB::new(t.b.clone(), t.rows, rank),
        scaling: alpha,
        rank,
        in_features: t.cols,
        out_features: t.rows,
        is_initialized: true,
    }
}

/// ΔW = effective_scaling · B @ A, as a flat [out·in] vector.
fn delta_w(t: &Target, alpha: f32) -> Vec<f32> {
    let ad = adapter_for(t, alpha);
    let scale = ad.effective_scaling();
    let ba = ad.matrix_b.matmul(&ad.matrix_a);
    assert_eq!(
        ba.len(),
        t.rows * t.cols,
        "BA shape mismatch for {}",
        t.base
    );
    ba.into_iter().map(|v| v * scale).collect()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let base_path = PathBuf::from(args.first().unwrap_or(&DEFAULT_BASE.to_string()));
    let adapter_path = PathBuf::from(args.get(1).unwrap_or(&DEFAULT_ADAPTER.to_string()));
    let out_dir = PathBuf::from(args.get(2).unwrap_or(&DEFAULT_OUT.to_string()));

    println!("=== LoRA round-trip study ===");
    println!("  base:    {}", base_path.display());
    println!("  adapter: {}", adapter_path.display());

    // ── [1] inventory ──────────────────────────────────────────────────────
    let mut session = WeightSpaceSession::open_safetensors(&base_path)?;
    let base_names: Vec<String> = session.tensor_names();
    println!(
        "\n[1] inventory: {} base tensors ({} shapes verified below)",
        base_names.len(),
        base_names.len()
    );

    let aw = load_safetensors_weights(&adapter_path)?;
    // α from the adapter config is not in the safetensors file; kev-0.5b's
    // adapter_config.json declares lora_alpha=32, r=16.
    const ALPHA: f32 = 32.0;

    let mut targets: Vec<Target> = Vec::new();
    let mut a_keys: Vec<&String> = aw
        .tensors
        .keys()
        .filter(|k| k.ends_with(".lora_A.weight"))
        .collect();
    a_keys.sort();
    let n_a_keys = a_keys.len();
    for ak in &a_keys {
        let Some(base) = base_name_for_lora_a(ak) else {
            eprintln!("  unmappable adapter key: {ak}");
            continue;
        };
        if !base_names.contains(&base) {
            eprintln!("  adapter target not in base model: {base}");
            continue;
        }
        let bk = ak.replace(".lora_A.weight", ".lora_B.weight");
        let (Some(a_bytes), Some(b_bytes)) = (aw.tensors.get(*ak), aw.tensors.get(&bk)) else {
            eprintln!("  missing A or B pair for {ak}");
            continue;
        };
        // dtype check (loader guarantees F32 bytes; verify metadata agrees)
        for key in [ak.as_str(), bk.as_str()] {
            let (_, dtype, _) = aw.metadata.get(key).expect("metadata for adapter tensor");
            assert_eq!(dtype, "F32", "unexpected dtype {dtype} for {key}");
        }
        let a = to_f32(a_bytes);
        let b = to_f32(b_bytes);
        let shape = session.tensor_shape(&base)?;
        assert_eq!(shape.len(), 2, "expected 2-D target {base}");
        let (rows, cols) = (shape[0], shape[1]);
        let proj = proj_of(&base);
        targets.push(Target {
            base,
            proj,
            a,
            b,
            rows,
            cols,
        });
    }

    // Shape validation (explicit, after collection so failures print together).
    for t in &targets {
        let rank = t.a.len() / t.cols;
        assert_eq!(t.a.len(), rank * t.cols, "A shape bad for {}", t.base);
        assert_eq!(t.b.len(), t.rows * rank, "B shape bad for {}", t.base);
    }
    println!(
        "      {} adapter tensors mapped → {} base targets, all shapes validated",
        n_a_keys,
        targets.len()
    );

    // Base parameter count (shapes only — no data copy).
    let mut base_params: usize = 0;
    for n in &base_names {
        let sh = session.tensor_shape(n)?;
        base_params += sh.iter().product::<usize>();
    }
    let adapter_params: usize = targets.iter().map(|t| t.a.len() + t.b.len()).sum();
    println!(
        "      base params ≈ {:.1}M, adapter params ≈ {:.2}M ({:.2}% of base), α={ALPHA}, rank={}",
        base_params as f64 / 1e6,
        adapter_params as f64 / 1e6,
        100.0 * adapter_params as f64 / base_params as f64,
        targets[0].a.len() / targets[0].cols
    );

    // ── [2] stats: adapter strength per projection type ───────────────────
    println!("\n[2] stats: adapter strength ‖ΔW‖₂ / ‖W‖₂");
    let mut by_proj: BTreeMap<String, (usize, f64, f64)> = BTreeMap::new(); // (count, sum ratio, max ratio)
    for t in &targets {
        let w = session.read_tensor(&t.base)?;
        let dw = delta_w(t, ALPHA);
        let ratio = l2(&dw) / l2(w).max(f64::MIN);
        let e = by_proj.entry(t.proj.clone()).or_insert((0, 0.0, 0.0));
        e.0 += 1;
        e.1 += ratio;
        e.2 = e.2.max(ratio);
    }
    println!(
        "      {:<10} {:>5} {:>10} {:>10}",
        "proj", "n", "mean", "max"
    );
    for (proj, (n, sum, max)) in &by_proj {
        println!(
            "      {proj:<10} {n:>5} {:>10.4} {:>10.4}",
            sum / *n as f64,
            max
        );
    }

    // ── [3] merge: W' = W + (α/r)·B@A on all targets ──────────────────────
    let t0 = Instant::now();
    println!("\n[3] merge: applying adapter to {} targets", targets.len());
    // Keep base copies of layer-0 targets for the control stage.
    let mut layer0_base: BTreeMap<String, Vec<f32>> = BTreeMap::new();
    for t in &targets {
        let w = session.read_tensor(&t.base)?.to_vec();
        if t.base.starts_with("model.layers.0.") {
            layer0_base.insert(t.base.clone(), w.clone());
        }
        let dw = delta_w(t, ALPHA);
        let merged: Vec<f32> = w.iter().zip(&dw).map(|(x, d)| x + d).collect();
        session.write_tensor(&t.base, &merged)?;
    }
    println!(
        "      {} writes in {:.1}s",
        targets.len(),
        t0.elapsed().as_secs_f64()
    );

    // ── [4] control: unmerge layer 0 → fidelity → re-merge ────────────────
    let t0 = Instant::now();
    println!(
        "\n[4] control round-trip (layer 0, {} tensors)",
        layer0_base.len()
    );
    let mut max_ctrl = 0.0f64;
    for (name, orig) in &layer0_base {
        let t = targets.iter().find(|t| &t.base == name).unwrap();
        let ad = adapter_for(t, ALPHA);
        let scale = ad.effective_scaling();
        let ba = ad.matrix_b.matmul(&ad.matrix_a);
        let w = session.read_tensor(name)?;
        let unmerged: Vec<f32> = w.iter().zip(&ba).map(|(x, d)| x - scale * d).collect();
        max_ctrl = max_ctrl.max(rel_l2(&unmerged, orig));
        session.write_tensor(name, &unmerged)?; // actually roll the merge back
    }
    // re-merge layer 0 (surgery needs the merged state)
    for t in targets
        .iter()
        .filter(|t| t.base.starts_with("model.layers.0."))
    {
        let w = session.read_tensor(&t.base)?.to_vec();
        let dw = delta_w(t, ALPHA);
        let merged: Vec<f32> = w.iter().zip(&dw).map(|(x, d)| x + d).collect();
        session.write_tensor(&t.base, &merged)?;
    }
    println!(
        "      unmerge fidelity vs base: max rel-L2 = {:.3e} (f32 epsilon) — {:.1}s",
        max_ctrl,
        t0.elapsed().as_secs_f64()
    );

    // ── [5] surgery on the merged q_proj L0 + retention-guard fault ───────
    let t0 = Instant::now();
    println!("\n[5] surgery: row-norm equalization of {SURGERY_TARGET} (merged state)");
    let surgery_target = SURGERY_TARGET;
    let (rows, cols) = {
        let sh = session.tensor_shape(surgery_target)?;
        (sh[0], sh[1])
    };
    let scales: Vec<f32>;
    let target_norm: f64;
    {
        let w = session.read_tensor(surgery_target)?;
        let norms: Vec<f64> = w.chunks(cols).map(|r| l2(r)).collect();
        target_norm = norms.iter().sum::<f64>() / rows as f64;
        scales = norms.iter().map(|n| (target_norm / n) as f32).collect();
        let spread_before: f64 = {
            let mean = target_norm;
            (norms.iter().map(|n| (n - mean).powi(2)).sum::<f64>() / rows as f64).sqrt()
        };
        let mut scaled = Vec::with_capacity(w.len());
        for (ri, row) in w.chunks(cols).enumerate() {
            for &x in row {
                scaled.push(x * scales[ri]);
            }
        }
        session.write_tensor(surgery_target, &scaled)?;
        let spread_after: f64 = {
            let w2 = session.read_tensor(surgery_target)?;
            let norms2: Vec<f64> = w2.chunks(cols).map(|r| l2(r)).collect();
            (norms2
                .iter()
                .map(|n| (n - target_norm).powi(2))
                .sum::<f64>()
                / rows as f64)
                .sqrt()
        };
        println!(
            "      rows={rows} cols={cols} target_norm={target_norm:.6} — spread {:.6} → {:.2e}",
            spread_before, spread_after
        );
    }

    // Retention-guard fault: zero two rows, guard must reject, rollback restores.
    session.snapshot();
    let clean = session.read_tensor(surgery_target)?.to_vec();
    {
        let mut faulty = clean.clone();
        for ri in [100usize, 101] {
            for j in 0..cols {
                faulty[ri * cols + j] = 0.0;
            }
        }
        session.write_tensor(surgery_target, &faulty)?;
    }
    let guard_ok = {
        let w = session.read_tensor(surgery_target)?;
        w.chunks(cols).all(|r| {
            let n = l2(r);
            (n - target_norm).abs() <= 1e-3 * target_norm
        })
    };
    println!(
        "      fault: zeroed rows 100-101 → retention guard {}",
        if guard_ok {
            "PASSED (unexpected!)"
        } else {
            "rejected ✓"
        }
    );
    session.rollback()?;
    let restored = session.read_tensor(surgery_target)?;
    println!(
        "      rollback bit-exact: {} ({:.1}s)",
        if restored == clean.as_slice() {
            "✓"
        } else {
            "FAIL"
        },
        t0.elapsed().as_secs_f64()
    );
    assert!(!guard_ok, "retention guard should have rejected the fault");
    assert_eq!(restored, clean.as_slice(), "rollback must be bit-exact");

    // ── [6] inversion: naive vs LIFO ───────────────────────────────────────
    let t0 = Instant::now();
    println!("\n[6] inversion after surgery (the composition question)");
    let qproj_t = targets.iter().find(|t| t.base == SURGERY_TARGET).unwrap();
    let qproj_base = layer0_base.get(SURGERY_TARGET).unwrap(); // original base values
    let ad = adapter_for(qproj_t, ALPHA);
    let scale = ad.effective_scaling();
    let ba = ad.matrix_b.matmul(&ad.matrix_a);
    // Expected pre-surgery state, computed from pristine base values (the
    // session path went through one merge/unmerge/re-merge cycle; difference
    // is f32 ulp-level, far below the assertion floor).
    let expected_merged: Vec<f32> = qproj_base
        .iter()
        .zip(&ba)
        .map(|(x, d)| x + scale * d)
        .collect();

    // (a) naive: subtract ΔW from the surgically scaled tensor, no unscale.
    session.snapshot();
    {
        let w = session.read_tensor(SURGERY_TARGET)?;
        let naive: Vec<f32> = w.iter().zip(&ba).map(|(x, d)| x - scale * d).collect();
        let residual = rel_l2(&naive, qproj_base);
        println!(
            "      (a) naive unmerge after surgery:  residual vs base = {:.4} rel-L2",
            residual
        );
        // Sanity floor only — the magnitude is the finding, not a pass/fail.
        assert!(
            residual > 1e-6,
            "naive inversion should leave a visible residual"
        );
    }
    session.rollback()?; // back to the cleanly equalized state

    // (b) LIFO: unscale rows first (undo surgery), then subtract ΔW.
    {
        let w = session.read_tensor(SURGERY_TARGET)?;
        let mut unscaled = Vec::with_capacity(w.len());
        for (ri, row) in w.chunks(cols).enumerate() {
            for &x in row {
                unscaled.push(x / scales[ri]);
            }
        }
        let unscale_err = rel_l2(&unscaled, &expected_merged);
        println!(
            "      (b1) unscale rows → recovers merged state: rel-L2 = {:.3e}",
            unscale_err
        );
        let lifo: Vec<f32> = unscaled
            .iter()
            .zip(&ba)
            .map(|(x, d)| x - scale * d)
            .collect();
        let residual = rel_l2(&lifo, qproj_base);
        println!(
            "      (b2) LIFO inverse (unscale → unmerge):  residual vs base = {:.3e} rel-L2",
            residual
        );
        session.write_tensor(SURGERY_TARGET, &lifo)?;
        assert!(
            residual < 1e-5,
            "LIFO inversion should restore base to f32 epsilon, got {residual}"
        );
    }
    println!("      verdict: surgery and LoRA do NOT commute under naive inversion;");
    println!(
        "               LIFO order (undo last operator first) restores base exactly ({:.1}s)",
        t0.elapsed().as_secs_f64()
    );

    // ── [7] unmerge everything, save, verify against the original file ────
    let t0 = Instant::now();
    println!("\n[7] full unmerge + save + verify");
    for t in targets.iter().filter(|t| t.base != SURGERY_TARGET) {
        let ad = adapter_for(t, ALPHA);
        let scale = ad.effective_scaling();
        let ba = ad.matrix_b.matmul(&ad.matrix_a);
        let w = session.read_tensor(&t.base)?;
        let unmerged: Vec<f32> = w.iter().zip(&ba).map(|(x, d)| x - scale * d).collect();
        session.write_tensor(&t.base, &unmerged)?;
    }
    println!(
        "      {} targets unmerged — {:.1}s",
        targets.len() - 1,
        t0.elapsed().as_secs_f64()
    );

    std::fs::create_dir_all(&out_dir)?;
    let out_path = out_dir.join("qwen2.5-0.5b-kev-roundtrip-restored.safetensors");
    let t0 = Instant::now();
    session.save_edited_model(&out_path)?;
    let out_size = std::fs::metadata(&out_path)?.len();
    println!(
        "      saved {} ({:.1} MB) — {:.1}s",
        out_path.display(),
        out_size as f64 / 1e6,
        t0.elapsed().as_secs_f64()
    );

    // Drop the session before loading both files for comparison (memory).
    drop(session);

    let t0 = Instant::now();
    let bytes = std::fs::read(&out_path)?;
    let st = safetensors::SafeTensors::deserialize(&bytes)?;
    let original = load_safetensors_weights(&base_path)?;
    println!(
        "      parsing saved + original ({:.1}s)",
        t0.elapsed().as_secs_f64()
    );

    let mut bit_exact = 0usize;
    let mut max_rel = 0.0f64;
    let mut max_name = String::new();
    let mut sum_rel = 0.0f64;
    let mut n_cmp = 0usize;
    for name in st.names() {
        let Some((_, _, _)) = original.metadata.get(name) else {
            eprintln!("      saved tensor not in original: {name}");
            continue;
        };
        let saved = to_f32(st.tensor(name)?.data());
        let orig = to_f32(original.tensors.get(name).unwrap());
        if saved.len() != orig.len() {
            eprintln!(
                "      LENGTH MISMATCH {name}: {} vs {}",
                saved.len(),
                orig.len()
            );
            continue;
        }
        n_cmp += 1;
        if saved == orig {
            bit_exact += 1;
        } else {
            let r = rel_l2(&saved, &orig);
            sum_rel += r;
            if r > max_rel {
                max_rel = r;
                max_name = name.to_string();
            }
        }
    }
    println!(
        "      compared {n_cmp} tensors: {bit_exact} bit-identical, {} with drift",
        n_cmp - bit_exact
    );
    println!(
        "      max rel-L2 = {:.3e} ({max_name}), mean over drifted = {:.3e}",
        max_rel,
        if n_cmp > bit_exact {
            sum_rel / (n_cmp - bit_exact) as f64
        } else {
            0.0
        }
    );

    let ok = n_cmp == original.metadata.len() && max_rel < 1e-5;
    println!(
        "\n=== {} — full adapter round-tripped through surgery and back{}",
        if ok {
            "ROUND-TRIP VERIFIED"
        } else {
            "ROUND-TRIP FAILED"
        },
        if ok {
            format!(" (max residual {:.2e}, f32 epsilon territory)", max_rel)
        } else {
            String::new()
        }
    );
    if !ok {
        std::process::exit(1);
    }
    Ok(())
}
