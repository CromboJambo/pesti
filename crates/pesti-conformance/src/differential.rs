//! Kernel-level differential conformance harness.
//!
//! Executable form of `CONFORMANCE.md` (crate root): every case pairs an **oracle**
//! with a **backend**, declares a [`GuaranteeTier`], and reports whether observed
//! behavior matches the declared expectation. Oracles share no code with the
//! backends under test — a comparison against shared code is tautological.
//!
//! Baseline requirement on every case: **within-backend determinism** (same input,
//! run twice, bit-identical). A determinism break is always an unexpected `Fail`,
//! regardless of tier or register entry — it indicates a race or uninitialized
//! memory, never a tolerance question.

use half::f16;
use pesti_runner::kernel::{DeviceBuffer, GemmKernel, apply_rope_cpu};

// ---------------------------------------------------------------------------
// Tiers, verdicts, expectations
// ---------------------------------------------------------------------------

/// Numerical guarantee a (kernel, backend) pair must meet against its oracle.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum GuaranteeTier {
    /// `f32::to_bits` equality with the oracle, element-wise. Only for paths
    /// where reduction order is pinned by spec.
    BitIdentical,
    /// Per-element allclose: `|actual - expected| <= atol + rtol * |expected|`.
    BoundedError { atol: f32, rtol: f32 },
}

impl GuaranteeTier {
    pub fn describe(&self) -> String {
        match self {
            Self::BitIdentical => "BitIdentical".to_string(),
            Self::BoundedError { atol, rtol } => {
                format!("BoundedError(atol={atol}, rtol={rtol})")
            }
        }
    }
}

/// What the known-violations register says about a case before it runs.
#[derive(Debug, Clone)]
pub enum Expectation {
    /// The case must meet its tier. Failure is an unexpected `Fail`.
    Pass,
    /// The case is documented as violating its tier (register entry F-n).
    /// Violating is `KnownViolation` (suite-green); meeting the tier anyway
    /// is `UnexpectedPass` — the spec must be updated.
    KnownViolation(&'static str),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verdict {
    Pass,
    Fail,
    KnownViolation,
    UnexpectedPass,
    Skipped,
}

impl Verdict {
    pub fn label(&self) -> &'static str {
        match self {
            Verdict::Pass => "PASS",
            Verdict::Fail => "FAIL",
            Verdict::KnownViolation => "KNOWN-VIOLATION",
            Verdict::UnexpectedPass => "UNEXPECTED-PASS",
            Verdict::Skipped => "SKIPPED",
        }
    }

    /// Only `Fail` fails the suite (exit code 1).
    pub fn is_suite_failure(&self) -> bool {
        matches!(self, Verdict::Fail)
    }
}

fn reconcile(expectation: &Expectation, tier_ok: bool, determinism_ok: bool) -> Verdict {
    if !determinism_ok {
        return Verdict::Fail;
    }
    match expectation {
        Expectation::Pass if tier_ok => Verdict::Pass,
        Expectation::Pass => Verdict::Fail,
        Expectation::KnownViolation(_) if !tier_ok => Verdict::KnownViolation,
        Expectation::KnownViolation(_) => Verdict::UnexpectedPass,
    }
}

// ---------------------------------------------------------------------------
// Comparison
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct Comparison {
    pub n_elements: usize,
    pub length_mismatch: bool,
    pub bit_identical: bool,
    /// Per-element allclose satisfaction for the declared tier (always true
    /// for `BitIdentical` tiers — that check is `bit_identical`).
    pub within_tolerance: bool,
    pub max_abs_err: f32,
    /// Relative error with the denominator floored at 1e-6 of expected
    /// magnitude, to keep the metric finite near zero. Reporting only; the
    /// pass/fail criterion is the allclose form above.
    pub max_rel_err: f32,
    pub first_divergence: Option<usize>,
}

pub fn compare_f32(expected: &[f32], actual: &[f32], tier: &GuaranteeTier) -> Comparison {
    if expected.len() != actual.len() {
        return Comparison {
            n_elements: expected.len().min(actual.len()),
            length_mismatch: true,
            bit_identical: false,
            within_tolerance: false,
            max_abs_err: f32::INFINITY,
            max_rel_err: f32::INFINITY,
            first_divergence: None,
        };
    }

    let mut bit_identical = true;
    let mut within_tolerance = true;
    let mut max_abs_err = 0.0f32;
    let mut max_rel_err = 0.0f32;
    let mut first_divergence = None;

    for (i, (e, a)) in expected.iter().zip(actual.iter()).enumerate() {
        if e.to_bits() != a.to_bits() {
            bit_identical = false;
            if first_divergence.is_none() {
                first_divergence = Some(i);
            }
        }
        let abs_err = (a - e).abs();
        let rel_err = abs_err / e.abs().max(1e-6);
        max_abs_err = max_abs_err.max(abs_err);
        max_rel_err = max_rel_err.max(rel_err);
        if let GuaranteeTier::BoundedError { atol, rtol } = tier {
            // NaN fails: `!(nan <= x)` is true.
            if !(abs_err <= atol + rtol * e.abs()) {
                within_tolerance = false;
            }
        }
    }

    Comparison {
        n_elements: expected.len(),
        length_mismatch: false,
        bit_identical,
        within_tolerance,
        max_abs_err,
        max_rel_err,
        first_divergence,
    }
}

// ---------------------------------------------------------------------------
// Case plumbing
// ---------------------------------------------------------------------------

#[derive(Debug)]
pub enum CaseError {
    /// Backend hardware/toolchain absent (e.g. no CUDA device). Suite-skipped.
    Unavailable(String),
    /// The harness or the backend errored. Unexpected `Fail`.
    Harness(String),
}

pub struct CaseOutputs {
    pub oracle: Vec<f32>,
    pub backend: Vec<f32>,
    /// Second run of the same backend on the same input, for the determinism check.
    pub backend_rerun: Vec<f32>,
}

pub struct KernelCase {
    pub name: &'static str,
    pub backend: &'static str,
    pub tier: GuaranteeTier,
    pub expectation: Expectation,
    pub notes: &'static str,
    pub run: Box<dyn Fn() -> Result<CaseOutputs, CaseError>>,
}

pub struct ComparisonReport {
    pub case: &'static str,
    pub backend: &'static str,
    pub tier: String,
    pub verdict: Verdict,
    pub comparison: Option<Comparison>,
    pub detail: String,
}

pub struct SuiteReport {
    pub reports: Vec<ComparisonReport>,
}

impl SuiteReport {
    pub fn unexpected_failures(&self) -> usize {
        self.reports
            .iter()
            .filter(|r| r.verdict.is_suite_failure())
            .count()
    }

    pub fn print(&self) {
        println!(
            "{:<34} {:<22} {:<30} {:<17} {:>12} {:>12}",
            "CASE", "BACKEND", "TIER", "VERDICT", "MAX_ABS", "MAX_REL"
        );
        for r in &self.reports {
            let (ma, mr) = r
                .comparison
                .as_ref()
                .map(|c| (c.max_abs_err, c.max_rel_err))
                .unwrap_or((f32::NAN, f32::NAN));
            println!(
                "{:<34} {:<22} {:<30} {:<17} {:>12.3e} {:>12.3e}",
                r.case,
                r.backend,
                r.tier,
                r.verdict.label(),
                ma,
                mr
            );
            if !r.detail.is_empty() {
                println!("    └─ {}", r.detail);
            }
        }
        let fails = self.unexpected_failures();
        println!(
            "\n{} case(s), {} unexpected failure(s){}",
            self.reports.len(),
            fails,
            if fails > 0 { " — SUITE FAILED" } else { "" }
        );
    }
}

pub fn run_case(case: &KernelCase) -> ComparisonReport {
    let outputs = match (case.run)() {
        Ok(o) => o,
        Err(CaseError::Unavailable(reason)) => {
            return ComparisonReport {
                case: case.name,
                backend: case.backend,
                tier: case.tier.describe(),
                verdict: Verdict::Skipped,
                comparison: None,
                detail: reason,
            };
        }
        Err(CaseError::Harness(e)) => {
            return ComparisonReport {
                case: case.name,
                backend: case.backend,
                tier: case.tier.describe(),
                verdict: Verdict::Fail,
                comparison: None,
                detail: format!("harness/backend error: {e}"),
            };
        }
    };

    let determinism_ok = outputs.backend.len() == outputs.backend_rerun.len()
        && outputs
            .backend
            .iter()
            .zip(outputs.backend_rerun.iter())
            .all(|(a, b)| a.to_bits() == b.to_bits());

    let comparison = compare_f32(&outputs.oracle, &outputs.backend, &case.tier);
    let tier_ok = match case.tier {
        GuaranteeTier::BitIdentical => comparison.bit_identical,
        GuaranteeTier::BoundedError { .. } => comparison.within_tolerance,
    };
    let verdict = reconcile(&case.expectation, tier_ok, determinism_ok);

    let mut detail = String::new();
    if comparison.length_mismatch {
        detail = format!(
            "length mismatch: oracle={} backend={}",
            outputs.oracle.len(),
            outputs.backend.len()
        );
    } else if let Some(i) = comparison.first_divergence {
        detail = format!("first divergence at element {i}");
    }
    if !determinism_ok {
        let suffix = "WITHIN-BACKEND DETERMINISM BROKEN";
        detail = if detail.is_empty() {
            suffix.to_string()
        } else {
            format!("{detail}; {suffix}")
        };
    }

    ComparisonReport {
        case: case.name,
        backend: case.backend,
        tier: case.tier.describe(),
        verdict,
        comparison: Some(comparison),
        detail,
    }
}

/// The full case registry. Feature-gated: CUDA-backend cases require the
/// `cuda` feature; the CPU GEMM parity case exists only in non-cuda builds
/// (where the stub trait is what ships).
pub fn all_cases() -> Vec<KernelCase> {
    let mut cases = vec![
        rope_cpu_oracle_parity(),
        rope_cpu_offset_start37(),
        softmax_cpu_vs_f64_oracle(),
        delta_kvcache_bound_holds(),
    ];

    #[cfg(feature = "cuda")]
    cases.extend([
        gemm_blocked_k32_beta0(),
        gemm_blocked_k64_beta1(),
        gemm_blocked_k64_beta0(),
        rope_cuda_vs_cpu_pos0(),
        rope_cuda_large_angle(),
    ]);

    #[cfg(not(feature = "cuda"))]
    cases.push(gemm_cpu_stub_parity());

    cases
}

pub fn run_suite(filter: Option<&str>) -> SuiteReport {
    let reports = all_cases()
        .iter()
        .filter(|c| filter.is_none_or(|f| c.name.contains(f)))
        .map(run_case)
        .collect();
    SuiteReport { reports }
}

// ---------------------------------------------------------------------------
// Deterministic inputs (no rand dependency; stable across runs and platforms)
// ---------------------------------------------------------------------------

fn det_inputs(seed: u64, len: usize) -> Vec<f32> {
    // LCG (Knuth MMIX constants), mapped to [-1, 1).
    let mut state = seed;
    (0..len)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let x = ((state >> 33) as f32) / ((1u64 << 31) as f32);
            x * 2.0 - 1.0
        })
        .collect()
}

fn to_f16(v: &[f32]) -> Vec<f16> {
    v.iter().map(|x| f16::from_f32(*x)).collect()
}

/// Device ordinal for CUDA-backend cases. Override with `PESTI_CONFORMANCE_DEVICE`
/// (default 0) so the same suite runs against every GPU in the fleet and
/// per-arch observations can be recorded in CONFORMANCE.md.
#[cfg(feature = "cuda")]
fn conformance_device() -> usize {
    std::env::var("PESTI_CONFORMANCE_DEVICE")
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(0)
}

// ---------------------------------------------------------------------------
// Oracles (harness-local; independent of pesti-runner implementations)
// ---------------------------------------------------------------------------

/// Naive reference GEMM mirroring the documented contract `C = alpha*A@B + beta*C`:
/// single-pass i-j-k ascending accumulation, f16 inputs converted to f32 once.
pub fn naive_gemm_f32(
    a: &[f16],
    b: &[f16],
    c_init: &[f32],
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    beta: f32,
) -> Vec<f32> {
    let a_f: Vec<f32> = a.iter().copied().map(f16::to_f32).collect();
    let b_f: Vec<f32> = b.iter().copied().map(f16::to_f32).collect();
    let mut out = vec![0.0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut sum = 0.0f32;
            for l in 0..k {
                sum += a_f[i * k + l] * b_f[l * n + j];
            }
            out[i * n + j] = alpha * sum + beta * c_init[i * n + j];
        }
    }
    out
}

/// Independent RoPE re-implementation for parity testing.
///
/// Different loop structure from the oracle (per-position cos/sin tables hoisted
/// out of the head loop) but the same per-element operation order, so
/// `BitIdentical` is achievable by construction; any divergence indicates an
/// indexing or layout bug in one of the two.
fn rope_independent(
    data: &mut [f32],
    num_heads: usize,
    seq_len: usize,
    start_pos: usize,
    head_dim: usize,
    base: f32,
) {
    let dim_half = head_dim / 2;

    // Hoisted rotation tables: [pos * dim_half + i].
    let mut cos_tab = vec![0.0f32; seq_len * dim_half];
    let mut sin_tab = vec![0.0f32; seq_len * dim_half];
    for pos in 0..seq_len {
        let actual_pos = start_pos + pos;
        for i in 0..dim_half {
            let freq = base.powf(-(i as f32) / dim_half as f32);
            let angle = actual_pos as f32 * freq;
            cos_tab[pos * dim_half + i] = angle.cos();
            sin_tab[pos * dim_half + i] = angle.sin();
        }
    }

    for pos in 0..seq_len {
        for head in 0..num_heads {
            let row = pos * num_heads * head_dim + head * head_dim;
            for i in 0..dim_half {
                let cos = cos_tab[pos * dim_half + i];
                let sin = sin_tab[pos * dim_half + i];
                let x = data[row + i];
                let y = data[row + i + dim_half];
                data[row + i] = x * cos - y * sin;
                data[row + i + dim_half] = x * sin + y * cos;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Cases: RoPE CPU parity (both feature configs)
// ---------------------------------------------------------------------------

fn rope_cpu_case(
    name: &'static str,
    num_heads: usize,
    seq_len: usize,
    head_dim: usize,
    start_pos: usize,
) -> KernelCase {
    KernelCase {
        name,
        backend: "cpu-independent-reimpl",
        tier: GuaranteeTier::BitIdentical,
        expectation: Expectation::Pass,
        notes: "Oracle apply_rope_cpu vs independent table-based reimplementation; same per-element op order, different loop structure.",
        run: Box::new(move || -> Result<CaseOutputs, CaseError> {
            const BASE: f32 = 10000.0;
            let n = num_heads * seq_len * head_dim;
            let q_in = det_inputs(0xC0FFEE_0001, n);
            let k_in = det_inputs(0xC0FFEE_0002, n);

            let mut oq = q_in.clone();
            let mut ok = k_in.clone();
            apply_rope_cpu(&mut oq, num_heads, seq_len, start_pos, head_dim, BASE);
            apply_rope_cpu(&mut ok, num_heads, seq_len, start_pos, head_dim, BASE);
            let mut oracle = oq;
            oracle.extend_from_slice(&ok);

            let run_once = || {
                let mut bq = q_in.clone();
                let mut bk = k_in.clone();
                rope_independent(&mut bq, num_heads, seq_len, start_pos, head_dim, BASE);
                rope_independent(&mut bk, num_heads, seq_len, start_pos, head_dim, BASE);
                let mut out = bq;
                out.extend_from_slice(&bk);
                out
            };

            Ok(CaseOutputs {
                oracle,
                backend: run_once(),
                backend_rerun: run_once(),
            })
        }),
    }
}

fn rope_cpu_oracle_parity() -> KernelCase {
    rope_cpu_case("rope_cpu_oracle_parity", 4, 8, 16, 0)
}

fn rope_cpu_offset_start37() -> KernelCase {
    rope_cpu_case("rope_cpu_offset_start37", 2, 4, 8, 37)
}

// ---------------------------------------------------------------------------
// Cases: GEMM (feature-dependent backend)
// ---------------------------------------------------------------------------

#[cfg(feature = "cuda")]
fn gemm_blocked_case(
    name: &'static str,
    tier: GuaranteeTier,
    expectation: Expectation,
    notes: &'static str,
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    beta: f32,
    c_init_random: bool,
) -> KernelCase {
    KernelCase {
        name,
        backend: "cpu-blocked-gemm",
        tier,
        expectation,
        notes,
        run: Box::new(move || -> Result<CaseOutputs, CaseError> {
            let a = to_f16(&det_inputs(0x9E3D_0001, m * k));
            let b = to_f16(&det_inputs(0x9E3D_0002, k * n));
            let c_init = if c_init_random {
                det_inputs(0x9E3D_0003, m * n)
            } else {
                vec![0.0f32; m * n]
            };

            let oracle = naive_gemm_f32(&a, &b, &c_init, m, n, k, alpha, beta);

            let run_once = || -> Result<Vec<f32>, CaseError> {
                let a_buf = DeviceBuffer::from_host(a.clone());
                let b_buf = DeviceBuffer::from_host(b.clone());
                let mut c_buf = DeviceBuffer::from_host(c_init.clone());
                pesti_runner::kernel::CpuGemmKernel::new()
                    .matmul(alpha, &a_buf, &b_buf, beta, &mut c_buf, m, n, k)
                    .map_err(|e| CaseError::Harness(format!("matmul: {e:?}")))?;
                Ok(c_buf.to_host())
            };

            Ok(CaseOutputs {
                oracle,
                backend: run_once()?,
                backend_rerun: run_once()?,
            })
        }),
    }
}

#[cfg(feature = "cuda")]
fn gemm_blocked_k32_beta0() -> KernelCase {
    gemm_blocked_case(
        "gemm_blocked_k32_beta0",
        GuaranteeTier::BitIdentical,
        Expectation::Pass,
        "k = TILE_K (single tile): accumulation order matches the oracle exactly.",
        16,
        16,
        32,
        1.0,
        0.0,
        false,
    )
}

#[cfg(feature = "cuda")]
fn gemm_blocked_k64_beta1() -> KernelCase {
    gemm_blocked_case(
        "gemm_blocked_k64_beta1",
        GuaranteeTier::BoundedError {
            atol: 1e-5,
            rtol: 1e-5,
        },
        Expectation::Pass,
        "Multi-tile with beta=1 accumulates correctly but reassociates vs the single-pass oracle. Measured max_abs 1.9e-6 (2026-12-27); tolerance ~5x.",
        16,
        16,
        64,
        1.0,
        1.0,
        true,
    )
}

#[cfg(feature = "cuda")]
fn gemm_blocked_k64_beta0() -> KernelCase {
    gemm_blocked_case(
        "gemm_blocked_k64_beta0",
        GuaranteeTier::BoundedError {
            atol: 1e-5,
            rtol: 1e-5,
        },
        Expectation::Pass,
        "F-1 fixed 2026-12-27 (pre-scale C by beta, accumulate per-tile). Multi-tile beta=0 now reassociates vs the single-pass oracle like the beta=1 path; pre-fix max_abs was 6.96.",
        16,
        16,
        64,
        1.0,
        0.0,
        false,
    )
}

#[cfg(not(feature = "cuda"))]
fn gemm_cpu_stub_parity() -> KernelCase {
    KernelCase {
        name: "gemm_cpu_stub_parity",
        backend: "cpu-gemm-stub",
        tier: GuaranteeTier::BoundedError {
            atol: 1e-5,
            rtol: 1e-5,
        },
        expectation: Expectation::Pass,
        notes: "F-2 fixed 2026-12-27: the non-cuda stub matmul was a silent no-op; it now computes the naive single-pass reference. Cross-crate FMA contraction keeps this BoundedError rather than BitIdentical.",
        run: Box::new(|| -> Result<CaseOutputs, CaseError> {
            let (m, n, k) = (8usize, 8usize, 8usize);
            let a = to_f16(&det_inputs(0x9E3D_0004, m * k));
            let b = to_f16(&det_inputs(0x9E3D_0005, k * n));
            let c_init = vec![0.0f32; m * n];

            let oracle = naive_gemm_f32(&a, &b, &c_init, m, n, k, 1.0, 0.0);

            let run_once = || -> Result<Vec<f32>, CaseError> {
                let a_buf = DeviceBuffer::from_host(a.clone());
                let b_buf = DeviceBuffer::from_host(b.clone());
                let mut c_buf = DeviceBuffer::from_host(c_init.clone());
                pesti_runner::kernel::CpuGemmKernel::new()
                    .matmul(1.0, &a_buf, &b_buf, 0.0, &mut c_buf, m, n, k)
                    .map_err(|e| CaseError::Harness(format!("stub matmul: {e:?}")))?;
                Ok(c_buf.to_host())
            };

            Ok(CaseOutputs {
                oracle,
                backend: run_once()?,
                backend_rerun: run_once()?,
            })
        }),
    }
}

// ---------------------------------------------------------------------------
// Cases: RoPE on CUDA PTX (cuda feature; device-probed)
// ---------------------------------------------------------------------------

#[cfg(feature = "cuda")]
fn rope_cuda_case(
    name: &'static str,
    tier: GuaranteeTier,
    expectation: Expectation,
    notes: &'static str,
    start_pos: usize,
) -> KernelCase {
    KernelCase {
        name,
        backend: "cuda-ptx-rope",
        tier,
        expectation,
        notes,
        run: Box::new(move || -> Result<CaseOutputs, CaseError> {
            const BASE: f32 = 10000.0;
            const HEADS: usize = 4;
            const SEQ: usize = 8;
            const HEAD_DIM: usize = 16;

            use cudarc::driver::safe::CudaContext;
            let device = conformance_device();
            if device != 0 {
                // pesti-runner's CUDA layer is device-0-only by construction
                // (CONFORMANCE.md F-6): raw cuMemAlloc_v2 without context
                // binding + for_default_device() info init + hardcoded
                // ordinal 0. Running on another ordinal fails with
                // CONTEXT_IS_DESTROYED; report SKIPPED until ordinal support
                // lands rather than a confusing FAIL.
                return Err(CaseError::Unavailable(format!(
                    "pesti-runner CUDA layer is device-0-only (F-6); \
                     set PESTI_CONFORMANCE_DEVICE=0 until ordinal support lands"
                )));
            }
            let ctx = CudaContext::new(device)
                .map_err(|e| CaseError::Unavailable(format!("no CUDA device {device}: {e:?}")))?;
            let stream = ctx.default_stream();

            let kernel = pesti_runner::kernel::CudaRopeKernelBuilder::new(ctx, stream.clone())
                .build()
                .map_err(|e| CaseError::Harness(format!("rope PTX module load: {e}")))?;
            let mut backend_mem = pesti_runner::kernel::CudaMemoryBackend::new(stream.clone());
            backend_mem.try_init_device_info();

            let n = HEADS * SEQ * HEAD_DIM;
            let q_in = det_inputs(0xB0_0001, n);
            let k_in = det_inputs(0xB0_0002, n);

            // Oracle: shipped CPU reference.
            let mut oq = q_in.clone();
            let mut ok = k_in.clone();
            apply_rope_cpu(&mut oq, HEADS, SEQ, start_pos, HEAD_DIM, BASE);
            apply_rope_cpu(&mut ok, HEADS, SEQ, start_pos, HEAD_DIM, BASE);
            let mut oracle = oq;
            oracle.extend_from_slice(&ok);

            // Backend: PTX kernel on fresh device buffers each run.
            let run_once = || -> Result<Vec<f32>, CaseError> {
                let mut qb = DeviceBuffer::from_cuda_stream(&stream, &q_in)
                    .map_err(|e| CaseError::Harness(format!("H2D q: {e:?}")))?;
                let mut kb = DeviceBuffer::from_cuda_stream(&stream, &k_in)
                    .map_err(|e| CaseError::Harness(format!("H2D k: {e:?}")))?;
                kernel
                    .apply_gpu(&mut qb, &mut kb, HEADS, SEQ, start_pos, HEAD_DIM, BASE)
                    .map_err(|e| CaseError::Harness(format!("apply_gpu: {e}")))?;
                let mut out = qb
                    .to_host_vec(&backend_mem)
                    .map_err(|e| CaseError::Harness(format!("D2H q: {e:?}")))?;
                let k_out = kb
                    .to_host_vec(&backend_mem)
                    .map_err(|e| CaseError::Harness(format!("D2H k: {e:?}")))?;
                out.extend_from_slice(&k_out);
                Ok(out)
            };

            Ok(CaseOutputs {
                oracle,
                backend: run_once()?,
                backend_rerun: run_once()?,
            })
        }),
    }
}

#[cfg(feature = "cuda")]
fn rope_cuda_vs_cpu_pos0() -> KernelCase {
    rope_cuda_case(
        "rope_cuda_vs_cpu_pos0",
        GuaranteeTier::BoundedError {
            atol: 1e-5,
            rtol: 1e-5,
        },
        Expectation::Pass,
        "PTX uses cos.approx/sin.approx + ex2/lg2 approx for freq. Measured max_abs 6.3e-7 (2026-12-27) — matches the PTX ISA in-range bound 2^-20.5 ≈ 6.8e-7, so arch-stable by spec.",
        0,
    )
}

#[cfg(feature = "cuda")]
fn rope_cuda_large_angle() -> KernelCase {
    rope_cuda_case(
        "rope_cuda_large_angle_pos4096",
        GuaranteeTier::BoundedError {
            atol: 5e-3,
            rtol: 5e-3,
        },
        Expectation::Pass,
        "start_pos=4096: angles up to ~4103 rad. Measured max_abs 5.7e-4 (2026-12-27). Large-angle range reduction is implementation-defined (outside the ISA [-pi,pi] guarantee), so margin stays generous (~9x).",
        4096,
    )
}

// ---------------------------------------------------------------------------
// Cases: softmax precision + delta-KV derived bound (both feature configs)
// ---------------------------------------------------------------------------

/// Softmax CPU kernel vs an f64 reference oracle.
///
/// The oracle computes max-subtracted softmax entirely in f64 and casts once
/// at the end, so divergence beyond f32 rounding indicates a precision or
/// stability bug in the shipping implementation (wrong max handling, overflow
/// before normalization, etc.). Edge-case semantics (all -inf logits) are out
/// of scope here — covered by pesti-runner unit tests.
fn softmax_cpu_vs_f64_oracle() -> KernelCase {
    KernelCase {
        name: "softmax_cpu_vs_f64_oracle",
        backend: "cpu-softmax-kernel",
        tier: GuaranteeTier::BoundedError {
            atol: 1e-6,
            rtol: 0.0,
        },
        expectation: Expectation::Pass,
        notes: "CpuSoftmaxKernel vs f64 reference (max-subtract, exp, sum, divide in f64; single cast at end). Tolerance from 2026-12-27 campaign: observed max_abs 7.5e-9 (N=256, logits [-10,10]); atol ~130x margin, headroom for larger N.",
        run: Box::new(|| -> Result<CaseOutputs, CaseError> {
            use pesti_runner::kernel::softmax::{CpuSoftmaxKernel, SoftmaxKernel};

            const N: usize = 256;
            // Logits in [-10, 10]: realistic range, exercises exp over ~4.4 orders.
            let logits: Vec<f32> = det_inputs(0x50F7_0001, N)
                .iter()
                .map(|x| x * 10.0)
                .collect();

            // f64 reference oracle.
            let max_val = logits
                .iter()
                .map(|&x| x as f64)
                .fold(f64::NEG_INFINITY, f64::max);
            let exps: Vec<f64> = logits
                .iter()
                .map(|&x| ((x as f64) - max_val).exp())
                .collect();
            let sum: f64 = exps.iter().sum();
            let oracle: Vec<f32> = exps.iter().map(|e| (*e / sum) as f32).collect();

            let kernel = CpuSoftmaxKernel::new();
            let backend = kernel
                .forward(&logits)
                .map_err(|e| CaseError::Harness(format!("softmax error: {e}")))?;
            let rerun = kernel
                .forward(&logits)
                .map_err(|e| CaseError::Harness(format!("softmax rerun: {e}")))?;

            Ok(CaseOutputs {
                oracle,
                backend,
                backend_rerun: rerun,
            })
        }),
    }
}

/// Delta-KV quantizer against its derived error bound E(n) ≤ n·δ/2.
///
/// The only BoundedError case whose tolerance is DERIVED (theorem), not
/// measured: with per-delta quantization error ≤ δ/2 (round-to-nearest via
/// floor, no clipping), the triangle inequality bounds reconstruction error
/// at position n by n·δ/2 from the anchor. Enforced twice: per position
/// inside run() (with a few-ulp slack for f32 accumulation noise) and at
/// harness level via compare_f32 with atol = worst-position bound.
///
/// Precondition: deltas generated within ±100δ so no clipping occurs —
/// clipping would legitimately break the δ/2 per-delta bound; the case
/// asserts the precondition and errors (Harness) if violated. Both sides use
/// identical f32 accumulation order, so their difference isolates quantization
/// propagation — the theorem's actual subject.
fn delta_kvcache_bound_holds() -> KernelCase {
    KernelCase {
        name: "delta_kvcache_bound_holds",
        backend: "cpu-delta-quantizer",
        tier: GuaranteeTier::BoundedError {
            // (N-1)·δ/2 with N=64, δ=0.01 — derived from the theorem, not measured.
            atol: 0.315,
            rtol: 0.0,
        },
        expectation: Expectation::Pass,
        notes: "DeltaQuantizer round-trip vs derived bound E(n) <= n*delta/2 (triangle inequality; no-clip precondition enforced in-case). atol is the worst-position bound (63 * 0.01 / 2 = 0.315).",
        run: Box::new(|| -> Result<CaseOutputs, CaseError> {
            use pesti_runner::kernel::delta_kvcache::DeltaQuantizer;

            const N: usize = 64; // positions n = 0..=N (n=0 is the anchor)
            const DELTA: f32 = 0.01;
            let quant = DeltaQuantizer::new(DELTA);

            // Deterministic deltas within ±100δ (no-clip precondition; clip range ±127δ).
            let deltas: Vec<f32> = det_inputs(0x0D31_7A01, N)
                .iter()
                .map(|x| x * 100.0 * DELTA)
                .collect();

            // Quantize → dequantize; assert the no-clip precondition holds.
            let mut quantized = Vec::with_capacity(N);
            for &d in &deltas {
                let (_, qd, clipped) = quant.quantize(d);
                if clipped {
                    return Err(CaseError::Harness(format!(
                        "generator violated no-clip precondition: delta {d} exceeds ±127δ"
                    )));
                }
                quantized.push(qd);
            }

            // Same-order f32 accumulation on both sides.
            let mut oracle = Vec::with_capacity(N + 1);
            let mut backend = Vec::with_capacity(N + 1);
            let mut acc_o = 0.0f32;
            let mut acc_b = 0.0f32;
            oracle.push(acc_o);
            backend.push(acc_b);
            for i in 0..N {
                acc_o += deltas[i];
                acc_b += quantized[i];
                oracle.push(acc_o);
                backend.push(acc_b);

                // Per-position theorem check with few-ulp slack for f32 noise.
                let n = (i + 1) as f32;
                let bound = quant.error_bound_at(i + 1) + 1e-6 * n.max(1.0);
                let err = (backend[i + 1] - oracle[i + 1]).abs();
                if err > bound {
                    return Err(CaseError::Harness(format!(
                        "derived bound violated at position {}: |err|={err:.3e} > n·δ/2={:.3e}",
                        i + 1,
                        quant.error_bound_at(i + 1)
                    )));
                }
            }

            // DeltaQuantizer is a pure function of its input; the rerun field
            // exists for backends that could be nondeterministic (GPU).
            let rerun = backend.clone();
            Ok(CaseOutputs {
                oracle,
                backend,
                backend_rerun: rerun,
            })
        }),
    }
}

// ---------------------------------------------------------------------------
// Unit tests (CPU-only; always run under `cargo test`)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compare_identical_is_bit_identical() {
        let v = vec![1.0f32, -2.5, 0.0, f32::from_bits(0x8000_0000)]; // includes -0.0
        let c = compare_f32(&v, &v, &GuaranteeTier::BitIdentical);
        assert!(c.bit_identical);
        assert!(c.within_tolerance);
        assert_eq!(c.first_divergence, None);
        assert_eq!(c.max_abs_err, 0.0);
    }

    #[test]
    fn compare_one_ulp_breaks_bit_identity_but_not_loose_tolerance() {
        let e = vec![2.0f32];
        let a = vec![f32::from_bits(2.0f32.to_bits() + 1)];
        let tight = compare_f32(
            &e,
            &a,
            &GuaranteeTier::BoundedError {
                atol: 1e-9,
                rtol: 0.0,
            },
        );
        assert!(!tight.bit_identical);
        assert!(!tight.within_tolerance);
        assert_eq!(tight.first_divergence, Some(0));

        let loose = compare_f32(
            &e,
            &a,
            &GuaranteeTier::BoundedError {
                atol: 1.0,
                rtol: 0.5,
            },
        );
        assert!(!loose.bit_identical);
        assert!(loose.within_tolerance);
    }

    #[test]
    fn allclose_boundary_is_inclusive() {
        // Exactly representable in f32: e=4.0, atol=0.5, rtol=0.25 -> bound 1.5.
        let tier = GuaranteeTier::BoundedError {
            atol: 0.5,
            rtol: 0.25,
        };
        let at_bound = compare_f32(&[4.0f32], &[5.5f32], &tier);
        assert!(
            at_bound.within_tolerance,
            "|a-e| == atol + rtol*|e| must pass"
        );

        // One ulp above the bound: bit-increment 5.5 (ulp = 2^-21 ≈ 4.77e-7, exact in f32).
        let over = compare_f32(&[4.0f32], &[f32::from_bits(5.5f32.to_bits() + 1)], &tier);
        assert!(!over.within_tolerance);
    }

    #[test]
    fn length_mismatch_is_a_failure() {
        let c = compare_f32(&[1.0f32, 2.0], &[1.0f32], &GuaranteeTier::BitIdentical);
        assert!(c.length_mismatch);
        assert!(!c.bit_identical);
        assert!(c.max_abs_err.is_infinite());
    }

    #[test]
    fn reconcile_covers_all_combinations() {
        // Determinism break overrides everything.
        assert_eq!(reconcile(&Expectation::Pass, true, false), Verdict::Fail);
        assert_eq!(
            reconcile(&Expectation::KnownViolation("F-1"), true, false),
            Verdict::Fail
        );
        assert_eq!(reconcile(&Expectation::Pass, true, true), Verdict::Pass);
        assert_eq!(reconcile(&Expectation::Pass, false, true), Verdict::Fail);
        assert_eq!(
            reconcile(&Expectation::KnownViolation("F-1"), false, true),
            Verdict::KnownViolation
        );
        assert_eq!(
            reconcile(&Expectation::KnownViolation("F-1"), true, true),
            Verdict::UnexpectedPass
        );
    }

    #[test]
    fn naive_gemm_known_values() {
        // A = [[1,2],[3,4]], B = [[5,6],[7,8]] -> C = [[19,22],[43,50]] (exact in f32).
        let a = to_f16(&[1.0, 2.0, 3.0, 4.0]);
        let b = to_f16(&[5.0, 6.0, 7.0, 8.0]);
        let c = naive_gemm_f32(&a, &b, &[0.0; 4], 2, 2, 2, 1.0, 0.0);
        assert_eq!(c, vec![19.0, 22.0, 43.0, 50.0]);

        // beta path: C = 2*A@B + 3*C_init.
        let c2 = naive_gemm_f32(&a, &b, &[1.0; 4], 2, 2, 2, 2.0, 3.0);
        assert_eq!(c2, vec![41.0f32, 47.0, 89.0, 103.0]); // 2*19+3, 2*22+3, 2*43+3, 2*50+3
    }

    #[test]
    fn rope_independent_matches_oracle_bit_identically() {
        // Pins CPU parity as a unit test, independent of the suite runner.
        let (heads, seq, hd, start) = (2usize, 3usize, 4usize, 5usize);
        let n = heads * seq * hd;
        let input = det_inputs(0x5EED, n);

        let mut oracle = input.clone();
        apply_rope_cpu(&mut oracle, heads, seq, start, hd, 10000.0);

        let mut indep = input.clone();
        rope_independent(&mut indep, heads, seq, start, hd, 10000.0);

        for (i, (o, b)) in oracle.iter().zip(indep.iter()).enumerate() {
            assert_eq!(
                o.to_bits(),
                b.to_bits(),
                "bit divergence at element {i}: oracle={o} indep={b}"
            );
        }
    }

    #[test]
    fn det_inputs_are_stable_and_bounded() {
        let a = det_inputs(42, 256);
        let b = det_inputs(42, 256);
        assert_eq!(a, b);
        assert!(a.iter().all(|x| (-1.0..1.0).contains(x)));
        // Different seeds diverge (sanity: not degenerate).
        assert_ne!(det_inputs(42, 16), det_inputs(43, 16));
    }

    #[test]
    fn suite_registry_is_nonempty_and_names_unique() {
        let cases = all_cases();
        assert!(!cases.is_empty());
        let mut names: Vec<_> = cases.iter().map(|c| c.name).collect();
        names.sort_unstable();
        let n = names.len();
        names.dedup();
        assert_eq!(names.len(), n, "duplicate case names in registry");
    }
}
