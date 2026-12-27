# The conformance contract

pesti runs the same model across heterogeneous backends: a CPU scalar oracle, blocked CPU
kernels, and CUDA PTX kernels using hardware approximations. This document is the single
specification every backend implements against. It is the authority the code points to; if
code and this document disagree, that is a bug in one of them.

Determinism *is* the product: backend selection changes speed, never — or only within the
declared bound — results.

Status: harness lives in `src/differential.rs`, enforced by `cargo run --bin conformance --
kernels`. Three violations were registered during development (F-1, F-2, F-3); all three are
resolved — the register below is kept as the audit trail.

## Guarantee tiers

Every (kernel, backend) pair declares exactly one tier:

| Tier | Requirement | When it applies |
|------|-------------|-----------------|
| `BitIdentical` | `f32::to_bits` equality with the oracle, element-wise | Reduction order is pinned by spec: single-tile GEMM, integer/quantized paths, CPU-vs-CPU parity |
| `BoundedError { atol, rtol }` | Every element satisfies `\|actual - expected\| <= atol + rtol * \|expected\|` (allclose form) | FP paths where accumulation order legitimately differs: multi-tile GEMM, GPU approx-trig RoPE |

**Within-backend determinism is a baseline requirement on every case, regardless of tier:**
same backend, same input, run twice → bit-identical output. A determinism violation is always
a hard `FAIL` — it indicates a race or uninitialized memory, never a tolerance question.

Tolerances are **provisional until a measurement campaign records observed error**. The
harness prints observed `max_abs`/`max_rel` for every case on every run; tolerances tighten
from data, not guesswork. A tolerance change is a spec change: update this table in the same
commit as the measurement that motivates it.

## Oracle rule

Every kernel has a scalar reference oracle, and **the oracle is the spec**. Backends are
implementations against it. Oracles live in `pesti-runner` (e.g. `apply_rope_cpu`) or in the
harness itself (`naive_gemm_f32`, `rope_independent`); an oracle must not share code with the
backend under test, or the comparison is tautological.

## Guarantee table (current state, 2026-12-27)

| Case | Backend | Tier | Expectation |
|------|---------|------|-------------|
| `rope_cpu_oracle_parity` | CPU (independent reimpl) | `BitIdentical` | Pass |
| `rope_cpu_offset_start37` | CPU (independent reimpl) | `BitIdentical` | Pass |
| `gemm_cpu_stub_parity` *(non-cuda builds)* | CPU stub trait `matmul` | `BoundedError {1e-5, 1e-5}` | Pass (F-2 fixed 2026-12-27; observed max_abs 0.0 — bit-identical on test input, tier stays BoundedError for cross-crate robustness) |
| `gemm_blocked_k32_beta0` *(cuda builds)* | CPU blocked kernel | `BitIdentical` | Pass (observed 0.0) |
| `gemm_blocked_k64_beta1` *(cuda builds)* | CPU blocked kernel | `BoundedError {1e-5, 1e-5}` | Pass (observed max_abs 1.9e-6, 2026-12-27) |
| `gemm_blocked_k64_beta0` *(cuda builds)* | CPU blocked kernel | `BoundedError {1e-5, 1e-5}` | Pass (F-1 fixed 2026-12-27; observed max_abs 1.7e-6 post-fix) |
| `rope_cuda_vs_cpu_pos0` *(cuda builds)* | CUDA PTX (`cos.approx`/`sin.approx`) | `BoundedError {1e-5, 1e-5}` | Pass (observed 6.3e-7 ≈ ISA bound 2^-20.5) |
| `rope_cuda_large_angle_pos4096` *(cuda builds)* | CUDA PTX | `BoundedError {5e-3, 5e-3}` | Pass (observed 5.7e-4; range reduction implementation-defined — margin ~9x) |

## Known-violations register

A case marked `KnownViolation(<id>)` that fails its tier is reported
`KNOWN-VIOLATION` and does **not** fail the suite. One that starts passing is reported
`UNEXPECTED-PASS` — the kernel was fixed or a tolerance moved, and this document must be
updated in the same change. Violations are removed from the register only when the case
passes its declared tier as a `Pass` expectation.

### F-1 — blocked GEMM overwrites across k-tiles when `beta = 0` (resolved 2026-12-27)

`pesti-runner/src/kernel/gemm.rs:196-213`: the tiled loop *assigned*
`c[i*n+j] = alpha * sum_tile + beta * c[i*n+j]` once per k-tile. With `beta = 0` each tile
overwrote the previous one, so only the last `TILE_K = 32` slice of the contraction
contributed. Correct for `k <= 32` and for `beta = 1` (the recursion accumulates); wrong for
`beta = 0, k > 32` — which is the common inference GEMM shape (`alpha * A @ B`, no residual).

- Case: `gemm_blocked_k64_beta0` (proved it empirically; observed divergence was O(1): max_abs 6.96).
- **Resolution**: pre-scale `C` by `beta` once before the tile loops, then accumulate per-tile
  partial sums (`c[i*n+j] += alpha * sum_tile`) — exactly the proposed fix. Post-fix observed
  max_abs 1.7e-6 (reassociation scale, same as the beta=1 path); case flipped to `Pass`.
  Single-tile `gemm_blocked_k32_beta0` stays `BitIdentical` (pre-scale + accumulate is exact
  for one tile under round-to-nearest).
- Re-tier note: the fix changes accumulation order vs the single-pass oracle, so the target
  tier stays `BoundedError`, not `BitIdentical`.
- Production reachability (confirmed 2026-12-27): `InferenceEngine.cpu_gemm` is this kernel in
  cuda builds (`inference_engine.rs:44,68`). The GPU-failure fallback at
  `inference_engine.rs:315-326` forwards the caller's `beta`; `transformer/linear.rs:241` calls
  `matmul(1.0, &a, b, 0.0, …)` with `k = in_features` (≫ TILE_K). So any cuda-build inference
  that fell back to CPU GEMM computed only the last 32-wide k-slice — this was a live
  correctness bug, not just a test finding. Fixed.

### F-2 — CPU-only builds export a silent no-op GEMM (resolved 2026-12-27)

`pesti-runner/src/kernel/gemm_stub.rs:126-139`: without the `cuda` feature,
`CpuGemmKernel::matmul` returned `Ok(())` having written nothing — and its `is_available()`
returned `true`, so callers could not detect the stub. The real blocked kernel
exists only behind the feature gate (`gemm.rs`). Worse than a fallback-only problem: in
non-cuda builds `InferenceEngine.gemm` **is** this stub (`inference_engine.rs:63`), so every
GEMM on the engine's primary path produced zeros silently.

- Case: `gemm_stub_matmul_noop` (compiled in non-cuda builds; the no-op was deterministic, so
  this was a semantic violation, not a race).
- **Resolution**: implemented the stub's `matmul` as the naive single-pass reference — pre-scale
  C by beta, then accumulate `alpha * A @ B` with f32 accumulation (same structure as the
  F-1-fixed blocked path, without tiling; f16→f32 converted once up front). Chosen over
  `Err(NotAvailable)`: CPU-only builds are a legitimate configuration and must compute, not
  error. Case renamed to `gemm_cpu_stub_parity`, flipped to `Pass` under
  `BoundedError {1e-5, 1e-5}`; observed max_abs 0.0 on the test input (bit-identical), but the
  tier stays BoundedError because cross-crate FMA contraction is not guaranteed identical.

### F-3 — `DeviceBuffer::from_cuda_stream` could never allocate (fixed 2026-12-27)

`CudaMemoryBackend::new()` (`memory.rs:223`) leaves `device_info.total_memory = 0`, and
`alloc()` rejects every request while `total_memory == 0` (`memory.rs:296-303`). The
convenience constructor `DeviceBuffer::from_cuda_stream` (`device_buf.rs:238`) built the
backend without calling `try_init_device_info()`, so **every** allocation through it failed
with `AllocationFailed { max: 0 }`. Every example in pesti-runner calls `try_init_device_info()`
explicitly — the constructor was the outlier.

- Found by: first run of `rope_cuda_vs_cpu_pos0` / `rope_cuda_large_angle_pos4096` (H2D failure).
- Fix: call `try_init_device_info()` inside `from_cuda_stream` (`device_buf.rs`). Both rope CUDA
  cases stay `Expectation::Pass`; no register entry needed once the fix lands.

## Enforcement

```bash
# CPU-only cases (no GPU required; CI-safe)
cargo run --bin conformance -- kernels

# Full suite incl. CUDA rope + real blocked GEMM (needs pesti-runner/cuda + a device)
cargo run --bin conformance --features cuda -- kernels

# Single case / substring filter
cargo run --bin conformance -- kernels --filter rope_cuda
```

Exit code is 1 iff any case produced an unexpected `FAIL` (tier violation without a register
entry, determinism break, harness error, or length mismatch). `KNOWN-VIOLATION`,
`UNEXPECTED-PASS`, and `SKIPPED` (no device) do not fail the run.

## Adding a kernel case

1. Write or locate the oracle. If none exists, write one in `differential.rs` that shares no
   code with the backend under test.
2. Declare the tier from the table above's rules — `BitIdentical` only when reduction order
   is pinned; otherwise `BoundedError` with tolerances justified by measurement.
3. Add a `KernelCase` constructor in `differential.rs` and register it in `all_cases()`
   (feature-gate CUDA cases behind `#[cfg(feature = "cuda")]`; probe device availability and
   return `CaseError::Unavailable` rather than failing).
4. Add a row to the guarantee table here. If current behavior violates the tier, add a
   register entry (F-n) and mark the case `KnownViolation` — do not weaken the tier to make
   red go green.