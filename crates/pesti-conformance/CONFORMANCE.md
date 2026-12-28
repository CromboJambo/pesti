# The conformance contract

pesti runs the same model across heterogeneous backends: a CPU scalar oracle, blocked CPU
kernels, and CUDA PTX kernels using hardware approximations. This document is the single
specification every backend implements against. It is the authority the code points to; if
code and this document disagree, that is a bug in one of them.

Determinism *is* the product: backend selection changes speed, never — or only within the
declared bound — results.

Status: harness lives in `src/differential.rs`, enforced by `cargo run --bin conformance --
kernels` and gated in CI (`.github/workflows/conformance.yml` — runs on push to main, the
branch this repo actually pushes to). Nine findings have been registered during development
(F-1 … F-9); all nine are resolved — F-7 at routing level, the rest in place — and the
register below is kept as the audit trail. A crate-wide F-1-class audit on 2026-12-27 found
zero live instances in compiled code.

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
| `softmax_cpu_vs_f64_oracle` *(both configs)* | CPU softmax kernel vs f64 reference | `BoundedError {1e-6, 0}` | Pass (observed max_abs 7.5e-9, 2026-12-27 campaign; atol ~130x margin, headroom for larger N) |
| `delta_kvcache_bound_holds` *(both configs)* | DeltaQuantizer round-trip | `BoundedError {0.315, 0}` — **derived** (theorem E(n) ≤ n·δ/2), not measured | Pass (observed max_abs 1.6e-2 vs worst-position bound 0.315; per-position check enforced in-case, no-clip precondition asserted) |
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

### F-4 — `softmax_cuda` is a CPU fallback masquerading as a GPU backend (fixed 2026-12-27 — honest availability; latent, never fired)

`pesti-runner/src/kernel/softmax.rs:29-36`: `softmax_cuda` computes on the CPU ("For now,
fall back to CPU for the actual computation — the GPU transfer methods require updating to
match cudarc's current API") while `CudaSoftmaxKernel::is_available()` returns `true`
("Assume available if kernel is compiled in", softmax.rs:103-105) without probing a device.

- Severity: results are *correct* (it literally calls the CPU oracle), so this is not a
  correctness bug — it is a backend-identity violation: dispatch would believe it received
  GPU acceleration and pay for nothing, and any perf claim built on `CudaSoftmaxKernel` is
  false. Same honesty class as F-2 (availability lying about what the backend does).
- Reachability (checked 2026-12-27): **latent** — no construction site for
  `CudaSoftmaxKernel::new` / `SoftmaxKernelBuilder::cuda` exists outside softmax.rs itself;
  nothing in production builds it today. The trap is loaded, not fired.
- Fix shape: either implement the real GPU softmax (the PTX loader pattern from rope/gemm
  applies) or make `is_available()` probe and return false / `Err(NotAvailable)` until then.
  Silent CPU fallback behind a CUDA name is the worst option (F-2's lesson).
- Fixed 2026-12-27 (honest-availability option): `CudaSoftmaxKernel::is_available()` now
  returns `false` with a comment pointing at the PTX asset path for real integration;
  `forward()` keeps the CPU fallback — values were never wrong, the availability claim was.
  Real GPU softmax (wiring `ptx/softmax.ptx`, which already exists in the repo) remains the
  productive resolution and would flip availability to a device probe. The existing
  `gpu_softmax_integration.rs` test only exercises the CPU builder — unaffected.

### F-5 — `CudaAttentionKernel::forward` returns zeros while claiming availability (fixed 2026-12-27 — fail-loudly; latent, never fired)

`pesti-runner/src/kernel/attention.rs:364-384` (cuda builds only; mod.rs:68-73 gates the
module): `forward` ignores every argument and returns
`DeviceBuffer::zeros(num_heads * head_dim)` — "For now, return zeros - placeholder until
full WGMMA integration" (attention.rs:376) — while `is_available()` hardcodes `true`
("For now, always return true as we have the infrastructure ready", attention.rs:380-384).
The builder even prints "WGMMA builder created …" (attention.rs:407-413) before handing back
a kernel that computes nothing. Note the cfg shadowing: in non-cuda builds the same name
resolves to `attention_stub.rs`'s honest stub (`Err(NotAvailable)` + `is_available() ==
false`) — the cuda build is the one with the loaded gun.

- Severity if reached: silent zero attention output on a cuda build — worse than F-2's GEMM
  zeros because attention errors compound per layer into garbage generation with no error
  signal anywhere.
- Reachability (checked 2026-12-27): **latent** — `CudaAttentionKernelBuilder::new` has no
  call site outside attention.rs; `DispatchContext::dispatch_attention` (dispatch.rs:954-1017)
  explicitly routes to `cpu_attention` ("CPU-only path to eliminate H2D overhead"). Nothing
  constructs the zeros kernel today.
- Fix shape: same as F-4 — real WGMMA integration, or `is_available() → false` +
  `Err(NotAvailable)` until it exists. The zeros placeholder must never ship behind an
  availability claim.
- Fixed 2026-12-27 (fail-loudly option): `forward` now returns `Err(AttentionError::NotAvailable)`
  instead of zeros, and `is_available()` returns `false` — matching the honest stub pattern
  from attention_stub.rs (whose inner cfg gating excludes it from every build; noted for
  cleanup). Real WGMMA/tcgen05 integration (Option B) remains the productive resolution. The
  builder's "WGMMA builder created" print is now harmless scaffolding: anything built through
  it errors on forward instead of emitting zeros.

### Deferred: q4_K round-trip case (resolved 2026-12-27 by F-10 fix)

The planned `q4k_quantize` round-trip case (BitIdentical candidate) was deferred on the
premise that no reusable dequantization oracle existed in the workspace. That premise was
stale even at registration time: `gguf_weight_loader::dequantize_tensor` implements the
canonical superblock decoders and is empirically validated by FFI text agreement. The
round-trip case now exists as `pesti-runner/tests/quant_tile_roundtrip.rs` (tile windows vs
whole-tensor oracle on real GGUF bytes), alongside `tests/k_quant_golden.rs` (independent
numpy transcription of vendored ggml-quants.c). See the F-10 entry for details.

### F-6 — the CUDA layer is device-0-only by construction (fixed 2026-12-27 — context-owning memory backend; verified on sm_89 + sm_120)

`pesti-runner/src/kernel/memory.rs` carries three hardcoded device-0 assumptions:

1. `alloc()` (memory.rs:312-318) calls raw `sys::cuMemAlloc_v2`, which operates on the
   **thread's current context** — it never binds the stream's context.
2. `try_init_device_info()` (memory.rs:260-282) uses `CudaRuntime::for_default_device()`,
   initializing the runtime's primary context on **device 0** regardless of which device the
   stream belongs to.
3. `CudaMemoryBackend::new` (memory.rs:223-238) hardcodes `ordinal: 0` in `device_info`;
   `with_device_info` exists but nothing derives it from the stream's actual device.

Found empirically 2026-12-27 by the cross-GPU conformance run (`PESTI_CONFORMANCE_DEVICE=1`,
RTX 5060 Ti / sm_120): context creation and PTX load succeed, then H2D allocation fails with
`cuMemAlloc_v2: CUDA_ERROR_CONTEXT_IS_DESTROYED` — cudarc's non-primary context on device 1
collides with the runtime's device-0 primary context. Device 0 runs are unaffected (the
assumptions happen to agree there); every production example also uses `CudaContext::new(0)`.
The API shape (stream-taking backend, `with_device_info`) implies device-agnosticism; the
implementation is single-device — same honesty class as F-4/F-5.

- Harness behavior (at registration): non-zero ordinals reported `SKIPPED` with a pointer to
  this entry rather than a confusing FAIL. Guard removed 2026-12-27 with the fix.
- Fixed 2026-12-27 (context-owning backend — the "bind the stream's context" option):
  - `CudaMemoryBackend` now owns `Arc<CudaContext>` + ordinal; every raw driver call
    (`alloc`/`free`/`h2d`/`d2h`/`d2d`) binds it via `bind_to_thread()` first, so operations
    land on the backend's device regardless of the thread's current context.
  - `try_init_device_info()` queries the backend's own context (`name` /
    `compute_capability` / `mem_get_info`) instead of `CudaRuntime::for_default_device()` —
    which previously created a device-0 context and *rebound the thread to it mid-flight*,
    the exact mechanism behind the CONTEXT_IS_DESTROYED failure.
  - Ordinal plumbed through constructors (`new` / `with_device_info`),
    `MemoryManager::new_for_device(ordinal)`, `DeviceBuffer::from_cuda_stream(ctx, stream,
    ordinal, data)`, and both dispatch.rs memory builders (via a new
    `InferenceEngine::cuda_runtime()` accessor).
  - Harness prints the device identity per CUDA case (`conformance: CUDA device N = name
    (sm_X.Y)`) so cross-GPU runs self-document.
- Verification 2026-12-27 (jambo: RTX 4070 Ti SUPER + RTX 5060 Ti):
  - Device 0 (sm_89): 9/9 PASS — numerics bit-identical to the pre-fix campaign values.
  - Device 1 (sm_120): 9/9 PASS under `PESTI_CONFORMANCE_DEVICE=1` — previously
    CONTEXT_IS_DESTROYED at H2D. Cross-arch observation: rope PTX max_abs identical on both
    architectures (pos0 6.333e-7, large-angle 5.689e-4) — the approx-instruction kernel is
    arch-stable across Ada → Blackwell consumer, as the ISA-bound argument predicted.
  - Falsification: `PESTI_CONFORMANCE_DEVICE=99` reports SKIPPED "invalid device ordinal" —
    the env var demonstrably controls device selection (no silent fallback to 0).
- Note: the kernel *launch* path (`cuda_shim::launch_kernel`) still relies on the thread's
  current context being correct; with the memory layer binding its context and module loads
  binding theirs, single-device-per-process use is correct. Per-launch binding is future
  hardening if interleaved multi-device execution within one process becomes real.

### F-7 — delta decode attention: unbounded routing vs fixed 512-float shared arrays (fixed at routing 2026-12-27; launcher guard verified on device 0)

Routing verified in code 2026-12-27 (audit + parent re-read):

- `dispatch.rs:2000` routes any single-token decode with `start_pos + 1 >= 2` to
  `forward_gpu_decode_delta` — **no upper bound on position**.
- `dispatch.rs:2350-2356`: `cache_len = start_pos + 1`, lower-bound guard only (`< 2`).
- `runtime.rs:314-328`: the delta kernel is built and attached to **all** dispatch layers
  whenever CUDA is available.

Device side (audit reading of `ptx/fused_decode_attention_delta.ptx`): fixed shared arrays
`scores[512]`/`weights[512]`/`suffix_w[512]` (6400 bytes, lines 30-34), position loop bounded
solely by `seq_len` (line 119), no bound check in PTX or launcher. For total context > 512
tokens, `scores[pos]`/`weights[pos]` writes run past the shared allocation into adjacent
state. The accumulation itself is correct (fma across positions, single store) — this is a
capacity hazard, not an F-1-class overwrite.

- Status: FIXED at routing level 2026-12-27 — `dispatch.rs` routing condition now caps
  `start_pos + 1 <= DeltaFusedDecodeAttentionKernel::MAX_SEQ_LEN` (512, named const on the
  kernel cross-referencing the PTX shared layout) and falls through to the non-delta fused
  kernel beyond capacity; `launch()` additionally returns a hard error past capacity so any
  future bypass fails loudly instead of corrupting shared memory. The PTX itself is unchanged
  (no empirical validation vehicle on either GPU for a PTX edit this session).
- Empirical confirmation (2026-12-27): launcher-guard layer verified on device 0 by
  `examples/verify_f7_delta_capacity_guard.rs` — MAX_SEQ_LEN asserted against the PTX
  shared-array layout, and launch(seq_len=513) / launch(4096) both rejected with the
  capacity error before any device interaction (exit 0). Full-generation confirmation is
  NOT exercisable today: no implemented native generation entry exists (F-9 — generate_rust
  is a silent-empty stub; the GGUF path bypasses dispatch layers), so reachability is latent
  pending a native loop implementation. The routing cap itself is a one-line condition
  verified by inspection; delta_attention_benchmark.rs's sweep independently caps at 512
  ("PTX shared mem limit" comment predating MAX_SEQ_LEN).

### F-8 — transformer linear CPU path silently skips weight tiles on dequant error (fixed 2026-12-27)

`pesti-runner/src/transformer/linear.rs:298-303`: the tiled CPU matmul does
`Err(_) => continue, // Skip tile on dequant error` — a failed weight-tile dequantization is
dropped without error or log, and the output element is computed from the remaining tiles.
When it fires, the result is silently **wrong** (missing partial sums), not failed. Same
honesty class as F-4/F-5/F-6: silent wrong output until someone trusts it.

- Reachability: fires when `dequantize_weight_tile` errors — on valid GGUF weights this
  should not happen, but "should not" is the assumption that made F-2 dangerous; whether any
  input can trigger it is untested.
- Fixed 2026-12-27 — fail-loudly at the site: `Err(e) => panic!` with row / tile-range /
  dtype / underlying-error context. Full Result propagation was NOT undertaken:
  `forward_quantized_cpu` and its enclosing dispatch API return bare `Vec<f32>`, and the GPU
  path in the same file already panics via `.expect` on GEMM failure — so fail-loudly-with-
  context is the consistent honest failure mode; changing the forward API to Result is a
  larger refactor, noted as such. Class sweep: `Err(_) => continue` occurs exactly once
  crate-wide in pesti-runner — this site closed the class. Happy path untouched.

### F-9 — Runtime::generate_rust is a silent-empty stub; streaming errors point users at it (fixed 2026-12-27 — Err flip)

`pesti-runner/src/runtime.rs:436-495`: `generate_rust` ignores all inputs
(`_prompt_tokens`, `_max_tokens`, `_temp`) and unconditionally returns
`Ok(vec![])` — the in-code comment says "Stub - actual implementation only exists
with CUDA", but the stub runs in CUDA builds too. Meanwhile `generate_streaming`
(:514-518) rejects SafeTensors models with "Use generate_rust() for SafeTensors
models." — directing users to the stub.

Consequence: a SafeTensors load + generate_rust call yields success with zero
tokens and no signal anything happened. Same honesty class as F-2 (silent no-op
returning Ok). This also means the delta decode routing (F-7) has no implemented
end-to-end generation entry today: the GGUF path (LlamaRunner / llama.cpp FFI)
bypasses dispatch layers entirely, and no .safetensors models exist on jambo.

- Reachability: latent — zero callers outside runtime.rs itself (grep 2026-12-27);
  reachable only by external code calling the public API directly.
- Fix shape: flip the stub to `Err(RunnerError::Internal("generate_rust not
  implemented"))` (one line, zero production impact given no callers), or implement
  the native generation loop over dispatch layers — which would also make F-7's
  full-path confirmation exercisable.
- Fixed 2026-12-27 (Err-flip option): `generate_rust` now returns
  `Err(RunnerError::Internal(...not implemented...))` after the backend-diagnostic checks
  (which still tell callers what they loaded); the silent-empty stub body, dead sampling
  scaffolding, and access-count update are removed. `generate_streaming`'s SafeTensors error
  message no longer directs users to the stub. Zero production callers — no behavioral impact
  beyond honest failure. Implementing the native generation loop over dispatch layers remains
  the productive resolution (and would unlock F-7's full-path confirmation).

### F-10 — tile_dequant K-family dequantizers implement a fabricated block layout; quantized GEMM cannot decode real GGUF Q4_K/Q5_K/Q6_K (open)

`pesti-runner/src/tile_dequant.rs:221 dequantize_q4_k_tile` parses 28-byte/16-element
blocks `{d:f16, delta:f16, qs_low:u32, qs_high:u32, h0:f16, h1:f16}` with formula
`delta*h[k]*(q-4)+d`, plus a "partial block" fallback that emits `d` for trailing
elements. That layout exists in no GGUF file. Canonical ggml Q4_K (ggml-common.h) is a
**144-byte superblock per 256 elements**: `{d:f16, dmin:f16, scales[12] (16×6-bit
sub-block scales), qs[128] (256×4-bit values)}` — and real Q4_K has no partial blocks.

Empirical proof from a real export (qwen2.5-coder-1.5b-instruct-q4_k_m.gguf, jambo,
2026-12-27): `blk.0.attn_q.weight` [1536×1536] Q4_K stored=1,327,104 B → **0.5625 B/elem
= 144/256** ✓ canonical; the fabricated layout would require 1.75 B/elem (28/16) — 3.1×
larger. `blk.0.ffn_down.weight` [8960×1536] Q6_K stored=11,289,600 → 0.8203 B/elem =
**210/256** ✓ canonical vs tile_dequant's claimed 2.625 B/elem (42/16). Q5_K same class
(claimed 2.25 B/elem; canonical 176/256 = 0.6875). Q4_0 (18/32) and Q8_0 (34/32) in
tile_dequant DO match ggml — only the K-family is fabricated.

A second suspected defect — orientation — was investigated and **dismissed** (2026-12-27,
same session): `transformer/linear.rs:336 dequantize_weight_tile` assumes row-major
`[out_features][in_features]` with row stride `in_features × bytes_per_elem`. That is the
correct contract. GGUF/ggml stores tensor dims ne0-first (ne0 = fastest-varying), so
ffn_gate's header `[1536, 8960]` means "in=1536 varies fastest" — memory order is
[out rows][in cols], exactly what `forward_cpu`'s `w[o*in + i]` indexing consumes and what
the A/B benchmark proved empirically (non-square attn_k/ffn_gate tensors through the f32
path produced llama.cpp-identical text). The tile row math was right; only the bpe values
and block formulas were wrong. (Separate hygiene note: `model.rs:1822` comments "tensor_info
gives shape as [out, in]" and reads `(out=shape[0], in=shape[1])` for non-Qwen2/3/Llama
architectures — under ne0-first semantics that assignment looks swapped; latent, no test
vehicle on this fleet, not fixed.)

Why it was never caught:

- The production wiring `transformer/model.rs:707 apply_quantized_weights` has been a
  no-op since at least `5c23c14`. Its comment claims "raw_tensors contains dequantized f32
  data" — **false when written and false now**: `gguf_weight_loader.rs:99-100` stores raw
  pre-dequantization bytes in `raw_tensors` (verified via `git show 5c23c14:...`). The
  disable was a misdiagnosis; the real blocker is the fabricated block layout (the
  suspected orientation defect was investigated and dismissed — see above).
- This register's own "Deferred: q4_K round-trip case" entry deferred the BitIdentical
  case because "no reusable dequantization oracle exists in the workspace" — also stale:
  `gguf_weight_loader::dequantize_tensor` (:159) IS a correct oracle (canonical block
  sizes Q4_K=144/256, Q5_K=176/256, Q6_K=210/256 per ggml-common.h static_asserts), and
  it is what the working f32 path uses. The deferral masked the finding.
- No test anywhere exercises `set_quantized_data` / `forward_quantized_cpu` against real
  GGUF bytes (grep 2026-12-27: zero references outside linear.rs itself).

Impact: PURE_RUST_INFERENCE.md Phase 1 ("no f32 weight storage for quantized models") is
NOT met — every native-path run on a real Q4_K_M model dequantizes to f32 at load. The
native-vs-FFI A/B benchmark (`examples/benchmark_native_vs_ffi.rs`, 2026-12-27, jambo CPU,
greedy, Qwen2.5-Coder-1.5B Q4_K_M) measured native **3.40 tok/s decode vs FFI 25.72
(0.132×)** on f32 weights, with text agreement to llama.cpp over the full 64-token output
(numerics fine; bandwidth is the gap).

- Honesty class: same as F-4/F-5 — a capability claimed ("quantized GEMM wired, verified")
  that was never probed against real data. The "28/28 layers verified" claim in older docs
  could only have held against synthetic bytes matching the fabricated layout.
- Fix shape: (1) rewrite tile_dequant K-family decoders on the canonical superblock layout
  — or delegate to `dequantize_tensor`, which already implements it; (2) give tile entry
  points flat tensor-offset semantics (whole-tensor bytes + flat element start) so rows
  beginning mid-superblock (`in_features % 256 != 0`, e.g. Qwen2.5-0.5B hidden=896) decode
  correctly — no orientation change needed, the `[out][in]` row math was already right;
  (3) land the deferred q4_K round-trip conformance case with `dequantize_tensor` as oracle
  (tile_dequant(raw) == loader dequantization, element-wise, on real-file tensors); (4) only
  then re-enable `apply_quantized_weights` and re-run the A/B benchmark — expected decode gain
  is bounded by memory bandwidth (Q4_K ≈ 4.5 bits/weight vs f32's 32), not guaranteed to
  close the full 7.6× gap, which also includes scalar attention and sequential prefill.

**Status: FIXED (2026-12-27, same session).** All four fix-shape steps landed:

1. **Canonical decoders, single source of truth.** `gguf_weight_loader` exposes per-block
   range decoders (`dequantize_q{4,5,6}_k_blocks(data, first_block, num_blocks)`); the
   `tile_dequant` K-family tile functions delegate to them — no duplicated formulas. The
   fabricated 28B/16-elem parsers are deleted. Legacy Q4_0/Q8_0 keep their (already
   canonical) local 32-element decoders.
2. **Flat tensor-offset tile semantics.** `dequantize_*_tile(data, start_idx, len)` takes
   whole-tensor bytes + a flat element offset and decodes every block intersecting the
   range, so rows beginning mid-superblock (`in_features % 256 != 0`) work. No orientation
   change was needed — the `[out][in]` row math was already right (see dismissal above).
   Short payloads fail loudly (F-8). `quantized_linear.rs` collateral fixed in the same
   pass: Q5_K→Q4_K decoder mixup, silent zero-row fallback removed (`forward` now returns
   `Result`), fabricated `row_bytes()` deleted.
3. **Conformance gates landed.**
   - `tests/k_quant_golden.rs` + `scripts/k_quant_golden.py`: golden vectors from an
     independent numpy transcription of vendored ggml-quants.c. The gate earned its keep
     immediately — it caught two transcription errors in the *generator* (stale pre-union
     K4/K5 field order; a Q6_K chunk-overwrite that clobbered the first 128 outputs) before
     any Rust code was questioned. Note for future transcribers: the vendored ggml puts
     `d`/`dmin` FIRST in block_q4_K/block_q5_K (`GGML_COMMON_AGGR` union); Q6_K keeps
     ql/qh/scales/d.
   - `tests/quant_tile_roundtrip.rs`: tile windows == whole-tensor oracle on real GGUF
     bytes — corpus 0.5B (mixed conversion: Q8_0/Q6_K) and 1.5B coder Q4_K_M (Q4_K/Q6_K);
     mid-superblock row starts, boundary-crossing and tail windows. Skips when no model is
     present (`PESTI_TILE_CONFORMANCE_MODEL` override).
   - Three zero-data diagnostic examples built on the fabricated layout premise
     (`quant_diag`, `quant_smoke`, `quant_fwd_test`) removed from `examples/`.
4. **Wiring re-enabled + measured.** `apply_quantized_weights` now clones canonical raw
   payloads into wired Linears (embeddings deliberately skipped — `embed()` bypasses
   forward; geometry sanity-checked; unsupported dtypes warn and keep f32). A/B benchmark
   (jambo, Qwen2.5-Coder-1.5B Q4_K_M, greedy, 64 tok): native decode **3.40 → 4.52 tok/s**
   (+33%, reproducible across runs under load avg 12→78), prefill 4.0 → 5.1 tok/s, text
   agreement with llama.cpp still exact over the full output. The first post-fix run
   exposed that `forward_quantized_cpu` was single-threaded scalar — 0.24 tok/s, 14×
   *slower* than f32; rayon row-parallelism (same pattern as `forward_cpu_naive`) recovered
   and exceeded the f32 path.

Remaining gaps to FFI (decode ratio ~0.26–0.43× scalar / ~0.56× with SIMD dot on; FFI numbers
vary 25–41 tok/s with machine load): scalar attention, fused dequant+GEMM (dequant is now
AVX2 but still materializes the weight tile) — Phase 2 levers per PURE_RUST_INFERENCE.md.
**AVX2 Q4_K/Q6_K block dequant landed** (2026-12-28, `bcbd750`): bit-identical to the scalar
reference (parity unit tests incl. NaN/Inf payload classes + numpy golden vectors through
the dispatch); decode 4.86 → 10.64 tok/s (2.19×), prefill 15.0 → 19.9 short / 21.4 → 22.3
(342-tok), generated text byte-identical to the pre-AVX2 baseline. **Sequential prefill is
closed**
(2026-12-27): generate()'s CPU path now runs chunked batched prefill (PESTI_PREFILL_CHUNK,
default 512) via `forward_layers_with_cache_batch` — K/V appended row-by-row under
all-active masking keeps per-row math bit-identical to the sequential path (verified: text
byte-identical vs sequential at m=7 and m=342, and across a 4-chunk split), output head
runs only on the final row. Prefill 5.2 → 15.0 tok/s (short prompt), 5.4 → 21.4 tok/s
(342-token prompt). Phase 1's "no f32 weight storage" is still not fully met: the loader
materializes f32 weights at load *and* raw bytes are now kept alongside; skipping f32
dequantization for wired tensors is the next structural step (also removes the ~50–160 s
scalar load-time dequant under load).

### SIMD dot product — on by default since 2026-12-28 (`PESTI_SIMD_DOT=0` opts out)

AVX2+FMA 8-wide dot kernel for the quantized GEMM (`gguf_weight_loader::dot_avx2`, two
vector accumulators). On by default since 2026-12-28; `PESTI_SIMD_DOT=0` opts out to the
scalar sequential reference. The kernel changes accumulation order twice over (lane-split
partial sums combined at the end; FMA's single rounding per element), so it is NOT
bit-identical to scalar — the escape hatch exists for bit-exact A/B work. The gate is a bool
read once per forward call; non-AVX2+FMA hosts fall back to scalar regardless of env.

Speed (Qwen2.5-Coder-1.5B Q4_K_M, jambo i7-12700K, greedy, 64-gen short prompt):

| metric | scalar | SIMD dot | Δ |
|---|---|---|---|
| decode | 10.67 tok/s | 18.57 tok/s | **1.74×** |
| prefill (short) | 19.0 tok/s | 77.1 tok/s | **4.1×** |
| prefill (570-tok prompt) | 19.9 tok/s | 54.4 tok/s | 2.7× |

Batched prefill benefits most (the m-row dot loops were the dominant cost once dequant went
AVX2). Decode ratio vs FFI rises to ~0.56×; short-prompt prefill ratio ~0.85×.

Drift: **zero across every direct comparison** — scalar ≡ SIMD ≡ FFI, and post-fix the full
generated texts are byte-identical (short prompt 64 gen: 307/307 chars; long-prompt budgets
8/16: 39/39 and 86/86 chars, IDs identical). Unit gate: `dot_f32_avx2_tracks_scalar_within_tolerance`
(kernel tracks scalar within accumulated-rounding tolerance; bit-identity remains the dequant
kernels' contract, where it holds exactly). **Default-on decision (2026-12-28): flipped ON** —
verified with the env unset: IDs and full texts identical at budgets 8/16 (570-token prompt)
and 64 (short), native decode 18.8–19.3 tok/s. `PESTI_SIMD_DOT=0` restores the historical
scalar reference for bit-exact A/B work.

Harness note: the "first divergence at char N" lines in historical A/B logs (39/43/58/86/307)
were prefix-length artifacts — when one text was a prefix of the other (the N+1 bug made FFI's
longer), the comparison fell back to the common length and printed it as a "divergence". The
harness now reports token-ID agreement plus explicit IDENTICAL / DIVERGE / prefix cases, so
future logs can't be misread.

Attention score dots joined the dispatcher (2026-12-28): the decode and prefill-batch q·k
reductions (`layer.rs`) now route through `dot_product()` — same gate, same semantics. The
scalar reduction was strictly sequential (Rust f32 sum forbids reordering), so it never
vectorized: ~24.6M latency-bound FMAs/token at 570-token context across 28 layers. Measured
together with the KV-copy removal (`55e3bd2`): long-context decode 12.1 → 16.9 tok/s (+40%
cumulative), long-prompt prefill 55.1 → 73.0 (+32%), short context ~flat (attention is a small
share at 30-token context). Drift gate: IDs + full texts IDENTICAL vs FFI at budgets 8/16/64;
`PESTI_SIMD_DOT=0` reproduces pre-change output exactly. The same scalar pattern remains in
`qwen35_attn.rs` and `transformer_cpu/layer.rs` (other model families, separate conformance
gates).

Resolved (2026-12-28): the budget-dependent "divergence" was an off-by-one in pesti's own FFI
`generate()`/`generate_streaming()`, not a numerical issue at all. The first token is sampled
from the prefill logits before the decode loop, which then ran `max_tokens` *more* times —
emitting N+1 tokens while reporting N. The extra trailing token (rendered length varied with
budget: " dog"/"."/"程序") was the sole cause of every native-vs-FFI text "divergence" observed
to date, including the original "char 307 flip" — that was where native's text *ended*; FFI had
one more token. Token-ID comparison (the harness now prints both arms' IDs) proved the arms
agree on every shared token. Fixed: the loop runs max_tokens-1 times, `generated_tokens` =
tokens.len(), plus a max_tokens=0 guard (a prefill-only call used to emit one token) and a
streaming `TokenInfo.position` fix (it reported the decoded token's KV slot, not the sampled
token's position). Post-fix: IDs and text identical at budgets 8/16 (570-token prompt) and 64
(short prompt). Conformance status: native matches llama.cpp token-for-token on every prompt
tested.

### Audit notes (2026-12-27, crate-wide F-1-class sweep)

Zero live F-1 bugs in compiled code. Also found, not registered (hygiene, no conformance
case): `kernel/cpu_gemm.rs` is an orphaned stale pre-fix copy of the blocked GEMM carrying
the F-1 pattern (not compiled — no mod decl/`#[path]`/include!/build.rs); four more orphans
(`fused_decode_attention_q4k.rs`, `identity_test.rs`, `scale_test.rs`, `wgmma_kernel.rs`);
`helper_kernels.rs::swiglu_f16` hardcodes `grid_size=1` (processes only 256 elements) but has
zero callers — all sites use the correctly-sized `swiglu_f16_n`.

Resolved 2026-12-27 (close-out): `cpu_gemm.rs` deleted (git history preserves it);
`swiglu_f16` removed from helper_kernels.rs with a prevention comment pointing at
`swiglu_f16_n`. The four remaining orphans stay — they read as intentional WIP
(WGMMA/tcgen05 kernel work); deletion is the owner's call.

## Enforcement

```bash
# CPU-only cases (no GPU required; CI-safe)
cargo run --bin conformance -- kernels

# Full suite incl. CUDA rope + real blocked GEMM (needs pesti-runner/cuda + a device)
cargo run --bin conformance --features cuda -- kernels

# Single case / substring filter
cargo run --bin conformance -- kernels --filter rope_cuda

# Pin a specific GPU (default 0). Run once per device in the fleet and record
# per-arch observations below — PESTI_CONFORMANCE_DEVICE selects the ordinal.
# NOTE: non-zero ordinals currently SKIP the CUDA cases — pesti-runner's CUDA
# layer is device-0-only by construction (F-6); cross-GPU data lands when that
# is fixed.
PESTI_CONFORMANCE_DEVICE=1 cargo run --bin conformance --features cuda -- kernels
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