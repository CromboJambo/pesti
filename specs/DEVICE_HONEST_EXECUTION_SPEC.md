# Device-Honest Execution Refactor

**Status:** Proposed
**Date:** 2026-12-27
**Motivation:** The F-1…F-9 conformance campaign (register complete 2026-12-27, `b803f9d`) fixed nine point defects — device-0-only memory, fake GPU backends, silent-empty generation, unbounded routing past kernel capacity. Every fix has a structural twin the codebase still lacks: device selection is not a parameter, availability is asserted rather than probed, kernel capacity is tribal knowledge in PTX comments, and generation has two parallel paths that silently bypass each other. This spec institutionalizes the fixes so the classes cannot recur, with the differential conformance harness as the invariant gate for every phase.

**Goal:** Turn the campaign's structural lessons into architecture: device selection as a first-class parameter, kernel availability that is probed and conformance-verified instead of asserted, explicit kernel capacity contracts, and a single generation entry point.

**Architecture:** Four independently shippable phases layered on what already exists: the F-6 context-owning memory backend (device-aware primitives), the KernelSelector registry (`kernel/selector.rs`, rustc-inspired query system — Phase 1 complete, Phase 2 half-done per `docs/ROADMAP.md`), and the differential conformance harness (`crates/pesti-conformance`, 9 cases, cross-GPU verified on sm_89 + sm_120). Each phase keeps the suite at 9/9 on both jambo GPUs and the benchmark within noise of the committed artifact.

**Tech Stack:** Rust stable 1.101.0 (no nightly — ADR-019-A1), cudarc 0.19.10 safe + raw driver API, PTX via `cuda_shim`, existing conformance CI gate (`.github/workflows/conformance.yml`).

---

## Motivation: what the campaign taught

Every finding was a point fix; each has a structural twin. The refactor institutionalizes the fixes so the class cannot recur:

| Finding | Point fix (done) | Structural lesson | Refactor answer |
|---|---|---|---|
| F-6 device-0-only memory | context-owning backend, bind-before-call | Device was an implicit thread-state accident, not a parameter | **R1**: `DeviceSpec` end-to-end; engine construction takes ordinal |
| F-4/F-5 fake GPU backends | honest `is_available() = false` | Availability was asserted, never probed or verified | **R2**: capability registry — probe + conformance-verified arch ranges |
| F-7 unbounded routing vs 512-float PTX arrays | routing cap + launcher guard | Kernel capacity was tribal knowledge in PTX comments | **R3**: explicit kernel contracts in the registry; dispatch validates |
| F-9 silent-empty `generate_rust` | Err-flip | Two parallel generation paths; conformance covered neither end-to-end | **R4**: unified generation entry over dispatch layers |
| F-1/F-8 silent overwrite / tile skip | fixed + fail-loud panic | Error policy existed nowhere in writing | **R5**: codified error policy + CI example-compilation gate |

Supporting datum: the cross-GPU run (2026-12-27) showed rope PTX numerics **bit-identical across sm_89 and sm_120** — the first conformance-verified arch-range entry for the registry, and proof the harness can produce such data on demand.

## Current state (verified 2026-12-27, commit `b803f9d`)

- `InferenceEngine` constructs its CUDA runtime with **hardcoded ordinal 0** — `inference_engine.rs:82` (`CudaRuntime::new(0)`, comment: "we're already on a CUDA device context via candle's Device enum"). The memory layer below it is device-aware (F-6); the construction above it is not.
- `KernelSelector` (`kernel/selector.rs`): `OpKind`, `ComputeArch` (with `is_cuda_at_least(min_sm)`), `KernelDType`, `KernelId`, `KernelRequest::{gemm,linear,attention}`, `PerfClass` (CPU fallback guaranteed). Registry built from runtime detection. Per `docs/ROADMAP.md`: `dispatch_linear` migrated (`ca18a9e`); **`dispatch_attention` and `dispatch_gemm` not yet** — the refactor absorbs these open roadmap items.
- PTX assets exist but are unwired: `ptx/softmax.ptx`, `attention_wgmma.ptx`, `attention_tcgen05.ptx`, `flash_attention.ptx`. `CudaSoftmaxKernel::forward` is CPU fallback (F-4); `CudaAttentionKernel::forward` returns `Err(NotAvailable)` (F-5).
- Generation: `runtime.rs:398 generate()` runs the GGUF/candle path; `generate_rust` returns `Err` (F-9). The dispatch-layer stack has **no end-to-end generation entry** — F-7's reachability is latent because of this.
- Known debt (already in ROADMAP's table): "Examples don't compile after API changes | Recurring". Confirmed 2026-12-27 via stash check: several examples/tests fail `--all-targets` under the default config on a clean tree (`dispatch_layers` field drift, `GemmArch::Mma`, `mistralrs_backend` imports).
- Invariants to protect: conformance 9/9 device 0 + device 1; 223 unit tests; benchmark artifact 65.5 tok/s best config (`docs/benchmarks/BASELINE-RERUN-2026-12-27.md`).

## Design principles

1. **The conformance harness is the gate, not an afterthought.** Every phase ends with 9/9 on both GPUs (commands below). New structural claims (registry entries, contracts) get new cases in the same commit that introduces them.
2. **No capability without evidence.** A kernel is "available" only if a probe says so *and* its arch range appears in the registry's verified set, produced by an actual conformance run on that arch. Falsification discipline from F-6: prove the negative case too (ordinal 99 must fail).
3. **One entry point per operation.** Generation routes through dispatch; the GGUF/candle path becomes an explicit, documented backend choice — never a silent bypass.
4. **Fail loudly at boundaries, fall back deterministically inside contracts.** F-8's panic and F-7's routing cap are the template: overflow → declared fallback or error, never silent corruption (ROADMAP failure-modes section already warns about exactly this).

---

## Phase 1 — DeviceSpec end-to-end (R1)

**Goal:** An `InferenceEngine` can be constructed on any GPU ordinal; device identity flows from construction through runtime, memory, and dispatch without thread-state accidents.

**Design:**
- Keep `CudaRuntime` as the device handle (it already owns ctx + stream + ordinal post-F-6). No new type unless execution reveals a gap — YAGNI.
- Add an ordinal parameter to the engine's CUDA initialization block (`inference_engine.rs:79-90`): existing entry points default to 0 (backward compat), new `InferenceEngine::with_cuda_device(ordinal, ...)` or builder method selects explicitly.
- Remove the misleading comment at `:81`; the candle "Device enum" rationale does not apply to the dispatch-layer stack.
- Surface in `pesti-studio`/`pesti` CLI only if a real consumer exists (open question Q2) — Phase 1 is API-level; the conformance harness and a new example are the first consumers.

**Files:**
- Modify: `crates/pesti-runner/src/inference_engine.rs` (:79-90 construction block; new entry point)
- Create: `crates/pesti-runner/examples/verify_device_selection.rs` — construct engine/runtime on ordinal N from env var, assert `context.ordinal() == N`, run one small forward or alloc/free round-trip, print device identity (mirror the harness's self-documenting eprintln pattern)
- Test: unit test asserting `CudaRuntime::new(n)` yields a context whose queries report device n's name/cc (the F-6 info path, now at runtime level)

**Verification gate:**
```bash
cargo check -p pesti-runner --features cuda && cargo check -p pesti-runner
cargo test -p pesti-runner --lib
cd crates/pesti-conformance && cargo run --bin conformance --features cuda -- kernels \
  && PESTI_CONFORMANCE_DEVICE=1 cargo run --bin conformance --features cuda -- kernels
cargo run --package pesti-runner --features cuda --example verify_device_selection   # ordinal 0
PESTI_VERIFY_DEVICE=1 cargo run --package pesti-runner --features cuda --example verify_device_selection
```

**Success metric:** engine constructible on device 1 end-to-end; example passes on both ordinals; falsification (ordinal 99) errors cleanly.

---

## Phase 2 — Capability registry + selector completion (R2)

**Goal:** Kernel availability is a registry query backed by probes and conformance-verified arch ranges; the selector becomes the single authority for "which kernel, on this device, with evidence".

**Design:**
- Extend registry entries in `kernel/selector.rs` with:
  - `probe: fn(&CudaContext) -> Result<bool>` — real availability (PTX module loads, feature present), replacing hardcoded `is_available()` bodies;
  - `verified_archs: &[u16]` — SM versions where the kernel passed conformance on that exact arch (first entries: rope = sm_89 + sm_120 from the 2026-12-27 cross-GPU run);
  - selection consults both: `is_cuda_at_least` gates the floor, `verified_archs` gates the evidence. Unverified arch → CPU fallback (PerfClass already guarantees it), never a guess.
- Complete ROADMAP Phase 2 ⬜ items: migrate `dispatch_attention` and `dispatch_gemm` to selector queries (pattern: `dispatch_linear`, commit `ca18a9e`).
- **First real GPU kernel through the registry (proof-of-life, F-4 productive resolution):** wire `ptx/softmax.ptx` as a genuine `CudaSoftmaxKernel` backend; `is_available()` becomes probe-based; new conformance case `softmax_cuda_vs_f64_oracle` runs on every device the suite runs on. Perf is *measured, not assumed* — Week 26 profiling says GEMM dominates (58.8%), so softmax may be a wash on tok/s; the win is honesty + removing CPU fallback from the "GPU" path.
- Attention WGMMA/tcgen05 stays `Err(NotAvailable)` until integrated (separate project, out of scope here) — but the registry makes that state honest and discoverable instead of scattered in stub comments.

**Files:**
- Modify: `crates/pesti-runner/src/kernel/selector.rs` (entry metadata), `kernel/dispatch.rs` (attention/gemm migration), `kernel/softmax.rs` (real PTX backend)
- Create: conformance case in `crates/pesti-conformance/src/differential.rs` (`softmax_cuda_vs_f64_oracle`)
- Modify: `crates/pesti-conformance/CONFORMANCE.md` (F-4 entry → productive resolution recorded; registry data table)

**Verification gate:** Phase 1 commands + new case appears in both device runs; benchmark re-run vs artifact:
```bash
cargo run --release -p pesti-studio -- benchmark <model>   # compare to docs/benchmarks/BASELINE-RERUN-2026-12-27.md
```

**Success metric:** zero hardcoded `is_available() -> true/false` bodies remain in kernel backends; selector answers attention/gemm queries; softmax GPU case passes on sm_89 and sm_120 within the recorded tolerance (or a newly measured one, per CONFORMANCE.md's tightening rule).

---

## Phase 3 — Kernel contracts + unified generation entry (R3 + R4)

**Goal:** Kernels declare their capacity contracts in the registry; dispatch validates against them; and there is exactly one generation entry point that exercises the dispatch stack end-to-end.

**Design (3a — contracts):**
- `Contract { max_seq_len: Option<usize>, max_batch: Option<usize>, ... }` per registry entry. F-7's `MAX_SEQ_LEN = 512` (`fused_decode_attention_delta.rs`) becomes the first contract datum, declared once instead of living in a const + routing condition + guard comment.
- Dispatch validates request vs contract *before* launch: overflow → deterministic fallback (non-delta fused kernel) or explicit error. The routing cap at `dispatch.rs:~2000` and the launcher guard become two enforcement points of one declared rule.
- Conformance case per contract boundary: delta path at seq_len 512 (pass) / 513 (fallback engaged, output still conforms).

**Design (3b — generation entry):**
- Implement the native generation loop over `DispatchContext` (F-9 productive resolution): greedy first, then `SamplingConfig` integration (the scaffolding F-9 removed had the right shape; re-add behind the real loop).
- `runtime.rs generate()` becomes a router: dispatch-layer stack (new) vs GGUF/candle path (existing), chosen explicitly at construction or per request — the boundary is documented in CONFORMANCE.md and the module docs, never implicit.
- This makes F-7's reachability real: the >512 fallback is now exercised by the production path, not just a guard test.

**Files:**
- Modify: `kernel/selector.rs` (Contract), `kernel/dispatch.rs` (validation + routing), `kernel/fused_decode_attention_delta.rs` (contract datum), `runtime.rs` (generation loop + router), `crates/pesti-conformance/src/differential.rs` (boundary cases)

**Verification gate:** Phase 2 commands + new boundary cases on both devices + end-to-end: generate N tokens through the dispatch stack on device 0 and device 1, compare against GGUF-path outputs within recorded tolerance (new conformance case `generation_parity_dispatch_vs_gguf` — the first *end-to-end* numerical claim in the register).

**Success metric:** `generate_rust` removed or replaced by the real loop; no generation path bypasses dispatch silently; contract boundaries conform on both archs.

**Risk note:** this is the largest phase. Split 3a/3b into separate shippable commits; 3a alone de-risks F-7-class bugs permanently, 3b can land greedy-only first.

---

## Phase 4 — Error policy + hygiene gates (R5)

**Goal:** The failure modes the campaign exposed are written down, enforced where cheap, and impossible to regress silently.

**Design:**
- **Error policy doc** (`docs/ERROR_POLICY.md`, referenced from CONFORMANCE.md): no silent tile skips (F-8), no zeros-as-result (F-5), no empty-success stubs (F-9), no unbounded routing past kernel capacity (F-7), no availability claims without probes (F-4/F-5). Each rule cites its finding and the enforcement point.
- **Example/test hygiene:** ROADMAP already lists example rot as recurring debt and says "treat example compilation as part of the test suite". Concrete: CI job runs `cargo check -p pesti-runner --all-targets` under both configs; stale examples are fixed where cheap, moved to `examples-disabled/` (existing precedent) where not. This closes the pre-existing rot documented in commit `b803f9d`.
- **CI cross-GPU option:** conformance.yml is CPU-only on hosted runners. Open question Q3: add a jambo self-hosted job for device-1 runs, or keep cross-GPU as a documented local ritual (the harness now self-documents which GPU produced numbers).

**Files:**
- Create: `docs/ERROR_POLICY.md`
- Modify: `.github/workflows/conformance.yml` (or new workflow) for --all-targets gate; affected examples under `crates/pesti-runner/examples/`
- Modify: `docs/ROADMAP.md` known-debt table (example rot row → resolved or scoped)

**Verification gate:** CI green on both configs including --all-targets; conformance unchanged.

---

## Cross-cutting verification strategy

After **every** phase, in order:
```bash
cargo check -p pesti-runner --features cuda && cargo check -p pesti-runner
cargo test -p pesti-runner --lib                                    # 223+ tests
cd crates/pesti-conformance
cargo run --bin conformance --features cuda -- kernels              # device 0: 9/9 (+ new cases)
PESTI_CONFORMANCE_DEVICE=1 cargo run --bin conformance --features cuda -- kernels   # device 1
```
Plus benchmark artifact comparison after Phases 2 and 3 (perf-regression gate; ROADMAP culture is measurement-driven). Register discipline: every new structural claim gets its CONFORMANCE.md entry in the same commit — the register is the audit trail that makes this refactor reviewable.

## Risks & mitigations

| Risk | Impact | Mitigation |
|------|--------|------------|
| Selector migration touches hot dispatch paths | tok/s regression | Benchmark gate after Phases 2/3; `dispatch_linear` (`ca18a9e`) is the proven migration pattern |
| PTX arch drift on new fleet GPUs | registry evidence goes stale | `verified_archs` is data, re-measured by running the harness on the new GPU — the falsification discipline (ordinal-99-style negative proofs) is now routine |
| Phase 3b scope creep (sampling, streaming) | phase never lands | Greedy-only first cut; SamplingConfig integration explicitly deferred to a follow-up commit |
| Candle/GGUF stack conflated with dispatch stack | wrong findings applied to wrong path | R4 makes the boundary explicit and documented; conformance cases name which stack they cover |
| Softmax GPU kernel is perf-neutral (GEMM dominates) | "wasted" phase 2 work | Success metric is conformance + honesty, not tok/s; measured either way and recorded |

## Out of scope

- WGMMA/tcgen05 attention integration (F-5 productive resolution — its own project, needs the `gpu-attention-kernels` skill track)
- Candle/GGUF path device selection (different stack; revisit if/when it matters)
- Per-launch context binding in `cuda_shim::launch_kernel` (future hardening only if interleaved multi-device within one process becomes real — registered in F-6's entry)
- KV-cache quantization / speculative decoding (ROADMAP Week 30 candidates — orthogonal to this refactor)

## Open questions

1. **CLI surface:** does `--device N` on the `pesti` CLI have a real consumer now (fleet scheduling / agent-driven placement), or does Phase 1 stay API-level until one exists?
2. **CI cross-GPU:** self-hosted jambo runner for device-1 conformance in CI, or documented local ritual?
3. **Phase order:** Phases 1→2 are dependency-ordered; 3a could precede 2 if F-7-class risk is judged higher than selector completion. Current recommendation: keep 1→2→3→4 (registry gives contracts their home).

## Exit criteria

- Engine constructible on any ordinal; conformance 9/9 (+ new cases) on every fleet GPU with self-documented device identity.
- Zero asserted availability claims: every GPU kernel's availability is probe + verified-arch evidence in the registry.
- Every capacity-bounded kernel declares its contract; dispatch enforces it; boundary cases conform.
- One generation entry point; GGUF/candle path an explicit backend choice, not a silent bypass.
- CI compiles examples under both configs; error policy written; ROADMAP debt table updated.