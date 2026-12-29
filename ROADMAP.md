# PESTI Roadmap

**Goal:** Portable execution substrate for transformer inference — stable Rust, GPU-first via CUDA dispatch, validated against llama.cpp reference outputs.

## Current State (verified 2026-12-29)

The active frontier is the **native pure-Rust inference path**: it matches the
llama.cpp FFI backend token-for-token on every prompt tested in the Qwen2.5
family, and carries hybrid DeltaNet/MoE models through staged conformance
(Qwen3.5-4B BF16: 64/64 top-1 vs llama.cpp; qwen4exp 35B MoE: 95.8% top-1 at
the stage-5 gate with a landed speed program). The GPU substrate work (fused
attention, CUTLASS evaluation, persistent weight caching) is complete and
documented; a week of conformance-gated kernel work moved native CPU decode
from 3.40 to ~34 tok/s.

**Verified capabilities:**
- Native vs FFI: token IDs + text identical across budgets 8/16/32/64/128 and short/~570-token prompts (post N+1 bookkeeping fix); native/FFI decode ratio 0.93–0.96 under load (Qwen2.5-Coder-1.5B Q4_K_M, jambo CPU)
- Decode ladder: F-10 quantized GEMM → AVX2 dequant (2.19×) → SIMD dot (1.74×) → int8 GEMV (+52%) → Q6_K int8 GEMV (+13.4%); batched CPU prefill landed (5.2→15.0 tok/s short-prompt)
- DeltaKvCache integrated into the inference path: 75% KV memory savings, output identical to full-precision baseline across models/devices
- Qwen3.5-4B BF16 native conformance: 64/64 top-1 agreement, Pearson r=1.0 (stage 4, `ca64d6f`); quantized-hybrid loading is an open panic (below)
- qwen4exp native: stage-5 gate 46/48 = 95.8% top-1, mean r=0.992; stage-6 speed landed — 6-pos replay 24.5s → 8.2s, every change trace-md5 exact
- Workspace hygiene: workspace + conformance + cuda-feature checks clean after the dependency security bumps (candle 0.11.1 / zip 9.10.1, serde_json 1.0.157); runner lib suite 287 passed / 2 ignored plain, 295 / 2 with `--features cuda`; pesti-safetensors 42/42 (verified 2026-12-29)
- Release automation closed-loop: every push to main verifies, bumps, regenerates the changelog above the preservation marker, and tags — proven through v0.1.8 in production
- crates.io Phase A surgery landed (`e55e67b` + `84cdcaf`): version requirements on every path dep; publish-first set ready; qwen2-bpe packaging-verified

**Throughput:** point-in-time numbers only. Committed GPU artifact:
[docs/benchmarks/BASELINE-RERUN-2026-12-27.md](docs/benchmarks/BASELINE-RERUN-2026-12-27.md)
(65.5 tok/s best config, large-batch ctx=8192/batch=1024). The Week-29 ~73 tok/s
figure's model file is now a stub. Native CPU measurements and the full
optimization journey: CHANGELOG preserved history ("Performance History").

## Active Workstreams

### 1. qwen4exp native speed (stage 6+)
Landed: rayon expert parallelization (2.1× decode), phase timers, row-parallel
output GEMV (7.8×), parallel GDN projections (7.6×). Measured net loss, kept
dormant: expert-slab LRU cache — one token's working set (~3.84GB) exceeds any
practical budget, so hit rate is structurally ~0% regardless of routing
concentration. Remaining MoE floor is IQ dequant compute (~960M elems/step);
levers: faster IQ3 decode, write-into-slice + thread_local scratch,
arena-backed cache (spec §16.7–16.8).

### 2. Conformance breadth
Close the open bugs below; characterize the 0.5B divergence before citing that
model as a conformance target. Gate register:
[crates/pesti-conformance/CONFORMANCE.md](crates/pesti-conformance/CONFORMANCE.md);
Kernel Conformance CI gate green since the candle-gating fix.

### 3. crates.io publishing
Phase A done (manifest surgery, metadata, publish-first READMEs). Next: push
approval cuts v0.1.9; then token + publish the mutually independent set
(qwen2-bpe, pesti-structural, pesti-expert-cache, pesti-mcp-server) in any
order. Decisions gating the rest: llama-cpp-sys-2 fork story for runner
(published manifests drop `[patch.crates-io]` — consumers would silently lose
the qwen4 pre-tokenizer), the `publish = false` trio (safetensors must precede
weightspace), conformance scope (default: don't publish; it's a CI gate).

### 4. Engine refactor phases 4–5 ([REFACTOR_SPEC.md](docs/REFACTOR_SPEC.md))
Phases 1–3 landed (fused attention, GEMM integration incl. the F-10 quantized
path, non-matmul GPU kernels). Phase 4: the Q4_K KV-cache module exists but is
not wired into the attention kernel (DeltaKvCache delta compression is the
integrated adjacent). Phase 5: execution graph / kernel fusion. Sequenced
around native-path work, not parallel to it.

## Completed (history in [CHANGELOG.md](CHANGELOG.md))

- **Decode ladder + conformance fixes** (2026-12-27/29): F-10 quantized GEMM, AVX2 dequant, SIMD dot, int8/Q6_K GEMV, EOS/EOG stop-token parity (`0073745`), batched CPU prefill — see Performance History
- **Release automation** (v0.1.5→v0.1.8): changelog preservation marker, conformance version sync, lockfile staging; verified in production across two bot runs
- **README/CHANGELOG par-down** + crates.io audit + Phase A surgery (`e55e67b`, `84cdcaf`)
- Earlier one-liners: fused attention (+59%, conformance-passing) · CUTLASS/cuBLASLt evaluation (negative result — plain cuBLAS optimal for m=1 decode shapes) · persistent weight caching + GQA (4.5×, Week 29; model file since stubbed) · softmask type-safe masking · tensor layer separation · llama.cpp replacement track phases 1–4 (CLI/studio/auto-tune/server) · structural PEG embeddings (100% workspace parse coverage; spec archived) · weightspace crate (spec archived) · pesti-state persistence · domain QLoRA pipeline (pesti-training, crabjar decision data)

## Known Issues / Debt (triaged 2026-12-29)

| Issue | Status | Impact |
|-------|--------|--------|
| Native fused-decode runtime crash on sm_86 (ILLEGAL_ADDRESS after clean attach). Triaged: jambo is sm_89 (4070 Ti SUPER) + sm_120 (5060 Ti) — not reproducible from this machine; the crash node is unidentified | Open P0 | GPU decode path blocked; repro needs an sm_86 node or an independent harness run there |
| Qwen3.5-4B quantized hybrid panic (recorded at `model.rs:3243`, mixed-dtype loading; BF16 passes). Triaged: no Qwen3.5 artifacts on jambo (test_models/ = TinyLlama only), line coordinates stale, no in-repo repro harness | Open — artifact-blocked | Blocks quantized-hybrid conformance; unblock = quantized GGUF + recorded repro command |
| 0.5B q4_k_m b64 diverges from FFI at char 57 — pre-existing, uncharacterized. Triaged: artifact-blocked (no Qwen2.5-0.5B locally); characterization also needs an FFI oracle run | Open — artifact-blocked | Don't cite 0.5B as a conformance model until characterized |
| Release bot leaves root `Cargo.lock` workspace-member versions stale each bump (manually synced in `8db0479`; bump step needs the same awk sync it does for the conformance lock) | Open | Release hygiene; local cargo runs silently re-sync and dirty the tree |
| Clippy lint debt: ~30+ style warnings workspace-wide (unnecessary casts, collect-then-scan, push-after-create); ci.yml clippy job is advisory until cleaned | Open | CI hygiene |
| No hosted cuda compile gate in CI (toolkit alignment: release installs 12.6, dev machines run 13.x); cuda-gated code verified locally + by release verify only | Open | CI coverage gap |

Resolved this pass (2026-12-29): `benchmark_pesti_runner.rs` compile rot — fossil removed
(orphaned at root `examples/`, BENCHMARKS.md rewritten to match reality); `ci.yml` PR
breakage — rebuilt on release.yml's proven setup pattern (mirror-lab clone + `.deps/`
reconstruction, default features, stable toolchain, advisory clippy); fmt debt — cleared.

Fork tracking: llama-cpp-sys-2 qwen4 patch — **superseded by published forks**
(2026-12-29): `pesti-llama-cpp-sys-2` 0.1.161 and `pesti-llama-cpp-2` 0.1.161 on
crates.io (wrapper forked at the lockfile-resolved version, not the workspace
entry literal — .146 references APIs removed before sys .161). Workspace deps
use `package = ...` renames so member keys, feature refs (`llama-cpp-cuda =
["llama-cpp-2/cuda"]`), and extern names are unchanged; `[patch.crates-io]`
removed; `.deps/` no longer referenced (kept on disk as fallback). Upstream main
already carries qwen4 (submodule bump `6edb00f`, 2026-12-23); removal condition:
an upstream release whose bundle includes the delta → switch back to registry
names, delete fork deps. CI's `.deps/` reconstruct steps are dead-but-harmless
until cleaned up (follow-up).

Dependabot cargo version updates: **removed** (added then removed same day) —
any cargo resolution in a fresh clone needs the mirror-lab sibling for the
durable-objects `mirror-log` path dep (verified: fresh-clone `cargo metadata`
fails there), and Dependabot does neither sibling clones nor `.deps/`
reconstruction. The llama-cpp coupling is now gone (published forks); the
remaining blocker is publishing mirror-lab's unpublished closure — mirror-wit →
mirror-kernel (path dep on wit, no version) → mirror-log 0.1.10 (in-tree bump
with rusqlite 0.42; published 0.1.9 is graph-incompatible with pesti's rusqlite
^0.42). `async-honesty` 0.1.0 is already published. Security coverage meanwhile
= weekly audit.yml gate (parses Cargo.lock directly, works bare); version bumps
are manual.

Retired earlier this pass: "pesti-safetensors: 4 failing tests" — verified 42/42 passing.

## Roadmap Hierarchy

| Document | Scope | Status |
|----------|-------|--------|
| [ROADMAP.md](ROADMAP.md) (this file) | Canonical planning: current state, workstreams, known issues | Active |
| [crates/pesti-runner/ROADMAP.md](crates/pesti-runner/ROADMAP.md) | Inference engine module detail | Module doc |
| [docs/REFACTOR_SPEC.md](docs/REFACTOR_SPEC.md) | Engine refactor phases 1–5 + exit criteria | Active (phases 1–3 landed) |
| [docs/spec-qwen4-native-reference.md](docs/spec-qwen4-native-reference.md) | qwen4exp native support: stages, cost model (§16.7–16.8) | Living |
| [crates/pesti-conformance/CONFORMANCE.md](crates/pesti-conformance/CONFORMANCE.md) | Conformance gate register (F-gates) | Active |
| [specs/PESTI_COMPLEXITY_ARCHITECTURE_SPEC.md](specs/PESTI_COMPLEXITY_ARCHITECTURE_SPEC.md) | KernelSelector architecture; selector integrated into DispatchContext, full dispatch migration not yet verified | Living |
| [docs/SPEC_LLM_RUNNER_TRAINING.md](docs/SPEC_LLM_RUNNER_TRAINING.md) | Runner/tuning/safetensors track design | Historical — component status tracked in this file |
| [docs/spec-gpu-optimization-phases.md](docs/spec-gpu-optimization-phases.md) | GPU optimization phase specs | Historical (substrate work complete) |

Archived specs: WEIGHTSPACE_SPEC (`doc-archive/`), PESTI_STATE_SPEC and
structural-grammar-peg-spec (`specs/archive/`). `docs/ROADMAP.md` retired to a
pointer stub 2026-12-29 — its week-by-week itemization (Weeks 26–30) is
preserved in CHANGELOG history.

## Failure Modes (Reference)

When heading toward these patterns, expect trouble:

**CUDA synchronization:** `cuStreamSynchronize` is a no-op under `CU_CTX_SCHED_AUTO`. Always sync via `cuda_shim::stream_synchronize` (event-based) or `context_synchronize` for legacy-default-stream work. This will silently produce wrong results, not crash.

**Kernel stack arrays:** Stack array sizes in kernels are bounds, not dynamic allocation. Indexing past `MAX_SEQ = 512` causes silent corruption, not bounds check failure.

**Numerical stability at scale:** Softmax overflow only manifests at long sequences (seq=4096+). Short-sequence tests pass; production fails. Always test with seq=4096+.

**Examples rot fast:** After API changes, examples break before tests do. Treat example compilation as part of the test suite, not documentation.

**GPU memory allocation is cheap:** Don't over-optimize by avoiding `cudaMalloc`. The cost is in synchronization and kernel launches, not allocation.

---
*Updated: December 29, 2026 — full refresh from verified state (tests re-run, links audited, claims grep-checked). Week-by-week itemization retired to CHANGELOG preserved history.*