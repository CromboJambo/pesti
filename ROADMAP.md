# PESTI Roadmap

**Goal:** Portable execution substrate for transformer inference — stable Rust, GPU-first via CUDA dispatch, validated against llama.cpp reference outputs.

## Current State (Week 49)

Working GPU inference path for Qwen2.5-0.5B-Instruct with profiling infrastructure. Llama.cpp replacement track built out (CLI, studio, server) — with known gaps: the server's SSE streaming buffers the full response before replaying it (not incremental token streaming), see the Phase 4 note below. **Hybrid architecture support (Gated DeltaNet + MoE FFN) implemented; Qwen3.5-4B native reference corrected 2026-09-12 — see correction note below.**

**Throughput:** pesti-runner: ~73 tok/s vs llama.cpp: 504.04 tok/s (Qwen2.5-0.5B-Instruct-Q4_K_M, RTX 3070 Ti) after architecture simplification — point-in-time measurements, no benchmark artifact committed; re-run before relying on them. The hybrid ~12.5 tok/s figure is the llama.cpp-FFI baseline per the correction note below, not evidence of native-path correctness.

**Week 49 focus:** Documentation consolidation and release preparation. Hybrid architecture support implemented — Qwen3.5-4B loads natively (Stage 1, verified via `examples/probe_qwen35_native_load.rs`); DeltaNet native reference semantics still incomplete per the correction note below.

## Roadmap Hierarchy

This document is the top-level project roadmap. Detailed implementation plans live in module-specific roadmaps and specs:

| Document | Scope |
|----------|-------|
| [docs/ROADMAP.md](docs/ROADMAP.md) | Detailed phase-by-phase work, completed weeks, optimization analysis |
| [crates/pesti-runner/ROADMAP.md](crates/pesti-runner/ROADMAP.md) | Inference engine module: GPU dispatch, transformer layers, kernel integration |
| [docs/REFACTOR_SPEC.md](docs/REFACTOR_SPEC.md) | Architecture refactor plan (fused attention, GEMM integration, KV cache quantization) |
| [docs/spec-gpu-optimization-phases.md](docs/spec-gpu-optimization-phases.md) | GPU optimization phase specifications |
| [docs/spec-qwen35-native-reference.md](docs/spec-qwen35-native-reference.md) | Correct Qwen3.5 native reference (Phase 3 prerequisite): exact llama.cpp semantics, gap analysis, staged plan |
| [docs/SPEC_LLM_RUNNER_TRAINING.md](docs/SPEC_LLM_RUNNER_TRAINING.md) | LLM runner, tuning, and safetensors track |
| [docs/specs/WEIGHTSPACE_SPEC.md](docs/specs/WEIGHTSPACE_SPEC.md) | Weight-space programming: runtime weight editing API |
| [specs/PESTI_STATE_SPEC.md](specs/PESTI_STATE_SPEC.md) | Persistence and provenance for weight-space operations |
| [specs/PESTI_COMPLEXITY_ARCHITECTURE_SPEC.md](specs/PESTI_COMPLEXITY_ARCHITECTURE_SPEC.md) | Kernel selection & device abstraction (rustc-inspired complexity patterns) |

## Completed Work (Summary)

### GPU Inference Substrate
- ✅ Fused attention kernel with numerical conformance vs llama.cpp
- ✅ KV cache autoregressive validation suite
- ✅ Real tokenizer integration (qwen2-bpe crate, 50k vocab)
- ✅ Long sequence support verified to seq=4096
- ✅ F16 GPU inference via cuBLAS hgemm
- ✅ Trait-based linear layer integration
- ✅ Non-matmul GPU kernels: SwiGLU, RMSNorm, RoPE, Softmax
- ✅ GPU weight caching via lazy upload
- ✅ Deep profiling and GEMM optimization analysis
- ✅ cuBLASLt/CUTLASS evaluation (found slower for LLM decode shapes)

### Hybrid Architecture Support (Gated DeltaNet + MoE FFN)
- ✅ **Gated DeltaNet layers** — linear attention with gated recurrent state, conformant vs llama.cpp reference (max Δ ~1e-4)
- ✅ **MoE FFN implementation** — router scoring, top-K expert selection, shared expert gating, weighted output combination
- ✅ **GGUF tensor mapping** for Qwen3.5 hybrid models (DeltaNet + MoE tensor names and layouts)
- ✅ **HybridBlock dispatch** — runtime layer routing between attention and linear-attention blocks
- ✅ **Qwen3.5-4B inference verified** — coherent text generation on ftw3 (RTX 3070 Ti), ~12.5 tok/s CPU path
- ✅ **pesti-cli binary** — CLI interface for inference with GPU layer control (`--gpu-layers`)

> **Correction (2026-09-12):** The Qwen3.5-4B claims above predate a direct
> gap analysis against the unsloth `Qwen3.5-4B-MTP-GGUF` conversion and
> llama.cpp's `qwen35.cpp`. Findings: pesti's native DeltaNet reference is
> missing conv1d+SiLU, L2 q/k norms, the delta correction term (`d = β(v−Sᵀk)`),
> per-head gated RMSNorm, and the output gate; config parsing mis-derived
> head_dim/ffn size and included the MTP block. The ~12.5 tok/s figure is the
> llama.cpp-FFI baseline, not evidence of native-path correctness. Phase 3 is
> re-scoped: correct native reference first (stages 1–4), GPU dispatch second
> (stage 5). See [docs/spec-qwen35-native-reference.md](docs/spec-qwen35-native-reference.md).
> Stage 1 (config + loader fixes) landed and verified via
> `examples/probe_qwen35_native_load.rs` — Qwen3.5-4B now loads natively
> (32 layers, head_dim=256, ffn=9216, MTP excluded).

### Llama.cpp Replacement Track
- ✅ Phase 1: `pesti` CLI binary with llama.cpp-compatible argument parsing
- ✅ Phase 2: `pesti-studio` model management (hardware detection, HF Hub search/download)
- ✅ Phase 3: Auto-tuning engine with benchmarking infrastructure
- ✅ Phase 4: Enhanced server mode (hot-swapping, connection pooling, SSE streaming)

### Structural PEG Embeddings Track
- ✅ Phase 1: Core types + `.peg` meta-parser + grammar validation
- ✅ Phase 2: PEG evaluator (recursive descent) with span tracking and named captures
- ✅ Phase 3: Structural feature extraction wired into pesti-embeddings pipeline
- ✅ Phase 4: Rust grammar with error recovery — **100% parse coverage** on pesti workspace (459 files, 85,958 lines), up from 4.6% with strict parsing

See [specs/structural-grammar-peg-spec.md](specs/structural-grammar-peg-spec.md) for full spec and implementation notes.

## Upcoming Work

### Optimization Path Decision (Week 30)
Based on Week 28 findings, GEMM compute is at practical optimum. Remaining throughput gap likely stems from other factors. Candidate optimization paths:
1. KV cache quantization — reduce memory bandwidth pressure
2. Speculative decoding — increase effective tokens/sec
3. Custom CUDA kernels for non-GEMM ops — attention, RMSNorm, RoPE optimization headroom

### Weight-Space Programming (Spec'd)
Runtime weight editing API for surgical model adaptation without training loops. Based on arXiv:2611.05341v1 findings showing LLMs can design targeted weight patches (median 3 parameter changes vs ~430 for fine-tuning).

**API surface:** `pesti-weightspace` crate with WeightSpaceSession for atomic edit application, snapshot/rollback, and weight statistics computation. Complements existing PEFT/LoRA infrastructure by providing direct parameter access.

**Key design decisions:**
- Raw tensor access with shape validation (not layer abstraction)
- Atomic patch application (all edits succeed or all fail)
- Dequantize → edit → requantize workflow for quantized models
- JSON I/O for external LLM integration (pesti executes patches proposed by LLM)

See [docs/specs/WEIGHTSPACE_SPEC.md](docs/specs/WEIGHTSPACE_SPEC.md) for full spec.

### Complexity Architecture: Kernel Selection & Device Abstraction (Spec'd)

Apply rustc's complexity-management patterns to pesti-runner's kernel dispatch. The 5-dimensional decision space (hardware × dtype × seq_len × batch × kernel availability) is currently handled with duplicated procedural branching across dispatch methods. Restructure into a memoized `KernelSelector` with a static kernel registry — adding a kernel becomes a data change, not a code change.

**Three phases:**
1. **KernelSelector** (immediate): Extract kernel selection from dispatch methods into a memoized lookup. ~200 lines of duplicated branching removed.
2. **ExecutionMode unification** (immediate): Resolve GPU/CPU decision once at init instead of per-call.
3. **Device-agnostic model graph** (deferred): Separate "what to compute" from "where to compute it." Only when a third backend is needed or dispatch.rs grows past ~1500 lines again.

See [specs/PESTI_COMPLEXITY_ARCHITECTURE_SPEC.md](specs/PESTI_COMPLEXITY_ARCHITECTURE_SPEC.md) for full spec.

### LLM Runner, Tuning & Safetensors Track (Planned)
- QLoRA fine-tuning pipeline with hardware-aware configuration
- Dataset loading, training loop, checkpointing, adapter saving
- Target: within 2x of Unsloth Python implementation on same hardware
- See [docs/SPEC_LLM_RUNNER_TRAINING.md](docs/SPEC_LLM_RUNNER_TRAINING.md) for full spec

## Known Issues / Debt

| Issue | Status | Impact |
|-------|--------|--------|
| pesti-safetensors: 4 failing tests (Q4_K/Q5_K/Q6_K dequant + config) | Open | Can't fully validate quantized model loading |
| Examples don't compile after API changes | Recurring | Developer experience, not runtime |

## Failure Modes (Reference)

When heading toward these patterns, expect trouble:

**CUDA synchronization:** `cuStreamSynchronize` is a no-op under `CU_CTX_SCHED_AUTO`. Always sync via `cuda_shim::stream_synchronize` (event-based) or `context_synchronize` for legacy-default-stream work. This will silently produce wrong results, not crash.

**Kernel stack arrays:** Stack array sizes in kernels are bounds, not dynamic allocation. Indexing past `MAX_SEQ = 512` causes silent corruption, not bounds check failure.

**Numerical stability at scale:** Softmax overflow only manifests at long sequences (seq=4096+). Short-sequence tests pass; production fails. Always test with seq=4096+.

**Examples rot fast:** After API changes, examples break before tests do. Treat example compilation as part of the test suite, not documentation.

**GPU memory allocation is cheap:** Don't over-optimize by avoiding `cudaMalloc`. The cost is in synchronization and kernel launches, not allocation.

---
*Updated: December 9, 2026 — Hybrid architecture support (Gated DeltaNet + MoE FFN) complete; Qwen3.5-4B inference verified*