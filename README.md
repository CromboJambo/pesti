# PESTI - Portable Execution Substrate for Transformer Inference

```
▄▄▄▄▄▄▄▄▄     ▄▄▄▄▄▄▄▄▄         ▄▄▄▄▄     ▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄ ▄▄▄▄▄
█████ ▀█████▄  █████ ▀████▄   ▄▓▓▓▓▀▓▓▓▓▄  ▐▓█▓█▀▓███▓▀▓▓█▓▌ █▓█▓█
▓███▓  ▐█▓██▓▌ ▓█▓█▓  ▐▓█▓▓▌ ▐▓▓▓▓▌ ▐▓▓▓▓▌ ▐▓▓▓▌ ▓▓▓▓▓ ▐▓▓▓▌ ▓▓▓▓▓
▓▓▓▓▓   ▓▓▓▓▓▓ ▓█▓█▓   ▒▓▒▒░ ▓▒▓▒▒   ▒▒▓▒▓ ▀     ▒▓▒▓▓     ▀ ▓▓▓▒▓
▓▓▓▒▓   ▒▒▒▒▒▒ ▒▓▓▒▓         ▓▒▓▓▒▄              ▒▒▒▒▓       ▓▓▓▓▒
▒▓▒▓▒ ▄▒▒▒▒▒▒▌ ░▓▓▒▓▓▒       ▀▀▀▓▒▓▒░▒▒▀▄        ▒░▒▓▒       ░▒░▓▒
▓░▓▒▒▓▒▒▒░▒░▀  ░░▒░░   ░░░░░        ▀░▒░▒▒       ░░░░░       ░░░░░
░▀█░▀          ▀░▀░░   ▀░▀░▀ ░░▀░░   ▀░░░▄       ░░░▀░       ▀░▀░░
  ▀               ▀     ▀     ▀  ▀   ▒▀ ▀░       ▀ ▀          ▀  ▀
▓ ▓▄▀          ▄▓ ▄▓   ▓ ▄▓▄ ▓▄ ▓▄   ▓▄▄▓▓       █ ▄▓        ▓▄ ▓▄
▒▄▒▒▒          ▒▒▄░▒  ▓▒▒▒▒▓ ▄▒▓▒▄  ▄▄▒▒▒▒       ▓▓▓▒▒       ▄▒▓▒▄
░░░░░          ░░░▒░▄░░░░░░▀ ▀▄░░░░░░░▄▀      ▄▒▒▒░░▄      ░░░░░
```

**Portable Execution Substrate for Transformer Inference**
*A learning-first Rust substrate for GGUF inference: parse, dequantize, and run
transformer forward passes from scratch (**with a numpy conformance oracle to prove it**)*

Supports standard dense transformers (Qwen2, LLaMA) and hybrid linear-attention architectures (Qwen3.5 Gated DeltaNet + MoE FFN).

---

## What This Is

PESTI is a Rust workspace for understanding LLM inference internals, built the
way you'd build it if you wanted to *contribute back* to llama.cpp / candle /
burn rather than just call them:

- **GGUF parsing + pure-Rust dequantization** of all K-family quantizations
  (Q2_K → Q8_0), verified byte-exact against a reference.
- **A CPU transformer forward pass** (RMSNorm → GQA attention → RoPE → SwiGLU
  FFN, all 24 layers + output head) that is **numerically conformant** with an
  independent pure-numpy reference.
- **A CUDA dispatch path** (`cudarc`-based) for GPU kernels, feature-gated so
  the crate compiles and the parser/dequant layer runs without a GPU.
- **pesti-runner**: inference engine — llama.cpp FFI backend for production speed plus a native pure-Rust transformer path that is the active conformance frontier: token-for-token agreement with the FFI oracle on the Qwen2.5 family, hybrid DeltaNet/MoE models through stage 4 (Qwen3.5-4B BF16: 64/64 top-1 vs llama.cpp). Last committed GPU benchmark: 65.5 tok/s best config ([docs/benchmarks/BASELINE-RERUN-2026-12-27.md](docs/benchmarks/BASELINE-RERUN-2026-12-27.md)); native CPU decode ladder reached ~34 tok/s on Qwen2.5-Coder-1.5B (jambo, 2026-12-29).
- **pesti-structural-tokenizer** — AST-based Rust code tokenizer for LLM code understanding. Published to crates.io as `pesti-structural-tokenizer` (v0.1.2); in-tree version is 0.1.5.

The headline capability is **conformance**: forward-pass fixes are checked
against `conformance-corpus/ref_forward.py` (an independent numpy oracle), not
just "it compiles" or "it runs." (The Qwen3.5 DeltaNet native reference was rebuilt after a 2026-09-12
non-conformance finding — stage 4 conformance now passes 64/64 top-1 vs
llama.cpp on BF16; see [CHANGELOG.md](CHANGELOG.md) and
docs/spec-qwen35-native-reference.md.)

Narrative history — milestones, the performance journey, conformance results —
lives in [CHANGELOG.md](CHANGELOG.md): generated release log on top, hand-written
history below its preservation marker.

---

## Quick Start

```bash
# Clone the workspace
git clone https://github.com/crombojambo/pesti.git
cd pesti

# Build the library (CPU path; no GPU required)
cargo build -p pesti-runner --lib

# Run the library test suite (dequant, tokenizer, kvcache, DeltaNet, MoE FFN, ...)
cargo test -p pesti-runner --features cuda --lib

# Dev harnesses: crates/pesti-runner/examples/ — several carry hardcoded
# dev-machine model paths; edit before running. Quarantined fossils live in
# crates/pesti-runner/examples-disabled/ (git-tracked, not built by default).
```

> **Note on `--features cuda`:** the `transformer` module itself compiles
> unconditionally; the feature switches on pesti's native CUDA kernel paths and
> candle-core's CUDA backend (building it requires the CUDA toolkit). Without
> it the library still builds — parser, dequant, CPU primitives — and GPU work
> falls back to CPU stubs at runtime.

---

## Current Status (honest)

### ✅ Verified working
| Capability | Evidence |
|------------|----------|
| K-family dequantization (Q2_K → Q8_0) | Byte-exact vs reference; covered by lib unit tests |
| **24-layer CPU forward pass** | **Conformant vs numpy oracle** — max per-layer Δ 7.6e-5, correlation 1.000000 (see [Conformance](#conformance)) |
| Coherent CPU text generation | `"The capital of France is"` → `"Paris. It is the largest city in Europe..."` |
| Self-contained GGUF tokenizer | Fox-sentence encodes to `[785, 3974, 13876, 38835, 34208, 916, 279, 15678, 5562, 13]`, matches HF reference |
| Library test suite | **287 passed / 0 failed / 2 ignored** (`cargo test -p pesti-runner --lib`) and **295 passed / 0 failed / 2 ignored** (`--features cuda --lib`), both verified 2026-12-29 post-dependency-bump; timing bench #[ignore]d (load-sensitive) |
| pesti-runner F16 GPU inference | **65.5 tok/s** best config (large-batch, ctx=8192/batch=1024) on Qwen2.5-0.5B-Q4_K_M — committed artifact [BASELINE-RERUN-2026-12-27](docs/benchmarks/BASELINE-RERUN-2026-12-27.md); the Week-29 ~73 tok/s figure's model file is now a 447-byte stub |
| Hybrid DeltaNet/MoE native path | **Qwen3.5-4B BF16 conformance complete (stage 4):** 64/64 top-1 vs llama.cpp, Pearson r=1.0; quantized-hybrid loading panics (open — see ROADMAP known issues). The historical ~12.5 tok/s figure was the FFI CPU baseline |
| llama.cpp FFI runner | ~218 tok/s on TinyLlama-1.1B, consistent across Q3_K_M–Q8_0 (historical, no committed artifact — recorded in `test_models/README.md`; removed from the runner README in the 2026-12-14 audit) |
| pesti-structural-tokenizer | Published to crates.io as `pesti-structural-tokenizer` (v0.1.2; in-tree 0.1.5); syn-based AST parsing; folded-map span folding; budget-aware collapsing |

---

## Conformance

The full 24-layer forward pass is verified against an independent pure-numpy
float32 oracle on `qwen2.5-0.5b-instruct-q4_k_m.gguf`. Headline result
(2026-08-22, Q4_K_M): max per-layer Δ **7.6e-5**, correlation **1.000000**
across all 896 dims × 24 layers and the full 151,936-dim logits — **PASS**.

Core loop: change a kernel or op → run `dump_all_layers` (quarantined in
`crates/pesti-runner/examples-disabled/` — restore it first) → diff against
`conformance-corpus/ref_forward.py` → deltas stay within f32 accumulation
order. Results table and full reproduce commands: [CHANGELOG.md](CHANGELOG.md)
(hand-written history); parser/dequant suite coverage:
[`conformance-corpus/CONFORMANCE.md`](conformance-corpus/CONFORMANCE.md).

---

## Architecture

### pesti-runner (Inference Engine)

```
┌─────────────────────────────────────────────────────────────┐
│                     pesti-runner                             │
├─────────────────────────────────────────────────────────────┤
│  GGUF v3 parser + pure-Rust K-family dequantization         │
│  (Q2_K → Q8_0, byte-exact)                                  │
│              ↓                                               │
│  Self-contained GGUF-embedded tokenizer (BPE + Qwen2 regex) │
│              ↓                                               │
│  Transformer forward pass (CPU path — verified)             │
│    Standard: RMSNorm → GQA attention → RoPE → SwiGLU FFN    │
│    Hybrid:   RMSNorm → DeltaNet/MoE FFN → full attention    │
│              ↓                                               │
│  Output head → logits                                        │
│                                                              │
│  CUDA dispatch path (feature-gated, --features cuda)        │
│    cudarc kernels: GEMM, attention, softmax                 │
└─────────────────────────────────────────────────────────────┘
```

### pesti-structural-tokenizer (Code Understanding)

```
Rust source → syn::parse_file() → AST walk → structural tokens
                                                    ↓
                                            Folded spans (hierarchical)
                                                    ↓
                                    Budget-aware collapsing (optional)
```

**Feature flags** (`pesti-runner/Cargo.toml`):
- `default` — empty (CPU parser + dequant + primitives)
- `cuda` — enables `cudarc` + candle-core's CUDA backend (real device/runtime modules; CPU stubs and candle_bridge fallback otherwise)
- `rust-tokenizer` — optional pure-Rust Qwen2 BPE tokenizer (`qwen2-bpe` crate)

> The **MistralRs** backend is a *tokenizer* source (it builds the real
> `tokenizers::Tokenizer` from GGUF-embedded arrays), not a separate inference
> engine. There is no `mistralrs` inference feature — `mistralrs-core` is a
> hard dependency used for tokenization only.

---

## Project Structure

```
pesti/
├── Cargo.toml                    # Workspace: [workspace.package] (auto-bumped per release); candle-core 0.10.2, cudarc 0.19
├── rust-toolchain.toml           # Pinned toolchain channel (ADR-019)
├── ROADMAP.md                    # Upcoming work, known issues, failure modes
├── conformance-corpus/           # numpy oracle + diff tools + canonical Q4_K_M model
│   ├── ref_forward.py            #   24-layer numpy reference
│   ├── probe_all_layers.py
│   ├── compare_all_layers.py
│   ├── compare_full_vectors.py
│   └── CONFORMANCE.md
├── docs/                         # Design docs, benchmarks, history (docs/ROADMAP.md retired — root is canonical)
├── specs/                        # Design specifications
├── scripts/                      # Benchmark and setup scripts
├── tests/                        # Standalone test files (workspace root)
├── cuda-oxide/                   # GPU kernel experiments (excluded from workspace; nightly toolchain)
│
├── crates/
│   ├── pesti-runner/             # Core inference engine: GGUF load, KV cache, sampling,
│   │   ├── src/                  #   CUDA dispatch (--features cuda), candle_bridge GEMM path
│   │   │   ├── transformer/      #   forward pass (model, layer, hybrid_block, rms_norm, linear, kv_cache, tokenizer)
│   │   │   ├── kernel/           #   CUDA kernels (PTX via include_str!) + dispatch + candle_bridge
│   │   │   ├── dequantize.rs     #   pure-Rust K-family dequantization
│   │   │   └── gguf_weight_loader.rs
│   │   ├── examples/             #   dev harnesses (several hardcode dev-machine model paths)
│   │   └── examples-disabled/    #   quarantined fossil examples (git-tracked, not deleted)
│   ├── pesti-cli/                # CLI — drop-in llama-cli replacement (enables pesti-runner/cuda)
│   ├── pesti-server/             # OpenAI-compatible HTTP server wrapper (enables pesti-runner/cuda)
│   ├── pesti-mcp-server/         # MCP server: structural tokenizer tools + crabjar-sandbox proxy
│   ├── pesti-studio/             # Hardware-aware model management & auto-tuning CLI
│   ├── pesti-gguf/               # Memory-safe GGUF parser (independent versioning, v0.2.5; has benches/)
│   ├── pesti-gguf-cli/           # GGUF inspection CLI: header, metadata, tensor list, quant info
│   ├── pesti-safetensors/        # Safe weight serialization: candle safetensors → SQLite-backed storage
│   ├── pesti-weightspace/        # Weight-space programming API: read, analyze, surgically edit weights
│   ├── pesti-state/              # Persistence & provenance layer for weight-space operations
│   ├── pesti-expert-cache/       # Three-tier MoE expert memory (VRAM → RAM → SSD; independent versioning)
│   ├── pesti-embeddings/         # Embedding model inference — text-to-vector conversion
│   ├── pesti-structural/         # PEG-based structural grammar engine + embedding features
│   ├── pesti-structural-tokenizer/ # syn-based AST code tokenizer (published: pesti-structural-tokenizer 0.1.2)
│   ├── pesti-durable-objects/    # Durable objects layer: snapshot persistence, versioning, migrations
│   ├── pesti-training/           # QLoRA fine-tuning pipeline for crabjar decision-engine data
│   ├── pesti-jev-training/       # JEV training-data selection via constraint propagation
│   ├── qwen2-bpe/                # Pure-Rust Qwen2 byte-level BPE (runner's rust-tokenizer feature)
│   ├── llm-plug-in/              # LLM runner plug-in protocol (crate name: pesti-plug-in)
│   └── pesti-conformance/        # Differential conformance suite — EXCLUDED from workspace
                                 #   (own lockfile; the Kernel Conformance CI gate)
```

> `pesti-conformance` is a **standalone** crate excluded from the workspace
> (`Cargo.toml` `exclude` list), not a workspace member — `cargo test
> --package pesti-conformance` will not resolve from the root.

---

## Hardware Requirements

### CPU-only (parser + dequant + forward pass)
- Any modern x86_64 or ARM64
- RAM: 8GB+
- No GPU required

### CUDA dispatch path
- NVIDIA GPU, CUDA 12.5+
- Tested: **RTX 4070 Ti SUPER** (sm_8.9, Ada) — primary dev hardware;
  **RTX 3070 Ti** (sm_86) — benchmark machine; **RTX 5060 Ti** (sm_12.0, Blackwell) in a dual-GPU setup

---

## Roadmap

Canonical planning doc: [ROADMAP.md](ROADMAP.md) — current state, active
workstreams, known issues. The engine refactor phases:
[`docs/REFACTOR_SPEC.md`](docs/REFACTOR_SPEC.md). Completed milestones and
engineering history live in [CHANGELOG.md](CHANGELOG.md).

### Next (frontier)
- [ ] qwen4exp stage 6+ speed — MoE IQ-dequant floor (~960M elems/step)
- [ ] Conformance breadth — Qwen3.5 quantized-hybrid panic, 0.5B divergence characterization, sm_86 fused-decode crash
- [ ] REFACTOR_SPEC phase 4-5 — KV-cache quantization into the attention kernel; execution graph / kernel fusion
- [ ] crates.io publishing — publish-first set (qwen2-bpe, structural, expert-cache, mcp-server), then runner after the llama-cpp-sys-2 fork decision
- [ ] Speculative decoding — candidate throughput lever, not started

---

## License

**AGPL-3.0-or-later**
*Open-source, copyleft, designed for learning and contribution.*

---

*Last updated: December 29, 2026 — par-down: narrative history (recent work, performance journey, conformance results, completed milestones) moved to the preserved section of [CHANGELOG.md](CHANGELOG.md); redundant Development Workflow section folded into Quick Start.*
*This README will change as I learn more. If it looks perfect, it's lying.*

---

**Contact**: [projects@crombo.dev](mailto:projects@crombo.dev) · **Security**: [Private vulnerability reporting](https://github.com/CromboJambo/pesti/security/advisories/new)
## Discussions

Discussions open when there is enough signal from users to justify the thread. If you have a use case that does not fit an issue, or want to explore a feature direction before committing to it, say so — that is how threads start.