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
- **pesti-runner**: inference engine with F16 compute via cuBLAS Hgemm — ~73 tok/s measured on Qwen2.5-0.5B-Instruct (RTX 3070 Ti) after architecture simplification and persistent weight caching (point-in-time Week 29 measurement; no benchmark artifact committed — re-run before relying on it). Experimental hybrid Gated DeltaNet + MoE FFN support (Qwen3.5); see the correction note in [ROADMAP.md](ROADMAP.md).
- **pesti-structural-tokenizer** — AST-based Rust code tokenizer for LLM code understanding, published to crates.io (v0.1.2).

The headline capability is **conformance**: forward-pass fixes are checked
against `conformance-corpus/ref_forward.py` (an independent numpy oracle), not
just "it compiles" or "it runs." (Caveat: the Qwen3.5 DeltaNet *native*
reference was found non-conformant on 2026-09-12 — see the correction note in
[ROADMAP.md](ROADMAP.md).)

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

# Dev harnesses live in crates/pesti-runner/examples/ — several carry
# hardcoded model paths from the dev machine; edit before running:
ls crates/pesti-runner/examples/

# End-to-end generation and per-layer dump examples (cpu_e2e_generate,
# gpu_e2e_generate, dump_all_layers) were quarantined to
# crates/pesti-runner/examples-disabled/ during the Weeks 27-29
# simplification — git-tracked, not built by default. Restore from there
# if you need them; the conformance reproduce commands below assume
# dump_all_layers has been restored.
```

> **Note on `--features cuda`:** the `transformer` module (and therefore the
> forward-pass examples) is gated behind the `cuda` feature in `src/lib.rs`.
> The *library* compiles without it (parser + dequant + CPU primitives), but
> running the transformer examples requires `--features cuda` even when they
> execute on the CPU path.

---

## Current Status (honest)

### ✅ Verified working
| Capability | Evidence |
|------------|----------|
| K-family dequantization (Q2_K → Q8_0) | Byte-exact vs reference; covered by lib unit tests |
| **24-layer CPU forward pass** | **Conformant vs numpy oracle** — max per-layer Δ 7.6e-5, correlation 1.000000 (see [Conformance](#conformance)) |
| Coherent CPU text generation | `"The capital of France is"` → `"Paris. It is the largest city in Europe..."` |
| Self-contained GGUF tokenizer | Fox-sentence encodes to `[785, 3974, 13876, 38835, 34208, 916, 279, 15678, 5562, 13]`, matches HF reference |
| Library test suite | **231 passed / 0 failed / 1 ignored** (`cargo test -p pesti-runner --features cuda --lib`, verified 2026-12-14 at current HEAD) |
| pesti-runner F16 GPU inference | **~73 tok/s** on Qwen2.5-0.5B-Instruct-Q4_K_M (RTX 3070 Ti) — after persistent weight caching + GQA optimization (4.5x speedup from post-refactor baseline of ~16 tok/s); point-in-time measurement, no benchmark artifact committed |
| Hybrid DeltaNet/MoE inference | **~12.5 tok/s** on Qwen3.5-4B — this is the llama.cpp-FFI baseline (CPU path), not a native-path measurement; see correction note in [ROADMAP.md](ROADMAP.md) |
| llama.cpp FFI runner | ~218 tok/s on TinyLlama-1.1B, consistent across Q3_K_M–Q8_0 (historical, no committed artifact — recorded in `test_models/README.md`; removed from the runner README in the 2026-12-14 audit) |
| pesti-structural-tokenizer | Published to crates.io (v0.1.2); syn-based AST parsing; folded-map span folding; budget-aware collapsing |

### 🔄 Recent Work (Weeks 30-49)

**Hybrid Architecture Support (Gated DeltaNet + MoE FFN):**
- **Gated DeltaNet layers** — linear attention with gated recurrent state. **Correction (2026-09-12):** the earlier "conformant vs llama.cpp reference (max Δ ~1e-4)" claim was wrong — pesti's native reference is missing conv1d+SiLU, L2 q/k norms, the delta correction term, per-head gated RMSNorm, and the output gate (see [ROADMAP.md](ROADMAP.md))
- **MoE FFN implementation** — router scoring, top-K expert selection, shared expert gating, weighted output combination
- **GGUF tensor mapping** for Qwen3.5 hybrid models (DeltaNet + MoE tensor names and layouts)
- **HybridBlock dispatch** — runtime layer routing between attention and linear-attention blocks
- **Qwen3.5-4B loads natively** (verified via `examples/probe_qwen35_native_load.rs`); DeltaNet reference semantics incomplete per the correction above — the ~12.5 tok/s figure is the llama.cpp-FFI baseline

**Major Architecture Simplification (Weeks 27-29):**
Major refactor completed to improve code maintainability and eliminate technical debt:
- **Removed dead inference engine variants** — consolidated to a single maintained path
- **Cleaned up unused kernel modules** — removed 15+ obsolete GPU kernel implementations
- **Simplified weight caching** — eliminated LRU eviction overhead, now uploads weights once at construction time
- **GQA optimization** — reduced redundant K/V cache transfers across query heads
- **Moved broken/obsolete examples** to `examples-disabled/` (git-tracked, not deleted)

Post-refactor baseline was ~16 tok/s; persistent weight caching + GQA optimizations brought it to ~73 tok/s.

### ⚠️ Frontier (not yet done — tracked in `docs/ROADMAP.md`)
- **KV cache quantization** — reduce KV cache memory bandwidth pressure
- **Speculative decoding** — increase effective tokens/sec without reducing per-token latency
- **Custom CUDA kernels for non-GEMM ops** — attention, RMSNorm, RoPE already on GPU but may have optimization headroom
- **Larger model support** — benchmark and optimize for 3B+ parameter models where GPU acceleration matters more

---

## Conformance

The full forward pass is verified against an independent pure-numpy float32
reference on `qwen2.5-0.5b-instruct-q4_k_m.gguf` (Qwen2.5-0.5B, 24 layers,
hidden 896). Full methodology + reproduce commands live in
[`conformance-corpus/CONFORMANCE.md`](conformance-corpus/CONFORMANCE.md).

**Result (2026-08-22, Q4_K_M, 10-token "fox" prompt, last position):**

| Check | Rust (pesti) | numpy (ref) | Verdict |
|-------|--------------|-------------|---------|
| All 24 layer norms | e.g. L0 3.8732 … L23 50.5135 | L0 3.8731 … L23 50.5135 | max Δ 1e-4 ✅ |
| Pre-head norm | 298.7678 | 298.7678 | Δ 0 ✅ |
| Top-8 token ids | `[220, 1416, 3555, 2585, 1096, 576, 758, 715]` | identical | ✅ |
| Argmax | 220 | 220 | ✅ |
| **Full-vector (896 d × 24 L)** | — | — | max Δ 7.6e-5, corr 1.000000 ✅ |
| **Full logits (151,936 d)** | — | — | max Δ 7.0e-5, corr 1.000000 ✅ |

**VERDICT: PASS** — pesti's full 24-layer forward pass is numerically
conformant with the independent numpy reference to within f32 accumulation
order. The sub-1e-3 deltas are the expected difference between pesti's Rust
Q4_K dequant/accumulation order and gguf's numpy order.

The wiring that was historically buggy is now conformant end-to-end:
QKV **bias** applied, **SwiGLU** = `silu(gate) * up` (sigmoid-based SiLU, not
silu²), **RoPE** at the true token position, and per-head **GQA**
(`n_head=14`, `n_head_kv=2`).

Reproduce:
```bash
MODEL=conformance-corpus/qwen2.5-0.5b-instruct-q4_k_m.gguf

# numpy oracle
python3 conformance-corpus/ref_forward.py "$MODEL" > /tmp/ref_all_layers.txt

# Rust dumper (same output grammar). NOTE: dump_all_layers was quarantined to
# crates/pesti-runner/examples-disabled/ during the Weeks 27-29 simplification —
# copy it back to crates/pesti-runner/examples/ before building.
cargo build -p pesti-runner --release --features cuda --example dump_all_layers
./target/release/examples/dump_all_layers "$MODEL" > /tmp/rust_all_layers.txt

# head-8 / norm / top-8 / argmax diff
python3 conformance-corpus/compare_all_layers.py \
  /tmp/rust_all_layers.txt /tmp/ref_all_layers.txt --tol=1e-3

# gold-standard full-vector diff (all 896 dims × 24 layers + full logits)
python3 conformance-corpus/probe_all_layers.py "$MODEL" --out /tmp/probe_all_layers
./target/release/examples/dump_all_layers --dump /tmp/rust_probe "$MODEL"
python3 conformance-corpus/compare_full_vectors.py \
  /tmp/rust_probe /tmp/probe_all_layers --tol=1e-3
```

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
- `cuda` — enables `cudarc` + the `transformer` forward-pass module
- `rust-tokenizer` — optional pure-Rust Qwen2 BPE tokenizer (`qwen2-bpe` crate)

> The **MistralRs** backend is a *tokenizer* source (it builds the real
> `tokenizers::Tokenizer` from GGUF-embedded arrays), not a separate inference
> engine. There is no `mistralrs` inference feature — `mistralrs-core` is a
> hard dependency used for tokenization only.

---

## Performance

### Measured
| Metric | Value | Source |
|--------|-------|--------|
| CPU forward-pass correctness | max per-layer Δ 7.6e-5 vs numpy | `compare_full_vectors.py` |
| pesti-runner F16 GPU inference (current) | **~73 tok/s** (Qwen2.5-0.5B-Instruct, RTX 3070 Ti) | Week 29 measurement after weight caching optimization — point-in-time, no artifact committed |
| pesti-runner post-refactor baseline | ~16 tok/s | After architecture simplification (Weeks 27-28) |
| llama.cpp baseline | 504.04 tok/s (same model/hardware) | Reference comparison |
| llama.cpp FFI runner (TinyLlama-1.1B, CPU) | ~218 tok/s, <3% variance across Q3_K_M–Q8_0 | historical; recorded in `test_models/README.md` (no committed artifact) |

### Optimization Journey
| Phase | Change | Result | Improvement |
|-------|--------|--------|-------------|
| Pre-refactor (Week 25) | F16 compute via cuBLAS Hgemm | 307.68 tok/s | — |
| Post-refactor baseline (Weeks 27-28) | Architecture simplification, dead code removal | ~16 tok/s | Cleaner codebase |
| Week 29 | Persistent weight caching + GQA optimization | **~73 tok/s** | **4.5x speedup** from post-refactor baseline |
| Target | Match llama.cpp baseline | 504.04 tok/s | ~6.9x remaining gap |

### Key Findings (Weeks 26-28)
- **cuBLASLt/CUTLASS integration tested but slower** for LLM decode shapes (m=1, tall-skinny) due to heuristic selection overhead
- **Plain cuBLAS + shape-based algorithm caching** is optimal for current architecture
- **GEMM compute path at practical optimum** — remaining gap stems from non-GEMM operations and memory bandwidth

### Structural Tokenizer Benchmarks
Validated across diverse Rust codebases:
- pesti workspace (450 files): **19.2x** compression vs BPE
- ~/projects/ (5,282 files, 12 projects): **24.0x** compression vs BPE
- ripgrep (110 files): ~23x compression vs BPE

Benchmark infrastructure: `crates/pesti-structural-tokenizer/examples/benchmark.rs`

---

## Development Workflow

```bash
# Build the library (CPU)
cargo build -p pesti-runner --lib

# Build with CUDA (forward pass + GPU kernels)
cargo build -p pesti-runner --features cuda

# Run the library test suite
cargo test -p pesti-runner --features cuda --lib

# Full test suite (lib + integration tests)
cargo test -p pesti-runner --features cuda --no-fail-fast

# Format the whole crate (rustfmt, edition 2024)
cargo fmt -p pesti-runner

# Conformance tooling (numpy oracle + Rust dumper + diffs)
python3 conformance-corpus/ref_forward.py conformance-corpus/qwen2.5-0.5b-instruct-q4_k_m.gguf
```

The conformance loop is the core workflow: change a kernel or op → run
`dump_all_layers` (quarantined in `crates/pesti-runner/examples-disabled/` —
restore it first) → diff against `ref_forward.py` → confirm the per-layer
deltas stay within f32 accumulation order before committing.

---

## Project Structure

```
pesti/
├── crates/
│   ├── pesti-runner/      # Main inference engine: parser, dequant, transformer, CUDA dispatch
│   │   ├── src/
│   │   │   ├── transformer/   #   forward pass (model, layer, hybrid_block, rms_norm, linear, kv_cache, tokenizer)
│   │   │   ├── kernel/        #   CUDA kernels (PTX via include_str!) + dispatch
│   │   │   ├── dequantize.rs  #   pure-Rust K-family dequantization
│   │   │   └── gguf_weight_loader.rs
│   │   └── examples/          #   dev harnesses (several hardcode dev-machine model paths)
│   ├── pesti-cli/         # CLI binary for inference (enables pesti-runner/cuda)
│   ├── pesti-gguf/        # GGUF parser crate (workspace member, v0.2.5)
│   ├── pesti-gguf-cli/    # GGUF CLI binary crate (workspace member, `cli` feature)
│   ├── pesti-safetensors/ # Safetensors crate (workspace member)
│   ├── llm-plug-in/       # llama.cpp FFI runner (workspace member)
│   ├── qwen2-bpe/         # Optional pure-Rust Qwen2 BPE tokenizer
│   └── pesti-structural-tokenizer/  # AST-based Rust code tokenizer (published to crates.io)
├── conformance-corpus/    # numpy oracle + diff tools + canonical Q4_K_M model
│   ├── ref_forward.py     #   24-layer numpy reference
│   ├── probe_all_layers.py
│   ├── compare_all_layers.py
│   ├── compare_full_vectors.py
│   └── CONFORMANCE.md
├── docs/                  # Design docs, benchmarks, roadmap
│   ├── ROADMAP.md         #   Upcoming work, known issues, failure modes
│   ├── REFACTOR_SPEC.md   #   5-phase GPU inference stack refactor plan
│   ├── benchmarks/        #   Weekly benchmark reports
│   └── history/           #   Archived week results
├── specs/                 # Design specifications
├── scripts/               # Benchmark and setup scripts
├── tests/                 # Standalone test files
└── examples-disabled/     # quarantined broken examples (git-tracked, not deleted)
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

For the full milestone-by-milestone plan (including engineering lessons and
known gaps), see [`docs/ROADMAP.md`](docs/ROADMAP.md). For the current 5-phase GPU inference stack refactor, see [`docs/REFACTOR_SPEC.md`](docs/REFACTOR_SPEC.md).

### Completed
- [x] GGUF v3 parsing + byte-exact K-family dequantization
- [x] CPU transformer forward pass, **24-layer conformant vs numpy**
- [x] Self-contained GGUF-embedded tokenizer
- [x] CUDA dispatch path (feature-gated)
- [x] Conformance tooling (numpy oracle + full-vector diffs)
- [x] pesti-structural-tokenizer v0.1.2 published to crates.io
- [x] pesti-runner F16 GPU inference — ~73 tok/s achieved after architecture simplification (point-in-time measurement)
- [x] Major codebase simplification and deduplication (Weeks 27-29)
- [x] Persistent GPU weight caching optimization
- [x] **Gated DeltaNet linear attention layers** — Stage 1 (config + loader) landed; native reference corrected 2026-09-12, semantics incomplete (see [ROADMAP.md](ROADMAP.md))
- [x] **MoE FFN implementation** — router, top-K experts, shared expert gating
- [x] **Qwen3.5 hybrid model support** — GGUF tensor mapping + native load verified (`examples/probe_qwen35_native_load.rs`); DeltaNet reference semantics incomplete per correction note
- [x] **pesti-cli binary** — CLI interface for inference with GPU layer control

### Next (frontier)
- [ ] KV cache quantization — reduce memory bandwidth pressure
- [ ] Speculative decoding — increase effective tokens/sec
- [ ] Custom CUDA kernels for non-GEMM operations
- [ ] Larger model support (3B+) with benchmarking
- [ ] Contribute back to llama.cpp / candle / burn

---

## License

**AGPL-3.0-or-later**
*Open-source, copyleft, designed for learning and contribution.*

---

*Last updated: December 14, 2026 (claims audit — stale benchmarks relabeled historical, dead example commands fixed, Qwen3.5 DeltaNet correction propagated)*
*This README will change as I learn more. If it looks perfect, it's lying.*
---

**Contact**: [projects@crombo.dev](mailto:projects@crombo.dev) · **Security**: [Private vulnerability reporting](https://github.com/CromboJambo/pesti/security/advisories/new)
## Discussions

Discussions open when there is enough signal from users to justify the thread. If you have a use case that does not fit an issue, or want to explore a feature direction before committing to it, say so — that is how threads start.