# Pesti Runner Benchmarks

Current benchmark suite lives in `crates/pesti-runner/examples/`. Run from repo root:
`cargo run --release -p pesti-runner --example <name>` — check each example's docstring
for model-path arguments and feature requirements (cuda variants need `--features cuda`).

## Primary A/B Tools

- **`benchmark_tok.rs`** — decode tok/s A/B; the ROADMAP-sanctioned measurement for
  kernel/dispatch changes.
- **`benchmark_native_vs_ffi.rs`** — native engine vs llama.cpp FFI backend: parity + speed.
- **`benchmark_kernel_timing.rs`** — per-kernel timing breakdown (GEMM, attention) for
  bottleneck identification.

## Specialized Probes

`benchmark_kvcache_q4k.rs` · `benchmark_long_seq.rs` · `benchmark_cublaslt_shapes.rs` ·
`benchmark_pure_vs_ffi.rs` / `benchmark_pure_only.rs` · `benchmark_profile.rs` ·
`benchmark_cpu_vs_gpu.rs` · `benchmark_tok_q4k.rs`

Sprint-era probe files also live in this directory; they are kept for reference, not
maintained. The root-level `examples/benchmark_pesti_runner.rs` fossil was removed
2026-12-29 — it referenced pre-monorepo paths and model artifacts absent from the tree,
and was never compiled by the virtual workspace.

## Performance History

Historical benchmark results and target gaps live in [CHANGELOG.md](../../../CHANGELOG.md)
(Performance History section), not here — this file tracks what to run, not stale numbers.