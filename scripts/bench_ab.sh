#!/usr/bin/env bash
# Run the native-vs-FFI CPU A/B benchmark locally or on a fleet host.
#
# Usage:
#   scripts/bench_ab.sh local  [model-path] [max_tokens]
#   scripts/bench_ab.sh <host> [model-path-on-host] [max_tokens]
#
# The harness is CPU-only in both arms (FFI runs n_gpu_layers=0), so no CUDA
# toolkit, GPU state, or inference services are needed on the target — safe to
# run alongside strata/llama-server. Target repo expected at ~/projects/active/pesti.
#
# Notes:
#   - No --features cuda required (default = []); a plain release build works.
#   - Native arm RAM footprint ≈ f32 weights + raw quantized bytes (~7.5 GB for
#     a 1.5B Q4_K_M). ftw3 (16 GB, fleet services resident) OOMs on 1.5B — use
#     the 0.5B corpus model there, or jambo (62 GB).
set -euo pipefail

TARGET="${1:?usage: bench_ab.sh <local|host> [model] [max_tokens]}"; shift
MODEL="${1:-}"; TOKENS="${2:-64}"

REPO="$(cd "$(dirname "$0")/.." && pwd)"
BIN_REL="target/release/examples/benchmark_native_vs_ffi"

if [[ ! -x "$REPO/$BIN_REL" && "$TARGET" == "local" ]]; then
    echo "building (no cuda features needed)..." >&2
    cargo build --release --manifest-path "$REPO/Cargo.toml" --example benchmark_native_vs_ffi
fi

ARGS=()
[[ -n "$MODEL" ]] && ARGS+=("$MODEL" "$TOKENS")

if [[ "$TARGET" == "local" ]]; then
    cd "$REPO" && exec "./$BIN_REL" ${ARGS[@]+"${ARGS[@]}"}
else
    ssh "$TARGET" "cd ~/projects/active/pesti && ./$BIN_REL ${ARGS[*]:-}"
fi