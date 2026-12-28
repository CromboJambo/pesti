#!/usr/bin/env bash
# perf_gate.sh — native-path tok/s regression gate for pesti.
#
# Runs benchmark_native_vs_ffi in NATIVE-ONLY mode (PESTI_BENCH_NATIVE_ONLY=1)
# N times, takes the median decode tok/s, and compares against a machine-keyed
# baseline. Exits 1 on regression beyond tolerance; prints gains otherwise.
#
# Usage:
#   scripts/perf_gate.sh <model.gguf> [tokens=64] [runs=3] [--update-baseline]
#
# Env knobs:
#   PERF_GATE_TOLERANCE  regression % before failure (default 15)
#   PERF_GATE_LOAD_MAX   refuse to run above this 1-min load average (default 8)
#   FORCE=1              override the load refusal (results unreliable — you were warned)
#
# Noise policy: benchmark numbers under heavy contention are noise — a 2x swing
# was observed on jambo with the Studio engine resident (2026-12-28). The gate
# refuses to run when load is high rather than recording garbage baselines.
#
# Baseline lives at scripts/perf_baseline_<hostname>.json — machine-specific,
# NOT committed (a jambo baseline is meaningless on ftw3). Re-create per host
# with --update-baseline on a quiet machine.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
MODEL="${1:?usage: perf_gate.sh <model.gguf> [tokens=64] [runs=3] [--update-baseline]}"
TOKENS="${2:-64}"
RUNS="${3:-3}"
UPDATE="${4:-}"
TOLERANCE="${PERF_GATE_TOLERANCE:-15}"
LOAD_MAX="${PERF_GATE_LOAD_MAX:-8}"
BASELINE="$SCRIPT_DIR/perf_baseline_$(hostname).json"
BINARY="$REPO_ROOT/target/release/examples/benchmark_native_vs_ffi"

if [[ ! -x "$BINARY" ]]; then
    echo "perf_gate: binary not found — building..." >&2
    (cd "$REPO_ROOT" && cargo build --release -p pesti-runner --example benchmark_native_vs_ffi)
fi

# ── Load check ────────────────────────────────────────────────────────────
LOAD1="$(awk '{print $1}' /proc/loadavg)"
if [[ "${FORCE:-0}" != "1" ]] && awk "BEGIN {exit !($LOAD1 > $LOAD_MAX)}"; then
    echo "perf_gate: load average $LOAD1 > $LOAD_MAX — numbers would be noise." >&2
    echo "perf_gate: wait for a quiet machine, or FORCE=1 to override." >&2
    exit 2
fi

# ── Runs ──────────────────────────────────────────────────────────────────
RATES=()
for i in $(seq 1 "$RUNS"); do
    OUT="$(PESTI_BENCH_NATIVE_ONLY=1 "$BINARY" "$MODEL" "$TOKENS" 2>/dev/null)"
    # Native-only summary line: "decode tok/s:  NATIVE <rate>"
    RATE="$(echo "$OUT" | grep -o 'NATIVE [0-9.]*' | head -1 | awk '{print $2}')"
    if [[ -z "$RATE" ]]; then
        echo "perf_gate: run $i produced no decode rate — harness broken?" >&2
        exit 1
    fi
    RATES+=("$RATE")
    echo "run $i: $RATE tok/s"
done

# ── Median ────────────────────────────────────────────────────────────────
MEDIAN="$(printf '%s\n' "${RATES[@]}" | sort -n | awk '
    {a[NR]=$1}
    END { if (NR % 2) print a[(NR+1)/2]; else printf "%.2f", (a[NR/2]+a[NR/2+1])/2 }')"
echo "median: $MEDIAN tok/s (${RUNS} runs, tolerance ${TOLERANCE}%)"

# ── Baseline write ────────────────────────────────────────────────────────
if [[ "$UPDATE" == "--update-baseline" ]]; then
    cat > "$BASELINE" <<EOF
{
  "decode_tps": $MEDIAN,
  "tokens": $TOKENS,
  "runs": $RUNS,
  "date": "$(date -Is)",
  "host": "$(hostname)",
  "git": "$(cd "$REPO_ROOT" && git rev-parse --short HEAD 2>/dev/null || echo unknown)"
}
EOF
    echo "perf_gate: baseline written to $BASELINE"
    exit 0
fi

if [[ ! -f "$BASELINE" ]]; then
    echo "perf_gate: no baseline at $BASELINE — recording current as baseline." >&2
    exec "$0" "$MODEL" "$TOKENS" "$RUNS" --update-baseline
fi

BASE="$(grep -o '"decode_tps": *[0-9.]*' "$BASELINE" | awk '{print $2}')"
if [[ -z "$BASE" ]]; then
    echo "perf_gate: baseline at $BASELINE is malformed (no decode_tps)." >&2
    exit 1
fi

# ── Verdict ───────────────────────────────────────────────────────────────
awk "BEGIN {
    base = $BASE; med = $MEDIAN; tol = $TOLERANCE;
    floor = base * (1 - tol / 100);
    delta = (med - base) / base * 100;
    if (med < floor) {
        printf \"perf_gate: FAIL — median %.2f tok/s < baseline %.2f by more than %s%% (delta %+.1f%%)\n\", med, base, tol, delta;
        exit 1;
    }
    printf \"perf_gate: PASS — median %.2f vs baseline %.2f (%+.1f%%)\n\", med, base, delta;
}"