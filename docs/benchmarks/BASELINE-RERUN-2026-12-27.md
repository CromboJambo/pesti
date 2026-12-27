# Baseline re-run — 2026-12-27

## What this is

The Week 29 "~73 tok/s" claim in `docs/ROADMAP.md` had no committed artifact and a
standing note to re-run before relying on it. This is that re-run. The numbers are
what `pesti-studio benchmark` reported; the caveats state what the tool does and
does not measure.

## Setup

- Date: 2026-12-27
- Host: jambo (GPUs: RTX 4070 Ti SUPER sm_89, RTX 5060 Ti sm_120; the benchmark CLI
  exposes no device pinning — `gpu_layers=-1` "auto")
- Model: `~/models/gguf/Qwen2.5-0.5B-Q4_K_M.gguf` (397,807,936 bytes)
- Command: `pesti-studio benchmark ~/models/gguf/Qwen2.5-0.5B-Q4_K_M.gguf`
  (release build at commit `d31cf69`; includes the F-1/F-2 kernel fixes)
- Path measured: `pesti_runner::llama::LlamaRunner` → llama.cpp FFI, greedy sampling,
  fixed prompt "What is the capital of France? Answer in one word."

## Results

| Config | ctx | batch | gpu_layers | load_ms | tok/s |
|--------|-----|-------|------------|---------|-------|
| large-batch ← best | 8192 | 1024 | -1 (auto) | 259 | **65.53** |
| medium-batch | 4096 | 512 | -1 (auto) | 265 | 53.99 |
| small-batch | 4096 | 128 | -1 (auto) | 359 | 44.54 |

## Caveats

1. **The Week-29 baseline file is gone.** `qwen2.5-0.5b-instruct-q4_k_m.gguf` — the
   model named in ROADMAP — is now a 447-byte stub (Aug 7 mtime) that llama.cpp
   rejects (`general.alignment` type error). The August artifact recorded it at
   469 MB. Whatever truncated it, the ~73 tok/s number cannot be re-measured on that
   file; this re-run uses the sibling Q4_K_M export, which the August artifact
   measured at 87.4 tok/s through a different backend path.
2. **Different backend path than some prior numbers.** This measures the
   LlamaRunner/llama.cpp-FFI path, not pesti's native PTX/cuBLAS kernel stack.
   Comparisons across artifacts that used different paths are not apples-to-apples.
3. **Device selection is not exposed.** `gpu_layers=-1` lets llama.cpp decide; which
   of jambo's two GPUs served the run is not recorded by the tool.
4. **The tool exits 0 when every variant fails to load.** The first attempt (stub
   file) produced an empty results table and `BENCH_EXIT=0`. A benchmark that cannot
   load its model should exit non-zero; noted, not fixed.

## Comparison

| Source | Number | File | Hardware | Path |
|--------|--------|------|----------|------|
| Week 29 (ROADMAP) | ~73 tok/s | instruct-q4_k_m (now stub) | RTX 3070 Ti | LlamaRunner |
| August artifact | 85.8–87.4 tok/s | both Q4_K_M files | RTX 4070 Ti SUPER | "mistral.rs integration" |
| This re-run | 65.53 tok/s (best) | Qwen2.5-0.5B-Q4_K_M | jambo (auto) | LlamaRunner / llama.cpp FFI |

The spread across these rows is dominated by file/backend/hardware differences, not
by a single reproducible trend. Treat any single number as point-in-time; the artifact
exists so the measurement itself is committed, not because 65.53 is a performance
claim.