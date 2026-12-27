# nvdriver + cuda-rust Integration Spec — Open-Stack GPU for PESTI on ftw3

**Date**: 2026-12-08 (updated 2026-12-26 with sessions 2–4: soak + throughput validation)
**Status**: Phases 0–1 validated on ftw3 GA104 bare-metal (§1a, §1b); Phase 2 partially advanced (PTX load fix `944f146`; runtime P0 open); Phases 3+ pending
**Target Hardware**: ftw3 (RTX 3070 Ti, GA104, sm_86, 8 GB VRAM)
**Related Specs**: GATED-DELTANET-INTEGRATION-SPEC.md, STRATA-TECHNIQUES-SPEC.md, gpu-correctness-fix.md
**Reference Repos**:
- https://github.com/nvdriver/nvdriver (MIT, kernel driver replacement)
- https://github.com/NVIDIA/cuda-rust (Apache-2.0, Rust CUDA platform)

## 1. Executive Summary

Two complementary open-source layers sit below PESTI's inference code:

1. **nvdriver** — clean-room `#![no_std]` Rust kernel driver replacing proprietary `nvidia.ko`. Works with unmodified NVIDIA userspace (`libcuda.so`). Solves the "proprietary kernel code" problem and potential ftw3 boot issues.

2. **NVIDIA/cuda-rust** — official NVIDIA Rust CUDA platform: host runtime crates (bindings, contexts, streams, async) plus two device-side kernel programming models (`cuda-oxide` for SIMT, `cutile-rs` for Tile). Solves the "hand-write PTX" problem and gives us fused QKV/MoE kernels off the shelf.

**Hybrid strategy**: Keep `cudarc` for existing GEMM/attention paths (working code, don't touch). Route **new heavy dev work** (Gated DeltaNet kernels, new attention variants) through cuda-rust. Vendor cuda-rust crates as needed to get things working — don't wait for API stability. The layers are independent: you can adopt either without the other.

## 1a. Validated Experiment — 2026-12-25 (ftw3, GA104 bare-metal)

First bare-metal nvdriver validation on RTX 3070 Ti (`10de:2482`, GA104), kernel 7.3.10-artix1-1
(Artix, GCC 16.2.1, IBT enabled, `CONFIG_MODVERSIONS` unset → built-in UVM path, bridge modules skipped).
Paired A/B against stock 580.196.11 in a single maintenance window (~50 min strata downtime).

### Results

| Measure | Stock 580.196.11 | nvidia_rs (master, 2026-12-25) |
|---|---|---|
| Offline validation gate | — | 5070 tests / 0 failed (`initramfs` step skipped: no busybox on ftw3, environmental) |
| CUDA smoke (`tools/vm/ga10x_cuda_smoke.py`, 8 checks) | PASS | PASS (incl. multiproc) |
| Decode tok/s — Qwen2.5-Coder-1.5B Q4_K_M, ngl=99, 64 tok, t=0 seed=42 | 137.0 / 137.4 | 137.9 / 138.5 (parity, +0.7%, within noise) |
| Output integrity (same prompt/seed, 512-token gen) | 954 chars | byte-identical |
| Memory clock under CUDA load | P0 9501 MHz | P0 9501 MHz |
| BAR1 total | 8192 MiB | 8192 MiB |

Harness note: decode A/B used llama.cpp (`llama-server`, same binary both arms). pesti-native GEMM parity landed later (sessions 2–4, §1b): `test_gemm_layout` max_diff 0.0 under both drivers.

### Unlock verdicts on this hardware (negative results included)

- **Resizable BAR1: no-op.** Firmware ReBAR already enabled; stock reports full 8 GiB BAR1.
- **`disable_cuda_p2`: no-op.** No Force-P2 memory lock observed on GA104 GDDR6X / R580.196.x — both
  drivers reach P0 9501 MHz under CUDA load. The +3% figure in upstream docs is RTX 4060 (GDDR6)-specific.
- **`mem_clk_offset_mhz`: no-op** (sweep completed session 2, §1b). Sysfs runtime-writable, units 2:1 (1000 = +500 MHz real); +250/+500 MHz → decode tok/s identical to baseline. No VBIOS clamp observed; the knob simply doesn't move GA104 GDDR6X.

### Bring-up friction (lessons for production cutover)

1. **Firmware `.fwversion` strict check**: the default `ga10x_gsp_rm=580` profile rejects any blob whose
   embedded version ≠ 580.178.04 — including a newer 580.196.11 blob copied into place under an old name.
   Fix: extract the real `gsp_ga10x.bin` from the stock package (Arch: `nvidia-580xx-utils-580.178.04-*`
   in pacman cache → `/usr/lib/firmware/nvidia/580.178.04/`) and stage it at
   `/lib/firmware/nvidia/580.178.04/`. Left staged on ftw3 (harmless to stock, required for nvdriver boots).
2. **riod blocks module swaps**: its 30 s GPU-idle poller (`--idle-gpu-percent`) holds transient libcuda
   opens that keep `nvidia_rs` refcount > 0 and trigger GSP boot retries. Stop riod (and all GPU services)
   before rmmod/insmod.
3. **Unload refcnt leak** (diagnosed sessions 2–3, §1b): after a successful boot with all GPU services stopped,
   `rmmod nvidia_rs` stays "in use" (refcnt 1) with empty holders, no `/dev` fds, and PCI still bound —
   an internal kernel reference (workqueue/event-vector not released on the exit path). Persists post-#513
   (GB203 refcnt=2 fix) on master `e204acf`; filed upstream as a GA104 data point on #491. Operational rule:
   **reboot is the only recovery** — plan maintenance windows accordingly.
4. **Display stack pins `nvidia_drm`**: ftw3 runs SDDM/Xorg on the GPU; stop the display manager before
   unloading the stock stack. nvdriver provides no GA104 display output (upstream KNOWN_LIMITATIONS #737) —
   plan for headless operation under nvdriver.
5. **Manual insmod only** (no `install.sh`, no modprobe.d blacklist, no autoload changes): reboot is always
   the rollback. This held true across three failed rmmod attempts during the window.

### Precedent

Upstream field report 2026-12-14: RTX 3070 LHR (GA104, `10de:2488`, 8 GiB) VFIO guest — CUDA smoke
all-pass, Ollama 9B decode parity (70.83 vs 71.18 tok/s), byte-identical output, headless with
modeset/drm blocked. Our run is the first **bare-metal** GA104 GeForce validation and extends coverage
to `10de:2482` (RTX 3070 Ti).

Artifacts: `ftw3:~/experiments/nvdriver-ftw3-results/`, runbook `~/experiments/RUNBOOK-nvdriver-ftw3.md`.

### 1b. Sessions 2–4 — 2026-12-26 (parity re-validation, soak, throughput)

Three follow-up windows on ftw3 after the initial validation (§1a). All ended with a clean reboot to stock;
fleet services auto-restored each time (dinit boot-linking + triage verified).

**Session 2 — parity re-validation under clean service stop.** Stopped riod/strata/sddm/llama-server in
dependency order, swapped stock→nvdriver, ran the full suite: CUDA smoke PASS; **pesti-native GEMM
(`test_gemm_layout`) max_diff 0.0 — identical to stock**; `benchmark_tok` 28.23–28.24 vs stock 28.09–28.12
(+0.5%); llama.cpp clean-path steady 137.8 tok/s vs stock 137.0/137.4 (parity). Clock sweep (§1a) completed:
no-op. rmmod then hit the refcnt leak (friction #3) → reboot restore.

**Session 3 — keep-test soak + upstream filing.** 15×2 min health/inference cycles under nvdriver with strata
serving qwen4-35b-a3b-compact: **stability PASS** (health green all cycles, VRAM flat 7346 MiB, no crashes).
Verdict corrected after review: the inference probes were silently failing auth (`/completion` + Bearer —
wrong endpoint and scheme; strata standalone requires `/v1/chat/completions` + `x-api-key`), so generation
throughput was NOT proven by this soak (lesson recorded in runbook + skill). #491 commented with the GA104
refcnt=1 data point (comment 8096663070). PTX fix committed (`944f146`, jambo main): decode-path kernels
(`rope.ptx`, `fused_decode_attention.ptx`, `scale.ptx`) lowered from ISA 9.4/sm_89 to **8.7/sm_86** — the
NVVM-generated headers targeted a newer driver/device pair than ftw3's (driver-580 CUDA 13.0 JIT ceiling,
sm_86), causing `CUDA_ERROR_UNSUPPORTED_PTX_VERSION`. Load-layer verified on ftw3: fused decode + RoPE
kernels now JIT and attach. Runtime warmup then exposed `CUDA_ERROR_ILLEGAL_ADDRESS` in the RoPE kernel —
the next layer of the known P0 (`gpu-correctness-fix.md`), previously masked by CPU fallback.

**Session 4 — throughput soak: PASS, and nvdriver is faster on MoE decode.** Probes fixed first (validated
against stock before the window). Decode A/B (`decode_probe.py`, identical fixture, temp=0, byte-identical
outputs both arms):

| | run1 | run2 | run3 | TTFT | byte-identical |
|---|---|---|---|---|---|
| stock 580.196.11 | 86.66 | 97.15 | 99.30 | ~0.17s | ✓ |
| nvdriver (master e204acf) | **104.13** | **112.37** | **113.21** | ~0.165s | ✓ |

All three nvdriver runs beat all three stock runs: **+~15% decode on the 35B-A3B MoE workload** with
numerically identical output. Sustained spot-checks 5/5 (real generations, VRAM flat). Hypothesis: nvdriver
holds P0 at idle (observed session 2) while stock parks P8 → memory-bound expert-streaming decode benefits
from sustained clocks; consistent with `mem_clk_offset_mhz` being a no-op atop an already-high policy.
Session 2's parity result was a *dense* 1.5B model — the MoE/streaming workload is where the difference shows.
**Open follow-up**: stock A/B with persistence mode / clock lock (`nvidia-smi -pm 1`, `-lgc`) to isolate
driver-specific behavior from plain clock policy.

Artifacts: `ftw3:~/experiments/nvdriver-session{2,3,4}-*/`, runbook `~/experiments/RUNBOOK-nvdriver-ftw3.md`.

## 2. Architecture Stack

```
PESTI (Rust inference framework)              ← our code
  ├─ cudarc 0.19.10                            ← EXISTING paths (GEMM, current attention)
  └─ cuda-rust crates (cuda-core, cuda-oxide,  ← NEW heavy dev work (DeltaNet, new kernels)
      cutile-rs, cuda-async)
       ↓ both talk to the same userspace
  libcuda.so / cuBLAS / NVRTC                  ← NVIDIA userspace (unmodified)
       ↓
  nvdriver .ko  OR  proprietary nvidia.ko      ← kernel driver (choose per-boot)
       ↓
  GA104 silicon (RTX 3070 Ti)
```

**Key property**: cudarc and cuda-rust are at the **same layer** — both are Rust APIs over `libcuda.so`. They can coexist in the same binary. No forced migration.

## 3. nvdriver Capabilities (Kernel Layer)

### 3.1 GPU Support Matrix (ftw3-relevant)

| GPU | Chip | CUDA Core | CUDA SM | Graphics | Display |
|-----|------|-----------|---------|----------|---------|
| RTX 3070 Ti | GA104 | Partial (75%) | Partial | Partial | Partial |
| RTX 3060 Ti | GA104 | ✅ Reports working | ✅ | ✅ vkcube, scanout | ✅ Desktop scanout |

**Status**: GA104 partial silicon support. RTX 3060 Ti (same chip) has confirmed CUDA core + display reports. For PESTI inference (compute, not display), partial CUDA SM is sufficient for GEMM/attention kernels.

**Update 2026-12-25**: first bare-metal GeForce GA104 validation completed on ftw3 (`10de:2482`, RTX 3070 Ti) — full CUDA driver-API parity + decode parity vs stock; see §1a. Upstream matrix still lists GA104 as pending (closed PR #556 was the only prior report, VFIO-scope).

**Update 2026-12-26**: sessions 2–4 (§1b) extended this to pesti-native GEMM parity (max_diff 0.0), a stability soak, and production-serving throughput (+~15% MoE decode vs stock, byte-identical outputs).

### 3.2 Techniques to Adopt from nvdriver

| Technique | Source | Relevance to PESTI | Effort |
|-----------|--------|-------------------|--------|
| **GGUF model loading with GPU split** | `tools/llama_cpp_load.py` | Directly enables Qwen3.8-27B on 8 GB VRAM via layer offloading | Medium |
| **CUDA transfer diagnostics** | `tools/diagnose_cuda_transfer.cu` | Debug H2D/D2H pinned copies, D2D buffers for tiered memory | Low |
| **PyTorch training throughput benchmarks** | `tools/pytorch_training_throughput.py` | Validate PESTI performance against known-good baselines | Low |
| **Performance validation methodology** | `tools/performance/` (STREAM Triad, FP16 GEMM) | Establish ftw3 baseline before/after driver swap | Low |
| **Resizable BAR1 by default** | Driver config | Larger GPU memory windows for weight loading | None (driver-level) |
| **PCIe P2P support** | Driver feature | Multi-GPU inference without CPU bounce buffers | None (driver-level) |
| **Profiling without root** | Driver feature | Lower-friction performance debugging on ftw3 | None (driver-level) |

### 3.3 Build & Validation Gate

nvdriver uses a 36-step validation gate (`tools/validate_all.sh`): unit tests, binary oracles (Unicorn), QEMU guest testing, kernel hygiene checks.

**Adopt for PESTI**: Mirror this rigor. PESTI's GPU correctness is still in progress (`gpu-correctness-fix.md`). Start with GEMM layout test + divergence diagnostic as the minimum gate.

## 4. cuda-rust Capabilities (Rust CUDA API Layer)

### 4.1 Crate Map

| Crate | Role | Replaces/Supplements |
|-------|------|---------------------|
| `cuda-bindings` | Raw CUDA driver API bindings | cudarc's binding layer |
| `cuda-core` | Contexts, streams, memory, modules, events, launch | cudarc's device/stream management |
| `cuda-async` | Lazy ops, futures, streams, graphs | Nothing in PESTI yet (new capability) |
| **`cuda-oxide`** | **SIMT kernel programming in Rust** (custom rustc codegen → SASS) | Hand-written PTX (Phase 5 spill checks become moot) |
| **`cutile-rs`** | **Tile programming model** (tensor tiles, compiler handles arch mapping) | Hand-written attention/GEMM kernels |
| `cutile-kernels` | Pre-built fused QKV + NVFP4 MoE kernels | PESTI's custom attention fusion work |

### 4.2 Hybrid Routing Rule

**Existing code stays on cudarc. New heavy dev work goes to cuda-rust.**

| Work Item | Path | Rationale |
|-----------|------|-----------|
| Existing GEMM (`cuda_bridge.rs`) | **cudarc** | Working (post-layout-fix), don't touch |
| Existing attention (`forward_gpu_manual`) | **cudarc** | In-progress correctness fix, stay stable |
| DeltaKvCache GPU kernels | **cudarc** | Already specified in PTX, low risk to migrate later |
| **Gated DeltaNet state-update kernel** | **cuda-oxide** | New code, complex recurrence, Rust > PTX for maintainability |
| **New attention variants (fused QKV)** | **cutile-rs** | `cutile-kernels` already has fused QKV — vendor it |
| **NVFP4 MoE (future models)** | **cutile-rs** | Pre-built kernel available |
| Async pipeline / graph capture | **cuda-async** | New capability, no cudarc equivalent worth keeping |

### 4.3 Vendoring Strategy

cuda-rust is "early-stage research project" (their words). Expect API breakage. Strategy:

1. **Add as workspace dependency first** — try using published crates
2. **If API breaks or feature missing**: vendor the specific crate into `pesti/crates/` (e.g., `pesti-cuda-oxide`) and patch locally
3. **Track upstream** in a `VENDOR-NOTES.md` per vendored crate: upstream commit hash, local patches applied, re-sync cadence
4. **Don't wait for 1.0** — vendor early, patch as needed. The goal is "get it working," not "maintain pristine upstream tracking"

### 4.4 License Compatibility

- cuda-rust: **Apache-2.0** (entire repo, all crates)
- PESTI: **AGPL-3.0-or-later**
- Compatible: AGPL can depend on Apache-2.0 (permissive → copyleft direction is fine)
- One exception noted in their LICENSE: fused QKV kernel retains MIT license + notice (also compatible)

## 5. Phased Implementation Plan

### Phase 0: ftw3 Recovery (Prerequisite)
**Trigger**: User fixes boot issue on ftw3
**Status**: DONE 2026-12-25 — ftw3 up on kernel 7.3.10-artix1-1, stock 580.196.11, strata serving fleet models.
**Tasks**:
- [x] Confirm ftw3 boots and is reachable via Tailscale (2026-12-25: SSH + LAN + dinit services healthy)
- [x] Check current NVIDIA driver state: `nvidia-smi`, `lsmod | grep nvidia`, `dmesg | grep -i nvidia` (stock stack: nvidia/uvm/drm/modeset, 580.196.11)
- [ ] Document boot issue root cause (driver-related? kernel module? firmware?) — *issue no longer blocking; root cause never isolated, deprioritized*
- [x] Verify system RAM for Q4_K_M layer offloading — *15 GB total on ftw3; tight for a 27B UD-Q4_K_M (~16 GB) offload, revisit at Phase 4*

### Phase 1: nvdriver Installation on ftw3
**Goal**: Replace proprietary NVIDIA kernel driver with nvdriver, validate PESTI + cudarc works
**Status**: DONE 2026-12-26 (manual-insmod variant; pesti-native GEMM parity complete, soak + throughput validated) — see §1a/§1b. Blacklist/install.sh still deferred (production-cutover decision pending).
**Tasks**:
- [x] Build nvdriver for GA104: `ARCH=x86_64 make modules` (requires kernel headers) — *built clean on 7.3.10-artix1-1; hygiene gate 18/18, IBT enforced*
- [x] Validate build: `sh tools/validate_all.sh` (36-step gate) — *offline gate: 5070 tests / 0 failed; `initramfs` step skipped (no busybox on ftw3)*
- [~] Install nvdriver `.ko`, blacklist proprietary `nvidia.ko` — *deliberately NOT done: manual insmod only so reboot = rollback (§1a friction #5). Blacklist/install.sh deferred until production-cutover decision*
- [x] Verify: `nvidia-smi` works (nvdriver provides compatible userspace interface) — *RTX 3070 Ti reported, full telemetry incl. fan/temp/power/P-state*
- [x] Run PESTI CPU inference test (baseline, no GPU) — *session 1: pesti CLI built on ftw3; Qwen2.5-0.5B coherent generation, load 309 ms, prompt eval 154.9 tok/s, decode 87.7 tok/s (CPU, alongside strata)*
- [x] Run PESTI GPU GEMM test: `cargo run --release -p pesti-runner --example test_gemm_layout --features cuda` — *max_diff 0.0 under BOTH stock and nvdriver (sessions 1–2); cudarc 0.19.x build.rs requires packed `CUDARC_CUDA_VERSION=13040` format*
- [x] **Success criteria**: `nvidia-smi` reports RTX 3070 Ti ✓, cuBLAS GEMM test passes with max_diff < 1e-3 ✓ (0.0, both drivers)

### Phase 2: GPU Correctness Validation on nvdriver
**Goal**: Resolve the existing GPU garbage-token issue (`gpu-correctness-fix.md`) with nvdriver as the driver layer
**Status update 2026-12-26 (§1b)**: decode-path PTX now loads on ftw3 (ISA 8.7/sm_86 fix `944f146`); warmup hits `CUDA_ERROR_ILLEGAL_ADDRESS` in the RoPE kernel — the divergence diagnostics below are the entry point, and this is squarely the `gpu-correctness-fix.md` P0 layer (pesti-side, not driver).
**Tasks**:
- [ ] Force clean rebuild: `cargo clean -p pesti-runner && cargo build --release -p pesti-runner --features cuda`
- [ ] Run divergence diagnostic on nvdriver: `cargo run --release -p pesti-runner --example diagnose_gpu_cpu_divergence --features cuda`
- [ ] Compare results to proprietary driver baseline (if available)
- [ ] Check if nvdriver's no-software-locks approach (Resizable BAR1, P2P) affects memory layout assumptions in `cuda_bridge.rs`
- [ ] **Success criteria**: GPU inference produces coherent text matching CPU path (prefix > 50% tokens)

### Phase 3: Adopt nvdriver Techniques + cuda-rust Spike
**Goal**: Integrate useful tools from nvdriver AND validate cuda-rust works on ftw3 hardware
**Tasks**:
- [ ] Port `tools/diagnose_cuda_transfer.cu` to PESTI as a diagnostic example (validate tiered memory H2D/D2H paths)
- [ ] Adapt `tools/llama_cpp_load.py` GPU split logic for PESTI's Qwen3.8-27B layer offloading strategy
- [ ] Add STREAM Triad + FP16 GEMM benchmarks to PESTI's test suite (baseline ftw3 performance)
- [ ] Document nvdriver build/install as a supported GPU driver path in PESTI README
- [ ] **cuda-rust spike**: Add `cuda-core` + `cuda-oxide` as workspace deps, compile a trivial "add two vectors" kernel on ftw3 via cuda-oxide
- [ ] **cuda-rust spike**: Try `cutile-kernels` fused QKV on a small tensor (validate it works on sm_86)
- [ ] **Success criteria**: PESTI has CUDA transfer diagnostics + ftw3 performance baselines + cuda-rust "hello world" kernel runs on GA104

### Phase 4: Qwen3.8-27B Deployment on ftw3
**Goal**: Run unsloth/Qwen3.8-27B-GGUF (UD-Q4_K_M) on ftw3 via PESTI with nvdriver
**Tasks**:
- [ ] Download `unsloth/Qwen3.8-27B-GGUF` UD-Q4_K_M (~16 GB) to ftw3
- [ ] Implement layer offloading: ~2-3 GB weights in VRAM (10-15 layers), rest on CPU RAM
- [ ] Validate GGUF tensor names for `qwen3_5` architecture in `pesti-gguf/src/format_inference.rs`
- [ ] Run inference with `-ngl 15` equivalent layer split
- [ ] Benchmark: target 2-5 tokens/sec decode at 2048 context
- [ ] **Success criteria**: Coherent text generation at ≥ 2 tok/s on ftw3

### Phase 5: Gated DeltaNet Integration (New Code → cuda-rust)
**Goal**: Implement native Gated DeltaNet support per GATED-DELTANET-INTEGRATION-SPEC.md
**Dependency**: Phases 1-4 complete (driver stable, GPU correctness resolved, cuda-rust spike validated)
**Tasks**: Per GATED-DELTANET-INTEGRATION-SPEC.md 5-phase plan, with cuda-rust routing:
- [ ] CPU reference implementation of Gated DeltaNet recurrence (pure Rust, no GPU)
- [ ] **CUDA kernel for state update via `cuda-oxide`** (Rust SIMT kernel → SASS, no hand-written PTX)
  - Fallback: if cuda-oxide can't target sm_86 correctly, write PTX as before
- [ ] **Attention layers: vendor `cutile-kernels` fused QKV** for the 16 Gated Attention layers
  - Fallback: keep existing cudarc attention path if cutile-rs API is too unstable
- [ ] Hybrid model integration (GGUF loading, layer scheduling)
- [ ] DeltaKvCache wiring for 16 Gated Attention layers (stays on cudarc/PTX for now)
- [ ] **Success criteria**: 3+ tok/s at 2048 context with ~115 MB context memory (vs ~2.1 GB dense)

### Phase 6: cuda-rust Deepening (Optional, Post-Stability)
**Goal**: Gradually shift more of PESTI's GPU surface to cuda-rust as it matures
**Trigger**: Phases 1-5 stable + cuda-rust API stabilizes
**Tasks**:
- [ ] Evaluate `cuda-async` for pipeline parallelism (overlap weight loading with inference)
- [ ] Evaluate migrating DeltaKvCache kernels from PTX to cuda-oxide
- [ ] Evaluate graph capture for decode loop (eliminate per-token launch overhead)
- [ ] **No forced timeline** — do this when it saves time, not to chase the new stack

## 6. Risk Assessment

| Risk | Likelihood | Impact | Mitigation |
|------|------------|--------|------------|
| GA104 partial silicon support insufficient for PESTI kernels | ~~Medium~~ **Low** (driver level) / Low-Medium (pesti kernels) | High | Driver-API parity confirmed (§1a); pesti-native GEMM max_diff 0.0 under nvdriver (§1b); full inference blocked by a pesti-side runtime bug (RoPE illegal-address, `gpu-correctness-fix.md` P0), not the driver |
| nvdriver + cudarc compatibility issues | Low | Medium | nvdriver explicitly supports unmodified `libcuda.so`; PESTI unchanged |
| Boot issue is NOT driver-related | Medium | Low | Phase 0 diagnosis clarifies; nvdriver still valuable as clean-room alternative |
| GPU correctness issue persists on nvdriver | Medium | High | Isolate: if garbage tokens continue, issue is in PESTI's CUDA bridge, not driver |
| 8 GB VRAM insufficient even with layer offloading | Low | Medium | Qwen3.8-27B hybrid architecture (DeltaNet) reduces context memory to ~115 MB; weights still need offloading |
| **cuda-rust API breakage mid-development** | **High** | **Medium** | **Vendor early, patch locally. Track upstream in VENDOR-NOTES.md. Don't block on upstream.** |
| **cuda-oxide can't target sm_86 correctly** | **Medium** | **Medium** | **Fallback to hand-written PTX (existing Phase 5 approach). cuda-rust is an optimization, not a requirement.** |
| **cutile-kernels fused QKV incompatible with PESTI's layer layout** | **Medium** | **Low** | **Vendor and patch. Or keep existing cudarc attention path.** |

## 7. Decision Points

1. **Replace or supplement proprietary driver?**
   - Recommendation: **Supplement**. Keep proprietary driver as fallback, use nvdriver for clean-room validation and when proprietary driver causes boot issues.
   - Rationale: nvdriver GA104 support is partial (75%); proprietary driver is fully validated. Use both where possible.
   - **Data update 2026-12-25 (§1a)**: paired A/B shows decode parity (+0.7%, noise) and byte-identical output; the two advertised bandwidth unlocks (BAR1, `disable_cuda_p2`) are no-ops on this card.
   - **Data update 2026-12-26 (§1b)**: clock sweep no-op; keep-test soak stability PASS; throughput soak PASS with **+~15% MoE decode** vs stock (byte-identical outputs) — hypothesis: P0 idle-residency clock policy, pending a stock persistence-mode control. Revised value proposition: clean-room validation + boot insurance **+ a potential fleet-wide perf lever on memory-bound workloads**; the rmmod refcnt leak (reboot-only recovery, filed upstream #491) remains the adoption blocker.

2. **Adopt nvdriver's 36-step validation gate?**
   - Recommendation: **Yes, adapted**. Start with GEMM layout test + divergence diagnostic as the minimum gate.

3. **cuda-rust: migrate or hybrid?**
   - Recommendation: **Hybrid, biased toward cuda-rust for new work**. Existing cudarc paths stay (working code). New heavy dev (DeltaNet kernels, new attention) goes to cuda-rust. Vendor aggressively — don't wait for API stability.
   - Rationale: Forced migration of working code is theater. New code in the better tool is progress.

4. **Port nvdriver tools or reference externally?**
   - Recommendation: **Port CUDA diagnostics** (small, directly useful). Reference GGUF loading tool until PESTI has native layer offloading.

5. **Vendor cuda-rust crates or track upstream?**
   - Recommendation: **Start with workspace deps, vendor the moment it's in the way**. cuda-rust is explicitly "early-stage research project." Getting PESTI working > maintaining pristine upstream tracking.

## 8. Success Criteria (Overall)

- [~] ftw3 boots reliably with nvdriver as kernel GPU driver — *boots clean every session (4/4); unload requires reboot (refcnt leak, upstream #491) → manual-insmod windows only until fixed*
- [~] PESTI + cudarc works on top of nvdriver without code changes — *GEMM parity 0.0 ✓; full inference blocked by pesti-side RoPE illegal-address P0 (not driver)*
- [ ] GPU inference produces coherent text (garbage-token issue resolved)
- [ ] Qwen3.8-27B runs on ftw3 at ≥ 2 tok/s with layer offloading
- [ ] Gated DeltaNet native support achieves 3+ tok/s at 2048 context
- [ ] New GPU kernels (DeltaNet) written in cuda-rust, not hand-written PTX
- [ ] PESTI has structured GPU validation gate (no regressions)
- [ ] Vendored cuda-rust crates tracked in VENDOR-NOTES.md with upstream hashes

## 9. References

- nvdriver repo: https://github.com/nvdriver/nvdriver
- NVIDIA/cuda-rust repo: https://github.com/NVIDIA/cuda-rust
- cuda-rust docs: https://nvidia.github.io/cuda-rust/
- cutile-kernels catalog (fused QKV, NVFP4 MoE): `cuda-rust/cutile-rs/cutile-kernels/`
- nvdriver build guide: `tools/validate_all.sh` (36-step gate), `ARCH=x86_64 make modules`
- PESTI GPU correctness: `specs/gpu-correctness-fix.md`
- Gated DeltaNet spec: `specs/GATED-DELTANET-INTEGRATION-SPEC.md`
- Strata techniques: `specs/STRATA-TECHNIQUES-SPEC.md`
- Qwen3.8-27B model card: https://huggingface.co/unsloth/Qwen3.8-27B-GGUF