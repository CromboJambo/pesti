# Learned Retention from Decay (Decay-as-Teacher)

**Date:** December 10, 2026
**Status:** Draft — research direction, not yet scheduled
**Extends:** `KV-CACHE-COMPRESSION.md`, `GTD-AWARE-KV-CACHE-COMPRESSION.md`
**Upstream research:** `experiments/shor-grover-exploration` (GTD station, `lean/KvCacheCompress.lean`)

## North Star

> "Not only lossless — trained from the decay to reinforce what is retained."

Compression is not the end goal; compression is a **probe that reveals importance structure**.
By compressing and observing what decays, what persists, and what actually hurts when dropped,
the system learns which directions matter — then reinforces retention of the high-value ones.
This turns compression from a lossy nuisance into an active learning mechanism.

Lossless (or bounded-error) reconstruction is the *floor*. Trained-from-decay retention is the
*ceiling*: the goal shifts from minimizing reconstruction error to maximizing **retained utility**
under a bit budget, where utility is measured downstream (perplexity, attention mass, task accuracy),
not MSE.

## Why this is the right frame — the lab already runs this pattern

1. **mirror-log attention layer.** Observations get attention scores; high-attention ones are pinned
   (retention reinforced), low-attention ones decay. The "training" *is* the scoring mechanism learning
   from decay patterns what is worth keeping. This principle, already implemented.
2. **session-pruning-pipeline.** Prune old sessions but extract knowledge first — the extraction *is*
   the reinforcement of what's retained. Decay (pruning) teaches you what mattered.
3. **GTD curvature bounds.** Mean Ricci scalar −9.10 → errors decay geometrically along KV trajectories.
   The *rate* of that decay is information: stiff directions (fast-decaying, must retain) vs soft
   directions (slow-decaying, safely compressible). The metric tensor `M(x)` = second moment of
   displacement steps is already a decay/diffusion object — GTD uses it for *static* step allocation;
   this direction makes it **temporal and learned**.

## Current state in pesti (grounding)

`crates/pesti-runner/src/kernel/delta_kvcache.rs` already has:
- `DeltaQuantizer` — uniform-step delta quantization with anchor error bounds.
- `PerDimQuantizer` — metric-aware per-dimension steps (GTD Phase 1).
- `MetricEstimator` — per-dimension variance estimation (EMA, `with_alpha`, `with_warmup`).

What exists is **static, one-shot**: estimate variance → allocate steps → compress. There is no
temporal evolution tracking and no feedback from downstream impact. That is the gap this spec addresses.

## The Three Friends (timescale architecture)

Three estimator tiers on different timescales — a teacher-student study of whether geometry estimated
from KV-cache movement carries predictive information about the damage caused by perturbing that cache,
not simply a quantization benchmark. (Notation settled 2026-12-10: "Periodic" rejected — PF reads as
*fair-weather friend*; TAF names the tier by what anchors it.)

| Friend | Timescale | Mechanism | Status in pesti |
|--------|-----------|-----------|-----------------|
| **FF** — Fast Friend | Inference time | EMA tracks local representation dynamics; supplies inexpensive precision estimates | Exists: `MetricEstimator` (sliding-window second moments) |
| **TAF** — Temporally Anchored Friend | Calibration events | Decay/compression observations anchor corrections: what decayed, what survived, what hurt when dropped → corrects FF | Missing: Phase A traces + Phase B utility labels are exactly this tier |
| **SF** — Slow Friend | Research / training time | Full covariance analysis, geometric validation, Lean proofs establish when FF may be trusted | Partial: `KvCacheCompress.lean` bounds; covariance comparison not started |

The TAF is the load-bearing novelty: FF is a statistical estimator, and its relationship to task
sensitivity is a **hypothesis to validate, not an established fact**. Validate against actual held-out
loss increases and output degradation — Fisher/compression measurements are periodic references, never
ground truth for every finite quantization error. Training only against the reference assumes the very
relationship being discovered.

Mapping onto the engineering path below: Phase A (decay-trace capture) builds TAF's anchor log;
Phase B (utility labels) gives TAF its supervision signal; Phase C (retention policy) is FF acting on
what TAF taught it. SF sits alongside, proving the boundary between what is known and what is assumed.

## Research integration (from ChatGPT session, 2026-12-10/11)

**Prior art collision.** KVQuant (NeurIPS 2024) already uses diagonal Fisher information for
sensitivity-weighted non-uniform KV quantization. "Task sensitivity guides KV quantization" is
established. The novel question: *does the geometry of natural KV-cache movement predict task
sensitivity well enough to approximate, supplement, or improve Fisher-guided quantization?*

**Correction applied at source.** `GTD-AWARE-KV-COMPRESSION.md` (rev 2026-12-10) no longer claims
std-proportional steps minimize MSE at fixed bitwidth — they are range scaling (clipping avoidance +
relative-resolution equalization), and increase total MSE by (1 + CV(σ)²) absent clipping. Genuine
bit allocation is sensitivity-weighted water-filling under a bit budget; the displacement metric is
predictor/regularizer of the task metric, never an override.

**Experiment ladder** (identical storage budgets; measure perplexity delta, top-1 agreement):
uniform baseline → variance-proportional steps → inverse-variance steps → full covariance metric →
query-weighted distortion. Three hypotheses to separate: sensitivity ∝ λ, ∝ 1/λ, or independent of
both (suspicion: the third generally, first two per-layer/head/regime). Eigenvector perturbation test
uses symmetric ±ε along Ĝ directions to cancel the first-order gradient term; regression with
hierarchical layer/head effects on held-out sequences; compare normalized spectra and principal
angles, not raw magnitudes (different units). Keep full covariance early even if production is
diagonal — eigenvector alignment may matter more than diagonal entries.

**Stage C is decisive**: displacement alone vs Fisher alone vs combined, on unseen sequences. All
outcomes publishable — combined wins → geometry adds information; displacement ≈ Fisher → cheap proxy
worth having; neither → geometry describes representation dynamics, not importance.

**Two-paper split.** Paper A: *Geometric Predictability of KV-Cache Sensitivity* (does the local
second-moment tensor predict Fisher information geometry?). Paper B: *Geometry-Aware KV-Cache
Quantization* (can displacement, task sensitivity, or their combination improve rate-distortion?).
Establish the "why" before claiming the optimization works.

**Lean obligations (SF's job).** (1) Estimator correctness: EMA converges to the appropriate second
moment under stated stationarity/boundedness assumptions. (2) Quantization bound: reconstruction error
bounded under selected per-dimension steps. (3) Allocation optimality: sensitivity-weighted allocation
minimizes distortion under a stated bit budget and source model. (4) Calibration limitation: displacement
predicts task sensitivity *only* under additional assumptions — do not attempt the unconditional version;
it almost certainly does not hold. Prove what follows from assumptions; test the rest.

**Whiteboard question.** *Can information about what a representation retains and loses under compression
be used to learn an inexpensive geometric approximation of task sensitivity?* Unification: pesti's
compression work is the experimental substrate, MetricEstimator the online mechanism (FF), GTD the
geometric hypothesis, Fisher the task-sensitivity reference, TAF the supervision loop, Lean the guarantees.

**Trust conditions for displacement geometry** (all four required before FF may be trusted as a proxy):
temporal stability over the usage window; principal-direction correlation with measured sensitivity;
persistence across prompts and context lengths; beats a plain variance baseline on held-out damage
prediction. If these fail, the metric describes dynamics, not importance.

## Engineering path

### Phase A — Decay-trace capture (the foundation; buildable in one session)
- Extend `MetricEstimator` to track **temporal evolution**: `M_ii(t)` per layer/dim over decode steps,
  not just a snapshot.
- Log decay rates `λ_i` (exponential fit or curvature-derived) per dimension.
- Emit JSONL traces compatible with the gym `ml_export.rs` format (`~/training-data-dump/gym_data/`),
  so fleet inference runs become training data for free.
- **Dependency:** requires running inference with a model loaded (e.g. Qwen2.5-0.5B on ftw3 or local).

### Phase B — Utility labels
- Validation harness: measure downstream impact (perplexity delta, attention mass on dropped positions)
  when specific dimensions/positions are compressed or dropped.
- Correlate decay rates with utility → learn which directions actually matter for output quality.
- This is the "distortion" redefinition: distortion = downstream task impact, not MSE.

### Phase C — Retention policy
- Start **analytical**: keep dim `i` at position `t` if predicted utility > threshold, thresholds learned
  from Phase B data. (Mirrors mirror-log's attention-pinning rule.)
- Then **learned**: a small policy head `π(retain | decay_history, geometry)`, RL-flavored —
  state = KV geometry + decay history, action = retain/compress decision, reward = negative perplexity
  increase (or task accuracy).
- "Reinforce what is retained" = feedback loop where the policy updates from observed downstream impact.

## Proof obligation shift

`lean/KvCacheCompress.lean` proves **"error ≤ bound"** for anchor-based compression (bounded error,
not losslessness). This direction needs a richer theorem: **the retention policy, trained from observed
decay, provably converges to optimal importance allocation.**

The hyperbolic geometry (Ricci −9.10 → errors damp, don't accumulate) is exactly the condition that makes
such a guarantee tractable: if errors decay geometrically, the policy only needs to control the anchor
interval, and the learned part optimizes *where within that interval* to spend bits.

## Fleet angle

One retention policy trained on all nodes' decay traces (ftw3, lappy, artix-box, sovnode), deployed
everywhere. Compression mode becomes a **per-node placement decision**:
- lossless-uniform on VRAM-rich nodes (ftw3)
- metric-aware-delta on memory-constrained nodes (artix-box, sovnode)

Crabjar's orchestrator carries that policy once the inference-backend seam (`BackendKind::Pesti`,
crabjar spec I1/C1) exists. This is the C6/C7 seam earning its keep: research → spec → inference code
→ placement decision → learned compression policy.

## First concrete step

**Decay-trace capture in pesti (Phase A).** Instrument `delta_kvcache.rs` `MetricEstimator` with temporal
evolution logging. Buildable in one session, produces the data that feeds everything else, and slots
directly into the existing gym `ml_export` → ftw3 training pipeline.

## Open questions (recorded, not acted on)

- GTD Demo 3 anisotropy gap: the linear-chart estimate came out near-isotropic where the exact cometric
  is strongly anisotropic (ratio ~1.7 vs ~9.4); the unit test tolerance hides it. Likely the h-normalized
  Gaussian kernel compresses anisotropy. Re-run with fixed bandwidth / graph distances before trusting
  metric *shape* recovery (only scale + positive-definiteness are currently validated).
- Does decay-rate prediction actually correlate with downstream utility, or is variance a sufficient
  proxy? Phase B answers this empirically.