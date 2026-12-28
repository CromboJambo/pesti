#!/usr/bin/env python3
"""Strata-level trace comparison: pesti LayerTrace vs master attn-mix taps.

Per layer x position: cosine + relative L2 of attn_input — the one surface both
sides expose (master P4E_TAP_ATTN tap == pesti LayerTrace.attn_input, validated
at L0 in stage 4e-iii / spec §14). Builds the per-layer drift profile to test
the §14.3 hypothesis: smooth ~sqrt(depth) growth from master's Q8_0 kernel
noise = benign accumulation; module-specific jumps would implicate pesti code.
"""
import sys

import numpy as np

sys.path.insert(0, "/home/crombo/.hermes/cache/scratch")
from compare_acts import parse_trace  # noqa: E402

SCRATCH = "/home/crombo/.hermes/cache/scratch"
N_LAYER, N_POS, N_EMBD = 40, 48, 2048

# master taps: u32 nl + [layer][pos][dim] f32
dt = open(f"{SCRATCH}/qwen4exp_conf64.bin.layerinp", "rb").read()
(nl,) = np.frombuffer(dt, dtype="<u4", count=1)
assert nl == N_LAYER, nl
tap = np.frombuffer(dt, dtype="<f4", offset=4).reshape(nl, N_POS, N_EMBD)

traces = parse_trace(f"{SCRATCH}/qwen4exp_conf64.bin.trace")
assert len(traces) == N_POS, len(traces)
assert all(len(t) == N_LAYER for t in traces)
assert all(traces[0][i][0] == i for i in range(N_LAYER))  # il order matches index


def cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def ltype(il):
    if il == 1:
        return "PLE+GDN"
    return "QSA" if il % 4 == 3 else "GDN"


print(f"{'il':>3} {'type':<8} {'mean cos':>10} {'min cos':>10} {'mean rel':>10} {'max rel':>10}")
rows = []
for il in range(N_LAYER):
    cs, rs = [], []
    for p in range(N_POS):
        pesti = traces[p][il][1]  # attn_input
        m = tap[il, p]
        cs.append(cos(pesti, m))
        rs.append(rel(pesti, m))
    rows.append((il, ltype(il), float(np.mean(cs)), float(np.min(cs)),
                 float(np.mean(rs)), float(np.max(rs))))
    print(f"{il:>3} {ltype(il):<8} {np.mean(cs):>10.6f} {np.min(cs):>10.6f} "
          f"{np.mean(rs):>10.2e} {np.max(rs):>10.2e}")

rels = np.array([r[4] for r in rows])
growth = rels[1:] / np.maximum(rels[:-1], 1e-12)
med = float(np.median(growth))
jumps = [(rows[i][0], round(float(growth[i]), 2)) for i in range(len(growth))
         if growth[i] > 2.5 * med]
print(f"\nmedian per-layer rel growth: {med:.3f}x")
print(f"jump layers (>2.5x median growth): {jumps if jumps else 'none'}")
print(f"L0 mean rel={rels[0]:.2e}  L39 mean rel={rels[-1]:.2e}  "
      f"ratio={rels[-1] / rels[0]:.1f}x (sqrt(40)={np.sqrt(40):.1f})")
print(f"global: min cos={min(r[3] for r in rows):.6f}, "
      f"max mean rel={rels.max():.2e}, worst layer={rows[int(rels.argmax())][0]}")

# per-type aggregation
for t in ("GDN", "QSA", "PLE+GDN"):
    sub = [r for r in rows if r[1] == t]
    if sub:
        print(f"{t:<8} n={len(sub):>2}  mean cos={np.mean([r[2] for r in sub]):.6f}  "
              f"mean rel={np.mean([r[4] for r in sub]):.2e}")