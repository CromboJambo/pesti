#!/usr/bin/env python3
"""Independent F32 recompute of L0 hc_mix (attn) for conformance token 0.

Semantics mirrored from master qwen4exp.cpp build_hc_mix (:439-495) and the
ggml-cpu fused dsv4_hc_pre kernel (ops.cpp:11759): grouped RMSNorm over
n_embd per stream (eps from GGUF), x gamma, merged down_inject matmul /hc,
silu, up matmul -> gate, sequential gated mean over streams * 1/hc.

Compares against master's attn-mix tap and pesti's LayerTrace for L0 pos 0.
"""
import struct
import sys

import numpy as np

PART1 = "/home/crombo/models/hf/hub/qwen4-ud-q2-k-xl-part00001.gguf.part"
F = open(PART1, "rb")

# ---------------------------------------------------------------- GGUF header
def u32():
    return struct.unpack("<I", F.read(4))[0]


def u64():
    return struct.unpack("<Q", F.read(8))[0]


def read_str():
    n = u64()
    if n > 10_000_000:
        raise SystemExit(f"string len {n} at pos {F.tell() - 8} — desync")
    return F.read(n).decode()


SCALAR_SIZE = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def skip_val(t):
    if t == 8:  # string
        n = u64()
        F.seek(n, 1)
    elif t == 9:  # array
        et = u32()
        cnt = u64()
        if et == 8:
            for _ in range(cnt):
                n = u64()
                F.seek(n, 1)
        else:
            F.seek(SCALAR_SIZE[et] * cnt, 1)
    else:
        F.seek(SCALAR_SIZE[t], 1)


assert F.read(4) == b"GGUF"
ver = u32()
ntensor = u64()
nkv = u64()
print(f"ver={ver} tensors={ntensor} kv={nkv}")
eps = None
for i in range(nkv):
    k = read_str()
    t = u32()
    print(f"kv[{i}] {k!r} type={t} pos={F.tell()}")
    if "layer_norm_rms_epsilon" in k:
        v = struct.unpack("<f", F.read(4))[0] if t == 6 else None
        eps = v
        print(f"  {k} = {v!r}")
    else:
        skip_val(t)
# tensor info entries: name, n_dims u32, shape u64×n_dims, dtype u32, offset u64
tinfo = {}
for _ in range(ntensor):
    name = read_str()
    nd = u32()
    shape = [u64() for _ in range(nd)]
    dt = u32()
    off = u64()
    tinfo[name] = (off, dt, shape)
pos = F.tell()
tds = (pos + 31) // 32 * 32  # data alignment 32
print(f"tensor data starts at {tds}")

OFF_NORM, DT_NORM, SH_NORM = tinfo["blk.0.hc_attn_norm.weight"]
OFF_DOWN, DT_DOWN, SH_DOWN = tinfo["blk.0.hc_attn_down_inject.weight"]
OFF_UP, DT_UP, SH_UP = tinfo["blk.0.hc_attn_up.weight"]
print(f"norm off={OFF_NORM} dt={DT_NORM} sh={SH_NORM}")
print(f"down off={OFF_DOWN} dt={DT_DOWN} sh={SH_DOWN}")
print(f"up   off={OFF_UP} dt={DT_UP} sh={SH_UP}")
SZ_NORM, SZ_DOWN, SZ_UP = 32768, 2263040, 2228224


def dequant_q80(raw, ne0, ne1):
    """Q8_0 [ne0 x ne1], blocks along ne0 -> flat[m*ne0 + k] = d*q."""
    nblk = ne0 // 32
    assert len(raw) == nblk * ne1 * 34, (len(raw), nblk, ne1)
    r = np.frombuffer(raw, dtype=np.uint8).reshape(ne1, nblk, 34)
    d = r[:, :, :2].copy().view("<f2").reshape(ne1, nblk).astype(np.float32)
    q = r[:, :, 2:].view(np.int8).astype(np.float32)       # [ne1, nblk, 32]
    return (d[:, :, None] * q).reshape(ne1, ne0)           # [m, k] row-major


F.seek(tds + OFF_NORM)
gamma = np.frombuffer(F.read(SZ_NORM), dtype="<f4").astype(np.float32)
F.seek(tds + OFF_DOWN)
Wd = dequant_q80(F.read(SZ_DOWN), 8192, 260)   # [260, 8192] rows m, cols k
F.seek(tds + OFF_UP)
Wu = dequant_q80(F.read(SZ_UP), 256, 8192)     # [8192, 256]

print(f"gamma: min={gamma.min():.4f} med={np.median(gamma):.4f} max={gamma.max():.4f}")
print(f"Wd scale range: ok; Wu shape {Wu.shape}")

# ---------------------------------------------------------------- recompute L0
N_EMBD, HC = 2048, 4
assert eps is not None and abs(eps - 1e-6) < 1e-9, eps

# token 0 embedding from the pesti probe (bit-exact vs master mean tap)
d = open("/home/crombo/.hermes/cache/scratch/pesti_embd.bin", "rb").read()
(n_tok,) = np.frombuffer(d, dtype="<u4", count=1)
embds = np.frombuffer(d, dtype="<f4", offset=4).reshape(n_tok, N_EMBD)
emb = embds[0].astype(np.float32)

# hc_init: stream-major repeat
x = np.tile(emb, HC).astype(np.float32)  # [8192], stream c at [c*2048:]

# grouped rmsnorm + gamma (f32; numpy pairwise sums vs rust sequential ~ulp)
xn = np.empty_like(x)
for c in range(HC):
    seg = x[c * N_EMBD:(c + 1) * N_EMBD]
    mean_sq = np.float32(np.mean((seg * seg).astype(np.float32), dtype=np.float32))
    scale = np.float32(1.0) / np.sqrt(mean_sq + np.float32(eps))
    xn[c * N_EMBD:(c + 1) * N_EMBD] = (seg * scale) * gamma[c * N_EMBD:(c + 1) * N_EMBD]

# merged down_inject matmul, /hc, split lo|inject
lo_full = (Wd @ xn) * np.float32(0.25)  # [260]
lo = lo_full[:256].astype(np.float32)

# silu: x/(1+exp(-x))
lo_silu = (lo / (np.float32(1.0) + np.exp(-lo))).astype(np.float32)

# up matmul -> gate [8192]
gate = (Wu @ lo_silu).astype(np.float32)

# gated mean: sequential over streams, then *1/hc
sig = (np.float32(1.0) / (np.float32(1.0) + np.exp(-gate))).astype(np.float32)
mixed = np.zeros(N_EMBD, dtype=np.float32)
for c in range(HC):
    mixed += (xn[c * N_EMBD:(c + 1) * N_EMBD] * sig[c * N_EMBD:(c + 1) * N_EMBD]).astype(np.float32)
mixed *= np.float32(0.25)

# ---------------------------------------------------------------- compare
def rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


# master tap: [lid][pos][dim] f32 with u32 nl prefix
dt = open("/home/crombo/.hermes/cache/scratch/qwen4exp_conf.bin.layerinp.attn", "rb").read()
(nl,) = np.frombuffer(dt, dtype="<u4", count=1)
li = np.frombuffer(dt, dtype="<f4", offset=4).reshape(nl, 6, N_EMBD)
master = li[0, 0].astype(np.float32)

# pesti trace via the validated comparator parser
sys.path.insert(0, "/home/crombo/.hermes/cache/scratch")
from compare_acts import parse_trace  # noqa: E402

traces = parse_trace("/home/crombo/.hermes/cache/scratch/qwen4exp_conf.bin.trace")
pesti = traces[0][0][1]  # pos 0, layer 0, attn_input

print(f"\nL0 pos0 attn_input, ||master||={np.linalg.norm(master):.4f}")
print(f"  py vs master : rel={rel(mixed, master):.3e} cos={cos(mixed, master):.8f}")
print(f"  py vs pesti  : rel={rel(mixed, pesti):.3e} cos={cos(mixed, pesti):.8f}")
print(f"  pesti vs mast: rel={rel(pesti, master):.3e} cos={cos(pesti, master):.8f}")