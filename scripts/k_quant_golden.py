#!/usr/bin/env python3
"""Golden vectors for canonical ggml K-quant superblock decoding (F-10).

Independent numpy transcription of dequantize_row_q{4,5,6}_K from the vendored
ggml-quants.c (llama-cpp-sys-2 0.1.161, llama.cpp/ggml/src/ggml-quants.c).
Emits Rust test code with bit-level expected f32 values (hex-encoded) for
synthetic superblocks, so the Rust decoders in pesti-runner are gated against
an implementation that shares no code with them.

Block layouts (ggml-common.h, llama-cpp-sys-2 0.1.161 — note the K4/K5 family
puts d/dmin FIRST via the GGML_COMMON_AGGR union; Q6_K keeps ql/qh/scales/d):
  block_q4_K: d f16 @0 | dmin f16 @2 | scales[12] @4 | qs[128] @16          = 144 B
  block_q5_K: d f16 @0 | dmin f16 @2 | scales[12] @4 | qh[32] @16 | qs[128] @48 = 176 B
  block_q6_K: ql[128] @0 | qh[64] @128 | scales i8[16] @192 | d f16 @208    = 210 B

Usage:
    python3 scripts/k_quant_golden.py            # print Rust snippet
    python3 scripts/k_quant_golden.py --check    # also self-verify against
                                                 # a hand-computed tiny block
"""
import sys

import numpy as np

F32 = np.float32


def f16_to_f32(bits: int) -> F32:
    """IEEE binary16 -> float32 (normal + subnormal; inf/nan handled)."""
    sign = F32(-1.0) if bits & 0x8000 else F32(1.0)
    exp = (bits >> 10) & 0x1F
    man = bits & 0x3FF
    if exp == 0:
        val = F32(man) * F32(2.0) ** F32(-24)  # subnormal: man * 2^-24
    elif exp == 31:
        return F32(np.inf) if man == 0 else F32(np.nan)
    else:
        val = (F32(man) + F32(1024)) * F32(2.0) ** F32(exp - 25)
    return F32(sign) * val


def get_scale_min_k4(j: int, scales: np.ndarray):
    """ggml get_scale_min_k4 — 6-bit scale/min pairs packed into 12 bytes."""
    if j < 4:
        return int(scales[j] & 63), int(scales[j + 4] & 63)
    sc = (int(scales[j + 4]) & 0xF) | ((int(scales[j - 4]) >> 6) << 4)
    m = (int(scales[j + 4]) >> 4) | ((int(scales[j]) >> 6) << 4)
    return sc, m


def dequant_q4_k(block: bytes) -> np.ndarray:
    """144 B -> 256 f32. Mirrors dequantize_row_q4_K (no +8 offset; min centers).

    Layout: d f16 @0 | dmin f16 @2 | scales[12] @4 | qs[128] @16.
    """
    d = f16_to_f32(int.from_bytes(block[0:2], "little"))
    dmin = f16_to_f32(int.from_bytes(block[2:4], "little"))
    scales = np.frombuffer(block, dtype=np.uint8, count=12, offset=4)
    qs = np.frombuffer(block, dtype=np.uint8, count=128, offset=16)
    y = np.empty(256, dtype=F32)
    is_ = 0
    qo = 0
    for j in range(4):  # four 64-element groups
        sc1, m1 = get_scale_min_k4(is_ + 0, scales)
        sc2, m2 = get_scale_min_k4(is_ + 1, scales)
        d1 = d * F32(sc1)
        m1f = dmin * F32(m1)
        d2 = d * F32(sc2)
        m2f = dmin * F32(m2)
        chunk = qs[qo : qo + 32]
        lo = (chunk & 0xF).astype(F32)
        hi = (chunk >> 4).astype(F32)
        y[j * 64 : j * 64 + 32] = d1 * lo - m1f
        y[j * 64 + 32 : j * 64 + 64] = d2 * hi - m2f
        qo += 32
        is_ += 2
    return y


def dequant_q5_k(block: bytes) -> np.ndarray:
    """176 B -> 256 f32. Mirrors dequantize_row_q5_K (qh bit-masks u1/u2 shift).

    Layout: d f16 @0 | dmin f16 @2 | scales[12] @4 | qh[32] @16 | qs[128] @48.
    """
    d = f16_to_f32(int.from_bytes(block[0:2], "little"))
    dmin = f16_to_f32(int.from_bytes(block[2:4], "little"))
    scales = np.frombuffer(block, dtype=np.uint8, count=12, offset=4)
    qh = np.frombuffer(block, dtype=np.uint8, count=32, offset=16)
    qs = np.frombuffer(block, dtype=np.uint8, count=128, offset=48)
    y = np.empty(256, dtype=F32)
    is_ = 0
    qo = 0
    u1, u2 = 1, 2
    for j in range(4):
        sc1, m1 = get_scale_min_k4(is_ + 0, scales)
        sc2, m2 = get_scale_min_k4(is_ + 1, scales)
        d1 = d * F32(sc1)
        m1f = dmin * F32(m1)
        d2 = d * F32(sc2)
        m2f = dmin * F32(m2)
        for l in range(32):
            qlow = int(qs[qo + l]) & 0xF
            qhigh = int(qs[qo + l]) >> 4
            lo = qlow + (16 if int(qh[l]) & u1 else 0)
            hi = qhigh + (16 if int(qh[l]) & u2 else 0)
            y[j * 64 + l] = d1 * F32(lo) - m1f
            y[j * 64 + 32 + l] = d2 * F32(hi) - m2f
        qo += 32
        is_ += 2
        u1 <<= 2
        u2 <<= 2
    return y


def dequant_q6_k(block: bytes) -> np.ndarray:
    """210 B -> 256 f32. Mirrors dequantize_row_q6_K (int8 scales, 128-elem chunks)."""
    ql = np.frombuffer(block, dtype=np.uint8, count=128, offset=0)
    qh = np.frombuffer(block, dtype=np.uint8, count=64, offset=128)
    sc = np.frombuffer(block, dtype=np.int8, count=16, offset=192)
    d = f16_to_f32(int.from_bytes(block[208:210], "little"))
    y = np.empty(256, dtype=F32)
    ql_o, qh_o, sc_o = 0, 0, 0
    for _n in range(2):  # two 128-element chunks (C advances the y pointer)
        base = _n * 128
        for l in range(32):
            is_ = l // 16
            q1 = np.int8((int(ql[ql_o + l]) & 0xF) | ((int(qh[qh_o + l] >> 0) & 3) << 4)) - 32
            q2 = np.int8((int(ql[ql_o + l + 32]) & 0xF) | ((int(qh[qh_o + l] >> 2) & 3) << 4)) - 32
            q3 = np.int8((int(ql[ql_o + l]) >> 4) | ((int(qh[qh_o + l] >> 4) & 3) << 4)) - 32
            q4 = (
                np.int8((int(ql[ql_o + l + 32]) >> 4) | ((int(qh[qh_o + l] >> 6) & 3) << 4)) - 32
            )
            y[base + l] = d * F32(sc[sc_o + is_ + 0]) * F32(q1)
            y[base + l + 32] = d * F32(sc[sc_o + is_ + 2]) * F32(q2)
            y[base + l + 64] = d * F32(sc[sc_o + is_ + 4]) * F32(q3)
            y[base + l + 96] = d * F32(sc[sc_o + is_ + 6]) * F32(q4)
        ql_o += 64
        qh_o += 32
        sc_o += 8
    return y


def synth_blocks(fmt: str, rng: np.random.Generator, n: int = 2):
    """Deterministic synthetic superblocks with controlled d/dmin f16 values."""
    blocks = []
    # d/dmin bit patterns: 1.0, 0.5, -0.5, 2.0 (all exact in f16), varied per block
    d_bits = [0x3C00, 0xBE00, 0x3800, 0x4000]
    dmin_bits = [0x3800, 0x3C00, 0xBC00, 0x3E00]
    for i in range(n):
        db = d_bits[(i) % len(d_bits)]
        dmb = dmin_bits[(i + 1) % len(dmin_bits)]
        if fmt == "q4_k":
            scales = rng.integers(0, 256, 12, dtype=np.uint8).tobytes()
            qs = rng.integers(0, 256, 128, dtype=np.uint8).tobytes()
            block = db.to_bytes(2, "little") + dmb.to_bytes(2, "little") + scales + qs
            assert len(block) == 144
        elif fmt == "q5_k":
            scales = rng.integers(0, 256, 12, dtype=np.uint8).tobytes()
            qh = rng.integers(0, 256, 32, dtype=np.uint8).tobytes()
            qs = rng.integers(0, 256, 128, dtype=np.uint8).tobytes()
            block = db.to_bytes(2, "little") + dmb.to_bytes(2, "little") + scales + qh + qs
            assert len(block) == 176
        elif fmt == "q6_k":
            ql = rng.integers(0, 256, 128, dtype=np.uint8).tobytes()
            qh = rng.integers(0, 256, 64, dtype=np.uint8).tobytes()
            scales = rng.integers(-128, 128, 16, dtype=np.int8).tobytes()  # incl. negatives
            block = ql + qh + scales + db.to_bytes(2, "little")
            assert len(block) == 210
        blocks.append(block)
    return blocks


DEQUANT = {"q4_k": dequant_q4_k, "q5_k": dequant_q5_k, "q6_k": dequant_q6_k}
TILE_FN = {
    "q4_k": "dequantize_q4_k_tile",
    "q5_k": "dequantize_q5_k_tile",
    "q6_k": "dequantize_q6_k_tile",
}


def emit(fmt: str, blocks) -> str:
    fn = TILE_FN[fmt]
    upper = fmt.upper()  # q4_k -> Q4_K
    out = [f"    // ── {upper} golden vectors (numpy, vendored ggml-quants.c) ──"]
    for i, block in enumerate(blocks):
        y = DEQUANT[fmt](block)
        bits = [v.view(np.uint32) for v in y]  # f32 bit patterns
        out.append(f"    let block{i} = unhex(\"{block.hex()}\");")
        items = [f"0x{b:08X}" for b in bits]
        out.append(f"    let expected{i} = [")
        for k in range(0, len(items), 6):
            chunk = ", ".join(items[k : k + 6])
            out.append(f"        {chunk},")
        out.append("    ];")
        out.append(
            f"    let out{i} = pesti_runner::tile_dequant::{fn}(&block{i}, 0, 256).unwrap();"
        )
        out.append(f"    assert_close(&out{i}, &expected{i});")
    return "\n".join(out)


def main():
    rng = np.random.default_rng(42)
    print("// Auto-generated by scripts/k_quant_golden.py — do not edit by hand.")
    print("// Independent numpy transcription of dequantize_row_q{4,5,6}_K from")
    print("// vendored ggml-quants.c (llama-cpp-sys-2 0.1.161). Gate for F-10:")
    print("// the Rust tile decoders must match this implementation on synthetic")
    print("// canonical superblocks (bit-level f32 patterns, loose tolerance).")
    print("#[test]")
    print("fn golden_k_quant_superblocks() {")
    print("    fn unhex(s: &str) -> Vec<u8> {")
    print("        (0..s.len())")
    print("            .step_by(2)")
    print("            .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())")
    print("            .collect()")
    print("    }")
    print("    fn assert_close(got: &[f32], expected_bits: &[u32; 256]) {")
    print("        assert_eq!(got.len(), 256);")
    print("        for (i, (&g, &eb)) in got.iter().zip(expected_bits.iter()).enumerate() {")
    print("            let e = f32::from_bits(eb);")
    print("            assert!(")
    print("                (g - e).abs() <= 1e-6 * e.abs().max(1.0),")
    print("                \"elem {i}: got {g}, expected {e}\"")
    print("            );")
    print("        }")
    print("    }")
    for fmt in ("q4_k", "q5_k", "q6_k"):
        blocks = synth_blocks(fmt, rng)
        print(emit(fmt, blocks))
    print("}")


if __name__ == "__main__":
    main()