//! IQ-family dequantization kernels (IQ3_XXS, IQ3_S, IQ4_XS, IQ4_NL).
//!
//! Pure-Rust ports of llama.cpp master's `dequantize_row_iq*` reference
//! functions (ggml/src/ggml-quants.c), mirroring the C operation order
//! exactly for bit-identical f32 output. Tables are generated from
//! ggml-common.h (`iq_dequant_tables.rs`) — never hand-edit.
//!
//! Block layouts (from ggml-common.h static_asserts):
//! - IQ3_XXS: 98 B / 256 elem — d(f16) + qs[64] + scales_and_signs[32]
//! - IQ3_S:  110 B / 256 elem — d + qs[64] + qh[8] + signs[32] + scales[4]
//! - IQ4_NL:  18 B /  32 elem — d + qs[16] (nonlinear 16-value codebook)
//! - IQ4_XS: 136 B / 256 elem — d + scales_h(u16) + scales_l[4] + qs[128]
//!
//! Verification: dual-reference bit-exact comparison against a standalone C
//! harness compiled from master (scratch/iq_ref/ref.c) on synthetic blocks and
//! real Qwen4-exp tensor slices; golden fixtures frozen in tests below.

use half::f16;

use crate::error::{Result, RunnerError};

mod tables {
    pub use crate::iq_dequant_tables::*;
}

/// Bytes per IQ3_XXS block (256 elements).
pub const IQ3_XXS_BLOCK_BYTES: usize = 98;
/// Bytes per IQ3_S block (256 elements).
pub const IQ3_S_BLOCK_BYTES: usize = 110;
/// Bytes per IQ4_NL block (32 elements).
pub const IQ4_NL_BLOCK_BYTES: usize = 18;
/// Bytes per IQ4_XS block (256 elements).
pub const IQ4_XS_BLOCK_BYTES: usize = 136;

#[inline]
fn f16_le(bytes: &[u8]) -> f32 {
    f16::from_le_bytes([bytes[0], bytes[1]]).to_f32()
}

fn block_error(fmt: &str, raw_len: usize, block_bytes: usize) -> RunnerError {
    RunnerError::Internal(format!(
        "{fmt} data length {raw_len} is not a multiple of block size {block_bytes}"
    ))
}

/// Dequantize IQ3_XXS blocks (98 B → 256 f32 each).
///
/// Mirrors `dequantize_row_iq3_xxs` (llama.cpp master ggml-quants.c:2690).
pub fn dequantize_iq3_xxs(raw: &[u8]) -> Result<Vec<f32>> {
    if raw.len() % IQ3_XXS_BLOCK_BYTES != 0 {
        return Err(block_error("IQ3_XXS", raw.len(), IQ3_XXS_BLOCK_BYTES));
    }
    let nb = raw.len() / IQ3_XXS_BLOCK_BYTES;
    let mut y = vec![0.0f32; nb * 256];

    for i in 0..nb {
        let base = i * IQ3_XXS_BLOCK_BYTES;
        let d = f16_le(&raw[base..base + 2]);
        // qs = x[i].qs (64 B), scales_and_signs = qs + QK_K/4 (32 B)
        let qs_off = base + 2;
        let sas_off = qs_off + 64;
        let y_base = i * 256;

        for ib32 in 0..8 {
            // memcpy(&aux32, scales_and_signs + 4*ib32, sizeof(uint32_t)) — LE
            let aux32 = u32::from_le_bytes([
                raw[sas_off + 4 * ib32],
                raw[sas_off + 4 * ib32 + 1],
                raw[sas_off + 4 * ib32 + 2],
                raw[sas_off + 4 * ib32 + 3],
            ]);
            // C: d * (0.5f + (aux32 >> 28)) * 0.5f — left-assoc f32 ops
            let db = (d * (0.5f32 + (aux32 >> 28) as f32)) * 0.5f32;
            for l in 0..4 {
                let signs = tables::KSIGNS_IQ2XS[((aux32 >> (7 * l)) & 127) as usize];
                let grid1 = &tables::IQ3_XXS_GRID[raw[qs_off + ib32 * 8 + 2 * l] as usize];
                let grid2 = &tables::IQ3_XXS_GRID[raw[qs_off + ib32 * 8 + 2 * l + 1] as usize];
                // C layout per l-group of 8: y[j] = grid1 (j<4), y[j+4] = grid2
                let g = y_base + ib32 * 32 + l * 8;
                for j in 0..4 {
                    y[g + j] = db
                        * grid1[j] as f32
                        * if signs & tables::KMASK_IQ2XS[j] != 0 {
                            -1.0
                        } else {
                            1.0
                        };
                    y[g + j + 4] = db
                        * grid2[j] as f32
                        * if signs & tables::KMASK_IQ2XS[j + 4] != 0 {
                            -1.0
                        } else {
                            1.0
                        };
                }
            }
        }
    }
    Ok(y)
}

/// Dequantize IQ3_S blocks (110 B → 256 f32 each).
///
/// Mirrors `dequantize_row_iq3_s` (llama.cpp master ggml-quants.c:2722).
pub fn dequantize_iq3_s(raw: &[u8]) -> Result<Vec<f32>> {
    if raw.len() % IQ3_S_BLOCK_BYTES != 0 {
        return Err(block_error("IQ3_S", raw.len(), IQ3_S_BLOCK_BYTES));
    }
    let nb = raw.len() / IQ3_S_BLOCK_BYTES;
    let mut y = vec![0.0f32; nb * 256];

    for i in 0..nb {
        let base = i * IQ3_S_BLOCK_BYTES;
        let d = f16_le(&raw[base..base + 2]);
        let qs_off = base + 2; // 64 B
        let qh_off = qs_off + 64; // 8 B
        let signs_off = qh_off + 8; // 32 B
        let scales_off = signs_off + 32; // 4 B
        let y_base = i * 256;

        for ib32 in (0..8).step_by(2) {
            let sc = raw[scales_off + ib32 / 2] as u32;
            // C: d * (1 + 2*(scales & 0xf)) — int math, then f32 multiply
            let db1 = d * (1 + 2 * (sc & 0xf)) as f32;
            let db2 = d * (1 + 2 * (sc >> 4)) as f32;
            // C advances qh += 2 per outer iteration: first half uses qh[ib32],
            // second half qh[ib32 + 1] (qh pointer starts at x[i].qh).
            let k = ib32 / 2;

            // First half: qh byte 2k, signs[8k..8k+4], qs[16k..16k+8]
            let qh0 = raw[qh_off + ib32] as u32;
            for l in 0..4 {
                let idx1 = raw[qs_off + ib32 * 8 + 2 * l] as u32 | ((qh0 << (8 - 2 * l)) & 256);
                let idx2 = raw[qs_off + ib32 * 8 + 2 * l + 1] as u32 | ((qh0 << (7 - 2 * l)) & 256);
                let grid1 = &tables::IQ3_S_GRID[idx1 as usize];
                let grid2 = &tables::IQ3_S_GRID[idx2 as usize];
                let signs = raw[signs_off + k * 8 + l];
                // C layout per l-group of 8: y[j] = grid1 (j<4), y[j+4] = grid2
                let g = y_base + k * 64 + l * 8;
                for j in 0..4 {
                    y[g + j] = db1
                        * grid1[j] as f32
                        * if signs & tables::KMASK_IQ2XS[j] != 0 {
                            -1.0
                        } else {
                            1.0
                        };
                    y[g + j + 4] = db1
                        * grid2[j] as f32
                        * if signs & tables::KMASK_IQ2XS[j + 4] != 0 {
                            -1.0
                        } else {
                            1.0
                        };
                }
            }
            // Second half: qh byte 2k+1, signs[8k+4..8k+8], qs[16k+8..16k+16]
            let qh1 = raw[qh_off + ib32 + 1] as u32;
            for l in 0..4 {
                let idx1 = raw[qs_off + ib32 * 8 + 8 + 2 * l] as u32 | ((qh1 << (8 - 2 * l)) & 256);
                let idx2 =
                    raw[qs_off + ib32 * 8 + 8 + 2 * l + 1] as u32 | ((qh1 << (7 - 2 * l)) & 256);
                let grid1 = &tables::IQ3_S_GRID[idx1 as usize];
                let grid2 = &tables::IQ3_S_GRID[idx2 as usize];
                let signs = raw[signs_off + k * 8 + 4 + l];
                let g = y_base + k * 64 + 32 + l * 8;
                for j in 0..4 {
                    y[g + j] = db2
                        * grid1[j] as f32
                        * if signs & tables::KMASK_IQ2XS[j] != 0 {
                            -1.0
                        } else {
                            1.0
                        };
                    y[g + j + 4] = db2
                        * grid2[j] as f32
                        * if signs & tables::KMASK_IQ2XS[j + 4] != 0 {
                            -1.0
                        } else {
                            1.0
                        };
                }
            }
        }
    }
    Ok(y)
}

/// Dequantize IQ4_NL blocks (18 B → 32 f32 each).
///
/// Mirrors `dequantize_row_iq4_nl` (llama.cpp master ggml-quants.c:2840).
pub fn dequantize_iq4_nl(raw: &[u8]) -> Result<Vec<f32>> {
    if raw.len() % IQ4_NL_BLOCK_BYTES != 0 {
        return Err(block_error("IQ4_NL", raw.len(), IQ4_NL_BLOCK_BYTES));
    }
    let nb = raw.len() / IQ4_NL_BLOCK_BYTES;
    let mut y = vec![0.0f32; nb * 32];

    for i in 0..nb {
        let base = i * IQ4_NL_BLOCK_BYTES;
        let d = f16_le(&raw[base..base + 2]);
        let qs = &raw[base + 2..base + 18];
        // C layout: y[j] = lo nibble, y[j+16] = hi nibble (j < 16)
        let yb = i * 32;
        for j in 0..16 {
            y[yb + j] = d * tables::KVALUES_IQ4NL[(qs[j] & 0xf) as usize] as f32;
            y[yb + 16 + j] = d * tables::KVALUES_IQ4NL[(qs[j] >> 4) as usize] as f32;
        }
    }
    Ok(y)
}

/// Dequantize IQ4_XS blocks (136 B → 256 f32 each).
///
/// Mirrors `dequantize_row_iq4_xs` (llama.cpp master ggml-quants.c:2858).
pub fn dequantize_iq4_xs(raw: &[u8]) -> Result<Vec<f32>> {
    if raw.len() % IQ4_XS_BLOCK_BYTES != 0 {
        return Err(block_error("IQ4_XS", raw.len(), IQ4_XS_BLOCK_BYTES));
    }
    let nb = raw.len() / IQ4_XS_BLOCK_BYTES;
    let mut y = vec![0.0f32; nb * 256];

    for i in 0..nb {
        let base = i * IQ4_XS_BLOCK_BYTES;
        let d = f16_le(&raw[base..base + 2]);
        // scales_h: uint16 LE at offset 2
        let scales_h = u16::from_le_bytes([raw[base + 2], raw[base + 3]]) as u32;
        let scales_l_off = base + 4; // 4 B
        let qs_off = scales_l_off + 4; // 128 B

        for ib in 0..8 {
            let ls = ((raw[scales_l_off + ib / 2] as u32 >> (4 * (ib % 2))) & 0xf)
                | (((scales_h >> (2 * ib)) & 3) << 4);
            // C: d * (ls - 32) — int math, then f32 multiply
            let dl = d * (ls as i32 - 32) as f32;
            // C layout per ib-group of 32: y[j] = lo nibble, y[j+16] = hi nibble
            let gb = i * 256 + ib * 32;
            for j in 0..16 {
                let q = raw[qs_off + ib * 16 + j];
                y[gb + j] = dl * tables::KVALUES_IQ4NL[(q & 0xf) as usize] as f32;
                y[gb + 16 + j] = dl * tables::KVALUES_IQ4NL[(q >> 4) as usize] as f32;
            }
        }
    }
    Ok(y)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic xorshift64* — same family as the K-quant tests.
    struct Rng(u64);
    impl Rng {
        fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            self.0 = x;
            x.wrapping_mul(0x2545_F491_4F6C_DD1D)
        }
        fn byte(&mut self) -> u8 {
            (self.next_u64() >> 33) as u8
        }
    }

    fn synthetic_blocks(fmt: &str, n_blocks: usize, seed: u64) -> Vec<u8> {
        let bsz = match fmt {
            "iq3_xxs" => IQ3_XXS_BLOCK_BYTES,
            "iq3_s" => IQ3_S_BLOCK_BYTES,
            "iq4_nl" => IQ4_NL_BLOCK_BYTES,
            "iq4_xs" => IQ4_XS_BLOCK_BYTES,
            _ => panic!("unknown fmt"),
        };
        let mut rng = Rng(seed);
        let mut raw = Vec::with_capacity(bsz * n_blocks);
        for _ in 0..n_blocks {
            // d: random f16 in a plausible weight range (avoid inf/nan patterns)
            let bits = 0x3C00 ^ (rng.next_u64() as u16 & 0x0FFF); // ~1.0 ± mantissa noise
            raw.extend_from_slice(&bits.to_le_bytes());
            for _ in 0..bsz - 2 {
                raw.push(rng.byte());
            }
        }
        raw
    }

    #[test]
    fn iq4_nl_length_and_finiteness() {
        let raw = synthetic_blocks("iq4_nl", 64, 42);
        let y = dequantize_iq4_nl(&raw).unwrap();
        assert_eq!(y.len(), 64 * 32);
        assert!(y.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn iq3_xxs_length_and_finiteness() {
        let raw = synthetic_blocks("iq3_xxs", 16, 7);
        let y = dequantize_iq3_xxs(&raw).unwrap();
        assert_eq!(y.len(), 16 * 256);
        assert!(y.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn iq3_s_length_and_finiteness() {
        let raw = synthetic_blocks("iq3_s", 16, 99);
        let y = dequantize_iq3_s(&raw).unwrap();
        assert_eq!(y.len(), 16 * 256);
        assert!(y.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn iq4_xs_length_and_finiteness() {
        let raw = synthetic_blocks("iq4_xs", 16, 1234);
        let y = dequantize_iq4_xs(&raw).unwrap();
        assert_eq!(y.len(), 16 * 256);
        assert!(y.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn rejects_misaligned_lengths() {
        assert!(dequantize_iq4_nl(&vec![0u8; 17]).is_err());
        assert!(dequantize_iq3_xxs(&vec![0u8; 97]).is_err());
        assert!(dequantize_iq3_s(&vec![0u8; 109]).is_err());
        assert!(dequantize_iq4_xs(&vec![0u8; 135]).is_err());
    }

    /// Golden fixtures: f32 bit patterns produced by the standalone C harness
    /// (scratch/iq_ref/ref.c — verbatim llama.cpp master dequantize_row_iq* +
    /// tables extracted from ggml-common.h). Blocks are deterministic synthetic
    /// data (Python random.Random, fixed seeds); goldens are the first 16 f32
    /// bit patterns per format. Bit-exact match = port fidelity.
    /// Regenerate: ~/.hermes/cache/scratch/extract_iq_refs.py + fixture script.

    #[test]
    fn golden_iq3_xxs_matches_c_harness() {
        const IQ3_XXS_BLOCKS: [u8; 392] = [
            76, 53, 216, 49, 232, 247, 138, 236, 91, 119, 12, 169, 128, 54, 154, 56, 234, 73, 124,
            177, 200, 54, 84, 248, 112, 18, 65, 49, 41, 22, 113, 197, 137, 93, 49, 120, 201, 83,
            61, 163, 202, 103, 108, 53, 16, 110, 119, 77, 54, 28, 166, 210, 159, 174, 84, 170, 219,
            225, 68, 101, 200, 97, 58, 108, 19, 103, 190, 171, 107, 1, 223, 118, 55, 136, 24, 88,
            203, 5, 94, 180, 92, 2, 67, 144, 209, 39, 252, 8, 110, 46, 71, 16, 195, 38, 103, 175,
            253, 186, 63, 49, 92, 229, 167, 145, 121, 42, 127, 216, 224, 130, 79, 222, 222, 46,
            176, 135, 174, 223, 1, 244, 21, 16, 8, 147, 88, 136, 242, 179, 224, 113, 214, 209, 30,
            173, 180, 156, 198, 154, 207, 117, 202, 163, 35, 175, 45, 236, 202, 51, 188, 238, 228,
            140, 114, 249, 227, 247, 35, 20, 245, 38, 226, 79, 86, 96, 17, 15, 140, 140, 176, 255,
            89, 118, 14, 49, 71, 173, 211, 83, 23, 71, 239, 39, 64, 119, 52, 108, 28, 134, 251,
            204, 230, 245, 81, 62, 24, 71, 115, 54, 250, 227, 45, 3, 3, 162, 101, 219, 156, 117,
            167, 145, 11, 205, 86, 61, 202, 69, 120, 169, 50, 141, 151, 137, 80, 85, 4, 239, 34,
            73, 88, 173, 93, 228, 103, 102, 163, 13, 190, 56, 132, 16, 55, 37, 170, 30, 37, 87, 31,
            94, 6, 114, 220, 170, 51, 173, 171, 175, 210, 93, 131, 169, 160, 140, 53, 32, 117, 139,
            142, 81, 76, 173, 77, 188, 65, 61, 225, 111, 52, 116, 249, 76, 192, 10, 62, 12, 148,
            254, 87, 189, 224, 112, 112, 170, 13, 68, 216, 52, 181, 52, 243, 8, 197, 230, 119, 249,
            251, 158, 236, 215, 14, 3, 105, 237, 115, 170, 70, 197, 157, 244, 36, 124, 191, 206,
            219, 162, 15, 9, 177, 222, 68, 154, 163, 31, 176, 22, 250, 159, 204, 115, 86, 133, 186,
            18, 37, 120, 182, 249, 106, 27, 67, 1, 61, 91, 55, 164, 203, 136, 24, 251, 59, 187, 49,
            166, 40, 44, 186, 234, 150, 200, 170, 189, 230, 49, 114, 35, 9, 252, 48, 229, 132, 241,
            183, 203, 235, 174, 130, 225, 58, 26, 151, 135, 239, 3,
        ];
        const IQ3_XXS_GOLDEN: [u32; 16] = [
            0x3ea98000, 0xc0691000, 0xc089b800, 0xc0691000, 0xbfd3e000, 0xc0145000, 0x40691000,
            0xbea98000, 0xc0145000, 0xc0145000, 0xc089b800, 0x4089b800, 0xc0691000, 0x3f7e4000,
            0xc0145000, 0xc0a43400,
        ];
        let y = dequantize_iq3_xxs(&IQ3_XXS_BLOCKS).unwrap();
        assert_eq!(y.len(), 1024);
        for i in 0..16 {
            assert_eq!(
                y[i].to_bits(),
                IQ3_XXS_GOLDEN[i],
                "iq3_xxs golden mismatch at element {i}"
            );
        }
    }

    #[test]
    fn golden_iq3_s_matches_c_harness() {
        const IQ3_S_BLOCKS: [u8; 440] = [
            56, 48, 98, 165, 120, 104, 223, 50, 50, 173, 101, 248, 14, 109, 113, 217, 115, 9, 230,
            135, 83, 51, 60, 126, 161, 156, 193, 219, 164, 133, 49, 222, 102, 83, 121, 32, 108,
            119, 190, 183, 212, 181, 168, 9, 133, 63, 192, 65, 114, 120, 223, 220, 126, 69, 247,
            11, 238, 229, 45, 222, 160, 197, 25, 9, 97, 66, 2, 45, 54, 234, 51, 31, 91, 32, 224,
            56, 176, 202, 167, 50, 111, 251, 60, 78, 229, 166, 89, 49, 76, 74, 86, 221, 117, 255,
            196, 62, 249, 89, 196, 14, 156, 49, 202, 98, 100, 133, 195, 146, 88, 89, 140, 58, 40,
            61, 142, 224, 89, 226, 88, 28, 249, 50, 150, 83, 3, 20, 245, 170, 248, 129, 99, 145,
            250, 81, 26, 73, 235, 188, 43, 64, 221, 152, 173, 127, 245, 182, 77, 253, 167, 166,
            240, 227, 32, 143, 47, 170, 142, 119, 34, 112, 13, 224, 3, 44, 88, 185, 166, 113, 119,
            191, 154, 34, 6, 127, 25, 48, 144, 206, 40, 163, 3, 225, 15, 206, 166, 220, 245, 22,
            127, 98, 1, 93, 49, 133, 174, 172, 202, 22, 52, 105, 119, 246, 9, 237, 138, 65, 193,
            109, 127, 62, 201, 166, 59, 217, 170, 247, 120, 240, 154, 44, 42, 61, 57, 116, 120,
            158, 202, 59, 21, 141, 53, 5, 10, 106, 247, 240, 15, 165, 80, 129, 160, 222, 251, 177,
            152, 130, 164, 96, 229, 223, 100, 144, 218, 124, 240, 95, 79, 39, 63, 48, 25, 154, 141,
            137, 188, 198, 143, 114, 126, 98, 137, 142, 30, 64, 210, 246, 62, 162, 235, 76, 169,
            125, 140, 215, 30, 243, 157, 179, 249, 224, 71, 206, 56, 94, 155, 106, 158, 119, 38,
            13, 247, 151, 193, 141, 51, 201, 121, 87, 87, 250, 60, 189, 159, 148, 55, 58, 21, 239,
            95, 174, 65, 162, 231, 49, 208, 50, 77, 50, 40, 235, 235, 50, 113, 5, 179, 11, 177, 87,
            207, 226, 73, 86, 51, 35, 246, 238, 36, 186, 255, 216, 101, 3, 5, 9, 77, 221, 196, 177,
            103, 81, 35, 149, 19, 98, 12, 168, 146, 115, 93, 244, 173, 229, 32, 241, 72, 67, 141,
            109, 83, 44, 177, 48, 66, 205, 192, 171, 169, 54, 105, 169, 180, 222, 88, 115, 235,
            161, 189, 60, 73, 51, 217, 5, 160, 132, 221, 115, 181, 55, 233, 52, 139, 4, 88, 86,
            188, 55, 237, 16, 134, 171, 183, 229, 154, 60, 85, 79, 51, 93, 159, 73, 42, 203, 114,
            151, 198, 198, 97, 93, 110, 212,
        ];
        const IQ3_S_GOLDEN: [u32; 16] = [
            0x4093a800, 0x41226c00, 0x413ff400, 0x3f6c4000, 0x40ceb800, 0xc093a800, 0xc093a800,
            0xc1226c00, 0x40313000, 0x40ceb800, 0x3f6c4000, 0xc0313000, 0xc093a800, 0xc093a800,
            0x415d7c00, 0x3f6c4000,
        ];
        let y = dequantize_iq3_s(&IQ3_S_BLOCKS).unwrap();
        assert_eq!(y.len(), 1024);
        for i in 0..16 {
            assert_eq!(
                y[i].to_bits(),
                IQ3_S_GOLDEN[i],
                "iq3_s golden mismatch at element {i}"
            );
        }
    }

    #[test]
    fn golden_iq4_nl_matches_c_harness() {
        const IQ4_NL_BLOCKS: [u8; 144] = [
            129, 60, 61, 248, 189, 49, 23, 254, 144, 242, 159, 66, 145, 132, 252, 101, 40, 104,
            144, 59, 202, 149, 211, 22, 65, 135, 139, 197, 175, 8, 152, 210, 31, 177, 100, 35, 226,
            59, 74, 236, 1, 210, 158, 172, 105, 71, 180, 240, 9, 58, 55, 86, 38, 40, 83, 63, 150,
            75, 203, 27, 179, 63, 211, 182, 179, 134, 167, 235, 64, 134, 245, 63, 217, 51, 205,
            187, 224, 255, 5, 226, 69, 224, 227, 193, 70, 207, 253, 176, 162, 32, 151, 48, 214,
            186, 90, 18, 164, 249, 230, 225, 126, 43, 69, 249, 141, 35, 224, 31, 116, 49, 170, 254,
            187, 232, 164, 206, 44, 124, 23, 46, 244, 238, 96, 9, 82, 242, 52, 53, 163, 238, 60,
            238, 42, 246, 183, 160, 18, 180, 110, 0, 27, 82, 34, 43,
        ];
        const IQ4_NL_GOLDEN: [u32; 16] = [
            0x429b6280, 0x3f902000, 0x429b6280, 0xc2ea3400, 0xc1342800, 0x42c86c80, 0xc30effc0,
            0xc2bae980, 0x42fe7880, 0xc2bae980, 0xc2ea3400, 0xc25cb100, 0x426eb500, 0xc21da300,
            0x3f902000, 0x3f902000,
        ];
        let y = dequantize_iq4_nl(&IQ4_NL_BLOCKS).unwrap();
        assert_eq!(y.len(), 256);
        for i in 0..16 {
            assert_eq!(
                y[i].to_bits(),
                IQ4_NL_GOLDEN[i],
                "iq4_nl golden mismatch at element {i}"
            );
        }
    }

    #[test]
    fn golden_iq4_xs_matches_c_harness() {
        const IQ4_XS_BLOCKS: [u8; 544] = [
            102, 61, 238, 103, 228, 0, 132, 23, 174, 152, 24, 85, 34, 101, 246, 25, 5, 225, 167,
            170, 215, 122, 23, 136, 1, 45, 168, 149, 254, 191, 169, 47, 48, 36, 234, 129, 187, 33,
            77, 104, 190, 68, 142, 11, 70, 86, 239, 208, 228, 139, 151, 53, 19, 13, 69, 24, 108,
            253, 112, 195, 109, 154, 41, 140, 220, 217, 99, 28, 129, 199, 54, 212, 179, 75, 7, 187,
            133, 82, 89, 169, 240, 64, 175, 50, 107, 252, 206, 54, 118, 61, 111, 66, 64, 129, 78,
            50, 133, 10, 36, 90, 18, 117, 251, 2, 123, 252, 111, 29, 26, 131, 89, 247, 150, 202,
            226, 227, 10, 242, 169, 172, 69, 141, 75, 145, 111, 72, 166, 240, 51, 119, 4, 182, 175,
            47, 146, 21, 237, 53, 141, 23, 251, 67, 109, 24, 64, 30, 104, 211, 251, 32, 58, 41,
            105, 198, 177, 50, 64, 248, 120, 172, 53, 106, 208, 17, 24, 23, 34, 179, 104, 35, 194,
            135, 202, 209, 238, 149, 110, 202, 28, 116, 131, 30, 191, 144, 119, 175, 173, 171, 120,
            122, 134, 227, 233, 221, 99, 53, 134, 171, 123, 108, 249, 230, 234, 71, 93, 20, 114,
            93, 94, 128, 27, 11, 108, 213, 151, 236, 92, 202, 131, 9, 38, 149, 231, 11, 179, 125,
            3, 48, 78, 240, 181, 147, 226, 229, 149, 2, 19, 227, 135, 149, 8, 226, 36, 1, 63, 27,
            161, 61, 85, 9, 31, 160, 125, 109, 186, 126, 62, 1, 202, 177, 1, 197, 127, 186, 3, 117,
            181, 52, 57, 232, 232, 118, 252, 48, 145, 100, 215, 4, 67, 36, 143, 245, 184, 123, 184,
            218, 179, 232, 197, 67, 21, 174, 112, 137, 239, 147, 188, 89, 95, 108, 122, 250, 173,
            183, 110, 130, 91, 104, 9, 104, 35, 114, 195, 172, 46, 159, 91, 193, 112, 206, 81, 40,
            178, 191, 104, 151, 174, 119, 41, 199, 125, 252, 36, 150, 158, 70, 187, 22, 125, 152,
            23, 56, 102, 141, 248, 250, 68, 222, 5, 39, 123, 50, 73, 155, 233, 39, 185, 39, 3, 61,
            158, 124, 32, 129, 79, 62, 39, 26, 162, 142, 138, 44, 103, 68, 163, 238, 208, 255, 225,
            3, 239, 214, 245, 173, 104, 249, 53, 177, 136, 79, 207, 136, 53, 137, 30, 182, 87, 124,
            175, 143, 109, 211, 42, 166, 80, 147, 75, 222, 51, 58, 107, 140, 68, 20, 36, 200, 141,
            159, 79, 162, 203, 82, 120, 58, 31, 218, 99, 41, 165, 102, 210, 26, 175, 39, 24, 181,
            190, 188, 159, 184, 195, 94, 130, 222, 245, 248, 141, 66, 130, 26, 245, 124, 146, 83,
            185, 186, 184, 232, 226, 53, 188, 174, 66, 61, 73, 249, 55, 249, 164, 3, 197, 41, 234,
            126, 96, 51, 211, 172, 164, 18, 28, 16, 176, 82, 253, 91, 10, 24, 201, 111, 98, 136,
            161, 154, 19, 100, 202, 253, 168, 90, 46, 141, 114, 114, 222, 34, 150, 253, 93, 194,
            54, 229, 247, 164, 3, 76, 250, 31, 167, 70, 81, 117, 63, 215, 125, 23, 194, 79, 62,
            246, 43, 6, 242, 142, 8, 138, 142, 108, 217, 21, 87, 94, 157, 2,
        ];
        const IQ4_XS_GOLDEN: [u32; 16] = [
            0x43f03b00, 0x40acc000, 0x40acc000, 0xc33cf200, 0xc3e00900, 0xc33cf200, 0xc2ed8800,
            0x428c5c00, 0xc33cf200, 0xc40c5c00, 0xc257f000, 0x4306f600, 0xc257f000, 0x4306f600,
            0xc257f000, 0x40acc000,
        ];
        let y = dequantize_iq4_xs(&IQ4_XS_BLOCKS).unwrap();
        assert_eq!(y.len(), 1024);
        for i in 0..16 {
            assert_eq!(
                y[i].to_bits(),
                IQ4_XS_GOLDEN[i],
                "iq4_xs golden mismatch at element {i}"
            );
        }
    }
}
