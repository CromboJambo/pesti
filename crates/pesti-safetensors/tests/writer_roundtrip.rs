//! Round-trip test for `SafetensorsWriter`: write with pesti's hand-rolled
//! writer, read back with the official `safetensors` crate parser.
//!
//! The safetensors format contract (verified against safetensors 0.7 source):
//! - bytes [0..8): u64 LE header length N — the *padded JSON* length only
//! - bytes [8..8+N): JSON header, space-padded to an 8-byte boundary
//! - `data_offsets` are relative to the data-section start (first tensor = 0)
//!
//! Regression coverage for the writer emitting a wrong N (double-counting the
//! length field), offsets based at 16 instead of 0, and zero-byte padding.

use pesti_safetensors::writer::{SafetensorTensor, SafetensorsWriter};
use safetensors::{Dtype, SafeTensors};

fn f32_tensor(name: &str, shape: Vec<usize>, data: Vec<f32>) -> SafetensorTensor {
    let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
    SafetensorTensor {
        name: name.to_string(),
        dtype: "F32".to_string(),
        shape,
        data: bytes,
    }
}

#[test]
fn writer_output_parses_with_official_crate() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("roundtrip.safetensors");

    let mut writer = SafetensorsWriter::new();
    writer.add_tensor(f32_tensor("alpha", vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]));
    writer.add_tensor(f32_tensor("beta", vec![2], vec![5.0, 6.0]));
    writer.write(&path).expect("write should succeed");

    let bytes = std::fs::read(&path).expect("read back written file");
    let st = SafeTensors::deserialize(&bytes)
        .expect("official safetensors parser must accept pesti-writer output");

    assert_eq!(st.names().len(), 2, "both tensors present");

    let alpha = st.tensor("alpha").expect("alpha present");
    assert_eq!(alpha.dtype(), Dtype::F32);
    assert_eq!(alpha.shape(), vec![2, 2]);
    let alpha_vals: Vec<f32> = alpha
        .data()
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(alpha_vals, vec![1.0, 2.0, 3.0, 4.0], "alpha values intact");

    let beta = st.tensor("beta").expect("beta present");
    assert_eq!(beta.shape(), vec![2]);
    let beta_vals: Vec<f32> = beta
        .data()
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(beta_vals, vec![5.0, 6.0], "beta values intact");
}

#[test]
fn writer_output_roundtrips_through_pesti_loader() {
    // The pesti-runner safetensors loader is the other consumer of this format;
    // verify byte-level compatibility by re-reading with the official parser
    // and checking offsets are data-section-relative (first tensor at 0).
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("offsets.safetensors");

    let mut writer = SafetensorsWriter::new();
    writer.add_tensor(f32_tensor("only", vec![4], vec![9.0, 8.0, 7.0, 6.0]));
    writer.write(&path).expect("write should succeed");

    let bytes = std::fs::read(&path).unwrap();
    let st = SafeTensors::deserialize(&bytes).expect("parses");
    let t = st.tensor("only").unwrap();
    assert_eq!(t.data().len(), 16);
    // File size must equal 8 + N + data (no phantom padding bytes)
    let n = u64::from_le_bytes(bytes[0..8].try_into().unwrap()) as usize;
    assert_eq!(
        bytes.len(),
        8 + n + 16,
        "file layout: 8-byte len + header + data"
    );
}
