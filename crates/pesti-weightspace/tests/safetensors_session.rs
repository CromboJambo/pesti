//! Integration tests: `WeightSpaceSession` over HF-style safetensors.
//!
//! Builds a synthetic model with pesti's (fixed) writer, opens it through the
//! safetensors session constructors, exercises the edit / snapshot / rollback
//! loop, saves via `save_edited_model`, and verifies the output with the
//! official `safetensors` crate parser.

use pesti_safetensors::writer::{SafetensorTensor, SafetensorsWriter};
use pesti_state::PestiState;
use pesti_weightspace::{WeightEdit, WeightSpaceSession};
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

/// Synthetic two-tensor model: an editable 4x4 matrix plus a control tensor
/// (with exactly-representable and awkward values) that must survive untouched.
fn build_synthetic_model(path: &std::path::Path) {
    let mut writer = SafetensorsWriter::new();
    writer.add_tensor(f32_tensor(
        "block.0.weight",
        vec![4, 4],
        (1..=16).map(|v| v as f32).collect(),
    ));
    writer.add_tensor(f32_tensor(
        "control.weight",
        vec![2, 2],
        vec![7.5, -3.25, 0.0, 1024.0],
    ));
    writer
        .write(path)
        .expect("writer must produce a valid file");
}

fn read_f32(st: &SafeTensors, name: &str) -> Vec<f32> {
    st.tensor(name)
        .unwrap_or_else(|e| panic!("tensor {name} present: {e}"))
        .data()
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

#[test]
fn safetensors_session_edit_snapshot_save_roundtrip() {
    let dir = tempfile::tempdir().expect("tempdir");
    let model = dir.path().join("model.safetensors");
    build_synthetic_model(&model);

    // ── Open through the safetensors constructor ────────────────────────────
    let mut session = WeightSpaceSession::open_safetensors(&model).expect("open safetensors");
    assert_eq!(session.weights().format(), "safetensors");
    assert_eq!(session.weights().tensor_count(), 2);
    assert_eq!(
        session.tensor_shape("block.0.weight").unwrap(),
        vec![4, 4],
        "shape from safetensors metadata"
    );
    assert!(
        !session.is_tracked(),
        "untracked constructor registers nothing"
    );

    // ── Edit + read-back ────────────────────────────────────────────────────
    session
        .apply_edits(vec![WeightEdit {
            param: "block.0.weight".to_string(),
            index: vec![0, 0],
            value: 42.0,
        }])
        .expect("edit applies");
    assert_eq!(session.read_value("block.0.weight", &[0, 0]).unwrap(), 42.0);
    assert_eq!(
        session.read_value("block.0.weight", &[1, 1]).unwrap(),
        6.0,
        "untouched element keeps original value"
    );
    assert_eq!(
        session.read_value("control.weight", &[0, 1]).unwrap(),
        -3.25,
        "control tensor untouched by edit"
    );

    // ── Snapshot → further edit → rollback restores the snapshot point ─────
    session.snapshot();
    session
        .apply_edits(vec![WeightEdit {
            param: "block.0.weight".to_string(),
            index: vec![0, 0],
            value: 99.0,
        }])
        .expect("second edit applies");
    assert_eq!(session.read_value("block.0.weight", &[0, 0]).unwrap(), 99.0);
    session.rollback().expect("rollback");
    assert_eq!(
        session.read_value("block.0.weight", &[0, 0]).unwrap(),
        42.0,
        "rollback restores snapshot-point value"
    );

    // ── Save and verify with the official parser ────────────────────────────
    let out = dir.path().join("edited.safetensors");
    session.save_edited_model(&out).expect("save edited model");

    let bytes = std::fs::read(&out).expect("read saved file");
    let st = SafeTensors::deserialize(&bytes).expect("official parser accepts saved file");
    assert_eq!(st.names().len(), 2, "both tensors saved");

    let saved = read_f32(&st, "block.0.weight");
    let mut expected: Vec<f32> = (1..=16).map(|v| v as f32).collect();
    expected[0] = 42.0;
    assert_eq!(
        saved, expected,
        "edited matrix saved with the rolled-back value"
    );

    let control = read_f32(&st, "control.weight");
    assert_eq!(
        control,
        vec![7.5, -3.25, 0.0, 1024.0],
        "control bit-identical"
    );

    let t = st.tensor("block.0.weight").unwrap();
    assert_eq!(t.dtype(), Dtype::F32);
    assert_eq!(t.shape(), vec![4, 4]);
}

#[test]
fn write_tensor_bulk_replacement_and_dtype_report() {
    let dir = tempfile::tempdir().expect("tempdir");
    let model = dir.path().join("model.safetensors");
    build_synthetic_model(&model);

    let mut session = WeightSpaceSession::open_safetensors(&model).expect("open safetensors");

    // Source dtype is reported from file metadata (in-memory data is f32).
    assert_eq!(
        session.weights().dtype("block.0.weight").as_deref(),
        Some("F32")
    );

    // Bulk typed write-back replaces the whole tensor.
    let replacement: Vec<f32> = (0..16).map(|v| v as f32 * 0.5).collect();
    session
        .write_tensor("block.0.weight", &replacement)
        .expect("write_tensor");
    assert_eq!(session.read_value("block.0.weight", &[3, 3]).unwrap(), 7.5);

    // Length mismatch is rejected atomically — tensor unchanged.
    let err = session
        .write_tensor("block.0.weight", &[1.0; 8])
        .expect_err("length mismatch must fail");
    assert!(
        matches!(err, pesti_weightspace::WeightSpaceError::InvalidEdit { .. }),
        "got {err:?}"
    );
    assert_eq!(
        session.read_value("block.0.weight", &[3, 3]).unwrap(),
        7.5,
        "rejected write changed nothing"
    );

    // Non-finite values are rejected.
    let err = session
        .write_tensor("block.0.weight", &[f32::NAN; 16])
        .expect_err("NaN must fail");
    assert!(matches!(
        err,
        pesti_weightspace::WeightSpaceError::InvalidEdit { .. }
    ));

    // Control tensor untouched throughout.
    assert_eq!(
        session.read_value("control.weight", &[0, 1]).unwrap(),
        -3.25
    );
}

#[test]
fn tracked_safetensors_session_registers_model() {
    let dir = tempfile::tempdir().expect("tempdir");
    let model = dir.path().join("model.safetensors");
    build_synthetic_model(&model);

    // HF convention: architecture lives in a sibling config.json.
    std::fs::write(
        dir.path().join("config.json"),
        r#"{"architectures": ["SyntheticModel"], "model_type": "synthetic"}"#,
    )
    .expect("write config.json");

    let state = PestiState::open(dir.path().join("state.db")).expect("open state db");
    let session =
        WeightSpaceSession::open_tracked_safetensors(&model, state).expect("tracked open");

    assert!(session.is_tracked());
    assert!(session.session_id().is_some());

    // Model identity is SHA-256 of the full file bytes.
    let file_bytes = std::fs::read(&model).expect("read model");
    let expected_id = pesti_state::sha256_hex(&file_bytes);
    assert_eq!(session.model_id().unwrap(), expected_id);

    // Reopen the state db to verify registration (session consumed the handle).
    let state = PestiState::open(dir.path().join("state.db")).expect("reopen state db");
    let record = state
        .get_model(&expected_id)
        .expect("query state")
        .expect("model registered in state db");
    assert_eq!(record.architecture, "SyntheticModel");
    assert_eq!(record.quantization, "F32");
    assert_eq!(record.tensor_count, 2);
    assert_eq!(record.param_count, Some(20), "16 + 4 elements");
}
