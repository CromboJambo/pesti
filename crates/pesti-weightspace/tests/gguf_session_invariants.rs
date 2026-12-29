//! Property-based invariants for the **GGUF backend path** of
//! `WeightSpaceSession` (`WeightSpaceSession::open`).
//!
//! The safetensors suite (`session_invariants.rs`) covers the session API over
//! a safetensors source. This file exercises the other half of the backend
//! enum: synthetic GGUF files built with `pesti_gguf::GgufWriter`, loaded via
//! `parse_gguf` → `dequantize_tensor` → `WeightBackend::Gguf`, then put
//! through the same bit-exact shadow-model discipline.
//!
//! Properties:
//!   1. load fidelity — F32 GGUF tensors come back byte-identical with
//!      matching shapes, count, and dtype label (dequant is identity for F32)
//!   2. f16 exactness — values exactly representable in IEEE half precision,
//!      stored as F16 dtype, read back bit-exactly through the session
//!   3. ops + save on a GGUF-origin session — random edit/snapshot/rollback/
//!      write sequences tracked by a shadow model (per-op bit-exact fidelity,
//!      full unwind to the bottom capture), stats stay law-abiding after the
//!      sequence, and `save_edited_model` output reopens as safetensors
//!      byte-identically
//!
//! File-layout contract exercised here: `GgufWriter` pads each tensor to its
//! alignment boundary (default 256 B) but does NOT rewrite caller-supplied
//! offsets, and the parser derives `data_section_start` from the KV set using
//! the `general.alignment` key (fallback 32). The builder therefore declares
//! `general.alignment` explicitly so writer and parser agree.

use std::collections::HashMap;

use proptest::prelude::*;

use pesti_gguf::GgufWriter;
use pesti_gguf::types::{GgufDtype, GgufKvPair, GgufKvValue, GgufTensorInfo, GgufValueType};
use pesti_weightspace::stats::{StatType, WeightStatOp};
use pesti_weightspace::{WeightEdit, WeightSpaceSession};

const ALIGNMENT: u64 = 256; // must match GgufWriter's default padding

// ── helpers ────────────────────────────────────────────────────────────────

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn session_bytes(session: &WeightSpaceSession) -> HashMap<String, Vec<u8>> {
    session
        .tensor_names()
        .into_iter()
        .map(|name| {
            let vals = session.read_tensor(&name).expect("read tensor");
            (name, f32_bytes(vals))
        })
        .collect()
}

fn stat(session: &WeightSpaceSession, name: &str, st: StatType) -> f64 {
    session
        .compute_stat(&WeightStatOp {
            param: name.to_string(),
            stat_type: st,
        })
        .unwrap_or_else(|e| panic!("stat {st:?} on {name}: {e:?}"))
        .value
}

#[derive(Debug, Clone)]
struct TensorSpec {
    name: String,
    shape: Vec<usize>,
    data: Vec<f32>,
}

impl TensorSpec {
    fn bytes(&self) -> Vec<u8> {
        f32_bytes(&self.data)
    }
    fn count(&self) -> usize {
        self.shape.iter().product()
    }
}

fn align_up(pos: u64, alignment: u64) -> u64 {
    if alignment == 0 {
        return pos;
    }
    let rem = pos % alignment;
    if rem == 0 { pos } else { pos + alignment - rem }
}

/// Encode tensor data per dtype. F32 is little-endian f32; F16 goes through
/// IEEE half precision (values are pre-rounded by the caller's strategy).
fn encode_tensor(spec: &TensorSpec, dtype: GgufDtype) -> Vec<u8> {
    match dtype {
        GgufDtype::F32 => spec.bytes(),
        GgufDtype::F16 => spec
            .data
            .iter()
            .flat_map(|&v| half::f16::from_f32(v).to_bits().to_le_bytes())
            .collect(),
        other => panic!("unsupported test dtype: {other:?}"),
    }
}

/// Build a synthetic GGUF with the given specs and dtype. Offsets are computed
/// to match `GgufWriter`'s layout: tensors written in insertion order, each
/// padded up to `ALIGNMENT`, offsets relative to the data-section start.
/// `general.alignment` is declared explicitly so the parser's
/// `data_section_start` matches the writer's padding.
fn build_gguf(path: &std::path::Path, specs: &[TensorSpec], dtype: GgufDtype) {
    let mut writer = GgufWriter::new();
    writer.add_kv(GgufKvPair {
        key: "general.architecture".to_string(),
        value_type: GgufValueType::String,
        value: GgufKvValue::String("llama".to_string()),
    });
    writer.add_kv(GgufKvPair {
        key: "general.alignment".to_string(),
        value_type: GgufValueType::Uint64,
        value: GgufKvValue::Uint64(ALIGNMENT),
    });

    let mut offset = 0u64;
    for spec in specs {
        writer.add_tensor(GgufTensorInfo {
            name: spec.name.clone(),
            shape: spec.shape.iter().map(|&d| d as u64).collect(),
            dtype: dtype.to_u32(),
            offset,
        });
        let data = encode_tensor(spec, dtype);
        let len = data.len();
        writer.add_tensor_data(&spec.name, data);
        offset = align_up(offset + len as u64, ALIGNMENT);
    }

    writer.write(path).expect("write synthetic GGUF");
}

fn open_gguf_session(path: &std::path::Path) -> WeightSpaceSession {
    WeightSpaceSession::open(path).expect("open GGUF session")
}

/// Row-major decomposition of a flat index against a shape.
fn decompose(flat: usize, shape: &[usize]) -> Vec<usize> {
    let mut idx = vec![0usize; shape.len()];
    let mut rem = flat;
    for (d, &dim) in shape.iter().enumerate().rev() {
        idx[d] = rem % dim;
        rem /= dim;
    }
    idx
}

fn flat_of(idx: &[usize], shape: &[usize]) -> usize {
    let mut flat = 0usize;
    let mut stride = 1usize;
    for d in (0..shape.len()).rev() {
        flat += idx[d] * stride;
        stride *= shape[d];
    }
    flat
}

// ── strategies ─────────────────────────────────────────────────────────────

/// Finite f32 values including exactly-representable edge cases. Never NaN/Inf.
fn weight_value() -> impl Strategy<Value = f32> {
    prop_oneof![
        Just(0.0f32),
        Just(-0.0f32),
        Just(1.0f32),
        Just(-1.0f32),
        Just(0.5f32),
        Just(-0.25f32),
        1_000.0f32..1_001.0f32,
        any::<f32>().prop_filter("finite", |v| v.is_finite()),
    ]
}

/// Values that survive an f32 → f16 → f32 round trip exactly: bounded to the
/// finite half-precision range and pre-rounded through `half::f16`.
fn f16_exact_value() -> impl Strategy<Value = f32> {
    any::<f32>()
        .prop_filter("finite and in f16 range", |v| {
            v.is_finite() && v.abs() <= 60_000.0
        })
        .prop_map(|v| half::f16::from_f32(v).to_f32())
}

const NAMES: [&str; 3] = ["t0.weight", "t1.weight", "t2.weight"];

fn tensor_spec_with(
    i: usize,
    vals: impl Strategy<Value = Vec<f32>> + 'static,
) -> impl Strategy<Value = TensorSpec> {
    (1usize..=3, prop::collection::vec(1usize..=5, 3), vals).prop_map(
        move |(ndims, dims, mut data)| {
            let shape: Vec<usize> = dims.into_iter().take(ndims).collect();
            let n: usize = shape.iter().product();
            data.truncate(n);
            while data.len() < n {
                data.push(1.0);
            }
            TensorSpec {
                name: NAMES[i].to_string(),
                shape,
                data,
            }
        },
    )
}

fn model_strategy_f32() -> impl Strategy<Value = Vec<TensorSpec>> {
    (
        tensor_spec_with(0, prop::collection::vec(weight_value(), 125)),
        prop::option::of(tensor_spec_with(
            1,
            prop::collection::vec(weight_value(), 125),
        )),
        prop::option::of(tensor_spec_with(
            2,
            prop::collection::vec(weight_value(), 125),
        )),
    )
        .prop_map(|(a, b, c)| {
            let mut v = vec![a];
            v.extend(b);
            v.extend(c);
            v
        })
}

// ── 1. GGUF load fidelity (F32) ────────────────────────────────────────────

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]
    /// A synthetic F32 GGUF opens through the GGUF backend path with
    /// byte-identical tensors, matching shapes/count, and "F32" dtype labels.
    #[test]
    fn prop_gguf_load_fidelity(specs in model_strategy_f32()) {
        let dir = tempfile::tempdir().unwrap();
        let model = dir.path().join("model.gguf");
        build_gguf(&model, &specs, GgufDtype::F32);

        let session = open_gguf_session(&model);

        prop_assert_eq!(session.weights().tensor_count(), specs.len());
        for spec in &specs {
            prop_assert_eq!(
                session.tensor_shape(&spec.name).unwrap(),
                spec.shape.clone(),
                "shape of {}", spec.name
            );
            let dt = session.weights().dtype(&spec.name);
            prop_assert_eq!(dt.as_deref(), Some("F32"), "dtype label of {}", spec.name);
            let got = session.read_tensor(&spec.name).expect("read");
            prop_assert_eq!(got.to_vec(), spec.data.clone(), "bytes of {}", spec.name);
        }
        prop_assert_eq!(&session_bytes(&session),
                         &specs.iter().map(|s| (s.name.clone(), s.bytes())).collect::<HashMap<_, _>>());
    }
}

// ── 2. f16 exactness through the GGUF path ────────────────────────────────

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]
    /// Values exactly representable in IEEE half precision, stored as F16
    /// dtype tensors, read back bit-exactly through the session (the
    /// `half_f32` dequantizer must be lossless on f16-representable inputs).
    #[test]
    fn prop_gguf_f16_exact(
        specs in (
            tensor_spec_with(0, prop::collection::vec(f16_exact_value(), 125)),
            prop::option::of(tensor_spec_with(1, prop::collection::vec(f16_exact_value(), 125))),
        ).prop_map(|(a, b)| { let mut v = vec![a]; v.extend(b); v }),
    ) {
        let dir = tempfile::tempdir().unwrap();
        let model = dir.path().join("model_f16.gguf");
        build_gguf(&model, &specs, GgufDtype::F16);

        let session = open_gguf_session(&model);

        prop_assert_eq!(session.weights().tensor_count(), specs.len());
        for spec in &specs {
            let dt = session.weights().dtype(&spec.name);
            prop_assert_eq!(dt.as_deref(), Some("F16"), "dtype label of {}", spec.name);
            let got = session.read_tensor(&spec.name).expect("read");
            // Bit-exact: the source values are f16-representable, so the
            // dequantized f32 bytes must equal the source f32 bytes exactly.
            prop_assert_eq!(f32_bytes(got), spec.bytes(), "f16 round trip of {}", spec.name);
        }
    }
}

// ── 3. ops + save on a GGUF-origin session ────────────────────────────────

#[derive(Debug, Clone)]
enum Op {
    Snapshot,
    Rollback,
    Edits(Vec<(usize, u32, f32)>),
    Write(usize, Vec<f32>),
}

fn op_strategy() -> impl Strategy<Value = Op> {
    prop_oneof![
        Just(Op::Snapshot),
        Just(Op::Rollback),
        (prop::collection::vec((0usize..3, any::<u32>(), weight_value()), 1..=4))
            .prop_map(Op::Edits),
        (0usize..3, prop::collection::vec(weight_value(), 125))
            .prop_map(|(t, vals)| Op::Write(t, vals)),
    ]
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(48))]
    /// Random op sequences on a GGUF-origin session: per-op bit-exact shadow
    /// fidelity, LIFO unwind to the bottom capture, stats laws still hold
    /// afterwards, and `save_edited_model` reopens as safetensors
    /// byte-identically.
    #[test]
    fn prop_gguf_ops_shadow_save(
        specs in model_strategy_f32(),
        ops in prop::collection::vec(op_strategy(), 1..=8),
    ) {
        let dir = tempfile::tempdir().unwrap();
        let model = dir.path().join("model.gguf");
        build_gguf(&model, &specs, GgufDtype::F32);
        let mut session = open_gguf_session(&model);

        let initial: HashMap<String, Vec<u8>> = specs.iter()
            .map(|s| (s.name.clone(), s.bytes())).collect();
        let mut expected = initial.clone();
        let mut stack: Vec<HashMap<String, Vec<u8>>> = Vec::new();

        // Baseline snapshot: full unwind must restore the pristine model.
        session.snapshot();
        stack.push(initial.clone());

        for op in &ops {
            match op {
                Op::Snapshot => {
                    session.snapshot();
                    stack.push(expected.clone());
                }
                Op::Rollback => {
                    if let Some(prev) = stack.pop() {
                        expected = prev;
                        session.rollback().expect("rollback");
                    } else {
                        continue; // baseline always present here
                    }
                }
                Op::Edits(edits) => {
                    let batch: Vec<WeightEdit> = edits.iter().filter_map(|(t, flat, v)| {
                        if *t >= specs.len() { return None; }
                        let spec = &specs[*t];
                        Some(WeightEdit {
                            param: spec.name.clone(),
                            index: decompose((*flat as usize) % spec.count(), &spec.shape),
                            value: *v,
                        })
                    }).collect();
                    session.apply_edits(batch).expect("valid edits apply");
                    for (t, flat, v) in edits {
                        if *t >= specs.len() { continue; }
                        let spec = &specs[*t];
                        let idx = decompose((*flat as usize) % spec.count(), &spec.shape);
                        let f = flat_of(&idx, &spec.shape);
                        expected.get_mut(&spec.name).unwrap()[f * 4..f * 4 + 4]
                            .copy_from_slice(&v.to_le_bytes());
                    }
                }
                Op::Write(t, pool) => {
                    if *t >= specs.len() { continue; }
                    let spec = &specs[*t];
                    let count = spec.count();
                    let mut vals = pool.clone();
                    vals.truncate(count);
                    while vals.len() < count {
                        vals.push(0.5);
                    }
                    session.write_tensor(&spec.name, &vals).expect("write");
                    expected.insert(spec.name.clone(), f32_bytes(&vals));
                }
            }
            prop_assert_eq!(&session_bytes(&session), &expected, "after {:?}", op);
            prop_assert_eq!(session.snapshot_count(), stack.len());
        }

        // LIFO unwind to the bottom capture (the baseline = pristine model).
        if session.snapshot_count() > 0 {
            let target = stack[0].clone();
            while session.snapshot_count() > 0 {
                session.rollback().expect("rollback");
            }
            prop_assert_eq!(&session_bytes(&session), &target, "full unwind");
            expected = target; // shadow follows the unwind
        }

        // Stats still obey their laws on the GGUF backend after all that.
        let mean = stat(&session, &specs[0].name, StatType::Mean);
        let min = stat(&session, &specs[0].name, StatType::Min);
        let max = stat(&session, &specs[0].name, StatType::Max);
        let tol = 1e-9 * (max.max(min.abs()) + 1.0);
        prop_assert!(min <= mean + tol && mean <= max + tol, "stat laws on GGUF session");

        // Save (always safetensors F32) and reopen bit-exactly.
        let out = dir.path().join("edited.safetensors");
        session.save_edited_model(&out).expect("save");
        let reloaded = WeightSpaceSession::open_safetensors(&out).expect("reopen");
        prop_assert_eq!(reloaded.weights().tensor_count(), specs.len());
        for spec in &specs {
            prop_assert_eq!(reloaded.tensor_shape(&spec.name).unwrap(), spec.shape.clone());
            let after = reloaded.read_tensor(&spec.name).unwrap().to_vec();
            prop_assert_eq!(f32_bytes(&after), expected.get(&spec.name).unwrap().clone(),
                           "reload of {}", spec.name);
        }
    }
}
