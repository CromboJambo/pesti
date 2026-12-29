//! Property-based session invariants for `WeightSpaceSession`.
//!
//! Each property holds over randomly generated models and random operation
//! sequences (proptest). The load-bearing invariant throughout is **bit-exact
//! state**: every accepted operation's effect on tensor bytes must match an
//! independent shadow model exactly, and every rejected operation must leave
//! the session byte-identical to its prior state.
//!
//! Properties:
//!   1. index round-trip — multi-dim `read_value` agrees with the flat slice
//!      for random shapes and indices (row-major convention)
//!   2. failed batches are atomic — one bad edit rejects the whole batch,
//!      state unchanged, correct error variant
//!   3. snapshot/rollback is a LIFO stack — random op sequences (snapshot,
//!      rollback, edits, bulk writes) tracked by a shadow model; full unwind
//!      restores the initial model bit-exactly
//!   4. write_tensor rejections are atomic — identity rewrite is a no-op,
//!      length mismatch / non-finite / unknown tensor leave state unchanged
//!   5. stat laws — Min ≤ Mean ≤ Max, L2Norm ≥ 0 and consistent with an
//!      independent recomputation, NonZeroCount exact, constant-tensor mean
//!   6. save/reload is bit-exact — `save_edited_model` output reopens to
//!      byte-identical tensors with identical shapes

use std::collections::HashMap;

use proptest::prelude::*;

use pesti_safetensors::writer::{SafetensorTensor, SafetensorsWriter};
use pesti_weightspace::stats::{StatType, WeightStatOp};
use pesti_weightspace::{WeightEdit, WeightSpaceError, WeightSpaceSession};

// ── helpers ────────────────────────────────────────────────────────────────

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// Bit-exact view of every tensor in the session.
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

fn build_model(path: &std::path::Path, specs: &[TensorSpec]) {
    let mut writer = SafetensorsWriter::new();
    for spec in specs {
        writer.add_tensor(SafetensorTensor {
            name: spec.name.clone(),
            dtype: "F32".to_string(),
            shape: spec.shape.clone(),
            data: spec.bytes(),
        });
    }
    writer.write(path).expect("write synthetic model");
}

fn open_session(path: &std::path::Path) -> WeightSpaceSession {
    WeightSpaceSession::open_safetensors(path).expect("open safetensors session")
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

/// Row-major flat index of a multi-dim position. Inverse of `decompose`.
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
        1_000_000.0f32..1_000_001.0f32, // exercise magnitude variety
        any::<f32>().prop_filter("finite", |v| v.is_finite()),
    ]
}

const NAMES: [&str; 3] = ["t0.weight", "t1.weight", "t2.weight"];

/// One tensor spec: 1–3 dims, each 1..=5, random finite data.
fn tensor_spec(i: usize) -> impl Strategy<Value = TensorSpec> {
    (
        1usize..=3,
        prop::collection::vec(1usize..=5, 3),
        prop::collection::vec(weight_value(), 125),
    )
        .prop_map(move |(ndims, dims, mut vals)| {
            let shape: Vec<usize> = dims.into_iter().take(ndims).collect();
            let n: usize = shape.iter().product();
            vals.truncate(n);
            while vals.len() < n {
                vals.push(1.0);
            }
            TensorSpec {
                name: NAMES[i].to_string(),
                shape,
                data: vals,
            }
        })
}

fn model_strategy() -> impl Strategy<Value = Vec<TensorSpec>> {
    (
        tensor_spec(0),
        prop::option::of(tensor_spec(1)),
        prop::option::of(tensor_spec(2)),
    )
        .prop_map(|(a, b, c)| {
            let mut v = vec![a];
            v.extend(b);
            v.extend(c);
            v
        })
}

// ── 1. index round-trip ────────────────────────────────────────────────────

proptest! {
    #![proptest_config(ProptestConfig::with_cases(128))]
    /// `read_value` with the row-major decomposition of a flat index returns
    /// exactly the element at that flat position, for random shapes/values.
    #[test]
    fn prop_index_roundtrip(
        spec in tensor_spec(0),
        flats in prop::collection::vec(any::<usize>(), 1..=8),
    ) {
        let dir = tempfile::tempdir().unwrap();
        let model = dir.path().join("model.safetensors");
        build_model(&model, &[spec.clone()]);
        let session = open_session(&model);

        let n = spec.count();
        for flat in flats {
            let flat = flat % n;
            let idx = decompose(flat, &spec.shape);
            prop_assert_eq!(flat_of(&idx, &spec.shape), flat, "decompose∘flat_of");
            prop_assert_eq!(
                session.read_value(&spec.name, &idx).unwrap(),
                spec.data[flat],
                "shape {:?} flat {} -> idx {:?}",
                spec.shape, flat, idx
            );
        }
    }
}

// ── 2. failed batches are atomic ───────────────────────────────────────────

#[derive(Debug, Clone, Copy)]
enum FaultKind {
    MissingTensor,
    OutOfBounds,
    WrongRank,
    NonFinite,
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(128))]
    /// A batch containing exactly one faulty edit is rejected as a whole,
    /// with the matching error variant, and the session stays byte-identical.
    #[test]
    fn prop_failed_batch_is_atomic(
        specs in model_strategy(),
        fault_kind in prop::sample::select(vec![
            FaultKind::MissingTensor, FaultKind::OutOfBounds,
            FaultKind::WrongRank, FaultKind::NonFinite,
        ]),
        bad_val in prop::sample::select(vec![f32::NAN, f32::INFINITY, f32::NEG_INFINITY]),
        extra in prop::collection::vec((0usize..3, any::<u32>(), weight_value()), 0..=3),
    ) {
        let dir = tempfile::tempdir().unwrap();
        let model = dir.path().join("model.safetensors");
        build_model(&model, &specs);
        let mut session = open_session(&model);
        let baseline = session_bytes(&session);

        // Valid edits first — they must NOT be applied when the batch fails.
        let mut batch: Vec<WeightEdit> = extra.into_iter().filter_map(|(t, flat, v)| {
            if t >= specs.len() { return None; }
            let spec = &specs[t];
            Some(WeightEdit {
                param: spec.name.clone(),
                index: decompose((flat as usize) % spec.count(), &spec.shape),
                value: v,
            })
        }).collect();

        // The faulty edit, constructed against a tensor that exists (except
        // MissingTensor, which must keep its bogus name).
        let ti = batch.len() % specs.len();
        let spec = &specs[ti];
        let bad_edit = match fault_kind {
            FaultKind::MissingTensor => WeightEdit {
                param: "no.such.tensor".to_string(),
                index: vec![0],
                value: 1.0,
            },
            FaultKind::OutOfBounds => {
                let mut idx = decompose(spec.count() - 1, &spec.shape);
                let last = idx.len() - 1;
                idx[last] += 1; // one past the end of the last dim
                WeightEdit { param: spec.name.clone(), index: idx, value: 1.0 }
            }
            FaultKind::WrongRank => WeightEdit {
                param: spec.name.clone(),
                index: vec![0; spec.shape.len() + 1], // rank mismatch
                value: 1.0,
            },
            FaultKind::NonFinite => WeightEdit {
                param: spec.name.clone(),
                index: decompose(0, &spec.shape),
                value: bad_val,
            },
        };
        batch.push(bad_edit);

        let err = session.apply_edits(batch).expect_err("faulty batch must fail");
        match fault_kind {
            FaultKind::MissingTensor => {
                prop_assert!(matches!(err, WeightSpaceError::TensorNotFound(_)), "got {err:?}")
            }
            FaultKind::OutOfBounds | FaultKind::WrongRank => {
                prop_assert!(matches!(err, WeightSpaceError::IndexOutOfBounds { .. }), "got {err:?}")
            }
            FaultKind::NonFinite => {
                prop_assert!(matches!(err, WeightSpaceError::InvalidEdit { .. }), "got {err:?}")
            }
        }
        prop_assert_eq!(&session_bytes(&session), &baseline, "failed batch must not mutate state");
    }
}

// ── 3. snapshot/rollback LIFO shadow model ────────────────────────────────

/// Ops carry raw coordinates; they are resolved against the concrete model
/// inside the test body (keeps the strategy independent of tensor shapes).
#[derive(Debug, Clone)]
enum Op {
    Snapshot,
    Rollback,
    Edits(Vec<(usize, u32, f32)>), // (tensor idx, flat index, value)
    Write(usize, Vec<f32>),        // (tensor idx, full replacement data pool)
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
    #![proptest_config(ProptestConfig::with_cases(96))]
    /// Random snapshot/rollback/edit/write sequences tracked against a shadow
    /// model: after every op the session is byte-identical to the shadow,
    /// `snapshot_count` matches stack depth, rollback on empty fails with
    /// `NoSnapshot` and changes nothing, and unwinding everything restores
    /// the initial model bit-exactly.
    #[test]
    fn prop_snapshot_lifo_shadow(
        specs in model_strategy(),
        ops in prop::collection::vec(op_strategy(), 1..=10),
    ) {
        let dir = tempfile::tempdir().unwrap();
        let model = dir.path().join("model.safetensors");
        build_model(&model, &specs);
        let mut session = open_session(&model);

        // Shadow state: expected bytes per tensor + snapshot stack.
        let initial: HashMap<String, Vec<u8>> = specs.iter()
            .map(|s| (s.name.clone(), s.bytes())).collect();
        let mut expected = initial.clone();
        let mut stack: Vec<HashMap<String, Vec<u8>>> = Vec::new();

        // Rollback on a fresh session (empty stack) fails cleanly.
        let err = session.rollback().expect_err("empty stack");
        prop_assert!(matches!(err, WeightSpaceError::NoSnapshot), "got {err:?}");
        prop_assert_eq!(&session_bytes(&session), &initial);

        // Baseline snapshot before any op: full unwind must restore `initial`.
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
                        let err = session.rollback().expect_err("empty stack");
                        prop_assert!(matches!(err, WeightSpaceError::NoSnapshot), "got {err:?}");
                        // failed rollback changes nothing
                        prop_assert_eq!(&session_bytes(&session), &expected);
                        continue;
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

        // Unwind all remaining snapshots. Each rollback restores its capture;
        // the final one restores the BOTTOM-MOST surviving capture — which is
        // `initial` only while the baseline snapshot is still on the stack
        // (ops may have popped it earlier). The shadow stack mirrors the
        // session's exactly, so `stack[0]` is that bottom capture.
        if session.snapshot_count() > 0 {
            let target = stack[0].clone();
            while session.snapshot_count() > 0 {
                session.rollback().expect("rollback");
            }
            prop_assert_eq!(&session_bytes(&session), &target, "full unwind to bottom capture");
        }
    }
}

// ── 4. write_tensor rejections are atomic ──────────────────────────────────

proptest! {
    #![proptest_config(ProptestConfig::with_cases(128))]
    /// Rewriting a tensor with its own current data is bit-exact; rejected
    /// writes (length mismatch, non-finite, unknown tensor) leave state
    /// byte-identical.
    #[test]
    fn prop_write_tensor_atomicity(
        specs in model_strategy(),
        bad_val in prop::sample::select(vec![f32::NAN, f32::INFINITY, f32::NEG_INFINITY]),
    ) {
        let dir = tempfile::tempdir().unwrap();
        let model = dir.path().join("model.safetensors");
        build_model(&model, &specs);
        let mut session = open_session(&model);
        let baseline = session_bytes(&session);

        // Identity rewrite: bit-exact no-op for every tensor.
        for spec in &specs {
            let current = session.read_tensor(&spec.name).unwrap().to_vec();
            session.write_tensor(&spec.name, &current).expect("identity write");
            prop_assert_eq!(&session_bytes(&session), &baseline, "identity rewrite of {}", spec.name);
        }

        let target = &specs[0];

        // Length mismatch (one element too many): rejected, unchanged.
        let mut long = target.data.clone();
        long.push(1.0);
        let err = session.write_tensor(&target.name, &long).expect_err("length mismatch");
        prop_assert!(matches!(err, WeightSpaceError::InvalidEdit { .. }), "got {err:?}");
        prop_assert_eq!(&session_bytes(&session), &baseline);

        // Non-finite value: rejected, unchanged.
        let mut poisoned = target.data.clone();
        poisoned[0] = bad_val;
        let err = session.write_tensor(&target.name, &poisoned).expect_err("non-finite");
        prop_assert!(matches!(err, WeightSpaceError::InvalidEdit { .. }), "got {err:?}");
        prop_assert_eq!(&session_bytes(&session), &baseline);

        // Unknown tensor: rejected, unchanged.
        let err = session.write_tensor("no.such.tensor", &[1.0; 4]).expect_err("unknown");
        prop_assert!(matches!(err, WeightSpaceError::TensorNotFound(_)), "got {err:?}");
        prop_assert_eq!(&session_bytes(&session), &baseline);
    }
}

// ── 5. stat laws ───────────────────────────────────────────────────────────

proptest! {
    #![proptest_config(ProptestConfig::with_cases(128))]
    /// Statistical invariants over random tensors: ordering, non-negativity,
    /// consistency with independent recomputation, exact nonzero count, and
    /// the constant-tensor mean law.
    #[test]
    fn prop_stat_laws(spec in tensor_spec(0)) {
        let dir = tempfile::tempdir().unwrap();
        let model = dir.path().join("model.safetensors");
        build_model(&model, &[spec.clone()]);
        let session = open_session(&model);

        let mean = stat(&session, &spec.name, StatType::Mean);
        let min = stat(&session, &spec.name, StatType::Min);
        let max = stat(&session, &spec.name, StatType::Max);
        let l2 = stat(&session, &spec.name, StatType::L2Norm);
        let nz = stat(&session, &spec.name, StatType::NonZeroCount);

        // Min ≤ Mean ≤ Max (f64 accumulation; tiny tolerance for rounding).
        let tol = 1e-9 * (max.max(min.abs()) + 1.0);
        prop_assert!(min <= mean + tol, "min {min} > mean {mean}");
        prop_assert!(mean <= max + tol, "mean {mean} > max {max}");

        // L2Norm ≥ 0 and matches independent f64 recomputation.
        let sq: f64 = spec.data.iter().map(|&v| (v as f64) * (v as f64)).sum();
        prop_assert!(l2 >= 0.0);
        prop_assert!((l2 - sq.sqrt()).abs() <= 1e-9 * (sq.sqrt() + 1.0));

        // NonZeroCount exact against the source data (-0.0 counts as zero,
        // matching IEEE equality).
        let expect_nz = spec.data.iter().filter(|&&v| v != 0.0).count();
        prop_assert_eq!(nz as usize, expect_nz);

        // Constant tensor: session Mean equals the constant within f64 rounding.
        let c = spec.data[0];
        let const_spec = TensorSpec {
            name: "const.weight".into(),
            shape: vec![spec.count()],
            data: vec![c; spec.count()],
        };
        let cmodel = dir.path().join("const.safetensors");
        build_model(&cmodel, &[const_spec]);
        let csession = open_session(&cmodel);
        let cmean = stat(&csession, "const.weight", StatType::Mean);
        prop_assert!(
            (cmean - c as f64).abs() <= 1e-9 * (c as f64).abs() + 1e-12,
            "constant mean {cmean} != {c}"
        );
    }
}

// ── 6. save/reload bit-exactness ───────────────────────────────────────────

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]
    /// After arbitrary valid edits, `save_edited_model` output reopens to
    /// byte-identical tensors with identical shapes.
    #[test]
    fn prop_save_reload_bitexact(
        specs in model_strategy(),
        edits in prop::collection::vec((0usize..3, any::<u32>(), weight_value()), 1..=6),
    ) {
        let dir = tempfile::tempdir().unwrap();
        let model = dir.path().join("model.safetensors");
        build_model(&model, &specs);
        let mut session = open_session(&model);

        // Apply a random but valid edit set.
        let batch: Vec<WeightEdit> = edits.into_iter().filter_map(|(t, flat, v)| {
            if t >= specs.len() { return None; }
            let spec = &specs[t];
            Some(WeightEdit {
                param: spec.name.clone(),
                index: decompose((flat as usize) % spec.count(), &spec.shape),
                value: v,
            })
        }).collect();
        session.apply_edits(batch).expect("valid edits apply");

        // Save and reopen.
        let out = dir.path().join("edited.safetensors");
        session.save_edited_model(&out).expect("save");
        let reloaded = open_session(&out);

        prop_assert_eq!(reloaded.weights().tensor_count(), specs.len());
        for spec in &specs {
            prop_assert_eq!(reloaded.tensor_shape(&spec.name).unwrap(), spec.shape.clone());
            let before = session.read_tensor(&spec.name).unwrap().to_vec();
            let after = reloaded.read_tensor(&spec.name).unwrap().to_vec();
            prop_assert_eq!(f32_bytes(&before), f32_bytes(&after), "reload of {}", spec.name);
        }
    }
}
