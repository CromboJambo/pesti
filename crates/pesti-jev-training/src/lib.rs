//! JEV training data selection via constraint propagation.
//!
//! Finds the minimal sufficient subset of training examples that captures
//! all behavioral constraints in the full dataset. Uses PESTI structural
//! embeddings to identify novel vs redundant constraint contributions.

pub mod metrics;
pub mod selection;

pub use selection::{SelectedSubset, SelectionConfig, TrainingExample, select_minimal_dataset};
