//! Three-tier MoE expert memory management for PESTI.
//!
//! Designed to enable running Mixture-of-Experts models on hardware where
//! total expert weights exceed VRAM, using a three-tier memory hierarchy.
//!
//! STATUS: standalone crate — no production caller integrates expert streaming
//! yet (pesti-runner's MoE FFN materializes all experts). Groundwork, not a
//! shipped capability.
//!
//! 1. **VRAM**: Adaptive cache of top-frequency routed experts
//! 2. **RAM**: Pinned arena holding remaining experts (CPU computes misses)
//! 3. **SSD**: Model file itself (mmap'd, OS page cache handles eviction)
//!
//! Key components:
//! - [`ExpertCache`]: Main coordinator for tiered expert memory
//! - [`ExpertSource`]: Trait for computing expert outputs from any tier
//! - [`RoutingHeatMap`]: Adaptive VRAM caching based on routing frequencies
//! - [`DoorbellProtocol`]: CPU/GPU overlap coordination for zero-sync computation
//!
//! Design principles:
//! - Mostly safe Rust: [`pinned`] contains isolated `unsafe` blocks for
//!   raw-pointer slice views over the pinned arena; the workspace
//!   `unsafe_code = "forbid"` lint is declared but not inherited by this crate
//! - Build on existing PESTI patterns (`memmap2`, `half`, `tracing`)
//! - CPU-first: all abstractions work without CUDA; GPU integration is feature-gated

pub mod cache;
pub mod doorbell;
pub mod heat_map;
pub mod pinned;
pub mod source;

// Re-export key types at crate root for convenience.
pub use cache::{ExpertCache, ExpertCacheConfig};
pub use doorbell::{DoorbellProtocol, DoorbellState};
pub use heat_map::{RoutingHeatMap, HeatUpdateStrategy};
pub use pinned::{PinnedArena, PinnedBuffer};
pub use source::{ExpertResult, ExpertSource, PrefetchHandle};
