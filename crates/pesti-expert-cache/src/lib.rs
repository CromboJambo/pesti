//! Three-tier MoE expert memory management for PESTI.
//!
//! Enables running Mixture-of-Experts models on hardware where total expert
//! weights exceed VRAM, using a three-tier memory hierarchy:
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
//! - No `unsafe` code (workspace lint `unsafe_code = "forbid"`)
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
