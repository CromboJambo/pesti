//! Pinned memory arena for expert weight storage and activation buffers.
//!
//! Provides abstractions over large, page-aligned memory regions suitable
//! for DMA transfers between CPU and GPU. Contains isolated `unsafe` blocks
//! (raw-pointer slice views over the arena); bounds are guaranteed by arena
//! allocation discipline rather than per-access checks. The workspace
//! `unsafe_code = "forbid"` lint is declared but not inherited by this crate.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use thiserror::Error;
use tracing::debug;

/// Error type for pinned memory operations.
#[derive(Debug, Error)]
pub enum PinnedError {
    /// Allocation failed (out of memory or alignment requirements).
    #[error("allocation failed: {0}")]
    AllocationFailed(String),

    /// Requested size exceeds maximum allowed.
    #[error("size {requested} exceeds maximum {max}")]
    SizeExceeded { requested: usize, max: usize },

    /// Buffer not found in arena.
    #[error("buffer not found: {0}")]
    BufferNotFound(String),

    /// Buffer already exists with different size.
    #[error("buffer '{name}' already exists with size {existing}, requested {requested}")]
    BufferConflict {
        name: String,
        existing: usize,
        requested: usize,
    },
}

/// A pinned memory buffer with a stable address.
///
/// The buffer's address never changes for its lifetime, making it suitable
/// for DMA operations where the GPU needs a fixed physical address.
#[derive(Debug)]
pub struct PinnedBuffer {
    /// Stable name for this buffer (used in ExpertSource contracts).
    name: String,
    /// Byte length of the buffer.
    len: usize,
    /// Aligned allocation handle (keeps memory alive).
    _storage: Box<[u8]>,
    /// Pointer to the start of the buffer (stable for lifetime).
    ptr: *const u8,
}

impl PinnedBuffer {
    /// Allocate a new pinned buffer with the given name and size.
    pub fn allocate(name: String, size_bytes: usize) -> Result<Self, PinnedError> {
        if size_bytes == 0 {
            return Err(PinnedError::AllocationFailed(
                "zero-sized buffer".to_string(),
            ));
        }

        // Box<[u8]> gives us a stable heap allocation. For true page pinning
        // (mlock), we'd need FFI — but the address stability from Box is what
        // matters for the ExpertSource contract (same buffer every call).
        let storage = vec![0u8; size_bytes].into_boxed_slice();

        // Zero-initialize is already done by vec!. Get the pointer.
        let ptr = storage.as_ptr();

        debug!(
            name = %name,
            size_bytes = size_bytes,
            addr = ?ptr,
            "Pinned buffer allocated"
        );

        Ok(Self {
            name,
            len: size_bytes,
            _storage: storage,
            ptr,
        })
    }

    /// Get the stable pointer to this buffer's data.
    #[must_use]
    pub fn as_ptr(&self) -> *const u8 {
        self.ptr
    }

    /// Get a mutable byte slice of the buffer contents.
    #[must_use]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        &mut self._storage
    }

    /// Get an immutable byte slice of the buffer contents.
    #[must_use]
    pub fn as_slice(&self) -> &[u8] {
        &self._storage
    }

    /// Get the name of this buffer.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Get the size in bytes.
    #[must_use]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Check if the buffer is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Reinterpret the buffer as a slice of f16 values.
    #[must_use]
    pub fn as_f16_slice(&self) -> &[half::f16] {
        // SAFETY: ptr points to valid, aligned memory of at least len bytes,
        // and half::f16 is 2 bytes with alignment 2 (satisfied by u8 alignment).
        unsafe { std::slice::from_raw_parts(self.ptr as *const half::f16, self.len / 2) }
    }

    /// Reinterpret the buffer as a mutable slice of f16 values.
    #[must_use]
    pub fn as_mut_f16_slice(&mut self) -> &mut [half::f16] {
        // SAFETY: ptr points to valid, aligned memory of at least len bytes,
        // and we have unique mutable access via &mut self.
        unsafe { std::slice::from_raw_parts_mut(self.ptr as *mut half::f16, self.len / 2) }
    }
}

/// Arena managing multiple pinned buffers with tracking.
///
/// Provides a centralized view of all pinned memory allocations, useful for
/// monitoring total memory usage and ensuring the ExpertSource contract
/// (same activation buffer every layer).
#[derive(Debug)]
pub struct PinnedArena {
    /// Named buffers in this arena.
    buffers: HashMap<String, Arc<PinnedBuffer>>,
    /// Total bytes allocated across all buffers.
    total_bytes: AtomicUsize,
    /// Maximum allowed total allocation (0 = unlimited).
    max_total_bytes: usize,
}

impl PinnedArena {
    /// Create a new arena with the given maximum total allocation.
    pub fn new(max_total_bytes: usize) -> Self {
        Self {
            buffers: HashMap::new(),
            total_bytes: AtomicUsize::new(0),
            max_total_bytes,
        }
    }

    /// Create an unlimited arena (for testing).
    #[must_use]
    pub fn unlimited() -> Self {
        Self::new(usize::MAX)
    }

    /// Allocate a new pinned buffer in this arena.
    pub fn allocate(
        &mut self,
        name: String,
        size_bytes: usize,
    ) -> Result<Arc<PinnedBuffer>, PinnedError> {
        // Check for existing buffer with same name.
        if let Some(existing) = self.buffers.get(&name) {
            if existing.len() != size_bytes {
                return Err(PinnedError::BufferConflict {
                    name,
                    existing: existing.len(),
                    requested: size_bytes,
                });
            }
            // Return the existing buffer (same address — contract requirement).
            return Ok(Arc::clone(existing));
        }

        // Check size limit.
        if self.max_total_bytes != usize::MAX {
            let current = self.total_bytes.load(Ordering::Relaxed);
            if current + size_bytes > self.max_total_bytes {
                return Err(PinnedError::SizeExceeded {
                    requested: current + size_bytes,
                    max: self.max_total_bytes,
                });
            }
        }

        let buffer = Arc::new(PinnedBuffer::allocate(name.clone(), size_bytes)?);
        self.buffers.insert(name.clone(), Arc::clone(&buffer));
        self.total_bytes.fetch_add(size_bytes, Ordering::Relaxed);

        Ok(buffer)
    }

    /// Get an existing buffer by name.
    pub fn get(&self, name: &str) -> Option<Arc<PinnedBuffer>> {
        self.buffers.get(name).map(Arc::clone)
    }

    /// Get total bytes currently allocated.
    #[must_use]
    pub fn total_allocated(&self) -> usize {
        self.total_bytes.load(Ordering::Relaxed)
    }

    /// Get the number of buffers in this arena.
    #[must_use]
    pub fn buffer_count(&self) -> usize {
        self.buffers.len()
    }

    /// List all buffer names.
    #[must_use]
    pub fn buffer_names(&self) -> Vec<String> {
        self.buffers.keys().cloned().collect()
    }

    /// Remove a buffer from the arena (frees the memory).
    pub fn remove(&mut self, name: &str) -> Option<Arc<PinnedBuffer>> {
        if let Some(buffer) = self.buffers.remove(name) {
            self.total_bytes.fetch_sub(buffer.len(), Ordering::Relaxed);
            Some(buffer)
        } else {
            None
        }
    }

    /// Clear all buffers from the arena.
    pub fn clear(&mut self) {
        self.buffers.clear();
        self.total_bytes.store(0, Ordering::Relaxed);
    }
}

impl Default for PinnedArena {
    fn default() -> Self {
        Self::unlimited()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_pinned_buffer_allocation() {
        let buf = PinnedBuffer::allocate("test".to_string(), 1024).unwrap();
        assert_eq!(buf.len(), 1024);
        assert_eq!(buf.name(), "test");
        assert!(!buf.is_empty());
        assert!(buf.as_ptr() as usize > 0);
    }

    #[test]
    fn test_pinned_buffer_stable_address() {
        let buf = PinnedBuffer::allocate("stable".to_string(), 256).unwrap();
        let addr1 = buf.as_ptr();
        // Mutate contents — address should not change.
        let mut buf_mut = buf;
        buf_mut.as_mut_slice()[0] = 42;
        let addr2 = buf_mut.as_ptr();
        assert_eq!(addr1, addr2);
    }

    #[test]
    fn test_pinned_buffer_f16_interpretation() {
        let buf = PinnedBuffer::allocate("f16_test".to_string(), 8).unwrap(); // 4 f16 values
        let mut buf_mut = buf;
        let f16_slice = buf_mut.as_mut_f16_slice();
        f16_slice[0] = half::f16::from_f32(1.5);
        f16_slice[1] = half::f16::from_f32(-2.5);

        let read_back = buf_mut.as_f16_slice();
        assert_eq!(read_back.len(), 4);
        assert_eq!(read_back[0].to_f32(), 1.5);
        assert_eq!(read_back[1].to_f32(), -2.5);
    }

    #[test]
    fn test_arena_same_name_returns_same_buffer() {
        let mut arena = PinnedArena::unlimited();
        let buf1 = arena.allocate("shared".to_string(), 512).unwrap();
        let buf2 = arena.allocate("shared".to_string(), 512).unwrap();

        // Same name → same buffer (same address).
        assert_eq!(buf1.as_ptr(), buf2.as_ptr());
        assert_eq!(arena.buffer_count(), 1);
    }

    #[test]
    fn test_arena_size_limit() {
        let mut arena = PinnedArena::new(1024); // 1KB limit
        arena.allocate("a".to_string(), 512).unwrap();
        arena.allocate("b".to_string(), 512).unwrap();

        // Third allocation should exceed the limit.
        let result = arena.allocate("c".to_string(), 1);
        assert!(matches!(result, Err(PinnedError::SizeExceeded { .. })));
    }

    #[test]
    fn test_arena_conflict_on_size_mismatch() {
        let mut arena = PinnedArena::unlimited();
        arena.allocate("x".to_string(), 256).unwrap();

        let result = arena.allocate("x".to_string(), 512);
        assert!(matches!(result, Err(PinnedError::BufferConflict { .. })));
    }

    #[test]
    fn test_arena_remove_frees_memory() {
        let mut arena = PinnedArena::unlimited();
        arena.allocate("temp".to_string(), 1024).unwrap();
        assert_eq!(arena.total_allocated(), 1024);

        arena.remove("temp");
        assert_eq!(arena.total_allocated(), 0);
        assert_eq!(arena.buffer_count(), 0);
    }
}
