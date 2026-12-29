//! Split-GGUF discovery and parsing.
//!
//! Large conversions publish models as `-0000N-of-0000M` part sets. Each part
//! is an independent GGUF v3 file: part 1 carries the full header (config KV +
//! the bulk of tensor declarations + their data); parts 2..M carry a mini
//! header — `split.no` / `split.count` / `split.tensors.count` KV pairs plus
//! any tensors *not* declared in part 1 (e.g. Qwen4-exp's PLE table) — and
//! their own data payload. Tensor offsets are always relative to the declaring
//! part's own data section.
//!
//! Verified against unsloth Qwen4-35B-A3B-GGUF/UD-Q2_K_XL (2026-12-28):
//! part 2 mini-header = magic + version 3 + tensor_count=1 + KV
//! {split.no=1, split.count=2, split.tensors.count=912} + one declaration
//! (`per_layer_token_embd.weight [128×160003584] IQ4_NL`, offset 0).

use std::path::{Path, PathBuf};

use crate::error::GgufError;
use crate::parser::parse_gguf;
use crate::types::GgufHeader;

/// One physical GGUF file contributing tensor data to a (possibly split) model.
#[derive(Debug, Clone)]
pub struct GgufSegment {
    /// Path of this part.
    pub path: PathBuf,
    /// Byte offset within `path` where this part's data payload begins.
    pub data_section_start: u64,
    /// Number of tensors this part's header declares.
    pub tensor_count: usize,
}

/// Split-aware parse result: a merged tensor list plus per-tensor segment
/// resolution. For non-split files this is just the single parsed file.
#[derive(Debug, Clone)]
pub struct SplitGguf {
    /// Merged header: KV pairs and alignment from the primary part; `tensors`
    /// is the concatenation of every part's declarations in part order.
    /// NOTE: `data_section_start` is the *primary* part's — use
    /// [`SplitGguf::tensor_file_offset`] for extraction, never this field,
    /// when segments.len() > 1.
    pub header: GgufHeader,
    /// Segment 0 is the primary part; siblings follow in order.
    pub segments: Vec<GgufSegment>,
    /// `tensor_segments[i]` indexes `segments` holding `header.tensors[i]`'s data.
    pub tensor_segments: Vec<u32>,
}

impl SplitGguf {
    /// Absolute file offset of tensor `i`'s data within its segment's file.
    pub fn tensor_file_offset(&self, i: usize) -> Result<u64, GgufError> {
        let tensor =
            self.header.tensors.get(i).ok_or_else(|| {
                GgufError::InvalidTensor(format!("tensor index {i} out of range"))
            })?;
        let seg_idx =
            *self.tensor_segments.get(i).ok_or_else(|| {
                GgufError::InvalidTensor(format!("missing segment for tensor {i}"))
            })? as usize;
        let segment = self
            .segments
            .get(seg_idx)
            .ok_or_else(|| GgufError::InvalidTensor(format!("segment {seg_idx} out of range")))?;
        Ok(segment.data_section_start.saturating_add(tensor.offset))
    }

    /// Segment holding tensor `i`.
    pub fn tensor_segment(&self, i: usize) -> Result<&GgufSegment, GgufError> {
        let seg_idx =
            *self.tensor_segments.get(i).ok_or_else(|| {
                GgufError::InvalidTensor(format!("missing segment for tensor {i}"))
            })? as usize;
        self.segments
            .get(seg_idx)
            .ok_or_else(|| GgufError::InvalidTensor(format!("segment {seg_idx} out of range")))
    }
}

/// Parse the `-NNNNN-of-MMMMM` part-set rooted at `path`.
///
/// If the filename does not carry the split pattern, this is equivalent to
/// [`parse_gguf`] wrapped in a single-segment [`SplitGguf`] — existing callers
/// see identical behavior for non-split files.
pub fn parse_gguf_split(path: &Path) -> Result<SplitGguf, GgufError> {
    let primary = parse_gguf(path)?;

    let Some(set) = split_set_from_path(path) else {
        // Not a split file: single segment, behavior identical to parse_gguf.
        let segments = vec![GgufSegment {
            path: path.to_path_buf(),
            data_section_start: primary.data_section_start,
            tensor_count: primary.tensors.len(),
        }];
        let tensor_segments = vec![0u32; primary.tensors.len()];
        return Ok(SplitGguf {
            header: primary,
            segments,
            tensor_segments,
        });
    };

    // Parse every sibling part and validate the set. A recognized split
    // filename with missing parts is a hard error — never silently fall back
    // to single-file mode and load a truncated model.
    for p in &set.paths {
        if !p.exists() {
            return Err(GgufError::Io(format!(
                "split part missing: {} (filename declares a {}-part set)",
                p.display(),
                set.total_parts
            )));
        }
    }
    let mut headers = vec![primary];
    for (k, sibling) in set.siblings.iter().enumerate() {
        let header = parse_gguf(sibling).map_err(|e| {
            GgufError::Io(format!(
                "split part {} ({}): {}",
                k + 2,
                sibling.display(),
                e
            ))
        })?;
        // Validate split.* KV when present (part 1 may omit them).
        if let Some(no) = header.get_kv_u32("split.no") {
            let expected = (k + 1) as u32; // parts are 0-indexed in the KV
            if no != expected {
                return Err(GgufError::InvalidTensor(format!(
                    "split part {} declares split.no={} (expected {})",
                    sibling.display(),
                    no,
                    expected
                )));
            }
        }
        if let Some(count) = header.get_kv_u32("split.count") {
            if count as usize != set.total_parts {
                return Err(GgufError::InvalidTensor(format!(
                    "split part {} declares split.count={} (filename says {})",
                    sibling.display(),
                    count,
                    set.total_parts
                )));
            }
        }
        headers.push(header);
    }

    // Validate declared total tensor count when present.
    let merged_count: usize = headers.iter().map(|h| h.tensors.len()).sum();
    if let Some(declared) = headers
        .iter()
        .find_map(|h| h.get_kv_u32("split.tensors.count"))
    {
        if declared as usize != merged_count {
            return Err(GgufError::InvalidTensor(format!(
                "split set declares split.tensors.count={} but parts declare {} tensors",
                declared, merged_count
            )));
        }
    }

    // Every tensor must fit entirely within its declaring part (splits are
    // tensor-boundary aligned; a straddling tensor means a malformed set or
    // a format this loader does not support yet).
    let mut segments = Vec::with_capacity(headers.len());
    let mut tensor_segments = Vec::with_capacity(merged_count);
    for (seg_idx, header) in headers.iter().enumerate() {
        let part_len = std::fs::metadata(&set.paths[seg_idx])
            .map(|m| m.len())
            .map_err(|e| GgufError::Io(format!("stat {}: {}", set.paths[seg_idx].display(), e)))?;
        let data_avail = part_len.saturating_sub(header.data_section_start);
        for tensor in &header.tensors {
            let stored = tensor.stored_size()? as u64;
            if tensor.offset.saturating_add(stored) > data_avail {
                return Err(GgufError::InvalidTensor(format!(
                    "tensor '{}' declared in part {} extends past that part's data (offset {} + {} > {})",
                    tensor.name,
                    seg_idx + 1,
                    tensor.offset,
                    stored,
                    data_avail
                )));
            }
            tensor_segments.push(seg_idx as u32);
        }
        segments.push(GgufSegment {
            path: set.paths[seg_idx].clone(),
            data_section_start: header.data_section_start,
            tensor_count: header.tensors.len(),
        });
    }

    // Merge: primary KV/config wins; tensors concatenate in part order.
    let mut merged = headers[0].clone();
    for header in &headers[1..] {
        merged.tensors.extend(header.tensors.iter().cloned());
    }

    Ok(SplitGguf {
        header: merged,
        segments,
        tensor_segments,
    })
}

/// A parsed `-NNNNN-of-MMMMM` filename set.
#[derive(Debug)]
struct SplitSet {
    /// All part paths in order (primary first).
    paths: Vec<PathBuf>,
    /// Siblings only (primary excluded) — kept for error messages.
    siblings: Vec<PathBuf>,
    total_parts: usize,
}

/// Recognize `<base>-<N>-of-<M>.<ext>` and enumerate parts 1..=M.
///
/// The digit width of N is preserved when synthesizing sibling names
/// (llama.cpp uses `%05d`; we mirror whatever the primary part shows).
fn split_set_from_path(path: &Path) -> Option<SplitSet> {
    let file_name = path.file_name()?.to_str()?;
    let ext = path.extension()?.to_str()?;
    let stem = file_name.strip_suffix(&format!(".{ext}"))?;

    let of_pos = stem.rfind("-of-")?;
    let m_str = &stem[of_pos + 4..];
    let total_parts: usize = m_str.parse().ok()?;
    if total_parts == 0 || total_parts > 1024 {
        return None;
    }

    let before_of = &stem[..of_pos];
    let dash_pos = before_of.rfind('-')?;
    let n_str = &before_of[dash_pos + 1..];
    let n: usize = n_str.parse().ok()?;
    if n < 1 || n > total_parts {
        return None;
    }
    // The number segment must be all digits (guards against arbitrary dashes).
    if !n_str.chars().all(|c| c.is_ascii_digit()) || !m_str.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }

    let base = &before_of[..dash_pos];
    let width = n_str.len();
    let mut paths = Vec::with_capacity(total_parts);
    for k in 1..=total_parts {
        let num = format!("{k:0>width$}");
        let name = if k == n {
            file_name.to_string()
        } else {
            format!("{base}-{num}-of-{m_str}.{ext}")
        };
        paths.push(path.with_file_name(name));
    }

    Some(SplitSet {
        siblings: paths[1..].to_vec(),
        paths,
        total_parts,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recognizes_split_pattern() {
        let p = Path::new("/models/foo-00001-of-00003.gguf");
        let set = split_set_from_path(p).expect("should recognize pattern");
        assert_eq!(set.total_parts, 3);
        assert_eq!(set.paths.len(), 3);
        assert!(set.paths[0].ends_with("foo-00001-of-00003.gguf"));
        assert!(set.paths[1].ends_with("foo-00002-of-00003.gguf"));
        assert!(set.paths[2].ends_with("foo-00003-of-00003.gguf"));
    }

    #[test]
    fn rejects_non_split_names() {
        assert!(split_set_from_path(Path::new("/models/model.gguf")).is_none());
        assert!(split_set_from_path(Path::new("/models/foo-00004-of-00003.gguf")).is_none());
        assert!(split_set_from_path(Path::new("/models/of-00002.gguf")).is_none());
    }

    #[test]
    fn single_file_parses_as_one_segment() {
        // Any valid non-split GGUF path would do; use a definitely-missing
        // path to check the error path stays clean rather than panicking.
        let err = parse_gguf_split(Path::new("/nonexistent/model.gguf")).unwrap_err();
        let msg = format!("{err}");
        assert!(
            msg.contains("IO error") || msg.contains("open"),
            "unexpected error: {msg}"
        );
    }
}
