//! Safe read-only mmap wrappers for DFRR snapshot files.
//!
//! This module isolates mmap-specific `unsafe` work and provides checked graph
//! view helpers for contiguous adjacency payloads.

use crate::errors::{GraphError, SnapshotError};
use crate::graph::EMPTY_NEIGHBOR;
use crate::types::NodeId;
use memmap2::{Mmap, MmapMut, MmapOptions};
use std::convert::TryFrom;
use std::fs::File;
use std::mem::size_of;
use std::path::{Path, PathBuf};

const GRAPH_SLOT_BYTES: usize = size_of::<u32>();

/// Read-only mapped bytes owned by RAII.
#[derive(Debug)]
pub struct MmapBytes {
    mmap: Mmap,
}

impl MmapBytes {
    /// Open a snapshot file and validate its expected length before mapping.
    pub fn open_readonly(path: impl AsRef<Path>, expected_len: u64) -> Result<Self, SnapshotError> {
        let path = path.as_ref().to_path_buf();
        let file = File::open(&path).map_err(|source| SnapshotError::OpenFile {
            path: path.clone(),
            source,
        })?;
        let metadata = file
            .metadata()
            .map_err(|source| SnapshotError::ReadMetadata {
                path: path.clone(),
                source,
            })?;
        if metadata.len() != expected_len {
            return Err(SnapshotError::SizeMismatch {
                path,
                expected: expected_len,
                found: metadata.len(),
            });
        }

        let validated_len =
            usize::try_from(metadata.len()).map_err(|_| SnapshotError::SizeMismatch {
                path: path.clone(),
                expected: expected_len,
                found: metadata.len(),
            })?;

        let mmap = map_file_readonly(&file, &path)?;
        if mmap.len() != validated_len {
            return Err(SnapshotError::SizeMismatch {
                path,
                expected: expected_len,
                found: u64::try_from(mmap.len()).unwrap_or(u64::MAX),
            });
        }

        Ok(Self { mmap })
    }

    /// Borrow mapped bytes as an immutable slice.
    #[must_use]
    pub fn as_slice(&self) -> &[u8] {
        self.mmap.as_ref()
    }

    /// Mapped byte length.
    #[must_use]
    pub fn len(&self) -> usize {
        self.mmap.len()
    }

    /// Returns true when the mapped view has no bytes.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.mmap.is_empty()
    }
}

/// Writable mapped bytes owned by RAII, backed by an anonymous temp file.
///
/// Use for large mutable scratch regions where heap allocation would risk
/// OS swap pressure. The backing file is created via [`tempfile::tempfile`]
/// (anonymous — unlinked at creation) and held for the lifetime of this
/// struct. On drop, the kernel reclaims both the memory mapping and the
/// backing blocks; no explicit cleanup required.
///
/// Peak residency is managed by the kernel page cache: pages are brought in
/// on touch and evicted under memory pressure without thrashing the heap.
#[derive(Debug)]
pub struct MmapBytesMut {
    mmap: MmapMut,
    /// Backing file — held for the lifetime of the mapping. The file is
    /// anonymous (`tempfile::tempfile()` unlinks immediately on creation),
    /// so dropping this struct reclaims the disk blocks.
    #[expect(
        dead_code,
        reason = "backing file must outlive the mapping; field is held for RAII only"
    )]
    file: File,
}

impl MmapBytesMut {
    /// Borrow mapped bytes as an immutable slice.
    #[must_use]
    pub fn as_slice(&self) -> &[u8] {
        self.mmap.as_ref()
    }

    /// Borrow mapped bytes as a mutable slice.
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        self.mmap.as_mut()
    }

    /// Mapped byte length.
    #[must_use]
    pub fn len(&self) -> usize {
        self.mmap.len()
    }

    /// Returns true when the mapped view has no bytes.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.mmap.is_empty()
    }
}

/// Allocate a new temp-file-backed writable mmap of `size_bytes`.
///
/// The backing file is anonymous ([`tempfile::tempfile`] — unlinked at
/// creation), held for the lifetime of the returned [`MmapBytesMut`], and
/// reclaimed by the kernel on drop.
///
/// # Errors
///
/// Returns [`std::io::Error`] if temp-file creation, truncation, or mapping
/// fails, or if `size_bytes` cannot be represented as `u64` on this platform.
pub fn map_tempfile_rw(size_bytes: usize) -> Result<MmapBytesMut, std::io::Error> {
    let file = tempfile::tempfile()?;
    let size_u64 = u64::try_from(size_bytes).map_err(|_| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("size_bytes {size_bytes} exceeds u64 range"),
        )
    })?;
    file.set_len(size_u64)?;
    let mmap = map_file_rw(&file)?;
    if mmap.len() != size_bytes {
        return Err(std::io::Error::other(format!(
            "mmap size mismatch: expected {size_bytes}, got {}",
            mmap.len()
        )));
    }
    Ok(MmapBytesMut { mmap, file })
}

/// Typed immutable view over a mapped graph payload.
#[derive(Debug)]
pub struct MmapGraph<'a> {
    /// Mapped backing storage containing contiguous `u32` neighbor ids.
    bytes: &'a MmapBytes,
    /// Number of configured nodes in the graph payload.
    node_count: u32,
    /// Number of levels in this graph.
    level_count: u8,
    /// Configured neighbor slots per node.
    max_neighbors: u32,
    /// Maximum node count allowed by caller/plan safety envelope.
    max_nodes: u32,
    /// Precomputed slots per full level.
    slots_per_level: usize,
    /// Cached slot span per node.
    max_slots_per_node: usize,
}

impl<'a> MmapGraph<'a> {
    /// Construct a validated graph view from mapped bytes.
    pub fn new(
        bytes: &'a MmapBytes,
        node_count: u32,
        level_count: u32,
        max_neighbors: u32,
        max_nodes: u32,
    ) -> Result<Self, GraphError> {
        if node_count == 0 {
            return Err(GraphError::InvalidConfig(
                crate::errors::DfrrConfigError::BelowMinimum {
                    field: "node_count",
                    min: 1,
                    found: u64::from(node_count),
                },
            ));
        }
        if level_count == 0 {
            return Err(GraphError::InvalidConfig(
                crate::errors::DfrrConfigError::BelowMinimum {
                    field: "level_count",
                    min: 1,
                    found: 0,
                },
            ));
        }
        if max_neighbors == 0 {
            return Err(GraphError::InvalidConfig(
                crate::errors::DfrrConfigError::BelowMinimum {
                    field: "max_neighbors",
                    min: 1,
                    found: 0,
                },
            ));
        }

        if max_nodes < node_count {
            return Err(GraphError::MaxNodesExceeded {
                node_count,
                max_nodes,
            });
        }

        let level_count_u8 = u8::try_from(level_count).map_err(|_| {
            GraphError::InvalidConfig(crate::errors::DfrrConfigError::BelowMinimum {
                field: "level_count",
                min: 1,
                found: u64::from(level_count),
            })
        })?;

        let max_slots_per_node =
            usize::try_from(max_neighbors).map_err(|_| GraphError::U32ToUsizeOverflow {
                value: max_neighbors,
            })?;
        let slots_per_level_u64 = multiply_with_overflow(
            u64::from(node_count),
            u64::from(max_neighbors),
            "slots-per-level",
            node_count,
            level_count,
            max_neighbors,
        )?;
        let slots_per_level = usize::try_from(slots_per_level_u64).map_err(|_| {
            GraphError::LayoutArithmeticOverflow {
                context: "slots-per-level conversion",
                node_count,
                level_count,
                max_neighbors,
            }
        })?;

        let slots_per_graph_u64 = multiply_with_overflow(
            u64::from(level_count),
            slots_per_level_u64,
            "graph slots",
            node_count,
            level_count,
            max_neighbors,
        )?;

        if !bytes.len().is_multiple_of(GRAPH_SLOT_BYTES) {
            return Err(GraphError::GraphOffsetOutOfBounds {
                offset: bytes.len(),
                requested: GRAPH_SLOT_BYTES,
                total: bytes.len(),
            });
        }

        let found_slots = u64::try_from(bytes.len() / GRAPH_SLOT_BYTES).map_err(|_| {
            GraphError::LayoutArithmeticOverflow {
                context: "slot count conversion",
                node_count,
                level_count,
                max_neighbors,
            }
        })?;
        if found_slots != slots_per_graph_u64 {
            return Err(GraphError::SlotCountMismatch {
                expected_slots: slots_per_graph_u64,
                found_slots,
            });
        }

        Ok(Self {
            bytes,
            node_count,
            level_count: level_count_u8,
            max_neighbors,
            max_nodes,
            slots_per_level,
            max_slots_per_node,
        })
    }

    /// Return configured node count.
    pub const fn node_count(&self) -> u32 {
        self.node_count
    }

    /// Return configured level count.
    pub const fn level_count(&self) -> u8 {
        self.level_count
    }

    /// Return configured max neighbors.
    pub const fn max_neighbors(&self) -> u32 {
        self.max_neighbors
    }

    /// Return maximum node capacity configured by the caller.
    pub const fn max_nodes(&self) -> u32 {
        self.max_nodes
    }

    /// Number of slots available for one node row.
    pub const fn slots_per_node(&self) -> usize {
        self.max_slots_per_node
    }

    /// Read one slot from a graph node row.
    pub fn neighbor(
        &self,
        level: u8,
        node: NodeId,
        slot: u32,
    ) -> Result<Option<NodeId>, GraphError> {
        let start = self.row_slot_start(level, node)?;
        let slot_index = usize::try_from(slot)
            .map_err(|_| GraphError::U32SlotToUsizeOverflow { value: slot })?;
        if slot_index >= self.max_slots_per_node {
            return Err(GraphError::InvalidSlotIndex {
                slot,
                max_neighbors: self.max_neighbors,
            });
        }

        let raw = self.read_slot(start.checked_add(slot_index).ok_or(
            GraphError::IndexArithmeticOverflow {
                node: node.as_u32(),
                slot: slot_index,
                max_neighbors: self.max_neighbors,
            },
        )?)?;

        if raw == EMPTY_NEIGHBOR {
            return Ok(None);
        }

        Ok(Some(NodeId::new(raw)?))
    }

    /// Read one node row into owned memory for snapshot tests and debug checks.
    pub fn neighbor_row(&self, level: u8, node: NodeId) -> Result<Vec<u32>, GraphError> {
        let start = self.row_slot_start(level, node)?;
        let row_end = start.checked_add(self.max_slots_per_node).ok_or_else(|| {
            GraphError::LayoutArithmeticOverflow {
                context: "row slot arithmetic",
                node_count: self.node_count,
                level_count: u32::from(self.level_count),
                max_neighbors: self.max_neighbors,
            }
        })?;

        let mut values = Vec::with_capacity(self.max_slots_per_node);
        for slot in start..row_end {
            values.push(self.read_slot(slot)?);
        }
        Ok(values)
    }

    fn row_slot_start(&self, level: u8, node: NodeId) -> Result<usize, GraphError> {
        let level_slots = self.level_offset_slots(level)?;
        let node_index = node.try_to_usize()?;
        let node_count =
            usize::try_from(self.node_count).map_err(|_| GraphError::U32ToUsizeOverflow {
                value: self.node_count,
            })?;
        if node_index >= node_count {
            return Err(GraphError::InvalidNodeIndex {
                node: node.as_u32(),
                node_count: self.node_count,
            });
        }

        let row_offset = node_index
            .checked_mul(self.max_slots_per_node)
            .ok_or_else(|| GraphError::IndexArithmeticOverflow {
                node: node.as_u32(),
                slot: self.max_slots_per_node,
                max_neighbors: self.max_neighbors,
            })?;
        let start = level_slots.checked_add(row_offset).ok_or_else(|| {
            GraphError::IndexArithmeticOverflow {
                node: node.as_u32(),
                slot: self.max_slots_per_node,
                max_neighbors: self.max_neighbors,
            }
        })?;

        debug_assert!(node_index < node_count);
        debug_assert!(start < self.total_slots());
        Ok(start)
    }

    fn level_offset_slots(&self, level: u8) -> Result<usize, GraphError> {
        if level >= self.level_count {
            return Err(GraphError::InvalidLevel {
                level,
                max_level: self.level_count.saturating_sub(1),
            });
        }

        debug_assert!(level < self.level_count);
        let level_usize = usize::from(level);
        level_usize
            .checked_mul(self.slots_per_level)
            .ok_or(GraphError::IndexArithmeticOverflow {
                node: 0,
                slot: 0,
                max_neighbors: self.max_neighbors,
            })
    }

    fn read_slot(&self, slot: usize) -> Result<u32, GraphError> {
        let byte_offset = slot.checked_mul(GRAPH_SLOT_BYTES).ok_or_else(|| {
            GraphError::LayoutArithmeticOverflow {
                context: "slot byte offset",
                node_count: self.node_count,
                level_count: u32::from(self.level_count),
                max_neighbors: self.max_neighbors,
            }
        })?;

        let byte_end = byte_offset.checked_add(GRAPH_SLOT_BYTES).ok_or_else(|| {
            GraphError::LayoutArithmeticOverflow {
                context: "slot byte end",
                node_count: self.node_count,
                level_count: u32::from(self.level_count),
                max_neighbors: self.max_neighbors,
            }
        })?;

        let raw = self
            .bytes
            .as_slice()
            .get(byte_offset..byte_end)
            .ok_or_else(|| GraphError::GraphOffsetOutOfBounds {
                offset: byte_offset,
                requested: GRAPH_SLOT_BYTES,
                total: self.bytes.len(),
            })?;

        let raw = <[u8; 4]>::try_from(raw).map_err(|_| GraphError::GraphOffsetOutOfBounds {
            offset: byte_offset,
            requested: GRAPH_SLOT_BYTES,
            total: self.bytes.len(),
        })?;
        Ok(u32::from_le_bytes(raw))
    }

    const fn total_slots(&self) -> usize {
        self.level_count as usize * self.slots_per_level
    }
}

fn multiply_with_overflow(
    lhs: u64,
    rhs: u64,
    context: &'static str,
    node_count: u32,
    level_count: u32,
    max_neighbors: u32,
) -> Result<u64, GraphError> {
    lhs.checked_mul(rhs)
        .ok_or(GraphError::LayoutArithmeticOverflow {
            context,
            node_count,
            level_count,
            max_neighbors,
        })
}

#[expect(
    unsafe_code,
    reason = "mmap creation requires a single unsafe OS call behind a safe wrapper"
)]
fn map_file_readonly(file: &File, path: &Path) -> Result<Mmap, SnapshotError> {
    // SAFETY:
    // - `file` is opened read-only by this module.
    // - Mapping is read-only and returned behind immutable byte accessors.
    // - Lifetime is tied to `MmapBytes` ownership (RAII unmap on drop).
    unsafe { MmapOptions::new().map(file) }.map_err(|source| SnapshotError::MapFile {
        path: PathBuf::from(path),
        source,
    })
}

#[expect(
    unsafe_code,
    reason = "mmap_mut creation requires a single unsafe OS call behind a safe wrapper"
)]
fn map_file_rw(file: &File) -> Result<MmapMut, std::io::Error> {
    // SAFETY:
    // - `file` is owned by the caller (subsequently transferred to `MmapBytesMut`).
    // - The backing file is anonymous (`tempfile::tempfile()` unlinks on creation),
    //   so no other process can share a mapping over it. No aliasing with external
    //   writers is possible.
    // - Lifetime of the writable mapping is tied to the `MmapMut` returned here,
    //   which is subsequently owned by `MmapBytesMut` (RAII unmap on drop).
    unsafe { MmapOptions::new().map_mut(file) }
}

#[cfg(test)]
mod tests {
    use super::{MmapBytes, MmapGraph, map_tempfile_rw};
    use crate::errors::GraphError;
    use crate::types::NodeId;
    use std::io;
    use std::io::Write;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_path(prefix: &str) -> std::path::PathBuf {
        static NEXT_ID: AtomicU64 = AtomicU64::new(0);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0_u128, |duration| duration.as_nanos());
        let process_id = std::process::id();
        let sequence = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "dfrr_mmap_graph_{prefix}_{process_id}_{nanos}_{sequence}.bin"
        ))
    }

    fn write_payload(prefix: &str, bytes: &[u8]) -> Result<std::path::PathBuf, io::Error> {
        let path = temp_path(prefix);
        let mut file = std::fs::File::create(&path)?;
        file.write_all(bytes)?;
        Ok(path)
    }

    #[test]
    fn p04_m3_06_mmap_graph_layout_overflow_is_reported() -> Result<(), Box<dyn std::error::Error>>
    {
        let bytes = write_payload("empty", &[])?;
        let mapped = MmapBytes::open_readonly(&bytes, 0)?;

        let result = MmapGraph::new(&mapped, u32::MAX, 3, u32::MAX, u32::MAX);
        assert!(matches!(
            result,
            Err(GraphError::LayoutArithmeticOverflow { .. })
        ));

        let _ = std::fs::remove_file(&bytes);
        Ok(())
    }

    #[test]
    fn p04_m3_07_mmap_graph_invalid_node_access_errors() -> Result<(), Box<dyn std::error::Error>> {
        let bytes = vec![0_u8; 8];
        let path = write_payload("invalid_access", &bytes)?;
        let mapped = MmapBytes::open_readonly(&path, u64::try_from(bytes.len())?)?;
        let graph = MmapGraph::new(&mapped, 1, 1, 2, u32::MAX)?;

        let bad_node = NodeId::new(2)?;
        assert!(matches!(
            graph.neighbor(0, bad_node, 0),
            Err(GraphError::InvalidNodeIndex { node: 2, .. })
        ));

        let _ = std::fs::remove_file(path);
        Ok(())
    }

    #[test]
    fn p04_m3_10_neighbor_row_length_remains_constant_for_mapped_graph()
    -> Result<(), Box<dyn std::error::Error>> {
        let node_count = 2_u32;
        let level_count = 3_u32;
        let max_neighbors = 4_u32;
        let bytes = vec![0_u8; usize::try_from(node_count * level_count * max_neighbors * 4)?];

        let path = write_payload("row_length", &bytes)?;
        let mapped = MmapBytes::open_readonly(&path, u64::try_from(bytes.len())?)?;
        let graph = MmapGraph::new(&mapped, node_count, level_count, max_neighbors, u32::MAX)?;

        let row = graph.neighbor_row(0, NodeId::new(0)?)?;
        assert_eq!(row.len(), usize::try_from(max_neighbors)?);

        let _ = std::fs::remove_file(path);
        Ok(())
    }

    #[test]
    fn map_tempfile_rw_round_trip() -> Result<(), io::Error> {
        let mut mm = map_tempfile_rw(1024)?;
        assert_eq!(mm.len(), 1024);
        assert!(!mm.is_empty());

        // Write known sentinels at boundary offsets.
        let bytes = mm.as_mut_slice();
        bytes[0] = 0xAA;
        bytes[512] = 0xBB;
        bytes[1023] = 0xFF;

        // Read-back via immutable view.
        let view = mm.as_slice();
        assert_eq!(view[0], 0xAA);
        assert_eq!(view[1], 0);
        assert_eq!(view[512], 0xBB);
        assert_eq!(view[1023], 0xFF);
        Ok(())
    }

    #[test]
    fn map_tempfile_rw_zero_size_rejects() {
        // Zero-byte maps are disallowed by mmap on most platforms; either the
        // helper returns an error or it returns an empty mapping. Either
        // outcome is acceptable — test that the call does not panic.
        let result = map_tempfile_rw(0);
        if let Ok(mm) = result {
            assert!(mm.is_empty());
        }
    }
}
