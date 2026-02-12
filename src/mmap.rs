//! Safe read-only mmap wrapper for DFRR snapshot files.
//!
//! This module intentionally isolates mmap-specific `unsafe` operations.

use crate::errors::SnapshotError;
use memmap2::{Mmap, MmapOptions};
use std::fs::File;
use std::path::{Path, PathBuf};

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

        let mmap = map_file_readonly(&file, &path)?;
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
