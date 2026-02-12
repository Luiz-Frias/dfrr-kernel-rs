//! Typed DFRR errors.

use crate::types::NodeIdError;
use std::io;
use std::path::PathBuf;
use thiserror::Error;

/// Typed configuration errors for DFRR defaults and validation.
#[derive(Debug, Clone, Error, PartialEq, Eq)]
pub enum DfrrConfigError {
    /// Configuration field was below the required minimum.
    #[error("invalid config for {field}: expected >= {min}, got {found}")]
    BelowMinimum {
        /// Field name.
        field: &'static str,
        /// Minimum allowed value.
        min: u64,
        /// Observed value.
        found: u64,
    },
    /// `ef_construction` must be at least `max_neighbors`.
    #[error(
        "invalid config relation: ef_construction ({ef_construction}) must be >= max_neighbors ({max_neighbors})"
    )]
    EfConstructionTooSmall {
        /// Max neighbors per node.
        max_neighbors: u32,
        /// Construction beam width.
        ef_construction: u32,
    },
}

/// Graph-layer errors for DFRR adjacency and node boundaries.
#[derive(Debug, Error)]
pub enum GraphError {
    /// Node id conversion or range check failed.
    #[error("invalid node id: {0}")]
    NodeId(#[from] NodeIdError),
    /// Invalid level index for the configured graph.
    #[error("invalid level {level}; max level index is {max_level}")]
    InvalidLevel {
        /// Requested level.
        level: u8,
        /// Maximum valid level index.
        max_level: u8,
    },
    /// u32-to-usize conversion overflow on target platform.
    #[error("u32->usize conversion overflow for value {value}")]
    U32ToUsizeOverflow {
        /// Raw u32 value.
        value: u32,
    },
    /// Graph configuration failed validation.
    #[error("invalid graph configuration: {0}")]
    InvalidConfig(#[from] DfrrConfigError),
}

/// Snapshot I/O and format errors for DFRR persistence.
#[derive(Debug, Error)]
pub enum SnapshotError {
    /// Failed to open a file.
    #[error("failed to open snapshot file: {path}")]
    OpenFile {
        /// Path that failed to open.
        path: PathBuf,
        /// Underlying I/O error.
        #[source]
        source: io::Error,
    },
    /// Failed to read file metadata.
    #[error("failed to read snapshot file metadata: {path}")]
    ReadMetadata {
        /// Path whose metadata read failed.
        path: PathBuf,
        /// Underlying I/O error.
        #[source]
        source: io::Error,
    },
    /// Expected length did not match actual length.
    #[error("snapshot size mismatch for {path}: expected {expected} bytes, found {found} bytes")]
    SizeMismatch {
        /// Path whose size mismatched.
        path: PathBuf,
        /// Expected byte length.
        expected: u64,
        /// Actual byte length.
        found: u64,
    },
    /// Failed to create read-only memory map.
    #[error("failed to map snapshot file into memory: {path}")]
    MapFile {
        /// Path that failed to map.
        path: PathBuf,
        /// Underlying I/O error.
        #[source]
        source: io::Error,
    },
    /// Snapshot version is unknown.
    #[error("unsupported DFRR snapshot version: {found}")]
    UnsupportedVersion {
        /// Version read from snapshot manifest.
        found: u32,
    },
}
