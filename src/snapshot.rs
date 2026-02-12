//! Snapshot manifest skeleton for DFRR persistence.

use serde::{Deserialize, Serialize};

/// Current experimental DFRR snapshot version.
pub const DFRR_SNAPSHOT_VERSION: u32 = 1;

/// Minimal snapshot manifest metadata.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SnapshotManifest {
    /// Snapshot format version.
    pub version: u32,
    /// Vector dimensionality.
    pub dimension: u32,
    /// Number of nodes in the graph.
    pub node_count: u32,
    /// Graph max neighbors (`M`).
    pub max_neighbors: u32,
}

impl SnapshotManifest {
    /// Create a new manifest with the current version.
    #[must_use]
    pub const fn new(dimension: u32, node_count: u32, max_neighbors: u32) -> Self {
        Self {
            version: DFRR_SNAPSHOT_VERSION,
            dimension,
            node_count,
            max_neighbors,
        }
    }
}
