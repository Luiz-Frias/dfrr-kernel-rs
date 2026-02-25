//! DFRR configuration types.

use crate::errors::DfrrConfigError;
use serde::{Deserialize, Serialize};

const DEFAULT_MAX_NEIGHBORS: u32 = 16;
const DEFAULT_EF_CONSTRUCTION: u32 = 200;
const DEFAULT_EF_SEARCH: u32 = 50;
const DEFAULT_MAX_LEVELS: u8 = 16;
const DEFAULT_CLUSTER_COUNT: usize = 8;

/// Tunables for DFRR/HNSW graph build and search.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DfrrConfig {
    /// Maximum number of neighbors retained per node.
    pub max_neighbors: u32,
    /// Beam width used during insertion/build.
    pub ef_construction: u32,
    /// Beam width used during query search.
    pub ef_search: u32,
    /// Maximum layer count in the hierarchy.
    pub max_levels: u8,
}

impl DfrrConfig {
    /// Validate this configuration.
    pub fn validate(self) -> Result<(), DfrrConfigError> {
        if self.max_neighbors == 0 {
            return Err(DfrrConfigError::BelowMinimum {
                field: "max_neighbors",
                min: 1,
                found: u64::from(self.max_neighbors),
            });
        }
        if self.ef_construction == 0 {
            return Err(DfrrConfigError::BelowMinimum {
                field: "ef_construction",
                min: 1,
                found: u64::from(self.ef_construction),
            });
        }
        if self.ef_search == 0 {
            return Err(DfrrConfigError::BelowMinimum {
                field: "ef_search",
                min: 1,
                found: u64::from(self.ef_search),
            });
        }
        if self.max_levels == 0 {
            return Err(DfrrConfigError::BelowMinimum {
                field: "max_levels",
                min: 1,
                found: u64::from(self.max_levels),
            });
        }
        if self.ef_construction < self.max_neighbors {
            return Err(DfrrConfigError::EfConstructionTooSmall {
                max_neighbors: self.max_neighbors,
                ef_construction: self.ef_construction,
            });
        }
        Ok(())
    }
}

impl Default for DfrrConfig {
    fn default() -> Self {
        Self {
            max_neighbors: DEFAULT_MAX_NEIGHBORS,
            ef_construction: DEFAULT_EF_CONSTRUCTION,
            ef_search: DEFAULT_EF_SEARCH,
            max_levels: DEFAULT_MAX_LEVELS,
        }
    }
}

/// Strategy for resolving query clusters at search time.
///
/// This is the configuration-level enum. It gets resolved into a runtime
/// [`QueryRankStrategy`](crate::dfrr::rank::QueryRankStrategy) at kernel
/// initialization.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum QueryRankStrategyKind {
    /// Use a fixed cluster for the entire query (legacy behavior).
    #[default]
    Static,
    /// Resolve cluster per-query using nearest preconfigured centroid.
    NearestCentroid,
    /// Probe multiple nearest centroids, preferring sufficiently populated clusters.
    NearestCentroidMultiProbe {
        /// Number of nearest centroids to probe.
        probe_count: usize,
        /// Minimum cluster size accepted immediately.
        min_cluster_size: usize,
    },
}

/// Configuration for clustering during DFRR state initialization.
///
/// Controls how vectors are partitioned into clusters for rank-based
/// frontier pruning. More clusters give finer-grained distance distributions
/// but need enough members per cluster for meaningful CDFs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ClusteringConfig {
    /// Number of clusters to create (clamped to vector count if larger).
    pub cluster_count: usize,
    /// Strategy for resolving query clusters at search time.
    pub query_strategy: QueryRankStrategyKind,
}

impl Default for ClusteringConfig {
    fn default() -> Self {
        Self {
            cluster_count: DEFAULT_CLUSTER_COUNT,
            query_strategy: QueryRankStrategyKind::default(),
        }
    }
}
