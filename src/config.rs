//! DFRR configuration types.

use crate::errors::DfrrConfigError;
use serde::{Deserialize, Serialize};
use std::fmt;

const DEFAULT_MAX_NEIGHBORS: u32 = 16;
const DEFAULT_EF_CONSTRUCTION: u32 = 200;
const DEFAULT_EF_SEARCH: u32 = 50;
const DEFAULT_MAX_LEVELS: u8 = 16;
const DEFAULT_CLUSTER_COUNT: usize = 8;

/// Const-evaluable invariant surface for config newtypes.
pub const trait ConstInvariant {
    /// Returns true when the value satisfies its semantic invariant.
    fn invariant_valid(self) -> bool;
}

/// Newtype for search beam width (`ef_search`), validated as `>= 1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(try_from = "u32", into = "u32")]
pub struct EfSearch(u32);

impl EfSearch {
    /// Default search beam width.
    pub const DEFAULT: Self = Self(DEFAULT_EF_SEARCH);

    /// Construct without validation (for const/default paths).
    #[must_use]
    pub const fn new_unchecked(value: u32) -> Self {
        Self(value)
    }

    /// Borrow inner scalar value.
    #[must_use]
    pub const fn value(self) -> u32 {
        self.0
    }

    /// Borrow inner value as `usize` for sizing logic.
    #[must_use]
    pub const fn as_usize(self) -> usize {
        self.0 as usize
    }
}

impl Default for EfSearch {
    fn default() -> Self {
        Self::DEFAULT
    }
}

impl TryFrom<u32> for EfSearch {
    type Error = String;

    fn try_from(value: u32) -> Result<Self, Self::Error> {
        if value == 0 {
            return Err("ef_search must be >= 1".to_owned());
        }
        Ok(Self(value))
    }
}

impl From<EfSearch> for u32 {
    fn from(value: EfSearch) -> Self {
        value.value()
    }
}

impl fmt::Display for EfSearch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl const ConstInvariant for EfSearch {
    fn invariant_valid(self) -> bool {
        self.value() >= 1
    }
}

/// Newtype for clustering count, validated as `>= 1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(try_from = "usize", into = "usize")]
pub struct ClusterCount(usize);

impl ClusterCount {
    /// Default clustering count.
    pub const DEFAULT: Self = Self(DEFAULT_CLUSTER_COUNT);

    /// Construct without validation (for const/default paths).
    #[must_use]
    pub const fn new_unchecked(value: usize) -> Self {
        Self(value)
    }

    /// Borrow inner scalar value.
    #[must_use]
    pub const fn value(self) -> usize {
        self.0
    }
}

impl Default for ClusterCount {
    fn default() -> Self {
        Self::DEFAULT
    }
}

impl TryFrom<usize> for ClusterCount {
    type Error = String;

    fn try_from(value: usize) -> Result<Self, Self::Error> {
        if value == 0 {
            return Err("cluster_count must be >= 1".to_owned());
        }
        Ok(Self(value))
    }
}

impl From<ClusterCount> for usize {
    fn from(value: ClusterCount) -> Self {
        value.value()
    }
}

impl fmt::Display for ClusterCount {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl const ConstInvariant for ClusterCount {
    fn invariant_valid(self) -> bool {
        self.value() >= 1
    }
}

const _: () = {
    assert!(<EfSearch as ConstInvariant>::invariant_valid(
        EfSearch::DEFAULT
    ));
    assert!(<ClusterCount as ConstInvariant>::invariant_valid(
        ClusterCount::DEFAULT
    ));
};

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

/// Algorithm used for centroid selection and refinement.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum ClusteringAlgorithm {
    /// Evenly-spaced stride-based centroid selection (legacy).
    ///
    /// Deterministic but geometry-unaware: centroids are picked at fixed
    /// intervals of the insertion order, which has no relationship to the
    /// embedding space. Preserved for backward compatibility and regression
    /// testing.
    Stride,
    /// K-means++ initialization with spherical Lloyd's refinement.
    ///
    /// Selects initial centroids via D²-weighted probability sampling, then
    /// refines with 3 iterations of spherical k-means (assign → mean →
    /// L2-normalize). Fully deterministic with a fixed seed.
    #[default]
    KMeansPlusPlus,
    // Future: Carriere-Cazals lookahead seeding (arXiv:2506.21291).
    //
    // After k-means++ initialization and before Lloyd's refinement, a
    // local-search phase tentatively swaps each centroid with a random
    // candidate and keeps the swap if the total D² objective decreases.
    // ~6x faster than Multi-Swap k-means++ in the seeding phase, but
    // marginal gain at k=8. See `build_kmeans_pp_centroids` for the
    // hook point where the swap logic would be inserted.
    //
    // CarriereCazals,
}

/// Configuration for clustering during DFRR state initialization.
///
/// Soft constraint on cluster size balance during Lloyd's refinement.
///
/// Prevents degenerate clusters where one cluster captures most vectors,
/// which would produce noisy CDFs in small clusters and degrade rank-based
/// pruning quality.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BalanceConstraint {
    /// Maximum allowed ratio of actual to ideal cluster size.
    ///
    /// Ideal size is `n / k` (uniform). A ratio of `2.0` means no cluster
    /// can exceed `2 × (n / k)` vectors after redistribution. Must be `>= 1.0`.
    pub max_imbalance_ratio: f32,
}

impl Default for BalanceConstraint {
    fn default() -> Self {
        Self {
            max_imbalance_ratio: 2.0,
        }
    }
}

/// Controls how vectors are partitioned into clusters for rank-based
/// frontier pruning. More clusters give finer-grained distance distributions
/// but need enough members per cluster for meaningful CDFs.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ClusteringConfig {
    /// Number of clusters to create (clamped to vector count if larger).
    pub cluster_count: ClusterCount,
    /// Strategy for resolving query clusters at search time.
    pub query_strategy: QueryRankStrategyKind,
    /// Algorithm for centroid selection and refinement.
    pub algorithm: ClusteringAlgorithm,
    /// Soft balance constraint for cluster sizes during Lloyd's refinement.
    ///
    /// When `Some`, limits any cluster to at most `max_imbalance_ratio` times
    /// the ideal uniform size. `None` disables the constraint.
    #[serde(default = "default_balance_constraint")]
    pub balance_constraint: Option<BalanceConstraint>,
}

/// Serde default for `balance_constraint` — returns `Some(default)`.
///
/// Clippy flags this as "unnecessarily wrapped by Option" because we always
/// return `Some`, but serde requires the return type to match the field type.
#[expect(
    clippy::unnecessary_wraps,
    reason = "serde(default) requires fn signature to match the field type Option<BalanceConstraint>"
)]
fn default_balance_constraint() -> Option<BalanceConstraint> {
    Some(BalanceConstraint::default())
}

impl Default for ClusteringConfig {
    fn default() -> Self {
        Self {
            cluster_count: ClusterCount::DEFAULT,
            query_strategy: QueryRankStrategyKind::default(),
            algorithm: ClusteringAlgorithm::default(),
            balance_constraint: default_balance_constraint(),
        }
    }
}
