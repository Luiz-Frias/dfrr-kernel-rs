//! DFRR configuration types.

use crate::dfrr::search::DfrrLoopConfig;
use crate::errors::DfrrConfigError;
use serde::{Deserialize, Serialize};
use std::fmt;

const DEFAULT_MAX_NEIGHBORS: u32 = 32;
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

/// Versioned runtime path for DFRR vector residency.
///
/// This mirrors the small closed enums already used for other runtime strategy
/// toggles in the crate. `segmented_source_v1` is the long-term canonical
/// path; `legacy_vector_index_v0` is the deprecated compatibility path that
/// preserves the current contiguous `Float32Vectors` flow.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DfrrVectorRuntimePathKind {
    /// Canonical segmented vector runtime path.
    #[default]
    SegmentedSourceV1,
    /// Deprecated contiguous vector runtime path retained for compatibility.
    LegacyVectorIndexV0,
}

/// Concrete runtime path currently resolved by the kernel.
///
/// The first redesign slice introduces the compatibility boundary and the
/// named legacy adapter, but storage remains contiguous until the segmented
/// implementation lands in follow-on commits.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum DfrrResolvedVectorRuntimePathKind {
    /// Canonical segmented vector runtime path.
    SegmentedSourceV1,
    /// Current contiguous `Float32Vectors` runtime via the legacy adapter.
    #[default]
    LegacyVectorIndexV0,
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

/// Serde default for `pq_bound` — returns `Some(default)` (enabled by default).
#[expect(
    clippy::unnecessary_wraps,
    reason = "serde(default) requires fn signature to match the field type Option<PQBoundConfig>"
)]
fn default_pq_bound_config() -> Option<PQBoundConfig> {
    Some(PQBoundConfig::default())
}

/// Stable fingerprint for config that affects persisted DFRR ready state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct DfrrReadyStateConfigFingerprint(u64);

impl DfrrReadyStateConfigFingerprint {
    /// Create a fingerprint from a raw stable hash value.
    #[must_use]
    pub const fn new(value: u64) -> Self {
        Self(value)
    }

    /// Return the raw fingerprint value.
    #[must_use]
    pub const fn value(self) -> u64 {
        self.0
    }
}

impl fmt::Display for DfrrReadyStateConfigFingerprint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:016x}", self.0)
    }
}

/// PQ upper bound build-time activation configuration.
///
/// Controls whether PQ UB and landmark bounds are constructed at index-build
/// time. Orthogonal to search-time knobs in [`DfrrLoopConfig`] (`cone`,
/// `frontier.pull_policy`, `frontier.hot_region_boost`) which are already
/// wired.
///
/// Activation is further gated by [`PQDecision`](crate::pq::report::PQDecision)
/// from the tightness report:
///
/// | `PQDecision`   | PQ UB active? | Cone pruning? |
/// |----------------|---------------|---------------|
/// | `Integrate`    | Yes (full)    | Yes           |
/// | `Partial`      | Yes (intra)   | Yes (cross)   |
/// | `Skip`         | No            | No            |
/// | `Insufficient` | No            | No            |
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PQBoundConfig {
    /// Master switch for PQ UB activation at build time.
    ///
    /// When `true` AND the shadow PQ tightness report yields `Integrate` or
    /// `Partial`, the kernel constructs a [`PQBound`](crate::dfrr::ub::PQBound)
    /// from the `ShadowPQCollector` codes.
    pub enabled: bool,
    /// Safety margin for UB-backed completeness checks.
    ///
    /// A bucket is considered complete when
    /// `min_pq_distance(bucket) > best_true * safety_margin`.
    /// - `1.0` = no margin (tight, aggressive pruning).
    /// - `< 1.0` = conservative (keeps more buckets alive longer).
    pub safety_margin: f32,
    /// Legacy nested landmark config retained for backward-compatible deserialization.
    ///
    /// New configurations should prefer [`DfrrKernelConfig::landmark`].
    pub landmark: crate::dfrr::landmarks::LandmarkConfig,
}

impl PQBoundConfig {
    /// Validate configuration values.
    pub fn validate(self) -> Result<(), DfrrConfigError> {
        if !self.safety_margin.is_finite() || self.safety_margin <= 0.0 {
            return Err(DfrrConfigError::BelowMinimum {
                field: "pq_bound.safety_margin",
                min: 1,
                found: 0,
            });
        }
        Ok(())
    }
}

impl Default for PQBoundConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            safety_margin: 1.0,
            landmark: crate::dfrr::landmarks::LandmarkConfig::default(),
        }
    }
}

/// Full DFRR kernel config.
///
/// `loop_config` affects runtime search behavior but does not change persisted
/// ready-state bytes. The config fingerprint intentionally covers only the
/// graph + clustering inputs that shape persisted state.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DfrrKernelConfig {
    /// Loop configuration for the DFRR search.
    pub loop_config: DfrrLoopConfig,
    /// Graph build configuration.
    pub graph_config: DfrrConfig,
    /// Clustering configuration for rank-based frontier pruning.
    pub clustering: ClusteringConfig,
    /// Versioned vector runtime path used for ready-state materialization.
    #[serde(default)]
    pub vector_runtime_path: DfrrVectorRuntimePathKind,
    /// Shadow PQ instrumentation configuration (`None` = disabled).
    #[serde(default)]
    pub shadow_pq: Option<crate::pq::config::ShadowPQConfig>,
    /// Landmark build configuration (`None` = disabled).
    ///
    /// When omitted, the kernel falls back to the legacy nested
    /// `pq_bound.landmark` configuration for backward compatibility.
    #[serde(default)]
    pub landmark: Option<crate::dfrr::landmarks::LandmarkConfig>,
    /// PQ upper bound activation configuration (`None` = disabled).
    ///
    /// Controls build-time construction of `PQBound` and `LandmarkIndex`.
    /// Does NOT affect the config fingerprint (runtime behavior only).
    /// Enabled by default — set to `None` to opt out.
    #[serde(default = "default_pq_bound_config")]
    pub pq_bound: Option<PQBoundConfig>,
}

impl Default for DfrrKernelConfig {
    fn default() -> Self {
        Self {
            loop_config: DfrrLoopConfig::default(),
            graph_config: DfrrConfig::default(),
            clustering: ClusteringConfig::default(),
            vector_runtime_path: DfrrVectorRuntimePathKind::default(),
            shadow_pq: None,
            landmark: None,
            pq_bound: default_pq_bound_config(),
        }
    }
}

impl DfrrKernelConfig {
    /// Compute the stable fingerprint for the persisted ready-state shape.
    #[must_use]
    pub fn ready_state_config_fingerprint(self) -> DfrrReadyStateConfigFingerprint {
        let mut hasher = StableFingerprint64::new();
        hasher.write_u8(1);
        hasher.write_dfrr_config(self.graph_config);
        hasher.write_clustering_config(self.clustering);
        DfrrReadyStateConfigFingerprint::new(hasher.finish())
    }

    /// Resolve the effective landmark build configuration.
    #[must_use]
    pub fn effective_landmark_config(self) -> Option<crate::dfrr::landmarks::LandmarkConfig> {
        if let Some(config) = self.landmark {
            return config.enabled.then_some(config);
        }

        self.pq_bound
            .and_then(|pq| pq.landmark.enabled.then_some(pq.landmark))
    }
}

#[derive(Debug, Clone, Copy)]
struct StableFingerprint64 {
    state: u64,
}

impl StableFingerprint64 {
    const OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0100_0000_01b3;

    const fn new() -> Self {
        Self {
            state: Self::OFFSET_BASIS,
        }
    }

    fn write_bytes(&mut self, bytes: &[u8]) {
        for byte in bytes {
            self.state ^= u64::from(*byte);
            self.state = self.state.wrapping_mul(Self::PRIME);
        }
    }

    fn write_bool(&mut self, value: bool) {
        self.write_u8(u8::from(value));
    }

    fn write_u8(&mut self, value: u8) {
        self.write_bytes(&value.to_le_bytes());
    }

    fn write_u32(&mut self, value: u32) {
        self.write_bytes(&value.to_le_bytes());
    }

    fn write_u64(&mut self, value: u64) {
        self.write_bytes(&value.to_le_bytes());
    }

    fn write_f32(&mut self, value: f32) {
        self.write_u32(value.to_bits());
    }

    fn write_dfrr_config(&mut self, config: DfrrConfig) {
        self.write_u32(config.max_neighbors);
        self.write_u32(config.ef_construction);
        self.write_u32(config.ef_search);
        self.write_u8(config.max_levels);
    }

    fn write_clustering_config(&mut self, config: ClusteringConfig) {
        self.write_u64(config.cluster_count.value() as u64);
        match config.query_strategy {
            QueryRankStrategyKind::Static => self.write_u8(0),
            QueryRankStrategyKind::NearestCentroid => self.write_u8(1),
            QueryRankStrategyKind::NearestCentroidMultiProbe {
                probe_count,
                min_cluster_size,
            } => {
                self.write_u8(2);
                self.write_u64(probe_count as u64);
                self.write_u64(min_cluster_size as u64);
            },
        }
        match config.algorithm {
            ClusteringAlgorithm::Stride => self.write_u8(0),
            ClusteringAlgorithm::KMeansPlusPlus => self.write_u8(1),
        }
        match config.balance_constraint {
            Some(balance) => {
                self.write_bool(true);
                self.write_f32(balance.max_imbalance_ratio);
            },
            None => self.write_bool(false),
        }
    }

    const fn finish(self) -> u64 {
        self.state
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ready_state_fingerprint_changes_with_persisted_state_inputs() {
        let base = DfrrKernelConfig::default();
        let changed_neighbors = DfrrKernelConfig {
            graph_config: DfrrConfig {
                max_neighbors: base.graph_config.max_neighbors + 1,
                ..base.graph_config
            },
            ..base
        };
        let changed_clusters = DfrrKernelConfig {
            clustering: ClusteringConfig {
                cluster_count: ClusterCount::try_from(16).unwrap_or(ClusterCount::DEFAULT),
                ..base.clustering
            },
            ..base
        };

        assert_ne!(
            base.ready_state_config_fingerprint(),
            changed_neighbors.ready_state_config_fingerprint()
        );
        assert_ne!(
            base.ready_state_config_fingerprint(),
            changed_clusters.ready_state_config_fingerprint()
        );
    }

    #[test]
    fn ready_state_fingerprint_ignores_runtime_only_knobs() {
        let base = DfrrKernelConfig::default();
        let changed_loop = DfrrKernelConfig {
            loop_config: DfrrLoopConfig {
                ef_search: EfSearch::try_from(128).unwrap_or(EfSearch::DEFAULT),
                ..base.loop_config
            },
            ..base
        };
        let changed_runtime_path = DfrrKernelConfig {
            vector_runtime_path: DfrrVectorRuntimePathKind::LegacyVectorIndexV0,
            ..base
        };
        let changed_shadow_pq = DfrrKernelConfig {
            shadow_pq: Some(crate::pq::config::ShadowPQConfig {
                enabled: true,
                sample_rate: 1.0,
                codebook: crate::pq::config::PQConfig {
                    n_sub: 1,
                    n_centroids: 2,
                    min_training_vectors: 2,
                    sub_dim: 2,
                },
                seed: 42,
            }),
            ..base
        };

        assert_eq!(
            base.ready_state_config_fingerprint(),
            changed_loop.ready_state_config_fingerprint()
        );
        assert_eq!(
            base.ready_state_config_fingerprint(),
            changed_runtime_path.ready_state_config_fingerprint()
        );
        assert_eq!(
            base.ready_state_config_fingerprint(),
            changed_shadow_pq.ready_state_config_fingerprint()
        );
        let changed_landmark = DfrrKernelConfig {
            landmark: Some(crate::dfrr::landmarks::LandmarkConfig {
                enabled: true,
                n_landmarks: 8,
            }),
            ..base
        };
        assert_eq!(
            base.ready_state_config_fingerprint(),
            changed_landmark.ready_state_config_fingerprint()
        );

        let changed_pq_bound = DfrrKernelConfig {
            pq_bound: Some(PQBoundConfig {
                enabled: true,
                safety_margin: 0.8,
                landmark: crate::dfrr::landmarks::LandmarkConfig::default(),
            }),
            ..base
        };
        assert_eq!(
            base.ready_state_config_fingerprint(),
            changed_pq_bound.ready_state_config_fingerprint()
        );
    }

    #[test]
    fn effective_landmark_config_prefers_top_level_field() {
        let config = DfrrKernelConfig {
            landmark: Some(crate::dfrr::landmarks::LandmarkConfig {
                enabled: true,
                n_landmarks: 6,
            }),
            pq_bound: Some(PQBoundConfig {
                enabled: true,
                safety_margin: 1.0,
                landmark: crate::dfrr::landmarks::LandmarkConfig {
                    enabled: true,
                    n_landmarks: 20,
                },
            }),
            ..DfrrKernelConfig::default()
        };

        assert_eq!(
            config.effective_landmark_config(),
            Some(crate::dfrr::landmarks::LandmarkConfig {
                enabled: true,
                n_landmarks: 6,
            })
        );
    }
}
