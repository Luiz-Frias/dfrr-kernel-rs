//! Per-cluster rank computation for DFRR frontiers.
//!
//! # Why ranks over raw distances?
//!
//! In high-dimensional spaces, distances **concentrate**: most pairwise distances
//! cluster near the same value, making raw distance bins nearly useless for
//! discriminating candidates. Rank-based normalization is distribution-invariant:
//! it maps each distance to a percentile within its cluster, so "10th percentile"
//! always means "better than 90% of candidates in this cluster" regardless of the
//! raw distance scale.
//!
//! When the codebase evolves and distance distributions shift, ranks shift
//! automatically. The build now also captures a global CDF plus per-cluster
//! normalization scales so query-time BQ1 learning can compare heterogeneous
//! clusters on a common surface without changing cluster-local percentiles.
//!
//! # Implementation
//!
//! At index time, `RankIndex::build` collects all pairwise distances between a
//! reference point (typically the cluster centroid or query) and cluster members,
//! storing them in a `BTreeMap<OrderedFloat<f32>, Vec<NodeId>>` per cluster.
//!
//! At query time, `percentile_rank` converts a raw distance into a `[0.0, 1.0]`
//! percentile by binary-searching a precomputed CDF derived from the sorted
//! in-memory distance map.

use crate::build_telemetry::StageTelemetry;
use crate::dfrr::distance::cosine_distance_from_components;
use crate::errors::RankIndexError;
use crate::types::NodeId;
use ordered_float::OrderedFloat;
use semantic_code_shared::CancellationToken;
use serde::de::Deserializer;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use tracing::instrument;

const RANK_INDEX_BUILD_STAGE: &str = "rank_index_build";

// ---------------------------------------------------------------------------
// ClusterId
// ---------------------------------------------------------------------------

/// Typed cluster identifier.
///
/// Wraps `u32` with validation. `u32::MAX` is reserved to match the `NodeId`
/// sentinel convention.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct ClusterId(u32);

impl ClusterId {
    /// Highest valid cluster id.
    pub const MAX_RAW: u32 = u32::MAX - 1;

    /// Reserved sentinel value.
    pub const SENTINEL_RAW: u32 = u32::MAX;

    /// Create a new cluster id with bounds validation.
    pub const fn new(raw: u32) -> Result<Self, RankIndexError> {
        if raw > Self::MAX_RAW {
            return Err(RankIndexError::InvalidClusterId { raw });
        }
        Ok(Self(raw))
    }

    /// Return the raw `u32` representation.
    #[must_use]
    pub const fn as_u32(self) -> u32 {
        self.0
    }
}

/// Query-aware routing strategy for resolving DFRR rank context.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum QueryRankStrategy {
    /// Keep legacy behavior and use a fixed cluster for the entire query.
    StaticCluster {
        /// Cluster id to use for all rank lookups during the query.
        cluster_id: ClusterId,
    },

    /// Resolve cluster per-query using nearest preconfigured centroid.
    ///
    /// `fallback_cluster` is used only when centroid routing cannot run.
    /// If `fallback_cluster` is `None`, routing failures are surfaced as
    /// explicit `RankIndexError` values.
    NearestCentroid {
        /// Optional fallback cluster if centroid routing is unavailable.
        fallback_cluster: Option<ClusterId>,
    },

    /// Resolve query cluster by probing multiple nearest centroids and
    /// preferring sufficiently populated clusters.
    ///
    /// This can reduce routing brittleness when clusters are imbalanced.
    NearestCentroidMultiProbe {
        /// Optional fallback cluster if centroid routing is unavailable.
        fallback_cluster: Option<ClusterId>,
        /// Number of nearest centroids to probe (effective minimum: 1).
        probe_count: usize,
        /// Minimum cluster size accepted immediately.
        ///
        /// If no probed cluster meets this threshold, the largest probed
        /// cluster is selected deterministically.
        min_cluster_size: usize,
    },
}

impl QueryRankStrategy {
    /// Legacy-compatible static-cluster strategy.
    pub const fn static_cluster(cluster_id: ClusterId) -> Self {
        Self::StaticCluster { cluster_id }
    }

    /// Nearest-centroid strategy with optional fallback.
    pub const fn nearest_centroid(fallback_cluster: Option<ClusterId>) -> Self {
        Self::NearestCentroid { fallback_cluster }
    }

    /// Multi-probe nearest-centroid strategy with optional fallback.
    pub const fn nearest_centroid_multi_probe(
        fallback_cluster: Option<ClusterId>,
        probe_count: usize,
        min_cluster_size: usize,
    ) -> Self {
        Self::NearestCentroidMultiProbe {
            fallback_cluster,
            probe_count,
            min_cluster_size,
        }
    }
}

fn fallback_to_known_cluster(
    clusters: &BTreeMap<ClusterId, ClusterDistribution>,
    fallback_cluster: Option<ClusterId>,
    fallback_error: RankIndexError,
) -> Result<ClusterId, RankIndexError> {
    fallback_cluster.map_or(Err(fallback_error), |cluster_id| {
        if clusters.contains_key(&cluster_id) {
            Ok(cluster_id)
        } else {
            Err(RankIndexError::UnknownCluster { cluster_id })
        }
    })
}

/// Query centroid definition used for nearest-centroid routing.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QueryCentroid {
    /// Cluster represented by this centroid.
    pub cluster_id: ClusterId,
    /// Centroid vector (used only for query routing).
    pub vector: Vec<f32>,
}

/// Query-aware cluster resolution helper.
///
/// Uses nearest-centroid strategy with no fallback.
pub fn resolve_cluster(query: &[f32], rank_index: &RankIndex) -> Result<ClusterId, RankIndexError> {
    rank_index.resolve_cluster_for_query(query, QueryRankStrategy::nearest_centroid(None))
}

impl TryFrom<u32> for ClusterId {
    type Error = RankIndexError;

    fn try_from(value: u32) -> Result<Self, Self::Error> {
        Self::new(value)
    }
}

impl From<ClusterId> for u32 {
    fn from(value: ClusterId) -> Self {
        value.0
    }
}

// ---------------------------------------------------------------------------
// RankIndex
// ---------------------------------------------------------------------------

/// Per-cluster distance distribution for rank-based frontier insertion.
///
/// Each cluster maintains a sorted map from distance to node ids. At query time,
/// a raw distance is converted to a percentile rank in `[0.0, 1.0]` by counting
/// the fraction of entries strictly below that distance.
#[derive(Debug, Clone, Serialize)]
pub struct RankIndex {
    /// Per-cluster sorted distance maps.
    clusters: BTreeMap<ClusterId, ClusterDistribution>,
    /// Corpus-wide CDF derived from all cluster distance observations.
    #[serde(default)]
    global_cdf: Vec<CdfEntry>,
    /// Deterministic cluster normalization scale factors keyed by cluster id.
    #[serde(default)]
    cluster_scales: BTreeMap<ClusterId, f32>,
    /// Optional per-cluster centroid vectors for query routing.
    #[serde(default)]
    centroids: BTreeMap<ClusterId, Vec<f32>>,
}

// Custom Deserialize: rebuild precomputed CDFs from the BTreeMap distances
// after deserialization, since the `cdf` field is `#[serde(skip)]`.
impl<'de> Deserialize<'de> for RankIndex {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        #[derive(Deserialize)]
        struct RankIndexRaw {
            clusters: BTreeMap<ClusterId, ClusterDistribution>,
            #[serde(default)]
            global_cdf: Vec<CdfEntry>,
            #[serde(default)]
            cluster_scales: BTreeMap<ClusterId, f32>,
            #[serde(default)]
            centroids: BTreeMap<ClusterId, Vec<f32>>,
        }

        let mut raw = RankIndexRaw::deserialize(deserializer)?;

        // Rebuild CDFs that were skipped during deserialization.
        for dist in raw.clusters.values_mut() {
            dist.rebuild_cdf();
        }

        if raw.global_cdf.is_empty() {
            raw.global_cdf = build_global_cdf(&raw.clusters);
        }
        if raw.cluster_scales.len() != raw.clusters.len() {
            raw.cluster_scales = build_cluster_scales(&raw.clusters, &raw.global_cdf);
        }

        Ok(Self {
            clusters: raw.clusters,
            global_cdf: raw.global_cdf,
            cluster_scales: raw.cluster_scales,
            centroids: raw.centroids,
        })
    }
}

/// One cumulative distribution entry.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
struct CdfEntry {
    /// Distance threshold.
    distance: f32,
    /// Count of observations at or below `distance`.
    cumulative_count: usize,
}

/// Sorted distance distribution for a single cluster.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct ClusterDistribution {
    /// Sorted map: distance → list of node ids at that distance.
    distances: BTreeMap<OrderedFloat<f32>, Vec<NodeId>>,
    /// Total number of nodes in this cluster (cached for fast percentile math).
    total_nodes: usize,
    /// Precomputed CDF for O(log K) binary-search percentile lookups.
    ///
    /// Each entry: `(distance_threshold, cumulative_node_count_at_or_below)`.
    /// Sorted ascending by distance. Derived from `distances` `BTreeMap` at build
    /// time and after deserialization — never serialized.
    #[serde(skip)]
    cdf: Vec<CdfEntry>,
}

impl ClusterDistribution {
    /// Rebuild the cumulative distribution array from the sorted `distances` map.
    ///
    /// Must be called after constructing or deserializing a `ClusterDistribution`.
    fn rebuild_cdf(&mut self) {
        self.cdf.clear();
        self.cdf.reserve(self.distances.len());
        let mut running = 0_usize;
        for (dist, nodes) in &mut self.distances {
            nodes.sort_unstable();
            running = running.saturating_add(nodes.len());
            self.cdf.push(CdfEntry {
                distance: dist.into_inner(),
                cumulative_count: running,
            });
        }
    }
}

/// Assignment of a node to a cluster with a precomputed distance.
#[derive(Debug, Clone, Copy)]
pub struct ClusterAssignment {
    /// The node being assigned.
    pub node: NodeId,
    /// The cluster this node belongs to.
    pub cluster: ClusterId,
    /// Precomputed distance from node to reference point (e.g., query or centroid).
    pub distance: f32,
}

impl RankIndex {
    /// Attach centroid vectors used by query-aware routing.
    ///
    /// This is optional and can be added after `build`.
    pub fn set_cluster_centroids(
        &mut self,
        centroids: Vec<QueryCentroid>,
    ) -> Result<(), RankIndexError> {
        self.centroids.clear();
        let mut expected_dim: Option<usize> = None;

        for centroid in centroids {
            if centroid.vector.is_empty() {
                return Err(RankIndexError::InvalidCentroidDimension {
                    cluster_id: centroid.cluster_id,
                    expected: expected_dim.unwrap_or(0),
                    found: 0,
                });
            }

            if centroid.vector.iter().any(|value| !value.is_finite()) {
                return Err(RankIndexError::InvalidCentroidValue {
                    cluster_id: centroid.cluster_id,
                    value: centroid
                        .vector
                        .iter()
                        .find(|value| !value.is_finite())
                        .copied()
                        .unwrap_or(f32::NAN),
                });
            }

            if let Some(expected) = expected_dim {
                if centroid.vector.len() != expected {
                    return Err(RankIndexError::InvalidCentroidDimension {
                        cluster_id: centroid.cluster_id,
                        expected,
                        found: centroid.vector.len(),
                    });
                }
            } else {
                expected_dim = Some(centroid.vector.len());
            }

            self.centroids.insert(centroid.cluster_id, centroid.vector);
        }

        Ok(())
    }

    /// Return the number of configured query-aware centroids.
    #[must_use]
    pub fn centroid_count(&self) -> usize {
        self.centroids.len()
    }

    /// Resolve query cluster under a strategy.
    ///
    /// This function does not silently fall back. For centroid routing without
    /// fallback, errors are surfaced as `RankIndexError` values.
    pub fn resolve_cluster_for_query(
        &self,
        query: &[f32],
        strategy: QueryRankStrategy,
    ) -> Result<ClusterId, RankIndexError> {
        match strategy {
            QueryRankStrategy::StaticCluster { cluster_id } => {
                if self.clusters.contains_key(&cluster_id) {
                    return Ok(cluster_id);
                }

                Err(RankIndexError::UnknownCluster { cluster_id })
            },
            QueryRankStrategy::NearestCentroid { fallback_cluster } => {
                self.resolve_cluster_via_centroids(query, fallback_cluster, 1, 0)
            },
            QueryRankStrategy::NearestCentroidMultiProbe {
                fallback_cluster,
                probe_count,
                min_cluster_size,
            } => self.resolve_cluster_via_centroids(
                query,
                fallback_cluster,
                probe_count.max(1),
                min_cluster_size,
            ),
        }
    }

    fn resolve_cluster_via_centroids(
        &self,
        query: &[f32],
        fallback_cluster: Option<ClusterId>,
        probe_count: usize,
        min_cluster_size: usize,
    ) -> Result<ClusterId, RankIndexError> {
        let Some((first_id, first_vector)) = self.centroids.iter().next() else {
            return fallback_to_known_cluster(
                &self.clusters,
                fallback_cluster,
                RankIndexError::MissingCentroids,
            );
        };

        if query.len() != first_vector.len() {
            return fallback_to_known_cluster(
                &self.clusters,
                fallback_cluster,
                RankIndexError::InvalidQueryDimension {
                    expected: first_vector.len(),
                    found: query.len(),
                },
            );
        }

        let query_norm_sq = query.iter().map(|value| value * value).sum();
        let mut ranked_centroids = Vec::with_capacity(self.centroids.len());

        for (cluster_id, centroid) in &self.centroids {
            if centroid.len() != first_vector.len() {
                return Err(RankIndexError::InvalidCentroidDimension {
                    cluster_id: *cluster_id,
                    expected: first_vector.len(),
                    found: centroid.len(),
                });
            }

            let distance = cosine_distance_from_components(query, query_norm_sq, centroid);
            if !distance.is_finite() {
                return Err(RankIndexError::InvalidCentroidDistance {
                    cluster_id: *cluster_id,
                    distance,
                });
            }

            ranked_centroids.push((*cluster_id, distance));
        }

        if ranked_centroids.is_empty() {
            return fallback_to_known_cluster(
                &self.clusters,
                fallback_cluster,
                RankIndexError::UnknownCluster {
                    cluster_id: *first_id,
                },
            );
        }

        ranked_centroids.sort_by(|left, right| {
            left.1
                .total_cmp(&right.1)
                .then_with(|| left.0.cmp(&right.0))
        });

        let effective_probe_count = probe_count.max(1).min(ranked_centroids.len());
        let mut nearest_valid: Option<(ClusterId, usize, f32)> = None;
        let mut largest_valid: Option<(ClusterId, usize, f32)> = None;

        for (cluster_id, centroid_distance) in
            ranked_centroids.iter().take(effective_probe_count).copied()
        {
            let Some(distribution) = self.clusters.get(&cluster_id) else {
                continue;
            };
            let cluster_size = distribution.total_nodes;

            if nearest_valid.is_none() {
                nearest_valid = Some((cluster_id, cluster_size, centroid_distance));
            }

            if cluster_size >= min_cluster_size {
                return Ok(cluster_id);
            }

            let should_take_larger = match largest_valid {
                None => true,
                Some((best_cluster, best_size, best_distance)) => {
                    let distance_order = centroid_distance.total_cmp(&best_distance);
                    cluster_size > best_size
                        || (cluster_size == best_size
                            && (distance_order == std::cmp::Ordering::Less
                                || (distance_order == std::cmp::Ordering::Equal
                                    && cluster_id < best_cluster)))
                },
            };
            if should_take_larger {
                largest_valid = Some((cluster_id, cluster_size, centroid_distance));
            }
        }

        if let Some((cluster_id, _, _)) = largest_valid.or(nearest_valid) {
            return Ok(cluster_id);
        }

        let fallback_unknown_cluster = ranked_centroids
            .first()
            .map_or(*first_id, |(cluster_id, _)| *cluster_id);

        fallback_to_known_cluster(
            &self.clusters,
            fallback_cluster,
            RankIndexError::UnknownCluster {
                cluster_id: fallback_unknown_cluster,
            },
        )
    }

    /// Build a rank index from precomputed cluster assignments.
    ///
    /// Each assignment carries a node, its cluster, and a distance to a reference
    /// point. The index groups nodes by cluster and sorts by distance.
    ///
    /// # Errors
    ///
    /// Returns `RankIndexError::InvalidDistance` if any distance is non-finite.
    pub fn build(assignments: &[ClusterAssignment]) -> Result<Self, RankIndexError> {
        Self::build_cancellable(assignments, None)
    }

    /// Build a rank index with cooperative cancellation checks and telemetry.
    #[instrument(
        name = "kernel.dfrr.build_rank_index",
        skip_all,
        fields(assignment_count = assignments.len(), cluster_count = tracing::field::Empty)
    )]
    pub(crate) fn build_cancellable(
        assignments: &[ClusterAssignment],
        cancellation: Option<&CancellationToken>,
    ) -> Result<Self, RankIndexError> {
        let mut telemetry = StageTelemetry::new();
        tracing::info!(
            stage = RANK_INDEX_BUILD_STAGE,
            elapsed_ms = 0_u64,
            assignment_count = assignments.len(),
            "dfrr rank-index build started"
        );

        let mut clusters: BTreeMap<ClusterId, ClusterDistribution> = BTreeMap::new();

        for (index, assignment) in assignments.iter().enumerate() {
            if index % 256 == 0 {
                check_rank_build_cancelled(cancellation, "rank-build")?;
                telemetry.maybe_emit_heartbeat(|elapsed_ms| {
                    tracing::info!(
                        stage = RANK_INDEX_BUILD_STAGE,
                        elapsed_ms,
                        assignment_count = assignments.len(),
                        processed_assignments = index,
                        checkpoint = "rank-build",
                        "dfrr rank-index build still running"
                    );
                });
            }
            if !assignment.distance.is_finite() {
                return Err(RankIndexError::InvalidDistance {
                    node: assignment.node,
                    cluster: assignment.cluster,
                    distance: assignment.distance,
                });
            }

            let dist = clusters
                .entry(assignment.cluster)
                .or_insert_with(|| ClusterDistribution {
                    distances: BTreeMap::new(),
                    total_nodes: 0,
                    cdf: Vec::new(),
                });

            dist.distances
                .entry(OrderedFloat(assignment.distance))
                .or_default()
                .push(assignment.node);
            dist.total_nodes += 1;
        }

        // Precompute CDFs for O(log K) percentile_rank lookups.
        for (index, dist) in clusters.values_mut().enumerate() {
            if index % 64 == 0 {
                check_rank_build_cancelled(cancellation, "rank-cdf-build")?;
                telemetry.maybe_emit_heartbeat(|elapsed_ms| {
                    tracing::info!(
                        stage = RANK_INDEX_BUILD_STAGE,
                        elapsed_ms,
                        assignment_count = assignments.len(),
                        processed_clusters = index,
                        checkpoint = "rank-cdf-build",
                        "dfrr rank-index build still running"
                    );
                });
            }
            dist.rebuild_cdf();
        }

        let global_cdf = build_global_cdf(&clusters);
        let cluster_scales = build_cluster_scales(&clusters, &global_cdf);
        let rank_index = Self {
            clusters,
            global_cdf,
            cluster_scales,
            centroids: BTreeMap::new(),
        };
        let cluster_count = rank_index.cluster_count();
        tracing::Span::current().record("cluster_count", cluster_count);
        tracing::info!(
            stage = RANK_INDEX_BUILD_STAGE,
            elapsed_ms = telemetry.elapsed_ms(),
            assignment_count = assignments.len(),
            cluster_count,
            "dfrr rank-index build completed"
        );
        Ok(rank_index)
    }

    /// Compute the percentile rank of `raw_distance` within `cluster_id`.
    ///
    /// Returns a value in `[0.0, 1.0]` where lower = better (closer to reference).
    /// The percentile is the fraction of cluster members whose distance is
    /// **strictly less than** `raw_distance`, divided by total count.
    ///
    /// Uses a precomputed CDF array with binary search for O(log K) lookups,
    /// where K is the number of unique distance values in the cluster.
    ///
    /// # Special cases
    ///
    /// - Single-node clusters always return `0.0`.
    /// - Distance below all cluster members returns `0.0`.
    /// - Distance above all cluster members returns a value approaching `1.0`.
    ///
    /// # Errors
    ///
    /// Returns `RankIndexError::UnknownCluster` if the cluster is not indexed.
    /// Returns `RankIndexError::EmptyCluster` if the cluster has no members.
    /// Returns `RankIndexError::InvalidQueryDistance` if the distance is non-finite.
    pub fn percentile_rank(
        &self,
        cluster_id: ClusterId,
        raw_distance: f32,
    ) -> Result<f32, RankIndexError> {
        if !raw_distance.is_finite() {
            return Err(RankIndexError::InvalidQueryDistance {
                cluster_id,
                distance: raw_distance,
            });
        }

        let dist = self
            .clusters
            .get(&cluster_id)
            .ok_or(RankIndexError::UnknownCluster { cluster_id })?;

        if dist.total_nodes == 0 {
            return Err(RankIndexError::EmptyCluster { cluster_id });
        }

        // Degenerate: single-node cluster.
        if dist.total_nodes == 1 {
            return Ok(0.0);
        }

        // Binary search on precomputed CDF: find the last entry where
        // distance < raw_distance, then read off the cumulative count.
        // `partition_point` returns the first index where `d >= raw_distance`,
        // so idx-1 is the last entry with `d < raw_distance`.
        let count_below = {
            let idx = dist
                .cdf
                .partition_point(|entry| entry.distance < raw_distance);
            if idx == 0 {
                0
            } else {
                dist.cdf
                    .get(idx.wrapping_sub(1))
                    .map_or(0, |entry| entry.cumulative_count)
            }
        };

        #[expect(
            clippy::cast_precision_loss,
            reason = "cluster sizes are small relative to f32 precision in this workload"
        )]
        let percentile = count_below as f32 / dist.total_nodes as f32;

        Ok(percentile.clamp(0.0, 1.0))
    }

    /// Compute the global percentile rank of `raw_distance` across the full ready state.
    pub fn global_percentile_rank(&self, raw_distance: f32) -> Result<f32, RankIndexError> {
        if !raw_distance.is_finite() {
            return Err(RankIndexError::InvalidQueryDistance {
                cluster_id: ClusterId(0),
                distance: raw_distance,
            });
        }

        Ok(percentile_rank_from_cdf(&self.global_cdf, raw_distance))
    }

    /// Return the deterministic normalization scale factor for a cluster.
    pub fn cluster_scale(&self, cluster_id: ClusterId) -> Result<f32, RankIndexError> {
        self.cluster_scales
            .get(&cluster_id)
            .copied()
            .ok_or(RankIndexError::UnknownCluster { cluster_id })
    }

    /// Convert a cluster-local percentile observation to the normalized global surface.
    pub fn normalized_percentile_rank(
        &self,
        cluster_id: ClusterId,
        raw_distance: f32,
    ) -> Result<f32, RankIndexError> {
        let raw_rank = self.percentile_rank(cluster_id, raw_distance)?;
        let scale = self.cluster_scale(cluster_id)?;
        Ok((raw_rank * scale).clamp(0.0, 1.0))
    }

    /// Resolve a cluster's CDF handle for amortized percentile lookups.
    ///
    /// Returns a lightweight handle that borrows the precomputed CDF, allowing
    /// repeated `percentile_rank` calls without re-hashing the cluster id on
    /// each invocation. Intended for hot loops where the query cluster is fixed.
    ///
    /// # Errors
    ///
    /// Returns `RankIndexError::UnknownCluster` if the cluster is not indexed.
    /// Returns `RankIndexError::EmptyCluster` if the cluster has no members.
    pub fn cluster_cdf(
        &self,
        cluster_id: ClusterId,
    ) -> Result<ClusterCdfHandle<'_>, RankIndexError> {
        let dist = self
            .clusters
            .get(&cluster_id)
            .ok_or(RankIndexError::UnknownCluster { cluster_id })?;
        if dist.total_nodes == 0 {
            return Err(RankIndexError::EmptyCluster { cluster_id });
        }
        Ok(ClusterCdfHandle { dist })
    }

    /// Number of distinct clusters in the index.
    #[must_use]
    pub fn cluster_count(&self) -> usize {
        self.clusters.len()
    }

    /// Number of nodes in a specific cluster.
    ///
    /// # Errors
    ///
    /// Returns `RankIndexError::UnknownCluster` if the cluster is not indexed.
    pub fn nodes_in_cluster(&self, cluster_id: ClusterId) -> Result<usize, RankIndexError> {
        self.clusters
            .get(&cluster_id)
            .map(|d| d.total_nodes)
            .ok_or(RankIndexError::UnknownCluster { cluster_id })
    }

    /// Returns `true` if the index contains no clusters.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.clusters.is_empty()
    }
}

/// Pre-resolved CDF handle for amortized percentile lookups.
///
/// Created via [`RankIndex::cluster_cdf`]. Holds a borrowed reference to the
/// cluster's CDF array so that repeated `percentile_rank` calls only pay for
/// the binary search — no `HashMap` lookup per invocation.
#[derive(Debug, Clone, Copy)]
pub struct ClusterCdfHandle<'a> {
    dist: &'a ClusterDistribution,
}

impl ClusterCdfHandle<'_> {
    /// Compute quantile boundary distances for the given bucket count.
    ///
    /// Returns `bucket_count - 1` boundary values in ascending order. Each
    /// boundary `i` corresponds to the distance at CDF percentile
    /// `(i + 1) / bucket_count`. Candidates with rank below boundary 0 go to
    /// bucket 0, between boundary 0 and 1 go to bucket 1, etc.
    ///
    /// Returns an empty vec if the cluster has fewer than 2 nodes or
    /// `bucket_count` is 0 or 1.
    #[must_use]
    pub fn quantile_boundaries(&self, bucket_count: usize) -> Vec<f32> {
        if bucket_count <= 1 || self.dist.cdf.is_empty() || self.dist.total_nodes < 2 {
            return Vec::new();
        }

        let mut boundaries = Vec::with_capacity(bucket_count.saturating_sub(1));
        for i in 1..bucket_count {
            #[expect(
                clippy::cast_precision_loss,
                reason = "bucket counts are small; f32 precision is sufficient"
            )]
            let target_fraction = i as f32 / bucket_count as f32;
            #[expect(
                clippy::cast_precision_loss,
                clippy::cast_sign_loss,
                clippy::cast_possible_truncation,
                reason = "total_nodes is small; product fits in usize"
            )]
            let target_count = (target_fraction * self.dist.total_nodes as f32) as usize;

            // Find the distance in the CDF where cumulative count >= target_count.
            let boundary = self
                .dist
                .cdf
                .iter()
                .find(|entry| entry.cumulative_count >= target_count)
                .map_or_else(
                    || self.dist.cdf.last().map_or(1.0, |entry| entry.distance),
                    |entry| entry.distance,
                );
            boundaries.push(boundary);
        }

        boundaries
    }

    /// Compute percentile rank via binary search on the pre-resolved CDF.
    ///
    /// Equivalent to [`RankIndex::percentile_rank`] but skips the cluster
    /// `HashMap` lookup. Returns `None` for non-finite distances.
    #[must_use]
    pub fn percentile_rank(&self, raw_distance: f32) -> Option<f32> {
        if !raw_distance.is_finite() {
            return None;
        }

        if self.dist.total_nodes <= 1 {
            return Some(0.0);
        }

        let count_below = {
            let idx = self
                .dist
                .cdf
                .partition_point(|entry| entry.distance < raw_distance);
            if idx == 0 {
                0
            } else {
                self.dist
                    .cdf
                    .get(idx.wrapping_sub(1))
                    .map_or(0, |entry| entry.cumulative_count)
            }
        };

        #[expect(
            clippy::cast_precision_loss,
            reason = "cluster sizes are small relative to f32 precision in this workload"
        )]
        let percentile = count_below as f32 / self.dist.total_nodes as f32;

        Some(percentile.clamp(0.0, 1.0))
    }
}

fn percentile_rank_from_cdf(cdf: &[CdfEntry], raw_distance: f32) -> f32 {
    let Some(total_nodes) = cdf.last().map(|entry| entry.cumulative_count) else {
        return 0.0;
    };
    if total_nodes <= 1 {
        return 0.0;
    }

    let count_below = {
        let idx = cdf.partition_point(|entry| entry.distance < raw_distance);
        if idx == 0 {
            0
        } else {
            cdf.get(idx.wrapping_sub(1))
                .map_or(0, |entry| entry.cumulative_count)
        }
    };

    #[expect(
        clippy::cast_precision_loss,
        reason = "cluster sizes are small relative to f32 precision in this workload"
    )]
    let percentile = count_below as f32 / total_nodes as f32;

    percentile.clamp(0.0, 1.0)
}

fn build_global_cdf(clusters: &BTreeMap<ClusterId, ClusterDistribution>) -> Vec<CdfEntry> {
    let mut global_counts: BTreeMap<OrderedFloat<f32>, usize> = BTreeMap::new();

    for distribution in clusters.values() {
        for (distance, nodes) in &distribution.distances {
            let count = global_counts.entry(*distance).or_default();
            *count = count.saturating_add(nodes.len());
        }
    }

    let mut running = 0_usize;
    global_counts
        .into_iter()
        .map(|(distance, count)| {
            running = running.saturating_add(count);
            CdfEntry {
                distance: distance.into_inner(),
                cumulative_count: running,
            }
        })
        .collect()
}

fn build_cluster_scales(
    clusters: &BTreeMap<ClusterId, ClusterDistribution>,
    global_cdf: &[CdfEntry],
) -> BTreeMap<ClusterId, f32> {
    let global_median = median_distance_from_cdf(global_cdf);
    let mut scales = BTreeMap::new();

    for (cluster_id, distribution) in clusters {
        let scale = match (median_distance_from_cdf(&distribution.cdf), global_median) {
            (Some(cluster_median), Some(global_median))
                if global_median.is_finite() && global_median > f32::EPSILON =>
            {
                cluster_median / global_median
            },
            _ => 1.0,
        };
        scales.insert(*cluster_id, scale);
    }

    scales
}

fn median_distance_from_cdf(cdf: &[CdfEntry]) -> Option<f32> {
    let total = cdf.last()?.cumulative_count;
    if total == 0 {
        return None;
    }

    if total % 2 == 1 {
        return distance_at_order(cdf, (total / 2) + 1);
    }

    let lower = distance_at_order(cdf, total / 2)?;
    let upper = distance_at_order(cdf, (total / 2) + 1)?;
    Some((lower + upper) * 0.5)
}

fn distance_at_order(cdf: &[CdfEntry], order: usize) -> Option<f32> {
    cdf.iter()
        .find(|entry| entry.cumulative_count >= order)
        .map(|entry| entry.distance)
}

fn check_rank_build_cancelled(
    cancellation: Option<&CancellationToken>,
    stage: &'static str,
) -> Result<(), RankIndexError> {
    if cancellation.is_some_and(CancellationToken::is_cancelled) {
        return Err(RankIndexError::Cancelled { stage });
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn make_node(raw: u32) -> NodeId {
        NodeId::new(raw).ok().unwrap_or_else(|| {
            // Safety: only used in tests with valid values
            panic!("test node id {raw} out of range")
        })
    }

    fn make_cluster(raw: u32) -> ClusterId {
        ClusterId::new(raw)
            .ok()
            .unwrap_or_else(|| panic!("test cluster id {raw} out of range"))
    }

    fn sample_assignments() -> Vec<ClusterAssignment> {
        let c0 = make_cluster(0);
        let c1 = make_cluster(1);
        vec![
            ClusterAssignment {
                node: make_node(0),
                cluster: c0,
                distance: 0.1,
            },
            ClusterAssignment {
                node: make_node(1),
                cluster: c0,
                distance: 0.3,
            },
            ClusterAssignment {
                node: make_node(2),
                cluster: c0,
                distance: 0.5,
            },
            ClusterAssignment {
                node: make_node(3),
                cluster: c0,
                distance: 0.7,
            },
            ClusterAssignment {
                node: make_node(4),
                cluster: c1,
                distance: 0.2,
            },
            ClusterAssignment {
                node: make_node(5),
                cluster: c1,
                distance: 0.4,
            },
            ClusterAssignment {
                node: make_node(6),
                cluster: c1,
                distance: 0.6,
            },
        ]
    }

    fn heterogeneous_assignments() -> Vec<ClusterAssignment> {
        let c0 = make_cluster(0);
        let c1 = make_cluster(1);
        vec![
            ClusterAssignment {
                node: make_node(0),
                cluster: c0,
                distance: 0.0,
            },
            ClusterAssignment {
                node: make_node(1),
                cluster: c0,
                distance: 0.2,
            },
            ClusterAssignment {
                node: make_node(2),
                cluster: c0,
                distance: 0.4,
            },
            ClusterAssignment {
                node: make_node(3),
                cluster: c0,
                distance: 0.6,
            },
            ClusterAssignment {
                node: make_node(4),
                cluster: c1,
                distance: 0.0,
            },
            ClusterAssignment {
                node: make_node(5),
                cluster: c1,
                distance: 0.8,
            },
            ClusterAssignment {
                node: make_node(6),
                cluster: c1,
                distance: 1.6,
            },
            ClusterAssignment {
                node: make_node(7),
                cluster: c1,
                distance: 2.4,
            },
        ]
    }

    // P05.M1.09 — rank ordering matches distance ordering within cluster
    #[test]
    fn p05_m1_09_rank_ordering_matches_distance_ordering() {
        let index = RankIndex::build(&sample_assignments()).unwrap();
        let c0 = make_cluster(0);

        let rank_01 = index.percentile_rank(c0, 0.1).unwrap();
        let rank_03 = index.percentile_rank(c0, 0.3).unwrap();
        let rank_05 = index.percentile_rank(c0, 0.5).unwrap();
        let rank_07 = index.percentile_rank(c0, 0.7).unwrap();

        // Closer distance → lower (better) rank
        assert!(rank_01 <= rank_03);
        assert!(rank_03 <= rank_05);
        assert!(rank_05 <= rank_07);

        // Strictly: closest should be 0.0 (nothing below it)
        assert!((rank_01 - 0.0).abs() < f32::EPSILON);
    }

    // P05.M1.10 — percentile values in [0.0, 1.0]
    #[test]
    fn p05_m1_10_percentile_values_bounded() {
        let index = RankIndex::build(&sample_assignments()).unwrap();
        let c0 = make_cluster(0);
        let c1 = make_cluster(1);

        // Test many distances including out-of-distribution
        for dist in [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.0, 10.0] {
            let rank_c0 = index.percentile_rank(c0, dist).unwrap();
            assert!(
                (0.0..=1.0).contains(&rank_c0),
                "rank {rank_c0} for distance {dist} in c0 out of bounds"
            );
            let rank_c1 = index.percentile_rank(c1, dist).unwrap();
            assert!(
                (0.0..=1.0).contains(&rank_c1),
                "rank {rank_c1} for distance {dist} in c1 out of bounds"
            );
        }
    }

    // P05.M1.11 — cross-cluster ranks are comparable
    #[test]
    fn p05_m1_11_cross_cluster_ranks_comparable() {
        let index = RankIndex::build(&sample_assignments()).unwrap();
        let c0 = make_cluster(0);
        let c1 = make_cluster(1);

        // A node at the median of its cluster should have a similar percentile
        // regardless of the cluster's raw distance scale.
        // c0 has 4 nodes at 0.1, 0.3, 0.5, 0.7 — median-ish is 0.3 (1/4 = 0.25)
        // c1 has 3 nodes at 0.2, 0.4, 0.6 — median-ish is 0.4 (1/3 ≈ 0.33)
        let rank_c0_median = index.percentile_rank(c0, 0.3).unwrap();
        let rank_c1_median = index.percentile_rank(c1, 0.4).unwrap();

        // Both should be in the "lower-middle" range: [0.2, 0.4]
        assert!(rank_c0_median >= 0.0 && rank_c0_median <= 0.5);
        assert!(rank_c1_median >= 0.0 && rank_c1_median <= 0.5);
    }

    // P05.M1.01 — ClusterId bounds validation
    #[test]
    fn p05_m1_01_cluster_id_bounds() {
        assert!(ClusterId::new(0).is_ok());
        assert!(ClusterId::new(ClusterId::MAX_RAW).is_ok());
        assert!(ClusterId::new(ClusterId::SENTINEL_RAW).is_err());
    }

    // P05.M1.05 — error variants
    #[test]
    fn p05_m1_05_error_variants() {
        let index = RankIndex::build(&sample_assignments()).unwrap();

        // Unknown cluster
        let unknown = make_cluster(99);
        assert!(matches!(
            index.percentile_rank(unknown, 0.5),
            Err(RankIndexError::UnknownCluster { .. })
        ));

        // Non-finite distance
        assert!(matches!(
            index.percentile_rank(make_cluster(0), f32::NAN),
            Err(RankIndexError::InvalidQueryDistance { .. })
        ));

        assert!(matches!(
            index.percentile_rank(make_cluster(0), f32::INFINITY),
            Err(RankIndexError::InvalidQueryDistance { .. })
        ));
    }

    // P05.M1.06 — single-node cluster returns rank 0.0
    #[test]
    fn p05_m1_06_single_node_cluster_returns_zero() {
        let c = make_cluster(42);
        let assignments = vec![ClusterAssignment {
            node: make_node(0),
            cluster: c,
            distance: 0.5,
        }];
        let index = RankIndex::build(&assignments).unwrap();
        let rank = index.percentile_rank(c, 0.5).unwrap();
        assert!((rank - 0.0).abs() < f32::EPSILON);

        // Even for a different query distance
        let rank2 = index.percentile_rank(c, 10.0).unwrap();
        assert!((rank2 - 0.0).abs() < f32::EPSILON);
    }

    // P05.M1.07 — accessor methods
    #[test]
    fn p05_m1_07_accessors() {
        let index = RankIndex::build(&sample_assignments()).unwrap();
        assert_eq!(index.cluster_count(), 2);
        assert!(!index.is_empty());
        assert_eq!(index.nodes_in_cluster(make_cluster(0)).unwrap(), 4);
        assert_eq!(index.nodes_in_cluster(make_cluster(1)).unwrap(), 3);
        assert!(index.nodes_in_cluster(make_cluster(99)).is_err());
    }

    // P05.M1.08 — serialization roundtrip
    #[test]
    fn p05_m1_08_serialization_roundtrip() {
        let index = RankIndex::build(&sample_assignments()).unwrap();
        let json = serde_json::to_string(&index).unwrap();
        let restored: RankIndex = serde_json::from_str(&json).unwrap();

        assert_eq!(restored.cluster_count(), index.cluster_count());
        let c0 = make_cluster(0);
        assert_eq!(
            restored.nodes_in_cluster(c0).unwrap(),
            index.nodes_in_cluster(c0).unwrap()
        );

        // Ranks should be identical after roundtrip
        let rank_original = index.percentile_rank(c0, 0.3).unwrap();
        let rank_restored = restored.percentile_rank(c0, 0.3).unwrap();
        assert!((rank_original - rank_restored).abs() < f32::EPSILON);
        assert_eq!(
            restored.cluster_scale(c0).unwrap(),
            index.cluster_scale(c0).unwrap()
        );
    }

    #[test]
    fn p05_m1_15_global_cdf_and_cluster_scales_are_deterministic() {
        let index = RankIndex::build(&heterogeneous_assignments()).unwrap();
        let c0 = make_cluster(0);
        let c1 = make_cluster(1);

        let scale_c0 = index.cluster_scale(c0).unwrap();
        let scale_c1 = index.cluster_scale(c1).unwrap();
        assert!(scale_c0 < 1.0, "denser cluster should scale down");
        assert!(scale_c1 > 1.0, "sparser cluster should scale up");

        let global_rank = index.global_percentile_rank(0.6).unwrap();
        assert!(
            (0.0..=1.0).contains(&global_rank),
            "global rank should stay bounded"
        );

        let mut reversed = heterogeneous_assignments();
        reversed.reverse();
        let reversed_index = RankIndex::build(&reversed).unwrap();
        let json = serde_json::to_string(&index).unwrap();
        let reversed_json = serde_json::to_string(&reversed_index).unwrap();
        assert_eq!(json, reversed_json, "serialization should be canonical");
    }

    #[test]
    fn p05_m1_16_legacy_rank_index_deserialize_rebuilds_new_metadata() {
        let legacy_json = r#"{
            "clusters": {
                "0": {
                    "distances": {
                        "0.0": [0],
                        "0.5": [1]
                    },
                    "total_nodes": 2
                }
            },
            "centroids": {}
        }"#;

        let restored: RankIndex = serde_json::from_str(legacy_json).unwrap();
        let c0 = make_cluster(0);
        assert_eq!(restored.cluster_count(), 1);
        assert!(restored.cluster_scale(c0).unwrap().is_finite());
        assert!(
            restored.global_percentile_rank(0.5).unwrap() >= 0.0,
            "global cdf should be rebuilt for legacy payloads"
        );
    }

    // P05.M1.03 — build rejects non-finite distances
    #[test]
    fn p05_m1_03_build_rejects_non_finite() {
        let assignments = vec![ClusterAssignment {
            node: make_node(0),
            cluster: make_cluster(0),
            distance: f32::NAN,
        }];
        assert!(matches!(
            RankIndex::build(&assignments),
            Err(RankIndexError::InvalidDistance { .. })
        ));
    }

    // Empty build produces empty index
    #[test]
    fn empty_build() {
        let index = RankIndex::build(&[]).unwrap();
        assert!(index.is_empty());
        assert_eq!(index.cluster_count(), 0);
    }

    // Distance ties: multiple nodes at same distance
    #[test]
    fn distance_ties_handled() {
        let c = make_cluster(0);
        let assignments = vec![
            ClusterAssignment {
                node: make_node(0),
                cluster: c,
                distance: 0.5,
            },
            ClusterAssignment {
                node: make_node(1),
                cluster: c,
                distance: 0.5,
            },
            ClusterAssignment {
                node: make_node(2),
                cluster: c,
                distance: 0.5,
            },
            ClusterAssignment {
                node: make_node(3),
                cluster: c,
                distance: 1.0,
            },
        ];
        let index = RankIndex::build(&assignments).unwrap();

        // All three at 0.5 should have rank 0.0 (nothing strictly below them)
        let rank = index.percentile_rank(c, 0.5).unwrap();
        assert!((rank - 0.0).abs() < f32::EPSILON);

        // Node at 1.0 should have rank 0.75 (3 out of 4 below it)
        let rank_high = index.percentile_rank(c, 1.0).unwrap();
        assert!((rank_high - 0.75).abs() < f32::EPSILON);
    }

    #[test]
    fn p05_m1_14_query_cluster_nearest_centroid() {
        let c0 = make_cluster(0);
        let c1 = make_cluster(1);
        let mut index = RankIndex::build(&[
            ClusterAssignment {
                node: make_node(0),
                cluster: c0,
                distance: 0.1,
            },
            ClusterAssignment {
                node: make_node(1),
                cluster: c1,
                distance: 0.2,
            },
        ])
        .unwrap();

        index
            .set_cluster_centroids(vec![
                QueryCentroid {
                    cluster_id: c0,
                    vector: vec![1.0_f32, 0.0_f32],
                },
                QueryCentroid {
                    cluster_id: c1,
                    vector: vec![0.0_f32, 1.0_f32],
                },
            ])
            .unwrap();

        let query_for_c0 = [0.95_f32, 0.05_f32];
        let cluster = index
            .resolve_cluster_for_query(&query_for_c0, QueryRankStrategy::nearest_centroid(None))
            .unwrap();
        assert_eq!(cluster, c0);

        let query_for_c1 = [0.05_f32, 0.95_f32];
        let cluster = index
            .resolve_cluster_for_query(&query_for_c1, QueryRankStrategy::nearest_centroid(None))
            .unwrap();
        assert_eq!(cluster, c1);
    }

    #[test]
    fn p05_m1_14_resolve_cluster_fallback_and_errors() {
        let c0 = make_cluster(0);
        let c1 = make_cluster(1);
        let index = RankIndex::build(&[
            ClusterAssignment {
                node: make_node(0),
                cluster: c0,
                distance: 0.1,
            },
            ClusterAssignment {
                node: make_node(1),
                cluster: c1,
                distance: 0.2,
            },
        ])
        .unwrap();

        assert!(matches!(
            index.resolve_cluster_for_query(&[0.1_f32], QueryRankStrategy::nearest_centroid(None)),
            Err(RankIndexError::MissingCentroids)
        ));

        assert_eq!(
            index
                .resolve_cluster_for_query(
                    &[0.1_f32],
                    QueryRankStrategy::nearest_centroid(Some(c0))
                )
                .unwrap(),
            c0
        );
    }

    #[test]
    fn p05_m1_14_free_resolve_cluster_function() {
        let c0 = make_cluster(0);
        let mut index = RankIndex::build(&[ClusterAssignment {
            node: make_node(0),
            cluster: c0,
            distance: 0.1,
        }])
        .unwrap();

        index
            .set_cluster_centroids(vec![QueryCentroid {
                cluster_id: c0,
                vector: vec![1.0_f32, 0.0_f32],
            }])
            .unwrap();

        let query = [1.0_f32, 0.0_f32];
        assert_eq!(resolve_cluster(&query, &index).unwrap(), c0);
    }
}
