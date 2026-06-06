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
use crate::dfrr::distance::cosine_distance_precomputed;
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
    /// Per-cluster OT-based quantile transport tables for cross-cluster normalization.
    ///
    /// Each table maps cluster-local percentile ranks to the global percentile
    /// surface via `T_k(r) = F_global(F_k⁻¹(r))`. Replaces the older scalar
    /// `cluster_scales` median-ratio approach with a full distributional mapping.
    #[serde(default)]
    cluster_transport: BTreeMap<ClusterId, QuantileTransportTable>,
    /// Optional per-cluster centroid vectors for query routing.
    #[serde(default)]
    centroids: BTreeMap<ClusterId, Vec<f32>>,
    /// Pre-normalized per-cluster centroid vectors for query-time hot paths.
    #[serde(skip)]
    normalized_centroids: BTreeMap<ClusterId, Vec<f32>>,
    /// Reverse map: `NodeId → ClusterId`. Indexed by `node.as_u32() as usize`.
    /// Built at index time from cluster assignments. Enables O(1) cluster lookup
    /// per candidate during search (used by cone angular gate).
    /// `None` entries represent node IDs with no cluster assignment (gaps).
    #[serde(skip)]
    node_clusters: Vec<Option<ClusterId>>,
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
            /// Legacy field — accepted for backward-compatible deserialization
            /// but not used when `cluster_transport` is present.
            #[serde(default, rename = "cluster_scales")]
            _cluster_scales: BTreeMap<ClusterId, f32>,
            /// OT-based transport tables (preferred over `cluster_scales`).
            #[serde(default)]
            cluster_transport: BTreeMap<ClusterId, QuantileTransportTable>,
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

        // Rebuild transport tables if absent (backward compat with old snapshots).
        if raw.cluster_transport.len() == raw.clusters.len() {
            for table in raw.cluster_transport.values_mut() {
                let resolution = resolution_for_entry_count(table.entries.len());
                smooth_transport_entries(&mut table.entries, resolution);
            }
        } else {
            raw.cluster_transport = build_cluster_transport(
                &raw.clusters,
                &raw.global_cdf,
                TransportResolution::default(),
            );
        }

        let node_clusters = build_node_cluster_map(&raw.clusters);
        let normalized_centroids = build_normalized_centroids(&raw.centroids);
        Ok(Self {
            clusters: raw.clusters,
            global_cdf: raw.global_cdf,
            cluster_transport: raw.cluster_transport,
            centroids: raw.centroids,
            normalized_centroids,
            node_clusters,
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

// ---------------------------------------------------------------------------
// Quantile Transport (OT-based cross-cluster normalization)
// ---------------------------------------------------------------------------

/// Resolution of the quantile transport table used for cross-cluster normalization.
///
/// Higher resolution captures more distributional shape at the cost of slightly
/// larger serialized metadata. The default (`Balanced`) is sufficient for most
/// corpus geometries.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TransportResolution {
    /// 201 entries (0.5% steps) — maximum fidelity.
    Fine,
    /// 101 entries (1% steps) — default.
    #[default]
    Balanced,
    /// 51 entries (2% steps) — minimal footprint.
    Coarse,
}

impl TransportResolution {
    /// Number of quantile grid points for this resolution.
    #[must_use]
    pub const fn entry_count(self) -> usize {
        match self {
            Self::Fine => 201,
            Self::Balanced => 101,
            Self::Coarse => 51,
        }
    }
}

/// Single entry in a quantile transport table.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
struct QuantileMapEntry {
    /// Cluster-local quantile in `[0.0, 1.0]`.
    cluster_quantile: f32,
    /// Corresponding global quantile in `[0.0, 1.0]`.
    global_quantile: f32,
    /// Gaussian-smoothed global quantile used for transport-regularized lookup.
    #[serde(default)]
    smoothed_global_quantile: f32,
    /// Signed residual between exact OT and smoothed transport.
    ///
    /// Negative values mean the exact OT map is more optimistic (lower/better)
    /// than the smoothed transport surface at this quantile.
    #[serde(default)]
    witness_residual: f32,
}

/// Pre-computed optimal transport map from cluster-local to global percentile space.
///
/// For 1D distributions the optimal transport map is the quantile function
/// composition `T_k(r) = F_global(F_k⁻¹(r))`:
///
/// 1. Given a cluster-local rank `r`, invert the cluster CDF to find the raw
///    distance: `d = F_k⁻¹(r)`.
/// 2. Evaluate the global CDF at that distance: `r_global = F_global(d)`.
///
/// The table samples this function at regular quantile intervals so that
/// query-time normalization is a binary search plus linear interpolation —
/// `O(log resolution)`, typically 7 comparisons for 101 entries.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct QuantileTransportTable {
    entries: Vec<QuantileMapEntry>,
}

impl QuantileTransportTable {
    /// Normalize a cluster-local rank to the global percentile surface.
    ///
    /// Uses binary search + linear interpolation on the pre-computed transport
    /// map. Returns the input unchanged if the table is empty (identity fallback).
    #[must_use]
    pub fn normalize(&self, raw_rank: f32) -> f32 {
        if self.entries.is_empty() {
            return raw_rank;
        }
        let clamped = raw_rank.clamp(0.0, 1.0);

        // Binary search for the first entry whose cluster_quantile >= clamped.
        let pos = self
            .entries
            .partition_point(|e| e.cluster_quantile < clamped);

        if pos == 0 {
            return self.entries.first().map_or(clamped, |e| e.global_quantile);
        }

        let Some(hi) = self.entries.get(pos) else {
            return self.entries.last().map_or(clamped, |e| e.global_quantile);
        };

        let Some(lo) = self.entries.get(pos - 1) else {
            return hi.global_quantile;
        };

        let span = hi.cluster_quantile - lo.cluster_quantile;
        if span < f32::EPSILON {
            return hi.global_quantile;
        }

        let t = (clamped - lo.cluster_quantile) / span;
        let result = lo.global_quantile + t * (hi.global_quantile - lo.global_quantile);
        result.clamp(0.0, 1.0)
    }

    /// Normalize a cluster-local rank using the smoothed transport surface.
    #[must_use]
    pub fn normalize_smoothed(&self, raw_rank: f32) -> f32 {
        if self.entries.is_empty() {
            return raw_rank;
        }
        let clamped = raw_rank.clamp(0.0, 1.0);
        let pos = self
            .entries
            .partition_point(|e| e.cluster_quantile < clamped);
        if pos == 0 {
            return self
                .entries
                .first()
                .map_or(clamped, |e| e.smoothed_global_quantile);
        }
        let Some(hi) = self.entries.get(pos) else {
            return self
                .entries
                .last()
                .map_or(clamped, |e| e.smoothed_global_quantile);
        };
        let Some(lo) = self.entries.get(pos - 1) else {
            return hi.smoothed_global_quantile;
        };
        let span = hi.cluster_quantile - lo.cluster_quantile;
        if span < f32::EPSILON {
            return hi.smoothed_global_quantile;
        }
        let t = (clamped - lo.cluster_quantile) / span;
        let result = lo.smoothed_global_quantile
            + t * (hi.smoothed_global_quantile - lo.smoothed_global_quantile);
        result.clamp(0.0, 1.0)
    }

    /// Interpolate the witness residual at a cluster-local rank.
    #[must_use]
    pub fn witness_residual(&self, raw_rank: f32) -> f32 {
        if self.entries.is_empty() {
            return 0.0;
        }
        let clamped = raw_rank.clamp(0.0, 1.0);
        let pos = self
            .entries
            .partition_point(|e| e.cluster_quantile < clamped);
        if pos == 0 {
            return self.entries.first().map_or(0.0, |e| e.witness_residual);
        }
        let Some(hi) = self.entries.get(pos) else {
            return self.entries.last().map_or(0.0, |e| e.witness_residual);
        };
        let Some(lo) = self.entries.get(pos - 1) else {
            return hi.witness_residual;
        };
        let span = hi.cluster_quantile - lo.cluster_quantile;
        if span < f32::EPSILON {
            return hi.witness_residual;
        }
        let t = (clamped - lo.cluster_quantile) / span;
        lo.witness_residual + t * (hi.witness_residual - lo.witness_residual)
    }

    /// Returns `true` if the table has no entries.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Number of entries in the table.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.entries.len()
    }
}

const fn smoothing_sigma_for_resolution(resolution: TransportResolution) -> f32 {
    match resolution {
        TransportResolution::Fine => 0.015,
        TransportResolution::Balanced => 0.03,
        TransportResolution::Coarse => 0.06,
    }
}

const fn resolution_for_entry_count(entry_count: usize) -> TransportResolution {
    match entry_count {
        201 => TransportResolution::Fine,
        51 => TransportResolution::Coarse,
        _ => TransportResolution::Balanced,
    }
}

fn smooth_transport_entries(entries: &mut [QuantileMapEntry], resolution: TransportResolution) {
    if entries.is_empty() {
        return;
    }
    let sigma = smoothing_sigma_for_resolution(resolution);
    let two_sigma_sq = 2.0 * sigma * sigma;

    let cluster_quantiles = entries
        .iter()
        .map(|entry| entry.cluster_quantile)
        .collect::<Vec<_>>();
    let raw_quantiles = entries
        .iter()
        .map(|entry| entry.global_quantile)
        .collect::<Vec<_>>();
    for (idx, entry) in entries.iter_mut().enumerate() {
        let q_i = entry.cluster_quantile;
        let mut weighted_sum = 0.0_f32;
        let mut total_weight = 0.0_f32;
        for (cluster_quantile, raw) in cluster_quantiles.iter().zip(raw_quantiles.iter()) {
            let delta = q_i - *cluster_quantile;
            let weight = (-(delta * delta) / two_sigma_sq).exp();
            weighted_sum += weight * *raw;
            total_weight += weight;
        }
        let smoothed = if total_weight > f32::EPSILON {
            weighted_sum / total_weight
        } else {
            entry.global_quantile
        };
        entry.smoothed_global_quantile = smoothed.clamp(0.0, 1.0);
        entry.witness_residual = entry.global_quantile - entry.smoothed_global_quantile;
        // preserve exact endpoints
        if idx == 0 || idx + 1 == raw_quantiles.len() {
            entry.smoothed_global_quantile = entry.global_quantile;
            entry.witness_residual = 0.0;
        }
    }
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
    /// Parallel PQ-distance CDF for percentile lookups when PQ UB overlay is active.
    ///
    /// Built via [`RankIndex::build_pq_cdf`] after PQ codebook training. Uses the
    /// same binary-search structure as `cdf` but populated from PQ approximate
    /// distances instead of true cosine distances. This enables
    /// `ClusterPercentile` ranking to compose with the PQ UB overlay — PQ distances
    /// are percentile-ranked against their own distribution, not the true-distance
    /// distribution.
    ///
    /// `None` when PQ data is not available.
    #[serde(skip)]
    pq_cdf: Option<Vec<CdfEntry>>,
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
        self.normalized_centroids = build_normalized_centroids(&self.centroids);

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
            let normalized = self
                .normalized_centroids
                .get(cluster_id)
                .unwrap_or(centroid);
            let distance = cosine_distance_precomputed(query, query_norm_sq, normalized, 1.0);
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
        Self::build_cancellable(assignments, None, TransportResolution::default())
    }

    /// Build a rank index with a specific transport table resolution.
    ///
    /// See [`TransportResolution`] for available granularities.
    pub fn build_with_resolution(
        assignments: &[ClusterAssignment],
        resolution: TransportResolution,
    ) -> Result<Self, RankIndexError> {
        Self::build_cancellable(assignments, None, resolution)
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
        resolution: TransportResolution,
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
                    pq_cdf: None,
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

        let node_clusters = build_node_cluster_map(&clusters);
        let global_cdf = build_global_cdf(&clusters);
        let cluster_transport = build_cluster_transport(&clusters, &global_cdf, resolution);
        let rank_index = Self {
            clusters,
            global_cdf,
            cluster_transport,
            centroids: BTreeMap::new(),
            normalized_centroids: BTreeMap::new(),
            node_clusters,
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

    /// Return the OT-based transport table for a cluster.
    ///
    /// The transport table maps cluster-local percentile ranks to the global
    /// percentile surface, capturing the full distributional shape — not just
    /// a scalar median ratio.
    pub fn cluster_transport_table(
        &self,
        cluster_id: ClusterId,
    ) -> Result<&QuantileTransportTable, RankIndexError> {
        self.cluster_transport
            .get(&cluster_id)
            .ok_or(RankIndexError::UnknownCluster { cluster_id })
    }

    /// Convert a cluster-local percentile observation to the normalized global surface.
    ///
    /// Uses the OT-based transport table to map the cluster-local percentile
    /// to a globally comparable value, capturing distributional shape beyond
    /// a simple median-ratio correction.
    ///
    /// For a scalar approximation (e.g., warm-start calibration), use
    /// `cluster_transport_table(id)?.normalize(0.5)` explicitly.
    pub fn normalized_percentile_rank(
        &self,
        cluster_id: ClusterId,
        raw_distance: f32,
    ) -> Result<f32, RankIndexError> {
        let raw_rank = self.percentile_rank(cluster_id, raw_distance)?;
        let table = self.cluster_transport_table(cluster_id)?;
        Ok(table.normalize(raw_rank))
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

    /// Build parallel PQ-distance CDFs for all clusters.
    ///
    /// For each cluster, computes PQ approximate distances for every member node
    /// using the provided `PQBound`, then builds a CDF from those distances.
    /// This enables `ClusterPercentile` ranking to compose with the PQ UB overlay:
    /// PQ distances are percentile-ranked against their own distribution.
    ///
    /// Cost: O(N × `n_sub`) where N is total node count — same order as PQ encoding.
    /// Called once at index time after PQ codebook training.
    pub fn build_pq_cdf(&mut self, pq_bound: &crate::dfrr::ub::PQBound) {
        use crate::dfrr::ub::UpperBound as _;

        // Build a query-independent distance table isn't possible since ADC needs
        // a query. Instead, compute PQ distances from each node to its cluster
        // centroid (or a representative). We use the centroid if available,
        // otherwise skip PQ CDF for clusters without centroids.
        for (&cluster_id, dist) in &mut self.clusters {
            let centroid = self.centroids.get(&cluster_id);
            let Some(centroid_vec) = centroid else {
                dist.pq_cdf = None;
                continue;
            };

            // Build distance table for centroid-as-query.
            let mut table = crate::dfrr::ub::PQDistanceTable::with_capacity(
                pq_bound.n_sub(),
                pq_bound.codebook().n_centroids(),
            );
            if table
                .fill_from_query(pq_bound.codebook(), centroid_vec)
                .is_err()
            {
                dist.pq_cdf = None;
                continue;
            }

            // Collect PQ distances for all nodes in this cluster.
            let mut pq_entries: BTreeMap<OrderedFloat<f32>, usize> = BTreeMap::new();
            for nodes in dist.distances.values() {
                for &node in nodes {
                    let pq_dist = pq_bound.approximate_distance(&table, node);
                    if pq_dist.is_finite() {
                        *pq_entries.entry(OrderedFloat(pq_dist)).or_insert(0) += 1;
                    }
                }
            }

            // Build CDF from PQ distances.
            let mut cdf = Vec::with_capacity(pq_entries.len());
            let mut running = 0_usize;
            for (pq_dist, count) in &pq_entries {
                running = running.saturating_add(*count);
                cdf.push(CdfEntry {
                    distance: pq_dist.into_inner(),
                    cumulative_count: running,
                });
            }
            dist.pq_cdf = Some(cdf);
        }
    }

    /// Borrow the per-cluster centroid map for cone-based angular pruning.
    #[must_use]
    pub const fn cluster_centroids(&self) -> &BTreeMap<ClusterId, Vec<f32>> {
        &self.centroids
    }

    /// Borrow the pre-normalized per-cluster centroid map for hot query paths.
    #[must_use]
    pub const fn normalized_cluster_centroids(&self) -> &BTreeMap<ClusterId, Vec<f32>> {
        &self.normalized_centroids
    }

    /// Whether PQ-distance CDFs have been built for at least one cluster.
    #[must_use]
    pub fn has_pq_cdf(&self) -> bool {
        self.clusters.values().any(|d| d.pq_cdf.is_some())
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

    /// Deterministic cluster-to-node groups in ascending `ClusterId` order.
    #[must_use]
    pub fn cluster_node_groups(&self) -> Vec<(ClusterId, Vec<NodeId>)> {
        self.clusters
            .iter()
            .map(|(&cluster_id, distribution)| {
                let mut nodes = Vec::with_capacity(distribution.total_nodes);
                for tied_nodes in distribution.distances.values() {
                    nodes.extend(tied_nodes.iter().copied());
                }
                (cluster_id, nodes)
            })
            .collect()
    }

    /// Look up which cluster a node belongs to. O(1) index lookup.
    ///
    /// Returns `None` if the node id is out of range (e.g., empty index).
    #[inline]
    #[must_use]
    pub fn cluster_for_node(&self, node: NodeId) -> Option<ClusterId> {
        self.node_clusters
            .get(node.as_u32() as usize)
            .copied()
            .flatten()
    }

    /// Borrow the node→cluster reverse map for threading into search contexts.
    #[must_use]
    pub fn node_cluster_map(&self) -> &[Option<ClusterId>] {
        &self.node_clusters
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

    /// Compute quantile boundary distances from the PQ-distance CDF.
    ///
    /// Returns `None` if no PQ CDF is available for this cluster.
    /// Same algorithm as [`quantile_boundaries`](Self::quantile_boundaries)
    /// but over the PQ-distance distribution instead of true-distance.
    #[must_use]
    pub fn quantile_boundaries_pq(&self, bucket_count: usize) -> Option<Vec<f32>> {
        let pq_cdf = self.dist.pq_cdf.as_ref()?;
        if bucket_count <= 1 || pq_cdf.is_empty() || self.dist.total_nodes < 2 {
            return Some(Vec::new());
        }

        // Use the PQ CDF's own support count as the denominator. `total_nodes`
        // counts all nodes in the cluster, but `pq_cdf` is built only from nodes
        // with finite PQ distances (non-finite entries are silently skipped in
        // `build_pq_cdf`). When any node lacks a finite PQ bound, the CDF's last
        // cumulative count is strictly less than `total_nodes`, so fractions
        // computed against `total_nodes` overshoot the CDF range and every
        // upper-quantile `find` misses, collapsing those boundaries to the same
        // fallback value (last entry distance). Using the actual CDF support keeps
        // every target count reachable.
        let pq_total = pq_cdf.last().map_or(0, |e| e.cumulative_count);
        if pq_total == 0 {
            return Some(Vec::new());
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
                reason = "pq_total is small; product fits in usize"
            )]
            let target_count = (target_fraction * pq_total as f32) as usize;

            let boundary = pq_cdf
                .iter()
                .find(|entry| entry.cumulative_count >= target_count)
                .map_or_else(
                    || pq_cdf.last().map_or(1.0, |entry| entry.distance),
                    |entry| entry.distance,
                );
            boundaries.push(boundary);
        }

        Some(boundaries)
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

    /// Compute percentile rank from the PQ-distance CDF.
    ///
    /// Same binary-search algorithm as [`percentile_rank`](Self::percentile_rank)
    /// but over the parallel PQ-distance distribution built by
    /// [`RankIndex::build_pq_cdf`]. Returns `None` when the PQ CDF is absent
    /// for this cluster — delegating to the cosine CDF would be a scale
    /// mismatch (PQ distance lives in squared-L2 space, ~2× cosine for
    /// L2-normalized vectors), producing systematically inflated percentiles.
    /// Callers treat `None` as a hard "PQ percentile unavailable" signal
    /// (surfaced as [`crate::errors::SearchError::InvalidQueryVector`]).
    #[must_use]
    pub fn percentile_rank_pq(&self, pq_distance: f32) -> Option<f32> {
        if !pq_distance.is_finite() {
            return None;
        }

        match &self.dist.pq_cdf {
            Some(pq_cdf) if !pq_cdf.is_empty() => {
                Some(percentile_rank_from_cdf(pq_cdf, pq_distance))
            },
            _ => None,
        }
    }

    /// Whether this cluster has a PQ-distance CDF available.
    #[must_use]
    pub fn has_pq_cdf(&self) -> bool {
        self.dist.pq_cdf.as_ref().is_some_and(|c| !c.is_empty())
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

/// Build reverse map from `NodeId → ClusterId`.
///
/// Iterates all cluster distributions and maps each node back to its cluster.
/// The result is indexed by `node.as_u32() as usize` for O(1) lookup.
fn build_node_cluster_map(
    clusters: &BTreeMap<ClusterId, ClusterDistribution>,
) -> Vec<Option<ClusterId>> {
    // Size by max node ID + 1 to handle sparse/gapped IDs correctly.
    // Nodes without assignments get `None` instead of a false ClusterId(0).
    let max_id = clusters
        .values()
        .flat_map(|d| d.distances.values().flatten())
        .map(|node| node.as_u32() as usize)
        .max()
        .map_or(0, |m| m + 1);

    let mut map = vec![None; max_id];

    for (&cluster_id, dist) in clusters {
        for nodes in dist.distances.values() {
            for &node in nodes {
                if let Some(slot) = map.get_mut(node.as_u32() as usize) {
                    *slot = Some(cluster_id);
                }
            }
        }
    }

    map
}

fn build_normalized_centroids(
    centroids: &BTreeMap<ClusterId, Vec<f32>>,
) -> BTreeMap<ClusterId, Vec<f32>> {
    centroids
        .iter()
        .map(|(&cluster_id, centroid)| {
            let mut normalized = centroid.clone();
            normalize_to_unit(&mut normalized);
            (cluster_id, normalized)
        })
        .collect()
}

fn normalize_to_unit(v: &mut [f32]) -> bool {
    let norm_sq: f32 = v.iter().map(|x| x * x).sum();
    if norm_sq <= f32::EPSILON {
        return false;
    }
    let inv_norm = 1.0 / norm_sq.sqrt();
    for x in v.iter_mut() {
        *x *= inv_norm;
    }
    true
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

fn build_cluster_transport(
    clusters: &BTreeMap<ClusterId, ClusterDistribution>,
    global_cdf: &[CdfEntry],
    resolution: TransportResolution,
) -> BTreeMap<ClusterId, QuantileTransportTable> {
    let n = resolution.entry_count();
    let global_max = global_cdf.last().map(|e| e.distance);
    let mut tables = BTreeMap::new();

    for (cluster_id, distribution) in clusters {
        // Singleton clusters have no distributional information — the transport
        // table would be a flat constant (F_global of the one distance). Use an
        // empty table so normalize() falls back to identity pass-through.
        if distribution.total_nodes <= 1 {
            tables.insert(*cluster_id, QuantileTransportTable::default());
            continue;
        }

        let cluster_max = distribution.cdf.last().map(|e| e.distance);
        let mut entries = Vec::with_capacity(n);

        for i in 0..n {
            #[expect(
                clippy::cast_precision_loss,
                reason = "n is at most 201 — no precision loss for small usize"
            )]
            let cluster_quantile = if n <= 1 {
                0.5
            } else {
                i as f32 / (n - 1) as f32
            };

            // F_k⁻¹(q): distance at quantile q in the cluster CDF.
            let distance = distance_at_quantile(&distribution.cdf, cluster_quantile);

            // At the upper endpoint, the strict-< convention in percentile_rank_from_cdf
            // prevents reaching 1.0 even when the cluster max >= the global max.
            // Fix: when this is the last entry AND the cluster's max distance
            // reaches or exceeds the global max, set global_quantile = 1.0.
            let is_last_entry = i == n - 1;
            let cluster_spans_global_max = match (cluster_max, global_max) {
                (Some(cm), Some(gm)) => cm >= gm,
                _ => false,
            };

            let global_quantile = if is_last_entry && cluster_spans_global_max {
                1.0
            } else {
                distance.map_or(cluster_quantile, |d| {
                    percentile_rank_from_cdf(global_cdf, d)
                })
            };

            entries.push(QuantileMapEntry {
                cluster_quantile,
                global_quantile,
                smoothed_global_quantile: global_quantile,
                witness_residual: 0.0,
            });
        }

        smooth_transport_entries(&mut entries, resolution);

        tables.insert(*cluster_id, QuantileTransportTable { entries });
    }

    tables
}

/// Inverse CDF: find the distance at a given quantile in `[0.0, 1.0]`.
///
/// Must be the algebraic inverse of [`percentile_rank_from_cdf`], which uses
/// a strict-`<` CDF: `rank = count_strictly_below / total`. The correct
/// inversion is `order = floor(rank * total) + 1`, not `ceil(rank * total)`.
///
/// Example with 4 distances `[0.1, 0.3, 0.5, 0.7]`:
/// - `percentile_rank(0.5) = 2/4 = 0.5` (0.1 and 0.3 are strictly below)
/// - `distance_at_quantile(0.5) = order floor(2)+1 = 3 → 0.5` ✓
fn distance_at_quantile(cdf: &[CdfEntry], quantile: f32) -> Option<f32> {
    let total = cdf.last()?.cumulative_count;
    if total == 0 {
        return None;
    }
    // Invert strict-< rank: order = floor(q * total) + 1.
    // This lands on the first observation whose cumulative count >= order,
    // which is the distance that has exactly floor(q*total) values below it.
    #[expect(
        clippy::cast_precision_loss,
        reason = "total is a CDF count — at realistic corpus sizes f64 mantissa is sufficient"
    )]
    let product = f64::from(quantile.clamp(0.0, 1.0)) * (total as f64);
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "product ∈ [0.0, total] after clamp; floor+1 stays within usize range"
    )]
    let target_count = (product.floor() as usize).saturating_add(1).min(total);
    distance_at_order(cdf, target_count)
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
        assert_eq!(
            index.cluster_node_groups(),
            vec![
                (
                    make_cluster(0),
                    vec![make_node(0), make_node(1), make_node(2), make_node(3)]
                ),
                (
                    make_cluster(1),
                    vec![make_node(4), make_node(5), make_node(6)]
                ),
            ]
        );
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

        // Transport table normalization should survive roundtrip.
        let orig_table = index.cluster_transport_table(c0).unwrap();
        let restored_table = restored.cluster_transport_table(c0).unwrap();
        assert_eq!(orig_table.len(), restored_table.len());
        assert!(
            (orig_table.normalize(0.5) - restored_table.normalize(0.5)).abs() < f32::EPSILON,
            "transport table midpoint should survive roundtrip"
        );
    }

    #[test]
    fn p05_m1_15_global_cdf_and_transport_tables_are_deterministic() {
        let index = RankIndex::build(&heterogeneous_assignments()).unwrap();
        let c0 = make_cluster(0);
        let c1 = make_cluster(1);

        // Transport table: denser cluster (c0) maps rank 0.5 to a lower global
        // percentile; sparser cluster (c1) maps rank 0.5 higher.
        let table_c0_mid = index.cluster_transport_table(c0).unwrap().normalize(0.5);
        let table_c1_mid = index.cluster_transport_table(c1).unwrap().normalize(0.5);
        assert!(
            table_c0_mid < table_c1_mid,
            "denser cluster median should map lower than sparse (c0={table_c0_mid}, c1={table_c1_mid})"
        );

        // Transport tables should be populated for both clusters.
        let table_c0 = index.cluster_transport_table(c0).unwrap();
        let table_c1 = index.cluster_transport_table(c1).unwrap();
        assert!(!table_c0.is_empty());
        assert!(!table_c1.is_empty());
        assert_eq!(table_c0.len(), TransportResolution::default().entry_count());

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
        assert!(
            !restored.cluster_transport_table(c0).unwrap().is_empty(),
            "transport table should be rebuilt for legacy payloads"
        );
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

    // -----------------------------------------------------------------------
    // Quantile transport table tests
    // -----------------------------------------------------------------------

    #[test]
    fn transport_table_normalize_identity_for_uniform_cluster() {
        // If a cluster's distribution matches the global distribution exactly,
        // the transport table should be approximately the identity mapping.
        let c0 = make_cluster(0);
        let assignments: Vec<ClusterAssignment> = (0..20)
            .map(|i| ClusterAssignment {
                node: make_node(i),
                cluster: c0,
                distance: i as f32 * 0.05,
            })
            .collect();
        let index = RankIndex::build(&assignments).unwrap();
        let table = index.cluster_transport_table(c0).unwrap();

        // With only one cluster, the cluster IS the global — transport ≈ identity.
        for q in [0.0, 0.25, 0.5, 0.75, 1.0] {
            let normalized = table.normalize(q);
            assert!(
                (normalized - q).abs() < 0.1,
                "single-cluster transport at q={q} should be near identity, got {normalized}"
            );
        }
    }

    #[test]
    fn transport_table_distinguishes_tight_vs_dispersed_clusters() {
        // Two clusters with IDENTICAL medians but different shapes.
        // The median-ratio approach would give both scale=1.0 (no correction).
        // The transport table should distinguish them.
        let c_tight = make_cluster(0);
        let c_dispersed = make_cluster(1);

        let mut assignments = Vec::new();
        // Tight cluster: distances clustered near 0.5
        for (i, d) in [0.45, 0.48, 0.50, 0.52, 0.55].iter().enumerate() {
            assignments.push(ClusterAssignment {
                node: make_node(i as u32),
                cluster: c_tight,
                distance: *d,
            });
        }
        // Dispersed cluster: distances spread wide but same median
        for (i, d) in [0.10, 0.30, 0.50, 0.70, 0.90].iter().enumerate() {
            assignments.push(ClusterAssignment {
                node: make_node((i + 5) as u32),
                cluster: c_dispersed,
                distance: *d,
            });
        }

        let index = RankIndex::build(&assignments).unwrap();
        let table_tight = index.cluster_transport_table(c_tight).unwrap();
        let table_dispersed = index.cluster_transport_table(c_dispersed).unwrap();

        // At rank 0.25 (better than 75% of cluster), the two clusters should
        // map to DIFFERENT global percentiles — the tight cluster's 25th pctl
        // distance is much closer to its median than the dispersed cluster's.
        let normalized_tight = table_tight.normalize(0.25);
        let normalized_dispersed = table_dispersed.normalize(0.25);
        assert!(
            (normalized_tight - normalized_dispersed).abs() > 0.01,
            "transport should distinguish tight ({normalized_tight}) from dispersed ({normalized_dispersed}) at rank 0.25"
        );
    }

    #[test]
    fn transport_table_roundtrip_preserves_entries() {
        let index = RankIndex::build(&heterogeneous_assignments()).unwrap();
        let json = serde_json::to_string(&index).unwrap();
        let restored: RankIndex = serde_json::from_str(&json).unwrap();

        let c0 = make_cluster(0);
        let orig_table = index.cluster_transport_table(c0).unwrap();
        let restored_table = restored.cluster_transport_table(c0).unwrap();

        assert_eq!(
            orig_table.len(),
            restored_table.len(),
            "transport table length should survive roundtrip"
        );

        // Normalization results should be identical after roundtrip.
        for q in [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0] {
            assert!(
                (orig_table.normalize(q) - restored_table.normalize(q)).abs() < f32::EPSILON,
                "transport normalization at q={q} should survive roundtrip"
            );
        }
    }

    #[test]
    fn transport_table_resolution_variants() {
        let assignments = heterogeneous_assignments();
        let c0 = make_cluster(0);

        let fine =
            RankIndex::build_with_resolution(&assignments, TransportResolution::Fine).unwrap();
        let balanced =
            RankIndex::build_with_resolution(&assignments, TransportResolution::Balanced).unwrap();
        let coarse =
            RankIndex::build_with_resolution(&assignments, TransportResolution::Coarse).unwrap();

        assert_eq!(
            fine.cluster_transport_table(c0).unwrap().len(),
            201,
            "Fine should have 201 entries"
        );
        assert_eq!(
            balanced.cluster_transport_table(c0).unwrap().len(),
            101,
            "Balanced should have 101 entries"
        );
        assert_eq!(
            coarse.cluster_transport_table(c0).unwrap().len(),
            51,
            "Coarse should have 51 entries"
        );

        // All resolutions should produce similar normalization at 0.5
        let f = fine.cluster_transport_table(c0).unwrap().normalize(0.5);
        let b = balanced.cluster_transport_table(c0).unwrap().normalize(0.5);
        let c = coarse.cluster_transport_table(c0).unwrap().normalize(0.5);
        assert!(
            (f - b).abs() < 0.05 && (b - c).abs() < 0.05,
            "resolutions should agree at midpoint: fine={f}, balanced={b}, coarse={c}"
        );
    }

    #[test]
    fn transport_table_empty_fallback() {
        let table = QuantileTransportTable::default();
        assert!(table.is_empty());
        // Empty table should return identity mapping.
        assert!((table.normalize(0.3) - 0.3).abs() < f32::EPSILON);
        assert!((table.normalize(0.7) - 0.7).abs() < f32::EPSILON);
    }

    #[test]
    fn transport_table_clamps_out_of_range() {
        let index = RankIndex::build(&sample_assignments()).unwrap();
        let c0 = make_cluster(0);
        let table = index.cluster_transport_table(c0).unwrap();

        let below = table.normalize(-0.5);
        let above = table.normalize(1.5);
        assert!((0.0..=1.0).contains(&below), "below-range should clamp");
        assert!((0.0..=1.0).contains(&above), "above-range should clamp");
    }

    #[test]
    fn legacy_snapshot_without_transport_rebuilds_tables() {
        // Simulate an old snapshot that has cluster_scales but no cluster_transport.
        let legacy_json = r#"{
            "clusters": {
                "0": {
                    "distances": {
                        "0.0": [0],
                        "0.5": [1],
                        "1.0": [2]
                    },
                    "total_nodes": 3
                },
                "1": {
                    "distances": {
                        "0.0": [3],
                        "1.5": [4]
                    },
                    "total_nodes": 2
                }
            },
            "cluster_scales": {"0": 0.8, "1": 1.2},
            "centroids": {}
        }"#;

        let restored: RankIndex = serde_json::from_str(legacy_json).unwrap();
        let c0 = make_cluster(0);
        let c1 = make_cluster(1);

        // Transport tables should be rebuilt from CDFs.
        let table_c0 = restored.cluster_transport_table(c0).unwrap();
        let table_c1 = restored.cluster_transport_table(c1).unwrap();
        assert!(!table_c0.is_empty(), "c0 transport should be rebuilt");
        assert!(!table_c1.is_empty(), "c1 transport should be rebuilt");
        assert_eq!(table_c0.len(), TransportResolution::default().entry_count());
    }

    #[test]
    fn transport_endpoint_reaches_one_when_cluster_spans_global_max() {
        // Cluster that contains the global max distance should have
        // normalize(1.0) == 1.0. Cluster that does NOT contain the global
        // max should have normalize(1.0) < 1.0.
        let c_full = make_cluster(0);
        let c_partial = make_cluster(1);

        let assignments = vec![
            // c_full spans the entire global range [0.0, 2.0]
            ClusterAssignment {
                node: make_node(0),
                cluster: c_full,
                distance: 0.0,
            },
            ClusterAssignment {
                node: make_node(1),
                cluster: c_full,
                distance: 1.0,
            },
            ClusterAssignment {
                node: make_node(2),
                cluster: c_full,
                distance: 2.0,
            },
            // c_partial only goes up to 0.5 — well below the global max
            ClusterAssignment {
                node: make_node(3),
                cluster: c_partial,
                distance: 0.0,
            },
            ClusterAssignment {
                node: make_node(4),
                cluster: c_partial,
                distance: 0.25,
            },
            ClusterAssignment {
                node: make_node(5),
                cluster: c_partial,
                distance: 0.5,
            },
        ];
        let index = RankIndex::build(&assignments).unwrap();

        let table_full = index.cluster_transport_table(c_full).unwrap();
        let table_partial = index.cluster_transport_table(c_partial).unwrap();

        // Cluster spanning the global max: endpoint should reach 1.0.
        assert!(
            (table_full.normalize(1.0) - 1.0).abs() < f32::EPSILON,
            "cluster spanning global max should reach 1.0, got {}",
            table_full.normalize(1.0)
        );

        // Cluster NOT spanning the global max: endpoint should be < 1.0.
        let partial_endpoint = table_partial.normalize(1.0);
        assert!(
            partial_endpoint < 1.0,
            "cluster below global max should NOT reach 1.0, got {partial_endpoint}"
        );
        assert!(
            partial_endpoint > 0.0,
            "endpoint should still be positive, got {partial_endpoint}"
        );
    }

    #[test]
    fn singleton_cluster_transport_is_identity() {
        let c_single = make_cluster(0);
        let c_normal = make_cluster(1);

        let assignments = vec![
            // Singleton cluster — one node at distance 0.8 (globally mediocre).
            ClusterAssignment {
                node: make_node(0),
                cluster: c_single,
                distance: 0.8,
            },
            // Normal cluster for global CDF context.
            ClusterAssignment {
                node: make_node(1),
                cluster: c_normal,
                distance: 0.1,
            },
            ClusterAssignment {
                node: make_node(2),
                cluster: c_normal,
                distance: 0.5,
            },
            ClusterAssignment {
                node: make_node(3),
                cluster: c_normal,
                distance: 1.0,
            },
        ];
        let index = RankIndex::build(&assignments).unwrap();

        let table_single = index.cluster_transport_table(c_single).unwrap();
        let table_normal = index.cluster_transport_table(c_normal).unwrap();

        // Singleton should get empty table → identity fallback.
        assert!(
            table_single.is_empty(),
            "singleton cluster should get empty transport table"
        );
        assert!(
            !table_normal.is_empty(),
            "normal cluster should get populated transport table"
        );

        // Identity: normalize(x) == x for all inputs.
        assert!(
            (table_single.normalize(0.0) - 0.0).abs() < f32::EPSILON,
            "singleton normalize(0.0) should be 0.0, got {}",
            table_single.normalize(0.0)
        );
        assert!(
            (table_single.normalize(0.5) - 0.5).abs() < f32::EPSILON,
            "singleton normalize(0.5) should be 0.5"
        );
        assert!(
            (table_single.normalize(1.0) - 1.0).abs() < f32::EPSILON,
            "singleton normalize(1.0) should be 1.0"
        );
    }

    #[test]
    fn normalized_centroids_are_unit_length() {
        let c0 = ClusterId::new(0).unwrap();
        let mut index = RankIndex::build(&[
            ClusterAssignment {
                node: NodeId::new(0).unwrap(),
                cluster: c0,
                distance: 0.1,
            },
            ClusterAssignment {
                node: NodeId::new(1).unwrap(),
                cluster: c0,
                distance: 0.2,
            },
        ])
        .unwrap();
        index
            .set_cluster_centroids(vec![QueryCentroid {
                cluster_id: c0,
                vector: vec![3.0, 4.0],
            }])
            .unwrap();

        let norm = index
            .normalized_cluster_centroids()
            .get(&c0)
            .unwrap()
            .iter()
            .map(|x| x * x)
            .sum::<f32>()
            .sqrt();
        assert!(
            (norm - 1.0).abs() < 1e-6,
            "normalized centroid norm = {norm}"
        );
    }

    #[test]
    fn quantile_inversion_roundtrips_with_strict_lt_rank() {
        // Regression: distance_at_quantile must be the algebraic inverse of
        // percentile_rank_from_cdf (strict-<). The old ceil() formula landed
        // one sample too early, shifting transport mappings downward.
        let cdf = vec![
            CdfEntry {
                distance: 0.1,
                cumulative_count: 1,
            },
            CdfEntry {
                distance: 0.3,
                cumulative_count: 2,
            },
            CdfEntry {
                distance: 0.5,
                cumulative_count: 3,
            },
            CdfEntry {
                distance: 0.7,
                cumulative_count: 4,
            },
        ];

        // Forward: percentile_rank(0.5) = 2/4 = 0.5 (0.1, 0.3 strictly below)
        let rank = percentile_rank_from_cdf(&cdf, 0.5);
        assert!(
            (rank - 0.5).abs() < f32::EPSILON,
            "forward rank of 0.5 should be 0.5, got {rank}"
        );

        // Inverse: distance_at_quantile(0.5) should return 0.5 (the 3rd distance)
        let inv = distance_at_quantile(&cdf, 0.5).unwrap();
        assert!(
            (inv - 0.5).abs() < f32::EPSILON,
            "inverse of rank 0.5 should be distance 0.5, got {inv}"
        );

        // Full roundtrip for all CDF distances.
        for entry in &cdf {
            let r = percentile_rank_from_cdf(&cdf, entry.distance);
            let d = distance_at_quantile(&cdf, r).unwrap();
            assert!(
                (d - entry.distance).abs() < f32::EPSILON,
                "roundtrip failed: distance {0} → rank {r} → distance {d}",
                entry.distance
            );
        }
    }

    // Regression: bug_015 — quantile_boundaries_pq must use the PQ CDF's own
    // support count, not total_nodes, as its denominator.
    //
    // Scenario: a cluster has 6 nodes (total_nodes = 6) but only 4 produce
    // finite PQ distances. The PQ CDF support is therefore 4. If we compute
    // target_count against total_nodes = 6, fractions > 4/6 ≈ 0.67 overshoot
    // the CDF and every `find` misses, collapsing all upper-quantile boundaries
    // to the last-entry fallback. With the correct denominator (4), the last two
    // quantile boundaries are resolved properly and are distinct.
    #[test]
    fn bug_015_quantile_boundaries_pq_uses_pq_support_not_total_nodes() {
        use std::collections::BTreeMap;

        // Build a ClusterDistribution directly (private struct, accessible from
        // this module via `super::*`).
        let dist = ClusterDistribution {
            distances: BTreeMap::new(),
            // 6 total nodes, but only 4 have finite PQ distances.
            total_nodes: 6,
            cdf: Vec::new(),
            // PQ CDF with 4 entries (cumulative counts 1..=4).
            pq_cdf: Some(vec![
                CdfEntry {
                    distance: 0.1,
                    cumulative_count: 1,
                },
                CdfEntry {
                    distance: 0.3,
                    cumulative_count: 2,
                },
                CdfEntry {
                    distance: 0.6,
                    cumulative_count: 3,
                },
                CdfEntry {
                    distance: 0.9,
                    cumulative_count: 4,
                },
            ]),
        };

        let handle = ClusterCdfHandle { dist: &dist };

        // With 4 buckets the returned boundaries should be at the 25th, 50th,
        // and 75th percentiles of the PQ support. All three should be distinct.
        let boundaries = handle
            .quantile_boundaries_pq(4)
            .expect("pq_cdf is Some; should return Some(boundaries)");

        assert_eq!(boundaries.len(), 3, "4 buckets → 3 boundaries");
        assert!(
            boundaries[0] < boundaries[1],
            "boundaries[0]={} must be < boundaries[1]={}",
            boundaries[0],
            boundaries[1]
        );
        assert!(
            boundaries[1] < boundaries[2],
            "boundaries[1]={} must be < boundaries[2]={}",
            boundaries[1],
            boundaries[2]
        );

        // Sanity: last boundary must not equal the fallback (0.9) for all three,
        // which is exactly what the bug produced.
        let fallback = 0.9_f32;
        assert!(
            boundaries[0] < fallback,
            "bug_015 regression: lower boundaries collapsed to fallback={fallback}"
        );
    }
}
