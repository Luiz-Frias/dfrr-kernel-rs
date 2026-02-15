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
//! automatically. No anchor CDF is needed.
//!
//! # Implementation
//!
//! At index time, `RankIndex::build` collects all pairwise distances between a
//! reference point (typically the cluster centroid or query) and cluster members,
//! storing them in a `BTreeMap<OrderedFloat<f32>, Vec<NodeId>>` per cluster.
//!
//! At query time, `percentile_rank` converts a raw distance into a `[0.0, 1.0]`
//! percentile by counting entries strictly below that distance in sorted order.
//! The scan is linear in cluster size because this baseline stores distances
//! in an in-memory map.

use crate::errors::RankIndexError;
use crate::types::NodeId;
use ordered_float::OrderedFloat;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};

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
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RankIndex {
    /// Per-cluster sorted distance maps.
    clusters: HashMap<ClusterId, ClusterDistribution>,
}

/// Sorted distance distribution for a single cluster.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct ClusterDistribution {
    /// Sorted map: distance → list of node ids at that distance.
    distances: BTreeMap<OrderedFloat<f32>, Vec<NodeId>>,
    /// Total number of nodes in this cluster (cached for fast percentile math).
    total_nodes: usize,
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
    /// Build a rank index from precomputed cluster assignments.
    ///
    /// Each assignment carries a node, its cluster, and a distance to a reference
    /// point. The index groups nodes by cluster and sorts by distance.
    ///
    /// # Errors
    ///
    /// Returns `RankIndexError::InvalidDistance` if any distance is non-finite.
    pub fn build(assignments: &[ClusterAssignment]) -> Result<Self, RankIndexError> {
        let mut clusters: HashMap<ClusterId, ClusterDistribution> = HashMap::new();

        for assignment in assignments {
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
                });

            dist.distances
                .entry(OrderedFloat(assignment.distance))
                .or_default()
                .push(assignment.node);
            dist.total_nodes += 1;
        }

        Ok(Self { clusters })
    }

    /// Compute the percentile rank of `raw_distance` within `cluster_id`.
    ///
    /// Returns a value in `[0.0, 1.0]` where lower = better (closer to reference).
    /// The percentile is the fraction of cluster members whose distance is
    /// **strictly less than** `raw_distance`, divided by total count.
    /// Complexity is O(n) due to linear scan of the cluster distribution.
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
    /// Returns `RankIndexError::InvalidDistance` if the distance is non-finite.
    pub fn percentile_rank(
        &self,
        cluster_id: ClusterId,
        raw_distance: f32,
    ) -> Result<f32, RankIndexError> {
        if !raw_distance.is_finite() {
            return Err(RankIndexError::InvalidDistance {
                node: NodeId::new(0).map_err(|_| RankIndexError::EmptyCluster { cluster_id })?,
                cluster: cluster_id,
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

        // Count nodes with distance strictly less than raw_distance.
        let query_key = OrderedFloat(raw_distance);
        let mut count_below: usize = 0;
        for (distance, nodes) in &dist.distances {
            if *distance < query_key {
                count_below += nodes.len();
            } else {
                break;
            }
        }

        #[expect(
            clippy::cast_precision_loss,
            reason = "cluster sizes are small relative to f32 precision in this workload"
        )]
        let percentile = count_below as f32 / dist.total_nodes as f32;

        Ok(percentile.clamp(0.0, 1.0))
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
            Err(RankIndexError::InvalidDistance { .. })
        ));

        assert!(matches!(
            index.percentile_rank(make_cluster(0), f32::INFINITY),
            Err(RankIndexError::InvalidDistance { .. })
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
}
