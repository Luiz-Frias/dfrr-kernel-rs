//! Pivot selection for DFRR search descent.
//!
//! Pivots are a small set of entry nodes that seed the bucketed frontier at each
//! level of the HNSW hierarchy. Good pivots reduce the number of distance
//! evaluations needed to find top-k candidates.
//!
//! # Current strategy (Phase 05)
//!
//! Select pivots from the graph enterpoint and its nearest neighbors, ordered
//! deterministically by distance to the query vector, then by `NodeId`. This is
//! a simple, correct baseline. Future phases (09+) will add landmark-based and
//! PQ-bound-based pivot selection.

use crate::dfrr::distance::{DistanceEvalError, cosine_distance_for_node};
use crate::dfrr::frontier::BucketedFrontier;
use crate::dfrr::rank::{ClusterId, QueryRankStrategy, RankIndex};
use crate::errors::{FrontierError, PivotError};
use crate::graph::FlatGraph;
use crate::types::NodeId;
use crate::vectors::VectorStore;
use ordered_float::OrderedFloat;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeSet, HashSet};
use tracing::trace;

/// Configuration for pivot selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PivotConfig {
    /// Maximum number of pivots to select.
    pub pivot_count: usize,
    /// Multiplier applied to `pivot_count` at base level (level 0).
    /// Default: 2 (base level gets 2x more pivots than upper levels).
    #[serde(default = "default_base_multiplier")]
    pub base_level_pivot_multiplier: usize,
}

const fn default_base_multiplier() -> usize {
    2
}

impl PivotConfig {
    /// Validate pivot configuration.
    pub const fn validate(self) -> Result<(), PivotError> {
        if self.pivot_count == 0 {
            return Err(PivotError::InvalidPivotCount {
                count: self.pivot_count,
            });
        }
        if self.base_level_pivot_multiplier == 0 {
            return Err(PivotError::InvalidPivotCount { count: 0 });
        }
        Ok(())
    }

    /// Effective pivot count for a given level.
    #[must_use]
    pub const fn effective_pivot_count(&self, level: u8) -> usize {
        if level == 0 {
            self.pivot_count * self.base_level_pivot_multiplier
        } else {
            self.pivot_count
        }
    }
}

impl Default for PivotConfig {
    fn default() -> Self {
        Self {
            pivot_count: 4,
            base_level_pivot_multiplier: 2,
        }
    }
}

/// Scored pivot candidate for internal sorting.
#[derive(Debug, Clone, Copy)]
struct ScoredPivot {
    node: NodeId,
    distance: f32,
}

/// Optional query-time routing gate for pivot collection.
#[derive(Debug, Clone, Copy)]
pub struct PivotRouting<'a> {
    /// Node→cluster reverse map for routing checks.
    pub node_cluster_map: &'a [Option<ClusterId>],
    /// Admitted clusters for this query.
    pub admitted_clusters: &'a BTreeSet<ClusterId>,
}

/// Choose initial pivots from the graph enterpoint and its neighbors.
///
/// Returns up to `config.pivot_count` pivots, sorted by distance to `query`
/// ascending, then by `NodeId` ascending for determinism.
///
/// # Errors
///
/// Returns `PivotError::NoPivotsAvailable` if the graph has no enterpoint.
/// Returns `PivotError::InvalidPivotCount` if `pivot_count` is 0.
pub fn choose_pivots(
    query: &[f32],
    graph: &FlatGraph,
    vectors: &impl VectorStore,
    level: u8,
    config: PivotConfig,
) -> Result<Vec<NodeId>, PivotError> {
    choose_pivots_with_routing(query, graph, vectors, level, config, None)
}

/// Choose initial pivots from the graph enterpoint and its neighbors, with an
/// optional cluster-routing gate applied during candidate collection.
///
/// The enterpoint is always used as the traversal root, but only admitted
/// candidates are retained and expanded into the next hop when routing is
/// active. This narrows the field-of-view during pivot intake before the
/// bucketed frontier is seeded.
pub fn choose_pivots_with_routing(
    query: &[f32],
    graph: &FlatGraph,
    vectors: &impl VectorStore,
    level: u8,
    config: PivotConfig,
    routing: Option<PivotRouting<'_>>,
) -> Result<Vec<NodeId>, PivotError> {
    config.validate()?;
    let query_norm_sq = query_norm_sq(query);
    let mut scratch = vec![0.0_f32; vectors.dimension()];

    let enterpoint = graph
        .entrypoint_for_level(level)
        .ok_or(PivotError::NoPivotsAvailable)?;
    let layer = graph.level(level)?;

    let mut candidates: Vec<ScoredPivot> = Vec::with_capacity(config.pivot_count * 2);
    let mut seen = HashSet::new();

    // Start with the enterpoint.
    if pivot_routing_allows_node(routing, enterpoint) {
        let ep_distance = cosine_distance(query, enterpoint, vectors, query_norm_sq, &mut scratch)?;
        candidates.push(ScoredPivot {
            node: enterpoint,
            distance: ep_distance,
        });
    }
    seen.insert(enterpoint);

    // 1-hop: expand through enterpoint's neighbors at this level.
    let neighbors = layer.active_neighbors(enterpoint)?;
    let mut first_hop_expansion = Vec::with_capacity(neighbors.len());
    for neighbor in neighbors {
        if seen.contains(&neighbor) {
            continue;
        }
        seen.insert(neighbor);
        if !pivot_routing_allows_node(routing, neighbor) {
            continue;
        }
        let d = cosine_distance(query, neighbor, vectors, query_norm_sq, &mut scratch)?;
        candidates.push(ScoredPivot {
            node: neighbor,
            distance: d,
        });
        first_hop_expansion.push(neighbor);
    }

    // 2-hop: expand through each 1-hop neighbor's neighbors.
    // Widens the candidate pool from ~17 to ~289, giving much better
    // pivot selection for queries far from the enterpoint.
    for &hop_node in &first_hop_expansion {
        if let Ok(hop_neighbors) = layer.active_neighbors(hop_node) {
            for neighbor in hop_neighbors {
                if seen.contains(&neighbor) {
                    continue;
                }
                seen.insert(neighbor);
                if !pivot_routing_allows_node(routing, neighbor) {
                    continue;
                }
                let d = cosine_distance(query, neighbor, vectors, query_norm_sq, &mut scratch)?;
                candidates.push(ScoredPivot {
                    node: neighbor,
                    distance: d,
                });
            }
        }
    }

    trace!(
        phase = "pivot_candidates",
        level,
        enterpoint = enterpoint.as_u32(),
        candidate_count = candidates.len(),
        candidates = ?candidates
            .iter()
            .map(|candidate| (candidate.node.as_u32(), candidate.distance))
            .collect::<Vec<_>>(),
        "dfrr collected raw pivot candidates"
    );

    // Sort: distance ascending, then node id ascending (deterministic).
    candidates.sort_by(|a, b| {
        OrderedFloat(a.distance)
            .cmp(&OrderedFloat(b.distance))
            .then_with(|| a.node.as_u32().cmp(&b.node.as_u32()))
    });

    trace!(
        phase = "pivot_candidates_sorted",
        level,
        candidate_count = candidates.len(),
        candidates = ?candidates
            .iter()
            .map(|candidate| (candidate.node.as_u32(), candidate.distance))
            .collect::<Vec<_>>(),
        "dfrr sorted pivot candidates"
    );

    // Take up to pivot_count.
    let pivots: Vec<NodeId> = candidates
        .iter()
        .take(config.pivot_count)
        .map(|c| c.node)
        .collect();

    trace!(
        phase = "pivot_selection",
        level,
        pivots = ?pivots.iter().map(|node| node.as_u32()).collect::<Vec<_>>(),
        "dfrr selected pivots"
    );

    Ok(pivots)
}

fn pivot_routing_allows_node(routing: Option<PivotRouting<'_>>, node: NodeId) -> bool {
    routing.is_none_or(|routing| {
        routing
            .node_cluster_map
            .get(node.as_u32() as usize)
            .copied()
            .flatten()
            .is_none_or(|cluster| routing.admitted_clusters.contains(&cluster))
    })
}

/// Select descent pivots from the current frontier for the next level.
///
/// Picks the best (lowest-rank) candidates from the frontier state as pivots
/// for seeding the next level's frontier. If no candidates are available,
/// falls back to the graph enterpoint.
pub fn select_descent_pivots(
    frontier_entries: &[crate::dfrr::frontier::FrontierEntry],
    graph: &FlatGraph,
    config: PivotConfig,
) -> Vec<NodeId> {
    if frontier_entries.is_empty() {
        // Fallback: use enterpoint if available.
        return graph.enterpoint().map_or_else(Vec::new, |ep| vec![ep]);
    }

    // Sort by rank ascending, then node id for determinism.
    let mut sorted: Vec<_> = frontier_entries.to_vec();
    sorted.sort_by(|a, b| {
        OrderedFloat(a.rank)
            .cmp(&OrderedFloat(b.rank))
            .then_with(|| a.node.as_u32().cmp(&b.node.as_u32()))
    });

    let mut pivots = Vec::with_capacity(config.pivot_count);
    let mut seen = HashSet::with_capacity(config.pivot_count);
    for entry in sorted {
        if seen.insert(entry.node) {
            pivots.push(entry.node);
            if pivots.len() == config.pivot_count {
                break;
            }
        }
    }
    pivots
}

/// Seed a frontier from pivots by computing distances and pushing via rank index.
///
/// For each pivot, computes the cosine distance to the query, then pushes
/// into the frontier using the rank index for bucket assignment.
///
/// # Errors
///
/// Returns errors from distance computation or frontier push (e.g., unknown
/// cluster or invalid distance in the rank index).
pub fn seed_frontier(
    frontier: &mut BucketedFrontier,
    pivots: &[NodeId],
    query: &[f32],
    vectors: &impl VectorStore,
    cluster_id: ClusterId,
    rank_index: &RankIndex,
) -> Result<(), PivotError> {
    let query_norm_sq = query_norm_sq(query);
    let mut scratch = vec![0.0_f32; vectors.dimension()];
    for &pivot in pivots {
        let distance = cosine_distance(query, pivot, vectors, query_norm_sq, &mut scratch)?;
        frontier.push(pivot, distance, cluster_id, rank_index)?;
    }
    Ok(())
}

/// Seed a frontier from pivots using query-aware rank strategy.
pub fn seed_frontier_with_strategy(
    frontier: &mut BucketedFrontier,
    pivots: &[NodeId],
    query: &[f32],
    vectors: &impl VectorStore,
    rank_index: &RankIndex,
    rank_strategy: QueryRankStrategy,
) -> Result<(), PivotError> {
    let cluster_id = rank_index
        .resolve_cluster_for_query(query, rank_strategy)
        .map_err(|error| PivotError::Frontier(FrontierError::RankIndex(error)))?;

    seed_frontier(frontier, pivots, query, vectors, cluster_id, rank_index)
}

/// Compute cosine distance between a query vector and a stored node vector.
fn cosine_distance(
    query: &[f32],
    node: NodeId,
    vectors: &impl VectorStore,
    query_norm_sq: f32,
    scratch: &mut [f32],
) -> Result<f32, PivotError> {
    cosine_distance_for_node(query, node, vectors, query_norm_sq, scratch)
        .map_err(distance_eval_to_pivot_error)
}

const fn distance_eval_to_pivot_error(error: DistanceEvalError) -> PivotError {
    match error {
        DistanceEvalError::DimensionMismatch { expected, found } => {
            PivotError::InvalidDimension { expected, found }
        },
        DistanceEvalError::VectorStore(err) => PivotError::VectorStore(err),
    }
}

fn query_norm_sq(query: &[f32]) -> f32 {
    query.iter().map(|q| q * q).sum()
}

// Phase 09+ hook: landmark and PQ-based pivot selection.
//
// Future implementations will add:
// - Landmark-based pivots using precomputed reference points.
// - PQ upper-bound-based pivot selection for tighter frontier seeding.
// - Adaptive pivot count based on query difficulty estimation.
//
// These will be added as alternative implementations of the `choose_pivots`
// function, selectable via configuration.

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::build::build_graph;
    use crate::config::DfrrConfig;
    use crate::vectors::Float32Vectors;

    fn make_node(raw: u32) -> NodeId {
        NodeId::new(raw).unwrap_or_else(|e| panic!("invalid test node id {raw}: {e}"))
    }

    fn tiny_fixture() -> (FlatGraph, Float32Vectors, DfrrConfig) {
        let vectors = Float32Vectors::from_f32(&[
            vec![1.0_f32, 0.0_f32],
            vec![0.0_f32, 1.0_f32],
            vec![0.9_f32, 0.1_f32],
            vec![0.3_f32, 0.7_f32],
        ])
        .unwrap_or_else(|e| panic!("fixture vectors: {e}"));

        let config = DfrrConfig {
            max_neighbors: 4,
            ef_construction: 16,
            ef_search: 8,
            max_levels: 4,
        };

        let mut graph = FlatGraph::new(config.max_levels, config.max_neighbors)
            .unwrap_or_else(|e| panic!("fixture graph: {e}"));
        build_graph(&mut graph, &vectors, config).unwrap_or_else(|e| panic!("fixture build: {e}"));

        (graph, vectors, config)
    }

    // P05.M4.06 — pivot selection stable (deterministic)
    #[test]
    fn p05_m4_06_pivot_selection_stable() {
        let (graph, vectors, _) = tiny_fixture();
        let query = [0.95_f32, 0.05];
        let config = PivotConfig {
            pivot_count: 3,
            ..PivotConfig::default()
        };

        let pivots1 = choose_pivots(&query, &graph, &vectors, 0, config).unwrap();
        let pivots2 = choose_pivots(&query, &graph, &vectors, 0, config).unwrap();

        assert_eq!(pivots1, pivots2, "pivot selection should be deterministic");
    }

    // P05.M4.07 — pivot count bounds
    #[test]
    fn p05_m4_07_pivot_count_bounds() {
        let (graph, vectors, _) = tiny_fixture();
        let query = [0.95_f32, 0.05];

        let config = PivotConfig {
            pivot_count: 2,
            ..PivotConfig::default()
        };
        let pivots = choose_pivots(&query, &graph, &vectors, 0, config).unwrap();
        assert!(
            pivots.len() <= 2,
            "should return at most pivot_count pivots"
        );

        // Even with a high count, can't exceed available nodes
        let config_large = PivotConfig {
            pivot_count: 100,
            ..PivotConfig::default()
        };
        let pivots_large = choose_pivots(&query, &graph, &vectors, 0, config_large).unwrap();
        assert!(pivots_large.len() <= 100);
    }

    // P05.M4.11 — PivotError for invalid params
    #[test]
    fn p05_m4_11_invalid_params() {
        let (graph, vectors, _) = tiny_fixture();
        let query = [0.95_f32, 0.05];
        let config = PivotConfig {
            pivot_count: 0,
            ..PivotConfig::default()
        };

        let result = choose_pivots(&query, &graph, &vectors, 0, config);
        assert!(matches!(result, Err(PivotError::InvalidPivotCount { .. })));
    }

    // P05.M4.12 — empty graph returns no pivots error
    #[test]
    fn p05_m4_12_empty_graph() {
        let graph = FlatGraph::new(1, 4).unwrap();
        let vectors = Float32Vectors::from_f32(&Vec::<Vec<f32>>::new()).unwrap();
        let query = [1.0_f32, 0.0];
        let config = PivotConfig {
            pivot_count: 3,
            ..PivotConfig::default()
        };

        let result = choose_pivots(&query, &graph, &vectors, 0, config);
        assert!(matches!(result, Err(PivotError::NoPivotsAvailable)));
    }

    // P05.M4.01 + M4.02 — pivots from entrypoint with deterministic ordering
    #[test]
    fn p05_m4_01_02_pivots_from_entrypoint_ordered() {
        let (graph, vectors, _) = tiny_fixture();
        let query = [0.95_f32, 0.05];
        let config = PivotConfig {
            pivot_count: 4,
            ..PivotConfig::default()
        };

        let pivots = choose_pivots(&query, &graph, &vectors, 0, config).unwrap();
        assert!(!pivots.is_empty());

        // The first pivot should be closest to the query.
        // Node 0 = [1.0, 0.0] and Node 2 = [0.9, 0.1] are closest to [0.95, 0.05]
        let first = pivots.first().map(|n| n.as_u32());
        assert!(
            first == Some(0) || first == Some(2),
            "first pivot should be closest to query, got {first:?}"
        );
    }

    // P05.M4.04 — select_descent_pivots from frontier entries
    #[test]
    fn p05_m4_04_select_descent_pivots() {
        let (graph, _, _) = tiny_fixture();
        let config = PivotConfig {
            pivot_count: 2,
            ..PivotConfig::default()
        };

        let entries = vec![
            crate::dfrr::frontier::FrontierEntry {
                node: make_node(3),
                rank: 0.8,
                raw_distance: 0.5,
                quality: crate::dfrr::frontier::FrontierQuality::Unclassified,
            },
            crate::dfrr::frontier::FrontierEntry {
                node: make_node(1),
                rank: 0.2,
                raw_distance: 0.1,
                quality: crate::dfrr::frontier::FrontierQuality::Unclassified,
            },
            crate::dfrr::frontier::FrontierEntry {
                node: make_node(0),
                rank: 0.1,
                raw_distance: 0.05,
                quality: crate::dfrr::frontier::FrontierQuality::Unclassified,
            },
        ];

        let pivots = select_descent_pivots(&entries, &graph, config);
        assert_eq!(pivots.len(), 2);
        // Should be sorted by rank: node 0 (rank 0.1), node 1 (rank 0.2)
        assert_eq!(pivots.first().copied().map(NodeId::as_u32), Some(0));
        assert_eq!(pivots.get(1).copied().map(NodeId::as_u32), Some(1));
    }

    #[test]
    fn select_descent_pivots_deduplicates_nodes() {
        let (graph, _, _) = tiny_fixture();
        let config = PivotConfig {
            pivot_count: 2,
            ..PivotConfig::default()
        };

        let entries = vec![
            crate::dfrr::frontier::FrontierEntry {
                node: make_node(0),
                rank: 0.1,
                raw_distance: 0.05,
                quality: crate::dfrr::frontier::FrontierQuality::Unclassified,
            },
            crate::dfrr::frontier::FrontierEntry {
                node: make_node(0),
                rank: 0.2,
                raw_distance: 0.06,
                quality: crate::dfrr::frontier::FrontierQuality::Unclassified,
            },
            crate::dfrr::frontier::FrontierEntry {
                node: make_node(1),
                rank: 0.3,
                raw_distance: 0.2,
                quality: crate::dfrr::frontier::FrontierQuality::Unclassified,
            },
        ];

        let pivots = select_descent_pivots(&entries, &graph, config);
        assert_eq!(pivots, vec![make_node(0), make_node(1)]);
    }

    // P05.M4.04 — descent pivots fallback to enterpoint on empty
    #[test]
    fn p05_m4_04_descent_pivots_fallback() {
        let (graph, _, _) = tiny_fixture();
        let config = PivotConfig {
            pivot_count: 2,
            ..PivotConfig::default()
        };

        let pivots = select_descent_pivots(&[], &graph, config);
        assert_eq!(pivots.len(), 1);
        assert_eq!(pivots.first().copied(), graph.enterpoint());
    }

    // P05.M4.10 — pivot selection for base level
    #[test]
    fn p05_m4_10_base_level_pivots() {
        let (graph, vectors, _) = tiny_fixture();
        let query = [0.5_f32, 0.5];
        let config = PivotConfig {
            pivot_count: 3,
            ..PivotConfig::default()
        };

        // Base level (0) should work
        let pivots = choose_pivots(&query, &graph, &vectors, 0, config).unwrap();
        assert!(!pivots.is_empty());
    }

    #[test]
    fn choose_pivots_with_routing_filters_non_admitted_clusters() {
        let (graph, vectors, _) = tiny_fixture();
        let query = [0.95_f32, 0.05];
        let config = PivotConfig {
            pivot_count: 4,
            ..PivotConfig::default()
        };
        let c0 = ClusterId::new(0).unwrap_or_else(|e| panic!("cluster id: {e}"));
        let c1 = ClusterId::new(1).unwrap_or_else(|e| panic!("cluster id: {e}"));
        let admitted_clusters = BTreeSet::from([c0]);
        let node_cluster_map = vec![Some(c0), Some(c1), Some(c0), Some(c1)];

        let pivots = choose_pivots_with_routing(
            &query,
            &graph,
            &vectors,
            0,
            config,
            Some(PivotRouting {
                node_cluster_map: &node_cluster_map,
                admitted_clusters: &admitted_clusters,
            }),
        )
        .unwrap();

        assert!(
            !pivots.is_empty(),
            "routing should still admit at least one pivot"
        );
        assert!(
            pivots.iter().all(|node| matches!(node.as_u32(), 0 | 2)),
            "routed pivots should only come from the admitted cluster, got {:?}",
            pivots.iter().map(|node| node.as_u32()).collect::<Vec<_>>()
        );
    }
}
