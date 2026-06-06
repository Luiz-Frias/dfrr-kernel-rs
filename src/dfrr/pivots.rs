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
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::cell::RefCell;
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

/// Reusable scratch space for query-time pivot collection.
#[derive(Debug)]
pub struct PivotScratch {
    seen_marks: Vec<u32>,
    visit_token: u32,
    first_hop: Vec<NodeId>,
    candidate_nodes: Vec<NodeId>,
    candidates: Vec<ScoredPivot>,
}

thread_local! {
    static PIVOT_SCORE_SCRATCH: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
}

impl PivotScratch {
    /// Allocate scratch buffers sized for the current vector store and graph fanout.
    #[must_use]
    pub fn new(_dimension: usize, node_count: usize, max_neighbors: usize) -> Self {
        let candidate_cap = max_neighbors
            .saturating_mul(max_neighbors.saturating_add(2))
            .max(1);
        Self {
            seen_marks: vec![0_u32; node_count],
            visit_token: 0,
            first_hop: Vec::with_capacity(max_neighbors.max(1)),
            candidate_nodes: Vec::with_capacity(candidate_cap),
            candidates: Vec::with_capacity(candidate_cap),
        }
    }

    fn next_visit_token(&mut self) -> u32 {
        self.visit_token = self.visit_token.wrapping_add(1);
        if self.visit_token == 0 {
            self.seen_marks.fill(0);
            self.visit_token = 1;
        }
        self.visit_token
    }

    fn mark_seen(&mut self, node: NodeId) -> bool {
        let idx = node.as_u32() as usize;
        let token = self.next_visit_token_if_needed();
        self.seen_marks.get_mut(idx).is_some_and(|slot| {
            let was_seen = *slot == token;
            *slot = token;
            was_seen
        })
    }

    fn next_visit_token_if_needed(&mut self) -> u32 {
        if self.visit_token == 0 {
            self.next_visit_token()
        } else {
            self.visit_token
        }
    }

    fn reset_for_query(&mut self) {
        let _ = self.next_visit_token();
        self.first_hop.clear();
        self.candidate_nodes.clear();
        self.candidates.clear();
    }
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
    vectors: &(impl VectorStore + Sync),
    level: u8,
    config: PivotConfig,
) -> Result<Vec<NodeId>, PivotError> {
    let max_neighbors = graph
        .level(level)
        .map_or(32, |layer| layer.max_neighbors() as usize);
    let mut scratch = PivotScratch::new(vectors.dimension(), vectors.len(), max_neighbors);
    choose_pivots_with_routing_in(query, graph, vectors, level, config, None, &mut scratch)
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
    vectors: &(impl VectorStore + Sync),
    level: u8,
    config: PivotConfig,
    routing: Option<PivotRouting<'_>>,
) -> Result<Vec<NodeId>, PivotError> {
    let max_neighbors = graph
        .level(level)
        .map_or(32, |layer| layer.max_neighbors() as usize);
    let mut scratch = PivotScratch::new(vectors.dimension(), vectors.len(), max_neighbors);
    choose_pivots_with_routing_in(query, graph, vectors, level, config, routing, &mut scratch)
}

/// Choose pivots using caller-provided reusable scratch space.
pub fn choose_pivots_with_routing_in(
    query: &[f32],
    graph: &FlatGraph,
    vectors: &(impl VectorStore + Sync),
    level: u8,
    config: PivotConfig,
    routing: Option<PivotRouting<'_>>,
    pivot_scratch: &mut PivotScratch,
) -> Result<Vec<NodeId>, PivotError> {
    config.validate()?;
    pivot_scratch.reset_for_query();
    let query_norm_sq = query_norm_sq(query);

    let enterpoint = graph
        .entrypoint_for_level(level)
        .ok_or(PivotError::NoPivotsAvailable)?;
    let layer = graph.level(level)?;

    collect_entrypoint_pivot(
        query,
        vectors,
        query_norm_sq,
        enterpoint,
        routing,
        pivot_scratch,
    );
    collect_first_hop_pivots(
        query,
        vectors,
        query_norm_sq,
        layer,
        enterpoint,
        routing,
        pivot_scratch,
    )?;
    collect_second_hop_pivots(query, vectors, query_norm_sq, layer, routing, pivot_scratch);
    score_pivot_candidates(query, vectors, query_norm_sq, pivot_scratch)?;

    trace!(
        phase = "pivot_candidates",
        level,
        enterpoint = enterpoint.as_u32(),
        candidate_count = pivot_scratch.candidates.len(),
        candidates = ?pivot_scratch
            .candidates
            .iter()
            .map(|candidate| (candidate.node.as_u32(), candidate.distance))
            .collect::<Vec<_>>(),
        "dfrr collected raw pivot candidates"
    );

    // Sort: distance ascending, then node id ascending (deterministic).
    pivot_scratch.candidates.sort_by(|a, b| {
        OrderedFloat(a.distance)
            .cmp(&OrderedFloat(b.distance))
            .then_with(|| a.node.as_u32().cmp(&b.node.as_u32()))
    });

    trace!(
        phase = "pivot_candidates_sorted",
        level,
        candidate_count = pivot_scratch.candidates.len(),
        candidates = ?pivot_scratch
            .candidates
            .iter()
            .map(|candidate| (candidate.node.as_u32(), candidate.distance))
            .collect::<Vec<_>>(),
        "dfrr sorted pivot candidates"
    );

    // Take up to pivot_count.
    let pivots: Vec<NodeId> = pivot_scratch
        .candidates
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

fn collect_entrypoint_pivot(
    query: &[f32],
    vectors: &impl VectorStore,
    query_norm_sq: f32,
    enterpoint: NodeId,
    routing: Option<PivotRouting<'_>>,
    pivot_scratch: &mut PivotScratch,
) {
    if pivot_routing_allows_node(routing, enterpoint) {
        let _ = query;
        let _ = vectors;
        let _ = query_norm_sq;
        pivot_scratch.candidate_nodes.push(enterpoint);
    }
    let _ = pivot_scratch.mark_seen(enterpoint);
}

fn collect_first_hop_pivots(
    query: &[f32],
    vectors: &impl VectorStore,
    query_norm_sq: f32,
    layer: &crate::graph::LevelGraph,
    enterpoint: NodeId,
    routing: Option<PivotRouting<'_>>,
    pivot_scratch: &mut PivotScratch,
) -> Result<(), PivotError> {
    let neighbors = layer.active_neighbors(enterpoint)?;
    for neighbor in neighbors {
        if pivot_scratch.mark_seen(neighbor) || !pivot_routing_allows_node(routing, neighbor) {
            continue;
        }
        let _ = query;
        let _ = vectors;
        let _ = query_norm_sq;
        pivot_scratch.candidate_nodes.push(neighbor);
        pivot_scratch.first_hop.push(neighbor);
    }
    Ok(())
}

fn collect_second_hop_pivots(
    query: &[f32],
    vectors: &impl VectorStore,
    query_norm_sq: f32,
    layer: &crate::graph::LevelGraph,
    routing: Option<PivotRouting<'_>>,
    pivot_scratch: &mut PivotScratch,
) {
    let first_hop_nodes = pivot_scratch.first_hop.clone();
    for hop_node in first_hop_nodes {
        if let Ok(hop_neighbors) = layer.active_neighbors(hop_node) {
            for neighbor in hop_neighbors {
                if pivot_scratch.mark_seen(neighbor)
                    || !pivot_routing_allows_node(routing, neighbor)
                {
                    continue;
                }
                let _ = query;
                let _ = vectors;
                let _ = query_norm_sq;
                pivot_scratch.candidate_nodes.push(neighbor);
            }
        }
    }
}

fn score_pivot_candidates(
    query: &[f32],
    vectors: &(impl VectorStore + Sync),
    query_norm_sq: f32,
    pivot_scratch: &mut PivotScratch,
) -> Result<(), PivotError> {
    pivot_scratch.candidates.clear();
    if pivot_scratch.candidate_nodes.is_empty() {
        return Ok(());
    }

    let dimension = vectors.dimension();
    let scored = pivot_scratch
        .candidate_nodes
        .par_iter()
        .map(|&node| {
            PIVOT_SCORE_SCRATCH.with(|scratch| {
                let mut scratch = scratch.borrow_mut();
                if scratch.len() != dimension {
                    scratch.resize(dimension, 0.0);
                }
                let distance =
                    cosine_distance(query, node, vectors, query_norm_sq, scratch.as_mut_slice())?;
                Ok::<_, PivotError>(ScoredPivot { node, distance })
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    pivot_scratch.candidates = scored;
    Ok(())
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
                routing_rank: 0.8,
                candidate_lower_bound: 0.0,
                candidate_pq_lower_bound: 0.0,
                deferred_pq: false,
                quality: crate::dfrr::frontier::FrontierQuality::Unclassified,
            },
            crate::dfrr::frontier::FrontierEntry {
                node: make_node(1),
                rank: 0.2,
                raw_distance: 0.1,
                routing_rank: 0.2,
                candidate_lower_bound: 0.0,
                candidate_pq_lower_bound: 0.0,
                deferred_pq: false,
                quality: crate::dfrr::frontier::FrontierQuality::Unclassified,
            },
            crate::dfrr::frontier::FrontierEntry {
                node: make_node(0),
                rank: 0.1,
                raw_distance: 0.05,
                routing_rank: 0.1,
                candidate_lower_bound: 0.0,
                candidate_pq_lower_bound: 0.0,
                deferred_pq: false,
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
                routing_rank: 0.1,
                candidate_lower_bound: 0.0,
                candidate_pq_lower_bound: 0.0,
                deferred_pq: false,
                quality: crate::dfrr::frontier::FrontierQuality::Unclassified,
            },
            crate::dfrr::frontier::FrontierEntry {
                node: make_node(0),
                rank: 0.2,
                raw_distance: 0.06,
                routing_rank: 0.2,
                candidate_lower_bound: 0.0,
                candidate_pq_lower_bound: 0.0,
                deferred_pq: false,
                quality: crate::dfrr::frontier::FrontierQuality::Unclassified,
            },
            crate::dfrr::frontier::FrontierEntry {
                node: make_node(1),
                rank: 0.3,
                raw_distance: 0.2,
                routing_rank: 0.3,
                candidate_lower_bound: 0.0,
                candidate_pq_lower_bound: 0.0,
                deferred_pq: false,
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
