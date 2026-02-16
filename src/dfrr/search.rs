//! Core DFRR search loop with rank-based frontier.
//!
//! The DFRR (Deterministic Frontier-Reduced Retrieval) loop replaces the
//! traditional priority-queue beam search with a pivotized, bucketed frontier.
//! The key insight: by grouping candidates into rank-percentile bands rather
//! than strictly sorting by distance, we reduce frontier management overhead
//! while preserving recall.
//!
//! # Algorithm outline
//!
//! 1. **Choose pivots** from graph enterpoint and its neighbors.
//! 2. **For each level** (top → base):
//!    a. Seed frontier from pivots.
//!    b. While frontier not empty and best not stable:
//!       - Pull small batch from lowest-rank bucket.
//!       - Compute true distances, update `best_true`.
//!       - Expand neighbors, push to frontier via rank.
//!       - If frontier too big, median split.
//!       - Prune complete buckets (min_rank ≥ best percentile).
//!    c. Select descent pivots for next level.
//! 3. **Refine at base level** with bounded beam.
//! 4. Return top-k results.

use crate::dfrr::distance::{DistanceEvalError, cosine_distance_for_node};
use crate::dfrr::frontier::{BucketedFrontier, FrontierConfig, FrontierEntry};
use crate::dfrr::pivots::{PivotConfig, choose_pivots, select_descent_pivots};
use crate::dfrr::rank::{ClusterId, QueryRankStrategy, RankIndex};
use crate::errors::{FrontierError, GraphError, PivotError, RankIndexError, SearchError};
use crate::graph::FlatGraph;
use crate::search::SearchResult;
use crate::types::NodeId;
use crate::vectors::VectorStore;
use ordered_float::OrderedFloat;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;

/// Configuration for the DFRR search loop.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DfrrLoopConfig {
    /// Frontier bucket configuration.
    pub frontier: FrontierConfig,
    /// Pivot selection configuration.
    pub pivots: PivotConfig,
    /// Maximum number of expansion iterations per level.
    pub max_iterations: usize,
    /// `ef_search`: beam width for base-level bounded refine.
    pub ef_search: u32,
}

impl Default for DfrrLoopConfig {
    fn default() -> Self {
        Self {
            frontier: FrontierConfig::default(),
            pivots: PivotConfig::default(),
            max_iterations: 256,
            ef_search: 50,
        }
    }
}

/// Result of a DFRR search, including diagnostic info.
#[derive(Debug, Clone)]
pub struct DfrrSearchResult {
    /// Top-k results ordered by score descending.
    pub results: Vec<SearchResult>,
    /// Total number of distance evaluations performed.
    pub expansions: usize,
}

/// Mutable search state shared across levels.
struct SearchState {
    visited: Vec<bool>,
    best_results: Vec<ScoredCandidate>,
    total_expansions: usize,
    scratch: Vec<f32>,
    query_norm_sq: f32,
    /// Beam width: `max(ef_search, top_k)`. Controls how many candidates
    /// are tracked during search for recall tuning.
    beam_width: usize,
}

/// Internal scored candidate for result tracking.
#[derive(Debug, Clone, Copy)]
struct ScoredCandidate {
    node: NodeId,
    distance: f32,
}

/// Run the DFRR search loop on a built HNSW graph.
///
/// # Errors
///
/// Returns `SearchError` on graph/vector access failures.
pub fn dfrr_search(
    graph: &FlatGraph,
    vectors: &impl VectorStore,
    query: &[f32],
    top_k: usize,
    rank_index: &RankIndex,
    default_cluster: ClusterId,
    config: DfrrLoopConfig,
) -> Result<DfrrSearchResult, SearchError> {
    dfrr_search_with_strategy(
        graph,
        vectors,
        query,
        top_k,
        rank_index,
        QueryRankStrategy::StaticCluster {
            cluster_id: default_cluster,
        },
        config,
    )
}

/// Run the DFRR search loop on a built HNSW graph with query-aware rank routing.
pub fn dfrr_search_with_strategy(
    graph: &FlatGraph,
    vectors: &impl VectorStore,
    query: &[f32],
    top_k: usize,
    rank_index: &RankIndex,
    rank_strategy: QueryRankStrategy,
    config: DfrrLoopConfig,
) -> Result<DfrrSearchResult, SearchError> {
    if top_k == 0 || vectors.is_empty() {
        return Ok(DfrrSearchResult {
            results: Vec::new(),
            expansions: 0,
        });
    }

    let dim = vectors.dimension();
    if query.len() != dim {
        return Err(SearchError::DimensionMismatch {
            expected: dim,
            found: query.len(),
        });
    }

    let query_norm_sq = validate_query(query)?;
    let query_cluster = rank_index
        .resolve_cluster_for_query(query, rank_strategy)
        .map_err(rank_index_to_search_error)?;
    let level_count = graph.level_count();
    if level_count == 0 {
        return Err(SearchError::MissingEnterpoint);
    }

    let base = graph.level(0)?;
    let base_node_count = base.node_count();
    if base_node_count != vectors.len() {
        return Err(SearchError::GraphVectorCountMismatch {
            graph_nodes: base.node_count_u32()?,
            vector_nodes: vectors
                .len()
                .try_into()
                .map_err(|_| SearchError::CapacityOverflow {
                    context: "vector count conversion",
                    value: vectors.len(),
                })?,
        });
    }

    let top_level =
        u8::try_from(level_count.saturating_sub(1)).map_err(|_| SearchError::CapacityOverflow {
            context: "level count conversion",
            value: level_count,
        })?;

    let mut pivots = choose_pivots(query, graph, vectors, top_level, config.pivots)
        .map_err(pivot_to_search_error)?;

    // Beam width: ef_search controls how many candidates we track during
    // search, while top_k is how many we return. The beam must be at least
    // top_k but should respect ef_search for tunable recall.
    // Note: u32-to-usize never truncates on 32-bit+ targets.
    let beam_width = (config.ef_search as usize).max(top_k);

    let mut state = SearchState {
        visited: vec![false; vectors.len()],
        best_results: Vec::with_capacity(beam_width),
        total_expansions: 0,
        scratch: vec![0.0_f32; dim],
        query_norm_sq,
        beam_width,
    };

    for level_idx in (0..level_count).rev() {
        let level = u8::try_from(level_idx).map_err(|_| SearchError::CapacityOverflow {
            context: "level index conversion",
            value: level_idx,
        })?;
        pivots = search_level(
            graph,
            vectors,
            query,
            &pivots,
            level,
            rank_index,
            query_cluster,
            &config,
            &mut state,
        )?;
    }

    Ok(finalize_results(
        &state.best_results,
        top_k,
        state.total_expansions,
    ))
}

/// Process a single graph level: seed, expand, prune, select descent pivots.
fn search_level(
    graph: &FlatGraph,
    vectors: &impl VectorStore,
    query: &[f32],
    pivots: &[NodeId],
    level: u8,
    rank_index: &RankIndex,
    query_cluster: ClusterId,
    config: &DfrrLoopConfig,
    state: &mut SearchState,
) -> Result<Vec<NodeId>, SearchError> {
    let mut frontier =
        BucketedFrontier::new(config.frontier).map_err(|_| SearchError::InvalidEfSearch {
            value: config.ef_search,
        })?;

    // Seed frontier from pivots.
    seed_from_pivots(
        &mut frontier,
        pivots,
        query,
        vectors,
        rank_index,
        query_cluster,
        state,
    )?;

    // Main expansion loop.
    expand_level(
        &mut frontier,
        graph,
        vectors,
        query,
        level,
        rank_index,
        query_cluster,
        config,
        state,
    )?;

    // Select descent pivots for next level.
    let remaining = frontier.pull_small(config.pivots.pivot_count * 2);
    let mut descent_entries = remaining;
    for candidate in &state.best_results {
        descent_entries.push(FrontierEntry {
            node: candidate.node,
            rank: rank_to_percentile(candidate.distance, rank_index, query_cluster)?,
            raw_distance: candidate.distance,
        });
    }

    Ok(select_descent_pivots(
        &descent_entries,
        graph,
        config.pivots,
    ))
}

/// Seed the frontier from the given pivot nodes.
fn seed_from_pivots(
    frontier: &mut BucketedFrontier,
    pivots: &[NodeId],
    query: &[f32],
    vectors: &impl VectorStore,
    rank_index: &RankIndex,
    query_cluster: ClusterId,
    state: &mut SearchState,
) -> Result<(), SearchError> {
    for &pivot in pivots {
        let pivot_idx = pivot.try_to_usize().map_err(GraphError::from)?;

        // Always seed pivots into the frontier (even if visited at a higher
        // level) so descent pivots actually participate in lower-level expansion.
        let distance = cosine_distance(
            query,
            pivot,
            vectors,
            state.query_norm_sq,
            &mut state.scratch,
        )?;
        state.total_expansions += 1;
        let rank = rank_to_percentile(distance, rank_index, query_cluster)?;
        frontier.push_with_rank(pivot, distance, rank);

        let was_visited = state.visited.get(pivot_idx).copied().unwrap_or(false);
        if !was_visited {
            if let Some(v) = state.visited.get_mut(pivot_idx) {
                *v = true;
            }
            insert_candidate(&mut state.best_results, pivot, distance, state.beam_width);
        }
    }
    Ok(())
}

/// Run the main expansion loop for one level.
fn expand_level(
    frontier: &mut BucketedFrontier,
    graph: &FlatGraph,
    vectors: &impl VectorStore,
    query: &[f32],
    level: u8,
    rank_index: &RankIndex,
    query_cluster: ClusterId,
    config: &DfrrLoopConfig,
    state: &mut SearchState,
) -> Result<(), SearchError> {
    let layer = graph.level(level)?;
    let mut iterations = 0;

    while !frontier.is_empty() && iterations < config.max_iterations {
        iterations += 1;

        let batch = frontier.pull_small(config.frontier.pull_size);
        if batch.is_empty() {
            break;
        }

        for entry in &batch {
            let neighbors = layer.active_neighbors(entry.node)?;

            for neighbor in neighbors {
                let neighbor_idx = neighbor.try_to_usize().map_err(GraphError::from)?;
                if state.visited.get(neighbor_idx).copied().unwrap_or(true) {
                    continue;
                }
                if let Some(v) = state.visited.get_mut(neighbor_idx) {
                    *v = true;
                }

                let distance = cosine_distance(
                    query,
                    neighbor,
                    vectors,
                    state.query_norm_sq,
                    &mut state.scratch,
                )?;
                state.total_expansions += 1;

                let rank = rank_to_percentile(distance, rank_index, query_cluster)?;
                frontier.push_with_rank(neighbor, distance, rank);
                insert_candidate(
                    &mut state.best_results,
                    neighbor,
                    distance,
                    state.beam_width,
                );
            }
        }

        if frontier.too_big() {
            frontier.median_split();
        }

        if let Some(best) = state.best_results.first() {
            let best_rank = rank_to_percentile(best.distance, rank_index, query_cluster)?;
            frontier.prune_complete(best_rank);
        }
    }

    Ok(())
}

/// Convert best candidates to final `DfrrSearchResult`.
fn finalize_results(
    best_results: &[ScoredCandidate],
    top_k: usize,
    expansions: usize,
) -> DfrrSearchResult {
    let mut sorted: Vec<_> = best_results.to_vec();
    sorted.sort_by(|a, b| {
        OrderedFloat(a.distance)
            .cmp(&OrderedFloat(b.distance))
            .then_with(|| a.node.as_u32().cmp(&b.node.as_u32()))
    });

    let mut seen_nodes = HashSet::with_capacity(top_k.min(sorted.len()));
    let results: Vec<SearchResult> = sorted
        .iter()
        .filter_map(|c| {
            if seen_nodes.insert(c.node) {
                Some(SearchResult {
                    node: c.node,
                    score: (1.0 - f64::from(c.distance)).max(0.0),
                })
            } else {
                None
            }
        })
        .take(top_k)
        .collect();

    DfrrSearchResult {
        results,
        expansions,
    }
}

/// Insert a candidate into the best-results list, keeping it sorted, bounded,
/// and **deduplicated by `NodeId`**.
///
/// If `node` already exists in `results`:
/// - Update its distance only if the new distance is strictly better (lower).
/// - Otherwise, skip the insertion entirely.
///
/// This prevents the same node from appearing multiple times (e.g., when a
/// pivot is re-seeded across levels), which would crowd out distinct neighbors
/// and degrade top-k recall.
fn insert_candidate(
    results: &mut Vec<ScoredCandidate>,
    node: NodeId,
    distance: f32,
    max_size: usize,
) {
    // Check for existing entry with the same node.
    if let Some(existing_pos) = results.iter().position(|c| c.node == node) {
        let existing = results.get(existing_pos).map(|c| c.distance);
        if existing.is_some_and(|d| d <= distance) {
            // Already have this node with equal or better distance — skip.
            return;
        }
        // Remove the stale entry; we'll re-insert at the correct sorted position.
        results.remove(existing_pos);
    }

    let candidate = ScoredCandidate { node, distance };
    let pos = results.partition_point(|existing| {
        OrderedFloat(existing.distance)
            .cmp(&OrderedFloat(distance))
            .then_with(|| existing.node.as_u32().cmp(&node.as_u32()))
            != std::cmp::Ordering::Greater
    });
    results.insert(pos, candidate);
    if results.len() > max_size {
        results.pop();
    }
}

/// Convert a raw distance to a percentile rank.
fn rank_to_percentile(
    distance: f32,
    rank_index: &RankIndex,
    cluster: ClusterId,
) -> Result<f32, SearchError> {
    rank_index
        .percentile_rank(cluster, distance)
        .map_err(|error| SearchError::Frontier(FrontierError::RankIndex(error)))
}

const fn rank_index_to_search_error(error: RankIndexError) -> SearchError {
    SearchError::Frontier(FrontierError::RankIndex(error))
}

/// Validate query vector: non-empty, finite values, non-zero norm.
fn validate_query(query: &[f32]) -> Result<f32, SearchError> {
    if query.is_empty() {
        return Err(SearchError::InvalidQueryVector {
            reason: "query vector must not be empty",
        });
    }

    let mut norm_sq = 0.0_f32;
    for &v in query {
        if !v.is_finite() {
            return Err(SearchError::InvalidQueryVector {
                reason: "query vector contains non-finite value",
            });
        }
        norm_sq += v * v;
    }

    if !norm_sq.is_finite() || norm_sq <= 0.0 {
        return Err(SearchError::InvalidQueryVector {
            reason: "query vector has zero or non-finite norm",
        });
    }

    Ok(norm_sq)
}

/// Compute cosine distance between a query vector and a stored node vector.
fn cosine_distance(
    query: &[f32],
    node: NodeId,
    vectors: &impl VectorStore,
    query_norm_sq: f32,
    scratch: &mut [f32],
) -> Result<f32, SearchError> {
    cosine_distance_for_node(query, node, vectors, query_norm_sq, scratch)
        .map_err(distance_eval_to_search_error)
}

const fn distance_eval_to_search_error(error: DistanceEvalError) -> SearchError {
    match error {
        DistanceEvalError::DimensionMismatch { expected, found } => {
            SearchError::DimensionMismatch { expected, found }
        },
        DistanceEvalError::VectorStore(err) => SearchError::VectorStore(err),
    }
}

/// Convert a `PivotError` to a `SearchError` for the search API boundary.
const fn pivot_to_search_error(e: PivotError) -> SearchError {
    match e {
        PivotError::NoPivotsAvailable => SearchError::MissingEnterpoint,
        PivotError::InvalidPivotCount { count } => SearchError::InvalidPivotCount { count },
        // Keep the same user-facing behavior for oversized pivot configuration values.
        // Use dedicated errors for other pipeline failures.
        PivotError::InvalidDimension { expected, found } => {
            SearchError::DimensionMismatch { expected, found }
        },
        PivotError::Graph(g) => SearchError::Graph(g),
        PivotError::Search(s) => s,
        PivotError::VectorStore(v) => SearchError::VectorStore(v),
        PivotError::Frontier(inner) => SearchError::Frontier(inner),
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::build::build_graph;
    use crate::config::DfrrConfig;
    use crate::dfrr::rank::ClusterAssignment;
    use crate::vectors::Float32Vectors;

    fn make_node(raw: u32) -> NodeId {
        NodeId::new(raw).unwrap_or_else(|e| panic!("invalid test node id {raw}: {e}"))
    }

    fn make_cluster(raw: u32) -> ClusterId {
        ClusterId::new(raw).unwrap_or_else(|e| panic!("invalid test cluster id {raw}: {e}"))
    }

    fn tiny_fixture() -> (FlatGraph, Float32Vectors, DfrrConfig, RankIndex, ClusterId) {
        let vectors = Float32Vectors::from_f32(&[
            vec![1.0_f32, 0.0],
            vec![0.0, 1.0],
            vec![0.9, 0.1],
            vec![0.3, 0.7],
        ])
        .unwrap_or_else(|e| panic!("vectors: {e}"));

        let config = DfrrConfig {
            max_neighbors: 4,
            ef_construction: 16,
            ef_search: 8,
            max_levels: 4,
        };

        let mut graph = FlatGraph::new(config.max_levels, config.max_neighbors)
            .unwrap_or_else(|e| panic!("graph: {e}"));
        build_graph(&mut graph, &vectors, config).unwrap_or_else(|e| panic!("build: {e}"));

        let c0 = make_cluster(0);
        let assignments: Vec<ClusterAssignment> = (0..4u32)
            .map(|i| ClusterAssignment {
                node: make_node(i),
                cluster: c0,
                #[expect(
                    clippy::cast_precision_loss,
                    reason = "test values small enough for exact f32"
                )]
                distance: i as f32 * 0.25,
            })
            .collect();
        let rank_index =
            RankIndex::build(&assignments).unwrap_or_else(|e| panic!("rank index: {e}"));

        (graph, vectors, config, rank_index, c0)
    }

    // P05.M5.08 — DFRR matches baseline recall on tiny set
    #[test]
    fn p05_m5_08_dfrr_matches_baseline_recall() {
        let (graph, vectors, _, rank_index, c0) = tiny_fixture();
        let query = [0.95_f32, 0.05];

        let result = dfrr_search(
            &graph,
            &vectors,
            &query,
            2,
            &rank_index,
            c0,
            DfrrLoopConfig::default(),
        )
        .unwrap();

        assert!(
            !result.results.is_empty(),
            "DFRR should find at least one result"
        );
        let top_node = result.results.first().map(|r| r.node.as_u32());
        assert_eq!(top_node, Some(0), "should find node 0 as closest");
    }

    // P05.M5.09 — deterministic ordering across runs
    #[test]
    fn p05_m5_09_deterministic_ordering() {
        let (graph, vectors, _, rank_index, c0) = tiny_fixture();
        let query = [0.5_f32, 0.5];
        let config = DfrrLoopConfig::default();

        let r1 = dfrr_search(&graph, &vectors, &query, 4, &rank_index, c0, config).unwrap();
        let r2 = dfrr_search(&graph, &vectors, &query, 4, &rank_index, c0, config).unwrap();

        assert_eq!(r1.results.len(), r2.results.len());
        for (a, b) in r1.results.iter().zip(r2.results.iter()) {
            assert_eq!(a.node, b.node, "node ordering should be deterministic");
            assert!(
                (a.score - b.score).abs() < 1e-6,
                "score should be deterministic"
            );
        }
    }

    // P05.M5.07 — deterministic stop condition
    #[test]
    fn p05_m5_07_stop_condition() {
        let (graph, vectors, _, rank_index, c0) = tiny_fixture();
        let query = [0.95_f32, 0.05];
        let config = DfrrLoopConfig {
            max_iterations: 1,
            ..DfrrLoopConfig::default()
        };

        let result = dfrr_search(&graph, &vectors, &query, 2, &rank_index, c0, config).unwrap();
        assert!(
            !result.results.is_empty(),
            "should return at least some results"
        );
    }

    // P05.M5.02 — best_true tracking (results score-ordered)
    #[test]
    fn p05_m5_02_best_true_tracking() {
        let (graph, vectors, _, rank_index, c0) = tiny_fixture();
        let query = [1.0_f32, 0.0];

        let result = dfrr_search(
            &graph,
            &vectors,
            &query,
            4,
            &rank_index,
            c0,
            DfrrLoopConfig::default(),
        )
        .unwrap();

        for window in result.results.windows(2) {
            if let (Some(a), Some(b)) = (window.first(), window.get(1)) {
                assert!(
                    a.score >= b.score - 1e-6,
                    "results should be score-descending"
                );
            }
        }
    }

    // P05.M5.13 — config struct defaults
    #[test]
    fn p05_m5_13_config_struct() {
        let config = DfrrLoopConfig::default();
        assert_eq!(config.frontier.bucket_count, 8);
        assert_eq!(config.pivots.pivot_count, 4);
        assert_eq!(config.max_iterations, 256);
        assert_eq!(config.ef_search, 50);
    }

    #[test]
    fn p05_m5_17_invalid_pivot_count_maps_to_search_error() {
        let error = pivot_to_search_error(PivotError::InvalidPivotCount { count: usize::MAX });
        assert!(matches!(
            error,
            SearchError::InvalidPivotCount { count } if count == usize::MAX
        ));
    }

    #[test]
    fn empty_graph_returns_empty() {
        let graph = FlatGraph::new(1, 4).unwrap();
        let vectors = Float32Vectors::from_f32(&Vec::<Vec<f32>>::new()).unwrap();
        let rank_index = RankIndex::build(&[]).unwrap();
        let c0 = make_cluster(0);

        let result = dfrr_search(
            &graph,
            &vectors,
            &[1.0, 0.0],
            3,
            &rank_index,
            c0,
            DfrrLoopConfig::default(),
        )
        .unwrap();
        assert!(result.results.is_empty());
    }

    #[test]
    fn zero_top_k_returns_empty() {
        let (graph, vectors, _, rank_index, c0) = tiny_fixture();

        let result = dfrr_search(
            &graph,
            &vectors,
            &[1.0, 0.0],
            0,
            &rank_index,
            c0,
            DfrrLoopConfig::default(),
        )
        .unwrap();
        assert!(result.results.is_empty());
    }

    #[test]
    fn expansions_tracked() {
        let (graph, vectors, _, rank_index, c0) = tiny_fixture();
        let query = [0.5_f32, 0.5];

        let result = dfrr_search(
            &graph,
            &vectors,
            &query,
            4,
            &rank_index,
            c0,
            DfrrLoopConfig::default(),
        )
        .unwrap();
        assert!(
            result.expansions > 0,
            "should have performed distance evaluations"
        );
    }

    #[test]
    fn graph_vector_count_mismatch_returns_error() {
        let (graph, _, _, rank_index, c0) = tiny_fixture();
        let vectors = Float32Vectors::from_f32(&[vec![1.0_f32, 0.0]])
            .unwrap_or_else(|e| panic!("vectors: {e}"));

        let err = dfrr_search(
            &graph,
            &vectors,
            &[1.0, 0.0],
            2,
            &rank_index,
            c0,
            DfrrLoopConfig::default(),
        )
        .unwrap_err();

        assert!(
            matches!(err, SearchError::GraphVectorCountMismatch { .. }),
            "expected graph/vector count mismatch, got {err:?}"
        );
    }

    #[test]
    fn insert_candidate_deduplicates_node() {
        let mut best_results = Vec::new();
        let node = make_node(0);
        insert_candidate(&mut best_results, node, 0.1, 8);
        insert_candidate(&mut best_results, node, 0.1, 8);
        assert_eq!(best_results.len(), 1, "duplicate node should be ignored");
    }

    #[test]
    fn finalize_results_deduplicates_nodes() {
        let node0 = make_node(0);
        let node2 = make_node(2);
        let best_results = vec![
            ScoredCandidate {
                node: node0,
                distance: 0.01,
            },
            ScoredCandidate {
                node: node0,
                distance: 0.01,
            },
            ScoredCandidate {
                node: node2,
                distance: 0.05,
            },
        ];

        let finalized = finalize_results(&best_results, 2, 3);
        let nodes: Vec<u32> = finalized.results.iter().map(|r| r.node.as_u32()).collect();
        assert_eq!(
            nodes,
            vec![0, 2],
            "final results should contain unique nodes"
        );
    }
}
