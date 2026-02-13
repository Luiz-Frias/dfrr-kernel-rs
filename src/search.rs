//! Baseline search primitives for Phase 04 milestone.
//!
//! Search stays intentionally simple:
//! - cosine distance is computed against the current graph row store
//! - upper levels use greedy descent
//! - base level uses a bounded beam with a visited bitset
//! - deterministic ordering is by distance then `NodeId`
//! - deleted nodes are ignored and filtered from final output

use crate::config::DfrrConfig;
use crate::errors::{GraphError, SearchError};
use crate::graph::FlatGraph;
use crate::types::NodeId;
use crate::vectors::VectorStore;
use std::cmp::Ordering;

/// Typed search configuration for baseline `P04.M2` query path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DfrrSearchConfig {
    /// Beam width for base-layer search and visited expansion.
    pub ef_search: u32,
}

impl DfrrSearchConfig {
    /// New configuration with explicit search width.
    pub const fn new(ef_search: u32) -> Self {
        Self { ef_search }
    }

    /// Build from a global config, keeping the search width only.
    pub const fn from_dfrr_config(config: DfrrConfig) -> Self {
        Self {
            ef_search: config.ef_search,
        }
    }

    /// Ensure `ef_search` is safe and non-zero.
    pub const fn validate(self) -> Result<(), SearchError> {
        if self.ef_search == 0 {
            return Err(SearchError::InvalidEfSearch {
                value: self.ef_search,
            });
        }
        Ok(())
    }

    const fn ef_search_usize(self) -> usize {
        self.ef_search as usize
    }
}

/// Search result with deterministic ordering fields.
#[derive(Debug, Clone, PartialEq)]
pub struct SearchResult {
    /// Matched node identifier.
    pub node: NodeId,
    /// Higher score means stronger cosine affinity.
    pub score: f64,
}

#[derive(Clone, Copy, Debug)]
struct Candidate {
    node: NodeId,
    distance: f64,
}

struct SearchContext<'a> {
    query: &'a [f32],
    query_norm_squared: f64,
    deleted_bitmap: Option<&'a [u8]>,
    scratch: &'a mut [f32],
}

/// Search from an entered graph using the baseline algorithm.
pub fn search(
    graph: &FlatGraph,
    vectors: &impl VectorStore,
    query: &[f32],
    top_k: usize,
    config: DfrrSearchConfig,
) -> Result<Vec<SearchResult>, SearchError> {
    search_with_deleted(graph, vectors, query, top_k, config, None)
}

/// Search with an optional deleted-node bitmap.
pub fn search_with_deleted(
    graph: &FlatGraph,
    vectors: &impl VectorStore,
    query: &[f32],
    top_k: usize,
    config: DfrrSearchConfig,
    deleted: Option<&[u8]>,
) -> Result<Vec<SearchResult>, SearchError> {
    if top_k == 0 {
        return Ok(Vec::new());
    }

    config.validate()?;
    let base = graph.level(0)?;
    let node_count = base.node_count();
    if node_count != vectors.len() {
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

    if node_count == 0 {
        return Ok(Vec::new());
    }

    validate_level_count(graph)?;
    validate_layout_nodes(graph, node_count)?;
    let deleted_bitmap = validate_deleted_bitmap(deleted, node_count)?;

    let expected_dimension = vectors.dimension();
    if expected_dimension != query.len() {
        return Err(SearchError::DimensionMismatch {
            expected: expected_dimension,
            found: query.len(),
        });
    }
    if query.is_empty() {
        return Ok(Vec::new());
    }

    let query_norm_squared = validate_query_vector(query)?;
    let mut scratch = vec![0.0_f32; expected_dimension];
    let mut enterpoint = graph.enterpoint().ok_or(SearchError::MissingEnterpoint)?;
    let mut search_context = SearchContext {
        query,
        query_norm_squared,
        deleted_bitmap,
        scratch: scratch.as_mut_slice(),
    };

    let level_count = graph.level_count();
    for level_index in (1..level_count).rev() {
        let level = u8::try_from(level_index).map_err(|_| SearchError::CapacityOverflow {
            context: "level index conversion",
            value: level_index,
        })?;
        enterpoint = greedy_search_level(graph, vectors, level, enterpoint, &mut search_context)?;
    }

    let candidates = search_base_level(
        graph.level(0)?,
        vectors,
        enterpoint,
        config.ef_search_usize(),
        &mut search_context,
    )?;

    let mut results = Vec::new();
    for candidate in candidates {
        if is_deleted(search_context.deleted_bitmap, candidate.node)? {
            continue;
        }
        results.push(SearchResult {
            node: candidate.node,
            score: (1.0 - candidate.distance).max(0.0),
        });
    }
    results.sort_by(compare_results);
    results.truncate(top_k);

    Ok(results)
}

const fn validate_level_count(graph: &FlatGraph) -> Result<(), SearchError> {
    let level_count = graph.level_count();
    if level_count == 0 {
        return Err(SearchError::MissingEnterpoint);
    }
    Ok(())
}

fn validate_layout_nodes(graph: &FlatGraph, expected_nodes: usize) -> Result<(), SearchError> {
    let expected_nodes_u32 =
        u32::try_from(expected_nodes).map_err(|_| SearchError::CapacityOverflow {
            context: "node count conversion",
            value: expected_nodes,
        })?;

    for level in 0..graph.level_count() {
        let level_graph =
            graph.level(
                u8::try_from(level).map_err(|_| SearchError::CapacityOverflow {
                    context: "level index conversion",
                    value: level,
                })?,
            )?;
        let level_nodes_u32 = level_graph.node_count_u32()?;
        if level_nodes_u32 != expected_nodes_u32 {
            return Err(SearchError::InconsistentGraphLevels {
                level: u8::try_from(level).map_err(|_| SearchError::CapacityOverflow {
                    context: "level index conversion",
                    value: level,
                })?,
                found: level_nodes_u32,
                expected: expected_nodes_u32,
            });
        }
    }

    Ok(())
}

const fn validate_deleted_bitmap(
    deleted: Option<&[u8]>,
    node_count: usize,
) -> Result<Option<&[u8]>, SearchError> {
    let Some(deleted) = deleted else {
        return Ok(None);
    };

    if deleted.len() != node_count {
        return Err(SearchError::InvalidDeletedBitmapLength {
            expected: node_count,
            found: deleted.len(),
        });
    }

    Ok(Some(deleted))
}

fn validate_query_vector(query: &[f32]) -> Result<f64, SearchError> {
    if query.is_empty() {
        return Err(SearchError::InvalidQueryVector {
            reason: "query vector must not be empty",
        });
    }

    let mut norm_squared = 0.0_f64;
    for value in query {
        if !value.is_finite() {
            return Err(SearchError::InvalidQueryVector {
                reason: "query vector contains non-finite value",
            });
        }
        let value = f64::from(*value);
        norm_squared += value * value;
    }

    if !norm_squared.is_finite() || norm_squared <= 0.0 {
        return Err(SearchError::InvalidQueryVector {
            reason: "query vector has zero or non-finite norm",
        });
    }

    Ok(norm_squared)
}

fn cosine_distance_to_node(
    vectors: &impl VectorStore,
    node: NodeId,
    query: &[f32],
    query_norm_squared: f64,
    scratch: &mut [f32],
) -> Result<f64, SearchError> {
    vectors.dequantize_into(node, scratch)?;

    let mut numerator = 0.0_f64;
    let mut denominator = 0.0_f64;
    for (query_value, stored_value) in query.iter().copied().zip(scratch.iter().copied()) {
        if !stored_value.is_finite() {
            return Err(SearchError::InvalidQueryVector {
                reason: "stored vector contains non-finite value",
            });
        }
        numerator += f64::from(query_value) * f64::from(stored_value);
        denominator += f64::from(stored_value) * f64::from(stored_value);
    }

    if denominator <= 0.0 {
        return Ok(1.0);
    }

    let denom = (query_norm_squared * denominator).sqrt();
    if denom <= 0.0 || !denom.is_finite() {
        return Ok(1.0);
    }

    let mut cosine = numerator / denom;
    cosine = cosine.clamp(-1.0, 1.0);
    Ok(1.0 - cosine)
}

fn greedy_search_level(
    graph: &FlatGraph,
    vectors: &impl VectorStore,
    level: u8,
    mut current: NodeId,
    search_context: &mut SearchContext<'_>,
) -> Result<NodeId, SearchError> {
    let layer = graph.level(level)?;

    loop {
        let mut next = current;
        let mut next_distance = cosine_distance_to_node(
            vectors,
            current,
            search_context.query,
            search_context.query_norm_squared,
            search_context.scratch,
        )?;

        for neighbor in layer.active_neighbors(current)? {
            if is_deleted(search_context.deleted_bitmap, neighbor)? {
                continue;
            }

            let candidate_distance = cosine_distance_to_node(
                vectors,
                neighbor,
                search_context.query,
                search_context.query_norm_squared,
                search_context.scratch,
            )?;
            if compare_candidates(
                Candidate {
                    node: neighbor,
                    distance: candidate_distance,
                },
                Candidate {
                    node: next,
                    distance: next_distance,
                },
            ) == Ordering::Less
            {
                next = neighbor;
                next_distance = candidate_distance;
            }
        }

        if next == current {
            return Ok(current);
        }
        current = next;
    }
}

fn search_base_level(
    layer: &crate::graph::LevelGraph,
    vectors: &impl VectorStore,
    start: NodeId,
    ef_search: usize,
    search_context: &mut SearchContext<'_>,
) -> Result<Vec<Candidate>, SearchError> {
    let node_count = layer.node_count();
    let mut visited = vec![false; node_count];

    let start_index = start.try_to_usize().map_err(GraphError::from)?;
    if start_index >= visited.len() {
        return Err(SearchError::Graph(GraphError::InvalidNodeIndex {
            node: start.as_u32(),
            node_count: layer.node_count_u32()?,
        }));
    }

    if let Some(start_slot) = visited.get_mut(start_index) {
        *start_slot = true;
    } else {
        return Err(SearchError::Graph(GraphError::InvalidNodeIndex {
            node: start.as_u32(),
            node_count: layer.node_count_u32()?,
        }));
    }
    let mut candidates = Vec::new();
    let mut to_process = Vec::new();
    let start_distance = cosine_distance_to_node(
        vectors,
        start,
        search_context.query,
        search_context.query_norm_squared,
        search_context.scratch,
    )?;
    insert_ordered(
        &mut candidates,
        Candidate {
            node: start,
            distance: start_distance,
        },
    );
    insert_ordered(
        &mut to_process,
        Candidate {
            node: start,
            distance: start_distance,
        },
    );

    let mut cursor = 0usize;
    while cursor < to_process.len() {
        let Some(current) = to_process.get(cursor).copied() else {
            break;
        };
        cursor += 1;

        let Some(worst) = candidates.last().copied() else {
            break;
        };
        let layer_node_count = layer.node_count_u32()?;

        if compare_candidates(current, worst) == Ordering::Greater {
            continue;
        }

        for neighbor in layer.active_neighbors(current.node)? {
            if is_deleted(search_context.deleted_bitmap, neighbor)? {
                continue;
            }

            let neighbor_index = neighbor.try_to_usize().map_err(GraphError::from)?;
            let was_visited = visited.get_mut(neighbor_index).ok_or_else(|| {
                SearchError::Graph(GraphError::InvalidNodeIndex {
                    node: neighbor.as_u32(),
                    node_count: layer_node_count,
                })
            })?;
            if *was_visited {
                continue;
            }
            *was_visited = true;

            let candidate_distance = cosine_distance_to_node(
                vectors,
                neighbor,
                search_context.query,
                search_context.query_norm_squared,
                search_context.scratch,
            )?;
            let candidate = Candidate {
                node: neighbor,
                distance: candidate_distance,
            };

            if candidates.len() < ef_search {
                insert_ordered(&mut candidates, candidate);
                insert_ordered(&mut to_process, candidate);
            } else if compare_candidates(candidate, worst) == Ordering::Less {
                insert_ordered(&mut candidates, candidate);
                candidates.pop();
                insert_ordered(&mut to_process, candidate);
            }
        }
    }

    Ok(candidates)
}

fn is_deleted(deleted_bitmap: Option<&[u8]>, node: NodeId) -> Result<bool, SearchError> {
    let Some(bitmap) = deleted_bitmap else {
        return Ok(false);
    };

    let index = node.try_to_usize().map_err(GraphError::from)?;
    let raw = bitmap.get(index).copied().unwrap_or(0u8);
    Ok(raw != 0)
}

fn insert_ordered(list: &mut Vec<Candidate>, candidate: Candidate) {
    let insertion_point = list
        .partition_point(|existing| compare_candidates(*existing, candidate) != Ordering::Greater);
    list.insert(insertion_point, candidate);
}

fn compare_candidates(left: Candidate, right: Candidate) -> Ordering {
    match left
        .distance
        .partial_cmp(&right.distance)
        .unwrap_or_else(|| left.distance.to_bits().cmp(&right.distance.to_bits()))
    {
        Ordering::Equal => left.node.as_u32().cmp(&right.node.as_u32()),
        ordering => ordering,
    }
}

fn compare_results(left: &SearchResult, right: &SearchResult) -> Ordering {
    match right
        .score
        .partial_cmp(&left.score)
        .unwrap_or_else(|| right.score.to_bits().cmp(&left.score.to_bits()))
    {
        Ordering::Equal => left.node.as_u32().cmp(&right.node.as_u32()),
        ordering => ordering,
    }
}

#[cfg(test)]
mod tests {
    use super::{DfrrSearchConfig, SearchError, search};
    use crate::{DfrrConfig, Float32Vectors, build_graph};

    fn tiny_fixture() -> Result<(crate::FlatGraph, Float32Vectors), Box<dyn std::error::Error>> {
        let vectors = Float32Vectors::from_f32(&[
            vec![1.0_f32, 0.0_f32],
            vec![0.0_f32, 1.0_f32],
            vec![0.9_f32, 0.1_f32],
            vec![0.3_f32, 0.7_f32],
        ])?;
        let config = DfrrConfig {
            max_neighbors: 4,
            ef_construction: 16,
            ef_search: 8,
            max_levels: 4,
        };
        let mut graph = crate::FlatGraph::new(config.max_levels, config.max_neighbors)?;
        let _ = build_graph(&mut graph, &vectors, config)?;
        Ok((graph, vectors))
    }

    #[test]
    fn p04_m2_07_nearest_neighbor_on_tiny_dataset() -> Result<(), Box<dyn std::error::Error>> {
        let (graph, vectors) = tiny_fixture()?;
        let query = [0.95_f32, 0.05_f32];

        let results = search(&graph, &vectors, &query, 1, DfrrSearchConfig::new(16))?;
        let neighbor = results
            .first()
            .map(|item| item.node)
            .ok_or(SearchError::MissingEnterpoint)?;
        assert_eq!(neighbor.as_u32(), 0);
        Ok(())
    }

    #[test]
    fn p04_m2_08_deterministic_tie_breaking() -> Result<(), Box<dyn std::error::Error>> {
        let vectors = Float32Vectors::from_f32(&[
            vec![1.0_f32, 0.0_f32],
            vec![1.0_f32, 0.0_f32],
            vec![0.0_f32, 1.0_f32],
        ])?;
        let config = DfrrConfig {
            max_neighbors: 4,
            ef_construction: 16,
            ef_search: 8,
            max_levels: 4,
        };
        let mut graph = crate::FlatGraph::new(config.max_levels, config.max_neighbors)?;
        let _ = build_graph(&mut graph, &vectors, config)?;

        let query = [1.0_f32, 0.0_f32];
        let results = search(&graph, &vectors, &query, 2, DfrrSearchConfig::new(16))?;

        assert_eq!(results.len(), 2);
        assert_eq!(results[0].node.as_u32(), 0);
        assert_eq!(results[1].node.as_u32(), 1);
        assert!((results[0].score - results[1].score).abs() < 1e-6);
        Ok(())
    }

    #[test]
    fn p04_m2_09_empty_index_returns_empty() -> Result<(), Box<dyn std::error::Error>> {
        let graph = crate::FlatGraph::new(1, 4)?;
        let vectors = Float32Vectors::from_f32(&Vec::<Vec<f32>>::new())?;
        let query = [];
        let results = search(&graph, &vectors, &query, 3, DfrrSearchConfig::new(4))?;
        assert!(results.is_empty());
        Ok(())
    }

    #[test]
    fn p04_m4_08_ef_search_rejects_zero() -> Result<(), Box<dyn std::error::Error>> {
        let error = DfrrSearchConfig::new(0).validate();
        assert!(matches!(
            error,
            Err(SearchError::InvalidEfSearch { value }) if value == 0
        ));

        let ok = DfrrSearchConfig::new(1).validate();
        assert!(ok.is_ok());
        Ok(())
    }
}
