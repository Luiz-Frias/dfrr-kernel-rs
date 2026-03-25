//! Reverse Cuthill-McKee (RCM) graph reordering for cache-friendly traversal.
//!
//! Graph traversal in HNSW-style algorithms follows neighbor pointers that
//! scatter randomly across memory. RCM reorders node IDs so that graph
//! neighbors are physically adjacent, converting random DRAM accesses into
//! sequential patterns that the hardware prefetcher can predict.
//!
//! # Algorithm
//!
//! 1. Find a peripheral node (minimum degree on the base layer).
//! 2. BFS from that node, sorting unvisited neighbors by ascending degree
//!    (with deterministic tie-breaking by `NodeId`).
//! 3. Reverse the BFS ordering to produce the RCM permutation.
//! 4. Apply the permutation to all node-indexed structures.
//!
//! # When to apply
//!
//! Call [`reorder_graph`] **after** graph construction and **before** the
//! rank index is built, so clustering sees the reordered vectors.

use std::collections::VecDeque;

use crate::build_telemetry::StageTelemetry;
use crate::errors::{BuildError, GraphError};
use crate::graph::{EMPTY_NEIGHBOR, FlatGraph, LevelGraph};
use crate::types::NodeId;
use crate::vectors::{BinaryVectors, Float32Vectors, VectorStore};
use semantic_code_shared::CancellationToken;
use tracing::instrument;

const REORDER_STAGE: &str = "reorder";

/// Compute the Reverse Cuthill-McKee ordering on the given level.
///
/// Returns `perm` where `perm[new_id] = old_id`.
fn rcm_ordering(
    level: &LevelGraph,
    cancellation: Option<&CancellationToken>,
    telemetry: &mut StageTelemetry,
) -> Result<Vec<usize>, BuildError> {
    let n = level.node_count();
    if n == 0 {
        return Ok(Vec::new());
    }

    // Find peripheral node: minimum degree with deterministic tie-break.
    let mut start_node = 0_usize;
    let mut min_degree = usize::MAX;
    for i in 0..n {
        if i % 256 == 0 {
            check_reorder_cancelled(cancellation, "reorder-ordering")?;
            maybe_emit_reorder_heartbeat(telemetry, n, i, "reorder-ordering");
        }
        let node = NodeId::try_from_usize(i)?;
        let deg = level.degree(node)?;
        if deg < min_degree || (deg == min_degree && i < start_node) {
            min_degree = deg;
            start_node = i;
        }
    }

    // BFS with degree-sorted neighbor expansion.
    let mut visited = vec![false; n];
    let mut order = Vec::with_capacity(n);
    let mut queue = VecDeque::with_capacity(n);

    // We may have disconnected components, so loop until all nodes are covered.
    let mut seed = start_node;
    loop {
        if visited.get(seed).copied().unwrap_or(true) {
            // Find next unvisited node (if any).
            match visited.iter().position(|&v| !v) {
                Some(next) => seed = next,
                None => break,
            }
        }

        if let Some(v) = visited.get_mut(seed) {
            *v = true;
        }
        queue.push_back(seed);
        order.push(seed);

        while let Some(current) = queue.pop_front() {
            if order.len() % 256 == 0 {
                check_reorder_cancelled(cancellation, "reorder-bfs")?;
                maybe_emit_reorder_heartbeat(telemetry, n, order.len(), "reorder-bfs");
            }
            let current_node = NodeId::try_from_usize(current)?;
            let neighbors = level.active_neighbors(current_node)?;

            // Collect unvisited neighbors with their degrees.
            let mut unvisited_neighbors: Vec<(usize, usize)> = Vec::new();
            for neighbor in &neighbors {
                let idx = neighbor.try_to_usize()?;
                if idx < n && !visited.get(idx).copied().unwrap_or(true) {
                    let deg = level.degree(*neighbor)?;
                    unvisited_neighbors.push((idx, deg));
                }
            }

            // Sort by ascending degree, then ascending node index (deterministic).
            unvisited_neighbors.sort_unstable_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)));

            for (idx, _deg) in unvisited_neighbors {
                if !visited.get(idx).copied().unwrap_or(true) {
                    if let Some(v) = visited.get_mut(idx) {
                        *v = true;
                    }
                    queue.push_back(idx);
                    order.push(idx);
                }
            }
        }

        // Check if all nodes are visited.
        match visited.iter().position(|&v| !v) {
            Some(next) => seed = next,
            None => break,
        }
    }

    // Reverse to get RCM ordering.
    order.reverse();

    Ok(order)
}

/// Build the inverse permutation: `inv[old_id] = new_id`.
fn inverse_permutation(perm: &[usize]) -> Vec<usize> {
    let mut inv = vec![0_usize; perm.len()];
    for (new_id, &old_id) in perm.iter().enumerate() {
        if let Some(slot) = inv.get_mut(old_id) {
            *slot = new_id;
        }
    }
    inv
}

/// Reorder a single level's adjacency buffer according to the permutation.
///
/// Both row order and neighbor values are remapped.
#[cfg(test)]
fn reorder_level(level: &mut LevelGraph, perm: &[usize], inv: &[usize]) -> Result<(), GraphError> {
    let n = level.node_count();
    let max_n = level.max_neighbors() as usize;
    if n == 0 || max_n == 0 {
        return Ok(());
    }

    let mut new_adj = vec![EMPTY_NEIGHBOR; n * max_n];

    for new_id in 0..n {
        let old_id = perm.get(new_id).copied().unwrap_or(new_id);
        #[expect(
            clippy::cast_possible_truncation,
            reason = "node indices are bounded by graph node_count which fits u32"
        )]
        let old_start = old_id
            .checked_mul(max_n)
            .ok_or(GraphError::IndexArithmeticOverflow {
                node: old_id as u32,
                slot: 0,
                max_neighbors: max_n as u32,
            })?;
        #[expect(
            clippy::cast_possible_truncation,
            reason = "node indices are bounded by graph node_count which fits u32"
        )]
        let new_start = new_id
            .checked_mul(max_n)
            .ok_or(GraphError::IndexArithmeticOverflow {
                node: new_id as u32,
                slot: 0,
                max_neighbors: max_n as u32,
            })?;

        for slot in 0..max_n {
            let old_neighbor = level
                .adjacency
                .get(old_start + slot)
                .copied()
                .unwrap_or(EMPTY_NEIGHBOR);
            if old_neighbor == EMPTY_NEIGHBOR {
                if let Some(dest) = new_adj.get_mut(new_start + slot) {
                    *dest = EMPTY_NEIGHBOR;
                }
            } else {
                let old_idx = old_neighbor as usize;
                let new_neighbor = inv.get(old_idx).copied().unwrap_or(old_idx);
                let remapped = u32::try_from(new_neighbor).map_err(|_| {
                    GraphError::NodeCountConversionOverflow {
                        value: new_neighbor,
                    }
                })?;
                if let Some(dest) = new_adj.get_mut(new_start + slot) {
                    *dest = remapped;
                }
            }
        }
    }

    level.adjacency = new_adj;
    Ok(())
}

fn reorder_level_cancellable(
    level: &mut LevelGraph,
    perm: &[usize],
    inv: &[usize],
    cancellation: Option<&CancellationToken>,
    telemetry: &mut StageTelemetry,
) -> Result<(), BuildError> {
    let n = level.node_count();
    let max_n = level.max_neighbors() as usize;
    if n == 0 || max_n == 0 {
        return Ok(());
    }

    let mut new_adj = vec![EMPTY_NEIGHBOR; n * max_n];

    for new_id in 0..n {
        if new_id % 128 == 0 {
            check_reorder_cancelled(cancellation, "reorder-adjacency")?;
            maybe_emit_reorder_heartbeat(telemetry, n, new_id, "reorder-adjacency");
        }
        let old_id = perm.get(new_id).copied().unwrap_or(new_id);
        #[expect(
            clippy::cast_possible_truncation,
            reason = "node indices are bounded by graph node_count which fits u32"
        )]
        let old_start = old_id.checked_mul(max_n).ok_or(BuildError::Graph(
            GraphError::IndexArithmeticOverflow {
                node: old_id as u32,
                slot: 0,
                max_neighbors: max_n as u32,
            },
        ))?;
        #[expect(
            clippy::cast_possible_truncation,
            reason = "node indices are bounded by graph node_count which fits u32"
        )]
        let new_start = new_id.checked_mul(max_n).ok_or(BuildError::Graph(
            GraphError::IndexArithmeticOverflow {
                node: new_id as u32,
                slot: 0,
                max_neighbors: max_n as u32,
            },
        ))?;

        for slot in 0..max_n {
            let old_neighbor = level
                .adjacency
                .get(old_start + slot)
                .copied()
                .unwrap_or(EMPTY_NEIGHBOR);
            if old_neighbor == EMPTY_NEIGHBOR {
                if let Some(dest) = new_adj.get_mut(new_start + slot) {
                    *dest = EMPTY_NEIGHBOR;
                }
            } else {
                let old_idx = old_neighbor as usize;
                let new_neighbor = inv.get(old_idx).copied().unwrap_or(old_idx);
                let remapped = u32::try_from(new_neighbor).map_err(|_| {
                    BuildError::Graph(GraphError::NodeCountConversionOverflow {
                        value: new_neighbor,
                    })
                })?;
                if let Some(dest) = new_adj.get_mut(new_start + slot) {
                    *dest = remapped;
                }
            }
        }
    }

    level.adjacency = new_adj;
    Ok(())
}

fn reorder_f32_vectors_cancellable(
    vectors: &Float32Vectors,
    perm: &[usize],
    cancellation: Option<&CancellationToken>,
    telemetry: &mut StageTelemetry,
) -> Result<Float32Vectors, BuildError> {
    let n = vectors.len();
    let dim = vectors.dimension();
    if n == 0 || dim == 0 {
        return Float32Vectors::from_f32::<&[f32]>(&[]).map_err(BuildError::VectorStore);
    }

    let src = vectors.flat_buffer();
    let mut new_buf = vec![0.0_f32; n * dim];

    for new_id in 0..n {
        if new_id % 128 == 0 {
            check_reorder_cancelled(cancellation, "reorder-vectors")?;
            maybe_emit_reorder_heartbeat(telemetry, n, new_id, "reorder-vectors");
        }
        let old_id = perm.get(new_id).copied().unwrap_or(new_id);
        let src_start = old_id * dim;
        let dst_start = new_id * dim;
        if let (Some(src_slice), Some(dst_slice)) = (
            src.get(src_start..src_start + dim),
            new_buf.get_mut(dst_start..dst_start + dim),
        ) {
            dst_slice.copy_from_slice(src_slice);
        }
    }

    Float32Vectors::from_flat(dim, new_buf).map_err(BuildError::VectorStore)
}

fn reorder_binary_vectors_cancellable(
    binary: &BinaryVectors,
    perm: &[usize],
    cancellation: Option<&CancellationToken>,
    telemetry: &mut StageTelemetry,
) -> Result<BinaryVectors, BuildError> {
    let n = binary.len();
    let wpv = binary.words_per_vector();
    if n == 0 || wpv == 0 {
        return Ok(BinaryVectors::empty());
    }

    let src = binary.flat_data();
    let mut new_buf = vec![0_u64; n * wpv];

    for new_id in 0..n {
        if new_id % 128 == 0 {
            check_reorder_cancelled(cancellation, "reorder-binary-vectors")?;
            maybe_emit_reorder_heartbeat(telemetry, n, new_id, "reorder-binary-vectors");
        }
        let old_id = perm.get(new_id).copied().unwrap_or(new_id);
        let src_start = old_id * wpv;
        let dst_start = new_id * wpv;
        if let (Some(src_slice), Some(dst_slice)) = (
            src.get(src_start..src_start + wpv),
            new_buf.get_mut(dst_start..dst_start + wpv),
        ) {
            dst_slice.copy_from_slice(src_slice);
        }
    }

    BinaryVectors::from_flat(binary.dimension(), wpv, new_buf).map_err(BuildError::VectorStore)
}

/// Apply Reverse Cuthill-McKee reordering to all node-indexed structures.
///
/// This function reorders:
/// - Graph adjacency (all levels): both row order and neighbor values
/// - Float32 vectors: row order matches new node IDs
/// - Binary vectors: row order matches new node IDs
/// - Node-to-ID mapping: row order matches new node IDs
/// - Graph entrypoints: remapped to new node IDs
///
/// Call this **after** graph construction and **before** rank index building.
pub fn reorder_graph(
    graph: &mut FlatGraph,
    vectors: &mut Float32Vectors,
    binary_vectors: &mut BinaryVectors,
    node_to_id: &mut Vec<Box<str>>,
) -> Result<(), BuildError> {
    reorder_graph_cancellable(graph, vectors, binary_vectors, node_to_id, None)
}

/// Apply Reverse Cuthill-McKee reordering with cooperative cancellation.
#[instrument(
    name = "kernel.dfrr.reorder_graph",
    skip_all,
    fields(node_count = tracing::field::Empty)
)]
pub fn reorder_graph_cancellable(
    graph: &mut FlatGraph,
    vectors: &mut Float32Vectors,
    binary_vectors: &mut BinaryVectors,
    node_to_id: &mut Vec<Box<str>>,
    cancellation: Option<&CancellationToken>,
) -> Result<(), BuildError> {
    let mut telemetry = StageTelemetry::new();
    let base_level = graph.level(0).map_err(BuildError::Graph)?;
    let n = base_level.node_count();
    let span = tracing::Span::current();
    span.record("node_count", n);
    tracing::info!(
        stage = REORDER_STAGE,
        elapsed_ms = 0_u64,
        node_count = n,
        "dfrr graph reorder started"
    );
    check_reorder_cancelled(cancellation, "reorder-ordering")?;

    if n <= 1 {
        tracing::info!(
            stage = REORDER_STAGE,
            elapsed_ms = telemetry.elapsed_ms(),
            node_count = n,
            "dfrr graph reorder completed"
        );
        return Ok(());
    }

    // 1. Compute RCM ordering on base layer.
    let perm = match rcm_ordering(base_level, cancellation, &mut telemetry) {
        Ok(perm) => perm,
        Err(error) => return log_reorder_outcome_and_return(error, &telemetry, n),
    };
    debug_assert_eq!(perm.len(), n, "RCM permutation must cover all nodes");

    let inv = inverse_permutation(&perm);

    // 2. Reorder graph adjacency for every level.
    for level in &mut graph.levels {
        if let Err(error) =
            reorder_level_cancellable(level, &perm, &inv, cancellation, &mut telemetry)
        {
            return log_reorder_outcome_and_return(error, &telemetry, n);
        }
    }

    // 3. Remap entrypoints.
    if let Some(ep) = graph.enterpoint {
        let old_idx = ep.as_u32() as usize;
        let new_idx = inv.get(old_idx).copied().unwrap_or(old_idx);
        graph.enterpoint = Some(NodeId::try_from_usize(new_idx).map_err(BuildError::NodeId)?);
    }
    if let Some(ref mut eps) = graph.level_entrypoints {
        for ep in eps.iter_mut() {
            if let Some(old_ep) = *ep {
                let old_idx = old_ep.as_u32() as usize;
                let new_idx = inv.get(old_idx).copied().unwrap_or(old_idx);
                *ep = Some(NodeId::try_from_usize(new_idx).map_err(BuildError::NodeId)?);
            }
        }
    }

    // 4. Reorder vectors.
    *vectors = match reorder_f32_vectors_cancellable(vectors, &perm, cancellation, &mut telemetry) {
        Ok(vectors) => vectors,
        Err(error) => return log_reorder_outcome_and_return(error, &telemetry, n),
    };

    // 5. Reorder binary vectors.
    *binary_vectors = match reorder_binary_vectors_cancellable(
        binary_vectors,
        &perm,
        cancellation,
        &mut telemetry,
    ) {
        Ok(binary_vectors) => binary_vectors,
        Err(error) => return log_reorder_outcome_and_return(error, &telemetry, n),
    };

    // 6. Reorder node-to-ID mapping.
    let old_node_to_id = std::mem::take(node_to_id);
    *node_to_id = Vec::with_capacity(n);
    for new_id in 0..n {
        if new_id % 128 == 0 {
            check_reorder_cancelled(cancellation, "reorder-node-mapping")?;
            maybe_emit_reorder_heartbeat(&mut telemetry, n, new_id, "reorder-node-mapping");
        }
        let old_id = perm.get(new_id).copied().unwrap_or(new_id);
        let id = old_node_to_id.get(old_id).cloned().unwrap_or_default();
        node_to_id.push(id);
    }

    tracing::info!(
        stage = REORDER_STAGE,
        elapsed_ms = telemetry.elapsed_ms(),
        node_count = n,
        "dfrr graph reorder completed"
    );

    Ok(())
}

fn maybe_emit_reorder_heartbeat(
    telemetry: &mut StageTelemetry,
    node_count: usize,
    processed_nodes: usize,
    checkpoint: &'static str,
) {
    telemetry.maybe_emit_heartbeat(|elapsed_ms| {
        tracing::info!(
            stage = REORDER_STAGE,
            elapsed_ms,
            node_count,
            processed_nodes,
            checkpoint,
            "dfrr graph reorder still running"
        );
    });
}

fn log_reorder_outcome_and_return(
    error: BuildError,
    telemetry: &StageTelemetry,
    node_count: usize,
) -> Result<(), BuildError> {
    match &error {
        BuildError::Cancelled {
            stage: cancelled_stage,
        } => {
            tracing::info!(
                stage = REORDER_STAGE,
                elapsed_ms = telemetry.elapsed_ms(),
                node_count,
                cancelled_stage,
                "dfrr graph reorder cancelled"
            );
        },
        _ => {
            tracing::warn!(
                stage = REORDER_STAGE,
                elapsed_ms = telemetry.elapsed_ms(),
                node_count,
                %error,
                "dfrr graph reorder failed"
            );
        },
    }
    Err(error)
}

fn check_reorder_cancelled(
    cancellation: Option<&CancellationToken>,
    stage: &'static str,
) -> Result<(), BuildError> {
    if cancellation.is_some_and(CancellationToken::is_cancelled) {
        return Err(BuildError::Cancelled { stage });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::build::build_graph;
    use crate::config::DfrrConfig;

    fn make_test_vectors(n: usize, dim: usize) -> Float32Vectors {
        let mut rng_seed = 42_u64;
        let data: Vec<Vec<f32>> = (0..n)
            .map(|_| {
                (0..dim)
                    .map(|_| {
                        rng_seed = rng_seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                        (rng_seed as f32) / (u64::MAX as f32) * 2.0 - 1.0
                    })
                    .collect()
            })
            .collect();
        let refs: Vec<&[f32]> = data.iter().map(|v| v.as_slice()).collect();
        Float32Vectors::from_f32(refs.as_slice()).unwrap()
    }

    #[test]
    fn rcm_ordering_is_valid_permutation() {
        let vectors = make_test_vectors(50, 32);
        let config = DfrrConfig::default();
        let mut graph = FlatGraph::new(config.max_levels, config.max_neighbors).unwrap();
        build_graph(&mut graph, &vectors, config).unwrap();

        let base = graph.level(0).unwrap();
        let mut telemetry = StageTelemetry::new();
        let perm = rcm_ordering(base, None, &mut telemetry).unwrap();

        assert_eq!(perm.len(), 50);
        let mut sorted = perm.clone();
        sorted.sort_unstable();
        let expected: Vec<usize> = (0..50).collect();
        assert_eq!(
            sorted, expected,
            "permutation must contain each index exactly once"
        );
    }

    #[test]
    fn reorder_preserves_graph_degrees() {
        let vectors = make_test_vectors(30, 16);
        let config = DfrrConfig::default();
        let mut graph = FlatGraph::new(config.max_levels, config.max_neighbors).unwrap();
        build_graph(&mut graph, &vectors, config).unwrap();

        // Capture degrees before reorder.
        let base = graph.level(0).unwrap();
        let n = base.node_count();
        let degrees_before: Vec<usize> = (0..n)
            .map(|i| base.degree(NodeId::try_from_usize(i).unwrap()).unwrap())
            .collect();

        let mut telemetry = StageTelemetry::new();
        let perm = rcm_ordering(base, None, &mut telemetry).unwrap();
        let inv = inverse_permutation(&perm);

        // Apply reorder to graph only.
        for level in &mut graph.levels {
            reorder_level(level, &perm, &inv).unwrap();
        }

        // Check that the degree multiset is preserved.
        let base_after = graph.level(0).unwrap();
        let mut degrees_after: Vec<usize> = (0..n)
            .map(|i| {
                base_after
                    .degree(NodeId::try_from_usize(i).unwrap())
                    .unwrap()
            })
            .collect();

        let mut degrees_before_sorted = degrees_before;
        degrees_before_sorted.sort_unstable();
        degrees_after.sort_unstable();
        assert_eq!(
            degrees_before_sorted, degrees_after,
            "degree multiset must be preserved"
        );
    }

    #[test]
    fn reorder_graph_full_roundtrip() {
        let mut vectors = make_test_vectors(20, 8);
        let config = DfrrConfig::default();
        let mut graph = FlatGraph::new(config.max_levels, config.max_neighbors).unwrap();
        let result = build_graph(&mut graph, &vectors, config).unwrap();
        graph.set_max_populated_level(result.max_populated_level());
        graph.set_level_entrypoints(result.level_entrypoints().to_vec());

        // Build proper binary vectors from the Float32Vectors.
        let slices: Vec<&[f32]> = (0..vectors.len())
            .filter_map(|i| {
                let node = NodeId::try_from_usize(i).ok()?;
                match vectors.vector_slice(node) {
                    Ok(crate::vectors::StoredVectorSlice::F32(s)) => Some(s),
                    _ => None,
                }
            })
            .collect();
        let mut binary = BinaryVectors::from_f32_vectors(slices.as_slice()).unwrap();

        let mut node_to_id: Vec<Box<str>> = (0..20)
            .map(|i| format!("node_{i}").into_boxed_str())
            .collect();

        // Apply reorder.
        reorder_graph(&mut graph, &mut vectors, &mut binary, &mut node_to_id).unwrap();

        // Basic sanity: node count preserved.
        assert_eq!(graph.level(0).unwrap().node_count(), 20);
        assert_eq!(vectors.len(), 20);
        assert_eq!(binary.len(), 20);
        assert_eq!(node_to_id.len(), 20);

        // Entrypoint is valid.
        if let Some(ep) = graph.enterpoint() {
            assert!(ep.as_u32() < 20);
        }
    }

    #[test]
    fn empty_graph_reorder_is_noop() {
        let mut vectors = Float32Vectors::from_f32::<&[f32]>(&[]).unwrap();
        let mut binary = BinaryVectors::empty();
        let mut graph = FlatGraph::new(4, 16).unwrap();
        let mut node_to_id: Vec<Box<str>> = Vec::new();

        // Should not error on empty graph.
        reorder_graph(&mut graph, &mut vectors, &mut binary, &mut node_to_id).unwrap();
    }

    #[test]
    fn single_node_reorder_is_noop() {
        let mut vectors = make_test_vectors(1, 8);
        let mut binary = BinaryVectors::empty();
        let mut graph = FlatGraph::new(4, 16).unwrap();
        graph.add_node().unwrap();
        let mut node_to_id: Vec<Box<str>> = vec!["only_node".into()];

        reorder_graph(&mut graph, &mut vectors, &mut binary, &mut node_to_id).unwrap();
        assert_eq!(node_to_id.first().map(|s| s.as_ref()), Some("only_node"));
    }
}
