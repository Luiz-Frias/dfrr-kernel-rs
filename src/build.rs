//! Deterministic HNSW insertion and baseline edge-trimming logic.

use crate::build_telemetry::StageTelemetry;
use crate::config::DfrrConfig;
use crate::errors::BuildError;
use crate::graph::FlatGraph;
use crate::types::NodeId;
use crate::vectors::VectorStore;
use semantic_code_shared::CancellationToken;
use std::cmp::{Ordering, Reverse};
use tracing::instrument;

/// Fixed seed used to produce deterministic node levels for `P04.M1`.
pub const DEFAULT_LEVEL_SEED: u64 = 0xD4F6_59DE_0A97_2B4F_u64;

/// Result of one complete build pass.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BuildResult {
    node_levels: Vec<u8>,
    /// Highest level that actually contains at least one node.
    max_populated_level: u8,
    /// Per-level entrypoints captured during build (best node per level).
    level_entrypoints: Vec<Option<NodeId>>,
}

impl BuildResult {
    /// Return level assigned to `node` in a given build pass.
    pub fn node_level(&self, node: NodeId) -> Result<u8, BuildError> {
        let index = node.try_to_usize()?;
        let max_level = max_level_for(&self.node_levels);
        self.node_levels
            .get(index)
            .copied()
            .ok_or_else(|| BuildError::NodeLevelOutOfBounds {
                node: node.as_u32(),
                level: u8::MAX,
                max_level,
            })
    }

    /// Access assigned levels for all nodes built so far.
    #[must_use]
    pub fn node_levels(&self) -> &[u8] {
        &self.node_levels
    }

    /// Highest level that contains at least one node.
    #[must_use]
    pub const fn max_populated_level(&self) -> u8 {
        self.max_populated_level
    }

    /// Per-level entrypoints captured during build.
    #[must_use]
    pub fn level_entrypoints(&self) -> &[Option<NodeId>] {
        &self.level_entrypoints
    }
}

/// Build an HNSW graph with deterministic level assignment and fixed seed.
pub fn build_graph(
    graph: &mut FlatGraph,
    vectors: &impl VectorStore,
    config: DfrrConfig,
) -> Result<BuildResult, BuildError> {
    build_graph_cancellable(graph, vectors, config, None)
}

/// Build an HNSW graph with cooperative cancellation checks.
#[instrument(
    name = "kernel.dfrr.build_graph",
    skip_all,
    fields(
        vector_count = vectors.len(),
        dimension = vectors.dimension(),
        max_levels = config.max_levels,
        max_neighbors = config.max_neighbors,
        ef_construction = config.ef_construction
    )
)]
pub fn build_graph_cancellable(
    graph: &mut FlatGraph,
    vectors: &impl VectorStore,
    config: DfrrConfig,
    cancellation: Option<&CancellationToken>,
) -> Result<BuildResult, BuildError> {
    const STAGE: &str = "graph_build";

    let mut telemetry = StageTelemetry::new();
    tracing::info!(
        stage = STAGE,
        elapsed_ms = 0_u64,
        vector_count = vectors.len(),
        dimension = vectors.dimension(),
        max_levels = config.max_levels,
        max_neighbors = config.max_neighbors,
        ef_construction = config.ef_construction,
        "dfrr graph build started"
    );

    check_build_cancelled(cancellation, "graph-build")?;
    let result = build_graph_with_progress_control(graph, vectors, config, &mut |inserted| {
        if inserted % 256 == 0 {
            check_build_cancelled(cancellation, "graph-build")?;
            telemetry.maybe_emit_heartbeat(|elapsed_ms| {
                tracing::info!(
                    stage = STAGE,
                    elapsed_ms,
                    inserted_nodes = inserted,
                    vector_count = vectors.len(),
                    "dfrr graph build still running"
                );
            });
        }
        Ok(())
    });

    match &result {
        Ok(build_result) => {
            tracing::info!(
                stage = STAGE,
                elapsed_ms = telemetry.elapsed_ms(),
                vector_count = vectors.len(),
                max_populated_level = build_result.max_populated_level(),
                "dfrr graph build completed"
            );
        },
        Err(BuildError::Cancelled {
            stage: cancelled_stage,
        }) => {
            tracing::info!(
                stage = STAGE,
                elapsed_ms = telemetry.elapsed_ms(),
                cancelled_stage,
                "dfrr graph build cancelled"
            );
        },
        Err(error) => {
            tracing::warn!(
                stage = STAGE,
                elapsed_ms = telemetry.elapsed_ms(),
                %error,
                "dfrr graph build failed"
            );
        },
    }

    result
}

/// Build an HNSW graph with per-node progress callbacks.
///
/// The `on_progress` callback receives the number of nodes inserted so far.
/// The callback is invoked after each insertion attempt, including the first
/// node.
pub fn build_graph_with_progress<F>(
    graph: &mut FlatGraph,
    vectors: &impl VectorStore,
    config: DfrrConfig,
    on_progress: &mut F,
) -> Result<BuildResult, BuildError>
where
    F: FnMut(usize),
{
    build_graph_with_progress_control(graph, vectors, config, &mut |inserted| {
        on_progress(inserted);
        Ok(())
    })
}

fn build_graph_with_progress_control<F>(
    graph: &mut FlatGraph,
    vectors: &impl VectorStore,
    config: DfrrConfig,
    on_progress: &mut F,
) -> Result<BuildResult, BuildError>
where
    F: FnMut(usize) -> Result<(), BuildError>,
{
    let builder = HnswBuilder::new(config)?;
    builder.build_with_progress_control(graph, vectors, on_progress)
}

/// Stateful HNSW builder for insert-only graph construction.
#[derive(Debug, Clone)]
pub struct HnswBuilder {
    config: DfrrConfig,
    level_seed: u64,
}

#[derive(Debug)]
struct BuildIterationState {
    level_entrypoints: Vec<Option<NodeId>>,
    visit_marks: Vec<u32>,
    visit_token: u32,
}

impl BuildIterationState {
    fn new(node_count: usize, level_count: usize) -> Self {
        Self {
            level_entrypoints: vec![None; level_count],
            visit_marks: vec![0; node_count],
            visit_token: 0,
        }
    }

    fn next_visit_token(&mut self) -> u32 {
        self.visit_token = self.visit_token.wrapping_add(1);
        if self.visit_token == 0 {
            self.visit_marks.fill(0);
            self.visit_token = 1;
        }
        self.visit_token
    }
}

#[derive(Clone, Copy, Debug)]
struct Candidate {
    node: NodeId,
    distance: f32,
}

impl PartialEq for Candidate {
    fn eq(&self, other: &Self) -> bool {
        self.node == other.node && self.distance.to_bits() == other.distance.to_bits()
    }
}

impl Eq for Candidate {}

impl PartialOrd for Candidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Candidate {
    fn cmp(&self, other: &Self) -> Ordering {
        compare_candidate(*self, *other)
    }
}

impl HnswBuilder {
    /// Create a builder with milestone default seed.
    pub fn new(config: DfrrConfig) -> Result<Self, BuildError> {
        config.validate()?;
        Ok(Self {
            config,
            level_seed: DEFAULT_LEVEL_SEED,
        })
    }

    /// Override deterministic level seed explicitly.
    pub fn with_seed(config: DfrrConfig, level_seed: u64) -> Result<Self, BuildError> {
        config.validate()?;
        Ok(Self { config, level_seed })
    }

    /// Build graph and vector payload graph in deterministic order.
    pub fn build(
        &self,
        graph: &mut FlatGraph,
        vectors: &impl VectorStore,
    ) -> Result<BuildResult, BuildError> {
        self.build_with_progress(graph, vectors, &mut |_| {})
    }

    /// Build graph and vector payload graph in deterministic order.
    ///
    /// The `on_progress` callback is called after each insertion attempt with
    /// the 1-based count of inserted nodes.
    pub fn build_with_progress<F>(
        &self,
        graph: &mut FlatGraph,
        vectors: &impl VectorStore,
        on_progress: &mut F,
    ) -> Result<BuildResult, BuildError>
    where
        F: FnMut(usize),
    {
        self.build_with_progress_control(graph, vectors, &mut |inserted| {
            on_progress(inserted);
            Ok(())
        })
    }

    fn build_with_progress_control<F>(
        &self,
        graph: &mut FlatGraph,
        vectors: &impl VectorStore,
        on_progress: &mut F,
    ) -> Result<BuildResult, BuildError>
    where
        F: FnMut(usize) -> Result<(), BuildError>,
    {
        let expected_levels = usize::from(self.config.max_levels);
        let expected_neighbors = self.config.max_neighbors;

        if graph.level_count() != expected_levels {
            return Err(BuildError::LevelCountMismatch {
                expected: self.config.max_levels,
                found: u8::try_from(graph.level_count()).map_err(|_| {
                    BuildError::CapacityOverflow {
                        context: "graph level count conversion",
                        value: graph.level_count(),
                    }
                })?,
            });
        }

        let base_level = graph.level(0)?;
        if base_level.node_count() != 0 {
            return Err(BuildError::GraphLayoutMismatch {
                context: "node_count",
                found: base_level.node_count().try_into().map_err(|_| {
                    BuildError::CapacityOverflow {
                        context: "base level node count conversion",
                        value: base_level.node_count(),
                    }
                })?,
                expected: 0,
            });
        }

        for raw_level in 0..expected_levels {
            let level = u8::try_from(raw_level).map_err(|_| BuildError::CapacityOverflow {
                context: "level conversion",
                value: raw_level,
            })?;
            if graph.level(level)?.max_neighbors() != expected_neighbors {
                return Err(BuildError::GraphLayoutMismatch {
                    context: "max_neighbors",
                    found: graph.level(level)?.max_neighbors(),
                    expected: expected_neighbors,
                });
            }
        }

        let rows = materialize_vectors(vectors)?;
        let mut node_levels = Vec::with_capacity(rows.len());
        let mut iteration_state = BuildIterationState::new(rows.len(), expected_levels);
        let mut highest_enterpoint_level = u8::MIN;

        for index in 0..rows.len() {
            let node = graph.add_node()?;
            let level = assign_node_level(node, self.config.max_levels, self.level_seed);
            let max_level = self.config.max_levels.saturating_sub(1);
            if level > max_level {
                return Err(BuildError::NodeLevelOutOfBounds {
                    node: node.as_u32(),
                    level,
                    max_level,
                });
            }
            node_levels.push(level);
            let visit_token = iteration_state.next_visit_token();

            if index > 0 {
                self.insert_node(
                    graph,
                    &rows,
                    index,
                    node,
                    &node_levels,
                    &iteration_state.level_entrypoints,
                    &mut iteration_state.visit_marks,
                    visit_token,
                )?;
            }

            on_progress(index + 1)?;

            if index == 0 || level > highest_enterpoint_level {
                graph.set_enterpoint(node)?;
                highest_enterpoint_level = level;
            }

            for entrypoint_level in 0..=usize::from(level) {
                if let Some(entrypoint_slot) =
                    iteration_state.level_entrypoints.get_mut(entrypoint_level)
                {
                    *entrypoint_slot = Some(node);
                }
            }
        }

        if rows.len() != graph.level(0)?.node_count() {
            return Err(BuildError::VectorGraphCountMismatch {
                vector_count: rows
                    .len()
                    .try_into()
                    .map_err(|_| BuildError::CapacityOverflow {
                        context: "vector count conversion",
                        value: rows.len(),
                    })?,
                node_count: graph.level(0)?.node_count_u32()?,
            });
        }

        let max_populated_level = max_level_for(&node_levels);
        let level_entrypoints = iteration_state.level_entrypoints;

        Ok(BuildResult {
            node_levels,
            max_populated_level,
            level_entrypoints,
        })
    }

    fn insert_node(
        &self,
        graph: &mut FlatGraph,
        rows: &[Vec<f32>],
        index: usize,
        node: NodeId,
        node_levels: &[u8],
        _level_entrypoints: &[Option<NodeId>],
        visit_marks: &mut [u32],
        visit_token: u32,
    ) -> Result<(), BuildError> {
        let node_level = node_level(node, node_levels)?;
        let max_level = self.config.max_levels.saturating_sub(1);
        let max_neighbors_usize = max_neighbors_to_usize(self.config.max_neighbors)?;

        let mut entrypoint = graph.enterpoint().ok_or(BuildError::GraphLayoutMismatch {
            context: "entrypoint lookup",
            found: 0,
            expected: node.as_u32(),
        })?;

        for level in (0..=max_level).rev() {
            entrypoint = greedy_descent(graph, rows, level, entrypoint, node, index, node_levels)?;
            if level > node_level {
                continue;
            }

            let mut search_context = SearchContext {
                graph,
                rows,
                level,
                index,
                node_levels,
                ef_construction: self.config.ef_construction,
                visit_marks,
                visit_token,
            };
            let candidates = search_level(&mut search_context, node, entrypoint)?;
            let selected_candidates =
                select_neighbors_heuristic(&candidates, rows, max_neighbors_usize)?;
            let selected: Vec<NodeId> = selected_candidates
                .iter()
                .map(|candidate| candidate.node)
                .collect();

            graph.level_mut(level)?.set_neighbors(node, &selected)?;
            for &neighbor in &selected {
                let level_graph = graph.level_mut(level)?;
                keep_bidirectional_neighbors(
                    level_graph,
                    neighbor,
                    node,
                    rows,
                    max_neighbors_usize,
                )?;
            }
            if level > 0
                && let Some(best) = selected_candidates.first().or_else(|| candidates.first())
            {
                entrypoint = best.node;
            }
        }

        Ok(())
    }
}

fn check_build_cancelled(
    cancellation: Option<&CancellationToken>,
    stage: &'static str,
) -> Result<(), BuildError> {
    if cancellation.is_some_and(CancellationToken::is_cancelled) {
        return Err(BuildError::Cancelled { stage });
    }
    Ok(())
}

fn assign_node_level(node: NodeId, max_levels: u8, seed: u64) -> u8 {
    let mut state = splitmix64(u64::from(node.as_u32()) ^ seed);
    let mut level = 0u8;
    let max = max_levels.saturating_sub(1);
    while level < max {
        state = splitmix64(state);
        if (state & 0x03) != 0 {
            break;
        }
        level += 1;
    }
    level
}

pub(crate) const fn splitmix64(mut state: u64) -> u64 {
    state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn node_level(node: NodeId, node_levels: &[u8]) -> Result<u8, BuildError> {
    let index = node.try_to_usize()?;
    let max_level = max_level_for(node_levels);
    node_levels
        .get(index)
        .copied()
        .ok_or_else(|| BuildError::NodeLevelOutOfBounds {
            node: node.as_u32(),
            level: u8::MAX,
            max_level,
        })
}

fn node_is_active_for_level(
    node: NodeId,
    index: usize,
    level: u8,
    node_levels: &[u8],
) -> Result<bool, BuildError> {
    let position = node.try_to_usize()?;
    if position >= index {
        return Ok(false);
    }
    Ok(node_levels.get(position).copied().unwrap_or_default() >= level)
}

fn max_level_for(node_levels: &[u8]) -> u8 {
    node_levels.iter().copied().max().unwrap_or_default()
}

fn materialize_vectors(vectors: &impl VectorStore) -> Result<Vec<Vec<f32>>, BuildError> {
    let mut rows = Vec::with_capacity(vectors.len());
    for raw in 0..vectors.len() {
        let node = NodeId::try_from_usize(raw)?;
        let mut row = vec![0.0_f32; vectors.dimension()];
        vectors.dequantize_into(node, &mut row)?;
        rows.push(row);
    }
    Ok(rows)
}

fn max_neighbors_to_usize(max_neighbors: u32) -> Result<usize, BuildError> {
    usize::try_from(max_neighbors).map_err(|_| BuildError::CapacityOverflow {
        context: "max_neighbors conversion",
        value: max_neighbors as usize,
    })
}

fn select_neighbors_heuristic(
    candidates: &[Candidate],
    rows: &[Vec<f32>],
    max_neighbors: usize,
) -> Result<Vec<Candidate>, BuildError> {
    if max_neighbors == 0 || candidates.is_empty() {
        return Ok(Vec::new());
    }

    let mut ordered = candidates.to_vec();
    ordered.sort_by(|left, right| compare_candidate(*left, *right));
    if ordered.len() <= max_neighbors {
        return Ok(ordered);
    }

    let mut selected: Vec<Candidate> = Vec::with_capacity(max_neighbors);
    let mut rejected: Vec<Candidate> = Vec::with_capacity(ordered.len());

    for candidate in ordered {
        let mut accept = true;
        for chosen in &selected {
            let neighbor_distance = distance(rows, candidate.node, chosen.node)?;
            if neighbor_distance < candidate.distance {
                accept = false;
                break;
            }
        }

        if accept {
            selected.push(candidate);
            if selected.len() == max_neighbors {
                return Ok(selected);
            }
        } else {
            rejected.push(candidate);
        }
    }

    for candidate in rejected {
        if selected.len() == max_neighbors {
            break;
        }
        selected.push(candidate);
    }

    selected.sort_by(|left, right| compare_candidate(*left, *right));
    Ok(selected)
}

fn keep_bidirectional_neighbors(
    level: &mut crate::graph::LevelGraph,
    from: NodeId,
    incoming: NodeId,
    rows: &[Vec<f32>],
    max_neighbors: usize,
) -> Result<(), BuildError> {
    let mut active = level.active_neighbors(from)?;
    let mut has_incoming = false;
    for neighbor in &active {
        if *neighbor == incoming {
            has_incoming = true;
            break;
        }
    }

    if !has_incoming {
        active.push(incoming);
    }
    let mut weighted = Vec::with_capacity(active.len());
    for neighbor in active {
        weighted.push(Candidate {
            node: neighbor,
            distance: distance(rows, from, neighbor)?,
        });
    }
    let mut selected = select_neighbors_heuristic(&weighted, rows, max_neighbors)?;
    if !selected.iter().any(|candidate| candidate.node == incoming) {
        let incoming_candidate = Candidate {
            node: incoming,
            distance: distance(rows, from, incoming)?,
        };
        if selected.len() >= max_neighbors {
            let _ = selected.pop();
        }
        selected.push(incoming_candidate);
        selected.sort_by(|left, right| compare_candidate(*left, *right));
    }
    let trimmed = selected
        .into_iter()
        .map(|candidate| candidate.node)
        .collect::<Vec<_>>();
    level.set_neighbors(from, &trimmed)?;
    Ok(())
}

fn greedy_descent(
    graph: &FlatGraph,
    rows: &[Vec<f32>],
    level: u8,
    mut current: NodeId,
    query: NodeId,
    index: usize,
    node_levels: &[u8],
) -> Result<NodeId, BuildError> {
    loop {
        let current_distance = distance(rows, query, current)?;
        let mut best = current;
        let mut best_distance = current_distance;

        for neighbor in graph.level(level)?.active_neighbors(current)? {
            if !node_is_active_for_level(neighbor, index, level, node_levels)? {
                continue;
            }

            let candidate_distance = distance(rows, query, neighbor)?;
            let candidate = Candidate {
                node: neighbor,
                distance: candidate_distance,
            };
            if compare_candidate(
                candidate,
                Candidate {
                    node: best,
                    distance: best_distance,
                },
            ) == Ordering::Less
            {
                best = neighbor;
                best_distance = candidate_distance;
            }
        }

        if best == current {
            return Ok(current);
        }

        current = best;
    }
}

struct SearchContext<'a> {
    graph: &'a FlatGraph,
    rows: &'a [Vec<f32>],
    level: u8,
    index: usize,
    node_levels: &'a [u8],
    ef_construction: u32,
    visit_marks: &'a mut [u32],
    visit_token: u32,
}

fn search_level(
    ctx: &mut SearchContext<'_>,
    query: NodeId,
    entrypoint: NodeId,
) -> Result<Vec<Candidate>, BuildError> {
    let layer = ctx.graph.level(ctx.level)?;
    let ef = usize::try_from(ctx.ef_construction).map_err(|_| BuildError::CapacityOverflow {
        context: "ef_construction conversion",
        value: ctx.ef_construction as usize,
    })?;
    let entrypoint_index = entrypoint.try_to_usize()?;

    if entrypoint_index >= ctx.index || entrypoint_index >= ctx.visit_marks.len() {
        return Ok(Vec::new());
    }
    let Some(entrypoint_visit) = ctx.visit_marks.get_mut(entrypoint_index) else {
        return Ok(Vec::new());
    };
    *entrypoint_visit = ctx.visit_token;

    let entry_distance = distance(ctx.rows, query, entrypoint)?;
    let entry_candidate = Candidate {
        node: entrypoint,
        distance: entry_distance,
    };

    let mut candidates = std::collections::BinaryHeap::with_capacity(ef + 1);
    let mut to_process = std::collections::BinaryHeap::with_capacity(ef + 1);
    candidates.push(entry_candidate);
    to_process.push(Reverse(entry_candidate));

    while let Some(Reverse(current)) = to_process.pop() {
        let Some(worst) = candidates.peek() else {
            break;
        };
        if candidates.len() >= ef && compare_candidate(current, *worst) == Ordering::Greater {
            break;
        }

        for neighbor in layer.active_neighbors(current.node)? {
            if !node_is_active_for_level(neighbor, ctx.index, ctx.level, ctx.node_levels)? {
                continue;
            }
            let neighbor_index = neighbor.try_to_usize()?;
            if neighbor_index >= ctx.index || neighbor_index >= ctx.visit_marks.len() {
                continue;
            }
            let Some(neighbor_visit) = ctx.visit_marks.get_mut(neighbor_index) else {
                continue;
            };
            if *neighbor_visit == ctx.visit_token {
                continue;
            }
            *neighbor_visit = ctx.visit_token;

            let candidate = Candidate {
                node: neighbor,
                distance: distance(ctx.rows, query, neighbor)?,
            };

            if candidates.len() < ef {
                candidates.push(candidate);
                to_process.push(Reverse(candidate));
            } else if let Some(worst) = candidates.peek()
                && compare_candidate(candidate, *worst) == Ordering::Less
            {
                candidates.pop();
                candidates.push(candidate);
                to_process.push(Reverse(candidate));
            }
        }
    }

    let mut ordered = candidates.into_iter().collect::<Vec<_>>();
    ordered.sort_unstable_by(|left, right| compare_candidate(*left, *right));
    Ok(ordered)
}

fn compare_candidate(left: Candidate, right: Candidate) -> Ordering {
    match left
        .distance
        .partial_cmp(&right.distance)
        .unwrap_or_else(|| left.distance.to_bits().cmp(&right.distance.to_bits()))
    {
        Ordering::Equal => left.node.as_u32().cmp(&right.node.as_u32()),
        ordering => ordering,
    }
}

fn distance(rows: &[Vec<f32>], left: NodeId, right: NodeId) -> Result<f32, BuildError> {
    let left_index = left.try_to_usize()?;
    let right_index = right.try_to_usize()?;
    let left_row = rows.get(left_index).ok_or(BuildError::CapacityOverflow {
        context: "distance left row lookup",
        value: left_index,
    })?;
    let right_row = rows.get(right_index).ok_or(BuildError::CapacityOverflow {
        context: "distance right row lookup",
        value: right_index,
    })?;

    if left_row.len() != right_row.len() {
        return Ok(1.0);
    }

    // Cosine distance: 1 - (dot / (||left|| * ||right||)).
    // Matches the search-time metric for consistent graph topology.
    let mut dot = 0.0_f32;
    let mut left_norm_sq = 0.0_f32;
    let mut right_norm_sq = 0.0_f32;
    for (l, r) in left_row.iter().zip(right_row.iter()) {
        dot += l * r;
        left_norm_sq += l * l;
        right_norm_sq += r * r;
    }
    let denom = (left_norm_sq * right_norm_sq).sqrt();
    if denom <= 0.0 || !denom.is_finite() {
        return Ok(1.0);
    }
    let cosine = (dot / denom).clamp(-1.0, 1.0);
    Ok(1.0 - cosine)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::LevelGraph;
    use crate::{DfrrConfig, FlatGraph, Float32Vectors, NodeId};

    type TestResult = Result<(), Box<dyn std::error::Error>>;

    #[test]
    fn p04_m1_08_degree_bounds_respected_after_build() -> TestResult {
        let vectors = Float32Vectors::from_f32(&[
            vec![0.1_f32, 0.2_f32],
            vec![0.4_f32, 0.3_f32],
            vec![-0.2_f32, -0.1_f32],
            vec![0.3_f32, 0.5_f32],
            vec![0.4_f32, 0.5_f32],
        ])?;
        let config = DfrrConfig {
            max_neighbors: 2,
            ef_construction: 4,
            ef_search: 10,
            max_levels: 4,
        };
        let mut graph = FlatGraph::new(config.max_levels, config.max_neighbors)?;
        let builder = HnswBuilder::new(config)?;
        let build = builder.build(&mut graph, &vectors)?;
        let expected = max_neighbors_to_usize(config.max_neighbors)?;
        assert_eq!(build.node_levels().len(), vectors.len());

        for level in 0..config.max_levels {
            let layer = graph.level(level)?;
            for node_index in 0..layer.node_count() {
                let node = NodeId::try_from_usize(node_index)?;
                assert!(
                    layer.degree(node)? <= expected,
                    "node {node:?} at level {level} exceeds max neighbors"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn p04_m1_09_symmetric_edges_enforced() -> TestResult {
        let vectors = Float32Vectors::from_f32(&[
            vec![0.1_f32, 0.2_f32],
            vec![0.4_f32, 0.3_f32],
            vec![0.7_f32, 0.6_f32],
            vec![0.3_f32, 0.5_f32],
        ])?;
        let config = DfrrConfig {
            max_neighbors: 4,
            ef_construction: 8,
            ef_search: 10,
            max_levels: 4,
        };
        let mut graph = FlatGraph::new(config.max_levels, config.max_neighbors)?;
        let builder = HnswBuilder::new(config)?;
        builder.build(&mut graph, &vectors)?;

        for level in 0..config.max_levels {
            let layer = graph.level(level)?;
            for from_index in 0..layer.node_count() {
                let from = NodeId::try_from_usize(from_index)?;
                for to in layer.active_neighbors(from)? {
                    let reverse = graph.level(level)?.active_neighbors(to)?;
                    assert!(
                        reverse.contains(&from),
                        "missing reverse edge between {from:?} and {to:?}"
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn p04_m1_10_deterministic_insert_order() -> TestResult {
        let vectors = Float32Vectors::from_f32(&[
            vec![0.0_f32, 0.0_f32],
            vec![1.0_f32, 0.0_f32],
            vec![0.0_f32, 1.0_f32],
            vec![1.0_f32, 1.0_f32],
        ])?;
        let config = DfrrConfig {
            max_neighbors: 4,
            ef_construction: 8,
            ef_search: 10,
            max_levels: 4,
        };
        let mut first = FlatGraph::new(config.max_levels, config.max_neighbors)?;
        let mut second = FlatGraph::new(config.max_levels, config.max_neighbors)?;
        let builder = HnswBuilder::new(config)?;

        let first_build = builder.build(&mut first, &vectors)?;
        let second_build = builder.build(&mut second, &vectors)?;

        for level in 0..config.max_levels {
            assert_eq!(
                first.level(level)?.adjacency,
                second.level(level)?.adjacency,
                "level {level} differs"
            );
        }

        assert_eq!(first_build.node_levels(), second_build.node_levels());
        Ok(())
    }

    #[test]
    fn p04_m1_14_capacity_overflow_is_typed_when_levels_exceed_u8() -> TestResult {
        let mut graph = super::FlatGraph {
            levels: Vec::with_capacity(300),
            enterpoint: None,
            max_populated_level: None,
            level_entrypoints: None,
        };
        for _ in 0..300 {
            graph.levels.push(LevelGraph::empty(0, 2)?);
        }

        let vectors = Float32Vectors::from_f32(&[vec![0.1_f32, 0.2_f32]])?;
        let config = DfrrConfig {
            max_neighbors: 2,
            ef_construction: 2,
            ef_search: 10,
            max_levels: 1,
        };

        let result = build_graph(&mut graph, &vectors, config).unwrap_err();
        assert!(matches!(
            result,
            BuildError::CapacityOverflow {
                context,
                value
            } if context == "graph level count conversion" && value == 300
        ));
        Ok(())
    }

    #[test]
    fn build_graph_cancellable_returns_cancelled_error() -> TestResult {
        let vectors = Float32Vectors::from_f32(&[
            vec![1.0_f32, 0.0_f32],
            vec![0.0_f32, 1.0_f32],
            vec![1.0_f32, 1.0_f32],
        ])?;
        let config = DfrrConfig::default();
        let mut graph = FlatGraph::new(config.max_levels, config.max_neighbors)?;
        let cancellation = CancellationToken::new();
        cancellation.cancel();

        let error =
            build_graph_cancellable(&mut graph, &vectors, config, Some(&cancellation)).unwrap_err();
        assert!(matches!(error, BuildError::Cancelled { stage } if stage == "graph-build"));
        Ok(())
    }
}
