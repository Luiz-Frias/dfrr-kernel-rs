//! Three-lane query architecture with hard cutover.
//!
//! # Lanes
//!
//! - **Lane 1 (Staging)**: Brute-force cosine search via `FlatCosineIndex`.
//!   Used while the HNSW index is being built in the background.
//! - **Lane 2 (Background build)**: HNSW graph construction via
//!   `tokio::spawn_blocking`. Runs in parallel with Lane 1 queries.
//! - **Lane 3 (Ready)**: Full HNSW search after promotion.
//!
//! # Hard cutover
//!
//! Score inconsistency between tiers (exact cosine vs approximate HNSW) would
//! poison agent-facing ranking stability. Agents build plans based on relative
//! rankings — inconsistent orderings between calls produce incoherent hypothesis
//! chains downstream. Therefore, promotion is a hard cutover: once `try_promote`
//! succeeds, the flat index is dropped and all queries go through HNSW.
//!
//! # Promotion gating
//!
//! `try_promote` checks two conditions:
//! 1. **Completeness** ≥ threshold: `indexed_count / total_count`.
//! 2. **Recall\@k** ≥ threshold: sample queries compared between flat and HNSW.

use crate::build::build_graph_with_progress;
use crate::config::DfrrConfig;
use crate::errors::IndexStateError;
use crate::graph::FlatGraph;
use crate::search::{DfrrSearchConfig, SearchResult, search};
use crate::types::NodeId;
use crate::vectors::{Float32Vectors, VectorStore};
use std::cmp::Ordering;
use std::collections::HashSet;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};

/// Promotion configuration for `try_promote`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PromoteConfig {
    /// Minimum completeness (0.0–1.0) to allow promotion.
    pub completeness_threshold: f32,
    /// Minimum recall\@k (0.0–1.0) to allow promotion.
    pub recall_threshold: f32,
    /// Number of top-k results to compare for recall validation.
    pub recall_k: usize,
    /// Number of sample queries for recall validation.
    pub sample_count: usize,
}

impl Default for PromoteConfig {
    fn default() -> Self {
        Self {
            completeness_threshold: 0.95,
            recall_threshold: 0.90,
            recall_k: 10,
            sample_count: 5,
        }
    }
}

/// Brute-force cosine search over a flat vector dataset.
///
/// Used in Lane 1 (Staging) for serving queries while HNSW builds.
#[derive(Debug, Clone)]
pub struct FlatCosineIndex {
    /// Raw vectors for brute-force search.
    vectors: Float32Vectors,
}

impl FlatCosineIndex {
    /// Create a new flat index from the given vectors.
    pub const fn new(vectors: Float32Vectors) -> Self {
        Self { vectors }
    }

    /// Number of vectors in the index.
    #[must_use]
    pub fn len(&self) -> usize {
        self.vectors.len()
    }

    /// Whether the index is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.vectors.is_empty()
    }

    /// Brute-force cosine similarity search.
    ///
    /// Returns the top-k results ordered by score (descending), with
    /// deterministic tie-breaking by `NodeId`.
    pub fn query(&self, q: &[f32], k: usize) -> Result<Vec<SearchResult>, IndexStateError> {
        if k == 0 || self.is_empty() {
            return Ok(Vec::new());
        }

        let dim = self.vectors.dimension();
        if q.len() != dim {
            return Err(IndexStateError::BuildError {
                reason: format!("query dimension mismatch: expected {dim}, got {}", q.len()),
            });
        }

        let query_norm_sq = dot(q, q);
        if query_norm_sq <= 0.0 || !query_norm_sq.is_finite() {
            return Err(IndexStateError::BuildError {
                reason: "query vector has zero or non-finite norm".to_string(),
            });
        }

        let mut scratch = vec![0.0_f32; dim];
        let mut results = Vec::with_capacity(self.len());

        for idx in 0..self.len() {
            let node = NodeId::try_from_usize(idx).map_err(|e| IndexStateError::BuildError {
                reason: format!("node id conversion: {e}"),
            })?;

            self.vectors
                .dequantize_into(node, &mut scratch)
                .map_err(|e| IndexStateError::BuildError {
                    reason: format!("vector read: {e}"),
                })?;

            let vec_norm_sq = dot(&scratch, &scratch);
            if vec_norm_sq <= 0.0 {
                continue;
            }

            let denom = (query_norm_sq * vec_norm_sq).sqrt();
            if denom <= 0.0 || !denom.is_finite() {
                continue;
            }

            let cosine = (dot(q, &scratch) / denom).clamp(-1.0, 1.0);
            let score = cosine.max(0.0);

            results.push(SearchResult {
                node,
                score: f64::from(score),
            });
        }

        // Sort: highest score first, then lowest node id for determinism.
        results.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(Ordering::Equal)
                .then_with(|| a.node.as_u32().cmp(&b.node.as_u32()))
        });

        results.truncate(k);
        Ok(results)
    }

    /// Borrow the underlying vectors.
    #[must_use]
    pub const fn vectors(&self) -> &Float32Vectors {
        &self.vectors
    }
}

/// Dot product of two slices.
fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| x * y)
        .fold(0.0_f32, |acc, v| acc + v)
}

/// Index state across staging, background build, and ready query lanes.
#[derive(Debug)]
pub enum IndexState {
    /// Lane 1: flat brute-force serving while HNSW builds in background.
    Staging {
        /// Brute-force cosine index for query serving.
        flat_index: FlatCosineIndex,
        /// Completeness: `indexed_count / total_count`.
        completeness: f32,
    },
    /// Lane 2: background HNSW build in progress.
    Building {
        /// Brute-force cosine index for staged queries.
        flat_index: FlatCosineIndex,
        /// Shared counter for build progress, and resulting graph once ready.
        build_task: BuildTaskState,
        /// Source vectors for final recall validation.
        vectors: Float32Vectors,
        /// DFRR configuration used to finish and validate HNSW build.
        dfrr_config: DfrrConfig,
        /// Promotion gate config used for the pending transition.
        promote_config: PromoteConfig,
    },
    /// Lane 3: HNSW search after successful promotion.
    Ready {
        /// Built HNSW graph.
        graph: FlatGraph,
        /// Vectors used during search.
        vectors: Float32Vectors,
        /// DFRR configuration used for search.
        dfrr_config: DfrrConfig,
    },
}

/// Progress tracking state for background HNSW construction.
#[derive(Debug)]
pub struct BuildTaskState {
    handle: tokio::task::JoinHandle<Result<FlatGraph, String>>,
    indexed_count: Arc<AtomicUsize>,
    total_count: usize,
}

impl BuildTaskState {
    #[expect(
        clippy::cast_precision_loss,
        reason = "ratio requires floating-point conversion to report completeness"
    )]
    fn completeness(&self) -> f32 {
        if self.total_count == 0 {
            return 1.0;
        }

        let indexed = self.indexed_count.load(AtomicOrdering::Acquire);
        (indexed as f32 / self.total_count as f32).clamp(0.0, 1.0)
    }

    fn is_running(&self) -> bool {
        !self.handle.is_finished()
    }
}

impl IndexState {
    /// Create a new staging state from vectors.
    pub fn staging(vectors: Float32Vectors) -> Self {
        let completeness = if vectors.is_empty() { 0.0 } else { 1.0 };
        Self::Staging {
            flat_index: FlatCosineIndex::new(vectors),
            completeness,
        }
    }

    /// Create a ready state from a pre-built graph and vectors.
    pub const fn ready(graph: FlatGraph, vectors: Float32Vectors, dfrr_config: DfrrConfig) -> Self {
        Self::Ready {
            graph,
            vectors,
            dfrr_config,
        }
    }

    /// Dispatch a query to the active index variant.
    pub fn query(&self, q: &[f32], k: usize) -> Result<Vec<SearchResult>, IndexStateError> {
        match self {
            Self::Staging { flat_index, .. } | Self::Building { flat_index, .. } => {
                flat_index.query(q, k)
            },
            Self::Ready {
                graph,
                vectors,
                dfrr_config,
                ..
            } => {
                let config = DfrrSearchConfig::from_dfrr_config(*dfrr_config);
                search(graph, vectors, q, k, config).map_err(|e| IndexStateError::BuildError {
                    reason: format!("HNSW search error: {e}"),
                })
            },
        }
    }

    /// Current completeness value.
    #[must_use]
    pub fn completeness(&self) -> f32 {
        match self {
            Self::Staging { completeness, .. } => *completeness,
            Self::Building { build_task, .. } => build_task.completeness(),
            Self::Ready { .. } => 1.0,
        }
    }

    /// Whether this state is actively building.
    #[must_use]
    pub const fn is_building(&self) -> bool {
        matches!(self, Self::Building { .. })
    }

    /// Whether this state is staging (flat index).
    #[must_use]
    pub const fn is_staging(&self) -> bool {
        matches!(self, Self::Staging { .. })
    }

    /// Whether this state is ready (HNSW).
    #[must_use]
    pub const fn is_ready(&self) -> bool {
        matches!(self, Self::Ready { .. })
    }

    /// Attempt to promote from staging to ready.
    ///
    /// On `Staging`, this launches a background HNSW build and transitions to
    /// `Building` when completeness allows. On `Building`, it polls the active
    /// task and transitions to `Ready` only when build and recall validation
    /// both pass.
    ///
    /// # Errors
    ///
    /// Returns `IndexStateError::PromoteFailed` if completeness is below threshold.
    /// Returns `IndexStateError::QueryDuringTransition` if a promotion is already
    /// in progress.
    /// Returns `IndexStateError::RecallBelowThreshold` if recall is insufficient.
    /// Returns `IndexStateError::BuildError` on HNSW construction failure.
    #[expect(
        clippy::too_many_lines,
        reason = "promotion flow combines validation, background scheduling, polling, and recall checks"
    )]
    pub async fn try_promote(
        self,
        dfrr_config: DfrrConfig,
        promote_config: PromoteConfig,
    ) -> Result<Self, (Self, IndexStateError)> {
        match self {
            Self::Staging {
                flat_index,
                completeness,
            } => {
                if completeness < promote_config.completeness_threshold {
                    return Err((
                        Self::Staging {
                            flat_index,
                            completeness,
                        },
                        IndexStateError::PromoteFailed {
                            completeness,
                            threshold: promote_config.completeness_threshold,
                        },
                    ));
                }

                let vectors = flat_index.vectors().clone();
                let vectors_for_build = vectors.clone();
                let indexed_count = Arc::new(AtomicUsize::new(0));
                let indexed_count_for_task = Arc::clone(&indexed_count);

                let handle = tokio::task::spawn_blocking(move || -> Result<FlatGraph, String> {
                    let mut graph =
                        FlatGraph::new(dfrr_config.max_levels, dfrr_config.max_neighbors)
                            .map_err(|e| format!("graph creation: {e}"))?;
                    let mut on_progress = move |indexed: usize| {
                        indexed_count_for_task.store(indexed, AtomicOrdering::Release);
                    };
                    build_graph_with_progress(
                        &mut graph,
                        &vectors_for_build,
                        dfrr_config,
                        &mut on_progress,
                    )
                    .map_err(|e| format!("HNSW build: {e}"))?;
                    Ok(graph)
                });

                Ok(Self::Building {
                    flat_index,
                    build_task: BuildTaskState {
                        handle,
                        indexed_count,
                        total_count: vectors.len(),
                    },
                    vectors,
                    dfrr_config,
                    promote_config,
                })
            },
            Self::Building {
                flat_index,
                build_task,
                vectors,
                dfrr_config,
                promote_config,
            } => {
                if build_task.is_running() {
                    return Err((
                        Self::Building {
                            flat_index,
                            build_task,
                            vectors,
                            dfrr_config,
                            promote_config,
                        },
                        IndexStateError::QueryDuringTransition,
                    ));
                }

                let task_completeness = build_task.completeness();
                let graph = match build_task.handle.await {
                    Ok(Ok(graph)) => graph,
                    Ok(Err(reason)) => {
                        return Err((
                            Self::Staging {
                                flat_index,
                                completeness: task_completeness,
                            },
                            IndexStateError::BuildError { reason },
                        ));
                    },
                    Err(error) => {
                        return Err((
                            Self::Staging {
                                flat_index,
                                completeness: task_completeness,
                            },
                            IndexStateError::BuildError {
                                reason: format!("spawn_blocking join error: {error}"),
                            },
                        ));
                    },
                };

                let recall = validate_recall(
                    &flat_index,
                    &graph,
                    &vectors,
                    dfrr_config,
                    promote_config.recall_k,
                    promote_config.sample_count,
                );

                if recall < promote_config.recall_threshold {
                    return Err((
                        Self::Staging {
                            flat_index,
                            completeness: task_completeness,
                        },
                        IndexStateError::RecallBelowThreshold {
                            k: promote_config.recall_k,
                            recall,
                            threshold: promote_config.recall_threshold,
                        },
                    ));
                }

                Ok(Self::Ready {
                    graph,
                    vectors,
                    dfrr_config,
                })
            },
            Self::Ready { .. } => Err((self, IndexStateError::QueryDuringTransition)),
        }
    }
}

/// Validate recall: sample queries from the dataset, compare flat vs HNSW results.
#[expect(
    clippy::cast_precision_loss,
    reason = "sample counts are small relative to f32 precision"
)]
fn validate_recall(
    flat_index: &FlatCosineIndex,
    graph: &FlatGraph,
    vectors: &Float32Vectors,
    dfrr_config: DfrrConfig,
    k: usize,
    sample_count: usize,
) -> f32 {
    if flat_index.is_empty() || k == 0 || sample_count == 0 {
        return 1.0;
    }

    let dim = flat_index.vectors().dimension();
    let mut scratch = vec![0.0_f32; dim];
    let num_samples = sample_count.min(flat_index.len());
    let search_config = DfrrSearchConfig::from_dfrr_config(dfrr_config);

    let mut total_recall = 0.0_f32;
    let mut valid_samples = 0u32;

    // Use evenly spaced nodes as sample queries.
    let step = flat_index.len().max(1) / num_samples.max(1);
    for sample_idx in 0..num_samples {
        let node_raw = sample_idx * step;
        let Ok(node) = NodeId::try_from_usize(node_raw) else {
            continue;
        };
        if flat_index
            .vectors()
            .dequantize_into(node, &mut scratch)
            .is_err()
        {
            continue;
        }

        // Get ground truth from flat index.
        let Ok(flat_results) = flat_index.query(&scratch, k) else {
            continue;
        };

        // Get HNSW results.
        let Ok(hnsw_results) = search(graph, vectors, &scratch, k, search_config) else {
            continue;
        };

        // Compute overlap.
        let flat_set: HashSet<NodeId> = flat_results.iter().map(|r| r.node).collect();
        let mut overlap = 0u32;
        for hnsw_result in &hnsw_results {
            if flat_set.contains(&hnsw_result.node) {
                overlap += 1;
            }
        }

        let denominator = flat_set.len().max(1) as f32;
        total_recall += overlap as f32 / denominator;
        valid_samples += 1;
    }

    if valid_samples == 0 {
        return 0.0;
    }

    total_recall / valid_samples as f32
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::time::{Duration, sleep};

    fn tiny_vectors() -> Float32Vectors {
        Float32Vectors::from_f32(&[
            vec![1.0_f32, 0.0],
            vec![0.0, 1.0],
            vec![0.9, 0.1],
            vec![0.3, 0.7],
        ])
        .unwrap_or_else(|e| panic!("test vectors: {e}"))
    }

    fn tiny_dfrr_config() -> DfrrConfig {
        DfrrConfig {
            max_neighbors: 4,
            ef_construction: 16,
            ef_search: 8,
            max_levels: 4,
        }
    }

    // P05.M3.09 — staging queries use flat index
    #[test]
    fn p05_m3_09_staging_queries_use_flat() {
        let vectors = tiny_vectors();
        let state = IndexState::staging(vectors);
        assert!(state.is_staging());
        assert!(!state.is_ready());

        let results = state.query(&[0.95, 0.05], 2).unwrap();
        assert_eq!(results.len(), 2);
        // Closest to [0.95, 0.05] should be node 0 ([1.0, 0.0]) or node 2 ([0.9, 0.1])
        let top_node = results.first().map(|r| r.node.as_u32()).unwrap_or(u32::MAX);
        assert!(
            top_node == 0 || top_node == 2,
            "top result should be node 0 or 2, got {top_node}"
        );
    }

    // P05.M3.10 — ready queries use HNSW
    #[test]
    fn p05_m3_10_ready_queries_use_hnsw() {
        let vectors = tiny_vectors();
        let config = tiny_dfrr_config();
        let mut graph = FlatGraph::new(config.max_levels, config.max_neighbors).unwrap();
        crate::build::build_graph(&mut graph, &vectors, config).unwrap();

        let state = IndexState::ready(graph, vectors, config);
        assert!(state.is_ready());
        assert!(!state.is_staging());

        let results = state.query(&[0.95, 0.05], 2).unwrap();
        assert_eq!(results.len(), 2);
        // HNSW should also find node 0 or 2 as closest
        let top_node = results.first().map(|r| r.node.as_u32()).unwrap_or(u32::MAX);
        assert!(
            top_node == 0 || top_node == 2,
            "top result should be node 0 or 2, got {top_node}"
        );
    }

    // P05.M3.11 — promote fails when completeness below threshold
    #[tokio::test]
    async fn p05_m3_11_promote_fails_low_completeness() {
        let vectors = tiny_vectors();
        let mut state = IndexState::staging(vectors);

        // Force low completeness
        if let IndexState::Staging {
            ref mut completeness,
            ..
        } = state
        {
            *completeness = 0.5;
        }

        let config = tiny_dfrr_config();
        let promote = PromoteConfig {
            completeness_threshold: 0.95,
            ..PromoteConfig::default()
        };

        let result = state.try_promote(config, promote).await;
        assert!(result.is_err());
        let (returned_state, err) = result.unwrap_err();
        assert!(returned_state.is_staging());
        assert!(matches!(err, IndexStateError::PromoteFailed { .. }));
    }

    // P05.M3.12 — promote fails when recall below threshold (contrived)
    #[tokio::test]
    async fn p05_m3_12_promote_fails_low_recall() {
        let vectors = tiny_vectors();
        let state = IndexState::staging(vectors);
        let config = tiny_dfrr_config();

        // Set an impossibly high recall threshold.
        let promote = PromoteConfig {
            completeness_threshold: 0.0,
            recall_threshold: 1.1, // impossible
            recall_k: 10,
            sample_count: 2,
        };

        let mut state = state.try_promote(config, promote).await.unwrap();
        assert!(state.is_building());

        loop {
            match state.try_promote(config, promote).await {
                Ok(state) => {
                    panic!(
                        "expected recall gate failure for threshold 1.1, got ready state {state:?}"
                    );
                },
                Err((next_state, IndexStateError::QueryDuringTransition)) => {
                    state = next_state;
                    sleep(Duration::from_millis(1)).await;
                },
                Err((_, err)) => {
                    assert!(matches!(err, IndexStateError::RecallBelowThreshold { .. }));
                    break;
                },
            }
        }
    }

    // P05.M3.07 — completeness tracking
    #[test]
    fn p05_m3_07_completeness_tracking() {
        let vectors = tiny_vectors();
        let state = IndexState::staging(vectors);
        assert!((state.completeness() - 1.0).abs() < f32::EPSILON);

        // Empty vectors → completeness 0.0
        let empty = Float32Vectors::from_f32(&Vec::<Vec<f32>>::new()).unwrap();
        let empty_state = IndexState::staging(empty);
        assert!((empty_state.completeness() - 0.0).abs() < f32::EPSILON);
    }

    // P05.M3.13 — query during Building and poll to ready
    #[tokio::test]
    async fn p05_m3_13_building_query_and_full_lifecycle() {
        let vectors = tiny_vectors();
        let state = IndexState::staging(vectors);
        assert!(state.is_staging());

        // Query in staging mode
        let staging_results = state.query(&[1.0, 0.0], 2).unwrap();
        assert!(!staging_results.is_empty());

        // Start background promotion.
        let config = tiny_dfrr_config();
        let promote = PromoteConfig {
            completeness_threshold: 0.5,
            recall_threshold: 0.5,
            recall_k: 2,
            sample_count: 2,
        };

        let mut state = state.try_promote(config, promote).await.unwrap();
        assert!(state.is_building());

        let building_query = state.query(&[1.0, 0.0], 2).unwrap();
        assert_eq!(building_query, staging_results);

        let ready_state = loop {
            match state.try_promote(config, promote).await {
                Ok(state) if state.is_ready() => break state,
                Err((next_state, IndexStateError::QueryDuringTransition)) => {
                    state = next_state;
                    let poll_results = state.query(&[1.0, 0.0], 2).unwrap();
                    assert!(!poll_results.is_empty());
                    sleep(Duration::from_millis(1)).await;
                },
                Ok(state) => {
                    assert!(state.is_ready());
                    break state;
                },
                Err((_, err)) => {
                    panic!("promotion failed while building: {err}");
                },
            }
        };
        assert!(ready_state.is_ready());

        // Query in ready mode.
        let ready_results = ready_state.query(&[1.0, 0.0], 2).unwrap();
        assert!(!ready_results.is_empty());

        // Both should find the same top-1 (node 0 = [1.0, 0.0])
        let staging_top = staging_results.first().map(|r| r.node.as_u32());
        let ready_top = ready_results.first().map(|r| r.node.as_u32());
        assert_eq!(
            staging_top, ready_top,
            "staging and ready should agree on top-1"
        );
    }

    // P05.M3.14 — completeness is tracked dynamically while building.
    #[tokio::test]
    async fn p05_m3_14_building_completeness_reflects_progress() {
        let vectors = tiny_vectors();
        let state = IndexState::staging(vectors);

        let config = tiny_dfrr_config();
        let promote = PromoteConfig {
            completeness_threshold: 0.0,
            recall_threshold: 0.0,
            recall_k: 1,
            sample_count: 1,
        };

        let mut state = state.try_promote(config, promote).await.unwrap();
        assert!(state.is_building());

        let mut max_observed = state.completeness();
        for _ in 0..128 {
            max_observed = max_observed.max(state.completeness());
            match state.try_promote(config, promote).await {
                Ok(state) => {
                    assert!(state.is_ready());
                    assert!((state.completeness() - 1.0).abs() < f32::EPSILON);
                    return;
                },
                Err((next_state, IndexStateError::QueryDuringTransition)) => {
                    state = next_state;
                    let current = state.completeness();
                    assert!(current >= max_observed);
                    max_observed = max_observed.max(current);
                    sleep(Duration::from_millis(1)).await;
                },
                Err((_, err)) => {
                    panic!("promotion unexpectedly failed while tracking completeness: {err}");
                },
            }
        }

        panic!("promotion did not finish while monitoring completeness");
    }

    #[test]
    fn staging_scores_match_cosine_similarity_scale() {
        let vectors = tiny_vectors();
        let index = FlatCosineIndex::new(vectors);
        let results = index.query(&[1.0, 0.0], 4).unwrap();

        let orthogonal_score = results
            .iter()
            .find(|result| result.node.as_u32() == 1)
            .map(|result| result.score)
            .unwrap_or(-1.0);

        assert!(
            orthogonal_score.abs() < 1e-9,
            "orthogonal vectors should score as zero cosine similarity"
        );
    }

    // Promote on already ready state returns error
    #[tokio::test]
    async fn promote_on_ready_returns_error() {
        let vectors = tiny_vectors();
        let config = tiny_dfrr_config();
        let mut graph = FlatGraph::new(config.max_levels, config.max_neighbors).unwrap();
        crate::build::build_graph(&mut graph, &vectors, config).unwrap();

        let state = IndexState::ready(graph, vectors, config);
        let result = state.try_promote(config, PromoteConfig::default()).await;
        assert!(result.is_err());
        let (_, err) = result.unwrap_err();
        assert!(matches!(err, IndexStateError::QueryDuringTransition));
    }
}
