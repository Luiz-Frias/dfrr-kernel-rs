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
use crate::errors::{BuildError, GraphError, IndexStateError, SearchError};
use crate::graph::FlatGraph;
use crate::pq::report::PQTightnessReport;
use crate::pq::shadow::{ShadowPQCollector, query_hash};
use crate::search::{DfrrSearchConfig, SearchResult, search};
use crate::types::NodeId;
use crate::vectors::{Float32Vectors, VectorStore};
use std::cmp::Ordering;
use std::collections::HashSet;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};
use tracing::warn;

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

    /// Brute-force cosine similarity search (no shadow PQ).
    pub fn query(&self, q: &[f32], k: usize) -> Result<Vec<SearchResult>, SearchError> {
        self.query_with_shadow(q, k, None)
    }

    /// Brute-force cosine similarity search with optional shadow PQ recording.
    ///
    /// Returns the top-k results ordered by score (descending), with
    /// deterministic tie-breaking by `NodeId`.
    ///
    /// When `shadow` is `Some`, parasitically records `(true_distance, pq_distance)`
    /// pairs for each sampled candidate, where both distances use squared L2 so the
    /// tightness ratio compares like-for-like metrics. The ADC table is built
    /// **once** before the candidate loop. Observations are batch-appended under a
    /// **single lock** after the loop completes.
    pub fn query_with_shadow(
        &self,
        q: &[f32],
        k: usize,
        shadow_collector: Option<&ShadowPQCollector>,
    ) -> Result<Vec<SearchResult>, SearchError> {
        if k == 0 || self.is_empty() {
            return Ok(Vec::new());
        }

        let dim = self.vectors.dimension();
        if q.len() != dim {
            return Err(SearchError::DimensionMismatch {
                expected: dim,
                found: q.len(),
            });
        }

        let query_norm_sq = dot(q, q);
        if query_norm_sq <= 0.0 || !query_norm_sq.is_finite() {
            return Err(SearchError::InvalidQueryVector {
                reason: "query vector has zero or non-finite norm",
            });
        }

        let shadow_collector = shadow_collector.filter(|collector| collector.is_enabled());

        // Shadow PQ: build ADC table once per query (if active).
        let shadow_table = shadow_collector.and_then(|c| match c.build_query_table(q) {
            Ok(table) => Some(table),
            Err(e) => {
                warn!(
                    query_hash = query_hash(q),
                    error = %e,
                    "shadow PQ build_query_table failed, skipping shadow recording for this query"
                );
                None
            },
        });
        let q_hash = query_hash(q);

        let mut scratch = vec![0.0_f32; dim];
        let mut results = Vec::with_capacity(self.len());
        let shadow_capacity = shadow_collector.map_or(0, |collector| {
            collector.recommended_batch_capacity(self.len())
        });
        let mut shadow_pairs: Vec<(f32, f32)> = Vec::with_capacity(shadow_capacity);

        for idx in 0..self.len() {
            let node = NodeId::try_from_usize(idx)
                .map_err(GraphError::from)
                .map_err(SearchError::Graph)?;

            self.vectors
                .dequantize_into(node, &mut scratch)
                .map_err(SearchError::VectorStore)?;

            let vec_norm_sq = dot(&scratch, &scratch);
            if vec_norm_sq <= 0.0 {
                continue;
            }

            let denom = (query_norm_sq * vec_norm_sq).sqrt();
            if denom <= 0.0 || !denom.is_finite() {
                continue;
            }

            let dot_product = dot(q, &scratch);
            let cosine = (dot_product / denom).clamp(-1.0, 1.0);
            let score = cosine.max(0.0);

            // Shadow PQ: record observation if sampling selects this pair.
            if let (Some(collector), Some(table)) = (shadow_collector, shadow_table.as_ref())
                && collector.should_sample(q_hash, node)
                && let Some(pq_dist) = collector.shadow_distance(table, node)
            {
                let true_dist = squared_l2_from_norms(query_norm_sq, vec_norm_sq, dot_product);
                shadow_pairs.push((true_dist, pq_dist));
            }

            results.push(SearchResult {
                node,
                score: f64::from(score),
            });
        }

        // Shadow PQ: batch-append under single lock (post-loop).
        if let Some(collector) = shadow_collector
            && !shadow_pairs.is_empty()
        {
            collector.record_raw_batch(&shadow_pairs);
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

/// Exact squared L2 distance derived from norms and dot product.
fn squared_l2_from_norms(query_norm_sq: f32, vector_norm_sq: f32, dot_product: f32) -> f32 {
    // Clamp tiny negatives from floating-point roundoff on identical vectors.
    (2.0_f32.mul_add(-dot_product, query_norm_sq + vector_norm_sq)).max(0.0)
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
        /// Lane 3: parasitic PQ measurement (optional, config-driven).
        shadow_pq: Option<ShadowPQCollector>,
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
        /// Lane 3: parasitic PQ measurement (carried from Staging).
        shadow_pq: Option<ShadowPQCollector>,
    },
    /// Lane 3: HNSW search after successful promotion.
    Ready {
        /// Built HNSW graph.
        graph: FlatGraph,
        /// Vectors used during search.
        vectors: Float32Vectors,
        /// DFRR configuration used for search.
        dfrr_config: DfrrConfig,
        /// Shadow PQ report extracted on promotion (if shadow was active).
        shadow_pq_report: Option<PQTightnessReport>,
        /// PQ bound extracted from shadow collector at promotion time.
        /// `Some` when `PQDecision` is `Integrate` or `Partial`.
        pq_bound: Option<crate::dfrr::ub::PQBound>,
    },
}

/// Progress tracking state for background HNSW construction.
#[derive(Debug)]
pub struct BuildTaskState {
    handle: tokio::task::JoinHandle<Result<FlatGraph, BuildError>>,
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
    /// Create a new staging state from vectors (no shadow PQ).
    pub fn staging(vectors: Float32Vectors) -> Self {
        let completeness = if vectors.is_empty() { 0.0 } else { 1.0 };
        Self::Staging {
            flat_index: FlatCosineIndex::new(vectors),
            completeness,
            shadow_pq: None,
        }
    }

    /// Create a staging state with shadow PQ collection enabled.
    ///
    /// Trains a PQ codebook and pre-encodes all vectors at construction time.
    ///
    /// # Errors
    ///
    /// Returns [`IndexStateError::ShadowPQInit`] if codebook training or encoding fails.
    pub fn staging_with_shadow_pq(
        vectors: Float32Vectors,
        shadow_config: crate::pq::config::ShadowPQConfig,
    ) -> Result<Self, IndexStateError> {
        let completeness = if vectors.is_empty() { 0.0 } else { 1.0 };
        if !shadow_config.enabled {
            return Ok(Self::Staging {
                flat_index: FlatCosineIndex::new(vectors),
                completeness,
                shadow_pq: None,
            });
        }
        let collector = ShadowPQCollector::build(&vectors, shadow_config).map_err(|e| {
            IndexStateError::ShadowPQInit {
                reason: e.to_string(),
            }
        })?;
        Ok(Self::Staging {
            flat_index: FlatCosineIndex::new(vectors),
            completeness,
            shadow_pq: Some(collector),
        })
    }

    /// Create a ready state from a pre-built graph and vectors.
    pub const fn ready(graph: FlatGraph, vectors: Float32Vectors, dfrr_config: DfrrConfig) -> Self {
        Self::Ready {
            graph,
            vectors,
            dfrr_config,
            shadow_pq_report: None,
            pq_bound: None,
        }
    }

    /// Dispatch a query to the active index variant.
    ///
    /// In Staging/Building mode, runs shadow PQ recording parasitically
    /// if a collector is present (Lane 3).
    pub fn query(&self, q: &[f32], k: usize) -> Result<Vec<SearchResult>, IndexStateError> {
        match self {
            Self::Staging {
                flat_index,
                shadow_pq,
                ..
            }
            | Self::Building {
                flat_index,
                shadow_pq,
                ..
            } => flat_index
                .query_with_shadow(q, k, shadow_pq.as_ref())
                .map_err(IndexStateError::Search),
            Self::Ready {
                graph,
                vectors,
                dfrr_config,
                ..
            } => {
                let config = DfrrSearchConfig::from_dfrr_config(*dfrr_config);
                search(graph, vectors, q, k, config).map_err(IndexStateError::Search)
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
    /// Returns `IndexStateError::RecallValidationFailed` if sample recall
    /// comparisons cannot be computed.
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
                shadow_pq,
            } => {
                if completeness < promote_config.completeness_threshold {
                    return Err((
                        Self::Staging {
                            flat_index,
                            completeness,
                            shadow_pq,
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

                let handle =
                    tokio::task::spawn_blocking(move || -> Result<FlatGraph, BuildError> {
                        let mut graph =
                            FlatGraph::new(dfrr_config.max_levels, dfrr_config.max_neighbors)?;
                        let mut on_progress = move |indexed: usize| {
                            indexed_count_for_task.store(indexed, AtomicOrdering::Release);
                        };
                        build_graph_with_progress(
                            &mut graph,
                            &vectors_for_build,
                            dfrr_config,
                            &mut on_progress,
                        )?;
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
                    shadow_pq,
                })
            },
            Self::Building {
                flat_index,
                build_task,
                vectors,
                dfrr_config,
                promote_config,
                shadow_pq,
            } => {
                if build_task.is_running() {
                    return Err((
                        Self::Building {
                            flat_index,
                            build_task,
                            vectors,
                            dfrr_config,
                            promote_config,
                            shadow_pq,
                        },
                        IndexStateError::QueryDuringTransition,
                    ));
                }

                let task_completeness = build_task.completeness();
                let graph = match build_task.handle.await {
                    Ok(Ok(graph)) => graph,
                    Ok(Err(source)) => {
                        return Err((
                            Self::Staging {
                                flat_index,
                                completeness: task_completeness,
                                shadow_pq,
                            },
                            IndexStateError::BuildError {
                                reason: "background HNSW build failed".to_string(),
                                source: Some(source),
                            },
                        ));
                    },
                    Err(error) => {
                        let join_error = BuildError::BuildTaskJoinFailure {
                            message: error.to_string(),
                        };
                        return Err((
                            Self::Staging {
                                flat_index,
                                completeness: task_completeness,
                                shadow_pq,
                            },
                            IndexStateError::BuildError {
                                reason: "background HNSW build task failed".to_string(),
                                source: Some(join_error),
                            },
                        ));
                    },
                };

                let recall = match validate_recall(
                    &flat_index,
                    &graph,
                    &vectors,
                    dfrr_config,
                    promote_config.recall_k,
                    promote_config.sample_count,
                ) {
                    Ok(recall) => recall,
                    Err(error) => {
                        return Err((
                            Self::Staging {
                                flat_index,
                                completeness: task_completeness,
                                shadow_pq,
                            },
                            error,
                        ));
                    },
                };

                if recall < promote_config.recall_threshold {
                    return Err((
                        Self::Staging {
                            flat_index,
                            completeness: task_completeness,
                            shadow_pq,
                        },
                        IndexStateError::RecallBelowThreshold {
                            k: promote_config.recall_k,
                            recall,
                            threshold: promote_config.recall_threshold,
                        },
                    ));
                }

                // Extract shadow PQ report (borrow) then conditionally consume
                // the collector for PQ bound codes (move). The report must be
                // extracted first since extract_for_pq_bound consumes self.
                let shadow_pq_report = shadow_pq.as_ref().map(ShadowPQCollector::report);
                let pq_bound =
                    extract_pq_bound_from_collector(shadow_pq, shadow_pq_report.as_ref());

                Ok(Self::Ready {
                    graph,
                    vectors,
                    dfrr_config,
                    shadow_pq_report,
                    pq_bound,
                })
            },
            Self::Ready { .. } => Err((self, IndexStateError::QueryDuringTransition)),
        }
    }
}

/// Extract a `PQBound` from a shadow PQ collector, gated by `PQDecision`.
///
/// Consumes the collector (moving ~29MB of PQ codes at 600K vectors) and frees
/// the observation ring buffer. Returns `None` if no collector, or if the
/// tightness decision is `Skip`/`Insufficient`.
fn extract_pq_bound_from_collector(
    collector: Option<ShadowPQCollector>,
    report: Option<&PQTightnessReport>,
) -> Option<crate::dfrr::ub::PQBound> {
    use crate::pq::report::PQDecision;

    let collector = collector?;
    let decision = report?.decision();

    match decision {
        PQDecision::Integrate | PQDecision::Partial => {
            let (codebook, codes, residual_norms, n_vectors) = collector.extract_for_pq_bound();
            match crate::dfrr::ub::PQBound::new_with_residual_norms(
                codebook,
                codes,
                residual_norms,
                n_vectors,
            ) {
                Ok(bound) => {
                    tracing::info!(?decision, n_vectors, "PQ bound extracted at promotion");
                    Some(bound)
                },
                Err(error) => {
                    warn!(
                        ?decision,
                        %error,
                        "PQ bound construction failed at promotion — proceeding without PQ UB"
                    );
                    None
                },
            }
        },
        PQDecision::Skip | PQDecision::Insufficient => {
            tracing::debug!(?decision, "PQ bound skipped at promotion");
            // Collector is dropped here — observation ring buffer freed.
            None
        },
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
) -> Result<f32, IndexStateError> {
    if flat_index.is_empty() || k == 0 || sample_count == 0 {
        return Ok(1.0);
    }

    let dim = flat_index.vectors().dimension();
    let mut scratch = vec![0.0_f32; dim];
    let num_samples = sample_count.min(flat_index.len());
    let search_config = DfrrSearchConfig::from_dfrr_config(dfrr_config);

    let mut total_recall = 0.0_f32;
    let mut valid_samples = 0u32;
    let mut failed_samples = 0u32;
    let mut failure_reason = String::new();

    // Use evenly spaced nodes as sample queries.
    let step = flat_index.len().max(1) / num_samples.max(1);
    for sample_idx in 0..num_samples {
        let node_raw = sample_idx * step;
        let Ok(node) = NodeId::try_from_usize(node_raw) else {
            failed_samples += 1;
            if failure_reason.is_empty() {
                failure_reason = "sample index conversion failed".to_string();
            }
            continue;
        };
        if let Err(error) = flat_index.vectors().dequantize_into(node, &mut scratch) {
            failed_samples += 1;
            if failure_reason.is_empty() {
                failure_reason = format!("sample dequantize failed: {error}");
            }
            continue;
        }

        // Get ground truth from flat index.
        let flat_results = match flat_index.query(&scratch, k) {
            Ok(flat_results) => flat_results,
            Err(error) => {
                failed_samples += 1;
                if failure_reason.is_empty() {
                    failure_reason = format!("flat comparison query failed: {error}");
                }
                continue;
            },
        };

        let hnsw_results = match search(graph, vectors, &scratch, k, search_config) {
            Ok(results) => results,
            Err(error) => {
                failed_samples += 1;
                if failure_reason.is_empty() {
                    failure_reason = format!("HNSW comparison query failed: {error}");
                }
                continue;
            },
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
        let reason = if failure_reason.is_empty() {
            "no sampled query comparisons completed".to_string()
        } else {
            failure_reason
        };
        return Err(IndexStateError::RecallValidationFailed {
            requested_samples: num_samples,
            valid_samples,
            failed_samples,
            reason,
        });
    }

    Ok(total_recall / valid_samples as f32)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pq::config::{PQConfig, ShadowPQConfig};
    use std::thread;
    use std::time::Duration;
    use tokio::time::sleep;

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

    #[test]
    fn p05_m3_15_recall_validation_fails_when_no_samples_are_valid() {
        let vectors = tiny_vectors();
        let flat_index = FlatCosineIndex::new(vectors.clone());
        let config = tiny_dfrr_config();

        // Empty graph keeps recall comparison from returning valid HNSW results.
        let graph = FlatGraph::new(config.max_levels, config.max_neighbors).unwrap();

        let result = validate_recall(&flat_index, &graph, flat_index.vectors(), config, 2, 4);
        let Err(error) = result else {
            panic!("expected recall validation failure when HNSW comparisons never succeed");
        };

        let IndexStateError::RecallValidationFailed {
            requested_samples,
            valid_samples,
            failed_samples,
            reason,
        } = error
        else {
            panic!("unexpected recall validation error: {error}");
        };

        assert_eq!(requested_samples, 4);
        assert_eq!(valid_samples, 0);
        assert_eq!(failed_samples, 4);
        assert!(
            reason.contains("HNSW comparison query failed"),
            "reason should include HNSW failure detail: {reason}"
        );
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

    #[test]
    fn shadow_tightness_uses_squared_l2_distance() {
        let vectors =
            Float32Vectors::from_f32(&[vec![1.0_f32, 0.0], vec![0.0, 1.0], vec![0.0, 1.0]])
                .unwrap_or_else(|error| panic!("shadow vectors: {error}"));
        let index = FlatCosineIndex::new(vectors.clone());
        let collector = ShadowPQCollector::build(
            &vectors,
            ShadowPQConfig {
                enabled: true,
                sample_rate: 1.0,
                codebook: PQConfig {
                    n_sub: 1,
                    n_centroids: 2,
                    min_training_vectors: 3,
                    sub_dim: 2,
                },
                seed: 0,
            },
        )
        .unwrap_or_else(|error| panic!("shadow collector: {error}"));

        let results = index
            .query_with_shadow(&[1.0, 0.0], 3, Some(&collector))
            .unwrap_or_else(|error| panic!("shadow query: {error}"));
        assert_eq!(results.len(), 3);

        let report = collector.report();
        assert_eq!(report.sample_count, 3);
        assert!(
            (report.overall.median - 1.0).abs() < 1e-6,
            "exact PQ matches should produce a unit tightness ratio, got {}",
            report.overall.median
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

    #[test]
    fn p05_m3_15_query_dimension_mismatch_maps_to_search_error_envelope() {
        let state = IndexState::staging(tiny_vectors());
        let err = state.query(&[1.0], 2).unwrap_err();
        let envelope: semantic_code_shared::ErrorEnvelope = err.into();
        assert_eq!(
            envelope.code,
            semantic_code_shared::ErrorCode::new("dfrr", "search_dimension_mismatch")
        );
        assert_eq!(
            envelope.metadata.get("expected").map(String::as_str),
            Some("2")
        );
        assert_eq!(
            envelope.metadata.get("found").map(String::as_str),
            Some("1")
        );
    }

    #[tokio::test]
    async fn p05_m3_16_transition_error_uses_retriable_envelope() {
        let vectors = tiny_vectors();
        let flat_index = FlatCosineIndex::new(vectors.clone());
        let config = tiny_dfrr_config();
        let state = IndexState::Building {
            flat_index,
            build_task: BuildTaskState {
                handle: tokio::task::spawn_blocking(move || -> Result<FlatGraph, BuildError> {
                    thread::sleep(Duration::from_millis(100));
                    Ok(FlatGraph::new(config.max_levels, config.max_neighbors)?)
                }),
                indexed_count: Arc::new(AtomicUsize::new(0)),
                total_count: vectors.len(),
            },
            vectors,
            dfrr_config: config,
            promote_config: PromoteConfig::default(),
            shadow_pq: None,
        };

        let err = match state.try_promote(config, PromoteConfig::default()).await {
            Err((_, error)) => error,
            Ok(state) => panic!("expected transition state from in-flight build, got {state:?}"),
        };

        let envelope: semantic_code_shared::ErrorEnvelope = err.into();
        assert_eq!(
            envelope.code,
            semantic_code_shared::ErrorCode::new("dfrr", "index_state_query_during_transition")
        );
        assert_eq!(envelope.class, semantic_code_shared::ErrorClass::Retriable);
    }

    // P08.M2 — full shadow PQ lifecycle: staging → building → ready with report
    #[tokio::test]
    async fn shadow_pq_lifecycle_produces_report_on_promote() {
        let vectors = tiny_vectors();
        let shadow_config = ShadowPQConfig {
            enabled: true,
            sample_rate: 1.0,
            codebook: PQConfig {
                n_sub: 1,
                n_centroids: 2,
                min_training_vectors: 2,
                sub_dim: 2,
            },
            seed: 42,
        };

        let state = IndexState::staging_with_shadow_pq(vectors, shadow_config).unwrap();
        assert!(state.is_staging());

        // Query to accumulate shadow observations.
        let results = state.query(&[0.95, 0.05], 2).unwrap();
        assert!(!results.is_empty());

        // Promote through building → ready.
        let config = tiny_dfrr_config();
        let promote = PromoteConfig {
            completeness_threshold: 0.0,
            recall_threshold: 0.0,
            recall_k: 1,
            sample_count: 1,
        };

        let mut state = state.try_promote(config, promote).await.unwrap();
        assert!(state.is_building());

        let ready_state = loop {
            match state.try_promote(config, promote).await {
                Ok(s) if s.is_ready() => break s,
                Err((next, IndexStateError::QueryDuringTransition)) => {
                    state = next;
                    sleep(Duration::from_millis(1)).await;
                },
                Ok(s) => break s,
                Err((_, err)) => panic!("promotion failed: {err}"),
            }
        };

        // Verify shadow PQ report was extracted on promotion.
        match &ready_state {
            IndexState::Ready {
                shadow_pq_report, ..
            } => {
                let report = shadow_pq_report
                    .as_ref()
                    .expect("shadow PQ report should be present after promotion");
                assert!(
                    report.sample_count > 0,
                    "report should have observations from staging queries"
                );
            },
            _ => panic!("expected Ready state"),
        }
    }

    #[test]
    fn staging_with_disabled_shadow_pq_skips_collector() {
        let vectors = tiny_vectors();
        let shadow_config = ShadowPQConfig {
            enabled: false,
            sample_rate: 1.0,
            codebook: PQConfig {
                n_sub: 1,
                n_centroids: 2,
                min_training_vectors: 2,
                sub_dim: 2,
            },
            seed: 42,
        };

        let state = IndexState::staging_with_shadow_pq(vectors, shadow_config).unwrap();
        match state {
            IndexState::Staging { shadow_pq, .. } => assert!(shadow_pq.is_none()),
            _ => panic!("expected Staging state"),
        }
    }
}
