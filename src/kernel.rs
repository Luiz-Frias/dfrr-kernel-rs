//! Real DFRR kernel implementation with lazy-initialized state.
//!
//! The kernel builds its internal DFRR structures (`FlatGraph`, `Float32Vectors`,
//! `RankIndex`) from a `VectorIndex` on the first search call, using `OnceLock`
//! for thread-safe, lock-free reads on subsequent queries.

use crate::build::build_graph;
use crate::config::{ClusteringConfig, DfrrConfig, QueryRankStrategyKind};
use crate::dfrr::rank::{ClusterId, QueryRankStrategy, RankIndex};
use crate::dfrr::search::{DfrrLoopConfig, DfrrSearchMetrics, dfrr_search_with_strategy};
use crate::graph::FlatGraph;
use crate::types::NodeId;
use crate::vectors::{BinaryVectors, Float32Vectors, StoredVectorSlice, VectorStore};
use semantic_code_shared::{ErrorCode, ErrorEnvelope};
use semantic_code_vector::{
    KernelSearchStats, VectorIndex, VectorKernel, VectorKernelKind, VectorMatch,
    VectorSearchBackend, VectorSearchOutput,
};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::OnceLock;
use tracing::instrument;

/// Configuration for the DFRR kernel.
#[derive(Debug, Clone, Copy, Default)]
pub struct DfrrKernelConfig {
    /// Loop configuration for the DFRR search.
    pub loop_config: DfrrLoopConfig,
    /// Graph build configuration.
    pub graph_config: DfrrConfig,
    /// Clustering configuration for rank-based frontier pruning.
    pub clustering: ClusteringConfig,
}

/// Lazily-initialized DFRR state built from a `VectorIndex`.
pub(crate) struct DfrrReadyState {
    pub(crate) graph: FlatGraph,
    pub(crate) vectors: Float32Vectors,
    pub(crate) binary_vectors: BinaryVectors,
    pub(crate) rank_index: RankIndex,
    /// Resolved query-aware routing strategy built from config at init time.
    pub(crate) query_strategy: QueryRankStrategy,
    /// Maps DFRR `NodeId(i)` → original string ID from `VectorIndex`.
    pub(crate) node_to_id: Vec<Box<str>>,
}

/// Real DFRR kernel that implements `VectorKernel`.
///
/// On the first `search()` call, the kernel lazily builds DFRR structures
/// (graph, vectors, rank index) from the `VectorIndex` data. Subsequent
/// searches reuse the cached state via `OnceLock` (lock-free reads).
///
/// When a snapshot directory is configured via [`set_snapshot_dir`], the
/// kernel will attempt to restore persisted state on first access, skipping
/// the expensive cold-start rebuild. If no persisted state is found, the
/// kernel builds from scratch and persists the result for future processes.
pub struct DfrrKernel {
    config: DfrrKernelConfig,
    state: OnceLock<DfrrReadyState>,
    /// Optional V2 snapshot directory for persisting/restoring DFRR state.
    snapshot_dir: OnceLock<PathBuf>,
}

impl std::fmt::Debug for DfrrKernel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DfrrKernel")
            .field("config", &self.config)
            .field("initialized", &self.state.get().is_some())
            .field("snapshot_dir", &self.snapshot_dir.get())
            .finish()
    }
}

impl DfrrKernel {
    /// Create a new DFRR kernel with the given configuration.
    #[must_use]
    pub const fn new(config: DfrrKernelConfig) -> Self {
        Self {
            config,
            state: OnceLock::new(),
            snapshot_dir: OnceLock::new(),
        }
    }

    /// Create a new DFRR kernel with default configuration.
    #[must_use]
    pub fn with_defaults() -> Self {
        Self::new(DfrrKernelConfig::default())
    }

    /// Set the V2 snapshot directory for persisting/restoring DFRR state.
    ///
    /// Must be called before the first search triggers state initialization.
    /// If called after initialization, the directory is stored for future
    /// persistence but the already-built state is not affected.
    pub fn set_snapshot_dir(&self, dir: impl Into<PathBuf>) {
        let _ = self.snapshot_dir.set(dir.into());
    }

    /// Search with an explicit per-call loop config override.
    ///
    /// Used by calibration to probe different BQ1 thresholds without
    /// reconstructing the kernel. The `DfrrReadyState` (graph, vectors,
    /// rank index) is shared — only the search parameters change.
    pub fn search_with_loop_config(
        &self,
        index: &VectorIndex,
        query: &[f32],
        limit: usize,
        loop_config: DfrrLoopConfig,
    ) -> semantic_code_shared::Result<VectorSearchOutput> {
        let state = self.ensure_ready(index)?;
        let search_start = std::time::Instant::now();
        let result = dfrr_search_with_strategy(
            &state.graph,
            &state.vectors,
            Some(&state.binary_vectors),
            query,
            limit,
            &state.rank_index,
            state.query_strategy,
            loop_config,
        )
        .map_err(|error| {
            ErrorEnvelope::unexpected(
                ErrorCode::new("vector", "dfrr_search"),
                format!("DFRR search failed: {error}"),
                semantic_code_shared::ErrorClass::NonRetriable,
            )
        })?;
        let kernel_search_duration_ns = u64::try_from(search_start.elapsed().as_nanos()).ok();
        let expansions = u64::try_from(result.expansions).map_err(|_| {
            ErrorEnvelope::unexpected(
                ErrorCode::new("vector", "dfrr_expansions_overflow"),
                "DFRR expansion count overflowed u64",
                semantic_code_shared::ErrorClass::NonRetriable,
            )
            .with_metadata("expansions", result.expansions.to_string())
        })?;

        let matches = result
            .results
            .iter()
            .filter_map(|sr| {
                let idx = sr.node.as_u32() as usize;
                let id = state.node_to_id.get(idx)?;
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "DFRR scores are cosine similarities in [0,1]; f32 is sufficient"
                )]
                Some(VectorMatch {
                    id: id.clone(),
                    score: sr.score as f32,
                })
            })
            .collect();

        let extra = build_extra_metrics(&result.metrics);

        Ok(VectorSearchOutput {
            matches,
            stats: KernelSearchStats {
                expansions: Some(expansions),
                kernel: VectorKernelKind::Dfrr,
                extra,
                kernel_search_duration_ns,
            },
        })
    }

    /// Ensure the DFRR state is initialized from the given `VectorIndex`.
    ///
    /// Attempts to restore from persisted snapshot first (if a snapshot
    /// directory is configured). Falls back to building from scratch, then
    /// persists the result for future processes.
    fn ensure_ready(&self, index: &VectorIndex) -> Result<&DfrrReadyState, ErrorEnvelope> {
        self.state.get_or_try_init(|| {
            // Try restoring from persisted state.
            if let Some(dir) = self.snapshot_dir.get() {
                match crate::snapshot::load_dfrr_state(dir) {
                    Ok(Some(state)) => {
                        // Validate that persisted state matches current index.
                        if state.node_to_id.len() == index.active_count()
                            && state.vectors.dimension() == index.dimension() as usize
                        {
                            return Ok(state);
                        }
                        tracing::info!(
                            persisted_nodes = state.node_to_id.len(),
                            index_active = index.active_count(),
                            persisted_dim = state.vectors.dimension(),
                            index_dim = index.dimension(),
                            "persisted DFRR state stale; rebuilding"
                        );
                    },
                    Ok(None) => {
                        tracing::debug!("no persisted DFRR state found; building from scratch");
                    },
                    Err(error) => {
                        tracing::warn!(
                            %error,
                            "failed to load persisted DFRR state; building from scratch"
                        );
                    },
                }
            }

            // Build from scratch.
            let state = build_dfrr_state(index, self.config)?;

            // Persist for future processes.
            if let Some(dir) = self.snapshot_dir.get()
                && let Err(error) = crate::snapshot::write_dfrr_state(dir, &state)
            {
                tracing::warn!(
                    %error,
                    "failed to persist DFRR state (non-fatal)"
                );
            }

            Ok(state)
        })
    }
}

impl VectorKernel for DfrrKernel {
    fn kind(&self) -> VectorKernelKind {
        VectorKernelKind::Dfrr
    }

    fn set_snapshot_dir(&self, dir: &std::path::Path) {
        Self::set_snapshot_dir(self, dir.to_path_buf());
    }

    fn search_with_config_override(
        &self,
        index: &VectorIndex,
        query: &[f32],
        limit: usize,
        backend: VectorSearchBackend,
        config_json: Option<&str>,
    ) -> semantic_code_shared::Result<VectorSearchOutput> {
        let Some(json) = config_json else {
            return self.search(index, query, limit, backend);
        };
        let loop_config: DfrrLoopConfig = serde_json::from_str(json).map_err(|error| {
            ErrorEnvelope::unexpected(
                ErrorCode::new("vector", "dfrr_config_parse"),
                format!("failed to parse DfrrLoopConfig override: {error}"),
                semantic_code_shared::ErrorClass::NonRetriable,
            )
        })?;
        self.search_with_loop_config(index, query, limit, loop_config)
    }

    #[instrument(
        name = "kernel.dfrr.search",
        skip_all,
        fields(
            limit,
            active_records = tracing::field::Empty,
            dfrr.expansions = tracing::field::Empty
        )
    )]
    fn search(
        &self,
        index: &VectorIndex,
        query: &[f32],
        limit: usize,
        _backend: VectorSearchBackend,
    ) -> semantic_code_shared::Result<VectorSearchOutput> {
        let state = self.ensure_ready(index)?;
        let span = tracing::Span::current();
        span.record("active_records", state.node_to_id.len());

        let search_start = std::time::Instant::now();
        let result = dfrr_search_with_strategy(
            &state.graph,
            &state.vectors,
            Some(&state.binary_vectors),
            query,
            limit,
            &state.rank_index,
            state.query_strategy,
            self.config.loop_config,
        )
        .map_err(|error| {
            ErrorEnvelope::unexpected(
                ErrorCode::new("vector", "dfrr_search"),
                format!("DFRR search failed: {error}"),
                semantic_code_shared::ErrorClass::NonRetriable,
            )
        })?;
        let kernel_search_duration_ns = u64::try_from(search_start.elapsed().as_nanos()).ok();

        span.record("dfrr.expansions", result.expansions);
        let expansions = u64::try_from(result.expansions).map_err(|_| {
            ErrorEnvelope::unexpected(
                ErrorCode::new("vector", "dfrr_expansions_overflow"),
                "DFRR expansion count overflowed u64",
                semantic_code_shared::ErrorClass::NonRetriable,
            )
            .with_metadata("expansions", result.expansions.to_string())
        })?;

        let matches = result
            .results
            .iter()
            .filter_map(|sr| {
                let idx = sr.node.as_u32() as usize;
                let id = state.node_to_id.get(idx)?;
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "DFRR scores are cosine similarities in [0,1]; f32 is sufficient"
                )]
                Some(VectorMatch {
                    id: id.clone(),
                    score: sr.score as f32,
                })
            })
            .collect();

        let extra = build_extra_metrics(&result.metrics);

        Ok(VectorSearchOutput {
            matches,
            stats: KernelSearchStats {
                expansions: Some(expansions),
                kernel: VectorKernelKind::Dfrr,
                extra,
                kernel_search_duration_ns,
            },
        })
    }
}

/// Map internal [`DfrrSearchMetrics`] into the `extra` metrics map for
/// [`KernelSearchStats`]. Keys use camelCase to match the JSON wire format.
#[expect(
    clippy::cast_precision_loss,
    reason = "DFRR counters are small integers (< 2^53); f64 is exact"
)]
fn build_extra_metrics(m: &DfrrSearchMetrics) -> BTreeMap<Box<str>, f64> {
    let mut map = BTreeMap::new();
    map.insert("pulls".into(), m.pulls as f64);
    map.insert("rankPrunedCount".into(), m.rank_pruned_count as f64);
    map.insert(
        "peakBucketUtilization".into(),
        f64::from(m.peak_bucket_utilization),
    );
    map.insert("totalSplits".into(), m.total_splits as f64);
    map.insert("levelsTraversed".into(), m.levels_traversed as f64);
    map.insert("reSeeds".into(), m.re_seeds as f64);
    map.insert("hammingSkipped".into(), m.hamming_skipped as f64);
    map.insert("hammingConsidered".into(), m.hamming_considered as f64);
    map.insert("hammingKept".into(), m.hamming_kept as f64);
    map.insert(
        "bq1PercentileSampled".into(),
        m.bq1_percentile_sampled as f64,
    );
    map.insert(
        "bq1PercentileGoodSamples".into(),
        m.bq1_percentile_good_samples as f64,
    );
    map.insert(
        "bq1PercentileCutoffUpdates".into(),
        m.bq1_percentile_cutoff_updates as f64,
    );
    map
}

/// Build DFRR structures from a `VectorIndex`.
///
/// Extracts active records in deterministic order, builds a `FlatGraph`,
/// `Float32Vectors`, `RankIndex`, and a node-to-ID mapping.
#[instrument(
    name = "kernel.dfrr.build_state",
    skip_all,
    fields(
        active_records = tracing::field::Empty,
        dimension = tracing::field::Empty
    )
)]
fn build_dfrr_state(
    index: &VectorIndex,
    config: DfrrKernelConfig,
) -> Result<DfrrReadyState, ErrorEnvelope> {
    let active = index.active_records();
    let span = tracing::Span::current();
    span.record("active_records", active.len());
    span.record("dimension", index.dimension());

    if active.is_empty() {
        return empty_dfrr_state(config);
    }

    // Extract vectors and build ID mapping (NodeId order = active_records order).
    let vector_slices: Vec<&[f32]> = active
        .iter()
        .map(|record| record.vector.as_slice())
        .collect();
    let mut node_to_id: Vec<Box<str>> = active.iter().map(|record| record.id.clone()).collect();

    let mut vectors = Float32Vectors::from_f32(vector_slices.as_slice()).map_err(|error| {
        ErrorEnvelope::invariant(
            ErrorCode::new("vector", "dfrr_vector_build"),
            format!("failed to build Float32Vectors: {error}"),
        )
    })?;
    let mut binary_vectors = build_binary_vectors(&vectors)?;

    // Build the DFRR graph.
    let mut graph = FlatGraph::new(
        config.graph_config.max_levels,
        config.graph_config.max_neighbors,
    )
    .map_err(|error| {
        ErrorEnvelope::invariant(
            ErrorCode::new("vector", "dfrr_graph_build"),
            format!("failed to create FlatGraph: {error}"),
        )
    })?;
    let build_result = build_graph(&mut graph, &vectors, config.graph_config).map_err(|error| {
        ErrorEnvelope::invariant(
            ErrorCode::new("vector", "dfrr_graph_build"),
            format!("failed to build DFRR graph: {error}"),
        )
    })?;
    graph.set_max_populated_level(build_result.max_populated_level());
    graph.set_level_entrypoints(build_result.level_entrypoints().to_vec());

    // Apply Reverse Cuthill-McKee reordering for cache-friendly graph traversal.
    crate::reorder::reorder_graph(
        &mut graph,
        &mut vectors,
        &mut binary_vectors,
        &mut node_to_id,
    )
    .map_err(|error| {
        ErrorEnvelope::invariant(
            ErrorCode::new("vector", "dfrr_graph_reorder"),
            format!("failed to apply RCM graph reordering: {error}"),
        )
    })?;

    // Build rank index with real clustering for distance-based rank distributions.
    let clustered = crate::dfrr::clustering::build_clustered_rank_index_with_algorithm(
        &vectors,
        config.clustering.cluster_count.value(),
        config.clustering.algorithm,
        config.clustering.balance_constraint,
    )
    .map_err(|error| {
        ErrorEnvelope::invariant(
            ErrorCode::new("vector", "dfrr_rank_build"),
            format!("failed to build clustered rank index: {error}"),
        )
    })?;

    let query_strategy = resolve_query_strategy(&config.clustering, clustered.default_cluster);

    tracing::info!(
        nodes = node_to_id.len(),
        graph_levels = graph.level_count(),
        clusters = clustered.effective_cluster_count,
        "DFRR kernel state initialized with clustering"
    );

    Ok(DfrrReadyState {
        graph,
        vectors,
        binary_vectors,
        rank_index: clustered.rank_index,
        query_strategy,
        node_to_id,
    })
}

/// Create an empty DFRR state for an empty index.
fn empty_dfrr_state(config: DfrrKernelConfig) -> Result<DfrrReadyState, ErrorEnvelope> {
    let default_cluster = ClusterId::new(0).map_err(|error| {
        ErrorEnvelope::invariant(
            ErrorCode::new("vector", "dfrr_rank_build"),
            format!("invalid default cluster id: {error}"),
        )
    })?;
    let graph = FlatGraph::new(
        config.graph_config.max_levels,
        config.graph_config.max_neighbors,
    )
    .map_err(|error| {
        ErrorEnvelope::invariant(
            ErrorCode::new("vector", "dfrr_graph_build"),
            format!("failed to create empty FlatGraph: {error}"),
        )
    })?;
    let rank_index = RankIndex::build(&[]).map_err(|error| {
        ErrorEnvelope::invariant(
            ErrorCode::new("vector", "dfrr_rank_build"),
            format!("failed to build empty RankIndex: {error}"),
        )
    })?;
    let query_strategy = QueryRankStrategy::StaticCluster {
        cluster_id: default_cluster,
    };
    let vectors = Float32Vectors::from_f32::<Vec<f32>>(&[]).map_err(|error| {
        ErrorEnvelope::invariant(
            ErrorCode::new("vector", "dfrr_vector_build"),
            format!("failed to build empty Float32Vectors: {error}"),
        )
    })?;
    let binary_vectors = build_binary_vectors(&vectors)?;
    Ok(DfrrReadyState {
        graph,
        vectors,
        binary_vectors,
        rank_index,
        query_strategy,
        node_to_id: Vec::new(),
    })
}

/// Map configuration-level [`QueryRankStrategyKind`] to the runtime
/// [`QueryRankStrategy`], using the default cluster from clustering results.
const fn resolve_query_strategy(
    config: &ClusteringConfig,
    default_cluster: ClusterId,
) -> QueryRankStrategy {
    match config.query_strategy {
        QueryRankStrategyKind::Static => QueryRankStrategy::StaticCluster {
            cluster_id: default_cluster,
        },
        QueryRankStrategyKind::NearestCentroid => QueryRankStrategy::NearestCentroid {
            fallback_cluster: Some(default_cluster),
        },
        QueryRankStrategyKind::NearestCentroidMultiProbe {
            probe_count,
            min_cluster_size,
        } => QueryRankStrategy::NearestCentroidMultiProbe {
            fallback_cluster: Some(default_cluster),
            probe_count,
            min_cluster_size,
        },
    }
}

fn build_binary_vectors(vectors: &Float32Vectors) -> Result<BinaryVectors, ErrorEnvelope> {
    let mut rows: Vec<&[f32]> = Vec::with_capacity(vectors.len());
    for index in 0..vectors.len() {
        let node = NodeId::try_from_usize(index).map_err(|error| {
            ErrorEnvelope::invariant(
                ErrorCode::new("vector", "dfrr_binary_vector_rows"),
                format!("failed to convert row index {index} to NodeId: {error}"),
            )
        })?;

        let row = vectors.vector_slice(node).map_err(|error| {
            ErrorEnvelope::invariant(
                ErrorCode::new("vector", "dfrr_binary_vector_rows"),
                format!(
                    "failed to read Float32Vectors row {}: {error}",
                    node.as_u32()
                ),
            )
        })?;
        match row {
            StoredVectorSlice::F32(values) => rows.push(values),
            StoredVectorSlice::U8(_) => {
                return Err(ErrorEnvelope::invariant(
                    ErrorCode::new("vector", "dfrr_binary_vector_rows"),
                    "Float32Vectors unexpectedly returned quantized row payload",
                ));
            },
        }
    }

    BinaryVectors::from_f32_vectors(rows.as_slice()).map_err(|error| {
        ErrorEnvelope::invariant(
            ErrorCode::new("vector", "dfrr_binary_vector_build"),
            format!("failed to build BinaryVectors: {error}"),
        )
    })
}
