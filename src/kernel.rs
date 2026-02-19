//! Real DFRR kernel implementation with lazy-initialized state.
//!
//! The kernel builds its internal DFRR structures (`FlatGraph`, `Float32Vectors`,
//! `RankIndex`) from a `VectorIndex` on the first search call, using `OnceLock`
//! for thread-safe, lock-free reads on subsequent queries.

use crate::build::build_graph;
use crate::config::DfrrConfig;
use crate::dfrr::rank::{ClusterAssignment, ClusterId, QueryRankStrategy, RankIndex};
use crate::dfrr::search::{DfrrLoopConfig, dfrr_search_with_strategy};
use crate::graph::FlatGraph;
use crate::types::NodeId;
use crate::vectors::Float32Vectors;
use semantic_code_shared::{ErrorCode, ErrorEnvelope};
use semantic_code_vector::{
    VectorIndex, VectorKernel, VectorKernelKind, VectorMatch, VectorSearchBackend,
};
use std::sync::OnceLock;
use tracing::instrument;

/// Configuration for the DFRR kernel.
#[derive(Debug, Clone, Copy, Default)]
pub struct DfrrKernelConfig {
    /// Loop configuration for the DFRR search.
    pub loop_config: DfrrLoopConfig,
    /// Graph build configuration.
    pub graph_config: DfrrConfig,
}

/// Lazily-initialized DFRR state built from a `VectorIndex`.
struct DfrrReadyState {
    graph: FlatGraph,
    vectors: Float32Vectors,
    rank_index: RankIndex,
    default_cluster: ClusterId,
    /// Maps DFRR `NodeId(i)` → original string ID from `VectorIndex`.
    node_to_id: Vec<Box<str>>,
}

/// Real DFRR kernel that implements `VectorKernel`.
///
/// On the first `search()` call, the kernel lazily builds DFRR structures
/// (graph, vectors, rank index) from the `VectorIndex` data. Subsequent
/// searches reuse the cached state via `OnceLock` (lock-free reads).
pub struct DfrrKernel {
    config: DfrrKernelConfig,
    state: OnceLock<DfrrReadyState>,
}

impl std::fmt::Debug for DfrrKernel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DfrrKernel")
            .field("config", &self.config)
            .field("initialized", &self.state.get().is_some())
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
        }
    }

    /// Create a new DFRR kernel with default configuration.
    #[must_use]
    pub fn with_defaults() -> Self {
        Self::new(DfrrKernelConfig::default())
    }

    /// Ensure the DFRR state is initialized from the given `VectorIndex`.
    fn ensure_ready(&self, index: &VectorIndex) -> Result<&DfrrReadyState, ErrorEnvelope> {
        self.state
            .get_or_try_init(|| build_dfrr_state(index, self.config))
    }
}

impl VectorKernel for DfrrKernel {
    fn kind(&self) -> VectorKernelKind {
        VectorKernelKind::Dfrr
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
    ) -> semantic_code_shared::Result<Vec<VectorMatch>> {
        let state = self.ensure_ready(index)?;
        let span = tracing::Span::current();
        span.record("active_records", state.node_to_id.len());

        let result = dfrr_search_with_strategy(
            &state.graph,
            &state.vectors,
            query,
            limit,
            &state.rank_index,
            QueryRankStrategy::StaticCluster {
                cluster_id: state.default_cluster,
            },
            self.config.loop_config,
        )
        .map_err(|error| {
            ErrorEnvelope::unexpected(
                ErrorCode::new("vector", "dfrr_search"),
                format!("DFRR search failed: {error}"),
                semantic_code_shared::ErrorClass::NonRetriable,
            )
        })?;

        span.record("dfrr.expansions", result.expansions);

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

        Ok(matches)
    }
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
    let node_to_id: Vec<Box<str>> = active.iter().map(|record| record.id.clone()).collect();

    let vectors = Float32Vectors::from_f32(vector_slices.as_slice()).map_err(|error| {
        ErrorEnvelope::invariant(
            ErrorCode::new("vector", "dfrr_vector_build"),
            format!("failed to build Float32Vectors: {error}"),
        )
    })?;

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
    build_graph(&mut graph, &vectors, config.graph_config).map_err(|error| {
        ErrorEnvelope::invariant(
            ErrorCode::new("vector", "dfrr_graph_build"),
            format!("failed to build DFRR graph: {error}"),
        )
    })?;

    // Build rank index — single cluster (cluster 0) for all nodes.
    let default_cluster = ClusterId::new(0).map_err(|error| {
        ErrorEnvelope::invariant(
            ErrorCode::new("vector", "dfrr_rank_build"),
            format!("invalid default cluster id: {error}"),
        )
    })?;

    let assignments: Vec<ClusterAssignment> = (0..active.len())
        .filter_map(|i| {
            let raw = u32::try_from(i).ok()?;
            let node = NodeId::new(raw).ok()?;
            Some(ClusterAssignment {
                node,
                cluster: default_cluster,
                distance: 0.0,
            })
        })
        .collect();

    let rank_index = RankIndex::build(&assignments).map_err(|error| {
        ErrorEnvelope::invariant(
            ErrorCode::new("vector", "dfrr_rank_build"),
            format!("failed to build RankIndex: {error}"),
        )
    })?;

    tracing::info!(
        nodes = node_to_id.len(),
        graph_levels = graph.level_count(),
        "DFRR kernel state initialized"
    );

    Ok(DfrrReadyState {
        graph,
        vectors,
        rank_index,
        default_cluster,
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
    Ok(DfrrReadyState {
        graph,
        vectors: Float32Vectors::from_f32::<Vec<f32>>(&[]).map_err(|error| {
            ErrorEnvelope::invariant(
                ErrorCode::new("vector", "dfrr_vector_build"),
                format!("failed to build empty Float32Vectors: {error}"),
            )
        })?,
        rank_index,
        default_cluster,
        node_to_id: Vec::new(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use semantic_code_vector::{HnswParams, VectorRecord};

    #[test]
    fn dfrr_kernel_reports_correct_kind() {
        let kernel = DfrrKernel::with_defaults();
        assert_eq!(kernel.kind(), VectorKernelKind::Dfrr);
    }

    #[test]
    fn dfrr_kernel_empty_index_returns_empty() -> semantic_code_shared::Result<()> {
        let kernel = DfrrKernel::with_defaults();
        let index = VectorIndex::new(2, HnswParams::default())?;
        let results = kernel.search(&index, &[1.0, 0.0], 5, VectorSearchBackend::F32Hnsw)?;
        assert!(results.is_empty());
        Ok(())
    }

    #[test]
    fn dfrr_kernel_finds_nearest_neighbor() -> semantic_code_shared::Result<()> {
        let kernel = DfrrKernel::with_defaults();
        let mut index = VectorIndex::new(2, HnswParams::default())?;
        index.insert(vec![
            VectorRecord {
                id: "a".into(),
                vector: vec![1.0, 0.0],
            },
            VectorRecord {
                id: "b".into(),
                vector: vec![0.0, 1.0],
            },
            VectorRecord {
                id: "c".into(),
                vector: vec![0.9, 0.1],
            },
            VectorRecord {
                id: "d".into(),
                vector: vec![0.3, 0.7],
            },
        ])?;

        let results = kernel.search(&index, &[0.95, 0.05], 2, VectorSearchBackend::F32Hnsw)?;

        assert!(!results.is_empty(), "DFRR kernel should return results");
        // Node closest to [0.95, 0.05] should be "a" (1.0, 0.0) or "c" (0.9, 0.1).
        let top_id = results[0].id.as_ref();
        assert!(
            top_id == "a" || top_id == "c",
            "expected 'a' or 'c' as top result, got '{top_id}'"
        );
        Ok(())
    }

    #[test]
    fn dfrr_kernel_lazy_init_is_idempotent() -> semantic_code_shared::Result<()> {
        let kernel = DfrrKernel::with_defaults();
        let mut index = VectorIndex::new(2, HnswParams::default())?;
        index.insert(vec![
            VectorRecord {
                id: "x".into(),
                vector: vec![1.0, 0.0],
            },
            VectorRecord {
                id: "y".into(),
                vector: vec![0.0, 1.0],
            },
        ])?;

        let r1 = kernel.search(&index, &[1.0, 0.0], 2, VectorSearchBackend::F32Hnsw)?;
        let r2 = kernel.search(&index, &[1.0, 0.0], 2, VectorSearchBackend::F32Hnsw)?;
        assert_eq!(r1, r2, "repeated searches should produce identical results");
        Ok(())
    }
}
