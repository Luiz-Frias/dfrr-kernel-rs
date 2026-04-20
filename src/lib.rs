// SPDX-License-Identifier: BUSL-1.1
// Copyright (c) 2025-2026 Luiz Frias. All rights reserved.
// Licensed under the Business Source License 1.1.
// See LICENSE in this crate's directory for details.
// Change Date: 2027-08-20 | Change License: Apache-2.0

//! # semantic-code-dfrr-hnsw
//!
//! Experimental DFRR/HNSW kernel scaffolding.
//!
//! This crate intentionally starts with strongly typed primitives and safety
//! boundaries first. Search/build/snapshot algorithms are added in later
//! milestones.

#![feature(const_trait_impl, type_alias_impl_trait)]
#![cfg_attr(feature = "portable_simd", feature(portable_simd))]

/// Safe wrappers over Apple Accelerate BLAS primitives for distance computation.
mod accelerate;
/// HNSW insertion/build helpers.
pub mod build;
mod build_telemetry;
/// Typestate builder primitives re-exported from `semantic_code_shared`.
///
/// Kernel-internal config builders (see [`config`], [`dfrr`], [`pq`]) share the
/// canonical sca typestate alphabet: [`Need`] / [`Have`] mark required fields,
/// [`MaybeField`] carries presence at the type level, and [`Build`] gates
/// construction on all-required-set state. Re-exporting here avoids every
/// builder module needing a long import path.
pub mod builders {
    pub use semantic_code_shared::{Build, Have, MaybeField, Need};
}
/// DFRR kernel configuration types.
pub mod config;
/// Typestate builders for kernel-root configuration types.
pub mod config_builder;
/// DFRR search kernel modules (rank, frontier, pivots, search loop).
pub mod dfrr;
/// Typed errors for graph and snapshot boundaries.
pub mod errors;
/// Graph storage skeleton for flat adjacency data.
pub mod graph;
/// Three-lane index state architecture (staging/building/ready).
pub mod index_state;
/// Real DFRR kernel (`VectorKernel` implementation with explicit warm + restore-only search).
pub mod kernel;
/// Safe read-only mmap wrapper for snapshot loading.
pub mod mmap;
/// Product Quantization shadow instrumentation (Phase 08).
pub mod pq;
/// Reverse Cuthill-McKee graph reordering for cache-friendly traversal.
pub mod reorder;
/// Baseline search API for phase 04.
pub mod search;
/// Snapshot manifest skeleton types.
pub mod snapshot;
/// Core ID and primitive types.
pub mod types;
/// Vector storage and dequantization abstractions.
pub mod vectors;

pub use build::{BuildResult, DEFAULT_LEVEL_SEED, HnswBuilder, build_graph};
pub use config::{
    BalanceConstraint, ClusterCount, ClusteringAlgorithm, ClusteringConfig, DfrrConfig,
    DfrrVectorRuntimePathKind, EfSearch, PQBoundConfig, QueryRankStrategyKind,
};
pub use config_builder::{
    BalanceConstraintBuilder, ClusteringConfigBuilder, DfrrConfigBuilder, DfrrKernelConfigBuilder,
    KernelConfigBuilderError, PQBoundConfigBuilder,
};
pub use dfrr::batch::{
    SegmentBatchPipelineConfig, SegmentBatchPipelineError, SegmentScore, SegmentScoreBatch,
    bounded_batch_channel, score_segment_batches,
};
pub use dfrr::clustering::{
    ClusteredRankResult, assign_to_nearest_centroid, build_clustered_rank_index,
    build_clustered_rank_index_with_resolution, build_stride_centroids,
};
pub use dfrr::cone::{ConeConfig, ConeGate, ConeMask};
pub use dfrr::config_builders::{
    ClusterRankingConfigBuilder, ConeConfigBuilder, ConeConfigBuilderError, FrontierConfigBuilder,
    LandmarkConfigBuilder, PivotConfigBuilder,
};
pub use dfrr::frontier::{
    BucketedFrontier, FrontierConfig, FrontierEntry, FrontierQuality, PullPolicy,
};
pub use dfrr::landmarks::{
    LANDMARKS_FILE_NAME, LandmarkConfig, LandmarkIndex, QueryLandmarkDistances,
    cosine_to_angular_threshold,
};
pub use dfrr::pivots::{PivotConfig, choose_pivots, seed_frontier, select_descent_pivots};
pub use dfrr::rank::{
    ClusterAssignment, ClusterId, QuantileTransportTable, QueryCentroid, QueryRankStrategy,
    RankIndex, TransportResolution, resolve_cluster,
};
pub use dfrr::search::{
    Bq1Threshold, Bq1ThresholdMode, C1_ALLOCATION_TRIGGER_PCT, C1_MATERIALIZATION_TRIGGER_PCT,
    CandidateEvalParallelism, ClusterRankingConfig, ClusterRankingStrategy, DfrrLoopConfig,
    DfrrSearchMetrics, DfrrSearchResult, FrontierRankSurface, LandmarkUsePolicy, MaxIterations,
    PercentileTransportMode, PqScoringMode, c1_borrowing_trigger_passed, dfrr_search,
    dfrr_search_with_strategy,
};
pub use dfrr::search_builder::{DfrrLoopConfigBuilder, DfrrLoopConfigError};
pub use dfrr::ub::{PQBound, PQDistanceTable, UpperBound};
pub use errors::{
    BuildError, ClusteringError, DfrrConfigError, FrontierError, GraphError, IndexStateError,
    PivotError, RankIndexError, SearchError, SnapshotError, VectorStoreError,
};
pub use graph::{FlatGraph, LevelGraph};
pub use index_state::{FlatCosineIndex, IndexState, PromoteConfig};
pub use kernel::{DfrrKernel, DfrrKernelConfig};
pub use mmap::{MmapBytes, MmapGraph};
pub use pq::codebook::PQCodebook;
pub use pq::config::{PQConfig, ShadowPQConfig};
pub use pq::config_builder::{PQConfigBuilder, ShadowPQConfigBuilder};
pub use pq::error::PQError;
pub use pq::report::{PQ_REPORT_FILE_NAME, PQDecision, PQReportPersistError, PQTightnessReport};
pub use pq::shadow::ShadowPQCollector;
pub use reorder::reorder_graph;
pub use search::{
    DfrrSearchConfig, SearchMode, SearchPolicy, SearchPolicyPreset, SearchResult,
    SearchResultWithStats, SearchSignalCode, SearchSignalSeverity, SearchState, SearchTraceMetrics,
    SearchTraceSignal, search, search_with_deleted, search_with_deleted_and_signal,
    search_with_deleted_and_state, search_with_deleted_and_state_and_signal, search_with_signal,
    search_with_stats,
};
pub use snapshot::{
    DFRR_SNAPSHOT_VERSION, GRAPH_FILE_NAME, MANIFEST_FILE_NAME, SnapshotFiles, SnapshotManifest,
    VECTORS_FILE_NAME, write_f32_snapshot, write_quantized_snapshot,
};
pub use types::{NodeId, NodeIdError, SegmentId, SegmentIdError};
pub use vectors::{
    BinaryVectors, Float32SegmentLayout, Float32Vectors, LegacyContiguousVectorStore,
    NodeVectorAddress, QuantizedVectors, SegmentedFloat32Manifest, SegmentedFloatVectors,
    StoredVectorSlice, VectorStore, VectorStoreFormat, VectorStoreMetadata,
    quantize_query_to_binary,
};

/// Returns the `dfrr_hnsw` crate version.
#[must_use]
pub const fn dfrr_hnsw_crate_version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}
