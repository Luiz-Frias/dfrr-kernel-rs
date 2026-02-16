//! Typed DFRR errors.

use crate::types::{NodeId, NodeIdError};
use semantic_code_vector::quantization::QuantizationError;
use std::io;
use std::path::PathBuf;
use thiserror::Error;

/// Typed configuration errors for DFRR defaults and validation.
#[derive(Debug, Clone, Error, PartialEq, Eq)]
pub enum DfrrConfigError {
    /// Configuration field was below the required minimum.
    #[error("invalid config for {field}: expected >= {min}, got {found}")]
    BelowMinimum {
        /// Field name.
        field: &'static str,
        /// Minimum allowed value.
        min: u64,
        /// Observed value.
        found: u64,
    },
    /// `ef_construction` must be at least `max_neighbors`.
    #[error(
        "invalid config relation: ef_construction ({ef_construction}) must be >= max_neighbors ({max_neighbors})"
    )]
    EfConstructionTooSmall {
        /// Max neighbors per node.
        max_neighbors: u32,
        /// Construction beam width.
        ef_construction: u32,
    },
}

/// Graph-layer errors for DFRR adjacency and node boundaries.
#[derive(Debug, Error)]
pub enum GraphError {
    /// Node id conversion or range check failed.
    #[error("invalid node id: {0}")]
    NodeId(#[from] NodeIdError),
    /// Graph has no levels configured.
    #[error("graph has no configured levels")]
    NoLevelsConfigured,
    /// Invalid level index for the configured graph.
    #[error("invalid level {level}; max level index is {max_level}")]
    InvalidLevel {
        /// Requested level.
        level: u8,
        /// Maximum valid level index.
        max_level: u8,
    },
    /// Requested node is out of graph bounds.
    #[error("invalid node index {node}; node count is {node_count}")]
    InvalidNodeIndex {
        /// Requested node.
        node: u32,
        /// Total available nodes.
        node_count: u32,
    },
    /// Graph node count overflow converting from `usize`.
    #[error("node count conversion overflow for {value}")]
    NodeCountConversionOverflow {
        /// Value that does not fit in `u32`.
        value: usize,
    },
    /// Slot index conversion overflow.
    #[error("slot conversion overflow for {value}")]
    U32SlotToUsizeOverflow {
        /// Raw slot value.
        value: u32,
    },
    /// Slot index is outside configured capacity.
    #[error("invalid slot {slot}; max slot index is {max_neighbors}")]
    InvalidSlotIndex {
        /// Requested slot.
        slot: u32,
        /// Maximum configured slot count.
        max_neighbors: u32,
    },
    /// Too many neighbors were provided for a single node row.
    #[error(
        "neighbor capacity exceeded while writing node row: requested {requested}, max {max_neighbors}"
    )]
    NeighborSetOverflow {
        /// Number of neighbors requested.
        requested: usize,
        /// Maximum configured neighbors per node.
        max_neighbors: u32,
    },
    /// Row offset arithmetic overflow when mapping flat adjacency.
    #[error("failed to compute adjacency offset for node {node} and slot {slot}")]
    IndexArithmeticOverflow {
        /// Node being accessed.
        node: u32,
        /// Raw slot used in the overflow check.
        slot: usize,
        /// Configured neighbors per node.
        max_neighbors: u32,
    },
    /// Graph layout arithmetic overflow while computing checked offsets.
    #[error(
        "failed to compute graph layout offsets for {context}: node_count={node_count}, level_count={level_count}, max_neighbors={max_neighbors}"
    )]
    LayoutArithmeticOverflow {
        /// Location where arithmetic failed.
        context: &'static str,
        /// Graph node count.
        node_count: u32,
        /// Number of levels.
        level_count: u32,
        /// Neighbors per node.
        max_neighbors: u32,
    },
    /// Safe graph access exceeded the backing payload bounds.
    #[error("graph access out of bounds: offset={offset}, requested={requested}, total={total}")]
    GraphOffsetOutOfBounds {
        /// Byte offset into the mapped payload.
        offset: usize,
        /// Byte length requested at offset.
        requested: usize,
        /// Total bytes in the payload.
        total: usize,
    },
    /// Graph slot count does not match the mapped payload size.
    #[error("graph slot count mismatch: expected {expected_slots}, found {found_slots}")]
    SlotCountMismatch {
        /// Expected slot count from validated geometry.
        expected_slots: u64,
        /// Observed payload-derived slot count.
        found_slots: u64,
    },
    /// Graph node count exceeds configured capacity.
    #[error("graph node count {node_count} exceeds configured max_nodes {max_nodes}")]
    MaxNodesExceeded {
        /// Actual node count on disk.
        node_count: u32,
        /// Caller-configured upper bound.
        max_nodes: u32,
    },
    /// u32-to-usize conversion overflow on target platform.
    #[error("u32->usize conversion overflow for value {value}")]
    U32ToUsizeOverflow {
        /// Raw u32 value.
        value: u32,
    },
    /// Graph configuration failed validation.
    #[error("invalid graph configuration: {0}")]
    InvalidConfig(#[from] DfrrConfigError),
}

/// HNSW build-time errors.
#[derive(Debug, Error)]
pub enum BuildError {
    /// Failed to map a node to a configured level.
    #[error(
        "node {node} was assigned level {level} but this build supports only 0..={max_level} levels"
    )]
    NodeLevelOutOfBounds {
        /// Node identifier.
        node: u32,
        /// Assigned level for the node.
        level: u8,
        /// Maximum configured level index.
        max_level: u8,
    },
    /// Build graph shape does not match requested runtime configuration.
    #[error("graph level mismatch for build: expected {expected}, found {found}")]
    LevelCountMismatch {
        /// Expected level count from configuration.
        expected: u8,
        /// Actual level count on `FlatGraph`.
        found: u8,
    },
    /// Build graph shape does not match configuration on a scalar parameter.
    #[error("build graph layout mismatch for {context}: {found} != {expected}")]
    GraphLayoutMismatch {
        /// Field being validated.
        context: &'static str,
        /// Actual graph value.
        found: u32,
        /// Expected config value.
        expected: u32,
    },
    /// Graph and vector counts do not match at build time.
    #[error("vector count {vector_count} does not match graph node count {node_count}")]
    VectorGraphCountMismatch {
        /// Vector count in the input store.
        vector_count: u32,
        /// Current graph node count.
        node_count: u32,
    },
    /// Arithmetic overflow while computing builder working memory sizes.
    #[error("capacity overflow while {context} with value {value}")]
    CapacityOverflow {
        /// Checked operation that failed.
        context: &'static str,
        /// Numeric input triggering the overflow path.
        value: usize,
    },
    /// Graph configuration failed validation.
    #[error("invalid build config: {0}")]
    InvalidConfig(#[from] DfrrConfigError),
    /// Invalid node id conversion or range.
    #[error("invalid node id: {0}")]
    NodeId(#[from] NodeIdError),
    /// Build-time graph boundary error.
    #[error(transparent)]
    Graph(#[from] GraphError),
    /// Build-time vector boundary error.
    #[error(transparent)]
    VectorStore(#[from] VectorStoreError),
}

/// Snapshot I/O and format errors for DFRR persistence.
#[derive(Debug, Error)]
pub enum SnapshotError {
    /// Snapshot runtime/version mismatch.
    #[error("unsupported snapshot version {found}, expected {expected}")]
    VersionMismatch {
        /// Expected version.
        expected: u32,
        /// Observed version.
        found: u32,
    },
    /// Failed to open a file.
    #[error("failed to open snapshot file: {path}")]
    OpenFile {
        /// Path that failed to open.
        path: PathBuf,
        /// Underlying I/O error.
        #[source]
        source: io::Error,
    },
    /// Failed to read file metadata.
    #[error("failed to read snapshot file metadata: {path}")]
    ReadMetadata {
        /// Path whose metadata read failed.
        path: PathBuf,
        /// Underlying I/O error.
        #[source]
        source: io::Error,
    },
    /// Expected length did not match actual length.
    #[error("snapshot size mismatch for {path}: expected {expected} bytes, found {found} bytes")]
    SizeMismatch {
        /// Path whose size mismatched.
        path: PathBuf,
        /// Expected byte length.
        expected: u64,
        /// Actual byte length.
        found: u64,
    },
    /// Failed to create read-only memory map.
    #[error("failed to map snapshot file into memory: {path}")]
    MapFile {
        /// Path that failed to map.
        path: PathBuf,
        /// Underlying I/O error.
        #[source]
        source: io::Error,
    },
    /// Snapshot manifest cannot be parsed.
    #[error("invalid snapshot manifest at {path}: {source}")]
    InvalidManifest {
        /// Manifest path that failed parsing.
        path: PathBuf,
        /// Parse error text.
        #[source]
        source: serde_json::Error,
    },
    /// Snapshot manifest contains invalid geometry fields.
    #[error("invalid snapshot manifest layout: {reason}")]
    InvalidManifestLayout {
        /// Detail for invalid layout.
        reason: String,
    },
    /// Unexpected file format for snapshot payloads.
    #[error("invalid snapshot file format at {path}: {reason}")]
    InvalidFileFormat {
        /// Path with bad format.
        path: PathBuf,
        /// Explanation.
        reason: String,
    },
    /// Failed to create snapshot file.
    #[error("failed to create snapshot file: {path}")]
    CreateFile {
        /// Path that could not be created.
        path: PathBuf,
        /// Underlying I/O error.
        #[source]
        source: io::Error,
    },
    /// Failed to write snapshot file bytes.
    #[error("failed to write snapshot file: {path}")]
    WriteFile {
        /// Path that could not be written.
        path: PathBuf,
        /// Underlying I/O error.
        #[source]
        source: io::Error,
    },
    /// Snapshot payload had inconsistent node layout.
    #[error("inconsistent snapshot layout: {message}")]
    InconsistentLayout {
        /// Explanation.
        message: String,
    },
    /// Node count conversion overflow in snapshot math.
    #[error("node count overflow while computing snapshot geometry for value {value}")]
    NodeCountOverflow {
        /// Raw node count.
        value: usize,
    },
    /// Offset arithmetic overflow in snapshot geometry.
    #[error(
        "index arithmetic overflow for node_count={node_count}, level_count={level_count}, max_neighbors={max_neighbors}"
    )]
    IndexArithmeticOverflow {
        /// Node count from manifest.
        node_count: u32,
        /// Level count from manifest.
        level_count: u32,
        /// Max neighbors from manifest.
        max_neighbors: u32,
    },
    /// Byte-size overflow in snapshot geometry checks.
    #[error(
        "size overflow for snapshot geometry with node_count={node_count}, level_count={level_count}, max_neighbors={max_neighbors}"
    )]
    SizeOverflow {
        /// Node count from manifest.
        node_count: u32,
        /// Level count from manifest.
        level_count: u32,
        /// Max neighbors from manifest.
        max_neighbors: u32,
    },
    /// Checksum mismatch in payload verification.
    #[error("checksum mismatch for {path}: expected {expected}, found {found}")]
    ChecksumMismatch {
        /// File path.
        path: PathBuf,
        /// Expected checksum.
        expected: u32,
        /// Actual checksum.
        found: u32,
    },
    /// Graph-layer error while snapshotting.
    #[error(transparent)]
    Graph(#[from] GraphError),
    /// Vector store error while snapshotting.
    #[error(transparent)]
    Vectors(#[from] VectorStoreError),
}

/// Search errors for baseline HNSW query path.
#[derive(Debug, Error)]
pub enum SearchError {
    /// Query vector dimension did not match store dimension.
    #[error("query vector dimension mismatch: expected {expected}, found {found}")]
    DimensionMismatch {
        /// Expected dimension from index vectors.
        expected: usize,
        /// Found query dimension.
        found: usize,
    },
    /// Query vector cannot participate in cosine distance.
    #[error("invalid query vector for cosine distance: {reason}")]
    InvalidQueryVector {
        /// Reason for rejection.
        reason: &'static str,
    },
    /// Search beam width was invalid.
    #[error("invalid ef_search value: {value}")]
    InvalidEfSearch {
        /// Beam width passed by configuration.
        value: u32,
    },
    /// Search index does not have an enterpoint.
    #[error("search index is missing a graph enterpoint")]
    MissingEnterpoint,
    /// Search policy must request at least one attempt.
    #[error("search attempts must be at least 1, found {value}")]
    InvalidSearchAttempts {
        /// Policy attempts value.
        value: u8,
    },
    /// Optional deleted node bitmap did not match index node count.
    #[error("invalid deleted bitmap length: expected {expected}, found {found}")]
    InvalidDeletedBitmapLength {
        /// Expected number of nodes.
        expected: usize,
        /// Actual bitmap length.
        found: usize,
    },
    /// Graph layout is internally inconsistent for level-level traversal.
    #[error("graph level {level} has {found} nodes, expected {expected}")]
    InconsistentGraphLevels {
        /// Level index.
        level: u8,
        /// Actual node count in this level.
        found: u32,
        /// Expected node count.
        expected: u32,
    },
    /// Search graph and vector stores hold different row counts.
    #[error("graph node count mismatch: graph has {graph_nodes}, vectors have {vector_nodes}")]
    GraphVectorCountMismatch {
        /// Graph node count.
        graph_nodes: u32,
        /// Vector node count.
        vector_nodes: u32,
    },
    /// Overflow in search configuration conversion.
    #[error("search capacity conversion overflow while {context}: {value}")]
    CapacityOverflow {
        /// Conversion context.
        context: &'static str,
        /// Failing value.
        value: usize,
    },
    /// Search path failed while touching graph internals.
    #[error("search graph error: {0}")]
    Graph(#[from] GraphError),
    /// Search path failed while touching vector internals.
    #[error("search vector error: {0}")]
    VectorStore(#[from] VectorStoreError),
}

/// Errors for the per-cluster rank index used by DFRR frontiers.
#[derive(Debug, Clone, Error, PartialEq)]
pub enum RankIndexError {
    /// Cluster id value exceeds the valid range.
    #[error(
        "invalid cluster id: {raw} exceeds max {}",
        crate::dfrr::rank::ClusterId::MAX_RAW
    )]
    InvalidClusterId {
        /// Raw value received.
        raw: u32,
    },
    /// Requested cluster is not present in the index.
    #[error("unknown cluster: {}", cluster_id.as_u32())]
    UnknownCluster {
        /// Cluster that was looked up.
        cluster_id: crate::dfrr::rank::ClusterId,
    },
    /// Cluster exists but has no members.
    #[error("empty cluster: {}", cluster_id.as_u32())]
    EmptyCluster {
        /// Empty cluster.
        cluster_id: crate::dfrr::rank::ClusterId,
    },
    /// Distance value is non-finite (`NaN` or infinity).
    #[error(
        "invalid distance {distance} for node {} in cluster {}",
        node.as_u32(),
        cluster.as_u32()
    )]
    InvalidDistance {
        /// Node involved.
        node: NodeId,
        /// Cluster involved.
        cluster: crate::dfrr::rank::ClusterId,
        /// Non-finite distance.
        distance: f32,
    },
    /// Query-time distance input is non-finite (`NaN` or infinity).
    #[error(
        "invalid query distance {distance} for cluster {}",
        cluster_id.as_u32()
    )]
    InvalidQueryDistance {
        /// Cluster queried.
        cluster_id: crate::dfrr::rank::ClusterId,
        /// Non-finite input distance.
        distance: f32,
    },
}

/// Errors for the bucketed frontier used by DFRR search.
#[derive(Debug, Clone, Error, PartialEq)]
pub enum FrontierError {
    /// Bucket count must be at least 1.
    #[error("invalid bucket count: {count}, must be >= 1")]
    InvalidBucketCount {
        /// Configured bucket count.
        count: usize,
    },
    /// Pull size must be at least 1.
    #[error("invalid pull size: {size}, must be >= 1")]
    InvalidPullSize {
        /// Configured pull size.
        size: usize,
    },
    /// Split threshold must be at least 1.
    #[error("invalid split threshold: {threshold}, must be >= 1")]
    InvalidSplitThreshold {
        /// Configured split threshold.
        threshold: usize,
    },
    /// Rank index error during frontier push.
    #[error("rank index error during frontier operation: {0}")]
    RankIndex(#[from] RankIndexError),
}

/// Errors for the `IndexState` lane architecture.
#[derive(Debug, Clone, Error, PartialEq)]
pub enum IndexStateError {
    /// Promotion failed because completeness is below threshold.
    #[error("promote failed: completeness {completeness:.2} below threshold {threshold:.2}")]
    PromoteFailed {
        /// Current completeness.
        completeness: f32,
        /// Required threshold.
        threshold: f32,
    },
    /// Promotion failed because recall is below threshold.
    #[error("promote failed: recall@{k} = {recall:.2} below threshold {threshold:.2}")]
    RecallBelowThreshold {
        /// Top-k used.
        k: usize,
        /// Measured recall.
        recall: f32,
        /// Required threshold.
        threshold: f32,
    },
    /// Background build encountered an error.
    #[error("background HNSW build error: {reason}")]
    BuildError {
        /// Error description.
        reason: String,
    },
    /// Promotion is currently unavailable.
    /// This variant is returned when `try_promote` is called during an in-flight
    /// build or after promotion has already completed.
    #[error("index promotion is currently in-flight or already completed")]
    QueryDuringTransition,
}

/// Errors for pivot selection.
#[derive(Debug, Error)]
pub enum PivotError {
    /// Query vector dimensionality does not match index dimensionality.
    #[error("query dimension mismatch: expected {expected}, found {found}")]
    InvalidDimension {
        /// Expected vector dimension.
        expected: usize,
        /// Dimension on input query vector.
        found: usize,
    },
    /// Pivot count must be at least 1.
    #[error("invalid pivot count: {count}, must be >= 1")]
    InvalidPivotCount {
        /// Configured pivot count.
        count: usize,
    },
    /// No pivots could be selected from the graph.
    #[error("no pivots available: graph has no enterpoint or nodes")]
    NoPivotsAvailable,
    /// Graph error during pivot selection.
    #[error("graph error during pivot selection: {0}")]
    Graph(#[from] GraphError),
    /// Search error during pivot distance computation.
    #[error("search error during pivot selection: {0}")]
    Search(#[from] SearchError),
    /// Vector store error during pivot selection.
    #[error("vector store error during pivot selection: {0}")]
    VectorStore(#[from] VectorStoreError),
    /// Frontier push error during pivot seeding.
    #[error("frontier error during pivot seeding: {0}")]
    Frontier(#[from] FrontierError),
}

/// Vector storage errors for u8 quantized and f32 vector pathways.
#[derive(Debug, Error)]
pub enum VectorStoreError {
    /// Vector id conversion or bounds check failed.
    #[error("invalid vector id: {0}")]
    NodeId(#[from] NodeIdError),
    /// Requested node index is outside stored vector count.
    #[error("invalid vector index {node}; vector count is {vector_count}")]
    InvalidNodeIndex {
        /// Requested vector.
        node: u32,
        /// Total available vectors.
        vector_count: u32,
    },
    /// Vector count does not fit in `u32` metadata encoding.
    #[error("vector count conversion overflow for {value}")]
    VectorCountConversionOverflow {
        /// Value that does not fit in `u32`.
        value: usize,
    },
    /// Dimension value does not fit in metadata or pointer-safe conversions.
    #[error("dimension conversion overflow for {value}")]
    DimensionConversionOverflow {
        /// Dimension value that cannot be represented.
        value: usize,
    },
    /// Capacity arithmetic overflow when computing contiguous storage.
    #[error("capacity overflow while storing {vectors} vectors of dimension {dimension}")]
    CapacityOverflow {
        /// Number of vectors.
        vectors: usize,
        /// Vector dimension.
        dimension: usize,
    },
    /// Vector length is incompatible with configured dimension.
    #[error("vector length mismatch: expected {expected}, found {found}")]
    VectorLengthMismatch {
        /// Expected dimension.
        expected: usize,
        /// Found vector length.
        found: usize,
    },
    /// Flattened vector slice index arithmetic overflow.
    #[error("failed to compute vector offset for node {node} and dimension {dimension}")]
    IndexArithmeticOverflow {
        /// Node requested.
        node: u32,
        /// Vector dimension.
        dimension: usize,
    },
    /// Underlying quantization error from the shared quantization pipeline.
    #[error("quantization error: {0}")]
    Quantization(#[from] QuantizationError),
    /// Optional memory-mapped constructor is not yet implemented.
    #[error("mmap-backed vector constructor is not yet implemented: {operation}")]
    UnsupportedBackend {
        /// Operation name.
        operation: &'static str,
    },
}
