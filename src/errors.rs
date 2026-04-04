//! Typed DFRR errors.

use crate::types::{NodeId, NodeIdError, SegmentIdError};
use semantic_code_shared::{ErrorClass, ErrorCode, ErrorEnvelope};
use semantic_code_vector::QuantizationError;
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
#[derive(Debug, Clone, Error, PartialEq, Eq)]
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
#[derive(Debug, Clone, Error, PartialEq)]
pub enum BuildError {
    /// Build or reorder was cancelled cooperatively.
    #[error("DFRR build cancelled during {stage}")]
    Cancelled {
        /// Build stage that observed cancellation.
        stage: &'static str,
    },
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
    /// Background build task failed during asynchronous execution.
    #[error("background build task failed: {message}")]
    BuildTaskJoinFailure {
        /// Join/task scheduler details for the failed background build.
        message: String,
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
    /// Snapshot restore was cancelled cooperatively.
    #[error("DFRR snapshot restore cancelled during {stage}")]
    Cancelled {
        /// Restore stage that observed cancellation.
        stage: &'static str,
    },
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
#[derive(Debug, Clone, Error, PartialEq)]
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
    /// Search pivot count cannot be represented in request configuration.
    #[error("invalid pivot count: {count}")]
    InvalidPivotCount {
        /// Requested pivot count from the query configuration.
        count: usize,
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
    /// Search path failed while converting rank frontiers.
    #[error("frontier/ rank conversion error: {0}")]
    Frontier(#[from] FrontierError),
}

/// Errors for pivot selection and seeding.
#[derive(Debug, Error, Clone, PartialEq)]
pub enum PivotError {
    /// Query and stored vectors dimensions differ.
    #[error("query vector has wrong dimension: expected {expected}, found {found}")]
    InvalidDimension {
        /// Expected vector dimension.
        expected: usize,
        /// Observed query dimension.
        found: usize,
    },
    /// Requested pivot count is invalid.
    #[error("pivot count must be positive: {count}")]
    InvalidPivotCount {
        /// Requested count.
        count: usize,
    },
    /// Graph has no reachable enterpoint.
    #[error("no pivots available because graph has no enterpoint")]
    NoPivotsAvailable,
    /// Graph-level pivot failure.
    #[error("pivot graph error: {0}")]
    Graph(#[from] GraphError),
    /// Search-level pivot failure.
    #[error("pivot search error: {0}")]
    Search(#[from] SearchError),
    /// Vector-store failure while computing pivot distances.
    #[error("pivot vector store error: {0}")]
    VectorStore(#[from] VectorStoreError),
    /// Frontier/rank-index failure when seeding.
    #[error("pivot frontier error: {0}")]
    Frontier(#[from] FrontierError),
}

/// Errors produced by vector store access and conversion.
#[derive(Debug, Error, Clone, PartialEq)]
pub enum VectorStoreError {
    /// Node id conversion or range conversion failed.
    #[error("invalid node id: {0}")]
    NodeId(#[from] NodeIdError),
    /// Segment id conversion or range conversion failed.
    #[error("invalid segment id: {0}")]
    SegmentId(#[from] SegmentIdError),
    /// Node index is outside the vector store range.
    #[error("invalid node index {node}; vector_count {vector_count}")]
    InvalidNodeIndex {
        /// Invalid node.
        node: u32,
        /// Available vector count.
        vector_count: u32,
    },
    /// Vector count conversion overflow.
    #[error("vector count conversion overflow for {value}")]
    VectorCountConversionOverflow {
        /// Raw count value.
        value: usize,
    },
    /// Vector dimension conversion overflow.
    #[error("vector dimension conversion overflow for {value}")]
    DimensionConversionOverflow {
        /// Raw dimension value.
        value: usize,
    },
    /// Capacity check overflow for vector allocation.
    #[error("vector capacity overflow for vectors={vectors}, dimension={dimension}")]
    CapacityOverflow {
        /// Number of vectors involved.
        vectors: usize,
        /// Vector dimension.
        dimension: usize,
    },
    /// Vector length mismatched expected storage shape.
    #[error("vector length mismatch: expected {expected}, found {found}")]
    VectorLengthMismatch {
        /// Expected length.
        expected: usize,
        /// Observed length.
        found: usize,
    },
    /// Offset/index arithmetic overflow while reading/writing vectors.
    #[error("index arithmetic overflow for node={node}, dimension={dimension}")]
    IndexArithmeticOverflow {
        /// Node involved.
        node: u32,
        /// Vector dimension involved.
        dimension: usize,
    },
    /// Segment count conversion overflow.
    #[error("segment count conversion overflow for {value}")]
    SegmentCountConversionOverflow {
        /// Raw count value.
        value: usize,
    },
    /// Segment-address table length does not match the logical node count.
    #[error("segment address count mismatch: expected {expected}, found {found}")]
    SegmentAddressCountMismatch {
        /// Expected address count.
        expected: usize,
        /// Observed address count.
        found: usize,
    },
    /// A node points outside the declared segment row range.
    #[error(
        "segment address out of bounds for node={node}, segment_id={segment_id}, row_offset={row_offset}, segment_rows={segment_rows}"
    )]
    SegmentAddressOutOfBounds {
        /// Logical node id.
        node: u32,
        /// Segment id referenced by the node.
        segment_id: u32,
        /// Row offset inside the segment.
        row_offset: u32,
        /// Total row count declared for the segment.
        segment_rows: u32,
    },
    /// Segment metadata violates the declared storage geometry.
    #[error("invalid segment layout for segment_id={segment_id}: {reason}")]
    InvalidSegmentLayout {
        /// Segment id.
        segment_id: u32,
        /// Human-readable reason.
        reason: &'static str,
    },
    /// Quantization backend error.
    #[error("vector quantization failed: {0}")]
    Quantization(#[from] QuantizationError),
    /// Backend or operation is not supported.
    #[error("vector store backend does not support operation: {operation}")]
    UnsupportedBackend {
        /// Operation that is not supported.
        operation: &'static str,
    },
    /// Mmap payload does not satisfy alignment or length requirements for f32 reinterpretation.
    #[error("mmap alignment error: {kind} (got={got}, required={required})")]
    MmapAlignment {
        /// Short description of the alignment violation kind.
        kind: &'static str,
        /// Observed numeric value (byte length, address, or 0 when not applicable).
        got: usize,
        /// Required alignment or size constraint (0 when not applicable).
        required: usize,
    },
    /// Attempted mutation on a read-only memory-mapped vector store.
    #[error("vector store backend is read-only (mmap): {operation}")]
    ReadOnlyBackend {
        /// Operation that requires mutation.
        operation: &'static str,
    },
}

/// Errors for clustering operations during DFRR state initialization.
#[derive(Debug, Clone, Error, PartialEq)]
pub enum ClusteringError {
    /// Clustering/rank-index build was cancelled cooperatively.
    #[error("DFRR clustering cancelled during {stage}")]
    Cancelled {
        /// Clustering stage that observed cancellation.
        stage: &'static str,
    },
    /// Cannot cluster an empty vector store.
    #[error("cannot cluster: vector store is empty")]
    EmptyVectorStore,
    /// Cluster count must be at least 1.
    #[error("invalid cluster count: {count}, must be >= 1")]
    InvalidClusterCount {
        /// Requested cluster count.
        count: usize,
    },
    /// Centroid dimension does not match vector dimension.
    #[error(
        "centroid dimension mismatch: centroid has {centroid_dim} dimensions, vectors have {vector_dim}"
    )]
    DimensionMismatch {
        /// Centroid vector dimension.
        centroid_dim: usize,
        /// Vector store dimension.
        vector_dim: usize,
    },
    /// Underlying vector store error.
    #[error(transparent)]
    VectorStore(#[from] VectorStoreError),
    /// Rank index construction error.
    #[error(transparent)]
    RankIndex(#[from] RankIndexError),
    /// Node id conversion error.
    #[error(transparent)]
    NodeId(#[from] NodeIdError),
}

/// Errors for the per-cluster rank index used by DFRR frontiers.
#[derive(Debug, Clone, Error, PartialEq)]
pub enum RankIndexError {
    /// Rank-index build was cancelled cooperatively.
    #[error("DFRR rank-index build cancelled during {stage}")]
    Cancelled {
        /// Rank-index stage that observed cancellation.
        stage: &'static str,
    },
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
    /// Query vector dimensionality does not match rank-aware centroid routing.
    #[error("invalid query dimension for centroid routing: expected {expected}, found {found}")]
    InvalidQueryDimension {
        /// Expected query dimension from configured centroids.
        expected: usize,
        /// Observed query dimension.
        found: usize,
    },
    /// Query centroid has an unexpected dimensionality.
    #[error(
        "invalid centroid dimension for cluster {}: expected {expected}, found {found}",
        cluster_id.as_u32()
    )]
    InvalidCentroidDimension {
        /// Centroid cluster.
        cluster_id: crate::dfrr::rank::ClusterId,
        /// Expected centroid dimension.
        expected: usize,
        /// Provided centroid dimension.
        found: usize,
    },
    /// No centroid routing data is configured.
    #[error("missing centroids for query-aware rank routing")]
    MissingCentroids,
    /// Centroid contains a non-finite value.
    #[error(
        "invalid centroid value {value} for cluster {}",
        cluster_id.as_u32()
    )]
    InvalidCentroidValue {
        /// Centroid cluster.
        cluster_id: crate::dfrr::rank::ClusterId,
        /// Non-finite value observed.
        value: f32,
    },
    /// Centroid distance could not be computed.
    #[error(
        "invalid centroid distance {distance} for cluster {}",
        cluster_id.as_u32()
    )]
    InvalidCentroidDistance {
        /// Centroid cluster.
        cluster_id: crate::dfrr::rank::ClusterId,
        /// Invalid distance estimate.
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
    /// Promotion recall validation could not be completed for sampled queries.
    #[error(
        "promotion recall validation failed: {requested_samples} requested, {valid_samples} valid, {failed_samples} failed: {reason}"
    )]
    RecallValidationFailed {
        /// Number of samples requested.
        requested_samples: usize,
        /// Number of successful flat/HNSW comparisons.
        valid_samples: u32,
        /// Number of failed sampled comparisons.
        failed_samples: u32,
        /// Failure summary for user action.
        reason: String,
    },
    /// Background build encountered an error.
    #[error("background HNSW build error: {reason}")]
    BuildError {
        /// Error description.
        reason: String,
        /// Build-phase root cause, if available.
        #[source]
        source: Option<BuildError>,
    },
    /// Search execution failed during staging or transition.
    #[error("search failed: {0}")]
    Search(#[from] SearchError),
    /// Promotion request rejected because a real in-flight transition is active
    /// or promotion has already completed.
    #[error("index promotion is currently in-flight or already completed")]
    QueryDuringTransition,
    /// Shadow PQ initialization failed (codebook training or encoding).
    #[error("shadow PQ initialization failed: {reason}")]
    ShadowPQInit {
        /// Failure description.
        reason: String,
    },
}

impl GraphError {
    fn error_code(&self) -> ErrorCode {
        match self {
            Self::NodeId(_) => ErrorCode::new("dfrr", "graph_node_id_invalid"),
            Self::NoLevelsConfigured => ErrorCode::new("dfrr", "graph_no_levels_configured"),
            Self::InvalidLevel { .. } => ErrorCode::new("dfrr", "graph_invalid_level"),
            Self::InvalidNodeIndex { .. } => ErrorCode::new("dfrr", "graph_invalid_node_index"),
            Self::NodeCountConversionOverflow { .. } => {
                ErrorCode::new("dfrr", "graph_node_count_overflow")
            },
            Self::U32SlotToUsizeOverflow { .. } => ErrorCode::new("dfrr", "graph_slot_overflow"),
            Self::InvalidSlotIndex { .. } => ErrorCode::new("dfrr", "graph_invalid_slot_index"),
            Self::NeighborSetOverflow { .. } => {
                ErrorCode::new("dfrr", "graph_neighbor_set_overflow")
            },
            Self::IndexArithmeticOverflow { .. } => {
                ErrorCode::new("dfrr", "graph_index_arithmetic_overflow")
            },
            Self::LayoutArithmeticOverflow { .. } => {
                ErrorCode::new("dfrr", "graph_layout_overflow")
            },
            Self::GraphOffsetOutOfBounds { .. } => {
                ErrorCode::new("dfrr", "graph_offset_out_of_bounds")
            },
            Self::SlotCountMismatch { .. } => ErrorCode::new("dfrr", "graph_slot_count_mismatch"),
            Self::MaxNodesExceeded { .. } => ErrorCode::new("dfrr", "graph_max_nodes_exceeded"),
            Self::U32ToUsizeOverflow { .. } => {
                ErrorCode::new("dfrr", "graph_u32_to_usize_overflow")
            },
            Self::InvalidConfig(_) => ErrorCode::new("dfrr", "graph_config_invalid"),
        }
    }
}

impl From<GraphError> for ErrorEnvelope {
    fn from(error: GraphError) -> Self {
        let mut envelope = Self::unexpected(
            error.error_code(),
            error.to_string(),
            ErrorClass::NonRetriable,
        );
        match error {
            GraphError::NodeId(error) => {
                envelope = envelope.with_metadata("node_id_error", error.to_string());
            },
            GraphError::InvalidLevel {
                level, max_level, ..
            } => {
                envelope = envelope
                    .with_metadata("level", level.to_string())
                    .with_metadata("max_level", max_level.to_string());
            },
            GraphError::NoLevelsConfigured => {},
            GraphError::InvalidNodeIndex { node, node_count } => {
                envelope = envelope
                    .with_metadata("node", node.to_string())
                    .with_metadata("node_count", node_count.to_string());
            },
            GraphError::NodeCountConversionOverflow { value } => {
                envelope = envelope.with_metadata("value", value.to_string());
            },
            GraphError::U32SlotToUsizeOverflow { value } => {
                envelope = envelope.with_metadata("slot", value.to_string());
            },
            GraphError::InvalidSlotIndex {
                slot,
                max_neighbors,
            } => {
                envelope = envelope
                    .with_metadata("slot", slot.to_string())
                    .with_metadata("max_neighbors", max_neighbors.to_string());
            },
            GraphError::NeighborSetOverflow {
                requested,
                max_neighbors,
            } => {
                envelope = envelope
                    .with_metadata("requested", requested.to_string())
                    .with_metadata("max_neighbors", max_neighbors.to_string());
            },
            GraphError::IndexArithmeticOverflow {
                node,
                slot,
                max_neighbors,
            } => {
                envelope = envelope
                    .with_metadata("node", node.to_string())
                    .with_metadata("slot", slot.to_string())
                    .with_metadata("max_neighbors", max_neighbors.to_string());
            },
            GraphError::LayoutArithmeticOverflow {
                context,
                node_count,
                level_count,
                max_neighbors,
            } => {
                envelope = envelope
                    .with_metadata("context", context.to_string())
                    .with_metadata("node_count", node_count.to_string())
                    .with_metadata("level_count", level_count.to_string())
                    .with_metadata("max_neighbors", max_neighbors.to_string());
            },
            GraphError::GraphOffsetOutOfBounds {
                offset,
                requested,
                total,
            } => {
                envelope = envelope
                    .with_metadata("offset", offset.to_string())
                    .with_metadata("requested", requested.to_string())
                    .with_metadata("total", total.to_string());
            },
            GraphError::SlotCountMismatch {
                expected_slots,
                found_slots,
            } => {
                envelope = envelope
                    .with_metadata("expected_slots", expected_slots.to_string())
                    .with_metadata("found_slots", found_slots.to_string());
            },
            GraphError::MaxNodesExceeded {
                node_count,
                max_nodes,
            } => {
                envelope = envelope
                    .with_metadata("node_count", node_count.to_string())
                    .with_metadata("max_nodes", max_nodes.to_string());
            },
            GraphError::U32ToUsizeOverflow { value } => {
                envelope = envelope.with_metadata("value", value.to_string());
            },
            GraphError::InvalidConfig(inner) => {
                envelope = envelope.with_metadata("dfrr_config_error", inner.to_string());
            },
        }
        envelope
    }
}

impl BuildError {
    #[expect(dead_code, reason = "kept for future stable envelope mapping helpers")]
    fn error_code(&self) -> ErrorCode {
        match self {
            Self::Cancelled { .. } => ErrorCode::new("dfrr", "build_cancelled"),
            Self::NodeLevelOutOfBounds { .. } => {
                ErrorCode::new("dfrr", "build_node_level_out_of_bounds")
            },
            Self::LevelCountMismatch { .. } => ErrorCode::new("dfrr", "build_level_count_mismatch"),
            Self::GraphLayoutMismatch { .. } => {
                ErrorCode::new("dfrr", "build_graph_layout_mismatch")
            },
            Self::VectorGraphCountMismatch { .. } => {
                ErrorCode::new("dfrr", "build_vector_graph_count_mismatch")
            },
            Self::BuildTaskJoinFailure { .. } => ErrorCode::new("dfrr", "build_task_join_failure"),
            Self::CapacityOverflow { .. } => ErrorCode::new("dfrr", "build_capacity_overflow"),
            Self::InvalidConfig(_) => ErrorCode::new("dfrr", "build_config_invalid"),
            Self::NodeId(_) => ErrorCode::new("dfrr", "build_node_id_invalid"),
            Self::Graph(_) => ErrorCode::new("dfrr", "build_graph_error"),
            Self::VectorStore(_) => ErrorCode::new("dfrr", "build_vector_store_error"),
        }
    }
}

impl From<BuildError> for ErrorEnvelope {
    fn from(error: BuildError) -> Self {
        match error {
            BuildError::Cancelled { stage } => {
                Self::cancelled(format!("DFRR build cancelled during {stage}"))
                    .with_metadata("stage", stage)
            },
            BuildError::NodeLevelOutOfBounds {
                node,
                level,
                max_level,
            } => {
                let mut envelope = Self::unexpected(
                    ErrorCode::new("dfrr", "build_node_level_out_of_bounds"),
                    BuildError::NodeLevelOutOfBounds {
                        node,
                        level,
                        max_level,
                    }
                    .to_string(),
                    ErrorClass::NonRetriable,
                );
                envelope = envelope
                    .with_metadata("node", node.to_string())
                    .with_metadata("level", level.to_string())
                    .with_metadata("max_level", max_level.to_string());
                envelope
            },
            BuildError::LevelCountMismatch { expected, found } => Self::unexpected(
                ErrorCode::new("dfrr", "build_level_count_mismatch"),
                BuildError::LevelCountMismatch { expected, found }.to_string(),
                ErrorClass::NonRetriable,
            )
            .with_metadata("expected", expected.to_string())
            .with_metadata("found", found.to_string()),
            BuildError::GraphLayoutMismatch {
                context,
                found,
                expected,
            } => Self::unexpected(
                ErrorCode::new("dfrr", "build_graph_layout_mismatch"),
                BuildError::GraphLayoutMismatch {
                    context,
                    found,
                    expected,
                }
                .to_string(),
                ErrorClass::NonRetriable,
            )
            .with_metadata("context", context.to_string())
            .with_metadata("found", found.to_string())
            .with_metadata("expected", expected.to_string()),
            BuildError::VectorGraphCountMismatch {
                vector_count,
                node_count,
            } => Self::unexpected(
                ErrorCode::new("dfrr", "build_vector_graph_count_mismatch"),
                BuildError::VectorGraphCountMismatch {
                    vector_count,
                    node_count,
                }
                .to_string(),
                ErrorClass::NonRetriable,
            )
            .with_metadata("vector_count", vector_count.to_string())
            .with_metadata("node_count", node_count.to_string()),
            BuildError::BuildTaskJoinFailure { message } => Self::unexpected(
                ErrorCode::new("dfrr", "build_task_join_failure"),
                BuildError::BuildTaskJoinFailure {
                    message: message.clone(),
                }
                .to_string(),
                ErrorClass::NonRetriable,
            )
            .with_metadata("message", message),
            BuildError::CapacityOverflow { context, value } => Self::unexpected(
                ErrorCode::new("dfrr", "build_capacity_overflow"),
                BuildError::CapacityOverflow { context, value }.to_string(),
                ErrorClass::NonRetriable,
            )
            .with_metadata("context", context.to_string())
            .with_metadata("value", value.to_string()),
            BuildError::InvalidConfig(inner) => Self::unexpected(
                ErrorCode::new("dfrr", "build_config_invalid"),
                BuildError::InvalidConfig(inner.clone()).to_string(),
                ErrorClass::NonRetriable,
            )
            .with_metadata("dfrr_config_error", inner.to_string()),
            BuildError::NodeId(inner) => Self::unexpected(
                ErrorCode::new("dfrr", "build_node_id_invalid"),
                BuildError::NodeId(inner.clone()).to_string(),
                ErrorClass::NonRetriable,
            )
            .with_metadata("node_id_error", inner.to_string()),
            BuildError::Graph(inner) => Self::from(inner),
            BuildError::VectorStore(inner) => Self::from(inner),
        }
    }
}

impl FrontierError {
    fn error_code(&self) -> ErrorCode {
        match self {
            Self::InvalidBucketCount { .. } => {
                ErrorCode::new("dfrr", "frontier_invalid_bucket_count")
            },
            Self::InvalidPullSize { .. } => ErrorCode::new("dfrr", "frontier_invalid_pull_size"),
            Self::InvalidSplitThreshold { .. } => {
                ErrorCode::new("dfrr", "frontier_invalid_split_threshold")
            },
            Self::RankIndex(_) => ErrorCode::new("dfrr", "frontier_rank_index_error"),
        }
    }
}

impl From<FrontierError> for ErrorEnvelope {
    fn from(error: FrontierError) -> Self {
        let mut envelope = Self::unexpected(
            error.error_code(),
            error.to_string(),
            ErrorClass::NonRetriable,
        );
        match error {
            FrontierError::InvalidBucketCount { count } => {
                envelope = envelope.with_metadata("bucket_count", count.to_string());
            },
            FrontierError::InvalidPullSize { size } => {
                envelope = envelope.with_metadata("pull_size", size.to_string());
            },
            FrontierError::InvalidSplitThreshold { threshold } => {
                envelope = envelope.with_metadata("split_threshold", threshold.to_string());
            },
            FrontierError::RankIndex(inner) => {
                envelope = Self::from(inner);
            },
        }
        envelope
    }
}

impl RankIndexError {
    fn error_code(&self) -> ErrorCode {
        match self {
            Self::Cancelled { .. } => ErrorCode::new("dfrr", "rank_index_cancelled"),
            Self::InvalidClusterId { .. } => {
                ErrorCode::new("dfrr", "rank_index_invalid_cluster_id")
            },
            Self::UnknownCluster { .. } => ErrorCode::new("dfrr", "rank_index_unknown_cluster"),
            Self::EmptyCluster { .. } => ErrorCode::new("dfrr", "rank_index_empty_cluster"),
            Self::InvalidDistance { .. } => ErrorCode::new("dfrr", "rank_index_invalid_distance"),
            Self::InvalidQueryDistance { .. } => {
                ErrorCode::new("dfrr", "rank_index_invalid_query_distance")
            },
            Self::InvalidQueryDimension { .. } => {
                ErrorCode::new("dfrr", "rank_index_invalid_query_dimension")
            },
            Self::InvalidCentroidDimension { .. } => {
                ErrorCode::new("dfrr", "rank_index_invalid_centroid_dimension")
            },
            Self::MissingCentroids => ErrorCode::new("dfrr", "rank_index_missing_centroids"),
            Self::InvalidCentroidValue { .. } => {
                ErrorCode::new("dfrr", "rank_index_invalid_centroid_value")
            },
            Self::InvalidCentroidDistance { .. } => {
                ErrorCode::new("dfrr", "rank_index_invalid_centroid_distance")
            },
        }
    }
}

impl From<RankIndexError> for ErrorEnvelope {
    fn from(error: RankIndexError) -> Self {
        if let RankIndexError::Cancelled { stage } = error {
            return Self::cancelled(format!("DFRR rank-index build cancelled during {stage}"))
                .with_metadata("stage", stage);
        }

        let mut envelope = Self::unexpected(
            error.error_code(),
            error.to_string(),
            ErrorClass::NonRetriable,
        );
        match error {
            RankIndexError::Cancelled { .. } => unreachable!(
                "cancelled rank-index errors return early before envelope metadata mapping"
            ),
            RankIndexError::InvalidClusterId { raw } => {
                envelope = envelope.with_metadata("cluster_id", raw.to_string());
            },
            RankIndexError::UnknownCluster { cluster_id }
            | RankIndexError::EmptyCluster { cluster_id } => {
                envelope = envelope.with_metadata("cluster_id", cluster_id.as_u32().to_string());
            },
            RankIndexError::InvalidDistance {
                node,
                cluster,
                distance,
            } => {
                envelope = envelope
                    .with_metadata("node", node.as_u32().to_string())
                    .with_metadata("cluster_id", cluster.as_u32().to_string())
                    .with_metadata("distance", distance.to_string());
            },
            RankIndexError::InvalidQueryDistance {
                cluster_id,
                distance,
            }
            | RankIndexError::InvalidCentroidDistance {
                cluster_id,
                distance,
            } => {
                envelope = envelope
                    .with_metadata("cluster_id", cluster_id.as_u32().to_string())
                    .with_metadata("distance", distance.to_string());
            },
            RankIndexError::InvalidQueryDimension { expected, found } => {
                envelope = envelope
                    .with_metadata("expected_dimension", expected.to_string())
                    .with_metadata("found_dimension", found.to_string());
            },
            RankIndexError::InvalidCentroidDimension {
                cluster_id,
                expected,
                found,
            } => {
                envelope = envelope
                    .with_metadata("cluster_id", cluster_id.as_u32().to_string())
                    .with_metadata("expected_dimension", expected.to_string())
                    .with_metadata("found_dimension", found.to_string());
            },
            RankIndexError::MissingCentroids => {},
            RankIndexError::InvalidCentroidValue { cluster_id, value } => {
                envelope = envelope
                    .with_metadata("cluster_id", cluster_id.as_u32().to_string())
                    .with_metadata("centroid_value", value.to_string());
            },
        }
        envelope
    }
}

impl ClusteringError {
    #[expect(dead_code, reason = "kept for future stable envelope mapping helpers")]
    fn error_code(&self) -> ErrorCode {
        match self {
            Self::Cancelled { .. } => ErrorCode::new("dfrr", "clustering_cancelled"),
            Self::EmptyVectorStore => ErrorCode::new("dfrr", "clustering_empty_vector_store"),
            Self::InvalidClusterCount { .. } => {
                ErrorCode::new("dfrr", "clustering_invalid_cluster_count")
            },
            Self::DimensionMismatch { .. } => {
                ErrorCode::new("dfrr", "clustering_dimension_mismatch")
            },
            Self::VectorStore(_) => ErrorCode::new("dfrr", "clustering_vector_store_error"),
            Self::RankIndex(_) => ErrorCode::new("dfrr", "clustering_rank_index_error"),
            Self::NodeId(_) => ErrorCode::new("dfrr", "clustering_node_id_error"),
        }
    }
}

impl From<ClusteringError> for ErrorEnvelope {
    fn from(error: ClusteringError) -> Self {
        match error {
            ClusteringError::Cancelled { stage } => {
                Self::cancelled(format!("DFRR clustering cancelled during {stage}"))
                    .with_metadata("stage", stage)
            },
            ClusteringError::EmptyVectorStore => Self::invariant(
                ErrorCode::new("dfrr", "clustering_empty_vector_store"),
                ClusteringError::EmptyVectorStore.to_string(),
            ),
            ClusteringError::InvalidClusterCount { count } => Self::expected(
                ErrorCode::new("dfrr", "clustering_invalid_cluster_count"),
                ClusteringError::InvalidClusterCount { count }.to_string(),
            )
            .with_metadata("cluster_count", count.to_string()),
            ClusteringError::DimensionMismatch {
                centroid_dim,
                vector_dim,
            } => Self::invariant(
                ErrorCode::new("dfrr", "clustering_dimension_mismatch"),
                ClusteringError::DimensionMismatch {
                    centroid_dim,
                    vector_dim,
                }
                .to_string(),
            )
            .with_metadata("centroid_dim", centroid_dim.to_string())
            .with_metadata("vector_dim", vector_dim.to_string()),
            ClusteringError::VectorStore(inner) => Self::from(inner),
            ClusteringError::RankIndex(inner) => Self::from(inner),
            ClusteringError::NodeId(inner) => {
                let mut envelope = Self::invariant(
                    ErrorCode::new("dfrr", "clustering_node_id_error"),
                    inner.to_string(),
                );
                envelope = envelope.with_metadata("node_id_error", inner.to_string());
                envelope
            },
        }
    }
}

impl SearchError {}

impl From<SearchError> for ErrorEnvelope {
    fn from(error: SearchError) -> Self {
        match error {
            SearchError::DimensionMismatch { expected, found } => Self::expected(
                ErrorCode::new("dfrr", "search_dimension_mismatch"),
                error.to_string(),
            )
            .with_metadata("expected", expected.to_string())
            .with_metadata("found", found.to_string()),
            SearchError::InvalidEfSearch { value } => Self::expected(
                ErrorCode::new("dfrr", "search_invalid_ef_search"),
                error.to_string(),
            )
            .with_metadata("value", value.to_string()),
            SearchError::InvalidPivotCount { count } => Self::expected(
                ErrorCode::new("dfrr", "search_invalid_pivot_count"),
                error.to_string(),
            )
            .with_metadata("count", count.to_string()),
            SearchError::InvalidQueryVector { reason } => Self::expected(
                ErrorCode::new("dfrr", "search_invalid_query_vector"),
                reason.to_string(),
            ),
            SearchError::InvalidDeletedBitmapLength { expected, found } => Self::expected(
                ErrorCode::new("dfrr", "search_invalid_deleted_bitmap"),
                error.to_string(),
            )
            .with_metadata("expected", expected.to_string())
            .with_metadata("found", found.to_string()),
            SearchError::MissingEnterpoint => Self::expected(
                ErrorCode::new("dfrr", "search_missing_enterpoint"),
                error.to_string(),
            ),
            SearchError::InvalidSearchAttempts { value } => Self::expected(
                ErrorCode::new("dfrr", "search_invalid_attempts"),
                error.to_string(),
            )
            .with_metadata("attempts", value.to_string()),
            SearchError::InconsistentGraphLevels {
                level,
                expected,
                found,
            } => Self::expected(
                ErrorCode::new("dfrr", "search_inconsistent_graph_levels"),
                error.to_string(),
            )
            .with_metadata("level", level.to_string())
            .with_metadata("expected", expected.to_string())
            .with_metadata("found", found.to_string()),
            SearchError::GraphVectorCountMismatch {
                graph_nodes,
                vector_nodes,
            } => Self::expected(
                ErrorCode::new("dfrr", "search_graph_vector_count_mismatch"),
                error.to_string(),
            )
            .with_metadata("graph_nodes", graph_nodes.to_string())
            .with_metadata("vector_nodes", vector_nodes.to_string()),
            SearchError::CapacityOverflow { context, value } => Self::unexpected(
                ErrorCode::new("dfrr", "search_capacity_overflow"),
                error.to_string(),
                ErrorClass::NonRetriable,
            )
            .with_metadata("context", context.to_string())
            .with_metadata("value", value.to_string()),
            SearchError::Graph(inner) => Self::from(inner),
            SearchError::VectorStore(inner) => Self::from(inner),
            SearchError::Frontier(inner) => Self::from(inner),
        }
    }
}

impl PivotError {}

impl From<PivotError> for ErrorEnvelope {
    fn from(error: PivotError) -> Self {
        match error {
            PivotError::InvalidDimension { expected, found } => Self::expected(
                ErrorCode::new("dfrr", "pivot_invalid_dimension"),
                "pivot validation failed",
            )
            .with_metadata("expected", expected.to_string())
            .with_metadata("found", found.to_string()),
            PivotError::InvalidPivotCount { count } => Self::expected(
                ErrorCode::new("dfrr", "pivot_invalid_count"),
                "pivot validation failed",
            )
            .with_metadata("count", count.to_string()),
            PivotError::NoPivotsAvailable => Self::expected(
                ErrorCode::new("dfrr", "pivot_no_pivots"),
                "pivot validation failed",
            ),
            PivotError::Graph(inner) => Self::from(inner).with_metadata("stage", "pivot"),
            PivotError::Search(inner) => Self::from(inner).with_metadata("stage", "pivot"),
            PivotError::VectorStore(inner) => Self::from(inner).with_metadata("stage", "pivot"),
            PivotError::Frontier(inner) => Self::from(inner).with_metadata("stage", "pivot"),
        }
    }
}

impl VectorStoreError {}

impl From<VectorStoreError> for ErrorEnvelope {
    fn from(error: VectorStoreError) -> Self {
        let mut envelope = match &error {
            VectorStoreError::UnsupportedBackend { operation } => {
                let mut envelope = Self::expected(
                    ErrorCode::new("dfrr", "vector_store_unsupported_backend"),
                    error.to_string(),
                );
                envelope = envelope.with_metadata("operation", (*operation).to_string());
                envelope
            },
            VectorStoreError::Quantization(_) => Self::unexpected(
                ErrorCode::new("dfrr", "vector_store_quantization"),
                error.to_string(),
                ErrorClass::NonRetriable,
            ),
            _ => Self::expected(
                ErrorCode::new("dfrr", "vector_store_error"),
                error.to_string(),
            ),
        };
        match error {
            VectorStoreError::NodeId(inner) => {
                envelope = envelope.with_metadata("node_id_error", inner.to_string());
            },
            VectorStoreError::SegmentId(inner) => {
                envelope = envelope.with_metadata("segment_id_error", inner.to_string());
            },
            VectorStoreError::InvalidNodeIndex { node, vector_count } => {
                envelope = envelope
                    .with_metadata("node", node.to_string())
                    .with_metadata("vector_count", vector_count.to_string());
            },
            VectorStoreError::VectorCountConversionOverflow { value }
            | VectorStoreError::DimensionConversionOverflow { value }
            | VectorStoreError::SegmentCountConversionOverflow { value } => {
                envelope = envelope.with_metadata("value", value.to_string());
            },
            VectorStoreError::CapacityOverflow { vectors, dimension } => {
                envelope = envelope
                    .with_metadata("vectors", vectors.to_string())
                    .with_metadata("dimension", dimension.to_string());
            },
            VectorStoreError::VectorLengthMismatch { expected, found }
            | VectorStoreError::SegmentAddressCountMismatch { expected, found } => {
                envelope = envelope
                    .with_metadata("expected", expected.to_string())
                    .with_metadata("found", found.to_string());
            },
            VectorStoreError::IndexArithmeticOverflow { node, dimension } => {
                envelope = envelope
                    .with_metadata("node", node.to_string())
                    .with_metadata("dimension", dimension.to_string());
            },
            VectorStoreError::SegmentAddressOutOfBounds {
                node,
                segment_id,
                row_offset,
                segment_rows,
            } => {
                envelope = envelope
                    .with_metadata("node", node.to_string())
                    .with_metadata("segment_id", segment_id.to_string())
                    .with_metadata("row_offset", row_offset.to_string())
                    .with_metadata("segment_rows", segment_rows.to_string());
            },
            VectorStoreError::InvalidSegmentLayout { segment_id, reason } => {
                envelope = envelope
                    .with_metadata("segment_id", segment_id.to_string())
                    .with_metadata("reason", (*reason).to_string());
            },
            VectorStoreError::Quantization(inner) => {
                envelope = envelope.with_metadata("quantization_error", inner.to_string());
            },
            VectorStoreError::UnsupportedBackend { operation, .. }
            | VectorStoreError::ReadOnlyBackend { operation } => {
                envelope = envelope.with_metadata("operation", operation.to_string());
            },
            VectorStoreError::MmapAlignment {
                kind,
                got,
                required,
            } => {
                envelope = envelope
                    .with_metadata("kind", (*kind).to_string())
                    .with_metadata("got", got.to_string())
                    .with_metadata("required", required.to_string());
            },
        }
        envelope
    }
}

impl IndexStateError {}

impl From<IndexStateError> for ErrorEnvelope {
    fn from(error: IndexStateError) -> Self {
        match error {
            IndexStateError::PromoteFailed {
                completeness,
                threshold,
            } => Self::expected(
                ErrorCode::new("dfrr", "index_state_promote_failed"),
                "cannot promote index: completeness threshold not met",
            )
            .with_metadata("completeness", completeness.to_string())
            .with_metadata("threshold", threshold.to_string()),
            IndexStateError::RecallBelowThreshold {
                k,
                recall,
                threshold,
            } => Self::expected(
                ErrorCode::new("dfrr", "index_state_recall_below_threshold"),
                "cannot promote index: recall check failed",
            )
            .with_metadata("k", k.to_string())
            .with_metadata("recall", recall.to_string())
            .with_metadata("threshold", threshold.to_string()),
            IndexStateError::RecallValidationFailed {
                requested_samples,
                valid_samples,
                failed_samples,
                reason,
            } => Self::expected(
                ErrorCode::new("dfrr", "index_state_recall_validation_failed"),
                "cannot promote index: recall validation could not be completed",
            )
            .with_metadata("requested_samples", requested_samples.to_string())
            .with_metadata("valid_samples", valid_samples.to_string())
            .with_metadata("failed_samples", failed_samples.to_string())
            .with_metadata("reason", reason),
            IndexStateError::BuildError { reason, source } => match source {
                Some(source) => Self::from(source)
                    .with_metadata("stage", "index_state_build")
                    .with_metadata("reason", reason),
                None => Self::unexpected(
                    ErrorCode::new("dfrr", "index_state_build_error"),
                    reason,
                    ErrorClass::NonRetriable,
                ),
            },
            IndexStateError::Search(inner) => {
                Self::from(inner).with_metadata("stage", "index_state_search")
            },
            IndexStateError::QueryDuringTransition => Self::expected_with_class(
                ErrorCode::new("dfrr", "index_state_query_during_transition"),
                "index promotion is currently in progress",
                ErrorClass::Retriable,
            )
            .with_metadata("action", "retry_after_transition_completes"),
            IndexStateError::ShadowPQInit { reason } => Self::unexpected(
                ErrorCode::new("dfrr", "shadow_pq_init_failed"),
                format!("shadow PQ initialization failed: {reason}"),
                ErrorClass::NonRetriable,
            ),
        }
    }
}

// ---------------------------------------------------------------------------
// PQ errors → ErrorEnvelope
// ---------------------------------------------------------------------------

impl From<crate::pq::error::PQError> for ErrorEnvelope {
    fn from(error: crate::pq::error::PQError) -> Self {
        use crate::pq::error::PQError;

        let code = match &error {
            PQError::DimensionMismatch { .. } => ErrorCode::new("pq", "dimension_mismatch"),
            PQError::ConfigDimensionMismatch { .. } => {
                ErrorCode::new("pq", "config_dimension_mismatch")
            },
            PQError::InsufficientTrainingData { .. } => {
                ErrorCode::new("pq", "insufficient_training_data")
            },
            PQError::InvalidConfig { .. } => ErrorCode::new("pq", "invalid_config"),
            PQError::TrainingFailed { .. } => ErrorCode::new("pq", "training_failed"),
            PQError::InvalidCodebookLayout { .. } => {
                ErrorCode::new("pq", "invalid_codebook_layout")
            },
            PQError::CodebookDimensionMismatch { .. } => {
                ErrorCode::new("pq", "codebook_dimension_mismatch")
            },
            PQError::CodeLengthMismatch { .. } => ErrorCode::new("pq", "code_length_mismatch"),
            PQError::DistanceTableLengthMismatch { .. } => {
                ErrorCode::new("pq", "distance_table_length_mismatch")
            },
            PQError::InvalidCodeValue { .. } => ErrorCode::new("pq", "invalid_code_value"),
            PQError::VectorStoreAccess { .. } => ErrorCode::new("pq", "vector_store_access"),
        };

        Self::unexpected(code, error.to_string(), ErrorClass::NonRetriable)
    }
}
