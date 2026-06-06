//! DFRR snapshot manifest and persistence helpers.

use crate::config::{
    DfrrReadyStateConfigFingerprint, DfrrResolvedVectorRuntimePathKind, DfrrVectorRuntimePathKind,
};
use crate::dfrr::rank::{QueryRankStrategy, RankIndex};
use crate::errors::{GraphError, SnapshotError};
use crate::graph::FlatGraph;
use crate::kernel::DfrrReadyState;
use crate::mmap::{MmapBytes, MmapGraph};
use crate::vectors::{BinaryVectors, Float32Vectors, QuantizedVectors, VectorStoreFormat};
use crc32fast::Hasher;
use semantic_code_shared::CancellationToken;
use serde::{Deserialize, Serialize};
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};

/// File name for serialized manifest.
pub const MANIFEST_FILE_NAME: &str = "manifest.json";

/// File name for serialized graph adjacency rows.
pub const GRAPH_FILE_NAME: &str = "graph.bin";

/// File name for serialized vector payload.
pub const VECTORS_FILE_NAME: &str = "vectors.bin";

/// Current experimental DFRR snapshot format version.
pub const DFRR_SNAPSHOT_VERSION: u32 = 1;

/// Snapshot manifest persisted beside `graph.bin` and `vectors.bin`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SnapshotManifest {
    /// Format version for the snapshot schema.
    pub version: u32,
    /// Vector dimensionality used by all stored vectors.
    pub dimension: u32,
    /// Total node count represented by both graph and vectors.
    pub node_count: u32,
    /// Maximum neighbors per node in each level.
    pub max_neighbors: u32,
    /// Number of graph levels.
    pub level_count: u32,
    /// Number of vectors in payload.
    pub vector_count: u32,
    /// Encoding of vector payload.
    pub vector_format: VectorStoreFormat,
    /// Exact size in bytes of `graph.bin`.
    pub graph_bytes: u64,
    /// Exact size in bytes of `vectors.bin`.
    pub vector_bytes: u64,
    /// CRC32 checksum over `graph.bin`.
    pub graph_crc32: u32,
    /// CRC32 checksum over `vectors.bin`.
    pub vector_crc32: u32,
    /// Highest level that actually contains at least one node.
    #[serde(default)]
    pub max_populated_level: Option<u8>,
    /// Per-level entrypoints captured during build (serialized as raw `u32` values).
    #[serde(default)]
    pub level_entrypoints: Option<Vec<Option<u32>>>,
}

impl SnapshotManifest {
    /// Validate manifest invariants before attempting I/O.
    pub fn validate(&self) -> Result<(), SnapshotError> {
        if self.version != DFRR_SNAPSHOT_VERSION {
            return Err(SnapshotError::VersionMismatch {
                expected: DFRR_SNAPSHOT_VERSION,
                found: self.version,
            });
        }

        if self.node_count == 0 {
            return Err(SnapshotError::InvalidManifestLayout {
                reason: "node_count must be greater than zero".to_string(),
            });
        }

        if self.max_neighbors == 0 {
            return Err(SnapshotError::InvalidManifestLayout {
                reason: "max_neighbors must be greater than zero".to_string(),
            });
        }

        if self.level_count == 0 {
            return Err(SnapshotError::InvalidManifestLayout {
                reason: "level_count must be greater than zero".to_string(),
            });
        }

        if self.vector_count == 0 {
            return Err(SnapshotError::InvalidManifestLayout {
                reason: "vector_count must be greater than zero".to_string(),
            });
        }

        if self.dimension == 0 {
            return Err(SnapshotError::InvalidManifestLayout {
                reason: "dimension must be greater than zero".to_string(),
            });
        }

        if self.node_count != self.vector_count {
            return Err(SnapshotError::InvalidManifestLayout {
                reason: "node_count and vector_count must match".to_string(),
            });
        }

        Ok(())
    }
}

/// Resolved snapshot artifact paths.
#[derive(Debug, Clone)]
pub struct SnapshotPaths {
    /// Snapshot root directory.
    pub root: PathBuf,
    /// Path to `manifest.json`.
    pub manifest: PathBuf,
    /// Path to `graph.bin`.
    pub graph: PathBuf,
    /// Path to `vectors.bin`.
    pub vectors: PathBuf,
}

impl SnapshotPaths {
    /// Build concrete paths under a root directory.
    pub fn new(root: impl AsRef<Path>) -> Self {
        let root = root.as_ref().to_path_buf();
        Self {
            manifest: root.join(MANIFEST_FILE_NAME),
            graph: root.join(GRAPH_FILE_NAME),
            vectors: root.join(VECTORS_FILE_NAME),
            root,
        }
    }
}

/// Snapshot artifact payloads mapped from disk.
pub struct SnapshotFiles {
    /// Parsed manifest.
    pub manifest: SnapshotManifest,
    /// Paths used to open this snapshot.
    pub paths: SnapshotPaths,
    /// Mapped graph payload bytes.
    pub graph: MmapBytes,
    /// Mapped vector payload bytes.
    pub vectors: MmapBytes,
}

impl SnapshotFiles {
    /// Open and validate a snapshot directory.
    pub fn open(root: impl AsRef<Path>) -> Result<Self, SnapshotError> {
        let paths = SnapshotPaths::new(root);
        let manifest = read_manifest(&paths.manifest)?;
        manifest.validate()?;

        let graph = MmapBytes::open_readonly(&paths.graph, manifest.graph_bytes)?;
        let vectors = MmapBytes::open_readonly(&paths.vectors, manifest.vector_bytes)?;

        validate_manifest_payload_geometry(&manifest, graph.as_slice(), vectors.as_slice())?;
        validate_graph_crc(&paths.graph, &manifest, graph.as_slice())?;
        validate_vectors_crc(&paths.vectors, &manifest, vectors.as_slice())?;

        Ok(Self {
            manifest,
            paths,
            graph,
            vectors,
        })
    }

    /// Construct a typed graph view over mapped adjacency bytes.
    pub fn graph_view(&self, max_nodes: u32) -> Result<MmapGraph<'_>, GraphError> {
        MmapGraph::new(
            &self.graph,
            self.manifest.node_count,
            self.manifest.level_count,
            self.manifest.max_neighbors,
            max_nodes,
        )
    }

    /// Parse graph payload as little-endian `u32` values.
    pub fn graph_as_u32s(&self) -> Result<Vec<u32>, SnapshotError> {
        decode_graph_u32s(self.graph.as_slice())
    }

    /// Borrow vector payload bytes.
    #[must_use]
    pub fn vector_payload(&self) -> &[u8] {
        self.vectors.as_slice()
    }
}

/// Build graph adjacency payload and checksum from a flat graph.
pub fn write_quantized_snapshot(
    root: impl AsRef<Path>,
    graph: &FlatGraph,
    vectors: &QuantizedVectors,
) -> Result<SnapshotManifest, SnapshotError> {
    let (node_count, level_count, max_neighbors, graph_payload) = graph_layout_from_flat(graph)?;
    let vector_payload = vectors.snapshot_payload();
    let vector_metadata = vectors.metadata()?;
    let (max_populated_level, level_entrypoints) = manifest_metadata_from_graph(graph);

    let manifest = build_manifest(ManifestSpec {
        node_count,
        level_count,
        max_neighbors,
        vector_count: vector_metadata.vector_count,
        vector_format: vector_metadata.format,
        dimension: vector_metadata.dimension,
        graph_bytes: graph_payload_len(&graph_payload)?,
        graph_crc32: crc32(&graph_payload),
        vector_crc32: crc32(vector_payload),
        vector_bytes: vector_metadata.payload_bytes,
        max_populated_level,
        level_entrypoints,
    })?;

    write_snapshot_files(root.as_ref(), &graph_payload, vector_payload, &manifest)?;
    Ok(manifest)
}

/// Build graph + vector payload snapshot for native f32 vectors.
pub fn write_f32_snapshot(
    root: impl AsRef<Path>,
    graph: &FlatGraph,
    vectors: &Float32Vectors,
) -> Result<SnapshotManifest, SnapshotError> {
    let (node_count, level_count, max_neighbors, graph_payload) = graph_layout_from_flat(graph)?;
    let vector_payload = vectors.snapshot_payload();
    let vector_metadata = vectors.metadata()?;
    let (max_populated_level, level_entrypoints) = manifest_metadata_from_graph(graph);

    let manifest = build_manifest(ManifestSpec {
        node_count,
        level_count,
        max_neighbors,
        vector_count: vector_metadata.vector_count,
        vector_format: vector_metadata.format,
        dimension: vector_metadata.dimension,
        graph_bytes: graph_payload_len(&graph_payload)?,
        graph_crc32: crc32(&graph_payload),
        vector_crc32: crc32(&vector_payload),
        vector_bytes: vector_metadata.payload_bytes,
        max_populated_level,
        level_entrypoints,
    })?;

    write_snapshot_files(root.as_ref(), &graph_payload, &vector_payload, &manifest)?;
    Ok(manifest)
}

fn write_snapshot_files(
    root: &Path,
    graph_payload: &[u8],
    vector_payload: &[u8],
    manifest: &SnapshotManifest,
) -> Result<(), SnapshotError> {
    let paths = SnapshotPaths::new(root);
    validate_manifest_payload_geometry(manifest, graph_payload, vector_payload)?;

    write_file(&paths.graph, graph_payload)?;
    write_file(&paths.vectors, vector_payload)?;
    write_manifest(&paths.manifest, manifest)?;

    Ok(())
}

fn graph_payload_len(payload: &[u8]) -> Result<u64, SnapshotError> {
    u64::try_from(payload.len()).map_err(|_| SnapshotError::SizeOverflow {
        node_count: 0,
        level_count: 0,
        max_neighbors: 0,
    })
}

#[derive(Debug, Clone)]
struct ManifestSpec {
    node_count: u32,
    level_count: u32,
    max_neighbors: u32,
    vector_count: u32,
    vector_format: VectorStoreFormat,
    dimension: u32,
    graph_bytes: u64,
    graph_crc32: u32,
    vector_crc32: u32,
    vector_bytes: u64,
    max_populated_level: Option<u8>,
    level_entrypoints: Option<Vec<Option<u32>>>,
}

fn manifest_metadata_from_graph(graph: &FlatGraph) -> (Option<u8>, Option<Vec<Option<u32>>>) {
    let level_entrypoints = graph.level_entrypoints.as_ref().map(|entrypoints| {
        entrypoints
            .iter()
            .map(|entrypoint| entrypoint.map(u32::from))
            .collect()
    });
    (graph.max_populated_level, level_entrypoints)
}

fn build_manifest(spec: ManifestSpec) -> Result<SnapshotManifest, SnapshotError> {
    let manifest = SnapshotManifest {
        version: DFRR_SNAPSHOT_VERSION,
        dimension: spec.dimension,
        node_count: spec.node_count,
        max_neighbors: spec.max_neighbors,
        level_count: spec.level_count,
        vector_count: spec.vector_count,
        vector_format: spec.vector_format,
        graph_bytes: spec.graph_bytes,
        vector_bytes: spec.vector_bytes,
        graph_crc32: spec.graph_crc32,
        vector_crc32: spec.vector_crc32,
        max_populated_level: spec.max_populated_level,
        level_entrypoints: spec.level_entrypoints,
    };
    manifest.validate()?;
    Ok(manifest)
}

fn validate_graph_crc(
    path: &Path,
    manifest: &SnapshotManifest,
    bytes: &[u8],
) -> Result<(), SnapshotError> {
    let found = crc32(bytes);
    if found != manifest.graph_crc32 {
        return Err(SnapshotError::ChecksumMismatch {
            path: path.to_path_buf(),
            expected: manifest.graph_crc32,
            found,
        });
    }
    Ok(())
}

fn validate_vectors_crc(
    path: &Path,
    manifest: &SnapshotManifest,
    bytes: &[u8],
) -> Result<(), SnapshotError> {
    let found = crc32(bytes);
    if found != manifest.vector_crc32 {
        return Err(SnapshotError::ChecksumMismatch {
            path: path.to_path_buf(),
            expected: manifest.vector_crc32,
            found,
        });
    }
    Ok(())
}

fn validate_manifest_payload_geometry(
    manifest: &SnapshotManifest,
    graph_bytes: &[u8],
    vector_payload: &[u8],
) -> Result<(), SnapshotError> {
    validate_graph_geometry(manifest, graph_bytes)?;
    validate_vector_geometry(manifest, vector_payload)?;
    Ok(())
}

fn decode_graph_u32s(raw: &[u8]) -> Result<Vec<u32>, SnapshotError> {
    if !raw.len().is_multiple_of(4) {
        return Err(SnapshotError::InvalidFileFormat {
            path: PathBuf::from(GRAPH_FILE_NAME),
            reason: "graph payload must be a multiple of 4 bytes".to_string(),
        });
    }

    let mut values = Vec::with_capacity(raw.len() / 4);
    for chunk in raw.chunks_exact(4) {
        let bytes = <[u8; 4]>::try_from(chunk).map_err(|_| SnapshotError::InvalidFileFormat {
            path: PathBuf::from(GRAPH_FILE_NAME),
            reason: "invalid graph chunk length".to_string(),
        })?;
        values.push(u32::from_le_bytes(bytes));
    }
    Ok(values)
}

fn validate_graph_geometry(
    manifest: &SnapshotManifest,
    graph_payload: &[u8],
) -> Result<(), SnapshotError> {
    if graph_payload.len() as u64 != manifest.graph_bytes {
        return Err(SnapshotError::SizeMismatch {
            path: PathBuf::from(GRAPH_FILE_NAME),
            expected: manifest.graph_bytes,
            found: graph_payload.len() as u64,
        });
    }

    let expected_slots = multiply_with_overflow(
        manifest.node_count,
        manifest.level_count,
        manifest.max_neighbors,
    )
    .ok_or(SnapshotError::IndexArithmeticOverflow {
        node_count: manifest.node_count,
        level_count: manifest.level_count,
        max_neighbors: manifest.max_neighbors,
    })?;

    let expected_bytes = checked_u64_mul_u32_rhs(expected_slots, 4)?;
    if expected_bytes != manifest.graph_bytes {
        return Err(SnapshotError::InvalidManifestLayout {
            reason: format!(
                "graph_bytes is {manifest_bytes} but expected {expected_bytes} from node_count×level_count×max_neighbors×4",
                manifest_bytes = manifest.graph_bytes,
                expected_bytes = expected_bytes,
            ),
        });
    }

    let graph_slots =
        u64::try_from(graph_payload.len() / 4).map_err(|_| SnapshotError::SizeOverflow {
            node_count: manifest.node_count,
            level_count: manifest.level_count,
            max_neighbors: manifest.max_neighbors,
        })?;
    if graph_slots != expected_slots {
        return Err(SnapshotError::InvalidManifestLayout {
            reason: format!("graph payload has {graph_slots} slots, expected {expected_slots}"),
        });
    }

    Ok(())
}

fn validate_vector_geometry(
    manifest: &SnapshotManifest,
    vector_payload: &[u8],
) -> Result<(), SnapshotError> {
    if vector_payload.len() as u64 != manifest.vector_bytes {
        return Err(SnapshotError::SizeMismatch {
            path: PathBuf::from(VECTORS_FILE_NAME),
            expected: manifest.vector_bytes,
            found: vector_payload.len() as u64,
        });
    }

    let expected_bytes = match manifest.vector_format {
        VectorStoreFormat::Sq8 => checked_u64_mul_u32(manifest.vector_count, manifest.dimension),
        VectorStoreFormat::F32 => checked_u64_mul_u32(manifest.vector_count, manifest.dimension)
            .and_then(|raw| raw.checked_mul(4)),
    }
    .ok_or(SnapshotError::SizeOverflow {
        node_count: manifest.node_count,
        level_count: manifest.level_count,
        max_neighbors: manifest.max_neighbors,
    })?;

    if expected_bytes != manifest.vector_bytes {
        return Err(SnapshotError::InvalidManifestLayout {
            reason: format!(
                "vector_bytes is {manifest_bytes} but expected {expected_bytes} from vector metadata",
                manifest_bytes = manifest.vector_bytes,
                expected_bytes = expected_bytes,
            ),
        });
    }

    Ok(())
}

fn graph_layout_from_flat(graph: &FlatGraph) -> Result<(u32, u32, u32, Vec<u8>), SnapshotError> {
    let level_count =
        u32::try_from(graph.level_count()).map_err(|_| SnapshotError::SizeOverflow {
            node_count: 0,
            level_count: 0,
            max_neighbors: 0,
        })?;
    let base = graph.level(0)?;
    let max_neighbors = base.max_neighbors();
    let node_count =
        u32::try_from(base.node_count()).map_err(|_| SnapshotError::NodeCountOverflow {
            value: base.node_count(),
        })?;

    let level_count_usize =
        usize::try_from(level_count).map_err(|_| SnapshotError::SizeOverflow {
            node_count,
            level_count,
            max_neighbors,
        })?;

    for level in 0..level_count_usize {
        let level = u8::try_from(level).map_err(|_| SnapshotError::SizeOverflow {
            node_count,
            level_count,
            max_neighbors,
        })?;
        let layer = graph.level(level)?;
        if layer.max_neighbors() != max_neighbors {
            return Err(SnapshotError::InconsistentLayout {
                message: "all levels must use the same max_neighbors".to_string(),
            });
        }

        if layer.node_count()
            != usize::try_from(node_count).map_err(|_| SnapshotError::NodeCountOverflow {
                value: layer.node_count(),
            })?
        {
            return Err(SnapshotError::InconsistentLayout {
                message: "all levels must have the same node count".to_string(),
            });
        }
    }

    let mut payload = Vec::new();
    for level in &graph.levels {
        for raw in &level.adjacency {
            payload.extend_from_slice(&raw.to_le_bytes());
        }
    }

    let graph_slots = multiply_with_overflow(node_count, level_count, max_neighbors).ok_or(
        SnapshotError::IndexArithmeticOverflow {
            node_count,
            level_count,
            max_neighbors,
        },
    )?;
    let expected_len = checked_u64_mul_u32_rhs(graph_slots, 4)?;
    let payload_len = u64::try_from(payload.len()).map_err(|_| SnapshotError::SizeOverflow {
        node_count,
        level_count,
        max_neighbors,
    })?;
    if payload_len != expected_len {
        return Err(SnapshotError::SizeMismatch {
            path: PathBuf::from(GRAPH_FILE_NAME),
            expected: expected_len,
            found: payload_len,
        });
    }

    Ok((node_count, level_count, max_neighbors, payload))
}

fn checked_u64_mul_u32(lhs: u32, rhs: u32) -> Option<u64> {
    u64::from(lhs).checked_mul(u64::from(rhs))
}

fn multiply_with_overflow(a: u32, b: u32, c: u32) -> Option<u64> {
    u64::from(a)
        .checked_mul(u64::from(b))?
        .checked_mul(u64::from(c))
}

fn checked_u64_mul_u32_rhs(lhs: u64, rhs: u32) -> Result<u64, SnapshotError> {
    lhs.checked_mul(u64::from(rhs))
        .ok_or(SnapshotError::SizeOverflow {
            node_count: 0,
            level_count: 0,
            max_neighbors: 0,
        })
}

fn crc32(bytes: &[u8]) -> u32 {
    let mut hasher = Hasher::new();
    hasher.update(bytes);
    hasher.finalize()
}

fn write_file(path: &Path, bytes: &[u8]) -> Result<(), SnapshotError> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|source| SnapshotError::CreateFile {
            path: path.to_path_buf(),
            source,
        })?;
    }

    let mut file = File::create(path).map_err(|source| SnapshotError::CreateFile {
        path: path.to_path_buf(),
        source,
    })?;
    file.write_all(bytes)
        .map_err(|source| SnapshotError::WriteFile {
            path: path.to_path_buf(),
            source,
        })?;
    file.sync_all().map_err(|source| SnapshotError::WriteFile {
        path: path.to_path_buf(),
        source,
    })?;

    Ok(())
}

fn read_manifest(path: &Path) -> Result<SnapshotManifest, SnapshotError> {
    let raw = fs::read(path).map_err(|source| SnapshotError::OpenFile {
        path: path.to_path_buf(),
        source,
    })?;
    serde_json::from_slice(&raw).map_err(|source| SnapshotError::InvalidManifest {
        path: path.to_path_buf(),
        source,
    })
}

fn write_manifest(path: &Path, manifest: &SnapshotManifest) -> Result<(), SnapshotError> {
    let bytes =
        serde_json::to_vec_pretty(manifest).map_err(|source| SnapshotError::InvalidManifest {
            path: path.to_path_buf(),
            source,
        })?;
    write_file(path, &bytes)
}

// ---------------------------------------------------------------------------
// Full DFRR state persistence
// ---------------------------------------------------------------------------

/// Subdirectory name for persisted DFRR kernel state within a V2 snapshot.
pub const DFRR_STATE_DIR_NAME: &str = "dfrr";

/// Subdirectory name that scopes DFRR state by ready-state config fingerprint.
const DFRR_STATE_CONFIGS_DIR_NAME: &str = "configs";

/// Metadata file for the DFRR kernel state snapshot.
const DFRR_STATE_META_FILE_NAME: &str = "dfrr_state.json";

/// Binary file for packed `BinaryVectors` (LE u64 words).
const BINARY_VECTORS_FILE_NAME: &str = "binary_vectors.bin";

/// JSON file for the `RankIndex` (serde-serialized).
const RANK_INDEX_FILE_NAME: &str = "rank_index.json";

/// JSON file for the node-to-ID mapping.
const NODE_MAPPING_FILE_NAME: &str = "node_to_id.json";

/// Binary file for PQ codes (raw u8 centroid indices).
const PQ_CODES_FILE_NAME: &str = "pq_codes.bin";

/// Binary file for PQ residual norms (LE f32).
const PQ_RESIDUALS_FILE_NAME: &str = "pq_residuals.bin";

/// JSON file for the PQ codebook (trained centroids).
const PQ_CODEBOOK_FILE_NAME: &str = "pq_codebook.json";

/// Binary file for landmark distances (LE f32).
const LANDMARK_DISTANCES_FILE_NAME: &str = "landmarks.bin";

/// Binary file for landmark reference vectors (LE f32).
const LANDMARK_VECTORS_FILE_NAME: &str = "landmark_vectors.bin";

/// Version for the DFRR state snapshot format.
const DFRR_STATE_VERSION: u32 = 2;

/// Persisted search-core model used to interpret ready-state metadata.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub(crate) enum PersistedSearchCoreModel {
    /// Shared percentile-guided search core with optional policy overlays.
    #[default]
    SharedPercentileCoreV1,
}

/// Metadata for a persisted DFRR kernel state.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct DfrrStateMetadata {
    /// Format version.
    pub version: u32,
    /// Number of nodes in the state.
    pub node_count: u32,
    /// Vector dimensionality.
    pub dimension: u32,
    /// Caller-provided collection identity used to prevent cross-collection restore.
    #[serde(default)]
    pub collection_identity: Box<str>,
    /// Stable fingerprint of the collection payload in canonical origin order.
    #[serde(default)]
    pub state_fingerprint: u64,
    /// Stable fingerprint of config that affects persisted ready-state shape.
    pub config_fingerprint: DfrrReadyStateConfigFingerprint,
    /// Persisted search-core model carried by this ready-state metadata.
    #[serde(default)]
    pub search_core_model: PersistedSearchCoreModel,
    /// Query-aware routing strategy.
    pub query_strategy: QueryRankStrategy,
    /// Configured vector runtime path used when the ready state was written.
    #[serde(default = "default_legacy_vector_runtime_path")]
    pub configured_vector_runtime_path: DfrrVectorRuntimePathKind,
    /// Concrete vector runtime path resolved when the ready state was written.
    #[serde(default = "default_legacy_resolved_vector_runtime_path")]
    pub resolved_vector_runtime_path: DfrrResolvedVectorRuntimePathKind,
    /// `BinaryVectors` dimension.
    pub binary_vectors_dimension: u32,
    /// `BinaryVectors` words per vector.
    pub binary_vectors_words_per_vector: u32,
    /// CRC32 of `binary_vectors.bin`.
    pub binary_vectors_crc32: u32,
    /// CRC32 of `rank_index.json`.
    pub rank_index_crc32: u32,
    /// CRC32 of `node_to_id.json`.
    pub node_to_id_crc32: u32,
    /// CRC32 of `pq_codes.bin` (`None` when PQ bound was not active).
    #[serde(default)]
    pub pq_codes_crc32: Option<u32>,
    /// CRC32 of `pq_codebook.json` (`None` when PQ bound was not active).
    #[serde(default)]
    pub pq_codebook_crc32: Option<u32>,
    /// CRC32 of `pq_residuals.bin` (`None` when PQ residual metadata was not active).
    #[serde(default)]
    pub pq_residuals_crc32: Option<u32>,
    /// Number of PQ sub-vectors (needed for `PQBound` reconstruction).
    #[serde(default)]
    pub pq_n_sub: Option<u32>,
    /// Number of vectors in PQ bound (for validation).
    #[serde(default)]
    pub pq_n_vectors: Option<u32>,
    /// CRC32 of `landmarks.bin` (`None` when landmarks were not built).
    #[serde(default)]
    pub landmark_distances_crc32: Option<u32>,
    /// CRC32 of `landmark_vectors.bin`.
    #[serde(default)]
    pub landmark_vectors_crc32: Option<u32>,
    /// Number of landmarks.
    #[serde(default)]
    pub landmark_n_landmarks: Option<u32>,
}

const fn default_legacy_vector_runtime_path() -> DfrrVectorRuntimePathKind {
    DfrrVectorRuntimePathKind::LegacyVectorIndexV0
}

const fn default_legacy_resolved_vector_runtime_path() -> DfrrResolvedVectorRuntimePathKind {
    DfrrResolvedVectorRuntimePathKind::LegacyVectorIndexV0
}

/// Compatibility identity for persisted DFRR ready-state.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct DfrrStateIdentity {
    /// Collection identity that owns the ready-state.
    pub collection_identity: Box<str>,
    /// Stable fingerprint of the collection payload.
    pub state_fingerprint: u64,
    /// Stable fingerprint of config that shapes persisted ready state.
    pub config_fingerprint: DfrrReadyStateConfigFingerprint,
    /// Expected node count for the state.
    pub node_count: u32,
    /// Expected vector dimension for the state.
    pub dimension: u32,
    /// Runtime path requested by the active kernel config.
    pub requested_vector_runtime_path: DfrrVectorRuntimePathKind,
}

/// Resolved paths for DFRR state companion files.
struct DfrrStatePaths {
    meta: PathBuf,
    binary_vectors: PathBuf,
    rank_index: PathBuf,
    node_mapping: PathBuf,
    pq_codes: PathBuf,
    pq_residuals: PathBuf,
    pq_codebook: PathBuf,
    landmark_distances: PathBuf,
    landmark_vectors: PathBuf,
}

impl DfrrStatePaths {
    fn new(v2_dir: &Path, config_fingerprint: DfrrReadyStateConfigFingerprint) -> Self {
        let root = v2_dir
            .join(DFRR_STATE_DIR_NAME)
            .join(DFRR_STATE_CONFIGS_DIR_NAME)
            .join(config_fingerprint.to_string());
        Self {
            meta: root.join(DFRR_STATE_META_FILE_NAME),
            binary_vectors: root.join(BINARY_VECTORS_FILE_NAME),
            rank_index: root.join(RANK_INDEX_FILE_NAME),
            node_mapping: root.join(NODE_MAPPING_FILE_NAME),
            pq_codes: root.join(PQ_CODES_FILE_NAME),
            pq_residuals: root.join(PQ_RESIDUALS_FILE_NAME),
            pq_codebook: root.join(PQ_CODEBOOK_FILE_NAME),
            landmark_distances: root.join(LANDMARK_DISTANCES_FILE_NAME),
            landmark_vectors: root.join(LANDMARK_VECTORS_FILE_NAME),
        }
    }
}

/// Check whether persisted DFRR state exists in the given V2 snapshot directory.
pub fn dfrr_state_exists(
    v2_dir: &Path,
    config_fingerprint: DfrrReadyStateConfigFingerprint,
) -> bool {
    let paths = DfrrStatePaths::new(v2_dir, config_fingerprint);
    paths.meta.exists()
        && paths.binary_vectors.exists()
        && paths.rank_index.exists()
        && paths.node_mapping.exists()
}

/// Persist the full DFRR kernel state to companion files within a V2 snapshot.
///
/// Writes graph + f32 vectors via the existing snapshot infrastructure, plus
/// companion files for binary vectors, rank index, and node-to-ID mapping.
pub(crate) fn write_dfrr_state(
    v2_dir: &Path,
    state: &DfrrReadyState,
    identity: &DfrrStateIdentity,
) -> Result<(), SnapshotError> {
    let paths = DfrrStatePaths::new(v2_dir, identity.config_fingerprint);
    let Some(dfrr_dir) = paths.meta.parent() else {
        return Err(SnapshotError::InvalidManifestLayout {
            reason: "DFRR state metadata path is missing a parent directory".to_string(),
        });
    };

    // Write graph + f32 vectors using existing infrastructure.
    match &state.vectors {
        crate::kernel::DfrrVectorRuntimeStore::Legacy(vectors) => {
            write_f32_snapshot(dfrr_dir, &state.graph, vectors)?;
        },
        crate::kernel::DfrrVectorRuntimeStore::Segmented(_) => {
            let legacy_vectors = state.legacy_contiguous_vectors().map_err(|error| {
                SnapshotError::InvalidManifestLayout {
                    reason: format!(
                        "failed to materialize legacy contiguous vectors for persistence: {error}"
                    ),
                }
            })?;
            write_f32_snapshot(dfrr_dir, &state.graph, &legacy_vectors)?;
        },
    }

    // Write binary vectors as raw LE u64 bytes.
    let bv_payload = binary_vectors_to_bytes(&state.binary_vectors);
    let bv_crc32 = crc32(&bv_payload);
    write_file(&paths.binary_vectors, &bv_payload)?;

    // Write rank index as JSON.
    let ri_payload =
        serde_json::to_vec(&state.rank_index).map_err(|source| SnapshotError::InvalidManifest {
            path: paths.rank_index.clone(),
            source,
        })?;
    let ri_crc32 = crc32(&ri_payload);
    write_file(&paths.rank_index, &ri_payload)?;

    // Write node-to-ID mapping as JSON.
    let nm_payload =
        serde_json::to_vec(&state.node_to_id).map_err(|source| SnapshotError::InvalidManifest {
            path: paths.node_mapping.clone(),
            source,
        })?;
    let nm_crc32 = crc32(&nm_payload);
    write_file(&paths.node_mapping, &nm_payload)?;

    // Write PQ codes + codebook if PQ bound is active.
    let pq_crcs = write_pq_bound_companion(&paths, state.pq_bound.as_ref())?;

    // Write landmark distances + vectors if landmark index is active.
    let lm_crcs = write_landmark_companion(&paths, state.landmark_index.as_ref())?;

    // Write DFRR state metadata.
    let bv_dimension = u32::try_from(state.binary_vectors.dimension()).map_err(|_| {
        SnapshotError::InvalidManifestLayout {
            reason: "binary vectors dimension overflows u32".to_string(),
        }
    })?;
    let bv_words = u32::try_from(state.binary_vectors.words_per_vector()).map_err(|_| {
        SnapshotError::InvalidManifestLayout {
            reason: "binary vectors words_per_vector overflows u32".to_string(),
        }
    })?;
    let node_count =
        u32::try_from(state.node_to_id.len()).map_err(|_| SnapshotError::NodeCountOverflow {
            value: state.node_to_id.len(),
        })?;
    let dimension = u32::try_from(state.vectors.dimension()).map_err(|_| {
        SnapshotError::InvalidManifestLayout {
            reason: "vector dimension overflows u32".to_string(),
        }
    })?;

    let meta = DfrrStateMetadata {
        version: DFRR_STATE_VERSION,
        node_count,
        dimension,
        collection_identity: identity.collection_identity.clone(),
        state_fingerprint: identity.state_fingerprint,
        config_fingerprint: identity.config_fingerprint,
        search_core_model: PersistedSearchCoreModel::SharedPercentileCoreV1,
        query_strategy: state.query_strategy,
        configured_vector_runtime_path: state.configured_vector_runtime_path,
        resolved_vector_runtime_path: state.resolved_vector_runtime_path,
        binary_vectors_dimension: bv_dimension,
        binary_vectors_words_per_vector: bv_words,
        binary_vectors_crc32: bv_crc32,
        rank_index_crc32: ri_crc32,
        node_to_id_crc32: nm_crc32,
        pq_codes_crc32: pq_crcs.codes,
        pq_codebook_crc32: pq_crcs.codebook,
        pq_residuals_crc32: pq_crcs.residuals,
        pq_n_sub: pq_crcs.n_sub,
        pq_n_vectors: pq_crcs.n_vectors,
        landmark_distances_crc32: lm_crcs.distances,
        landmark_vectors_crc32: lm_crcs.vectors,
        landmark_n_landmarks: lm_crcs.n_landmarks,
    };

    let meta_bytes =
        serde_json::to_vec_pretty(&meta).map_err(|source| SnapshotError::InvalidManifest {
            path: paths.meta.clone(),
            source,
        })?;
    write_file(&paths.meta, &meta_bytes)?;

    tracing::info!(
        node_count,
        dimension,
        config_fingerprint = %identity.config_fingerprint,
        dfrr_dir = %dfrr_dir.display(),
        "persisted DFRR kernel state"
    );

    Ok(())
}

/// CRC32 + metadata from persisting PQ codes + codebook.
struct PqCompanionCrcs {
    codes: Option<u32>,
    codebook: Option<u32>,
    residuals: Option<u32>,
    n_sub: Option<u32>,
    n_vectors: Option<u32>,
}

/// CRC32 + metadata from persisting landmarks.
struct LandmarkCompanionCrcs {
    distances: Option<u32>,
    vectors: Option<u32>,
    n_landmarks: Option<u32>,
}

/// Write PQ codes + codebook companion files.
fn write_pq_bound_companion(
    paths: &DfrrStatePaths,
    pq_bound: Option<&crate::dfrr::ub::PQBound>,
) -> Result<PqCompanionCrcs, SnapshotError> {
    let Some(pq) = pq_bound else {
        return Ok(PqCompanionCrcs {
            codes: None,
            codebook: None,
            residuals: None,
            n_sub: None,
            n_vectors: None,
        });
    };

    let codes_payload = pq.codes();
    let codes_crc = crc32(codes_payload);
    write_file(&paths.pq_codes, codes_payload)?;

    let codebook_payload =
        serde_json::to_vec(pq.codebook()).map_err(|source| SnapshotError::InvalidManifest {
            path: paths.pq_codebook.clone(),
            source,
        })?;
    let codebook_crc = crc32(&codebook_payload);
    write_file(&paths.pq_codebook, &codebook_payload)?;

    let residuals_payload: Vec<u8> = pq
        .residual_norms()
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    let residuals_crc = crc32(&residuals_payload);
    write_file(&paths.pq_residuals, &residuals_payload)?;

    let n_sub = u32::try_from(pq.n_sub()).map_err(|_| SnapshotError::InvalidManifestLayout {
        reason: "PQ n_sub overflows u32".to_string(),
    })?;
    let n_vectors =
        u32::try_from(pq.n_vectors()).map_err(|_| SnapshotError::InvalidManifestLayout {
            reason: "PQ n_vectors overflows u32".to_string(),
        })?;

    Ok(PqCompanionCrcs {
        codes: Some(codes_crc),
        codebook: Some(codebook_crc),
        residuals: Some(residuals_crc),
        n_sub: Some(n_sub),
        n_vectors: Some(n_vectors),
    })
}

/// Write landmark companion files.
fn write_landmark_companion(
    paths: &DfrrStatePaths,
    landmark_index: Option<&crate::dfrr::landmarks::LandmarkIndex>,
) -> Result<LandmarkCompanionCrcs, SnapshotError> {
    let Some(li) = landmark_index else {
        return Ok(LandmarkCompanionCrcs {
            distances: None,
            vectors: None,
            n_landmarks: None,
        });
    };

    let dist_payload = li.distances_to_bytes();
    let dist_crc = crc32(&dist_payload);
    write_file(&paths.landmark_distances, &dist_payload)?;

    let vec_payload = li.landmark_vectors_to_bytes();
    let vec_crc = crc32(&vec_payload);
    write_file(&paths.landmark_vectors, &vec_payload)?;

    let n_lm =
        u32::try_from(li.n_landmarks()).map_err(|_| SnapshotError::InvalidManifestLayout {
            reason: "landmark count overflows u32".to_string(),
        })?;

    Ok(LandmarkCompanionCrcs {
        distances: Some(dist_crc),
        vectors: Some(vec_crc),
        n_landmarks: Some(n_lm),
    })
}

/// Load a persisted DFRR kernel state from companion files within a V2 snapshot.
///
/// Validates CRC32 checksums for all companion files. Returns `None` if
/// the state files do not exist (graceful fallback to fresh build).
pub(crate) fn load_dfrr_state(
    v2_dir: &Path,
    expected: &DfrrStateIdentity,
    cancellation: Option<&CancellationToken>,
) -> Result<Option<DfrrReadyState>, SnapshotError> {
    let paths = DfrrStatePaths::new(v2_dir, expected.config_fingerprint);

    if !paths.meta.exists() {
        return Ok(None);
    }

    check_restore_cancelled(cancellation, "restore-meta")?;

    let meta = load_dfrr_state_metadata(&paths)?;

    // Fail-fast on version or identity mismatch. Never silently fall through
    // to a full rebuild — that hides structural misalignment (wrong path,
    // wrong collection identity, stale node count) behind a 50+ minute
    // rebuild that masks the root cause. Surface the diagnostic immediately
    // so the caller knows to reindex or fix the persistence layout.
    if meta.version != DFRR_STATE_VERSION {
        return Err(SnapshotError::InvalidManifestLayout {
            reason: format!(
                "DFRR state version mismatch: persisted version {} does not match \
                 expected version {}. Reindex to rebuild the ready state with the \
                 current kernel version.",
                meta.version, DFRR_STATE_VERSION
            ),
        });
    }

    if !dfrr_state_identity_matches(&meta, expected) {
        return Err(SnapshotError::InvalidManifestLayout {
            reason: format!(
                "DFRR state identity mismatch — the persisted ready state does not \
                 match the current collection state. Reindex to rebuild. \
                 collection: stored={} requested={}, \
                 nodes: stored={} requested={}, \
                 dimension: stored={} requested={}, \
                 config_fp: stored={} requested={}, \
                 state_fp: stored={} requested={}",
                meta.collection_identity,
                expected.collection_identity,
                meta.node_count,
                expected.node_count,
                meta.dimension,
                expected.dimension,
                meta.config_fingerprint,
                expected.config_fingerprint,
                meta.state_fingerprint,
                expected.state_fingerprint,
            ),
        });
    }

    // Load graph + f32 vectors via existing infrastructure.
    let Some(dfrr_dir) = paths.meta.parent() else {
        return Err(SnapshotError::InvalidManifestLayout {
            reason: "DFRR state metadata path is missing a parent directory".to_string(),
        });
    };
    check_restore_cancelled(cancellation, "restore-graph-snapshot")?;
    let snapshot = SnapshotFiles::open(dfrr_dir)?;

    // Reconstruct FlatGraph from snapshot.
    check_restore_cancelled(cancellation, "restore-graph")?;
    let graph = reconstruct_graph_from_snapshot(&snapshot)?;

    // Extract dimension before consuming the vector mmap.
    let dimension = usize::try_from(snapshot.manifest.dimension).map_err(|_| {
        SnapshotError::InvalidManifestLayout {
            reason: "dimension overflows usize".to_string(),
        }
    })?;

    // Reconstruct Float32Vectors from snapshot payload via mmap (zero-copy).
    // We consume the vector MmapBytes from the snapshot to avoid copying
    // ~1 GB of f32 data into the heap.
    check_restore_cancelled(cancellation, "restore-vectors")?;
    let legacy_vectors = reconstruct_f32_vectors(snapshot.vectors, dimension)?;

    // Load and validate binary vectors.
    let binary_vectors = load_binary_vectors(&paths, &meta, cancellation)?;

    // Load and validate rank index.
    let rank_index = load_rank_index(&paths, &meta, cancellation)?;

    // Load and validate node-to-ID mapping.
    let node_to_id = load_node_mapping(&paths, &meta, cancellation)?;

    // Load PQ bound if persisted.
    let pq_bound = load_pq_bound(&paths, &meta, cancellation)?;

    // Build PQ CDFs into the rank index if PQ bound was restored.
    let mut rank_index = rank_index;
    if let Some(ref pq) = pq_bound {
        rank_index.build_pq_cdf(pq);
    }

    // Load landmark index if persisted.
    let landmark_index = load_landmark_index(&paths, &meta, dimension, cancellation)?;

    tracing::info!(
        node_count = node_to_id.len(),
        dimension,
        pq_bound_active = pq_bound.is_some(),
        landmark_count = landmark_index
            .as_ref()
            .map_or(0, crate::dfrr::landmarks::LandmarkIndex::n_landmarks),
        config_fingerprint = %expected.config_fingerprint,
        dfrr_dir = %dfrr_dir.display(),
        "restored DFRR kernel state from persisted snapshot"
    );

    let vectors = crate::kernel::build_runtime_vectors(
        expected.requested_vector_runtime_path,
        legacy_vectors,
        &rank_index,
    )
    .map_err(|error| SnapshotError::InvalidManifestLayout {
        reason: format!("failed to rebuild runtime vectors during restore: {error}"),
    })?;
    let resolved_vector_runtime_path = vectors.resolved_path();

    Ok(Some(DfrrReadyState {
        graph,
        vectors,
        configured_vector_runtime_path: expected.requested_vector_runtime_path,
        resolved_vector_runtime_path,
        binary_vectors,
        rank_index,
        query_strategy: meta.query_strategy,
        node_to_id,
        pq_bound,
        landmark_index,
    }))
}

fn load_dfrr_state_metadata(paths: &DfrrStatePaths) -> Result<DfrrStateMetadata, SnapshotError> {
    let meta_bytes = fs::read(&paths.meta).map_err(|source| SnapshotError::OpenFile {
        path: paths.meta.clone(),
        source,
    })?;
    serde_json::from_slice(&meta_bytes).map_err(|source| SnapshotError::InvalidManifest {
        path: paths.meta.clone(),
        source,
    })
}

fn dfrr_state_identity_matches(meta: &DfrrStateMetadata, expected: &DfrrStateIdentity) -> bool {
    meta.collection_identity.as_ref() == expected.collection_identity.as_ref()
        && meta.state_fingerprint == expected.state_fingerprint
        && meta.config_fingerprint == expected.config_fingerprint
        && meta.node_count == expected.node_count
        && meta.dimension == expected.dimension
}

fn load_binary_vectors(
    paths: &DfrrStatePaths,
    meta: &DfrrStateMetadata,
    cancellation: Option<&CancellationToken>,
) -> Result<BinaryVectors, SnapshotError> {
    check_restore_cancelled(cancellation, "restore-binary-vectors")?;
    let bv_bytes = fs::read(&paths.binary_vectors).map_err(|source| SnapshotError::OpenFile {
        path: paths.binary_vectors.clone(),
        source,
    })?;
    validate_crc(&paths.binary_vectors, meta.binary_vectors_crc32, &bv_bytes)?;
    let bv_dim = usize::try_from(meta.binary_vectors_dimension).map_err(|_| {
        SnapshotError::InvalidManifestLayout {
            reason: "binary vectors dimension overflows usize".to_string(),
        }
    })?;
    let bv_words = usize::try_from(meta.binary_vectors_words_per_vector).map_err(|_| {
        SnapshotError::InvalidManifestLayout {
            reason: "binary vectors words_per_vector overflows usize".to_string(),
        }
    })?;
    bytes_to_binary_vectors(&bv_bytes, bv_dim, bv_words)
}

fn load_rank_index(
    paths: &DfrrStatePaths,
    meta: &DfrrStateMetadata,
    cancellation: Option<&CancellationToken>,
) -> Result<RankIndex, SnapshotError> {
    check_restore_cancelled(cancellation, "restore-rank-index")?;
    let ri_bytes = fs::read(&paths.rank_index).map_err(|source| SnapshotError::OpenFile {
        path: paths.rank_index.clone(),
        source,
    })?;
    validate_crc(&paths.rank_index, meta.rank_index_crc32, &ri_bytes)?;
    serde_json::from_slice(&ri_bytes).map_err(|source| SnapshotError::InvalidManifest {
        path: paths.rank_index.clone(),
        source,
    })
}

fn load_node_mapping(
    paths: &DfrrStatePaths,
    meta: &DfrrStateMetadata,
    cancellation: Option<&CancellationToken>,
) -> Result<Vec<Box<str>>, SnapshotError> {
    check_restore_cancelled(cancellation, "restore-node-mapping")?;
    let nm_bytes = fs::read(&paths.node_mapping).map_err(|source| SnapshotError::OpenFile {
        path: paths.node_mapping.clone(),
        source,
    })?;
    validate_crc(&paths.node_mapping, meta.node_to_id_crc32, &nm_bytes)?;
    serde_json::from_slice(&nm_bytes).map_err(|source| SnapshotError::InvalidManifest {
        path: paths.node_mapping.clone(),
        source,
    })
}

/// Load PQ bound from persisted codes + codebook. Returns `None` if not persisted.
fn load_pq_bound(
    paths: &DfrrStatePaths,
    meta: &DfrrStateMetadata,
    cancellation: Option<&CancellationToken>,
) -> Result<Option<crate::dfrr::ub::PQBound>, SnapshotError> {
    let (Some(codes_crc), Some(codebook_crc), Some(n_sub), Some(n_vectors)) = (
        meta.pq_codes_crc32,
        meta.pq_codebook_crc32,
        meta.pq_n_sub,
        meta.pq_n_vectors,
    ) else {
        return Ok(None);
    };

    if !paths.pq_codes.exists() || !paths.pq_codebook.exists() {
        return Ok(None);
    }

    check_restore_cancelled(cancellation, "restore-pq-codes")?;
    let codes_bytes = fs::read(&paths.pq_codes).map_err(|source| SnapshotError::OpenFile {
        path: paths.pq_codes.clone(),
        source,
    })?;
    validate_crc(&paths.pq_codes, codes_crc, &codes_bytes)?;

    check_restore_cancelled(cancellation, "restore-pq-codebook")?;
    let codebook_bytes =
        fs::read(&paths.pq_codebook).map_err(|source| SnapshotError::OpenFile {
            path: paths.pq_codebook.clone(),
            source,
        })?;
    validate_crc(&paths.pq_codebook, codebook_crc, &codebook_bytes)?;

    let codebook: crate::pq::codebook::PQCodebook = serde_json::from_slice(&codebook_bytes)
        .map_err(|source| SnapshotError::InvalidManifest {
            path: paths.pq_codebook.clone(),
            source,
        })?;

    let residual_norms = if let Some(residuals_crc) = meta.pq_residuals_crc32 {
        if !paths.pq_residuals.exists() {
            return Ok(None);
        }
        check_restore_cancelled(cancellation, "restore-pq-residuals")?;
        let residual_bytes =
            fs::read(&paths.pq_residuals).map_err(|source| SnapshotError::OpenFile {
                path: paths.pq_residuals.clone(),
                source,
            })?;
        validate_crc(&paths.pq_residuals, residuals_crc, &residual_bytes)?;
        if residual_bytes.len() != (n_vectors as usize) * size_of::<f32>() {
            return Err(SnapshotError::InvalidManifestLayout {
                reason: format!(
                    "pq residual byte length mismatch: expected {} bytes, found {}",
                    (n_vectors as usize) * size_of::<f32>(),
                    residual_bytes.len()
                ),
            });
        }
        residual_bytes
            .chunks_exact(size_of::<f32>())
            .map(|chunk| {
                let bytes: [u8; size_of::<f32>()] =
                    chunk
                        .try_into()
                        .map_err(|_| SnapshotError::InvalidManifestLayout {
                            reason: "failed to decode pq residual bytes".to_string(),
                        })?;
                Ok::<f32, SnapshotError>(f32::from_le_bytes(bytes))
            })
            .collect::<Result<Vec<_>, _>>()?
    } else {
        vec![0.0_f32; n_vectors as usize]
    };

    let pq_bound = crate::dfrr::ub::PQBound::new_with_residual_norms(
        std::sync::Arc::new(codebook),
        codes_bytes,
        residual_norms,
        n_vectors as usize,
    )
    .map_err(|error| SnapshotError::InvalidManifestLayout {
        reason: format!(
            "failed to reconstruct PQ bound from snapshot (n_sub={n_sub}, n_vectors={n_vectors}): \
             {error}"
        ),
    })?;

    tracing::debug!(n_sub, n_vectors, "restored PQ bound from snapshot");
    Ok(Some(pq_bound))
}

/// Load landmark index from persisted distances + vectors. Returns `None` if not persisted.
fn load_landmark_index(
    paths: &DfrrStatePaths,
    meta: &DfrrStateMetadata,
    dimension: usize,
    cancellation: Option<&CancellationToken>,
) -> Result<Option<crate::dfrr::landmarks::LandmarkIndex>, SnapshotError> {
    let (Some(dist_crc), Some(vec_crc), Some(n_landmarks)) = (
        meta.landmark_distances_crc32,
        meta.landmark_vectors_crc32,
        meta.landmark_n_landmarks,
    ) else {
        return Ok(None);
    };

    if !paths.landmark_distances.exists() || !paths.landmark_vectors.exists() {
        return Ok(None);
    }

    check_restore_cancelled(cancellation, "restore-landmark-distances")?;
    let dist_bytes =
        fs::read(&paths.landmark_distances).map_err(|source| SnapshotError::OpenFile {
            path: paths.landmark_distances.clone(),
            source,
        })?;
    validate_crc(&paths.landmark_distances, dist_crc, &dist_bytes)?;

    check_restore_cancelled(cancellation, "restore-landmark-vectors")?;
    let vec_bytes =
        fs::read(&paths.landmark_vectors).map_err(|source| SnapshotError::OpenFile {
            path: paths.landmark_vectors.clone(),
            source,
        })?;
    validate_crc(&paths.landmark_vectors, vec_crc, &vec_bytes)?;

    // Reconstruct landmark vectors from LE f32 bytes.
    let n_landmarks = n_landmarks as usize;
    let expected_vec_len = n_landmarks * dimension;
    if vec_bytes.len() != expected_vec_len * size_of::<f32>() {
        return Err(SnapshotError::InvalidManifestLayout {
            reason: format!(
                "landmark vectors byte length mismatch: expected {} ({n_landmarks} landmarks × \
                 {dimension} dim × 4 bytes), found {}",
                expected_vec_len * size_of::<f32>(),
                vec_bytes.len()
            ),
        });
    }

    let mut landmark_vectors = vec![0.0_f32; expected_vec_len];
    for (i, chunk) in vec_bytes.chunks_exact(4).enumerate() {
        if let (Ok(arr), Some(slot)) = (<[u8; 4]>::try_from(chunk), landmark_vectors.get_mut(i)) {
            *slot = f32::from_le_bytes(arr);
        }
    }

    let n_vectors = meta.node_count as usize;
    let landmark_index = crate::dfrr::landmarks::LandmarkIndex::from_bytes(
        &dist_bytes,
        landmark_vectors,
        n_landmarks,
        n_vectors,
        dimension,
    )
    .map_err(|error| SnapshotError::InvalidManifestLayout {
        reason: format!("failed to reconstruct landmark index from snapshot: {error}"),
    })?;

    tracing::debug!(
        n_landmarks,
        n_vectors,
        "restored landmark index from snapshot"
    );
    Ok(Some(landmark_index))
}

fn check_restore_cancelled(
    cancellation: Option<&CancellationToken>,
    stage: &'static str,
) -> Result<(), SnapshotError> {
    if cancellation.is_some_and(CancellationToken::is_cancelled) {
        return Err(SnapshotError::Cancelled { stage });
    }
    Ok(())
}

/// Serialize `BinaryVectors` to raw LE u64 bytes.
fn binary_vectors_to_bytes(bv: &BinaryVectors) -> Vec<u8> {
    let data = bv.flat_data();
    let mut payload = Vec::with_capacity(data.len() * 8);
    for word in data {
        payload.extend_from_slice(&word.to_le_bytes());
    }
    payload
}

/// Deserialize `BinaryVectors` from raw LE u64 bytes.
fn bytes_to_binary_vectors(
    bytes: &[u8],
    dimension: usize,
    words_per_vector: usize,
) -> Result<BinaryVectors, SnapshotError> {
    if !bytes.len().is_multiple_of(8) {
        return Err(SnapshotError::InvalidFileFormat {
            path: PathBuf::from(BINARY_VECTORS_FILE_NAME),
            reason: "binary vectors payload must be a multiple of 8 bytes".to_string(),
        });
    }

    let data: Vec<u64> = bytes
        .chunks_exact(8)
        .map(|chunk| {
            let arr: [u8; 8] = chunk
                .try_into()
                .map_err(|_| SnapshotError::InvalidFileFormat {
                    path: PathBuf::from(BINARY_VECTORS_FILE_NAME),
                    reason: "invalid chunk length".to_string(),
                })?;
            Ok(u64::from_le_bytes(arr))
        })
        .collect::<Result<Vec<_>, SnapshotError>>()?;

    BinaryVectors::from_flat(dimension, words_per_vector, data).map_err(|error| {
        SnapshotError::InvalidManifestLayout {
            reason: format!("failed to reconstruct BinaryVectors: {error}"),
        }
    })
}

/// Reconstruct a `FlatGraph` from an existing snapshot's graph data.
fn reconstruct_graph_from_snapshot(snapshot: &SnapshotFiles) -> Result<FlatGraph, SnapshotError> {
    let raw_u32s = snapshot.graph_as_u32s()?;
    let node_count = usize::try_from(snapshot.manifest.node_count).map_err(|_| {
        SnapshotError::NodeCountOverflow {
            value: snapshot.manifest.node_count as usize,
        }
    })?;
    let level_count = usize::try_from(snapshot.manifest.level_count).map_err(|_| {
        SnapshotError::InvalidManifestLayout {
            reason: "level_count overflows usize".to_string(),
        }
    })?;
    let max_neighbors = snapshot.manifest.max_neighbors;

    let mut graph = FlatGraph::new(
        u8::try_from(level_count).map_err(|_| SnapshotError::InvalidManifestLayout {
            reason: "level_count overflows u8".to_string(),
        })?,
        max_neighbors,
    )?;

    // Add all nodes.
    for _ in 0..node_count {
        graph.add_node()?;
    }

    // Restore adjacency from raw u32 values.
    let stride =
        usize::try_from(max_neighbors).map_err(|_| SnapshotError::InvalidManifestLayout {
            reason: "max_neighbors overflows usize".to_string(),
        })?;

    for level_idx in 0..level_count {
        let level_offset = level_idx * node_count * stride;
        for node_idx in 0..node_count {
            let row_start = level_offset + node_idx * stride;
            for slot in 0..stride {
                let value_idx = row_start + slot;
                let value = raw_u32s.get(value_idx).copied().ok_or_else(|| {
                    SnapshotError::InvalidManifestLayout {
                        reason: format!(
                            "graph adjacency index {value_idx} out of bounds (len={})",
                            raw_u32s.len()
                        ),
                    }
                })?;
                let level =
                    u8::try_from(level_idx).map_err(|_| SnapshotError::InvalidManifestLayout {
                        reason: "level index overflows u8".to_string(),
                    })?;
                let node = crate::types::NodeId::try_from_usize(node_idx).map_err(|e| {
                    SnapshotError::InvalidManifestLayout {
                        reason: format!("invalid node id {node_idx}: {e}"),
                    }
                })?;
                let slot_u32 =
                    u32::try_from(slot).map_err(|_| SnapshotError::InvalidManifestLayout {
                        reason: "slot index overflows u32".to_string(),
                    })?;
                let neighbor = if value == crate::graph::EMPTY_NEIGHBOR {
                    None
                } else {
                    Some(crate::types::NodeId::new(value).map_err(|e| {
                        SnapshotError::InvalidManifestLayout {
                            reason: format!("invalid node id {value}: {e}"),
                        }
                    })?)
                };
                graph
                    .level_mut(level)?
                    .set_neighbor(node, slot_u32, neighbor)?;
            }
        }
    }

    // Restore graph metadata.
    if let Some(max_level) = snapshot.manifest.max_populated_level {
        graph.set_max_populated_level(max_level);
    }
    if let Some(ref entrypoints) = snapshot.manifest.level_entrypoints {
        let typed: Vec<Option<crate::types::NodeId>> = entrypoints
            .iter()
            .map(|opt| {
                opt.map(|v| {
                    crate::types::NodeId::new(v).map_err(|e| SnapshotError::InvalidManifestLayout {
                        reason: format!("invalid entrypoint node id {v}: {e}"),
                    })
                })
                .transpose()
            })
            .collect::<Result<_, _>>()?;
        graph.set_level_entrypoints(typed);
    }

    Ok(graph)
}

/// Reconstruct `Float32Vectors` from a snapshot's vector payload using mmap.
///
/// Instead of copying the entire mmap payload into a heap-allocated `Vec<f32>`,
/// this passes the `MmapBytes` ownership directly to `Float32Vectors::from_mmap`,
/// which reinterprets the mapped bytes as an f32 slice. This saves ~1 GB of heap
/// allocation for a 700K-vector × 384-dimension index.
fn reconstruct_f32_vectors(
    vector_mmap: MmapBytes,
    dimension: usize,
) -> Result<Float32Vectors, SnapshotError> {
    if !vector_mmap.len().is_multiple_of(4) {
        return Err(SnapshotError::InvalidFileFormat {
            path: PathBuf::from(VECTORS_FILE_NAME),
            reason: "f32 vector payload must be a multiple of 4 bytes".to_string(),
        });
    }

    Float32Vectors::from_mmap(vector_mmap, dimension).map_err(|error| {
        SnapshotError::InvalidManifestLayout {
            reason: format!("failed to reconstruct Float32Vectors from mmap: {error}"),
        }
    })
}

/// Validate a CRC32 checksum against file bytes.
fn validate_crc(path: &Path, expected: u32, bytes: &[u8]) -> Result<(), SnapshotError> {
    let found = crc32(bytes);
    if found != expected {
        return Err(SnapshotError::ChecksumMismatch {
            path: path.to_path_buf(),
            expected,
            found,
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_root() -> PathBuf {
        static NEXT_TEMP_ROOT_ID: AtomicU64 = AtomicU64::new(0);

        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let unique_id = NEXT_TEMP_ROOT_ID.fetch_add(1, Ordering::Relaxed);
        tempfile::Builder::new()
            .prefix(&format!(
                "dfrr_hnsw_snapshot_test_{}_{}_{}",
                std::process::id(),
                now,
                unique_id
            ))
            .tempdir()
            .unwrap_or_else(|error| panic!("failed to allocate snapshot test tempdir: {error}"))
            .keep()
    }

    #[test]
    fn p03_m4_09_manifest_roundtrip() -> Result<(), Box<dyn std::error::Error>> {
        let manifest = SnapshotManifest {
            version: DFRR_SNAPSHOT_VERSION,
            dimension: 3,
            node_count: 2,
            max_neighbors: 4,
            level_count: 1,
            vector_count: 2,
            vector_format: VectorStoreFormat::Sq8,
            graph_bytes: 16,
            vector_bytes: 8,
            graph_crc32: 1,
            vector_crc32: 1,
            max_populated_level: Some(0),
            level_entrypoints: Some(vec![Some(1)]),
        };

        let root = temp_root();
        fs::create_dir_all(&root)?;
        let manifest_path = root.join(MANIFEST_FILE_NAME);
        write_manifest(&manifest_path, &manifest)?;
        let loaded = read_manifest(&manifest_path)?;
        assert_eq!(loaded, manifest);
        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn p03_m4_10_snapshot_size_validation_rejects_mismatch()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut graph = FlatGraph::new(1, 4)?;
        graph.add_node()?;
        let vectors = QuantizedVectors::from_f32(&[[1.0_f32, 0.0, -1.0]])?;
        let root = temp_root();
        let manifest = SnapshotManifest {
            version: DFRR_SNAPSHOT_VERSION,
            dimension: 3,
            node_count: 1,
            max_neighbors: 4,
            level_count: 1,
            vector_count: 1,
            vector_format: VectorStoreFormat::Sq8,
            graph_bytes: 16,
            vector_bytes: 3,
            graph_crc32: 1,
            vector_crc32: 1,
            max_populated_level: None,
            level_entrypoints: None,
        };
        write_manifest(&root.join(MANIFEST_FILE_NAME), &manifest)?;
        write_file(&root.join(GRAPH_FILE_NAME), &[0_u8, 1_u8, 2_u8])?;
        write_file(&root.join(VECTORS_FILE_NAME), vectors.snapshot_payload())?;

        let result = SnapshotFiles::open(root);
        assert!(matches!(result, Err(SnapshotError::SizeMismatch { .. })));
        Ok(())
    }

    #[test]
    fn p03_m4_11_manifest_read_defaults_missing_graph_metadata()
    -> Result<(), Box<dyn std::error::Error>> {
        let root = temp_root();
        let manifest_path = root.join(MANIFEST_FILE_NAME);
        let legacy_manifest = serde_json::json!({
            "version": DFRR_SNAPSHOT_VERSION,
            "dimension": 3,
            "nodeCount": 2,
            "maxNeighbors": 4,
            "levelCount": 1,
            "vectorCount": 2,
            "vectorFormat": "sq8",
            "graphBytes": 32,
            "vectorBytes": 6,
            "graphCrc32": 123,
            "vectorCrc32": 456
        });
        write_file(
            &manifest_path,
            &serde_json::to_vec_pretty(&legacy_manifest)?,
        )?;

        let loaded = read_manifest(&manifest_path)?;
        loaded.validate()?;
        assert_eq!(loaded.max_populated_level, None);
        assert_eq!(loaded.level_entrypoints, None);

        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn p03_m4_11_snapshot_roundtrip_with_quantized_vectors()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut graph = FlatGraph::new(2, 4)?;
        let node0 = graph.add_node()?;
        let node1 = graph.add_node()?;
        graph.level_mut(0)?.set_neighbor(node0, 0, Some(node1))?;
        graph.set_max_populated_level(1);
        graph.set_level_entrypoints(vec![Some(node1), Some(node0)]);

        let store = QuantizedVectors::from_f32(&[
            vec![0.1_f32, 0.2_f32, 0.3_f32],
            vec![0.4_f32, 0.5_f32, 0.6_f32],
        ])?;
        let root = temp_root();
        let manifest = write_quantized_snapshot(&root, &graph, &store)?;

        assert_eq!(manifest.version, DFRR_SNAPSHOT_VERSION);
        assert_eq!(manifest.node_count, 2);
        assert_eq!(manifest.max_populated_level, Some(1));
        assert_eq!(
            manifest.level_entrypoints,
            Some(vec![Some(node1.as_u32()), Some(node0.as_u32())])
        );

        let snapshot = SnapshotFiles::open(&root)?;
        assert_eq!(snapshot.manifest.graph_bytes, manifest.graph_bytes);
        assert_eq!(
            snapshot.manifest.max_populated_level,
            manifest.max_populated_level
        );
        assert_eq!(
            snapshot.manifest.level_entrypoints,
            manifest.level_entrypoints
        );
        assert_eq!(snapshot.graph_as_u32s()?.len(), 2 * 2 * 4);
        assert_eq!(
            snapshot.vector_payload().len(),
            manifest.vector_bytes as usize
        );

        fs::remove_dir_all(&root)?;
        Ok(())
    }

    #[test]
    fn p03_m4_12_f32_writer_sets_graph_metadata_in_manifest()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut graph = FlatGraph::new(3, 4)?;
        let node0 = graph.add_node()?;
        let node1 = graph.add_node()?;
        graph.set_max_populated_level(2);
        graph.set_level_entrypoints(vec![Some(node0), None, Some(node1)]);

        let vectors = Float32Vectors::from_f32(&[
            vec![0.1_f32, 0.2_f32, 0.3_f32],
            vec![0.4_f32, 0.5_f32, 0.6_f32],
        ])?;

        let root = temp_root();
        let manifest = write_f32_snapshot(&root, &graph, &vectors)?;
        assert_eq!(manifest.max_populated_level, Some(2));
        assert_eq!(
            manifest.level_entrypoints,
            Some(vec![Some(node0.as_u32()), None, Some(node1.as_u32())])
        );

        let snapshot = SnapshotFiles::open(&root)?;
        assert_eq!(
            snapshot.manifest.max_populated_level,
            manifest.max_populated_level
        );
        assert_eq!(
            snapshot.manifest.level_entrypoints,
            manifest.level_entrypoints
        );

        fs::remove_dir_all(&root)?;
        Ok(())
    }

    #[test]
    fn dfrr_state_roundtrip_preserves_all_components() -> Result<(), Box<dyn std::error::Error>> {
        use crate::build::build_graph;
        use crate::config::DfrrConfig;
        use crate::dfrr::clustering::build_clustered_rank_index;
        use crate::dfrr::rank::QueryRankStrategy;
        use crate::kernel::DfrrReadyState;
        use crate::vectors::{BinaryVectors, Float32Vectors};

        // Build a small DFRR state from 8 random-ish vectors (dim=4).
        let raw_vectors: Vec<Vec<f32>> = vec![
            vec![1.0, 0.0, 0.0, 0.0],
            vec![0.0, 1.0, 0.0, 0.0],
            vec![0.0, 0.0, 1.0, 0.0],
            vec![0.0, 0.0, 0.0, 1.0],
            vec![0.7, 0.7, 0.0, 0.0],
            vec![0.0, 0.7, 0.7, 0.0],
            vec![0.0, 0.0, 0.7, 0.7],
            vec![0.7, 0.0, 0.0, 0.7],
        ];

        let vectors = Float32Vectors::from_f32(&raw_vectors)?;

        // Build binary vectors.
        let bv_slices: Vec<&[f32]> = raw_vectors.iter().map(|v| v.as_slice()).collect();
        let binary_vectors = BinaryVectors::from_f32_vectors(bv_slices.as_slice())?;

        // Build graph with default config (16 levels, 4 neighbors).
        let config = DfrrConfig {
            max_neighbors: 4,
            ..DfrrConfig::default()
        };
        let mut graph = FlatGraph::new(config.max_levels, config.max_neighbors)?;
        let _build_result = build_graph(&mut graph, &vectors, config)?;

        // Build clustered rank index.
        let clustered = build_clustered_rank_index(&vectors, 2)?;

        let node_to_id: Vec<Box<str>> = (0..8)
            .map(|i| format!("node_{i}").into_boxed_str())
            .collect();

        let query_strategy = QueryRankStrategy::StaticCluster {
            cluster_id: clustered.default_cluster,
        };

        let default_cluster = clustered.default_cluster;
        let original_transport_mid = clustered
            .rank_index
            .cluster_transport_table(default_cluster)?
            .normalize(0.5);
        let original_global_rank = clustered.rank_index.global_percentile_rank(0.7)?;

        let vectors = crate::kernel::build_runtime_vectors(
            DfrrVectorRuntimePathKind::SegmentedSourceV1,
            vectors,
            &clustered.rank_index,
        )?;
        let state = DfrrReadyState {
            graph,
            vectors,
            configured_vector_runtime_path: DfrrVectorRuntimePathKind::SegmentedSourceV1,
            resolved_vector_runtime_path: DfrrResolvedVectorRuntimePathKind::SegmentedSourceV1,
            binary_vectors,
            rank_index: clustered.rank_index,
            query_strategy,
            node_to_id,
            pq_bound: None,
            landmark_index: None,
        };
        let identity = DfrrStateIdentity {
            collection_identity: "snapshot-roundtrip".into(),
            state_fingerprint: 42,
            config_fingerprint: DfrrReadyStateConfigFingerprint::new(0xabc),
            node_count: 8,
            dimension: 4,
            requested_vector_runtime_path: DfrrVectorRuntimePathKind::SegmentedSourceV1,
        };

        // Write state to a temp directory (simulating a V2 snapshot dir).
        let v2_dir = temp_root();
        fs::create_dir_all(&v2_dir)?;
        write_dfrr_state(&v2_dir, &state, &identity)?;

        // Verify files exist.
        assert!(dfrr_state_exists(&v2_dir, identity.config_fingerprint));

        // Load it back.
        let loaded = load_dfrr_state(&v2_dir, &identity, None)?;
        let loaded = loaded.expect("should have loaded persisted state");
        let meta =
            load_dfrr_state_metadata(&DfrrStatePaths::new(&v2_dir, identity.config_fingerprint))?;

        // Verify all components match.
        assert_eq!(loaded.node_to_id, state.node_to_id);
        assert_eq!(loaded.query_strategy, state.query_strategy);
        assert_eq!(
            loaded.configured_vector_runtime_path,
            state.configured_vector_runtime_path
        );
        assert_eq!(
            loaded.resolved_vector_runtime_path,
            state.resolved_vector_runtime_path
        );
        assert_eq!(
            meta.search_core_model,
            PersistedSearchCoreModel::SharedPercentileCoreV1
        );
        assert_eq!(
            meta.configured_vector_runtime_path,
            state.configured_vector_runtime_path
        );
        assert_eq!(
            meta.resolved_vector_runtime_path,
            state.resolved_vector_runtime_path
        );
        assert_eq!(loaded.vectors.dimension(), state.vectors.dimension());
        assert_eq!(loaded.vectors.len(), state.vectors.len());
        assert_eq!(
            loaded.binary_vectors.dimension(),
            state.binary_vectors.dimension()
        );
        assert_eq!(loaded.binary_vectors.len(), state.binary_vectors.len());
        assert_eq!(
            loaded.binary_vectors.flat_data(),
            state.binary_vectors.flat_data()
        );

        // Verify graph topology: same node count and level count.
        assert_eq!(loaded.graph.level_count(), state.graph.level_count());

        // Verify we can query the rank index (CDFs were rebuilt on deser).
        let cluster_count = loaded.rank_index.cluster_count();
        assert!(cluster_count > 0, "rank index should have clusters");
        assert!(
            (loaded
                .rank_index
                .cluster_transport_table(default_cluster)?
                .normalize(0.5)
                - original_transport_mid)
                .abs()
                < f32::EPSILON,
            "transport table should survive snapshot roundtrip"
        );
        assert_eq!(
            loaded.rank_index.global_percentile_rank(0.7)?,
            original_global_rank
        );

        fs::remove_dir_all(&v2_dir)?;
        Ok(())
    }

    #[test]
    fn load_dfrr_state_uses_requested_runtime_path() -> Result<(), Box<dyn std::error::Error>> {
        use crate::build::build_graph;
        use crate::config::DfrrConfig;
        use crate::dfrr::clustering::build_clustered_rank_index;
        use crate::dfrr::rank::QueryRankStrategy;
        use crate::kernel::DfrrReadyState;
        use crate::vectors::{BinaryVectors, Float32Vectors};

        let raw_vectors: Vec<Vec<f32>> = vec![
            vec![1.0, 0.0, 0.0, 0.0],
            vec![0.0, 1.0, 0.0, 0.0],
            vec![0.7, 0.7, 0.0, 0.0],
        ];
        let vectors = Float32Vectors::from_f32(&raw_vectors)?;
        let bv_slices: Vec<&[f32]> = raw_vectors.iter().map(Vec::as_slice).collect();
        let binary_vectors = BinaryVectors::from_f32_vectors(bv_slices.as_slice())?;
        let config = DfrrConfig {
            max_neighbors: 4,
            ..DfrrConfig::default()
        };
        let mut graph = FlatGraph::new(config.max_levels, config.max_neighbors)?;
        build_graph(&mut graph, &vectors, config)?;
        let clustered = build_clustered_rank_index(&vectors, 2)?;
        let query_strategy = QueryRankStrategy::StaticCluster {
            cluster_id: clustered.default_cluster,
        };
        let state = DfrrReadyState {
            graph,
            vectors: crate::kernel::DfrrVectorRuntimeStore::Legacy(vectors),
            configured_vector_runtime_path: DfrrVectorRuntimePathKind::LegacyVectorIndexV0,
            resolved_vector_runtime_path: DfrrResolvedVectorRuntimePathKind::LegacyVectorIndexV0,
            binary_vectors,
            rank_index: clustered.rank_index,
            query_strategy,
            node_to_id: vec!["node_0".into(), "node_1".into(), "node_2".into()],
            pq_bound: None,
            landmark_index: None,
        };
        let identity = DfrrStateIdentity {
            collection_identity: "runtime-path-override".into(),
            state_fingerprint: 5150,
            config_fingerprint: DfrrReadyStateConfigFingerprint::new(0x5150),
            node_count: 3,
            dimension: 4,
            requested_vector_runtime_path: DfrrVectorRuntimePathKind::LegacyVectorIndexV0,
        };
        let v2_dir = temp_root();
        fs::create_dir_all(&v2_dir)?;
        write_dfrr_state(&v2_dir, &state, &identity)?;

        let legacy_loaded = load_dfrr_state(&v2_dir, &identity, None)?;
        let legacy_loaded = legacy_loaded.expect("legacy restore should load persisted state");
        assert_eq!(
            legacy_loaded.configured_vector_runtime_path,
            DfrrVectorRuntimePathKind::LegacyVectorIndexV0
        );
        assert_eq!(
            legacy_loaded.resolved_vector_runtime_path,
            DfrrResolvedVectorRuntimePathKind::LegacyVectorIndexV0
        );

        let segmented_identity = DfrrStateIdentity {
            requested_vector_runtime_path: DfrrVectorRuntimePathKind::SegmentedSourceV1,
            ..identity
        };
        let segmented_loaded = load_dfrr_state(&v2_dir, &segmented_identity, None)?;
        let segmented_loaded =
            segmented_loaded.expect("segmented restore should load persisted state");
        assert_eq!(
            segmented_loaded.configured_vector_runtime_path,
            DfrrVectorRuntimePathKind::SegmentedSourceV1
        );
        assert_eq!(
            segmented_loaded.resolved_vector_runtime_path,
            DfrrResolvedVectorRuntimePathKind::SegmentedSourceV1
        );

        fs::remove_dir_all(&v2_dir)?;
        Ok(())
    }

    #[test]
    fn dfrr_state_persists_rank_index_deterministically() -> Result<(), Box<dyn std::error::Error>>
    {
        use crate::build::build_graph;
        use crate::config::DfrrConfig;
        use crate::dfrr::clustering::build_clustered_rank_index;
        use crate::dfrr::rank::QueryRankStrategy;
        use crate::kernel::DfrrReadyState;
        use crate::vectors::{BinaryVectors, Float32Vectors};

        let raw_vectors: Vec<Vec<f32>> = vec![
            vec![1.0, 0.0, 0.0, 0.0],
            vec![0.0, 1.0, 0.0, 0.0],
            vec![0.0, 0.0, 1.0, 0.0],
            vec![0.7, 0.7, 0.0, 0.0],
        ];
        let vectors = Float32Vectors::from_f32(&raw_vectors)?;
        let bv_slices: Vec<&[f32]> = raw_vectors.iter().map(Vec::as_slice).collect();
        let binary_vectors = BinaryVectors::from_f32_vectors(bv_slices.as_slice())?;
        let config = DfrrConfig {
            max_neighbors: 4,
            ..DfrrConfig::default()
        };
        let mut graph_a = FlatGraph::new(config.max_levels, config.max_neighbors)?;
        build_graph(&mut graph_a, &vectors, config)?;
        let clustered = build_clustered_rank_index(&vectors, 2)?;
        let query_strategy = QueryRankStrategy::StaticCluster {
            cluster_id: clustered.default_cluster,
        };
        let state = DfrrReadyState {
            graph: graph_a,
            vectors: crate::kernel::DfrrVectorRuntimeStore::Legacy(vectors),
            configured_vector_runtime_path: DfrrVectorRuntimePathKind::LegacyVectorIndexV0,
            resolved_vector_runtime_path: DfrrResolvedVectorRuntimePathKind::LegacyVectorIndexV0,
            binary_vectors,
            rank_index: clustered.rank_index,
            query_strategy,
            node_to_id: (0..raw_vectors.len())
                .map(|i| format!("node_{i}").into_boxed_str())
                .collect(),
            pq_bound: None,
            landmark_index: None,
        };

        let first_dir = temp_root();
        let second_dir = temp_root();
        fs::create_dir_all(&first_dir)?;
        fs::create_dir_all(&second_dir)?;

        let first_identity = DfrrStateIdentity {
            collection_identity: "deterministic-rank-a".into(),
            state_fingerprint: 11,
            config_fingerprint: DfrrReadyStateConfigFingerprint::new(0x111),
            node_count: 4,
            dimension: 4,
            requested_vector_runtime_path: DfrrVectorRuntimePathKind::LegacyVectorIndexV0,
        };
        let second_identity = DfrrStateIdentity {
            collection_identity: "deterministic-rank-b".into(),
            state_fingerprint: 12,
            config_fingerprint: DfrrReadyStateConfigFingerprint::new(0x222),
            node_count: 4,
            dimension: 4,
            requested_vector_runtime_path: DfrrVectorRuntimePathKind::LegacyVectorIndexV0,
        };

        write_dfrr_state(&first_dir, &state, &first_identity)?;
        write_dfrr_state(&second_dir, &state, &second_identity)?;

        let first_paths = DfrrStatePaths::new(&first_dir, first_identity.config_fingerprint);
        let second_paths = DfrrStatePaths::new(&second_dir, second_identity.config_fingerprint);
        assert_eq!(
            fs::read(&first_paths.rank_index)?,
            fs::read(&second_paths.rank_index)?
        );

        fs::remove_dir_all(&first_dir)?;
        fs::remove_dir_all(&second_dir)?;
        Ok(())
    }

    #[test]
    fn load_dfrr_state_honors_cancellation() -> Result<(), Box<dyn std::error::Error>> {
        let identity = DfrrStateIdentity {
            collection_identity: "cancelled-restore".into(),
            state_fingerprint: 7,
            config_fingerprint: DfrrReadyStateConfigFingerprint::new(0xdef),
            node_count: 1,
            dimension: 2,
            requested_vector_runtime_path: DfrrVectorRuntimePathKind::LegacyVectorIndexV0,
        };
        let v2_dir = temp_root();
        let state_paths = DfrrStatePaths::new(&v2_dir, identity.config_fingerprint);
        let Some(parent) = state_paths.meta.parent() else {
            return Err("expected DFRR state metadata parent directory".into());
        };
        fs::create_dir_all(parent)?;
        fs::write(
            &state_paths.meta,
            br#"{"version":1,"collectionIdentity":"cancelled-restore","stateFingerprint":7,"nodeCount":1,"dimension":2}"#,
        )?;
        let cancellation = CancellationToken::new();
        cancellation.cancel();

        let error = load_dfrr_state(&v2_dir, &identity, Some(&cancellation)).unwrap_err();
        assert!(matches!(error, SnapshotError::Cancelled { .. }));
        Ok(())
    }

    #[test]
    fn load_dfrr_state_rejects_version_mismatch() -> Result<(), Box<dyn std::error::Error>> {
        use crate::build::build_graph;
        use crate::config::DfrrConfig;
        use crate::dfrr::clustering::build_clustered_rank_index;
        use crate::dfrr::rank::QueryRankStrategy;
        use crate::kernel::DfrrReadyState;
        use crate::vectors::{BinaryVectors, Float32Vectors};

        let raw_vectors: Vec<Vec<f32>> = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
        let vectors = Float32Vectors::from_f32(&raw_vectors)?;
        let bv_slices: Vec<&[f32]> = raw_vectors.iter().map(Vec::as_slice).collect();
        let binary_vectors = BinaryVectors::from_f32_vectors(bv_slices.as_slice())?;
        let config = DfrrConfig {
            max_neighbors: 4,
            ..DfrrConfig::default()
        };
        let mut graph = FlatGraph::new(config.max_levels, config.max_neighbors)?;
        let _ = build_graph(&mut graph, &vectors, config)?;
        let clustered = build_clustered_rank_index(&vectors, 1)?;
        let query_strategy = QueryRankStrategy::StaticCluster {
            cluster_id: clustered.default_cluster,
        };
        let state = DfrrReadyState {
            graph,
            vectors: crate::kernel::DfrrVectorRuntimeStore::Legacy(vectors),
            configured_vector_runtime_path: DfrrVectorRuntimePathKind::LegacyVectorIndexV0,
            resolved_vector_runtime_path: DfrrResolvedVectorRuntimePathKind::LegacyVectorIndexV0,
            binary_vectors,
            rank_index: clustered.rank_index,
            query_strategy,
            node_to_id: vec!["node_0".into(), "node_1".into()],
            pq_bound: None,
            landmark_index: None,
        };
        let identity = DfrrStateIdentity {
            collection_identity: "version-mismatch".into(),
            state_fingerprint: 101,
            config_fingerprint: DfrrReadyStateConfigFingerprint::new(0x909),
            node_count: 2,
            dimension: 2,
            requested_vector_runtime_path: DfrrVectorRuntimePathKind::LegacyVectorIndexV0,
        };
        let v2_dir = temp_root();
        fs::create_dir_all(&v2_dir)?;
        write_dfrr_state(&v2_dir, &state, &identity)?;

        let paths = DfrrStatePaths::new(&v2_dir, identity.config_fingerprint);
        let mut meta = load_dfrr_state_metadata(&paths)?;
        meta.version = DFRR_STATE_VERSION - 1;
        fs::write(&paths.meta, serde_json::to_vec_pretty(&meta)?)?;

        let err = load_dfrr_state(&v2_dir, &identity, None)
            .expect_err("version mismatch must fail-fast, not silently return None");
        let msg = err.to_string();
        assert!(
            msg.contains("version mismatch"),
            "error should describe version mismatch, got: {msg}"
        );
        fs::remove_dir_all(&v2_dir)?;
        Ok(())
    }

    #[test]
    fn dfrr_state_namespaces_multiple_config_fingerprints_under_one_generation()
    -> Result<(), Box<dyn std::error::Error>> {
        use crate::build::build_graph;
        use crate::config::DfrrConfig;
        use crate::dfrr::clustering::build_clustered_rank_index;
        use crate::dfrr::rank::QueryRankStrategy;
        use crate::kernel::DfrrReadyState;
        use crate::vectors::{BinaryVectors, Float32Vectors};

        let raw_vectors: Vec<Vec<f32>> = vec![
            vec![1.0, 0.0, 0.0, 0.0],
            vec![0.0, 1.0, 0.0, 0.0],
            vec![0.0, 0.0, 1.0, 0.0],
            vec![0.0, 0.0, 0.0, 1.0],
        ];
        let vectors = Float32Vectors::from_f32(&raw_vectors)?;
        let bv_slices: Vec<&[f32]> = raw_vectors.iter().map(Vec::as_slice).collect();
        let binary_vectors = BinaryVectors::from_f32_vectors(bv_slices.as_slice())?;
        let config = DfrrConfig {
            max_neighbors: 4,
            ..DfrrConfig::default()
        };
        let mut graph = FlatGraph::new(config.max_levels, config.max_neighbors)?;
        let _ = build_graph(&mut graph, &vectors, config)?;
        let clustered = build_clustered_rank_index(&vectors, 2)?;
        let query_strategy = QueryRankStrategy::StaticCluster {
            cluster_id: clustered.default_cluster,
        };

        let state = DfrrReadyState {
            graph,
            vectors: crate::kernel::DfrrVectorRuntimeStore::Legacy(vectors),
            configured_vector_runtime_path: DfrrVectorRuntimePathKind::LegacyVectorIndexV0,
            resolved_vector_runtime_path: DfrrResolvedVectorRuntimePathKind::LegacyVectorIndexV0,
            binary_vectors,
            rank_index: clustered.rank_index,
            query_strategy,
            node_to_id: (0..raw_vectors.len())
                .map(|i| format!("node_{i}").into_boxed_str())
                .collect(),
            pq_bound: None,
            landmark_index: None,
        };
        let v2_dir = temp_root();
        fs::create_dir_all(&v2_dir)?;
        let first = DfrrStateIdentity {
            collection_identity: "config-a".into(),
            state_fingerprint: 99,
            config_fingerprint: DfrrReadyStateConfigFingerprint::new(0xaaa),
            node_count: 4,
            dimension: 4,
            requested_vector_runtime_path: DfrrVectorRuntimePathKind::LegacyVectorIndexV0,
        };
        let second = DfrrStateIdentity {
            collection_identity: "config-a".into(),
            state_fingerprint: 99,
            config_fingerprint: DfrrReadyStateConfigFingerprint::new(0xbbb),
            node_count: 4,
            dimension: 4,
            requested_vector_runtime_path: DfrrVectorRuntimePathKind::LegacyVectorIndexV0,
        };

        write_dfrr_state(&v2_dir, &state, &first)?;
        write_dfrr_state(&v2_dir, &state, &second)?;

        assert!(dfrr_state_exists(&v2_dir, first.config_fingerprint));
        assert!(dfrr_state_exists(&v2_dir, second.config_fingerprint));
        let first_root = DfrrStatePaths::new(&v2_dir, first.config_fingerprint);
        let second_root = DfrrStatePaths::new(&v2_dir, second.config_fingerprint);
        assert_ne!(first_root.meta, second_root.meta);
        assert!(load_dfrr_state(&v2_dir, &first, None)?.is_some());
        assert!(load_dfrr_state(&v2_dir, &second, None)?.is_some());

        fs::remove_dir_all(&v2_dir)?;
        Ok(())
    }
}
