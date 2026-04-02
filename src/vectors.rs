//! Vector storage abstractions for DFRR experimental milestones.
//!
//! Backing arrays stay contiguous (`Vec<u8>` / `Vec<f32>`) and are accessed through
//! checked, row-indexed arithmetic so callers get stable cache behavior and typed errors.

use crate::errors::VectorStoreError;
use crate::mmap::MmapBytes;
use crate::types::{NodeId, SegmentId};
use semantic_code_vector::{QuantizationParams, Quantizer, quantize_f32_to_u8};
use serde::{Deserialize, Serialize};
use std::mem::align_of;
use std::ops::Range;

/// On-disk/view representation for vector payloads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum VectorStoreFormat {
    /// Per-dimension scalar quantized vectors (`u8`) with side-car params.
    Sq8,
    /// Native in-memory `f32` vectors.
    F32,
}

/// Portable metadata for serialized stores.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VectorStoreMetadata {
    /// Data layout used by this store.
    pub format: VectorStoreFormat,
    /// Number of dimensions per vector.
    pub dimension: u32,
    /// Total number of vectors stored.
    pub vector_count: u32,
    /// Total bytes in the flattened payload.
    pub payload_bytes: u64,
}

/// Shared vector payload access abstraction.
#[derive(Debug, Clone, PartialEq)]
pub enum StoredVectorSlice<'a> {
    /// Quantized payload.
    U8(&'a [u8]),
    /// Native payload.
    F32(&'a [f32]),
}

/// Core vector store abstraction used by future DFRR stages.
pub trait VectorStore {
    /// Vector count in this store.
    fn len(&self) -> usize;
    /// Whether this store currently has no vectors.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// Vector dimension for every stored vector.
    fn dimension(&self) -> usize;
    /// Borrow raw row storage for one node.
    fn vector_slice(&self, node: NodeId) -> Result<StoredVectorSlice<'_>, VectorStoreError>;
    /// Dequantize into the provided output buffer for scoring and distance paths.
    fn dequantize_into(&self, node: NodeId, output: &mut [f32]) -> Result<(), VectorStoreError>;

    /// Issue a software prefetch hint for the vector data of `node`.
    ///
    /// Default implementation is a no-op. Concrete stores with contiguous memory
    /// layouts can override this to prefetch the first cache line of the node's
    /// vector, hiding DRAM latency during graph traversal.
    fn prefetch_node(&self, _node: NodeId) {
        // No-op by default — stores that cannot compute a stable pointer
        // (e.g., compressed or disk-backed) should not override this.
    }
}

/// Quantized storage (`u8` payload) with per-dimension scale/zero metadata.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct QuantizedVectors {
    dimension: usize,
    quantized: Vec<u8>,
    params: QuantizationParams,
}

impl QuantizedVectors {
    /// Create a quantized store from a dense dataset.
    pub fn from_f32<T>(vectors: &[T]) -> Result<Self, VectorStoreError>
    where
        T: AsRef<[f32]>,
    {
        let quantizer = Quantizer::from_dataset(vectors)?;
        let quantized_payload = quantizer.quantize_batch(vectors)?;
        let dimension = quantizer.params().dimension();
        Ok(Self {
            dimension,
            quantized: quantized_payload,
            params: quantizer.params().clone(),
        })
    }

    /// Optional constructor stub for memory-mapped vector payloads.
    pub fn from_mmap_backed(_path: impl AsRef<std::path::Path>) -> Result<Self, VectorStoreError> {
        Err(VectorStoreError::UnsupportedBackend {
            operation: "from_mmap_backed",
        })
    }

    /// Number of vectors in this store.
    #[must_use]
    pub const fn vector_count(&self) -> usize {
        if self.dimension == 0 {
            return 0;
        }

        self.quantized.len() / self.dimension
    }

    /// Flattened payload capacity in bytes.
    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.quantized.capacity()
    }

    /// Borrow this store's quantization parameters.
    #[must_use]
    pub const fn quantization_params(&self) -> &QuantizationParams {
        &self.params
    }

    /// Return structured metadata for serialization and checkpoints.
    pub fn metadata(&self) -> Result<VectorStoreMetadata, VectorStoreError> {
        let vector_count = self.vector_count_u32()?;
        let dimension = u32::try_from(self.dimension).map_err(|_| {
            VectorStoreError::DimensionConversionOverflow {
                value: self.dimension,
            }
        })?;
        Ok(VectorStoreMetadata {
            format: VectorStoreFormat::Sq8,
            dimension,
            vector_count,
            payload_bytes: self.quantized.len() as u64,
        })
    }

    /// Borrow raw quantized payload bytes for snapshot persistence.
    #[must_use]
    pub fn snapshot_payload(&self) -> &[u8] {
        &self.quantized
    }

    /// Append one vector to the store by quantizing with existing params.
    pub fn add_vector(&mut self, vector: &[f32]) -> Result<NodeId, VectorStoreError> {
        if vector.len() != self.dimension {
            return Err(VectorStoreError::VectorLengthMismatch {
                expected: self.dimension,
                found: vector.len(),
            });
        }

        let node = NodeId::try_from_usize(self.vector_count())?;
        let raw = quantize_scalar_vector(vector, &self.params)?;
        self.quantized.extend_from_slice(&raw);
        Ok(node)
    }

    /// Borrow one quantized vector by node index.
    pub fn vector_slice_u8(&self, node: NodeId) -> Result<&[u8], VectorStoreError> {
        let row = self.vector_row_range(node)?;
        self.quantized
            .get(row)
            .ok_or(VectorStoreError::InvalidNodeIndex {
                node: node.as_u32(),
                vector_count: self.vector_count_u32()?,
            })
    }

    fn vector_count_u32(&self) -> Result<u32, VectorStoreError> {
        self.vector_count().try_into().map_err(|_| {
            VectorStoreError::VectorCountConversionOverflow {
                value: self.vector_count(),
            }
        })
    }

    fn vector_row_range(&self, node: NodeId) -> Result<Range<usize>, VectorStoreError> {
        let node_index = self.validate_node(node)?;
        let start = node_index.checked_mul(self.dimension).ok_or(
            VectorStoreError::IndexArithmeticOverflow {
                node: node.as_u32(),
                dimension: self.dimension,
            },
        )?;
        let end =
            start
                .checked_add(self.dimension)
                .ok_or(VectorStoreError::IndexArithmeticOverflow {
                    node: node.as_u32(),
                    dimension: self.dimension,
                })?;

        Ok(start..end)
    }

    fn validate_node(&self, node: NodeId) -> Result<usize, VectorStoreError> {
        let node_index = node.try_to_usize()?;
        if node_index >= self.vector_count() {
            return Err(VectorStoreError::InvalidNodeIndex {
                node: node.as_u32(),
                vector_count: self.vector_count_u32()?,
            });
        }

        Ok(node_index)
    }
}

impl VectorStore for QuantizedVectors {
    fn len(&self) -> usize {
        self.vector_count()
    }

    fn dimension(&self) -> usize {
        self.dimension
    }

    fn vector_slice(&self, node: NodeId) -> Result<StoredVectorSlice<'_>, VectorStoreError> {
        self.vector_slice_u8(node).map(StoredVectorSlice::U8)
    }

    fn dequantize_into(&self, node: NodeId, output: &mut [f32]) -> Result<(), VectorStoreError> {
        if output.len() != self.dimension {
            return Err(VectorStoreError::VectorLengthMismatch {
                expected: self.dimension,
                found: output.len(),
            });
        }

        let raw = self.vector_slice_u8(node)?;
        if raw.len() != output.len() {
            return Err(VectorStoreError::VectorLengthMismatch {
                expected: output.len(),
                found: raw.len(),
            });
        }
        dequantize_vector(raw, self.params.scales(), self.params.zeros(), output);
        Ok(())
    }
}

/// Internal storage backend for [`Float32Vectors`].
///
/// `Owned` keeps a heap-allocated `Vec<f32>` (mutable, cloneable, serializable).
/// `Mapped` borrows a read-only memory-mapped region, avoiding ~1 GB of heap
/// allocation for large indices (e.g. 700K vectors × 384 dimensions).
enum VectorStorage {
    /// Heap-allocated dense storage (mutable path: build, reorder).
    Owned(Vec<f32>),
    /// Read-only memory-mapped f32 payload (restore-from-snapshot path).
    ///
    /// The `MmapBytes` contains the raw little-endian f32 bytes written by
    /// `write_f32_snapshot`. Little-endian targets reinterpret them directly;
    /// big-endian targets decode them during construction and store them in
    /// owned native-endian memory instead.
    Mapped {
        /// Memory-mapped backing store.
        mmap: MmapBytes,
        /// Pre-validated f32 slice length (mmap byte length / 4).
        float_count: usize,
    },
}

impl std::fmt::Debug for VectorStorage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Owned(v) => f.debug_tuple("Owned").field(&v.len()).finish(),
            Self::Mapped { float_count, .. } => f.debug_tuple("Mapped").field(float_count).finish(),
        }
    }
}

/// Native float vectors in dense, contiguous storage.
///
/// Supports two backends: heap-allocated `Vec<f32>` (for build/reorder paths)
/// and read-only memory-mapped I/O (for snapshot restore, saving ~1 GB for
/// large indices). The backend is internal; all public API methods work
/// identically regardless of storage.
pub struct Float32Vectors {
    dimension: usize,
    /// Cached vector count (needed for the mmap path where we cannot derive
    /// count from `Vec::len()`).
    count: usize,
    storage: VectorStorage,
}

impl std::fmt::Debug for Float32Vectors {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Float32Vectors")
            .field("dimension", &self.dimension)
            .field("count", &self.count)
            .field("storage", &self.storage)
            .finish()
    }
}

impl Clone for Float32Vectors {
    fn clone(&self) -> Self {
        // Both backends clone into Owned: Mapped materializes the f32 slice
        // into a heap Vec. This is correct because clone is only used in the
        // build path (staging → building transition) where mutation is needed.
        let flat = self.as_f32_slice().to_vec();
        Self {
            dimension: self.dimension,
            count: self.count,
            storage: VectorStorage::Owned(flat),
        }
    }
}

impl PartialEq for Float32Vectors {
    fn eq(&self, other: &Self) -> bool {
        self.dimension == other.dimension
            && self.count == other.count
            && self.as_f32_slice() == other.as_f32_slice()
    }
}

impl Serialize for Float32Vectors {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        let mut state = serializer.serialize_struct("Float32Vectors", 2)?;
        state.serialize_field("dimension", &self.dimension)?;
        state.serialize_field("vectors", self.as_f32_slice())?;
        state.end()
    }
}

impl<'de> Deserialize<'de> for Float32Vectors {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        struct Raw {
            dimension: usize,
            vectors: Vec<f32>,
        }
        let raw = Raw::deserialize(deserializer)?;
        let count = if raw.dimension == 0 {
            0
        } else if raw.vectors.len().is_multiple_of(raw.dimension) {
            raw.vectors.len() / raw.dimension
        } else {
            return Err(serde::de::Error::custom(
                "vectors length is not a multiple of dimension",
            ));
        };
        Ok(Self {
            dimension: raw.dimension,
            count,
            storage: VectorStorage::Owned(raw.vectors),
        })
    }
}

impl Float32Vectors {
    /// Build from dense vectors with strict dimension matching.
    pub fn from_f32<T>(vectors: &[T]) -> Result<Self, VectorStoreError>
    where
        T: AsRef<[f32]>,
    {
        let dimension = vectors.first().map_or(0usize, |first| first.as_ref().len());
        let mut flat = Vec::new();
        let total =
            vectors
                .len()
                .checked_mul(dimension)
                .ok_or(VectorStoreError::CapacityOverflow {
                    vectors: vectors.len(),
                    dimension,
                })?;
        flat.reserve(total);

        for vector in vectors {
            let values = vector.as_ref();
            if values.len() != dimension {
                return Err(VectorStoreError::VectorLengthMismatch {
                    expected: dimension,
                    found: values.len(),
                });
            }
            flat.extend_from_slice(values);
        }

        let count = vectors.len();
        Ok(Self {
            dimension,
            count,
            storage: VectorStorage::Owned(flat),
        })
    }

    /// Construct from a memory-mapped f32 vector payload.
    ///
    /// The mmap must contain `count × dimension` little-endian f32 values
    /// written contiguously (the format produced by `write_f32_snapshot`).
    ///
    /// # Alignment
    ///
    /// Memory-mapped regions are page-aligned by the OS (page size >= 4096),
    /// which satisfies f32's 4-byte alignment requirement. This is validated
    /// at construction time.
    pub fn from_mmap(mmap: MmapBytes, dimension: usize) -> Result<Self, VectorStoreError> {
        let bytes = mmap.as_slice();

        // Validate byte length is a multiple of 4 (f32 size).
        if !bytes.len().is_multiple_of(4) {
            return Err(VectorStoreError::MmapAlignment {
                kind: "byte length not a multiple of 4 (f32 size)",
                got: bytes.len(),
                required: 4,
            });
        }

        // Validate pointer alignment for f32 (4-byte aligned).
        let ptr = bytes.as_ptr();
        if !(ptr as usize).is_multiple_of(align_of::<f32>()) {
            return Err(VectorStoreError::MmapAlignment {
                kind: "base pointer not aligned to f32 boundary",
                got: ptr as usize % align_of::<f32>(),
                required: align_of::<f32>(),
            });
        }

        let float_count = bytes.len() / 4;

        // Validate dimension consistency.
        let count = if dimension == 0 {
            if float_count != 0 {
                return Err(VectorStoreError::MmapAlignment {
                    kind: "dimension is 0 but mmap contains data",
                    got: float_count,
                    required: 0,
                });
            }
            0
        } else if !float_count.is_multiple_of(dimension) {
            return Err(VectorStoreError::VectorLengthMismatch {
                expected: dimension,
                found: float_count % dimension,
            });
        } else {
            float_count / dimension
        };

        Ok(Self::from_validated_mmap(
            mmap,
            float_count,
            dimension,
            count,
        ))
    }

    #[cfg(target_endian = "little")]
    const fn from_validated_mmap(
        mmap: MmapBytes,
        float_count: usize,
        dimension: usize,
        count: usize,
    ) -> Self {
        Self {
            dimension,
            count,
            storage: VectorStorage::Mapped { mmap, float_count },
        }
    }

    #[cfg(target_endian = "big")]
    fn from_validated_mmap(
        mmap: MmapBytes,
        float_count: usize,
        dimension: usize,
        count: usize,
    ) -> Self {
        let vectors = Self::decode_le_f32_bytes(mmap.as_slice(), float_count);
        Self {
            dimension,
            count,
            storage: VectorStorage::Owned(vectors),
        }
    }

    #[cfg(any(test, target_endian = "big"))]
    fn decode_le_f32_bytes(bytes: &[u8], float_count: usize) -> Vec<f32> {
        let mut vectors = Vec::with_capacity(float_count);
        for chunk in bytes.chunks_exact(4) {
            vectors.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        vectors
    }

    /// Append one vector.
    ///
    /// Only supported on the `Owned` (heap-allocated) backend.
    pub fn add_vector(&mut self, vector: &[f32]) -> Result<NodeId, VectorStoreError> {
        if vector.len() != self.dimension {
            return Err(VectorStoreError::VectorLengthMismatch {
                expected: self.dimension,
                found: vector.len(),
            });
        }

        let owned = match &mut self.storage {
            VectorStorage::Owned(v) => v,
            VectorStorage::Mapped { .. } => {
                return Err(VectorStoreError::ReadOnlyBackend {
                    operation: "add_vector",
                });
            },
        };

        let node = NodeId::try_from_usize(self.count)?;
        owned.extend_from_slice(vector);
        self.count += 1;
        Ok(node)
    }

    /// Return structured metadata for serialization and checkpoints.
    pub fn metadata(&self) -> Result<VectorStoreMetadata, VectorStoreError> {
        let vector_count = self.len_u32()?;
        let dimension = u32::try_from(self.dimension).map_err(|_| {
            VectorStoreError::DimensionConversionOverflow {
                value: self.dimension,
            }
        })?;
        let total_floats = self.as_f32_slice().len();
        Ok(VectorStoreMetadata {
            format: VectorStoreFormat::F32,
            dimension,
            vector_count,
            payload_bytes: (total_floats * 4) as u64,
        })
    }

    /// Return contiguous payload bytes encoded as little-endian f32 for snapshots.
    ///
    /// For the `Owned` backend, this converts each f32 to LE bytes.
    /// For the `Mapped` backend, the mmap already stores LE bytes, so this
    /// returns a copy of the raw mmap bytes.
    #[must_use]
    pub fn snapshot_payload(&self) -> Vec<u8> {
        match &self.storage {
            VectorStorage::Owned(vectors) => {
                let mut payload = Vec::with_capacity(vectors.len() * 4);
                for value in vectors {
                    payload.extend_from_slice(&value.to_le_bytes());
                }
                payload
            },
            VectorStorage::Mapped { mmap, .. } => {
                // The mmap already contains the raw LE f32 bytes.
                mmap.as_slice().to_vec()
            },
        }
    }

    /// Borrow the contiguous flat buffer of all vectors (dimension × count f32 values).
    #[must_use]
    pub fn flat_buffer(&self) -> &[f32] {
        self.as_f32_slice()
    }

    /// Construct from a pre-built flat buffer and known dimension.
    ///
    /// Returns an error when the buffer length is not a clean multiple of `dimension`.
    pub fn from_flat(dimension: usize, vectors: Vec<f32>) -> Result<Self, VectorStoreError> {
        if dimension == 0 {
            return Ok(Self {
                dimension: 0,
                count: 0,
                storage: VectorStorage::Owned(Vec::new()),
            });
        }
        if !vectors.len().is_multiple_of(dimension) {
            return Err(VectorStoreError::VectorLengthMismatch {
                expected: dimension,
                found: vectors.len() % dimension,
            });
        }
        let count = vectors.len() / dimension;
        Ok(Self {
            dimension,
            count,
            storage: VectorStorage::Owned(vectors),
        })
    }

    /// Borrow the entire f32 payload as a contiguous slice, regardless of backend.
    #[expect(
        unsafe_code,
        clippy::cast_ptr_alignment,
        reason = "alignment validated in from_mmap(): mmap pointer is page-aligned (>= 4096 bytes) which satisfies f32's 4-byte requirement"
    )]
    fn as_f32_slice(&self) -> &[f32] {
        match &self.storage {
            VectorStorage::Owned(v) => v.as_slice(),
            VectorStorage::Mapped { mmap, float_count } => {
                let bytes = mmap.as_slice();
                if bytes.is_empty() {
                    return &[];
                }
                // SAFETY:
                // - Alignment: mmap regions are page-aligned by the OS.
                //   Page size is >= 4096 on all supported platforms, which
                //   satisfies f32's 4-byte alignment requirement. This was
                //   validated in `from_mmap()`.
                // - Length: `float_count` was computed as `bytes.len() / 4`
                //   after verifying `bytes.len() % 4 == 0` in `from_mmap()`.
                // - Lifetime: the returned slice borrows `self`, which owns
                //   the `MmapBytes`. The mmap stays mapped for the lifetime
                //   of `self` (RAII unmapped on drop).

                // - Content: `VectorStorage::Mapped` is only constructed on
                //   little-endian targets, so the little-endian snapshot bytes
                //   match native `f32` layout.
                unsafe { std::slice::from_raw_parts(bytes.as_ptr().cast::<f32>(), *float_count) }
            },
        }
    }

    fn vector_slice_f32(&self, node: NodeId) -> Result<&[f32], VectorStoreError> {
        let node_index = self.validate_node(node)?;
        let start = node_index.checked_mul(self.dimension).ok_or(
            VectorStoreError::IndexArithmeticOverflow {
                node: node.as_u32(),
                dimension: self.dimension,
            },
        )?;
        let end =
            start
                .checked_add(self.dimension)
                .ok_or(VectorStoreError::IndexArithmeticOverflow {
                    node: node.as_u32(),
                    dimension: self.dimension,
                })?;

        self.as_f32_slice()
            .get(start..end)
            .ok_or(VectorStoreError::InvalidNodeIndex {
                node: node.as_u32(),
                vector_count: self.len_u32()?,
            })
    }

    fn len_u32(&self) -> Result<u32, VectorStoreError> {
        self.count
            .try_into()
            .map_err(|_| VectorStoreError::VectorCountConversionOverflow { value: self.count })
    }

    fn validate_node(&self, node: NodeId) -> Result<usize, VectorStoreError> {
        let node_index = node.try_to_usize()?;
        if node_index >= self.count {
            return Err(VectorStoreError::InvalidNodeIndex {
                node: node.as_u32(),
                vector_count: self.len_u32()?,
            });
        }
        Ok(node_index)
    }
}

impl VectorStore for Float32Vectors {
    fn len(&self) -> usize {
        self.count
    }

    fn dimension(&self) -> usize {
        self.dimension
    }

    fn vector_slice(&self, node: NodeId) -> Result<StoredVectorSlice<'_>, VectorStoreError> {
        self.vector_slice_f32(node).map(StoredVectorSlice::F32)
    }

    fn dequantize_into(&self, node: NodeId, output: &mut [f32]) -> Result<(), VectorStoreError> {
        if output.len() != self.dimension {
            return Err(VectorStoreError::VectorLengthMismatch {
                expected: self.dimension,
                found: output.len(),
            });
        }

        let raw = self.vector_slice_f32(node)?;
        output.copy_from_slice(raw);
        Ok(())
    }

    fn prefetch_node(&self, node: NodeId) {
        let node_index = node.as_u32() as usize;
        if node_index >= self.count || self.dimension == 0 {
            return;
        }
        // Prefetch the first cache line of this node's vector data.
        // The full vector spans dim × 4 bytes (e.g., 384 × 4 = 1,536 bytes),
        // but prefetching the first 64-byte cache line is enough to trigger the
        // hardware's sequential prefetcher for the rest.
        let byte_offset = node_index.wrapping_mul(self.dimension);
        if let Some(element) = self.as_f32_slice().get(byte_offset) {
            let ptr: *const u8 = std::ptr::from_ref(element).cast::<u8>();
            crate::dfrr::prefetch::prefetch_read_data(ptr);
        }
    }
}

/// Explicit compatibility adapter for the deprecated contiguous float runtime.
///
/// This keeps the legacy path named and isolated while the segmented runtime
/// path is introduced incrementally in follow-on commits.
#[derive(Debug, Clone, Copy)]
pub struct LegacyContiguousVectorStore<'a> {
    inner: &'a Float32Vectors,
}

impl<'a> LegacyContiguousVectorStore<'a> {
    /// Wrap the legacy contiguous float store.
    #[must_use]
    pub const fn new(inner: &'a Float32Vectors) -> Self {
        Self { inner }
    }

    /// Borrow the wrapped float store.
    #[must_use]
    pub const fn as_inner(self) -> &'a Float32Vectors {
        self.inner
    }
}

impl VectorStore for LegacyContiguousVectorStore<'_> {
    fn len(&self) -> usize {
        self.inner.len()
    }

    fn dimension(&self) -> usize {
        self.inner.dimension()
    }

    fn vector_slice(&self, node: NodeId) -> Result<StoredVectorSlice<'_>, VectorStoreError> {
        self.inner.vector_slice(node)
    }

    fn dequantize_into(&self, node: NodeId, output: &mut [f32]) -> Result<(), VectorStoreError> {
        self.inner.dequantize_into(node, output)
    }

    fn prefetch_node(&self, node: NodeId) {
        self.inner.prefetch_node(node);
    }
}

/// Logical node-to-physical segment address mapping.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NodeVectorAddress {
    /// Physical segment that stores this node's vector row.
    pub segment_id: SegmentId,
    /// Zero-based row offset inside the segment.
    pub row_offset: u32,
}

/// One physical segment in the future segmented float runtime.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Float32SegmentLayout {
    /// Stable physical segment id.
    pub segment_id: SegmentId,
    /// Number of rows stored in this segment.
    pub row_count: u32,
    /// Byte offset of this segment payload in the backing file.
    pub byte_offset: u64,
    /// Byte length of this segment payload.
    pub byte_length: u64,
}

impl Float32SegmentLayout {
    /// Expected byte length for a dense `f32` segment payload.
    pub fn expected_byte_length(self, dimension: usize) -> Result<u64, VectorStoreError> {
        let dimension_u64 = u64::try_from(dimension)
            .map_err(|_| VectorStoreError::DimensionConversionOverflow { value: dimension })?;
        u64::from(self.row_count)
            .checked_mul(dimension_u64)
            .and_then(|value| value.checked_mul(4))
            .ok_or_else(|| VectorStoreError::CapacityOverflow {
                vectors: usize::try_from(self.row_count).unwrap_or(usize::MAX),
                dimension,
            })
    }

    /// Validate the segment's declared dense-f32 geometry.
    pub fn validate(self, dimension: usize) -> Result<(), VectorStoreError> {
        if self.row_count == 0 {
            return Err(VectorStoreError::InvalidSegmentLayout {
                segment_id: self.segment_id.as_u32(),
                reason: "row_count must be greater than zero",
            });
        }
        let expected = self.expected_byte_length(dimension)?;
        if self.byte_length != expected {
            return Err(VectorStoreError::InvalidSegmentLayout {
                segment_id: self.segment_id.as_u32(),
                reason: "byte_length does not match row_count × dimension × sizeof(f32)",
            });
        }
        Ok(())
    }
}

/// Typed manifest for segmented float residency.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SegmentedFloat32Manifest {
    /// Shared vector dimension across all segments.
    pub dimension: u32,
    /// Logical node-to-segment address table. Index `i` corresponds to `NodeId(i)`.
    pub addresses: Vec<NodeVectorAddress>,
    /// Physical segment layouts declared for the runtime.
    pub segments: Vec<Float32SegmentLayout>,
}

impl SegmentedFloat32Manifest {
    /// Validate the manifest geometry for the provided logical node count.
    pub fn validate_for_nodes(&self, node_count: usize) -> Result<(), VectorStoreError> {
        if self.addresses.len() != node_count {
            return Err(VectorStoreError::SegmentAddressCountMismatch {
                expected: node_count,
                found: self.addresses.len(),
            });
        }

        let dimension = usize::try_from(self.dimension).map_err(|_| {
            VectorStoreError::DimensionConversionOverflow {
                value: self.dimension as usize,
            }
        })?;
        if dimension == 0 && (!self.addresses.is_empty() || !self.segments.is_empty()) {
            return Err(VectorStoreError::VectorLengthMismatch {
                expected: 1,
                found: 0,
            });
        }

        let mut segment_rows = std::collections::BTreeMap::<SegmentId, u32>::new();
        let mut prev_end = 0_u64;
        for segment in &self.segments {
            segment.validate(dimension)?;
            if segment.byte_offset < prev_end {
                return Err(VectorStoreError::InvalidSegmentLayout {
                    segment_id: segment.segment_id.as_u32(),
                    reason: "segment byte ranges must be monotonic and non-overlapping",
                });
            }
            prev_end = segment.byte_offset.checked_add(segment.byte_length).ok_or(
                VectorStoreError::InvalidSegmentLayout {
                    segment_id: segment.segment_id.as_u32(),
                    reason: "segment byte range overflowed u64",
                },
            )?;
            if segment_rows
                .insert(segment.segment_id, segment.row_count)
                .is_some()
            {
                return Err(VectorStoreError::InvalidSegmentLayout {
                    segment_id: segment.segment_id.as_u32(),
                    reason: "duplicate segment_id in manifest",
                });
            }
        }

        for (node_index, address) in self.addresses.iter().copied().enumerate() {
            let Some(&segment_row_count) = segment_rows.get(&address.segment_id) else {
                return Err(VectorStoreError::InvalidSegmentLayout {
                    segment_id: address.segment_id.as_u32(),
                    reason: "address references an unknown segment_id",
                });
            };
            if address.row_offset >= segment_row_count {
                let node = NodeId::try_from_usize(node_index)?;
                return Err(VectorStoreError::SegmentAddressOutOfBounds {
                    node: node.as_u32(),
                    segment_id: address.segment_id.as_u32(),
                    row_offset: address.row_offset,
                    segment_rows: segment_row_count,
                });
            }
        }

        Ok(())
    }
}

/// Segmented float storage keyed by logical `NodeId`.
///
/// This keeps logical node order stable while allowing physical vector rows to
/// live in separate segment buffers. The first implementation uses owned
/// `Vec<f32>` segment payloads; later commits can add mmap-backed segments
/// without changing the manifest/addressing contract.
#[derive(Debug, Clone, PartialEq)]
pub struct SegmentedFloatVectors {
    dimension: usize,
    count: usize,
    manifest: SegmentedFloat32Manifest,
    segment_lookup: std::collections::BTreeMap<SegmentId, usize>,
    segments: Vec<Vec<f32>>,
}

impl SegmentedFloatVectors {
    /// Build segmented float storage from a validated manifest and owned segment payloads.
    pub fn from_manifest_and_segments(
        manifest: SegmentedFloat32Manifest,
        segments: Vec<Vec<f32>>,
    ) -> Result<Self, VectorStoreError> {
        let count = manifest.addresses.len();
        manifest.validate_for_nodes(count)?;
        if manifest.segments.len() != segments.len() {
            return Err(VectorStoreError::VectorLengthMismatch {
                expected: manifest.segments.len(),
                found: segments.len(),
            });
        }

        let dimension = usize::try_from(manifest.dimension).map_err(|_| {
            VectorStoreError::DimensionConversionOverflow {
                value: manifest.dimension as usize,
            }
        })?;
        let mut segment_lookup = std::collections::BTreeMap::new();
        for (segment_index, (layout, payload)) in
            manifest.segments.iter().zip(&segments).enumerate()
        {
            let expected_floats = usize::try_from(layout.row_count)
                .ok()
                .and_then(|rows| rows.checked_mul(dimension))
                .ok_or_else(|| VectorStoreError::CapacityOverflow {
                    vectors: usize::try_from(layout.row_count).unwrap_or(usize::MAX),
                    dimension,
                })?;
            if payload.len() != expected_floats {
                return Err(VectorStoreError::InvalidSegmentLayout {
                    segment_id: layout.segment_id.as_u32(),
                    reason: "segment payload length does not match row_count × dimension",
                });
            }
            segment_lookup.insert(layout.segment_id, segment_index);
        }

        Ok(Self {
            dimension,
            count,
            manifest,
            segment_lookup,
            segments,
        })
    }

    fn checked_capacity_error(
        vectors: usize,
        dimension: usize,
    ) -> impl FnOnce() -> VectorStoreError {
        move || VectorStoreError::CapacityOverflow { vectors, dimension }
    }

    fn total_rows_for_segments(
        segment_row_counts: &[usize],
        expected_count: usize,
        dimension: usize,
    ) -> Result<usize, VectorStoreError> {
        segment_row_counts.iter().try_fold(0_usize, |acc, &count| {
            acc.checked_add(count)
                .ok_or_else(Self::checked_capacity_error(expected_count, dimension))
        })
    }

    fn legacy_segment_payload(
        vectors: &Float32Vectors,
        next_row: usize,
        row_count: usize,
        expected_count: usize,
    ) -> Result<Vec<f32>, VectorStoreError> {
        let dimension = vectors.dimension();
        let start = next_row
            .checked_mul(dimension)
            .ok_or_else(Self::checked_capacity_error(expected_count, dimension))?;
        let row_floats = row_count
            .checked_mul(dimension)
            .ok_or_else(Self::checked_capacity_error(expected_count, dimension))?;
        let end = start
            .checked_add(row_floats)
            .ok_or_else(Self::checked_capacity_error(expected_count, dimension))?;
        vectors
            .flat_buffer()
            .get(start..end)
            .ok_or_else(Self::checked_capacity_error(expected_count, dimension))
            .map(ToOwned::to_owned)
    }

    fn legacy_segment_addresses(
        segment_id: SegmentId,
        row_count: usize,
    ) -> Result<Vec<NodeVectorAddress>, VectorStoreError> {
        let mut addresses = Vec::with_capacity(row_count);
        for row_offset in 0..row_count {
            addresses.push(NodeVectorAddress {
                segment_id,
                row_offset: u32::try_from(row_offset).map_err(|_| {
                    VectorStoreError::SegmentCountConversionOverflow { value: row_offset }
                })?,
            });
        }
        Ok(addresses)
    }

    fn empty_manifest(dimension: usize) -> Result<SegmentedFloat32Manifest, VectorStoreError> {
        Ok(SegmentedFloat32Manifest {
            dimension: u32::try_from(dimension)
                .map_err(|_| VectorStoreError::DimensionConversionOverflow { value: dimension })?,
            addresses: Vec::new(),
            segments: Vec::new(),
        })
    }

    fn grouped_row_count(segment_nodes: &[(SegmentId, Vec<NodeId>)]) -> usize {
        segment_nodes.iter().map(|(_, nodes)| nodes.len()).sum()
    }

    fn payload_byte_length(
        payload_len: usize,
        expected_count: usize,
        dimension: usize,
    ) -> Result<u64, VectorStoreError> {
        u64::try_from(payload_len)
            .ok()
            .and_then(|count| count.checked_mul(4))
            .ok_or_else(Self::checked_capacity_error(expected_count, dimension))
    }

    /// Partition a legacy contiguous float store into owned segments.
    ///
    /// `segment_row_counts` defines the physical row count of each segment in
    /// logical node order. The counts must sum to the total vector count.
    pub fn from_legacy_contiguous(
        vectors: &Float32Vectors,
        segment_row_counts: &[usize],
    ) -> Result<Self, VectorStoreError> {
        let dimension = vectors.dimension();
        let expected_count = vectors.len();
        let total_rows =
            Self::total_rows_for_segments(segment_row_counts, expected_count, dimension)?;
        if total_rows != expected_count {
            return Err(VectorStoreError::VectorLengthMismatch {
                expected: expected_count,
                found: total_rows,
            });
        }

        if vectors.is_empty() {
            return Self::from_manifest_and_segments(Self::empty_manifest(dimension)?, Vec::new());
        }

        let mut segments = Vec::with_capacity(segment_row_counts.len());
        let mut segment_layouts = Vec::with_capacity(segment_row_counts.len());
        let mut addresses = Vec::with_capacity(expected_count);
        let mut next_row = 0_usize;
        let mut next_byte_offset = 0_u64;

        for (segment_index, &row_count) in segment_row_counts.iter().enumerate() {
            let segment_id = SegmentId::try_from(segment_index)?;
            let row_count_u32 = u32::try_from(row_count).map_err(|_| {
                VectorStoreError::SegmentCountConversionOverflow { value: row_count }
            })?;
            let payload =
                Self::legacy_segment_payload(vectors, next_row, row_count, expected_count)?;
            let byte_length = Self::payload_byte_length(payload.len(), expected_count, dimension)?;
            segment_layouts.push(Float32SegmentLayout {
                segment_id,
                row_count: row_count_u32,
                byte_offset: next_byte_offset,
                byte_length,
            });
            next_byte_offset = next_byte_offset
                .checked_add(byte_length)
                .ok_or_else(Self::checked_capacity_error(expected_count, dimension))?;

            addresses.extend(Self::legacy_segment_addresses(segment_id, row_count)?);

            next_row = next_row
                .checked_add(row_count)
                .ok_or_else(Self::checked_capacity_error(expected_count, dimension))?;
            segments.push(payload);
        }

        Self::from_manifest_and_segments(
            SegmentedFloat32Manifest {
                dimension: u32::try_from(dimension).map_err(|_| {
                    VectorStoreError::DimensionConversionOverflow { value: dimension }
                })?,
                addresses,
                segments: segment_layouts,
            },
            segments,
        )
    }

    /// Partition a legacy contiguous float store into explicit segment/node groups.
    ///
    /// Each tuple represents one physical segment and the logical nodes that
    /// should be packed into it in the provided order.
    #[expect(
        clippy::too_many_lines,
        reason = "segmented vector construction requires step-by-step manifest + layout + data copy orchestration"
    )]
    pub fn from_legacy_grouped(
        vectors: &Float32Vectors,
        segment_nodes: &[(SegmentId, Vec<NodeId>)],
    ) -> Result<Self, VectorStoreError> {
        let expected_count = vectors.len();
        let dimension = vectors.dimension();
        let grouped_rows = Self::grouped_row_count(segment_nodes);
        if grouped_rows != expected_count {
            return Err(VectorStoreError::VectorLengthMismatch {
                expected: expected_count,
                found: grouped_rows,
            });
        }

        if vectors.is_empty() {
            return Self::from_manifest_and_segments(Self::empty_manifest(dimension)?, Vec::new());
        }

        let mut addresses = vec![None; expected_count];
        let mut segment_layouts = Vec::with_capacity(segment_nodes.len());
        let mut segments = Vec::with_capacity(segment_nodes.len());
        let mut assigned_count = 0_usize;
        let mut next_byte_offset = 0_u64;

        for (segment_id, nodes) in segment_nodes {
            let row_count_u32 = u32::try_from(nodes.len()).map_err(|_| {
                VectorStoreError::SegmentCountConversionOverflow { value: nodes.len() }
            })?;
            let mut payload = Vec::with_capacity(
                nodes
                    .len()
                    .checked_mul(dimension)
                    .ok_or_else(Self::checked_capacity_error(expected_count, dimension))?,
            );
            for (row_offset, &node) in nodes.iter().enumerate() {
                let node_index = node.try_to_usize()?;
                let slot = addresses.get_mut(node_index).ok_or_else(|| {
                    VectorStoreError::InvalidNodeIndex {
                        node: node.as_u32(),
                        vector_count: u32::try_from(expected_count).unwrap_or(u32::MAX),
                    }
                })?;
                if slot.is_some() {
                    return Err(VectorStoreError::InvalidSegmentLayout {
                        segment_id: segment_id.as_u32(),
                        reason: "node assigned to more than one segment",
                    });
                }
                let row = match vectors.vector_slice(node)? {
                    StoredVectorSlice::F32(values) => values,
                    StoredVectorSlice::U8(_) => {
                        return Err(VectorStoreError::UnsupportedBackend {
                            operation: "from_legacy_grouped_expected_f32",
                        });
                    },
                };
                payload.extend_from_slice(row);
                *slot = Some(NodeVectorAddress {
                    segment_id: *segment_id,
                    row_offset: u32::try_from(row_offset).map_err(|_| {
                        VectorStoreError::SegmentCountConversionOverflow { value: row_offset }
                    })?,
                });
                assigned_count += 1;
            }

            let byte_length = Self::payload_byte_length(payload.len(), expected_count, dimension)?;
            segment_layouts.push(Float32SegmentLayout {
                segment_id: *segment_id,
                row_count: row_count_u32,
                byte_offset: next_byte_offset,
                byte_length,
            });
            next_byte_offset = next_byte_offset
                .checked_add(byte_length)
                .ok_or_else(Self::checked_capacity_error(expected_count, dimension))?;
            segments.push(payload);
        }

        if assigned_count != expected_count {
            return Err(VectorStoreError::SegmentAddressCountMismatch {
                expected: expected_count,
                found: assigned_count,
            });
        }

        let addresses = addresses.into_iter().collect::<Option<Vec<_>>>().ok_or(
            VectorStoreError::SegmentAddressCountMismatch {
                expected: expected_count,
                found: assigned_count,
            },
        )?;

        Self::from_manifest_and_segments(
            SegmentedFloat32Manifest {
                dimension: u32::try_from(dimension).map_err(|_| {
                    VectorStoreError::DimensionConversionOverflow { value: dimension }
                })?,
                addresses,
                segments: segment_layouts,
            },
            segments,
        )
    }

    /// Materialize the segmented rows back into the legacy contiguous float store.
    pub fn to_legacy_contiguous(&self) -> Result<Float32Vectors, VectorStoreError> {
        let mut rows = Vec::with_capacity(
            self.count
                .checked_mul(self.dimension)
                .ok_or_else(Self::checked_capacity_error(self.count, self.dimension))?,
        );
        for node_index in 0..self.count {
            let node = NodeId::try_from_usize(node_index)?;
            rows.extend_from_slice(self.vector_slice_f32(node)?);
        }
        Float32Vectors::from_flat(self.dimension, rows)
    }

    /// Borrow the manifest that defines logical-node to physical-segment mapping.
    #[must_use]
    pub const fn manifest(&self) -> &SegmentedFloat32Manifest {
        &self.manifest
    }

    /// Resolve the physical segment address for a logical node.
    pub fn node_address(&self, node: NodeId) -> Result<NodeVectorAddress, VectorStoreError> {
        let node_index = node.try_to_usize()?;
        self.manifest
            .addresses
            .get(node_index)
            .copied()
            .ok_or(VectorStoreError::InvalidNodeIndex {
                node: node.as_u32(),
                vector_count: self.count_u32()?,
            })
    }

    fn vector_slice_f32(&self, node: NodeId) -> Result<&[f32], VectorStoreError> {
        let address = self.node_address(node)?;
        let segment_index = *self.segment_lookup.get(&address.segment_id).ok_or(
            VectorStoreError::InvalidSegmentLayout {
                segment_id: address.segment_id.as_u32(),
                reason: "segment address references an unknown segment_id",
            },
        )?;
        let layout = self.manifest.segments.get(segment_index).ok_or(
            VectorStoreError::InvalidSegmentLayout {
                segment_id: address.segment_id.as_u32(),
                reason: "segment lookup points outside the manifest segment list",
            },
        )?;
        let payload =
            self.segments
                .get(segment_index)
                .ok_or(VectorStoreError::InvalidSegmentLayout {
                    segment_id: address.segment_id.as_u32(),
                    reason: "segment lookup points outside the loaded segment payloads",
                })?;

        let row_offset = usize::try_from(address.row_offset).map_err(|_| {
            VectorStoreError::SegmentCountConversionOverflow {
                value: address.row_offset as usize,
            }
        })?;
        let start = row_offset.checked_mul(self.dimension).ok_or(
            VectorStoreError::IndexArithmeticOverflow {
                node: node.as_u32(),
                dimension: self.dimension,
            },
        )?;
        let end =
            start
                .checked_add(self.dimension)
                .ok_or(VectorStoreError::IndexArithmeticOverflow {
                    node: node.as_u32(),
                    dimension: self.dimension,
                })?;

        payload
            .get(start..end)
            .ok_or(VectorStoreError::SegmentAddressOutOfBounds {
                node: node.as_u32(),
                segment_id: layout.segment_id.as_u32(),
                row_offset: address.row_offset,
                segment_rows: layout.row_count,
            })
    }

    fn count_u32(&self) -> Result<u32, VectorStoreError> {
        self.count
            .try_into()
            .map_err(|_| VectorStoreError::VectorCountConversionOverflow { value: self.count })
    }
}

impl VectorStore for SegmentedFloatVectors {
    fn len(&self) -> usize {
        self.count
    }

    fn dimension(&self) -> usize {
        self.dimension
    }

    fn vector_slice(&self, node: NodeId) -> Result<StoredVectorSlice<'_>, VectorStoreError> {
        self.vector_slice_f32(node).map(StoredVectorSlice::F32)
    }

    fn dequantize_into(&self, node: NodeId, output: &mut [f32]) -> Result<(), VectorStoreError> {
        if output.len() != self.dimension {
            return Err(VectorStoreError::VectorLengthMismatch {
                expected: self.dimension,
                found: output.len(),
            });
        }
        output.copy_from_slice(self.vector_slice_f32(node)?);
        Ok(())
    }

    fn prefetch_node(&self, node: NodeId) {
        if let Ok(slice) = self.vector_slice_f32(node)
            && let Some(first) = slice.first()
        {
            let ptr: *const u8 = std::ptr::from_ref(first).cast::<u8>();
            crate::dfrr::prefetch::prefetch_read_data(ptr);
        }
    }
}

const BINARY_WORD_BITS: usize = u64::BITS as usize;

/// One-bit-per-dimension packed vectors (`u64` words).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BinaryVectors {
    dimension: usize,
    words_per_vector: usize,
    data: Vec<u64>,
}

impl BinaryVectors {
    /// Build packed binary vectors from dense float vectors.
    ///
    /// Components greater than or equal to `0.0` are encoded as `1`,
    /// all others as `0`.
    pub fn from_f32_vectors<T>(vectors: &[T]) -> Result<Self, VectorStoreError>
    where
        T: AsRef<[f32]>,
    {
        let dimension = vectors.first().map_or(0usize, |first| first.as_ref().len());
        let words_per_vector = words_for_dimension(dimension);
        let total_words = vectors.len().checked_mul(words_per_vector).ok_or(
            VectorStoreError::CapacityOverflow {
                vectors: vectors.len(),
                dimension,
            },
        )?;
        let mut data = vec![0_u64; total_words];

        for (vector_index, vector) in vectors.iter().enumerate() {
            let values = vector.as_ref();
            if values.len() != dimension {
                return Err(VectorStoreError::VectorLengthMismatch {
                    expected: dimension,
                    found: values.len(),
                });
            }

            let start = vector_index.checked_mul(words_per_vector).ok_or(
                VectorStoreError::CapacityOverflow {
                    vectors: vectors.len(),
                    dimension,
                },
            )?;
            let end =
                start
                    .checked_add(words_per_vector)
                    .ok_or(VectorStoreError::CapacityOverflow {
                        vectors: vectors.len(),
                        dimension,
                    })?;
            let row = data
                .get_mut(start..end)
                .ok_or(VectorStoreError::CapacityOverflow {
                    vectors: vectors.len(),
                    dimension,
                })?;
            quantize_query_to_binary(values, row)?;
        }

        Ok(Self {
            dimension,
            words_per_vector,
            data,
        })
    }

    /// Create an empty `BinaryVectors` with no stored data.
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            dimension: 0,
            words_per_vector: 0,
            data: Vec::new(),
        }
    }

    /// Borrow the contiguous flat buffer of all packed words.
    #[must_use]
    pub fn flat_data(&self) -> &[u64] {
        &self.data
    }

    /// Construct from a pre-built flat buffer with known dimension and words-per-vector.
    ///
    /// Returns an error when the buffer length is not a clean multiple of `words_per_vector`.
    pub fn from_flat(
        dimension: usize,
        words_per_vector: usize,
        data: Vec<u64>,
    ) -> Result<Self, VectorStoreError> {
        if words_per_vector == 0 {
            return Ok(Self {
                dimension,
                words_per_vector: 0,
                data: Vec::new(),
            });
        }
        if !data.len().is_multiple_of(words_per_vector) {
            return Err(VectorStoreError::VectorLengthMismatch {
                expected: words_per_vector,
                found: data.len() % words_per_vector,
            });
        }
        Ok(Self {
            dimension,
            words_per_vector,
            data,
        })
    }

    /// Number of packed vectors.
    #[must_use]
    pub const fn len(&self) -> usize {
        if self.words_per_vector == 0 {
            return 0;
        }
        self.data.len() / self.words_per_vector
    }

    /// Returns true when no vectors are stored.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Dimension shared by all vectors.
    #[must_use]
    pub const fn dimension(&self) -> usize {
        self.dimension
    }

    /// Number of `u64` words used per vector row.
    #[must_use]
    pub const fn words_per_vector(&self) -> usize {
        self.words_per_vector
    }

    /// Borrow one packed row by node id.
    pub fn binary_slice(&self, node: NodeId) -> Result<&[u64], VectorStoreError> {
        let row = self.word_row_range(node)?;
        self.data
            .get(row)
            .ok_or(VectorStoreError::InvalidNodeIndex {
                node: node.as_u32(),
                vector_count: self.len_u32()?,
            })
    }

    /// Compute Hamming distance between a stored row and a packed binary query.
    pub fn hamming_distance(
        &self,
        node: NodeId,
        query_binary: &[u64],
    ) -> Result<usize, VectorStoreError> {
        if query_binary.len() != self.words_per_vector {
            return Err(VectorStoreError::VectorLengthMismatch {
                expected: self.words_per_vector,
                found: query_binary.len(),
            });
        }

        let stored = self.binary_slice(node)?;
        let last_word_mask = self.last_word_mask();
        let mut distance = 0usize;

        for (word_index, (&left, &right)) in stored.iter().zip(query_binary.iter()).enumerate() {
            let xor = if word_index + 1 == self.words_per_vector {
                (left ^ right) & last_word_mask
            } else {
                left ^ right
            };
            distance += xor.count_ones() as usize;
        }

        Ok(distance)
    }

    fn len_u32(&self) -> Result<u32, VectorStoreError> {
        self.len()
            .try_into()
            .map_err(|_| VectorStoreError::VectorCountConversionOverflow { value: self.len() })
    }

    fn validate_node(&self, node: NodeId) -> Result<usize, VectorStoreError> {
        let node_index = node.try_to_usize()?;
        if node_index >= self.len() {
            return Err(VectorStoreError::InvalidNodeIndex {
                node: node.as_u32(),
                vector_count: self.len_u32()?,
            });
        }
        Ok(node_index)
    }

    fn word_row_range(&self, node: NodeId) -> Result<Range<usize>, VectorStoreError> {
        let node_index = self.validate_node(node)?;
        let start = node_index.checked_mul(self.words_per_vector).ok_or(
            VectorStoreError::IndexArithmeticOverflow {
                node: node.as_u32(),
                dimension: self.dimension,
            },
        )?;
        let end = start.checked_add(self.words_per_vector).ok_or(
            VectorStoreError::IndexArithmeticOverflow {
                node: node.as_u32(),
                dimension: self.dimension,
            },
        )?;
        Ok(start..end)
    }

    const fn last_word_mask(&self) -> u64 {
        let remainder = self.dimension % BINARY_WORD_BITS;
        if remainder == 0 {
            u64::MAX
        } else {
            (1_u64 << remainder) - 1
        }
    }
}

/// Quantize a float query into packed binary words.
///
/// Components greater than or equal to `0.0` are encoded as `1`,
/// all others as `0`.
pub fn quantize_query_to_binary(query: &[f32], output: &mut [u64]) -> Result<(), VectorStoreError> {
    let expected_words = words_for_dimension(query.len());
    if output.len() != expected_words {
        return Err(VectorStoreError::VectorLengthMismatch {
            expected: expected_words,
            found: output.len(),
        });
    }

    output.fill(0);

    for (dimension, value) in query.iter().copied().enumerate() {
        if value >= 0.0 {
            let word = dimension / BINARY_WORD_BITS;
            let bit = dimension % BINARY_WORD_BITS;
            let found = output.len();
            let slot = output
                .get_mut(word)
                .ok_or(VectorStoreError::VectorLengthMismatch {
                    expected: expected_words,
                    found,
                })?;
            *slot |= 1_u64 << bit;
        }
    }

    Ok(())
}

fn quantize_scalar_vector(
    values: &[f32],
    params: &QuantizationParams,
) -> Result<Vec<u8>, VectorStoreError> {
    quantize_f32_to_u8(values, params).map_err(VectorStoreError::from)
}

fn dequantize_vector(raw: &[u8], scales: &[f32], zeros: &[f32], output: &mut [f32]) {
    for (((value, byte), scale), zero) in output
        .iter_mut()
        .zip(raw.iter().copied())
        .zip(scales.iter().copied())
        .zip(zeros.iter().copied())
    {
        *value = f32::from(byte).mul_add(scale, zero);
    }
}

const fn words_for_dimension(dimension: usize) -> usize {
    if dimension == 0 {
        0
    } else {
        ((dimension - 1) / BINARY_WORD_BITS) + 1
    }
}

#[cfg(test)]
mod tests {
    use super::{
        BinaryVectors, Float32SegmentLayout, Float32Vectors, LegacyContiguousVectorStore,
        NodeVectorAddress, SegmentedFloat32Manifest, SegmentedFloatVectors, StoredVectorSlice,
        VectorStore, VectorStoreError, quantize_query_to_binary,
    };
    use crate::mmap::MmapBytes;
    use crate::types::{NodeId, SegmentId};
    use std::io::Write;

    fn node(raw: u32) -> NodeId {
        match NodeId::new(raw) {
            Ok(node) => node,
            Err(error) => panic!("invalid test node id {raw}: {error}"),
        }
    }

    #[test]
    fn binary_vectors_packs_bits_across_words() {
        let vector = (0..70)
            .map(|index| {
                if matches!(index, 0 | 1 | 63 | 64 | 69) {
                    1.0
                } else {
                    -1.0
                }
            })
            .collect::<Vec<_>>();
        let vectors = BinaryVectors::from_f32_vectors(&[vector]);
        assert!(vectors.is_ok());
        let vectors = match vectors {
            Ok(vectors) => vectors,
            Err(_) => return,
        };

        assert_eq!(vectors.len(), 1);
        assert_eq!(vectors.dimension(), 70);
        assert_eq!(vectors.words_per_vector(), 2);

        let slice = vectors.binary_slice(node(0));
        assert!(slice.is_ok());
        let slice = match slice {
            Ok(slice) => slice,
            Err(_) => return,
        };
        assert_eq!(slice.len(), 2);

        let expected_word_0 = (1_u64 << 0) | (1_u64 << 1) | (1_u64 << 63);
        let expected_word_1 = (1_u64 << 0) | (1_u64 << 5);
        assert_eq!(slice[0], expected_word_0);
        assert_eq!(slice[1], expected_word_1);
    }

    #[test]
    fn hamming_distance_matches_expected_bit_differences() {
        let data = vec![
            vec![1.0, -1.0, 1.0, -1.0, 1.0, -1.0],
            vec![-1.0, -1.0, 1.0, 1.0, -1.0, 1.0],
        ];
        let vectors = BinaryVectors::from_f32_vectors(&data);
        assert!(vectors.is_ok());
        let vectors = match vectors {
            Ok(vectors) => vectors,
            Err(_) => return,
        };

        let mut query_binary = vec![0_u64; vectors.words_per_vector()];
        let quantized =
            quantize_query_to_binary(&[1.0, 1.0, -1.0, -1.0, 1.0, -1.0], &mut query_binary);
        assert!(quantized.is_ok());

        let d0 = vectors.hamming_distance(node(0), &query_binary);
        assert!(d0.is_ok());
        let d1 = vectors.hamming_distance(node(1), &query_binary);
        assert!(d1.is_ok());

        assert_eq!(d0, Ok(2));
        assert_eq!(d1, Ok(6));
    }

    #[test]
    fn hamming_identical_returns_zero() {
        let data = vec![vec![1.0, -1.0, 0.0, 2.0, -3.0, 0.0]];
        let vectors = BinaryVectors::from_f32_vectors(&data);
        assert!(vectors.is_ok());
        let vectors = match vectors {
            Ok(vectors) => vectors,
            Err(_) => return,
        };

        let mut query_binary = vec![0_u64; vectors.words_per_vector()];
        let quantized = quantize_query_to_binary(&data[0], &mut query_binary);
        assert!(quantized.is_ok());

        let distance = vectors.hamming_distance(node(0), &query_binary);
        assert_eq!(distance, Ok(0));
    }

    #[test]
    fn hamming_opposite_returns_dimension() {
        let vectors = BinaryVectors::from_f32_vectors(&[vec![1.0, 1.0, 1.0, 1.0]]);
        assert!(vectors.is_ok());
        let vectors = match vectors {
            Ok(vectors) => vectors,
            Err(_) => return,
        };
        let mut query_binary = vec![0_u64; vectors.words_per_vector()];
        let quantized = quantize_query_to_binary(&[-1.0, -1.0, -1.0, -1.0], &mut query_binary);
        assert!(quantized.is_ok());

        let distance = vectors.hamming_distance(node(0), &query_binary);
        assert_eq!(distance, Ok(4));
    }

    #[test]
    fn query_quantization_roundtrip_matches_stored_bits() {
        let source = [vec![1.0, 0.0, -1.0, 2.0, -4.0, 0.0, 3.0, -2.0]];
        let vectors = BinaryVectors::from_f32_vectors(&source);
        assert!(vectors.is_ok());
        let vectors = match vectors {
            Ok(vectors) => vectors,
            Err(_) => return,
        };
        let stored = vectors.binary_slice(node(0));
        assert!(stored.is_ok());
        let stored = match stored {
            Ok(stored) => stored,
            Err(_) => return,
        };

        let mut query_binary = vec![0_u64; vectors.words_per_vector()];
        let quantized = quantize_query_to_binary(&source[0], &mut query_binary);
        assert!(quantized.is_ok());
        assert_eq!(stored, query_binary.as_slice());
        assert_eq!(vectors.hamming_distance(node(0), &query_binary), Ok(0));
    }

    #[test]
    fn binary_slice_invalid_index_returns_error() {
        let vectors = BinaryVectors::from_f32_vectors(&[vec![1.0, -1.0, 0.0, 2.0]]);
        assert!(vectors.is_ok());
        let vectors = match vectors {
            Ok(vectors) => vectors,
            Err(_) => return,
        };
        let error = vectors.binary_slice(node(1));
        assert_eq!(
            error,
            Err(VectorStoreError::InvalidNodeIndex {
                node: 1,
                vector_count: 1,
            })
        );
    }

    #[test]
    fn quantize_query_to_binary_validates_output_length() {
        let mut output = [0_u64; 1];
        let result = quantize_query_to_binary(&[1.0; 65], &mut output);
        assert_eq!(
            result,
            Err(VectorStoreError::VectorLengthMismatch {
                expected: 2,
                found: 1,
            })
        );
    }

    #[test]
    fn empty_store_builds_empty_binary_vectors() {
        let vectors = BinaryVectors::from_f32_vectors::<Vec<f32>>(&[]);
        assert!(vectors.is_ok());
        let vectors = match vectors {
            Ok(vectors) => vectors,
            Err(_) => return,
        };
        assert_eq!(vectors.len(), 0);
        assert_eq!(vectors.dimension(), 0);
        assert_eq!(vectors.words_per_vector(), 0);
    }

    #[test]
    fn legacy_contiguous_adapter_delegates_to_float32_vectors() -> Result<(), VectorStoreError> {
        let vectors = Float32Vectors::from_f32(&[vec![1.0_f32, 2.0_f32], vec![3.0_f32, 4.0_f32]])?;
        let adapter = LegacyContiguousVectorStore::new(&vectors);

        assert_eq!(adapter.len(), vectors.len());
        assert_eq!(adapter.dimension(), vectors.dimension());
        assert_eq!(
            adapter.vector_slice(node(1))?,
            StoredVectorSlice::F32(&[3.0_f32, 4.0_f32])
        );

        Ok(())
    }

    #[test]
    fn segmented_manifest_validates_known_segments_and_row_ranges() -> Result<(), VectorStoreError>
    {
        let manifest = SegmentedFloat32Manifest {
            dimension: 4,
            addresses: vec![
                NodeVectorAddress {
                    segment_id: SegmentId::new(0)?,
                    row_offset: 0,
                },
                NodeVectorAddress {
                    segment_id: SegmentId::new(0)?,
                    row_offset: 1,
                },
                NodeVectorAddress {
                    segment_id: SegmentId::new(1)?,
                    row_offset: 0,
                },
            ],
            segments: vec![
                Float32SegmentLayout {
                    segment_id: SegmentId::new(0)?,
                    row_count: 2,
                    byte_offset: 0,
                    byte_length: 2 * 4 * 4,
                },
                Float32SegmentLayout {
                    segment_id: SegmentId::new(1)?,
                    row_count: 1,
                    byte_offset: 2 * 4 * 4,
                    byte_length: 4 * 4,
                },
            ],
        };

        manifest.validate_for_nodes(3)
    }

    #[test]
    fn segmented_manifest_rejects_address_outside_segment_rows() -> Result<(), VectorStoreError> {
        let manifest = SegmentedFloat32Manifest {
            dimension: 3,
            addresses: vec![NodeVectorAddress {
                segment_id: SegmentId::new(0)?,
                row_offset: 1,
            }],
            segments: vec![Float32SegmentLayout {
                segment_id: SegmentId::new(0)?,
                row_count: 1,
                byte_offset: 0,
                byte_length: 3 * 4,
            }],
        };

        assert_eq!(
            manifest.validate_for_nodes(1),
            Err(VectorStoreError::SegmentAddressOutOfBounds {
                node: 0,
                segment_id: 0,
                row_offset: 1,
                segment_rows: 1,
            })
        );
        Ok(())
    }

    #[test]
    fn segmented_float_vectors_lookup_matches_manifest_addresses() -> Result<(), VectorStoreError> {
        let manifest = SegmentedFloat32Manifest {
            dimension: 2,
            addresses: vec![
                NodeVectorAddress {
                    segment_id: SegmentId::new(1)?,
                    row_offset: 0,
                },
                NodeVectorAddress {
                    segment_id: SegmentId::new(0)?,
                    row_offset: 1,
                },
                NodeVectorAddress {
                    segment_id: SegmentId::new(1)?,
                    row_offset: 1,
                },
            ],
            segments: vec![
                Float32SegmentLayout {
                    segment_id: SegmentId::new(0)?,
                    row_count: 2,
                    byte_offset: 0,
                    byte_length: 2 * 2 * 4,
                },
                Float32SegmentLayout {
                    segment_id: SegmentId::new(1)?,
                    row_count: 2,
                    byte_offset: 2 * 2 * 4,
                    byte_length: 2 * 2 * 4,
                },
            ],
        };
        let vectors = SegmentedFloatVectors::from_manifest_and_segments(
            manifest.clone(),
            vec![vec![10.0, 11.0, 20.0, 21.0], vec![1.0, 2.0, 3.0, 4.0]],
        )?;

        assert_eq!(vectors.manifest(), &manifest);
        assert_eq!(
            vectors.vector_slice(node(0))?,
            StoredVectorSlice::F32(&[1.0_f32, 2.0_f32])
        );
        assert_eq!(
            vectors.vector_slice(node(1))?,
            StoredVectorSlice::F32(&[20.0_f32, 21.0_f32])
        );
        assert_eq!(
            vectors.vector_slice(node(2))?,
            StoredVectorSlice::F32(&[3.0_f32, 4.0_f32])
        );
        Ok(())
    }

    #[test]
    fn segmented_float_vectors_roundtrip_with_legacy_contiguous() -> Result<(), VectorStoreError> {
        let legacy = Float32Vectors::from_f32(&[
            vec![1.0_f32, 2.0_f32],
            vec![3.0_f32, 4.0_f32],
            vec![5.0_f32, 6.0_f32],
        ])?;
        let segmented = SegmentedFloatVectors::from_legacy_contiguous(&legacy, &[2, 1])?;
        let rebuilt = segmented.to_legacy_contiguous()?;

        assert_eq!(segmented.len(), legacy.len());
        assert_eq!(segmented.dimension(), legacy.dimension());
        assert_eq!(rebuilt, legacy);
        assert_eq!(
            segmented.vector_slice(node(2))?,
            StoredVectorSlice::F32(&[5.0_f32, 6.0_f32])
        );
        Ok(())
    }

    #[test]
    fn decode_le_f32_bytes_materializes_native_values() {
        let bytes = [
            0x00_u8, 0x00, 0x80, 0x3f, // 1.0
            0x00, 0x00, 0x20, 0xc0, // -2.5
        ];

        assert_eq!(
            Float32Vectors::decode_le_f32_bytes(&bytes, 2),
            vec![1.0_f32, -2.5_f32]
        );
    }

    #[test]
    fn mmap_constructor_roundtrips_little_endian_payload() -> Result<(), Box<dyn std::error::Error>>
    {
        let mut file = tempfile::NamedTempFile::new()?;
        file.write_all(&1.25_f32.to_le_bytes())?;
        file.write_all(&(-2.5_f32).to_le_bytes())?;
        file.flush()?;

        let mmap = MmapBytes::open_readonly(file.path(), 8)?;
        let vectors = Float32Vectors::from_mmap(mmap, 2)?;

        assert_eq!(vectors.dimension(), 2);
        assert_eq!(vectors.len(), 1);
        assert_eq!(vectors.flat_buffer(), &[1.25_f32, -2.5_f32]);
        Ok(())
    }

    #[test]
    fn segmented_float_vectors_preserve_dimension_for_empty_legacy_contiguous()
    -> Result<(), VectorStoreError> {
        let legacy = Float32Vectors::from_flat(4, Vec::new())?;
        let segmented = SegmentedFloatVectors::from_legacy_contiguous(&legacy, &[])?;

        assert_eq!(segmented.dimension(), 4);
        assert_eq!(segmented.manifest().dimension, 4);
        assert_eq!(segmented.to_legacy_contiguous()?, legacy);
        Ok(())
    }

    #[test]
    fn segmented_float_vectors_reject_nonzero_segment_rows_for_empty_legacy_contiguous() {
        let legacy = Float32Vectors::from_flat(4, Vec::new());
        assert!(legacy.is_ok());
        let legacy = match legacy {
            Ok(vectors) => vectors,
            Err(_) => return,
        };

        let result = SegmentedFloatVectors::from_legacy_contiguous(&legacy, &[1]);
        assert_eq!(
            result,
            Err(VectorStoreError::VectorLengthMismatch {
                expected: 0,
                found: 1,
            })
        );
    }

    #[test]
    fn segmented_float_vectors_preserve_dimension_for_empty_grouped_legacy_vectors()
    -> Result<(), VectorStoreError> {
        let legacy = Float32Vectors::from_flat(4, Vec::new())?;
        let grouped = SegmentedFloatVectors::from_legacy_grouped(&legacy, &[])?;

        assert_eq!(grouped.dimension(), 4);
        assert_eq!(grouped.manifest().dimension, 4);
        assert_eq!(grouped.to_legacy_contiguous()?, legacy);
        Ok(())
    }

    #[test]
    fn segmented_float_vectors_reject_nonempty_group_assignments_for_empty_store() {
        let legacy = Float32Vectors::from_flat(4, Vec::new());
        assert!(legacy.is_ok());
        let legacy = match legacy {
            Ok(vectors) => vectors,
            Err(_) => return,
        };
        let segment_id = SegmentId::new(0);
        assert!(segment_id.is_ok());
        let segment_id = match segment_id {
            Ok(segment_id) => segment_id,
            Err(_) => return,
        };

        let result =
            SegmentedFloatVectors::from_legacy_grouped(&legacy, &[(segment_id, vec![node(0)])]);
        assert_eq!(
            result,
            Err(VectorStoreError::VectorLengthMismatch {
                expected: 0,
                found: 1,
            })
        );
    }

    #[test]
    fn segmented_float_vectors_support_grouped_node_assignment() -> Result<(), VectorStoreError> {
        let legacy = Float32Vectors::from_f32(&[
            vec![1.0_f32, 2.0_f32],
            vec![3.0_f32, 4.0_f32],
            vec![5.0_f32, 6.0_f32],
        ])?;
        let grouped = SegmentedFloatVectors::from_legacy_grouped(
            &legacy,
            &[
                (SegmentId::new(7)?, vec![node(2), node(0)]),
                (SegmentId::new(8)?, vec![node(1)]),
            ],
        )?;

        assert_eq!(
            grouped.node_address(node(0))?,
            NodeVectorAddress {
                segment_id: SegmentId::new(7)?,
                row_offset: 1,
            }
        );
        assert_eq!(
            grouped.node_address(node(1))?,
            NodeVectorAddress {
                segment_id: SegmentId::new(8)?,
                row_offset: 0,
            }
        );
        assert_eq!(
            grouped.node_address(node(2))?,
            NodeVectorAddress {
                segment_id: SegmentId::new(7)?,
                row_offset: 0,
            }
        );
        assert_eq!(grouped.to_legacy_contiguous()?, legacy);
        Ok(())
    }
}
