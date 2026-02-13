//! Vector storage abstractions for DFRR experimental milestones.
//!
//! Backing arrays stay contiguous (`Vec<u8>` / `Vec<f32>`) and are accessed through
//! checked, row-indexed arithmetic so callers get stable cache behavior and typed errors.

use crate::errors::VectorStoreError;
use crate::types::NodeId;
use semantic_code_vector::quantization::{QuantizationParams, Quantizer, quantize_f32_to_u8};
use serde::{Deserialize, Serialize};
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

/// Native float vectors in dense, contiguous storage.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Float32Vectors {
    dimension: usize,
    vectors: Vec<f32>,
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

        Ok(Self {
            dimension,
            vectors: flat,
        })
    }

    /// Append one vector.
    pub fn add_vector(&mut self, vector: &[f32]) -> Result<NodeId, VectorStoreError> {
        if vector.len() != self.dimension {
            return Err(VectorStoreError::VectorLengthMismatch {
                expected: self.dimension,
                found: vector.len(),
            });
        }

        let node = NodeId::try_from_usize(self.len())?;
        self.vectors.extend_from_slice(vector);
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
        Ok(VectorStoreMetadata {
            format: VectorStoreFormat::F32,
            dimension,
            vector_count,
            payload_bytes: (self.vectors.len() * 4) as u64,
        })
    }

    /// Borrow contiguous payload bytes encoded as little-endian f32 for snapshots.
    #[must_use]
    pub fn snapshot_payload(&self) -> Vec<u8> {
        let mut payload = Vec::with_capacity(self.vectors.len() * 4);
        for value in &self.vectors {
            payload.extend_from_slice(&value.to_le_bytes());
        }
        payload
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

        self.vectors
            .get(start..end)
            .ok_or(VectorStoreError::InvalidNodeIndex {
                node: node.as_u32(),
                vector_count: self.len_u32()?,
            })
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
}

impl VectorStore for Float32Vectors {
    fn len(&self) -> usize {
        if self.dimension == 0 {
            return 0;
        }
        self.vectors.len() / self.dimension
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::NodeId;

    type TestResult = Result<(), Box<dyn std::error::Error>>;

    #[test]
    fn quantized_vectors_parity_with_f32_input() -> TestResult {
        let input = vec![vec![0.25, 0.5, -0.25], vec![0.0, 0.75, -0.75]];
        let vectors = QuantizedVectors::from_f32(&input)?;
        let mut restored = vec![0.0_f32; vectors.dimension()];

        vectors.dequantize_into(NodeId::new(0)?, &mut restored)?;
        for (index, value) in input[0].iter().copied().enumerate() {
            assert!((value - restored[index]).abs() <= 0.02);
        }

        vectors.dequantize_into(NodeId::new(1)?, &mut restored)?;
        for (index, value) in input[1].iter().copied().enumerate() {
            assert!((value - restored[index]).abs() <= 0.02);
        }

        Ok(())
    }

    #[test]
    fn quantized_vectors_rejects_ragged_dataset_input() {
        let vectors = QuantizedVectors::from_f32(&[vec![1.0, 2.0], vec![3.0]]);
        assert!(matches!(
            vectors,
            Err(VectorStoreError::Quantization { .. })
        ));
    }

    #[test]
    fn quantized_vectors_rejects_add_vector_length_mismatch() {
        let mut vectors = QuantizedVectors::from_f32(&[vec![1.0, 2.0], vec![3.0, 4.0]]).unwrap();
        let result = vectors.add_vector(&[5.0]);

        assert!(matches!(
            result,
            Err(VectorStoreError::VectorLengthMismatch {
                expected: 2,
                found: 1,
            })
        ));
    }

    #[test]
    fn quantized_vectors_growth_preserves_contiguous_rows() -> TestResult {
        let mut vectors = QuantizedVectors::from_f32(&[vec![0.0, 0.0, 0.0]])?;
        assert_eq!(vectors.vector_count(), 1);
        assert!(vectors.capacity() >= 3);

        let second = vectors.add_vector(&[1.0, 1.0, 1.0])?;
        let third = vectors.add_vector(&[2.0, 2.0, 2.0])?;

        assert_eq!(second.as_u32(), 1);
        assert_eq!(third.as_u32(), 2);
        assert_eq!(vectors.vector_count(), 3);
        assert!(vectors.capacity() >= vectors.vector_count() * vectors.dimension);
        Ok(())
    }

    #[test]
    fn f32_vectors_can_be_dequantized_from_trait() -> TestResult {
        let vectors = Float32Vectors::from_f32(&[vec![1.0, 2.0], vec![3.0, 4.0]])?;
        let mut output = vec![0.0_f32; 2];
        vectors.dequantize_into(NodeId::new(1)?, &mut output)?;

        assert_eq!(output[0], 3.0);
        assert_eq!(output[1], 4.0);
        Ok(())
    }
}
