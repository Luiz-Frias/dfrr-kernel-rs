//! Shared cosine-distance math for DFRR modules.

use crate::errors::VectorStoreError;
use crate::types::NodeId;
use crate::vectors::{StoredVectorSlice, VectorStore};

/// Errors when evaluating query-to-node cosine distance.
#[derive(Debug)]
pub(super) enum DistanceEvalError {
    /// Query dimension does not match the vector store dimension.
    DimensionMismatch { expected: usize, found: usize },
    /// Vector store failed to dequantize the requested node.
    VectorStore(VectorStoreError),
}

impl From<VectorStoreError> for DistanceEvalError {
    fn from(value: VectorStoreError) -> Self {
        Self::VectorStore(value)
    }
}

/// Compute cosine distance from a query/vector pair.
///
/// Returns `1.0` when either vector has zero or non-finite norm.
pub(super) fn cosine_distance_from_components(
    query: &[f32],
    query_norm_sq: f32,
    vector: &[f32],
) -> f32 {
    let dot = crate::accelerate::dot_f32(query, vector);
    let vec_norm_sq = crate::accelerate::sum_squares_f32(vector);

    if vec_norm_sq <= 0.0 {
        return 1.0;
    }

    let denom = (query_norm_sq * vec_norm_sq).sqrt();
    if denom <= 0.0 || !denom.is_finite() {
        return 1.0;
    }

    let cosine = (dot / denom).clamp(-1.0, 1.0);
    1.0 - cosine
}

/// Compute cosine distance with both norms precomputed.
///
/// Unlike [`cosine_distance_from_components`] which recomputes the vector
/// norm on every call, this variant takes a precomputed `vector_norm_sq`.
/// Use this in hot loops where the same vectors (e.g., centroids) are
/// compared against many queries — precompute their norms once, then pass
/// them in.
pub(super) fn cosine_distance_precomputed(
    query: &[f32],
    query_norm_sq: f32,
    vector: &[f32],
    vector_norm_sq: f32,
) -> f32 {
    if vector_norm_sq <= 0.0 {
        return 1.0;
    }

    let dot = crate::accelerate::dot_f32(query, vector);
    let denom = (query_norm_sq * vector_norm_sq).sqrt();
    if denom <= 0.0 || !denom.is_finite() {
        return 1.0;
    }

    let cosine = (dot / denom).clamp(-1.0, 1.0);
    1.0 - cosine
}

/// Compute cosine distance between a query vector and a stored node vector.
pub(super) fn cosine_distance_for_node(
    query: &[f32],
    node: NodeId,
    vectors: &impl VectorStore,
    query_norm_sq: f32,
    scratch: &mut [f32],
) -> Result<f32, DistanceEvalError> {
    let dim = vectors.dimension();
    if query.len() != dim {
        return Err(DistanceEvalError::DimensionMismatch {
            expected: dim,
            found: query.len(),
        });
    }

    match vectors.vector_slice(node)? {
        StoredVectorSlice::F32(vector) => Ok(cosine_distance_from_components(
            query,
            query_norm_sq,
            vector,
        )),
        StoredVectorSlice::U8(_) => {
            vectors.dequantize_into(node, scratch)?;
            Ok(cosine_distance_from_components(
                query,
                query_norm_sq,
                scratch,
            ))
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::NodeId;
    use crate::vectors::{Float32Vectors, QuantizedVectors};

    struct F32NoDequantizeStore {
        vectors: Float32Vectors,
    }

    impl VectorStore for F32NoDequantizeStore {
        fn len(&self) -> usize {
            self.vectors.len()
        }

        fn dimension(&self) -> usize {
            self.vectors.dimension()
        }

        fn vector_slice(&self, node: NodeId) -> Result<StoredVectorSlice<'_>, VectorStoreError> {
            self.vectors.vector_slice(node)
        }

        fn dequantize_into(
            &self,
            _node: NodeId,
            _output: &mut [f32],
        ) -> Result<(), VectorStoreError> {
            panic!("f32 zero-copy path should not call dequantize_into");
        }
    }

    fn node(raw: u32) -> NodeId {
        NodeId::new(raw).unwrap_or_else(|error| panic!("invalid test node id {raw}: {error}"))
    }

    #[test]
    fn cosine_distance_for_f32_vectors_skips_dequantize() {
        let vectors = Float32Vectors::from_f32(&[vec![1.0_f32, 0.0_f32]])
            .unwrap_or_else(|error| panic!("vectors: {error}"));
        let store = F32NoDequantizeStore { vectors };
        let query = [1.0_f32, 0.0_f32];
        let mut scratch = [0.0_f32; 2];

        let distance = cosine_distance_for_node(&query, node(0), &store, 1.0, &mut scratch)
            .unwrap_or_else(|error| panic!("distance: {error:?}"));

        assert_eq!(distance, 0.0);
    }

    #[test]
    fn cosine_distance_for_quantized_vectors_uses_dequantize_path() {
        let vectors = QuantizedVectors::from_f32(&[vec![1.0_f32, 0.0_f32]])
            .unwrap_or_else(|error| panic!("vectors: {error}"));
        let query = [1.0_f32, 0.0_f32];
        let mut scratch = [0.0_f32; 2];

        let distance = cosine_distance_for_node(&query, node(0), &vectors, 1.0, &mut scratch)
            .unwrap_or_else(|error| panic!("distance: {error:?}"));

        assert!((distance - 0.0).abs() < 1e-6);
    }

    #[test]
    fn precomputed_matches_standard_on_varied_inputs() {
        let test_cases: Vec<(Vec<f32>, Vec<f32>)> = vec![
            (vec![1.0, 0.0, 0.0], vec![0.0, 1.0, 0.0]),  // orthogonal
            (vec![1.0, 0.0, 0.0], vec![1.0, 0.0, 0.0]),  // identical
            (vec![1.0, 0.0, 0.0], vec![-1.0, 0.0, 0.0]), // opposite
            (vec![0.6, 0.8, 0.0], vec![0.8, 0.6, 0.0]),  // close
            (vec![0.1, 0.2, 0.3], vec![0.4, 0.5, 0.6]),  // arbitrary
        ];

        for (query, vector) in &test_cases {
            let q_norm_sq: f32 = query.iter().map(|v| v * v).sum();
            let v_norm_sq: f32 = vector.iter().map(|v| v * v).sum();

            let standard = cosine_distance_from_components(query, q_norm_sq, vector);
            let precomputed = cosine_distance_precomputed(query, q_norm_sq, vector, v_norm_sq);

            assert!(
                (standard - precomputed).abs() < 1e-7,
                "standard={standard} vs precomputed={precomputed} for q={query:?} v={vector:?}"
            );
        }
    }
}
