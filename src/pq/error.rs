//! Typed errors for Product Quantization operations.

use thiserror::Error;

/// Errors for PQ codebook training, encoding, and reporting.
#[derive(Debug, Clone, Error, PartialEq, Eq)]
pub enum PQError {
    /// Vector dimension is not evenly divisible by the configured sub-vector size.
    #[error(
        "dimension {dimension} is not evenly divisible by sub_dim {sub_dim} (remainder {remainder})"
    )]
    DimensionMismatch {
        /// Full vector dimensionality.
        dimension: usize,
        /// Configured sub-vector dimensionality.
        sub_dim: usize,
        /// Non-zero remainder.
        remainder: usize,
    },

    /// Provided dimension does not match the configured PQ layout.
    #[error("PQ config dimension mismatch: expected {expected}, got {found}")]
    ConfigDimensionMismatch {
        /// Expected full dimension from `n_sub * sub_dim`.
        expected: usize,
        /// Provided full dimension.
        found: usize,
    },

    /// Not enough training vectors for reliable codebook construction.
    #[error(
        "insufficient training data: {available} vectors, minimum {required} required for {n_centroids} centroids"
    )]
    InsufficientTrainingData {
        /// Vectors available.
        available: usize,
        /// Minimum required.
        required: usize,
        /// Configured centroids per sub-quantizer.
        n_centroids: usize,
    },

    /// PQ configuration validation failure.
    #[error("invalid PQ config: {reason}")]
    InvalidConfig {
        /// Human-readable description.
        reason: &'static str,
    },

    /// k-means training did not converge within the iteration budget.
    #[error("k-means training failed for sub-vector {sub_index}: {reason}")]
    TrainingFailed {
        /// Zero-based sub-vector partition index.
        sub_index: usize,
        /// Failure description.
        reason: String,
    },

    /// Codebook centroid buffer does not match the configured shape.
    #[error("invalid codebook centroid layout: expected {expected} values, found {found}")]
    InvalidCodebookLayout {
        /// Expected flattened centroid buffer length from the codebook config.
        expected: usize,
        /// Actual flattened centroid buffer length.
        found: usize,
    },

    /// Query or vector dimension does not match the trained codebook.
    #[error("codebook dimension mismatch: expected {expected}, got {found}")]
    CodebookDimensionMismatch {
        /// Dimension the codebook was trained on.
        expected: usize,
        /// Dimension of the provided vector.
        found: usize,
    },

    /// Code length does not match the codebook's sub-vector count.
    #[error("code length mismatch: expected {expected} codes, got {found}")]
    CodeLengthMismatch {
        /// Expected number of codes (`n_sub`).
        expected: usize,
        /// Provided code length.
        found: usize,
    },

    /// Distance table length does not match the codebook's ADC layout.
    #[error("distance table length mismatch: expected {expected} entries, got {found}")]
    DistanceTableLengthMismatch {
        /// Expected number of table entries (`n_sub * n_centroids`).
        expected: usize,
        /// Provided table length.
        found: usize,
    },

    /// A code byte points outside the configured centroid range for a sub-vector.
    #[error("invalid code value at sub-vector {sub_index}: got {code}, expected < {n_centroids}")]
    InvalidCodeValue {
        /// Zero-based sub-vector partition index.
        sub_index: usize,
        /// Invalid centroid code.
        code: u8,
        /// Configured centroids per sub-quantizer.
        n_centroids: usize,
    },

    /// The vector store returned an error during training data extraction.
    #[error("vector store access failed during PQ training: {reason}")]
    VectorStoreAccess {
        /// Error description from the vector store layer.
        reason: String,
    },
}
