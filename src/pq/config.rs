//! Product Quantization configuration types.
//!
//! Config chain: `.env > config.toml > PQConfig::for_dimension(dim)` default.
//! All fields are overridable; `for_dimension` provides dimension-aware defaults.

use super::error::PQError;
use serde::{Deserialize, Serialize};

/// Default sub-vector dimensionality.
///
/// Larger `sub_dim` = fewer sub-vectors = tighter approximation but coarser
/// quantization. For 384-dim: `sub_dim=192` gives `n_sub=2` (minimal quantization),
/// `sub_dim=8` gives `n_sub=48` (aggressive). Starting high for correctness.
/// Default sub-vector dimensionality. `sub_dim = 8` is the standard PQ sweet
/// spot: 384-dim → 48 sub-vectors, 1024-dim → 128 sub-vectors. Each
/// sub-quantizer sees 8 dimensions — enough for meaningful clustering without
/// exponential centroid count.
const DEFAULT_SUB_DIM: usize = 8;

/// Default centroids per sub-quantizer (u8 code space).
const DEFAULT_N_CENTROIDS: usize = 256;

/// Default minimum training vectors as a multiple of centroids.
///
/// k-means needs enough data per centroid for stable convergence.
/// 10× centroids ≈ 2,560 vectors is the minimum for reasonable
/// codebook quality with 256 centroids. Prior value of 40× (10,240)
/// blocked PQ entirely on small corpora (< 5K vectors).
const DEFAULT_MIN_TRAINING_MULTIPLIER: usize = 10;

/// Default shadow PQ sample rate (1.0 = every pair).
const DEFAULT_SAMPLE_RATE: f32 = 1.0;

/// Product Quantization configuration — dimension-aware, fully configurable.
///
/// Use [`PQConfig::for_dimension`] to compute sensible defaults for a given
/// embedding dimensionality, then override individual fields as needed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PQConfig {
    /// Number of sub-vectors the full vector is partitioned into.
    /// Inferred as `dimension / sub_dim` by [`for_dimension`](Self::for_dimension).
    pub n_sub: usize,
    /// Centroids per sub-quantizer. Typically 256 to fit in a `u8` code.
    pub n_centroids: usize,
    /// Minimum training vectors required before codebook training proceeds.
    pub min_training_vectors: usize,
    /// Target sub-vector dimensionality.
    pub sub_dim: usize,
}

impl PQConfig {
    /// Compute dimension-aware defaults.
    ///
    /// Standard sweet spot: `sub_dim = 8`.
    /// - 384-dim (`MiniLM`) → `n_sub = 48`
    /// - 768-dim (larger models) → `n_sub = 96`
    ///
    /// # Errors
    ///
    /// Returns [`PQError::DimensionMismatch`] if `dimension` is not evenly
    /// divisible by the default `sub_dim` (8), or [`PQError::InvalidConfig`]
    /// if `dimension` is zero.
    pub const fn for_dimension(dimension: usize) -> Result<Self, PQError> {
        Self::for_dimension_with_sub_dim(dimension, DEFAULT_SUB_DIM)
    }

    /// Compute defaults from a target number of sub-vectors.
    ///
    /// `sub_dim` is derived: `sub_dim = dimension / n_sub`. This is the
    /// preferred API when switching embedding models — specify `n_sub` and
    /// let `sub_dim` adapt to the model's dimensionality.
    ///
    /// # Errors
    ///
    /// Returns [`PQError::DimensionMismatch`] if `dimension` is not evenly
    /// divisible by `n_sub`, or [`PQError::InvalidConfig`] if either is zero.
    pub const fn for_dimension_with_n_sub(dimension: usize, n_sub: usize) -> Result<Self, PQError> {
        if n_sub == 0 {
            return Err(PQError::InvalidConfig {
                reason: "n_sub must be > 0",
            });
        }
        if dimension == 0 {
            return Err(PQError::InvalidConfig {
                reason: "dimension must be > 0",
            });
        }
        let remainder = dimension % n_sub;
        if remainder != 0 {
            return Err(PQError::DimensionMismatch {
                dimension,
                sub_dim: dimension / n_sub, // approximate for error context
                remainder,
            });
        }
        let sub_dim = dimension / n_sub;
        Self::for_dimension_with_sub_dim(dimension, sub_dim)
    }

    /// Compute defaults with a custom sub-vector dimensionality.
    ///
    /// # Errors
    ///
    /// Returns [`PQError::DimensionMismatch`] if `dimension` is not evenly
    /// divisible by `sub_dim`, or [`PQError::InvalidConfig`] if either is zero.
    pub const fn for_dimension_with_sub_dim(
        dimension: usize,
        sub_dim: usize,
    ) -> Result<Self, PQError> {
        if dimension == 0 {
            return Err(PQError::InvalidConfig {
                reason: "dimension must be > 0",
            });
        }
        if sub_dim == 0 {
            return Err(PQError::InvalidConfig {
                reason: "sub_dim must be > 0",
            });
        }

        let remainder = dimension % sub_dim;
        if remainder != 0 {
            return Err(PQError::DimensionMismatch {
                dimension,
                sub_dim,
                remainder,
            });
        }

        let n_sub = dimension / sub_dim;
        Ok(Self {
            n_sub,
            n_centroids: DEFAULT_N_CENTROIDS,
            min_training_vectors: DEFAULT_N_CENTROIDS * DEFAULT_MIN_TRAINING_MULTIPLIER,
            sub_dim,
        })
    }

    /// Validate this configuration against a concrete vector dimension.
    ///
    /// # Errors
    ///
    /// Returns [`PQError`] if the config is internally inconsistent or
    /// incompatible with the given dimension.
    pub const fn validate(&self, dimension: usize) -> Result<(), PQError> {
        if self.n_sub == 0 {
            return Err(PQError::InvalidConfig {
                reason: "n_sub must be > 0",
            });
        }
        if self.n_centroids == 0 {
            return Err(PQError::InvalidConfig {
                reason: "n_centroids must be > 0",
            });
        }
        if self.sub_dim == 0 {
            return Err(PQError::InvalidConfig {
                reason: "sub_dim must be > 0",
            });
        }
        if self.n_centroids > 256 {
            return Err(PQError::InvalidConfig {
                reason: "n_centroids must be <= 256 (u8 code space)",
            });
        }
        let expected_dim = self.n_sub * self.sub_dim;
        if expected_dim != dimension {
            return Err(PQError::ConfigDimensionMismatch {
                expected: expected_dim,
                found: dimension,
            });
        }
        Ok(())
    }
}

/// Shadow PQ collector configuration.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ShadowPQConfig {
    /// Whether shadow PQ collection is enabled.
    pub enabled: bool,
    /// Fraction of query-candidate pairs to sample (0.0–1.0).
    pub sample_rate: f32,
    /// PQ codebook configuration (dimension-aware, overridable).
    pub codebook: PQConfig,
    /// Deterministic RNG seed for sampling and k-means training.
    pub seed: u64,
}

impl ShadowPQConfig {
    /// Build a shadow PQ config for the given embedding dimension.
    ///
    /// # Errors
    ///
    /// Returns [`PQError`] if the dimension is incompatible with PQ defaults.
    pub fn for_dimension(dimension: usize) -> Result<Self, PQError> {
        Ok(Self {
            enabled: true,
            sample_rate: DEFAULT_SAMPLE_RATE,
            codebook: PQConfig::for_dimension(dimension)?,
            seed: 0x5148_4457_5046_5100, // "SHADOWPQ\0" as u64
        })
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn for_dimension_384_produces_48_sub_vectors() {
        let config = PQConfig::for_dimension(384).unwrap();
        assert_eq!(config.n_sub, 48);
        assert_eq!(config.sub_dim, 8);
        assert_eq!(config.n_centroids, 256);
    }

    #[test]
    fn for_dimension_768_produces_96_sub_vectors() {
        let config = PQConfig::for_dimension(768).unwrap();
        assert_eq!(config.n_sub, 96);
        assert_eq!(config.sub_dim, 8);
    }

    #[test]
    fn for_dimension_1024_produces_128_sub_vectors() {
        let config = PQConfig::for_dimension(1024).unwrap();
        assert_eq!(config.n_sub, 128);
        assert_eq!(config.sub_dim, 8);
    }

    #[test]
    fn for_dimension_with_n_sub_computes_sub_dim() {
        let config = PQConfig::for_dimension_with_n_sub(384, 48).unwrap();
        assert_eq!(config.n_sub, 48);
        assert_eq!(config.sub_dim, 8);

        let config = PQConfig::for_dimension_with_n_sub(1024, 32).unwrap();
        assert_eq!(config.n_sub, 32);
        assert_eq!(config.sub_dim, 32);
    }

    #[test]
    fn for_dimension_zero_returns_error() {
        let err = PQConfig::for_dimension(0).unwrap_err();
        assert!(matches!(err, PQError::InvalidConfig { .. }));
    }

    #[test]
    fn for_dimension_not_divisible_returns_error() {
        let err = PQConfig::for_dimension(385).unwrap_err();
        assert!(matches!(
            err,
            PQError::DimensionMismatch {
                sub_dim: 8,
                remainder: 1,
                ..
            }
        ));
    }

    #[test]
    fn validate_catches_mismatch() {
        let config = PQConfig::for_dimension(384).unwrap();
        let err = config.validate(768).unwrap_err();
        assert!(matches!(
            err,
            PQError::ConfigDimensionMismatch {
                expected: 384,
                found: 768
            }
        ));
    }

    #[test]
    fn validate_passes_for_matching_dimension() {
        let config = PQConfig::for_dimension(384).unwrap();
        config.validate(384).unwrap();
    }

    #[test]
    fn shadow_config_for_dimension_384() {
        let config = ShadowPQConfig::for_dimension(384).unwrap();
        assert!(config.enabled);
        assert!((config.sample_rate - 1.0).abs() < f32::EPSILON);
        assert_eq!(config.codebook.n_sub, 48);
    }
}
