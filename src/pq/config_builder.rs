//! Typestate builders for PQ configuration types.
//!
//! Mirrors the canonical sca builder-in-builder pattern for
//! [`PQConfig`] and [`ShadowPQConfig`]. Both builders coexist with the
//! existing `for_dimension*` factory methods — those remain the canonical
//! entry points for dimension-derived defaults; the builders are for
//! callers who want to override individual fields fluently.

use crate::builders::Build;
use crate::pq::config::{PQConfig, ShadowPQConfig};
use crate::pq::error::PQError;

// ---------------------------------------------------------------------------
// PQConfigBuilder (4 fields)
// ---------------------------------------------------------------------------

/// Builder for [`PQConfig`] (product-quantization codebook tunables).
///
/// Seeds defaults from the raw [`PQConfig`] struct defaults (all zero in the
/// current shape — dimension-derived defaults come from
/// [`PQConfig::for_dimension`] factories). Prefer `from_config` when
/// overriding a dimension-derived baseline.
#[derive(Debug, Clone, Copy)]
pub struct PQConfigBuilder {
    config: PQConfig,
}

impl PQConfigBuilder {
    /// Start building a new [`PQConfig`] seeded with zero defaults.
    ///
    /// Most callers prefer [`PQConfig::for_dimension`] or a sibling
    /// factory, then [`PQConfigBuilder::from_config`] to override fields.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            config: PQConfig {
                n_sub: 0,
                n_centroids: 0,
                min_training_vectors: 0,
                sub_dim: 0,
            },
        }
    }

    /// Start from an explicit base config (typical entry from `for_dimension`).
    #[must_use]
    pub const fn from_config(config: PQConfig) -> Self {
        Self { config }
    }

    /// Alias for [`Build::build`] — validates against the supplied dimension.
    ///
    /// # Errors
    ///
    /// Returns [`PQError`] when [`PQConfig::validate`] rejects the config
    /// for the given dimension (e.g., `n_sub * sub_dim != dimension`,
    /// zero fields, or `n_centroids > 256`).
    pub fn finish_for_dimension(self, dimension: usize) -> Result<PQConfig, PQError> {
        self.config.validate(dimension)?;
        Ok(self.config)
    }

    /// Return the staged config without dimension validation.
    ///
    /// Preserves the struct-literal path for existing callers; validation
    /// still runs wherever [`PQConfig::validate`] is invoked by the kernel.
    #[must_use]
    pub const fn finish_unchecked(self) -> PQConfig {
        self.config
    }

    /// Set `n_sub` (number of sub-vectors).
    #[must_use]
    pub const fn n_sub(mut self, value: usize) -> Self {
        self.config.n_sub = value;
        self
    }

    /// Set `n_centroids` (centroids per sub-quantizer).
    #[must_use]
    pub const fn n_centroids(mut self, value: usize) -> Self {
        self.config.n_centroids = value;
        self
    }

    /// Set `min_training_vectors`.
    #[must_use]
    pub const fn min_training_vectors(mut self, value: usize) -> Self {
        self.config.min_training_vectors = value;
        self
    }

    /// Set `sub_dim`.
    #[must_use]
    pub const fn sub_dim(mut self, value: usize) -> Self {
        self.config.sub_dim = value;
        self
    }
}

impl Default for PQConfigBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl Build for PQConfigBuilder {
    type Product = PQConfig;
    type Error = std::convert::Infallible;

    /// Returns the staged [`PQConfig`] without dimension validation.
    ///
    /// Use [`PQConfigBuilder::finish_for_dimension`] when validation is
    /// required inside the builder boundary. Otherwise the kernel validates
    /// at construction time via [`PQConfig::validate`].
    fn build(self) -> Result<Self::Product, Self::Error> {
        Ok(self.config)
    }
}

// ---------------------------------------------------------------------------
// ShadowPQConfigBuilder (4 fields)
// ---------------------------------------------------------------------------

/// Builder for [`ShadowPQConfig`] (Lane 3 parasitic PQ instrumentation).
#[derive(Debug, Clone, Copy)]
pub struct ShadowPQConfigBuilder {
    enabled: bool,
    sample_rate: f32,
    codebook: PQConfig,
    seed: u64,
}

impl ShadowPQConfigBuilder {
    /// Start building from a baseline [`ShadowPQConfig`].
    #[must_use]
    pub const fn from_config(config: ShadowPQConfig) -> Self {
        Self {
            enabled: config.enabled,
            sample_rate: config.sample_rate,
            codebook: config.codebook,
            seed: config.seed,
        }
    }

    /// Enable/disable shadow PQ collection.
    #[must_use]
    pub const fn enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }

    /// Set the sampling fraction.
    #[must_use]
    pub const fn sample_rate(mut self, rate: f32) -> Self {
        self.sample_rate = rate;
        self
    }

    /// Set the codebook config directly.
    #[must_use]
    pub const fn codebook(mut self, codebook: PQConfig) -> Self {
        self.codebook = codebook;
        self
    }

    /// Set the codebook from a nested builder.
    #[must_use]
    pub const fn codebook_from_builder(mut self, builder: PQConfigBuilder) -> Self {
        self.codebook = builder.finish_unchecked();
        self
    }

    /// Set the RNG seed.
    #[must_use]
    pub const fn seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Alias for [`Build::build`] (infallible).
    #[must_use]
    pub const fn finish(self) -> ShadowPQConfig {
        ShadowPQConfig {
            enabled: self.enabled,
            sample_rate: self.sample_rate,
            codebook: self.codebook,
            seed: self.seed,
        }
    }
}

impl Build for ShadowPQConfigBuilder {
    type Product = ShadowPQConfig;
    type Error = std::convert::Infallible;

    fn build(self) -> Result<Self::Product, Self::Error> {
        Ok(self.finish())
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pq_builder_from_config_preserves_fields() {
        let base = PQConfig::for_dimension(384).unwrap_or_else(|_| panic!("384 divides 8"));
        let built = PQConfigBuilder::from_config(base).finish_unchecked();
        assert_eq!(built, base);
    }

    #[test]
    fn pq_builder_chains_and_validates() {
        let built = PQConfigBuilder::new()
            .n_sub(48)
            .n_centroids(256)
            .sub_dim(8)
            .min_training_vectors(2560)
            .finish_for_dimension(384)
            .unwrap_or_else(|_| panic!("384 = 48*8 is valid"));
        assert_eq!(built.n_sub, 48);
        assert_eq!(built.sub_dim, 8);
    }

    #[test]
    fn pq_builder_rejects_dim_mismatch() {
        let err = PQConfigBuilder::new()
            .n_sub(48)
            .n_centroids(256)
            .sub_dim(8)
            .min_training_vectors(2560)
            .finish_for_dimension(385)
            .unwrap_err();
        // PQConfig::validate returns ConfigDimensionMismatch when
        // n_sub * sub_dim != dimension (not the factory-level DimensionMismatch).
        assert!(matches!(err, PQError::ConfigDimensionMismatch { .. }));
    }

    #[test]
    fn shadow_pq_builder_from_config_roundtrips() {
        let base =
            ShadowPQConfig::for_dimension(384).unwrap_or_else(|_| panic!("dimension validates"));
        let built = ShadowPQConfigBuilder::from_config(base).finish();
        assert_eq!(built, base);
    }

    #[test]
    fn shadow_pq_builder_accepts_codebook_builder() {
        let base =
            ShadowPQConfig::for_dimension(768).unwrap_or_else(|_| panic!("dimension validates"));
        let built = ShadowPQConfigBuilder::from_config(base)
            .codebook_from_builder(PQConfigBuilder::from_config(base.codebook).n_centroids(128))
            .seed(0xDEAD_BEEF_CAFE_F00D)
            .finish();
        assert_eq!(built.codebook.n_centroids, 128);
        assert_eq!(built.seed, 0xDEAD_BEEF_CAFE_F00D);
    }
}
