//! Typestate builders for DFRR search-pipeline sub-configs.
//!
//! Covers the five per-stage config types that together shape how the DFRR
//! search loop explores the graph: frontier buckets, pivot selection, cone
//! angular gating, landmark triangle bounds, and cluster-level ranking.
//!
//! All builders here are pure-optional (all fields default), mirroring the
//! canonical sca builder-in-builder shape:
//! `crates/ports/src/vectordb_requests.rs:400-505`. Struct-literal
//! construction continues to work unchanged — the builders are purely
//! additive.

use crate::builders::Build;
use crate::dfrr::cone::ConeConfig;
use crate::dfrr::frontier::{FrontierConfig, PullPolicy};
use crate::dfrr::landmarks::LandmarkConfig;
use crate::dfrr::pivots::PivotConfig;
use crate::dfrr::search::{ClusterRankingConfig, ClusterRankingStrategy};

// ---------------------------------------------------------------------------
// FrontierConfigBuilder (7 fields)
// ---------------------------------------------------------------------------

/// Builder for [`FrontierConfig`].
#[derive(Debug, Clone, Copy)]
pub struct FrontierConfigBuilder {
    config: FrontierConfig,
}

impl FrontierConfigBuilder {
    /// Start building a new [`FrontierConfig`] seeded with defaults.
    #[must_use]
    pub fn new() -> Self {
        Self {
            config: FrontierConfig::default(),
        }
    }

    /// Start from an explicit base config.
    #[must_use]
    pub const fn from_config(config: FrontierConfig) -> Self {
        Self { config }
    }

    /// Alias for [`Build::build`] (infallible).
    #[must_use]
    pub const fn finish(self) -> FrontierConfig {
        self.config
    }

    /// Set the number of rank-percentile buckets.
    #[must_use]
    pub const fn bucket_count(mut self, value: usize) -> Self {
        self.config.bucket_count = value;
        self
    }

    /// Set the maximum candidates to pull per `pull_small` call.
    #[must_use]
    pub const fn pull_size(mut self, value: usize) -> Self {
        self.config.pull_size = value;
        self
    }

    /// Set the bucket-size threshold that triggers median split.
    #[must_use]
    pub const fn split_threshold(mut self, value: usize) -> Self {
        self.config.split_threshold = value;
        self
    }

    /// Set whether CDF-quantile adaptive bucket widths are used.
    #[must_use]
    pub const fn adaptive_bucket_widths(mut self, enabled: bool) -> Self {
        self.config.adaptive_bucket_widths = enabled;
        self
    }

    /// Set whether boundaries are refined after first expansion pull.
    #[must_use]
    pub const fn refine_after_first_pull(mut self, enabled: bool) -> Self {
        self.config.refine_after_first_pull = enabled;
        self
    }

    /// Set the pull selection policy.
    #[must_use]
    pub const fn pull_policy(mut self, policy: PullPolicy) -> Self {
        self.config.pull_policy = policy;
        self
    }

    /// Set the hot-region boost factor.
    #[must_use]
    pub const fn hot_region_boost(mut self, factor: f32) -> Self {
        self.config.hot_region_boost = factor;
        self
    }
}

impl Default for FrontierConfigBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl Build for FrontierConfigBuilder {
    type Product = FrontierConfig;
    type Error = std::convert::Infallible;

    fn build(self) -> Result<Self::Product, Self::Error> {
        Ok(self.config)
    }
}

// ---------------------------------------------------------------------------
// PivotConfigBuilder (2 fields)
// ---------------------------------------------------------------------------

/// Builder for [`PivotConfig`].
#[derive(Debug, Clone, Copy)]
pub struct PivotConfigBuilder {
    config: PivotConfig,
}

impl PivotConfigBuilder {
    /// Start building a new [`PivotConfig`] seeded with defaults.
    #[must_use]
    pub fn new() -> Self {
        Self {
            config: PivotConfig::default(),
        }
    }

    /// Start from an explicit base config.
    #[must_use]
    pub const fn from_config(config: PivotConfig) -> Self {
        Self { config }
    }

    /// Alias for [`Build::build`] — runs [`PivotConfig::validate`].
    ///
    /// # Errors
    ///
    /// Returns [`crate::errors::PivotError`] when counts are invalid.
    pub const fn finish(self) -> Result<PivotConfig, crate::errors::PivotError> {
        match self.config.validate() {
            Ok(()) => Ok(self.config),
            Err(e) => Err(e),
        }
    }

    /// Set the base pivot count.
    #[must_use]
    pub const fn pivot_count(mut self, count: usize) -> Self {
        self.config.pivot_count = count;
        self
    }

    /// Set the base-level pivot multiplier.
    #[must_use]
    pub const fn base_level_pivot_multiplier(mut self, mult: usize) -> Self {
        self.config.base_level_pivot_multiplier = mult;
        self
    }
}

impl Default for PivotConfigBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl Build for PivotConfigBuilder {
    type Product = PivotConfig;
    type Error = crate::errors::PivotError;

    fn build(self) -> Result<Self::Product, Self::Error> {
        self.finish()
    }
}

// ---------------------------------------------------------------------------
// ConeConfigBuilder (4 fields)
// ---------------------------------------------------------------------------

/// Builder for [`ConeConfig`].
#[derive(Debug, Clone, Copy)]
pub struct ConeConfigBuilder {
    config: ConeConfig,
}

impl ConeConfigBuilder {
    /// Start building a new [`ConeConfig`] seeded with defaults.
    #[must_use]
    pub fn new() -> Self {
        Self {
            config: ConeConfig::default(),
        }
    }

    /// Start from an explicit base config.
    #[must_use]
    pub const fn from_config(config: ConeConfig) -> Self {
        Self { config }
    }

    /// Alias for [`Build::build`].
    ///
    /// # Errors
    ///
    /// Returns a [`ConeConfigBuilderError`] when the config fails
    /// [`ConeConfig::is_valid`] (bounds on theta values).
    pub fn finish(self) -> Result<ConeConfig, ConeConfigBuilderError> {
        if !self.config.is_valid() {
            return Err(ConeConfigBuilderError::InvalidThetaBounds);
        }
        Ok(self.config)
    }

    /// Enable/disable cone pruning.
    #[must_use]
    pub const fn enabled(mut self, enabled: bool) -> Self {
        self.config.enabled = enabled;
        self
    }

    /// Set the starting cone half-angle in radians.
    #[must_use]
    pub const fn initial_theta_max(mut self, theta: f32) -> Self {
        self.config.initial_theta_max = theta;
        self
    }

    /// Set whether `theta_max` narrows adaptively as top-K converges.
    #[must_use]
    pub const fn adaptive(mut self, adaptive: bool) -> Self {
        self.config.adaptive = adaptive;
        self
    }

    /// Set the minimum cone half-angle in radians.
    #[must_use]
    pub const fn min_theta(mut self, theta: f32) -> Self {
        self.config.min_theta = theta;
        self
    }
}

impl Default for ConeConfigBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl Build for ConeConfigBuilder {
    type Product = ConeConfig;
    type Error = ConeConfigBuilderError;

    fn build(self) -> Result<Self::Product, Self::Error> {
        self.finish()
    }
}

/// Validation error for [`ConeConfigBuilder`].
#[derive(Debug, Clone, Copy, thiserror::Error, PartialEq, Eq)]
pub enum ConeConfigBuilderError {
    /// Theta bounds failed [`ConeConfig::is_valid`].
    #[error("invalid cone theta bounds (non-finite, out of range, or min > initial)")]
    InvalidThetaBounds,
}

// ---------------------------------------------------------------------------
// LandmarkConfigBuilder (2 fields)
// ---------------------------------------------------------------------------

/// Builder for [`LandmarkConfig`].
#[derive(Debug, Clone, Copy)]
pub struct LandmarkConfigBuilder {
    config: LandmarkConfig,
}

impl LandmarkConfigBuilder {
    /// Start building a new [`LandmarkConfig`] seeded with defaults.
    #[must_use]
    pub fn new() -> Self {
        Self {
            config: LandmarkConfig::default(),
        }
    }

    /// Start from an explicit base config.
    #[must_use]
    pub const fn from_config(config: LandmarkConfig) -> Self {
        Self { config }
    }

    /// Alias for [`Build::build`] (infallible).
    #[must_use]
    pub const fn finish(self) -> LandmarkConfig {
        self.config
    }

    /// Enable/disable landmark-based lower bounds.
    #[must_use]
    pub const fn enabled(mut self, enabled: bool) -> Self {
        self.config.enabled = enabled;
        self
    }

    /// Set the number of landmarks.
    #[must_use]
    pub const fn n_landmarks(mut self, count: usize) -> Self {
        self.config.n_landmarks = count;
        self
    }
}

impl Default for LandmarkConfigBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl Build for LandmarkConfigBuilder {
    type Product = LandmarkConfig;
    type Error = std::convert::Infallible;

    fn build(self) -> Result<Self::Product, Self::Error> {
        Ok(self.config)
    }
}

// ---------------------------------------------------------------------------
// ClusterRankingConfigBuilder (3 fields)
// ---------------------------------------------------------------------------

/// Builder for [`ClusterRankingConfig`].
#[derive(Debug, Clone, Copy)]
pub struct ClusterRankingConfigBuilder {
    config: ClusterRankingConfig,
}

impl ClusterRankingConfigBuilder {
    /// Start building a new [`ClusterRankingConfig`] seeded with defaults.
    #[must_use]
    pub fn new() -> Self {
        Self {
            config: ClusterRankingConfig::default(),
        }
    }

    /// Start from an explicit base config.
    #[must_use]
    pub const fn from_config(config: ClusterRankingConfig) -> Self {
        Self { config }
    }

    /// Alias for [`Build::build`] (infallible).
    #[must_use]
    pub const fn finish(self) -> ClusterRankingConfig {
        self.config
    }

    /// Set the ranking strategy.
    #[must_use]
    pub const fn strategy(mut self, strategy: ClusterRankingStrategy) -> Self {
        self.config.strategy = strategy;
        self
    }

    /// Set the cluster budget cap.
    #[must_use]
    pub const fn cluster_budget(mut self, budget: Option<usize>) -> Self {
        self.config.cluster_budget = budget;
        self
    }

    /// Set the absolute exploration floor.
    #[must_use]
    pub const fn exploration_floor(mut self, floor: usize) -> Self {
        self.config.exploration_floor = floor;
        self
    }
}

impl Default for ClusterRankingConfigBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl Build for ClusterRankingConfigBuilder {
    type Product = ClusterRankingConfig;
    type Error = std::convert::Infallible;

    fn build(self) -> Result<Self::Product, Self::Error> {
        Ok(self.config)
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frontier_builder_defaults_match() {
        let built = FrontierConfigBuilder::new().finish();
        assert_eq!(built, FrontierConfig::default());
    }

    #[test]
    fn frontier_builder_chains() {
        let config = FrontierConfigBuilder::new()
            .bucket_count(16)
            .pull_size(8)
            .split_threshold(128)
            .adaptive_bucket_widths(false)
            .refine_after_first_pull(false)
            .pull_policy(PullPolicy::EigGuided)
            .hot_region_boost(2.0)
            .finish();
        assert_eq!(config.bucket_count, 16);
        assert_eq!(config.pull_size, 8);
        assert_eq!(config.split_threshold, 128);
        assert!(!config.adaptive_bucket_widths);
        assert!(!config.refine_after_first_pull);
        assert_eq!(config.pull_policy, PullPolicy::EigGuided);
        let diff = (config.hot_region_boost - 2.0_f32).abs();
        assert!(diff < f32::EPSILON);
    }

    #[test]
    fn pivot_builder_defaults_validate() {
        let config = PivotConfigBuilder::new()
            .finish()
            .unwrap_or_else(|_| panic!("default pivot config must validate"));
        assert_eq!(config, PivotConfig::default());
    }

    #[test]
    fn pivot_builder_rejects_zero_pivot_count() {
        let err = PivotConfigBuilder::new()
            .pivot_count(0)
            .finish()
            .unwrap_err();
        assert!(matches!(
            err,
            crate::errors::PivotError::InvalidPivotCount { count: 0 }
        ));
    }

    #[test]
    fn cone_builder_defaults_validate() {
        let config = ConeConfigBuilder::new().finish().unwrap_or_else(|_| {
            panic!("default cone config must validate");
        });
        assert_eq!(config, ConeConfig::default());
    }

    #[test]
    fn cone_builder_rejects_invalid_theta() {
        let err = ConeConfigBuilder::new()
            .initial_theta_max(-1.0)
            .finish()
            .unwrap_err();
        assert_eq!(err, ConeConfigBuilderError::InvalidThetaBounds);
    }

    #[test]
    fn landmark_builder_defaults_match() {
        assert_eq!(
            LandmarkConfigBuilder::new().finish(),
            LandmarkConfig::default()
        );
    }

    #[test]
    fn landmark_builder_toggles() {
        let config = LandmarkConfigBuilder::new()
            .enabled(false)
            .n_landmarks(32)
            .finish();
        assert!(!config.enabled);
        assert_eq!(config.n_landmarks, 32);
    }

    #[test]
    fn cluster_ranking_builder_defaults_match() {
        assert_eq!(
            ClusterRankingConfigBuilder::new().finish(),
            ClusterRankingConfig::default()
        );
    }

    #[test]
    fn cluster_ranking_builder_chains() {
        let config = ClusterRankingConfigBuilder::new()
            .strategy(ClusterRankingStrategy::LandmarkScore)
            .cluster_budget(Some(4))
            .exploration_floor(2)
            .finish();
        assert_eq!(config.strategy, ClusterRankingStrategy::LandmarkScore);
        assert_eq!(config.cluster_budget, Some(4));
        assert_eq!(config.exploration_floor, 2);
    }
}
