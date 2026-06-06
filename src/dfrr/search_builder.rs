//! Typestate builder for [`DfrrLoopConfig`].
//!
//! `DfrrLoopConfig` has 23 fields, all with serde defaults, so the builder is
//! "pure-optional": no required fields (`Need` markers), `Build` sits directly
//! on the builder. This mirrors the sca canonical builder-in-builder pattern
//! (`crates/ports/src/vectordb_requests.rs:400-505`) while acknowledging that
//! `DfrrLoopConfig` carries no mandatory inputs.
//!
//! The builder's value is not compile-time enforcement of required fields but
//! version-stable incremental field addition: new fields land as new setters
//! plus a `Default` impl update — never a breaking struct-literal change.
//!
//! # Newtype ergonomics
//!
//! Fields wrapped in newtypes (`MaxIterations`, `EfSearch`, `Bq1Threshold`)
//! expose **two** setters each:
//! - `.ef_search(EfSearch::try_from(64)?)` — exact newtype, no allocation.
//! - `.ef_search_raw(64u32)` — raw primitive, returns [`DfrrLoopConfigError`]
//!   on invalid input; validation preserved.

use super::search::{
    Bq1Threshold, Bq1ThresholdMode, CandidateEvalParallelism, ClusterRankingConfig, DfrrLoopConfig,
    FrontierRankSurface, LandmarkUsePolicy, MaxIterations, PercentileTransportMode, PqScoringMode,
};
use crate::builders::Build;
use crate::config::EfSearch;
use crate::dfrr::cone::ConeConfig;
use crate::dfrr::frontier::FrontierConfig;
use crate::dfrr::pivots::PivotConfig;
use thiserror::Error;

/// Builder for [`DfrrLoopConfig`].
///
/// All fields are optional (backed by serde defaults). Construct with
/// [`DfrrLoopConfigBuilder::new`], apply setters in any order, then call
/// [`Build::build`] (or the alias [`DfrrLoopConfigBuilder::finish`]) to obtain
/// the final [`DfrrLoopConfig`].
#[derive(Debug, Clone)]
pub struct DfrrLoopConfigBuilder {
    config: DfrrLoopConfig,
}

/// Errors returned by raw-primitive setters that perform newtype validation.
#[derive(Debug, Clone, Error, PartialEq, Eq)]
pub enum DfrrLoopConfigError {
    /// `ef_search` raw value failed [`EfSearch::try_from`].
    #[error("invalid ef_search: {0}")]
    InvalidEfSearch(String),
    /// `max_iterations` raw value failed [`MaxIterations::try_from`].
    #[error("invalid max_iterations: {0}")]
    InvalidMaxIterations(String),
    /// `bq1_threshold` raw value failed [`Bq1Threshold::try_from`].
    #[error("invalid bq1_threshold: {0}")]
    InvalidBq1Threshold(String),
}

impl DfrrLoopConfigBuilder {
    /// Start building a new [`DfrrLoopConfig`] seeded with defaults.
    #[must_use]
    pub fn new() -> Self {
        Self {
            config: DfrrLoopConfig::default(),
        }
    }

    /// Start from an explicit base config (useful for partial overrides).
    #[must_use]
    pub const fn from_config(config: DfrrLoopConfig) -> Self {
        Self { config }
    }

    /// Alias for [`Build::build`] (infallible for this builder).
    ///
    /// `DfrrLoopConfigBuilder` has no cross-field invariants; all values
    /// surface at their typed or raw setter boundary.
    #[must_use]
    pub const fn finish(self) -> DfrrLoopConfig {
        self.config
    }

    // -----------------------------------------------------------------------
    // Sub-config setters
    // -----------------------------------------------------------------------

    /// Set the frontier bucket configuration.
    #[must_use]
    pub const fn frontier(mut self, frontier: FrontierConfig) -> Self {
        self.config.frontier = frontier;
        self
    }

    /// Set the frontier rank surface used for ordering.
    #[must_use]
    pub const fn frontier_rank_surface(mut self, surface: FrontierRankSurface) -> Self {
        self.config.frontier_rank_surface = surface;
        self
    }

    /// Set the percentile transport calibration mode.
    #[must_use]
    pub const fn percentile_transport_mode(mut self, mode: PercentileTransportMode) -> Self {
        self.config.percentile_transport_mode = mode;
        self
    }

    /// Set the pivot selection configuration.
    #[must_use]
    pub const fn pivots(mut self, pivots: PivotConfig) -> Self {
        self.config.pivots = pivots;
        self
    }

    /// Set the cone-based angular pruning configuration.
    #[must_use]
    pub const fn cone(mut self, cone: ConeConfig) -> Self {
        self.config.cone = cone;
        self
    }

    /// Set the cluster ranking configuration.
    #[must_use]
    pub const fn cluster_ranking(mut self, cluster_ranking: ClusterRankingConfig) -> Self {
        self.config.cluster_ranking = cluster_ranking;
        self
    }

    // -----------------------------------------------------------------------
    // Newtype-wrapped integers: typed setter + raw TryFrom fallible variant
    // -----------------------------------------------------------------------

    /// Set `max_iterations` using the validated newtype.
    #[must_use]
    pub const fn max_iterations(mut self, value: MaxIterations) -> Self {
        self.config.max_iterations = value;
        self
    }

    /// Set `max_iterations` from a raw `usize`.
    ///
    /// # Errors
    ///
    /// Returns [`DfrrLoopConfigError::InvalidMaxIterations`] when `value == 0`.
    pub fn max_iterations_raw(mut self, value: usize) -> Result<Self, DfrrLoopConfigError> {
        self.config.max_iterations =
            MaxIterations::try_from(value).map_err(DfrrLoopConfigError::InvalidMaxIterations)?;
        Ok(self)
    }

    /// Set `ef_search` using the validated newtype.
    #[must_use]
    pub const fn ef_search(mut self, value: EfSearch) -> Self {
        self.config.ef_search = value;
        self
    }

    /// Set `ef_search` from a raw `u32`.
    ///
    /// # Errors
    ///
    /// Returns [`DfrrLoopConfigError::InvalidEfSearch`] when `value == 0`.
    pub fn ef_search_raw(mut self, value: u32) -> Result<Self, DfrrLoopConfigError> {
        self.config.ef_search =
            EfSearch::try_from(value).map_err(DfrrLoopConfigError::InvalidEfSearch)?;
        Ok(self)
    }

    // -----------------------------------------------------------------------
    // BQ1 knobs
    // -----------------------------------------------------------------------

    /// Set the BQ1 Hamming-distance threshold (typed newtype).
    #[must_use]
    pub const fn bq1_threshold(mut self, value: Option<Bq1Threshold>) -> Self {
        self.config.bq1_threshold = value;
        self
    }

    /// Set `bq1_threshold` from a raw `f32`.
    ///
    /// # Errors
    ///
    /// Returns [`DfrrLoopConfigError::InvalidBq1Threshold`] when the value is
    /// outside `[0.0, 1.0]` or non-finite.
    pub fn bq1_threshold_raw(mut self, value: f32) -> Result<Self, DfrrLoopConfigError> {
        let threshold =
            Bq1Threshold::try_from(value).map_err(DfrrLoopConfigError::InvalidBq1Threshold)?;
        self.config.bq1_threshold = Some(threshold);
        Ok(self)
    }

    /// Set the BQ1 threshold interpretation mode.
    #[must_use]
    pub const fn bq1_threshold_mode(mut self, mode: Bq1ThresholdMode) -> Self {
        self.config.bq1_threshold_mode = mode;
        self
    }

    /// Set the BQ1 percentile-assist sample count.
    #[must_use]
    pub const fn bq1_percentile_assist_sample_count(mut self, count: Option<usize>) -> Self {
        self.config.bq1_percentile_assist_sample_count = count;
        self
    }

    /// Set the BQ1 percentile-assist target rank (typed newtype).
    #[must_use]
    pub const fn bq1_percentile_assist_target_rank(mut self, target: Option<Bq1Threshold>) -> Self {
        self.config.bq1_percentile_assist_target_rank = target;
        self
    }

    /// Set the BQ1 percentile-assist target rank from a raw `f32`.
    ///
    /// # Errors
    ///
    /// Returns [`DfrrLoopConfigError::InvalidBq1Threshold`] when the value is
    /// outside `[0.0, 1.0]` or non-finite.
    pub fn bq1_percentile_assist_target_rank_raw(
        mut self,
        value: f32,
    ) -> Result<Self, DfrrLoopConfigError> {
        let rank =
            Bq1Threshold::try_from(value).map_err(DfrrLoopConfigError::InvalidBq1Threshold)?;
        self.config.bq1_percentile_assist_target_rank = Some(rank);
        Ok(self)
    }

    // -----------------------------------------------------------------------
    // Boolean / scalar knobs
    // -----------------------------------------------------------------------

    /// Toggle the exhaustion guard (re-seed when frontier empties early).
    #[must_use]
    pub const fn enable_exhaustion_guard(mut self, enabled: bool) -> Self {
        self.config.enable_exhaustion_guard = enabled;
        self
    }

    /// Set the PQ scoring mode (when true cosine is computed).
    #[must_use]
    pub const fn pq_scoring_mode(mut self, mode: PqScoringMode) -> Self {
        self.config.pq_scoring_mode = mode;
        self
    }

    /// Set the landmark-use policy.
    #[must_use]
    pub const fn landmark_use(mut self, policy: LandmarkUsePolicy) -> Self {
        self.config.landmark_use = policy;
        self
    }

    /// Set the inner candidate-evaluation Rayon toggle.
    #[must_use]
    pub const fn candidate_eval_parallelism(mut self, mode: CandidateEvalParallelism) -> Self {
        self.config.candidate_eval_parallelism = mode;
        self
    }

    // -----------------------------------------------------------------------
    // Routing gate knobs
    // -----------------------------------------------------------------------

    /// Set the pull-count warmup before statistical routing engages.
    #[must_use]
    pub const fn routing_warmup_pull_count(mut self, count: usize) -> Self {
        self.config.routing_warmup_pull_count = count;
        self
    }

    /// Set the minimum filter checks required per bucket before gate participation.
    #[must_use]
    pub const fn routing_min_bucket_filter_checks(mut self, count: u32) -> Self {
        self.config.routing_min_bucket_filter_checks = count;
        self
    }

    /// Set the minimum witness samples required per bucket before gate participation.
    #[must_use]
    pub const fn routing_min_bucket_witness_samples(mut self, count: u32) -> Self {
        self.config.routing_min_bucket_witness_samples = count;
        self
    }

    /// Set the minimum pull samples required per bucket before gate participation.
    #[must_use]
    pub const fn routing_min_bucket_pull_samples(mut self, count: u32) -> Self {
        self.config.routing_min_bucket_pull_samples = count;
        self
    }

    /// Set the stable EMA alpha used once routing has enough evidence.
    #[must_use]
    pub const fn routing_stable_alpha(mut self, alpha: f64) -> Self {
        self.config.routing_stable_alpha = alpha;
        self
    }

    /// Set the high-information EMA alpha used under especially informative evidence.
    #[must_use]
    pub const fn routing_high_info_alpha(mut self, alpha: f64) -> Self {
        self.config.routing_high_info_alpha = alpha;
        self
    }

    /// Set the signed recent-win bias for the statistical gate.
    #[must_use]
    pub const fn routing_recent_win_bias(mut self, bias: f64) -> Self {
        self.config.routing_recent_win_bias = bias;
        self
    }
}

impl Default for DfrrLoopConfigBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl Build for DfrrLoopConfigBuilder {
    type Product = DfrrLoopConfig;
    type Error = std::convert::Infallible;

    fn build(self) -> Result<Self::Product, Self::Error> {
        Ok(self.config)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_match_manual_construction() {
        let via_builder = DfrrLoopConfigBuilder::new().finish();
        let direct = DfrrLoopConfig::default();
        assert_eq!(via_builder, direct);
    }

    #[test]
    fn typed_ef_search_setter_round_trips() {
        let ef = EfSearch::try_from(128_u32).unwrap_or(EfSearch::DEFAULT);
        let config = DfrrLoopConfigBuilder::new().ef_search(ef).finish();
        assert_eq!(config.ef_search, ef);
    }

    #[test]
    fn raw_ef_search_setter_validates() {
        let config = DfrrLoopConfigBuilder::new()
            .ef_search_raw(64)
            .and_then(|b| b.max_iterations_raw(32))
            .unwrap_or_else(|_| panic!("valid values must succeed"))
            .finish();
        assert_eq!(u32::from(config.ef_search), 64);
        assert_eq!(usize::from(config.max_iterations), 32);
    }

    #[test]
    fn raw_ef_search_rejects_zero() {
        let err = DfrrLoopConfigBuilder::new().ef_search_raw(0).unwrap_err();
        assert!(matches!(err, DfrrLoopConfigError::InvalidEfSearch(_)));
    }

    #[test]
    fn raw_max_iterations_rejects_zero() {
        let err = DfrrLoopConfigBuilder::new()
            .max_iterations_raw(0)
            .unwrap_err();
        assert!(matches!(err, DfrrLoopConfigError::InvalidMaxIterations(_)));
    }

    #[test]
    fn raw_bq1_threshold_rejects_out_of_range() {
        let err = DfrrLoopConfigBuilder::new()
            .bq1_threshold_raw(1.5)
            .unwrap_err();
        assert!(matches!(err, DfrrLoopConfigError::InvalidBq1Threshold(_)));
    }

    #[test]
    fn typed_bq1_threshold_setter_accepts_none() {
        let config = DfrrLoopConfigBuilder::new().bq1_threshold(None).finish();
        assert!(config.bq1_threshold.is_none());
    }

    #[test]
    fn raw_bq1_threshold_sets_some() {
        let config = DfrrLoopConfigBuilder::new()
            .bq1_threshold_raw(0.25)
            .unwrap_or_else(|_| panic!("valid input"))
            .finish();
        let threshold = config.bq1_threshold.unwrap_or_else(|| {
            panic!("threshold must be set");
        });
        let diff = (f32::from(threshold) - 0.25_f32).abs();
        assert!(diff < f32::EPSILON);
    }

    #[test]
    fn from_config_preserves_base() {
        let mut base = DfrrLoopConfig::default();
        base.routing_warmup_pull_count = 42;
        let built = DfrrLoopConfigBuilder::from_config(base)
            .routing_stable_alpha(0.2)
            .finish();
        assert_eq!(built.routing_warmup_pull_count, 42);
        assert!((built.routing_stable_alpha - 0.2_f64).abs() < f64::EPSILON);
    }

    #[test]
    fn build_trait_returns_ok() {
        let config = DfrrLoopConfigBuilder::new().build().unwrap_or_else(|e| {
            let _: std::convert::Infallible = e;
            unreachable!();
        });
        assert_eq!(config, DfrrLoopConfig::default());
    }
}
