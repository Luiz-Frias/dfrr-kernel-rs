//! Typestate builders for the kernel-root configuration family.
//!
//! This module houses the "outer" builders that assemble configs defined in
//! `src/config.rs`: [`DfrrKernelConfigBuilder`] (top-level), plus builders for
//! graph, clustering, balance, and PQ-bound sub-configs (added in later
//! commits). They share the canonical sca typestate alphabet via
//! `crate::builders::{Need, Have, MaybeField, Build}`.
//!
//! All kernel configs carry serde defaults, so each builder here is
//! pure-optional: `Build` implements directly and returns `Infallible`.
//! The pattern's payoff is version-stable field addition plus a fluent,
//! method-chained alternative to struct-literal construction — identical to
//! the sca layer that consumes these configs.

use crate::builders::Build;
use crate::config::{
    BalanceConstraint, ClusterCount, ClusteringAlgorithm, ClusteringConfig, DfrrConfig,
    DfrrKernelConfig, DfrrVectorRuntimePathKind, PQBoundConfig, QueryRankStrategyKind,
};
use crate::dfrr::landmarks::LandmarkConfig;
use crate::dfrr::search::DfrrLoopConfig;
use crate::errors::DfrrConfigError;
use crate::pq::config::ShadowPQConfig;
use thiserror::Error;

// ---------------------------------------------------------------------------
// DfrrKernelConfigBuilder
// ---------------------------------------------------------------------------

/// Builder for [`DfrrKernelConfig`].
///
/// All 7 fields carry defaults (via `Default` and/or serde defaults) so this
/// is a pure-optional builder. Setters return `Self` and the `Build` impl is
/// infallible.
#[derive(Debug, Clone, Copy)]
pub struct DfrrKernelConfigBuilder {
    config: DfrrKernelConfig,
}

impl DfrrKernelConfigBuilder {
    /// Start building a new [`DfrrKernelConfig`] seeded with defaults.
    #[must_use]
    pub fn new() -> Self {
        Self {
            config: DfrrKernelConfig::default(),
        }
    }

    /// Start from an explicit base config (useful for partial overrides).
    #[must_use]
    pub const fn from_config(config: DfrrKernelConfig) -> Self {
        Self { config }
    }

    /// Alias for [`Build::build`] (infallible for this builder).
    #[must_use]
    pub const fn finish(self) -> DfrrKernelConfig {
        self.config
    }

    /// Set the loop configuration.
    #[must_use]
    pub const fn loop_config(mut self, loop_config: DfrrLoopConfig) -> Self {
        self.config.loop_config = loop_config;
        self
    }

    /// Set the graph (HNSW-style) build configuration.
    #[must_use]
    pub const fn graph_config(mut self, graph_config: DfrrConfig) -> Self {
        self.config.graph_config = graph_config;
        self
    }

    /// Set the clustering configuration.
    #[must_use]
    pub const fn clustering(mut self, clustering: ClusteringConfig) -> Self {
        self.config.clustering = clustering;
        self
    }

    /// Set the versioned vector runtime path.
    #[must_use]
    pub const fn vector_runtime_path(mut self, path: DfrrVectorRuntimePathKind) -> Self {
        self.config.vector_runtime_path = path;
        self
    }

    /// Set the shadow PQ instrumentation configuration.
    #[must_use]
    pub const fn shadow_pq(mut self, shadow_pq: Option<ShadowPQConfig>) -> Self {
        self.config.shadow_pq = shadow_pq;
        self
    }

    /// Set the landmark configuration.
    #[must_use]
    pub const fn landmark(mut self, landmark: Option<LandmarkConfig>) -> Self {
        self.config.landmark = landmark;
        self
    }

    /// Set the PQ upper-bound activation configuration.
    #[must_use]
    pub const fn pq_bound(mut self, pq_bound: Option<PQBoundConfig>) -> Self {
        self.config.pq_bound = pq_bound;
        self
    }
}

impl Default for DfrrKernelConfigBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl Build for DfrrKernelConfigBuilder {
    type Product = DfrrKernelConfig;
    type Error = std::convert::Infallible;

    fn build(self) -> Result<Self::Product, Self::Error> {
        Ok(self.config)
    }
}

// ---------------------------------------------------------------------------
// Raw-primitive validation errors shared by the graph + clustering builders.
// ---------------------------------------------------------------------------

/// Errors returned by raw-primitive setters on kernel config builders.
#[derive(Debug, Clone, Error, PartialEq, Eq)]
pub enum KernelConfigBuilderError {
    /// Direct field-level validation error from [`DfrrConfig::validate`].
    #[error(transparent)]
    Dfrr(#[from] DfrrConfigError),
    /// `cluster_count` raw value failed [`ClusterCount::try_from`].
    #[error("invalid cluster_count: {0}")]
    InvalidClusterCount(String),
}

// ---------------------------------------------------------------------------
// DfrrConfigBuilder (graph/HNSW build config, 4 fields)
// ---------------------------------------------------------------------------

/// Builder for [`DfrrConfig`] (HNSW-style graph build tunables).
///
/// Pure-optional with a fallible [`Build`] impl that runs
/// [`DfrrConfig::validate`] to enforce the existing cross-field invariants
/// (`ef_construction >= max_neighbors`, all fields `> 0`).
#[derive(Debug, Clone, Copy)]
pub struct DfrrConfigBuilder {
    config: DfrrConfig,
}

impl DfrrConfigBuilder {
    /// Start building a new [`DfrrConfig`] seeded with defaults.
    #[must_use]
    pub fn new() -> Self {
        Self {
            config: DfrrConfig::default(),
        }
    }

    /// Start from an explicit base config (useful for partial overrides).
    #[must_use]
    pub const fn from_config(config: DfrrConfig) -> Self {
        Self { config }
    }

    /// Alias for [`Build::build`].
    ///
    /// # Errors
    ///
    /// Returns [`DfrrConfigError`] when the config fails
    /// [`DfrrConfig::validate`] — e.g., `ef_construction < max_neighbors`
    /// or any zero field.
    pub fn finish(self) -> Result<DfrrConfig, DfrrConfigError> {
        self.config.validate()?;
        Ok(self.config)
    }

    /// Set `max_neighbors`.
    #[must_use]
    pub const fn max_neighbors(mut self, value: u32) -> Self {
        self.config.max_neighbors = value;
        self
    }

    /// Set `ef_construction`.
    #[must_use]
    pub const fn ef_construction(mut self, value: u32) -> Self {
        self.config.ef_construction = value;
        self
    }

    /// Set `ef_search`.
    #[must_use]
    pub const fn ef_search(mut self, value: u32) -> Self {
        self.config.ef_search = value;
        self
    }

    /// Set `max_levels`.
    #[must_use]
    pub const fn max_levels(mut self, value: u8) -> Self {
        self.config.max_levels = value;
        self
    }
}

impl Default for DfrrConfigBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl Build for DfrrConfigBuilder {
    type Product = DfrrConfig;
    type Error = DfrrConfigError;

    fn build(self) -> Result<Self::Product, Self::Error> {
        self.finish()
    }
}

// ---------------------------------------------------------------------------
// BalanceConstraintBuilder (1 field, trivial — pattern consistency only)
// ---------------------------------------------------------------------------

/// Builder for [`BalanceConstraint`].
///
/// One-field config; the builder exists for pattern consistency with the
/// rest of the config family and for stable future field additions.
#[derive(Debug, Clone, Copy)]
pub struct BalanceConstraintBuilder {
    config: BalanceConstraint,
}

impl BalanceConstraintBuilder {
    /// Start building a new [`BalanceConstraint`] seeded with defaults.
    #[must_use]
    pub fn new() -> Self {
        Self {
            config: BalanceConstraint::default(),
        }
    }

    /// Start from an explicit base config.
    #[must_use]
    pub const fn from_config(config: BalanceConstraint) -> Self {
        Self { config }
    }

    /// Set `max_imbalance_ratio`.
    #[must_use]
    pub const fn max_imbalance_ratio(mut self, ratio: f32) -> Self {
        self.config.max_imbalance_ratio = ratio;
        self
    }

    /// Alias for [`Build::build`] (infallible).
    #[must_use]
    pub const fn finish(self) -> BalanceConstraint {
        self.config
    }
}

impl Default for BalanceConstraintBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl Build for BalanceConstraintBuilder {
    type Product = BalanceConstraint;
    type Error = std::convert::Infallible;

    fn build(self) -> Result<Self::Product, Self::Error> {
        Ok(self.config)
    }
}

// ---------------------------------------------------------------------------
// ClusteringConfigBuilder (4 fields)
// ---------------------------------------------------------------------------

/// Builder for [`ClusteringConfig`].
///
/// Pure-optional builder. Exposes separate setters for `balance_constraint`:
/// the typed `Option<BalanceConstraint>` variant and an ergonomic builder-in
/// variant that accepts a [`BalanceConstraintBuilder`] directly.
#[derive(Debug, Clone, Copy)]
pub struct ClusteringConfigBuilder {
    config: ClusteringConfig,
}

impl ClusteringConfigBuilder {
    /// Start building a new [`ClusteringConfig`] seeded with defaults.
    #[must_use]
    pub fn new() -> Self {
        Self {
            config: ClusteringConfig::default(),
        }
    }

    /// Start from an explicit base config.
    #[must_use]
    pub const fn from_config(config: ClusteringConfig) -> Self {
        Self { config }
    }

    /// Set `cluster_count` using the validated newtype.
    #[must_use]
    pub const fn cluster_count(mut self, count: ClusterCount) -> Self {
        self.config.cluster_count = count;
        self
    }

    /// Set `cluster_count` from a raw `usize`.
    ///
    /// # Errors
    ///
    /// Returns [`KernelConfigBuilderError::InvalidClusterCount`] when
    /// `count == 0`.
    pub fn cluster_count_raw(mut self, count: usize) -> Result<Self, KernelConfigBuilderError> {
        self.config.cluster_count =
            ClusterCount::try_from(count).map_err(KernelConfigBuilderError::InvalidClusterCount)?;
        Ok(self)
    }

    /// Set the query cluster resolution strategy.
    #[must_use]
    pub const fn query_strategy(mut self, strategy: QueryRankStrategyKind) -> Self {
        self.config.query_strategy = strategy;
        self
    }

    /// Set the centroid selection algorithm.
    #[must_use]
    pub const fn algorithm(mut self, algorithm: ClusteringAlgorithm) -> Self {
        self.config.algorithm = algorithm;
        self
    }

    /// Set the balance constraint directly.
    #[must_use]
    pub const fn balance_constraint(mut self, constraint: Option<BalanceConstraint>) -> Self {
        self.config.balance_constraint = constraint;
        self
    }

    /// Set the balance constraint from a nested builder.
    ///
    /// Ergonomic shorthand for `.balance_constraint(Some(builder.finish()))`.
    #[must_use]
    pub const fn balance_constraint_from_builder(
        mut self,
        builder: BalanceConstraintBuilder,
    ) -> Self {
        self.config.balance_constraint = Some(builder.finish());
        self
    }

    /// Alias for [`Build::build`] (infallible).
    #[must_use]
    pub const fn finish(self) -> ClusteringConfig {
        self.config
    }
}

impl Default for ClusteringConfigBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl Build for ClusteringConfigBuilder {
    type Product = ClusteringConfig;
    type Error = std::convert::Infallible;

    fn build(self) -> Result<Self::Product, Self::Error> {
        Ok(self.config)
    }
}

// ---------------------------------------------------------------------------
// PQBoundConfigBuilder (3 fields — build-time PQ UB activation)
// ---------------------------------------------------------------------------

/// Builder for [`PQBoundConfig`] (build-time PQ UB activation).
///
/// Fallible `Build` runs [`PQBoundConfig::validate`] so the
/// `safety_margin > 0 && finite` invariant surfaces at builder boundary.
#[derive(Debug, Clone, Copy)]
pub struct PQBoundConfigBuilder {
    config: PQBoundConfig,
}

impl PQBoundConfigBuilder {
    /// Start building a new [`PQBoundConfig`] seeded with defaults.
    #[must_use]
    pub fn new() -> Self {
        Self {
            config: PQBoundConfig::default(),
        }
    }

    /// Start from an explicit base config.
    #[must_use]
    pub const fn from_config(config: PQBoundConfig) -> Self {
        Self { config }
    }

    /// Alias for [`Build::build`].
    ///
    /// # Errors
    ///
    /// Returns [`DfrrConfigError`] when
    /// [`PQBoundConfig::validate`] rejects the safety margin.
    pub fn finish(self) -> Result<PQBoundConfig, DfrrConfigError> {
        self.config.validate()?;
        Ok(self.config)
    }

    /// Toggle PQ UB activation at build time.
    #[must_use]
    pub const fn enabled(mut self, enabled: bool) -> Self {
        self.config.enabled = enabled;
        self
    }

    /// Set the safety margin for UB-backed completeness checks.
    #[must_use]
    pub const fn safety_margin(mut self, margin: f32) -> Self {
        self.config.safety_margin = margin;
        self
    }

    /// Set the legacy nested landmark config.
    #[must_use]
    pub const fn landmark(mut self, landmark: LandmarkConfig) -> Self {
        self.config.landmark = landmark;
        self
    }
}

impl Default for PQBoundConfigBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl Build for PQBoundConfigBuilder {
    type Product = PQBoundConfig;
    type Error = DfrrConfigError;

    fn build(self) -> Result<Self::Product, Self::Error> {
        self.finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kernel_builder_defaults_match_manual_construction() {
        let via_builder = DfrrKernelConfigBuilder::new().finish();
        let direct = DfrrKernelConfig::default();
        assert_eq!(via_builder, direct);
    }

    #[test]
    fn kernel_builder_setters_preserve_values() {
        let mut graph = DfrrConfig::default();
        graph.ef_search = 128;
        let config = DfrrKernelConfigBuilder::new()
            .graph_config(graph)
            .vector_runtime_path(DfrrVectorRuntimePathKind::LegacyVectorIndexV0)
            .finish();
        assert_eq!(config.graph_config.ef_search, 128);
        assert_eq!(
            config.vector_runtime_path,
            DfrrVectorRuntimePathKind::LegacyVectorIndexV0
        );
    }

    #[test]
    fn kernel_builder_build_trait_is_infallible() {
        let config = DfrrKernelConfigBuilder::new().build().unwrap_or_else(|e| {
            let _: std::convert::Infallible = e;
            unreachable!();
        });
        assert_eq!(config, DfrrKernelConfig::default());
    }

    #[test]
    fn kernel_builder_from_config_preserves_base() {
        let mut base = DfrrKernelConfig::default();
        base.shadow_pq = None;
        let built = DfrrKernelConfigBuilder::from_config(base)
            .landmark(Some(LandmarkConfig {
                enabled: true,
                n_landmarks: 10,
            }))
            .finish();
        assert_eq!(
            built.landmark,
            Some(LandmarkConfig {
                enabled: true,
                n_landmarks: 10,
            })
        );
        assert!(built.shadow_pq.is_none());
    }

    #[test]
    fn dfrr_config_builder_defaults() {
        let via_builder = DfrrConfigBuilder::new()
            .finish()
            .unwrap_or_else(|_| panic!("defaults validate"));
        let direct = DfrrConfig::default();
        assert_eq!(via_builder, direct);
    }

    #[test]
    fn dfrr_config_builder_chains() {
        let config = DfrrConfigBuilder::new()
            .max_neighbors(24)
            .ef_construction(240)
            .ef_search(96)
            .max_levels(8)
            .finish()
            .unwrap_or_else(|_| panic!("valid graph config"));
        assert_eq!(config.max_neighbors, 24);
        assert_eq!(config.ef_construction, 240);
        assert_eq!(config.ef_search, 96);
        assert_eq!(config.max_levels, 8);
    }

    #[test]
    fn dfrr_config_builder_rejects_ef_construction_below_max_neighbors() {
        let err = DfrrConfigBuilder::new()
            .max_neighbors(64)
            .ef_construction(16)
            .finish()
            .unwrap_err();
        assert!(matches!(
            err,
            DfrrConfigError::EfConstructionTooSmall {
                max_neighbors: 64,
                ef_construction: 16
            }
        ));
    }

    #[test]
    fn balance_constraint_builder_defaults_match() {
        let via_builder = BalanceConstraintBuilder::new().finish();
        let direct = BalanceConstraint::default();
        assert_eq!(via_builder.max_imbalance_ratio, direct.max_imbalance_ratio);
    }

    #[test]
    fn balance_constraint_builder_sets_ratio() {
        let bc = BalanceConstraintBuilder::new()
            .max_imbalance_ratio(1.5)
            .finish();
        let diff = (bc.max_imbalance_ratio - 1.5_f32).abs();
        assert!(diff < f32::EPSILON);
    }

    #[test]
    fn clustering_builder_defaults() {
        let via_builder = ClusteringConfigBuilder::new().finish();
        let direct = ClusteringConfig::default();
        assert_eq!(via_builder.cluster_count, direct.cluster_count);
        assert_eq!(via_builder.query_strategy, direct.query_strategy);
        assert_eq!(via_builder.algorithm, direct.algorithm);
        assert_eq!(via_builder.balance_constraint, direct.balance_constraint);
    }

    #[test]
    fn clustering_builder_cluster_count_raw_validates() {
        let config = ClusteringConfigBuilder::new()
            .cluster_count_raw(16)
            .unwrap_or_else(|_| panic!("16 is valid"))
            .finish();
        assert_eq!(usize::from(config.cluster_count), 16);
    }

    #[test]
    fn clustering_builder_cluster_count_raw_rejects_zero() {
        let err = ClusteringConfigBuilder::new()
            .cluster_count_raw(0)
            .unwrap_err();
        assert!(matches!(
            err,
            KernelConfigBuilderError::InvalidClusterCount(_)
        ));
    }

    #[test]
    fn clustering_builder_accepts_balance_constraint_builder() {
        let config = ClusteringConfigBuilder::new()
            .balance_constraint_from_builder(
                BalanceConstraintBuilder::new().max_imbalance_ratio(1.25),
            )
            .finish();
        let bc = config.balance_constraint.unwrap_or_else(|| {
            panic!("constraint must be set");
        });
        let diff = (bc.max_imbalance_ratio - 1.25_f32).abs();
        assert!(diff < f32::EPSILON);
    }

    #[test]
    fn clustering_builder_none_balance_constraint_persists() {
        let config = ClusteringConfigBuilder::new()
            .balance_constraint(None)
            .finish();
        assert!(config.balance_constraint.is_none());
    }

    #[test]
    fn pq_bound_builder_defaults_validate() {
        let config = PQBoundConfigBuilder::new()
            .finish()
            .unwrap_or_else(|_| panic!("default pq bound validates"));
        assert_eq!(config, PQBoundConfig::default());
    }

    #[test]
    fn pq_bound_builder_rejects_non_finite_margin() {
        let err = PQBoundConfigBuilder::new()
            .safety_margin(f32::NAN)
            .finish()
            .unwrap_err();
        assert!(matches!(err, DfrrConfigError::BelowMinimum { .. }));
    }

    #[test]
    fn pq_bound_builder_rejects_zero_margin() {
        let err = PQBoundConfigBuilder::new()
            .safety_margin(0.0)
            .finish()
            .unwrap_err();
        assert!(matches!(err, DfrrConfigError::BelowMinimum { .. }));
    }

    #[test]
    fn pq_bound_builder_chains() {
        let config = PQBoundConfigBuilder::new()
            .enabled(false)
            .safety_margin(0.8)
            .landmark(LandmarkConfig {
                enabled: true,
                n_landmarks: 64,
            })
            .finish()
            .unwrap_or_else(|_| panic!("valid pq bound"));
        assert!(!config.enabled);
        let diff = (config.safety_margin - 0.8_f32).abs();
        assert!(diff < f32::EPSILON);
        assert_eq!(config.landmark.n_landmarks, 64);
    }
}
