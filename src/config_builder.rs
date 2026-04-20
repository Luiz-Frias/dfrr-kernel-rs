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
    BalanceConstraint, ClusteringAlgorithm, ClusteringConfig, DfrrConfig, DfrrKernelConfig,
    DfrrVectorRuntimePathKind, PQBoundConfig, QueryRankStrategyKind,
};
use crate::dfrr::landmarks::LandmarkConfig;
use crate::dfrr::search::DfrrLoopConfig;
use crate::pq::config::ShadowPQConfig;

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
// Re-exports: re-surfaced by later commits as their builders land next to
// their respective config types.
// ---------------------------------------------------------------------------
//
// DfrrConfigBuilder, ClusteringConfigBuilder, BalanceConstraintBuilder, and
// PQBoundConfigBuilder are introduced in subsequent commits of this branch.
// Their setters and `Build` impls use the same pure-optional shape.

// NOTE: `ClusteringAlgorithm` and `QueryRankStrategyKind` stay as plain enums —
// they have no fields to stage, so wrapping them in a builder would add only
// syntax overhead.
const _: () = {
    // Compile-time touch to keep imports used until later commits add builders.
    let _ = ClusteringAlgorithm::KMeansPlusPlus;
    let _ = QueryRankStrategyKind::Static;
    let _ = BalanceConstraint {
        max_imbalance_ratio: 2.0,
    };
};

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
}
