//! DFRR (Deterministic Frontier-Reduced Retrieval) kernel modules.
//!
//! This module hierarchy implements the rank-based DFRR search algorithm:
//!
//! - `rank`: Per-cluster rank index for distribution-invariant scoring
//! - `frontier`: Bucketed frontier with rank-percentile bands
//! - `pivots`: Pivot selection and frontier seeding
//! - `search`: Core DFRR search loop

/// Bounded producer/consumer helpers for segment-batch scoring.
pub mod batch;
/// Clustering for real distance-based rank initialization.
pub mod clustering;
/// Cone-based angular pruning for DFRR search (Phase 09 M2).
pub mod cone;
/// Typestate builders for DFRR search-pipeline sub-configs
/// (frontier, pivot, cone, landmark, cluster ranking).
pub mod config_builders;
/// Shared cosine-distance helpers.
pub(crate) mod distance;
/// Bucketed frontier with rank-percentile bands.
pub mod frontier;
/// Landmark-based triangle inequality bounds for per-candidate lower bounds.
pub mod landmarks;
/// Pivot selection for DFRR search descent.
pub mod pivots;
/// Software prefetch hints for graph traversal cache optimization.
pub(crate) mod prefetch;
/// Per-cluster rank computation for distribution-invariant scoring.
pub mod rank;
/// Core DFRR search loop with rank-based frontier.
pub mod search;
/// Typestate builder for [`search::DfrrLoopConfig`].
pub mod search_builder;
/// PQ upper bound types for frontier ordering (Phase 09).
pub mod ub;
