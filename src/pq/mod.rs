//! Product Quantization (PQ) shadow instrumentation for DFRR.
//!
//! This module implements parasitic PQ measurement on Lane 1 exact-distance
//! computations. Every query that computes exact cosine also logs what PQ
//! *would have* scored, building empirical evidence for the Phase 09
//! decision gate.
//!
//! # Module structure
//!
//! - `config`: PQ configuration types (dimension-aware, fully configurable)
//! - `error`: Typed PQ error variants
//! - `codebook`: PQ codebook training, encoding, and asymmetric distance
//!
//! # Decision gate
//!
//! The accumulated [`PQTightnessReport`](report::PQTightnessReport) informs:
//! - `median_ratio < 1.5` → Integrate (Phase 09A: full PQ + cone)
//! - `1.5–2.5` → Partial (Phase 09B: PQ intra-cluster + cone cross-cluster)
//! - `> 2.5` → Skip (Phase 09C: rank-based sufficient)

/// PQ codebook: training, encoding, and asymmetric distance computation.
pub mod codebook;
/// PQ configuration types with dimension-aware defaults.
pub mod config;
/// Typestate builders for PQ configuration types.
pub mod config_builder;
/// Typed PQ error variants.
pub mod error;
/// PQ tightness report and decision gate.
pub mod report;
/// Shadow PQ collector — parasitic Lane 3 measurement.
pub mod shadow;
