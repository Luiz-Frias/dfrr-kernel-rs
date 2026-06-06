//! Cone-based angular pruning for DFRR search (Phase 09 M2).
//!
//! Operates at the **cluster/centroid routing level**, not per-candidate.
//! At query time, evaluates all cluster centroids against a query-relative
//! angular cone to produce a "cone mask" — the set of clusters whose centroids
//! are angularly close to the query direction. This determines which regions
//! of the graph are worth searching.
//!
//! Complements PQ UB (distance-space gating) with angular-space gating:
//! a region must pass **both** the PQ distance gate AND the cone angular gate
//! to contribute candidates to the frontier.
//!
//! # Integration points
//!
//! - **Pivot selection**: only seed pivots from cone-admitted clusters.
//! - **Frontier quality**: candidates from outside-cone clusters receive
//!   deprioritized [`FrontierQuality`](crate::dfrr::frontier::FrontierQuality)
//!   signals (soft steering, not hard rejection — preserves recall).
//! - **Adaptive narrowing**: after top-K stabilizes, narrow `θ_max` based on
//!   the angular spread of good results.
//!
//! # Relationship to landmarks
//!
//! Per `DFRR_ALGO.context.md` §10.1, cone pruning combines with "PQ cell/landmark
//! UB." Cluster centroids serve as the natural v1 landmarks — reference vectors
//! with known positions in embedding space. Future phases can add dedicated
//! landmark vectors for tighter triangle inequality bounds.

use crate::dfrr::rank::ClusterId;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

// ---------------------------------------------------------------------------
// ConeConfig
// ---------------------------------------------------------------------------

/// Configuration for cone-based angular pruning.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ConeConfig {
    /// Whether cone pruning is enabled.
    pub enabled: bool,
    /// Starting cone half-angle in radians (default: π/4 ≈ 0.785).
    /// Cluster centroids whose direction is more than `θ_max` from
    /// the query direction are outside the cone.
    pub initial_theta_max: f32,
    /// Whether to adaptively narrow `θ_max` as top-K converges.
    pub adaptive: bool,
    /// Minimum cone half-angle in radians (default: π/8 ≈ 0.393).
    /// Prevents over-narrowing that could crater recall.
    pub min_theta: f32,
}

impl Default for ConeConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            initial_theta_max: std::f32::consts::FRAC_PI_2, // π/2 (90°, permissive start)
            adaptive: true,
            min_theta: std::f32::consts::FRAC_PI_8, // π/8 (floor for narrowing)
        }
    }
}

impl ConeConfig {
    /// Validate configuration bounds.
    #[must_use]
    pub fn is_valid(&self) -> bool {
        self.initial_theta_max > 0.0
            && self.initial_theta_max <= std::f32::consts::PI
            && self.min_theta >= 0.0
            && self.min_theta <= self.initial_theta_max
            && self.initial_theta_max.is_finite()
            && self.min_theta.is_finite()
    }
}

// ---------------------------------------------------------------------------
// ConeMask — cluster-level routing gate result
// ---------------------------------------------------------------------------

/// Result of evaluating cluster centroids against the query cone.
///
/// Produced once per query by [`ConeGate::evaluate_centroids`]. The mask
/// determines which clusters are "inside" the cone and eligible for probing.
///
/// Uses a `u64` bitmask for branch-free O(1) admission checks in the
/// per-candidate hot loop. Supports up to 64 clusters (far exceeding
/// the typical 2–16 used in practice).
#[derive(Debug, Clone, Copy)]
pub struct ConeMask {
    /// Bitmask: bit `i` is set if cluster `i` is admitted.
    /// When `total_evaluated == 0`, all clusters are admitted regardless of bits.
    admitted_bits: u64,
    /// Whether clusters beyond the in-mask range are admitted conservatively.
    overflow_admitted: bool,
    /// Number of bits set (cached for selectivity computation).
    admitted_count: usize,
    /// Number of clusters evaluated.
    total_evaluated: usize,
}

/// Maximum cluster ID representable in the bitmask (0..63).
const CONE_MASK_MAX_CLUSTER: u32 = 63;

impl ConeMask {
    /// Whether the given cluster is inside the cone.
    ///
    /// Branch-free bitmask test: single shift + AND. Zero cache pressure.
    #[inline]
    #[must_use]
    pub const fn is_admitted(&self, cluster: ClusterId) -> bool {
        // If no clusters were evaluated (no centroids available), admit all.
        if self.total_evaluated == 0 {
            return true;
        }
        let id = cluster.as_u32();
        if id > CONE_MASK_MAX_CLUSTER {
            // Out of bitmask range — admit according to the conservative overflow policy.
            return self.overflow_admitted;
        }
        self.admitted_bits & (1_u64 << id) != 0
    }

    /// Number of clusters admitted by the cone.
    #[must_use]
    pub const fn admitted_count(&self) -> usize {
        self.admitted_count
    }

    /// Number of clusters evaluated.
    #[must_use]
    pub const fn total_evaluated(&self) -> usize {
        self.total_evaluated
    }

    /// Fraction of clusters admitted (0.0 to 1.0).
    #[must_use]
    pub fn selectivity(&self) -> f32 {
        if self.total_evaluated == 0 {
            return 1.0;
        }
        #[expect(
            clippy::cast_precision_loss,
            reason = "cluster counts are small; f32 precision is sufficient"
        )]
        {
            self.admitted_count as f32 / self.total_evaluated as f32
        }
    }

    /// Enforce a minimum admitted cluster floor.
    ///
    /// If the cone admitted fewer than `min_clusters`, fall back to admitting
    /// all clusters. This prevents aggressive angular cuts from eliminating
    /// too much of the search space when cluster count is small.
    #[must_use]
    pub const fn with_minimum_admitted(self, min_clusters: usize) -> Self {
        if self.total_evaluated == 0 || self.admitted_count >= min_clusters {
            return self;
        }
        // Cone too narrow for current cluster count — admit all.
        Self::admit_all()
    }

    /// Create a permissive mask that admits all clusters (used when cone is disabled).
    #[must_use]
    pub const fn admit_all() -> Self {
        Self {
            admitted_bits: 0,
            overflow_admitted: true,
            admitted_count: 0,
            total_evaluated: 0,
        }
    }
}

// ---------------------------------------------------------------------------
// ConeGate — per-query angular gate
// ---------------------------------------------------------------------------

/// Per-query cone gate for cluster-level angular pruning.
///
/// Constructed once per query from the query vector. Evaluates cluster centroids
/// against the cone to produce a [`ConeMask`] — the set of clusters worth probing.
///
/// The gate is lightweight: holds the pre-normalized query direction and scalar
/// thresholds. No large allocations.
#[derive(Debug)]
pub struct ConeGate {
    /// Pre-normalized query direction: `query / ||query||`.
    query_unit: Vec<f32>,
    /// Current cone half-angle (radians). May narrow adaptively.
    theta_max: f32,
    /// `cos(theta_max)` — precomputed for dot-product comparison.
    cos_theta_max: f32,
    /// Minimum allowed cone half-angle (floor for adaptive narrowing).
    min_theta: f32,
    /// Whether adaptive narrowing is enabled.
    adaptive: bool,
}

impl ConeGate {
    /// Build a cone gate for the given query vector.
    ///
    /// Normalizes the query vector to a unit vector. Returns `None` if cone
    /// pruning is disabled, config is invalid, or the query has zero norm.
    #[must_use]
    pub fn new(query: &[f32], config: &ConeConfig) -> Option<Self> {
        if !config.enabled || !config.is_valid() {
            return None;
        }

        let mut query_unit = query.to_vec();
        if !normalize_to_unit(&mut query_unit) {
            return None;
        }

        Some(Self {
            query_unit,
            theta_max: config.initial_theta_max,
            cos_theta_max: config.initial_theta_max.cos(),
            min_theta: config.min_theta,
            adaptive: config.adaptive,
        })
    }

    /// Evaluate all cluster centroids against the cone, producing a [`ConeMask`].
    ///
    /// For each centroid, computes `cos(angle) = dot(query_unit, normalize(centroid))`.
    /// Centroids with `cos(angle) >= cos(θ_max)` are admitted (inside cone).
    ///
    /// Centroids are borrowed from [`RankIndex`](crate::dfrr::rank::RankIndex).
    #[must_use]
    pub fn evaluate_centroids(&self, centroids: &BTreeMap<ClusterId, Vec<f32>>) -> ConeMask {
        let mut bits: u64 = 0;
        let mut admitted = 0_usize;
        let mut total = 0;

        for (&cluster_id, centroid) in centroids {
            total += 1;
            let id = cluster_id.as_u32();

            // Clusters beyond bitmask range are admitted defensively.
            if id > CONE_MASK_MAX_CLUSTER {
                admitted = admitted.saturating_add(1);
                continue;
            }

            // Normalize centroid to unit vector for angular comparison.
            let centroid_norm_sq: f32 = centroid.iter().map(|x| x * x).sum();
            if centroid_norm_sq <= f32::EPSILON {
                // Zero-norm centroid — cannot determine direction. Admit defensively.
                bits |= 1_u64 << id;
                admitted = admitted.saturating_add(1);
                continue;
            }

            // Dimension check — must match query.
            if centroid.len() != self.query_unit.len() {
                // Dimension mismatch — admit defensively.
                bits |= 1_u64 << id;
                admitted = admitted.saturating_add(1);
                continue;
            }

            let inv_norm = 1.0 / centroid_norm_sq.sqrt();
            let cos_angle: f32 = self
                .query_unit
                .iter()
                .zip(centroid.iter())
                .map(|(&q, &c)| q * (c * inv_norm))
                .sum();

            if cos_angle >= self.cos_theta_max {
                bits |= 1_u64 << id;
                admitted = admitted.saturating_add(1);
            }
        }

        ConeMask {
            admitted_bits: bits,
            overflow_admitted: true,
            admitted_count: admitted,
            total_evaluated: total,
        }
    }

    /// Evaluate pre-normalized cluster centroids against the cone.
    ///
    /// Callers that already cache unit-length centroids can use this to avoid
    /// repeated norm computation during query-time cone evaluation.
    #[must_use]
    pub fn evaluate_normalized_centroids(
        &self,
        centroids: &BTreeMap<ClusterId, Vec<f32>>,
    ) -> ConeMask {
        let mut bits: u64 = 0;
        let mut admitted = 0_usize;
        let mut total = 0;

        for (&cluster_id, centroid) in centroids {
            total += 1;
            let id = cluster_id.as_u32();
            if id > CONE_MASK_MAX_CLUSTER {
                admitted = admitted.saturating_add(1);
                continue;
            }
            if centroid.len() != self.query_unit.len() {
                bits |= 1_u64 << id;
                admitted = admitted.saturating_add(1);
                continue;
            }

            let cos_angle: f32 = self
                .query_unit
                .iter()
                .zip(centroid.iter())
                .map(|(&q, &c)| q * c)
                .sum();

            if cos_angle >= self.cos_theta_max {
                bits |= 1_u64 << id;
                admitted = admitted.saturating_add(1);
            }
        }

        ConeMask {
            admitted_bits: bits,
            overflow_admitted: true,
            admitted_count: admitted,
            total_evaluated: total,
        }
    }

    /// Current cosine threshold.
    #[must_use]
    pub const fn cos_theta_max(&self) -> f32 {
        self.cos_theta_max
    }

    /// Current half-angle in radians.
    #[must_use]
    pub const fn theta_max(&self) -> f32 {
        self.theta_max
    }

    /// Reset the cone half-angle to the given value (used for per-level reset).
    ///
    /// Restores the cone to a wider angle so each level starts fresh
    /// without inheriting upper-level narrowing.
    pub fn reset_theta_max(&mut self, theta_max: f32) {
        self.theta_max = theta_max;
        self.cos_theta_max = theta_max.cos();
    }

    /// Adapt the cone angle based on observed top-K angular spread.
    ///
    /// `cos_angles` are the angular similarities of the current top-K results'
    /// centroids to the query. The new `θ_max` is set to the worst observed
    /// angle plus a margin, clamped to `[min_theta, current_theta_max]`.
    ///
    /// Only narrows (never widens). Only effective when `adaptive` is enabled.
    pub fn adapt_from_angular_spread(&mut self, cos_angles: &[f32]) {
        if !self.adaptive || cos_angles.is_empty() {
            return;
        }

        let min_cos = cos_angles
            .iter()
            .copied()
            .filter(|c| c.is_finite())
            .fold(f32::INFINITY, f32::min);

        if !min_cos.is_finite() {
            return;
        }

        // Convert to angle, add 10% margin, clamp to the current cone width.
        let worst_angle = min_cos.clamp(-1.0, 1.0).acos();
        let new_theta = (worst_angle * 1.1).clamp(self.min_theta, self.theta_max);

        // Only narrow, never widen beyond current setting.
        if new_theta < self.theta_max {
            self.theta_max = new_theta;
            self.cos_theta_max = new_theta.cos();
        }
    }

    /// Re-evaluate centroids with the current (possibly narrowed) `θ_max`.
    ///
    /// Call after [`adapt_from_angular_spread`](Self::adapt_from_angular_spread)
    /// to produce an updated mask.
    #[must_use]
    pub fn re_evaluate_centroids(&self, centroids: &BTreeMap<ClusterId, Vec<f32>>) -> ConeMask {
        self.evaluate_centroids(centroids)
    }

    /// Re-evaluate pre-normalized centroids with the current cone.
    #[must_use]
    pub fn re_evaluate_normalized_centroids(
        &self,
        centroids: &BTreeMap<ClusterId, Vec<f32>>,
    ) -> ConeMask {
        self.evaluate_normalized_centroids(centroids)
    }
}

// ---------------------------------------------------------------------------
// Centroid normalization helper
// ---------------------------------------------------------------------------

/// Normalize a vector to unit length in-place. Returns `false` if zero-norm.
#[must_use]
fn normalize_to_unit(v: &mut [f32]) -> bool {
    let norm_sq: f32 = v.iter().map(|x| x * x).sum();
    if norm_sq <= f32::EPSILON {
        return false;
    }
    let inv_norm = 1.0 / norm_sq.sqrt();
    for x in v.iter_mut() {
        *x *= inv_norm;
    }
    true
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn enabled_config() -> ConeConfig {
        ConeConfig {
            enabled: true,
            ..ConeConfig::default()
        }
    }

    fn make_centroids(pairs: &[(u32, &[f32])]) -> BTreeMap<ClusterId, Vec<f32>> {
        pairs
            .iter()
            .map(|(id, vec)| (ClusterId::new(*id).expect("valid"), vec.to_vec()))
            .collect()
    }

    #[test]
    fn cone_admits_aligned_cluster_rejects_anti_aligned() {
        let query = [1.0, 0.0, 0.0];
        let config = enabled_config(); // θ_max = π/2 (default)
        let gate = ConeGate::new(&query, &config).expect("valid gate");

        let centroids = make_centroids(&[
            (0, &[1.0, 0.0, 0.0]),  // aligned — inside (θ = 0)
            (1, &[-1.0, 0.0, 0.0]), // anti-aligned — outside (θ = π > π/2)
            (2, &[0.9, 0.1, 0.0]),  // mostly aligned — inside
        ]);

        let mask = gate.evaluate_centroids(&centroids);
        assert!(mask.is_admitted(ClusterId::new(0).expect("ok")));
        assert!(!mask.is_admitted(ClusterId::new(1).expect("ok")));
        assert!(mask.is_admitted(ClusterId::new(2).expect("ok")));
        assert_eq!(mask.admitted_count(), 2);
        assert_eq!(mask.total_evaluated(), 3);
    }

    #[test]
    fn cone_admits_within_angle_threshold() {
        let query = [1.0, 0.0, 0.0];
        let config = enabled_config(); // θ_max = π/2
        let gate = ConeGate::new(&query, &config).expect("valid gate");

        // 30 degrees off-axis — inside π/2 cone.
        let cos30 = std::f32::consts::FRAC_PI_6.cos();
        let sin30 = std::f32::consts::FRAC_PI_6.sin();
        let centroids = make_centroids(&[(0, &[cos30, sin30, 0.0])]);

        let mask = gate.evaluate_centroids(&centroids);
        assert!(mask.is_admitted(ClusterId::new(0).expect("ok")));
    }

    #[test]
    fn tight_cone_rejects_moderate_angle() {
        let query = [1.0, 0.0, 0.0];
        let config = ConeConfig {
            enabled: true,
            initial_theta_max: std::f32::consts::FRAC_PI_6, // π/6 = 30°
            adaptive: false,
            min_theta: 0.1,
        };
        let gate = ConeGate::new(&query, &config).expect("valid gate");

        // 45 degrees — outside π/6 cone.
        let cos45 = std::f32::consts::FRAC_PI_4.cos();
        let sin45 = std::f32::consts::FRAC_PI_4.sin();
        let centroids = make_centroids(&[(0, &[cos45, sin45, 0.0])]);

        let mask = gate.evaluate_centroids(&centroids);
        assert!(!mask.is_admitted(ClusterId::new(0).expect("ok")));
    }

    #[test]
    fn adaptive_narrows_cone() {
        let query = [1.0, 0.0, 0.0];
        let config = ConeConfig {
            enabled: true,
            initial_theta_max: std::f32::consts::FRAC_PI_2, // start wide
            adaptive: true,
            min_theta: 0.1,
        };
        let mut gate = ConeGate::new(&query, &config).expect("valid gate");
        let initial = gate.theta_max();

        // Top-K all very close to query (cos ≈ 0.98).
        gate.adapt_from_angular_spread(&[0.98, 0.97, 0.99, 0.96]);
        assert!(
            gate.theta_max() < initial,
            "adaptive should narrow: {} < {initial}",
            gate.theta_max()
        );
    }

    #[test]
    fn min_theta_prevents_over_narrowing() {
        let query = [1.0, 0.0, 0.0];
        let min_theta = 0.5;
        let config = ConeConfig {
            enabled: true,
            initial_theta_max: std::f32::consts::FRAC_PI_2,
            adaptive: true,
            min_theta,
        };
        let mut gate = ConeGate::new(&query, &config).expect("valid gate");

        // All results perfectly aligned — would narrow to ~0.
        gate.adapt_from_angular_spread(&[0.9999, 0.9998, 0.9997]);
        assert!(
            gate.theta_max() >= min_theta,
            "theta_max {} must not go below min_theta {min_theta}",
            gate.theta_max()
        );
    }

    #[test]
    fn adaptive_narrowing_preserves_top_k_clusters_beyond_half_pi() {
        let query = [1.0, 0.0, 0.0];
        let worst_cos = -0.3_f32;
        let worst_angle = worst_cos.acos();
        let config = ConeConfig {
            enabled: true,
            initial_theta_max: std::f32::consts::PI,
            adaptive: true,
            min_theta: 0.1,
        };
        let mut gate = ConeGate::new(&query, &config).expect("valid gate");
        let cluster_id = ClusterId::new(0).expect("ok");
        let centroid = [worst_cos, (1.0 - worst_cos * worst_cos).sqrt(), 0.0];
        let centroids = make_centroids(&[(0, &centroid)]);

        gate.adapt_from_angular_spread(&[worst_cos]);
        let mask = gate.re_evaluate_centroids(&centroids);

        assert!(
            gate.theta_max() > std::f32::consts::FRAC_PI_2,
            "theta_max {} should stay wide enough for observed top-k spread",
            gate.theta_max()
        );
        assert!(
            gate.theta_max() >= worst_angle,
            "theta_max {} should not exclude observed worst angle {worst_angle}",
            gate.theta_max()
        );
        assert!(mask.is_admitted(cluster_id));
    }

    #[test]
    fn disabled_config_returns_none() {
        let query = [1.0, 0.0, 0.0];
        let disabled = ConeConfig {
            enabled: false,
            ..ConeConfig::default()
        };
        assert!(ConeGate::new(&query, &disabled).is_none());
    }

    #[test]
    fn zero_query_returns_none() {
        let query = [0.0, 0.0, 0.0];
        assert!(ConeGate::new(&query, &enabled_config()).is_none());
    }

    #[test]
    fn empty_centroids_admits_all() {
        let query = [1.0, 0.0, 0.0];
        let gate = ConeGate::new(&query, &enabled_config()).expect("valid gate");
        let mask = gate.evaluate_centroids(&BTreeMap::new());

        // No centroids → total_evaluated = 0 → is_admitted returns true.
        assert!(mask.is_admitted(ClusterId::new(0).expect("ok")));
        assert_eq!(mask.selectivity(), 1.0);
    }

    #[test]
    fn selectivity_reflects_fraction_admitted() {
        let query = [1.0, 0.0, 0.0];
        let gate = ConeGate::new(&query, &enabled_config()).expect("valid gate");

        // With θ_max = π/2: perpendicular is on the boundary (cos=0 >= cos(π/2)=0),
        // so we use anti-aligned vectors to get outside the cone.
        let centroids = make_centroids(&[
            (0, &[1.0, 0.0, 0.0]),   // inside (aligned)
            (1, &[-1.0, 0.0, 0.0]),  // outside (anti-aligned, θ = π)
            (2, &[-0.5, -0.5, 0.0]), // outside (θ > π/2)
            (3, &[0.8, 0.2, 0.0]),   // inside (mostly aligned)
        ]);

        let mask = gate.evaluate_centroids(&centroids);
        assert_eq!(mask.admitted_count(), 2);
        assert!((mask.selectivity() - 0.5).abs() < 1e-6);
    }

    #[test]
    fn overflow_cluster_does_not_corrupt_cluster_zero() {
        let query = [1.0, 0.0, 0.0];
        let config = ConeConfig {
            enabled: true,
            initial_theta_max: 0.05,
            adaptive: false,
            min_theta: 0.0,
        };
        let gate = ConeGate::new(&query, &config).expect("valid gate");
        let centroids = make_centroids(&[(0, &[-1.0, 0.0, 0.0]), (64, &[-1.0, 0.0, 0.0])]);

        let mask = gate.evaluate_centroids(&centroids);

        assert!(
            !mask.is_admitted(ClusterId::new(0).expect("ok")),
            "overflow admission must not flip cluster 0"
        );
        assert!(
            mask.is_admitted(ClusterId::new(64).expect("ok")),
            "overflow clusters stay conservatively admitted"
        );
    }

    #[test]
    fn normalize_to_unit_produces_unit_vector() {
        let mut v = [3.0, 4.0];
        assert!(normalize_to_unit(&mut v));
        let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-6, "norm should be ~1.0, got {norm}");
    }

    #[test]
    fn normalize_to_unit_zero_returns_false() {
        let mut v = [0.0, 0.0, 0.0];
        assert!(!normalize_to_unit(&mut v));
    }
}
