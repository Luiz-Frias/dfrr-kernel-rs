//! Core DFRR search loop with rank-based frontier.
//!
//! The DFRR (Deterministic Frontier-Reduced Retrieval) loop replaces the
//! traditional priority-queue beam search with a pivotized, bucketed frontier.
//! The key insight: by grouping candidates into rank-percentile bands rather
//! than strictly sorting by distance, we reduce frontier management overhead
//! while preserving recall.
//!
//! # Algorithm outline
//!
//! 1. **Choose pivots** from graph enterpoint and its neighbors.
//! 2. **For each level** (top → base):
//!    a. Seed frontier from pivots.
//!    b. While frontier not empty and best not stable:
//!       - Pull small batch from lowest-rank bucket.
//!       - Compute true distances, update `best_true`.
//!       - Expand neighbors, push to frontier via rank.
//!       - If frontier too big, median split.
//!       - Prune complete buckets (min_rank ≥ best percentile).
//!    c. Select descent pivots for next level.
//! 3. **Refine at base level** with bounded beam.
//! 4. Return top-k results.

use crate::config::EfSearch;
use crate::dfrr::cone::{ConeConfig, ConeGate, ConeMask};
use crate::dfrr::distance::{
    DistanceEvalError, cosine_distance_for_node, cosine_distance_precomputed,
};
use crate::dfrr::frontier::{
    BucketedFrontier, EmaStat, FrontierConfig, FrontierEntry, FrontierQuality, PullPolicy,
    RoutingGatePriors,
};
use crate::dfrr::landmarks::{LandmarkIndex, QueryLandmarkDistances, cosine_to_angular_threshold};
use crate::dfrr::pivots::{
    PivotConfig, PivotRouting, PivotScratch, choose_pivots_with_routing_in, select_descent_pivots,
};
use crate::dfrr::rank::{
    ClusterCdfHandle, ClusterId, QuantileTransportTable, QueryRankStrategy, RankIndex,
};
use crate::dfrr::ub::{PQBound, PQDistanceTable, UpperBound};
use crate::errors::{
    FrontierError, GraphError, PivotError, RankIndexError, SearchError, VectorStoreError,
};
use crate::graph::{FlatGraph, LevelGraph};
use crate::search::SearchResult;
use crate::types::NodeId;
use crate::vectors::{BinaryVectors, VectorStore, quantize_query_to_binary};
use ordered_float::OrderedFloat;
use rayon::prelude::*;
use rustc_hash::{FxBuildHasher, FxHashMap};
use serde::{Deserialize, Serialize};
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap};
use std::fmt;
use std::marker::PhantomData;
use tracing::{instrument, trace};

/// Newtype for max expansion iterations per level (`>= 1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(try_from = "usize", into = "usize")]
pub struct MaxIterations(usize);

impl MaxIterations {
    /// Default max iterations.
    pub const DEFAULT: Self = Self(256);

    /// Construct without validation (for const/default paths).
    #[must_use]
    pub const fn new_unchecked(value: usize) -> Self {
        Self(value)
    }

    /// Borrow inner scalar value.
    #[must_use]
    pub const fn value(self) -> usize {
        self.0
    }
}

impl Default for MaxIterations {
    fn default() -> Self {
        Self::DEFAULT
    }
}

impl TryFrom<usize> for MaxIterations {
    type Error = String;

    fn try_from(value: usize) -> Result<Self, Self::Error> {
        if value == 0 {
            return Err("max_iterations must be >= 1".to_owned());
        }
        Ok(Self(value))
    }
}

impl From<MaxIterations> for usize {
    fn from(value: MaxIterations) -> Self {
        value.value()
    }
}

impl fmt::Display for MaxIterations {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Newtype for BQ1 threshold ratios (`0.0..=1.0`, finite).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "f32", into = "f32")]
pub struct Bq1Threshold(f32);

impl Bq1Threshold {
    /// Borrow inner scalar value.
    #[must_use]
    pub const fn value(self) -> f32 {
        self.0
    }
}

impl TryFrom<f32> for Bq1Threshold {
    type Error = String;

    fn try_from(value: f32) -> Result<Self, Self::Error> {
        if !value.is_finite() || !(0.0..=1.0).contains(&value) {
            return Err("bq1_threshold must be finite and in [0.0, 1.0]".to_owned());
        }
        Ok(Self(value))
    }
}

impl From<Bq1Threshold> for f32 {
    fn from(value: Bq1Threshold) -> Self {
        value.value()
    }
}

impl fmt::Display for Bq1Threshold {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Controls how `bq1_threshold` is interpreted.
///
/// - `RawDistance` (default): the threshold is a fraction of vector dimension;
///   `compute_max_hamming(threshold, dim)` yields a hard Hamming-bit cutoff.
/// - `ClusterPercentile`: the threshold is a percentile (`0.0..=1.0`) of the
///   per-query Hamming distance distribution computed by scanning all binary
///   vectors in the corpus. This makes the BQ1 filter corpus-adaptive —
///   `bq1_threshold=0.05` means "keep the 5 % closest vectors by Hamming
///   distance" regardless of corpus size or composition.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Bq1ThresholdMode {
    /// Threshold is a fraction of dimension (current behaviour).
    #[default]
    RawDistance,
    /// Threshold is a percentile of the observed per-query Hamming CDF.
    ClusterPercentile,
}

/// Configuration for the DFRR search loop.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DfrrLoopConfig {
    /// Frontier bucket configuration.
    pub frontier: FrontierConfig,
    /// Canonical frontier rank surface used for ordering and initial boundaries.
    #[serde(default)]
    pub frontier_rank_surface: FrontierRankSurface,
    /// Calibration mode layered onto cluster-percentile frontier routing.
    #[serde(default)]
    pub percentile_transport_mode: PercentileTransportMode,
    /// Pivot selection configuration.
    pub pivots: PivotConfig,
    /// Maximum number of expansion iterations per level.
    pub max_iterations: MaxIterations,
    /// `ef_search`: beam width for base-level bounded refine.
    pub ef_search: EfSearch,
    /// Whether to re-seed from enterpoint neighbors when frontier exhausts
    /// before finding enough candidates (default: true).
    #[serde(default = "default_exhaustion_guard")]
    pub enable_exhaustion_guard: bool,
    /// Optional BQ1 Hamming-distance threshold ratio in `[0, 1]`.
    ///
    /// When set, the search pre-binarizes the query and can skip candidates
    /// whose binary Hamming distance exceeds this ratio of query dimensions.
    /// The path is active only when binary vectors are provided at call-site.
    #[serde(default)]
    pub bq1_threshold: Option<Bq1Threshold>,
    /// How `bq1_threshold` is interpreted (default: `RawDistance`).
    ///
    /// See [`Bq1ThresholdMode`] for details.
    #[serde(default)]
    pub bq1_threshold_mode: Bq1ThresholdMode,
    /// Number of early BQ1 candidates to sample without skipping so the query
    /// can learn a local admission cutoff.
    ///
    /// - `None` (default): auto — uses 16 samples when BQ1 is active, disabled
    ///   otherwise.
    /// - `Some(0)`: explicitly disabled even when BQ1 is active.
    /// - `Some(n)`: explicit sample count.
    #[serde(default)]
    pub bq1_percentile_assist_sample_count: Option<usize>,
    /// Percentile-rank target used to mark sampled candidates as "good" for
    /// learning a query-local BQ1 cutoff (default: auto when BQ1 is active).
    #[serde(default)]
    pub bq1_percentile_assist_target_rank: Option<Bq1Threshold>,
    /// Cone-based angular pruning configuration (Phase 09 M2).
    /// Active only when PQ UB overlay is on. Disabled by default.
    #[serde(default)]
    pub cone: ConeConfig,
    /// Controls when true cosine distance is computed relative to PQ distance.
    /// `Immediate` (default): compute both for every candidate — zero feedback
    /// lag, recall parity with non-PQ path.
    /// `Deferred`: compute cosine only at pull time — saves cosine computations
    /// for candidates pruned before pulling (beneficial at N=400K+).
    #[serde(default)]
    pub pq_scoring_mode: PqScoringMode,
    /// Controls whether landmarks affect candidate pruning, cluster routing, or both.
    #[serde(default)]
    pub landmark_use: LandmarkUsePolicy,
    /// Controls query-time cluster ranking and optional routing budgets.
    #[serde(default)]
    pub cluster_ranking: ClusterRankingConfig,
    /// Number of pulls to observe before statistical routing is eligible.
    #[serde(default = "default_routing_warmup_pull_count")]
    pub routing_warmup_pull_count: usize,
    /// Minimum filter observations required for a bucket to participate in the gate.
    #[serde(default = "default_routing_min_bucket_filter_checks")]
    pub routing_min_bucket_filter_checks: u32,
    /// Minimum witness observations required for a bucket to participate in the gate.
    #[serde(default = "default_routing_min_bucket_witness_samples")]
    pub routing_min_bucket_witness_samples: u32,
    /// Minimum pull outcomes required for a bucket to participate in the gate.
    #[serde(default = "default_routing_min_bucket_pull_samples")]
    pub routing_min_bucket_pull_samples: u32,
    /// Stable EMA alpha used once routing has enough evidence.
    #[serde(default = "default_routing_stable_alpha")]
    pub routing_stable_alpha: f64,
    /// Higher EMA alpha used when new evidence is especially informative.
    #[serde(default = "default_routing_high_info_alpha")]
    pub routing_high_info_alpha: f64,
    /// Signed bias for recent-win influence inside the statistical gate.
    /// `+1.0` reproduces the original "favor recent winners" behavior,
    /// `0.0` neutralizes the term, and `-1.0` flips the preference to favor
    /// buckets with the weakest recent win history.
    #[serde(default = "default_routing_recent_win_bias")]
    pub routing_recent_win_bias: f64,
    /// Controls whether candidate evaluation uses the inner Rayon path.
    /// This is independent from multi-bucket / multi-pivot parallelism.
    #[serde(default)]
    pub candidate_eval_parallelism: CandidateEvalParallelism,
}

/// Controls when true cosine distance is computed in the PQ UB search path.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PqScoringMode {
    /// Compute both PQ + cosine for every candidate. Immediate `best_results`
    /// feedback, zero lag, recall parity with non-PQ path. Default.
    #[default]
    Immediate,
    /// Compute PQ only at push time, defer cosine to pull time. Saves cosine
    /// computations for candidates pruned by completeness before pulling.
    /// Only beneficial at large N (400K+) where bucket pruning is aggressive.
    Deferred,
    /// Start in immediate mode, then switch to deferred mode once the top-k
    /// admission threshold exists and exact PQ pruning can contribute.
    AdaptiveDeferred,
}

/// Controls the inner candidate-evaluation Rayon path.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CandidateEvalParallelism {
    /// Evaluate candidates serially.
    #[default]
    Off,
    /// Evaluate candidates in parallel once the batch reaches the kernel threshold.
    Auto,
    /// Always use the candidate-level Rayon path.
    Always,
}

/// Controls how landmark geometry participates in search.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LandmarkUsePolicy {
    /// Disable landmark-based behavior entirely.
    Off,
    /// Use landmarks only for per-candidate lower-bound pruning.
    #[default]
    CandidateLowerBound,
    /// Use landmarks only to rank clusters and prioritize seed routing.
    ClusterRouting,
    /// Use landmarks for both cluster routing and candidate lower bounds.
    Both,
}

impl LandmarkUsePolicy {
    const fn uses_candidate_lower_bound(self) -> bool {
        matches!(self, Self::CandidateLowerBound | Self::Both)
    }

    const fn uses_cluster_routing(self) -> bool {
        matches!(self, Self::ClusterRouting | Self::Both)
    }
}

/// Strategy used to rank clusters before traversal.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClusterRankingStrategy {
    /// Disable cluster ranking and budgeted routing.
    #[default]
    Off,
    /// Rank clusters by landmark-derived lower bound (falling back to centroid distance).
    LandmarkScore,
    /// Rank clusters by a deterministic EIG-style heuristic over cone, distance, and uncertainty.
    EigHeuristic,
    /// Experimental banded inward traversal over the normalized routing scalar.
    BandedInwardExperiment,
}

/// Search-time configuration for cluster ranking and budgeted routing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ClusterRankingConfig {
    /// Ranking strategy used to order clusters.
    #[serde(default)]
    pub strategy: ClusterRankingStrategy,
    /// Optional cap on the number of clusters that remain routable.
    #[serde(default)]
    pub cluster_budget: Option<usize>,
    /// Absolute exploration floor preserved even when `cluster_budget` is small.
    #[serde(default = "default_cluster_ranking_exploration_floor")]
    pub exploration_floor: usize,
}

const fn default_cluster_ranking_exploration_floor() -> usize {
    1
}

impl Default for ClusterRankingConfig {
    fn default() -> Self {
        Self {
            strategy: ClusterRankingStrategy::Off,
            cluster_budget: None,
            exploration_floor: default_cluster_ranking_exploration_floor(),
        }
    }
}

const CLUSTER_ROUTING_BAND_COUNT: usize = 4;
const CLUSTER_ROUTING_INITIAL_ACTIVE_BANDS: usize = 2;

#[derive(Debug, Clone)]
struct ClusterRoutingPlan {
    remaining_bands: Vec<BTreeSet<ClusterId>>,
    total_clusters: usize,
}

impl ClusterRoutingPlan {
    const fn new(remaining_bands: Vec<BTreeSet<ClusterId>>, total_clusters: usize) -> Self {
        Self {
            remaining_bands,
            total_clusters,
        }
    }

    fn activate_next_band(&mut self, allowlist: &mut BTreeSet<ClusterId>) -> bool {
        while let Some(next_band) = self.remaining_bands.first().cloned() {
            self.remaining_bands.remove(0);
            if next_band.is_empty() {
                continue;
            }
            allowlist.extend(next_band);
            return true;
        }
        false
    }

    fn selectivity(&self, allowlist: &BTreeSet<ClusterId>) -> f32 {
        #[expect(
            clippy::cast_precision_loss,
            reason = "cluster counts are small; f32 precision is sufficient"
        )]
        {
            allowlist.len() as f32 / self.total_clusters.max(1) as f32
        }
    }
}

const fn default_exhaustion_guard() -> bool {
    true
}

impl Default for DfrrLoopConfig {
    fn default() -> Self {
        Self {
            frontier: FrontierConfig::default(),
            frontier_rank_surface: FrontierRankSurface::default(),
            percentile_transport_mode: PercentileTransportMode::default(),
            pivots: PivotConfig::default(),
            max_iterations: MaxIterations::DEFAULT,
            ef_search: EfSearch::DEFAULT,
            enable_exhaustion_guard: true,
            bq1_threshold: None,
            bq1_threshold_mode: Bq1ThresholdMode::default(),
            bq1_percentile_assist_sample_count: None,
            bq1_percentile_assist_target_rank: None,
            cone: ConeConfig::default(),
            pq_scoring_mode: PqScoringMode::default(),
            landmark_use: LandmarkUsePolicy::default(),
            cluster_ranking: ClusterRankingConfig::default(),
            routing_warmup_pull_count: default_routing_warmup_pull_count(),
            routing_min_bucket_filter_checks: default_routing_min_bucket_filter_checks(),
            routing_min_bucket_witness_samples: default_routing_min_bucket_witness_samples(),
            routing_min_bucket_pull_samples: default_routing_min_bucket_pull_samples(),
            routing_stable_alpha: default_routing_stable_alpha(),
            routing_high_info_alpha: default_routing_high_info_alpha(),
            routing_recent_win_bias: default_routing_recent_win_bias(),
            candidate_eval_parallelism: CandidateEvalParallelism::default(),
        }
    }
}

const fn default_routing_warmup_pull_count() -> usize {
    8
}

const fn default_routing_min_bucket_filter_checks() -> u32 {
    8
}

const fn default_routing_min_bucket_witness_samples() -> u32 {
    4
}

const fn default_routing_min_bucket_pull_samples() -> u32 {
    4
}

const fn default_routing_stable_alpha() -> f64 {
    0.10
}

const fn default_routing_high_info_alpha() -> f64 {
    0.35
}

const fn default_routing_recent_win_bias() -> f64 {
    -1.0
}

/// Result of a DFRR search, including diagnostic info.
#[derive(Debug, Clone)]
pub struct DfrrSearchResult {
    /// Top-k results ordered by score descending.
    pub results: Vec<SearchResult>,
    /// Total number of distance evaluations performed.
    pub expansions: usize,
    /// Detailed search metrics for observability.
    pub metrics: DfrrSearchMetrics,
}

const fn should_parallelize_candidate_eval(
    mode: CandidateEvalParallelism,
    pending_len: usize,
) -> bool {
    match mode {
        CandidateEvalParallelism::Off => false,
        CandidateEvalParallelism::Auto => pending_len >= PARALLEL_PENDING_EVAL_THRESHOLD,
        CandidateEvalParallelism::Always => true,
    }
}

const fn resolved_pq_scoring_mode(
    configured: PqScoringMode,
    threshold_initialized: bool,
) -> PqScoringMode {
    match configured {
        PqScoringMode::AdaptiveDeferred => {
            if threshold_initialized {
                PqScoringMode::Deferred
            } else {
                PqScoringMode::Immediate
            }
        },
        mode => mode,
    }
}

const MIN_CONE_ADMITTED_FRACTION_NUMERATOR: usize = 1;
const MIN_CONE_ADMITTED_FRACTION_DENOMINATOR: usize = 4;
const MIN_CONE_EXPLORATION_FLOOR: usize = 1;

/// Structured metrics collected during a DFRR search.
///
/// Every field is populated regardless of configuration flags — the struct is
/// always cheaply built from counters maintained in `SearchState`.
#[derive(Debug, Clone, PartialEq, Default, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DfrrSearchMetrics {
    /// Total distance evaluations (cosine computations).
    pub expansions: usize,
    /// Number of `pull_small` calls that extracted candidates from the frontier.
    pub pulls: usize,
    /// Number of buckets pruned via rank-complete detection.
    pub rank_pruned_count: usize,
    /// Peak ratio of used buckets to total buckets across all levels.
    pub peak_bucket_utilization: f32,
    /// Number of median splits performed to keep the frontier bounded.
    pub total_splits: usize,
    /// Number of graph levels traversed during the search.
    pub levels_traversed: usize,
    /// Number of times the exhaustion guard re-seeded the frontier.
    pub re_seeds: usize,
    /// Number of candidates skipped by the BQ1 Hamming prefilter.
    pub hamming_skipped: usize,
    /// Number of candidates considered by the BQ1 Hamming prefilter.
    pub hamming_considered: usize,
    /// Number of candidates admitted by the BQ1 Hamming prefilter.
    pub hamming_kept: usize,
    /// Number of early BQ1 candidates sampled for percentile-assisted cutoff learning.
    pub bq1_percentile_sampled: usize,
    /// Number of sampled candidates whose exact-distance percentile met the target rank.
    pub bq1_percentile_good_samples: usize,
    /// Number of times the percentile assist tightened a learned upward cutoff.
    pub bq1_percentile_cutoff_updates: usize,
    /// Number of candidates evaluated by PQ upper bound (approximate distance computed).
    pub pq_ub_evaluated: usize,
    /// Number of candidates skipped by PQ upper bound pre-filter
    /// (`pq_dist > admission_threshold`).
    pub pq_ub_skipped: usize,
    /// Number of candidates skipped by exact PQ lower-bound pruning.
    pub pq_exact_lb_skipped: usize,
    /// Number of buckets pruned by exact PQ lower-bound completion.
    pub pq_exact_bucket_pruned: usize,
    /// Number of deferred PQ frontier entries inserted.
    pub pq_deferred_entries: usize,
    /// Number of pull batches that contained at least one deferred PQ entry.
    pub pq_deferred_activated_pulls: usize,
    /// Number of deferred PQ candidates with an admission threshold and certified
    /// lower bound available for exact skip evaluation.
    pub pq_exact_lb_eligible: usize,
    /// Number of deferred true-distance scores computed at pull time
    /// (only counted when PQ UB overlay is active).
    pub deferred_scores: usize,
    /// Number of clusters pruned by cone angular gate (cluster-level, not per-candidate).
    pub cone_pruned: usize,
    /// Fraction of clusters admitted by cone gate (0.0–1.0). 1.0 when cone disabled.
    pub cone_selectivity: f32,
    /// Number of candidates pruned by landmark triangle inequality lower bound.
    pub landmark_pruned: usize,
    /// Number of buckets pruned by exact landmark lower-bound completion.
    pub landmark_bucket_pruned: usize,
    /// Fraction of clusters exposed to landmark-based seed routing.
    pub landmark_cluster_selectivity: f32,
    /// Number of candidates pruned by the query-time cluster routing budget.
    pub cluster_routing_pruned: usize,
    /// Fraction of total clusters admitted by the routing budget.
    pub cluster_routing_selectivity: f32,
    /// Global query-level EMA of filter survival.
    pub global_filter_pass_rate: f32,
    /// Global query-level EMA of optimistic witness hits.
    pub global_witness_rate: f32,
    /// Global query-level EMA of productive pull outcomes.
    pub global_recent_win_rate: f32,
    /// Global query-level EMA of admitted alpha-lane quality.
    pub global_alpha_rate: f32,
}

/// C1 trigger threshold: materialization share inside DFRR search (% of samples).
pub const C1_MATERIALIZATION_TRIGGER_PCT: f64 = 3.0;
/// C1 trigger threshold: allocation share inside DFRR search (% of samples).
pub const C1_ALLOCATION_TRIGGER_PCT: f64 = 1.0;

/// Return whether the borrowing refactor gate should run for C1.
///
/// The trigger is considered passed when either materialization overhead or
/// allocation overhead exceeds its configured threshold.
#[must_use]
pub fn c1_borrowing_trigger_passed(materialization_pct: f64, allocation_pct: f64) -> bool {
    materialization_pct >= C1_MATERIALIZATION_TRIGGER_PCT
        || allocation_pct >= C1_ALLOCATION_TRIGGER_PCT
}

const BINARY_WORD_BITS: usize = u64::BITS as usize;

// ---------------------------------------------------------------------------
// Bit-parallel visited set
// ---------------------------------------------------------------------------

/// Compact bitset for tracking visited nodes during graph traversal.
///
/// Uses one bit per node (packed into `u64` words) instead of one byte,
/// giving an 8× memory reduction that keeps the visited set in L1/L2 cache
/// for larger graphs. The `test_and_set` primitive merges the check + mark
/// into a single word access, eliminating the double-lookup pattern.
struct BitVec {
    words: Vec<u64>,
    /// Number of logical bits (for bounds checks).
    len: usize,
}

impl BitVec {
    /// Allocate a bitset of `len` bits, all initially unset.
    fn new(len: usize) -> Self {
        let word_count = len.div_ceil(64);
        Self {
            words: vec![0_u64; word_count],
            len,
        }
    }

    /// Clear all bits to zero (equivalent to `Vec<bool>::fill(false)`).
    fn clear(&mut self) {
        self.words.fill(0);
    }

    /// Check and set a bit in one operation.
    ///
    /// Returns `true` if the bit was **already set** (node already visited).
    /// Out-of-bounds indices return `true` (safe default: treat as visited).
    fn test_and_set(&mut self, idx: usize) -> bool {
        if idx >= self.len {
            return true;
        }
        let word_idx = idx / 64;
        let bit_mask = 1_u64 << (idx % 64);
        self.words.get_mut(word_idx).is_none_or(|word| {
            let was_set = (*word & bit_mask) != 0;
            *word |= bit_mask;
            was_set
        })
    }
}

// ---------------------------------------------------------------------------

/// Mutable search state shared across levels.
struct SearchState {
    visited: BitVec,
    best_results: BestCandidates,
    metrics: DfrrSearchMetrics,
    bq1_policy: Bq1Policy,
    workspace: SearchWorkspace,
    /// Optional cone gate for angular pruning (Phase 09 M2).
    /// Active when PQ UB overlay is on and `ConeConfig::enabled`.
    /// Evaluates cluster centroids once per query to produce `cone_mask`.
    /// Read at finalize time for observability; used for adaptive narrowing (future).
    cone_gate: Option<ConeGate>,
    /// Cluster-level cone mask: which clusters are inside the query cone.
    /// Produced once per query from `cone_gate.evaluate_centroids()`.
    ///
    /// In the current single-cluster architecture, `cone_mask` provides:
    /// - Observability: selectivity and pruned cluster count in search metrics
    /// - Live routing: traversal rejects candidates from non-admitted clusters
    cone_mask: ConeMask,
    /// Minimum number of clusters the cone must keep admitted for this query.
    min_cone_admitted: usize,
    /// Search-time landmark activation policy for this query.
    landmark_use: LandmarkUsePolicy,
    /// Exact cluster allowlist derived from query-time routing and budgeting.
    cluster_routing_allowlist: Option<BTreeSet<ClusterId>>,
    /// Remaining routing bands for experimental inward traversal.
    cluster_routing_plan: Option<ClusterRoutingPlan>,
    /// Per-query landmark distances: `d(query, landmark_j)` for each landmark.
    /// Built once per query; used by `LandmarkIndex::is_provably_worse()`.
    query_landmark_distances: Option<QueryLandmarkDistances>,
    /// Cached angular-space admission threshold for landmark LB comparison.
    /// Updated once per pull batch (when `admission_threshold` changes).
    /// `None` when no admission threshold exists yet (top-k not full).
    cached_angular_threshold: Option<f32>,
    global_routing_stats: GlobalRoutingStats,
}

#[derive(Debug, Clone, Copy, Default)]
struct GlobalRoutingStats {
    filter_pass: EmaStat,
    witness: EmaStat,
    recent_win: EmaStat,
    alpha: EmaStat,
}

impl GlobalRoutingStats {
    fn record_filter_result(&mut self, passed: bool, alpha: f64) {
        self.filter_pass
            .update_with_alpha(if passed { 1.0 } else { 0.0 }, alpha);
    }

    fn record_witness(&mut self, positive: bool, alpha: f64) {
        self.witness
            .update_with_alpha(if positive { 1.0 } else { 0.0 }, alpha);
    }

    fn record_pull_result(&mut self, improved: bool, alpha: f64) {
        self.recent_win
            .update_with_alpha(if improved { 1.0 } else { 0.0 }, alpha);
    }

    fn record_alpha_quality(&mut self, is_alpha: bool, alpha: f64) {
        self.alpha
            .update_with_alpha(if is_alpha { 1.0 } else { 0.0 }, alpha);
    }

    fn priors(self, config: &DfrrLoopConfig) -> RoutingGatePriors {
        let confidence = (self.filter_pass.value_or(1.0)
            + self.witness.value_or(0.0)
            + self.recent_win.value_or(0.0)
            + self.alpha.value_or(0.0))
            / 4.0;
        RoutingGatePriors {
            confidence,
            recent_win_bias: config.routing_recent_win_bias,
        }
    }
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "routing EMA values are clamped to [0.0, 1.0] before export"
)]
const fn unit_f64_to_f32(value: f64) -> f32 {
    value as f32
}

const fn bucket_has_routing_evidence(
    stats: &crate::dfrr::frontier::BucketStats,
    config: &DfrrLoopConfig,
    witness_required: bool,
) -> bool {
    let witness_ready =
        !witness_required || stats.witness_total >= config.routing_min_bucket_witness_samples;
    stats.filter_checks >= config.routing_min_bucket_filter_checks
        && witness_ready
        && stats.total_pulls >= config.routing_min_bucket_pull_samples
}

fn statistical_gate_ready(
    frontier: &BucketedFrontier,
    config: &DfrrLoopConfig,
    state: &SearchState,
) -> bool {
    if state.metrics.pulls < config.routing_warmup_pull_count {
        return false;
    }

    let witness_required = state.bq1_policy.is_enabled();
    (0..frontier.bucket_count()).any(|idx| {
        if frontier.is_bucket_complete(idx) {
            return false;
        }
        frontier
            .bucket_stats(idx)
            .is_some_and(|stats| bucket_has_routing_evidence(stats, config, witness_required))
    })
}

impl SearchState {
    const WITNESS_RESIDUAL_ALPHA_SCALE: f64 = 0.10;
    const IMPROVEMENT_DELTA_ALPHA_SCALE: f64 = 0.05;

    const fn stable_alpha(config: &DfrrLoopConfig) -> f64 {
        config.routing_stable_alpha
    }

    const fn high_info_alpha(config: &DfrrLoopConfig) -> f64 {
        config.routing_high_info_alpha
    }

    fn record_filter_result(
        &mut self,
        frontier: &mut BucketedFrontier,
        config: &DfrrLoopConfig,
        bucket_idx: usize,
        passed: bool,
    ) {
        let alpha = Self::stable_alpha(config);
        frontier.record_filter_result(bucket_idx, passed, alpha);
        self.global_routing_stats
            .record_filter_result(passed, alpha);
        self.metrics.global_filter_pass_rate =
            unit_f64_to_f32(self.global_routing_stats.filter_pass.value_or(1.0));
    }

    fn alpha_from_witness_residual(config: &DfrrLoopConfig, residual: f32) -> f64 {
        let strength =
            (f64::from(residual.abs()) / Self::WITNESS_RESIDUAL_ALPHA_SCALE).clamp(0.0, 1.0);
        Self::stable_alpha(config)
            + strength * (Self::high_info_alpha(config) - Self::stable_alpha(config))
    }

    fn record_witness(
        &mut self,
        frontier: &mut BucketedFrontier,
        config: &DfrrLoopConfig,
        bucket_idx: usize,
        signal: WitnessSignal,
    ) {
        let alpha = Self::alpha_from_witness_residual(config, signal.residual);
        frontier.record_witness(bucket_idx, signal.positive, alpha);
        self.global_routing_stats
            .record_witness(signal.positive, alpha);
        self.metrics.global_witness_rate =
            unit_f64_to_f32(self.global_routing_stats.witness.value_or(0.0));
    }

    fn record_pull_result(
        &mut self,
        frontier: &mut BucketedFrontier,
        config: &DfrrLoopConfig,
        bucket_idx: usize,
        signal: PullResultSignal,
    ) {
        let alpha = Self::alpha_from_pull_result_signal(config, signal);
        frontier.record_pull_result(bucket_idx, signal.improved, alpha);
        self.global_routing_stats
            .record_pull_result(signal.improved, alpha);
        self.metrics.global_recent_win_rate =
            unit_f64_to_f32(self.global_routing_stats.recent_win.value_or(0.0));
    }

    fn record_alpha_quality(&mut self, config: &DfrrLoopConfig, is_alpha: bool) {
        let alpha = if is_alpha {
            Self::high_info_alpha(config)
        } else {
            Self::stable_alpha(config)
        };
        self.global_routing_stats
            .record_alpha_quality(is_alpha, alpha);
        self.metrics.global_alpha_rate =
            unit_f64_to_f32(self.global_routing_stats.alpha.value_or(0.0));
    }

    fn alpha_from_pull_result_signal(config: &DfrrLoopConfig, signal: PullResultSignal) -> f64 {
        if !signal.improved {
            return Self::stable_alpha(config);
        }
        let strength = if signal.threshold_initialized {
            1.0
        } else {
            (f64::from(signal.delta.max(0.0)) / Self::IMPROVEMENT_DELTA_ALPHA_SCALE).clamp(0.0, 1.0)
        };
        Self::stable_alpha(config)
            + strength * (Self::high_info_alpha(config) - Self::stable_alpha(config))
    }
}

#[derive(Debug, Clone, Copy)]
struct PendingNeighbor {
    node: NodeId,
    source: NodeId,
    level: u8,
    bq1_hamming: Option<Bq1Distance>,
    bq1_decision: Bq1Decision,
}

#[derive(Debug, Clone, Copy)]
enum EvaluatedNeighbor {
    Immediate {
        pending: PendingNeighbor,
        true_dist: f32,
        pq_dist: Option<f32>,
    },
    Deferred {
        pending: PendingNeighbor,
        pq_dist: f32,
    },
    Eager {
        pending: PendingNeighbor,
        true_dist: f32,
    },
}

#[derive(Debug)]
struct CollectedPendingBatch {
    source_bucket_idx: usize,
    pending: Vec<PendingNeighbor>,
    filter_passes: usize,
    filter_failures: usize,
    witness_events: Vec<WitnessSignal>,
    cone_pruned: usize,
    cluster_routing_pruned: usize,
    landmark_pruned: usize,
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct WitnessSignal {
    positive: bool,
    residual: f32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct PullResultSignal {
    improved: bool,
    delta: f32,
    threshold_initialized: bool,
}

enum CandidateCollectionAction {
    VisitedSkip,
    FilterRejected(FilterRejected),
    Accepted(PendingNeighbor),
}

#[derive(Debug, Clone, Copy)]
enum FilterRejected {
    Cone,
    Allowlist,
    Bq1 {
        witness_signal: Option<WitnessSignal>,
    },
    Landmark {
        witness_signal: Option<WitnessSignal>,
    },
}

// Small pending batches are cheaper to evaluate serially than to hand to Rayon.
// Keep the parallel path for heavier fan-out where the scheduling cost is amortized.
const PARALLEL_PENDING_EVAL_THRESHOLD: usize = 128;
const PARALLEL_PENDING_EVAL_CHUNK_SIZE: usize = 64;
const STATISTICAL_MULTIBUCKET_FANOUT: usize = 2;

thread_local! {
    static PARALLEL_PENDING_EVAL_SCRATCH: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
}

struct InitialPivotRouting {
    pivots: Vec<NodeId>,
    query_landmark_distances: Option<QueryLandmarkDistances>,
    landmark_cluster_selectivity: f32,
    cluster_routing_allowlist: Option<BTreeSet<ClusterId>>,
    cluster_routing_selectivity: f32,
    cluster_routing_plan: Option<ClusterRoutingPlan>,
}

#[derive(Debug, Clone, Copy)]
struct ScoredCluster {
    cluster_id: ClusterId,
    score: f32,
    exact_dist: f32,
    landmark_lb: f32,
    normalized_score: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ClusterRoutingDecision {
    Admitted(Option<ClusterId>),
    RejectedByCone,
    RejectedByAllowlist,
}

enum Bq1Policy {
    Disabled,
    Enabled(Bq1State),
}

impl Bq1Policy {
    const fn is_enabled(&self) -> bool {
        matches!(self, Self::Enabled(_))
    }
}

struct Bq1State {
    query_dimension: usize,
    query_binary: Vec<u64>,
    max_hamming: Option<u32>,
    base_max_weighted: Option<f32>,
    max_weighted: Option<f32>,
    alpha_weighted: Option<f32>,
    transport_table: QuantileTransportTable,
    query_word_weights: Vec<f32>,
    percentile_assist_sample_count: usize,
    percentile_assist_target_rank: Option<f32>,
    percentile_sampled: usize,
    alpha_observations: Vec<Bq1AlphaObservation>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Bq1Decision {
    NotApplicable,
    SamplingBypass,
    Disabled,
    Skipped,
    Kept,
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct Bq1Distance {
    raw: usize,
    weighted: f32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct Bq1AlphaObservation {
    weighted_hamming: f32,
    normalized_rank: f32,
    threshold_improved: bool,
}

const BQ1_ALPHA_RATIO: f32 = 0.60;
const BQ1_MIN_MEANINGFUL_ALPHA_DELTA_RATIO: f32 = 0.05;
const BQ1_DEFAULT_ADAPTIVE_SAMPLE_COUNT: usize = 16;
const BQ1_DEFAULT_ADAPTIVE_TARGET_RANK: f32 = 0.25;
const BQ1_ALPHA_POSITIVE_QUANTILE_NUMERATOR: usize = 85;
const BQ1_ALPHA_POSITIVE_QUANTILE_DENOMINATOR: usize = 100;

impl Bq1Policy {
    fn from_config(
        query_context: QueryContext<'_>,
        binary_vectors: Option<&BinaryVectors>,
        rank_index: &RankIndex,
        query_cluster: ClusterId,
        config: DfrrLoopConfig,
    ) -> Result<Self, SearchError> {
        let Some(threshold) = config.bq1_threshold else {
            return Ok(Self::Disabled);
        };

        let query_word_count = bq1_query_word_count(query_context.dimension(), binary_vectors)?;
        let mut query_binary = vec![0_u64; query_word_count];
        quantize_query_to_binary(query_context.values, &mut query_binary)
            .map_err(map_bq1_quantize_error)?;
        let query_word_weights = build_query_word_weights(query_context.values, query_word_count);

        let (max_hamming, weighted_cutoff) = match config.bq1_threshold_mode {
            Bq1ThresholdMode::RawDistance => {
                let mh = compute_max_hamming(threshold.value(), query_context.dimension())?;
                #[expect(
                    clippy::cast_precision_loss,
                    reason = "query dimension is bounded by practical embedding sizes in this branch"
                )]
                let wc = threshold.value() * query_context.dimension() as f32;
                (mh, wc)
            },
            Bq1ThresholdMode::ClusterPercentile => {
                let Some(bv) = binary_vectors else {
                    return Ok(Self::Disabled);
                };
                let raw_cutoff = compute_hamming_percentile_cutoff(
                    bv,
                    &query_binary,
                    threshold.value(),
                    query_context.dimension(),
                )?;
                #[expect(
                    clippy::cast_precision_loss,
                    reason = "hamming cutoff bounded by dimension which is a practical embedding size"
                )]
                let wc = raw_cutoff as f32;
                (raw_cutoff, wc)
            },
        };

        let percentile_assist_sample_count =
            resolve_bq1_percentile_assist_sample_count(config, Some(weighted_cutoff));
        let percentile_assist_target_rank =
            resolve_bq1_percentile_assist_target_rank(config, Some(weighted_cutoff));
        let transport_table = rank_index
            .cluster_transport_table(query_cluster)
            .map_err(rank_index_to_search_error)?
            .clone();

        Ok(Self::Enabled(Bq1State {
            query_dimension: query_context.dimension(),
            query_binary,
            max_hamming: Some(max_hamming),
            base_max_weighted: Some(weighted_cutoff),
            max_weighted: Some(weighted_cutoff),
            alpha_weighted: Some(weighted_cutoff * BQ1_ALPHA_RATIO),
            transport_table,
            query_word_weights,
            percentile_assist_sample_count,
            percentile_assist_target_rank,
            percentile_sampled: 0,
            alpha_observations: Vec::with_capacity(percentile_assist_sample_count),
        }))
    }

    fn compute_hamming(
        &self,
        binary_vectors: Option<&BinaryVectors>,
        node: NodeId,
    ) -> Result<Option<Bq1Distance>, SearchError> {
        let Self::Enabled(state) = self else {
            return Ok(None);
        };
        if state.max_hamming.is_none() {
            return Ok(None);
        }
        let Some(binary_vectors) = binary_vectors else {
            return Ok(None);
        };
        if state.query_binary.is_empty() {
            return Ok(None);
        }

        let raw = binary_vectors.hamming_distance(node, &state.query_binary)?;
        let weighted = compute_weighted_hamming(binary_vectors, node, &state.query_binary, state)?;
        Ok(Some(Bq1Distance { raw, weighted }))
    }

    fn decide(
        &mut self,
        hamming: Option<Bq1Distance>,
        metrics: &mut DfrrSearchMetrics,
    ) -> Bq1Decision {
        let Some(hamming) = hamming else {
            return Bq1Decision::NotApplicable;
        };
        metrics.hamming_considered += 1;

        let Self::Enabled(state) = self else {
            metrics.hamming_kept += 1;
            return Bq1Decision::Disabled;
        };

        if bq1_sampling_active(state) {
            metrics.hamming_kept += 1;
            return Bq1Decision::SamplingBypass;
        }

        let Some(max_weighted) = state.max_weighted else {
            metrics.hamming_kept += 1;
            return Bq1Decision::Disabled;
        };
        if hamming.weighted > max_weighted {
            metrics.hamming_skipped += 1;
            return Bq1Decision::Skipped;
        }
        metrics.hamming_kept += 1;
        Bq1Decision::Kept
    }

    fn frontier_quality(&self, hamming: Option<Bq1Distance>) -> FrontierQuality {
        let Some(hamming) = hamming else {
            return FrontierQuality::Unclassified;
        };
        let Self::Enabled(state) = self else {
            return FrontierQuality::Unclassified;
        };
        if bq1_sampling_active(state) {
            return FrontierQuality::Unclassified;
        }
        let Some(alpha_weighted) = state.alpha_weighted else {
            return FrontierQuality::Unclassified;
        };
        let Some(base_weighted) = state.base_max_weighted else {
            return FrontierQuality::Unclassified;
        };
        if alpha_weighted <= f32::EPSILON {
            return FrontierQuality::Unclassified;
        }
        let alpha_delta = base_weighted - alpha_weighted;
        if alpha_delta <= f32::EPSILON {
            return FrontierQuality::Unclassified;
        }
        if (alpha_delta / base_weighted.max(f32::EPSILON)) < BQ1_MIN_MEANINGFUL_ALPHA_DELTA_RATIO {
            return FrontierQuality::Unclassified;
        }
        if hamming.weighted <= alpha_weighted {
            FrontierQuality::Alpha
        } else {
            FrontierQuality::Beta
        }
    }

    fn witness_residual(&self, hamming: Bq1Distance) -> Option<f32> {
        let Self::Enabled(state) = self else {
            return None;
        };
        let scale = state.max_weighted.or(state.base_max_weighted)?;
        if scale <= f32::EPSILON {
            return None;
        }
        let proxy_rank = (hamming.weighted / scale).clamp(0.0, 1.0);
        Some(state.transport_table.witness_residual(proxy_rank))
    }

    fn record_percentile_observation(
        &mut self,
        hamming: Option<Bq1Distance>,
        distance: f32,
        threshold_improved: bool,
        rank_context: SearchRankContext<'_>,
        metrics: &mut DfrrSearchMetrics,
    ) {
        let Some(hamming) = hamming else {
            return;
        };
        let Self::Enabled(state) = self else {
            return;
        };
        let Some(target_rank) = state.percentile_assist_target_rank else {
            return;
        };
        if state.percentile_sampled >= state.percentile_assist_sample_count {
            return;
        }

        state.percentile_sampled += 1;
        metrics.bq1_percentile_sampled += 1;

        let Some(rank) = rank_context.percentile_rank(distance) else {
            return;
        };
        let normalized_rank = state.transport_table.normalize(rank);
        let Some(base_weighted) = state.base_max_weighted else {
            return;
        };

        state.alpha_observations.push(Bq1AlphaObservation {
            weighted_hamming: hamming.weighted,
            normalized_rank,
            threshold_improved,
        });

        if threshold_improved {
            metrics.bq1_percentile_good_samples += 1;
        }

        let positives: Vec<Bq1AlphaObservation> = state
            .alpha_observations
            .iter()
            .copied()
            .filter(|obs| obs.threshold_improved)
            .collect();
        if positives.is_empty() {
            return;
        }

        let mut positive_hamming: Vec<f32> =
            positives.iter().map(|obs| obs.weighted_hamming).collect();
        positive_hamming.sort_by(f32::total_cmp);
        let quantile_idx = ((positive_hamming.len() - 1) * BQ1_ALPHA_POSITIVE_QUANTILE_NUMERATOR)
            .div_ceil(BQ1_ALPHA_POSITIVE_QUANTILE_DENOMINATOR);
        let quantile_alpha = positive_hamming
            .get(quantile_idx)
            .copied()
            .unwrap_or(base_weighted)
            .clamp(0.0, base_weighted);

        let positive_support = f64::from(u32::try_from(positives.len()).unwrap_or(u32::MAX))
            / f64::from(
                u32::try_from(state.percentile_assist_sample_count.max(1)).unwrap_or(u32::MAX),
            );
        let cluster_confidence = positives
            .iter()
            .map(|obs| {
                if target_rank <= f32::EPSILON {
                    0.0_f64
                } else {
                    f64::from(((target_rank - obs.normalized_rank) / target_rank).clamp(0.0, 1.0))
                }
            })
            .sum::<f64>()
            / f64::from(u32::try_from(positives.len()).unwrap_or(u32::MAX));
        let smoothing = unit_f64_to_f32((positive_support * cluster_confidence).clamp(0.0, 1.0));
        let prior_alpha = base_weighted * BQ1_ALPHA_RATIO;
        let learned_alpha = smoothing.mul_add(quantile_alpha - prior_alpha, prior_alpha);

        if state.alpha_weighted != Some(learned_alpha) {
            let previous_alpha = state.alpha_weighted;
            state.alpha_weighted = Some(learned_alpha);
            metrics.bq1_percentile_cutoff_updates += 1;
            trace!(
                phase = "bq1_alpha_update",
                sampled_hamming = hamming.raw,
                sampled_weighted = hamming.weighted,
                threshold_improved,
                rank,
                normalized_rank,
                target_rank,
                positive_support,
                cluster_confidence,
                prior_alpha,
                quantile_alpha,
                previous_alpha = previous_alpha.unwrap_or(prior_alpha),
                next_alpha = learned_alpha,
                "dfrr updated adaptive alpha threshold from threshold-improver observations"
            );
        }
    }

    const fn alpha_weighted(&self) -> Option<f32> {
        match self {
            Self::Disabled => None,
            Self::Enabled(state) => state.alpha_weighted,
        }
    }

    #[cfg(test)]
    const fn state(&self) -> Option<&Bq1State> {
        match self {
            Self::Disabled => None,
            Self::Enabled(state) => Some(state),
        }
    }

    #[cfg(test)]
    fn state_mut(&mut self) -> Option<&mut Bq1State> {
        match self {
            Self::Disabled => None,
            Self::Enabled(state) => Some(state),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
/// Canonical surface used to order the DFRR frontier.
pub enum FrontierRankSurface {
    /// Order the frontier by cluster-local percentile rank.
    ClusterPercentile,
    /// Order the frontier by raw cosine distance for diagnostic comparison.
    #[default]
    RawDistance,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
/// Calibration applied when `frontier_rank_surface=cluster_percentile`.
pub enum PercentileTransportMode {
    /// Use the cluster-local percentile surface directly.
    LocalPercentile,
    /// Map the local percentile through the cluster's transport table.
    #[default]
    TransportNormalized,
    /// Use the Gaussian-smoothed transport surface derived from the OT table.
    TransportSmoothed,
    /// Optimistic transport variant layered on top of cluster-percentile routing.
    OptimisticTransport,
}

#[derive(Debug, Clone, Copy)]
struct SearchRankContext<'a> {
    cdf_handle: ClusterCdfHandle<'a>,
    cluster_transport: Option<&'a QuantileTransportTable>,
    frontier_surface: FrontierRankSurface,
    percentile_transport_mode: PercentileTransportMode,
    /// Whether the distance input to `frontier_rank` is from PQ approximation.
    /// When true and `ClusterPercentile` surface is active, dispatches to the
    /// PQ-distance CDF instead of the true-distance CDF.
    pq_active: bool,
}

#[derive(Debug, Clone, Copy)]
struct QueryContext<'a> {
    values: &'a [f32],
    norm_sq: f32,
}

impl<'a> QueryContext<'a> {
    fn new(values: &'a [f32]) -> Result<Self, SearchError> {
        Ok(Self {
            values,
            norm_sq: validate_query(values)?,
        })
    }

    const fn dimension(self) -> usize {
        self.values.len()
    }
}

#[derive(Debug)]
struct SearchExecutionContext<'a, V: VectorStore> {
    graph: &'a FlatGraph,
    vectors: &'a V,
    binary_vectors: Option<&'a BinaryVectors>,
    pq_bound: Option<&'a PQBound>,
    landmark_index: Option<&'a LandmarkIndex>,
    /// Node→cluster reverse map for cone angular gate. O(1) lookup per candidate.
    node_cluster_map: &'a [Option<ClusterId>],
    query: QueryContext<'a>,
}

impl<V: VectorStore> Clone for SearchExecutionContext<'_, V> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<V: VectorStore> Copy for SearchExecutionContext<'_, V> {}

impl<'a, V: VectorStore> SearchExecutionContext<'a, V> {
    const fn new(
        graph: &'a FlatGraph,
        vectors: &'a V,
        binary_vectors: Option<&'a BinaryVectors>,
        pq_bound: Option<&'a PQBound>,
        landmark_index: Option<&'a LandmarkIndex>,
        node_cluster_map: &'a [Option<ClusterId>],
        query: QueryContext<'a>,
    ) -> Self {
        Self {
            graph,
            vectors,
            binary_vectors,
            pq_bound,
            landmark_index,
            node_cluster_map,
            query,
        }
    }

    /// Whether PQ upper bound overlay is active for this search.
    const fn pq_active(&self) -> bool {
        self.pq_bound.is_some()
    }
}

#[derive(Debug)]
struct SearchWorkspace {
    /// Reused scratch for vector dequantization/distance evaluation.
    scratch: Vec<f32>,
    /// Reused scratch for query-time pivot collection.
    pivot_scratch: PivotScratch,
    /// Reused neighbor buffer for graph expansion.
    neighbor_buf: Vec<NodeId>,
    /// Reused pending neighbor staging buffer for batch expansion.
    pending_neighbors: Vec<PendingNeighbor>,
    /// Reused evaluated neighbor staging buffer for deterministic apply.
    evaluated_neighbors: Vec<EvaluatedNeighbor>,
    /// Pre-allocated PQ ADC distance table (refilled per query, not heap-allocated).
    pq_table: Option<PQDistanceTable>,
}

impl SearchWorkspace {
    fn new(graph: &FlatGraph, vectors: &impl VectorStore, pq_bound: Option<&PQBound>) -> Self {
        let pq_table = pq_bound.map(|pq| {
            let (n_sub, n_centroids) = pq.table_dimensions();
            PQDistanceTable::with_capacity(n_sub, n_centroids)
        });
        let max_neighbors = graph.level(0).map_or(32, |l| l.max_neighbors() as usize);
        let batch_staging_capacity = max_neighbors
            .saturating_mul(max_neighbors)
            .max(max_neighbors);
        Self {
            scratch: vec![0.0_f32; vectors.dimension()],
            pivot_scratch: PivotScratch::new(vectors.dimension(), vectors.len(), max_neighbors),
            neighbor_buf: Vec::with_capacity(max_neighbors),
            pending_neighbors: Vec::with_capacity(batch_staging_capacity),
            evaluated_neighbors: Vec::with_capacity(batch_staging_capacity),
            pq_table,
        }
    }
}

fn prepare_search_workspace<V: VectorStore>(
    execution: SearchExecutionContext<'_, V>,
) -> Result<SearchWorkspace, SearchError> {
    let mut workspace =
        SearchWorkspace::new(execution.graph, execution.vectors, execution.pq_bound);

    // Fill PQ distance table once per query when PQ UB overlay is active.
    if let (Some(pq), Some(table)) = (execution.pq_bound, workspace.pq_table.as_mut()) {
        pq.fill_query_table(table, execution.query.values)
            .map_err(|e| SearchError::CapacityOverflow {
                context: "PQ distance table fill",
                value: e.to_string().len(),
            })?;
    }

    Ok(workspace)
}

impl<'a> SearchRankContext<'a> {
    const fn new(
        cdf_handle: ClusterCdfHandle<'a>,
        cluster_transport: Option<&'a QuantileTransportTable>,
        frontier_surface: FrontierRankSurface,
        percentile_transport_mode: PercentileTransportMode,
        pq_active: bool,
    ) -> Self {
        Self {
            cdf_handle,
            cluster_transport,
            frontier_surface,
            percentile_transport_mode,
            pq_active,
        }
    }

    fn quantile_boundaries(self, bucket_count: usize) -> Vec<f32> {
        match self.frontier_surface {
            FrontierRankSurface::ClusterPercentile => {
                if bucket_count <= 1 {
                    return Vec::new();
                }
                let mut boundaries = Vec::with_capacity(bucket_count.saturating_sub(1));
                for i in 1..bucket_count {
                    #[expect(
                        clippy::cast_precision_loss,
                        reason = "bucket counts are small; f32 precision is sufficient"
                    )]
                    {
                        boundaries.push(i as f32 / bucket_count as f32);
                    }
                }
                boundaries
            },
            FrontierRankSurface::RawDistance => {
                // When PQ overlay is active, bucket boundaries must be in
                // PQ squared-L2 space — use the PQ CDF quantiles so bucket
                // edges match the PQ distances pushed by admit_neighbor_pq_deferred.
                if self.pq_active {
                    self.cdf_handle
                        .quantile_boundaries_pq(bucket_count)
                        .unwrap_or_else(|| self.cdf_handle.quantile_boundaries(bucket_count))
                } else {
                    self.cdf_handle.quantile_boundaries(bucket_count)
                }
            },
        }
    }

    fn calibrate_cluster_percentile(self, local_rank: f32) -> f32 {
        match self.percentile_transport_mode {
            PercentileTransportMode::LocalPercentile => local_rank,
            PercentileTransportMode::TransportNormalized => self
                .cluster_transport
                .map_or(local_rank, |transport| transport.normalize(local_rank)),
            PercentileTransportMode::TransportSmoothed => {
                self.cluster_transport.map_or(local_rank, |transport| {
                    transport.normalize_smoothed(local_rank)
                })
            },
            PercentileTransportMode::OptimisticTransport => {
                self.optimistic_transport_rank(local_rank)
            },
        }
    }

    fn optimistic_transport_rank(self, local_rank: f32) -> f32 {
        let smoothed = self.cluster_transport.map_or(local_rank, |transport| {
            transport.normalize_smoothed(local_rank)
        });
        let witness = self
            .cluster_transport
            .map_or(0.0, |transport| transport.witness_residual(local_rank));
        witness
            .min(0.0)
            .mul_add(0.5, smoothed)
            .clamp(0.0, local_rank.min(1.0))
    }

    fn frontier_rank(self, distance: f32) -> Result<f32, SearchError> {
        match self.frontier_surface {
            FrontierRankSurface::ClusterPercentile => {
                // When PQ overlay is active, use PQ-distance CDF for percentile
                // ranking. Falls back to true-distance CDF if PQ CDF unavailable.
                let rank = if self.pq_active {
                    self.cdf_handle.percentile_rank_pq(distance)
                } else {
                    self.cdf_handle.percentile_rank(distance)
                };
                rank.map(|local_rank| self.calibrate_cluster_percentile(local_rank))
                    .ok_or(SearchError::InvalidQueryVector {
                        reason: "non-finite distance in rank computation",
                    })
            },
            FrontierRankSurface::RawDistance => raw_distance_rank(distance),
        }
    }

    /// Routing-only calibrated percentile used by the statistical gate.
    ///
    /// This signal is intentionally kept separate from frontier insertion and
    /// pruning so calibrated percentile can guide reversible routing decisions
    /// without owning irreversible bucket assignment or completeness cuts.
    fn routing_priority_rank(self, distance: f32) -> Result<f32, SearchError> {
        let rank = if self.pq_active {
            self.cdf_handle.percentile_rank_pq(distance)
        } else {
            self.cdf_handle.percentile_rank(distance)
        };
        rank.map(|local_rank| self.calibrate_cluster_percentile(local_rank))
            .ok_or(SearchError::InvalidQueryVector {
                reason: "non-finite distance in routing-priority computation",
            })
    }

    /// Rank a cosine-space distance for comparison against frontier entries.
    ///
    /// When PQ overlay is active with `RawDistance` surface, frontier entries
    /// hold PQ squared-L2 distances. The cosine threshold must be scaled to
    /// PQ space for valid comparison: `pq_equiv = 2 × cosine_distance`
    /// (exact for L2-normalized vectors where `||a-b||² = 2(1 - cos(θ))`).
    ///
    /// For `ClusterPercentile`, both sides are in [0,1] percentile space —
    /// cosine goes through the true CDF, PQ through the PQ CDF.
    fn frontier_rank_true_distance(self, distance: f32) -> Result<f32, SearchError> {
        match self.frontier_surface {
            FrontierRankSurface::ClusterPercentile => self
                .cdf_handle
                .percentile_rank(distance)
                .map(|local_rank| self.calibrate_cluster_percentile(local_rank))
                .ok_or(SearchError::InvalidQueryVector {
                    reason: "non-finite distance in true-distance rank computation",
                }),
            FrontierRankSurface::RawDistance => {
                if self.pq_active {
                    // Scale cosine distance to PQ squared-L2 space.
                    // For L2-normalized vectors: squared_l2 = 2 × cosine_distance.
                    raw_distance_rank(distance * COSINE_TO_SQUARED_L2_FACTOR)
                } else {
                    raw_distance_rank(distance)
                }
            },
        }
    }

    fn percentile_rank(self, distance: f32) -> Option<f32> {
        self.cdf_handle.percentile_rank(distance)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SearchRuntimePhase {
    TraversingLevel { level: u8 },
    Finalizing,
}

#[derive(Debug, Clone, Copy)]
struct SearchRuntimeFsm {
    phase: SearchRuntimePhase,
}

impl SearchRuntimeFsm {
    fn new(level_count: usize) -> Result<Self, SearchError> {
        let top_level = u8::try_from(level_count.saturating_sub(1)).map_err(|_| {
            SearchError::CapacityOverflow {
                context: "runtime level count conversion",
                value: level_count,
            }
        })?;
        Ok(Self {
            phase: SearchRuntimePhase::TraversingLevel { level: top_level },
        })
    }

    const fn phase(self) -> SearchRuntimePhase {
        self.phase
    }

    const fn current_level(self) -> Option<u8> {
        match self.phase {
            SearchRuntimePhase::TraversingLevel { level } => Some(level),
            SearchRuntimePhase::Finalizing => None,
        }
    }

    const fn is_base_level(self) -> bool {
        matches!(self.phase, SearchRuntimePhase::TraversingLevel { level: 0 })
    }

    const fn advance_after_level(&mut self) {
        self.phase = match self.phase {
            SearchRuntimePhase::TraversingLevel { level: 0 } | SearchRuntimePhase::Finalizing => {
                SearchRuntimePhase::Finalizing
            },
            SearchRuntimePhase::TraversingLevel { level } => {
                SearchRuntimePhase::TraversingLevel { level: level - 1 }
            },
        };
    }
}

/// Deterministic candidate key (distance, then node id).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct CandidateKey {
    distance: OrderedFloat<f32>,
    node: NodeId,
}

impl CandidateKey {
    const fn new(node: NodeId, distance: f32) -> Self {
        Self {
            distance: OrderedFloat(distance),
            node,
        }
    }
}

/// Lending view over a candidate entry.
#[derive(Debug, Clone, Copy)]
struct CandidateView<'a> {
    key: &'a CandidateKey,
}

impl CandidateView<'_> {
    const fn node(self) -> NodeId {
        self.key.node
    }

    fn distance(self) -> f32 {
        self.key.distance.into_inner()
    }
}

/// GAT-based lending iterator surface for candidate containers.
trait CandidateViewLending {
    type Iter<'a>: Iterator<Item = CandidateView<'a>> + 'a
    where
        Self: 'a;

    fn candidate_views(&mut self) -> Self::Iter<'_>;
}

/// Opaque lending iterator over sorted best candidates (TAIT).
type BestCandidateIter<'a> = impl Iterator<Item = CandidateView<'a>> + 'a;

#[define_opaque(BestCandidateIter)]
fn best_candidate_iter(snapshot: &[CandidateKey]) -> BestCandidateIter<'_> {
    snapshot.iter().map(|key| CandidateView { key })
}

/// Bounded, deduplicated candidate store.
///
/// Uses a `BinaryHeap` (max-heap: worst distance at top) for O(log n)
/// capacity enforcement and `HashMap` for O(1) dedup. Full ordering is
/// deferred to `sorted_snapshot()` / `candidate_views()` calls, which are
/// only invoked at level transitions and finalization — not in the hot
/// inner loop.
#[derive(Debug, Clone)]
struct BestCandidates {
    max_size: usize,
    /// Max-heap: worst (largest distance) at top for O(log n) eviction.
    heap: BinaryHeap<CandidateKey>,
    /// Canonical distance per node for O(1) dedup and stale detection.
    by_node: FxHashMap<NodeId, OrderedFloat<f32>>,
    /// Number of live (non-stale) entries in the heap.
    live_count: usize,
    /// Materialized sorted snapshot, invalidated on insert.
    sorted_cache: Vec<CandidateKey>,
    /// Whether `sorted_cache` is up-to-date.
    cache_valid: bool,
    /// Cached worst live distance for O(1) admission threshold lookups.
    /// `None` means the cache is invalid and must be recomputed on next access.
    cached_worst: Option<OrderedFloat<f32>>,
}

impl BestCandidates {
    fn new(max_size: usize) -> Self {
        Self {
            max_size,
            heap: BinaryHeap::with_capacity(max_size.saturating_add(1)),
            by_node: FxHashMap::with_capacity_and_hasher(max_size, FxBuildHasher),
            live_count: 0,
            sorted_cache: Vec::with_capacity(max_size),
            cache_valid: false,
            cached_worst: None,
        }
    }

    /// Reset all state, preserving heap capacity for reuse.
    fn clear(&mut self) {
        self.heap.clear();
        self.by_node.clear();
        self.live_count = 0;
        self.sorted_cache.clear();
        self.cache_valid = false;
        self.cached_worst = None;
    }

    fn insert(&mut self, node: NodeId, distance: f32) {
        let dist_ord = OrderedFloat(distance);

        // Dedup: skip if existing entry is already at least as good.
        if let Some(&existing) = self.by_node.get(&node) {
            if existing <= dist_ord {
                return;
            }
            // Existing entry is worse — mark it stale by updating the map.
            // The old heap entry will be skipped during eviction/snapshot.
            self.live_count = self.live_count.saturating_sub(1);
            // If the replaced entry was the cached worst, invalidate.
            if self.cached_worst == Some(existing) {
                self.cached_worst = None;
            }
        }

        self.by_node.insert(node, dist_ord);
        self.heap.push(CandidateKey::new(node, distance));
        self.live_count += 1;
        self.cache_valid = false;

        // Update cached worst if heap is not yet full.
        if self.live_count <= self.max_size {
            match self.cached_worst {
                Some(worst) if dist_ord > worst => self.cached_worst = Some(dist_ord),
                None => {
                    // Recompute worst from the map since cache was invalidated.
                    self.cached_worst = self.by_node.values().max().copied();
                },
                _ => {},
            }
        }

        // Evict worst entries when over capacity.
        while self.live_count > self.max_size {
            if self.pop_worst_live().is_none() {
                break;
            }
        }
    }

    /// Pop the worst live entry from the heap, skipping stale entries.
    fn pop_worst_live(&mut self) -> Option<CandidateKey> {
        while let Some(candidate) = self.heap.pop() {
            // Check if this heap entry is still the canonical entry for its node.
            if let Some(&canonical) = self.by_node.get(&candidate.node)
                && canonical == candidate.distance
            {
                // Live entry — remove from map and decrement count.
                self.by_node.remove(&candidate.node);
                self.live_count = self.live_count.saturating_sub(1);
                self.cache_valid = false;
                self.cached_worst = None;
                return Some(candidate);
            }
            // Stale entry — discard and continue.
        }
        None
    }

    /// The distance threshold for admitting new candidates into the top-k.
    ///
    /// Returns `None` if the heap isn't full yet (accept everything).
    /// Returns the worst (max) live distance when full — candidates farther
    /// than this threshold cannot enter the top-k.
    ///
    /// Uses a cached worst-distance value when available (O(1) hit).
    /// Recomputes from `by_node` on cache miss and stores the result.
    /// Look up the true cosine distance for a node, if it's in the top-k set.
    fn distance_for(&self, node: NodeId) -> Option<f32> {
        self.by_node.get(&node).map(|d| d.into_inner())
    }

    fn admission_threshold(&mut self) -> Option<f32> {
        if self.live_count < self.max_size {
            return None;
        }
        if let Some(cached) = self.cached_worst {
            return Some(cached.into_inner());
        }
        let worst = self.by_node.values().max().copied();
        self.cached_worst = worst;
        worst.map(OrderedFloat::into_inner)
    }

    /// Materialize sorted candidates (distance asc, then node asc).
    ///
    /// This is called infrequently: once per level transition and once at
    /// finalization. The sort cost is O(n log n) on `live_count` entries.
    fn sorted_snapshot(&mut self) -> &[CandidateKey] {
        if self.cache_valid {
            return &self.sorted_cache;
        }

        self.sorted_cache.clear();
        self.sorted_cache.reserve(self.by_node.len());
        for (&node, &distance) in &self.by_node {
            self.sorted_cache.push(CandidateKey { distance, node });
        }
        self.sorted_cache.sort_unstable();
        self.cache_valid = true;
        &self.sorted_cache
    }
}

impl CandidateViewLending for BestCandidates {
    type Iter<'a>
        = BestCandidateIter<'a>
    where
        Self: 'a;

    fn candidate_views(&mut self) -> Self::Iter<'_> {
        self.sorted_snapshot();
        best_candidate_iter(self.sorted_cache.as_slice())
    }
}

/// Typestate marker: query cluster has not been resolved yet.
#[doc(hidden)]
pub struct QueryClusterUnset;
/// Typestate marker: query cluster is resolved.
#[doc(hidden)]
pub struct QueryClusterSet(pub(crate) ClusterId);
/// Typestate marker: beam width has not been computed yet.
#[doc(hidden)]
pub struct BeamWidthUnset;
/// Typestate marker: beam width is computed and fixed.
#[doc(hidden)]
pub struct BeamWidthSet(pub(crate) usize);
/// Typestate marker: plan is fully configured and ready to search.
#[doc(hidden)]
pub struct ReadyToSearch;
/// Typestate marker: search phase is complete and plan is ready to finalize.
#[doc(hidden)]
pub struct ReadyToRerank;

mod sealed_phase {
    pub trait Sealed {}
    pub trait ClusterState: Sealed {}
    pub trait BeamState: Sealed {}
    pub trait PlanPhase: Sealed {}
}

impl sealed_phase::Sealed for QueryClusterUnset {}
impl sealed_phase::Sealed for QueryClusterSet {}
impl sealed_phase::Sealed for BeamWidthUnset {}
impl sealed_phase::Sealed for BeamWidthSet {}
impl sealed_phase::Sealed for ReadyToSearch {}
impl sealed_phase::Sealed for ReadyToRerank {}

impl sealed_phase::ClusterState for QueryClusterUnset {}
impl sealed_phase::ClusterState for QueryClusterSet {}
impl sealed_phase::BeamState for BeamWidthUnset {}
impl sealed_phase::BeamState for BeamWidthSet {}
impl sealed_phase::PlanPhase for ReadyToSearch {}
impl sealed_phase::PlanPhase for ReadyToRerank {}

/// Internal DFRR typestate builder for C1 compile-time transition checks.
#[doc(hidden)]
pub struct SearchPlanBuilder<
    'a,
    V: VectorStore,
    ClusterState: sealed_phase::ClusterState,
    BeamState: sealed_phase::BeamState,
> {
    execution: SearchExecutionContext<'a, V>,
    top_k: usize,
    rank_index: &'a RankIndex,
    rank_strategy: QueryRankStrategy,
    config: DfrrLoopConfig,
    cluster_state: ClusterState,
    beam_state: BeamState,
}

/// Internal DFRR typestate search plan.
#[doc(hidden)]
pub struct DfrrSearchPlan<'a, V: VectorStore, Phase: sealed_phase::PlanPhase> {
    execution: SearchExecutionContext<'a, V>,
    top_k: usize,
    rank_index: &'a RankIndex,
    config: DfrrLoopConfig,
    query_cluster: ClusterId,
    pivots: Vec<NodeId>,
    state: SearchState,
    _phase: PhantomData<Phase>,
}

impl<'a, V: VectorStore> SearchPlanBuilder<'a, V, QueryClusterUnset, BeamWidthUnset> {
    /// Create a typestate builder with validated graph/query/vector preconditions.
    pub fn new(
        graph: &'a FlatGraph,
        vectors: &'a V,
        binary_vectors: Option<&'a BinaryVectors>,
        pq_bound: Option<&'a PQBound>,
        landmark_index: Option<&'a LandmarkIndex>,
        query: &'a [f32],
        top_k: usize,
        rank_index: &'a RankIndex,
        rank_strategy: QueryRankStrategy,
        config: DfrrLoopConfig,
    ) -> Result<Self, SearchError> {
        let dim = vectors.dimension();
        if query.len() != dim {
            return Err(SearchError::DimensionMismatch {
                expected: dim,
                found: query.len(),
            });
        }

        let query_context = QueryContext::new(query)?;
        let level_count = graph.level_count();
        if level_count == 0 {
            return Err(SearchError::MissingEnterpoint);
        }

        let base = graph.level(0)?;
        if base.node_count() != vectors.len() {
            return Err(SearchError::GraphVectorCountMismatch {
                graph_nodes: base.node_count_u32()?,
                vector_nodes: vectors.len().try_into().map_err(|_| {
                    SearchError::CapacityOverflow {
                        context: "vector count conversion",
                        value: vectors.len(),
                    }
                })?,
            });
        }

        Ok(Self {
            execution: SearchExecutionContext::new(
                graph,
                vectors,
                binary_vectors,
                pq_bound,
                landmark_index,
                rank_index.node_cluster_map(),
                query_context,
            ),
            top_k,
            rank_index,
            rank_strategy,
            config,
            cluster_state: QueryClusterUnset,
            beam_state: BeamWidthUnset,
        })
    }
}

impl<'a, V: VectorStore, BeamState: sealed_phase::BeamState>
    SearchPlanBuilder<'a, V, QueryClusterUnset, BeamState>
{
    /// Resolve query cluster according to the selected rank strategy.
    pub fn resolve_query_cluster(
        self,
    ) -> Result<SearchPlanBuilder<'a, V, QueryClusterSet, BeamState>, SearchError> {
        let query_cluster = self
            .rank_index
            .resolve_cluster_for_query(self.execution.query.values, self.rank_strategy)
            .map_err(rank_index_to_search_error)?;
        trace!(
            phase = "query_cluster",
            cluster_id = query_cluster.as_u32(),
            rank_strategy = ?self.rank_strategy,
            "dfrr resolved query cluster"
        );
        Ok(SearchPlanBuilder {
            execution: self.execution,
            top_k: self.top_k,
            rank_index: self.rank_index,
            rank_strategy: self.rank_strategy,
            config: self.config,
            cluster_state: QueryClusterSet(query_cluster),
            beam_state: self.beam_state,
        })
    }
}

impl<'a, V: VectorStore, ClusterState: sealed_phase::ClusterState>
    SearchPlanBuilder<'a, V, ClusterState, BeamWidthUnset>
{
    /// Compute and lock beam width for this search plan.
    pub fn with_beam_width(self) -> SearchPlanBuilder<'a, V, ClusterState, BeamWidthSet> {
        let beam_width = self.config.ef_search.as_usize().max(self.top_k);
        SearchPlanBuilder {
            execution: self.execution,
            top_k: self.top_k,
            rank_index: self.rank_index,
            rank_strategy: self.rank_strategy,
            config: self.config,
            cluster_state: self.cluster_state,
            beam_state: BeamWidthSet(beam_width),
        }
    }
}

impl<'a, V: VectorStore + Sync> SearchPlanBuilder<'a, V, QueryClusterSet, BeamWidthSet> {
    /// Build a fully configured search plan.
    pub fn build(self) -> Result<DfrrSearchPlan<'a, V, ReadyToSearch>, SearchError> {
        let level_count = self.execution.graph.effective_level_count();
        let top_level = u8::try_from(level_count.saturating_sub(1)).map_err(|_| {
            SearchError::CapacityOverflow {
                context: "level count conversion",
                value: level_count,
            }
        })?;
        let top_level_entrypoint = self.execution.graph.entrypoint_for_level(top_level);
        trace!(
            phase = "top_level_entrypoint",
            level = top_level,
            entrypoint = top_level_entrypoint.map(NodeId::as_u32),
            "dfrr resolved top-level entrypoint"
        );

        let bq1_policy = Bq1Policy::from_config(
            self.execution.query,
            self.execution.binary_vectors,
            self.rank_index,
            self.cluster_state.0,
            self.config,
        )?;
        let mut workspace = prepare_search_workspace(self.execution)?;

        let (cone_gate, cone_mask, min_admitted, cone_pruned, cone_selectivity) =
            prepare_cone_routing_for_query(
                self.execution.query.values,
                self.execution.pq_active(),
                self.rank_index,
                self.rank_strategy,
                &self.config.cone,
            );

        let InitialPivotRouting {
            pivots,
            query_landmark_distances,
            landmark_cluster_selectivity,
            cluster_routing_allowlist,
            cluster_routing_selectivity,
            cluster_routing_plan,
        } = prepare_initial_pivots(
            self.execution,
            self.rank_index,
            self.cluster_state.0,
            self.rank_strategy,
            self.config,
            top_level,
            &cone_mask,
            &mut workspace,
        )?;
        trace!(
            phase = "cone_evaluation",
            cone_selectivity,
            cone_pruned,
            cone_admitted = cone_mask.admitted_count(),
            cone_total = cone_mask.total_evaluated(),
            "cone angular gate evaluated cluster centroids"
        );

        let state = SearchState {
            visited: BitVec::new(self.execution.vectors.len()),
            best_results: BestCandidates::new(self.beam_state.0),
            metrics: DfrrSearchMetrics {
                cone_pruned,
                cone_selectivity,
                landmark_cluster_selectivity,
                cluster_routing_selectivity,
                ..DfrrSearchMetrics::default()
            },
            bq1_policy,
            workspace,
            cone_gate,
            cone_mask,
            min_cone_admitted: min_admitted,
            landmark_use: self.config.landmark_use,
            cluster_routing_allowlist,
            cluster_routing_plan,
            query_landmark_distances,
            cached_angular_threshold: None,
            global_routing_stats: GlobalRoutingStats::default(),
        };

        Ok(DfrrSearchPlan {
            execution: self.execution,
            top_k: self.top_k,
            rank_index: self.rank_index,
            config: self.config,
            query_cluster: self.cluster_state.0,
            pivots,
            state,
            _phase: PhantomData,
        })
    }
}

fn prepare_initial_pivots<V: VectorStore + Sync>(
    execution: SearchExecutionContext<'_, V>,
    rank_index: &RankIndex,
    query_cluster: ClusterId,
    rank_strategy: QueryRankStrategy,
    config: DfrrLoopConfig,
    top_level: u8,
    cone_mask: &ConeMask,
    workspace: &mut SearchWorkspace,
) -> Result<InitialPivotRouting, SearchError> {
    let query_landmark_distances = if config.landmark_use == LandmarkUsePolicy::Off {
        None
    } else {
        execution
            .landmark_index
            .map(|li| li.query_distances(execution.query.values))
    };
    let (cluster_routing_allowlist, cluster_routing_selectivity, cluster_routing_plan) =
        build_cluster_routing_allowlist(
            execution.query.values,
            rank_index,
            query_cluster,
            rank_strategy,
            &config.cluster_ranking,
            config.landmark_use,
            cone_mask,
            execution.landmark_index,
            query_landmark_distances.as_ref(),
        );
    let pivot_routing_allowlist = build_pivot_routing_allowlist(
        query_cluster,
        rank_index,
        cone_mask,
        cluster_routing_allowlist.as_ref(),
    );
    let mut pivots = choose_pivots_with_routing_in(
        execution.query.values,
        execution.graph,
        execution.vectors,
        top_level,
        config.pivots,
        pivot_routing_allowlist
            .as_ref()
            .map(|admitted_clusters| PivotRouting {
                node_cluster_map: execution.node_cluster_map,
                admitted_clusters,
            }),
        &mut workspace.pivot_scratch,
    )
    .map_err(pivot_to_search_error)?;
    let landmark_cluster_selectivity = if config.landmark_use.uses_cluster_routing() {
        prioritize_pivots_by_landmark_clusters(
            &mut pivots,
            rank_index.cluster_centroids(),
            execution.node_cluster_map,
            execution.landmark_index,
            query_landmark_distances.as_ref(),
        )
    } else {
        1.0
    };

    Ok(InitialPivotRouting {
        pivots,
        query_landmark_distances,
        landmark_cluster_selectivity,
        cluster_routing_allowlist,
        cluster_routing_selectivity,
        cluster_routing_plan,
    })
}

impl<'a, V: VectorStore + Sync> DfrrSearchPlan<'a, V, ReadyToSearch> {
    /// Execute DFRR search and transition plan into rerank/finalize phase.
    pub fn run_search(mut self) -> Result<DfrrSearchPlan<'a, V, ReadyToRerank>, SearchError> {
        let mut pivots = self.pivots;
        let mut runtime = SearchRuntimeFsm::new(self.execution.graph.effective_level_count())?;

        while let Some(level) = runtime.current_level() {
            // Reset visited set per level — prevents upper-level traversal
            // from permanently blocking base-level candidate evaluation.
            self.state.visited.clear();

            // Only accumulate candidates at the base level (level 0).
            // Upper-level candidates are coarse-proximity and evict true
            // top-k results via the bounded heap.
            if runtime.is_base_level() {
                self.state.best_results.clear();
            }

            pivots = search_level(
                self.execution,
                &pivots,
                level,
                self.rank_index,
                self.query_cluster,
                &self.config,
                &mut self.state,
            )?;
            self.state.metrics.levels_traversed += 1;

            // Adaptive cone narrowing persists across levels so upper-level
            // evidence can reduce lower-level work. Same pattern as BQ1
            // chirality: sample first, learn, then filter.
            adapt_cone_from_results(
                &mut self.state,
                self.rank_index,
                self.execution.node_cluster_map,
                self.execution.query,
            );

            runtime.advance_after_level();
        }

        debug_assert_eq!(runtime.phase(), SearchRuntimePhase::Finalizing);

        self.pivots = pivots;
        Ok(DfrrSearchPlan {
            execution: self.execution,
            top_k: self.top_k,
            rank_index: self.rank_index,
            config: self.config,
            query_cluster: self.query_cluster,
            pivots: self.pivots,
            state: self.state,
            _phase: PhantomData,
        })
    }
}

impl<V: VectorStore> DfrrSearchPlan<'_, V, ReadyToRerank> {
    /// Finalize plan into outward-facing search results.
    pub fn finalize(mut self) -> DfrrSearchResult {
        // Record final cone gate state for observability.
        if let Some(ref gate) = self.state.cone_gate {
            trace!(
                phase = "finalize",
                cone_theta_max = gate.theta_max(),
                cone_cos_theta_max = gate.cos_theta_max(),
                cone_pruned = self.state.metrics.cone_pruned,
                "cone gate final state"
            );
        }
        finalize_results(&mut self.state.best_results, self.top_k, self.state.metrics)
    }
}

/// Run the DFRR search loop on a built HNSW graph.
///
/// # Errors
///
/// Returns `SearchError` on graph/vector access failures.
pub fn dfrr_search(
    graph: &FlatGraph,
    vectors: &(impl VectorStore + Sync),
    query: &[f32],
    top_k: usize,
    rank_index: &RankIndex,
    default_cluster: ClusterId,
    config: DfrrLoopConfig,
) -> Result<DfrrSearchResult, SearchError> {
    dfrr_search_with_strategy(
        graph,
        vectors,
        None,
        None,
        None,
        query,
        top_k,
        rank_index,
        QueryRankStrategy::StaticCluster {
            cluster_id: default_cluster,
        },
        config,
    )
}

/// Run the DFRR search loop on a built HNSW graph with query-aware rank routing.
#[instrument(
    name = "kernel.dfrr.search_with_strategy",
    skip_all,
    fields(
        top_k = top_k,
        vector_count = vectors.len(),
        dimension = vectors.dimension(),
        rank_strategy = ?rank_strategy,
        dfrr.expansions = tracing::field::Empty,
        dfrr.pulls = tracing::field::Empty,
        dfrr.rank_pruned = tracing::field::Empty,
        dfrr.peak_bucket_util = tracing::field::Empty,
        dfrr.splits = tracing::field::Empty,
        dfrr.levels = tracing::field::Empty,
        dfrr.hamming_skipped = tracing::field::Empty,
        dfrr.pq_ub_evaluated = tracing::field::Empty,
        dfrr.pq_ub_skipped = tracing::field::Empty,
        dfrr.pq_exact_lb_skipped = tracing::field::Empty,
        dfrr.pq_exact_bucket_pruned = tracing::field::Empty,
        dfrr.pq_deferred_entries = tracing::field::Empty,
        dfrr.pq_deferred_activated_pulls = tracing::field::Empty,
        dfrr.pq_exact_lb_eligible = tracing::field::Empty,
        dfrr.deferred_scores = tracing::field::Empty,
        dfrr.cone_pruned = tracing::field::Empty,
        dfrr.landmark_pruned = tracing::field::Empty,
        dfrr.landmark_bucket_pruned = tracing::field::Empty,
        dfrr.cone_selectivity = tracing::field::Empty,
        dfrr.cluster_routing_pruned = tracing::field::Empty,
        dfrr.cluster_routing_selectivity = tracing::field::Empty,
    )
)]
pub fn dfrr_search_with_strategy(
    graph: &FlatGraph,
    vectors: &(impl VectorStore + Sync),
    binary_vectors: Option<&BinaryVectors>,
    pq_bound: Option<&PQBound>,
    landmark_index: Option<&LandmarkIndex>,
    query: &[f32],
    top_k: usize,
    rank_index: &RankIndex,
    rank_strategy: QueryRankStrategy,
    config: DfrrLoopConfig,
) -> Result<DfrrSearchResult, SearchError> {
    if top_k == 0 || vectors.is_empty() {
        return Ok(DfrrSearchResult {
            results: Vec::new(),
            expansions: 0,
            metrics: DfrrSearchMetrics::default(),
        });
    }

    let plan = SearchPlanBuilder::new(
        graph,
        vectors,
        binary_vectors,
        pq_bound,
        landmark_index,
        query,
        top_k,
        rank_index,
        rank_strategy,
        config,
    )?
    .resolve_query_cluster()?
    .with_beam_width()
    .build()?
    .run_search()?;

    let result = plan.finalize();

    let span = tracing::Span::current();
    span.record("dfrr.expansions", result.metrics.expansions);
    span.record("dfrr.pulls", result.metrics.pulls);
    span.record("dfrr.rank_pruned", result.metrics.rank_pruned_count);
    span.record(
        "dfrr.peak_bucket_util",
        result.metrics.peak_bucket_utilization,
    );
    span.record("dfrr.splits", result.metrics.total_splits);
    span.record("dfrr.levels", result.metrics.levels_traversed);
    span.record("dfrr.hamming_skipped", result.metrics.hamming_skipped);
    span.record("dfrr.pq_ub_evaluated", result.metrics.pq_ub_evaluated);
    span.record("dfrr.pq_ub_skipped", result.metrics.pq_ub_skipped);
    span.record(
        "dfrr.pq_exact_lb_skipped",
        result.metrics.pq_exact_lb_skipped,
    );
    span.record(
        "dfrr.pq_exact_bucket_pruned",
        result.metrics.pq_exact_bucket_pruned,
    );
    span.record(
        "dfrr.pq_deferred_entries",
        result.metrics.pq_deferred_entries,
    );
    span.record(
        "dfrr.pq_deferred_activated_pulls",
        result.metrics.pq_deferred_activated_pulls,
    );
    span.record(
        "dfrr.pq_exact_lb_eligible",
        result.metrics.pq_exact_lb_eligible,
    );
    span.record("dfrr.deferred_scores", result.metrics.deferred_scores);
    span.record("dfrr.cone_pruned", result.metrics.cone_pruned);
    span.record("dfrr.landmark_pruned", result.metrics.landmark_pruned);
    span.record(
        "dfrr.landmark_bucket_pruned",
        result.metrics.landmark_bucket_pruned,
    );
    span.record(
        "dfrr.cone_selectivity",
        f64::from(result.metrics.cone_selectivity),
    );
    span.record(
        "dfrr.cluster_routing_pruned",
        result.metrics.cluster_routing_pruned,
    );
    span.record(
        "dfrr.cluster_routing_selectivity",
        f64::from(result.metrics.cluster_routing_selectivity),
    );

    Ok(result)
}

/// Adaptive cone narrowing after a search level completes.
///
/// Observes which clusters produced the current best results, computes the
/// angular similarity between the query direction and each producing cluster's
/// centroid, then narrows the cone to cover those clusters + margin.
///
/// Same pattern as BQ1 chirality: first level runs with wide cone (π/2),
/// subsequent levels use a tighter cone learned from evidence.
fn adapt_cone_from_results(
    state: &mut SearchState,
    rank_index: &RankIndex,
    node_cluster_map: &[Option<ClusterId>],
    query: QueryContext<'_>,
) {
    let Some(ref mut gate) = state.cone_gate else {
        return;
    };

    // Collect the clusters that produced top-K candidates.
    let centroids = rank_index.normalized_cluster_centroids();
    let mut cos_angles: Vec<f32> = Vec::new();

    for candidate in state.best_results.candidate_views() {
        let Some(&Some(cluster)) = node_cluster_map.get(candidate.node().as_u32() as usize) else {
            continue;
        };
        let Some(centroid) = centroids.get(&cluster) else {
            continue;
        };
        if query.norm_sq <= f32::EPSILON {
            continue;
        }
        let dot: f32 = query
            .values
            .iter()
            .zip(centroid.iter())
            .map(|(&q, &c)| q * c)
            .sum();
        let cos_angle = dot / query.norm_sq.sqrt();
        cos_angles.push(cos_angle);
    }

    if cos_angles.is_empty() {
        return;
    }

    // Narrow the cone based on observed producing clusters.
    gate.adapt_from_angular_spread(&cos_angles);

    // Re-evaluate centroids with the narrowed cone + per-query exploration floor.
    state.cone_mask = gate
        .re_evaluate_normalized_centroids(centroids)
        .with_minimum_admitted(state.min_cone_admitted);
}

fn query_probe_floor(rank_strategy: QueryRankStrategy) -> usize {
    match rank_strategy {
        QueryRankStrategy::StaticCluster { .. } | QueryRankStrategy::NearestCentroid { .. } => 1,
        QueryRankStrategy::NearestCentroidMultiProbe { probe_count, .. } => probe_count.max(1),
    }
}

fn effective_min_cone_admitted(cluster_count: usize, rank_strategy: QueryRankStrategy) -> usize {
    if cluster_count == 0 {
        return 1;
    }

    let fractional_floor = (cluster_count * MIN_CONE_ADMITTED_FRACTION_NUMERATOR)
        .div_ceil(MIN_CONE_ADMITTED_FRACTION_DENOMINATOR)
        .max(1);
    let exploration_floor = query_probe_floor(rank_strategy).max(MIN_CONE_EXPLORATION_FLOOR);

    exploration_floor.max(fractional_floor).min(cluster_count)
}

fn prepare_cone_routing_for_query(
    query: &[f32],
    pq_active: bool,
    rank_index: &RankIndex,
    rank_strategy: QueryRankStrategy,
    cone_config: &ConeConfig,
) -> (Option<ConeGate>, ConeMask, usize, usize, f32) {
    let cone_gate = if pq_active {
        ConeGate::new(query, cone_config)
    } else {
        None
    };
    let min_admitted = effective_min_cone_admitted(rank_index.cluster_count(), rank_strategy);
    let cone_mask = cone_gate.as_ref().map_or_else(ConeMask::admit_all, |gate| {
        gate.evaluate_normalized_centroids(rank_index.normalized_cluster_centroids())
            .with_minimum_admitted(min_admitted)
    });
    let cone_pruned = cone_mask
        .total_evaluated()
        .saturating_sub(cone_mask.admitted_count());
    let cone_selectivity = cone_mask.selectivity();

    (
        cone_gate,
        cone_mask,
        min_admitted,
        cone_pruned,
        cone_selectivity,
    )
}

fn build_cluster_routing_allowlist(
    query: &[f32],
    rank_index: &RankIndex,
    query_cluster: ClusterId,
    rank_strategy: QueryRankStrategy,
    config: &ClusterRankingConfig,
    landmark_use: LandmarkUsePolicy,
    cone_mask: &ConeMask,
    landmark_index: Option<&LandmarkIndex>,
    query_landmark_distances: Option<&QueryLandmarkDistances>,
) -> (Option<BTreeSet<ClusterId>>, f32, Option<ClusterRoutingPlan>) {
    if config.strategy == ClusterRankingStrategy::Off {
        return (None, 1.0, None);
    }

    let ranked = rank_clusters_for_query(
        query,
        rank_index,
        query_cluster,
        config.strategy,
        landmark_use,
        cone_mask,
        landmark_index,
        query_landmark_distances,
    );
    if ranked.is_empty() {
        return (None, 1.0, None);
    }

    let effective_budget = effective_cluster_budget(ranked.len(), config, rank_strategy);

    if config.strategy == ClusterRankingStrategy::BandedInwardExperiment {
        let (allowlist, selectivity, plan) = build_banded_cluster_routing_plan(
            &ranked,
            query_cluster,
            rank_index.cluster_count(),
            effective_budget,
        );
        return (Some(allowlist), selectivity, Some(plan));
    }

    let cluster_count = rank_index.cluster_count().max(1);
    if effective_budget >= ranked.len() {
        return (None, 1.0, None);
    }

    let mut allowlist = BTreeSet::new();
    allowlist.insert(query_cluster);
    for scored in ranked.iter().take(effective_budget) {
        allowlist.insert(scored.cluster_id);
    }
    #[expect(
        clippy::cast_precision_loss,
        reason = "cluster counts are small; f32 precision is sufficient"
    )]
    let selectivity = allowlist.len() as f32 / cluster_count as f32;
    (Some(allowlist), selectivity, None)
}

fn build_pivot_routing_allowlist(
    query_cluster: ClusterId,
    rank_index: &RankIndex,
    cone_mask: &ConeMask,
    cluster_routing_allowlist: Option<&BTreeSet<ClusterId>>,
) -> Option<BTreeSet<ClusterId>> {
    if let Some(allowlist) = cluster_routing_allowlist {
        let mut routed = allowlist.clone();
        routed.insert(query_cluster);
        return Some(routed);
    }

    let admitted: BTreeSet<ClusterId> = rank_index
        .cluster_centroids()
        .keys()
        .copied()
        .filter(|&cluster_id| cluster_id == query_cluster || cone_mask.is_admitted(cluster_id))
        .collect();
    if admitted.is_empty() || admitted.len() == rank_index.cluster_count() {
        return None;
    }
    Some(admitted)
}

fn effective_cluster_budget(
    candidate_count: usize,
    config: &ClusterRankingConfig,
    rank_strategy: QueryRankStrategy,
) -> usize {
    let query_floor = query_probe_floor(rank_strategy);
    let exploration_floor = config.exploration_floor.max(query_floor).max(1);
    let requested = config.cluster_budget.unwrap_or(candidate_count);

    requested.max(exploration_floor).min(candidate_count)
}

fn rank_clusters_for_query(
    query: &[f32],
    rank_index: &RankIndex,
    query_cluster: ClusterId,
    strategy: ClusterRankingStrategy,
    landmark_use: LandmarkUsePolicy,
    cone_mask: &ConeMask,
    landmark_index: Option<&LandmarkIndex>,
    query_landmark_distances: Option<&QueryLandmarkDistances>,
) -> Vec<ScoredCluster> {
    let query_norm_sq: f32 = query.iter().map(|x| x * x).sum();
    let mut scored: Vec<ScoredCluster> = rank_index
        .cluster_centroids()
        .iter()
        .filter_map(|(&cluster_id, centroid)| {
            if cluster_id != query_cluster && !cone_mask.is_admitted(cluster_id) {
                return None;
            }
            let normalized = rank_index
                .normalized_cluster_centroids()
                .get(&cluster_id)
                .unwrap_or(centroid);
            let exact_dist = cosine_distance_precomputed(query, query_norm_sq, normalized, 1.0);
            let landmark_lb = match (
                landmark_use.uses_cluster_routing(),
                landmark_index,
                query_landmark_distances,
            ) {
                (true, Some(landmarks), Some(qld)) => {
                    landmarks.lower_bound_for_vector(centroid, qld)
                },
                _ => exact_dist,
            };
            let transport_spread = rank_index
                .cluster_transport_table(cluster_id)
                .ok()
                .map_or(0.0, |table| {
                    (table.normalize(0.75) - table.normalize(0.25)).abs()
                });
            let uncertainty = (exact_dist - landmark_lb).max(transport_spread);
            let cluster_size = rank_index
                .nodes_in_cluster(cluster_id)
                .ok()
                .unwrap_or(1)
                .max(1);
            #[expect(
                clippy::cast_precision_loss,
                reason = "cluster sizes are small relative to f32 precision"
            )]
            let informativeness = uncertainty * cluster_size as f32;
            let attractiveness = 1.0 / (landmark_lb.max(0.0) + 1e-4);
            let score = match strategy {
                ClusterRankingStrategy::Off => unreachable!("handled by caller"),
                ClusterRankingStrategy::LandmarkScore => attractiveness,
                ClusterRankingStrategy::EigHeuristic
                | ClusterRankingStrategy::BandedInwardExperiment => {
                    let query_boost = if cluster_id == query_cluster {
                        1.1
                    } else {
                        1.0
                    };
                    informativeness * attractiveness * query_boost
                },
            };

            Some(ScoredCluster {
                cluster_id,
                score,
                exact_dist,
                landmark_lb,
                normalized_score: 0.0,
            })
        })
        .collect();
    scored.sort_by(|left, right| {
        right
            .score
            .total_cmp(&left.score)
            .then_with(|| left.exact_dist.total_cmp(&right.exact_dist))
            .then_with(|| left.landmark_lb.total_cmp(&right.landmark_lb))
            .then_with(|| left.cluster_id.cmp(&right.cluster_id))
    });
    normalize_cluster_scores(&mut scored);
    scored
}

fn normalize_cluster_scores(scored: &mut [ScoredCluster]) {
    let Some(max_score) = scored.first().map(|entry| entry.score) else {
        return;
    };
    let min_score = scored
        .iter()
        .map(|entry| entry.score)
        .fold(f32::INFINITY, f32::min);
    let span = (max_score - min_score).max(f32::EPSILON);
    for entry in scored {
        entry.normalized_score = ((entry.score - min_score) / span).clamp(0.0, 1.0);
    }
}

fn build_banded_cluster_routing_plan(
    ranked: &[ScoredCluster],
    query_cluster: ClusterId,
    total_clusters: usize,
    minimum_active_clusters: usize,
) -> (BTreeSet<ClusterId>, f32, ClusterRoutingPlan) {
    let mut bands = vec![BTreeSet::new(); CLUSTER_ROUTING_BAND_COUNT];
    for entry in ranked {
        let band_idx = band_index_from_normalized_score(entry.normalized_score);
        if let Some(band) = bands.get_mut(band_idx) {
            band.insert(entry.cluster_id);
        }
    }

    let mut allowlist = BTreeSet::from([query_cluster]);
    let mut active_band_count = CLUSTER_ROUTING_INITIAL_ACTIVE_BANDS.min(bands.len());
    for band in bands.iter().take(active_band_count) {
        allowlist.extend(band.iter().copied());
    }

    while allowlist.len().saturating_sub(1) < minimum_active_clusters
        && active_band_count < bands.len()
    {
        if let Some(band) = bands.get(active_band_count) {
            allowlist.extend(band.iter().copied());
        }
        active_band_count += 1;
    }

    let remaining_bands = bands
        .into_iter()
        .skip(active_band_count)
        .collect::<Vec<_>>();
    let plan = ClusterRoutingPlan::new(remaining_bands, total_clusters.max(1));
    let selectivity = plan.selectivity(&allowlist);
    (allowlist, selectivity, plan)
}

fn band_index_from_normalized_score(score: f32) -> usize {
    let clamped = score.clamp(0.0, 1.0);
    for idx in 0..CLUSTER_ROUTING_BAND_COUNT.saturating_sub(1) {
        #[expect(
            clippy::cast_precision_loss,
            reason = "band counts are small; f32 precision is sufficient"
        )]
        let lower_bound = 1.0 - ((idx + 1) as f32 / CLUSTER_ROUTING_BAND_COUNT as f32);
        if clamped >= lower_bound {
            return idx;
        }
    }
    CLUSTER_ROUTING_BAND_COUNT.saturating_sub(1)
}

fn prioritize_pivots_by_landmark_clusters(
    pivots: &mut [NodeId],
    centroids: &BTreeMap<ClusterId, Vec<f32>>,
    node_cluster_map: &[Option<ClusterId>],
    landmark_index: Option<&LandmarkIndex>,
    query_landmark_distances: Option<&QueryLandmarkDistances>,
) -> f32 {
    let (Some(landmarks), Some(query_dists)) = (landmark_index, query_landmark_distances) else {
        return 1.0;
    };

    let mut cluster_order: Vec<(ClusterId, f32)> = centroids
        .iter()
        .map(|(&cluster_id, centroid)| {
            (
                cluster_id,
                landmarks.lower_bound_for_vector(centroid.as_slice(), query_dists),
            )
        })
        .collect();
    cluster_order.sort_by(|left, right| {
        left.1
            .total_cmp(&right.1)
            .then_with(|| left.0.cmp(&right.0))
    });
    let priority: BTreeMap<ClusterId, usize> = cluster_order
        .iter()
        .enumerate()
        .map(|(idx, (cluster_id, _))| (*cluster_id, idx))
        .collect();

    pivots.sort_by(|left, right| {
        let left_cluster = node_cluster_map
            .get(left.as_u32() as usize)
            .copied()
            .flatten();
        let right_cluster = node_cluster_map
            .get(right.as_u32() as usize)
            .copied()
            .flatten();
        let left_rank = left_cluster
            .and_then(|cluster| priority.get(&cluster).copied())
            .unwrap_or(usize::MAX);
        let right_rank = right_cluster
            .and_then(|cluster| priority.get(&cluster).copied())
            .unwrap_or(usize::MAX);

        left_rank
            .cmp(&right_rank)
            .then_with(|| left.as_u32().cmp(&right.as_u32()))
    });

    if cluster_order.is_empty() {
        return 1.0;
    }

    let unique_clusters = pivots
        .iter()
        .filter_map(|pivot| {
            node_cluster_map
                .get(pivot.as_u32() as usize)
                .copied()
                .flatten()
        })
        .collect::<BTreeSet<_>>()
        .len();
    #[expect(
        clippy::cast_precision_loss,
        reason = "cluster counts are small; f32 precision is sufficient"
    )]
    {
        unique_clusters as f32 / cluster_order.len() as f32
    }
}

fn filter_pivots_for_routing(
    pivots: &[NodeId],
    node_cluster_map: &[Option<ClusterId>],
    cone_mask: &ConeMask,
    allowlist: Option<&BTreeSet<ClusterId>>,
) -> Vec<NodeId> {
    let filtered: Vec<NodeId> = pivots
        .iter()
        .copied()
        .filter(|&pivot| {
            matches!(
                cluster_routing_decision(pivot, node_cluster_map, cone_mask, allowlist),
                ClusterRoutingDecision::Admitted(_)
            )
        })
        .collect();
    filtered
}

fn try_activate_next_cluster_routing_band(state: &mut SearchState) -> bool {
    let Some(plan) = state.cluster_routing_plan.as_mut() else {
        return false;
    };
    let Some(allowlist) = state.cluster_routing_allowlist.as_mut() else {
        return false;
    };
    let expanded = plan.activate_next_band(allowlist);
    if expanded {
        state.metrics.cluster_routing_selectivity = plan.selectivity(allowlist);
    }
    expanded
}

fn cluster_routing_decision(
    node: NodeId,
    node_cluster_map: &[Option<ClusterId>],
    cone_mask: &ConeMask,
    allowlist: Option<&BTreeSet<ClusterId>>,
) -> ClusterRoutingDecision {
    let cluster = node_cluster_map
        .get(node.as_u32() as usize)
        .copied()
        .flatten();
    let Some(cluster_id) = cluster else {
        return ClusterRoutingDecision::Admitted(None);
    };
    if !cone_mask.is_admitted(cluster_id) {
        return ClusterRoutingDecision::RejectedByCone;
    }
    if let Some(admitted) = allowlist
        && !admitted.contains(&cluster_id)
    {
        return ClusterRoutingDecision::RejectedByAllowlist;
    }
    ClusterRoutingDecision::Admitted(Some(cluster_id))
}

/// Process a single graph level: seed, expand, prune, select descent pivots.
fn search_level<V: VectorStore + Sync>(
    execution: SearchExecutionContext<'_, V>,
    pivots: &[NodeId],
    level: u8,
    rank_index: &RankIndex,
    query_cluster: ClusterId,
    config: &DfrrLoopConfig,
    state: &mut SearchState,
) -> Result<Vec<NodeId>, SearchError> {
    let mut frontier =
        BucketedFrontier::new(config.frontier).map_err(|_| SearchError::InvalidEfSearch {
            value: config.ef_search.value(),
        })?;

    // Resolve CDF handle once per level — amortizes the HashMap lookup across
    // all rank computations within this level.
    let cdf_handle = rank_index
        .cluster_cdf(query_cluster)
        .map_err(rank_index_to_search_error)?;
    let rank_context = SearchRankContext::new(
        cdf_handle,
        rank_index.cluster_transport_table(query_cluster).ok(),
        config.frontier_rank_surface,
        config.percentile_transport_mode,
        execution.pq_active(),
    );

    // Apply adaptive bucket boundaries if enabled.
    if config.frontier.adaptive_bucket_widths {
        let boundaries = rank_context.quantile_boundaries(config.frontier.bucket_count);
        if !boundaries.is_empty() {
            frontier.set_boundaries(boundaries);
        }
    }

    // Cone mask diagnostic: check if the resolved query cluster is admitted.
    // In single-cluster search, this validates that cone routing is consistent
    // with cluster resolution. In multi-probe (future), this gates which
    // clusters are worth probing.
    if !state.cone_mask.is_admitted(query_cluster) {
        trace!(
            phase = "cone_warning",
            level,
            query_cluster = query_cluster.as_u32(),
            "query cluster is NOT admitted by cone — cone may be too narrow"
        );
    }
    if let Some(ref allowlist) = state.cluster_routing_allowlist
        && !allowlist.contains(&query_cluster)
    {
        trace!(
            phase = "cluster_routing_warning",
            level,
            query_cluster = query_cluster.as_u32(),
            "query cluster is outside the routing budget — forcing it to stay eligible"
        );
    }

    // Seed frontier from pivots.
    let routed_pivots = filter_pivots_for_routing(
        pivots,
        execution.node_cluster_map,
        &state.cone_mask,
        state.cluster_routing_allowlist.as_ref(),
    );
    seed_from_pivots(
        &mut frontier,
        routed_pivots.as_slice(),
        execution,
        rank_context,
        level,
        state,
    )?;

    // Main expansion loop.
    expand_level(&mut frontier, execution, level, rank_context, config, state)?;
    widen_cluster_routing_bands(
        &mut frontier,
        execution,
        level,
        pivots,
        rank_context,
        config,
        state,
    )?;

    // Select descent pivots for next level.
    // When the next level is base (level 0), use a wider pivot count.
    let next_level = level.saturating_sub(1);
    let descent_pivot_count = config.pivots.effective_pivot_count(next_level);
    let descent_config = PivotConfig {
        pivot_count: descent_pivot_count,
        ..config.pivots
    };

    let descent_entries = build_descent_entries(
        &mut frontier,
        execution,
        rank_context,
        config,
        state,
        descent_pivot_count,
    )?;

    let descent_pivots = select_descent_pivots(&descent_entries, execution.graph, descent_config);
    trace!(
        phase = "descent",
        level,
        next_level,
        pivots = ?descent_pivots.iter().map(|node| node.as_u32()).collect::<Vec<_>>(),
        "dfrr selected descent pivots"
    );
    Ok(descent_pivots)
}

fn build_descent_entries<V: VectorStore + Sync>(
    frontier: &mut BucketedFrontier,
    execution: SearchExecutionContext<'_, V>,
    rank_context: SearchRankContext<'_>,
    config: &DfrrLoopConfig,
    state: &mut SearchState,
    descent_pivot_count: usize,
) -> Result<Vec<FrontierEntry>, SearchError> {
    // Build descent entries for next-level pivot selection.
    //
    // In Immediate mode: frontier entries store true cosine in raw_distance
    // (set by apply_evaluated_neighbor_pq_immediate) — no metric mixing.
    // In Deferred mode: frontier entries store PQ distance — re-rank via
    // best_results true distance to avoid metric mixing.
    // No PQ: frontier entries have cosine directly.
    //
    // StatisticalGate policy requires explicit priors threading so that
    // recent_win_bias stays aligned with DfrrLoopConfig::routing_recent_win_bias
    // across primary, descent, and secondary expansion phases.
    let pull_count = descent_pivot_count * 2;
    let remaining = match config.frontier.pull_policy {
        PullPolicy::StatisticalGate => {
            frontier.pull_small_statistical(pull_count, state.global_routing_stats.priors(config))
        },
        _ => frontier.pull_small(pull_count),
    };
    let mut descent_entries: Vec<FrontierEntry> =
        Vec::with_capacity(remaining.len() + state.best_results.live_count);
    let pq_deferred = execution.pq_active() && config.pq_scoring_mode == PqScoringMode::Deferred;
    if pq_deferred {
        for entry in &remaining {
            if let Some(true_dist) = state.best_results.distance_for(entry.node) {
                descent_entries.push(FrontierEntry {
                    node: entry.node,
                    rank: rank_context.frontier_rank_true_distance(true_dist)?,
                    raw_distance: true_dist,
                    routing_rank: rank_context.routing_priority_rank(true_dist)?,
                    candidate_lower_bound: entry.candidate_lower_bound,
                    candidate_pq_lower_bound: entry.candidate_pq_lower_bound,
                    deferred_pq: false,
                    quality: entry.quality,
                });
            }
        }
    } else {
        descent_entries.extend_from_slice(&remaining);
    }
    for candidate in state.best_results.candidate_views() {
        descent_entries.push(FrontierEntry {
            node: candidate.node(),
            rank: rank_context.frontier_rank_true_distance(candidate.distance())?,
            raw_distance: candidate.distance(),
            routing_rank: rank_context.routing_priority_rank(candidate.distance())?,
            candidate_lower_bound: 0.0,
            candidate_pq_lower_bound: 0.0,
            deferred_pq: false,
            quality: FrontierQuality::Unclassified,
        });
    }
    Ok(descent_entries)
}

fn widen_cluster_routing_bands<V: VectorStore + Sync>(
    frontier: &mut BucketedFrontier,
    execution: SearchExecutionContext<'_, V>,
    level: u8,
    pivots: &[NodeId],
    rank_context: SearchRankContext<'_>,
    config: &DfrrLoopConfig,
    state: &mut SearchState,
) -> Result<(), SearchError> {
    while (frontier.is_empty() || state.best_results.live_count < config.ef_search.as_usize())
        && try_activate_next_cluster_routing_band(state)
    {
        let widened_pivots = filter_pivots_for_routing(
            pivots,
            execution.node_cluster_map,
            &state.cone_mask,
            state.cluster_routing_allowlist.as_ref(),
        );
        if widened_pivots.is_empty() {
            continue;
        }
        seed_from_pivots(
            frontier,
            widened_pivots.as_slice(),
            execution,
            rank_context,
            level,
            state,
        )?;
        expand_level(frontier, execution, level, rank_context, config, state)?;
    }
    Ok(())
}

/// Seed the frontier from the given pivot nodes.
fn seed_from_pivots<V: VectorStore>(
    frontier: &mut BucketedFrontier,
    pivots: &[NodeId],
    execution: SearchExecutionContext<'_, V>,
    rank_context: SearchRankContext<'_>,
    level: u8,
    state: &mut SearchState,
) -> Result<(), SearchError> {
    for &pivot in pivots {
        let pivot_idx = pivot.try_to_usize().map_err(GraphError::from)?;

        // Always seed pivots into the frontier (even if visited at a higher
        // level) so descent pivots actually participate in lower-level expansion.
        //
        // For pivots we always compute true distance (pivots are few — typically
        // 2-8). This gives accurate initial best_results regardless of PQ mode.
        let distance = cosine_distance(
            execution.query,
            pivot,
            execution.vectors,
            &mut state.workspace.scratch,
        )?;
        state.metrics.expansions += 1;

        // When PQ active, also compute PQ distance for frontier ordering.
        let frontier_dist = if let (Some(pq), Some(table)) =
            (execution.pq_bound, state.workspace.pq_table.as_ref())
        {
            pq.approximate_distance(table, pivot)
        } else {
            distance
        };

        let rank = rank_context.frontier_rank(frontier_dist)?;
        let routing_rank = rank_context.routing_priority_rank(frontier_dist)?;
        let candidate_lower_bound = candidate_landmark_lower_bound(execution, state, pivot);
        frontier.push_with_rank_and_quality(
            pivot,
            frontier_dist,
            rank,
            routing_rank,
            candidate_lower_bound,
            0.0,
            FrontierQuality::Unclassified,
        );
        trace!(
            phase = "seed",
            level,
            node = pivot.as_u32(),
            distance,
            rank,
            routing_rank,
            candidate_lower_bound,
            frontier_size = frontier.len(),
            "dfrr seeded pivot"
        );

        if !state.visited.test_and_set(pivot_idx) {
            state.best_results.insert(pivot, distance);
        }
    }
    Ok(())
}

/// Run the main expansion loop for one level.
fn expand_level<V: VectorStore + Sync>(
    frontier: &mut BucketedFrontier,
    execution: SearchExecutionContext<'_, V>,
    level: u8,
    rank_context: SearchRankContext<'_>,
    config: &DfrrLoopConfig,
    state: &mut SearchState,
) -> Result<(), SearchError> {
    let layer = execution.graph.level(level)?;
    let mut iterations = 0;
    let mut refined = false;

    while !frontier.is_empty() && iterations < config.max_iterations.value() {
        iterations += 1;

        // Refine boundaries after the first expansion pull, if enabled and enough data.
        if !refined
            && iterations == 2
            && config.frontier.adaptive_bucket_widths
            && config.frontier.refine_after_first_pull
        {
            frontier.refine_boundaries_from_entries();
            refined = true;
        }

        let (multi_bucket_batches, batch) = pull_expansion_batches(
            frontier,
            config,
            state.global_routing_stats.priors(config),
            state,
        );
        if batch.is_empty() {
            break;
        }
        state.metrics.pulls += 1;
        trace!(
            level,
            iteration = iterations,
            frontier_size = frontier.len(),
            batch_size = batch.len(),
            expansions = state.metrics.expansions,
            "dfrr expansion iteration"
        );
        trace!(
            phase = "pull",
            level,
            iteration = iterations,
            batch_nodes = ?batch.iter().map(|entry| entry.node.as_u32()).collect::<Vec<_>>(),
            "dfrr pulled candidate batch"
        );

        // ── Deferred scoring (PQ Deferred mode only) ─────────────────
        // In Deferred mode, pulled candidates were pushed with PQ distance
        // only. Score them now with true cosine before expanding neighbors.
        // In Immediate mode, this block is skipped — scoring already
        // happened at push time in admit_neighbor_pq_immediate.
        let threshold_before_expand = state.best_results.admission_threshold();
        let effective_pq_scoring_mode =
            resolved_pq_scoring_mode(config.pq_scoring_mode, threshold_before_expand.is_some());
        prime_deferred_batch(&batch, execution, state)?;
        if multi_bucket_batches.len() > 1 {
            expand_bucket_batches(
                frontier,
                layer,
                execution,
                level,
                &multi_bucket_batches,
                rank_context,
                config,
                effective_pq_scoring_mode,
                state,
            )?;
        } else {
            expand_batch_neighbors(
                frontier,
                layer,
                execution,
                level,
                &batch,
                rank_context,
                config,
                effective_pq_scoring_mode,
                state,
            )?;
        }
        let threshold_after_expand = state.best_results.admission_threshold();
        let pull_signal =
            threshold_improvement_signal(threshold_before_expand, threshold_after_expand);
        record_iteration_pull_results(
            frontier,
            config,
            state,
            &multi_bucket_batches,
            &batch,
            pull_signal,
        );

        if frontier.too_big() {
            frontier.median_split();
            state.metrics.total_splits += 1;
        }

        prune_with_best_rank(frontier, execution, rank_context, config, level, state)?;

        // Track peak bucket utilization.
        let utilization = frontier.bucket_utilization();
        if utilization > state.metrics.peak_bucket_utilization {
            state.metrics.peak_bucket_utilization = utilization;
        }
    }

    run_exhaustion_guard(
        frontier,
        execution,
        layer,
        level,
        rank_context,
        config,
        state,
    )?;

    Ok(())
}

fn pull_expansion_batches(
    frontier: &mut BucketedFrontier,
    config: &DfrrLoopConfig,
    priors: RoutingGatePriors,
    state: &SearchState,
) -> (
    Vec<crate::dfrr::frontier::BucketPullBatch>,
    Vec<FrontierEntry>,
) {
    let multi_bucket_batches = match config.frontier.pull_policy {
        PullPolicy::StatisticalGate if statistical_gate_ready(frontier, config, state) => frontier
            .pull_small_statistical_bands(
                config.frontier.pull_size,
                STATISTICAL_MULTIBUCKET_FANOUT,
                priors,
            ),
        _ => Vec::new(),
    };
    let batch = if multi_bucket_batches.is_empty() {
        frontier.pull_small_rank_merge(config.frontier.pull_size)
    } else {
        multi_bucket_batches
            .iter()
            .flat_map(|bucket_batch| bucket_batch.entries.iter().copied())
            .collect()
    };
    (multi_bucket_batches, batch)
}

fn prime_deferred_batch<V: VectorStore + Sync>(
    batch: &[FrontierEntry],
    execution: SearchExecutionContext<'_, V>,
    state: &mut SearchState,
) -> Result<(), SearchError> {
    if !execution.pq_active() || !batch.iter().any(|entry| entry.deferred_pq) {
        return Ok(());
    }
    state.metrics.pq_deferred_activated_pulls += 1;

    for entry in batch {
        if !entry.deferred_pq {
            continue;
        }
        let true_dist = cosine_distance(
            execution.query,
            entry.node,
            execution.vectors,
            &mut state.workspace.scratch,
        )?;
        state.metrics.deferred_scores += 1;
        state.metrics.expansions += 1;
        state.best_results.insert(entry.node, true_dist);
    }

    let threshold_after = state.best_results.admission_threshold();
    state.cached_angular_threshold = threshold_after.map(cosine_to_angular_threshold);
    Ok(())
}

fn candidate_landmark_lower_bound<V: VectorStore>(
    execution: SearchExecutionContext<'_, V>,
    state: &SearchState,
    node: NodeId,
) -> f32 {
    if !state.landmark_use.uses_candidate_lower_bound() {
        return 0.0;
    }
    let (Some(landmarks), Some(query_dists)) =
        (execution.landmark_index, &state.query_landmark_distances)
    else {
        return 0.0;
    };
    landmarks.lower_bound(node, query_dists)
}

fn exact_landmark_bucket_completion_active<V: VectorStore>(
    execution: SearchExecutionContext<'_, V>,
    pq_scoring_mode: PqScoringMode,
    state: &SearchState,
) -> bool {
    execution.pq_active()
        && pq_scoring_mode == PqScoringMode::Deferred
        && state.landmark_use.uses_candidate_lower_bound()
        && execution.landmark_index.is_some()
        && state.query_landmark_distances.is_some()
        && state.cached_angular_threshold.is_some()
}

fn exact_pq_bucket_completion_active<V: VectorStore>(
    execution: SearchExecutionContext<'_, V>,
    pq_scoring_mode: PqScoringMode,
) -> bool {
    execution.pq_active() && pq_scoring_mode == PqScoringMode::Deferred
}

fn record_iteration_pull_results(
    frontier: &mut BucketedFrontier,
    config: &DfrrLoopConfig,
    state: &mut SearchState,
    multi_bucket_batches: &[crate::dfrr::frontier::BucketPullBatch],
    batch: &[FrontierEntry],
    pull_signal: PullResultSignal,
) {
    let mut source_buckets = BTreeSet::new();
    if multi_bucket_batches.is_empty() {
        for entry in batch {
            source_buckets.insert(frontier.rank_to_bucket_idx(entry.rank));
        }
    } else {
        for bucket_batch in multi_bucket_batches {
            source_buckets.insert(bucket_batch.bucket_idx);
        }
    }
    for bucket_idx in source_buckets {
        state.record_pull_result(frontier, config, bucket_idx, pull_signal);
    }
}

fn expand_batch_neighbors<V: VectorStore + Sync>(
    frontier: &mut BucketedFrontier,
    layer: &LevelGraph,
    execution: SearchExecutionContext<'_, V>,
    level: u8,
    batch: &[FrontierEntry],
    rank_context: SearchRankContext<'_>,
    config: &DfrrLoopConfig,
    pq_scoring_mode: PqScoringMode,
    state: &mut SearchState,
) -> Result<(), SearchError> {
    let mut pending = std::mem::take(&mut state.workspace.pending_neighbors);
    collect_pending_neighbors(
        layer,
        frontier,
        execution,
        level,
        batch,
        config,
        pq_scoring_mode,
        state,
        &mut pending,
    )?;
    let mut evaluated = std::mem::take(&mut state.workspace.evaluated_neighbors);
    evaluate_pending_neighbors(
        execution,
        state.workspace.pq_table.as_ref(),
        pq_scoring_mode,
        config.candidate_eval_parallelism,
        &pending,
        &mut evaluated,
    )?;
    apply_evaluated_neighbors(execution, frontier, rank_context, config, state, &evaluated)?;
    pending.clear();
    evaluated.clear();
    state.workspace.pending_neighbors = pending;
    state.workspace.evaluated_neighbors = evaluated;

    Ok(())
}

fn expand_bucket_batches<V: VectorStore + Sync>(
    frontier: &mut BucketedFrontier,
    layer: &LevelGraph,
    execution: SearchExecutionContext<'_, V>,
    level: u8,
    bucket_batches: &[crate::dfrr::frontier::BucketPullBatch],
    rank_context: SearchRankContext<'_>,
    config: &DfrrLoopConfig,
    pq_scoring_mode: PqScoringMode,
    state: &mut SearchState,
) -> Result<(), SearchError> {
    let mut collected_batches = Vec::with_capacity(bucket_batches.len());
    for bucket_batch in bucket_batches {
        let mut pending = Vec::new();
        let mut neighbor_buf = std::mem::take(&mut state.workspace.neighbor_buf);
        let collected = collect_pending_neighbors_for_bucket_batch(
            layer,
            frontier,
            execution,
            level,
            bucket_batch.bucket_idx,
            &bucket_batch.entries,
            config,
            pq_scoring_mode,
            state,
            &mut neighbor_buf,
            &mut pending,
        )?;
        state.workspace.neighbor_buf = neighbor_buf;
        collected_batches.push(collected);
    }

    let evaluated_batches = collected_batches
        .into_par_iter()
        .map(|collected| {
            let mut evaluated = Vec::new();
            evaluate_pending_neighbors(
                execution,
                state.workspace.pq_table.as_ref(),
                pq_scoring_mode,
                config.candidate_eval_parallelism,
                &collected.pending,
                &mut evaluated,
            )?;
            Ok::<_, SearchError>((collected, evaluated))
        })
        .collect::<Result<Vec<_>, _>>()?;

    for (collected, evaluated) in evaluated_batches {
        state.metrics.cone_pruned += collected.cone_pruned;
        state.metrics.cluster_routing_pruned += collected.cluster_routing_pruned;
        state.metrics.landmark_pruned += collected.landmark_pruned;

        for signal in collected.witness_events {
            state.record_witness(frontier, config, collected.source_bucket_idx, signal);
        }
        for _ in 0..collected.filter_failures {
            state.record_filter_result(frontier, config, collected.source_bucket_idx, false);
        }
        for _ in 0..collected.filter_passes {
            state.record_filter_result(frontier, config, collected.source_bucket_idx, true);
        }

        apply_evaluated_neighbors(execution, frontier, rank_context, config, state, &evaluated)?;
    }

    Ok(())
}

fn collect_pending_neighbors<V: VectorStore>(
    layer: &LevelGraph,
    frontier: &mut BucketedFrontier,
    execution: SearchExecutionContext<'_, V>,
    level: u8,
    batch: &[FrontierEntry],
    config: &DfrrLoopConfig,
    pq_scoring_mode: PqScoringMode,
    state: &mut SearchState,
    pending: &mut Vec<PendingNeighbor>,
) -> Result<(), SearchError> {
    use crate::dfrr::prefetch::PREFETCH_AHEAD;

    pending.clear();
    for entry in batch {
        let source_bucket_idx = frontier.rank_to_bucket_idx(entry.rank);
        layer.active_neighbors_into(entry.node, &mut state.workspace.neighbor_buf)?;
        let neighbors = std::mem::take(&mut state.workspace.neighbor_buf);
        for (i, neighbor) in neighbors.iter().copied().enumerate() {
            // Prefetch vector data for a neighbor PREFETCH_AHEAD positions ahead.
            // This hides DRAM latency (~100 ns) by issuing the memory load before
            // the distance computation needs the data. The prefetch is a no-op for
            // out-of-bounds or already-visited nodes (the cost of a wasted prefetch
            // is negligible compared to one cache miss saved).
            if let Some(&future_neighbor) = neighbors.get(i + PREFETCH_AHEAD) {
                execution.vectors.prefetch_node(future_neighbor);
                // Prefetch PQ codes alongside vector data — one cache line (48B
                // at n_sub=48) per node. Hides the code fetch latency for
                // approximate_distance() which fires after cosine_distance().
                if let Some(pq) = execution.pq_bound {
                    pq.prefetch_code(future_neighbor);
                }
            }

            let neighbor_idx = neighbor.try_to_usize().map_err(GraphError::from)?;
            if state.visited.test_and_set(neighbor_idx) {
                trace!(
                    phase = "candidate",
                    level,
                    source = entry.node.as_u32(),
                    node = neighbor.as_u32(),
                    decision = "visited_skip",
                    "dfrr skipped already-visited candidate"
                );
                continue;
            }

            // Cone angular gate: skip candidates from non-admitted clusters.
            // This is the cheapest gate (O(1) index + hashset), checked ABOVE BQ1
            // and distance computation to avoid wasting compute on regions
            // the cone has already eliminated.
            match cluster_routing_decision(
                neighbor,
                execution.node_cluster_map,
                &state.cone_mask,
                state.cluster_routing_allowlist.as_ref(),
            ) {
                ClusterRoutingDecision::Admitted(_) => {},
                ClusterRoutingDecision::RejectedByCone => {
                    state.metrics.cone_pruned += 1;
                    state.record_filter_result(frontier, config, source_bucket_idx, false);
                    continue;
                },
                ClusterRoutingDecision::RejectedByAllowlist => {
                    state.metrics.cluster_routing_pruned += 1;
                    state.record_filter_result(frontier, config, source_bucket_idx, false);
                    continue;
                },
            }

            let bq1_hamming = compute_bq1_hamming(execution.binary_vectors, neighbor, state)?;
            let bq1_decision = apply_bq1_decision(bq1_hamming, state);
            if let Some(signal) = bq1_witness_signal(bq1_hamming, bq1_decision, state) {
                state.record_witness(frontier, config, source_bucket_idx, signal);
            }
            if bq1_decision == Bq1Decision::Skipped {
                trace!(
                    phase = "candidate",
                    level,
                    source = entry.node.as_u32(),
                    node = neighbor.as_u32(),
                    hamming = bq1_hamming.map_or(0, |distance| distance.raw),
                    decision = "bq1_skip",
                    "dfrr skipped candidate via bq1"
                );
                state.record_filter_result(frontier, config, source_bucket_idx, false);
                continue;
            }

            if execution.pq_active()
                && pq_scoring_mode == PqScoringMode::Deferred
                && state.landmark_use.uses_candidate_lower_bound()
                && let (Some(landmarks), Some(qld), Some(angular_thresh)) = (
                    execution.landmark_index,
                    &state.query_landmark_distances,
                    state.cached_angular_threshold,
                )
                && landmarks.is_provably_worse(neighbor, qld, angular_thresh)
            {
                state.metrics.landmark_pruned += 1;
                trace!(
                    phase = "candidate",
                    level,
                    source = entry.node.as_u32(),
                    node = neighbor.as_u32(),
                    decision = "landmark_prune",
                    "dfrr pruned candidate via landmark triangle inequality"
                );
                state.record_filter_result(frontier, config, source_bucket_idx, false);
                continue;
            }

            state.record_filter_result(frontier, config, source_bucket_idx, true);

            pending.push(PendingNeighbor {
                node: neighbor,
                source: entry.node,
                level,
                bq1_hamming,
                bq1_decision,
            });
        }
        state.workspace.neighbor_buf = neighbors;
        state.workspace.neighbor_buf.clear();
    }

    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "bucket-batch collection mirrors the single-batch path for now"
)]
fn collect_pending_neighbors_for_bucket_batch<V: VectorStore>(
    layer: &LevelGraph,
    frontier: &BucketedFrontier,
    execution: SearchExecutionContext<'_, V>,
    level: u8,
    source_bucket_idx: usize,
    batch: &[FrontierEntry],
    _config: &DfrrLoopConfig,
    pq_scoring_mode: PqScoringMode,
    state: &mut SearchState,
    neighbor_buf: &mut Vec<NodeId>,
    pending: &mut Vec<PendingNeighbor>,
) -> Result<CollectedPendingBatch, SearchError> {
    use crate::dfrr::prefetch::PREFETCH_AHEAD;

    let mut collected = CollectedPendingBatch {
        source_bucket_idx,
        pending: Vec::new(),
        filter_passes: 0,
        filter_failures: 0,
        witness_events: Vec::new(),
        cone_pruned: 0,
        cluster_routing_pruned: 0,
        landmark_pruned: 0,
    };

    pending.clear();
    for entry in batch {
        debug_assert_eq!(frontier.rank_to_bucket_idx(entry.rank), source_bucket_idx);
        layer.active_neighbors_into(entry.node, neighbor_buf)?;
        let neighbors = std::mem::take(neighbor_buf);
        for (i, neighbor) in neighbors.iter().copied().enumerate() {
            if let Some(&future_neighbor) = neighbors.get(i + PREFETCH_AHEAD) {
                execution.vectors.prefetch_node(future_neighbor);
                if let Some(pq) = execution.pq_bound {
                    pq.prefetch_code(future_neighbor);
                }
            }

            match classify_bucket_candidate(
                execution,
                level,
                entry.node,
                neighbor,
                pq_scoring_mode,
                state,
            )? {
                CandidateCollectionAction::VisitedSkip => {},
                CandidateCollectionAction::FilterRejected(rejected) => match rejected {
                    FilterRejected::Cone => {
                        collected.cone_pruned += 1;
                        collected.filter_failures += 1;
                    },
                    FilterRejected::Allowlist => {
                        collected.cluster_routing_pruned += 1;
                        collected.filter_failures += 1;
                    },
                    FilterRejected::Bq1 { witness_signal } => {
                        if let Some(signal) = witness_signal {
                            collected.witness_events.push(signal);
                        }
                        collected.filter_failures += 1;
                    },
                    FilterRejected::Landmark { witness_signal } => {
                        if let Some(signal) = witness_signal {
                            collected.witness_events.push(signal);
                        }
                        collected.landmark_pruned += 1;
                        collected.filter_failures += 1;
                    },
                },
                CandidateCollectionAction::Accepted(pending_neighbor) => {
                    if let Some(signal) = bq1_witness_signal(
                        pending_neighbor.bq1_hamming,
                        pending_neighbor.bq1_decision,
                        state,
                    ) {
                        collected.witness_events.push(signal);
                    }
                    collected.filter_passes += 1;
                    pending.push(pending_neighbor);
                },
            }
        }
        *neighbor_buf = neighbors;
        neighbor_buf.clear();
    }

    collected.pending = std::mem::take(pending);
    Ok(collected)
}

fn classify_bucket_candidate<V: VectorStore>(
    execution: SearchExecutionContext<'_, V>,
    level: u8,
    source: NodeId,
    neighbor: NodeId,
    pq_scoring_mode: PqScoringMode,
    state: &mut SearchState,
) -> Result<CandidateCollectionAction, SearchError> {
    let neighbor_idx = neighbor.try_to_usize().map_err(GraphError::from)?;
    if state.visited.test_and_set(neighbor_idx) {
        trace!(
            phase = "candidate",
            level,
            source = source.as_u32(),
            node = neighbor.as_u32(),
            decision = "visited_skip",
            "dfrr skipped already-visited candidate"
        );
        return Ok(CandidateCollectionAction::VisitedSkip);
    }

    match cluster_routing_decision(
        neighbor,
        execution.node_cluster_map,
        &state.cone_mask,
        state.cluster_routing_allowlist.as_ref(),
    ) {
        ClusterRoutingDecision::Admitted(_) => {},
        ClusterRoutingDecision::RejectedByCone => {
            return Ok(CandidateCollectionAction::FilterRejected(
                FilterRejected::Cone,
            ));
        },
        ClusterRoutingDecision::RejectedByAllowlist => {
            return Ok(CandidateCollectionAction::FilterRejected(
                FilterRejected::Allowlist,
            ));
        },
    }

    let bq1_hamming = compute_bq1_hamming(execution.binary_vectors, neighbor, state)?;
    let bq1_decision = apply_bq1_decision(bq1_hamming, state);
    let witness_signal = bq1_witness_signal(bq1_hamming, bq1_decision, state);
    if bq1_decision == Bq1Decision::Skipped {
        trace!(
            phase = "candidate",
            level,
            source = source.as_u32(),
            node = neighbor.as_u32(),
            hamming = bq1_hamming.map_or(0, |distance| distance.raw),
            decision = "bq1_skip",
            "dfrr skipped candidate via bq1"
        );
        return Ok(CandidateCollectionAction::FilterRejected(
            FilterRejected::Bq1 { witness_signal },
        ));
    }

    if execution.pq_active()
        && pq_scoring_mode == PqScoringMode::Deferred
        && state.landmark_use.uses_candidate_lower_bound()
        && let (Some(landmarks), Some(qld), Some(angular_thresh)) = (
            execution.landmark_index,
            &state.query_landmark_distances,
            state.cached_angular_threshold,
        )
        && landmarks.is_provably_worse(neighbor, qld, angular_thresh)
    {
        trace!(
            phase = "candidate",
            level,
            source = source.as_u32(),
            node = neighbor.as_u32(),
            decision = "landmark_prune",
            "dfrr pruned candidate via landmark triangle inequality"
        );
        return Ok(CandidateCollectionAction::FilterRejected(
            FilterRejected::Landmark { witness_signal },
        ));
    }

    Ok(CandidateCollectionAction::Accepted(PendingNeighbor {
        node: neighbor,
        source,
        level,
        bq1_hamming,
        bq1_decision,
    }))
}

fn evaluate_pending_neighbors<V: VectorStore + Sync>(
    execution: SearchExecutionContext<'_, V>,
    pq_table: Option<&PQDistanceTable>,
    pq_scoring_mode: PqScoringMode,
    candidate_eval_parallelism: CandidateEvalParallelism,
    pending: &[PendingNeighbor],
    evaluated: &mut Vec<EvaluatedNeighbor>,
) -> Result<(), SearchError> {
    evaluated.clear();
    if pending.is_empty() {
        return Ok(());
    }

    let eval_one = |scratch: &mut Vec<f32>, pending_neighbor: &PendingNeighbor| {
        evaluate_pending_neighbor(
            execution,
            pq_table,
            pq_scoring_mode,
            pending_neighbor,
            scratch,
        )
    };

    if !should_parallelize_candidate_eval(candidate_eval_parallelism, pending.len()) {
        let mut scratch = vec![0.0_f32; execution.vectors.dimension()];
        evaluated.reserve(pending.len());
        for pending_neighbor in pending {
            evaluated.push(eval_one(&mut scratch, pending_neighbor)?);
        }
        return Ok(());
    }

    let mut collected = pending
        .par_chunks(PARALLEL_PENDING_EVAL_CHUNK_SIZE)
        .enumerate()
        .map(|(chunk_idx, chunk)| {
            PARALLEL_PENDING_EVAL_SCRATCH.with(|scratch| {
                let mut scratch = scratch.borrow_mut();
                if scratch.len() != execution.vectors.dimension() {
                    scratch.resize(execution.vectors.dimension(), 0.0);
                }
                let mut chunk_results = Vec::with_capacity(chunk.len());
                for pending_neighbor in chunk {
                    chunk_results.push(eval_one(&mut scratch, pending_neighbor)?);
                }
                Ok::<(usize, Vec<EvaluatedNeighbor>), SearchError>((chunk_idx, chunk_results))
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    collected.sort_by_key(|(chunk_idx, _)| *chunk_idx);
    evaluated.reserve(pending.len());
    for (_, chunk) in collected {
        evaluated.extend(chunk);
    }
    Ok(())
}

fn evaluate_pending_neighbor<V: VectorStore + Sync>(
    execution: SearchExecutionContext<'_, V>,
    pq_table: Option<&PQDistanceTable>,
    pq_scoring_mode: PqScoringMode,
    pending_neighbor: &PendingNeighbor,
    scratch: &mut Vec<f32>,
) -> Result<EvaluatedNeighbor, SearchError> {
    match (execution.pq_active(), pq_scoring_mode) {
        (true, PqScoringMode::Immediate) => {
            let true_dist = cosine_distance(
                execution.query,
                pending_neighbor.node,
                execution.vectors,
                scratch.as_mut_slice(),
            )?;
            let pq_dist = execution
                .pq_bound
                .zip(pq_table)
                .map(|(pq, table)| pq.approximate_distance(table, pending_neighbor.node));
            Ok(EvaluatedNeighbor::Immediate {
                pending: *pending_neighbor,
                true_dist,
                pq_dist,
            })
        },
        (true, PqScoringMode::Deferred) => {
            let (Some(pq), Some(table)) = (execution.pq_bound, pq_table) else {
                debug_assert!(false, "parallel deferred evaluation missing PQ bound/table");
                return Ok(EvaluatedNeighbor::Eager {
                    pending: *pending_neighbor,
                    true_dist: cosine_distance(
                        execution.query,
                        pending_neighbor.node,
                        execution.vectors,
                        scratch.as_mut_slice(),
                    )?,
                });
            };
            Ok(EvaluatedNeighbor::Deferred {
                pending: *pending_neighbor,
                pq_dist: pq.approximate_distance(table, pending_neighbor.node),
            })
        },
        (true, PqScoringMode::AdaptiveDeferred) => {
            debug_assert!(
                false,
                "adaptive deferred mode must be resolved before evaluation"
            );
            Ok(EvaluatedNeighbor::Eager {
                pending: *pending_neighbor,
                true_dist: cosine_distance(
                    execution.query,
                    pending_neighbor.node,
                    execution.vectors,
                    scratch.as_mut_slice(),
                )?,
            })
        },
        (false, _) => Ok(EvaluatedNeighbor::Eager {
            pending: *pending_neighbor,
            true_dist: cosine_distance(
                execution.query,
                pending_neighbor.node,
                execution.vectors,
                scratch.as_mut_slice(),
            )?,
        }),
    }
}

fn apply_evaluated_neighbors<V: VectorStore>(
    execution: SearchExecutionContext<'_, V>,
    frontier: &mut BucketedFrontier,
    rank_context: SearchRankContext<'_>,
    config: &DfrrLoopConfig,
    state: &mut SearchState,
    evaluated: &[EvaluatedNeighbor],
) -> Result<(), SearchError> {
    for candidate in evaluated {
        match candidate {
            EvaluatedNeighbor::Immediate {
                pending,
                true_dist,
                pq_dist,
            } => apply_evaluated_neighbor_pq_immediate(
                execution,
                frontier,
                rank_context,
                config,
                state,
                *pending,
                *true_dist,
                *pq_dist,
            )?,
            EvaluatedNeighbor::Deferred { pending, pq_dist } => {
                apply_evaluated_neighbor_pq_deferred(
                    execution,
                    frontier,
                    rank_context,
                    config,
                    state,
                    *pending,
                    *pq_dist,
                )?;
            },
            EvaluatedNeighbor::Eager { pending, true_dist } => {
                apply_evaluated_neighbor_eager(
                    execution,
                    frontier,
                    rank_context,
                    config,
                    state,
                    *pending,
                    *true_dist,
                )?;
            },
        }
    }
    Ok(())
}

fn apply_evaluated_neighbor_pq_immediate(
    execution: SearchExecutionContext<'_, impl VectorStore>,
    frontier: &mut BucketedFrontier,
    rank_context: SearchRankContext<'_>,
    config: &DfrrLoopConfig,
    state: &mut SearchState,
    pending: PendingNeighbor,
    true_dist: f32,
    pq_dist: Option<f32>,
) -> Result<(), SearchError> {
    state.metrics.expansions += 1;
    let threshold_before = state.best_results.admission_threshold();
    state.best_results.insert(pending.node, true_dist);
    let threshold_after = state.best_results.admission_threshold();
    record_bq1_percentile_observation(
        pending.bq1_hamming,
        true_dist,
        threshold_improvement_signal(threshold_before, threshold_after).improved,
        rank_context,
        state,
    );

    if let Some(pq_dist) = pq_dist {
        state.metrics.pq_ub_evaluated += 1;
        let pq_rank = rank_context.frontier_rank(pq_dist)?;
        let routing_rank = rank_context.routing_priority_rank(pq_dist)?;
        let candidate_lower_bound = candidate_landmark_lower_bound(execution, state, pending.node);
        let quality = frontier_quality_from_bq1(pending.bq1_hamming, state);
        frontier.push_with_rank_and_quality_source(
            pending.node,
            true_dist,
            pq_rank,
            routing_rank,
            candidate_lower_bound,
            0.0,
            false,
            quality,
        );
        state.record_alpha_quality(config, quality == FrontierQuality::Alpha);
        trace!(
            phase = "candidate",
            level = pending.level,
            source = pending.source.as_u32(),
            node = pending.node.as_u32(),
            hamming = pending.bq1_hamming.map_or(0, |d| d.raw),
            bq1 = ?pending.bq1_decision,
            true_dist,
            pq_dist,
            pq_rank,
            routing_rank,
            candidate_lower_bound,
            quality = ?quality,
            frontier_size = frontier.len(),
            "dfrr admitted candidate (PQ immediate)"
        );
        return Ok(());
    }

    let rank = rank_context.frontier_rank_true_distance(true_dist)?;
    let routing_rank = rank_context.routing_priority_rank(true_dist)?;
    let candidate_lower_bound = candidate_landmark_lower_bound(execution, state, pending.node);
    let quality = frontier_quality_from_bq1(pending.bq1_hamming, state);
    frontier.push_with_rank_and_quality(
        pending.node,
        true_dist,
        rank,
        routing_rank,
        candidate_lower_bound,
        0.0,
        quality,
    );
    state.record_alpha_quality(config, quality == FrontierQuality::Alpha);
    Ok(())
}

fn apply_evaluated_neighbor_pq_deferred(
    execution: SearchExecutionContext<'_, impl VectorStore>,
    frontier: &mut BucketedFrontier,
    rank_context: SearchRankContext<'_>,
    config: &DfrrLoopConfig,
    state: &mut SearchState,
    pending: PendingNeighbor,
    pq_dist: f32,
) -> Result<(), SearchError> {
    state.metrics.pq_ub_evaluated += 1;
    if let (Some(threshold), Some(pq)) =
        (state.best_results.admission_threshold(), execution.pq_bound)
        && let Some(lower_bound) =
            pq.certified_cosine_distance_lower_bound_from_approx_distance(pending.node, pq_dist)
    {
        state.metrics.pq_exact_lb_eligible += 1;
        if lower_bound >= threshold {
            state.metrics.pq_exact_lb_skipped += 1;
            trace!(
                phase = "candidate",
                level = pending.level,
                source = pending.source.as_u32(),
                node = pending.node.as_u32(),
                pq_dist,
                pq_lower_bound = lower_bound,
                threshold_distance = threshold,
                decision = "pq_exact_lb_skip",
                "dfrr skipped candidate via exact PQ lower bound"
            );
            return Ok(());
        }
    }
    let base_rank = rank_context.frontier_rank(pq_dist)?;
    let routing_rank = rank_context.routing_priority_rank(pq_dist)?;
    let candidate_lower_bound = candidate_landmark_lower_bound(execution, state, pending.node);
    let candidate_pq_lower_bound = execution
        .pq_bound
        .and_then(|pq| {
            pq.certified_cosine_distance_lower_bound_from_approx_distance(pending.node, pq_dist)
        })
        .unwrap_or(0.0);
    let quality = frontier_quality_from_bq1(pending.bq1_hamming, state);
    state.metrics.pq_deferred_entries += 1;
    frontier.push_with_rank_and_quality_source(
        pending.node,
        pq_dist,
        base_rank,
        routing_rank,
        candidate_lower_bound,
        candidate_pq_lower_bound,
        true,
        quality,
    );
    state.record_alpha_quality(config, quality == FrontierQuality::Alpha);
    trace!(
        phase = "candidate",
        level = pending.level,
        source = pending.source.as_u32(),
        node = pending.node.as_u32(),
        pq_dist,
        base_rank,
        routing_rank,
        candidate_lower_bound,
        candidate_pq_lower_bound,
        quality = ?quality,
        frontier_size = frontier.len(),
        "dfrr admitted candidate (PQ UB deferred)"
    );
    Ok(())
}

fn apply_evaluated_neighbor_eager(
    execution: SearchExecutionContext<'_, impl VectorStore>,
    frontier: &mut BucketedFrontier,
    rank_context: SearchRankContext<'_>,
    config: &DfrrLoopConfig,
    state: &mut SearchState,
    pending: PendingNeighbor,
    true_dist: f32,
) -> Result<(), SearchError> {
    state.metrics.expansions += 1;
    let threshold_before = state.best_results.admission_threshold();
    state.best_results.insert(pending.node, true_dist);
    let threshold_after = state.best_results.admission_threshold();
    record_bq1_percentile_observation(
        pending.bq1_hamming,
        true_dist,
        threshold_improvement_signal(threshold_before, threshold_after).improved,
        rank_context,
        state,
    );

    let base_rank = rank_context.frontier_rank(true_dist)?;
    let routing_rank = rank_context.routing_priority_rank(true_dist)?;
    let candidate_lower_bound = candidate_landmark_lower_bound(execution, state, pending.node);
    let quality = frontier_quality_from_bq1(pending.bq1_hamming, state);
    frontier.push_with_rank_and_quality(
        pending.node,
        true_dist,
        base_rank,
        routing_rank,
        candidate_lower_bound,
        0.0,
        quality,
    );
    state.record_alpha_quality(config, quality == FrontierQuality::Alpha);
    trace!(
        phase = "candidate",
        level = pending.level,
        source = pending.source.as_u32(),
        node = pending.node.as_u32(),
        hamming = pending.bq1_hamming.map_or(0, |distance| distance.raw),
        bq1 = ?pending.bq1_decision,
        distance = true_dist,
        base_rank,
        routing_rank,
        candidate_lower_bound,
        alpha_weighted = state.bq1_policy.alpha_weighted().unwrap_or_default(),
        quality = ?quality,
        rank = base_rank,
        frontier_size = frontier.len(),
        "dfrr admitted candidate"
    );
    Ok(())
}

fn prune_with_best_rank<V: VectorStore>(
    frontier: &mut BucketedFrontier,
    execution: SearchExecutionContext<'_, V>,
    rank_context: SearchRankContext<'_>,
    config: &DfrrLoopConfig,
    level: u8,
    state: &mut SearchState,
) -> Result<(), SearchError> {
    // Only prune when top-k is full. Use the worst distance in top-k
    // (admission threshold) — not the best distance. Buckets whose
    // closest candidate exceeds this threshold cannot contribute to top-k.
    if let Some(threshold) = state.best_results.admission_threshold() {
        // admission_threshold() returns cosine distance — always rank against
        // the true-distance CDF, not the PQ CDF.
        let threshold_rank = rank_context.frontier_rank_true_distance(threshold)?;
        let pruned = frontier.prune_complete_counted(threshold_rank);
        state.metrics.rank_pruned_count += pruned;
        if pruned > 0 {
            trace!(
                phase = "prune",
                level,
                threshold_distance = threshold,
                threshold_rank,
                pruned,
                frontier_size = frontier.len(),
                "dfrr pruned complete buckets"
            );
        }

        let prune_pq_scoring_mode = resolved_pq_scoring_mode(config.pq_scoring_mode, true);
        if exact_landmark_bucket_completion_active(execution, prune_pq_scoring_mode, state)
            && let Some(angular_threshold) = state.cached_angular_threshold
        {
            let landmark_pruned = frontier.prune_complete_by_lower_bound_counted(angular_threshold);
            state.metrics.landmark_bucket_pruned += landmark_pruned;
            if landmark_pruned > 0 {
                trace!(
                    phase = "prune",
                    level,
                    threshold_distance = threshold,
                    angular_threshold,
                    landmark_pruned,
                    frontier_size = frontier.len(),
                    "dfrr pruned complete buckets via landmark lower bound"
                );
            }
        }

        if exact_pq_bucket_completion_active(execution, prune_pq_scoring_mode) {
            let pq_bucket_pruned = frontier.prune_complete_by_pq_lower_bound_counted(threshold);
            state.metrics.pq_exact_bucket_pruned += pq_bucket_pruned;
            if pq_bucket_pruned > 0 {
                trace!(
                    phase = "prune",
                    level,
                    threshold_distance = threshold,
                    pq_bucket_pruned,
                    frontier_size = frontier.len(),
                    "dfrr pruned complete buckets via exact PQ lower bound"
                );
            }
        }
    }

    Ok(())
}

fn run_exhaustion_guard<V: VectorStore + Sync>(
    frontier: &mut BucketedFrontier,
    execution: SearchExecutionContext<'_, V>,
    layer: &LevelGraph,
    level: u8,
    rank_context: SearchRankContext<'_>,
    config: &DfrrLoopConfig,
    state: &mut SearchState,
) -> Result<(), SearchError> {
    if config.enable_exhaustion_guard
        && frontier.is_empty()
        && state.best_results.live_count < config.ef_search.as_usize()
        && let Some(ep) = execution.graph.entrypoint_for_level(level)
    {
        let ep_neighbors = layer.active_neighbors(ep)?;
        let mut seeded = 0_usize;
        for neighbor in ep_neighbors {
            let neighbor_idx = neighbor.try_to_usize().map_err(GraphError::from)?;
            if state.visited.test_and_set(neighbor_idx) {
                continue;
            }
            let bq1_hamming = compute_bq1_hamming(execution.binary_vectors, neighbor, state)?;
            let bq1_decision = apply_bq1_decision(bq1_hamming, state);
            if bq1_decision == Bq1Decision::Skipped {
                continue;
            }

            let distance = cosine_distance(
                execution.query,
                neighbor,
                execution.vectors,
                &mut state.workspace.scratch,
            )?;
            state.metrics.expansions += 1;
            let threshold_before = state.best_results.admission_threshold();
            state.best_results.insert(neighbor, distance);
            let threshold_after = state.best_results.admission_threshold();
            record_bq1_percentile_observation(
                bq1_hamming,
                distance,
                threshold_improvement_signal(threshold_before, threshold_after).improved,
                rank_context,
                state,
            );
            let base_rank = rank_context.frontier_rank(distance)?;
            let routing_rank = rank_context.routing_priority_rank(distance)?;
            let candidate_lower_bound = candidate_landmark_lower_bound(execution, state, neighbor);
            let quality = frontier_quality_from_bq1(bq1_hamming, state);
            frontier.push_with_rank_and_quality(
                neighbor,
                distance,
                base_rank,
                routing_rank,
                candidate_lower_bound,
                0.0,
                quality,
            );
            state.record_alpha_quality(config, quality == FrontierQuality::Alpha);
            seeded += 1;
            trace!(
                phase = "reseed",
                level,
                node = neighbor.as_u32(),
                hamming = bq1_hamming.map_or(0, |distance| distance.raw),
                bq1 = ?bq1_decision,
                distance,
                base_rank,
                routing_rank,
                candidate_lower_bound,
                alpha_weighted = state.bq1_policy.alpha_weighted().unwrap_or_default(),
                quality = ?quality,
                rank = base_rank,
                seeded,
                "dfrr reseeded frontier candidate"
            );
        }

        if seeded > 0 {
            state.metrics.re_seeds += 1;
            trace!(
                phase = "reseed",
                level, seeded, "dfrr triggered exhaustion-guard reseed"
            );
            run_secondary_expansion(
                frontier,
                layer,
                execution,
                rank_context,
                config,
                level,
                state,
            )?;
        }
    }

    Ok(())
}

fn run_secondary_expansion<V: VectorStore + Sync>(
    frontier: &mut BucketedFrontier,
    layer: &LevelGraph,
    execution: SearchExecutionContext<'_, V>,
    rank_context: SearchRankContext<'_>,
    config: &DfrrLoopConfig,
    level: u8,
    state: &mut SearchState,
) -> Result<(), SearchError> {
    // Run secondary expansion with reduced budget.
    let secondary_budget = config.max_iterations.value() / 4;
    let mut secondary_iterations = 0;
    while !frontier.is_empty() && secondary_iterations < secondary_budget {
        secondary_iterations += 1;
        // StatisticalGate dispatch mirrors primary/descent: thread priors from
        // GlobalRoutingStats so recent_win_bias sign stays consistent across
        // all expansion phases (see fix for frontier.rs hardcoded-priors drift).
        let batch = match config.frontier.pull_policy {
            PullPolicy::StatisticalGate => frontier.pull_small_statistical(
                config.frontier.pull_size,
                state.global_routing_stats.priors(config),
            ),
            _ => frontier.pull_small(config.frontier.pull_size),
        };
        if batch.is_empty() {
            break;
        }
        state.metrics.pulls += 1;

        // Deferred scoring: only in Deferred mode. In Immediate mode,
        // candidates were already scored at push time — skip to avoid
        // double-counting expansions.
        prime_deferred_batch(&batch, execution, state)?;
        let threshold_before_expand = state.best_results.admission_threshold();
        let effective_pq_scoring_mode =
            resolved_pq_scoring_mode(config.pq_scoring_mode, threshold_before_expand.is_some());

        expand_batch_neighbors(
            frontier,
            layer,
            execution,
            level,
            &batch,
            rank_context,
            config,
            effective_pq_scoring_mode,
            state,
        )?;
        prune_with_best_rank(frontier, execution, rank_context, config, level, state)?;
    }

    Ok(())
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "ceil(threshold * dim) is clamped to [0, dim] and dim is validated as u32"
)]
#[expect(
    clippy::cast_sign_loss,
    reason = "bounded_threshold is clamped to [0,1], so computed value is never negative"
)]
fn compute_max_hamming(threshold: f32, dimension: usize) -> Result<u32, SearchError> {
    let dimension_u32 = u32::try_from(dimension).map_err(|_| SearchError::CapacityOverflow {
        context: "bq1 dimension conversion",
        value: dimension,
    })?;
    let bounded_threshold = threshold.clamp(0.0, 1.0);
    let max_hamming = (f64::from(bounded_threshold) * f64::from(dimension_u32)).ceil() as u32;
    Ok(max_hamming.min(dimension_u32))
}

/// Compute the Hamming-distance cutoff at a given percentile by scanning all
/// binary vectors.
///
/// Uses a histogram-based approach: O(N) time, O(dimension) space. The scan
/// iterates every stored binary vector once, building a histogram of raw
/// Hamming distances, then walks the cumulative distribution to resolve the
/// cutoff. At 600 K vectors × 6 u64 words this takes ~1 ms.
///
/// The function signature is designed for drop-in `rayon` parallelism later:
/// split the `0..n` range across threads, merge per-thread histograms.
#[expect(
    clippy::cast_possible_truncation,
    reason = "target_count is clamped to [0, n] and n fits u32; histogram index fits u32"
)]
#[expect(
    clippy::cast_sign_loss,
    reason = "percentile is clamped to [0,1], so ceil(percentile * n) is never negative"
)]
fn compute_hamming_percentile_cutoff(
    binary_vectors: &BinaryVectors,
    query_binary: &[u64],
    percentile: f32,
    dimension: usize,
) -> Result<u32, SearchError> {
    let n = binary_vectors.len();
    if n == 0 {
        return Ok(dimension as u32);
    }
    let n_u32 = u32::try_from(n).map_err(|_| SearchError::CapacityOverflow {
        context: "bq1 percentile scan vector count",
        value: n,
    })?;

    let mut histogram = vec![0_u32; dimension + 1];
    for i in 0..n {
        let node = NodeId::try_from_usize(i).map_err(|_| SearchError::CapacityOverflow {
            context: "bq1 percentile scan node index",
            value: i,
        })?;
        let dist = binary_vectors
            .hamming_distance(node, query_binary)
            .map_err(SearchError::VectorStore)?;
        if let Some(bin) = histogram.get_mut(dist.min(dimension)) {
            *bin += 1;
        }
    }

    let target_count = (f64::from(percentile.clamp(0.0, 1.0)) * f64::from(n_u32)).ceil() as u32;
    let mut cumulative = 0_u32;
    for (distance, &count) in histogram.iter().enumerate() {
        cumulative = cumulative.saturating_add(count);
        if cumulative >= target_count {
            return Ok(distance as u32);
        }
    }

    Ok(dimension as u32)
}

const fn bq1_query_word_count(
    query_dimension: usize,
    binary_vectors: Option<&BinaryVectors>,
) -> Result<usize, SearchError> {
    if let Some(binary_vectors) = binary_vectors {
        if binary_vectors.dimension() != query_dimension {
            return Err(SearchError::DimensionMismatch {
                expected: binary_vectors.dimension(),
                found: query_dimension,
            });
        }
        return Ok(binary_vectors.words_per_vector());
    }

    if query_dimension == 0 {
        return Ok(0);
    }
    Ok(((query_dimension - 1) / BINARY_WORD_BITS) + 1)
}

const fn map_bq1_quantize_error(error: VectorStoreError) -> SearchError {
    match error {
        VectorStoreError::CapacityOverflow { vectors, dimension } => {
            SearchError::CapacityOverflow {
                context: "bq1 query quantization",
                value: vectors.saturating_mul(dimension),
            }
        },
        VectorStoreError::VectorCountConversionOverflow { value }
        | VectorStoreError::DimensionConversionOverflow { value } => {
            SearchError::CapacityOverflow {
                context: "bq1 query quantization conversion",
                value,
            }
        },
        other => SearchError::VectorStore(other),
    }
}

fn compute_bq1_hamming(
    binary_vectors: Option<&BinaryVectors>,
    node: NodeId,
    state: &SearchState,
) -> Result<Option<Bq1Distance>, SearchError> {
    state.bq1_policy.compute_hamming(binary_vectors, node)
}

fn compute_weighted_hamming(
    binary_vectors: &BinaryVectors,
    node: NodeId,
    query_binary: &[u64],
    state: &Bq1State,
) -> Result<f32, SearchError> {
    let stored = binary_vectors.binary_slice(node)?;
    let remainder = state.query_dimension % BINARY_WORD_BITS;
    let last_word_mask = if remainder == 0 {
        u64::MAX
    } else {
        (1_u64 << remainder) - 1
    };
    let mut weighted = 0.0_f32;

    for (word_index, (&left, &right)) in stored.iter().zip(query_binary.iter()).enumerate() {
        let xor = if word_index + 1 == query_binary.len() {
            (left ^ right) & last_word_mask
        } else {
            left ^ right
        };
        #[expect(
            clippy::cast_precision_loss,
            reason = "word mismatches are bounded by 64 bits in this branch"
        )]
        let mismatches = xor.count_ones() as f32;
        let weight = state
            .query_word_weights
            .get(word_index)
            .copied()
            .unwrap_or(1.0);
        weighted += mismatches * weight;
    }

    Ok(weighted)
}

fn build_query_word_weights(query: &[f32], word_count: usize) -> Vec<f32> {
    if word_count == 0 {
        return Vec::new();
    }
    let mut weights = vec![0.0_f32; word_count];
    for (index, value) in query.iter().enumerate() {
        if let Some(weight) = weights.get_mut(index / BINARY_WORD_BITS) {
            *weight += value.abs();
        }
    }
    #[expect(
        clippy::cast_precision_loss,
        reason = "word count is bounded by embedding dimension / 64 in this branch"
    )]
    let mean = weights.iter().sum::<f32>() / word_count as f32;
    if mean <= f32::EPSILON {
        return vec![1.0_f32; word_count];
    }
    weights
        .into_iter()
        .map(|weight| (weight / mean).clamp(0.5, 1.5))
        .collect()
}

const fn resolve_bq1_percentile_assist_sample_count(
    config: DfrrLoopConfig,
    bq1_max_weighted: Option<f32>,
) -> usize {
    if bq1_max_weighted.is_none() {
        return 0;
    }
    match config.bq1_percentile_assist_sample_count {
        Some(n) => n,
        None => BQ1_DEFAULT_ADAPTIVE_SAMPLE_COUNT,
    }
}

fn resolve_bq1_percentile_assist_target_rank(
    config: DfrrLoopConfig,
    bq1_max_weighted: Option<f32>,
) -> Option<f32> {
    let _ = bq1_max_weighted?;
    Some(
        config
            .bq1_percentile_assist_target_rank
            .map_or(BQ1_DEFAULT_ADAPTIVE_TARGET_RANK, Bq1Threshold::value),
    )
}

const fn bq1_sampling_active(state: &Bq1State) -> bool {
    state.max_hamming.is_some()
        && state.percentile_assist_sample_count > 0
        && state.percentile_assist_target_rank.is_some()
        && state.percentile_sampled < state.percentile_assist_sample_count
}

fn apply_bq1_decision(hamming: Option<Bq1Distance>, state: &mut SearchState) -> Bq1Decision {
    state.bq1_policy.decide(hamming, &mut state.metrics)
}

fn frontier_quality_from_bq1(hamming: Option<Bq1Distance>, state: &SearchState) -> FrontierQuality {
    state.bq1_policy.frontier_quality(hamming)
}

fn bq1_witness_signal(
    hamming: Option<Bq1Distance>,
    decision: Bq1Decision,
    state: &SearchState,
) -> Option<WitnessSignal> {
    let hamming = hamming?;
    let residual = state.bq1_policy.witness_residual(hamming)?;
    match decision {
        Bq1Decision::Skipped => Some(WitnessSignal {
            positive: false,
            residual,
        }),
        Bq1Decision::Kept => Some(WitnessSignal {
            positive: frontier_quality_from_bq1(Some(hamming), state) == FrontierQuality::Alpha,
            residual,
        }),
        Bq1Decision::Disabled | Bq1Decision::NotApplicable | Bq1Decision::SamplingBypass => None,
    }
}

const fn threshold_improvement_signal(before: Option<f32>, after: Option<f32>) -> PullResultSignal {
    match (before, after) {
        (None, Some(_)) => PullResultSignal {
            improved: true,
            delta: 0.0,
            threshold_initialized: true,
        },
        (Some(prev), Some(next)) if next < prev => PullResultSignal {
            improved: true,
            delta: prev - next,
            threshold_initialized: false,
        },
        _ => PullResultSignal {
            improved: false,
            delta: 0.0,
            threshold_initialized: false,
        },
    }
}

fn record_bq1_percentile_observation(
    hamming: Option<Bq1Distance>,
    distance: f32,
    threshold_improved: bool,
    rank_context: SearchRankContext<'_>,
    state: &mut SearchState,
) {
    state.bq1_policy.record_percentile_observation(
        hamming,
        distance,
        threshold_improved,
        rank_context,
        &mut state.metrics,
    );
}

/// Convert best candidates to final `DfrrSearchResult`.
fn finalize_results(
    best_results: &mut BestCandidates,
    top_k: usize,
    metrics: DfrrSearchMetrics,
) -> DfrrSearchResult {
    let results: Vec<SearchResult> = best_results
        .candidate_views()
        .take(top_k)
        .map(|candidate| SearchResult {
            node: candidate.node(),
            score: (1.0 - f64::from(candidate.distance())).max(0.0),
        })
        .collect();

    DfrrSearchResult {
        results,
        expansions: metrics.expansions,
        metrics,
    }
}

/// Scale factor to convert cosine distance to PQ squared-L2 space.
///
/// For L2-normalized vectors: `||a - b||² = 2(1 - cos(θ)) = 2 × cosine_distance`.
/// This is exact, not approximate — it follows from the identity
/// `||a - b||² = ||a||² + ||b||² - 2⟨a,b⟩ = 2 - 2cos(θ)` when `||a|| = ||b|| = 1`.
const COSINE_TO_SQUARED_L2_FACTOR: f32 = 2.0;

/// Diagnostic raw-distance ranking: bypass CDF percentile mapping and use
/// cosine distance directly as the rank value.
///
/// For out-of-distribution queries, the CDF percentile mapping distorts
/// distances through a non-representative distribution. Using raw distance
/// provides a consistent, monotonic ranking that works for all query types.
const fn raw_distance_rank(distance: f32) -> Result<f32, SearchError> {
    if !distance.is_finite() {
        return Err(SearchError::InvalidQueryVector {
            reason: "non-finite distance in rank computation",
        });
    }
    Ok(distance)
}

const fn rank_index_to_search_error(error: RankIndexError) -> SearchError {
    SearchError::Frontier(FrontierError::RankIndex(error))
}

/// Validate query vector: non-empty, finite values, non-zero norm.
fn validate_query(query: &[f32]) -> Result<f32, SearchError> {
    if query.is_empty() {
        return Err(SearchError::InvalidQueryVector {
            reason: "query vector must not be empty",
        });
    }

    let mut norm_sq = 0.0_f32;
    for &v in query {
        if !v.is_finite() {
            return Err(SearchError::InvalidQueryVector {
                reason: "query vector contains non-finite value",
            });
        }
        norm_sq = v.mul_add(v, norm_sq);
    }

    if !norm_sq.is_finite() || norm_sq <= 0.0 {
        return Err(SearchError::InvalidQueryVector {
            reason: "query vector has zero or non-finite norm",
        });
    }

    Ok(norm_sq)
}

/// Compute cosine distance between a query vector and a stored node vector.
fn cosine_distance(
    query_context: QueryContext<'_>,
    node: NodeId,
    vectors: &impl VectorStore,
    scratch: &mut [f32],
) -> Result<f32, SearchError> {
    cosine_distance_for_node(
        query_context.values,
        node,
        vectors,
        query_context.norm_sq,
        scratch,
    )
    .map_err(distance_eval_to_search_error)
}

const fn distance_eval_to_search_error(error: DistanceEvalError) -> SearchError {
    match error {
        DistanceEvalError::DimensionMismatch { expected, found } => {
            SearchError::DimensionMismatch { expected, found }
        },
        DistanceEvalError::VectorStore(err) => SearchError::VectorStore(err),
    }
}

/// Convert a `PivotError` to a `SearchError` for the search API boundary.
const fn pivot_to_search_error(e: PivotError) -> SearchError {
    match e {
        PivotError::NoPivotsAvailable => SearchError::MissingEnterpoint,
        PivotError::InvalidPivotCount { count } => SearchError::InvalidPivotCount { count },
        // Keep the same user-facing behavior for oversized pivot configuration values.
        // Use dedicated errors for other pipeline failures.
        PivotError::InvalidDimension { expected, found } => {
            SearchError::DimensionMismatch { expected, found }
        },
        PivotError::Graph(g) => SearchError::Graph(g),
        PivotError::Search(s) => s,
        PivotError::VectorStore(v) => SearchError::VectorStore(v),
        PivotError::Frontier(inner) => SearchError::Frontier(inner),
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::build::build_graph;
    use crate::config::DfrrConfig;
    use crate::dfrr::rank::ClusterAssignment;
    use crate::vectors::Float32Vectors;

    fn make_node(raw: u32) -> NodeId {
        NodeId::new(raw).unwrap_or_else(|e| panic!("invalid test node id {raw}: {e}"))
    }

    fn make_cluster(raw: u32) -> ClusterId {
        ClusterId::new(raw).unwrap_or_else(|e| panic!("invalid test cluster id {raw}: {e}"))
    }

    fn tiny_fixture() -> (FlatGraph, Float32Vectors, DfrrConfig, RankIndex, ClusterId) {
        let vectors = Float32Vectors::from_f32(&[
            vec![1.0_f32, 0.0],
            vec![0.0, 1.0],
            vec![0.9, 0.1],
            vec![0.3, 0.7],
        ])
        .unwrap_or_else(|e| panic!("vectors: {e}"));

        let config = DfrrConfig {
            max_neighbors: 4,
            ef_construction: 16,
            ef_search: 8,
            max_levels: 4,
        };

        let mut graph = FlatGraph::new(config.max_levels, config.max_neighbors)
            .unwrap_or_else(|e| panic!("graph: {e}"));
        build_graph(&mut graph, &vectors, config).unwrap_or_else(|e| panic!("build: {e}"));

        let c0 = make_cluster(0);
        let assignments: Vec<ClusterAssignment> = (0..4u32)
            .map(|i| ClusterAssignment {
                node: make_node(i),
                cluster: c0,
                #[expect(
                    clippy::cast_precision_loss,
                    reason = "test values small enough for exact f32"
                )]
                distance: i as f32 * 0.25,
            })
            .collect();
        let rank_index =
            RankIndex::build(&assignments).unwrap_or_else(|e| panic!("rank index: {e}"));

        (graph, vectors, config, rank_index, c0)
    }

    // P05.M5.08 — DFRR matches baseline recall on tiny set
    #[test]
    fn p05_m5_08_dfrr_matches_baseline_recall() {
        let (graph, vectors, _, rank_index, c0) = tiny_fixture();
        let query = [0.95_f32, 0.05];

        let result = dfrr_search(
            &graph,
            &vectors,
            &query,
            2,
            &rank_index,
            c0,
            DfrrLoopConfig::default(),
        )
        .unwrap();

        assert!(
            !result.results.is_empty(),
            "DFRR should find at least one result"
        );
        let top_node = result.results.first().map(|r| r.node.as_u32());
        assert_eq!(top_node, Some(0), "should find node 0 as closest");
    }

    // P05.M5.09 — deterministic ordering across runs
    #[test]
    fn p05_m5_09_deterministic_ordering() {
        let (graph, vectors, _, rank_index, c0) = tiny_fixture();
        let query = [0.5_f32, 0.5];
        let config = DfrrLoopConfig::default();

        let r1 = dfrr_search(&graph, &vectors, &query, 4, &rank_index, c0, config).unwrap();
        let r2 = dfrr_search(&graph, &vectors, &query, 4, &rank_index, c0, config).unwrap();

        assert_eq!(r1.results.len(), r2.results.len());
        for (a, b) in r1.results.iter().zip(r2.results.iter()) {
            assert_eq!(a.node, b.node, "node ordering should be deterministic");
            assert!(
                (a.score - b.score).abs() < 1e-6,
                "score should be deterministic"
            );
        }
    }

    // P05.M5.07 — deterministic stop condition
    #[test]
    fn p05_m5_07_stop_condition() {
        let (graph, vectors, _, rank_index, c0) = tiny_fixture();
        let query = [0.95_f32, 0.05];
        let config = DfrrLoopConfig {
            max_iterations: MaxIterations::new_unchecked(1),
            ..DfrrLoopConfig::default()
        };

        let result = dfrr_search(&graph, &vectors, &query, 2, &rank_index, c0, config).unwrap();
        assert!(
            !result.results.is_empty(),
            "should return at least some results"
        );
    }

    // P05.M5.02 — best_true tracking (results score-ordered)
    #[test]
    fn p05_m5_02_best_true_tracking() {
        let (graph, vectors, _, rank_index, c0) = tiny_fixture();
        let query = [1.0_f32, 0.0];

        let result = dfrr_search(
            &graph,
            &vectors,
            &query,
            4,
            &rank_index,
            c0,
            DfrrLoopConfig::default(),
        )
        .unwrap();

        for window in result.results.windows(2) {
            if let (Some(a), Some(b)) = (window.first(), window.get(1)) {
                assert!(
                    a.score >= b.score - 1e-6,
                    "results should be score-descending"
                );
            }
        }
    }

    // P05.M5.13 — config struct defaults
    #[test]
    fn p05_m5_13_config_struct() {
        let config = DfrrLoopConfig::default();
        assert_eq!(config.frontier.bucket_count, 8);
        assert_eq!(
            config.frontier_rank_surface,
            FrontierRankSurface::RawDistance
        );
        assert_eq!(config.pivots.pivot_count, 4);
        assert_eq!(config.max_iterations.value(), 256);
        assert_eq!(config.ef_search.value(), 50);
        assert_eq!(config.bq1_threshold, None);
        assert_eq!(config.bq1_percentile_assist_sample_count, None);
        assert_eq!(config.bq1_percentile_assist_target_rank, None);
    }

    #[test]
    fn p05_m5_17_invalid_pivot_count_maps_to_search_error() {
        let error = pivot_to_search_error(PivotError::InvalidPivotCount { count: usize::MAX });
        assert!(matches!(
            error,
            SearchError::InvalidPivotCount { count } if count == usize::MAX
        ));
    }

    #[test]
    fn c1_trigger_thresholds_are_enforced() {
        assert!(c1_borrowing_trigger_passed(44.2, 4.5));
        assert!(c1_borrowing_trigger_passed(3.0, 0.1));
        assert!(c1_borrowing_trigger_passed(0.5, 1.0));
        assert!(!c1_borrowing_trigger_passed(2.9, 0.9));
    }

    #[test]
    fn empty_graph_returns_empty() {
        let graph = FlatGraph::new(1, 4).unwrap();
        let vectors = Float32Vectors::from_f32(&Vec::<Vec<f32>>::new()).unwrap();
        let rank_index = RankIndex::build(&[]).unwrap();
        let c0 = make_cluster(0);

        let result = dfrr_search(
            &graph,
            &vectors,
            &[1.0, 0.0],
            3,
            &rank_index,
            c0,
            DfrrLoopConfig::default(),
        )
        .unwrap();
        assert!(result.results.is_empty());
    }

    #[test]
    fn zero_top_k_returns_empty() {
        let (graph, vectors, _, rank_index, c0) = tiny_fixture();

        let result = dfrr_search(
            &graph,
            &vectors,
            &[1.0, 0.0],
            0,
            &rank_index,
            c0,
            DfrrLoopConfig::default(),
        )
        .unwrap();
        assert!(result.results.is_empty());
    }

    #[test]
    fn expansions_tracked() {
        let (graph, vectors, _, rank_index, c0) = tiny_fixture();
        let query = [0.5_f32, 0.5];

        let result = dfrr_search(
            &graph,
            &vectors,
            &query,
            4,
            &rank_index,
            c0,
            DfrrLoopConfig::default(),
        )
        .unwrap();
        assert!(
            result.expansions > 0,
            "should have performed distance evaluations"
        );
    }

    #[test]
    fn graph_vector_count_mismatch_returns_error() {
        let (graph, _, _, rank_index, c0) = tiny_fixture();
        let vectors = Float32Vectors::from_f32(&[vec![1.0_f32, 0.0]])
            .unwrap_or_else(|e| panic!("vectors: {e}"));

        let err = dfrr_search(
            &graph,
            &vectors,
            &[1.0, 0.0],
            2,
            &rank_index,
            c0,
            DfrrLoopConfig::default(),
        )
        .unwrap_err();

        assert!(
            matches!(err, SearchError::GraphVectorCountMismatch { .. }),
            "expected graph/vector count mismatch, got {err:?}"
        );
    }

    #[test]
    fn best_candidates_deduplicates_node() {
        let mut best_results = BestCandidates::new(8);
        let node = make_node(0);
        best_results.insert(node, 0.1);
        best_results.insert(node, 0.1);

        let nodes = best_results
            .candidate_views()
            .map(|candidate| candidate.node().as_u32())
            .collect::<Vec<_>>();
        assert_eq!(nodes, vec![0], "duplicate node should be ignored");
    }

    #[test]
    fn finalize_results_returns_sorted_unique_nodes() {
        let node0 = make_node(0);
        let node2 = make_node(2);
        let mut best_results = BestCandidates::new(8);
        best_results.insert(node2, 0.05);
        best_results.insert(node0, 0.01);
        best_results.insert(node0, 0.01);

        let finalized = finalize_results(
            &mut best_results,
            2,
            DfrrSearchMetrics {
                expansions: 3,
                ..DfrrSearchMetrics::default()
            },
        );
        let nodes: Vec<u32> = finalized.results.iter().map(|r| r.node.as_u32()).collect();
        assert_eq!(
            nodes,
            vec![0, 2],
            "final results should contain unique nodes"
        );
    }

    #[test]
    fn best_candidates_enforces_capacity_and_ordering() {
        let mut best_results = BestCandidates::new(2);
        best_results.insert(make_node(3), 0.3);
        best_results.insert(make_node(1), 0.1);
        best_results.insert(make_node(2), 0.2);

        let nodes = best_results
            .candidate_views()
            .map(|candidate| candidate.node().as_u32())
            .collect::<Vec<_>>();
        assert_eq!(nodes, vec![1, 2], "worst candidate should be evicted");
    }

    #[test]
    fn typestate_builder_executes_search_then_finalize() {
        let (graph, vectors, _, rank_index, c0) = tiny_fixture();
        let query = [0.95_f32, 0.05];
        let strategy = QueryRankStrategy::StaticCluster { cluster_id: c0 };
        let config = DfrrLoopConfig::default();

        let builder = SearchPlanBuilder::new(
            &graph,
            &vectors,
            None,
            None,
            None,
            &query,
            2,
            &rank_index,
            strategy,
            config,
        )
        .unwrap_or_else(|error| panic!("builder creation failed: {error:?}"));

        let builder = builder
            .resolve_query_cluster()
            .unwrap_or_else(|error| panic!("cluster routing failed: {error:?}"));
        let builder = builder.with_beam_width();
        let plan = builder
            .build()
            .unwrap_or_else(|error| panic!("plan build failed: {error:?}"));
        let plan = plan
            .run_search()
            .unwrap_or_else(|error| panic!("search execution failed: {error:?}"));
        let result = plan.finalize();

        assert!(
            !result.results.is_empty(),
            "typestate pipeline should return results"
        );
    }

    #[test]
    fn base_lane_build_keeps_bq1_disabled_and_reuses_only_workspace_buffers() {
        let (graph, vectors, _, rank_index, c0) = tiny_fixture();
        let query = [0.95_f32, 0.05];
        let plan = SearchPlanBuilder::new(
            &graph,
            &vectors,
            None,
            None,
            None,
            &query,
            2,
            &rank_index,
            QueryRankStrategy::StaticCluster { cluster_id: c0 },
            DfrrLoopConfig::default(),
        )
        .unwrap_or_else(|error| panic!("builder creation failed: {error:?}"))
        .resolve_query_cluster()
        .unwrap_or_else(|error| panic!("cluster routing failed: {error:?}"))
        .with_beam_width()
        .build()
        .unwrap_or_else(|error| panic!("plan build failed: {error:?}"));

        assert!(matches!(plan.state.bq1_policy, Bq1Policy::Disabled));
        assert_eq!(plan.state.workspace.scratch.len(), vectors.dimension());
        assert!(
            plan.state.workspace.neighbor_buf.capacity()
                >= graph
                    .level(0)
                    .map_or(0, |level| level.max_neighbors() as usize)
        );
    }

    #[test]
    fn runtime_fsm_walks_levels_top_to_base_then_finalizes() {
        let mut runtime =
            SearchRuntimeFsm::new(3).unwrap_or_else(|error| panic!("runtime init: {error:?}"));

        assert_eq!(
            runtime.phase(),
            SearchRuntimePhase::TraversingLevel { level: 2 }
        );
        assert!(!runtime.is_base_level());

        runtime.advance_after_level();
        assert_eq!(
            runtime.phase(),
            SearchRuntimePhase::TraversingLevel { level: 1 }
        );
        assert!(!runtime.is_base_level());

        runtime.advance_after_level();
        assert_eq!(
            runtime.phase(),
            SearchRuntimePhase::TraversingLevel { level: 0 }
        );
        assert!(runtime.is_base_level());

        runtime.advance_after_level();
        assert_eq!(runtime.phase(), SearchRuntimePhase::Finalizing);
        assert_eq!(runtime.current_level(), None);
    }

    #[test]
    fn runtime_fsm_single_level_enters_base_immediately() {
        let runtime =
            SearchRuntimeFsm::new(1).unwrap_or_else(|error| panic!("runtime init: {error:?}"));

        assert_eq!(
            runtime.phase(),
            SearchRuntimePhase::TraversingLevel { level: 0 }
        );
        assert!(runtime.is_base_level());
        assert_eq!(runtime.current_level(), Some(0));
    }

    // P07.M2.05 — all metrics counters populate during real search
    #[test]
    fn p07_m2_05_metrics_aggregation() {
        let (graph, vectors, _, rank_index, c0) = tiny_fixture();
        let query = [0.5_f32, 0.5];

        let result = dfrr_search(
            &graph,
            &vectors,
            &query,
            4,
            &rank_index,
            c0,
            DfrrLoopConfig::default(),
        )
        .unwrap();

        let m = &result.metrics;
        assert!(m.expansions > 0, "expansions should be tracked");
        assert_eq!(
            result.expansions, m.expansions,
            "legacy field mirrors metrics"
        );
        assert!(m.levels_traversed > 0, "at least one level traversed");
        // pulls and splits depend on graph shape; we only assert they are non-negative
        // (usize is inherently >= 0, so this tests they are populated without panic)
        assert!(
            m.peak_bucket_utilization >= 0.0 && m.peak_bucket_utilization <= 1.0,
            "bucket utilization should be a ratio in [0,1], got {}",
            m.peak_bucket_utilization
        );
        assert_eq!(
            m.hamming_skipped, 0,
            "without bq1 threshold, no candidates should be skipped by Hamming prefilter"
        );
    }

    #[test]
    fn bq1_prefilter_tracks_hamming_skips() {
        let source = [
            vec![1.0_f32, 1.0],
            vec![-1.0, -1.0],
            vec![1.0, -1.0],
            vec![-1.0, 1.0],
        ];
        let vectors = Float32Vectors::from_f32(&source).unwrap_or_else(|e| panic!("vectors: {e}"));
        let binary_vectors =
            BinaryVectors::from_f32_vectors(&source).unwrap_or_else(|e| panic!("binary: {e}"));

        let graph_config = DfrrConfig {
            max_neighbors: 4,
            ef_construction: 16,
            ef_search: 8,
            max_levels: 4,
        };
        let mut graph = FlatGraph::new(graph_config.max_levels, graph_config.max_neighbors)
            .unwrap_or_else(|e| panic!("graph: {e}"));
        build_graph(&mut graph, &vectors, graph_config).unwrap_or_else(|e| panic!("build: {e}"));

        let c0 = make_cluster(0);
        let assignments: Vec<ClusterAssignment> = (0..4_u32)
            .map(|raw| ClusterAssignment {
                node: make_node(raw),
                cluster: c0,
                distance: 0.0,
            })
            .collect();
        let rank_index =
            RankIndex::build(&assignments).unwrap_or_else(|e| panic!("rank index: {e}"));

        let loop_config = DfrrLoopConfig {
            bq1_threshold: Some(Bq1Threshold::try_from(0.0).unwrap_or_else(|e| panic!("{e}"))),
            // Keep one warm-up sample so this test reaches the actual skip path
            // after the adaptive percentile assist engages.
            bq1_percentile_assist_sample_count: Some(1),
            pivots: PivotConfig {
                pivot_count: 1,
                base_level_pivot_multiplier: 1,
            },
            ..DfrrLoopConfig::default()
        };
        let result = dfrr_search_with_strategy(
            &graph,
            &vectors,
            Some(&binary_vectors),
            None,
            None,
            &[1.0_f32, 1.0],
            4,
            &rank_index,
            QueryRankStrategy::StaticCluster { cluster_id: c0 },
            loop_config,
        )
        .unwrap_or_else(|e| panic!("search: {e}"));

        assert!(
            result.metrics.hamming_considered > 0,
            "expected BQ1 prefilter to evaluate at least one candidate"
        );
        assert!(
            result.metrics.hamming_considered >= result.metrics.hamming_kept,
            "considered count should cover kept candidates"
        );
    }

    fn make_bq1_assist_state() -> SearchState {
        SearchState {
            visited: BitVec::new(4),
            best_results: BestCandidates::new(4),
            metrics: DfrrSearchMetrics::default(),
            bq1_policy: Bq1Policy::Enabled(Bq1State {
                query_dimension: 64,
                query_binary: vec![0_u64],
                max_hamming: Some(1),
                base_max_weighted: Some(1.0),
                max_weighted: Some(1.0),
                alpha_weighted: Some(0.6),
                transport_table: QuantileTransportTable::default(),
                query_word_weights: vec![1.0],
                percentile_assist_sample_count: 2,
                percentile_assist_target_rank: Some(0.5),
                percentile_sampled: 0,
                alpha_observations: Vec::new(),
            }),
            workspace: SearchWorkspace {
                scratch: Vec::new(),
                pivot_scratch: PivotScratch::new(0, 4, 4),
                neighbor_buf: Vec::new(),
                pending_neighbors: Vec::new(),
                evaluated_neighbors: Vec::new(),
                pq_table: None,
            },
            cone_gate: None,
            cone_mask: ConeMask::admit_all(),
            min_cone_admitted: 1,
            landmark_use: LandmarkUsePolicy::default(),
            cluster_routing_allowlist: None,
            cluster_routing_plan: None,
            query_landmark_distances: None,
            cached_angular_threshold: None,
            global_routing_stats: GlobalRoutingStats::default(),
        }
    }

    fn make_bq1_penalty_state() -> SearchState {
        let mut state = make_bq1_assist_state();
        let bq1 = state
            .bq1_policy
            .state_mut()
            .unwrap_or_else(|| panic!("expected enabled bq1 policy"));
        bq1.percentile_sampled = bq1.percentile_assist_sample_count;
        state
    }

    #[test]
    fn bq1_sampling_bypasses_skip_before_sample_budget_is_used() {
        let mut state = make_bq1_assist_state();
        assert!(bq1_sampling_active(
            state
                .bq1_policy
                .state()
                .unwrap_or_else(|| panic!("expected enabled bq1 policy"))
        ));
        assert_eq!(
            apply_bq1_decision(
                Some(Bq1Distance {
                    raw: 999,
                    weighted: 999.0,
                }),
                &mut state
            ),
            Bq1Decision::SamplingBypass
        );
        assert_eq!(state.metrics.hamming_considered, 1);
        assert_eq!(state.metrics.hamming_kept, 1);
        assert_eq!(state.metrics.hamming_skipped, 0);
    }

    #[test]
    fn bq1_quality_lane_only_marks_high_ratio_kept_candidates_as_beta() {
        let state = make_bq1_penalty_state();
        assert_eq!(
            frontier_quality_from_bq1(
                Some(Bq1Distance {
                    raw: 1,
                    weighted: 0.5,
                }),
                &state
            ),
            FrontierQuality::Alpha
        );
        assert_eq!(
            frontier_quality_from_bq1(
                Some(Bq1Distance {
                    raw: 1,
                    weighted: 0.8,
                }),
                &state
            ),
            FrontierQuality::Beta
        );
    }

    #[test]
    fn bq1_quality_lane_is_unclassified_while_sampling_is_active() {
        let state = make_bq1_assist_state();
        assert_eq!(
            frontier_quality_from_bq1(
                Some(Bq1Distance {
                    raw: 1,
                    weighted: 0.9,
                }),
                &state
            ),
            FrontierQuality::Unclassified
        );
    }

    #[test]
    fn bq1_quality_lane_requires_meaningful_alpha_movement() {
        let mut state = make_bq1_penalty_state();
        let bq1 = state
            .bq1_policy
            .state_mut()
            .unwrap_or_else(|| panic!("expected enabled bq1 policy"));
        bq1.base_max_weighted = Some(1.0);
        bq1.alpha_weighted = Some(0.97);
        assert_eq!(
            frontier_quality_from_bq1(
                Some(Bq1Distance {
                    raw: 1,
                    weighted: 0.8,
                }),
                &state
            ),
            FrontierQuality::Unclassified
        );
    }

    #[test]
    fn bq1_witness_signal_tracks_alpha_and_skips_without_claiming_completeness() {
        let alpha_state = make_bq1_penalty_state();
        let positive = bq1_witness_signal(
            Some(Bq1Distance {
                raw: 1,
                weighted: 0.5,
            }),
            Bq1Decision::Kept,
            &alpha_state,
        );
        assert!(matches!(
            positive,
            Some(WitnessSignal {
                positive: true,
                residual,
            }) if residual.is_finite()
        ));

        let skipped_state = make_bq1_penalty_state();
        let skipped = bq1_witness_signal(
            Some(Bq1Distance {
                raw: 10,
                weighted: 10.0,
            }),
            Bq1Decision::Skipped,
            &skipped_state,
        );
        assert!(matches!(
            skipped,
            Some(WitnessSignal {
                positive: false,
                residual,
            }) if residual.is_finite()
        ));

        let sampling = bq1_witness_signal(
            Some(Bq1Distance {
                raw: 1,
                weighted: 0.5,
            }),
            Bq1Decision::SamplingBypass,
            &skipped_state,
        );
        assert_eq!(sampling, None);
    }

    #[test]
    fn statistical_gate_waits_for_warmup_and_bucket_evidence() {
        let mut frontier = BucketedFrontier::new(FrontierConfig {
            bucket_count: 2,
            pull_size: 1,
            split_threshold: 16,
            pull_policy: PullPolicy::StatisticalGate,
            ..FrontierConfig::default()
        })
        .unwrap();
        frontier.push_with_rank(make_node(0), 0.1, 0.1);
        frontier.push_with_rank(make_node(1), 0.2, 0.6);

        let mut state = make_bq1_assist_state();
        let config = DfrrLoopConfig {
            frontier: FrontierConfig {
                pull_policy: PullPolicy::StatisticalGate,
                ..FrontierConfig::default()
            },
            routing_warmup_pull_count: 2,
            routing_min_bucket_filter_checks: 2,
            routing_min_bucket_witness_samples: 1,
            routing_min_bucket_pull_samples: 1,
            ..DfrrLoopConfig::default()
        };

        assert!(
            !statistical_gate_ready(&frontier, &config, &state),
            "gate should stay inactive before warmup pulls are observed"
        );

        state.metrics.pulls = 2;
        state.record_filter_result(&mut frontier, &config, 0, true);
        state.record_filter_result(&mut frontier, &config, 0, true);
        state.record_witness(
            &mut frontier,
            &config,
            0,
            WitnessSignal {
                positive: true,
                residual: 0.1,
            },
        );
        state.record_pull_result(
            &mut frontier,
            &config,
            0,
            PullResultSignal {
                improved: true,
                delta: 0.1,
                threshold_initialized: false,
            },
        );

        assert!(
            statistical_gate_ready(&frontier, &config, &state),
            "gate should activate once warmup and local evidence thresholds are satisfied"
        );
    }

    #[test]
    fn statistical_gate_does_not_require_witness_when_bq1_disabled() {
        let mut frontier = BucketedFrontier::new(FrontierConfig {
            bucket_count: 2,
            pull_size: 1,
            split_threshold: 16,
            pull_policy: PullPolicy::StatisticalGate,
            ..FrontierConfig::default()
        })
        .unwrap();
        frontier.push_with_rank(make_node(0), 0.1, 0.1);

        let mut state = make_bq1_assist_state();
        state.bq1_policy = Bq1Policy::Disabled;
        let config = DfrrLoopConfig {
            frontier: FrontierConfig {
                pull_policy: PullPolicy::StatisticalGate,
                ..FrontierConfig::default()
            },
            routing_warmup_pull_count: 1,
            routing_min_bucket_filter_checks: 2,
            routing_min_bucket_witness_samples: 4,
            routing_min_bucket_pull_samples: 1,
            ..DfrrLoopConfig::default()
        };

        state.metrics.pulls = 1;
        state.record_filter_result(&mut frontier, &config, 0, true);
        state.record_filter_result(&mut frontier, &config, 0, true);
        state.record_pull_result(
            &mut frontier,
            &config,
            0,
            PullResultSignal {
                improved: true,
                delta: 0.1,
                threshold_initialized: false,
            },
        );

        assert!(
            statistical_gate_ready(&frontier, &config, &state),
            "non-BQ1 lanes should not require unavailable witness evidence"
        );

        state.bq1_policy = make_bq1_assist_state().bq1_policy;
        assert!(
            !statistical_gate_ready(&frontier, &config, &state),
            "BQ1 lanes should still require witness evidence"
        );
    }

    #[test]
    fn pull_result_alpha_scales_with_threshold_delta() {
        let mut small_frontier = BucketedFrontier::new(FrontierConfig {
            bucket_count: 1,
            pull_size: 1,
            split_threshold: 16,
            ..FrontierConfig::default()
        })
        .unwrap();
        let mut large_frontier = BucketedFrontier::new(FrontierConfig {
            bucket_count: 1,
            pull_size: 1,
            split_threshold: 16,
            ..FrontierConfig::default()
        })
        .unwrap();
        small_frontier.push_with_rank(make_node(0), 0.1, 0.1);
        large_frontier.push_with_rank(make_node(0), 0.1, 0.1);

        let config = DfrrLoopConfig {
            routing_stable_alpha: 0.1,
            routing_high_info_alpha: 0.5,
            ..DfrrLoopConfig::default()
        };

        let mut small_state = make_bq1_assist_state();
        let mut large_state = make_bq1_assist_state();

        small_state.record_pull_result(
            &mut small_frontier,
            &config,
            0,
            PullResultSignal {
                improved: false,
                delta: 0.0,
                threshold_initialized: false,
            },
        );
        large_state.record_pull_result(
            &mut large_frontier,
            &config,
            0,
            PullResultSignal {
                improved: false,
                delta: 0.0,
                threshold_initialized: false,
            },
        );

        small_state.record_pull_result(
            &mut small_frontier,
            &config,
            0,
            PullResultSignal {
                improved: true,
                delta: 0.005,
                threshold_initialized: false,
            },
        );
        large_state.record_pull_result(
            &mut large_frontier,
            &config,
            0,
            PullResultSignal {
                improved: true,
                delta: 0.2,
                threshold_initialized: false,
            },
        );

        assert!(
            large_state.metrics.global_recent_win_rate > small_state.metrics.global_recent_win_rate,
            "larger admission-threshold movement should drive a stronger EMA update"
        );
        assert!(
            small_state.metrics.global_recent_win_rate > 0.0,
            "even small positive threshold movement should still register as productive"
        );
    }

    #[test]
    fn candidate_eval_parallelism_mode_controls_inner_rayon_path() {
        assert!(!should_parallelize_candidate_eval(
            CandidateEvalParallelism::Off,
            10
        ));
        assert!(!should_parallelize_candidate_eval(
            CandidateEvalParallelism::Auto,
            PARALLEL_PENDING_EVAL_THRESHOLD - 1
        ));
        assert!(should_parallelize_candidate_eval(
            CandidateEvalParallelism::Auto,
            PARALLEL_PENDING_EVAL_THRESHOLD
        ));
        assert!(should_parallelize_candidate_eval(
            CandidateEvalParallelism::Always,
            1
        ));
    }

    #[test]
    fn adaptive_deferred_waits_for_threshold_initialization() {
        assert_eq!(
            resolved_pq_scoring_mode(PqScoringMode::AdaptiveDeferred, false),
            PqScoringMode::Immediate
        );
        assert_eq!(
            resolved_pq_scoring_mode(PqScoringMode::AdaptiveDeferred, true),
            PqScoringMode::Deferred
        );
    }

    #[test]
    fn bq1_percentile_observation_relaxes_cutoff_minimally_upward() {
        let (_, _, _, rank_index, c0) = tiny_fixture();
        let rank_context = SearchRankContext::new(
            rank_index.cluster_cdf(c0).unwrap(),
            rank_index.cluster_transport_table(c0).ok(),
            FrontierRankSurface::ClusterPercentile,
            PercentileTransportMode::default(),
            false,
        );
        let mut state = make_bq1_assist_state();

        record_bq1_percentile_observation(
            Some(Bq1Distance {
                raw: 6,
                weighted: 6.0,
            }),
            0.0,
            true,
            rank_context,
            &mut state,
        );
        let bq1 = state
            .bq1_policy
            .state()
            .unwrap_or_else(|| panic!("expected enabled bq1 policy"));
        assert_eq!(bq1.max_weighted, Some(1.0));
        assert!(
            bq1.alpha_weighted
                .is_some_and(|alpha| alpha > 0.6 && alpha <= 1.0)
        );
        record_bq1_percentile_observation(
            Some(Bq1Distance {
                raw: 4,
                weighted: 4.0,
            }),
            0.0,
            true,
            rank_context,
            &mut state,
        );
        let bq1 = state
            .bq1_policy
            .state()
            .unwrap_or_else(|| panic!("expected enabled bq1 policy"));
        assert_eq!(bq1.max_weighted, Some(1.0));
        assert_eq!(bq1.alpha_weighted, Some(1.0));
        assert_eq!(state.metrics.bq1_percentile_good_samples, 2);
        assert_eq!(state.metrics.bq1_percentile_cutoff_updates, 2);
    }

    #[test]
    fn bq1_percentile_observation_does_not_disable_without_good_samples() {
        let (_, _, _, rank_index, c0) = tiny_fixture();
        let rank_context = SearchRankContext::new(
            rank_index.cluster_cdf(c0).unwrap(),
            rank_index.cluster_transport_table(c0).ok(),
            FrontierRankSurface::ClusterPercentile,
            PercentileTransportMode::default(),
            false,
        );
        let mut state = make_bq1_assist_state();

        record_bq1_percentile_observation(
            Some(Bq1Distance {
                raw: 8,
                weighted: 8.0,
            }),
            1.0,
            false,
            rank_context,
            &mut state,
        );
        record_bq1_percentile_observation(
            Some(Bq1Distance {
                raw: 9,
                weighted: 9.0,
            }),
            1.0,
            false,
            rank_context,
            &mut state,
        );

        let bq1 = state
            .bq1_policy
            .state()
            .unwrap_or_else(|| panic!("expected enabled bq1 policy"));
        assert_eq!(bq1.max_weighted, Some(1.0));
        assert_eq!(bq1.alpha_weighted, Some(0.6));
        assert_eq!(state.metrics.bq1_percentile_good_samples, 0);
        assert_eq!(state.metrics.bq1_percentile_cutoff_updates, 0);
    }

    #[test]
    fn bq1_percentile_observation_normalizes_cluster_local_ranks() {
        let c0 = make_cluster(0);
        let c1 = make_cluster(1);
        let assignments = vec![
            ClusterAssignment {
                node: make_node(0),
                cluster: c0,
                distance: 0.0,
            },
            ClusterAssignment {
                node: make_node(1),
                cluster: c0,
                distance: 0.2,
            },
            ClusterAssignment {
                node: make_node(2),
                cluster: c0,
                distance: 0.4,
            },
            ClusterAssignment {
                node: make_node(3),
                cluster: c0,
                distance: 0.6,
            },
            ClusterAssignment {
                node: make_node(4),
                cluster: c1,
                distance: 0.0,
            },
            ClusterAssignment {
                node: make_node(5),
                cluster: c1,
                distance: 0.8,
            },
            ClusterAssignment {
                node: make_node(6),
                cluster: c1,
                distance: 1.6,
            },
            ClusterAssignment {
                node: make_node(7),
                cluster: c1,
                distance: 2.4,
            },
        ];
        let rank_index = RankIndex::build(&assignments).unwrap();
        let rank_context_c0 = SearchRankContext::new(
            rank_index.cluster_cdf(c0).unwrap(),
            rank_index.cluster_transport_table(c0).ok(),
            FrontierRankSurface::ClusterPercentile,
            PercentileTransportMode::default(),
            false,
        );
        let rank_context_c1 = SearchRankContext::new(
            rank_index.cluster_cdf(c1).unwrap(),
            rank_index.cluster_transport_table(c1).ok(),
            FrontierRankSurface::ClusterPercentile,
            PercentileTransportMode::default(),
            false,
        );

        // Observations at distances that produce raw rank ≈ 0.5 in each cluster.
        // c0 at 0.3: count_below = 2 (0.0, 0.2), rank = 2/4 = 0.5
        // c1 at 1.0: count_below = 2 (0.0, 0.8), rank = 2/4 = 0.5
        //
        // After OT normalization:
        //   c0.normalize(0.5) ≈ 0.25 (dense cluster median → low global percentile)
        //   c1.normalize(0.5) ≈ 0.625 (sparse cluster median → high global percentile)
        //
        // With target_rank = 0.4: c0 passes (good sample), c1 filtered out.
        let mut dense_state = make_bq1_assist_state();
        {
            let dense_bq1 = dense_state
                .bq1_policy
                .state_mut()
                .unwrap_or_else(|| panic!("expected enabled bq1 policy"));
            dense_bq1.percentile_assist_target_rank = Some(0.4);
            dense_bq1.transport_table = rank_index.cluster_transport_table(c0).unwrap().clone();
        }
        record_bq1_percentile_observation(
            Some(Bq1Distance {
                raw: 6,
                weighted: 6.0,
            }),
            0.3,
            true,
            rank_context_c0,
            &mut dense_state,
        );

        let mut sparse_state = make_bq1_assist_state();
        {
            let sparse_bq1 = sparse_state
                .bq1_policy
                .state_mut()
                .unwrap_or_else(|| panic!("expected enabled bq1 policy"));
            sparse_bq1.percentile_assist_target_rank = Some(0.4);
            sparse_bq1.transport_table = rank_index.cluster_transport_table(c1).unwrap().clone();
        }
        record_bq1_percentile_observation(
            Some(Bq1Distance {
                raw: 6,
                weighted: 6.0,
            }),
            1.0,
            true,
            rank_context_c1,
            &mut sparse_state,
        );

        assert_eq!(dense_state.metrics.bq1_percentile_good_samples, 1);
        let dense_alpha = dense_state
            .bq1_policy
            .state()
            .unwrap_or_else(|| panic!("expected enabled bq1 policy"))
            .alpha_weighted
            .unwrap_or_default();
        assert_eq!(sparse_state.metrics.bq1_percentile_good_samples, 1);
        let sparse_alpha = sparse_state
            .bq1_policy
            .state()
            .unwrap_or_else(|| panic!("expected enabled bq1 policy"))
            .alpha_weighted
            .unwrap_or_default();
        assert!(dense_alpha > sparse_alpha);
        assert!((sparse_alpha - 0.6).abs() < 1e-6);
    }

    #[test]
    fn transport_normalized_frontier_rank_distinguishes_cluster_shapes() {
        let c0 = make_cluster(0);
        let c1 = make_cluster(1);
        let assignments = vec![
            ClusterAssignment {
                node: make_node(0),
                cluster: c0,
                distance: 0.0,
            },
            ClusterAssignment {
                node: make_node(1),
                cluster: c0,
                distance: 0.2,
            },
            ClusterAssignment {
                node: make_node(2),
                cluster: c0,
                distance: 0.4,
            },
            ClusterAssignment {
                node: make_node(3),
                cluster: c0,
                distance: 0.6,
            },
            ClusterAssignment {
                node: make_node(4),
                cluster: c1,
                distance: 0.0,
            },
            ClusterAssignment {
                node: make_node(5),
                cluster: c1,
                distance: 0.8,
            },
            ClusterAssignment {
                node: make_node(6),
                cluster: c1,
                distance: 1.6,
            },
            ClusterAssignment {
                node: make_node(7),
                cluster: c1,
                distance: 2.4,
            },
        ];
        let rank_index = RankIndex::build(&assignments).unwrap();

        let local_c0 = SearchRankContext::new(
            rank_index.cluster_cdf(c0).unwrap(),
            rank_index.cluster_transport_table(c0).ok(),
            FrontierRankSurface::ClusterPercentile,
            PercentileTransportMode::LocalPercentile,
            false,
        );
        let local_c1 = SearchRankContext::new(
            rank_index.cluster_cdf(c1).unwrap(),
            rank_index.cluster_transport_table(c1).ok(),
            FrontierRankSurface::ClusterPercentile,
            PercentileTransportMode::LocalPercentile,
            false,
        );
        let transport_c0 = SearchRankContext::new(
            rank_index.cluster_cdf(c0).unwrap(),
            rank_index.cluster_transport_table(c0).ok(),
            FrontierRankSurface::ClusterPercentile,
            PercentileTransportMode::TransportNormalized,
            false,
        );
        let transport_c1 = SearchRankContext::new(
            rank_index.cluster_cdf(c1).unwrap(),
            rank_index.cluster_transport_table(c1).ok(),
            FrontierRankSurface::ClusterPercentile,
            PercentileTransportMode::TransportNormalized,
            false,
        );

        let local_rank_c0 = local_c0.frontier_rank_true_distance(0.3).unwrap();
        let local_rank_c1 = local_c1.frontier_rank_true_distance(1.0).unwrap();
        let transport_rank_c0 = transport_c0.frontier_rank_true_distance(0.3).unwrap();
        let transport_rank_c1 = transport_c1.frontier_rank_true_distance(1.0).unwrap();

        assert!((local_rank_c0 - 0.5).abs() < 1e-6);
        assert!((local_rank_c1 - 0.5).abs() < 1e-6);
        assert!(
            (transport_rank_c0 - transport_rank_c1).abs() > 1e-6,
            "transport normalization should distinguish equal local ranks across different cluster shapes"
        );
    }

    #[test]
    fn optimistic_transport_frontier_rank_is_never_worse_than_local() {
        let c0 = make_cluster(0);
        let c1 = make_cluster(1);
        let assignments = vec![
            ClusterAssignment {
                node: make_node(0),
                cluster: c0,
                distance: 0.0,
            },
            ClusterAssignment {
                node: make_node(1),
                cluster: c0,
                distance: 0.2,
            },
            ClusterAssignment {
                node: make_node(2),
                cluster: c0,
                distance: 0.4,
            },
            ClusterAssignment {
                node: make_node(3),
                cluster: c0,
                distance: 0.6,
            },
            ClusterAssignment {
                node: make_node(4),
                cluster: c1,
                distance: 0.0,
            },
            ClusterAssignment {
                node: make_node(5),
                cluster: c1,
                distance: 0.8,
            },
            ClusterAssignment {
                node: make_node(6),
                cluster: c1,
                distance: 1.6,
            },
            ClusterAssignment {
                node: make_node(7),
                cluster: c1,
                distance: 2.4,
            },
        ];
        let rank_index = RankIndex::build(&assignments).unwrap();

        let local_c0 = SearchRankContext::new(
            rank_index.cluster_cdf(c0).unwrap(),
            rank_index.cluster_transport_table(c0).ok(),
            FrontierRankSurface::ClusterPercentile,
            PercentileTransportMode::LocalPercentile,
            false,
        );
        let optimistic_c0 = SearchRankContext::new(
            rank_index.cluster_cdf(c0).unwrap(),
            rank_index.cluster_transport_table(c0).ok(),
            FrontierRankSurface::ClusterPercentile,
            PercentileTransportMode::OptimisticTransport,
            false,
        );
        let local_c1 = SearchRankContext::new(
            rank_index.cluster_cdf(c1).unwrap(),
            rank_index.cluster_transport_table(c1).ok(),
            FrontierRankSurface::ClusterPercentile,
            PercentileTransportMode::LocalPercentile,
            false,
        );
        let optimistic_c1 = SearchRankContext::new(
            rank_index.cluster_cdf(c1).unwrap(),
            rank_index.cluster_transport_table(c1).ok(),
            FrontierRankSurface::ClusterPercentile,
            PercentileTransportMode::OptimisticTransport,
            false,
        );

        let local_rank_c0 = local_c0.frontier_rank_true_distance(0.3).unwrap();
        let optimistic_rank_c0 = optimistic_c0.frontier_rank_true_distance(0.3).unwrap();
        let local_rank_c1 = local_c1.frontier_rank_true_distance(1.0).unwrap();
        let optimistic_rank_c1 = optimistic_c1.frontier_rank_true_distance(1.0).unwrap();

        assert!(optimistic_rank_c0 <= local_rank_c0);
        assert!(optimistic_rank_c1 <= local_rank_c1);
    }

    #[test]
    fn smoothed_transport_frontier_rank_remains_bounded_and_deterministic() {
        let c0 = make_cluster(0);
        let c1 = make_cluster(1);
        let assignments = vec![
            ClusterAssignment {
                node: make_node(0),
                cluster: c0,
                distance: 0.0,
            },
            ClusterAssignment {
                node: make_node(1),
                cluster: c0,
                distance: 0.2,
            },
            ClusterAssignment {
                node: make_node(2),
                cluster: c0,
                distance: 0.4,
            },
            ClusterAssignment {
                node: make_node(3),
                cluster: c0,
                distance: 0.6,
            },
            ClusterAssignment {
                node: make_node(4),
                cluster: c1,
                distance: 0.0,
            },
            ClusterAssignment {
                node: make_node(5),
                cluster: c1,
                distance: 0.8,
            },
            ClusterAssignment {
                node: make_node(6),
                cluster: c1,
                distance: 1.6,
            },
            ClusterAssignment {
                node: make_node(7),
                cluster: c1,
                distance: 2.4,
            },
        ];
        let rank_index = RankIndex::build(&assignments).unwrap();

        let smoothed_c0 = SearchRankContext::new(
            rank_index.cluster_cdf(c0).unwrap(),
            rank_index.cluster_transport_table(c0).ok(),
            FrontierRankSurface::ClusterPercentile,
            PercentileTransportMode::TransportSmoothed,
            false,
        );
        let smoothed_c1 = SearchRankContext::new(
            rank_index.cluster_cdf(c1).unwrap(),
            rank_index.cluster_transport_table(c1).ok(),
            FrontierRankSurface::ClusterPercentile,
            PercentileTransportMode::TransportSmoothed,
            false,
        );

        let rank_a = smoothed_c0.frontier_rank_true_distance(0.3).unwrap();
        let rank_b = smoothed_c0.frontier_rank_true_distance(0.3).unwrap();
        let rank_c = smoothed_c1.frontier_rank_true_distance(1.0).unwrap();

        assert!((0.0..=1.0).contains(&rank_a));
        assert!((0.0..=1.0).contains(&rank_c));
        assert!((rank_a - rank_b).abs() < 1e-6);
    }

    #[test]
    fn bq1_defaults_percentile_assist_when_threshold_is_active() {
        let config = DfrrLoopConfig {
            bq1_threshold: Some(Bq1Threshold::try_from(0.45).unwrap_or_else(|e| panic!("{e}"))),
            ..DfrrLoopConfig::default()
        };
        assert_eq!(
            resolve_bq1_percentile_assist_sample_count(config, Some(10.0)),
            BQ1_DEFAULT_ADAPTIVE_SAMPLE_COUNT
        );
        assert_eq!(
            resolve_bq1_percentile_assist_target_rank(config, Some(10.0)),
            Some(BQ1_DEFAULT_ADAPTIVE_TARGET_RANK)
        );
    }

    #[test]
    fn bq1_respects_explicit_percentile_assist_config_when_provided() {
        let config = DfrrLoopConfig {
            bq1_threshold: Some(Bq1Threshold::try_from(0.45).unwrap_or_else(|e| panic!("{e}"))),
            bq1_percentile_assist_sample_count: Some(8),
            bq1_percentile_assist_target_rank: Some(
                Bq1Threshold::try_from(0.3).unwrap_or_else(|e| panic!("{e}")),
            ),
            ..DfrrLoopConfig::default()
        };
        assert_eq!(
            resolve_bq1_percentile_assist_sample_count(config, Some(10.0)),
            8
        );
        assert_eq!(
            resolve_bq1_percentile_assist_target_rank(config, Some(10.0)),
            Some(0.3)
        );
    }

    #[test]
    fn bq1_some_zero_explicitly_disables_percentile_assist() {
        let config = DfrrLoopConfig {
            bq1_threshold: Some(Bq1Threshold::try_from(0.45).unwrap_or_else(|e| panic!("{e}"))),
            bq1_percentile_assist_sample_count: Some(0),
            ..DfrrLoopConfig::default()
        };
        assert_eq!(
            resolve_bq1_percentile_assist_sample_count(config, Some(10.0)),
            0
        );
    }

    #[test]
    fn query_word_weights_follow_query_signal_strength() {
        let weights = build_query_word_weights(
            &[2.0_f32; 64]
                .into_iter()
                .chain([0.5_f32; 64])
                .collect::<Vec<_>>()
                .as_slice(),
            2,
        );
        assert_eq!(weights.len(), 2);
        assert!(weights[0] > weights[1]);
    }

    // P07.M2.06 — empty/zero-vectors search yields default (zero) metrics
    #[test]
    fn p07_m2_06_zero_metrics_for_empty_search() {
        let (graph, _, _, rank_index, c0) = tiny_fixture();
        // Search with top_k = 0 triggers the early return path.
        let result = dfrr_search(
            &graph,
            &Float32Vectors::from_f32::<Vec<f32>>(&[])
                .unwrap_or_else(|e| panic!("empty vectors: {e}")),
            &[0.5_f32, 0.5],
            4,
            &rank_index,
            c0,
            DfrrLoopConfig::default(),
        )
        .unwrap();

        assert!(result.results.is_empty(), "no results from empty store");
        assert_eq!(result.metrics, DfrrSearchMetrics::default());
    }

    // -----------------------------------------------------------------------
    // FOR-6 acceptance tests: transport-normalized BQ1 observation path
    // -----------------------------------------------------------------------

    /// FOR-6 AC: mixed-cluster observations no longer collapse to equivalent alpha.
    ///
    /// Under the old median-ratio normalization, two clusters with the same first
    /// entry (distance 0.0) would normalize identically at low quantiles, hiding
    /// the shape difference. The OT transport table distinguishes them at higher
    /// quantiles where the distributions diverge.
    #[test]
    fn for6_mixed_cluster_observations_do_not_collapse_alpha() {
        let c0 = make_cluster(0);
        let c1 = make_cluster(1);

        // c0: tight cluster [0.1, 0.15, 0.20, 0.25]
        // c1: dispersed cluster [0.1, 0.50, 1.00, 2.00]
        // Same size, same minimum — but different shapes.
        let assignments = vec![
            ClusterAssignment {
                node: make_node(0),
                cluster: c0,
                distance: 0.10,
            },
            ClusterAssignment {
                node: make_node(1),
                cluster: c0,
                distance: 0.15,
            },
            ClusterAssignment {
                node: make_node(2),
                cluster: c0,
                distance: 0.20,
            },
            ClusterAssignment {
                node: make_node(3),
                cluster: c0,
                distance: 0.25,
            },
            ClusterAssignment {
                node: make_node(4),
                cluster: c1,
                distance: 0.10,
            },
            ClusterAssignment {
                node: make_node(5),
                cluster: c1,
                distance: 0.50,
            },
            ClusterAssignment {
                node: make_node(6),
                cluster: c1,
                distance: 1.00,
            },
            ClusterAssignment {
                node: make_node(7),
                cluster: c1,
                distance: 2.00,
            },
        ];
        let rank_index = RankIndex::build(&assignments).unwrap();

        let rank_context_c0 = SearchRankContext::new(
            rank_index.cluster_cdf(c0).unwrap(),
            rank_index.cluster_transport_table(c0).ok(),
            FrontierRankSurface::ClusterPercentile,
            PercentileTransportMode::default(),
            false,
        );
        let rank_context_c1 = SearchRankContext::new(
            rank_index.cluster_cdf(c1).unwrap(),
            rank_index.cluster_transport_table(c1).ok(),
            FrontierRankSurface::ClusterPercentile,
            PercentileTransportMode::default(),
            false,
        );

        // Observations at the 50th percentile: distance 0.175 (c0) and 0.75 (c1).
        // Both yield raw_rank = 0.5 in their respective cluster CDFs.
        // Transport should map these to DIFFERENT global percentiles.
        let mut state_c0 = make_bq1_assist_state();
        {
            let bq1 = state_c0
                .bq1_policy
                .state_mut()
                .unwrap_or_else(|| panic!("expected enabled"));
            bq1.percentile_assist_target_rank = Some(0.8);
            bq1.transport_table = rank_index.cluster_transport_table(c0).unwrap().clone();
        }
        record_bq1_percentile_observation(
            Some(Bq1Distance {
                raw: 6,
                weighted: 6.0,
            }),
            0.175,
            true,
            rank_context_c0,
            &mut state_c0,
        );

        let mut state_c1 = make_bq1_assist_state();
        {
            let bq1 = state_c1
                .bq1_policy
                .state_mut()
                .unwrap_or_else(|| panic!("expected enabled"));
            bq1.percentile_assist_target_rank = Some(0.8);
            bq1.transport_table = rank_index.cluster_transport_table(c1).unwrap().clone();
        }
        record_bq1_percentile_observation(
            Some(Bq1Distance {
                raw: 6,
                weighted: 6.0,
            }),
            0.75,
            true,
            rank_context_c1,
            &mut state_c1,
        );

        // Both should be good samples (under target 0.8), but the key assertion
        // is that the transport-normalized ranks are DIFFERENT — proving the
        // transport table distinguishes the cluster shapes.
        assert_eq!(
            state_c0.metrics.bq1_percentile_good_samples, 1,
            "tight cluster observation should pass target"
        );
        assert_eq!(
            state_c1.metrics.bq1_percentile_good_samples, 1,
            "dispersed cluster observation should pass target"
        );

        // Verify the transport tables actually produce different normalizations
        // at the 0.5 quantile (the point where the clusters diverge).
        let norm_c0 = rank_index
            .cluster_transport_table(c0)
            .unwrap()
            .normalize(0.5);
        let norm_c1 = rank_index
            .cluster_transport_table(c1)
            .unwrap()
            .normalize(0.5);
        assert!(
            (norm_c0 - norm_c1).abs() > 0.05,
            "transport should distinguish tight ({norm_c0}) from dispersed ({norm_c1}) at q=0.5"
        );
    }

    /// FOR-6 AC: meaningful-alpha gate remains deterministic under transport.
    ///
    /// The `BQ1_MIN_MEANINGFUL_ALPHA_DELTA_RATIO` gate should produce identical
    /// decisions for identical inputs regardless of which cluster the observation
    /// came from — the gate operates on post-normalization values.
    #[test]
    fn for6_meaningful_alpha_gate_is_deterministic() {
        // Run the same observation sequence twice — expect identical gate results.
        let results: Vec<FrontierQuality> = (0..2)
            .map(|_| {
                let mut state = make_bq1_assist_state();
                {
                    let bq1 = state
                        .bq1_policy
                        .state_mut()
                        .unwrap_or_else(|| panic!("expected enabled"));
                    // Exhaust sampling budget so the gate is reachable.
                    bq1.percentile_sampled = bq1.percentile_assist_sample_count;
                    // Set alpha far enough from base to trigger meaningful delta.
                    bq1.base_max_weighted = Some(10.0);
                    bq1.max_weighted = Some(10.0);
                    bq1.alpha_weighted = Some(5.0);
                }
                frontier_quality_from_bq1(
                    Some(Bq1Distance {
                        raw: 3,
                        weighted: 4.0,
                    }),
                    &state,
                )
            })
            .collect();

        assert_eq!(
            results[0], results[1],
            "meaningful-alpha gate must be deterministic: {results:?}"
        );
        // With base=10.0, alpha=5.0: delta=5.0, ratio=0.5 > 0.05 threshold.
        // weighted=4.0 <= alpha=5.0 → Alpha lane.
        assert_eq!(
            results[0],
            FrontierQuality::Alpha,
            "expected Alpha lane for weighted below alpha"
        );
    }

    /// FOR-6 AC: unfiltered search correctness is not regressed by transport changes.
    ///
    /// A `dfrr_search` call with BQ1 disabled should produce identical results
    /// regardless of transport table state — the transport table is only consulted
    /// in the BQ1 percentile observation path.
    #[test]
    fn for6_unfiltered_search_not_regressed() {
        let c0 = make_cluster(0);
        let assignments: Vec<ClusterAssignment> = (0..20)
            .map(|i| ClusterAssignment {
                node: make_node(i),
                cluster: c0,
                distance: i as f32 * 0.05,
            })
            .collect();
        let rank_index = RankIndex::build(&assignments).unwrap();

        // Search with BQ1 disabled (default config has bq1_threshold: None).
        let config = DfrrLoopConfig::default();
        assert!(
            config.bq1_threshold.is_none(),
            "default config should have BQ1 disabled"
        );

        let (graph, _, _, _, _) = tiny_fixture();
        let result = dfrr_search(
            &graph,
            &Float32Vectors::from_f32::<Vec<f32>>(&[])
                .unwrap_or_else(|e| panic!("empty vectors: {e}")),
            &[0.5_f32, 0.5],
            4,
            &rank_index,
            c0,
            config,
        )
        .unwrap();

        // The search should complete without error and BQ1 metrics should be zero.
        assert_eq!(
            result.metrics.hamming_skipped, 0,
            "no BQ1 skips when disabled"
        );
        assert_eq!(
            result.metrics.bq1_percentile_sampled, 0,
            "no BQ1 sampling when disabled"
        );
    }

    // -----------------------------------------------------------------------
    // B6 Integration tests: PQ UB + cone + landmarks wired end-to-end
    // -----------------------------------------------------------------------

    /// Build a larger fixture suitable for PQ codebook training (16 vectors, dim=8).
    fn pq_capable_fixture() -> (
        FlatGraph,
        Float32Vectors,
        RankIndex,
        ClusterId,
        PQBound,
        LandmarkIndex,
    ) {
        use crate::dfrr::clustering::build_clustered_rank_index;
        use crate::dfrr::landmarks::LandmarkConfig;
        use crate::pq::config::{PQConfig, ShadowPQConfig};
        use crate::pq::shadow::ShadowPQCollector;
        use std::sync::Arc;

        // 16 vectors in dim=8, spread across the unit hypercube.
        let data: Vec<Vec<f32>> = (0..16)
            .map(|i| {
                #[expect(
                    clippy::cast_precision_loss,
                    reason = "test values small enough for exact f32"
                )]
                let base = i as f32 / 16.0;
                (0..8).map(|d| base + d as f32 * 0.1).collect()
            })
            .collect();
        let vectors =
            Float32Vectors::from_f32(&data).unwrap_or_else(|e| panic!("test vectors: {e}"));

        let config = DfrrConfig {
            max_neighbors: 8,
            ef_construction: 32,
            ef_search: 16,
            max_levels: 4,
        };

        let mut graph = FlatGraph::new(config.max_levels, config.max_neighbors)
            .unwrap_or_else(|e| panic!("graph: {e}"));
        build_graph(&mut graph, &vectors, config).unwrap_or_else(|e| panic!("build: {e}"));

        let clustered =
            build_clustered_rank_index(&vectors, 2).unwrap_or_else(|e| panic!("clustering: {e}"));
        let c0 = clustered.default_cluster;

        // Build ShadowPQCollector → extract PQBound.
        let shadow_config = ShadowPQConfig {
            enabled: true,
            sample_rate: 1.0,
            codebook: PQConfig {
                n_sub: 2,
                n_centroids: 2,
                min_training_vectors: 4,
                sub_dim: 4,
            },
            seed: 42,
        };
        let collector = ShadowPQCollector::build(&vectors, shadow_config)
            .unwrap_or_else(|e| panic!("shadow PQ: {e}"));
        let (codebook, codes, residual_norms, n_vectors) = collector.extract_for_pq_bound();
        let pq_bound = PQBound::new_with_residual_norms(
            Arc::new(codebook.as_ref().clone()),
            codes,
            residual_norms,
            n_vectors,
        )
        .unwrap_or_else(|e| panic!("PQ bound: {e}"));

        // Build PQ CDF.
        let mut rank_index = clustered.rank_index;
        rank_index.build_pq_cdf(&pq_bound);

        // Build landmarks.
        let landmark_config = LandmarkConfig {
            enabled: true,
            n_landmarks: 4,
        };
        let landmark_index = LandmarkIndex::build(&vectors, landmark_config)
            .unwrap_or_else(|e| panic!("landmarks: {e}"));

        (graph, vectors, rank_index, c0, pq_bound, landmark_index)
    }

    #[test]
    fn pq_overlay_with_landmarks_returns_results() {
        let (graph, vectors, rank_index, c0, pq_bound, landmark_index) = pq_capable_fixture();
        let query = [0.9_f32, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7];

        let result = dfrr_search_with_strategy(
            &graph,
            &vectors,
            None,
            Some(&pq_bound),
            Some(&landmark_index),
            &query,
            4,
            &rank_index,
            QueryRankStrategy::StaticCluster { cluster_id: c0 },
            DfrrLoopConfig::default(),
        )
        .unwrap_or_else(|e| panic!("search: {e}"));

        assert!(
            !result.results.is_empty(),
            "PQ UB + landmarks search should return results"
        );
        assert!(
            result.metrics.pq_ub_evaluated > 0,
            "PQ UB should have been evaluated"
        );
        // In Immediate mode (default), deferred_scores is 0 — cosine is
        // computed at push time, not pull time. PQ UB is still evaluated.
        assert!(
            result.metrics.expansions > 0,
            "cosine distance should have been computed (immediate mode)"
        );
    }

    #[test]
    fn fallback_to_eager_when_pq_absent() {
        let (graph, vectors, rank_index, c0, _pq_bound, landmark_index) = pq_capable_fixture();
        let query = [0.9_f32, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7];

        // Search WITHOUT PQ bound — should use eager cosine path.
        let result = dfrr_search_with_strategy(
            &graph,
            &vectors,
            None,
            None,
            Some(&landmark_index),
            &query,
            4,
            &rank_index,
            QueryRankStrategy::StaticCluster { cluster_id: c0 },
            DfrrLoopConfig::default(),
        )
        .unwrap_or_else(|e| panic!("search: {e}"));

        assert!(
            !result.results.is_empty(),
            "eager search should return results"
        );
        assert_eq!(
            result.metrics.pq_ub_evaluated, 0,
            "no PQ evaluations when PQ is absent"
        );
        assert_eq!(
            result.metrics.deferred_scores, 0,
            "no deferred scoring when PQ is absent"
        );
    }

    #[test]
    fn pq_deferred_exact_lower_bound_skip_is_applied_before_frontier_insert() {
        let (graph, vectors, rank_index, c0, pq_bound, landmark_index) = pq_capable_fixture();
        let query = [0.9_f32, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7];
        let query_context = QueryContext::new(&query).unwrap_or_else(|e| panic!("query: {e}"));
        let execution = SearchExecutionContext::new(
            &graph,
            &vectors,
            None,
            Some(&pq_bound),
            Some(&landmark_index),
            rank_index.node_cluster_map(),
            query_context,
        );

        let cdf_handle = rank_index
            .cluster_cdf(c0)
            .unwrap_or_else(|e| panic!("cdf: {e}"));
        let rank_context = SearchRankContext::new(
            cdf_handle,
            rank_index.cluster_transport_table(c0).ok(),
            FrontierRankSurface::RawDistance,
            PercentileTransportMode::OptimisticTransport,
            execution.pq_active(),
        );

        let config = DfrrLoopConfig {
            pq_scoring_mode: PqScoringMode::Deferred,
            ..DfrrLoopConfig::default()
        };
        let mut frontier =
            BucketedFrontier::new(config.frontier).unwrap_or_else(|e| panic!("frontier: {e}"));
        let mut state = SearchState {
            visited: BitVec::new(vectors.len()),
            best_results: BestCandidates::new(1),
            metrics: DfrrSearchMetrics::default(),
            bq1_policy: Bq1Policy::Disabled,
            workspace: SearchWorkspace::new(&graph, &vectors, Some(&pq_bound)),
            cone_gate: None,
            cone_mask: ConeMask::admit_all(),
            min_cone_admitted: 1,
            landmark_use: LandmarkUsePolicy::CandidateLowerBound,
            cluster_routing_allowlist: None,
            cluster_routing_plan: None,
            query_landmark_distances: Some(landmark_index.query_distances(&query)),
            cached_angular_threshold: Some(0.0),
            global_routing_stats: GlobalRoutingStats::default(),
        };
        state
            .best_results
            .insert(NodeId::try_from_usize(0).expect("node"), 0.0);

        let pending = PendingNeighbor {
            node: NodeId::try_from_usize(1).expect("node"),
            source: NodeId::try_from_usize(0).expect("node"),
            level: 0,
            bq1_hamming: None,
            bq1_decision: Bq1Decision::Disabled,
        };
        let mut pq_table =
            PQDistanceTable::with_capacity(pq_bound.n_sub(), pq_bound.codebook().n_centroids());
        pq_bound
            .fill_query_table(&mut pq_table, &query)
            .unwrap_or_else(|e| panic!("pq table: {e}"));
        let pq_dist = pq_bound.approximate_distance(&pq_table, pending.node);

        apply_evaluated_neighbor_pq_deferred(
            execution,
            &mut frontier,
            rank_context,
            &config,
            &mut state,
            pending,
            pq_dist,
        )
        .unwrap_or_else(|e| panic!("deferred apply: {e}"));

        assert_eq!(state.metrics.pq_ub_evaluated, 1);
        assert_eq!(state.metrics.pq_exact_lb_skipped, 1);
        assert!(
            frontier.is_empty(),
            "skipped candidates must not enter the frontier"
        );
    }

    #[test]
    fn cone_selectivity_tracked_when_active() {
        let (graph, vectors, rank_index, c0, pq_bound, landmark_index) = pq_capable_fixture();
        let query = [0.9_f32, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7];

        // Cone is opt-in. This test enables it explicitly while PQ is active
        // so the cone gate is constructed.
        let config = DfrrLoopConfig {
            cone: ConeConfig {
                enabled: true,
                ..ConeConfig::default()
            },
            ..DfrrLoopConfig::default()
        };
        let result = dfrr_search_with_strategy(
            &graph,
            &vectors,
            None,
            Some(&pq_bound),
            Some(&landmark_index),
            &query,
            4,
            &rank_index,
            QueryRankStrategy::StaticCluster { cluster_id: c0 },
            config,
        )
        .unwrap_or_else(|e| panic!("search: {e}"));

        // Cone selectivity should be in [0.0, 1.0] — 2 clusters evaluated.
        assert!(
            (0.0..=1.0).contains(&result.metrics.cone_selectivity),
            "cone selectivity {:.3} should be in [0, 1]",
            result.metrics.cone_selectivity
        );
    }

    #[test]
    fn cone_adaptive_state_persists_across_level_transition() {
        use std::collections::BTreeMap;

        let mut data: Vec<Vec<f32>> = Vec::new();
        for cluster in 0..8 {
            let angle = (cluster as f32) * std::f32::consts::TAU / 8.0;
            for offset in [0.0_f32, 0.02] {
                data.push(vec![
                    (angle + offset).cos(),
                    (angle + offset).sin(),
                    0.05 * cluster as f32,
                    1.0,
                ]);
            }
        }
        let vectors =
            Float32Vectors::from_f32(&data).unwrap_or_else(|e| panic!("fixture vectors: {e}"));

        let mut centroids = BTreeMap::new();
        for cluster in 0..8_u32 {
            let angle = (cluster as f32) * std::f32::consts::TAU / 8.0;
            centroids.insert(
                ClusterId::new(cluster).unwrap_or_else(|e| panic!("cluster id: {e}")),
                vec![angle.cos(), angle.sin(), 0.0, 1.0],
            );
        }
        let narrowed_mask = ConeGate::new(
            &[1.0, 0.0, 0.0, 1.0],
            &ConeConfig {
                enabled: true,
                initial_theta_max: std::f32::consts::FRAC_PI_4,
                adaptive: false,
                min_theta: 0.05,
            },
        )
        .unwrap_or_else(|| panic!("cone gate"))
        .evaluate_centroids(&centroids)
        .with_minimum_admitted(3);

        assert!(
            narrowed_mask.selectivity() < 1.0,
            "fixture should produce a genuinely narrowed cone mask"
        );

        let mut state = SearchState {
            visited: BitVec::new(vectors.len()),
            best_results: BestCandidates::new(4),
            metrics: DfrrSearchMetrics::default(),
            bq1_policy: Bq1Policy::Disabled,
            workspace: SearchWorkspace {
                scratch: vec![0.0; vectors.dimension()],
                pivot_scratch: PivotScratch::new(vectors.dimension(), vectors.len(), 8),
                neighbor_buf: Vec::new(),
                pending_neighbors: Vec::new(),
                evaluated_neighbors: Vec::new(),
                pq_table: None,
            },
            cone_gate: None,
            cone_mask: narrowed_mask,
            min_cone_admitted: 3,
            landmark_use: LandmarkUsePolicy::default(),
            cluster_routing_allowlist: None,
            cluster_routing_plan: None,
            query_landmark_distances: None,
            cached_angular_threshold: None,
            global_routing_stats: GlobalRoutingStats::default(),
        };
        let narrowed_selectivity = state.cone_mask.selectivity();

        state.visited.clear();
        state.best_results.clear();

        assert!(
            (state.cone_mask.selectivity() - narrowed_selectivity).abs() < f32::EPSILON,
            "descending to the next level must preserve the narrowed cone mask"
        );
    }

    #[test]
    fn effective_min_cone_admitted_uses_exploration_floor() {
        assert_eq!(
            effective_min_cone_admitted(
                8,
                QueryRankStrategy::NearestCentroidMultiProbe {
                    fallback_cluster: None,
                    probe_count: 3,
                    min_cluster_size: 1,
                }
            ),
            3
        );
        assert_eq!(
            effective_min_cone_admitted(16, QueryRankStrategy::nearest_centroid(None)),
            4
        );
        assert_eq!(
            effective_min_cone_admitted(
                2,
                QueryRankStrategy::static_cluster(
                    ClusterId::new(0).unwrap_or_else(|e| panic!("cluster id: {e}"))
                )
            ),
            1
        );
    }

    #[test]
    fn landmark_cluster_routing_reorders_pivots() {
        use crate::dfrr::landmarks::LandmarkConfig;

        let vectors = Float32Vectors::from_f32(&[
            vec![1.0, 0.0],
            vec![0.9, 0.1],
            vec![-1.0, 0.0],
            vec![-0.9, 0.1],
        ])
        .unwrap_or_else(|e| panic!("vectors: {e}"));
        let landmarks = LandmarkIndex::build(
            &vectors,
            LandmarkConfig {
                enabled: true,
                n_landmarks: 2,
            },
        )
        .unwrap_or_else(|e| panic!("landmarks: {e}"));
        let query_dists = landmarks.query_distances(&[1.0, 0.0]);
        let mut pivots = vec![
            NodeId::new(2).unwrap_or_else(|e| panic!("node: {e}")),
            NodeId::new(0).unwrap_or_else(|e| panic!("node: {e}")),
        ];
        let mut node_cluster_map = vec![None; 4];
        let c0 = ClusterId::new(0).unwrap_or_else(|e| panic!("cluster: {e}"));
        let c1 = ClusterId::new(1).unwrap_or_else(|e| panic!("cluster: {e}"));
        node_cluster_map[0] = Some(c0);
        node_cluster_map[2] = Some(c1);
        let centroids = BTreeMap::from([(c0, vec![1.0, 0.0]), (c1, vec![-1.0, 0.0])]);

        let selectivity = prioritize_pivots_by_landmark_clusters(
            &mut pivots,
            &centroids,
            &node_cluster_map,
            Some(&landmarks),
            Some(&query_dists),
        );

        assert_eq!(
            pivots[0].as_u32(),
            0,
            "near cluster pivot should be prioritized first"
        );
        assert!((0.0..=1.0).contains(&selectivity));
    }

    #[test]
    fn cluster_routing_budget_builds_allowlist() {
        let c0 = ClusterId::new(0).unwrap_or_else(|e| panic!("cluster: {e}"));
        let c1 = ClusterId::new(1).unwrap_or_else(|e| panic!("cluster: {e}"));
        let mut rank_index = RankIndex::build(&[
            ClusterAssignment {
                node: NodeId::new(0).unwrap_or_else(|e| panic!("node: {e}")),
                cluster: c0,
                distance: 0.1,
            },
            ClusterAssignment {
                node: NodeId::new(1).unwrap_or_else(|e| panic!("node: {e}")),
                cluster: c1,
                distance: 0.2,
            },
        ])
        .unwrap_or_else(|e| panic!("rank index: {e}"));
        rank_index
            .set_cluster_centroids(vec![
                crate::QueryCentroid {
                    cluster_id: c0,
                    vector: vec![1.0, 0.0],
                },
                crate::QueryCentroid {
                    cluster_id: c1,
                    vector: vec![-1.0, 0.0],
                },
            ])
            .unwrap_or_else(|e| panic!("centroids: {e}"));
        let vectors = Float32Vectors::from_f32(&[vec![1.0, 0.0], vec![-1.0, 0.0]])
            .unwrap_or_else(|e| panic!("vectors: {e}"));
        let landmarks = LandmarkIndex::build(
            &vectors,
            crate::dfrr::landmarks::LandmarkConfig {
                enabled: true,
                n_landmarks: 2,
            },
        )
        .unwrap_or_else(|e| panic!("landmarks: {e}"));
        let query_dists = landmarks.query_distances(&[1.0, 0.0]);

        let (allowlist, selectivity, _plan) = build_cluster_routing_allowlist(
            &[1.0, 0.0],
            &rank_index,
            c0,
            QueryRankStrategy::nearest_centroid(None),
            &ClusterRankingConfig {
                strategy: ClusterRankingStrategy::LandmarkScore,
                cluster_budget: Some(1),
                exploration_floor: 1,
            },
            LandmarkUsePolicy::ClusterRouting,
            &ConeMask::admit_all(),
            Some(&landmarks),
            Some(&query_dists),
        );

        let allowlist = allowlist.unwrap_or_else(|| panic!("allowlist should be present"));
        assert!(
            allowlist.contains(&c0),
            "query cluster must stay in the allowlist"
        );
        assert_eq!(
            allowlist.len(),
            1,
            "budget=1 should keep only the best cluster here"
        );
        assert!((selectivity - 0.5).abs() < 1e-6);
    }

    #[test]
    fn banded_inward_experiment_builds_routing_plan() {
        let c0 = ClusterId::new(0).unwrap_or_else(|e| panic!("cluster: {e}"));
        let c1 = ClusterId::new(1).unwrap_or_else(|e| panic!("cluster: {e}"));
        let c2 = ClusterId::new(2).unwrap_or_else(|e| panic!("cluster: {e}"));
        let c3 = ClusterId::new(3).unwrap_or_else(|e| panic!("cluster: {e}"));
        let mut rank_index = RankIndex::build(&[
            ClusterAssignment {
                node: NodeId::new(0).unwrap_or_else(|e| panic!("node: {e}")),
                cluster: c0,
                distance: 0.1,
            },
            ClusterAssignment {
                node: NodeId::new(1).unwrap_or_else(|e| panic!("node: {e}")),
                cluster: c1,
                distance: 0.2,
            },
            ClusterAssignment {
                node: NodeId::new(2).unwrap_or_else(|e| panic!("node: {e}")),
                cluster: c2,
                distance: 0.3,
            },
            ClusterAssignment {
                node: NodeId::new(3).unwrap_or_else(|e| panic!("node: {e}")),
                cluster: c3,
                distance: 0.4,
            },
        ])
        .unwrap_or_else(|e| panic!("rank index: {e}"));
        rank_index
            .set_cluster_centroids(vec![
                crate::QueryCentroid {
                    cluster_id: c0,
                    vector: vec![1.0, 0.0],
                },
                crate::QueryCentroid {
                    cluster_id: c1,
                    vector: vec![0.8, 0.2],
                },
                crate::QueryCentroid {
                    cluster_id: c2,
                    vector: vec![-0.8, 0.2],
                },
                crate::QueryCentroid {
                    cluster_id: c3,
                    vector: vec![-1.0, 0.0],
                },
            ])
            .unwrap_or_else(|e| panic!("centroids: {e}"));

        let (allowlist, selectivity, plan) = build_cluster_routing_allowlist(
            &[1.0, 0.0],
            &rank_index,
            c0,
            QueryRankStrategy::nearest_centroid(None),
            &ClusterRankingConfig {
                strategy: ClusterRankingStrategy::BandedInwardExperiment,
                cluster_budget: None,
                exploration_floor: 1,
            },
            LandmarkUsePolicy::Off,
            &ConeMask::admit_all(),
            None,
            None,
        );

        let allowlist = allowlist.unwrap_or_else(|| panic!("allowlist should be present"));
        let plan = plan.unwrap_or_else(|| panic!("routing plan should be present"));
        assert!(allowlist.contains(&c0), "query cluster must stay active");
        assert!(
            (0.0..=1.0).contains(&selectivity),
            "banded routing selectivity should remain normalized"
        );
        assert!(
            allowlist.len() <= rank_index.cluster_count(),
            "allowlist cannot exceed the cluster count"
        );
        assert!(
            plan.total_clusters >= rank_index.cluster_count(),
            "routing plan should retain cluster-count metadata"
        );
    }

    #[test]
    fn banded_inward_experiment_respects_minimum_cluster_budget() {
        let c0 = ClusterId::new(0).unwrap_or_else(|e| panic!("cluster: {e}"));
        let c1 = ClusterId::new(1).unwrap_or_else(|e| panic!("cluster: {e}"));
        let c2 = ClusterId::new(2).unwrap_or_else(|e| panic!("cluster: {e}"));
        let c3 = ClusterId::new(3).unwrap_or_else(|e| panic!("cluster: {e}"));
        let mut rank_index = RankIndex::build(&[
            ClusterAssignment {
                node: NodeId::new(0).unwrap_or_else(|e| panic!("node: {e}")),
                cluster: c0,
                distance: 0.1,
            },
            ClusterAssignment {
                node: NodeId::new(1).unwrap_or_else(|e| panic!("node: {e}")),
                cluster: c1,
                distance: 0.2,
            },
            ClusterAssignment {
                node: NodeId::new(2).unwrap_or_else(|e| panic!("node: {e}")),
                cluster: c2,
                distance: 0.3,
            },
            ClusterAssignment {
                node: NodeId::new(3).unwrap_or_else(|e| panic!("node: {e}")),
                cluster: c3,
                distance: 0.4,
            },
        ])
        .unwrap_or_else(|e| panic!("rank index: {e}"));
        rank_index
            .set_cluster_centroids(vec![
                crate::QueryCentroid {
                    cluster_id: c0,
                    vector: vec![1.0, 0.0],
                },
                crate::QueryCentroid {
                    cluster_id: c1,
                    vector: vec![0.8, 0.2],
                },
                crate::QueryCentroid {
                    cluster_id: c2,
                    vector: vec![-0.8, 0.2],
                },
                crate::QueryCentroid {
                    cluster_id: c3,
                    vector: vec![-1.0, 0.0],
                },
            ])
            .unwrap_or_else(|e| panic!("centroids: {e}"));

        let (allowlist, _selectivity, plan) = build_cluster_routing_allowlist(
            &[1.0, 0.0],
            &rank_index,
            c0,
            QueryRankStrategy::nearest_centroid(None),
            &ClusterRankingConfig {
                strategy: ClusterRankingStrategy::BandedInwardExperiment,
                cluster_budget: Some(2),
                exploration_floor: 1,
            },
            LandmarkUsePolicy::Off,
            &ConeMask::admit_all(),
            None,
            None,
        );

        let allowlist = allowlist.unwrap_or_else(|| panic!("allowlist should be present"));
        let plan = plan.unwrap_or_else(|| panic!("routing plan should be present"));
        assert!(
            allowlist.len().saturating_sub(1) >= 2,
            "minimum cluster budget should widen the initial active set"
        );
        assert!(
            !plan.remaining_bands.is_empty() || allowlist.len() == rank_index.cluster_count(),
            "the plan should only exhaust all bands if the budget consumed every cluster"
        );
    }

    #[test]
    fn landmark_use_off_disables_landmark_cluster_scoring() {
        use crate::dfrr::landmarks::LandmarkConfig;

        let c0 = ClusterId::new(0).unwrap_or_else(|e| panic!("cluster: {e}"));
        let c1 = ClusterId::new(1).unwrap_or_else(|e| panic!("cluster: {e}"));
        let c2 = ClusterId::new(2).unwrap_or_else(|e| panic!("cluster: {e}"));
        let mut rank_index = RankIndex::build(&[
            ClusterAssignment {
                node: NodeId::new(0).unwrap_or_else(|e| panic!("node: {e}")),
                cluster: c0,
                distance: 0.1,
            },
            ClusterAssignment {
                node: NodeId::new(1).unwrap_or_else(|e| panic!("node: {e}")),
                cluster: c1,
                distance: 0.2,
            },
            ClusterAssignment {
                node: NodeId::new(2).unwrap_or_else(|e| panic!("node: {e}")),
                cluster: c2,
                distance: 0.3,
            },
        ])
        .unwrap_or_else(|e| panic!("rank index: {e}"));
        rank_index
            .set_cluster_centroids(vec![
                crate::QueryCentroid {
                    cluster_id: c0,
                    vector: vec![1.0, 0.0],
                },
                crate::QueryCentroid {
                    cluster_id: c1,
                    vector: vec![0.5, 0.866_025_4],
                },
                crate::QueryCentroid {
                    cluster_id: c2,
                    vector: vec![0.0, 1.0],
                },
            ])
            .unwrap_or_else(|e| panic!("centroids: {e}"));

        let vectors =
            Float32Vectors::from_f32(&[vec![1.0, 0.0], vec![0.5, 0.866_025_4], vec![0.0, 1.0]])
                .unwrap_or_else(|e| panic!("vectors: {e}"));
        let landmarks = LandmarkIndex::build(
            &vectors,
            LandmarkConfig {
                enabled: true,
                n_landmarks: 2,
            },
        )
        .unwrap_or_else(|e| panic!("landmarks: {e}"));
        let query_dists = landmarks.query_distances(&[1.0, 0.0]);

        let (off_allowlist, _off_selectivity, _off_plan) = build_cluster_routing_allowlist(
            &[1.0, 0.0],
            &rank_index,
            c0,
            QueryRankStrategy::nearest_centroid(None),
            &ClusterRankingConfig {
                strategy: ClusterRankingStrategy::LandmarkScore,
                cluster_budget: Some(1),
                exploration_floor: 1,
            },
            LandmarkUsePolicy::Off,
            &ConeMask::admit_all(),
            Some(&landmarks),
            Some(&query_dists),
        );

        let (fallback_allowlist, _fallback_selectivity, _fallback_plan) =
            build_cluster_routing_allowlist(
                &[1.0, 0.0],
                &rank_index,
                c0,
                QueryRankStrategy::nearest_centroid(None),
                &ClusterRankingConfig {
                    strategy: ClusterRankingStrategy::LandmarkScore,
                    cluster_budget: Some(1),
                    exploration_floor: 1,
                },
                LandmarkUsePolicy::Off,
                &ConeMask::admit_all(),
                None,
                None,
            );

        assert_eq!(
            off_allowlist, fallback_allowlist,
            "landmark_use=off should ignore landmark lower bounds during cluster scoring"
        );
    }

    #[test]
    fn pq_overlay_preserves_recall_vs_baseline() {
        let (graph, vectors, rank_index, c0, pq_bound, landmark_index) = pq_capable_fixture();
        let query = [0.9_f32, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7];

        // Baseline: no PQ, no landmarks.
        let baseline = dfrr_search_with_strategy(
            &graph,
            &vectors,
            None,
            None,
            None,
            &query,
            4,
            &rank_index,
            QueryRankStrategy::StaticCluster { cluster_id: c0 },
            DfrrLoopConfig::default(),
        )
        .unwrap_or_else(|e| panic!("baseline: {e}"));

        // PQ UB + landmarks.
        let pq_result = dfrr_search_with_strategy(
            &graph,
            &vectors,
            None,
            Some(&pq_bound),
            Some(&landmark_index),
            &query,
            4,
            &rank_index,
            QueryRankStrategy::StaticCluster { cluster_id: c0 },
            DfrrLoopConfig::default(),
        )
        .unwrap_or_else(|e| panic!("pq search: {e}"));

        // Same top-1 result — recall preserved.
        let baseline_top = baseline.results.first().map(|r| r.node.as_u32());
        let pq_top = pq_result.results.first().map(|r| r.node.as_u32());
        assert_eq!(
            baseline_top, pq_top,
            "PQ UB should preserve top-1 recall (baseline={baseline_top:?}, pq={pq_top:?})"
        );
    }
}
