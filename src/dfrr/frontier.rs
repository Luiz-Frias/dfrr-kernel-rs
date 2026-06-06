//! Bucketed frontier with rank-percentile bands for DFRR search.
//!
//! Instead of a single priority queue ordered by raw distance, the DFRR frontier
//! uses **N rank-percentile buckets**. Each bucket holds candidates whose
//! percentile rank falls within a band (e.g., bucket 0 = 0–12.5%, bucket 1 =
//! 12.5–25%, etc. for 8 buckets).
//!
//! # Key operations
//!
//! - **`push`**: Convert raw distance to rank via `RankIndex`, assign to bucket.
//! - **`pull_small(k)`**: Drain up to k entries from the lowest non-empty bucket.
//! - **`median_split`**: Split oversized buckets at their rank midpoint.
//! - **`completeness`**: Mark a bucket complete when all its candidates are exhausted.
//!
//! # Design rationale
//!
//! Bucketed pulls avoid the `O(n log n)` cost of full priority-queue ordering.
//! Rank-based bands ensure cross-cluster comparability: candidates from different
//! clusters with the same percentile rank land in the same bucket, regardless of
//! their raw distance scale.

use crate::dfrr::rank::{ClusterId, RankIndex};

/// Floor for `min_ub` in EIG score denominator. Prevents division by zero
/// when a candidate is PQ-identical to the query (`min_ub = 0.0`).
/// Small enough (~1 billionth) to not shift scores for realistic distances
/// (cosine distances in practice are >= ~1e-4).
const EIG_MIN_UB_FLOOR: f64 = 1e-9;
use crate::errors::FrontierError;
use crate::types::NodeId;
use ordered_float::OrderedFloat;
use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};
use std::cmp::Reverse;
use std::collections::BinaryHeap;

/// Configuration for the bucketed frontier.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FrontierConfig {
    /// Number of rank-percentile buckets.
    pub bucket_count: usize,
    /// Maximum candidates to pull per `pull_small` call.
    pub pull_size: usize,
    /// Bucket size threshold that triggers `median_split`.
    pub split_threshold: usize,
    /// Whether to use CDF-quantile adaptive bucket widths (default: true).
    #[serde(default = "default_true")]
    pub adaptive_bucket_widths: bool,
    /// Whether to refine boundaries after first expansion pull (default: true).
    #[serde(default = "default_true")]
    pub refine_after_first_pull: bool,
    /// Pull selection policy (default: `RankMerge` — current behavior).
    #[serde(default)]
    pub pull_policy: PullPolicy,
    /// Hot-region boost factor for EIG-guided pull (default: 1.5).
    ///
    /// Buckets with high `recent_wins / total_pulls` ratio (= they're producing
    /// candidates that improve top-k) receive a multiplicative priority boost.
    /// A bucket with 50% win rate and boost=1.5 gets 1.75x pull priority.
    ///
    /// Set to 1.0 to disable hot-region boosting. Only effective when
    /// `pull_policy` is `EigGuided`.
    #[serde(default = "default_hot_region_boost")]
    pub hot_region_boost: f32,
}

const fn default_hot_region_boost() -> f32 {
    1.5
}

/// Policy for selecting which bucket to pull from in `pull_small`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PullPolicy {
    /// K-way merge: always pull the globally best-ranked candidate across all
    /// buckets. Current default behavior.
    #[default]
    RankMerge,
    /// EIG-guided: select the bucket with the highest Expected Information Gain
    /// score, then pull from that bucket. Concentrates compute where uncertainty
    /// is highest. Requires PQ UB overlay to be active for meaningful variance.
    EigGuided,
    /// Statistical gate: score buckets from rank, uncertainty, live mass,
    /// recent win rate, filter pass rate, and alpha-lane rate.
    StatisticalGate,
}

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct EmaStat {
    value: f64,
    initialized: bool,
}

impl EmaStat {
    pub(crate) fn update_with_alpha(&mut self, sample: f64, alpha: f64) {
        let clamped = sample.clamp(0.0, 1.0);
        let alpha = alpha.clamp(0.0, 1.0);
        if !self.initialized {
            self.value = clamped;
            self.initialized = true;
            return;
        }
        self.value = alpha.mul_add(clamped, (1.0 - alpha) * self.value);
    }

    #[must_use]
    pub(crate) const fn value_or(self, default: f64) -> f64 {
        if self.initialized {
            self.value
        } else {
            default
        }
    }
}

#[derive(Debug, Clone, Copy)]
/// Global query-level priors used to damp or trust local bucket gate scores.
pub struct RoutingGatePriors {
    /// Confidence in bucket-local productivity signals (`0.0..=1.0`).
    /// Low confidence falls back toward conservative rank-biased selection.
    pub confidence: f64,
    /// Signed recent-win bias for the statistical gate.
    /// `+1.0` reproduces the original "favor recent winners" behavior,
    /// `0.0` neutralizes the term, and `-1.0` flips it to favor buckets with
    /// the weakest recent win history.
    pub recent_win_bias: f64,
}

/// Per-bucket statistics for EIG-guided pull selection.
///
/// Tracks running variance of PQ UB distances, live candidate count, and
/// win/pull ratios. Updated incrementally on push — no recomputation needed.
///
/// `Copy` — these are 40 bytes of scalars, trivially copyable.
#[derive(Debug, Clone, Copy, Default)]
pub struct BucketStats {
    /// Minimum PQ UB distance in this bucket.
    pub min_ub: f32,
    /// Best rank currently observed in this bucket.
    pub min_rank: f32,
    /// Best routing-only calibrated percentile observed in this bucket.
    pub min_routing_rank: f32,
    /// Best candidate-level landmark lower bound observed in this bucket.
    pub min_candidate_lower_bound: f32,
    /// Best candidate-level exact PQ lower bound observed in this bucket.
    pub min_candidate_pq_lower_bound: f32,
    /// Running sum of UB distances (for mean computation).
    sum_ub: f64,
    /// Running sum of squared UB distances (for variance computation).
    sum_sq_ub: f64,
    /// Number of push operations that contributed to running stats.
    push_count: usize,
    /// Number of candidates pulled from this bucket.
    pub total_pulls: u32,
    /// Number of recent pulls that improved `best_true` (hot-region signal).
    pub recent_wins: u32,
    /// Number of candidates from this bucket that reached a structural/filter check.
    pub filter_checks: u32,
    /// Number of structurally checked candidates from this bucket that survived.
    pub filter_passes: u32,
    /// Number of BQ1 witness observations associated with this bucket.
    pub witness_total: u32,
    /// Number of positive BQ1 witness observations associated with this bucket.
    pub witness_positive: u32,
    /// Number of currently live alpha-lane entries in this bucket.
    pub live_alpha_count: usize,
    recent_win_rate_ema: EmaStat,
    filter_pass_rate_ema: EmaStat,
    witness_rate_ema: EmaStat,
}

impl BucketStats {
    /// Update running statistics with a new PQ UB distance observation.
    fn observe_entry(
        &mut self,
        ub_distance: f32,
        rank: f32,
        routing_rank: f32,
        candidate_lower_bound: f32,
        candidate_pq_lower_bound: f32,
        quality: FrontierQuality,
    ) {
        if !ub_distance.is_finite() {
            return;
        }
        let d = f64::from(ub_distance);
        self.sum_ub += d;
        self.sum_sq_ub = d.mul_add(d, self.sum_sq_ub);
        self.push_count += 1;
        if ub_distance < self.min_ub || self.push_count == 1 {
            self.min_ub = ub_distance;
        }
        if rank < self.min_rank || self.push_count == 1 {
            self.min_rank = rank;
        }
        if routing_rank < self.min_routing_rank || self.push_count == 1 {
            self.min_routing_rank = routing_rank;
        }
        if candidate_lower_bound < self.min_candidate_lower_bound || self.push_count == 1 {
            self.min_candidate_lower_bound = candidate_lower_bound;
        }
        if candidate_pq_lower_bound < self.min_candidate_pq_lower_bound || self.push_count == 1 {
            self.min_candidate_pq_lower_bound = candidate_pq_lower_bound;
        }
        if quality == FrontierQuality::Alpha {
            self.live_alpha_count += 1;
        }
    }

    fn note_live_removal(&mut self, quality: FrontierQuality) {
        if quality == FrontierQuality::Alpha {
            self.live_alpha_count = self.live_alpha_count.saturating_sub(1);
        }
    }

    /// Reset observation-derived UB statistics while preserving pull history.
    const fn reset_observations(&mut self) {
        self.min_ub = 0.0;
        self.min_rank = 0.0;
        self.min_routing_rank = 0.0;
        self.min_candidate_lower_bound = 0.0;
        self.min_candidate_pq_lower_bound = 0.0;
        self.sum_ub = 0.0;
        self.sum_sq_ub = 0.0;
        self.push_count = 0;
        self.live_alpha_count = 0;
    }

    /// Variance of observed UB distances: `E[X²] - E[X]²`.
    #[must_use]
    fn variance(&self) -> f64 {
        if self.push_count < 2 {
            return 0.0;
        }
        #[expect(
            clippy::cast_precision_loss,
            reason = "push_count is small relative to f64 precision"
        )]
        let n = self.push_count as f64;
        let mean = self.sum_ub / n;
        let mean_sq = self.sum_sq_ub / n;
        (-mean).mul_add(mean, mean_sq).max(0.0)
    }

    /// EIG score: high variance × large bucket × low `min_ub` = high information gain.
    ///
    /// This is the Rao-Blackwellized action selection from BED-LLM Primitive 3:
    /// pull from the bucket that teaches you the most about the frontier, not
    /// just the bucket with the lowest rank.
    #[must_use]
    fn eig_score(&self, live_count: usize) -> f64 {
        let variance = self.variance();
        #[expect(
            clippy::cast_precision_loss,
            reason = "live_count is small relative to f64 precision"
        )]
        let informativeness = variance * live_count as f64;
        let attractiveness = 1.0 / (f64::from(self.min_ub) + EIG_MIN_UB_FLOOR);
        informativeness * attractiveness
    }

    #[must_use]
    const fn recent_win_rate(&self) -> f64 {
        self.recent_win_rate_ema.value_or(0.0)
    }

    #[must_use]
    const fn filter_pass_rate(&self) -> f64 {
        self.filter_pass_rate_ema.value_or(1.0)
    }

    #[must_use]
    fn alpha_lane_rate(&self, live_count: usize) -> f64 {
        if live_count == 0 {
            return 0.0;
        }
        #[expect(
            clippy::cast_precision_loss,
            reason = "push counts are small relative to f64 precision"
        )]
        {
            self.live_alpha_count as f64 / live_count as f64
        }
    }

    #[must_use]
    const fn witness_rate(&self) -> f64 {
        self.witness_rate_ema.value_or(0.0)
    }

    fn record_pull(&mut self, improved: bool, alpha: f64) {
        self.total_pulls += 1;
        if improved {
            self.recent_wins += 1;
        }
        self.recent_win_rate_ema
            .update_with_alpha(if improved { 1.0 } else { 0.0 }, alpha);
    }

    fn record_filter_result(&mut self, passed: bool, alpha: f64) {
        self.filter_checks += 1;
        if passed {
            self.filter_passes += 1;
        }
        self.filter_pass_rate_ema
            .update_with_alpha(if passed { 1.0 } else { 0.0 }, alpha);
    }

    fn record_witness(&mut self, positive: bool, alpha: f64) {
        self.witness_total += 1;
        if positive {
            self.witness_positive += 1;
        }
        self.witness_rate_ema
            .update_with_alpha(if positive { 1.0 } else { 0.0 }, alpha);
    }

    #[must_use]
    fn statistical_gate_score(&self, live_count: usize, priors: RoutingGatePriors) -> f64 {
        #[expect(
            clippy::cast_precision_loss,
            reason = "live_count is small relative to f64 precision"
        )]
        let live_mass = live_count as f64;
        let rank_term = 1.0 / (f64::from(self.min_rank.max(1e-6_f32)));
        let routing_bonus = 1.0 + (1.0 - f64::from(self.min_routing_rank)).clamp(0.0, 1.0);
        let variance_term = self.witness_rate().mul_add(0.25, self.variance()) + 1e-6;
        let recent_win_term = priors
            .recent_win_bias
            .clamp(-1.0, 1.0)
            .mul_add(self.recent_win_rate() - 0.5, 1.0);
        let filter_term = 0.5 + self.filter_pass_rate();
        let alpha_term = 0.5 + self.alpha_lane_rate(live_count);
        let local_signal = rank_term
            * routing_bonus
            * variance_term
            * live_mass
            * recent_win_term.max(1e-6)
            * filter_term
            * alpha_term;
        let conservative_rank = rank_term * live_mass;
        priors
            .confidence
            .mul_add(local_signal, (1.0 - priors.confidence) * conservative_rank)
    }
}

fn rank_quality_confidence(min_rank: f32) -> f64 {
    1.0 - f64::from(min_rank.clamp(0.0, 1.0))
}

const fn default_true() -> bool {
    true
}

impl FrontierConfig {
    /// Validate configuration values.
    pub const fn validate(self) -> Result<(), FrontierError> {
        if self.bucket_count == 0 {
            return Err(FrontierError::InvalidBucketCount {
                count: self.bucket_count,
            });
        }
        if self.pull_size == 0 {
            return Err(FrontierError::InvalidPullSize {
                size: self.pull_size,
            });
        }
        if self.split_threshold == 0 {
            return Err(FrontierError::InvalidSplitThreshold {
                threshold: self.split_threshold,
            });
        }
        Ok(())
    }
}

impl Default for FrontierConfig {
    fn default() -> Self {
        Self {
            bucket_count: 8,
            pull_size: 4,
            split_threshold: 64,
            adaptive_bucket_widths: true,
            refine_after_first_pull: true,
            pull_policy: PullPolicy::default(),
            hot_region_boost: default_hot_region_boost(),
        }
    }
}

/// A single entry in the frontier.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrontierEntry {
    /// Node identifier.
    pub node: NodeId,
    /// Percentile rank (`0.0` = best, `1.0` = worst).
    pub rank: f32,
    /// Raw distance (preserved for tie-breaking and `best_true` tracking).
    pub raw_distance: f32,
    /// Routing-only calibrated percentile used for soft bucket scoring.
    pub routing_rank: f32,
    /// Candidate-level landmark lower bound in angular distance space.
    pub candidate_lower_bound: f32,
    /// Candidate-level exact PQ lower bound in cosine distance space.
    pub candidate_pq_lower_bound: f32,
    /// Whether `raw_distance` currently holds deferred PQ distance rather than
    /// true cosine distance.
    pub deferred_pq: bool,
    /// Within-bucket quality lane used to prioritize pulls.
    pub quality: FrontierQuality,
}

/// Within-bucket priority lane for frontier entries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Default)]
#[repr(u8)]
pub enum FrontierQuality {
    /// Strong binary agreement — pulled first inside a bucket.
    Alpha = 0,
    /// No BQ1-derived quality signal available; treated as soft-alpha fallback.
    #[default]
    Unclassified = 1,
    /// Medium agreement — kept in the bucket, but behind alpha entries.
    Beta = 2,
}

/// Heap-backed storage for one frontier bucket.
#[derive(Debug, Default)]
struct FrontierBucket {
    heap: BinaryHeap<Reverse<FrontierHeapEntry>>,
    live_len: usize,
    /// Running statistics for EIG-guided pull selection.
    stats: BucketStats,
}

impl FrontierBucket {
    fn push_heap_entry(&mut self, entry: FrontierHeapEntry) {
        self.heap.push(Reverse(entry));
    }

    fn pop_heap_entry(&mut self) -> Option<FrontierHeapEntry> {
        self.heap.pop().map(|entry| entry.0)
    }

    fn peek_heap_entry(&self) -> Option<&FrontierHeapEntry> {
        self.heap.peek().map(|entry| &entry.0)
    }

    const fn len(&self) -> usize {
        self.live_len
    }

    const fn is_empty(&self) -> bool {
        self.live_len == 0
    }

    fn stale_len(&self) -> usize {
        self.heap.len().saturating_sub(self.live_len)
    }
}

/// Heap entry for deterministic per-bucket ordering.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct FrontierHeapEntry {
    quality: FrontierQuality,
    rank: OrderedFloat<f32>,
    routing_rank: OrderedFloat<f32>,
    candidate_lower_bound: OrderedFloat<f32>,
    candidate_pq_lower_bound: OrderedFloat<f32>,
    deferred_pq: bool,
    node: NodeId,
    raw_distance: OrderedFloat<f32>,
    generation: u64,
}

impl FrontierHeapEntry {
    const fn new(
        node: NodeId,
        rank: f32,
        routing_rank: f32,
        candidate_lower_bound: f32,
        candidate_pq_lower_bound: f32,
        deferred_pq: bool,
        raw_distance: f32,
        quality: FrontierQuality,
        generation: u64,
    ) -> Self {
        Self {
            quality,
            rank: OrderedFloat(rank),
            routing_rank: OrderedFloat(routing_rank),
            candidate_lower_bound: OrderedFloat(candidate_lower_bound),
            candidate_pq_lower_bound: OrderedFloat(candidate_pq_lower_bound),
            deferred_pq,
            node,
            raw_distance: OrderedFloat(raw_distance),
            generation,
        }
    }

    fn into_frontier_entry(self) -> FrontierEntry {
        FrontierEntry {
            node: self.node,
            rank: self.rank.into_inner(),
            raw_distance: self.raw_distance.into_inner(),
            routing_rank: self.routing_rank.into_inner(),
            candidate_lower_bound: self.candidate_lower_bound.into_inner(),
            candidate_pq_lower_bound: self.candidate_pq_lower_bound.into_inner(),
            deferred_pq: self.deferred_pq,
            quality: self.quality,
        }
    }
}

impl Ord for FrontierHeapEntry {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.quality
            .cmp(&other.quality)
            .then_with(|| self.rank.cmp(&other.rank))
            .then_with(|| self.node.cmp(&other.node))
            .then_with(|| self.raw_distance.cmp(&other.raw_distance))
            .then_with(|| self.generation.cmp(&other.generation))
    }
}

impl PartialOrd for FrontierHeapEntry {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

/// Latest live slot for a node currently tracked by the frontier.
#[derive(Debug, Clone, Copy)]
struct FrontierSlot {
    bucket_idx: usize,
    generation: u64,
    quality: FrontierQuality,
    rank: OrderedFloat<f32>,
    routing_rank: OrderedFloat<f32>,
    candidate_lower_bound: OrderedFloat<f32>,
    candidate_pq_lower_bound: OrderedFloat<f32>,
    deferred_pq: bool,
    raw_distance: OrderedFloat<f32>,
}

type SlotSnapshotEntry = (NodeId, FrontierQuality, f32, f32, f32, f32, bool, f32, u64);

/// Bucketed frontier for DFRR search with rank-percentile bands.
#[derive(Debug)]
pub struct BucketedFrontier {
    /// Configuration.
    config: FrontierConfig,
    /// Buckets: each is a min-heap ordered by quality lane, then rank, then node id.
    buckets: Vec<FrontierBucket>,
    /// Whether each bucket is marked complete.
    complete: Vec<bool>,
    /// Latest live slot per node for dedupe + lazy invalidation.
    slots: FxHashMap<NodeId, FrontierSlot>,
    /// Monotonic generation counter for slot replacement.
    next_generation: u64,
    /// Optional adaptive bucket boundaries (ascending rank thresholds).
    /// When set, `rank_to_bucket` uses `partition_point` binary search
    /// instead of uniform linear mapping.
    boundaries: Option<Vec<f32>>,
    /// Reused staging buffer for `median_split` live entry extraction.
    split_scratch: Vec<FrontierHeapEntry>,
}

/// Entries pulled from one scored frontier bucket during a multibucket step.
#[derive(Debug, Clone)]
pub struct BucketPullBatch {
    /// Source bucket index in the frontier at pull time.
    pub bucket_idx: usize,
    /// Entries drained from that bucket for the current expansion step.
    pub entries: Vec<FrontierEntry>,
}

impl BucketedFrontier {
    const fn next_generation(&mut self) -> u64 {
        let generation = self.next_generation;
        self.next_generation = self.next_generation.wrapping_add(1);
        if self.next_generation == 0 {
            self.next_generation = 1;
        }
        generation
    }

    fn install_live_entry(&mut self, bucket_idx: usize, entry: FrontierHeapEntry) {
        if let Some(bucket) = self.buckets.get_mut(bucket_idx) {
            bucket.push_heap_entry(entry);
            bucket.live_len += 1;
            bucket.stats.observe_entry(
                entry.raw_distance.into_inner(),
                entry.rank.into_inner(),
                entry.routing_rank.into_inner(),
                entry.candidate_lower_bound.into_inner(),
                entry.candidate_pq_lower_bound.into_inner(),
                entry.quality,
            );
        }
    }

    /// Create a new empty frontier with the given configuration.
    ///
    /// # Errors
    ///
    /// Returns `FrontierError` if configuration is invalid.
    pub fn new(config: FrontierConfig) -> Result<Self, FrontierError> {
        config.validate()?;
        let bucket_count = config.bucket_count;
        Ok(Self {
            config,
            buckets: (0..bucket_count)
                .map(|_| FrontierBucket::default())
                .collect(),
            complete: vec![false; bucket_count],
            slots: FxHashMap::default(),
            next_generation: 1,
            boundaries: None,
            split_scratch: Vec::new(),
        })
    }

    /// Push a candidate into the frontier.
    ///
    /// Converts `raw_distance` to a percentile rank via `rank_index`, then
    /// assigns the entry to the appropriate bucket.
    pub fn push(
        &mut self,
        node: NodeId,
        raw_distance: f32,
        cluster_id: ClusterId,
        rank_index: &RankIndex,
    ) -> Result<(), FrontierError> {
        let rank = rank_index.percentile_rank(cluster_id, raw_distance)?;
        self.push_with_rank(node, raw_distance, rank);
        Ok(())
    }

    /// Push a candidate with a precomputed rank (bypasses `RankIndex` lookup).
    ///
    /// Useful when the rank has already been computed or when testing.
    pub fn push_with_rank(&mut self, node: NodeId, raw_distance: f32, rank: f32) {
        self.push_with_rank_and_quality(
            node,
            raw_distance,
            rank,
            rank.clamp(0.0, 1.0),
            0.0,
            0.0,
            FrontierQuality::Unclassified,
        );
    }

    /// Push a candidate with a precomputed rank and quality lane.
    pub fn push_with_rank_and_quality(
        &mut self,
        node: NodeId,
        raw_distance: f32,
        rank: f32,
        routing_rank: f32,
        candidate_lower_bound: f32,
        candidate_pq_lower_bound: f32,
        quality: FrontierQuality,
    ) {
        self.push_with_rank_and_quality_source(
            node,
            raw_distance,
            rank,
            routing_rank,
            candidate_lower_bound,
            candidate_pq_lower_bound,
            false,
            quality,
        );
    }

    /// Push a candidate with a precomputed rank, quality lane, and explicit
    /// indication of whether the stored distance is deferred PQ distance.
    pub fn push_with_rank_and_quality_source(
        &mut self,
        node: NodeId,
        raw_distance: f32,
        rank: f32,
        routing_rank: f32,
        candidate_lower_bound: f32,
        candidate_pq_lower_bound: f32,
        deferred_pq: bool,
        quality: FrontierQuality,
    ) {
        use std::collections::hash_map::Entry;

        let bucket_idx = self.rank_to_bucket(rank);
        if self.complete.get(bucket_idx).copied().unwrap_or(true) {
            return;
        }
        let rank_ord = OrderedFloat(rank);
        let distance_ord = OrderedFloat(raw_distance);
        let generation = self.next_generation();

        // Single hash lookup via entry API (replaces two lookups: get + insert).
        match self.slots.entry(node) {
            Entry::Occupied(mut occ) => {
                let existing = occ.get();
                let improves = quality < existing.quality
                    || (quality == existing.quality
                        && (rank_ord < existing.rank
                            || (rank_ord == existing.rank
                                && distance_ord < existing.raw_distance)));
                if !improves {
                    return;
                }
                // Decrement old bucket's live count (old heap entry becomes stale).
                if let Some(bucket) = self.buckets.get_mut(existing.bucket_idx) {
                    bucket.live_len = bucket.live_len.saturating_sub(1);
                    bucket.stats.note_live_removal(existing.quality);
                }

                // Update slot in place.
                *occ.get_mut() = FrontierSlot {
                    bucket_idx,
                    generation,
                    quality,
                    rank: rank_ord,
                    routing_rank: OrderedFloat(routing_rank),
                    candidate_lower_bound: OrderedFloat(candidate_lower_bound),
                    candidate_pq_lower_bound: OrderedFloat(candidate_pq_lower_bound),
                    deferred_pq,
                    raw_distance: distance_ord,
                };

                self.install_live_entry(
                    bucket_idx,
                    FrontierHeapEntry::new(
                        node,
                        rank,
                        routing_rank,
                        candidate_lower_bound,
                        candidate_pq_lower_bound,
                        deferred_pq,
                        raw_distance,
                        quality,
                        generation,
                    ),
                );
            },
            Entry::Vacant(vac) => {
                vac.insert(FrontierSlot {
                    bucket_idx,
                    generation,
                    quality,
                    rank: rank_ord,
                    routing_rank: OrderedFloat(routing_rank),
                    candidate_lower_bound: OrderedFloat(candidate_lower_bound),
                    candidate_pq_lower_bound: OrderedFloat(candidate_pq_lower_bound),
                    deferred_pq,
                    raw_distance: distance_ord,
                });

                self.install_live_entry(
                    bucket_idx,
                    FrontierHeapEntry::new(
                        node,
                        rank,
                        routing_rank,
                        candidate_lower_bound,
                        candidate_pq_lower_bound,
                        deferred_pq,
                        raw_distance,
                        quality,
                        generation,
                    ),
                );
            },
        }
    }

    /// Record a "win" for a bucket — the pulled candidate improved `best_true`.
    /// Used by hot-region boosting (B5) to prioritize productive buckets.
    pub fn record_win(&mut self, bucket_idx: usize) {
        if let Some(bucket) = self.buckets.get_mut(bucket_idx) {
            bucket.stats.recent_wins += 1;
        }
    }

    /// Record the outcome of a pull for a source bucket.
    pub fn record_pull_result(&mut self, bucket_idx: usize, improved: bool, alpha: f64) {
        if let Some(bucket) = self.buckets.get_mut(bucket_idx) {
            bucket.stats.record_pull(improved, alpha);
        }
    }

    /// Record whether a source bucket's candidate survived routing/filter checks.
    pub fn record_filter_result(&mut self, bucket_idx: usize, passed: bool, alpha: f64) {
        if let Some(bucket) = self.buckets.get_mut(bucket_idx) {
            bucket.stats.record_filter_result(passed, alpha);
        }
    }

    /// Record a probabilistic witness signal for a source bucket.
    pub fn record_witness(&mut self, bucket_idx: usize, positive: bool, alpha: f64) {
        if let Some(bucket) = self.buckets.get_mut(bucket_idx) {
            bucket.stats.record_witness(positive, alpha);
        }
    }

    /// Access per-bucket statistics (read-only, for metrics/diagnostics).
    #[must_use]
    pub fn bucket_stats(&self, bucket_idx: usize) -> Option<&BucketStats> {
        self.buckets.get(bucket_idx).map(|b| &b.stats)
    }

    fn is_entry_live_for_bucket(&self, bucket_idx: usize, entry: &FrontierHeapEntry) -> bool {
        self.slots.get(&entry.node).is_some_and(|slot| {
            slot.bucket_idx == bucket_idx && slot.generation == entry.generation
        })
    }

    fn discard_stale_heads(&mut self, bucket_idx: usize) {
        loop {
            let stale_head = self
                .buckets
                .get(bucket_idx)
                .and_then(FrontierBucket::peek_heap_entry)
                .is_some_and(|entry| !self.is_entry_live_for_bucket(bucket_idx, entry));
            if !stale_head {
                break;
            }
            if let Some(bucket) = self.buckets.get_mut(bucket_idx) {
                let _ = bucket.pop_heap_entry();
            }
        }
    }

    fn pop_smallest_live(&mut self, bucket_idx: usize) -> Option<FrontierEntry> {
        loop {
            self.discard_stale_heads(bucket_idx);
            let popped = self
                .buckets
                .get_mut(bucket_idx)
                .and_then(FrontierBucket::pop_heap_entry);
            let entry = popped?;
            if self.is_entry_live_for_bucket(bucket_idx, &entry) {
                let _ = self.slots.remove(&entry.node);
                if let Some(bucket) = self.buckets.get_mut(bucket_idx) {
                    bucket.live_len = bucket.live_len.saturating_sub(1);
                    bucket.stats.note_live_removal(entry.quality);
                }
                return Some(entry.into_frontier_entry());
            }
        }
    }

    fn peek_smallest_live_rank(&mut self, bucket_idx: usize) -> Option<f32> {
        self.discard_stale_heads(bucket_idx);
        self.buckets
            .get(bucket_idx)
            .and_then(FrontierBucket::peek_heap_entry)
            .map(|entry| entry.rank.into_inner())
    }

    /// Peek at the smallest live entry in a bucket (full entry, not just rank).
    ///
    /// Discards stale heads first, then returns a copy of the current head.
    fn peek_smallest_live_entry(&mut self, bucket_idx: usize) -> Option<FrontierHeapEntry> {
        self.discard_stale_heads(bucket_idx);
        self.buckets
            .get(bucket_idx)
            .and_then(FrontierBucket::peek_heap_entry)
            .copied()
    }

    fn clear_bucket(&mut self, bucket_idx: usize) {
        loop {
            let popped = self
                .buckets
                .get_mut(bucket_idx)
                .and_then(FrontierBucket::pop_heap_entry);
            let Some(entry) = popped else {
                break;
            };
            if self.is_entry_live_for_bucket(bucket_idx, &entry) {
                let _ = self.slots.remove(&entry.node);
                if let Some(bucket) = self.buckets.get_mut(bucket_idx) {
                    bucket.stats.note_live_removal(entry.quality);
                }
            }
        }
        if let Some(bucket) = self.buckets.get_mut(bucket_idx) {
            bucket.live_len = 0;
        }
    }

    fn compact_bucket_if_needed(&mut self, bucket_idx: usize) {
        const MIN_STALE_TO_COMPACT: usize = 64;

        let should_compact = self.buckets.get(bucket_idx).is_some_and(|bucket| {
            let stale = bucket.stale_len();
            stale >= MIN_STALE_TO_COMPACT && stale > bucket.live_len
        });
        if !should_compact {
            return;
        }

        let mut live_entries = Vec::new();
        loop {
            let popped = self
                .buckets
                .get_mut(bucket_idx)
                .and_then(FrontierBucket::pop_heap_entry);
            let Some(entry) = popped else {
                break;
            };
            if self.is_entry_live_for_bucket(bucket_idx, &entry) {
                live_entries.push(entry);
            }
        }

        if let Some(bucket) = self.buckets.get_mut(bucket_idx) {
            bucket.live_len = 0;
            bucket.stats.reset_observations();
            bucket.heap.reserve(live_entries.len());
            for entry in live_entries {
                bucket.push_heap_entry(entry);
                bucket.live_len += 1;
                bucket.stats.observe_entry(
                    entry.raw_distance.into_inner(),
                    entry.rank.into_inner(),
                    entry.routing_rank.into_inner(),
                    entry.candidate_lower_bound.into_inner(),
                    entry.candidate_pq_lower_bound.into_inner(),
                    entry.quality,
                );
            }
        }
    }

    fn shift_slots_after_insert(&mut self, inserted_idx: usize) {
        for slot in self.slots.values_mut() {
            if slot.bucket_idx >= inserted_idx {
                slot.bucket_idx += 1;
            }
        }
    }

    fn requeue_live_entry(&mut self, bucket_idx: usize, entry: FrontierHeapEntry) {
        if let Some(slot) = self.slots.get_mut(&entry.node)
            && slot.generation == entry.generation
        {
            slot.bucket_idx = bucket_idx;
            slot.quality = entry.quality;
            slot.routing_rank = entry.routing_rank;
            slot.candidate_lower_bound = entry.candidate_lower_bound;
            slot.candidate_pq_lower_bound = entry.candidate_pq_lower_bound;
        }
        if let Some(bucket) = self.buckets.get_mut(bucket_idx) {
            // Update EIG stats for the destination bucket so split-off buckets
            // have accurate variance/min_ub and remain selectable by pull_small_eig.
            bucket.push_heap_entry(entry);
            bucket.live_len += 1;
            bucket.stats.observe_entry(
                entry.raw_distance.into_inner(),
                entry.rank.into_inner(),
                entry.routing_rank.into_inner(),
                entry.candidate_lower_bound.into_inner(),
                entry.candidate_pq_lower_bound.into_inner(),
                entry.quality,
            );
        }
    }

    /// Pull up to `k` candidates with the globally best rank across all
    /// active buckets.
    // TODO: downgrade visibility to `pub(crate)` once all external tests/
    // benches migrate to `pull_small_for_policy`. `pull_small` is a legacy
    // convenience shim kept `pub` only for existing test call sites.
    /// Uses a k-way merge via loser tree to always select the globally
    /// best-ranked candidate regardless of which bucket it resides in.
    /// Returns candidates ordered by rank (best first). If `k` is 0, uses
    /// the configured `pull_size`.
    ///
    /// # Policy dispatch
    ///
    /// Handles [`PullPolicy::EigGuided`] and [`PullPolicy::RankMerge`] only.
    /// [`PullPolicy::StatisticalGate`] requires config-threaded
    /// [`RoutingGatePriors`] and MUST be dispatched via
    /// [`Self::pull_small_for_policy`] (preferred) or
    /// [`Self::pull_small_statistical`] / [`Self::pull_small_statistical_bands`]
    /// directly. Calling this method under `StatisticalGate` would silently
    /// downgrade to rank-merge, producing phase-mismatched pulls across
    /// primary/descent/secondary expansion. This method therefore returns
    /// an empty pull batch under `StatisticalGate` so the failure is observable
    /// (empty batch triggers loop exit + metric drop rather than silent drift).
    pub fn pull_small(&mut self, k: usize) -> Vec<FrontierEntry> {
        let pull_count = if k == 0 { self.config.pull_size } else { k };

        match self.config.pull_policy {
            PullPolicy::EigGuided => self.pull_small_eig(pull_count),
            PullPolicy::RankMerge => self.pull_small_rank_merge(pull_count),
            // StatisticalGate requires priors; return empty so callers that
            // forgot the dispatch see a visible failure (loop exit + zero
            // pulls in metrics) instead of a silent rank-merge downgrade.
            PullPolicy::StatisticalGate => Vec::new(),
        }
    }

    /// Policy-aware pull dispatch. Centralises the match on
    /// [`PullPolicy`] so all expansion phases (primary, descent, secondary)
    /// use the same decision logic and priors flow.
    ///
    /// Callers MUST supply [`RoutingGatePriors`] derived from
    /// `GlobalRoutingStats::priors(config)` — the priors are only consulted
    /// under [`PullPolicy::StatisticalGate`] but are taken unconditionally so
    /// the type system enforces the invariant.
    ///
    /// If `k == 0`, uses the configured `pull_size`.
    pub fn pull_small_for_policy(
        &mut self,
        k: usize,
        priors: RoutingGatePriors,
    ) -> Vec<FrontierEntry> {
        let pull_count = if k == 0 { self.config.pull_size } else { k };
        match self.config.pull_policy {
            PullPolicy::EigGuided => self.pull_small_eig(pull_count),
            PullPolicy::RankMerge => self.pull_small_rank_merge(pull_count),
            PullPolicy::StatisticalGate => self.pull_small_statistical(pull_count, priors),
        }
    }

    /// Pull up to `k` candidates with the globally best rank across all active
    /// buckets, bypassing policy-specific bucket selection.
    pub fn pull_small_rank_merge(&mut self, k: usize) -> Vec<FrontierEntry> {
        let pull_count = if k == 0 { self.config.pull_size } else { k };

        // Collect heads from all active (non-complete, non-empty) buckets.
        let mut streams: Vec<(usize, FrontierHeapEntry)> = Vec::new();
        for idx in 0..self.buckets.len() {
            let is_complete = self.complete.get(idx).copied().unwrap_or(true);
            let is_empty = self.buckets.get(idx).is_none_or(FrontierBucket::is_empty);
            if is_complete || is_empty {
                continue;
            }
            if let Some(head) = self.peek_smallest_live_entry(idx) {
                streams.push((idx, head));
            }
        }

        if streams.is_empty() {
            return Vec::new();
        }

        // Single active bucket: skip loser tree overhead.
        if let [(bucket_idx, _)] = streams.as_slice() {
            let bucket_idx = *bucket_idx;
            let mut pulled = Vec::with_capacity(pull_count);
            for _ in 0..pull_count {
                if let Some(entry) = self.pop_smallest_live(bucket_idx) {
                    pulled.push(entry);
                } else {
                    break;
                }
            }
            self.compact_bucket_if_needed(bucket_idx);
            return pulled;
        }

        // K-way merge via loser tree.
        let mut tree = LoserTree::new(streams);
        let mut pulled = Vec::with_capacity(pull_count);

        while pulled.len() < pull_count {
            let Some((stream_idx, _)) = tree.winner() else {
                break;
            };
            let bucket_idx = tree.bucket_index(stream_idx);

            if let Some(entry) = self.pop_smallest_live(bucket_idx) {
                pulled.push(entry);
            }

            // Advance: peek next live entry from the same bucket.
            let next_head = self.peek_smallest_live_entry(bucket_idx);
            tree.advance(stream_idx, next_head);
        }

        // Compact buckets that accumulated stale entries during the merge.
        for idx in 0..self.buckets.len() {
            self.compact_bucket_if_needed(idx);
        }

        pulled
    }

    /// Check if any non-complete bucket exceeds the split threshold.
    #[must_use]
    /// EIG-guided pull: select the bucket with highest information gain score,
    /// then pull `k` candidates from that bucket only.
    ///
    /// EIG score = variance × `live_count` / (`min_ub` + ε). High variance + large
    /// bucket + low `min_ub` = high information gain. This is the Rao-Blackwellized
    /// action selection from BED-LLM Primitive 3.
    fn pull_small_eig(&mut self, k: usize) -> Vec<FrontierEntry> {
        // Find the active bucket with the highest EIG score.
        let mut best_idx: Option<usize> = None;
        let mut best_score = f64::NEG_INFINITY;

        for idx in 0..self.buckets.len() {
            let is_complete = self.complete.get(idx).copied().unwrap_or(true);
            if is_complete {
                continue;
            }
            let Some(bucket) = self.buckets.get(idx) else {
                continue;
            };
            if bucket.is_empty() {
                continue;
            }
            let base_score = bucket.stats.eig_score(bucket.live_len);
            // Hot-region boost: buckets with high win rate get priority.
            // win_rate ∈ [0, 1], boost = 1 + win_rate × hot_region_boost.
            // Cold buckets (win_rate=0) get boost=1.0 (neutral).
            let win_rate = if bucket.stats.total_pulls > 0 {
                f64::from(bucket.stats.recent_wins) / f64::from(bucket.stats.total_pulls)
            } else {
                0.0
            };
            // Formula: 1.0 + win_rate × (boost - 1.0). When boost=1.0 → neutral
            // (multiplier=1.0 for all win rates). When boost=1.5, a 100% win rate
            // gives 1.5× priority.
            let hot_boost = 1.0 + win_rate * (f64::from(self.config.hot_region_boost) - 1.0);
            let score = base_score * hot_boost;
            if score > best_score {
                best_score = score;
                best_idx = Some(idx);
            }
        }

        let Some(bucket_idx) = best_idx else {
            return Vec::new();
        };

        // Pull from the winning bucket.
        let mut pulled = Vec::with_capacity(k);
        for _ in 0..k {
            if let Some(entry) = self.pop_smallest_live(bucket_idx) {
                pulled.push(entry);
            } else {
                break;
            }
        }
        self.compact_bucket_if_needed(bucket_idx);
        pulled
    }

    /// Statistical gate pull: score buckets by current composition plus
    /// source-productivity priors, then pull only from the best bucket.
    pub fn pull_small_statistical(
        &mut self,
        k: usize,
        priors: RoutingGatePriors,
    ) -> Vec<FrontierEntry> {
        let mut batches = self.pull_small_statistical_bands(k, 1, priors);
        batches.pop().map_or_else(Vec::new, |batch| batch.entries)
    }

    /// Statistical gate pull across the top-scoring buckets.
    ///
    /// Returns up to `k` entries total, round-robin pulled from the
    /// `bucket_fanout` highest-scoring active buckets.
    pub fn pull_small_statistical_bands(
        &mut self,
        k: usize,
        bucket_fanout: usize,
        priors: RoutingGatePriors,
    ) -> Vec<BucketPullBatch> {
        let mut scored_buckets = Vec::new();
        for idx in 0..self.buckets.len() {
            let is_complete = self.complete.get(idx).copied().unwrap_or(true);
            if is_complete {
                continue;
            }
            let Some(min_rank) = self.peek_smallest_live_rank(idx) else {
                continue;
            };
            let Some(bucket) = self.buckets.get(idx) else {
                continue;
            };
            if bucket.is_empty() {
                continue;
            }
            let score = bucket.stats.statistical_gate_score(
                bucket.live_len,
                RoutingGatePriors {
                    confidence: priors.confidence * rank_quality_confidence(min_rank),
                    recent_win_bias: priors.recent_win_bias,
                },
            );
            scored_buckets.push((idx, score));
        }

        scored_buckets.sort_by(|left, right| {
            right
                .1
                .total_cmp(&left.1)
                .then_with(|| left.0.cmp(&right.0))
        });

        let ranked_bucket_indices: Vec<usize> =
            scored_buckets.into_iter().map(|(idx, _)| idx).collect();
        if ranked_bucket_indices.is_empty() {
            return Vec::new();
        }

        let initial_fanout = bucket_fanout.max(1).min(ranked_bucket_indices.len());
        let mut batches: Vec<BucketPullBatch> = ranked_bucket_indices
            .iter()
            .take(initial_fanout)
            .copied()
            .map(|bucket_idx| BucketPullBatch {
                bucket_idx,
                entries: Vec::new(),
            })
            .collect();
        let mut active_batch_indices: Vec<usize> = (0..batches.len()).collect();
        let mut next_ranked_bucket = initial_fanout;
        let mut compact_candidates: Vec<usize> = ranked_bucket_indices
            .iter()
            .take(initial_fanout)
            .copied()
            .collect();

        let mut total_pulled = 0_usize;
        while total_pulled < k && !active_batch_indices.is_empty() {
            let mut next_active = Vec::new();
            let mut progressed = false;
            for batch_idx in active_batch_indices {
                if total_pulled >= k {
                    break;
                }
                let Some(batch) = batches.get_mut(batch_idx) else {
                    continue;
                };
                if let Some(entry) = self.pop_smallest_live(batch.bucket_idx) {
                    batch.entries.push(entry);
                    total_pulled += 1;
                    progressed = true;
                    next_active.push(batch_idx);
                    continue;
                }

                self.compact_bucket_if_needed(batch.bucket_idx);
                if let Some(&stolen_bucket_idx) = ranked_bucket_indices.get(next_ranked_bucket) {
                    next_ranked_bucket = next_ranked_bucket.saturating_add(1);
                    compact_candidates.push(stolen_bucket_idx);
                    batches.push(BucketPullBatch {
                        bucket_idx: stolen_bucket_idx,
                        entries: Vec::new(),
                    });
                    next_active.push(batches.len() - 1);
                }
            }

            if !progressed && next_active.is_empty() {
                break;
            }
            active_batch_indices = next_active;
        }

        compact_candidates.sort_unstable();
        compact_candidates.dedup();
        for bucket_idx in compact_candidates {
            self.compact_bucket_if_needed(bucket_idx);
        }

        batches.retain(|batch| !batch.entries.is_empty());
        batches
    }

    /// Check if any non-complete bucket exceeds the split threshold.
    #[must_use]
    pub fn too_big(&self) -> bool {
        self.buckets.iter().enumerate().any(|(idx, bucket)| {
            let is_complete = self.complete.get(idx).copied().unwrap_or(true);
            !is_complete && bucket.len() > self.config.split_threshold
        })
    }

    /// Split oversized buckets at their rank midpoint.
    ///
    /// For each bucket exceeding the split threshold, entries above the median
    /// rank are moved to the next bucket. If the bucket is already the last,
    /// a new bucket is appended.
    pub fn median_split(&mut self) {
        let bucket_count = self.buckets.len();
        let mut split_scratch = std::mem::take(&mut self.split_scratch);

        for idx in 0..bucket_count {
            split_scratch.clear();
            let is_complete = self.complete.get(idx).copied().unwrap_or(true);
            let too_large = self
                .buckets
                .get(idx)
                .is_some_and(|bucket| bucket.len() > self.config.split_threshold);

            if is_complete || !too_large {
                continue;
            }

            loop {
                let popped = self
                    .buckets
                    .get_mut(idx)
                    .and_then(FrontierBucket::pop_heap_entry);
                let Some(entry) = popped else {
                    break;
                };
                if self.is_entry_live_for_bucket(idx, &entry) {
                    split_scratch.push(entry);
                }
            }
            if let Some(bucket) = self.buckets.get_mut(idx) {
                bucket.live_len = 0;
                bucket.stats.reset_observations();
            }

            if split_scratch.len() <= self.config.split_threshold {
                for &entry in &split_scratch {
                    self.requeue_live_entry(idx, entry);
                }
                continue;
            }

            split_scratch.sort_by(|left, right| {
                left.rank
                    .cmp(&right.rank)
                    .then_with(|| left.node.cmp(&right.node))
                    .then_with(|| left.raw_distance.cmp(&right.raw_distance))
            });
            let split_at = split_scratch.len() / 2;

            let mut target_idx = idx + 1;
            while target_idx < self.buckets.len()
                && self.complete.get(target_idx).copied().unwrap_or(false)
            {
                target_idx += 1;
            }

            if target_idx >= self.buckets.len() {
                self.buckets.insert(target_idx, FrontierBucket::default());
                self.complete.insert(target_idx, false);
                self.shift_slots_after_insert(target_idx);
            }

            let target_complete = self.complete.get(target_idx).copied().unwrap_or(true);
            if target_complete {
                for &entry in &split_scratch {
                    self.requeue_live_entry(idx, entry);
                }
                continue;
            }

            for &entry in split_scratch.iter().take(split_at) {
                self.requeue_live_entry(idx, entry);
            }
            for &entry in split_scratch.iter().skip(split_at) {
                self.requeue_live_entry(target_idx, entry);
            }
        }

        split_scratch.clear();
        self.split_scratch = split_scratch;
    }

    /// Mark a bucket as complete (all candidates in that rank band exhausted).
    ///
    /// Complete buckets are skipped by `pull_small`.
    pub fn mark_complete(&mut self, bucket_idx: usize) {
        if bucket_idx >= self.buckets.len() {
            return;
        }
        self.clear_bucket(bucket_idx);
        if let Some(flag) = self.complete.get_mut(bucket_idx) {
            *flag = true;
        }
    }

    /// Check if a specific bucket is marked complete.
    #[must_use]
    pub fn is_bucket_complete(&self, bucket_idx: usize) -> bool {
        self.complete.get(bucket_idx).copied().unwrap_or(true)
    }

    /// Prune complete buckets: mark any non-empty bucket whose minimum rank
    /// is **strictly greater than** the given threshold as complete.
    ///
    /// Uses strict `>` (not `>=`) to avoid pruning buckets that contain
    /// candidates at the same quality as `best_rank`. In particular, when
    /// `best_rank` is `0.0` (the nearest candidate so far), `>=` would mark
    /// every bucket complete and terminate search prematurely.
    ///
    /// Empty buckets are left untouched — they are already skipped by
    /// `pull_small` and do not need to be marked complete.
    pub fn prune_complete(&mut self, best_rank: f32) {
        for idx in 0..self.buckets.len() {
            let is_complete = self.complete.get(idx).copied().unwrap_or(true);
            if is_complete {
                continue;
            }

            let should_complete = self
                .peek_smallest_live_rank(idx)
                .is_some_and(|rank| rank > best_rank);

            if should_complete {
                self.mark_complete(idx);
            }
        }
    }

    /// Like [`prune_complete`](Self::prune_complete), but returns the count of
    /// newly-completed buckets (allocation-free).
    pub fn prune_complete_counted(&mut self, best_rank: f32) -> usize {
        let mut pruned = 0;
        for idx in 0..self.buckets.len() {
            let is_complete = self.complete.get(idx).copied().unwrap_or(true);
            if is_complete {
                continue;
            }

            let should_complete = self
                .peek_smallest_live_rank(idx)
                .is_some_and(|rank| rank > best_rank);

            if should_complete {
                self.mark_complete(idx);
                pruned += 1;
            }
        }
        pruned
    }

    /// Like [`prune_complete_counted`](Self::prune_complete_counted), but uses
    /// an exact candidate lower bound in angular-distance space.
    ///
    /// Buckets whose minimum candidate lower bound is strictly greater than the
    /// current angular admission threshold can be marked complete without
    /// probing any additional candidates from that region.
    pub fn prune_complete_by_lower_bound_counted(&mut self, angular_threshold: f32) -> usize {
        let mut pruned = 0;
        for idx in 0..self.buckets.len() {
            let is_complete = self.complete.get(idx).copied().unwrap_or(true);
            if is_complete {
                continue;
            }

            let should_complete = self.buckets.get(idx).is_some_and(|bucket| {
                bucket.live_len > 0 && bucket.stats.min_candidate_lower_bound > angular_threshold
            });

            if should_complete {
                self.mark_complete(idx);
                pruned += 1;
            }
        }
        pruned
    }

    /// Like [`prune_complete_counted`](Self::prune_complete_counted), but uses
    /// an exact candidate PQ lower bound in cosine-distance space.
    pub fn prune_complete_by_pq_lower_bound_counted(&mut self, threshold_distance: f32) -> usize {
        let mut pruned = 0;
        for idx in 0..self.buckets.len() {
            let is_complete = self.complete.get(idx).copied().unwrap_or(true);
            if is_complete {
                continue;
            }

            let should_complete = self.buckets.get(idx).is_some_and(|bucket| {
                bucket.live_len > 0
                    && bucket.stats.min_candidate_pq_lower_bound > threshold_distance
            });

            if should_complete {
                self.mark_complete(idx);
                pruned += 1;
            }
        }
        pruned
    }

    /// Ratio of non-empty, non-complete buckets to total buckets.
    ///
    /// Returns `0.0` when there are no buckets.
    #[must_use]
    pub fn bucket_utilization(&self) -> f32 {
        if self.buckets.is_empty() {
            return 0.0;
        }
        let active = self
            .buckets
            .iter()
            .zip(self.complete.iter())
            .filter(|&(bucket, complete)| !complete && bucket.live_len > 0)
            .count();
        #[expect(
            clippy::cast_precision_loss,
            reason = "bucket counts are small; f32 precision is sufficient for a ratio"
        )]
        {
            active as f32 / self.buckets.len() as f32
        }
    }

    /// Total number of entries in non-complete buckets.
    #[must_use]
    pub fn len(&self) -> usize {
        self.slots.len()
    }

    /// Whether the frontier is empty (all buckets empty or complete).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    /// Return the number of entries in each bucket.
    #[must_use]
    pub fn bucket_sizes(&self) -> Vec<usize> {
        self.buckets.iter().map(FrontierBucket::len).collect()
    }

    /// Number of buckets (may grow after `median_split`).
    #[must_use]
    pub const fn bucket_count(&self) -> usize {
        self.buckets.len()
    }

    /// Borrow the frontier configuration.
    #[must_use]
    pub const fn config(&self) -> &FrontierConfig {
        &self.config
    }

    /// Set adaptive bucket boundaries (ascending rank thresholds).
    ///
    /// When boundaries are set, `rank_to_bucket` uses binary search instead
    /// of uniform linear mapping. The boundaries slice should have exactly
    /// `initial_bucket_count - 1` elements.
    pub fn set_boundaries(&mut self, boundaries: Vec<f32>) {
        self.boundaries = Some(boundaries);
    }

    /// Refine bucket boundaries from the actual rank distribution of live entries.
    ///
    /// Collects all live entries, computes quantile boundaries from their rank
    /// distribution, and redistributes entries into the new bucket layout.
    /// Only effective when there are at least `bucket_count * 2` entries.
    pub fn refine_boundaries_from_entries(&mut self) {
        let bucket_count = self.config.bucket_count;
        if self.slots.len() < bucket_count * 2 {
            return;
        }

        // Collect all live ranks.
        let mut ranks: Vec<f32> = self
            .slots
            .values()
            .map(|slot| slot.rank.into_inner())
            .collect();
        ranks.sort_by(f32::total_cmp);

        if ranks.is_empty() {
            return;
        }

        // Compute quantile boundaries from observed distribution.
        let mut new_boundaries = Vec::with_capacity(bucket_count.saturating_sub(1));
        for i in 1..bucket_count {
            let quantile_idx = i.saturating_mul(ranks.len()) / bucket_count;
            let clamped_idx = quantile_idx.min(ranks.len().saturating_sub(1));
            if let Some(&rank_value) = ranks.get(clamped_idx) {
                new_boundaries.push(rank_value);
            }
        }

        self.boundaries = Some(new_boundaries);

        // Reset complete flags — old completions refer to the pre-refinement
        // bucket layout and are invalid after redistribution.
        self.complete.fill(false);

        // Rebuild heaps from slots with new bucket assignments.
        for bucket in &mut self.buckets {
            bucket.heap.clear();
            bucket.live_len = 0;
            bucket.stats.reset_observations();
        }

        // Collect entries before mutating buckets (avoids borrow conflict).
        let slot_snapshot: Vec<SlotSnapshotEntry> = self
            .slots
            .iter()
            .map(|(&node, slot)| {
                (
                    node,
                    slot.quality,
                    slot.rank.into_inner(),
                    slot.routing_rank.into_inner(),
                    slot.candidate_lower_bound.into_inner(),
                    slot.candidate_pq_lower_bound.into_inner(),
                    slot.deferred_pq,
                    slot.raw_distance.into_inner(),
                    slot.generation,
                )
            })
            .collect();

        for (
            node,
            quality,
            rank,
            routing_rank,
            candidate_lower_bound,
            candidate_pq_lower_bound,
            deferred_pq,
            raw_distance,
            generation,
        ) in &slot_snapshot
        {
            let new_bucket_idx = self.rank_to_bucket_with_boundaries(*rank);
            if let Some(slot) = self.slots.get_mut(node) {
                slot.bucket_idx = new_bucket_idx;
                slot.deferred_pq = *deferred_pq;
            }
            if let Some(bucket) = self.buckets.get_mut(new_bucket_idx) {
                bucket.push_heap_entry(FrontierHeapEntry::new(
                    *node,
                    *rank,
                    *routing_rank,
                    *candidate_lower_bound,
                    *candidate_pq_lower_bound,
                    *deferred_pq,
                    *raw_distance,
                    *quality,
                    *generation,
                ));
                bucket.live_len += 1;
                bucket.stats.observe_entry(
                    *raw_distance,
                    *rank,
                    *routing_rank,
                    *candidate_lower_bound,
                    *candidate_pq_lower_bound,
                    *quality,
                );
            }
        }
    }

    /// Internal helper: compute bucket index respecting boundaries.
    fn rank_to_bucket_with_boundaries(&self, rank: f32) -> usize {
        let current_count = self.buckets.len();
        if let Some(ref boundaries) = self.boundaries {
            let clamped = rank.clamp(0.0, 1.0);
            let idx = boundaries.partition_point(|&b| b <= clamped);
            return idx.min(current_count.saturating_sub(1));
        }

        // Uniform fallback.
        let clamped = rank.clamp(0.0, 1.0);
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            clippy::cast_precision_loss,
            reason = "bucket count is small; product fits in usize"
        )]
        let idx = (clamped * current_count as f32) as usize;
        idx.min(current_count.saturating_sub(1))
    }

    /// Map a rank in `[0.0, 1.0]` to a bucket index.
    ///
    /// When adaptive boundaries are set, uses `partition_point` binary search.
    /// Otherwise uses `self.buckets.len()` (not `self.config.bucket_count`) so
    /// that buckets created by `median_split` are reachable by subsequent pushes.
    fn rank_to_bucket(&self, rank: f32) -> usize {
        self.rank_to_bucket_with_boundaries(rank)
    }

    /// Map a rank value to its bucket index (public accessor for hot-region win tracking).
    #[must_use]
    pub fn rank_to_bucket_idx(&self, rank: f32) -> usize {
        self.rank_to_bucket(rank)
    }
}

// ---------------------------------------------------------------------------
// Loser tree for k-way merge
// ---------------------------------------------------------------------------

/// Loser tree for k-way merge of frontier bucket heads.
///
/// A tournament tree where internal nodes store the "loser" (second-best)
/// of each comparison. The overall winner (global minimum rank) is tracked
/// at `tree[0]`. Supports O(log k) advance after each pop.
///
/// # Layout
///
/// - `tree[0]` = overall winner stream index
/// - `tree[1..k]` = loser stream indices at internal nodes
/// - Conceptual leaf `i` is at position `i + k` in the binary tree;
///   its first parent is `(i + k) / 2`.
struct LoserTree {
    /// Internal nodes. `tree[0]` is the winner; `tree[1..k]` are losers.
    /// `usize::MAX` = sentinel (no player yet, used during initialization).
    tree: Vec<usize>,
    /// Current head entry from each stream. `None` = exhausted.
    heads: Vec<Option<FrontierHeapEntry>>,
    /// Maps stream index → bucket index in `BucketedFrontier`.
    bucket_indices: Vec<usize>,
    /// Number of streams.
    k: usize,
}

impl LoserTree {
    /// Build a loser tree from active stream heads.
    ///
    /// `streams` is a vec of `(bucket_idx, head_entry)` pairs.
    fn new(streams: Vec<(usize, FrontierHeapEntry)>) -> Self {
        let k = streams.len();
        debug_assert!(k > 0, "LoserTree requires at least one stream");

        let mut heads = Vec::with_capacity(k);
        let mut bucket_indices = Vec::with_capacity(k);

        for (bucket_idx, entry) in streams {
            heads.push(Some(entry));
            bucket_indices.push(bucket_idx);
        }

        let mut lt = Self {
            tree: vec![usize::MAX; k],
            heads,
            bucket_indices,
            k,
        };

        // Build bottom-up: insert each stream into the tree.
        for i in 0..k {
            lt.replay(i);
        }

        lt
    }

    /// Peek at the overall winner (globally smallest entry).
    fn winner(&self) -> Option<(usize, &FrontierHeapEntry)> {
        let stream_idx = self.tree.first().copied().unwrap_or(usize::MAX);
        if stream_idx >= self.k {
            return None;
        }
        self.heads
            .get(stream_idx)
            .and_then(Option::as_ref)
            .map(|e| (stream_idx, e))
    }

    /// Get the bucket index for a given stream.
    fn bucket_index(&self, stream_idx: usize) -> usize {
        self.bucket_indices.get(stream_idx).copied().unwrap_or(0)
    }

    /// Replace a stream's head with a new entry (or `None` if exhausted)
    /// and replay the tree to restore the loser-tree invariant.
    fn advance(&mut self, stream_idx: usize, new_head: Option<FrontierHeapEntry>) {
        if let Some(h) = self.heads.get_mut(stream_idx) {
            *h = new_head;
        }
        self.replay(stream_idx);
    }

    /// Replay from a leaf position up to the root, maintaining the
    /// loser-tree invariant at each internal node.
    fn replay(&mut self, mut contender: usize) {
        let mut pos = usize::midpoint(contender, self.k);

        while pos > 0 {
            let stored = self.tree.get(pos).copied().unwrap_or(usize::MAX);

            if stored == usize::MAX {
                // No opponent yet — contender waits here (initialization).
                if let Some(slot) = self.tree.get_mut(pos) {
                    *slot = contender;
                }
                return;
            }

            if self.head_is_worse(contender, stored) {
                // Contender loses — becomes the new loser at this node.
                // The previous loser continues up as the new contender.
                if let Some(slot) = self.tree.get_mut(pos) {
                    std::mem::swap(slot, &mut contender);
                }
            }
            // Else: contender wins, stored loser stays, contender continues up.

            pos /= 2;
        }

        // Contender reached position 0 — overall winner.
        if let Some(slot) = self.tree.get_mut(0) {
            *slot = contender;
        }
    }

    /// Check if stream `a`'s head is worse (higher rank) than stream `b`'s.
    /// Exhausted streams (`None`) always lose.
    fn head_is_worse(&self, a: usize, b: usize) -> bool {
        let ha = self.heads.get(a).and_then(Option::as_ref);
        let hb = self.heads.get(b).and_then(Option::as_ref);
        match (ha, hb) {
            (None, _) => true,
            (_, None) => false,
            (Some(ea), Some(eb)) => ea > eb,
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dfrr::rank::{ClusterAssignment, RankIndex};

    fn make_node(raw: u32) -> NodeId {
        NodeId::new(raw).unwrap_or_else(|e| panic!("invalid test node id {raw}: {e}"))
    }

    fn make_cluster(raw: u32) -> ClusterId {
        ClusterId::new(raw).unwrap_or_else(|e| panic!("invalid test cluster id {raw}: {e}"))
    }

    fn sample_rank_index() -> RankIndex {
        let c0 = make_cluster(0);
        let c1 = make_cluster(1);
        RankIndex::build(&[
            ClusterAssignment {
                node: make_node(0),
                cluster: c0,
                distance: 0.1,
            },
            ClusterAssignment {
                node: make_node(1),
                cluster: c0,
                distance: 0.3,
            },
            ClusterAssignment {
                node: make_node(2),
                cluster: c0,
                distance: 0.5,
            },
            ClusterAssignment {
                node: make_node(3),
                cluster: c0,
                distance: 0.7,
            },
            ClusterAssignment {
                node: make_node(4),
                cluster: c1,
                distance: 0.2,
            },
            ClusterAssignment {
                node: make_node(5),
                cluster: c1,
                distance: 0.6,
            },
        ])
        .unwrap_or_else(|e| panic!("failed to build test rank index: {e}"))
    }

    // P05.M2.09 — bucket ordering respects rank (not raw distance)
    #[test]
    fn p05_m2_09_bucket_ordering_respects_rank() {
        let mut frontier = BucketedFrontier::new(FrontierConfig::default()).unwrap();

        frontier.push_with_rank(make_node(0), 0.5, 0.05); // rank 5% → bucket 0
        frontier.push_with_rank(make_node(1), 0.1, 0.50); // rank 50% → bucket 4
        frontier.push_with_rank(make_node(2), 0.9, 0.95); // rank 95% → bucket 7

        let sizes = frontier.bucket_sizes();
        assert_eq!(sizes.first().copied().unwrap_or(0), 1); // bucket 0
        assert_eq!(sizes.get(4).copied().unwrap_or(0), 1); // bucket 4
        assert_eq!(sizes.get(7).copied().unwrap_or(0), 1); // bucket 7
    }

    // P05.M2.10 — pull_small respects size
    #[test]
    fn p05_m2_10_pull_small_respects_size() {
        let mut frontier = BucketedFrontier::new(FrontierConfig::default()).unwrap();

        for i in 0..5u32 {
            #[expect(
                clippy::cast_precision_loss,
                reason = "test values small enough for exact f32"
            )]
            let rank = i as f32 * 0.01;
            frontier.push_with_rank(make_node(i), 0.1, rank);
        }

        let pulled = frontier.pull_small(2);
        assert_eq!(pulled.len(), 2);
        assert_eq!(pulled.first().map(|e| e.node), Some(make_node(0)));
        assert_eq!(pulled.get(1).map(|e| e.node), Some(make_node(1)));
    }

    #[test]
    fn push_with_rank_replaces_stale_node_entry() {
        let mut frontier = BucketedFrontier::new(FrontierConfig::default()).unwrap();
        let node = make_node(7);

        frontier.push_with_rank(node, 0.9, 0.90);
        frontier.push_with_rank(node, 0.7, 0.70);
        frontier.push_with_rank(node, 0.1, 0.10);

        let pulled = frontier.pull_small(8);
        assert_eq!(pulled.len(), 1, "node updates must deduplicate in frontier");
        assert_eq!(pulled.first().map(|entry| entry.node), Some(node));
        assert_eq!(
            pulled.first().map(|entry| entry.rank),
            Some(0.10),
            "frontier must keep newest/best entry only"
        );
        assert!(frontier.is_empty());
    }

    #[test]
    fn pull_small_prefers_alpha_inside_the_same_bucket() {
        let mut frontier = BucketedFrontier::new(FrontierConfig::default()).unwrap();

        frontier.push_with_rank_and_quality(
            make_node(1),
            0.20,
            0.10,
            0.10,
            0.0,
            0.0,
            FrontierQuality::Beta,
        );
        frontier.push_with_rank_and_quality(
            make_node(2),
            0.25,
            0.11,
            0.11,
            0.0,
            0.0,
            FrontierQuality::Alpha,
        );

        let pulled = frontier.pull_small(2);
        let nodes: Vec<u32> = pulled.iter().map(|entry| entry.node.as_u32()).collect();
        let qualities: Vec<FrontierQuality> = pulled.iter().map(|entry| entry.quality).collect();

        assert_eq!(nodes, vec![2, 1], "alpha should be pulled before beta");
        assert_eq!(
            qualities,
            vec![FrontierQuality::Alpha, FrontierQuality::Beta]
        );
    }

    #[test]
    fn pull_small_prefers_unclassified_before_beta_inside_the_same_bucket() {
        let mut frontier = BucketedFrontier::new(FrontierConfig::default()).unwrap();

        frontier.push_with_rank_and_quality(
            make_node(1),
            0.20,
            0.10,
            0.10,
            0.0,
            0.0,
            FrontierQuality::Beta,
        );
        frontier.push_with_rank_and_quality(
            make_node(2),
            0.25,
            0.11,
            0.11,
            0.0,
            0.0,
            FrontierQuality::Unclassified,
        );

        let pulled = frontier.pull_small(2);
        let nodes: Vec<u32> = pulled.iter().map(|entry| entry.node.as_u32()).collect();
        let qualities: Vec<FrontierQuality> = pulled.iter().map(|entry| entry.quality).collect();

        assert_eq!(nodes, vec![2, 1], "unclassified should beat beta");
        assert_eq!(
            qualities,
            vec![FrontierQuality::Unclassified, FrontierQuality::Beta]
        );
    }

    #[test]
    fn stale_entries_are_ignored_during_pull() {
        let mut frontier = BucketedFrontier::new(FrontierConfig::default()).unwrap();
        let node_a = make_node(1);
        let node_b = make_node(2);

        frontier.push_with_rank(node_a, 0.9, 0.90);
        frontier.push_with_rank(node_a, 0.05, 0.05);
        frontier.push_with_rank(node_b, 0.10, 0.10);

        let pulled = frontier.pull_small(4);
        let nodes = pulled
            .iter()
            .map(|entry| entry.node.as_u32())
            .collect::<Vec<_>>();
        assert_eq!(nodes, vec![1, 2], "stale node_a entry must not be returned");
        assert_eq!(frontier.len(), 0);
    }

    // P05.M2.11 — median_split reduces bucket size
    #[test]
    fn p05_m2_11_median_split_reduces_size() {
        let config = FrontierConfig {
            bucket_count: 4,
            pull_size: 4,
            split_threshold: 3,
            ..FrontierConfig::default()
        };
        let mut frontier = BucketedFrontier::new(config).unwrap();

        for i in 0..6u32 {
            #[expect(
                clippy::cast_precision_loss,
                reason = "test values small enough for exact f32"
            )]
            let rank = i as f32 * 0.01;
            frontier.push_with_rank(make_node(i), 0.1, rank);
        }

        assert!(frontier.too_big());
        let size_before = frontier.bucket_sizes().first().copied().unwrap_or(0);

        frontier.median_split();

        let size_after = frontier.bucket_sizes().first().copied().unwrap_or(0);
        assert!(size_after < size_before, "split should reduce bucket size");
    }

    #[test]
    fn median_split_growth_remains_addressable_for_new_pushes() {
        let config = FrontierConfig {
            bucket_count: 1,
            pull_size: 4,
            split_threshold: 1,
            ..FrontierConfig::default()
        };
        let mut frontier = BucketedFrontier::new(config).unwrap();

        frontier.push_with_rank(make_node(0), 0.1, 0.10);
        frontier.push_with_rank(make_node(1), 0.2, 0.20);
        frontier.median_split();
        assert_eq!(frontier.bucket_count(), 2);

        let size_before = frontier.bucket_sizes().get(1).copied().unwrap_or(0);
        frontier.push_with_rank(make_node(2), 0.9, 0.99);
        let size_after = frontier.bucket_sizes().get(1).copied().unwrap_or(0);
        assert_eq!(size_after, size_before + 1);
    }

    #[test]
    fn median_split_rebuilds_eig_stats_for_requeued_entries() {
        let config = FrontierConfig {
            bucket_count: 2,
            pull_size: 4,
            split_threshold: 3,
            pull_policy: PullPolicy::EigGuided,
            ..FrontierConfig::default()
        };
        let mut frontier = BucketedFrontier::new(config).unwrap();

        frontier.push_with_rank(make_node(0), 0.10, 0.01);
        frontier.push_with_rank(make_node(1), 0.20, 0.02);
        frontier.push_with_rank(make_node(2), 0.70, 0.03);
        frontier.push_with_rank(make_node(3), 0.90, 0.04);

        frontier.median_split();

        let sizes = frontier.bucket_sizes();
        assert_eq!(sizes, vec![2, 2]);
        // After median split, stats are rebuilt from requeued entries.
        // push_count reflects observations from both original pushes and requeues.
        assert!(
            frontier.buckets[0].stats.push_count >= frontier.buckets[0].live_len,
            "push_count ({}) should be >= live_len ({})",
            frontier.buckets[0].stats.push_count,
            frontier.buckets[0].live_len,
        );
        assert!(
            frontier.buckets[1].stats.push_count >= frontier.buckets[1].live_len,
            "push_count ({}) should be >= live_len ({})",
            frontier.buckets[1].stats.push_count,
            frontier.buckets[1].live_len,
        );
        assert!(
            frontier.buckets[1].stats.variance() > 0.0,
            "target bucket must observe requeued entries for EIG scoring"
        );
    }

    #[test]
    fn compact_bucket_rebuilds_stats_without_stale_entries() {
        let config = FrontierConfig {
            bucket_count: 1,
            pull_size: 1,
            split_threshold: 128,
            ..FrontierConfig::default()
        };
        let mut frontier = BucketedFrontier::new(config).unwrap();
        let node = make_node(0);

        frontier.push_with_rank_and_quality(
            node,
            1.0,
            0.99,
            0.99,
            0.0,
            0.0,
            FrontierQuality::Unclassified,
        );

        let mut final_rank = 0.99_f32;
        for i in 0..70_u32 {
            #[expect(
                clippy::cast_precision_loss,
                reason = "test iteration values are small enough for f32 precision"
            )]
            {
                final_rank = 0.98 - i as f32 * 0.001;
            }
            frontier.push_with_rank_and_quality(
                node,
                1.0,
                final_rank,
                final_rank,
                0.9,
                0.9,
                FrontierQuality::Unclassified,
            );
        }

        assert_eq!(frontier.buckets[0].live_len, 1);
        assert!(frontier.buckets[0].stale_len() >= 64);
        assert_eq!(frontier.buckets[0].stats.min_candidate_lower_bound, 0.0);

        frontier.compact_bucket_if_needed(0);

        let stats = frontier.buckets[0].stats;
        assert_eq!(frontier.buckets[0].live_len, 1);
        assert_eq!(stats.push_count, 1);
        assert!((stats.min_rank - final_rank).abs() < 1e-6);
        assert!((stats.min_candidate_lower_bound - 0.9).abs() < 1e-6);
        assert!((stats.min_candidate_pq_lower_bound - 0.9).abs() < 1e-6);
    }

    // P05.M2.12 — cross-cluster candidates sorted correctly by rank
    #[test]
    fn p05_m2_12_cross_cluster_sorted_by_rank() {
        let rank_index = sample_rank_index();
        let mut frontier = BucketedFrontier::new(FrontierConfig::default()).unwrap();

        let c0 = make_cluster(0);
        let c1 = make_cluster(1);

        frontier.push(make_node(10), 0.1, c0, &rank_index).unwrap();
        frontier.push(make_node(11), 0.6, c1, &rank_index).unwrap();
        frontier.push(make_node(12), 0.5, c0, &rank_index).unwrap();

        let pulled = frontier.pull_small(1);
        assert_eq!(pulled.len(), 1);
        assert_eq!(pulled.first().map(|e| e.node), Some(make_node(10)));
    }

    // P05.M2.07 — completeness check
    #[test]
    fn p05_m2_07_completeness_check() {
        let mut frontier = BucketedFrontier::new(FrontierConfig::default()).unwrap();

        frontier.push_with_rank(make_node(0), 0.1, 0.05);
        frontier.push_with_rank(make_node(1), 0.5, 0.50);

        assert!(!frontier.is_empty());
        assert!(!frontier.is_bucket_complete(0));

        frontier.mark_complete(0);
        assert!(frontier.is_bucket_complete(0));

        let pulled = frontier.pull_small(1);
        assert_eq!(pulled.len(), 1);
        assert_eq!(pulled.first().map(|e| e.node), Some(make_node(1)));
    }

    #[test]
    fn len_excludes_entries_in_complete_buckets() {
        let mut frontier = BucketedFrontier::new(FrontierConfig::default()).unwrap();

        frontier.push_with_rank(make_node(0), 0.1, 0.05); // bucket 0
        frontier.push_with_rank(make_node(1), 0.2, 0.10); // bucket 0
        frontier.push_with_rank(make_node(2), 0.5, 0.50); // bucket 4

        frontier.mark_complete(0);
        assert_eq!(frontier.len(), 1);
        assert!(!frontier.is_empty());

        let pulled = frontier.pull_small(1);
        assert_eq!(pulled.len(), 1);
        assert_eq!(frontier.len(), 0);
        assert!(frontier.is_empty());
    }

    #[test]
    fn statistical_gate_prefers_productive_bucket() {
        let mut frontier = BucketedFrontier::new(FrontierConfig {
            bucket_count: 2,
            pull_size: 1,
            split_threshold: 16,
            pull_policy: PullPolicy::StatisticalGate,
            ..FrontierConfig::default()
        })
        .unwrap();

        frontier.push_with_rank(make_node(0), 0.1, 0.1);
        frontier.push_with_rank_and_quality(
            make_node(1),
            0.1,
            0.6,
            0.1,
            0.0,
            0.0,
            FrontierQuality::Alpha,
        );
        frontier.push_with_rank_and_quality(
            make_node(2),
            0.9,
            0.7,
            0.7,
            0.0,
            0.0,
            FrontierQuality::Alpha,
        );

        frontier.record_filter_result(1, true, 0.25);
        frontier.record_filter_result(1, true, 0.25);
        frontier.record_witness(1, true, 0.35);
        frontier.record_witness(1, true, 0.35);
        frontier.record_pull_result(1, true, 0.35);
        frontier.record_pull_result(1, true, 0.35);

        frontier.record_filter_result(0, false, 0.25);
        frontier.record_witness(0, false, 0.25);
        frontier.record_pull_result(0, false, 0.25);

        let pulled = frontier.pull_small_statistical(
            1,
            RoutingGatePriors {
                confidence: 1.0,
                recent_win_bias: 1.0,
            },
        );
        assert_eq!(pulled.len(), 1);
        assert_eq!(pulled[0].node, make_node(1));
    }

    #[test]
    fn statistical_gate_bands_pull_top_two_buckets_round_robin() {
        let mut frontier = BucketedFrontier::new(FrontierConfig {
            bucket_count: 3,
            pull_size: 2,
            split_threshold: 16,
            pull_policy: PullPolicy::StatisticalGate,
            ..FrontierConfig::default()
        })
        .unwrap();

        frontier.push_with_rank(make_node(0), 0.1, 0.1);
        frontier.push_with_rank(make_node(1), 0.5, 0.5);
        frontier.push_with_rank(make_node(2), 0.9, 0.9);

        frontier.record_filter_result(1, true, 0.25);
        frontier.record_filter_result(1, true, 0.25);
        frontier.record_witness(1, true, 0.35);
        frontier.record_pull_result(1, true, 0.35);

        frontier.record_filter_result(0, true, 0.25);
        frontier.record_witness(0, false, 0.25);
        frontier.record_pull_result(0, false, 0.25);

        frontier.record_filter_result(2, false, 0.25);
        frontier.record_witness(2, false, 0.25);
        frontier.record_pull_result(2, false, 0.25);

        let batches = frontier.pull_small_statistical_bands(
            2,
            2,
            RoutingGatePriors {
                confidence: 1.0,
                recent_win_bias: 1.0,
            },
        );
        assert_eq!(batches.len(), 2);
        assert_eq!(batches[0].bucket_idx, 1);
        assert_eq!(batches[1].bucket_idx, 0);
        assert_eq!(batches[0].entries.len(), 1);
        assert_eq!(batches[1].entries.len(), 1);
        assert_eq!(batches[0].entries[0].node, make_node(1));
        assert_eq!(batches[1].entries[0].node, make_node(0));
    }

    #[test]
    fn statistical_gate_bands_steal_next_ranked_bucket_when_budget_remains() {
        let mut frontier = BucketedFrontier::new(FrontierConfig {
            bucket_count: 3,
            pull_size: 3,
            split_threshold: 16,
            pull_policy: PullPolicy::StatisticalGate,
            ..FrontierConfig::default()
        })
        .unwrap();

        frontier.push_with_rank(make_node(0), 0.1, 0.1);
        frontier.push_with_rank(make_node(1), 0.5, 0.5);
        frontier.push_with_rank(make_node(2), 0.9, 0.9);

        frontier.record_filter_result(1, true, 0.25);
        frontier.record_witness(1, true, 0.35);
        frontier.record_pull_result(1, true, 0.35);

        frontier.record_filter_result(0, true, 0.25);
        frontier.record_pull_result(0, false, 0.25);

        frontier.record_filter_result(2, true, 0.25);
        frontier.record_pull_result(2, false, 0.25);

        let batches = frontier.pull_small_statistical_bands(
            3,
            2,
            RoutingGatePriors {
                confidence: 1.0,
                recent_win_bias: 1.0,
            },
        );
        let pulled: Vec<u32> = batches
            .iter()
            .flat_map(|batch| batch.entries.iter().map(|entry| entry.node.as_u32()))
            .collect();
        let bucket_ids: Vec<usize> = batches.iter().map(|batch| batch.bucket_idx).collect();

        assert_eq!(pulled, vec![1, 0, 2]);
        assert_eq!(bucket_ids, vec![1, 0, 2]);
    }

    #[test]
    fn statistical_gate_recent_win_bias_can_flip_bucket_score() {
        let mut favored = BucketStats::default();
        favored.observe_entry(0.3, 0.3, 0.3, 0.0, 0.0, FrontierQuality::Unclassified);
        favored.record_pull(true, 0.35);

        let mut stale = BucketStats::default();
        stale.observe_entry(0.3, 0.3, 0.3, 0.0, 0.0, FrontierQuality::Unclassified);
        stale.record_pull(false, 0.25);

        let favored_recent = favored.statistical_gate_score(
            1,
            RoutingGatePriors {
                confidence: 1.0,
                recent_win_bias: 1.0,
            },
        );
        let stale_recent = stale.statistical_gate_score(
            1,
            RoutingGatePriors {
                confidence: 1.0,
                recent_win_bias: 1.0,
            },
        );
        assert!(favored_recent > stale_recent);

        let favored_stale = favored.statistical_gate_score(
            1,
            RoutingGatePriors {
                confidence: 1.0,
                recent_win_bias: -1.0,
            },
        );
        let stale_stale = stale.statistical_gate_score(
            1,
            RoutingGatePriors {
                confidence: 1.0,
                recent_win_bias: -1.0,
            },
        );
        assert!(stale_stale > favored_stale);
    }

    #[test]
    fn rank_quality_confidence_decreases_as_rank_worsens() {
        let best = rank_quality_confidence(0.0);
        let middle = rank_quality_confidence(0.5);
        let worst = rank_quality_confidence(1.0);
        let beyond = rank_quality_confidence(1.5);

        assert!(best > middle);
        assert!(middle > worst);
        assert_eq!(worst, 0.0);
        assert_eq!(beyond, 0.0);
    }

    #[test]
    fn ema_stat_reacts_more_with_higher_alpha() {
        let mut slow = EmaStat::default();
        let mut fast = EmaStat::default();

        slow.update_with_alpha(0.0, 0.1);
        fast.update_with_alpha(0.0, 0.1);

        slow.update_with_alpha(1.0, 0.1);
        fast.update_with_alpha(1.0, 0.5);

        assert!(
            fast.value_or(0.0) > slow.value_or(0.0),
            "higher alpha should react more strongly to new evidence"
        );
    }

    // P05.M2.06 — accessors
    #[test]
    fn p05_m2_06_accessors() {
        let config = FrontierConfig {
            bucket_count: 4,
            pull_size: 2,
            split_threshold: 16,
            ..FrontierConfig::default()
        };
        let mut frontier = BucketedFrontier::new(config).unwrap();

        assert_eq!(frontier.len(), 0);
        assert!(frontier.is_empty());
        assert_eq!(frontier.bucket_count(), 4);
        assert_eq!(frontier.bucket_sizes(), vec![0, 0, 0, 0]);

        frontier.push_with_rank(make_node(0), 0.1, 0.1);
        assert_eq!(frontier.len(), 1);
        assert!(!frontier.is_empty());
    }

    // P05.M2.08 — FrontierConfig validation
    #[test]
    fn p05_m2_08_config_validation() {
        assert!(
            FrontierConfig {
                bucket_count: 0,
                pull_size: 4,
                split_threshold: 64,
                ..FrontierConfig::default()
            }
            .validate()
            .is_err()
        );

        assert!(
            FrontierConfig {
                bucket_count: 8,
                pull_size: 0,
                split_threshold: 64,
                ..FrontierConfig::default()
            }
            .validate()
            .is_err()
        );

        assert!(
            FrontierConfig {
                bucket_count: 8,
                pull_size: 4,
                split_threshold: 0,
                ..FrontierConfig::default()
            }
            .validate()
            .is_err()
        );

        assert!(FrontierConfig::default().validate().is_ok());
    }

    #[test]
    fn push_with_rank_skips_completed_bucket() {
        let mut frontier = BucketedFrontier::new(FrontierConfig::default()).unwrap();
        frontier.mark_complete(0);

        frontier.push_with_rank(make_node(0), 0.1, 0.01);

        assert_eq!(frontier.bucket_sizes().first().copied().unwrap_or(0), 0);
        assert_eq!(frontier.len(), 0);
    }

    #[test]
    fn median_split_overflow_skips_complete_target_bucket() {
        let config = FrontierConfig {
            bucket_count: 3,
            pull_size: 8,
            split_threshold: 3,
            ..FrontierConfig::default()
        };
        let mut frontier = BucketedFrontier::new(config).unwrap();

        for i in 0..6u32 {
            #[expect(
                clippy::cast_precision_loss,
                reason = "test values small enough for exact f32"
            )]
            let rank = (i as f32 + 1.0) * 0.01;
            frontier.push_with_rank(make_node(i), 0.1, rank);
        }

        // Simulate a previously pruned adjacent bucket.
        frontier.mark_complete(1);
        frontier.median_split();

        let sizes = frontier.bucket_sizes();
        assert_eq!(sizes.first().copied().unwrap_or(0), 3);
        assert_eq!(sizes.get(1).copied().unwrap_or(0), 0);
        assert_eq!(sizes.get(2).copied().unwrap_or(0), 3);

        // K-way merge pulls globally: both bucket 0 and bucket 2 are
        // active, so all 6 entries come out in one pull sorted by rank.
        let first_pull = frontier.pull_small(8);
        assert_eq!(first_pull.len(), 6);
        let ranks: Vec<f32> = first_pull.iter().map(|e| e.rank).collect();
        let mut sorted_ranks = ranks.clone();
        sorted_ranks.sort_by(|a, b| a.total_cmp(b));
        assert_eq!(
            ranks, sorted_ranks,
            "entries must be globally sorted by rank"
        );
        let second_pull = frontier.pull_small(8);
        assert_eq!(
            second_pull.len(),
            0,
            "all entries were drained in first pull"
        );
    }

    // Prune complete: buckets with min_rank > threshold get marked complete;
    // buckets with min_rank == threshold are kept active (strict >).
    #[test]
    fn prune_complete_marks_high_rank_buckets() {
        let mut frontier = BucketedFrontier::new(FrontierConfig::default()).unwrap();

        frontier.push_with_rank(make_node(0), 0.1, 0.05); // bucket 0
        frontier.push_with_rank(make_node(1), 0.5, 0.50); // bucket 4
        frontier.push_with_rank(make_node(2), 0.9, 0.95); // bucket 7

        frontier.prune_complete(0.50);

        assert!(!frontier.is_bucket_complete(0)); // rank 0.05 < 0.50
        assert!(!frontier.is_bucket_complete(4)); // rank 0.50 == 0.50 (kept active)
        assert!(frontier.is_bucket_complete(7)); // rank 0.95 > 0.50
    }

    // Regression: prune_complete with best_rank == 0.0 must not kill all
    // buckets. Previously `>=` caused every bucket to be marked complete
    // because all ranks satisfy `rank >= 0.0`.
    #[test]
    fn prune_complete_zero_rank_does_not_kill_all() {
        let mut frontier = BucketedFrontier::new(FrontierConfig::default()).unwrap();

        frontier.push_with_rank(make_node(0), 0.01, 0.00); // best possible rank
        frontier.push_with_rank(make_node(1), 0.1, 0.10); // bucket 0
        frontier.push_with_rank(make_node(2), 0.5, 0.50); // bucket 4
        frontier.push_with_rank(make_node(3), 0.9, 0.95); // bucket 7

        frontier.prune_complete(0.0);

        // With strict >, bucket 0 (min_rank 0.0 == best_rank) stays active.
        assert!(
            !frontier.is_bucket_complete(0),
            "bucket 0 must not be pruned at rank 0.0"
        );
        // Buckets with rank > 0.0 get pruned.
        assert!(frontier.is_bucket_complete(4), "bucket 4 should be pruned");
        assert!(frontier.is_bucket_complete(7), "bucket 7 should be pruned");
        // Frontier is not empty — bucket 0 is still active.
        assert!(
            !frontier.is_empty(),
            "frontier should not be empty after prune at 0.0"
        );
    }

    #[test]
    fn prune_complete_by_lower_bound_marks_high_bound_buckets() {
        let mut frontier = BucketedFrontier::new(FrontierConfig::default()).unwrap();

        frontier.push_with_rank_and_quality(
            make_node(0),
            0.1,
            0.05,
            0.05,
            0.10,
            0.0,
            FrontierQuality::Unclassified,
        );
        frontier.push_with_rank_and_quality(
            make_node(1),
            0.5,
            0.50,
            0.50,
            0.80,
            0.0,
            FrontierQuality::Unclassified,
        );
        frontier.push_with_rank_and_quality(
            make_node(2),
            0.9,
            0.95,
            0.95,
            1.10,
            0.0,
            FrontierQuality::Unclassified,
        );

        let pruned = frontier.prune_complete_by_lower_bound_counted(0.80);

        assert_eq!(pruned, 1);
        assert!(!frontier.is_bucket_complete(0));
        assert!(!frontier.is_bucket_complete(4));
        assert!(frontier.is_bucket_complete(7));
    }

    #[test]
    fn prune_complete_by_pq_lower_bound_marks_high_bound_buckets() {
        let mut frontier = BucketedFrontier::new(FrontierConfig::default()).unwrap();

        frontier.push_with_rank_and_quality(
            make_node(0),
            0.1,
            0.05,
            0.05,
            0.10,
            0.10,
            FrontierQuality::Unclassified,
        );
        frontier.push_with_rank_and_quality(
            make_node(1),
            0.5,
            0.50,
            0.50,
            0.80,
            0.80,
            FrontierQuality::Unclassified,
        );
        frontier.push_with_rank_and_quality(
            make_node(2),
            0.9,
            0.95,
            0.95,
            0.20,
            1.10,
            FrontierQuality::Unclassified,
        );

        let pruned = frontier.prune_complete_by_pq_lower_bound_counted(0.80);

        assert_eq!(pruned, 1);
        assert!(!frontier.is_bucket_complete(0));
        assert!(!frontier.is_bucket_complete(4));
        assert!(frontier.is_bucket_complete(7));
    }

    // Empty frontier behavior
    #[test]
    fn empty_frontier_pull_returns_empty() {
        let mut frontier = BucketedFrontier::new(FrontierConfig::default()).unwrap();
        let pulled = frontier.pull_small(5);
        assert!(pulled.is_empty());
        assert!(frontier.is_empty());
    }

    // Regression: after median_split grows buckets, new pushes must reach
    // the newly created buckets. Previously rank_to_bucket used the fixed
    // config.bucket_count, making post-split buckets unreachable.
    #[test]
    fn push_reaches_buckets_created_by_median_split() {
        // 2 initial buckets, split threshold of 3 — easy to trigger a split
        // that appends a new bucket.
        let config = FrontierConfig {
            bucket_count: 2,
            pull_size: 4,
            split_threshold: 3,
            ..FrontierConfig::default()
        };
        let mut frontier = BucketedFrontier::new(config).unwrap();

        // Fill the second bucket (rank 0.5–1.0) past the split threshold.
        for i in 0..6u32 {
            #[expect(
                clippy::cast_precision_loss,
                reason = "test values small enough for exact f32"
            )]
            let rank = 0.5 + (i as f32) * 0.08; // ranks 0.50..0.90
            frontier.push_with_rank(make_node(i), 0.5, rank);
        }

        assert!(frontier.too_big());
        frontier.median_split();

        // After the split, the last bucket (idx 1) should have overflowed
        // into a new bucket (idx 2).
        let count_after_split = frontier.bucket_count();
        assert!(
            count_after_split > 2,
            "median_split should have created a new bucket, got {count_after_split}"
        );

        // Now push an entry with a high rank that should land in the new
        // bucket (idx 2). If rank_to_bucket still used config.bucket_count
        // (2), this would be clamped to bucket 1 instead.
        frontier.push_with_rank(make_node(99), 0.9, 0.95);

        let sizes = frontier.bucket_sizes();
        let last_bucket_size = sizes.last().copied().unwrap_or(0);
        assert!(
            last_bucket_size > 0,
            "entry with rank 0.95 should land in the newly created bucket, \
             but bucket sizes are {sizes:?}"
        );
    }

    #[test]
    fn refine_boundaries_rebuilds_bucket_stats_from_live_entries() {
        let mut frontier = BucketedFrontier::new(FrontierConfig {
            bucket_count: 4,
            pull_size: 4,
            split_threshold: 64,
            pull_policy: PullPolicy::EigGuided,
            ..FrontierConfig::default()
        })
        .unwrap();

        let entries = [
            (0_u32, 0.10_f32, 0.01_f32),
            (1, 0.20, 0.02),
            (2, 0.30, 0.03),
            (3, 0.40, 0.04),
            (4, 0.70, 0.70),
            (5, 0.80, 0.71),
            (6, 0.90, 0.72),
            (7, 1.00, 0.73),
        ];

        for (node, raw_distance, rank) in entries {
            frontier.push_with_rank(make_node(node), raw_distance, rank);
        }

        frontier.refine_boundaries_from_entries();

        let live_counts: Vec<usize> = frontier
            .buckets
            .iter()
            .map(|bucket| bucket.live_len)
            .collect();
        // Exact distribution depends on bucket boundary computation.
        // Verify total is preserved and all buckets have entries.
        assert_eq!(
            live_counts.iter().sum::<usize>(),
            8,
            "total live count preserved"
        );
        assert!(
            live_counts.iter().all(|&c| c > 0),
            "all buckets should have entries after refine"
        );
        for (bucket_idx, bucket) in frontier.buckets.iter().enumerate() {
            assert!(
                bucket.stats.push_count >= bucket.live_len,
                "bucket {bucket_idx} push_count ({}) should be >= live_len ({})",
                bucket.stats.push_count,
                bucket.live_len,
            );
        }
    }

    // -----------------------------------------------------------------------
    // Loser tree unit tests
    // -----------------------------------------------------------------------

    fn heap_entry(rank: f32, node_id: u32) -> FrontierHeapEntry {
        FrontierHeapEntry::new(
            make_node(node_id),
            rank,
            rank,
            0.0,
            0.0,
            false,
            rank,
            FrontierQuality::Unclassified,
            1,
        )
    }

    #[test]
    fn loser_tree_winner_is_global_minimum() {
        let streams = vec![
            (0, heap_entry(0.50, 10)),
            (1, heap_entry(0.10, 20)),
            (2, heap_entry(0.30, 30)),
        ];
        let tree = LoserTree::new(streams);
        let (idx, entry) = tree.winner().unwrap();
        assert_eq!(idx, 1);
        assert_eq!(entry.node, make_node(20));
    }

    #[test]
    fn loser_tree_advance_picks_next_best() {
        let streams = vec![
            (0, heap_entry(0.50, 10)),
            (1, heap_entry(0.10, 20)),
            (2, heap_entry(0.30, 30)),
        ];
        let mut tree = LoserTree::new(streams);

        // Pop winner (stream 1, rank 0.10).
        let (winner_idx, _) = tree.winner().unwrap();
        assert_eq!(winner_idx, 1);

        // Advance stream 1 with a new entry (rank 0.60, worse than all others).
        tree.advance(1, Some(heap_entry(0.60, 21)));

        // New winner should be stream 2 (rank 0.30).
        let (new_winner, entry) = tree.winner().unwrap();
        assert_eq!(new_winner, 2);
        assert_eq!(entry.rank.into_inner(), 0.30);
    }

    #[test]
    fn loser_tree_exhausted_stream_loses() {
        let streams = vec![(0, heap_entry(0.50, 10)), (1, heap_entry(0.10, 20))];
        let mut tree = LoserTree::new(streams);

        // Exhaust stream 1.
        tree.advance(1, None);

        // Stream 0 should be the winner now.
        let (idx, entry) = tree.winner().unwrap();
        assert_eq!(idx, 0);
        assert_eq!(entry.rank.into_inner(), 0.50);
    }

    #[test]
    fn loser_tree_all_exhausted_returns_none() {
        let streams = vec![(0, heap_entry(0.50, 10)), (1, heap_entry(0.10, 20))];
        let mut tree = LoserTree::new(streams);
        tree.advance(0, None);
        tree.advance(1, None);
        assert!(tree.winner().is_none());
    }

    #[test]
    fn loser_tree_single_stream() {
        let streams = vec![(5, heap_entry(0.25, 42))];
        let tree = LoserTree::new(streams);
        let (idx, entry) = tree.winner().unwrap();
        assert_eq!(idx, 0);
        assert_eq!(tree.bucket_index(idx), 5);
        assert_eq!(entry.node, make_node(42));
    }

    // -----------------------------------------------------------------------
    // K-way merge pull_small integration tests
    // -----------------------------------------------------------------------

    #[test]
    fn pull_small_k_way_merge_returns_globally_sorted() {
        let mut frontier = BucketedFrontier::new(FrontierConfig {
            bucket_count: 4,
            pull_size: 8,
            split_threshold: 64,
            ..FrontierConfig::default()
        })
        .unwrap();

        // Push entries across different buckets.
        frontier.push_with_rank(make_node(10), 0.1, 0.05); // bucket 0
        frontier.push_with_rank(make_node(20), 0.2, 0.30); // bucket 1
        frontier.push_with_rank(make_node(30), 0.3, 0.02); // bucket 0 (better rank)
        frontier.push_with_rank(make_node(40), 0.4, 0.55); // bucket 2
        frontier.push_with_rank(make_node(50), 0.5, 0.80); // bucket 3

        // Pull all entries — should come out in ascending rank order.
        let pulled = frontier.pull_small(5);
        assert_eq!(pulled.len(), 5);

        let ranks: Vec<f32> = pulled.iter().map(|e| e.rank).collect();
        let mut sorted_ranks = ranks.clone();
        sorted_ranks.sort_by(|a, b| a.total_cmp(b));
        assert_eq!(
            ranks, sorted_ranks,
            "pull_small must return globally sorted entries"
        );
    }

    #[test]
    fn pull_small_k_way_merge_from_multiple_buckets() {
        let mut frontier = BucketedFrontier::new(FrontierConfig {
            bucket_count: 4,
            pull_size: 4,
            split_threshold: 64,
            ..FrontierConfig::default()
        })
        .unwrap();

        // Put one entry in bucket 0 (rank 0.10) and one in bucket 1 (rank 0.05).
        // Bucket 1's entry has a BETTER rank than bucket 0's.
        frontier.push_with_rank(make_node(1), 0.5, 0.10); // bucket 0
        frontier.push_with_rank(make_node(2), 0.3, 0.26); // bucket 1

        let pulled = frontier.pull_small(2);
        assert_eq!(pulled.len(), 2);

        // Global merge should pick bucket 0 first (rank 0.10 < 0.26).
        assert_eq!(pulled[0].node, make_node(1));
        assert_eq!(pulled[1].node, make_node(2));
    }

    #[test]
    fn pull_small_handles_bucket_exhaustion_mid_pull() {
        let mut frontier = BucketedFrontier::new(FrontierConfig {
            bucket_count: 4,
            pull_size: 8,
            split_threshold: 64,
            ..FrontierConfig::default()
        })
        .unwrap();

        // Bucket 0: 1 entry. Bucket 1: 2 entries.
        frontier.push_with_rank(make_node(1), 0.1, 0.01); // bucket 0
        frontier.push_with_rank(make_node(2), 0.2, 0.30); // bucket 1
        frontier.push_with_rank(make_node(3), 0.3, 0.35); // bucket 1

        // Pull 3: bucket 0 exhausts after 1, remaining 2 from bucket 1.
        let pulled = frontier.pull_small(3);
        assert_eq!(pulled.len(), 3);

        let nodes: Vec<u32> = pulled.iter().map(|e| e.node.as_u32()).collect();
        assert_eq!(nodes[0], 1, "globally best (rank 0.01) comes first");
    }
}
