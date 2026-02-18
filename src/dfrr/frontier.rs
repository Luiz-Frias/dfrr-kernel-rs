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
use crate::errors::FrontierError;
use crate::types::NodeId;
use ordered_float::OrderedFloat;
use serde::{Deserialize, Serialize};
use std::cmp::Reverse;
use std::collections::BinaryHeap;

/// Configuration for the bucketed frontier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct FrontierConfig {
    /// Number of rank-percentile buckets.
    pub bucket_count: usize,
    /// Maximum candidates to pull per `pull_small` call.
    pub pull_size: usize,
    /// Bucket size threshold that triggers `median_split`.
    pub split_threshold: usize,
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
}

/// Heap-backed storage for one frontier bucket.
#[derive(Debug, Default)]
struct FrontierBucket {
    heap: BinaryHeap<Reverse<FrontierHeapEntry>>,
}

impl FrontierBucket {
    fn push(&mut self, entry: FrontierEntry) {
        self.heap.push(Reverse(FrontierHeapEntry::new(entry)));
    }

    fn pop_smallest(&mut self) -> Option<FrontierEntry> {
        self.heap.pop().map(|entry| entry.0.into_frontier_entry())
    }

    fn peek_smallest(&self) -> Option<FrontierEntry> {
        self.heap.peek().map(|entry| entry.0.into_frontier_entry())
    }

    fn len(&self) -> usize {
        self.heap.len()
    }

    fn is_empty(&self) -> bool {
        self.heap.is_empty()
    }

    fn drain_sorted(&mut self) -> Vec<FrontierEntry> {
        let mut drained = Vec::with_capacity(self.heap.len());
        while let Some(entry) = self.pop_smallest() {
            drained.push(entry);
        }
        drained
    }

    fn rebuild_from_sorted(&mut self, entries: Vec<FrontierEntry>) {
        self.heap.clear();
        self.heap.reserve(entries.len());
        for entry in entries {
            self.push(entry);
        }
    }
}

/// Heap entry for deterministic per-bucket ordering.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct FrontierHeapEntry {
    rank: OrderedFloat<f32>,
    node: NodeId,
    raw_distance: OrderedFloat<f32>,
}

impl FrontierHeapEntry {
    const fn new(entry: FrontierEntry) -> Self {
        Self {
            rank: OrderedFloat(entry.rank),
            node: entry.node,
            raw_distance: OrderedFloat(entry.raw_distance),
        }
    }

    fn into_frontier_entry(self) -> FrontierEntry {
        FrontierEntry {
            node: self.node,
            rank: self.rank.into_inner(),
            raw_distance: self.raw_distance.into_inner(),
        }
    }
}

impl Ord for FrontierHeapEntry {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.rank
            .cmp(&other.rank)
            .then_with(|| self.node.cmp(&other.node))
            .then_with(|| self.raw_distance.cmp(&other.raw_distance))
    }
}

impl PartialOrd for FrontierHeapEntry {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

/// Bucketed frontier for DFRR search with rank-percentile bands.
#[derive(Debug)]
pub struct BucketedFrontier {
    /// Configuration.
    config: FrontierConfig,
    /// Buckets: each is a min-heap ordered by rank, then node id.
    buckets: Vec<FrontierBucket>,
    /// Whether each bucket is marked complete.
    complete: Vec<bool>,
    /// Total entry count across all buckets.
    total_count: usize,
}

impl BucketedFrontier {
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
            total_count: 0,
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
        let bucket_idx = self.rank_to_bucket(rank);
        if self.complete.get(bucket_idx).copied().unwrap_or(true) {
            return;
        }
        let entry = FrontierEntry {
            node,
            rank,
            raw_distance,
        };

        if let Some(bucket) = self.buckets.get_mut(bucket_idx) {
            bucket.push(entry);
            self.total_count += 1;
        }
    }

    /// Pull up to `k` candidates from the lowest non-empty, non-complete bucket.
    ///
    /// Returns candidates ordered by rank (best first). If `k` is 0, uses the
    /// configured `pull_size`.
    pub fn pull_small(&mut self, k: usize) -> Vec<FrontierEntry> {
        let pull_count = if k == 0 { self.config.pull_size } else { k };
        let mut pulled = Vec::with_capacity(pull_count);

        for idx in 0..self.buckets.len() {
            let is_complete = self.complete.get(idx).copied().unwrap_or(true);
            let is_empty = self.buckets.get(idx).is_none_or(FrontierBucket::is_empty);
            if is_complete || is_empty {
                continue;
            }

            if let Some(bucket) = self.buckets.get_mut(idx) {
                let drain_count = pull_count.min(bucket.len());
                for _ in 0..drain_count {
                    if let Some(entry) = bucket.pop_smallest() {
                        pulled.push(entry);
                    }
                }
                self.total_count = self.total_count.saturating_sub(drain_count);
            }
            break;
        }

        pulled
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
        let mut overflows: Vec<(usize, Vec<FrontierEntry>)> = Vec::new();

        for idx in 0..bucket_count {
            let is_complete = self.complete.get(idx).copied().unwrap_or(true);
            let too_large = self
                .buckets
                .get(idx)
                .is_some_and(|bucket| bucket.len() > self.config.split_threshold);

            if is_complete || !too_large {
                continue;
            }

            if let Some(bucket) = self.buckets.get_mut(idx) {
                let mut sorted = bucket.drain_sorted();
                let mid = sorted.len() / 2;
                let overflow = sorted.split_off(mid);
                bucket.rebuild_from_sorted(sorted);
                overflows.push((idx, overflow));
            }
        }

        for (source_idx, overflow) in overflows {
            let mut target_idx = source_idx + 1;
            while target_idx < self.buckets.len()
                && self.complete.get(target_idx).copied().unwrap_or(false)
            {
                target_idx += 1;
            }
            if target_idx < self.buckets.len() {
                if let Some(target) = self.buckets.get_mut(target_idx) {
                    for entry in overflow {
                        target.push(entry);
                    }
                }
            } else {
                let mut bucket = FrontierBucket::default();
                for entry in overflow {
                    bucket.push(entry);
                }
                self.buckets.push(bucket);
                self.complete.push(false);
            }
        }
    }

    /// Mark a bucket as complete (all candidates in that rank band exhausted).
    ///
    /// Complete buckets are skipped by `pull_small`.
    pub fn mark_complete(&mut self, bucket_idx: usize) {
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
                .buckets
                .get(idx)
                .and_then(FrontierBucket::peek_smallest)
                .is_some_and(|first| first.rank > best_rank);

            if should_complete {
                self.complete
                    .get_mut(idx)
                    .iter_mut()
                    .for_each(|flag| **flag = true);
            }
        }
    }

    /// Total number of entries in non-complete buckets.
    #[must_use]
    pub fn len(&self) -> usize {
        let complete_bucket_entries = self
            .buckets
            .iter()
            .enumerate()
            .filter(|(idx, _)| self.complete.get(*idx).copied().unwrap_or(true))
            .map(|(_, bucket)| bucket.len())
            .sum::<usize>();
        self.total_count.saturating_sub(complete_bucket_entries)
    }

    /// Whether the frontier is empty (all buckets empty or complete).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.buckets.iter().enumerate().all(|(idx, bucket)| {
            let is_complete = self.complete.get(idx).copied().unwrap_or(true);
            is_complete || bucket.is_empty()
        })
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

    /// Map a rank in `[0.0, 1.0]` to a bucket index.
    ///
    /// Uses `self.buckets.len()` (not `self.config.bucket_count`) so that
    /// buckets created by `median_split` are reachable by subsequent pushes.
    fn rank_to_bucket(&self, rank: f32) -> usize {
        let current_count = self.buckets.len();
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

    // P05.M2.11 — median_split reduces bucket size
    #[test]
    fn p05_m2_11_median_split_reduces_size() {
        let config = FrontierConfig {
            bucket_count: 4,
            pull_size: 4,
            split_threshold: 3,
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

    // P05.M2.06 — accessors
    #[test]
    fn p05_m2_06_accessors() {
        let config = FrontierConfig {
            bucket_count: 4,
            pull_size: 2,
            split_threshold: 16,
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
                split_threshold: 64
            }
            .validate()
            .is_err()
        );

        assert!(
            FrontierConfig {
                bucket_count: 8,
                pull_size: 0,
                split_threshold: 64
            }
            .validate()
            .is_err()
        );

        assert!(
            FrontierConfig {
                bucket_count: 8,
                pull_size: 4,
                split_threshold: 0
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

        let first_pull = frontier.pull_small(8);
        assert_eq!(first_pull.len(), 3);
        let second_pull = frontier.pull_small(8);
        assert_eq!(second_pull.len(), 3);
        assert_eq!(second_pull.first().map(|e| e.node), Some(make_node(3)));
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
}
