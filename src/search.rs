//! Baseline search primitives for Phase 04 milestone.
//!
//! Search stays intentionally simple:
//! - cosine distance is computed against the current graph row store
//! - upper levels use greedy descent
//! - base level uses a bounded beam with a visited bitset
//! - deterministic ordering is by distance then `NodeId`
//! - deleted nodes are ignored and filtered from final output

use crate::config::{DfrrConfig, EfSearch};
use crate::errors::{GraphError, SearchError};
use crate::graph::FlatGraph;
use crate::types::NodeId;
use crate::vectors::VectorStore;
use std::cmp::Ordering;
use std::collections::hash_map::DefaultHasher;
use std::collections::{HashMap, HashSet, VecDeque};
use std::hash::{Hash, Hasher};
use std::time::{Duration, Instant};

/// Cache entry count cap for default query signature cache.
const DEFAULT_QUERY_SIGNATURE_CACHE_CAPACITY: usize = 256;
/// Time-to-live window for query signature cache entries.
const DEFAULT_QUERY_SIGNATURE_TTL: Duration = Duration::from_mins(5);
/// Bounded number of signatures to keep per entry.
const MAX_CACHED_SIGNATURE_LEN: usize = 8;
/// Default attempt score weight when converting trace metrics to signal score.
const SEARCH_SIGNAL_ATTEMPT_WEIGHT: u16 = 50;
/// Default cache score weight when converting trace metrics to signal score.
const SEARCH_SIGNAL_CACHE_WEIGHT: u16 = 30;
/// Default overlap score weight when converting trace metrics to signal score.
const SEARCH_SIGNAL_OVERLAP_WEIGHT: u16 = 20;
/// Small-severity score ceiling for trace signal classing.
const SEARCH_SIGNAL_SMALL_CEILING: u16 = 33;
/// Medium-severity score ceiling for trace signal classing.
const SEARCH_SIGNAL_MEDIUM_CEILING: u16 = 66;
/// Score boundary above which cache locality is treated as a signal.
const SEARCH_SIGNAL_CACHE_MISS_THRESHOLD: u16 = 45;
/// Score boundary above which attempts/attempt budget pressure is treated as a signal.
const SEARCH_SIGNAL_ATTEMPT_PRESSURE_THRESHOLD: u16 = 45;
/// Score boundary above which recall drift is treated as a signal.
const SEARCH_SIGNAL_OVERLAP_LOSS_THRESHOLD: u16 = 30;

/// Search mode controls how retries and fallbacks are applied.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SearchMode {
    /// Single-pass fast path with no retries.
    Fast,
    /// Conservative retries for tight nearest-neighbor gaps.
    Balanced,
    /// Retry to max attempts independent of local ambiguity signals.
    Exact,
    /// Increase effort when early ambiguity is detected.
    Adaptive,
}

/// Preset selection for the supported search-policy profiles.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SearchPolicyPreset {
    /// Single-pass behavior with no retries.
    Fast,
    /// Bounded low-latency behavior with ambiguity gating.
    Balanced,
    /// Deterministic escalation to max attempts.
    Exact,
    /// Adaptive escalation on ambiguous top-k neighborhoods.
    Adaptive,
}

/// Coarse severity bands for trace signals.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum SearchSignalSeverity {
    /// Trace behavior is near baseline.
    Small,
    /// Trace behavior is mildly elevated.
    Medium,
    /// Trace behavior is materially different.
    Large,
}

/// Categorical signal codes for ergonomically exposing trace shifts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SearchSignalCode {
    /// Locality and recall are within expected bounds.
    Stable,
    /// Cache locality is the primary contributor.
    CacheLocalityDrift,
    /// Retry pressure is the primary contributor.
    RetryAmplification,
    /// Recall overlap is showing drift.
    RecallDrift,
    /// Both cache and retry pressure are elevated.
    CombinedDrift,
}

/// Aggregate trace signal for a query workload snapshot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SearchTraceSignal {
    /// Severity bucket for the signal.
    pub severity: SearchSignalSeverity,
    /// Coded reason for the delta.
    pub code: SearchSignalCode,
    /// Weighted score in `[0, 100]`.
    pub score: u8,
    /// Attempt pressure normalized as `[0, 100]`.
    pub attempt_pressure_norm: u8,
    /// Cache miss pressure normalized as `[0, 100]`.
    pub cache_miss_norm: u8,
    /// Overlap-loss pressure normalized as `[0, 100]`.
    pub overlap_loss_norm: u8,
}

/// Runtime metrics needed to classify query-trace shift.
#[derive(Debug, Clone, Copy)]
pub struct SearchTraceMetrics {
    /// Mean attempts used per query.
    pub avg_attempts: f64,
    /// Mean cache-hit ratio in `[0, 1]`.
    pub cache_hit_rate: f64,
    /// Optional overlap ratio in `[0, 1]` versus an expected top-k.
    /// When `None`, recall drift is not included in the signal.
    pub avg_overlap: Option<f64>,
    /// Search policy attempt budget used for normalization.
    pub max_attempts: u8,
}

impl SearchTraceMetrics {
    /// Convert metrics into an ergonomics-friendly signal.
    pub fn classify(self) -> SearchTraceSignal {
        let safe_avg_attempts = if self.avg_attempts.is_finite() && self.avg_attempts >= 0.0 {
            self.avg_attempts
        } else {
            0.0
        };
        let safe_cache_hit_rate = if self.cache_hit_rate.is_finite() && self.cache_hit_rate >= 0.0 {
            self.cache_hit_rate.min(1.0)
        } else {
            0.0
        };
        let safe_overlap = match self.avg_overlap {
            Some(raw_overlap) if raw_overlap.is_finite() && raw_overlap >= 0.0 => {
                raw_overlap.min(1.0)
            },
            Some(_) => 0.0,
            None => 1.0,
        };

        let max_attempts = u16::from(self.max_attempts.max(1));
        let attempt_pressure_norm =
            to_u16_percent((safe_avg_attempts / f64::from(max_attempts)).clamp(0.0, 1.0));
        let cache_miss_norm = to_u16_percent((1.0 - safe_cache_hit_rate).clamp(0.0, 1.0));
        let overlap_loss_norm = to_u16_percent((1.0 - safe_overlap).clamp(0.0, 1.0));

        let score = ((attempt_pressure_norm * SEARCH_SIGNAL_ATTEMPT_WEIGHT
            + cache_miss_norm * SEARCH_SIGNAL_CACHE_WEIGHT
            + overlap_loss_norm * SEARCH_SIGNAL_OVERLAP_WEIGHT)
            / (SEARCH_SIGNAL_ATTEMPT_WEIGHT
                + SEARCH_SIGNAL_CACHE_WEIGHT
                + SEARCH_SIGNAL_OVERLAP_WEIGHT))
            .min(100);

        let severity = if score <= SEARCH_SIGNAL_SMALL_CEILING {
            SearchSignalSeverity::Small
        } else if score <= SEARCH_SIGNAL_MEDIUM_CEILING {
            SearchSignalSeverity::Medium
        } else {
            SearchSignalSeverity::Large
        };

        let code = match (
            attempt_pressure_norm >= SEARCH_SIGNAL_ATTEMPT_PRESSURE_THRESHOLD,
            cache_miss_norm >= SEARCH_SIGNAL_CACHE_MISS_THRESHOLD,
            overlap_loss_norm >= SEARCH_SIGNAL_OVERLAP_LOSS_THRESHOLD,
        ) {
            (true, true, _) => SearchSignalCode::CombinedDrift,
            (_, false, true) => SearchSignalCode::RecallDrift,
            (true, false, false) => SearchSignalCode::RetryAmplification,
            (false, true, false) => SearchSignalCode::CacheLocalityDrift,
            _ => SearchSignalCode::Stable,
        };

        SearchTraceSignal {
            severity,
            code,
            score: u8::try_from(score).unwrap_or(100),
            attempt_pressure_norm: u8::try_from(attempt_pressure_norm).unwrap_or(100),
            cache_miss_norm: u8::try_from(cache_miss_norm).unwrap_or(100),
            overlap_loss_norm: u8::try_from(overlap_loss_norm).unwrap_or(100),
        }
    }
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "percentile math clamps each value to [0, 100] before rounding"
)]
#[expect(
    clippy::cast_sign_loss,
    reason = "percentile math clamps values to non-negative ranges"
)]
const fn to_u16_percent(value: f64) -> u16 {
    (value * 100.0).round() as u16
}

/// Search behavior controls for per-query adaptation and retrying.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SearchPolicy {
    /// Retry/search mode.
    pub mode: SearchMode,
    /// Maximum retry attempts for this query.
    pub max_attempts: u8,
    /// Margin required between the top two scores to stop retrying.
    pub ambiguity_margin: f64,
    /// Growth factor for `ef_search` between attempts.
    pub ef_growth_factor: f64,
    /// Optional cap for `ef_search` during escalations.
    pub max_ef_search: u32,
    /// Extra ANN candidates to inspect exactly after base result collection.
    pub tiny_exact_rerank_neighbors: u8,
}

impl SearchPolicy {
    /// Fast single-pass policy.
    pub const fn fast() -> Self {
        Self {
            mode: SearchMode::Fast,
            max_attempts: 1,
            ambiguity_margin: 0.0,
            ef_growth_factor: 1.0,
            max_ef_search: 0,
            tiny_exact_rerank_neighbors: 0,
        }
    }

    /// Balanced policy with bounded retries for low-confidence neighbors.
    pub const fn balanced() -> Self {
        Self {
            mode: SearchMode::Balanced,
            max_attempts: 3,
            ambiguity_margin: 0.0025,
            ef_growth_factor: 1.8,
            max_ef_search: 4_096,
            tiny_exact_rerank_neighbors: 4,
        }
    }

    /// Exact policy that escalates for deterministic attempts.
    pub const fn exact() -> Self {
        Self {
            mode: SearchMode::Exact,
            max_attempts: 5,
            ambiguity_margin: 0.0,
            ef_growth_factor: 2.0,
            max_ef_search: 16_384,
            tiny_exact_rerank_neighbors: 8,
        }
    }

    /// Adaptive policy with rerank feedback and bounded retries.
    pub const fn adaptive() -> Self {
        Self {
            mode: SearchMode::Adaptive,
            max_attempts: 5,
            ambiguity_margin: 0.01,
            ef_growth_factor: 2.0,
            max_ef_search: 8_192,
            tiny_exact_rerank_neighbors: 6,
        }
    }

    /// Build a policy from a stable preset.
    pub const fn from_preset(preset: SearchPolicyPreset) -> Self {
        match preset {
            SearchPolicyPreset::Fast => Self::fast(),
            SearchPolicyPreset::Balanced => Self::balanced(),
            SearchPolicyPreset::Exact => Self::exact(),
            SearchPolicyPreset::Adaptive => Self::adaptive(),
        }
    }

    const fn max_allowed_ef_search(self) -> u32 {
        self.max_ef_search
    }

    const fn allows_retry(self) -> bool {
        self.max_attempts > 1 && !matches!(self.mode, SearchMode::Fast)
    }

    fn should_retry(self, attempt: u8, results: &[SearchResult], top_k: usize) -> bool {
        if attempt >= self.max_attempts || !self.allows_retry() {
            return false;
        }
        if top_k <= 1 || results.len() < 2 {
            return false;
        }

        match self.mode {
            SearchMode::Fast => false,
            SearchMode::Exact => true,
            SearchMode::Balanced | SearchMode::Adaptive => {
                let first_two = results.first().zip(results.get(1));
                if let Some((best, second)) = first_two {
                    return best.score - second.score < self.ambiguity_margin;
                }
                false
            },
        }
    }

    fn next_ef_search(self, current: u32, node_count: usize) -> u32 {
        let scaled = (f64::from(current) * self.ef_growth_factor).ceil();
        let next = if scaled.is_finite() && scaled > f64::from(current) {
            if scaled > f64::from(u32::MAX) {
                u32::MAX
            } else {
                Self::f64_to_u32_round_down(scaled)
            }
        } else {
            current.saturating_add(1)
        };

        let max_ef = if self.max_allowed_ef_search() == 0 {
            u32::MAX
        } else {
            self.max_allowed_ef_search()
        };
        let node_cap = u32::try_from(node_count).unwrap_or(u32::MAX);
        let cap = std::cmp::min(node_cap, max_ef);
        if cap == 0 {
            return current;
        }
        next.min(cap)
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "scaled is bounded by the u32 max before conversion"
    )]
    #[expect(
        clippy::cast_sign_loss,
        reason = "scaled is expected to remain non-negative"
    )]
    const fn f64_to_u32_round_down(value: f64) -> u32 {
        value as u32
    }
}

/// Typed search configuration for baseline `P04.M2` query path.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DfrrSearchConfig {
    /// Beam width for base-layer search and visited expansion.
    pub ef_search: EfSearch,
    /// Search policy for retries and optional rerank.
    pub policy: SearchPolicy,
}

impl DfrrSearchConfig {
    /// New configuration with explicit search width.
    pub const fn new(ef_search: u32) -> Self {
        Self {
            ef_search: EfSearch::new_unchecked(ef_search),
            policy: SearchPolicy::balanced(),
        }
    }

    /// Build from a global config, keeping the search width only.
    pub const fn from_dfrr_config(config: DfrrConfig) -> Self {
        Self {
            ef_search: EfSearch::new_unchecked(config.ef_search),
            policy: SearchPolicy::balanced(),
        }
    }

    /// Set a policy on top of search width.
    #[must_use]
    pub const fn with_policy(mut self, policy: SearchPolicy) -> Self {
        self.policy = policy;
        self
    }

    /// Ensure `ef_search` is safe and non-zero.
    pub const fn validate(self) -> Result<(), SearchError> {
        if self.ef_search.value() == 0 {
            return Err(SearchError::InvalidEfSearch {
                value: self.ef_search.value(),
            });
        }
        if self.policy.max_attempts == 0 {
            return Err(SearchError::InvalidSearchAttempts {
                value: self.policy.max_attempts,
            });
        }
        Ok(())
    }
}

/// Query execution state for bounded retry behavior and query-signal cache.
#[derive(Debug)]
pub struct SearchState {
    signature_cache: SearchSignatureCache,
    attempts_used: u8,
}

impl SearchState {
    /// Create default state with compact bounded cache and session-like TTL.
    pub fn new() -> Self {
        Self {
            signature_cache: SearchSignatureCache::new(
                DEFAULT_QUERY_SIGNATURE_CACHE_CAPACITY,
                DEFAULT_QUERY_SIGNATURE_TTL,
            ),
            attempts_used: 0,
        }
    }

    /// Build search state with a custom cache.
    pub fn with_signature_cache(capacity: usize, ttl: Duration) -> Self {
        Self {
            signature_cache: SearchSignatureCache::new(capacity, ttl),
            attempts_used: 0,
        }
    }

    /// Number of attempts used by the last execution.
    pub const fn attempts_used(&self) -> u8 {
        self.attempts_used
    }

    const fn reset_attempts(&mut self) {
        self.attempts_used = 0;
    }

    const fn set_attempts(&mut self, attempts: u8) {
        self.attempts_used = attempts;
    }
}

impl Default for SearchState {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Debug)]
struct SearchSignatureCache {
    capacity: usize,
    ttl: Duration,
    order: VecDeque<u64>,
    entries: HashMap<u64, CachedQuerySignature>,
}

#[derive(Debug)]
struct CachedQuerySignature {
    signature: Vec<SearchResult>,
    top_k: usize,
    last_seen_at: Instant,
}

impl SearchSignatureCache {
    const fn is_disabled(&self) -> bool {
        self.capacity == 0
    }

    fn new(capacity: usize, ttl: Duration) -> Self {
        Self {
            capacity,
            ttl,
            order: VecDeque::new(),
            entries: HashMap::new(),
        }
    }

    fn prune_stale(&mut self, now: Instant) {
        if self.ttl.is_zero() {
            self.entries.clear();
            self.order.clear();
            return;
        }
        self.order.retain(|key| {
            self.entries
                .get(key)
                .is_some_and(|entry| now.duration_since(entry.last_seen_at) < self.ttl)
        });
        let keys: HashSet<u64> = self.order.iter().copied().collect();
        self.entries.retain(|key, _| keys.contains(key));
    }

    fn get(&mut self, key: u64, top_k: usize) -> Option<Vec<SearchResult>> {
        if self.is_disabled() {
            return None;
        }
        let now = Instant::now();
        self.prune_stale(now);
        let entry = self.entries.get_mut(&key)?;
        if top_k > entry.top_k {
            return None;
        }
        if top_k > MAX_CACHED_SIGNATURE_LEN {
            return None;
        }
        if now.duration_since(entry.last_seen_at) >= self.ttl {
            self.entries.remove(&key);
            self.order.retain(|queued| *queued != key);
            return None;
        }

        entry.last_seen_at = now;
        Self::touch(&mut self.order, key);
        let end = std::cmp::min(top_k, entry.signature.len());
        Some(entry.signature.get(0..end).unwrap_or(&[]).to_vec())
    }

    fn touch(order: &mut VecDeque<u64>, key: u64) {
        if let Some(found) = order.iter().position(|queued| *queued == key) {
            order.remove(found);
        }
        order.push_back(key);
    }

    fn insert(&mut self, key: u64, results: &[SearchResult], top_k: usize) {
        if self.is_disabled() {
            return;
        }
        let now = Instant::now();

        let entry = CachedQuerySignature {
            signature: results
                .iter()
                .take(MAX_CACHED_SIGNATURE_LEN)
                .cloned()
                .collect(),
            top_k,
            last_seen_at: now,
        };
        self.entries.insert(key, entry);
        Self::touch(&mut self.order, key);
        while self.order.len() > self.capacity {
            if let Some(oldest) = self.order.pop_front() {
                self.entries.remove(&oldest);
            }
        }
    }
}

/// Search result with deterministic ordering fields.
#[derive(Debug, Clone, PartialEq)]
pub struct SearchResult {
    /// Matched node identifier.
    pub node: NodeId,
    /// Higher score means stronger cosine affinity.
    pub score: f64,
}

/// Search result bundled with expansion statistics.
///
/// Mirrors `DfrrSearchResult` from the DFRR kernel, enabling fair
/// hardware-independent comparisons between search algorithms using
/// distance evaluations as the cost metric.
#[derive(Debug, Clone)]
pub struct SearchResultWithStats {
    /// Top-k search results.
    pub results: Vec<SearchResult>,
    /// Total distance evaluations (greedy descent + base-level beam + rerank).
    pub expansions: usize,
}

#[derive(Clone, Copy, Debug)]
struct Candidate {
    node: NodeId,
    distance: f64,
}

struct SearchContext<'a> {
    query: &'a [f32],
    query_norm_squared: f64,
    deleted_bitmap: Option<&'a [u8]>,
    scratch: &'a mut [f32],
    expansions: usize,
}

fn signature_key(
    graph: &FlatGraph,
    vectors: &impl VectorStore,
    query: &[f32],
    top_k: usize,
    deleted: Option<&[u8]>,
    config: DfrrSearchConfig,
) -> Result<u64, SearchError> {
    let base = graph.level(0)?;
    let mut hasher = DefaultHasher::new();
    graph.level_count().hash(&mut hasher);
    base.node_count().hash(&mut hasher);
    base.max_neighbors().hash(&mut hasher);
    vectors.len().hash(&mut hasher);
    vectors.dimension().hash(&mut hasher);
    top_k.hash(&mut hasher);
    config.ef_search.value().hash(&mut hasher);
    (config.policy.mode as u8).hash(&mut hasher);
    config.policy.max_attempts.hash(&mut hasher);
    config.policy.tiny_exact_rerank_neighbors.hash(&mut hasher);
    config.policy.ambiguity_margin.to_bits().hash(&mut hasher);
    config.policy.ef_growth_factor.to_bits().hash(&mut hasher);
    match deleted {
        Some(deleted_bitmap) => {
            1_u8.hash(&mut hasher);
            deleted_bitmap.len().hash(&mut hasher);
            for byte in deleted_bitmap {
                byte.hash(&mut hasher);
            }
        },
        None => {
            0_u8.hash(&mut hasher);
        },
    }

    query.len().hash(&mut hasher);
    for raw in query {
        raw.to_bits().hash(&mut hasher);
    }
    Ok(hasher.finish())
}

#[expect(
    clippy::cast_precision_loss,
    reason = "overlap fraction denominator is small relative to query top-k in this workload"
)]
fn compute_overlap_fraction(results: &[SearchResult], expected: &[NodeId], top_k: usize) -> f64 {
    let denominator = top_k.min(expected.len()).max(1);
    if results.is_empty() {
        return 0.0;
    }

    let mut overlap_count = 0.0_f64;
    for result in results.iter().take(top_k).map(|result| result.node) {
        if expected.contains(&result) {
            overlap_count += 1.0;
        }
    }

    let denominator_f64 = denominator as f64;
    (overlap_count / denominator_f64).clamp(0.0, 1.0)
}

/// Search from an entered graph using the baseline algorithm.
pub fn search(
    graph: &FlatGraph,
    vectors: &impl VectorStore,
    query: &[f32],
    top_k: usize,
    config: DfrrSearchConfig,
) -> Result<Vec<SearchResult>, SearchError> {
    let mut state = SearchState::new();
    search_with_deleted_and_state(graph, vectors, query, top_k, config, None, &mut state)
}

/// Search from an entered graph, returning results bundled with expansion statistics.
///
/// This is the stats-instrumented variant of [`search()`]. It counts every
/// `cosine_distance` evaluation across greedy descent, base-level beam, and
/// optional exact rerank — enabling hardware-independent cost comparisons
/// between search algorithms.
pub fn search_with_stats(
    graph: &FlatGraph,
    vectors: &impl VectorStore,
    query: &[f32],
    top_k: usize,
    config: DfrrSearchConfig,
) -> Result<SearchResultWithStats, SearchError> {
    let mut state = SearchState::new();
    let (results, expansions) =
        search_core(graph, vectors, query, top_k, config, None, &mut state)?;
    Ok(SearchResultWithStats {
        results,
        expansions,
    })
}

/// Search with an optional deleted-node bitmap.
pub fn search_with_deleted(
    graph: &FlatGraph,
    vectors: &impl VectorStore,
    query: &[f32],
    top_k: usize,
    config: DfrrSearchConfig,
    deleted: Option<&[u8]>,
) -> Result<Vec<SearchResult>, SearchError> {
    let mut state = SearchState::new();
    search_with_deleted_and_state(graph, vectors, query, top_k, config, deleted, &mut state)
}

/// Search with an optional deleted-node bitmap and external search state.
pub fn search_with_deleted_and_state(
    graph: &FlatGraph,
    vectors: &impl VectorStore,
    query: &[f32],
    top_k: usize,
    config: DfrrSearchConfig,
    deleted: Option<&[u8]>,
    state: &mut SearchState,
) -> Result<Vec<SearchResult>, SearchError> {
    Ok(search_with_deleted_and_state_and_signal(
        graph, vectors, query, top_k, config, deleted, None, state,
    )?
    .0)
}

/// Search with optional deleted-node bitmap and optional expected overlap baseline.
pub fn search_with_signal(
    graph: &FlatGraph,
    vectors: &impl VectorStore,
    query: &[f32],
    top_k: usize,
    config: DfrrSearchConfig,
    expected: Option<&[NodeId]>,
) -> Result<(Vec<SearchResult>, SearchTraceSignal), SearchError> {
    let mut state = SearchState::new();
    search_with_deleted_and_state_and_signal(
        graph, vectors, query, top_k, config, None, expected, &mut state,
    )
}

/// Search with deleted-node bitmap and optional expected overlap baseline.
pub fn search_with_deleted_and_signal(
    graph: &FlatGraph,
    vectors: &impl VectorStore,
    query: &[f32],
    top_k: usize,
    config: DfrrSearchConfig,
    deleted: Option<&[u8]>,
    expected: Option<&[NodeId]>,
) -> Result<(Vec<SearchResult>, SearchTraceSignal), SearchError> {
    let mut state = SearchState::new();
    search_with_deleted_and_state_and_signal(
        graph, vectors, query, top_k, config, deleted, expected, &mut state,
    )
}

/// Search with deleted-node bitmap, optional overlap baseline, and external state.
pub fn search_with_deleted_and_state_and_signal(
    graph: &FlatGraph,
    vectors: &impl VectorStore,
    query: &[f32],
    top_k: usize,
    config: DfrrSearchConfig,
    deleted: Option<&[u8]>,
    expected: Option<&[NodeId]>,
    state: &mut SearchState,
) -> Result<(Vec<SearchResult>, SearchTraceSignal), SearchError> {
    let (results, _expansions) = search_core(graph, vectors, query, top_k, config, deleted, state)?;
    let attempts = f64::from(state.attempts_used());
    let cache_hit_rate = if state.attempts_used() == 0 { 1.0 } else { 0.0 };
    let avg_overlap = expected
        .map(|expected_nodes| compute_overlap_fraction(&results, expected_nodes, top_k.max(1)));

    let signal = SearchTraceMetrics {
        avg_attempts: attempts,
        cache_hit_rate,
        avg_overlap,
        max_attempts: config.policy.max_attempts,
    }
    .classify();

    Ok((results, signal))
}

/// Precondition checks shared by all search paths: config, graph/vector
/// counts, level consistency, deleted bitmap, dimension, and query norm.
fn validate_search_preconditions<'a>(
    graph: &FlatGraph,
    vectors: &impl VectorStore,
    query: &[f32],
    config: DfrrSearchConfig,
    deleted: Option<&'a [u8]>,
) -> Result<(usize, Option<&'a [u8]>, f64), SearchError> {
    config.validate()?;
    let base = graph.level(0)?;
    let node_count = base.node_count();
    if node_count != vectors.len() {
        return Err(SearchError::GraphVectorCountMismatch {
            graph_nodes: base.node_count_u32()?,
            vector_nodes: vectors
                .len()
                .try_into()
                .map_err(|_| SearchError::CapacityOverflow {
                    context: "vector count conversion",
                    value: vectors.len(),
                })?,
        });
    }

    validate_level_count(graph)?;
    validate_layout_nodes(graph, node_count)?;
    let deleted_bitmap = validate_deleted_bitmap(deleted, node_count)?;

    let expected_dimension = vectors.dimension();
    if expected_dimension != query.len() {
        return Err(SearchError::DimensionMismatch {
            expected: expected_dimension,
            found: query.len(),
        });
    }

    let query_norm_squared = validate_query_vector(query)?;
    Ok((node_count, deleted_bitmap, query_norm_squared))
}

fn search_core(
    graph: &FlatGraph,
    vectors: &impl VectorStore,
    query: &[f32],
    top_k: usize,
    config: DfrrSearchConfig,
    deleted: Option<&[u8]>,
    state: &mut SearchState,
) -> Result<(Vec<SearchResult>, usize), SearchError> {
    if top_k == 0 || query.is_empty() {
        state.reset_attempts();
        return Ok((Vec::new(), 0));
    }

    let (node_count, deleted_bitmap, query_norm_squared) =
        validate_search_preconditions(graph, vectors, query, config, deleted)?;

    if node_count == 0 {
        state.reset_attempts();
        return Ok((Vec::new(), 0));
    }

    state.reset_attempts();
    let query_signature_key = signature_key(graph, vectors, query, top_k, deleted, config)?;
    if let Some(cached) = state.signature_cache.get(query_signature_key, top_k) {
        state.set_attempts(0);
        return Ok((cached, 0));
    }

    let expected_dimension = vectors.dimension();
    let mut scratch = vec![0.0_f32; expected_dimension];
    let mut search_context = SearchContext {
        query,
        query_norm_squared,
        deleted_bitmap,
        scratch: scratch.as_mut_slice(),
        expansions: 0,
    };
    let mut current_ef = config.ef_search.value();
    let mut attempt: u8 = 0;
    let mut results = Vec::new();
    let policy = config.policy;

    let level_count = graph.level_count();
    while attempt < policy.max_attempts {
        attempt = attempt.saturating_add(1);
        state.set_attempts(attempt);

        let mut candidates = search_level_greedy_and_base(
            graph,
            vectors,
            level_count,
            &mut search_context,
            current_ef,
        )?;
        if policy.tiny_exact_rerank_neighbors > 0 {
            candidates = exact_rerank(
                graph,
                vectors,
                &mut search_context,
                &candidates,
                usize::from(policy.tiny_exact_rerank_neighbors),
            )?;
        }

        results = candidates;
        results.truncate(top_k);

        if results.len() > 1 {
            results.sort_by(compare_results);
        }
        if top_k == 1 {
            break;
        }
        if !policy.should_retry(attempt, &results, top_k) {
            break;
        }
        if current_ef >= u32::try_from(node_count).unwrap_or(u32::MAX) {
            break;
        }

        current_ef = policy.next_ef_search(current_ef, node_count);
    }

    if policy.max_attempts > 0 && results.len() >= top_k && top_k <= MAX_CACHED_SIGNATURE_LEN {
        state
            .signature_cache
            .insert(query_signature_key, &results, top_k);
    }
    state.set_attempts(attempt);
    let expansions = search_context.expansions;
    Ok((results, expansions))
}

fn search_level_greedy_and_base(
    graph: &FlatGraph,
    vectors: &impl VectorStore,
    level_count: usize,
    search_context: &mut SearchContext<'_>,
    ef_search: u32,
) -> Result<Vec<SearchResult>, SearchError> {
    let mut enterpoint = graph.enterpoint().ok_or(SearchError::MissingEnterpoint)?;
    for level_index in (1..level_count).rev() {
        let level = u8::try_from(level_index).map_err(|_| SearchError::CapacityOverflow {
            context: "level index conversion",
            value: level_index,
        })?;
        enterpoint = greedy_search_level(graph, vectors, level, enterpoint, search_context)?;
    }

    let candidates = search_base_level(
        graph.level(0)?,
        vectors,
        enterpoint,
        ef_search as usize,
        search_context,
    )?;

    let mut results = Vec::new();
    for candidate in candidates {
        if is_deleted(search_context.deleted_bitmap, candidate.node)? {
            continue;
        }
        results.push(SearchResult {
            node: candidate.node,
            score: (1.0 - candidate.distance).max(0.0),
        });
    }
    results.sort_by(compare_results);
    Ok(results)
}

fn exact_rerank(
    graph: &FlatGraph,
    vectors: &impl VectorStore,
    search_context: &mut SearchContext<'_>,
    baseline: &[SearchResult],
    neighbor_lookahead: usize,
) -> Result<Vec<SearchResult>, SearchError> {
    if baseline.is_empty() || neighbor_lookahead == 0 {
        return Ok(baseline.to_vec());
    }

    let base = graph.level(0)?;
    let cap = baseline
        .len()
        .saturating_mul(neighbor_lookahead.saturating_add(1))
        .max(1);
    let mut candidate_nodes: HashSet<NodeId> = HashSet::with_capacity(cap);
    for item in baseline {
        candidate_nodes.insert(item.node);
        if candidate_nodes.len() >= cap {
            break;
        }

        let neighbors = base.active_neighbors(item.node)?;
        for neighbor in neighbors.into_iter().take(neighbor_lookahead) {
            candidate_nodes.insert(neighbor);
            if candidate_nodes.len() >= cap {
                break;
            }
        }
        if candidate_nodes.len() >= cap {
            break;
        }
    }

    let mut reranked = Vec::with_capacity(candidate_nodes.len());
    for node in candidate_nodes {
        if is_deleted(search_context.deleted_bitmap, node)? {
            continue;
        }

        let distance = cosine_distance_to_node(
            vectors,
            node,
            search_context.query,
            search_context.query_norm_squared,
            search_context.scratch,
        )?;
        search_context.expansions += 1;
        reranked.push(SearchResult {
            node,
            score: (1.0 - distance).max(0.0),
        });
    }

    reranked.sort_by(compare_results);
    Ok(reranked)
}

const fn validate_level_count(graph: &FlatGraph) -> Result<(), SearchError> {
    let level_count = graph.level_count();
    if level_count == 0 {
        return Err(SearchError::MissingEnterpoint);
    }
    Ok(())
}

fn validate_layout_nodes(graph: &FlatGraph, expected_nodes: usize) -> Result<(), SearchError> {
    let expected_nodes_u32 =
        u32::try_from(expected_nodes).map_err(|_| SearchError::CapacityOverflow {
            context: "node count conversion",
            value: expected_nodes,
        })?;

    for level in 0..graph.level_count() {
        let level_graph =
            graph.level(
                u8::try_from(level).map_err(|_| SearchError::CapacityOverflow {
                    context: "level index conversion",
                    value: level,
                })?,
            )?;
        let level_nodes_u32 = level_graph.node_count_u32()?;
        if level_nodes_u32 != expected_nodes_u32 {
            return Err(SearchError::InconsistentGraphLevels {
                level: u8::try_from(level).map_err(|_| SearchError::CapacityOverflow {
                    context: "level index conversion",
                    value: level,
                })?,
                found: level_nodes_u32,
                expected: expected_nodes_u32,
            });
        }
    }

    Ok(())
}

const fn validate_deleted_bitmap(
    deleted: Option<&[u8]>,
    node_count: usize,
) -> Result<Option<&[u8]>, SearchError> {
    let Some(deleted) = deleted else {
        return Ok(None);
    };

    if deleted.len() != node_count {
        return Err(SearchError::InvalidDeletedBitmapLength {
            expected: node_count,
            found: deleted.len(),
        });
    }

    Ok(Some(deleted))
}

fn validate_query_vector(query: &[f32]) -> Result<f64, SearchError> {
    if query.is_empty() {
        return Err(SearchError::InvalidQueryVector {
            reason: "query vector must not be empty",
        });
    }

    let mut norm_squared = 0.0_f64;
    for value in query {
        if !value.is_finite() {
            return Err(SearchError::InvalidQueryVector {
                reason: "query vector contains non-finite value",
            });
        }
        let value = f64::from(*value);
        norm_squared += value * value;
    }

    if !norm_squared.is_finite() || norm_squared <= 0.0 {
        return Err(SearchError::InvalidQueryVector {
            reason: "query vector has zero or non-finite norm",
        });
    }

    Ok(norm_squared)
}

fn cosine_distance_to_node(
    vectors: &impl VectorStore,
    node: NodeId,
    query: &[f32],
    query_norm_squared: f64,
    scratch: &mut [f32],
) -> Result<f64, SearchError> {
    vectors.dequantize_into(node, scratch)?;

    // Validate stored values (separate from math for Accelerate compatibility).
    for &v in scratch.iter() {
        if !v.is_finite() {
            return Err(SearchError::InvalidQueryVector {
                reason: "stored vector contains non-finite value",
            });
        }
    }

    // Accelerated f32 dot product + sum-of-squares, cast to f64 for final cosine.
    let numerator = f64::from(crate::accelerate::dot_f32(query, scratch));
    let denominator = f64::from(crate::accelerate::sum_squares_f32(scratch));

    if denominator <= 0.0 {
        return Ok(1.0);
    }

    let denom = (query_norm_squared * denominator).sqrt();
    if denom <= 0.0 || !denom.is_finite() {
        return Ok(1.0);
    }

    let mut cosine = numerator / denom;
    cosine = cosine.clamp(-1.0, 1.0);
    Ok(1.0 - cosine)
}

fn greedy_search_level(
    graph: &FlatGraph,
    vectors: &impl VectorStore,
    level: u8,
    mut current: NodeId,
    search_context: &mut SearchContext<'_>,
) -> Result<NodeId, SearchError> {
    let layer = graph.level(level)?;

    loop {
        let mut next = current;
        let mut next_distance = cosine_distance_to_node(
            vectors,
            current,
            search_context.query,
            search_context.query_norm_squared,
            search_context.scratch,
        )?;
        search_context.expansions += 1;

        for neighbor in layer.active_neighbors(current)? {
            if is_deleted(search_context.deleted_bitmap, neighbor)? {
                continue;
            }

            let candidate_distance = cosine_distance_to_node(
                vectors,
                neighbor,
                search_context.query,
                search_context.query_norm_squared,
                search_context.scratch,
            )?;
            search_context.expansions += 1;
            if compare_candidates(
                Candidate {
                    node: neighbor,
                    distance: candidate_distance,
                },
                Candidate {
                    node: next,
                    distance: next_distance,
                },
            ) == Ordering::Less
            {
                next = neighbor;
                next_distance = candidate_distance;
            }
        }

        if next == current {
            return Ok(current);
        }
        current = next;
    }
}

fn search_base_level(
    layer: &crate::graph::LevelGraph,
    vectors: &impl VectorStore,
    start: NodeId,
    ef_search: usize,
    search_context: &mut SearchContext<'_>,
) -> Result<Vec<Candidate>, SearchError> {
    let node_count = layer.node_count();
    let mut visited = vec![false; node_count];

    let start_index = start.try_to_usize().map_err(GraphError::from)?;
    if start_index >= visited.len() {
        return Err(SearchError::Graph(GraphError::InvalidNodeIndex {
            node: start.as_u32(),
            node_count: layer.node_count_u32()?,
        }));
    }

    if let Some(start_slot) = visited.get_mut(start_index) {
        *start_slot = true;
    } else {
        return Err(SearchError::Graph(GraphError::InvalidNodeIndex {
            node: start.as_u32(),
            node_count: layer.node_count_u32()?,
        }));
    }
    let mut candidates = Vec::new();
    let mut to_process = Vec::new();
    let start_distance = cosine_distance_to_node(
        vectors,
        start,
        search_context.query,
        search_context.query_norm_squared,
        search_context.scratch,
    )?;
    search_context.expansions += 1;
    insert_ordered(
        &mut candidates,
        Candidate {
            node: start,
            distance: start_distance,
        },
    );
    insert_ordered(
        &mut to_process,
        Candidate {
            node: start,
            distance: start_distance,
        },
    );

    let mut cursor = 0usize;
    while cursor < to_process.len() {
        let Some(current) = to_process.get(cursor).copied() else {
            break;
        };
        cursor += 1;

        let Some(worst) = candidates.last().copied() else {
            break;
        };
        let layer_node_count = layer.node_count_u32()?;

        if compare_candidates(current, worst) == Ordering::Greater {
            continue;
        }

        for neighbor in layer.active_neighbors(current.node)? {
            if is_deleted(search_context.deleted_bitmap, neighbor)? {
                continue;
            }

            let neighbor_index = neighbor.try_to_usize().map_err(GraphError::from)?;
            let was_visited = visited.get_mut(neighbor_index).ok_or_else(|| {
                SearchError::Graph(GraphError::InvalidNodeIndex {
                    node: neighbor.as_u32(),
                    node_count: layer_node_count,
                })
            })?;
            if *was_visited {
                continue;
            }
            *was_visited = true;

            let candidate_distance = cosine_distance_to_node(
                vectors,
                neighbor,
                search_context.query,
                search_context.query_norm_squared,
                search_context.scratch,
            )?;
            search_context.expansions += 1;
            let candidate = Candidate {
                node: neighbor,
                distance: candidate_distance,
            };

            if candidates.len() < ef_search {
                insert_ordered(&mut candidates, candidate);
                insert_ordered(&mut to_process, candidate);
            } else if compare_candidates(candidate, worst) == Ordering::Less {
                insert_ordered(&mut candidates, candidate);
                candidates.pop();
                insert_ordered(&mut to_process, candidate);
            }
        }
    }

    Ok(candidates)
}

fn is_deleted(deleted_bitmap: Option<&[u8]>, node: NodeId) -> Result<bool, SearchError> {
    let Some(bitmap) = deleted_bitmap else {
        return Ok(false);
    };

    let index = node.try_to_usize().map_err(GraphError::from)?;
    let raw = bitmap.get(index).copied().unwrap_or(0u8);
    Ok(raw != 0)
}

fn insert_ordered(list: &mut Vec<Candidate>, candidate: Candidate) {
    let insertion_point = list
        .partition_point(|existing| compare_candidates(*existing, candidate) != Ordering::Greater);
    list.insert(insertion_point, candidate);
}

fn compare_candidates(left: Candidate, right: Candidate) -> Ordering {
    match left
        .distance
        .partial_cmp(&right.distance)
        .unwrap_or_else(|| left.distance.to_bits().cmp(&right.distance.to_bits()))
    {
        Ordering::Equal => left.node.as_u32().cmp(&right.node.as_u32()),
        ordering => ordering,
    }
}

fn compare_results(left: &SearchResult, right: &SearchResult) -> Ordering {
    match right
        .score
        .partial_cmp(&left.score)
        .unwrap_or_else(|| right.score.to_bits().cmp(&left.score.to_bits()))
    {
        Ordering::Equal => left.node.as_u32().cmp(&right.node.as_u32()),
        ordering => ordering,
    }
}

#[cfg(test)]
mod tests {
    use super::{
        DfrrSearchConfig, SearchError, SearchPolicy, SearchPolicyPreset, SearchSignalCode,
        SearchSignalSeverity, SearchTraceMetrics, search, search_with_stats,
    };
    use crate::{DfrrConfig, Float32Vectors, build_graph};

    fn tiny_fixture() -> Result<(crate::FlatGraph, Float32Vectors), Box<dyn std::error::Error>> {
        let vectors = Float32Vectors::from_f32(&[
            vec![1.0_f32, 0.0_f32],
            vec![0.0_f32, 1.0_f32],
            vec![0.9_f32, 0.1_f32],
            vec![0.3_f32, 0.7_f32],
        ])?;
        let config = DfrrConfig {
            max_neighbors: 4,
            ef_construction: 16,
            ef_search: 8,
            max_levels: 4,
        };
        let mut graph = crate::FlatGraph::new(config.max_levels, config.max_neighbors)?;
        let _ = build_graph(&mut graph, &vectors, config)?;
        Ok((graph, vectors))
    }

    #[test]
    fn p04_m2_07_nearest_neighbor_on_tiny_dataset() -> Result<(), Box<dyn std::error::Error>> {
        let (graph, vectors) = tiny_fixture()?;
        let query = [0.95_f32, 0.05_f32];

        let results = search(&graph, &vectors, &query, 1, DfrrSearchConfig::new(16))?;
        let neighbor = results
            .first()
            .map(|item| item.node)
            .ok_or(SearchError::MissingEnterpoint)?;
        assert_eq!(neighbor.as_u32(), 0);
        Ok(())
    }

    #[test]
    fn p04_m2_08_deterministic_tie_breaking() -> Result<(), Box<dyn std::error::Error>> {
        let vectors = Float32Vectors::from_f32(&[
            vec![1.0_f32, 0.0_f32],
            vec![1.0_f32, 0.0_f32],
            vec![0.0_f32, 1.0_f32],
        ])?;
        let config = DfrrConfig {
            max_neighbors: 4,
            ef_construction: 16,
            ef_search: 8,
            max_levels: 4,
        };
        let mut graph = crate::FlatGraph::new(config.max_levels, config.max_neighbors)?;
        let _ = build_graph(&mut graph, &vectors, config)?;

        let query = [1.0_f32, 0.0_f32];
        let results = search(&graph, &vectors, &query, 2, DfrrSearchConfig::new(16))?;

        assert_eq!(results.len(), 2);
        assert_eq!(results[0].node.as_u32(), 0);
        assert_eq!(results[1].node.as_u32(), 1);
        assert!((results[0].score - results[1].score).abs() < 1e-6);
        Ok(())
    }

    #[test]
    fn p04_m2_09_empty_index_returns_empty() -> Result<(), Box<dyn std::error::Error>> {
        let graph = crate::FlatGraph::new(1, 4)?;
        let vectors = Float32Vectors::from_f32(&Vec::<Vec<f32>>::new())?;
        let query = [];
        let results = search(&graph, &vectors, &query, 3, DfrrSearchConfig::new(4))?;
        assert!(results.is_empty());
        Ok(())
    }

    #[test]
    fn p04_m2_15_search_policy_preset_exposure() -> Result<(), Box<dyn std::error::Error>> {
        assert_eq!(
            SearchPolicy::from_preset(SearchPolicyPreset::Fast),
            SearchPolicy::fast()
        );
        assert_eq!(
            SearchPolicy::from_preset(SearchPolicyPreset::Balanced),
            SearchPolicy::balanced()
        );
        assert_eq!(
            SearchPolicy::from_preset(SearchPolicyPreset::Exact),
            SearchPolicy::exact()
        );
        assert_eq!(
            SearchPolicy::from_preset(SearchPolicyPreset::Adaptive),
            SearchPolicy::adaptive()
        );

        Ok(())
    }

    #[test]
    fn p04_m2_17_search_trace_signal_classification() {
        let stable = SearchTraceMetrics {
            avg_attempts: 1.0,
            cache_hit_rate: 1.0,
            avg_overlap: Some(0.95),
            max_attempts: 5,
        }
        .classify();
        assert_eq!(stable.severity, SearchSignalSeverity::Small);
        assert_eq!(stable.code, SearchSignalCode::Stable);

        let without_overlap = SearchTraceMetrics {
            avg_attempts: 2.0,
            cache_hit_rate: 0.5,
            avg_overlap: None,
            max_attempts: 5,
        }
        .classify();
        assert_eq!(without_overlap.overlap_loss_norm, 0);

        let stressed = SearchTraceMetrics {
            avg_attempts: 5.0,
            cache_hit_rate: 0.0,
            avg_overlap: Some(0.4),
            max_attempts: 5,
        }
        .classify();
        assert_eq!(stressed.severity, SearchSignalSeverity::Large);
        assert!(matches!(
            stressed.code,
            SearchSignalCode::CombinedDrift | SearchSignalCode::RetryAmplification
        ));
    }

    #[test]
    fn p04_m4_08_ef_search_rejects_zero() -> Result<(), Box<dyn std::error::Error>> {
        let error = DfrrSearchConfig::new(0).validate();
        assert!(matches!(
            error,
            Err(SearchError::InvalidEfSearch { value }) if value == 0
        ));

        let ok = DfrrSearchConfig::new(1).validate();
        assert!(ok.is_ok());
        Ok(())
    }

    #[test]
    fn p06_m1_01_search_with_stats_tracks_expansions() -> Result<(), Box<dyn std::error::Error>> {
        let (graph, vectors) = tiny_fixture()?;
        let query = [0.95_f32, 0.05_f32];

        let stats_result =
            search_with_stats(&graph, &vectors, &query, 2, DfrrSearchConfig::new(16))?;

        assert!(!stats_result.results.is_empty(), "should find results");
        assert!(
            stats_result.expansions > 0,
            "should have performed distance evaluations"
        );

        // Results should match the non-stats variant.
        let plain_results = search(&graph, &vectors, &query, 2, DfrrSearchConfig::new(16))?;
        assert_eq!(stats_result.results.len(), plain_results.len());
        for (stats_item, plain_item) in stats_result.results.iter().zip(plain_results.iter()) {
            assert_eq!(stats_item.node, plain_item.node);
            assert!(
                (stats_item.score - plain_item.score).abs() < 1e-9,
                "scores should be identical"
            );
        }

        Ok(())
    }

    #[test]
    fn p06_m1_02_search_with_stats_empty_returns_zero_expansions()
    -> Result<(), Box<dyn std::error::Error>> {
        let graph = crate::FlatGraph::new(1, 4)?;
        let vectors = Float32Vectors::from_f32(&Vec::<Vec<f32>>::new())?;
        let query = [];

        let stats_result =
            search_with_stats(&graph, &vectors, &query, 3, DfrrSearchConfig::new(4))?;
        assert!(stats_result.results.is_empty());
        assert_eq!(stats_result.expansions, 0);

        Ok(())
    }
}
