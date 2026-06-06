//! Real DFRR kernel implementation with keyed ready-state orchestration.
//!
//! The kernel owns a runtime FSM keyed by collection/snapshot identity. Ready
//! state is coalesced across concurrent warm/search callers. Explicit
//! warm/materialize calls may restore or build ready state, while search
//! requires an already-warmed binding and never hides a heavyweight first-query
//! build.

use crate::build::build_graph_cancellable;
use crate::config::{
    ClusteringConfig, DfrrReadyStateConfigFingerprint, DfrrResolvedVectorRuntimePathKind,
    DfrrVectorRuntimePathKind, QueryRankStrategyKind,
};
use crate::dfrr::clustering::build_clustered_rank_index_with_algorithm_cancellable;
use crate::dfrr::rank::{ClusterId, QueryRankStrategy, RankIndex};
use crate::dfrr::search::{DfrrLoopConfig, DfrrSearchMetrics, dfrr_search_with_strategy};
use crate::graph::FlatGraph;
use crate::snapshot::DfrrStateIdentity;
use crate::types::{NodeId, SegmentId};
use crate::vectors::{
    BinaryVectors, Float32Vectors, LegacyContiguousVectorStore, SegmentedFloatVectors,
    StoredVectorSlice, VectorStore,
};
use semantic_code_shared::{CancellationToken, ErrorClass, ErrorCode, ErrorEnvelope};
use semantic_code_vector::{
    ExactVectorRowSource, ExactVectorRowView, KernelSearchStats, PublishedGenerationKernelSource,
    VectorIndex, VectorIndexStateKey, VectorKernel, VectorKernelKind, VectorKernelWarmContext,
    VectorKernelWarmSource, VectorMatch, VectorSearchBackend, VectorSearchOutput,
};
use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::thread;
use std::time::Duration;
use tracing::instrument;

pub use crate::config::DfrrKernelConfig;

const DEFERRED_PERSIST_MAX_IN_FLIGHT: usize = 2;

/// Lazily-initialized DFRR state built from a `VectorIndex`.
#[derive(Debug)]
pub(crate) struct DfrrReadyState {
    pub(crate) graph: FlatGraph,
    pub(crate) vectors: DfrrVectorRuntimeStore,
    pub(crate) configured_vector_runtime_path: DfrrVectorRuntimePathKind,
    pub(crate) resolved_vector_runtime_path: DfrrResolvedVectorRuntimePathKind,
    pub(crate) binary_vectors: BinaryVectors,
    pub(crate) rank_index: RankIndex,
    /// Resolved query-aware routing strategy built from config at init time.
    pub(crate) query_strategy: QueryRankStrategy,
    /// Maps DFRR `NodeId(i)` → original string ID from `VectorIndex`.
    pub(crate) node_to_id: Vec<Box<str>>,
    /// PQ upper bound for search-time frontier ordering (Phase 09).
    /// Constructed from `ShadowPQCollector` at build/promotion time.
    /// `None` when PQ data is unavailable or `PQDecision` is `Skip`.
    pub(crate) pq_bound: Option<crate::dfrr::ub::PQBound>,
    /// Landmark index for triangle-inequality lower bounds.
    /// Built at index time from farthest-point sampling.
    /// `None` when landmark build config is disabled or vectors are empty.
    pub(crate) landmark_index: Option<crate::dfrr::landmarks::LandmarkIndex>,
}

#[derive(Debug, Clone)]
pub(crate) enum DfrrVectorRuntimeStore {
    Legacy(Float32Vectors),
    Segmented(SegmentedFloatVectors),
}

impl DfrrVectorRuntimeStore {
    #[must_use]
    pub(crate) const fn resolved_path(&self) -> DfrrResolvedVectorRuntimePathKind {
        match self {
            Self::Legacy(_) => DfrrResolvedVectorRuntimePathKind::LegacyVectorIndexV0,
            Self::Segmented(_) => DfrrResolvedVectorRuntimePathKind::SegmentedSourceV1,
        }
    }

    #[must_use]
    pub(crate) fn dimension(&self) -> usize {
        match self {
            Self::Legacy(vectors) => vectors.dimension(),
            Self::Segmented(vectors) => vectors.dimension(),
        }
    }

    #[cfg(test)]
    #[must_use]
    pub(crate) fn len(&self) -> usize {
        match self {
            Self::Legacy(vectors) => vectors.len(),
            Self::Segmented(vectors) => vectors.len(),
        }
    }

    pub(crate) fn materialize_legacy_contiguous(&self) -> Result<Float32Vectors, ErrorEnvelope> {
        match self {
            Self::Legacy(vectors) => Ok(vectors.clone()),
            Self::Segmented(vectors) => vectors.to_legacy_contiguous().map_err(|error| {
                ErrorEnvelope::unexpected(
                    ErrorCode::new("vector", "dfrr_segmented_materialize_legacy"),
                    format!(
                        "failed to materialize segmented vectors as contiguous floats: {error}"
                    ),
                    ErrorClass::NonRetriable,
                )
            }),
        }
    }
}

enum DfrrVectorRuntimeStoreRef<'a> {
    Legacy(LegacyContiguousVectorStore<'a>),
    Segmented(&'a SegmentedFloatVectors),
}

impl VectorStore for DfrrVectorRuntimeStoreRef<'_> {
    fn len(&self) -> usize {
        match self {
            Self::Legacy(vectors) => vectors.len(),
            Self::Segmented(vectors) => vectors.len(),
        }
    }

    fn dimension(&self) -> usize {
        match self {
            Self::Legacy(vectors) => vectors.dimension(),
            Self::Segmented(vectors) => vectors.dimension(),
        }
    }

    fn vector_slice(&self, node: NodeId) -> Result<StoredVectorSlice<'_>, crate::VectorStoreError> {
        match self {
            Self::Legacy(vectors) => vectors.vector_slice(node),
            Self::Segmented(vectors) => vectors.vector_slice(node),
        }
    }

    fn dequantize_into(
        &self,
        node: NodeId,
        output: &mut [f32],
    ) -> Result<(), crate::VectorStoreError> {
        match self {
            Self::Legacy(vectors) => vectors.dequantize_into(node, output),
            Self::Segmented(vectors) => vectors.dequantize_into(node, output),
        }
    }

    fn prefetch_node(&self, node: NodeId) {
        match self {
            Self::Legacy(vectors) => vectors.prefetch_node(node),
            Self::Segmented(vectors) => vectors.prefetch_node(node),
        }
    }
}

impl DfrrReadyState {
    pub(crate) fn legacy_contiguous_vectors(&self) -> Result<Float32Vectors, ErrorEnvelope> {
        self.vectors.materialize_legacy_contiguous()
    }

    #[must_use]
    const fn search_vector_store(&self) -> DfrrVectorRuntimeStoreRef<'_> {
        match &self.vectors {
            DfrrVectorRuntimeStore::Legacy(vectors) => {
                DfrrVectorRuntimeStoreRef::Legacy(LegacyContiguousVectorStore::new(vectors))
            },
            DfrrVectorRuntimeStore::Segmented(vectors) => {
                DfrrVectorRuntimeStoreRef::Segmented(vectors)
            },
        }
    }
}

/// Real DFRR kernel that implements `VectorKernel`.
///
/// Ready-state ownership stays inside the shared kernel singleton, but state is
/// keyed by collection identity plus a stable payload fingerprint so multiple
/// collections can safely share one `Arc<dyn VectorKernel>`.
pub struct DfrrKernel {
    config: DfrrKernelConfig,
    config_fingerprint: DfrrReadyStateConfigFingerprint,
    entries: RwLock<HashMap<KernelStateKey, Arc<ReadyEntry>>>,
    bindings: RwLock<HashMap<VectorIndexStateKey, WarmBinding>>,
    deferred_persist: DeferredPersistRuntime,
    /// Optional snapshot directory retained for explicit warm / error metadata.
    default_snapshot_dir: RwLock<Option<PathBuf>>,
}

impl std::fmt::Debug for DfrrKernel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DfrrKernel")
            .field("config", &self.config)
            .field("config_fingerprint", &self.config_fingerprint)
            .field(
                "entry_count",
                &self.entries.read().map(|guard| guard.len()).ok(),
            )
            .field(
                "binding_count",
                &self.bindings.read().map(|guard| guard.len()).ok(),
            )
            .field(
                "deferred_persist",
                &self.deferred_persist.snapshot_counts().ok(),
            )
            .field(
                "default_snapshot_dir",
                &self
                    .default_snapshot_dir
                    .read()
                    .map(|guard| guard.clone())
                    .ok(),
            )
            .finish()
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct KernelStateKey {
    collection_identity: Arc<str>,
    state_fingerprint: u64,
    config_fingerprint: DfrrReadyStateConfigFingerprint,
    dimension: u32,
    active_count: usize,
}

impl KernelStateKey {
    fn from_index(
        index: &VectorIndex,
        collection_identity: Arc<str>,
        config_fingerprint: DfrrReadyStateConfigFingerprint,
    ) -> Self {
        Self {
            collection_identity,
            state_fingerprint: index.state_fingerprint(),
            config_fingerprint,
            dimension: index.dimension(),
            active_count: index.active_count(),
        }
    }
}

#[derive(Debug, Clone)]
struct WarmBinding {
    index_state: VectorIndexStateKey,
    ready_key: KernelStateKey,
    snapshot_dir: Option<PathBuf>,
    allow_persist: bool,
    requested_vector_runtime_path: DfrrVectorRuntimePathKind,
}

impl WarmBinding {
    fn from_context(
        index: &VectorIndex,
        context: &VectorKernelWarmContext,
        config_fingerprint: DfrrReadyStateConfigFingerprint,
        requested_vector_runtime_path: DfrrVectorRuntimePathKind,
    ) -> Self {
        let collection_identity = Arc::<str>::from(context.collection_identity.clone());
        Self {
            index_state: index.state_key(),
            ready_key: KernelStateKey::from_index(index, collection_identity, config_fingerprint),
            snapshot_dir: context.snapshot_dir.clone(),
            allow_persist: context.allow_persist,
            requested_vector_runtime_path,
        }
    }
}

#[derive(Debug, Clone)]
enum EntryState {
    Absent,
    Restoring,
    Building,
    Ready(Arc<DfrrReadyState>),
    Failed,
    Cancelled,
}

#[derive(Debug)]
struct ReadyEntry {
    state: Mutex<EntryState>,
    notify: Condvar,
}

impl ReadyEntry {
    const fn new() -> Self {
        Self {
            state: Mutex::new(EntryState::Absent),
            notify: Condvar::new(),
        }
    }
}

#[derive(Debug, Clone, Copy)]
enum EntryPhase {
    Restoring,
    Building,
}

impl EntryPhase {
    const fn into_state(self) -> EntryState {
        match self {
            Self::Restoring => EntryState::Restoring,
            Self::Building => EntryState::Building,
        }
    }
}

#[derive(Debug)]
enum EntryWork {
    Ready(Arc<DfrrReadyState>),
    Wait,
    Leader,
}

#[derive(Debug)]
enum SearchEntryWork {
    Ready(Arc<DfrrReadyState>),
    Wait,
    Missing,
    Unavailable(&'static str),
}

#[derive(Debug, Clone, Copy)]
struct DfrrSearchVariant {
    query_strategy: QueryRankStrategy,
    loop_config: DfrrLoopConfig,
}

struct DfrrSearchVariantFactory;

impl DfrrSearchVariantFactory {
    const fn from_ready_state(
        state: &DfrrReadyState,
        loop_config: DfrrLoopConfig,
    ) -> DfrrSearchVariant {
        DfrrSearchVariant {
            query_strategy: state.query_strategy,
            loop_config,
        }
    }

    const fn from_kernel_defaults(
        kernel: &DfrrKernel,
        state: &DfrrReadyState,
    ) -> DfrrSearchVariant {
        Self::from_ready_state(state, kernel.config.loop_config)
    }
}

struct DfrrReadyStateCoordinator<'a> {
    kernel: &'a DfrrKernel,
}

#[derive(Debug, Clone)]
struct DeferredPersistRuntime {
    max_in_flight: usize,
    state: Arc<DeferredPersistState>,
}

#[derive(Debug, Default, Clone, Copy)]
struct DeferredPersistCounts {
    in_flight: usize,
    scheduled: u64,
    completed: u64,
    failed: u64,
    cancelled: u64,
}

#[derive(Debug)]
struct DeferredPersistState {
    counts: Mutex<DeferredPersistCounts>,
    notify: Condvar,
}

#[derive(Debug)]
struct DeferredPersistTask {
    snapshot_dir: PathBuf,
    state: Arc<DfrrReadyState>,
    identity: DfrrStateIdentity,
}

impl DeferredPersistRuntime {
    fn new(max_in_flight: usize) -> Self {
        Self {
            max_in_flight: max_in_flight.max(1),
            state: Arc::new(DeferredPersistState {
                counts: Mutex::new(DeferredPersistCounts::default()),
                notify: Condvar::new(),
            }),
        }
    }

    fn schedule(
        &self,
        task: DeferredPersistTask,
        cancellation: Option<&CancellationToken>,
    ) -> Result<(), ErrorEnvelope> {
        let Some(cancellation) = cancellation.cloned() else {
            return self.schedule_uncancellable(task);
        };

        let mut counts = self
            .state
            .counts
            .lock()
            .map_err(|_| kernel_lock_error("deferred_persist_counts_lock"))?;
        while counts.in_flight >= self.max_in_flight {
            if cancellation.is_cancelled() {
                counts.cancelled = counts.cancelled.saturating_add(1);
                return Err(cancelled_ready_state_error("deferred-persist-wait"));
            }
            let (next_counts, _) = self
                .state
                .notify
                .wait_timeout(counts, Duration::from_millis(25))
                .map_err(|_| kernel_lock_error("deferred_persist_counts_wait"))?;
            counts = next_counts;
        }
        counts.in_flight = counts.in_flight.saturating_add(1);
        counts.scheduled = counts.scheduled.saturating_add(1);
        drop(counts);

        let shared = Arc::clone(&self.state);
        thread::spawn(move || {
            if cancellation.is_cancelled() {
                finish_deferred_persist(shared.as_ref(), DeferredPersistOutcome::Cancelled, None);
                return;
            }

            let result =
                crate::snapshot::write_dfrr_state(&task.snapshot_dir, &task.state, &task.identity);
            match result {
                Ok(()) => finish_deferred_persist(
                    shared.as_ref(),
                    DeferredPersistOutcome::Completed,
                    Some(task.snapshot_dir),
                ),
                Err(error) => {
                    tracing::warn!(
                        snapshot_dir = %task.snapshot_dir.display(),
                        %error,
                        "failed to persist DFRR state on deferred lane (non-fatal)"
                    );
                    finish_deferred_persist(
                        shared.as_ref(),
                        DeferredPersistOutcome::Failed,
                        Some(task.snapshot_dir),
                    );
                },
            }
        });
        Ok(())
    }

    fn schedule_uncancellable(&self, task: DeferredPersistTask) -> Result<(), ErrorEnvelope> {
        let mut counts = self
            .state
            .counts
            .lock()
            .map_err(|_| kernel_lock_error("deferred_persist_counts_lock"))?;
        while counts.in_flight >= self.max_in_flight {
            let (next_counts, _) = self
                .state
                .notify
                .wait_timeout(counts, Duration::from_millis(25))
                .map_err(|_| kernel_lock_error("deferred_persist_counts_wait"))?;
            counts = next_counts;
        }
        counts.in_flight = counts.in_flight.saturating_add(1);
        counts.scheduled = counts.scheduled.saturating_add(1);
        drop(counts);

        let shared = Arc::clone(&self.state);
        thread::spawn(move || {
            let result =
                crate::snapshot::write_dfrr_state(&task.snapshot_dir, &task.state, &task.identity);
            match result {
                Ok(()) => finish_deferred_persist(
                    shared.as_ref(),
                    DeferredPersistOutcome::Completed,
                    Some(task.snapshot_dir),
                ),
                Err(error) => {
                    tracing::warn!(
                        snapshot_dir = %task.snapshot_dir.display(),
                        %error,
                        "failed to persist DFRR state on deferred lane (non-fatal)"
                    );
                    finish_deferred_persist(
                        shared.as_ref(),
                        DeferredPersistOutcome::Failed,
                        Some(task.snapshot_dir),
                    );
                },
            }
        });
        Ok(())
    }

    #[cfg(test)]
    fn wait_for_idle(&self) -> Result<(), ErrorEnvelope> {
        let mut counts = self
            .state
            .counts
            .lock()
            .map_err(|_| kernel_lock_error("deferred_persist_counts_lock"))?;
        while counts.in_flight > 0 {
            let (next_counts, _) = self
                .state
                .notify
                .wait_timeout(counts, Duration::from_millis(25))
                .map_err(|_| kernel_lock_error("deferred_persist_counts_wait"))?;
            counts = next_counts;
        }
        Ok(())
    }

    fn snapshot_counts(&self) -> Result<DeferredPersistCounts, ErrorEnvelope> {
        self.state
            .counts
            .lock()
            .map_err(|_| kernel_lock_error("deferred_persist_counts_lock"))
            .map(|counts| *counts)
    }
}

#[derive(Debug, Clone, Copy)]
enum DeferredPersistOutcome {
    Completed,
    Failed,
    Cancelled,
}

fn finish_deferred_persist(
    shared: &DeferredPersistState,
    outcome: DeferredPersistOutcome,
    snapshot_dir: Option<PathBuf>,
) {
    let Ok(mut counts) = shared.counts.lock() else {
        return;
    };
    counts.in_flight = counts.in_flight.saturating_sub(1);
    match outcome {
        DeferredPersistOutcome::Completed => counts.completed = counts.completed.saturating_add(1),
        DeferredPersistOutcome::Failed => counts.failed = counts.failed.saturating_add(1),
        DeferredPersistOutcome::Cancelled => counts.cancelled = counts.cancelled.saturating_add(1),
    }
    drop(counts);
    if let Some(snapshot_dir) = snapshot_dir {
        tracing::info!(
            snapshot_dir = %snapshot_dir.display(),
            outcome = ?outcome,
            "finished deferred DFRR persistence task"
        );
    }
    shared.notify.notify_all();
}

impl<'a> DfrrReadyStateCoordinator<'a> {
    const fn new(kernel: &'a DfrrKernel) -> Self {
        Self { kernel }
    }

    fn ensure_ready(&self, index: &VectorIndex) -> Result<Arc<DfrrReadyState>, ErrorEnvelope> {
        let binding = self.binding_for_search(index)?;
        self.ensure_search_ready_for(&binding, None)
    }

    fn binding_for_search(&self, index: &VectorIndex) -> Result<WarmBinding, ErrorEnvelope> {
        let state_key = index.state_key();
        if let Ok(guard) = self.kernel.bindings.read()
            && let Some(binding) = guard.get(&state_key)
        {
            return Ok(binding.clone());
        }
        Err(missing_search_binding_error(
            index,
            self.kernel
                .default_snapshot_dir
                .read()
                .ok()
                .and_then(|guard| guard.clone())
                .as_deref(),
            self.kernel.config_fingerprint,
        ))
    }

    fn register_binding(&self, binding: WarmBinding) -> Result<(), ErrorEnvelope> {
        self.kernel
            .bindings
            .write()
            .map_err(|_| kernel_lock_error("bindings_write"))?
            .insert(binding.index_state, binding);
        Ok(())
    }

    fn promote_binding(&self, binding: &WarmBinding) -> Result<(), ErrorEnvelope> {
        {
            let mut guard = self
                .kernel
                .bindings
                .write()
                .map_err(|_| kernel_lock_error("bindings_write"))?;
            guard.retain(|state_key, existing| {
                existing.ready_key.collection_identity.as_ref()
                    != binding.ready_key.collection_identity.as_ref()
                    || *state_key == binding.index_state
            });
            guard.insert(binding.index_state, binding.clone());
        }
        self.kernel
            .entries
            .write()
            .map_err(|_| kernel_lock_error("entries_write"))?
            .retain(|key, _| {
                key.collection_identity.as_ref() != binding.ready_key.collection_identity.as_ref()
                    || *key == binding.ready_key
            });
        Ok(())
    }

    fn entry_for_key(&self, key: &KernelStateKey) -> Result<Arc<ReadyEntry>, ErrorEnvelope> {
        let mut guard = self
            .kernel
            .entries
            .write()
            .map_err(|_| kernel_lock_error("entries_write"))?;
        Ok(Arc::clone(
            guard
                .entry(key.clone())
                .or_insert_with(|| Arc::new(ReadyEntry::new())),
        ))
    }

    fn ensure_search_ready_for(
        &self,
        binding: &WarmBinding,
        cancellation: Option<&CancellationToken>,
    ) -> Result<Arc<DfrrReadyState>, ErrorEnvelope> {
        let entry = self.entry_for_key(&binding.ready_key)?;

        loop {
            match DfrrKernel::inspect_entry_for_search(&entry)? {
                SearchEntryWork::Ready(state) => return Ok(state),
                SearchEntryWork::Wait => DfrrKernel::wait_for_ready_state(&entry, cancellation)?,
                SearchEntryWork::Missing => return Err(missing_ready_state_error(binding)),
                SearchEntryWork::Unavailable(state) => {
                    return Err(unavailable_ready_state_error(binding, state));
                },
            }
        }
    }

    fn ensure_warm_ready_for(
        &self,
        index: &VectorIndex,
        binding: &WarmBinding,
        cancellation: Option<&CancellationToken>,
    ) -> Result<Arc<DfrrReadyState>, ErrorEnvelope> {
        let entry = self.entry_for_key(&binding.ready_key)?;

        loop {
            if binding.snapshot_dir.is_some() {
                let work = DfrrKernel::claim_terminal_phase(&entry, EntryPhase::Restoring)?;
                self.register_binding(binding.clone())?;
                match work {
                    EntryWork::Ready(state) => return Ok(state),
                    EntryWork::Wait => {
                        DfrrKernel::wait_for_ready_state(&entry, cancellation)?;
                        continue;
                    },
                    EntryWork::Leader => {},
                }

                match DfrrKernel::try_restore_ready_state(binding, cancellation) {
                    Ok(Some(state)) => {
                        self.publish_ready_state(&entry, binding, &state)?;
                        return Ok(state);
                    },
                    Ok(None) => match DfrrKernel::promote_restore_to_building(&entry)? {
                        EntryWork::Ready(state) => return Ok(state),
                        EntryWork::Wait => {
                            DfrrKernel::wait_for_ready_state(&entry, cancellation)?;
                            continue;
                        },
                        EntryWork::Leader => {},
                    },
                    Err(error) => {
                        DfrrKernel::publish_error_state(&entry, &error)?;
                        return Err(error);
                    },
                }
            } else {
                let work = DfrrKernel::claim_terminal_phase(&entry, EntryPhase::Building)?;
                self.register_binding(binding.clone())?;
                match work {
                    EntryWork::Ready(state) => return Ok(state),
                    EntryWork::Wait => {
                        DfrrKernel::wait_for_ready_state(&entry, cancellation)?;
                        continue;
                    },
                    EntryWork::Leader => {},
                }
            }

            match self.build_ready_state(index, binding, cancellation) {
                Ok(state) => {
                    self.publish_ready_state(&entry, binding, &state)?;
                    return Ok(state);
                },
                Err(error) => {
                    DfrrKernel::publish_error_state(&entry, &error)?;
                    return Err(error);
                },
            }
        }
    }

    fn publish_ready_state(
        &self,
        entry: &ReadyEntry,
        binding: &WarmBinding,
        state: &Arc<DfrrReadyState>,
    ) -> Result<(), ErrorEnvelope> {
        let mut guard = entry
            .state
            .lock()
            .map_err(|_| kernel_lock_error("entry_state_lock"))?;
        *guard = EntryState::Ready(Arc::clone(state));
        drop(guard);
        entry.notify.notify_all();
        self.promote_binding(binding)?;
        Ok(())
    }

    fn build_ready_state(
        &self,
        index: &VectorIndex,
        binding: &WarmBinding,
        cancellation: Option<&CancellationToken>,
    ) -> Result<Arc<DfrrReadyState>, ErrorEnvelope> {
        let state = Arc::new(build_dfrr_state(index, &self.kernel.config, cancellation)?);
        if binding.allow_persist
            && let Some(snapshot_dir) = binding.snapshot_dir.as_deref()
        {
            let identity = persisted_identity(binding)?;
            let task = DeferredPersistTask {
                snapshot_dir: snapshot_dir.to_path_buf(),
                state: Arc::clone(&state),
                identity,
            };
            if let Err(error) = self.kernel.deferred_persist.schedule(task, cancellation) {
                tracing::warn!(
                    snapshot_dir = %snapshot_dir.display(),
                    %error,
                    "failed to schedule deferred DFRR persistence (non-fatal)"
                );
            }
        }
        Ok(state)
    }

    fn build_ready_state_from_source(
        &self,
        binding: &WarmBinding,
        source: &PublishedGenerationKernelSource,
        cancellation: Option<&CancellationToken>,
    ) -> Result<Arc<DfrrReadyState>, ErrorEnvelope> {
        let state = Arc::new(build_dfrr_state_from_rows(
            source.exact_rows(),
            &self.kernel.config,
            cancellation,
        )?);
        if binding.allow_persist
            && let Some(snapshot_dir) = binding.snapshot_dir.as_deref()
        {
            let identity = persisted_identity(binding)?;
            let task = DeferredPersistTask {
                snapshot_dir: snapshot_dir.to_path_buf(),
                state: Arc::clone(&state),
                identity,
            };
            if let Err(error) = self.kernel.deferred_persist.schedule(task, cancellation) {
                tracing::warn!(
                    snapshot_dir = %snapshot_dir.display(),
                    %error,
                    "failed to schedule deferred DFRR persistence (non-fatal)"
                );
            }
        }
        Ok(state)
    }
}

impl DfrrKernel {
    /// Create a new DFRR kernel with the given configuration.
    #[must_use]
    pub fn new(config: DfrrKernelConfig) -> Self {
        let config_fingerprint = config.ready_state_config_fingerprint();
        Self {
            config,
            config_fingerprint,
            entries: RwLock::new(HashMap::new()),
            bindings: RwLock::new(HashMap::new()),
            deferred_persist: DeferredPersistRuntime::new(DEFERRED_PERSIST_MAX_IN_FLIGHT),
            default_snapshot_dir: RwLock::new(None),
        }
    }

    /// Create a new DFRR kernel with default configuration.
    #[must_use]
    pub fn with_defaults() -> Self {
        Self::new(DfrrKernelConfig::default())
    }

    /// Set the V2 snapshot directory for persisting/restoring DFRR state.
    ///
    /// Must be called before the first search triggers state initialization.
    /// If called after initialization, the directory is stored for future
    /// persistence but the already-built state is not affected.
    pub fn set_snapshot_dir(&self, dir: impl Into<PathBuf>) {
        match self.default_snapshot_dir.write() {
            Ok(mut guard) => {
                *guard = Some(dir.into());
            },
            Err(_) => {
                tracing::warn!("DFRR kernel snapshot-dir lock poisoned; ignoring update");
            },
        }
    }

    /// Search with an explicit per-call loop config override.
    ///
    /// Used by calibration to probe different BQ1 thresholds without
    /// reconstructing the kernel. The `DfrrReadyState` (graph, vectors,
    /// rank index) is shared — only the search parameters change.
    pub fn search_with_loop_config(
        &self,
        index: &VectorIndex,
        query: &[f32],
        limit: usize,
        loop_config: DfrrLoopConfig,
    ) -> semantic_code_shared::Result<VectorSearchOutput> {
        let state = self.ensure_ready(index)?;
        let variant = DfrrSearchVariantFactory::from_ready_state(&state, loop_config);
        let (result, elapsed) = Self::execute_search_variant(&state, query, limit, variant)?;
        build_vector_search_output(&state, &result, elapsed)
    }

    /// In-process sibling of [`search_with_loop_config`] accepting `&DfrrLoopConfig`.
    ///
    /// Useful for callers who already own a built config (e.g., via
    /// [`crate::DfrrLoopConfigBuilder`]) and want to reuse it across many
    /// queries without repeated clone/move cycles. Identical search semantics
    /// to [`search_with_loop_config`]; `DfrrLoopConfig` is `Copy`, so the
    /// implementation simply dereferences the borrow.
    ///
    /// The JSON-string entry point [`search_with_config_override`] remains the
    /// cross-process protocol path; this method is the in-process twin that
    /// skips the serde round-trip.
    pub fn search_with_loop_config_ref(
        &self,
        index: &VectorIndex,
        query: &[f32],
        limit: usize,
        loop_config: &DfrrLoopConfig,
    ) -> semantic_code_shared::Result<VectorSearchOutput> {
        self.search_with_loop_config(index, query, limit, *loop_config)
    }

    /// Ensure the DFRR state is ready for search without triggering a build.
    ///
    /// Search requires an explicit warm binding. If the kernel has not already
    /// been warmed for this `VectorIndexStateKey`, search fails fast instead of
    /// lazily restoring or building state.
    fn ensure_ready(&self, index: &VectorIndex) -> Result<Arc<DfrrReadyState>, ErrorEnvelope> {
        DfrrReadyStateCoordinator::new(self).ensure_ready(index)
    }

    #[cfg(test)]
    fn register_binding(&self, binding: WarmBinding) -> Result<(), ErrorEnvelope> {
        DfrrReadyStateCoordinator::new(self).register_binding(binding)
    }

    #[cfg(test)]
    fn entry_for_key(&self, key: &KernelStateKey) -> Result<Arc<ReadyEntry>, ErrorEnvelope> {
        DfrrReadyStateCoordinator::new(self).entry_for_key(key)
    }

    fn ensure_warm_ready_for(
        &self,
        index: &VectorIndex,
        binding: &WarmBinding,
        cancellation: Option<&CancellationToken>,
    ) -> Result<Arc<DfrrReadyState>, ErrorEnvelope> {
        DfrrReadyStateCoordinator::new(self).ensure_warm_ready_for(index, binding, cancellation)
    }

    fn claim_terminal_phase(
        entry: &ReadyEntry,
        phase: EntryPhase,
    ) -> Result<EntryWork, ErrorEnvelope> {
        let mut guard = entry
            .state
            .lock()
            .map_err(|_| kernel_lock_error("entry_state_lock"))?;

        let outcome = match &*guard {
            EntryState::Ready(state) => EntryWork::Ready(Arc::clone(state)),
            EntryState::Restoring | EntryState::Building => EntryWork::Wait,
            EntryState::Absent | EntryState::Failed | EntryState::Cancelled => {
                *guard = phase.into_state();
                EntryWork::Leader
            },
        };

        drop(guard);
        if matches!(outcome, EntryWork::Leader) {
            entry.notify.notify_all();
        }
        Ok(outcome)
    }

    fn inspect_entry_for_search(entry: &ReadyEntry) -> Result<SearchEntryWork, ErrorEnvelope> {
        let guard = entry
            .state
            .lock()
            .map_err(|_| kernel_lock_error("entry_state_lock"))?;
        let outcome = match &*guard {
            EntryState::Ready(state) => SearchEntryWork::Ready(Arc::clone(state)),
            EntryState::Restoring | EntryState::Building => SearchEntryWork::Wait,
            EntryState::Absent => SearchEntryWork::Missing,
            EntryState::Failed => SearchEntryWork::Unavailable("failed"),
            EntryState::Cancelled => SearchEntryWork::Unavailable("cancelled"),
        };
        drop(guard);
        Ok(outcome)
    }

    fn promote_restore_to_building(entry: &ReadyEntry) -> Result<EntryWork, ErrorEnvelope> {
        let mut guard = entry
            .state
            .lock()
            .map_err(|_| kernel_lock_error("entry_state_lock"))?;

        let outcome = match &*guard {
            EntryState::Ready(state) => EntryWork::Ready(Arc::clone(state)),
            EntryState::Restoring => {
                *guard = EntryState::Building;
                EntryWork::Leader
            },
            EntryState::Building
            | EntryState::Absent
            | EntryState::Failed
            | EntryState::Cancelled => EntryWork::Wait,
        };

        drop(guard);
        if matches!(outcome, EntryWork::Leader) {
            entry.notify.notify_all();
        }
        Ok(outcome)
    }

    fn wait_for_ready_state(
        entry: &ReadyEntry,
        cancellation: Option<&CancellationToken>,
    ) -> Result<(), ErrorEnvelope> {
        let guard = entry
            .state
            .lock()
            .map_err(|_| kernel_lock_error("entry_state_lock"))?;
        let guard = wait_for_entry_state(entry, guard, cancellation)?;
        drop(guard);
        Ok(())
    }

    fn publish_error_state(entry: &ReadyEntry, error: &ErrorEnvelope) -> Result<(), ErrorEnvelope> {
        let next = if error.is_cancelled() {
            EntryState::Cancelled
        } else {
            EntryState::Failed
        };
        let mut guard = entry
            .state
            .lock()
            .map_err(|_| kernel_lock_error("entry_state_lock"))?;
        let publish = !matches!(&*guard, EntryState::Ready(_));
        if publish {
            *guard = next;
        }
        drop(guard);
        if publish {
            entry.notify.notify_all();
        }
        Ok(())
    }

    fn try_restore_ready_state(
        binding: &WarmBinding,
        cancellation: Option<&CancellationToken>,
    ) -> Result<Option<Arc<DfrrReadyState>>, ErrorEnvelope> {
        let Some(snapshot_dir) = binding.snapshot_dir.as_deref() else {
            return Ok(None);
        };
        let identity = persisted_identity(binding)?;
        match crate::snapshot::load_dfrr_state(snapshot_dir, &identity, cancellation) {
            Ok(Some(state)) => Ok(Some(Arc::new(state))),
            Ok(None) => Ok(None),
            Err(crate::errors::SnapshotError::Cancelled { stage }) => {
                Err(cancelled_ready_state_error(stage))
            },
            Err(error) => {
                tracing::warn!(
                    snapshot_dir = %snapshot_dir.display(),
                    error = %error,
                    "persisted DFRR ready state restore failed; rebuilding from source"
                );
                Ok(None)
            },
        }
    }

    fn execute_search_variant(
        state: &DfrrReadyState,
        query: &[f32],
        limit: usize,
        variant: DfrrSearchVariant,
    ) -> semantic_code_shared::Result<(crate::dfrr::search::DfrrSearchResult, Duration)> {
        let search_start = std::time::Instant::now();
        let vector_store = state.search_vector_store();
        let result = dfrr_search_with_strategy(
            &state.graph,
            &vector_store,
            Some(&state.binary_vectors),
            state.pq_bound.as_ref(),
            state.landmark_index.as_ref(),
            query,
            limit,
            &state.rank_index,
            variant.query_strategy,
            variant.loop_config,
        )
        .map_err(|error| {
            ErrorEnvelope::unexpected(
                ErrorCode::new("vector", "dfrr_search"),
                format!("DFRR search failed: {error}"),
                ErrorClass::NonRetriable,
            )
        })?;
        Ok((result, search_start.elapsed()))
    }

    #[cfg(test)]
    fn wait_for_deferred_persist_idle(&self) -> Result<(), ErrorEnvelope> {
        self.deferred_persist.wait_for_idle()
    }
}

impl VectorKernel for DfrrKernel {
    fn kind(&self) -> VectorKernelKind {
        VectorKernelKind::Dfrr
    }

    fn set_snapshot_dir(&self, dir: &std::path::Path) {
        Self::set_snapshot_dir(self, dir.to_path_buf());
    }

    fn warm(
        &self,
        index: &VectorIndex,
        context: &VectorKernelWarmContext,
        cancellation: Option<&CancellationToken>,
    ) -> semantic_code_shared::Result<()> {
        let binding = WarmBinding::from_context(
            index,
            context,
            self.config_fingerprint,
            self.config.vector_runtime_path,
        );
        self.ensure_warm_ready_for(index, &binding, cancellation)
            .map(|_| ())
    }

    fn warm_from_source(
        &self,
        index: &VectorIndex,
        source: VectorKernelWarmSource<'_>,
        context: &VectorKernelWarmContext,
        cancellation: Option<&CancellationToken>,
    ) -> semantic_code_shared::Result<()> {
        match source {
            VectorKernelWarmSource::LegacyVectorIndex(_) => self.warm(index, context, cancellation),
            VectorKernelWarmSource::PublishedGeneration(source) => {
                let binding = WarmBinding::from_context(
                    index,
                    context,
                    self.config_fingerprint,
                    self.config.vector_runtime_path,
                );
                let coordinator = DfrrReadyStateCoordinator::new(self);
                let entry = coordinator.entry_for_key(&binding.ready_key)?;
                loop {
                    if binding.snapshot_dir.is_some() {
                        let work = Self::claim_terminal_phase(&entry, EntryPhase::Restoring)?;
                        coordinator.register_binding(binding.clone())?;
                        match work {
                            EntryWork::Ready(_state) => return Ok(()),
                            EntryWork::Wait => {
                                Self::wait_for_ready_state(&entry, cancellation)?;
                                continue;
                            },
                            EntryWork::Leader => {},
                        }

                        match Self::try_restore_ready_state(&binding, cancellation) {
                            Ok(Some(state)) => {
                                coordinator.publish_ready_state(&entry, &binding, &state)?;
                                return Ok(());
                            },
                            Ok(None) => match Self::promote_restore_to_building(&entry)? {
                                EntryWork::Ready(_state) => return Ok(()),
                                EntryWork::Wait => {
                                    Self::wait_for_ready_state(&entry, cancellation)?;
                                    continue;
                                },
                                EntryWork::Leader => {},
                            },
                            Err(error) => {
                                Self::publish_error_state(&entry, &error)?;
                                return Err(error);
                            },
                        }
                    } else {
                        let work = Self::claim_terminal_phase(&entry, EntryPhase::Building)?;
                        coordinator.register_binding(binding.clone())?;
                        match work {
                            EntryWork::Ready(_state) => return Ok(()),
                            EntryWork::Wait => {
                                Self::wait_for_ready_state(&entry, cancellation)?;
                                continue;
                            },
                            EntryWork::Leader => {},
                        }
                    }

                    match coordinator.build_ready_state_from_source(&binding, source, cancellation)
                    {
                        Ok(state) => {
                            coordinator.publish_ready_state(&entry, &binding, &state)?;
                            return Ok(());
                        },
                        Err(error) => {
                            Self::publish_error_state(&entry, &error)?;
                            return Err(error);
                        },
                    }
                }
            },
        }
    }

    fn search_with_config_override(
        &self,
        index: &VectorIndex,
        query: &[f32],
        limit: usize,
        backend: VectorSearchBackend,
        config_json: Option<&str>,
    ) -> semantic_code_shared::Result<VectorSearchOutput> {
        let Some(json) = config_json else {
            return self.search(index, query, limit, backend);
        };
        let loop_config: DfrrLoopConfig = serde_json::from_str(json).map_err(|error| {
            ErrorEnvelope::unexpected(
                ErrorCode::new("vector", "dfrr_config_parse"),
                format!("failed to parse DfrrLoopConfig override: {error}"),
                ErrorClass::NonRetriable,
            )
        })?;
        self.search_with_loop_config(index, query, limit, loop_config)
    }

    #[instrument(
        name = "kernel.dfrr.search",
        skip_all,
        fields(
            limit,
            active_records = tracing::field::Empty,
            dfrr.expansions = tracing::field::Empty
        )
    )]
    fn search(
        &self,
        index: &VectorIndex,
        query: &[f32],
        limit: usize,
        _backend: VectorSearchBackend,
    ) -> semantic_code_shared::Result<VectorSearchOutput> {
        let state = self.ensure_ready(index)?;
        let span = tracing::Span::current();
        span.record("active_records", state.node_to_id.len());

        let variant = DfrrSearchVariantFactory::from_kernel_defaults(self, &state);
        let (result, elapsed) = Self::execute_search_variant(&state, query, limit, variant)?;
        span.record("dfrr.expansions", result.expansions);
        build_vector_search_output(&state, &result, elapsed)
    }
}

fn build_vector_search_output(
    state: &DfrrReadyState,
    result: &crate::dfrr::search::DfrrSearchResult,
    elapsed: Duration,
) -> semantic_code_shared::Result<VectorSearchOutput> {
    let kernel_search_duration_ns = u64::try_from(elapsed.as_nanos()).ok();
    let expansions = u64::try_from(result.expansions).map_err(|_| {
        ErrorEnvelope::unexpected(
            ErrorCode::new("vector", "dfrr_expansions_overflow"),
            "DFRR expansion count overflowed u64",
            ErrorClass::NonRetriable,
        )
        .with_metadata("expansions", result.expansions.to_string())
    })?;

    let matches = result
        .results
        .iter()
        .filter_map(|sr| {
            let idx = sr.node.as_u32() as usize;
            let id = state.node_to_id.get(idx)?;
            #[expect(
                clippy::cast_possible_truncation,
                reason = "DFRR scores are cosine similarities in [0,1]; f32 is sufficient"
            )]
            Some(VectorMatch {
                id: id.clone(),
                score: sr.score as f32,
            })
        })
        .collect();

    let extra = build_extra_metrics(&result.metrics);

    Ok(VectorSearchOutput {
        matches,
        stats: KernelSearchStats {
            expansions: Some(expansions),
            kernel: VectorKernelKind::Dfrr,
            extra,
            kernel_search_duration_ns,
        },
    })
}

fn wait_for_entry_state<'a>(
    entry: &ReadyEntry,
    mut guard: std::sync::MutexGuard<'a, EntryState>,
    cancellation: Option<&CancellationToken>,
) -> Result<std::sync::MutexGuard<'a, EntryState>, ErrorEnvelope> {
    while matches!(*guard, EntryState::Restoring | EntryState::Building) {
        if cancellation.is_some_and(CancellationToken::is_cancelled) {
            return Err(cancelled_ready_state_error("wait-ready-state"));
        }
        let (next_guard, _) = entry
            .notify
            .wait_timeout(guard, Duration::from_millis(25))
            .map_err(|_| kernel_lock_error("entry_state_wait"))?;
        guard = next_guard;
    }
    Ok(guard)
}

fn persisted_identity(binding: &WarmBinding) -> Result<DfrrStateIdentity, ErrorEnvelope> {
    Ok(DfrrStateIdentity {
        collection_identity: binding
            .ready_key
            .collection_identity
            .to_string()
            .into_boxed_str(),
        state_fingerprint: binding.ready_key.state_fingerprint,
        config_fingerprint: binding.ready_key.config_fingerprint,
        node_count: u32::try_from(binding.ready_key.active_count).map_err(|_| {
            ErrorEnvelope::unexpected(
                ErrorCode::new("vector", "dfrr_node_count_overflow"),
                "DFRR node count overflow while building persisted identity",
                ErrorClass::NonRetriable,
            )
            .with_metadata("count", binding.ready_key.active_count.to_string())
        })?,
        dimension: binding.ready_key.dimension,
        requested_vector_runtime_path: binding.requested_vector_runtime_path,
    })
}

fn kernel_lock_error(operation: &'static str) -> ErrorEnvelope {
    ErrorEnvelope::unexpected(
        ErrorCode::new("vector", "dfrr_state_lock_poisoned"),
        "DFRR kernel state lock is poisoned",
        ErrorClass::NonRetriable,
    )
    .with_metadata("operation", operation)
}

fn missing_search_binding_error(
    index: &VectorIndex,
    snapshot_dir: Option<&std::path::Path>,
    config_fingerprint: DfrrReadyStateConfigFingerprint,
) -> ErrorEnvelope {
    let mut error = ErrorEnvelope::expected(
        ErrorCode::new("vector", "dfrr_ready_state_missing"),
        "DFRR ready state is missing; run explicit warm before search",
    )
    .with_metadata("indexStateKey", index.state_key().instance_id.to_string())
    .with_metadata("configFingerprint", config_fingerprint.to_string());

    if let Some(snapshot_dir) = snapshot_dir {
        error = error.with_metadata("snapshotDir", snapshot_dir.display().to_string());
    }

    error
}

fn missing_ready_state_error(binding: &WarmBinding) -> ErrorEnvelope {
    let mut error = ErrorEnvelope::expected(
        ErrorCode::new("vector", "dfrr_ready_state_missing"),
        "DFRR ready state is missing; run warm/publish before search",
    )
    .with_metadata(
        "collectionIdentity",
        binding.ready_key.collection_identity.to_string(),
    )
    .with_metadata(
        "configFingerprint",
        binding.ready_key.config_fingerprint.to_string(),
    );

    if let Some(snapshot_dir) = binding.snapshot_dir.as_ref() {
        error = error.with_metadata("snapshotDir", snapshot_dir.display().to_string());
    }

    error
}

fn unavailable_ready_state_error(binding: &WarmBinding, state: &'static str) -> ErrorEnvelope {
    let mut error = ErrorEnvelope::expected(
        ErrorCode::new("vector", "dfrr_ready_state_unavailable"),
        "DFRR ready state is unavailable; rerun explicit warm before search",
    )
    .with_metadata("state", state)
    .with_metadata(
        "collectionIdentity",
        binding.ready_key.collection_identity.to_string(),
    )
    .with_metadata(
        "configFingerprint",
        binding.ready_key.config_fingerprint.to_string(),
    );

    if let Some(snapshot_dir) = binding.snapshot_dir.as_ref() {
        error = error.with_metadata("snapshotDir", snapshot_dir.display().to_string());
    }

    error
}

fn cancelled_ready_state_error(stage: &'static str) -> ErrorEnvelope {
    ErrorEnvelope::cancelled(format!("DFRR ready-state cancelled during {stage}"))
        .with_metadata("stage", stage)
}

fn map_dfrr_build_error(error: crate::errors::BuildError) -> ErrorEnvelope {
    match error {
        crate::errors::BuildError::Cancelled { stage } => cancelled_ready_state_error(stage),
        other => ErrorEnvelope::invariant(
            ErrorCode::new("vector", "dfrr_graph_build"),
            format!("failed to build DFRR graph: {other}"),
        ),
    }
}

fn map_dfrr_reorder_error(error: crate::errors::BuildError) -> ErrorEnvelope {
    match error {
        crate::errors::BuildError::Cancelled { stage } => cancelled_ready_state_error(stage),
        other => ErrorEnvelope::invariant(
            ErrorCode::new("vector", "dfrr_graph_reorder"),
            format!("failed to apply RCM graph reordering: {other}"),
        ),
    }
}

fn map_dfrr_clustering_error(error: crate::errors::ClusteringError) -> ErrorEnvelope {
    match error {
        crate::errors::ClusteringError::Cancelled { stage } => cancelled_ready_state_error(stage),
        other => ErrorEnvelope::invariant(
            ErrorCode::new("vector", "dfrr_rank_build"),
            format!("failed to build clustered rank index: {other}"),
        ),
    }
}

/// Map internal [`DfrrSearchMetrics`] into the `extra` metrics map for
/// [`KernelSearchStats`]. Keys use camelCase to match the JSON wire format.
#[expect(
    clippy::cast_precision_loss,
    reason = "DFRR counters are small integers (< 2^53); f64 is exact"
)]
fn build_extra_metrics(m: &DfrrSearchMetrics) -> BTreeMap<Box<str>, f64> {
    let mut map = BTreeMap::new();
    map.insert("pulls".into(), m.pulls as f64);
    map.insert("rankPrunedCount".into(), m.rank_pruned_count as f64);
    map.insert(
        "peakBucketUtilization".into(),
        f64::from(m.peak_bucket_utilization),
    );
    map.insert("totalSplits".into(), m.total_splits as f64);
    map.insert("levelsTraversed".into(), m.levels_traversed as f64);
    map.insert("reSeeds".into(), m.re_seeds as f64);
    map.insert("hammingSkipped".into(), m.hamming_skipped as f64);
    map.insert("conePruned".into(), m.cone_pruned as f64);
    map.insert("coneSelectivity".into(), f64::from(m.cone_selectivity));
    map.insert("landmarkPruned".into(), m.landmark_pruned as f64);
    map.insert("pqExactLbSkipped".into(), m.pq_exact_lb_skipped as f64);
    map.insert(
        "pqExactBucketPruned".into(),
        m.pq_exact_bucket_pruned as f64,
    );
    map.insert("pqDeferredEntries".into(), m.pq_deferred_entries as f64);
    map.insert(
        "pqDeferredActivatedPulls".into(),
        m.pq_deferred_activated_pulls as f64,
    );
    map.insert("pqExactLbEligible".into(), m.pq_exact_lb_eligible as f64);
    map.insert("deferredScores".into(), m.deferred_scores as f64);
    map.insert(
        "landmarkBucketPruned".into(),
        m.landmark_bucket_pruned as f64,
    );
    map.insert(
        "landmarkClusterSelectivity".into(),
        f64::from(m.landmark_cluster_selectivity),
    );
    map.insert(
        "clusterRoutingPruned".into(),
        m.cluster_routing_pruned as f64,
    );
    map.insert(
        "clusterRoutingSelectivity".into(),
        f64::from(m.cluster_routing_selectivity),
    );
    map.insert(
        "globalFilterPassRate".into(),
        f64::from(m.global_filter_pass_rate),
    );
    map.insert("globalWitnessRate".into(), f64::from(m.global_witness_rate));
    map.insert(
        "globalRecentWinRate".into(),
        f64::from(m.global_recent_win_rate),
    );
    map.insert("globalAlphaRate".into(), f64::from(m.global_alpha_rate));
    map.insert("hammingConsidered".into(), m.hamming_considered as f64);
    map.insert("hammingKept".into(), m.hamming_kept as f64);
    map.insert(
        "bq1PercentileSampled".into(),
        m.bq1_percentile_sampled as f64,
    );
    map.insert(
        "bq1PercentileGoodSamples".into(),
        m.bq1_percentile_good_samples as f64,
    );
    map.insert(
        "bq1PercentileCutoffUpdates".into(),
        m.bq1_percentile_cutoff_updates as f64,
    );
    map
}

/// Build DFRR structures from a `VectorIndex`.
///
/// Extracts active records in deterministic order, builds a `FlatGraph`,
/// `Float32Vectors`, `RankIndex`, and a node-to-ID mapping.
#[instrument(
    name = "kernel.dfrr.build_state",
    skip_all,
    fields(
        active_records = tracing::field::Empty,
        dimension = tracing::field::Empty
    )
)]
fn build_dfrr_state(
    index: &VectorIndex,
    config: &DfrrKernelConfig,
    cancellation: Option<&CancellationToken>,
) -> Result<DfrrReadyState, ErrorEnvelope> {
    let active = index.active_records();
    let span = tracing::Span::current();
    span.record("active_records", active.len());
    span.record("dimension", index.dimension());

    if active.is_empty() {
        return empty_dfrr_state(config);
    }

    // Extract vectors and build ID mapping (NodeId order = active_records order).
    let vector_slices: Vec<&[f32]> = active
        .iter()
        .map(|record| record.vector.as_slice())
        .collect();
    let node_to_id: Vec<Box<str>> = active.iter().map(|record| record.id.clone()).collect();

    build_dfrr_state_from_vector_slices(vector_slices.as_slice(), node_to_id, config, cancellation)
}

fn build_dfrr_state_from_rows(
    rows: &semantic_code_vector::ExactVectorRows,
    config: &DfrrKernelConfig,
    cancellation: Option<&CancellationToken>,
) -> Result<DfrrReadyState, ErrorEnvelope> {
    if rows.row_count() == 0 {
        return empty_dfrr_state(config);
    }

    let borrowed_rows = rows.rows().collect::<Vec<_>>();
    let vector_slices = borrowed_rows
        .iter()
        .map(ExactVectorRowView::vector)
        .collect::<Vec<_>>();
    let node_to_id = borrowed_rows
        .iter()
        .map(|row| Box::<str>::from(row.id()))
        .collect::<Vec<_>>();

    build_dfrr_state_from_vector_slices(vector_slices.as_slice(), node_to_id, config, cancellation)
}

fn build_dfrr_state_from_vector_slices(
    vector_slices: &[&[f32]],
    mut node_to_id: Vec<Box<str>>,
    config: &DfrrKernelConfig,
    cancellation: Option<&CancellationToken>,
) -> Result<DfrrReadyState, ErrorEnvelope> {
    let mut vectors = Float32Vectors::from_f32(vector_slices).map_err(|error| {
        ErrorEnvelope::invariant(
            ErrorCode::new("vector", "dfrr_vector_build"),
            format!("failed to build Float32Vectors: {error}"),
        )
    })?;
    let mut binary_vectors = build_binary_vectors(&vectors)?;

    // Build the DFRR graph.
    let mut graph = FlatGraph::new(
        config.graph_config.max_levels,
        config.graph_config.max_neighbors,
    )
    .map_err(|error| {
        ErrorEnvelope::invariant(
            ErrorCode::new("vector", "dfrr_graph_build"),
            format!("failed to create FlatGraph: {error}"),
        )
    })?;
    let build_result =
        build_graph_cancellable(&mut graph, &vectors, config.graph_config, cancellation)
            .map_err(map_dfrr_build_error)?;
    graph.set_max_populated_level(build_result.max_populated_level());
    graph.set_level_entrypoints(build_result.level_entrypoints().to_vec());

    // Apply Reverse Cuthill-McKee reordering for cache-friendly graph traversal.
    crate::reorder::reorder_graph_cancellable(
        &mut graph,
        &mut vectors,
        &mut binary_vectors,
        &mut node_to_id,
        cancellation,
    )
    .map_err(map_dfrr_reorder_error)?;

    // Build rank index with real clustering for distance-based rank distributions.
    let clustered = build_clustered_rank_index_with_algorithm_cancellable(
        &vectors,
        config.clustering.cluster_count.value(),
        config.clustering.algorithm,
        config.clustering.balance_constraint,
        cancellation,
        crate::dfrr::rank::TransportResolution::default(),
    )
    .map_err(map_dfrr_clustering_error)?;

    let query_strategy = resolve_query_strategy(&config.clustering, clustered.default_cluster);

    // PQ UB construction: gated by pq_bound config + shadow PQ tightness report.
    // Must run BEFORE build_runtime_vectors() which moves `vectors`.
    let (pq_bound, rank_index) =
        build_pq_bound_if_eligible(&vectors, config, clustered.rank_index)?;

    // Landmark construction is independent from PQ activation so searches can
    // use landmark routing and lower bounds even when PQ is disabled.
    let landmark_index = build_landmark_index_if_enabled(&vectors, config)?;

    let vectors = build_runtime_vectors(config.vector_runtime_path, vectors, &rank_index)?;
    let resolved_vector_runtime_path = vectors.resolved_path();

    tracing::info!(
        nodes = node_to_id.len(),
        graph_levels = graph.level_count(),
        clusters = clustered.effective_cluster_count,
        pq_bound_active = pq_bound.is_some(),
        landmark_count = landmark_index.as_ref().map_or(0, crate::dfrr::landmarks::LandmarkIndex::n_landmarks),
        configured_vector_runtime_path = ?config.vector_runtime_path,
        resolved_vector_runtime_path = ?resolved_vector_runtime_path,
        "DFRR kernel state initialized with clustering"
    );

    Ok(DfrrReadyState {
        graph,
        vectors,
        configured_vector_runtime_path: config.vector_runtime_path,
        resolved_vector_runtime_path,
        binary_vectors,
        rank_index,
        query_strategy,
        node_to_id,
        pq_bound,
        landmark_index,
    })
}

/// Attempt to build a `PQBound` from a shadow PQ collector, gated by config and
/// tightness decision.
///
/// Returns `(Some(pq_bound), rank_index)` when PQ is activated (decision is
/// `Integrate` or `Partial`), with PQ CDFs built into the rank index.
/// Returns `(None, rank_index)` when PQ is unavailable or decision is `Skip`.
///
/// Ownership: the `ShadowPQCollector` is consumed via `extract_for_pq_bound(self)`,
/// which moves the PQ codes (~29MB at 600K) with zero copying. The collector's
/// observation ring buffer is freed immediately.
fn build_pq_bound_if_eligible(
    vectors: &Float32Vectors,
    config: &DfrrKernelConfig,
    rank_index: RankIndex,
) -> Result<(Option<crate::dfrr::ub::PQBound>, RankIndex), ErrorEnvelope> {
    use crate::pq::report::PQDecision;
    use crate::pq::shadow::ShadowPQCollector;

    let pq_config = match config.pq_bound {
        Some(ref c) if c.enabled => c,
        _ => return Ok((None, rank_index)),
    };
    let shadow_config = match config.shadow_pq {
        Some(c) if c.enabled => c,
        _ => {
            tracing::debug!("PQ UB enabled but shadow PQ disabled — skipping PQ bound");
            return Ok((None, rank_index));
        },
    };

    // 1. Build shadow PQ collector (trains codebook + encodes all vectors).
    let collector = ShadowPQCollector::build(vectors, shadow_config).map_err(|error| {
        ErrorEnvelope::unexpected(
            ErrorCode::new("vector", "dfrr_pq_build"),
            format!("shadow PQ collector build failed: {error}"),
            ErrorClass::NonRetriable,
        )
    })?;

    // 2. Extract report (borrow) → evaluate decision gate.
    let report = collector.report();
    let decision = report.decision();
    tracing::info!(
        ?decision,
        sample_count = report.sample_count,
        median_ratio = report.overall.median,
        "PQ tightness decision evaluated"
    );

    // Only block on explicit Skip (500+ observations prove PQ is too loose).
    // Insufficient (no observations on warm path) → optimistically activate
    // so PQ UB is available from the first query.
    if decision == PQDecision::Skip {
        tracing::info!(
            "PQ bounds explicitly skipped — tightness report indicates bounds are too loose"
        );
        return Ok((None, rank_index));
    }

    // 3. Consume collector → PQBound (codes MOVED, observation buffer freed).
    let (codebook, codes, residual_norms, n_vectors) = collector.extract_for_pq_bound();
    let pq_bound = crate::dfrr::ub::PQBound::new_with_residual_norms(
        codebook,
        codes,
        residual_norms,
        n_vectors,
    )
    .map_err(|error| {
        ErrorEnvelope::invariant(
            ErrorCode::new("vector", "dfrr_pq_bound_build"),
            format!("PQ bound construction failed: {error}"),
        )
    })?;

    // 4. Build PQ-distance CDFs in the rank index for ClusterPercentile composition.
    let mut rank_index = rank_index;
    rank_index.build_pq_cdf(&pq_bound);
    tracing::info!(
        ?decision,
        n_vectors,
        safety_margin = pq_config.safety_margin,
        "PQ bound constructed and PQ CDFs built"
    );

    Ok((Some(pq_bound), rank_index))
}

/// Build a `LandmarkIndex` if landmark construction is enabled.
fn build_landmark_index_if_enabled(
    vectors: &Float32Vectors,
    config: &DfrrKernelConfig,
) -> Result<Option<crate::dfrr::landmarks::LandmarkIndex>, ErrorEnvelope> {
    let Some(landmark_config) = config.effective_landmark_config() else {
        return Ok(None);
    };

    let landmark_index = crate::dfrr::landmarks::LandmarkIndex::build(vectors, landmark_config)
        .map_err(|error| {
            ErrorEnvelope::unexpected(
                ErrorCode::new("vector", "dfrr_landmark_build"),
                format!("landmark index build failed: {error}"),
                ErrorClass::NonRetriable,
            )
        })?;

    tracing::info!(
        n_landmarks = landmark_index.n_landmarks(),
        n_vectors = vectors.len(),
        "landmark index built"
    );

    Ok(Some(landmark_index))
}

/// Create an empty DFRR state for an empty index.
fn empty_dfrr_state(config: &DfrrKernelConfig) -> Result<DfrrReadyState, ErrorEnvelope> {
    let default_cluster = ClusterId::new(0).map_err(|error| {
        ErrorEnvelope::invariant(
            ErrorCode::new("vector", "dfrr_rank_build"),
            format!("invalid default cluster id: {error}"),
        )
    })?;
    let graph = FlatGraph::new(
        config.graph_config.max_levels,
        config.graph_config.max_neighbors,
    )
    .map_err(|error| {
        ErrorEnvelope::invariant(
            ErrorCode::new("vector", "dfrr_graph_build"),
            format!("failed to create empty FlatGraph: {error}"),
        )
    })?;
    let rank_index = RankIndex::build(&[]).map_err(|error| {
        ErrorEnvelope::invariant(
            ErrorCode::new("vector", "dfrr_rank_build"),
            format!("failed to build empty RankIndex: {error}"),
        )
    })?;
    let query_strategy = QueryRankStrategy::StaticCluster {
        cluster_id: default_cluster,
    };
    let legacy_vectors = Float32Vectors::from_f32::<Vec<f32>>(&[]).map_err(|error| {
        ErrorEnvelope::invariant(
            ErrorCode::new("vector", "dfrr_vector_build"),
            format!("failed to build empty Float32Vectors: {error}"),
        )
    })?;
    let binary_vectors = build_binary_vectors(&legacy_vectors)?;
    let vectors = build_runtime_vectors(config.vector_runtime_path, legacy_vectors, &rank_index)?;
    let resolved_vector_runtime_path = vectors.resolved_path();
    Ok(DfrrReadyState {
        graph,
        vectors,
        configured_vector_runtime_path: config.vector_runtime_path,
        resolved_vector_runtime_path,
        binary_vectors,
        rank_index,
        query_strategy,
        node_to_id: Vec::new(),
        pq_bound: None,
        landmark_index: None,
    })
}

pub(crate) fn build_runtime_vectors(
    configured_path: DfrrVectorRuntimePathKind,
    vectors: Float32Vectors,
    rank_index: &RankIndex,
) -> Result<DfrrVectorRuntimeStore, ErrorEnvelope> {
    match configured_path {
        DfrrVectorRuntimePathKind::LegacyVectorIndexV0 => {
            Ok(DfrrVectorRuntimeStore::Legacy(vectors))
        },
        DfrrVectorRuntimePathKind::SegmentedSourceV1 => {
            let segment_groups = rank_index
                .cluster_node_groups()
                .into_iter()
                .map(|(cluster_id, nodes)| {
                    Ok((
                        SegmentId::new(cluster_id.as_u32()).map_err(|error| {
                            ErrorEnvelope::invariant(
                                ErrorCode::new("vector", "dfrr_segment_id_invalid"),
                                format!("invalid segment id derived from cluster {cluster_id:?}: {error}"),
                            )
                        })?,
                        nodes,
                    ))
                })
                .collect::<Result<Vec<_>, ErrorEnvelope>>()?;

            let segmented =
                SegmentedFloatVectors::from_legacy_grouped(&vectors, segment_groups.as_slice())
                    .map_err(|error| {
                        ErrorEnvelope::unexpected(
                            ErrorCode::new("vector", "dfrr_segmented_vector_build"),
                            format!("failed to build segmented runtime vectors: {error}"),
                            ErrorClass::NonRetriable,
                        )
                    })?;
            Ok(DfrrVectorRuntimeStore::Segmented(segmented))
        },
    }
}

/// Map configuration-level [`QueryRankStrategyKind`] to the runtime
/// [`QueryRankStrategy`], using the default cluster from clustering results.
const fn resolve_query_strategy(
    config: &ClusteringConfig,
    default_cluster: ClusterId,
) -> QueryRankStrategy {
    match config.query_strategy {
        QueryRankStrategyKind::Static => QueryRankStrategy::StaticCluster {
            cluster_id: default_cluster,
        },
        QueryRankStrategyKind::NearestCentroid => QueryRankStrategy::NearestCentroid {
            fallback_cluster: Some(default_cluster),
        },
        QueryRankStrategyKind::NearestCentroidMultiProbe {
            probe_count,
            min_cluster_size,
        } => QueryRankStrategy::NearestCentroidMultiProbe {
            fallback_cluster: Some(default_cluster),
            probe_count,
            min_cluster_size,
        },
    }
}

fn build_binary_vectors(vectors: &Float32Vectors) -> Result<BinaryVectors, ErrorEnvelope> {
    let mut rows: Vec<&[f32]> = Vec::with_capacity(vectors.len());
    for index in 0..vectors.len() {
        let node = NodeId::try_from_usize(index).map_err(|error| {
            ErrorEnvelope::invariant(
                ErrorCode::new("vector", "dfrr_binary_vector_rows"),
                format!("failed to convert row index {index} to NodeId: {error}"),
            )
        })?;

        let row = vectors.vector_slice(node).map_err(|error| {
            ErrorEnvelope::invariant(
                ErrorCode::new("vector", "dfrr_binary_vector_rows"),
                format!(
                    "failed to read Float32Vectors row {}: {error}",
                    node.as_u32()
                ),
            )
        })?;
        match row {
            StoredVectorSlice::F32(values) => rows.push(values),
            StoredVectorSlice::U8(_) => {
                return Err(ErrorEnvelope::invariant(
                    ErrorCode::new("vector", "dfrr_binary_vector_rows"),
                    "Float32Vectors unexpectedly returned quantized row payload",
                ));
            },
        }
    }

    BinaryVectors::from_f32_vectors(rows.as_slice()).map_err(|error| {
        ErrorEnvelope::invariant(
            ErrorCode::new("vector", "dfrr_binary_vector_build"),
            format!("failed to build BinaryVectors: {error}"),
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::build_telemetry::{StageTelemetryConfig, with_stage_telemetry_config};
    use semantic_code_vector::{HnswParams, VectorRecord};
    use std::io::{self, Write};
    use std::sync::{Arc, Mutex};
    use std::time::{SystemTime, UNIX_EPOCH};
    use tracing::Level;
    use tracing_subscriber::fmt::MakeWriter;

    #[derive(Clone, Default)]
    struct SharedLogBuffer(Arc<Mutex<Vec<u8>>>);

    struct SharedLogWriter(Arc<Mutex<Vec<u8>>>);

    impl SharedLogBuffer {
        fn contents(&self) -> String {
            let bytes = self.0.lock().map(|guard| guard.clone()).unwrap_or_default();
            String::from_utf8(bytes)
                .unwrap_or_else(|error| String::from_utf8_lossy(error.as_bytes()).into_owned())
        }
    }

    impl<'a> MakeWriter<'a> for SharedLogBuffer {
        type Writer = SharedLogWriter;

        fn make_writer(&'a self) -> Self::Writer {
            SharedLogWriter(Arc::clone(&self.0))
        }
    }

    impl Write for SharedLogWriter {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            let mut guard = self
                .0
                .lock()
                .map_err(|_| io::Error::other("telemetry log buffer poisoned"))?;
            guard.extend_from_slice(buf);
            Ok(buf.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    fn make_index(records: &[(&str, Vec<f32>)]) -> semantic_code_shared::Result<VectorIndex> {
        let mut index = VectorIndex::new(2, HnswParams::default())?;
        index.insert(
            records
                .iter()
                .map(|(id, vector)| VectorRecord {
                    id: (*id).into(),
                    vector: vector.clone(),
                })
                .collect(),
        )?;
        Ok(index)
    }

    fn make_generated_index(
        record_count: usize,
        dimension: usize,
    ) -> semantic_code_shared::Result<VectorIndex> {
        let dimension = u32::try_from(dimension).map_err(|_| {
            ErrorEnvelope::unexpected(
                ErrorCode::new("vector", "dfrr_test_dimension_overflow"),
                "test dimension overflow while building generated index",
                ErrorClass::NonRetriable,
            )
        })?;
        let mut index = VectorIndex::new(dimension, HnswParams::default())?;
        let records = (0..record_count)
            .map(|row| {
                let vector = (0..usize::try_from(dimension).unwrap_or_default())
                    .map(|column| {
                        let angle = (row as f32 + 1.0) * (column as f32 + 1.0);
                        (angle.sin() + (angle * 0.5).cos()) * 0.5
                    })
                    .collect();
                VectorRecord {
                    id: format!("doc_{row}").into_boxed_str(),
                    vector,
                }
            })
            .collect();
        index.insert(records)?;
        Ok(index)
    }

    #[test]
    fn landmarks_build_without_pq_bound_when_top_level_config_is_enabled()
    -> semantic_code_shared::Result<()> {
        let vectors = Float32Vectors::from_f32(&[
            vec![1.0, 0.0],
            vec![0.0, 1.0],
            vec![-1.0, 0.0],
            vec![0.0, -1.0],
        ])
        .map_err(|error| {
            ErrorEnvelope::unexpected(
                ErrorCode::new("vector", "dfrr_test_landmark_vectors"),
                format!("failed to build test vectors: {error}"),
                ErrorClass::NonRetriable,
            )
        })?;
        let config = DfrrKernelConfig {
            pq_bound: None,
            landmark: Some(crate::dfrr::landmarks::LandmarkConfig {
                enabled: true,
                n_landmarks: 2,
            }),
            ..DfrrKernelConfig::default()
        };

        let landmarks = build_landmark_index_if_enabled(&vectors, &config)?;

        assert!(
            landmarks.is_some(),
            "top-level landmark config should build landmarks without PQ"
        );
        Ok(())
    }

    fn capture_tracing_logs<T>(f: impl FnOnce() -> T) -> (T, String) {
        let buffer = SharedLogBuffer::default();
        let subscriber = tracing_subscriber::fmt()
            .with_writer(buffer.clone())
            .with_max_level(Level::INFO)
            .without_time()
            .with_target(false)
            .with_ansi(false)
            .finish();
        let result = tracing::subscriber::with_default(subscriber, f);
        (result, buffer.contents())
    }

    fn temp_snapshot_dir(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!(
            "dfrr-kernel-{name}-{}",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|duration| duration.as_nanos())
                .unwrap_or(0)
        ))
    }

    #[test]
    fn search_variant_factory_uses_kernel_defaults_and_override_loop_config()
    -> semantic_code_shared::Result<()> {
        let kernel = DfrrKernel::with_defaults();
        let state = empty_dfrr_state(&DfrrKernelConfig::default())?;
        let override_loop = DfrrLoopConfig {
            max_iterations: crate::dfrr::search::MaxIterations::new_unchecked(7),
            ..DfrrLoopConfig::default()
        };

        let default_variant = DfrrSearchVariantFactory::from_kernel_defaults(&kernel, &state);
        assert_eq!(default_variant.query_strategy, state.query_strategy);
        assert_eq!(default_variant.loop_config, kernel.config.loop_config);

        let override_variant = DfrrSearchVariantFactory::from_ready_state(&state, override_loop);
        assert_eq!(override_variant.query_strategy, state.query_strategy);
        assert_eq!(override_variant.loop_config, override_loop);
        Ok(())
    }

    #[test]
    fn warm_search_does_not_depend_on_deferred_persist_completion()
    -> semantic_code_shared::Result<()> {
        let kernel = DfrrKernel::with_defaults();
        let index = make_index(&[("doc_a", vec![1.0, 0.0]), ("doc_b", vec![0.0, 1.0])])?;
        let snapshot_dir = temp_snapshot_dir("deferred-persist-critical-path");
        std::fs::create_dir_all(&snapshot_dir).map_err(ErrorEnvelope::from)?;
        let context = VectorKernelWarmContext::new(
            "deferred-persist-critical-path",
            Some(snapshot_dir.clone()),
            true,
        );

        kernel.warm(&index, &context, None)?;
        let output = kernel.search(&index, &[1.0, 0.0], 1, VectorSearchBackend::F32Hnsw)?;
        assert_eq!(output.matches[0].id.as_ref(), "doc_a");

        kernel.wait_for_deferred_persist_idle()?;
        let binding = kernel
            .bindings
            .read()
            .map_err(|_| kernel_lock_error("bindings_read"))?
            .get(&index.state_key())
            .cloned()
            .ok_or_else(|| kernel_lock_error("binding_missing"))?;
        assert!(crate::snapshot::dfrr_state_exists(
            &snapshot_dir,
            binding.ready_key.config_fingerprint
        ));
        Ok(())
    }

    #[test]
    fn deferred_persist_runtime_cancels_task_before_write() -> semantic_code_shared::Result<()> {
        let runtime = DeferredPersistRuntime::new(1);
        let state = Arc::new(empty_dfrr_state(&DfrrKernelConfig::default())?);
        let snapshot_dir = temp_snapshot_dir("deferred-persist-cancelled");
        std::fs::create_dir_all(&snapshot_dir).map_err(ErrorEnvelope::from)?;
        let identity = DfrrStateIdentity {
            collection_identity: "deferred-persist-cancelled".into(),
            state_fingerprint: 7,
            config_fingerprint: DfrrKernelConfig::default().ready_state_config_fingerprint(),
            node_count: 0,
            dimension: 0,
            requested_vector_runtime_path: DfrrVectorRuntimePathKind::SegmentedSourceV1,
        };
        let cancellation = CancellationToken::new();
        cancellation.cancel();

        runtime.schedule(
            DeferredPersistTask {
                snapshot_dir: snapshot_dir.clone(),
                state,
                identity: identity.clone(),
            },
            Some(&cancellation),
        )?;
        runtime.wait_for_idle()?;

        let counts = runtime.snapshot_counts()?;
        assert_eq!(counts.in_flight, 0);
        assert_eq!(counts.completed, 0);
        assert_eq!(counts.cancelled, 1);
        assert!(!crate::snapshot::dfrr_state_exists(
            &snapshot_dir,
            identity.config_fingerprint
        ));
        Ok(())
    }

    #[test]
    fn deferred_persist_fan_out_fan_in_tracks_completed_tasks() -> semantic_code_shared::Result<()>
    {
        let kernel = Arc::new(DfrrKernel::with_defaults());
        let index_a = make_index(&[("doc_a", vec![1.0, 0.0]), ("doc_b", vec![0.0, 1.0])])?;
        let index_b = make_index(&[("doc_x", vec![0.0, 1.0]), ("doc_y", vec![1.0, 0.0])])?;
        let snapshot_a = temp_snapshot_dir("deferred-persist-fanout-a");
        let snapshot_b = temp_snapshot_dir("deferred-persist-fanout-b");
        std::fs::create_dir_all(&snapshot_a).map_err(ErrorEnvelope::from)?;
        std::fs::create_dir_all(&snapshot_b).map_err(ErrorEnvelope::from)?;
        let context_a = VectorKernelWarmContext::new("fanout-a", Some(snapshot_a.clone()), true);
        let context_b = VectorKernelWarmContext::new("fanout-b", Some(snapshot_b.clone()), true);

        let kernel_a = Arc::clone(&kernel);
        let worker_a = thread::spawn(move || kernel_a.warm(&index_a, &context_a, None));
        let kernel_b = Arc::clone(&kernel);
        let worker_b = thread::spawn(move || kernel_b.warm(&index_b, &context_b, None));
        worker_a
            .join()
            .map_err(|_| kernel_lock_error("deferred_fanout_join_a"))??;
        worker_b
            .join()
            .map_err(|_| kernel_lock_error("deferred_fanout_join_b"))??;

        kernel.wait_for_deferred_persist_idle()?;
        let counts = kernel.deferred_persist.snapshot_counts()?;
        assert_eq!(counts.in_flight, 0);
        assert_eq!(counts.failed, 0);
        assert_eq!(counts.cancelled, 0);
        assert_eq!(counts.scheduled, counts.completed);
        assert!(counts.completed >= 2);

        Ok(())
    }

    #[test]
    fn warm_is_idempotent_for_same_binding() -> semantic_code_shared::Result<()> {
        let kernel = DfrrKernel::with_defaults();
        let index = make_index(&[("doc_a", vec![1.0, 0.0]), ("doc_b", vec![0.0, 1.0])])?;
        let snapshot_dir = temp_snapshot_dir("idempotent");
        std::fs::create_dir_all(&snapshot_dir).map_err(ErrorEnvelope::from)?;
        let context = VectorKernelWarmContext::new("collection-a", Some(snapshot_dir), true);

        kernel.warm(&index, &context, None)?;
        kernel.warm(&index, &context, None)?;

        assert_eq!(
            kernel.entries.read().map(|guard| guard.len()).unwrap_or(0),
            1
        );
        assert_eq!(
            kernel.bindings.read().map(|guard| guard.len()).unwrap_or(0),
            1
        );
        Ok(())
    }

    #[test]
    fn shared_kernel_keeps_collection_states_isolated() -> semantic_code_shared::Result<()> {
        let kernel = DfrrKernel::with_defaults();
        let index_a = make_index(&[("doc_a", vec![1.0, 0.0]), ("doc_b", vec![0.0, 1.0])])?;
        let index_b = make_index(&[("doc_x", vec![1.0, 0.0]), ("doc_y", vec![0.0, 1.0])])?;

        kernel.warm(
            &index_a,
            &VectorKernelWarmContext::new("collection-a", None, false),
            None,
        )?;
        kernel.warm(
            &index_b,
            &VectorKernelWarmContext::new("collection-b", None, false),
            None,
        )?;

        let output_a = kernel.search(&index_a, &[1.0, 0.0], 1, VectorSearchBackend::F32Hnsw)?;
        let output_b = kernel.search(&index_b, &[0.0, 1.0], 1, VectorSearchBackend::F32Hnsw)?;
        assert_eq!(output_a.matches[0].id.as_ref(), "doc_a");
        assert_eq!(output_b.matches[0].id.as_ref(), "doc_y");
        assert_eq!(
            kernel.entries.read().map(|guard| guard.len()).unwrap_or(0),
            2
        );
        Ok(())
    }

    #[test]
    fn stale_collection_key_does_not_reuse_wrong_ready_state() -> semantic_code_shared::Result<()> {
        let kernel = DfrrKernel::with_defaults();
        let index_a = make_index(&[("doc_a", vec![1.0, 0.0]), ("doc_b", vec![0.0, 1.0])])?;
        let context = VectorKernelWarmContext::new("shared-collection", None, false);
        kernel.warm(&index_a, &context, None)?;
        let first_fingerprint = kernel
            .bindings
            .read()
            .map_err(|_| kernel_lock_error("bindings_read"))?
            .get(&index_a.state_key())
            .map(|binding| binding.ready_key.state_fingerprint)
            .ok_or_else(|| kernel_lock_error("binding_missing"))?;

        let index_b = make_index(&[("doc_c", vec![0.0, 1.0]), ("doc_d", vec![1.0, 0.0])])?;
        kernel.warm(&index_b, &context, None)?;
        let second_fingerprint = kernel
            .bindings
            .read()
            .map_err(|_| kernel_lock_error("bindings_read"))?
            .get(&index_b.state_key())
            .map(|binding| binding.ready_key.state_fingerprint)
            .ok_or_else(|| kernel_lock_error("binding_missing"))?;

        assert_ne!(first_fingerprint, second_fingerprint);
        assert_eq!(
            kernel.entries.read().map(|guard| guard.len()).unwrap_or(0),
            1
        );

        let output = kernel.search(&index_b, &[0.0, 1.0], 1, VectorSearchBackend::F32Hnsw)?;
        assert_eq!(output.matches[0].id.as_ref(), "doc_c");
        Ok(())
    }

    #[test]
    fn stale_persisted_ready_state_rebuilds_from_source() -> semantic_code_shared::Result<()> {
        let kernel = DfrrKernel::with_defaults();
        let snapshot_dir = temp_snapshot_dir("stale-ready-state-rebuild");
        std::fs::create_dir_all(&snapshot_dir).map_err(ErrorEnvelope::from)?;
        let context =
            VectorKernelWarmContext::new("shared-collection", Some(snapshot_dir.clone()), true);

        let index_a = make_index(&[("doc_a", vec![1.0, 0.0]), ("doc_b", vec![0.0, 1.0])])?;
        kernel.warm(&index_a, &context, None)?;
        kernel.wait_for_deferred_persist_idle()?;

        let index_b = make_index(&[
            ("doc_c", vec![0.0, 1.0]),
            ("doc_d", vec![1.0, 0.0]),
            ("doc_e", vec![0.5, 0.5]),
        ])?;
        kernel.warm(&index_b, &context, None)?;

        let output = kernel.search(&index_b, &[0.0, 1.0], 1, VectorSearchBackend::F32Hnsw)?;
        assert_eq!(output.matches[0].id.as_ref(), "doc_c");
        Ok(())
    }

    #[test]
    fn warm_retry_after_cancellation_recovers_cleanly() -> semantic_code_shared::Result<()> {
        let kernel = DfrrKernel::with_defaults();
        let index = make_index(&[("doc_a", vec![1.0, 0.0]), ("doc_b", vec![0.0, 1.0])])?;
        let context = VectorKernelWarmContext::new("cancel-retry", None, false);
        let cancellation = CancellationToken::new();
        cancellation.cancel();

        let error = kernel
            .warm(&index, &context, Some(&cancellation))
            .err()
            .ok_or_else(|| kernel_lock_error("expected_cancelled_warm"))?;
        assert!(error.is_cancelled());
        let binding = kernel
            .bindings
            .read()
            .map_err(|_| kernel_lock_error("bindings_read"))?
            .get(&index.state_key())
            .cloned()
            .ok_or_else(|| kernel_lock_error("binding_missing"))?;
        let entry = kernel.entry_for_key(&binding.ready_key)?;
        let state = entry
            .state
            .lock()
            .map_err(|_| kernel_lock_error("entry_state_lock"))?;
        assert!(matches!(*state, EntryState::Cancelled));
        drop(state);

        kernel.warm(&index, &context, None)?;
        let output = kernel.search(&index, &[1.0, 0.0], 1, VectorSearchBackend::F32Hnsw)?;
        assert_eq!(output.matches[0].id.as_ref(), "doc_a");
        Ok(())
    }

    #[test]
    fn search_without_binding_does_not_create_ready_entries() -> semantic_code_shared::Result<()> {
        let kernel = DfrrKernel::with_defaults();
        let index = make_index(&[("doc_a", vec![1.0, 0.0]), ("doc_b", vec![0.0, 1.0])])?;

        let error = kernel
            .search(&index, &[1.0, 0.0], 1, VectorSearchBackend::F32Hnsw)
            .err()
            .ok_or_else(|| kernel_lock_error("expected_missing_ready_state"))?;
        assert_eq!(error.code.to_string(), "vector:dfrr_ready_state_missing");
        assert_eq!(
            kernel
                .entries
                .read()
                .map(|guard| guard.len())
                .unwrap_or(usize::MAX),
            0
        );
        assert_eq!(
            kernel
                .bindings
                .read()
                .map(|guard| guard.len())
                .unwrap_or(usize::MAX),
            0
        );
        Ok(())
    }

    #[test]
    fn search_on_failed_entry_returns_unavailable_without_rebuilding()
    -> semantic_code_shared::Result<()> {
        let kernel = DfrrKernel::with_defaults();
        let index = make_index(&[("doc_a", vec![1.0, 0.0]), ("doc_b", vec![0.0, 1.0])])?;
        let binding = WarmBinding::from_context(
            &index,
            &VectorKernelWarmContext::new("failed-search", None, false),
            kernel.config_fingerprint,
            kernel.config.vector_runtime_path,
        );
        let entry = kernel.entry_for_key(&binding.ready_key)?;
        {
            let mut state = entry
                .state
                .lock()
                .map_err(|_| kernel_lock_error("entry_state_lock"))?;
            *state = EntryState::Failed;
        }
        kernel.register_binding(binding.clone())?;

        let error = kernel
            .search(&index, &[1.0, 0.0], 1, VectorSearchBackend::F32Hnsw)
            .err()
            .ok_or_else(|| kernel_lock_error("expected_unavailable_ready_state"))?;
        assert_eq!(
            error.code.to_string(),
            "vector:dfrr_ready_state_unavailable"
        );
        assert_eq!(
            error.metadata.get("state").map(String::as_str),
            Some("failed")
        );

        let state = entry
            .state
            .lock()
            .map_err(|_| kernel_lock_error("entry_state_lock"))?;
        assert!(matches!(*state, EntryState::Failed));
        Ok(())
    }

    #[test]
    fn claim_terminal_phase_allows_only_one_leader() -> semantic_code_shared::Result<()> {
        let entry = ReadyEntry::new();

        assert!(matches!(
            DfrrKernel::claim_terminal_phase(&entry, EntryPhase::Building)?,
            EntryWork::Leader
        ));
        assert!(matches!(
            DfrrKernel::claim_terminal_phase(&entry, EntryPhase::Building)?,
            EntryWork::Wait
        ));

        let state = entry
            .state
            .lock()
            .map_err(|_| kernel_lock_error("entry_state_lock"))?;
        assert!(matches!(&*state, EntryState::Building));
        Ok(())
    }

    #[test]
    fn promote_restore_to_building_preserves_ready_state() -> semantic_code_shared::Result<()> {
        let entry = ReadyEntry::new();
        let ready = Arc::new(empty_dfrr_state(&DfrrKernelConfig::default())?);
        {
            let mut state = entry
                .state
                .lock()
                .map_err(|_| kernel_lock_error("entry_state_lock"))?;
            *state = EntryState::Ready(Arc::clone(&ready));
        }

        match DfrrKernel::promote_restore_to_building(&entry)? {
            EntryWork::Ready(state) => assert!(Arc::ptr_eq(&state, &ready)),
            EntryWork::Wait | EntryWork::Leader => {
                panic!("ready entry must not be downgraded to building")
            },
        }

        let state = entry
            .state
            .lock()
            .map_err(|_| kernel_lock_error("entry_state_lock"))?;
        match &*state {
            EntryState::Ready(state) => assert!(Arc::ptr_eq(state, &ready)),
            other => panic!("expected ready state after guarded transition, found {other:?}"),
        }
        Ok(())
    }

    #[test]
    fn publish_error_state_preserves_ready_state() -> semantic_code_shared::Result<()> {
        let entry = ReadyEntry::new();
        let ready = Arc::new(empty_dfrr_state(&DfrrKernelConfig::default())?);
        {
            let mut state = entry
                .state
                .lock()
                .map_err(|_| kernel_lock_error("entry_state_lock"))?;
            *state = EntryState::Ready(Arc::clone(&ready));
        }

        let error = ErrorEnvelope::unexpected(
            ErrorCode::new("vector", "dfrr_test"),
            "simulated build failure",
            ErrorClass::NonRetriable,
        );
        DfrrKernel::publish_error_state(&entry, &error)?;

        let state = entry
            .state
            .lock()
            .map_err(|_| kernel_lock_error("entry_state_lock"))?;
        match &*state {
            EntryState::Ready(state) => assert!(Arc::ptr_eq(state, &ready)),
            other => panic!("expected ready state after late error publication, found {other:?}"),
        }
        Ok(())
    }

    #[test]
    fn warm_emits_stage_start_and_completion_telemetry() -> semantic_code_shared::Result<()> {
        let kernel = DfrrKernel::with_defaults();
        let index = make_generated_index(64, 8)?;
        let context = VectorKernelWarmContext::new("telemetry-stage-events", None, false);

        let (result, logs) = capture_tracing_logs(|| kernel.warm(&index, &context, None));
        result?;

        for expected in [
            "dfrr graph build started",
            "dfrr graph build completed",
            "dfrr graph reorder started",
            "dfrr graph reorder completed",
            "dfrr clustering started",
            "dfrr clustering completed",
            "dfrr rank-index build started",
            "dfrr rank-index build completed",
        ] {
            assert!(
                logs.contains(expected),
                "expected telemetry event `{expected}` in logs:\n{logs}"
            );
        }
        assert!(
            logs.contains("cluster_count="),
            "clustering completion should include cluster_count:\n{logs}"
        );
        assert!(
            logs.contains("elapsed_ms="),
            "stage telemetry should include elapsed_ms:\n{logs}"
        );
        Ok(())
    }

    #[test]
    fn warm_emits_heartbeat_when_threshold_is_zero() -> semantic_code_shared::Result<()> {
        let kernel = DfrrKernel::with_defaults();
        let index = make_generated_index(320, 8)?;
        let context = VectorKernelWarmContext::new("telemetry-heartbeat-events", None, false);

        let (result, logs) = capture_tracing_logs(|| {
            with_stage_telemetry_config(
                StageTelemetryConfig::new(Duration::ZERO, Duration::ZERO),
                || kernel.warm(&index, &context, None),
            )
        });
        result?;

        for expected in [
            "dfrr graph build still running",
            "dfrr graph reorder still running",
            "dfrr clustering still running",
            "dfrr rank-index build still running",
        ] {
            assert!(
                logs.contains(expected),
                "expected heartbeat event `{expected}` in logs:\n{logs}"
            );
        }
        Ok(())
    }
}
