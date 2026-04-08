# DFRR Segmented Runtime

## Why it matters

DFRR used to treat the full `Float32Vectors` payload as one contiguous in-memory
runtime artifact. That made the compatibility path easy, but it forced the
kernel to carry the same residency shape regardless of whether the caller could
already identify a smaller working set from published generation metadata.

The segmented runtime changes that contract:

- the canonical runtime path is now `segmented_source_v1`
- the deprecated compatibility path is `legacy_vector_index_v0`
- search still consumes one immutable `DfrrReadyState`
- the float-vector portion of that ready state is no longer required to stay
  contiguous in memory

In practical terms, this lets DFRR keep graph traversal semantics stable while
moving distance scoring onto a segment-addressed vector store.

## What shipped

### Runtime-path contract

`DfrrKernelConfig` now carries a versioned `vector_runtime_path`:

- `segmented_source_v1`
  - canonical path
  - runtime vectors are materialized as `SegmentedFloatVectors`
  - `DfrrKernel::warm_from_source()` can build directly from a published
    generation source instead of requiring a host `VectorIndex` rebuild first
- `legacy_vector_index_v0`
  - deprecated compatibility path
  - runtime vectors remain contiguous `Float32Vectors`

The resolved runtime path is persisted in ready-state metadata so restore logic
can validate what was written and reconstruct the expected in-memory form.

### In-memory layout

`SegmentedFloatVectors` introduces a typed manifest-backed runtime store:

- `SegmentedFloat32Manifest`
- `Float32SegmentLayout`
- `NodeVectorAddress`
- typed `SegmentId`

`v1` uses one physical segment per routed cluster group. Logical `NodeId`
ordering stays stable; node ids are not renumbered to match segment layout.

### Batch scoring primitive

`src/dfrr/batch.rs` adds the bounded producer-consumer primitive used by the
segmented runtime:

- bounded `crossbeam-channel` for backpressure
- `rayon` parallel scoring across batches
- intended for routed-cluster scans and rerank-style batch work

This is not used to change graph-hop semantics. Graph traversal still depends on
direct lookup over the in-memory graph and node-addressed vector access.

### Persistence compatibility

The persisted ready-state metadata now records:

- configured runtime path
- resolved runtime path

The persisted float payload remains compatible with the legacy contiguous
snapshot format on disk. On restore, the segmented path reconstructs
`SegmentedFloatVectors` from the persisted contiguous bytes plus the
cluster-derived grouping already present in the rank index.

That means the compatibility boundary is:

- **disk**: contiguous float payload retained for compatibility
- **memory**: segmented float residency for `segmented_source_v1`

## Operational guidance

### For host adapters

- Prefer `warm_from_source()` when the caller already has a published generation
  source.
- Treat `legacy_vector_index_v0` as a fallback path, not the default.
- Continue to prewarm explicit DFRR ready-state fingerprints before search.

### For restore/load flows

- Search remains restore-only: it must not build ready state opportunistically.
- Missing required ready state still returns the explicit
  `vector:dfrr_ready_state_missing` error.
- Source-backed warm should happen once per load path unless WAL replay mutates
  the loaded collection and invalidates the warmed runtime.

### Memory model

- `FlatGraph` remains resident.
- `BinaryVectors` remain resident.
- only the float-vector runtime representation changes shape under the segmented
  path.

## Migration notes

If you integrate DFRR through `semantic-code-agents-rs` or another host:

1. Default new configurations to `segmented_source_v1`.
2. Keep older contiguous snapshots readable during the transition window.
3. Expect the next successful persist to record runtime-path metadata alongside
   the existing ready-state manifest.
4. Do not assume batch scoring implies streaming graph traversal. The segmented
   runtime only changes the vector-residency/scoring side of the kernel.
