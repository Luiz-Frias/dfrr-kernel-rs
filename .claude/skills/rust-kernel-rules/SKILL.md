---
name: rust-kernel-rules
description: Rust coding rules for the dfrr-kernel-rs vector/ANN search kernel (HNSW/DFRR). Load when writing or reviewing Rust in this repo — covers the core guardrails (no unwrap/expect/panic, gated unsafe, clone discipline), hot-path performance and memory layout, portable SIMD (nightly, feature-gated, scalar-parity), typestate builders and FSMs, trait/API design, error handling, smart pointers, modern stdlib (LazyLock/OnceLock), unsafe encapsulation, nightly governance, and SIMD validation. Use when the task touches kernel performance, graph traversal, scoring loops, quantization, mmap, the search pipeline, or any production .rs/Cargo.toml change.
---

# Rust Kernel Rules (dfrr-kernel-rs)

This Skill is the **on-demand body** of the repo's Rust ruleset. The always-on layer is
`.cursor/rules/master-index.md` + `.cursor/rules/core_principles.md` (both auto-loaded). Read the
specific module below for the area you're touching — "long reference material costs almost nothing
until you need it."

These modules are faithful `.md` mirrors of the Cursor `.mdc` rule capsules under
`.cursor/rules/rust/`. The `.mdc` originals remain the Cursor source of truth; this Skill exists
because Claude Code and Codex don't parse Cursor's `.mdc` frontmatter.

## This repo is a vector / ANN search kernel

Default reading order = the **Rust Vector / ANN Kernel pack** (HNSW / DFRR). Use this pack for
performance-sensitive vector search, graph traversal, scoring loops, and memory-heavy indices.

**Priorities / conflict resolution for this pack:**
- Determinism + correctness > micro-optimizations
- Performance budgets can justify complexity (only with measurement + tests)
- Data layout + allocation discipline > abstraction-heavy designs

### Load these modules in order (pack core)

1. [`modules/00_core_guardrails.md`](modules/00_core_guardrails.md) — baseline MUST/MUST-NOT for every edit
2. [`modules/05_toolchain_nightly_governance.md`](modules/05_toolchain_nightly_governance.md) — nightly gating + post-op logging
3. [`modules/10_ownership_borrowing_lifetimes.md`](modules/10_ownership_borrowing_lifetimes.md)
4. [`modules/12_smart_pointers_memory_mgmt.md`](modules/12_smart_pointers_memory_mgmt.md)
5. [`modules/20_types_traits_api_design.md`](modules/20_types_traits_api_design.md)
6. [`modules/25_advanced_type_patterns.md`](modules/25_advanced_type_patterns.md)
7. [`modules/60_perf_memory_hotpaths.md`](modules/60_perf_memory_hotpaths.md) — hot paths, allocation, cache layout, SIMD decision tree
8. [`modules/70_testing_bench_fuzz.md`](modules/70_testing_bench_fuzz.md) — incl. SIMD scalar-parity validation

### Optional add-ons (read when the task hits them)

- [`modules/0100_simd_portable_core_and_memory.md`](modules/0100_simd_portable_core_and_memory.md) — explicit SIMD lane/tail/memory patterns
- [`modules/0105_simd_dispatch_intrinsics_target_features.md`](modules/0105_simd_dispatch_intrinsics_target_features.md) — ISA-specialized kernels, dispatch policy
- [`modules/0110_simd_validation_benchmarking_stability.md`](modules/0110_simd_validation_benchmarking_stability.md) — parity/perf gating on SIMD search paths
- [`modules/95_experimental_opt_in.md`](modules/95_experimental_opt_in.md) — portable-SIMD / ISA-multiversion experiments
- [`modules/15_modern_stdlib.md`](modules/15_modern_stdlib.md) — `LazyLock` globals, static config, detect-once dispatch
- [`modules/30_error_handling.md`](modules/30_error_handling.md) — the kernel exposes library APIs
- [`modules/28_unsafe_encapsulation.md`](modules/28_unsafe_encapsulation.md) — relevant to `src/mmap.rs` (only unsafe location)

### Cross-cutting (read when relevant)

- [`modules/35_state_machines_builders.md`](modules/35_state_machines_builders.md) — typestate builders + enum FSMs.
  Directly relevant: the `SearchPlanBuilder` typestate pipeline and `IndexState::Staging → Ready` cutover.
- [`modules/06_agent_policy_matrix.md`](modules/06_agent_policy_matrix.md) — Base→Intermediate→Advanced policy overlay
  for agent-facing systems and orchestration code.

## Out of scope for this kernel

Async-service, CLI, database, FFI, embedded, macro-codegen modules and the other packs are **not**
mirrored here (a single-crate sync-core ANN kernel doesn't use them). If a task genuinely crosses
into one of those areas, read the `.mdc` directly under `.cursor/rules/rust/`. See the
"Out of scope" table in `.cursor/rules/master-index.md`.

## After trying a new pattern

Append a post-op note to `.cursor/rules/rust/post_ops/collection_rust_patterns.md`
(Date / Pattern / Context / Hypothesis / Outcome / Evidence / Decision / Notes). This is required
by the nightly-governance module whenever you adopt a new stable or experimental pattern.
