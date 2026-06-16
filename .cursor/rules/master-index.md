# Rust Kernel Ruleset — Master Index (Tier-0, always-on)

> **What this is.** A tiny always-on router for the dfrr-kernel-rs Rust ruleset, modeled on
> how Claude Code Skills work: a small index that is always in context + heavy reference
> bodies that load **on demand**. This file + `core_principles.md` are the only always-on
> rule docs. Everything else is pulled in by the `rust-kernel-rules` Skill when the work
> touches that area.
>
> **Why this exists.** Claude Code and Codex auto-load plain `.md` files under `.claude/rules`
> (symlink → `../.cursor/rules`) but do **not** parse Cursor's `.mdc` frontmatter. So the
> rich `.mdc` ruleset (master-rust-ruleset + 25 modules + 8 packs) was invisible to both
> agents. This index + the Skill make it visible without paying the token cost up front.

---

## Always-on hard guardrails (non-negotiable)

These are the load-bearing MUST/MUST-NOT constraints. They are cheap, universal, and apply
to **every** edit in this repo. (Full rationale + recipes live in the Skill — see routing below.)

- **No `unwrap()` / `expect()` / `panic!()` in non-test code.** Use `Result` + `?` + context.
  Only exception: an impossible state guarded by a local invariant **and** a comment proving why.
- **Never ignore `Result` / `JoinHandle`.** Propagate, handle, or log with debuggable context.
- **No "clone as a fix."** Any `.clone()` on a non-trivial path needs a concrete rationale.
- **`unsafe` is gated.** Each block states its safety invariant(s) and is encapsulated behind a
  safe API. In this repo, `unsafe` is confined to `src/mmap.rs` (the only allowed location).
- **No `#[allow(clippy::*)]` in production.** Test code may use `#[allow(..., reason = "...")]`
  with a required reason.
- **Experimental / nightly patterns are opt-in only.** Do not introduce nightly features,
  research patterns, or "clever" type tricks unless the task explicitly opts in.
- **Portable SIMD (`std::simd`) is nightly-only + feature-gated**, with a behavior-equivalent
  scalar fallback enabled by default. Runtime ISA dispatch is detect-once-dispatch-forever.
- **Correctness + determinism > performance.** Never trade soundness for speed; any optimization
  that adds complexity or `unsafe` must be justified by measurement and guarded by tests.

When in doubt on any of the above, invoke the `rust-kernel-rules` Skill and read the relevant module.

---

## Routing — "when working on X → read rule file Y"

All `Y` paths below are supporting files of the `rust-kernel-rules` Skill
(`.claude/skills/rust-kernel-rules/modules/…`). The Skill's own `SKILL.md` is the entrypoint;
read the specific module when the task touches that area. This repo is a **vector / ANN search
kernel**, so the default reading order is the ANN-kernel pack (see `SKILL.md`).

| When you are working on… | Read |
|---|---|
| Any production edit (baseline constraints, clone/unwrap/unsafe policy) | `modules/00_core_guardrails.md` |
| Nightly features, `portable_simd` gating, post-op logging discipline | `modules/05_toolchain_nightly_governance.md` |
| Ownership/borrow design, lifetimes, arenas, `Pin`, interior mutability | `modules/10_ownership_borrowing_lifetimes.md` |
| `Box`/`Rc`/`Arc`/`Weak`, lock choice (`Mutex` vs `RwLock`), shared state | `modules/12_smart_pointers_memory_mgmt.md` |
| `LazyLock`/`OnceLock`/`LazyCell` globals, detect-once dispatch statics | `modules/15_modern_stdlib.md` |
| Trait design, `dyn` vs generics, newtypes, object safety, public API shape | `modules/20_types_traits_api_design.md` |
| GATs, sealed traits, variance, const generics, `PhantomData`, never type | `modules/25_advanced_type_patterns.md` |
| Library error model (`thiserror`/`anyhow`), error context, `JoinError` | `modules/30_error_handling.md` |
| Typestate builders, enum FSMs, guarded transitions (search pipeline) | `modules/35_state_machines_builders.md` |
| Hot-path perf, allocation discipline, cache layout, SIMD decision tree, mmap | `modules/60_perf_memory_hotpaths.md` |
| Tests, benches, fuzz, SIMD scalar-parity validation, tail-edge matrix | `modules/70_testing_bench_fuzz.md` |
| `unsafe` invariants + safe wrappers (relevant to `src/mmap.rs`) | `modules/28_unsafe_encapsulation.md` |
| Explicit portable-SIMD lane/tail/memory patterns in kernels | `modules/0100_simd_portable_core_and_memory.md` |
| ISA-specialized kernels, `#[target_feature]`, dispatch policy | `modules/0105_simd_dispatch_intrinsics_target_features.md` |
| SIMD parity/perf gating, benchmarking, regression stability | `modules/0110_simd_validation_benchmarking_stability.md` |
| Nightly/experimental research patterns (opt-in annex) | `modules/95_experimental_opt_in.md` |
| Agent-facing systems, orchestration, safety/privacy/reliability matrix | `modules/06_agent_policy_matrix.md` |

### Out of scope for this kernel (available in `.cursor/rules/` if a task needs them)

These `.mdc` modules/packs exist under `.cursor/rules/rust/` but are **not** mirrored into the Skill
because they do not apply to a single-crate ANN search kernel. Read the `.mdc` directly (full path
shown) only if a task genuinely crosses into that territory:

- `.cursor/rules/rust/modules/11_agent_dev_loop_and_models.mdc` — prototype→test→harden loop, mental models
- `.cursor/rules/rust/modules/40_async_concurrency_and_services.mdc` — Tokio services (kernel is sync-core)
- `.cursor/rules/rust/modules/45_cli_app_patterns.mdc` — CLI UX / exit codes
- `.cursor/rules/rust/modules/47_database_patterns_sqlx_diesel.mdc` — SQLx/Diesel pooling + migrations
- `.cursor/rules/rust/modules/50_macros_codegen_and_cfg.mdc` — macro/codegen patterns
- `.cursor/rules/rust/modules/80_ffi_and_interop.mdc` — FFI / interop
- `.cursor/rules/rust/modules/90_embedded_no_std.mdc` — embedded / `no_std`
- `.cursor/rules/rust/packs/pack_rust_*` (agent_harness, agent_discipline, async_service_mcp_grpc,
  llm_inference_embeddings_onnx, cli_tui_shell, desktop_tauri_shell, simd_patterns) — other profiles

### Post-op pattern logs (already plain `.md`, already auto-loaded)

- `.cursor/rules/rust/post_ops/collection_rust_patterns.md` — running log; **append here after trying a new pattern**
- `.cursor/rules/rust/post_ops/pq_kmeans_perf.md` — PQ k-means perf round-1 post-op
