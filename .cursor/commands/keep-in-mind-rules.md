Keep context modular and compact. If the task is trivial or self-explanatory, skip this file and proceed with the smallest safe context.

Decision tree:
1. Read `@.cursor/rules/core_principles.mdc` and `@.cursor/rules/rust/master-rust-ruleset.mdc` first.
2. Read `@.cursor/rules/rust/modules/00_rust_core_guardrails.mdc` next.
3. Add the default Rust policy stack:
   - `@.cursor/rules/rust/modules/05_toolchain_and_nightly_governance.mdc`
   - `@.cursor/rules/rust/modules/06_agent_policy_matrix.mdc`
   - `@.cursor/rules/rust/modules/11_agent_dev_loop_and_models.mdc`
   - `@.cursor/rules/rust/modules/10_ownership_borrowing_lifetimes.mdc`
   - `@.cursor/rules/rust/modules/12_smart_pointers_and_memory_mgmt.mdc`
   - `@.cursor/rules/rust/modules/15_modern_stdlib.mdc`
   - `@.cursor/rules/rust/modules/20_types_traits_api_design.mdc`
   - `@.cursor/rules/rust/modules/25_advanced_type_patterns.mdc`
   - `@.cursor/rules/rust/modules/30_error_handling.mdc`
4. Add only the extra modules the task actually needs:
   - `@.cursor/rules/rust/modules/35_state_machines_and_builders.mdc` for workflow/state transitions
   - `@.cursor/rules/rust/modules/40_async_concurrency_and_services.mdc` for async, services, and orchestration
   - `@.cursor/rules/rust/modules/45_cli_app_patterns.mdc` for CLI/TUI work
   - `@.cursor/rules/rust/modules/47_database_patterns_sqlx_diesel.mdc` for DB access
   - `@.cursor/rules/rust/modules/50_macros_codegen_and_cfg.mdc` for macros or feature gating
   - `@.cursor/rules/rust/modules/60_perf_and_memory_hotpaths.mdc` for hot-path or memory work
   - `@.cursor/rules/rust/modules/70_testing_bench_fuzz.mdc` for tests, benches, fuzzing
   - `@.cursor/rules/rust/modules/80_ffi_and_interop.mdc` for boundary code
   - `@.cursor/rules/rust/modules/90_embedded_no_std.mdc` for embedded targets
   - `@.cursor/rules/rust/modules/95_experimental_opt_in.mdc`, `@.cursor/rules/rust/modules/0100_simd_portable_core_and_memory.mdc`, `@.cursor/rules/rust/modules/0105_simd_dispatch_intrinsics_and_target_features.mdc`, and `@.cursor/rules/rust/modules/0110_simd_validation_benchmarking_and_stability.mdc` for experimental or SIMD work
5. If the work crosses sibling repos, branch conventions, hooks, or commit flow, read the repo `AGENTS.md` and local `justfile`/`justfile.local` before editing.
6. Stop when the context is enough; do not load unrelated packs.
