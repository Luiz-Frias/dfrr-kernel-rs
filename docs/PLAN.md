 Proposed Plan


  ## P01→P06.E2E.01 Gap-Closure Plan (Multi-Agent + Manifest Verification)

  ### Summary

  We will run a coordinated multi-agent implementation sweep to close all remaining real gaps through P06.E2E.01, then perform a strict
  reconciliation pass against .cursor/plans/dfrr_v3.roadmap.plan.md and related checklist manifests so status reflects actual repo truth.

  ### Scope (locked)

  - Close all gaps: implement remaining code/tests/docs plus roadmap/checklist status sync.

  ### Workstreams and Agent Ownership

  1. Agent A: Kernel Integration (P06.M1 + P06.M1B residuals)

  - Implement feature-gated DfrrKernel adapter path in crates/vector.
  - Replace current Dfrr => kernel_unsupported dispatch with gated concrete path.
  - Resolve P06.M1B residual TODO by fully moving rerank window/orchestration into kernel abstraction entrypoints.
  - Ensure no ad-hoc boolean toggles bypass lane/state-machine policy.

  2. Agent B: Config + Adapter + Snapshot Interop (P06.M2 + P06.M3 residuals)

  - Complete kernel selection plumbing consistency across:
      - crates/config parse/env/fixtures/docs
      - crates/adapters/src/vectordb_local.rs
      - crates/infra/src/vectordb_factory.rs
  - Finalize snapshot kernel mismatch/reindex migration coverage and error surface.
  - Add/adjust missing fixtures for explicit vectorKernel and force-reindex semantics.

  3. Agent C: CLI Surface + Output + Self-check (P06.M4 residuals + P06.E2E alignment)

  - Ensure --vector-kernel behavior is consistently wired for index/search/reindex where intended.
  - Add kernel metadata exposure in CLI JSON outputs where roadmap expects it.
  - Extend self-check output to include effective kernel reporting.
  - Add/adjust unit+integration coverage for CLI kernel override behavior and invalid values.

  4. Agent D: Docs + Plan/Checklist Sync

  - Update docs to match implemented behavior:
      - docs/reference/cli-usage.md
      - docs/internals/local-index.md
      - docs/vector-snapshot-format.md
      - docs/internals/vector-kernel.md
  - Sync roadmap item statuses for P05/P06 items once implementation and tests pass.
  - Sync any phase exit checklist artifacts under docs/_archive/phases/ if used as closure gates.

  ### Orchestration Protocol

  1. Spawn agents in parallel with strict file ownership boundaries:

  - Agent A: crates/vector/** (plus kernel-specific tests/docs references only).
  - Agent B: crates/config/**, crates/adapters/src/vectordb_local.rs, crates/infra/src/vectordb_factory.rs, config/adapters/infra tests.
  - Agent C: bins/cli/**, CLI tests, tests/e2e/phase06_cli_kernel.rs.
  - Agent D: docs + plan/checklist files only.

  2. Agents must not modify files outside ownership unless explicitly reassigned.
  3. Integration coordinator (me) performs final conflict resolution and end-to-end validation.

  ### Implementation Checklist (decision-complete)

  1. Kernel completion criteria

  - VectorKernel supports both HnswRs and feature-gated Dfrr.
  - Unsupported-kernel error only appears when feature is disabled or requested mode is invalid for build.
  - P06.M1B TODO in crates/vector/src/lib.rs removed by actual migration.

  2. Config/adapter/snapshot criteria

  - vectorKernel explicit + default behavior consistent in schema, env parsing, and overrides.
  - Kernel mismatch path returns deterministic typed error.
  - Force-reindex migration rewrites metadata and remains tested.

  3. CLI criteria

  - --vector-kernel accepted where roadmap defines.
  - Invalid kernel values yield deterministic invalid-input errors.
  - JSON output and self-check include kernel metadata where roadmap requires.

  4. Docs criteria

  - CLI usage documents kernel flag behavior and examples.
  - Local index + snapshot docs include kernel metadata/migration details.
  - Internal kernel doc reflects final implemented dispatch model.

  ### Verification and Exit Gates

  1. Run targeted suites per workstream, then full gate:

  - cargo test -p semantic-code-dfrr-hnsw --test p05_m3_index_state_integration
  - cargo test -p semantic-code-dfrr-hnsw --test p06_bridge_from_phase05
  - cargo test --test phase06_cli_kernel
  - cargo test -p semantic-code-config
  - cargo test -p semantic-code-adapters vectordb_local -- --nocapture
  - cargo test -p semantic-code-infra --test adapter_selection
  - cargo test -p semantic-code-cli
  - just pc
  - just pc-full

  2. If any gate fails, return item to owning agent with exact failing test/log and patch scope.


  - Implemented + Verified
  - Implemented but not verified
  - Not implemented

  2. Update .cursor/plans/dfrr_v3.roadmap.plan.md statuses from evidence only (test/file mapping).
  3. Update phase checklist manifest(s) to reflect final truth.
  4. Produce a closure report with:

  - Item IDs changed
  - Evidence (test names/files)
  - Any deferred items with explicit rationale.

  ### Public API / Interface Changes Expected

  - VectorKernel dispatch behavior may add feature-gated DfrrKernel runtime path.
  - CLI self-check JSON schema may gain vectorKernel/effective-kernel fields.
  - CLI JSON output for index/search may include kernel metadata field(s).
  - Config fixtures may add explicit vectorKernel and force-reindex examples.

  ### Test Scenarios to Explicitly Cover

  1. Default kernel remains hnsw-rs.
  2. Explicit dfrr behaves correctly when feature enabled.
  3. Explicit dfrr fails deterministically when feature disabled.
  4. Snapshot kernel mismatch produces expected error code.
  5. Force-reindex rewrites mismatch metadata and recovers search.
  6. CLI --vector-kernel override is honored across index/search.
  7. Invalid CLI/kernel config input returns deterministic invalid-input error.
  8. P06.E2E.01 remains green after all changes.

  ### Assumptions and Defaults

  - Branch is implementation-ready and clean enough for parallel edits.
  - just pc-full is the final closure gate for marking roadmap items complete.
  - If roadmap wording is broader than code reality, closure is based on executable evidence (tests + behavior), not prose interpretation.
  - Multi-agent conflicts are resolved by the coordinator, preserving behavior over stylistic changes.

## Workstream D Sync (2026-02-19)

### Scope

- Owned files only: `docs/**`, `.cursor/plans/dfrr_v3.roadmap.plan.md`, `PLAN.md`
- Conservative sync while other agents are still landing code

### Executable Evidence Run

- `cargo test --test phase06_cli_kernel` (pass)
- `cargo test -p semantic-code-adapters v2_load_rejects_kernel_mismatch_without_force_reindex` (pass)
- `cargo test -p semantic-code-adapters v2_load_force_reindex_rewrites_kernel_metadata` (pass)
- `cargo test -p semantic-code-config vector_kernel_defaults_to_hnsw_rs` (pass)
- `cargo test -p semantic-code-config explicit_vector_kernel_is_honored` (pass)
- `cargo test -p semantic-code-config vector_db_vector_kernel_env_parses_value` (pass)
- `cargo test -p semantic-code-infra --test adapter_selection vectordb_dfrr_kernel_selection_matches_build_support` (pass)
- `cargo test -p semantic-code-cli self_check_json_output_shape` (pass)

### Roadmap Status Updates Applied

- `P01` through `P04`: no status changes (all already `completed` in roadmap file).
- `P05`: no status changes in this workstream (left as-is due non-owned implementation areas still in flight).
- `P06-M1.*` core kernel abstraction and gating updates advanced to `completed` except lane/state-machine parity follow-ups in `P06-M1B-05/07/08`.
Evidence: `crates/vector/src/lib.rs`, `crates/vector/Cargo.toml`, `cargo test -p semantic-code-vector`, `cargo test -p semantic-code-vector --features experimental-dfrr-kernel`, `cargo test -p semantic-code-dfrr-hnsw --test p06_bridge_from_phase05`.
- `P06-M2.*` kernel config/adapter/snapshot selection updates advanced to `completed` except schema/telemetry follow-up items `P06-M2-11/12/15`.
Evidence: `crates/config/src/{schema.rs,env.rs,load.rs}`, `crates/adapters/src/vectordb_local.rs`, `crates/infra/src/vectordb_factory.rs`, `cargo test -p semantic-code-config`, `cargo test -p semantic-code-adapters vectordb_local -- --nocapture`, `cargo test -p semantic-code-infra --test adapter_selection`.
- `P06-M3.*` snapshot kernel mismatch/migration path moved to `completed` end-to-end.
Evidence: `crates/adapters/src/vectordb_local.rs`, `docs/vector-snapshot-format.md`, `docs/internals/local-index.md`, adapter kernel-mismatch tests.
- `P06-M4.*` CLI kernel flag/output/self-check updates moved to `completed` except warning/fixture/exit follow-up items `P06-M4-10/12/15`.
Evidence: `bins/cli/src/{args.rs,main.rs,dev.rs,vector_kernel.rs,commands/*}`, `bins/cli/tests/cli_local_integration.rs`, `cargo test -p semantic-code-cli`.
- `P06-E2E-01` remains `completed`.
Evidence: `tests/e2e/phase06_cli_kernel.rs` (`p06_e2e_default_kernel_search`, `p06_e2e_explicit_hnsw_kernel_matches_default`, `p06_e2e_dfrr_kernel_feature_gated_behavior`, `p06_e2e_config_kernel_round_trip`, `p06_e2e_snapshot_records_kernel_metadata`, `p06_e2e_snapshot_records_explicit_kernel`).

### Roadmap Status Updates Deferred (Conservative)

- Remaining non-complete items are intentionally left open where roadmap intent is broader than current shipped behavior:
`P06-M1B-05`, `P06-M1B-07`, `P06-M1B-08`, `P06-M2-11`, `P06-M2-12`, `P06-M2-15`, `P06-M4-10`, `P06-M4-12`, `P06-M4-15`.
Evidence: code/test coverage listed above plus final gates.

### Current Gap Notes (Observed)

- `just pc` passed.
- `just pc-full` passed.
