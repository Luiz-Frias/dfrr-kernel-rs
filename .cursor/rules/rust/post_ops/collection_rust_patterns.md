# Rust Pattern Post-Op Log

Use this log to record outcomes of **new** stable or experimental patterns.

## Entry Template
- Date:
- Pattern / feature:
- Context / module:
- Hypothesis (expected benefit):
- Outcome (worked / didn’t / partially):
- Evidence (tests, benchmarks, qualitative notes):
- Decision (keep, revert, gate, revisit):
- Notes (include tooling friction like lints/formatters):

---

- Date: 2026-02-10
- Pattern / feature: Safe mmap wrapper with isolated unsafe boundary (`memmap2`)
- Context / module: `crates/vector/src/mmap.rs` (P01.M2.01-15)
- Hypothesis (expected benefit): Enable deterministic, typed-error mmap foundation for snapshot v2 while keeping unsafe auditable and localized.
- Outcome (worked / didn’t / partially): Worked.
- Evidence (tests, benchmarks, qualitative notes): New unit tests for temp-file mapping + size mismatch + missing-file typed errors; integration test maps snapshot bytes fixture; `just pc-full` passed after Milvus dependency was started.
- Decision (keep, revert, gate, revisit): Keep.
- Notes (include tooling friction like lints/formatters): Replaced `#[allow(unsafe_code)]` with `#[expect(unsafe_code,...)]` due `clippy::allow-attributes`; replaced range indexing with `.get(offset..end)` due `clippy::indexing-slicing`.

- Date: 2026-02-11
- Pattern / feature: Magic-header + JSON metadata envelope for versioned binary snapshot companions
- Context / module: `crates/vector/src/snapshot.rs` (P01.M3.01-15)
- Hypothesis (expected benefit): Provide a stable, typed metadata contract for v2 snapshots before binary payload read/write lands, while keeping version detection explicit and migration-friendly.
- Outcome (worked / didn’t / partially): Worked.
- Evidence (tests, benchmarks, qualitative notes): Added unit tests for version detection + metadata roundtrip + overflow path; added integration tests for temp-dir read/write and fixture decoding; `just pc-full` passed.
- Decision (keep, revert, gate, revisit): Keep.
- Notes (include tooling friction like lints/formatters): `clippy::missing-const-for-fn` required `validate_meta` to be `const fn`.

- Date: 2026-02-11
- Pattern / feature: Versioned binary snapshot bundle with mmap read path, CRC32 integrity check, and optional v1->v2 auto-upgrade
- Context / module: `crates/vector/src/snapshot.rs` + integration fixtures/tests (P01.M4.01-15)
- Hypothesis (expected benefit): Make v2 snapshot IO deterministic and corruption-aware while preserving a migration path from legacy JSON snapshots.
- Outcome (worked / didn’t / partially): Worked.
- Evidence (tests, benchmarks, qualitative notes): Added unit tests for write/read roundtrip, checksum mismatch, and auto-upgrade; integration tests for v1 upgrade, mmap length mismatch, and fixture bundle load; `just pc-full` passed with Milvus up.
- Decision (keep, revert, gate, revisit): Keep.
- Notes (include tooling friction like lints/formatters): Switched from long hex hash strings to CRC32 metadata to satisfy repository secret-scanning hooks while still meeting the CRC/hash integrity requirement.

- Date: 2026-03-01
- Pattern / feature: Blocking proof lanes for typestate kernel (`trybuild` + `miri` + `loom`) in local pre-push path
- Context / module: `justfile`, `.pre-commit-config.yaml`, `tests/miri_smoke.rs`, `tests/loom_index_state_progress.rs`, `Cargo.toml`
- Hypothesis (expected benefit): Keep typestate/sealing correctness and publication-order safety continuously enforced before push with deterministic local commands.
- Outcome (worked / didn’t / partially): Worked.
- Evidence (tests, benchmarks, qualitative notes): `just proof` passes; `just pc-full` passes with `cargo-trybuild`, `cargo-miri`, and `cargo-loom` hooks enabled.
- Decision (keep, revert, gate, revisit): Keep; revisit only if lane runtime materially impacts developer flow.
- Notes (include tooling friction like lints/formatters): Miri smoke fixture needed API-aligned constructors and graph-level count parity with `DfrrConfig::max_levels`.
