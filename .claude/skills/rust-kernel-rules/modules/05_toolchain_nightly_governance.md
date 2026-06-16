<!-- Mirror of .cursor/rules/rust/modules/05_toolchain_and_nightly_governance.mdc. Source of truth is the .mdc; do not delete it. -->
# Toolchain, Nightly Governance & Learning Loop

Purpose: define **how** we use nightly Rust in this repo, and how we capture what we learn.

## Project Reality (Read First)
- **We actively use nightly toolchains in this project.**
- Experimental patterns remain **opt-in**, but we **encourage** targeted use to build experience.
- The **conservative “dip-toe” approach is discouraged**; we favor ambitious pattern trials with clear rollback.
- Decisions are **informed + ROI-led**, balancing exploration with stable, functional delivery.

## Pattern Novelty Threshold (Definition + Filter)
- Treat any Rust pattern outside current comfortable practice (especially nightly or ambiguous patterns) as **new**.
- Be risk-tolerant when ROI-positive: experiential learning, performance, communication clarity, or emergent capability.
- Avoid novelty for novelty’s sake unless explicitly requested.
- Choose the “ambitious middle”: durable, sticky solutions that still make sense if the code sits untouched.
- If a pattern is not already documented in rules/modules, add a small example with a brief disclaimer, then loop back to verify outcomes.

## MUST
- **Pin the toolchain** when nightly features are used (`rust-toolchain.toml`).
- **Gate nightly-only code** behind `cfg` / feature flags with a stable fallback when feasible.
- **Bound experimental surface area**: isolate experiments to small modules or crates (contain risk, don’t avoid it).
- **State the hypothesis** for any nightly feature adoption (what it improves and how we’ll verify).
- **Record a post-op note** after adoption (see below).
- **Treat portable SIMD as nightly-only policy**:
  - `std::simd` / `portable_simd` requires nightly and must be behind Cargo feature gates in library crates.
  - Keep scalar behavior as the default path when the feature is disabled.
  - Keep `#[target_feature]` kernels out of default call paths unless selected by runtime dispatch.

## SHOULD
- **Prefer deliberate design over reflexive patching**:
  - Think through the pattern first, then implement.
  - Use a branch/loop workflow for experiments; avoid “apply → patch → test → learn” without a plan.
- **Fail fast, but safely**:
  - **Start with the hard pattern first**, then step down by elimination if it fails.
  - If results are unclear or negative, revert or quarantine behind a feature flag.
- **Use a CI matrix** where compatibility matters (stable/beta/pinned nightly).
- **Dispatch once, then run forever**:
  - Detect CPU features once at process/module init and cache the chosen kernel.
  - Avoid per-call or per-iteration runtime feature checks in hot paths.
- **Benchmark lane width instead of assuming**:
  - Validate `x4`/`x8`/`x16` lane choices per target CPU and compiler profile.
- **Avoid combining `#[inline(always)]` with `#[target_feature]` by default**:
  - Only allow when measurements show net wins and behavior remains test-parity with fallback paths.

## Priority Nightly Exploration Areas (Opt-In, Encouraged)
These are the **priority** areas to experiment in, when aligned with the current task’s ROI:
- **Borrow checking advances**: Polonius (when it unlocks designs otherwise blocked).
- **Const evaluation**: const traits + inline const for compile-time validation.
- **Build speed**: parallel frontend + Cranelift for dev builds.
- **Macro ergonomics**: declarative attr/derive macros (when stable enough for safe trials).
- **Async ergonomics**: async generators / dyn async trait patterns where they reduce boilerplate.

## Post-Op Analysis Log (Required for New Patterns)
After applying a **new** stable or experimental pattern, append a short note to:
- `.cursor/rules/rust/post_ops/collection_rust_patterns.md`

### Minimum Template
- Date
- Pattern / feature
- Context / module
- Hypothesis (expected benefit)
- Outcome (worked / didn’t / partially)
- Evidence (tests, benchmarks, qualitative notes)
- Decision (keep, revert, gate, revisit)
- Notes (including tooling friction like lints/formatters)

**Tolerance note**: If the experiment fails due to lint/formatter/tooling friction, log it as such and move on.

### Naming Guidance
- If the pattern is tied to a specific module, create a new file in `post_ops/` named after the module.
  - Example: `.cursor/rules/rust/post_ops/module_40_async_concurrency.md`
- If the pattern is tied to a pack/collection, name it after the pack.
  - Example: `.cursor/rules/rust/post_ops/pack_rust_async_service_mcp_grpc.md`

## Quick checklist
- Nightly usage is pinned and gated
- Portable SIMD is nightly + Cargo-feature-gated in libraries
- Hypothesis is explicit
- Experiment is isolated and reversible
- Runtime dispatch is detect-once-dispatch-forever
- Lane count and target-feature choices are measurement-backed
- Post-op note recorded
