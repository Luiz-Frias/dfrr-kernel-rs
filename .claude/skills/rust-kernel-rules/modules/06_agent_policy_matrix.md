<!-- Mirror of .cursor/rules/rust/modules/06_agent_policy_matrix.mdc. Source of truth is the .mdc; do not delete it. -->
# Agent Policy Matrix (Progressive Disclosure)

Purpose: a single, agent-native policy overlay with **Base → Intermediate → Advanced** guidance.
These rules are enforceable by code, CI, or runtime guardrails.

> Use this module for agent-facing systems and orchestration code.
> For concrete async primitives and Rust patterns, see `40_async_concurrency_and_services.mdc`
> (out of scope for this kernel; read the `.mdc` directly under `.cursor/rules/rust/` if needed).

## Conflict Resolution (Relative, Contextual)
- **Safety and correctness are always required**, but trade-offs are weighted by context.
- **Feature/refactor work**: capability + abstraction > minimal change (with clear docs).
- **Incremental fixes / hot paths**: minimal safe change > architectural change.
- **Root-cause architectural issues**: refactor toward robust, elegant simplicity is preferred.
- **Nightly/advanced patterns** are encouraged when ROI-positive and gated by governance.

## 1) Safety & Security
**Base (Default)**
- Tools are **deny-by-default**; request elevation with a reason before risky calls.
- Treat all external inputs as untrusted; sanitize/validate/escape before use.
- Prefer message-passing / actor-owned state over shared mutable state.

**Intermediate (Production)**
- Capability-based tool routing (least privilege per step).
- Isolate high-risk tools (shell, network, prod DB) with audit trails.
- Timeouts + cancellation on all tool calls.

**Advanced (Research)**
- Experimental features require sandboxing + security review + rollback plan.

## 2) Data & Privacy
**Base (Default)**
- Data classification tags (Public/Internal/Confidential/Restricted).
- No data moves “up” in exposure (e.g., Restricted → logs).
- Log redaction is mandatory for secrets/PII/credentials.

**Intermediate (Production)**
- Retention + purpose limitation; define TTL for agent memory/state.
- Prefer zero-copy / borrowing for large payloads when it doesn’t harm clarity.

**Advanced (Research)**
- Any dataset creation from enterprise data requires separate privacy governance.

## 3) Operational Reliability
**Base (Default)**
- Every step is bounded: timeout, retry policy, max concurrency, max payload size.
- Concurrency is explicit + bounded (fan-out caps, no unbounded spawning).
- Use `select`-style racing for timeouts and cancellation-aware orchestration.

**Intermediate (Production)**
- Idempotency required for side-effecting tools (keys, dry-run/plan modes).
- Graceful shutdown: coordinated cancellation tokens + shutdown hooks.

**Advanced (Research)**
- Lock-free/atomic structures only with measured need + targeted tests.

## 4) Evaluation & Quality
**Base (Default)**
- No silent success: outputs include verifiable artifacts (diffs, tests, status).
- CI gates: format/lint/test pass, or an explicit exception record.

**Intermediate (Production)**
- Regression harness for prompts/policies/tools (scenario tests).
- Adversarial tests for tool misuse and prompt-injection attempts.

**Advanced (Research)**
- Continuous evals (canary + shadow traffic) with auto-rollback criteria.

## 5) Governance & Change Mgmt
**Base (Default)**
- Version prompts, tool schemas, policies, routing logic.
- Clear ownership for safety constraints and policy changes.

**Intermediate (Production)**
- Release discipline: dev → staging → canary → prod + rollback playbooks.
- Persist tool-call traces with correlation IDs (privacy-safe).

**Advanced (Research)**
- Research-only features must be gated by feature flags + env controls.

## 6) Architecture & Code Patterns
**Base (Default)**
- Structured concurrency: parents own children; avoid orphan tasks.
- Use actor/message passing for stateful components.
- Many-task fan-out uses unordered futures collections with backpressure.

**Intermediate (Production)**
- Async traits: prefer GAT/associated-future patterns when feasible.
- Be explicit about `Send` requirements; isolate `!Send` with `LocalSet`.

**Advanced (Research)**
- Pinning/self-referential futures only when necessary; document invariants.

## 7) Developer Experience & Tooling
**Base (Default)**
- One-command workflows: `cargo fmt`, `cargo clippy`, `cargo test`.
- Macro use is allowed but must be documented and tested.

**Intermediate (Production)**
- Build-time checks for embedded DSLs (e.g., query macros) are encouraged.
- Make the safe path easy: internal templates for timeouts/retries/redaction.

**Advanced (Research)**
- Experimental macro systems only behind feature flags + stable fallback.

## Quick checklist
- Base rules applied everywhere; Intermediate for production; Advanced in gated sandboxes
- Concurrency is explicit + bounded; cancellation is first-class
- Logs are redacted; data exposure is controlled and tagged
