<!-- Mirror of .cursor/rules/rust/modules/95_experimental_opt_in.mdc. Source of truth is the .mdc; do not delete it. -->
# Experimental / Research Patterns (Opt-In Only)

**Use only when a pack or file explicitly opts in.** These are exploratory, unstable, or research-grade ideas.
Default stance for non-opted-in work is stable Rust + conservative patterns.

**Project note**: We actively use nightly toolchains in this repo. Experimental patterns are **opt-in** but **encouraged** when aligned with ROI and an explicit hypothesis.
See `05_toolchain_nightly_governance.md` for gating and post-op logging.

## Toolchain & Build (Nightly)
- Parallel frontend (`-Z threads`) for dev build speed
- Cranelift backend for dev builds (`codegen-backend = "cranelift"`)
- BOLT post-link optimization for critical binaries
- Dual-backend validation (Cranelift dev + LLVM release)

## Borrow Checking (Nightly)
- Polonius alpha borrow checker (`-Z polonius`)
- Lending iterators / advanced flow-sensitive borrowing
## Types & Traits (Nightly)
- Const traits (`const_trait_impl`, `~const`)
- Type Alias `impl Trait` (TAIT)
- Specialization / min-specialization
- Negative trait bounds / custom auto traits
- Arbitrary self types v2

## Ownership & Lifetimes
- Shadow arenas with reachability tracking
- Flow-insensitive collective tracking
- Deferred borrows
- Fractional uniqueness / functional ownership
- Place capability graphs
- Automated lifetime-annotation bug detection
- Ownership-driven code generation / optimization

## Types & Traits
- Trait specialization (unstable)
- Session types for protocol verification
- Witness/proof types for compile-time guarantees
- Type-level state machine verification research
- Typed design patterns beyond standard Rust idioms

## Error Handling
- AI-assisted error message generation
- Effect systems for error handling
- Error-correcting compilation / synthesized recovery
- Formal verification of error-handling protocols
- Probabilistic / streaming error modeling

## Async & Concurrency
- Session types / protocol-verified async communication
- Adaptive concurrency control / ML-driven scheduling
- TaskGroup-style frameworks beyond standard Tokio patterns
- Real-time async scheduling with latency guarantees
- Async generators / native stream syntax
- Async drop / linear-type experiments for cancellation safety
- dyn async trait object patterns (e.g., `dynosaur`-style approaches)

## Macros & Codegen
- AI-generated macro expansion pipelines
- Formal macro verification / proof-carrying macros
- Reflection-like systems implemented via proc macros
- Profile-guided macro-based optimization
- Declarative attribute/derive macros via `macro_rules!`
- Macro fragment fields / grammar-driven declarative macros
- Unsafe macros that require explicit `unsafe` at the call site

## Performance & Memory
- AI-driven performance optimization
- Automatic parallelization research
- Compile-time zero-allocation verification
- Automatic memory layout optimization / profile-guided layouts
- Optional GC integration / hybrid memory management
- Pointer provenance tracking / formal memory verification
- Fractional ownership models beyond standard Rust
- Per-collection allocator API (`Vec<T, A>`) patterns
- Portable SIMD (nightly `std::simd`) beyond stable intrinsics

## Testing
- AI-generated test cases
- Formal verification + testing integration
- Symbolic execution testing
- Adaptive test generation / oracle synthesis

## FFI & Interop
- Automatic FFI safety verification
- Cross-language optimization / cross-FFI inlining research
- Binding verification synthesis beyond standard tooling

## Embedded / no_std
- Safety-critical certification patterns (DO-178C-like)
- Formal verification workflows for embedded Rust
- Time-predictable / WCET-analyzable Rust research
- AI/TinyML deployment patterns beyond established practice

## SIMD Experimental Notes (2026 Direction)
- Portable SIMD (`std::simd`) is treated as nightly-only and opt-in in this repo policy.
- In library crates, gate SIMD with Cargo features/cfgs and keep scalar fallback parity as the default behavior.
- Prefer explicit multiversion runtime dispatch today (target-feature gated kernels + runtime selection); treat effect-based polymorphism direction as research until stabilized.
- AVX-512 masking/predication can reduce branch pressure but may not improve throughput on all hosts (frequency/downclock trade-offs); benchmark against AVX2/scalar before defaulting.
- Use detect-once-dispatch-forever for runtime kernel selection; avoid repeated feature checks in hot paths.
- Avoid blanket `#[inline(always)]` with `#[target_feature]` kernels unless benchmark evidence justifies it.

## Quick checklist
- Experimental patterns are explicitly opted in by a pack or file
- Risks and instability are documented before adoption
- Tests or proofs exist for any unsafe or performance-critical usage
- Post-op analysis note recorded (see governance module)
- SIMD experiments remain nightly + gated, with scalar fallback and measurement-backed lane/target decisions
