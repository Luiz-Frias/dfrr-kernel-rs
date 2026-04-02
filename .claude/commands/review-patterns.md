# Review Architectural Patterns for $ARGUMENTS

Read through the Rust rulesets and identify which architectural patterns apply to the current implementation scope.

## Steps

### 1. Load Rulesets
Read these rule modules from .cursor/rules/rust/modules/:
- 20_types_traits_api_design.mdc (traits, sealed traits, type-state)
- 25_advanced_type_patterns.mdc (GATs, const generics, variance)
- 35_state_machines_and_builders.mdc (typestate outer/FSM inner, builder pattern)
- 60_perf_and_memory_hotpaths.mdc (hot-path patterns)
- 70_testing_bench_fuzz.mdc (testing patterns)

### 2. Load the Vector Kernel Pack
Read .cursor/rules/rust/packs/pack_rust_vector_ann_kernel.mdc for domain-specific patterns.

### 3. Pattern Identification
For the scope described in $ARGUMENTS, identify which patterns apply:

| Pattern | Applies? | Where | Notes |
|---------|----------|-------|-------|
| Typestate (outer) | | | Compile-time state machine for API phases |
| FSM (inner) | | | Runtime state transitions within a typestate phase |
| Builder | | | Configuration assembly before execution |
| Actor | | | Message-passing stateful component |
| Strategy | | | Swappable algorithm behind a trait |
| Factory | | | Object creation with variant resolution |
| Producer/Consumer | | | Async pipeline with bounded fan-out |
| Sealed trait | | | Prevent downstream implementations |

### 4. Output
Present:
- Which patterns are already used in the affected code
- Which patterns SHOULD be used based on the rulesets
- Any pattern mismatches or opportunities for improvement
- Concrete recommendations with file:line references
