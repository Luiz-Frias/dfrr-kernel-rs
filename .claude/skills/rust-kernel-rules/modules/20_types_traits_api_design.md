<!-- Mirror of .cursor/rules/rust/modules/20_types_traits_api_design.mdc. Source of truth is the .mdc; do not delete it. -->
# Type System, Traits & API Design

## MUST
- **Prefer clarity over generic cleverness** at public boundaries.
- **Avoid deep/complex trait hierarchies**: keep traits small, cohesive, and composable.
- **Do not overuse `dyn Trait`**:
  - Prefer generics/static dispatch in performance-critical code.
  - Use trait objects only when dynamic dispatch is required and acceptable.
- **Avoid generic parameter proliferation**: if signatures become unreadable, reconsider the design.
- **Respect object safety**: if a trait is intended for dynamic dispatch, avoid generic methods and `Self: Sized` requirements that break object safety.
- **Use newtypes for invariants and IDs**; avoid “naked primitives” that allow invalid states.

## SHOULD
- **Use associated types** when they simplify bounds and improve readability.
- **Use `where` clauses** for non-trivial bounds.
- **Type-driven design**:
  - Make invalid states unrepresentable.
  - Prefer enums for sum types / mutually exclusive states.
- **Prefer compile-time workflow guarantees for multi-stage pipelines** (for example `index -> search -> rerank`) when they reduce runtime-invalid transitions.
- **Sealed traits** when you need to prevent downstream implementations and keep APIs stable.
- **Type-state programming** for compile-time verified state machines.
- **Trait composition over inheritance-like patterns**: build behavior from multiple bounds.
- **Trait upcasting for `dyn`** when you need to treat a `dyn SubTrait` as `dyn SuperTrait` (reduces boilerplate in layered trait designs).
- **Trait alias pattern** (stable workaround): define a small “aggregate” trait + blanket impl to group bounds for readability.

## Anti-patterns to avoid
- Trait object overuse (especially in hot paths) without measurement
- Overly complex trait hierarchies / super-trait webs
- Implementing “every trait” for hypothetical use cases
- Newtype proliferation that destroys ergonomics without real safety gains

## MAY (Advanced, with clear benefit)
- **HRTBs** (`for<'a> ...`) for lifetime-polymorphic trait/closure bounds.
- **GATs** for lending-style APIs and advanced iterator patterns.
- **Const generics** for compile-time sized containers and specialization by constants.
- **Auto/marker traits** (`Send`, `Sync`, custom markers) to encode properties.
- **Profile-first advanced typing policy**: adopt GAT/lending internals only after profiling shows a material bottleneck, and keep public APIs readability-first.

## Experimental (opt-in only)
- See `95_experimental_opt_in.md` (Types & traits)

## Enforcement (recommended)
- Prefer APIs where misuse becomes a type error.
- Add targeted tests around state transitions and trait-object boundaries.

## Quick checklist
- Public traits are small, cohesive, and object-safe when needed
- Generic bounds are minimal and readable (prefer `where` for clarity)
- `dyn Trait` is justified and not used on hot paths
- Newtypes/enum states enforce invariants rather than runtime checks
