//! Trybuild UI checks for kernel-config builder contracts.
//!
//! These builders are pure-optional (no `Need`-marker required fields), so
//! the pass test documents all-setters-reach-`Build` chains. The compile-
//! fail test asserts that raw-primitive setters return `Result` rather than
//! `Self` — callers MUST handle fallibility explicitly.

#[test]
fn config_builder_contracts_enforced_at_compile_time() {
    let tests = trybuild::TestCases::new();
    tests.pass("tests/ui/config_typestate_pass.rs");
    tests.compile_fail("tests/ui/config_typestate_raw_setter_returns_result.rs");
}
