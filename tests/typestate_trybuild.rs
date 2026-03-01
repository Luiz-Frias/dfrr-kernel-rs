//! Trybuild UI checks for DFRR typestate transition invariants.

#[test]
fn typestate_transitions_enforced_at_compile_time() {
    let tests = trybuild::TestCases::new();
    tests.pass("tests/ui/typestate_pass.rs");
    tests.compile_fail("tests/ui/typestate_fail_build_before_cluster.rs");
    tests.compile_fail("tests/ui/typestate_fail_finalize_before_search.rs");
    tests.compile_fail("tests/ui/typestate_fail_run_after_rerank.rs");
    tests.compile_fail("tests/ui/typestate_fail_external_cluster_state.rs");
    tests.compile_fail("tests/ui/typestate_fail_external_plan_phase.rs");
}
