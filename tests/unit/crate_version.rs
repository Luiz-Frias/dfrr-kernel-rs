use semantic_code_dfrr_hnsw::dfrr_hnsw_crate_version;

#[test]
fn dfrr_hnsw_crate_version_is_non_empty() {
    assert!(!dfrr_hnsw_crate_version().is_empty());
}
