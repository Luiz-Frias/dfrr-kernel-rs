//! Miri-targeted smoke test for the core build+search path.

use semantic_code_dfrr_hnsw::{
    DfrrConfig, DfrrSearchConfig, FlatGraph, Float32Vectors, build_graph, search,
};

#[test]
fn tiny_build_and_search_is_memory_safe() -> Result<(), Box<dyn std::error::Error>> {
    let vectors = Float32Vectors::from_f32(&[[1.0_f32, 0.0], [0.0, 1.0], [0.8, 0.2]])?;

    let graph_config = DfrrConfig::default();
    let mut graph = FlatGraph::new(graph_config.max_levels, graph_config.max_neighbors)?;
    let _build = build_graph(&mut graph, &vectors, graph_config)?;

    let results = search(
        &graph,
        &vectors,
        &[1.0_f32, 0.0],
        2,
        DfrrSearchConfig::from_dfrr_config(graph_config),
    )?;
    assert!(!results.is_empty());

    Ok(())
}
