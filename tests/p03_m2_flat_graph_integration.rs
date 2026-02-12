//! Integration tests for `P03.M2` flat graph behavior.

use semantic_code_dfrr_hnsw::{FlatGraph, GraphError, NodeId};

type TestResult = Result<(), Box<dyn std::error::Error>>;

#[test]
fn p03_m2_12_add_nodes_and_retrieve_neighbors() -> TestResult {
    let mut graph = FlatGraph::new(3, 4)?;
    let node_a = graph.add_node()?;
    let node_b = graph.add_node()?;
    let node_c = graph.add_node()?;

    graph.level_mut(0)?.set_neighbor(node_a, 0, Some(node_b))?;
    graph.level_mut(0)?.set_neighbor(node_a, 1, Some(node_c))?;
    graph.level_mut(1)?.set_neighbor(node_b, 0, Some(node_c))?;

    let level0_node_a = graph.level(0)?.neighbor_slice(node_a)?.to_vec();
    let level1_node_b = graph.level(1)?.neighbor_slice(node_b)?.to_vec();
    assert_eq!(level0_node_a[0], node_b.as_u32());
    assert_eq!(level0_node_a[1], node_c.as_u32());
    assert_eq!(level1_node_b[0], node_c.as_u32());
    assert_eq!(graph.level(2)?.node_count(), 3);
    assert_eq!(graph.enterpoint(), Some(node_a));

    let expected_degree = graph.level(0)?.degree(node_a)?;
    assert_eq!(expected_degree, 2);

    Ok(())
}

#[test]
fn p03_m2_invalid_access_returns_typed_graph_errors() -> TestResult {
    let mut graph = FlatGraph::new(2, 2)?;
    let node_a = graph.add_node()?;
    let level0 = graph.level_mut(0)?;
    let invalid_slot = level0.set_neighbor(node_a, 2, Some(NodeId::new(0)?));
    assert!(matches!(
        invalid_slot,
        Err(GraphError::InvalidSlotIndex { slot, .. }) if slot == 2
    ));

    assert!(matches!(
        graph.level(3),
        Err(GraphError::InvalidLevel { level: 3, .. })
    ));

    Ok(())
}
