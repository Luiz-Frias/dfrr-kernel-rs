use semantic_code_dfrr_hnsw::graph::EMPTY_NEIGHBOR;
use semantic_code_dfrr_hnsw::{FlatGraph, LevelGraph, NodeId};

type TestResult = Result<(), Box<dyn std::error::Error>>;

#[test]
fn levelgraph_neighbor_indexing_is_row_contiguous() -> TestResult {
    let mut level = LevelGraph::empty(0, 3)?;
    let first = level.add_node()?;
    let second = level.add_node()?;
    let third = level.add_node()?;

    level.set_neighbor(first, 0, Some(second))?;
    level.set_neighbor(first, 1, Some(third))?;
    level.set_neighbor(second, 2, Some(first))?;

    let first_neighbors = level.neighbor_slice(first)?;
    let second_neighbors = level.neighbor_slice(second)?;

    assert_eq!(first_neighbors[0], second.as_u32());
    assert_eq!(first_neighbors[1], third.as_u32());
    assert_eq!(second_neighbors[2], first.as_u32());
    assert_eq!(level.degree(first)?, 2);
    assert_eq!(level.degree(second)?, 1);

    Ok(())
}

#[test]
fn levelgraph_sentinel_behavior_is_supported() -> TestResult {
    let mut level = LevelGraph::empty(1, 2)?;
    let node = level.add_node()?;

    let neighbors = level.neighbor_slice(node)?;
    assert_eq!(neighbors[0], EMPTY_NEIGHBOR);
    assert_eq!(neighbors[1], EMPTY_NEIGHBOR);
    assert_eq!(level.degree(node)?, 0);

    let zero = NodeId::new(0)?;
    level.set_neighbor(node, 0, Some(zero))?;
    assert_eq!(level.neighbor(node, 0)?, Some(zero));
    assert_eq!(level.degree(node)?, 1);

    level.set_neighbor(node, 0, None)?;
    assert_eq!(level.neighbor(node, 0)?, None);
    assert_eq!(level.neighbor(node, 1)?, None);
    assert_eq!(level.degree(node)?, 0);

    Ok(())
}

#[test]
fn levelgraph_level_size_invariants_hold_after_growth() -> TestResult {
    let mut level = LevelGraph::empty(0, 4)?;
    for _ in 0..3 {
        level.add_node()?;
    }

    assert_eq!(level.node_count(), 3);

    for row in 0..level.node_count() {
        let node = NodeId::try_from_usize(row)?;
        let row_slice = level.neighbor_slice(node)?;
        assert_eq!(row_slice.len(), 4);
        assert!(row_slice.iter().all(|raw| *raw == EMPTY_NEIGHBOR));
    }

    Ok(())
}

#[test]
fn flatgraph_add_node_populates_all_levels() -> TestResult {
    let mut graph = FlatGraph::new(3, 4)?;

    let first = graph.add_node()?;
    let second = graph.add_node()?;

    assert_eq!(graph.level_count(), 3);
    assert_eq!(first.as_u32(), 0);
    assert_eq!(second.as_u32(), 1);

    let level0 = graph.level(0)?;
    assert_eq!(level0.node_count(), 2);
    let level1 = graph.level(1)?;
    assert_eq!(level1.node_count(), 2);
    let level2 = graph.level(2)?;
    assert_eq!(level2.node_count(), 2);

    graph.set_enterpoint(second)?;
    assert_eq!(graph.enterpoint(), Some(second));

    Ok(())
}
