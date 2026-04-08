use semantic_code_dfrr_hnsw::{DfrrConfig, DfrrConfigError};

#[test]
fn defaults_are_valid_and_stable() {
    let config = DfrrConfig::default();
    assert!(config.validate().is_ok());
    assert_eq!(config.max_neighbors, 32);
    assert_eq!(config.ef_construction, 200);
    assert_eq!(config.ef_search, 50);
    assert_eq!(config.max_levels, 16);
}

#[test]
fn reject_zero_config_values() {
    let max_neighbors_zero = DfrrConfig {
        max_neighbors: 0,
        ef_construction: 200,
        ef_search: 50,
        max_levels: 16,
    };
    assert!(matches!(
        max_neighbors_zero.validate(),
        Err(DfrrConfigError::BelowMinimum {
            field,
            min: 1,
            found: 0,
        }) if field == "max_neighbors"
    ));

    let ef_construction_zero = DfrrConfig {
        max_neighbors: 4,
        ef_construction: 0,
        ef_search: 50,
        max_levels: 16,
    };
    assert!(matches!(
        ef_construction_zero.validate(),
        Err(DfrrConfigError::BelowMinimum {
            field,
            min: 1,
            found: 0,
        }) if field == "ef_construction"
    ));

    let ef_search_zero = DfrrConfig {
        max_neighbors: 4,
        ef_construction: 16,
        ef_search: 0,
        max_levels: 16,
    };
    assert!(matches!(
        ef_search_zero.validate(),
        Err(DfrrConfigError::BelowMinimum {
            field,
            min: 1,
            found: 0,
        }) if field == "ef_search"
    ));

    let max_levels_zero = DfrrConfig {
        max_neighbors: 4,
        ef_construction: 16,
        ef_search: 4,
        max_levels: 0,
    };
    assert!(matches!(
        max_levels_zero.validate(),
        Err(DfrrConfigError::BelowMinimum {
            field,
            min: 1,
            found: 0,
        }) if field == "max_levels"
    ));
}

#[test]
fn reject_ef_construction_below_max_neighbors() {
    let config = DfrrConfig {
        max_neighbors: 32,
        ef_construction: 16,
        ef_search: 16,
        max_levels: 4,
    };
    assert!(matches!(
        config.validate(),
        Err(DfrrConfigError::EfConstructionTooSmall {
            max_neighbors: 32,
            ef_construction: 16
        })
    ));
}
