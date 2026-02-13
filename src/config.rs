//! DFRR configuration types.

use crate::errors::DfrrConfigError;
use serde::{Deserialize, Serialize};

const DEFAULT_MAX_NEIGHBORS: u32 = 16;
const DEFAULT_EF_CONSTRUCTION: u32 = 200;
const DEFAULT_EF_SEARCH: u32 = 50;
const DEFAULT_MAX_LEVELS: u8 = 16;

/// Tunables for DFRR/HNSW graph build and search.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DfrrConfig {
    /// Maximum number of neighbors retained per node.
    pub max_neighbors: u32,
    /// Beam width used during insertion/build.
    pub ef_construction: u32,
    /// Beam width used during query search.
    pub ef_search: u32,
    /// Maximum layer count in the hierarchy.
    pub max_levels: u8,
}

impl DfrrConfig {
    /// Validate this configuration.
    pub fn validate(self) -> Result<(), DfrrConfigError> {
        if self.max_neighbors == 0 {
            return Err(DfrrConfigError::BelowMinimum {
                field: "max_neighbors",
                min: 1,
                found: u64::from(self.max_neighbors),
            });
        }
        if self.ef_construction == 0 {
            return Err(DfrrConfigError::BelowMinimum {
                field: "ef_construction",
                min: 1,
                found: u64::from(self.ef_construction),
            });
        }
        if self.ef_search == 0 {
            return Err(DfrrConfigError::BelowMinimum {
                field: "ef_search",
                min: 1,
                found: u64::from(self.ef_search),
            });
        }
        if self.max_levels == 0 {
            return Err(DfrrConfigError::BelowMinimum {
                field: "max_levels",
                min: 1,
                found: u64::from(self.max_levels),
            });
        }
        if self.ef_construction < self.max_neighbors {
            return Err(DfrrConfigError::EfConstructionTooSmall {
                max_neighbors: self.max_neighbors,
                ef_construction: self.ef_construction,
            });
        }
        Ok(())
    }
}

impl Default for DfrrConfig {
    fn default() -> Self {
        Self {
            max_neighbors: DEFAULT_MAX_NEIGHBORS,
            ef_construction: DEFAULT_EF_CONSTRUCTION,
            ef_search: DEFAULT_EF_SEARCH,
            max_levels: DEFAULT_MAX_LEVELS,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{DfrrConfig, DfrrConfigError};

    #[test]
    fn defaults_are_valid_and_stable() {
        let config = DfrrConfig::default();
        assert!(config.validate().is_ok());
        assert_eq!(config.max_neighbors, 16);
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
}
