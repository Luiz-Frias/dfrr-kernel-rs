//! Flat graph skeleton types for upcoming DFRR milestones.

use crate::errors::GraphError;
use crate::types::NodeId;
use serde::{Deserialize, Serialize};

/// Single graph layer backed by flat adjacency storage.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LevelGraph {
    /// Layer index (0 = base layer).
    pub level: u8,
    /// Maximum neighbors reserved per node in this layer.
    pub max_neighbors: u32,
    /// Flat adjacency buffer (`node_count * max_neighbors` slots).
    pub adjacency: Vec<u32>,
}

impl LevelGraph {
    /// Create an empty level graph.
    pub const fn empty(level: u8, max_neighbors: u32) -> Result<Self, GraphError> {
        if max_neighbors == 0 {
            return Err(GraphError::InvalidConfig(
                crate::errors::DfrrConfigError::BelowMinimum {
                    field: "max_neighbors",
                    min: 1,
                    found: 0,
                },
            ));
        }
        Ok(Self {
            level,
            max_neighbors,
            adjacency: Vec::new(),
        })
    }
}

/// Multi-level graph skeleton with optional enterpoint.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FlatGraph {
    /// All layers in top-down order.
    pub levels: Vec<LevelGraph>,
    /// Optional current global enterpoint.
    pub enterpoint: Option<NodeId>,
}
