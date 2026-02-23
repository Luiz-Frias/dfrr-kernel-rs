//! Flat graph primitives for experimental DFRR milestones.

use crate::errors::GraphError;
use crate::types::NodeId;
use serde::{Deserialize, Serialize};

/// Empty slot marker for unset neighbors.
pub const EMPTY_NEIGHBOR: u32 = NodeId::SENTINEL_RAW;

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
    /// Create an empty level graph with no nodes.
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

    /// Return the number of nodes currently represented by this layer.
    pub fn node_count(&self) -> usize {
        let max_neighbors = self.max_neighbors_usize().unwrap_or_default();
        if max_neighbors == 0 {
            return 0;
        }
        self.adjacency.len() / max_neighbors
    }

    /// Return the maximum neighbor slots available per node.
    pub const fn max_neighbors(&self) -> u32 {
        self.max_neighbors
    }

    /// Return a zero-copy neighbor row for the given node.
    pub fn neighbor_slice(&self, node: NodeId) -> Result<&[u32], GraphError> {
        let range = self.neighbor_row_range(node)?;
        let node_count = self.node_count_u32()?;
        self.adjacency
            .get(range)
            .ok_or(GraphError::InvalidNodeIndex {
                node: node.as_u32(),
                node_count,
            })
    }

    /// Return a mutable zero-copy neighbor row for the given node.
    pub fn neighbor_slice_mut(&mut self, node: NodeId) -> Result<&mut [u32], GraphError> {
        let range = self.neighbor_row_range(node)?;
        let node_count = self.node_count_u32()?;
        self.adjacency
            .get_mut(range)
            .ok_or(GraphError::InvalidNodeIndex {
                node: node.as_u32(),
                node_count,
            })
    }

    /// Set a neighbor slot for a node using typed IDs.
    ///
    /// `neighbor = None` clears the slot to `EMPTY_NEIGHBOR`.
    pub fn set_neighbor(
        &mut self,
        node: NodeId,
        slot: u32,
        neighbor: Option<NodeId>,
    ) -> Result<(), GraphError> {
        let slot_index = self.validate_slot_index(slot)?;
        let raw_sentinel = self.max_neighbors;
        let neighbors = self.neighbor_slice_mut(node)?;
        let value = neighbors
            .get_mut(slot_index)
            .ok_or(GraphError::InvalidSlotIndex {
                slot,
                max_neighbors: raw_sentinel,
            })?;
        *value = neighbor.map_or(EMPTY_NEIGHBOR, NodeId::as_u32);
        Ok(())
    }

    /// Read a single neighbor slot.
    pub fn neighbor(&self, node: NodeId, slot: u32) -> Result<Option<NodeId>, GraphError> {
        let slot_index = self.validate_slot_index(slot)?;
        let raw = self.neighbor_slice(node)?.get(slot_index).copied().ok_or(
            GraphError::InvalidSlotIndex {
                slot,
                max_neighbors: self.max_neighbors,
            },
        )?;

        if raw == EMPTY_NEIGHBOR {
            return Ok(None);
        }

        NodeId::new(raw).map(Some).map_err(GraphError::from)
    }

    /// Count active (non-empty) neighbors for a node.
    pub fn degree(&self, node: NodeId) -> Result<usize, GraphError> {
        let slice = self.neighbor_slice(node)?;
        let mut count = 0usize;
        for raw in slice {
            if *raw != EMPTY_NEIGHBOR {
                count += 1;
            }
        }
        Ok(count)
    }

    /// Read all active neighbors for this node.
    pub fn active_neighbors(&self, node: NodeId) -> Result<Vec<NodeId>, GraphError> {
        let slice = self.neighbor_slice(node)?;
        let mut active = Vec::new();
        for raw in slice {
            if *raw == EMPTY_NEIGHBOR {
                continue;
            }

            active.push(NodeId::new(*raw)?);
        }

        Ok(active)
    }

    /// Read active neighbors into a pre-allocated buffer (avoids allocation in hot loops).
    ///
    /// Clears `buf` before filling. Returns the number of neighbors written.
    pub fn active_neighbors_into(
        &self,
        node: NodeId,
        buf: &mut Vec<NodeId>,
    ) -> Result<usize, GraphError> {
        buf.clear();
        let slice = self.neighbor_slice(node)?;
        for raw in slice {
            if *raw != EMPTY_NEIGHBOR {
                buf.push(NodeId::new(*raw)?);
            }
        }
        Ok(buf.len())
    }

    /// Replace all active entries for a node, filling remaining slots with `EMPTY_NEIGHBOR`.
    pub fn set_neighbors(&mut self, node: NodeId, neighbors: &[NodeId]) -> Result<(), GraphError> {
        let max_neighbors = self.max_neighbors();
        if neighbors.len()
            > usize::try_from(max_neighbors).map_err(|_| GraphError::U32ToUsizeOverflow {
                value: max_neighbors,
            })?
        {
            return Err(GraphError::NeighborSetOverflow {
                requested: neighbors.len(),
                max_neighbors,
            });
        }

        let row = self.neighbor_slice_mut(node)?;
        row.fill(EMPTY_NEIGHBOR);
        for (slot, neighbor) in neighbors.iter().copied().enumerate() {
            if let Some(slot_value) = row.get_mut(slot) {
                *slot_value = neighbor.as_u32();
            }
        }

        Ok(())
    }

    /// Append one new node with all slots initialized to `EMPTY_NEIGHBOR`.
    pub fn add_node(&mut self) -> Result<NodeId, GraphError> {
        let node_id = NodeId::try_from_usize(self.node_count())?;
        let neighbors_per_node = self.max_neighbors_usize()?;
        self.adjacency
            .extend(std::iter::repeat_n(EMPTY_NEIGHBOR, neighbors_per_node));
        Ok(node_id)
    }

    fn max_neighbors_usize(&self) -> Result<usize, GraphError> {
        self.max_neighbors
            .try_into()
            .map_err(|_| GraphError::U32ToUsizeOverflow {
                value: self.max_neighbors,
            })
    }

    pub(crate) fn node_count_u32(&self) -> Result<u32, GraphError> {
        self.node_count()
            .try_into()
            .map_err(|_| GraphError::NodeCountConversionOverflow {
                value: self.node_count(),
            })
    }

    fn max_slots_per_layer(&self) -> Result<usize, GraphError> {
        self.max_neighbors_usize()
    }

    fn neighbor_row_range(&self, node: NodeId) -> Result<std::ops::Range<usize>, GraphError> {
        let node_index = self.validate_node(node)?;
        let max_slots = self.max_slots_per_layer()?;

        let range_start =
            node_index
                .checked_mul(max_slots)
                .ok_or(GraphError::IndexArithmeticOverflow {
                    node: node.as_u32(),
                    slot: max_slots,
                    max_neighbors: self.max_neighbors,
                })?;
        let range_end =
            range_start
                .checked_add(max_slots)
                .ok_or(GraphError::IndexArithmeticOverflow {
                    node: node.as_u32(),
                    slot: max_slots,
                    max_neighbors: self.max_neighbors,
                })?;

        Ok(range_start..range_end)
    }

    fn validate_node(&self, node: NodeId) -> Result<usize, GraphError> {
        let node_index = node.try_to_usize()?;
        if node_index >= self.node_count() {
            return Err(GraphError::InvalidNodeIndex {
                node: node.as_u32(),
                node_count: self.node_count_u32()?,
            });
        }

        Ok(node_index)
    }

    fn validate_slot_index(&self, slot: u32) -> Result<usize, GraphError> {
        if slot >= self.max_neighbors {
            return Err(GraphError::InvalidSlotIndex {
                slot,
                max_neighbors: self.max_neighbors,
            });
        }

        slot.try_into()
            .map_err(|_| GraphError::U32SlotToUsizeOverflow { value: slot })
    }
}

/// Flat multi-level graph where each level uses contiguous `Vec<u32>` storage.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FlatGraph {
    /// All layers in top-down order.
    pub levels: Vec<LevelGraph>,
    /// Optional current global enterpoint.
    pub enterpoint: Option<NodeId>,
    /// Highest level that actually contains at least one node with neighbors.
    /// `None` for backward compatibility with graphs built before this field was added.
    #[serde(default)]
    pub max_populated_level: Option<u8>,
    /// Per-level best entrypoints captured during build.
    /// `None` for backward compatibility with graphs built before this field was added.
    #[serde(default)]
    pub level_entrypoints: Option<Vec<Option<NodeId>>>,
}

impl FlatGraph {
    /// Create an empty multi-level flat graph.
    pub fn new(level_count: u8, max_neighbors: u32) -> Result<Self, GraphError> {
        if level_count == 0 {
            return Err(GraphError::InvalidConfig(
                crate::errors::DfrrConfigError::BelowMinimum {
                    field: "level_count",
                    min: 1,
                    found: 0,
                },
            ));
        }

        let mut levels = Vec::with_capacity(usize::from(level_count));
        for level in 0..level_count {
            levels.push(LevelGraph::empty(level, max_neighbors)?);
        }

        Ok(Self {
            levels,
            enterpoint: None,
            max_populated_level: None,
            level_entrypoints: None,
        })
    }

    /// Return number of configured levels.
    pub const fn level_count(&self) -> usize {
        self.levels.len()
    }

    /// Return current enterpoint.
    #[must_use]
    pub const fn enterpoint(&self) -> Option<NodeId> {
        self.enterpoint
    }

    /// Borrow a level by index.
    pub fn level(&self, level: u8) -> Result<&LevelGraph, GraphError> {
        let index = self.validate_level(level)?;
        self.levels
            .get(index)
            .ok_or_else(|| GraphError::InvalidLevel {
                level,
                max_level: self.max_level(),
            })
    }

    /// Mutably borrow a level by index.
    pub fn level_mut(&mut self, level: u8) -> Result<&mut LevelGraph, GraphError> {
        let index = self.validate_level(level)?;
        let max_level = self.max_level();
        self.levels
            .get_mut(index)
            .ok_or(GraphError::InvalidLevel { level, max_level })
    }

    /// Append one node to every level and return its global node id.
    pub fn add_node(&mut self) -> Result<NodeId, GraphError> {
        let mut inserted = None;

        for level in &mut self.levels {
            let node = level.add_node()?;
            if let Some(existing) = inserted {
                debug_assert_eq!(node, existing);
            }
            inserted = Some(node);
        }

        let node = inserted.ok_or(GraphError::NoLevelsConfigured)?;
        if self.enterpoint.is_none() {
            self.enterpoint = Some(node);
        }

        Ok(node)
    }

    /// Set the graph enterpoint after validation.
    pub fn set_enterpoint(&mut self, enterpoint: NodeId) -> Result<(), GraphError> {
        let level = self.levels.first().ok_or(GraphError::NoLevelsConfigured)?;
        if enterpoint.try_to_usize()? >= level.node_count() {
            return Err(GraphError::InvalidNodeIndex {
                node: enterpoint.as_u32(),
                node_count: level.node_count_u32()?,
            });
        }

        self.enterpoint = Some(enterpoint);
        Ok(())
    }

    /// Set the max populated level after build.
    pub const fn set_max_populated_level(&mut self, level: u8) {
        self.max_populated_level = Some(level);
    }

    /// Set per-level entrypoints after build.
    pub fn set_level_entrypoints(&mut self, entrypoints: Vec<Option<NodeId>>) {
        self.level_entrypoints = Some(entrypoints);
    }

    /// Effective number of levels to traverse during search.
    ///
    /// Uses `max_populated_level + 1` if known, otherwise falls back to
    /// `levels.len()` for backward compatibility with older graphs.
    #[must_use]
    pub fn effective_level_count(&self) -> usize {
        self.max_populated_level
            .map_or(self.levels.len(), |l| usize::from(l) + 1)
    }

    /// Return the best entrypoint for a given level.
    ///
    /// If per-level entrypoints were captured during build, returns the
    /// level-specific one. Otherwise falls back to the global enterpoint.
    #[must_use]
    pub fn entrypoint_for_level(&self, level: u8) -> Option<NodeId> {
        if let Some(ref eps) = self.level_entrypoints
            && let Some(ep) = eps.get(usize::from(level)).copied().flatten()
        {
            return Some(ep);
        }
        self.enterpoint
    }

    fn max_level(&self) -> u8 {
        u8::try_from(self.levels.len().saturating_sub(1)).unwrap_or(u8::MAX)
    }

    fn validate_level(&self, level: u8) -> Result<usize, GraphError> {
        if self.levels.is_empty() {
            return Err(GraphError::NoLevelsConfigured);
        }

        let max_level = self.max_level();
        if level > max_level {
            return Err(GraphError::InvalidLevel { level, max_level });
        }

        Ok(usize::from(level))
    }
}
