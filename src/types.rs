//! Core DFRR types.

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Result type for `NodeId` operations.
pub type NodeIdResult<T> = Result<T, NodeIdError>;

/// Stable graph node identifier.
///
/// `u32::MAX` is reserved as a sentinel value for empty-neighbor slots.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct NodeId(u32);

impl NodeId {
    /// Highest valid node id value.
    pub const MAX_RAW: u32 = u32::MAX - 1;

    /// Reserved sentinel value.
    pub const SENTINEL_RAW: u32 = u32::MAX;

    /// Build a node id from a raw `u32`.
    pub const fn new(raw: u32) -> NodeIdResult<Self> {
        if raw > Self::MAX_RAW {
            return Err(NodeIdError::OutOfRange {
                raw,
                max: Self::MAX_RAW,
                sentinel: Self::SENTINEL_RAW,
            });
        }
        Ok(Self(raw))
    }

    /// Build a node id from a `usize`, validating conversion and bounds.
    pub fn try_from_usize(value: usize) -> NodeIdResult<Self> {
        let raw = u32::try_from(value).map_err(|_| NodeIdError::UsizeOverflow {
            value,
            max: Self::MAX_RAW,
        })?;
        Self::new(raw)
    }

    /// Convert this id into `usize`, validating platform bounds.
    pub fn try_to_usize(self) -> NodeIdResult<usize> {
        usize::try_from(self.0).map_err(|_| NodeIdError::U32ToUsizeOverflow { raw: self.0 })
    }

    /// Return the raw `u32` representation.
    #[must_use]
    pub const fn as_u32(self) -> u32 {
        self.0
    }
}

impl TryFrom<u32> for NodeId {
    type Error = NodeIdError;

    fn try_from(value: u32) -> Result<Self, Self::Error> {
        Self::new(value)
    }
}

impl TryFrom<usize> for NodeId {
    type Error = NodeIdError;

    fn try_from(value: usize) -> Result<Self, Self::Error> {
        Self::try_from_usize(value)
    }
}

impl From<NodeId> for u32 {
    fn from(value: NodeId) -> Self {
        value.0
    }
}

/// Typed node id conversion and bounds errors.
#[derive(Debug, Clone, Error, PartialEq, Eq)]
pub enum NodeIdError {
    /// Raw value is outside accepted range.
    #[error(
        "node id {raw} is out of range: max valid id is {max}, reserved sentinel is {sentinel}"
    )]
    OutOfRange {
        /// Raw value received.
        raw: u32,
        /// Maximum valid value.
        max: u32,
        /// Reserved sentinel value.
        sentinel: u32,
    },
    /// `usize` value cannot be represented as `u32`.
    #[error("node id value {value} does not fit in u32 (max supported id is {max})")]
    UsizeOverflow {
        /// Raw usize value received.
        value: usize,
        /// Maximum valid `NodeId` value.
        max: u32,
    },
    /// `u32` value cannot be represented as `usize` on this platform.
    #[error("node id value {raw} does not fit in usize on this platform")]
    U32ToUsizeOverflow {
        /// Raw u32 value.
        raw: u32,
    },
}

#[cfg(test)]
mod tests {
    use super::{NodeId, NodeIdError};

    #[test]
    fn node_id_accepts_max_valid_value() {
        let node_id = NodeId::new(NodeId::MAX_RAW);
        assert!(node_id.is_ok());
        assert_eq!(node_id.map(NodeId::as_u32), Ok(NodeId::MAX_RAW));
    }

    #[test]
    fn node_id_rejects_reserved_sentinel() {
        let error = NodeId::new(NodeId::SENTINEL_RAW);
        assert!(matches!(
            error,
            Err(NodeIdError::OutOfRange {
                raw,
                max,
                sentinel
            }) if raw == NodeId::SENTINEL_RAW
                && max == NodeId::MAX_RAW
                && sentinel == NodeId::SENTINEL_RAW
        ));
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn node_id_rejects_usize_overflow() {
        let error = NodeId::try_from_usize(usize::MAX);
        assert!(matches!(
            error,
            Err(NodeIdError::UsizeOverflow { value, .. }) if value == usize::MAX
        ));
    }

    #[test]
    fn node_id_is_bounded_by_max_raw() {
        let max = NodeId::MAX_RAW;
        let max_id = NodeId::new(max);
        let sentinel = NodeId::new(NodeId::SENTINEL_RAW);

        assert!(max_id.is_ok());
        assert_eq!(max_id.map(NodeId::as_u32), Ok(max));
        assert!(matches!(
            sentinel,
            Err(NodeIdError::OutOfRange {
                raw,
                max,
                sentinel
            }) if raw == NodeId::SENTINEL_RAW
                && max == NodeId::MAX_RAW
                && sentinel == NodeId::SENTINEL_RAW
        ));
    }
}
