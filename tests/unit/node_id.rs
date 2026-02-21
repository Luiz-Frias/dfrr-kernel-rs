use semantic_code_dfrr_hnsw::{NodeId, NodeIdError};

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
        Err(NodeIdError::OutOfRange { raw, max, sentinel })
            if raw == NodeId::SENTINEL_RAW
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
        Err(NodeIdError::OutOfRange { raw, max, sentinel })
            if raw == NodeId::SENTINEL_RAW
                && max == NodeId::MAX_RAW
                && sentinel == NodeId::SENTINEL_RAW
    ));
}
