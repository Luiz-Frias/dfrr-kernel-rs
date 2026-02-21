use semantic_code_dfrr_hnsw::{BuildError, IndexStateError, SearchError};
use semantic_code_shared::{ErrorClass, ErrorCode, ErrorEnvelope, ErrorKind};

#[test]
fn search_dimension_mismatch_error_envelope_contains_code_and_metadata() {
    let envelope: ErrorEnvelope = SearchError::DimensionMismatch {
        expected: 3,
        found: 2,
    }
    .into();

    assert_eq!(
        envelope.code,
        ErrorCode::new("dfrr", "search_dimension_mismatch")
    );
    assert_eq!(envelope.kind, ErrorKind::Expected);
    assert_eq!(envelope.class, ErrorClass::NonRetriable);
    assert_eq!(
        envelope.metadata.get("expected").map(String::as_str),
        Some("3")
    );
    assert_eq!(
        envelope.metadata.get("found").map(String::as_str),
        Some("2")
    );
}

#[test]
fn index_state_query_during_transition_error_envelope_is_retriable() {
    let envelope: ErrorEnvelope = IndexStateError::QueryDuringTransition.into();

    assert_eq!(
        envelope.code,
        ErrorCode::new("dfrr", "index_state_query_during_transition")
    );
    assert_eq!(envelope.class, ErrorClass::Retriable);
    assert_eq!(
        envelope.metadata.get("action").map(String::as_str),
        Some("retry_after_transition_completes")
    );
}

#[test]
fn build_error_join_failure_bubbles_with_stage_metadata() {
    let envelope: ErrorEnvelope = IndexStateError::BuildError {
        reason: "build task failed".to_string(),
        source: Some(BuildError::BuildTaskJoinFailure {
            message: "panic in build thread".to_string(),
        }),
    }
    .into();

    assert_eq!(
        envelope.code,
        ErrorCode::new("dfrr", "build_task_join_failure")
    );
    assert_eq!(
        envelope.metadata.get("stage").map(String::as_str),
        Some("index_state_build")
    );
    assert_eq!(
        envelope.metadata.get("reason").map(String::as_str),
        Some("build task failed")
    );
}
