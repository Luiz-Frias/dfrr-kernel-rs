//! Shared cosine-distance math for DFRR modules.

/// Compute cosine distance from a query/vector pair.
///
/// Returns `1.0` when either vector has zero or non-finite norm.
pub(super) fn cosine_distance_from_components(
    query: &[f32],
    query_norm_sq: f32,
    vector: &[f32],
) -> f32 {
    let mut dot = 0.0_f32;
    let mut vec_norm_sq = 0.0_f32;
    for (q_val, v_val) in query.iter().zip(vector.iter()) {
        dot += q_val * v_val;
        vec_norm_sq += v_val * v_val;
    }

    if vec_norm_sq <= 0.0 {
        return 1.0;
    }

    let denom = (query_norm_sq * vec_norm_sq).sqrt();
    if denom <= 0.0 || !denom.is_finite() {
        return 1.0;
    }

    let cosine = (dot / denom).clamp(-1.0, 1.0);
    1.0 - cosine
}
