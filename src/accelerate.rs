//! Safe wrappers over Accelerate BLAS primitives with scalar fallbacks.
//!
//! On macOS, distance computations use `cblas_sdot` for dot products.
//! On other platforms, equivalent scalar Rust loops are used.
#![cfg_attr(
    all(target_os = "macos", feature = "accelerate", not(miri)),
    expect(
        unsafe_code,
        reason = "Accelerate framework BLAS bindings require FFI calls with validated inputs"
    )
)]

#[cfg(all(target_os = "macos", feature = "accelerate", not(miri)))]
use libc::c_int;

#[cfg(all(target_os = "macos", feature = "accelerate", not(miri)))]
#[link(name = "Accelerate", kind = "framework")]
unsafe extern "C" {
    fn cblas_sdot(n: c_int, x: *const f32, inc_x: c_int, y: *const f32, inc_y: c_int) -> f32;
}

/// Concrete distance backend selected for this build.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DistanceBackend {
    /// Scalar Rust fallback.
    #[cfg_attr(
        all(target_os = "macos", feature = "accelerate", not(miri)),
        expect(
            dead_code,
            reason = "scalar backend is only selected on non-Accelerate builds"
        )
    )]
    Scalar,
    /// Apple Accelerate-backed BLAS path.
    #[cfg_attr(
        not(all(target_os = "macos", feature = "accelerate", not(miri))),
        expect(
            dead_code,
            reason = "Accelerate backend is only selected on macOS builds with the feature enabled"
        )
    )]
    Accelerate,
}

/// Resolve the active distance backend for the current build target/features.
#[must_use]
pub const fn active_distance_backend() -> DistanceBackend {
    #[cfg(all(target_os = "macos", feature = "accelerate", not(miri)))]
    {
        DistanceBackend::Accelerate
    }
    #[cfg(not(all(target_os = "macos", feature = "accelerate", not(miri))))]
    {
        DistanceBackend::Scalar
    }
}

/// Compute the dot product of two contiguous `f32` slices.
///
/// Uses `cblas_sdot` on macOS when the `accelerate` feature is enabled (default),
/// scalar fallback otherwise. Disable with `--no-default-features` for A/B benchmarking.
#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len(), "dot_f32: length mismatch");
    let len = a.len().min(b.len());
    if len == 0 {
        return 0.0;
    }

    #[cfg(all(target_os = "macos", feature = "accelerate", not(miri)))]
    {
        if let Ok(n) = c_int::try_from(len) {
            // SAFETY:
            // - Both slices are valid, contiguous f32 data.
            // - `n` fits in c_int, stride=1, both pointers are in-bounds for `n` elements.
            // - Pointers originate from valid Rust slices and remain alive for this call.
            return unsafe { cblas_sdot(n, a.as_ptr(), 1, b.as_ptr(), 1) };
        }
    }

    dot_f32_scalar(a, b, len)
}

/// Compute the sum of squares of a contiguous `f32` slice.
///
/// Equivalent to `dot_f32(a, a)`.
#[inline]
pub fn sum_squares_f32(a: &[f32]) -> f32 {
    dot_f32(a, a)
}

/// Compute cosine distance between two same-dimension `f32` vectors.
///
/// Returns `1.0` when the inputs are length-mismatched or either norm is zero/non-finite.
#[inline]
pub fn cosine_distance_between_f32(left: &[f32], right: &[f32]) -> f32 {
    if left.len() != right.len() {
        return 1.0;
    }
    let left_norm_sq = sum_squares_f32(left);
    cosine_distance_with_norms_f32(left, left_norm_sq, right, sum_squares_f32(right))
}

/// Compute cosine distance between a query and a vector with the query norm precomputed.
#[inline]
pub fn cosine_distance_with_query_norm_f32(
    query: &[f32],
    query_norm_sq: f32,
    vector: &[f32],
) -> f32 {
    cosine_distance_with_norms_f32(query, query_norm_sq, vector, sum_squares_f32(vector))
}

/// Compute cosine distance between a query and a vector with the query norm precomputed in `f64`.
#[inline]
pub fn cosine_distance_with_query_norm_f64(
    query: &[f32],
    query_norm_sq: f64,
    vector: &[f32],
) -> f64 {
    if query.len() != vector.len() {
        return 1.0;
    }

    let dot = f64::from(dot_f32(query, vector));
    let vector_norm_sq = f64::from(sum_squares_f32(vector));
    if vector_norm_sq <= 0.0 {
        return 1.0;
    }

    let denom = (query_norm_sq * vector_norm_sq).sqrt();
    if denom <= 0.0 || !denom.is_finite() {
        return 1.0;
    }

    let cosine = (dot / denom).clamp(-1.0, 1.0);
    1.0 - cosine
}

/// Compute cosine distance with both norms already known.
#[inline]
pub fn cosine_distance_with_norms_f32(
    left: &[f32],
    left_norm_sq: f32,
    right: &[f32],
    right_norm_sq: f32,
) -> f32 {
    if left.len() != right.len() || left_norm_sq <= 0.0 || right_norm_sq <= 0.0 {
        return 1.0;
    }

    let dot = dot_f32(left, right);
    let denom = (left_norm_sq * right_norm_sq).sqrt();
    if denom <= 0.0 || !denom.is_finite() {
        return 1.0;
    }

    let cosine = (dot / denom).clamp(-1.0, 1.0);
    1.0 - cosine
}

#[inline]
fn dot_f32_scalar(a: &[f32], b: &[f32], len: usize) -> f32 {
    let mut acc = 0.0_f32;
    for i in 0..len {
        if let (Some(&av), Some(&bv)) = (a.get(i), b.get(i)) {
            acc = av.mul_add(bv, acc);
        }
    }
    acc
}

#[cfg(test)]
mod tests {
    use super::{
        DistanceBackend, active_distance_backend, cosine_distance_between_f32,
        cosine_distance_with_norms_f32, cosine_distance_with_query_norm_f32,
        cosine_distance_with_query_norm_f64, dot_f32, sum_squares_f32,
    };

    #[test]
    fn dot_f32_basic() {
        let a = vec![1.0, 2.0, 3.0];
        let b = vec![4.0, 5.0, 6.0];
        let result = dot_f32(&a, &b);
        assert!((result - 32.0).abs() < 1e-5);
    }

    #[test]
    fn dot_f32_empty() {
        assert_eq!(dot_f32(&[], &[]), 0.0);
    }

    #[test]
    fn sum_squares_basic() {
        let a = vec![3.0, 4.0];
        assert!((sum_squares_f32(&a) - 25.0).abs() < 1e-6);
    }

    #[test]
    fn dot_f32_dim384_matches_scalar() {
        let a: Vec<f32> = (0..384).map(|i| (i as f32) * 0.01).collect();
        let b: Vec<f32> = (0..384).map(|i| (383 - i) as f32 * 0.01).collect();
        let scalar: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
        let accel = dot_f32(&a, &b);
        assert!(
            (accel - scalar).abs() < 0.01,
            "scalar={scalar}, accel={accel}"
        );
    }

    #[test]
    fn cosine_distance_helpers_match_for_precomputed_and_runtime_norms() {
        let left = vec![0.6_f32, 0.8_f32, 0.0_f32];
        let right = vec![0.8_f32, 0.6_f32, 0.0_f32];
        let left_norm_sq = sum_squares_f32(&left);
        let right_norm_sq = sum_squares_f32(&right);

        let pairwise = cosine_distance_between_f32(&left, &right);
        let query_precomputed = cosine_distance_with_query_norm_f32(&left, left_norm_sq, &right);
        let fully_precomputed =
            cosine_distance_with_norms_f32(&left, left_norm_sq, &right, right_norm_sq);

        assert!((pairwise - query_precomputed).abs() < 1e-6);
        assert!((pairwise - fully_precomputed).abs() < 1e-6);
    }

    #[test]
    fn active_distance_backend_matches_build_configuration() {
        #[cfg(all(target_os = "macos", feature = "accelerate", not(miri)))]
        assert_eq!(active_distance_backend(), DistanceBackend::Accelerate);

        #[cfg(not(all(target_os = "macos", feature = "accelerate", not(miri))))]
        assert_eq!(active_distance_backend(), DistanceBackend::Scalar);
    }

    #[test]
    fn cosine_distance_query_norm_f64_matches_f32_helper() {
        let left = vec![0.6_f32, 0.8_f32, 0.0_f32];
        let right = vec![0.8_f32, 0.6_f32, 0.0_f32];
        let left_norm_sq_f32 = sum_squares_f32(&left);
        let left_norm_sq_f64 = f64::from(left_norm_sq_f32);

        let f32_distance = cosine_distance_with_query_norm_f32(&left, left_norm_sq_f32, &right);
        let f64_distance = cosine_distance_with_query_norm_f64(&left, left_norm_sq_f64, &right);

        assert!((f64::from(f32_distance) - f64_distance).abs() < 1e-6);
    }
}
