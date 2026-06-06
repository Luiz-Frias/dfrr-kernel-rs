//! PQ codebook: seeded k-means training, vector encoding, and ADC.
//!
//! # Algorithm
//!
//! 1. Split D-dimensional vectors into M sub-vectors of D/M dimensions each.
//! 2. Run seeded k-means (k = `n_centroids`) per sub-vector partition.
//! 3. Store centroids as `[M * n_centroids * sub_dim]` flat `f32` array.
//! 4. Encode: for each sub-vector, find nearest centroid → `u8` code.
//! 5. ADC: pre-compute distance table `[M * n_centroids]` per query,
//!    then table-lookup per candidate.

use super::config::PQConfig;
use super::error::PQError;
use crate::vectors::VectorStore;
use rayon::ThreadPoolBuilder;
use rayon::iter::{IntoParallelIterator, ParallelIterator};
use serde::{Deserialize, Serialize};

/// Default k-means iteration limit.
const DEFAULT_KMEANS_MAX_ITERS: usize = 25;

/// Deterministic seed base for k-means initialization.
const KMEANS_SEED_BASE: u64 = 0x5051_434F_4445_424B; // "PQCODEBK"

/// Trained Product Quantization codebook.
///
/// Constructed via [`PQCodebook::train`]. Supports asymmetric distance
/// computation (ADC) for upper-bound estimation in DFRR search.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PQCodebook {
    /// Configuration used for training.
    config: PQConfig,
    /// Full vector dimensionality.
    dimension: usize,
    /// Codebook centroids: `[n_sub][n_centroids][sub_dim]` flattened row-major.
    centroids: Vec<f32>,
}

impl PQCodebook {
    /// Train a PQ codebook from the given vector store.
    ///
    /// Uses seeded k-means per sub-vector partition for deterministic results.
    /// The vector store is accessed via [`VectorStore::dequantize_into`] so
    /// this works with both `Float32Vectors` and `SegmentedFloatVectors`.
    ///
    /// # Errors
    ///
    /// - [`PQError::InvalidConfig`] if config validation fails.
    /// - [`PQError::InsufficientTrainingData`] if fewer vectors than `min_training_vectors`.
    /// - [`PQError::ConfigDimensionMismatch`] if vector dimension doesn't match config.
    /// - [`PQError::TrainingFailed`] if k-means fails for any sub-vector.
    /// - [`PQError::VectorStoreAccess`] if the vector store returns errors.
    pub fn train(vectors: &impl VectorStore, config: PQConfig, seed: u64) -> Result<Self, PQError> {
        let n_vectors = vectors.len();
        let dimension = vectors.dimension();

        config.validate(dimension)?;

        if n_vectors < config.min_training_vectors {
            return Err(PQError::InsufficientTrainingData {
                available: n_vectors,
                required: config.min_training_vectors,
                n_centroids: config.n_centroids,
            });
        }

        // Extract all training vectors into a contiguous buffer.
        //
        // The training buffer can reach ~1.23 GB at N=800K, dim=384 — large
        // enough to push the process into OS swap on 8 GB hosts. Back it with
        // an anonymous temp-file mmap so the kernel page cache (not the Rust
        // heap) manages residency. The backing file is unlinked immediately
        // by `tempfile::tempfile()`; the kernel reclaims pages on drop.
        let training_bytes = n_vectors
            .checked_mul(dimension)
            .and_then(|elems| elems.checked_mul(size_of::<f32>()))
            .ok_or_else(|| PQError::VectorStoreAccess {
                reason: "training buffer size overflow".to_owned(),
            })?;
        let mut training_mmap = crate::mmap::map_tempfile_rw(training_bytes).map_err(|error| {
            PQError::VectorStoreAccess {
                reason: format!("mmap training buffer ({training_bytes} bytes): {error}"),
            }
        })?;
        let training_data: &mut [f32] = bytemuck::try_cast_slice_mut(training_mmap.as_mut_slice())
            .map_err(|error| PQError::VectorStoreAccess {
                reason: format!("training buffer f32 cast: {error}"),
            })?;
        let mut scratch = vec![0.0_f32; dimension];
        for i in 0..n_vectors {
            let node = crate::types::NodeId::try_from_usize(i).map_err(|e| {
                PQError::VectorStoreAccess {
                    reason: format!("node id conversion: {e}"),
                }
            })?;
            vectors.dequantize_into(node, &mut scratch).map_err(|e| {
                PQError::VectorStoreAccess {
                    reason: format!("dequantize node {i}: {e}"),
                }
            })?;
            let dst = training_data
                .get_mut(i * dimension..(i + 1) * dimension)
                .ok_or_else(|| PQError::VectorStoreAccess {
                    reason: format!("training buffer overflow at vector {i}"),
                })?;
            dst.copy_from_slice(&scratch);
        }

        // L2-normalize each training vector so PQ ADC squared-L2 distances
        // preserve cosine distance ordering. For already-normalized vectors
        // (norm ≈ 1.0), this is a no-op division by 1.0.
        for vec_row in training_data.chunks_exact_mut(dimension) {
            let norm_sq: f32 = vec_row.iter().map(|x| x * x).sum();
            if norm_sq > f32::EPSILON {
                let inv_norm = 1.0 / norm_sq.sqrt();
                for x in vec_row.iter_mut() {
                    *x *= inv_norm;
                }
            }
        }

        // Train k-means per sub-vector partition (in parallel via rayon).
        // Reborrow training_data immutably — rayon closures require Send+Sync.
        let training_data: &[f32] = training_data;
        let sub_partitions =
            train_sub_partitions_parallel(training_data, &config, dimension, n_vectors, seed)?;

        // Serialize partition results into the flat codebook layout.
        let centroid_stride = config.n_centroids * config.sub_dim;
        let mut centroids = vec![0.0_f32; config.n_sub * centroid_stride];
        for (sub_idx, sub_centroids) in sub_partitions.into_iter().enumerate() {
            if let Some(dst) = centroids
                .get_mut(sub_idx * centroid_stride..sub_idx * centroid_stride + sub_centroids.len())
            {
                dst.copy_from_slice(&sub_centroids);
            }
        }

        Ok(Self {
            config,
            dimension,
            centroids,
        })
    }

    /// Encode a single vector into PQ codes.
    ///
    /// Returns `n_sub` bytes, one per sub-vector, each indexing the nearest
    /// centroid in that partition.
    ///
    /// # Errors
    ///
    /// Returns [`PQError::CodebookDimensionMismatch`] if `vector.len() != dimension`.
    /// Returns [`PQError::InvalidCodebookLayout`] if centroid storage is truncated.
    pub fn encode(&self, vector: &[f32]) -> Result<Vec<u8>, PQError> {
        let (codes, _) = self.encode_with_residual_norm(vector)?;
        Ok(codes)
    }

    /// Encode a single vector and return the exact PQ reconstruction residual norm.
    ///
    /// The residual norm is computed as the Euclidean norm of the quantization
    /// error between the input vector and the reconstructed PQ centroids.
    ///
    /// # Errors
    ///
    /// Returns [`PQError::CodebookDimensionMismatch`] if `vector.len() != dimension`.
    /// Returns [`PQError::InvalidCodebookLayout`] if centroid storage is truncated.
    pub fn encode_with_residual_norm(&self, vector: &[f32]) -> Result<(Vec<u8>, f32), PQError> {
        if vector.len() != self.dimension {
            return Err(PQError::CodebookDimensionMismatch {
                expected: self.dimension,
                found: vector.len(),
            });
        }

        let sub_dim = self.config.sub_dim;
        let n_centroids = self.config.n_centroids;
        let centroid_stride = n_centroids * sub_dim;
        let expected_centroids = self.config.n_sub * centroid_stride;

        let mut codes = Vec::with_capacity(self.config.n_sub);
        let mut residual_sq = 0.0_f32;
        for (sub_idx, sub_vector) in vector.chunks_exact(sub_dim).enumerate() {
            let centroid_block = self
                .centroids
                .get(sub_idx * centroid_stride..(sub_idx + 1) * centroid_stride)
                .ok_or(PQError::InvalidCodebookLayout {
                    expected: expected_centroids,
                    found: self.centroids.len(),
                })?;

            let mut best_code = 0_u8;
            let mut best_dist = f32::MAX;

            for (c, centroid) in centroid_block.chunks_exact(sub_dim).enumerate() {
                let dist = squared_l2(sub_vector, centroid);
                if dist < best_dist {
                    best_dist = dist;
                    #[expect(
                        clippy::cast_possible_truncation,
                        reason = "n_centroids <= 256, guaranteed to fit in u8"
                    )]
                    {
                        best_code = c as u8;
                    }
                }
            }
            codes.push(best_code);
            residual_sq += best_dist;
        }

        Ok((codes, residual_sq.sqrt()))
    }

    /// Build a per-query asymmetric distance table.
    ///
    /// Returns `n_sub * n_centroids` distances: for each sub-vector `m` and
    /// centroid `c`, the squared L2 distance between `query[m]` and centroid `c`.
    ///
    /// This table is computed **once per query** and reused for all candidates.
    ///
    /// # Errors
    ///
    /// Returns [`PQError::CodebookDimensionMismatch`] if `query.len() != dimension`.
    /// Returns [`PQError::InvalidCodebookLayout`] if centroid storage is truncated.
    pub fn build_distance_table(&self, query: &[f32]) -> Result<Vec<f32>, PQError> {
        let table_size = self.config.n_sub * self.config.n_centroids;
        let mut table = Vec::with_capacity(table_size);
        self.fill_distance_table(query, &mut table)?;
        Ok(table)
    }

    /// Fill a pre-allocated distance table after L2-normalizing the query when
    /// needed.
    ///
    /// This crate-internal helper preserves cosine ordering against codebooks
    /// trained on normalized vectors without allocating a temporary query
    /// buffer.
    ///
    /// # Errors
    ///
    /// Returns [`PQError::CodebookDimensionMismatch`] if `query.len() != dimension`.
    /// Returns [`PQError::InvalidCodebookLayout`] if centroid storage is truncated.
    pub(crate) fn fill_distance_table_normalized_query(
        &self,
        query: &[f32],
        output: &mut Vec<f32>,
    ) -> Result<(), PQError> {
        self.validate_query_dimension(query)?;
        self.fill_distance_table_with_query_scale(query, normalized_query_scale(query), output)
    }

    /// Fill a pre-allocated distance table in-place. Zero allocation.
    ///
    /// `output` must have length `>= n_sub * n_centroids`. Existing contents
    /// are overwritten. This is the hot-path variant of [`build_distance_table`]
    /// — avoids a per-query `Vec` allocation.
    ///
    /// # Errors
    ///
    /// Returns [`PQError::CodebookDimensionMismatch`] if `query.len() != dimension`.
    /// Returns [`PQError::InvalidCodebookLayout`] if centroid storage is truncated.
    pub fn fill_distance_table(&self, query: &[f32], output: &mut Vec<f32>) -> Result<(), PQError> {
        self.validate_query_dimension(query)?;
        self.fill_distance_table_with_query_scale(query, 1.0, output)
    }

    const fn validate_query_dimension(&self, query: &[f32]) -> Result<(), PQError> {
        if query.len() != self.dimension {
            return Err(PQError::CodebookDimensionMismatch {
                expected: self.dimension,
                found: query.len(),
            });
        }
        Ok(())
    }

    fn fill_distance_table_with_query_scale(
        &self,
        query: &[f32],
        query_scale: f32,
        output: &mut Vec<f32>,
    ) -> Result<(), PQError> {
        let sub_dim = self.config.sub_dim;
        let n_centroids = self.config.n_centroids;
        let centroid_stride = n_centroids * sub_dim;
        let expected_centroids = self.config.n_sub * centroid_stride;

        output.clear();
        for (sub_idx, q_sub) in query.chunks_exact(sub_dim).enumerate() {
            let centroid_block = self
                .centroids
                .get(sub_idx * centroid_stride..(sub_idx + 1) * centroid_stride)
                .ok_or(PQError::InvalidCodebookLayout {
                    expected: expected_centroids,
                    found: self.centroids.len(),
                })?;

            for centroid in centroid_block.chunks_exact(sub_dim) {
                output.push(squared_l2_scaled(q_sub, query_scale, centroid));
            }
        }

        Ok(())
    }

    /// Compute asymmetric distance from a pre-built table and a PQ code.
    ///
    /// This is the per-candidate hot-path operation: pure table lookups,
    /// no allocation, no computation beyond addition.
    ///
    /// # Errors
    ///
    /// Returns [`PQError::CodeLengthMismatch`] if `code.len() != n_sub`,
    /// [`PQError::DistanceTableLengthMismatch`] if `table.len() != n_sub * n_centroids`,
    /// or [`PQError::InvalidCodeValue`] if any code byte is `>= n_centroids`.
    pub fn asymmetric_distance(&self, table: &[f32], code: &[u8]) -> Result<f32, PQError> {
        if code.len() != self.config.n_sub {
            return Err(PQError::CodeLengthMismatch {
                expected: self.config.n_sub,
                found: code.len(),
            });
        }

        let n_centroids = self.config.n_centroids;
        let expected_table_len = self.config.n_sub * n_centroids;
        if table.len() != expected_table_len {
            return Err(PQError::DistanceTableLengthMismatch {
                expected: expected_table_len,
                found: table.len(),
            });
        }

        let mut dist = 0.0_f32;
        for (sub_idx, &c) in code.iter().enumerate() {
            let centroid_idx = usize::from(c);
            if centroid_idx >= n_centroids {
                return Err(PQError::InvalidCodeValue {
                    sub_index: sub_idx,
                    code: c,
                    n_centroids,
                });
            }
            let table_idx = sub_idx * n_centroids + centroid_idx;
            let table_dist =
                table
                    .get(table_idx)
                    .copied()
                    .ok_or(PQError::DistanceTableLengthMismatch {
                        expected: expected_table_len,
                        found: table.len(),
                    })?;
            dist += table_dist;
        }
        Ok(dist)
    }

    /// The trained codebook's configuration.
    #[must_use]
    pub const fn config(&self) -> &PQConfig {
        &self.config
    }

    /// Full vector dimensionality this codebook was trained on.
    #[must_use]
    pub const fn dimension(&self) -> usize {
        self.dimension
    }

    /// Number of sub-vector partitions.
    #[must_use]
    pub const fn n_sub(&self) -> usize {
        self.config.n_sub
    }

    /// Centroids per sub-quantizer.
    #[must_use]
    pub const fn n_centroids(&self) -> usize {
        self.config.n_centroids
    }

    /// Construct from pre-built parts (config, dimension, centroids).
    ///
    /// Intended for test fixtures and snapshot restore. No validation is
    /// performed — the caller must ensure `centroids.len() ==
    /// config.n_sub * config.n_centroids * config.sub_dim`.
    #[must_use]
    pub const fn from_parts(config: PQConfig, dimension: usize, centroids: Vec<f32>) -> Self {
        Self {
            config,
            dimension,
            centroids,
        }
    }
}

// ---------------------------------------------------------------------------
// k-means
// ---------------------------------------------------------------------------

/// Train all `n_sub` k-means partitions in parallel.
///
/// Partitions are fully independent (each seeded via
/// `seed ^ KMEANS_SEED_BASE ^ sub_idx`) so rayon's execution order does not
/// affect results — `training_is_deterministic` guards this invariant.
///
/// Thread-pool size is capped at 6 to reserve headroom on the M2 baseline
/// (4 performance + 4 efficiency cores) for tokio runtime, ANE Services,
/// and OS background work. Tune for hosts with different topology.
fn train_sub_partitions_parallel(
    training_data: &[f32],
    config: &PQConfig,
    dimension: usize,
    n_vectors: usize,
    seed: u64,
) -> Result<Vec<Vec<f32>>, PQError> {
    let pool = ThreadPoolBuilder::new()
        .num_threads(6)
        .build()
        .map_err(|error| PQError::TrainingFailed {
            sub_index: 0,
            reason: format!("rayon pool build: {error}"),
        })?;

    pool.install(|| {
        (0..config.n_sub)
            .into_par_iter()
            .map(|sub_idx| -> Result<Vec<f32>, PQError> {
                let sub_offset = sub_idx * config.sub_dim;
                let sub_seed = seed ^ KMEANS_SEED_BASE ^ (sub_idx as u64);

                // Extract sub-vectors for this partition via strided chunks.
                let mut sub_vectors = vec![0.0_f32; n_vectors * config.sub_dim];
                for (vec_row, sub_row) in training_data
                    .chunks_exact(dimension)
                    .zip(sub_vectors.chunks_exact_mut(config.sub_dim))
                {
                    if let Some(src) = vec_row.get(sub_offset..sub_offset + config.sub_dim) {
                        sub_row.copy_from_slice(src);
                    }
                }

                kmeans(
                    &sub_vectors,
                    config.sub_dim,
                    config.n_centroids,
                    DEFAULT_KMEANS_MAX_ITERS,
                    sub_seed,
                )
                .map_err(|reason| PQError::TrainingFailed {
                    sub_index: sub_idx,
                    reason,
                })
            })
            .collect::<Result<Vec<_>, _>>()
    })
}

/// Seeded k-means clustering for a flat `[n_vectors][dim]` data buffer.
///
/// Uses Elkan's bounded-distance algorithm: per-point upper bound and
/// per-(point, centroid) lower bound matrix, with center-pair half-distances
/// driving per-iteration skip decisions. The lower-bound matrix is O(N·K)
/// — for PQ at N=800K, K=256 this is ~800 MB per partition, backed by an
/// anonymous temp-file mmap (`crate::mmap::map_tempfile_rw`) so it does not
/// pressure the Rust heap. All inner distance computations route through
/// `crate::accelerate::squared_l2` (SIMD- or BLAS-dispatched).
///
/// Returns `k * dim` flat centroid values.
#[expect(
    clippy::cast_precision_loss,
    reason = "centroid averaging requires f32 division of usize counts"
)]
fn kmeans(
    data: &[f32],
    dim: usize,
    k: usize,
    max_iters: usize,
    seed: u64,
) -> Result<Vec<f32>, String> {
    let n = data.len() / dim.max(1);
    if n == 0 || dim == 0 || k == 0 {
        return Err("empty input to k-means".to_owned());
    }

    let data_rows: Vec<&[f32]> = data.chunks_exact(dim).collect();
    let mut centroids = kmeans_pp_init(&data_rows, dim, k, n, seed);

    let mut assignments = vec![usize::MAX; n];
    let mut upper = vec![f32::INFINITY; n];
    let mut cc_dist_half = vec![0.0_f32; k * k];
    let mut cc_half_min = vec![0.0_f32; k];
    let mut prev_centroids = vec![0.0_f32; centroids.len()];
    let mut converged = false;

    // Elkan lower-bound matrix: `lower[i * k + c]` = sqrt'd Euclidean lower
    // bound on d(x_i, c_c). Sized O(N·K) — disk-backed mmap to keep the
    // Rust heap light (e.g. 800 MB per partition at N=800K, K=256).
    let lower_bytes = n
        .checked_mul(k)
        .and_then(|elems| elems.checked_mul(size_of::<f32>()))
        .ok_or_else(|| "elkan lower-bound matrix size overflow".to_owned())?;
    let mut lower_mmap = crate::mmap::map_tempfile_rw(lower_bytes)
        .map_err(|error| format!("elkan lower-bound mmap: {error}"))?;
    let lower: &mut [f32] = bytemuck::try_cast_slice_mut(lower_mmap.as_mut_slice())
        .map_err(|error| format!("elkan lower-bound cast: {error}"))?;

    let mut is_first_iter = true;

    for _iter in 0..max_iters {
        let changed = if is_first_iter {
            // Initial full scan: fill lower-bound matrix + assignments + upper bound.
            elkan_full_pass(
                &data_rows,
                &centroids,
                dim,
                k,
                lower,
                &mut upper,
                &mut assignments,
            )
        } else {
            // Bounded reassignment — most points + most centroid pairs skip.
            elkan_cc_dist_half(&centroids, dim, k, &mut cc_dist_half, &mut cc_half_min);
            elkan_reassign(
                &data_rows,
                &centroids,
                dim,
                k,
                &cc_dist_half,
                &cc_half_min,
                &mut assignments,
                &mut upper,
                lower,
            )
        };
        is_first_iter = false;

        if !changed {
            converged = true;
            break;
        }

        // Recompute centroids: accumulate then divide, preserving empty clusters.
        std::mem::swap(&mut prev_centroids, &mut centroids);
        centroids.fill(0.0);
        let mut counts = vec![0_usize; k];

        for (i, vec_row) in data_rows.iter().enumerate() {
            let c = assignments.get(i).copied().unwrap_or(0);
            if let Some(count) = counts.get_mut(c) {
                *count += 1;
            }
            if let Some(c_row) = centroids.get_mut(c * dim..(c + 1) * dim) {
                for (dst, &src) in c_row.iter_mut().zip(vec_row.iter()) {
                    *dst += src;
                }
            }
        }

        for (c, centroid_row) in centroids.chunks_exact_mut(dim).enumerate() {
            let count = counts.get(c).copied().unwrap_or(0);
            if count > 0 {
                let count_f = count as f32;
                for val in centroid_row.iter_mut() {
                    *val /= count_f;
                }
            } else if let Some(previous_row) = prev_centroids.get(c * dim..(c + 1) * dim) {
                centroid_row.copy_from_slice(previous_row);
            }
        }

        // Propagate centroid drift into the upper and lower bounds so the
        // next iteration's skip conditions remain correct.
        elkan_update_bounds(
            &prev_centroids,
            &centroids,
            dim,
            k,
            &assignments,
            &mut upper,
            lower,
        );
    }

    if !converged && !assign_to_nearest_centroids(&data_rows, &centroids, dim, &mut assignments) {
        converged = true;
    }

    if !converged {
        // Non-convergence after max iterations is common with degenerate sub-vector
        // distributions (many near-zero values). The centroids are still valid
        // approximations — return them with a warning rather than failing the
        // entire PQ training pipeline. This matches FAISS/ScaNN behavior.
        tracing::warn!(
            max_iters,
            "k-means did not converge — using best approximation after {max_iters} iterations"
        );
    }

    Ok(centroids)
}

/// Initial full pass: compute `d(x_i, c_c)` for every `(i, c)`, fill the
/// lower-bound matrix, and assign each point to its nearest centroid.
///
/// Returns `true` if any assignment changed (compared to the pre-existing
/// state of `assignments`, which the caller initializes to `usize::MAX`
/// so the first call always reports `changed = true`).
fn elkan_full_pass(
    data_rows: &[&[f32]],
    centroids: &[f32],
    dim: usize,
    k: usize,
    lower: &mut [f32],
    upper: &mut [f32],
    assignments: &mut [usize],
) -> bool {
    let mut changed = false;
    for (i, vec_row) in data_rows.iter().enumerate() {
        let mut best_c = 0_usize;
        let mut best_d = f32::INFINITY;
        for (c, centroid_row) in centroids.chunks_exact(dim).enumerate() {
            let d = crate::accelerate::squared_l2(vec_row, centroid_row).sqrt();
            if let Some(l_ic) = lower.get_mut(i * k + c) {
                *l_ic = d;
            }
            if d < best_d {
                best_d = d;
                best_c = c;
            }
        }
        if let Some(u_i) = upper.get_mut(i) {
            *u_i = best_d;
        }
        if let Some(a_ref) = assignments.get_mut(i)
            && *a_ref != best_c
        {
            *a_ref = best_c;
            changed = true;
        }
    }
    changed
}

/// Fill `cc_dist_half[c1 * k + c2] = d(c_c1, c_c2) / 2` (Euclidean, symmetric)
/// and `cc_half_min[c] = min_{c' != c} d(c_c, c_c') / 2`.
///
/// Both values are HALF the Euclidean distance — Elkan's skip condition
/// `u[i] <= d(a[i], c) / 2` becomes `u[i] <= cc_dist_half[a[i] * k + c]`
/// directly, avoiding a multiplication in the per-point inner loop.
fn elkan_cc_dist_half(
    centroids: &[f32],
    dim: usize,
    k: usize,
    cc_dist_half: &mut [f32],
    cc_half_min: &mut [f32],
) {
    let rows: Vec<&[f32]> = centroids.chunks_exact(dim).collect();
    for c1 in 0..k {
        if let Some(diag) = cc_dist_half.get_mut(c1 * k + c1) {
            *diag = 0.0;
        }
        for c2 in (c1 + 1)..k {
            let d_half = match (rows.get(c1), rows.get(c2)) {
                (Some(r1), Some(r2)) => crate::accelerate::squared_l2(r1, r2).sqrt() * 0.5,
                _ => 0.0,
            };
            if let Some(entry) = cc_dist_half.get_mut(c1 * k + c2) {
                *entry = d_half;
            }
            if let Some(entry) = cc_dist_half.get_mut(c2 * k + c1) {
                *entry = d_half;
            }
        }
    }
    for c in 0..k {
        let mut min_half = f32::INFINITY;
        for c_other in 0..k {
            if c == c_other {
                continue;
            }
            let d = cc_dist_half.get(c * k + c_other).copied().unwrap_or(0.0);
            if d < min_half {
                min_half = d;
            }
        }
        if let Some(entry) = cc_half_min.get_mut(c) {
            *entry = min_half;
        }
    }
}

/// Bounded reassignment pass. For each point, attempt to skip via Elkan's
/// two conditions (`u[i] <= s[a[i]]` then `u[i] <= max(l[i][c], d(a,c)/2)`)
/// before computing any actual point-to-centroid distance.
///
/// Returns `true` iff any assignment changed this pass.
fn elkan_reassign(
    data_rows: &[&[f32]],
    centroids: &[f32],
    dim: usize,
    k: usize,
    cc_dist_half: &[f32],
    cc_half_min: &[f32],
    assignments: &mut [usize],
    upper: &mut [f32],
    lower: &mut [f32],
) -> bool {
    let mut changed = false;
    for (i, vec_row) in data_rows.iter().enumerate() {
        let a = assignments.get(i).copied().unwrap_or(0);
        let s_a = cc_half_min.get(a).copied().unwrap_or(0.0);
        let u_i = upper.get(i).copied().unwrap_or(f32::INFINITY);
        if u_i <= s_a {
            continue; // point's assignment demonstrably cannot change this iter
        }

        let mut a_current = a;
        let mut u_current = u_i;
        let mut need_tighten = true;
        for c in 0..k {
            if c == a_current {
                continue;
            }
            let l_ic = lower.get(i * k + c).copied().unwrap_or(0.0);
            let cc_half = cc_dist_half.get(a_current * k + c).copied().unwrap_or(0.0);
            if u_current <= l_ic || u_current <= cc_half {
                continue; // centroid c provably not closer than current assignment
            }

            // Tighten upper bound if still loose.
            if need_tighten {
                if let Some(c_a) = centroids.get(a_current * dim..(a_current + 1) * dim) {
                    u_current = crate::accelerate::squared_l2(vec_row, c_a).sqrt();
                }
                need_tighten = false;
                if u_current <= l_ic || u_current <= cc_half {
                    continue;
                }
            }

            // Compute actual distance to c — the work Elkan saves by skipping.
            let d_ic = match centroids.get(c * dim..(c + 1) * dim) {
                Some(c_row) => crate::accelerate::squared_l2(vec_row, c_row).sqrt(),
                None => continue,
            };
            if let Some(l_ic_slot) = lower.get_mut(i * k + c) {
                *l_ic_slot = d_ic;
            }
            if d_ic < u_current {
                a_current = c;
                u_current = d_ic;
            }
        }

        if let Some(u_ref) = upper.get_mut(i) {
            *u_ref = u_current;
        }
        if let Some(a_ref) = assignments.get_mut(i)
            && *a_ref != a_current
        {
            *a_ref = a_current;
            changed = true;
        }
    }
    changed
}

/// After centroid recomputation, propagate each centroid's movement
/// (`drift[c] = d(prev_c, new_c)`, Euclidean) into the upper and lower
/// bounds so the next iteration's skip conditions remain valid.
///
/// Triangle inequality: `d(x, c_new) <= d(x, c_old) + drift[c]` ⇒ `u` grows by
/// at most `drift[a[i]]`; and `d(x, c_new) >= d(x, c_old) - drift[c]` ⇒ `l`
/// shrinks by at most `drift[c]` (saturating at 0).
fn elkan_update_bounds(
    prev_centroids: &[f32],
    centroids: &[f32],
    dim: usize,
    k: usize,
    assignments: &[usize],
    upper: &mut [f32],
    lower: &mut [f32],
) {
    let mut drifts = vec![0.0_f32; k];
    for c in 0..k {
        let (prev_row, curr_row) = (
            prev_centroids.get(c * dim..(c + 1) * dim),
            centroids.get(c * dim..(c + 1) * dim),
        );
        if let (Some(prev), Some(curr)) = (prev_row, curr_row)
            && let Some(d) = drifts.get_mut(c)
        {
            *d = crate::accelerate::squared_l2(prev, curr).sqrt();
        }
    }

    for (i, &a) in assignments.iter().enumerate() {
        let drift_a = drifts.get(a).copied().unwrap_or(0.0);
        if let Some(u_ref) = upper.get_mut(i) {
            *u_ref += drift_a;
        }
        for c in 0..k {
            let drift_c = drifts.get(c).copied().unwrap_or(0.0);
            if let Some(l_ref) = lower.get_mut(i * k + c) {
                *l_ref = (*l_ref - drift_c).max(0.0);
            }
        }
    }
}

fn assign_to_nearest_centroids(
    data_rows: &[&[f32]],
    centroids: &[f32],
    dim: usize,
    assignments: &mut [usize],
) -> bool {
    let mut changed = false;

    for (i, vec_row) in data_rows.iter().enumerate() {
        let mut best_c = 0;
        let mut best_d = f32::MAX;
        for (c, centroid_row) in centroids.chunks_exact(dim).enumerate() {
            let d = squared_l2(vec_row, centroid_row);
            if d < best_d {
                best_d = d;
                best_c = c;
            }
        }

        if let Some(prev) = assignments.get_mut(i)
            && *prev != best_c
        {
            *prev = best_c;
            changed = true;
        }
    }

    changed
}

/// k-means++ initialization: D²-weighted probabilistic seeding.
///
/// Selects `k` initial centroids by sampling proportional to squared distance
/// from the nearest existing centroid. Provides O(log k) approximation
/// guarantee and dramatically reduces non-convergence vs evenly-spaced init.
///
/// Deterministic given `seed`.
#[expect(
    clippy::cast_possible_truncation,
    reason = "rng_state % n fits in usize: n is already usize"
)]
fn kmeans_pp_init(data_rows: &[&[f32]], dim: usize, k: usize, n: usize, seed: u64) -> Vec<f32> {
    use crate::build::splitmix64;

    let mut centroids = vec![0.0_f32; k * dim];
    let mut rng_state = seed;

    // First centroid: seeded random index.
    rng_state = splitmix64(rng_state);
    let first_idx = (rng_state as usize) % n;
    if let (Some(src), Some(dst)) = (data_rows.get(first_idx), centroids.get_mut(..dim)) {
        dst.copy_from_slice(src);
    }

    if k <= 1 {
        return centroids;
    }

    // D²(x) = squared distance from x to its nearest existing centroid.
    let mut min_distances = vec![f32::INFINITY; n];

    for c in 1..k {
        // Update min_distances with the most recently added centroid.
        let prev_start = (c - 1) * dim;
        let Some(prev_centroid) = centroids.get(prev_start..prev_start + dim) else {
            continue;
        };
        for (i, row) in data_rows.iter().enumerate() {
            let d = squared_l2(row, prev_centroid);
            if let Some(slot) = min_distances.get_mut(i)
                && d < *slot
            {
                *slot = d;
            }
        }

        // Build total D² weight and sample from the distribution.
        let total_weight: f64 = min_distances.iter().map(|&d| f64::from(d)).sum();
        if total_weight <= 0.0 {
            // All vectors identical — duplicate first centroid for remaining.
            if let (Some(src), Some(dst)) = (
                centroids.get(..dim).map(<[f32]>::to_vec),
                centroids.get_mut(c * dim..(c + 1) * dim),
            ) {
                dst.copy_from_slice(&src);
            }
            continue;
        }

        rng_state = splitmix64(rng_state);
        let threshold = rng_to_f64(rng_state) * total_weight;

        // Scan cumulative weights to find the selected index.
        let mut cumulative = 0.0_f64;
        let mut selected = n.saturating_sub(1);
        for (i, &w) in min_distances.iter().enumerate() {
            cumulative += f64::from(w);
            if cumulative > threshold {
                selected = i;
                break;
            }
        }

        if let (Some(src), Some(dst)) = (
            data_rows.get(selected),
            centroids.get_mut(c * dim..(c + 1) * dim),
        ) {
            dst.copy_from_slice(src);
        }
    }

    centroids
}

/// Convert a `splitmix64` output to a uniform `f64` in `[0.0, 1.0)`.
#[expect(
    clippy::cast_precision_loss,
    reason = "intentional: top 53 bits of u64 fit exactly in f64 mantissa"
)]
fn rng_to_f64(state: u64) -> f64 {
    (state >> 11) as f64 * (1.0 / (1_u64 << 53) as f64)
}

/// Squared L2 distance between two slices.
///
/// Delegates to [`crate::accelerate::squared_l2`] which dispatches at compile
/// time to scalar / Accelerate BLAS / portable SIMD depending on features.
fn squared_l2(a: &[f32], b: &[f32]) -> f32 {
    crate::accelerate::squared_l2(a, b)
}

/// Squared L2 distance between a scaled query slice and a centroid slice.
///
/// Computes `||s·q - c||²` via the BLAS-friendly identity
/// `s²·(q·q) + (c·c) - 2·s·(q·c)`, so all three dot products flow through
/// the same accelerated `dot_f32` path used elsewhere.
fn squared_l2_scaled(query: &[f32], query_scale: f32, centroid: &[f32]) -> f32 {
    let qq = crate::accelerate::sum_squares_f32(query);
    let cc = crate::accelerate::sum_squares_f32(centroid);
    let qc = crate::accelerate::dot_f32(query, centroid);
    let s2 = query_scale * query_scale;
    let two_s_qc = 2.0 * query_scale * qc;
    s2.mul_add(qq, cc) - two_s_qc
}

/// Scale factor that L2-normalizes a query when it is meaningfully non-unit.
fn normalized_query_scale(query: &[f32]) -> f32 {
    let norm_sq: f32 = query.iter().map(|x| x * x).sum();
    if norm_sq > f32::EPSILON && (norm_sq - 1.0).abs() > 1e-6 {
        1.0 / norm_sq.sqrt()
    } else {
        1.0
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vectors::Float32Vectors;

    fn fixture_vectors() -> Float32Vectors {
        // 16 vectors of 8 dimensions — small enough for fast tests,
        // large enough for 2-centroid k-means per sub-partition.
        let data: Vec<Vec<f32>> = (0..16)
            .map(|i| {
                let base = i as f32 / 16.0;
                (0..8).map(|d| base + d as f32 * 0.1).collect()
            })
            .collect();
        Float32Vectors::from_f32(&data).unwrap_or_else(|e| panic!("test vectors: {e}"))
    }

    fn tiny_config() -> PQConfig {
        // 8-dim vectors, 2 sub-vectors of 4 dims each, 2 centroids.
        PQConfig {
            n_sub: 2,
            n_centroids: 2,
            min_training_vectors: 4,
            sub_dim: 4,
        }
    }

    #[test]
    fn train_produces_codebook_with_correct_shape() {
        let vectors = fixture_vectors();
        let config = tiny_config();
        let codebook = PQCodebook::train(&vectors, config, 42).unwrap();

        assert_eq!(codebook.dimension(), 8);
        assert_eq!(codebook.n_sub(), 2);
        assert_eq!(codebook.n_centroids(), 2);
        assert_eq!(codebook.centroids.len(), 2 * 2 * 4); // n_sub * n_centroids * sub_dim
    }

    #[test]
    fn encode_produces_correct_code_length() {
        let vectors = fixture_vectors();
        let config = tiny_config();
        let codebook = PQCodebook::train(&vectors, config, 42).unwrap();

        let query = vec![0.5_f32; 8];
        let codes = codebook.encode(&query).unwrap();
        assert_eq!(codes.len(), 2); // n_sub
        assert!(codes.iter().all(|&c| c < 2)); // < n_centroids
    }

    #[test]
    fn encode_dimension_mismatch_returns_error() {
        let vectors = fixture_vectors();
        let config = tiny_config();
        let codebook = PQCodebook::train(&vectors, config, 42).unwrap();

        let err = codebook.encode(&[1.0; 4]).unwrap_err();
        assert!(matches!(
            err,
            PQError::CodebookDimensionMismatch {
                expected: 8,
                found: 4
            }
        ));
    }

    #[test]
    fn invalid_codebook_layout_returns_error() {
        let codebook = PQCodebook {
            config: tiny_config(),
            dimension: 8,
            centroids: vec![0.0_f32; 8],
        };

        let err = codebook.encode(&[0.0_f32; 8]).unwrap_err();
        assert!(matches!(
            err,
            PQError::InvalidCodebookLayout {
                expected: 16,
                found: 8
            }
        ));

        let err = codebook.build_distance_table(&[0.0_f32; 8]).unwrap_err();
        assert!(matches!(
            err,
            PQError::InvalidCodebookLayout {
                expected: 16,
                found: 8
            }
        ));
    }

    #[test]
    fn asymmetric_distance_is_non_negative() {
        let vectors = fixture_vectors();
        let config = tiny_config();
        let codebook = PQCodebook::train(&vectors, config, 42).unwrap();

        let query = vec![0.5_f32; 8];
        let table = codebook.build_distance_table(&query).unwrap();
        assert_eq!(table.len(), 2 * 2); // n_sub * n_centroids

        let codes = codebook.encode(&query).unwrap();
        let dist = codebook.asymmetric_distance(&table, &codes).unwrap();
        assert!(dist >= 0.0);
    }

    #[test]
    fn self_distance_is_near_zero() {
        let vectors = fixture_vectors();
        let config = tiny_config();
        let codebook = PQCodebook::train(&vectors, config, 42).unwrap();

        let query = vec![0.5_f32; 8];
        let table = codebook.build_distance_table(&query).unwrap();
        let codes = codebook.encode(&query).unwrap();
        let dist = codebook.asymmetric_distance(&table, &codes).unwrap();

        // With only 2 centroids, quantization error can be moderate,
        // but self-distance should still be relatively small.
        assert!(dist < 1.0, "self-distance {dist} unexpectedly large");
    }

    #[test]
    fn training_is_deterministic() {
        let vectors = fixture_vectors();
        let config = tiny_config();

        let cb1 = PQCodebook::train(&vectors, config, 42).unwrap();
        let cb2 = PQCodebook::train(&vectors, config, 42).unwrap();

        assert_eq!(cb1.centroids, cb2.centroids);
    }

    #[test]
    fn insufficient_training_data_returns_error() {
        let vectors = fixture_vectors(); // 16 vectors
        let config = PQConfig {
            min_training_vectors: 100, // > 16
            ..tiny_config()
        };

        let err = PQCodebook::train(&vectors, config, 42).unwrap_err();
        assert!(matches!(
            err,
            PQError::InsufficientTrainingData {
                available: 16,
                required: 100,
                ..
            }
        ));
    }

    #[test]
    fn code_length_mismatch_returns_error() {
        let vectors = fixture_vectors();
        let config = tiny_config();
        let codebook = PQCodebook::train(&vectors, config, 42).unwrap();

        let query = vec![0.5_f32; 8];
        let table = codebook.build_distance_table(&query).unwrap();
        let err = codebook.asymmetric_distance(&table, &[0]).unwrap_err();
        assert!(matches!(
            err,
            PQError::CodeLengthMismatch {
                expected: 2,
                found: 1
            }
        ));
    }

    #[test]
    fn truncated_distance_table_returns_error() {
        let vectors = fixture_vectors();
        let config = tiny_config();
        let codebook = PQCodebook::train(&vectors, config, 42).unwrap();

        let query = vec![0.5_f32; 8];
        let mut table = codebook.build_distance_table(&query).unwrap();
        table.pop();
        let codes = codebook.encode(&query).unwrap();

        let err = codebook.asymmetric_distance(&table, &codes).unwrap_err();
        assert!(matches!(
            err,
            PQError::DistanceTableLengthMismatch {
                expected: 4,
                found: 3
            }
        ));
    }

    #[test]
    fn out_of_range_code_value_returns_error() {
        let vectors = fixture_vectors();
        let config = tiny_config();
        let codebook = PQCodebook::train(&vectors, config, 42).unwrap();

        let query = vec![0.5_f32; 8];
        let table = codebook.build_distance_table(&query).unwrap();

        let err = codebook.asymmetric_distance(&table, &[2, 0]).unwrap_err();
        assert!(matches!(
            err,
            PQError::InvalidCodeValue {
                sub_index: 0,
                code: 2,
                n_centroids: 2
            }
        ));
    }

    #[test]
    fn kmeans_preserves_empty_cluster_centroid() {
        // With 4 data points (3 identical at 10.0, 1 at 0.0) and k=3,
        // k-means++ should produce 3 centroids covering the data.
        let data = [0.0_f32, 10.0, 10.0, 10.0];
        let centroids = kmeans(&data, 1, 3, 5, 0).unwrap();

        assert_eq!(centroids.len(), 3, "should produce k=3 centroids");
        // At least one centroid should be near 0.0, at least one near 10.0.
        let has_low = centroids.iter().any(|&c| c < 5.0);
        let has_high = centroids.iter().any(|&c| c >= 5.0);
        assert!(has_low, "should have a centroid near the 0.0 data point");
        assert!(has_high, "should have a centroid near the 10.0 data points");
    }

    #[test]
    fn kmeans_converges_with_two_clusters() {
        // Two clear clusters: {0, 1} and {9, 10}. k-means++ should find
        // centroids near each cluster's mean regardless of iteration budget.
        let data = [0.0_f32, 1.0, 9.0, 10.0];
        let centroids = kmeans(&data, 1, 2, 10, 0).unwrap();

        assert_eq!(centroids.len(), 2, "should produce k=2 centroids");
        let (low, high) = if centroids[0] < centroids[1] {
            (centroids[0], centroids[1])
        } else {
            (centroids[1], centroids[0])
        };
        assert!(low < 3.0, "low centroid {low} should be near 0-1 cluster");
        assert!(
            high > 7.0,
            "high centroid {high} should be near 9-10 cluster"
        );
    }
}
