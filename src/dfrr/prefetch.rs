//! Software prefetch hints for graph traversal.
//!
//! During HNSW-style graph expansion, the next vector to read is determined by
//! the graph structure — a pointer-chase pattern the hardware prefetcher cannot
//! predict. Issuing software prefetch hints 3–4 neighbors ahead hides the
//! ~100 ns DRAM latency by loading cache lines before they are needed.
//!
//! # Safety model
//!
//! Prefetch instructions are performance hints with **no semantic effect**.
//! The CPU treats them as advisory: prefetching an invalid or unmapped address
//! is silently ignored on both x86-64 and aarch64. This makes the safety
//! argument straightforward — correctness is preserved regardless of whether
//! the hint fires or not.

/// How many neighbors ahead to issue prefetch hints.
///
/// Chosen to cover the latency of one L3-to-DRAM round trip (~100 ns, roughly
/// 300–400 CPU cycles). At dim=384 × 4 bytes = 1,536 bytes per vector
/// (24 cache lines), prefetching 3 ahead gives the memory subsystem enough
/// lead time to stage the data before the distance computation needs it.
pub const PREFETCH_AHEAD: usize = 3;

/// Issue a software prefetch hint for reading data at `ptr`.
///
/// This is a no-op when the target architecture has no prefetch support.
/// On architectures with support, an invalid or null pointer is silently
/// ignored by the CPU.
#[inline]
pub fn prefetch_read_data(ptr: *const u8) {
    // Null guard: skip the intrinsic call entirely.
    if ptr.is_null() {
        return;
    }
    prefetch_platform(ptr);
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[expect(
    unsafe_code,
    reason = "x86-64 prefetch is a performance hint; invalid addresses are silently ignored by the CPU"
)]
fn prefetch_platform(ptr: *const u8) {
    // SAFETY: `_mm_prefetch` with `_MM_HINT_T0` issues a PREFETCHT0 instruction
    // that loads data into all cache levels (L1/L2/L3). The instruction is
    // architecturally specified to have no effect on correctness:
    // - Invalid addresses cause no fault (Intel SDM Vol. 2B, PREFETCH).
    // - Null pointers are handled by the guard above.
    // - The hint may be ignored by the CPU under memory pressure.
    unsafe {
        std::arch::x86_64::_mm_prefetch(ptr.cast::<i8>(), std::arch::x86_64::_MM_HINT_T0);
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
#[expect(
    unsafe_code,
    reason = "aarch64 prefetch is a performance hint; invalid addresses are silently ignored by the CPU"
)]
fn prefetch_platform(ptr: *const u8) {
    // SAFETY: The PRFM (prefetch memory) instruction on aarch64 is a hint that
    // loads data into the L1 data cache. Like x86-64 PREFETCHT0:
    // - Invalid addresses cause no fault (ARMv8 ARM, C6.2.230 PRFM).
    // - Null pointers are handled by the guard above.
    // - The hint may be ignored by the CPU under memory pressure.
    unsafe {
        std::arch::asm!(
            "prfm pldl1keep, [{ptr}]",
            ptr = in(reg) ptr,
            options(nostack, preserves_flags, readonly),
        );
    }
}

// Fallback: architectures without explicit prefetch support.
#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
#[inline]
fn prefetch_platform(_ptr: *const u8) {
    // No-op: let the hardware prefetcher do its best.
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefetch_null_is_noop() {
        // Must not panic or fault.
        prefetch_read_data(std::ptr::null());
    }

    #[test]
    fn prefetch_valid_pointer_does_not_fault() {
        let data = vec![0.0_f32; 384];
        let ptr = data.as_ptr().cast::<u8>();
        // Must not panic or fault.
        prefetch_read_data(ptr);
    }

    #[test]
    fn prefetch_end_of_allocation_does_not_fault() {
        let data = vec![0.0_f32; 384];
        // Point just past the allocation — prefetch must silently ignore.
        let ptr = data.as_ptr().wrapping_add(data.len()).cast::<u8>();
        prefetch_read_data(ptr);
    }
}
