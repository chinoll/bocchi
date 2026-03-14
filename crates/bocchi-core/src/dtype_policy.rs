//! Runtime dtype policy: tracks whether fp32 was explicitly requested.
//!
//! When the default dtype is bf16, any kernel dispatched in fp32 without
//! explicit opt-in should emit a warning so developers can track unintended
//! fp32 fallbacks.

use std::sync::atomic::{AtomicBool, Ordering};

/// Set to `true` when user explicitly passes `--dtype=fp32`.
static FP32_EXPLICIT: AtomicBool = AtomicBool::new(false);

/// Mark fp32 as explicitly requested (call from CLI).
pub fn allow_fp32() {
    FP32_EXPLICIT.store(true, Ordering::Relaxed);
}

/// Check if fp32 was explicitly allowed.
pub fn is_fp32_allowed() -> bool {
    FP32_EXPLICIT.load(Ordering::Relaxed)
}

/// Emit a warning if dtype is F32 and user didn't explicitly opt in.
///
/// Call this at the entry of performance-critical backend ops.
pub fn warn_fp32_fallback(op_name: &str, dtype: crate::DType) {
    if dtype == crate::DType::F32 && !is_fp32_allowed() {
        let bt = std::backtrace::Backtrace::capture();
        tracing::warn!(
            "fp32 kernel dispatched for '{op_name}' without --dtype=fp32. \
             Use --dtype=fp32 to suppress this warning.\n{bt}"
        );
    }
}
