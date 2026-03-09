use crate::Backend;

/// Supported quantization schemes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantScheme {
    /// Symmetric 8-bit integer quantization.
    INT8Symmetric,
    /// Asymmetric 8-bit integer quantization (with zero-point).
    INT8Asymmetric,
    /// 4-bit integer quantization with per-group scaling.
    INT4GroupWise {
        /// Number of elements in each quantization group.
        group_size: usize,
    },
    /// FP8 with 4-bit exponent, 3-bit mantissa (E4M3).
    FP8E4M3,
    /// FP8 with 5-bit exponent, 2-bit mantissa (E5M2).
    FP8E5M2,
    /// 4-bit floating point.
    FP4,
    /// Normal-float 4-bit (QLoRA-style).
    NF4,
}

/// Trait for quantization/dequantization engines.
///
/// An implementation knows how to compress floating-point tensors into a
/// quantized format and how to perform key operations directly on
/// quantized data where possible.
pub trait Quantizer<B: Backend>: Send + Sync {
    /// Human-readable name (e.g. `"gptq"`, `"awq"`).
    fn name(&self) -> &str;

    /// The set of quantization schemes this quantizer supports.
    fn supported_schemes(&self) -> &[QuantScheme];
}
