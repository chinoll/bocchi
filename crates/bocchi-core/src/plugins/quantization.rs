use crate::{Backend, DType, Result, Shape};

/// Supported quantization schemes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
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

/// A quantized tensor representation.
///
/// Stores the compressed weights alongside the metadata needed
/// to dequantize them back to a floating-point representation.
pub struct QuantizedTensor<B: Backend> {
    /// Raw quantized storage.
    pub storage: B::Storage,
    /// Shape of the logical (unquantized) tensor.
    pub shape: Shape,
    /// Quantization scheme that was used.
    pub scheme: QuantScheme,
    /// Per-channel or per-group scale factors.
    pub scale: B::Storage,
    /// Per-channel or per-group zero points (may be unused for symmetric
    /// schemes, but must still be allocated).
    pub zero_point: B::Storage,
}

/// Trait for quantization/dequantization engines.
///
/// An implementation knows how to compress floating-point tensors into a
/// quantized format and how to perform key operations (like matmul)
/// directly on quantized data where possible.
pub trait Quantizer<B: Backend>: Send + Sync {
    /// Human-readable name (e.g. `"gptq"`, `"awq"`).
    fn name(&self) -> &str;

    /// The set of quantization schemes this quantizer supports.
    fn supported_schemes(&self) -> &[QuantScheme];

    /// Quantize a floating-point tensor.
    fn quantize(
        &self,
        storage: &B::Storage,
        shape: &Shape,
        dtype: DType,
        scheme: QuantScheme,
        backend: &B,
    ) -> Result<QuantizedTensor<B>>;

    /// Dequantize back to floating point.
    fn dequantize(
        &self,
        tensor: &QuantizedTensor<B>,
        target_dtype: DType,
        backend: &B,
    ) -> Result<B::Storage>;

    /// Matrix multiplication operating directly on quantized weights.
    ///
    /// `input` is in floating-point; `weight` is quantized. The result is
    /// floating-point with dtype `input_dtype`.
    fn quantized_matmul(
        &self,
        input: &B::Storage,
        input_shape: &Shape,
        input_dtype: DType,
        weight: &QuantizedTensor<B>,
        backend: &B,
    ) -> Result<B::Storage>;
}
