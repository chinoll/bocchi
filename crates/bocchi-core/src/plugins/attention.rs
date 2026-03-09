use crate::tensor::Tensor;
use crate::{Backend, DType};

/// Trait for pluggable attention implementations.
///
/// Different hardware targets and model architectures benefit from
/// specialised attention kernels (e.g. Flash-Attention, PagedAttention,
/// ring attention). Implementations of this trait encapsulate a single
/// strategy and can be registered in [`super::PluginRegistry`].
pub trait AttentionImpl<B: Backend>: Send + Sync {
    /// Human-readable name for this implementation (e.g. `"flash_v2"`).
    fn name(&self) -> &str;

    /// The set of data types this implementation supports.
    fn supported_dtypes(&self) -> &[DType];

    /// Execute the attention forward pass.
    ///
    /// # Arguments
    /// * `q` - query tensor
    /// * `k` - key tensor
    /// * `v` - value tensor
    /// * `mask` - optional attention mask
    /// * `scale` - scaling factor (typically `1 / sqrt(d_k)`)
    fn forward(
        &self,
        q: &Tensor<B>,
        k: &Tensor<B>,
        v: &Tensor<B>,
        mask: Option<&Tensor<B>>,
        scale: f32,
    ) -> crate::Result<Tensor<B>>;
}
