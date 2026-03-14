//! Normalization layers (GroupNorm, LayerNorm).

use crate::backend::Backend;
use crate::nn::Module;
use crate::{Result, Tensor};

/// Group normalization layer.
///
/// Divides channels into `num_groups` groups and normalizes each group
/// independently.
pub struct GroupNorm<B: Backend> {
    weight: Tensor<B>,
    bias: Tensor<B>,
    num_groups: usize,
    eps: f64,
}

impl<B: Backend> GroupNorm<B> {
    /// Create a new `GroupNorm` layer.
    ///
    /// * `weight` — scale, shape `[num_channels]`
    /// * `bias`   — offset, shape `[num_channels]`
    /// * `num_groups` — number of groups to divide the channels into
    /// * `eps` — small constant for numerical stability
    pub fn new(weight: Tensor<B>, bias: Tensor<B>, num_groups: usize, eps: f64) -> Self {
        Self {
            weight,
            bias,
            num_groups,
            eps,
        }
    }

    /// Return a reference to the weight (scale) tensor.
    pub fn weight(&self) -> &Tensor<B> {
        &self.weight
    }

    /// Return a reference to the bias (offset) tensor.
    pub fn bias(&self) -> &Tensor<B> {
        &self.bias
    }
}

impl<B: Backend> Module<B> for GroupNorm<B> {
    fn forward(&self, input: &Tensor<B>) -> Result<Tensor<B>> {
        // Ensure input matches weight dtype (handles mixed-precision from embeddings)
        let input = if input.dtype() != self.weight.dtype() {
            input.to_dtype(self.weight.dtype())?
        } else {
            input.clone()
        };
        let out_storage = input.backend().group_norm(
            input.storage(),
            input.shape(),
            self.weight.storage(),
            self.bias.storage(),
            self.num_groups,
            self.eps,
            input.dtype(),
        )?;
        Ok(Tensor::from_storage(
            out_storage,
            input.shape().clone(),
            input.dtype(),
            input.backend(),
        ))
    }
}

/// Layer normalization.
///
/// Normalizes across the last dimension of the input tensor.
pub struct LayerNorm<B: Backend> {
    weight: Tensor<B>,
    bias: Tensor<B>,
    eps: f64,
}

impl<B: Backend> LayerNorm<B> {
    /// Create a new `LayerNorm` layer.
    ///
    /// * `weight` — scale, shape `[normalized_shape]`
    /// * `bias`   — offset, shape `[normalized_shape]`
    /// * `eps` — small constant for numerical stability
    pub fn new(weight: Tensor<B>, bias: Tensor<B>, eps: f64) -> Self {
        Self { weight, bias, eps }
    }

    /// Return a reference to the weight (scale) tensor.
    pub fn weight(&self) -> &Tensor<B> {
        &self.weight
    }

    /// Return a reference to the bias (offset) tensor.
    pub fn bias(&self) -> &Tensor<B> {
        &self.bias
    }
}

impl<B: Backend> Module<B> for LayerNorm<B> {
    fn forward(&self, input: &Tensor<B>) -> Result<Tensor<B>> {
        // Ensure input matches weight dtype (handles mixed-precision from embeddings)
        let input = if input.dtype() != self.weight.dtype() {
            input.to_dtype(self.weight.dtype())?
        } else {
            input.clone()
        };
        let out_storage = input.backend().layer_norm(
            input.storage(),
            input.shape(),
            self.weight.storage(),
            self.bias.storage(),
            self.eps,
            input.dtype(),
        )?;
        Ok(Tensor::from_storage(
            out_storage,
            input.shape().clone(),
            input.dtype(),
            input.backend(),
        ))
    }
}
