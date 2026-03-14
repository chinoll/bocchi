//! Fully-connected (linear / dense) layer.

use crate::backend::Backend;
use crate::nn::Module;
use crate::{Result, Tensor};

/// A fully-connected layer: `output = input @ weight^T + bias`.
///
/// `weight` has shape `[out_features, in_features]` and the optional `bias`
/// has shape `[out_features]`.
pub struct Linear<B: Backend> {
    weight: Tensor<B>,
    bias: Option<Tensor<B>>,
}

impl<B: Backend> Linear<B> {
    /// Create a new `Linear` layer.
    ///
    /// * `weight` — shape `[out_features, in_features]`
    /// * `bias`   — optional, shape `[out_features]`
    pub fn new(weight: Tensor<B>, bias: Option<Tensor<B>>) -> Self {
        Self { weight, bias }
    }

    /// Return a reference to the weight tensor.
    pub fn weight(&self) -> &Tensor<B> {
        &self.weight
    }

    /// Return a reference to the bias tensor, if present.
    pub fn bias(&self) -> Option<&Tensor<B>> {
        self.bias.as_ref()
    }
}

impl<B: Backend> Module<B> for Linear<B> {
    /// Forward pass: `input @ weight^T [+ bias]`.
    ///
    /// * `input` — shape `[batch, in_features]`
    /// * returns — shape `[batch, out_features]`
    fn forward(&self, input: &Tensor<B>) -> Result<Tensor<B>> {
        // Ensure input matches weight dtype
        let input = if input.dtype() != self.weight.dtype() {
            input.to_dtype(self.weight.dtype())?
        } else {
            input.clone()
        };
        // weight: [out, in] -> weight^T: [in, out]
        let weight_t = self.weight.transpose(0, 1)?;
        // input: [batch, in] @ weight_t: [in, out] -> [batch, out]
        let output = input.matmul(&weight_t)?;

        match &self.bias {
            Some(bias) => output.broadcast_add(bias),
            None => Ok(output),
        }
    }
}
