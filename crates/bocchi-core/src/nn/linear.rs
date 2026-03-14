//! Fully-connected (linear / dense) layer.

use crate::backend::Backend;
use crate::nn::Module;
use crate::{Result, Tensor};

/// A fully-connected layer: `output = input @ weight_t + bias`.
///
/// Weight is stored **pre-transposed** as `[in_features, out_features]` to
/// avoid a transpose on every forward pass.
pub struct Linear<B: Backend> {
    /// Pre-transposed weight: shape `[in_features, out_features]`.
    weight_t: Tensor<B>,
    bias: Option<Tensor<B>>,
}

impl<B: Backend> Linear<B> {
    /// Create a new `Linear` layer.
    ///
    /// * `weight` — shape `[out_features, in_features]` (standard layout)
    /// * `bias`   — optional, shape `[out_features]`
    ///
    /// The weight is transposed once at construction time.
    pub fn new(weight: Tensor<B>, bias: Option<Tensor<B>>) -> Self {
        // Pre-transpose: [out, in] -> [in, out]
        let weight_t = weight.transpose(0, 1).expect("Linear::new: transpose failed");
        Self { weight_t, bias }
    }

    /// Return a reference to the pre-transposed weight tensor.
    pub fn weight(&self) -> &Tensor<B> {
        &self.weight_t
    }

    /// Return a reference to the bias tensor, if present.
    pub fn bias(&self) -> Option<&Tensor<B>> {
        self.bias.as_ref()
    }
}

impl<B: Backend> Module<B> for Linear<B> {
    /// Forward pass: `input @ weight_t [+ bias]`.
    ///
    /// * `input` — shape `[batch, in_features]` or `[batch, seq, in_features]`
    /// * returns — shape `[batch, out_features]` or `[batch, seq, out_features]`
    fn forward(&self, input: &Tensor<B>) -> Result<Tensor<B>> {
        // Ensure input matches weight dtype
        let input = if input.dtype() != self.weight_t.dtype() {
            input.to_dtype(self.weight_t.dtype())?
        } else {
            input.clone()
        };
        // input @ weight_t (already transposed, no runtime transpose needed)
        let output = input.matmul(&self.weight_t)?;

        match &self.bias {
            Some(bias) => output.broadcast_add(bias),
            None => Ok(output),
        }
    }
}
