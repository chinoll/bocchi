//! Stateless activation function modules.

use crate::backend::Backend;
use crate::nn::Module;
use crate::{Result, Tensor};

/// Sigmoid Linear Unit (SiLU) activation: `x * sigmoid(x)`.
pub struct SiLU;

impl<B: Backend> Module<B> for SiLU {
    fn forward(&self, input: &Tensor<B>) -> Result<Tensor<B>> {
        input.silu()
    }
}

/// Gaussian Error Linear Unit (GELU) activation.
pub struct GELU;

impl<B: Backend> Module<B> for GELU {
    fn forward(&self, input: &Tensor<B>) -> Result<Tensor<B>> {
        input.gelu()
    }
}
