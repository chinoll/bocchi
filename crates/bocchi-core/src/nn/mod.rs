//! Neural network modules.
//!
//! This module provides the [`Module`] trait and concrete layer implementations
//! (Linear, Conv2d, normalization layers, activations, and multi-head attention).

pub mod activation;
pub mod attention;
pub mod conv;
pub mod linear;
pub mod norm;

pub use activation::{GELU, SiLU};
pub use attention::MultiHeadAttention;
pub use conv::Conv2d;
pub use linear::Linear;
pub use norm::{GroupNorm, LayerNorm};

use crate::backend::Backend;
use crate::{Result, Tensor};

/// A neural network module that maps an input tensor to an output tensor.
pub trait Module<B: Backend> {
    /// Perform the forward pass.
    fn forward(&self, input: &Tensor<B>) -> Result<Tensor<B>>;
}
