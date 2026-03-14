//! 2-D convolution layer.

use crate::backend::Backend;
use crate::{Conv2dConfig, Result, Shape, Tensor};

/// A 2-D convolution layer.
///
/// `weight` has shape `[out_channels, in_channels / groups, kH, kW]` and the
/// optional `bias` has shape `[out_channels]`.
pub struct Conv2d<B: Backend> {
    weight: Tensor<B>,
    bias: Option<Tensor<B>>,
    config: Conv2dConfig,
}

impl<B: Backend> Conv2d<B> {
    /// Create a new `Conv2d` layer.
    pub fn new(weight: Tensor<B>, bias: Option<Tensor<B>>, config: Conv2dConfig) -> Self {
        Self {
            weight,
            bias,
            config,
        }
    }

    /// Return a reference to the weight tensor.
    pub fn weight(&self) -> &Tensor<B> {
        &self.weight
    }

    /// Return a reference to the bias tensor, if present.
    pub fn bias(&self) -> Option<&Tensor<B>> {
        self.bias.as_ref()
    }

    /// Return a reference to the convolution configuration.
    pub fn config(&self) -> &Conv2dConfig {
        &self.config
    }

    /// Forward pass through the convolution.
    ///
    /// * `input` — shape `[N, C_in, H, W]`
    /// * returns — shape `[N, C_out, H_out, W_out]`
    ///
    /// This is *not* exposed via `Module<B>` because the output shape depends
    /// on the convolution configuration and cannot be determined from the
    /// `Module` trait alone.
    pub fn forward_input(&self, input: &Tensor<B>) -> Result<Tensor<B>> {
        // Ensure input matches weight dtype
        let input = if input.dtype() != self.weight.dtype() {
            input.to_dtype(self.weight.dtype())?
        } else {
            input.clone()
        };
        let bias_storage = self.bias.as_ref().map(|b| b.storage());
        let out_storage = input.backend().conv2d(
            input.storage(),
            input.shape(),
            self.weight.storage(),
            self.weight.shape(),
            bias_storage,
            &self.config,
            input.dtype(),
        )?;

        // Compute output spatial dimensions.
        let in_dims = input.shape().dims();
        let w_dims = self.weight.shape().dims();

        let n = in_dims[0];
        let out_c = w_dims[0];
        let h_in = in_dims[2];
        let w_in = in_dims[3];
        let k_h = w_dims[2];
        let k_w = w_dims[3];

        let h_out = (h_in + 2 * self.config.padding[0]
            - self.config.dilation[0] * (k_h - 1)
            - 1)
            / self.config.stride[0]
            + 1;
        let w_out = (w_in + 2 * self.config.padding[1]
            - self.config.dilation[1] * (k_w - 1)
            - 1)
            / self.config.stride[1]
            + 1;

        let out_shape = Shape::new(vec![n, out_c, h_out, w_out]);
        Ok(Tensor::from_storage(
            out_storage,
            out_shape,
            input.dtype(),
            input.backend(),
        ))
    }
}
