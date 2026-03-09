//! Multi-head attention module.

use crate::backend::Backend;
use crate::nn::linear::Linear;
use crate::{AttnConfig, Result, Tensor};

/// Multi-head attention layer.
///
/// Projects queries, keys, and values through separate linear layers, then
/// delegates to the backend's fused attention kernel.
pub struct MultiHeadAttention<B: Backend> {
    q_proj: Linear<B>,
    k_proj: Linear<B>,
    v_proj: Linear<B>,
    out_proj: Linear<B>,
    num_heads: usize,
    head_dim: usize,
}

impl<B: Backend> MultiHeadAttention<B> {
    /// Create a new `MultiHeadAttention` layer.
    ///
    /// * `q_proj`, `k_proj`, `v_proj` — input projection layers
    /// * `out_proj` — output projection layer
    /// * `num_heads` — number of attention heads
    /// * `head_dim` — dimension of each head
    pub fn new(
        q_proj: Linear<B>,
        k_proj: Linear<B>,
        v_proj: Linear<B>,
        out_proj: Linear<B>,
        num_heads: usize,
        head_dim: usize,
    ) -> Self {
        Self {
            q_proj,
            k_proj,
            v_proj,
            out_proj,
            num_heads,
            head_dim,
        }
    }

    /// Forward pass.
    ///
    /// * `input` — shape `[batch, seq_len, embed_dim]`
    /// * returns — shape `[batch, seq_len, embed_dim]`
    ///
    /// Internally projects Q, K, V, runs backend attention, then projects the
    /// output.
    pub fn forward(
        &self,
        input: &Tensor<B>,
        mask: Option<&Tensor<B>>,
        causal: bool,
    ) -> Result<Tensor<B>> {
        use crate::nn::Module;

        let q = self.q_proj.forward(input)?;
        let k = self.k_proj.forward(input)?;
        let v = self.v_proj.forward(input)?;

        let cfg = AttnConfig {
            num_heads: self.num_heads,
            head_dim: self.head_dim,
            causal,
            scale: None,
        };

        let mask_storage = mask.map(|m| m.storage());
        let attn_storage = input.backend().attention(
            q.storage(),
            q.shape(),
            k.storage(),
            k.shape(),
            v.storage(),
            v.shape(),
            mask_storage,
            &cfg,
            input.dtype(),
        )?;

        // The attention output has the same shape as the query projection.
        let attn_out = Tensor::from_storage(
            attn_storage,
            q.shape().clone(),
            input.dtype(),
            input.backend(),
        );

        self.out_proj.forward(&attn_out)
    }

    /// Return a reference to the Q projection layer.
    pub fn q_proj(&self) -> &Linear<B> {
        &self.q_proj
    }

    /// Return a reference to the K projection layer.
    pub fn k_proj(&self) -> &Linear<B> {
        &self.k_proj
    }

    /// Return a reference to the V projection layer.
    pub fn v_proj(&self) -> &Linear<B> {
        &self.v_proj
    }

    /// Return a reference to the output projection layer.
    pub fn out_proj(&self) -> &Linear<B> {
        &self.out_proj
    }

    /// Number of attention heads.
    pub fn num_heads(&self) -> usize {
        self.num_heads
    }

    /// Dimension of each attention head.
    pub fn head_dim(&self) -> usize {
        self.head_dim
    }
}
