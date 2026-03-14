//! Building blocks for the UNet 2D conditional model.
//!
//! All sub-blocks are generic over the backend `B`. Forward methods have the
//! correct signatures but rely on backend operations (conv2d, group_norm,
//! attention) that may not yet be implemented for every backend.

use bocchi_core::backend::Backend;
use bocchi_core::nn::conv::Conv2d;
use bocchi_core::nn::linear::Linear;
use bocchi_core::nn::norm::{GroupNorm, LayerNorm};
use bocchi_core::nn::Module;
use bocchi_core::{AttnConfig, Result, Shape, Tensor};

// ---------------------------------------------------------------------------
// ResnetBlock2D
// ---------------------------------------------------------------------------

/// A residual block with time-embedding injection.
///
/// ```text
/// forward(x, temb):
///   residual = x
///   x = norm1(x) -> silu -> conv1(x)
///   temb_proj = silu(temb) -> time_emb_proj   // [B, C]
///   x = x + temb_proj[:, :, None, None]       // broadcast spatial
///   x = norm2(x) -> silu -> conv2(x)
///   if skip_conv: residual = skip_conv(residual)
///   x + residual
/// ```
pub struct ResnetBlock2D<B: Backend> {
    norm1: GroupNorm<B>,
    conv1: Conv2d<B>,
    time_emb_proj: Linear<B>,
    norm2: GroupNorm<B>,
    conv2: Conv2d<B>,
    /// When input and output channel counts differ, a 1x1 convolution is used
    /// to project the residual to the correct number of channels.
    skip_conv: Option<Conv2d<B>>,
}

impl<B: Backend> ResnetBlock2D<B> {
    /// Create a new `ResnetBlock2D`.
    ///
    /// * `norm1`, `norm2` — GroupNorm layers (32 groups typically).
    /// * `conv1`, `conv2` — 3x3 convolutions.
    /// * `time_emb_proj` — Linear projection for the time embedding.
    /// * `skip_conv` — Optional 1x1 convolution for residual channel matching.
    pub fn new(
        norm1: GroupNorm<B>,
        conv1: Conv2d<B>,
        time_emb_proj: Linear<B>,
        norm2: GroupNorm<B>,
        conv2: Conv2d<B>,
        skip_conv: Option<Conv2d<B>>,
    ) -> Self {
        Self {
            norm1,
            conv1,
            time_emb_proj,
            norm2,
            conv2,
            skip_conv,
        }
    }

    /// Forward pass.
    ///
    /// * `x` — input tensor of shape `[B, C_in, H, W]`
    /// * `temb` — time embedding of shape `[B, temb_channels]`
    /// * returns — tensor of shape `[B, C_out, H, W]`
    pub fn forward(&self, x: &Tensor<B>, temb: &Tensor<B>) -> Result<Tensor<B>> {
        let residual = x.clone();

        // norm1 -> silu -> conv1
        let h = self.norm1.forward(x)?;
        let h = h.silu()?;
        let h = self.conv1.forward_input(&h)?;

        // Time embedding projection: silu(temb) -> linear -> [B, C] -> [B, C, 1, 1]
        let temb_proj = temb.silu()?;
        let temb_proj = {
            use bocchi_core::nn::Module;
            self.time_emb_proj.forward(&temb_proj)?
        };
        // Reshape [B, C] -> [B, C, 1, 1] for broadcasting over spatial dims.
        let temb_dims = temb_proj.shape().dims().to_vec();
        let temb_proj = temb_proj.reshape(Shape::new(vec![temb_dims[0], temb_dims[1], 1, 1]))?;
        // Broadcast-add: h [B, C, H, W] + temb_proj [B, C, 1, 1]
        let h = broadcast_add_4d(&h, &temb_proj)?;

        // norm2 -> silu -> conv2
        let h = self.norm2.forward(&h)?;
        let h = h.silu()?;
        let h = self.conv2.forward_input(&h)?;

        // Residual connection (with optional channel projection)
        let residual = match &self.skip_conv {
            Some(conv) => conv.forward_input(&residual)?,
            None => residual,
        };

        &h + &residual
    }
}

// ---------------------------------------------------------------------------
// FeedForward (GEGLU variant)
// ---------------------------------------------------------------------------

/// Feed-forward network with GEGLU activation.
///
/// ```text
/// forward(x):
///   x = proj_in(x)              // Linear: d_model -> inner_dim * 2
///   (gate, x) = chunk(x, 2)     // split along last dim
///   x = x * gelu(gate)
///   x = proj_out(x)             // Linear: inner_dim -> d_model
/// ```
pub struct FeedForward<B: Backend> {
    proj_in: Linear<B>,
    proj_out: Linear<B>,
}

impl<B: Backend> FeedForward<B> {
    /// Create a new GEGLU feed-forward network.
    ///
    /// * `proj_in` — Linear(d_model, inner_dim * 2) for the gated projection.
    /// * `proj_out` — Linear(inner_dim, d_model) for the output projection.
    pub fn new(proj_in: Linear<B>, proj_out: Linear<B>) -> Self {
        Self { proj_in, proj_out }
    }

    /// Forward pass.
    ///
    /// * `x` — shape `[B, seq_len, d_model]`
    /// * returns — shape `[B, seq_len, d_model]`
    pub fn forward(&self, x: &Tensor<B>) -> Result<Tensor<B>> {
        let h = self.proj_in.forward(x)?;

        // GEGLU: split the projected tensor into two halves along the last dim
        let dims = h.shape().dims().to_vec();
        let last_dim = dims[dims.len() - 1];
        let half = last_dim / 2;

        let chunk_storages = h.backend().chunk(
            h.storage(),
            h.shape(),
            2,
            dims.len() - 1,
            h.dtype(),
        )?;

        // Build shape for the two halves
        let mut half_dims = dims;
        let last_idx = half_dims.len() - 1;
        half_dims[last_idx] = half;
        let half_shape = Shape::new(half_dims);

        let mut iter = chunk_storages.into_iter();
        // PyTorch GEGLU: hidden_states, gate = proj(x).chunk(2, dim=-1)
        // First chunk is value (hidden_states), second chunk is gate.
        let value = Tensor::from_storage(
            iter.next().unwrap(),
            half_shape.clone(),
            h.dtype(),
            h.backend(),
        );
        let gate = Tensor::from_storage(
            iter.next().unwrap(),
            half_shape,
            h.dtype(),
            h.backend(),
        );

        // GEGLU: value * gelu(gate)
        let gate_act = gate.gelu()?;
        let h = (&value * &gate_act)?;

        self.proj_out.forward(&h)
    }
}

// ---------------------------------------------------------------------------
// BasicTransformerBlock
// ---------------------------------------------------------------------------

/// A single transformer block with self-attention, cross-attention, and FFN.
///
/// ```text
/// forward(x, context):
///   x = self_attn(norm1(x)) + x        // self-attention
///   x = cross_attn(norm2(x), context) + x  // cross-attention
///   x = ff(norm3(x)) + x               // feed-forward
/// ```
pub struct BasicTransformerBlock<B: Backend> {
    norm1: LayerNorm<B>,
    self_attn: CrossAttention<B>,
    norm2: LayerNorm<B>,
    cross_attn: CrossAttention<B>,
    norm3: LayerNorm<B>,
    ff: FeedForward<B>,
}

impl<B: Backend> BasicTransformerBlock<B> {
    /// Create a new `BasicTransformerBlock`.
    pub fn new(
        norm1: LayerNorm<B>,
        self_attn: CrossAttention<B>,
        norm2: LayerNorm<B>,
        cross_attn: CrossAttention<B>,
        norm3: LayerNorm<B>,
        ff: FeedForward<B>,
    ) -> Self {
        Self {
            norm1,
            self_attn,
            norm2,
            cross_attn,
            norm3,
            ff,
        }
    }

    /// Forward pass.
    ///
    /// * `x` — shape `[B, seq_len, d_model]`
    /// * `context` — encoder hidden states, shape `[B, context_len, context_dim]`
    /// * returns — shape `[B, seq_len, d_model]`
    pub fn forward(&self, x: &Tensor<B>, context: &Tensor<B>) -> Result<Tensor<B>> {
        // Self-attention
        let residual = x.clone();
        let h = self.norm1.forward(x)?;
        let h = self.self_attn.forward(&h, &h)?;
        let x = (&h + &residual)?;

        // Cross-attention
        let residual = x.clone();
        let h = self.norm2.forward(&x)?;
        let h = self.cross_attn.forward(&h, context)?;
        let x = (&h + &residual)?;

        // Feed-forward
        let residual = x.clone();
        let h = self.norm3.forward(&x)?;
        let h = self.ff.forward(&h)?;
        &h + &residual
    }
}

// ---------------------------------------------------------------------------
// CrossAttention
// ---------------------------------------------------------------------------

/// Cross-attention (or self-attention when q_input == kv_input).
///
/// Unlike `MultiHeadAttention` from bocchi-core which takes a single input,
/// this module accepts separate inputs for Q vs K/V projections to support
/// cross-attention between the latent and the text encoder hidden states.
pub struct CrossAttention<B: Backend> {
    q_proj: Linear<B>,
    k_proj: Linear<B>,
    v_proj: Linear<B>,
    out_proj: Linear<B>,
    num_heads: usize,
    head_dim: usize,
}

impl<B: Backend> CrossAttention<B> {
    /// Create a new `CrossAttention` layer.
    ///
    /// * `q_proj` — query projection.
    /// * `k_proj` — key projection (may project from context_dim).
    /// * `v_proj` — value projection (may project from context_dim).
    /// * `out_proj` — output projection.
    /// * `num_heads` — number of attention heads.
    /// * `head_dim` — dimension per head.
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
    /// * `q_input` — shape `[B, q_seq, d_model]`
    /// * `kv_input` — shape `[B, kv_seq, context_dim]`
    ///   (for self-attention, pass the same tensor for both)
    /// * returns — shape `[B, q_seq, d_model]`
    pub fn forward(&self, q_input: &Tensor<B>, kv_input: &Tensor<B>) -> Result<Tensor<B>> {
        let q = self.q_proj.forward(q_input)?;
        let k = self.k_proj.forward(kv_input)?;
        let v = self.v_proj.forward(kv_input)?;
        let cfg = AttnConfig {
            num_heads: self.num_heads,
            head_dim: self.head_dim,
            causal: false,
            scale: None,
        };

        let mask_storage: Option<&B::Storage> = None;
        let attn_storage = q.backend().attention(
            q.storage(),
            q.shape(),
            k.storage(),
            k.shape(),
            v.storage(),
            v.shape(),
            mask_storage,
            &cfg,
            q.dtype(),
        )?;

        let attn_out = Tensor::from_storage(
            attn_storage,
            q.shape().clone(),
            q.dtype(),
            q.backend(),
        );

        self.out_proj.forward(&attn_out)
    }

    /// Return a reference to the Q projection.
    pub fn q_proj(&self) -> &Linear<B> {
        &self.q_proj
    }

    /// Return a reference to the K projection.
    pub fn k_proj(&self) -> &Linear<B> {
        &self.k_proj
    }

    /// Return a reference to the V projection.
    pub fn v_proj(&self) -> &Linear<B> {
        &self.v_proj
    }

    /// Return a reference to the output projection.
    pub fn out_proj(&self) -> &Linear<B> {
        &self.out_proj
    }
}

// ---------------------------------------------------------------------------
// Transformer2DModel (spatial transformer)
// ---------------------------------------------------------------------------

/// A spatial transformer that wraps a `BasicTransformerBlock`.
///
/// Reshapes spatial feature maps `[B, C, H, W]` to sequence form
/// `[B, H*W, C]`, runs the transformer block, and reshapes back.
pub struct Transformer2DModel<B: Backend> {
    norm: GroupNorm<B>,
    proj_in: Linear<B>,
    transformer_block: BasicTransformerBlock<B>,
    proj_out: Linear<B>,
}

impl<B: Backend> Transformer2DModel<B> {
    /// Create a new `Transformer2DModel`.
    ///
    /// * `norm` — GroupNorm applied before reshaping.
    /// * `proj_in` — Linear projection into the transformer.
    /// * `transformer_block` — The main transformer block.
    /// * `proj_out` — Linear projection out of the transformer.
    pub fn new(
        norm: GroupNorm<B>,
        proj_in: Linear<B>,
        transformer_block: BasicTransformerBlock<B>,
        proj_out: Linear<B>,
    ) -> Self {
        Self {
            norm,
            proj_in,
            transformer_block,
            proj_out,
        }
    }

    /// Forward pass.
    ///
    /// * `hidden_states` — shape `[B, C, H, W]`
    /// * `context` — encoder hidden states, shape `[B, context_len, context_dim]`
    /// * returns — shape `[B, C, H, W]`
    pub fn forward(
        &self,
        hidden_states: &Tensor<B>,
        context: &Tensor<B>,
    ) -> Result<Tensor<B>> {
        let residual = hidden_states.clone();
        let dims = hidden_states.shape().dims().to_vec();
        let (batch, channels, height, width) = (dims[0], dims[1], dims[2], dims[3]);

        // GroupNorm
        let h = self.norm.forward(hidden_states)?;

        // Reshape [B, C, H, W] -> [B, H*W, C]
        // First permute [B, C, H, W] -> [B, H, W, C] via transpose, then flatten spatial.
        // We use reshape: [B, C, H*W] then transpose(1,2) -> [B, H*W, C]
        let h = h.reshape(Shape::new(vec![batch, channels, height * width]))?;
        let h = h.transpose(1, 2)?; // [B, H*W, C]

        // Project in
        let h = self.proj_in.forward(&h)?;

        // Transformer block (self-attn + cross-attn + FFN)
        let h = self.transformer_block.forward(&h, context)?;

        // Project out
        let h = self.proj_out.forward(&h)?;

        // Reshape back: [B, H*W, C] -> [B, C, H, W]
        let h = h.transpose(1, 2)?; // [B, C, H*W]
        let h = h.reshape(Shape::new(vec![batch, channels, height, width]))?;

        // Residual connection
        let out = (&h + &residual)?;
        Ok(out)
    }
}

// ---------------------------------------------------------------------------
// Downsample2D / Upsample2D
// ---------------------------------------------------------------------------

/// Spatial downsampling via strided convolution.
pub struct Downsample2D<B: Backend> {
    conv: Conv2d<B>,
}

impl<B: Backend> Downsample2D<B> {
    /// Create a new downsampler.
    ///
    /// * `conv` — Conv2d with stride=2, kernel_size=3, padding=1.
    pub fn new(conv: Conv2d<B>) -> Self {
        Self { conv }
    }

    /// Downsample the input by a factor of 2.
    ///
    /// * `x` — shape `[B, C, H, W]`
    /// * returns — shape `[B, C, H/2, W/2]`
    pub fn forward(&self, x: &Tensor<B>) -> Result<Tensor<B>> {
        self.conv.forward_input(x)
    }
}

/// Spatial upsampling via nearest-neighbor interpolation followed by convolution.
pub struct Upsample2D<B: Backend> {
    conv: Conv2d<B>,
}

impl<B: Backend> Upsample2D<B> {
    /// Create a new upsampler.
    ///
    /// * `conv` — Conv2d with stride=1, kernel_size=3, padding=1.
    pub fn new(conv: Conv2d<B>) -> Self {
        Self { conv }
    }

    /// Upsample the input by a factor of 2 (nearest-neighbor + conv).
    ///
    /// * `x` — shape `[B, C, H, W]`
    /// * returns — shape `[B, C, 2*H, 2*W]`
    ///
    /// Note: nearest-neighbor interpolation is done via manual repeat; a proper
    /// backend `interpolate` op would be more efficient.
    pub fn forward(&self, x: &Tensor<B>) -> Result<Tensor<B>> {
        // Nearest-neighbor 2x upsample: repeat each spatial element.
        // This is a placeholder approach using backend ops.
        // A dedicated `interpolate_nearest` backend op would be preferred.
        let dims = x.shape().dims().to_vec();
        let (batch, channels, h, w) = (dims[0], dims[1], dims[2], dims[3]);

        // We approximate nearest-neighbor 2x by:
        // 1. Reshape [B, C, H, W] -> [B, C, H, 1, W, 1]
        // 2. Expand/repeat to [B, C, H, 2, W, 2]
        // 3. Reshape to [B, C, 2H, 2W]
        //
        // Since we don't have expand/repeat, we use the data directly.
        // For now, we do it via to_vec_f32 / from_vec as a fallback.
        let data = x.to_vec_f32()?;
        let new_h = h * 2;
        let new_w = w * 2;
        let mut upsampled = vec![0.0f32; batch * channels * new_h * new_w];

        for b in 0..batch {
            for c in 0..channels {
                for ih in 0..h {
                    for iw in 0..w {
                        let val = data[b * channels * h * w + c * h * w + ih * w + iw];
                        // Place into 2x2 block
                        for dh in 0..2 {
                            for dw in 0..2 {
                                let oh = ih * 2 + dh;
                                let ow = iw * 2 + dw;
                                upsampled[b * channels * new_h * new_w
                                    + c * new_h * new_w
                                    + oh * new_w
                                    + ow] = val;
                            }
                        }
                    }
                }
            }
        }

        let up_tensor = Tensor::from_vec(
            upsampled,
            Shape::new(vec![batch, channels, new_h, new_w]),
            x.backend(),
        )?;
        // Preserve input dtype (from_vec always creates f32)
        let up_tensor = up_tensor.to_dtype(x.dtype())?;
        self.conv.forward_input(&up_tensor)
    }
}

// ---------------------------------------------------------------------------
// CrossAttnDownBlock / DownBlock
// ---------------------------------------------------------------------------

/// A down block with ResNet blocks, Transformer2D cross-attention, and a
/// downsampler.
pub struct CrossAttnDownBlock<B: Backend> {
    resnets: Vec<ResnetBlock2D<B>>,
    attentions: Vec<Transformer2DModel<B>>,
    downsampler: Option<Downsample2D<B>>,
}

impl<B: Backend> CrossAttnDownBlock<B> {
    /// Create a new `CrossAttnDownBlock`.
    ///
    /// * `resnets` — ResNet blocks (typically 2 per block).
    /// * `attentions` — Transformer2D blocks (one per ResNet block).
    /// * `downsampler` — Optional strided-conv downsampler.
    pub fn new(
        resnets: Vec<ResnetBlock2D<B>>,
        attentions: Vec<Transformer2DModel<B>>,
        downsampler: Option<Downsample2D<B>>,
    ) -> Self {
        Self {
            resnets,
            attentions,
            downsampler,
        }
    }

    /// Forward pass, returning the output and all intermediate residuals
    /// (for skip connections consumed by up blocks).
    ///
    /// * `x` — shape `[B, C_in, H, W]`
    /// * `temb` — time embedding, shape `[B, temb_channels]`
    /// * `context` — encoder hidden states, shape `[B, seq_len, context_dim]`
    /// * returns — `(output, residuals)` where residuals is a `Vec` of tensors
    pub fn forward(
        &self,
        x: &Tensor<B>,
        temb: &Tensor<B>,
        context: &Tensor<B>,
    ) -> Result<(Tensor<B>, Vec<Tensor<B>>)> {
        let mut h = x.clone();
        let mut residuals = Vec::new();

        for (i, (resnet, attn)) in self.resnets.iter().zip(self.attentions.iter()).enumerate() {
            h = resnet.forward(&h, temb)?;
            h = attn.forward(&h, context)?;
            residuals.push(h.clone());
        }

        if let Some(downsampler) = &self.downsampler {
            h = downsampler.forward(&h)?;
            residuals.push(h.clone());
        }

        Ok((h, residuals))
    }
}

/// A down block with only ResNet blocks (no attention), plus an optional
/// downsampler.
pub struct DownBlock<B: Backend> {
    resnets: Vec<ResnetBlock2D<B>>,
    downsampler: Option<Downsample2D<B>>,
}

impl<B: Backend> DownBlock<B> {
    /// Create a new `DownBlock`.
    pub fn new(
        resnets: Vec<ResnetBlock2D<B>>,
        downsampler: Option<Downsample2D<B>>,
    ) -> Self {
        Self {
            resnets,
            downsampler,
        }
    }

    /// Forward pass, returning the output and all intermediate residuals.
    pub fn forward(
        &self,
        x: &Tensor<B>,
        temb: &Tensor<B>,
    ) -> Result<(Tensor<B>, Vec<Tensor<B>>)> {
        let mut h = x.clone();
        let mut residuals = Vec::new();

        for resnet in &self.resnets {
            h = resnet.forward(&h, temb)?;
            residuals.push(h.clone());
        }

        if let Some(downsampler) = &self.downsampler {
            h = downsampler.forward(&h)?;
            residuals.push(h.clone());
        }

        Ok((h, residuals))
    }
}

// ---------------------------------------------------------------------------
// CrossAttnUpBlock / UpBlock
// ---------------------------------------------------------------------------

/// An up block with ResNet blocks, Transformer2D cross-attention, and an
/// optional upsampler. Receives skip connections from the encoder.
pub struct CrossAttnUpBlock<B: Backend> {
    resnets: Vec<ResnetBlock2D<B>>,
    attentions: Vec<Transformer2DModel<B>>,
    upsampler: Option<Upsample2D<B>>,
}

impl<B: Backend> CrossAttnUpBlock<B> {
    /// Create a new `CrossAttnUpBlock`.
    ///
    /// * `resnets` — ResNet blocks (typically 3 per up block; first accepts
    ///   concatenated skip + input channels).
    /// * `attentions` — Transformer2D blocks (one per ResNet block).
    /// * `upsampler` — Optional upsampler.
    pub fn new(
        resnets: Vec<ResnetBlock2D<B>>,
        attentions: Vec<Transformer2DModel<B>>,
        upsampler: Option<Upsample2D<B>>,
    ) -> Self {
        Self {
            resnets,
            attentions,
            upsampler,
        }
    }

    /// Forward pass.
    ///
    /// * `x` — shape `[B, C, H, W]`
    /// * `temb` — time embedding, shape `[B, temb_channels]`
    /// * `context` — encoder hidden states, shape `[B, seq_len, context_dim]`
    /// * `skip_connections` — residual tensors from the corresponding down block,
    ///   consumed in reverse order (one per resnet).
    /// * returns — output tensor
    pub fn forward(
        &self,
        x: &Tensor<B>,
        temb: &Tensor<B>,
        context: &Tensor<B>,
        skip_connections: &[Tensor<B>],
    ) -> Result<Tensor<B>> {
        let mut h = x.clone();

        for (i, (resnet, attn)) in self.resnets.iter().zip(self.attentions.iter()).enumerate() {
            // Concatenate skip connection along the channel dimension
            let skip = &skip_connections[i];
            h = cat_tensors_dim1(&h, skip)?;
            h = resnet.forward(&h, temb)?;
            h = attn.forward(&h, context)?;
        }

        if let Some(upsampler) = &self.upsampler {
            h = upsampler.forward(&h)?;
        }

        Ok(h)
    }

    /// Number of ResNet blocks in this up block.
    pub fn resnets_len(&self) -> usize {
        self.resnets.len()
    }
}

/// An up block with only ResNet blocks (no attention), plus an optional
/// upsampler. Receives skip connections from the encoder.
pub struct UpBlock<B: Backend> {
    resnets: Vec<ResnetBlock2D<B>>,
    upsampler: Option<Upsample2D<B>>,
}

impl<B: Backend> UpBlock<B> {
    /// Create a new `UpBlock`.
    pub fn new(
        resnets: Vec<ResnetBlock2D<B>>,
        upsampler: Option<Upsample2D<B>>,
    ) -> Self {
        Self {
            resnets,
            upsampler,
        }
    }

    /// Forward pass.
    pub fn forward(
        &self,
        x: &Tensor<B>,
        temb: &Tensor<B>,
        skip_connections: &[Tensor<B>],
    ) -> Result<Tensor<B>> {
        let mut h = x.clone();

        for (i, resnet) in self.resnets.iter().enumerate() {
            let skip = &skip_connections[i];
            h = cat_tensors_dim1(&h, skip)?;
            h = resnet.forward(&h, temb)?;
        }

        if let Some(upsampler) = &self.upsampler {
            h = upsampler.forward(&h)?;
        }

        Ok(h)
    }

    /// Number of ResNet blocks in this up block.
    pub fn resnets_len(&self) -> usize {
        self.resnets.len()
    }
}

// ---------------------------------------------------------------------------
// UNetMidBlock
// ---------------------------------------------------------------------------

/// The middle block of the UNet: ResNet → Transformer2D → ResNet.
pub struct UNetMidBlock<B: Backend> {
    resnet1: ResnetBlock2D<B>,
    attention: Transformer2DModel<B>,
    resnet2: ResnetBlock2D<B>,
}

impl<B: Backend> UNetMidBlock<B> {
    /// Create a new `UNetMidBlock`.
    pub fn new(
        resnet1: ResnetBlock2D<B>,
        attention: Transformer2DModel<B>,
        resnet2: ResnetBlock2D<B>,
    ) -> Self {
        Self {
            resnet1,
            attention,
            resnet2,
        }
    }

    /// Forward pass.
    ///
    /// * `x` — shape `[B, C, H, W]`
    /// * `temb` — time embedding, shape `[B, temb_channels]`
    /// * `context` — encoder hidden states, shape `[B, seq_len, context_dim]`
    pub fn forward(
        &self,
        x: &Tensor<B>,
        temb: &Tensor<B>,
        context: &Tensor<B>,
    ) -> Result<Tensor<B>> {
        let h = self.resnet1.forward(x, temb)?;
        let h = self.attention.forward(&h, context)?;
        self.resnet2.forward(&h, temb)
    }
}

// ---------------------------------------------------------------------------
// TimeEmbedding
// ---------------------------------------------------------------------------

/// Timestep embedding MLP: sinusoidal encoding -> Linear -> SiLU -> Linear.
pub struct TimestepEmbedding<B: Backend> {
    linear_1: Linear<B>,
    linear_2: Linear<B>,
}

impl<B: Backend> TimestepEmbedding<B> {
    /// Create a new `TimestepEmbedding`.
    ///
    /// * `linear_1` — Linear(model_channels, time_embed_dim), e.g. Linear(320, 1280)
    /// * `linear_2` — Linear(time_embed_dim, time_embed_dim), e.g. Linear(1280, 1280)
    pub fn new(linear_1: Linear<B>, linear_2: Linear<B>) -> Self {
        Self { linear_1, linear_2 }
    }

    /// Forward pass.
    ///
    /// * `x` — sinusoidal embedding, shape `[B, model_channels]`
    /// * returns — shape `[B, time_embed_dim]`
    pub fn forward(&self, x: &Tensor<B>) -> Result<Tensor<B>> {
        let h = self.linear_1.forward(x)?;
        let h = h.silu()?;
        self.linear_2.forward(&h)
    }
}

// ---------------------------------------------------------------------------
// Enum wrappers for heterogeneous block storage
// ---------------------------------------------------------------------------

/// A down block is either a `CrossAttnDownBlock` or a plain `DownBlock`.
pub enum DownBlockType<B: Backend> {
    CrossAttn(CrossAttnDownBlock<B>),
    Plain(DownBlock<B>),
}

impl<B: Backend> DownBlockType<B> {
    /// Forward pass, dispatching to the appropriate variant.
    pub fn forward(
        &self,
        x: &Tensor<B>,
        temb: &Tensor<B>,
        context: &Tensor<B>,
    ) -> Result<(Tensor<B>, Vec<Tensor<B>>)> {
        match self {
            DownBlockType::CrossAttn(block) => block.forward(x, temb, context),
            DownBlockType::Plain(block) => block.forward(x, temb),
        }
    }
}

/// An up block is either a `CrossAttnUpBlock` or a plain `UpBlock`.
pub enum UpBlockType<B: Backend> {
    CrossAttn(CrossAttnUpBlock<B>),
    Plain(UpBlock<B>),
}

impl<B: Backend> UpBlockType<B> {
    /// Forward pass, dispatching to the appropriate variant.
    pub fn forward(
        &self,
        x: &Tensor<B>,
        temb: &Tensor<B>,
        context: &Tensor<B>,
        skip_connections: &[Tensor<B>],
    ) -> Result<Tensor<B>> {
        match self {
            UpBlockType::CrossAttn(block) => block.forward(x, temb, context, skip_connections),
            UpBlockType::Plain(block) => block.forward(x, temb, skip_connections),
        }
    }
}

// ---------------------------------------------------------------------------
// Utility functions
// ---------------------------------------------------------------------------

/// Concatenate two tensors along dimension 1 (channel dimension for NCHW).
///
/// Uses the backend `cat` operation.
fn cat_tensors_dim1<B: Backend>(a: &Tensor<B>, b: &Tensor<B>) -> Result<Tensor<B>> {
    let storages = [a.storage(), b.storage()];
    let shapes = [a.shape(), b.shape()];

    let out_storage = a.backend().cat(&storages, &shapes, 1, a.dtype())?;

    // Compute output shape: same as `a` but with channels summed.
    let a_dims = a.shape().dims();
    let b_dims = b.shape().dims();
    let mut out_dims = a_dims.to_vec();
    out_dims[1] = a_dims[1] + b_dims[1];
    let out_shape = Shape::new(out_dims);

    Ok(Tensor::from_storage(
        out_storage,
        out_shape,
        a.dtype(),
        a.backend(),
    ))
}

/// Broadcast-add a 4D tensor and a tensor with shape `[B, C, 1, 1]`.
///
/// Since the backend `add` requires matching shapes, we manually broadcast
/// the smaller tensor by repeating it across the spatial dimensions.
fn broadcast_add_4d<B: Backend>(x: &Tensor<B>, bias: &Tensor<B>) -> Result<Tensor<B>> {
    let x_dims = x.shape().dims();
    let bias_dims = bias.shape().dims();

    // If shapes already match, just add.
    if x_dims == bias_dims {
        return x + bias;
    }

    // Broadcast [B, C, 1, 1] to [B, C, H, W] via data manipulation.
    let (batch, channels, h, w) = (x_dims[0], x_dims[1], x_dims[2], x_dims[3]);
    debug_assert_eq!(bias_dims[0], batch);
    debug_assert_eq!(bias_dims[1], channels);
    debug_assert_eq!(bias_dims[2], 1);
    debug_assert_eq!(bias_dims[3], 1);

    let x_data = x.to_vec_f32()?;
    let bias_data = bias.to_vec_f32()?;
    let mut out = x_data;

    for b in 0..batch {
        for c in 0..channels {
            let bias_val = bias_data[b * channels + c];
            for spatial in 0..(h * w) {
                out[b * channels * h * w + c * h * w + spatial] += bias_val;
            }
        }
    }

    let result = Tensor::from_vec(out, x.shape().clone(), x.backend())?;
    // Preserve input dtype (from_vec always creates f32)
    result.to_dtype(x.dtype())
}

/// Compute sinusoidal timestep embedding.
///
/// * `timestep` — scalar diffusion timestep
/// * `dim` — embedding dimension (model_channels, e.g. 320)
/// * `backend` — the backend to create the tensor on
///
/// Returns a tensor of shape `[1, dim]`.
pub fn sinusoidal_embedding<B: Backend>(
    timestep: f64,
    dim: usize,
    backend: &B,
) -> Result<Tensor<B>> {
    let half_dim = dim / 2;
    let log_10000 = (10000.0f64).ln();

    let mut embedding = vec![0.0f32; dim];
    for i in 0..half_dim {
        let freq = (-log_10000 * (i as f64) / (half_dim as f64)).exp();
        let angle = timestep * freq;
        embedding[i] = angle.cos() as f32;
        embedding[i + half_dim] = angle.sin() as f32;
    }

    Tensor::from_vec(embedding, Shape::new(vec![1, dim]), backend)
}
