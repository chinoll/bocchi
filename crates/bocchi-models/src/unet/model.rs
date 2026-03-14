//! UNet 2D conditional model — top-level model definition and weight loading.

use bocchi_core::backend::Backend;
use bocchi_core::nn::conv::Conv2d;
use bocchi_core::nn::linear::Linear;
use bocchi_core::nn::norm::{GroupNorm, LayerNorm};
use bocchi_core::nn::Module;
use bocchi_core::weights::SafeTensorsLoader;
use bocchi_core::{Conv2dConfig, DType, Result, Shape, Tensor};

use super::blocks::{
    sinusoidal_embedding, BasicTransformerBlock, CrossAttnDownBlock, CrossAttnUpBlock,
    CrossAttention, DownBlock, DownBlockType, Downsample2D, FeedForward, ResnetBlock2D,
    TimestepEmbedding, Transformer2DModel, UNetMidBlock, UpBlock, UpBlockType, Upsample2D,
};

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

/// Configuration for the UNet 2D conditional model.
#[derive(Debug, Clone)]
pub struct UNetConfig {
    /// Number of input channels (latent space channels).
    pub in_channels: usize,
    /// Number of output channels.
    pub out_channels: usize,
    /// Channel counts for each down-block level.
    pub block_out_channels: Vec<usize>,
    /// Cross-attention dimension (CLIP hidden size for SD1.5).
    pub cross_attention_dim: usize,
    /// Number of attention heads (or dimension per head depending on usage).
    pub attention_head_dim: usize,
    /// Number of ResNet blocks per down/up block level.
    pub layers_per_block: usize,
    /// Dimension of the time embedding MLP output. Typically 4 * model_channels.
    pub time_embed_dim: usize,
    /// Number of groups for GroupNorm layers.
    pub norm_num_groups: usize,
    /// Epsilon for normalization layers.
    pub norm_eps: f64,
}

impl UNetConfig {
    /// Standard Stable Diffusion 1.5 UNet configuration.
    pub fn sd15() -> Self {
        Self {
            in_channels: 4,
            out_channels: 4,
            block_out_channels: vec![320, 640, 1280, 1280],
            cross_attention_dim: 768,
            attention_head_dim: 8,
            layers_per_block: 2,
            time_embed_dim: 1280, // 4 * 320
            norm_num_groups: 32,
            norm_eps: 1e-6,
        }
    }

    /// The base model channel count (first element of `block_out_channels`).
    pub fn model_channels(&self) -> usize {
        self.block_out_channels[0]
    }
}

// ---------------------------------------------------------------------------
// UNet2DConditionModel
// ---------------------------------------------------------------------------

/// The UNet noise prediction model for Stable Diffusion 1.5.
///
/// Architecture overview:
/// ```text
/// conv_in -> down_blocks -> mid_block -> up_blocks -> conv_norm_out -> conv_out
/// ```
///
/// Down blocks produce skip-connection residuals that are consumed by up blocks
/// in reverse order.
pub struct UNet2DConditionModel<B: Backend> {
    config: UNetConfig,
    /// Initial convolution: Conv2d(in_channels, model_channels, 3, padding=1)
    conv_in: Conv2d<B>,
    /// Timestep embedding MLP
    time_embedding: TimestepEmbedding<B>,
    /// Encoder (down-sampling) blocks
    down_blocks: Vec<DownBlockType<B>>,
    /// Bottleneck block
    mid_block: UNetMidBlock<B>,
    /// Decoder (up-sampling) blocks
    up_blocks: Vec<UpBlockType<B>>,
    /// Final GroupNorm
    conv_norm_out: GroupNorm<B>,
    /// Final convolution: Conv2d(model_channels, out_channels, 3, padding=1)
    conv_out: Conv2d<B>,
}

impl<B: Backend> UNet2DConditionModel<B> {
    /// Create a new `UNet2DConditionModel` from pre-built components.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        config: UNetConfig,
        conv_in: Conv2d<B>,
        time_embedding: TimestepEmbedding<B>,
        down_blocks: Vec<DownBlockType<B>>,
        mid_block: UNetMidBlock<B>,
        up_blocks: Vec<UpBlockType<B>>,
        conv_norm_out: GroupNorm<B>,
        conv_out: Conv2d<B>,
    ) -> Self {
        Self {
            config,
            conv_in,
            time_embedding,
            down_blocks,
            mid_block,
            up_blocks,
            conv_norm_out,
            conv_out,
        }
    }

    /// Return a reference to the model configuration.
    pub fn config(&self) -> &UNetConfig {
        &self.config
    }

    /// Run the UNet forward pass (noise prediction).
    ///
    /// * `sample` — noisy latent, shape `[B, 4, H, W]`
    /// * `timestep` — current diffusion timestep (scalar)
    /// * `encoder_hidden_states` — text encoder output, shape `[B, seq_len, 768]`
    /// * returns — predicted noise, shape `[B, 4, H, W]`
    pub fn forward(
        &self,
        sample: &Tensor<B>,
        timestep: f64,
        encoder_hidden_states: &Tensor<B>,
    ) -> Result<Tensor<B>> {
        // 1. Compute time embedding
        let t_emb = sinusoidal_embedding(
            timestep,
            self.config.model_channels(),
            sample.backend(),
        )?;
        let t_emb = self.time_embedding.forward(&t_emb)?;

        // 2. Initial convolution
        let mut h = self.conv_in.forward_input(sample)?;

        // 3. Down blocks — collect all skip-connection residuals
        let mut all_residuals: Vec<Tensor<B>> = Vec::new();
        // The initial conv output is itself a residual
        all_residuals.push(h.clone());

        for (bi, down_block) in self.down_blocks.iter().enumerate() {
            let (out, residuals) = down_block.forward(&h, &t_emb, encoder_hidden_states)?;
            h = out;
            all_residuals.extend(residuals);
        }

        // 4. Mid block
        h = self.mid_block.forward(&h, &t_emb, encoder_hidden_states)?;

        // 5. Up blocks — consume residuals in reverse
        for (ui, up_block) in self.up_blocks.iter().enumerate() {
            // Each up block consumes `layers_per_block + 1` residuals (or
            // `layers_per_block` if no downsampler was present in the
            // corresponding down block). We pop from the end.
            let n_residuals = match up_block {
                UpBlockType::CrossAttn(b) => b.resnets_len(),
                UpBlockType::Plain(b) => b.resnets_len(),
            };
            let split_at = all_residuals.len().saturating_sub(n_residuals);
            // drain(split_at..) gets the tail in forward order; .rev() puts them
            // in reverse order (most-recent first), matching PyTorch's pop-from-end
            // consumption order.
            let skip_connections: Vec<Tensor<B>> =
                all_residuals.drain(split_at..).rev().collect();

            h = up_block.forward(&h, &t_emb, encoder_hidden_states, &skip_connections)?;
        }

        // 6. Final normalization and convolution
        h = self.conv_norm_out.forward(&h)?;
        h = h.silu()?;
        h = self.conv_out.forward_input(&h)?;

        Ok(h)
    }

    /// Load the UNet model from a SafeTensors file.
    ///
    /// This constructs all sub-modules by loading named tensors from the file
    /// and assembling them according to the SD1.5 UNet architecture.
    pub fn from_safetensors(
        loader: &SafeTensorsLoader,
        config: UNetConfig,
        backend: &B,
        target_dtype: Option<DType>,
    ) -> Result<Self> {
        let load = |name: &str| -> Result<Tensor<B>> {
            let (storage, shape, dtype) = loader.load_tensor_as(name, backend, target_dtype)?;
            Ok(Tensor::from_storage(storage, shape, dtype, backend))
        };

        // --- conv_in ---
        let conv_in = Conv2d::new(
            load("conv_in.weight")?,
            Some(load("conv_in.bias")?),
            Conv2dConfig {
                padding: [1, 1],
                ..Default::default()
            },
        );

        // --- time_embedding ---
        let time_embedding = TimestepEmbedding::new(
            Linear::new(
                load("time_embedding.linear_1.weight")?,
                Some(load("time_embedding.linear_1.bias")?),
            ),
            Linear::new(
                load("time_embedding.linear_2.weight")?,
                Some(load("time_embedding.linear_2.bias")?),
            ),
        );

        // --- down blocks ---
        let mut down_blocks: Vec<DownBlockType<B>> = Vec::new();

        // Block 0: CrossAttnDownBlock(320 -> 320)
        down_blocks.push(DownBlockType::CrossAttn(load_cross_attn_down_block(
            loader, backend, &config, "down_blocks.0", 320, 320, true, target_dtype,
        )?));

        // Block 1: CrossAttnDownBlock(320 -> 640)
        down_blocks.push(DownBlockType::CrossAttn(load_cross_attn_down_block(
            loader, backend, &config, "down_blocks.1", 320, 640, true, target_dtype,
        )?));

        // Block 2: CrossAttnDownBlock(640 -> 1280)
        down_blocks.push(DownBlockType::CrossAttn(load_cross_attn_down_block(
            loader, backend, &config, "down_blocks.2", 640, 1280, true, target_dtype,
        )?));

        // Block 3: DownBlock(1280 -> 1280, no attention, no downsampler)
        down_blocks.push(DownBlockType::Plain(load_down_block(
            loader, backend, &config, "down_blocks.3", 1280, 1280, false, target_dtype,
        )?));

        // --- mid block ---
        let mid_block = load_mid_block(loader, backend, &config, "mid_block", target_dtype)?;

        // --- up blocks ---
        let mut up_blocks: Vec<UpBlockType<B>> = Vec::new();

        // Block 0: UpBlock(2560 -> 1280, no attention)
        up_blocks.push(UpBlockType::Plain(load_up_block(
            loader,
            backend,
            &config,
            "up_blocks.0",
            &[2560, 2560, 2560],
            1280,
            true,
            target_dtype,
        )?));

        // Block 1: CrossAttnUpBlock(2560 -> 1280)
        up_blocks.push(UpBlockType::CrossAttn(load_cross_attn_up_block(
            loader,
            backend,
            &config,
            "up_blocks.1",
            &[2560, 2560, 1920],
            1280,
            true,
            target_dtype,
        )?));

        // Block 2: CrossAttnUpBlock(1920 -> 640)
        up_blocks.push(UpBlockType::CrossAttn(load_cross_attn_up_block(
            loader,
            backend,
            &config,
            "up_blocks.2",
            &[1920, 1280, 960],
            640,
            true,
            target_dtype,
        )?));

        // Block 3: CrossAttnUpBlock(960 -> 320, no upsampler)
        up_blocks.push(UpBlockType::CrossAttn(load_cross_attn_up_block(
            loader,
            backend,
            &config,
            "up_blocks.3",
            &[960, 640, 640],
            320,
            false,
            target_dtype,
        )?));

        // --- conv_norm_out ---
        let conv_norm_out = GroupNorm::new(
            load("conv_norm_out.weight")?,
            load("conv_norm_out.bias")?,
            config.norm_num_groups,
            config.norm_eps,
        );

        // --- conv_out ---
        let conv_out = Conv2d::new(
            load("conv_out.weight")?,
            Some(load("conv_out.bias")?),
            Conv2dConfig {
                padding: [1, 1],
                ..Default::default()
            },
        );

        Ok(Self::new(
            config,
            conv_in,
            time_embedding,
            down_blocks,
            mid_block,
            up_blocks,
            conv_norm_out,
            conv_out,
        ))
    }
}


// ---------------------------------------------------------------------------
// Weight loading helpers
// ---------------------------------------------------------------------------

/// Load a Linear layer from the safetensors file.
fn load_linear<B: Backend>(
    loader: &SafeTensorsLoader,
    backend: &B,
    prefix: &str,
    target_dtype: Option<DType>,
) -> Result<Linear<B>> {
    let load = |name: &str| -> Result<Tensor<B>> {
        let (storage, shape, dtype) = loader.load_tensor_as(name, backend, target_dtype)?;
        Ok(Tensor::from_storage(storage, shape, dtype, backend))
    };

    let weight = load(&format!("{prefix}.weight"))?;
    let bias_name = format!("{prefix}.bias");
    let bias = load(&bias_name).ok();
    Ok(Linear::new(weight, bias))
}

/// Load a Linear layer, squeezing 4D [out, in, 1, 1] conv weights to 2D [out, in].
///
/// In diffusers, `proj_in`/`proj_out` of `Transformer2DModel` are stored as
/// 1x1 Conv2d weights but used as linear projections.
fn load_linear_squeeze<B: Backend>(
    loader: &SafeTensorsLoader,
    backend: &B,
    prefix: &str,
    target_dtype: Option<DType>,
) -> Result<Linear<B>> {
    let load = |name: &str| -> Result<Tensor<B>> {
        let (storage, shape, dtype) = loader.load_tensor_as(name, backend, target_dtype)?;
        Ok(Tensor::from_storage(storage, shape, dtype, backend))
    };

    let weight = load(&format!("{prefix}.weight"))?;
    let weight = if weight.shape().dims().len() == 4 {
        let dims = weight.shape().dims();
        weight.reshape(Shape::new(vec![dims[0], dims[1]]))?
    } else {
        weight
    };
    let bias = load(&format!("{prefix}.bias")).ok();
    Ok(Linear::new(weight, bias))
}

/// Load a Conv2d layer from the safetensors file.
fn load_conv2d<B: Backend>(
    loader: &SafeTensorsLoader,
    backend: &B,
    prefix: &str,
    config: Conv2dConfig,
    target_dtype: Option<DType>,
) -> Result<Conv2d<B>> {
    let load = |name: &str| -> Result<Tensor<B>> {
        let (storage, shape, dtype) = loader.load_tensor_as(name, backend, target_dtype)?;
        Ok(Tensor::from_storage(storage, shape, dtype, backend))
    };

    let weight = load(&format!("{prefix}.weight"))?;
    let bias = load(&format!("{prefix}.bias")).ok();
    Ok(Conv2d::new(weight, bias, config))
}

/// Load a GroupNorm layer from the safetensors file.
fn load_group_norm<B: Backend>(
    loader: &SafeTensorsLoader,
    backend: &B,
    prefix: &str,
    num_groups: usize,
    eps: f64,
    target_dtype: Option<DType>,
) -> Result<GroupNorm<B>> {
    let load = |name: &str| -> Result<Tensor<B>> {
        let (storage, shape, dtype) = loader.load_tensor_as(name, backend, target_dtype)?;
        Ok(Tensor::from_storage(storage, shape, dtype, backend))
    };

    Ok(GroupNorm::new(
        load(&format!("{prefix}.weight"))?,
        load(&format!("{prefix}.bias"))?,
        num_groups,
        eps,
    ))
}

/// Load a LayerNorm layer from the safetensors file.
fn load_layer_norm<B: Backend>(
    loader: &SafeTensorsLoader,
    backend: &B,
    prefix: &str,
    eps: f64,
    target_dtype: Option<DType>,
) -> Result<LayerNorm<B>> {
    let load = |name: &str| -> Result<Tensor<B>> {
        let (storage, shape, dtype) = loader.load_tensor_as(name, backend, target_dtype)?;
        Ok(Tensor::from_storage(storage, shape, dtype, backend))
    };

    Ok(LayerNorm::new(
        load(&format!("{prefix}.weight"))?,
        load(&format!("{prefix}.bias"))?,
        eps,
    ))
}

/// Load a CrossAttention module.
fn load_cross_attention<B: Backend>(
    loader: &SafeTensorsLoader,
    backend: &B,
    prefix: &str,
    num_heads: usize,
    head_dim: usize,
    target_dtype: Option<DType>,
) -> Result<CrossAttention<B>> {
    Ok(CrossAttention::new(
        load_linear(loader, backend, &format!("{prefix}.to_q"), target_dtype)?,
        load_linear(loader, backend, &format!("{prefix}.to_k"), target_dtype)?,
        load_linear(loader, backend, &format!("{prefix}.to_v"), target_dtype)?,
        load_linear(loader, backend, &format!("{prefix}.to_out.0"), target_dtype)?,
        num_heads,
        head_dim,
    ))
}

/// Load a FeedForward (GEGLU) module.
fn load_feed_forward<B: Backend>(
    loader: &SafeTensorsLoader,
    backend: &B,
    prefix: &str,
    target_dtype: Option<DType>,
) -> Result<FeedForward<B>> {
    Ok(FeedForward::new(
        load_linear(loader, backend, &format!("{prefix}.net.0.proj"), target_dtype)?,
        load_linear(loader, backend, &format!("{prefix}.net.2"), target_dtype)?,
    ))
}

/// Load a BasicTransformerBlock.
fn load_basic_transformer_block<B: Backend>(
    loader: &SafeTensorsLoader,
    backend: &B,
    config: &UNetConfig,
    prefix: &str,
    channels: usize,
    target_dtype: Option<DType>,
) -> Result<BasicTransformerBlock<B>> {
    // In SD1.5, attention_head_dim is the number of attention heads (not the dim per head).
    // Example: channels=320, attention_head_dim=8 → 8 heads, head_dim=40
    let num_heads = config.attention_head_dim;
    let head_dim = channels / config.attention_head_dim;

    Ok(BasicTransformerBlock::new(
        load_layer_norm(loader, backend, &format!("{prefix}.norm1"), config.norm_eps, target_dtype)?,
        load_cross_attention(
            loader,
            backend,
            &format!("{prefix}.attn1"),
            num_heads,
            head_dim,
            target_dtype,
        )?,
        load_layer_norm(loader, backend, &format!("{prefix}.norm2"), config.norm_eps, target_dtype)?,
        load_cross_attention(
            loader,
            backend,
            &format!("{prefix}.attn2"),
            num_heads,
            head_dim,
            target_dtype,
        )?,
        load_layer_norm(loader, backend, &format!("{prefix}.norm3"), config.norm_eps, target_dtype)?,
        load_feed_forward(loader, backend, &format!("{prefix}.ff"), target_dtype)?,
    ))
}

/// Load a Transformer2DModel.
fn load_transformer_2d<B: Backend>(
    loader: &SafeTensorsLoader,
    backend: &B,
    config: &UNetConfig,
    prefix: &str,
    channels: usize,
    target_dtype: Option<DType>,
) -> Result<Transformer2DModel<B>> {
    Ok(Transformer2DModel::new(
        load_group_norm(
            loader,
            backend,
            &format!("{prefix}.norm"),
            config.norm_num_groups,
            config.norm_eps,
            target_dtype,
        )?,
        load_linear_squeeze(loader, backend, &format!("{prefix}.proj_in"), target_dtype)?,
        load_basic_transformer_block(
            loader,
            backend,
            config,
            &format!("{prefix}.transformer_blocks.0"),
            channels,
            target_dtype,
        )?,
        load_linear_squeeze(loader, backend, &format!("{prefix}.proj_out"), target_dtype)?,
    ))
}

/// Load a ResnetBlock2D.
fn load_resnet_block<B: Backend>(
    loader: &SafeTensorsLoader,
    backend: &B,
    config: &UNetConfig,
    prefix: &str,
    in_channels: usize,
    out_channels: usize,
    target_dtype: Option<DType>,
) -> Result<ResnetBlock2D<B>> {
    let norm1 = load_group_norm(
        loader,
        backend,
        &format!("{prefix}.norm1"),
        config.norm_num_groups,
        config.norm_eps,
        target_dtype,
    )?;
    let conv1 = load_conv2d(
        loader,
        backend,
        &format!("{prefix}.conv1"),
        Conv2dConfig {
            padding: [1, 1],
            ..Default::default()
        },
        target_dtype,
    )?;
    let time_emb_proj = load_linear(loader, backend, &format!("{prefix}.time_emb_proj"), target_dtype)?;
    let norm2 = load_group_norm(
        loader,
        backend,
        &format!("{prefix}.norm2"),
        config.norm_num_groups,
        config.norm_eps,
        target_dtype,
    )?;
    let conv2 = load_conv2d(
        loader,
        backend,
        &format!("{prefix}.conv2"),
        Conv2dConfig {
            padding: [1, 1],
            ..Default::default()
        },
        target_dtype,
    )?;

    let skip_conv = if in_channels != out_channels {
        Some(load_conv2d(
            loader,
            backend,
            &format!("{prefix}.conv_shortcut"),
            Conv2dConfig::default(), // 1x1 conv, no padding
            target_dtype,
        )?)
    } else {
        None
    };

    Ok(ResnetBlock2D::new(
        norm1, conv1, time_emb_proj, norm2, conv2, skip_conv,
    ))
}

/// Load a CrossAttnDownBlock.
fn load_cross_attn_down_block<B: Backend>(
    loader: &SafeTensorsLoader,
    backend: &B,
    config: &UNetConfig,
    prefix: &str,
    in_channels: usize,
    out_channels: usize,
    has_downsampler: bool,
    target_dtype: Option<DType>,
) -> Result<CrossAttnDownBlock<B>> {
    let mut resnets = Vec::new();
    let mut attentions = Vec::new();

    for i in 0..config.layers_per_block {
        let resnet_in = if i == 0 { in_channels } else { out_channels };
        resnets.push(load_resnet_block(
            loader,
            backend,
            config,
            &format!("{prefix}.resnets.{i}"),
            resnet_in,
            out_channels,
            target_dtype,
        )?);
        attentions.push(load_transformer_2d(
            loader,
            backend,
            config,
            &format!("{prefix}.attentions.{i}"),
            out_channels,
            target_dtype,
        )?);
    }

    let downsampler = if has_downsampler {
        Some(Downsample2D::new(load_conv2d(
            loader,
            backend,
            &format!("{prefix}.downsamplers.0.conv"),
            Conv2dConfig {
                stride: [2, 2],
                padding: [1, 1],
                ..Default::default()
            },
            target_dtype,
        )?))
    } else {
        None
    };

    Ok(CrossAttnDownBlock::new(resnets, attentions, downsampler))
}

/// Load a DownBlock (no attention).
fn load_down_block<B: Backend>(
    loader: &SafeTensorsLoader,
    backend: &B,
    config: &UNetConfig,
    prefix: &str,
    in_channels: usize,
    out_channels: usize,
    has_downsampler: bool,
    target_dtype: Option<DType>,
) -> Result<DownBlock<B>> {
    let mut resnets = Vec::new();

    for i in 0..config.layers_per_block {
        let resnet_in = if i == 0 { in_channels } else { out_channels };
        resnets.push(load_resnet_block(
            loader,
            backend,
            config,
            &format!("{prefix}.resnets.{i}"),
            resnet_in,
            out_channels,
            target_dtype,
        )?);
    }

    let downsampler = if has_downsampler {
        Some(Downsample2D::new(load_conv2d(
            loader,
            backend,
            &format!("{prefix}.downsamplers.0.conv"),
            Conv2dConfig {
                stride: [2, 2],
                padding: [1, 1],
                ..Default::default()
            },
            target_dtype,
        )?))
    } else {
        None
    };

    Ok(DownBlock::new(resnets, downsampler))
}

/// Load the UNetMidBlock.
fn load_mid_block<B: Backend>(
    loader: &SafeTensorsLoader,
    backend: &B,
    config: &UNetConfig,
    prefix: &str,
    target_dtype: Option<DType>,
) -> Result<UNetMidBlock<B>> {
    let mid_channels = *config.block_out_channels.last().unwrap();

    let resnet1 = load_resnet_block(
        loader,
        backend,
        config,
        &format!("{prefix}.resnets.0"),
        mid_channels,
        mid_channels,
        target_dtype,
    )?;
    let attention = load_transformer_2d(
        loader,
        backend,
        config,
        &format!("{prefix}.attentions.0"),
        mid_channels,
        target_dtype,
    )?;
    let resnet2 = load_resnet_block(
        loader,
        backend,
        config,
        &format!("{prefix}.resnets.1"),
        mid_channels,
        mid_channels,
        target_dtype,
    )?;

    Ok(UNetMidBlock::new(resnet1, attention, resnet2))
}

/// Load a CrossAttnUpBlock.
///
/// * `resnet_in_channels` — per-resnet input channels (after skip concat),
///   e.g. `[2560, 2560, 1920]` for 3 resnets.
/// * `out_channels` — output channels for all resnets in this block.
fn load_cross_attn_up_block<B: Backend>(
    loader: &SafeTensorsLoader,
    backend: &B,
    config: &UNetConfig,
    prefix: &str,
    resnet_in_channels: &[usize],
    out_channels: usize,
    has_upsampler: bool,
    target_dtype: Option<DType>,
) -> Result<CrossAttnUpBlock<B>> {
    let n = resnet_in_channels.len();
    let mut resnets = Vec::new();
    let mut attentions = Vec::new();

    for i in 0..n {
        resnets.push(load_resnet_block(
            loader,
            backend,
            config,
            &format!("{prefix}.resnets.{i}"),
            resnet_in_channels[i],
            out_channels,
            target_dtype,
        )?);
        attentions.push(load_transformer_2d(
            loader,
            backend,
            config,
            &format!("{prefix}.attentions.{i}"),
            out_channels,
            target_dtype,
        )?);
    }

    let upsampler = if has_upsampler {
        Some(Upsample2D::new(load_conv2d(
            loader,
            backend,
            &format!("{prefix}.upsamplers.0.conv"),
            Conv2dConfig {
                padding: [1, 1],
                ..Default::default()
            },
            target_dtype,
        )?))
    } else {
        None
    };

    Ok(CrossAttnUpBlock::new(resnets, attentions, upsampler))
}

/// Load an UpBlock (no attention).
fn load_up_block<B: Backend>(
    loader: &SafeTensorsLoader,
    backend: &B,
    config: &UNetConfig,
    prefix: &str,
    resnet_in_channels: &[usize],
    out_channels: usize,
    has_upsampler: bool,
    target_dtype: Option<DType>,
) -> Result<UpBlock<B>> {
    let n = resnet_in_channels.len();
    let mut resnets = Vec::new();

    for i in 0..n {
        resnets.push(load_resnet_block(
            loader,
            backend,
            config,
            &format!("{prefix}.resnets.{i}"),
            resnet_in_channels[i],
            out_channels,
            target_dtype,
        )?);
    }

    let upsampler = if has_upsampler {
        Some(Upsample2D::new(load_conv2d(
            loader,
            backend,
            &format!("{prefix}.upsamplers.0.conv"),
            Conv2dConfig {
                padding: [1, 1],
                ..Default::default()
            },
            target_dtype,
        )?))
    } else {
        None
    };

    Ok(UpBlock::new(resnets, upsampler))
}
