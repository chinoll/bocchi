//! VAE decoder for Stable Diffusion 1.5.
//!
//! Decodes 4-channel latent tensors (64x64 for 512x512 images) back to
//! 3-channel RGB pixel space. The architecture consists of:
//!
//! - A post-quantization convolution
//! - An input convolution
//! - A mid-block with ResNet blocks and self-attention
//! - A series of up-blocks that progressively increase spatial resolution
//! - A final normalization and output convolution

use std::path::Path;

use bocchi_core::backend::Conv2dConfig;
use bocchi_core::nn::{Conv2d, GroupNorm, Linear};
use bocchi_core::weights::SafeTensorsLoader;
use bocchi_core::{AttnConfig, Backend, BocchiError, DType, Result, Shape, Tensor};

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

/// Configuration for the VAE decoder.
#[derive(Debug, Clone)]
pub struct VaeConfig {
    /// Number of latent channels (input to the decoder).
    pub latent_channels: usize,
    /// Number of output channels (RGB = 3).
    pub out_channels: usize,
    /// Channel dimensions for each block level, from outermost to innermost.
    /// For SD1.5: [128, 256, 512, 512].
    pub block_out_channels: Vec<usize>,
    /// Number of ResNet layers per block (SD1.5 config says 2, but each
    /// up_block has layers_per_block + 1 = 3 resnets).
    pub layers_per_block: usize,
    /// Number of groups for GroupNorm layers.
    pub norm_num_groups: usize,
}

impl VaeConfig {
    /// Return the default SD1.5 VAE decoder configuration.
    pub fn sd15() -> Self {
        Self {
            latent_channels: 4,
            out_channels: 3,
            block_out_channels: vec![128, 256, 512, 512],
            layers_per_block: 2,
            norm_num_groups: 32,
        }
    }

    /// The number of resnets in each up_block.
    /// SD1.5 has layers_per_block + 1 = 3 resnets per up_block.
    fn num_resnets_per_block(&self) -> usize {
        self.layers_per_block + 1
    }
}

// ---------------------------------------------------------------------------
// ResnetBlock
// ---------------------------------------------------------------------------

/// A residual block used throughout the VAE decoder.
///
/// Consists of two GroupNorm + SiLU + Conv2d sequences, with an optional
/// skip (shortcut) convolution when input and output channel counts differ.
pub struct ResnetBlock<B: Backend> {
    norm1: GroupNorm<B>,
    conv1: Conv2d<B>,
    norm2: GroupNorm<B>,
    conv2: Conv2d<B>,
    /// 1x1 convolution applied to the residual path when in_channels != out_channels.
    conv_shortcut: Option<Conv2d<B>>,
}

impl<B: Backend> ResnetBlock<B> {
    /// Create a new `ResnetBlock`.
    pub fn new(
        norm1: GroupNorm<B>,
        conv1: Conv2d<B>,
        norm2: GroupNorm<B>,
        conv2: Conv2d<B>,
        conv_shortcut: Option<Conv2d<B>>,
    ) -> Self {
        Self {
            norm1,
            conv1,
            norm2,
            conv2,
            conv_shortcut,
        }
    }

    /// Forward pass through the residual block.
    ///
    /// ```text
    /// residual = x
    /// x = silu(norm1(x))
    /// x = conv1(x)
    /// x = silu(norm2(x))
    /// x = conv2(x)
    /// if conv_shortcut: residual = conv_shortcut(residual)
    /// return x + residual
    /// ```
    pub fn forward(&self, input: &Tensor<B>) -> Result<Tensor<B>> {
        use bocchi_core::nn::Module;

        let residual = input;

        // First norm + activation + conv
        let x = self.norm1.forward(input)?;
        let x = x.silu()?;
        let x = self.conv1.forward_input(&x)?;

        // Second norm + activation + conv
        let x = self.norm2.forward(&x)?;
        let x = x.silu()?;
        let x = self.conv2.forward_input(&x)?;

        // Skip connection
        let residual = match &self.conv_shortcut {
            Some(conv) => conv.forward_input(residual)?,
            None => residual.clone(),
        };

        (&x + &residual)
    }

    /// Return a reference to norm1.
    pub fn norm1(&self) -> &GroupNorm<B> {
        &self.norm1
    }

    /// Return a reference to conv1.
    pub fn conv1(&self) -> &Conv2d<B> {
        &self.conv1
    }

    /// Return a reference to norm2.
    pub fn norm2(&self) -> &GroupNorm<B> {
        &self.norm2
    }

    /// Return a reference to conv2.
    pub fn conv2(&self) -> &Conv2d<B> {
        &self.conv2
    }

    /// Return a reference to the optional shortcut convolution.
    pub fn conv_shortcut(&self) -> Option<&Conv2d<B>> {
        self.conv_shortcut.as_ref()
    }
}

// ---------------------------------------------------------------------------
// SelfAttention (for the mid-block)
// ---------------------------------------------------------------------------

/// Self-attention block used in the VAE mid-block.
///
/// Uses GroupNorm before projecting to Q, K, V, then applies single-head
/// attention and a final projection.
pub struct VaeAttention<B: Backend> {
    group_norm: GroupNorm<B>,
    query: Linear<B>,
    key: Linear<B>,
    value: Linear<B>,
    proj_attn: Linear<B>,
    channels: usize,
}

impl<B: Backend> VaeAttention<B> {
    /// Create a new `VaeAttention` block.
    pub fn new(
        group_norm: GroupNorm<B>,
        query: Linear<B>,
        key: Linear<B>,
        value: Linear<B>,
        proj_attn: Linear<B>,
        channels: usize,
    ) -> Self {
        Self {
            group_norm,
            query,
            key,
            value,
            proj_attn,
            channels,
        }
    }

    /// Forward pass through the self-attention block.
    ///
    /// Input shape: `[N, C, H, W]`
    /// Output shape: `[N, C, H, W]`
    ///
    /// Internally reshapes to `[N, C, H*W]`, transposes to `[N, H*W, C]`,
    /// applies Q/K/V projections and attention, then reshapes back.
    pub fn forward(&self, input: &Tensor<B>) -> Result<Tensor<B>> {
        use bocchi_core::nn::Module;

        let residual = input;
        let x = self.group_norm.forward(input)?;

        let dims = x.shape().dims().to_vec();
        let (batch, channels, height, width) = (dims[0], dims[1], dims[2], dims[3]);
        let seq_len = height * width;

        // Reshape [N, C, H, W] -> [N, C, H*W]
        let x = x.reshape(Shape::new(vec![batch, channels, seq_len]))?;
        // Transpose to [N, H*W, C]
        let x = x.transpose(1, 2)?;

        // Q, K, V projections: [N, H*W, C]
        let q = self.query.forward(&x)?;
        let k = self.key.forward(&x)?;
        let v = self.value.forward(&x)?;

        // Use backend attention op (cuBLAS + cuDNN softmax on CUDA)
        let cfg = AttnConfig {
            num_heads: 1,
            head_dim: self.channels,
            causal: false,
            scale: None,
        };
        let mask_storage: Option<&B::Storage> = None;
        let attn_storage = q.backend().attention(
            q.storage(), q.shape(),
            k.storage(), k.shape(),
            v.storage(), v.shape(),
            mask_storage, &cfg, q.dtype(),
        )?;
        let attn_output = Tensor::from_storage(
            attn_storage, q.shape().clone(), q.dtype(), q.backend(),
        );

        // Project output
        let attn_output = self.proj_attn.forward(&attn_output)?;

        // Reshape back: [N, H*W, C] -> [N, C, H*W] -> [N, C, H, W]
        let attn_output = attn_output.transpose(1, 2)?;
        let attn_output = attn_output.reshape(Shape::new(vec![batch, channels, height, width]))?;

        (&attn_output + residual)
    }

    /// Return a reference to the group norm.
    pub fn group_norm(&self) -> &GroupNorm<B> {
        &self.group_norm
    }
}

// ---------------------------------------------------------------------------
// Upsample2D
// ---------------------------------------------------------------------------

/// 2x nearest-neighbor upsampling followed by a 3x3 convolution.
pub struct Upsample2D<B: Backend> {
    conv: Conv2d<B>,
}

impl<B: Backend> Upsample2D<B> {
    /// Create a new `Upsample2D` block.
    pub fn new(conv: Conv2d<B>) -> Self {
        Self { conv }
    }

    /// Forward pass: upsample by 2x using nearest-neighbor interpolation,
    /// then apply a 3x3 convolution.
    ///
    /// Input shape: `[N, C, H, W]`
    /// Output shape: `[N, C, 2*H, 2*W]`
    pub fn forward(&self, input: &Tensor<B>) -> Result<Tensor<B>> {
        // Nearest-neighbor 2x upsampling
        let upsampled = nearest_upsample_2x(input)?;
        self.conv.forward_input(&upsampled)
    }

    /// Return a reference to the convolution.
    pub fn conv(&self) -> &Conv2d<B> {
        &self.conv
    }
}

/// Perform 2x nearest-neighbor upsampling on a 4D tensor `[N, C, H, W]`.
///
/// Each spatial pixel is replicated into a 2x2 block, producing output
/// shape `[N, C, 2*H, 2*W]`.
fn nearest_upsample_2x<B: Backend>(input: &Tensor<B>) -> Result<Tensor<B>> {
    let dims = input.shape().dims();
    if dims.len() != 4 {
        return Err(BocchiError::InvalidShape(
            "nearest_upsample_2x requires a 4D tensor [N, C, H, W]".into(),
        ));
    }
    let (n, c, h, w) = (dims[0], dims[1], dims[2], dims[3]);
    let new_h = h * 2;
    let new_w = w * 2;

    let data = input.to_vec_f32()?;
    let mut out = vec![0.0f32; n * c * new_h * new_w];

    for batch in 0..n {
        for ch in 0..c {
            for y in 0..h {
                for x in 0..w {
                    let val = data[batch * c * h * w + ch * h * w + y * w + x];
                    // Write to 2x2 block
                    let base = batch * c * new_h * new_w + ch * new_h * new_w;
                    out[base + (2 * y) * new_w + (2 * x)] = val;
                    out[base + (2 * y) * new_w + (2 * x + 1)] = val;
                    out[base + (2 * y + 1) * new_w + (2 * x)] = val;
                    out[base + (2 * y + 1) * new_w + (2 * x + 1)] = val;
                }
            }
        }
    }

    let result = Tensor::from_vec(out, Shape::new(vec![n, c, new_h, new_w]), input.backend())?;
    result.to_dtype(input.dtype())
}

// ---------------------------------------------------------------------------
// UpBlock
// ---------------------------------------------------------------------------

/// An up-sampling block consisting of several ResNet blocks and an optional
/// spatial upsampler.
pub struct UpBlock<B: Backend> {
    resnets: Vec<ResnetBlock<B>>,
    upsampler: Option<Upsample2D<B>>,
}

impl<B: Backend> UpBlock<B> {
    /// Create a new `UpBlock`.
    pub fn new(resnets: Vec<ResnetBlock<B>>, upsampler: Option<Upsample2D<B>>) -> Self {
        Self { resnets, upsampler }
    }

    /// Forward pass through all resnets then the optional upsampler.
    pub fn forward(&self, input: &Tensor<B>) -> Result<Tensor<B>> {
        let mut x = input.clone();
        for resnet in &self.resnets {
            x = resnet.forward(&x)?;
        }
        if let Some(upsampler) = &self.upsampler {
            x = upsampler.forward(&x)?;
        }
        Ok(x)
    }

    /// Return a reference to the resnets.
    pub fn resnets(&self) -> &[ResnetBlock<B>] {
        &self.resnets
    }

    /// Return a reference to the optional upsampler.
    pub fn upsampler(&self) -> Option<&Upsample2D<B>> {
        self.upsampler.as_ref()
    }
}

// ---------------------------------------------------------------------------
// MidBlock
// ---------------------------------------------------------------------------

/// The mid-block of the VAE decoder, consisting of ResNet blocks with
/// a self-attention layer between them.
pub struct MidBlock<B: Backend> {
    resnet1: ResnetBlock<B>,
    attention: VaeAttention<B>,
    resnet2: ResnetBlock<B>,
}

impl<B: Backend> MidBlock<B> {
    /// Create a new `MidBlock`.
    pub fn new(
        resnet1: ResnetBlock<B>,
        attention: VaeAttention<B>,
        resnet2: ResnetBlock<B>,
    ) -> Self {
        Self {
            resnet1,
            attention,
            resnet2,
        }
    }

    /// Forward pass: resnet1 -> attention -> resnet2.
    pub fn forward(&self, input: &Tensor<B>) -> Result<Tensor<B>> {
        let x = self.resnet1.forward(input)?;
        let x = self.attention.forward(&x)?;
        self.resnet2.forward(&x)
    }

    /// Return a reference to the first resnet.
    pub fn resnet1(&self) -> &ResnetBlock<B> {
        &self.resnet1
    }

    /// Return a reference to the attention block.
    pub fn attention(&self) -> &VaeAttention<B> {
        &self.attention
    }

    /// Return a reference to the second resnet.
    pub fn resnet2(&self) -> &ResnetBlock<B> {
        &self.resnet2
    }
}

// ---------------------------------------------------------------------------
// VaeDecoder
// ---------------------------------------------------------------------------

/// The full VAE decoder for Stable Diffusion 1.5.
///
/// Converts 4-channel latent tensors to 3-channel RGB images.
///
/// Architecture:
/// 1. `post_quant_conv`: 1x1 convolution on latent input
/// 2. `conv_in`: 3x3 convolution expanding to innermost channel count
/// 3. `mid_block`: ResNet + Attention + ResNet at the innermost resolution
/// 4. `up_blocks`: progressive upsampling blocks (processed in reverse order)
/// 5. `conv_norm_out` + SiLU + `conv_out`: final normalization and projection to RGB
pub struct VaeDecoder<B: Backend> {
    post_quant_conv: Conv2d<B>,
    conv_in: Conv2d<B>,
    mid_block: MidBlock<B>,
    up_blocks: Vec<UpBlock<B>>,
    conv_norm_out: GroupNorm<B>,
    conv_out: Conv2d<B>,
    config: VaeConfig,
}

impl<B: Backend> VaeDecoder<B> {
    /// Create a new `VaeDecoder` from pre-built components.
    pub fn new(
        post_quant_conv: Conv2d<B>,
        conv_in: Conv2d<B>,
        mid_block: MidBlock<B>,
        up_blocks: Vec<UpBlock<B>>,
        conv_norm_out: GroupNorm<B>,
        conv_out: Conv2d<B>,
        config: VaeConfig,
    ) -> Self {
        Self {
            post_quant_conv,
            conv_in,
            mid_block,
            up_blocks,
            conv_norm_out,
            conv_out,
            config,
        }
    }

    /// Decode a latent tensor to pixel space.
    ///
    /// Input: `[N, 4, H_latent, W_latent]` (e.g. `[1, 4, 64, 64]`)
    /// Output: `[N, 3, H_pixel, W_pixel]` (e.g. `[1, 3, 512, 512]`)
    ///
    /// The latent tensor is first scaled by `1 / 0.18215` (the SD1.5 scaling
    /// factor), then passed through the decoder network.
    pub fn forward(&self, latent: &Tensor<B>) -> Result<Tensor<B>> {
        use bocchi_core::nn::Module;

        // Scale latents
        let x = latent.mul_scalar(1.0 / 0.18215)?;

        // Post-quantization conv
        let x = self.post_quant_conv.forward_input(&x)?;

        // Input conv
        let x = self.conv_in.forward_input(&x)?;

        // Mid block
        let x = self.mid_block.forward(&x)?;

        // Up blocks are stored in processing order:
        // up_blocks[0] = weight idx 3 (512->512, upsample) -- first
        // up_blocks[3] = weight idx 0 (256->128, no upsample) -- last
        let mut x = x;
        for up_block in &self.up_blocks {
            x = up_block.forward(&x)?;
        }

        // Final norm + activation + conv
        let x = self.conv_norm_out.forward(&x)?;
        let x = x.silu()?;
        self.conv_out.forward_input(&x)
    }

    /// Load a VAE decoder from a safetensors file.
    ///
    /// Expects the standard SD1.5 VAE weight naming convention with prefixes
    /// like `decoder.conv_in.weight`, `post_quant_conv.weight`, etc.
    pub fn from_safetensors(
        path: &Path,
        backend: &B,
        config: VaeConfig,
        target_dtype: Option<DType>,
    ) -> Result<Self> {
        let loader = SafeTensorsLoader::open(path)?;
        Self::from_loader(&loader, backend, config, target_dtype)
    }

    /// Load a VAE decoder from an already-opened `SafeTensorsLoader`.
    pub fn from_loader(
        loader: &SafeTensorsLoader,
        backend: &B,
        config: VaeConfig,
        target_dtype: Option<DType>,
    ) -> Result<Self> {
        // Helper to load a tensor by name
        let load = |name: &str| -> Result<Tensor<B>> {
            let (storage, shape, dtype) = loader.load_tensor_as::<B>(name, backend, target_dtype)?;
            Ok(Tensor::from_storage(storage, shape, dtype, backend))
        };

        // post_quant_conv: Conv2d(4, 4, kernel_size=1)
        let post_quant_conv = load_conv2d(&load, "post_quant_conv", 0, 0)?;

        // decoder.conv_in: Conv2d(4, 512, kernel_size=3, padding=1)
        let conv_in = load_conv2d(&load, "decoder.conv_in", 1, 1)?;

        // Mid block
        let mid_block = load_mid_block(&load, &config, backend)?;

        // Up blocks: indexed 0..3 in the weight file
        // up_blocks[0] has the smallest channels (128), up_blocks[3] the largest (512)
        let num_blocks = config.block_out_channels.len();
        let mut up_blocks = Vec::with_capacity(num_blocks);

        // Channel configuration follows diffusers ordering:
        // up_blocks[0]: 512 -> 512 (upsample)
        // up_blocks[1]: 512 -> 512 (upsample)
        // up_blocks[2]: 512 -> 256 (upsample)
        // up_blocks[3]: 256 -> 128 (no upsample, final block)
        let reversed_channels: Vec<usize> = config.block_out_channels.iter().copied().rev().collect();

        for i in 0..num_blocks {
            let out_channels = reversed_channels[i];
            let prev_channels = if i == 0 {
                // First up_block takes input from mid_block (innermost channels)
                *config.block_out_channels.last().unwrap()
            } else {
                reversed_channels[i - 1]
            };

            let mut resnets = Vec::with_capacity(config.num_resnets_per_block());
            for j in 0..config.num_resnets_per_block() {
                let in_ch = if j == 0 { prev_channels } else { out_channels };
                let prefix = format!("decoder.up_blocks.{i}.resnets.{j}");
                let resnet = load_resnet_block(&load, &prefix, in_ch, out_channels, &config)?;
                resnets.push(resnet);
            }

            // All blocks except the last one have an upsampler
            let upsampler = if i < num_blocks - 1 {
                let up_prefix = format!("decoder.up_blocks.{i}.upsamplers.0.conv");
                Some(Upsample2D::new(load_conv2d(&load, &up_prefix, 1, 1)?))
            } else {
                None
            };

            up_blocks.push(UpBlock::new(resnets, upsampler));
        }

        // conv_norm_out: GroupNorm(32, 128)
        let conv_norm_out = load_group_norm(&load, "decoder.conv_norm_out", &config)?;

        // conv_out: Conv2d(128, 3, kernel_size=3, padding=1)
        let conv_out = load_conv2d(&load, "decoder.conv_out", 1, 1)?;

        Ok(Self::new(
            post_quant_conv,
            conv_in,
            mid_block,
            up_blocks,
            conv_norm_out,
            conv_out,
            config,
        ))
    }

    /// Return a reference to the configuration.
    pub fn config(&self) -> &VaeConfig {
        &self.config
    }

    /// Return a reference to the post-quantization convolution.
    pub fn post_quant_conv(&self) -> &Conv2d<B> {
        &self.post_quant_conv
    }

    /// Return a reference to the input convolution.
    pub fn conv_in(&self) -> &Conv2d<B> {
        &self.conv_in
    }

    /// Return a reference to the mid block.
    pub fn mid_block(&self) -> &MidBlock<B> {
        &self.mid_block
    }

    /// Return a reference to the up blocks.
    pub fn up_blocks(&self) -> &[UpBlock<B>] {
        &self.up_blocks
    }

    /// Return a reference to the output normalization.
    pub fn conv_norm_out(&self) -> &GroupNorm<B> {
        &self.conv_norm_out
    }

    /// Return a reference to the output convolution.
    pub fn conv_out(&self) -> &Conv2d<B> {
        &self.conv_out
    }
}

// ---------------------------------------------------------------------------
// Weight loading helpers
// ---------------------------------------------------------------------------

/// Load a Conv2d from weights with the given prefix and padding.
fn load_conv2d<B: Backend>(
    load: &impl Fn(&str) -> Result<Tensor<B>>,
    prefix: &str,
    padding_h: usize,
    padding_w: usize,
) -> Result<Conv2d<B>> {
    let weight = load(&format!("{prefix}.weight"))?;
    let bias = load(&format!("{prefix}.bias")).ok();

    let config = Conv2dConfig {
        stride: [1, 1],
        padding: [padding_h, padding_w],
        dilation: [1, 1],
        groups: 1,
    };

    Ok(Conv2d::new(weight, bias, config))
}

/// Load a GroupNorm from weights with the given prefix.
fn load_group_norm<B: Backend>(
    load: &impl Fn(&str) -> Result<Tensor<B>>,
    prefix: &str,
    config: &VaeConfig,
) -> Result<GroupNorm<B>> {
    let weight = load(&format!("{prefix}.weight"))?;
    let bias = load(&format!("{prefix}.bias"))?;
    Ok(GroupNorm::new(weight, bias, config.norm_num_groups, 1e-6))
}

/// Load a ResnetBlock from weights with the given prefix.
fn load_resnet_block<B: Backend>(
    load: &impl Fn(&str) -> Result<Tensor<B>>,
    prefix: &str,
    in_channels: usize,
    out_channels: usize,
    config: &VaeConfig,
) -> Result<ResnetBlock<B>> {
    let norm1 = load_group_norm(load, &format!("{prefix}.norm1"), config)?;
    let conv1 = load_conv2d(load, &format!("{prefix}.conv1"), 1, 1)?;
    let norm2 = load_group_norm(load, &format!("{prefix}.norm2"), config)?;
    let conv2 = load_conv2d(load, &format!("{prefix}.conv2"), 1, 1)?;

    let conv_shortcut = if in_channels != out_channels {
        Some(load_conv2d(load, &format!("{prefix}.conv_shortcut"), 0, 0)?)
    } else {
        None
    };

    Ok(ResnetBlock::new(norm1, conv1, norm2, conv2, conv_shortcut))
}

/// Load a Linear layer from weights with the given prefix.
fn load_linear<B: Backend>(
    load: &impl Fn(&str) -> Result<Tensor<B>>,
    prefix: &str,
) -> Result<Linear<B>> {
    let weight = load(&format!("{prefix}.weight"))?;
    let bias = load(&format!("{prefix}.bias")).ok();
    Ok(Linear::new(weight, bias))
}

/// Load the mid-block from weights.
fn load_mid_block<B: Backend>(
    load: &impl Fn(&str) -> Result<Tensor<B>>,
    config: &VaeConfig,
    _backend: &B,
) -> Result<MidBlock<B>> {
    let inner_channels = *config.block_out_channels.last().unwrap();

    // Mid-block resnets
    let resnet1 = load_resnet_block(
        load,
        "decoder.mid_block.resnets.0",
        inner_channels,
        inner_channels,
        config,
    )?;
    let resnet2 = load_resnet_block(
        load,
        "decoder.mid_block.resnets.1",
        inner_channels,
        inner_channels,
        config,
    )?;

    // Mid-block attention
    let attn_prefix = "decoder.mid_block.attentions.0";
    let group_norm = load_group_norm(load, &format!("{attn_prefix}.group_norm"), config)?;
    let query = load_linear(load, &format!("{attn_prefix}.query"))?;
    let key = load_linear(load, &format!("{attn_prefix}.key"))?;
    let value = load_linear(load, &format!("{attn_prefix}.value"))?;
    let proj_attn = load_linear(load, &format!("{attn_prefix}.proj_attn"))?;

    let attention = VaeAttention::new(group_norm, query, key, value, proj_attn, inner_channels);

    Ok(MidBlock::new(resnet1, attention, resnet2))
}

// ---------------------------------------------------------------------------
// Builder (for constructing decoders with dummy/custom tensors in tests)
// ---------------------------------------------------------------------------

/// Create a zero-initialized tensor with the given shape.
fn dummy_zeros<B: Backend>(backend: &B, shape: Vec<usize>) -> Result<Tensor<B>> {
    Tensor::zeros(Shape::new(shape), DType::F32, backend)
}

/// Create a zero-initialized Conv2d.
fn dummy_conv2d<B: Backend>(
    backend: &B,
    in_c: usize,
    out_c: usize,
    kernel: usize,
    padding: usize,
) -> Result<Conv2d<B>> {
    let weight = dummy_zeros(backend, vec![out_c, in_c, kernel, kernel])?;
    let bias = dummy_zeros(backend, vec![out_c])?;
    let cfg = Conv2dConfig {
        stride: [1, 1],
        padding: [padding, padding],
        dilation: [1, 1],
        groups: 1,
    };
    Ok(Conv2d::new(weight, Some(bias), cfg))
}

/// Create a zero-initialized GroupNorm.
fn dummy_group_norm<B: Backend>(
    backend: &B,
    channels: usize,
    num_groups: usize,
) -> Result<GroupNorm<B>> {
    let weight = dummy_zeros(backend, vec![channels])?;
    let bias = dummy_zeros(backend, vec![channels])?;
    Ok(GroupNorm::new(weight, bias, num_groups, 1e-6))
}

/// Create a zero-initialized Linear layer.
fn dummy_linear<B: Backend>(backend: &B, in_f: usize, out_f: usize) -> Result<Linear<B>> {
    let weight = dummy_zeros(backend, vec![out_f, in_f])?;
    let bias = dummy_zeros(backend, vec![out_f])?;
    Ok(Linear::new(weight, Some(bias)))
}

/// Create a zero-initialized ResnetBlock.
fn dummy_resnet<B: Backend>(
    backend: &B,
    in_c: usize,
    out_c: usize,
    num_groups: usize,
) -> Result<ResnetBlock<B>> {
    let norm1 = dummy_group_norm(backend, in_c, num_groups)?;
    let conv1 = dummy_conv2d(backend, in_c, out_c, 3, 1)?;
    let norm2 = dummy_group_norm(backend, out_c, num_groups)?;
    let conv2 = dummy_conv2d(backend, out_c, out_c, 3, 1)?;
    let conv_shortcut = if in_c != out_c {
        Some(dummy_conv2d(backend, in_c, out_c, 1, 0)?)
    } else {
        None
    };
    Ok(ResnetBlock::new(norm1, conv1, norm2, conv2, conv_shortcut))
}

/// Helper to build a `VaeDecoder` with zero-initialized tensors for testing.
///
/// This is useful for verifying the model structure without needing actual
/// pretrained weights.
pub fn build_dummy_decoder<B: Backend>(backend: &B, config: &VaeConfig) -> Result<VaeDecoder<B>> {
    let inner_ch = *config.block_out_channels.last().unwrap(); // 512
    let num_groups = config.norm_num_groups;

    // post_quant_conv: Conv2d(4, 4, 1x1)
    let post_quant_conv = dummy_conv2d(
        backend,
        config.latent_channels,
        config.latent_channels,
        1,
        0,
    )?;

    // conv_in: Conv2d(4, 512, 3x3, padding=1)
    let conv_in = dummy_conv2d(backend, config.latent_channels, inner_ch, 3, 1)?;

    // Mid block
    let mid_resnet1 = dummy_resnet(backend, inner_ch, inner_ch, num_groups)?;
    let mid_resnet2 = dummy_resnet(backend, inner_ch, inner_ch, num_groups)?;
    let mid_attention = VaeAttention::new(
        dummy_group_norm(backend, inner_ch, num_groups)?,
        dummy_linear(backend, inner_ch, inner_ch)?,
        dummy_linear(backend, inner_ch, inner_ch)?,
        dummy_linear(backend, inner_ch, inner_ch)?,
        dummy_linear(backend, inner_ch, inner_ch)?,
        inner_ch,
    );
    let mid_block = MidBlock::new(mid_resnet1, mid_attention, mid_resnet2);

    // Up blocks
    let num_blocks = config.block_out_channels.len();
    let reversed_channels: Vec<usize> = config.block_out_channels.iter().copied().rev().collect();
    let mut up_blocks = Vec::with_capacity(num_blocks);

    for block_idx in 0..num_blocks {
        let out_channels = reversed_channels[block_idx];
        let prev_channels = if block_idx == 0 {
            inner_ch
        } else {
            reversed_channels[block_idx - 1]
        };
        let weight_idx = num_blocks - 1 - block_idx;

        let mut resnets = Vec::with_capacity(config.num_resnets_per_block());
        for j in 0..config.num_resnets_per_block() {
            let in_ch = if j == 0 { prev_channels } else { out_channels };
            resnets.push(dummy_resnet(backend, in_ch, out_channels, num_groups)?);
        }

        let upsampler = if weight_idx > 0 {
            Some(Upsample2D::new(dummy_conv2d(
                backend,
                out_channels,
                out_channels,
                3,
                1,
            )?))
        } else {
            None
        };

        up_blocks.push(UpBlock::new(resnets, upsampler));
    }

    // conv_norm_out: GroupNorm(32, 128)
    let final_channels = config.block_out_channels[0]; // 128
    let conv_norm_out = dummy_group_norm(backend, final_channels, num_groups)?;

    // conv_out: Conv2d(128, 3, 3x3, padding=1)
    let conv_out = dummy_conv2d(backend, final_channels, config.out_channels, 3, 1)?;

    Ok(VaeDecoder::new(
        post_quant_conv,
        conv_in,
        mid_block,
        up_blocks,
        conv_norm_out,
        conv_out,
        config.clone(),
    ))
}
