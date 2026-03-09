use bocchi_core::{Backend, Result};
use bocchi_core::tensor::Tensor;

/// Configuration for MMDiT (SD3).
#[derive(Debug, Clone)]
pub struct MMDiTConfig {
    pub hidden_size: usize,
    pub num_heads: usize,
    pub num_layers: usize,
    pub patch_size: usize,
    pub in_channels: usize,
    pub out_channels: usize,
    pub context_dim: usize,    // text encoder output dim
    pub pooled_dim: usize,     // pooled text embedding dim
    pub num_joint_layers: usize,  // layers with joint attention
    pub num_context_layers: usize, // layers with cross-attention only
}

impl MMDiTConfig {
    /// SD3 Medium defaults.
    pub fn sd3_medium() -> Self {
        Self {
            hidden_size: 1536,
            num_heads: 24,
            num_layers: 24,
            patch_size: 2,
            in_channels: 16,
            out_channels: 16,
            context_dim: 4096,
            pooled_dim: 2048,
            num_joint_layers: 24,
            num_context_layers: 0,
        }
    }
}

/// MMDiT model (SD3).
///
/// Uses joint attention between text tokens and image patch tokens.
/// This is a structural scaffold — actual forward pass requires a real backend.
pub struct MMDiTModel<B: Backend> {
    config: MMDiTConfig,
    _phantom: std::marker::PhantomData<B>,
}

impl<B: Backend> MMDiTModel<B> {
    pub fn new(config: MMDiTConfig) -> Self {
        Self {
            config,
            _phantom: std::marker::PhantomData,
        }
    }

    pub fn config(&self) -> &MMDiTConfig {
        &self.config
    }

    /// Forward pass placeholder.
    ///
    /// Arguments:
    /// - `latent`: [B, C, H, W] latent image
    /// - `timestep`: diffusion timestep
    /// - `context`: [B, seq_len, context_dim] text embeddings
    /// - `pooled`: [B, pooled_dim] pooled text embedding
    pub fn forward(
        &self,
        _latent: &Tensor<B>,
        _timestep: f64,
        _context: &Tensor<B>,
        _pooled: &Tensor<B>,
    ) -> Result<Tensor<B>> {
        todo!("MMDiT forward pass requires a real backend with attention support")
    }
}
