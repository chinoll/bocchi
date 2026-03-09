use bocchi_core::{Backend, Result};
use bocchi_core::tensor::Tensor;

/// Configuration for Flux DiT.
#[derive(Debug, Clone)]
pub struct FluxConfig {
    pub hidden_size: usize,
    pub num_heads: usize,
    pub num_single_layers: usize,  // single-stream transformer blocks
    pub num_double_layers: usize,  // double-stream (joint) transformer blocks
    pub patch_size: usize,
    pub in_channels: usize,
    pub out_channels: usize,
    pub context_dim: usize,
    pub axes_dim: Vec<usize>,  // RoPE dimensions per axis
    pub guidance_embed: bool,  // whether model takes guidance as input (Flux dev vs schnell)
}

impl FluxConfig {
    /// Flux.1 Dev defaults.
    pub fn flux_dev() -> Self {
        Self {
            hidden_size: 3072,
            num_heads: 24,
            num_single_layers: 38,
            num_double_layers: 19,
            patch_size: 2,
            in_channels: 64,
            out_channels: 64,
            context_dim: 4096,
            axes_dim: vec![16, 56, 56],
            guidance_embed: true,
        }
    }

    /// Flux.1 Schnell defaults (no guidance embedding).
    pub fn flux_schnell() -> Self {
        Self {
            guidance_embed: false,
            ..Self::flux_dev()
        }
    }
}

/// Flux DiT model.
///
/// Uses a combination of single-stream and double-stream transformer blocks
/// with RoPE (Rotary Position Embedding).
pub struct FluxModel<B: Backend> {
    config: FluxConfig,
    _phantom: std::marker::PhantomData<B>,
}

impl<B: Backend> FluxModel<B> {
    pub fn new(config: FluxConfig) -> Self {
        Self {
            config,
            _phantom: std::marker::PhantomData,
        }
    }

    pub fn config(&self) -> &FluxConfig {
        &self.config
    }

    /// Forward pass placeholder.
    pub fn forward(
        &self,
        _latent: &Tensor<B>,
        _timestep: f64,
        _context: &Tensor<B>,
        _guidance: Option<f64>,
    ) -> Result<Tensor<B>> {
        todo!("Flux forward pass requires a real backend with attention support")
    }
}
