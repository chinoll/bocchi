//! SDXL dual CLIP text encoder.
//!
//! SDXL uses two CLIP text encoders (CLIP-L and CLIP-G) whose outputs are
//! concatenated to form a richer conditioning signal for the UNet.

use bocchi_core::{Backend, Result};
use bocchi_core::tensor::Tensor;

use super::model::{ClipConfig, ClipTextModel};

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

/// Configuration for SDXL's dual CLIP text encoder.
#[derive(Debug, Clone)]
pub struct SdxlClipConfig {
    /// Configuration for the smaller CLIP-L model (768-dim, 12 layers).
    pub clip_l: ClipConfig,
    /// Configuration for the larger CLIP-G model (1280-dim, 32 layers).
    pub clip_g: ClipConfig,
}

impl SdxlClipConfig {
    /// Return the default configuration for SDXL's dual CLIP encoder.
    ///
    /// - CLIP-L: `openai/clip-vit-large-patch14` (768-dim, 12 layers)
    /// - CLIP-G: `laion/CLIP-ViT-bigG-14-laion2B-39B-b160k` (1280-dim, 32 layers)
    pub fn sdxl_default() -> Self {
        let clip_l = ClipConfig::sd15(); // 768-dim, 12 layers
        let clip_g = ClipConfig {
            vocab_size: 49408,
            hidden_size: 1280,
            intermediate_size: 5120,
            num_attention_heads: 20,
            num_hidden_layers: 32,
            max_position_embeddings: 77,
        };
        Self { clip_l, clip_g }
    }
}

// ---------------------------------------------------------------------------
// Model
// ---------------------------------------------------------------------------

/// Dual CLIP text encoder for SDXL.
///
/// Wraps two [`ClipTextModel`] instances (CLIP-L and CLIP-G) and provides a
/// combined forward pass that returns both sets of embeddings.
pub struct SdxlDualClip<B: Backend> {
    /// The smaller CLIP-L encoder.
    pub clip_l: ClipTextModel<B>,
    /// The larger CLIP-G encoder.
    pub clip_g: ClipTextModel<B>,
}

impl<B: Backend> SdxlDualClip<B> {
    /// Create a new dual CLIP encoder from two pre-built models.
    pub fn new(clip_l: ClipTextModel<B>, clip_g: ClipTextModel<B>) -> Self {
        Self { clip_l, clip_g }
    }

    /// Forward pass through both CLIP models.
    ///
    /// Returns a tuple of `(emb_l, emb_g)` where:
    /// - `emb_l` has shape `[1, seq_len, 768]`
    /// - `emb_g` has shape `[1, seq_len, 1280]`
    ///
    /// The caller is responsible for concatenating or projecting these as
    /// needed for the SDXL UNet's cross-attention dimension (2048).
    pub fn forward(
        &self,
        tokens_l: &[u32],
        tokens_g: &[u32],
    ) -> Result<(Tensor<B>, Tensor<B>)> {
        let emb_l = self.clip_l.forward(tokens_l)?;
        let emb_g = self.clip_g.forward(tokens_g)?;
        Ok((emb_l, emb_g))
    }
}
