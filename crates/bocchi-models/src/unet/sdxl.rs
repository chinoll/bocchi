//! SDXL UNet configuration.
//!
//! The SDXL UNet differs from SD1.5 in several ways:
//! - Larger cross-attention dimension (2048 vs 768) to accommodate the
//!   concatenated dual-CLIP embeddings.
//! - Three down/up block levels instead of four (no 1280->1280 plain block).
//! - Variable transformer layer counts per block (1, 2, 10).
//! - Additional time-conditioned embeddings ("text_time" addition).
//!
//! This module provides the configuration only; the actual SDXL UNet model
//! struct will reuse or extend [`super::UNet2DConditionModel`] once full
//! weight loading is implemented.

/// SDXL UNet configuration.
///
/// Captures the architectural differences from SD1.5's [`super::UNetConfig`].
#[derive(Debug, Clone)]
pub struct SdxlUNetConfig {
    /// Number of input channels (latent space channels).
    pub in_channels: usize,
    /// Number of output channels.
    pub out_channels: usize,
    /// Channel counts for each down-block level.
    pub block_out_channels: Vec<usize>,
    /// Cross-attention dimension (2048 for SDXL = 768 + 1280 from dual CLIP).
    pub cross_attention_dim: usize,
    /// Number of transformer layers per block level.
    pub transformer_layers_per_block: Vec<usize>,
    /// Type of additional embedding ("text_time" for SDXL).
    pub addition_embed_type: String,
    /// Dimension of the additional time embedding.
    pub addition_time_embed_dim: usize,
}

impl SdxlUNetConfig {
    /// Return the default SDXL UNet configuration.
    pub fn sdxl_default() -> Self {
        Self {
            in_channels: 4,
            out_channels: 4,
            block_out_channels: vec![320, 640, 1280],
            cross_attention_dim: 2048,
            transformer_layers_per_block: vec![1, 2, 10],
            addition_embed_type: "text_time".to_string(),
            addition_time_embed_dim: 256,
        }
    }
}
