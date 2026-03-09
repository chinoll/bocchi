//! UNet 2D conditional model for Stable Diffusion 1.5 noise prediction.
//!
//! This module provides the [`UNet2DConditionModel`] and its configuration
//! ([`UNetConfig`]), along with all sub-block definitions (ResNet blocks,
//! Transformer2D spatial attention, cross-attention down/up blocks, etc.).

pub mod blocks;
pub mod model;
pub mod sdxl;

pub use model::{UNet2DConditionModel, UNetConfig};
pub use sdxl::SdxlUNetConfig;
