//! End-to-end inference pipelines for diffusion model image generation.
//!
//! This module provides the [`Txt2ImgPipeline`] which orchestrates CLIP text
//! encoding, the UNet denoising loop with scheduler stepping, and VAE
//! decoding to produce images from text prompts.

pub mod txt2img;

pub use txt2img::{Txt2ImgConfig, Txt2ImgPipeline};
