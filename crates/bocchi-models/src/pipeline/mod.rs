//! End-to-end inference pipelines for diffusion model image generation.
//!
//! This module provides pipelines that orchestrate CLIP text encoding, the
//! UNet denoising loop with scheduler stepping, and VAE decoding to produce
//! images:
//!
//! - [`Txt2ImgPipeline`] -- generate images from a text prompt.
//! - [`Img2ImgPipeline`] -- transform an existing image guided by a text prompt.
//! - [`InpaintPipeline`] -- selectively repaint masked regions of an image.

pub mod image_utils;
pub mod img2img;
pub mod txt2img;

pub use img2img::{Img2ImgConfig, Img2ImgPipeline, InpaintConfig, InpaintPipeline};
pub use txt2img::{Txt2ImgConfig, Txt2ImgPipeline};
