//! VAE (Variational Autoencoder) module for Stable Diffusion.
//!
//! Provides the decoder that converts latent tensors back to pixel space.

pub mod decoder;

pub use decoder::{VaeConfig, VaeDecoder};
