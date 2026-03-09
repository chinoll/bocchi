//! Unified diffusion model types.
//!
//! Provides top-level enums that abstract over different model architectures
//! (SD1.5, SDXL, future Flux/DiT variants) so that pipeline code can work
//! with any supported model through a single interface.

use bocchi_core::Backend;

use crate::clip::model::ClipTextModel;
use crate::clip::sdxl::SdxlDualClip;
use crate::unet::UNet2DConditionModel;
use crate::vae::VaeDecoder;

// ---------------------------------------------------------------------------
// Text encoder
// ---------------------------------------------------------------------------

/// Unified text encoder enum supporting different model architectures.
pub enum TextEncoder<B: Backend> {
    /// Single CLIP text encoder (SD1.5).
    Clip(ClipTextModel<B>),
    /// Dual CLIP text encoder (SDXL): CLIP-L + CLIP-G.
    DualClip(SdxlDualClip<B>),
}

// ---------------------------------------------------------------------------
// Denoiser
// ---------------------------------------------------------------------------

/// Unified denoiser enum.
///
/// Currently only wraps the UNet used by SD1.5 and SDXL. Future variants
/// (MMDiT, FluxDiT) will be added as additional enum arms.
pub enum Denoiser<B: Backend> {
    /// UNet noise prediction model (SD1.5, SDXL).
    UNet(UNet2DConditionModel<B>),
}

// ---------------------------------------------------------------------------
// Top-level model container
// ---------------------------------------------------------------------------

/// Top-level diffusion model container.
///
/// Groups the three major components (text encoder, denoiser, VAE decoder)
/// into a single struct that can be passed to pipeline code.
pub struct DiffusionModel<B: Backend> {
    /// The text encoder used for conditioning.
    pub text_encoder: TextEncoder<B>,
    /// The denoiser (UNet or transformer-based).
    pub denoiser: Denoiser<B>,
    /// The VAE decoder for latent-to-pixel conversion.
    pub vae_decoder: VaeDecoder<B>,
}
