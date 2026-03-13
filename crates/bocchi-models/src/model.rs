//! Unified diffusion model types.
//!
//! Provides top-level enums that abstract over different model architectures
//! (SD1.5, SDXL, future Flux/DiT variants) so that pipeline code can work
//! with any supported model through a single interface.

use bocchi_core::tensor::Tensor;
use bocchi_core::{Backend, DType, Result, Shape};

use crate::clip::model::ClipTextModel;
use crate::clip::sdxl::SdxlDualClip;
use crate::clip::tokenizer::ClipTokenizer;
use crate::guidance::GuidanceConfig;
use crate::schedulers::Scheduler;
use crate::unet::UNet2DConditionModel;
use crate::vae::VaeDecoder;
use tracing::info;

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
    /// The CLIP tokenizer for text encoding.
    pub tokenizer: ClipTokenizer,
}

// ---------------------------------------------------------------------------
// Generation parameters
// ---------------------------------------------------------------------------

/// All parameters needed for a text-to-image generation call.
pub struct GenerateParams<'a, B: Backend> {
    /// Text prompt describing the desired image.
    pub prompt: &'a str,
    /// Optional negative prompt for classifier-free guidance.
    pub negative_prompt: Option<&'a str>,
    /// Output image width in pixels (must be a multiple of 8).
    pub width: usize,
    /// Output image height in pixels (must be a multiple of 8).
    pub height: usize,
    /// Number of denoising steps.
    pub num_inference_steps: usize,
    /// Optional seed for deterministic noise generation.
    pub seed: Option<u64>,
    /// Scheduler for the denoising loop.
    pub scheduler: &'a mut dyn Scheduler<B>,
    /// Guidance strategy (CFG, etc.).
    pub guidance: &'a GuidanceConfig,
}

impl<B: Backend> DiffusionModel<B> {
    /// Generate an image using this model.
    ///
    /// This is the main entry point for inference. It handles:
    /// 1. Text encoding (single CLIP or dual CLIP depending on model)
    /// 2. Initial noise generation
    /// 3. Denoising loop with scheduler and guidance
    /// 4. VAE decoding to pixel space
    ///
    /// Returns a tensor of shape `[1, 3, H, W]` in pixel space.
    pub fn generate(&self, params: GenerateParams<'_, B>, backend: &B) -> Result<Tensor<B>> {
        // --- Step 1: Tokenise and encode text ---
        let tokens = self.tokenizer.encode(params.prompt);

        let text_embeddings = match &self.text_encoder {
            TextEncoder::Clip(clip) => clip.forward(&tokens)?,
            TextEncoder::DualClip(dual) => {
                let (emb_l, _emb_g) = dual.forward(&tokens, &tokens)?;
                emb_l
            }
        };
        text_embeddings.debug_print("CLIP text_embeddings")?;

        let uncond_embeddings = if params.guidance.needs_uncond() {
            let neg = params.negative_prompt.unwrap_or("");
            let neg_tokens = self.tokenizer.encode(neg);
            let emb = match &self.text_encoder {
                TextEncoder::Clip(clip) => clip.forward(&neg_tokens)?,
                TextEncoder::DualClip(dual) => {
                    let (emb_l, _) = dual.forward(&neg_tokens, &neg_tokens)?;
                    emb_l
                }
            };
            Some(emb)
        } else {
            None
        };

        // --- Step 2: Initialise scheduler and latent noise ---
        params.scheduler.set_timesteps(params.num_inference_steps);

        let latent_height = params.height / 8;
        let latent_width = params.width / 8;
        let latent_shape = Shape::new(vec![1, 4, latent_height, latent_width]);

        let latent = Tensor::randn(latent_shape, DType::F32, backend, params.seed)?;
        latent.debug_print("initial_noise (before sigma scaling)")?;
        // Scale initial noise by init_noise_sigma (required for correct denoising)
        let init_sigma = params.scheduler.init_noise_sigma();
        info!("init_noise_sigma = {:.6}", init_sigma);
        let mut latent = latent.mul_scalar(init_sigma)?;
        latent.debug_print("initial_latent (after sigma scaling)")?;

        // --- Step 3: Denoising loop ---
        let timesteps = params.scheduler.timesteps().to_vec();
        let unet = match &self.denoiser {
            Denoiser::UNet(u) => u,
        };

        let total_steps = timesteps.len();
        for (step_idx, &t) in timesteps.iter().enumerate() {
            let scale = params.scheduler.scale_model_input(t);
            info!("Step {}/{} (t={:.1}, scale={:.6})", step_idx + 1, total_steps, t, scale);

            let latent_input = if (scale - 1.0).abs() > 1e-10 {
                latent.mul_scalar(scale)?
            } else {
                latent.clone()
            };
            latent_input.debug_print(&format!("  step{}_unet_input", step_idx + 1))?;

            let noise_pred = unet.forward(&latent_input, t, &text_embeddings)?;
            noise_pred.debug_print(&format!("  step{}_noise_pred_cond", step_idx + 1))?;

            let guided_noise = if let Some(ref uncond_emb) = uncond_embeddings {
                let uncond_noise = unet.forward(&latent_input, t, uncond_emb)?;
                uncond_noise.debug_print(&format!("  step{}_noise_pred_uncond", step_idx + 1))?;
                params.guidance.apply(&noise_pred, Some(&uncond_noise), t)?
            } else {
                params.guidance.apply(&noise_pred, None, t)?
            };
            guided_noise.debug_print(&format!("  step{}_guided_noise", step_idx + 1))?;

            let output = params.scheduler.step(&guided_noise, t, &latent)?;
            latent = output.prev_sample;
            latent.debug_print(&format!("  step{}_latent_out", step_idx + 1))?;
        }

        // --- Step 4: VAE decode ---
        latent.debug_print("vae_input (final latent)")?;
        let image = self.vae_decoder.forward(&latent)?;
        image.debug_print("vae_output (pixel space)")?;

        Ok(image)
    }
}
