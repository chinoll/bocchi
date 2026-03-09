//! Text-to-image (txt2img) pipeline for Stable Diffusion.
//!
//! Orchestrates the full inference flow:
//! 1. Tokenise the text prompt
//! 2. Encode with CLIP to obtain text embeddings
//! 3. Generate initial latent noise
//! 4. Run the denoising loop (UNet + scheduler + guidance)
//! 5. Decode latents to pixel space with the VAE decoder

use bocchi_core::tensor::Tensor;
use bocchi_core::{Backend, DType, Result, Shape};

use crate::clip::model::ClipTextModel;
use crate::clip::tokenizer::ClipTokenizer;
use crate::guidance::GuidanceConfig;
use crate::schedulers::Scheduler;
use crate::unet::UNet2DConditionModel;
use crate::vae::VaeDecoder;

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

/// Configuration for a txt2img generation run.
///
/// Note: `GuidanceConfig` is stored as a separate parameter to `generate`
/// rather than embedded here, because its `Dynamic` variant contains a
/// `Box<dyn Fn>` which cannot derive `Clone` or `Debug`.
#[derive(Debug, Clone)]
pub struct Txt2ImgConfig {
    /// Output image width in pixels. Must be a multiple of 8.
    pub width: usize,
    /// Output image height in pixels. Must be a multiple of 8.
    pub height: usize,
    /// Number of denoising steps.
    pub num_inference_steps: usize,
    /// Optional seed for deterministic latent noise generation.
    pub seed: Option<u64>,
}

impl Default for Txt2ImgConfig {
    fn default() -> Self {
        Self {
            width: 512,
            height: 512,
            num_inference_steps: 20,
            seed: None,
        }
    }
}

// ---------------------------------------------------------------------------
// Pipeline
// ---------------------------------------------------------------------------

/// End-to-end text-to-image pipeline.
///
/// Holds all the model components needed to go from a text prompt to a
/// decoded pixel-space image tensor. The actual forward pass requires a
/// backend that supports conv2d, group_norm, and attention operations (i.e.
/// not the stub `CpuBackend`).
pub struct Txt2ImgPipeline<B: Backend> {
    text_encoder: ClipTextModel<B>,
    unet: UNet2DConditionModel<B>,
    vae_decoder: VaeDecoder<B>,
    tokenizer: ClipTokenizer,
    backend: B,
}

impl<B: Backend> Txt2ImgPipeline<B> {
    /// Create a new txt2img pipeline from pre-built model components.
    pub fn new(
        text_encoder: ClipTextModel<B>,
        unet: UNet2DConditionModel<B>,
        vae_decoder: VaeDecoder<B>,
        tokenizer: ClipTokenizer,
        backend: B,
    ) -> Self {
        Self {
            text_encoder,
            unet,
            vae_decoder,
            tokenizer,
            backend,
        }
    }

    /// Generate an image from a text prompt.
    ///
    /// This is the main entry point for inference. The pipeline:
    ///
    /// 1. Tokenises the prompt (and optional negative prompt) with CLIP.
    /// 2. Encodes tokens into text embeddings via the CLIP text encoder.
    /// 3. Initialises a random latent tensor of shape `[1, 4, H/8, W/8]`.
    /// 4. Iterates over scheduler timesteps, predicting noise with the UNet,
    ///    applying guidance, and stepping the scheduler.
    /// 5. Decodes the final denoised latent with the VAE decoder.
    ///
    /// # Arguments
    ///
    /// * `prompt`           -- The text prompt describing the desired image.
    /// * `negative_prompt`  -- An optional negative prompt for classifier-free
    ///                         guidance. If `None` and guidance requires an
    ///                         unconditional prediction, the empty string is used.
    /// * `scheduler`        -- A mutable scheduler implementing the
    ///                         [`Scheduler`] trait.
    /// * `guidance`         -- The guidance strategy to apply at each step.
    /// * `config`           -- Generation parameters (size, steps, seed).
    ///
    /// # Returns
    ///
    /// A tensor of shape `[1, 3, H, W]` containing the decoded image in
    /// pixel space (values are not clamped or rescaled here -- that is left
    /// to the caller).
    pub fn generate(
        &self,
        prompt: &str,
        negative_prompt: Option<&str>,
        scheduler: &mut dyn Scheduler<B>,
        guidance: &GuidanceConfig,
        config: &Txt2ImgConfig,
    ) -> Result<Tensor<B>> {
        // --- Step 1: Tokenise ------------------------------------------------
        let tokens = self.tokenizer.encode(prompt);

        // --- Step 2: Encode text embeddings ----------------------------------
        let text_embeddings = self.text_encoder.forward(&tokens)?;

        // Encode the unconditional (negative) prompt if the guidance strategy
        // requires it.
        let uncond_embeddings = if guidance.needs_uncond() {
            let neg = negative_prompt.unwrap_or("");
            let neg_tokens = self.tokenizer.encode(neg);
            Some(self.text_encoder.forward(&neg_tokens)?)
        } else {
            None
        };

        // --- Step 3: Initialise scheduler and latent noise -------------------
        scheduler.set_timesteps(config.num_inference_steps);

        let latent_height = config.height / 8;
        let latent_width = config.width / 8;
        let latent_shape = Shape::new(vec![1, 4, latent_height, latent_width]);

        // Generate initial latent noise from standard normal distribution.
        let mut latent = Tensor::randn(latent_shape, DType::F32, &self.backend, config.seed)?;

        // --- Step 4: Denoising loop ------------------------------------------
        let timesteps = scheduler.timesteps().to_vec();
        for &t in &timesteps {
            // Predict noise conditioned on the text embeddings.
            let noise_pred = self.unet.forward(&latent, t, &text_embeddings)?;

            // Apply guidance (CFG or other strategy).
            let guided_noise = if let Some(ref uncond_emb) = uncond_embeddings {
                let uncond_noise = self.unet.forward(&latent, t, uncond_emb)?;
                guidance.apply(&noise_pred, Some(&uncond_noise), t)?
            } else {
                guidance.apply(&noise_pred, None, t)?
            };

            // Scheduler step: update the latent towards the denoised result.
            let output = scheduler.step(&guided_noise, t, &latent)?;
            latent = output.prev_sample;
        }

        // --- Step 5: VAE decode ----------------------------------------------
        let image = self.vae_decoder.forward(&latent)?;

        Ok(image)
    }

    /// Compute the latent-space dimensions for a given pixel-space image size.
    ///
    /// Returns `(latent_height, latent_width)`. The VAE encoder/decoder uses
    /// a spatial down-sampling factor of 8.
    pub fn latent_dims(width: usize, height: usize) -> (usize, usize) {
        (height / 8, width / 8)
    }

    /// Return a reference to the backend.
    pub fn backend(&self) -> &B {
        &self.backend
    }

    /// Return a reference to the text encoder.
    pub fn text_encoder(&self) -> &ClipTextModel<B> {
        &self.text_encoder
    }

    /// Return a reference to the UNet model.
    pub fn unet(&self) -> &UNet2DConditionModel<B> {
        &self.unet
    }

    /// Return a reference to the VAE decoder.
    pub fn vae_decoder(&self) -> &VaeDecoder<B> {
        &self.vae_decoder
    }

    /// Return a reference to the tokenizer.
    pub fn tokenizer(&self) -> &ClipTokenizer {
        &self.tokenizer
    }
}
