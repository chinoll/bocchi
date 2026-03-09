//! Image-to-image (img2img) and inpainting pipelines for Stable Diffusion.
//!
//! These pipelines take an existing image (as a latent tensor) and denoise
//! from a partially noised state, rather than from pure noise like txt2img.
//!
//! ## Img2Img
//!
//! Orchestrates the following flow:
//! 1. Tokenise the text prompt
//! 2. Encode with CLIP to obtain text embeddings
//! 3. Add noise to the input latent at a timestep determined by `strength`
//! 4. Run the denoising loop from the starting timestep to the end
//! 5. Decode latents to pixel space with the VAE decoder
//!
//! ## Inpaint
//!
//! Similar to img2img but additionally takes a mask tensor. At each denoising
//! step the original (noised) content is blended back into unmasked regions,
//! so only masked areas are regenerated.

use bocchi_core::tensor::Tensor;
use bocchi_core::{Backend, DType, Result};

use crate::clip::model::ClipTextModel;
use crate::clip::tokenizer::ClipTokenizer;
use crate::guidance::GuidanceConfig;
use crate::schedulers::Scheduler;
use crate::unet::UNet2DConditionModel;
use crate::vae::VaeDecoder;

// ---------------------------------------------------------------------------
// Img2Img Configuration
// ---------------------------------------------------------------------------

/// Configuration for an img2img generation run.
///
/// Note: `GuidanceConfig` is stored as a separate parameter to `generate`
/// rather than embedded here, because its `Dynamic` variant contains a
/// `Box<dyn Fn>` which cannot derive `Clone` or `Debug`.
#[derive(Debug, Clone)]
pub struct Img2ImgConfig {
    /// Number of denoising steps.
    pub num_inference_steps: usize,
    /// Strength controls how much noise is added to the input image.
    ///
    /// - `1.0` = full denoising (equivalent to txt2img from pure noise).
    /// - `0.0` = no denoising (return the input as-is).
    /// - Typical values: `0.5` -- `0.8`.
    pub strength: f32,
    /// Optional seed for deterministic noise generation.
    pub seed: Option<u64>,
}

impl Default for Img2ImgConfig {
    fn default() -> Self {
        Self {
            num_inference_steps: 20,
            strength: 0.75,
            seed: None,
        }
    }
}

// ---------------------------------------------------------------------------
// Img2Img Pipeline
// ---------------------------------------------------------------------------

/// End-to-end image-to-image pipeline.
///
/// Holds all the model components needed to go from an input image (in latent
/// space) and a text prompt to a decoded pixel-space image tensor. The actual
/// forward pass requires a backend that supports conv2d, group_norm, and
/// attention operations (i.e. not the stub `CpuBackend`).
pub struct Img2ImgPipeline<B: Backend> {
    text_encoder: ClipTextModel<B>,
    unet: UNet2DConditionModel<B>,
    vae_decoder: VaeDecoder<B>,
    tokenizer: ClipTokenizer,
    backend: B,
}

impl<B: Backend> Img2ImgPipeline<B> {
    /// Create a new img2img pipeline from pre-built model components.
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

    /// Generate an image from a text prompt and an input image latent.
    ///
    /// This is the main entry point for img2img inference. The pipeline:
    ///
    /// 1. Tokenises the prompt (and optional negative prompt) with CLIP.
    /// 2. Encodes tokens into text embeddings via the CLIP text encoder.
    /// 3. Computes the starting timestep based on `strength`:
    ///    `start_step = total_steps - round(total_steps * strength)`.
    /// 4. Adds noise to the `init_latent` at the starting timestep using
    ///    `scheduler.add_noise()`.
    /// 5. Iterates over the remaining scheduler timesteps, predicting noise
    ///    with the UNet, applying guidance, and stepping the scheduler.
    /// 6. Decodes the final denoised latent with the VAE decoder.
    ///
    /// # Arguments
    ///
    /// * `prompt`           -- The text prompt describing the desired output.
    /// * `negative_prompt`  -- An optional negative prompt for classifier-free
    ///                         guidance. If `None` and guidance requires an
    ///                         unconditional prediction, the empty string is used.
    /// * `init_latent`      -- The input image encoded into latent space,
    ///                         shape `[1, 4, H/8, W/8]`.
    /// * `scheduler`        -- A mutable scheduler implementing the
    ///                         [`Scheduler`] trait.
    /// * `guidance`         -- The guidance strategy to apply at each step.
    /// * `config`           -- Generation parameters (steps, strength, seed).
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
        init_latent: &Tensor<B>,
        scheduler: &mut dyn Scheduler<B>,
        guidance: &GuidanceConfig,
        config: &Img2ImgConfig,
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

        // --- Step 3: Compute start step and add noise ------------------------
        scheduler.set_timesteps(config.num_inference_steps);
        let timesteps = scheduler.timesteps().to_vec();
        let total_steps = timesteps.len();

        // Clamp strength to [0, 1] for safety.
        let strength = config.strength.clamp(0.0, 1.0);

        // start_step: the number of initial timesteps to skip.
        // strength=1.0 => skip 0 steps (denoise from full noise, like txt2img).
        // strength=0.0 => skip all steps (no denoising).
        let start_step = total_steps - (total_steps as f32 * strength).round() as usize;

        // Add noise to the init_latent at the starting timestep.
        // We use a zero tensor as the noise placeholder -- a real
        // implementation would use seeded random noise here.
        let noise = Tensor::zeros(init_latent.shape().clone(), DType::F32, &self.backend)?;
        let start_timestep = if start_step < total_steps {
            timesteps[start_step]
        } else {
            // strength ~= 0: no denoising at all, just decode the input.
            return self.vae_decoder.forward(init_latent);
        };
        let mut latent = scheduler.add_noise(init_latent, &noise, start_timestep)?;

        // --- Step 4: Denoising loop ------------------------------------------
        for &t in &timesteps[start_step..] {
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

    /// Compute the starting timestep index for a given strength value.
    ///
    /// Returns the index into the timesteps array at which denoising begins.
    /// This is useful for external callers that need to know which timestep
    /// corresponds to a given strength.
    ///
    /// # Arguments
    ///
    /// * `total_steps` -- Total number of inference steps.
    /// * `strength`    -- Strength value in `[0.0, 1.0]`.
    pub fn compute_start_step(total_steps: usize, strength: f32) -> usize {
        let clamped = strength.clamp(0.0, 1.0);
        total_steps - (total_steps as f32 * clamped).round() as usize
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

// ---------------------------------------------------------------------------
// Inpaint Configuration
// ---------------------------------------------------------------------------

/// Configuration for an inpainting generation run.
///
/// Inpainting regenerates only the masked portion of an image while
/// preserving the unmasked regions. The `strength` parameter controls
/// how much the masked region is denoised.
#[derive(Debug, Clone)]
pub struct InpaintConfig {
    /// Number of denoising steps.
    pub num_inference_steps: usize,
    /// Strength controls how much noise is added to the masked region.
    ///
    /// - `1.0` = full denoising of the masked area (default for inpainting).
    /// - Lower values preserve more of the original content under the mask.
    pub strength: f32,
    /// Optional seed for deterministic noise generation.
    pub seed: Option<u64>,
}

impl Default for InpaintConfig {
    fn default() -> Self {
        Self {
            num_inference_steps: 20,
            strength: 1.0,
            seed: None,
        }
    }
}

// ---------------------------------------------------------------------------
// Inpaint Pipeline
// ---------------------------------------------------------------------------

/// End-to-end inpainting pipeline.
///
/// Similar to [`Img2ImgPipeline`] but additionally takes a binary mask
/// tensor. At each denoising step, unmasked regions are blended back from
/// the original (noised) latent so that only the masked area is regenerated.
///
/// The mask convention is:
/// - `1.0` = region to repaint (masked / inpaint here)
/// - `0.0` = region to preserve (unmasked / keep original)
pub struct InpaintPipeline<B: Backend> {
    text_encoder: ClipTextModel<B>,
    unet: UNet2DConditionModel<B>,
    vae_decoder: VaeDecoder<B>,
    tokenizer: ClipTokenizer,
    backend: B,
}

impl<B: Backend> InpaintPipeline<B> {
    /// Create a new inpainting pipeline from pre-built model components.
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

    /// Generate an inpainted image from a text prompt, an input latent, and a
    /// mask.
    ///
    /// The pipeline:
    ///
    /// 1. Tokenises the prompt (and optional negative prompt) with CLIP.
    /// 2. Encodes tokens into text embeddings via the CLIP text encoder.
    /// 3. Computes the starting timestep based on `strength`.
    /// 4. Adds noise to the `init_latent` at the starting timestep.
    /// 5. At each denoising step:
    ///    a. Predicts noise with the UNet.
    ///    b. Applies guidance.
    ///    c. Steps the scheduler to get the denoised latent.
    ///    d. Blends: `latent = mask * denoised + (1 - mask) * noised_original`
    ///       to preserve the unmasked regions.
    /// 6. Decodes the final latent with the VAE decoder.
    ///
    /// # Arguments
    ///
    /// * `prompt`           -- The text prompt describing the desired output.
    /// * `negative_prompt`  -- An optional negative prompt for CFG.
    /// * `init_latent`      -- The input image in latent space,
    ///                         shape `[1, 4, H/8, W/8]`.
    /// * `mask`             -- Binary mask in latent space,
    ///                         shape `[1, 1, H/8, W/8]` or `[1, 4, H/8, W/8]`.
    ///                         `1.0` = repaint, `0.0` = preserve.
    /// * `scheduler`        -- A mutable scheduler implementing [`Scheduler`].
    /// * `guidance`         -- The guidance strategy to apply at each step.
    /// * `config`           -- Generation parameters (steps, strength, seed).
    ///
    /// # Returns
    ///
    /// A tensor of shape `[1, 3, H, W]` containing the decoded image.
    pub fn generate(
        &self,
        prompt: &str,
        negative_prompt: Option<&str>,
        init_latent: &Tensor<B>,
        mask: &Tensor<B>,
        scheduler: &mut dyn Scheduler<B>,
        guidance: &GuidanceConfig,
        config: &InpaintConfig,
    ) -> Result<Tensor<B>> {
        // --- Step 1: Tokenise ------------------------------------------------
        let tokens = self.tokenizer.encode(prompt);

        // --- Step 2: Encode text embeddings ----------------------------------
        let text_embeddings = self.text_encoder.forward(&tokens)?;

        let uncond_embeddings = if guidance.needs_uncond() {
            let neg = negative_prompt.unwrap_or("");
            let neg_tokens = self.tokenizer.encode(neg);
            Some(self.text_encoder.forward(&neg_tokens)?)
        } else {
            None
        };

        // --- Step 3: Compute start step and add noise ------------------------
        scheduler.set_timesteps(config.num_inference_steps);
        let timesteps = scheduler.timesteps().to_vec();
        let total_steps = timesteps.len();

        let strength = config.strength.clamp(0.0, 1.0);
        let start_step = total_steps - (total_steps as f32 * strength).round() as usize;

        // Noise for the initial latent. A real implementation would use
        // seeded random noise here.
        let noise = Tensor::zeros(init_latent.shape().clone(), DType::F32, &self.backend)?;
        let start_timestep = if start_step < total_steps {
            timesteps[start_step]
        } else {
            return self.vae_decoder.forward(init_latent);
        };
        let mut latent = scheduler.add_noise(init_latent, &noise, start_timestep)?;

        // --- Step 4: Denoising loop with mask blending -----------------------
        // `inv_mask` = (1 - mask), used to select the unmasked (preserved)
        // regions from the original noised latent.
        for &t in &timesteps[start_step..] {
            // Re-noise the original at the current timestep so that the
            // unmasked region has the correct noise level for blending.
            let noised_original = scheduler.add_noise(init_latent, &noise, t)?;

            // Predict noise conditioned on the text embeddings.
            let noise_pred = self.unet.forward(&latent, t, &text_embeddings)?;

            // Apply guidance.
            let guided_noise = if let Some(ref uncond_emb) = uncond_embeddings {
                let uncond_noise = self.unet.forward(&latent, t, uncond_emb)?;
                guidance.apply(&noise_pred, Some(&uncond_noise), t)?
            } else {
                guidance.apply(&noise_pred, None, t)?
            };

            // Scheduler step: produce the denoised latent for this step.
            let output = scheduler.step(&guided_noise, t, &latent)?;
            let denoised = output.prev_sample;

            // Blend masked and unmasked regions:
            //   latent = mask * denoised + (1 - mask) * noised_original
            //
            // Where mask=1.0 the model's denoised output is kept (repainted).
            // Where mask=0.0 the original content (at the correct noise level)
            // is preserved.
            let masked_denoised = (&denoised * mask)?;
            let inv_mask_neg = mask.mul_scalar(-1.0)?;
            let inv_mask = inv_mask_neg.add_scalar(1.0)?;
            let masked_original = (&noised_original * &inv_mask)?;
            latent = (&masked_denoised + &masked_original)?;
        }

        // --- Step 5: VAE decode ----------------------------------------------
        let image = self.vae_decoder.forward(&latent)?;

        Ok(image)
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
