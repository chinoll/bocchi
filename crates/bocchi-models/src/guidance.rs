//! Classifier-Free Guidance (CFG) and related guidance strategies.
//!
//! This module provides a first-class `GuidanceConfig` enum that encapsulates
//! different guidance strategies used during diffusion model inference. Each
//! variant knows how to combine conditional and unconditional model predictions
//! into a guided output.

use bocchi_core::{Backend, Result, Tensor};

/// Configuration and strategy for applying guidance during inference.
///
/// Guidance combines a conditional prediction (produced with the text/image
/// prompt) and an unconditional prediction (produced without a prompt) to
/// steer the diffusion process towards the desired output.
pub enum GuidanceConfig {
    /// No guidance — return the conditional prediction as-is.
    None,

    /// Standard Classifier-Free Guidance.
    ///
    /// `output = pred_uncond + scale * (pred_cond - pred_uncond)`
    ClassifierFree {
        /// Guidance scale. Typical values: 7.0 – 12.0.
        scale: f32,
    },

    /// Dynamic guidance where the scale varies per timestep.
    ///
    /// The closure receives the current timestep (in `[0, 1]` or scheduler
    /// units) and returns the guidance scale to use for that step.
    Dynamic {
        scale_fn: Box<dyn Fn(f64) -> f32 + Send + Sync>,
    },

    /// Rescaled CFG that interpolates between full CFG and the conditional
    /// prediction to reduce over-saturation artifacts.
    ///
    /// `cfg_out = pred_uncond + scale * (pred_cond - pred_uncond)`
    /// `output  = rescale_factor * pred_cond + (1 - rescale_factor) * cfg_out`
    Rescaled {
        /// Guidance scale.
        scale: f32,
        /// Rescale factor in `[0, 1]`. 0 = full CFG, 1 = no CFG.
        rescale_factor: f32,
    },

    /// Perpendicular negative guidance.
    ///
    /// Applies standard CFG then subtracts a scaled unconditional component
    /// to suppress unwanted features.
    ///
    /// `cfg_out = pred_uncond + scale * (pred_cond - pred_uncond)`
    /// `output  = cfg_out - neg_scale * pred_uncond`
    PerpNeg {
        /// Positive guidance scale.
        scale: f32,
        /// Negative guidance scale.
        neg_scale: f32,
    },
}

impl GuidanceConfig {
    /// Apply this guidance strategy to conditional and unconditional
    /// predictions, producing the guided output tensor.
    ///
    /// # Arguments
    ///
    /// * `pred_cond`   — Model prediction conditioned on the prompt.
    /// * `pred_uncond` — Model prediction without conditioning. Required for
    ///                   all variants except `None`.
    /// * `timestep`    — Current diffusion timestep (used by `Dynamic`).
    pub fn apply<B: Backend>(
        &self,
        pred_cond: &Tensor<B>,
        pred_uncond: Option<&Tensor<B>>,
        timestep: f64,
    ) -> Result<Tensor<B>> {
        match self {
            GuidanceConfig::None => Ok(pred_cond.clone()),

            GuidanceConfig::ClassifierFree { scale } => {
                let uncond = pred_uncond.expect("ClassifierFree guidance requires an unconditional prediction");
                let diff = (pred_cond - uncond)?;
                let scaled = diff.mul_scalar(*scale as f64)?;
                let result = (&scaled + uncond)?;
                Ok(result)
            }

            GuidanceConfig::Dynamic { scale_fn } => {
                let scale = scale_fn(timestep);
                let uncond = pred_uncond.expect("Dynamic guidance requires an unconditional prediction");
                let diff = (pred_cond - uncond)?;
                let scaled = diff.mul_scalar(scale as f64)?;
                let result = (&scaled + uncond)?;
                Ok(result)
            }

            GuidanceConfig::Rescaled { scale, rescale_factor } => {
                let uncond = pred_uncond.expect("Rescaled guidance requires an unconditional prediction");
                let diff = (pred_cond - uncond)?;
                let cfg_result = (&diff.mul_scalar(*scale as f64)? + uncond)?;

                // Interpolate: output = rf * pred_cond + (1 - rf) * cfg_result
                let rf = *rescale_factor as f64;
                let rescaled = (&pred_cond.mul_scalar(rf)? + &cfg_result.mul_scalar(1.0 - rf)?)?;
                Ok(rescaled)
            }

            GuidanceConfig::PerpNeg { scale, neg_scale } => {
                let uncond = pred_uncond.expect("PerpNeg guidance requires an unconditional prediction");
                let diff = (pred_cond - uncond)?;
                let cfg_result = (&diff.mul_scalar(*scale as f64)? + uncond)?;
                let neg_component = uncond.mul_scalar(*neg_scale as f64)?;
                let result = (&cfg_result - &neg_component)?;
                Ok(result)
            }
        }
    }

    /// Returns `true` if this guidance strategy requires an unconditional
    /// prediction to be supplied alongside the conditional one.
    pub fn needs_uncond(&self) -> bool {
        !matches!(self, GuidanceConfig::None)
    }
}
