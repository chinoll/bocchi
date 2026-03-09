use bocchi_core::{Backend, Result};
use bocchi_core::tensor::Tensor;

use super::{PredictionType, Scheduler, SchedulerConfig, SchedulerOutput};
use super::{compute_alphas_cumprod, compute_betas};

/// Euler discrete scheduler for diffusion ODE sampling.
///
/// Uses the sigma-based formulation where `sigma = sqrt((1 - alpha_cumprod) / alpha_cumprod)`.
/// Timesteps are linearly spaced and sigmas decrease over the denoising process.
pub struct EulerDiscreteScheduler {
    config: SchedulerConfig,
    alphas_cumprod: Vec<f64>,
    /// Sigma values for each inference step, plus a terminal 0.0.
    sigmas: Vec<f64>,
    timesteps: Vec<f64>,
}

impl EulerDiscreteScheduler {
    /// Create a new Euler discrete scheduler.
    pub fn new(config: SchedulerConfig) -> Self {
        let betas = compute_betas(&config);
        let alphas_cumprod = compute_alphas_cumprod(&betas);

        Self {
            config,
            alphas_cumprod,
            sigmas: Vec::new(),
            timesteps: Vec::new(),
        }
    }

    /// Access the cumulative product of alphas.
    pub fn alphas_cumprod(&self) -> &[f64] {
        &self.alphas_cumprod
    }

    /// Access the sigma schedule (available after `set_timesteps`).
    pub fn sigmas(&self) -> &[f64] {
        &self.sigmas
    }

    /// Compute evenly-spaced timesteps and corresponding sigmas.
    pub fn set_timesteps(&mut self, num_inference_steps: usize) {
        let step_ratio =
            self.config.num_train_timesteps as f64 / num_inference_steps as f64;

        // Timesteps in descending order
        self.timesteps = (0..num_inference_steps)
            .rev()
            .map(|i| (i as f64 * step_ratio).round())
            .collect();

        // Compute sigmas for each timestep, plus a terminal sigma of 0.0
        self.sigmas = self
            .timesteps
            .iter()
            .map(|&t| {
                let idx = t as usize;
                let alpha_cumprod = self.alphas_cumprod[idx];
                ((1.0 - alpha_cumprod) / alpha_cumprod).sqrt()
            })
            .collect();
        self.sigmas.push(0.0); // terminal sigma
    }

    /// Return the current timestep schedule.
    pub fn timesteps(&self) -> &[f64] {
        &self.timesteps
    }
}

impl<B: Backend> Scheduler<B> for EulerDiscreteScheduler {
    fn name(&self) -> &str {
        "euler"
    }

    fn set_timesteps(&mut self, num_inference_steps: usize) {
        EulerDiscreteScheduler::set_timesteps(self, num_inference_steps);
    }

    fn timesteps(&self) -> &[f64] {
        EulerDiscreteScheduler::timesteps(self)
    }

    fn step(
        &self,
        model_output: &Tensor<B>,
        timestep: f64,
        sample: &Tensor<B>,
    ) -> Result<SchedulerOutput<B>> {
        // Find the index of the current timestep in the schedule
        let step_index = self
            .timesteps
            .iter()
            .position(|&ts| ts == timestep)
            .unwrap_or(0);

        let sigma = self.sigmas[step_index];
        let sigma_next = self.sigmas[step_index + 1];

        // For epsilon prediction:
        // pred_x0 = sample - sigma * model_output
        // derivative = (sample - pred_x0) / sigma = model_output
        // x_{t-1} = sample + model_output * (sigma_next - sigma)
        let dt = sigma_next - sigma;
        let prev_sample = (&(sample.clone()) + &(model_output.mul_scalar(dt)?))?;

        // Compute predicted original sample for diagnostics
        let pred_original = if sigma.abs() > 1e-10 {
            Some((&(sample.clone()) - &(model_output.mul_scalar(sigma)?))?
            )
        } else {
            None
        };

        Ok(SchedulerOutput {
            prev_sample,
            pred_original_sample: pred_original,
        })
    }

    fn add_noise(
        &self,
        original: &Tensor<B>,
        noise: &Tensor<B>,
        timestep: f64,
    ) -> Result<Tensor<B>> {
        let t = timestep as usize;
        let sqrt_alpha = self.alphas_cumprod[t].sqrt();
        let sqrt_one_minus_alpha = (1.0 - self.alphas_cumprod[t]).sqrt();

        let noisy = (&(original.mul_scalar(sqrt_alpha)?)
            + &(noise.mul_scalar(sqrt_one_minus_alpha)?))?;
        Ok(noisy)
    }

    fn prediction_type(&self) -> PredictionType {
        self.config.prediction_type
    }
}
