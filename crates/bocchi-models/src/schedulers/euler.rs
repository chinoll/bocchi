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
    ///
    /// Uses `linspace` spacing to match the diffusers Euler scheduler.
    pub fn set_timesteps(&mut self, num_inference_steps: usize) {
        let n = self.config.num_train_timesteps;

        // Compute sigmas for all training timesteps
        let all_sigmas: Vec<f64> = self
            .alphas_cumprod
            .iter()
            .map(|&a| ((1.0 - a) / a).sqrt())
            .collect();

        // Linspace timesteps: evenly spaced from 0 to n-1, reversed
        // e.g. for n=1000, steps=20: [999.0, 946.42, 893.84, ...]
        let timesteps_asc: Vec<f64> = (0..num_inference_steps)
            .map(|i| {
                (n as f64 - 1.0) * i as f64 / (num_inference_steps as f64 - 1.0)
            })
            .collect();

        // Reverse to descending order
        self.timesteps = timesteps_asc.iter().copied().rev().collect();

        // Interpolate sigmas at fractional timesteps
        self.sigmas = self
            .timesteps
            .iter()
            .map(|&t| {
                let lo = (t as usize).min(n - 2);
                let hi = lo + 1;
                let frac = t - lo as f64;
                all_sigmas[lo] * (1.0 - frac) + all_sigmas[hi] * frac
            })
            .collect();
        self.sigmas.push(0.0); // terminal sigma
    }

    /// Return the current timestep schedule.
    pub fn timesteps(&self) -> &[f64] {
        &self.timesteps
    }

    /// Initial noise sigma: `sqrt(sigma_max^2 + 1)`.
    ///
    /// The initial latent noise must be scaled by this factor before the
    /// denoising loop starts.
    pub fn init_noise_sigma(&self) -> f64 {
        if self.sigmas.is_empty() {
            1.0
        } else {
            (self.sigmas[0].powi(2) + 1.0).sqrt()
        }
    }

    /// Scale model input by dividing by `sqrt(sigma^2 + 1)`.
    ///
    /// Required by the Euler scheduler before feeding latents to the UNet.
    pub fn scale_model_input_sigma(&self, sigma: f64) -> f64 {
        1.0 / (sigma.powi(2) + 1.0).sqrt()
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

    fn init_noise_sigma(&self) -> f64 {
        EulerDiscreteScheduler::init_noise_sigma(self)
    }

    fn scale_model_input(&self, timestep: f64) -> f64 {
        let step_index = self
            .timesteps
            .iter()
            .position(|&ts| ts == timestep)
            .unwrap_or(0);
        let sigma = self.sigmas[step_index];
        1.0 / (sigma.powi(2) + 1.0).sqrt()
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
