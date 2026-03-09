use bocchi_core::{Backend, Result};
use bocchi_core::tensor::Tensor;

use super::{PredictionType, Scheduler, SchedulerConfig, SchedulerOutput};
use super::{compute_alphas_cumprod, compute_betas};

/// DDIM (Denoising Diffusion Implicit Models) scheduler.
///
/// When `eta = 0.0` (the default), the sampling process is fully deterministic.
/// Setting `eta > 0.0` introduces stochasticity (not yet supported — kept for
/// future extension).
pub struct DDIMScheduler {
    config: SchedulerConfig,
    alphas_cumprod: Vec<f64>,
    timesteps: Vec<f64>,
    eta: f64,
}

impl DDIMScheduler {
    /// Create a new DDIM scheduler with `eta = 0.0` (deterministic).
    pub fn new(config: SchedulerConfig) -> Self {
        let betas = compute_betas(&config);
        let alphas_cumprod = compute_alphas_cumprod(&betas);

        Self {
            config,
            alphas_cumprod,
            timesteps: Vec::new(),
            eta: 0.0,
        }
    }

    /// Create a new DDIM scheduler with a custom `eta` value.
    ///
    /// `eta = 0.0` gives deterministic DDIM; `eta = 1.0` recovers DDPM.
    pub fn with_eta(config: SchedulerConfig, eta: f64) -> Self {
        let betas = compute_betas(&config);
        let alphas_cumprod = compute_alphas_cumprod(&betas);

        Self {
            config,
            alphas_cumprod,
            timesteps: Vec::new(),
            eta,
        }
    }

    /// Access the cumulative product of alphas.
    pub fn alphas_cumprod(&self) -> &[f64] {
        &self.alphas_cumprod
    }

    /// The eta parameter controlling stochasticity.
    pub fn eta(&self) -> f64 {
        self.eta
    }

    /// Compute evenly-spaced timesteps in descending order.
    pub fn set_timesteps(&mut self, num_inference_steps: usize) {
        let step_ratio =
            self.config.num_train_timesteps as f64 / num_inference_steps as f64;
        self.timesteps = (0..num_inference_steps)
            .rev()
            .map(|i| (i as f64 * step_ratio).round())
            .collect();
    }

    /// Return the current timestep schedule.
    pub fn timesteps(&self) -> &[f64] {
        &self.timesteps
    }
}

impl<B: Backend> Scheduler<B> for DDIMScheduler {
    fn name(&self) -> &str {
        "ddim"
    }

    fn set_timesteps(&mut self, num_inference_steps: usize) {
        DDIMScheduler::set_timesteps(self, num_inference_steps);
    }

    fn timesteps(&self) -> &[f64] {
        DDIMScheduler::timesteps(self)
    }

    fn step(
        &self,
        model_output: &Tensor<B>,
        timestep: f64,
        sample: &Tensor<B>,
    ) -> Result<SchedulerOutput<B>> {
        let t = timestep as usize;
        let alpha_prod_t = self.alphas_cumprod[t];

        // Find the previous timestep index
        let t_pos = self.timesteps.iter().position(|&ts| ts == timestep);
        let alpha_prod_t_prev = match t_pos {
            Some(pos) if pos + 1 < self.timesteps.len() => {
                let t_prev = self.timesteps[pos + 1] as usize;
                self.alphas_cumprod[t_prev]
            }
            _ => 1.0, // Final step (or not found): alpha at t=0 is 1.0
        };

        let sqrt_alpha_prod_t = alpha_prod_t.sqrt();
        let sqrt_one_minus_alpha_prod_t = (1.0 - alpha_prod_t).sqrt();

        // Predicted x0: (sample - sqrt(1 - alpha_t) * model_output) / sqrt(alpha_t)
        let pred_x0 = (&(sample.mul_scalar(1.0 / sqrt_alpha_prod_t)?)
            + &(model_output
                .mul_scalar(-sqrt_one_minus_alpha_prod_t / sqrt_alpha_prod_t)?))?;

        // Compute sigma for stochastic DDIM
        let sigma = if self.eta > 0.0 {
            self.eta
                * ((1.0 - alpha_prod_t_prev) / (1.0 - alpha_prod_t)).sqrt()
                * (1.0 - alpha_prod_t / alpha_prod_t_prev).sqrt()
        } else {
            0.0
        };

        // Direction pointing to x_t
        let dir_coeff = (1.0 - alpha_prod_t_prev - sigma * sigma).max(0.0).sqrt();
        let pred_dir = model_output.mul_scalar(dir_coeff)?;

        // Previous sample: sqrt(alpha_{t-1}) * pred_x0 + pred_dir
        let prev_sample = (&(pred_x0.mul_scalar(alpha_prod_t_prev.sqrt())?)
            + &pred_dir)?;

        Ok(SchedulerOutput {
            prev_sample,
            pred_original_sample: Some(pred_x0),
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
