//! DPM-Solver++ scheduler (first-order).
//!
//! DPM-Solver++ is an ODE solver designed for diffusion models that operates
//! in the data-prediction (x0) space. This implementation provides a first-order
//! solver which is mathematically equivalent to DDIM but uses the DPM-Solver++
//! parameterisation via log-SNR (lambda).
//!
//! Reference: Lu et al., "DPM-Solver++: Fast Solver for Guided Sampling of
//! Diffusion Probabilistic Models" (2022).

use bocchi_core::tensor::Tensor;
use bocchi_core::{Backend, Result};

use super::{compute_alphas_cumprod, compute_betas, PredictionType, Scheduler, SchedulerConfig, SchedulerOutput};

/// First-order DPM-Solver++ scheduler.
///
/// This scheduler uses the log-SNR (lambda) parameterisation to perform
/// denoising steps. Currently only first-order is implemented (equivalent
/// to DDIM). Second and third order multi-step variants require mutable
/// access in `step()` to store model output history, which the current
/// `Scheduler` trait does not support.
pub struct DPMSolverPPScheduler {
    config: SchedulerConfig,
    alphas_cumprod: Vec<f64>,
    timesteps: Vec<f64>,
    // TODO: For multi-step (order 2/3), we would need:
    //   order: usize,
    //   model_outputs: VecDeque<Tensor<B>>,  // requires generic or &mut step()
    //   step_index: usize,
}

impl DPMSolverPPScheduler {
    /// Create a new DPM-Solver++ scheduler with the given configuration.
    pub fn new(config: SchedulerConfig) -> Self {
        let betas = compute_betas(&config);
        let alphas_cumprod = compute_alphas_cumprod(&betas);

        Self {
            config,
            alphas_cumprod,
            timesteps: Vec::new(),
        }
    }

    /// Access the cumulative product of alphas.
    pub fn alphas_cumprod(&self) -> &[f64] {
        &self.alphas_cumprod
    }

    /// Set the number of inference steps and compute the timestep schedule.
    pub fn set_timesteps(&mut self, num_inference_steps: usize) {
        // DPM-Solver++ typically uses evenly-spaced timesteps in log-SNR space,
        // but for simplicity and compatibility we use linearly-spaced timesteps
        // matching the diffusers implementation.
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

    /// Compute log-SNR (lambda) for a given timestep index.
    ///
    /// lambda_t = log(alpha_t / sigma_t)
    /// where alpha_t = sqrt(alphas_cumprod[t]) and sigma_t = sqrt(1 - alphas_cumprod[t])
    fn lambda(&self, t: usize) -> f64 {
        let alpha_cumprod_t = self.alphas_cumprod[t];
        let alpha_t = alpha_cumprod_t.sqrt();
        let sigma_t = (1.0 - alpha_cumprod_t).sqrt();
        (alpha_t / sigma_t).ln()
    }

    /// Return the previous timestep for a given timestep index within the schedule.
    ///
    /// Finds the timestep that comes after the given one in the denoising
    /// process (i.e., the one with less noise).
    fn get_prev_timestep(&self, timestep: f64) -> f64 {
        // Find the position of this timestep in the schedule
        let pos = self
            .timesteps
            .iter()
            .position(|&t| (t - timestep).abs() < 0.5);
        match pos {
            Some(idx) if idx + 1 < self.timesteps.len() => self.timesteps[idx + 1],
            _ => 0.0,
        }
    }
}

impl<B: Backend> Scheduler<B> for DPMSolverPPScheduler {
    fn name(&self) -> &str {
        "dpm_solver_pp"
    }

    fn set_timesteps(&mut self, num_inference_steps: usize) {
        DPMSolverPPScheduler::set_timesteps(self, num_inference_steps);
    }

    fn timesteps(&self) -> &[f64] {
        DPMSolverPPScheduler::timesteps(self)
    }

    fn step(
        &self,
        model_output: &Tensor<B>,
        timestep: f64,
        sample: &Tensor<B>,
    ) -> Result<SchedulerOutput<B>> {
        let t = timestep as usize;
        let prev_t_f64 = self.get_prev_timestep(timestep);
        let s = prev_t_f64 as usize;

        let alpha_t = self.alphas_cumprod[t].sqrt();
        let sigma_t = (1.0 - self.alphas_cumprod[t]).sqrt();

        let alpha_s = self.alphas_cumprod[s].sqrt();
        let sigma_s = (1.0 - self.alphas_cumprod[s]).sqrt();

        let lambda_t = self.lambda(t);
        let lambda_s = self.lambda(s);
        let h = lambda_s - lambda_t;

        // Convert model output to x0 prediction based on prediction type.
        //
        // For epsilon prediction:
        //   x0 = (sample - sigma_t * eps) / alpha_t
        //
        // For v-prediction:
        //   x0 = alpha_t * sample - sigma_t * v
        let pred_x0 = match self.config.prediction_type {
            PredictionType::Epsilon => {
                // x0 = (x_t - sigma_t * eps) / alpha_t
                let scaled_noise = model_output.mul_scalar(sigma_t)?;
                let diff = (sample - &scaled_noise)?;
                diff.mul_scalar(1.0 / alpha_t)?
            }
            PredictionType::VPrediction => {
                // x0 = alpha_t * sample - sigma_t * model_output
                let term1 = sample.mul_scalar(alpha_t)?;
                let term2 = model_output.mul_scalar(sigma_t)?;
                (&term1 - &term2)?
            }
            PredictionType::FlowMatching => {
                // Flow matching models shouldn't use DPM-Solver++, but handle
                // gracefully: treat model_output as x0 directly.
                model_output.clone()
            }
        };

        // DPM-Solver++ first-order update:
        // x_s = (alpha_s / alpha_t) * x_t + sigma_s * (exp(-h) - 1) * pred_x0
        //
        // Note: h = lambda_s - lambda_t, and since s < t in noise level
        // (less noisy), lambda_s > lambda_t, so h > 0.
        // exp(-h) < 1, so (exp(-h) - 1) < 0.
        let ratio = alpha_s / alpha_t;
        let exp_neg_h = (-h).exp();
        let coeff_x0 = sigma_s * (exp_neg_h - 1.0);

        let scaled_sample = sample.mul_scalar(ratio)?;
        let scaled_x0 = pred_x0.mul_scalar(coeff_x0)?;
        let prev_sample = (&scaled_sample + &scaled_x0)?;

        // TODO: Implement second-order and third-order multi-step updates.
        // These require storing previous model outputs across steps, which
        // needs either &mut self in step() or external state management.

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
        // Forward diffusion: x_t = sqrt(alpha_cumprod_t) * x_0 + sqrt(1 - alpha_cumprod_t) * noise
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_lambda_monotonic() {
        let config = SchedulerConfig::default();
        let scheduler = DPMSolverPPScheduler::new(config);

        // Lambda (log-SNR) should be monotonically decreasing as t increases
        // (more noise = lower SNR = lower lambda)
        for i in 1..scheduler.alphas_cumprod.len() {
            let l_prev = scheduler.lambda(i - 1);
            let l_curr = scheduler.lambda(i);
            assert!(
                l_curr < l_prev,
                "lambda should decrease: lambda({}) = {} >= lambda({}) = {}",
                i,
                l_curr,
                i - 1,
                l_prev,
            );
        }
    }
}
