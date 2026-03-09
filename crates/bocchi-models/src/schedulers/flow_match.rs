//! Flow Matching Euler scheduler.
//!
//! Flow Matching uses a linear interpolation path between data and noise:
//!   x_t = (1 - t) * x_0 + t * noise,   t in [0, 1]
//!
//! The model predicts velocity v = dx/dt = noise - x_0, and denoising uses
//! a simple Euler step along the ODE trajectory.
//!
//! This scheduler is used by Stable Diffusion 3, Flux, and other
//! rectified-flow / flow-matching models.

use bocchi_core::tensor::Tensor;
use bocchi_core::{Backend, Result};

use super::{PredictionType, Scheduler, SchedulerConfig, SchedulerOutput};

/// Flow Matching Euler scheduler.
///
/// Unlike diffusion-based schedulers (DDPM, DDIM, DPM-Solver++), this
/// scheduler does **not** use beta schedules or cumulative alpha products.
/// Instead it operates on a simple linear interpolation path and uses
/// Euler integration to follow the learned velocity field.
pub struct FlowMatchEulerScheduler {
    config: SchedulerConfig,
    timesteps: Vec<f64>,
    num_inference_steps: usize,
}

impl FlowMatchEulerScheduler {
    /// Create a new Flow Matching Euler scheduler.
    ///
    /// The `config.prediction_type` should be `PredictionType::FlowMatching`
    /// for correct operation. Other fields like `beta_start`/`beta_end` are
    /// ignored since flow matching does not use a beta schedule.
    pub fn new(config: SchedulerConfig) -> Self {
        Self {
            config,
            timesteps: Vec::new(),
            num_inference_steps: 0,
        }
    }

    /// Create a new Flow Matching Euler scheduler with sensible defaults.
    pub fn default_config() -> SchedulerConfig {
        SchedulerConfig {
            num_train_timesteps: 1000,
            beta_start: 0.0,   // unused
            beta_end: 0.0,     // unused
            beta_schedule: "none".into(), // unused
            prediction_type: PredictionType::FlowMatching,
        }
    }

    /// Set the number of inference steps and compute the timestep schedule.
    ///
    /// Timesteps are linearly spaced from 1.0 (full noise) down towards 0.0
    /// (clean data). Specifically: [1.0, 1 - 1/N, 1 - 2/N, ..., 1/N] where
    /// N = num_inference_steps.
    pub fn set_timesteps(&mut self, num_inference_steps: usize) {
        self.num_inference_steps = num_inference_steps;
        // Linearly spaced from 1.0 down to 1/N
        // Each step i gives timestep = 1.0 - i/N, for i = 0..N
        // This gives [1.0, (N-1)/N, (N-2)/N, ..., 1/N]
        self.timesteps = (0..num_inference_steps)
            .map(|i| 1.0 - i as f64 / num_inference_steps as f64)
            .collect();
    }

    /// Return the current timestep schedule.
    pub fn timesteps(&self) -> &[f64] {
        &self.timesteps
    }

    /// Get the next timestep (lower noise level) after the given one.
    fn get_next_timestep(&self, timestep: f64) -> f64 {
        let pos = self
            .timesteps
            .iter()
            .position(|&t| (t - timestep).abs() < 1e-9);
        match pos {
            Some(idx) if idx + 1 < self.timesteps.len() => self.timesteps[idx + 1],
            _ => 0.0, // Final step goes to t=0 (clean data)
        }
    }
}

impl<B: Backend> Scheduler<B> for FlowMatchEulerScheduler {
    fn name(&self) -> &str {
        "flow_match_euler"
    }

    fn set_timesteps(&mut self, num_inference_steps: usize) {
        FlowMatchEulerScheduler::set_timesteps(self, num_inference_steps);
    }

    fn timesteps(&self) -> &[f64] {
        FlowMatchEulerScheduler::timesteps(self)
    }

    fn step(
        &self,
        model_output: &Tensor<B>,
        timestep: f64,
        sample: &Tensor<B>,
    ) -> Result<SchedulerOutput<B>> {
        // The model predicts velocity: v = dx/dt
        //
        // Euler step:
        //   x_{t_next} = x_t + (t_next - t_current) * v
        //
        // Since t_next < t_current (we're denoising towards 0), dt is negative,
        // so this moves the sample towards the clean data.
        let t_next = self.get_next_timestep(timestep);
        let dt = t_next - timestep; // negative, since t_next < timestep

        // prev_sample = sample + dt * model_output
        let scaled_output = model_output.mul_scalar(dt)?;
        let prev_sample = (sample + &scaled_output)?;

        // For flow matching, we can estimate x0 from the velocity prediction:
        //   x_t = (1-t)*x_0 + t*noise
        //   v = noise - x_0
        //   => x_0 = x_t - t * v
        let pred_x0 = if timestep.abs() > 1e-12 {
            let x0_correction = model_output.mul_scalar(timestep)?;
            let x0 = (sample - &x0_correction)?;
            Some(x0)
        } else {
            Some(sample.clone())
        };

        Ok(SchedulerOutput {
            prev_sample,
            pred_original_sample: pred_x0,
        })
    }

    fn add_noise(
        &self,
        original: &Tensor<B>,
        noise: &Tensor<B>,
        timestep: f64,
    ) -> Result<Tensor<B>> {
        // Flow matching linear interpolation:
        //   x_t = (1 - t) * x_0 + t * noise
        let coeff_original = 1.0 - timestep;
        let coeff_noise = timestep;

        let noisy = (&(original.mul_scalar(coeff_original)?)
            + &(noise.mul_scalar(coeff_noise)?))?;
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
    fn test_timesteps_range() {
        let config = FlowMatchEulerScheduler::default_config();
        let mut scheduler = FlowMatchEulerScheduler::new(config);
        scheduler.set_timesteps(10);

        let ts = scheduler.timesteps();
        assert_eq!(ts.len(), 10);
        // First timestep should be 1.0
        assert!((ts[0] - 1.0).abs() < 1e-10);
        // Last timestep should be 1/N = 0.1
        assert!((ts[9] - 0.1).abs() < 1e-10);
        // Monotonically decreasing
        for i in 1..ts.len() {
            assert!(ts[i] < ts[i - 1]);
        }
    }
}
