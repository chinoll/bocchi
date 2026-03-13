pub mod ddim;
pub mod ddpm;
pub mod dpm_solver;
pub mod euler;
pub mod flow_match;

pub use ddim::DDIMScheduler;
pub use ddpm::DDPMScheduler;
pub use dpm_solver::DPMSolverPPScheduler;
pub use euler::EulerDiscreteScheduler;
pub use flow_match::FlowMatchEulerScheduler;

use bocchi_core::{Backend, Result};
use bocchi_core::tensor::Tensor;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PredictionType {
    Epsilon,
    VPrediction,
    FlowMatching,
}

impl Default for PredictionType {
    fn default() -> Self {
        Self::Epsilon
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SchedulerConfig {
    pub num_train_timesteps: usize,
    pub beta_start: f64,
    pub beta_end: f64,
    pub beta_schedule: String,
    pub prediction_type: PredictionType,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            num_train_timesteps: 1000,
            beta_start: 0.00085,
            beta_end: 0.012,
            beta_schedule: "scaled_linear".into(),
            prediction_type: PredictionType::Epsilon,
        }
    }
}

pub struct SchedulerOutput<B: Backend> {
    pub prev_sample: Tensor<B>,
    pub pred_original_sample: Option<Tensor<B>>,
}

pub trait Scheduler<B: Backend>: Send + Sync {
    fn name(&self) -> &str;
    fn set_timesteps(&mut self, num_inference_steps: usize);
    fn timesteps(&self) -> &[f64];
    /// Scale factor for the initial latent noise.
    fn init_noise_sigma(&self) -> f64 {
        1.0
    }
    /// Scale the model input at the given timestep.
    ///
    /// For Euler, this divides by `sqrt(sigma^2 + 1)`. Other schedulers
    /// return the input unchanged (scale factor = 1.0).
    fn scale_model_input(&self, _timestep: f64) -> f64 {
        1.0
    }
    fn step(
        &self,
        model_output: &Tensor<B>,
        timestep: f64,
        sample: &Tensor<B>,
    ) -> Result<SchedulerOutput<B>>;
    fn add_noise(
        &self,
        original: &Tensor<B>,
        noise: &Tensor<B>,
        timestep: f64,
    ) -> Result<Tensor<B>>;
    fn prediction_type(&self) -> PredictionType;
}

// ---------------------------------------------------------------------------
// Shared utility functions for scheduler implementations
// ---------------------------------------------------------------------------

/// Compute beta schedule values from a scheduler configuration.
pub(crate) fn compute_betas(config: &SchedulerConfig) -> Vec<f64> {
    match config.beta_schedule.as_str() {
        "linear" => {
            let step = (config.beta_end - config.beta_start)
                / (config.num_train_timesteps as f64 - 1.0);
            (0..config.num_train_timesteps)
                .map(|i| config.beta_start + i as f64 * step)
                .collect()
        }
        "scaled_linear" => {
            let start = config.beta_start.sqrt();
            let end = config.beta_end.sqrt();
            let step =
                (end - start) / (config.num_train_timesteps as f64 - 1.0);
            (0..config.num_train_timesteps)
                .map(|i| {
                    let v = start + i as f64 * step;
                    v * v
                })
                .collect()
        }
        _ => panic!("Unknown beta schedule: {}", config.beta_schedule),
    }
}

/// Compute the cumulative product of alphas (1 - beta) from a beta schedule.
pub(crate) fn compute_alphas_cumprod(betas: &[f64]) -> Vec<f64> {
    let mut alphas_cumprod = Vec::with_capacity(betas.len());
    let mut prod = 1.0;
    for &b in betas {
        prod *= 1.0 - b;
        alphas_cumprod.push(prod);
    }
    alphas_cumprod
}
