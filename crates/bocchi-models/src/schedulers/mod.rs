pub mod ddpm;

pub use ddpm::DDPMScheduler;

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
