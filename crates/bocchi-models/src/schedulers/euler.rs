// Stub: will be replaced by Task 10 (Euler Discrete scheduler implementation)

use bocchi_core::{Backend, Result};
use bocchi_core::tensor::Tensor;

use super::{PredictionType, Scheduler, SchedulerConfig, SchedulerOutput};

pub struct EulerDiscreteScheduler {
    config: SchedulerConfig,
    timesteps: Vec<f64>,
}

impl EulerDiscreteScheduler {
    pub fn new(config: SchedulerConfig) -> Self {
        Self {
            config,
            timesteps: Vec::new(),
        }
    }
}

impl<B: Backend> Scheduler<B> for EulerDiscreteScheduler {
    fn name(&self) -> &str {
        "euler"
    }

    fn set_timesteps(&mut self, _num_inference_steps: usize) {
        todo!("Task 10: Euler Discrete scheduler")
    }

    fn timesteps(&self) -> &[f64] {
        &self.timesteps
    }

    fn step(
        &self,
        _model_output: &Tensor<B>,
        _timestep: f64,
        _sample: &Tensor<B>,
    ) -> Result<SchedulerOutput<B>> {
        todo!("Task 10: Euler Discrete scheduler")
    }

    fn add_noise(
        &self,
        _original: &Tensor<B>,
        _noise: &Tensor<B>,
        _timestep: f64,
    ) -> Result<Tensor<B>> {
        todo!("Task 10: Euler Discrete scheduler")
    }

    fn prediction_type(&self) -> PredictionType {
        self.config.prediction_type
    }
}
