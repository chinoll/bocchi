use crate::tensor::Tensor;
use crate::{Backend, Result};

use super::types::*;

/// Trait for RL training framework integration.
/// Provides inference-side primitives needed by DDPO/GRPO family algorithms.
pub trait RLInferenceService<B: Backend>: Send + Sync {
    /// Raw noise prediction from the model.
    fn predict_noise(
        &self,
        latent: &Tensor<B>,
        timestep: f64,
        encoder_hidden_states: &Tensor<B>,
    ) -> Result<Tensor<B>>;

    /// Velocity prediction (for flow-matching models).
    fn predict_velocity(
        &self,
        latent: &Tensor<B>,
        timestep: f64,
        encoder_hidden_states: &Tensor<B>,
    ) -> Result<Tensor<B>>;

    /// Encode text prompt to hidden states.
    fn encode_text(&self, prompt: &str) -> Result<Tensor<B>>;

    /// Single denoising step with configurable mode (ODE/SDE) and optional log prob.
    fn denoising_step(
        &self,
        latent: &Tensor<B>,
        timestep: f64,
        encoder_hidden_states: &Tensor<B>,
        step_config: &StepConfig,
    ) -> Result<StepOutput<B>>;

    /// Sample multiple trajectories with configurable noise strategy.
    fn sample_trajectories(
        &self,
        prompt: &str,
        config: &TrajectoryConfig,
        num_inference_steps: usize,
    ) -> Result<Vec<Trajectory<B>>>;

    /// Resume denoising from an intermediate latent (for BranchGRPO).
    fn resume_denoising(
        &self,
        latent: &Tensor<B>,
        from_timestep: f64,
        encoder_hidden_states: &Tensor<B>,
        config: &TrajectoryConfig,
    ) -> Result<Vec<Trajectory<B>>>;

    /// Denoise from current state all the way to x_0 (for DenseGRPO reward estimation).
    fn denoise_to_x0(
        &self,
        latent: &Tensor<B>,
        from_timestep: f64,
        encoder_hidden_states: &Tensor<B>,
        decode: bool,
    ) -> Result<DenoiseOutput<B>>;

    /// Recompute log probabilities for a recorded trajectory with current model weights.
    fn recompute_log_probs(
        &self,
        trajectory: &Trajectory<B>,
        encoder_hidden_states: &Tensor<B>,
    ) -> Result<Vec<f64>>;

    /// Load an adapter (LoRA, LoHA, etc.) into the model.
    fn load_adapter(&mut self, config: AdapterConfig) -> Result<AdapterId>;

    /// Unload a previously loaded adapter.
    fn unload_adapter(&mut self, id: AdapterId) -> Result<()>;

    /// Set the scale for a loaded adapter.
    fn set_adapter_scale(&mut self, id: AdapterId, scale: f32) -> Result<()>;

    /// List all currently loaded adapters.
    fn list_adapters(&self) -> Vec<(AdapterId, AdapterInfo)>;
}
