use std::path::PathBuf;

use crate::tensor::Tensor;
use crate::{Backend, DType};

/// Whether to use ODE (deterministic) or SDE (stochastic) mode for denoising.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SamplingMode {
    ODE,
    SDE { noise_scale: f64 },
}

/// Configuration for a single denoising step.
#[derive(Debug, Clone)]
pub struct StepConfig {
    pub mode: SamplingMode,
    pub record_log_prob: bool,
    pub record_intermediate: bool,
}

impl Default for StepConfig {
    fn default() -> Self {
        Self {
            mode: SamplingMode::ODE,
            record_log_prob: false,
            record_intermediate: false,
        }
    }
}

/// Output of a single denoising step.
pub struct StepOutput<B: Backend> {
    pub sample: Tensor<B>,
    pub log_prob: Option<f64>,
    pub predicted_x0: Option<Tensor<B>>,
}

/// Strategy for generating initial noise across a group of trajectories.
#[derive(Debug, Clone)]
pub enum NoiseStrategy {
    /// Each trajectory gets independent noise.
    Independent,
    /// All trajectories share the same initial noise.
    Shared,
    /// Perturbed noise: e_i = sqrt(1-s^2) * e* + s * d_i (NeighborGRPO).
    Perturbed { sigma: f64 },
}

/// Schedule for switching between ODE and SDE modes during denoising.
#[derive(Debug, Clone)]
pub enum StepModeSchedule {
    /// Same mode for all steps.
    Uniform(SamplingMode),
    /// Different modes for different timestep ranges.
    PerRange(Vec<(f64, f64, SamplingMode)>), // (t_start, t_end, mode)
    /// Per-step mode specification.
    PerStep(Vec<SamplingMode>),
}

/// Configuration for trajectory sampling.
#[derive(Debug, Clone)]
pub struct TrajectoryConfig {
    pub num_trajectories: usize,
    pub noise_strategy: NoiseStrategy,
    pub step_mode_schedule: StepModeSchedule,
    pub record_all_steps: bool,
    pub decode_latent: bool,
}

/// A single step in a trajectory (for recording/replay).
pub struct TrajectoryStep<B: Backend> {
    pub timestep: f64,
    pub sample: Tensor<B>,
    pub noise_pred: Tensor<B>,
    pub log_prob: Option<f64>,
}

/// A complete trajectory from initial noise to final sample.
pub struct Trajectory<B: Backend> {
    pub initial_noise: Tensor<B>,
    pub steps: Vec<TrajectoryStep<B>>,
    pub final_latent: Tensor<B>,
    pub final_image: Option<Tensor<B>>,
    pub total_log_prob: f64,
}

/// Output from denoise_to_x0.
pub struct DenoiseOutput<B: Backend> {
    pub latent: Tensor<B>,
    pub image: Option<Tensor<B>>,
}

/// Unique identifier for a loaded adapter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AdapterId(pub u64);

/// Type of adapter (LoRA, LoHA, etc.).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AdapterType {
    LoRA,
    LoHA,
    LoKr,
    OFT,
    BOFT,
}

/// Configuration for loading an adapter.
#[derive(Debug, Clone)]
pub struct AdapterConfig {
    pub adapter_type: AdapterType,
    pub path: PathBuf,
    pub scale: f32,
    pub dtype: Option<DType>,
}

/// Information about a loaded adapter.
#[derive(Debug, Clone)]
pub struct AdapterInfo {
    pub adapter_type: AdapterType,
    pub name: String,
    pub scale: f32,
    pub num_weights: usize,
}
