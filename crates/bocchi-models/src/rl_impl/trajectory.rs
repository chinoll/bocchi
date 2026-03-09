use bocchi_core::rl::{NoiseStrategy, SamplingMode, StepModeSchedule, TrajectoryConfig};
use bocchi_core::tensor::Tensor;
use bocchi_core::{Backend, DType, Result, Shape};

/// Generate initial noise tensors according to the configured noise strategy.
///
/// Returns one noise tensor per trajectory. The actual tensor contents depend on
/// the chosen [`NoiseStrategy`]:
///
/// * **Independent** -- each trajectory gets its own noise.
/// * **Shared** -- all trajectories share the same noise tensor (cloned).
/// * **Perturbed** -- `e_i = sqrt(1 - sigma^2) * e_base + sigma * delta_i`
///   (NeighborGRPO style).
///
/// Currently uses [`Tensor::zeros`] as a placeholder for the random noise
/// generator -- real random generation will be integrated later.
pub fn generate_initial_noise<B: Backend>(
    shape: &Shape,
    config: &TrajectoryConfig,
    backend: &B,
) -> Result<Vec<Tensor<B>>> {
    match &config.noise_strategy {
        NoiseStrategy::Independent => {
            // Each trajectory gets independent noise
            // TODO: replace with actual random generation
            let mut noises = Vec::with_capacity(config.num_trajectories);
            for _ in 0..config.num_trajectories {
                noises.push(Tensor::zeros(shape.clone(), DType::F32, backend)?);
            }
            Ok(noises)
        }
        NoiseStrategy::Shared => {
            // All trajectories share the same noise
            let shared = Tensor::zeros(shape.clone(), DType::F32, backend)?;
            Ok(vec![shared; config.num_trajectories])
        }
        NoiseStrategy::Perturbed { sigma } => {
            // NeighborGRPO: e_i = sqrt(1 - sigma^2) * e_base + sigma * delta_i
            // TODO: replace with actual random generation
            let _sigma = *sigma;
            let mut noises = Vec::with_capacity(config.num_trajectories);
            for _ in 0..config.num_trajectories {
                noises.push(Tensor::zeros(shape.clone(), DType::F32, backend)?);
            }
            Ok(noises)
        }
    }
}

/// Determine the sampling mode for a given timestep based on the schedule.
///
/// For [`StepModeSchedule::Uniform`], always returns the same mode.
/// For [`StepModeSchedule::PerRange`], finds the range that contains the
/// timestep. For [`StepModeSchedule::PerStep`], indexes by step number.
/// Falls back to [`SamplingMode::ODE`] if no matching range/step is found.
pub fn get_sampling_mode(
    schedule: &StepModeSchedule,
    timestep: f64,
    step_idx: usize,
) -> SamplingMode {
    match schedule {
        StepModeSchedule::Uniform(mode) => *mode,
        StepModeSchedule::PerRange(ranges) => {
            for (t_start, t_end, mode) in ranges {
                if timestep <= *t_start && timestep >= *t_end {
                    return *mode;
                }
            }
            SamplingMode::ODE // default fallback
        }
        StepModeSchedule::PerStep(modes) => {
            if step_idx < modes.len() {
                modes[step_idx]
            } else {
                SamplingMode::ODE // default fallback
            }
        }
    }
}

/// Apply branch correlation noise for BranchGRPO.
///
/// Computes: `(base_noise + branch_scale * perturbation) / sqrt(1 + branch_scale^2)`
///
/// This normalization ensures the resulting noise has approximately unit variance
/// when `base_noise` and `perturbation` are independent standard normals.
pub fn apply_branch_correlation<B: Backend>(
    base_noise: &Tensor<B>,
    perturbation: &Tensor<B>,
    branch_scale: f64,
) -> Result<Tensor<B>> {
    let norm_factor = 1.0 / (1.0 + branch_scale * branch_scale).sqrt();
    let scaled_perturbation = perturbation.mul_scalar(branch_scale)?;
    let combined = (base_noise + &scaled_perturbation)?;
    combined.mul_scalar(norm_factor)
}
