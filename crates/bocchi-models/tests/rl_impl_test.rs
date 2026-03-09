use bocchi_core::rl::{NoiseStrategy, SamplingMode, StepModeSchedule, TrajectoryConfig};
use bocchi_core::{CpuBackend, Shape, Tensor};
use bocchi_models::rl_impl::*;

// ---------------------------------------------------------------------------
// Log Prob — Diffusion
// ---------------------------------------------------------------------------

#[test]
fn test_diffusion_log_prob_ode() {
    let backend = CpuBackend;
    let shape = Shape::new(vec![1, 4]);
    let sample = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0], shape.clone(), &backend).unwrap();
    let prev_sample =
        Tensor::from_vec(vec![0.9, 1.9, 2.9, 3.9], shape.clone(), &backend).unwrap();
    let noise_pred =
        Tensor::from_vec(vec![0.1, 0.1, 0.1, 0.1], shape.clone(), &backend).unwrap();

    // alpha_prod_t < alpha_prod_t_prev (denoising direction: higher timestep
    // has smaller cumulative alpha).
    let log_prob = compute_diffusion_log_prob(
        &sample,
        &prev_sample,
        &noise_pred,
        0.85,
        0.9,
        &SamplingMode::ODE,
    )
    .unwrap();

    // Should return a finite number
    assert!(log_prob.is_finite(), "log_prob should be finite, got {log_prob}");
}

#[test]
fn test_diffusion_log_prob_sde() {
    let backend = CpuBackend;
    let shape = Shape::new(vec![1, 4]);
    let sample = Tensor::from_vec(vec![1.0; 4], shape.clone(), &backend).unwrap();
    let prev_sample = Tensor::from_vec(vec![0.9; 4], shape.clone(), &backend).unwrap();
    let noise_pred = Tensor::from_vec(vec![0.1; 4], shape.clone(), &backend).unwrap();

    // alpha_prod_t < alpha_prod_t_prev because we are denoising from higher
    // timestep t (more noise, smaller alpha) to lower timestep t-1 (less noise,
    // larger alpha).
    let log_prob = compute_diffusion_log_prob(
        &sample,
        &prev_sample,
        &noise_pred,
        0.85,
        0.9,
        &SamplingMode::SDE { noise_scale: 1.0 },
    )
    .unwrap();

    assert!(log_prob.is_finite(), "log_prob should be finite, got {log_prob}");
    // Note: log probability density can be positive (density > 1 is allowed for
    // continuous distributions). We just verify it's finite and not NaN.
}

// ---------------------------------------------------------------------------
// Log Prob — Flow Matching
// ---------------------------------------------------------------------------

#[test]
fn test_flow_log_prob() {
    let backend = CpuBackend;
    let shape = Shape::new(vec![1, 4]);
    let sample = Tensor::from_vec(vec![1.0; 4], shape.clone(), &backend).unwrap();
    let prev_sample = Tensor::from_vec(vec![0.95; 4], shape.clone(), &backend).unwrap();
    let velocity = Tensor::from_vec(vec![-1.0; 4], shape.clone(), &backend).unwrap();

    let log_prob =
        compute_flow_log_prob(&sample, &prev_sample, &velocity, 0.05, &SamplingMode::ODE)
            .unwrap();

    assert!(log_prob.is_finite(), "log_prob should be finite, got {log_prob}");
}

// ---------------------------------------------------------------------------
// Trajectory — Noise Generation
// ---------------------------------------------------------------------------

#[test]
fn test_generate_initial_noise_independent() {
    let backend = CpuBackend;
    let shape = Shape::new(vec![1, 4, 8, 8]);
    let config = TrajectoryConfig {
        num_trajectories: 4,
        noise_strategy: NoiseStrategy::Independent,
        step_mode_schedule: StepModeSchedule::Uniform(SamplingMode::ODE),
        record_all_steps: false,
        decode_latent: false,
    };

    let noises = generate_initial_noise(&shape, &config, &backend).unwrap();
    assert_eq!(noises.len(), 4);
    assert_eq!(noises[0].shape().dims(), &[1, 4, 8, 8]);
}

#[test]
fn test_generate_initial_noise_shared() {
    let backend = CpuBackend;
    let shape = Shape::new(vec![1, 4, 8, 8]);
    let config = TrajectoryConfig {
        num_trajectories: 3,
        noise_strategy: NoiseStrategy::Shared,
        step_mode_schedule: StepModeSchedule::Uniform(SamplingMode::ODE),
        record_all_steps: false,
        decode_latent: false,
    };

    let noises = generate_initial_noise(&shape, &config, &backend).unwrap();
    assert_eq!(noises.len(), 3);
}

#[test]
fn test_generate_initial_noise_perturbed() {
    let backend = CpuBackend;
    let shape = Shape::new(vec![1, 4, 8, 8]);
    let config = TrajectoryConfig {
        num_trajectories: 5,
        noise_strategy: NoiseStrategy::Perturbed { sigma: 0.3 },
        step_mode_schedule: StepModeSchedule::Uniform(SamplingMode::ODE),
        record_all_steps: false,
        decode_latent: false,
    };

    let noises = generate_initial_noise(&shape, &config, &backend).unwrap();
    assert_eq!(noises.len(), 5);
    assert_eq!(noises[0].shape().dims(), &[1, 4, 8, 8]);
}

// ---------------------------------------------------------------------------
// Trajectory — Sampling Mode Schedule
// ---------------------------------------------------------------------------

#[test]
fn test_get_sampling_mode_uniform() {
    let schedule = StepModeSchedule::Uniform(SamplingMode::ODE);
    assert_eq!(get_sampling_mode(&schedule, 0.5, 0), SamplingMode::ODE);
}

#[test]
fn test_get_sampling_mode_per_range() {
    let schedule = StepModeSchedule::PerRange(vec![
        (1.0, 0.5, SamplingMode::SDE { noise_scale: 1.0 }),
        (0.5, 0.0, SamplingMode::ODE),
    ]);

    let mode = get_sampling_mode(&schedule, 0.7, 0);
    assert!(matches!(mode, SamplingMode::SDE { .. }));

    let mode = get_sampling_mode(&schedule, 0.3, 5);
    assert!(matches!(mode, SamplingMode::ODE));
}

#[test]
fn test_get_sampling_mode_per_step() {
    let schedule = StepModeSchedule::PerStep(vec![
        SamplingMode::SDE { noise_scale: 0.5 },
        SamplingMode::ODE,
        SamplingMode::SDE { noise_scale: 1.0 },
    ]);

    assert!(matches!(
        get_sampling_mode(&schedule, 0.0, 0),
        SamplingMode::SDE { noise_scale } if (noise_scale - 0.5).abs() < 1e-10
    ));
    assert_eq!(get_sampling_mode(&schedule, 0.0, 1), SamplingMode::ODE);

    // Out of bounds falls back to ODE
    assert_eq!(get_sampling_mode(&schedule, 0.0, 10), SamplingMode::ODE);
}

// ---------------------------------------------------------------------------
// Trajectory — Branch Correlation
// ---------------------------------------------------------------------------

#[test]
fn test_branch_correlation() {
    let backend = CpuBackend;
    let shape = Shape::new(vec![4]);
    let base = Tensor::from_vec(vec![1.0; 4], shape.clone(), &backend).unwrap();
    let perturbation = Tensor::from_vec(vec![0.5; 4], shape.clone(), &backend).unwrap();

    let result = apply_branch_correlation(&base, &perturbation, 0.5).unwrap();
    assert_eq!(result.shape().dims(), &[4]);

    let vals = result.to_vec_f32().unwrap();
    // Expected: (1.0 + 0.5 * 0.5) / sqrt(1 + 0.25) = 1.25 / sqrt(1.25)
    let expected = 1.25 / (1.25_f64).sqrt();
    for v in &vals {
        assert!(
            (*v as f64 - expected).abs() < 1e-4,
            "expected ~{expected}, got {v}"
        );
    }
}

#[test]
fn test_branch_correlation_zero_scale() {
    let backend = CpuBackend;
    let shape = Shape::new(vec![4]);
    let base = Tensor::from_vec(vec![2.0; 4], shape.clone(), &backend).unwrap();
    let perturbation = Tensor::from_vec(vec![99.0; 4], shape.clone(), &backend).unwrap();

    // With scale=0, the perturbation should have no effect:
    // result = (base + 0 * perturbation) / sqrt(1 + 0) = base
    let result = apply_branch_correlation(&base, &perturbation, 0.0).unwrap();
    let vals = result.to_vec_f32().unwrap();
    for v in &vals {
        assert!(
            (*v - 2.0).abs() < 1e-6,
            "with zero scale, result should equal base, got {v}"
        );
    }
}
