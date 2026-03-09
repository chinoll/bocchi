use bocchi_core::rl::*;

#[test]
fn test_step_config_default() {
    let config = StepConfig::default();
    assert_eq!(config.mode, SamplingMode::ODE);
    assert!(!config.record_log_prob);
    assert!(!config.record_intermediate);
}

#[test]
fn test_noise_strategy_variants() {
    let _ = NoiseStrategy::Independent;
    let _ = NoiseStrategy::Shared;
    let _ = NoiseStrategy::Perturbed { sigma: 0.1 };
}

#[test]
fn test_adapter_type_variants() {
    let types = [
        AdapterType::LoRA,
        AdapterType::LoHA,
        AdapterType::LoKr,
        AdapterType::OFT,
        AdapterType::BOFT,
    ];
    assert_eq!(types.len(), 5);
}

#[test]
fn test_trajectory_config() {
    let config = TrajectoryConfig {
        num_trajectories: 4,
        noise_strategy: NoiseStrategy::Shared,
        step_mode_schedule: StepModeSchedule::Uniform(SamplingMode::ODE),
        record_all_steps: true,
        decode_latent: false,
    };
    assert_eq!(config.num_trajectories, 4);
    assert!(config.record_all_steps);
}

#[test]
fn test_step_mode_schedule_per_range() {
    let schedule = StepModeSchedule::PerRange(vec![
        (1.0, 0.5, SamplingMode::SDE { noise_scale: 1.0 }),
        (0.5, 0.0, SamplingMode::ODE),
    ]);
    match schedule {
        StepModeSchedule::PerRange(ranges) => assert_eq!(ranges.len(), 2),
        _ => panic!("Expected PerRange"),
    }
}
