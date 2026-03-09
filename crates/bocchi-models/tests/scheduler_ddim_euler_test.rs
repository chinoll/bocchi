use bocchi_core::{CpuBackend, Shape, Tensor};
use bocchi_models::schedulers::{
    DDIMScheduler, EulerDiscreteScheduler, Scheduler, SchedulerConfig,
};

// ---------------------------------------------------------------------------
// DDIM tests
// ---------------------------------------------------------------------------

#[test]
fn test_ddim_timesteps() {
    let config = SchedulerConfig {
        num_train_timesteps: 1000,
        beta_start: 0.00085,
        beta_end: 0.012,
        ..Default::default()
    };
    let mut scheduler = DDIMScheduler::new(config);
    scheduler.set_timesteps(20);

    let timesteps = scheduler.timesteps();
    assert_eq!(timesteps.len(), 20);
    // Timesteps should be in descending order
    assert!(timesteps[0] > timesteps[timesteps.len() - 1]);
    for i in 1..timesteps.len() {
        assert!(
            timesteps[i] < timesteps[i - 1],
            "timesteps should be strictly descending: {} >= {} at index {}",
            timesteps[i],
            timesteps[i - 1],
            i,
        );
    }
}

#[test]
fn test_ddim_step_deterministic() {
    let backend = CpuBackend;
    let config = SchedulerConfig::default();
    let mut scheduler = DDIMScheduler::new(config);
    assert_eq!(scheduler.eta(), 0.0, "default eta should be 0.0");
    scheduler.set_timesteps(20);

    let model_output =
        Tensor::from_vec(vec![0.1f32; 4], Shape::new(vec![1, 1, 2, 2]), &backend).unwrap();
    let sample =
        Tensor::from_vec(vec![1.0f32; 4], Shape::new(vec![1, 1, 2, 2]), &backend).unwrap();

    let t = scheduler.timesteps()[5]; // some middle timestep
    let output = scheduler.step(&model_output, t, &sample);
    assert!(output.is_ok());
    let output = output.unwrap();
    assert_eq!(output.prev_sample.shape().dims(), &[1, 1, 2, 2]);
    assert!(
        output.pred_original_sample.is_some(),
        "DDIM should always produce a predicted original sample"
    );

    // Deterministic: running twice with same inputs should give same result
    let output2 = scheduler.step(&model_output, t, &sample).unwrap();
    let v1 = output.prev_sample.to_vec_f32().unwrap();
    let v2 = output2.prev_sample.to_vec_f32().unwrap();
    for (a, b) in v1.iter().zip(v2.iter()) {
        assert!(
            (a - b).abs() < 1e-6,
            "deterministic DDIM should produce identical results"
        );
    }
}

#[test]
fn test_ddim_add_noise() {
    let backend = CpuBackend;
    let config = SchedulerConfig::default();
    let mut scheduler = DDIMScheduler::new(config);
    scheduler.set_timesteps(20);

    let sample =
        Tensor::from_vec(vec![1.0f32; 4], Shape::new(vec![1, 1, 2, 2]), &backend).unwrap();
    let noise =
        Tensor::from_vec(vec![0.5f32; 4], Shape::new(vec![1, 1, 2, 2]), &backend).unwrap();

    let noisy = scheduler.add_noise(&sample, &noise, scheduler.timesteps()[0]);
    assert!(noisy.is_ok());
    let noisy = noisy.unwrap();
    assert_eq!(noisy.shape().dims(), &[1, 1, 2, 2]);
}

#[test]
fn test_ddim_with_eta() {
    let config = SchedulerConfig::default();
    let scheduler = DDIMScheduler::with_eta(config, 0.5);
    assert!((scheduler.eta() - 0.5).abs() < f64::EPSILON);
}

#[test]
fn test_ddim_name() {
    let config = SchedulerConfig::default();
    let scheduler = DDIMScheduler::new(config);
    assert_eq!(Scheduler::<CpuBackend>::name(&scheduler), "ddim");
}

// ---------------------------------------------------------------------------
// Euler discrete tests
// ---------------------------------------------------------------------------

#[test]
fn test_euler_timesteps() {
    let config = SchedulerConfig {
        num_train_timesteps: 1000,
        beta_start: 0.00085,
        beta_end: 0.012,
        ..Default::default()
    };
    let mut scheduler = EulerDiscreteScheduler::new(config);
    scheduler.set_timesteps(20);

    let timesteps = scheduler.timesteps();
    assert_eq!(timesteps.len(), 20);
    // Timesteps should be in descending order
    assert!(timesteps[0] > timesteps[timesteps.len() - 1]);
    for i in 1..timesteps.len() {
        assert!(
            timesteps[i] < timesteps[i - 1],
            "timesteps should be strictly descending: {} >= {} at index {}",
            timesteps[i],
            timesteps[i - 1],
            i,
        );
    }
}

#[test]
fn test_euler_step() {
    let backend = CpuBackend;
    let config = SchedulerConfig::default();
    let mut scheduler = EulerDiscreteScheduler::new(config);
    scheduler.set_timesteps(20);

    let model_output =
        Tensor::from_vec(vec![0.1f32; 4], Shape::new(vec![1, 1, 2, 2]), &backend).unwrap();
    let sample =
        Tensor::from_vec(vec![1.0f32; 4], Shape::new(vec![1, 1, 2, 2]), &backend).unwrap();

    let t = scheduler.timesteps()[5]; // some middle timestep
    let output = scheduler.step(&model_output, t, &sample);
    assert!(output.is_ok());
    let output = output.unwrap();
    assert_eq!(output.prev_sample.shape().dims(), &[1, 1, 2, 2]);

    // The output should differ from the input
    let out_vals = output.prev_sample.to_vec_f32().unwrap();
    let in_vals = sample.to_vec_f32().unwrap();
    let any_changed = out_vals
        .iter()
        .zip(in_vals.iter())
        .any(|(a, b)| (a - b).abs() > 1e-8);
    assert!(any_changed, "Euler step should modify the sample");
}

#[test]
fn test_euler_sigmas_decreasing() {
    let config = SchedulerConfig::default();
    let mut scheduler = EulerDiscreteScheduler::new(config);
    scheduler.set_timesteps(20);

    let sigmas = scheduler.sigmas();
    // Should have num_inference_steps + 1 sigmas (terminal 0)
    assert_eq!(sigmas.len(), 21, "should have 20 sigmas + 1 terminal");
    assert!(
        (sigmas[sigmas.len() - 1]).abs() < f64::EPSILON,
        "terminal sigma should be 0.0"
    );
    // Sigmas should be decreasing (since timesteps are descending)
    for i in 1..sigmas.len() {
        assert!(
            sigmas[i] <= sigmas[i - 1],
            "sigmas should be non-increasing: sigma[{}]={} > sigma[{}]={}",
            i,
            sigmas[i],
            i - 1,
            sigmas[i - 1],
        );
    }
}

#[test]
fn test_euler_add_noise() {
    let backend = CpuBackend;
    let config = SchedulerConfig::default();
    let mut scheduler = EulerDiscreteScheduler::new(config);
    scheduler.set_timesteps(20);

    let sample =
        Tensor::from_vec(vec![1.0f32; 4], Shape::new(vec![1, 1, 2, 2]), &backend).unwrap();
    let noise =
        Tensor::from_vec(vec![0.5f32; 4], Shape::new(vec![1, 1, 2, 2]), &backend).unwrap();

    let noisy = scheduler.add_noise(&sample, &noise, scheduler.timesteps()[0]);
    assert!(noisy.is_ok());
    let noisy = noisy.unwrap();
    assert_eq!(noisy.shape().dims(), &[1, 1, 2, 2]);
}

#[test]
fn test_euler_name() {
    let config = SchedulerConfig::default();
    let scheduler = EulerDiscreteScheduler::new(config);
    assert_eq!(Scheduler::<CpuBackend>::name(&scheduler), "euler");
}
