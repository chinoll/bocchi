use bocchi_core::{CpuBackend, Shape, Tensor};
use bocchi_models::schedulers::{DDPMScheduler, Scheduler, SchedulerConfig};

#[test]
fn test_ddpm_timesteps() {
    let config = SchedulerConfig {
        num_train_timesteps: 1000,
        beta_start: 0.00085,
        beta_end: 0.012,
        ..Default::default()
    };
    let mut scheduler = DDPMScheduler::new(config);
    scheduler.set_timesteps(20);

    let timesteps = scheduler.timesteps();
    assert_eq!(timesteps.len(), 20);
    assert!(timesteps[0] > timesteps[timesteps.len() - 1]);
}

#[test]
fn test_ddpm_add_noise() {
    let backend = CpuBackend;
    let config = SchedulerConfig::default();
    let mut scheduler = DDPMScheduler::new(config);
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
fn test_ddpm_step() {
    let backend = CpuBackend;
    let config = SchedulerConfig::default();
    let mut scheduler = DDPMScheduler::new(config);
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
}

#[test]
fn test_ddpm_betas_range() {
    let config = SchedulerConfig::default();
    let scheduler = DDPMScheduler::new(config);
    // Verify alphas_cumprod are monotonically decreasing
    let acp = scheduler.alphas_cumprod();
    for i in 1..acp.len() {
        assert!(
            acp[i] < acp[i - 1],
            "alphas_cumprod should be monotonically decreasing"
        );
    }
}
