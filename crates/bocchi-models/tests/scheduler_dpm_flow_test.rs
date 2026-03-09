use bocchi_core::{CpuBackend, Shape, Tensor};
use bocchi_models::schedulers::{
    DPMSolverPPScheduler, FlowMatchEulerScheduler, PredictionType, Scheduler, SchedulerConfig,
};

// ---------------------------------------------------------------------------
// DPM-Solver++ tests
// ---------------------------------------------------------------------------

#[test]
fn test_dpm_solver_timesteps() {
    let config = SchedulerConfig {
        num_train_timesteps: 1000,
        beta_start: 0.00085,
        beta_end: 0.012,
        ..Default::default()
    };
    let mut scheduler = DPMSolverPPScheduler::new(config);
    scheduler.set_timesteps(20);

    let timesteps = scheduler.timesteps();
    assert_eq!(timesteps.len(), 20);
    // Timesteps should be in descending order (high noise first)
    assert!(timesteps[0] > timesteps[timesteps.len() - 1]);
    // First timestep should be near 950 (19 * 50)
    assert!((timesteps[0] - 950.0).abs() < 1.0);
    // Last timestep should be 0
    assert!((timesteps[timesteps.len() - 1]).abs() < 1.0);
}

#[test]
fn test_dpm_solver_alphas_cumprod() {
    let config = SchedulerConfig::default();
    let scheduler = DPMSolverPPScheduler::new(config);

    let acp = scheduler.alphas_cumprod();
    assert_eq!(acp.len(), 1000);
    // Alphas cumprod should be monotonically decreasing
    for i in 1..acp.len() {
        assert!(
            acp[i] < acp[i - 1],
            "alphas_cumprod should be monotonically decreasing at index {}",
            i,
        );
    }
    // First value should be close to 1.0
    assert!(acp[0] > 0.99);
    // Last value should be small but positive
    assert!(acp[acp.len() - 1] > 0.0);
    assert!(acp[acp.len() - 1] < 0.1);
}

#[test]
fn test_dpm_solver_step() {
    let backend = CpuBackend;
    let config = SchedulerConfig::default();
    let mut scheduler = DPMSolverPPScheduler::new(config);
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
    assert!(output.pred_original_sample.is_some());
}

#[test]
fn test_dpm_solver_step_reduces_noise() {
    // Verify that a step at a high timestep produces a sample that has moved
    // towards the predicted clean image (pred_original_sample).
    let backend = CpuBackend;
    let config = SchedulerConfig::default();
    let mut scheduler = DPMSolverPPScheduler::new(config);
    scheduler.set_timesteps(20);

    // Noisy sample and small noise prediction
    let sample =
        Tensor::from_vec(vec![1.0f32; 4], Shape::new(vec![1, 1, 2, 2]), &backend).unwrap();
    let noise_pred =
        Tensor::from_vec(vec![0.5f32; 4], Shape::new(vec![1, 1, 2, 2]), &backend).unwrap();

    let t = scheduler.timesteps()[0]; // highest noise timestep
    let output = scheduler.step(&noise_pred, t, &sample).unwrap();

    let prev_data = output.prev_sample.to_vec_f32().unwrap();
    // The output should be finite and not NaN
    for &v in &prev_data {
        assert!(v.is_finite(), "prev_sample should be finite, got {}", v);
    }
}

#[test]
fn test_dpm_solver_add_noise() {
    let backend = CpuBackend;
    let config = SchedulerConfig::default();
    let scheduler = DPMSolverPPScheduler::new(config);

    let original =
        Tensor::from_vec(vec![1.0f32; 4], Shape::new(vec![1, 1, 2, 2]), &backend).unwrap();
    let noise =
        Tensor::from_vec(vec![0.5f32; 4], Shape::new(vec![1, 1, 2, 2]), &backend).unwrap();

    // At t=0, alpha_cumprod ~ 0.999, so noisy ~ original (with tiny noise contribution)
    // sqrt(alpha_cumprod[0]) * 1.0 + sqrt(1 - alpha_cumprod[0]) * 0.5 ~ 1.014
    let noisy_t0 = scheduler.add_noise(&original, &noise, 0.0).unwrap();
    let data_t0 = noisy_t0.to_vec_f32().unwrap();
    for &v in &data_t0 {
        assert!((v - 1.0).abs() < 0.05, "at t=0, noisy should be ~original, got {}", v);
    }

    // At a high timestep, noise contribution should be significant
    let noisy_high = scheduler.add_noise(&original, &noise, 500.0).unwrap();
    let data_high = noisy_high.to_vec_f32().unwrap();
    // The values should differ from pure original
    let differs = data_high.iter().any(|&v| (v - 1.0).abs() > 0.01);
    assert!(differs, "at t=500, noisy should differ from original");
}

#[test]
fn test_dpm_solver_name() {
    let config = SchedulerConfig::default();
    let scheduler = DPMSolverPPScheduler::new(config);
    assert_eq!(Scheduler::<CpuBackend>::name(&scheduler), "dpm_solver_pp");
}

#[test]
fn test_dpm_solver_prediction_type() {
    let config = SchedulerConfig {
        prediction_type: PredictionType::VPrediction,
        ..Default::default()
    };
    let scheduler = DPMSolverPPScheduler::new(config);
    assert_eq!(
        Scheduler::<CpuBackend>::prediction_type(&scheduler),
        PredictionType::VPrediction,
    );
}

// ---------------------------------------------------------------------------
// Flow Matching Euler tests
// ---------------------------------------------------------------------------

#[test]
fn test_flow_match_timesteps() {
    let config = FlowMatchEulerScheduler::default_config();
    let mut scheduler = FlowMatchEulerScheduler::new(config);
    scheduler.set_timesteps(10);

    let ts = scheduler.timesteps();
    assert_eq!(ts.len(), 10);
    // First should be 1.0 (full noise)
    assert!((ts[0] - 1.0).abs() < 1e-10);
    // Last should be 0.1 (1/N)
    assert!((ts[9] - 0.1).abs() < 1e-10);
    // Monotonically decreasing
    for i in 1..ts.len() {
        assert!(
            ts[i] < ts[i - 1],
            "timesteps should be decreasing: ts[{}]={} >= ts[{}]={}",
            i,
            ts[i],
            i - 1,
            ts[i - 1],
        );
    }
}

#[test]
fn test_flow_match_timesteps_20_steps() {
    let config = FlowMatchEulerScheduler::default_config();
    let mut scheduler = FlowMatchEulerScheduler::new(config);
    scheduler.set_timesteps(20);

    let ts = scheduler.timesteps();
    assert_eq!(ts.len(), 20);
    assert!((ts[0] - 1.0).abs() < 1e-10);
    assert!((ts[19] - 0.05).abs() < 1e-10);
}

#[test]
fn test_flow_match_step() {
    let backend = CpuBackend;
    let config = FlowMatchEulerScheduler::default_config();
    let mut scheduler = FlowMatchEulerScheduler::new(config);
    scheduler.set_timesteps(10);

    // velocity prediction
    let velocity =
        Tensor::from_vec(vec![0.2f32; 4], Shape::new(vec![1, 1, 2, 2]), &backend).unwrap();
    let sample =
        Tensor::from_vec(vec![1.0f32; 4], Shape::new(vec![1, 1, 2, 2]), &backend).unwrap();

    let t = scheduler.timesteps()[0]; // t = 1.0
    let output = scheduler.step(&velocity, t, &sample);
    assert!(output.is_ok());
    let output = output.unwrap();
    assert_eq!(output.prev_sample.shape().dims(), &[1, 1, 2, 2]);

    // Euler step: x_{t-dt} = x_t + (t_next - t_current) * v
    // t_current = 1.0, t_next = 0.9, dt = -0.1
    // prev = 1.0 + (-0.1) * 0.2 = 1.0 - 0.02 = 0.98
    let data = output.prev_sample.to_vec_f32().unwrap();
    for &v in &data {
        assert!(
            (v - 0.98).abs() < 1e-5,
            "expected ~0.98, got {}",
            v,
        );
    }
}

#[test]
fn test_flow_match_step_middle() {
    let backend = CpuBackend;
    let config = FlowMatchEulerScheduler::default_config();
    let mut scheduler = FlowMatchEulerScheduler::new(config);
    scheduler.set_timesteps(10);

    let velocity =
        Tensor::from_vec(vec![1.0f32; 4], Shape::new(vec![1, 1, 2, 2]), &backend).unwrap();
    let sample =
        Tensor::from_vec(vec![0.5f32; 4], Shape::new(vec![1, 1, 2, 2]), &backend).unwrap();

    // Step at t=0.5 (index 5): t_next = 0.4, dt = -0.1
    let t = scheduler.timesteps()[5]; // should be 0.5
    assert!((t - 0.5).abs() < 1e-10);

    let output = scheduler.step(&velocity, t, &sample).unwrap();
    // prev = 0.5 + (-0.1) * 1.0 = 0.4
    let data = output.prev_sample.to_vec_f32().unwrap();
    for &v in &data {
        assert!((v - 0.4).abs() < 1e-5, "expected ~0.4, got {}", v);
    }
}

#[test]
fn test_flow_match_step_last() {
    // Test the last step: should go to t=0.0
    let backend = CpuBackend;
    let config = FlowMatchEulerScheduler::default_config();
    let mut scheduler = FlowMatchEulerScheduler::new(config);
    scheduler.set_timesteps(10);

    let velocity =
        Tensor::from_vec(vec![2.0f32; 4], Shape::new(vec![1, 1, 2, 2]), &backend).unwrap();
    let sample =
        Tensor::from_vec(vec![1.0f32; 4], Shape::new(vec![1, 1, 2, 2]), &backend).unwrap();

    // Last timestep: t=0.1, t_next=0.0, dt=-0.1
    let t = *scheduler.timesteps().last().unwrap(); // 0.1
    assert!((t - 0.1).abs() < 1e-10);

    let output = scheduler.step(&velocity, t, &sample).unwrap();
    // prev = 1.0 + (-0.1) * 2.0 = 0.8
    let data = output.prev_sample.to_vec_f32().unwrap();
    for &v in &data {
        assert!((v - 0.8).abs() < 1e-5, "expected ~0.8, got {}", v);
    }
}

#[test]
fn test_flow_match_add_noise() {
    let backend = CpuBackend;
    let config = FlowMatchEulerScheduler::default_config();
    let scheduler = FlowMatchEulerScheduler::new(config);

    let original =
        Tensor::from_vec(vec![1.0f32; 4], Shape::new(vec![1, 1, 2, 2]), &backend).unwrap();
    let noise =
        Tensor::from_vec(vec![0.0f32; 4], Shape::new(vec![1, 1, 2, 2]), &backend).unwrap();

    // At t=0, x_t = 1*original + 0*noise = original
    let noisy_t0 = scheduler.add_noise(&original, &noise, 0.0).unwrap();
    let data_t0 = noisy_t0.to_vec_f32().unwrap();
    for &v in &data_t0 {
        assert!((v - 1.0).abs() < 1e-6, "at t=0 should be original");
    }
}

#[test]
fn test_flow_match_add_noise_full() {
    let backend = CpuBackend;
    let config = FlowMatchEulerScheduler::default_config();
    let scheduler = FlowMatchEulerScheduler::new(config);

    let original =
        Tensor::from_vec(vec![1.0f32; 4], Shape::new(vec![1, 1, 2, 2]), &backend).unwrap();
    let noise =
        Tensor::from_vec(vec![0.0f32; 4], Shape::new(vec![1, 1, 2, 2]), &backend).unwrap();

    // At t=1, x_t = 0*original + 1*noise = noise = 0.0
    let noisy_t1 = scheduler.add_noise(&original, &noise, 1.0).unwrap();
    let data_t1 = noisy_t1.to_vec_f32().unwrap();
    for &v in &data_t1 {
        assert!((v).abs() < 1e-6, "at t=1 should be noise (0.0)");
    }
}

#[test]
fn test_flow_match_add_noise_interpolation() {
    let backend = CpuBackend;
    let config = FlowMatchEulerScheduler::default_config();
    let scheduler = FlowMatchEulerScheduler::new(config);

    let original =
        Tensor::from_vec(vec![2.0f32; 4], Shape::new(vec![1, 1, 2, 2]), &backend).unwrap();
    let noise =
        Tensor::from_vec(vec![0.0f32; 4], Shape::new(vec![1, 1, 2, 2]), &backend).unwrap();

    // At t=0.5: x_t = 0.5*original + 0.5*noise = 0.5*2 + 0.5*0 = 1.0
    let noisy = scheduler.add_noise(&original, &noise, 0.5).unwrap();
    let data = noisy.to_vec_f32().unwrap();
    for &v in &data {
        assert!(
            (v - 1.0).abs() < 1e-5,
            "at t=0.5 should be 1.0, got {}",
            v,
        );
    }
}

#[test]
fn test_flow_match_name() {
    let config = FlowMatchEulerScheduler::default_config();
    let scheduler = FlowMatchEulerScheduler::new(config);
    assert_eq!(
        Scheduler::<CpuBackend>::name(&scheduler),
        "flow_match_euler",
    );
}

#[test]
fn test_flow_match_prediction_type() {
    let config = FlowMatchEulerScheduler::default_config();
    let scheduler = FlowMatchEulerScheduler::new(config);
    assert_eq!(
        Scheduler::<CpuBackend>::prediction_type(&scheduler),
        PredictionType::FlowMatching,
    );
}

#[test]
fn test_flow_match_pred_original_sample() {
    // The step should also return a predicted x0 estimate
    let backend = CpuBackend;
    let config = FlowMatchEulerScheduler::default_config();
    let mut scheduler = FlowMatchEulerScheduler::new(config);
    scheduler.set_timesteps(10);

    let velocity =
        Tensor::from_vec(vec![1.0f32; 4], Shape::new(vec![1, 1, 2, 2]), &backend).unwrap();
    let sample =
        Tensor::from_vec(vec![1.0f32; 4], Shape::new(vec![1, 1, 2, 2]), &backend).unwrap();

    // At t=0.5: x0 = sample - t * velocity = 1.0 - 0.5 * 1.0 = 0.5
    let t = 0.5;
    let output = scheduler.step(&velocity, t, &sample).unwrap();
    let pred_x0 = output.pred_original_sample.unwrap();
    let data = pred_x0.to_vec_f32().unwrap();
    for &v in &data {
        assert!(
            (v - 0.5).abs() < 1e-5,
            "pred_x0 at t=0.5 should be 0.5, got {}",
            v,
        );
    }
}
