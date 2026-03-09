use bocchi_core::rl::SamplingMode;
use bocchi_core::tensor::Tensor;
use bocchi_core::{Backend, Result};

/// Compute the log probability of a denoising transition for epsilon-prediction
/// diffusion models.
///
/// Given predicted noise and the actual transition x_t -> x_{t-1}, computes
/// log p(x_{t-1} | x_t, noise_pred).
///
/// # Arguments
///
/// * `sample` - x_t, the current noisy sample at timestep t
/// * `prev_sample` - x_{t-1}, the next (less noisy) sample
/// * `noise_pred` - model's noise prediction at timestep t
/// * `alpha_prod_t` - cumulative product of alphas at timestep t
/// * `alpha_prod_t_prev` - cumulative product of alphas at timestep t-1
/// * `mode` - ODE (deterministic) or SDE (stochastic) sampling mode
///
/// # Returns
///
/// Scalar log probability as f64.
pub fn compute_diffusion_log_prob<B: Backend>(
    sample: &Tensor<B>,
    prev_sample: &Tensor<B>,
    noise_pred: &Tensor<B>,
    alpha_prod_t: f64,
    alpha_prod_t_prev: f64,
    mode: &SamplingMode,
) -> Result<f64> {
    let sqrt_alpha_t = alpha_prod_t.sqrt();
    let sqrt_one_minus_alpha_t = (1.0 - alpha_prod_t).sqrt();
    let sqrt_alpha_prev = alpha_prod_t_prev.sqrt();

    // Predicted x0 = (x_t - sqrt(1 - alpha_t) * noise_pred) / sqrt(alpha_t)
    let pred_x0 = (&sample.mul_scalar(1.0 / sqrt_alpha_t)?
        + &noise_pred.mul_scalar(-sqrt_one_minus_alpha_t / sqrt_alpha_t)?)?;

    // Direction pointing to x_t
    let sqrt_one_minus_alpha_prev = (1.0 - alpha_prod_t_prev).sqrt();

    // Compute transition mean:
    // mu = sqrt(alpha_{t-1}) * pred_x0 + sqrt(1 - alpha_{t-1}) * noise_pred
    // (simplified DDIM form with eta=0)
    let mean = (&pred_x0.mul_scalar(sqrt_alpha_prev)?
        + &noise_pred.mul_scalar(sqrt_one_minus_alpha_prev)?)?;

    // Compute variance based on sampling mode
    let variance = match mode {
        SamplingMode::ODE => {
            // For ODE mode (deterministic), use a small variance for numerical stability.
            // The transition is essentially a delta distribution.
            1e-6
        }
        SamplingMode::SDE { noise_scale } => {
            // DDIM variance: sigma^2 = eta^2 * (1 - alpha_{t-1}) / (1 - alpha_t) * beta_t
            // In standard DDPM, alpha_prod decreases with timestep, so
            // alpha_prod_t < alpha_prod_t_prev when denoising t -> t-1.
            let beta_t = 1.0 - alpha_prod_t / alpha_prod_t_prev;
            let v = noise_scale * noise_scale * (1.0 - alpha_prod_t_prev) / (1.0 - alpha_prod_t) * beta_t;
            // Floor to a small positive value for numerical stability
            v.abs().max(1e-10)
        }
    };

    // diff = x_{t-1} - mean
    let diff = (prev_sample - &mean)?;
    let diff_vals = diff.to_vec_f32()?;

    let d = diff_vals.len() as f64;
    let sq_norm: f64 = diff_vals.iter().map(|x| (*x as f64) * (*x as f64)).sum();

    // log p = -0.5 * ||diff||^2 / sigma^2 - 0.5 * d * log(2*pi) - 0.5 * d * log(sigma^2)
    let log_prob =
        -0.5 * sq_norm / variance - 0.5 * d * (2.0 * std::f64::consts::PI).ln() - 0.5 * d * variance.ln();

    Ok(log_prob)
}

/// Compute log probability for a flow matching transition.
///
/// For flow matching models using velocity prediction, the transition mean is:
///   mu = x_t + dt * v_theta
///
/// In SDE mode a stochastic noise term is added, giving a Gaussian transition
/// distribution whose log probability we compute here.
///
/// # Arguments
///
/// * `sample` - x_t, the current sample
/// * `prev_sample` - x_{t-dt}, the next sample
/// * `velocity_pred` - v_theta, the model's velocity prediction
/// * `dt` - time step size (positive means forward in time)
/// * `mode` - ODE or SDE sampling mode
///
/// # Returns
///
/// Scalar log probability as f64.
pub fn compute_flow_log_prob<B: Backend>(
    sample: &Tensor<B>,
    prev_sample: &Tensor<B>,
    velocity_pred: &Tensor<B>,
    dt: f64,
    mode: &SamplingMode,
) -> Result<f64> {
    // Mean: mu = x_t + dt * v_theta
    let mean = (sample + &velocity_pred.mul_scalar(dt)?)?;

    let variance = match mode {
        SamplingMode::ODE => 1e-6,
        SamplingMode::SDE { noise_scale } => noise_scale * noise_scale * dt.abs(),
    };

    let diff = (prev_sample - &mean)?;
    let diff_vals = diff.to_vec_f32()?;

    let d = diff_vals.len() as f64;
    let sq_norm: f64 = diff_vals.iter().map(|x| (*x as f64) * (*x as f64)).sum();

    let log_prob =
        -0.5 * sq_norm / variance - 0.5 * d * (2.0 * std::f64::consts::PI).ln() - 0.5 * d * variance.ln();

    Ok(log_prob)
}
