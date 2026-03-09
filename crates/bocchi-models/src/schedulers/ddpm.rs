use bocchi_core::{Backend, Result};
use bocchi_core::tensor::Tensor;

use super::{PredictionType, Scheduler, SchedulerConfig, SchedulerOutput};

pub struct DDPMScheduler {
    config: SchedulerConfig,
    betas: Vec<f64>,
    alphas: Vec<f64>,
    alphas_cumprod: Vec<f64>,
    timesteps: Vec<f64>,
}

impl DDPMScheduler {
    pub fn new(config: SchedulerConfig) -> Self {
        let betas = compute_betas(&config);
        let alphas: Vec<f64> = betas.iter().map(|b| 1.0 - b).collect();
        let mut alphas_cumprod = Vec::with_capacity(alphas.len());
        let mut prod = 1.0;
        for &a in &alphas {
            prod *= a;
            alphas_cumprod.push(prod);
        }

        Self {
            config,
            betas,
            alphas,
            alphas_cumprod,
            timesteps: Vec::new(),
        }
    }

    pub fn alphas_cumprod(&self) -> &[f64] {
        &self.alphas_cumprod
    }

    pub fn set_timesteps(&mut self, num_inference_steps: usize) {
        let step_ratio =
            self.config.num_train_timesteps as f64 / num_inference_steps as f64;
        self.timesteps = (0..num_inference_steps)
            .rev()
            .map(|i| (i as f64 * step_ratio).round())
            .collect();
    }

    pub fn timesteps(&self) -> &[f64] {
        &self.timesteps
    }
}

impl<B: Backend> Scheduler<B> for DDPMScheduler {
    fn name(&self) -> &str {
        "ddpm"
    }

    fn set_timesteps(&mut self, num_inference_steps: usize) {
        DDPMScheduler::set_timesteps(self, num_inference_steps);
    }

    fn timesteps(&self) -> &[f64] {
        DDPMScheduler::timesteps(self)
    }

    fn step(
        &self,
        model_output: &Tensor<B>,
        timestep: f64,
        sample: &Tensor<B>,
    ) -> Result<SchedulerOutput<B>> {
        let t = timestep as usize;
        let alpha_prod_t = self.alphas_cumprod[t];
        let alpha_prod_t_prev = if t > 0 {
            self.alphas_cumprod[t - 1]
        } else {
            1.0
        };
        let beta_prod_t = 1.0 - alpha_prod_t;

        // Predict x0: x0 = (x_t - sqrt(1 - alpha_cumprod_t) * noise) / sqrt(alpha_cumprod_t)
        let sqrt_recip_alpha = 1.0 / alpha_prod_t.sqrt();
        let sqrt_beta = beta_prod_t.sqrt();

        let pred_original = (&(sample.mul_scalar(sqrt_recip_alpha)?)
            + &(model_output.mul_scalar(-sqrt_recip_alpha * sqrt_beta)?))?;

        // Compute coefficients for x_{t-1}
        let beta_t = self.betas[t];
        let coeff_x0 = beta_t * alpha_prod_t_prev.sqrt() / beta_prod_t;
        let coeff_xt =
            self.alphas[t].sqrt() * (1.0 - alpha_prod_t_prev) / beta_prod_t;

        let prev_sample = (&(pred_original.mul_scalar(coeff_x0)?)
            + &(sample.mul_scalar(coeff_xt)?))?;

        Ok(SchedulerOutput {
            prev_sample,
            pred_original_sample: Some(pred_original),
        })
    }

    fn add_noise(
        &self,
        original: &Tensor<B>,
        noise: &Tensor<B>,
        timestep: f64,
    ) -> Result<Tensor<B>> {
        let t = timestep as usize;
        let sqrt_alpha = self.alphas_cumprod[t].sqrt();
        let sqrt_one_minus_alpha = (1.0 - self.alphas_cumprod[t]).sqrt();

        let noisy = (&(original.mul_scalar(sqrt_alpha)?)
            + &(noise.mul_scalar(sqrt_one_minus_alpha)?))?;
        Ok(noisy)
    }

    fn prediction_type(&self) -> PredictionType {
        self.config.prediction_type
    }
}

fn compute_betas(config: &SchedulerConfig) -> Vec<f64> {
    match config.beta_schedule.as_str() {
        "linear" => {
            let step = (config.beta_end - config.beta_start)
                / (config.num_train_timesteps as f64 - 1.0);
            (0..config.num_train_timesteps)
                .map(|i| config.beta_start + i as f64 * step)
                .collect()
        }
        "scaled_linear" => {
            let start = config.beta_start.sqrt();
            let end = config.beta_end.sqrt();
            let step =
                (end - start) / (config.num_train_timesteps as f64 - 1.0);
            (0..config.num_train_timesteps)
                .map(|i| {
                    let v = start + i as f64 * step;
                    v * v
                })
                .collect()
        }
        _ => panic!("Unknown beta schedule: {}", config.beta_schedule),
    }
}
