use bocchi_models::pipeline::{Txt2ImgConfig, Txt2ImgPipeline};
use bocchi_models::pipeline::img2img::{Img2ImgConfig, Img2ImgPipeline, InpaintConfig};

#[test]
fn test_txt2img_config_default() {
    let config = Txt2ImgConfig::default();
    assert_eq!(config.width, 512);
    assert_eq!(config.height, 512);
    assert_eq!(config.num_inference_steps, 20);
    assert!(config.seed.is_none());
}

#[test]
fn test_txt2img_config_custom() {
    let config = Txt2ImgConfig {
        width: 768,
        height: 512,
        num_inference_steps: 50,
        seed: Some(42),
    };
    assert_eq!(config.width, 768);
    assert_eq!(config.height, 512);
    assert_eq!(config.num_inference_steps, 50);
    assert_eq!(config.seed, Some(42));
}

#[test]
fn test_txt2img_config_clone() {
    let config = Txt2ImgConfig {
        width: 1024,
        height: 768,
        num_inference_steps: 30,
        seed: Some(123),
    };
    let cloned = config.clone();
    assert_eq!(cloned.width, config.width);
    assert_eq!(cloned.height, config.height);
    assert_eq!(cloned.num_inference_steps, config.num_inference_steps);
    assert_eq!(cloned.seed, config.seed);
}

#[test]
fn test_latent_dims_512x512() {
    let (h, w) = Txt2ImgPipeline::<bocchi_core::CpuBackend>::latent_dims(512, 512);
    assert_eq!(h, 64);
    assert_eq!(w, 64);
}

#[test]
fn test_latent_dims_768x512() {
    let (h, w) = Txt2ImgPipeline::<bocchi_core::CpuBackend>::latent_dims(768, 512);
    assert_eq!(h, 64);
    assert_eq!(w, 96);
}

#[test]
fn test_latent_dims_1024x1024() {
    let (h, w) = Txt2ImgPipeline::<bocchi_core::CpuBackend>::latent_dims(1024, 1024);
    assert_eq!(h, 128);
    assert_eq!(w, 128);
}

#[test]
fn test_latent_dims_256x256() {
    let (h, w) = Txt2ImgPipeline::<bocchi_core::CpuBackend>::latent_dims(256, 256);
    assert_eq!(h, 32);
    assert_eq!(w, 32);
}

// ---------------------------------------------------------------------------
// Img2Img config tests
// ---------------------------------------------------------------------------

#[test]
fn test_img2img_config_default() {
    let config = Img2ImgConfig::default();
    assert_eq!(config.num_inference_steps, 20);
    assert!((config.strength - 0.75).abs() < f32::EPSILON);
    assert!(config.seed.is_none());
}

#[test]
fn test_img2img_config_custom() {
    let config = Img2ImgConfig {
        num_inference_steps: 30,
        strength: 0.5,
        seed: Some(42),
    };
    assert_eq!(config.num_inference_steps, 30);
    assert!((config.strength - 0.5).abs() < f32::EPSILON);
    assert_eq!(config.seed, Some(42));
}

#[test]
fn test_img2img_config_clone() {
    let config = Img2ImgConfig {
        num_inference_steps: 25,
        strength: 0.6,
        seed: Some(99),
    };
    let cloned = config.clone();
    assert_eq!(cloned.num_inference_steps, config.num_inference_steps);
    assert!((cloned.strength - config.strength).abs() < f32::EPSILON);
    assert_eq!(cloned.seed, config.seed);
}

#[test]
fn test_strength_clamping() {
    // strength should be between 0.0 and 1.0
    let config = Img2ImgConfig {
        strength: 0.0,
        ..Default::default()
    };
    assert!((config.strength).abs() < f32::EPSILON);
}

#[test]
fn test_strength_full() {
    // strength=1.0 should be equivalent to full denoising
    let config = Img2ImgConfig {
        strength: 1.0,
        ..Default::default()
    };
    assert!((config.strength - 1.0).abs() < f32::EPSILON);
}

// ---------------------------------------------------------------------------
// Inpaint config tests
// ---------------------------------------------------------------------------

#[test]
fn test_inpaint_config_default() {
    let config = InpaintConfig::default();
    assert_eq!(config.num_inference_steps, 20);
    assert!((config.strength - 1.0).abs() < f32::EPSILON);
    assert!(config.seed.is_none());
}

#[test]
fn test_inpaint_config_custom() {
    let config = InpaintConfig {
        num_inference_steps: 40,
        strength: 0.8,
        seed: Some(7),
    };
    assert_eq!(config.num_inference_steps, 40);
    assert!((config.strength - 0.8).abs() < f32::EPSILON);
    assert_eq!(config.seed, Some(7));
}

#[test]
fn test_inpaint_config_clone() {
    let config = InpaintConfig {
        num_inference_steps: 15,
        strength: 0.9,
        seed: Some(1234),
    };
    let cloned = config.clone();
    assert_eq!(cloned.num_inference_steps, config.num_inference_steps);
    assert!((cloned.strength - config.strength).abs() < f32::EPSILON);
    assert_eq!(cloned.seed, config.seed);
}

// ---------------------------------------------------------------------------
// Img2Img start-step computation tests
// ---------------------------------------------------------------------------

#[test]
fn test_compute_start_step_full_strength() {
    // strength=1.0 => start from step 0 (full denoising)
    let start = Img2ImgPipeline::<bocchi_core::CpuBackend>::compute_start_step(20, 1.0);
    assert_eq!(start, 0);
}

#[test]
fn test_compute_start_step_zero_strength() {
    // strength=0.0 => skip all steps (no denoising)
    let start = Img2ImgPipeline::<bocchi_core::CpuBackend>::compute_start_step(20, 0.0);
    assert_eq!(start, 20);
}

#[test]
fn test_compute_start_step_half_strength() {
    // strength=0.5 => start from step 10 (denoise the latter half)
    let start = Img2ImgPipeline::<bocchi_core::CpuBackend>::compute_start_step(20, 0.5);
    assert_eq!(start, 10);
}

#[test]
fn test_compute_start_step_clamps_above_one() {
    // strength > 1.0 should be clamped to 1.0
    let start = Img2ImgPipeline::<bocchi_core::CpuBackend>::compute_start_step(20, 1.5);
    assert_eq!(start, 0);
}

#[test]
fn test_compute_start_step_clamps_below_zero() {
    // strength < 0.0 should be clamped to 0.0
    let start = Img2ImgPipeline::<bocchi_core::CpuBackend>::compute_start_step(20, -0.5);
    assert_eq!(start, 20);
}
