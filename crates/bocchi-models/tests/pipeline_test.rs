use bocchi_models::pipeline::{Txt2ImgConfig, Txt2ImgPipeline};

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
