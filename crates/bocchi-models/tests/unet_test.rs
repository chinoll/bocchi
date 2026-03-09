//! Tests for the UNet 2D conditional model.
//!
//! Since CpuBackend has `todo!()` for conv2d, group_norm, and attention,
//! we cannot run forward passes. These tests verify configuration correctness
//! and structural properties only.

use bocchi_models::unet::UNetConfig;

#[test]
fn test_sd15_config_values() {
    let config = UNetConfig::sd15();

    assert_eq!(config.in_channels, 4);
    assert_eq!(config.out_channels, 4);
    assert_eq!(
        config.block_out_channels,
        vec![320, 640, 1280, 1280]
    );
    assert_eq!(config.cross_attention_dim, 768);
    assert_eq!(config.attention_head_dim, 8);
    assert_eq!(config.layers_per_block, 2);
    assert_eq!(config.time_embed_dim, 1280);
    assert_eq!(config.norm_num_groups, 32);
    assert_eq!(config.model_channels(), 320);
}

#[test]
fn test_sd15_config_model_channels() {
    let config = UNetConfig::sd15();
    // model_channels is the first element of block_out_channels
    assert_eq!(config.model_channels(), config.block_out_channels[0]);
    // time_embed_dim should be 4 * model_channels
    assert_eq!(config.time_embed_dim, 4 * config.model_channels());
}

#[test]
fn test_sinusoidal_embedding_shape() {
    use bocchi_core::CpuBackend;
    use bocchi_models::unet::blocks::sinusoidal_embedding;

    let backend = CpuBackend;
    let emb = sinusoidal_embedding(500.0, 320, &backend).unwrap();

    assert_eq!(emb.shape().dims(), &[1, 320]);
}

#[test]
fn test_sinusoidal_embedding_values() {
    use bocchi_core::CpuBackend;
    use bocchi_models::unet::blocks::sinusoidal_embedding;

    let backend = CpuBackend;
    let emb = sinusoidal_embedding(0.0, 4, &backend).unwrap();
    let data = emb.to_vec_f32().unwrap();

    // At timestep=0, cos(0)=1 for all freq, sin(0)=0 for all freq
    // First half (cos): [1.0, 1.0]
    // Second half (sin): [0.0, 0.0]
    assert_eq!(data.len(), 4);
    assert!((data[0] - 1.0).abs() < 1e-6, "cos(0) should be 1.0, got {}", data[0]);
    assert!((data[1] - 1.0).abs() < 1e-6, "cos(0) should be 1.0, got {}", data[1]);
    assert!(data[2].abs() < 1e-6, "sin(0) should be 0.0, got {}", data[2]);
    assert!(data[3].abs() < 1e-6, "sin(0) should be 0.0, got {}", data[3]);
}

#[test]
fn test_sinusoidal_embedding_nonzero_timestep() {
    use bocchi_core::CpuBackend;
    use bocchi_models::unet::blocks::sinusoidal_embedding;

    let backend = CpuBackend;
    let emb = sinusoidal_embedding(1.0, 320, &backend).unwrap();
    let data = emb.to_vec_f32().unwrap();

    // The embedding should not be all zeros or all ones at timestep 1
    let sum: f32 = data.iter().map(|x| x.abs()).sum();
    assert!(sum > 1.0, "embedding should be non-trivial at timestep 1");

    // Different timesteps should give different embeddings
    let emb2 = sinusoidal_embedding(500.0, 320, &backend).unwrap();
    let data2 = emb2.to_vec_f32().unwrap();

    let diff: f32 = data
        .iter()
        .zip(data2.iter())
        .map(|(a, b)| (a - b).abs())
        .sum();
    assert!(diff > 0.1, "different timesteps should produce different embeddings");
}

#[test]
fn test_config_clone() {
    let config = UNetConfig::sd15();
    let config2 = config.clone();
    assert_eq!(config.in_channels, config2.in_channels);
    assert_eq!(config.block_out_channels, config2.block_out_channels);
}
