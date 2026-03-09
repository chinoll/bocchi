use bocchi_core::CpuBackend;
use bocchi_models::vae::decoder::{build_dummy_decoder, VaeConfig};

#[test]
fn test_vae_config_sd15_defaults() {
    let config = VaeConfig::sd15();
    assert_eq!(config.latent_channels, 4);
    assert_eq!(config.out_channels, 3);
    assert_eq!(config.block_out_channels, vec![128, 256, 512, 512]);
    assert_eq!(config.layers_per_block, 2);
    assert_eq!(config.norm_num_groups, 32);
}

#[test]
fn test_vae_decoder_dummy_construction() {
    let backend = CpuBackend;
    let config = VaeConfig::sd15();
    let decoder = build_dummy_decoder(&backend, &config);
    assert!(decoder.is_ok(), "Failed to construct dummy decoder: {:?}", decoder.err());

    let decoder = decoder.unwrap();

    // Verify post_quant_conv weight shape: [4, 4, 1, 1]
    assert_eq!(decoder.post_quant_conv().weight().shape().dims(), &[4, 4, 1, 1]);

    // Verify conv_in weight shape: [512, 4, 3, 3]
    assert_eq!(decoder.conv_in().weight().shape().dims(), &[512, 4, 3, 3]);

    // Verify conv_out weight shape: [3, 128, 3, 3]
    assert_eq!(decoder.conv_out().weight().shape().dims(), &[3, 128, 3, 3]);
}

#[test]
fn test_vae_decoder_mid_block_structure() {
    let backend = CpuBackend;
    let config = VaeConfig::sd15();
    let decoder = build_dummy_decoder(&backend, &config).unwrap();

    let mid = decoder.mid_block();

    // Mid block resnet1: both norms should have 512 channels
    assert_eq!(mid.resnet1().norm1().weight().shape().dims(), &[512]);
    assert_eq!(mid.resnet1().conv1().weight().shape().dims(), &[512, 512, 3, 3]);
    assert!(mid.resnet1().conv_shortcut().is_none());

    // Mid block resnet2
    assert_eq!(mid.resnet2().norm1().weight().shape().dims(), &[512]);
    assert_eq!(mid.resnet2().conv2().weight().shape().dims(), &[512, 512, 3, 3]);
    assert!(mid.resnet2().conv_shortcut().is_none());

    // Mid block attention
    assert_eq!(mid.attention().group_norm().weight().shape().dims(), &[512]);
}

#[test]
fn test_vae_decoder_up_blocks_structure() {
    let backend = CpuBackend;
    let config = VaeConfig::sd15();
    let decoder = build_dummy_decoder(&backend, &config).unwrap();

    let up_blocks = decoder.up_blocks();
    assert_eq!(up_blocks.len(), 4);

    // up_blocks are stored in processing order (reversed from weight index):
    // [0] = weight idx 3: 512->512, has upsampler
    // [1] = weight idx 2: 512->512, has upsampler
    // [2] = weight idx 1: 512->256, has upsampler
    // [3] = weight idx 0: 256->128, no upsampler

    // Block 0 (weight idx 3): 512 -> 512, 3 resnets, upsampler
    assert_eq!(up_blocks[0].resnets().len(), 3);
    assert!(up_blocks[0].upsampler().is_some());
    // First resnet in block takes mid_block output (512 channels)
    assert_eq!(up_blocks[0].resnets()[0].conv1().weight().shape().dims(), &[512, 512, 3, 3]);
    assert!(up_blocks[0].resnets()[0].conv_shortcut().is_none());

    // Block 1 (weight idx 2): 512 -> 512, 3 resnets, upsampler
    assert_eq!(up_blocks[1].resnets().len(), 3);
    assert!(up_blocks[1].upsampler().is_some());

    // Block 2 (weight idx 1): 512 -> 256, 3 resnets, upsampler
    assert_eq!(up_blocks[2].resnets().len(), 3);
    assert!(up_blocks[2].upsampler().is_some());
    // First resnet has 512 in, 256 out -> needs shortcut
    assert_eq!(up_blocks[2].resnets()[0].conv1().weight().shape().dims(), &[256, 512, 3, 3]);
    assert!(up_blocks[2].resnets()[0].conv_shortcut().is_some());
    let shortcut = up_blocks[2].resnets()[0].conv_shortcut().unwrap();
    assert_eq!(shortcut.weight().shape().dims(), &[256, 512, 1, 1]);
    // Subsequent resnets in this block: 256 -> 256, no shortcut
    assert_eq!(up_blocks[2].resnets()[1].conv1().weight().shape().dims(), &[256, 256, 3, 3]);
    assert!(up_blocks[2].resnets()[1].conv_shortcut().is_none());

    // Block 3 (weight idx 0): 256 -> 128, 3 resnets, no upsampler
    assert_eq!(up_blocks[3].resnets().len(), 3);
    assert!(up_blocks[3].upsampler().is_none());
    // First resnet has 256 in, 128 out -> needs shortcut
    assert_eq!(up_blocks[3].resnets()[0].conv1().weight().shape().dims(), &[128, 256, 3, 3]);
    assert!(up_blocks[3].resnets()[0].conv_shortcut().is_some());
    let shortcut = up_blocks[3].resnets()[0].conv_shortcut().unwrap();
    assert_eq!(shortcut.weight().shape().dims(), &[128, 256, 1, 1]);
}

#[test]
fn test_vae_decoder_conv_norm_out() {
    let backend = CpuBackend;
    let config = VaeConfig::sd15();
    let decoder = build_dummy_decoder(&backend, &config).unwrap();

    // conv_norm_out is GroupNorm(32, 128)
    assert_eq!(decoder.conv_norm_out().weight().shape().dims(), &[128]);
    assert_eq!(decoder.conv_norm_out().bias().shape().dims(), &[128]);
}

#[test]
fn test_vae_config_num_resnets_per_block() {
    let config = VaeConfig::sd15();
    // layers_per_block=2 means 2+1=3 resnets per up_block
    assert_eq!(config.layers_per_block + 1, 3);
}

// Note: Forward pass tests are intentionally omitted because CpuBackend
// has `todo!()` implementations for conv2d, group_norm, and attention.
// The tests above verify the model structure and weight shape correctness.
