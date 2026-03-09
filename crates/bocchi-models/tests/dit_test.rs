use bocchi_models::dit::mmdit::MMDiTConfig;
use bocchi_models::dit::flux::FluxConfig;
use bocchi_core::CpuBackend;
use bocchi_models::dit::{MMDiTModel, FluxModel};

#[test]
fn test_mmdit_sd3_config() {
    let config = MMDiTConfig::sd3_medium();
    assert_eq!(config.hidden_size, 1536);
    assert_eq!(config.num_heads, 24);
    assert_eq!(config.num_layers, 24);
    assert_eq!(config.in_channels, 16);
    assert_eq!(config.context_dim, 4096);
}

#[test]
fn test_mmdit_model_construction() {
    let config = MMDiTConfig::sd3_medium();
    let model: MMDiTModel<CpuBackend> = MMDiTModel::new(config.clone());
    assert_eq!(model.config().hidden_size, 1536);
}

#[test]
fn test_flux_dev_config() {
    let config = FluxConfig::flux_dev();
    assert_eq!(config.hidden_size, 3072);
    assert_eq!(config.num_single_layers, 38);
    assert_eq!(config.num_double_layers, 19);
    assert!(config.guidance_embed);
    assert_eq!(config.axes_dim, vec![16, 56, 56]);
}

#[test]
fn test_flux_schnell_config() {
    let config = FluxConfig::flux_schnell();
    assert!(!config.guidance_embed);
    // Everything else same as dev
    assert_eq!(config.hidden_size, 3072);
}

#[test]
fn test_flux_model_construction() {
    let config = FluxConfig::flux_dev();
    let model: FluxModel<CpuBackend> = FluxModel::new(config);
    assert!(model.config().guidance_embed);
}
