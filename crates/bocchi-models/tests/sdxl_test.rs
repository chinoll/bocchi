use bocchi_models::clip::sdxl::SdxlClipConfig;
use bocchi_models::unet::sdxl::SdxlUNetConfig;

#[test]
fn test_sdxl_clip_config() {
    let config = SdxlClipConfig::sdxl_default();

    // CLIP-L should match SD1.5 defaults
    assert_eq!(config.clip_l.hidden_size, 768);
    assert_eq!(config.clip_l.num_hidden_layers, 12);
    assert_eq!(config.clip_l.num_attention_heads, 12);

    // CLIP-G is the larger model
    assert_eq!(config.clip_g.hidden_size, 1280);
    assert_eq!(config.clip_g.intermediate_size, 5120);
    assert_eq!(config.clip_g.num_attention_heads, 20);
    assert_eq!(config.clip_g.num_hidden_layers, 32);
    assert_eq!(config.clip_g.max_position_embeddings, 77);
}

#[test]
fn test_sdxl_unet_config() {
    let config = SdxlUNetConfig::sdxl_default();

    assert_eq!(config.in_channels, 4);
    assert_eq!(config.out_channels, 4);
    assert_eq!(config.cross_attention_dim, 2048);
    assert_eq!(config.block_out_channels, vec![320, 640, 1280]);
    assert_eq!(config.transformer_layers_per_block, vec![1, 2, 10]);
    assert_eq!(config.addition_embed_type, "text_time");
    assert_eq!(config.addition_time_embed_dim, 256);
}
