//! Tests for the CLIP text encoder module.

use bocchi_core::{CpuBackend, Shape, Tensor};
use bocchi_core::nn::{LayerNorm, Linear};
use bocchi_models::clip::{
    ClipAttention, ClipConfig, ClipEncoderLayer, ClipMLP, ClipTextEmbeddings, ClipTextModel,
    ClipTokenizer,
};

// ---------------------------------------------------------------------------
// Config tests
// ---------------------------------------------------------------------------

#[test]
fn clip_config_sd15_has_correct_values() {
    let cfg = ClipConfig::sd15();
    assert_eq!(cfg.vocab_size, 49408);
    assert_eq!(cfg.hidden_size, 768);
    assert_eq!(cfg.intermediate_size, 3072);
    assert_eq!(cfg.num_hidden_layers, 12);
    assert_eq!(cfg.num_attention_heads, 12);
    assert_eq!(cfg.max_position_embeddings, 77);
    assert_eq!(cfg.head_dim(), 64);
}

// ---------------------------------------------------------------------------
// Tokenizer tests
// ---------------------------------------------------------------------------

#[test]
fn tokenizer_produces_correct_length() {
    let tok = ClipTokenizer::new();
    let tokens = tok.encode("a photo of a cat");
    assert_eq!(tokens.len(), 77);
}

#[test]
fn tokenizer_starts_with_sot() {
    let tok = ClipTokenizer::new();
    let tokens = tok.encode("hello");
    assert_eq!(tokens[0], 49406); // SOT
}

#[test]
fn tokenizer_has_eot() {
    let tok = ClipTokenizer::new();
    let tokens = tok.encode("hello");
    // SOT + 1 word + EOT at index 2
    assert_eq!(tokens[2], 49407); // EOT
}

#[test]
fn tokenizer_pads_with_zeros() {
    let tok = ClipTokenizer::new();
    let tokens = tok.encode("hello");
    // After EOT at index 2, rest should be zeros.
    assert!(tokens[3..].iter().all(|&t| t == 0));
}

#[test]
fn tokenizer_empty_string() {
    let tok = ClipTokenizer::new();
    let tokens = tok.encode("");
    assert_eq!(tokens.len(), 77);
    assert_eq!(tokens[0], 49406);
    assert_eq!(tokens[1], 49407);
    assert!(tokens[2..].iter().all(|&t| t == 0));
}

#[test]
fn tokenizer_deterministic() {
    let tok = ClipTokenizer::new();
    let a = tok.encode("a photo of a dog");
    let b = tok.encode("a photo of a dog");
    assert_eq!(a, b);
}

#[test]
fn tokenizer_custom_max_length() {
    let tok = ClipTokenizer::with_max_length(10);
    assert_eq!(tok.max_length(), 10);
    let tokens = tok.encode("foo bar baz");
    assert_eq!(tokens.len(), 10);
}

// ---------------------------------------------------------------------------
// Model construction tests
// ---------------------------------------------------------------------------

/// Helper: create a zero tensor with the given shape on the CPU backend.
fn zeros(dims: &[usize], backend: &CpuBackend) -> Tensor<CpuBackend> {
    let n: usize = dims.iter().product();
    Tensor::from_vec(vec![0.0f32; n], Shape::new(dims.to_vec()), backend).unwrap()
}

/// Helper: create a ones tensor with the given shape.
fn ones(dims: &[usize], backend: &CpuBackend) -> Tensor<CpuBackend> {
    let n: usize = dims.iter().product();
    Tensor::from_vec(vec![1.0f32; n], Shape::new(dims.to_vec()), backend).unwrap()
}

/// Helper: create a Linear layer with zero weights and optional zero bias.
fn zero_linear(
    in_features: usize,
    out_features: usize,
    with_bias: bool,
    backend: &CpuBackend,
) -> Linear<CpuBackend> {
    let weight = zeros(&[out_features, in_features], backend);
    let bias = if with_bias {
        Some(zeros(&[out_features], backend))
    } else {
        None
    };
    Linear::new(weight, bias)
}

/// Helper: create a LayerNorm with weight=1, bias=0.
fn unit_layer_norm(features: usize, backend: &CpuBackend) -> LayerNorm<CpuBackend> {
    let weight = ones(&[features], backend);
    let bias = zeros(&[features], backend);
    LayerNorm::new(weight, bias, 1e-5)
}

/// Build a tiny CLIP model for testing with the given config.
fn build_tiny_model(config: &ClipConfig, backend: &CpuBackend) -> ClipTextModel<CpuBackend> {
    let h = config.hidden_size;
    let inter = config.intermediate_size;
    let nh = config.num_attention_heads;
    let hd = config.head_dim();

    let token_emb = zeros(&[config.vocab_size, h], backend);
    let pos_emb = zeros(&[config.max_position_embeddings, h], backend);
    let embeddings = ClipTextEmbeddings::new(token_emb, pos_emb, h);

    let mut layers = Vec::new();
    for _ in 0..config.num_hidden_layers {
        let attn = ClipAttention::new(
            zero_linear(h, h, true, backend),
            zero_linear(h, h, true, backend),
            zero_linear(h, h, true, backend),
            zero_linear(h, h, true, backend),
            nh,
            hd,
        );
        let ln1 = unit_layer_norm(h, backend);
        let mlp = ClipMLP::new(
            zero_linear(h, inter, true, backend),
            zero_linear(inter, h, true, backend),
        );
        let ln2 = unit_layer_norm(h, backend);
        layers.push(ClipEncoderLayer::new(attn, ln1, mlp, ln2));
    }

    let final_ln = unit_layer_norm(h, backend);
    ClipTextModel::new(embeddings, layers, final_ln, config.clone())
}

#[test]
fn model_can_be_constructed_with_sd15_config() {
    let backend = CpuBackend;
    let config = ClipConfig::sd15();
    let model = build_tiny_model(&config, &backend);
    assert_eq!(model.config().vocab_size, 49408);
    assert_eq!(model.config().num_hidden_layers, 12);
}

#[test]
fn model_can_be_constructed_with_tiny_config() {
    let backend = CpuBackend;
    let config = ClipConfig {
        vocab_size: 10,
        hidden_size: 4,
        intermediate_size: 8,
        num_hidden_layers: 1,
        num_attention_heads: 2,
        max_position_embeddings: 5,
    };
    let model = build_tiny_model(&config, &backend);
    assert_eq!(model.config().hidden_size, 4);
    assert_eq!(model.config().head_dim(), 2);
}

// ---------------------------------------------------------------------------
// Embedding tests
// ---------------------------------------------------------------------------

#[test]
fn embeddings_produce_correct_shape() {
    let backend = CpuBackend;
    let h = 4;
    let vocab = 10;
    let max_pos = 5;

    // Fill with small nonzero values so we can verify addition.
    let tok_data: Vec<f32> = (0..vocab * h).map(|i| i as f32 * 0.01).collect();
    let pos_data: Vec<f32> = (0..max_pos * h).map(|i| i as f32 * 0.1).collect();

    let tok_emb = Tensor::from_vec(tok_data, Shape::new(vec![vocab, h]), &backend).unwrap();
    let pos_emb = Tensor::from_vec(pos_data, Shape::new(vec![max_pos, h]), &backend).unwrap();
    let embeddings = ClipTextEmbeddings::new(tok_emb, pos_emb, h);

    let token_ids = vec![0u32, 3, 7, 1, 2];
    let result = embeddings.forward(&token_ids, &backend).unwrap();

    assert_eq!(result.shape().dims(), &[1, 5, 4]);
}

#[test]
fn embeddings_values_are_sum_of_token_and_position() {
    let backend = CpuBackend;
    let h = 2;
    let vocab = 4;
    let max_pos = 3;

    // token_embedding: row i = [i*10, i*10+1]
    let tok_data = vec![
        0.0, 1.0,   // token 0
        10.0, 11.0,  // token 1
        20.0, 21.0,  // token 2
        30.0, 31.0,  // token 3
    ];
    // position_embedding: row i = [i*100, i*100+1]
    let pos_data = vec![
        0.0, 1.0,     // pos 0
        100.0, 101.0,  // pos 1
        200.0, 201.0,  // pos 2
    ];

    let tok_emb = Tensor::from_vec(tok_data, Shape::new(vec![vocab, h]), &backend).unwrap();
    let pos_emb = Tensor::from_vec(pos_data, Shape::new(vec![max_pos, h]), &backend).unwrap();
    let embeddings = ClipTextEmbeddings::new(tok_emb, pos_emb, h);

    // Encode token_ids = [2, 0, 3]
    let result = embeddings.forward(&[2, 0, 3], &backend).unwrap();
    let data = result.to_vec_f32().unwrap();

    // Position 0, token 2: [20+0, 21+1] = [20.0, 22.0]
    assert!((data[0] - 20.0).abs() < 1e-6);
    assert!((data[1] - 22.0).abs() < 1e-6);

    // Position 1, token 0: [0+100, 1+101] = [100.0, 102.0]
    assert!((data[2] - 100.0).abs() < 1e-6);
    assert!((data[3] - 102.0).abs() < 1e-6);

    // Position 2, token 3: [30+200, 31+201] = [230.0, 232.0]
    assert!((data[4] - 230.0).abs() < 1e-6);
    assert!((data[5] - 232.0).abs() < 1e-6);
}

// ---------------------------------------------------------------------------
// Attention tests (tiny, manual verification)
// ---------------------------------------------------------------------------

#[test]
fn attention_produces_correct_output_shape() {
    let backend = CpuBackend;
    let h = 4;
    let nh = 2;
    let hd = 2;
    let seq_len = 3;

    let attn = ClipAttention::new(
        zero_linear(h, h, true, &backend),
        zero_linear(h, h, true, &backend),
        zero_linear(h, h, true, &backend),
        zero_linear(h, h, true, &backend),
        nh,
        hd,
    );

    let input = zeros(&[1, seq_len, h], &backend);
    let output = attn.forward(&input).unwrap();
    assert_eq!(output.shape().dims(), &[1, seq_len, h]);
}

// ---------------------------------------------------------------------------
// MLP tests
// ---------------------------------------------------------------------------

#[test]
fn mlp_produces_correct_output_shape() {
    let backend = CpuBackend;
    let h = 4;
    let inter = 8;
    let seq_len = 3;

    let mlp = ClipMLP::new(
        zero_linear(h, inter, true, &backend),
        zero_linear(inter, h, true, &backend),
    );

    let input = zeros(&[1, seq_len, h], &backend);
    let output = mlp.forward(&input).unwrap();
    assert_eq!(output.shape().dims(), &[1, seq_len, h]);
}

// Note: Full forward pass tests are skipped because CpuBackend's layer_norm
// is not yet implemented (it hits a `todo!()`).  The forward pass will be
// testable once a CUDA backend or a CPU layer_norm implementation is available.
//
// For now we verify:
// - Config values
// - Tokenizer behaviour
// - Model construction with correct weight shapes
// - Embedding lookup correctness
// - Attention and MLP output shapes (with zero weights)
