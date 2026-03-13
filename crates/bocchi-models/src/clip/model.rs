//! CLIP text encoder model (CLIPTextModel) for Stable Diffusion 1.5.
//!
//! Implements the `openai/clip-vit-large-patch14` architecture used by SD1.5
//! to convert text prompts into conditioning embeddings.

use bocchi_core::nn::{LayerNorm, Linear, Module};
use bocchi_core::{Backend, Result, Shape, Tensor};
use bocchi_core::weights::SafeTensorsLoader;

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

/// Configuration for the CLIP text encoder.
#[derive(Debug, Clone)]
pub struct ClipConfig {
    /// Vocabulary size (number of token embeddings).
    pub vocab_size: usize,
    /// Dimensionality of the hidden representations.
    pub hidden_size: usize,
    /// Dimensionality of the MLP intermediate layer.
    pub intermediate_size: usize,
    /// Number of transformer encoder layers.
    pub num_hidden_layers: usize,
    /// Number of attention heads.
    pub num_attention_heads: usize,
    /// Maximum sequence length (position embeddings count).
    pub max_position_embeddings: usize,
}

impl ClipConfig {
    /// Return the configuration for Stable Diffusion 1.5
    /// (`openai/clip-vit-large-patch14`).
    pub fn sd15() -> Self {
        Self {
            vocab_size: 49408,
            hidden_size: 768,
            intermediate_size: 3072,
            num_hidden_layers: 12,
            num_attention_heads: 12,
            max_position_embeddings: 77,
        }
    }

    /// Dimension of each attention head.
    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_attention_heads
    }
}

// ---------------------------------------------------------------------------
// Embeddings
// ---------------------------------------------------------------------------

/// Token + position embeddings for CLIP.
pub struct ClipTextEmbeddings<B: Backend> {
    /// Token embedding weight matrix: `[vocab_size, hidden_size]`.
    token_embedding_weight: Tensor<B>,
    /// Position embedding weight matrix: `[max_position_embeddings, hidden_size]`.
    position_embedding_weight: Tensor<B>,
    hidden_size: usize,
}

impl<B: Backend> ClipTextEmbeddings<B> {
    /// Create embeddings from pre-loaded weight tensors.
    pub fn new(
        token_embedding_weight: Tensor<B>,
        position_embedding_weight: Tensor<B>,
        hidden_size: usize,
    ) -> Self {
        Self {
            token_embedding_weight,
            position_embedding_weight,
            hidden_size,
        }
    }

    /// Look up token and position embeddings for a sequence of token IDs.
    ///
    /// Returns a tensor of shape `[1, seq_len, hidden_size]`.
    pub fn forward(&self, token_ids: &[u32], backend: &B) -> Result<Tensor<B>> {
        let seq_len = token_ids.len();

        // Extract token embedding rows and position embedding rows, then sum.
        let tok_weight = self.token_embedding_weight.to_vec_f32()?;
        let pos_weight = self.position_embedding_weight.to_vec_f32()?;
        let h = self.hidden_size;

        let mut out = vec![0.0f32; seq_len * h];
        for (pos, &token_id) in token_ids.iter().enumerate() {
            let tid = token_id as usize;
            let tok_offset = tid * h;
            let pos_offset = pos * h;
            for j in 0..h {
                out[pos * h + j] = tok_weight[tok_offset + j] + pos_weight[pos_offset + j];
            }
        }

        // Shape: [1, seq_len, hidden_size]
        Tensor::from_vec(out, Shape::new(vec![1, seq_len, h]), backend)
    }
}

// ---------------------------------------------------------------------------
// Attention
// ---------------------------------------------------------------------------

/// Multi-head self-attention for CLIP encoder layers.
///
/// Uses causal (triangular) attention masking.  The implementation performs
/// manual Q*K^T*V computation via `matmul` so it works on backends where the
/// fused `attention` op is not yet available (e.g. CPU).
pub struct ClipAttention<B: Backend> {
    q_proj: Linear<B>,
    k_proj: Linear<B>,
    v_proj: Linear<B>,
    out_proj: Linear<B>,
    num_heads: usize,
    head_dim: usize,
}

impl<B: Backend> ClipAttention<B> {
    /// Create a new attention layer.
    pub fn new(
        q_proj: Linear<B>,
        k_proj: Linear<B>,
        v_proj: Linear<B>,
        out_proj: Linear<B>,
        num_heads: usize,
        head_dim: usize,
    ) -> Self {
        Self {
            q_proj,
            k_proj,
            v_proj,
            out_proj,
            num_heads,
            head_dim,
        }
    }

    /// Self-attention forward pass with causal masking.
    ///
    /// * `input` -- shape `[1, seq_len, hidden_size]`
    /// * returns -- shape `[1, seq_len, hidden_size]`
    pub fn forward(&self, input: &Tensor<B>) -> Result<Tensor<B>> {
        let dims = input.shape().dims();
        let seq_len = dims[1];
        let hidden = dims[2];
        let backend = input.backend().clone();

        // Project Q, K, V -- each [1, seq_len, hidden_size]
        // Linear expects [batch, in_features] or [batch, seq, in_features].
        // Our Linear.forward reshapes to 2D internally via broadcast_add, so
        // we reshape input to [seq_len, hidden] for the projection, then back.
        let input_2d = input.reshape(Shape::new(vec![seq_len, hidden]))?;
        let q = self.q_proj.forward(&input_2d)?; // [seq_len, hidden]
        let k = self.k_proj.forward(&input_2d)?;
        let v = self.v_proj.forward(&input_2d)?;

        // Manual multi-head attention via matmul.
        // We operate on the flat f32 data for the head splitting / causal mask
        // because the backend may not support reshape to 4D + batched matmul.
        let q_data = q.to_vec_f32()?;
        let k_data = k.to_vec_f32()?;
        let v_data = v.to_vec_f32()?;

        let nh = self.num_heads;
        let hd = self.head_dim;
        let scale = 1.0 / (hd as f32).sqrt();

        // Output buffer: [seq_len, hidden]
        let mut out_data = vec![0.0f32; seq_len * hidden];

        // For each head, compute scaled dot-product attention with causal mask.
        for h in 0..nh {
            let h_off = h * hd;

            // Compute attention scores: Q * K^T  ->  [seq_len, seq_len]
            let mut scores = vec![0.0f32; seq_len * seq_len];
            for i in 0..seq_len {
                for j in 0..seq_len {
                    if j > i {
                        // Causal mask: future positions get -inf
                        scores[i * seq_len + j] = f32::NEG_INFINITY;
                    } else {
                        let mut dot = 0.0f32;
                        for d in 0..hd {
                            dot += q_data[i * hidden + h_off + d]
                                * k_data[j * hidden + h_off + d];
                        }
                        scores[i * seq_len + j] = dot * scale;
                    }
                }
            }

            // Softmax over last dim (seq_len) for each query position.
            for i in 0..seq_len {
                let row = &mut scores[i * seq_len..(i + 1) * seq_len];
                let max_val = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.0f32;
                for v in row.iter_mut() {
                    *v = (*v - max_val).exp();
                    sum += *v;
                }
                if sum > 0.0 {
                    for v in row.iter_mut() {
                        *v /= sum;
                    }
                }
            }

            // Weighted sum of values: attn_weights * V  ->  [seq_len, hd]
            for i in 0..seq_len {
                for d in 0..hd {
                    let mut acc = 0.0f32;
                    for j in 0..seq_len {
                        acc += scores[i * seq_len + j]
                            * v_data[j * hidden + h_off + d];
                    }
                    out_data[i * hidden + h_off + d] = acc;
                }
            }
        }

        // Apply output projection.
        let attn_out = Tensor::from_vec(out_data, Shape::new(vec![seq_len, hidden]), &backend)?;
        let projected = self.out_proj.forward(&attn_out)?;

        // Reshape back to [1, seq_len, hidden].
        projected.reshape(Shape::new(vec![1, seq_len, hidden]))
    }
}

// ---------------------------------------------------------------------------
// MLP
// ---------------------------------------------------------------------------

/// Feed-forward MLP block for CLIP encoder layers.
///
/// Uses QuickGELU activation: `x * sigmoid(1.702 * x)`.
pub struct ClipMLP<B: Backend> {
    fc1: Linear<B>,
    fc2: Linear<B>,
}

impl<B: Backend> ClipMLP<B> {
    /// Create a new MLP block.
    pub fn new(fc1: Linear<B>, fc2: Linear<B>) -> Self {
        Self { fc1, fc2 }
    }

    /// Forward pass: `fc2(quick_gelu(fc1(x)))`.
    ///
    /// * `input` -- shape `[1, seq_len, hidden_size]`
    /// * returns -- shape `[1, seq_len, hidden_size]`
    pub fn forward(&self, input: &Tensor<B>) -> Result<Tensor<B>> {
        let dims = input.shape().dims();
        let seq_len = dims[1];
        let hidden = dims[2];

        // Flatten to [seq_len, hidden] for Linear.
        let x = input.reshape(Shape::new(vec![seq_len, hidden]))?;
        let x = self.fc1.forward(&x)?;

        // QuickGELU: x * sigmoid(1.702 * x)
        let x = quick_gelu(&x)?;

        let x = self.fc2.forward(&x)?;

        // Restore [1, seq_len, hidden].
        x.reshape(Shape::new(vec![1, seq_len, hidden]))
    }
}

/// QuickGELU activation: `x * sigmoid(1.702 * x)`.
fn quick_gelu<B: Backend>(x: &Tensor<B>) -> Result<Tensor<B>> {
    let scaled = x.mul_scalar(1.702)?;
    let gate = scaled.sigmoid()?;
    x * &gate
}

// ---------------------------------------------------------------------------
// Encoder layer
// ---------------------------------------------------------------------------

/// A single CLIP transformer encoder layer.
///
/// Uses pre-norm ordering:
/// ```text
/// residual = x
/// x = layer_norm1(x)
/// x = self_attn(x) + residual
/// residual = x
/// x = layer_norm2(x)
/// x = mlp(x) + residual
/// ```
pub struct ClipEncoderLayer<B: Backend> {
    self_attn: ClipAttention<B>,
    layer_norm1: LayerNorm<B>,
    mlp: ClipMLP<B>,
    layer_norm2: LayerNorm<B>,
}

impl<B: Backend> ClipEncoderLayer<B> {
    /// Create a new encoder layer.
    pub fn new(
        self_attn: ClipAttention<B>,
        layer_norm1: LayerNorm<B>,
        mlp: ClipMLP<B>,
        layer_norm2: LayerNorm<B>,
    ) -> Self {
        Self {
            self_attn,
            layer_norm1,
            mlp,
            layer_norm2,
        }
    }

    /// Forward pass.
    ///
    /// * `input` -- shape `[1, seq_len, hidden_size]`
    /// * returns -- shape `[1, seq_len, hidden_size]`
    pub fn forward(&self, input: &Tensor<B>) -> Result<Tensor<B>> {
        let dims = input.shape().dims();
        let seq_len = dims[1];
        let hidden = dims[2];

        // --- Self-attention block (pre-norm) ---
        let residual = input.clone();
        // LayerNorm operates on the last dim; flatten to [seq_len, hidden].
        let x = input.reshape(Shape::new(vec![seq_len, hidden]))?;
        let x = self.layer_norm1.forward(&x)?;
        let x = x.reshape(Shape::new(vec![1, seq_len, hidden]))?;
        let x = self.self_attn.forward(&x)?;
        let x = (&x + &residual)?;

        // --- MLP block (pre-norm) ---
        let residual = x.clone();
        let x2 = x.reshape(Shape::new(vec![seq_len, hidden]))?;
        let x2 = self.layer_norm2.forward(&x2)?;
        let x2 = x2.reshape(Shape::new(vec![1, seq_len, hidden]))?;
        let x2 = self.mlp.forward(&x2)?;
        let out = (&x2 + &residual)?;

        Ok(out)
    }
}

// ---------------------------------------------------------------------------
// Full CLIP text model
// ---------------------------------------------------------------------------

/// The full CLIP text encoder model.
///
/// Consists of token/position embeddings, a stack of transformer encoder
/// layers, and a final layer norm.
pub struct ClipTextModel<B: Backend> {
    embeddings: ClipTextEmbeddings<B>,
    encoder_layers: Vec<ClipEncoderLayer<B>>,
    final_layer_norm: LayerNorm<B>,
    config: ClipConfig,
}

impl<B: Backend> ClipTextModel<B> {
    /// Create a new CLIP text model from its constituent parts.
    pub fn new(
        embeddings: ClipTextEmbeddings<B>,
        encoder_layers: Vec<ClipEncoderLayer<B>>,
        final_layer_norm: LayerNorm<B>,
        config: ClipConfig,
    ) -> Self {
        Self {
            embeddings,
            encoder_layers,
            final_layer_norm,
            config,
        }
    }

    /// Return a reference to the model configuration.
    pub fn config(&self) -> &ClipConfig {
        &self.config
    }

    /// Encode a sequence of token IDs into text embeddings.
    ///
    /// * `token_ids` -- token ID sequence (length should equal
    ///   `config.max_position_embeddings`).
    /// * returns -- tensor of shape `[1, seq_len, hidden_size]`
    pub fn forward(&self, token_ids: &[u32]) -> Result<Tensor<B>> {
        let backend = self.embeddings.token_embedding_weight.backend().clone();
        let hidden = self.config.hidden_size;
        let seq_len = token_ids.len();

        // 1. Embeddings (token + position).
        let mut x = self.embeddings.forward(token_ids, &backend)?;
        x.debug_print("  clip: embeddings")?;

        // 2. Encoder layers.
        for (i, layer) in self.encoder_layers.iter().enumerate() {
            x = layer.forward(&x)?;
            x.debug_print(&format!("  clip: layer_{i}"))?;
        }

        // 3. Final layer norm.
        let x = x.reshape(Shape::new(vec![seq_len, hidden]))?;
        let x = self.final_layer_norm.forward(&x)?;
        let x = x.reshape(Shape::new(vec![1, seq_len, hidden]))?;
        x.debug_print("  clip: final_layer_norm")?;
        Ok(x)
    }

    /// Load a CLIP text model from a SafeTensors file.
    ///
    /// Weight names follow the SD1.5 convention, e.g.:
    /// - `text_model.embeddings.token_embedding.weight`
    /// - `text_model.encoder.layers.{i}.self_attn.q_proj.weight`
    /// - `text_model.final_layer_norm.weight`
    pub fn from_safetensors(
        loader: &SafeTensorsLoader,
        config: ClipConfig,
        backend: &B,
    ) -> Result<Self> {
        let h = config.hidden_size;

        // Helper closures for loading tensors.
        let load = |name: &str| -> Result<Tensor<B>> {
            let (storage, shape, dtype) = loader.load_tensor::<B>(name, backend)?;
            Ok(Tensor::from_storage(storage, shape, dtype, backend))
        };

        let load_linear = |prefix: &str| -> Result<Linear<B>> {
            let weight = load(&format!("{prefix}.weight"))?;
            let bias = load(&format!("{prefix}.bias")).ok();
            Ok(Linear::new(weight, bias))
        };

        let load_layer_norm = |prefix: &str| -> Result<LayerNorm<B>> {
            let weight = load(&format!("{prefix}.weight"))?;
            let bias = load(&format!("{prefix}.bias"))?;
            Ok(LayerNorm::new(weight, bias, 1e-5))
        };

        // --- Embeddings ---
        let token_emb = load("text_model.embeddings.token_embedding.weight")?;
        let pos_emb = load("text_model.embeddings.position_embedding.weight")?;
        let embeddings = ClipTextEmbeddings::new(token_emb, pos_emb, h);

        // --- Encoder layers ---
        let mut encoder_layers = Vec::with_capacity(config.num_hidden_layers);
        for i in 0..config.num_hidden_layers {
            let prefix = format!("text_model.encoder.layers.{i}");

            let q_proj = load_linear(&format!("{prefix}.self_attn.q_proj"))?;
            let k_proj = load_linear(&format!("{prefix}.self_attn.k_proj"))?;
            let v_proj = load_linear(&format!("{prefix}.self_attn.v_proj"))?;
            let out_proj = load_linear(&format!("{prefix}.self_attn.out_proj"))?;

            let self_attn = ClipAttention::new(
                q_proj,
                k_proj,
                v_proj,
                out_proj,
                config.num_attention_heads,
                config.head_dim(),
            );

            let layer_norm1 = load_layer_norm(&format!("{prefix}.layer_norm1"))?;
            let layer_norm2 = load_layer_norm(&format!("{prefix}.layer_norm2"))?;

            let fc1 = load_linear(&format!("{prefix}.mlp.fc1"))?;
            let fc2 = load_linear(&format!("{prefix}.mlp.fc2"))?;
            let mlp = ClipMLP::new(fc1, fc2);

            encoder_layers.push(ClipEncoderLayer::new(self_attn, layer_norm1, mlp, layer_norm2));
        }

        // --- Final layer norm ---
        let final_layer_norm = load_layer_norm("text_model.final_layer_norm")?;

        Ok(Self::new(embeddings, encoder_layers, final_layer_norm, config))
    }
}
