//! CLIP text encoder for Stable Diffusion 1.5.
//!
//! This module provides the CLIPTextModel (`openai/clip-vit-large-patch14`)
//! used to convert text prompts into conditioning embeddings, along with a
//! stub tokenizer for sequence preparation.

pub mod model;
pub mod sdxl;
pub mod tokenizer;

pub use model::{
    ClipAttention, ClipConfig, ClipEncoderLayer, ClipMLP, ClipTextEmbeddings, ClipTextModel,
};
pub use sdxl::{SdxlClipConfig, SdxlDualClip};
pub use tokenizer::ClipTokenizer;
