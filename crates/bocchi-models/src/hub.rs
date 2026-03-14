//! HuggingFace Hub integration for downloading and loading diffusion models.
//!
//! Provides [`HfModelRepo`] for downloading model files from the HuggingFace Hub,
//! and [`DiffusionModel::from_pretrained`] for one-call model loading.

use std::path::{Path, PathBuf};

use hf_hub::api::sync::Api;
use serde::Deserialize;
use tracing::info;

use bocchi_core::weights::SafeTensorsLoader;
use bocchi_core::{Backend, BocchiError, DType, Result};

use crate::clip::model::{ClipConfig, ClipTextModel};
use crate::clip::sdxl::SdxlClipConfig;
use crate::clip::tokenizer::ClipTokenizer;
use crate::model::{Denoiser, DiffusionModel, TextEncoder};
use crate::unet::model::{UNet2DConditionModel, UNetConfig};
use crate::vae::decoder::{VaeConfig, VaeDecoder};

// ---------------------------------------------------------------------------
// model_index.json parsing
// ---------------------------------------------------------------------------

/// Parsed `model_index.json` from a diffusers pipeline repository.
///
/// Each component entry is `[library, class_name]`.
#[derive(Debug, Deserialize)]
struct ModelIndex {
    #[serde(rename = "_class_name")]
    class_name: String,
}

/// Known pipeline types that we can infer model architecture from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PipelineType {
    /// Stable Diffusion 1.x / 2.x
    StableDiffusion,
    /// Stable Diffusion XL
    StableDiffusionXL,
}

impl PipelineType {
    fn from_class_name(name: &str) -> Option<Self> {
        match name {
            "StableDiffusionPipeline" | "StableDiffusionImg2ImgPipeline" => {
                Some(Self::StableDiffusion)
            }
            "StableDiffusionXLPipeline" | "StableDiffusionXLImg2ImgPipeline" => {
                Some(Self::StableDiffusionXL)
            }
            _ => None,
        }
    }
}

// ---------------------------------------------------------------------------
// HfModelRepo — file downloading
// ---------------------------------------------------------------------------

/// Handle for downloading files from a HuggingFace model repository.
///
/// Wraps `hf_hub::api::sync::ApiRepo` and provides convenient methods for
/// fetching the specific files needed by diffusion model components.
pub struct HfModelRepo {
    repo: hf_hub::api::sync::ApiRepo,
    repo_id: String,
}

impl HfModelRepo {
    /// Create a new repo handle for the given model ID (e.g. `"runwayml/stable-diffusion-v1-5"`).
    pub fn new(repo_id: &str) -> Result<Self> {
        let api = Api::new().map_err(|e| {
            BocchiError::WeightError(format!("Failed to create HuggingFace API: {e}"))
        })?;
        let repo = api.model(repo_id.to_string());
        Ok(Self {
            repo,
            repo_id: repo_id.to_string(),
        })
    }

    /// Download a single file from the repository, returning its local path.
    ///
    /// Files are cached locally; subsequent calls return the cached path without
    /// re-downloading.
    pub fn get(&self, filename: &str) -> Result<PathBuf> {
        info!(repo = %self.repo_id, file = filename, "Downloading from HuggingFace Hub");
        self.repo.get(filename).map_err(|e| {
            BocchiError::WeightError(format!(
                "Failed to download '{filename}' from '{}': {e}",
                self.repo_id
            ))
        })
    }

    /// Download `model_index.json` and parse it.
    fn model_index(&self) -> Result<ModelIndex> {
        let path = self.get("model_index.json")?;
        let data = std::fs::read_to_string(&path)?;
        serde_json::from_str(&data)
            .map_err(|e| BocchiError::WeightError(format!("Invalid model_index.json: {e}")))
    }

    /// Detect the pipeline type from `model_index.json`.
    pub fn pipeline_type(&self) -> Result<PipelineType> {
        let index = self.model_index()?;
        PipelineType::from_class_name(&index.class_name).ok_or_else(|| {
            BocchiError::WeightError(format!(
                "Unsupported pipeline class: {}",
                index.class_name
            ))
        })
    }

    /// Download all safetensors files for a component (e.g. `"unet"`, `"text_encoder"`).
    ///
    /// Tries single file first (`{component}/model.safetensors`), then falls
    /// back to the diffusers naming convention (`{component}/diffusion_pytorch_model.safetensors`).
    /// Returns the path to the downloaded safetensors file.
    pub fn get_component_safetensors(&self, component: &str) -> Result<PathBuf> {
        // Try model.safetensors (used by text_encoder)
        let model_st = format!("{component}/model.safetensors");
        if let Ok(path) = self.get(&model_st) {
            return Ok(path);
        }

        // Try diffusion_pytorch_model.safetensors (used by unet, vae)
        let diffusion_st = format!("{component}/diffusion_pytorch_model.safetensors");
        if let Ok(path) = self.get(&diffusion_st) {
            return Ok(path);
        }

        // Try fp16 variant
        let fp16_st = format!("{component}/diffusion_pytorch_model.fp16.safetensors");
        if let Ok(path) = self.get(&fp16_st) {
            return Ok(path);
        }

        Err(BocchiError::WeightError(format!(
            "No safetensors file found for component '{component}' in '{}'",
            self.repo_id
        )))
    }

    /// Download tokenizer files (vocab.json, merges.txt) for a tokenizer component.
    ///
    /// Returns `(vocab_path, merges_path)`.
    pub fn get_tokenizer_files(&self, component: &str) -> Result<(PathBuf, PathBuf)> {
        let vocab = self.get(&format!("{component}/vocab.json"))?;
        let merges = self.get(&format!("{component}/merges.txt"))?;
        Ok((vocab, merges))
    }
}

// ---------------------------------------------------------------------------
// DiffusionModel::from_pretrained
// ---------------------------------------------------------------------------

impl<B: Backend> DiffusionModel<B> {
    /// Load a complete diffusion model from a HuggingFace Hub repository.
    ///
    /// Automatically detects the model architecture (SD1.5, SDXL) from
    /// `model_index.json` and downloads + loads all components.
    ///
    /// # Example
    ///
    /// ```ignore
    /// use bocchi_core::CpuBackend;
    /// use bocchi_models::DiffusionModel;
    ///
    /// let backend = CpuBackend::new();
    /// let model = DiffusionModel::from_pretrained("runwayml/stable-diffusion-v1-5", &backend)?;
    /// ```
    pub fn from_pretrained(repo_id: &str, backend: &B) -> Result<Self> {
        Self::from_pretrained_with_dtype(repo_id, backend, None)
    }

    /// Load from a pretrained model, casting all weights to the given dtype.
    pub fn from_pretrained_with_dtype(
        repo_id: &str,
        backend: &B,
        target_dtype: Option<DType>,
    ) -> Result<Self> {
        let repo = HfModelRepo::new(repo_id)?;
        let pipeline_type = repo.pipeline_type()?;

        info!(repo = repo_id, pipeline = ?pipeline_type, dtype = ?target_dtype, "Loading diffusion model");

        match pipeline_type {
            PipelineType::StableDiffusion => load_sd15(&repo, backend, target_dtype),
            PipelineType::StableDiffusionXL => load_sdxl(&repo, backend, target_dtype),
        }
    }

    /// Load from a local directory that has the same layout as a HuggingFace repo.
    pub fn from_local(dir: &Path, backend: &B) -> Result<Self> {
        Self::from_local_with_dtype(dir, backend, None)
    }

    /// Load from a local directory, casting all weights to the given dtype.
    pub fn from_local_with_dtype(
        dir: &Path,
        backend: &B,
        target_dtype: Option<DType>,
    ) -> Result<Self> {
        let index_path = dir.join("model_index.json");
        let data = std::fs::read_to_string(&index_path).map_err(|e| {
            BocchiError::WeightError(format!(
                "Failed to read model_index.json from {}: {e}",
                dir.display()
            ))
        })?;
        let index: ModelIndex = serde_json::from_str(&data)
            .map_err(|e| BocchiError::WeightError(format!("Invalid model_index.json: {e}")))?;

        let pipeline_type = PipelineType::from_class_name(&index.class_name).ok_or_else(|| {
            BocchiError::WeightError(format!(
                "Unsupported pipeline class: {}",
                index.class_name
            ))
        })?;

        info!(dir = %dir.display(), pipeline = ?pipeline_type, dtype = ?target_dtype, "Loading diffusion model from local directory");

        match pipeline_type {
            PipelineType::StableDiffusion => load_sd15_local(dir, backend, target_dtype),
            PipelineType::StableDiffusionXL => load_sdxl_local(dir, backend, target_dtype),
        }
    }
}

// ---------------------------------------------------------------------------
// SD1.5 loading
// ---------------------------------------------------------------------------

fn load_sd15<B: Backend>(
    repo: &HfModelRepo,
    backend: &B,
    target_dtype: Option<DType>,
) -> Result<DiffusionModel<B>> {
    // Text encoder
    info!("Loading CLIP text encoder...");
    let clip_path = repo.get_component_safetensors("text_encoder")?;
    let clip_loader = SafeTensorsLoader::open(&clip_path)?;
    let clip_config = ClipConfig::sd15();
    let clip_model =
        ClipTextModel::from_safetensors(&clip_loader, clip_config, backend, target_dtype)?;

    // UNet
    info!("Loading UNet...");
    let unet_path = repo.get_component_safetensors("unet")?;
    let unet_loader = SafeTensorsLoader::open(&unet_path)?;
    let unet_config = UNetConfig::sd15();
    let unet_model =
        UNet2DConditionModel::from_safetensors(&unet_loader, unet_config, backend, target_dtype)?;

    // VAE
    info!("Loading VAE decoder...");
    let vae_path = repo.get_component_safetensors("vae")?;
    let vae_config = VaeConfig::sd15();
    let vae_decoder = VaeDecoder::from_safetensors(&vae_path, backend, vae_config, target_dtype)?;

    // Tokenizer
    info!("Loading CLIP tokenizer...");
    let (vocab_path, merges_path) = repo.get_tokenizer_files("tokenizer")?;
    let tokenizer = ClipTokenizer::from_files(vocab_path, merges_path)
        .map_err(|e| BocchiError::WeightError(format!("Failed to load tokenizer: {e}")))?;

    Ok(DiffusionModel {
        text_encoder: TextEncoder::Clip(clip_model),
        denoiser: Denoiser::UNet(unet_model),
        vae_decoder,
        tokenizer,
    })
}

fn load_sd15_local<B: Backend>(
    dir: &Path,
    backend: &B,
    target_dtype: Option<DType>,
) -> Result<DiffusionModel<B>> {
    // Text encoder
    info!("Loading CLIP text encoder...");
    let clip_path = find_safetensors(&dir.join("text_encoder"))?;
    let clip_loader = SafeTensorsLoader::open(&clip_path)?;
    let clip_config = ClipConfig::sd15();
    let clip_model =
        ClipTextModel::from_safetensors(&clip_loader, clip_config, backend, target_dtype)?;

    // UNet
    info!("Loading UNet...");
    let unet_path = find_safetensors(&dir.join("unet"))?;
    let unet_loader = SafeTensorsLoader::open(&unet_path)?;
    let unet_config = UNetConfig::sd15();
    let unet_model =
        UNet2DConditionModel::from_safetensors(&unet_loader, unet_config, backend, target_dtype)?;

    // VAE
    info!("Loading VAE decoder...");
    let vae_path = find_safetensors(&dir.join("vae"))?;
    let vae_config = VaeConfig::sd15();
    let vae_decoder = VaeDecoder::from_safetensors(&vae_path, backend, vae_config, target_dtype)?;

    // Tokenizer
    info!("Loading CLIP tokenizer...");
    let tokenizer = ClipTokenizer::from_pretrained(dir.join("tokenizer"))
        .map_err(|e| BocchiError::WeightError(format!("Failed to load tokenizer: {e}")))?;

    Ok(DiffusionModel {
        text_encoder: TextEncoder::Clip(clip_model),
        denoiser: Denoiser::UNet(unet_model),
        vae_decoder,
        tokenizer,
    })
}

// ---------------------------------------------------------------------------
// SDXL loading
// ---------------------------------------------------------------------------

fn load_sdxl<B: Backend>(
    repo: &HfModelRepo,
    backend: &B,
    target_dtype: Option<DType>,
) -> Result<DiffusionModel<B>> {
    // Dual CLIP text encoders
    info!("Loading SDXL dual CLIP text encoders...");
    let clip_l_path = repo.get_component_safetensors("text_encoder")?;
    let clip_l_loader = SafeTensorsLoader::open(&clip_l_path)?;

    let clip_g_path = repo.get_component_safetensors("text_encoder_2")?;
    let clip_g_loader = SafeTensorsLoader::open(&clip_g_path)?;

    let sdxl_clip_config = SdxlClipConfig::sdxl_default();
    let clip_l_config = sdxl_clip_config.clip_l.clone();
    let clip_g_config = sdxl_clip_config.clip_g.clone();

    let clip_l =
        ClipTextModel::from_safetensors(&clip_l_loader, clip_l_config, backend, target_dtype)?;
    let clip_g =
        ClipTextModel::from_safetensors(&clip_g_loader, clip_g_config, backend, target_dtype)?;

    let dual_clip = crate::clip::sdxl::SdxlDualClip::new(clip_l, clip_g);

    // UNet
    info!("Loading SDXL UNet...");
    let unet_path = repo.get_component_safetensors("unet")?;
    let unet_loader = SafeTensorsLoader::open(&unet_path)?;
    let unet_config = UNetConfig {
        in_channels: 4,
        out_channels: 4,
        block_out_channels: vec![320, 640, 1280],
        cross_attention_dim: 2048,
        attention_head_dim: 64,
        layers_per_block: 2,
        time_embed_dim: 320 * 4,
        norm_num_groups: 32,
        norm_eps: 1e-6,
    };
    let unet_model =
        UNet2DConditionModel::from_safetensors(&unet_loader, unet_config, backend, target_dtype)?;

    // VAE
    info!("Loading SDXL VAE decoder...");
    let vae_path = repo.get_component_safetensors("vae")?;
    let vae_config = VaeConfig::sd15(); // SDXL uses same VAE architecture
    let vae_decoder =
        VaeDecoder::from_safetensors(&vae_path, backend, vae_config, target_dtype)?;

    // Tokenizer (shared between CLIP-L and CLIP-G — same BPE vocabulary)
    info!("Loading CLIP tokenizer...");
    let (vocab_path, merges_path) = repo.get_tokenizer_files("tokenizer")?;
    let tokenizer = ClipTokenizer::from_files(vocab_path, merges_path)
        .map_err(|e| BocchiError::WeightError(format!("Failed to load tokenizer: {e}")))?;

    Ok(DiffusionModel {
        text_encoder: TextEncoder::DualClip(dual_clip),
        denoiser: Denoiser::UNet(unet_model),
        vae_decoder,
        tokenizer,
    })
}

fn load_sdxl_local<B: Backend>(
    dir: &Path,
    backend: &B,
    target_dtype: Option<DType>,
) -> Result<DiffusionModel<B>> {
    // Dual CLIP text encoders
    info!("Loading SDXL dual CLIP text encoders...");
    let clip_l_path = find_safetensors(&dir.join("text_encoder"))?;
    let clip_l_loader = SafeTensorsLoader::open(&clip_l_path)?;

    let clip_g_path = find_safetensors(&dir.join("text_encoder_2"))?;
    let clip_g_loader = SafeTensorsLoader::open(&clip_g_path)?;

    let sdxl_clip_config = SdxlClipConfig::sdxl_default();
    let clip_l_config = sdxl_clip_config.clip_l.clone();
    let clip_g_config = sdxl_clip_config.clip_g.clone();

    let clip_l =
        ClipTextModel::from_safetensors(&clip_l_loader, clip_l_config, backend, target_dtype)?;
    let clip_g =
        ClipTextModel::from_safetensors(&clip_g_loader, clip_g_config, backend, target_dtype)?;

    let dual_clip = crate::clip::sdxl::SdxlDualClip::new(clip_l, clip_g);

    // UNet
    info!("Loading SDXL UNet...");
    let unet_path = find_safetensors(&dir.join("unet"))?;
    let unet_loader = SafeTensorsLoader::open(&unet_path)?;
    let unet_config = UNetConfig {
        in_channels: 4,
        out_channels: 4,
        block_out_channels: vec![320, 640, 1280],
        cross_attention_dim: 2048,
        attention_head_dim: 64,
        layers_per_block: 2,
        time_embed_dim: 320 * 4,
        norm_num_groups: 32,
        norm_eps: 1e-6,
    };
    let unet_model =
        UNet2DConditionModel::from_safetensors(&unet_loader, unet_config, backend, target_dtype)?;

    // VAE
    info!("Loading SDXL VAE decoder...");
    let vae_path = find_safetensors(&dir.join("vae"))?;
    let vae_config = VaeConfig::sd15();
    let vae_decoder =
        VaeDecoder::from_safetensors(&vae_path, backend, vae_config, target_dtype)?;

    // Tokenizer
    info!("Loading CLIP tokenizer...");
    let tokenizer = ClipTokenizer::from_pretrained(dir.join("tokenizer"))
        .map_err(|e| BocchiError::WeightError(format!("Failed to load tokenizer: {e}")))?;

    Ok(DiffusionModel {
        text_encoder: TextEncoder::DualClip(dual_clip),
        denoiser: Denoiser::UNet(unet_model),
        vae_decoder,
        tokenizer,
    })
}

// ---------------------------------------------------------------------------
// Tokenizer loading from Hub
// ---------------------------------------------------------------------------

impl ClipTokenizer {
    /// Load a CLIP tokenizer from a HuggingFace Hub repository.
    ///
    /// Downloads `tokenizer/vocab.json` and `tokenizer/merges.txt` from the repo.
    pub fn from_hub(repo_id: &str) -> Result<Self> {
        let repo = HfModelRepo::new(repo_id)?;
        let (vocab_path, merges_path) = repo.get_tokenizer_files("tokenizer")?;
        Self::from_files(vocab_path, merges_path).map_err(|e| {
            BocchiError::WeightError(format!("Failed to load tokenizer: {e}"))
        })
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Find the first `.safetensors` file in a directory.
fn find_safetensors(dir: &Path) -> Result<PathBuf> {
    if !dir.exists() {
        return Err(BocchiError::WeightError(format!(
            "Component directory does not exist: {}",
            dir.display()
        )));
    }

    // Try common names first
    for name in &[
        "model.safetensors",
        "diffusion_pytorch_model.safetensors",
        "diffusion_pytorch_model.fp16.safetensors",
    ] {
        let path = dir.join(name);
        if path.exists() {
            return Ok(path);
        }
    }

    // Fall back to scanning
    let entries: Vec<_> = std::fs::read_dir(dir)?
        .filter_map(|e| e.ok())
        .filter(|e| {
            e.path()
                .extension()
                .is_some_and(|ext| ext == "safetensors")
        })
        .collect();

    if let Some(entry) = entries.first() {
        return Ok(entry.path());
    }

    Err(BocchiError::WeightError(format!(
        "No .safetensors file found in {}",
        dir.display()
    )))
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pipeline_type_detection() {
        assert_eq!(
            PipelineType::from_class_name("StableDiffusionPipeline"),
            Some(PipelineType::StableDiffusion)
        );
        assert_eq!(
            PipelineType::from_class_name("StableDiffusionXLPipeline"),
            Some(PipelineType::StableDiffusionXL)
        );
        assert_eq!(
            PipelineType::from_class_name("StableDiffusionImg2ImgPipeline"),
            Some(PipelineType::StableDiffusion)
        );
        assert_eq!(PipelineType::from_class_name("UnknownPipeline"), None);
    }

    #[test]
    fn model_index_parsing() {
        let json = r#"{
            "_class_name": "StableDiffusionPipeline",
            "_diffusers_version": "0.6.0",
            "text_encoder": ["transformers", "CLIPTextModel"],
            "tokenizer": ["transformers", "CLIPTokenizer"],
            "unet": ["diffusers", "UNet2DConditionModel"],
            "vae": ["diffusers", "AutoencoderKL"],
            "scheduler": ["diffusers", "PNDMScheduler"]
        }"#;

        let index: ModelIndex = serde_json::from_str(json).unwrap();
        assert_eq!(index.class_name, "StableDiffusionPipeline");
    }

    #[test]
    fn find_safetensors_finds_model_file() {
        let dir = std::env::temp_dir().join("bocchi_hub_test_find_st");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("model.safetensors"), b"dummy").unwrap();

        let result = find_safetensors(&dir);
        assert!(result.is_ok());
        assert!(result.unwrap().ends_with("model.safetensors"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn find_safetensors_missing_dir() {
        let result = find_safetensors(Path::new("/nonexistent/dir"));
        assert!(result.is_err());
    }
}
