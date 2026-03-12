# CUDA End-to-End Inference Implementation Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Connect the CUDA backend to the CLI `generate` command so `bocchi generate --device cuda:0` produces an image from a text prompt, supporting SD1.5 and SDXL.

**Architecture:** Three layers: (1) Cargo feature gate to conditionally compile CUDA backend in CLI, (2) `save_tensor_as_image` utility for tensor-to-PNG/JPEG conversion, (3) rewrite CLI generate handler with generic backend dispatch and full pipeline invocation.

**Tech Stack:** Rust, cudarc 0.16 (cuBLAS + cuDNN), image 0.25, clap 4, hf-hub 0.4

**Spec:** `docs/superpowers/specs/2026-03-13-cuda-e2e-inference-design.md`

---

## Chunk 1: Model Layer Changes + Image Utils

### Task 1: Add `save_tensor_as_image` utility

**Files:**
- Create: `crates/bocchi-models/src/pipeline/image_utils.rs`
- Modify: `crates/bocchi-models/src/pipeline/mod.rs`
- Modify: `crates/bocchi-models/src/lib.rs`
- Test: `crates/bocchi-models/tests/image_utils_test.rs`

- [ ] **Step 1: Write the failing test**

Create `crates/bocchi-models/tests/image_utils_test.rs`:

```rust
use bocchi_core::{CpuBackend, Shape};
use bocchi_core::tensor::Tensor;

#[test]
fn save_tensor_as_png() {
    // Create a 2x3 RGB image tensor in CHW layout: [1, 3, 2, 3]
    // Red channel=1.0, Green=-1.0, Blue=0.0 => pixel RGB: (255, 0, 128)
    let backend = CpuBackend;
    let shape = Shape::new(vec![1, 3, 2, 3]); // batch=1, C=3, H=2, W=3
    let num_pixels = 2 * 3; // H * W

    // CHW layout: all R values, then all G values, then all B values
    let mut data = Vec::with_capacity(3 * num_pixels);
    data.extend(std::iter::repeat(1.0f32).take(num_pixels));   // R = 1.0 => 255
    data.extend(std::iter::repeat(-1.0f32).take(num_pixels));  // G = -1.0 => 0
    data.extend(std::iter::repeat(0.0f32).take(num_pixels));   // B = 0.0 => 128

    let tensor = Tensor::from_vec(data, shape, &backend).unwrap();

    let dir = std::env::temp_dir().join("bocchi_image_utils_test");
    std::fs::create_dir_all(&dir).unwrap();
    let png_path = dir.join("test_output.png");

    bocchi_models::pipeline::image_utils::save_tensor_as_image(&tensor, &png_path).unwrap();

    // Verify the file exists and is a valid PNG
    assert!(png_path.exists());
    let img = image::open(&png_path).unwrap().to_rgb8();
    assert_eq!(img.width(), 3);
    assert_eq!(img.height(), 2);

    // Check pixel values: R=255, G=0, B=128 (0.0 maps to 127.5, rounds to 128)
    let pixel = img.get_pixel(0, 0);
    assert_eq!(pixel[0], 255); // R
    assert_eq!(pixel[1], 0);   // G
    assert!((pixel[2] as i32 - 128).unsigned_abs() <= 1); // B ~ 128

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn save_tensor_as_jpeg() {
    let backend = CpuBackend;
    let shape = Shape::new(vec![1, 3, 4, 4]);
    let data = vec![0.5f32; 3 * 16]; // uniform gray-ish
    let tensor = Tensor::from_vec(data, shape, &backend).unwrap();

    let dir = std::env::temp_dir().join("bocchi_image_utils_test_jpg");
    std::fs::create_dir_all(&dir).unwrap();
    let jpg_path = dir.join("test_output.jpg");

    bocchi_models::pipeline::image_utils::save_tensor_as_image(&tensor, &jpg_path).unwrap();
    assert!(jpg_path.exists());
    assert!(std::fs::metadata(&jpg_path).unwrap().len() > 0);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn save_tensor_wrong_shape() {
    let backend = CpuBackend;
    let shape = Shape::new(vec![3, 4]); // 2D, not 4D
    let data = vec![0.0f32; 12];
    let tensor = Tensor::from_vec(data, shape, &backend).unwrap();

    let dir = std::env::temp_dir().join("bocchi_image_utils_test_err");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("should_fail.png");

    let result = bocchi_models::pipeline::image_utils::save_tensor_as_image(&tensor, &path);
    assert!(result.is_err());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn save_tensor_wrong_channels() {
    let backend = CpuBackend;
    let shape = Shape::new(vec![1, 4, 2, 2]); // 4 channels, not 3
    let data = vec![0.0f32; 16];
    let tensor = Tensor::from_vec(data, shape, &backend).unwrap();

    let dir = std::env::temp_dir().join("bocchi_image_utils_test_ch");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("should_fail.png");

    let result = bocchi_models::pipeline::image_utils::save_tensor_as_image(&tensor, &path);
    assert!(result.is_err());

    let _ = std::fs::remove_dir_all(&dir);
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test -p bocchi-models --test image_utils_test 2>&1 | head -20`
Expected: compile error — `image_utils` module does not exist

- [ ] **Step 3: Create the module file and wire up exports**

Create `crates/bocchi-models/src/pipeline/image_utils.rs`:

```rust
//! Utility for saving a pipeline output tensor as an image file.

use std::path::Path;

use bocchi_core::tensor::Tensor;
use bocchi_core::{Backend, BocchiError, Result};

/// Save a `[1, 3, H, W]` tensor (values in `[-1, 1]`) as a PNG or JPEG image.
///
/// The output format is auto-detected from the file extension:
/// `.png` for PNG, `.jpg`/`.jpeg` for JPEG.
///
/// The tensor is expected to be the direct output of the VAE decoder,
/// with values in the `[-1, 1]` range.
pub fn save_tensor_as_image<B: Backend>(
    tensor: &Tensor<B>,
    path: impl AsRef<Path>,
) -> Result<()> {
    let path = path.as_ref();
    let dims = tensor.shape().dims();

    if dims.len() != 4 || dims[0] != 1 || dims[1] != 3 {
        return Err(BocchiError::InvalidShape(format!(
            "Expected tensor shape [1, 3, H, W], got {:?}",
            dims
        )));
    }

    let h = dims[2];
    let w = dims[3];
    let data = tensor.to_vec_f32()?;

    // data is in CHW layout: [R0..RN, G0..GN, B0..BN] where N = H*W
    // Convert to HWC layout: [R0,G0,B0, R1,G1,B1, ...]
    let hw = h * w;
    let mut pixels = Vec::with_capacity(h * w * 3);

    for i in 0..hw {
        for c in 0..3usize {
            let val = data[c * hw + i];
            // Rescale [-1, 1] -> [0, 255]
            let byte = ((val + 1.0) * 0.5 * 255.0).round().clamp(0.0, 255.0) as u8;
            pixels.push(byte);
        }
    }

    let img = image::RgbImage::from_raw(w as u32, h as u32, pixels).ok_or_else(|| {
        BocchiError::InvalidShape(format!(
            "Failed to create image from tensor with dims {h}x{w}"
        ))
    })?;

    img.save(path).map_err(|e| {
        BocchiError::BackendError(format!("Failed to save image to {}: {e}", path.display()))
    })?;

    Ok(())
}
```

Add to `crates/bocchi-models/src/pipeline/mod.rs` — insert after the existing `pub mod img2img;` line:

```rust
pub mod image_utils;
```

Add to `crates/bocchi-models/src/lib.rs` — append to the existing re-exports:

```rust
pub use pipeline::image_utils::save_tensor_as_image;
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `cargo test -p bocchi-models --test image_utils_test -- --nocapture`
Expected: all 4 tests pass

- [ ] **Step 5: Commit**

```bash
git add crates/bocchi-models/src/pipeline/image_utils.rs \
       crates/bocchi-models/src/pipeline/mod.rs \
       crates/bocchi-models/src/lib.rs \
       crates/bocchi-models/tests/image_utils_test.rs
git commit -m "feat(models): add save_tensor_as_image utility for tensor-to-image conversion"
```

---

### Task 2: Add tokenizer to `DiffusionModel` and update hub loading

**Files:**
- Modify: `crates/bocchi-models/src/model.rs` (lines 51-84, 96-98)
- Modify: `crates/bocchi-models/src/hub.rs` (lines 223-377)

- [ ] **Step 1: Add `tokenizer` field to `DiffusionModel` and update `generate()`**

In `crates/bocchi-models/src/model.rs`:

Change the `DiffusionModel` struct (line 51-58) to add the tokenizer field:

```rust
pub struct DiffusionModel<B: Backend> {
    /// The text encoder used for conditioning.
    pub text_encoder: TextEncoder<B>,
    /// The denoiser (UNet or transformer-based).
    pub denoiser: Denoiser<B>,
    /// The VAE decoder for latent-to-pixel conversion.
    pub vae_decoder: VaeDecoder<B>,
    /// The CLIP tokenizer for text encoding.
    pub tokenizer: ClipTokenizer,
}
```

Remove the `tokenizer` field from `GenerateParams` (line 82-83). The struct becomes:

```rust
pub struct GenerateParams<'a, B: Backend> {
    pub prompt: &'a str,
    pub negative_prompt: Option<&'a str>,
    pub width: usize,
    pub height: usize,
    pub num_inference_steps: usize,
    pub seed: Option<u64>,
    pub scheduler: &'a mut dyn Scheduler<B>,
    pub guidance: &'a GuidanceConfig,
}
```

Update `generate()` (line 96-98) to use `self.tokenizer` instead of `params.tokenizer`:

```rust
    pub fn generate(&self, params: GenerateParams<'_, B>, backend: &B) -> Result<Tensor<B>> {
        let tokens = self.tokenizer.encode(params.prompt);
```

And the negative prompt encoding (line 110-112):

```rust
            let neg_tokens = self.tokenizer.encode(neg);
```

Also add progress logging inside the denoising loop. Add `use tracing::info;` at the top of the file, then wrap the loop (lines 140-152):

```rust
        let total_steps = timesteps.len();
        for (step_idx, &t) in timesteps.iter().enumerate() {
            info!("Step {}/{} (t={:.1})", step_idx + 1, total_steps, t);
            // ... existing loop body unchanged ...
        }
```

- [ ] **Step 2: Update `load_sd15` in `hub.rs` to load the tokenizer**

In `crates/bocchi-models/src/hub.rs`, update `load_sd15` (lines 223-249).

After the VAE loading block (line 242), add tokenizer loading:

```rust
    // Tokenizer
    info!("Loading CLIP tokenizer...");
    let (vocab_path, merges_path) = repo.get_tokenizer_files("tokenizer")?;
    let tokenizer = ClipTokenizer::from_files(vocab_path, merges_path)
        .map_err(|e| BocchiError::WeightError(format!("Failed to load tokenizer: {e}")))?;
```

Update the `Ok(DiffusionModel { ... })` return (lines 244-248) to include `tokenizer`:

```rust
    Ok(DiffusionModel {
        text_encoder: TextEncoder::Clip(clip_model),
        denoiser: Denoiser::UNet(unet_model),
        vae_decoder,
        tokenizer,
    })
```

- [ ] **Step 3: Update `load_sd15_local` in `hub.rs`**

In `load_sd15_local` (lines 251-277), after the VAE block add:

```rust
    // Tokenizer
    info!("Loading CLIP tokenizer...");
    let tokenizer = ClipTokenizer::from_pretrained(dir.join("tokenizer"))
        .map_err(|e| BocchiError::WeightError(format!("Failed to load tokenizer: {e}")))?;
```

Update the return to include `tokenizer`:

```rust
    Ok(DiffusionModel {
        text_encoder: TextEncoder::Clip(clip_model),
        denoiser: Denoiser::UNet(unet_model),
        vae_decoder,
        tokenizer,
    })
```

- [ ] **Step 4: Update `load_sdxl` in `hub.rs`**

In `load_sdxl` (lines 283-329), after the VAE block add:

```rust
    // Tokenizer (shared between CLIP-L and CLIP-G — same BPE vocabulary)
    info!("Loading CLIP tokenizer...");
    let (vocab_path, merges_path) = repo.get_tokenizer_files("tokenizer")?;
    let tokenizer = ClipTokenizer::from_files(vocab_path, merges_path)
        .map_err(|e| BocchiError::WeightError(format!("Failed to load tokenizer: {e}")))?;
```

Update the return to include `tokenizer`:

```rust
    Ok(DiffusionModel {
        text_encoder: TextEncoder::DualClip(dual_clip),
        denoiser: Denoiser::UNet(unet_model),
        vae_decoder,
        tokenizer,
    })
```

- [ ] **Step 5: Update `load_sdxl_local` in `hub.rs`**

In `load_sdxl_local` (lines 331-377), after the VAE block add:

```rust
    // Tokenizer
    info!("Loading CLIP tokenizer...");
    let tokenizer = ClipTokenizer::from_pretrained(dir.join("tokenizer"))
        .map_err(|e| BocchiError::WeightError(format!("Failed to load tokenizer: {e}")))?;
```

Update the return to include `tokenizer`:

```rust
    Ok(DiffusionModel {
        text_encoder: TextEncoder::DualClip(dual_clip),
        denoiser: Denoiser::UNet(unet_model),
        vae_decoder,
        tokenizer,
    })
```

- [ ] **Step 6: Verify compilation**

Run: `cargo check -p bocchi-models`
Expected: compiles without errors. Existing tests may need minor fixes if they construct `DiffusionModel` directly (check test files).

- [ ] **Step 7: Run existing tests**

Run: `cargo test -p bocchi-models`
Expected: all tests pass (existing tests don't construct `DiffusionModel` directly — they test configs and sub-components)

- [ ] **Step 8: Commit**

```bash
git add crates/bocchi-models/src/model.rs crates/bocchi-models/src/hub.rs
git commit -m "feat(models): add tokenizer to DiffusionModel and load it in hub"
```

---

## Chunk 2: CLI CUDA Integration

### Task 3: Add CUDA feature gate to CLI Cargo.toml

**Files:**
- Modify: `crates/bocchi-cli/Cargo.toml`

- [ ] **Step 1: Add feature and optional dependency**

In `crates/bocchi-cli/Cargo.toml`, add at the end:

```toml
[features]
cuda = ["bocchi-backend-cuda"]

[dependencies.bocchi-backend-cuda]
workspace = true
optional = true
```

- [ ] **Step 2: Verify it compiles without the feature**

Run: `cargo check -p bocchi-cli`
Expected: compiles (CUDA backend not included)

- [ ] **Step 3: Verify it compiles with the feature (requires CUDA toolkit)**

Run: `cargo check -p bocchi-cli --features cuda`
Expected: compiles (CUDA backend included). If CUDA toolkit is not installed, this will fail at link time — that's expected.

- [ ] **Step 4: Commit**

```bash
git add crates/bocchi-cli/Cargo.toml
git commit -m "feat(cli): add cuda feature gate for CUDA backend"
```

---

### Task 4: Rewrite CLI generate command

**Files:**
- Modify: `crates/bocchi-cli/src/main.rs`

- [ ] **Step 1: Rewrite `main.rs` with CUDA dispatch and full pipeline**

Replace the entire contents of `crates/bocchi-cli/src/main.rs` with:

```rust
use std::path::Path;

use clap::{Parser, Subcommand};

use bocchi_core::Backend;
use bocchi_core::CpuBackend;
use bocchi_models::guidance::GuidanceConfig;
use bocchi_models::model::GenerateParams;
use bocchi_models::schedulers::{
    DDIMScheduler, DDPMScheduler, DPMSolverPPScheduler, EulerDiscreteScheduler,
    FlowMatchEulerScheduler, Scheduler, SchedulerConfig,
};
use bocchi_models::DiffusionModel;

#[cfg(feature = "cuda")]
use bocchi_backend_cuda::CudaBackend;

#[derive(Parser)]
#[command(name = "bocchi")]
#[command(about = "Bocchi - Diffusion model inference framework")]
#[command(version)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Generate an image from a text prompt
    Generate {
        /// Text prompt for image generation
        #[arg(short, long)]
        prompt: String,

        /// Negative prompt (for CFG)
        #[arg(short, long)]
        negative_prompt: Option<String>,

        /// Output image path
        #[arg(short, long, default_value = "output.png")]
        output: String,

        /// Image width
        #[arg(long, default_value_t = 512)]
        width: usize,

        /// Image height
        #[arg(long, default_value_t = 512)]
        height: usize,

        /// Number of inference steps
        #[arg(long, default_value_t = 20)]
        steps: usize,

        /// CFG guidance scale
        #[arg(long, default_value_t = 7.5)]
        cfg_scale: f32,

        /// Random seed
        #[arg(long)]
        seed: Option<u64>,

        /// Model source: HuggingFace repo ID (e.g. "runwayml/stable-diffusion-v1-5")
        /// or local directory path
        #[arg(short, long)]
        model: String,

        /// Scheduler type (euler, ddim, ddpm, dpm, flow_match)
        #[arg(long, default_value = "euler")]
        scheduler: String,

        /// Device (cpu or cuda:N)
        #[arg(long, default_value = "cpu")]
        device: String,
    },

    /// Start the HTTP API server
    Serve {
        /// Host to bind to
        #[arg(long, default_value = "0.0.0.0")]
        host: String,

        /// Port to listen on
        #[arg(long, default_value_t = 8080)]
        port: u16,

        /// Model source: HuggingFace repo ID or local directory path
        #[arg(short, long)]
        model: String,

        /// Device (cpu or cuda:N)
        #[arg(long, default_value = "cpu")]
        device: String,
    },

    /// Download a model from HuggingFace Hub to local cache
    Download {
        /// HuggingFace repo ID (e.g. "runwayml/stable-diffusion-v1-5")
        repo_id: String,
    },

    /// Show information about a model
    Info {
        /// Model source: HuggingFace repo ID or local directory path
        model: String,
    },
}

/// Determine if a model string is a local path or a HuggingFace repo ID.
fn is_local_path(model: &str) -> bool {
    Path::new(model).exists()
}

/// Parse a device string like "cuda:0" into a device ID.
/// Returns None for "cpu".
fn parse_cuda_device(device: &str) -> Result<usize, String> {
    if let Some(id_str) = device.strip_prefix("cuda:") {
        id_str
            .parse::<usize>()
            .map_err(|_| format!("Invalid CUDA device ID: '{id_str}'. Expected format: cuda:N"))
    } else {
        Err(format!(
            "Invalid device format: '{device}'. Expected 'cpu' or 'cuda:N'"
        ))
    }
}

/// Create a scheduler from its name string.
fn create_scheduler<B: Backend>(name: &str) -> Result<Box<dyn Scheduler<B>>, String> {
    let config = SchedulerConfig::default();
    match name {
        "euler" => Ok(Box::new(EulerDiscreteScheduler::new(config))),
        "ddim" => Ok(Box::new(DDIMScheduler::new(config))),
        "ddpm" => Ok(Box::new(DDPMScheduler::new(config))),
        "dpm" => Ok(Box::new(DPMSolverPPScheduler::new(config))),
        "flow_match" => Ok(Box::new(FlowMatchEulerScheduler::new(config))),
        _ => Err(format!(
            "Unknown scheduler: '{name}'. Valid options: euler, ddim, ddpm, dpm, flow_match"
        )),
    }
}

/// Run the full text-to-image generation pipeline.
///
/// This is generic over the backend so the same logic works for CPU and CUDA.
fn run_generate<B: Backend>(
    backend: B,
    model_source: &str,
    prompt: &str,
    negative_prompt: Option<&str>,
    output: &str,
    width: usize,
    height: usize,
    steps: usize,
    cfg_scale: f32,
    seed: Option<u64>,
    scheduler_name: &str,
) {
    // Load model
    eprintln!("Loading model: {model_source}");
    let diffusion_model = if is_local_path(model_source) {
        DiffusionModel::from_local(Path::new(model_source), &backend)
    } else {
        DiffusionModel::from_pretrained(model_source, &backend)
    };

    let model = match diffusion_model {
        Ok(m) => {
            eprintln!("Model loaded successfully.");
            m
        }
        Err(e) => {
            eprintln!("Failed to load model: {e}");
            std::process::exit(1);
        }
    };

    // Create scheduler
    let mut scheduler: Box<dyn Scheduler<B>> = match create_scheduler(scheduler_name) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(1);
        }
    };

    // Configure guidance
    let guidance = GuidanceConfig::ClassifierFree { scale: cfg_scale };

    // Run inference
    eprintln!(
        "Generating {width}x{height} image with {steps} steps (scheduler={scheduler_name}, cfg={cfg_scale})"
    );
    if let Some(neg) = negative_prompt {
        eprintln!("Negative prompt: {neg}");
    }
    if let Some(s) = seed {
        eprintln!("Seed: {s}");
    }

    let params = GenerateParams {
        prompt,
        negative_prompt,
        width,
        height,
        num_inference_steps: steps,
        seed,
        scheduler: scheduler.as_mut(),
        guidance: &guidance,
    };

    let image_tensor = match model.generate(params, &backend) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("Generation failed: {e}");
            std::process::exit(1);
        }
    };

    // Save image
    eprintln!("Saving image to: {output}");
    if let Err(e) = bocchi_models::save_tensor_as_image(&image_tensor, output) {
        eprintln!("Failed to save image: {e}");
        std::process::exit(1);
    }

    eprintln!("Done.");
}

fn main() {
    tracing_subscriber::fmt::init();

    let cli = Cli::parse();

    match cli.command {
        Commands::Generate {
            prompt,
            negative_prompt,
            output,
            width,
            height,
            steps,
            cfg_scale,
            seed,
            model,
            scheduler,
            device,
        } => {
            if device == "cpu" {
                let backend = CpuBackend;
                run_generate(
                    backend,
                    &model,
                    &prompt,
                    negative_prompt.as_deref(),
                    &output,
                    width,
                    height,
                    steps,
                    cfg_scale,
                    seed,
                    &scheduler,
                );
            } else if device.starts_with("cuda:") {
                #[cfg(feature = "cuda")]
                {
                    let device_id = match parse_cuda_device(&device) {
                        Ok(id) => id,
                        Err(e) => {
                            eprintln!("{e}");
                            std::process::exit(1);
                        }
                    };
                    let backend = match CudaBackend::new(device_id) {
                        Ok(b) => b,
                        Err(e) => {
                            eprintln!("Failed to initialize CUDA device {device_id}: {e}");
                            std::process::exit(1);
                        }
                    };
                    eprintln!("Using CUDA device: {}", backend.device_name());
                    run_generate(
                        backend,
                        &model,
                        &prompt,
                        negative_prompt.as_deref(),
                        &output,
                        width,
                        height,
                        steps,
                        cfg_scale,
                        seed,
                        &scheduler,
                    );
                }
                #[cfg(not(feature = "cuda"))]
                {
                    eprintln!("CUDA support is not compiled in.");
                    eprintln!("Rebuild with: cargo build -p bocchi-cli --features cuda");
                    std::process::exit(1);
                }
            } else {
                eprintln!("Invalid device: '{device}'. Use 'cpu' or 'cuda:N'.");
                std::process::exit(1);
            }
        }

        Commands::Serve {
            host,
            port,
            model,
            device,
        } => {
            tracing::info!(
                host = %host,
                port = port,
                model = %model,
                device = %device,
                "Starting HTTP server"
            );
            eprintln!("HTTP server not yet implemented.");
            eprintln!("Would serve on {host}:{port} with model {model}");
        }

        Commands::Download { repo_id } => {
            eprintln!("Downloading model: {repo_id}");
            let repo = match bocchi_models::HfModelRepo::new(&repo_id) {
                Ok(r) => r,
                Err(e) => {
                    eprintln!("Failed to connect to HuggingFace Hub: {e}");
                    std::process::exit(1);
                }
            };

            let components = [
                "model_index.json",
                "text_encoder/model.safetensors",
                "unet/diffusion_pytorch_model.safetensors",
                "vae/diffusion_pytorch_model.safetensors",
                "tokenizer/vocab.json",
                "tokenizer/merges.txt",
            ];

            for file in &components {
                match repo.get(file) {
                    Ok(path) => eprintln!("  OK: {file} -> {}", path.display()),
                    Err(e) => eprintln!("  SKIP: {file} ({e})"),
                }
            }
            eprintln!("Download complete. Files are cached locally.");
        }

        Commands::Info { model } => {
            if is_local_path(&model) {
                let index_path = Path::new(&model).join("model_index.json");
                match std::fs::read_to_string(&index_path) {
                    Ok(data) => {
                        eprintln!("Model directory: {model}");
                        eprintln!("model_index.json:");
                        println!("{data}");
                    }
                    Err(e) => {
                        eprintln!("Failed to read model_index.json: {e}");
                        std::process::exit(1);
                    }
                }
            } else {
                let repo = match bocchi_models::HfModelRepo::new(&model) {
                    Ok(r) => r,
                    Err(e) => {
                        eprintln!("Failed to connect to HuggingFace Hub: {e}");
                        std::process::exit(1);
                    }
                };

                match repo.pipeline_type() {
                    Ok(pt) => {
                        eprintln!("Repository: {model}");
                        eprintln!("Pipeline type: {pt:?}");
                    }
                    Err(e) => {
                        eprintln!("Failed to detect pipeline type: {e}");
                        std::process::exit(1);
                    }
                }
            }
        }
    }
}
```

- [ ] **Step 2: Verify it compiles without the `cuda` feature**

Run: `cargo check -p bocchi-cli`
Expected: compiles. The `#[cfg(not(feature = "cuda"))]` block handles the case where `--device cuda:*` is used without the feature.

- [ ] **Step 3: Verify it compiles with the `cuda` feature**

Run: `cargo check -p bocchi-cli --features cuda`
Expected: compiles (requires CUDA toolkit installed)

- [ ] **Step 4: Quick smoke test (CPU path, no model needed)**

Run: `cargo run -p bocchi-cli -- generate --device cpu -m nonexistent-model -p "test" 2>&1 | head -5`
Expected: error about model loading (not about CLI parsing)

- [ ] **Step 5: Commit**

```bash
git add crates/bocchi-cli/src/main.rs
git commit -m "feat(cli): rewrite generate command with CUDA backend dispatch and full pipeline"
```

---

### Task 5: Final verification

- [ ] **Step 1: Run all tests across the workspace**

Run: `cargo test --workspace --exclude bocchi-backend-cuda`
Expected: all tests pass

- [ ] **Step 2: Run CUDA-specific check (if CUDA toolkit available)**

Run: `cargo check -p bocchi-cli --features cuda`
Expected: compiles

- [ ] **Step 3: End-to-end test (requires CUDA GPU + model download)**

Run:
```bash
cargo run -p bocchi-cli --features cuda --release -- generate \
    --device cuda:0 \
    -m runwayml/stable-diffusion-v1-5 \
    -p "a photograph of a mountain landscape at sunset" \
    --output test_output.png \
    --steps 20 \
    --cfg-scale 7.5 \
    --scheduler euler
```
Expected: `test_output.png` is created with a 512x512 image

- [ ] **Step 4: Test JPEG output**

Run:
```bash
cargo run -p bocchi-cli --features cuda --release -- generate \
    --device cuda:0 \
    -m runwayml/stable-diffusion-v1-5 \
    -p "a cat sitting on a windowsill" \
    --output test_output.jpg \
    --steps 10
```
Expected: `test_output.jpg` is created

- [ ] **Step 5: Clean up test outputs**

```bash
rm -f test_output.png test_output.jpg
```
