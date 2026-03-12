# CUDA End-to-End Inference Pipeline

## Goal

Connect the existing CUDA backend, model loading, and pipeline code so that `bocchi generate --device cuda:N` produces an image file from a text prompt. Support both SD1.5 and SDXL models.

## Scope

- CLI `generate` command only (no server, no RL endpoints, no img2img)
- CUDA backend via Cargo feature flag
- Scheduler selection via `--scheduler` CLI arg
- Output to PNG or JPEG based on file extension

## Architecture

Three layers of changes, ordered by dependency:

### Layer 1: Cargo Feature Gate

**File:** `bocchi-cli/Cargo.toml`

Add a `cuda` feature that optionally depends on `bocchi-backend-cuda`:

```toml
[features]
cuda = ["bocchi-backend-cuda"]

[dependencies]
bocchi-backend-cuda = { workspace = true, optional = true }
```

Build with: `cargo run -p bocchi-cli --features cuda -- generate --device cuda:0 ...`

No changes to the workspace root `Cargo.toml` `default-members`.

### Layer 2: CLI Generate Command

**File:** `bocchi-cli/src/main.rs`

Rewrite the `Commands::Generate` handler:

1. **Parse device string.** Extract device ID from `cuda:N` format. Error if `--device cuda:*` is used without the `cuda` feature compiled in.

2. **Backend dispatch.** Use a generic helper function `run_generate<B: Backend>(backend: B, ...)` to avoid duplicating pipeline logic between CPU and CUDA paths. The caller matches on device string and instantiates the correct backend:
   - `"cpu"` -> `CpuBackend` (will fail at runtime on unsupported ops, which is expected)
   - `"cuda:N"` -> `CudaBackend::new(N)` (behind `#[cfg(feature = "cuda")]`)

3. **Inside `run_generate`:**
   - Load model via `DiffusionModel::from_pretrained()` or `from_local()` (already implemented)
   - Construct scheduler based on `--scheduler` arg using `SchedulerConfig::default()` (1000 train timesteps, scaled_linear betas, epsilon prediction -- standard for both SD1.5 and SDXL):
     - `"euler"` -> `EulerDiscreteScheduler::new(config)`
     - `"ddim"` -> `DDIMScheduler::new(config)`
     - `"ddpm"` -> `DDPMScheduler::new(config)`
     - `"dpm"` -> `DPMSolverPPScheduler::new(config)`
     - `"flow_match"` -> `FlowMatchEulerScheduler::new(config)` (included for completeness; primarily for Flux models)
   - Construct `GuidanceConfig::ClassifierFree { scale: cfg_scale }`
   - Call `DiffusionModel::generate()` with a `GenerateParams` struct
   - Print step progress: `eprintln!("Step {}/{}", i+1, total_steps)` during the denoising loop
   - Call `save_tensor_as_image()` to write the result

4. **CLI uses `DiffusionModel::generate()` directly** (not `Txt2ImgPipeline`). `DiffusionModel::generate()` supports both SD1.5 (single CLIP) and SDXL (dual CLIP) via the `TextEncoder` enum, while `Txt2ImgPipeline` only handles single CLIP. `Txt2ImgPipeline` remains available for single-CLIP-only consumers but is not used in the CLI path.

### Layer 3: Tensor to Image File

**File:** new `bocchi-models/src/pipeline/image_utils.rs`

A utility function to convert a pipeline output tensor to an image file:

```rust
pub fn save_tensor_as_image<B: Backend>(
    tensor: &Tensor<B>,
    path: impl AsRef<Path>,
) -> Result<()>
```

The `Tensor<B>` already provides `shape()`, `backend()`, and `to_vec_f32()` methods, so no separate `Shape` or `Backend` parameters are needed.

The VAE decoder output is in `[-1, 1]` range (standard for Stable Diffusion VAE decoders).

Steps:
1. `tensor.to_vec_f32()` to get pixel data on host
2. Extract H, W from `tensor.shape()` (expected `[1, 3, H, W]`)
3. Rescale from `[-1, 1]` to `[0, 255]`, clamp to `[0, 255]`
4. Transpose from CHW `[1, 3, H, W]` to HWC `[H, W, 3]` layout
5. `image::RgbImage::from_raw(width, height, pixels)`
6. `img.save(path)` -- the `image` crate auto-selects format from extension (`.png`, `.jpg`, `.jpeg`)

Export from `bocchi-models/src/pipeline/mod.rs` and re-export from `bocchi-models/src/lib.rs`.

## Changes to Existing Code

### `bocchi-models/src/model.rs`

Add `tokenizer: ClipTokenizer` field to `DiffusionModel<B>`:

```rust
pub struct DiffusionModel<B: Backend> {
    pub text_encoder: TextEncoder<B>,
    pub denoiser: Denoiser<B>,
    pub vae_decoder: VaeDecoder<B>,
    pub tokenizer: ClipTokenizer,  // NEW
}
```

Update `GenerateParams` to remove its `tokenizer` field (use `self.tokenizer` instead).

**Note on single tokenizer for SDXL:** Both CLIP-L and CLIP-G in SDXL use the same OpenAI CLIP BPE vocabulary (49408 entries). The current `SdxlDualClip::forward()` already takes two identical token streams. A single `ClipTokenizer` instance is sufficient for both SD1.5 and SDXL. If a future model family requires a distinct second tokenizer, this field can be extended to an enum.

### `bocchi-models/src/hub.rs`

Update `load_sd15`, `load_sd15_local`, `load_sdxl`, `load_sdxl_local` to also load the tokenizer and include it in the returned `DiffusionModel`.

Tokenizer loading patterns:
- **HF path:** Use the existing `repo.get_tokenizer_files("tokenizer")` to get `(vocab_path, merges_path)`, then `ClipTokenizer::from_files(vocab, merges)`. This reuses the same `HfModelRepo` instance -- no redundant repo creation.
- **Local path:** Use `ClipTokenizer::from_pretrained(dir.join("tokenizer"))`.

### `bocchi-models/src/pipeline/mod.rs`

Add `pub mod image_utils;` and re-export `save_tensor_as_image`.

### `bocchi-models/src/lib.rs`

Re-export `pipeline::image_utils::save_tensor_as_image` for convenient access.

## File Change Summary

| File | Change Type | Description |
|------|-------------|-------------|
| `bocchi-cli/Cargo.toml` | Modify | Add `cuda` feature, optional `bocchi-backend-cuda` dep |
| `bocchi-cli/src/main.rs` | Modify | Rewrite generate command with CUDA dispatch and pipeline call |
| `bocchi-models/src/model.rs` | Modify | Add `tokenizer` field, remove it from `GenerateParams` |
| `bocchi-models/src/hub.rs` | Modify | Load tokenizer in all four `load_*` functions |
| `bocchi-models/src/pipeline/image_utils.rs` | New | Tensor-to-image conversion and save |
| `bocchi-models/src/pipeline/mod.rs` | Modify | Export `image_utils` module |
| `bocchi-models/src/lib.rs` | Modify | Re-export `save_tensor_as_image` |

## Files NOT Changed

- CUDA backend (`bocchi-backend-cuda/`) -- already complete
- Core tensor/backend abstractions (`bocchi-core/`) -- no changes needed
- Model implementations (CLIP, UNet, VAE) -- already complete
- Schedulers -- already complete
- Guidance -- already complete
- Pipeline `generate()` logic -- already complete (progress reporting is done at CLI level)
- Server (`bocchi-server/`) -- out of scope
- `Txt2ImgPipeline` -- remains as-is for single-CLIP consumers; CLI uses `DiffusionModel::generate()` instead

## Error Handling

- Missing CUDA feature: compile-time error message via `#[cfg]` with a clear message
- Invalid `--device` format: parse error with usage hint
- Model download failure: propagate `hf-hub` errors
- CUDA initialization failure: propagate `CudaBackend::new()` error
- Unsupported scheduler name: error listing valid options
- SDXL resolution warning: log a warning when SDXL is used with non-1024x1024 resolution

## Testing

- Unit test for `save_tensor_as_image` with a small synthetic tensor
- Integration: manual test with `cargo run -p bocchi-cli --features cuda -- generate --device cuda:0 -m runwayml/stable-diffusion-v1-5 -p "a photo of a cat" --output test.png`
