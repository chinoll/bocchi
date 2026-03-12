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
   - Load tokenizer via `ClipTokenizer::from_pretrained()` from the model directory (need to resolve tokenizer path from the HF cache or local dir)
   - Construct scheduler based on `--scheduler` arg: map string name to concrete type (`"euler"` -> `EulerDiscreteScheduler`, `"ddim"` -> `DDIMScheduler`, `"ddpm"` -> `DDPMScheduler`, `"dpm"` -> `DPMSolverPPScheduler`)
   - Construct `GuidanceConfig::ClassifierFree { scale: cfg_scale }`
   - Call `DiffusionModel::generate()` with a `GenerateParams` struct
   - Call `save_tensor_as_image()` to write the result

4. **Tokenizer access.** The current `DiffusionModel` struct does not hold a tokenizer. Two options:
   - **Option A:** Add a `tokenizer: ClipTokenizer` field to `DiffusionModel` and load it during `from_pretrained`/`from_local`.
   - **Option B:** Load the tokenizer separately in the CLI.

   **Decision: Option A.** The tokenizer is always needed for inference, and the loading code in `hub.rs` already has access to the tokenizer path. This keeps the CLI simple.

### Layer 3: Tensor to Image File

**File:** new `bocchi-models/src/pipeline/image_utils.rs`

A utility function to convert a pipeline output tensor to an image file:

```rust
pub fn save_tensor_as_image<B: Backend>(
    tensor: &Tensor<B>,
    shape: &Shape,       // [1, 3, H, W]
    backend: &B,
    path: impl AsRef<Path>,
) -> Result<()>
```

Steps:
1. `backend.to_vec_f32()` to get pixel data on host
2. Rescale from `[-1, 1]` to `[0, 255]`, clamp
3. Transpose from CHW `[1, 3, H, W]` to HWC `[H, W, 3]` layout
4. `image::RgbImage::from_raw(width, height, pixels)`
5. `img.save(path)` -- the `image` crate auto-selects format from extension (`.png`, `.jpg`, `.jpeg`)

Export from `bocchi-models/src/pipeline/mod.rs`.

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

### `bocchi-models/src/hub.rs`

Update `load_sd15`, `load_sd15_local`, `load_sdxl`, `load_sdxl_local` to also load the tokenizer and include it in the returned `DiffusionModel`.

### `bocchi-models/src/pipeline/mod.rs`

Add `pub mod image_utils;` and re-export `save_tensor_as_image`.

## File Change Summary

| File | Change Type | Description |
|------|-------------|-------------|
| `bocchi-cli/Cargo.toml` | Modify | Add `cuda` feature, optional `bocchi-backend-cuda` dep |
| `bocchi-cli/src/main.rs` | Modify | Rewrite generate command with CUDA dispatch and pipeline call |
| `bocchi-models/src/model.rs` | Modify | Add `tokenizer` field, simplify `GenerateParams` |
| `bocchi-models/src/hub.rs` | Modify | Load tokenizer in `load_sd15/sdxl` functions |
| `bocchi-models/src/pipeline/image_utils.rs` | New | Tensor-to-image conversion and save |
| `bocchi-models/src/pipeline/mod.rs` | Modify | Export `image_utils` module |
| `bocchi-models/src/lib.rs` | Possibly modify | Re-export `save_tensor_as_image` if needed |

## Files NOT Changed

- CUDA backend (`bocchi-backend-cuda/`) -- already complete
- Core tensor/backend abstractions (`bocchi-core/`) -- no changes needed
- Model implementations (CLIP, UNet, VAE) -- already complete
- Schedulers -- already complete
- Guidance -- already complete
- Pipeline `generate()` logic -- already complete
- Server (`bocchi-server/`) -- out of scope

## Error Handling

- Missing CUDA feature: compile-time error message via `#[cfg]` with a clear message
- Invalid `--device` format: parse error with usage hint
- Model download failure: propagate `hf-hub` errors
- CUDA initialization failure: propagate `CudaBackend::new()` error
- Unsupported scheduler name: error listing valid options

## Testing

- Unit test for `save_tensor_as_image` with a small synthetic tensor
- Integration: manual test with `cargo run -p bocchi-cli --features cuda -- generate --device cuda:0 -m runwayml/stable-diffusion-v1-5 -p "a photo of a cat" --output test.png`
