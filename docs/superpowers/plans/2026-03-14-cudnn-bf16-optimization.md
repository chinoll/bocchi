# cuDNN Migration + BF16 Default Optimization Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the inference pipeline default to bf16, use cuDNN for all supported ops (replacing CPU round-trips and naive kernels), and warn when falling back to fp32.

**Architecture:** Add new Backend trait methods (`softmax`, `broadcast_add`, `upsample_nearest2x`). Implement them via cuDNN Legacy API. Extend `conv2d` and `attention` to support bf16. Add CLI `--dtype` flag (default bf16) with a global fp32 warning mechanism. Remove all GPU-CPU-GPU round-trips from the hot path.

**Tech Stack:** cuDNN 9.10.2 Legacy API, cuBLAS bf16 gemm, CUDA C kernels via NVRTC (for upsample/concat only)

**Baseline (fp32):** clip=697ms, denoise=57057ms (2853ms/step), vae=4297ms, total=62055ms. PyTorch ~4.9s.

---

## Chunk 1: Infrastructure — fp32 Warning + CLI + DType

### Task 1: Add fp32 warning infrastructure

**Files:**
- Create: `crates/bocchi-core/src/dtype_policy.rs`
- Modify: `crates/bocchi-core/src/lib.rs`

This module provides a global atomic flag and a check function. When fp32 is NOT explicitly requested via CLI but an fp32 kernel is dispatched, emit `tracing::warn!` with a backtrace snippet.

- [ ] **Step 1: Create dtype_policy module**

```rust
// crates/bocchi-core/src/dtype_policy.rs
use std::sync::atomic::{AtomicBool, Ordering};

/// Set to true when user explicitly passes --dtype=fp32.
static FP32_EXPLICIT: AtomicBool = AtomicBool::new(false);

/// Mark fp32 as explicitly requested (call from CLI).
pub fn allow_fp32() {
    FP32_EXPLICIT.store(true, Ordering::Relaxed);
}

/// Check if fp32 was explicitly allowed.
pub fn is_fp32_allowed() -> bool {
    FP32_EXPLICIT.load(Ordering::Relaxed)
}

/// Emit a warning if dtype is F32 and user didn't explicitly opt in.
/// Call this at the entry of performance-critical backend ops.
pub fn warn_fp32_fallback(op_name: &str, dtype: crate::DType) {
    if dtype == crate::DType::F32 && !is_fp32_allowed() {
        let bt = std::backtrace::Backtrace::capture();
        tracing::warn!(
            "fp32 kernel dispatched for '{op_name}' without --dtype=fp32. \
             Use --dtype=fp32 to suppress this warning.\n{bt}"
        );
    }
}
```

- [ ] **Step 2: Register module in lib.rs**

Add `pub mod dtype_policy;` to `crates/bocchi-core/src/lib.rs` and re-export.

- [ ] **Step 3: Build and verify**

Run: `cargo build -p bocchi-core`

- [ ] **Step 4: Commit**

```
feat(core): add fp32 warning infrastructure with global flag
```

### Task 2: Add DType::from_str and CLI --dtype flag

**Files:**
- Modify: `crates/bocchi-core/src/dtype.rs`
- Modify: `crates/bocchi-cli/src/main.rs`
- Modify: `crates/bocchi-models/src/model.rs`

- [ ] **Step 1: Implement FromStr for DType**

```rust
// In crates/bocchi-core/src/dtype.rs
impl std::str::FromStr for DType {
    type Err = String;
    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s.to_lowercase().as_str() {
            "f32" | "fp32" | "float32" => Ok(DType::F32),
            "f16" | "fp16" | "float16" => Ok(DType::F16),
            "bf16" | "bfloat16" => Ok(DType::BF16),
            _ => Err(format!("Unknown dtype: '{s}'. Valid: f32, f16, bf16")),
        }
    }
}
```

- [ ] **Step 2: Add --dtype to CLI Generate command**

Add to the Generate variant in `bocchi-cli/src/main.rs`:
```rust
/// Data type for inference (f32, f16, bf16)
#[arg(long, default_value = "bf16")]
dtype: String,
```

Parse it in the match arm and call `bocchi_core::dtype_policy::allow_fp32()` if dtype is "f32". Pass the parsed `DType` to `run_generate`.

- [ ] **Step 3: Add dtype to GenerateParams**

In `crates/bocchi-models/src/model.rs`, add `pub dtype: DType` to `GenerateParams`. Use it for `Tensor::randn` and initial noise. Cast model weights if needed (weight loading already handles dtype from safetensors; we'll add casting in a later task).

- [ ] **Step 4: Build and test CLI**

```bash
cargo build --release --features cuda
cargo run --release --features cuda --bin bocchi-cli -- generate --help
```

Verify `--dtype` appears with default "bf16".

- [ ] **Step 5: Commit**

```
feat(cli): add --dtype flag with bf16 default and fp32 warning
```

---

## Chunk 2: Backend Trait Extensions + cuDNN Legacy API

### Task 3: Add softmax to Backend trait + cuDNN implementation

**Files:**
- Modify: `crates/bocchi-core/src/backend.rs` — add `softmax` method
- Modify: `crates/bocchi-core/src/cpu_backend.rs` — stub
- Modify: `crates/bocchi-backend-cuda/src/cudnn_ops.rs` — cuDNN SoftmaxForward
- Modify: `crates/bocchi-backend-cuda/src/lib.rs` — impl trait method
- Modify: `crates/bocchi-core/src/tensor.rs` — delegate to backend

- [ ] **Step 1: Add `softmax` to Backend trait**

```rust
// In backend.rs, after the `mean` method:
fn softmax(
    &self,
    a: &Self::Storage,
    shape: &Shape,
    dtype: DType,
    dim: usize,
) -> Result<Self::Storage>;
```

- [ ] **Step 2: Stub in CpuBackend**

```rust
fn softmax(&self, _a: &Self::Storage, _shape: &Shape, _dtype: DType, _dim: usize) -> Result<Self::Storage> {
    todo!("CpuBackend::softmax not yet implemented")
}
```

- [ ] **Step 3: Implement cuDNN softmax in cudnn_ops.rs**

Use `cudnnSoftmaxForward` with `CUDNN_SOFTMAX_ACCURATE` and `CUDNN_SOFTMAX_MODE_CHANNEL` (for softmax along a specific dimension). The tensor descriptor maps the reduction axis to the C dimension of a 4D descriptor.

Must support f32, f16, bf16. Alpha/beta scaling factors are always f32.

Use the `CachedCudnnHandle` passed from the backend, NOT create a new `Cudnn::new()`.

- [ ] **Step 4: Wire up in CudaBackend::softmax**

```rust
fn softmax(&self, a: &Self::Storage, shape: &Shape, dtype: DType, dim: usize) -> Result<Self::Storage> {
    cudnn_ops::softmax(&self.cudnn, &self.stream, a, shape, dtype, dim)
}
```

- [ ] **Step 5: Update Tensor::softmax to delegate to backend**

Replace the CPU-side implementation in `tensor.rs` with:
```rust
pub fn softmax(&self, dim: isize) -> Result<Self> {
    let ndim = self.shape.dims().len() as isize;
    let axis = if dim < 0 { (ndim + dim) as usize } else { dim as usize };
    let storage = self.backend.softmax(&self.storage, &self.shape, self.dtype, axis)?;
    Ok(self.wrap(storage, self.shape.clone(), self.dtype))
}
```

- [ ] **Step 6: Build and run ops test**

```bash
cargo run --release --features cuda --bin bocchi-cli -- debug --device cuda:0 --model runwayml/stable-diffusion-v1-5 --ref-dir /tmp/bocchi_ref --component ops
```

Verify Softmax still MATCH.

- [ ] **Step 7: Commit**

```
feat(backend): add softmax via cuDNN, replacing CPU fallback
```

### Task 4: Add broadcast_add to Backend trait + cuDNN AddTensor

**Files:**
- Modify: `crates/bocchi-core/src/backend.rs`
- Modify: `crates/bocchi-core/src/cpu_backend.rs`
- Modify: `crates/bocchi-backend-cuda/src/cudnn_ops.rs`
- Modify: `crates/bocchi-backend-cuda/src/lib.rs`
- Modify: `crates/bocchi-core/src/tensor.rs`
- Modify: `crates/bocchi-models/src/unet/blocks.rs`

- [ ] **Step 1: Add `broadcast_add` to Backend trait**

```rust
fn broadcast_add(
    &self,
    x: &Self::Storage,
    x_shape: &Shape,
    bias: &Self::Storage,
    bias_shape: &Shape,
    dtype: DType,
) -> Result<Self::Storage>;
```

- [ ] **Step 2: Stub in CpuBackend**

- [ ] **Step 3: Implement via cuDNN `cudnnAddTensor`**

`cudnnAddTensor` computes: `C = alpha * A + beta * C`. It supports broadcasting where A has smaller dimensions.

For `[N,C,1,1] + [N,C,H,W]`: create A descriptor as `[N,C,1,1]`, C descriptor as `[N,C,H,W]`. Clone C first (it's in-place), then add A into it.

For `[M,N] + [N]` (Linear bias): create A descriptor as `[1,1,1,N]`, C descriptor as `[1,1,M,N]`.

Must support f32, f16, bf16.

- [ ] **Step 4: Wire up in CudaBackend and update Tensor::broadcast_add**

Replace the CPU round-trip in `tensor.rs:broadcast_add` with backend dispatch.

- [ ] **Step 5: Fix `broadcast_add_4d` in unet/blocks.rs**

Replace the CPU round-trip function `broadcast_add_4d` with a call to `backend.broadcast_add()`.

- [ ] **Step 6: Fix conv2d bias add**

Replace `add_bias_nchw` CPU round-trip in `conv.rs` with `cudnnAddTensor`.

- [ ] **Step 7: Build and run full debug**

```bash
cargo run --release --features cuda --bin bocchi-cli -- debug --device cuda:0 --model runwayml/stable-diffusion-v1-5 --ref-dir /tmp/bocchi_ref --component all
```

All components must still MATCH.

- [ ] **Step 8: Commit**

```
feat(backend): add broadcast_add via cuDNN AddTensor, eliminating CPU round-trips
```

### Task 5: Add upsample_nearest2x via CUDA kernel

**Files:**
- Modify: `crates/bocchi-core/src/backend.rs`
- Modify: `crates/bocchi-core/src/cpu_backend.rs`
- Modify: `crates/bocchi-backend-cuda/src/kernels.rs` — add CUDA C kernel
- Modify: `crates/bocchi-backend-cuda/src/elementwise.rs` — add dispatch function
- Modify: `crates/bocchi-backend-cuda/src/lib.rs`
- Modify: `crates/bocchi-models/src/unet/blocks.rs`
- Modify: `crates/bocchi-models/src/vae/decoder.rs`

- [ ] **Step 1: Add `upsample_nearest2x` to Backend trait**

```rust
fn upsample_nearest2x(
    &self,
    input: &Self::Storage,
    shape: &Shape, // [N, C, H, W]
    dtype: DType,
) -> Result<Self::Storage>;
```

- [ ] **Step 2: Stub in CpuBackend**

- [ ] **Step 3: Add CUDA C kernel to kernels.rs**

Add `upsample_nearest2x_f32`, `_f16`, `_bf16` kernels. Each thread handles one output element, computing the source index via `src_y = dst_y / 2`, `src_x = dst_x / 2`.

- [ ] **Step 4: Add dispatch in elementwise.rs + wire up in lib.rs**

- [ ] **Step 5: Replace CPU upsample in unet/blocks.rs and vae/decoder.rs**

Both `Upsample2D::forward` implementations should use `backend.upsample_nearest2x()`.

- [ ] **Step 6: Build and run full debug**

All components must still MATCH.

- [ ] **Step 7: Commit**

```
feat(backend): add upsample_nearest2x CUDA kernel, eliminating CPU round-trips
```

---

## Chunk 3: BF16 Support for Conv2d + Attention

### Task 6: Make conv2d support bf16/f16

**Files:**
- Modify: `crates/bocchi-backend-cuda/src/conv.rs`

The cuDNN ConvForward API supports f16 and bf16 with f32 compute type. The key changes:
1. Remove the `if dtype != DType::F32` guard
2. Create descriptors with the correct cuDNN data type
3. Set math type to `CUDNN_TENSOR_OP_MATH` for tensor core acceleration
4. Replace `add_bias_nchw` CPU round-trip with `cudnnAddTensor` (from Task 4)

- [ ] **Step 1: Refactor conv2d to be dtype-generic**

Use `cudnn_sys` raw API instead of cudarc's typed wrapper to support all three dtypes. Create tensor/filter descriptors with the correct `cudnnDataType_t`. Set conv descriptor's compute type to f32 (standard mixed precision).

- [ ] **Step 2: Use cudnnAddTensor for bias instead of CPU round-trip**

- [ ] **Step 3: Enable tensor core math**

Set `CUDNN_TENSOR_OP_MATH` on the conv descriptor for bf16/f16 paths to enable tensor core acceleration on RTX 4060.

- [ ] **Step 4: Build and test with fp32 first**

Run full debug, all MATCH.

- [ ] **Step 5: Commit**

```
feat(conv): support bf16/f16 conv2d with tensor cores, remove CPU bias round-trip
```

### Task 7: Make attention support bf16/f16

**Files:**
- Modify: `crates/bocchi-backend-cuda/src/attention.rs`

The cuBLAS+softmax fallback path currently only supports f32. Changes:
1. Remove `if dtype != DType::F32` guard
2. cuBLAS gemm already supports bf16 (the `blas.rs` matmul handles it)
3. cuDNN softmax already supports bf16 (from Task 3)
4. The reshape kernels already have bf16 variants
5. Fix: reuse `CachedCudnnHandle` for softmax instead of `Cudnn::new()`
6. Fix: remove dummy allocations when `need_reshape == false`

- [ ] **Step 1: Fix softmax to use CachedCudnnHandle**

Replace `Cudnn::new(stream.clone())` at L556 with the passed-in `cudnn_handle`. Use raw `cudnnSoftmaxForward` via sys bindings.

- [ ] **Step 2: Remove dummy allocations**

Use `Option` or references to avoid the 3 `alloc_zeros::<f32>(1)` calls.

- [ ] **Step 3: Extend cuBLAS+softmax path to bf16/f16**

The gemm calls need to use the correct alpha/beta types for bf16. Use `cublasGemmStridedBatchedEx` if needed for mixed-precision bf16 compute.

- [ ] **Step 4: Build and test**

Run ops debug (MHA and CrossAttn), all MATCH.

- [ ] **Step 5: Commit**

```
feat(attention): support bf16/f16, reuse cuDNN handle, remove dummy allocs
```

---

## Chunk 4: End-to-End BF16 Pipeline

### Task 8: Weight loading with dtype casting

**Files:**
- Modify: `crates/bocchi-models/src/hub.rs`
- Modify: `crates/bocchi-models/src/model.rs`

SD1.5 weights are stored as fp32 in safetensors. When `--dtype=bf16`, cast all weights to bf16 after loading.

- [ ] **Step 1: Add dtype parameter to model loading**

Add a `target_dtype: DType` parameter to `DiffusionModel::from_pretrained` / `from_local`. After loading each tensor, call `tensor.to_dtype(target_dtype)` if the tensor's dtype differs.

- [ ] **Step 2: Update CLI to pass dtype to model loading**

- [ ] **Step 3: Update `generate()` to use target dtype for noise**

Change `Tensor::randn(latent_shape, DType::F32, ...)` to use `params.dtype`.

- [ ] **Step 4: Build and test bf16 pipeline**

```bash
cargo run --release --features cuda --bin bocchi-cli -- generate \
  --device cuda:0 --model runwayml/stable-diffusion-v1-5 \
  --prompt "a cat sitting on a windowsill" \
  --output /tmp/bocchi_bf16.png --steps 20 --seed 42 --dtype bf16
```

Verify image quality (should be similar to fp32 baseline).

- [ ] **Step 5: Test fp32 explicit path still works**

```bash
cargo run --release --features cuda --bin bocchi-cli -- generate \
  --device cuda:0 --model runwayml/stable-diffusion-v1-5 \
  --prompt "a cat sitting on a windowsill" \
  --output /tmp/bocchi_fp32.png --steps 20 --seed 42 --dtype fp32
```

- [ ] **Step 6: Verify fp32 warning fires for default path**

Run without `--dtype` (defaults to bf16). If any op falls back to fp32, a warning should be emitted.

- [ ] **Step 7: Commit**

```
feat(pipeline): end-to-end bf16 inference with weight casting
```

### Task 9: Performance measurement + cleanup

**Files:**
- Modify: `crates/bocchi-models/src/model.rs` — timing already added
- Modify: `docs/baseline-2026-03-14.md` — add post-optimization numbers

- [ ] **Step 1: Run bf16 pipeline and record timing**

```bash
cargo run --release --features cuda --bin bocchi-cli -- generate \
  --device cuda:0 --model runwayml/stable-diffusion-v1-5 \
  --prompt "a cat sitting on a windowsill" \
  --output /tmp/bocchi_optimized.png --steps 20 --seed 42
```

Record TIMING output.

- [ ] **Step 2: Run full debug comparison in fp32 mode**

```bash
cargo run --release --features cuda --bin bocchi-cli -- debug \
  --device cuda:0 --model runwayml/stable-diffusion-v1-5 \
  --ref-dir /tmp/bocchi_ref --component all
```

All MATCH still holds.

- [ ] **Step 3: Update baseline document with post-optimization numbers**

- [ ] **Step 4: Commit all timing and docs**

```
docs: record post-optimization timing for bf16 pipeline
```

---

## File Change Summary

| File | Tasks | Changes |
|------|-------|---------|
| `bocchi-core/src/dtype_policy.rs` | 1 | NEW: fp32 warning global flag |
| `bocchi-core/src/dtype.rs` | 2 | +FromStr |
| `bocchi-core/src/lib.rs` | 1,2 | +module, +re-exports |
| `bocchi-core/src/backend.rs` | 3,4,5 | +softmax, +broadcast_add, +upsample_nearest2x |
| `bocchi-core/src/cpu_backend.rs` | 3,4,5 | stubs |
| `bocchi-core/src/tensor.rs` | 3,4 | delegate softmax+broadcast_add to backend |
| `bocchi-backend-cuda/src/cudnn_ops.rs` | 3,4 | +softmax, +broadcast_add via cuDNN |
| `bocchi-backend-cuda/src/conv.rs` | 4,6 | bf16 support, cuDNN bias, tensor cores |
| `bocchi-backend-cuda/src/attention.rs` | 7 | bf16 support, reuse handle, rm dummy allocs |
| `bocchi-backend-cuda/src/lib.rs` | 3,4,5,6,7 | impl new trait methods, fp32 warnings |
| `bocchi-backend-cuda/src/kernels.rs` | 5 | +upsample_nearest2x kernel |
| `bocchi-backend-cuda/src/elementwise.rs` | 5 | +upsample dispatch |
| `bocchi-models/src/model.rs` | 2,8 | +dtype in GenerateParams, weight casting |
| `bocchi-models/src/hub.rs` | 8 | +target_dtype param |
| `bocchi-models/src/unet/blocks.rs` | 4,5 | use backend broadcast_add + upsample |
| `bocchi-models/src/vae/decoder.rs` | 5 | use backend upsample |
| `bocchi-cli/src/main.rs` | 2 | +--dtype flag |
