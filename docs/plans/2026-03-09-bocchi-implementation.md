# Bocchi Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Build a Rust diffusion model inference framework that runs SD1.5 txt2img end-to-end on CUDA, with architecture supporting future expansion to SDXL, DiT, distributed inference, optimization plugins, and RL training framework integration.

**Architecture:** Layered abstraction — Backend trait at bottom, Tensor/nn modules in the middle, Models/Pipeline on top. Eager execution first, graph optimization hooks reserved. Plugin traits for attention/cache/quantization/graph passes. CFG as first-class guidance strategy. RL inference service for training framework integration. Multi-backend via generics monomorphized at compile time.

**Tech Stack:** Rust 2021 edition, cudarc (CUDA), safetensors crate, axum + tokio (server), clap (CLI), image crate (I/O), serde + serde_json (config).

**Design doc:** `docs/plans/2026-03-09-bocchi-design.md`

---

## Phase 1: Foundation (Tasks 1-8)

Goal: Workspace setup, core types, CPU reference backend, SafeTensors loading.

---

### Task 1: Workspace & Crate Scaffolding

**Files:**
- Create: `Cargo.toml` (workspace root)
- Create: `crates/bocchi-core/Cargo.toml`
- Create: `crates/bocchi-core/src/lib.rs`
- Create: `crates/bocchi-backend-cuda/Cargo.toml`
- Create: `crates/bocchi-backend-cuda/src/lib.rs`
- Create: `crates/bocchi-models/Cargo.toml`
- Create: `crates/bocchi-models/src/lib.rs`
- Create: `crates/bocchi-server/Cargo.toml`
- Create: `crates/bocchi-server/src/main.rs`
- Create: `crates/bocchi-cli/Cargo.toml`
- Create: `crates/bocchi-cli/src/main.rs`

**Step 1: Create workspace Cargo.toml**

```toml
[workspace]
resolver = "2"
members = [
    "crates/bocchi-core",
    "crates/bocchi-backend-cuda",
    "crates/bocchi-models",
    "crates/bocchi-server",
    "crates/bocchi-cli",
]

[workspace.package]
version = "0.1.0"
edition = "2021"
license = "MIT OR Apache-2.0"

[workspace.dependencies]
bocchi-core = { path = "crates/bocchi-core" }
bocchi-backend-cuda = { path = "crates/bocchi-backend-cuda" }
bocchi-models = { path = "crates/bocchi-models" }
half = "2"
safetensors = "0.4"
serde = { version = "1", features = ["derive"] }
serde_json = "1"
thiserror = "2"
tokio = { version = "1", features = ["full"] }
tracing = "0.1"
```

**Step 2: Create each crate's Cargo.toml and stub src**

bocchi-core/Cargo.toml:
```toml
[package]
name = "bocchi-core"
version.workspace = true
edition.workspace = true

[dependencies]
half.workspace = true
safetensors.workspace = true
serde.workspace = true
serde_json.workspace = true
thiserror.workspace = true
tracing.workspace = true
```

bocchi-backend-cuda/Cargo.toml:
```toml
[package]
name = "bocchi-backend-cuda"
version.workspace = true
edition.workspace = true

[dependencies]
bocchi-core.workspace = true
cudarc = { version = "0.16", features = ["cublas", "cudnn"] }
half.workspace = true
thiserror.workspace = true
tracing.workspace = true
```

bocchi-models/Cargo.toml:
```toml
[package]
name = "bocchi-models"
version.workspace = true
edition.workspace = true

[dependencies]
bocchi-core.workspace = true
serde.workspace = true
serde_json.workspace = true
thiserror.workspace = true
tracing.workspace = true
image = "0.25"
```

bocchi-server/Cargo.toml:
```toml
[package]
name = "bocchi-server"
version.workspace = true
edition.workspace = true

[dependencies]
bocchi-core.workspace = true
bocchi-models.workspace = true
axum = "0.8"
serde.workspace = true
serde_json.workspace = true
tokio.workspace = true
tracing.workspace = true
tracing-subscriber = "0.3"
```

bocchi-cli/Cargo.toml:
```toml
[package]
name = "bocchi-cli"
version.workspace = true
edition.workspace = true

[dependencies]
bocchi-core.workspace = true
bocchi-models.workspace = true
clap = { version = "4", features = ["derive"] }
serde.workspace = true
serde_json.workspace = true
tokio.workspace = true
tracing.workspace = true
tracing-subscriber = "0.3"
```

Stub each `src/lib.rs` with `// bocchi-<name>` comment, and each `src/main.rs` with `fn main() {}`.

**Step 3: Verify workspace builds**

Run: `cargo check`
Expected: Compiles with no errors.

**Step 4: Initialize git and commit**

```bash
cd bocchi
git init
cat > .gitignore << 'GITIGNORE'
/target
*.swp
*.swo
.DS_Store
GITIGNORE
git add .
git commit -m "chore: scaffold bocchi workspace with 5 crates"
```

---

### Task 2: DType, Shape, and Error Types

**Files:**
- Create: `crates/bocchi-core/src/dtype.rs`
- Create: `crates/bocchi-core/src/shape.rs`
- Create: `crates/bocchi-core/src/error.rs`
- Modify: `crates/bocchi-core/src/lib.rs`
- Test: `crates/bocchi-core/tests/shape_test.rs`

**Step 1: Write failing tests for Shape**

```rust
// crates/bocchi-core/tests/shape_test.rs
use bocchi_core::Shape;

#[test]
fn test_shape_new() {
    let s = Shape::new(vec![2, 3, 4]);
    assert_eq!(s.dims(), &[2, 3, 4]);
    assert_eq!(s.rank(), 3);
    assert_eq!(s.num_elements(), 24);
}

#[test]
fn test_shape_strides() {
    let s = Shape::new(vec![2, 3, 4]);
    assert_eq!(s.strides(), &[12, 4, 1]);
}

#[test]
fn test_shape_broadcast_compatible() {
    let a = Shape::new(vec![2, 3, 4]);
    let b = Shape::new(vec![1, 3, 4]);
    assert!(a.broadcast_compatible(&b));

    let c = Shape::new(vec![2, 5, 4]);
    assert!(!a.broadcast_compatible(&c));
}

#[test]
fn test_shape_scalar() {
    let s = Shape::scalar();
    assert_eq!(s.rank(), 0);
    assert_eq!(s.num_elements(), 1);
}
```

**Step 2: Run tests to verify they fail**

Run: `cargo test -p bocchi-core --test shape_test`
Expected: FAIL — `Shape` not found.

**Step 3: Implement DType**

```rust
// crates/bocchi-core/src/dtype.rs
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DType {
    F32,
    F16,
    BF16,
    I8,
    I4,
    U8,
}

impl DType {
    /// Size in bytes. I4 returns 1 (packed 2 per byte handled separately).
    pub fn size_in_bytes(&self) -> usize {
        match self {
            DType::F32 => 4,
            DType::F16 | DType::BF16 => 2,
            DType::I8 | DType::U8 => 1,
            DType::I4 => 1,
        }
    }

    pub fn is_float(&self) -> bool {
        matches!(self, DType::F32 | DType::F16 | DType::BF16)
    }

    pub fn is_quantized(&self) -> bool {
        matches!(self, DType::I8 | DType::I4)
    }
}
```

**Step 4: Implement Shape**

```rust
// crates/bocchi-core/src/shape.rs

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Shape {
    dims: Vec<usize>,
}

impl Shape {
    pub fn new(dims: Vec<usize>) -> Self {
        Self { dims }
    }

    pub fn scalar() -> Self {
        Self { dims: vec![] }
    }

    pub fn dims(&self) -> &[usize] {
        &self.dims
    }

    pub fn rank(&self) -> usize {
        self.dims.len()
    }

    pub fn num_elements(&self) -> usize {
        if self.dims.is_empty() {
            1
        } else {
            self.dims.iter().product()
        }
    }

    /// Row-major (C-order) strides.
    pub fn strides(&self) -> Vec<usize> {
        let mut strides = vec![1usize; self.dims.len()];
        for i in (0..self.dims.len()).rev().skip(1) {
            strides[i] = strides[i + 1] * self.dims[i + 1];
        }
        strides
    }

    pub fn broadcast_compatible(&self, other: &Shape) -> bool {
        self.dims
            .iter()
            .rev()
            .zip(other.dims.iter().rev())
            .all(|(a, b)| *a == *b || *a == 1 || *b == 1)
    }
}

impl std::fmt::Display for Shape {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "[")?;
        for (i, d) in self.dims.iter().enumerate() {
            if i > 0 {
                write!(f, ", ")?;
            }
            write!(f, "{}", d)?;
        }
        write!(f, "]")
    }
}
```

**Step 5: Implement Error types**

```rust
// crates/bocchi-core/src/error.rs
use thiserror::Error;

use crate::{DType, Shape};

#[derive(Debug, Error)]
pub enum BocchiError {
    #[error("Shape mismatch: expected {expected}, got {got}")]
    ShapeMismatch { expected: Shape, got: Shape },

    #[error("DType mismatch: expected {expected:?}, got {got:?}")]
    DTypeMismatch { expected: DType, got: DType },

    #[error("Invalid shape: {0}")]
    InvalidShape(String),

    #[error("Backend error: {0}")]
    BackendError(String),

    #[error("Weight loading error: {0}")]
    WeightError(String),

    #[error("Model error: {0}")]
    ModelError(String),

    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),
}

pub type Result<T> = std::result::Result<T, BocchiError>;
```

**Step 6: Wire up lib.rs**

```rust
// crates/bocchi-core/src/lib.rs
pub mod dtype;
pub mod error;
pub mod shape;

pub use dtype::DType;
pub use error::{BocchiError, Result};
pub use shape::Shape;
```

**Step 7: Run tests**

Run: `cargo test -p bocchi-core --test shape_test`
Expected: All 4 tests PASS.

**Step 8: Commit**

```bash
git add crates/bocchi-core/src/{dtype,shape,error}.rs crates/bocchi-core/src/lib.rs crates/bocchi-core/tests/
git commit -m "feat(core): add DType, Shape, and error types"
```

---

### Task 3: Backend Trait

**Files:**
- Create: `crates/bocchi-core/src/backend.rs`
- Modify: `crates/bocchi-core/src/lib.rs`

**Step 1: Define Backend trait and operator config types**

```rust
// crates/bocchi-core/src/backend.rs
use crate::{DType, Result, Shape};

/// Unique identifier for a tensor's storage.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TensorId(pub u64);

/// Configuration for conv2d operation.
#[derive(Debug, Clone)]
pub struct Conv2dConfig {
    pub stride: [usize; 2],
    pub padding: [usize; 2],
    pub dilation: [usize; 2],
    pub groups: usize,
}

impl Default for Conv2dConfig {
    fn default() -> Self {
        Self {
            stride: [1, 1],
            padding: [0, 0],
            dilation: [1, 1],
            groups: 1,
        }
    }
}

/// Configuration for attention operation.
#[derive(Debug, Clone)]
pub struct AttnConfig {
    pub num_heads: usize,
    pub head_dim: usize,
    pub causal: bool,
    pub scale: Option<f32>,
}

/// Core compute backend trait.
///
/// All compute backends (CUDA, CPU, Vulkan, etc.) implement this trait.
/// Operations consume and produce opaque `Storage` handles.
pub trait Backend: Clone + Send + Sync + 'static {
    type Storage: Send + Sync;

    // --- Memory management ---
    fn alloc(&self, shape: &Shape, dtype: DType) -> Result<Self::Storage>;
    fn copy(&self, src: &Self::Storage, dst: &mut Self::Storage) -> Result<()>;
    fn cast(&self, storage: &Self::Storage, src_dtype: DType, dst_dtype: DType) -> Result<Self::Storage>;

    // --- Data transfer ---
    fn from_slice_f32(&self, data: &[f32], shape: &Shape) -> Result<Self::Storage>;
    fn from_slice_f16(&self, data: &[half::f16], shape: &Shape) -> Result<Self::Storage>;
    fn to_vec_f32(&self, storage: &Self::Storage, shape: &Shape, dtype: DType) -> Result<Vec<f32>>;

    // --- Unary ops ---
    fn neg(&self, a: &Self::Storage, shape: &Shape, dtype: DType) -> Result<Self::Storage>;
    fn abs(&self, a: &Self::Storage, shape: &Shape, dtype: DType) -> Result<Self::Storage>;
    fn sqrt(&self, a: &Self::Storage, shape: &Shape, dtype: DType) -> Result<Self::Storage>;
    fn gelu(&self, a: &Self::Storage, shape: &Shape, dtype: DType) -> Result<Self::Storage>;
    fn silu(&self, a: &Self::Storage, shape: &Shape, dtype: DType) -> Result<Self::Storage>;
    fn sigmoid(&self, a: &Self::Storage, shape: &Shape, dtype: DType) -> Result<Self::Storage>;

    // --- Binary ops ---
    fn add(&self, a: &Self::Storage, b: &Self::Storage, shape: &Shape, dtype: DType) -> Result<Self::Storage>;
    fn sub(&self, a: &Self::Storage, b: &Self::Storage, shape: &Shape, dtype: DType) -> Result<Self::Storage>;
    fn mul(&self, a: &Self::Storage, b: &Self::Storage, shape: &Shape, dtype: DType) -> Result<Self::Storage>;
    fn div(&self, a: &Self::Storage, b: &Self::Storage, shape: &Shape, dtype: DType) -> Result<Self::Storage>;

    // --- Scalar ops ---
    fn add_scalar(&self, a: &Self::Storage, scalar: f64, shape: &Shape, dtype: DType) -> Result<Self::Storage>;
    fn mul_scalar(&self, a: &Self::Storage, scalar: f64, shape: &Shape, dtype: DType) -> Result<Self::Storage>;

    // --- Reduce ops ---
    fn sum(&self, a: &Self::Storage, shape: &Shape, dtype: DType, dim: usize) -> Result<Self::Storage>;
    fn mean(&self, a: &Self::Storage, shape: &Shape, dtype: DType, dim: usize) -> Result<Self::Storage>;

    // --- Matrix ops ---
    fn matmul(
        &self,
        a: &Self::Storage, a_shape: &Shape,
        b: &Self::Storage, b_shape: &Shape,
        dtype: DType,
    ) -> Result<Self::Storage>;

    fn conv2d(
        &self,
        input: &Self::Storage, input_shape: &Shape,
        weight: &Self::Storage, weight_shape: &Shape,
        bias: Option<&Self::Storage>,
        cfg: &Conv2dConfig,
        dtype: DType,
    ) -> Result<Self::Storage>;

    // --- Normalization ---
    fn group_norm(
        &self,
        input: &Self::Storage, input_shape: &Shape,
        weight: &Self::Storage,
        bias: &Self::Storage,
        num_groups: usize,
        eps: f64,
        dtype: DType,
    ) -> Result<Self::Storage>;

    fn layer_norm(
        &self,
        input: &Self::Storage, input_shape: &Shape,
        weight: &Self::Storage,
        bias: &Self::Storage,
        eps: f64,
        dtype: DType,
    ) -> Result<Self::Storage>;

    // --- Attention ---
    fn attention(
        &self,
        q: &Self::Storage, q_shape: &Shape,
        k: &Self::Storage, k_shape: &Shape,
        v: &Self::Storage, v_shape: &Shape,
        mask: Option<&Self::Storage>,
        cfg: &AttnConfig,
        dtype: DType,
    ) -> Result<Self::Storage>;

    // --- Shape ops ---
    fn reshape(&self, storage: &Self::Storage, src_shape: &Shape, dst_shape: &Shape) -> Result<Self::Storage>;
    fn transpose(&self, storage: &Self::Storage, shape: &Shape, dim0: usize, dim1: usize, dtype: DType) -> Result<Self::Storage>;
    fn cat(&self, storages: &[&Self::Storage], shapes: &[&Shape], dim: usize, dtype: DType) -> Result<Self::Storage>;
    fn chunk(&self, storage: &Self::Storage, shape: &Shape, chunks: usize, dim: usize, dtype: DType) -> Result<Vec<Self::Storage>>;

    // --- Backend info ---
    fn name(&self) -> &str;
    fn device_name(&self) -> String;
}

/// Extension trait for backends that support concurrent execution via streams.
pub trait ConcurrentBackend: Backend {
    type Stream: Send + Sync;

    fn create_stream(&self) -> Result<Self::Stream>;
    fn synchronize_stream(&self, stream: &Self::Stream) -> Result<()>;
}
```

**Step 2: Export from lib.rs**

Add to `crates/bocchi-core/src/lib.rs`:
```rust
pub mod backend;
pub use backend::{Backend, ConcurrentBackend, TensorId, Conv2dConfig, AttnConfig};
```

**Step 3: Verify it compiles**

Run: `cargo check -p bocchi-core`
Expected: Compiles.

**Step 4: Commit**

```bash
git add crates/bocchi-core/src/backend.rs crates/bocchi-core/src/lib.rs
git commit -m "feat(core): define Backend and ConcurrentBackend traits"
```

---

### Task 4: Tensor Type

**Files:**
- Create: `crates/bocchi-core/src/tensor.rs`
- Modify: `crates/bocchi-core/src/lib.rs`
- Test: `crates/bocchi-core/tests/tensor_test.rs`

**Step 1: Write failing tests**

```rust
// crates/bocchi-core/tests/tensor_test.rs
use bocchi_core::{CpuBackend, DType, Shape, Tensor};

#[test]
fn test_tensor_from_vec() {
    let backend = CpuBackend;
    let t = Tensor::from_vec(vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], Shape::new(vec![2, 3]), &backend).unwrap();
    assert_eq!(t.shape().dims(), &[2, 3]);
    assert_eq!(t.dtype(), DType::F32);
    assert_eq!(t.rank(), 2);
    assert_eq!(t.num_elements(), 6);
}

#[test]
fn test_tensor_add() {
    let backend = CpuBackend;
    let a = Tensor::from_vec(vec![1.0f32, 2.0, 3.0], Shape::new(vec![3]), &backend).unwrap();
    let b = Tensor::from_vec(vec![4.0f32, 5.0, 6.0], Shape::new(vec![3]), &backend).unwrap();
    let c = (&a + &b).unwrap();
    let result = c.to_vec_f32().unwrap();
    assert_eq!(result, vec![5.0, 7.0, 9.0]);
}

#[test]
fn test_tensor_matmul() {
    let backend = CpuBackend;
    // [2,3] x [3,2] = [2,2]
    let a = Tensor::from_vec(vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], Shape::new(vec![2, 3]), &backend).unwrap();
    let b = Tensor::from_vec(vec![7.0f32, 8.0, 9.0, 10.0, 11.0, 12.0], Shape::new(vec![3, 2]), &backend).unwrap();
    let c = a.matmul(&b).unwrap();
    assert_eq!(c.shape().dims(), &[2, 2]);
    let result = c.to_vec_f32().unwrap();
    assert_eq!(result, vec![58.0, 64.0, 139.0, 154.0]);
}

#[test]
fn test_tensor_mul_scalar() {
    let backend = CpuBackend;
    let a = Tensor::from_vec(vec![1.0f32, 2.0, 3.0], Shape::new(vec![3]), &backend).unwrap();
    let b = a.mul_scalar(2.0).unwrap();
    let result = b.to_vec_f32().unwrap();
    assert_eq!(result, vec![2.0, 4.0, 6.0]);
}
```

**Step 2: Run tests to verify they fail**

Run: `cargo test -p bocchi-core --test tensor_test`
Expected: FAIL — `CpuBackend`, `Tensor` not found.

**Step 3: Implement a minimal CPU backend (for testing)**

```rust
// crates/bocchi-core/src/cpu_backend.rs
use crate::backend::*;
use crate::{DType, Result, BocchiError, Shape};

#[derive(Debug, Clone)]
pub struct CpuBackend;

#[derive(Debug, Clone)]
pub struct CpuStorage {
    pub data: Vec<u8>,
}

impl CpuStorage {
    fn as_f32_slice(&self) -> &[f32] {
        let ptr = self.data.as_ptr() as *const f32;
        let len = self.data.len() / 4;
        unsafe { std::slice::from_raw_parts(ptr, len) }
    }

    fn as_f32_slice_mut(&mut self) -> &mut [f32] {
        let ptr = self.data.as_mut_ptr() as *mut f32;
        let len = self.data.len() / 4;
        unsafe { std::slice::from_raw_parts_mut(ptr, len) }
    }
}

impl Backend for CpuBackend {
    type Storage = CpuStorage;

    fn name(&self) -> &str { "cpu" }
    fn device_name(&self) -> String { "CPU".into() }

    fn alloc(&self, shape: &Shape, dtype: DType) -> Result<CpuStorage> {
        let size = shape.num_elements() * dtype.size_in_bytes();
        Ok(CpuStorage { data: vec![0u8; size] })
    }

    fn copy(&self, src: &CpuStorage, dst: &mut CpuStorage) -> Result<()> {
        dst.data = src.data.clone();
        Ok(())
    }

    fn cast(&self, _storage: &CpuStorage, _src: DType, _dst: DType) -> Result<CpuStorage> {
        todo!("CPU cast")
    }

    fn from_slice_f32(&self, data: &[f32], _shape: &Shape) -> Result<CpuStorage> {
        let bytes: Vec<u8> = data.iter().flat_map(|f| f.to_ne_bytes()).collect();
        Ok(CpuStorage { data: bytes })
    }

    fn from_slice_f16(&self, _data: &[half::f16], _shape: &Shape) -> Result<CpuStorage> {
        todo!("CPU f16")
    }

    fn to_vec_f32(&self, storage: &CpuStorage, _shape: &Shape, _dtype: DType) -> Result<Vec<f32>> {
        Ok(storage.as_f32_slice().to_vec())
    }

    // --- Unary ops (F32 only for now) ---
    fn neg(&self, a: &CpuStorage, shape: &Shape, _dtype: DType) -> Result<CpuStorage> {
        let data: Vec<f32> = a.as_f32_slice().iter().map(|x| -x).collect();
        self.from_slice_f32(&data, shape)
    }

    fn abs(&self, a: &CpuStorage, shape: &Shape, _dtype: DType) -> Result<CpuStorage> {
        let data: Vec<f32> = a.as_f32_slice().iter().map(|x| x.abs()).collect();
        self.from_slice_f32(&data, shape)
    }

    fn sqrt(&self, a: &CpuStorage, shape: &Shape, _dtype: DType) -> Result<CpuStorage> {
        let data: Vec<f32> = a.as_f32_slice().iter().map(|x| x.sqrt()).collect();
        self.from_slice_f32(&data, shape)
    }

    fn gelu(&self, a: &CpuStorage, shape: &Shape, _dtype: DType) -> Result<CpuStorage> {
        let data: Vec<f32> = a.as_f32_slice().iter().map(|x| {
            0.5 * x * (1.0 + ((2.0f32 / std::f32::consts::PI).sqrt() * (x + 0.044715 * x.powi(3))).tanh())
        }).collect();
        self.from_slice_f32(&data, shape)
    }

    fn silu(&self, a: &CpuStorage, shape: &Shape, _dtype: DType) -> Result<CpuStorage> {
        let data: Vec<f32> = a.as_f32_slice().iter().map(|x| x / (1.0 + (-x).exp())).collect();
        self.from_slice_f32(&data, shape)
    }

    fn sigmoid(&self, a: &CpuStorage, shape: &Shape, _dtype: DType) -> Result<CpuStorage> {
        let data: Vec<f32> = a.as_f32_slice().iter().map(|x| 1.0 / (1.0 + (-x).exp())).collect();
        self.from_slice_f32(&data, shape)
    }

    // --- Binary ops ---
    fn add(&self, a: &CpuStorage, b: &CpuStorage, shape: &Shape, _dtype: DType) -> Result<CpuStorage> {
        let data: Vec<f32> = a.as_f32_slice().iter().zip(b.as_f32_slice()).map(|(a, b)| a + b).collect();
        self.from_slice_f32(&data, shape)
    }

    fn sub(&self, a: &CpuStorage, b: &CpuStorage, shape: &Shape, _dtype: DType) -> Result<CpuStorage> {
        let data: Vec<f32> = a.as_f32_slice().iter().zip(b.as_f32_slice()).map(|(a, b)| a - b).collect();
        self.from_slice_f32(&data, shape)
    }

    fn mul(&self, a: &CpuStorage, b: &CpuStorage, shape: &Shape, _dtype: DType) -> Result<CpuStorage> {
        let data: Vec<f32> = a.as_f32_slice().iter().zip(b.as_f32_slice()).map(|(a, b)| a * b).collect();
        self.from_slice_f32(&data, shape)
    }

    fn div(&self, a: &CpuStorage, b: &CpuStorage, shape: &Shape, _dtype: DType) -> Result<CpuStorage> {
        let data: Vec<f32> = a.as_f32_slice().iter().zip(b.as_f32_slice()).map(|(a, b)| a / b).collect();
        self.from_slice_f32(&data, shape)
    }

    fn add_scalar(&self, a: &CpuStorage, scalar: f64, shape: &Shape, _dtype: DType) -> Result<CpuStorage> {
        let s = scalar as f32;
        let data: Vec<f32> = a.as_f32_slice().iter().map(|x| x + s).collect();
        self.from_slice_f32(&data, shape)
    }

    fn mul_scalar(&self, a: &CpuStorage, scalar: f64, shape: &Shape, _dtype: DType) -> Result<CpuStorage> {
        let s = scalar as f32;
        let data: Vec<f32> = a.as_f32_slice().iter().map(|x| x * s).collect();
        self.from_slice_f32(&data, shape)
    }

    // --- Reduce ops ---
    fn sum(&self, _a: &CpuStorage, _shape: &Shape, _dtype: DType, _dim: usize) -> Result<CpuStorage> {
        todo!("CPU sum")
    }

    fn mean(&self, _a: &CpuStorage, _shape: &Shape, _dtype: DType, _dim: usize) -> Result<CpuStorage> {
        todo!("CPU mean")
    }

    // --- Matrix ops ---
    fn matmul(&self, a: &CpuStorage, a_shape: &Shape, b: &CpuStorage, b_shape: &Shape, _dtype: DType) -> Result<CpuStorage> {
        let a_dims = a_shape.dims();
        let b_dims = b_shape.dims();
        let m = a_dims[a_dims.len() - 2];
        let k = a_dims[a_dims.len() - 1];
        let n = b_dims[b_dims.len() - 1];

        let a_data = a.as_f32_slice();
        let b_data = b.as_f32_slice();
        let mut out = vec![0.0f32; m * n];

        for i in 0..m {
            for j in 0..n {
                let mut sum = 0.0f32;
                for p in 0..k {
                    sum += a_data[i * k + p] * b_data[p * n + j];
                }
                out[i * n + j] = sum;
            }
        }

        self.from_slice_f32(&out, &Shape::new(vec![m, n]))
    }

    fn conv2d(&self, _input: &CpuStorage, _input_shape: &Shape, _weight: &CpuStorage, _weight_shape: &Shape, _bias: Option<&CpuStorage>, _cfg: &Conv2dConfig, _dtype: DType) -> Result<CpuStorage> {
        todo!("CPU conv2d")
    }

    fn group_norm(&self, _input: &CpuStorage, _input_shape: &Shape, _weight: &CpuStorage, _bias: &CpuStorage, _num_groups: usize, _eps: f64, _dtype: DType) -> Result<CpuStorage> {
        todo!("CPU group_norm")
    }

    fn layer_norm(&self, _input: &CpuStorage, _input_shape: &Shape, _weight: &CpuStorage, _bias: &CpuStorage, _eps: f64, _dtype: DType) -> Result<CpuStorage> {
        todo!("CPU layer_norm")
    }

    fn attention(&self, _q: &CpuStorage, _q_shape: &Shape, _k: &CpuStorage, _k_shape: &Shape, _v: &CpuStorage, _v_shape: &Shape, _mask: Option<&CpuStorage>, _cfg: &AttnConfig, _dtype: DType) -> Result<CpuStorage> {
        todo!("CPU attention")
    }

    fn reshape(&self, storage: &CpuStorage, _src_shape: &Shape, _dst_shape: &Shape) -> Result<CpuStorage> {
        Ok(storage.clone())
    }

    fn transpose(&self, _storage: &CpuStorage, _shape: &Shape, _dim0: usize, _dim1: usize, _dtype: DType) -> Result<CpuStorage> {
        todo!("CPU transpose")
    }

    fn cat(&self, _storages: &[&CpuStorage], _shapes: &[&Shape], _dim: usize, _dtype: DType) -> Result<CpuStorage> {
        todo!("CPU cat")
    }

    fn chunk(&self, _storage: &CpuStorage, _shape: &Shape, _chunks: usize, _dim: usize, _dtype: DType) -> Result<Vec<CpuStorage>> {
        todo!("CPU chunk")
    }
}
```

**Step 4: Implement Tensor**

```rust
// crates/bocchi-core/src/tensor.rs
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::backend::Backend;
use crate::{DType, Result, Shape};

static NEXT_ID: AtomicU64 = AtomicU64::new(0);

fn next_tensor_id() -> u64 {
    NEXT_ID.fetch_add(1, Ordering::Relaxed)
}

pub struct Tensor<B: Backend> {
    id: u64,
    storage: Arc<B::Storage>,
    shape: Shape,
    dtype: DType,
    backend: B,
}

impl<B: Backend> Tensor<B> {
    pub fn new(storage: B::Storage, shape: Shape, dtype: DType, backend: B) -> Self {
        Self {
            id: next_tensor_id(),
            storage: Arc::new(storage),
            shape,
            dtype,
            backend,
        }
    }

    pub fn from_vec(data: Vec<f32>, shape: Shape, backend: &B) -> Result<Self> {
        assert_eq!(data.len(), shape.num_elements());
        let storage = backend.from_slice_f32(&data, &shape)?;
        Ok(Self::new(storage, shape, DType::F32, backend.clone()))
    }

    pub fn zeros(shape: Shape, dtype: DType, backend: &B) -> Result<Self> {
        let storage = backend.alloc(&shape, dtype)?;
        Ok(Self::new(storage, shape, dtype, backend.clone()))
    }

    // --- Accessors ---
    pub fn id(&self) -> u64 { self.id }
    pub fn shape(&self) -> &Shape { &self.shape }
    pub fn dtype(&self) -> DType { self.dtype }
    pub fn rank(&self) -> usize { self.shape.rank() }
    pub fn num_elements(&self) -> usize { self.shape.num_elements() }
    pub fn backend(&self) -> &B { &self.backend }
    pub fn storage(&self) -> &B::Storage { &self.storage }

    pub fn to_vec_f32(&self) -> Result<Vec<f32>> {
        self.backend.to_vec_f32(&self.storage, &self.shape, self.dtype)
    }

    // --- Ops ---
    pub fn matmul(&self, other: &Tensor<B>) -> Result<Tensor<B>> {
        let a_dims = self.shape.dims();
        let b_dims = other.shape.dims();
        let m = a_dims[a_dims.len() - 2];
        let n = b_dims[b_dims.len() - 1];
        let out_shape = Shape::new(vec![m, n]);
        let storage = self.backend.matmul(&self.storage, &self.shape, &other.storage, &other.shape, self.dtype)?;
        Ok(Tensor::new(storage, out_shape, self.dtype, self.backend.clone()))
    }

    pub fn mul_scalar(&self, scalar: f64) -> Result<Tensor<B>> {
        let storage = self.backend.mul_scalar(&self.storage, scalar, &self.shape, self.dtype)?;
        Ok(Tensor::new(storage, self.shape.clone(), self.dtype, self.backend.clone()))
    }

    pub fn add_scalar(&self, scalar: f64) -> Result<Tensor<B>> {
        let storage = self.backend.add_scalar(&self.storage, scalar, &self.shape, self.dtype)?;
        Ok(Tensor::new(storage, self.shape.clone(), self.dtype, self.backend.clone()))
    }

    pub fn reshape(&self, shape: Shape) -> Result<Tensor<B>> {
        assert_eq!(self.shape.num_elements(), shape.num_elements());
        let storage = self.backend.reshape(&self.storage, &self.shape, &shape)?;
        Ok(Tensor::new(storage, shape, self.dtype, self.backend.clone()))
    }
}

// --- Operator overloads via references ---
impl<B: Backend> std::ops::Add<&Tensor<B>> for &Tensor<B> {
    type Output = Result<Tensor<B>>;
    fn add(self, rhs: &Tensor<B>) -> Result<Tensor<B>> {
        let storage = self.backend.add(&self.storage, &rhs.storage, &self.shape, self.dtype)?;
        Ok(Tensor::new(storage, self.shape.clone(), self.dtype, self.backend.clone()))
    }
}

impl<B: Backend> std::ops::Sub<&Tensor<B>> for &Tensor<B> {
    type Output = Result<Tensor<B>>;
    fn sub(self, rhs: &Tensor<B>) -> Result<Tensor<B>> {
        let storage = self.backend.sub(&self.storage, &rhs.storage, &self.shape, self.dtype)?;
        Ok(Tensor::new(storage, self.shape.clone(), self.dtype, self.backend.clone()))
    }
}

impl<B: Backend> std::ops::Mul<&Tensor<B>> for &Tensor<B> {
    type Output = Result<Tensor<B>>;
    fn mul(self, rhs: &Tensor<B>) -> Result<Tensor<B>> {
        let storage = self.backend.mul(&self.storage, &rhs.storage, &self.shape, self.dtype)?;
        Ok(Tensor::new(storage, self.shape.clone(), self.dtype, self.backend.clone()))
    }
}

impl<B: Backend> Clone for Tensor<B> {
    fn clone(&self) -> Self {
        Self {
            id: next_tensor_id(),
            storage: self.storage.clone(),
            shape: self.shape.clone(),
            dtype: self.dtype,
            backend: self.backend.clone(),
        }
    }
}
```

**Step 5: Wire up exports in lib.rs**

```rust
// crates/bocchi-core/src/lib.rs
pub mod backend;
pub mod cpu_backend;
pub mod dtype;
pub mod error;
pub mod shape;
pub mod tensor;

pub use backend::{AttnConfig, Backend, ConcurrentBackend, Conv2dConfig, TensorId};
pub use cpu_backend::CpuBackend;
pub use dtype::DType;
pub use error::{BocchiError, Result};
pub use shape::Shape;
pub use tensor::Tensor;
```

**Step 6: Run tests**

Run: `cargo test -p bocchi-core --test tensor_test`
Expected: All 4 tests PASS.

**Step 7: Commit**

```bash
git add crates/bocchi-core/src/
git add crates/bocchi-core/tests/tensor_test.rs
git commit -m "feat(core): add Tensor type and CpuBackend reference implementation"
```

---

### Task 5: nn Module Layer

**Files:**
- Create: `crates/bocchi-core/src/nn/mod.rs`
- Create: `crates/bocchi-core/src/nn/linear.rs`
- Create: `crates/bocchi-core/src/nn/conv.rs`
- Create: `crates/bocchi-core/src/nn/norm.rs`
- Create: `crates/bocchi-core/src/nn/activation.rs`
- Create: `crates/bocchi-core/src/nn/attention.rs`
- Modify: `crates/bocchi-core/src/lib.rs`
- Test: `crates/bocchi-core/tests/nn_test.rs`

**Step 1: Write failing tests**

```rust
// crates/bocchi-core/tests/nn_test.rs
use bocchi_core::{CpuBackend, DType, Shape, Tensor};
use bocchi_core::nn::{Linear, Module};

#[test]
fn test_linear_forward() {
    let backend = CpuBackend;
    // Linear(3, 2) with no bias
    let weight = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], Shape::new(vec![2, 3]), &backend).unwrap();
    let linear = Linear::new(weight, None);

    let input = Tensor::from_vec(vec![1.0, 1.0, 1.0], Shape::new(vec![1, 3]), &backend).unwrap();
    let output = linear.forward(&input).unwrap();

    assert_eq!(output.shape().dims(), &[1, 2]);
    let result = output.to_vec_f32().unwrap();
    assert_eq!(result, vec![6.0, 15.0]);
}

#[test]
fn test_linear_with_bias() {
    let backend = CpuBackend;
    let weight = Tensor::from_vec(vec![1.0, 0.0, 0.0, 1.0], Shape::new(vec![2, 2]), &backend).unwrap();
    let bias = Tensor::from_vec(vec![10.0, 20.0], Shape::new(vec![2]), &backend).unwrap();
    let linear = Linear::new(weight, Some(bias));

    let input = Tensor::from_vec(vec![3.0, 4.0], Shape::new(vec![1, 2]), &backend).unwrap();
    let output = linear.forward(&input).unwrap();

    let result = output.to_vec_f32().unwrap();
    assert_eq!(result, vec![13.0, 24.0]);
}
```

**Step 2: Run tests to verify they fail**

Run: `cargo test -p bocchi-core --test nn_test`
Expected: FAIL.

**Step 3: Implement Module trait and nn modules**

```rust
// crates/bocchi-core/src/nn/mod.rs
pub mod linear;
pub mod conv;
pub mod norm;
pub mod activation;
pub mod attention;

pub use linear::Linear;
pub use conv::Conv2d;
pub use norm::{GroupNorm, LayerNorm};
pub use activation::{SiLU, GELU};
pub use attention::MultiHeadAttention;

use crate::backend::Backend;
use crate::tensor::Tensor;
use crate::Result;

/// Core module trait. All nn layers implement this.
pub trait Module<B: Backend> {
    fn forward(&self, input: &Tensor<B>) -> Result<Tensor<B>>;
}
```

```rust
// crates/bocchi-core/src/nn/linear.rs
use crate::backend::Backend;
use crate::tensor::Tensor;
use crate::Result;
use super::Module;

pub struct Linear<B: Backend> {
    weight: Tensor<B>,   // [out_features, in_features]
    bias: Option<Tensor<B>>,  // [out_features]
}

impl<B: Backend> Linear<B> {
    pub fn new(weight: Tensor<B>, bias: Option<Tensor<B>>) -> Self {
        Self { weight, bias }
    }
}

impl<B: Backend> Module<B> for Linear<B> {
    fn forward(&self, input: &Tensor<B>) -> Result<Tensor<B>> {
        // input: [batch, in_features], weight: [out_features, in_features]
        // output = input @ weight^T + bias
        // For now, transpose weight manually: weight is [out, in], we need [in, out]
        let w_shape = self.weight.shape();
        let out_features = w_shape.dims()[0];
        let in_features = w_shape.dims()[1];

        let wt = self.weight.backend().transpose(
            self.weight.storage(),
            w_shape,
            0, 1,
            self.weight.dtype(),
        )?;
        let wt_shape = crate::Shape::new(vec![in_features, out_features]);
        let wt_tensor = Tensor::new(wt, wt_shape, self.weight.dtype(), self.weight.backend().clone());

        let mut output = input.matmul(&wt_tensor)?;

        if let Some(ref bias) = self.bias {
            output = (&output + bias)?;
        }

        Ok(output)
    }
}
```

```rust
// crates/bocchi-core/src/nn/conv.rs
use crate::backend::{Backend, Conv2dConfig};
use crate::tensor::Tensor;
use crate::{Result, Shape};
use super::Module;

pub struct Conv2d<B: Backend> {
    weight: Tensor<B>,
    bias: Option<Tensor<B>>,
    config: Conv2dConfig,
}

impl<B: Backend> Conv2d<B> {
    pub fn new(weight: Tensor<B>, bias: Option<Tensor<B>>, config: Conv2dConfig) -> Self {
        Self { weight, bias, config }
    }

    pub fn forward_input(&self, input: &Tensor<B>) -> Result<Tensor<B>> {
        let storage = input.backend().conv2d(
            input.storage(), input.shape(),
            self.weight.storage(), self.weight.shape(),
            self.bias.as_ref().map(|b| b.storage()),
            &self.config,
            input.dtype(),
        )?;
        // Output shape calculation delegated to backend
        // Placeholder: caller must know output shape or backend returns it
        let input_dims = input.shape().dims();
        let weight_dims = self.weight.shape().dims();
        let batch = input_dims[0];
        let out_channels = weight_dims[0];
        let h_in = input_dims[2];
        let w_in = input_dims[3];
        let kh = weight_dims[2];
        let kw = weight_dims[3];
        let h_out = (h_in + 2 * self.config.padding[0] - self.config.dilation[0] * (kh - 1) - 1) / self.config.stride[0] + 1;
        let w_out = (w_in + 2 * self.config.padding[1] - self.config.dilation[1] * (kw - 1) - 1) / self.config.stride[1] + 1;
        let out_shape = Shape::new(vec![batch, out_channels, h_out, w_out]);
        Ok(Tensor::new(storage, out_shape, input.dtype(), input.backend().clone()))
    }
}
```

```rust
// crates/bocchi-core/src/nn/norm.rs
use crate::backend::Backend;
use crate::tensor::Tensor;
use crate::Result;

pub struct GroupNorm<B: Backend> {
    weight: Tensor<B>,
    bias: Tensor<B>,
    num_groups: usize,
    eps: f64,
}

impl<B: Backend> GroupNorm<B> {
    pub fn new(weight: Tensor<B>, bias: Tensor<B>, num_groups: usize, eps: f64) -> Self {
        Self { weight, bias, num_groups, eps }
    }

    pub fn forward(&self, input: &Tensor<B>) -> Result<Tensor<B>> {
        let storage = input.backend().group_norm(
            input.storage(), input.shape(),
            self.weight.storage(),
            self.bias.storage(),
            self.num_groups,
            self.eps,
            input.dtype(),
        )?;
        Ok(Tensor::new(storage, input.shape().clone(), input.dtype(), input.backend().clone()))
    }
}

pub struct LayerNorm<B: Backend> {
    weight: Tensor<B>,
    bias: Tensor<B>,
    eps: f64,
}

impl<B: Backend> LayerNorm<B> {
    pub fn new(weight: Tensor<B>, bias: Tensor<B>, eps: f64) -> Self {
        Self { weight, bias, eps }
    }

    pub fn forward(&self, input: &Tensor<B>) -> Result<Tensor<B>> {
        let storage = input.backend().layer_norm(
            input.storage(), input.shape(),
            self.weight.storage(),
            self.bias.storage(),
            self.eps,
            input.dtype(),
        )?;
        Ok(Tensor::new(storage, input.shape().clone(), input.dtype(), input.backend().clone()))
    }
}
```

```rust
// crates/bocchi-core/src/nn/activation.rs
use crate::backend::Backend;
use crate::tensor::Tensor;
use crate::Result;
use super::Module;

pub struct SiLU;
pub struct GELU;

impl<B: Backend> Module<B> for SiLU {
    fn forward(&self, input: &Tensor<B>) -> Result<Tensor<B>> {
        let storage = input.backend().silu(input.storage(), input.shape(), input.dtype())?;
        Ok(Tensor::new(storage, input.shape().clone(), input.dtype(), input.backend().clone()))
    }
}

impl<B: Backend> Module<B> for GELU {
    fn forward(&self, input: &Tensor<B>) -> Result<Tensor<B>> {
        let storage = input.backend().gelu(input.storage(), input.shape(), input.dtype())?;
        Ok(Tensor::new(storage, input.shape().clone(), input.dtype(), input.backend().clone()))
    }
}
```

```rust
// crates/bocchi-core/src/nn/attention.rs
use crate::backend::{AttnConfig, Backend};
use crate::tensor::Tensor;
use crate::Result;

pub struct MultiHeadAttention<B: Backend> {
    q_proj: super::Linear<B>,
    k_proj: super::Linear<B>,
    v_proj: super::Linear<B>,
    out_proj: super::Linear<B>,
    num_heads: usize,
    head_dim: usize,
}

impl<B: Backend> MultiHeadAttention<B> {
    pub fn new(
        q_proj: super::Linear<B>,
        k_proj: super::Linear<B>,
        v_proj: super::Linear<B>,
        out_proj: super::Linear<B>,
        num_heads: usize,
        head_dim: usize,
    ) -> Self {
        Self { q_proj, k_proj, v_proj, out_proj, num_heads, head_dim }
    }

    pub fn forward(&self, x: &Tensor<B>, context: Option<&Tensor<B>>) -> Result<Tensor<B>> {
        use super::Module;
        let q = self.q_proj.forward(x)?;
        let ctx = context.unwrap_or(x);
        let k = self.k_proj.forward(ctx)?;
        let v = self.v_proj.forward(ctx)?;

        let cfg = AttnConfig {
            num_heads: self.num_heads,
            head_dim: self.head_dim,
            causal: false,
            scale: None,
        };

        let storage = x.backend().attention(
            q.storage(), q.shape(),
            k.storage(), k.shape(),
            v.storage(), v.shape(),
            None,
            &cfg,
            x.dtype(),
        )?;
        let attn_out = Tensor::new(storage, q.shape().clone(), x.dtype(), x.backend().clone());
        self.out_proj.forward(&attn_out)
    }
}
```

**Step 4: Implement CPU transpose (needed for Linear)**

Add to CpuBackend's `transpose` method:
```rust
fn transpose(&self, storage: &CpuStorage, shape: &Shape, dim0: usize, dim1: usize, _dtype: DType) -> Result<CpuStorage> {
    let dims = shape.dims();
    let rank = dims.len();
    assert!(dim0 < rank && dim1 < rank);

    // Build transposed shape and strides
    let mut new_dims = dims.to_vec();
    new_dims.swap(dim0, dim1);
    let new_shape = Shape::new(new_dims.clone());

    let src = storage.as_f32_slice();
    let strides = shape.strides();
    let n = shape.num_elements();
    let mut dst = vec![0.0f32; n];
    let dst_strides = new_shape.strides();

    for i in 0..n {
        // Convert flat index to multi-dim index using src strides
        let mut remaining = i;
        let mut src_indices = vec![0usize; rank];
        for d in 0..rank {
            src_indices[d] = remaining / strides[d];
            remaining %= strides[d];
        }
        // Swap dims for dst
        let mut dst_indices = src_indices.clone();
        dst_indices.swap(dim0, dim1);
        let dst_flat: usize = dst_indices.iter().zip(dst_strides.iter()).map(|(i, s)| i * s).sum();
        dst[dst_flat] = src[i];
    }

    self.from_slice_f32(&dst, &new_shape)
}
```

**Step 5: Wire up nn module in lib.rs**

Add to `crates/bocchi-core/src/lib.rs`:
```rust
pub mod nn;
```

**Step 6: Run tests**

Run: `cargo test -p bocchi-core --test nn_test`
Expected: All 2 tests PASS.

**Step 7: Commit**

```bash
git add crates/bocchi-core/src/nn/ crates/bocchi-core/src/lib.rs crates/bocchi-core/src/cpu_backend.rs crates/bocchi-core/tests/nn_test.rs
git commit -m "feat(core): add nn modules — Linear, Conv2d, GroupNorm, LayerNorm, activations, attention"
```

---

### Task 6: Plugin Trait Definitions

**Files:**
- Create: `crates/bocchi-core/src/plugins/mod.rs`
- Create: `crates/bocchi-core/src/plugins/attention.rs`
- Create: `crates/bocchi-core/src/plugins/cache.rs`
- Create: `crates/bocchi-core/src/plugins/graph.rs`
- Create: `crates/bocchi-core/src/plugins/quantization.rs`
- Modify: `crates/bocchi-core/src/lib.rs`

**Step 1: Define all plugin traits**

```rust
// crates/bocchi-core/src/plugins/mod.rs
pub mod attention;
pub mod cache;
pub mod graph;
pub mod quantization;

pub use attention::{AttentionImpl, AttentionRegistry};
pub use cache::{CacheDecision, CacheStrategy};
pub use graph::{ComputeGraph, OptimizationPass, PassRegistry};
pub use quantization::{QuantScheme, QuantizedTensor, Quantizer};

use crate::Backend;

/// Unified registry holding all active plugins.
pub struct PluginRegistry<B: Backend> {
    pub attention: AttentionRegistry<B>,
    pub cache: Box<dyn CacheStrategy<B>>,
    pub graph_passes: PassRegistry<B>,
    pub quantizer: Option<Box<dyn Quantizer<B>>>,
}

impl<B: Backend> PluginRegistry<B> {
    pub fn none() -> Self {
        Self {
            attention: AttentionRegistry::new(),
            cache: Box::new(cache::NoCache),
            graph_passes: PassRegistry::new(),
            quantizer: None,
        }
    }
}
```

```rust
// crates/bocchi-core/src/plugins/attention.rs
use std::collections::HashMap;
use crate::{Backend, DType, Shape};
use crate::Result;

pub trait AttentionImpl<B: Backend>: Send + Sync {
    fn name(&self) -> &str;
    fn supported_dtypes(&self) -> &[DType];

    fn forward(
        &self,
        q: &B::Storage, q_shape: &Shape,
        k: &B::Storage, k_shape: &Shape,
        v: &B::Storage, v_shape: &Shape,
        mask: Option<&B::Storage>,
        scale: f32,
        backend: &B,
    ) -> Result<B::Storage>;
}

pub struct AttentionRegistry<B: Backend> {
    impls: HashMap<String, Box<dyn AttentionImpl<B>>>,
    default: Option<String>,
}

impl<B: Backend> AttentionRegistry<B> {
    pub fn new() -> Self {
        Self { impls: HashMap::new(), default: None }
    }

    pub fn register(&mut self, attn: Box<dyn AttentionImpl<B>>) {
        let name = attn.name().to_string();
        if self.default.is_none() {
            self.default = Some(name.clone());
        }
        self.impls.insert(name, attn);
    }

    pub fn set_default(&mut self, name: &str) {
        self.default = Some(name.to_string());
    }

    pub fn get(&self, name: &str) -> Option<&dyn AttentionImpl<B>> {
        self.impls.get(name).map(|b| b.as_ref())
    }

    pub fn get_default(&self) -> Option<&dyn AttentionImpl<B>> {
        self.default.as_ref().and_then(|n| self.get(n))
    }
}
```

```rust
// crates/bocchi-core/src/plugins/cache.rs
use crate::Backend;
use crate::tensor::Tensor;

pub enum CacheDecision {
    Compute,
    ReuseAll,
    ReusePartial { layers: Vec<usize> },
}

pub trait CacheStrategy<B: Backend>: Send + Sync {
    fn name(&self) -> &str;
    fn should_compute(&mut self, timestep: usize, total_steps: usize) -> CacheDecision;
    fn store(&mut self, key: &str, tensor: Tensor<B>);
    fn load(&self, key: &str) -> Option<&Tensor<B>>;
    fn reset(&mut self);
}

/// No-op cache (default).
pub struct NoCache;

impl<B: Backend> CacheStrategy<B> for NoCache {
    fn name(&self) -> &str { "none" }
    fn should_compute(&mut self, _timestep: usize, _total_steps: usize) -> CacheDecision {
        CacheDecision::Compute
    }
    fn store(&mut self, _key: &str, _tensor: Tensor<B>) {}
    fn load(&self, _key: &str) -> Option<&Tensor<B>> { None }
    fn reset(&mut self) {}
}
```

```rust
// crates/bocchi-core/src/plugins/graph.rs
use crate::Backend;

/// Placeholder for compute graph IR. Will be fleshed out when graph optimization is implemented.
pub struct ComputeGraph<B: Backend> {
    _marker: std::marker::PhantomData<B>,
}

pub trait OptimizationPass<B: Backend>: Send + Sync {
    fn name(&self) -> &str;
    fn apply(&self, graph: &mut ComputeGraph<B>);
}

pub struct PassRegistry<B: Backend> {
    passes: Vec<Box<dyn OptimizationPass<B>>>,
}

impl<B: Backend> PassRegistry<B> {
    pub fn new() -> Self {
        Self { passes: Vec::new() }
    }

    pub fn register(&mut self, pass: Box<dyn OptimizationPass<B>>) {
        self.passes.push(pass);
    }

    pub fn apply_all(&self, graph: &mut ComputeGraph<B>) {
        for pass in &self.passes {
            pass.apply(graph);
        }
    }
}
```

```rust
// crates/bocchi-core/src/plugins/quantization.rs
use crate::{Backend, DType, Shape, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantScheme {
    INT8Symmetric,
    INT8Asymmetric,
    INT4GroupWise { group_size: usize },
    FP8E4M3,
    FP8E5M2,
    FP4,
    NF4,
}

pub struct QuantizedTensor<B: Backend> {
    pub storage: B::Storage,
    pub shape: Shape,
    pub scheme: QuantScheme,
    pub scale: B::Storage,
    pub zero_point: Option<B::Storage>,
}

pub trait Quantizer<B: Backend>: Send + Sync {
    fn name(&self) -> &str;
    fn supported_schemes(&self) -> &[QuantScheme];
    fn quantize(&self, storage: &B::Storage, shape: &Shape, dtype: DType, scheme: QuantScheme, backend: &B) -> Result<QuantizedTensor<B>>;
    fn dequantize(&self, tensor: &QuantizedTensor<B>, backend: &B) -> Result<B::Storage>;
    fn quantized_matmul(&self, a: &QuantizedTensor<B>, b: &QuantizedTensor<B>, backend: &B) -> Result<B::Storage>;
}
```

**Step 2: Export from lib.rs**

Add to `crates/bocchi-core/src/lib.rs`:
```rust
pub mod plugins;
```

**Step 3: Verify it compiles**

Run: `cargo check -p bocchi-core`
Expected: Compiles.

**Step 4: Commit**

```bash
git add crates/bocchi-core/src/plugins/ crates/bocchi-core/src/lib.rs
git commit -m "feat(core): define plugin traits — attention, cache, graph optimization, quantization"
```

---

### Task 7: SafeTensors Loading

**Files:**
- Create: `crates/bocchi-core/src/weights.rs`
- Modify: `crates/bocchi-core/src/lib.rs`
- Test: `crates/bocchi-core/tests/weights_test.rs`

**Step 1: Write failing test**

```rust
// crates/bocchi-core/tests/weights_test.rs
use bocchi_core::{CpuBackend, DType, Shape};
use bocchi_core::weights::SafeTensorsLoader;

#[test]
fn test_load_tensor_names() {
    // Create a minimal safetensors file in memory
    use safetensors::tensor::{Dtype as StDtype, serialize};
    use std::collections::HashMap;

    let data = vec![0u8; 24]; // 6 f32 values
    let mut tensors = HashMap::new();
    tensors.insert("weight".to_string(), safetensors::tensor::TensorView::new(StDtype::F32, &[2, 3], &data).unwrap());

    let bytes = serialize(tensors.iter().map(|(k, v)| (k.as_str(), v)), &None).unwrap();

    let tmp = std::env::temp_dir().join("test_weights.safetensors");
    std::fs::write(&tmp, &bytes).unwrap();

    let loader = SafeTensorsLoader::open(&tmp).unwrap();
    let names = loader.tensor_names();
    assert!(names.contains(&"weight".to_string()));

    let backend = CpuBackend;
    let (storage, shape, dtype) = loader.load_tensor("weight", &backend).unwrap();
    assert_eq!(shape.dims(), &[2, 3]);
    assert_eq!(dtype, DType::F32);

    std::fs::remove_file(&tmp).ok();
}
```

**Step 2: Run test to verify it fails**

Run: `cargo test -p bocchi-core --test weights_test`
Expected: FAIL.

**Step 3: Implement SafeTensorsLoader**

```rust
// crates/bocchi-core/src/weights.rs
use std::collections::HashMap;
use std::path::Path;

use safetensors::SafeTensors;

use crate::{Backend, BocchiError, DType, Result, Shape};

pub struct SafeTensorsLoader {
    data: Vec<u8>,
}

impl SafeTensorsLoader {
    pub fn open(path: &Path) -> Result<Self> {
        let data = std::fs::read(path)?;
        // Validate by parsing header
        let _ = SafeTensors::deserialize(&data)
            .map_err(|e| BocchiError::WeightError(format!("Invalid safetensors: {e}")))?;
        Ok(Self { data })
    }

    pub fn tensor_names(&self) -> Vec<String> {
        let st = SafeTensors::deserialize(&self.data).unwrap();
        st.names().into_iter().map(|s| s.to_string()).collect()
    }

    pub fn load_tensor<B: Backend>(&self, name: &str, backend: &B) -> Result<(B::Storage, Shape, DType)> {
        let st = SafeTensors::deserialize(&self.data)
            .map_err(|e| BocchiError::WeightError(format!("{e}")))?;

        let tensor = st.tensor(name)
            .map_err(|e| BocchiError::WeightError(format!("Tensor '{name}' not found: {e}")))?;

        let shape = Shape::new(tensor.shape().to_vec());
        let dtype = convert_dtype(tensor.dtype())?;
        let raw_data = tensor.data();

        let storage = match dtype {
            DType::F32 => {
                let floats: &[f32] = bytemuck_cast_slice(raw_data);
                backend.from_slice_f32(floats, &shape)?
            }
            DType::F16 => {
                let halfs: &[half::f16] = bytemuck_cast_slice(raw_data);
                backend.from_slice_f16(halfs, &shape)?
            }
            _ => return Err(BocchiError::WeightError(format!("Unsupported dtype {dtype:?} for loading"))),
        };

        Ok((storage, shape, dtype))
    }
}

fn bytemuck_cast_slice<T: Copy>(data: &[u8]) -> &[T] {
    let ptr = data.as_ptr() as *const T;
    let len = data.len() / std::mem::size_of::<T>();
    unsafe { std::slice::from_raw_parts(ptr, len) }
}

fn convert_dtype(st_dtype: safetensors::Dtype) -> Result<DType> {
    match st_dtype {
        safetensors::Dtype::F32 => Ok(DType::F32),
        safetensors::Dtype::F16 => Ok(DType::F16),
        safetensors::Dtype::BF16 => Ok(DType::BF16),
        safetensors::Dtype::I8 => Ok(DType::I8),
        safetensors::Dtype::U8 => Ok(DType::U8),
        other => Err(BocchiError::WeightError(format!("Unsupported safetensors dtype: {other:?}"))),
    }
}

/// Multi-file loader: loads from a directory containing multiple .safetensors shards.
pub struct ShardedSafeTensorsLoader {
    loaders: Vec<SafeTensorsLoader>,
    name_to_shard: HashMap<String, usize>,
}

impl ShardedSafeTensorsLoader {
    pub fn open_dir(dir: &Path) -> Result<Self> {
        let mut loaders = Vec::new();
        let mut name_to_shard = HashMap::new();

        let mut entries: Vec<_> = std::fs::read_dir(dir)?
            .filter_map(|e| e.ok())
            .filter(|e| e.path().extension().is_some_and(|ext| ext == "safetensors"))
            .collect();
        entries.sort_by_key(|e| e.path());

        for entry in entries {
            let loader = SafeTensorsLoader::open(&entry.path())?;
            let shard_idx = loaders.len();
            for name in loader.tensor_names() {
                name_to_shard.insert(name, shard_idx);
            }
            loaders.push(loader);
        }

        Ok(Self { loaders, name_to_shard })
    }

    pub fn tensor_names(&self) -> Vec<String> {
        self.name_to_shard.keys().cloned().collect()
    }

    pub fn load_tensor<B: Backend>(&self, name: &str, backend: &B) -> Result<(B::Storage, Shape, DType)> {
        let shard_idx = self.name_to_shard.get(name)
            .ok_or_else(|| BocchiError::WeightError(format!("Tensor '{name}' not found in any shard")))?;
        self.loaders[*shard_idx].load_tensor(name, backend)
    }
}
```

**Step 4: Export from lib.rs**

Add to `crates/bocchi-core/src/lib.rs`:
```rust
pub mod weights;
```

**Step 5: Run tests**

Run: `cargo test -p bocchi-core --test weights_test`
Expected: PASS.

**Step 6: Commit**

```bash
git add crates/bocchi-core/src/weights.rs crates/bocchi-core/src/lib.rs crates/bocchi-core/tests/weights_test.rs
git commit -m "feat(core): add SafeTensors weight loading with sharded support"
```

---

### Task 8: Distributed & Parallel Trait Definitions

**Files:**
- Create: `crates/bocchi-core/src/distributed.rs`
- Modify: `crates/bocchi-core/src/lib.rs`

**Step 1: Define distributed types and traits**

```rust
// crates/bocchi-core/src/distributed.rs
use crate::{Backend, DType, Result, Shape};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct NodeId(pub usize);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DeviceId {
    pub node: NodeId,
    pub local: usize,
}

#[derive(Debug, Clone, Copy)]
pub enum ReduceOp {
    Sum,
    Mean,
    Max,
    Min,
}

#[derive(Debug, Clone, Copy)]
pub enum SplitAxis {
    ColWise,
    RowWise,
}

#[derive(Debug, Clone)]
pub enum ParallelismStrategy {
    Single,
    Data { replicas: usize },
    Tensor { tp_size: usize, split_axis: SplitAxis },
    Pipeline { pp_size: usize, num_micro_batches: usize },
    Context { cp_size: usize },
    Hybrid { dp: usize, tp: usize, pp: usize, cp: usize },
}

pub trait CommBackend: Send + Sync {
    fn all_reduce(&self, data: &mut [u8], dtype: DType, op: ReduceOp) -> Result<()>;
    fn all_gather(&self, send: &[u8], recv: &mut [u8], dtype: DType) -> Result<()>;
    fn send(&self, data: &[u8], dst: DeviceId) -> Result<()>;
    fn recv(&self, buf: &mut [u8], src: DeviceId) -> Result<()>;
    fn broadcast(&self, data: &mut [u8], root: usize) -> Result<()>;
    fn barrier(&self) -> Result<()>;
    fn rank(&self) -> usize;
    fn world_size(&self) -> usize;
}

pub struct ProcessGroup {
    pub rank: usize,
    pub world_size: usize,
    pub comm: Box<dyn CommBackend>,
}

pub struct ParallelContext {
    pub world: ProcessGroup,
    pub dp_group: Option<ProcessGroup>,
    pub tp_group: Option<ProcessGroup>,
    pub pp_group: Option<ProcessGroup>,
    pub cp_group: Option<ProcessGroup>,
    pub strategy: ParallelismStrategy,
}

impl ParallelContext {
    /// Trivial context for single-device execution.
    pub fn single() -> Self {
        Self {
            world: ProcessGroup {
                rank: 0,
                world_size: 1,
                comm: Box::new(NoopComm),
            },
            dp_group: None,
            tp_group: None,
            pp_group: None,
            cp_group: None,
            strategy: ParallelismStrategy::Single,
        }
    }
}

/// No-op communicator for single-device mode.
struct NoopComm;

impl CommBackend for NoopComm {
    fn all_reduce(&self, _data: &mut [u8], _dtype: DType, _op: ReduceOp) -> Result<()> { Ok(()) }
    fn all_gather(&self, send: &[u8], recv: &mut [u8], _dtype: DType) -> Result<()> {
        recv[..send.len()].copy_from_slice(send);
        Ok(())
    }
    fn send(&self, _data: &[u8], _dst: DeviceId) -> Result<()> { Ok(()) }
    fn recv(&self, _buf: &mut [u8], _src: DeviceId) -> Result<()> { Ok(()) }
    fn broadcast(&self, _data: &mut [u8], _root: usize) -> Result<()> { Ok(()) }
    fn barrier(&self) -> Result<()> { Ok(()) }
    fn rank(&self) -> usize { 0 }
    fn world_size(&self) -> usize { 1 }
}
```

**Step 2: Export from lib.rs**

Add to `crates/bocchi-core/src/lib.rs`:
```rust
pub mod distributed;
```

**Step 3: Verify it compiles**

Run: `cargo check -p bocchi-core`
Expected: Compiles.

**Step 4: Commit**

```bash
git add crates/bocchi-core/src/distributed.rs crates/bocchi-core/src/lib.rs
git commit -m "feat(core): add distributed parallelism types and CommBackend trait"
```

---

## Phase 2: Schedulers (Tasks 9-11)

Goal: Implement scheduler trait and core schedulers, testable without GPU.

---

### Task 9: Scheduler Trait & DDPM

**Files:**
- Create: `crates/bocchi-models/src/schedulers/mod.rs`
- Create: `crates/bocchi-models/src/schedulers/ddpm.rs`
- Modify: `crates/bocchi-models/src/lib.rs`
- Test: `crates/bocchi-models/tests/scheduler_test.rs`

**Step 1: Write failing test**

```rust
// crates/bocchi-models/tests/scheduler_test.rs
use bocchi_core::{CpuBackend, Shape, Tensor};
use bocchi_models::schedulers::{DDPMScheduler, Scheduler, SchedulerConfig};

#[test]
fn test_ddpm_timesteps() {
    let config = SchedulerConfig {
        num_train_timesteps: 1000,
        beta_start: 0.00085,
        beta_end: 0.012,
        ..Default::default()
    };
    let mut scheduler = DDPMScheduler::new(config);
    scheduler.set_timesteps(20);

    let timesteps = scheduler.timesteps();
    assert_eq!(timesteps.len(), 20);
    // First timestep should be near 1000, last near 0
    assert!(timesteps[0] > timesteps[timesteps.len() - 1]);
}

#[test]
fn test_ddpm_add_noise() {
    let backend = CpuBackend;
    let config = SchedulerConfig::default();
    let mut scheduler = DDPMScheduler::new(config);
    scheduler.set_timesteps(20);

    let sample = Tensor::from_vec(vec![1.0f32; 4], Shape::new(vec![1, 1, 2, 2]), &backend).unwrap();
    let noise = Tensor::from_vec(vec![0.5f32; 4], Shape::new(vec![1, 1, 2, 2]), &backend).unwrap();

    let noisy = scheduler.add_noise(&sample, &noise, scheduler.timesteps()[0]);
    assert!(noisy.is_ok());
    let noisy = noisy.unwrap();
    assert_eq!(noisy.shape().dims(), &[1, 1, 2, 2]);
}
```

**Step 2: Run tests to verify failure**

Run: `cargo test -p bocchi-models --test scheduler_test`
Expected: FAIL.

**Step 3: Implement Scheduler trait and DDPMScheduler**

```rust
// crates/bocchi-models/src/schedulers/mod.rs
pub mod ddpm;

pub use ddpm::DDPMScheduler;

use bocchi_core::{Backend, Result};
use bocchi_core::tensor::Tensor;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PredictionType {
    Epsilon,
    VPrediction,
    FlowMatching,
}

impl Default for PredictionType {
    fn default() -> Self { Self::Epsilon }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SchedulerConfig {
    pub num_train_timesteps: usize,
    pub beta_start: f64,
    pub beta_end: f64,
    pub beta_schedule: String,
    pub prediction_type: PredictionType,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            num_train_timesteps: 1000,
            beta_start: 0.00085,
            beta_end: 0.012,
            beta_schedule: "scaled_linear".into(),
            prediction_type: PredictionType::Epsilon,
        }
    }
}

pub struct SchedulerOutput<B: Backend> {
    pub prev_sample: Tensor<B>,
    pub pred_original_sample: Option<Tensor<B>>,
}

pub trait Scheduler<B: Backend>: Send + Sync {
    fn name(&self) -> &str;
    fn set_timesteps(&mut self, num_inference_steps: usize);
    fn timesteps(&self) -> &[f64];
    fn step(&self, model_output: &Tensor<B>, timestep: f64, sample: &Tensor<B>) -> Result<SchedulerOutput<B>>;
    fn add_noise(&self, original: &Tensor<B>, noise: &Tensor<B>, timestep: f64) -> Result<Tensor<B>>;
    fn prediction_type(&self) -> PredictionType;
}
```

```rust
// crates/bocchi-models/src/schedulers/ddpm.rs
use bocchi_core::{Backend, Result};
use bocchi_core::tensor::Tensor;
use super::{PredictionType, Scheduler, SchedulerConfig, SchedulerOutput};

pub struct DDPMScheduler {
    config: SchedulerConfig,
    betas: Vec<f64>,
    alphas: Vec<f64>,
    alphas_cumprod: Vec<f64>,
    timesteps: Vec<f64>,
}

impl DDPMScheduler {
    pub fn new(config: SchedulerConfig) -> Self {
        let betas = compute_betas(&config);
        let alphas: Vec<f64> = betas.iter().map(|b| 1.0 - b).collect();
        let mut alphas_cumprod = Vec::with_capacity(alphas.len());
        let mut prod = 1.0;
        for &a in &alphas {
            prod *= a;
            alphas_cumprod.push(prod);
        }

        Self {
            config,
            betas,
            alphas,
            alphas_cumprod,
            timesteps: Vec::new(),
        }
    }
}

impl<B: Backend> Scheduler<B> for DDPMScheduler {
    fn name(&self) -> &str { "ddpm" }

    fn set_timesteps(&mut self, num_inference_steps: usize) {
        let step_ratio = self.config.num_train_timesteps as f64 / num_inference_steps as f64;
        self.timesteps = (0..num_inference_steps)
            .rev()
            .map(|i| (i as f64 * step_ratio).round())
            .collect();
    }

    fn timesteps(&self) -> &[f64] {
        &self.timesteps
    }

    fn step(&self, model_output: &Tensor<B>, timestep: f64, sample: &Tensor<B>) -> Result<SchedulerOutput<B>> {
        let t = timestep as usize;
        let alpha_prod_t = self.alphas_cumprod[t];
        let alpha_prod_t_prev = if t > 0 { self.alphas_cumprod[t - 1] } else { 1.0 };
        let beta_prod_t = 1.0 - alpha_prod_t;

        // Predict x0
        let sqrt_recip_alpha = 1.0 / alpha_prod_t.sqrt();
        let sqrt_beta = beta_prod_t.sqrt();

        // pred_original = (sample - sqrt(1-alpha_cumprod) * noise) / sqrt(alpha_cumprod)
        let pred_original = (&(sample.mul_scalar(sqrt_recip_alpha)?
            ) + &(model_output.mul_scalar(-sqrt_recip_alpha * sqrt_beta)?))?;

        // Compute coefficients for x_{t-1}
        let beta_t = self.betas[t];
        let sqrt_alpha_t = self.alphas[t].sqrt();
        let coeff_x0 = beta_t * alpha_prod_t_prev.sqrt() / beta_prod_t;
        let coeff_xt = self.alphas[t].sqrt() * (1.0 - alpha_prod_t_prev) / beta_prod_t;

        let prev_sample = (&(pred_original.mul_scalar(coeff_x0)?) + &(sample.mul_scalar(coeff_xt)?))?;

        Ok(SchedulerOutput {
            prev_sample,
            pred_original_sample: Some(pred_original),
        })
    }

    fn add_noise(&self, original: &Tensor<B>, noise: &Tensor<B>, timestep: f64) -> Result<Tensor<B>> {
        let t = timestep as usize;
        let sqrt_alpha = self.alphas_cumprod[t].sqrt();
        let sqrt_one_minus_alpha = (1.0 - self.alphas_cumprod[t]).sqrt();

        let noisy = (&(original.mul_scalar(sqrt_alpha)?) + &(noise.mul_scalar(sqrt_one_minus_alpha)?))?;
        Ok(noisy)
    }

    fn prediction_type(&self) -> PredictionType {
        self.config.prediction_type
    }
}

fn compute_betas(config: &SchedulerConfig) -> Vec<f64> {
    match config.beta_schedule.as_str() {
        "linear" => {
            let step = (config.beta_end - config.beta_start) / (config.num_train_timesteps as f64 - 1.0);
            (0..config.num_train_timesteps).map(|i| config.beta_start + i as f64 * step).collect()
        }
        "scaled_linear" => {
            let start = config.beta_start.sqrt();
            let end = config.beta_end.sqrt();
            let step = (end - start) / (config.num_train_timesteps as f64 - 1.0);
            (0..config.num_train_timesteps).map(|i| {
                let v = start + i as f64 * step;
                v * v
            }).collect()
        }
        _ => panic!("Unknown beta schedule: {}", config.beta_schedule),
    }
}
```

**Step 4: Wire up models lib.rs**

```rust
// crates/bocchi-models/src/lib.rs
pub mod schedulers;
```

**Step 5: Run tests**

Run: `cargo test -p bocchi-models --test scheduler_test`
Expected: All 2 tests PASS.

**Step 6: Commit**

```bash
git add crates/bocchi-models/src/
git add crates/bocchi-models/tests/
git commit -m "feat(models): add Scheduler trait and DDPM scheduler"
```

---

### Task 10: DDIM & Euler Schedulers

**Files:**
- Create: `crates/bocchi-models/src/schedulers/ddim.rs`
- Create: `crates/bocchi-models/src/schedulers/euler.rs`
- Modify: `crates/bocchi-models/src/schedulers/mod.rs`
- Test: `crates/bocchi-models/tests/scheduler_ddim_euler_test.rs`

Follow same TDD pattern as Task 9. Implement DDIMScheduler and EulerDiscreteScheduler with tests for timestep generation, step computation, and add_noise. Refer to HuggingFace diffusers Python source for reference values.

**Step 1: Write failing tests** — timestep values, one full step, numerical correctness.

**Step 2: Run to verify failure.**

**Step 3: Implement DDIMScheduler** — eta parameter for stochastic DDIM. Implement EulerDiscreteScheduler — sigma-based, Karras sigma support.

**Step 4: Run tests, verify pass.**

**Step 5: Commit.**

---

### Task 11: DPM-Solver++ & Flow Matching Schedulers

**Files:**
- Create: `crates/bocchi-models/src/schedulers/dpm_solver.rs`
- Create: `crates/bocchi-models/src/schedulers/flow_match.rs`
- Modify: `crates/bocchi-models/src/schedulers/mod.rs`
- Test: `crates/bocchi-models/tests/scheduler_dpm_flow_test.rs`

Follow same TDD pattern. DPM-Solver++ is the most complex scheduler (multi-step, order 1/2/3). FlowMatchEulerScheduler is needed for DiT models (SD3/Flux).

---

## Phase 3: CUDA Backend (Tasks 12-14)

Goal: Implement CUDA backend with cudarc, cuBLAS, cuDNN.

---

### Task 12: CUDA Backend — Memory & Data Transfer

**Files:**
- Create: `crates/bocchi-backend-cuda/src/backend.rs`
- Create: `crates/bocchi-backend-cuda/src/storage.rs`
- Modify: `crates/bocchi-backend-cuda/src/lib.rs`

Implement `CudaBackend` struct wrapping `cudarc::driver::CudaDevice`. Implement `alloc`, `copy`, `cast`, `from_slice_f32`, `from_slice_f16`, `to_vec_f32`. Use `cudarc::driver::DeviceSlice` as `Storage`.

**Step 1: Implement CudaStorage and basic memory ops.**

**Step 2: Verify with a roundtrip test (host→device→host).**

**Step 3: Commit.**

---

### Task 13: CUDA Backend — cuBLAS Ops

**Files:**
- Modify: `crates/bocchi-backend-cuda/src/backend.rs`

Implement `matmul` via cuBLAS `gemm`. Implement element-wise ops via custom CUDA kernels (PTX) or cuDNN.

**Step 1: Implement matmul with cuBLAS.**

**Step 2: Test against CPU backend reference values.**

**Step 3: Implement unary/binary element-wise ops.**

**Step 4: Test, commit.**

---

### Task 14: CUDA Backend — Conv2d, Norms, Attention

**Files:**
- Modify: `crates/bocchi-backend-cuda/src/backend.rs`

Implement `conv2d` via cuDNN. Implement `group_norm`, `layer_norm`. Implement `attention` (naive first, Flash Attention later via plugin).

**Step 1: Implement conv2d with cuDNN.**

**Step 2: Implement group_norm and layer_norm.**

**Step 3: Implement naive attention.**

**Step 4: Test all against CPU reference, commit.**

---

## Phase 4: SD1.5 Model (Tasks 15-18)

Goal: Implement CLIP text encoder, VAE decoder, UNet, and txt2img pipeline for SD1.5.

---

### Task 15: CLIP Text Encoder

**Files:**
- Create: `crates/bocchi-models/src/clip/mod.rs`
- Create: `crates/bocchi-models/src/clip/tokenizer.rs`
- Create: `crates/bocchi-models/src/clip/model.rs`

Implement CLIP text model: embeddings → transformer blocks → layer norm. Load weights from SafeTensors. Use `tokenizers` crate for BPE tokenization or implement minimal CLIP tokenizer.

---

### Task 16: VAE Decoder

**Files:**
- Create: `crates/bocchi-models/src/vae/mod.rs`
- Create: `crates/bocchi-models/src/vae/decoder.rs`

Implement VAE decoder: latent → mid block → up blocks → conv_out. ResNet blocks + attention + upsample.

---

### Task 17: UNet (SD1.5)

**Files:**
- Create: `crates/bocchi-models/src/unet/mod.rs`
- Create: `crates/bocchi-models/src/unet/blocks.rs`
- Create: `crates/bocchi-models/src/unet/model.rs`

Implement SD1.5 UNet: time embedding, down blocks, mid block, up blocks, skip connections. CrossAttention for text conditioning.

---

### Task 18: txt2img Pipeline

**Files:**
- Create: `crates/bocchi-models/src/pipeline/mod.rs`
- Create: `crates/bocchi-models/src/pipeline/txt2img.rs`

Implement end-to-end txt2img: encode text → loop (denoise) → decode latent → save image. Classifier-free guidance (CFG). Integrate scheduler + model + VAE.

Test: Generate an image from SD1.5 weights and visually verify.

---

## Phase 5: CLI & Server (Tasks 19-20)

---

### Task 19: CLI Tool

**Files:**
- Modify: `crates/bocchi-cli/src/main.rs`

Implement `generate` and `serve` subcommands using clap. Wire up pipeline, model loading, image saving.

---

### Task 20: HTTP Server

**Files:**
- Modify: `crates/bocchi-server/src/main.rs`
- Create: `crates/bocchi-server/src/routes.rs`
- Create: `crates/bocchi-server/src/types.rs`

Implement OpenAI-compatible `/v1/images/generations` and `/v1/images/edits`. Request queuing, concurrent inference sessions. `/bocchi/status` endpoint.

---

## Phase 6: Guidance & RL Inference Service (Tasks 21-25)

Goal: CFG guidance system, RL inference primitives, adapter management.

---

### Task 21: Guidance System (CFG)

**Files:**
- Create: `crates/bocchi-models/src/guidance.rs`
- Modify: `crates/bocchi-models/src/pipeline/txt2img.rs`
- Test: `crates/bocchi-models/tests/guidance_test.rs`

**Step 1: Write failing tests**

```rust
// Test that GuidanceConfig::ClassifierFree combines uncond+cond correctly
// Test that GuidanceConfig::None passes cond prediction through unchanged
// Test that GuidanceConfig::Rescaled applies rescale factor
```

**Step 2: Implement GuidanceConfig enum and apply logic**

```rust
pub enum GuidanceConfig {
    ClassifierFree { scale: f32 },
    Dynamic { scale_fn: Box<dyn Fn(f64) -> f32 + Send + Sync> },
    Rescaled { scale: f32, rescale_factor: f32 },
    PerpNeg { scale: f32, neg_scale: f32 },
    None,
}

impl GuidanceConfig {
    pub fn apply<B: Backend>(
        &self, pred_cond: &Tensor<B>, pred_uncond: Option<&Tensor<B>>, timestep: f64,
    ) -> Result<Tensor<B>>;
}
```

**Step 3: Add `predict_noise_batched` to DiffusionModel** — concat uncond+cond into one batch for single forward pass.

**Step 4: Integrate into Pipeline denoise loop** — replace raw `cfg_scale: f32` with `GuidanceConfig`.

**Step 5: Run tests, commit.**

---

### Task 22: RL Inference — Core Types & Step Primitives

**Files:**
- Create: `crates/bocchi-core/src/rl/mod.rs`
- Create: `crates/bocchi-core/src/rl/types.rs`
- Create: `crates/bocchi-core/src/rl/service.rs`
- Modify: `crates/bocchi-core/src/lib.rs`
- Test: `crates/bocchi-core/tests/rl_types_test.rs`

**Step 1: Define RL types**

```rust
// SamplingMode, StepConfig, StepOutput, TrajectoryConfig,
// NoiseStrategy, StepModeSchedule, Trajectory, TrajectoryStep,
// DenoiseOutput, AdapterId, AdapterConfig, AdapterType, AdapterInfo
```

**Step 2: Define RLInferenceService trait**

```rust
pub trait RLInferenceService<B: Backend>: Send + Sync {
    fn predict_noise(&self, ...) -> Result<Tensor<B>>;
    fn predict_velocity(&self, ...) -> Result<Tensor<B>>;
    fn encode_text(&self, prompt: &str) -> Result<Tensor<B>>;
    fn denoising_step(&self, ..., step_config: &StepConfig, ...) -> Result<StepOutput<B>>;
    fn sample_trajectories(&self, ..., config: &TrajectoryConfig, ...) -> Result<Vec<Trajectory<B>>>;
    fn resume_denoising(&self, ...) -> Result<Vec<Trajectory<B>>>;
    fn denoise_to_x0(&self, ..., decode: bool) -> Result<DenoiseOutput<B>>;
    fn recompute_log_probs(&self, ...) -> Result<Vec<f64>>;
    fn load_adapter(&mut self, ...) -> Result<AdapterId>;
    fn unload_adapter(&mut self, id: AdapterId) -> Result<()>;
    fn set_adapter_scale(&mut self, id: AdapterId, scale: f32) -> Result<()>;
    fn list_adapters(&self) -> Vec<(AdapterId, AdapterInfo)>;
}
```

**Step 3: Verify trait compiles, commit.**

---

### Task 23: RL Inference — Log Prob Computation

**Files:**
- Create: `crates/bocchi-models/src/rl_impl/mod.rs`
- Create: `crates/bocchi-models/src/rl_impl/log_prob.rs`
- Test: `crates/bocchi-models/tests/rl_log_prob_test.rs`

**Step 1: Write failing tests** — verify log prob computation against known values for DDIM and Flow Matching schedulers.

**Step 2: Implement log prob computation**

For diffusion (DDIM): given noise prediction ε_θ, compute transition distribution mean μ, then `log N(x_{t-1} | μ, σ²I)`.

For flow matching (SDE): given velocity v_θ, compute transition mean from SDE discretization, then Gaussian log prob.

**Step 3: Implement `denoising_step_with_log_prob`** — wraps scheduler step + log prob.

**Step 4: Run tests, commit.**

---

### Task 24: RL Inference — Trajectory Sampling

**Files:**
- Create: `crates/bocchi-models/src/rl_impl/trajectory.rs`
- Test: `crates/bocchi-models/tests/rl_trajectory_test.rs`

**Step 1: Write failing tests**

```rust
// Test sample_trajectories with NoiseStrategy::Independent — N independent trajectories
// Test sample_trajectories with NoiseStrategy::Shared — all share same noise
// Test sample_trajectories with NoiseStrategy::Perturbed — perturbed initial noise
// Test StepModeSchedule::PerRange — mixed ODE/SDE within trajectory
// Test resume_denoising — fork from latent into N branches
// Test denoise_to_x0 — full ODE from intermediate to x_0
// Test decode flag — final_image is Some when decode=true
```

**Step 2: Implement trajectory sampling functions**

- `sample_trajectories`: loop over denoising steps, apply StepModeSchedule, record TrajectoryStep if configured.
- NoiseStrategy::Shared: generate one noise tensor, clone for all trajectories.
- NoiseStrategy::Perturbed: `ε_i = √(1-σ²)ε* + σδ_i` (NeighborGRPO).
- StepModeSchedule::PerRange: switch SamplingMode per timestep range (MixGRPO).
- `resume_denoising`: start from given latent, optionally apply branch_correlation noise (BranchGRPO formula: `ξ_b = (ξ_0 + s·δξ_b) / √(1+s²)`).
- `denoise_to_x0`: run full ODE from current timestep to t=0, optionally VAE decode.

**Step 3: Implement `recompute_log_probs`** — replay trajectory with current weights, compute fresh log probs.

**Step 4: Run tests, commit.**

---

### Task 25: Adapter Management

**Files:**
- Create: `crates/bocchi-core/src/adapter.rs`
- Create: `crates/bocchi-models/src/adapter_impl.rs`
- Modify: `crates/bocchi-core/src/lib.rs`
- Test: `crates/bocchi-models/tests/adapter_test.rs`

**Step 1: Write failing tests**

```rust
// Test load_adapter returns valid AdapterId
// Test set_adapter_scale changes effective scale
// Test unload_adapter removes adapter
// Test list_adapters returns all loaded adapters
// Test multiple adapters can coexist
```

**Step 2: Implement adapter system**

Adapter loading: parse SafeTensors, identify weight name mapping, merge into model weights with scale factor. Support LoRA (low-rank A*B decomposition), LoHA, LoKr, OFT, BOFT via AdapterType dispatch.

Core mechanism: `W_effective = W_base + scale * adapter_delta(W)`, computed lazily or fused.

**Step 3: Integrate with RLInferenceService** — adapter load/unload modifies model weights.

**Step 4: Run tests, commit.**

---

## Phase 7: SDXL & Beyond (Tasks 26+)

Future tasks (not detailed here, plan separately when Phase 5 is complete):

- Task 26: SDXL dual CLIP + UNet extensions
- Task 27: DiT architecture (MMDiT for SD3, FluxDiT)
- Task 28: img2img, inpaint, outpaint, edit pipelines
- Task 29: Attention plugins (FA / SageAttention) — 接口已在 Phase 1 Plugin trait 中预留，未来实现
- Task 30: Cache plugins (DeepCache / TeaCache) — 接口已在 Phase 1 Plugin trait 中预留，未来实现
- Task 31: Quantization (INT8/INT4) — 接口已在 Phase 1 Plugin trait 中预留，未来实现
- Task 32: Distributed inference (NCCL + TP/PP)
- Task 33: Graph recording & optimization passes
- Task 34: RL server endpoints (`/bocchi/rl/*`)
