use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use crate::backend::Backend;
use crate::{BocchiError, DType, Result, Shape};

/// Global monotonic counter for tensor IDs.
static NEXT_TENSOR_ID: AtomicU64 = AtomicU64::new(0);

fn next_id() -> u64 {
    NEXT_TENSOR_ID.fetch_add(1, Ordering::Relaxed)
}

/// Diagnostic statistics for a tensor.
#[derive(Debug, Clone)]
pub struct TensorStats {
    pub shape: Vec<usize>,
    pub mean: f32,
    pub std: f32,
    pub min: f32,
    pub max: f32,
    pub first_values: Vec<f32>,
}

impl std::fmt::Display for TensorStats {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "shape={:?} mean={:.6} std={:.6} min={:.6} max={:.6} first5={:?}",
            self.shape, self.mean, self.std, self.min, self.max, self.first_values)
    }
}

/// An n-dimensional tensor backed by a generic `Backend`.
pub struct Tensor<B: Backend> {
    id: u64,
    storage: Arc<B::Storage>,
    shape: Shape,
    dtype: DType,
    backend: B,
}

impl<B: Backend> Clone for Tensor<B> {
    fn clone(&self) -> Self {
        Self {
            id: next_id(),
            storage: Arc::clone(&self.storage),
            shape: self.shape.clone(),
            dtype: self.dtype,
            backend: self.backend.clone(),
        }
    }
}

impl<B: Backend> std::fmt::Debug for Tensor<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Tensor")
            .field("id", &self.id)
            .field("shape", &self.shape)
            .field("dtype", &self.dtype)
            .finish()
    }
}

impl<B: Backend> Tensor<B> {
    // -----------------------------------------------------------------------
    // Construction
    // -----------------------------------------------------------------------

    /// Create a tensor from an `f32` vec.
    /// The number of elements must match `shape.num_elements()`.
    pub fn from_vec(data: Vec<f32>, shape: Shape, backend: &B) -> Result<Self> {
        if data.len() != shape.num_elements() {
            return Err(BocchiError::InvalidShape(format!(
                "data length {} does not match shape {} ({})",
                data.len(),
                shape,
                shape.num_elements(),
            )));
        }
        let storage = backend.from_slice_f32(&data, &shape)?;
        Ok(Self {
            id: next_id(),
            storage: Arc::new(storage),
            shape,
            dtype: DType::F32,
            backend: backend.clone(),
        })
    }

    /// Create a tensor from raw backend storage.
    ///
    /// This is intended for use by nn modules and other internal code that
    /// operates at the backend level.
    pub fn from_storage(storage: B::Storage, shape: Shape, dtype: DType, backend: &B) -> Self {
        Self {
            id: next_id(),
            storage: Arc::new(storage),
            shape,
            dtype,
            backend: backend.clone(),
        }
    }

    /// Create a tensor filled with zeros.
    pub fn zeros(shape: Shape, dtype: DType, backend: &B) -> Result<Self> {
        let storage = backend.alloc(&shape, dtype)?;
        Ok(Self {
            id: next_id(),
            storage: Arc::new(storage),
            shape,
            dtype,
            backend: backend.clone(),
        })
    }

    /// Create a tensor filled with standard normal random values (mean=0, std=1).
    ///
    /// If `seed` is `Some`, a deterministic RNG is used for reproducibility.
    /// The data is generated as f32 on the host and uploaded to the backend.
    pub fn randn(shape: Shape, dtype: DType, backend: &B, seed: Option<u64>) -> Result<Self> {
        let n = shape.num_elements();
        let mut rng = match seed {
            Some(s) => StdRng::seed_from_u64(s),
            None => StdRng::from_os_rng(),
        };
        // Box-Muller transform: generate pairs of standard normal samples
        // from uniform [0,1) samples.
        let mut data = Vec::with_capacity(n);
        while data.len() < n {
            let u1: f64 = rng.random_range(f64::EPSILON..1.0);
            let u2: f64 = rng.random_range(0.0..std::f64::consts::TAU);
            let r = (-2.0 * u1.ln()).sqrt();
            data.push((r * u2.cos()) as f32);
            if data.len() < n {
                data.push((r * u2.sin()) as f32);
            }
        }
        let storage = backend.from_slice_f32(&data, &shape)?;
        // If the target dtype is not f32, cast
        let (final_storage, final_dtype) = if dtype != DType::F32 {
            let cast_storage = backend.cast(&storage, DType::F32, dtype)?;
            (cast_storage, dtype)
        } else {
            (storage, DType::F32)
        };
        Ok(Self {
            id: next_id(),
            storage: Arc::new(final_storage),
            shape,
            dtype: final_dtype,
            backend: backend.clone(),
        })
    }

    // -----------------------------------------------------------------------
    // Accessors
    // -----------------------------------------------------------------------

    /// Unique identifier for this tensor instance.
    pub fn id(&self) -> u64 {
        self.id
    }

    /// The shape of this tensor.
    pub fn shape(&self) -> &Shape {
        &self.shape
    }

    /// The data type of this tensor.
    pub fn dtype(&self) -> DType {
        self.dtype
    }

    /// Number of dimensions (rank).
    pub fn rank(&self) -> usize {
        self.shape.rank()
    }

    /// Total number of elements.
    pub fn num_elements(&self) -> usize {
        self.shape.num_elements()
    }

    /// Reference to the underlying backend.
    pub fn backend(&self) -> &B {
        &self.backend
    }

    /// Reference to the underlying storage.
    pub fn storage(&self) -> &B::Storage {
        &self.storage
    }

    // -----------------------------------------------------------------------
    // Data extraction
    // -----------------------------------------------------------------------

    /// Copy tensor data back to host as `Vec<f32>`.
    pub fn to_vec_f32(&self) -> Result<Vec<f32>> {
        self.backend
            .to_vec_f32(&self.storage, &self.shape, self.dtype)
    }

    /// Cast this tensor to a different dtype.
    pub fn to_dtype(&self, dtype: DType) -> Result<Self> {
        if self.dtype == dtype {
            return Ok(self.clone());
        }
        let storage = self.backend.cast(&self.storage, self.dtype, dtype)?;
        Ok(self.wrap(storage, self.shape.clone(), dtype))
    }

    // -----------------------------------------------------------------------
    // Unary ops
    // -----------------------------------------------------------------------

    /// Element-wise negation.
    pub fn neg(&self) -> Result<Self> {
        let storage = self.backend.neg(&self.storage, &self.shape, self.dtype)?;
        Ok(self.wrap(storage, self.shape.clone(), self.dtype))
    }

    /// Element-wise absolute value.
    pub fn abs(&self) -> Result<Self> {
        let storage = self.backend.abs(&self.storage, &self.shape, self.dtype)?;
        Ok(self.wrap(storage, self.shape.clone(), self.dtype))
    }

    /// Element-wise square root.
    pub fn sqrt(&self) -> Result<Self> {
        let storage = self.backend.sqrt(&self.storage, &self.shape, self.dtype)?;
        Ok(self.wrap(storage, self.shape.clone(), self.dtype))
    }

    /// Element-wise GELU activation.
    pub fn gelu(&self) -> Result<Self> {
        let storage = self.backend.gelu(&self.storage, &self.shape, self.dtype)?;
        Ok(self.wrap(storage, self.shape.clone(), self.dtype))
    }

    /// Element-wise SiLU activation.
    pub fn silu(&self) -> Result<Self> {
        let storage = self.backend.silu(&self.storage, &self.shape, self.dtype)?;
        Ok(self.wrap(storage, self.shape.clone(), self.dtype))
    }

    /// Element-wise sigmoid activation.
    pub fn sigmoid(&self) -> Result<Self> {
        let storage = self
            .backend
            .sigmoid(&self.storage, &self.shape, self.dtype)?;
        Ok(self.wrap(storage, self.shape.clone(), self.dtype))
    }

    // -----------------------------------------------------------------------
    // Scalar ops
    // -----------------------------------------------------------------------

    /// Add a scalar to every element.
    pub fn add_scalar(&self, scalar: f64) -> Result<Self> {
        let storage =
            self.backend
                .add_scalar(&self.storage, scalar, &self.shape, self.dtype)?;
        Ok(self.wrap(storage, self.shape.clone(), self.dtype))
    }

    /// Multiply every element by a scalar.
    pub fn mul_scalar(&self, scalar: f64) -> Result<Self> {
        let storage =
            self.backend
                .mul_scalar(&self.storage, scalar, &self.shape, self.dtype)?;
        Ok(self.wrap(storage, self.shape.clone(), self.dtype))
    }

    /// Softmax along the given dimension.
    ///
    /// For an N-D tensor with shape `[..., K]`, softmax is applied independently
    /// to each slice along dimension `dim`.
    pub fn softmax(&self, dim: isize) -> Result<Self> {
        let ndim = self.shape.dims().len() as isize;
        let axis = if dim < 0 { (ndim + dim) as usize } else { dim as usize };
        if axis >= self.shape.dims().len() {
            return Err(BocchiError::InvalidShape(format!(
                "softmax: dim {} out of range for {}-D tensor",
                dim,
                self.shape.dims().len()
            )));
        }

        let dims = self.shape.dims();
        let axis_size = dims[axis];
        let outer: usize = dims[..axis].iter().product();
        let inner: usize = dims[axis + 1..].iter().product();
        let total = self.shape.num_elements();

        tracing::warn!(
            "Tensor::softmax CPU fallback (shape={:?}, dim={axis}). \
             Hot-path attention should use backend attention() op instead.",
            self.shape.dims()
        );

        let data = self.to_vec_f32()?;
        let mut out = vec![0.0f32; total];

        for o in 0..outer {
            for i in 0..inner {
                let mut max_val = f32::NEG_INFINITY;
                for k in 0..axis_size {
                    let idx = (o * axis_size + k) * inner + i;
                    if data[idx] > max_val {
                        max_val = data[idx];
                    }
                }
                let mut sum = 0.0f32;
                for k in 0..axis_size {
                    let idx = (o * axis_size + k) * inner + i;
                    let e = (data[idx] - max_val).exp();
                    out[idx] = e;
                    sum += e;
                }
                for k in 0..axis_size {
                    let idx = (o * axis_size + k) * inner + i;
                    out[idx] /= sum;
                }
            }
        }

        Tensor::from_vec(out, self.shape.clone(), &self.backend)
    }

    // -----------------------------------------------------------------------
    // Diagnostic utilities
    // -----------------------------------------------------------------------

    /// Compute basic statistics (mean, std, min, max) and first N values.
    ///
    /// This downloads tensor data to CPU for analysis. Use for debugging only.
    pub fn stats(&self) -> Result<TensorStats> {
        let data = self.to_vec_f32()?;
        let n = data.len();
        if n == 0 {
            return Ok(TensorStats {
                shape: self.shape.dims().to_vec(),
                mean: 0.0,
                std: 0.0,
                min: 0.0,
                max: 0.0,
                first_values: vec![],
            });
        }
        let sum: f64 = data.iter().map(|&x| x as f64).sum();
        let mean = sum / n as f64;
        let var: f64 = data.iter().map(|&x| {
            let d = x as f64 - mean;
            d * d
        }).sum::<f64>() / n as f64;
        let std = var.sqrt();
        let min = data.iter().cloned().fold(f32::INFINITY, f32::min);
        let max = data.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let first_values: Vec<f32> = data.iter().take(5).cloned().collect();
        Ok(TensorStats {
            shape: self.shape.dims().to_vec(),
            mean: mean as f32,
            std: std as f32,
            min,
            max,
            first_values,
        })
    }

    /// Print a one-line diagnostic summary of this tensor.
    pub fn debug_print(&self, label: &str) -> Result<()> {
        let s = self.stats()?;
        eprintln!("[DEBUG] {label}: shape={:?}, mean={:.6}, std={:.6}, min={:.6}, max={:.6}, first5={:?}",
            s.shape, s.mean, s.std, s.min, s.max, s.first_values);
        Ok(())
    }

    /// Compare this tensor with another, printing diff statistics.
    ///
    /// Returns (max_abs_diff, mean_abs_diff, relative_error).
    pub fn compare_with(&self, other: &Self, label: &str) -> Result<(f32, f32, f32)> {
        let a = self.to_vec_f32()?;
        let b = other.to_vec_f32()?;
        if a.len() != b.len() {
            eprintln!("[COMPARE] {label}: SIZE MISMATCH! self={} vs other={}", a.len(), b.len());
            return Err(BocchiError::InvalidShape(format!(
                "compare_with: element count mismatch {} vs {}", a.len(), b.len()
            )));
        }
        let mut max_diff: f32 = 0.0;
        let mut sum_diff: f64 = 0.0;
        let mut sum_rel: f64 = 0.0;
        let mut max_idx = 0usize;
        for i in 0..a.len() {
            let diff = (a[i] - b[i]).abs();
            sum_diff += diff as f64;
            sum_rel += (diff / (a[i].abs() + 1e-8)) as f64;
            if diff > max_diff {
                max_diff = diff;
                max_idx = i;
            }
        }
        let mean_diff = (sum_diff / a.len() as f64) as f32;
        let mean_rel = (sum_rel / a.len() as f64) as f32;
        let status = if max_diff < 0.01 {
            "MATCH"
        } else if max_diff < 0.1 {
            "CLOSE"
        } else {
            "DIVERGED"
        };
        eprintln!("[COMPARE] {label}: {status} | max_diff={:.6} (at idx {}, self={:.6} vs ref={:.6}) | mean_diff={:.6} | rel_err={:.6}",
            max_diff, max_idx, a[max_idx], b[max_idx], mean_diff, mean_rel);
        Ok((max_diff, mean_diff, mean_rel))
    }

    /// Load tensor from a raw f32 binary file (little-endian).
    pub fn from_raw_f32_file(path: &str, shape: Shape, backend: &B) -> Result<Self> {
        let bytes = std::fs::read(path).map_err(|e| {
            BocchiError::WeightError(format!("Failed to read {}: {}", path, e))
        })?;
        let expected_bytes = shape.num_elements() * 4;
        if bytes.len() != expected_bytes {
            return Err(BocchiError::InvalidShape(format!(
                "File {} has {} bytes, expected {} for shape {:?}",
                path, bytes.len(), expected_bytes, shape.dims()
            )));
        }
        let data: Vec<f32> = bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        Self::from_vec(data, shape, backend)
    }

    /// Save tensor to a raw f32 binary file (little-endian).
    pub fn save_raw_f32_file(&self, path: &str) -> Result<()> {
        let data = self.to_vec_f32()?;
        let bytes: Vec<u8> = data.iter().flat_map(|f| f.to_le_bytes()).collect();
        std::fs::write(path, &bytes).map_err(|e| {
            BocchiError::WeightError(format!("Failed to write {}: {}", path, e))
        })?;
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Matrix ops
    // -----------------------------------------------------------------------

    /// Matrix multiply: `self @ other`.
    pub fn matmul(&self, other: &Self) -> Result<Self> {
        let a_dims = self.shape.dims();
        let b_dims = other.shape.dims();

        if a_dims.len() < 2 || b_dims.len() < 2 {
            return Err(BocchiError::InvalidShape(
                "matmul requires at least 2-D tensors".to_string(),
            ));
        }

        let m = a_dims[a_dims.len() - 2];
        let n = b_dims[b_dims.len() - 1];

        let storage = self.backend.matmul(
            &self.storage,
            &self.shape,
            &other.storage,
            &other.shape,
            self.dtype,
        )?;

        // Preserve batch dimensions from input A
        let mut out_dims = a_dims[..a_dims.len() - 2].to_vec();
        out_dims.push(m);
        out_dims.push(n);
        let out_shape = Shape::new(out_dims);
        Ok(self.wrap(storage, out_shape, self.dtype))
    }

    // -----------------------------------------------------------------------
    // Shape ops
    // -----------------------------------------------------------------------

    /// Return a new tensor with a different shape but the same data.
    pub fn reshape(&self, new_shape: Shape) -> Result<Self> {
        if new_shape.num_elements() != self.shape.num_elements() {
            return Err(BocchiError::InvalidShape(format!(
                "cannot reshape {} into {} (element count mismatch: {} vs {})",
                self.shape,
                new_shape,
                self.shape.num_elements(),
                new_shape.num_elements(),
            )));
        }
        let storage = self.backend.reshape(&self.storage, &self.shape, &new_shape)?;
        Ok(self.wrap(storage, new_shape, self.dtype))
    }

    /// Transpose two dimensions.
    pub fn transpose(&self, dim0: usize, dim1: usize) -> Result<Self> {
        let mut new_dims = self.shape.dims().to_vec();
        new_dims.swap(dim0, dim1);
        let new_shape = Shape::new(new_dims);
        let storage =
            self.backend
                .transpose(&self.storage, &self.shape, dim0, dim1, self.dtype)?;
        Ok(self.wrap(storage, new_shape, self.dtype))
    }

    // -----------------------------------------------------------------------
    // Broadcasting ops
    // -----------------------------------------------------------------------

    /// Add `other` to `self` with NumPy-style broadcasting.
    ///
    /// Currently supports the common case of adding a 1-D tensor of shape
    /// `[N]` to a 2-D tensor of shape `[M, N]`, which broadcasts the 1-D
    /// tensor across the first dimension.
    pub fn broadcast_add(&self, other: &Self) -> Result<Self> {
        if self.dtype != other.dtype {
            return Err(BocchiError::DTypeMismatch {
                expected: self.dtype,
                got: other.dtype,
            });
        }

        // If shapes already match, fall through to normal add.
        if self.shape == other.shape {
            return (self as &Tensor<B>) + (other as &Tensor<B>);
        }

        // Check broadcast compatibility.
        if !self.shape.broadcast_compatible(&other.shape) {
            return Err(BocchiError::ShapeMismatch {
                expected: self.shape.clone(),
                got: other.shape.clone(),
            });
        }

        // Handle [..., N] + [N] by broadcasting the 1-D bias across all
        // leading dimensions.
        let self_dims = self.shape.dims();
        let other_dims = other.shape.dims();

        if other_dims.len() == 1 && *self_dims.last().unwrap() == other_dims[0] {
            let n = other_dims[0];
            let total = self.shape.num_elements();
            let a_data = self.to_vec_f32()?;
            let b_data = other.to_vec_f32()?;
            let mut out = vec![0.0f32; total];
            for i in 0..total {
                out[i] = a_data[i] + b_data[i % n];
            }
            let result = Tensor::from_vec(out, self.shape.clone(), &self.backend)?;
            // Preserve input dtype (from_vec always creates f32)
            result.to_dtype(self.dtype)
        } else {
            Err(BocchiError::InvalidShape(format!(
                "broadcast_add: unsupported shape combination {} and {}",
                self.shape, other.shape
            )))
        }
    }

    // -----------------------------------------------------------------------
    // Private helpers
    // -----------------------------------------------------------------------

    /// Wrap a new storage into a tensor, inheriting the backend.
    fn wrap(&self, storage: B::Storage, shape: Shape, dtype: DType) -> Self {
        Self {
            id: next_id(),
            storage: Arc::new(storage),
            shape,
            dtype,
            backend: self.backend.clone(),
        }
    }

    /// Ensure two tensors have the same shape and dtype. Returns a reference to
    /// the common shape on success.
    fn check_binary_compat<'a>(&'a self, other: &'a Self) -> Result<&'a Shape> {
        if self.shape != other.shape {
            return Err(BocchiError::ShapeMismatch {
                expected: self.shape.clone(),
                got: other.shape.clone(),
            });
        }
        if self.dtype != other.dtype {
            return Err(BocchiError::DTypeMismatch {
                expected: self.dtype,
                got: other.dtype,
            });
        }
        Ok(&self.shape)
    }
}

// ---------------------------------------------------------------------------
// Operator overloads: &Tensor op &Tensor -> Result<Tensor>
// ---------------------------------------------------------------------------

impl<B: Backend> std::ops::Add<&Tensor<B>> for &Tensor<B> {
    type Output = Result<Tensor<B>>;

    fn add(self, rhs: &Tensor<B>) -> Self::Output {
        let shape = self.check_binary_compat(rhs)?;
        let storage =
            self.backend
                .add(&self.storage, &rhs.storage, shape, self.dtype)?;
        Ok(self.wrap(storage, shape.clone(), self.dtype))
    }
}

impl<B: Backend> std::ops::Sub<&Tensor<B>> for &Tensor<B> {
    type Output = Result<Tensor<B>>;

    fn sub(self, rhs: &Tensor<B>) -> Self::Output {
        let shape = self.check_binary_compat(rhs)?;
        let storage =
            self.backend
                .sub(&self.storage, &rhs.storage, shape, self.dtype)?;
        Ok(self.wrap(storage, shape.clone(), self.dtype))
    }
}

impl<B: Backend> std::ops::Mul<&Tensor<B>> for &Tensor<B> {
    type Output = Result<Tensor<B>>;

    fn mul(self, rhs: &Tensor<B>) -> Self::Output {
        let shape = self.check_binary_compat(rhs)?;
        let storage =
            self.backend
                .mul(&self.storage, &rhs.storage, shape, self.dtype)?;
        Ok(self.wrap(storage, shape.clone(), self.dtype))
    }
}
