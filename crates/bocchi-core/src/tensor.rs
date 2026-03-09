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

        let out_shape = Shape::new(vec![m, n]);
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

        // For now, handle the common [M, N] + [N] case by repeating the
        // smaller tensor M times.
        let self_dims = self.shape.dims();
        let other_dims = other.shape.dims();

        if self_dims.len() == 2 && other_dims.len() == 1 && self_dims[1] == other_dims[0] {
            let m = self_dims[0];
            let n = self_dims[1];
            let a_data = self.to_vec_f32()?;
            let b_data = other.to_vec_f32()?;
            let mut out = vec![0.0f32; m * n];
            for i in 0..m {
                for j in 0..n {
                    out[i * n + j] = a_data[i * n + j] + b_data[j];
                }
            }
            Tensor::from_vec(out, self.shape.clone(), &self.backend)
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
