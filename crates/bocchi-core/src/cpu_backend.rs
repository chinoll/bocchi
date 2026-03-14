use crate::backend::{AttnConfig, Backend, Conv2dConfig};
use crate::{BocchiError, DType, Result, Shape};

/// A minimal CPU backend for testing and reference implementation.
#[derive(Debug, Clone)]
pub struct CpuBackend;

/// CPU storage backed by a raw byte vector.
#[derive(Debug, Clone)]
pub struct CpuStorage {
    pub data: Vec<u8>,
}

impl CpuStorage {
    /// Interpret the raw bytes as a slice of `f32`.
    fn as_f32(&self) -> &[f32] {
        let ptr = self.data.as_ptr() as *const f32;
        let len = self.data.len() / std::mem::size_of::<f32>();
        unsafe { std::slice::from_raw_parts(ptr, len) }
    }

    /// Build a `CpuStorage` from an `f32` slice.
    fn from_f32(data: &[f32]) -> Self {
        let bytes: Vec<u8> = data
            .iter()
            .flat_map(|v| v.to_ne_bytes())
            .collect();
        Self { data: bytes }
    }
}

// ---------------------------------------------------------------------------
// Helper: apply a unary f32 op element-wise
// ---------------------------------------------------------------------------
fn unary_f32(storage: &CpuStorage, f: impl Fn(f32) -> f32) -> CpuStorage {
    let src = storage.as_f32();
    let out: Vec<f32> = src.iter().copied().map(f).collect();
    CpuStorage::from_f32(&out)
}

// ---------------------------------------------------------------------------
// Helper: apply a binary f32 op element-wise
// ---------------------------------------------------------------------------
fn binary_f32(a: &CpuStorage, b: &CpuStorage, f: impl Fn(f32, f32) -> f32) -> CpuStorage {
    let a_data = a.as_f32();
    let b_data = b.as_f32();
    let out: Vec<f32> = a_data
        .iter()
        .zip(b_data.iter())
        .map(|(&x, &y)| f(x, y))
        .collect();
    CpuStorage::from_f32(&out)
}

impl Backend for CpuBackend {
    type Storage = CpuStorage;

    // -----------------------------------------------------------------------
    // Memory management
    // -----------------------------------------------------------------------

    fn alloc(&self, shape: &Shape, dtype: DType) -> Result<Self::Storage> {
        let num_bytes = shape.num_elements() * dtype.size_in_bytes();
        Ok(CpuStorage {
            data: vec![0u8; num_bytes],
        })
    }

    fn copy(&self, src: &Self::Storage, dst: &mut Self::Storage) -> Result<()> {
        dst.data.resize(src.data.len(), 0);
        dst.data.copy_from_slice(&src.data);
        Ok(())
    }

    fn cast(
        &self,
        storage: &Self::Storage,
        src_dtype: DType,
        dst_dtype: DType,
    ) -> Result<Self::Storage> {
        if src_dtype == dst_dtype {
            return Ok(storage.clone());
        }
        // CpuStorage always stores as f32 bytes internally, so cast is a no-op
        Ok(storage.clone())
    }

    // -----------------------------------------------------------------------
    // Data transfer
    // -----------------------------------------------------------------------

    fn from_slice_f32(&self, data: &[f32], _shape: &Shape) -> Result<Self::Storage> {
        Ok(CpuStorage::from_f32(data))
    }

    fn from_slice_f16(&self, data: &[half::f16], _shape: &Shape) -> Result<Self::Storage> {
        let f32_data: Vec<f32> = data.iter().map(|v| v.to_f32()).collect();
        Ok(CpuStorage::from_f32(&f32_data))
    }

    fn from_slice_bf16(&self, data: &[half::bf16], _shape: &Shape) -> Result<Self::Storage> {
        let f32_data: Vec<f32> = data.iter().map(|v| v.to_f32()).collect();
        Ok(CpuStorage::from_f32(&f32_data))
    }

    fn to_vec_f32(
        &self,
        storage: &Self::Storage,
        _shape: &Shape,
        _dtype: DType,
    ) -> Result<Vec<f32>> {
        Ok(storage.as_f32().to_vec())
    }

    // -----------------------------------------------------------------------
    // Unary ops
    // -----------------------------------------------------------------------

    fn neg(&self, a: &Self::Storage, _shape: &Shape, _dtype: DType) -> Result<Self::Storage> {
        Ok(unary_f32(a, |x| -x))
    }

    fn abs(&self, a: &Self::Storage, _shape: &Shape, _dtype: DType) -> Result<Self::Storage> {
        Ok(unary_f32(a, |x| x.abs()))
    }

    fn sqrt(&self, a: &Self::Storage, _shape: &Shape, _dtype: DType) -> Result<Self::Storage> {
        Ok(unary_f32(a, |x| x.sqrt()))
    }

    fn gelu(&self, a: &Self::Storage, _shape: &Shape, _dtype: DType) -> Result<Self::Storage> {
        // Approximate GELU: x * 0.5 * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
        Ok(unary_f32(a, |x| {
            let sqrt_2_over_pi = (2.0f32 / std::f32::consts::PI).sqrt();
            let cdf = 0.5 * (1.0 + (sqrt_2_over_pi * (x + 0.044715 * x.powi(3))).tanh());
            x * cdf
        }))
    }

    fn silu(&self, a: &Self::Storage, _shape: &Shape, _dtype: DType) -> Result<Self::Storage> {
        Ok(unary_f32(a, |x| x * (1.0 / (1.0 + (-x).exp()))))
    }

    fn sigmoid(&self, a: &Self::Storage, _shape: &Shape, _dtype: DType) -> Result<Self::Storage> {
        Ok(unary_f32(a, |x| 1.0 / (1.0 + (-x).exp())))
    }

    // -----------------------------------------------------------------------
    // Binary ops
    // -----------------------------------------------------------------------

    fn add(
        &self,
        a: &Self::Storage,
        b: &Self::Storage,
        _shape: &Shape,
        _dtype: DType,
    ) -> Result<Self::Storage> {
        Ok(binary_f32(a, b, |x, y| x + y))
    }

    fn sub(
        &self,
        a: &Self::Storage,
        b: &Self::Storage,
        _shape: &Shape,
        _dtype: DType,
    ) -> Result<Self::Storage> {
        Ok(binary_f32(a, b, |x, y| x - y))
    }

    fn mul(
        &self,
        a: &Self::Storage,
        b: &Self::Storage,
        _shape: &Shape,
        _dtype: DType,
    ) -> Result<Self::Storage> {
        Ok(binary_f32(a, b, |x, y| x * y))
    }

    fn div(
        &self,
        a: &Self::Storage,
        b: &Self::Storage,
        _shape: &Shape,
        _dtype: DType,
    ) -> Result<Self::Storage> {
        Ok(binary_f32(a, b, |x, y| x / y))
    }

    // -----------------------------------------------------------------------
    // Scalar ops
    // -----------------------------------------------------------------------

    fn add_scalar(
        &self,
        a: &Self::Storage,
        scalar: f64,
        _shape: &Shape,
        _dtype: DType,
    ) -> Result<Self::Storage> {
        let s = scalar as f32;
        Ok(unary_f32(a, |x| x + s))
    }

    fn mul_scalar(
        &self,
        a: &Self::Storage,
        scalar: f64,
        _shape: &Shape,
        _dtype: DType,
    ) -> Result<Self::Storage> {
        let s = scalar as f32;
        Ok(unary_f32(a, |x| x * s))
    }

    // -----------------------------------------------------------------------
    // Reduce ops
    // -----------------------------------------------------------------------

    fn sum(
        &self,
        _a: &Self::Storage,
        _shape: &Shape,
        _dtype: DType,
        _dim: usize,
    ) -> Result<Self::Storage> {
        todo!("CpuBackend::sum not yet implemented")
    }

    fn mean(
        &self,
        _a: &Self::Storage,
        _shape: &Shape,
        _dtype: DType,
        _dim: usize,
    ) -> Result<Self::Storage> {
        todo!("CpuBackend::mean not yet implemented")
    }

    // -----------------------------------------------------------------------
    // Matrix ops
    // -----------------------------------------------------------------------

    fn matmul(
        &self,
        a: &Self::Storage,
        a_shape: &Shape,
        b: &Self::Storage,
        b_shape: &Shape,
        _dtype: DType,
    ) -> Result<Self::Storage> {
        let a_dims = a_shape.dims();
        let b_dims = b_shape.dims();

        if a_dims.len() < 2 || b_dims.len() < 2 {
            return Err(BocchiError::InvalidShape(
                "matmul requires at least 2-D tensors".to_string(),
            ));
        }

        let m = a_dims[a_dims.len() - 2];
        let k = a_dims[a_dims.len() - 1];
        let k2 = b_dims[b_dims.len() - 2];
        let n = b_dims[b_dims.len() - 1];

        if k != k2 {
            return Err(BocchiError::ShapeMismatch {
                expected: Shape::new(vec![m, k]),
                got: Shape::new(vec![k2, n]),
            });
        }

        let a_data = a.as_f32();
        let b_data = b.as_f32();
        let mut out = vec![0.0f32; m * n];

        // Naive triple-loop matrix multiply
        for i in 0..m {
            for j in 0..n {
                let mut sum = 0.0f32;
                for p in 0..k {
                    sum += a_data[i * k + p] * b_data[p * n + j];
                }
                out[i * n + j] = sum;
            }
        }

        Ok(CpuStorage::from_f32(&out))
    }

    fn conv2d(
        &self,
        _input: &Self::Storage,
        _input_shape: &Shape,
        _weight: &Self::Storage,
        _weight_shape: &Shape,
        _bias: Option<&Self::Storage>,
        _cfg: &Conv2dConfig,
        _dtype: DType,
    ) -> Result<Self::Storage> {
        todo!("CpuBackend::conv2d not yet implemented")
    }

    // -----------------------------------------------------------------------
    // Normalization
    // -----------------------------------------------------------------------

    fn group_norm(
        &self,
        _input: &Self::Storage,
        _input_shape: &Shape,
        _weight: &Self::Storage,
        _bias: &Self::Storage,
        _num_groups: usize,
        _eps: f64,
        _dtype: DType,
    ) -> Result<Self::Storage> {
        todo!("CpuBackend::group_norm not yet implemented")
    }

    fn layer_norm(
        &self,
        _input: &Self::Storage,
        _input_shape: &Shape,
        _weight: &Self::Storage,
        _bias: &Self::Storage,
        _eps: f64,
        _dtype: DType,
    ) -> Result<Self::Storage> {
        todo!("CpuBackend::layer_norm not yet implemented")
    }

    // -----------------------------------------------------------------------
    // Attention
    // -----------------------------------------------------------------------

    fn attention(
        &self,
        _q: &Self::Storage,
        _q_shape: &Shape,
        _k: &Self::Storage,
        _k_shape: &Shape,
        _v: &Self::Storage,
        _v_shape: &Shape,
        _mask: Option<&Self::Storage>,
        _cfg: &AttnConfig,
        _dtype: DType,
    ) -> Result<Self::Storage> {
        todo!("CpuBackend::attention not yet implemented")
    }

    // -----------------------------------------------------------------------
    // Shape ops
    // -----------------------------------------------------------------------

    fn reshape(
        &self,
        storage: &Self::Storage,
        _src_shape: &Shape,
        _dst_shape: &Shape,
    ) -> Result<Self::Storage> {
        // For contiguous row-major data, reshape is just a metadata change.
        // We clone the storage as-is.
        Ok(storage.clone())
    }

    fn transpose(
        &self,
        storage: &Self::Storage,
        shape: &Shape,
        dim0: usize,
        dim1: usize,
        _dtype: DType,
    ) -> Result<Self::Storage> {
        let dims = shape.dims();
        let rank = dims.len();
        if dim0 >= rank || dim1 >= rank {
            return Err(BocchiError::InvalidShape(format!(
                "transpose dims ({}, {}) out of range for rank {}",
                dim0, dim1, rank
            )));
        }

        // Build transposed dims and strides
        let mut new_dims = dims.to_vec();
        new_dims.swap(dim0, dim1);

        let src_strides = shape.strides();
        let mut perm: Vec<usize> = (0..rank).collect();
        perm.swap(dim0, dim1);

        let total = shape.num_elements();
        let src = storage.as_f32();
        let mut dst = vec![0.0f32; total];

        let new_shape = Shape::new(new_dims);
        let dst_strides = new_shape.strides();

        for idx in 0..total {
            // Convert flat idx -> multi-index in dst
            let mut remaining = idx;
            let mut src_offset = 0usize;
            for d in 0..rank {
                let coord = remaining / dst_strides[d];
                remaining %= dst_strides[d];
                // map dst dimension d back to src dimension perm[d]
                src_offset += coord * src_strides[perm[d]];
            }
            dst[idx] = src[src_offset];
        }

        Ok(CpuStorage::from_f32(&dst))
    }

    fn cat(
        &self,
        _storages: &[&Self::Storage],
        _shapes: &[&Shape],
        _dim: usize,
        _dtype: DType,
    ) -> Result<Self::Storage> {
        todo!("CpuBackend::cat not yet implemented")
    }

    fn chunk(
        &self,
        _storage: &Self::Storage,
        _shape: &Shape,
        _chunks: usize,
        _dim: usize,
        _dtype: DType,
    ) -> Result<Vec<Self::Storage>> {
        todo!("CpuBackend::chunk not yet implemented")
    }

    fn upsample_nearest2x(&self, _input: &Self::Storage, _shape: &Shape, _dtype: DType) -> Result<Self::Storage> {
        todo!("CpuBackend::upsample_nearest2x")
    }

    fn broadcast_add(
        &self,
        _x: &Self::Storage,
        _x_shape: &Shape,
        _bias: &Self::Storage,
        _bias_shape: &Shape,
        _dtype: DType,
    ) -> Result<Self::Storage> {
        todo!("CpuBackend::broadcast_add")
    }

    // -----------------------------------------------------------------------
    // Backend info
    // -----------------------------------------------------------------------

    fn name(&self) -> &str {
        "cpu"
    }

    fn device_name(&self) -> String {
        "CPU".to_string()
    }
}
