//! cuBLAS-based matrix multiplication.
//!
//! cuBLAS uses column-major layout. Since our tensors are row-major, we
//! use the identity:
//!
//!   C = A * B  (row-major)
//!
//! is equivalent to:
//!
//!   C^T = B^T * A^T  (column-major)
//!
//! So we call gemm with swapped operands and no transpose flags, which
//! reads our row-major data as column-major transposed matrices.

use std::os::raw::c_int;
use std::sync::Arc;

use bocchi_core::{BocchiError, DType, Result, Shape};
use cudarc::cublas::sys::cublasOperation_t;
use cudarc::cublas::{CudaBlas, Gemm, GemmConfig, StridedBatchedConfig};
use cudarc::driver::CudaStream;

use crate::memory::driver_err;
use crate::storage::CudaStorage;

fn cublas_err(e: cudarc::cublas::CublasError) -> BocchiError {
    BocchiError::BackendError(format!("cuBLAS: {e}"))
}

/// Matrix multiply: C = A @ B
///
/// Supports 2-D (plain gemm) and batched (>2-D, strided batched gemm).
/// Both A and B must be f32.
pub fn matmul(
    blas: &Arc<CudaBlas>,
    stream: &Arc<CudaStream>,
    a: &CudaStorage,
    a_shape: &Shape,
    b: &CudaStorage,
    b_shape: &Shape,
    dtype: DType,
) -> Result<CudaStorage> {
    if dtype != DType::F32 {
        // Cast to f32, multiply, cast back
        let a_f32 = crate::memory::cast(stream, a, dtype, DType::F32)?;
        let b_f32 = crate::memory::cast(stream, b, dtype, DType::F32)?;
        let result = matmul(blas, stream, &a_f32, a_shape, &b_f32, b_shape, DType::F32)?;
        return crate::memory::cast(stream, &result, DType::F32, dtype);
    }

    let a_dims = a_shape.dims();
    let b_dims = b_shape.dims();
    if a_dims.len() < 2 || b_dims.len() < 2 {
        return Err(BocchiError::InvalidShape(
            "matmul requires at least 2-D tensors".into(),
        ));
    }

    let m = a_dims[a_dims.len() - 2]; // rows of A
    let k = a_dims[a_dims.len() - 1]; // cols of A = rows of B
    let k2 = b_dims[b_dims.len() - 2];
    let n = b_dims[b_dims.len() - 1]; // cols of B

    if k != k2 {
        return Err(BocchiError::ShapeMismatch {
            expected: Shape::new(vec![m, k]),
            got: Shape::new(vec![k2, n]),
        });
    }

    // Batch dimensions
    let batch_a: usize = a_dims[..a_dims.len() - 2].iter().product();
    let batch_b: usize = b_dims[..b_dims.len() - 2].iter().product();
    let batch = batch_a.max(batch_b);

    if batch_a != 1 && batch_b != 1 && batch_a != batch_b {
        return Err(BocchiError::InvalidShape(format!(
            "matmul: incompatible batch sizes {batch_a} vs {batch_b}"
        )));
    }

    let a_data = a.as_f32();
    let b_data = b.as_f32();
    let out_elems = batch * m * n;
    let mut c_data = stream.alloc_zeros::<f32>(out_elems).map_err(driver_err)?;

    // cuBLAS column-major trick: to compute C = A*B (row-major), we call
    // gemm(N, N, n, m, k, 1, B, n, A, k, 0, C, n) which computes
    // C_col = B_col * A_col where *_col are column-major interpretations
    // of our row-major buffers, giving us C in row-major.

    let m_ci = m as c_int;
    let n_ci = n as c_int;
    let k_ci = k as c_int;

    if batch <= 1 {
        // Plain gemm
        let cfg = GemmConfig {
            transa: cublasOperation_t::CUBLAS_OP_N,
            transb: cublasOperation_t::CUBLAS_OP_N,
            m: n_ci,  // "m" in col-major = cols of result
            n: m_ci,  // "n" in col-major = rows of result
            k: k_ci,
            alpha: 1.0f32,
            lda: n_ci, // leading dim of B (col-major view)
            ldb: k_ci, // leading dim of A (col-major view)
            beta: 0.0f32,
            ldc: n_ci, // leading dim of C (col-major view)
        };

        unsafe {
            blas.gemm(cfg, b_data, a_data, &mut c_data)
                .map_err(cublas_err)?;
        }
    } else {
        // Strided batched gemm
        let stride_b_val = if batch_b == 1 { 0 } else { (k * n) as i64 };
        let stride_a_val = if batch_a == 1 { 0 } else { (m * k) as i64 };
        let stride_c = (m * n) as i64;

        let cfg = StridedBatchedConfig {
            gemm: GemmConfig {
                transa: cublasOperation_t::CUBLAS_OP_N,
                transb: cublasOperation_t::CUBLAS_OP_N,
                m: n_ci,
                n: m_ci,
                k: k_ci,
                alpha: 1.0f32,
                lda: n_ci,
                ldb: k_ci,
                beta: 0.0f32,
                ldc: n_ci,
            },
            batch_size: batch as c_int,
            stride_a: stride_b_val, // swapped: cuBLAS "A" is our B
            stride_b: stride_a_val, // swapped: cuBLAS "B" is our A
            stride_c,
        };

        unsafe {
            blas.gemm_strided_batched(cfg, b_data, a_data, &mut c_data)
                .map_err(cublas_err)?;
        }
    }

    Ok(CudaStorage::F32(c_data))
}
