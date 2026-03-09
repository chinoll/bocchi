//! CUDA backend for bocchi, built on cudarc 0.16.
//!
//! Uses:
//! - **cuBLAS** for matrix multiplication (gemm / strided batched gemm)
//! - **cuDNN** for conv2d (`ConvForward`) and softmax (`SoftmaxForward`)
//! - **Custom PTX kernels** for element-wise ops and normalization
//!
//! The backend is thread-safe (`Send + Sync + Clone`) and can be shared
//! across threads. cuDNN handles are created per-call since `Cudnn` is
//! `!Send + !Sync` and creation is cheap.

use std::sync::Arc;

use bocchi_core::backend::{AttnConfig, ConcurrentBackend, Conv2dConfig};
use bocchi_core::{Backend, BocchiError, DType, Result, Shape};
use cudarc::cublas::CudaBlas;
use cudarc::driver::{CudaContext, CudaModule, CudaStream};

pub mod attention;
pub mod blas;
pub mod conv;
pub mod elementwise;
pub mod kernels;
pub mod memory;
pub mod norm;
pub mod storage;

pub use storage::CudaStorage;

// ---------------------------------------------------------------------------
// CudaBackend
// ---------------------------------------------------------------------------

/// Primary CUDA backend handle.
///
/// Holds the CUDA context, a default stream, a cuBLAS handle, and a cached
/// PTX module for element-wise / norm kernels.
///
/// Clone is cheap (all fields are `Arc`).
#[derive(Clone)]
pub struct CudaBackend {
    ctx: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    blas: Arc<CudaBlas>,
    /// Cached PTX module for element-wise, reduction, transpose, and norm kernels.
    module: Arc<CudaModule>,
}

impl CudaBackend {
    /// Create a new CUDA backend on the given device (0-indexed).
    pub fn new(device_id: usize) -> Result<Self> {
        let ctx = CudaContext::new(device_id)
            .map_err(|e| BocchiError::BackendError(format!("CUDA context: {e}")))?;
        let stream = ctx.default_stream();
        let blas = CudaBlas::new(stream.clone())
            .map_err(|e| BocchiError::BackendError(format!("cuBLAS: {e}")))?;
        let module = elementwise::load_elementwise_module(&ctx)?;
        Ok(Self {
            ctx,
            stream,
            blas: Arc::new(blas),
            module,
        })
    }

    /// Return a reference to the CUDA stream.
    pub fn stream(&self) -> &Arc<CudaStream> {
        &self.stream
    }

    /// Return a reference to the CUDA context.
    pub fn context(&self) -> &Arc<CudaContext> {
        &self.ctx
    }

    /// Synchronize the default stream (block until all GPU work completes).
    pub fn synchronize(&self) -> Result<()> {
        self.stream
            .synchronize()
            .map_err(|e| BocchiError::BackendError(format!("CUDA sync: {e}")))
    }
}

// ---------------------------------------------------------------------------
// Backend trait implementation
// ---------------------------------------------------------------------------

impl Backend for CudaBackend {
    type Storage = CudaStorage;

    // ----- Memory management ------------------------------------------------

    fn alloc(&self, shape: &Shape, dtype: DType) -> Result<Self::Storage> {
        memory::alloc(&self.stream, shape.num_elements(), dtype)
    }

    fn copy(&self, src: &Self::Storage, dst: &mut Self::Storage) -> Result<()> {
        memory::copy(&self.stream, src, dst)
    }

    fn cast(
        &self,
        storage: &Self::Storage,
        src_dtype: DType,
        dst_dtype: DType,
    ) -> Result<Self::Storage> {
        memory::cast(&self.stream, storage, src_dtype, dst_dtype)
    }

    // ----- Data transfer ----------------------------------------------------

    fn from_slice_f32(&self, data: &[f32], _shape: &Shape) -> Result<Self::Storage> {
        memory::from_host_f32(&self.stream, data)
    }

    fn from_slice_f16(&self, data: &[half::f16], _shape: &Shape) -> Result<Self::Storage> {
        memory::from_host_f16(&self.stream, data)
    }

    fn from_slice_bf16(&self, data: &[half::bf16], _shape: &Shape) -> Result<Self::Storage> {
        memory::from_host_bf16(&self.stream, data)
    }

    fn to_vec_f32(
        &self,
        storage: &Self::Storage,
        _shape: &Shape,
        _dtype: DType,
    ) -> Result<Vec<f32>> {
        memory::to_host_f32(&self.stream, storage)
    }

    // ----- Unary ops --------------------------------------------------------

    fn neg(&self, a: &Self::Storage, shape: &Shape, dtype: DType) -> Result<Self::Storage> {
        elementwise::neg(&self.module, &self.stream, a, shape, dtype)
    }

    fn abs(&self, a: &Self::Storage, shape: &Shape, dtype: DType) -> Result<Self::Storage> {
        elementwise::abs(&self.module, &self.stream, a, shape, dtype)
    }

    fn sqrt(&self, a: &Self::Storage, shape: &Shape, dtype: DType) -> Result<Self::Storage> {
        elementwise::sqrt(&self.module, &self.stream, a, shape, dtype)
    }

    fn gelu(&self, a: &Self::Storage, shape: &Shape, dtype: DType) -> Result<Self::Storage> {
        elementwise::gelu(&self.module, &self.stream, a, shape, dtype)
    }

    fn silu(&self, a: &Self::Storage, shape: &Shape, dtype: DType) -> Result<Self::Storage> {
        elementwise::silu(&self.module, &self.stream, a, shape, dtype)
    }

    fn sigmoid(&self, a: &Self::Storage, shape: &Shape, dtype: DType) -> Result<Self::Storage> {
        elementwise::sigmoid(&self.module, &self.stream, a, shape, dtype)
    }

    // ----- Binary ops -------------------------------------------------------

    fn add(
        &self,
        a: &Self::Storage,
        b: &Self::Storage,
        shape: &Shape,
        dtype: DType,
    ) -> Result<Self::Storage> {
        elementwise::add(&self.module, &self.stream, a, b, shape, dtype)
    }

    fn sub(
        &self,
        a: &Self::Storage,
        b: &Self::Storage,
        shape: &Shape,
        dtype: DType,
    ) -> Result<Self::Storage> {
        elementwise::sub(&self.module, &self.stream, a, b, shape, dtype)
    }

    fn mul(
        &self,
        a: &Self::Storage,
        b: &Self::Storage,
        shape: &Shape,
        dtype: DType,
    ) -> Result<Self::Storage> {
        elementwise::mul(&self.module, &self.stream, a, b, shape, dtype)
    }

    fn div(
        &self,
        a: &Self::Storage,
        b: &Self::Storage,
        shape: &Shape,
        dtype: DType,
    ) -> Result<Self::Storage> {
        elementwise::div(&self.module, &self.stream, a, b, shape, dtype)
    }

    // ----- Scalar ops -------------------------------------------------------

    fn add_scalar(
        &self,
        a: &Self::Storage,
        scalar: f64,
        shape: &Shape,
        dtype: DType,
    ) -> Result<Self::Storage> {
        elementwise::add_scalar(&self.module, &self.stream, a, scalar, shape, dtype)
    }

    fn mul_scalar(
        &self,
        a: &Self::Storage,
        scalar: f64,
        shape: &Shape,
        dtype: DType,
    ) -> Result<Self::Storage> {
        elementwise::mul_scalar(&self.module, &self.stream, a, scalar, shape, dtype)
    }

    // ----- Reduce ops -------------------------------------------------------

    fn sum(
        &self,
        a: &Self::Storage,
        shape: &Shape,
        dtype: DType,
        dim: usize,
    ) -> Result<Self::Storage> {
        elementwise::sum(&self.module, &self.stream, a, shape, dtype, dim)
    }

    fn mean(
        &self,
        a: &Self::Storage,
        shape: &Shape,
        dtype: DType,
        dim: usize,
    ) -> Result<Self::Storage> {
        elementwise::mean(&self.module, &self.stream, a, shape, dtype, dim)
    }

    // ----- Matrix ops -------------------------------------------------------

    fn matmul(
        &self,
        a: &Self::Storage,
        a_shape: &Shape,
        b: &Self::Storage,
        b_shape: &Shape,
        dtype: DType,
    ) -> Result<Self::Storage> {
        blas::matmul(&self.blas, &self.stream, a, a_shape, b, b_shape, dtype)
    }

    fn conv2d(
        &self,
        input: &Self::Storage,
        input_shape: &Shape,
        weight: &Self::Storage,
        weight_shape: &Shape,
        bias: Option<&Self::Storage>,
        cfg: &Conv2dConfig,
        dtype: DType,
    ) -> Result<Self::Storage> {
        conv::conv2d(
            &self.stream,
            input,
            input_shape,
            weight,
            weight_shape,
            bias,
            cfg,
            dtype,
        )
    }

    // ----- Normalization ----------------------------------------------------

    fn group_norm(
        &self,
        input: &Self::Storage,
        input_shape: &Shape,
        weight: &Self::Storage,
        bias: &Self::Storage,
        num_groups: usize,
        eps: f64,
        dtype: DType,
    ) -> Result<Self::Storage> {
        norm::group_norm(
            &self.module,
            &self.stream,
            input,
            input_shape,
            weight,
            bias,
            num_groups,
            eps,
            dtype,
        )
    }

    fn layer_norm(
        &self,
        input: &Self::Storage,
        input_shape: &Shape,
        weight: &Self::Storage,
        bias: &Self::Storage,
        eps: f64,
        dtype: DType,
    ) -> Result<Self::Storage> {
        norm::layer_norm(
            &self.module,
            &self.stream,
            input,
            input_shape,
            weight,
            bias,
            eps,
            dtype,
        )
    }

    // ----- Attention --------------------------------------------------------

    fn attention(
        &self,
        q: &Self::Storage,
        q_shape: &Shape,
        k: &Self::Storage,
        k_shape: &Shape,
        v: &Self::Storage,
        v_shape: &Shape,
        mask: Option<&Self::Storage>,
        cfg: &AttnConfig,
        dtype: DType,
    ) -> Result<Self::Storage> {
        attention::attention(
            &self.module,
            &self.blas,
            &self.stream,
            q,
            q_shape,
            k,
            k_shape,
            v,
            v_shape,
            mask,
            cfg,
            dtype,
        )
    }

    // ----- Shape ops --------------------------------------------------------

    fn reshape(
        &self,
        storage: &Self::Storage,
        _src_shape: &Shape,
        _dst_shape: &Shape,
    ) -> Result<Self::Storage> {
        // Reshape for contiguous data is just a clone of the buffer.
        memory::clone_storage(&self.stream, storage)
    }

    fn transpose(
        &self,
        storage: &Self::Storage,
        shape: &Shape,
        dim0: usize,
        dim1: usize,
        dtype: DType,
    ) -> Result<Self::Storage> {
        elementwise::transpose(&self.module, &self.stream, storage, shape, dim0, dim1, dtype)
    }

    fn cat(
        &self,
        storages: &[&Self::Storage],
        shapes: &[&Shape],
        dim: usize,
        dtype: DType,
    ) -> Result<Self::Storage> {
        elementwise::cat(&self.stream, storages, shapes, dim, dtype)
    }

    fn chunk(
        &self,
        storage: &Self::Storage,
        shape: &Shape,
        chunks: usize,
        dim: usize,
        dtype: DType,
    ) -> Result<Vec<Self::Storage>> {
        elementwise::chunk(&self.stream, storage, shape, chunks, dim, dtype)
    }

    // ----- Backend info -----------------------------------------------------

    fn name(&self) -> &str {
        "cuda"
    }

    fn device_name(&self) -> String {
        format!("CUDA device {}", 0) // TODO: query actual device name via cuDeviceGetName
    }
}

// ---------------------------------------------------------------------------
// ConcurrentBackend
// ---------------------------------------------------------------------------

/// Wrapper around `Arc<CudaStream>` for the `ConcurrentBackend` trait.
pub struct CudaStreamHandle(pub Arc<CudaStream>);

unsafe impl Send for CudaStreamHandle {}
unsafe impl Sync for CudaStreamHandle {}

impl ConcurrentBackend for CudaBackend {
    type Stream = CudaStreamHandle;

    fn create_stream(&self) -> Result<Self::Stream> {
        let s = self
            .ctx
            .new_stream()
            .map_err(|e| BocchiError::BackendError(format!("CUDA new_stream: {e}")))?;
        Ok(CudaStreamHandle(s))
    }

    fn synchronize_stream(&self, stream: &Self::Stream) -> Result<()> {
        stream
            .0
            .synchronize()
            .map_err(|e| BocchiError::BackendError(format!("CUDA sync: {e}")))
    }
}
