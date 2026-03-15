//! cuDNN-based elementwise operations.
//!
//! Replaces custom PTX kernels for operations that cuDNN supports natively:
//! - **Activation**: sigmoid (`CUDNN_ACTIVATION_SIGMOID`), silu (`CUDNN_ACTIVATION_SWISH`)
//! - **Binary ops**: add, sub, mul via `cudnnOpTensor`
//! - **Unary sqrt** via `cudnnOpTensor(SQRT)`
//! - **Scalar multiply** via `cudnnScaleTensor` (in-place after clone)
//! - **Negation** via `cudnnScaleTensor` with alpha=-1
//!
//! All operations use the cached `CachedCudnnHandle` from `CudaBackend` to
//! avoid the ~100-500us cost of creating a cuDNN handle per call.
//!
//! Flat tensor descriptors `[1,1,1,N]` are cached by `(N, dtype)` to avoid
//! repeated creation/destruction across the many elementwise ops per step.
//!
//! cuDNN alpha/beta scaling factors are always f32, even for f16/bf16 data.
//! See: <https://docs.nvidia.com/deeplearning/cudnn/developer-guide/index.html#scaling-parameters>

use std::collections::HashMap;
use std::os::raw::c_void;
use std::sync::{Arc, Mutex};

use bocchi_core::{BocchiError, DType, Result, Shape};
use cudarc::cudnn::sys as cudnn_sys;
use cudarc::driver::CudaStream;

use cudarc::driver::{DevicePtr, DevicePtrMut};

use crate::memory::driver_err;
use crate::storage::CudaStorage;
use crate::CachedCudnnHandle;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Check a cuDNN status code and convert to `BocchiError`.
fn check(status: cudnn_sys::cudnnStatus_t) -> Result<()> {
    if status != cudnn_sys::cudnnStatus_t::CUDNN_STATUS_SUCCESS {
        Err(BocchiError::BackendError(format!(
            "cuDNN error: {status:?}"
        )))
    } else {
        Ok(())
    }
}

/// Map `DType` to an integer for use as a hash key.
fn dtype_to_int(dtype: DType) -> i32 {
    match dtype {
        DType::F32 => 0,
        DType::F16 => 1,
        DType::BF16 => 2,
        _ => -1,
    }
}

// ---------------------------------------------------------------------------
// Cached flat tensor descriptor [1,1,1,N]
// ---------------------------------------------------------------------------

/// A cached cuDNN tensor descriptor. Destroyed on drop (process exit).
struct TensorDescCached {
    desc: cudnn_sys::cudnnTensorDescriptor_t,
}

impl Drop for TensorDescCached {
    fn drop(&mut self) {
        if !self.desc.is_null() {
            unsafe {
                cudnn_sys::cudnnDestroyTensorDescriptor(self.desc);
            }
        }
    }
}

unsafe impl Send for TensorDescCached {}
unsafe impl Sync for TensorDescCached {}

lazy_static::lazy_static! {
    /// Cache of flat `[1,1,1,N]` tensor descriptors keyed by `(num_elements, dtype_int)`.
    static ref TENSOR_DESC_CACHE: Mutex<HashMap<(usize, i32), Arc<TensorDescCached>>> =
        Mutex::new(HashMap::new());
}

/// Get or create a cached flat tensor descriptor with shape `[1, 1, 1, n]`.
fn get_flat_desc(dtype: DType, n: usize) -> Result<Arc<TensorDescCached>> {
    let key = (n, dtype_to_int(dtype));

    // Fast path
    {
        let cache = TENSOR_DESC_CACHE.lock().unwrap();
        if let Some(cached) = cache.get(&key) {
            return Ok(Arc::clone(cached));
        }
    }

    // Slow path: create descriptor
    let data_type = dtype_to_cudnn(dtype)?;
    let mut desc: cudnn_sys::cudnnTensorDescriptor_t = std::ptr::null_mut();
    check(unsafe { cudnn_sys::cudnnCreateTensorDescriptor(&mut desc) })?;

    let status = unsafe {
        cudnn_sys::cudnnSetTensor4dDescriptor(
            desc,
            cudnn_sys::cudnnTensorFormat_t::CUDNN_TENSOR_NCHW,
            data_type,
            1,
            1,
            1,
            n as i32,
        )
    };
    if status != cudnn_sys::cudnnStatus_t::CUDNN_STATUS_SUCCESS {
        unsafe {
            cudnn_sys::cudnnDestroyTensorDescriptor(desc);
        }
        return Err(BocchiError::BackendError(format!(
            "cudnnSetTensor4dDescriptor failed: {status:?}"
        )));
    }

    let cached = Arc::new(TensorDescCached { desc });

    {
        let mut cache = TENSOR_DESC_CACHE.lock().unwrap();
        cache.insert(key, Arc::clone(&cached));
    }

    Ok(cached)
}

/// RAII wrapper for `cudnnTensorDescriptor_t` (non-cached, for one-off shapes).
struct TensorDesc(cudnn_sys::cudnnTensorDescriptor_t);

impl Drop for TensorDesc {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe {
                cudnn_sys::cudnnDestroyTensorDescriptor(self.0);
            }
        }
    }
}

/// RAII wrapper for `cudnnActivationDescriptor_t`.
struct ActDesc(cudnn_sys::cudnnActivationDescriptor_t);

impl ActDesc {
    fn new(mode: cudnn_sys::cudnnActivationMode_t, coef: f64) -> Result<Self> {
        let mut desc: cudnn_sys::cudnnActivationDescriptor_t = std::ptr::null_mut();
        check(unsafe { cudnn_sys::cudnnCreateActivationDescriptor(&mut desc) })?;
        let status = unsafe {
            cudnn_sys::cudnnSetActivationDescriptor(
                desc,
                mode,
                cudnn_sys::cudnnNanPropagation_t::CUDNN_NOT_PROPAGATE_NAN,
                coef,
            )
        };
        if status != cudnn_sys::cudnnStatus_t::CUDNN_STATUS_SUCCESS {
            unsafe {
                cudnn_sys::cudnnDestroyActivationDescriptor(desc);
            }
            return Err(BocchiError::BackendError(format!(
                "cudnnSetActivationDescriptor failed: {status:?}"
            )));
        }
        Ok(Self(desc))
    }
}

impl Drop for ActDesc {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe {
                cudnn_sys::cudnnDestroyActivationDescriptor(self.0);
            }
        }
    }
}

/// RAII wrapper for `cudnnOpTensorDescriptor_t`.
struct OpTensorDesc(cudnn_sys::cudnnOpTensorDescriptor_t);

impl OpTensorDesc {
    fn new(op: cudnn_sys::cudnnOpTensorOp_t) -> Result<Self> {
        let mut desc: cudnn_sys::cudnnOpTensorDescriptor_t = std::ptr::null_mut();
        check(unsafe { cudnn_sys::cudnnCreateOpTensorDescriptor(&mut desc) })?;
        // Compute type is always f32 for mixed-precision correctness.
        let status = unsafe {
            cudnn_sys::cudnnSetOpTensorDescriptor(
                desc,
                op,
                cudnn_sys::cudnnDataType_t::CUDNN_DATA_FLOAT,
                cudnn_sys::cudnnNanPropagation_t::CUDNN_NOT_PROPAGATE_NAN,
            )
        };
        if status != cudnn_sys::cudnnStatus_t::CUDNN_STATUS_SUCCESS {
            unsafe {
                cudnn_sys::cudnnDestroyOpTensorDescriptor(desc);
            }
            return Err(BocchiError::BackendError(format!(
                "cudnnSetOpTensorDescriptor failed: {status:?}"
            )));
        }
        Ok(Self(desc))
    }
}

impl Drop for OpTensorDesc {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe {
                cudnn_sys::cudnnDestroyOpTensorDescriptor(self.0);
            }
        }
    }
}

/// Map `DType` to `cudnnDataType_t`.
fn dtype_to_cudnn(dtype: DType) -> Result<cudnn_sys::cudnnDataType_t> {
    match dtype {
        DType::F32 => Ok(cudnn_sys::cudnnDataType_t::CUDNN_DATA_FLOAT),
        DType::F16 => Ok(cudnn_sys::cudnnDataType_t::CUDNN_DATA_HALF),
        DType::BF16 => Ok(cudnn_sys::cudnnDataType_t::CUDNN_DATA_BFLOAT16),
        other => Err(BocchiError::BackendError(format!(
            "cuDNN ops: unsupported dtype {other}"
        ))),
    }
}

// ---------------------------------------------------------------------------
// Activation ops: sigmoid, silu
// ---------------------------------------------------------------------------

/// Apply a cuDNN activation function element-wise.
fn activation(
    handle: &CachedCudnnHandle,
    stream: &Arc<CudaStream>,
    input: &CudaStorage,
    shape: &Shape,
    dtype: DType,
    mode: cudnn_sys::cudnnActivationMode_t,
) -> Result<CudaStorage> {
    let n = shape.num_elements();
    let desc = get_flat_desc(dtype, n)?;
    let act_desc = ActDesc::new(mode, 0.0)?;

    let alpha: f32 = 1.0;
    let beta: f32 = 0.0;

    match dtype {
        DType::F32 => {
            let x = input.as_f32();
            let mut y = unsafe { stream.alloc::<f32>(n).map_err(driver_err)? };
            check(unsafe {
                cudnn_sys::cudnnActivationForward(
                    handle.raw(),
                    act_desc.0,
                    &alpha as *const f32 as *const c_void,
                    desc.desc,
                    x.device_ptr(stream).0 as *const c_void,
                    &beta as *const f32 as *const c_void,
                    desc.desc,
                    y.device_ptr_mut(stream).0 as *mut c_void,
                )
            })?;
            Ok(CudaStorage::F32(y))
        }
        DType::F16 => {
            let x = input.as_f16();
            let mut y = unsafe { stream.alloc::<half::f16>(n).map_err(driver_err)? };
            check(unsafe {
                cudnn_sys::cudnnActivationForward(
                    handle.raw(),
                    act_desc.0,
                    &alpha as *const f32 as *const c_void,
                    desc.desc,
                    x.device_ptr(stream).0 as *const c_void,
                    &beta as *const f32 as *const c_void,
                    desc.desc,
                    y.device_ptr_mut(stream).0 as *mut c_void,
                )
            })?;
            Ok(CudaStorage::F16(y))
        }
        DType::BF16 => {
            let x = input.as_bf16();
            let mut y = unsafe { stream.alloc::<half::bf16>(n).map_err(driver_err)? };
            check(unsafe {
                cudnn_sys::cudnnActivationForward(
                    handle.raw(),
                    act_desc.0,
                    &alpha as *const f32 as *const c_void,
                    desc.desc,
                    x.device_ptr(stream).0 as *const c_void,
                    &beta as *const f32 as *const c_void,
                    desc.desc,
                    y.device_ptr_mut(stream).0 as *mut c_void,
                )
            })?;
            Ok(CudaStorage::BF16(y))
        }
        other => Err(BocchiError::BackendError(format!(
            "activation: unsupported dtype {other}"
        ))),
    }
}

/// Sigmoid activation via cuDNN.
pub fn sigmoid(
    handle: &CachedCudnnHandle,
    stream: &Arc<CudaStream>,
    input: &CudaStorage,
    shape: &Shape,
    dtype: DType,
) -> Result<CudaStorage> {
    activation(
        handle,
        stream,
        input,
        shape,
        dtype,
        cudnn_sys::cudnnActivationMode_t::CUDNN_ACTIVATION_SIGMOID,
    )
}

/// SiLU (swish) activation via cuDNN.
pub fn silu(
    handle: &CachedCudnnHandle,
    stream: &Arc<CudaStream>,
    input: &CudaStorage,
    shape: &Shape,
    dtype: DType,
) -> Result<CudaStorage> {
    activation(
        handle,
        stream,
        input,
        shape,
        dtype,
        cudnn_sys::cudnnActivationMode_t::CUDNN_ACTIVATION_SWISH,
    )
}

// ---------------------------------------------------------------------------
// Binary ops: add, sub, mul via cudnnOpTensor
// ---------------------------------------------------------------------------

/// Element-wise binary operation via `cudnnOpTensor`.
///
/// Computes `C = alpha1 * op(A) + alpha2 * op(B) + beta * C`
/// where `op` depends on the operation type.
fn op_tensor(
    handle: &CachedCudnnHandle,
    stream: &Arc<CudaStream>,
    a: &CudaStorage,
    b: &CudaStorage,
    shape: &Shape,
    dtype: DType,
    op: cudnn_sys::cudnnOpTensorOp_t,
    alpha1: f32,
    alpha2: f32,
) -> Result<CudaStorage> {
    let n = shape.num_elements();
    let desc = get_flat_desc(dtype, n)?;
    let op_desc = OpTensorDesc::new(op)?;

    let beta: f32 = 0.0;

    match dtype {
        DType::F32 => {
            let a_data = a.as_f32();
            let b_data = b.as_f32();
            let mut c_data = unsafe { stream.alloc::<f32>(n).map_err(driver_err)? };
            check(unsafe {
                cudnn_sys::cudnnOpTensor(
                    handle.raw(),
                    op_desc.0,
                    &alpha1 as *const f32 as *const c_void,
                    desc.desc,
                    a_data.device_ptr(stream).0 as *const c_void,
                    &alpha2 as *const f32 as *const c_void,
                    desc.desc,
                    b_data.device_ptr(stream).0 as *const c_void,
                    &beta as *const f32 as *const c_void,
                    desc.desc,
                    c_data.device_ptr_mut(stream).0 as *mut c_void,
                )
            })?;
            Ok(CudaStorage::F32(c_data))
        }
        DType::F16 => {
            let a_data = a.as_f16();
            let b_data = b.as_f16();
            let mut c_data = unsafe { stream.alloc::<half::f16>(n).map_err(driver_err)? };
            check(unsafe {
                cudnn_sys::cudnnOpTensor(
                    handle.raw(),
                    op_desc.0,
                    &alpha1 as *const f32 as *const c_void,
                    desc.desc,
                    a_data.device_ptr(stream).0 as *const c_void,
                    &alpha2 as *const f32 as *const c_void,
                    desc.desc,
                    b_data.device_ptr(stream).0 as *const c_void,
                    &beta as *const f32 as *const c_void,
                    desc.desc,
                    c_data.device_ptr_mut(stream).0 as *mut c_void,
                )
            })?;
            Ok(CudaStorage::F16(c_data))
        }
        DType::BF16 => {
            let a_data = a.as_bf16();
            let b_data = b.as_bf16();
            let mut c_data = unsafe { stream.alloc::<half::bf16>(n).map_err(driver_err)? };
            check(unsafe {
                cudnn_sys::cudnnOpTensor(
                    handle.raw(),
                    op_desc.0,
                    &alpha1 as *const f32 as *const c_void,
                    desc.desc,
                    a_data.device_ptr(stream).0 as *const c_void,
                    &alpha2 as *const f32 as *const c_void,
                    desc.desc,
                    b_data.device_ptr(stream).0 as *const c_void,
                    &beta as *const f32 as *const c_void,
                    desc.desc,
                    c_data.device_ptr_mut(stream).0 as *mut c_void,
                )
            })?;
            Ok(CudaStorage::BF16(c_data))
        }
        other => Err(BocchiError::BackendError(format!(
            "op_tensor: unsupported dtype {other}"
        ))),
    }
}

/// Element-wise add via cuDNN: `C = A + B`.
pub fn add(
    handle: &CachedCudnnHandle,
    stream: &Arc<CudaStream>,
    a: &CudaStorage,
    b: &CudaStorage,
    shape: &Shape,
    dtype: DType,
) -> Result<CudaStorage> {
    op_tensor(
        handle,
        stream,
        a,
        b,
        shape,
        dtype,
        cudnn_sys::cudnnOpTensorOp_t::CUDNN_OP_TENSOR_ADD,
        1.0,
        1.0,
    )
}

/// Element-wise subtract via cuDNN: `C = A - B`.
///
/// Implemented as `C = 1.0*A + (-1.0)*B` using `CUDNN_OP_TENSOR_ADD`.
pub fn sub(
    handle: &CachedCudnnHandle,
    stream: &Arc<CudaStream>,
    a: &CudaStorage,
    b: &CudaStorage,
    shape: &Shape,
    dtype: DType,
) -> Result<CudaStorage> {
    op_tensor(
        handle,
        stream,
        a,
        b,
        shape,
        dtype,
        cudnn_sys::cudnnOpTensorOp_t::CUDNN_OP_TENSOR_ADD,
        1.0,
        -1.0,
    )
}

/// Element-wise multiply via cuDNN: `C = A * B`.
pub fn mul(
    handle: &CachedCudnnHandle,
    stream: &Arc<CudaStream>,
    a: &CudaStorage,
    b: &CudaStorage,
    shape: &Shape,
    dtype: DType,
) -> Result<CudaStorage> {
    op_tensor(
        handle,
        stream,
        a,
        b,
        shape,
        dtype,
        cudnn_sys::cudnnOpTensorOp_t::CUDNN_OP_TENSOR_MUL,
        1.0,
        1.0,
    )
}

// ---------------------------------------------------------------------------
// Unary sqrt via cudnnOpTensor(SQRT)
// ---------------------------------------------------------------------------

/// Element-wise square root via cuDNN.
///
/// Uses `cudnnOpTensor` with `CUDNN_OP_TENSOR_SQRT`:
///   `C = alpha1 * sqrt(A) + beta * C`
/// The B tensor is unused for SQRT but must be provided per the API contract.
/// We pass A as B (it won't be read).
pub fn sqrt(
    handle: &CachedCudnnHandle,
    stream: &Arc<CudaStream>,
    a: &CudaStorage,
    shape: &Shape,
    dtype: DType,
) -> Result<CudaStorage> {
    let n = shape.num_elements();
    let desc = get_flat_desc(dtype, n)?;
    let op_desc = OpTensorDesc::new(cudnn_sys::cudnnOpTensorOp_t::CUDNN_OP_TENSOR_SQRT)?;

    let alpha1: f32 = 1.0;
    let alpha2: f32 = 0.0; // B is unused for SQRT
    let beta: f32 = 0.0;

    match dtype {
        DType::F32 => {
            let x = a.as_f32();
            let mut y = unsafe { stream.alloc::<f32>(n).map_err(driver_err)? };
            check(unsafe {
                cudnn_sys::cudnnOpTensor(
                    handle.raw(),
                    op_desc.0,
                    &alpha1 as *const f32 as *const c_void,
                    desc.desc,
                    x.device_ptr(stream).0 as *const c_void,
                    &alpha2 as *const f32 as *const c_void,
                    desc.desc,
                    x.device_ptr(stream).0 as *const c_void, // B = A (unused)
                    &beta as *const f32 as *const c_void,
                    desc.desc,
                    y.device_ptr_mut(stream).0 as *mut c_void,
                )
            })?;
            Ok(CudaStorage::F32(y))
        }
        DType::F16 => {
            let x = a.as_f16();
            let mut y = unsafe { stream.alloc::<half::f16>(n).map_err(driver_err)? };
            check(unsafe {
                cudnn_sys::cudnnOpTensor(
                    handle.raw(),
                    op_desc.0,
                    &alpha1 as *const f32 as *const c_void,
                    desc.desc,
                    x.device_ptr(stream).0 as *const c_void,
                    &alpha2 as *const f32 as *const c_void,
                    desc.desc,
                    x.device_ptr(stream).0 as *const c_void,
                    &beta as *const f32 as *const c_void,
                    desc.desc,
                    y.device_ptr_mut(stream).0 as *mut c_void,
                )
            })?;
            Ok(CudaStorage::F16(y))
        }
        DType::BF16 => {
            let x = a.as_bf16();
            let mut y = unsafe { stream.alloc::<half::bf16>(n).map_err(driver_err)? };
            check(unsafe {
                cudnn_sys::cudnnOpTensor(
                    handle.raw(),
                    op_desc.0,
                    &alpha1 as *const f32 as *const c_void,
                    desc.desc,
                    x.device_ptr(stream).0 as *const c_void,
                    &alpha2 as *const f32 as *const c_void,
                    desc.desc,
                    x.device_ptr(stream).0 as *const c_void,
                    &beta as *const f32 as *const c_void,
                    desc.desc,
                    y.device_ptr_mut(stream).0 as *mut c_void,
                )
            })?;
            Ok(CudaStorage::BF16(y))
        }
        other => Err(BocchiError::BackendError(format!(
            "sqrt: unsupported dtype {other}"
        ))),
    }
}

// ---------------------------------------------------------------------------
// Scalar ops: mul_scalar, neg via cudnnScaleTensor
// ---------------------------------------------------------------------------

/// Multiply every element by a scalar via cuDNN.
///
/// `cudnnScaleTensor` is in-place (`y = alpha * y`), so we clone the
/// input first then scale the clone.
pub fn mul_scalar(
    handle: &CachedCudnnHandle,
    stream: &Arc<CudaStream>,
    a: &CudaStorage,
    scalar: f64,
    shape: &Shape,
    dtype: DType,
) -> Result<CudaStorage> {
    let n = shape.num_elements();
    let desc = get_flat_desc(dtype, n)?;
    let alpha = scalar as f32;

    // Clone input because ScaleTensor is in-place.
    let mut output = crate::memory::clone_storage(stream, a)?;

    match dtype {
        DType::F32 => {
            let out = output.as_f32_mut();
            check(unsafe {
                cudnn_sys::cudnnScaleTensor(
                    handle.raw(),
                    desc.desc,
                    out.device_ptr_mut(stream).0 as *mut c_void,
                    &alpha as *const f32 as *const c_void,
                )
            })?;
        }
        DType::F16 => {
            let out = output.as_f16_mut();
            check(unsafe {
                cudnn_sys::cudnnScaleTensor(
                    handle.raw(),
                    desc.desc,
                    out.device_ptr_mut(stream).0 as *mut c_void,
                    &alpha as *const f32 as *const c_void,
                )
            })?;
        }
        DType::BF16 => {
            let out = output.as_bf16_mut();
            check(unsafe {
                cudnn_sys::cudnnScaleTensor(
                    handle.raw(),
                    desc.desc,
                    out.device_ptr_mut(stream).0 as *mut c_void,
                    &alpha as *const f32 as *const c_void,
                )
            })?;
        }
        other => {
            return Err(BocchiError::BackendError(format!(
                "mul_scalar: unsupported dtype {other}"
            )));
        }
    }

    Ok(output)
}

// ---------------------------------------------------------------------------
// Softmax via cudnnSoftmaxForward
// ---------------------------------------------------------------------------

/// Softmax along a specific dimension via cuDNN.
///
/// Reshapes the tensor descriptor so that the target dimension maps to
/// the C dimension in NCHW format, then uses `CUDNN_SOFTMAX_MODE_CHANNEL`
/// to compute softmax over that dimension.
///
/// For a tensor with shape `[d0, d1, ..., dn]` and softmax dim `axis`:
///   - outer = product of dims before `axis`
///   - axis_size = dims[axis]
///   - inner = product of dims after `axis`
///   - Descriptor: N=outer, C=axis_size, H=inner, W=1
pub fn softmax(
    handle: &CachedCudnnHandle,
    stream: &Arc<CudaStream>,
    input: &CudaStorage,
    shape: &Shape,
    dtype: DType,
    dim: usize,
) -> Result<CudaStorage> {
    let dims = shape.dims();
    let outer: usize = dims[..dim].iter().product();
    let axis_size = dims[dim];
    let inner: usize = dims[dim + 1..].iter().product();

    // outer can be 0 only for empty tensors; axis_size=1 is a no-op but still valid.
    let outer = if outer == 0 { 1 } else { outer };
    let inner = if inner == 0 { 1 } else { inner };

    let n = shape.num_elements();
    let data_type = dtype_to_cudnn(dtype)?;

    // Create 4D descriptor: [outer, axis_size, inner, 1]
    let make_desc = || -> Result<TensorDesc> {
        let mut desc: cudnn_sys::cudnnTensorDescriptor_t = std::ptr::null_mut();
        check(unsafe { cudnn_sys::cudnnCreateTensorDescriptor(&mut desc) })?;
        let status = unsafe {
            cudnn_sys::cudnnSetTensor4dDescriptor(
                desc,
                cudnn_sys::cudnnTensorFormat_t::CUDNN_TENSOR_NCHW,
                data_type,
                outer as i32,
                axis_size as i32,
                inner as i32,
                1,
            )
        };
        if status != cudnn_sys::cudnnStatus_t::CUDNN_STATUS_SUCCESS {
            unsafe {
                cudnn_sys::cudnnDestroyTensorDescriptor(desc);
            }
            return Err(BocchiError::BackendError(format!(
                "cudnnSetTensor4dDescriptor (softmax) failed: {status:?}"
            )));
        }
        Ok(TensorDesc(desc))
    };

    let x_desc = make_desc()?;
    let y_desc = make_desc()?;

    let alpha: f32 = 1.0;
    let beta: f32 = 0.0;

    match dtype {
        DType::F32 => {
            let x = input.as_f32();
            let mut y = unsafe { stream.alloc::<f32>(n).map_err(driver_err)? };
            check(unsafe {
                cudnn_sys::cudnnSoftmaxForward(
                    handle.raw(),
                    cudnn_sys::cudnnSoftmaxAlgorithm_t::CUDNN_SOFTMAX_ACCURATE,
                    cudnn_sys::cudnnSoftmaxMode_t::CUDNN_SOFTMAX_MODE_CHANNEL,
                    &alpha as *const f32 as *const c_void,
                    x_desc.0,
                    x.device_ptr(stream).0 as *const c_void,
                    &beta as *const f32 as *const c_void,
                    y_desc.0,
                    y.device_ptr_mut(stream).0 as *mut c_void,
                )
            })?;
            Ok(CudaStorage::F32(y))
        }
        DType::F16 => {
            let x = input.as_f16();
            let mut y = unsafe { stream.alloc::<half::f16>(n).map_err(driver_err)? };
            check(unsafe {
                cudnn_sys::cudnnSoftmaxForward(
                    handle.raw(),
                    cudnn_sys::cudnnSoftmaxAlgorithm_t::CUDNN_SOFTMAX_ACCURATE,
                    cudnn_sys::cudnnSoftmaxMode_t::CUDNN_SOFTMAX_MODE_CHANNEL,
                    &alpha as *const f32 as *const c_void,
                    x_desc.0,
                    x.device_ptr(stream).0 as *const c_void,
                    &beta as *const f32 as *const c_void,
                    y_desc.0,
                    y.device_ptr_mut(stream).0 as *mut c_void,
                )
            })?;
            Ok(CudaStorage::F16(y))
        }
        DType::BF16 => {
            let x = input.as_bf16();
            let mut y = unsafe { stream.alloc::<half::bf16>(n).map_err(driver_err)? };
            check(unsafe {
                cudnn_sys::cudnnSoftmaxForward(
                    handle.raw(),
                    cudnn_sys::cudnnSoftmaxAlgorithm_t::CUDNN_SOFTMAX_ACCURATE,
                    cudnn_sys::cudnnSoftmaxMode_t::CUDNN_SOFTMAX_MODE_CHANNEL,
                    &alpha as *const f32 as *const c_void,
                    x_desc.0,
                    x.device_ptr(stream).0 as *const c_void,
                    &beta as *const f32 as *const c_void,
                    y_desc.0,
                    y.device_ptr_mut(stream).0 as *mut c_void,
                )
            })?;
            Ok(CudaStorage::BF16(y))
        }
        other => Err(BocchiError::BackendError(format!(
            "softmax: unsupported dtype {other}"
        ))),
    }
}

// ---------------------------------------------------------------------------
// Broadcast add via cudnnAddTensor
// ---------------------------------------------------------------------------

/// RAII wrapper for `cudnnTensorDescriptor_t` with custom 4D shape.
struct TensorDesc4D(cudnn_sys::cudnnTensorDescriptor_t);

impl TensorDesc4D {
    /// Create a 4D tensor descriptor with shape `[n, c, h, w]` in NCHW format.
    fn new(dtype: DType, n: i32, c: i32, h: i32, w: i32) -> Result<Self> {
        let mut desc: cudnn_sys::cudnnTensorDescriptor_t = std::ptr::null_mut();
        check(unsafe { cudnn_sys::cudnnCreateTensorDescriptor(&mut desc) })?;

        let data_type = dtype_to_cudnn(dtype)?;

        let status = unsafe {
            cudnn_sys::cudnnSetTensor4dDescriptor(
                desc,
                cudnn_sys::cudnnTensorFormat_t::CUDNN_TENSOR_NCHW,
                data_type,
                n,
                c,
                h,
                w,
            )
        };
        if status != cudnn_sys::cudnnStatus_t::CUDNN_STATUS_SUCCESS {
            unsafe {
                cudnn_sys::cudnnDestroyTensorDescriptor(desc);
            }
            return Err(BocchiError::BackendError(format!(
                "cudnnSetTensor4dDescriptor (broadcast_add) failed: {status:?}"
            )));
        }

        Ok(Self(desc))
    }
}

impl Drop for TensorDesc4D {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe {
                cudnn_sys::cudnnDestroyTensorDescriptor(self.0);
            }
        }
    }
}

/// Broadcast add via `cudnnAddTensor`: `output = x + bias` with broadcasting.
///
/// Supports:
/// - 4D: `[N,C,H,W] + [N,C,1,1]` or `[N,C,H,W] + [1,C,1,1]`
/// - 2D: `[M,N] + [N]` (mapped to `[1,1,M,N] + [1,1,1,N]`)
/// - 3D: `[B,M,N] + [N]` (mapped to `[B,1,M,N] + [1,1,1,N]`)
///
/// `cudnnAddTensor` computes `C = alpha * A + beta * C` in-place on C,
/// so we clone `x` into `output` first.
pub fn broadcast_add(
    handle: &CachedCudnnHandle,
    stream: &Arc<CudaStream>,
    x: &CudaStorage,
    x_shape: &Shape,
    bias: &CudaStorage,
    bias_shape: &Shape,
    dtype: DType,
) -> Result<CudaStorage> {
    let x_dims = x_shape.dims();
    let bias_dims = bias_shape.dims();

    // Map shapes to 4D for cuDNN
    let (x_n, x_c, x_h, x_w) = match x_dims.len() {
        4 => (x_dims[0] as i32, x_dims[1] as i32, x_dims[2] as i32, x_dims[3] as i32),
        2 => (1i32, 1i32, x_dims[0] as i32, x_dims[1] as i32),
        3 => (x_dims[0] as i32, 1i32, x_dims[1] as i32, x_dims[2] as i32),
        _ => {
            return Err(BocchiError::BackendError(format!(
                "broadcast_add: unsupported x rank {}",
                x_dims.len()
            )));
        }
    };

    let (b_n, b_c, b_h, b_w) = match (x_dims.len(), bias_dims.len()) {
        (4, 4) => (bias_dims[0] as i32, bias_dims[1] as i32, bias_dims[2] as i32, bias_dims[3] as i32),
        (2, 1) => (1i32, 1i32, 1i32, bias_dims[0] as i32),
        (3, 1) => (1i32, 1i32, 1i32, bias_dims[0] as i32),
        (3, 3) => (bias_dims[0] as i32, 1i32, bias_dims[1] as i32, bias_dims[2] as i32),
        (2, 2) => (1i32, 1i32, bias_dims[0] as i32, bias_dims[1] as i32),
        _ => {
            return Err(BocchiError::BackendError(format!(
                "broadcast_add: unsupported shape combination x={:?} bias={:?}",
                x_dims, bias_dims
            )));
        }
    };

    let x_desc = TensorDesc4D::new(dtype, x_n, x_c, x_h, x_w)?;
    let bias_desc = TensorDesc4D::new(dtype, b_n, b_c, b_h, b_w)?;

    let alpha: f32 = 1.0;
    let beta: f32 = 1.0; // add to existing output

    // Clone x into output (cudnnAddTensor is in-place on C)
    let mut output = crate::memory::clone_storage(stream, x)?;

    match dtype {
        DType::F32 => {
            let bias_data = bias.as_f32();
            let out = output.as_f32_mut();
            check(unsafe {
                cudnn_sys::cudnnAddTensor(
                    handle.raw(),
                    &alpha as *const f32 as *const c_void,
                    bias_desc.0,
                    bias_data.device_ptr(stream).0 as *const c_void,
                    &beta as *const f32 as *const c_void,
                    x_desc.0,
                    out.device_ptr_mut(stream).0 as *mut c_void,
                )
            })?;
        }
        DType::F16 => {
            let bias_data = bias.as_f16();
            let out = output.as_f16_mut();
            check(unsafe {
                cudnn_sys::cudnnAddTensor(
                    handle.raw(),
                    &alpha as *const f32 as *const c_void,
                    bias_desc.0,
                    bias_data.device_ptr(stream).0 as *const c_void,
                    &beta as *const f32 as *const c_void,
                    x_desc.0,
                    out.device_ptr_mut(stream).0 as *mut c_void,
                )
            })?;
        }
        DType::BF16 => {
            let bias_data = bias.as_bf16();
            let out = output.as_bf16_mut();
            check(unsafe {
                cudnn_sys::cudnnAddTensor(
                    handle.raw(),
                    &alpha as *const f32 as *const c_void,
                    bias_desc.0,
                    bias_data.device_ptr(stream).0 as *const c_void,
                    &beta as *const f32 as *const c_void,
                    x_desc.0,
                    out.device_ptr_mut(stream).0 as *mut c_void,
                )
            })?;
        }
        other => {
            return Err(BocchiError::BackendError(format!(
                "broadcast_add: unsupported dtype {other}"
            )));
        }
    }

    Ok(output)
}

/// Negate every element via cuDNN: `y = -x`.
///
/// Implemented as `cudnnScaleTensor` with `alpha = -1.0`.
pub fn neg(
    handle: &CachedCudnnHandle,
    stream: &Arc<CudaStream>,
    a: &CudaStorage,
    shape: &Shape,
    dtype: DType,
) -> Result<CudaStorage> {
    mul_scalar(handle, stream, a, -1.0, shape, dtype)
}
