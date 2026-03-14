//! cuDNN-based 2D convolution with f32/f16/bf16 support.
//!
//! Uses the raw `cudnn_sys` API to support all three data types with
//! mixed-precision compute (always f32). Tensor cores are enabled
//! automatically for f16/bf16.
//!
//! Bias is added in-place via `cudnnAddTensor`, avoiding the previous
//! GPU→CPU→GPU round-trip.
//!
//! Descriptor + algorithm caching: the ~15 unique conv shapes in SD1.5 are
//! cached so that the 2200+ calls per inference reuse pre-built cuDNN
//! descriptors and pre-selected algorithms, saving ~100-200μs per call.

use std::collections::HashMap;
use std::os::raw::c_void;
use std::sync::{Arc, Mutex};

use bocchi_core::{BocchiError, Conv2dConfig, DType, Result, Shape};
use cudarc::cudnn::sys as cudnn_sys;
use cudarc::driver::{CudaStream, DevicePtr, DevicePtrMut};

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
            "cuDNN conv error: {status:?}"
        )))
    } else {
        Ok(())
    }
}

/// Map `DType` to `cudnnDataType_t`.
fn dtype_to_cudnn(dtype: DType) -> Result<cudnn_sys::cudnnDataType_t> {
    match dtype {
        DType::F32 => Ok(cudnn_sys::cudnnDataType_t::CUDNN_DATA_FLOAT),
        DType::F16 => Ok(cudnn_sys::cudnnDataType_t::CUDNN_DATA_HALF),
        DType::BF16 => Ok(cudnn_sys::cudnnDataType_t::CUDNN_DATA_BFLOAT16),
        other => Err(BocchiError::BackendError(format!(
            "conv2d: unsupported dtype {other}"
        ))),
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
// Conv plan cache
// ---------------------------------------------------------------------------

/// Cache key capturing everything that affects the cuDNN conv plan.
#[derive(Hash, Eq, PartialEq, Clone)]
struct ConvCacheKey {
    // Input shape [N, C_in, H, W]
    n: i32,
    c_in: i32,
    h_in: i32,
    w_in: i32,
    // Weight shape [C_out, C_in/groups, kH, kW]
    c_out: i32,
    c_per_group: i32,
    kh: i32,
    kw: i32,
    // Conv config
    stride_h: i32,
    stride_w: i32,
    pad_h: i32,
    pad_w: i32,
    dil_h: i32,
    dil_w: i32,
    groups: i32,
    // Data type
    dtype: i32, // 0=f32, 1=f16, 2=bf16
}

/// Cached cuDNN descriptors and selected algorithm for a conv shape.
///
/// Descriptors are created once and reused across all calls with the same
/// shape. They are destroyed when the `CachedConvPlan` is dropped (process
/// exit, since the cache is `lazy_static`).
struct CachedConvPlan {
    x_desc: cudnn_sys::cudnnTensorDescriptor_t,
    w_desc: cudnn_sys::cudnnFilterDescriptor_t,
    conv_desc: cudnn_sys::cudnnConvolutionDescriptor_t,
    y_desc: cudnn_sys::cudnnTensorDescriptor_t,
    bias_desc: cudnn_sys::cudnnTensorDescriptor_t, // [1, C_out, 1, 1] for cudnnAddTensor
    algo: cudnn_sys::cudnnConvolutionFwdAlgo_t,
    workspace_size: usize,
    // Output shape
    h_out: usize,
    w_out: usize,
}

impl Drop for CachedConvPlan {
    fn drop(&mut self) {
        unsafe {
            cudnn_sys::cudnnDestroyTensorDescriptor(self.x_desc);
            cudnn_sys::cudnnDestroyTensorDescriptor(self.y_desc);
            cudnn_sys::cudnnDestroyTensorDescriptor(self.bias_desc);
            cudnn_sys::cudnnDestroyFilterDescriptor(self.w_desc);
            cudnn_sys::cudnnDestroyConvolutionDescriptor(self.conv_desc);
        }
    }
}

// cuDNN descriptors are not thread-safe across different handles, but we use
// a single handle + single stream, so sharing cached descriptors is safe.
unsafe impl Send for CachedConvPlan {}
unsafe impl Sync for CachedConvPlan {}

lazy_static::lazy_static! {
    static ref CONV_CACHE: Mutex<HashMap<ConvCacheKey, Arc<CachedConvPlan>>> =
        Mutex::new(HashMap::new());
}

/// Build (or retrieve from cache) the conv plan for the given shapes/config.
fn get_or_create_plan(
    handle: cudnn_sys::cudnnHandle_t,
    key: &ConvCacheKey,
    dtype: DType,
) -> Result<Arc<CachedConvPlan>> {
    // Fast path: check cache
    {
        let cache = CONV_CACHE.lock().unwrap();
        if let Some(plan) = cache.get(key) {
            return Ok(Arc::clone(plan));
        }
    }

    // Slow path: create descriptors and select algorithm
    let data_type = dtype_to_cudnn(dtype)?;

    // --- x_desc ---
    let x_desc = {
        let mut desc: cudnn_sys::cudnnTensorDescriptor_t = std::ptr::null_mut();
        check(unsafe { cudnn_sys::cudnnCreateTensorDescriptor(&mut desc) })?;
        let status = unsafe {
            cudnn_sys::cudnnSetTensor4dDescriptor(
                desc,
                cudnn_sys::cudnnTensorFormat_t::CUDNN_TENSOR_NCHW,
                data_type,
                key.n,
                key.c_in,
                key.h_in,
                key.w_in,
            )
        };
        if status != cudnn_sys::cudnnStatus_t::CUDNN_STATUS_SUCCESS {
            unsafe { cudnn_sys::cudnnDestroyTensorDescriptor(desc) };
            return Err(BocchiError::BackendError(format!(
                "cudnnSetTensor4dDescriptor (x) failed: {status:?}"
            )));
        }
        desc
    };

    // --- w_desc ---
    let w_desc = {
        let mut desc: cudnn_sys::cudnnFilterDescriptor_t = std::ptr::null_mut();
        check(unsafe { cudnn_sys::cudnnCreateFilterDescriptor(&mut desc) })?;
        let status = unsafe {
            cudnn_sys::cudnnSetFilter4dDescriptor(
                desc,
                data_type,
                cudnn_sys::cudnnTensorFormat_t::CUDNN_TENSOR_NCHW,
                key.c_out,
                key.c_per_group,
                key.kh,
                key.kw,
            )
        };
        if status != cudnn_sys::cudnnStatus_t::CUDNN_STATUS_SUCCESS {
            unsafe { cudnn_sys::cudnnDestroyFilterDescriptor(desc) };
            return Err(BocchiError::BackendError(format!(
                "cudnnSetFilter4dDescriptor failed: {status:?}"
            )));
        }
        desc
    };

    // --- conv_desc ---
    let conv_desc = {
        let mut desc: cudnn_sys::cudnnConvolutionDescriptor_t = std::ptr::null_mut();
        check(unsafe { cudnn_sys::cudnnCreateConvolutionDescriptor(&mut desc) })?;

        // Compute type is ALWAYS f32 for mixed-precision correctness.
        let status = unsafe {
            cudnn_sys::cudnnSetConvolution2dDescriptor(
                desc,
                key.pad_h,
                key.pad_w,
                key.stride_h,
                key.stride_w,
                key.dil_h,
                key.dil_w,
                cudnn_sys::cudnnConvolutionMode_t::CUDNN_CROSS_CORRELATION,
                cudnn_sys::cudnnDataType_t::CUDNN_DATA_FLOAT,
            )
        };
        if status != cudnn_sys::cudnnStatus_t::CUDNN_STATUS_SUCCESS {
            unsafe { cudnn_sys::cudnnDestroyConvolutionDescriptor(desc) };
            return Err(BocchiError::BackendError(format!(
                "cudnnSetConvolution2dDescriptor failed: {status:?}"
            )));
        }

        // Enable tensor cores for bf16/f16
        if dtype != DType::F32 {
            let math_status = unsafe {
                cudnn_sys::cudnnSetConvolutionMathType(
                    desc,
                    cudnn_sys::cudnnMathType_t::CUDNN_TENSOR_OP_MATH,
                )
            };
            if math_status != cudnn_sys::cudnnStatus_t::CUDNN_STATUS_SUCCESS {
                unsafe { cudnn_sys::cudnnDestroyConvolutionDescriptor(desc) };
                return Err(BocchiError::BackendError(format!(
                    "cudnnSetConvolutionMathType failed: {math_status:?}"
                )));
            }
        }

        // Set group count if > 1
        if key.groups > 1 {
            let g_status = unsafe {
                cudnn_sys::cudnnSetConvolutionGroupCount(desc, key.groups)
            };
            if g_status != cudnn_sys::cudnnStatus_t::CUDNN_STATUS_SUCCESS {
                unsafe { cudnn_sys::cudnnDestroyConvolutionDescriptor(desc) };
                return Err(BocchiError::BackendError(format!(
                    "cudnnSetConvolutionGroupCount failed: {g_status:?}"
                )));
            }
        }

        desc
    };

    // Compute output spatial dimensions
    let h_out = ((key.h_in + 2 * key.pad_h - key.dil_h * (key.kh - 1) - 1) / key.stride_h + 1)
        as usize;
    let w_out = ((key.w_in + 2 * key.pad_w - key.dil_w * (key.kw - 1) - 1) / key.stride_w + 1)
        as usize;

    // --- y_desc ---
    let y_desc = {
        let mut desc: cudnn_sys::cudnnTensorDescriptor_t = std::ptr::null_mut();
        check(unsafe { cudnn_sys::cudnnCreateTensorDescriptor(&mut desc) })?;
        let status = unsafe {
            cudnn_sys::cudnnSetTensor4dDescriptor(
                desc,
                cudnn_sys::cudnnTensorFormat_t::CUDNN_TENSOR_NCHW,
                data_type,
                key.n,
                key.c_out,
                h_out as i32,
                w_out as i32,
            )
        };
        if status != cudnn_sys::cudnnStatus_t::CUDNN_STATUS_SUCCESS {
            unsafe { cudnn_sys::cudnnDestroyTensorDescriptor(desc) };
            return Err(BocchiError::BackendError(format!(
                "cudnnSetTensor4dDescriptor (y) failed: {status:?}"
            )));
        }
        desc
    };

    // --- bias_desc [1, C_out, 1, 1] ---
    let bias_desc = {
        let mut desc: cudnn_sys::cudnnTensorDescriptor_t = std::ptr::null_mut();
        check(unsafe { cudnn_sys::cudnnCreateTensorDescriptor(&mut desc) })?;
        let status = unsafe {
            cudnn_sys::cudnnSetTensor4dDescriptor(
                desc,
                cudnn_sys::cudnnTensorFormat_t::CUDNN_TENSOR_NCHW,
                data_type,
                1,
                key.c_out,
                1,
                1,
            )
        };
        if status != cudnn_sys::cudnnStatus_t::CUDNN_STATUS_SUCCESS {
            unsafe { cudnn_sys::cudnnDestroyTensorDescriptor(desc) };
            return Err(BocchiError::BackendError(format!(
                "cudnnSetTensor4dDescriptor (bias) failed: {status:?}"
            )));
        }
        desc
    };

    // --- Algorithm selection ---
    let algo = {
        let mut perf_results = [cudnn_sys::cudnnConvolutionFwdAlgoPerf_t {
            algo: cudnn_sys::cudnnConvolutionFwdAlgo_t::CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM,
            status: cudnn_sys::cudnnStatus_t::CUDNN_STATUS_SUCCESS,
            time: 0.0,
            memory: 0,
            determinism: cudnn_sys::cudnnDeterminism_t::CUDNN_NON_DETERMINISTIC,
            mathType: cudnn_sys::cudnnMathType_t::CUDNN_DEFAULT_MATH,
            reserved: [0i32; 3],
        }; 8];
        let mut returned_count: i32 = 0;
        check(unsafe {
            cudnn_sys::cudnnGetConvolutionForwardAlgorithm_v7(
                handle,
                x_desc,
                w_desc,
                conv_desc,
                y_desc,
                8,
                &mut returned_count,
                perf_results.as_mut_ptr(),
            )
        })?;
        // Pick the fastest algo that succeeded
        let mut best =
            cudnn_sys::cudnnConvolutionFwdAlgo_t::CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM;
        for i in 0..returned_count as usize {
            if perf_results[i].status == cudnn_sys::cudnnStatus_t::CUDNN_STATUS_SUCCESS {
                best = perf_results[i].algo;
                break;
            }
        }
        best
    };

    // --- Workspace size ---
    let mut workspace_size: usize = 0;
    check(unsafe {
        cudnn_sys::cudnnGetConvolutionForwardWorkspaceSize(
            handle,
            x_desc,
            w_desc,
            conv_desc,
            y_desc,
            algo,
            &mut workspace_size,
        )
    })?;

    let plan = Arc::new(CachedConvPlan {
        x_desc,
        w_desc,
        conv_desc,
        y_desc,
        bias_desc,
        algo,
        workspace_size,
        h_out,
        w_out,
    });

    // Store in cache
    {
        let mut cache = CONV_CACHE.lock().unwrap();
        cache.insert(key.clone(), Arc::clone(&plan));
    }

    Ok(plan)
}

// ---------------------------------------------------------------------------
// Main conv2d entry point
// ---------------------------------------------------------------------------

/// 2D convolution using cuDNN raw API. Supports f32, f16, and bf16.
///
/// * `input_shape`: [N, C_in, H, W] (NCHW)
/// * `weight_shape`: [C_out, C_in/groups, kH, kW]
/// * `bias`: optional [C_out]
///
/// Uses a process-lifetime cache of cuDNN descriptors and algorithms keyed
/// by (input shape, weight shape, conv config, dtype).  Only the output
/// buffer and workspace are allocated per call.
pub fn conv2d(
    cudnn_handle: &CachedCudnnHandle,
    stream: &Arc<CudaStream>,
    input: &CudaStorage,
    input_shape: &Shape,
    weight: &CudaStorage,
    weight_shape: &Shape,
    bias: Option<&CudaStorage>,
    cfg: &Conv2dConfig,
    dtype: DType,
) -> Result<CudaStorage> {
    let in_dims = input_shape.dims();
    let w_dims = weight_shape.dims();
    if in_dims.len() != 4 || w_dims.len() != 4 {
        return Err(BocchiError::InvalidShape(
            "conv2d requires 4-D input and weight".into(),
        ));
    }

    let (n, c_in, h_in, w_in) = (in_dims[0], in_dims[1], in_dims[2], in_dims[3]);
    let (c_out, c_per_group, kh, kw) = (w_dims[0], w_dims[1], w_dims[2], w_dims[3]);

    let [stride_h, stride_w] = cfg.stride;
    let [pad_h, pad_w] = cfg.padding;
    let [dil_h, dil_w] = cfg.dilation;

    let handle = cudnn_handle.raw();

    // Build cache key
    let key = ConvCacheKey {
        n: n as i32,
        c_in: c_in as i32,
        h_in: h_in as i32,
        w_in: w_in as i32,
        c_out: c_out as i32,
        c_per_group: c_per_group as i32,
        kh: kh as i32,
        kw: kw as i32,
        stride_h: stride_h as i32,
        stride_w: stride_w as i32,
        pad_h: pad_h as i32,
        pad_w: pad_w as i32,
        dil_h: dil_h as i32,
        dil_w: dil_w as i32,
        groups: cfg.groups as i32,
        dtype: dtype_to_int(dtype),
    };

    // Get or create the cached plan (descriptors + algo)
    let plan = get_or_create_plan(handle, &key, dtype)?;

    // Allocate workspace
    let mut workspace = stream
        .alloc_zeros::<u8>(plan.workspace_size.max(1))
        .map_err(driver_err)?;

    // Alpha/beta are ALWAYS f32 regardless of data dtype.
    let alpha: f32 = 1.0;
    let beta: f32 = 0.0;

    let out_elems = n * c_out * plan.h_out * plan.w_out;

    let output = match dtype {
        DType::F32 => {
            let x = input.as_f32();
            let w = weight.as_f32();
            let mut y = stream.alloc_zeros::<f32>(out_elems).map_err(driver_err)?;

            check(unsafe {
                cudnn_sys::cudnnConvolutionForward(
                    handle,
                    &alpha as *const f32 as *const c_void,
                    plan.x_desc,
                    x.device_ptr(stream).0 as *const c_void,
                    plan.w_desc,
                    w.device_ptr(stream).0 as *const c_void,
                    plan.conv_desc,
                    plan.algo,
                    workspace.device_ptr_mut(stream).0 as *mut c_void,
                    plan.workspace_size,
                    &beta as *const f32 as *const c_void,
                    plan.y_desc,
                    y.device_ptr_mut(stream).0 as *mut c_void,
                )
            })?;

            // Bias via cudnnAddTensor (in-place on y)
            if let Some(bias_storage) = bias {
                add_bias_cudnn(handle, bias_storage, &plan, &mut y, stream)?;
            }

            CudaStorage::F32(y)
        }
        DType::F16 => {
            let x = input.as_f16();
            let w = weight.as_f16();
            let mut y = stream
                .alloc_zeros::<half::f16>(out_elems)
                .map_err(driver_err)?;

            check(unsafe {
                cudnn_sys::cudnnConvolutionForward(
                    handle,
                    &alpha as *const f32 as *const c_void,
                    plan.x_desc,
                    x.device_ptr(stream).0 as *const c_void,
                    plan.w_desc,
                    w.device_ptr(stream).0 as *const c_void,
                    plan.conv_desc,
                    plan.algo,
                    workspace.device_ptr_mut(stream).0 as *mut c_void,
                    plan.workspace_size,
                    &beta as *const f32 as *const c_void,
                    plan.y_desc,
                    y.device_ptr_mut(stream).0 as *mut c_void,
                )
            })?;

            if let Some(bias_storage) = bias {
                add_bias_cudnn(handle, bias_storage, &plan, &mut y, stream)?;
            }

            CudaStorage::F16(y)
        }
        DType::BF16 => {
            let x = input.as_bf16();
            let w = weight.as_bf16();
            let mut y = stream
                .alloc_zeros::<half::bf16>(out_elems)
                .map_err(driver_err)?;

            check(unsafe {
                cudnn_sys::cudnnConvolutionForward(
                    handle,
                    &alpha as *const f32 as *const c_void,
                    plan.x_desc,
                    x.device_ptr(stream).0 as *const c_void,
                    plan.w_desc,
                    w.device_ptr(stream).0 as *const c_void,
                    plan.conv_desc,
                    plan.algo,
                    workspace.device_ptr_mut(stream).0 as *mut c_void,
                    plan.workspace_size,
                    &beta as *const f32 as *const c_void,
                    plan.y_desc,
                    y.device_ptr_mut(stream).0 as *mut c_void,
                )
            })?;

            if let Some(bias_storage) = bias {
                add_bias_cudnn(handle, bias_storage, &plan, &mut y, stream)?;
            }

            CudaStorage::BF16(y)
        }
        other => {
            return Err(BocchiError::BackendError(format!(
                "conv2d: unsupported dtype {other}"
            )));
        }
    };

    Ok(output)
}

// ---------------------------------------------------------------------------
// Bias addition via cudnnAddTensor
// ---------------------------------------------------------------------------

/// Add bias [C_out] to output [N, C_out, H, W] in-place via `cudnnAddTensor`.
///
/// Uses the cached `bias_desc` and `y_desc` from the conv plan.
///
/// `cudnnAddTensor` computes: `C = alpha * A + beta * C`
/// With alpha=1, beta=1, and A shaped as [1, C_out, 1, 1], this broadcasts
/// the bias across all (N, H, W) positions.
fn add_bias_cudnn<T>(
    handle: cudnn_sys::cudnnHandle_t,
    bias: &CudaStorage,
    plan: &CachedConvPlan,
    y: &mut cudarc::driver::CudaSlice<T>,
    stream: &Arc<CudaStream>,
) -> Result<()>
where
    T: cudarc::driver::DeviceRepr,
{
    let alpha_bias: f32 = 1.0;
    let beta_bias: f32 = 1.0; // add to existing output

    // Extract bias device pointer (type-erased to *const c_void)
    let bias_ptr: *const c_void = match bias {
        CudaStorage::F32(s) => s.device_ptr(stream).0 as *const c_void,
        CudaStorage::F16(s) => s.device_ptr(stream).0 as *const c_void,
        CudaStorage::BF16(s) => s.device_ptr(stream).0 as *const c_void,
    };

    check(unsafe {
        cudnn_sys::cudnnAddTensor(
            handle,
            &alpha_bias as *const f32 as *const c_void,
            plan.bias_desc,
            bias_ptr,
            &beta_bias as *const f32 as *const c_void,
            plan.y_desc,
            y.device_ptr_mut(stream).0 as *mut c_void,
        )
    })?;

    Ok(())
}
