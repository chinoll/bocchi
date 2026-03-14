//! cuDNN-based 2D convolution with f32/f16/bf16 support.
//!
//! Uses the raw `cudnn_sys` API to support all three data types with
//! mixed-precision compute (always f32). Tensor cores are enabled
//! automatically for f16/bf16.
//!
//! Bias is added in-place via `cudnnAddTensor`, avoiding the previous
//! GPU→CPU→GPU round-trip.

use std::os::raw::c_void;
use std::sync::Arc;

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

// ---------------------------------------------------------------------------
// RAII descriptor wrappers
// ---------------------------------------------------------------------------

/// RAII wrapper for `cudnnTensorDescriptor_t`.
struct TensorDesc(cudnn_sys::cudnnTensorDescriptor_t);

impl TensorDesc {
    fn new_4d(
        dtype: cudnn_sys::cudnnDataType_t,
        n: i32,
        c: i32,
        h: i32,
        w: i32,
    ) -> Result<Self> {
        let mut desc: cudnn_sys::cudnnTensorDescriptor_t = std::ptr::null_mut();
        check(unsafe { cudnn_sys::cudnnCreateTensorDescriptor(&mut desc) })?;
        let status = unsafe {
            cudnn_sys::cudnnSetTensor4dDescriptor(
                desc,
                cudnn_sys::cudnnTensorFormat_t::CUDNN_TENSOR_NCHW,
                dtype,
                n,
                c,
                h,
                w,
            )
        };
        if status != cudnn_sys::cudnnStatus_t::CUDNN_STATUS_SUCCESS {
            unsafe { cudnn_sys::cudnnDestroyTensorDescriptor(desc) };
            return Err(BocchiError::BackendError(format!(
                "cudnnSetTensor4dDescriptor failed: {status:?}"
            )));
        }
        Ok(Self(desc))
    }
}

impl Drop for TensorDesc {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { cudnn_sys::cudnnDestroyTensorDescriptor(self.0) };
        }
    }
}

/// RAII wrapper for `cudnnFilterDescriptor_t`.
struct FilterDesc(cudnn_sys::cudnnFilterDescriptor_t);

impl FilterDesc {
    fn new_4d(
        dtype: cudnn_sys::cudnnDataType_t,
        c_out: i32,
        c_per_group: i32,
        kh: i32,
        kw: i32,
    ) -> Result<Self> {
        let mut desc: cudnn_sys::cudnnFilterDescriptor_t = std::ptr::null_mut();
        check(unsafe { cudnn_sys::cudnnCreateFilterDescriptor(&mut desc) })?;
        let status = unsafe {
            cudnn_sys::cudnnSetFilter4dDescriptor(
                desc,
                dtype,
                cudnn_sys::cudnnTensorFormat_t::CUDNN_TENSOR_NCHW,
                c_out,
                c_per_group,
                kh,
                kw,
            )
        };
        if status != cudnn_sys::cudnnStatus_t::CUDNN_STATUS_SUCCESS {
            unsafe { cudnn_sys::cudnnDestroyFilterDescriptor(desc) };
            return Err(BocchiError::BackendError(format!(
                "cudnnSetFilter4dDescriptor failed: {status:?}"
            )));
        }
        Ok(Self(desc))
    }
}

impl Drop for FilterDesc {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { cudnn_sys::cudnnDestroyFilterDescriptor(self.0) };
        }
    }
}

/// RAII wrapper for `cudnnConvolutionDescriptor_t`.
struct ConvDesc(cudnn_sys::cudnnConvolutionDescriptor_t);

impl ConvDesc {
    fn new(
        pad_h: i32,
        pad_w: i32,
        stride_h: i32,
        stride_w: i32,
        dil_h: i32,
        dil_w: i32,
        groups: usize,
        dtype: DType,
    ) -> Result<Self> {
        let mut desc: cudnn_sys::cudnnConvolutionDescriptor_t = std::ptr::null_mut();
        check(unsafe { cudnn_sys::cudnnCreateConvolutionDescriptor(&mut desc) })?;

        // Compute type is ALWAYS f32 for mixed-precision correctness.
        let status = unsafe {
            cudnn_sys::cudnnSetConvolution2dDescriptor(
                desc,
                pad_h,
                pad_w,
                stride_h,
                stride_w,
                dil_h,
                dil_w,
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
        if groups > 1 {
            let g_status = unsafe {
                cudnn_sys::cudnnSetConvolutionGroupCount(desc, groups as i32)
            };
            if g_status != cudnn_sys::cudnnStatus_t::CUDNN_STATUS_SUCCESS {
                unsafe { cudnn_sys::cudnnDestroyConvolutionDescriptor(desc) };
                return Err(BocchiError::BackendError(format!(
                    "cudnnSetConvolutionGroupCount failed: {g_status:?}"
                )));
            }
        }

        Ok(Self(desc))
    }
}

impl Drop for ConvDesc {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { cudnn_sys::cudnnDestroyConvolutionDescriptor(self.0) };
        }
    }
}

// ---------------------------------------------------------------------------
// Main conv2d entry point
// ---------------------------------------------------------------------------

/// 2D convolution using cuDNN raw API. Supports f32, f16, and bf16.
///
/// * `input_shape`: [N, C_in, H, W] (NCHW)
/// * `weight_shape`: [C_out, C_in/groups, kH, kW]
/// * `bias`: optional [C_out]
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

    // Compute output spatial dimensions
    let h_out = (h_in + 2 * pad_h - dil_h * (kh - 1) - 1) / stride_h + 1;
    let w_out = (w_in + 2 * pad_w - dil_w * (kw - 1) - 1) / stride_w + 1;

    let data_type = dtype_to_cudnn(dtype)?;
    let handle = cudnn_handle.raw();

    // --- Descriptors (RAII, cleaned up on drop) ---

    let x_desc = TensorDesc::new_4d(
        data_type,
        n as i32,
        c_in as i32,
        h_in as i32,
        w_in as i32,
    )?;

    let w_desc = FilterDesc::new_4d(
        data_type,
        c_out as i32,
        c_per_group as i32,
        kh as i32,
        kw as i32,
    )?;

    let conv_desc = ConvDesc::new(
        pad_h as i32,
        pad_w as i32,
        stride_h as i32,
        stride_w as i32,
        dil_h as i32,
        dil_w as i32,
        cfg.groups,
        dtype,
    )?;

    let y_desc = TensorDesc::new_4d(
        data_type,
        n as i32,
        c_out as i32,
        h_out as i32,
        w_out as i32,
    )?;

    // --- Algorithm selection (auto-tune) and workspace ---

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
                x_desc.0,
                w_desc.0,
                conv_desc.0,
                y_desc.0,
                8,
                &mut returned_count,
                perf_results.as_mut_ptr(),
            )
        })?;
        // Pick the fastest algo that succeeded
        let mut best = cudnn_sys::cudnnConvolutionFwdAlgo_t::CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM;
        for i in 0..returned_count as usize {
            if perf_results[i].status == cudnn_sys::cudnnStatus_t::CUDNN_STATUS_SUCCESS {
                best = perf_results[i].algo;
                break;
            }
        }
        best
    };

    let mut ws_size: usize = 0;
    check(unsafe {
        cudnn_sys::cudnnGetConvolutionForwardWorkspaceSize(
            handle,
            x_desc.0,
            w_desc.0,
            conv_desc.0,
            y_desc.0,
            algo,
            &mut ws_size,
        )
    })?;

    let mut workspace = stream
        .alloc_zeros::<u8>(ws_size.max(1))
        .map_err(driver_err)?;

    // Alpha/beta are ALWAYS f32 regardless of data dtype.
    let alpha: f32 = 1.0;
    let beta: f32 = 0.0;

    // --- Dispatch by dtype: allocate output, extract pointers, launch ---

    let out_elems = n * c_out * h_out * w_out;

    let output = match dtype {
        DType::F32 => {
            let x = input.as_f32();
            let w = weight.as_f32();
            let mut y = stream.alloc_zeros::<f32>(out_elems).map_err(driver_err)?;

            check(unsafe {
                cudnn_sys::cudnnConvolutionForward(
                    handle,
                    &alpha as *const f32 as *const c_void,
                    x_desc.0,
                    x.device_ptr(stream).0 as *const c_void,
                    w_desc.0,
                    w.device_ptr(stream).0 as *const c_void,
                    conv_desc.0,
                    algo,
                    workspace.device_ptr_mut(stream).0 as *mut c_void,
                    ws_size,
                    &beta as *const f32 as *const c_void,
                    y_desc.0,
                    y.device_ptr_mut(stream).0 as *mut c_void,
                )
            })?;

            // Bias via cudnnAddTensor (in-place on y)
            if let Some(bias_storage) = bias {
                add_bias_cudnn(handle, data_type, c_out, bias_storage, &y_desc, &mut y, stream)?;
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
                    x_desc.0,
                    x.device_ptr(stream).0 as *const c_void,
                    w_desc.0,
                    w.device_ptr(stream).0 as *const c_void,
                    conv_desc.0,
                    algo,
                    workspace.device_ptr_mut(stream).0 as *mut c_void,
                    ws_size,
                    &beta as *const f32 as *const c_void,
                    y_desc.0,
                    y.device_ptr_mut(stream).0 as *mut c_void,
                )
            })?;

            if let Some(bias_storage) = bias {
                add_bias_cudnn(handle, data_type, c_out, bias_storage, &y_desc, &mut y, stream)?;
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
                    x_desc.0,
                    x.device_ptr(stream).0 as *const c_void,
                    w_desc.0,
                    w.device_ptr(stream).0 as *const c_void,
                    conv_desc.0,
                    algo,
                    workspace.device_ptr_mut(stream).0 as *mut c_void,
                    ws_size,
                    &beta as *const f32 as *const c_void,
                    y_desc.0,
                    y.device_ptr_mut(stream).0 as *mut c_void,
                )
            })?;

            if let Some(bias_storage) = bias {
                add_bias_cudnn(handle, data_type, c_out, bias_storage, &y_desc, &mut y, stream)?;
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
/// `cudnnAddTensor` computes: `C = alpha * A + beta * C`
/// With alpha=1, beta=1, and A shaped as [1, C_out, 1, 1], this broadcasts
/// the bias across all (N, H, W) positions.
fn add_bias_cudnn<T>(
    handle: cudnn_sys::cudnnHandle_t,
    data_type: cudnn_sys::cudnnDataType_t,
    c_out: usize,
    bias: &CudaStorage,
    y_desc: &TensorDesc,
    y: &mut cudarc::driver::CudaSlice<T>,
    stream: &Arc<CudaStream>,
) -> Result<()>
where
    T: cudarc::driver::DeviceRepr,
{
    // Bias descriptor: [1, C_out, 1, 1] for NCHW broadcast
    let bias_desc = TensorDesc::new_4d(data_type, 1, c_out as i32, 1, 1)?;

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
            bias_desc.0,
            bias_ptr,
            &beta_bias as *const f32 as *const c_void,
            y_desc.0,
            y.device_ptr_mut(stream).0 as *mut c_void,
        )
    })?;

    Ok(())
}
