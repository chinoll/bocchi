//! Scaled dot-product attention with three backend paths (tried in order):
//!
//! 1. **cuDNN Frontend SDPA / Flash Attention** (fastest, `cfg(has_cudnn_frontend)`)
//!    — uses the cudnn_frontend C++ library's Graph API to build a fused
//!    BMM1+Scale+Softmax+BMM2 operation graph that maps to flash attention
//!    kernels on SM80+. This is accessed via a C++ FFI wrapper in `csrc/`.
//!    Requires cudnn_frontend headers at build time.
//!
//! 2. **cuDNN Legacy Multi-Head Attention** — uses `cudnnMultiHeadAttnForward`
//!    with projection sizes = 0 for pre-projected Q/K/V. This path is fused and
//!    optimized by NVIDIA but does not use flash attention kernels.
//!
//! 3. **cuBLAS gemm + cuDNN softmax** (fallback) — manually composes the attention
//!    formula using batched gemm and softmax primitives. Uses
//!    `cublasGemmStridedBatchedEx` for mixed-precision matmul: bf16/f16 inputs
//!    with f32 compute and f32 output, avoiding explicit dtype casts.
//!
//! The paths are attempted in order; if one fails, the next is tried automatically.
//!
//! Input layout (already reshaped by caller):
//!   Q, K, V: [batch, num_heads, seq_len, head_dim] or [batch*num_heads, seq_len, head_dim]
//!
//! bf16/f16 support: the cuBLAS fallback uses mixed-precision GemmEx to compute
//! scores and attn*V in f32 directly from bf16/f16 inputs (no cast needed for
//! matmul). Softmax is always f32. The final output is cast back to the input
//! dtype via a device-side kernel.

use std::os::raw::{c_int, c_uint, c_void};
use std::ptr;
use std::sync::Arc;

use bocchi_core::{AttnConfig, BocchiError, DType, Result, Shape};
use cudarc::cublas::sys::{self as cublas_sys, cublasOperation_t};
use cudarc::cublas::CudaBlas;
use cudarc::cudnn::sys::{self as cudnn_sys, cudnnStatus_t};
use cudarc::driver::{CudaModule, CudaSlice, CudaStream, DevicePtr, DevicePtrMut, LaunchConfig, PushKernelArg};

use crate::memory::driver_err;
use crate::storage::CudaStorage;
use crate::CachedCudnnHandle;

fn cublas_err(e: cudarc::cublas::result::CublasError) -> BocchiError {
    BocchiError::BackendError(format!("cuBLAS (attention): {e}"))
}

fn cudnn_status_err(status: cudnn_sys::cudnnStatus_t, ctx: &str) -> BocchiError {
    BocchiError::BackendError(format!("cuDNN MHA {ctx}: status {status:?}"))
}

// ---------------------------------------------------------------------------
// Public entry point
// ---------------------------------------------------------------------------

/// Scaled dot-product attention.
///
/// Tries cuDNN `cudnnMultiHeadAttnForward` first; falls back to cuBLAS gemm
/// + cuDNN softmax if the fused path fails.
///
/// **Expected input shapes** (after reshaping by the caller):
///   - Q: `[B, num_heads, seq_q, head_dim]` or `[B*num_heads, seq_q, head_dim]`
///   - K: `[B, num_heads, seq_k, head_dim]`
///   - V: `[B, num_heads, seq_k, head_dim]`
///   - mask (optional): broadcastable to `[B, num_heads, seq_q, seq_k]`
///
/// **Output**: same shape convention as Q, in the same dtype as input.
#[allow(clippy::too_many_arguments)]
pub fn attention(
    cudnn_handle: &CachedCudnnHandle,
    module: &Arc<CudaModule>,
    blas: &Arc<CudaBlas>,
    stream: &Arc<CudaStream>,
    q: &CudaStorage,
    q_shape: &Shape,
    k: &CudaStorage,
    k_shape: &Shape,
    v: &CudaStorage,
    v_shape: &Shape,
    mask: Option<&CudaStorage>,
    cfg: &AttnConfig,
    dtype: DType,
) -> Result<CudaStorage> {
    // Try cuDNN fused MHA (flash attention) first.
    // cuDNN MHA requires 4D [B, H, S, D]. If input is 3D [B, S, H*D],
    // reshape to 4D before calling.
    if mask.is_none() {
        let q_dims = q_shape.dims();
        // Only reshape for multi-head attention. Single-head (VAE, head_dim=512)
        // is faster via cuBLAS+softmax than flash attention.
        let is_3d = q_dims.len() == 3 && cfg.num_heads > 1;

        let (q4, q4_shape, k4, k4_shape, v4, v4_shape);
        let (q_ref, q_shape_ref, k_ref, k_shape_ref, v_ref, v_shape_ref);

        if is_3d {
            // Reshape [B, S, H*D] -> [B, H, S, D] via the existing kernel
            let batch = q_dims[0];
            let seq_q = q_dims[1];
            let seq_k = k_shape.dims()[1];
            let hd = cfg.head_dim;
            let nh = cfg.num_heads;

            q4 = reshape_bshd_to_bhsd(stream, module, q, batch, seq_q, nh, hd, dtype)?;
            k4 = reshape_bshd_to_bhsd(stream, module, k, batch, seq_k, nh, hd, dtype)?;
            v4 = reshape_bshd_to_bhsd(stream, module, v, batch, seq_k, nh, hd, dtype)?;
            q4_shape = Shape::new(vec![batch, nh, seq_q, hd]);
            k4_shape = Shape::new(vec![batch, nh, seq_k, hd]);
            v4_shape = Shape::new(vec![batch, nh, seq_k, hd]);
            q_ref = &q4;
            q_shape_ref = &q4_shape;
            k_ref = &k4;
            k_shape_ref = &k4_shape;
            v_ref = &v4;
            v_shape_ref = &v4_shape;
        } else {
            q_ref = q;
            q_shape_ref = q_shape;
            k_ref = k;
            k_shape_ref = k_shape;
            v_ref = v;
            v_shape_ref = v_shape;
        }

        // --- Try cuDNN frontend SDPA (flash attention) first ---
        #[cfg(has_cudnn_frontend)]
        {
            let fa_scale = cfg.scale.unwrap_or(1.0 / (cfg.head_dim as f32).sqrt());
            match crate::sdpa::flash_attention(
                cudnn_handle, stream,
                q_ref, q_shape_ref, k_ref, k_shape_ref, v_ref, v_shape_ref,
                fa_scale, cfg.causal, dtype,
            ) {
                Ok(out) => {
                    if is_3d {
                        let batch = q_dims[0];
                        let seq_q = q_dims[1];
                        let final_out = reshape_bhsd_to_bshd(stream, module, &out, batch, seq_q, cfg.num_heads, cfg.head_dim, dtype)?;
                        return Ok(final_out);
                    }
                    return Ok(out);
                }
                Err(e) => {
                    tracing::debug!("cuDNN frontend SDPA failed ({e}), trying legacy MHA");
                }
            }
        }

        // --- Fallback: cuDNN legacy MHA ---
        match attention_cudnn_mha(cudnn_handle, stream, q_ref, q_shape_ref, k_ref, k_shape_ref, v_ref, v_shape_ref, cfg, dtype) {
            Ok(out) => {
                // If we reshaped to 4D, reshape output back to 3D [B, S, H*D]
                if is_3d {
                    let batch = q_dims[0];
                    let seq_q = q_dims[1];
                    let final_out = reshape_bhsd_to_bshd(stream, module, &out, batch, seq_q, cfg.num_heads, cfg.head_dim, dtype)?;
                    return Ok(final_out);
                }
                return Ok(out);
            }
            Err(e) => {
                tracing::debug!("cuDNN MHA failed ({e}), falling back to cuBLAS+softmax");
            }
        }
    }

    attention_cublas_softmax(cudnn_handle, module, blas, stream, q, q_shape, k, k_shape, v, v_shape, mask, cfg, dtype)
}

// ---------------------------------------------------------------------------
// Path 1: cuDNN Multi-Head Attention (fused)
// ---------------------------------------------------------------------------

/// Fused multi-head attention via `cudnnMultiHeadAttnForward`.
///
/// Uses the cuDNN MHA API with projection sizes = 0, meaning Q/K/V are
/// already projected by the caller. cuDNN handles the softmax(Q*K^T/sqrt(d))*V
/// computation internally with optimized kernels.
///
/// cuDNN SeqData layout: `[batch, beam=1, seq_len, num_heads * head_dim]`
/// with axes `[BATCH, BEAM, TIME, VECT]`.
#[allow(clippy::too_many_arguments)]
fn attention_cudnn_mha(
    cudnn_handle: &CachedCudnnHandle,
    stream: &Arc<CudaStream>,
    q: &CudaStorage,
    q_shape: &Shape,
    k: &CudaStorage,
    k_shape: &Shape,
    v: &CudaStorage,
    v_shape: &Shape,
    cfg: &AttnConfig,
    dtype: DType,
) -> Result<CudaStorage> {
    let q_dims = q_shape.dims();
    let k_dims = k_shape.dims();
    let v_dims = v_shape.dims();

    // Require 4-D [B, H, S, D] for cuDNN MHA
    if q_dims.len() != 4 || k_dims.len() != 4 || v_dims.len() != 4 {
        return Err(BocchiError::BackendError(
            "cuDNN MHA requires 4-D [B, H, S, D] inputs".into(),
        ));
    }

    let batch = q_dims[0] as c_int;
    let num_heads = q_dims[1] as c_int;
    let seq_q = q_dims[2] as c_int;
    let head_dim = q_dims[3] as c_int;
    let seq_k = k_dims[2] as c_int;

    let scale = cfg.scale.unwrap_or(1.0 / (head_dim as f32).sqrt()) as f64;
    let q_size = num_heads * head_dim;
    let k_size = num_heads * head_dim;
    let v_size = num_heads * head_dim;

    let raw_handle = cudnn_handle.raw();

    let cudnn_dtype = match dtype {
        DType::F32 => cudnn_sys::cudnnDataType_t::CUDNN_DATA_FLOAT,
        DType::F16 => cudnn_sys::cudnnDataType_t::CUDNN_DATA_HALF,
        DType::BF16 => cudnn_sys::cudnnDataType_t::CUDNN_DATA_BFLOAT16,
        _ => return Err(BocchiError::BackendError(format!("cuDNN MHA: unsupported dtype {dtype}"))),
    };
    let math_type = if dtype == DType::F32 {
        cudnn_sys::cudnnMathType_t::CUDNN_DEFAULT_MATH
    } else {
        cudnn_sys::cudnnMathType_t::CUDNN_TENSOR_OP_MATH
    };

    unsafe {
        // --- Create Attention Descriptor ---
        let mut attn_desc: cudnn_sys::cudnnAttnDescriptor_t = ptr::null_mut();
        let status = cudnn_sys::cudnnCreateAttnDescriptor(&mut attn_desc);
        if status != cudnn_sys::cudnnStatus_t::CUDNN_STATUS_SUCCESS {
            return Err(cudnn_status_err(status, "create attn desc"));
        }

        let attn_mode: c_uint = 0;

        let status = cudnn_sys::cudnnSetAttnDescriptor(
            attn_desc,
            attn_mode,
            num_heads,
            scale,
            cudnn_dtype,  // dataType: matches input dtype
            cudnn_sys::cudnnDataType_t::CUDNN_DATA_FLOAT,  // computePrec: always f32
            math_type,
            ptr::null_mut(), // attnDropoutDesc (no dropout)
            ptr::null_mut(), // postDropoutDesc (no dropout)
            q_size,   // qSize = num_heads * head_dim
            k_size,   // kSize
            v_size,   // vSize
            0,        // qProjSize = 0 (no Q projection, already projected)
            0,        // kProjSize = 0
            0,        // vProjSize = 0
            0,        // oProjSize = 0
            seq_q,    // qoMaxSeqLength
            seq_k,    // kvMaxSeqLength
            batch,    // maxBatchSize
            1,        // maxBeamSize
        );
        if status != cudnn_sys::cudnnStatus_t::CUDNN_STATUS_SUCCESS {
            cudnn_sys::cudnnDestroyAttnDescriptor(attn_desc);
            return Err(cudnn_status_err(status, "set attn desc"));
        }

        // --- Get buffer sizes ---
        let mut weight_size: usize = 0;
        let mut workspace_size: usize = 0;
        let mut reserve_size: usize = 0;
        let status = cudnn_sys::cudnnGetMultiHeadAttnBuffers(
            raw_handle,
            attn_desc,
            &mut weight_size,
            &mut workspace_size,
            &mut reserve_size,
        );
        if status != cudnn_sys::cudnnStatus_t::CUDNN_STATUS_SUCCESS {
            cudnn_sys::cudnnDestroyAttnDescriptor(attn_desc);
            return Err(cudnn_status_err(status, "get buffers"));
        }

        // --- Create SeqData descriptors ---
        // SeqData layout: [batch, beam=1, seq_len, vec_dim]
        // axes order: [BATCH, BEAM, TIME, VECT]
        let axes = [
            cudnn_sys::cudnnSeqDataAxis_t::CUDNN_SEQDATA_BATCH_DIM,
            cudnn_sys::cudnnSeqDataAxis_t::CUDNN_SEQDATA_BEAM_DIM,
            cudnn_sys::cudnnSeqDataAxis_t::CUDNN_SEQDATA_TIME_DIM,
            cudnn_sys::cudnnSeqDataAxis_t::CUDNN_SEQDATA_VECT_DIM,
        ];

        let q_dim_a = [batch, 1, seq_q, q_size]; // [B, beam=1, S_q, H*D]
        let k_dim_a = [batch, 1, seq_k, k_size];
        let v_dim_a = [batch, 1, seq_k, v_size];
        let o_dim_a = [batch, 1, seq_q, q_size]; // output same as Q layout

        // Sequence lengths: all sequences have the same length
        let seq_lengths_q: Vec<c_int> = vec![seq_q; batch as usize];
        let seq_lengths_k: Vec<c_int> = vec![seq_k; batch as usize];

        let padding_fill: f32 = 0.0;

        let mut q_desc: cudnn_sys::cudnnSeqDataDescriptor_t = ptr::null_mut();
        let mut k_desc: cudnn_sys::cudnnSeqDataDescriptor_t = ptr::null_mut();
        let mut v_desc: cudnn_sys::cudnnSeqDataDescriptor_t = ptr::null_mut();
        let mut o_desc: cudnn_sys::cudnnSeqDataDescriptor_t = ptr::null_mut();

        macro_rules! create_seq_desc {
            ($desc:expr, $dims:expr, $seq_lens:expr) => {
                let s = cudnn_sys::cudnnCreateSeqDataDescriptor(&mut $desc);
                if s != cudnnStatus_t::CUDNN_STATUS_SUCCESS {
                    cudnn_sys::cudnnDestroyAttnDescriptor(attn_desc);
                    return Err(cudnn_status_err(s, "create seq desc"));
                }
                let s = cudnn_sys::cudnnSetSeqDataDescriptor(
                    $desc,
                    cudnn_dtype,
                    4, // nbDims
                    $dims.as_ptr(),
                    axes.as_ptr(),
                    $seq_lens.len(),
                    $seq_lens.as_ptr(),
                    &padding_fill as *const f32 as *mut c_void,
                );
                if s != cudnnStatus_t::CUDNN_STATUS_SUCCESS {
                    cudnn_sys::cudnnDestroyAttnDescriptor(attn_desc);
                    return Err(cudnn_status_err(s, "set seq desc"));
                }
            };
        }

        create_seq_desc!(q_desc, q_dim_a, seq_lengths_q);
        create_seq_desc!(k_desc, k_dim_a, seq_lengths_k);
        create_seq_desc!(v_desc, v_dim_a, seq_lengths_k);
        create_seq_desc!(o_desc, o_dim_a, seq_lengths_q);

        // --- Allocate workspace, weights (should be 0 with no projections), reserve ---
        let mut workspace: CudaSlice<u8> = if workspace_size > 0 {
            stream.alloc_zeros::<u8>(workspace_size).map_err(driver_err)?
        } else {
            stream.alloc_zeros::<u8>(1).map_err(driver_err)?
        };

        let weights: CudaSlice<u8> = if weight_size > 0 {
            stream.alloc_zeros::<u8>(weight_size).map_err(driver_err)?
        } else {
            stream.alloc_zeros::<u8>(1).map_err(driver_err)?
        };

        let mut reserve: CudaSlice<u8> = if reserve_size > 0 {
            stream.alloc_zeros::<u8>(reserve_size).map_err(driver_err)?
        } else {
            stream.alloc_zeros::<u8>(1).map_err(driver_err)?
        };

        // Allocate output + get data pointers (dtype-generic via void pointers)
        let out_elems = (batch as usize) * (num_heads as usize)
            * (seq_q as usize) * (head_dim as usize);

        // Device sequence lengths
        let dev_seq_q = stream.memcpy_stod(&seq_lengths_q).map_err(driver_err)?;
        let dev_seq_k = stream.memcpy_stod(&seq_lengths_k).map_err(driver_err)?;

        // Window indices: attend to all positions
        let lo_win: Vec<c_int> = vec![0; seq_q as usize];
        let hi_win: Vec<c_int> = if cfg.causal {
            (0..seq_q).collect()
        } else {
            vec![seq_k - 1; seq_q as usize]
        };

        // Extract input pointers as void* (works for any dtype)
        let q_ptr: *const c_void;
        let k_ptr: *const c_void;
        let v_ptr: *const c_void;
        match dtype {
            DType::F32 => {
                q_ptr = q.as_f32().device_ptr(stream).0 as *const c_void;
                k_ptr = k.as_f32().device_ptr(stream).0 as *const c_void;
                v_ptr = v.as_f32().device_ptr(stream).0 as *const c_void;
            }
            DType::F16 => {
                q_ptr = q.as_f16().device_ptr(stream).0 as *const c_void;
                k_ptr = k.as_f16().device_ptr(stream).0 as *const c_void;
                v_ptr = v.as_f16().device_ptr(stream).0 as *const c_void;
            }
            DType::BF16 => {
                q_ptr = q.as_bf16().device_ptr(stream).0 as *const c_void;
                k_ptr = k.as_bf16().device_ptr(stream).0 as *const c_void;
                v_ptr = v.as_bf16().device_ptr(stream).0 as *const c_void;
            }
            _ => {
                cudnn_sys::cudnnDestroyAttnDescriptor(attn_desc);
                return Err(BocchiError::BackendError(format!("cuDNN MHA: unsupported dtype {dtype}")));
            }
        }

        // Allocate output in the correct dtype and launch
        macro_rules! run_mha {
            ($alloc_ty:ty, $storage_variant:ident) => {{
                let mut output = stream.alloc_zeros::<$alloc_ty>(out_elems).map_err(driver_err)?;
                let status = cudnn_sys::cudnnMultiHeadAttnForward(
                    raw_handle,
                    attn_desc,
                    -1,
                    lo_win.as_ptr(),
                    hi_win.as_ptr(),
                    dev_seq_q.device_ptr(stream).0 as *const c_int,
                    dev_seq_k.device_ptr(stream).0 as *const c_int,
                    q_desc, q_ptr,
                    ptr::null(),
                    k_desc, k_ptr,
                    v_desc, v_ptr,
                    o_desc, output.device_ptr_mut(stream).0 as *mut c_void,
                    if weight_size > 0 { weight_size } else { 0 },
                    if weight_size > 0 { weights.device_ptr(stream).0 as *const c_void } else { ptr::null() },
                    if workspace_size > 0 { workspace_size } else { 0 },
                    if workspace_size > 0 { workspace.device_ptr_mut(stream).0 as *mut c_void } else { ptr::null_mut() },
                    if reserve_size > 0 { reserve_size } else { 0 },
                    if reserve_size > 0 { reserve.device_ptr_mut(stream).0 as *mut c_void } else { ptr::null_mut() },
                );
                cudnn_sys::cudnnDestroySeqDataDescriptor(q_desc);
                cudnn_sys::cudnnDestroySeqDataDescriptor(k_desc);
                cudnn_sys::cudnnDestroySeqDataDescriptor(v_desc);
                cudnn_sys::cudnnDestroySeqDataDescriptor(o_desc);
                cudnn_sys::cudnnDestroyAttnDescriptor(attn_desc);
                if status != cudnn_sys::cudnnStatus_t::CUDNN_STATUS_SUCCESS {
                    return Err(cudnn_status_err(status, "forward"));
                }
                Ok(CudaStorage::$storage_variant(output))
            }};
        }

        match dtype {
            DType::F32 => run_mha!(f32, F32),
            DType::F16 => run_mha!(half::f16, F16),
            DType::BF16 => run_mha!(half::bf16, BF16),
            _ => {
                cudnn_sys::cudnnDestroySeqDataDescriptor(q_desc);
                cudnn_sys::cudnnDestroySeqDataDescriptor(k_desc);
                cudnn_sys::cudnnDestroySeqDataDescriptor(v_desc);
                cudnn_sys::cudnnDestroySeqDataDescriptor(o_desc);
                cudnn_sys::cudnnDestroyAttnDescriptor(attn_desc);
                Err(BocchiError::BackendError(format!("cuDNN MHA: unsupported dtype {dtype}")))
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Path 2: cuBLAS gemm + cuDNN softmax (fallback)
// ---------------------------------------------------------------------------

/// Attention using cuBLAS batched gemm + cuDNN softmax.
///
/// Used as fallback when cuDNN MHA is unavailable or when a mask is needed.
///
/// Input shapes can be:
///   - 3-D `[B, S, num_heads * head_dim]` — will be reshaped to multi-head
///   - 4-D `[B, H, S, D]` — used directly
///
/// For bf16/f16 inputs, Q/K/V are cast to f32 before computation and the
/// output is cast back to the original dtype. Scores and softmax are always
/// computed in f32 for numerical stability.
///
/// The `AttnConfig::num_heads` and `AttnConfig::head_dim` fields drive
/// the multi-head reshaping.
#[allow(clippy::too_many_arguments)]
fn attention_cublas_softmax(
    cudnn_handle: &CachedCudnnHandle,
    module: &Arc<CudaModule>,
    blas: &Arc<CudaBlas>,
    stream: &Arc<CudaStream>,
    q: &CudaStorage,
    q_shape: &Shape,
    k: &CudaStorage,
    k_shape: &Shape,
    v: &CudaStorage,
    _v_shape: &Shape,
    mask: Option<&CudaStorage>,
    cfg: &AttnConfig,
    dtype: DType,
) -> Result<CudaStorage> {
    let q_dims = q_shape.dims();
    let k_dims = k_shape.dims();

    // Determine batch*heads, seq lengths, and head_dim.
    let (bh, seq_q, head_dim, need_reshape) = if q_dims.len() == 4 {
        (q_dims[0] * q_dims[1], q_dims[2], q_dims[3], false)
    } else if q_dims.len() == 3 {
        if cfg.num_heads > 1 {
            (q_dims[0] * cfg.num_heads, q_dims[1], cfg.head_dim, true)
        } else {
            (q_dims[0], q_dims[1], q_dims[2], false)
        }
    } else {
        return Err(BocchiError::InvalidShape(
            "attention: Q must be 3-D or 4-D".into(),
        ));
    };

    let seq_k = if k_dims.len() == 4 {
        k_dims[2]
    } else if k_dims.len() == 3 {
        k_dims[1]
    } else {
        return Err(BocchiError::InvalidShape(
            "attention: K must be 3-D or 4-D".into(),
        ));
    };

    let scale = cfg.scale.unwrap_or(1.0 / (head_dim as f32).sqrt());

    // For multi-head 3-D inputs, reshape [B, S, H*D] -> [B*H, S, D].
    // For bf16/f16 4-D inputs, we use cublasGemmStridedBatchedEx to compute
    // scores directly from bf16/f16 data (no cast to f32 needed).
    // For 3-D inputs, we still need to reshape first, which requires the
    // native dtype, then use GemmEx on the reshaped data.

    // Reshape if needed (operates in original dtype to avoid cast)
    let (q_reshaped, k_reshaped, v_reshaped);
    let (q_work, k_work, v_work): (&CudaStorage, &CudaStorage, &CudaStorage);
    if need_reshape {
        q_reshaped = reshape_bshd_to_bhsd(stream, module, q, q_dims[0], seq_q, cfg.num_heads, head_dim, dtype)?;
        k_reshaped = reshape_bshd_to_bhsd(stream, module, k, k_dims[0], seq_k, cfg.num_heads, head_dim, dtype)?;
        v_reshaped = reshape_bshd_to_bhsd(stream, module, v, k_dims[0], seq_k, cfg.num_heads, head_dim, dtype)?;
        q_work = &q_reshaped;
        k_work = &k_reshaped;
        v_work = &v_reshaped;
    } else {
        q_work = q;
        k_work = k;
        v_work = v;
    }

    // -----------------------------------------------------------------------
    // Step 1: scores = Q * K^T / sqrt(d_k)  -->  [bh, seq_q, seq_k]
    // -----------------------------------------------------------------------
    // Uses cublasGemmStridedBatchedEx for mixed-precision: bf16/f16 inputs,
    // f32 compute and output. This avoids casting Q and K to f32.
    let m_ci = seq_k as c_int;
    let n_ci = seq_q as c_int;
    let k_ci = head_dim as c_int;

    let stride_q = (seq_q * head_dim) as i64;
    let stride_k = (seq_k * head_dim) as i64;
    let stride_scores = (seq_q * seq_k) as i64;

    let scores_elems = bh * seq_q * seq_k;
    let mut scores = stream
        .alloc_zeros::<f32>(scores_elems)
        .map_err(driver_err)?;

    {
        let alpha: f32 = scale;
        let beta: f32 = 0.0;

        // Get raw pointers for Q and K in their native dtype
        let (q_raw, k_raw, ab_type) = match dtype {
            DType::BF16 => (
                q_work.as_bf16().device_ptr(stream).0 as *const c_void,
                k_work.as_bf16().device_ptr(stream).0 as *const c_void,
                cublas_sys::cudaDataType::CUDA_R_16BF,
            ),
            DType::F16 => (
                q_work.as_f16().device_ptr(stream).0 as *const c_void,
                k_work.as_f16().device_ptr(stream).0 as *const c_void,
                cublas_sys::cudaDataType::CUDA_R_16F,
            ),
            _ => (
                q_work.as_f32().device_ptr(stream).0 as *const c_void,
                k_work.as_f32().device_ptr(stream).0 as *const c_void,
                cublas_sys::cudaDataType::CUDA_R_32F,
            ),
        };

        unsafe {
            cudarc::cublas::result::gemm_strided_batched_ex(
                *blas.handle(),
                cublasOperation_t::CUBLAS_OP_T,   // transa: K^T
                cublasOperation_t::CUBLAS_OP_N,   // transb: Q
                m_ci, n_ci, k_ci,
                &alpha as *const f32 as *const c_void,
                k_raw, ab_type, k_ci,             // A = K
                stride_k as i64,
                q_raw, ab_type, k_ci,             // B = Q
                stride_q as i64,
                &beta as *const f32 as *const c_void,
                scores.device_ptr_mut(stream).0 as *mut c_void,
                cublas_sys::cudaDataType::CUDA_R_32F, // C = f32
                m_ci,
                stride_scores as i64,
                bh as c_int,
                cublas_sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                cublas_sys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
            ).map_err(cublas_err)?;
        }
    }

    // -----------------------------------------------------------------------
    // Step 2 (optional): add mask
    // -----------------------------------------------------------------------
    if let Some(mask_storage) = mask {
        let func = module.load_function("add_f32").map_err(driver_err)?;
        let n = scores_elems as u32;
        let cfg_launch = LaunchConfig {
            grid_dim: ((n + 255) / 256, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };

        let mask_data = mask_storage.as_f32();
        let mut temp = stream
            .alloc_zeros::<f32>(scores_elems)
            .map_err(driver_err)?;

        unsafe {
            stream
                .launch_builder(&func)
                .arg(&scores)
                .arg(mask_data)
                .arg(&mut temp)
                .arg(&n)
                .launch(cfg_launch)
                .map_err(driver_err)?;
        }
        scores = temp;
    }

    // -----------------------------------------------------------------------
    // Step 3: apply causal mask if needed
    // -----------------------------------------------------------------------
    if cfg.causal && seq_q > 1 {
        let mut causal_mask = vec![0.0f32; seq_q * seq_k];
        for i in 0..seq_q {
            for j in (i + 1)..seq_k {
                causal_mask[i * seq_k + j] = f32::NEG_INFINITY;
            }
        }
        let mut scores_host: Vec<f32> = stream.memcpy_dtov(&scores).map_err(driver_err)?;
        for b in 0..bh {
            let base = b * seq_q * seq_k;
            for i in 0..seq_q * seq_k {
                scores_host[base + i] += causal_mask[i];
            }
        }
        stream
            .memcpy_htod(&scores_host, &mut scores)
            .map_err(driver_err)?;
    }

    // -----------------------------------------------------------------------
    // Step 4: Softmax via cuDNN (raw API using cached handle)
    // -----------------------------------------------------------------------
    let mut attn_weights = stream
        .alloc_zeros::<f32>(scores_elems)
        .map_err(driver_err)?;

    {
        // Use raw cudnnSoftmaxForward with the cached handle to avoid the
        // 100-500us overhead of creating a new Cudnn handle per call.
        //
        // Descriptor: [bh*seq_q, seq_k, 1, 1] with NCHW format.
        // Mode CHANNEL applies softmax over the C dimension (seq_k).
        let n_softmax = (bh * seq_q) as c_int;
        let c_softmax = seq_k as c_int;

        unsafe {
            let mut x_desc: cudnn_sys::cudnnTensorDescriptor_t = ptr::null_mut();
            let status = cudnn_sys::cudnnCreateTensorDescriptor(&mut x_desc);
            if status != cudnn_sys::cudnnStatus_t::CUDNN_STATUS_SUCCESS {
                return Err(cudnn_status_err(status, "softmax create tensor desc"));
            }

            let status = cudnn_sys::cudnnSetTensor4dDescriptor(
                x_desc,
                cudnn_sys::cudnnTensorFormat_t::CUDNN_TENSOR_NCHW,
                cudnn_sys::cudnnDataType_t::CUDNN_DATA_FLOAT,
                n_softmax,
                c_softmax,
                1,
                1,
            );
            if status != cudnn_sys::cudnnStatus_t::CUDNN_STATUS_SUCCESS {
                cudnn_sys::cudnnDestroyTensorDescriptor(x_desc);
                return Err(cudnn_status_err(status, "softmax set tensor desc"));
            }

            let alpha: f32 = 1.0;
            let beta: f32 = 0.0;

            let status = cudnn_sys::cudnnSoftmaxForward(
                cudnn_handle.raw(),
                cudnn_sys::cudnnSoftmaxAlgorithm_t::CUDNN_SOFTMAX_ACCURATE,
                cudnn_sys::cudnnSoftmaxMode_t::CUDNN_SOFTMAX_MODE_CHANNEL,
                &alpha as *const f32 as *const c_void,
                x_desc,
                scores.device_ptr(stream).0 as *const c_void,
                &beta as *const f32 as *const c_void,
                x_desc, // output same shape as input
                attn_weights.device_ptr_mut(stream).0 as *mut c_void,
            );

            cudnn_sys::cudnnDestroyTensorDescriptor(x_desc);

            if status != cudnn_sys::cudnnStatus_t::CUDNN_STATUS_SUCCESS {
                return Err(cudnn_status_err(status, "softmax forward"));
            }
        }
    }

    // -----------------------------------------------------------------------
    // Step 5: output = attn_weights * V  -->  [bh, seq_q, head_dim]
    // -----------------------------------------------------------------------
    // attn_weights is f32 (from softmax). cuBLAS doesn't support mixed A/B
    // types (bf16 * f32), so we use all-f32 gemm here. For bf16/f16, V is
    // cast to f32 once (cheaper than casting Q+K+V as the old code did).
    let out_elems = bh * seq_q * head_dim;
    let mut output = stream.alloc_zeros::<f32>(out_elems).map_err(driver_err)?;

    let stride_v = (seq_k * head_dim) as i64;
    let stride_out = (seq_q * head_dim) as i64;

    {
        let alpha: f32 = 1.0;
        let beta: f32 = 0.0;

        // Cast V to f32 if needed (single cast vs old code's 3 casts)
        let v_f32_cast;
        let v_f32_ptr: *const c_void = if dtype != DType::F32 {
            v_f32_cast = crate::elementwise::cast_device(module, stream, v_work, dtype, DType::F32)?;
            v_f32_cast.as_f32().device_ptr(stream).0 as *const c_void
        } else {
            v_work.as_f32().device_ptr(stream).0 as *const c_void
        };

        unsafe {
            cudarc::cublas::result::gemm_strided_batched_ex(
                *blas.handle(),
                cublasOperation_t::CUBLAS_OP_N,   // transa: V
                cublasOperation_t::CUBLAS_OP_N,   // transb: attn_weights
                head_dim as c_int, seq_q as c_int, seq_k as c_int,
                &alpha as *const f32 as *const c_void,
                v_f32_ptr,
                cublas_sys::cudaDataType::CUDA_R_32F, head_dim as c_int,
                stride_v as i64,
                attn_weights.device_ptr(stream).0 as *const c_void,
                cublas_sys::cudaDataType::CUDA_R_32F,
                seq_k as c_int,
                stride_scores as i64,
                &beta as *const f32 as *const c_void,
                output.device_ptr_mut(stream).0 as *mut c_void,
                cublas_sys::cudaDataType::CUDA_R_32F,
                head_dim as c_int,
                stride_out as i64,
                bh as c_int,
                cublas_sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                cublas_sys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
            ).map_err(cublas_err)?;
        }
    }

    // If we reshaped to multi-head, reshape output back:
    // [B*H, S_q, D] -> [B, S_q, H*D]
    let f32_result = if need_reshape {
        let batch = q_dims[0];
        let output_storage = CudaStorage::F32(output);
        reshape_bhsd_to_bshd(stream, module, &output_storage, batch, seq_q, cfg.num_heads, head_dim, DType::F32)?
    } else {
        CudaStorage::F32(output)
    };

    // Cast back to original dtype if input was bf16/f16 (device-side, no host round-trip)
    if dtype != DType::F32 {
        crate::elementwise::cast_device(module, stream, &f32_result, DType::F32, dtype)
    } else {
        Ok(f32_result)
    }
}

// ---------------------------------------------------------------------------
// Multi-head reshape helpers
// ---------------------------------------------------------------------------

/// Reshape [B, S, H*D] to [B*H, S, D] (transpose heads to batch dimension).
///
/// Input memory layout (row-major):
///   `input[b][s][h*D + d]` — for batch b, seq pos s, head h, dim d
///
/// Output memory layout:
///   `output[(b*H + h)][s][d]` — head h of batch b at seq pos s, dim d
///
/// Supports f32, f16, and bf16 via dtype-templated CUDA kernels.
fn reshape_bshd_to_bhsd(
    stream: &Arc<CudaStream>,
    module: &Arc<CudaModule>,
    input: &CudaStorage,
    batch: usize,
    seq_len: usize,
    num_heads: usize,
    head_dim: usize,
    dtype: DType,
) -> Result<CudaStorage> {
    let total = batch * num_heads * seq_len * head_dim;
    let suffix = match dtype {
        DType::F32 => "f32",
        DType::F16 => "f16",
        DType::BF16 => "bf16",
        _ => return Err(BocchiError::BackendError(format!("reshape_bshd_to_bhsd: unsupported dtype {dtype}"))),
    };
    let func = module.load_function(&format!("reshape_bshd_to_bhsd_{suffix}")).map_err(driver_err)?;
    let n = total as u32;
    let launch_cfg = LaunchConfig {
        grid_dim: ((n + 255) / 256, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };

    match dtype {
        DType::F32 => {
            let inp = input.as_f32();
            let mut output = stream.alloc_zeros::<f32>(total).map_err(driver_err)?;
            unsafe {
                stream.launch_builder(&func)
                    .arg(inp).arg(&mut output)
                    .arg(&(batch as u32)).arg(&(seq_len as u32))
                    .arg(&(num_heads as u32)).arg(&(head_dim as u32)).arg(&n)
                    .launch(launch_cfg).map_err(driver_err)?;
            }
            Ok(CudaStorage::F32(output))
        }
        DType::F16 => {
            let inp = input.as_f16();
            let mut output = stream.alloc_zeros::<half::f16>(total).map_err(driver_err)?;
            unsafe {
                stream.launch_builder(&func)
                    .arg(inp).arg(&mut output)
                    .arg(&(batch as u32)).arg(&(seq_len as u32))
                    .arg(&(num_heads as u32)).arg(&(head_dim as u32)).arg(&n)
                    .launch(launch_cfg).map_err(driver_err)?;
            }
            Ok(CudaStorage::F16(output))
        }
        DType::BF16 => {
            let inp = input.as_bf16();
            let mut output = stream.alloc_zeros::<half::bf16>(total).map_err(driver_err)?;
            unsafe {
                stream.launch_builder(&func)
                    .arg(inp).arg(&mut output)
                    .arg(&(batch as u32)).arg(&(seq_len as u32))
                    .arg(&(num_heads as u32)).arg(&(head_dim as u32)).arg(&n)
                    .launch(launch_cfg).map_err(driver_err)?;
            }
            Ok(CudaStorage::BF16(output))
        }
        _ => Err(BocchiError::BackendError(format!("reshape_bshd_to_bhsd: unsupported dtype {dtype}")))
    }
}

/// Reshape [B*H, S, D] back to [B, S, H*D].
///
/// Supports f32, f16, and bf16 via dtype-templated CUDA kernels.
fn reshape_bhsd_to_bshd(
    stream: &Arc<CudaStream>,
    module: &Arc<CudaModule>,
    input: &CudaStorage,
    batch: usize,
    seq_len: usize,
    num_heads: usize,
    head_dim: usize,
    dtype: DType,
) -> Result<CudaStorage> {
    let total = batch * num_heads * seq_len * head_dim;
    let suffix = match dtype {
        DType::F32 => "f32",
        DType::F16 => "f16",
        DType::BF16 => "bf16",
        _ => return Err(BocchiError::BackendError(format!("reshape_bhsd_to_bshd: unsupported dtype {dtype}"))),
    };
    let func = module.load_function(&format!("reshape_bhsd_to_bshd_{suffix}")).map_err(driver_err)?;
    let n = total as u32;
    let launch_cfg = LaunchConfig {
        grid_dim: ((n + 255) / 256, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };

    match dtype {
        DType::F32 => {
            let inp = input.as_f32();
            let mut output = stream.alloc_zeros::<f32>(total).map_err(driver_err)?;
            unsafe {
                stream.launch_builder(&func)
                    .arg(inp).arg(&mut output)
                    .arg(&(batch as u32)).arg(&(seq_len as u32))
                    .arg(&(num_heads as u32)).arg(&(head_dim as u32)).arg(&n)
                    .launch(launch_cfg).map_err(driver_err)?;
            }
            Ok(CudaStorage::F32(output))
        }
        DType::F16 => {
            let inp = input.as_f16();
            let mut output = stream.alloc_zeros::<half::f16>(total).map_err(driver_err)?;
            unsafe {
                stream.launch_builder(&func)
                    .arg(inp).arg(&mut output)
                    .arg(&(batch as u32)).arg(&(seq_len as u32))
                    .arg(&(num_heads as u32)).arg(&(head_dim as u32)).arg(&n)
                    .launch(launch_cfg).map_err(driver_err)?;
            }
            Ok(CudaStorage::F16(output))
        }
        DType::BF16 => {
            let inp = input.as_bf16();
            let mut output = stream.alloc_zeros::<half::bf16>(total).map_err(driver_err)?;
            unsafe {
                stream.launch_builder(&func)
                    .arg(inp).arg(&mut output)
                    .arg(&(batch as u32)).arg(&(seq_len as u32))
                    .arg(&(num_heads as u32)).arg(&(head_dim as u32)).arg(&n)
                    .launch(launch_cfg).map_err(driver_err)?;
            }
            Ok(CudaStorage::BF16(output))
        }
        _ => Err(BocchiError::BackendError(format!("reshape_bhsd_to_bshd: unsupported dtype {dtype}")))
    }
}
