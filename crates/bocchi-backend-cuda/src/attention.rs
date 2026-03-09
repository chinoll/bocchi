//! Scaled dot-product attention using cuBLAS gemm and cuDNN softmax.
//!
//! Implements the standard attention formula:
//!
//!   Attention(Q, K, V) = softmax(Q * K^T / sqrt(d_k) + mask) * V
//!
//! Steps:
//!   1. Q * K^T  via cuBLAS strided batched gemm
//!   2. Scale by 1/sqrt(head_dim) (fused into the gemm alpha)
//!   3. Optional additive mask
//!   4. Causal mask (optional)
//!   5. Softmax via cuDNN SoftmaxForward
//!   6. Attn_weights * V via cuBLAS strided batched gemm
//!
//! Input layout (already reshaped by caller):
//!   Q, K, V: [batch * num_heads, seq_len, head_dim]

use std::os::raw::c_int;
use std::sync::Arc;

use bocchi_core::{AttnConfig, BocchiError, DType, Result, Shape};
use cudarc::cublas::sys::cublasOperation_t;
use cudarc::cublas::{CudaBlas, GemmConfig, StridedBatchedConfig};
use cudarc::cudnn::{self, Cudnn, SoftmaxForward};
use cudarc::driver::{CudaModule, CudaStream, LaunchConfig};

use crate::memory::driver_err;
use crate::storage::CudaStorage;

fn cublas_err(e: cudarc::cublas::CublasError) -> BocchiError {
    BocchiError::BackendError(format!("cuBLAS (attention): {e}"))
}

fn cudnn_err(e: cudnn::CudnnError) -> BocchiError {
    BocchiError::BackendError(format!("cuDNN (attention): {e}"))
}

/// Scaled dot-product attention.
///
/// **Expected input shapes** (after reshaping by the caller):
///   - Q: [B, num_heads, seq_q, head_dim]
///   - K: [B, num_heads, seq_k, head_dim]
///   - V: [B, num_heads, seq_k, head_dim]
///   - mask (optional): broadcastable to [B, num_heads, seq_q, seq_k]
///
/// **Output**: [B, num_heads, seq_q, head_dim]
#[allow(clippy::too_many_arguments)]
pub fn attention(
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
    if dtype != DType::F32 {
        return Err(BocchiError::BackendError(format!(
            "attention: only f32 supported, got {dtype}"
        )));
    }

    let q_dims = q_shape.dims();
    let k_dims = k_shape.dims();
    let _v_dims = v_shape.dims();

    // Support both 3-D [B*H, S, D] and 4-D [B, H, S, D]
    let (bh, seq_q, head_dim) = if q_dims.len() == 4 {
        (q_dims[0] * q_dims[1], q_dims[2], q_dims[3])
    } else if q_dims.len() == 3 {
        (q_dims[0], q_dims[1], q_dims[2])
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

    // -----------------------------------------------------------------------
    // Step 1: scores = Q * K^T / sqrt(d_k)  -->  [bh, seq_q, seq_k]
    // -----------------------------------------------------------------------
    // Row-major: C[seq_q, seq_k] = Q[seq_q, head_dim] * K^T[head_dim, seq_k]
    // cuBLAS col-major trick:
    //   C_col = K_col^T * Q_col
    //   K_col = K viewed col-major = [head_dim, seq_k], so K_col^T = [seq_k, head_dim]
    //   Q_col = Q viewed col-major = [head_dim, seq_q]
    //   C_col[seq_k, seq_q] = K_col^T[seq_k, head_dim] * Q_col[head_dim, seq_q]
    //   -> gemm(T, N, seq_k, seq_q, head_dim, scale, K, head_dim, Q, head_dim, 0, C, seq_k)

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
        let scores_cfg = StridedBatchedConfig {
            gemm: GemmConfig {
                transa: cublasOperation_t::CUBLAS_OP_T,
                transb: cublasOperation_t::CUBLAS_OP_N,
                m: m_ci,
                n: n_ci,
                k: k_ci,
                alpha: scale,
                lda: k_ci, // leading dim of K in col-major (head_dim)
                ldb: k_ci, // leading dim of Q in col-major (head_dim)
                beta: 0.0f32,
                ldc: m_ci, // leading dim of scores in col-major (seq_k)
            },
            batch_size: bh as c_int,
            stride_a: stride_k,
            stride_b: stride_q,
            stride_c: stride_scores,
        };

        let k_data = k.as_f32();
        let q_data = q.as_f32();

        unsafe {
            blas.gemm_strided_batched(scores_cfg, k_data, q_data, &mut scores)
                .map_err(cublas_err)?;
        }
    }

    // -----------------------------------------------------------------------
    // Step 2 (optional): add mask
    // -----------------------------------------------------------------------
    if let Some(mask_storage) = mask {
        let func = module
            .load_function("add_f32")
            .map_err(driver_err)?;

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
        // Generate a causal mask on host and add it.
        let mut causal_mask = vec![0.0f32; seq_q * seq_k];
        for i in 0..seq_q {
            for j in (i + 1)..seq_k {
                causal_mask[i * seq_k + j] = f32::NEG_INFINITY;
            }
        }
        // Broadcast to all batch*heads via host round-trip.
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
    // Step 4: Softmax over the last dimension (seq_k)
    // -----------------------------------------------------------------------
    let mut attn_weights = stream
        .alloc_zeros::<f32>(scores_elems)
        .map_err(driver_err)?;

    {
        let cudnn_handle = Cudnn::new(stream.clone()).map_err(cudnn_err)?;

        // Treat as 4-D: [bh*seq_q, seq_k, 1, 1] with Instance mode
        // Instance mode softmaxes across the C dimension (seq_k here).
        let n_softmax = (bh * seq_q) as i32;
        let c_softmax = seq_k as i32;

        let x_desc = cudnn_handle
            .create_4d_tensor::<f32>(
                cudnn::sys::cudnnTensorFormat_t::CUDNN_TENSOR_NCHW,
                [n_softmax, c_softmax, 1, 1],
            )
            .map_err(cudnn_err)?;
        let y_desc = cudnn_handle
            .create_4d_tensor::<f32>(
                cudnn::sys::cudnnTensorFormat_t::CUDNN_TENSOR_NCHW,
                [n_softmax, c_softmax, 1, 1],
            )
            .map_err(cudnn_err)?;

        let softmax = cudnn_handle
            .create_softmax::<f32>(
                cudnn::sys::cudnnSoftmaxMode_t::CUDNN_SOFTMAX_MODE_INSTANCE,
            )
            .map_err(cudnn_err)?;

        let sf = SoftmaxForward {
            softmax: &softmax,
            x: &x_desc,
            y: &y_desc,
        };

        unsafe {
            sf.launch(
                (1.0f32, 0.0f32),
                cudnn::sys::cudnnSoftmaxAlgorithm_t::CUDNN_SOFTMAX_ACCURATE,
                &scores,
                &mut attn_weights,
            )
            .map_err(cudnn_err)?;
        }
    }

    // -----------------------------------------------------------------------
    // Step 5: output = attn_weights * V  -->  [bh, seq_q, head_dim]
    // -----------------------------------------------------------------------
    // Row-major: O[seq_q, head_dim] = W[seq_q, seq_k] * V[seq_k, head_dim]
    // cuBLAS col-major: O_col = V_col * W_col
    //   V_col = V viewed col-major = [head_dim, seq_k]
    //   W_col = W viewed col-major = [seq_k, seq_q]
    //   O_col[head_dim, seq_q] = V_col * W_col
    //   -> gemm(N, N, head_dim, seq_q, seq_k, 1, V, head_dim, W, seq_k, 0, O, head_dim)

    let out_elems = bh * seq_q * head_dim;
    let mut output = stream.alloc_zeros::<f32>(out_elems).map_err(driver_err)?;

    let stride_v = (seq_k * head_dim) as i64;
    let stride_out = (seq_q * head_dim) as i64;

    let out_cfg = StridedBatchedConfig {
        gemm: GemmConfig {
            transa: cublasOperation_t::CUBLAS_OP_N,
            transb: cublasOperation_t::CUBLAS_OP_N,
            m: head_dim as c_int,
            n: seq_q as c_int,
            k: seq_k as c_int,
            alpha: 1.0f32,
            lda: head_dim as c_int,
            ldb: seq_k as c_int,
            beta: 0.0f32,
            ldc: head_dim as c_int,
        },
        batch_size: bh as c_int,
        stride_a: stride_v,
        stride_b: stride_scores,
        stride_c: stride_out,
    };

    let v_data = v.as_f32();

    unsafe {
        blas.gemm_strided_batched(out_cfg, v_data, &attn_weights, &mut output)
            .map_err(cublas_err)?;
    }

    Ok(CudaStorage::F32(output))
}
