//! cuDNN-based 2D convolution.
//!
//! Uses `ConvForward` with automatic algorithm selection and workspace
//! allocation. Bias is added as a separate step after the main convolution
//! using a host-side fallback (simple, correct, and fast enough since the
//! convolution dominates runtime).

use std::sync::Arc;

use bocchi_core::{BocchiError, Conv2dConfig, DType, Result, Shape};
use cudarc::cudnn::{self, ConvForward, Cudnn};
use cudarc::driver::CudaStream;

use crate::memory::driver_err;
use crate::storage::CudaStorage;

fn cudnn_err(e: cudnn::CudnnError) -> BocchiError {
    BocchiError::BackendError(format!("cuDNN: {e}"))
}

/// 2D convolution using cuDNN.
///
/// * `input_shape`: [N, C_in, H, W] (NCHW)
/// * `weight_shape`: [C_out, C_in/groups, kH, kW]
/// * `bias`: optional [C_out]
pub fn conv2d(
    stream: &Arc<CudaStream>,
    input: &CudaStorage,
    input_shape: &Shape,
    weight: &CudaStorage,
    weight_shape: &Shape,
    bias: Option<&CudaStorage>,
    cfg: &Conv2dConfig,
    dtype: DType,
) -> Result<CudaStorage> {
    if dtype != DType::F32 {
        return Err(BocchiError::BackendError(format!(
            "conv2d: only f32 supported, got {dtype}"
        )));
    }

    let in_dims = input_shape.dims();
    let w_dims = weight_shape.dims();
    if in_dims.len() != 4 || w_dims.len() != 4 {
        return Err(BocchiError::InvalidShape(
            "conv2d requires 4-D input and weight".into(),
        ));
    }

    let (n, c_in, h_in, w_in) = (in_dims[0], in_dims[1], in_dims[2], in_dims[3]);
    let (c_out, _c_per_group, kh, kw) = (w_dims[0], w_dims[1], w_dims[2], w_dims[3]);

    let [stride_h, stride_w] = cfg.stride;
    let [pad_h, pad_w] = cfg.padding;
    let [dil_h, dil_w] = cfg.dilation;

    // Compute output spatial dimensions
    let h_out = (h_in + 2 * pad_h - dil_h * (kh - 1) - 1) / stride_h + 1;
    let w_out = (w_in + 2 * pad_w - dil_w * (kw - 1) - 1) / stride_w + 1;

    // Create cuDNN handle (lightweight per-call, since Cudnn is !Send+!Sync)
    let cudnn = Cudnn::new(stream.clone()).map_err(cudnn_err)?;

    // Create descriptors
    let x_desc = cudnn
        .create_4d_tensor::<f32>(
            cudnn::sys::cudnnTensorFormat_t::CUDNN_TENSOR_NCHW,
            [n as i32, c_in as i32, h_in as i32, w_in as i32],
        )
        .map_err(cudnn_err)?;

    let w_desc = cudnn
        .create_4d_filter::<f32>(
            cudnn::sys::cudnnTensorFormat_t::CUDNN_TENSOR_NCHW,
            [
                c_out as i32,
                (c_in / cfg.groups) as i32,
                kh as i32,
                kw as i32,
            ],
        )
        .map_err(cudnn_err)?;

    let mut conv_desc = cudnn
        .create_conv2d::<f32>(
            [pad_h as i32, pad_w as i32],
            [stride_h as i32, stride_w as i32],
            [dil_h as i32, dil_w as i32],
            cudnn::sys::cudnnConvolutionMode_t::CUDNN_CROSS_CORRELATION,
        )
        .map_err(cudnn_err)?;

    let y_desc = cudnn
        .create_4d_tensor::<f32>(
            cudnn::sys::cudnnTensorFormat_t::CUDNN_TENSOR_NCHW,
            [n as i32, c_out as i32, h_out as i32, w_out as i32],
        )
        .map_err(cudnn_err)?;

    // Set group count if > 1
    if cfg.groups > 1 {
        conv_desc
            .set_group_count(cfg.groups as i32)
            .map_err(cudnn_err)?;
    }

    // Build forward op
    let conv_fwd = ConvForward {
        conv: &conv_desc,
        x: &x_desc,
        w: &w_desc,
        y: &y_desc,
    };

    // Pick algorithm and allocate workspace
    let algo = conv_fwd.pick_algorithm().map_err(cudnn_err)?;
    let ws_size = conv_fwd.get_workspace_size(algo).map_err(cudnn_err)?;
    let mut workspace = stream
        .alloc_zeros::<u8>(ws_size.max(1))
        .map_err(driver_err)?;

    // Allocate output
    let out_elems = n * c_out * h_out * w_out;
    let mut y = stream.alloc_zeros::<f32>(out_elems).map_err(driver_err)?;

    let x_data = input.as_f32();
    let w_data = weight.as_f32();

    // Launch convolution
    unsafe {
        conv_fwd
            .launch(
                algo,
                Some(&mut workspace),
                (1.0f32, 0.0f32),
                x_data,
                w_data,
                &mut y,
            )
            .map_err(cudnn_err)?;
    }

    // Add bias if present: y[n, c, h, w] += bias[c]
    if let Some(bias_storage) = bias {
        add_bias_nchw(stream, &mut y, bias_storage, n, c_out, h_out * w_out)?;
    }

    Ok(CudaStorage::F32(y))
}

/// Add bias with shape [C] to output with shape [N, C, H*W] via host fallback.
///
/// A proper implementation would use a CUDA kernel, but this keeps things
/// simple and correct. The bias add is memory-bound and small relative to
/// the convolution itself.
fn add_bias_nchw(
    stream: &Arc<CudaStream>,
    output: &mut cudarc::driver::CudaSlice<f32>,
    bias: &CudaStorage,
    n: usize,
    c: usize,
    hw: usize,
) -> Result<()> {
    let bias_data = bias.as_f32();
    let bias_host: Vec<f32> = stream.memcpy_dtov(bias_data).map_err(driver_err)?;
    let mut out_host: Vec<f32> = stream.memcpy_dtov(output).map_err(driver_err)?;

    for batch in 0..n {
        for ch in 0..c {
            let b = bias_host[ch];
            let base = batch * c * hw + ch * hw;
            for i in 0..hw {
                out_host[base + i] += b;
            }
        }
    }

    stream
        .memcpy_htod(&out_host, output)
        .map_err(driver_err)?;
    Ok(())
}
