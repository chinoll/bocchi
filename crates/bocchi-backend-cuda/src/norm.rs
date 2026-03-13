//! Normalization operations: group norm and layer norm.
//!
//! These remain as custom PTX kernels despite the cuDNN migration of other
//! elementwise ops. cuDNN's `cudnnNormalizationForwardInference` requires
//! pre-computed running mean/variance (batch-norm style), but layer_norm
//! and group_norm compute per-sample statistics on-the-fly. cuDNN also
//! lacks a direct group_norm mode. The custom PTX kernels handle arbitrary
//! norm sizes and fuse the mean/var computation with the affine transform.
//!
//! - **layer_norm**: Each row of the last `norm_size` elements is normalized
//!   independently, then scaled by weight and shifted by bias.
//! - **group_norm**: For NCHW input, channels are divided into `num_groups`
//!   groups. Each (batch, group) pair is normalized independently, then
//!   per-channel weight and bias are applied.
//!
//! F16/BF16 operations dispatch to native half-precision PTX kernels that
//! load in native format, accumulate in f32 registers, and store back in
//! native format -- no separate cast buffers are allocated.

use std::sync::Arc;

use bocchi_core::{BocchiError, DType, Result, Shape};
use cudarc::driver::{CudaModule, CudaStream, LaunchConfig, PushKernelArg};

use crate::memory::driver_err;
use crate::storage::CudaStorage;

const BLOCK_SIZE: u32 = 256;

fn launch_cfg(n: u32) -> LaunchConfig {
    LaunchConfig {
        grid_dim: ((n + BLOCK_SIZE - 1) / BLOCK_SIZE, 1, 1),
        block_dim: (BLOCK_SIZE, 1, 1),
        shared_mem_bytes: 0,
    }
}

/// Return the kernel name suffix for a given dtype.
fn dtype_suffix(dtype: DType) -> &'static str {
    match dtype {
        DType::F32 => "f32",
        DType::F16 => "f16",
        DType::BF16 => "bf16",
        _ => "unsupported",
    }
}

// ---------------------------------------------------------------------------
// Layer Norm
// ---------------------------------------------------------------------------

/// Layer normalization.
///
/// `input_shape`: arbitrary, but weight and bias must have length equal to
/// the product of the last N dimensions that are being normalized. By
/// convention, `weight.len()` determines the normalization size.
pub fn layer_norm(
    module: &Arc<CudaModule>,
    stream: &Arc<CudaStream>,
    input: &CudaStorage,
    input_shape: &Shape,
    weight: &CudaStorage,
    bias: &CudaStorage,
    eps: f64,
    dtype: DType,
) -> Result<CudaStorage> {
    let total = input_shape.num_elements();
    let norm_size = weight.len();
    if norm_size == 0 || total % norm_size != 0 {
        return Err(BocchiError::InvalidShape(format!(
            "layer_norm: total elements ({total}) not divisible by norm_size ({norm_size})"
        )));
    }
    let n_rows = (total / norm_size) as u32;

    let kernel_name = format!("layer_norm_{}", dtype_suffix(dtype));
    let func = module.load_function(&kernel_name).map_err(driver_err)?;

    let cfg = launch_cfg(n_rows);
    let norm_size_u32 = norm_size as u32;
    let eps_f32 = eps as f32;

    match dtype {
        DType::F32 => {
            let in_data = input.as_f32();
            let w_data = weight.as_f32();
            let b_data = bias.as_f32();
            let mut output = stream.alloc_zeros::<f32>(total).map_err(driver_err)?;

            unsafe {
                stream
                    .launch_builder(&func)
                    .arg(in_data)
                    .arg(w_data)
                    .arg(b_data)
                    .arg(&mut output)
                    .arg(&n_rows)
                    .arg(&norm_size_u32)
                    .arg(&eps_f32)
                    .launch(cfg)
                    .map_err(driver_err)?;
            }
            Ok(CudaStorage::F32(output))
        }
        DType::F16 => {
            let in_data = input.as_f16();
            let w_data = weight.as_f16();
            let b_data = bias.as_f16();
            let mut output = stream
                .alloc_zeros::<half::f16>(total)
                .map_err(driver_err)?;

            unsafe {
                stream
                    .launch_builder(&func)
                    .arg(in_data)
                    .arg(w_data)
                    .arg(b_data)
                    .arg(&mut output)
                    .arg(&n_rows)
                    .arg(&norm_size_u32)
                    .arg(&eps_f32)
                    .launch(cfg)
                    .map_err(driver_err)?;
            }
            Ok(CudaStorage::F16(output))
        }
        DType::BF16 => {
            let in_data = input.as_bf16();
            let w_data = weight.as_bf16();
            let b_data = bias.as_bf16();
            let mut output = stream
                .alloc_zeros::<half::bf16>(total)
                .map_err(driver_err)?;

            unsafe {
                stream
                    .launch_builder(&func)
                    .arg(in_data)
                    .arg(w_data)
                    .arg(b_data)
                    .arg(&mut output)
                    .arg(&n_rows)
                    .arg(&norm_size_u32)
                    .arg(&eps_f32)
                    .launch(cfg)
                    .map_err(driver_err)?;
            }
            Ok(CudaStorage::BF16(output))
        }
        other => Err(BocchiError::BackendError(format!(
            "layer_norm: unsupported dtype {other}"
        ))),
    }
}

// ---------------------------------------------------------------------------
// Group Norm
// ---------------------------------------------------------------------------

/// Group normalization for NCHW tensors.
///
/// `input_shape`: [N, C, H, W] (or [N, C, *spatial])
/// `weight`, `bias`: [C]
/// `num_groups`: number of groups (must divide C evenly)
pub fn group_norm(
    module: &Arc<CudaModule>,
    stream: &Arc<CudaStream>,
    input: &CudaStorage,
    input_shape: &Shape,
    weight: &CudaStorage,
    bias: &CudaStorage,
    num_groups: usize,
    eps: f64,
    dtype: DType,
) -> Result<CudaStorage> {
    let dims = input_shape.dims();
    if dims.len() < 2 {
        return Err(BocchiError::InvalidShape(
            "group_norm requires at least 2-D input (N, C, ...)".into(),
        ));
    }

    let batch = dims[0];
    let channels = dims[1];
    let spatial: usize = dims[2..].iter().product();

    if channels % num_groups != 0 {
        return Err(BocchiError::InvalidShape(format!(
            "group_norm: channels ({channels}) not divisible by num_groups ({num_groups})"
        )));
    }

    let total = input_shape.num_elements();
    let total_threads = (batch * num_groups) as u32;

    let kernel_name = format!("group_norm_{}", dtype_suffix(dtype));
    let func = module.load_function(&kernel_name).map_err(driver_err)?;

    let cfg = launch_cfg(total_threads);
    let batch_u32 = batch as u32;
    let channels_u32 = channels as u32;
    let spatial_u32 = spatial as u32;
    let num_groups_u32 = num_groups as u32;
    let eps_f32 = eps as f32;

    match dtype {
        DType::F32 => {
            let in_data = input.as_f32();
            let w_data = weight.as_f32();
            let b_data = bias.as_f32();
            let mut output = stream.alloc_zeros::<f32>(total).map_err(driver_err)?;

            unsafe {
                stream
                    .launch_builder(&func)
                    .arg(in_data)
                    .arg(w_data)
                    .arg(b_data)
                    .arg(&mut output)
                    .arg(&batch_u32)
                    .arg(&channels_u32)
                    .arg(&spatial_u32)
                    .arg(&num_groups_u32)
                    .arg(&eps_f32)
                    .launch(cfg)
                    .map_err(driver_err)?;
            }
            Ok(CudaStorage::F32(output))
        }
        DType::F16 => {
            let in_data = input.as_f16();
            let w_data = weight.as_f16();
            let b_data = bias.as_f16();
            let mut output = stream
                .alloc_zeros::<half::f16>(total)
                .map_err(driver_err)?;

            unsafe {
                stream
                    .launch_builder(&func)
                    .arg(in_data)
                    .arg(w_data)
                    .arg(b_data)
                    .arg(&mut output)
                    .arg(&batch_u32)
                    .arg(&channels_u32)
                    .arg(&spatial_u32)
                    .arg(&num_groups_u32)
                    .arg(&eps_f32)
                    .launch(cfg)
                    .map_err(driver_err)?;
            }
            Ok(CudaStorage::F16(output))
        }
        DType::BF16 => {
            let in_data = input.as_bf16();
            let w_data = weight.as_bf16();
            let b_data = bias.as_bf16();
            let mut output = stream
                .alloc_zeros::<half::bf16>(total)
                .map_err(driver_err)?;

            unsafe {
                stream
                    .launch_builder(&func)
                    .arg(in_data)
                    .arg(w_data)
                    .arg(b_data)
                    .arg(&mut output)
                    .arg(&batch_u32)
                    .arg(&channels_u32)
                    .arg(&spatial_u32)
                    .arg(&num_groups_u32)
                    .arg(&eps_f32)
                    .launch(cfg)
                    .map_err(driver_err)?;
            }
            Ok(CudaStorage::BF16(output))
        }
        other => Err(BocchiError::BackendError(format!(
            "group_norm: unsupported dtype {other}"
        ))),
    }
}
