//! Normalization operations: group norm and layer norm.
//!
//! cuDNN does not directly provide group_norm or layer_norm, so these are
//! implemented using custom PTX kernels (see `kernels.rs`).
//!
//! - **layer_norm**: Each row of the last `norm_size` elements is normalized
//!   independently, then scaled by weight and shifted by bias.
//! - **group_norm**: For NCHW input, channels are divided into `num_groups`
//!   groups. Each (batch, group) pair is normalized independently, then
//!   per-channel weight and bias are applied.

use std::sync::Arc;

use bocchi_core::{BocchiError, DType, Result, Shape};
use cudarc::driver::{CudaModule, CudaStream, LaunchConfig};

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
    if dtype != DType::F32 {
        return Err(BocchiError::BackendError(format!(
            "layer_norm: only f32 supported, got {dtype}"
        )));
    }

    let total = input_shape.num_elements();
    let norm_size = weight.len();
    if norm_size == 0 || total % norm_size != 0 {
        return Err(BocchiError::InvalidShape(format!(
            "layer_norm: total elements ({total}) not divisible by norm_size ({norm_size})"
        )));
    }
    let n_rows = (total / norm_size) as u32;

    let in_data = input.as_f32();
    let w_data = weight.as_f32();
    let b_data = bias.as_f32();
    let mut output = stream.alloc_zeros::<f32>(total).map_err(driver_err)?;

    let func = module
        .load_function("layer_norm_f32")
        .map_err(driver_err)?;

    let cfg = launch_cfg(n_rows);
    let norm_size_u32 = norm_size as u32;
    let eps_f32 = eps as f32;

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
    if dtype != DType::F32 {
        return Err(BocchiError::BackendError(format!(
            "group_norm: only f32 supported, got {dtype}"
        )));
    }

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

    let in_data = input.as_f32();
    let w_data = weight.as_f32();
    let b_data = bias.as_f32();
    let mut output = stream.alloc_zeros::<f32>(total).map_err(driver_err)?;

    let func = module
        .load_function("group_norm_f32")
        .map_err(driver_err)?;

    let cfg = launch_cfg(total_threads);
    let batch_u32 = batch as u32;
    let channels_u32 = channels as u32;
    let spatial_u32 = spatial as u32;
    let num_groups_u32 = num_groups as u32;
    let eps_f32 = eps as f32;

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
