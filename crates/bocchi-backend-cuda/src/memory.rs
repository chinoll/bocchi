//! Memory management helpers: alloc, copy, cast, host<->device transfer.

use std::sync::Arc;

use bocchi_core::{BocchiError, DType, Result};
use cudarc::driver::CudaStream;

use crate::storage::CudaStorage;

/// Helper to convert a cudarc `DriverError` into a `BocchiError`.
pub(crate) fn driver_err(e: cudarc::driver::DriverError) -> BocchiError {
    BocchiError::BackendError(format!("CUDA driver: {e}"))
}

// ---------------------------------------------------------------------------
// Allocation
// ---------------------------------------------------------------------------

/// Allocate zeroed device memory for `num_elements` of the given dtype.
pub fn alloc(stream: &Arc<CudaStream>, num_elements: usize, dtype: DType) -> Result<CudaStorage> {
    match dtype {
        DType::F32 => {
            let s = stream.alloc_zeros::<f32>(num_elements).map_err(driver_err)?;
            Ok(CudaStorage::F32(s))
        }
        DType::F16 => {
            let s = stream
                .alloc_zeros::<half::f16>(num_elements)
                .map_err(driver_err)?;
            Ok(CudaStorage::F16(s))
        }
        DType::BF16 => {
            let s = stream
                .alloc_zeros::<half::bf16>(num_elements)
                .map_err(driver_err)?;
            Ok(CudaStorage::BF16(s))
        }
        other => Err(BocchiError::BackendError(format!(
            "CUDA alloc: unsupported dtype {other}"
        ))),
    }
}

// ---------------------------------------------------------------------------
// Device -> Device copy
// ---------------------------------------------------------------------------

/// Copy data from `src` into `dst`. Both must have the same dtype and length.
pub fn copy(
    stream: &Arc<CudaStream>,
    src: &CudaStorage,
    dst: &mut CudaStorage,
) -> Result<()> {
    match (src, dst) {
        (CudaStorage::F32(s), CudaStorage::F32(d)) => {
            stream.memcpy_dtod(s, d).map_err(driver_err)
        }
        (CudaStorage::F16(s), CudaStorage::F16(d)) => {
            stream.memcpy_dtod(s, d).map_err(driver_err)
        }
        (CudaStorage::BF16(s), CudaStorage::BF16(d)) => {
            stream.memcpy_dtod(s, d).map_err(driver_err)
        }
        _ => Err(BocchiError::BackendError(
            "copy: dtype mismatch between src and dst".into(),
        )),
    }
}

// ---------------------------------------------------------------------------
// Clone (device -> new device alloc)
// ---------------------------------------------------------------------------

/// Clone a device buffer into a new allocation.
pub fn clone_storage(stream: &Arc<CudaStream>, src: &CudaStorage) -> Result<CudaStorage> {
    match src {
        CudaStorage::F32(s) => {
            let d = stream.clone_dtod(s).map_err(driver_err)?;
            Ok(CudaStorage::F32(d))
        }
        CudaStorage::F16(s) => {
            let d = stream.clone_dtod(s).map_err(driver_err)?;
            Ok(CudaStorage::F16(d))
        }
        CudaStorage::BF16(s) => {
            let d = stream.clone_dtod(s).map_err(driver_err)?;
            Ok(CudaStorage::BF16(d))
        }
    }
}

// ---------------------------------------------------------------------------
// Host -> Device
// ---------------------------------------------------------------------------

/// Upload an `f32` slice to a new device allocation.
pub fn from_host_f32(stream: &Arc<CudaStream>, data: &[f32]) -> Result<CudaStorage> {
    let s = stream.memcpy_stod(data).map_err(driver_err)?;
    Ok(CudaStorage::F32(s))
}

/// Upload an `f16` slice to a new device allocation.
pub fn from_host_f16(stream: &Arc<CudaStream>, data: &[half::f16]) -> Result<CudaStorage> {
    let s = stream.memcpy_stod(data).map_err(driver_err)?;
    Ok(CudaStorage::F16(s))
}

/// Upload a `bf16` slice to a new device allocation.
pub fn from_host_bf16(stream: &Arc<CudaStream>, data: &[half::bf16]) -> Result<CudaStorage> {
    let s = stream.memcpy_stod(data).map_err(driver_err)?;
    Ok(CudaStorage::BF16(s))
}

// ---------------------------------------------------------------------------
// Device -> Host
// ---------------------------------------------------------------------------

/// Download device storage to a host `Vec<f32>`.
///
/// If the storage is f16 or bf16, elements are converted to f32 on the CPU
/// side after download.
pub fn to_host_f32(stream: &Arc<CudaStream>, storage: &CudaStorage) -> Result<Vec<f32>> {
    match storage {
        CudaStorage::F32(s) => stream.memcpy_dtov(s).map_err(driver_err),
        CudaStorage::F16(s) => {
            let host: Vec<half::f16> = stream.memcpy_dtov(s).map_err(driver_err)?;
            Ok(host.iter().map(|v| v.to_f32()).collect())
        }
        CudaStorage::BF16(s) => {
            let host: Vec<half::bf16> = stream.memcpy_dtov(s).map_err(driver_err)?;
            Ok(host.iter().map(|v| v.to_f32()).collect())
        }
    }
}

// ---------------------------------------------------------------------------
// Cast between dtypes
// ---------------------------------------------------------------------------

/// Cast storage from one dtype to another.
///
/// This performs a host round-trip: download as f32, then re-upload in the
/// target dtype. For large tensors a device-side kernel would be faster, but
/// this is correct and simple.
pub fn cast(
    stream: &Arc<CudaStream>,
    storage: &CudaStorage,
    src_dtype: DType,
    dst_dtype: DType,
) -> Result<CudaStorage> {
    if src_dtype == dst_dtype {
        return clone_storage(stream, storage);
    }

    // Bring to host as f32
    let f32_vec = to_host_f32(stream, storage)?;

    match dst_dtype {
        DType::F32 => from_host_f32(stream, &f32_vec),
        DType::F16 => {
            let f16_vec: Vec<half::f16> =
                f32_vec.iter().map(|&v| half::f16::from_f32(v)).collect();
            from_host_f16(stream, &f16_vec)
        }
        DType::BF16 => {
            let bf16_vec: Vec<half::bf16> =
                f32_vec.iter().map(|&v| half::bf16::from_f32(v)).collect();
            let s = stream.memcpy_stod(&bf16_vec).map_err(driver_err)?;
            Ok(CudaStorage::BF16(s))
        }
        other => Err(BocchiError::BackendError(format!(
            "CUDA cast: unsupported target dtype {other}"
        ))),
    }
}
