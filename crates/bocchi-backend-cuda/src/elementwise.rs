//! Element-wise ops dispatched via custom PTX kernels.
//!
//! Each function loads the PTX module (once per `CudaBackend` lifetime),
//! obtains the kernel function, and launches it with the appropriate
//! grid/block configuration.
//!
//! cudarc 0.16 API:
//!   - `ctx.load_module(Ptx::from_src(ptx_string))` -> `Arc<CudaModule>`
//!   - `module.load_function("name")` -> `CudaFunction`
//!   - `stream.launch_builder(&func).arg(&x).arg(&y).launch(cfg)`

use std::sync::Arc;

use bocchi_core::{BocchiError, DType, Result, Shape};
use cudarc::driver::{CudaModule, CudaStream, LaunchConfig};
use cudarc::nvrtc::Ptx;

use crate::kernels;
use crate::memory::driver_err;
use crate::storage::CudaStorage;

/// Standard block size for 1-D kernels.
const BLOCK_SIZE: u32 = 256;

/// Compute the LaunchConfig for `n` elements.
fn launch_cfg(n: u32) -> LaunchConfig {
    LaunchConfig {
        grid_dim: ((n + BLOCK_SIZE - 1) / BLOCK_SIZE, 1, 1),
        block_dim: (BLOCK_SIZE, 1, 1),
        shared_mem_bytes: 0,
    }
}

/// Cast storage to f32 if needed, returning (f32_storage, true) if a cast was performed,
/// or (original_ref, false) if already f32.
fn ensure_f32(
    stream: &Arc<CudaStream>,
    storage: &CudaStorage,
    dtype: DType,
) -> Result<(CudaStorage, bool)> {
    match dtype {
        DType::F32 => {
            // Clone the storage so we have an owned value
            Ok((crate::memory::clone_storage(stream, storage)?, false))
        }
        DType::F16 | DType::BF16 => {
            let f32_storage = crate::memory::cast(stream, storage, dtype, DType::F32)?;
            Ok((f32_storage, true))
        }
        other => Err(BocchiError::BackendError(format!(
            "unsupported dtype for elementwise op: {other}"
        ))),
    }
}

/// Cast f32 result back to the original dtype if needed.
fn cast_back(
    stream: &Arc<CudaStream>,
    storage: CudaStorage,
    target_dtype: DType,
    was_cast: bool,
) -> Result<CudaStorage> {
    if was_cast {
        crate::memory::cast(stream, &storage, DType::F32, target_dtype)
    } else {
        Ok(storage)
    }
}

// ---------------------------------------------------------------------------
// Unary ops  (input*, output*, n)
// ---------------------------------------------------------------------------

macro_rules! impl_unary {
    ($fn_name:ident, $kernel_name:expr) => {
        pub fn $fn_name(
            module: &Arc<CudaModule>,
            stream: &Arc<CudaStream>,
            a: &CudaStorage,
            shape: &Shape,
            dtype: DType,
        ) -> Result<CudaStorage> {
            let (a_f32, was_cast) = ensure_f32(stream, a, dtype)?;
            let n = shape.num_elements() as u32;
            let input = a_f32.as_f32();
            let mut output = stream.alloc_zeros::<f32>(n as usize).map_err(driver_err)?;

            let func = module
                .load_function($kernel_name)
                .map_err(driver_err)?;

            let cfg = launch_cfg(n);

            unsafe {
                stream
                    .launch_builder(&func)
                    .arg(input)
                    .arg(&mut output)
                    .arg(&n)
                    .launch(cfg)
                    .map_err(driver_err)?;
            }

            cast_back(stream, CudaStorage::F32(output), dtype, was_cast)
        }
    };
}

impl_unary!(neg, "neg_f32");
impl_unary!(abs, "abs_f32");
impl_unary!(sqrt, "sqrt_f32");
impl_unary!(gelu, "gelu_f32");
impl_unary!(silu, "silu_f32");
impl_unary!(sigmoid, "sigmoid_f32");

// ---------------------------------------------------------------------------
// Binary ops  (a*, b*, output*, n)
// ---------------------------------------------------------------------------

macro_rules! impl_binary {
    ($fn_name:ident, $kernel_name:expr) => {
        pub fn $fn_name(
            module: &Arc<CudaModule>,
            stream: &Arc<CudaStream>,
            a: &CudaStorage,
            b: &CudaStorage,
            shape: &Shape,
            dtype: DType,
        ) -> Result<CudaStorage> {
            let (a_f32, was_cast) = ensure_f32(stream, a, dtype)?;
            let (b_f32, _) = ensure_f32(stream, b, dtype)?;
            let n = shape.num_elements() as u32;
            let a_data = a_f32.as_f32();
            let b_data = b_f32.as_f32();
            let mut output = stream.alloc_zeros::<f32>(n as usize).map_err(driver_err)?;

            let func = module
                .load_function($kernel_name)
                .map_err(driver_err)?;

            let cfg = launch_cfg(n);

            unsafe {
                stream
                    .launch_builder(&func)
                    .arg(a_data)
                    .arg(b_data)
                    .arg(&mut output)
                    .arg(&n)
                    .launch(cfg)
                    .map_err(driver_err)?;
            }

            cast_back(stream, CudaStorage::F32(output), dtype, was_cast)
        }
    };
}

impl_binary!(add, "add_f32");
impl_binary!(sub, "sub_f32");
impl_binary!(mul, "mul_f32");
impl_binary!(div, "div_f32");

// ---------------------------------------------------------------------------
// Scalar ops  (input*, output*, scalar, n)
// ---------------------------------------------------------------------------

macro_rules! impl_scalar {
    ($fn_name:ident, $kernel_name:expr) => {
        pub fn $fn_name(
            module: &Arc<CudaModule>,
            stream: &Arc<CudaStream>,
            a: &CudaStorage,
            scalar: f64,
            shape: &Shape,
            dtype: DType,
        ) -> Result<CudaStorage> {
            let (a_f32, was_cast) = ensure_f32(stream, a, dtype)?;
            let n = shape.num_elements() as u32;
            let s = scalar as f32;
            let input = a_f32.as_f32();
            let mut output = stream.alloc_zeros::<f32>(n as usize).map_err(driver_err)?;

            let func = module
                .load_function($kernel_name)
                .map_err(driver_err)?;

            let cfg = launch_cfg(n);

            unsafe {
                stream
                    .launch_builder(&func)
                    .arg(input)
                    .arg(&mut output)
                    .arg(&s)
                    .arg(&n)
                    .launch(cfg)
                    .map_err(driver_err)?;
            }

            cast_back(stream, CudaStorage::F32(output), dtype, was_cast)
        }
    };
}

impl_scalar!(add_scalar, "add_scalar_f32");
impl_scalar!(mul_scalar, "mul_scalar_f32");

// ---------------------------------------------------------------------------
// Reduce: sum along a dimension
// ---------------------------------------------------------------------------

/// Sum reduction along `dim`. Flattens the tensor into (outer, inner) and
/// reduces each row.
pub fn sum(
    module: &Arc<CudaModule>,
    stream: &Arc<CudaStream>,
    a: &CudaStorage,
    shape: &Shape,
    dtype: DType,
    dim: usize,
) -> Result<CudaStorage> {
    if dtype != DType::F32 {
        let (a_f32, _) = ensure_f32(stream, a, dtype)?;
        let result = sum(module, stream, &a_f32, shape, DType::F32, dim)?;
        return crate::memory::cast(stream, &result, DType::F32, dtype);
    }
    let dims = shape.dims();
    if dim >= dims.len() {
        return Err(BocchiError::InvalidShape(format!(
            "sum dim {dim} out of range for shape {shape}"
        )));
    }

    let inner_size = dims[dim];
    let outer_size: usize = dims[..dim].iter().product();
    let tail_size: usize = dims[dim + 1..].iter().product();

    if tail_size != 1 {
        // Non-last-dim reduction: download, compute on CPU, re-upload.
        return sum_host_fallback(stream, a, shape, dim);
    }

    let n = outer_size as u32;
    let input = a.as_f32();
    let mut output = stream.alloc_zeros::<f32>(outer_size).map_err(driver_err)?;

    let func = module
        .load_function("sum_reduce_f32")
        .map_err(driver_err)?;

    let cfg = launch_cfg(n);

    unsafe {
        stream
            .launch_builder(&func)
            .arg(input)
            .arg(&mut output)
            .arg(&(inner_size as u32))
            .arg(&(outer_size as u32))
            .launch(cfg)
            .map_err(driver_err)?;
    }

    Ok(CudaStorage::F32(output))
}

/// Fallback: download, sum on CPU, re-upload.
fn sum_host_fallback(
    stream: &Arc<CudaStream>,
    a: &CudaStorage,
    shape: &Shape,
    dim: usize,
) -> Result<CudaStorage> {
    let data: Vec<f32> = crate::memory::to_host_f32(stream, a)?;
    let dims = shape.dims();

    let outer: usize = dims[..dim].iter().product();
    let reduce_size = dims[dim];
    let inner: usize = dims[dim + 1..].iter().product();

    let out_len = outer * inner;
    let mut out = vec![0.0f32; out_len];

    for o in 0..outer {
        for i in 0..inner {
            let mut acc = 0.0f32;
            for r in 0..reduce_size {
                let idx = o * reduce_size * inner + r * inner + i;
                acc += data[idx];
            }
            out[o * inner + i] = acc;
        }
    }

    crate::memory::from_host_f32(stream, &out)
}

/// Mean reduction along `dim`.
pub fn mean(
    module: &Arc<CudaModule>,
    stream: &Arc<CudaStream>,
    a: &CudaStorage,
    shape: &Shape,
    dtype: DType,
    dim: usize,
) -> Result<CudaStorage> {
    let reduce_size = shape.dims()[dim];
    let sum_storage = sum(module, stream, a, shape, dtype, dim)?;

    // Build shape for the result (dim removed)
    let mut out_dims: Vec<usize> = shape.dims().to_vec();
    out_dims.remove(dim);
    if out_dims.is_empty() {
        out_dims.push(1);
    }
    let out_shape = Shape::new(out_dims);

    // Divide by reduce_size
    mul_scalar(
        module,
        stream,
        &sum_storage,
        1.0 / reduce_size as f64,
        &out_shape,
        dtype,
    )
}

// ---------------------------------------------------------------------------
// Transpose via custom kernel
// ---------------------------------------------------------------------------

/// General transpose of two dimensions.
pub fn transpose(
    module: &Arc<CudaModule>,
    stream: &Arc<CudaStream>,
    storage: &CudaStorage,
    shape: &Shape,
    dim0: usize,
    dim1: usize,
    dtype: DType,
) -> Result<CudaStorage> {
    if dtype != DType::F32 {
        let (s_f32, _) = ensure_f32(stream, storage, dtype)?;
        let result = transpose(module, stream, &s_f32, shape, dim0, dim1, DType::F32)?;
        return crate::memory::cast(stream, &result, DType::F32, dtype);
    }

    let dims = shape.dims();
    let rank = dims.len();
    if dim0 >= rank || dim1 >= rank {
        return Err(BocchiError::InvalidShape(format!(
            "transpose dims ({dim0}, {dim1}) out of range for rank {rank}"
        )));
    }
    if dim0 == dim1 {
        return crate::memory::clone_storage(stream, storage);
    }

    let total = shape.num_elements();

    // Build permutation
    let mut perm: Vec<usize> = (0..rank).collect();
    perm.swap(dim0, dim1);

    // New (dst) shape
    let mut new_dims = dims.to_vec();
    new_dims.swap(dim0, dim1);
    let dst_shape = Shape::new(new_dims);
    let dst_strides = dst_shape.strides();

    // src strides permuted
    let src_strides = shape.strides();
    let src_strides_perm: Vec<u32> = perm.iter().map(|&d| src_strides[d] as u32).collect();
    let dst_strides_u32: Vec<u32> = dst_strides.iter().map(|&s| s as u32).collect();

    // Upload metadata arrays to device
    let dst_strides_dev = stream.memcpy_stod(&dst_strides_u32).map_err(driver_err)?;
    let src_strides_perm_dev = stream
        .memcpy_stod(&src_strides_perm)
        .map_err(driver_err)?;

    let input = storage.as_f32();
    let mut output = stream.alloc_zeros::<f32>(total).map_err(driver_err)?;

    let func = module
        .load_function("transpose_f32")
        .map_err(driver_err)?;

    let n = total as u32;
    let cfg = launch_cfg(n);
    let nd = rank as u32;

    unsafe {
        stream
            .launch_builder(&func)
            .arg(input)
            .arg(&mut output)
            .arg(&n)
            .arg(&nd)
            .arg(&dst_strides_dev)
            .arg(&src_strides_perm_dev)
            .launch(cfg)
            .map_err(driver_err)?;
    }

    Ok(CudaStorage::F32(output))
}

// ---------------------------------------------------------------------------
// Cat -- concatenate along a dimension
// ---------------------------------------------------------------------------

/// Concatenate multiple storages along `dim`.
pub fn cat(
    stream: &Arc<CudaStream>,
    storages: &[&CudaStorage],
    shapes: &[&Shape],
    dim: usize,
    dtype: DType,
) -> Result<CudaStorage> {
    if dtype != DType::F32 {
        // Cast all inputs to f32, cat, then cast back
        let f32_storages: Vec<CudaStorage> = storages.iter()
            .map(|s| crate::memory::cast(stream, s, dtype, DType::F32))
            .collect::<Result<Vec<_>>>()?;
        let f32_refs: Vec<&CudaStorage> = f32_storages.iter().collect();
        let result = cat(stream, &f32_refs, shapes, dim, DType::F32)?;
        return crate::memory::cast(stream, &result, DType::F32, dtype);
    }
    if storages.is_empty() {
        return Err(BocchiError::InvalidShape("cat: empty input list".into()));
    }

    let rank = shapes[0].dims().len();
    if dim >= rank {
        return Err(BocchiError::InvalidShape(format!(
            "cat dim {dim} out of range for rank {rank}"
        )));
    }

    // Compute output shape
    let mut out_dims = shapes[0].dims().to_vec();
    let mut total_dim = 0usize;
    for s in shapes {
        total_dim += s.dims()[dim];
    }
    out_dims[dim] = total_dim;
    let out_total: usize = out_dims.iter().product();

    // Host round-trip for simplicity.
    let mut all_data: Vec<Vec<f32>> = Vec::with_capacity(storages.len());
    for s in storages {
        all_data.push(crate::memory::to_host_f32(stream, s)?);
    }

    let outer: usize = shapes[0].dims()[..dim].iter().product();
    let inner: usize = shapes[0].dims()[dim + 1..].iter().product();

    let mut out = vec![0.0f32; out_total];

    let mut dst_offset = 0usize;
    for o in 0..outer {
        for (t, s) in shapes.iter().enumerate() {
            let chunk_dim = s.dims()[dim];
            let chunk_len = chunk_dim * inner;
            let src_outer_stride: usize = s.dims()[dim..].iter().product();
            let src_start = o * src_outer_stride;
            out[dst_offset..dst_offset + chunk_len]
                .copy_from_slice(&all_data[t][src_start..src_start + chunk_len]);
            dst_offset += chunk_len;
        }
    }

    crate::memory::from_host_f32(stream, &out)
}

// ---------------------------------------------------------------------------
// Chunk -- split along a dimension
// ---------------------------------------------------------------------------

/// Split storage into `chunks` pieces along `dim`.
pub fn chunk(
    stream: &Arc<CudaStream>,
    storage: &CudaStorage,
    shape: &Shape,
    chunks: usize,
    dim: usize,
    dtype: DType,
) -> Result<Vec<CudaStorage>> {
    if dtype != DType::F32 {
        let (s_f32, _) = ensure_f32(stream, storage, dtype)?;
        let results_f32 = chunk(stream, &s_f32, shape, chunks, dim, DType::F32)?;
        return results_f32.into_iter()
            .map(|r| crate::memory::cast(stream, &r, DType::F32, dtype))
            .collect::<Result<Vec<_>>>();
    }
    let dims = shape.dims();
    if dim >= dims.len() {
        return Err(BocchiError::InvalidShape(format!(
            "chunk dim {dim} out of range for shape {shape}"
        )));
    }

    let dim_size = dims[dim];
    let chunk_size = (dim_size + chunks - 1) / chunks;

    // Host round-trip
    let data = crate::memory::to_host_f32(stream, storage)?;
    let outer: usize = dims[..dim].iter().product();
    let inner: usize = dims[dim + 1..].iter().product();

    let mut results = Vec::new();
    let mut offset = 0usize;

    for _c in 0..chunks {
        let this_chunk = if offset + chunk_size <= dim_size {
            chunk_size
        } else {
            dim_size - offset
        };
        if this_chunk == 0 {
            break;
        }

        let chunk_total = outer * this_chunk * inner;
        let mut chunk_data = vec![0.0f32; chunk_total];

        for o in 0..outer {
            let src_start = o * dim_size * inner + offset * inner;
            let dst_start = o * this_chunk * inner;
            let len = this_chunk * inner;
            chunk_data[dst_start..dst_start + len]
                .copy_from_slice(&data[src_start..src_start + len]);
        }

        results.push(crate::memory::from_host_f32(stream, &chunk_data)?);
        offset += this_chunk;
    }

    Ok(results)
}

// ---------------------------------------------------------------------------
// Public helper for loading the module (used by other submodules)
// ---------------------------------------------------------------------------

/// Load the elementwise PTX module. Called once during `CudaBackend::new`.
pub fn load_elementwise_module(
    ctx: &Arc<cudarc::driver::CudaContext>,
) -> Result<Arc<CudaModule>> {
    let ptx = Ptx::from_src(kernels::ELEMENTWISE_PTX);
    ctx.load_module(ptx).map_err(driver_err)
}
