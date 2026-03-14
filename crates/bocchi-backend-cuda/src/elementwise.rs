//! Element-wise ops dispatched via custom PTX kernels.
//!
//! Each function loads the PTX module (once per `CudaBackend` lifetime),
//! obtains the kernel function, and launches it with the appropriate
//! grid/block configuration.
//!
//! F16/BF16 operations dispatch to native half-precision PTX kernels that
//! load in native format, compute in f32 registers, and store back in
//! native format -- no separate cast buffers are allocated.
//!
//! cudarc 0.16 API:
//!   - `cudarc::nvrtc::compile_ptx(cuda_c_source)` compiles CUDA C to PTX via NVRTC
//!   - `ctx.load_module(ptx)` -> `Arc<CudaModule>`
//!   - `module.load_function("name")` -> `CudaFunction`
//!   - `stream.launch_builder(&func).arg(&x).arg(&y).launch(cfg)`

use std::sync::Arc;

use bocchi_core::{BocchiError, DType, Result, Shape};
use cudarc::driver::{CudaModule, CudaStream, LaunchConfig, PushKernelArg};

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
// Unary ops  (input*, output*, n)
// ---------------------------------------------------------------------------

macro_rules! impl_unary {
    ($fn_name:ident, $kernel_base:expr) => {
        pub fn $fn_name(
            module: &Arc<CudaModule>,
            stream: &Arc<CudaStream>,
            a: &CudaStorage,
            shape: &Shape,
            dtype: DType,
        ) -> Result<CudaStorage> {
            let n = shape.num_elements() as u32;
            let kernel_name = format!("{}_{}", $kernel_base, dtype_suffix(dtype));
            let func = module.load_function(&kernel_name).map_err(driver_err)?;
            let cfg = launch_cfg(n);

            match dtype {
                DType::F32 => {
                    let input = a.as_f32();
                    let mut output = stream.alloc_zeros::<f32>(n as usize).map_err(driver_err)?;
                    unsafe {
                        stream
                            .launch_builder(&func)
                            .arg(input)
                            .arg(&mut output)
                            .arg(&n)
                            .launch(cfg)
                            .map_err(driver_err)?;
                    }
                    Ok(CudaStorage::F32(output))
                }
                DType::F16 => {
                    let input = a.as_f16();
                    let mut output = stream
                        .alloc_zeros::<half::f16>(n as usize)
                        .map_err(driver_err)?;
                    unsafe {
                        stream
                            .launch_builder(&func)
                            .arg(input)
                            .arg(&mut output)
                            .arg(&n)
                            .launch(cfg)
                            .map_err(driver_err)?;
                    }
                    Ok(CudaStorage::F16(output))
                }
                DType::BF16 => {
                    let input = a.as_bf16();
                    let mut output = stream
                        .alloc_zeros::<half::bf16>(n as usize)
                        .map_err(driver_err)?;
                    unsafe {
                        stream
                            .launch_builder(&func)
                            .arg(input)
                            .arg(&mut output)
                            .arg(&n)
                            .launch(cfg)
                            .map_err(driver_err)?;
                    }
                    Ok(CudaStorage::BF16(output))
                }
                other => Err(BocchiError::BackendError(format!(
                    "unsupported dtype for {}: {other}",
                    $kernel_base
                ))),
            }
        }
    };
}

impl_unary!(neg, "neg");
impl_unary!(abs, "abs");
impl_unary!(sqrt, "sqrt");
impl_unary!(gelu, "gelu");
impl_unary!(silu, "silu");
impl_unary!(sigmoid, "sigmoid");

// ---------------------------------------------------------------------------
// Binary ops  (a*, b*, output*, n)
// ---------------------------------------------------------------------------

macro_rules! impl_binary {
    ($fn_name:ident, $kernel_base:expr) => {
        pub fn $fn_name(
            module: &Arc<CudaModule>,
            stream: &Arc<CudaStream>,
            a: &CudaStorage,
            b: &CudaStorage,
            shape: &Shape,
            dtype: DType,
        ) -> Result<CudaStorage> {
            let n = shape.num_elements() as u32;
            let kernel_name = format!("{}_{}", $kernel_base, dtype_suffix(dtype));
            let func = module.load_function(&kernel_name).map_err(driver_err)?;
            let cfg = launch_cfg(n);

            match dtype {
                DType::F32 => {
                    let a_data = a.as_f32();
                    let b_data = b.as_f32();
                    let mut output = stream
                        .alloc_zeros::<f32>(n as usize)
                        .map_err(driver_err)?;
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
                    Ok(CudaStorage::F32(output))
                }
                DType::F16 => {
                    let a_data = a.as_f16();
                    let b_data = b.as_f16();
                    let mut output = stream
                        .alloc_zeros::<half::f16>(n as usize)
                        .map_err(driver_err)?;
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
                    Ok(CudaStorage::F16(output))
                }
                DType::BF16 => {
                    let a_data = a.as_bf16();
                    let b_data = b.as_bf16();
                    let mut output = stream
                        .alloc_zeros::<half::bf16>(n as usize)
                        .map_err(driver_err)?;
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
                    Ok(CudaStorage::BF16(output))
                }
                other => Err(BocchiError::BackendError(format!(
                    "unsupported dtype for {}: {other}",
                    $kernel_base
                ))),
            }
        }
    };
}

impl_binary!(add, "add");
impl_binary!(sub, "sub");
impl_binary!(mul, "mul");
impl_binary!(div, "div");

// ---------------------------------------------------------------------------
// Scalar ops  (input*, output*, scalar, n)
// ---------------------------------------------------------------------------

macro_rules! impl_scalar {
    ($fn_name:ident, $kernel_base:expr) => {
        pub fn $fn_name(
            module: &Arc<CudaModule>,
            stream: &Arc<CudaStream>,
            a: &CudaStorage,
            scalar: f64,
            shape: &Shape,
            dtype: DType,
        ) -> Result<CudaStorage> {
            let n = shape.num_elements() as u32;
            let s = scalar as f32;
            let kernel_name = format!("{}_{}", $kernel_base, dtype_suffix(dtype));
            let func = module.load_function(&kernel_name).map_err(driver_err)?;
            let cfg = launch_cfg(n);

            match dtype {
                DType::F32 => {
                    let input = a.as_f32();
                    let mut output = stream
                        .alloc_zeros::<f32>(n as usize)
                        .map_err(driver_err)?;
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
                    Ok(CudaStorage::F32(output))
                }
                DType::F16 => {
                    let input = a.as_f16();
                    let mut output = stream
                        .alloc_zeros::<half::f16>(n as usize)
                        .map_err(driver_err)?;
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
                    Ok(CudaStorage::F16(output))
                }
                DType::BF16 => {
                    let input = a.as_bf16();
                    let mut output = stream
                        .alloc_zeros::<half::bf16>(n as usize)
                        .map_err(driver_err)?;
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
                    Ok(CudaStorage::BF16(output))
                }
                other => Err(BocchiError::BackendError(format!(
                    "unsupported dtype for {}: {other}",
                    $kernel_base
                ))),
            }
        }
    };
}

impl_scalar!(add_scalar, "add_scalar");
impl_scalar!(mul_scalar, "mul_scalar");

// ---------------------------------------------------------------------------
// Device-side dtype cast
// ---------------------------------------------------------------------------

/// Device-side dtype cast using CUDA kernel (no host round-trip).
pub fn cast_device(
    module: &Arc<CudaModule>,
    stream: &Arc<CudaStream>,
    storage: &CudaStorage,
    src_dtype: DType,
    dst_dtype: DType,
) -> Result<CudaStorage> {
    if src_dtype == dst_dtype {
        return crate::memory::clone_storage(stream, storage);
    }

    let n = storage.len() as u32;
    let kernel_name = format!("cast_{}_to_{}", dtype_suffix(src_dtype), dtype_suffix(dst_dtype));
    let func = module.load_function(&kernel_name).map_err(driver_err)?;
    let cfg = launch_cfg(n);

    match (src_dtype, dst_dtype) {
        (DType::F32, DType::BF16) => {
            let input = storage.as_f32();
            let mut output = stream.alloc_zeros::<half::bf16>(n as usize).map_err(driver_err)?;
            unsafe {
                stream
                    .launch_builder(&func)
                    .arg(input)
                    .arg(&mut output)
                    .arg(&n)
                    .launch(cfg)
                    .map_err(driver_err)?;
            }
            Ok(CudaStorage::BF16(output))
        }
        (DType::BF16, DType::F32) => {
            let input = storage.as_bf16();
            let mut output = stream.alloc_zeros::<f32>(n as usize).map_err(driver_err)?;
            unsafe {
                stream
                    .launch_builder(&func)
                    .arg(input)
                    .arg(&mut output)
                    .arg(&n)
                    .launch(cfg)
                    .map_err(driver_err)?;
            }
            Ok(CudaStorage::F32(output))
        }
        (DType::F32, DType::F16) => {
            let input = storage.as_f32();
            let mut output = stream.alloc_zeros::<half::f16>(n as usize).map_err(driver_err)?;
            unsafe {
                stream
                    .launch_builder(&func)
                    .arg(input)
                    .arg(&mut output)
                    .arg(&n)
                    .launch(cfg)
                    .map_err(driver_err)?;
            }
            Ok(CudaStorage::F16(output))
        }
        (DType::F16, DType::F32) => {
            let input = storage.as_f16();
            let mut output = stream.alloc_zeros::<f32>(n as usize).map_err(driver_err)?;
            unsafe {
                stream
                    .launch_builder(&func)
                    .arg(input)
                    .arg(&mut output)
                    .arg(&n)
                    .launch(cfg)
                    .map_err(driver_err)?;
            }
            Ok(CudaStorage::F32(output))
        }
        (DType::F16, DType::BF16) => {
            let input = storage.as_f16();
            let mut output = stream.alloc_zeros::<half::bf16>(n as usize).map_err(driver_err)?;
            unsafe {
                stream
                    .launch_builder(&func)
                    .arg(input)
                    .arg(&mut output)
                    .arg(&n)
                    .launch(cfg)
                    .map_err(driver_err)?;
            }
            Ok(CudaStorage::BF16(output))
        }
        (DType::BF16, DType::F16) => {
            let input = storage.as_bf16();
            let mut output = stream.alloc_zeros::<half::f16>(n as usize).map_err(driver_err)?;
            unsafe {
                stream
                    .launch_builder(&func)
                    .arg(input)
                    .arg(&mut output)
                    .arg(&n)
                    .launch(cfg)
                    .map_err(driver_err)?;
            }
            Ok(CudaStorage::F16(output))
        }
        _ => Err(BocchiError::BackendError(format!(
            "cast: unsupported conversion {src_dtype} -> {dst_dtype}"
        ))),
    }
}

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
        return sum_host_fallback(stream, a, shape, dim, dtype);
    }

    let n = outer_size as u32;
    let kernel_name = format!("sum_reduce_{}", dtype_suffix(dtype));
    let func = module.load_function(&kernel_name).map_err(driver_err)?;
    let cfg = launch_cfg(n);

    match dtype {
        DType::F32 => {
            let input = a.as_f32();
            let mut output = stream
                .alloc_zeros::<f32>(outer_size)
                .map_err(driver_err)?;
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
        DType::F16 => {
            let input = a.as_f16();
            let mut output = stream
                .alloc_zeros::<half::f16>(outer_size)
                .map_err(driver_err)?;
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
            Ok(CudaStorage::F16(output))
        }
        DType::BF16 => {
            let input = a.as_bf16();
            let mut output = stream
                .alloc_zeros::<half::bf16>(outer_size)
                .map_err(driver_err)?;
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
            Ok(CudaStorage::BF16(output))
        }
        other => Err(BocchiError::BackendError(format!(
            "unsupported dtype for sum_reduce: {other}"
        ))),
    }
}

/// Fallback: download, sum on CPU, re-upload.
/// Works for all dtypes by converting to f32 on host, computing, then
/// re-uploading in the original dtype.
fn sum_host_fallback(
    stream: &Arc<CudaStream>,
    a: &CudaStorage,
    shape: &Shape,
    dim: usize,
    dtype: DType,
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

    upload_f32_as_dtype(stream, &out, dtype)
}

/// Upload an f32 host buffer to device in the given dtype.
fn upload_f32_as_dtype(
    stream: &Arc<CudaStream>,
    data: &[f32],
    dtype: DType,
) -> Result<CudaStorage> {
    match dtype {
        DType::F32 => crate::memory::from_host_f32(stream, data),
        DType::F16 => {
            let converted: Vec<half::f16> =
                data.iter().map(|&v| half::f16::from_f32(v)).collect();
            crate::memory::from_host_f16(stream, &converted)
        }
        DType::BF16 => {
            let converted: Vec<half::bf16> =
                data.iter().map(|&v| half::bf16::from_f32(v)).collect();
            crate::memory::from_host_bf16(stream, &converted)
        }
        other => Err(BocchiError::BackendError(format!(
            "upload_f32_as_dtype: unsupported dtype {other}"
        ))),
    }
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

    let kernel_name = format!("transpose_{}", dtype_suffix(dtype));
    let func = module.load_function(&kernel_name).map_err(driver_err)?;

    let n = total as u32;
    let cfg = launch_cfg(n);
    let nd = rank as u32;

    match dtype {
        DType::F32 => {
            let input = storage.as_f32();
            let mut output = stream.alloc_zeros::<f32>(total).map_err(driver_err)?;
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
        DType::F16 => {
            let input = storage.as_f16();
            let mut output = stream
                .alloc_zeros::<half::f16>(total)
                .map_err(driver_err)?;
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
            Ok(CudaStorage::F16(output))
        }
        DType::BF16 => {
            let input = storage.as_bf16();
            let mut output = stream
                .alloc_zeros::<half::bf16>(total)
                .map_err(driver_err)?;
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
            Ok(CudaStorage::BF16(output))
        }
        other => Err(BocchiError::BackendError(format!(
            "unsupported dtype for transpose: {other}"
        ))),
    }
}

// ---------------------------------------------------------------------------
// Cat -- concatenate along a dimension (GPU-side kernel)
// ---------------------------------------------------------------------------

/// Concatenate two storages along `dim` using the `cat_2` GPU kernel.
fn cat_two(
    module: &Arc<CudaModule>,
    stream: &Arc<CudaStream>,
    a: &CudaStorage,
    a_shape: &Shape,
    b: &CudaStorage,
    b_shape: &Shape,
    dim: usize,
    dtype: DType,
) -> Result<CudaStorage> {
    let dims_a = a_shape.dims();
    let dims_b = b_shape.dims();

    let outer: usize = dims_a[..dim].iter().product();
    let a_dim = dims_a[dim];
    let b_dim = dims_b[dim];
    let inner: usize = dims_a[dim + 1..].iter().product();
    let total = outer * (a_dim + b_dim) * inner;

    let kernel_name = format!("cat_2_{}", dtype_suffix(dtype));
    let func = module.load_function(&kernel_name).map_err(driver_err)?;
    let cfg = launch_cfg(total as u32);

    let outer_u = outer as u32;
    let a_dim_u = a_dim as u32;
    let b_dim_u = b_dim as u32;
    let inner_u = inner as u32;
    let total_u = total as u32;

    match dtype {
        DType::F32 => {
            let a_data = a.as_f32();
            let b_data = b.as_f32();
            let mut output = stream.alloc_zeros::<f32>(total).map_err(driver_err)?;
            unsafe {
                stream
                    .launch_builder(&func)
                    .arg(a_data)
                    .arg(b_data)
                    .arg(&mut output)
                    .arg(&outer_u)
                    .arg(&a_dim_u)
                    .arg(&b_dim_u)
                    .arg(&inner_u)
                    .arg(&total_u)
                    .launch(cfg)
                    .map_err(driver_err)?;
            }
            Ok(CudaStorage::F32(output))
        }
        DType::F16 => {
            let a_data = a.as_f16();
            let b_data = b.as_f16();
            let mut output = stream
                .alloc_zeros::<half::f16>(total)
                .map_err(driver_err)?;
            unsafe {
                stream
                    .launch_builder(&func)
                    .arg(a_data)
                    .arg(b_data)
                    .arg(&mut output)
                    .arg(&outer_u)
                    .arg(&a_dim_u)
                    .arg(&b_dim_u)
                    .arg(&inner_u)
                    .arg(&total_u)
                    .launch(cfg)
                    .map_err(driver_err)?;
            }
            Ok(CudaStorage::F16(output))
        }
        DType::BF16 => {
            let a_data = a.as_bf16();
            let b_data = b.as_bf16();
            let mut output = stream
                .alloc_zeros::<half::bf16>(total)
                .map_err(driver_err)?;
            unsafe {
                stream
                    .launch_builder(&func)
                    .arg(a_data)
                    .arg(b_data)
                    .arg(&mut output)
                    .arg(&outer_u)
                    .arg(&a_dim_u)
                    .arg(&b_dim_u)
                    .arg(&inner_u)
                    .arg(&total_u)
                    .launch(cfg)
                    .map_err(driver_err)?;
            }
            Ok(CudaStorage::BF16(output))
        }
        other => Err(BocchiError::BackendError(format!(
            "unsupported dtype for cat_2: {other}"
        ))),
    }
}

/// Concatenate multiple storages along `dim` using GPU-side kernels.
/// For 2 inputs, uses a single `cat_2` kernel launch.
/// For N>2 inputs, chains pairwise `cat_2` calls.
pub fn cat(
    module: &Arc<CudaModule>,
    stream: &Arc<CudaStream>,
    storages: &[&CudaStorage],
    shapes: &[&Shape],
    dim: usize,
    dtype: DType,
) -> Result<CudaStorage> {
    if storages.is_empty() {
        return Err(BocchiError::InvalidShape("cat: empty input list".into()));
    }

    let rank = shapes[0].dims().len();
    if dim >= rank {
        return Err(BocchiError::InvalidShape(format!(
            "cat dim {dim} out of range for rank {rank}"
        )));
    }

    if storages.len() == 1 {
        return crate::memory::clone_storage(stream, storages[0]);
    }

    // For 2 inputs (most common case): single kernel launch
    if storages.len() == 2 {
        return cat_two(module, stream, storages[0], shapes[0], storages[1], shapes[1], dim, dtype);
    }

    // For N>2 inputs: chain pairwise cat_2 calls
    let mut acc_storage = cat_two(module, stream, storages[0], shapes[0], storages[1], shapes[1], dim, dtype)?;
    let mut acc_dims = shapes[0].dims().to_vec();
    acc_dims[dim] = shapes[0].dims()[dim] + shapes[1].dims()[dim];
    let mut acc_shape = Shape::new(acc_dims);

    for i in 2..storages.len() {
        let new_storage = cat_two(module, stream, &acc_storage, &acc_shape, storages[i], shapes[i], dim, dtype)?;
        let mut new_dims = acc_shape.dims().to_vec();
        new_dims[dim] += shapes[i].dims()[dim];
        acc_shape = Shape::new(new_dims);
        acc_storage = new_storage;
    }

    Ok(acc_storage)
}

// ---------------------------------------------------------------------------
// Chunk -- split along a dimension (GPU-side kernel)
// ---------------------------------------------------------------------------

/// Split storage into `chunks` pieces along `dim` using the `slice` GPU kernel.
pub fn chunk(
    module: &Arc<CudaModule>,
    stream: &Arc<CudaStream>,
    storage: &CudaStorage,
    shape: &Shape,
    chunks: usize,
    dim: usize,
    dtype: DType,
) -> Result<Vec<CudaStorage>> {
    let dims = shape.dims();
    if dim >= dims.len() {
        return Err(BocchiError::InvalidShape(format!(
            "chunk dim {dim} out of range for shape {shape}"
        )));
    }

    let dim_size = dims[dim];
    let chunk_size = (dim_size + chunks - 1) / chunks;

    let outer: usize = dims[..dim].iter().product();
    let inner: usize = dims[dim + 1..].iter().product();
    let src_dim = dim_size;

    let kernel_name = format!("slice_{}", dtype_suffix(dtype));
    let func = module.load_function(&kernel_name).map_err(driver_err)?;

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

        let total = outer * this_chunk * inner;
        let cfg = launch_cfg(total as u32);

        let outer_u = outer as u32;
        let src_dim_u = src_dim as u32;
        let chunk_u = this_chunk as u32;
        let offset_u = offset as u32;
        let inner_u = inner as u32;
        let total_u = total as u32;

        let chunk_storage = match dtype {
            DType::F32 => {
                let input = storage.as_f32();
                let mut output = stream.alloc_zeros::<f32>(total).map_err(driver_err)?;
                unsafe {
                    stream
                        .launch_builder(&func)
                        .arg(input)
                        .arg(&mut output)
                        .arg(&outer_u)
                        .arg(&src_dim_u)
                        .arg(&chunk_u)
                        .arg(&offset_u)
                        .arg(&inner_u)
                        .arg(&total_u)
                        .launch(cfg)
                        .map_err(driver_err)?;
                }
                CudaStorage::F32(output)
            }
            DType::F16 => {
                let input = storage.as_f16();
                let mut output = stream
                    .alloc_zeros::<half::f16>(total)
                    .map_err(driver_err)?;
                unsafe {
                    stream
                        .launch_builder(&func)
                        .arg(input)
                        .arg(&mut output)
                        .arg(&outer_u)
                        .arg(&src_dim_u)
                        .arg(&chunk_u)
                        .arg(&offset_u)
                        .arg(&inner_u)
                        .arg(&total_u)
                        .launch(cfg)
                        .map_err(driver_err)?;
                }
                CudaStorage::F16(output)
            }
            DType::BF16 => {
                let input = storage.as_bf16();
                let mut output = stream
                    .alloc_zeros::<half::bf16>(total)
                    .map_err(driver_err)?;
                unsafe {
                    stream
                        .launch_builder(&func)
                        .arg(input)
                        .arg(&mut output)
                        .arg(&outer_u)
                        .arg(&src_dim_u)
                        .arg(&chunk_u)
                        .arg(&offset_u)
                        .arg(&inner_u)
                        .arg(&total_u)
                        .launch(cfg)
                        .map_err(driver_err)?;
                }
                CudaStorage::BF16(output)
            }
            other => {
                return Err(BocchiError::BackendError(format!(
                    "unsupported dtype for slice: {other}"
                )));
            }
        };

        results.push(chunk_storage);
        offset += this_chunk;
    }

    Ok(results)
}

// ---------------------------------------------------------------------------
// Upsample nearest 2x
// ---------------------------------------------------------------------------

/// Nearest-neighbor 2x upsample: [N, C, H, W] -> [N, C, 2H, 2W]
pub fn upsample_nearest2x(
    module: &Arc<CudaModule>,
    stream: &Arc<CudaStream>,
    input: &CudaStorage,
    shape: &Shape,
    dtype: DType,
) -> Result<CudaStorage> {
    let dims = shape.dims();
    let (n, c, h, w) = (dims[0] as u32, dims[1] as u32, dims[2] as u32, dims[3] as u32);
    let total = n * c * h * 2 * w * 2;

    let kernel_name = format!("upsample_nearest2x_{}", dtype_suffix(dtype));
    let func = module.load_function(&kernel_name).map_err(driver_err)?;
    let cfg = launch_cfg(total);

    match dtype {
        DType::F32 => {
            let in_data = input.as_f32();
            let mut output = stream.alloc_zeros::<f32>(total as usize).map_err(driver_err)?;
            unsafe {
                stream
                    .launch_builder(&func)
                    .arg(in_data)
                    .arg(&mut output)
                    .arg(&n)
                    .arg(&c)
                    .arg(&h)
                    .arg(&w)
                    .arg(&total)
                    .launch(cfg)
                    .map_err(driver_err)?;
            }
            Ok(CudaStorage::F32(output))
        }
        DType::F16 => {
            let in_data = input.as_f16();
            let mut output = stream
                .alloc_zeros::<half::f16>(total as usize)
                .map_err(driver_err)?;
            unsafe {
                stream
                    .launch_builder(&func)
                    .arg(in_data)
                    .arg(&mut output)
                    .arg(&n)
                    .arg(&c)
                    .arg(&h)
                    .arg(&w)
                    .arg(&total)
                    .launch(cfg)
                    .map_err(driver_err)?;
            }
            Ok(CudaStorage::F16(output))
        }
        DType::BF16 => {
            let in_data = input.as_bf16();
            let mut output = stream
                .alloc_zeros::<half::bf16>(total as usize)
                .map_err(driver_err)?;
            unsafe {
                stream
                    .launch_builder(&func)
                    .arg(in_data)
                    .arg(&mut output)
                    .arg(&n)
                    .arg(&c)
                    .arg(&h)
                    .arg(&w)
                    .arg(&total)
                    .launch(cfg)
                    .map_err(driver_err)?;
            }
            Ok(CudaStorage::BF16(output))
        }
        other => Err(BocchiError::BackendError(format!(
            "unsupported dtype for upsample_nearest2x: {other}"
        ))),
    }
}

// ---------------------------------------------------------------------------
// Public helper for loading the module (used by other submodules)
// ---------------------------------------------------------------------------

/// Load the elementwise kernel module. Called once during `CudaBackend::new`.
///
/// Compiles the CUDA C source to PTX via NVRTC at runtime, then loads the
/// resulting module into the current CUDA context.
pub fn load_elementwise_module(
    ctx: &Arc<cudarc::driver::CudaContext>,
) -> Result<Arc<CudaModule>> {
    // Detect CUDA toolkit include path for cuda_fp16.h / cuda_bf16.h
    let include_paths = find_cuda_include_paths();

    let opts = cudarc::nvrtc::CompileOptions {
        include_paths,
        ..Default::default()
    };

    let ptx =
        cudarc::nvrtc::compile_ptx_with_opts(kernels::cuda_source(), opts).map_err(|e| {
            BocchiError::BackendError(format!("NVRTC compile: {e}"))
        })?;
    ctx.load_module(ptx).map_err(driver_err)
}

/// Find CUDA toolkit include directories for NVRTC.
fn find_cuda_include_paths() -> Vec<String> {
    // Try CUDA_PATH, CUDA_HOME, then common paths
    let candidates: Vec<std::path::PathBuf> = [
        std::env::var("CUDA_PATH").ok().map(std::path::PathBuf::from),
        std::env::var("CUDA_HOME").ok().map(std::path::PathBuf::from),
    ]
    .into_iter()
    .flatten()
    .chain(
        [
            "/usr/local/cuda",
            "/usr/lib/cuda",
            "/opt/cuda",
        ]
        .iter()
        .map(std::path::PathBuf::from),
    )
    // Also check nvcc location to infer the toolkit root
    .chain(
        std::process::Command::new("which")
            .arg("nvcc")
            .output()
            .ok()
            .and_then(|o| {
                let s = String::from_utf8(o.stdout).ok()?;
                let p = std::path::Path::new(s.trim()).parent()?.parent()?;
                Some(p.to_path_buf())
            })
            .into_iter(),
    )
    .collect();

    candidates
        .into_iter()
        .map(|p| p.join("include"))
        .filter(|p| p.join("cuda_fp16.h").exists())
        .map(|p| p.to_string_lossy().into_owned())
        .collect()
}
