//! cuDNN Frontend SDPA (Flash Attention) via C++ FFI wrapper.
//!
//! Caches built SDPA graphs by shape key to avoid expensive engine heuristic
//! search on every attention call (~100ms per build vs ~0.1ms per execute).

use std::collections::HashMap;
use std::ffi::CStr;
use std::os::raw::c_void;
use std::sync::{Arc, Mutex};

use bocchi_core::{BocchiError, DType, Result, Shape};
use cudarc::driver::{CudaStream, DevicePtr, DevicePtrMut};

use crate::memory::driver_err;
use crate::storage::CudaStorage;
use crate::CachedCudnnHandle;

// ---------------------------------------------------------------------------
// FFI declarations (matches csrc/sdpa_wrapper.h)
// ---------------------------------------------------------------------------

#[repr(C)]
struct SdpaGraphOpaque {
    _opaque: [u8; 0],
}

// SAFETY: The SDPA graph is built with a cudnn handle tied to our stream.
// Execution is serialized through the same stream.
unsafe impl Send for SdpaGraphPtr {}
unsafe impl Sync for SdpaGraphPtr {}

struct SdpaGraphPtr(*mut SdpaGraphOpaque);

impl Drop for SdpaGraphPtr {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { sdpa_destroy(self.0); }
        }
    }
}

extern "C" {
    fn sdpa_build(
        handle: *mut c_void,
        batch: i64, num_heads: i64, seq_q: i64, seq_k: i64, head_dim: i64,
        attn_scale: f32, data_type: i32, is_causal: i32,
    ) -> *mut SdpaGraphOpaque;
    fn sdpa_workspace_size(g: *mut SdpaGraphOpaque) -> i64;
    fn sdpa_execute(
        g: *mut SdpaGraphOpaque, handle: *mut c_void,
        q: *mut c_void, k: *mut c_void, v: *mut c_void, o: *mut c_void,
        workspace: *mut c_void, workspace_size: i64,
    ) -> i32;
    fn sdpa_destroy(g: *mut SdpaGraphOpaque);
    fn sdpa_last_error() -> *const std::os::raw::c_char;
}

fn last_error() -> String {
    unsafe {
        let ptr = sdpa_last_error();
        if ptr.is_null() { return String::new(); }
        CStr::from_ptr(ptr).to_string_lossy().into_owned()
    }
}

fn dtype_to_int(dtype: DType) -> i32 {
    match dtype {
        DType::F32 => 0,
        DType::F16 => 1,
        DType::BF16 => 2,
        _ => -1,
    }
}

// ---------------------------------------------------------------------------
// Graph cache
// ---------------------------------------------------------------------------

/// Cache key for a built SDPA graph.
#[derive(Hash, Eq, PartialEq, Clone)]
struct SdpaKey {
    batch: i64,
    num_heads: i64,
    seq_q: i64,
    seq_k: i64,
    head_dim: i64,
    dtype: i32,
    causal: i32,
}

struct CachedGraph {
    graph: SdpaGraphPtr,
    workspace_size: i64,
}

lazy_static::lazy_static! {
    static ref SDPA_CACHE: Mutex<HashMap<SdpaKey, Arc<CachedGraph>>> = Mutex::new(HashMap::new());
}

fn get_or_build_graph(
    handle_ptr: *mut c_void,
    key: &SdpaKey,
    scale: f32,
) -> Result<Arc<CachedGraph>> {
    let mut cache = SDPA_CACHE.lock().unwrap();
    if let Some(cached) = cache.get(key) {
        return Ok(Arc::clone(cached));
    }

    let graph = unsafe {
        sdpa_build(
            handle_ptr, key.batch, key.num_heads, key.seq_q, key.seq_k, key.head_dim,
            scale, key.dtype, key.causal,
        )
    };
    if graph.is_null() {
        return Err(BocchiError::BackendError(format!(
            "cuDNN frontend SDPA build failed: {}", last_error()
        )));
    }

    let ws_size = unsafe { sdpa_workspace_size(graph) };
    let cached = Arc::new(CachedGraph {
        graph: SdpaGraphPtr(graph),
        workspace_size: ws_size,
    });
    cache.insert(key.clone(), Arc::clone(&cached));
    Ok(cached)
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/// Execute flash attention via cuDNN frontend SDPA with graph caching.
///
/// Q, K, V must be in `[B, H, S, D]` layout (4D, row-major).
#[allow(clippy::too_many_arguments)]
pub fn flash_attention(
    cudnn_handle: &CachedCudnnHandle,
    stream: &Arc<CudaStream>,
    q: &CudaStorage,
    q_shape: &Shape,
    k: &CudaStorage,
    k_shape: &Shape,
    v: &CudaStorage,
    _v_shape: &Shape,
    scale: f32,
    is_causal: bool,
    dtype: DType,
) -> Result<CudaStorage> {
    let q_dims = q_shape.dims();
    let k_dims = k_shape.dims();

    if q_dims.len() != 4 || k_dims.len() != 4 {
        return Err(BocchiError::BackendError(
            "SDPA: requires 4-D [B, H, S, D] inputs".into(),
        ));
    }

    let batch = q_dims[0] as i64;
    let num_heads = q_dims[1] as i64;
    let seq_q = q_dims[2] as i64;
    let head_dim = q_dims[3] as i64;
    let seq_k = k_dims[2] as i64;

    let dt = dtype_to_int(dtype);
    if dt < 0 {
        return Err(BocchiError::BackendError(format!("SDPA: unsupported dtype {dtype}")));
    }

    let handle_ptr = cudnn_handle.raw() as *mut c_void;

    let key = SdpaKey {
        batch, num_heads, seq_q, seq_k, head_dim,
        dtype: dt, causal: is_causal as i32,
    };

    let cached = get_or_build_graph(handle_ptr, &key, scale)?;
    let ws_size = cached.workspace_size;
    let out_elems = (batch * num_heads * seq_q * head_dim) as usize;

    let mut workspace = if ws_size > 0 {
        unsafe { stream.alloc::<u8>(ws_size as usize).map_err(driver_err)? }
    } else {
        unsafe { stream.alloc::<u8>(1).map_err(driver_err)? }
    };
    let ws_ptr = workspace.device_ptr_mut(stream).0 as *mut c_void;

    macro_rules! run_sdpa {
        ($alloc_ty:ty, $variant:ident, $as_method:ident) => {{
            let mut output = unsafe { stream.alloc::<$alloc_ty>(out_elems).map_err(driver_err)? };
            let q_ptr = q.$as_method().device_ptr(stream).0 as *mut c_void;
            let k_ptr = k.$as_method().device_ptr(stream).0 as *mut c_void;
            let v_ptr = v.$as_method().device_ptr(stream).0 as *mut c_void;
            let o_ptr = output.device_ptr_mut(stream).0 as *mut c_void;
            let status = unsafe {
                sdpa_execute(cached.graph.0, handle_ptr, q_ptr, k_ptr, v_ptr, o_ptr, ws_ptr, ws_size)
            };
            if status != 0 {
                return Err(BocchiError::BackendError(format!(
                    "cuDNN frontend SDPA execute failed: {}", last_error()
                )));
            }
            CudaStorage::$variant(output)
        }};
    }

    match dtype {
        DType::F32 => Ok(run_sdpa!(f32, F32, as_f32)),
        DType::F16 => Ok(run_sdpa!(half::f16, F16, as_f16)),
        DType::BF16 => Ok(run_sdpa!(half::bf16, BF16, as_bf16)),
        _ => Err(BocchiError::BackendError(format!("SDPA: unsupported dtype {dtype}"))),
    }
}
