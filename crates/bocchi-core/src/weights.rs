use std::collections::HashMap;
use std::path::Path;

use safetensors::SafeTensors;

use crate::{Backend, BocchiError, DType, Result, Shape};

/// Loads tensors from a single `.safetensors` file.
pub struct SafeTensorsLoader {
    data: Vec<u8>,
}

impl SafeTensorsLoader {
    /// Open and validate a `.safetensors` file.
    pub fn open(path: &Path) -> Result<Self> {
        let data = std::fs::read(path)?;
        // Validate the file by attempting to deserialize the header.
        let _ = SafeTensors::deserialize(&data)
            .map_err(|e| BocchiError::WeightError(format!("Invalid safetensors: {e}")))?;
        Ok(Self { data })
    }

    /// Return the names of all tensors in the file.
    pub fn tensor_names(&self) -> Vec<String> {
        let st = SafeTensors::deserialize(&self.data).unwrap();
        st.names().into_iter().map(|s| s.to_string()).collect()
    }

    /// Load a tensor by name, returning the backend storage, shape, and dtype.
    pub fn load_tensor<B: Backend>(
        &self,
        name: &str,
        backend: &B,
    ) -> Result<(B::Storage, Shape, DType)> {
        self.load_tensor_as(name, backend, None)
    }

    /// Load a tensor by name, optionally casting to a target dtype.
    ///
    /// If `target_dtype` is `Some(dt)` and differs from the stored dtype,
    /// the tensor is cast on the backend after uploading.
    pub fn load_tensor_as<B: Backend>(
        &self,
        name: &str,
        backend: &B,
        target_dtype: Option<DType>,
    ) -> Result<(B::Storage, Shape, DType)> {
        let st = SafeTensors::deserialize(&self.data)
            .map_err(|e| BocchiError::WeightError(format!("{e}")))?;

        let tensor = st
            .tensor(name)
            .map_err(|e| BocchiError::WeightError(format!("Tensor '{name}' not found: {e}")))?;

        let shape = Shape::new(tensor.shape().to_vec());
        let src_dtype = convert_dtype(tensor.dtype())?;
        let raw_data = tensor.data();

        let storage = match src_dtype {
            DType::F32 => {
                let floats = bytemuck_cast_slice::<f32>(raw_data);
                backend.from_slice_f32(&floats, &shape)?
            }
            DType::F16 => {
                let halfs = bytemuck_cast_slice::<half::f16>(raw_data);
                backend.from_slice_f16(&halfs, &shape)?
            }
            DType::BF16 => {
                let bfs = bytemuck_cast_slice::<half::bf16>(raw_data);
                backend.from_slice_bf16(&bfs, &shape)?
            }
            _ => {
                return Err(BocchiError::WeightError(format!(
                    "Unsupported dtype {dtype:?} for loading", dtype = src_dtype
                )))
            }
        };

        // Cast to target dtype if requested and different from source
        if let Some(target) = target_dtype {
            if target != src_dtype {
                let casted = backend.cast(&storage, src_dtype, target)?;
                return Ok((casted, shape, target));
            }
        }

        Ok((storage, shape, src_dtype))
    }
}

/// Reinterpret a byte slice as a typed slice, handling potentially unaligned data.
///
/// If the data is properly aligned, this returns a zero-copy view.
/// Otherwise, it copies the data into an aligned `Vec<T>`.
fn bytemuck_cast_slice<T: Copy>(data: &[u8]) -> std::borrow::Cow<'_, [T]> {
    let elem_size = std::mem::size_of::<T>();
    let align = std::mem::align_of::<T>();
    let len = data.len() / elem_size;

    if data.as_ptr() as usize % align == 0 {
        // Data is properly aligned -- zero-copy view.
        let ptr = data.as_ptr() as *const T;
        std::borrow::Cow::Borrowed(unsafe { std::slice::from_raw_parts(ptr, len) })
    } else {
        // Unaligned -- copy into an aligned Vec.
        let mut aligned = Vec::<T>::with_capacity(len);
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), aligned.as_mut_ptr() as *mut u8, len * elem_size);
            aligned.set_len(len);
        }
        std::borrow::Cow::Owned(aligned)
    }
}

fn convert_dtype(st_dtype: safetensors::Dtype) -> Result<DType> {
    match st_dtype {
        safetensors::Dtype::F32 => Ok(DType::F32),
        safetensors::Dtype::F16 => Ok(DType::F16),
        safetensors::Dtype::BF16 => Ok(DType::BF16),
        safetensors::Dtype::I8 => Ok(DType::I8),
        safetensors::Dtype::U8 => Ok(DType::U8),
        other => Err(BocchiError::WeightError(format!(
            "Unsupported safetensors dtype: {other:?}"
        ))),
    }
}

/// Multi-file loader for sharded `.safetensors` models.
///
/// Scans a directory for all `*.safetensors` files, indexes their tensor
/// names, and routes `load_tensor` calls to the correct shard.
pub struct ShardedSafeTensorsLoader {
    loaders: Vec<SafeTensorsLoader>,
    name_to_shard: HashMap<String, usize>,
}

impl ShardedSafeTensorsLoader {
    /// Open all `.safetensors` files in a directory.
    pub fn open_dir(dir: &Path) -> Result<Self> {
        let mut loaders = Vec::new();
        let mut name_to_shard = HashMap::new();

        let mut entries: Vec<_> = std::fs::read_dir(dir)?
            .filter_map(|e| e.ok())
            .filter(|e| {
                e.path()
                    .extension()
                    .is_some_and(|ext| ext == "safetensors")
            })
            .collect();
        entries.sort_by_key(|e| e.path());

        for entry in entries {
            let loader = SafeTensorsLoader::open(&entry.path())?;
            let shard_idx = loaders.len();
            for name in loader.tensor_names() {
                name_to_shard.insert(name, shard_idx);
            }
            loaders.push(loader);
        }

        Ok(Self {
            loaders,
            name_to_shard,
        })
    }

    /// Return the names of all tensors across all shards.
    pub fn tensor_names(&self) -> Vec<String> {
        self.name_to_shard.keys().cloned().collect()
    }

    /// Load a tensor by name from the appropriate shard.
    pub fn load_tensor<B: Backend>(
        &self,
        name: &str,
        backend: &B,
    ) -> Result<(B::Storage, Shape, DType)> {
        let shard_idx = self.name_to_shard.get(name).ok_or_else(|| {
            BocchiError::WeightError(format!("Tensor '{name}' not found in any shard"))
        })?;
        self.loaders[*shard_idx].load_tensor(name, backend)
    }
}
