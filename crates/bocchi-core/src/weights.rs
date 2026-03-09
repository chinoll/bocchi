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
        let st = SafeTensors::deserialize(&self.data)
            .map_err(|e| BocchiError::WeightError(format!("{e}")))?;

        let tensor = st
            .tensor(name)
            .map_err(|e| BocchiError::WeightError(format!("Tensor '{name}' not found: {e}")))?;

        let shape = Shape::new(tensor.shape().to_vec());
        let dtype = convert_dtype(tensor.dtype())?;
        let raw_data = tensor.data();

        let storage = match dtype {
            DType::F32 => {
                let floats: &[f32] = bytemuck_cast_slice(raw_data);
                backend.from_slice_f32(floats, &shape)?
            }
            DType::F16 => {
                let halfs: &[half::f16] = bytemuck_cast_slice(raw_data);
                backend.from_slice_f16(halfs, &shape)?
            }
            DType::BF16 => {
                let bfs: &[half::bf16] = bytemuck_cast_slice(raw_data);
                backend.from_slice_bf16(bfs, &shape)?
            }
            _ => {
                return Err(BocchiError::WeightError(format!(
                    "Unsupported dtype {dtype:?} for loading"
                )))
            }
        };

        Ok((storage, shape, dtype))
    }
}

/// Reinterpret a byte slice as a typed slice.
///
/// # Safety
/// The caller must ensure the data is properly aligned and the byte length
/// is an exact multiple of `size_of::<T>()`. SafeTensors guarantees alignment
/// for its stored tensor data.
fn bytemuck_cast_slice<T: Copy>(data: &[u8]) -> &[T] {
    let ptr = data.as_ptr() as *const T;
    let len = data.len() / std::mem::size_of::<T>();
    unsafe { std::slice::from_raw_parts(ptr, len) }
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
