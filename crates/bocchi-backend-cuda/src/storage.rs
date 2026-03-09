use bocchi_core::DType;
use cudarc::driver::CudaSlice;

/// GPU tensor storage wrapping cudarc's CudaSlice.
///
/// Each variant holds a typed device allocation. The enum dispatch keeps
/// the rest of the backend code dtype-generic while cudarc stays typed.
pub enum CudaStorage {
    F32(CudaSlice<f32>),
    F16(CudaSlice<half::f16>),
    BF16(CudaSlice<half::bf16>),
}

impl CudaStorage {
    /// Return the `DType` corresponding to the stored data.
    pub fn dtype(&self) -> DType {
        match self {
            CudaStorage::F32(_) => DType::F32,
            CudaStorage::F16(_) => DType::F16,
            CudaStorage::BF16(_) => DType::BF16,
        }
    }

    /// Number of elements (not bytes) in the allocation.
    pub fn len(&self) -> usize {
        match self {
            CudaStorage::F32(s) => s.len(),
            CudaStorage::F16(s) => s.len(),
            CudaStorage::BF16(s) => s.len(),
        }
    }

    /// Whether the storage is empty.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Unwrap as `&CudaSlice<f32>`. Panics if wrong variant.
    pub fn as_f32(&self) -> &CudaSlice<f32> {
        match self {
            CudaStorage::F32(s) => s,
            _ => panic!("CudaStorage::as_f32 called on {:?} storage", self.dtype()),
        }
    }

    /// Unwrap as `&CudaSlice<half::f16>`. Panics if wrong variant.
    pub fn as_f16(&self) -> &CudaSlice<half::f16> {
        match self {
            CudaStorage::F16(s) => s,
            _ => panic!("CudaStorage::as_f16 called on {:?} storage", self.dtype()),
        }
    }

    /// Unwrap as `&CudaSlice<half::bf16>`. Panics if wrong variant.
    pub fn as_bf16(&self) -> &CudaSlice<half::bf16> {
        match self {
            CudaStorage::BF16(s) => s,
            _ => panic!("CudaStorage::as_bf16 called on {:?} storage", self.dtype()),
        }
    }

    /// Unwrap as `&mut CudaSlice<f32>`. Panics if wrong variant.
    pub fn as_f32_mut(&mut self) -> &mut CudaSlice<f32> {
        match self {
            CudaStorage::F32(s) => s,
            _ => panic!(
                "CudaStorage::as_f32_mut called on non-F32 storage"
            ),
        }
    }

    /// Unwrap as `&mut CudaSlice<half::f16>`. Panics if wrong variant.
    pub fn as_f16_mut(&mut self) -> &mut CudaSlice<half::f16> {
        match self {
            CudaStorage::F16(s) => s,
            _ => panic!(
                "CudaStorage::as_f16_mut called on non-F16 storage"
            ),
        }
    }

    /// Unwrap as `&mut CudaSlice<half::bf16>`. Panics if wrong variant.
    pub fn as_bf16_mut(&mut self) -> &mut CudaSlice<half::bf16> {
        match self {
            CudaStorage::BF16(s) => s,
            _ => panic!(
                "CudaStorage::as_bf16_mut called on non-BF16 storage"
            ),
        }
    }
}

// CudaSlice<T> is Send (but not Sync). The Backend trait requires
// Storage: Send + Sync. Since our CUDA operations are serialized through
// the stream, concurrent read access to the device pointer is safe.
// SAFETY: All device memory access goes through CUDA stream serialization.
unsafe impl Sync for CudaStorage {}
