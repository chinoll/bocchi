use crate::{DType, Result, Shape};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TensorId(pub u64);

#[derive(Debug, Clone)]
pub struct Conv2dConfig {
    pub stride: [usize; 2],
    pub padding: [usize; 2],
    pub dilation: [usize; 2],
    pub groups: usize,
}

impl Default for Conv2dConfig {
    fn default() -> Self {
        Self {
            stride: [1, 1],
            padding: [0, 0],
            dilation: [1, 1],
            groups: 1,
        }
    }
}

#[derive(Debug, Clone)]
pub struct AttnConfig {
    pub num_heads: usize,
    pub head_dim: usize,
    pub causal: bool,
    pub scale: Option<f32>,
}

pub trait Backend: Clone + Send + Sync + 'static {
    type Storage: Send + Sync;

    // Memory management
    fn alloc(&self, shape: &Shape, dtype: DType) -> Result<Self::Storage>;
    fn copy(&self, src: &Self::Storage, dst: &mut Self::Storage) -> Result<()>;
    fn cast(
        &self,
        storage: &Self::Storage,
        src_dtype: DType,
        dst_dtype: DType,
    ) -> Result<Self::Storage>;

    // Data transfer
    fn from_slice_f32(&self, data: &[f32], shape: &Shape) -> Result<Self::Storage>;
    fn from_slice_f16(&self, data: &[half::f16], shape: &Shape) -> Result<Self::Storage>;
    fn from_slice_bf16(&self, data: &[half::bf16], shape: &Shape) -> Result<Self::Storage>;
    fn to_vec_f32(
        &self,
        storage: &Self::Storage,
        shape: &Shape,
        dtype: DType,
    ) -> Result<Vec<f32>>;

    // Unary ops
    fn neg(&self, a: &Self::Storage, shape: &Shape, dtype: DType) -> Result<Self::Storage>;
    fn abs(&self, a: &Self::Storage, shape: &Shape, dtype: DType) -> Result<Self::Storage>;
    fn sqrt(&self, a: &Self::Storage, shape: &Shape, dtype: DType) -> Result<Self::Storage>;
    fn gelu(&self, a: &Self::Storage, shape: &Shape, dtype: DType) -> Result<Self::Storage>;
    fn silu(&self, a: &Self::Storage, shape: &Shape, dtype: DType) -> Result<Self::Storage>;
    fn sigmoid(&self, a: &Self::Storage, shape: &Shape, dtype: DType) -> Result<Self::Storage>;

    // Binary ops
    fn add(
        &self,
        a: &Self::Storage,
        b: &Self::Storage,
        shape: &Shape,
        dtype: DType,
    ) -> Result<Self::Storage>;
    fn sub(
        &self,
        a: &Self::Storage,
        b: &Self::Storage,
        shape: &Shape,
        dtype: DType,
    ) -> Result<Self::Storage>;
    fn mul(
        &self,
        a: &Self::Storage,
        b: &Self::Storage,
        shape: &Shape,
        dtype: DType,
    ) -> Result<Self::Storage>;
    fn div(
        &self,
        a: &Self::Storage,
        b: &Self::Storage,
        shape: &Shape,
        dtype: DType,
    ) -> Result<Self::Storage>;

    // Scalar ops
    fn add_scalar(
        &self,
        a: &Self::Storage,
        scalar: f64,
        shape: &Shape,
        dtype: DType,
    ) -> Result<Self::Storage>;
    fn mul_scalar(
        &self,
        a: &Self::Storage,
        scalar: f64,
        shape: &Shape,
        dtype: DType,
    ) -> Result<Self::Storage>;

    // Reduce ops
    fn sum(
        &self,
        a: &Self::Storage,
        shape: &Shape,
        dtype: DType,
        dim: usize,
    ) -> Result<Self::Storage>;
    fn mean(
        &self,
        a: &Self::Storage,
        shape: &Shape,
        dtype: DType,
        dim: usize,
    ) -> Result<Self::Storage>;
    // Matrix ops
    fn matmul(
        &self,
        a: &Self::Storage,
        a_shape: &Shape,
        b: &Self::Storage,
        b_shape: &Shape,
        dtype: DType,
    ) -> Result<Self::Storage>;
    fn conv2d(
        &self,
        input: &Self::Storage,
        input_shape: &Shape,
        weight: &Self::Storage,
        weight_shape: &Shape,
        bias: Option<&Self::Storage>,
        cfg: &Conv2dConfig,
        dtype: DType,
    ) -> Result<Self::Storage>;

    // Normalization
    fn group_norm(
        &self,
        input: &Self::Storage,
        input_shape: &Shape,
        weight: &Self::Storage,
        bias: &Self::Storage,
        num_groups: usize,
        eps: f64,
        dtype: DType,
    ) -> Result<Self::Storage>;
    fn layer_norm(
        &self,
        input: &Self::Storage,
        input_shape: &Shape,
        weight: &Self::Storage,
        bias: &Self::Storage,
        eps: f64,
        dtype: DType,
    ) -> Result<Self::Storage>;

    // Attention
    fn attention(
        &self,
        q: &Self::Storage,
        q_shape: &Shape,
        k: &Self::Storage,
        k_shape: &Shape,
        v: &Self::Storage,
        v_shape: &Shape,
        mask: Option<&Self::Storage>,
        cfg: &AttnConfig,
        dtype: DType,
    ) -> Result<Self::Storage>;

    // Shape ops
    fn reshape(
        &self,
        storage: &Self::Storage,
        src_shape: &Shape,
        dst_shape: &Shape,
    ) -> Result<Self::Storage>;
    fn transpose(
        &self,
        storage: &Self::Storage,
        shape: &Shape,
        dim0: usize,
        dim1: usize,
        dtype: DType,
    ) -> Result<Self::Storage>;
    fn cat(
        &self,
        storages: &[&Self::Storage],
        shapes: &[&Shape],
        dim: usize,
        dtype: DType,
    ) -> Result<Self::Storage>;
    fn chunk(
        &self,
        storage: &Self::Storage,
        shape: &Shape,
        chunks: usize,
        dim: usize,
        dtype: DType,
    ) -> Result<Vec<Self::Storage>>;

    /// Nearest-neighbor 2x upsample: [N, C, H, W] -> [N, C, 2H, 2W]
    fn upsample_nearest2x(
        &self,
        input: &Self::Storage,
        shape: &Shape, // [N, C, H, W]
        dtype: DType,
    ) -> Result<Self::Storage>;

    /// Broadcast add: adds `bias` to `x` with broadcasting.
    /// Supports: [N,C,H,W] + [1,C,1,1] and [M,N] + [1,N] patterns.
    fn broadcast_add(
        &self,
        x: &Self::Storage,
        x_shape: &Shape,
        bias: &Self::Storage,
        bias_shape: &Shape,
        dtype: DType,
    ) -> Result<Self::Storage>;

    // Backend info
    fn name(&self) -> &str;
    fn device_name(&self) -> String;
}

pub trait ConcurrentBackend: Backend {
    type Stream: Send + Sync;
    fn create_stream(&self) -> Result<Self::Stream>;
    fn synchronize_stream(&self, stream: &Self::Stream) -> Result<()>;
}
