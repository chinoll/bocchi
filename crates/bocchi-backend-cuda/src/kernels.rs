//! CUDA C kernel source strings compiled at runtime via NVRTC.
//!
//! All element-wise, reduction, transpose, and normalization kernels are
//! expressed as CUDA C and compiled to PTX by `cudarc::nvrtc::compile_ptx`
//! at backend initialisation time.
//!
//! F16/BF16 kernels load in native format (`__half` / `__nv_bfloat16`),
//! promote to f32 for every arithmetic step, then convert back and store —
//! no separate cast buffers are ever allocated.

/// Name used when registering the loaded module (informational).
pub const MODULE_NAME: &str = "bocchi_elementwise";

/// Return the full CUDA C source that is compiled via NVRTC.
///
/// Called once from `elementwise::load_elementwise_module`.
pub fn cuda_source() -> String {
    CUDA_KERNELS.to_string()
}

// ---------------------------------------------------------------------------
// CUDA C source
// ---------------------------------------------------------------------------

const CUDA_KERNELS: &str = r#"
#include <cuda_fp16.h>
#include <cuda_bf16.h>

// NVRTC provides device-side math intrinsics (sqrtf, fabsf, tanhf, expf, etc.)
// and fixed-width integer types built-in -- no need for <math.h> or <stdint.h>.

// ============================================================
//  Helper: grid-stride index
// ============================================================
__device__ __forceinline__ unsigned int global_idx() {
    return blockIdx.x * blockDim.x + threadIdx.x;
}

// ============================================================
//  GELU helper (tanh approximation)
//  gelu(x) = x * 0.5 * (1 + tanh(sqrt(2/pi) * (x + 0.044715*x^3)))
// ============================================================
__device__ __forceinline__ float gelu_f(float x) {
    const float k0 = 0.7978845608028654f; // sqrt(2/pi)
    const float k1 = 0.044715f;
    float inner = k0 * (x + k1 * x * x * x);
    return 0.5f * x * (1.0f + tanhf(inner));
}

// ============================================================
//  UNARY KERNELS  (input*, output*, n)
// ============================================================

// ---- f32 ----------------------------------------------------

extern "C" __global__ void neg_f32(const float* input, float* output, unsigned int n) {
    unsigned int i = global_idx();
    if (i < n) output[i] = -input[i];
}

extern "C" __global__ void abs_f32(const float* input, float* output, unsigned int n) {
    unsigned int i = global_idx();
    if (i < n) output[i] = fabsf(input[i]);
}

extern "C" __global__ void sqrt_f32(const float* input, float* output, unsigned int n) {
    unsigned int i = global_idx();
    if (i < n) output[i] = sqrtf(input[i]);
}

extern "C" __global__ void gelu_f32(const float* input, float* output, unsigned int n) {
    unsigned int i = global_idx();
    if (i < n) output[i] = gelu_f(input[i]);
}

extern "C" __global__ void silu_f32(const float* input, float* output, unsigned int n) {
    unsigned int i = global_idx();
    if (i < n) {
        float x = input[i];
        output[i] = x / (1.0f + expf(-x));
    }
}

extern "C" __global__ void sigmoid_f32(const float* input, float* output, unsigned int n) {
    unsigned int i = global_idx();
    if (i < n) output[i] = 1.0f / (1.0f + expf(-input[i]));
}

// ---- f16 ----------------------------------------------------

extern "C" __global__ void neg_f16(const __half* input, __half* output, unsigned int n) {
    unsigned int i = global_idx();
    if (i < n) output[i] = __float2half(-__half2float(input[i]));
}

extern "C" __global__ void abs_f16(const __half* input, __half* output, unsigned int n) {
    unsigned int i = global_idx();
    if (i < n) output[i] = __float2half(fabsf(__half2float(input[i])));
}

extern "C" __global__ void sqrt_f16(const __half* input, __half* output, unsigned int n) {
    unsigned int i = global_idx();
    if (i < n) output[i] = __float2half(sqrtf(__half2float(input[i])));
}

extern "C" __global__ void gelu_f16(const __half* input, __half* output, unsigned int n) {
    unsigned int i = global_idx();
    if (i < n) output[i] = __float2half(gelu_f(__half2float(input[i])));
}

extern "C" __global__ void silu_f16(const __half* input, __half* output, unsigned int n) {
    unsigned int i = global_idx();
    if (i < n) {
        float x = __half2float(input[i]);
        output[i] = __float2half(x / (1.0f + expf(-x)));
    }
}

extern "C" __global__ void sigmoid_f16(const __half* input, __half* output, unsigned int n) {
    unsigned int i = global_idx();
    if (i < n) output[i] = __float2half(1.0f / (1.0f + expf(-__half2float(input[i]))));
}

// ---- bf16 ---------------------------------------------------

extern "C" __global__ void neg_bf16(const __nv_bfloat16* input, __nv_bfloat16* output, unsigned int n) {
    unsigned int i = global_idx();
    if (i < n) output[i] = __float2bfloat16(-__bfloat162float(input[i]));
}

extern "C" __global__ void abs_bf16(const __nv_bfloat16* input, __nv_bfloat16* output, unsigned int n) {
    unsigned int i = global_idx();
    if (i < n) output[i] = __float2bfloat16(fabsf(__bfloat162float(input[i])));
}

extern "C" __global__ void sqrt_bf16(const __nv_bfloat16* input, __nv_bfloat16* output, unsigned int n) {
    unsigned int i = global_idx();
    if (i < n) output[i] = __float2bfloat16(sqrtf(__bfloat162float(input[i])));
}

extern "C" __global__ void gelu_bf16(const __nv_bfloat16* input, __nv_bfloat16* output, unsigned int n) {
    unsigned int i = global_idx();
    if (i < n) output[i] = __float2bfloat16(gelu_f(__bfloat162float(input[i])));
}

extern "C" __global__ void silu_bf16(const __nv_bfloat16* input, __nv_bfloat16* output, unsigned int n) {
    unsigned int i = global_idx();
    if (i < n) {
        float x = __bfloat162float(input[i]);
        output[i] = __float2bfloat16(x / (1.0f + expf(-x)));
    }
}

extern "C" __global__ void sigmoid_bf16(const __nv_bfloat16* input, __nv_bfloat16* output, unsigned int n) {
    unsigned int i = global_idx();
    if (i < n) output[i] = __float2bfloat16(1.0f / (1.0f + expf(-__bfloat162float(input[i]))));
}

// ============================================================
//  BINARY KERNELS  (a*, b*, output*, n)
// ============================================================

// ---- f32 ----------------------------------------------------

extern "C" __global__ void add_f32(const float* a, const float* b, float* output, unsigned int n) {
    unsigned int i = global_idx();
    if (i < n) output[i] = a[i] + b[i];
}

extern "C" __global__ void sub_f32(const float* a, const float* b, float* output, unsigned int n) {
    unsigned int i = global_idx();
    if (i < n) output[i] = a[i] - b[i];
}

extern "C" __global__ void mul_f32(const float* a, const float* b, float* output, unsigned int n) {
    unsigned int i = global_idx();
    if (i < n) output[i] = a[i] * b[i];
}

extern "C" __global__ void div_f32(const float* a, const float* b, float* output, unsigned int n) {
    unsigned int i = global_idx();
    if (i < n) output[i] = a[i] / b[i];
}

// ---- f16 ----------------------------------------------------

extern "C" __global__ void add_f16(const __half* a, const __half* b, __half* output, unsigned int n) {
    unsigned int i = global_idx();
    if (i < n) output[i] = __float2half(__half2float(a[i]) + __half2float(b[i]));
}

extern "C" __global__ void sub_f16(const __half* a, const __half* b, __half* output, unsigned int n) {
    unsigned int i = global_idx();
    if (i < n) output[i] = __float2half(__half2float(a[i]) - __half2float(b[i]));
}

extern "C" __global__ void mul_f16(const __half* a, const __half* b, __half* output, unsigned int n) {
    unsigned int i = global_idx();
    if (i < n) output[i] = __float2half(__half2float(a[i]) * __half2float(b[i]));
}

extern "C" __global__ void div_f16(const __half* a, const __half* b, __half* output, unsigned int n) {
    unsigned int i = global_idx();
    if (i < n) output[i] = __float2half(__half2float(a[i]) / __half2float(b[i]));
}

// ---- bf16 ---------------------------------------------------

extern "C" __global__ void add_bf16(const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* output, unsigned int n) {
    unsigned int i = global_idx();
    if (i < n) output[i] = __float2bfloat16(__bfloat162float(a[i]) + __bfloat162float(b[i]));
}

extern "C" __global__ void sub_bf16(const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* output, unsigned int n) {
    unsigned int i = global_idx();
    if (i < n) output[i] = __float2bfloat16(__bfloat162float(a[i]) - __bfloat162float(b[i]));
}

extern "C" __global__ void mul_bf16(const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* output, unsigned int n) {
    unsigned int i = global_idx();
    if (i < n) output[i] = __float2bfloat16(__bfloat162float(a[i]) * __bfloat162float(b[i]));
}

extern "C" __global__ void div_bf16(const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* output, unsigned int n) {
    unsigned int i = global_idx();
    if (i < n) output[i] = __float2bfloat16(__bfloat162float(a[i]) / __bfloat162float(b[i]));
}

// ============================================================
//  SCALAR KERNELS  (input*, output*, scalar, n)
//  scalar is always f32 regardless of element dtype
// ============================================================

// ---- f32 ----------------------------------------------------

extern "C" __global__ void add_scalar_f32(const float* input, float* output, float scalar, unsigned int n) {
    unsigned int i = global_idx();
    if (i < n) output[i] = input[i] + scalar;
}

extern "C" __global__ void mul_scalar_f32(const float* input, float* output, float scalar, unsigned int n) {
    unsigned int i = global_idx();
    if (i < n) output[i] = input[i] * scalar;
}

// ---- f16 ----------------------------------------------------

extern "C" __global__ void add_scalar_f16(const __half* input, __half* output, float scalar, unsigned int n) {
    unsigned int i = global_idx();
    if (i < n) output[i] = __float2half(__half2float(input[i]) + scalar);
}

extern "C" __global__ void mul_scalar_f16(const __half* input, __half* output, float scalar, unsigned int n) {
    unsigned int i = global_idx();
    if (i < n) output[i] = __float2half(__half2float(input[i]) * scalar);
}

// ---- bf16 ---------------------------------------------------

extern "C" __global__ void add_scalar_bf16(const __nv_bfloat16* input, __nv_bfloat16* output, float scalar, unsigned int n) {
    unsigned int i = global_idx();
    if (i < n) output[i] = __float2bfloat16(__bfloat162float(input[i]) + scalar);
}

extern "C" __global__ void mul_scalar_bf16(const __nv_bfloat16* input, __nv_bfloat16* output, float scalar, unsigned int n) {
    unsigned int i = global_idx();
    if (i < n) output[i] = __float2bfloat16(__bfloat162float(input[i]) * scalar);
}

// ============================================================
//  REDUCTION KERNELS  (input*, output*, inner_size, outer_size)
//
//  Each thread handles one row of length `inner_size`.
//  Grid is launched over `outer_size` rows.
// ============================================================

extern "C" __global__ void sum_reduce_f32(
    const float* input,
    float* output,
    unsigned int inner_size,
    unsigned int outer_size)
{
    unsigned int row = global_idx();
    if (row >= outer_size) return;
    float acc = 0.0f;
    const float* row_ptr = input + (unsigned long long)row * inner_size;
    for (unsigned int j = 0; j < inner_size; ++j) acc += row_ptr[j];
    output[row] = acc;
}

extern "C" __global__ void sum_reduce_f16(
    const __half* input,
    __half* output,
    unsigned int inner_size,
    unsigned int outer_size)
{
    unsigned int row = global_idx();
    if (row >= outer_size) return;
    float acc = 0.0f;
    const __half* row_ptr = input + (unsigned long long)row * inner_size;
    for (unsigned int j = 0; j < inner_size; ++j) acc += __half2float(row_ptr[j]);
    output[row] = __float2half(acc);
}

extern "C" __global__ void sum_reduce_bf16(
    const __nv_bfloat16* input,
    __nv_bfloat16* output,
    unsigned int inner_size,
    unsigned int outer_size)
{
    unsigned int row = global_idx();
    if (row >= outer_size) return;
    float acc = 0.0f;
    const __nv_bfloat16* row_ptr = input + (unsigned long long)row * inner_size;
    for (unsigned int j = 0; j < inner_size; ++j) acc += __bfloat162float(row_ptr[j]);
    output[row] = __float2bfloat16(acc);
}

// ============================================================
//  TRANSPOSE KERNELS
//  (input*, output*, total_elems, ndim, dst_strides*, src_strides_perm*)
//
//  For each output element `i`, we compute multi-dim index via
//  dst_strides, then compute the source linear index via src_strides_perm.
// ============================================================

extern "C" __global__ void transpose_f32(
    const float* input,
    float* output,
    unsigned int total_elems,
    unsigned int ndim,
    const unsigned int* dst_strides,
    const unsigned int* src_strides_perm)
{
    unsigned int i = global_idx();
    if (i >= total_elems) return;
    unsigned int rem = i;
    unsigned int src_idx = 0;
    for (unsigned int d = 0; d < ndim; ++d) {
        unsigned int coord = rem / dst_strides[d];
        rem -= coord * dst_strides[d];
        src_idx += coord * src_strides_perm[d];
    }
    output[i] = input[src_idx];
}

extern "C" __global__ void transpose_f16(
    const __half* input,
    __half* output,
    unsigned int total_elems,
    unsigned int ndim,
    const unsigned int* dst_strides,
    const unsigned int* src_strides_perm)
{
    unsigned int i = global_idx();
    if (i >= total_elems) return;
    unsigned int rem = i;
    unsigned int src_idx = 0;
    for (unsigned int d = 0; d < ndim; ++d) {
        unsigned int coord = rem / dst_strides[d];
        rem -= coord * dst_strides[d];
        src_idx += coord * src_strides_perm[d];
    }
    output[i] = input[src_idx];
}

extern "C" __global__ void transpose_bf16(
    const __nv_bfloat16* input,
    __nv_bfloat16* output,
    unsigned int total_elems,
    unsigned int ndim,
    const unsigned int* dst_strides,
    const unsigned int* src_strides_perm)
{
    unsigned int i = global_idx();
    if (i >= total_elems) return;
    unsigned int rem = i;
    unsigned int src_idx = 0;
    for (unsigned int d = 0; d < ndim; ++d) {
        unsigned int coord = rem / dst_strides[d];
        rem -= coord * dst_strides[d];
        src_idx += coord * src_strides_perm[d];
    }
    output[i] = input[src_idx];
}

// ============================================================
//  MULTI-HEAD ATTENTION RESHAPE KERNELS
//
//  reshape_bshd_to_bhsd: [B, S, H*D] -> [B*H, S, D]
//  reshape_bhsd_to_bshd: [B*H, S, D] -> [B, S, H*D]
//
//  One thread per element. Reinterprets the interleaved head
//  layout to/from a batched head layout for cuBLAS gemm.
// ============================================================

extern "C" __global__ void reshape_bshd_to_bhsd_f32(
    const float* input,
    float* output,
    unsigned int batch,
    unsigned int seq_len,
    unsigned int num_heads,
    unsigned int head_dim,
    unsigned int total)
{
    unsigned int i = global_idx();
    if (i >= total) return;

    // Decompose flat output index into (b, h, s, d)
    // Output layout: [B*H, S, D] where outer dim = b*H + h
    unsigned int d  = i % head_dim;
    unsigned int s  = (i / head_dim) % seq_len;
    unsigned int bh = i / (seq_len * head_dim);
    unsigned int b  = bh / num_heads;
    unsigned int h  = bh % num_heads;

    // Input layout: [B, S, H*D] -> index = b * (S * H * D) + s * (H * D) + h * D + d
    unsigned int src_idx = b * (seq_len * num_heads * head_dim)
                         + s * (num_heads * head_dim)
                         + h * head_dim
                         + d;
    output[i] = input[src_idx];
}

extern "C" __global__ void reshape_bhsd_to_bshd_f32(
    const float* input,
    float* output,
    unsigned int batch,
    unsigned int seq_len,
    unsigned int num_heads,
    unsigned int head_dim,
    unsigned int total)
{
    unsigned int i = global_idx();
    if (i >= total) return;

    // Decompose flat output index into (b, s, h, d)
    // Output layout: [B, S, H*D] -> index = b * (S * H * D) + s * (H * D) + h * D + d
    unsigned int hd = i % (num_heads * head_dim);
    unsigned int h  = hd / head_dim;
    unsigned int d  = hd % head_dim;
    unsigned int s  = (i / (num_heads * head_dim)) % seq_len;
    unsigned int b  = i / (seq_len * num_heads * head_dim);

    // Input layout: [B*H, S, D] -> index = (b*H + h) * (S * D) + s * D + d
    unsigned int src_idx = (b * num_heads + h) * (seq_len * head_dim)
                         + s * head_dim
                         + d;
    output[i] = input[src_idx];
}

// ---- f16 reshape kernels ----

extern "C" __global__ void reshape_bshd_to_bhsd_f16(
    const __half* input,
    __half* output,
    unsigned int batch,
    unsigned int seq_len,
    unsigned int num_heads,
    unsigned int head_dim,
    unsigned int total)
{
    unsigned int i = global_idx();
    if (i >= total) return;
    unsigned int d  = i % head_dim;
    unsigned int s  = (i / head_dim) % seq_len;
    unsigned int bh = i / (seq_len * head_dim);
    unsigned int b  = bh / num_heads;
    unsigned int h  = bh % num_heads;
    unsigned int src_idx = b * (seq_len * num_heads * head_dim)
                         + s * (num_heads * head_dim)
                         + h * head_dim
                         + d;
    output[i] = input[src_idx];
}

extern "C" __global__ void reshape_bhsd_to_bshd_f16(
    const __half* input,
    __half* output,
    unsigned int batch,
    unsigned int seq_len,
    unsigned int num_heads,
    unsigned int head_dim,
    unsigned int total)
{
    unsigned int i = global_idx();
    if (i >= total) return;
    unsigned int hd = i % (num_heads * head_dim);
    unsigned int h  = hd / head_dim;
    unsigned int d  = hd % head_dim;
    unsigned int s  = (i / (num_heads * head_dim)) % seq_len;
    unsigned int b  = i / (seq_len * num_heads * head_dim);
    unsigned int src_idx = (b * num_heads + h) * (seq_len * head_dim)
                         + s * head_dim
                         + d;
    output[i] = input[src_idx];
}

// ---- bf16 reshape kernels ----

extern "C" __global__ void reshape_bshd_to_bhsd_bf16(
    const __nv_bfloat16* input,
    __nv_bfloat16* output,
    unsigned int batch,
    unsigned int seq_len,
    unsigned int num_heads,
    unsigned int head_dim,
    unsigned int total)
{
    unsigned int i = global_idx();
    if (i >= total) return;
    unsigned int d  = i % head_dim;
    unsigned int s  = (i / head_dim) % seq_len;
    unsigned int bh = i / (seq_len * head_dim);
    unsigned int b  = bh / num_heads;
    unsigned int h  = bh % num_heads;
    unsigned int src_idx = b * (seq_len * num_heads * head_dim)
                         + s * (num_heads * head_dim)
                         + h * head_dim
                         + d;
    output[i] = input[src_idx];
}

extern "C" __global__ void reshape_bhsd_to_bshd_bf16(
    const __nv_bfloat16* input,
    __nv_bfloat16* output,
    unsigned int batch,
    unsigned int seq_len,
    unsigned int num_heads,
    unsigned int head_dim,
    unsigned int total)
{
    unsigned int i = global_idx();
    if (i >= total) return;
    unsigned int hd = i % (num_heads * head_dim);
    unsigned int h  = hd / head_dim;
    unsigned int d  = hd % head_dim;
    unsigned int s  = (i / (num_heads * head_dim)) % seq_len;
    unsigned int b  = i / (seq_len * num_heads * head_dim);
    unsigned int src_idx = (b * num_heads + h) * (seq_len * head_dim)
                         + s * head_dim
                         + d;
    output[i] = input[src_idx];
}

// ============================================================
//  LAYER NORM KERNELS
//  (input*, weight*, bias*, output*, n_rows, norm_size, eps)
//
//  One thread per row. Each row has `norm_size` elements.
//  Computes mean and variance over the row, normalises, then
//  applies the affine transform (weight, bias).
// ============================================================

extern "C" __global__ void layer_norm_f32(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    unsigned int n_rows,
    unsigned int norm_size,
    float eps)
{
    unsigned int row = global_idx();
    if (row >= n_rows) return;
    const float* in_row = input + (unsigned long long)row * norm_size;
    float* out_row = output + (unsigned long long)row * norm_size;

    // compute mean
    float mean = 0.0f;
    for (unsigned int j = 0; j < norm_size; ++j) mean += in_row[j];
    mean /= (float)norm_size;

    // compute variance
    float var = 0.0f;
    for (unsigned int j = 0; j < norm_size; ++j) {
        float d = in_row[j] - mean;
        var += d * d;
    }
    var /= (float)norm_size;

    float inv_std = rsqrtf(var + eps);
    for (unsigned int j = 0; j < norm_size; ++j) {
        out_row[j] = (in_row[j] - mean) * inv_std * weight[j] + bias[j];
    }
}

extern "C" __global__ void layer_norm_f16(
    const __half* input,
    const __half* weight,
    const __half* bias,
    __half* output,
    unsigned int n_rows,
    unsigned int norm_size,
    float eps)
{
    unsigned int row = global_idx();
    if (row >= n_rows) return;
    const __half* in_row = input + (unsigned long long)row * norm_size;
    __half* out_row = output + (unsigned long long)row * norm_size;

    float mean = 0.0f;
    for (unsigned int j = 0; j < norm_size; ++j) mean += __half2float(in_row[j]);
    mean /= (float)norm_size;

    float var = 0.0f;
    for (unsigned int j = 0; j < norm_size; ++j) {
        float d = __half2float(in_row[j]) - mean;
        var += d * d;
    }
    var /= (float)norm_size;

    float inv_std = rsqrtf(var + eps);
    for (unsigned int j = 0; j < norm_size; ++j) {
        float v = (__half2float(in_row[j]) - mean) * inv_std
                  * __half2float(weight[j]) + __half2float(bias[j]);
        out_row[j] = __float2half(v);
    }
}

extern "C" __global__ void layer_norm_bf16(
    const __nv_bfloat16* input,
    const __nv_bfloat16* weight,
    const __nv_bfloat16* bias,
    __nv_bfloat16* output,
    unsigned int n_rows,
    unsigned int norm_size,
    float eps)
{
    unsigned int row = global_idx();
    if (row >= n_rows) return;
    const __nv_bfloat16* in_row = input + (unsigned long long)row * norm_size;
    __nv_bfloat16* out_row = output + (unsigned long long)row * norm_size;

    float mean = 0.0f;
    for (unsigned int j = 0; j < norm_size; ++j) mean += __bfloat162float(in_row[j]);
    mean /= (float)norm_size;

    float var = 0.0f;
    for (unsigned int j = 0; j < norm_size; ++j) {
        float d = __bfloat162float(in_row[j]) - mean;
        var += d * d;
    }
    var /= (float)norm_size;

    float inv_std = rsqrtf(var + eps);
    for (unsigned int j = 0; j < norm_size; ++j) {
        float v = (__bfloat162float(in_row[j]) - mean) * inv_std
                  * __bfloat162float(weight[j]) + __bfloat162float(bias[j]);
        out_row[j] = __float2bfloat16(v);
    }
}

// ============================================================
//  GROUP NORM KERNELS
//  (input*, weight*, bias*, output*,
//   batch, channels, spatial, num_groups, eps)
//
//  One thread per (batch, group) pair.
//  channels_per_group = channels / num_groups
//  Group g covers channels [g*cpg .. (g+1)*cpg).
//  Each such group covers channels_per_group * spatial elements.
// ============================================================

extern "C" __global__ void group_norm_f32(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    unsigned int batch,
    unsigned int channels,
    unsigned int spatial,
    unsigned int num_groups,
    float eps)
{
    unsigned int tid = global_idx();
    unsigned int total_groups = batch * num_groups;
    if (tid >= total_groups) return;

    unsigned int n = tid / num_groups;
    unsigned int g = tid % num_groups;
    unsigned int cpg = channels / num_groups;  // channels per group
    unsigned int group_elems = cpg * spatial;

    // mean
    float mean = 0.0f;
    for (unsigned int c = 0; c < cpg; ++c) {
        unsigned int ch = g * cpg + c;
        const float* ptr = input + ((unsigned long long)n * channels + ch) * spatial;
        for (unsigned int s = 0; s < spatial; ++s) mean += ptr[s];
    }
    mean /= (float)group_elems;

    // variance
    float var = 0.0f;
    for (unsigned int c = 0; c < cpg; ++c) {
        unsigned int ch = g * cpg + c;
        const float* ptr = input + ((unsigned long long)n * channels + ch) * spatial;
        for (unsigned int s = 0; s < spatial; ++s) {
            float d = ptr[s] - mean;
            var += d * d;
        }
    }
    var /= (float)group_elems;

    float inv_std = rsqrtf(var + eps);

    // normalise + affine
    for (unsigned int c = 0; c < cpg; ++c) {
        unsigned int ch = g * cpg + c;
        const float* in_ptr = input + ((unsigned long long)n * channels + ch) * spatial;
        float* out_ptr = output + ((unsigned long long)n * channels + ch) * spatial;
        float w = weight[ch];
        float b = bias[ch];
        for (unsigned int s = 0; s < spatial; ++s) {
            out_ptr[s] = (in_ptr[s] - mean) * inv_std * w + b;
        }
    }
}

extern "C" __global__ void group_norm_f16(
    const __half* input,
    const __half* weight,
    const __half* bias,
    __half* output,
    unsigned int batch,
    unsigned int channels,
    unsigned int spatial,
    unsigned int num_groups,
    float eps)
{
    unsigned int tid = global_idx();
    unsigned int total_groups = batch * num_groups;
    if (tid >= total_groups) return;

    unsigned int n = tid / num_groups;
    unsigned int g = tid % num_groups;
    unsigned int cpg = channels / num_groups;
    unsigned int group_elems = cpg * spatial;

    float mean = 0.0f;
    for (unsigned int c = 0; c < cpg; ++c) {
        unsigned int ch = g * cpg + c;
        const __half* ptr = input + ((unsigned long long)n * channels + ch) * spatial;
        for (unsigned int s = 0; s < spatial; ++s) mean += __half2float(ptr[s]);
    }
    mean /= (float)group_elems;

    float var = 0.0f;
    for (unsigned int c = 0; c < cpg; ++c) {
        unsigned int ch = g * cpg + c;
        const __half* ptr = input + ((unsigned long long)n * channels + ch) * spatial;
        for (unsigned int s = 0; s < spatial; ++s) {
            float d = __half2float(ptr[s]) - mean;
            var += d * d;
        }
    }
    var /= (float)group_elems;

    float inv_std = rsqrtf(var + eps);

    for (unsigned int c = 0; c < cpg; ++c) {
        unsigned int ch = g * cpg + c;
        const __half* in_ptr = input + ((unsigned long long)n * channels + ch) * spatial;
        __half* out_ptr = output + ((unsigned long long)n * channels + ch) * spatial;
        float w = __half2float(weight[ch]);
        float b = __half2float(bias[ch]);
        for (unsigned int s = 0; s < spatial; ++s) {
            float v = (__half2float(in_ptr[s]) - mean) * inv_std * w + b;
            out_ptr[s] = __float2half(v);
        }
    }
}

extern "C" __global__ void group_norm_bf16(
    const __nv_bfloat16* input,
    const __nv_bfloat16* weight,
    const __nv_bfloat16* bias,
    __nv_bfloat16* output,
    unsigned int batch,
    unsigned int channels,
    unsigned int spatial,
    unsigned int num_groups,
    float eps)
{
    unsigned int tid = global_idx();
    unsigned int total_groups = batch * num_groups;
    if (tid >= total_groups) return;

    unsigned int n = tid / num_groups;
    unsigned int g = tid % num_groups;
    unsigned int cpg = channels / num_groups;
    unsigned int group_elems = cpg * spatial;

    float mean = 0.0f;
    for (unsigned int c = 0; c < cpg; ++c) {
        unsigned int ch = g * cpg + c;
        const __nv_bfloat16* ptr = input + ((unsigned long long)n * channels + ch) * spatial;
        for (unsigned int s = 0; s < spatial; ++s) mean += __bfloat162float(ptr[s]);
    }
    mean /= (float)group_elems;

    float var = 0.0f;
    for (unsigned int c = 0; c < cpg; ++c) {
        unsigned int ch = g * cpg + c;
        const __nv_bfloat16* ptr = input + ((unsigned long long)n * channels + ch) * spatial;
        for (unsigned int s = 0; s < spatial; ++s) {
            float d = __bfloat162float(ptr[s]) - mean;
            var += d * d;
        }
    }
    var /= (float)group_elems;

    float inv_std = rsqrtf(var + eps);

    for (unsigned int c = 0; c < cpg; ++c) {
        unsigned int ch = g * cpg + c;
        const __nv_bfloat16* in_ptr = input + ((unsigned long long)n * channels + ch) * spatial;
        __nv_bfloat16* out_ptr = output + ((unsigned long long)n * channels + ch) * spatial;
        float w = __bfloat162float(weight[ch]);
        float b = __bfloat162float(bias[ch]);
        for (unsigned int s = 0; s < spatial; ++s) {
            float v = (__bfloat162float(in_ptr[s]) - mean) * inv_std * w + b;
            out_ptr[s] = __float2bfloat16(v);
        }
    }
}

// ============================================================
//  DTYPE CAST KERNELS  (input*, output*, n)
//
//  Device-side casts between f32, f16, and bf16 to avoid
//  GPU -> CPU -> GPU round-trips.
// ============================================================

// f32 -> bf16
extern "C" __global__ void cast_f32_to_bf16(const float* input, __nv_bfloat16* output, unsigned int n) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) output[i] = __float2bfloat16(input[i]);
}

// bf16 -> f32
extern "C" __global__ void cast_bf16_to_f32(const __nv_bfloat16* input, float* output, unsigned int n) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) output[i] = __bfloat162float(input[i]);
}

// f32 -> f16
extern "C" __global__ void cast_f32_to_f16(const float* input, __half* output, unsigned int n) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) output[i] = __float2half(input[i]);
}

// f16 -> f32
extern "C" __global__ void cast_f16_to_f32(const __half* input, float* output, unsigned int n) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) output[i] = __half2float(input[i]);
}

// f16 -> bf16
extern "C" __global__ void cast_f16_to_bf16(const __half* input, __nv_bfloat16* output, unsigned int n) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) output[i] = __float2bfloat16(__half2float(input[i]));
}

// bf16 -> f16
extern "C" __global__ void cast_bf16_to_f16(const __nv_bfloat16* input, __half* output, unsigned int n) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) output[i] = __float2half(__bfloat162float(input[i]));
}

// ============================================================
//  UPSAMPLE NEAREST 2x KERNELS
//  Input: [N, C, H, W], Output: [N, C, 2H, 2W]
//  One thread per output element.
// ============================================================

extern "C" __global__ void upsample_nearest2x_f32(
    const float* input, float* output,
    unsigned int n, unsigned int c, unsigned int h, unsigned int w,
    unsigned int total)
{
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    unsigned int ow = w * 2;
    unsigned int oh = h * 2;
    // Decompose output index
    unsigned int ox = i % ow;
    unsigned int oy = (i / ow) % oh;
    unsigned int ch = (i / (ow * oh)) % c;
    unsigned int batch = i / (ow * oh * c);
    // Source coordinates
    unsigned int sx = ox / 2;
    unsigned int sy = oy / 2;
    unsigned int src_idx = batch * (c * h * w) + ch * (h * w) + sy * w + sx;
    output[i] = input[src_idx];
}

extern "C" __global__ void upsample_nearest2x_f16(
    const __half* input, __half* output,
    unsigned int n, unsigned int c, unsigned int h, unsigned int w,
    unsigned int total)
{
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    unsigned int ow = w * 2;
    unsigned int oh = h * 2;
    unsigned int ox = i % ow;
    unsigned int oy = (i / ow) % oh;
    unsigned int ch = (i / (ow * oh)) % c;
    unsigned int batch = i / (ow * oh * c);
    unsigned int sx = ox / 2;
    unsigned int sy = oy / 2;
    unsigned int src_idx = batch * (c * h * w) + ch * (h * w) + sy * w + sx;
    output[i] = input[src_idx];
}

extern "C" __global__ void upsample_nearest2x_bf16(
    const __nv_bfloat16* input, __nv_bfloat16* output,
    unsigned int n, unsigned int c, unsigned int h, unsigned int w,
    unsigned int total)
{
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    unsigned int ow = w * 2;
    unsigned int oh = h * 2;
    unsigned int ox = i % ow;
    unsigned int oy = (i / ow) % oh;
    unsigned int ch = (i / (ow * oh)) % c;
    unsigned int batch = i / (ow * oh * c);
    unsigned int sx = ox / 2;
    unsigned int sy = oy / 2;
    unsigned int src_idx = batch * (c * h * w) + ch * (h * w) + sy * w + sx;
    output[i] = input[src_idx];
}

// ============================================================
//  CAT (CONCATENATION) KERNELS
//  Concatenate two tensors along an arbitrary dimension.
//
//  Parameters:
//    a, b      - input tensors
//    output    - output tensor
//    outer     - product of dims before the cat dimension
//    a_dim     - size of cat dimension in tensor a
//    b_dim     - size of cat dimension in tensor b
//    inner     - product of dims after the cat dimension
//    total     - total output elements = outer * (a_dim + b_dim) * inner
// ============================================================

extern "C" __global__ void cat_2_f32(
    const float* a, const float* b, float* output,
    unsigned int outer, unsigned int a_dim, unsigned int b_dim, unsigned int inner,
    unsigned int total)
{
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    unsigned int cat_dim = a_dim + b_dim;
    unsigned int inner_idx = i % inner;
    unsigned int dim_idx = (i / inner) % cat_dim;
    unsigned int outer_idx = i / (cat_dim * inner);
    if (dim_idx < a_dim) {
        output[i] = a[outer_idx * a_dim * inner + dim_idx * inner + inner_idx];
    } else {
        output[i] = b[outer_idx * b_dim * inner + (dim_idx - a_dim) * inner + inner_idx];
    }
}

extern "C" __global__ void cat_2_f16(
    const __half* a, const __half* b, __half* output,
    unsigned int outer, unsigned int a_dim, unsigned int b_dim, unsigned int inner,
    unsigned int total)
{
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    unsigned int cat_dim = a_dim + b_dim;
    unsigned int inner_idx = i % inner;
    unsigned int dim_idx = (i / inner) % cat_dim;
    unsigned int outer_idx = i / (cat_dim * inner);
    if (dim_idx < a_dim) {
        output[i] = a[outer_idx * a_dim * inner + dim_idx * inner + inner_idx];
    } else {
        output[i] = b[outer_idx * b_dim * inner + (dim_idx - a_dim) * inner + inner_idx];
    }
}

extern "C" __global__ void cat_2_bf16(
    const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* output,
    unsigned int outer, unsigned int a_dim, unsigned int b_dim, unsigned int inner,
    unsigned int total)
{
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    unsigned int cat_dim = a_dim + b_dim;
    unsigned int inner_idx = i % inner;
    unsigned int dim_idx = (i / inner) % cat_dim;
    unsigned int outer_idx = i / (cat_dim * inner);
    if (dim_idx < a_dim) {
        output[i] = a[outer_idx * a_dim * inner + dim_idx * inner + inner_idx];
    } else {
        output[i] = b[outer_idx * b_dim * inner + (dim_idx - a_dim) * inner + inner_idx];
    }
}

// ============================================================
//  SLICE (CHUNK) KERNELS
//  Extract a contiguous slice along a dimension.
//
//  Parameters:
//    input      - source tensor
//    output     - destination tensor
//    outer      - product of dims before the slice dimension
//    src_dim    - full size of the slice dimension in the source
//    chunk_size - size of the slice to extract
//    offset     - starting offset in the slice dimension
//    inner      - product of dims after the slice dimension
//    total      - total output elements = outer * chunk_size * inner
// ============================================================

extern "C" __global__ void slice_f32(
    const float* input, float* output,
    unsigned int outer, unsigned int src_dim, unsigned int chunk_size, unsigned int offset,
    unsigned int inner, unsigned int total)
{
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    unsigned int inner_idx = i % inner;
    unsigned int dim_idx = (i / inner) % chunk_size;
    unsigned int outer_idx = i / (chunk_size * inner);
    unsigned int src_idx = outer_idx * src_dim * inner + (dim_idx + offset) * inner + inner_idx;
    output[i] = input[src_idx];
}

extern "C" __global__ void slice_f16(
    const __half* input, __half* output,
    unsigned int outer, unsigned int src_dim, unsigned int chunk_size, unsigned int offset,
    unsigned int inner, unsigned int total)
{
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    unsigned int inner_idx = i % inner;
    unsigned int dim_idx = (i / inner) % chunk_size;
    unsigned int outer_idx = i / (chunk_size * inner);
    unsigned int src_idx = outer_idx * src_dim * inner + (dim_idx + offset) * inner + inner_idx;
    output[i] = input[src_idx];
}

extern "C" __global__ void slice_bf16(
    const __nv_bfloat16* input, __nv_bfloat16* output,
    unsigned int outer, unsigned int src_dim, unsigned int chunk_size, unsigned int offset,
    unsigned int inner, unsigned int total)
{
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    unsigned int inner_idx = i % inner;
    unsigned int dim_idx = (i / inner) % chunk_size;
    unsigned int outer_idx = i / (chunk_size * inner);
    unsigned int src_idx = outer_idx * src_dim * inner + (dim_idx + offset) * inner + inner_idx;
    output[i] = input[src_idx];
}
"#;
