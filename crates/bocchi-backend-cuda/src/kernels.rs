//! PTX kernel source strings for element-wise and reduction operations.
//!
//! These are compiled at runtime via `CudaContext::load_module` (JIT from PTX).
//! F32 kernels operate directly on contiguous f32 buffers.
//! F16/BF16 kernels load in native format, convert to f32 in-register for
//! computation, convert back, and store in native format -- no separate
//! cast buffers are ever allocated.

/// PTX module containing all element-wise unary, binary, scalar, and
/// reduction kernels for f32.
///
/// Kernels:
///   neg_f32, abs_f32, sqrt_f32, gelu_f32, silu_f32, sigmoid_f32,
///   add_f32, sub_f32, mul_f32, div_f32,
///   add_scalar_f32, mul_scalar_f32,
///   sum_reduce_f32, mean_reduce_f32,
///   transpose_f32, cat_copy_f32,
///   group_norm_f32, layer_norm_f32
const ELEMENTWISE_F32_PTX: &str = r#"
.version 7.0
.target sm_70
.address_size 64

// ==========================================================================
// Unary kernels:  (input*, output*, n)
// ==========================================================================

.visible .entry neg_f32(
    .param .u64 input,
    .param .u64 output,
    .param .u32 n
)
{
    .reg .u32 %tid, %bid, %bdim, %idx, %n_val;
    .reg .u64 %in_ptr, %out_ptr, %off;
    .reg .f32 %val, %res;
    .reg .pred %p;

    ld.param.u64 %in_ptr, [input];
    ld.param.u64 %out_ptr, [output];
    ld.param.u32 %n_val, [n];

    mov.u32 %tid, %tid.x;
    mov.u32 %bid, %ctaid.x;
    mov.u32 %bdim, %ntid.x;
    mad.lo.u32 %idx, %bid, %bdim, %tid;

    setp.ge.u32 %p, %idx, %n_val;
    @%p bra done_neg;

    mul.wide.u32 %off, %idx, 4;
    add.u64 %in_ptr, %in_ptr, %off;
    add.u64 %out_ptr, %out_ptr, %off;

    ld.global.f32 %val, [%in_ptr];
    neg.f32 %res, %val;
    st.global.f32 [%out_ptr], %res;

done_neg:
    ret;
}

.visible .entry abs_f32(
    .param .u64 input,
    .param .u64 output,
    .param .u32 n
)
{
    .reg .u32 %tid, %bid, %bdim, %idx, %n_val;
    .reg .u64 %in_ptr, %out_ptr, %off;
    .reg .f32 %val, %res;
    .reg .pred %p;

    ld.param.u64 %in_ptr, [input];
    ld.param.u64 %out_ptr, [output];
    ld.param.u32 %n_val, [n];

    mov.u32 %tid, %tid.x;
    mov.u32 %bid, %ctaid.x;
    mov.u32 %bdim, %ntid.x;
    mad.lo.u32 %idx, %bid, %bdim, %tid;

    setp.ge.u32 %p, %idx, %n_val;
    @%p bra done_abs;

    mul.wide.u32 %off, %idx, 4;
    add.u64 %in_ptr, %in_ptr, %off;
    add.u64 %out_ptr, %out_ptr, %off;

    ld.global.f32 %val, [%in_ptr];
    abs.f32 %res, %val;
    st.global.f32 [%out_ptr], %res;

done_abs:
    ret;
}

.visible .entry sqrt_f32(
    .param .u64 input,
    .param .u64 output,
    .param .u32 n
)
{
    .reg .u32 %tid, %bid, %bdim, %idx, %n_val;
    .reg .u64 %in_ptr, %out_ptr, %off;
    .reg .f32 %val, %res;
    .reg .pred %p;

    ld.param.u64 %in_ptr, [input];
    ld.param.u64 %out_ptr, [output];
    ld.param.u32 %n_val, [n];

    mov.u32 %tid, %tid.x;
    mov.u32 %bid, %ctaid.x;
    mov.u32 %bdim, %ntid.x;
    mad.lo.u32 %idx, %bid, %bdim, %tid;

    setp.ge.u32 %p, %idx, %n_val;
    @%p bra done_sqrt;

    mul.wide.u32 %off, %idx, 4;
    add.u64 %in_ptr, %in_ptr, %off;
    add.u64 %out_ptr, %out_ptr, %off;

    ld.global.f32 %val, [%in_ptr];
    sqrt.approx.f32 %res, %val;
    st.global.f32 [%out_ptr], %res;

done_sqrt:
    ret;
}

// GELU approximate: x * 0.5 * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
// We use the tanh approximation via ex2 instructions.
.visible .entry gelu_f32(
    .param .u64 input,
    .param .u64 output,
    .param .u32 n
)
{
    .reg .u32 %tid, %bid, %bdim, %idx, %n_val;
    .reg .u64 %in_ptr, %out_ptr, %off;
    .reg .f32 %x, %x3, %inner, %t, %ep, %en, %tanh_val, %cdf, %res;
    .reg .f32 %sqrt2pi, %coeff, %half, %one, %two, %log2e;
    .reg .pred %p;

    ld.param.u64 %in_ptr, [input];
    ld.param.u64 %out_ptr, [output];
    ld.param.u32 %n_val, [n];

    mov.u32 %tid, %tid.x;
    mov.u32 %bid, %ctaid.x;
    mov.u32 %bdim, %ntid.x;
    mad.lo.u32 %idx, %bid, %bdim, %tid;

    setp.ge.u32 %p, %idx, %n_val;
    @%p bra done_gelu;

    mul.wide.u32 %off, %idx, 4;
    add.u64 %in_ptr, %in_ptr, %off;
    add.u64 %out_ptr, %out_ptr, %off;

    ld.global.f32 %x, [%in_ptr];

    // Constants
    mov.f32 %sqrt2pi, 0f3fCC422A;  // sqrt(2/pi) ~ 0.7978845608
    mov.f32 %coeff, 0f3D372713;    // 0.044715
    mov.f32 %half, 0f3F000000;     // 0.5
    mov.f32 %one, 0f3F800000;      // 1.0
    mov.f32 %two, 0f40000000;      // 2.0
    mov.f32 %log2e, 0f3FB8AA3B;    // log2(e) ~ 1.4426950408

    // x^3
    mul.f32 %x3, %x, %x;
    mul.f32 %x3, %x3, %x;
    // inner = sqrt(2/pi) * (x + 0.044715 * x^3)
    mul.f32 %inner, %coeff, %x3;
    add.f32 %inner, %inner, %x;
    mul.f32 %inner, %sqrt2pi, %inner;
    // tanh(inner) = (e^(2*inner) - 1) / (e^(2*inner) + 1)
    mul.f32 %t, %two, %inner;
    mul.f32 %t, %t, %log2e;
    ex2.approx.f32 %ep, %t;
    // tanh = (ep - 1) / (ep + 1)
    add.f32 %en, %ep, %one;
    sub.f32 %tanh_val, %ep, %one;
    div.approx.f32 %tanh_val, %tanh_val, %en;
    // cdf = 0.5 * (1 + tanh)
    add.f32 %cdf, %one, %tanh_val;
    mul.f32 %cdf, %half, %cdf;
    // result = x * cdf
    mul.f32 %res, %x, %cdf;
    st.global.f32 [%out_ptr], %res;

done_gelu:
    ret;
}

// SiLU: x * sigmoid(x) = x / (1 + exp(-x))
.visible .entry silu_f32(
    .param .u64 input,
    .param .u64 output,
    .param .u32 n
)
{
    .reg .u32 %tid, %bid, %bdim, %idx, %n_val;
    .reg .u64 %in_ptr, %out_ptr, %off;
    .reg .f32 %x, %neg_x, %exp_val, %denom, %sig, %res;
    .reg .f32 %one, %log2e;
    .reg .pred %p;

    ld.param.u64 %in_ptr, [input];
    ld.param.u64 %out_ptr, [output];
    ld.param.u32 %n_val, [n];

    mov.u32 %tid, %tid.x;
    mov.u32 %bid, %ctaid.x;
    mov.u32 %bdim, %ntid.x;
    mad.lo.u32 %idx, %bid, %bdim, %tid;

    setp.ge.u32 %p, %idx, %n_val;
    @%p bra done_silu;

    mul.wide.u32 %off, %idx, 4;
    add.u64 %in_ptr, %in_ptr, %off;
    add.u64 %out_ptr, %out_ptr, %off;

    ld.global.f32 %x, [%in_ptr];

    mov.f32 %one, 0f3F800000;
    mov.f32 %log2e, 0f3FB8AA3B;

    // sigmoid(x) = 1 / (1 + exp(-x))
    neg.f32 %neg_x, %x;
    mul.f32 %neg_x, %neg_x, %log2e;
    ex2.approx.f32 %exp_val, %neg_x;
    add.f32 %denom, %one, %exp_val;
    div.approx.f32 %sig, %one, %denom;
    mul.f32 %res, %x, %sig;
    st.global.f32 [%out_ptr], %res;

done_silu:
    ret;
}

// Sigmoid: 1 / (1 + exp(-x))
.visible .entry sigmoid_f32(
    .param .u64 input,
    .param .u64 output,
    .param .u32 n
)
{
    .reg .u32 %tid, %bid, %bdim, %idx, %n_val;
    .reg .u64 %in_ptr, %out_ptr, %off;
    .reg .f32 %x, %neg_x, %exp_val, %denom, %res;
    .reg .f32 %one, %log2e;
    .reg .pred %p;

    ld.param.u64 %in_ptr, [input];
    ld.param.u64 %out_ptr, [output];
    ld.param.u32 %n_val, [n];

    mov.u32 %tid, %tid.x;
    mov.u32 %bid, %ctaid.x;
    mov.u32 %bdim, %ntid.x;
    mad.lo.u32 %idx, %bid, %bdim, %tid;

    setp.ge.u32 %p, %idx, %n_val;
    @%p bra done_sigmoid;

    mul.wide.u32 %off, %idx, 4;
    add.u64 %in_ptr, %in_ptr, %off;
    add.u64 %out_ptr, %out_ptr, %off;

    ld.global.f32 %x, [%in_ptr];

    mov.f32 %one, 0f3F800000;
    mov.f32 %log2e, 0f3FB8AA3B;

    neg.f32 %neg_x, %x;
    mul.f32 %neg_x, %neg_x, %log2e;
    ex2.approx.f32 %exp_val, %neg_x;
    add.f32 %denom, %one, %exp_val;
    div.approx.f32 %res, %one, %denom;
    st.global.f32 [%out_ptr], %res;

done_sigmoid:
    ret;
}

// ==========================================================================
// Binary kernels:  (a*, b*, output*, n)
// ==========================================================================

.visible .entry add_f32(
    .param .u64 a_ptr,
    .param .u64 b_ptr,
    .param .u64 out_ptr,
    .param .u32 n
)
{
    .reg .u32 %tid, %bid, %bdim, %idx, %n_val;
    .reg .u64 %a, %b, %o, %off;
    .reg .f32 %va, %vb, %res;
    .reg .pred %p;

    ld.param.u64 %a, [a_ptr];
    ld.param.u64 %b, [b_ptr];
    ld.param.u64 %o, [out_ptr];
    ld.param.u32 %n_val, [n];

    mov.u32 %tid, %tid.x;
    mov.u32 %bid, %ctaid.x;
    mov.u32 %bdim, %ntid.x;
    mad.lo.u32 %idx, %bid, %bdim, %tid;

    setp.ge.u32 %p, %idx, %n_val;
    @%p bra done_add;

    mul.wide.u32 %off, %idx, 4;
    add.u64 %a, %a, %off;
    add.u64 %b, %b, %off;
    add.u64 %o, %o, %off;

    ld.global.f32 %va, [%a];
    ld.global.f32 %vb, [%b];
    add.f32 %res, %va, %vb;
    st.global.f32 [%o], %res;

done_add:
    ret;
}

.visible .entry sub_f32(
    .param .u64 a_ptr,
    .param .u64 b_ptr,
    .param .u64 out_ptr,
    .param .u32 n
)
{
    .reg .u32 %tid, %bid, %bdim, %idx, %n_val;
    .reg .u64 %a, %b, %o, %off;
    .reg .f32 %va, %vb, %res;
    .reg .pred %p;

    ld.param.u64 %a, [a_ptr];
    ld.param.u64 %b, [b_ptr];
    ld.param.u64 %o, [out_ptr];
    ld.param.u32 %n_val, [n];

    mov.u32 %tid, %tid.x;
    mov.u32 %bid, %ctaid.x;
    mov.u32 %bdim, %ntid.x;
    mad.lo.u32 %idx, %bid, %bdim, %tid;

    setp.ge.u32 %p, %idx, %n_val;
    @%p bra done_sub;

    mul.wide.u32 %off, %idx, 4;
    add.u64 %a, %a, %off;
    add.u64 %b, %b, %off;
    add.u64 %o, %o, %off;

    ld.global.f32 %va, [%a];
    ld.global.f32 %vb, [%b];
    sub.f32 %res, %va, %vb;
    st.global.f32 [%o], %res;

done_sub:
    ret;
}

.visible .entry mul_f32(
    .param .u64 a_ptr,
    .param .u64 b_ptr,
    .param .u64 out_ptr,
    .param .u32 n
)
{
    .reg .u32 %tid, %bid, %bdim, %idx, %n_val;
    .reg .u64 %a, %b, %o, %off;
    .reg .f32 %va, %vb, %res;
    .reg .pred %p;

    ld.param.u64 %a, [a_ptr];
    ld.param.u64 %b, [b_ptr];
    ld.param.u64 %o, [out_ptr];
    ld.param.u32 %n_val, [n];

    mov.u32 %tid, %tid.x;
    mov.u32 %bid, %ctaid.x;
    mov.u32 %bdim, %ntid.x;
    mad.lo.u32 %idx, %bid, %bdim, %tid;

    setp.ge.u32 %p, %idx, %n_val;
    @%p bra done_mul;

    mul.wide.u32 %off, %idx, 4;
    add.u64 %a, %a, %off;
    add.u64 %b, %b, %off;
    add.u64 %o, %o, %off;

    ld.global.f32 %va, [%a];
    ld.global.f32 %vb, [%b];
    mul.f32 %res, %va, %vb;
    st.global.f32 [%o], %res;

done_mul:
    ret;
}

.visible .entry div_f32(
    .param .u64 a_ptr,
    .param .u64 b_ptr,
    .param .u64 out_ptr,
    .param .u32 n
)
{
    .reg .u32 %tid, %bid, %bdim, %idx, %n_val;
    .reg .u64 %a, %b, %o, %off;
    .reg .f32 %va, %vb, %res;
    .reg .pred %p;

    ld.param.u64 %a, [a_ptr];
    ld.param.u64 %b, [b_ptr];
    ld.param.u64 %o, [out_ptr];
    ld.param.u32 %n_val, [n];

    mov.u32 %tid, %tid.x;
    mov.u32 %bid, %ctaid.x;
    mov.u32 %bdim, %ntid.x;
    mad.lo.u32 %idx, %bid, %bdim, %tid;

    setp.ge.u32 %p, %idx, %n_val;
    @%p bra done_div;

    mul.wide.u32 %off, %idx, 4;
    add.u64 %a, %a, %off;
    add.u64 %b, %b, %off;
    add.u64 %o, %o, %off;

    ld.global.f32 %va, [%a];
    ld.global.f32 %vb, [%b];
    div.approx.f32 %res, %va, %vb;
    st.global.f32 [%o], %res;

done_div:
    ret;
}

// ==========================================================================
// Scalar kernels:  (input*, output*, scalar, n)
// ==========================================================================

.visible .entry add_scalar_f32(
    .param .u64 input,
    .param .u64 output,
    .param .f32 scalar,
    .param .u32 n
)
{
    .reg .u32 %tid, %bid, %bdim, %idx, %n_val;
    .reg .u64 %in_ptr, %out_ptr, %off;
    .reg .f32 %val, %s, %res;
    .reg .pred %p;

    ld.param.u64 %in_ptr, [input];
    ld.param.u64 %out_ptr, [output];
    ld.param.f32 %s, [scalar];
    ld.param.u32 %n_val, [n];

    mov.u32 %tid, %tid.x;
    mov.u32 %bid, %ctaid.x;
    mov.u32 %bdim, %ntid.x;
    mad.lo.u32 %idx, %bid, %bdim, %tid;

    setp.ge.u32 %p, %idx, %n_val;
    @%p bra done_adds;

    mul.wide.u32 %off, %idx, 4;
    add.u64 %in_ptr, %in_ptr, %off;
    add.u64 %out_ptr, %out_ptr, %off;

    ld.global.f32 %val, [%in_ptr];
    add.f32 %res, %val, %s;
    st.global.f32 [%out_ptr], %res;

done_adds:
    ret;
}

.visible .entry mul_scalar_f32(
    .param .u64 input,
    .param .u64 output,
    .param .f32 scalar,
    .param .u32 n
)
{
    .reg .u32 %tid, %bid, %bdim, %idx, %n_val;
    .reg .u64 %in_ptr, %out_ptr, %off;
    .reg .f32 %val, %s, %res;
    .reg .pred %p;

    ld.param.u64 %in_ptr, [input];
    ld.param.u64 %out_ptr, [output];
    ld.param.f32 %s, [scalar];
    ld.param.u32 %n_val, [n];

    mov.u32 %tid, %tid.x;
    mov.u32 %bid, %ctaid.x;
    mov.u32 %bdim, %ntid.x;
    mad.lo.u32 %idx, %bid, %bdim, %tid;

    setp.ge.u32 %p, %idx, %n_val;
    @%p bra done_muls;

    mul.wide.u32 %off, %idx, 4;
    add.u64 %in_ptr, %in_ptr, %off;
    add.u64 %out_ptr, %out_ptr, %off;

    ld.global.f32 %val, [%in_ptr];
    mul.f32 %res, %val, %s;
    st.global.f32 [%out_ptr], %res;

done_muls:
    ret;
}

// ==========================================================================
// Reduction: sum along innermost dim
// sum_reduce_f32(input*, output*, inner_size, outer_size)
//   Each thread computes the sum of one row of length `inner_size`.
// ==========================================================================

.visible .entry sum_reduce_f32(
    .param .u64 input,
    .param .u64 output,
    .param .u32 inner_size,
    .param .u32 outer_size
)
{
    .reg .u32 %tid, %bid, %bdim, %idx, %outer, %inner, %i;
    .reg .u64 %in_ptr, %out_ptr, %base_off, %elem_off;
    .reg .f32 %acc, %val;
    .reg .pred %p, %loop_p;

    ld.param.u64 %in_ptr, [input];
    ld.param.u64 %out_ptr, [output];
    ld.param.u32 %inner, [inner_size];
    ld.param.u32 %outer, [outer_size];

    mov.u32 %tid, %tid.x;
    mov.u32 %bid, %ctaid.x;
    mov.u32 %bdim, %ntid.x;
    mad.lo.u32 %idx, %bid, %bdim, %tid;

    setp.ge.u32 %p, %idx, %outer;
    @%p bra done_sum;

    // base offset for this row
    mul.wide.u32 %base_off, %idx, 4;
    // scale by inner_size to get actual input offset
    // Actually we need idx * inner_size * 4
    .reg .u32 %row_start;
    mul.lo.u32 %row_start, %idx, %inner;

    mov.f32 %acc, 0f00000000;
    mov.u32 %i, 0;

sum_loop:
    setp.ge.u32 %loop_p, %i, %inner;
    @%loop_p bra sum_done;

    .reg .u32 %elem_idx;
    add.u32 %elem_idx, %row_start, %i;
    mul.wide.u32 %elem_off, %elem_idx, 4;
    .reg .u64 %load_addr;
    add.u64 %load_addr, %in_ptr, %elem_off;
    ld.global.f32 %val, [%load_addr];
    add.f32 %acc, %acc, %val;

    add.u32 %i, %i, 1;
    bra sum_loop;

sum_done:
    mul.wide.u32 %base_off, %idx, 4;
    add.u64 %out_ptr, %out_ptr, %base_off;
    st.global.f32 [%out_ptr], %acc;

done_sum:
    ret;
}

// ==========================================================================
// Generic transpose kernel
// transpose_f32(input*, output*, ndim, src_dims*, src_strides*, perm*)
// Each thread handles one element.
// ==========================================================================

.visible .entry transpose_f32(
    .param .u64 input,
    .param .u64 output,
    .param .u32 total_elems,
    .param .u32 ndim,
    .param .u64 dst_dims,
    .param .u64 src_strides_perm
)
{
    .reg .u32 %tid, %bid, %bdim, %idx, %n_val, %nd;
    .reg .u64 %in_ptr, %out_ptr, %dd_ptr, %ss_ptr;
    .reg .f32 %val;
    .reg .pred %p;

    ld.param.u64 %in_ptr, [input];
    ld.param.u64 %out_ptr, [output];
    ld.param.u32 %n_val, [total_elems];
    ld.param.u32 %nd, [ndim];
    ld.param.u64 %dd_ptr, [dst_dims];
    ld.param.u64 %ss_ptr, [src_strides_perm];

    mov.u32 %tid, %tid.x;
    mov.u32 %bid, %ctaid.x;
    mov.u32 %bdim, %ntid.x;
    mad.lo.u32 %idx, %bid, %bdim, %tid;

    setp.ge.u32 %p, %idx, %n_val;
    @%p bra done_tr;

    .reg .u32 %remaining, %d, %coord, %dim_val, %stride_val, %src_offset;
    .reg .u64 %addr;
    .reg .pred %loop_p;

    mov.u32 %remaining, %idx;
    mov.u32 %src_offset, 0;

    mov.u32 %d, 0;

transpose_loop:
    setp.ge.u32 %loop_p, %d, %nd;
    @%loop_p bra transpose_done;

    // Load dst_dims[d]
    mul.wide.u32 %addr, %d, 4;
    add.u64 %addr, %dd_ptr, %addr;
    ld.global.u32 %dim_val, [%addr];

    // Load src_strides_perm[d]
    mul.wide.u32 %addr, %d, 4;
    add.u64 %addr, %ss_ptr, %addr;
    ld.global.u32 %stride_val, [%addr];

    // coord = remaining / dst_stride[d]
    div.u32 %coord, %remaining, %dim_val;
    // remaining = remaining % dst_stride[d]
    .reg .u32 %tmp;
    mul.lo.u32 %tmp, %coord, %dim_val;
    sub.u32 %remaining, %remaining, %tmp;

    // src_offset += coord * src_stride_perm[d]
    mul.lo.u32 %tmp, %coord, %stride_val;
    add.u32 %src_offset, %src_offset, %tmp;

    add.u32 %d, %d, 1;
    bra transpose_loop;

transpose_done:
    // Load from src
    mul.wide.u32 %addr, %src_offset, 4;
    add.u64 %addr, %in_ptr, %addr;
    ld.global.f32 %val, [%addr];

    // Store to dst
    .reg .u64 %out_off;
    mul.wide.u32 %out_off, %idx, 4;
    add.u64 %out_ptr, %out_ptr, %out_off;
    st.global.f32 [%out_ptr], %val;

done_tr:
    ret;
}

// ==========================================================================
// Layer norm kernel
// layer_norm_f32(input*, weight*, bias*, output*, n_rows, norm_size, eps)
//   Each thread processes one row of `norm_size` elements.
// ==========================================================================

.visible .entry layer_norm_f32(
    .param .u64 input,
    .param .u64 weight,
    .param .u64 bias,
    .param .u64 output,
    .param .u32 n_rows,
    .param .u32 norm_size,
    .param .f32 eps
)
{
    .reg .u32 %tid, %bid, %bdim, %row_idx, %nrows, %nsize, %i;
    .reg .u64 %in_ptr, %w_ptr, %b_ptr, %out_ptr;
    .reg .f32 %eps_val, %mean, %var, %val, %diff, %inv_n, %inv_std;
    .reg .f32 %w_val, %b_val, %normed, %res;
    .reg .pred %p, %lp;

    ld.param.u64 %in_ptr, [input];
    ld.param.u64 %w_ptr, [weight];
    ld.param.u64 %b_ptr, [bias];
    ld.param.u64 %out_ptr, [output];
    ld.param.u32 %nrows, [n_rows];
    ld.param.u32 %nsize, [norm_size];
    ld.param.f32 %eps_val, [eps];

    mov.u32 %tid, %tid.x;
    mov.u32 %bid, %ctaid.x;
    mov.u32 %bdim, %ntid.x;
    mad.lo.u32 %row_idx, %bid, %bdim, %tid;

    setp.ge.u32 %p, %row_idx, %nrows;
    @%p bra done_ln;

    // Base offset for this row
    .reg .u32 %row_start;
    .reg .u64 %addr, %off;
    mul.lo.u32 %row_start, %row_idx, %nsize;

    // Pass 1: compute mean
    mov.f32 %mean, 0f00000000;
    mov.u32 %i, 0;
ln_mean_loop:
    setp.ge.u32 %lp, %i, %nsize;
    @%lp bra ln_mean_done;
    .reg .u32 %ei;
    add.u32 %ei, %row_start, %i;
    mul.wide.u32 %off, %ei, 4;
    add.u64 %addr, %in_ptr, %off;
    ld.global.f32 %val, [%addr];
    add.f32 %mean, %mean, %val;
    add.u32 %i, %i, 1;
    bra ln_mean_loop;
ln_mean_done:
    // mean /= norm_size
    .reg .f32 %fn;
    cvt.rn.f32.u32 %fn, %nsize;
    div.approx.f32 %mean, %mean, %fn;

    // Pass 2: compute variance
    mov.f32 %var, 0f00000000;
    mov.u32 %i, 0;
ln_var_loop:
    setp.ge.u32 %lp, %i, %nsize;
    @%lp bra ln_var_done;
    add.u32 %ei, %row_start, %i;
    mul.wide.u32 %off, %ei, 4;
    add.u64 %addr, %in_ptr, %off;
    ld.global.f32 %val, [%addr];
    sub.f32 %diff, %val, %mean;
    mul.f32 %diff, %diff, %diff;
    add.f32 %var, %var, %diff;
    add.u32 %i, %i, 1;
    bra ln_var_loop;
ln_var_done:
    div.approx.f32 %var, %var, %fn;
    // inv_std = 1 / sqrt(var + eps)
    add.f32 %var, %var, %eps_val;
    sqrt.approx.f32 %inv_std, %var;
    .reg .f32 %one;
    mov.f32 %one, 0f3F800000;
    div.approx.f32 %inv_std, %one, %inv_std;

    // Pass 3: normalize, scale, shift
    mov.u32 %i, 0;
ln_norm_loop:
    setp.ge.u32 %lp, %i, %nsize;
    @%lp bra ln_norm_done;
    add.u32 %ei, %row_start, %i;
    mul.wide.u32 %off, %ei, 4;
    add.u64 %addr, %in_ptr, %off;
    ld.global.f32 %val, [%addr];
    sub.f32 %normed, %val, %mean;
    mul.f32 %normed, %normed, %inv_std;
    // weight[i] and bias[i]
    mul.wide.u32 %off, %i, 4;
    .reg .u64 %waddr, %baddr;
    add.u64 %waddr, %w_ptr, %off;
    add.u64 %baddr, %b_ptr, %off;
    ld.global.f32 %w_val, [%waddr];
    ld.global.f32 %b_val, [%baddr];
    mul.f32 %res, %normed, %w_val;
    add.f32 %res, %res, %b_val;
    // store
    add.u32 %ei, %row_start, %i;
    mul.wide.u32 %off, %ei, 4;
    add.u64 %addr, %out_ptr, %off;
    st.global.f32 [%addr], %res;
    add.u32 %i, %i, 1;
    bra ln_norm_loop;
ln_norm_done:

done_ln:
    ret;
}

// ==========================================================================
// Group norm kernel
// group_norm_f32(input*, weight*, bias*, output*,
//                batch, channels, spatial, num_groups, eps)
//   Each thread handles one (batch, group) pair.
//   channels_per_group = channels / num_groups
//   group_size = channels_per_group * spatial
// ==========================================================================

.visible .entry group_norm_f32(
    .param .u64 input,
    .param .u64 weight,
    .param .u64 bias,
    .param .u64 output,
    .param .u32 batch,
    .param .u32 channels,
    .param .u32 spatial,
    .param .u32 num_groups,
    .param .f32 eps
)
{
    .reg .u32 %tid, %bid, %bdim, %idx, %total;
    .reg .u32 %b_idx, %g_idx, %cpg, %gs, %c_start, %i;
    .reg .u32 %batch_val, %ch_val, %sp_val, %ng_val;
    .reg .u64 %in_ptr, %w_ptr, %b_ptr, %out_ptr;
    .reg .f32 %eps_val, %mean, %var, %val, %diff, %inv_std;
    .reg .f32 %w_val, %b_val, %normed, %res;
    .reg .pred %p, %lp;

    ld.param.u64 %in_ptr, [input];
    ld.param.u64 %w_ptr, [weight];
    ld.param.u64 %b_ptr, [bias];
    ld.param.u64 %out_ptr, [output];
    ld.param.u32 %batch_val, [batch];
    ld.param.u32 %ch_val, [channels];
    ld.param.u32 %sp_val, [spatial];
    ld.param.u32 %ng_val, [num_groups];
    ld.param.f32 %eps_val, [eps];

    mov.u32 %tid, %tid.x;
    mov.u32 %bid, %ctaid.x;
    mov.u32 %bdim, %ntid.x;
    mad.lo.u32 %idx, %bid, %bdim, %tid;

    // total threads = batch * num_groups
    mul.lo.u32 %total, %batch_val, %ng_val;
    setp.ge.u32 %p, %idx, %total;
    @%p bra done_gn;

    // b_idx = idx / num_groups, g_idx = idx % num_groups
    div.u32 %b_idx, %idx, %ng_val;
    .reg .u32 %tmp;
    mul.lo.u32 %tmp, %b_idx, %ng_val;
    sub.u32 %g_idx, %idx, %tmp;

    // channels_per_group
    div.u32 %cpg, %ch_val, %ng_val;
    // group_size = cpg * spatial
    mul.lo.u32 %gs, %cpg, %sp_val;
    // c_start = g_idx * cpg
    mul.lo.u32 %c_start, %g_idx, %cpg;

    // Base offset in NCHW: b_idx * C * H * W + c_start * spatial
    .reg .u32 %batch_stride, %base;
    mul.lo.u32 %batch_stride, %ch_val, %sp_val;
    mul.lo.u32 %base, %b_idx, %batch_stride;
    .reg .u32 %group_off;
    mul.lo.u32 %group_off, %c_start, %sp_val;
    add.u32 %base, %base, %group_off;

    // Pass 1: compute mean over group_size elements
    mov.f32 %mean, 0f00000000;
    mov.u32 %i, 0;
gn_mean_loop:
    setp.ge.u32 %lp, %i, %gs;
    @%lp bra gn_mean_done;
    .reg .u32 %ei;
    add.u32 %ei, %base, %i;
    .reg .u64 %off, %addr;
    mul.wide.u32 %off, %ei, 4;
    add.u64 %addr, %in_ptr, %off;
    ld.global.f32 %val, [%addr];
    add.f32 %mean, %mean, %val;
    add.u32 %i, %i, 1;
    bra gn_mean_loop;
gn_mean_done:
    .reg .f32 %fgs;
    cvt.rn.f32.u32 %fgs, %gs;
    div.approx.f32 %mean, %mean, %fgs;

    // Pass 2: variance
    mov.f32 %var, 0f00000000;
    mov.u32 %i, 0;
gn_var_loop:
    setp.ge.u32 %lp, %i, %gs;
    @%lp bra gn_var_done;
    add.u32 %ei, %base, %i;
    mul.wide.u32 %off, %ei, 4;
    add.u64 %addr, %in_ptr, %off;
    ld.global.f32 %val, [%addr];
    sub.f32 %diff, %val, %mean;
    mul.f32 %diff, %diff, %diff;
    add.f32 %var, %var, %diff;
    add.u32 %i, %i, 1;
    bra gn_var_loop;
gn_var_done:
    div.approx.f32 %var, %var, %fgs;
    add.f32 %var, %var, %eps_val;
    sqrt.approx.f32 %inv_std, %var;
    .reg .f32 %one;
    mov.f32 %one, 0f3F800000;
    div.approx.f32 %inv_std, %one, %inv_std;

    // Pass 3: normalize with per-channel weight/bias
    mov.u32 %i, 0;
gn_norm_loop:
    setp.ge.u32 %lp, %i, %gs;
    @%lp bra gn_norm_done;
    add.u32 %ei, %base, %i;
    mul.wide.u32 %off, %ei, 4;
    add.u64 %addr, %in_ptr, %off;
    ld.global.f32 %val, [%addr];
    sub.f32 %normed, %val, %mean;
    mul.f32 %normed, %normed, %inv_std;
    // channel index = c_start + i / spatial
    .reg .u32 %ch_idx;
    div.u32 %ch_idx, %i, %sp_val;
    add.u32 %ch_idx, %ch_idx, %c_start;
    .reg .u64 %woff;
    mul.wide.u32 %woff, %ch_idx, 4;
    .reg .u64 %waddr, %baddr;
    add.u64 %waddr, %w_ptr, %woff;
    add.u64 %baddr, %b_ptr, %woff;
    ld.global.f32 %w_val, [%waddr];
    ld.global.f32 %b_val, [%baddr];
    mul.f32 %res, %normed, %w_val;
    add.f32 %res, %res, %b_val;
    // store
    add.u64 %addr, %out_ptr, %off;
    st.global.f32 [%addr], %res;
    add.u32 %i, %i, 1;
    bra gn_norm_loop;
gn_norm_done:

done_gn:
    ret;
}
"#;

/// Name used when loading the module via `CudaContext::load_module`.
pub const MODULE_NAME: &str = "bocchi_elementwise";

// ---------------------------------------------------------------------------
// Half-precision (f16/bf16) kernel generator
// ---------------------------------------------------------------------------

/// Dtype-specific information for PTX code generation.
struct DtypeInfo {
    /// Kernel name suffix: "f16" or "bf16"
    suffix: &'static str,
    /// Bytes per element (always 2 for f16/bf16)
    elem_bytes: u32,
    /// Extra register declarations needed for load/store conversion
    extra_regs: &'static str,
    /// PTX code to load from [%ptr] into %val (f32), given %ptr already points
    /// to the element address. Uses %h_load, %u_cvt as scratch.
    load_val: &'static str,
    /// PTX code to store from %res (f32) to [%ptr]. Uses %h_store, %u_cvt as scratch.
    store_res: &'static str,
    /// PTX code to load from [%ptr] into %x (f32) -- for unary kernels that
    /// use %x instead of %val.
    load_x: &'static str,
}

const F16_INFO: DtypeInfo = DtypeInfo {
    suffix: "f16",
    elem_bytes: 2,
    extra_regs: "    .reg .b16 %h_load, %h_store;\n",
    load_val: "\
    ld.global.b16 %h_load, [%in_ptr];
    cvt.f32.f16 %val, %h_load;\n",
    store_res: "\
    cvt.rn.f16.f32 %h_store, %res;
    st.global.b16 [%out_ptr], %h_store;\n",
    load_x: "\
    ld.global.b16 %h_load, [%in_ptr];
    cvt.f32.f16 %x, %h_load;\n",
};

const BF16_INFO: DtypeInfo = DtypeInfo {
    suffix: "bf16",
    elem_bytes: 2,
    extra_regs: "\
    .reg .b16 %h_load, %h_store;
    .reg .u32 %u_cvt;\n",
    load_val: "\
    ld.global.b16 %h_load, [%in_ptr];
    cvt.u32.u16 %u_cvt, %h_load;
    shl.b32 %u_cvt, %u_cvt, 16;
    mov.b32 %val, %u_cvt;\n",
    store_res: "\
    mov.b32 %u_cvt, %res;
    add.u32 %u_cvt, %u_cvt, 0x00007FFF;
    shr.b32 %u_cvt, %u_cvt, 16;
    cvt.u16.u32 %h_store, %u_cvt;
    st.global.b16 [%out_ptr], %h_store;\n",
    load_x: "\
    ld.global.b16 %h_load, [%in_ptr];
    cvt.u32.u16 %u_cvt, %h_load;
    shl.b32 %u_cvt, %u_cvt, 16;
    mov.b32 %x, %u_cvt;\n",
};

/// Generate a simple unary kernel: load one element, apply `compute_body`, store.
/// `compute_body` should operate on %val (input f32) and produce %res (output f32).
fn gen_unary(info: &DtypeInfo, op_name: &str, compute_body: &str) -> String {
    format!(
        r#"
.visible .entry {name}_{suffix}(
    .param .u64 input,
    .param .u64 output,
    .param .u32 n
)
{{
    .reg .u32 %tid, %bid, %bdim, %idx, %n_val;
    .reg .u64 %in_ptr, %out_ptr, %off;
    .reg .f32 %val, %res;
    .reg .pred %p;
{extra_regs}
    ld.param.u64 %in_ptr, [input];
    ld.param.u64 %out_ptr, [output];
    ld.param.u32 %n_val, [n];

    mov.u32 %tid, %tid.x;
    mov.u32 %bid, %ctaid.x;
    mov.u32 %bdim, %ntid.x;
    mad.lo.u32 %idx, %bid, %bdim, %tid;

    setp.ge.u32 %p, %idx, %n_val;
    @%p bra done_{name}_{suffix};

    mul.wide.u32 %off, %idx, {elem_bytes};
    add.u64 %in_ptr, %in_ptr, %off;
    add.u64 %out_ptr, %out_ptr, %off;

{load_val}
{compute_body}
{store_res}
done_{name}_{suffix}:
    ret;
}}
"#,
        name = op_name,
        suffix = info.suffix,
        elem_bytes = info.elem_bytes,
        extra_regs = info.extra_regs,
        load_val = info.load_val,
        compute_body = compute_body,
        store_res = info.store_res,
    )
}

/// Generate a unary kernel where the input register is %x (for gelu, silu, sigmoid).
/// `extra_regs_body` declares any extra registers the compute body needs.
/// `compute_body` reads from %x and writes to %res.
fn gen_unary_x(
    info: &DtypeInfo,
    op_name: &str,
    extra_regs_body: &str,
    compute_body: &str,
) -> String {
    format!(
        r#"
.visible .entry {name}_{suffix}(
    .param .u64 input,
    .param .u64 output,
    .param .u32 n
)
{{
    .reg .u32 %tid, %bid, %bdim, %idx, %n_val;
    .reg .u64 %in_ptr, %out_ptr, %off;
    .reg .f32 %x, %res;
    .reg .pred %p;
{extra_regs}{extra_regs_body}
    ld.param.u64 %in_ptr, [input];
    ld.param.u64 %out_ptr, [output];
    ld.param.u32 %n_val, [n];

    mov.u32 %tid, %tid.x;
    mov.u32 %bid, %ctaid.x;
    mov.u32 %bdim, %ntid.x;
    mad.lo.u32 %idx, %bid, %bdim, %tid;

    setp.ge.u32 %p, %idx, %n_val;
    @%p bra done_{name}_{suffix};

    mul.wide.u32 %off, %idx, {elem_bytes};
    add.u64 %in_ptr, %in_ptr, %off;
    add.u64 %out_ptr, %out_ptr, %off;

{load_x}
{compute_body}
{store_res}
done_{name}_{suffix}:
    ret;
}}
"#,
        name = op_name,
        suffix = info.suffix,
        elem_bytes = info.elem_bytes,
        extra_regs = info.extra_regs,
        extra_regs_body = extra_regs_body,
        load_x = info.load_x,
        compute_body = compute_body,
        store_res = info.store_res,
    )
}

/// Generate a binary kernel: load two elements, apply `op_instr`, store result.
fn gen_binary(info: &DtypeInfo, op_name: &str, op_instr: &str) -> String {
    // For binary kernels we need separate load helpers for a and b inputs.
    // We reuse the same pattern but with different pointer names.
    let load_a = match info.suffix {
        "f16" => "    ld.global.b16 %h_load, [%a];\n    cvt.f32.f16 %va, %h_load;\n",
        "bf16" => "\
    ld.global.b16 %h_load, [%a];
    cvt.u32.u16 %u_cvt, %h_load;
    shl.b32 %u_cvt, %u_cvt, 16;
    mov.b32 %va, %u_cvt;\n",
        _ => unreachable!(),
    };
    let load_b = match info.suffix {
        "f16" => "    ld.global.b16 %h_load, [%b];\n    cvt.f32.f16 %vb, %h_load;\n",
        "bf16" => "\
    ld.global.b16 %h_load, [%b];
    cvt.u32.u16 %u_cvt, %h_load;
    shl.b32 %u_cvt, %u_cvt, 16;
    mov.b32 %vb, %u_cvt;\n",
        _ => unreachable!(),
    };
    let store = match info.suffix {
        "f16" => "    cvt.rn.f16.f32 %h_store, %res;\n    st.global.b16 [%o], %h_store;\n",
        "bf16" => "\
    mov.b32 %u_cvt, %res;
    add.u32 %u_cvt, %u_cvt, 0x00007FFF;
    shr.b32 %u_cvt, %u_cvt, 16;
    cvt.u16.u32 %h_store, %u_cvt;
    st.global.b16 [%o], %h_store;\n",
        _ => unreachable!(),
    };

    format!(
        r#"
.visible .entry {name}_{suffix}(
    .param .u64 a_ptr,
    .param .u64 b_ptr,
    .param .u64 out_ptr,
    .param .u32 n
)
{{
    .reg .u32 %tid, %bid, %bdim, %idx, %n_val;
    .reg .u64 %a, %b, %o, %off;
    .reg .f32 %va, %vb, %res;
    .reg .pred %p;
{extra_regs}
    ld.param.u64 %a, [a_ptr];
    ld.param.u64 %b, [b_ptr];
    ld.param.u64 %o, [out_ptr];
    ld.param.u32 %n_val, [n];

    mov.u32 %tid, %tid.x;
    mov.u32 %bid, %ctaid.x;
    mov.u32 %bdim, %ntid.x;
    mad.lo.u32 %idx, %bid, %bdim, %tid;

    setp.ge.u32 %p, %idx, %n_val;
    @%p bra done_{name}_{suffix};

    mul.wide.u32 %off, %idx, {elem_bytes};
    add.u64 %a, %a, %off;
    add.u64 %b, %b, %off;
    add.u64 %o, %o, %off;

{load_a}
{load_b}
    {op_instr}
{store}
done_{name}_{suffix}:
    ret;
}}
"#,
        name = op_name,
        suffix = info.suffix,
        elem_bytes = info.elem_bytes,
        extra_regs = info.extra_regs,
        load_a = load_a,
        load_b = load_b,
        op_instr = op_instr,
        store = store,
    )
}

/// Generate a scalar kernel: load element, apply scalar op, store.
fn gen_scalar(info: &DtypeInfo, op_name: &str, op_instr: &str) -> String {
    format!(
        r#"
.visible .entry {name}_{suffix}(
    .param .u64 input,
    .param .u64 output,
    .param .f32 scalar,
    .param .u32 n
)
{{
    .reg .u32 %tid, %bid, %bdim, %idx, %n_val;
    .reg .u64 %in_ptr, %out_ptr, %off;
    .reg .f32 %val, %s, %res;
    .reg .pred %p;
{extra_regs}
    ld.param.u64 %in_ptr, [input];
    ld.param.u64 %out_ptr, [output];
    ld.param.f32 %s, [scalar];
    ld.param.u32 %n_val, [n];

    mov.u32 %tid, %tid.x;
    mov.u32 %bid, %ctaid.x;
    mov.u32 %bdim, %ntid.x;
    mad.lo.u32 %idx, %bid, %bdim, %tid;

    setp.ge.u32 %p, %idx, %n_val;
    @%p bra done_{name}_{suffix};

    mul.wide.u32 %off, %idx, {elem_bytes};
    add.u64 %in_ptr, %in_ptr, %off;
    add.u64 %out_ptr, %out_ptr, %off;

{load_val}
    {op_instr}
{store_res}
done_{name}_{suffix}:
    ret;
}}
"#,
        name = op_name,
        suffix = info.suffix,
        elem_bytes = info.elem_bytes,
        extra_regs = info.extra_regs,
        load_val = info.load_val,
        op_instr = op_instr,
        store_res = info.store_res,
    )
}

/// Generate sum_reduce kernel for f16/bf16.
/// Loads in native dtype, accumulates in f32, stores result in native dtype.
fn gen_sum_reduce(info: &DtypeInfo) -> String {
    let load_elem = match info.suffix {
        "f16" => "\
    ld.global.b16 %h_load, [%load_addr];
    cvt.f32.f16 %val, %h_load;\n",
        "bf16" => "\
    ld.global.b16 %h_load, [%load_addr];
    cvt.u32.u16 %u_cvt, %h_load;
    shl.b32 %u_cvt, %u_cvt, 16;
    mov.b32 %val, %u_cvt;\n",
        _ => unreachable!(),
    };
    let store_acc = match info.suffix {
        "f16" => "\
    cvt.rn.f16.f32 %h_store, %acc;
    st.global.b16 [%out_ptr], %h_store;\n",
        "bf16" => "\
    mov.b32 %u_cvt, %acc;
    add.u32 %u_cvt, %u_cvt, 0x00007FFF;
    shr.b32 %u_cvt, %u_cvt, 16;
    cvt.u16.u32 %h_store, %u_cvt;
    st.global.b16 [%out_ptr], %h_store;\n",
        _ => unreachable!(),
    };

    format!(
        r#"
.visible .entry sum_reduce_{suffix}(
    .param .u64 input,
    .param .u64 output,
    .param .u32 inner_size,
    .param .u32 outer_size
)
{{
    .reg .u32 %tid, %bid, %bdim, %idx, %outer, %inner, %i;
    .reg .u64 %in_ptr, %out_ptr, %base_off, %elem_off;
    .reg .f32 %acc, %val;
    .reg .pred %p, %loop_p;
{extra_regs}
    ld.param.u64 %in_ptr, [input];
    ld.param.u64 %out_ptr, [output];
    ld.param.u32 %inner, [inner_size];
    ld.param.u32 %outer, [outer_size];

    mov.u32 %tid, %tid.x;
    mov.u32 %bid, %ctaid.x;
    mov.u32 %bdim, %ntid.x;
    mad.lo.u32 %idx, %bid, %bdim, %tid;

    setp.ge.u32 %p, %idx, %outer;
    @%p bra done_sum_{suffix};

    .reg .u32 %row_start;
    mul.lo.u32 %row_start, %idx, %inner;

    mov.f32 %acc, 0f00000000;
    mov.u32 %i, 0;

sum_loop_{suffix}:
    setp.ge.u32 %loop_p, %i, %inner;
    @%loop_p bra sum_done_{suffix};

    .reg .u32 %elem_idx;
    add.u32 %elem_idx, %row_start, %i;
    mul.wide.u32 %elem_off, %elem_idx, {elem_bytes};
    .reg .u64 %load_addr;
    add.u64 %load_addr, %in_ptr, %elem_off;
{load_elem}
    add.f32 %acc, %acc, %val;

    add.u32 %i, %i, 1;
    bra sum_loop_{suffix};

sum_done_{suffix}:
    mul.wide.u32 %base_off, %idx, {elem_bytes};
    add.u64 %out_ptr, %out_ptr, %base_off;
{store_acc}
done_sum_{suffix}:
    ret;
}}
"#,
        suffix = info.suffix,
        elem_bytes = info.elem_bytes,
        extra_regs = info.extra_regs,
        load_elem = load_elem,
        store_acc = store_acc,
    )
}

/// Generate transpose kernel for f16/bf16.
/// Uses b16 load/store with no conversion (just moves raw 16-bit data).
fn gen_transpose(info: &DtypeInfo) -> String {
    format!(
        r#"
.visible .entry transpose_{suffix}(
    .param .u64 input,
    .param .u64 output,
    .param .u32 total_elems,
    .param .u32 ndim,
    .param .u64 dst_dims,
    .param .u64 src_strides_perm
)
{{
    .reg .u32 %tid, %bid, %bdim, %idx, %n_val, %nd;
    .reg .u64 %in_ptr, %out_ptr, %dd_ptr, %ss_ptr;
    .reg .b16 %hval;
    .reg .pred %p;

    ld.param.u64 %in_ptr, [input];
    ld.param.u64 %out_ptr, [output];
    ld.param.u32 %n_val, [total_elems];
    ld.param.u32 %nd, [ndim];
    ld.param.u64 %dd_ptr, [dst_dims];
    ld.param.u64 %ss_ptr, [src_strides_perm];

    mov.u32 %tid, %tid.x;
    mov.u32 %bid, %ctaid.x;
    mov.u32 %bdim, %ntid.x;
    mad.lo.u32 %idx, %bid, %bdim, %tid;

    setp.ge.u32 %p, %idx, %n_val;
    @%p bra done_tr_{suffix};

    .reg .u32 %remaining, %d, %coord, %dim_val, %stride_val, %src_offset;
    .reg .u64 %addr;
    .reg .pred %loop_p;

    mov.u32 %remaining, %idx;
    mov.u32 %src_offset, 0;

    mov.u32 %d, 0;

transpose_loop_{suffix}:
    setp.ge.u32 %loop_p, %d, %nd;
    @%loop_p bra transpose_done_{suffix};

    mul.wide.u32 %addr, %d, 4;
    add.u64 %addr, %dd_ptr, %addr;
    ld.global.u32 %dim_val, [%addr];

    mul.wide.u32 %addr, %d, 4;
    add.u64 %addr, %ss_ptr, %addr;
    ld.global.u32 %stride_val, [%addr];

    div.u32 %coord, %remaining, %dim_val;
    .reg .u32 %tmp;
    mul.lo.u32 %tmp, %coord, %dim_val;
    sub.u32 %remaining, %remaining, %tmp;

    mul.lo.u32 %tmp, %coord, %stride_val;
    add.u32 %src_offset, %src_offset, %tmp;

    add.u32 %d, %d, 1;
    bra transpose_loop_{suffix};

transpose_done_{suffix}:
    // Load from src (b16 -- raw half/bf16)
    mul.wide.u32 %addr, %src_offset, {elem_bytes};
    add.u64 %addr, %in_ptr, %addr;
    ld.global.b16 %hval, [%addr];

    // Store to dst
    .reg .u64 %out_off;
    mul.wide.u32 %out_off, %idx, {elem_bytes};
    add.u64 %out_ptr, %out_ptr, %out_off;
    st.global.b16 [%out_ptr], %hval;

done_tr_{suffix}:
    ret;
}}
"#,
        suffix = info.suffix,
        elem_bytes = info.elem_bytes,
    )
}

/// Generate layer_norm kernel for f16/bf16.
/// Loads in native dtype, accumulates mean/var in f32, weight/bias in native dtype,
/// stores output in native dtype.
fn gen_layer_norm(info: &DtypeInfo) -> String {
    let load_input = match info.suffix {
        "f16" => "\
    ld.global.b16 %h_load, [%addr];
    cvt.f32.f16 %val, %h_load;\n",
        "bf16" => "\
    ld.global.b16 %h_load, [%addr];
    cvt.u32.u16 %u_cvt, %h_load;
    shl.b32 %u_cvt, %u_cvt, 16;
    mov.b32 %val, %u_cvt;\n",
        _ => unreachable!(),
    };
    let load_weight = match info.suffix {
        "f16" => "\
    ld.global.b16 %h_load, [%waddr];
    cvt.f32.f16 %w_val, %h_load;\n",
        "bf16" => "\
    ld.global.b16 %h_load, [%waddr];
    cvt.u32.u16 %u_cvt, %h_load;
    shl.b32 %u_cvt, %u_cvt, 16;
    mov.b32 %w_val, %u_cvt;\n",
        _ => unreachable!(),
    };
    let load_bias = match info.suffix {
        "f16" => "\
    ld.global.b16 %h_load, [%baddr];
    cvt.f32.f16 %b_val, %h_load;\n",
        "bf16" => "\
    ld.global.b16 %h_load, [%baddr];
    cvt.u32.u16 %u_cvt, %h_load;
    shl.b32 %u_cvt, %u_cvt, 16;
    mov.b32 %b_val, %u_cvt;\n",
        _ => unreachable!(),
    };
    let store_out = match info.suffix {
        "f16" => "\
    cvt.rn.f16.f32 %h_store, %res;
    st.global.b16 [%addr], %h_store;\n",
        "bf16" => "\
    mov.b32 %u_cvt, %res;
    add.u32 %u_cvt, %u_cvt, 0x00007FFF;
    shr.b32 %u_cvt, %u_cvt, 16;
    cvt.u16.u32 %h_store, %u_cvt;
    st.global.b16 [%addr], %h_store;\n",
        _ => unreachable!(),
    };

    format!(
        r#"
.visible .entry layer_norm_{suffix}(
    .param .u64 input,
    .param .u64 weight,
    .param .u64 bias,
    .param .u64 output,
    .param .u32 n_rows,
    .param .u32 norm_size,
    .param .f32 eps
)
{{
    .reg .u32 %tid, %bid, %bdim, %row_idx, %nrows, %nsize, %i;
    .reg .u64 %in_ptr, %w_ptr, %b_ptr, %out_ptr;
    .reg .f32 %eps_val, %mean, %var, %val, %diff, %inv_n, %inv_std;
    .reg .f32 %w_val, %b_val, %normed, %res;
    .reg .pred %p, %lp;
{extra_regs}
    ld.param.u64 %in_ptr, [input];
    ld.param.u64 %w_ptr, [weight];
    ld.param.u64 %b_ptr, [bias];
    ld.param.u64 %out_ptr, [output];
    ld.param.u32 %nrows, [n_rows];
    ld.param.u32 %nsize, [norm_size];
    ld.param.f32 %eps_val, [eps];

    mov.u32 %tid, %tid.x;
    mov.u32 %bid, %ctaid.x;
    mov.u32 %bdim, %ntid.x;
    mad.lo.u32 %row_idx, %bid, %bdim, %tid;

    setp.ge.u32 %p, %row_idx, %nrows;
    @%p bra done_ln_{suffix};

    .reg .u32 %row_start;
    .reg .u64 %addr, %off;
    mul.lo.u32 %row_start, %row_idx, %nsize;

    // Pass 1: compute mean
    mov.f32 %mean, 0f00000000;
    mov.u32 %i, 0;
ln_mean_loop_{suffix}:
    setp.ge.u32 %lp, %i, %nsize;
    @%lp bra ln_mean_done_{suffix};
    .reg .u32 %ei;
    add.u32 %ei, %row_start, %i;
    mul.wide.u32 %off, %ei, {elem_bytes};
    add.u64 %addr, %in_ptr, %off;
{load_input}
    add.f32 %mean, %mean, %val;
    add.u32 %i, %i, 1;
    bra ln_mean_loop_{suffix};
ln_mean_done_{suffix}:
    .reg .f32 %fn;
    cvt.rn.f32.u32 %fn, %nsize;
    div.approx.f32 %mean, %mean, %fn;

    // Pass 2: compute variance
    mov.f32 %var, 0f00000000;
    mov.u32 %i, 0;
ln_var_loop_{suffix}:
    setp.ge.u32 %lp, %i, %nsize;
    @%lp bra ln_var_done_{suffix};
    add.u32 %ei, %row_start, %i;
    mul.wide.u32 %off, %ei, {elem_bytes};
    add.u64 %addr, %in_ptr, %off;
{load_input}
    sub.f32 %diff, %val, %mean;
    mul.f32 %diff, %diff, %diff;
    add.f32 %var, %var, %diff;
    add.u32 %i, %i, 1;
    bra ln_var_loop_{suffix};
ln_var_done_{suffix}:
    div.approx.f32 %var, %var, %fn;
    add.f32 %var, %var, %eps_val;
    sqrt.approx.f32 %inv_std, %var;
    .reg .f32 %one;
    mov.f32 %one, 0f3F800000;
    div.approx.f32 %inv_std, %one, %inv_std;

    // Pass 3: normalize, scale, shift
    mov.u32 %i, 0;
ln_norm_loop_{suffix}:
    setp.ge.u32 %lp, %i, %nsize;
    @%lp bra ln_norm_done_{suffix};
    add.u32 %ei, %row_start, %i;
    mul.wide.u32 %off, %ei, {elem_bytes};
    add.u64 %addr, %in_ptr, %off;
{load_input}
    sub.f32 %normed, %val, %mean;
    mul.f32 %normed, %normed, %inv_std;
    // weight[i] and bias[i]
    mul.wide.u32 %off, %i, {elem_bytes};
    .reg .u64 %waddr, %baddr;
    add.u64 %waddr, %w_ptr, %off;
    add.u64 %baddr, %b_ptr, %off;
{load_weight}
{load_bias}
    mul.f32 %res, %normed, %w_val;
    add.f32 %res, %res, %b_val;
    // store
    add.u32 %ei, %row_start, %i;
    mul.wide.u32 %off, %ei, {elem_bytes};
    add.u64 %addr, %out_ptr, %off;
{store_out}
    add.u32 %i, %i, 1;
    bra ln_norm_loop_{suffix};
ln_norm_done_{suffix}:

done_ln_{suffix}:
    ret;
}}
"#,
        suffix = info.suffix,
        elem_bytes = info.elem_bytes,
        extra_regs = info.extra_regs,
        load_input = load_input,
        load_weight = load_weight,
        load_bias = load_bias,
        store_out = store_out,
    )
}

/// Generate group_norm kernel for f16/bf16.
fn gen_group_norm(info: &DtypeInfo) -> String {
    let load_input = match info.suffix {
        "f16" => "\
    ld.global.b16 %h_load, [%addr];
    cvt.f32.f16 %val, %h_load;\n",
        "bf16" => "\
    ld.global.b16 %h_load, [%addr];
    cvt.u32.u16 %u_cvt, %h_load;
    shl.b32 %u_cvt, %u_cvt, 16;
    mov.b32 %val, %u_cvt;\n",
        _ => unreachable!(),
    };
    let load_weight = match info.suffix {
        "f16" => "\
    ld.global.b16 %h_load, [%waddr];
    cvt.f32.f16 %w_val, %h_load;\n",
        "bf16" => "\
    ld.global.b16 %h_load, [%waddr];
    cvt.u32.u16 %u_cvt, %h_load;
    shl.b32 %u_cvt, %u_cvt, 16;
    mov.b32 %w_val, %u_cvt;\n",
        _ => unreachable!(),
    };
    let load_bias = match info.suffix {
        "f16" => "\
    ld.global.b16 %h_load, [%baddr];
    cvt.f32.f16 %b_val, %h_load;\n",
        "bf16" => "\
    ld.global.b16 %h_load, [%baddr];
    cvt.u32.u16 %u_cvt, %h_load;
    shl.b32 %u_cvt, %u_cvt, 16;
    mov.b32 %b_val, %u_cvt;\n",
        _ => unreachable!(),
    };
    let store_out = match info.suffix {
        "f16" => "\
    cvt.rn.f16.f32 %h_store, %res;
    st.global.b16 [%addr], %h_store;\n",
        "bf16" => "\
    mov.b32 %u_cvt, %res;
    add.u32 %u_cvt, %u_cvt, 0x00007FFF;
    shr.b32 %u_cvt, %u_cvt, 16;
    cvt.u16.u32 %h_store, %u_cvt;
    st.global.b16 [%addr], %h_store;\n",
        _ => unreachable!(),
    };

    format!(
        r#"
.visible .entry group_norm_{suffix}(
    .param .u64 input,
    .param .u64 weight,
    .param .u64 bias,
    .param .u64 output,
    .param .u32 batch,
    .param .u32 channels,
    .param .u32 spatial,
    .param .u32 num_groups,
    .param .f32 eps
)
{{
    .reg .u32 %tid, %bid, %bdim, %idx, %total;
    .reg .u32 %b_idx, %g_idx, %cpg, %gs, %c_start, %i;
    .reg .u32 %batch_val, %ch_val, %sp_val, %ng_val;
    .reg .u64 %in_ptr, %w_ptr, %b_ptr, %out_ptr;
    .reg .f32 %eps_val, %mean, %var, %val, %diff, %inv_std;
    .reg .f32 %w_val, %b_val, %normed, %res;
    .reg .pred %p, %lp;
{extra_regs}
    ld.param.u64 %in_ptr, [input];
    ld.param.u64 %w_ptr, [weight];
    ld.param.u64 %b_ptr, [bias];
    ld.param.u64 %out_ptr, [output];
    ld.param.u32 %batch_val, [batch];
    ld.param.u32 %ch_val, [channels];
    ld.param.u32 %sp_val, [spatial];
    ld.param.u32 %ng_val, [num_groups];
    ld.param.f32 %eps_val, [eps];

    mov.u32 %tid, %tid.x;
    mov.u32 %bid, %ctaid.x;
    mov.u32 %bdim, %ntid.x;
    mad.lo.u32 %idx, %bid, %bdim, %tid;

    mul.lo.u32 %total, %batch_val, %ng_val;
    setp.ge.u32 %p, %idx, %total;
    @%p bra done_gn_{suffix};

    div.u32 %b_idx, %idx, %ng_val;
    .reg .u32 %tmp;
    mul.lo.u32 %tmp, %b_idx, %ng_val;
    sub.u32 %g_idx, %idx, %tmp;

    div.u32 %cpg, %ch_val, %ng_val;
    mul.lo.u32 %gs, %cpg, %sp_val;
    mul.lo.u32 %c_start, %g_idx, %cpg;

    .reg .u32 %batch_stride, %base;
    mul.lo.u32 %batch_stride, %ch_val, %sp_val;
    mul.lo.u32 %base, %b_idx, %batch_stride;
    .reg .u32 %group_off;
    mul.lo.u32 %group_off, %c_start, %sp_val;
    add.u32 %base, %base, %group_off;

    // Pass 1: compute mean
    mov.f32 %mean, 0f00000000;
    mov.u32 %i, 0;
gn_mean_loop_{suffix}:
    setp.ge.u32 %lp, %i, %gs;
    @%lp bra gn_mean_done_{suffix};
    .reg .u32 %ei;
    add.u32 %ei, %base, %i;
    .reg .u64 %off, %addr;
    mul.wide.u32 %off, %ei, {elem_bytes};
    add.u64 %addr, %in_ptr, %off;
{load_input}
    add.f32 %mean, %mean, %val;
    add.u32 %i, %i, 1;
    bra gn_mean_loop_{suffix};
gn_mean_done_{suffix}:
    .reg .f32 %fgs;
    cvt.rn.f32.u32 %fgs, %gs;
    div.approx.f32 %mean, %mean, %fgs;

    // Pass 2: variance
    mov.f32 %var, 0f00000000;
    mov.u32 %i, 0;
gn_var_loop_{suffix}:
    setp.ge.u32 %lp, %i, %gs;
    @%lp bra gn_var_done_{suffix};
    add.u32 %ei, %base, %i;
    mul.wide.u32 %off, %ei, {elem_bytes};
    add.u64 %addr, %in_ptr, %off;
{load_input}
    sub.f32 %diff, %val, %mean;
    mul.f32 %diff, %diff, %diff;
    add.f32 %var, %var, %diff;
    add.u32 %i, %i, 1;
    bra gn_var_loop_{suffix};
gn_var_done_{suffix}:
    div.approx.f32 %var, %var, %fgs;
    add.f32 %var, %var, %eps_val;
    sqrt.approx.f32 %inv_std, %var;
    .reg .f32 %one;
    mov.f32 %one, 0f3F800000;
    div.approx.f32 %inv_std, %one, %inv_std;

    // Pass 3: normalize with per-channel weight/bias
    mov.u32 %i, 0;
gn_norm_loop_{suffix}:
    setp.ge.u32 %lp, %i, %gs;
    @%lp bra gn_norm_done_{suffix};
    add.u32 %ei, %base, %i;
    mul.wide.u32 %off, %ei, {elem_bytes};
    add.u64 %addr, %in_ptr, %off;
{load_input}
    sub.f32 %normed, %val, %mean;
    mul.f32 %normed, %normed, %inv_std;
    .reg .u32 %ch_idx;
    div.u32 %ch_idx, %i, %sp_val;
    add.u32 %ch_idx, %ch_idx, %c_start;
    .reg .u64 %woff;
    mul.wide.u32 %woff, %ch_idx, {elem_bytes};
    .reg .u64 %waddr, %baddr;
    add.u64 %waddr, %w_ptr, %woff;
    add.u64 %baddr, %b_ptr, %woff;
{load_weight}
{load_bias}
    mul.f32 %res, %normed, %w_val;
    add.f32 %res, %res, %b_val;
    add.u64 %addr, %out_ptr, %off;
{store_out}
    add.u32 %i, %i, 1;
    bra gn_norm_loop_{suffix};
gn_norm_done_{suffix}:

done_gn_{suffix}:
    ret;
}}
"#,
        suffix = info.suffix,
        elem_bytes = info.elem_bytes,
        extra_regs = info.extra_regs,
        load_input = load_input,
        load_weight = load_weight,
        load_bias = load_bias,
        store_out = store_out,
    )
}

/// Generate all f16/bf16 kernel variants for a single dtype.
fn generate_kernels_for_dtype(info: &DtypeInfo) -> String {
    let mut ptx = String::new();

    // --- Simple unary ops ---
    ptx.push_str(&gen_unary(info, "neg", "    neg.f32 %res, %val;\n"));
    ptx.push_str(&gen_unary(info, "abs", "    abs.f32 %res, %val;\n"));
    ptx.push_str(&gen_unary(info, "sqrt", "    sqrt.approx.f32 %res, %val;\n"));

    // --- Complex unary ops (use %x register) ---

    // GELU
    let gelu_extra_regs = "\
    .reg .f32 %x3, %inner, %t, %ep, %en, %tanh_val, %cdf;
    .reg .f32 %sqrt2pi, %coeff, %half, %one, %two, %log2e;\n";
    let gelu_body = "\
    mov.f32 %sqrt2pi, 0f3fCC422A;
    mov.f32 %coeff, 0f3D372713;
    mov.f32 %half, 0f3F000000;
    mov.f32 %one, 0f3F800000;
    mov.f32 %two, 0f40000000;
    mov.f32 %log2e, 0f3FB8AA3B;
    mul.f32 %x3, %x, %x;
    mul.f32 %x3, %x3, %x;
    mul.f32 %inner, %coeff, %x3;
    add.f32 %inner, %inner, %x;
    mul.f32 %inner, %sqrt2pi, %inner;
    mul.f32 %t, %two, %inner;
    mul.f32 %t, %t, %log2e;
    ex2.approx.f32 %ep, %t;
    add.f32 %en, %ep, %one;
    sub.f32 %tanh_val, %ep, %one;
    div.approx.f32 %tanh_val, %tanh_val, %en;
    add.f32 %cdf, %one, %tanh_val;
    mul.f32 %cdf, %half, %cdf;
    mul.f32 %res, %x, %cdf;\n";
    ptx.push_str(&gen_unary_x(info, "gelu", gelu_extra_regs, gelu_body));

    // SiLU
    let silu_extra_regs = "\
    .reg .f32 %neg_x, %exp_val, %denom, %sig;
    .reg .f32 %one, %log2e;\n";
    let silu_body = "\
    mov.f32 %one, 0f3F800000;
    mov.f32 %log2e, 0f3FB8AA3B;
    neg.f32 %neg_x, %x;
    mul.f32 %neg_x, %neg_x, %log2e;
    ex2.approx.f32 %exp_val, %neg_x;
    add.f32 %denom, %one, %exp_val;
    div.approx.f32 %sig, %one, %denom;
    mul.f32 %res, %x, %sig;\n";
    ptx.push_str(&gen_unary_x(info, "silu", silu_extra_regs, silu_body));

    // Sigmoid
    let sigmoid_extra_regs = "\
    .reg .f32 %neg_x, %exp_val, %denom;
    .reg .f32 %one, %log2e;\n";
    let sigmoid_body = "\
    mov.f32 %one, 0f3F800000;
    mov.f32 %log2e, 0f3FB8AA3B;
    neg.f32 %neg_x, %x;
    mul.f32 %neg_x, %neg_x, %log2e;
    ex2.approx.f32 %exp_val, %neg_x;
    add.f32 %denom, %one, %exp_val;
    div.approx.f32 %res, %one, %denom;\n";
    ptx.push_str(&gen_unary_x(info, "sigmoid", sigmoid_extra_regs, sigmoid_body));

    // --- Binary ops ---
    ptx.push_str(&gen_binary(info, "add", "add.f32 %res, %va, %vb;"));
    ptx.push_str(&gen_binary(info, "sub", "sub.f32 %res, %va, %vb;"));
    ptx.push_str(&gen_binary(info, "mul", "mul.f32 %res, %va, %vb;"));
    ptx.push_str(&gen_binary(info, "div", "div.approx.f32 %res, %va, %vb;"));

    // --- Scalar ops ---
    ptx.push_str(&gen_scalar(info, "add_scalar", "add.f32 %res, %val, %s;"));
    ptx.push_str(&gen_scalar(info, "mul_scalar", "mul.f32 %res, %val, %s;"));

    // --- Reduction ---
    ptx.push_str(&gen_sum_reduce(info));

    // --- Transpose ---
    ptx.push_str(&gen_transpose(info));

    // --- Normalization ---
    ptx.push_str(&gen_layer_norm(info));
    ptx.push_str(&gen_group_norm(info));

    ptx
}

/// Generate all f16 and bf16 kernel variants as a PTX string (no header).
pub fn generate_half_kernels() -> String {
    let mut ptx = String::with_capacity(32 * 1024);
    ptx.push_str("\n// === F16 kernels (generated) ===\n");
    ptx.push_str(&generate_kernels_for_dtype(&F16_INFO));
    ptx.push_str("\n// === BF16 kernels (generated) ===\n");
    ptx.push_str(&generate_kernels_for_dtype(&BF16_INFO));
    ptx
}

/// Return the complete PTX module: f32 header + f32 kernels + f16/bf16 kernels.
/// This is a single PTX module with one `.version`/`.target`/`.address_size` header.
pub fn full_elementwise_ptx() -> String {
    let mut ptx = String::with_capacity(64 * 1024);
    ptx.push_str(ELEMENTWISE_F32_PTX);
    ptx.push_str(&generate_half_kernels());
    ptx
}
