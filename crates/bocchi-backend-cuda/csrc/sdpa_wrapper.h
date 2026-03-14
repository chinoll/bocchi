#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct SdpaGraph SdpaGraph;

/// Build an SDPA (flash attention) graph for given dimensions.
/// data_type: 0=f32, 1=f16, 2=bf16
/// Returns NULL on failure; call sdpa_last_error() for details.
SdpaGraph* sdpa_build(
    void* cudnn_handle,
    int64_t batch, int64_t num_heads, int64_t seq_q, int64_t seq_k, int64_t head_dim,
    float attn_scale,
    int data_type,
    int is_causal
);

/// Get the required workspace size in bytes.
int64_t sdpa_workspace_size(SdpaGraph* g);

/// Execute SDPA. All pointers are device pointers.
/// Returns 0 on success, -1 on failure.
int sdpa_execute(
    SdpaGraph* g,
    void* cudnn_handle,
    void* q_ptr, void* k_ptr, void* v_ptr, void* o_ptr,
    void* workspace_ptr, int64_t workspace_size
);

/// Free the SDPA graph.
void sdpa_destroy(SdpaGraph* g);

/// Get the last error message (thread-local). Returns empty string if no error.
const char* sdpa_last_error(void);

#ifdef __cplusplus
}
#endif
