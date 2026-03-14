/// C++ wrapper around cudnn_frontend's SDPA (Flash Attention) for Rust FFI.
///
/// Uses the cudnn_frontend Graph API to build a fused
/// BMM1 + Scale + (optional CausalMask) + Softmax + BMM2 operation graph
/// that maps to flash attention kernels on SM80+.
///
/// The graph is built once for a given set of dimensions and can be executed
/// repeatedly with different data pointers (same shapes).

#include "cudnn_frontend.h"

#include <cstdint>
#include <cstdio>
#include <string>
#include <unordered_map>

namespace fe = cudnn_frontend;
using graph_t = fe::graph::Graph;

// ---------------------------------------------------------------------------
// Opaque handle returned to Rust
// ---------------------------------------------------------------------------

struct SdpaGraph {
    graph_t graph;
    // UIDs assigned to tensors for the variant pack
    static constexpr int64_t Q_UID = 1;
    static constexpr int64_t K_UID = 2;
    static constexpr int64_t V_UID = 3;
    static constexpr int64_t O_UID = 4;
};

// Thread-local error message buffer
static thread_local std::string g_last_error;

static void set_error(const std::string& msg) {
    g_last_error = msg;
}

static void clear_error() {
    g_last_error.clear();
}

// ---------------------------------------------------------------------------
// C API
// ---------------------------------------------------------------------------

extern "C" {

SdpaGraph* sdpa_build(
    void* cudnn_handle,
    int64_t batch, int64_t num_heads, int64_t seq_q, int64_t seq_k, int64_t head_dim,
    float attn_scale,
    int data_type,
    int is_causal
) {
    clear_error();

    auto handle = static_cast<cudnnHandle_t>(cudnn_handle);

    fe::DataType_t dt;
    switch (data_type) {
        case 0: dt = fe::DataType_t::FLOAT; break;
        case 1: dt = fe::DataType_t::HALF; break;
        case 2: dt = fe::DataType_t::BFLOAT16; break;
        default:
            set_error("sdpa_build: invalid data_type " + std::to_string(data_type));
            return nullptr;
    }

    auto g = new SdpaGraph();

    g->graph.set_intermediate_data_type(fe::DataType_t::FLOAT)
            .set_compute_data_type(fe::DataType_t::FLOAT);

    // Q: [B, H, S_q, D]
    auto Q = g->graph.tensor(fe::graph::Tensor_attributes()
        .set_name("Q")
        .set_dim({batch, num_heads, seq_q, head_dim})
        .set_stride({num_heads * seq_q * head_dim, seq_q * head_dim, head_dim, 1})
        .set_data_type(dt)
        .set_uid(SdpaGraph::Q_UID));

    // K: [B, H, S_k, D]
    auto K = g->graph.tensor(fe::graph::Tensor_attributes()
        .set_name("K")
        .set_dim({batch, num_heads, seq_k, head_dim})
        .set_stride({num_heads * seq_k * head_dim, seq_k * head_dim, head_dim, 1})
        .set_data_type(dt)
        .set_uid(SdpaGraph::K_UID));

    // V: [B, H, S_k, D]
    auto V = g->graph.tensor(fe::graph::Tensor_attributes()
        .set_name("V")
        .set_dim({batch, num_heads, seq_k, head_dim})
        .set_stride({num_heads * seq_k * head_dim, seq_k * head_dim, head_dim, 1})
        .set_data_type(dt)
        .set_uid(SdpaGraph::V_UID));

    // SDPA attributes
    auto sdpa_opts = fe::graph::SDPA_attributes()
        .set_name("sdpa")
        .set_is_inference(true)
        .set_attn_scale(attn_scale);

    if (is_causal) {
        sdpa_opts.set_causal_mask(true);
    }

    auto [O, Stats] = g->graph.sdpa(Q, K, V, sdpa_opts);

    O->set_output(true)
      .set_data_type(dt)
      .set_dim({batch, num_heads, seq_q, head_dim})
      .set_stride({num_heads * seq_q * head_dim, seq_q * head_dim, head_dim, 1})
      .set_uid(SdpaGraph::O_UID);

    // Build the graph (validate + build_operation_graph + create_execution_plans
    // + check_support + build_plans)
    auto status = g->graph.build(handle, {fe::HeurMode_t::A});
    if (status.is_bad()) {
        set_error("sdpa_build: graph.build failed: " + status.get_message());
        delete g;
        return nullptr;
    }

    return g;
}

int64_t sdpa_workspace_size(SdpaGraph* g) {
    if (!g) return 0;
    return g->graph.get_workspace_size();
}

int sdpa_execute(
    SdpaGraph* g,
    void* cudnn_handle,
    void* q_ptr, void* k_ptr, void* v_ptr, void* o_ptr,
    void* workspace_ptr, int64_t workspace_size
) {
    clear_error();
    if (!g) {
        set_error("sdpa_execute: null graph");
        return -1;
    }

    auto handle = static_cast<cudnnHandle_t>(cudnn_handle);

    std::unordered_map<int64_t, void*> variant_pack = {
        {SdpaGraph::Q_UID, q_ptr},
        {SdpaGraph::K_UID, k_ptr},
        {SdpaGraph::V_UID, v_ptr},
        {SdpaGraph::O_UID, o_ptr},
    };

    auto status = g->graph.execute(handle, variant_pack, workspace_ptr);
    if (status.is_bad()) {
        set_error("sdpa_execute: execute failed: " + status.get_message());
        return -1;
    }
    return 0;
}

void sdpa_destroy(SdpaGraph* g) {
    delete g;
}

const char* sdpa_last_error(void) {
    return g_last_error.c_str();
}

} // extern "C"
