#pragma once

// Per-sequence recurrent state for the Olala Mamba3-MIMO mixer.
// CPU state (vector) and GPU state (device tensors) are both supported.

#include <cstdint>
#include <memory>
#include <unordered_map>
#include <vector>

#include "forge/tensor.h"

namespace forge {

struct OlalaMamba3Dims {
    int d_state = 128;   // D_qk
    int d_inner = 3072;  // ssm inner size
    int dt_rank = 64;    // = D_v = mamba_headdim
    int n_group = 1;     // G
    int mimo_dim = 4;    // R
    int num_angles = 32;
    int num_heads = 48;  // H = d_inner / dt_rank

    int head_v_dim() const { return dt_rank; }
    int head_k_dim() const { return d_state; }
    size_t state_floats() const { return (size_t)num_heads * head_v_dim() * head_k_dim(); }
    size_t k_floats() const { return (size_t)num_heads * mimo_dim * head_k_dim(); }
    size_t v_floats() const { return (size_t)num_heads * mimo_dim * head_v_dim(); }
    size_t angle_floats() const { return (size_t)num_heads * num_angles; }
    size_t total_floats() const {
        return state_floats() + k_floats() + v_floats() + angle_floats();
    }
};

class OlalaMamba3Memory {
public:
    explicit OlalaMamba3Memory(OlalaMamba3Dims dims) : dims_(dims) {}

    // CPU state access (returns packed [S|K|V|angle] pointers).
    struct StatePtrs {
        float* S;
        float* K;
        float* V;
        float* ang;
    };
    StatePtrs get(int seq_id, int layer_idx);
    float* state_cpu(int seq_id, int layer_idx);
    float* k_cpu(int seq_id, int layer_idx);
    float* v_cpu(int seq_id, int layer_idx);
    float* angle_cpu(int seq_id, int layer_idx);

#ifdef USE_CUDA
    // GPU state: single tensor [S|K|V] (angle handled per-token scratch in kernel).
    TensorPtr get_gpu(int seq_id, int layer_idx);
#endif

    void reset();
    const OlalaMamba3Dims& dims() const { return dims_; }

private:
    struct SeqState {
        std::vector<float> data;
    };
    SeqState& ensure_seq(int seq_id, int layer_idx);
    OlalaMamba3Dims dims_;
    std::unordered_map<int64_t, SeqState> states_;
#ifdef USE_CUDA
    std::unordered_map<int64_t, TensorPtr> states_gpu_;
#endif
};

}  // namespace forge
