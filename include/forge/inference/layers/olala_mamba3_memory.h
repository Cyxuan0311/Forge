#pragma once

// Per-sequence recurrent state for the Olala Mamba3-MIMO mixer.
//
// Each M-layer keeps four state sections per sequence:
//   S     : [H, D_v, D_qk]   main state matrix (fp32)
//   K_st  : [H, R, D_qk]     previous token's rotated K (per MIMO rank)
//   V_st  : [H, R, D_v]      previous token's V
//   angle : [H, num_angles]  cumulative (wrapped) rotary angle
// state is lazy-allocated per (seq_id, layer_idx) and persists across steps.

#include <cstdint>
#include <memory>
#include <unordered_map>
#include <vector>

#include "forge/tensor.h"

namespace forge {

struct OlalaMamba3Dims {
    int d_state = 128;     // D_qk
    int d_inner = 3072;    // ssm inner size
    int dt_rank = 64;      // = D_v = mamba_headdim
    int n_group = 1;       // G
    int mimo_dim = 4;      // R
    int num_angles = 32;
    int num_heads = 48;    // H = d_inner / dt_rank

    int head_v_dim() const { return dt_rank; }        // D_v
    int head_k_dim() const { return d_state; }        // D_qk
    size_t state_floats() const {
        return (size_t)num_heads * head_v_dim() * head_k_dim();
    }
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

    // Zero-initialize state for (seq_id, layer_idx) if absent and return pointers.
    float* state_cpu(int seq_id, int layer_idx);
    float* k_cpu(int seq_id, int layer_idx);
    float* v_cpu(int seq_id, int layer_idx);
    float* angle_cpu(int seq_id, int layer_idx);

    // Return the four pointers at once (single lookup).
    struct StatePtrs { float* S; float* K; float* V; float* ang; };
    StatePtrs get(int seq_id, int layer_idx);

    void reset();
    const OlalaMamba3Dims& dims() const { return dims_; }

private:
    struct SeqState {
        std::vector<float> data;  // packed: [S | K | V | angle]
    };
    SeqState& ensure_seq(int seq_id, int layer_idx, int num_layers);

    OlalaMamba3Dims dims_;
    // key = seq_id * num_layers + layer_idx (num_layers set on first ensure)
    std::unordered_map<int64_t, SeqState> states_;
    int num_layers_ = 0;
};

}  // namespace forge
