#include "forge/inference/layers/olala_mamba3_memory.h"

namespace forge {

OlalaMamba3Memory::SeqState& OlalaMamba3Memory::ensure_seq(int seq_id, int layer_idx,
                                                            int num_layers) {
    if (num_layers > num_layers_)
        num_layers_ = num_layers;
    const int64_t key = (int64_t)seq_id * num_layers_ + layer_idx;
    auto it = states_.find(key);
    if (it == states_.end()) {
        SeqState st;
        st.data.assign(dims_.total_floats(), 0.0f);
        it = states_.emplace(key, std::move(st)).first;
    }
    return it->second;
}

float* OlalaMamba3Memory::state_cpu(int seq_id, int layer_idx) {
    // num_layers unknown here; use a generous layer index key with a fixed
    // stride so callers that only need one layer stay correct.
    return get(seq_id, layer_idx).S;
}

OlalaMamba3Memory::StatePtrs OlalaMamba3Memory::get(int seq_id, int layer_idx) {
    // Use a large fixed stride to avoid layer-index collisions when num_layers
    // is not yet known. 4096 layers is far beyond any real model.
    SeqState& st = ensure_seq(seq_id, layer_idx, 4096);
    float* base = st.data.data();
    StatePtrs p;
    p.S = base;
    p.K = base + dims_.state_floats();
    p.V = p.K + dims_.k_floats();
    p.ang = p.V + dims_.v_floats();
    return p;
}

float* OlalaMamba3Memory::k_cpu(int seq_id, int layer_idx) { return get(seq_id, layer_idx).K; }
float* OlalaMamba3Memory::v_cpu(int seq_id, int layer_idx) { return get(seq_id, layer_idx).V; }
float* OlalaMamba3Memory::angle_cpu(int seq_id, int layer_idx) { return get(seq_id, layer_idx).ang; }

void OlalaMamba3Memory::reset() { states_.clear(); }

}  // namespace forge
