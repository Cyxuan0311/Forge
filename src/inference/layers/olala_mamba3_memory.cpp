#include "forge/inference/layers/olala_mamba3_memory.h"

#ifdef USE_CUDA
#    include <cuda_runtime.h>
#endif

namespace forge {

OlalaMamba3Memory::SeqState& OlalaMamba3Memory::ensure_seq(int seq_id, int layer_idx) {
    const int64_t key = (int64_t)seq_id * 4096 + layer_idx;
    auto it = states_.find(key);
    if (it == states_.end()) {
        SeqState st;
        st.data.assign(dims_.total_floats(), 0.0f);
        it = states_.emplace(key, std::move(st)).first;
    }
    return it->second;
}

OlalaMamba3Memory::StatePtrs OlalaMamba3Memory::get(int seq_id, int layer_idx) {
    SeqState& st = ensure_seq(seq_id, layer_idx);
    float* base = st.data.data();
    StatePtrs p;
    p.S = base;
    p.K = base + dims_.state_floats();
    p.V = p.K + dims_.k_floats();
    p.ang = p.V + dims_.v_floats();
    return p;
}

float* OlalaMamba3Memory::state_cpu(int seq_id, int layer_idx) {
    return get(seq_id, layer_idx).S;
}
float* OlalaMamba3Memory::k_cpu(int seq_id, int layer_idx) {
    return get(seq_id, layer_idx).K;
}
float* OlalaMamba3Memory::v_cpu(int seq_id, int layer_idx) {
    return get(seq_id, layer_idx).V;
}
float* OlalaMamba3Memory::angle_cpu(int seq_id, int layer_idx) {
    return get(seq_id, layer_idx).ang;
}

#ifdef USE_CUDA
TensorPtr OlalaMamba3Memory::get_gpu(int seq_id, int layer_idx) {
    const int64_t key = (int64_t)seq_id * 4096 + layer_idx;
    auto it = states_gpu_.find(key);
    if (it != states_gpu_.end())
        return it->second;
    // packed [S | K | V] on device, zero-initialized.
    const size_t n = dims_.state_floats() + dims_.k_floats() + dims_.v_floats();
    auto t = std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{(int64_t)n},
                                      DeviceType::CUDA);
    cudaMemset(t->data(), 0, n * sizeof(float));
    it = states_gpu_.emplace(key, t).first;
    return it->second;
}
#endif

void OlalaMamba3Memory::reset() {
    states_.clear();
#ifdef USE_CUDA
    states_gpu_.clear();
#endif
}

}  // namespace forge
