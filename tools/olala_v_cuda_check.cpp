// Numerical check for Olala V-attention CUDA path vs golden y_attn.
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <vector>

#include "forge/gguf_model.h"
#include "forge/inference/forward_request.h"
#include "forge/inference/layer_execution_context.h"
#include "forge/inference/layers/olala_v_attention.h"
#include "forge/tensor.h"

using namespace forge;

int main() {
    GgufModel gg;
    if (!gg.load("/mnt/g/AI/Olala-v1.0-mini-7A1B-GGUF/Olala-v1.0-mini-7A1B-q5_k_m.gguf"))
        return 1;

    std::ifstream f("/tmp/ol_blocks/block_04_in.bin", std::ios::binary);
    int32_t h[4];
    f.read((char*)h, sizeof(h));
    const int ne0 = h[0], ne1 = h[1];
    std::vector<float> in((size_t)ne0 * ne1);
    f.read((char*)in.data(), in.size() * sizeof(float));
    auto x =
        std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{ne1, ne0}, DeviceType::CUDA);
    cudaMemcpy(x->data(), in.data(), in.size() * sizeof(float), cudaMemcpyHostToDevice);

    LayerWeights lw;
    auto set = [&](const char* c, const char* g) {
        auto t = gg.get_tensor(g, DeviceType::CUDA);
        if (t)
            lw.set(c, t);
        else
            std::fprintf(stderr, "missing %s\n", g);
    };
    set("wq", "blk.4.attn_q.weight");
    set("attn_wa_k", "blk.4.attn_wa_k.weight");
    set("attn_wb_k", "blk.4.attn_wb_k.weight");
    set("attn_wa_v", "blk.4.attn_wa_v.weight");
    set("attn_wb_v", "blk.4.attn_wb_v.weight");
    set("attn_shift_k", "blk.4.attn_shift_k.weight");
    set("attn_shift_v", "blk.4.attn_shift_v.weight");
    set("attn_lambda", "blk.4.attn_lambda.weight");
    set("attn_gate", "blk.4.attn_gate.weight");
    set("attn_q_norm", "blk.4.attn_q_norm.weight");
    set("attn_k_norm", "blk.4.attn_k_norm.weight");
    set("attn_softmax_scaler", "blk.4.attn_softmax_scaler");
    set("wo", "blk.4.attn_output.weight");

    ModelConfig cfg;
    cfg.layer_norm_eps = 1e-6f;
    cfg.num_signal_heads = 36;
    cfg.num_noise_heads = 12;
    cfg.tpa_rank = 4;
    cfg.head_dim = 128;
    cfg.gate_bias = 1.15f;
    cfg.attn_logit_softcapping = 150.0f;
    ForwardRequest req;
    req.n_tokens = ne1;
    req.start_pos = 0;
    req.seq_id = 0;
    req.is_prefill = true;
    LayerExecutionContext lctx{cfg, lw, req, 4, DeviceTarget::cuda(0)};

    OlalaVAttention op;
    auto out = op.apply(x, lctx);  // should dispatch to apply_cuda
    if (!out) {
        std::fprintf(stderr, "apply null\n");
        return 2;
    }
    std::vector<float> o(out->numel());
    cudaMemcpy(o.data(), out->data(), o.size() * sizeof(float), cudaMemcpyDeviceToHost);

    // golden y_attn is wo INPUT ([L, Hs*Dh]); our out is wo OUTPUT ([L, 1536]).
    // Compare with golden v_out (post wo). Dump from reference not available; compare to CPU op
    // output instead. Load golden block_04_in -> CPU op to get reference wo output:
    auto xcpu =
        std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{ne1, ne0}, DeviceType::CPU);
    std::memcpy(xcpu->data(), in.data(), in.size() * sizeof(float));
    LayerWeights lwcpu;
    auto setc = [&](const char* c, const char* g) {
        auto t = gg.get_tensor(g, DeviceType::CPU);
        if (t)
            lwcpu.set(c, t);
    };
    setc("wq", "blk.4.attn_q.weight");
    setc("attn_wa_k", "blk.4.attn_wa_k.weight");
    setc("attn_wb_k", "blk.4.attn_wb_k.weight");
    setc("attn_wa_v", "blk.4.attn_wa_v.weight");
    setc("attn_wb_v", "blk.4.attn_wb_v.weight");
    setc("attn_shift_k", "blk.4.attn_shift_k.weight");
    setc("attn_shift_v", "blk.4.attn_shift_v.weight");
    setc("attn_lambda", "blk.4.attn_lambda.weight");
    setc("attn_gate", "blk.4.attn_gate.weight");
    setc("attn_q_norm", "blk.4.attn_q_norm.weight");
    setc("attn_k_norm", "blk.4.attn_k_norm.weight");
    setc("attn_softmax_scaler", "blk.4.attn_softmax_scaler");
    setc("wo", "blk.4.attn_output.weight");
    LayerExecutionContext lctxcpu{cfg, lwcpu, req, 4, DeviceTarget::cpu()};
    OlalaVAttention opcpu;
    auto outcpu = opcpu.apply(xcpu, lctxcpu);
    const float* ref = static_cast<const float*>(outcpu->data());
    double s1 = 0, s2 = 0, s12 = 0;
    for (size_t i = 0; i < o.size(); i++) {
        s1 += o[i] * o[i];
        s2 += ref[i] * ref[i];
        s12 += o[i] * ref[i];
    }
    std::printf("V-attn CUDA vs CPU corr=%.6f rms=%.6f/%.6f\n", s12 / std::sqrt(s1 * s2),
                std::sqrt(s1 / o.size()), std::sqrt(s2 / o.size()));
    return 0;
}
