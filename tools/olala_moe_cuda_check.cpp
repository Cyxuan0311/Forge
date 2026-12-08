// Numerical check for Olala latent-MoE CUDA path vs CPU.
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <vector>

#include "forge/gguf_model.h"
#include "forge/inference/forward_request.h"
#include "forge/inference/layer_execution_context.h"
#include "forge/inference/layers/olala_moe.h"
#include "forge/tensor.h"

using namespace forge;

static TensorPtr read_dump(const char* p, DeviceType dev) {
    std::ifstream f(p, std::ios::binary);
    int32_t h[4];
    f.read((char*)h, sizeof(h));
    size_t n = (size_t)h[0] * h[1] * h[2] * h[3];
    std::vector<float> v(n);
    f.read((char*)v.data(), n * sizeof(float));
    auto t = std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{h[1], h[0]}, dev);
    if (dev == DeviceType::CUDA)
        cudaMemcpy(t->data(), v.data(), n * sizeof(float), cudaMemcpyHostToDevice);
    else
        std::memcpy(t->data(), v.data(), n * sizeof(float));
    return t;
}

int main() {
    GgufModel gg;
    if (!gg.load("/mnt/g/AI/Olala-v1.0-mini-7A1B-GGUF/Olala-v1.0-mini-7A1B-q5_k_m.gguf"))
        return 1;
    auto xcu = read_dump("/tmp/ol_moedump2/postmixer_00.bin", DeviceType::CUDA);
    auto xcpu = read_dump("/tmp/ol_moedump2/postmixer_00.bin", DeviceType::CPU);
    int ne0 = (int)xcpu->shape()[1], ne1 = (int)xcpu->shape()[0];

    auto setup = [&](LayerWeights& lw, DeviceType dev) {
        auto set = [&](const char* c, const char* g) {
            auto t = gg.get_tensor(g, dev);
            if (t)
                lw.set(c, t);
        };
        set("ffn_latent_down", "blk.0.ffn_latent_down.weight");
        set("ffn_gate_inp", "blk.0.ffn_gate_inp.weight");
        set("ffn_exp_probs_b", "blk.0.exp_probs_b");
        set("ffn_up_exps", "blk.0.ffn_up_exps.weight");
        set("ffn_down_exps", "blk.0.ffn_down_exps.weight");
        set("ffn_latent_up", "blk.0.ffn_latent_up.weight");
        set("ffn_up_shexp", "blk.0.ffn_up_shexp.weight");
        set("ffn_down_shexp", "blk.0.ffn_down_shexp.weight");
    };
    ModelConfig cfg;
    cfg.moe_latent_size = 384;
    cfg.expert_feed_forward_length = 768;
    cfg.expert_shared_feed_forward_length = 1536;
    cfg.n_expert = 256;
    cfg.n_expert_used = 6;
    cfg.moe_weights_scale = 2.45f;
    ForwardRequest req;
    req.n_tokens = ne1;
    req.start_pos = 0;
    req.seq_id = 0;
    req.is_prefill = true;

    LayerWeights lwcu;
    setup(lwcu, DeviceType::CUDA);
    LayerExecutionContext lc{cfg, lwcu, req, 0, DeviceTarget::cuda(0)};
    auto ocu = olala_moe_cuda(xcu, lc);
    if (!ocu) {
        fprintf(stderr, "cuda moe null\n");
        return 2;
    }
    std::vector<float> vcu(ocu->numel());
    cudaMemcpy(vcu.data(), ocu->data(), vcu.size() * sizeof(float), cudaMemcpyDeviceToHost);

    LayerWeights lwcpu;
    setup(lwcpu, DeviceType::CPU);
    LayerExecutionContext lc2{cfg, lwcpu, req, 0, DeviceTarget::cpu()};
    auto ocpu = olala_moe(xcpu, lc2);
    const float* r = static_cast<const float*>(ocpu->data());
    double s1 = 0, s2 = 0, s12 = 0;
    for (size_t i = 0; i < vcu.size(); i++) {
        s1 += vcu[i] * vcu[i];
        s2 += r[i] * r[i];
        s12 += vcu[i] * r[i];
    }
    std::printf("MoE CUDA vs CPU corr=%.6f rms=%.6f/%.6f\n", s12 / std::sqrt(s1 * s2),
                std::sqrt(s1 / vcu.size()), std::sqrt(s2 / vcu.size()));
    return 0;
}
