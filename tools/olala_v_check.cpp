// Standalone numerical check for the Olala Diff-TPA-V2 attention operator.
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

int main(int argc, char** argv) {
    std::string model = "/mnt/g/AI/Olala-v1.0-mini-7A1B-GGUF/Olala-v1.0-mini-7A1B-q5_k_m.gguf";
    GgufModel gg;
    if (!gg.load(model)) {
        std::fprintf(stderr, "load failed\n");
        return 1;
    }

    // golden block_04_in: header then [ne1, ne0]
    std::ifstream f("/tmp/ol_blocks/block_04_in.bin", std::ios::binary);
    int32_t hdr[4];
    f.read((char*)hdr, sizeof(hdr));
    const int ne0 = hdr[0], ne1 = hdr[1];
    std::vector<float> in((size_t)ne0 * ne1);
    f.read((char*)in.data(), in.size() * sizeof(float));
    auto x =
        std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{ne1, ne0}, DeviceType::CPU);
    std::memcpy(x->data(), in.data(), in.size() * sizeof(float));

    LayerWeights lw;
    auto set = [&](const char* c, const char* g) {
        auto t = gg.get_tensor(g, DeviceType::CPU);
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
    LayerExecutionContext lctx{cfg, lw, req, 4, DeviceTarget::cpu()};

    OlalaVAttention op;
    auto out = op.apply(x, lctx);
    if (!out) {
        std::fprintf(stderr, "apply null\n");
        return 2;
    }
    std::printf("out shape=[%lld,%lld]\n", (long long)out->shape()[0], (long long)out->shape()[1]);
    return 0;
}
