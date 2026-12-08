// Numerical check for Olala latent-MoE + geodesic2, using golden postmixer_00.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <vector>

#include "forge/gguf_model.h"
#include "forge/inference/forward_request.h"
#include "forge/inference/layer_execution_context.h"
#include "forge/inference/layers/olala_geodesic.h"
#include "forge/inference/layers/olala_moe.h"
#include "forge/tensor.h"

using namespace forge;

static TensorPtr read_dump(const char* path, int& ne0, int& ne1) {
    std::ifstream f(path, std::ios::binary);
    int32_t h[4];
    f.read((char*)h, sizeof(h));
    ne0 = h[0];
    ne1 = h[1];
    auto t =
        std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{ne1, ne0}, DeviceType::CPU);
    f.read((char*)t->data(), (size_t)ne0 * ne1 * sizeof(float));
    return t;
}

int main() {
    GgufModel gg;
    if (!gg.load("/mnt/g/AI/Olala-v1.0-mini-7A1B-GGUF/Olala-v1.0-mini-7A1B-q5_k_m.gguf"))
        return 1;
    int ne0, ne1;
    auto x = read_dump("/tmp/ol_moedump2/postmixer_00.bin", ne0, ne1);

    LayerWeights lw;
    auto set = [&](const char* c, const char* g) {
        auto t = gg.get_tensor(g, DeviceType::CPU);
        if (t)
            lw.set(c, t);
        else
            std::fprintf(stderr, "missing %s\n", g);
    };
    set("ffn_latent_down", "blk.0.ffn_latent_down.weight");
    set("ffn_gate_inp", "blk.0.ffn_gate_inp.weight");
    set("ffn_exp_probs_b", "blk.0.exp_probs_b");
    set("ffn_up_exps", "blk.0.ffn_up_exps.weight");
    set("ffn_down_exps", "blk.0.ffn_down_exps.weight");
    set("ffn_latent_up", "blk.0.ffn_latent_up.weight");
    set("ffn_up_shexp", "blk.0.ffn_up_shexp.weight");
    set("ffn_down_shexp", "blk.0.ffn_down_shexp.weight");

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
    LayerExecutionContext lctx{cfg, lw, req, 0, DeviceTarget::cpu()};

    auto mlp = olala_moe(x, lctx);
    if (!mlp) {
        std::fprintf(stderr, "moe null\n");
        return 2;
    }
    // dump mlp
    {
        FILE* f = std::fopen("/tmp/ol_my_mlp.bin", "wb");
        if (f) {
            fwrite(mlp->data(), 4, mlp->numel(), f);
            fclose(f);
        }
    }
    // geodesic2 (geo_mlp params)
    auto gs = gg.get_tensor("blk.0.geo_mlp_scale", DeviceType::CPU);
    auto gb = gg.get_tensor("blk.0.geo_mlp_bias", DeviceType::CPU);
    auto geo = olala_geodesic(x, mlp, gs, gb, 0);
    {
        FILE* f = std::fopen("/tmp/ol_my_postmlp.bin", "wb");
        if (f) {
            fwrite(geo->data(), 4, geo->numel(), f);
            fclose(f);
        }
    }
    std::printf("done\n");
    return 0;
}
