// Standalone numerical check for the Olala Mamba3-MIMO CPU operator.
// Loads layer-0 weights from the GGUF, feeds the golden block_00_in hidden,
// runs OlalaMamba3::apply and dumps the pre-wo kernel output for comparison
// against the golden m_00_06_kernel_out.bin dump.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>

#include "forge/gguf_model.h"
#include "forge/inference/forward_request.h"
#include "forge/inference/layer_execution_context.h"
#include "forge/inference/layers/olala_geodesic.h"
#include "forge/inference/layers/olala_mamba3.h"
#include "forge/tensor.h"

using namespace forge;

static TensorPtr load_f32(GgufModel& m, const std::string& name) {
    return m.get_tensor(name, DeviceType::CPU);  // operator handles dequant
}

int main(int argc, char** argv) {
    std::string model = "/mnt/g/AI/Olala-v1.0-mini-7A1B-GGUF/Olala-v1.0-mini-7A1B-q5_k_m.gguf";
    std::string infile = "/tmp/ol_dump2/m_00_00_in.bin";
    if (argc > 1)
        model = argv[1];
    if (argc > 2)
        infile = argv[2];

    GgufModel gg;
    if (!gg.load(model)) {
        std::fprintf(stderr, "load failed\n");
        return 1;
    }

    // Read golden input: header (4 int32) then [ne1=5, ne0=1536] fp32.
    std::ifstream f(infile, std::ios::binary);
    int32_t hdr[4];
    f.read((char*)hdr, sizeof(hdr));
    const int ne0 = hdr[0], ne1 = hdr[1];
    std::vector<float> in((size_t)ne0 * ne1);
    f.read((char*)in.data(), in.size() * sizeof(float));
    std::printf("input ne0=%d ne1=%d\n", ne0, ne1);

    auto x =
        std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{ne1, ne0}, DeviceType::CPU);
    std::memcpy(x->data(), in.data(), in.size() * sizeof(float));

    // Build LayerWeights for layer 0.
    LayerWeights lw;
    auto set = [&](const char* canon, const char* gguf) {
        auto t = gg.get_tensor(gguf, DeviceType::CPU);
        if (t)
            lw.set(canon, t);
        else
            std::fprintf(stderr, "missing %s\n", gguf);
    };
    set("ssm_in", "blk.0.ssm_in.weight");
    set("ssm_in_dyn", "blk.0.ssm_in_dyn.weight");
    set("ssm_b_norm", "blk.0.ssm_b_norm.weight");
    set("ssm_c_norm", "blk.0.ssm_c_norm.weight");
    set("ssm_b_bias", "blk.0.ssm_b_bias");
    set("ssm_c_bias", "blk.0.ssm_c_bias");
    set("ssm_mimo_x", "blk.0.ssm_mimo_x");
    set("ssm_mimo_z", "blk.0.ssm_mimo_z");
    set("ssm_mimo_o", "blk.0.ssm_mimo_o");
    set("ssm_dt_bias", "blk.0.ssm_dt_bias");
    set("ssm_d", "blk.0.ssm_d");
    set("wo", "blk.0.attn_output.weight");

    // Config with the needed fields.
    ModelConfig cfg;
    cfg.layer_norm_eps = 1e-6f;
    cfg.ssm_state_size = 128;
    cfg.ssm_inner_size = 3072;
    cfg.ssm_time_step_rank = 64;
    cfg.ssm_group_count = 1;
    cfg.mamba_mimo_dim = 4;
    cfg.num_rope_angles = 32;

    ForwardRequest req;
    req.n_tokens = ne1;
    req.start_pos = 0;
    req.seq_id = 0;
    req.is_prefill = true;

    LayerExecutionContext lctx{cfg, lw, req, 0, DeviceTarget::cpu()};

    OlalaMamba3Dims dims;
    dims.d_state = 128;
    dims.d_inner = 3072;
    dims.dt_rank = 64;
    dims.n_group = 1;
    dims.mimo_dim = 4;
    dims.num_angles = 32;
    dims.num_heads = 48;
    OlalaMamba3Memory mem(dims);
    OlalaMamba3 op(mem);

    auto out = op.apply(x, lctx);
    if (!out) {
        std::fprintf(stderr, "apply returned null\n");
        return 2;
    }
    std::printf("out shape=[%lld,%lld]\n", (long long)out->shape()[0], (long long)out->shape()[1]);
    if (std::getenv("SN_OLALA_DUMP_Y")) {
        auto gs = gg.get_tensor("blk.0.geo_mixer_scale", DeviceType::CPU);
        auto gb = gg.get_tensor("blk.0.geo_mixer_bias", DeviceType::CPU);
        auto geo = olala_geodesic(x, out, gs, gb, 0);
        {
            FILE* gf = std::fopen("/tmp/ol_my_mixer_out.bin", "wb");
            if (gf) {
                fwrite(out->data(), 4, out->numel(), gf);
                fclose(gf);
            }
        }
        FILE* f = std::fopen("/tmp/ol_my_geo.bin", "wb");
        if (f && geo) {
            fwrite(geo->data(), 4, geo->numel(), f);
            fclose(f);
        }
    }
    return 0;
}
