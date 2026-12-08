#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "forge/tensor.h"
#include "forge/tts/s2pro/s2pro_config.h"

namespace forge {
class GgufModel;

namespace tts {
namespace s2pro {

// CUDA RVQ codec decoder. Weights stay F16 on GPU; activations FP32 on GPU.
// Conv via im2col + matmul_transB. Numerically validated path (same math as CPU codec).
class S2ProCodecGPU {
public:
    bool load(GgufModel& model, const S2ProConfig& cfg, std::string* err = nullptr);
    bool supported() const { return supported_; }
    bool decode(const int32_t* codes, int n_frames, std::vector<float>* out,
                std::string* err = nullptr);
    int sample_rate() const { return sample_rate_; }

private:
    struct Conv {
        TensorPtr w;
        TensorPtr b;
        int oc = 0, ic = 0, k = 0;
    };
    struct VQBook {
        TensorPtr cb, op, ob;
        int size = 0, dim = 0;
    };
    struct TLayer {
        TensorPtr wqkv, wo, w1, w2, w3, attn_norm, ffn_norm, attn_gamma, ffn_gamma;
        int ff = 0;
    };
    struct ConvNeXt {
        TensorPtr dw_w, dw_b, norm_w, norm_b, pw1_w, pw1_b, pw2_w, pw2_b, gamma;
        int dw_k = 0, dw_ch = 0, pw1_out = 0;
    };
    struct UpStage {
        Conv conv;
        ConvNeXt cn;
    };
    struct ResUnit {
        TensorPtr a0, a2;
        Conv c1, c3;
    };
    struct DecBlock {
        TensorPtr a0;
        Conv ct;
        ResUnit r2, r3, r4;
        int stride = 0;
    };

    // create a 2D F16 view over an existing GPU tensor's data
    static TensorPtr view2d(const TensorPtr& t, int rows, int cols);

    TensorPtr f16(const std::string& n);
    TensorPtr f32(const std::string& n);

    TensorPtr conv1d(const TensorPtr& x, int seq, int C, const Conv& w, int stride, int dil,
                     int groups, int& outlen);
    TensorPtr convT(const TensorPtr& x, int seq, int Cin, const Conv& w, int stride, int crop,
                    int& outlen);
    TensorPtr transformer(const TensorPtr& x, int seq, int dim, const std::vector<TLayer>& layers,
                          const TensorPtr& norm, int hd, int nh, int nkv, float base, float eps,
                          int window);
    TensorPtr convnext(const TensorPtr& x, int seq, int C, const ConvNeXt& cn);
    TensorPtr resunit(const TensorPtr& x, int seq, int C, const ResUnit& r, int dil);

    std::vector<VQBook> vq_;
    std::vector<TLayer> post_;
    TensorPtr post_norm_;
    std::vector<UpStage> up_;
    Conv dec_init_;
    std::vector<DecBlock> dec_blocks_;
    TensorPtr dec_tail_alpha_, dec_tail_w_, dec_tail_b_;
    int dec_tail_k_ = 0;

    int latent_dim_ = 1024;
    int sample_rate_ = 44100;
    bool supported_ = false;
};

}  // namespace s2pro
}  // namespace tts
}  // namespace forge
