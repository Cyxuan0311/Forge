#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace forge {
class GgufModel;

namespace tts {
namespace s2pro {

struct S2ProConfig;

// RVQ audio codec decoder for Fish Speech S2 Pro. Decodes [num_codebooks][n_frames]
// codes into a mono F32 waveform. Numerically validated against the reference
// s2.cpp decode graph (audio corr 0.9999997).
class S2ProCodec {
public:
    bool load(GgufModel& model, const S2ProConfig& cfg, std::string* err = nullptr);
    // codes: codebook-major [num_codebooks][n_frames] (cb0 = semantic).
    bool decode(const int32_t* codes, int n_frames, std::vector<float>* out,
                std::string* err = nullptr);

    int sample_rate() const { return sample_rate_; }
    int samples_per_frame() const { return samples_per_frame_; }

private:
    // Flat matrix, data in numpy (out, in) order: d[o*in + i].
    struct Mat {
        std::vector<float> d, b;
        int out = 0, in = 0;
    };
    // Conv1d weight, data in numpy (OC, IC_per_group, K) order: d[((o*ic+ i)*K+k)].
    // `ic` = input channels per group; groups divides OC.
    struct Conv {
        std::vector<float> d, b;
        int oc = 0, ic = 0, k = 0;
    };

    struct VQBook {
        std::vector<float> codebook;  // (size, dim)
        std::vector<float> out_proj;  // (latent, dim)
        std::vector<float> out_bias;  // (latent,)
        int size = 0, dim = 0;
    };
    struct TLayer {
        Mat wqkv, wo, w1, w2, w3;
        std::vector<float> attn_norm, ffn_norm, attn_gamma, ffn_gamma;
    };
    struct Transformer {
        std::vector<TLayer> layers;
        std::vector<float> norm;
        int head_dim = 0, n_head = 0, n_kv = 0, window = 0;
        float rope_base = 10000.0f, eps = 1e-5f;
    };
    struct ConvNeXt {
        Conv dw;
        int groups = 0;
        std::vector<float> norm_w, norm_b, gamma;
        Mat pw1, pw2;
    };
    struct UpStage {
        Conv conv;
        std::vector<float> conv_b;
        ConvNeXt cn;
    };
    struct ResUnit {
        std::vector<float> a0, a2;
        Conv c1, c3;
    };
    struct DecBlock {
        std::vector<float> a0;
        Conv ct;
        std::vector<float> ct_b;
        ResUnit r2, r3, r4;
        int stride = 0;
    };

    const std::vector<float>& raw(const std::string& name) const;
    Mat readMat(const std::string& name, const std::string& bias_name = "");
    // conv1d from gguf [K, IC, OC]
    Conv readConv(const std::string& weight_name, const std::string& bias_name);
    // convTranspose weight from gguf [K, Cout, Cin] -> data (Cin, Cout, K) kept as-is.
    Conv readConvT(const std::string& weight_name, const std::string& bias_name);

    void decodeVQ(const int32_t* codes, int nf, std::vector<float>& stage) const;
    void transformerFwd(const Transformer& t, std::vector<float>& x, int seq) const;
    void conv1dFwd(const float* x, int seq, int C, const Conv& w, int stride, int dil, int groups,
                   std::vector<float>& out, int& outlen) const;
    void convTFwd(const float* x, int seq, int Cin, const Conv& w, int stride, int crop,
                  std::vector<float>& out, int& outlen) const;
    void convNeXtFwd(const ConvNeXt& cn, std::vector<float>& x, int seq, int C) const;
    void resUnitFwd(const ResUnit& r, std::vector<float>& x, int seq, int C, int dil) const;

    std::unordered_map<std::string, std::vector<float>> weights_;
    std::unordered_map<std::string, std::vector<int64_t>> shapes_;
    std::vector<VQBook> vq_;
    Transformer post_;
    std::vector<UpStage> up_;
    Conv dec_init_;
    std::vector<DecBlock> dec_blocks_;
    std::vector<float> dec_tail_alpha_, dec_tail_w_, dec_tail_b_;
    int dec_tail_k_ = 0;

    int sample_rate_ = 44100;
    int samples_per_frame_ = 2048;
    int latent_dim_ = 1024;
};

}  // namespace s2pro
}  // namespace tts
}  // namespace forge
