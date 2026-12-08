// ============================================================================
// SNAC 24 kHz decoder (see forge/tts/orpheus/snac_decoder.h).
//
// Reference: hubertsiuzdak/snac (snac/layers.py, snac/vq.py) +
// canopyai/Orpheus-TTS orpheus_tts/decoder.py for the token -> level split.
//
// Layout note: every activation is [T, C] time-major, so a Conv1d becomes
//     out[T, OC] = x[T, IC] @ W[OC, IC]^T
// and the 1-tap convs (out_proj, residual pointwise) are plain GEMMs. Depthwise
// convs and the transposed convs keep dedicated kernels; transposed convs are
// repacked into one [OC, IC] plane per tap at load time (same bytes, different
// order), so each tap is a GEMM followed by a strided scatter-add.
//
// The NoiseBlock inside every DecoderBlock is a training-time regulariser
// (x + randn * linear(x)); it is skipped here, which makes the output
// deterministic (it collapses to the identity).
// ============================================================================

#include "forge/tts/orpheus/snac_decoder.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>

#include "forge/logger.h"
#include "forge/operator_matmul.h"
#include "forge/tensor.h"

#ifdef USE_CUDA
#    include <cuda_runtime.h>

#    include "forge/tts/common/tts_cuda_kernels.h"
#endif

namespace forge {
namespace tts {

namespace {

constexpr int kLatentDim = 768;  // decoder input channels
constexpr int kCodebookSize = 4096;
constexpr int kCodebookDim = 8;
constexpr int kLevels = 3;
constexpr int kLevelStride[kLevels] = {4, 2, 1};

struct RawTensor {
    std::vector<int> dims;
    std::vector<float> data;
};

bool read_blob(const std::string& path, std::map<std::string, RawTensor>* out, std::string* err) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) {
        if (err)
            *err = "snac: cannot open " + path;
        return false;
    }
    char magic[8];
    uint32_t ver = 0, n = 0;
    bool ok = fread(magic, 1, 8, f) == 8 && memcmp(magic, "FORGSNAC", 8) == 0 &&
              fread(&ver, 4, 1, f) == 1 && ver == 1 && fread(&n, 4, 1, f) == 1;
    if (!ok) {
        fclose(f);
        if (err)
            *err = "snac: bad header in " + path;
        return false;
    }
    for (uint32_t i = 0; i < n && ok; ++i) {
        uint16_t nlen = 0;
        if (fread(&nlen, 2, 1, f) != 1) {
            ok = false;
            break;
        }
        std::string name(nlen, '\0');
        if (fread(&name[0], 1, nlen, f) != nlen) {
            ok = false;
            break;
        }
        uint32_t nd = 0;
        if (fread(&nd, 4, 1, f) != 1) {
            ok = false;
            break;
        }
        RawTensor t;
        size_t count = 1;
        for (uint32_t d = 0; d < nd; ++d) {
            uint32_t dim = 0;
            if (fread(&dim, 4, 1, f) != 1) {
                ok = false;
                break;
            }
            t.dims.push_back((int)dim);
            count *= dim;
        }
        if (!ok)
            break;
        t.data.resize(count);
        if (fread(t.data.data(), sizeof(float), count, f) != count) {
            ok = false;
            break;
        }
        (*out)[name] = std::move(t);
    }
    fclose(f);
    if (!ok && err)
        *err = "snac: truncated blob " + path;
    return ok;
}

}  // namespace

#ifdef USE_CUDA

namespace {

using cuda::device_copy;
using cuda::device_zero;
using cuda::host_to_device_copy;

TensorPtr make_dev(int rows, int cols) {
    return std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{rows, cols},
                                    DeviceType::CUDA);
}

TensorPtr upload(const float* p, int rows, int cols) {
    auto t = make_dev(rows, cols);
    t->copy_from(Tensor::from_buffer((void*)p, DataType::FP32, std::vector<int64_t>{rows, cols},
                                     DeviceType::CPU, false));
    return t;
}

float* dp(const TensorPtr& t) {
    return static_cast<float*>(t->data());
}
const float* dpc(const TensorPtr& t) {
    return static_cast<const float*>(t->data());
}

TensorPtr gm(const TensorPtr& x, const TensorPtr& w) {
    return ops::matmul_transB(x, w, nullptr);
}

// Optional stage dumps for numeric comparison against the PyTorch reference:
// FORGE_SNAC_DUMP_DIR=<dir> writes <tag>.bin = {int32 rows, int32 cols} + [rows, cols] FP32.
void dump_dev(const char* tag, const TensorPtr& t, int rows, int cols) {
    static const char* dir = getenv("FORGE_SNAC_DUMP_DIR");
    if (!dir)
        return;
    std::vector<float> buf((size_t)rows * (size_t)cols);
    cudaMemcpy(buf.data(), t->data(), buf.size() * sizeof(float), cudaMemcpyDeviceToHost);
    char path[512];
    snprintf(path, sizeof(path), "%s/%s.bin", dir, tag);
    FILE* f = fopen(path, "wb");
    if (!f)
        return;
    const int32_t hdr[2] = {rows, cols};
    fwrite(hdr, sizeof(hdr), 1, f);
    fwrite(buf.data(), sizeof(float), buf.size(), f);
    fclose(f);
}

// Pointwise (k = 1) conv weight, stored [OC, IC].
struct Plane {
    TensorPtr w;
    TensorPtr b;
    int oc = 0;
    int ic = 0;
};

// Depthwise conv weight, stored [C, K] (IC == 1 in the checkpoint).
struct DwConv {
    TensorPtr w;
    TensorPtr b;
    int c = 0;
    int k = 0;
};

struct SnakeW {
    TensorPtr a;  // alpha
    TensorPtr b;  // 1 / alpha
    int c = 0;
};

struct ResUnit {
    SnakeW s0;
    DwConv conv0;
    SnakeW s1;
    Plane conv1;
    int dilation = 1;
};

// Transposed conv repacked as one [OC, IC] plane per tap.
struct UpConv {
    std::vector<TensorPtr> taps;
    TensorPtr b;
    int oc = 0;
    int ic = 0;
    int k = 0;
    int stride = 0;
};

struct Block {
    SnakeW snake;
    UpConv up;
    ResUnit res[3];
};

struct Level {
    std::vector<float> codebook;  // host copy, [4096, 8]
    Plane proj;                   // [768, 8] + bias
};

}  // namespace

struct SnacDecoder::Impl {
    bool ok = false;
    std::map<std::string, RawTensor> raw;
    Level vq[kLevels];
    DwConv dec0;
    Plane dec1;
    Block blocks[4];
    SnakeW dec6;
    // Final projection is a k = 7 dense conv, so it keeps its [1, 64, 7] layout
    // instead of a [OC, IC] plane.
    TensorPtr dec7_w;
    TensorPtr dec7_b;

    const RawTensor* get(const std::string& name) const {
        auto it = raw.find(name);
        return it == raw.end() ? nullptr : &it->second;
    }

    bool plane_from(const std::string& base, int oc, int ic, Plane* out) {
        const RawTensor* w = get(base + ".w");
        const RawTensor* b = get(base + ".b");
        if (!w || !b)
            return false;
        out->oc = oc;
        out->ic = ic;
        out->w = upload(w->data.data(), oc, ic);
        out->b = upload(b->data.data(), 1, oc);
        return true;
    }

    bool dwconv_from(const std::string& base, int c, int k, DwConv* out) {
        const RawTensor* w = get(base + ".w");
        const RawTensor* b = get(base + ".b");
        if (!w || !b)
            return false;
        out->c = c;
        out->k = k;
        out->w = upload(w->data.data(), c, k);
        out->b = upload(b->data.data(), 1, c);
        return true;
    }

    bool snake_from(const std::string& base, int c, SnakeW* out) {
        const RawTensor* a = get(base + ".alpha");
        if (!a)
            return false;
        std::vector<float> alpha(a->data.begin(), a->data.begin() + c);
        std::vector<float> recip(c);
        for (int i = 0; i < c; ++i)
            recip[i] = 1.f / (alpha[i] + 1e-9f);
        out->c = c;
        out->a = upload(alpha.data(), 1, c);
        out->b = upload(recip.data(), 1, c);
        return true;
    }

    bool upconv_from(const std::string& base, int oc, int ic, int k, int stride, UpConv* out) {
        const RawTensor* w = get(base + ".w");
        const RawTensor* b = get(base + ".b");
        if (!w || !b)
            return false;
        out->oc = oc;
        out->ic = ic;
        out->k = k;
        out->stride = stride;
        out->taps.resize(k);
        // Checkpoint layout is [OC, IC, K]; split into K contiguous [OC, IC]
        // planes the GEMM can read directly.
        std::vector<float> plane((size_t)oc * ic);
        for (int j = 0; j < k; ++j) {
            for (int o = 0; o < oc; ++o) {
                for (int i = 0; i < ic; ++i)
                    plane[(size_t)o * ic + i] = w->data[(size_t)o * ic * k + i * k + j];
            }
            out->taps[j] = upload(plane.data(), oc, ic);
        }
        out->b = upload(b->data.data(), 1, oc);
        return true;
    }

    bool res_unit_from(const std::string& base, int c, int dilation, ResUnit* out) {
        out->dilation = dilation;
        return snake_from(base + ".snake0", c, &out->s0) &&
               dwconv_from(base + ".conv0", c, 7, &out->conv0) &&
               snake_from(base + ".snake1", c, &out->s1) &&
               plane_from(base + ".conv1", c, c, &out->conv1);
    }

    bool build(std::string* err) {
        const int block_ch[4] = {1024, 512, 256, 128};
        const int block_out[4] = {512, 256, 128, 64};
        const int block_stride[4] = {8, 8, 4, 2};

        for (int i = 0; i < kLevels; ++i) {
            const RawTensor* cb = get("vq" + std::to_string(i) + ".codebook");
            if (!cb || cb->data.size() != (size_t)kCodebookSize * kCodebookDim) {
                if (err)
                    *err = "snac: missing vq" + std::to_string(i) + ".codebook";
                return false;
            }
            vq[i].codebook = cb->data;
            if (!plane_from("vq" + std::to_string(i) + ".out_proj", kLatentDim, kCodebookDim,
                            &vq[i].proj))
                return false;
        }

        if (!dwconv_from("dec0", kLatentDim, 7, &dec0))
            return false;
        if (!plane_from("dec1", block_ch[0], kLatentDim, &dec1))
            return false;

        for (int bi = 0; bi < 4; ++bi) {
            const std::string base = "dec" + std::to_string(bi + 2);
            Block& blk = blocks[bi];
            if (!snake_from(base + ".snake", block_ch[bi], &blk.snake))
                return false;
            const int k = 2 * block_stride[bi];
            if (!upconv_from(base + ".upsample", block_out[bi], block_ch[bi], k, block_stride[bi],
                             &blk.up))
                return false;
            for (int ri = 0; ri < 3; ++ri) {
                const int dilation = ri == 0 ? 1 : (ri == 1 ? 3 : 9);
                if (!res_unit_from(base + ".res" + std::to_string(ri), block_out[bi], dilation,
                                   &blk.res[ri]))
                    return false;
            }
        }
        if (!snake_from("dec6.snake", block_out[3], &dec6))
            return false;
        {
            const RawTensor* w = get("dec7.w");
            const RawTensor* b = get("dec7.b");
            if (!w || !b)
                return false;
            dec7_w = upload(w->data.data(), 1, (int)w->data.size());
            dec7_b = upload(b->data.data(), 1, (int)b->data.size());
        }
        return true;
    }

    // ---- decode helpers ----

    // codebook lookup + out_proj: [T_i, 8] -> [T_i, 768]
    TensorPtr level_latent(int level, const std::vector<int>& codes) {
        const int t = (int)codes.size();
        std::vector<float> emb((size_t)t * kCodebookDim);
        for (int i = 0; i < t; ++i) {
            const int code = codes[i];
            const float* row = vq[level].codebook.data() + (size_t)code * kCodebookDim;
            memcpy(emb.data() + (size_t)i * kCodebookDim, row, sizeof(float) * kCodebookDim);
        }
        auto e = upload(emb.data(), t, kCodebookDim);
        auto y = gm(e, vq[level].proj.w);
        cuda::launch_add_bias_rows(dp(y), dpc(vq[level].proj.b), t, kLatentDim);
        return y;
    }

    TensorPtr convT(const UpConv& up, const TensorPtr& x, int t_in) {
        const int t_out = t_in * up.stride;
        auto y = make_dev(t_out, up.oc);
        device_zero(dp(y), (size_t)t_out * up.oc * sizeof(float));
        // PyTorch padding = ceil(stride / 2) (all SNAC strides are even), NOT
        // k / 2: the taps beyond the output length are cropped by the kernel's
        // bounds check.
        const int pad = up.stride / 2;
        for (int j = 0; j < up.k; ++j) {
            auto tap = gm(x, up.taps[j]);  // [t_in, OC]
            cuda::launch_convt_scatter_off(dp(y), dpc(tap), t_in, up.oc, t_out, up.stride, j - pad);
        }
        cuda::launch_add_bias_rows(dp(y), dpc(up.b), t_out, up.oc);
        return y;
    }

    TensorPtr dwconv(const DwConv& c, const TensorPtr& x, int t) {
        auto y = make_dev(t, c.c);
        cuda::launch_dwconv_same(dpc(x), dpc(c.w), dpc(c.b), dp(y), t, c.c, c.k, 1);
        return y;
    }

    TensorPtr res_unit(const ResUnit& r, const TensorPtr& x, int t, int c) {
        auto h = make_dev(t, c);
        device_copy(dp(h), dpc(x), (size_t)t * c * sizeof(float));
        cuda::launch_snake_inplace(dp(h), dpc(r.s0.a), dpc(r.s0.b), t * c, c);
        auto y = make_dev(t, c);
        cuda::launch_dwconv_same(dpc(h), dpc(r.conv0.w), dpc(r.conv0.b), dp(y), t, c, r.conv0.k,
                                 r.dilation);
        cuda::launch_snake_inplace(dp(y), dpc(r.s1.a), dpc(r.s1.b), t * c, c);
        auto z = gm(y, r.conv1.w);
        cuda::launch_add_bias_rows(dp(z), dpc(r.conv1.b), t, c);
        cuda::launch_add_inplace(dp(z), dpc(x), t * c);
        return z;
    }
};

#else

struct SnacDecoder::Impl {
    bool ok = false;
    bool build(std::string*) { return false; }
};

#endif  // USE_CUDA

SnacDecoder::SnacDecoder() : impl_(new Impl) {}
SnacDecoder::~SnacDecoder() {
    delete impl_;
}
SnacDecoder::SnacDecoder(SnacDecoder&&) noexcept = default;
SnacDecoder& SnacDecoder::operator=(SnacDecoder&&) noexcept = default;

bool SnacDecoder::load(const std::string& path, std::string* err) {
#ifndef USE_CUDA
    if (err)
        *err = "snac: built without CUDA";
    return false;
#else
    if (!read_blob(path, &impl_->raw, err))
        return false;
    if (!impl_->build(err))
        return false;
    impl_->raw.clear();  // host copies of the weights are no longer needed
    impl_->ok = true;
    LOG_INFO("SnacDecoder: loaded " + path);
    return true;
#endif
}

bool SnacDecoder::loaded() const {
    return impl_->ok;
}

bool SnacDecoder::decode(const std::vector<int>& c0, const std::vector<int>& c1,
                         const std::vector<int>& c2, std::vector<float>* pcm, std::string* err) {
#ifndef USE_CUDA
    (void)c0;
    (void)c1;
    (void)c2;
    (void)pcm;
    if (err)
        *err = "snac: built without CUDA";
    return false;
#else
    if (!impl_->ok) {
        if (err)
            *err = "snac: decoder not loaded";
        return false;
    }
    const int t0 = (int)c0.size();
    if (t0 == 0 || (int)c1.size() != 2 * t0 || (int)c2.size() != 4 * t0) {
        if (err)
            *err = "snac: code counts must be T, 2T, 4T";
        return false;
    }
    const int t_lat = 4 * t0;
    const std::vector<int>* codes[kLevels] = {&c0, &c1, &c2};

    // Fuse the three RVQ levels at the finest latent rate.
    auto z = make_dev(t_lat, kLatentDim);
    device_zero(dp(z), (size_t)t_lat * kLatentDim * sizeof(float));
    for (int l = 0; l < kLevels; ++l) {
        const int tl = (int)codes[l]->size();
        auto y = impl_->level_latent(l, *codes[l]);
        cuda::launch_repeat_interleave_add(dp(z), dpc(y), tl, kLatentDim, kLevelStride[l]);
    }

    // Decoder stack.
    dump_dev("z", z, t_lat, kLatentDim);
    auto x = impl_->dwconv(impl_->dec0, z, t_lat);
    dump_dev("dec0", x, t_lat, kLatentDim);
    int t = t_lat;
    {
        auto y = gm(x, impl_->dec1.w);
        cuda::launch_add_bias_rows(dp(y), dpc(impl_->dec1.b), t, impl_->dec1.oc);
        x = y;
    }
    dump_dev("dec1", x, t, 1024);
    for (int bi = 0; bi < 4; ++bi) {
        auto& blk = impl_->blocks[bi];
        const int c_in = bi == 0 ? 1024 : (1024 >> bi);
        const int c_out = 512 >> bi;
        cuda::launch_snake_inplace(dp(x), dpc(blk.snake.a), dpc(blk.snake.b), t * c_in, c_in);
        x = impl_->convT(blk.up, x, t);
        t *= blk.up.stride;
        const std::string tag = "blk" + std::to_string(bi) + "_up";
        dump_dev(tag.c_str(), x, t, c_out);
        for (int ri = 0; ri < 3; ++ri)
            x = impl_->res_unit(blk.res[ri], x, t, c_out);
        const std::string tag2 = "blk" + std::to_string(bi);
        dump_dev(tag2.c_str(), x, t, c_out);
        if (cudaGetLastError() != cudaSuccess) {
            if (err)
                *err = "snac: CUDA error in decoder block";
            return false;
        }
    }
    cuda::launch_snake_inplace(dp(x), dpc(impl_->dec6.a), dpc(impl_->dec6.b), t * 64, 64);
    dump_dev("dec6", x, t, 64);
    {
        auto y = make_dev(t, 1);
        cuda::launch_conv1d_small(dpc(x), dpc(impl_->dec7_w), dpc(impl_->dec7_b), dp(y), t, 64, 1,
                                  7);
        dump_dev("pre_tanh", y, t, 1);
        cuda::launch_tanh_inplace(dp(y), t);
        x = y;
    }
    dump_dev("final", x, t, 1);

    cudaStreamSynchronize(nullptr);
    pcm->resize(t);
    cudaError_t e =
        cudaMemcpy(pcm->data(), dpc(x), (size_t)t * sizeof(float), cudaMemcpyDeviceToHost);
    if (e != cudaSuccess) {
        if (err)
            *err = std::string("snac: D2H failed: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
#endif
}

}  // namespace tts
}  // namespace forge
