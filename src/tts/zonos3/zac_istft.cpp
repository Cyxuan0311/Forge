#include "forge/tts/zonos3/zac_istft.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace forge {
namespace tts {
namespace zonos3 {

namespace {
// MSVC does not define M_PI unless _USE_MATH_DEFINES is set before <cmath>.
constexpr float kPi = 3.14159265358979323846f;
}  // namespace

bool ZacIstft::init(const std::vector<float>& mixer, const std::vector<float>& resample,
                    int fir_kernel, int rs_new, int rs_orig) {
    fir_ = fir_kernel;
    rs_new_ = rs_new;
    rs_orig_ = rs_orig;
    mixer_ = mixer;
    rs_ = resample;
    rs_width_ = ((int)resample.size() / rs_new - rs_orig) / 2;
    br[0].n_fft = 736;
    br[1].n_fft = 2208;
    for (auto& b : br) {
        int n = b.n_fft;
        b.win.assign(n, 0.f);
        b.cos.assign(n / 2, 0.f);
        b.sin.assign(n / 2, 0.f);
        for (int i = 0; i < n; ++i)
            b.win[i] = 0.5f * (1.f - std::cos(2.f * kPi * i / n));
        for (int i = 0; i < n / 2; ++i) {
            float a = -2.f * kPi * i / n;
            b.cos[i] = std::cos(a);
            b.sin[i] = std::sin(a);
        }
        b.ifft_in.assign((size_t)n * 2, 0.f);
        b.ifft_out.assign((size_t)n * 2, 0.f);
        b.mix_in.assign((fir_ - 1) / 2, 0.f);  // reference: pre-fill with h zeros
        b.mix_avail = (fir_ - 1) / 2;
    }
    reset();
    return true;
}

void ZacIstft::reset() {
    n_frames_ = 0;
    mix_next_ = 0;
    mix_base_ = 0;
    rs_in_ = 0;
    rs_base_ = 0;
    rs_block_ = 0;
    rs_buf_.clear();
    for (auto& b : br) {
        b.ola.clear();
        b.env.clear();
        b.ola_base = 0;
        b.mix_in.assign((fir_ - 1) / 2, 0.f);
        b.mix_avail = (fir_ - 1) / 2;
    }
}

// Direct IDFT (n is not a power of two: 736/2208). Correctness-first.
void ZacIstft::ifft(float* re, int n, float* out) {
    // re holds interleaved real/imag of the full spectrum (length 2n).
    for (int t = 0; t < n; ++t) {
        double acc = 0;
        for (int k = 0; k < n; ++k) {
            float a = 2.f * kPi * t * k / n;
            acc += re[2 * k] * std::cos(a) - re[2 * k + 1] * std::sin(a);
        }
        out[2 * t] = (float)(acc / n);
    }
}

void ZacIstft::ola_finalize(Branch& b, int64_t pf) {
    int pad = b.n_fft / 2;
    int64_t pf_minus = pf - b.ola_base;
    if (pf_minus <= 0)
        return;
    int64_t n = std::min<int64_t>(pf_minus, (int64_t)b.ola.size());
    if (n <= 0)
        return;
    for (int64_t j = 0; j < n; ++j) {
        if (b.ola_base + j < pad)
            continue;
        b.mix_in.push_back(b.env[j] > 1e-11f ? b.ola[j] / b.env[j] : 0.f);
        b.mix_avail++;
    }
    b.ola.erase(b.ola.begin(), b.ola.begin() + n);
    b.env.erase(b.env.begin(), b.env.begin() + n);
    b.ola_base += n;
}

void ZacIstft::resample(bool flush, std::vector<float>* out) {
    const int KL = 2 * rs_width_ + rs_orig_;
    const int64_t total = flush ? ((int64_t)rs_new_ * rs_in_ + rs_orig_ - 1) / rs_orig_ : -1;
    std::vector<float> xw(KL);
    for (;; rs_block_++) {
        const int64_t x0 = (int64_t)rs_block_ * rs_orig_ - rs_width_;
        if (flush ? (int64_t)rs_block_ * rs_new_ >= total : x0 + KL > rs_in_)
            break;
        for (int k = 0; k < KL; ++k) {
            int64_t j = x0 + k;
            xw[k] = (j < 0 || j >= rs_in_) ? 0.f : rs_buf_[(size_t)(j - rs_base_)];
        }
        int64_t n_emit =
            flush ? std::min<int64_t>(rs_new_, total - (int64_t)rs_block_ * rs_new_) : rs_new_;
        for (int64_t i = 0; i < n_emit; ++i) {
            const float* ki = &rs_[(size_t)i * KL];
            float acc = 0;
            for (int k = 0; k < KL; ++k)
                acc += ki[k] * xw[k];
            out->push_back(acc);
        }
    }
    const int64_t keep_from =
        std::min(rs_in_, std::max<int64_t>(0, (int64_t)rs_block_ * rs_orig_ - rs_width_));
    if (keep_from > rs_base_) {
        rs_buf_.erase(rs_buf_.begin(), rs_buf_.begin() + (keep_from - rs_base_));
        rs_base_ = keep_from;
    }
    // rs_in_ is the cumulative absolute input count (reference semantics), do NOT decrement it
}

void ZacIstft::mix_emit(std::vector<float>* out) {
    int64_t avail = std::min(br[0].mix_avail, br[1].mix_avail);
    int64_t m1 = avail - fir_ + 1;
    if (m1 <= mix_next_)
        return;
    size_t n = (size_t)(m1 - mix_next_);
    std::vector<float> y(n, 0.f);
    for (int c = 0; c < 2; ++c) {
        const float* w = &mixer_[(size_t)c * fir_];
        const float* s = br[c].mix_in.data() + (mix_next_ - mix_base_);
        for (int k = 0; k < fir_; ++k)
            for (size_t i = 0; i < n; ++i)
                y[i] += w[k] * s[i + k];
    }
    mix_next_ = m1;
    for (int c = 0; c < 2; ++c)
        br[c].mix_in.erase(br[c].mix_in.begin(), br[c].mix_in.begin() + (mix_next_ - mix_base_));
    mix_base_ = mix_next_;
    rs_buf_.insert(rs_buf_.end(), y.begin(), y.end());
    rs_in_ += (int64_t)n;
    resample(false, out);
}

void ZacIstft::push(const float* spec, int frames, std::vector<float>* out) {
    const int hop = 184;
    const int nrows = (736 + 2) + (2208 + 2);
    const float maxlog = std::log(100.f);
    for (int i = 0; i < 2; ++i) {
        Branch& b = br[i];
        int n = b.n_fft, bins = n / 2 + 1;
        int row0 = i == 0 ? 0 : 736 + 2;
        for (int c = 0; c < frames; ++c) {
            const float* logmag = spec + (size_t)c * nrows + row0;
            const float* phase = logmag + bins;
            for (int k = 0; k < bins; ++k) {
                float a = std::exp(std::min(logmag[k], maxlog));
                b.ifft_in[2 * k] = a * std::cos(phase[k]);
                b.ifft_in[2 * k + 1] = (k == 0 || k == n / 2) ? 0.f : a * std::sin(phase[k]);
            }
            for (int k = 1; k < n - bins + 1; ++k) {
                b.ifft_in[2 * (n - k)] = b.ifft_in[2 * k];
                b.ifft_in[2 * (n - k) + 1] = -b.ifft_in[2 * k + 1];
            }
            ifft(b.ifft_in.data(), n, b.ifft_out.data());
            int64_t t = n_frames_ + c;
            int64_t rel = t * hop - b.ola_base;
            if (rel < 0) { /* position already finalized; skip */
            } else {
                size_t need = (size_t)(rel + n);
                if (b.ola.size() < need) {
                    b.ola.resize(need, 0.f);
                    b.env.resize(need, 0.f);
                }
                float* ola = b.ola.data() + rel;
                float* env = b.env.data() + rel;
                for (int j = 0; j < n; ++j) {
                    ola[j] += b.win[j] * b.ifft_out[2 * j];
                    env[j] += b.win[j] * b.win[j];
                }
            }
        }
    }
    n_frames_ += frames;
    for (auto& b : br)
        ola_finalize(b, n_frames_ * hop);
    mix_emit(out);
}

void ZacIstft::flush(std::vector<float>* out) {
    // Match reference mtmd_audio_zonos3_synth::flush: finalize all remaining OLA,
    // then right-pad the mixer delay line so mix_emit drains to L = n_frames*hop.
    const int h = (fir_ - 1) / 2;
    const int64_t L = (int64_t)n_frames_ * 184;
    for (auto& b : br) {
        ola_finalize(b, b.ola_base + (int64_t)b.ola.size());
        const int64_t keep = h + L - mix_base_;
        b.mix_in.resize((size_t)std::max<int64_t>(0, keep), 0.f);
        b.mix_in.resize((size_t)std::max<int64_t>(0, keep) + h, 0.f);
        b.mix_avail = mix_base_ + keep + h;
    }
    mix_emit(out);
    resample(true, out);
}

}  // namespace zonos3
}  // namespace tts
}  // namespace forge
