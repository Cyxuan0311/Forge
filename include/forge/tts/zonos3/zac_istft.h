#pragma once

// Streaming multi-resolution iSTFT -> OLA -> FIR mix -> resample, from
// mtmd_audio_zonos3_synth (llama.cpp). Spectra layout per frame:
// [736+2 logmag|phase for n_fft0] then [2208+2 for n_fft1].
#include <cstdint>
#include <vector>

namespace forge {
namespace tts {
namespace zonos3 {

class ZacIstft {
public:
    // mixer: [fir_kernel, 2] (branch-major), resample: [kernel_len, rs_new].
    bool init(const std::vector<float>& mixer, const std::vector<float>& resample,
              int fir_kernel, int rs_new, int rs_orig);
    void reset();
    // spec: [frames, n_rows], n_rows = (736+2)+(2208+2). Appends PCM to out.
    void push(const float* spec, int frames, std::vector<float>* out);
    void flush(std::vector<float>* out);

private:
    struct Branch {
        int n_fft = 0;
        std::vector<float> ifft_in, ifft_out, ola, env, mix_in;
        int64_t ola_base = 0, mix_avail = 0;
        std::vector<float> win, cos, sin;
    } br[2];
    std::vector<float> mixer_, rs_;
    int fir_ = 0, rs_new_ = 0, rs_orig_ = 0, rs_width_ = 0;
    int64_t n_frames_ = 0, mix_next_ = 0, mix_base_ = 0;
    std::vector<float> rs_buf_;
    int64_t rs_in_ = 0, rs_base_ = 0, rs_block_ = 0;

    void ifft(float* re, int n, float* out);
    void ola_finalize(Branch& b, int64_t pf);
    void mix_emit(std::vector<float>* out);
    void resample(bool flush, std::vector<float>* out);
};

}  // namespace zonos3
}  // namespace tts
}  // namespace forge
