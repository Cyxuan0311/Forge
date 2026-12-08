#include "forge/tts/indextts/index_tts_audio.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>

namespace forge {
namespace tts {
namespace indextts {

namespace {

constexpr float kPi = 3.14159265358979323846f;

// In-place iterative radix-2 Cooley-Tukey FFT. n must be a power of two.
// real/imag are length-n arrays. invert=false => forward (negative exponent).
void fft_radix2(float* re, float* im, int n, bool invert) {
    // bit-reversal permutation
    for (int i = 1, j = 0; i < n; ++i) {
        int bit = n >> 1;
        for (; j & bit; bit >>= 1)
            j ^= bit;
        j ^= bit;
        if (i < j) {
            std::swap(re[i], re[j]);
            std::swap(im[i], im[j]);
        }
    }
    for (int len = 2; len <= n; len <<= 1) {
        const float ang = 2.0f * kPi / len * (invert ? 1.0f : -1.0f);
        const float wlen_re = std::cos(ang), wlen_im = std::sin(ang);
        for (int i = 0; i < n; i += len) {
            float w_re = 1.0f, w_im = 0.0f;
            for (int j = 0; j < len / 2; ++j) {
                const int a = i + j, b = a + len / 2;
                const float vr = re[b] * w_re - im[b] * w_im;
                const float vi = re[b] * w_im + im[b] * w_re;
                re[b] = re[a] - vr;
                im[b] = im[a] - vi;
                re[a] += vr;
                im[a] += vi;
                const float nw_re = w_re * wlen_re - w_im * wlen_im;
                w_im = w_re * wlen_im + w_im * wlen_re;
                w_re = nw_re;
            }
        }
    }
    if (invert) {
        for (int i = 0; i < n; ++i) {
            re[i] /= n;
            im[i] /= n;
        }
    }
}

inline float hz_to_mel(float hz) {
    return 2595.0f * std::log10(1.0f + hz / 700.0f);
}

inline float mel_to_hz(float m) {
    return 700.0f * (std::pow(10.0f, m / 2595.0f) - 1.0f);
}

// Kaldi mel scale (NOT the HTK 2595*log10 formula): 1127 * ln(1 + f / 700).
inline double kaldi_mel_scale(double f) {
    return 1127.0 * std::log(1.0 + f / 700.0);
}

}  // namespace

bool read_wav(const std::string& path, std::vector<float>& samples, int& sample_rate,
              std::string* err) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) {
        if (err)
            *err = "cannot open wav: " + path;
        return false;
    }
    char riff[4], wave[4];
    uint32_t chunk_size = 0, fmt_size = 0;
    uint16_t audio_fmt = 0, channels = 0, bits = 0;
    uint32_t rate = 0, byte_rate = 0;
    uint16_t block_align = 0;
    bool have_fmt = false, have_data = false;
    long data_off = 0;
    uint32_t data_size = 0;

    auto rd16 = [&](uint16_t& v) {
        unsigned char b[2];
        if (std::fread(b, 1, 2, f) != 2)
            return false;
        v = (uint16_t)(b[0] | (b[1] << 8));
        return true;
    };
    auto rd32 = [&](uint32_t& v) {
        unsigned char b[4];
        if (std::fread(b, 1, 4, f) != 4)
            return false;
        v = (uint32_t)(b[0] | (b[1] << 8) | (b[2] << 16) | ((uint32_t)b[3] << 24));
        return true;
    };

    if (std::fread(riff, 1, 4, f) != 4 || std::memcmp(riff, "RIFF", 4) != 0)
        goto fail;
    if (!rd32(chunk_size))
        goto fail;
    if (std::fread(wave, 1, 4, f) != 4 || std::memcmp(wave, "WAVE", 4) != 0)
        goto fail;
    while (true) {
        char cid[4];
        uint32_t sz = 0;
        if (std::fread(cid, 1, 4, f) != 4)
            break;
        if (!rd32(sz))
            break;
        long pos = std::ftell(f);
        if (std::memcmp(cid, "fmt ", 4) == 0) {
            if (!rd16(audio_fmt) || !rd16(channels) || !rd32(rate) || !rd32(byte_rate) ||
                !rd16(block_align) || !rd16(bits))
                goto fail;
            fmt_size = sz;
            have_fmt = true;
        } else if (std::memcmp(cid, "data", 4) == 0) {
            data_off = pos;
            data_size = sz;
            have_data = true;
        }
        std::fseek(f, pos + sz + (sz & 1), SEEK_SET);
    }
    if (!have_fmt || !have_data || channels == 0 || bits == 0)
        goto fail;
    if (audio_fmt != 1) {
        if (err)
            *err = "unsupported wav format (only PCM)";
        goto fail;
    }
    {
        std::fseek(f, data_off, SEEK_SET);
        const size_t n_samples = data_size / (bits / 8);
        std::vector<unsigned char> raw(data_size);
        if (std::fread(raw.data(), 1, data_size, f) != data_size)
            goto fail;
        const size_t frames = n_samples / channels;
        samples.assign(frames, 0.0f);
        if (bits == 16) {
            const int16_t* p = reinterpret_cast<const int16_t*>(raw.data());
            for (size_t i = 0; i < frames; ++i) {
                float s = 0.0f;
                for (size_t c = 0; c < channels; ++c)
                    s += static_cast<float>(p[i * channels + c]);
                samples[i] = s / (channels * 32768.0f);
            }
        } else if (bits == 32) {
            const int32_t* p = reinterpret_cast<const int32_t*>(raw.data());
            for (size_t i = 0; i < frames; ++i) {
                float s = 0.0f;
                for (size_t c = 0; c < channels; ++c)
                    s += static_cast<float>(p[i * channels + c]);
                samples[i] = s / (channels * 2147483648.0f);
            }
        } else if (bits == 8) {
            for (size_t i = 0; i < frames; ++i) {
                float s = 0.0f;
                for (size_t c = 0; c < channels; ++c)
                    s += (static_cast<float>(raw[i * channels + c]) - 128.0f);
                samples[i] = s / (channels * 128.0f);
            }
        } else {
            if (err)
                *err = "unsupported bit depth";
            goto fail;
        }
    }
    sample_rate = static_cast<int>(rate);
    std::fclose(f);
    return true;
fail:
    std::fclose(f);
    if (err)
        *err = "malformed wav: " + path;
    return false;
}

std::vector<float> resample_linear(const float* src, size_t n, int src_rate, int dst_rate) {
    if (n == 0 || src_rate == dst_rate)
        return std::vector<float>(src, src + n);
    const size_t out_n = static_cast<size_t>(static_cast<double>(n) * dst_rate / src_rate);
    if (out_n == 0)
        return {};
    // Matches the golden generator: np.interp(np.linspace(0, n-1, out_n), arange(n), src)
    const double span = static_cast<double>(n - 1);
    std::vector<float> out(out_n);
    for (size_t i = 0; i < out_n; ++i) {
        const double pos =
            out_n > 1 ? span * static_cast<double>(i) / static_cast<double>(out_n - 1) : 0.0;
        const size_t i0 = static_cast<size_t>(pos);
        const size_t i1 = std::min(i0 + 1, n - 1);
        const float frac = static_cast<float>(pos - i0);
        out[i] = src[i0] * (1.0f - frac) + src[i1] * frac;
    }
    return out;
}

std::vector<float> mel_filterbank(const MelParams& p) {
    const float fmax = p.fmax > 0.0f ? p.fmax : static_cast<float>(p.sample_rate) / 2.0f;
    const int n_freqs = p.n_fft / 2 + 1;
    std::vector<float> fb(static_cast<size_t>(p.n_mels) * n_freqs, 0.0f);
    const float mel_min = hz_to_mel(p.fmin), mel_max = hz_to_mel(fmax);
    std::vector<float> mel_pts(static_cast<size_t>(p.n_mels) + 2);
    for (int i = 0; i < p.n_mels + 2; ++i)
        mel_pts[i] = mel_min + (mel_max - mel_min) * i / (p.n_mels + 1);
    std::vector<int> bins(static_cast<size_t>(p.n_mels) + 2);
    std::vector<float> hz(static_cast<size_t>(p.n_mels) + 2);
    for (int i = 0; i < p.n_mels + 2; ++i) {
        hz[i] = mel_to_hz(mel_pts[i]);
        bins[i] = static_cast<int>(std::floor((p.n_fft + 1) * hz[i] / p.sample_rate));
    }
    for (int i = 0; i < p.n_mels; ++i) {
        const int left = bins[i], center = bins[i + 1], right = bins[i + 2];
        float* row = &fb[static_cast<size_t>(i) * n_freqs];
        if (center > left) {
            for (int k = left; k < center; ++k)
                row[k] = static_cast<float>(k - left) / (center - left);
        }
        if (right > center) {
            for (int k = center; k < right; ++k)
                row[k] = static_cast<float>(right - k) / (right - center);
        }
        // slaney normalization (librosa mel norm)
        const float enorm = 2.0f / (hz[i + 2] - hz[i]);
        for (int k = 0; k < n_freqs; ++k)
            row[k] *= enorm;
    }
    return fb;
}

void mel_spectrogram(const float* audio, size_t n, const MelParams& p, std::vector<float>& mel,
                     int& frames, std::vector<float>* spec_out) {
    const int n_fft = p.n_fft;
    const int hop = p.hop_length;
    const int win = p.win_length;
    const int pad = (n_fft - hop) / 2;

    // reflect pad (torch style, requires pad < n)
    std::vector<float> y;
    y.reserve(n + 2 * pad);
    if (n > 0 && static_cast<size_t>(pad) < n) {
        for (int i = pad; i > 0; --i)
            y.push_back(audio[i]);
        y.insert(y.end(), audio, audio + n);
        for (int i = 1; i <= pad; ++i)
            y.push_back(audio[n - 1 - i]);
    } else {
        y.assign(audio, audio + n);
    }

    // Hann window, periodic=True (torch.hann_window default)
    std::vector<float> window(static_cast<size_t>(win));
    for (int i = 0; i < win; ++i) {
        if (win <= 1) {
            window[i] = 1.0f;
        } else {
            window[i] = 0.5f * (1.0f - std::cos(2.0f * kPi * i / win));
        }
    }

    frames = 0;
    if (static_cast<int>(y.size()) >= win) {
        frames = 1 + (static_cast<int>(y.size()) - win) / hop;
    }
    const int n_freqs = n_fft / 2 + 1;
    const std::vector<float> fb = mel_filterbank(p);
    mel.assign(static_cast<size_t>(p.n_mels) * frames, 0.0f);
    std::vector<float> spec;
    if (spec_out)
        spec.assign(static_cast<size_t>(n_freqs) * frames, 0.0f);

    std::vector<float> re(static_cast<size_t>(n_fft)), im(static_cast<size_t>(n_fft));
    std::vector<float> mag(static_cast<size_t>(n_freqs));
    for (int f = 0; f < frames; ++f) {
        const int start = f * hop;
        std::fill(re.begin(), re.end(), 0.0f);
        std::fill(im.begin(), im.end(), 0.0f);
        for (int i = 0; i < win; ++i) {
            const int idx = start + i;
            if (idx >= 0 && idx < static_cast<int>(y.size()))
                re[i] = y[idx] * window[i];
        }
        fft_radix2(re.data(), im.data(), n_fft, false);
        for (int k = 0; k < n_freqs; ++k)
            mag[k] = std::sqrt(re[k] * re[k] + im[k] * im[k] + 1e-9f);
        for (int m = 0; m < p.n_mels; ++m) {
            const float* row = &fb[static_cast<size_t>(m) * n_freqs];
            float s = 0.0f;
            for (int k = 0; k < n_freqs; ++k)
                s += row[k] * mag[k];
            mel[static_cast<size_t>(m) * frames + f] = std::log(std::max(s, 1e-5f));
        }
        if (spec_out) {
            for (int k = 0; k < n_freqs; ++k)
                (*spec_out)[static_cast<size_t>(k) * frames + f] = mag[k];
        }
    }
}

void kaldi_fbank(const float* audio, size_t n, int sample_rate, int num_mels,
                 std::vector<float>& feat, int& frames) {
    // Faithful port of torchaudio.compliance.kaldi.fbank (v2.5.0) with the
    // options the official IndexTTS passes (num_mel_bins=80, dither=0,
    // sample_frequency=16000) and all other parameters default:
    //   povey window (hann periodic=False ^0.85), 25 ms / 10 ms,
    //   preemphasis 0.97, remove_dc_offset, snip_edges=True,
    //   round_to_power_of_two=True, use_power=True, use_log_fbank=True,
    //   low_freq=20 Hz, high_freq=0 -> Nyquist, kaldi mel scale (1127 ln),
    //   no slaney normalization, Nyquist bin excluded (zero-weight column).
    const int shift = static_cast<int>(sample_rate * 0.010);  // 10 ms
    const int win = static_cast<int>(sample_rate * 0.025);    // 25 ms
    int padded = 1;
    while (padded < win)
        padded <<= 1;

    frames = 0;
    if (static_cast<int>(n) >= win)
        frames = 1 + (static_cast<int>(n) - win) / shift;
    feat.assign(static_cast<size_t>(frames) * num_mels, 0.0f);
    if (frames == 0)
        return;

    // Kaldi mel filterbank, shape [num_mels][padded/2 + 1] where the last
    // (Nyquist) column is zero — kaldi builds banks over padded/2 bins only.
    const int num_fft_bins = padded / 2;
    const double bin_width = static_cast<double>(sample_rate) / padded;
    const double mel_low = kaldi_mel_scale(20.0);
    const double mel_high = kaldi_mel_scale(0.5 * sample_rate);
    const double mel_delta = (mel_high - mel_low) / (num_mels + 1);
    std::vector<double> mel_of_bin(static_cast<size_t>(num_fft_bins));
    for (int k = 0; k < num_fft_bins; ++k)
        mel_of_bin[k] = kaldi_mel_scale(bin_width * k);
    std::vector<float> fb(static_cast<size_t>(num_mels) * (num_fft_bins + 1), 0.0f);
    for (int b = 0; b < num_mels; ++b) {
        const double left = mel_low + b * mel_delta;
        const double center = mel_low + (b + 1.0) * mel_delta;
        const double right = mel_low + (b + 2.0) * mel_delta;
        float* row = &fb[static_cast<size_t>(b) * (num_fft_bins + 1)];
        for (int k = 0; k < num_fft_bins; ++k) {
            const double m = mel_of_bin[k];
            const double up = (m - left) / (center - left);
            const double down = (right - m) / (right - center);
            row[k] = static_cast<float>(std::max(0.0, std::min(up, down)));
        }
    }

    // Povey window: hann(periodic=False)^0.85
    std::vector<float> window(static_cast<size_t>(win));
    for (int i = 0; i < win; ++i)
        window[i] =
            static_cast<float>(std::pow(0.5 * (1.0 - std::cos(2.0 * kPi * i / (win - 1))), 0.85));

    std::vector<float> re(static_cast<size_t>(padded), 0.0f);
    std::vector<float> im(static_cast<size_t>(padded), 0.0f);
    constexpr float kEps = 1.1920928955078125e-07f;  // float epsilon (kaldi clamp)

    for (int f = 0; f < frames; ++f) {
        const float* src = audio + static_cast<size_t>(f) * shift;
        // remove_dc_offset: subtract per-frame mean
        float mean = 0.0f;
        for (int i = 0; i < win; ++i)
            mean += src[i];
        mean /= win;
        // preemphasis 0.97 with replicate boundary: x[i] -= 0.97 * x[max(0,i-1)]
        for (int i = win - 1; i >= 1; --i)
            re[i] = (src[i] - mean) - 0.97f * (src[i - 1] - mean);
        re[0] = (src[0] - mean) * (1.0f - 0.97f);
        for (int i = 0; i < win; ++i)
            re[i] *= window[i];
        // Zero-pad the FFT buffers to padded_window_size. Without clearing the
        // tail of `re`, output bins from the previous frame feed back into the
        // next FFT and grow without bound (torchaudio's fbank zero-pads).
        std::fill(re.begin() + win, re.end(), 0.0f);
        std::fill(im.begin(), im.end(), 0.0f);
        fft_radix2(re.data(), im.data(), padded, false);
        // power spectrum -> mel -> log with float-eps clamp
        float* out = &feat[static_cast<size_t>(f) * num_mels];
        for (int m = 0; m < num_mels; ++m) {
            const float* row = &fb[static_cast<size_t>(m) * (num_fft_bins + 1)];
            float s = 0.0f;
            for (int k = 0; k < num_fft_bins; ++k) {
                const float p = re[k] * re[k] + im[k] * im[k];
                s += row[k] * p;
            }
            out[m] = std::log(std::max(s, kEps));
        }
    }
    // Official IndexTTS applies this after fbank: feat - feat.mean(dim=0)
    for (int m = 0; m < num_mels; ++m) {
        float mean = 0.0f;
        for (int f = 0; f < frames; ++f)
            mean += feat[static_cast<size_t>(f) * num_mels + m];
        mean /= frames;
        for (int f = 0; f < frames; ++f)
            feat[static_cast<size_t>(f) * num_mels + m] -= mean;
    }
}

// ---- SeamlessM4T (w2v-bert 2.0) feature extractor --------------------------
namespace {

inline float hz_to_mel_kaldi(float hz) {
    return 1127.0f * std::log(1.0f + hz / 700.0f);
}
inline float mel_to_hz_kaldi(float m) {
    return 700.0f * (std::exp(m / 1127.0f) - 1.0f);
}

// Kaldi mel filterbank, triangularized in mel space, norm=None.
// Returns [n_freq=257][n_mels=80] row-major.
std::vector<float> kaldi_mel_filters(int n_freq, int n_mels, float sr, float fmin, float fmax) {
    std::vector<float> fb(static_cast<size_t>(n_freq) * n_mels, 0.0f);
    const float mmin = hz_to_mel_kaldi(fmin), mmax = hz_to_mel_kaldi(fmax);
    std::vector<float> mel_pts(static_cast<size_t>(n_mels) + 2);
    for (int i = 0; i < n_mels + 2; ++i)
        mel_pts[i] = mmin + (mmax - mmin) * i / (n_mels + 1);
    // FFT bin frequencies converted to mel space
    const float bin_hz = sr / 512.0f;  // fft_length=512 => bin width
    std::vector<float> fft_mel(static_cast<size_t>(n_freq));
    for (int k = 0; k < n_freq; ++k)
        fft_mel[k] = hz_to_mel_kaldi(k * bin_hz);
    for (int i = 0; i < n_mels; ++i) {
        const float l = mel_pts[i], c = mel_pts[i + 1], r = mel_pts[i + 2];
        float* row = &fb[static_cast<size_t>(i)];  // column-major [freq][mel]
        for (int k = 0; k < n_freq; ++k) {
            const float m = fft_mel[k];
            float v = 0.0f;
            if (m > l && m <= c)
                v = (m - l) / (c - l);
            else if (m > c && m < r)
                v = (r - m) / (r - c);
            row[static_cast<size_t>(k) * n_mels] = v;
        }
    }
    return fb;  // [freq][mel]
}

// Povey window (transformers audio_utils.window_function "povey", periodic=False).
std::vector<float> povey_window(int n) {
    std::vector<float> w(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        const double x = 2.0 * kPi * i / (n - 1);
        const double raw = 0.5 - 0.5 * std::cos(x);
        w[i] = static_cast<float>(std::pow(raw, 0.85));
    }
    return w;
}

}  // namespace

void seamless_m4t_fbank(const float* audio, size_t n, int sr, std::vector<float>& feat,
                        int& frames) {
    const int frame_len = 400, hop = 160, fft_n = 512, n_mels = 80, n_freq = 257;
    // Official multiplies waveform by 2^15 (kaldi compliance); mel_floor is in
    // that scale. We keep float but scale accordingly.
    const float scale = 32768.0f;
    std::vector<float> x(static_cast<size_t>(n));
    for (size_t i = 0; i < n; ++i)
        x[i] = audio[i] * scale;
    // remove_dc_offset: subtract per-frame mean (applied per frame below)

    frames = 0;
    if (n >= static_cast<size_t>(frame_len))
        frames = 1 + (static_cast<int>(n) - frame_len) / hop;
    feat.assign(static_cast<size_t>(frames) * n_mels, 0.0f);
    const std::vector<float> fb = kaldi_mel_filters(n_freq, n_mels, static_cast<float>(sr), 20.0f,
                                                    static_cast<float>(sr) / 2.0f);

    const std::vector<float> win = povey_window(frame_len);
    // mel_floor is applied directly in the scaled (2^15) domain, as in HF.
    const float mel_floor = 1.192092955078125e-7f;

    std::vector<float> re(static_cast<size_t>(fft_n)), im(static_cast<size_t>(fft_n));
    std::vector<float> power(static_cast<size_t>(n_freq));
    for (int f = 0; f < frames; ++f) {
        const int start = f * hop;
        // per-frame DC removal + preemphasis 0.97
        float dc = 0.0f;
        for (int i = 0; i < frame_len; ++i)
            dc += x[start + i];
        dc /= frame_len;
        std::fill(re.begin(), re.end(), 0.0f);
        std::fill(im.begin(), im.end(), 0.0f);
        float prev = x[start] - dc;
        for (int i = 0; i < frame_len; ++i) {
            const float cur = x[start + i] - dc;
            const float emph = (i == 0) ? cur : (cur - 0.97f * prev);
            prev = cur;
            re[i] = emph * win[i];
        }
        fft_radix2(re.data(), im.data(), fft_n, false);
        for (int k = 0; k < n_freq; ++k)
            power[k] = re[k] * re[k] + im[k] * im[k];
        for (int m = 0; m < n_mels; ++m) {
            const float* col = &fb[static_cast<size_t>(m)];
            float s = 0.0f;
            for (int k = 0; k < n_freq; ++k)
                s += col[static_cast<size_t>(k) * n_mels] * power[k];
            feat[static_cast<size_t>(f) * n_mels + m] = std::log(std::max(s, mel_floor));
        }
    }
    // SeamlessM4TFeatureExtractor default do_normalize_per_mel_bins=True:
    // (x - mean) / sqrt(var(ddof=1) + 1e-7), per mel bin over time.
    if (frames > 1) {
        for (int m = 0; m < n_mels; ++m) {
            double sum = 0.0;
            for (int f = 0; f < frames; ++f)
                sum += feat[static_cast<size_t>(f) * n_mels + m];
            const float mean = static_cast<float>(sum / frames);
            double var = 0.0;
            for (int f = 0; f < frames; ++f) {
                const float d = feat[static_cast<size_t>(f) * n_mels + m] - mean;
                var += d * d;
            }
            const float inv = 1.0f / std::sqrt(static_cast<float>(var / (frames - 1)) + 1e-7f);
            for (int f = 0; f < frames; ++f)
                feat[static_cast<size_t>(f) * n_mels + m] =
                    (feat[static_cast<size_t>(f) * n_mels + m] - mean) * inv;
        }
    }
}

void stack_w2v_features(const float* feat80, int frames, std::vector<float>& stacked,
                        int& stacked_frames, std::vector<int>* attention_mask) {
    // SeamlessM4TFeatureExtractor pads the *feature array* to
    // pad_to_multiple_of=2 with padding_value=1.0 before the stride=2 stacking.
    // The resulting final stack therefore has its second half filled with 1.0
    // and carries attention_mask=0. Without this the engine produces one fewer
    // w2v frame than the official pipeline (67 vs 68 for a 1.36 s prompt).
    const bool needs_pad = (frames % 2) != 0;
    stacked_frames = (frames + (needs_pad ? 1 : 0)) / 2;
    stacked.assign(static_cast<size_t>(stacked_frames) * 160, 1.0f);
    if (attention_mask) {
        attention_mask->assign(static_cast<size_t>(stacked_frames), 1);
        if (needs_pad)
            (*attention_mask)[stacked_frames - 1] = 0;
    }
    for (int s = 0; s < stacked_frames; ++s) {
        const int i0 = 2 * s;
        const int i1 = i0 + 1;
        if (i0 < frames)
            std::memcpy(&stacked[static_cast<size_t>(s) * 160],
                        &feat80[static_cast<size_t>(i0) * 80], 80 * sizeof(float));
        if (i1 < frames)
            std::memcpy(&stacked[static_cast<size_t>(s) * 160 + 80],
                        &feat80[static_cast<size_t>(i1) * 80], 80 * sizeof(float));
    }
}

}  // namespace indextts
}  // namespace tts
}  // namespace forge
