#pragma once

// ============================================================================
// Audio front-end operators for IndexTTS 2.5 (§TTS).
//
// These are plain CPU routines over interleaved mono float PCM. The reference
// audio is processed once per request (15 s cap), so the CPU path is both
// simple and fast enough; no FFT library dependency is introduced.
//
// All routines mirror the official IndexTTS implementation:
//   - mel_spectrogram: s2mel/modules/audio.py (HTK mel, slaney norm, log clamp)
//   - kaldi fbank:     torchaudio.compliance.kaldi.fbank (80 bins, dither=0)
//   - resample:        linear interpolation (golden-grade, see README in tests)
// ============================================================================

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace forge {
namespace tts {
namespace indextts {

// Read a 16-bit PCM WAV file into mono float [-1,1] and return its sample rate.
bool read_wav(const std::string& path, std::vector<float>& samples, int& sample_rate,
              std::string* err = nullptr);

// Linear-resample mono PCM from src rate to dst rate.
std::vector<float> resample_linear(const float* src, size_t n, int src_rate, int dst_rate);

// Parameters for the s2mel BigVGAN mel spectrogram (22.05 kHz branch).
struct MelParams {
    int n_fft = 1024;
    int win_length = 1024;
    int hop_length = 256;
    int n_mels = 80;
    int sample_rate = 22050;
    float fmin = 0.0f;
    float fmax = 0.0f;  // 0 => Nyquist
};

// HTK mel filterbank, shape [n_mels][n_fft/2+1], slaney-normalized.
std::vector<float> mel_filterbank(const MelParams& p);

// Compute log-mel spectrogram, row-major [n_mels][frames].
// `spec_out` (optional) receives |STFT| of shape [n_fft/2+1][frames].
void mel_spectrogram(const float* audio, size_t n, const MelParams& p,
                     std::vector<float>& mel, int& frames,
                     std::vector<float>* spec_out = nullptr);

// Kaldi-style fbank (80 bins, 16 kHz) that faithfully ports
// torchaudio.compliance.kaldi.fbank with the options the official IndexTTS
// passes (dither=0) and all other defaults (povey window, preemphasis 0.97,
// remove_dc_offset, kaldi mel scale, low_freq=20). Returns row-major
// [frames][80]; `frames` is set.
void kaldi_fbank(const float* audio, size_t n, int sample_rate,
                 int num_mels, std::vector<float>& feat, int& frames);

// SeamlessM4TFeatureExtractor (w2v-bert 2.0) log-mel features:
// 400-sample povey window, 160 hop, 512-point FFT, preemphasis 0.97,
// 80 kaldi mel bins, mel_floor 1.192092955078125e-7, log. `stride=2` stacks
// consecutive frame pairs into 160-dim input features (shape [frames/2,160]).
// This replicates transformers' SeamlessM4TFeatureExtractor.__call__ exactly.
void seamless_m4t_fbank(const float* audio, size_t n, int sample_rate,
                        std::vector<float>& feat, int& frames);

// Stack consecutive 80-dim frames into [frames/2,160] w2v input features.
// attention_mask is 1 for every stack (except a trailing padded stack).
void stack_w2v_features(const float* feat80, int frames,
                        std::vector<float>& stacked, int& stacked_frames,
                        std::vector<int>* attention_mask = nullptr);

}  // namespace indextts
}  // namespace tts
}  // namespace forge
