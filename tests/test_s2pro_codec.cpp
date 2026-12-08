// Codec alignment test for Fish Speech S2 Pro. Loads the GGUF, decodes a fixed
// codes blob and compares against golden dumps produced by the reference
// s2.cpp. This is a manual/alignment tool (not part of the default ctest set).
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "forge/gguf_model.h"
#include "forge/tts/s2pro/s2pro_codec.h"
#include "forge/tts/s2pro/s2pro_config.h"

int main(int argc, char** argv) {
    std::string model_path = argc > 1 ? argv[1] : "/mnt/g/AI/s2-pro-gguf/s2-pro-q2_k.gguf";
    std::string codes_path = argc > 2 ? argv[2] : "/tmp/s2_codes.bin";

    forge::GgufModel model;
    if (!model.load(model_path)) {
        std::fprintf(stderr, "load failed\n");
        return 1;
    }
    auto cfg = forge::tts::s2pro::S2ProConfig::from(model);
    std::fprintf(stderr, "cfg: dim=%d layers=%d latent=%d ncb=%d residual=%d sr=%d\n",
                 cfg.embedding_length, cfg.block_count, cfg.latent_dim, cfg.num_codebooks,
                 cfg.quantizer_residual_codebooks, cfg.sample_rate);

    forge::tts::s2pro::S2ProCodec codec;
    std::string err;
    if (!codec.load(model, cfg, &err)) {
        std::fprintf(stderr, "codec load: %s\n", err.c_str());
        return 1;
    }

    FILE* f = std::fopen(codes_path.c_str(), "rb");
    if (!f) {
        std::fprintf(stderr, "no codes file\n");
        return 1;
    }
    int ncb = cfg.num_codebooks;
    // read frames from file size
    std::fseek(f, 0, SEEK_END);
    long bytes = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    int nf = (int)(bytes / sizeof(int32_t) / ncb);
    std::vector<int32_t> codes((size_t)ncb * nf);
    if (std::fread(codes.data(), sizeof(int32_t), codes.size(), f) != codes.size()) {
        std::fclose(f);
        return 1;
    }
    std::fclose(f);

    std::vector<float> audio;
    if (!codec.decode(codes.data(), nf, &audio, &err)) {
        std::fprintf(stderr, "decode: %s\n", err.c_str());
        return 1;
    }
    std::fprintf(stderr, "decoded %zu samples from %d frames\n", audio.size(), nf);

    const char* gold = "/tmp/zr_s2_audio.bin";
    FILE* gf = std::fopen(gold, "rb");
    if (gf) {
        std::vector<float> ga(audio.size());
        size_t got = std::fread(ga.data(), sizeof(float), ga.size(), gf);
        std::fclose(gf);
        if (got == audio.size()) {
            double sa = 0, sb = 0, sab = 0, da = 0, db = 0;
            float mx = 0;
            for (size_t i = 0; i < audio.size(); ++i) {
                sa += audio[i];
                sb += ga[i];
                sab += (double)audio[i] * ga[i];
                da += (double)audio[i] * audio[i];
                db += (double)ga[i] * ga[i];
                mx = std::max(mx, std::fabs(audio[i] - ga[i]));
            }
            double n = (double)audio.size();
            double corr = (n * sab - sa * sb) / std::sqrt((n * da - sa * sa) * (n * db - sb * sb));
            std::fprintf(stderr, "AUDIO corr=%.7f maxdiff=%.6f\n", corr, mx);
        }
    }
    FILE* of = std::fopen("/tmp/zmy_cpp_audio.bin", "wb");
    std::fwrite(audio.data(), sizeof(float), audio.size(), of);
    std::fclose(of);
    return 0;
}
