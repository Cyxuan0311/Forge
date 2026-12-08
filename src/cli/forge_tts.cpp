/**
 * forge-tts - Text-to-speech CLI.
 *
 * The CLI knows nothing about a specific family: it picks a TtsEngine (via
 * --engine, or inferred from the supplied artifacts), asks it for its default
 * config, applies the flags the user typed, and prints the common TtsResult.
 * Adding a model means adding an engine, not touching this file.
 *
 * Usage:
 *   forge-tts -m qwen3-tts.gguf --mmproj mmproj.gguf -p "你好" -o out.wav
 *   forge-tts -m orpheus-3b-Q4_0.gguf --snac snac_24khz.forge \
 *             -p "Hello there." --voice tara -o out.wav
 *   forge-tts -m orpheus-3b-Q4_0.gguf --snac snac_24khz.forge \
 *             --codes snac_ref_codes.txt -o snac_out.wav     # decoder check
 *   forge-tts -m qwen3-tts.gguf --mmproj mmproj.gguf \
 *             --codes codes.bin -o codec_out.wav             # decoder check
 */

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "forge/logger.h"
#include "forge/tts/tts_engine.h"

namespace {

void print_usage() {
    std::cout << "Usage: forge-tts -m <model.gguf> (-p <text> | --codes <file>) [options]\n"
              << "\n"
              << "Required:\n"
              << "  -m, --model <path>       backbone GGUF (qwen3tts, or llama for Orpheus)\n"
              << "  -p, --prompt <text>      text to synthesize\n"
              << "\n"
              << "Model selection:\n"
              << "      --engine <name>      force an engine (qwen3tts, orpheus, indextts2.5,\n"
              << "                           zonos3, s2pro); inferred from paths when omitted\n"
              << "      --mmproj <path>      qwen3tts codec GGUF\n"
              << "      --snac <path>        orpheus SNAC decoder blob (convert_snac.py)\n"
              << "      --codes <path>       decode a codes file straight through the audio\n"
              << "                           decoder, skipping the backbone (format is\n"
              << "                           engine-specific)\n"
              << "\n"
              << "Utterance:\n"
              << "      --voice <name>       orpheus voice tag, e.g. tara\n"
              << "      --tts-lang <name>    language hint (qwen3tts: chinese; indextts2.5:\n"
              << "                           zh, en, ja, es, ar, ...)\n"
              << "      --tts-speaker <name> qwen3tts speaker token, or 'none' to disable\n"
              << "      --ref-audio <path>   reference WAV for zero-shot cloning\n"
              << "                           (indextts2.5)\n"
              << "      --tokenizer <path>   tokenizer vocabulary; family-specific:\n"
              << "                           - s2pro: HuggingFace tokenizer.json (Qwen3 BPE)\n"
              << "                           - indextts2.5: .tiktoken vocab, e.g.\n"
              << "                             multilingual_zh_ja_yue_char_del.tiktoken\n"
              << "      --text-tokens <ids>  comma-separated pre-tokenized text ids\n"
              << "                           (skips the tokenizer)\n"
              << "  -n, --max-frames <n>     frame cap (unset = the engine's default)\n"
              << "\n"
              << "Sampling (unset = the engine's default):\n"
              << "      --temp <f>           temperature\n"
              << "      --top-k <n>          top-k\n"
              << "      --top-p <f>          nucleus\n"
              << "      --repeat-penalty <f> repetition penalty\n"
              << "      --repeat-last-n <n>  penalty window (<=0 = full history)\n"
              << "      --seed <n>           sampling seed\n"
              << "\n"
              << "Runtime:\n"
              << "  -ngl, --n-gpu-layers <n> backbone layers on GPU (0 = CPU)\n"
              << "  -t, --threads <n>        CPU threads (default: context auto)\n"
              << "  -o, --output <path>      output WAV file (default: out.wav)\n"
              << "  -v, --verbose            increase logging (repeatable)\n"
              << "  -h, --help               this help\n";
}

void write_wav16(const std::string& path, const std::vector<float>& samples, int sample_rate) {
    std::vector<int16_t> pcm(samples.size());
    for (size_t i = 0; i < samples.size(); ++i) {
        float v = samples[i];
        if (v > 1.0f)
            v = 1.0f;
        if (v < -1.0f)
            v = -1.0f;
        pcm[i] = (int16_t)std::lrintf(v * 32767.0f);
    }

    const uint32_t data_bytes = (uint32_t)pcm.size() * sizeof(int16_t);
    const uint32_t byte_rate = (uint32_t)sample_rate * sizeof(int16_t);
    uint8_t hdr[44];
    memcpy(hdr + 0, "RIFF", 4);
    uint32_t riff_size = 36 + data_bytes;
    memcpy(hdr + 4, &riff_size, 4);
    memcpy(hdr + 8, "WAVE", 4);
    memcpy(hdr + 12, "fmt ", 4);
    uint32_t fmt_size = 16;
    memcpy(hdr + 16, &fmt_size, 4);
    uint16_t fmt_pcm = 1, ch = 1;
    memcpy(hdr + 20, &fmt_pcm, 2);
    memcpy(hdr + 22, &ch, 2);
    memcpy(hdr + 24, &sample_rate, 4);
    memcpy(hdr + 28, &byte_rate, 4);
    uint16_t align = sizeof(int16_t), bits = 16;
    memcpy(hdr + 32, &align, 2);
    memcpy(hdr + 34, &bits, 2);
    memcpy(hdr + 36, "data", 4);
    memcpy(hdr + 40, &data_bytes, 4);

    std::ofstream f(path, std::ios::binary);
    if (!f) {
        std::cerr << "Error: cannot open output file: " << path << "\n";
        return;
    }
    f.write((const char*)hdr, sizeof(hdr));
    f.write((const char*)pcm.data(), (std::streamsize)data_bytes);
}

std::string trim_str(const std::string& s) {
    size_t b = s.find_first_not_of(" \t\r\n");
    if (b == std::string::npos)
        return "";
    size_t e = s.find_last_not_of(" \t\r\n");
    return s.substr(b, e - b + 1);
}

// Only the flags the user actually typed; everything else keeps the engine's
// own default for that family.
struct Overrides {
    std::optional<float> temperature, top_p, repeat_penalty;
    std::optional<int> top_k, repeat_last_n, max_frames, n_gpu_layers, threads;
    std::optional<uint64_t> seed;
    std::string voice, language, speaker;
    std::string ref_audio, tokenizer, text_tokens;
    std::string backend;
    std::vector<std::string> family_opts;
    bool speaker_clear = false;
};

void apply_overrides(forge::TtsRunConfig* cfg, const Overrides& ov) {
    auto& sc = cfg->sampling;
    if (ov.temperature)
        sc.temperature = *ov.temperature;
    if (ov.top_k)
        sc.top_k = *ov.top_k;
    if (ov.top_p)
        sc.top_p = *ov.top_p;
    if (ov.repeat_penalty)
        sc.repeat_penalty = *ov.repeat_penalty;
    if (ov.repeat_last_n)
        sc.repeat_last_n = *ov.repeat_last_n;
    if (ov.seed)
        sc.seed = *ov.seed;

    if (ov.max_frames)
        cfg->max_frames = *ov.max_frames;
    if (ov.n_gpu_layers)
        cfg->backbone.n_gpu_layers = *ov.n_gpu_layers;
    if (ov.threads)
        cfg->backbone.threads = *ov.threads;

    if (!ov.voice.empty())
        cfg->voice = ov.voice;
    if (!ov.language.empty())
        cfg->language = ov.language;
    if (ov.speaker_clear) {
        cfg->speaker.clear();
    } else if (!ov.speaker.empty()) {
        cfg->speaker = ov.speaker;
    }
    if (!ov.ref_audio.empty())
        cfg->ref_audio = ov.ref_audio;
    if (!ov.tokenizer.empty())
        cfg->tokenizer_path = ov.tokenizer;
    if (!ov.backend.empty())
        cfg->family_options["backend"] = ov.backend;
    for (const auto& kv : ov.family_opts) {
        size_t eq = kv.find('=');
        if (eq == std::string::npos)
            continue;
        cfg->family_options[kv.substr(0, eq)] = kv.substr(eq + 1);
    }
    if (!ov.text_tokens.empty()) {
        cfg->text_tokens.clear();
        size_t i = 0;
        while (i < ov.text_tokens.size()) {
            size_t j = ov.text_tokens.find(',', i);
            if (j == std::string::npos)
                j = ov.text_tokens.size();
            const std::string part = trim_str(ov.text_tokens.substr(i, j - i));
            if (!part.empty())
                cfg->text_tokens.push_back(std::stoi(part));
            i = j + 1;
        }
    }
}

void print_result(const std::string& engine, const std::string& output, const forge::TtsResult& r) {
    std::cout << "[" << engine << "] " << r.frames << " frames / " << r.tokens << " tokens, "
              << r.samples.size() << " samples (" << r.audio_sec << " s @ " << r.sample_rate
              << " Hz)\n";
    if (r.prefill_rows > 0) {
        std::cout << "  prefill " << r.prefill_rows << " rows in " << r.prefill_ms << " ms\n";
    }
    std::cout << "  decode " << r.decode_ms << " ms";
    if (r.codec_ms > 0.0)
        std::cout << ", codec " << r.codec_ms << " ms";
    std::cout << ", RTF " << r.rtf << " -> " << output << "\n";
}

}  // namespace

int main(int argc, char** argv) {
    forge::TtsPaths paths;
    std::string engine_name, codes_path, prompt, output = "out.wav";
    Overrides ov;
    int verbose = 1;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&](const char* what) -> std::string {
            if (i + 1 >= argc) {
                std::cerr << "Error: " << what << " requires a value\n";
                exit(1);
            }
            return argv[++i];
        };
        if (a == "-m" || a == "--model") {
            paths.model = next("--model");
        } else if (a == "--mmproj") {
            paths.mmproj = next("--mmproj");
        } else if (a == "--snac") {
            paths.codec = next("--snac");
        } else if (a == "--engine") {
            engine_name = next("--engine");
        } else if (a == "--codes") {
            codes_path = next("--codes");
        } else if (a == "--voice") {
            ov.voice = next("--voice");
        } else if (a == "-p" || a == "--prompt") {
            prompt = next("--prompt");
        } else if (a == "-o" || a == "--output") {
            output = next("--output");
        } else if (a == "--tts-lang") {
            ov.language = next("--tts-lang");
        } else if (a == "--tts-speaker") {
            ov.speaker = next("--tts-speaker");
        } else if (a == "--ref-audio") {
            ov.ref_audio = next("--ref-audio");
        } else if (a == "--tokenizer") {
            ov.tokenizer = next("--tokenizer");
        } else if (a == "--text-tokens") {
            ov.text_tokens = next("--text-tokens");
        } else if (a == "--backend") {
            ov.backend = next("--backend");
        } else if (a == "--family-opt") {
            ov.family_opts.push_back(next("--family-opt"));
        } else if (a == "--temp") {
            ov.temperature = std::stof(next("--temp"));
        } else if (a == "--top-k") {
            ov.top_k = std::stoi(next("--top-k"));
        } else if (a == "--top-p") {
            ov.top_p = std::stof(next("--top-p"));
        } else if (a == "--repeat-penalty") {
            ov.repeat_penalty = std::stof(next("--repeat-penalty"));
        } else if (a == "--repeat-last-n") {
            ov.repeat_last_n = std::stoi(next("--repeat-last-n"));
        } else if (a == "--seed") {
            ov.seed = std::stoull(next("--seed"));
        } else if (a == "-n" || a == "--max-frames") {
            ov.max_frames = std::stoi(next("--max-frames"));
        } else if (a == "-ngl" || a == "--n-gpu-layers") {
            ov.n_gpu_layers = std::stoi(next("--n-gpu-layers"));
        } else if (a == "-t" || a == "--threads") {
            ov.threads = std::stoi(next("--threads"));
        } else if (a == "-v" || a == "--verbose") {
            ++verbose;
        } else if (a == "-h" || a == "--help") {
            print_usage();
            return 0;
        } else {
            std::cerr << "Error: unknown argument '" << a << "'\n";
            print_usage();
            return 1;
        }
    }

    if (paths.model.empty()) {
        std::cerr << "Error: -m/--model is required\n";
        print_usage();
        return 1;
    }
    if (codes_path.empty() && trim_str(prompt).empty() && ov.text_tokens.empty()) {
        std::cerr << "Error: -p/--prompt is required (or --codes <file>, --text-tokens <ids>)\n";
        print_usage();
        return 1;
    }
    if (ov.speaker == "none")
        ov.speaker_clear = true;

    forge::Logger::instance().set_level(
        static_cast<forge::LogLevel>(std::min<int>(verbose + 1, (int)forge::LogLevel::TRACE)));

    // ---- Engine selection ---------------------------------------------------
    std::unique_ptr<forge::TtsEngine> engine;
    std::string err;
    if (!engine_name.empty()) {
        engine = forge::TtsEngineRegistry::instance().create(engine_name);
        if (!engine) {
            std::cerr << "Error: unknown --engine '" << engine_name << "' (available:";
            for (const auto& n : forge::TtsEngineRegistry::instance().names()) {
                std::cerr << " " << n;
            }
            std::cerr << ")\n";
            return 1;
        }
    } else {
        engine = forge::detect_tts_engine(paths, &err);
        if (!engine) {
            std::cerr << "Error: " << err << "\n";
            return 1;
        }
    }

    forge::TtsRunConfig cfg = engine->default_config();
    apply_overrides(&cfg, ov);

    // ---- Load ---------------------------------------------------------------
    const auto t0 = std::chrono::high_resolution_clock::now();
    if (!engine->load(paths, cfg, &err)) {
        std::cerr << "Error: " << err << "\n";
        return 1;
    }
    const auto t1 = std::chrono::high_resolution_clock::now();
    std::cout << "[" << engine->name() << "] loaded in "
              << std::chrono::duration<double, std::milli>(t1 - t0).count() << " ms\n";

    // ---- Run ----------------------------------------------------------------
    forge::TtsResult res;
    if (!codes_path.empty()) {
        if (!engine->decode_codes_file(codes_path, &res, &err)) {
            std::cerr << "Error: " << err << "\n";
            return 1;
        }
        write_wav16(output, res.samples, res.sample_rate);
        print_result(engine->name(), output, res);
        return 0;
    }

    if (!engine->synthesize(prompt, &res, &err)) {
        std::cerr << "Error: " << err << "\n";
        return 1;
    }
    write_wav16(output, res.samples, res.sample_rate);
    print_result(engine->name(), output, res);
    if (res.frames == 0) {
        std::cerr << "Warning: no audio frames decoded\n";
        return 2;
    }
    return 0;
}
