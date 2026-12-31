/**
 * Forge Bench - llama-bench compatible benchmark tool
 *
 * Mirrors llama.cpp/tools/llama-bench:
 *   - same command line parameters (-m, -p, -n, -pg, -r, -b, -ub, -t, -ngl,
 *     -ctk/-ctv, -d, -o, --no-warmup, --progress, --delay, ...)
 *   - same defaults (p=512, n=128, b=2048, ub=512, r=5, ngl=-1, f16 KV)
 *   - same synthetic random-token workload and warmup / repetition / device
 *     synchronisation rules, so Forge and llama.cpp results are comparable
 *     under identical arguments
 *   - same JSON schema (n_prompt, n_gen, samples_ns, samples_ts, ...) so
 *     report tools can parse both binaries with one code path
 *
 * Usage:
 *   forge-bench -m model.gguf -p 512 -n 128 -r 5
 *   forge-bench -m model.gguf -p 1,4,16,64,128,256 -n 0 -o json
 */

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <iostream>
#include <memory>
#include <numeric>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>

#include "forge/arch_registry.h"
#include "forge/cli_common_args.h"
#include "forge/context.h"
#include "forge/engine.h"
#include "forge/engines/transformer_engine.h"
#include "forge/gguf_model.h"
#include "forge/inference/forward_request.h"
#include "forge/kv_cache_dtype.h"
#include "forge/logger.h"
#include "forge/model.h"
#include "forge/model_loader.h"
#include "forge/ninf_model.h"
#include "forge/tensor.h"
#include "forge/threads.h"
#include "forge/types.h"

#ifdef USE_CUDA
#    include <cuda_runtime.h>
#endif

using namespace forge;

namespace {

// ============================================================================
// Engine / loader registration (same as forge-cli)
// ============================================================================

void ensure_engines_registered() {
    (void)forge::_arch_registrations_linked;
    (void)EngineRegistry::instance().registered_archs();
}

void ensure_loaders_registered() {
    static bool registered = false;
    if (registered)
        return;
    registered = true;
    auto& reg = ModelLoaderRegistry::instance();
    reg.register_loader(
        "ninf", []() -> std::unique_ptr<ModelLoader> { return std::make_unique<NinfModel>(); });
    reg.register_loader(
        "gguf", []() -> std::unique_ptr<ModelLoader> { return std::make_unique<GgufModel>(); });
}

// ============================================================================
// Time / system helpers
// ============================================================================

uint64_t get_time_ns() {
    using namespace std::chrono;
    return static_cast<uint64_t>(
        duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count());
}

std::string get_cpu_info() {
    FILE* f = fopen("/proc/cpuinfo", "r");
    if (f) {
        char line[512];
        while (fgets(line, sizeof(line), f)) {
            if (strncmp(line, "model name", 10) == 0) {
                const char* colon = strchr(line, ':');
                if (colon) {
                    std::string s(colon + 1);
                    while (!s.empty() && (s.front() == ' ' || s.front() == '\t'))
                        s.erase(s.begin());
                    while (!s.empty() && (s.back() == '\n' || s.back() == '\r'))
                        s.pop_back();
                    fclose(f);
                    return s;
                }
            }
        }
        fclose(f);
    }
    return "unknown";
}

std::string get_gpu_info() {
#ifdef USE_CUDA
    int count = 0;
    if (cudaGetDeviceCount(&count) == cudaSuccess && count > 0) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess)
            return std::string(prop.name);
    }
#endif
    return "CPU";
}

std::string format_size(uint64_t bytes) {
    char buf[64];
    if (bytes < 1024ULL * 1024ULL)
        snprintf(buf, sizeof(buf), "%.2f MiB", bytes / 1024.0 / 1024.0);
    else
        snprintf(buf, sizeof(buf), "%.2f GiB", bytes / 1024.0 / 1024.0 / 1024.0);
    return buf;
}

std::string format_params(uint64_t params) {
    char buf[64];
    if (params < 1000ULL * 1000ULL * 1000ULL)
        snprintf(buf, sizeof(buf), "%.2f M", params / 1e6);
    else
        snprintf(buf, sizeof(buf), "%.2f B", params / 1e9);
    return buf;
}

std::string escape_json(const std::string& value) {
    std::string out;
    for (char c : value) {
        switch (c) {
        case '"':
            out += "\\\"";
            break;
        case '\\':
            out += "\\\\";
            break;
        case '\n':
            out += "\\n";
            break;
        case '\r':
            out += "\\r";
            break;
        case '\t':
            out += "\\t";
            break;
        default:
            if (static_cast<unsigned char>(c) <= 0x1f) {
                char buf[8];
                snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned char>(c));
                out += buf;
            } else {
                out += c;
            }
            break;
        }
    }
    return out;
}

std::string escape_csv(const std::string& s) {
    if (s.find_first_of(",\"\n\r") == std::string::npos)
        return s;
    std::string out = "\"";
    for (char c : s) {
        if (c == '"')
            out += "\"\"";
        else
            out += c;
    }
    out += "\"";
    return out;
}

template <typename T>
T vec_avg(const std::vector<T>& v) {
    if (v.empty())
        return T(0);
    return std::accumulate(v.begin(), v.end(), T(0)) / static_cast<T>(v.size());
}

template <typename T>
T vec_stdev(const std::vector<T>& v) {
    if (v.size() <= 1)
        return T(0);
    const T mean = vec_avg(v);
    T sq_sum = T(0);
    for (T x : v)
        sq_sum += x * x;
    const T n = static_cast<T>(v.size());
    return std::sqrt(sq_sum / (n - 1) - mean * mean * n / (n - 1));
}

// ============================================================================
// Argument parsing (llama-bench compatible subset + Forge shared flags)
// ============================================================================

enum class OutputFormat { Markdown, Csv, Json, Jsonl };

struct BenchOpts {
    CommonArgs common;
    std::vector<int> n_prompt;
    std::vector<int> n_gen;
    std::vector<std::pair<int, int>> n_pg;
    int n_depth = 0;
    bool n_depth_set = false;
    int n_batch = 2048;
    bool n_batch_set = false;
    int n_ubatch = 512;
    bool n_ubatch_set = false;
    int reps = 5;
    bool reps_set = false;
    OutputFormat output = OutputFormat::Markdown;
    bool no_warmup = false;
    bool progress = false;
    bool verbose = false;
    int delay = 0;
    bool force_cpu = false;
    std::string device_arg = "auto";
    bool list_devices = false;
};

void print_usage(const char* prog) {
    printf("usage: %s [options]\n", prog);
    printf("\n");
    printf("options:\n");
    printf("  -h, --help\n");
    printf(
        "  -r, --repetitions <n>                       number of times to repeat each test "
        "(default: 5)\n");
    printf("  --delay <0...N> (seconds)                   delay before each test (default: 0)\n");
    printf(
        "  -o, --output <csv|json|jsonl|md>            output format printed to stdout (default: "
        "md)\n");
    printf("  --list-devices                              list available devices and exit\n");
    printf("  -v, --verbose                               verbose output\n");
    printf("  --progress                                  print test progress indicators\n");
    printf("  --no-warmup                                 skip warmup runs before benchmarking\n");
    printf("\n");
    printf("test parameters:\n");
    printf("  -m, --model <filename>                      model file (.gguf / .ninf)\n");
    printf(
        "  -p, --n-prompt <n>                          prompt tokens (default: 512; accepts 1,4,16 "
        "or 1-256, ranges/ranges+step)\n");
    printf("  -n, --n-gen <n>                             generated tokens (default: 128)\n");
    printf(
        "  -pg <pp,tg>                                 run prompt and generation together as one "
        "test\n");
    printf(
        "  -d, --n-depth <n>                           untimed depth prefill before each test "
        "(default: 0)\n");
    printf(
        "  -b, --batch-size <n>                        prompt processing batch size (default: "
        "2048)\n");
    printf(
        "  -ub, --ubatch-size <n>                      prefill micro-batch size (default: 512)\n");
    printf("  -ctk, --cache-type-k <t>                    KV cache K type (default: f16)\n");
    printf("  -ctv, --cache-type-v <t>                    KV cache V type (default: f16)\n");
    printf("  -t, --threads <n>                           CPU threads (default: physical cores)\n");
    printf(
        "  -ngl, --n-gpu-layers <n>                    layers on GPU (default: -1 = all; 0 = "
        "CPU)\n");
    printf(
        "  -dev, --device <auto|none>                  use 'none' for CPU-only (matches "
        "llama-bench -dev none)\n");
    printf(
        "  -c, --ctx-size <n>                          override KV context length (default: "
        "max(pp+tg+depth))\n");
    printf("  -lm, --load-mode <auto|none|mmap|mlock|mmap_mlock>\n");
    printf("  -nkvo, --no-kv-offload [0|1]                keep KV cache on CPU\n");
    printf("  --offload-embedding / --no-offload-embedding\n");
    printf("  --paged-kv, --cuda-graph                    Forge-specific engine switches\n");
    printf(
        "  -fa, --flash-attn <on|off|auto>             accepted for compatibility (auto/on "
        "only)\n");
    printf("\n");
    printf(
        "Result labels match llama-bench: pp<n>, tg<n>, pp<n>+tg<n> (plus @ d<n> when -d > 0).\n");
    printf(
        "JSON/JSONL output uses the llama-bench field names (n_prompt, n_gen, samples_ns, "
        "samples_ts, ...).\n");
    printf("\n");
    printf(
        "Multiple values can be given for -p/-n by separating them with ',' or by specifying the "
        "parameter multiple times. Ranges: 'first-last', 'first-last+step', 'first-last*mult'.\n");
}

bool parse_int(const std::string& s, int* out, const std::string& opt, std::string* err) {
    try {
        size_t pos = 0;
        int v = std::stoi(s, &pos);
        if (pos != s.size()) {
            *err = "Error: " + opt + " expects an integer, got '" + s + "'";
            return false;
        }
        *out = v;
        return true;
    } catch (const std::exception&) {
        *err = "Error: " + opt + " expects an integer, got '" + s + "'";
        return false;
    }
}

bool parse_int_list(const std::string& s, std::vector<int>* out, const std::string& opt,
                    std::string* err) {
    size_t start = 0;
    while (start <= s.size()) {
        size_t comma = s.find(',', start);
        std::string tok =
            (comma == std::string::npos) ? s.substr(start) : s.substr(start, comma - start);
        if (tok.empty()) {
            *err = "Error: " + opt + " has an empty value in '" + s + "'";
            return false;
        }
        size_t dash = tok.find('-');
        if (dash == std::string::npos) {
            int v = 0;
            if (!parse_int(tok, &v, opt, err))
                return false;
            out->push_back(v);
        } else {
            int first = 0, last = 0;
            std::string a = tok.substr(0, dash);
            std::string rest = tok.substr(dash + 1);
            if (!parse_int(a, &first, opt, err))
                return false;
            int step = 1;
            bool mult = false;
            size_t sep = rest.find_first_of("+*");
            std::string b = rest;
            int factor = 1;
            if (sep != std::string::npos) {
                b = rest.substr(0, sep);
                char sign = rest[sep];
                std::string fs = rest.substr(sep + 1);
                if (!parse_int(fs, &factor, opt, err))
                    return false;
                if (sign == '+') {
                    step = factor;
                    if (step <= 0) {
                        *err = "Error: " + opt + " range step must be > 0";
                        return false;
                    }
                } else {
                    mult = true;
                    if (factor <= 1) {
                        *err = "Error: " + opt + " range multiplier must be > 1";
                        return false;
                    }
                }
            }
            if (!parse_int(b, &last, opt, err))
                return false;
            if (last < first) {
                *err = "Error: " + opt + " range last < first in '" + tok + "'";
                return false;
            }
            if (mult) {
                for (long long v = first; v <= last; v *= factor) {
                    out->push_back(static_cast<int>(v));
                    if (v > last / factor)
                        break;
                }
            } else {
                for (long long v = first; v <= last; v += step)
                    out->push_back(static_cast<int>(v));
            }
        }
        if (comma == std::string::npos)
            break;
        start = comma + 1;
    }
    return true;
}

void print_devices() {
    printf("Available devices:\n");
    printf("  CPU: host\n");
#ifdef USE_CUDA
    int count = 0;
    if (cudaGetDeviceCount(&count) == cudaSuccess) {
        for (int i = 0; i < count; ++i) {
            cudaDeviceProp prop{};
            if (cudaGetDeviceProperties(&prop, i) == cudaSuccess) {
                printf("  CUDA%d: %s (%.1f GiB, compute capability %d.%d)\n", i, prop.name,
                       prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0), prop.major, prop.minor);
            }
        }
    }
#endif
}

bool parse_args(int argc, char** argv, BenchOpts& opts, bool* should_exit, int* exit_code) {
    *should_exit = false;
    *exit_code = 0;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto need_value = [&](const char* what, std::string* out) -> bool {
            if (i + 1 >= argc) {
                std::cerr << "Error: " << arg << " requires an argument\n";
                return false;
            }
            *out = argv[++i];
            (void)what;
            return true;
        };

        if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            *should_exit = true;
            *exit_code = 0;
            return true;
        }
        if (arg == "--version") {
            printf("forge-bench %s\n", FORGE_BENCH_VERSION);
            *should_exit = true;
            *exit_code = 0;
            return true;
        }
        if (arg == "--list-devices") {
            print_devices();
            *should_exit = true;
            *exit_code = 0;
            return true;
        }

        std::string val;
        if (arg == "-p" || arg == "--n-prompt") {
            if (!need_value(arg.c_str(), &val))
                return false;
            std::string err;
            if (!parse_int_list(val, &opts.n_prompt, arg, &err)) {
                std::cerr << err << "\n";
                return false;
            }
            continue;
        }
        if (arg == "-n" || arg == "--n-gen") {
            std::string err;
            if (!need_value(arg.c_str(), &val))
                return false;
            if (!parse_int_list(val, &opts.n_gen, arg, &err)) {
                std::cerr << err << "\n";
                return false;
            }
            continue;
        }
        if (arg == "-pg") {
            if (!need_value(arg.c_str(), &val))
                return false;
            size_t comma = val.find(',');
            if (comma == std::string::npos || val.find(',', comma + 1) != std::string::npos) {
                std::cerr << "Error: -pg expects '<n_prompt>,<n_gen>'\n";
                return false;
            }
            int p = 0, g = 0;
            std::string err;
            if (!parse_int(val.substr(0, comma), &p, arg, &err) ||
                !parse_int(val.substr(comma + 1), &g, arg, &err)) {
                std::cerr << err << "\n";
                return false;
            }
            opts.n_pg.emplace_back(p, g);
            continue;
        }
        if (arg == "-d" || arg == "--n-depth") {
            if (!need_value(arg.c_str(), &val))
                return false;
            std::string err;
            if (!parse_int(val, &opts.n_depth, arg, &err)) {
                std::cerr << err << "\n";
                return false;
            }
            opts.n_depth_set = true;
            continue;
        }
        if (arg == "-b" || arg == "--batch-size") {
            if (!need_value(arg.c_str(), &val))
                return false;
            std::string err;
            if (!parse_int(val, &opts.n_batch, arg, &err)) {
                std::cerr << err << "\n";
                return false;
            }
            opts.n_batch_set = true;
            continue;
        }
        if (arg == "-ub" || arg == "--ubatch-size") {
            if (!need_value(arg.c_str(), &val))
                return false;
            std::string err;
            if (!parse_int(val, &opts.n_ubatch, arg, &err)) {
                std::cerr << err << "\n";
                return false;
            }
            opts.n_ubatch_set = true;
            continue;
        }
        if (arg == "-r" || arg == "--repetitions") {
            if (!need_value(arg.c_str(), &val))
                return false;
            std::string err;
            if (!parse_int(val, &opts.reps, arg, &err)) {
                std::cerr << err << "\n";
                return false;
            }
            opts.reps_set = true;
            continue;
        }
        if (arg == "-o" || arg == "--output") {
            if (!need_value(arg.c_str(), &val))
                return false;
            if (val == "md" || val == "markdown")
                opts.output = OutputFormat::Markdown;
            else if (val == "csv")
                opts.output = OutputFormat::Csv;
            else if (val == "json")
                opts.output = OutputFormat::Json;
            else if (val == "jsonl")
                opts.output = OutputFormat::Jsonl;
            else {
                std::cerr << "Error: -o/--output expects md, csv, json or jsonl (got '" << val
                          << "')\n";
                return false;
            }
            continue;
        }
        if (arg == "--no-warmup") {
            opts.no_warmup = true;
            continue;
        }
        if (arg == "--progress") {
            opts.progress = true;
            continue;
        }
        if (arg == "-v" || arg == "--verbose") {
            opts.verbose = true;
            continue;
        }
        if (arg == "--delay") {
            if (!need_value(arg.c_str(), &val))
                return false;
            std::string err;
            if (!parse_int(val, &opts.delay, arg, &err)) {
                std::cerr << err << "\n";
                return false;
            }
            continue;
        }
        if (arg == "-dev" || arg == "--device") {
            if (!need_value(arg.c_str(), &val))
                return false;
            opts.device_arg = val;
            if (val == "none")
                opts.force_cpu = true;
            continue;
        }
        if (arg == "-fa" || arg == "--flash-attn") {
            if (!need_value(arg.c_str(), &val))
                return false;
            if (val == "off") {
                std::cerr << "Error: -fa off is not supported by forge-bench (Forge uses its "
                             "default attention path)\n";
                return false;
            }
            continue;
        }
        if (arg == "-lm" || arg == "--load-mode") {
            if (!need_value(arg.c_str(), &val))
                return false;
            if (val == "auto" || val == "none") {
                opts.common.load_mode.clear();
            } else if (val == "mmap" || val == "mlock" || val == "mmap_mlock") {
                opts.common.load_mode = val;
            } else {
                std::cerr << "Error: unsupported -lm/--load-mode '" << val
                          << "' (use auto|none|mmap|mlock|mmap_mlock)\n";
                return false;
            }
            continue;
        }
        if (arg == "-nkvo" || arg == "--no-kv-offload") {
            // llama-bench accepts an explicit 0/1 value; forge-cli treats it as
            // a bare flag. Support both.
            if (i + 1 < argc) {
                std::string next = argv[i + 1];
                if (next == "0" || next == "1") {
                    ++i;
                    opts.common.offload_kqv = (next == "0");
                    continue;
                }
            }
            opts.common.offload_kqv = false;
            continue;
        }

        // Shared forge flags (-m, -ngl, -c, -t, -ctk/-ctv, --load-mode,
        // --offload-embedding, --prefetch, --paged-kv, --cuda-graph, ...).
        {
            std::string err;
            const ParseResult r = forge::parse_common_arg(arg, argc, argv, i, opts.common, &err);
            if (r == ParseResult::Ok)
                continue;
            if (r == ParseResult::Error) {
                std::cerr << err << "\n";
                return false;
            }
        }

        std::cerr << "Error: unknown argument: " << arg << "\n";
        std::cerr << "Use --help for usage information\n";
        return false;
    }

    // Defaults, applied only when the user did not specify the option
    // (same semantics as llama-bench).
    if (opts.n_prompt.empty())
        opts.n_prompt = {512};
    if (opts.n_gen.empty())
        opts.n_gen = {128};
    if (!opts.n_depth_set)
        opts.n_depth = 0;
    if (!opts.n_batch_set)
        opts.n_batch = 2048;
    if (!opts.n_ubatch_set)
        opts.n_ubatch = 512;
    if (!opts.reps_set)
        opts.reps = 5;

    if (opts.common.model_path.empty()) {
        std::cerr << "Error: Please specify a model path (-m, --model)\n";
        return false;
    }
    if (opts.n_batch <= 0 || opts.n_ubatch <= 0) {
        std::cerr << "Error: -b and -ub must be > 0\n";
        return false;
    }
    if (opts.reps <= 0) {
        std::cerr << "Error: -r must be > 0\n";
        return false;
    }
    if (opts.n_depth < 0) {
        std::cerr << "Error: -d must be >= 0\n";
        return false;
    }
    for (int p : opts.n_prompt)
        if (p < 0) {
            std::cerr << "Error: -p values must be >= 0\n";
            return false;
        }
    for (int n : opts.n_gen)
        if (n < 0) {
            std::cerr << "Error: -n values must be >= 0\n";
            return false;
        }
    for (auto& pg : opts.n_pg)
        if (pg.first < 0 || pg.second < 0) {
            std::cerr << "Error: -pg values must be >= 0\n";
            return false;
        }

    if (opts.force_cpu) {
        opts.common.n_gpu_layers = 0;
        opts.common.gpu_layers_per_dev.clear();
    }
    if (opts.common.threads <= 0) {
        int cores = forge::physical_core_count();
        if (cores <= 0) {
            const unsigned hc = std::thread::hardware_concurrency();
            cores = hc > 4 ? static_cast<int>(hc / 2) : static_cast<int>(hc > 0 ? hc : 4);
        }
        opts.common.threads = cores;
    }
    return true;
}

// ============================================================================
// Test instances (same ordering as llama-bench get_cmd_params_instances)
// ============================================================================

struct BenchTest {
    int n_prompt = 0;
    int n_gen = 0;
    int n_depth = 0;
};

std::vector<BenchTest> build_tests(const BenchOpts& opts) {
    std::vector<BenchTest> tests;
    for (int p : opts.n_prompt) {
        if (p == 0)
            continue;
        tests.push_back({p, 0, opts.n_depth});
    }
    for (int n : opts.n_gen) {
        if (n == 0)
            continue;
        tests.push_back({0, n, opts.n_depth});
    }
    for (const auto& pg : opts.n_pg) {
        if (pg.first == 0 && pg.second == 0)
            continue;
        tests.push_back({pg.first, pg.second, opts.n_depth});
    }
    return tests;
}

struct BenchResult {
    int n_prompt = 0;
    int n_gen = 0;
    int n_depth = 0;
    std::vector<uint64_t> samples_ns;
    std::string test_time;

    uint64_t avg_ns() const { return vec_avg(samples_ns); }
    uint64_t stdev_ns() const { return vec_stdev(samples_ns); }

    std::vector<double> get_ts() const {
        const int n_tokens = n_prompt + n_gen;
        std::vector<double> ts;
        ts.reserve(samples_ns.size());
        for (uint64_t ns : samples_ns)
            ts.push_back(ns > 0 ? 1e9 * n_tokens / static_cast<double>(ns) : 0.0);
        return ts;
    }
    double avg_ts() const { return vec_avg(get_ts()); }
    double stdev_ts() const { return vec_stdev(get_ts()); }
};

// ============================================================================
// Context / forward-test helpers
// ============================================================================

struct ModelMeta {
    std::string cpu_info;
    std::string gpu_info;
    std::string backends;
    std::string model_filename;
    std::string model_type;
    uint64_t model_size = 0;
    uint64_t model_n_params = 0;
    int n_batch = 0;
    int n_ubatch = 0;
    int n_threads = 0;
    std::string type_k;
    std::string type_v;
    int n_gpu_layers = -1;
    int n_cpu_moe = 0;
    bool no_kv_offload = false;
    std::string devices;
    std::string load_mode;
    int n_depth = 0;
};

ModelMeta capture_meta(const BenchOpts& opts, const Model& model, const std::string& model_path) {
    const auto& cfg = model.config();
    ModelMeta m;
    m.cpu_info = get_cpu_info();
    m.gpu_info = get_gpu_info();
    m.model_filename = model_path;
    m.model_type = model.metadata_str("general.name", cfg.arch_type);
    if (m.model_type.empty())
        m.model_type = cfg.arch_type;
    std::error_code ec;
    const auto fsz = std::filesystem::file_size(model_path, ec);
    m.model_size = ec ? model.weights().total_bytes() : static_cast<uint64_t>(fsz);
    uint64_t params = 0;
    std::unordered_set<const void*> seen_storage;
    for (const auto& kv : model.weights().all()) {
        if (!kv.second)
            continue;
        // Tied embeddings / lm_head share the same backing buffer; count once
        // so model_n_params matches llama-bench's parameter count.
        if (!seen_storage.insert(kv.second->data()).second)
            continue;
        params += static_cast<uint64_t>(kv.second->numel());
    }
    m.model_n_params = params;
    m.n_batch = opts.n_batch;
    m.n_ubatch = opts.n_ubatch;
    m.n_threads = opts.common.threads;
    const KVCacheTypeConfig kv = opts.common.kv_cache_types();
    m.type_k = kv_cache_dtype_name(kv.type_k);
    m.type_v = kv_cache_dtype_name(kv.type_v);
    m.n_gpu_layers = opts.common.n_gpu_layers;
    m.n_cpu_moe = opts.common.n_cpu_moe >= 0 ? opts.common.n_cpu_moe : 0;
    m.no_kv_offload = !opts.common.offload_kqv;
    m.devices = opts.force_cpu ? "none" : "auto";
    m.load_mode = opts.common.load_mode.empty() ? "auto" : opts.common.load_mode;
    m.n_depth = opts.n_depth;

#ifdef USE_CUDA
    const bool cuda_built = true;
#else
    const bool cuda_built = false;
#endif
    if (!cuda_built || opts.force_cpu || m.n_gpu_layers == 0) {
        m.backends = "CPU";
    } else if (m.n_gpu_layers < 0 || m.n_gpu_layers >= cfg.num_layers) {
        m.backends = "CUDA";
    } else {
        m.backends = "CUDA,CPU";
    }
    return m;
}

// Output formatting ---------------------------------------------------------

struct Field {
    std::string key;
    std::string value;
    enum Type { Str, Bool, Int, Float } type;
};

std::vector<Field> result_fields(const ModelMeta& m, const BenchResult& r) {
    std::vector<Field> f;
    f.push_back({"build_commit", FORGE_BENCH_BUILD_COMMIT, Field::Str});
    f.push_back({"build_number", "0", Field::Int});
    f.push_back({"cpu_info", m.cpu_info, Field::Str});
    f.push_back({"gpu_info", m.gpu_info, Field::Str});
    f.push_back({"backends", m.backends, Field::Str});
    f.push_back({"model_filename", m.model_filename, Field::Str});
    f.push_back({"model_type", m.model_type, Field::Str});
    f.push_back({"model_size", std::to_string(m.model_size), Field::Int});
    f.push_back({"model_n_params", std::to_string(m.model_n_params), Field::Int});
    f.push_back({"n_batch", std::to_string(m.n_batch), Field::Int});
    f.push_back({"n_ubatch", std::to_string(m.n_ubatch), Field::Int});
    f.push_back({"n_threads", std::to_string(m.n_threads), Field::Int});
    f.push_back({"cpu_mask", "0x0", Field::Str});
    f.push_back({"cpu_strict", "false", Field::Bool});
    f.push_back({"poll", "50", Field::Int});
    f.push_back({"type_k", m.type_k, Field::Str});
    f.push_back({"type_v", m.type_v, Field::Str});
    f.push_back({"n_gpu_layers", std::to_string(m.n_gpu_layers), Field::Int});
    f.push_back({"n_cpu_moe", std::to_string(m.n_cpu_moe), Field::Int});
    f.push_back({"split_mode", "layer", Field::Str});
    f.push_back({"main_gpu", "0", Field::Int});
    f.push_back({"no_kv_offload", m.no_kv_offload ? "true" : "false", Field::Bool});
    f.push_back({"flash_attn", "-1", Field::Int});
    f.push_back({"devices", m.devices, Field::Str});
    f.push_back({"tensor_split", "0.00", Field::Str});
    f.push_back({"tensor_buft_overrides", "none", Field::Str});
    f.push_back({"load_mode", m.load_mode, Field::Str});
    f.push_back({"lazy_mode", "auto", Field::Str});
    f.push_back({"embeddings", "false", Field::Bool});
    f.push_back({"no_op_offload", "0", Field::Int});
    f.push_back({"no_host", "false", Field::Bool});
    f.push_back({"repack", "false", Field::Bool});
    f.push_back({"fit_target", "0", Field::Int});
    f.push_back({"fit_min_ctx", "0", Field::Int});
    f.push_back({"n_prompt", std::to_string(r.n_prompt), Field::Int});
    f.push_back({"n_gen", std::to_string(r.n_gen), Field::Int});
    f.push_back({"n_depth", std::to_string(r.n_depth), Field::Int});
    f.push_back({"test_time", r.test_time, Field::Str});
    f.push_back({"avg_ns", std::to_string(r.avg_ns()), Field::Int});
    f.push_back({"stddev_ns", std::to_string(r.stdev_ns()), Field::Int});
    char buf[64];
    snprintf(buf, sizeof(buf), "%.6f", r.avg_ts());
    f.push_back({"avg_ts", buf, Field::Float});
    snprintf(buf, sizeof(buf), "%.6f", r.stdev_ts());
    f.push_back({"stddev_ts", buf, Field::Float});
    return f;
}

std::string format_json_field(const Field& f) {
    if (f.type == Field::Str)
        return "\"" + escape_json(f.value) + "\"";
    return f.value;
}

std::string join_ns(const std::vector<uint64_t>& v) {
    std::string s;
    for (size_t i = 0; i < v.size(); ++i) {
        if (i)
            s += ", ";
        s += std::to_string(v[i]);
    }
    return s;
}

std::string join_ts(const std::vector<double>& v) {
    std::string s;
    char buf[64];
    for (size_t i = 0; i < v.size(); ++i) {
        if (i)
            s += ", ";
        snprintf(buf, sizeof(buf), "%.6f", v[i]);
        s += buf;
    }
    return s;
}

std::string test_label(const BenchResult& r) {
    char buf[64];
    if (r.n_prompt > 0 && r.n_gen == 0)
        snprintf(buf, sizeof(buf), "pp%d", r.n_prompt);
    else if (r.n_gen > 0 && r.n_prompt == 0)
        snprintf(buf, sizeof(buf), "tg%d", r.n_gen);
    else
        snprintf(buf, sizeof(buf), "pp%d+tg%d", r.n_prompt, r.n_gen);
    std::string label = buf;
    if (r.n_depth > 0)
        label += " @ d" + std::to_string(r.n_depth);
    return label;
}

void print_csv_header() {
    printf(
        "model,size,params,backend,ngl,n_batch,n_ubatch,n_threads,type_k,type_v,n_prompt,n_gen,"
        "n_depth,avg_ns,stddev_ns,avg_ts,stddev_ts\n");
}

void print_csv_row(const ModelMeta& m, const BenchResult& r) {
    printf("%s,%s,%s,%s,%d,%d,%d,%d,%s,%s,%d,%d,%d,%llu,%llu,%.6f,%.6f\n",
           escape_csv(m.model_type).c_str(), escape_csv(format_size(m.model_size)).c_str(),
           escape_csv(format_params(m.model_n_params)).c_str(), escape_csv(m.backends).c_str(),
           m.n_gpu_layers, m.n_batch, m.n_ubatch, m.n_threads, m.type_k.c_str(), m.type_v.c_str(),
           r.n_prompt, r.n_gen, r.n_depth, static_cast<unsigned long long>(r.avg_ns()),
           static_cast<unsigned long long>(r.stdev_ns()), r.avg_ts(), r.stdev_ts());
}

void print_markdown_header() {
    printf("| %-30s | %10s | %10s | %-10s | %3s | %14s | %20s |\n", "model", "size", "params",
           "backend", "ngl", "test", "t/s");
    printf("| %-30s | %10s | %10s | %-10s | %3s | %14s | %20s |\n",
           "------------------------------", "----------:", "----------:", "----------",
           "--:", "-------------:", "-------------------:");
}

void print_markdown_row(const ModelMeta& m, const BenchResult& r) {
    char ts[64];
    snprintf(ts, sizeof(ts), "%.2f ± %.2f", r.avg_ts(), r.stdev_ts());
    printf("| %-30s | %10s | %10s | %-10s | %3d | %14s | %20s |\n", m.model_type.c_str(),
           format_size(m.model_size).c_str(), format_params(m.model_n_params).c_str(),
           m.backends.c_str(), m.n_gpu_layers, test_label(r).c_str(), ts);
}

void print_json_row(const ModelMeta& m, const BenchResult& r, bool first, bool jsonl) {
    const std::vector<Field> fields = result_fields(m, r);
    if (jsonl) {
        printf("{");
        for (size_t i = 0; i < fields.size(); ++i) {
            printf("\"%s\": %s, ", fields[i].key.c_str(), format_json_field(fields[i]).c_str());
        }
        printf("\"samples_ns\": [ %s ], \"samples_ts\": [ %s ]}\n", join_ns(r.samples_ns).c_str(),
               join_ts(r.get_ts()).c_str());
        return;
    }
    if (!first)
        printf(",\n");
    printf("  {\n");
    for (size_t i = 0; i < fields.size(); ++i) {
        printf("    \"%s\": %s,\n", fields[i].key.c_str(), format_json_field(fields[i]).c_str());
    }
    printf("    \"samples_ns\": [ %s ],\n", join_ns(r.samples_ns).c_str());
    printf("    \"samples_ts\": [ %s ]\n", join_ts(r.get_ts()).c_str());
    printf("  }");
}

void print_output_header(OutputFormat fmt) {
    switch (fmt) {
    case OutputFormat::Markdown:
        print_markdown_header();
        break;
    case OutputFormat::Csv:
        print_csv_header();
        break;
    case OutputFormat::Json:
        printf("[\n");
        break;
    case OutputFormat::Jsonl:
        break;
    }
}

void print_output_row(OutputFormat fmt, const ModelMeta& m, const BenchResult& r, bool first) {
    switch (fmt) {
    case OutputFormat::Markdown:
        print_markdown_row(m, r);
        break;
    case OutputFormat::Csv:
        print_csv_row(m, r);
        break;
    case OutputFormat::Json:
        print_json_row(m, r, first, false);
        break;
    case OutputFormat::Jsonl:
        print_json_row(m, r, first, true);
        break;
    }
    fflush(stdout);
}

void print_output_footer(OutputFormat fmt) {
    switch (fmt) {
    case OutputFormat::Markdown:
        printf("\nbuild: %s\n", FORGE_BENCH_BUILD_COMMIT);
        break;
    case OutputFormat::Json:
        printf("\n]\n");
        break;
    case OutputFormat::Csv:
    case OutputFormat::Jsonl:
        break;
    }
    fflush(stdout);
}

// Run one test instance on a freshly created context (same lifecycle as
// llama-bench: new context per test, model reused).
BenchResult run_one_test(const BenchOpts& opts, Model& model, const BenchTest& t,
                         const std::string& test_time, int test_idx, int test_count) {
    BenchResult res;
    res.n_prompt = t.n_prompt;
    res.n_gen = t.n_gen;
    res.n_depth = t.n_depth;
    res.test_time = test_time;

    const auto& cfg = model.config();
    const int n_tokens_needed = std::max(1, t.n_prompt + t.n_gen + t.n_depth);

    // Fresh context per test, like llama-bench's llama_init_from_model per
    // instance: KV cache is sized to the tokens this test actually uses.
    InferenceContext ctx(model);
    if (opts.common.paged_kv)
        ctx.params_mut().kv_storage_mode = KVStorageMode::Paged;
    auto engine = EngineRegistry::instance().create(cfg.arch_type, model, ctx);
    if (!engine) {
        std::string msg = "No matching engine for architecture: " + cfg.arch_type;
        throw std::runtime_error(msg);
    }
    ctx.set_engine(std::move(engine));
    auto* tfm_eng = dynamic_cast<TransformerEngine*>(ctx.engine());

    CommonArgs a = opts.common;
    if (a.ctx_size <= 0)
        a.ctx_size = n_tokens_needed;
    std::string err;
    if (!forge::apply_common_args(a, nullptr, ctx, tfm_eng, &err))
        throw std::runtime_error(err.empty() ? "apply_common_args failed" : err);
    ctx.params_mut().n_batch = opts.n_batch;
    ctx.params_mut().n_ubatch = opts.n_ubatch;
    ctx.init_kv_cache();

    const bool is_cuda = (ctx.device() == DeviceType::CUDA);
    auto sync_device = [&]() {
#ifdef USE_CUDA
        if (is_cuda)
            cudaDeviceSynchronize();
#endif
    };

    int vocab = cfg.vocab_size;
    if (vocab <= 0) {
        if (auto emb = model.weights().get_or_null("token_embedding")) {
            if (emb->shape().size() >= 2)
                vocab = static_cast<int>(emb->shape()[0]);
        }
    }
    if (vocab <= 0)
        vocab = 32000;
    const bool add_bos = model.metadata_int("tokenizer.ggml.add_bos_token", 1) != 0;
    int bos = static_cast<int>(model.metadata_int("tokenizer.ggml.bos_token_id", 0));
    if (bos < 0 || bos >= vocab)
        bos = 0;
    const bool bos_valid = (bos >= 0 && bos < vocab);

    auto rand_token = [&]() -> int32_t { return static_cast<int32_t>(std::rand() % vocab); };

    auto make_ids = [&](const std::vector<int32_t>& ids) -> TensorPtr {
        auto tensor = std::make_shared<Tensor>(
            DataType::INT32, std::vector<int64_t>{static_cast<int64_t>(ids.size())},
            DeviceType::CPU);
        std::memcpy(tensor->data(), ids.data(), ids.size() * sizeof(int32_t));
        if (is_cuda)
            tensor->to_device(DeviceType::CUDA);
        return tensor;
    };

    // prefill n_prompt tokens in n_batch-sized calls, starting at start_pos.
    auto test_prompt = [&](int n_prompt, int64_t start_pos) -> bool {
        if (n_prompt <= 0)
            return true;
        int n_processed = 0;
        while (n_processed < n_prompt) {
            const int n_tokens = std::min(n_prompt - n_processed, opts.n_batch);
            std::vector<int32_t> tokens(static_cast<size_t>(n_tokens));
            tokens[0] = (n_processed == 0 && add_bos && bos_valid) ? bos : rand_token();
            for (int k = 1; k < n_tokens; ++k)
                tokens[k] = rand_token();
            auto ids = make_ids(tokens);
            ForwardRequest req =
                ForwardRequest::from_ids(ids, start_pos + static_cast<int64_t>(n_processed));
            if (!ctx.engine()->forward_request(req))
                return false;
            n_processed += n_tokens;
        }
        sync_device();
        return true;
    };

    // decode n_gen tokens one by one, synchronising after every token (same
    // as llama-bench test_gen).
    auto test_gen = [&](int n_gen, int64_t start_pos) -> bool {
        if (n_gen <= 0)
            return true;
        int32_t token = (add_bos && bos_valid) ? bos : rand_token();
        int64_t pos = start_pos;
        for (int i = 0; i < n_gen; ++i) {
            std::vector<int32_t> one{token};
            auto ids = make_ids(one);
            ForwardRequest req = ForwardRequest::from_ids(ids, pos++);
            if (!ctx.engine()->forward_request(req))
                return false;
            sync_device();
            token = rand_token();
        }
        return true;
    };

    auto progress_log = [&](const char* what, int rep) {
        if (opts.progress)
            fprintf(stderr, "forge-bench: benchmark %d/%d: %s run %d/%d\n", test_idx + 1,
                    test_count, what, rep + 1, opts.reps);
    };

    if (opts.delay > 0)
        std::this_thread::sleep_for(std::chrono::seconds(opts.delay));

    // Warmup: same as llama-bench — one full prompt run, then one generation
    // token (no KV clear between them).
    if (!opts.no_warmup) {
        if (t.n_prompt > 0) {
            if (opts.progress)
                fprintf(stderr, "forge-bench: benchmark %d/%d: warmup prompt run\n", test_idx + 1,
                        test_count);
            if (!test_prompt(t.n_prompt, 0))
                throw std::runtime_error("prompt warmup failed");
        }
        if (t.n_gen > 0) {
            if (opts.progress)
                fprintf(stderr, "forge-bench: benchmark %d/%d: warmup generation run\n",
                        test_idx + 1, test_count);
            const int64_t gen_start = t.n_prompt > 0 ? t.n_prompt : 0;
            if (!test_gen(1, gen_start))
                throw std::runtime_error("generation warmup failed");
        }
    }

    for (int rep = 0; rep < opts.reps; ++rep) {
        ctx.reset_kv_cache();
        sync_device();

        if (t.n_depth > 0) {
            if (!test_prompt(t.n_depth, 0))
                throw std::runtime_error("depth prefill failed");
        }

        const uint64_t t_start = get_time_ns();
        if (t.n_prompt > 0) {
            progress_log("prompt", rep);
            if (!test_prompt(t.n_prompt, t.n_depth))
                throw std::runtime_error("prompt run failed");
        }
        if (t.n_gen > 0) {
            progress_log("generation", rep);
            if (!test_gen(t.n_gen, static_cast<int64_t>(t.n_depth) + t.n_prompt))
                throw std::runtime_error("generation run failed");
        }
        const uint64_t t_ns = get_time_ns() - t_start;
        res.samples_ns.push_back(t_ns);
        if (opts.delay > 0)
            std::this_thread::sleep_for(std::chrono::seconds(opts.delay));
    }

    return res;
}

std::string current_utc_time() {
    char buf[64];
    const time_t now = time(nullptr);
    std::strftime(buf, sizeof(buf), "%FT%TZ", gmtime(&now));
    return buf;
}

}  // namespace

int main(int argc, char** argv) {
    BenchOpts opts;
    bool should_exit = false;
    int exit_code = 0;
    if (!parse_args(argc, argv, opts, &should_exit, &exit_code)) {
        if (should_exit)
            return exit_code;
        return 1;
    }
    if (should_exit)
        return exit_code;

    Logger::instance().set_level(opts.verbose ? LogLevel::DEBUG : LogLevel::LOG_ERROR);

    ensure_engines_registered();
    ensure_loaders_registered();

    try {
        Model model;
        if (!opts.common.load_mode.empty())
            model.set_load_mode(opts.common.load_mode);
        model.set_offload_embedding(opts.common.offload_embedding);
        model.set_prefetch(opts.common.prefetch);

        const bool loaded = model.load(opts.common.model_path, opts.common.n_gpu_layers);
        if (!loaded) {
            std::cerr << "Error: failed to load model: " << opts.common.model_path << "\n";
            return 1;
        }

        const ModelMeta meta = capture_meta(opts, model, opts.common.model_path);
        const std::vector<BenchTest> tests = build_tests(opts);

        print_output_header(opts.output);
        const std::string test_time = current_utc_time();
        bool first = true;
        for (size_t idx = 0; idx < tests.size(); ++idx) {
            const BenchTest& t = tests[idx];
            BenchResult res = run_one_test(opts, model, t, test_time, static_cast<int>(idx),
                                           static_cast<int>(tests.size()));
            print_output_row(opts.output, meta, res, first);
            first = false;
        }
        print_output_footer(opts.output);
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }

    return 0;
}
