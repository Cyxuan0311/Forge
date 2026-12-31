/**
 * Forge CLI - Shared definitions
 */

#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

#ifndef _WIN32
#    include <unistd.h>
#else
#    include <io.h>
#endif

// Portable environment-variable setter: POSIX setenv() has no Windows
// equivalent, so route Windows through _putenv_s().
inline void cli_setenv(const char* name, const char* value) {
#ifdef _WIN32
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

#include "forge/chat_template.h"
#include "forge/cli_common_args.h"
#include "forge/cli_dashboard_args.h"
#include "forge/kv_working_set.h"
#include "forge/metrics.h"
#include "forge/prefix_cache.h"
#include "forge/quant_policy.h"
#include "forge/speculative.h"

// Forward declarations
namespace forge {
class Tokenizer;
class InferenceContext;
class Model;
class VisionEncoder;
}  // namespace forge

// ============================================================================
// CLI arguments
// ============================================================================

struct CliArgs {
    // Flags shared verbatim with forge-server: model, -ngl, -c, -t, the KV cache
    // dtype and the separate -ctk/-ctv types, paged/cuda-graph/kv-offload,
    // load-mode/embedding-offload/prefetch, and the whole --kvmem block. Parsed by
    // forge::parse_common_arg() and applied by forge::apply_common_args(), so
    // the two binaries cannot drift again (they had: different --kv-cache-dtype
    // defaults, and the server accepted a typo'd dtype as f16 without a word).
    forge::CommonArgs common;

    // ---- CLI-only ----
    std::string prompt;
    std::string mmproj_path;
    std::string image_path;
    int n_predict = -1;
    // Max tokens per forward_batch() call. This was parsed and then read nowhere,
    // so -b silently did nothing; apply_common_args now wires it to n_batch.
    int batch_size = 512;
    // Physical micro-batch size (tokens per forward slice). 0 = keep context
    // default (256). Exposed as -ub / --ubatch-size; drives both split_batch
    // and startup prefill calibration M.
    int ubatch_size = 0;

    // Sampling control
    float temperature = 0.7f;
    int top_k = 40;
    float top_p = 0.9f;
    float repeat_penalty = 1.1f;
    int repeat_last_n = 64;
    uint64_t seed = 0;
    bool no_sample = false;

    // Mode control
    bool interactive = false;
    bool no_stream = false;
    bool info_only = false;
    bool bench = false;
    bool embed = false;  // --embed: encode prompt, print pooled embedding vector

    // Chat template
    bool no_jinja = false;  // Force fallback to hardcoded templates

    // System prompt
    std::string system_prompt;

    // Verbosity
    int verbose = 1;

    // Speculative decoding
    forge::SpeculativeConfig spec;

    // MoE expert router statistics / partial-activation paging
    bool expert_stats = false;   // print per-expert activation distribution after generation
    bool expert_paging = false;  // enable per-expert weight movement (ExpertPageCache)
    int expert_budget_mb = 0;    // VRAM budget for resident experts, MB (0 = unbounded)

    // Live web dashboard (--dashboard). Parsed by
    // forge::parse_dashboard_arg() and served by forge_dashboard on its own
    // loopback port, exactly as forge-server does. The flags live in
    // forge_infer so the two binaries cannot disagree about the default port or
    // whether a browser is launched.
    forge::DashboardArgs dashboard;

    // Load-side mixed-precision requant policy (e.g. q3_k_m): applied during
    // model load so eligible quantized weights are requantized to lower bits by
    // tensor name. Resolved from --quant-policy <name>. Default = no-op preset.
    forge::QuantPolicy quant_policy;
};

CliArgs parse_args(int argc, char** argv);

// ============================================================================
// Chat template
// ============================================================================

enum class ChatTemplateType {
    ChatML,    // Qwen, Yi: <|im_start|>...<|im_end|>
    DeepSeek,  // DeepSeek: <｜User｜><｜Assistant｜>
    Llama,     // Llama: [INST]...[/INST]
    Plain,     // No template, plain text
};

struct ChatMessage {
    std::string role;  // "system", "user", "assistant"
    std::string content;
};

ChatTemplateType detect_template_type(const forge::Tokenizer& tokenizer);

std::vector<int32_t> apply_chat_template(const forge::Tokenizer& tokenizer,
                                         const std::vector<ChatMessage>& messages,
                                         ChatTemplateType tmpl_type,
                                         bool add_generation_prompt = true);

// ============================================================================
// Generation stats
// ============================================================================

struct GenerationStats {
    int num_prompt_tokens = 0;
    int num_generated_tokens = 0;
    double elapsed_ms = 0;         // wall clock: prefill + decode + sampling overhead
    double prompt_eval_ms = 0;     // prompt forward + first-token sample
    double decode_ms = 0;          // decode loop only (excludes prefill)
    forge::SpeculativeStats spec;  // speculative decoding stats (zeroed when not enabled)
};

// ============================================================================
// Terminal color helpers
//   - 仅在输出为 TTY 且未设置 FORGE_NO_COLOR / NO_COLOR 时启用
//   - 输入 prompt 标记用蓝色, 其余字段用多种颜色区分
// ============================================================================

namespace cli_color {
inline bool enabled() {
    static int cached = -1;
    if (cached < 0) {
        const char* fc = std::getenv("FORGE_NO_COLOR");
        const char* nc = std::getenv("NO_COLOR");
        bool on = !(fc && fc[0] && std::strcmp(fc, "0") != 0);
        if (on && nc && nc[0])
            on = false;
        if (on) {
#ifdef _WIN32
            on = false;
#else
            on = ::isatty(fileno(stdout)) != 0;
#endif
        }
        cached = on ? 1 : 0;
    }
    return cached == 1;
}
inline std::string wrap(const char* code, const std::string& s) {
    if (!enabled())
        return s;
    return std::string("\x1b[") + code + "m" + s + "\x1b[0m";
}
inline std::string blue(const std::string& s) {
    return wrap("1;34", s);
}
inline std::string cyan(const std::string& s) {
    return wrap("36", s);
}
inline std::string green(const std::string& s) {
    return wrap("32", s);
}
inline std::string yellow(const std::string& s) {
    return wrap("33", s);
}
inline std::string magenta(const std::string& s) {
    return wrap("35", s);
}
inline std::string red(const std::string& s) {
    return wrap("1;31", s);
}
inline std::string dim(const std::string& s) {
    return wrap("2", s);
}
inline std::string bold(const std::string& s) {
    return wrap("1", s);
}

// Orange input echo (interactive prompt): the SGR code is emitted OPEN — no
// reset appended, unlike wrap() — before std::getline, so the terminal echoes
// the characters the user types in orange too (terminal echo adopts whatever
// attributes are active at the time). The matching sgr_reset() must be
// printed as soon as getline returns. Only meaningful when stdin is a real
// tty: piped/redirected input is never echoed, so there is nothing to color
// and leaving a span open would leak into subsequent output.
inline bool input_echo_color() {
#ifdef _WIN32
    return enabled() && _isatty(_fileno(stdin)) != 0;
#else
    return enabled() && ::isatty(fileno(stdin)) != 0;
#endif
}
inline std::string orange_open() {
    return enabled() ? "\x1b[38;5;208m" : "";
}
inline std::string sgr_reset() {
    return enabled() ? "\x1b[0m" : "";
}
}  // namespace cli_color

// 安全地格式化 tok/s: 分母为 0 时返回 "—" (避免 inf tok/s)
inline std::string forge_fmt_tok_s(double tokens, double ms) {
    char buf[32];
    if (ms <= 0.0) {
        std::snprintf(buf, sizeof(buf), "—");
    } else {
        std::snprintf(buf, sizeof(buf), "%.1f", tokens / (ms / 1000.0));
    }
    return std::string(buf);
}

// 带颜色的生成统计行: 不同字段用不同颜色
//   分拆 prefill / decode 两阶段, 避免把 prefill 时间算进 "generated tok/s"
//   分母 (旧行为会把 decode 速度低估). 同时把投机解码接受率内联展示.
inline void forge_print_stats_line(const GenerationStats& stats) {
    if (stats.num_generated_tokens <= 0)
        return;
    using namespace cli_color;

    // 防御: decode_ms 来自 generator, 但若未填充则用墙钟减去 prefill 兜底.
    double decode_ms = stats.decode_ms;
    if (decode_ms <= 0.0 && stats.elapsed_ms > stats.prompt_eval_ms)
        decode_ms = stats.elapsed_ms - stats.prompt_eval_ms;

    std::string s;
    s += dim("  [");

    // ---- Prefill ----
    s += bold(cyan(std::to_string(stats.num_prompt_tokens)));
    s += cyan(" prompt");
    s += dim(", prefill ");
    s += dim(std::to_string((long long)stats.prompt_eval_ms)) + dim(" ms");
    s += dim(" (");
    s += yellow(forge_fmt_tok_s(stats.num_prompt_tokens, stats.prompt_eval_ms));
    s += dim(" t/s)");

    s += dim(" | ");

    // ---- Decode ----
    s += bold(green(std::to_string(stats.num_generated_tokens)));
    s += green(" gen");
    s += dim(", decode ");
    s += dim(std::to_string((long long)decode_ms)) + dim(" ms");
    s += dim(" (");
    s += yellow(forge_fmt_tok_s(stats.num_generated_tokens, decode_ms));
    s += dim(" t/s");
    if (stats.num_generated_tokens > 0 && decode_ms > 0.0) {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%.1f", decode_ms / stats.num_generated_tokens);
        s += dim(", ") + dim(buf) + dim(" ms/tok");
    }
    s += dim(")");

    // ---- Speculative inline summary ----
    if (stats.spec.n_spec_steps > 0 || stats.spec.n_fallback_steps > 0) {
        s += dim(" | spec ");
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%.0f%%", stats.spec.acceptance_rate() * 100.0);
        s += magenta(buf);
    }

    // ---- Total wall ----
    s += dim(" | total ");
    s += dim(std::to_string((long long)stats.elapsed_ms)) + dim(" ms");
    s += dim("]");
    s += "\n";
    std::cout << s;
}

// ============================================================================
// Generation functions
// ============================================================================

// `capture_operators` opens a per-request PerfProfiler window for the
// dashboard's operator panel. Opt-in (--dashboard-ops) because recording a scope
// per operator is not free; see DashboardArgs::capture_operators.
GenerationStats generate_streaming(
    forge::InferenceContext& ctx, const forge::Tokenizer& tokenizer,
    const std::vector<int32_t>& prompt_tokens, int max_new_tokens, float temperature, int top_k,
    float top_p, float repeat_penalty, int repeat_last_n, bool do_sample, uint64_t seed,
    int eos_token_id, const forge::SpeculativeConfig& spec_cfg = forge::SpeculativeConfig{},
    forge::PrefixCache* prefix_cache = nullptr, std::string* out_text = nullptr,
    bool capture_operators = false);

GenerationStats generate_batch(
    forge::InferenceContext& ctx, const forge::Tokenizer& tokenizer,
    const std::vector<int32_t>& prompt_tokens, int max_new_tokens, float temperature, int top_k,
    float top_p, float repeat_penalty, int repeat_last_n, bool do_sample, uint64_t seed,
    int eos_token_id, const forge::SpeculativeConfig& spec_cfg = forge::SpeculativeConfig{},
    forge::PrefixCache* prefix_cache = nullptr, std::string* out_text = nullptr,
    bool capture_operators = false);

/// Publishes the engine-side dashboard gauges (KV occupancy, prefix-cache hit
/// rate) from the thread that owns the context.
///
/// Lives in forge_infer's MetricsRegistry rather than being read on demand for
/// the same reason forge-server does it this way: `KVCache::active_bytes()` and
/// `num_free_slots()` walk their cell tables with NO lock, so a dashboard thread
/// polling them directly would be racing the inference thread. Publishing from
/// here means the dashboard only ever reads an already-finished snapshot.
///
/// `sessions` is 1 in interactive mode (one conversation per process) and 0 for
/// one-shot / --bench, matching the server's semantics where the count comes
/// from its session table. The active-request count is NOT a parameter:
/// MetricsRegistry derives it from the number of live RequestScopes, which is
/// what fixed one-shot mode reporting 0 active requests for a whole generation.
void publish_cli_engine_gauges(forge::InferenceContext& ctx, const forge::PrefixCache* prefix_cache,
                               int sessions);

/// Fills `g` with the current KV geometry and prefix-cache counts WITHOUT
/// publishing it. Split out so the dashboard's live hook can refresh the gauges
/// mid-generation from this thread -- the only thread allowed to read them --
/// without duplicating the field mapping.
void fill_cli_engine_gauges(forge::InferenceContext& ctx, const forge::PrefixCache* prefix_cache,
                            int sessions, forge::EngineGauges& g);

// ============================================================================
// Interactive chat
// ============================================================================

void interactive_chat(forge::InferenceContext& ctx, forge::Model& model,
                      forge::Tokenizer& tokenizer, forge::VisionEncoder* vision,
                      const CliArgs& args);

// ============================================================================
// Utility
// ============================================================================

std::string format_bytes(size_t bytes);
std::string trim(const std::string& s);
void print_logo();
void print_model_info(const forge::Model& model, const forge::Tokenizer& tokenizer);
void run_benchmark(forge::InferenceContext& ctx, const forge::Tokenizer& tokenizer,
                   int n_gpu_layers);
std::vector<float> encode_image(forge::VisionEncoder& vision, const std::string& image_path,
                                int& num_tokens);

// Global interrupt flag
extern volatile bool g_interrupted;
