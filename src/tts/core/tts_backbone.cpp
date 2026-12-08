// ============================================================================
// Shared TTS backbone runtime (see tts_backbone.h).
// ============================================================================

#include "forge/tts/tts_backbone.h"

#include <cstring>
#include <memory>
#include <vector>

#include "forge/arch_registry.h"
#include "forge/context.h"
#include "forge/engine.h"
#include "forge/engines/transformer_engine.h"
#include "forge/gguf_model.h"
#include "forge/inference/forward_request.h"
#include "forge/logger.h"
#include "forge/model.h"
#include "forge/model_loader.h"
#include "forge/ninf_model.h"
#include "forge/tokenizer.h"

#ifdef USE_CUDA
#    include <cuda_runtime.h>
#endif

namespace forge {

namespace {

size_t dtype_elem_size(DataType dt) {
    switch (dt) {
    case DataType::FP32:
        return 4;
    case DataType::BF16:
    case DataType::FP16:
        return 2;
    default:
        return 0;
    }
}

// Convert one row of `n` elements (any of FP32/BF16/F16) to FP32.
void convert_row_fp32(const void* src, DataType dt, int n, float* dst) {
    if (dt == DataType::FP32) {
        memcpy(dst, src, (size_t)n * sizeof(float));
        return;
    }
    const uint16_t* p = (const uint16_t*)src;
    if (dt == DataType::BF16) {
        for (int i = 0; i < n; ++i) {
            uint32_t bits = (uint32_t)p[i] << 16;
            dst[i] = *(float*)&bits;
        }
        return;
    }
    // F16 (values in these tables are normal; subnormals still handled).
    for (int i = 0; i < n; ++i) {
        uint32_t sign = (uint32_t)(p[i] & 0x8000) << 16;
        uint32_t exp = (p[i] >> 10) & 0x1F;
        uint32_t man = p[i] & 0x3FF;
        uint32_t out;
        if (exp == 0) {
            if (man == 0) {
                out = sign;
            } else {
                uint32_t e = 127 - 15 + 1;
                uint32_t m = man;
                while (!(m & 0x400)) {
                    m <<= 1;
                    e--;
                }
                m &= 0x3FF;
                out = sign | (e << 23) | (m << 13);
            }
        } else if (exp == 0x1F) {
            out = sign | 0x7F800000u | (man << 13);
        } else {
            out = sign | ((exp - 15 + 127) << 23) | (man << 13);
        }
        dst[i] = *(float*)&out;
    }
}

// Process-wide one-off registration of the model loaders a TTS checkpoint can
// arrive as. Safe to call multiple times (and from multiple families).
void ensure_model_loaders() {
    static bool done = false;
    if (done)
        return;
    auto& reg = ModelLoaderRegistry::instance();
    if (reg.supported_formats().empty()) {
        reg.register_loader("ninf",
                            []() -> ModelLoaderPtr { return std::make_unique<NinfModel>(); });
        reg.register_loader("gguf",
                            []() -> ModelLoaderPtr { return std::make_unique<GgufModel>(); });
    }
    done = true;
}

#ifdef USE_CUDA
// Reused pinned staging buffer for per-token logits/hidden readback. A pageable
// D2H of a ~620 KB logits row costs ~1.5 ms, which is a visible slice of a TTS
// decode step.
float* pinned_row_buffer(int n) {
    static float* buf = nullptr;
    static int cap = 0;
    if (cap < n) {
        if (buf)
            cudaFreeHost(buf);
        buf = nullptr;
        cap = 0;
        if (cudaMallocHost((void**)&buf, (size_t)n * sizeof(float)) == cudaSuccess)
            cap = n;
    }
    return buf;
}
#endif

// Copies the last row of a [rows, n] logits/hidden tensor into `dst`.
bool copy_last_row(const TensorPtr& t, int n, float* dst) {
    const int rows = (int)t->shape()[0];
    return TtsBackbone::read_row(t, rows - 1, n, dst);
}

}  // namespace

// ----------------------------------------------------------------------------

BackboneLoadOptions backbone_options_from(const BackboneConfig& cfg) {
    BackboneLoadOptions opt;
    opt.n_gpu_layers = cfg.n_gpu_layers;
    opt.threads = cfg.threads;
    opt.kv_max_seq_len = cfg.kv_max_seq_len;
    opt.use_cuda_graph = cfg.use_cuda_graph;
    return opt;
}

// ----------------------------------------------------------------------------

struct TtsBackbone::Impl {
    Model model;
    Tokenizer tokenizer;
    // Member order matters: ctx references model.
    std::unique_ptr<InferenceContext> ctx;
    int vocab = 0;
    int hidden = 0;
    bool loaded = false;
};

TtsBackbone::TtsBackbone() : impl_(new Impl) {}
TtsBackbone::~TtsBackbone() = default;
TtsBackbone::TtsBackbone(TtsBackbone&&) noexcept = default;
TtsBackbone& TtsBackbone::operator=(TtsBackbone&&) noexcept = default;

bool TtsBackbone::loaded() const {
    return impl_->loaded;
}
Model& TtsBackbone::model() {
    return impl_->model;
}
Tokenizer& TtsBackbone::tokenizer() {
    return impl_->tokenizer;
}
InferenceContext& TtsBackbone::context() {
    return *impl_->ctx;
}
int TtsBackbone::vocab() const {
    return impl_->vocab;
}
int TtsBackbone::hidden() const {
    return impl_->hidden;
}

bool TtsBackbone::load(const std::string& model_path, const BackboneLoadOptions& opt,
                       std::string* err) {
    auto fail = [&](const std::string& m) {
        if (err)
            *err = m;
        LOG_ERROR(m);
        return false;
    };

    // Pull arch_registrations.o into the link (its static auto-registrations
    // for engines / config parsers run on load).
    force_link_arch_registrations();
    ensure_model_loaders();

    if (!impl_->tokenizer.load_from_gguf(model_path)) {
        return fail("tts backbone: failed to load tokenizer from " + model_path);
    }
    if (!impl_->model.load(model_path, opt.n_gpu_layers)) {
        return fail("tts backbone: failed to load " + model_path);
    }
    const auto& mcfg = impl_->model.config();
    LOG_INFO("tts backbone: arch=" + mcfg.arch_type + " layers=" + std::to_string(mcfg.num_layers) +
             " hidden=" + std::to_string(mcfg.hidden_dim) +
             " vocab=" + std::to_string(mcfg.vocab_size));

    impl_->ctx = std::make_unique<InferenceContext>(impl_->model);
    {
        auto& p = impl_->ctx->params_mut();
        // ContextParams defaults to CUDA + all layers on GPU; follow the
        // offload request instead.
        p.device = (opt.n_gpu_layers == 0) ? DeviceType::CPU : DeviceType::CUDA;
        p.gpu_layers = opt.n_gpu_layers;
        if (opt.threads > 0) {
            p.n_threads = opt.threads;
            p.n_threads_batch = opt.threads;
        }
    }
    auto engine = EngineRegistry::instance().create(mcfg.arch_type, impl_->model, *impl_->ctx);
    if (!engine) {
        return fail("tts backbone: no engine for arch '" + mcfg.arch_type + "'");
    }
    impl_->ctx->set_engine(std::move(engine));
    // Engines do NOT auto-apply the offload request: layer_devices_ stays empty
    // and layer_device() falls back to model_.device() (CUDA). Set placement
    // explicitly, as forge-cli does.
    impl_->ctx->engine()->set_gpu_layers(opt.n_gpu_layers);
    if (auto* te = dynamic_cast<TransformerEngine*>(impl_->ctx->engine())) {
        // The backbone feeds a continuous hidden state / codec to the audio
        // decoder, so quantized KV (engine default Q8_0) injects avoidable
        // error into every frame; the reference implementations run f16.
        te->set_kv_cache_dtype(KVCacheDType::F16);
        te->set_kv_cache_max_seq_len(opt.kv_max_seq_len);
        // One-token decode issues ~420 kernel launches per step; on WSL2 that
        // host-side launch cost rivals the weight stream itself.
        if (opt.n_gpu_layers != 0 && opt.use_cuda_graph) {
            te->set_use_graph(true);
            te->set_cuda_graph_enabled(true);
        }
        if (opt.lm_head_rows > 0) {
            te->set_lm_head_window(opt.lm_head_start, opt.lm_head_rows);
            LOG_INFO("tts backbone: LM head window [" + std::to_string(opt.lm_head_start) + ", " +
                     std::to_string(opt.lm_head_start + opt.lm_head_rows) + ")");
        }
    }
    if (!impl_->ctx->init_kv_cache()) {
        return fail("tts backbone: KV cache init failed");
    }

    impl_->vocab = mcfg.vocab_size;
    impl_->hidden = mcfg.hidden_dim;
    impl_->loaded = true;
    return true;
}

bool TtsBackbone::forward_ids(const std::vector<int32_t>& ids, int64_t start_pos,
                              std::vector<float>* logits, std::string* err) {
    auto in = std::make_shared<Tensor>(DataType::INT32, std::vector<int64_t>{(int64_t)ids.size()},
                                       DeviceType::CPU);
    memcpy(in->data(), ids.data(), ids.size() * sizeof(int32_t));
    if (impl_->ctx->device() == DeviceType::CUDA)
        in->to_device(DeviceType::CUDA);

    ForwardRequest req = ForwardRequest::from_ids(in, start_pos);
    req.return_all_logits = false;
    TensorPtr out = impl_->ctx->engine()->forward_request(req);
    if (!out) {
        if (err)
            *err = "tts backbone: forward returned null logits";
        return false;
    }
    logits->resize((size_t)out->shape().back());
    if (!copy_last_row(out, (int)logits->size(), logits->data())) {
        if (err)
            *err = "tts backbone: failed to read the logits row";
        return false;
    }
    return true;
}

bool TtsBackbone::forward_embeddings(const float* rows, int n_rows, int64_t start_pos,
                                     std::vector<float>* logits, std::vector<float>* hidden_out,
                                     std::string* err) {
    auto emb = std::make_shared<Tensor>(Tensor::from_buffer(
        (void*)rows, DataType::FP32, std::vector<int64_t>{n_rows, impl_->hidden}, DeviceType::CPU,
        /*own=*/false));
    ForwardRequest req = ForwardRequest::from_embedding(emb, n_rows, start_pos);
    req.return_all_logits = false;

    TensorPtr out = impl_->ctx->engine()->forward_request(req);
    if (!out) {
        if (err)
            *err = "tts backbone: forward returned null logits";
        return false;
    }
    if (logits) {
        logits->resize((size_t)out->shape().back());
        if (!copy_last_row(out, (int)logits->size(), logits->data())) {
            if (err)
                *err = "tts backbone: failed to read the logits row";
            return false;
        }
    }
    if (hidden_out) {
        TensorPtr hid = impl_->ctx->engine()->take_last_hidden();
        if (!hid) {
            if (err)
                *err = "tts backbone: engine did not expose the last hidden state";
            return false;
        }
        hidden_out->resize((size_t)impl_->hidden);
        if (!copy_last_row(hid, impl_->hidden, hidden_out->data())) {
            if (err)
                *err = "tts backbone: failed to read the hidden row";
            return false;
        }
    }
    return true;
}

void TtsBackbone::reset() {
    impl_->ctx->reset();
}

bool TtsBackbone::read_row(const TensorPtr& table, int64_t row, int n, float* dst) {
    if (table->device() == DeviceType::CPU) {
        const size_t es = dtype_elem_size(table->dtype());
        if (es == 0)
            return false;
        const int64_t stride = table->strides().empty() ? n : table->strides()[0];
        const char* base = (const char*)table->data() + (size_t)row * (size_t)stride * es;
        convert_row_fp32(base, table->dtype(), n, dst);
        return true;
    }
#ifdef USE_CUDA
    if (table->dtype() == DataType::FP32) {
        float* staging = pinned_row_buffer(n);
        if (staging) {
            auto view = table->slice(0, row, row + 1);
            cudaMemcpyAsync(staging, view.data(), (size_t)n * sizeof(float), cudaMemcpyDeviceToHost,
                            0);
            cudaStreamSynchronize(0);
            memcpy(dst, staging, (size_t)n * sizeof(float));
            return true;
        }
    }
#endif
    auto view = table->slice(0, row, row + 1);
    Tensor cpu(view.dtype(), view.shape(), DeviceType::CPU);
    cpu.copy_from(view);
    convert_row_fp32(cpu.data(), view.dtype(), n, dst);
    return true;
}

}  // namespace forge
