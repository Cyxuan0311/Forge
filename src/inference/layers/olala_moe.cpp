#include "forge/inference/layers/olala_moe.h"

#include "forge/perf_profiler.h"

#ifdef USE_CUDA
#    include <cuda_runtime.h>

#    include "forge/cuda_kernels.h"
#    include "forge/cuda_olala.h"
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <type_traits>
#include <unordered_map>
#include <vector>

#include "cpu/common/thread_pool.h"
#include "cpu/simd.h"  // x86 quant GEMV kernels (gemv_q8_0 / gemv_q6_K ...)
#include "forge/inference/tensor_device_utils.h"
#include "forge/operator_matmul.h"
#include "forge/quant_traits.h"

namespace forge {

namespace {
inline float sigmoid_f(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

// Cache dequantized FP32 weights by source data pointer. Without this, the
// 256-expert up/down tensors (~300 MB FP32) are dequantized on EVERY layer and
// EVERY token, costing hundreds of ms per decode step. Weights are immutable,
// so a pointer-keyed cache is safe and amortizes the cost to once per process.
struct DequantCache {
    std::mutex mu;
    std::unordered_map<const void*, std::shared_ptr<std::vector<float>>> map;
    // Keep only a handful of big (expert) tensors: each is ~150MB FP32, so a
    // full 36-layer cache would exceed system RAM. A small LRU suffices since
    // forward is layer-major (all tokens of a layer run consecutively).
    std::vector<const void*> order;
    static constexpr size_t kMaxEntries = 8;
};
static DequantCache& dequant_cache() {
    static DequantCache c;
    return c;
}
// caller holds dequant_cache().mu
static void cache_touch(const void* key) {
    auto& c = dequant_cache();
    c.order.push_back(key);
    if (c.order.size() > DequantCache::kMaxEntries) {
        const void* old = c.order.front();
        c.order.erase(c.order.begin());
        c.map.erase(old);
    }
}

const std::vector<float>* cached_f32(const TensorPtr& t) {
    if (!t)
        return nullptr;
    auto cpu = ensure_cpu(t);
    const void* key = cpu->data();
    auto& c = dequant_cache();
    std::lock_guard<std::mutex> lk(c.mu);
    auto it = c.map.find(key);
    if (it != c.map.end())
        return it->second.get();
    auto v = std::make_shared<std::vector<float>>();
    // dequantize (shared implementation reused below)
    auto make = [&](std::vector<float>& out) {
        out.resize(cpu->numel());
        if (cpu->dtype() == DataType::FP32) {
            std::memcpy(out.data(), cpu->data(), cpu->numel() * sizeof(float));
        } else if (cpu->dtype() == DataType::BF16) {
            const uint16_t* b = static_cast<const uint16_t*>(cpu->data());
            for (size_t i = 0; i < cpu->numel(); ++i) {
                uint32_t u = (uint32_t)b[i] << 16;
                std::memcpy(&out[i], &u, 4);
            }
        } else {
            auto f = ops::dequantize_weight(cpu);
            auto fc = ensure_cpu(f);
            out.resize(fc->numel());
            std::memcpy(out.data(), fc->data(), fc->numel() * sizeof(float));
        }
    };
    make(*v);
    c.map[key] = v;
    cache_touch(key);
    return v.get();
}

const std::vector<float>* cached_f32_nd(const TensorPtr& t) {
    if (!t)
        return nullptr;
    auto cpu = ensure_cpu(t);
    const void* key = cpu->data();
    auto& c = dequant_cache();
    std::lock_guard<std::mutex> lk(c.mu);
    auto it = c.map.find(key);
    if (it != c.map.end())
        return it->second.get();
    auto v = std::make_shared<std::vector<float>>();
    if (cpu->dtype() == DataType::FP32) {
        v->resize(cpu->numel());
        std::memcpy(v->data(), cpu->data(), cpu->numel() * sizeof(float));
    } else {
        auto fn = get_dequant_row_fn(cpu->dtype());
        const int64_t rows_dim = cpu->ndim() >= 2 ? cpu->shape()[cpu->ndim() - 1] : cpu->numel();
        const int row_len = (int)rows_dim, n_rows = (int)(cpu->numel() / rows_dim);
        v->resize(cpu->numel());
        const uint8_t* qd = static_cast<const uint8_t*>(cpu->data());
        cpu::parallel_for(n_rows,
                          [&](int n) { fn(qd, v->data() + (size_t)n * row_len, row_len, n); });
    }
    c.map[key] = v;
    cache_touch(key);
    return v.get();
}

std::vector<float> to_f32_vec(const TensorPtr& t) {
    std::vector<float> v;
    if (!t)
        return v;
    auto cpu = ensure_cpu(t);
    v.resize(cpu->numel());
    if (cpu->dtype() == DataType::FP32) {
        std::memcpy(v.data(), cpu->data(), cpu->numel() * sizeof(float));
    } else if (cpu->dtype() == DataType::BF16) {
        // BF16 is the high 16 bits of FP32. dequantize_weight leaves BF16
        // untouched, so reading it as FP32 yields NaN -- expand explicitly.
        const uint16_t* b = static_cast<const uint16_t*>(cpu->data());
        v.resize(cpu->numel());
        for (size_t i = 0; i < cpu->numel(); ++i) {
            uint32_t u = (uint32_t)b[i] << 16;
            std::memcpy(&v[i], &u, sizeof(float));
        }
    } else if (cpu->dtype() == DataType::FP16) {
        const uint16_t* h = static_cast<const uint16_t*>(cpu->data());
        v.resize(cpu->numel());
        for (size_t i = 0; i < cpu->numel(); ++i) {
            uint32_t sign = (h[i] >> 15) & 1, exp = (h[i] >> 10) & 0x1f, mant = h[i] & 0x3ff;
            uint32_t u;
            if (exp == 0)
                u = (sign << 31) | (mant == 0 ? 0 : 0x38800000u) |
                    (mant << 13);  // approx subnormal
            else if (exp == 31)
                u = (sign << 31) | 0x7f800000u | (mant << 13);
            else
                u = (sign << 31) | ((exp + 112) << 23) | (mant << 13);
            std::memcpy(&v[i], &u, sizeof(float));
        }
    } else {
        auto f = ops::dequantize_weight(cpu);
        auto fc = ensure_cpu(f);
        v.resize(fc->numel());
        std::memcpy(v.data(), fc->data(), fc->numel() * sizeof(float));
    }
    return v;
}

// Dequantize an arbitrary-rank quantized tensor by treating the last dim as
// the row length (ggml quantization blocks live along the last/innermost dim).
// ops::dequantize_weight assumes 2D and overflows on the 3D expert tensors.
std::vector<float> to_f32_nd(const TensorPtr& t) {
    std::vector<float> v;
    if (!t)
        return v;
    auto cpu = ensure_cpu(t);
    if (cpu->dtype() == DataType::FP32) {
        v.resize(cpu->numel());
        std::memcpy(v.data(), cpu->data(), cpu->numel() * sizeof(float));
        return v;
    }
    auto fn = get_dequant_row_fn(cpu->dtype());
    if (!fn)
        return v;
    const int64_t rows_dim = cpu->ndim() >= 2 ? cpu->shape()[cpu->ndim() - 1] : cpu->numel();
    const int row_len = static_cast<int>(rows_dim);
    const int64_t n_rows = cpu->numel() / rows_dim;
    v.resize(cpu->numel());
    const uint8_t* qd = static_cast<const uint8_t*>(cpu->data());
    cpu::parallel_for(static_cast<int>(n_rows),
                      [&](int n) { fn(qd, v.data() + (size_t)n * row_len, row_len, n); });
    return v;
}

#ifdef USE_AVX2
// Fused top-k expert up+down GEMVs in just TWO thread-pool regions (instead
// of 2*k separate ones), with the latent activation quantized ONCE and reused
// across all experts. Each expert's up/down slabs are independent, so work is
// parallelized over (expert, output-row) pairs.
//   up:   Q8_0 [n_ff, n_lat] slab @ latr        -> upbuf, then relu2 -> tmp
//   down: Q5_K/Q6_K [n_lat, n_ff] slab @ tmp   -> dnplace, weighted sum
static void fused_expert_gemvs(const std::vector<int>& sel, const std::vector<float>& wt,
                               const float* latr, const uint8_t* up_q, size_t up_slab_bytes,
                               const uint8_t* dn_q, size_t dn_slab_bytes, DataType dn_dt, int k,
                               int n_lat, int n_ff, float* routed) {
    constexpr int Q8_0_BLOCK = 32, Q8_0_BYTES = 34, QK = 256;
    const int nb32 = (n_lat + Q8_0_BLOCK - 1) / Q8_0_BLOCK;
    const int nbK = (n_ff + QK - 1) / QK;
    const int dn_bs = (dn_dt == DataType::Q6_K) ? 210 : 176;
    const size_t up_row = (size_t)nb32 * Q8_0_BYTES;
    const size_t dn_row = (size_t)nbK * dn_bs;

    // 1) latent -> Q8_0 activation, quantized ONCE for all experts
    cpu::scratch_vec<cpu::block_q8_0_act> q8_lat(nb32);
    cpu::quantize_row_q8_0_act(latr, q8_lat.data(), n_lat);

    std::vector<float> upbuf((size_t)k * n_ff);
    cpu::parallel_for_chunks(k * n_ff, 64, [&](int lo, int hi) {
        for (int idx = lo; idx < hi; ++idx) {
            int e = idx / n_ff, j = idx % n_ff;
            const uint8_t* wr = up_q + (size_t)sel[e] * up_slab_bytes + (size_t)j * up_row;
            upbuf[idx] = cpu::vec_dot_q8_0_q8_0_avx2(wr, q8_lat.data(), nb32);
        }
    });

    // 2) relu2 + per-expert Q8_K activation (tiny, serial between regions)
    cpu::scratch_vec<cpu::block_q8_K> q8_tmp((size_t)k * nbK);
    std::vector<float> tmp(n_ff);
    for (int e = 0; e < k; ++e) {
        const float* ue = upbuf.data() + (size_t)e * n_ff;
        for (int j = 0; j < n_ff; ++j) {
            float r = ue[j] > 0 ? ue[j] : 0;
            tmp[j] = r * r;
        }
        cpu::quantize_row_q8_K(tmp.data(), q8_tmp.data() + (size_t)e * nbK, n_ff);
    }

    // 3) down GEMVs for all experts in ONE thread region
    std::vector<float> dn((size_t)k * n_lat);
    cpu::parallel_for_chunks(k * n_lat, 64, [&](int lo, int hi) {
        for (int idx = lo; idx < hi; ++idx) {
            int e = idx / n_lat, i = idx % n_lat;
            const uint8_t* wr = dn_q + (size_t)sel[e] * dn_slab_bytes + (size_t)i * dn_row;
            const cpu::block_q8_K* q8 = q8_tmp.data() + (size_t)e * nbK;
            dn[idx] = (dn_dt == DataType::Q6_K) ? cpu::dot_q6_K_q8_K_avx2(wr, q8, nbK)
                                                : cpu::dot_q5_K_q8_K_avx2(wr, q8, nbK);
        }
    });

    for (int e = 0; e < k; ++e)
        for (int i = 0; i < n_lat; ++i)
            routed[i] += wt[e] * dn[(size_t)e * n_lat + i];
}
#endif  // USE_AVX2

// y[r] = sum_k W[r,k]*x[k], W is FP32 [rows, K] contiguous.
void gemv(const float* W, const float* x, float* y, int rows, int K) {
    cpu::parallel_for(rows, [&](int r) {
        const float* wr = W + (size_t)r * K;
        double s = 0.0;
        for (int k = 0; k < K; ++k)
            s += (double)wr[k] * x[k];
        y[r] = (float)s;
    });
}

// Quantized GEMV on a single 2D weight slab [N,K] (K quant-block aligned).
// Avoids the 150-300 MB FP32 dequantization of the full expert tensor.
bool gemv_quant(DataType dt, const void* w, const float* x, float* y, int K, int N) {
#ifdef USE_AVX2
    const uint8_t* qb = static_cast<const uint8_t*>(w);
    switch (dt) {
    case DataType::Q8_0:
        cpu::gemv_q8_0_maddubs_transB_avx2(x, qb, y, 1, K, N);
        return true;
    case DataType::Q6_K:
        cpu::gemv_q6_K_transB_avx2(x, qb, y, 1, K, N);
        return true;
    case DataType::Q5_K:
        if (std::getenv("OLALA_NO_Q5K_EXPERT"))
            return false;
        ops::gemv_q5_k_transB_avx2(x, qb, y, 1, K, N);
        return true;
    default:
        return false;  // caller falls back to FP32 dequant
    }
#else
    // These quantized CPU GEMVs are x86 AVX2-only. Returning false makes the
    // caller use the portable dequantize + scalar GEMV path on ARM/PPC.
    (void)dt;
    (void)w;
    (void)x;
    (void)y;
    (void)K;
    (void)N;
    return false;
#endif
}

// Dequantize a single quantized slab [rows, K] into FP32 (fallback path).
std::vector<float> dequantize_2d(const uint8_t* q, DataType dt, int64_t rows, int K) {
    std::vector<float> v((size_t)rows * K);
    auto fn = get_dequant_row_fn(dt);
    if (fn)
        for (int64_t r = 0; r < rows; ++r)
            fn(q, v.data() + (size_t)r * K, K, (int)r);
    return v;
}
}  // namespace

TensorPtr olala_moe(const TensorPtr& x_in, const LayerExecutionContext& lctx) {
#ifdef USE_CUDA
    if (x_in->device() == DeviceType::CUDA)
        return olala_moe_cuda(x_in, lctx);
#endif
    const auto& cfg = lctx.config;
    const auto& lw = lctx.weights;
    const int seq_len = lctx.seq_len();
    const int n_embd = static_cast<int>(x_in->shape()[1]);
    const int n_lat = cfg.moe_latent_size;
    const int n_ff = cfg.expert_feed_forward_length;            // 768
    const int n_ff_sh = cfg.expert_shared_feed_forward_length;  // 1536
    const int n_expert = cfg.n_expert;
    const int k = cfg.n_expert_used;
    const float w_scale = cfg.moe_weights_scale;

    TensorPtr w_ld = lw.get("ffn_latent_down"), w_r = lw.get("ffn_gate_inp");
    TensorPtr r_bias = lw.get("ffn_exp_probs_b");
    TensorPtr w_up = lw.get("ffn_up_exps"), w_down = lw.get("ffn_down_exps");
    TensorPtr w_lu = lw.get("ffn_latent_up");
    TensorPtr w_us = lw.get("ffn_up_shexp"), w_ds = lw.get("ffn_down_shexp");
    if (!w_ld || !w_r || !r_bias || !w_up || !w_down || !w_lu || !w_us || !w_ds)
        return nullptr;

    auto nc = ensure_cpu(x_in);
    const float* xd = static_cast<const float*>(nc->data());

    // 2D projections via matmul_transB (handles quant)
    auto proj2d = [&](const TensorPtr& w) {
        auto p = ops::matmul_transB(nc, w);
        auto c = ensure_cpu(p);
        return std::vector<float>(static_cast<const float*>(c->data()),
                                  static_cast<const float*>(c->data()) + c->numel());
    };
    auto lat = proj2d(w_ld);
    auto logits = proj2d(w_r);
    auto ush = proj2d(w_us);

    const std::vector<float>* bias = cached_f32(r_bias);
    const std::vector<float>* lu = cached_f32(w_lu);
    const std::vector<float>* ds = cached_f32(w_ds);
    if (!bias || !lu || !ds)
        return nullptr;
    // Expert weights stay quantized: no 150-300 MB FP32 dequant per layer.
    auto w_up_cpu = ensure_cpu(w_up), w_dn_cpu = ensure_cpu(w_down);
    const uint8_t* up_q = static_cast<const uint8_t*>(w_up_cpu->data());
    const uint8_t* dn_q = static_cast<const uint8_t*>(w_dn_cpu->data());
    // byte size of one expert slab [n_ff, n_lat] / [n_lat, n_ff]
    const int64_t up_slab_el = (int64_t)n_ff * n_lat;
    const int64_t dn_slab_el = (int64_t)n_lat * n_ff;
    const size_t up_slab_bytes = compute_quantized_bytes(up_slab_el, w_up_cpu->dtype());
    const size_t dn_slab_bytes = compute_quantized_bytes(dn_slab_el, w_dn_cpu->dtype());

    auto out = std::make_shared<Tensor>(
        DataType::FP32, std::vector<int64_t>{seq_len, (int64_t)n_embd}, DeviceType::CPU);
    float* od = static_cast<float*>(out->data());

    // NOTE: ThreadPool is not re-entrant (dispatch uses shared members), so do
    // NOT wrap this in parallel_for: gemv() below calls parallel_for itself.
    // Iterate tokens serially; gemv parallelizes each GEMV independently.
    for (int t = 0; t < seq_len; ++t) {
        const float* xr = xd + (size_t)t * n_embd;
        const float* lr = logits.data() + (size_t)t * n_expert;
        (void)xr;
        // routing: scores = sigmoid(logit)+bias, top-k greedy (ties -> lower idx)
        std::vector<float> scores(n_expert);
        std::vector<char> taken(n_expert, 0);
        for (int e = 0; e < n_expert; ++e)
            scores[e] = sigmoid_f(lr[e]) + (*bias)[e];
        std::vector<int> sel(k);
        for (int i = 0; i < k; ++i) {
            int best = -1;
            float bv = -1e30f;
            for (int e = 0; e < n_expert; ++e)
                if (!taken[e] && scores[e] > bv) {
                    bv = scores[e];
                    best = e;
                }
            if (best < 0)
                best = i;
            taken[best] = 1;
            sel[i] = best;
        }
        float sumw = 0.0f;
        std::vector<float> wt(k);
        for (int i = 0; i < k; ++i) {
            wt[i] = sigmoid_f(lr[sel[i]]);
            sumw += wt[i];
        }
        if (sumw < 6.103515625e-5f)
            sumw = 6.103515625e-5f;
        for (int i = 0; i < k; ++i)
            wt[i] = (wt[i] / sumw) * w_scale;

        // routed sum in latent space
        std::vector<float> routed(n_lat, 0.0f);
        const float* latr = lat.data() + (size_t)t * n_lat;
        std::vector<float> upbuf(n_ff), dnplace(n_lat), tmp(n_ff);
        PERF_SCOPE("olala/moe_experts_cpu");
#ifdef USE_AVX2
        if (!std::getenv("OLALA_NO_FUSED_EXPERTS") && w_up_cpu->dtype() == DataType::Q8_0 &&
            (w_dn_cpu->dtype() == DataType::Q5_K || w_dn_cpu->dtype() == DataType::Q6_K)) {
            fused_expert_gemvs(sel, wt, latr, up_q, up_slab_bytes, dn_q, dn_slab_bytes,
                               w_dn_cpu->dtype(), k, n_lat, n_ff, routed.data());
        } else
#endif
            for (int i = 0; i < k; ++i) {
                int e = sel[i];
                const uint8_t* Wup = up_q + (size_t)e * up_slab_bytes;
                const uint8_t* Wdn = dn_q + (size_t)e * dn_slab_bytes;
                if (!gemv_quant(w_up_cpu->dtype(), Wup, latr, upbuf.data(), n_lat, n_ff)) {
                    // fallback (should not happen for Q8_0 up)
                    auto tmpq = dequantize_2d(Wup, w_up_cpu->dtype(), n_ff, n_lat);
                    gemv(tmpq.data(), latr, upbuf.data(), n_ff, n_lat);
                }
                for (int j = 0; j < n_ff; ++j) {
                    float r = upbuf[j] > 0 ? upbuf[j] : 0;
                    tmp[j] = r * r;
                }
                if (!gemv_quant(w_dn_cpu->dtype(), Wdn, tmp.data(), dnplace.data(), n_ff, n_lat)) {
                    auto tmpq = dequantize_2d(Wdn, w_dn_cpu->dtype(), n_lat, n_ff);
                    gemv(tmpq.data(), tmp.data(), dnplace.data(), n_lat, n_ff);
                }
                for (int j = 0; j < n_lat; ++j)
                    routed[j] += wt[i] * dnplace[j];
            }

        // latent up -> n_embd
        float* outr = od + (size_t)t * n_embd;
        gemv(lu->data(), routed.data(), outr, n_embd, n_lat);

        // shared expert: relu2(ush) -> ds -> n_embd, added
        const float* ur = ush.data() + (size_t)t * n_ff_sh;
        std::vector<float> uact(n_ff_sh);
        for (int j = 0; j < n_ff_sh; ++j) {
            float r = ur[j] > 0 ? ur[j] : 0;
            uact[j] = r * r;
        }
        std::vector<float> dsh(n_embd);
        gemv(ds->data(), uact.data(), dsh.data(), n_embd, n_ff_sh);
        for (int j = 0; j < n_embd; ++j)
            outr[j] += dsh[j];
    }

    if (std::getenv("OLALA_DUMP_Y")) {
        FILE* f = std::fopen("/tmp/ol_my_mlp.bin", "wb");
        if (f) {
            fwrite(od, sizeof(float), (size_t)seq_len * n_embd, f);
            fclose(f);
        }
    }
    return out;
}

#ifdef USE_CUDA
namespace {
TensorPtr mg(std::vector<int64_t> shape) {
    return std::make_shared<Tensor>(DataType::FP32, std::move(shape), DeviceType::CUDA);
}
}  // namespace
TensorPtr olala_moe_cuda(const TensorPtr& x_in, const LayerExecutionContext& lctx) {
    const auto& cfg = lctx.config;
    const auto& lw = lctx.weights;
    const int L = lctx.seq_len();
    const int n_embd = (int)x_in->shape()[1];
    const int n_lat = cfg.moe_latent_size, n_ff = cfg.expert_feed_forward_length;
    const int n_ff_sh = cfg.expert_shared_feed_forward_length;
    const int ne = cfg.n_expert, k = cfg.n_expert_used;
    const float w_scale = cfg.moe_weights_scale;
    cudaStream_t stream = 0;

    TensorPtr w_ld = lw.get("ffn_latent_down"), w_r = lw.get("ffn_gate_inp");
    TensorPtr rb = lw.get("ffn_exp_probs_b");
    TensorPtr w_up = lw.get("ffn_up_exps"), w_dn = lw.get("ffn_down_exps");
    TensorPtr w_lu = lw.get("ffn_latent_up");
    TensorPtr w_us = lw.get("ffn_up_shexp"), w_ds = lw.get("ffn_down_shexp");
    if (!w_ld || !w_r || !rb || !w_up || !w_dn || !w_lu || !w_us || !w_ds)
        return nullptr;
    auto on_gpu = [&](const TensorPtr& w) {
        if (w->device() == DeviceType::CUDA)
            return w;
        auto g = std::make_shared<Tensor>(w->dtype(), w->shape(), DeviceType::CUDA);
        g->copy_from(*w);
        return g;
    };

    // 1) projections
    TensorPtr lat, logits, ush;
    {
        PERF_SCOPE("olala/moe_w_ld");
        lat = ops::matmul_transB(x_in, on_gpu(w_ld));
    }
    {
        PERF_SCOPE("olala/moe_w_r");
        logits = ops::matmul_transB(x_in, on_gpu(w_r));
    }
    {
        PERF_SCOPE("olala/moe_w_us");
        ush = ops::matmul_transB(x_in, on_gpu(w_us));
    }

    // 2) router (Olala math == llama.cpp router: sigmoid(logit)+bias select,
    //    weight=sigmoid(logit)/sum*w_scale). n_group=1, norm_w=1.
    auto idx = mg({(int64_t)L * k});  // need int tensor; allocate as int32 via raw
    // allocate int indices separately
    auto idx_t = std::make_shared<Tensor>(DataType::INT32, std::vector<int64_t>{(int64_t)L * k},
                                          DeviceType::CUDA);
    auto wt = mg({(int64_t)L * k});
    auto rb_g = on_gpu(rb);
    {
        PERF_SCOPE("olala/moe_router");
        cuda::launch_moe_router_sigmoid((const float*)logits->data(), (const float*)rb_g->data(),
                                        (int*)idx_t->data(), (float*)wt->data(), ne, k, 1, 0, 1,
                                        w_scale, L, stream);
    }

    // 3) expert up: reuse gateup slots with gate=up (same Q8_0 weights).
    // out_gate is dummy, out_up holds per-slot up results [L*k, n_ff].
    auto dummy = mg({(int64_t)L * k * n_ff});
    auto upslots = mg({(int64_t)L * k * n_ff});
    {
        PERF_SCOPE("olala/moe_expert_up");
        cuda::launch_moe_expert_gateup_slots<DataType::Q8_0>(
            (const float*)lat->data(), (const void*)w_up->data(), (const void*)w_up->data(),
            (float*)dummy->data(), (float*)upslots->data(), (const int*)idx_t->data(), n_lat, n_ff,
            ne, k, L, stream);
    }

    // 4) relu2 per slot
    auto act = mg({(int64_t)L * k * n_ff});
    cuda::launch_olala_relu2((const float*)upslots->data(), (float*)act->data(),
                             (int)(L * k * n_ff), stream);

    // 5) expert down: per-slot input, weighted accumulate into [L,n_lat]
    PERF_SCOPE("olala/moe_expert_down");
    auto routed = mg({(int64_t)L, (int64_t)n_lat});
    cudaMemsetAsync(routed->data(), 0, (size_t)L * n_lat * sizeof(float), stream);
    // Olala Q5_K_M mixes Q6_K (early blocks) and Q5_K (later blocks) expert
    // down weights; dispatching by the actual dtype avoids reading a Q5_K
    // weight matrix with the wider Q6_K block layout (illegal memory access).
    // Row-parallel down: one (slot,row) per lane group instead of only the 3
    // Q6_K quant blocks occupying a warp. Partials are reduced in slot order.
    auto part = mg({(int64_t)L * k * n_lat});
    auto launch_down = [&](auto dtype_tag) {
        static constexpr DataType DT = decltype(dtype_tag)::value;
        cuda::launch_moe_expert_down_slots_v3<DT>(
            (const float*)act->data(), (const void*)w_dn->data(), (float*)routed->data(),
            (float*)part->data(), (const int*)idx_t->data(), (const float*)wt->data(), n_ff, n_lat,
            ne, k, L, stream);
    };
    if (w_dn->dtype() == DataType::Q6_K) {
        launch_down(std::integral_constant<DataType, DataType::Q6_K>{});
    } else if (w_dn->dtype() == DataType::Q5_K) {
        launch_down(std::integral_constant<DataType, DataType::Q5_K>{});
    } else {
        std::fprintf(stderr, "[olala] unsupported MoE down dtype %u\n", (unsigned)w_dn->dtype());
        return nullptr;
    }

    // 6) latent up -> n_embd
    auto out = ops::matmul_transB(routed, on_gpu(w_lu));  // [L,n_embd]

    // 7) shared expert: relu2(ush) -> down_shexp -> n_embd, added
    auto ush_act = mg({(int64_t)L, (int64_t)n_ff_sh});
    cuda::launch_olala_relu2((const float*)ush->data(), (float*)ush_act->data(), (int)(L * n_ff_sh),
                             stream);
    auto sh = ops::matmul_transB(ush_act, on_gpu(w_ds));  // [L,n_embd]
    // out += sh
    cuda::launch_add_bias((const float*)sh->data(), (float*)out->data(), (float*)out->data(),
                          (int)(L * n_embd), stream);
    return out;
}
#endif  // USE_CUDA

}  // namespace forge
