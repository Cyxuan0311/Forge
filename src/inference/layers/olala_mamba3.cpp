#include "forge/inference/layers/olala_mamba3.h"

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
#include <vector>

namespace {
constexpr float kPi = 3.14159265358979323846f;
}  // namespace

#include "cpu/common/thread_pool.h"
#include "forge/inference/tensor_device_utils.h"
#include "forge/operator_activation.h"
#include "forge/operator_elementwise.h"
#include "forge/operator_matmul.h"
#include "forge/operator_norm.h"

namespace forge {

namespace {

inline float softplus_f(float x) {
    // stable: max(x,0) + log(1+exp(-|x|))
    const float pos = x > 0.0f ? x : 0.0f;
    return pos + std::log(1.0f + std::exp(-std::fabs(x)));
}

// Load a weight tensor to a contiguous FP32 host vector.
std::vector<float> to_f32_vec(const TensorPtr& t) {
    std::vector<float> v;
    if (!t)
        return v;
    auto cpu = ensure_cpu(t);
    v.resize(cpu->numel());
    if (cpu->dtype() == DataType::FP32) {
        std::memcpy(v.data(), cpu->data(), cpu->numel() * sizeof(float));
    } else {
        // Quantized / bf16 / fp16: use the shared dequant path.
        auto f = ops::dequantize_weight(cpu);
        auto fc = ensure_cpu(f);
        v.resize(fc->numel());
        std::memcpy(v.data(), fc->data(), fc->numel() * sizeof(float));
    }
    return v;
}

}  // namespace

TensorPtr OlalaMamba3::apply(const TensorPtr& normed, const LayerExecutionContext& lctx) {
#ifdef USE_CUDA
    if (normed->device() == DeviceType::CUDA)
        return apply_cuda(normed, lctx);
#endif
    const auto& cfg = lctx.config;
    const auto& lw = lctx.weights;
    const auto& dims = memory_.dims();
    const int seq_len = lctx.seq_len();
    const int layer_idx = lctx.layer_idx;
    const int seq_id = lctx.request.seq_id;

    const int H = dims.num_heads;       // 48
    const int Dqk = dims.head_k_dim();  // 128
    const int Dv = dims.head_v_dim();   // 64
    const int R = dims.mimo_dim;        // 4
    const int A = dims.num_angles;      // 32
    const float eps = cfg.layer_norm_eps > 0 ? cfg.layer_norm_eps : 1e-6f;

    // Required weights.
    TensorPtr w_in = lw.get("ssm_in"), w_dyn = lw.get("ssm_in_dyn");
    TensorPtr b_norm = lw.get("ssm_b_norm"), c_norm = lw.get("ssm_c_norm");
    TensorPtr b_bias = lw.get("ssm_b_bias"), c_bias = lw.get("ssm_c_bias");
    TensorPtr mimo_x = lw.get("ssm_mimo_x"), mimo_z = lw.get("ssm_mimo_z");
    TensorPtr mimo_o = lw.get("ssm_mimo_o");
    TensorPtr dt_bias = lw.get("ssm_dt_bias"), d_skip = lw.get("ssm_d");
    TensorPtr wo = lw.get("wo");
    if (!w_in || !w_dyn || !b_norm || !c_norm || !b_bias || !c_bias || !mimo_x || !mimo_z ||
        !mimo_o || !dt_bias || !d_skip || !wo)
        return nullptr;

    // --- Input projections (CPU, FP32 activation) ---
    auto nc = ensure_cpu(normed);
    const int K = static_cast<int>(normed->shape()[1]);
    const float* x = static_cast<const float*>(nc->data());

    // proj_static = normed @ ssm_in.T  -> [seq, H*(2Dv+3)]
    int per_head = 2 * Dv + 3;
    auto ps = ops::matmul_transB(nc, w_in);
    auto psc = ensure_cpu(ps);
    const float* psd = static_cast<const float*>(psc->data());
    // proj_dyn = normed @ ssm_in_dyn.T -> [seq, 2*R*Dqk + A]
    auto pd = ops::matmul_transB(nc, w_dyn);
    auto pdc = ensure_cpu(pd);
    const float* pdd = static_cast<const float*>(pdc->data());
    int BC = R * Dqk;

    if (std::getenv("SN_OLALA_DUMP_Y")) {
        auto c1 = ensure_cpu(ps), c2 = ensure_cpu(pd);
        FILE* f = std::fopen("/tmp/ol_my_ps.bin", "wb");
        if (f) {
            fwrite(c1->data(), 4, c1->numel(), f);
            fclose(f);
        }
        f = std::fopen("/tmp/ol_my_pd.bin", "wb");
        if (f) {
            fwrite(c2->data(), 4, c2->numel(), f);
            fclose(f);
        }
    }
    auto vb = to_f32_vec(b_norm), vc = to_f32_vec(c_norm);
    auto bb = to_f32_vec(b_bias), cb = to_f32_vec(c_bias);
    auto mx = to_f32_vec(mimo_x), mz = to_f32_vec(mimo_z), mo = to_f32_vec(mimo_o);
    auto dtb = to_f32_vec(dt_bias), ds = to_f32_vec(d_skip);

    auto st = memory_.get(seq_id, layer_idx);
    float* S = st.S;
    float* Kst = st.K;
    float* Vst = st.V;
    float* ang = st.ang;

    // per-token scratch
    std::vector<float> qf((size_t)H * R * Dqk), kf((size_t)H * R * Dqk);
    std::vector<float> vf((size_t)H * R * Dv), wf((size_t)H * R * Dv);
    std::vector<float> alpha((size_t)H), beta((size_t)H), gamma((size_t)H), dts((size_t)H);
    std::vector<float> cs((size_t)A), sn((size_t)A);
    // y_all[token, Dv, H] — every token's mixer output is needed for prefill.
    std::vector<float> y_all((size_t)seq_len * Dv * H, 0.0f);

    for (int t = 0; t < seq_len; ++t) {
        const float* srow = psd + (size_t)t * H * per_head;
        const float* drow = pdd + (size_t)t * (2 * BC + A);
        const float* xz = srow;  // [H, per_head], z first Dv, x next Dv
        // dt/A/trap are at offset 2*Dv within EACH head's 131-wide slice.
        auto dt_at = [&](int h, int k) -> float { return srow[(size_t)h * per_head + 2 * Dv + k]; };

        // ---- B/C RMSNorm + bias -> kf/qf ; MIMO v/w ----
        const float* B = drow;  // [R, Dqk] flattened
        const float* C = drow + BC;
        const float* ang_raw = drow + 2 * BC;
        for (int h = 0; h < H; ++h) {
            for (int r = 0; r < R; ++r) {
                const float* br = B + (size_t)r * Dqk;
                const float* cr = C + (size_t)r * Dqk;
                double sb = 0.0, sc = 0.0;
                for (int d = 0; d < Dqk; ++d) {
                    sb += (double)br[d] * br[d];
                    sc += (double)cr[d] * cr[d];
                }
                const float nb = 1.0f / std::sqrt((float)(sb / Dqk) + eps);
                const float nc_ = 1.0f / std::sqrt((float)(sc / Dqk) + eps);
                for (int d = 0; d < Dqk; ++d) {
                    // kf = B_norm*b_norm + b_bias ; qf = C_norm*c_norm + c_bias
                    kf[(size_t)h * R * Dqk + r * Dqk + d] =
                        (br[d] * nb) * vb[d] + bb[(size_t)h * R * Dqk + r * Dqk + d];
                    qf[(size_t)h * R * Dqk + r * Dqk + d] =
                        (cr[d] * nc_) * vc[d] + cb[(size_t)h * R * Dqk + r * Dqk + d];
                }
            }
            // x/z per head (Dv each)
            const float* xv = xz + (size_t)h * per_head + Dv;
            const float* zv = xz + (size_t)h * per_head;
            for (int r = 0; r < R; ++r) {
                for (int p = 0; p < Dv; ++p) {
                    float xval = xv[p] * mx[(size_t)h * R * Dv + r * Dv + p];
                    float zval = zv[p] * mz[(size_t)h * R * Dv + r * Dv + p];
                    vf[(size_t)h * R * Dv + r * Dv + p] = xval;
                    // w = silu(z * mz) * mo  (mimo_o applied after silu)
                    float silu = zval / (1.0f + std::exp(-zval));
                    wf[(size_t)h * R * Dv + r * Dv + p] =
                        silu * mo[(size_t)h * R * Dv + r * Dv + p];
                }
            }
        }

        if (std::getenv("SN_OLALA_DUMP_Y") && t == 0) {
            FILE* f = std::fopen("/tmp/ol_my_qf.bin", "wb");
            if (f) {
                fwrite(qf.data(), 4, qf.size(), f);
                fclose(f);
            }
            f = std::fopen("/tmp/ol_my_kf.bin", "wb");
            if (f) {
                fwrite(kf.data(), 4, kf.size(), f);
                fclose(f);
            }
            f = std::fopen("/tmp/ol_my_vf.bin", "wb");
            if (f) {
                fwrite(vf.data(), 4, vf.size(), f);
                fclose(f);
            }
            f = std::fopen("/tmp/ol_my_wf.bin", "wb");
            if (f) {
                fwrite(wf.data(), 4, wf.size(), f);
                fclose(f);
            }
        }

        // ---- Discretisation ----
        for (int h = 0; h < H; ++h) {
            float dt = softplus_f(dt_at(h, 0) + dtb[h]);
            dts[h] = dt;
            float aneg = -softplus_f(dt_at(h, 1));
            if (aneg > -1e-4f)
                aneg = -1e-4f;
            alpha[h] = std::exp(aneg * dt);
            float tr = 1.0f / (1.0f + std::exp(-dt_at(h, 2)));
            beta[h] = (1.0f - tr) * dt * alpha[h];
            gamma[h] = tr * dt;
        }

        // ---- Angle update (wrap to [-pi,pi]) ----
        for (int h = 0; h < H; ++h) {
            const float dth = dts[h];
            for (int i = 0; i < A; ++i) {
                float a = ang[(size_t)h * A + i] + std::tanh(ang_raw[i]) * kPi * dth;
                a = a - (2.0f * kPi) * std::round(a * (0.5f / kPi));
                ang[(size_t)h * A + i] = a;
                cs[i] = std::cos(a);
                sn[i] = std::sin(a);
            }
            // rotary on qf/kf (all R): pair (i, i+A)
            for (int r = 0; r < R; ++r) {
                float* q = qf.data() + ((size_t)h * R + r) * Dqk;
                float* k = kf.data() + ((size_t)h * R + r) * Dqk;
                for (int i = 0; i < A; ++i) {
                    int i2 = i + A;
                    float q0 = q[i], q2 = q[i2], k0 = k[i], k2 = k[i2];
                    q[i] = q0 * cs[i] - q2 * sn[i];
                    q[i2] = q0 * sn[i] + q2 * cs[i];
                    k[i] = k0 * cs[i] - k2 * sn[i];
                    k[i2] = k0 * sn[i] + k2 * cs[i];
                }
            }
        }

        float* ycur = y_all.data() + (size_t)t * Dv * H;
        std::fill(ycur, ycur + Dv * H, 0.0f);

        // ---- D-skip seed: y[Dv,H] += sum_r D*w*v ----
        for (int h = 0; h < H; ++h) {
            for (int p = 0; p < Dv; ++p) {
                float acc = 0.0f;
                for (int r = 0; r < R; ++r) {
                    acc += ds[h] * wf[(size_t)h * R * Dv + r * Dv + p] *
                           vf[(size_t)h * R * Dv + r * Dv + p];
                }
                ycur[(size_t)h * Dv + p] += acc;
            }
        }

        // ---- State sweep (TB=1) ----
        cpu::parallel_for(H, [&](int h) {
            const float* kh = kf.data() + (size_t)h * R * Dqk;
            const float* qh = qf.data() + (size_t)h * R * Dqk;
            const float* vh = vf.data() + (size_t)h * R * Dv;
            const float* wh = wf.data() + (size_t)h * R * Dv;
            float* Sh = S + (size_t)h * Dv * Dqk;
            float* Kh = Kst + (size_t)h * R * Dqk;
            float* Vh = Vst + (size_t)h * R * Dv;
            for (int p = 0; p < Dv; ++p) {
                float* srow = Sh + (size_t)p * Dqk;
                float acc = 0.0f;
                for (int d = 0; d < Dqk; ++d) {
                    float s = srow[d];
                    float kv_prev = 0.0f;
                    for (int r = 0; r < R; ++r)
                        kv_prev += Vh[r * Dv + p] * Kh[r * Dqk + d];
                    float kv = 0.0f, qw = 0.0f;
                    for (int r = 0; r < R; ++r) {
                        kv += vh[r * Dv + p] * kh[r * Dqk + d];
                        qw += wh[r * Dv + p] * qh[r * Dqk + d];
                    }
                    s = alpha[h] * s + beta[h] * kv_prev + gamma[h] * kv;
                    acc += s * qw;
                    srow[d] = s;
                }
                ycur[(size_t)h * Dv + p] += acc;
            }
            // update K/V state (last token of group)
            std::memcpy(Kh, kh, (size_t)R * Dqk * sizeof(float));
            std::memcpy(Vh, vh, (size_t)R * Dv * sizeof(float));
        });
    }  // seq

    // ---- Pack y [seq, Dv*H] and project through wo ----
    auto ytensor = std::make_shared<Tensor>(
        DataType::FP32, std::vector<int64_t>{seq_len, (int64_t)Dv * H}, DeviceType::CPU);
    std::memcpy(ytensor->data(), y_all.data(), y_all.size() * sizeof(float));

    if (std::getenv("SN_OLALA_DUMP_Y")) {
        FILE* f = std::fopen("/tmp/ol_my_kernel_out.bin", "wb");
        if (f) {
            std::fwrite(y_all.data(), sizeof(float), y_all.size(), f);
            std::fclose(f);
        }
    }

    return ops::matmul_transB(ytensor, wo);
}

#ifdef USE_CUDA
namespace {
TensorPtr mk_gpu(std::vector<int64_t> shape) {
    return std::make_shared<Tensor>(DataType::FP32, std::move(shape), DeviceType::CUDA);
}
std::vector<float> w_f32_cuda(const TensorPtr& t) {
    std::vector<float> v;
    if (!t)
        return v;
    auto cpu = ensure_cpu(t);
    v.resize(cpu->numel());
    if (cpu->dtype() == DataType::FP32)
        std::memcpy(v.data(), cpu->data(), cpu->numel() * sizeof(float));
    else {
        auto f = ops::dequantize_weight(cpu);
        auto c = ensure_cpu(f);
        v.resize(c->numel());
        std::memcpy(v.data(), c->data(), c->numel() * sizeof(float));
    }
    return v;
}
}  // namespace

TensorPtr OlalaMamba3::apply_cuda(const TensorPtr& normed, const LayerExecutionContext& lctx) {
    const auto& cfg = lctx.config;
    const auto& lw = lctx.weights;
    const int seq_len = lctx.seq_len(), layer_idx = lctx.layer_idx, seq_id = lctx.request.seq_id;
    const int H = memory_.dims().num_heads, Dqk = memory_.dims().head_k_dim();
    const int Dv = memory_.dims().head_v_dim(), R = memory_.dims().mimo_dim;
    const int A = memory_.dims().num_angles, G = memory_.dims().n_group;
    const int per_head = 2 * Dv + 3, BC = R * G * Dqk;
    const float eps = cfg.layer_norm_eps > 0 ? cfg.layer_norm_eps : 1e-6f;

    TensorPtr w_in = lw.get("ssm_in"), w_dyn = lw.get("ssm_in_dyn");
    TensorPtr bn = lw.get("ssm_b_norm"), cn = lw.get("ssm_c_norm");
    TensorPtr bb = lw.get("ssm_b_bias"), cb = lw.get("ssm_c_bias");
    TensorPtr mx = lw.get("ssm_mimo_x"), mz = lw.get("ssm_mimo_z"), mo = lw.get("ssm_mimo_o");
    TensorPtr dtb = lw.get("ssm_dt_bias"), ds = lw.get("ssm_d"), wo = lw.get("wo");
    if (!w_in || !w_dyn || !bn || !cn || !bb || !cb || !mx || !mz || !mo || !dtb || !ds || !wo)
        return nullptr;
    auto on_gpu = [&](const TensorPtr& w) {
        if (w->device() == DeviceType::CUDA)
            return w;
        auto g = std::make_shared<Tensor>(w->dtype(), w->shape(), DeviceType::CUDA);
        g->copy_from(*w);
        return g;
    };

    // projections
    TensorPtr ps, pd;
    {
        PERF_SCOPE("olala/m3_proj");
        {
            PERF_SCOPE("olala/m3_w_in");
            ps = ops::matmul_transB(normed, on_gpu(w_in));
        }
        {
            PERF_SCOPE("olala/m3_w_dyn");
            pd = ops::matmul_transB(normed, on_gpu(w_dyn));
        }
    }

    // weights to device FP32 — cached: dequant + H2D upload on every token was
    // ~14ms/token. Weights are immutable, so cache by source data pointer.
    auto up = [&](const TensorPtr& w) -> TensorPtr {
        const void* key = w->data();
        if (!std::getenv("OLALA_NO_F32_CACHE")) {
            auto it = f32_gpu_cache_.find(key);
            if (it != f32_gpu_cache_.end())
                return it->second;
        }
        auto v = w_f32_cuda(w);
        auto t = mk_gpu({(int64_t)v.size()});
        cudaMemcpy(t->data(), v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice);
        f32_gpu_cache_.emplace(key, t);
        return t;
    };
    auto d_bn = up(bn), d_cn = up(cn), d_bb = up(bb), d_cb = up(cb), d_mx = up(mx), d_mz = up(mz),
         d_mo = up(mo), d_dtb = up(dtb), d_ds = up(ds);

    auto qf = mk_gpu({(int64_t)seq_len * H * R * Dqk}),
         kf = mk_gpu({(int64_t)seq_len * H * R * Dqk});
    auto vf = mk_gpu({(int64_t)seq_len * H * R * Dv}), wf = mk_gpu({(int64_t)seq_len * H * R * Dv});
    auto alpha = mk_gpu({(int64_t)seq_len * H}), beta = mk_gpu({(int64_t)seq_len * H}),
         gamma = mk_gpu({(int64_t)seq_len * H});
    auto angle = mk_gpu({(int64_t)seq_len * H * A});
    cudaMemset(angle->data(), 0, (size_t)seq_len * H * A * sizeof(float));

    {
        PERF_SCOPE("olala/m3_prep");
        cuda::launch_olala_m3_prep(
            (const float*)ps->data(), (const float*)pd->data(), (const float*)d_bn->data(),
            (const float*)d_cn->data(), (const float*)d_bb->data(), (const float*)d_cb->data(),
            (const float*)d_mx->data(), (const float*)d_mz->data(), (const float*)d_mo->data(),
            (const float*)d_dtb->data(), (const float*)d_ds->data(), (float*)angle->data(),
            (float*)qf->data(), (float*)kf->data(), (float*)vf->data(), (float*)wf->data(),
            (float*)alpha->data(), (float*)beta->data(), (float*)gamma->data(), seq_len, H, R, Dqk,
            Dv, A, eps);
    }

    // state [S|K|V]
    auto gst = memory_.get_gpu(seq_id, layer_idx);
    float* base = (float*)gst->data();
    float* S = base;
    float* Kst = S + memory_.dims().state_floats();
    float* Vst = Kst + memory_.dims().k_floats();
    auto y = mk_gpu({(int64_t)seq_len, (int64_t)Dv * H});
    cudaMemset(y->data(), 0, (size_t)seq_len * Dv * H * sizeof(float));
    {
        PERF_SCOPE("olala/m3_sweep");
        cuda::launch_olala_m3_sweep((const float*)qf->data(), (const float*)kf->data(),
                                    (const float*)vf->data(), (const float*)wf->data(),
                                    (const float*)alpha->data(), (const float*)beta->data(),
                                    (const float*)gamma->data(), (const float*)d_ds->data(), S, Kst,
                                    Vst, (float*)y->data(), seq_len, H, R, Dqk, Dv);
    }

    {
        PERF_SCOPE("olala/m3_out_proj");
        return ops::matmul_transB(y, on_gpu(wo));
    }
}
#endif  // USE_CUDA

}  // namespace forge
