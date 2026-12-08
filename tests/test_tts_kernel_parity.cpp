// CPU/GPU parity gates for TTS kernels. Multiple shapes are exercised before
// moving a kernel into forge_ops so a later migration cannot silently change
// numerics or mask/layout conventions.

#include <cmath>
#include <cstdio>
#include <vector>

#include "forge/cuda_kernels.h"
#include "forge/tts/common/tts_cuda_kernels.h"
#include "forge/tts/s2pro/s2pro_gpu_kernels.h"

#ifdef USE_CUDA
#    include <cuda_runtime.h>
#endif

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool ok, const char* what) {
    if (ok) {
        ++g_pass;
    } else {
        ++g_fail;
        std::printf("FAIL: %s\n", what);
    }
}

bool close_vec(const std::vector<float>& a, const std::vector<float>& b, const char* what,
               float tol = 2e-4f) {
    if (a.size() != b.size()) {
        check(false, what);
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(b[i]) || std::fabs(a[i] - b[i]) > tol) {
            std::printf("  %s: i=%zu ref=%.6f gpu=%.6f\n", what, i, a[i], b[i]);
            check(false, what);
            return false;
        }
    }
    check(true, what);
    return true;
}

#ifdef USE_CUDA
bool cuda_ok(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::printf("CUDA error in %s: %s\n", what, cudaGetErrorString(e));
        ++g_fail;
        return false;
    }
    return true;
}

template <typename T>
bool upload(const std::vector<T>& h, T** d, const char* what) {
    if (!cuda_ok(cudaMalloc(d, h.size() * sizeof(T)), what))
        return false;
    return cuda_ok(cudaMemcpy(*d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), what);
}

bool download(const float* d, size_t n, std::vector<float>& h, const char* what) {
    h.resize(n);
    return cuda_ok(cudaMemcpy(h.data(), d, n * sizeof(float), cudaMemcpyDeviceToHost), what);
}

void snake_case(int seq, int C, const std::vector<float>& a, const std::vector<float>& b,
                const char* label) {
    const int total = seq * C;
    std::vector<float> x(total);
    for (int i = 0; i < total; ++i)
        x[i] = std::sin(0.37f * static_cast<float>(i + 1));
    std::vector<float> ref = x;
    for (int i = 0; i < total; ++i) {
        const float s = std::sin(a[i % C] * x[i]);
        ref[i] = x[i] + s * s * b[i % C];
    }

    float *dx = nullptr, *da = nullptr, *db = nullptr;
    if (!upload(x, &dx, "snake x") || !upload(a, &da, "snake a") || !upload(b, &db, "snake b"))
        return;
    forge::tts::cuda::launch_snake_inplace(dx, da, db, total, C);
    std::vector<float> got;
    if (download(dx, total, got, "snake readback"))
        close_vec(ref, got, label);
    cudaFree(dx);
    cudaFree(da);
    cudaFree(db);
}

void s2pro_snake_case(int seq, int C, const std::vector<float>& alpha) {
    const int total = seq * C;
    std::vector<float> x(total);
    for (int i = 0; i < total; ++i)
        x[i] = std::cos(0.29f * static_cast<float>(i + 1));
    std::vector<float> ref(total);
    for (int i = 0; i < total; ++i) {
        const float s = std::sin(alpha[i % C] * x[i]);
        ref[i] = x[i] + s * s / alpha[i % C];
    }
    float *sx = nullptr, *sa = nullptr, *sout = nullptr;
    if (!upload(x, &sx, "s2pro snake x") || !upload(alpha, &sa, "s2pro snake a"))
        return;
    if (!cuda_ok(cudaMalloc(&sout, total * sizeof(float)), "s2pro snake out"))
        return;
    forge::tts::s2pro::gpu::snake_act(sx, sa, sout, seq, C, 0);
    std::vector<float> got;
    if (download(sout, total, got, "s2pro snake readback"))
        close_vec(ref, got, "s2pro snake_act parity");
    cudaFree(sx);
    cudaFree(sa);
    cudaFree(sout);
}

void dwconv_case(int T, int C, int K, int dilation, const char* label) {
    const int pad = ((K - 1) * dilation) / 2;
    std::vector<float> x(T * C), w(C * K), b(C);
    for (size_t i = 0; i < x.size(); ++i)
        x[i] = std::sin(0.7f * static_cast<float>(i));
    for (size_t i = 0; i < w.size(); ++i)
        w[i] = 0.25f * static_cast<float>(i % K + 1);
    for (int c = 0; c < C; ++c)
        b[c] = 0.05f * static_cast<float>(c - 1);

    std::vector<float> ref(T * C, 0.f);
    for (int t = 0; t < T; ++t) {
        for (int c = 0; c < C; ++c) {
            float s = b[c];
            for (int k = 0; k < K; ++k) {
                const int src = t + k * dilation - pad;
                if (src >= 0 && src < T)
                    s += x[src * C + c] * w[c * K + k];
            }
            ref[t * C + c] = s;
        }
    }

    float *dx = nullptr, *dw = nullptr, *db = nullptr, *dout = nullptr;
    if (!upload(x, &dx, "dwconv x") || !upload(w, &dw, "dwconv w") || !upload(b, &db, "dwconv b"))
        return;
    if (!cuda_ok(cudaMalloc(&dout, ref.size() * sizeof(float)), "dwconv out"))
        return;
    forge::tts::cuda::launch_dwconv_same(dx, dw, db, dout, T, C, K, dilation);
    std::vector<float> got;
    if (download(dout, ref.size(), got, "dwconv readback"))
        close_vec(ref, got, label);
    cudaFree(dx);
    cudaFree(dw);
    cudaFree(db);
    cudaFree(dout);
}

void dwconv_causal_case(int T_out, int C, int K, const char* label) {
    std::vector<float> xfull((T_out + K - 1) * C), w(C * K), b(C);
    for (size_t i = 0; i < xfull.size(); ++i)
        xfull[i] = std::sin(0.31f * static_cast<float>(i));
    for (size_t i = 0; i < w.size(); ++i)
        w[i] = 0.2f * static_cast<float>(i % K + 1);
    for (int c = 0; c < C; ++c)
        b[c] = 0.03f * static_cast<float>(c);

    std::vector<float> ref(T_out * C, 0.f);
    for (int t = 0; t < T_out; ++t) {
        for (int c = 0; c < C; ++c) {
            float s = b[c];
            for (int k = 0; k < K; ++k)
                s += xfull[(t + k) * C + c] * w[c * K + k];
            ref[t * C + c] = s;
        }
    }
    float *dx = nullptr, *dw = nullptr, *db = nullptr, *dout = nullptr;
    if (!upload(xfull, &dx, "dwconv causal x") || !upload(w, &dw, "dwconv causal w") ||
        !upload(b, &db, "dwconv causal b"))
        return;
    if (!cuda_ok(cudaMalloc(&dout, ref.size() * sizeof(float)), "dwconv causal out"))
        return;
    forge::tts::cuda::launch_dwconv_causal(dx, dw, db, dout, T_out, C, K);
    std::vector<float> got;
    if (download(dout, ref.size(), got, "dwconv causal readback"))
        close_vec(ref, got, label);
    cudaFree(dx);
    cudaFree(dw);
    cudaFree(db);
    cudaFree(dout);
}

void attn_decode_case(int kv_len, int n_head, int n_head_kv, int d_head, const char* label) {
    const int group = n_head / n_head_kv;
    const float scale = 1.f / std::sqrt(static_cast<float>(d_head));
    std::vector<float> q(n_head * d_head), kc(kv_len * n_head_kv * d_head),
        vc(kv_len * n_head_kv * d_head);
    for (size_t i = 0; i < q.size(); ++i)
        q[i] = std::sin(0.3f * static_cast<float>(i));
    for (size_t i = 0; i < kc.size(); ++i)
        kc[i] = std::cos(0.4f * static_cast<float>(i));
    for (size_t i = 0; i < vc.size(); ++i)
        vc[i] = 0.5f * static_cast<float>(i % 5);

    std::vector<float> ref(q.size(), 0.f);
    for (int h = 0; h < n_head; ++h) {
        const int hkv = h / group;
        std::vector<float> scores(kv_len);
        for (int p = 0; p < kv_len; ++p) {
            float s = 0.f;
            for (int d = 0; d < d_head; ++d)
                s += q[h * d_head + d] * kc[(p * n_head_kv + hkv) * d_head + d];
            scores[p] = s * scale;
        }
        float mx = scores[0];
        for (float s : scores)
            mx = std::max(mx, s);
        float den = 0.f;
        for (float& s : scores) {
            s = std::exp(s - mx);
            den += s;
        }
        for (int d = 0; d < d_head; ++d) {
            float v = 0.f;
            for (int p = 0; p < kv_len; ++p)
                v += scores[p] / den * vc[(p * n_head_kv + hkv) * d_head + d];
            ref[h * d_head + d] = v;
        }
    }

    float *dq = nullptr, *dk = nullptr, *dv = nullptr, *dout = nullptr;
    if (!upload(q, &dq, "attn q") || !upload(kc, &dk, "attn k") || !upload(vc, &dv, "attn v"))
        return;
    if (!cuda_ok(cudaMalloc(&dout, ref.size() * sizeof(float)), "attn out"))
        return;
    forge::tts::cuda::launch_attn_decode(dq, dk, dv, dout, kv_len, n_head, n_head_kv, d_head,
                                         scale);
    std::vector<float> got;
    if (download(dout, ref.size(), got, "attn readback"))
        close_vec(ref, got, label);
    cudaFree(dq);
    cudaFree(dk);
    cudaFree(dv);
    cudaFree(dout);
}

void attn_window_case(int N, int n_head, int n_head_kv, int d_head, int prefix, int added,
                      int window, int tfm_pos, const char* label) {
    const int nkeys = prefix + added;
    const float scale = 0.5f;
    const int qd = n_head * d_head, kvd = n_head_kv * d_head;
    std::vector<float> q(N * qd), kwin(nkeys * kvd), vwin(nkeys * kvd);
    for (size_t i = 0; i < q.size(); ++i)
        q[i] = std::sin(0.2f * static_cast<float>(i));
    for (size_t i = 0; i < kwin.size(); ++i)
        kwin[i] = std::cos(0.3f * static_cast<float>(i));
    for (size_t i = 0; i < vwin.size(); ++i)
        vwin[i] = 0.25f * static_cast<float>(i % 6);

    std::vector<float> ref(q.size(), 0.f);
    for (int i = 0; i < N; ++i) {
        for (int h = 0; h < n_head; ++h) {
            const int hkv = h / (n_head / n_head_kv);
            std::vector<float> scores(nkeys, -1e30f);
            for (int j = 0; j < nkeys; ++j) {
                bool valid;
                if (j < prefix) {
                    valid = (static_cast<float>(j + tfm_pos) > (prefix - 0.5f)) && (j >= i);
                } else {
                    const int t = j - prefix;
                    valid = (t <= i) && ((i - t) < window);
                }
                if (!valid)
                    continue;
                float s = 0.f;
                for (int d = 0; d < d_head; ++d)
                    s += q[i * qd + h * d_head + d] * kwin[j * kvd + hkv * d_head + d];
                scores[j] = s * scale;
            }
            float mx = -1e30f;
            for (float s : scores)
                mx = std::max(mx, s);
            float den = 0.f;
            for (float& s : scores) {
                s = s > -1e29f ? std::exp(s - mx) : 0.f;
                den += s;
            }
            for (int d = 0; d < d_head; ++d) {
                float v = 0.f;
                for (int j = 0; j < nkeys; ++j)
                    if (scores[j] > 0.f)
                        v += scores[j] / den * vwin[j * kvd + hkv * d_head + d];
                ref[i * qd + h * d_head + d] = v;
            }
        }
    }

    float *dq = nullptr, *dk = nullptr, *dv = nullptr, *dout = nullptr;
    if (!upload(q, &dq, "window q") || !upload(kwin, &dk, "window k") ||
        !upload(vwin, &dv, "window v"))
        return;
    if (!cuda_ok(cudaMalloc(&dout, ref.size() * sizeof(float)), "window out"))
        return;
    forge::tts::cuda::launch_attn_window(dq, dk, dv, dout, N, nkeys, prefix, n_head, n_head_kv,
                                         d_head, window, tfm_pos, scale);
    std::vector<float> got;
    if (download(dout, ref.size(), got, "window readback"))
        close_vec(ref, got, label);
    cudaFree(dq);
    cudaFree(dk);
    cudaFree(dv);
    cudaFree(dout);
}

void shared_elementwise_case(int n, int C, int T, int rows, int cols) {
    std::vector<float> a(n), b(n), bias(C), v(C), x(static_cast<size_t>(rows) * cols);
    for (int i = 0; i < n; ++i) {
        a[i] = 0.01f * i;
        b[i] = -0.02f * i;
    }
    for (int c = 0; c < C; ++c) {
        bias[c] = 0.1f * c;
        v[c] = 0.2f * c;
    }
    for (size_t i = 0; i < x.size(); ++i)
        x[i] = std::sin(0.23f * static_cast<float>(i));

    float *da = nullptr, *db = nullptr, *dout = nullptr;
    if (!upload(a, &da, "shared add a") || !upload(b, &db, "shared add b"))
        return;
    if (!cuda_ok(cudaMalloc(&dout, n * sizeof(float)), "shared add out"))
        return;
    forge::cuda::launch_add_arrays(da, db, dout, n, 0);
    std::vector<float> got;
    std::vector<float> ref(n);
    for (int i = 0; i < n; ++i)
        ref[i] = a[i] + b[i];
    if (download(dout, n, got, "shared add readback"))
        close_vec(ref, got, "shared add_arrays");
    cudaFree(da);
    cudaFree(db);
    cudaFree(dout);

    std::vector<float> ch(static_cast<size_t>(C) * T);
    for (size_t i = 0; i < ch.size(); ++i)
        ch[i] = 0.03f * static_cast<float>(i);
    float *dch = nullptr, *dbias = nullptr;
    if (!upload(ch, &dch, "shared bias ch") || !upload(bias, &dbias, "shared bias"))
        return;
    forge::cuda::launch_add_bias_channels_inplace(dch, dbias, C, T, 0);
    std::vector<float> chref = ch;
    for (int i = 0; i < C * T; ++i)
        chref[i] += bias[i / T];
    if (download(dch, ch.size(), got, "shared bias readback"))
        close_vec(chref, got, "shared add_bias_channels");
    cudaFree(dch);
    cudaFree(dbias);

    float *dx = nullptr, *dtr = nullptr;
    if (!upload(x, &dx, "shared transpose x"))
        return;
    if (!cuda_ok(cudaMalloc(&dtr, x.size() * sizeof(float)), "shared transpose out"))
        return;
    forge::cuda::launch_transpose(dx, dtr, rows, cols, 0);
    std::vector<float> trref(x.size());
    for (int r = 0; r < rows; ++r)
        for (int c = 0; c < cols; ++c)
            trref[static_cast<size_t>(c) * rows + r] = x[static_cast<size_t>(r) * cols + c];
    if (download(dtr, x.size(), got, "shared transpose readback"))
        close_vec(trref, got, "shared transpose");
    cudaFree(dx);
    cudaFree(dtr);

    float *dv = nullptr, *drep = nullptr;
    if (!upload(v, &dv, "shared replicate v"))
        return;
    if (!cuda_ok(cudaMalloc(&drep, ch.size() * sizeof(float)), "shared replicate out"))
        return;
    forge::cuda::launch_replicate_rows(dv, drep, C, T, 0);
    std::vector<float> repref(static_cast<size_t>(C) * T);
    for (int i = 0; i < C * T; ++i)
        repref[i] = v[i / T];
    if (download(drep, repref.size(), got, "shared replicate readback"))
        close_vec(repref, got, "shared replicate_rows");
    cudaFree(dv);
    cudaFree(drep);
}

void shared_snake_beta_exp_case(int seq, int C) {
    const int n = seq * C;
    std::vector<float> x(n), alpha(C), beta(C);
    for (int i = 0; i < n; ++i)
        x[i] = std::sin(0.19f * static_cast<float>(i));
    for (int c = 0; c < C; ++c) {
        alpha[c] = 0.1f * c;
        beta[c] = -0.05f * c;
    }
    std::vector<float> ref(n);
    for (int i = 0; i < n; ++i) {
        const float a = std::exp(alpha[i % C]), b = std::exp(beta[i % C]);
        const float s = std::sin(x[i] * a);
        ref[i] = x[i] + s * s / (b + 1e-9f);
    }
    float *dx = nullptr, *da = nullptr, *db = nullptr, *dout = nullptr;
    if (!upload(x, &dx, "snake exp x") || !upload(alpha, &da, "snake exp a") ||
        !upload(beta, &db, "snake exp b"))
        return;
    if (!cuda_ok(cudaMalloc(&dout, n * sizeof(float)), "snake exp out"))
        return;
    forge::cuda::launch_snake_beta_exp(dx, da, db, dout, seq, C, 0);
    std::vector<float> got;
    if (download(dout, n, got, "snake exp readback"))
        close_vec(ref, got, "shared snake_beta_exp");
    cudaFree(dx);
    cudaFree(da);
    cudaFree(db);
    cudaFree(dout);
}
void shared_im2col_cf_case(int C, int T, int K, int stride, int dilation, int pad, bool reflect,
                           const char* label) {
    std::vector<float> x(static_cast<size_t>(C) * T);
    for (size_t i = 0; i < x.size(); ++i)
        x[i] = std::sin(0.17f * static_cast<float>(i));
    const long long n = static_cast<long long>(C) * K * T;
    std::vector<float> ref(static_cast<size_t>(n));
    for (int c = 0; c < C; ++c) {
        for (int k = 0; k < K; ++k) {
            for (int t = 0; t < T; ++t) {
                const int si = t * stride + k * dilation - pad;
                int xi = si;
                if (reflect) {
                    int p = si + 2;
                    const int padded = T + 4;
                    if (p < 0)
                        p = 0;
                    if (p >= padded)
                        p = padded - 1;
                    if (p == 0)
                        xi = 2;
                    else if (p == 1)
                        xi = 1;
                    else if (p == T + 2)
                        xi = T - 2;
                    else if (p == T + 3)
                        xi = T - 3;
                    else
                        xi = p - 2;
                    if (xi < 0)
                        xi = 0;
                    if (xi >= T)
                        xi = T - 1;
                }
                const float v =
                    (!reflect && (xi < 0 || xi >= T)) ? 0.f : x[static_cast<size_t>(c) * T + xi];
                ref[static_cast<size_t>((c * K + k) * T + t)] = v;
            }
        }
    }
    float *dx = nullptr, *dcols = nullptr;
    if (!upload(x, &dx, "im2col cf x"))
        return;
    if (!cuda_ok(cudaMalloc(&dcols, n * sizeof(float)), "im2col cf out"))
        return;
    forge::cuda::launch_im2col_conv1d_cf(dx, dcols, T, C, K, T, stride, dilation, pad, reflect, 0);
    std::vector<float> got;
    if (download(dcols, static_cast<size_t>(n), got, "im2col cf readback"))
        close_vec(ref, got, label);
    cudaFree(dx);
    cudaFree(dcols);
}

void shared_convt_scatter_cf_case(int Cout, int T, int K, int stride, int pad, const char* label) {
    const long long n = static_cast<long long>(Cout) * K * T;
    std::vector<float> contrib(static_cast<size_t>(n));
    for (size_t i = 0; i < contrib.size(); ++i)
        contrib[i] = 0.1f * static_cast<float>(i % 7 + 1);
    const int Tout = T * stride;
    std::vector<float> ref(static_cast<size_t>(Cout) * Tout, 0.f);
    for (int co = 0; co < Cout; ++co)
        for (int k = 0; k < K; ++k)
            for (int t = 0; t < T; ++t) {
                const int to = t * stride + k - pad;
                if (to >= 0 && to < Tout)
                    ref[static_cast<size_t>(co) * Tout + to] +=
                        contrib[static_cast<size_t>((co * K + k) * T + t)];
            }
    float *dc = nullptr, *dout = nullptr;
    if (!upload(contrib, &dc, "convt cf contrib"))
        return;
    if (!cuda_ok(cudaMalloc(&dout, ref.size() * sizeof(float)), "convt cf out"))
        return;
    if (!cuda_ok(cudaMemset(dout, 0, ref.size() * sizeof(float)), "convt cf zero"))
        return;
    forge::cuda::launch_convt_scatter_cf(dc, dout, Cout, T, K, stride, pad, 0);
    std::vector<float> got;
    if (download(dout, ref.size(), got, "convt cf readback"))
        close_vec(ref, got, label);
    cudaFree(dc);
    cudaFree(dout);
}
#endif

}  // namespace

int main() {
#ifdef USE_CUDA
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("SKIP: no CUDA device available\n");
        return 0;
    }
    snake_case(2, 3, {1.f, 2.f, 0.5f}, {0.5f, 0.25f, 2.f}, "snake parity 2x3");
    snake_case(3, 4, {0.7f, 1.3f, 0.4f, 2.1f}, {1.f, 0.5f, 1.5f, 0.25f}, "snake parity 3x4");
    s2pro_snake_case(2, 3, {1.f, 2.f, 0.5f});

    dwconv_case(4, 2, 3, 1, "dwconv parity 4x2 k3 d1");
    dwconv_case(5, 3, 3, 2, "dwconv parity 5x3 k3 d2");
    dwconv_causal_case(4, 2, 3, "dwconv_causal parity 4x2 k3");

    attn_decode_case(3, 2, 1, 8, "attn_decode parity 2h/1kv d8");
    attn_decode_case(5, 4, 2, 16, "attn_decode parity 4h/2kv d16");

    attn_window_case(2, 2, 1, 4, 2, 3, 2, 2, "attn_window parity 2q/2h");
    attn_window_case(3, 2, 1, 8, 1, 4, 3, 1, "attn_window parity 3q/2h");

    shared_elementwise_case(64, 4, 7, 8, 8);
    shared_snake_beta_exp_case(2, 4);
    shared_snake_beta_exp_case(3, 6);
    shared_im2col_cf_case(2, 6, 5, 1, 1, 2, true, "im2col_cf reflect parity");
    shared_im2col_cf_case(3, 5, 3, 1, 2, 2, false, "im2col_cf zero-pad parity");
    shared_convt_scatter_cf_case(3, 5, 4, 2, 3, "convt_scatter_cf parity");

    std::printf("\n=== %d/%d checks passed ===\n", g_pass, g_pass + g_fail);
    return g_fail == 0 ? 0 : 1;
#else
    std::printf("SKIP: CPU-only build has no TTS CUDA kernels\n");
    return 0;
#endif
}
