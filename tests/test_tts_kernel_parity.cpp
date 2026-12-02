// CPU/GPU parity gates for TTS kernels that are still TTS-specific.
// No kernel is moved here: this test records the reference semantics first so
// a later move into forge_ops cannot silently change numerics.

#include <cmath>
#include <cstdio>
#include <vector>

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

bool close_vec(const std::vector<float>& a, const std::vector<float>& b,
               const char* what, float tol = 2e-4f) {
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
    if (!cuda_ok(cudaMalloc(d, h.size() * sizeof(T)), what)) return false;
    if (!cuda_ok(cudaMemcpy(*d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), what))
        return false;
    return true;
}

bool download(const float* d, size_t n, std::vector<float>& h, const char* what) {
    h.resize(n);
    return cuda_ok(cudaMemcpy(h.data(), d, n * sizeof(float), cudaMemcpyDeviceToHost), what);
}

void test_snake() {
    const int seq = 2, C = 3, total = seq * C;
    const std::vector<float> x = {0.5f, -1.f, 0.2f, 1.f, -0.3f, 0.7f};
    const std::vector<float> a = {1.f, 2.f, 0.5f};
    const std::vector<float> b = {0.5f, 0.25f, 2.f};
    std::vector<float> ref = x;
    for (int i = 0; i < total; ++i) {
        const float v = x[i];
        const float s = std::sin(a[i % C] * v);
        ref[i] = v + s * s * b[i % C];
    }

    float *dx = nullptr, *da = nullptr, *db = nullptr;
    if (!upload(x, &dx, "snake x") || !upload(a, &da, "snake a") ||
        !upload(b, &db, "snake b"))
        return;
    forge::tts::cuda::launch_snake_inplace(dx, da, db, total, C);
    std::vector<float> got;
    if (download(dx, total, got, "snake readback"))
        close_vec(ref, got, "tts snake_inplace parity");
    cudaFree(dx);
    cudaFree(da);
    cudaFree(db);

    // s2pro uses the pre-folded form x + sin(a*x)^2 / a with an out buffer.
    std::vector<float> sref(total);
    for (int i = 0; i < total; ++i) {
        const float s = std::sin(a[i % C] * x[i]);
        sref[i] = x[i] + s * s / a[i % C];
    }
    float *sx = nullptr, *sa = nullptr, *sout = nullptr;
    if (!upload(x, &sx, "s2pro snake x") || !upload(a, &sa, "s2pro snake a")) return;
    if (!cuda_ok(cudaMalloc(&sout, total * sizeof(float)), "s2pro snake out")) return;
    forge::tts::s2pro::gpu::snake_act(sx, sa, sout, seq, C, 0);
    if (download(sout, total, got, "s2pro snake readback"))
        close_vec(sref, got, "s2pro snake_act parity");
    cudaFree(sx);
    cudaFree(sa);
    cudaFree(sout);
}

void test_dwconv_same() {
    const int T = 4, C = 2, K = 3, dilation = 1, pad = 1;
    std::vector<float> x(T * C), w(C * K), b = {0.1f, -0.2f};
    for (size_t i = 0; i < x.size(); ++i) x[i] = std::sin(0.7f * static_cast<float>(i));
    for (size_t i = 0; i < w.size(); ++i) w[i] = 0.25f * static_cast<float>(i % 3 + 1);

    std::vector<float> ref(T * C, 0.f);
    for (int t = 0; t < T; ++t) {
        for (int c = 0; c < C; ++c) {
            float s = b[c];
            for (int k = 0; k < K; ++k) {
                const int src = t + k * dilation - pad;
                if (src >= 0 && src < T) s += x[src * C + c] * w[c * K + k];
            }
            ref[t * C + c] = s;
        }
    }

    float *dx = nullptr, *dw = nullptr, *db = nullptr, *dout = nullptr;
    if (!upload(x, &dx, "dwconv x") || !upload(w, &dw, "dwconv w") ||
        !upload(b, &db, "dwconv b"))
        return;
    if (!cuda_ok(cudaMalloc(&dout, ref.size() * sizeof(float)), "dwconv out")) return;
    forge::tts::cuda::launch_dwconv_same(dx, dw, db, dout, T, C, K, dilation);
    std::vector<float> got;
    if (download(dout, ref.size(), got, "dwconv readback"))
        close_vec(ref, got, "dwconv_same parity");
    cudaFree(dx);
    cudaFree(dw);
    cudaFree(db);
    cudaFree(dout);
}

void test_attn_decode() {
    const int kv_len = 3, n_head = 2, n_head_kv = 1, d_head = 8;
    const int group = n_head / n_head_kv;
    const float scale = 1.f / std::sqrt(static_cast<float>(d_head));
    std::vector<float> q(n_head * d_head), kc(kv_len * n_head_kv * d_head),
        vc(kv_len * n_head_kv * d_head);
    for (size_t i = 0; i < q.size(); ++i) q[i] = std::sin(0.3f * static_cast<float>(i));
    for (size_t i = 0; i < kc.size(); ++i) kc[i] = std::cos(0.4f * static_cast<float>(i));
    for (size_t i = 0; i < vc.size(); ++i) vc[i] = 0.5f * static_cast<float>(i % 5);

    std::vector<float> ref(q.size(), 0.f);
    for (int h = 0; h < n_head; ++h) {
        const int hkv = h / group;
        std::vector<float> scores(kv_len);
        for (int p = 0; p < kv_len; ++p) {
            float s = 0.f;
            for (int d = 0; d < d_head; ++d)
                s += q[h * d_head + d] *
                     kc[(p * n_head_kv + hkv) * d_head + d];
            scores[p] = s * scale;
        }
        float mx = scores[0];
        for (float s : scores) mx = std::max(mx, s);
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
    if (!upload(q, &dq, "attn q") || !upload(kc, &dk, "attn k") ||
        !upload(vc, &dv, "attn v"))
        return;
    if (!cuda_ok(cudaMalloc(&dout, ref.size() * sizeof(float)), "attn out")) return;
    forge::tts::cuda::launch_attn_decode(dq, dk, dv, dout, kv_len, n_head, n_head_kv,
                                         d_head, scale);
    std::vector<float> got;
    if (download(dout, ref.size(), got, "attn readback"))
        close_vec(ref, got, "attn_decode parity");
    cudaFree(dq);
    cudaFree(dk);
    cudaFree(dv);
    cudaFree(dout);
}

void test_attn_window() {
    const int N = 2, n_head = 2, n_head_kv = 1, d_head = 4;
    const int prefix = 2, added = 3, nkeys = prefix + added, window = 2, tfm_pos = 2;
    const float scale = 0.5f;
    const int qd = n_head * d_head, kvd = n_head_kv * d_head;
    std::vector<float> q(N * qd), kwin(nkeys * kvd), vwin(nkeys * kvd);
    for (size_t i = 0; i < q.size(); ++i) q[i] = std::sin(0.2f * static_cast<float>(i));
    for (size_t i = 0; i < kwin.size(); ++i) kwin[i] = std::cos(0.3f * static_cast<float>(i));
    for (size_t i = 0; i < vwin.size(); ++i) vwin[i] = 0.25f * static_cast<float>(i % 6);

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
                if (!valid) continue;
                float s = 0.f;
                for (int d = 0; d < d_head; ++d)
                    s += q[i * qd + h * d_head + d] *
                         kwin[j * kvd + hkv * d_head + d];
                scores[j] = s * scale;
            }
            float mx = -1e30f;
            for (float s : scores) mx = std::max(mx, s);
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
    if (!cuda_ok(cudaMalloc(&dout, ref.size() * sizeof(float)), "window out")) return;
    forge::tts::cuda::launch_attn_window(dq, dk, dv, dout, N, nkeys, prefix, n_head,
                                         n_head_kv, d_head, window, tfm_pos, scale);
    std::vector<float> got;
    if (download(dout, ref.size(), got, "window readback"))
        close_vec(ref, got, "attn_window parity");
    cudaFree(dq);
    cudaFree(dk);
    cudaFree(dv);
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
    test_snake();
    test_dwconv_same();
    test_attn_decode();
    test_attn_window();
    std::printf("\n=== %d/%d checks passed ===\n", g_pass, g_pass + g_fail);
    return g_fail == 0 ? 0 : 1;
#else
    std::printf("SKIP: CPU-only build has no TTS CUDA kernels\n");
    return 0;
#endif
}
