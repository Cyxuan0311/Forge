// Inkling2 device-resident kernel correctness tests vs CPU scalar reference.
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <vector>

#include "../src/operators/cuda/cuda_gemv.h"
#include "../src/operators/cuda/cuda_inkling.h"
#include "forge/cuda_kernels.h"

static int g_fail = 0;
static void check(bool ok, const char* w) {
    std::printf("  [%s] %s\n", ok ? "PASS" : "FAIL", w);
    if (!ok)
        ++g_fail;
}
static float maxerr(const std::vector<float>& a, const std::vector<float>& b) {
    float e = 0;
    for (size_t i = 0; i < a.size() && i < b.size(); ++i)
        e = fmaxf(e, fabsf(a[i] - b[i]));
    return e;
}

int main() {
    int dev = 0;
    if (cudaGetDeviceCount(&dev) != cudaSuccess || dev == 0) {
        std::printf("[SKIP] no CUDA\n");
        return 0;
    }

    // --- l2_clip_rows ---
    {
        const int H = 4, D = 8;
        float thr = 2.0f;
        std::vector<float> x(H * D), sc(H * D), ref(H * D), got(H * D);
        for (int i = 0; i < H * D; ++i) {
            x[i] = sinf(i * 0.7f) * 3;
            sc[i] = 0.5f + 0.1f * (i % D);
        }
        for (int h = 0; h < H; ++h) {
            float ss = 0;
            for (int j = 0; j < D; ++j) {
                float v = x[h * D + j] * sc[h * D + j];
                ref[h * D + j] = v;
                ss += v * v;
            }
            float norm = sqrtf(ss) + 1e-6f, f = fminf(1.0f, thr / norm);
            for (int j = 0; j < D; ++j)
                ref[h * D + j] *= f;
        }
        float *dx, *ds, *dy;
        cudaMalloc(&dx, H * D * 4);
        cudaMalloc(&ds, H * D * 4);
        cudaMalloc(&dy, H * D * 4);
        cudaMemcpy(dx, x.data(), H * D * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(ds, sc.data(), H * D * 4, cudaMemcpyHostToDevice);
        forge::cuda::launch_l2_clip_rows(dx, ds, dy, H, D, thr);
        cudaMemcpy(got.data(), dy, H * D * 4, cudaMemcpyDeviceToHost);
        check(maxerr(ref, got) < 1e-4, "l2_clip_rows matches CPU");
        cudaFree(dx);
        cudaFree(ds);
        cudaFree(dy);
    }

    // --- shortconv (no dyn) ---
    {
        const int C = 8, LC = 4;
        float inv = 1.0f / sqrtf(LC + 1.0f);
        std::vector<float> x(C), st((LC - 1) * C, 0.f), w(C * LC), ref(C), got(C);
        for (int i = 0; i < C; ++i)
            x[i] = cosf(i * 0.5f);
        for (int i = 0; i < C * LC; ++i)
            w[i] = sinf(i * 0.3f) * 0.5f;
        for (int c = 0; c < C; ++c) {
            float conv = 0;
            for (int t = 0; t < LC - 1; ++t)
                conv += st[t * C + c] * w[c * LC + t];
            conv += x[c] * w[c * LC + LC - 1];
            ref[c] = (x[c] + conv) * inv;
            for (int t = 0; t < LC - 2; ++t)
                st[t * C + c] = st[(t + 1) * C + c];
            st[(LC - 2) * C + c] = x[c];
        }
        float *dx, *dw, *ds;
        cudaMalloc(&dx, C * 4);
        cudaMalloc(&dw, C * LC * 4);
        cudaMalloc(&ds, (LC - 1) * C * 4);
        cudaMemcpy(dx, x.data(), C * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dw, w.data(), C * LC * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(ds, std::vector<float>((LC - 1) * C, 0.f).data(), (LC - 1) * C * 4,
                   cudaMemcpyHostToDevice);
        forge::cuda::launch_shortconv(dx, dw, ds, C, LC, inv, nullptr, 0);
        cudaMemcpy(got.data(), dx, C * 4, cudaMemcpyDeviceToHost);
        check(maxerr(ref, got) < 1e-4, "shortconv matches CPU");
        cudaFree(dx);
        cudaFree(dw);
        cudaFree(ds);
    }

    // --- shortconv with dynamic taps ---
    {
        const int C = 8, LC = 4, HD = 2;
        int nh = C / HD;
        float inv = 1.f / sqrtf(2.f * LC + 1.f);
        std::vector<float> x(C), st((LC - 1) * C, 0.3f), w(C * LC), dyn(nh * LC), ref(C), got(C);
        for (int i = 0; i < C; ++i)
            x[i] = cosf(i * 0.5f);
        for (int i = 0; i < C * LC; ++i)
            w[i] = sinf(i * 0.3f) * 0.5f;
        for (int i = 0; i < nh * LC; ++i)
            dyn[i] = cosf(i * 0.7f) * 0.4f;
        // CPU ref replicating depthwise_conv with dynamic
        std::vector<float> seq(LC * C);
        for (int t = 0; t < LC - 1; ++t)
            for (int c = 0; c < C; ++c)
                seq[t * C + c] = st[t * C + c];
        for (int c = 0; c < C; ++c)
            seq[(LC - 1) * C + c] = x[c];
        for (int c = 0; c < C; ++c) {
            float o = 0;
            for (int t = 0; t < LC; ++t)
                o += seq[t * C + c] * w[c * LC + t];
            for (int lag = 0; lag < LC; ++lag)
                o += seq[(LC - 1 - lag) * C + c] * dyn[(c / HD) * LC + lag];
            ref[c] = (x[c] + o) * inv;
        }
        float *dx, *dw, *ds, *dd;
        cudaMalloc(&dx, C * 4);
        cudaMalloc(&dw, C * LC * 4);
        cudaMalloc(&ds, (LC - 1) * C * 4);
        cudaMalloc(&dd, nh * LC * 4);
        cudaMemcpy(dx, x.data(), C * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dw, w.data(), C * LC * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(ds, st.data(), (LC - 1) * C * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dd, dyn.data(), nh * LC * 4, cudaMemcpyHostToDevice);
        forge::cuda::launch_shortconv(dx, dw, ds, C, LC, inv, dd, HD);
        cudaMemcpy(got.data(), dx, C * 4, cudaMemcpyDeviceToHost);
        check(maxerr(ref, got) < 1e-4, "shortconv dynamic taps match CPU");
        cudaFree(dx);
        cudaFree(dw);
        cudaFree(ds);
        cudaFree(dd);
    }

    // --- depth_mix ---
    {
        const int NS = 3, NQ = 1, E = 8;
        std::vector<float> st(NS * E), q(NQ * E), ref(NQ * E), got(NQ * E);
        for (int i = 0; i < NS * E; ++i)
            st[i] = sinf(i * 0.4f);
        for (int i = 0; i < NQ * E; ++i)
            q[i] = cosf(i * 0.6f);
        // CPU ref
        std::vector<float> scores(NS);
        for (int qi = 0; qi < NQ; ++qi) {
            for (int i = 0; i < NS; ++i) {
                float ss = 0;
                for (int k = 0; k < E; ++k)
                    ss += st[i * E + k] * st[i * E + k];
                float inv = 1 / sqrtf(ss / E + 1e-6f), d = 0;
                for (int k = 0; k < E; ++k)
                    d += q[qi * E + k] * st[i * E + k] * inv;
                scores[i] = d / sqrtf((float)E);
            }
            float mx = scores[0];
            for (int i = 1; i < NS; ++i)
                mx = fmaxf(mx, scores[i]);
            float sum = 0;
            for (int i = 0; i < NS; ++i) {
                scores[i] = expf(scores[i] - mx);
                sum += scores[i];
            }
            for (int i = 0; i < NS; ++i)
                scores[i] /= sum;
            for (int k = 0; k < E; ++k) {
                float v = 0;
                for (int i = 0; i < NS; ++i) {
                    float ss = 0;
                    for (int j = 0; j < E; ++j)
                        ss += st[i * E + j] * st[i * E + j];
                    float inv = 1 / sqrtf(ss / E + 1e-6f);
                    v += scores[i] * st[i * E + k] * inv;
                }
                ref[qi * E + k] = v;
            }
        }
        float *dst, *dq, *dout;
        cudaMalloc(&dst, NS * E * 4);
        cudaMalloc(&dq, NQ * E * 4);
        cudaMalloc(&dout, NQ * E * 4);
        cudaMemcpy(dst, st.data(), NS * E * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dq, q.data(), NQ * E * 4, cudaMemcpyHostToDevice);
        forge::cuda::launch_depth_mix(dst, dq, dout, NS, NQ, E);
        cudaMemcpy(got.data(), dout, NQ * E * 4, cudaMemcpyDeviceToHost);
        check(maxerr(ref, got) < 1e-4, "depth_mix matches CPU");
        cudaFree(dst);
        cudaFree(dq);
        cudaFree(dout);
    }

    // --- attention_rel ---
    {
        const int H = 4, KV = 2, HD = 8, NC = 3, RE = 4, pos = 2, swa = 0;
        std::vector<float> Q(H * HD), K(NC * KV * HD), V(NC * KV * HD), tb(H * RE), sk(H),
            ref(H * HD), got(H * HD);
        for (auto& v : Q)
            v = sinf(v * 0.0f + 0.3f);  // placeholder fill below
        for (int i = 0; i < H * HD; ++i)
            Q[i] = sinf(i * 0.5f);
        for (int i = 0; i < NC * KV * HD; ++i) {
            K[i] = cosf(i * 0.4f);
            V[i] = sinf(i * 0.3f);
        }
        for (int i = 0; i < H * RE; ++i)
            tb[i] = cosf(i * 0.2f);
        for (int i = 0; i < H; ++i)
            sk[i] = 0.1f * i;
        // CPU ref
        float scale = 1.0f / sqrtf((float)HD);
        for (int h = 0; h < H; ++h) {
            int kh = h / (H / KV);
            std::vector<float> scores(NC);
            float mx = -1e30f;
            for (int t = 0; t < NC; ++t) {
                const float* kt = K.data() + t * KV * HD + kh * HD;
                float s = 0;
                for (int j = 0; j < HD; ++j)
                    s += Q[h * HD + j] * kt[j];
                s *= scale;
                int dist = pos - (pos - NC + 1 + t), di = fminf(fmaxf(dist, 0), RE - 1);
                s += tb[h * RE + di];
                scores[t] = s;
                mx = fmaxf(mx, s);
            }
            float denom = expf(sk[h] - mx);
            for (int t = 0; t < NC; ++t)
                denom += expf(scores[t] - mx);
            for (int t = 0; t < NC; ++t) {
                float p = expf(scores[t] - mx) / denom;
                const float* vt = V.data() + t * KV * HD + kh * HD;
                for (int j = 0; j < HD; ++j)
                    ref[h * HD + j] += p * vt[j];
            }
        }
        float *dQ, *dK, *dV, *dt, *ds, *dout;
        cudaMalloc(&dQ, H * HD * 4);
        cudaMalloc(&dK, NC * KV * HD * 4);
        cudaMalloc(&dV, NC * KV * HD * 4);
        cudaMalloc(&dt, H * RE * 4);
        cudaMalloc(&ds, H * 4);
        cudaMalloc(&dout, H * HD * 4);
        cudaMemcpy(dQ, Q.data(), H * HD * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dK, K.data(), NC * KV * HD * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dV, V.data(), NC * KV * HD * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dt, tb.data(), H * RE * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(ds, sk.data(), H * 4, cudaMemcpyHostToDevice);
        forge::cuda::launch_attention_rel(dQ, dK, dV, dt, ds, dout, H, KV, HD, NC, RE, pos, swa);
        cudaMemcpy(got.data(), dout, H * HD * 4, cudaMemcpyDeviceToHost);
        check(maxerr(ref, got) < 1e-4, "attention_rel matches CPU");
        cudaFree(dQ);
        cudaFree(dK);
        cudaFree(dV);
        cudaFree(dt);
        cudaFree(ds);
        cudaFree(dout);
    }

    // --- loop_control (down/gain/forget matmuls) ---
    {
        const int E = 256, R = 4;
        std::vector<float> cur(E), ref(E), got(E), msg(E);
        std::vector<float> down(R * 2 * E), gain(E * R), forget(E * R);
        for (int i = 0; i < E; ++i) {
            cur[i] = sinf(i * 0.7f);
            msg[i] = cosf(i * 0.5f);
        }
        for (size_t i = 0; i < down.size(); ++i)
            down[i] = sinf(i * 0.3f) * 0.2f;
        for (size_t i = 0; i < gain.size(); ++i)
            gain[i] = cosf(i * 0.4f) * 0.2f;
        for (size_t i = 0; i < forget.size(); ++i)
            forget[i] = sinf(i * 0.6f) * 0.2f;
        // CPU ref (matches inkling_engine.cpp loop_control)
        auto rms = [&](const float* x, float* y, int n) {
            float ss = 0;
            for (int i = 0; i < n; ++i)
                ss += x[i] * x[i];
            float iv = 1 / sqrtf(ss / n + 1e-6f);
            for (int i = 0; i < n; ++i)
                y[i] = x[i] * iv;
        };
        std::vector<float> h(2 * E), hd(R), g(E), f(E);
        rms(cur.data(), h.data(), E);
        rms(msg.data(), h.data() + E, E);
        rms(h.data(), h.data(), 2 * E);
        auto gemv = [](const float* W, const float* x, float* y, int o, int in) {
            for (int r = 0; r < o; ++r) {
                float s = 0;
                for (int k = 0; k < in; ++k)
                    s += W[r * in + k] * x[k];
                y[r] = s;
            }
        };
        gemv(down.data(), h.data(), hd.data(), R, 2 * E);
        gemv(gain.data(), hd.data(), g.data(), E, R);
        gemv(forget.data(), hd.data(), f.data(), E, R);
        for (int i = 0; i < E; ++i)
            ref[i] = (1.f - tanhf(f[i])) * cur[i] + tanhf(g[i]) * msg[i];
        // GPU
        float *dcur, *dmsg, *dd, *dg, *df, *dth, *dtd, *dtg, *dtf;
        auto mk = [&](size_t n) {
            float* p;
            cudaMalloc(&p, n * 4);
            return p;
        };
        dcur = mk(E);
        dmsg = mk(E);
        dd = mk(R * 2 * E);
        dg = mk(E * R);
        df = mk(E * R);
        dth = mk(2 * E);
        dtd = mk(R);
        dtg = mk(E);
        dtf = mk(E);
        auto cp = [&](float* d, const std::vector<float>& v) {
            cudaMemcpy(d, v.data(), v.size() * 4, cudaMemcpyHostToDevice);
        };
        cp(dcur, cur);
        cp(dmsg, msg);
        cp(dd, down);
        cp(dg, gain);
        cp(df, forget);
        forge::cuda::launch_loop_control(dcur, dmsg, dd, dg, df, dth, dtd, dtg, dtf, E, R);
        cudaMemcpy(got.data(), dcur, E * 4, cudaMemcpyDeviceToHost);
        check(maxerr(ref, got) < 2e-4, "loop_control matches CPU");
        cudaFree(dcur);
        cudaFree(dmsg);
        cudaFree(dd);
        cudaFree(dg);
        cudaFree(df);
        cudaFree(dth);
        cudaFree(dtd);
        cudaFree(dtg);
        cudaFree(dtf);
    }

    // --- fused Q2_0 GEMV vs CPU dequant+dot ---
    {
        const int N = 8, K = 256, NB = K / 64, RB = NB * 18;  // row bytes = 4*18
        std::vector<uint8_t> q(N * RB, 0);
        for (int r = 0; r < N; ++r)
            for (int b = 0; b < NB; ++b) {
                uint8_t* bp = q.data() + r * RB + b * 18;
                bp[0] = 0x00;
                bp[1] = 0x3c;  // d=1.0 fp16
            }
        std::vector<float> x(K, 0.5f), ref(N, 0), got(N, 0);
        for (int r = 0; r < N; ++r)
            for (int k = 0; k < K; ++k)
                ref[r] += x[k] * -1.f;  // code 0 -> -1*d
        void* dq;
        cudaMalloc(&dq, N * RB);
        cudaMemcpy(dq, q.data(), N * RB, cudaMemcpyHostToDevice);
        float* dx;
        cudaMalloc(&dx, K * 4);
        cudaMemcpy(dx, x.data(), K * 4, cudaMemcpyHostToDevice);
        float* dout;
        cudaMalloc(&dout, N * 4);
        forge::cuda::launch_gemv_q2_0(dx, dq, dout, K, N);
        cudaMemcpy(got.data(), dout, N * 4, cudaMemcpyDeviceToHost);
        check(maxerr(ref, got) < 1e-3, "fused Q2_0 GEMV matches CPU dequant+dot");
        cudaFree(dq);
        cudaFree(dx);
        cudaFree(dout);
    }

    std::printf("%s\n", g_fail ? "FAILED" : "ALL PASSED");
    return g_fail ? 1 : 0;
}
