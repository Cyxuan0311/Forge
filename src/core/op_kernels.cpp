#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

#include "cpu/common/thread_pool.h"

#ifdef USE_CUDA
#    include "../operators/cuda/cuda_elementwise.h"
#    include "../operators/cuda/cuda_gemv.h"
#    include "../operators/cuda/matmul_cuda.h"
#endif

#include "cpu/simd.h"
#include "forge/cuda_kernels.h"
#include "forge/dtype_contract.h"
#include "forge/fp8_utils.h"
#include "forge/op_dispatch.h"
#include "forge/operators.h"

namespace forge {
namespace {

// ---- Phase 3: dst-injection kernels ----
// These kernels write directly into dst->data(), eliminating graph-mode memcpy.

// ---- ADD_BIAS (dst injection): broadcast a 1-D bias [N] over rows of [M, N] ----
void add_bias_kernel_dst(const std::vector<TensorPtr>& inputs, TensorPtr dst, const int32_t*,
                         cudaStream_t stream) {
    auto x = inputs[0];
    auto b = inputs[1];
    const int N = static_cast<int>(b->shape().back());
    const int M = static_cast<int>(x->numel()) / (N > 0 ? N : 1);
    if (x->dtype() != DataType::FP32 || b->dtype() != DataType::FP32) {
        throw std::runtime_error("add_bias_kernel_dst: only FP32 supported (got " +
                                 dtype_name(x->dtype()) + " + " + dtype_name(b->dtype()) + ")");
    }
    const float* xd = reinterpret_cast<const float*>(x->data());
    const float* bd = reinterpret_cast<const float*>(b->data());
    float* od = reinterpret_cast<float*>(dst->data());
    if (x->device() == DeviceType::CUDA) {
#ifdef USE_CUDA
        for (int m = 0; m < M; ++m)
            cuda::launch_add_bias(xd + (size_t)m * N, bd, od + (size_t)m * N, N, stream);
#endif
    } else {
        for (int m = 0; m < M; ++m) {
            const float* xr = xd + (size_t)m * N;
            float* or_ = od + (size_t)m * N;
            for (int i = 0; i < N; ++i)
                or_[i] = xr[i] + bd[i];
        }
    }
}

// ---- ADD (dst injection) ----
// 6-A-6.4: stream forwarded to launch_* (default 0 = legacy stream).
// 6-A-8.0: native FP16 branch (FP16 storage, FP32 per-element compute, FP16
// out) -- the residual node of the end-to-end FP16 loop.
void add_kernel_dst(const std::vector<TensorPtr>& inputs, TensorPtr dst, const int32_t*,
                    cudaStream_t stream) {
    auto a = inputs[0];
    auto b = inputs[1];
    int n = static_cast<int>(a->numel());
    // 6-B-5: ADD is retired from require_no_bf16 -- it owns a real
    // __nv_bfloat16 kernel. The BF16 branch below runs before any gate/reject
    // so BF16 never reaches a float* cast.
    if (a->dtype() == DataType::BF16) {
        if (b->dtype() != DataType::BF16) {
            throw std::runtime_error(std::string("add_kernel_dst: BF16 a needs a BF16 b, got '") +
                                     dtype_name(b->dtype()) + "' (mixed dtypes fail loudly).");
        }
        const __nv_bfloat16* a_h = reinterpret_cast<const __nv_bfloat16*>(a->data());
        const __nv_bfloat16* b_h = reinterpret_cast<const __nv_bfloat16*>(b->data());
        __nv_bfloat16* o_h = reinterpret_cast<__nv_bfloat16*>(dst->data());
        if (a->device() == DeviceType::CUDA) {
#ifdef USE_CUDA
            require_dtype_supported("add_kernel_dst", OpType::ADD, a->dtype());
            require_dtype_supported("add_kernel_dst", OpType::ADD, b->dtype());
            cuda::launch_add_bf16(a_h, b_h, o_h, n, stream);
#endif
        } else {
            // CPU path is FP32-only by design: upcast locally, add in FP32, store BF16.
            for (int i = 0; i < n; ++i) {
                o_h[i] = __float2bfloat16(__bfloat162float(a_h[i]) + __bfloat162float(b_h[i]));
            }
        }
        return;
    }
    // 6-B-1: remaining non-FP16/BF16 dtypes -- reject BF16 before the FP16
    // branch or any float* cast below. (ADD no longer reaches this line with
    // BF16; the branch above returns first.)
    require_no_bf16("add_kernel_dst", OpType::ADD, a->dtype());
    require_no_bf16("add_kernel_dst", OpType::ADD, b->dtype());
    // 6-C-1: FP8 has no kernel on any ADD path (CUDA fallback is covered by
    // require_dtype_supported via the op_supports_fp8 ledger; this gate covers
    // the bare CPU fallback below).
    require_no_fp8("add_kernel_dst", OpType::ADD, a->dtype());
    require_no_fp8("add_kernel_dst", OpType::ADD, b->dtype());
    if (a->dtype() == DataType::FP16) {
        const __half* a_h = reinterpret_cast<const __half*>(a->data());
        const __half* b_h = reinterpret_cast<const __half*>(b->data());
        __half* o_h = reinterpret_cast<__half*>(dst->data());
        if (a->device() == DeviceType::CUDA) {
#ifdef USE_CUDA
            require_dtype_supported("add_kernel_dst", OpType::ADD, a->dtype());
            require_dtype_supported("add_kernel_dst", OpType::ADD, b->dtype());
            cuda::launch_add_fp16(a_h, b_h, o_h, n, stream);
#endif
        } else {
            // CPU path is FP32-only by design: upcast locally, add in FP32, store FP16.
            for (int i = 0; i < n; ++i) {
                o_h[i] = __float2half(__half2float(a_h[i]) + __half2float(b_h[i]));
            }
        }
        return;
    }
    if (a->device() == DeviceType::CUDA) {
#ifdef USE_CUDA
        require_dtype_supported("add_kernel_dst", OpType::ADD, a->dtype());
        require_dtype_supported("add_kernel_dst", OpType::ADD, b->dtype());
        cuda::launch_add_bias(static_cast<const float*>(a->data()),
                              static_cast<const float*>(b->data()),
                              static_cast<float*>(dst->data()), n, stream);
#endif
    } else {
        const float* a_data = static_cast<const float*>(a->data());
        const float* b_data = static_cast<const float*>(b->data());
        float* o_data = static_cast<float*>(dst->data());
        forge::cpu::add_f32_vec(a_data, b_data, o_data, n);
    }
}

// ---- MUL (dst injection) ----
// 6-A-8.0: native FP16 branch (FP16 storage, FP32 per-element compute, FP16
// out) -- the gate*up node of the end-to-end FP16 loop.
void mul_kernel_dst(const std::vector<TensorPtr>& inputs, TensorPtr dst, const int32_t*,
                    cudaStream_t stream) {
    auto a = inputs[0];
    auto b = inputs[1];
    int n = static_cast<int>(a->numel());
    // 6-B-5: MUL is retired from require_no_bf16 -- it owns a real
    // __nv_bfloat16 kernel. The BF16 branch below runs before any gate/reject
    // so BF16 never reaches a float* cast.
    if (a->dtype() == DataType::BF16) {
        if (b->dtype() != DataType::BF16) {
            throw std::runtime_error(std::string("mul_kernel_dst: BF16 a needs a BF16 b, got '") +
                                     dtype_name(b->dtype()) + "' (mixed dtypes fail loudly).");
        }
        const __nv_bfloat16* a_h = reinterpret_cast<const __nv_bfloat16*>(a->data());
        const __nv_bfloat16* b_h = reinterpret_cast<const __nv_bfloat16*>(b->data());
        __nv_bfloat16* o_h = reinterpret_cast<__nv_bfloat16*>(dst->data());
        if (a->device() == DeviceType::CUDA) {
#ifdef USE_CUDA
            require_dtype_supported("mul_kernel_dst", OpType::MUL, a->dtype());
            require_dtype_supported("mul_kernel_dst", OpType::MUL, b->dtype());
            cuda::launch_multiply_bf16(a_h, b_h, o_h, n, stream);
#endif
        } else {
            // CPU path is FP32-only by design: upcast locally, multiply in FP32, store BF16.
            for (int i = 0; i < n; ++i) {
                o_h[i] = __float2bfloat16(__bfloat162float(a_h[i]) * __bfloat162float(b_h[i]));
            }
        }
        return;
    }
    // 6-B-1: remaining non-FP16/BF16 dtypes -- reject BF16 before the FP16
    // branch or any float* cast below. (MUL no longer reaches this line with
    // BF16; the branch above returns first.)
    require_no_bf16("mul_kernel_dst", OpType::MUL, a->dtype());
    require_no_bf16("mul_kernel_dst", OpType::MUL, b->dtype());
    // 6-C-1: FP8 gate -- mirrors ADD (covers the bare CPU fallback below).
    require_no_fp8("mul_kernel_dst", OpType::MUL, a->dtype());
    require_no_fp8("mul_kernel_dst", OpType::MUL, b->dtype());
    if (a->dtype() == DataType::FP16) {
        const __half* a_h = reinterpret_cast<const __half*>(a->data());
        const __half* b_h = reinterpret_cast<const __half*>(b->data());
        __half* o_h = reinterpret_cast<__half*>(dst->data());
        if (a->device() == DeviceType::CUDA) {
#ifdef USE_CUDA
            require_dtype_supported("mul_kernel_dst", OpType::MUL, a->dtype());
            require_dtype_supported("mul_kernel_dst", OpType::MUL, b->dtype());
            cuda::launch_multiply_fp16(a_h, b_h, o_h, n, stream);
#endif
        } else {
            // CPU path is FP32-only by design: upcast locally, multiply in FP32, store FP16.
            for (int i = 0; i < n; ++i) {
                o_h[i] = __float2half(__half2float(a_h[i]) * __half2float(b_h[i]));
            }
        }
        return;
    }
    if (a->device() == DeviceType::CUDA) {
#ifdef USE_CUDA
        require_dtype_supported("mul_kernel_dst", OpType::MUL, a->dtype());
        require_dtype_supported("mul_kernel_dst", OpType::MUL, b->dtype());
        cuda::launch_multiply(static_cast<const float*>(a->data()),
                              static_cast<const float*>(b->data()),
                              static_cast<float*>(dst->data()), n, stream);
#endif
    } else {
        const float* a_data = static_cast<const float*>(a->data());
        const float* b_data = static_cast<const float*>(b->data());
        float* o_data = static_cast<float*>(dst->data());
        forge::cpu::mul_f32_vec(a_data, b_data, o_data, n);
    }
}

// ---- GELU_MUL (dst injection) ----
// out[i] = gelu(gate[i]) * up[i], exact-erf GELU (llama.cpp ggml_gelu), not the
// tanh approximation. Used by the Gemma4 per-layer embedding gate; the "up"
// input is a stable slice of the per-layer embedding cache (device pointer baked
// at build, refreshed each step by GraphRuntime), so the node is capture-safe.
void gelu_mul_kernel_dst(const std::vector<TensorPtr>& inputs, TensorPtr dst, const int32_t*,
                         cudaStream_t stream) {
    auto gate = inputs[0];
    auto up = inputs[1];
    if (!gate || !up || !dst)
        throw std::runtime_error("gelu_mul_kernel_dst: missing inputs");
    if (gate->dtype() != DataType::FP32 || up->dtype() != DataType::FP32 ||
        dst->dtype() != DataType::FP32)
        throw std::runtime_error("gelu_mul_kernel_dst: FP32 only");
    const int n = static_cast<int>(gate->numel());
    if (up->numel() != n)
        throw std::runtime_error("gelu_mul_kernel_dst: gate and up must have same numel");
    if (gate->device() == DeviceType::CUDA) {
#ifdef USE_CUDA
        cuda::launch_gelu_multiply(static_cast<const float*>(gate->data()),
                                   static_cast<const float*>(up->data()),
                                   static_cast<float*>(dst->data()), n, stream);
#endif
    } else {
        const float* g = static_cast<const float*>(gate->data());
        const float* u = static_cast<const float*>(up->data());
        float* o = static_cast<float*>(dst->data());
        for (int i = 0; i < n; ++i) {
            float v = g[i];
            o[i] = (0.5f * v * (1.0f + std::erf(v * 0.7071067811865475f))) * u[i];
        }
    }
}

// ---- GELU_MUL_PER_LAYER (dst injection) ----
// Mirrors Gemma4Embedding::apply_per_layer's CUDA path: out[s][d] =
// gelu(gate[s][d]) * ple[(ro + s) * n_per * n_layer + layer_idx * n_per + d].
// The "ple" input is the STABLE per-layer embedding device buffer (pointer
// baked at build, refreshed each step by GraphRuntime); the row offset `ro` is
// read from a device scalar (dev_dyn_[0] = start_pos) so the node is
// capture-safe. When the device scalar is null (no-dyn fallback), ro is the
// host-baked int32 in params[4].
void gelu_mul_per_layer_kernel_dst(const std::vector<TensorPtr>& inputs, TensorPtr dst,
                                   const int32_t* params, cudaStream_t stream) {
    auto gate = inputs[0];
    auto ple = inputs[1];
    if (!gate || !ple || !dst)
        throw std::runtime_error("gelu_mul_per_layer_kernel_dst: missing inputs");
    if (gate->dtype() != DataType::FP32 || ple->dtype() != DataType::FP32 ||
        dst->dtype() != DataType::FP32)
        throw std::runtime_error("gelu_mul_per_layer_kernel_dst: FP32 only");
    const int n_per = params[0];
    const int n_layer = params[1];
    const int layer_idx = params[2];
    const int host_ro = params[4];
    const int* ro_dev = nullptr;
    std::memcpy(&ro_dev, params + 5, sizeof(void*));
    const int seq_len = static_cast<int>(gate->shape()[0]);
    if (gate->device() == DeviceType::CUDA) {
#ifdef USE_CUDA
        cuda::launch_gelu_mul_per_layer(static_cast<const float*>(gate->data()),
                                        static_cast<const float*>(ple->data()),
                                        static_cast<float*>(dst->data()), seq_len, n_per, n_layer,
                                        layer_idx, host_ro, ro_dev, stream);
#endif
    } else {
        const float* g = static_cast<const float*>(gate->data());
        const float* p = static_cast<const float*>(ple->data());
        float* o = static_cast<float*>(dst->data());
        const int ro = ro_dev ? *ro_dev : host_ro;
        const int n = seq_len * n_per;
        for (int idx = 0; idx < n; ++idx) {
            const int s = idx / n_per;
            const int d = idx % n_per;
            float v = g[idx];
            float gelu_v = 0.5f * v * (1.0f + std::erf(v * 0.7071067811865475f));
            o[idx] = gelu_v * p[(ro + s) * n_per * n_layer + layer_idx * n_per + d];
        }
    }
}

// ---- SILU (dst injection) ----
void silu_kernel_dst(const std::vector<TensorPtr>& inputs, TensorPtr dst, const int32_t*,
                     cudaStream_t stream) {
    auto x = inputs[0];
    int n = static_cast<int>(x->numel());
    // 6-B-3: SILU is retired from require_no_bf16 -- it owns a real
    // __nv_bfloat16 kernel. The BF16 branch below runs before any gate/reject
    // so BF16 never reaches a float* cast.
    if (x->dtype() == DataType::BF16) {
        const __nv_bfloat16* x_h = reinterpret_cast<const __nv_bfloat16*>(x->data());
        __nv_bfloat16* o_h = reinterpret_cast<__nv_bfloat16*>(dst->data());
        if (x->device() == DeviceType::CUDA) {
#ifdef USE_CUDA
            require_dtype_supported("silu_kernel_dst", OpType::SILU, x->dtype());
            cuda::launch_silu_bf16(x_h, o_h, n, stream);
#endif
        } else {
            // CPU path is FP32-only by design: upcast locally, compute in FP32, store BF16.
            for (int i = 0; i < n; ++i) {
                float v = __bfloat162float(x_h[i]);
                o_h[i] = __float2bfloat16(v / (1.0f + std::exp(-v)));
            }
        }
        return;
    }
    // 6-B-1: remaining non-FP16/BF16 dtypes -- reject BF16 before the FP16
    // branch or any float* cast below. (SILU no longer reaches this line with
    // BF16; the branch above returns first.)
    require_no_bf16("silu_kernel_dst", OpType::SILU, x->dtype());
    // 6-C-3: native FP8 dst branch -- FP8 x routes to the real FP8 SiLU kernel
    // (SILU retired from the op_supports_fp8 ledger in 6-C-3). Mixed dtypes fall
    // through to require_no_fp8 below and fail loudly.
    if (x->dtype() == DataType::FP8_E4M3) {
        const uint8_t* x_p = static_cast<const uint8_t*>(x->data());
        uint8_t* o_p = static_cast<uint8_t*>(dst->data());
        if (x->device() == DeviceType::CUDA) {
#ifdef USE_CUDA
            require_dtype_supported("silu_kernel_dst", OpType::SILU, x->dtype());
            cuda::launch_silu_fp8(x_p, o_p, n, stream);
#endif
        } else {
            // CPU: decode FP8, FP32 SiLU, encode FP8 (FP8 is a real native dtype
            // path here, mirroring the 6-C-2 RMSNorm CPU FP8 decode/encode).
            for (int i = 0; i < n; ++i) {
                float v = fp8_e4m3_to_fp32(x_p[i]);
                o_p[i] = fp32_to_fp8_e4m3(v / (1.0f + std::exp(-v)));
            }
        }
        return;
    }
    // 6-C-1: FP8 gate -- mirrors ADD/MUL (covers the bare CPU fallback below).
    require_no_fp8("silu_kernel_dst", OpType::SILU, x->dtype());
    if (x->dtype() == DataType::FP16) {
        const __half* x_h = reinterpret_cast<const __half*>(x->data());
        __half* o_h = reinterpret_cast<__half*>(dst->data());
        if (x->device() == DeviceType::CUDA) {
#ifdef USE_CUDA
            cuda::launch_silu_fp16(x_h, o_h, n, stream);
#endif
        } else {
            std::vector<float> xf(n), of(n);
            for (int i = 0; i < n; ++i)
                xf[i] = __half2float(x_h[i]);
            for (int i = 0; i < n; ++i)
                of[i] = xf[i] / (1.0f + std::exp(-xf[i]));
            for (int i = 0; i < n; ++i)
                o_h[i] = __float2half(of[i]);
        }
        return;
    }
    if (x->device() == DeviceType::CUDA) {
#ifdef USE_CUDA
        require_dtype_supported("silu_kernel_dst", OpType::SILU, x->dtype());
        cuda::launch_silu(static_cast<const float*>(x->data()), static_cast<float*>(dst->data()), n,
                          stream);
#endif
    } else {
        const float* x_data = static_cast<const float*>(x->data());
        float* o_data = static_cast<float*>(dst->data());
        for (int i = 0; i < n; ++i) {
            float v = x_data[i];
            o_data[i] = v / (1.0f + std::exp(-v));
        }
    }
}

// ---- RMS_NORM (dst injection) ----
// inputs[0] = x, inputs[1] = weight
// params[0..1] = float eps
void rms_norm_kernel_dst(const std::vector<TensorPtr>& inputs, TensorPtr dst, const int32_t* params,
                         cudaStream_t stream) {
    auto x = inputs[0];
    auto weight = (inputs.size() > 1) ? inputs[1] : nullptr;
    float eps = 1e-6f;
    if (params) {
        std::memcpy(&eps, params, sizeof(float));
    }

    int rows = static_cast<int>(x->shape()[0]);
    int cols = static_cast<int>(x->shape()[1]);

    // 6-B-2: RMS_NORM is retired from require_no_bf16 -- it owns a real
    // __nv_bfloat16 kernel (BF16 storage, FP32 reduction). The BF16 branch
    // below runs before any gate/reject so BF16 never reaches a float* cast.
    if (x->dtype() == DataType::BF16) {
        const __nv_bfloat16* x_h = reinterpret_cast<const __nv_bfloat16*>(x->data());
        const __nv_bfloat16* w_h =
            weight ? reinterpret_cast<const __nv_bfloat16*>(weight->data()) : nullptr;
        __nv_bfloat16* o_h = reinterpret_cast<__nv_bfloat16*>(dst->data());
        if (x->device() == DeviceType::CUDA) {
#ifdef USE_CUDA
            require_dtype_supported("rms_norm_kernel_dst", OpType::RMS_NORM, x->dtype());
            if (weight) {
                require_dtype_supported("rms_norm_kernel_dst/weight", OpType::RMS_NORM,
                                        weight->dtype());
                if (weight->dtype() != DataType::BF16) {
                    throw std::runtime_error(
                        std::string("rms_norm_kernel_dst: BF16 x needs a BF16 weight, got '") +
                        dtype_name(weight->dtype()) + "' (mixed dtypes fail loudly).");
                }
                cuda::launch_rms_norm_bf16(x_h, w_h, o_h, rows, cols, eps, stream);
            } else {
                cuda::launch_rms_norm_unweighted_bf16(x_h, o_h, rows, cols, eps, stream);
            }
#endif
        } else {
            // CPU path is FP32-only by design: upcast locally, run the FP32 row kernel, store BF16.
            std::vector<float> xf(cols), of(rows * cols);
            for (int r = 0; r < rows; ++r) {
                for (int c = 0; c < cols; ++c)
                    xf[c] = __bfloat162float(x_h[r * cols + c]);
                const float* wrow = nullptr;
                std::vector<float> wf;
                if (weight) {
                    if (weight->dtype() != DataType::BF16) {
                        throw std::runtime_error(
                            std::string(
                                "rms_norm_kernel_dst (CPU): BF16 x needs a BF16 weight, got '") +
                            dtype_name(weight->dtype()) + "'.");
                    }
                    wf.assign(cols, 0.0f);
                    for (int c = 0; c < cols; ++c)
                        wf[c] = __bfloat162float(w_h[c]);
                    wrow = wf.data();
                }
                forge::cpu::rms_norm_row_f32(xf.data(), wrow, of.data() + r * cols, cols, eps);
            }
            for (size_t k = 0; k < of.size(); ++k)
                o_h[k] = __float2bfloat16(of[k]);
        }
        return;
    }
    // 6-B-1: remaining non-FP16/BF16 dtypes (and BF16 for non-retired ops) --
    // reject BF16 before the FP16 branch or any float* cast below. (RMS_NORM no
    // longer reaches this line with BF16; the branch above returns first.)
    require_no_bf16("rms_norm_kernel_dst", OpType::RMS_NORM, x->dtype());
    if (weight) {
        require_no_bf16("rms_norm_kernel_dst/weight", OpType::RMS_NORM, weight->dtype());
    }
    // 6-C-2: native FP8 dst branch -- FP8 x + FP8 weight (or unweighted) route
    // to the real FP8 kernel (RMS_NORM retired from the op_supports_fp8
    // ledger). Mixed FP8/FP32 falls through to require_no_fp8 below and fails
    // loudly (no silent re-cast of the weight as uint8_t).
    if (x->dtype() == DataType::FP8_E4M3 && (!weight || weight->dtype() == DataType::FP8_E4M3)) {
        const uint8_t* x_p = static_cast<const uint8_t*>(x->data());
        uint8_t* o_p = static_cast<uint8_t*>(dst->data());
        if (x->device() == DeviceType::CUDA) {
#ifdef USE_CUDA
            if (weight) {
                cuda::launch_rms_norm_fp8(x_p, static_cast<const uint8_t*>(weight->data()), o_p,
                                          rows, cols, eps, stream);
            } else {
                cuda::launch_rms_norm_unweighted_fp8(x_p, o_p, rows, cols, eps, stream);
            }
#endif
        } else {
            // CPU: FP32-only row kernel -- decode FP8, FP32 row norm, encode FP8.
            std::vector<float> xf(cols), of(static_cast<size_t>(rows) * cols);
            for (int r = 0; r < rows; ++r) {
                for (int c = 0; c < cols; ++c) {
                    xf[c] = fp8_e4m3_to_fp32(x_p[static_cast<size_t>(r) * cols + c]);
                }
                const float* wrow = nullptr;
                std::vector<float> wf;
                if (weight) {
                    const uint8_t* w_p = static_cast<const uint8_t*>(weight->data());
                    wf.assign(cols, 0.0f);
                    for (int c = 0; c < cols; ++c)
                        wf[c] = fp8_e4m3_to_fp32(w_p[c]);
                    wrow = wf.data();
                }
                forge::cpu::rms_norm_row_f32(xf.data(), wrow,
                                             of.data() + static_cast<size_t>(r) * cols, cols, eps);
            }
            for (size_t k = 0; k < of.size(); ++k)
                o_p[k] = fp32_to_fp8_e4m3(of[k]);
        }
        return;
    }
    // 6-C-1: FP8 gate -- mirrors ADD/MUL (covers the bare CPU fallback below).
    require_no_fp8("rms_norm_kernel_dst", OpType::RMS_NORM, x->dtype());
    if (weight) {
        require_no_fp8("rms_norm_kernel_dst/weight", OpType::RMS_NORM, weight->dtype());
    }
    if (x->dtype() == DataType::FP16) {
        const __half* x_h = reinterpret_cast<const __half*>(x->data());
        const __half* w_h = weight ? reinterpret_cast<const __half*>(weight->data()) : nullptr;
        __half* o_h = reinterpret_cast<__half*>(dst->data());
        if (x->device() == DeviceType::CUDA) {
#ifdef USE_CUDA
            if (weight) {
                cuda::launch_rms_norm_fp16(x_h, w_h, o_h, rows, cols, eps, stream);
            } else {
                // 无权重 RMSNorm 必须走设备端 kernel: 传 host 侧 ones 指针会触发
                // illegal memory access (device 解引用 host 地址)。
                cuda::launch_rms_norm_unweighted_fp16(x_h, o_h, rows, cols, eps, stream);
            }
#endif
        } else {
            // CPU path is FP32-only by design: upcast locally, run the FP32 row kernel, store FP16.
            std::vector<float> xf(cols), of(rows * cols);
            for (int r = 0; r < rows; ++r) {
                for (int c = 0; c < cols; ++c)
                    xf[c] = __half2float(x_h[r * cols + c]);
                const float* wrow = nullptr;
                std::vector<float> wf;
                if (weight) {
                    wf.assign(cols, 0.0f);
                    for (int c = 0; c < cols; ++c)
                        wf[c] = __half2float(w_h[c]);
                    wrow = wf.data();
                }
                forge::cpu::rms_norm_row_f32(xf.data(), wrow, of.data() + r * cols, cols, eps);
            }
            for (size_t k = 0; k < of.size(); ++k)
                o_h[k] = __float2half(of[k]);
        }
        return;
    }

    if (x->device() == DeviceType::CUDA) {
#ifdef USE_CUDA
        require_dtype_supported("rms_norm_kernel_dst", OpType::RMS_NORM, x->dtype());
        if (weight) {
            require_dtype_supported("rms_norm_kernel_dst/weight", OpType::RMS_NORM,
                                    weight->dtype());
            // Optional fused quantize: params[1] > 0 asks the single-row norm
            // to also fill the GEMV shared Q8_1 slot for the following GEMVs.
            const int quant_uses = params ? params[1] : 0;
            if (rows == 1 && quant_uses > 0 &&
                cuda::launch_rms_norm_quantize_q8_1(
                    static_cast<const float*>(x->data()),
                    static_cast<const float*>(weight->data()),
                    static_cast<float*>(dst->data()), cols, eps, quant_uses, stream)) {
                return;
            }
            cuda::launch_rms_norm(static_cast<const float*>(x->data()),
                                  static_cast<const float*>(weight->data()),
                                  static_cast<float*>(dst->data()), rows, cols, eps, stream);
        } else {
            // host 侧 ones 向量不是设备指针, 直接用于 kernel 会非法访存。
            cuda::launch_rms_norm_unweighted(static_cast<const float*>(x->data()),
                                             static_cast<float*>(dst->data()), rows, cols, eps,
                                             stream);
        }
#endif
    } else {
        const float* x_data = static_cast<const float*>(x->data());
        const float* w_data = weight ? static_cast<const float*>(weight->data()) : nullptr;
        float* o_data = static_cast<float*>(dst->data());

        cpu::parallel_for(rows, [&](int r) {
            const float* x_row = x_data + r * cols;
            float* o_row = o_data + r * cols;
            forge::cpu::rms_norm_row_f32(x_row, w_data, o_row, cols, eps);
        });
    }
}

// ---- ROPE (dst injection) ----
// inputs[0] = tensor (either Q or K)
// params layout:
//   [0] = is_q (0 = K, 1 = Q)
//   [1] = num_heads (for Q) or num_kv_heads (for K)
//   [2] = head_dim
//   [3] = seq_len
//   [4..5] = int64_t start_pos
//   [6..7] = float rope_theta
//   [8] = use_neox (0/1)
//   [9] = device_type (0=CPU, 1=CUDA)
// 6-A-6.4: stream forwarded. ROPE stays FP32-only (no FP16 branch — see 6-A-6.3 gate).
void rope_kernel_dst(const std::vector<TensorPtr>& inputs, TensorPtr dst, const int32_t* params,
                     cudaStream_t stream) {
    auto x = inputs[0];
    if (!params)
        return;

    // 6-B-1 (P1): ROPE is FP32-only with no lowp branch -- any non-FP32 dtype
    // (including BF16) must fail loudly instead of being read as float below.
    // ROPE stays out of op_supports_lowp (not whitelisted); the gate + BF16
    // check together give the same loud behavior as the audited ops.
    require_dtype_supported("rope_kernel_dst", OpType::ROPE, x->dtype());
    require_no_bf16("rope_kernel_dst", OpType::ROPE, x->dtype());
    if (x->dtype() != DataType::FP32) {
        throw std::runtime_error(
            std::string("rope_kernel_dst: dtype '") + dtype_name(x->dtype()) +
            "' has no native kernel. ROPE is FP32-only; BF16 arrives with 6-B.");
    }

    int is_q = params[0];
    int num_h = params[1];
    int head_dim = params[2];
    // 6-A-fix: derive seq_len from the actual tensor, NOT params[3]. The builder
    // packs bctx.seq_len (the max context window) into params[3], but at decode
    // time the input holds only 1 token. Using the max context to size the launch
    // grid overflows the 1D grid dimension limit (cudaErrorInvalidConfiguration)
    // and reads OOB. Match ops::rope, which uses x->shape()[0] (= real token count).
    int seq_len = static_cast<int>(x->shape()[0]);
    int64_t start_pos;
    std::memcpy(&start_pos, params + 4, sizeof(int64_t));
    float rope_theta;
    std::memcpy(&rope_theta, params + 6, sizeof(float));
    // CUDA Graph capture: when the builder packed a device-side dynamic param
    // buffer ([10..11], [0]=start_pos), the kernel loads the true position from
    // it so replay picks up per-step changes without re-issuing kernel params.
    const int64_t* dev_dyn = nullptr;
    std::memcpy(&dev_dyn, params + 10, sizeof(void*));
    DeviceType dev = (params[9] == 1) ? DeviceType::CUDA : DeviceType::CPU;
    // Partial rotary (Qwen3.5 partial-rot / text MRoPE): only params[12] dims
    // rotate (rotate-half pairs within n_rot), the tail passes through.
    // 0 (= packed default / deepseek's own packer) means full head_dim.
    int n_rot = params[12];
    if (n_rot <= 0 || n_rot > head_dim)
        n_rot = head_dim;
    // [15]: llama.cpp GGML_ROPE_TYPE_NORMAL (consecutive pairs) instead of the
    // split-half layout used by the Standard/NeoX kernels.
    const int interleaved = params[15];

    if (dev == DeviceType::CUDA) {
#ifdef USE_CUDA
        const int64_t* dev_pos = dev_dyn;  // dev_dyn[0] = start_pos
        if (interleaved && n_rot == head_dim) {
            if (is_q) {
                cuda::launch_rope_gqa_interleaved(
                    static_cast<const float*>(x->data()), nullptr, static_cast<float*>(dst->data()),
                    nullptr, num_h, 0, head_dim, seq_len, start_pos, rope_theta, stream, dev_pos);
            } else {
                cuda::launch_rope_gqa_interleaved(nullptr, static_cast<const float*>(x->data()),
                                                  nullptr, static_cast<float*>(dst->data()), 0,
                                                  num_h, head_dim, seq_len, start_pos, rope_theta,
                                                  stream, dev_pos);
            }
        } else if (is_q) {
            // 6-A-fix: q-path must write to dst (q_out=dst, k_out=nullptr). The
            // previous (x, nullptr, nullptr, dst, ...) passed q_out=nullptr, so the
            // q kernel wrote through a null pointer -> cudaErrorIllegalAddress.
            if (n_rot != head_dim) {
                cuda::launch_rope_gqa_partial(static_cast<const float*>(x->data()), nullptr,
                                              static_cast<float*>(dst->data()), nullptr, num_h, 0,
                                              head_dim, n_rot, seq_len, start_pos, rope_theta,
                                              stream, dev_pos);
            } else {
                cuda::launch_rope_gqa(static_cast<const float*>(x->data()), nullptr,
                                      static_cast<float*>(dst->data()), nullptr, num_h, 0, head_dim,
                                      seq_len, start_pos, rope_theta, stream, dev_pos);
            }
        } else {
            if (n_rot != head_dim) {
                cuda::launch_rope_gqa_partial(nullptr, static_cast<const float*>(x->data()),
                                              nullptr, static_cast<float*>(dst->data()), 0, num_h,
                                              head_dim, n_rot, seq_len, start_pos, rope_theta,
                                              stream, dev_pos);
            } else {
                cuda::launch_rope_gqa(nullptr, static_cast<const float*>(x->data()), nullptr,
                                      static_cast<float*>(dst->data()), 0, num_h, head_dim, seq_len,
                                      start_pos, rope_theta, stream, dev_pos);
            }
        }
#endif
    } else {
        int stride = num_h * head_dim;
        const float* x_data = static_cast<const float*>(x->data());
        float* o_data = static_cast<float*>(dst->data());
        if (interleaved) {
            // GGML_ROPE_TYPE_NORMAL: rotate consecutive pairs (i, i+1).
            for (int s = 0; s < seq_len; ++s) {
                for (int h = 0; h < num_h; ++h) {
                    for (int i = 0; i + 1 < n_rot; i += 2) {
                        float freq = std::pow(rope_theta, -static_cast<float>(i) / head_dim);
                        float angle = (start_pos + s) * freq;
                        float cos_a = std::cos(angle);
                        float sin_a = std::sin(angle);
                        int idx0 = s * stride + h * head_dim + i;
                        int idx1 = idx0 + 1;
                        o_data[idx0] = x_data[idx0] * cos_a - x_data[idx1] * sin_a;
                        o_data[idx1] = x_data[idx0] * sin_a + x_data[idx1] * cos_a;
                    }
                    for (int d = n_rot; d < head_dim; ++d)
                        o_data[s * stride + h * head_dim + d] =
                            x_data[s * stride + h * head_dim + d];
                }
            }
            return;
        }
        const int n_half = n_rot / 2;
        for (int s = 0; s < seq_len; ++s) {
            for (int h = 0; h < num_h; ++h) {
                // Rotate the first n_rot dims (rotate-half pairs within n_rot);
                // freq denominator is n_rot, matching Qwen35Rope::apply_cpu.
                for (int d = 0; d < n_half; ++d) {
                    float freq = 1.0f / std::pow(rope_theta, 2.0f * d / n_rot);
                    float angle = (start_pos + s) * freq;
                    float cos_a = std::cos(angle);
                    float sin_a = std::sin(angle);
                    int idx0 = s * stride + h * head_dim + d;
                    int idx1 = idx0 + n_half;
                    o_data[idx0] = x_data[idx0] * cos_a - x_data[idx1] * sin_a;
                    o_data[idx1] = x_data[idx0] * sin_a + x_data[idx1] * cos_a;
                }
                // Passthrough: dims [n_rot, head_dim) are copied unchanged (dst
                // may be a separate planned buffer, so an explicit copy is
                // required even for the "unchanged" tail).
                for (int d = n_rot; d < head_dim; ++d) {
                    o_data[s * stride + h * head_dim + d] = x_data[s * stride + h * head_dim + d];
                }
            }
        }
    }
}

// ---- ROPE_MROPE (dst injection) ----
// Multi-segment MRoPE (Qwen3-VL): head_dim split into t/h/w sections. Layout
// mirrors ROPE for [0..12] (is_q, num_h, head_dim, seq_len, start_pos i64,
// theta, use_neox, dev_type, n_rot), plus [13..14] = device pointer to a [3]
// int64 (t,h,w) position array (nullptr => all sections use start_pos, the
// text-degenerate case). dev_dyn[0] (params[10..11]) drives the per-step
// position under CUDA-graph capture replay, identical to ROPE.
void rope_mrope_kernel_dst(const std::vector<TensorPtr>& inputs, TensorPtr dst,
                           const int32_t* params, cudaStream_t stream) {
    auto x = inputs[0];
    if (!params)
        return;
    require_dtype_supported("rope_mrope_kernel_dst", OpType::ROPE_MROPE, x->dtype());
    require_no_bf16("rope_mrope_kernel_dst", OpType::ROPE_MROPE, x->dtype());
    if (x->dtype() != DataType::FP32) {
        throw std::runtime_error(std::string("rope_mrope_kernel_dst: dtype '") +
                                 dtype_name(x->dtype()) +
                                 "' has no native kernel. ROPE_MROPE is FP32-only.");
    }

    int is_q = params[0];
    int num_h = params[1];
    int head_dim = params[2];
    int seq_len = static_cast<int>(x->shape()[0]);
    int64_t start_pos;
    std::memcpy(&start_pos, params + 4, sizeof(int64_t));
    float rope_theta;
    std::memcpy(&rope_theta, params + 6, sizeof(float));
    const int64_t* dev_dyn = nullptr;
    std::memcpy(&dev_dyn, params + 10, sizeof(void*));
    const int64_t* pos3 = nullptr;
    std::memcpy(&pos3, params + 13, sizeof(void*));
    int n_rot = params[12];
    if (n_rot <= 0 || n_rot > head_dim)
        n_rot = head_dim;

    DeviceType dev = (params[9] == 1) ? DeviceType::CUDA : DeviceType::CPU;
    if (dev == DeviceType::CUDA) {
#ifdef USE_CUDA
        const int64_t* dev_pos = dev_dyn;  // dev_dyn[0] = start_pos (shared by all sections)
        const float* x_ptr = static_cast<const float*>(x->data());
        float* dst_ptr = static_cast<float*>(dst->data());
        // For K the num_heads slot carries num_kv_heads; launch_rope_mrope takes
        // the head count per side via is_q (k path uses 0 kv heads for the q dim).
        if (is_q) {
            cuda::launch_rope_mrope(x_ptr, dst_ptr, num_h, head_dim, n_rot, seq_len, start_pos,
                                    rope_theta, stream, dev_pos, pos3);
        } else {
            cuda::launch_rope_mrope(x_ptr, dst_ptr, num_h, head_dim, n_rot, seq_len, start_pos,
                                    rope_theta, stream, dev_pos, pos3);
        }
#endif
    } else {
        const int n_half = n_rot / 2;
        int stride = num_h * head_dim;
        const float* x_data = static_cast<const float*>(x->data());
        float* o_data = static_cast<float*>(dst->data());
        for (int s = 0; s < seq_len; ++s) {
            for (int h = 0; h < num_h; ++h) {
                for (int d = 0; d < n_half; ++d) {
                    float freq = 1.0f / std::pow(rope_theta, 2.0f * d / n_rot);
                    float angle = (start_pos + s) * freq;
                    float cos_a = std::cos(angle);
                    float sin_a = std::sin(angle);
                    int idx0 = s * stride + h * head_dim + d;
                    int idx1 = idx0 + n_half;
                    o_data[idx0] = x_data[idx0] * cos_a - x_data[idx1] * sin_a;
                    o_data[idx1] = x_data[idx0] * sin_a + x_data[idx1] * cos_a;
                }
                for (int d = n_rot; d < head_dim; ++d) {
                    o_data[s * stride + h * head_dim + d] = x_data[s * stride + h * head_dim + d];
                }
            }
        }
    }
}

// ---- ROPE_LFM3 (dst injection) ----
// LFM3 proportional RoPE: Gemma4 kernel math (q_scale 1.0) with an optional
// per-dim freq-factor divisor (rope_freqs; nullptr => full rotation, used by SWA
// layers with rope_theta_swa). Single-sided (one of Q/K per node). Layout mirrors
// ROPE for [0..2] (is_q, num_h, head_dim), [4..5] = start_pos i64, [6..7] = theta,
// [8] = dev_type, [9..10] = freq_factors device pointer, [11..12] = dev_dyn
// pointer (dev_dyn[0] drives the per-step position under CUDA-graph capture).
void rope_lfm3_kernel_dst(const std::vector<TensorPtr>& inputs, TensorPtr dst,
                          const int32_t* params, cudaStream_t stream) {
    auto x = inputs[0];
    if (!params)
        return;
    if (x->dtype() != DataType::FP32)
        throw std::runtime_error("rope_lfm3_kernel_dst: FP32 only (ROPE_LFM3 is FP32-only)");
    int num_h = params[1];
    int head_dim = params[2];
    // Derive seq_len from the actual tensor (decode holds 1 token, not the window).
    int seq_len = static_cast<int>(x->shape()[0]);
    int64_t start_pos;
    std::memcpy(&start_pos, params + 4, sizeof(int64_t));
    float rope_theta;
    std::memcpy(&rope_theta, params + 6, sizeof(float));
    DeviceType dev = (params[8] == 1) ? DeviceType::CUDA : DeviceType::CPU;
    const float* freq_factors = nullptr;
    std::memcpy(&freq_factors, params + 9, sizeof(void*));
    const int64_t* dev_dyn = nullptr;
    std::memcpy(&dev_dyn, params + 11, sizeof(void*));
    if (dev == DeviceType::CUDA) {
#ifdef USE_CUDA
        const int64_t* dev_pos = dev_dyn;  // dev_dyn[0] = start_pos
        cuda::launch_rope_lfm3(static_cast<const float*>(x->data()),
                               static_cast<float*>(dst->data()), num_h, head_dim, seq_len,
                               start_pos, rope_theta, freq_factors, stream, dev_pos);
#endif
    } else {
        // CPU fallback: NeoX split-half with optional freq divisor.
        const int half_dim = head_dim / 2;
        const int stride = num_h * head_dim;
        const float* x_data = static_cast<const float*>(x->data());
        float* o_data = static_cast<float*>(dst->data());
        for (int s = 0; s < seq_len; ++s) {
            const int64_t pos = start_pos + s;
            for (int h = 0; h < num_h; ++h) {
                for (int d = 0; d < half_dim; ++d) {
                    float freq =
                        1.0f / std::pow(rope_theta, 2.0f * d / static_cast<float>(head_dim));
                    if (freq_factors)
                        freq /= freq_factors[d];
                    float angle = static_cast<float>(pos) * freq;
                    float c = std::cos(angle);
                    float sn = std::sin(angle);
                    int i0 = s * stride + h * head_dim + d;
                    int i1 = i0 + half_dim;
                    o_data[i0] = x_data[i0] * c - x_data[i1] * sn;
                    o_data[i1] = x_data[i0] * sn + x_data[i1] * c;
                }
            }
        }
    }
}

// ---- ROPE_GEMMA4 (dst injection) ----
// Gemma4 proportional RoPE: same kernel math as ROPE_LFM3 (NeoX split-half,
// optional per-dim freq-factor divisor) but the Q side carries the
// sqrt(head_dim) prescale (K side 1.0) that LFM3 folds into the SDPA instead.
// Single-sided (one of Q/K per node); params[0]=is_q selects the prescale.
// Param layout identical to ROPE_LFM3: [0]=is_q [1]=num_h [2]=head_dim
// [4..5]=start_pos i64 [6..7]=theta [8]=dev_type [9..10]=freq_factors ptr
// [11..12]=dev_dyn ptr (dev_dyn[0] drives the per-step position under capture).
void rope_gemma4_kernel_dst(const std::vector<TensorPtr>& inputs, TensorPtr dst,
                            const int32_t* params, cudaStream_t stream) {
    auto x = inputs[0];
    if (!params)
        return;
    if (x->dtype() != DataType::FP32)
        throw std::runtime_error("rope_gemma4_kernel_dst: FP32 only (ROPE_GEMMA4 is FP32-only)");
    bool is_q = params[0] != 0;
    int num_h = params[1];
    int head_dim = params[2];
    int seq_len = static_cast<int>(x->shape()[0]);
    int64_t start_pos;
    std::memcpy(&start_pos, params + 4, sizeof(int64_t));
    float rope_theta;
    std::memcpy(&rope_theta, params + 6, sizeof(float));
    DeviceType dev = (params[8] == 1) ? DeviceType::CUDA : DeviceType::CPU;
    const float* freq_factors = nullptr;
    std::memcpy(&freq_factors, params + 9, sizeof(void*));
    const int64_t* dev_dyn = nullptr;
    std::memcpy(&dev_dyn, params + 11, sizeof(void*));
    const float scale = is_q ? std::sqrt(static_cast<float>(head_dim)) : 1.0f;
    if (dev == DeviceType::CUDA) {
#ifdef USE_CUDA
        const int64_t* dev_pos = dev_dyn;  // dev_dyn[0] = start_pos
        cuda::launch_rope_gemma4_single(
            static_cast<const float*>(x->data()), static_cast<float*>(dst->data()), num_h, head_dim,
            seq_len, start_pos, rope_theta, freq_factors, scale, stream, dev_pos);
#endif
    } else {
        // CPU fallback: NeoX split-half with optional freq divisor + Q prescale.
        const int half_dim = head_dim / 2;
        const int stride = num_h * head_dim;
        const float* x_data = static_cast<const float*>(x->data());
        float* o_data = static_cast<float*>(dst->data());
        for (int s = 0; s < seq_len; ++s) {
            const int64_t pos = start_pos + s;
            for (int h = 0; h < num_h; ++h) {
                for (int d = 0; d < half_dim; ++d) {
                    float freq =
                        1.0f / std::pow(rope_theta, 2.0f * d / static_cast<float>(head_dim));
                    if (freq_factors)
                        freq /= freq_factors[d];
                    float angle = static_cast<float>(pos) * freq;
                    float c = std::cos(angle);
                    float sn = std::sin(angle);
                    int i0 = s * stride + h * head_dim + d;
                    int i1 = i0 + half_dim;
                    o_data[i0] = (x_data[i0] * c - x_data[i1] * sn) * scale;
                    o_data[i1] = (x_data[i0] * sn + x_data[i1] * c) * scale;
                }
            }
        }
    }
}

// ---- SCALE (dst injection) ----
// y = x * s, s from params[0..1] (float). The imperative layer scale multiplies
// in place; the graph node writes a planned dst buffer, hence the out-of-place
// launcher. Element-wise, no reduction: bit-identical to the in-place multiply.
void scale_kernel_dst(const std::vector<TensorPtr>& inputs, TensorPtr dst, const int32_t* params,
                      cudaStream_t stream) {
    if (!params || inputs.empty() || !inputs[0] || !dst)
        throw std::runtime_error("scale_kernel_dst: missing inputs/params");
    if (inputs[0]->dtype() != DataType::FP32 || dst->dtype() != DataType::FP32)
        throw std::runtime_error("scale_kernel_dst: FP32 only");
    float s;
    std::memcpy(&s, params, sizeof(float));
    const int n = static_cast<int>(inputs[0]->numel());
    if (inputs[0]->device() == DeviceType::CUDA) {
#ifdef USE_CUDA
        cuda::launch_scale_to(static_cast<const float*>(inputs[0]->data()),
                              static_cast<float*>(dst->data()), s, n, stream);
#endif
    } else {
        const float* x = static_cast<const float*>(inputs[0]->data());
        float* y = static_cast<float*>(dst->data());
        for (int i = 0; i < n; ++i)
            y[i] = x[i] * s;
    }
}

// ---- Legacy kernels (for ops not yet migrated to dst injection) ----
// 6-A-6.4: stream plumbed through to ops::matmul_transB (native FP16 cuBLAS
// honors it). No dst injection here by design (see 6-A-6.4 scope: A).
TensorPtr mul_mat_transb_kernel(const std::vector<TensorPtr>& inputs, const int32_t*,
                                cudaStream_t stream) {
    TensorPtr bias = (inputs.size() > 2) ? inputs[2] : nullptr;
    return ops::matmul_transB(inputs[0], inputs[1], bias, stream);
}

// ---- FLASH_ATTN_GQA (legacy) ----
// 6-A-7: native FP16 branch added (all-FP16 QKV, FP32 math, FP16 out, stream
// honored from day one). FP32 path unchanged. Mixed dtypes / non-GQA CUDA /
// CPU: unchanged behavior. Unsupported FP16 configs throw loudly — never
// reinterpreted as float.
TensorPtr flash_attn_gqa_kernel(const std::vector<TensorPtr>& inputs, const int32_t* params,
                                cudaStream_t stream, TensorPtr prealloc_out) {
    auto q = inputs[0];
    auto k = inputs[1];
    auto v = inputs[2];
    if (!params)
        return nullptr;

    int num_heads = params[0];
    int num_kv_heads = params[1];
    int head_dim = params[2];
    bool causal = params[3] != 0;
    DeviceType dev = (params[4] == 1) ? DeviceType::CUDA : DeviceType::CPU;

    int seq_len_q = static_cast<int>(q->shape()[0]);
    int total_len = static_cast<int>(k->shape()[0]);

    // graph_decode_kit.h packs the visible KV length into params[5..6] whenever
    // the builder hands attention the WHOLE KV store (a pointer that stays
    // stable across steps, which is what makes CUDA Graph capture possible):
    //   [5..6] kv_len (int64, <=0 => derive from the K tensor shape).
    // flash_attn_gqa_kernel_dst honors it, but this legacy kernel -- the only
    // one registered for CPU -- used to ignore it and treat every store row as
    // valid KV. That reads unwritten rows and corrupts the entire graph forward
    // (and the incremental decode length). Keep the shape fallback for
    // slice-view mode, and clamp so a foreign/older params layout can never
    // make us read past the tensor.
    int64_t kv_len_param = 0;
    std::memcpy(&kv_len_param, params + 5, sizeof(int64_t));
    if (kv_len_param > 0 && kv_len_param <= static_cast<int64_t>(k->shape()[0]))
        total_len = static_cast<int>(kv_len_param);

    // 6-B-6 native BF16-Q decode: Q BF16, K/V FP32 (authoritative KV store),
    // GQA, seq_len_q == 1. 6-B-6.7 extends K/V to BF16 (authoritative BF16 KV):
    // the K/V dtype selects the kernel (FP32 -> bf16q launch, BF16 -> bf16
    // launch); mixed or other K/V dtypes keep loud rejection. 6-B-7.0 unlocks
    // BF16 prefill (all-BF16 QKV vectorized kernel) for the E2E closed loop.
    // Placed before the FP32 GQA branch so BF16 Q never reaches the
    // require_no_bf16 rejects below (retired call site).
    if (dev == DeviceType::CUDA && q->dtype() == DataType::BF16) {
        require_dtype_supported("flash_attn_gqa_kernel/q", OpType::FLASH_ATTN_GQA, q->dtype());
        require_dtype_supported("flash_attn_gqa_kernel/k", OpType::FLASH_ATTN_GQA, k->dtype());
        require_dtype_supported("flash_attn_gqa_kernel/v", OpType::FLASH_ATTN_GQA, v->dtype());
        const bool kv_fp32 = (k->dtype() == DataType::FP32 && v->dtype() == DataType::FP32);
        const bool kv_bf16 = (k->dtype() == DataType::BF16 && v->dtype() == DataType::BF16);
        if (!kv_fp32 && !kv_bf16) {
            throw std::runtime_error(
                "flash_attn_gqa_kernel: native BF16 decode needs all-FP32 or all-BF16 K/V, got '" +
                dtype_name(k->dtype()) + "' / '" + dtype_name(v->dtype()) +
                "' (mixed K/V fail loudly).");
        }
        if (num_kv_heads >= num_heads) {
            throw std::runtime_error(
                "flash_attn_gqa_kernel: BF16 non-GQA (MHA) has no native kernel yet (6-B-6: "
                "decode-first GQA only).");
        }
        if (head_dim != 16 && head_dim != 32 && head_dim != 64 && head_dim != 96 &&
            head_dim != 128) {
            throw std::runtime_error("flash_attn_gqa_kernel: BF16 attention unsupported head_dim=" +
                                     std::to_string(head_dim) + " (6-B-6: 16/32/64/96/128 only).");
        }
        const std::vector<int64_t> attn_shape = {seq_len_q, num_heads * head_dim};
        auto attn_out =
            (prealloc_out && prealloc_out->device() == DeviceType::CUDA &&
             prealloc_out->dtype() == DataType::BF16 && prealloc_out->shape() == attn_shape)
                ? prealloc_out
                : std::make_shared<Tensor>(DataType::BF16, attn_shape, DeviceType::CUDA);
#ifdef USE_CUDA
        if (seq_len_q != 1) {
            // 6-B-7.0: native BF16 prefill (E2E unlock). Prefill requires
            // all-BF16 QKV (no FP32-KV prefill kernel exists); the vectorized
            // kernel shares the decode causal convention.
            if (!kv_bf16) {
                throw std::runtime_error(
                    "flash_attn_gqa_kernel: native BF16 prefill needs all-BF16 QKV "
                    "(FP32-KV prefill has no kernel; decode accepts FP32 K/V).");
            }
            cuda::launch_flash_attention_gqa_prefill_bf16(
                reinterpret_cast<const __nv_bfloat16*>(q->data()),
                reinterpret_cast<const __nv_bfloat16*>(k->data()),
                reinterpret_cast<const __nv_bfloat16*>(v->data()),
                reinterpret_cast<__nv_bfloat16*>(attn_out->data()), seq_len_q, total_len, num_heads,
                num_kv_heads, head_dim, nullptr, causal, stream);
        } else if (kv_bf16) {
            cuda::launch_flash_attention_gqa_decode_bf16(
                reinterpret_cast<const __nv_bfloat16*>(q->data()),
                reinterpret_cast<const __nv_bfloat16*>(k->data()),
                reinterpret_cast<const __nv_bfloat16*>(v->data()),
                reinterpret_cast<__nv_bfloat16*>(attn_out->data()), total_len, num_heads,
                num_kv_heads, head_dim, nullptr, stream);
        } else {
            cuda::launch_flash_attention_gqa_decode_bf16q(
                reinterpret_cast<const __nv_bfloat16*>(q->data()),
                static_cast<const float*>(k->data()), static_cast<const float*>(v->data()),
                reinterpret_cast<__nv_bfloat16*>(attn_out->data()), total_len, num_heads,
                num_kv_heads, head_dim, nullptr, stream);
        }
#endif
        return attn_out;
    }

    // 6-A-7 native FP16 decode: Q/K/V all FP16, GQA, seq_len_q == 1.
    // Prefill (seq>1) FP16 lands in 7.2; mixed dtypes keep loud rejection.
    if (dev == DeviceType::CUDA && q->dtype() == DataType::FP16) {
        require_dtype_supported("flash_attn_gqa_kernel/q", OpType::FLASH_ATTN_GQA, q->dtype());
        require_dtype_supported("flash_attn_gqa_kernel/k", OpType::FLASH_ATTN_GQA, k->dtype());
        require_dtype_supported("flash_attn_gqa_kernel/v", OpType::FLASH_ATTN_GQA, v->dtype());
        if (k->dtype() != DataType::FP16 || v->dtype() != DataType::FP16) {
            throw std::runtime_error(
                "flash_attn_gqa_kernel: native FP16 attention needs all-FP16 QKV.");
        }
        if (num_kv_heads >= num_heads) {
            throw std::runtime_error(
                "flash_attn_gqa_kernel: FP16 non-GQA (MHA) has no native kernel yet (6-A-7: "
                "decode-first GQA only).");
        }
        if (head_dim != 16 && head_dim != 32 && head_dim != 64 && head_dim != 96 &&
            head_dim != 128) {
            throw std::runtime_error("flash_attn_gqa_kernel: FP16 attention unsupported head_dim=" +
                                     std::to_string(head_dim) + " (6-A-7: 16/32/64/96/128 only).");
        }
        const std::vector<int64_t> attn_shape_fp16 = {seq_len_q, num_heads * head_dim};
        auto attn_out =
            (prealloc_out && prealloc_out->device() == DeviceType::CUDA &&
             prealloc_out->dtype() == DataType::FP16 && prealloc_out->shape() == attn_shape_fp16)
                ? prealloc_out
                : std::make_shared<Tensor>(DataType::FP16, attn_shape_fp16, DeviceType::CUDA);
#ifdef USE_CUDA
        if (seq_len_q == 1) {
            cuda::launch_flash_attention_gqa_decode_fp16(
                reinterpret_cast<const __half*>(q->data()),
                reinterpret_cast<const __half*>(k->data()),
                reinterpret_cast<const __half*>(v->data()),
                reinterpret_cast<__half*>(attn_out->data()), total_len, num_heads, num_kv_heads,
                head_dim, nullptr, stream);
        } else {
            // 6-A-7.2: vectorized prefill (causal convention matches the FP32
            // vectorized kernel: q_pos = kv_len - q_len + qi).
            cuda::launch_flash_attention_gqa_prefill_fp16(
                reinterpret_cast<const __half*>(q->data()),
                reinterpret_cast<const __half*>(k->data()),
                reinterpret_cast<const __half*>(v->data()),
                reinterpret_cast<__half*>(attn_out->data()), seq_len_q, total_len, num_heads,
                num_kv_heads, head_dim, nullptr, causal, stream);
        }
#endif
        return attn_out;
    }

    if (dev == DeviceType::CUDA && num_kv_heads < num_heads) {
        // 6-B-1: the FP32 GQA branch below reads Q/K/V as float* -- BF16 has no
        // kernel, so reject loudly here (the FP16 branch above is guarded by
        // q->dtype() == FP16; BF16 QKV would otherwise fall through silently).
        require_no_bf16("flash_attn_gqa_kernel/q", OpType::FLASH_ATTN_GQA, q->dtype());
        require_no_bf16("flash_attn_gqa_kernel/k", OpType::FLASH_ATTN_GQA, k->dtype());
        require_no_bf16("flash_attn_gqa_kernel/v", OpType::FLASH_ATTN_GQA, v->dtype());
        const std::vector<int64_t> attn_shape_fp32 = {seq_len_q, num_heads * head_dim};
        auto attn_out =
            (prealloc_out && prealloc_out->device() == DeviceType::CUDA &&
             prealloc_out->dtype() == DataType::FP32 && prealloc_out->shape() == attn_shape_fp32)
                ? prealloc_out
                : std::make_shared<Tensor>(DataType::FP32, attn_shape_fp32, DeviceType::CUDA);
        if (seq_len_q == 1) {
#ifdef USE_CUDA
            cuda::launch_flash_attention_gqa_decode(
                static_cast<const float*>(q->data()), static_cast<const float*>(k->data()),
                static_cast<const float*>(v->data()), static_cast<float*>(attn_out->data()),
                total_len, num_heads, num_kv_heads, head_dim, nullptr);
#endif
        } else {
#ifdef USE_CUDA
            cuda::launch_flash_attention_gqa(
                static_cast<const float*>(q->data()), static_cast<const float*>(k->data()),
                static_cast<const float*>(v->data()), static_cast<float*>(attn_out->data()),
                seq_len_q, total_len, num_heads, num_kv_heads, head_dim, nullptr, true);
#endif
        }
        return attn_out;
    } else if (dev == DeviceType::CUDA) {
        // 6-B-1: non-GQA FP32 fallback -- BF16 has no kernel, reject loudly.
        require_no_bf16("flash_attn_gqa_kernel/q", OpType::FLASH_ATTN_GQA, q->dtype());
        require_no_bf16("flash_attn_gqa_kernel/k", OpType::FLASH_ATTN_GQA, k->dtype());
        require_no_bf16("flash_attn_gqa_kernel/v", OpType::FLASH_ATTN_GQA, v->dtype());
        return ops::scaled_dot_product_attention_2d(q, k, v, seq_len_q, total_len, num_heads,
                                                    head_dim, nullptr, causal);
    } else {
        // 6-B-1: CPU path reads float* below -- BF16 has no kernel, reject loudly.
        require_no_bf16("flash_attn_gqa_kernel/q", OpType::FLASH_ATTN_GQA, q->dtype());
        require_no_bf16("flash_attn_gqa_kernel/k", OpType::FLASH_ATTN_GQA, k->dtype());
        require_no_bf16("flash_attn_gqa_kernel/v", OpType::FLASH_ATTN_GQA, v->dtype());
        TensorPtr k_expanded, v_expanded;
        if (num_kv_heads < num_heads) {
            int kv_groups = num_heads / num_kv_heads;
            k_expanded = std::make_shared<Tensor>(
                DataType::FP32, std::vector<int64_t>{total_len, num_heads * head_dim}, dev);
            v_expanded = std::make_shared<Tensor>(
                DataType::FP32, std::vector<int64_t>{total_len, num_heads * head_dim}, dev);
            const float* k_data = static_cast<const float*>(k->data());
            float* k_out = static_cast<float*>(k_expanded->data());
            const float* v_data = static_cast<const float*>(v->data());
            float* v_out = static_cast<float*>(v_expanded->data());
            for (int s = 0; s < total_len; ++s) {
                for (int h = 0; h < num_heads; ++h) {
                    int kv_h = h / kv_groups;
                    for (int d = 0; d < head_dim; ++d) {
                        k_out[s * num_heads * head_dim + h * head_dim + d] =
                            k_data[s * num_kv_heads * head_dim + kv_h * head_dim + d];
                        v_out[s * num_heads * head_dim + h * head_dim + d] =
                            v_data[s * num_kv_heads * head_dim + kv_h * head_dim + d];
                    }
                }
            }
        } else {
            k_expanded = k;
            v_expanded = v;
        }
        return ops::scaled_dot_product_attention_2d(q, k_expanded, v_expanded, seq_len_q, total_len,
                                                    num_heads, head_dim, nullptr, causal);
    }
}

// ---- MUL_MAT_TRANSB (dst injection) ----
// Phase 11: the GEMM writes straight into the planner buffer. The legacy path
// allocated a fresh tensor for EVERY matmul node and then memcpy'd it into the
// planned slot: on a 28-layer 7B decoder that is ~196 alloc + 196 D2D copy +
// 196 free per generated token, none of which does useful work.
//
// Bias (inputs[2]) must be honored: llama_graph_builder pushes bq/bk/bv as a
// third input for qwen2-arch models, and the imperative path adds them. A dst
// kernel that ignored it would silently drop the Q/K/V bias and garble the
// output for exactly those architectures.
void matmul_transB_kernel_dst(const std::vector<TensorPtr>& inputs, TensorPtr dst, const int32_t*,
                              cudaStream_t stream) {
    if (inputs.size() < 2 || !inputs[0] || !inputs[1])
        throw std::runtime_error("matmul_transB_kernel_dst: needs a and b");
    auto a = inputs[0];
    auto b = inputs[1];
    if (a->ndim() != 2 || b->ndim() != 2) {
        auto shape_to_str = [](const TensorPtr& t) {
            std::string s = std::to_string(t->ndim()) + "D[";
            for (size_t i = 0; i < t->shape().size(); ++i) {
                s += std::to_string(t->shape()[i]) + (i + 1 < t->shape().size() ? "," : "");
            }
            return s + "]";
        };
        throw std::runtime_error("matmul_transB_kernel_dst expects 2D tensors (a=" +
                                 shape_to_str(a) + " b=" + shape_to_str(b) + ")");
    }

    const int M = static_cast<int>(a->shape()[0]);
    const int K = static_cast<int>(a->shape()[1]);
    const int N = static_cast<int>(b->shape()[0]);
    TensorPtr bias = (inputs.size() > 2) ? inputs[2] : nullptr;

    if (a->device() == DeviceType::CUDA) {
#ifdef USE_CUDA
        ops::cuda_matmul_transB(a, b, dst, M, K, N, stream);
        // Row-broadcast bias add (decode: M == 1 -> a single kernel launch).
        if (bias && bias->device() == DeviceType::CUDA && bias->dtype() == DataType::FP32 &&
            dst->dtype() == DataType::FP32 && bias->numel() == static_cast<int64_t>(N)) {
            float* o = static_cast<float*>(dst->data());
            const float* bdata = static_cast<const float*>(bias->data());
            for (int m = 0; m < M; ++m) {
                float* row = o + static_cast<size_t>(m) * N;
                cuda::launch_add_bias(row, bdata, row, N, stream);
            }
        }
#endif
        return;
    }

    // CPU: no in-place GEMM entry point yet — compute, then blit into dst.
    auto out = ops::matmul_transB(a, b, bias, stream);
    std::memcpy(dst->data(), out->data(), std::min(dst->nbytes(), out->nbytes()));
}

// ---- FLASH_ATTN_GQA (dst injection) ----
// Phase 11: same motivation as the matmul dst kernel (one allocation + one copy
// per layer per step), plus it lets the builder hand attention the WHOLE KV
// store (a pointer that never changes) and pass the visible length in
// op_params, instead of rebuilding a [filled, kv_dim] slice view every step.
//
// op_params layout is a strict superset of flash_attn_gqa_kernel's, so the
// legacy kernel stays valid with the same params (dst injection can be turned
// off with FORGE_NO_ATTN_DST=1 without changing any builder):
//   [0] num_heads  [1] num_kv_heads  [2] head_dim  [3] causal  [4] is_cuda
//   [5..6] kv_len (int64, <=0 -> derive from k->shape()[0])
//   [7..8] dev_dyn (const int64_t*, may be null): [1] holds the true kv_len;
//          when non-null the decode kernel loads kv_len from device memory so
//          CUDA Graph replay tracks per-step changes without new params.
void flash_attn_gqa_kernel_dst(const std::vector<TensorPtr>& inputs, TensorPtr dst,
                               const int32_t* params, cudaStream_t stream) {
    auto q = inputs[0];
    auto k = inputs[1];
    auto v = inputs[2];
    if (!params || !q || !k || !v || !dst)
        throw std::runtime_error("flash_attn_gqa_kernel_dst: missing params/inputs");

    const int num_heads = params[0];
    const int num_kv_heads = params[1];
    const int head_dim = params[2];
    const bool causal = params[3] != 0;
    const DeviceType dev = (params[4] == 1) ? DeviceType::CUDA : DeviceType::CPU;

    int64_t kv_len_param = 0;
    std::memcpy(&kv_len_param, params + 5, sizeof(int64_t));
    const int64_t* dev_dyn = nullptr;
    std::memcpy(&dev_dyn, params + 7, sizeof(void*));

    const int seq_len_q = static_cast<int>(q->shape()[0]);
    const int total_len =
        (kv_len_param > 0) ? static_cast<int>(kv_len_param) : static_cast<int>(k->shape()[0]);

    // Q4_0 KV decode (FP32 Q + Q4_0 store) — calls the exact kernel the
    // imperative contiguous path uses (AttentionExecutor CUDA_FUSED_Q4_0_DECODE),
    // so the graph stays bit-identical to it. kv_len tracks the device scalar
    // under capture; the store pointer is the graph input.
    bool q4_0_decode =
        (dev == DeviceType::CUDA) && q->dtype() == DataType::FP32 && k->dtype() == DataType::Q4_0 &&
        v->dtype() == DataType::Q4_0 && dst->dtype() == DataType::FP32 && num_kv_heads > 0 &&
        num_kv_heads < num_heads && seq_len_q == 1 &&
        (head_dim == 64 || head_dim == 96 || head_dim == 128 || head_dim == 256 || head_dim == 512);
    if (q4_0_decode) {
#ifdef USE_CUDA
        const int kv_dim = num_kv_heads * head_dim;
        const size_t q_row_size = static_cast<size_t>((kv_dim + 31) / 32) * 18;
        const int slot = (params[9] > 0) ? params[9] : 1;
        const int64_t* dev_kvlen = dev_dyn ? (dev_dyn + slot) : nullptr;
        cuda::launch_fused_flash_attention_gqa_decode_q4_0_dyn(
            static_cast<const float*>(q->data()), k->data(), v->data(),
            static_cast<float*>(dst->data()), total_len, num_heads, num_kv_heads, head_dim,
            q_row_size, nullptr, stream, dev_kvlen);
#endif
        return;
    }

    // FP16 KV decode (FP32 Q + FP16 store) — mirrors AttentionExecutor::CUDA_FUSED_F16_DECODE
    // so the graph path is bit-identical to the imperative path for the default (FP16) KV
    // cache. Contiguous non-ring store only; ring SWA layers keep the FP32-mirror lane below
    // (their RING_GATHER reads the mirror, and a FP16-capable ring gather is out of scope).
    bool f16_decode =
        (dev == DeviceType::CUDA) && q->dtype() == DataType::FP32 && k->dtype() == DataType::FP16 &&
        v->dtype() == DataType::FP16 && dst->dtype() == DataType::FP32 && num_kv_heads > 0 &&
        num_kv_heads < num_heads && seq_len_q == 1 &&
        (head_dim == 64 || head_dim == 96 || head_dim == 128 || head_dim == 256 || head_dim == 512);
    if (f16_decode) {
#ifdef USE_CUDA
        // Row stride in bytes for the contiguous FP16 store (F16 has no block padding).
        const size_t q_row_size = (size_t)num_kv_heads * head_dim * sizeof(uint16_t);
        const int slot = (params[9] > 0) ? params[9] : 1;
        const int64_t* dev_kvlen = dev_dyn ? (dev_dyn + slot) : nullptr;
        cuda::launch_fused_flash_attention_gqa_decode_f16_dyn(
            static_cast<const float*>(q->data()), k->data(), v->data(),
            static_cast<float*>(dst->data()), total_len, num_heads, num_kv_heads, head_dim,
            q_row_size, nullptr, stream, dev_kvlen);
#endif
        return;
    }

    // Fast lanes: FP32 GQA on CUDA (decode + prefill). Everything else falls
    // back to the legacy kernel and blits the result into dst, which is exactly
    // what the non-dst path would have done anyway.
    bool fast = (dev == DeviceType::CUDA) && q->dtype() == DataType::FP32 &&
                k->dtype() == DataType::FP32 && v->dtype() == DataType::FP32 && num_kv_heads > 0 &&
                num_kv_heads < num_heads && dst->dtype() == DataType::FP32 &&
                dst->numel() == static_cast<int64_t>(seq_len_q) * num_heads * head_dim &&
                (head_dim == 16 || head_dim == 32 || head_dim == 64 || head_dim == 96 ||
                 head_dim == 128 || head_dim == 256 || head_dim == 512);

    if (fast) {
#ifdef USE_CUDA
        float* o = static_cast<float*>(dst->data());
        if (seq_len_q == 1) {
            // dev_dyn 槽选择: params[9] 给出 kv_len 的槽号（默认 1 = 未夹紧的
            // end_pos）。SWA ring 层用槽 2（按窗口夹紧的可见长度）—— 用 [1] 会
            // 在上下文超过窗口后读越界行。
            const int slot = (params[9] > 0) ? params[9] : 1;
            const int64_t* dev_kvlen = dev_dyn ? (dev_dyn + slot) : nullptr;
            cuda::launch_flash_attention_gqa_decode(
                static_cast<const float*>(q->data()), static_cast<const float*>(k->data()),
                static_cast<const float*>(v->data()), o, total_len, num_heads, num_kv_heads,
                head_dim, nullptr, stream, dev_kvlen);
        } else {
            cuda::launch_flash_attention_gqa(
                static_cast<const float*>(q->data()), static_cast<const float*>(k->data()),
                static_cast<const float*>(v->data()), o, seq_len_q, total_len, num_heads,
                num_kv_heads, head_dim, nullptr, causal, stream);
        }
#endif
        return;
    }

    // Write straight into dst when the kernel can target it (shape/dtype/device
    // checked inside): skips the throwaway allocation + D2D copy this closure
    // used to do per attention node (40 layers x 2 ops per decode step).
    auto out = flash_attn_gqa_kernel(inputs, params, stream, dst);
    if (!out)
        return;
    if (out->data() == dst->data())
        return;
    const size_t n = std::min(dst->nbytes(), out->nbytes());
    if (n == 0)
        return;
    if (out->device() == DeviceType::CUDA) {
#ifdef USE_CUDA
        cudaMemcpyAsync(dst->data(), out->data(), n, cudaMemcpyDeviceToDevice, stream);
#endif
    } else {
        std::memcpy(dst->data(), out->data(), n);
    }
}

// ---- SHARED_X_QUANT (dst injection, effect-only node) ----
// Phase 11-B4: quantizes the shared normed hidden into the GEMV SharedXSlot so
// the following q/k/v GEMVs consume the q8 copy via gemv_take_x_q8(). dst is
// intentionally unused -- the effect lives in the slot registry (device buffer
// + host bookkeeping). A typed primitive (compute_fn == nullptr) instead of a
// closure so is_compatible() keeps decode graphs capture-eligible. K is read
// from the input shape ([1, K] decode), uses=3 matches q/k/v consumers.
void shared_x_quant_kernel_dst(const std::vector<TensorPtr>& inputs, TensorPtr dst,
                               const int32_t* params, cudaStream_t stream) {
    (void)dst;
    if (inputs.empty() || !inputs[0])
        return;
#ifdef USE_CUDA
    auto x = inputs[0];
    if (x->device() != DeviceType::CUDA || x->dtype() != DataType::FP32 || x->shape().size() < 2)
        return;
    const int K = static_cast<int>(x->shape()[1]);
    // uses 由节点 op_params[0] 给出（qwen35 GDN 的 qkvz 是 4 个消费者）; 缺省 3
    // （q/k/v）。必须与紧随其后的消费 GEMV 数一致, 否则槽残留可能污染后续
    // 复用同地址缓冲的 matmul。
    const int uses = (params && params[0] > 0) ? params[0] : 3;
    cuda::gemv_prepare_shared_x(static_cast<const float*>(x->data()), K, /*M=*/1, uses, stream);
#endif
}

// ---- RING_GATHER (dst injection, store -> logical-order view) ----
// Reorders a ring-buffer KV store into logical order [window, kv_dim] so the
// following linear attention reads KV in oldest->newest order. src is the full
// [window, kv_dim] store (FP32; for F16 the dequant mirror), dst is a planned
// [window, kv_dim] buffer. op_params layout:
//   [0] kv_dim  [1] window  [2..3] start_pos (host fallback)  [4..5] dev_pos ptr
//   [6] linear window mode (1 = non-ring linear store, take the LAST window rows)
//   [7] src_rows (linear mode: rows in the source mirror)
//
// Linear mode is used by Gemma4 with a quantized (F16) KV cache: ring buffers
// are disabled there because a wrap would overwrite rows still owned by
// dequantize_layer's incremental cursor, so the SWA window is enforced at read
// time instead. Reusing this op keeps the capture whitelist/planner unchanged.
void ring_gather_kernel_dst(const std::vector<TensorPtr>& inputs, TensorPtr dst,
                            const int32_t* params, cudaStream_t stream) {
    if (!params || inputs.empty() || !inputs[0] || !dst)
        throw std::runtime_error("ring_gather_kernel_dst: missing inputs/dst");
    const int kv_dim = params[0];
    const int window = params[1];
    int64_t host_row = 0;
    std::memcpy(&host_row, params + 2, sizeof(int64_t));
    const int64_t* dev_pos = nullptr;
    std::memcpy(&dev_pos, params + 4, sizeof(void*));
    const float* src = static_cast<const float*>(inputs[0]->data());
    float* d = static_cast<float*>(dst->data());
#ifdef USE_CUDA
    if (params[6] == 1 && params[7] > 0)
        cuda::launch_window_gather(src, d, kv_dim, window, params[7], dev_pos, host_row, stream);
    else
        cuda::launch_ring_gather(src, d, kv_dim, window, dev_pos, host_row, stream);
#endif
}

// ---- CPY_K / CPY_V (dst injection, effect-only node) ----
// Graph-capture KV write: replaces the closure pair
// (kv_cache.update + dequantize_layer + get_key/get_value) with typed nodes so
// decode graphs stay capture-eligible. The kernel writes the K and V rows
// straight into their stores; the write row comes from the device-side dynamic
// param buffer so CUDA Graph replay tracks the position without new params.
//
// op_params layout (64-bit values packed into int32 pairs):
//   [0..1]  k_store (void*)          [2..3]  v_store (void*)
//   [4..5]  k_mirror (void*, 0=none) [6..7]  v_mirror (void*, 0=none)
//   [8..9]  dev_dyn (const int64_t*, [0] = write row; 0 = host-param path)
//   [10]    kv_dim   [11] max_rows   [12] dtype_code (static_cast<int>(KVCacheDType))
//   [13..14] write row (int64, host-param fallback; patched per step)
void cpy_k_kernel_dst(const std::vector<TensorPtr>& inputs, TensorPtr dst, const int32_t* params,
                      cudaStream_t stream) {
    (void)dst;  // effect-only: writes go straight into the KV stores
    if (!params || inputs.size() < 2 || !inputs[0] || !inputs[1])
        throw std::runtime_error("cpy_k_kernel_dst: needs k_row and v_row inputs");

    void* k_store = nullptr;
    void* v_store = nullptr;
    void* k_mirror = nullptr;
    void* v_mirror = nullptr;
    const int64_t* dev_dyn = nullptr;
    std::memcpy(&k_store, params + 0, sizeof(void*));
    std::memcpy(&v_store, params + 2, sizeof(void*));
    std::memcpy(&k_mirror, params + 4, sizeof(void*));
    std::memcpy(&v_mirror, params + 6, sizeof(void*));
    std::memcpy(&dev_dyn, params + 8, sizeof(void*));
    const int kv_dim = params[10];
    const int max_rows = params[11];
    const int dtype_code = params[12];
    int64_t host_row = 0;
    std::memcpy(&host_row, params + 13, sizeof(int64_t));
    if (!k_store || !v_store || kv_dim <= 0 || max_rows <= 0)
        throw std::runtime_error("cpy_k_kernel_dst: missing store params");

    if (inputs[0]->device() == DeviceType::CUDA) {
#ifdef USE_CUDA
        cuda::launch_kv_rows_write(static_cast<const float*>(inputs[0]->data()),
                                   static_cast<const float*>(inputs[1]->data()), k_store, v_store,
                                   k_mirror, v_mirror, dev_dyn, host_row, kv_dim, max_rows,
                                   dtype_code, stream);
#else
        (void)dtype_code;
#endif
    } else {
        // CPU stores: plain row copy (not used by capture; keeps fallback graphs
        // with CPU KV caches correct).
        const float* k_row = static_cast<const float*>(inputs[0]->data());
        const float* v_row = static_cast<const float*>(inputs[1]->data());
        if (dtype_code == 0) {
            float* kd = static_cast<float*>(k_store);
            float* vd = static_cast<float*>(v_store);
            const int64_t row = dev_dyn ? *dev_dyn : host_row;
            if (row < 0 || row >= max_rows)
                return;
            std::memcpy(kd + static_cast<size_t>(row) * kv_dim, k_row, sizeof(float) * kv_dim);
            std::memcpy(vd + static_cast<size_t>(row) * kv_dim, v_row, sizeof(float) * kv_dim);
        } else {
            throw std::runtime_error("cpy_k_kernel_dst: quantized KV stores are CUDA-only");
        }
    }
}

// ---- FFN_UP_FUSED (dst injection) ----
// Typed replacement for the ffn_up_fused closure: out = silu(x@w1^T) * (x@w3^T),
// shape [M, inter]. Same cuda_ffn_up_fused the closure called, so results are
// bit-identical; only the output buffer is pre-planned (dst) instead of
// allocated per step.
void ffn_up_fused_kernel_dst(const std::vector<TensorPtr>& inputs, TensorPtr dst, const int32_t*,
                             cudaStream_t stream) {
    if (inputs.size() < 3 || !inputs[0] || !inputs[1] || !inputs[2] || !dst)
        throw std::runtime_error("ffn_up_fused_kernel_dst: needs x, w1, w3");
    auto x = inputs[0];
    auto w1 = inputs[1];
    auto w3 = inputs[2];
    const int M = static_cast<int>(x->shape()[0]);
    const int K = static_cast<int>(x->shape()[1]);
    const int inter = static_cast<int>(w1->shape()[0]);

    if (x->device() == DeviceType::CUDA) {
#ifdef USE_CUDA
        if (M == 1) {
            // Decode: fused single-token GEMV writes dst in place.
            ops::cuda_ffn_up_fused(x, w1, w3, dst, M, K, inter, stream);
        } else {
            // M > 1: cuda_ffn_up_fused's separate path ALLOCATES AND RETURNS a
            // fresh tensor without touching `dst` -- the fused kernel must blit
            // the result in (compute + D2D copy, same pattern as the legacy dst
            // matmuls). Skipping the copy left the prefill FFN output
            // unwritten (garbage) -- first generated token was already wrong.
            auto out = ops::ffn_up_fused(x, w1, w3, inter);
            cudaMemcpyAsync(dst->data(), out->data(), std::min(dst->nbytes(), out->nbytes()),
                            cudaMemcpyDeviceToDevice, stream);
        }
#endif
    } else {
        auto out = ops::ffn_up_fused(x, w1, w3, inter);
        std::memcpy(dst->data(), out->data(), std::min(dst->nbytes(), out->nbytes()));
    }
}

// ---- FFN_DOWN_FUSED (dst injection) ----
// inputs: {mid, w2, residual} -> dst = residual + dequant(w2) @ mid^T.
// Dispatches on w2 dtype exactly like the closure did (same launch_ffn_down_fused_*
// entry points, bit-identical), but writes into the planned dst buffer.
void ffn_down_fused_kernel_dst(const std::vector<TensorPtr>& inputs, TensorPtr dst,
                               const int32_t* params, cudaStream_t stream) {
    if (inputs.size() < 3 || !inputs[0] || !inputs[1] || !inputs[2] || !dst)
        throw std::runtime_error("ffn_down_fused_kernel_dst: needs mid, w2, residual");
    auto mid = inputs[0];
    auto w2 = inputs[1];
    auto residual = inputs[2];
    // Optional 4th input = post-FFN norm weight (sandwich-norm architectures).
    const float* gamma_p =
        (inputs.size() >= 4 && inputs[3]) ? static_cast<const float*>(inputs[3]->data()) : nullptr;
    const int K = static_cast<int>(w2->shape()[1]);
    const int N = static_cast<int>(w2->shape()[0]);

    if (mid->device() == DeviceType::CUDA) {
#ifdef USE_CUDA
        const float* mid_p = static_cast<const float*>(mid->data());
        const float* res_p = static_cast<const float*>(residual->data());
        float* out_p = static_cast<float*>(dst->data());
        switch (w2->dtype()) {
        case DataType::Q4_0:
            cuda::launch_ffn_down_fused_q4_0_q8_1(mid_p, w2->data(), res_p, out_p, K, N, stream);
            break;
        case DataType::Q4_1:
            cuda::launch_ffn_down_fused_q4_1_q8_1(mid_p, w2->data(), res_p, out_p, K, N, stream);
            break;
        case DataType::Q4_K:
            cuda::launch_ffn_down_fused_q4_k_q8_1(mid_p, w2->data(), res_p, out_p, K, N, stream);
            break;
        case DataType::Q5_K:
            cuda::launch_ffn_down_fused_q5_k(mid_p, w2->data(), res_p, out_p, K, N, stream);
            break;
        case DataType::Q6_K:
            if (gamma_p) {
                // Sandwich-norm: rms_norm(ffn_out, gamma, eps) before residual add.
                float eps = (params) ? reinterpret_cast<const float*>(params)[0] : 1e-5f;
                cuda::launch_ffn_down_fused_q6_k_postnorm(mid_p, w2->data(), res_p, gamma_p, eps,
                                                          out_p, K, N, stream);
            } else {
                cuda::launch_ffn_down_fused_q6_k(mid_p, w2->data(), res_p, out_p, K, N, stream);
            }
            break;
        case DataType::Q8_0:
            cuda::launch_ffn_down_fused_q8_0(mid_p, w2->data(), res_p, out_p, K, N, stream);
            break;
        case DataType::PTQ1_0:
            cuda::launch_ffn_down_fused_ptq1_0(mid_p, w2->data(), res_p, out_p, K, N, stream);
            break;
        default:
            throw std::runtime_error("ffn_down_fused_kernel_dst: unsupported w2 dtype '" +
                                     dtype_name(w2->dtype()) + "'");
        }
#endif
    } else {
        // CPU graphs never emit FFN_DOWN_FUSED (closure kept); this branch only
        // keeps the kernel total so the registry can hold a CPU entry safely.
        auto out = ops::add(residual, ops::matmul_transB(mid, w2));
        std::memcpy(dst->data(), out->data(), std::min(dst->nbytes(), out->nbytes()));
    }
}

// ---- OUTPUT_PROJ (dst injection) ----
// Typed replacement for the output_proj closure. Q4_0 + M==1 keeps the exact
// launcher the closure used (launch_output_proj_q4_0_q8_1, bit-identical);
// everything else runs through the same CUDA matmul_transB dst path the
// MUL_MAT_TRANSB nodes use. CPU falls back to ops::matmul_transB + blit.
void output_proj_kernel_dst(const std::vector<TensorPtr>& inputs, TensorPtr dst, const int32_t*,
                            cudaStream_t stream) {
    if (inputs.size() < 2 || !inputs[0] || !inputs[1] || !dst)
        throw std::runtime_error("output_proj_kernel_dst: needs x and out_weight");
    auto x = inputs[0];
    auto w = inputs[1];
    const int M = static_cast<int>(x->shape()[0]);
    const int K = static_cast<int>(w->shape()[1]);
    const int N = static_cast<int>(w->shape()[0]);

    if (x->device() == DeviceType::CUDA) {
#ifdef USE_CUDA
        if (M == 1 && w->dtype() == DataType::Q4_0 && w->device() == DeviceType::CUDA) {
            cuda::launch_output_proj_q4_0_q8_1(static_cast<const float*>(x->data()), w->data(),
                                               static_cast<float*>(dst->data()), K, N, stream);
        } else if (M == 1 && w->dtype() == DataType::Q6_K && w->device() == DeviceType::CUDA) {
            cuda::launch_output_proj_q6_k_q8_1(static_cast<const float*>(x->data()), w->data(),
                                               static_cast<float*>(dst->data()), K, N, stream);
        } else {
            ops::cuda_matmul_transB(x, w, dst, M, K, N, stream);
        }
#endif
    } else {
        auto out = ops::matmul_transB(x, w);
        std::memcpy(dst->data(), out->data(), std::min(dst->nbytes(), out->nbytes()));
    }
}

// ---- Qwen3.5 full-attention primitives (typed, dst-injectable) ----
// Typed alternatives to the monolithic full_attn closure so decode graphs stay
// capture-eligible. All FP32 (qwen3.5 activations are FP32); loud reject
// otherwise so a dtype surprise never silently corrupts.
//
// SPLIT_Q / SPLIT_Q_GATE: qwen3.5 projects Q and its gate together
// (attn_q: [2*q_dim, hidden], per head [Q | gate]). q_full [M, 2*q_dim] ->
// q [M, q_dim] (part 0) / gate [M, q_dim] (part 1), a strided per-head gather.
// params: [0] num_heads  [1] head_dim
static void split_q_half_compute(const TensorPtr& x, TensorPtr dst, int num_heads, int head_dim,
                                 int part) {
    const int M = static_cast<int>(x->shape()[0]);
    const float* src = static_cast<const float*>(x->data());
    float* out = static_cast<float*>(dst->data());
    const int q_dim = num_heads * head_dim;
    for (int s = 0; s < M; ++s) {
        for (int h = 0; h < num_heads; ++h) {
            const float* hsrc =
                src + (static_cast<size_t>(s) * num_heads + h) * head_dim * 2 + part * head_dim;
            std::memcpy(out + (static_cast<size_t>(s) * num_heads + h) * head_dim, hsrc,
                        sizeof(float) * head_dim);
        }
    }
    (void)q_dim;
}

void split_q_kernel_dst(const std::vector<TensorPtr>& inputs, TensorPtr dst, const int32_t* params,
                        cudaStream_t stream) {
    if (!params || inputs.empty() || !inputs[0] || !dst)
        throw std::runtime_error("split_q_kernel_dst: missing inputs/params");
    if (inputs[0]->dtype() != DataType::FP32 || dst->dtype() != DataType::FP32)
        throw std::runtime_error("split_q_kernel_dst: FP32 only");
    const int num_heads = params[0];
    const int head_dim = params[1];
    if (inputs[0]->device() == DeviceType::CUDA) {
#ifdef USE_CUDA
        cuda::launch_split_q_half(static_cast<const float*>(inputs[0]->data()),
                                  static_cast<float*>(dst->data()),
                                  static_cast<int>(inputs[0]->shape()[0]), num_heads, head_dim,
                                  /*part=*/0, stream);
#endif
    } else {
        split_q_half_compute(inputs[0], dst, num_heads, head_dim, /*part=*/0);
    }
}

void split_q_gate_kernel_dst(const std::vector<TensorPtr>& inputs, TensorPtr dst,
                             const int32_t* params, cudaStream_t stream) {
    if (!params || inputs.empty() || !inputs[0] || !dst)
        throw std::runtime_error("split_q_gate_kernel_dst: missing inputs/params");
    if (inputs[0]->dtype() != DataType::FP32 || dst->dtype() != DataType::FP32)
        throw std::runtime_error("split_q_gate_kernel_dst: FP32 only");
    const int num_heads = params[0];
    const int head_dim = params[1];
    if (inputs[0]->device() == DeviceType::CUDA) {
#ifdef USE_CUDA
        cuda::launch_split_q_half(static_cast<const float*>(inputs[0]->data()),
                                  static_cast<float*>(dst->data()),
                                  static_cast<int>(inputs[0]->shape()[0]), num_heads, head_dim,
                                  /*part=*/1, stream);
#endif
    } else {
        split_q_half_compute(inputs[0], dst, num_heads, head_dim, /*part=*/1);
    }
}

// QK_NORM: per-head RMS norm. The input is [M, heads*head_dim] (Q or K
// projection output); each (row, head) slice of head_dim values is normalized
// with the shared per-head weight and eps. shape preserved.
// params: [0] num_heads  [1] head_dim  [2..3] eps (float)
// A single input means the weightless variant (Muse-Spark applies it to the
// attention output), using the same unweighted launcher as the imperative path.
void qk_norm_kernel_dst(const std::vector<TensorPtr>& inputs, TensorPtr dst, const int32_t* params,
                        cudaStream_t stream) {
    if (!params || inputs.empty() || !inputs[0] || !dst)
        throw std::runtime_error("qk_norm_kernel_dst: needs x");
    TensorPtr weight = inputs.size() >= 2 ? inputs[1] : nullptr;
    if (inputs[0]->dtype() != DataType::FP32 || dst->dtype() != DataType::FP32 ||
        (weight && weight->dtype() != DataType::FP32))
        throw std::runtime_error("qk_norm_kernel_dst: FP32 only");
    const int num_heads = params[0];
    const int head_dim = params[1];
    float eps = 1e-6f;
    std::memcpy(&eps, params + 2, sizeof(float));
    const int rows = static_cast<int>(inputs[0]->shape()[0]) * num_heads;
    if (inputs[0]->device() == DeviceType::CUDA) {
#ifdef USE_CUDA
        if (weight) {
            cuda::launch_rms_norm(static_cast<const float*>(inputs[0]->data()),
                                  static_cast<const float*>(weight->data()),
                                  static_cast<float*>(dst->data()), rows, head_dim, eps, stream);
        } else {
            cuda::launch_rms_norm_unweighted(static_cast<const float*>(inputs[0]->data()),
                                             static_cast<float*>(dst->data()), rows, head_dim, eps,
                                             stream);
        }
#endif
    } else {
        const float* x = static_cast<const float*>(inputs[0]->data());
        const float* w = weight ? static_cast<const float*>(weight->data()) : nullptr;
        float* o = static_cast<float*>(dst->data());
        for (int r = 0; r < rows; ++r) {
            const float* xr = x + static_cast<size_t>(r) * head_dim;
            float* orow = o + static_cast<size_t>(r) * head_dim;
            float ss = 0.0f;
            for (int c = 0; c < head_dim; ++c)
                ss += xr[c] * xr[c];
            const float inv = 1.0f / std::sqrt(ss / head_dim + eps);
            if (w) {
                for (int c = 0; c < head_dim; ++c)
                    orow[c] = xr[c] * inv * w[c];
            } else {
                for (int c = 0; c < head_dim; ++c)
                    orow[c] = xr[c] * inv;
            }
        }
    }
}

// SIGMOID_MUL: gated attention tail. out = x * sigmoid(gate), shape of x.
// inputs {gate, x} -- x is the attention output, gate the split Q gate.
void sigmoid_mul_kernel_dst(const std::vector<TensorPtr>& inputs, TensorPtr dst,
                            const int32_t* params, cudaStream_t stream) {
    (void)params;
    if (inputs.size() < 2 || !inputs[0] || !inputs[1] || !dst)
        throw std::runtime_error("sigmoid_mul_kernel_dst: needs gate and x");
    if (inputs[0]->dtype() != DataType::FP32 || inputs[1]->dtype() != DataType::FP32 ||
        dst->dtype() != DataType::FP32)
        throw std::runtime_error("sigmoid_mul_kernel_dst: FP32 only");
    const size_t n = dst->numel();
    if (inputs[0]->device() == DeviceType::CUDA) {
#ifdef USE_CUDA
        cuda::launch_sigmoid_mul(static_cast<const float*>(inputs[0]->data()),
                                 static_cast<const float*>(inputs[1]->data()),
                                 static_cast<float*>(dst->data()), static_cast<int>(n), stream);
#endif
    } else {
        const float* g = static_cast<const float*>(inputs[0]->data());
        const float* x = static_cast<const float*>(inputs[1]->data());
        float* o = static_cast<float*>(dst->data());
        for (size_t i = 0; i < n; ++i)
            o[i] = x[i] / (1.0f + std::exp(-g[i]));
    }
}

// Legacy (non-dst) registrations for the same ops: allocate + compute, so the
// FORGE_NO_DST / legacy paths keep working (a dst-only registration would
// throw "no kernel" there).
TensorPtr split_q_kernel(const std::vector<TensorPtr>& in, const int32_t* p, cudaStream_t s) {
    auto out = std::make_shared<Tensor>(
        DataType::FP32, std::vector<int64_t>{in[0]->shape()[0], in[0]->shape()[1] / 2},
        in[0]->device());
    split_q_kernel_dst(in, out, p, s);
    return out;
}

TensorPtr split_q_gate_kernel(const std::vector<TensorPtr>& in, const int32_t* p, cudaStream_t s) {
    auto out = std::make_shared<Tensor>(
        DataType::FP32, std::vector<int64_t>{in[0]->shape()[0], in[0]->shape()[1] / 2},
        in[0]->device());
    split_q_gate_kernel_dst(in, out, p, s);
    return out;
}

TensorPtr qk_norm_kernel(const std::vector<TensorPtr>& in, const int32_t* p, cudaStream_t s) {
    auto out = std::make_shared<Tensor>(DataType::FP32, in[0]->shape(), in[0]->device());
    qk_norm_kernel_dst(in, out, p, s);
    return out;
}

TensorPtr sigmoid_mul_kernel(const std::vector<TensorPtr>& in, const int32_t* p, cudaStream_t s) {
    auto out = std::make_shared<Tensor>(DataType::FP32, in[1]->shape(), in[1]->device());
    sigmoid_mul_kernel_dst(in, out, p, s);
    return out;
}

// ---- SIGMOID_MUL_HEAD (dst + legacy) ----
// LFM3 per-head gated attention: inputs {gate [M, n_head], x [M, n_head*head_dim]}
// -> x[s,h*head_dim+d] *= sigmoid(gate[s,h]). Output follows x (input #1).
void sigmoid_mul_head_kernel_dst(const std::vector<TensorPtr>& inputs, TensorPtr dst,
                                 const int32_t* params, cudaStream_t stream) {
    (void)params;
    if (inputs.size() < 2 || !inputs[0] || !inputs[1] || !dst)
        throw std::runtime_error("sigmoid_mul_head_kernel_dst: needs gate and x");
    if (inputs[0]->dtype() != DataType::FP32 || inputs[1]->dtype() != DataType::FP32 ||
        dst->dtype() != DataType::FP32)
        throw std::runtime_error("sigmoid_mul_head_kernel_dst: FP32 only");
    auto gate = inputs[0];
    auto x = inputs[1];
    const int num_heads = static_cast<int>(gate->shape()[1]);
    const int head_dim = static_cast<int>(x->shape()[1] / num_heads);
    const int seq_len = static_cast<int>(x->shape()[0]);
    if (x->device() == DeviceType::CUDA) {
#ifdef USE_CUDA
        cuda::launch_sigmoid_mul_head(
            static_cast<const float*>(gate->data()), static_cast<const float*>(x->data()),
            static_cast<float*>(dst->data()), seq_len, num_heads, head_dim, stream);
#endif
    } else {
        const float* g = static_cast<const float*>(gate->data());
        const float* xd = static_cast<const float*>(x->data());
        float* od = static_cast<float*>(dst->data());
        const int stride = num_heads * head_dim;
        for (int s = 0; s < seq_len; ++s) {
            for (int h = 0; h < num_heads; ++h) {
                float gg = 1.0f / (1.0f + std::exp(-g[s * num_heads + h]));
                for (int d = 0; d < head_dim; ++d)
                    od[s * stride + h * head_dim + d] = xd[s * stride + h * head_dim + d] * gg;
            }
        }
    }
}

TensorPtr sigmoid_mul_head_kernel(const std::vector<TensorPtr>& in, const int32_t* p,
                                  cudaStream_t s) {
    auto out = std::make_shared<Tensor>(DataType::FP32, in[1]->shape(), in[1]->device());
    sigmoid_mul_head_kernel_dst(in, out, p, s);
    return out;
}

// ---- ROPE_PARTIAL (dst + legacy) ----
// Spark-X2.5 split-half partial RoPE, single-sided (q OR k). params layout:
//   [0] num_heads  [1] head_dim  [2] seq_len  [3] (unused)
//   [4..5] start_pos (int64, host-fallback, patched each step via
//          record_start_pos_slot when no device dynamic-param buffer)
//   [6] theta (float)  [7] n_rot  [8] use_dev_pos (flag)  [9] is_cuda
//   [10..11] dev_dyn pointer (const int64_t*); when [8]!=0 and pointer valid,
//            start_pos = dev_dyn[0] (capture-safe: replays read the per-step
//            position written by GraphRuntime's leading H2D memcpy node).
void rope_partial_kernel_dst(const std::vector<TensorPtr>& inputs, TensorPtr dst,
                             const int32_t* params, cudaStream_t stream) {
    if (inputs.size() < 1 || !inputs[0] || !dst)
        throw std::runtime_error("rope_partial_kernel_dst: needs x input and dst");
    if (inputs[0]->dtype() != DataType::FP32 || dst->dtype() != DataType::FP32)
        throw std::runtime_error("rope_partial_kernel_dst: FP32 only");
    auto x = inputs[0];
    const int num_heads = params[0];
    const int head_dim = params[1];
    const int seq_len = params[2];
    float theta;
    std::memcpy(&theta, params + 6, sizeof(float));
    const int n_rot = params[7];
    int64_t pos;
    std::memcpy(&pos, params + 4, sizeof(int64_t));
    // Capture-safe position: when the builder packed a device dynamic-param
    // buffer ([8] flag + [10..11] pointer), the true per-step start_pos lives in
    // dev_dyn_[0] and is read by the GPU kernel — the baked params[4..5] would
    // otherwise freeze the build-time position (token-1 correct, token-2+ drift).
    const int64_t* dev_dyn = nullptr;
    if (params[8])
        std::memcpy(&dev_dyn, params + 10, sizeof(void*));
    const int64_t* pos_dev = (dev_dyn != nullptr) ? dev_dyn : nullptr;
    if (x->device() == DeviceType::CUDA) {
#ifdef USE_CUDA
        cuda::launch_rope_partial_one(static_cast<const float*>(x->data()),
                                      static_cast<float*>(dst->data()), num_heads, head_dim, n_rot,
                                      seq_len, pos, theta, stream, pos_dev);
#else
        throw std::runtime_error("rope_partial_kernel_dst: CUDA build required");
#endif
    } else {
        const float* xin = static_cast<const float*>(x->data());
        float* dout = static_cast<float*>(dst->data());
        const int half_rot = n_rot / 2;
        const int stride = num_heads * head_dim;
        for (int s = 0; s < seq_len; ++s) {
            const int64_t p = pos + s;
            for (int h = 0; h < num_heads; ++h) {
                const float* hi = xin + (size_t)s * stride + (size_t)h * head_dim;
                float* ho = dout + (size_t)s * stride + (size_t)h * head_dim;
                for (int d = 0; d < head_dim; ++d) {
                    if (d >= n_rot) {
                        ho[d] = hi[d];
                    } else if (d < half_rot) {
                        float freq = 1.0f / std::pow(theta, 2.0f * d / static_cast<float>(n_rot));
                        float angle = static_cast<float>(p) * freq;
                        float c = std::cos(angle), sn = std::sin(angle);
                        float x0 = hi[d], x1 = hi[d + half_rot];
                        ho[d] = x0 * c - x1 * sn;
                        ho[d + half_rot] = x0 * sn + x1 * c;
                    }
                }
            }
        }
    }
}

TensorPtr rope_partial_kernel_legacy(const std::vector<TensorPtr>& in, const int32_t* p,
                                     cudaStream_t s) {
    auto out = std::make_shared<Tensor>(DataType::FP32, in[0]->shape(), in[0]->device());
    rope_partial_kernel_dst(in, out, p, s);
    return out;
}

// ---- Qwen3.5 linear-attention (Gated Delta Net) primitives (dst) ----
// Typed alternative to the monolithic linear_attn closure (CUDA only; the CPU
// graph path keeps the closure). Persistent conv/ssm state pointers are baked
// into params — they are stable per (seq_id, layer); GraphRuntime invalidates
// the graph when the request's seq_id changes. dt_bias/ssm_a/conv_weight/
// norm_w arrive as graph inputs (builder ensures CUDA FP32 residency), so no
// weight pointers are baked.
//
// SSM_PREPROCESS: inputs{alpha, beta, dt_bias, ssm_a} -> gate|beta [M, nvh].
// params: [0] part (0=gate softplus, 1=beta sigmoid)  [1] num_v_heads
void ssm_preprocess_kernel_dst(const std::vector<TensorPtr>& inputs, TensorPtr dst,
                               const int32_t* params, cudaStream_t stream) {
    if (!params || inputs.size() < 4 || !dst)
        throw std::runtime_error("ssm_preprocess_kernel_dst: needs alpha/beta/dt_bias/ssm_a");
    for (auto& t : inputs)
        if (!t || t->dtype() != DataType::FP32)
            throw std::runtime_error("ssm_preprocess_kernel_dst: FP32 only");
    const int part = params[0];
    const int num_v_heads = params[1];
#ifdef USE_CUDA
    cuda::launch_ssm_preprocess_part(
        static_cast<const float*>(inputs[0]->data()), static_cast<const float*>(inputs[1]->data()),
        static_cast<const float*>(inputs[2]->data()), static_cast<const float*>(inputs[3]->data()),
        static_cast<float*>(dst->data()), static_cast<int>(dst->shape()[0]), num_v_heads, part,
        stream);
#else
    throw std::runtime_error(
        "ssm_preprocess_kernel_dst: CUDA kernel unavailable in CPU-only build");
#endif
}

// SSM_CONV1D: inputs{x [M, conv_channels], conv_weight} -> y [M, conv_channels];
// causal conv with persistent conv_state (baked, updated in place).
// params: [0..1] conv_state ptr  [2] conv_channels  [3] d_conv
void ssm_conv1d_kernel_dst(const std::vector<TensorPtr>& inputs, TensorPtr dst,
                           const int32_t* params, cudaStream_t stream) {
    if (!params || inputs.size() < 2 || !dst)
        throw std::runtime_error("ssm_conv1d_kernel_dst: needs x and conv weight");
    for (auto& t : inputs)
        if (!t || t->dtype() != DataType::FP32)
            throw std::runtime_error("ssm_conv1d_kernel_dst: FP32 only");
    void* conv_state = nullptr;
    std::memcpy(&conv_state, params + 0, sizeof(void*));
    if (!conv_state)
        throw std::runtime_error("ssm_conv1d_kernel_dst: null conv_state");
    const int conv_channels = params[2];
    const int d_conv = params[3];
#ifdef USE_CUDA
    cuda::launch_ssm_conv1d(static_cast<const float*>(inputs[0]->data()),
                            static_cast<const float*>(inputs[1]->data()),
                            static_cast<float*>(conv_state), static_cast<float*>(dst->data()),
                            static_cast<int>(inputs[0]->shape()[0]), conv_channels, d_conv, stream);
#else
    throw std::runtime_error("ssm_conv1d_kernel_dst: CUDA kernel unavailable in CPU-only build");
#endif
}

// ---- LFM_BCX_SPLIT (dst injection) ----
// LFM2/LFM3 shortconv: in_proj packs each row as [b | c | x] (H wide each).
// Part 0 -> bx = b ⊙ x (the conv input), part 1 -> gate = c (applied after the
// conv). Numerics mirror Lfm2Engine::shortconv_cpu / launch_lfm2_bcx_split.
// params: [0] part
void lfm_bcx_split_kernel_dst(const std::vector<TensorPtr>& inputs, TensorPtr dst,
                              const int32_t* params, cudaStream_t stream) {
    if (!params || inputs.empty() || !inputs[0] || !dst)
        throw std::runtime_error("lfm_bcx_split_kernel_dst: needs bcx");
    auto bcx = inputs[0];
    if (bcx->dtype() != DataType::FP32 || dst->dtype() != DataType::FP32)
        throw std::runtime_error("lfm_bcx_split_kernel_dst: FP32 only");
    if (bcx->ndim() != 2 || bcx->shape()[1] % 3 != 0)
        throw std::runtime_error("lfm_bcx_split_kernel_dst: expected [M, 3H]");

    const int part = params[0];
    const int64_t M = bcx->shape()[0];
    const int64_t H = bcx->shape()[1] / 3;
    const size_t part_bytes = static_cast<size_t>(H) * sizeof(float);
    const size_t row_bytes = 3 * part_bytes;

    if (bcx->device() == DeviceType::CUDA) {
#ifdef USE_CUDA
        const char* src = static_cast<const char*>(bcx->data());
        char* out = static_cast<char*>(dst->data());
        for (int64_t m = 0; m < M; ++m) {
            const char* row = src + m * row_bytes;
            char* orow = out + m * part_bytes;
            if (part == 0) {
                cuda::launch_multiply(reinterpret_cast<const float*>(row),
                                      reinterpret_cast<const float*>(row + 2 * part_bytes),
                                      reinterpret_cast<float*>(orow), static_cast<int>(H), stream);
            } else {
                cudaMemcpyAsync(orow, row + part_bytes, part_bytes, cudaMemcpyDeviceToDevice,
                                stream);
            }
        }
#endif
        return;
    }

    const char* src = static_cast<const char*>(bcx->data());
    char* out = static_cast<char*>(dst->data());
    for (int64_t m = 0; m < M; ++m) {
        const float* row = reinterpret_cast<const float*>(src + m * row_bytes);
        float* orow = reinterpret_cast<float*>(out + m * part_bytes);
        if (part == 0) {
            for (int64_t i = 0; i < H; ++i)
                orow[i] = row[i] * row[2 * H + i];
        } else {
            std::memcpy(orow, row + H, part_bytes);
        }
    }
}

// SSM_SILU_SPLIT: inputs{conv_out [M, 2*key_dim+value_dim]} -> one slice,
// silu applied. params: [0] part (0=q, 1=k, 2=v)  [1] key_dim  [2] value_dim
void ssm_silu_split_kernel_dst(const std::vector<TensorPtr>& inputs, TensorPtr dst,
                               const int32_t* params, cudaStream_t stream) {
    if (!params || inputs.empty() || !inputs[0] || !dst)
        throw std::runtime_error("ssm_silu_split_kernel_dst: needs conv_out");
    if (inputs[0]->dtype() != DataType::FP32 || dst->dtype() != DataType::FP32)
        throw std::runtime_error("ssm_silu_split_kernel_dst: FP32 only");
    const int part = params[0];
    const int key_dim = params[1];
    const int value_dim = params[2];
    const int seq_len = static_cast<int>(inputs[0]->shape()[0]);
    if (inputs[0]->device() == DeviceType::CPU) {
        const float* in = static_cast<const float*>(inputs[0]->data());
        float* out = static_cast<float*>(dst->data());
        const int channels = 2 * key_dim + value_dim;
        const int width = (part == 2) ? value_dim : key_dim;
        for (int s = 0; s < seq_len; ++s) {
            const int off = (part == 0) ? 0 : (part == 1) ? key_dim : 2 * key_dim;
            for (int i = 0; i < width; ++i) {
                const float x = in[s * channels + off + i];
                out[s * width + i] = x / (1.0f + std::exp(-x));
            }
        }
    } else {
#ifdef USE_CUDA
        cuda::launch_ssm_silu_split_part(static_cast<const float*>(inputs[0]->data()),
                                         static_cast<float*>(dst->data()), seq_len, key_dim,
                                         value_dim, part, stream);
#endif
    }
}

// SSM_L2NORM: inputs{x} -> per-head L2 norm, shape preserved.
// params: [0] num_heads  [1] head_dim  [2..3] eps (float)
void ssm_l2norm_kernel_dst(const std::vector<TensorPtr>& inputs, TensorPtr dst,
                           const int32_t* params, cudaStream_t stream) {
    if (!params || inputs.empty() || !inputs[0] || !dst)
        throw std::runtime_error("ssm_l2norm_kernel_dst: needs x");
    if (inputs[0]->dtype() != DataType::FP32 || dst->dtype() != DataType::FP32)
        throw std::runtime_error("ssm_l2norm_kernel_dst: FP32 only");
    const int num_heads = params[0];
    const int head_dim = params[1];
    float eps = 1e-6f;
    std::memcpy(&eps, params + 2, sizeof(float));
    // x 形状 [M, num_heads*head_dim]: M 即 seq_len（l2norm 内核按 (s,h) 切片）。
    const int seq_len = static_cast<int>(inputs[0]->shape()[0]);
    if (inputs[0]->device() == DeviceType::CPU) {
        const float* in = static_cast<const float*>(inputs[0]->data());
        float* out = static_cast<float*>(dst->data());
        const int stride = num_heads * head_dim;
        for (int s = 0; s < seq_len; ++s) {
            for (int h = 0; h < num_heads; ++h) {
                const float* src = in + s * stride + h * head_dim;
                float* dst_head = out + s * stride + h * head_dim;
                double sum = 0.0;
                for (int d = 0; d < head_dim; ++d)
                    sum += (double)src[d] * src[d];
                const float inv = 1.0f / std::sqrt((float)sum + eps);
                for (int d = 0; d < head_dim; ++d)
                    dst_head[d] = src[d] * inv;
            }
        }
    } else {
#ifdef USE_CUDA
        cuda::launch_ssm_per_head_l2norm_out(static_cast<const float*>(inputs[0]->data()),
                                             static_cast<float*>(dst->data()), seq_len, num_heads,
                                             head_dim, eps, stream);
#endif
    }
}

// SSM_GATED_DELTA_NET: inputs{q, k, v, gate, beta} + baked ssm_state -> out
// [M, value_dim]; ssm_state updated in place (persistent).
// params: [0..1] ssm_state ptr  [2] head_k_dim  [3] head_v_dim  [4] num_k_heads
//         [5] num_v_heads
void ssm_gated_delta_net_kernel_dst(const std::vector<TensorPtr>& inputs, TensorPtr dst,
                                    const int32_t* params, cudaStream_t stream) {
    if (!params || inputs.size() < 5 || !dst)
        throw std::runtime_error("ssm_gated_delta_net_kernel_dst: needs q/k/v/gate/beta");
    for (auto& t : inputs)
        if (!t || t->dtype() != DataType::FP32)
            throw std::runtime_error("ssm_gated_delta_net_kernel_dst: FP32 only");
    void* ssm_state = nullptr;
    std::memcpy(&ssm_state, params + 0, sizeof(void*));
    if (!ssm_state)
        throw std::runtime_error("ssm_gated_delta_net_kernel_dst: null ssm_state");
    const int head_k_dim = params[2];
    const int head_v_dim = params[3];
    const int num_k_heads = params[4];
    const int num_v_heads = params[5];
#ifdef USE_CUDA
    cuda::launch_ssm_gated_delta_net(
        static_cast<const float*>(inputs[0]->data()), static_cast<const float*>(inputs[1]->data()),
        static_cast<const float*>(inputs[2]->data()), static_cast<const float*>(inputs[3]->data()),
        static_cast<const float*>(inputs[4]->data()), static_cast<float*>(ssm_state),
        static_cast<float*>(dst->data()), static_cast<int>(inputs[0]->shape()[0]), head_k_dim,
        head_v_dim, num_k_heads, num_v_heads, stream);
#else
    throw std::runtime_error(
        "ssm_gated_delta_net_kernel_dst: CUDA kernel unavailable in CPU-only build");
#endif
}

// SSM_GATED_NORM: inputs{delta, z, norm_w} -> gated per-head RMS norm,
// shape preserved. params: [0] head_v_dim  [1] num_v_heads  [2..3] eps (float)
void ssm_gated_norm_kernel_dst(const std::vector<TensorPtr>& inputs, TensorPtr dst,
                               const int32_t* params, cudaStream_t stream) {
    if (!params || inputs.size() < 3 || !dst)
        throw std::runtime_error("ssm_gated_norm_kernel_dst: needs delta/z/norm_w");
    for (auto& t : inputs)
        if (!t || t->dtype() != DataType::FP32)
            throw std::runtime_error("ssm_gated_norm_kernel_dst: FP32 only");
    const int head_v_dim = params[0];
    const int num_v_heads = params[1];
    float eps = 1e-6f;
    std::memcpy(&eps, params + 2, sizeof(float));
#ifdef USE_CUDA
    cuda::launch_ssm_gated_norm_out(
        static_cast<const float*>(inputs[0]->data()), static_cast<const float*>(inputs[1]->data()),
        static_cast<const float*>(inputs[2]->data()), static_cast<float*>(dst->data()),
        static_cast<int>(inputs[0]->shape()[0]), head_v_dim, num_v_heads, eps, stream);
#else
    throw std::runtime_error(
        "ssm_gated_norm_kernel_dst: CUDA kernel unavailable in CPU-only build");
#endif
}

// SSM_GDN_GATED_NORM_FUSED: inputs{q,k,v,gate,beta,z,norm_w} + baked ssm_state
// -> final gated RMS output [M, head_v_dim*num_v_heads].
// params: [0..1] ssm_state ptr  [2] head_k_dim  [3] head_v_dim
//         [4] num_k_heads  [5] num_v_heads  [6..7] eps (float)
void ssm_gdn_gated_norm_fused_kernel_dst(const std::vector<TensorPtr>& inputs, TensorPtr dst,
                                         const int32_t* params, cudaStream_t stream) {
    if (!params || inputs.size() < 7 || !dst)
        throw std::runtime_error("ssm_gdn_gated_norm_fused_kernel_dst: needs 7 inputs");
    for (auto& t : inputs)
        if (!t || t->dtype() != DataType::FP32)
            throw std::runtime_error("ssm_gdn_gated_norm_fused_kernel_dst: FP32 only");
    void* ssm_state = nullptr;
    std::memcpy(&ssm_state, params + 0, sizeof(void*));
    if (!ssm_state)
        throw std::runtime_error("ssm_gdn_gated_norm_fused_kernel_dst: null ssm_state");
    const int head_k_dim = params[2];
    const int head_v_dim = params[3];
    const int num_k_heads = params[4];
    const int num_v_heads = params[5];
    float eps = 1e-6f;
    std::memcpy(&eps, params + 6, sizeof(float));
#ifdef USE_CUDA
    bool supported = false;
    cuda::launch_ssm_gated_delta_norm_fused(
        static_cast<const float*>(inputs[0]->data()), static_cast<const float*>(inputs[1]->data()),
        static_cast<const float*>(inputs[2]->data()), static_cast<const float*>(inputs[3]->data()),
        static_cast<const float*>(inputs[4]->data()), static_cast<const float*>(inputs[5]->data()),
        static_cast<const float*>(inputs[6]->data()), static_cast<float*>(ssm_state),
        static_cast<float*>(dst->data()), static_cast<int>(inputs[0]->shape()[0]), head_k_dim,
        head_v_dim, num_k_heads, num_v_heads, eps, stream, &supported);
    if (!supported)
        throw std::runtime_error(
            "ssm_gdn_gated_norm_fused_kernel_dst: unsupported dims/smem; use two-kernel path");
#else
    (void)stream;
    throw std::runtime_error(
        "ssm_gdn_gated_norm_fused_kernel_dst: CUDA kernel unavailable in CPU-only build");
#endif
}

// Legacy (allocate + compute) CUDA wrappers so FORGE_NO_DST / non-planned
// execution of these ops still works. CPU has no kernels here by design: the
// builder keeps the monolithic closure on CPU, so these ops never run there.
TensorPtr ssm_preprocess_kernel(const std::vector<TensorPtr>& in, const int32_t* p,
                                cudaStream_t s) {
    auto out = std::make_shared<Tensor>(
        DataType::FP32, std::vector<int64_t>{in[0]->shape()[0], p[1]}, DeviceType::CUDA);
    ssm_preprocess_kernel_dst(in, out, p, s);
    return out;
}

TensorPtr ssm_conv1d_kernel(const std::vector<TensorPtr>& in, const int32_t* p, cudaStream_t s) {
    auto out = std::make_shared<Tensor>(DataType::FP32, in[0]->shape(), DeviceType::CUDA);
    ssm_conv1d_kernel_dst(in, out, p, s);
    return out;
}

TensorPtr ssm_silu_split_kernel(const std::vector<TensorPtr>& in, const int32_t* p,
                                cudaStream_t s) {
    const int width = (p[0] == 2) ? p[2] : p[1];
    auto out = std::make_shared<Tensor>(
        DataType::FP32, std::vector<int64_t>{in[0]->shape()[0], width}, DeviceType::CUDA);
    ssm_silu_split_kernel_dst(in, out, p, s);
    return out;
}

TensorPtr ssm_l2norm_kernel(const std::vector<TensorPtr>& in, const int32_t* p, cudaStream_t s) {
    auto out = std::make_shared<Tensor>(DataType::FP32, in[0]->shape(), DeviceType::CUDA);
    ssm_l2norm_kernel_dst(in, out, p, s);
    return out;
}

// SSM_PROLOGUE_FUSED: effect-only legacy node. All six outputs are stable graph
// inputs (scratch tensors baked by Qwen35GraphBuilder), so this wrapper performs
// exactly one kernel launch and allocates nothing. Returning input 0 keeps the
// graph's output bookkeeping valid; downstream nodes read the scratch inputs.
// params: [0] num_k_heads [1] num_v_heads [2] head_dim [3] key_dim [4] value_dim
//         [5] d_conv [6] conv_channels [7..8] conv_state ptr [9..10] eps (float)
TensorPtr ssm_prologue_fused_kernel(const std::vector<TensorPtr>& in, const int32_t* p,
                                    cudaStream_t s) {
    if (!p || in.size() < 12)
        throw std::runtime_error("ssm_prologue_fused_kernel: needs 12 graph inputs");
    for (size_t i = 0; i < in.size(); ++i)
        if (!in[i] || in[i]->dtype() != DataType::FP32)
            throw std::runtime_error("ssm_prologue_fused_kernel: FP32 only");
#ifdef USE_CUDA
    void* conv_state = nullptr;
    std::memcpy(&conv_state, p + 7, sizeof(void*));
    if (!conv_state)
        throw std::runtime_error("ssm_prologue_fused_kernel: null conv_state");
    float eps = 1e-6f;
    std::memcpy(&eps, p + 9, sizeof(float));
    cuda::launch_ssm_pre_conv_fused(
        static_cast<const float*>(in[4]->data()), static_cast<const float*>(in[5]->data()),
        static_cast<float*>(conv_state), static_cast<float*>(in[6]->data()),
        static_cast<const float*>(in[0]->data()), static_cast<const float*>(in[1]->data()),
        static_cast<const float*>(in[2]->data()), static_cast<const float*>(in[3]->data()),
        static_cast<float*>(in[7]->data()), static_cast<float*>(in[8]->data()),
        static_cast<float*>(in[9]->data()), static_cast<float*>(in[10]->data()),
        static_cast<float*>(in[11]->data()), p[0], p[1], p[2], p[3], p[4], p[5], p[6], eps, s);
#else
    (void)s;
    throw std::runtime_error(
        "ssm_prologue_fused_kernel: CUDA kernel unavailable in CPU-only build");
#endif
    return in[6];
}

TensorPtr ssm_gated_delta_net_kernel(const std::vector<TensorPtr>& in, const int32_t* p,
                                     cudaStream_t s) {
    auto out = std::make_shared<Tensor>(
        DataType::FP32, std::vector<int64_t>{in[0]->shape()[0], p[3] * p[5]}, DeviceType::CUDA);
    ssm_gated_delta_net_kernel_dst(in, out, p, s);
    return out;
}

TensorPtr ssm_gated_norm_kernel(const std::vector<TensorPtr>& in, const int32_t* p,
                                cudaStream_t s) {
    auto out = std::make_shared<Tensor>(DataType::FP32, in[0]->shape(), DeviceType::CUDA);
    ssm_gated_norm_kernel_dst(in, out, p, s);
    return out;
}

TensorPtr ssm_gdn_gated_norm_fused_kernel(const std::vector<TensorPtr>& in, const int32_t* p,
                                          cudaStream_t s) {
    auto out = std::make_shared<Tensor>(
        DataType::FP32, std::vector<int64_t>{in[0]->shape()[0], static_cast<int64_t>(p[3]) * p[5]},
        DeviceType::CUDA);
    ssm_gdn_gated_norm_fused_kernel_dst(in, out, p, s);
    return out;
}

// ---- FFN_UP_FUSED / FFN_DOWN_FUSED legacy (allocate + compute) ----
// dst-only registration made FORGE_NO_DST=1 crash on the typed FFN nodes.
TensorPtr ffn_up_fused_kernel(const std::vector<TensorPtr>& in, const int32_t*, cudaStream_t s) {
    const int inter = static_cast<int>(in[1]->shape()[0]);
    return ops::ffn_up_fused(in[0], in[1], in[2], inter);
}

TensorPtr ffn_down_fused_kernel(const std::vector<TensorPtr>& in, const int32_t*, cudaStream_t s) {
    if (in[0]->device() == DeviceType::CUDA) {
#ifdef USE_CUDA
        auto out = std::make_shared<Tensor>(DataType::FP32, in[2]->shape(), DeviceType::CUDA);
        ffn_down_fused_kernel_dst(in, out, nullptr, s);
        return out;
#endif
    }
    return ops::add(in[2], ops::matmul_transB(in[0], in[1]));
}

// ---- Fused SiLU gate {gate, up} -> silu(gate) * up ----
// Calls the same launcher as ops::silu_multiply, so a typed FFN chain stays
// bit-identical to the imperative path (SILU + MUL would be two passes).
void silu_mul_kernel_dst(const std::vector<TensorPtr>& inputs, TensorPtr dst, const int32_t*,
                         cudaStream_t stream) {
    if (inputs.size() < 2 || !inputs[0] || !inputs[1] || !dst)
        throw std::runtime_error("silu_mul_kernel_dst: needs gate, up and dst");
    auto gate = inputs[0];
    auto up = inputs[1];
    if (gate->numel() != up->numel() || gate->numel() != dst->numel())
        throw std::runtime_error("silu_mul_kernel_dst: shape mismatch");
    const int64_t n = gate->numel();
    if (gate->device() == DeviceType::CUDA) {
#ifdef USE_CUDA
        if (gate->dtype() != DataType::FP32)
            throw std::runtime_error("silu_mul_kernel_dst: CUDA path is FP32 only");
        cuda::launch_silu_multiply(static_cast<const float*>(gate->data()),
                                   static_cast<const float*>(up->data()),
                                   static_cast<float*>(dst->data()), static_cast<int>(n), stream);
#endif
        return;
    }
    const float* g = static_cast<const float*>(gate->data());
    const float* u = static_cast<const float*>(up->data());
    float* o = static_cast<float*>(dst->data());
    for (int64_t i = 0; i < n; ++i)
        o[i] = (g[i] / (1.0f + std::exp(-g[i]))) * u[i];
}

// ---- Phimoe typed MoE (all-device grouped path; CUDA only) ----
// Shared param layout: [0]=seq_len [1]=n_expert_used [2]=n_expert [3]=K [4]=N
#ifdef USE_CUDA
void moe_router_kernel_dst(const std::vector<TensorPtr>& inputs, TensorPtr dst,
                           const int32_t* params, cudaStream_t stream) {
    if (!params || inputs.empty() || !inputs[0] || !dst)
        throw std::runtime_error("moe_router_kernel_dst: needs logits");
    const int seq_len = params[0];
    const int n_used = params[1];
    const int n_expert = params[2];
    const int n_ids = seq_len * n_used;
    const int n_sm = seq_len * n_expert;
    if (dst->numel() < 2 * n_ids + n_sm)
        throw std::runtime_error("moe_router_kernel_dst: dst too small");
    int* idx = static_cast<int*>(dst->data());
    float* wgt = reinterpret_cast<float*>(idx + n_ids);
    float* sm = reinterpret_cast<float*>(idx + 2 * n_ids);
    cuda::launch_moe_router(static_cast<const float*>(inputs[0]->data()), idx, wgt, sm, n_expert,
                            n_used, seq_len, stream);
}

void moe_gateup_kernel_dst(const std::vector<TensorPtr>& inputs, TensorPtr dst,
                           const int32_t* params, cudaStream_t stream) {
    if (!params || inputs.size() < 4 || !inputs[0] || !inputs[1] || !inputs[2] || !inputs[3] ||
        !dst)
        throw std::runtime_error("moe_gateup_kernel_dst: needs x, gate3d, up3d, router");
    const int seq_len = params[0];
    const int n_used = params[1];
    const int n_expert = params[2];
    const int K = params[3];
    const int N = params[4];
    const int64_t n_gated = (int64_t)seq_len * n_used * N;
    if (dst->numel() < 2 * n_gated)
        throw std::runtime_error("moe_gateup_kernel_dst: dst too small");
    float* out_gate = static_cast<float*>(dst->data());
    float* out_up = out_gate + n_gated;
    const int* idx = static_cast<const int*>(inputs[3]->data());
    switch (inputs[1]->dtype()) {
    case DataType::IQ2_XS:
        cuda::launch_moe_expert_gateup_slots<DataType::IQ2_XS>(
            static_cast<const float*>(inputs[0]->data()), inputs[1]->data(), inputs[2]->data(),
            out_gate, out_up, idx, K, N, n_expert, n_used, seq_len, stream);
        break;
    default:
        throw std::runtime_error("moe_gateup_kernel_dst: unsupported dtype " +
                                 std::to_string(static_cast<int>(inputs[1]->dtype())));
    }
}

void moe_silu_mul_kernel_dst(const std::vector<TensorPtr>& inputs, TensorPtr dst,
                             const int32_t* params, cudaStream_t stream) {
    if (!params || inputs.empty() || !inputs[0] || !dst)
        throw std::runtime_error("moe_silu_mul_kernel_dst: needs gateup output");
    const int64_t n_gated = (int64_t)params[0] * params[1] * params[4];
    if (dst->numel() < n_gated || inputs[0]->numel() < 2 * n_gated)
        throw std::runtime_error("moe_silu_mul_kernel_dst: buffer too small");
    const float* gate = static_cast<const float*>(inputs[0]->data());
    cuda::launch_silu_multiply(gate, gate + n_gated, static_cast<float*>(dst->data()),
                               static_cast<int>(n_gated), stream);
}

void moe_down_kernel_dst(const std::vector<TensorPtr>& inputs, TensorPtr dst, const int32_t* params,
                         cudaStream_t stream) {
    if (!params || inputs.size() < 3 || !inputs[0] || !inputs[1] || !inputs[2] || !dst)
        throw std::runtime_error("moe_down_kernel_dst: needs gated, down3d, router");
    const int seq_len = params[0];
    const int n_used = params[1];
    const int n_expert = params[2];
    const int K = params[3];
    const int N = params[4];
    const int n_ids = seq_len * n_used;
    const int* idx = static_cast<const int*>(inputs[2]->data());
    const float* wgt = reinterpret_cast<const float*>(idx + n_ids);
    switch (inputs[1]->dtype()) {
    case DataType::IQ4_NL:
        cuda::launch_moe_expert_down_slots<DataType::IQ4_NL>(
            static_cast<const float*>(inputs[0]->data()), inputs[1]->data(),
            static_cast<float*>(dst->data()), idx, wgt, K, N, n_expert, n_used, seq_len, stream);
        break;
    default:
        throw std::runtime_error("moe_down_kernel_dst: unsupported dtype " +
                                 std::to_string(static_cast<int>(inputs[1]->dtype())));
    }
}
#endif  // USE_CUDA

void gemv_pair_kernel_dst(const std::vector<TensorPtr>& inputs, TensorPtr dst,
                          const int32_t* params, cudaStream_t stream);
void split_pair_half_kernel_dst(const std::vector<TensorPtr>& inputs, TensorPtr dst,
                                const int32_t* params, cudaStream_t stream);

// Auto-register all kernels at startup
static bool register_all_kernels() {
    auto& d = OpDispatch::instance();

    // ---- Phase 3: dst-injection kernels ----
    // ADD/MUL/SILU/RMS_NORM/ROPE migrated to dst injection
    d.register_kernel_dst(OpType::ADD, DeviceType::CPU, add_kernel_dst);
    d.register_kernel_dst(OpType::ADD, DeviceType::CUDA, add_kernel_dst);
    d.register_kernel_dst(OpType::ADD_BIAS, DeviceType::CPU, add_bias_kernel_dst);
    d.register_kernel_dst(OpType::ADD_BIAS, DeviceType::CUDA, add_bias_kernel_dst);

    d.register_kernel_dst(OpType::MUL, DeviceType::CPU, mul_kernel_dst);
    d.register_kernel_dst(OpType::MUL, DeviceType::CUDA, mul_kernel_dst);

    d.register_kernel_dst(OpType::SILU, DeviceType::CPU, silu_kernel_dst);
    d.register_kernel_dst(OpType::SILU, DeviceType::CUDA, silu_kernel_dst);

    d.register_kernel_dst(OpType::GELU_MUL, DeviceType::CPU, gelu_mul_kernel_dst);
    d.register_kernel_dst(OpType::GELU_MUL, DeviceType::CUDA, gelu_mul_kernel_dst);

    d.register_kernel_dst(OpType::GELU_MUL_PER_LAYER, DeviceType::CPU,
                          gelu_mul_per_layer_kernel_dst);
    d.register_kernel_dst(OpType::GELU_MUL_PER_LAYER, DeviceType::CUDA,
                          gelu_mul_per_layer_kernel_dst);

    d.register_kernel_dst(OpType::RMS_NORM, DeviceType::CPU, rms_norm_kernel_dst);
    d.register_kernel_dst(OpType::RMS_NORM, DeviceType::CUDA, rms_norm_kernel_dst);

    d.register_kernel_dst(OpType::ROPE, DeviceType::CPU, rope_kernel_dst);
    d.register_kernel_dst(OpType::ROPE, DeviceType::CUDA, rope_kernel_dst);

    d.register_kernel_dst(OpType::ROPE_MROPE, DeviceType::CPU, rope_mrope_kernel_dst);
    d.register_kernel_dst(OpType::ROPE_MROPE, DeviceType::CUDA, rope_mrope_kernel_dst);

    d.register_kernel_dst(OpType::ROPE_LFM3, DeviceType::CPU, rope_lfm3_kernel_dst);
    d.register_kernel_dst(OpType::ROPE_LFM3, DeviceType::CUDA, rope_lfm3_kernel_dst);

    d.register_kernel_dst(OpType::ROPE_GEMMA4, DeviceType::CPU, rope_gemma4_kernel_dst);
    d.register_kernel_dst(OpType::ROPE_GEMMA4, DeviceType::CUDA, rope_gemma4_kernel_dst);

    d.register_kernel_dst(OpType::SCALE, DeviceType::CPU, scale_kernel_dst);
    d.register_kernel_dst(OpType::SCALE, DeviceType::CUDA, scale_kernel_dst);

    // ---- Phase 11: matmul / attention dst injection ----
    // Decode-step hot path: removes per-node output allocation + D2D copy.
    d.register_kernel_dst(OpType::MUL_MAT_TRANSB, DeviceType::CUDA, matmul_transB_kernel_dst);
    d.register_kernel_dst(OpType::GEMV_PAIR, DeviceType::CUDA, gemv_pair_kernel_dst);
    d.register_kernel_dst(OpType::SPLIT_PAIR_HALF, DeviceType::CUDA, split_pair_half_kernel_dst);
    d.register_kernel_dst(OpType::FLASH_ATTN_GQA, DeviceType::CUDA, flash_attn_gqa_kernel_dst);

    // ---- Phase 11-B4: shared-x quantization (CUDA only, effect-only node) ----
    d.register_kernel_dst(OpType::SHARED_X_QUANT, DeviceType::CUDA, shared_x_quant_kernel_dst);

    // ---- Graph-capture KV write + fused FFN/output primitives ----
    d.register_kernel_dst(OpType::RING_GATHER, DeviceType::CUDA, ring_gather_kernel_dst);
    d.register_kernel_dst(OpType::CPY_K, DeviceType::CUDA, cpy_k_kernel_dst);
    d.register_kernel_dst(OpType::CPY_V, DeviceType::CUDA, cpy_k_kernel_dst);
    d.register_kernel_dst(OpType::FFN_UP_FUSED, DeviceType::CUDA, ffn_up_fused_kernel_dst);
    d.register_kernel_dst(OpType::FFN_DOWN_FUSED, DeviceType::CUDA, ffn_down_fused_kernel_dst);
    d.register_kernel_dst(OpType::OUTPUT_PROJ, DeviceType::CUDA, output_proj_kernel_dst);
    d.register_kernel_dst(OpType::OUTPUT_PROJ, DeviceType::CPU, output_proj_kernel_dst);

    // ---- Qwen3.5 full-attention primitives ----
    d.register_kernel_dst(OpType::SPLIT_Q, DeviceType::CUDA, split_q_kernel_dst);
    d.register_kernel_dst(OpType::SPLIT_Q, DeviceType::CPU, split_q_kernel_dst);
    d.register_kernel_dst(OpType::SPLIT_Q_GATE, DeviceType::CUDA, split_q_gate_kernel_dst);
    d.register_kernel_dst(OpType::SPLIT_Q_GATE, DeviceType::CPU, split_q_gate_kernel_dst);
    d.register_kernel_dst(OpType::QK_NORM, DeviceType::CUDA, qk_norm_kernel_dst);
    d.register_kernel_dst(OpType::QK_NORM, DeviceType::CPU, qk_norm_kernel_dst);
    d.register_kernel_dst(OpType::SIGMOID_MUL, DeviceType::CUDA, sigmoid_mul_kernel_dst);
    d.register_kernel_dst(OpType::SIGMOID_MUL, DeviceType::CPU, sigmoid_mul_kernel_dst);
    d.register_kernel_dst(OpType::SIGMOID_MUL_HEAD, DeviceType::CUDA, sigmoid_mul_head_kernel_dst);
    d.register_kernel_dst(OpType::SIGMOID_MUL_HEAD, DeviceType::CPU, sigmoid_mul_head_kernel_dst);

    // ---- Phimoe typed MoE (all-device grouped path; CUDA only) ----
#ifdef USE_CUDA
    d.register_kernel_dst(OpType::MOE_ROUTER, DeviceType::CUDA, moe_router_kernel_dst);
    d.register_kernel_dst(OpType::MOE_GATEUP, DeviceType::CUDA, moe_gateup_kernel_dst);
    d.register_kernel_dst(OpType::MOE_SILU_MUL, DeviceType::CUDA, moe_silu_mul_kernel_dst);
    d.register_kernel_dst(OpType::MOE_DOWN, DeviceType::CUDA, moe_down_kernel_dst);
    d.register_kernel_dst(OpType::SILU_MUL, DeviceType::CUDA, silu_mul_kernel_dst);
    d.register_kernel_dst(OpType::SILU_MUL, DeviceType::CPU, silu_mul_kernel_dst);
#endif
    d.register_kernel(OpType::SPLIT_Q, DeviceType::CPU, split_q_kernel);
    d.register_kernel(OpType::SPLIT_Q, DeviceType::CUDA, split_q_kernel);
    d.register_kernel(OpType::SPLIT_Q_GATE, DeviceType::CPU, split_q_gate_kernel);
    d.register_kernel(OpType::SPLIT_Q_GATE, DeviceType::CUDA, split_q_gate_kernel);
    d.register_kernel(OpType::QK_NORM, DeviceType::CPU, qk_norm_kernel);
    d.register_kernel(OpType::QK_NORM, DeviceType::CUDA, qk_norm_kernel);
    d.register_kernel(OpType::SIGMOID_MUL, DeviceType::CPU, sigmoid_mul_kernel);
    d.register_kernel(OpType::SIGMOID_MUL, DeviceType::CUDA, sigmoid_mul_kernel);
    d.register_kernel(OpType::SIGMOID_MUL_HEAD, DeviceType::CPU, sigmoid_mul_head_kernel);
    d.register_kernel(OpType::SIGMOID_MUL_HEAD, DeviceType::CUDA, sigmoid_mul_head_kernel);

    // ROPE_PARTIAL: single-sided split-half partial RoPE (Spark-X2.5). Registered
    // as a self-allocating legacy node (NOT dst-injected): the planner's dst
    // buffer for this op was observed to alias/overwrite across decode steps,
    // corrupting the attention input. The per-node allocation is negligible; the
    // QKV/wo/attention/gate nodes remain dst-injected for speed.
    d.register_kernel(OpType::ROPE_PARTIAL, DeviceType::CUDA, rope_partial_kernel_legacy);
    d.register_kernel(OpType::ROPE_PARTIAL, DeviceType::CPU, rope_partial_kernel_legacy);

    // ---- LFM2/LFM3 shortconv split ----
    d.register_kernel_dst(OpType::LFM_BCX_SPLIT, DeviceType::CUDA, lfm_bcx_split_kernel_dst);
    d.register_kernel_dst(OpType::LFM_BCX_SPLIT, DeviceType::CPU, lfm_bcx_split_kernel_dst);

    // ---- Qwen3.5 linear-attention (Gated Delta Net) primitives ----
    // CUDA-only: CPU graph path keeps the monolithic closure.
    d.register_kernel_dst(OpType::SSM_PREPROCESS, DeviceType::CUDA, ssm_preprocess_kernel_dst);
    d.register_kernel_dst(OpType::SSM_CONV1D, DeviceType::CUDA, ssm_conv1d_kernel_dst);
    d.register_kernel_dst(OpType::SSM_SILU_SPLIT, DeviceType::CUDA, ssm_silu_split_kernel_dst);
    d.register_kernel_dst(OpType::SSM_L2NORM, DeviceType::CUDA, ssm_l2norm_kernel_dst);
    d.register_kernel_dst(OpType::SSM_GATED_DELTA_NET, DeviceType::CUDA,
                          ssm_gated_delta_net_kernel_dst);
    d.register_kernel_dst(OpType::SSM_GATED_NORM, DeviceType::CUDA, ssm_gated_norm_kernel_dst);
    d.register_kernel_dst(OpType::SSM_GDN_GATED_NORM_FUSED, DeviceType::CUDA,
                          ssm_gdn_gated_norm_fused_kernel_dst);
    d.register_kernel(OpType::SSM_PREPROCESS, DeviceType::CUDA, ssm_preprocess_kernel);
    d.register_kernel(OpType::SSM_CONV1D, DeviceType::CUDA, ssm_conv1d_kernel);
    d.register_kernel(OpType::SSM_SILU_SPLIT, DeviceType::CUDA, ssm_silu_split_kernel);
    d.register_kernel(OpType::SSM_L2NORM, DeviceType::CUDA, ssm_l2norm_kernel);
    // Effect-only legacy node: no dst kernel is registered, so the planner gives
    // it a zero-size allocation and ComputeGraph runs this allocation-free launch.
    d.register_kernel(OpType::SSM_PROLOGUE_FUSED, DeviceType::CUDA, ssm_prologue_fused_kernel);
    d.register_kernel(OpType::SSM_GATED_DELTA_NET, DeviceType::CUDA, ssm_gated_delta_net_kernel);
    d.register_kernel(OpType::SSM_GATED_NORM, DeviceType::CUDA, ssm_gated_norm_kernel);
    d.register_kernel(OpType::SSM_GDN_GATED_NORM_FUSED, DeviceType::CUDA,
                      ssm_gdn_gated_norm_fused_kernel);

    // ---- FFN fused legacy (FORGE_NO_DST / non-planned paths) ----
    d.register_kernel(OpType::FFN_UP_FUSED, DeviceType::CPU, ffn_up_fused_kernel);
    d.register_kernel(OpType::FFN_UP_FUSED, DeviceType::CUDA, ffn_up_fused_kernel);
    d.register_kernel(OpType::FFN_DOWN_FUSED, DeviceType::CPU, ffn_down_fused_kernel);
    d.register_kernel(OpType::FFN_DOWN_FUSED, DeviceType::CUDA, ffn_down_fused_kernel);

    // ---- Legacy kernels (ops not yet migrated) ----
    d.register_kernel(OpType::MUL_MAT_TRANSB, DeviceType::CPU, mul_mat_transb_kernel);
    d.register_kernel(OpType::MUL_MAT_TRANSB, DeviceType::CUDA, mul_mat_transb_kernel);

    // flash_attn_gqa_kernel grew a prealloc_out parameter (dst path); the
    // legacy registration adapts by passing none.
    auto flash_legacy = [](const std::vector<TensorPtr>& in, const int32_t* p, cudaStream_t s) {
        return flash_attn_gqa_kernel(in, p, s, /*prealloc_out=*/nullptr);
    };
    d.register_kernel(OpType::FLASH_ATTN_GQA, DeviceType::CPU, flash_legacy);
    d.register_kernel(OpType::FLASH_ATTN_GQA, DeviceType::CUDA, flash_legacy);

    return true;
}

// ---- PTQ1_0 paired projections ----
// One activation transform feeds two weight stacks; dst holds [out1 | out2].
void gemv_pair_kernel_dst(const std::vector<TensorPtr>& inputs, TensorPtr dst,
                          const int32_t* params, cudaStream_t stream) {
    if (inputs.size() < 3 || !inputs[0] || !inputs[1] || !inputs[2] || !dst || !params)
        throw std::runtime_error("gemv_pair_kernel_dst: needs x, w1, w2 and params{N1}");
    const int M = static_cast<int>(inputs[0]->shape()[0]);
    const int K = static_cast<int>(inputs[0]->shape()[1]);
    const int N1 = params[0] > 0 ? params[0] : static_cast<int>(inputs[1]->shape()[0]);
    const int N2 = static_cast<int>(inputs[2]->shape()[0]);
    if (M != 1 || K % 1024 != 0)
        throw std::runtime_error("gemv_pair_kernel_dst: only M=1 and K%1024==0 supported");
#ifdef USE_CUDA
    float* out1 = static_cast<float*>(dst->data());
    float* out2 = out1 + N1;
    cuda::launch_gemv_ptq1_0_pair(static_cast<const float*>(inputs[0]->data()), inputs[1]->data(),
                                  inputs[2]->data(), out1, out2, K, N1, N2, stream);
#else
    (void)stream;
    throw std::runtime_error("gemv_pair_kernel_dst: CUDA build required");
#endif
}

void split_pair_half_kernel_dst(const std::vector<TensorPtr>& inputs, TensorPtr dst,
                                const int32_t* params, cudaStream_t stream) {
    if (inputs.empty() || !inputs[0] || !dst || !params || params[1] <= 0)
        throw std::runtime_error(
            "split_pair_half_kernel_dst: needs combined and params{offset,len}");
    const size_t offset = static_cast<size_t>(params[0]);
    const size_t len = static_cast<size_t>(params[1]);
#ifdef USE_CUDA
    cudaMemcpyAsync(dst->data(),
                    static_cast<const char*>(inputs[0]->data()) + offset * sizeof(float),
                    len * sizeof(float), cudaMemcpyDeviceToDevice, stream);
#else
    (void)stream;
    std::memcpy(dst->data(), static_cast<const char*>(inputs[0]->data()) + offset * sizeof(float),
                len * sizeof(float));
#endif
}
static bool _kernels_registered = register_all_kernels();

}  // anonymous namespace

// ---- 显式注册入口 ----
void register_builtin_op_kernels() {
    static bool done = false;
    if (done)
        return;
    register_all_kernels();
    done = true;
}

}  // namespace forge