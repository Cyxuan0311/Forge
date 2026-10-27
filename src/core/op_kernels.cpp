#include "cpu/common/thread_pool.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

#ifdef USE_CUDA
#    include "../operators/cuda/matmul_cuda.h"
#    include "../operators/cuda/cuda_gemv.h"
#endif

#include "forge/cuda_kernels.h"
#include "forge/dtype_contract.h"
#include "forge/fp8_utils.h"
#include "forge/op_dispatch.h"
#include "forge/operators.h"

#include "cpu/simd.h"


namespace forge {
namespace {

// ---- Phase 3: dst-injection kernels ----
// These kernels write directly into dst->data(), eliminating graph-mode memcpy.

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
            throw std::runtime_error(
                std::string("add_kernel_dst: BF16 a needs a BF16 b, got '") +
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
            throw std::runtime_error(
                std::string("mul_kernel_dst: BF16 a needs a BF16 b, got '") +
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
            for (int i = 0; i < n; ++i) xf[i] = __half2float(x_h[i]);
            for (int i = 0; i < n; ++i) of[i] = xf[i] / (1.0f + std::exp(-xf[i]));
            for (int i = 0; i < n; ++i) o_h[i] = __float2half(of[i]);
        }
        return;
    }
    if (x->device() == DeviceType::CUDA) {
#ifdef USE_CUDA
        require_dtype_supported("silu_kernel_dst", OpType::SILU, x->dtype());
        cuda::launch_silu(static_cast<const float*>(x->data()),
                          static_cast<float*>(dst->data()), n, stream);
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
void rms_norm_kernel_dst(const std::vector<TensorPtr>& inputs, TensorPtr dst,
                         const int32_t* params, cudaStream_t stream) {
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
                for (int c = 0; c < cols; ++c) xf[c] = __bfloat162float(x_h[r * cols + c]);
                const float* wrow = nullptr;
                std::vector<float> wf;
                if (weight) {
                    if (weight->dtype() != DataType::BF16) {
                        throw std::runtime_error(
                            std::string("rms_norm_kernel_dst (CPU): BF16 x needs a BF16 weight, got '") +
                            dtype_name(weight->dtype()) + "'.");
                    }
                    wf.assign(cols, 0.0f);
                    for (int c = 0; c < cols; ++c) wf[c] = __bfloat162float(w_h[c]);
                    wrow = wf.data();
                }
                forge::cpu::rms_norm_row_f32(xf.data(), wrow, of.data() + r * cols, cols, eps);
            }
            for (size_t k = 0; k < of.size(); ++k) o_h[k] = __float2bfloat16(of[k]);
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
    if (x->dtype() == DataType::FP8_E4M3 &&
        (!weight || weight->dtype() == DataType::FP8_E4M3)) {
        const uint8_t* x_p = static_cast<const uint8_t*>(x->data());
        uint8_t* o_p = static_cast<uint8_t*>(dst->data());
        if (x->device() == DeviceType::CUDA) {
#ifdef USE_CUDA
            if (weight) {
                cuda::launch_rms_norm_fp8(x_p, static_cast<const uint8_t*>(weight->data()),
                                          o_p, rows, cols, eps, stream);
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
                    for (int c = 0; c < cols; ++c) wf[c] = fp8_e4m3_to_fp32(w_p[c]);
                    wrow = wf.data();
                }
                forge::cpu::rms_norm_row_f32(xf.data(), wrow,
                                             of.data() + static_cast<size_t>(r) * cols, cols,
                                             eps);
            }
            for (size_t k = 0; k < of.size(); ++k) o_p[k] = fp32_to_fp8_e4m3(of[k]);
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
                std::vector<__half> ones(cols, __half(1.0f));
                cuda::launch_rms_norm_fp16(x_h, ones.data(), o_h, rows, cols, eps, stream);
            }
#endif
        } else {
            // CPU path is FP32-only by design: upcast locally, run the FP32 row kernel, store FP16.
            std::vector<float> xf(cols), of(rows * cols);
            for (int r = 0; r < rows; ++r) {
                for (int c = 0; c < cols; ++c) xf[c] = __half2float(x_h[r * cols + c]);
                const float* wrow = nullptr;
                std::vector<float> wf;
                if (weight) {
                    wf.assign(cols, 0.0f);
                    for (int c = 0; c < cols; ++c) wf[c] = __half2float(w_h[c]);
                    wrow = wf.data();
                }
                forge::cpu::rms_norm_row_f32(xf.data(), wrow, of.data() + r * cols, cols, eps);
            }
            for (size_t k = 0; k < of.size(); ++k) o_h[k] = __float2half(of[k]);
        }
        return;
    }

    if (x->device() == DeviceType::CUDA) {
#ifdef USE_CUDA
        require_dtype_supported("rms_norm_kernel_dst", OpType::RMS_NORM, x->dtype());
        if (weight) {
            require_dtype_supported("rms_norm_kernel_dst/weight", OpType::RMS_NORM,
                                    weight->dtype());
            cuda::launch_rms_norm(static_cast<const float*>(x->data()),
                                  static_cast<const float*>(weight->data()),
                                  static_cast<float*>(dst->data()), rows, cols, eps, stream);
        } else {
            std::vector<float> ones(cols, 1.0f);
            cuda::launch_rms_norm(static_cast<const float*>(x->data()), ones.data(),
                                  static_cast<float*>(dst->data()), rows, cols, eps, stream);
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
#ifdef USE_CUDA
    {
        static const bool dbg = (std::getenv("FORGE_DEBUG_ROPE") != nullptr);
        if (dbg) {
            std::string shp;
            for (size_t d = 0; d < x->shape().size(); ++d) {
                shp += std::to_string(x->shape()[d]);
                if (d + 1 < x->shape().size()) shp += ",";
            }
            fprintf(stderr, "[rope_dbg] is_q=%d x_shape=[%s] params[3]=%d num_h=%d head_dim=%d start_pos=%lld\n",
                    is_q, shp.c_str(), params[3], num_h, head_dim, (long long)start_pos);
        }
    }
#endif
    DeviceType dev = (params[9] == 1) ? DeviceType::CUDA : DeviceType::CPU;
    // Partial rotary (Qwen3.5 partial-rot / text MRoPE): only params[12] dims
    // rotate (rotate-half pairs within n_rot), the tail passes through.
    // 0 (= packed default / deepseek's own packer) means full head_dim.
    int n_rot = params[12];
    if (n_rot <= 0 || n_rot > head_dim)
        n_rot = head_dim;

    if (dev == DeviceType::CUDA) {
#ifdef USE_CUDA
        const int64_t* dev_pos = dev_dyn;  // dev_dyn[0] = start_pos
        if (is_q) {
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
                                      static_cast<float*>(dst->data()), nullptr, num_h, 0,
                                      head_dim, seq_len, start_pos, rope_theta, stream, dev_pos);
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
        const int n_half = n_rot / 2;
        int stride = num_h * head_dim;
        const float* x_data = static_cast<const float*>(x->data());
        float* o_data = static_cast<float*>(dst->data());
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

// ---- Legacy kernels (for ops not yet migrated to dst injection) ----

// ---- MUL_MAT_TRANSB (legacy) ----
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
                reinterpret_cast<__nv_bfloat16*>(attn_out->data()), seq_len_q, total_len,
                num_heads, num_kv_heads, head_dim, nullptr, causal, stream);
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
    if (a->ndim() != 2 || b->ndim() != 2)
        throw std::runtime_error("matmul_transB_kernel_dst expects 2D tensors");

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

    // Fast lanes: FP32 GQA on CUDA (decode + prefill). Everything else falls
    // back to the legacy kernel and blits the result into dst, which is exactly
    // what the non-dst path would have done anyway.
    bool fast = (dev == DeviceType::CUDA) && q->dtype() == DataType::FP32 &&
                k->dtype() == DataType::FP32 && v->dtype() == DataType::FP32 &&
                num_kv_heads > 0 && num_kv_heads < num_heads && dst->dtype() == DataType::FP32 &&
                dst->numel() == static_cast<int64_t>(seq_len_q) * num_heads * head_dim &&
                (head_dim == 16 || head_dim == 32 || head_dim == 64 || head_dim == 96 ||
                 head_dim == 128 || head_dim == 256);

    if (fast) {
#ifdef USE_CUDA
        float* o = static_cast<float*>(dst->data());
        if (seq_len_q == 1) {
            const int64_t* dev_kvlen = dev_dyn ? (dev_dyn + 1) : nullptr;  // dev_dyn[1] = kv_len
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
    if (!out) return;
    if (out->data() == dst->data()) return;
    const size_t n = std::min(dst->nbytes(), out->nbytes());
    if (n == 0) return;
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
                               const int32_t*, cudaStream_t stream) {
    (void)dst;
    if (inputs.empty() || !inputs[0])
        return;
#ifdef USE_CUDA
    auto x = inputs[0];
    if (x->device() != DeviceType::CUDA || x->dtype() != DataType::FP32 ||
        x->shape().size() < 2)
        return;
    const int K = static_cast<int>(x->shape()[1]);
    cuda::gemv_prepare_shared_x(static_cast<const float*>(x->data()), K, /*M=*/1, /*uses=*/3,
                                stream);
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
            std::memcpy(kd + static_cast<size_t>(row) * kv_dim, k_row,
                        sizeof(float) * kv_dim);
            std::memcpy(vd + static_cast<size_t>(row) * kv_dim, v_row,
                        sizeof(float) * kv_dim);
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
void ffn_up_fused_kernel_dst(const std::vector<TensorPtr>& inputs, TensorPtr dst,
                             const int32_t*, cudaStream_t stream) {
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
                               const int32_t*, cudaStream_t stream) {
    if (inputs.size() < 3 || !inputs[0] || !inputs[1] || !inputs[2] || !dst)
        throw std::runtime_error("ffn_down_fused_kernel_dst: needs mid, w2, residual");
    auto mid = inputs[0];
    auto w2 = inputs[1];
    auto residual = inputs[2];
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
        case DataType::Q4_K:
            cuda::launch_ffn_down_fused_q4_k_q8_1(mid_p, w2->data(), res_p, out_p, K, N, stream);
            break;
        case DataType::Q5_K:
            cuda::launch_ffn_down_fused_q5_k(mid_p, w2->data(), res_p, out_p, K, N, stream);
            break;
        case DataType::Q6_K:
            cuda::launch_ffn_down_fused_q6_k(mid_p, w2->data(), res_p, out_p, K, N, stream);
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
void output_proj_kernel_dst(const std::vector<TensorPtr>& inputs, TensorPtr dst,
                            const int32_t*, cudaStream_t stream) {
    if (inputs.size() < 2 || !inputs[0] || !inputs[1] || !dst)
        throw std::runtime_error("output_proj_kernel_dst: needs x and out_weight");
    auto x = inputs[0];
    auto w = inputs[1];
    const int M = static_cast<int>(x->shape()[0]);
    const int K = static_cast<int>(w->shape()[1]);
    const int N = static_cast<int>(w->shape()[0]);

    if (x->device() == DeviceType::CUDA) {
#ifdef USE_CUDA
        if (M == 1 && w->dtype() == DataType::Q4_0 &&
            w->device() == DeviceType::CUDA) {
            cuda::launch_output_proj_q4_0_q8_1(static_cast<const float*>(x->data()), w->data(),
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
            const float* hsrc = src + (static_cast<size_t>(s) * num_heads + h) * head_dim * 2 +
                                part * head_dim;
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
void qk_norm_kernel_dst(const std::vector<TensorPtr>& inputs, TensorPtr dst, const int32_t* params,
                        cudaStream_t stream) {
    if (!params || inputs.size() < 2 || !inputs[0] || !inputs[1] || !dst)
        throw std::runtime_error("qk_norm_kernel_dst: needs x and per-head weight");
    if (inputs[0]->dtype() != DataType::FP32 || inputs[1]->dtype() != DataType::FP32 ||
        dst->dtype() != DataType::FP32)
        throw std::runtime_error("qk_norm_kernel_dst: FP32 only");
    const int num_heads = params[0];
    const int head_dim = params[1];
    float eps = 1e-6f;
    std::memcpy(&eps, params + 2, sizeof(float));
    const int rows = static_cast<int>(inputs[0]->shape()[0]) * num_heads;
    if (inputs[0]->device() == DeviceType::CUDA) {
#ifdef USE_CUDA
        cuda::launch_rms_norm(static_cast<const float*>(inputs[0]->data()),
                              static_cast<const float*>(inputs[1]->data()),
                              static_cast<float*>(dst->data()), rows, head_dim, eps, stream);
#endif
    } else {
        const float* x = static_cast<const float*>(inputs[0]->data());
        const float* w = static_cast<const float*>(inputs[1]->data());
        float* o = static_cast<float*>(dst->data());
        for (int r = 0; r < rows; ++r) {
            const float* xr = x + static_cast<size_t>(r) * head_dim;
            float* orow = o + static_cast<size_t>(r) * head_dim;
            float ss = 0.0f;
            for (int c = 0; c < head_dim; ++c) ss += xr[c] * xr[c];
            const float inv = 1.0f / std::sqrt(ss / head_dim + eps);
            for (int c = 0; c < head_dim; ++c) orow[c] = xr[c] * inv * w[c];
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
        for (size_t i = 0; i < n; ++i) o[i] = x[i] / (1.0f + std::exp(-g[i]));
    }
}

// Legacy (non-dst) registrations for the same ops: allocate + compute, so the
// FORGE_NO_DST / legacy paths keep working (a dst-only registration would
// throw "no kernel" there).
TensorPtr split_q_kernel(const std::vector<TensorPtr>& in, const int32_t* p, cudaStream_t s) {
    auto out = std::make_shared<Tensor>(DataType::FP32,
                                        std::vector<int64_t>{in[0]->shape()[0],
                                                             in[0]->shape()[1] / 2},
                                        in[0]->device());
    split_q_kernel_dst(in, out, p, s);
    return out;
}

TensorPtr split_q_gate_kernel(const std::vector<TensorPtr>& in, const int32_t* p, cudaStream_t s) {
    auto out = std::make_shared<Tensor>(DataType::FP32,
                                        std::vector<int64_t>{in[0]->shape()[0],
                                                             in[0]->shape()[1] / 2},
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

// Auto-register all kernels at startup
static bool register_all_kernels() {
    auto& d = OpDispatch::instance();

    // ---- Phase 3: dst-injection kernels ----
    // ADD/MUL/SILU/RMS_NORM/ROPE migrated to dst injection
    d.register_kernel_dst(OpType::ADD, DeviceType::CPU, add_kernel_dst);
    d.register_kernel_dst(OpType::ADD, DeviceType::CUDA, add_kernel_dst);

    d.register_kernel_dst(OpType::MUL, DeviceType::CPU, mul_kernel_dst);
    d.register_kernel_dst(OpType::MUL, DeviceType::CUDA, mul_kernel_dst);

    d.register_kernel_dst(OpType::SILU, DeviceType::CPU, silu_kernel_dst);
    d.register_kernel_dst(OpType::SILU, DeviceType::CUDA, silu_kernel_dst);

    d.register_kernel_dst(OpType::RMS_NORM, DeviceType::CPU, rms_norm_kernel_dst);
    d.register_kernel_dst(OpType::RMS_NORM, DeviceType::CUDA, rms_norm_kernel_dst);

    d.register_kernel_dst(OpType::ROPE, DeviceType::CPU, rope_kernel_dst);
    d.register_kernel_dst(OpType::ROPE, DeviceType::CUDA, rope_kernel_dst);

    // ---- Phase 11: matmul / attention dst injection ----
    // Decode-step hot path: removes per-node output allocation + D2D copy.
    d.register_kernel_dst(OpType::MUL_MAT_TRANSB, DeviceType::CUDA, matmul_transB_kernel_dst);
    d.register_kernel_dst(OpType::FLASH_ATTN_GQA, DeviceType::CUDA, flash_attn_gqa_kernel_dst);

    // ---- Phase 11-B4: shared-x quantization (CUDA only, effect-only node) ----
    d.register_kernel_dst(OpType::SHARED_X_QUANT, DeviceType::CUDA, shared_x_quant_kernel_dst);

    // ---- Graph-capture KV write + fused FFN/output primitives ----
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
    d.register_kernel(OpType::SPLIT_Q, DeviceType::CPU, split_q_kernel);
    d.register_kernel(OpType::SPLIT_Q, DeviceType::CUDA, split_q_kernel);
    d.register_kernel(OpType::SPLIT_Q_GATE, DeviceType::CPU, split_q_gate_kernel);
    d.register_kernel(OpType::SPLIT_Q_GATE, DeviceType::CUDA, split_q_gate_kernel);
    d.register_kernel(OpType::QK_NORM, DeviceType::CPU, qk_norm_kernel);
    d.register_kernel(OpType::QK_NORM, DeviceType::CUDA, qk_norm_kernel);
    d.register_kernel(OpType::SIGMOID_MUL, DeviceType::CPU, sigmoid_mul_kernel);
    d.register_kernel(OpType::SIGMOID_MUL, DeviceType::CUDA, sigmoid_mul_kernel);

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
static bool _kernels_registered = register_all_kernels();

}  // anonymous namespace

// ---- 显式注册入口 ----
void register_builtin_op_kernels() {
    static bool done = false;
    if (done) return;
    register_all_kernels();
    done = true;
}

}  // namespace forge