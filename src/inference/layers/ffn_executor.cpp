#include "forge/inference/layers/ffn_executor.h"

#include <stdexcept>

#include "forge/cuda_kernels.h"
#include "forge/operators.h"
#include "forge/perf_profiler.h"

#ifdef USE_CUDA
using forge::SyncScopeTimer;
#endif

namespace forge {

bool FfnExecutor::residual_fused(const ModelConfig& cfg, const LayerWeights& lw, int seq_len,
                                 DeviceType dev) {
    if (cfg.ffn_type != FFNType::SiLUGated)
        return false;
    // IQ3_XXS CPU has a postnorm-aware fused down kernel, so it is valid even
    // for sandwich-norm models (Muse-Glimmer). Keep an A/B opt-out.
    if (dev == DeviceType::CPU && seq_len == 1 && lw.w2() &&
        lw.w2()->dtype() == DataType::IQ3_XXS && !std::getenv("FORGE_NO_FUSED_IQ3XXS_FFN_DOWN")) {
        return true;
    }
    // Sandwich-norm architectures (LFM2.5/LFM3, Qwen3-Next) apply
    // rms_norm(post_ffn_norm) to the FFN output BEFORE the residual add
    // (llama.cpp lfm3.cpp: cur = add(cur, rms_norm(ffn_out, ffn_post_norm))).
    // The fused down+residual kernels compute down + residual directly and
    // cannot express that ordering, so any model with a post-FFN norm must use
    // the generic path. Without this guard the fused path silently skips the
    // post-norm every decode step, corrupting K-quant models layer by layer
    // (fine on archs without post norms, where the fused slot was introduced).
    if (lw.post_ffn_norm())
        return false;
    auto w2_dtype = lw.w2()->dtype();
    if (dev == DeviceType::CUDA && seq_len == 1) {
        return w2_dtype == DataType::Q3_K || w2_dtype == DataType::Q4_0 ||
               w2_dtype == DataType::Q4_1 || w2_dtype == DataType::Q4_K ||
               w2_dtype == DataType::Q5_K ||
               w2_dtype == DataType::Q6_K ||
               (w2_dtype == DataType::PTQ1_0 &&
                std::getenv("FORGE_NO_FUSED_PTQ1_FFN_DOWN") == nullptr);
    }
    if (dev == DeviceType::CPU && seq_len == 1) {
        return w2_dtype == DataType::Q4_0 || w2_dtype == DataType::Q4_1 ||
               w2_dtype == DataType::Q4_K || w2_dtype == DataType::Q5_K ||
               w2_dtype == DataType::Q6_K || w2_dtype == DataType::Q2_K ||
               w2_dtype == DataType::Q3_K || w2_dtype == DataType::IQ4_XS;
    }
    return false;
}

TensorPtr FfnExecutor::apply(const TensorPtr& x, const TensorPtr& residual, const ModelConfig& cfg,
                             const LayerWeights& lw, int seq_len, DeviceType dev) {
    switch (cfg.ffn_type) {
    case FFNType::SiLUGated: {
        TensorPtr ffn_mid;
        {
            PERF_SCOPE("layer/ffn_up");
            // Fused CUDA Q4_0 gate+up
            if (dev == DeviceType::CUDA && lw.w1()->dtype() == DataType::Q4_0 &&
                lw.w3()->dtype() == DataType::Q4_0) {
                ffn_mid = ops::ffn_up_fused(x, lw.w1(), lw.w3(), cfg.intermediate_dim);
            }
            // Fused CUDA Q8_0 gate+up (decode shared Q8_1; prefill llama-style
            // fused MMQ with GLU epilogue).
            else if (dev == DeviceType::CUDA && lw.w1() && lw.w3() &&
                     lw.w1()->dtype() == DataType::Q8_0 && lw.w3()->dtype() == DataType::Q8_0 &&
                     !std::getenv("FORGE_NO_FUSED_Q8_0_FFN_UP")) {
                ffn_mid = ops::ffn_up_fused(x, lw.w1(), lw.w3(), cfg.intermediate_dim);
            }
            // Fused CUDA Q3_K gate+up (shared Q8_1 quantization of x)
            else if (dev == DeviceType::CUDA && seq_len == 1 &&
                     lw.w1()->dtype() == DataType::Q3_K && lw.w3()->dtype() == DataType::Q3_K) {
                ffn_mid = ops::ffn_up_fused(x, lw.w1(), lw.w3(), cfg.intermediate_dim);
            }
            // Fused CUDA Q5_K gate+up (shared x read)
            else if (dev == DeviceType::CUDA && seq_len == 1 &&
                     lw.w1()->dtype() == DataType::Q5_K && lw.w3()->dtype() == DataType::Q5_K) {
                ffn_mid = ops::ffn_up_fused(x, lw.w1(), lw.w3(), cfg.intermediate_dim);
            }
            // Fused CUDA Q4_K gate+up (shared Q8_1 quantization of x)
            else if (dev == DeviceType::CUDA && seq_len == 1 &&
                     lw.w1()->dtype() == DataType::Q4_K && lw.w3()->dtype() == DataType::Q4_K) {
                ffn_mid = ops::ffn_up_fused(x, lw.w1(), lw.w3(), cfg.intermediate_dim);
            }
            // Fused CUDA Q3_K gate + Q4_K up (mixed quantization, shared Q8_1)
            else if (dev == DeviceType::CUDA && seq_len == 1 &&
                     lw.w1()->dtype() == DataType::Q3_K && lw.w3()->dtype() == DataType::Q4_K) {
                ffn_mid = ops::ffn_up_fused(x, lw.w1(), lw.w3(), cfg.intermediate_dim);
            }
            // Fused CUDA Q2_K gate+up (shared Q8_1 + dp4a)
            else if (dev == DeviceType::CUDA && seq_len == 1 &&
                     lw.w1()->dtype() == DataType::Q2_K && lw.w3()->dtype() == DataType::Q2_K) {
                ffn_mid = ops::ffn_up_fused(x, lw.w1(), lw.w3(), cfg.intermediate_dim);
            }
            // Fused CUDA PTQ1_0 gate+up (shared WHT + Q8_1)
            else if (dev == DeviceType::CUDA && seq_len == 1 &&
                     lw.w1()->dtype() == DataType::PTQ1_0 && lw.w3()->dtype() == DataType::PTQ1_0 &&
                     !std::getenv("FORGE_NO_FUSED_PTQ1_FFN_UP")) {
                ffn_mid = ops::ffn_up_fused(x, lw.w1(), lw.w3(), cfg.intermediate_dim);
            }
            // Fused CPU Q4_0 gate+up
            else if (dev == DeviceType::CPU && seq_len == 1 && lw.w1() && lw.w3() &&
                     lw.w1()->dtype() == DataType::Q4_0 && lw.w3()->dtype() == DataType::Q4_0) {
                ffn_mid = ops::matmul_transB_fused_ffn_up_q4_0(x, lw.w1(), lw.w3());
            }
            // CPU Q4_K fused gate+up via repacked 8x8 kernel: one Q8_K
            // activation quantization + one thread region for both
            // weight matrices. OLALA_NO... -> A/B toggle.
            else if (dev == DeviceType::CPU && seq_len == 1 && lw.w1() && lw.w3() &&
                     lw.w1()->dtype() == DataType::Q4_K && lw.w3()->dtype() == DataType::Q4_K &&
                     !std::getenv("FORGE_NO_FUSED_Q4K_FFN_UP")) {
                auto fused = ops::matmul_transB_fused_ffn_up_q4_k_repacked(x, lw.w1(), lw.w3());
                if (fused)
                    ffn_mid = fused;
            }
            // Fused CPU Q5_K gate+up
            else if (dev == DeviceType::CPU && seq_len == 1 && lw.w1() && lw.w3() &&
                     lw.w1()->dtype() == DataType::Q5_K && lw.w3()->dtype() == DataType::Q5_K) {
                ffn_mid = ops::matmul_transB_fused_ffn_up_q5_k(x, lw.w1(), lw.w3());
            }
            // Fused CPU Q3_K gate+up
            else if (dev == DeviceType::CPU && seq_len == 1 && lw.w1() && lw.w3() &&
                     lw.w1()->dtype() == DataType::Q3_K && lw.w3()->dtype() == DataType::Q3_K) {
                ffn_mid = ops::matmul_transB_fused_ffn_up_q3_k(x, lw.w1(), lw.w3());
            }
            // Fused CPU Q2_K gate+up
            else if (dev == DeviceType::CPU && seq_len == 1 && lw.w1() && lw.w3() &&
                     lw.w1()->dtype() == DataType::Q2_K && lw.w3()->dtype() == DataType::Q2_K) {
                ffn_mid = ops::matmul_transB_fused_ffn_up_q2_k(x, lw.w1(), lw.w3());
            }
            // Fused CPU IQ4_XS gate+up
            else if (dev == DeviceType::CPU && seq_len == 1 && lw.w1() && lw.w3() &&
                     lw.w1()->dtype() == DataType::IQ4_XS && lw.w3()->dtype() == DataType::IQ4_XS) {
                ffn_mid = ops::matmul_transB_fused_ffn_up_iq4_xs(x, lw.w1(), lw.w3());
            }
            // Fused CPU IQ3_S gate+up
            else if (dev == DeviceType::CPU && seq_len == 1 && lw.w1() && lw.w3() &&
                     lw.w1()->dtype() == DataType::IQ3_S && lw.w3()->dtype() == DataType::IQ3_S) {
                ffn_mid = ops::matmul_transB_fused_ffn_up_iq3_s(x, lw.w1(), lw.w3());
            }
            // Fused CPU IQ2_S gate+up. Re-profiled after relinking the CLI:
            // Muse-Glimmer-30B ffn_up drops from 1570 ms to 1450 ms and
            // total decode from 264.8 to 260.7 ms/token. The earlier
            // "regression" came from a stale CLI binary that still had
            // the first, unguarded dispatch. Keep only an A/B opt-out.
            else if (dev == DeviceType::CPU && seq_len == 1 && lw.w1() && lw.w3() &&
                     lw.w1()->dtype() == DataType::IQ2_S && lw.w3()->dtype() == DataType::IQ2_S &&
                     !std::getenv("FORGE_NO_FUSED_IQ2S_FFN_UP")) {
                ffn_mid = ops::matmul_transB_fused_ffn_up_iq2_s(x, lw.w1(), lw.w3());
            }
            // Fallback: two plain matmul_transB calls (repacked 8x8 GEMV).
            if (!ffn_mid) {
                TensorPtr gate, up;
                {
                    SyncScopeTimer t("ffn/gate_proj");
                    gate = ops::matmul_transB(x, lw.w1());
                }
                {
                    SyncScopeTimer t("ffn/up_proj");
                    up = ops::matmul_transB(x, lw.w3());
                }
                {
                    SyncScopeTimer t("ffn/silu_mul");
                    ffn_mid = ops::silu_multiply(gate, up);
                }
            }
        }

        TensorPtr ffn_out;
        {
            PERF_SCOPE("layer/ffn_down");
            // Fused down_proj + residual add for decode (M=1). Only valid
            // when the model has NO post-FFN norm: sandwich-norm models
            // normalize the FFN output before the residual add, which the
            // fused kernels cannot express (see residual_fused()).
            const bool fused_down_ok = !lw.post_ffn_norm();
            if (dev == DeviceType::CUDA && seq_len == 1 && fused_down_ok) {
                int K_down = static_cast<int>(lw.w2()->shape()[1]);
                int N_down = static_cast<int>(lw.w2()->shape()[0]);
                ffn_out = std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{1, N_down},
                                                   DeviceType::CUDA);
#ifdef USE_CUDA
                auto w2_dtype = lw.w2()->dtype();
                if (w2_dtype == DataType::Q4_0) {
                    // Q8_1+dp4a tiled kernel (already used by the graph path)
                    // replaces the scalar FP32 q4_unpack kernel. ~2-3x faster
                    // on decode because one dp4a does 4 MACs and loads coalesce.
                    // FORGE_NO_DP4A_FFN_DOWN restores the scalar path for A/B.
                    if (std::getenv("FORGE_NO_DP4A_FFN_DOWN") == nullptr) {
                        cuda::launch_ffn_down_fused_q4_0_q8_1(
                            static_cast<const float*>(ffn_mid->data()), lw.w2()->data(),
                            static_cast<const float*>(residual->data()),
                            static_cast<float*>(ffn_out->data()), K_down, N_down);
                    } else {
                        cuda::launch_ffn_down_fused_q4_0(
                            static_cast<const float*>(ffn_mid->data()), lw.w2()->data(),
                            static_cast<const float*>(residual->data()),
                            static_cast<float*>(ffn_out->data()), K_down, N_down);
                    }
                } else if (w2_dtype == DataType::Q4_1) {
                    cuda::launch_ffn_down_fused_q4_1_q8_1(
                        static_cast<const float*>(ffn_mid->data()), lw.w2()->data(),
                        static_cast<const float*>(residual->data()),
                        static_cast<float*>(ffn_out->data()), K_down, N_down);
                } else if (w2_dtype == DataType::Q4_K) {
                    cuda::launch_ffn_down_fused_q4_k_q8_1(
                        static_cast<const float*>(ffn_mid->data()), lw.w2()->data(),
                        static_cast<const float*>(residual->data()),
                        static_cast<float*>(ffn_out->data()), K_down, N_down);
                } else if (w2_dtype == DataType::Q5_K) {
                    cuda::launch_ffn_down_fused_q5_k(
                        static_cast<const float*>(ffn_mid->data()), lw.w2()->data(),
                        static_cast<const float*>(residual->data()),
                        static_cast<float*>(ffn_out->data()), K_down, N_down);
                } else if (w2_dtype == DataType::Q3_K) {
                    cuda::launch_ffn_down_fused_q3_k(
                        static_cast<const float*>(ffn_mid->data()), lw.w2()->data(),
                        static_cast<const float*>(residual->data()),
                        static_cast<float*>(ffn_out->data()), K_down, N_down);
                } else if (w2_dtype == DataType::Q6_K) {
                    cuda::launch_ffn_down_fused_q6_k(
                        static_cast<const float*>(ffn_mid->data()), lw.w2()->data(),
                        static_cast<const float*>(residual->data()),
                        static_cast<float*>(ffn_out->data()), K_down, N_down);
                } else if (w2_dtype == DataType::PTQ1_0 &&
                           !std::getenv("FORGE_NO_FUSED_PTQ1_FFN_DOWN")) {
                    cuda::launch_ffn_down_fused_ptq1_0(
                        static_cast<const float*>(ffn_mid->data()), lw.w2()->data(),
                        static_cast<const float*>(residual->data()),
                        static_cast<float*>(ffn_out->data()), K_down, N_down);
                } else {
                    ffn_out = ops::matmul_transB(ffn_mid, lw.w2());
                }
#endif
            } else if (dev == DeviceType::CPU && seq_len == 1 && lw.w2() &&
                       lw.w2()->dtype() == DataType::IQ3_XXS &&
                       !std::getenv("FORGE_NO_FUSED_IQ3XXS_FFN_DOWN")) {
                // Muse-Glimmer is sandwich-norm: norm the raw FFN output
                // before adding the residual. Non-sandwich models use the
                // plain fused down + residual variant.
                if (lw.post_ffn_norm()) {
                    ffn_out = ops::matmul_transB_fused_ffn_down_postnorm_residual_iq3_xxs(
                        ffn_mid, lw.w2(), residual, lw.post_ffn_norm(), cfg.rms_norm_eps);
                } else {
                    ffn_out = ops::matmul_transB_fused_ffn_down_residual_iq3_xxs(ffn_mid, lw.w2(),
                                                                                 residual);
                }
            } else if (dev == DeviceType::CPU && seq_len == 1 && fused_down_ok &&
                       lw.w2()->dtype() == DataType::Q4_0) {
                ffn_out =
                    ops::matmul_transB_fused_ffn_down_residual_q4_0(ffn_mid, lw.w2(), residual);
            } else if (dev == DeviceType::CPU && seq_len == 1 && fused_down_ok &&
                       lw.w2()->dtype() == DataType::Q4_1) {
                ffn_out =
                    ops::matmul_transB_fused_ffn_down_residual_q4_1(ffn_mid, lw.w2(), residual);
            } else if (dev == DeviceType::CPU && seq_len == 1 && fused_down_ok &&
                       lw.w2()->dtype() == DataType::Q6_K) {
                ffn_out =
                    ops::matmul_transB_fused_ffn_down_residual_q6_k(ffn_mid, lw.w2(), residual);
            } else if (dev == DeviceType::CPU && seq_len == 1 && fused_down_ok &&
                       lw.w2()->dtype() == DataType::Q4_K) {
                ffn_out =
                    ops::matmul_transB_fused_ffn_down_residual_q4_k(ffn_mid, lw.w2(), residual);
            } else if (dev == DeviceType::CPU && seq_len == 1 && fused_down_ok &&
                       lw.w2()->dtype() == DataType::Q5_K) {
                ffn_out =
                    ops::matmul_transB_fused_ffn_down_residual_q5_k(ffn_mid, lw.w2(), residual);
            } else if (dev == DeviceType::CPU && seq_len == 1 && fused_down_ok &&
                       lw.w2()->dtype() == DataType::Q2_K) {
                ffn_out =
                    ops::matmul_transB_fused_ffn_down_residual_q2_k(ffn_mid, lw.w2(), residual);
            } else if (dev == DeviceType::CPU && seq_len == 1 && fused_down_ok &&
                       lw.w2()->dtype() == DataType::Q3_K) {
                ffn_out =
                    ops::matmul_transB_fused_ffn_down_residual_q3_k(ffn_mid, lw.w2(), residual);
            } else if (dev == DeviceType::CPU && seq_len == 1 && fused_down_ok &&
                       lw.w2()->dtype() == DataType::IQ4_XS) {
                ffn_out =
                    ops::matmul_transB_fused_ffn_down_residual_iq4_xs(ffn_mid, lw.w2(), residual);
            } else {
#ifdef USE_CUDA
                // Prefill Q4_0 down_proj with FP16 accumulate (A/B opt-in).
                const bool fp16_down =
                    dev == DeviceType::CUDA && seq_len > 1 && lw.w2() &&
                    lw.w2()->dtype() == DataType::Q4_0 && std::getenv("FORGE_FFN_FP16_ACC");
                if (fp16_down) {
                    auto tmp = std::make_shared<Tensor>(
                        DataType::FP32,
                        std::vector<int64_t>{ffn_mid->shape()[0], lw.w2()->shape()[0]},
                        DeviceType::CUDA);
                    if (cuda::launch_ffn_down_fp16_acc16(
                            static_cast<const float*>(ffn_mid->data()), lw.w2()->data(),
                            static_cast<float*>(tmp->data()),
                            static_cast<int>(ffn_mid->shape()[0]),
                            static_cast<int>(lw.w2()->shape()[1]),
                            static_cast<int>(lw.w2()->shape()[0]), 0)) {
                        ffn_out = tmp;
                    }
                }
                if (!ffn_out)
#endif
                    ffn_out = ops::matmul_transB(ffn_mid, lw.w2());
            }
        }
        return ffn_out;
    }

    case FFNType::GeGLU: {
        auto gate = ops::matmul_transB(x, lw.w1());
        auto up = ops::matmul_transB(x, lw.w3());
        auto gated = ops::gelu_multiply(gate, up);
        return ops::matmul_transB(gated, lw.w2());
    }

    case FFNType::SimpleGELU: {
        auto up = ops::matmul_transB(x, lw.w3());
        auto activated = ops::gelu(up);
        return ops::matmul_transB(activated, lw.w2());
    }

    case FFNType::MoE:
        // MoE is not handled here; the architectures served by GenericEngine
        // (Llama/Gemma/Gemma2/Falcon) never use it.
        throw std::runtime_error("FfnExecutor: MoE FFN not supported; use Gemma4Engine");

    default:
        throw std::runtime_error("FfnExecutor: unknown FFN type");
    }
}

}  // namespace forge
