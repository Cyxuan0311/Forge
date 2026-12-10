#include "forge/inference/layers/moe_cpu_fused_dispatch.h"

#include <cstdlib>
#include <memory>
#include <vector>

#include "forge/operator_matmul.h"

namespace forge {
namespace moe_cpu_dispatch {

TensorPtr expert_view_2d(const TensorPtr& w3d, int e) {
    if (!w3d)
        return nullptr;
    const auto& shp = w3d->shape();
    if (shp.size() < 3)
        return w3d;
    if (e < 0 || e >= shp[0])
        return nullptr;
    auto slice = w3d->slice(0, e, e + 1);
    return std::make_shared<Tensor>(Tensor::from_buffer(
        slice.data(), w3d->dtype(), std::vector<int64_t>{shp[1], shp[2]}, w3d->device(),
        /*own=*/false));
}

TensorPtr fused_expert_gate_up(const TensorPtr& token, const TensorPtr& gate_w,
                               const TensorPtr& up_w) {
    if (!gate_w || !up_w || gate_w->dtype() != up_w->dtype())
        return nullptr;
    if (token->device() != DeviceType::CPU || token->shape()[0] != 1)
        return nullptr;
    auto disabled = [](const char* name) { return std::getenv(name) != nullptr; };
    switch (gate_w->dtype()) {
    case DataType::IQ3_S:
        if (!disabled("FORGE_NO_IQ3S_MOE_FUSED"))
            return ops::matmul_transB_fused_ffn_up_iq3_s(token, gate_w, up_w);
        break;
    case DataType::IQ2_S:
        if (!disabled("FORGE_NO_IQ2S_MOE_FUSED"))
            return ops::matmul_transB_fused_ffn_up_iq2_s(token, gate_w, up_w);
        break;
    case DataType::IQ2_XS:
        if (!disabled("FORGE_NO_IQ2XS_MOE_FUSED"))
            return ops::matmul_transB_fused_ffn_up_iq2_xs(token, gate_w, up_w);
        break;
    case DataType::IQ2_XXS:
        if (!disabled("FORGE_NO_IQ2XXS_MOE_FUSED"))
            return ops::matmul_transB_fused_ffn_up_iq2_xxs(token, gate_w, up_w);
        break;
    case DataType::IQ4_XS:
        if (!disabled("FORGE_NO_IQ4XS_MOE_FUSED"))
            return ops::matmul_transB_fused_ffn_up_iq4_xs(token, gate_w, up_w);
        break;
    default:
        break;
    }
    return nullptr;
}

bool add_scaled_expert_down(DataType dt, const float* x, const uint8_t* w, float* out, int K, int N,
                            float scale) {
    auto disabled = [](const char* name) { return std::getenv(name) != nullptr; };
    switch (dt) {
    case DataType::IQ3_S:
        if (!disabled("FORGE_NO_IQ3S_DOWN_ADD"))
            return ops::matmul_transB_add_scaled_iq3_s(x, w, out, K, N, scale);
        break;
    case DataType::IQ2_S:
        if (!disabled("FORGE_NO_IQ2S_DOWN_ADD"))
            return ops::matmul_transB_add_scaled_iq2_s(x, w, out, K, N, scale);
        break;
    case DataType::IQ2_XS:
        if (!disabled("FORGE_NO_IQ2XS_DOWN_ADD"))
            return ops::matmul_transB_add_scaled_iq2_xs(x, w, out, K, N, scale);
        break;
    case DataType::IQ2_XXS:
        if (!disabled("FORGE_NO_IQ2XXS_DOWN_ADD"))
            return ops::matmul_transB_add_scaled_iq2_xxs(x, w, out, K, N, scale);
        break;
    default:
        break;
    }
    return false;
}

bool batch_fused_gate_up(DataType dt, const float* x, int K, const uint8_t* const* gate_ws,
                         const uint8_t* const* up_ws, float* out, int E, int N) {
    auto disabled = [](const char* name) { return std::getenv(name) != nullptr; };
    switch (dt) {
    case DataType::IQ3_S:
        if (!disabled("FORGE_NO_IQ3S_MOE_BATCH"))
            return ops::matmul_transB_fused_ffn_up_batch_iq3_s(x, K, gate_ws, up_ws, out, E, N);
        break;
    case DataType::IQ2_S:
        if (!disabled("FORGE_NO_IQ2S_MOE_BATCH"))
            return ops::matmul_transB_fused_ffn_up_batch_iq2_s(x, K, gate_ws, up_ws, out, E, N);
        break;
    case DataType::IQ2_XS:
        if (!disabled("FORGE_NO_IQ2XS_MOE_BATCH"))
            return ops::matmul_transB_fused_ffn_up_batch_iq2_xs(x, K, gate_ws, up_ws, out, E, N);
        break;
    case DataType::IQ2_XXS:
        if (!disabled("FORGE_NO_IQ2XXS_MOE_BATCH"))
            return ops::matmul_transB_fused_ffn_up_batch_iq2_xxs(x, K, gate_ws, up_ws, out, E, N);
        break;
    default:
        break;
    }
    return false;
}

bool batch_add_scaled_expert_down(DataType dt, const float* const* xs, const uint8_t* const* ws,
                                  const float* scales, float* partial, int E, int K, int N) {
    auto disabled = [](const char* name) { return std::getenv(name) != nullptr; };
    switch (dt) {
    case DataType::IQ3_S:
        if (!disabled("FORGE_NO_IQ3S_DOWN_BATCH") && std::getenv("FORGE_IQ3S_DOWN_BATCH"))
            return ops::matmul_transB_add_scaled_batch_iq3_s(xs, ws, scales, partial, E, K, N);
        break;
    case DataType::IQ2_S:
        if (!disabled("FORGE_NO_IQ2S_DOWN_BATCH"))
            return ops::matmul_transB_add_scaled_batch_iq2_s(xs, ws, scales, partial, E, K, N);
        break;
    case DataType::IQ2_XS:
        if (!disabled("FORGE_NO_IQ2XS_DOWN_BATCH") && std::getenv("FORGE_IQ2XS_DOWN_BATCH"))
            return ops::matmul_transB_add_scaled_batch_iq2_xs(xs, ws, scales, partial, E, K, N);
        break;
    case DataType::IQ2_XXS:
        if (!disabled("FORGE_NO_IQ2XXS_DOWN_BATCH"))
            return ops::matmul_transB_add_scaled_batch_iq2_xxs(xs, ws, scales, partial, E, K, N);
        break;
    default:
        break;
    }
    return false;
}

}  // namespace moe_cpu_dispatch
}  // namespace forge
