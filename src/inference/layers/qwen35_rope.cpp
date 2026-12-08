#include "forge/inference/layers/qwen35_rope.h"

#include <cmath>

#include "cpu/common/thread_pool.h"

namespace forge {

int Qwen35Rope::rot_dim(const ModelConfig& cfg) {
    // 显式 rope_dimension_count 优先 (partial rope / mrope); 0 时回退全头维。
    if (cfg.rope_dimension_count > 0)
        return cfg.rope_dimension_count;
    return cfg.head_dim;
}

void Qwen35Rope::apply_cpu(const float* q_data, const float* k_data, float* q_out, float* k_out,
                           int seq_len, int num_heads, int num_kv_heads, int head_dim, int n_rot,
                           int64_t start_pos, float theta) {
    int half_rot = n_rot / 2;
    float theta_scale = 1.0f / theta;

    int q_stride = num_heads * head_dim;
    int k_stride = num_kv_heads * head_dim;

    cpu::parallel_for(seq_len, [&](int s) {
        int64_t pos = start_pos + s;

        for (int h = 0; h < num_heads; ++h) {
            const float* q_src = q_data + s * q_stride + h * head_dim;
            float* q_dst = q_out + s * q_stride + h * head_dim;

            for (int d = 0; d < half_rot; ++d) {
                float freq = std::pow(theta_scale, 2.0f * d / n_rot);
                float angle = pos * freq;
                float cos_a = std::cos(angle);
                float sin_a = std::sin(angle);

                float x0 = q_src[d];
                float x1 = q_src[d + half_rot];

                q_dst[d] = x0 * cos_a - x1 * sin_a;
                q_dst[d + half_rot] = x0 * sin_a + x1 * cos_a;
            }

            for (int d = n_rot; d < head_dim; ++d) {
                q_dst[d] = q_src[d];
            }
        }

        for (int h = 0; h < num_kv_heads; ++h) {
            const float* k_src = k_data + s * k_stride + h * head_dim;
            float* k_dst = k_out + s * k_stride + h * head_dim;

            for (int d = 0; d < half_rot; ++d) {
                float freq = std::pow(theta_scale, 2.0f * d / n_rot);
                float angle = pos * freq;
                float cos_a = std::cos(angle);
                float sin_a = std::sin(angle);

                float x0 = k_src[d];
                float x1 = k_src[d + half_rot];

                k_dst[d] = x0 * cos_a - x1 * sin_a;
                k_dst[d + half_rot] = x0 * sin_a + x1 * cos_a;
            }

            for (int d = n_rot; d < head_dim; ++d) {
                k_dst[d] = k_src[d];
            }
        }
    });
}

void Qwen35Rope::apply_yarn_cpu(const float* q_data, const float* k_data, float* q_out,
                                float* k_out, int seq_len, int num_heads, int num_kv_heads,
                                int head_dim, int n_rot, int64_t start_pos, float theta,
                                const float* pair_scale, float mscale) {
    const int half_rot = n_rot / 2;
    const float theta_scale = 1.0f / theta;
    const int q_stride = num_heads * head_dim;
    const int k_stride = num_kv_heads * head_dim;

    cpu::parallel_for(seq_len, [&](int s) {
        const int64_t pos = start_pos + s;
        for (int h = 0; h < num_heads; ++h) {
            const float* qs = q_data + s * q_stride + h * head_dim;
            float* qd = q_out + s * q_stride + h * head_dim;
            for (int d = 0; d < half_rot; ++d) {
                const float freq = std::pow(theta_scale, 2.0f * d / n_rot) * pair_scale[d];
                const float angle = pos * freq;
                const float c = std::cos(angle) * mscale, sn = std::sin(angle) * mscale;
                const float x0 = qs[d], x1 = qs[d + half_rot];
                qd[d] = x0 * c - x1 * sn;
                qd[d + half_rot] = x0 * sn + x1 * c;
            }
            for (int d = n_rot; d < head_dim; ++d)
                qd[d] = qs[d];
        }
        for (int h = 0; h < num_kv_heads; ++h) {
            const float* ks = k_data + s * k_stride + h * head_dim;
            float* kd = k_out + s * k_stride + h * head_dim;
            for (int d = 0; d < half_rot; ++d) {
                const float freq = std::pow(theta_scale, 2.0f * d / n_rot) * pair_scale[d];
                const float angle = pos * freq;
                const float c = std::cos(angle) * mscale, sn = std::sin(angle) * mscale;
                const float x0 = ks[d], x1 = ks[d + half_rot];
                kd[d] = x0 * c - x1 * sn;
                kd[d + half_rot] = x0 * sn + x1 * c;
            }
            for (int d = n_rot; d < head_dim; ++d)
                kd[d] = ks[d];
        }
    });
}

}  // namespace forge
