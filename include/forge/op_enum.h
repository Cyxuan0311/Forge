#pragma once

#include <cstdint>
#include <string>

namespace forge {

enum class OpType : uint32_t {
    NONE = 0,

    // Shape / data movement
    VIEW,
    PERMUTE,
    RESHAPE,
    TRANSPOSE,
    GET_ROWS,
    CPY,
    CONT,
    REPEAT,
    CONCAT,
    PAD,

    // Unary element-wise
    SILU,
    GELU,
    GELU_TANH,
    GELU_MUL,            // out[i] = gelu(gate[i]) * up[i] (exact-erf); contiguous up
    GELU_MUL_PER_LAYER,  // out[s][d] = gelu(gate[s][d]) * ple[(ro+s)*n_per*n_layer + layer*d + d];
                         // Gemma4 per-layer emb gate (strided ple, device row-offset)
    RELU,
    NEG,
    SQR,
    SQRT,
    EXP,
    LOG,

    // Binary element-wise
    ADD,
    SUB,
    MUL,
    DIV,
    SCALE,

    // ADD_BIAS: broadcast a 1-D bias [N] over the rows of [M, N]. Graph-safe
    // (no sync, no alloc) so norm/output biases keep decode graphs
    // capture-eligible. Plain ADD treats a [N] bias as a flat [M*N] add and is
    // wrong for [M,N] + [N], hence the dedicated op.
    ADD_BIAS,

    // Normalization
    RMS_NORM,
    LAYER_NORM,
    GROUP_NORM,

    // Matrix multiply
    MUL_MAT,
    MUL_MAT_TRANSB,
    GEMV_PAIR,       // inputs{x, w1, w2} -> [M, N1+N2] (two projections, one quantization)
    SPLIT_PAIR_HALF, // inputs{combined} -> one [M, len] half; params{offset, len}
    MUL_MAT_ID,
    OUT_PROD,

    // Attention
    SOFT_MAX,
    SOFT_MAX_MASKED,
    FLASH_ATTN_EXT,
    FLASH_ATTN_GQA,

    // Position encoding
    ROPE,
    ROPE_MROPE,    // multi-segment MRoPE (Qwen3-VL): head_dim split into t/h/w sections
    ROPE_LFM3,     // LFM3 proportional RoPE: Gemma4 kernel math (q_scale 1.0) with an
                   // optional per-dim freq-factor divisor (rope_freqs); nullptr => full
                   // rotation (used by SWA layers with rope_theta_swa).
    ROPE_GEMMA4,   // Gemma4 proportional RoPE: same kernel math as ROPE_LFM3 but the
                   // Q side gets the sqrt(head_dim) prescale (K side 1.0), which LFM3
                   // deliberately does not apply. Single-sided (is_q in params[0]).
    ROPE_PARTIAL,  // Spark-X2.5 split-half partial RoPE: rotate dims [0,n_rot) as
                   // split-half pairs, pass [n_rot,head_dim); n_rot/theta baked per
                   // layer; single-sided (num_heads in params[0] selects q or k).

    // Embedding
    EMBEDDING,

    // Reduction
    SUM,
    MEAN,
    ARGMAX,

    // GLU variants
    GLU,

    // KV cache operations
    CPY_K,
    CPY_V,
    GET_K,
    GET_V,
    RING_GATHER,  // ring-buffer store -> logical order [window, kv_dim] (SWA)

    // Shared-x GEMV quantization (effect-only node: fills the SharedXSlot the
    // following q/k/v GEMVs consume via gemv_take_x_q8; dst is unused)
    SHARED_X_QUANT,

    // Fused FFN primitives (graph-typed alternatives to closure nodes)
    FFN_UP_FUSED,    // inputs{norm, w1, w3} -> silu(x@w1) * (x@w3), shape [M, inter]
    FFN_DOWN_FUSED,  // inputs{mid, residual} -> residual + mid@w2 (dequantizing w2)
    OUTPUT_PROJ,     // inputs{norm, out_w} -> final lm_head projection

    // Qwen3.5 full-attention primitives (typed alternatives to the monolithic
    // full_attn closure so decode graphs stay capture-eligible)
    SPLIT_Q,           // inputs{q_full [M, 2*q_dim]} -> q [M, q_dim] (per-head first half)
    SPLIT_Q_GATE,      // inputs{q_full [M, 2*q_dim]} -> gate [M, q_dim] (per-head second half)
    QK_NORM,           // inputs{x [M*heads, head_dim], w} -> per-head RMS norm, shape preserved
    SIGMOID_MUL,       // inputs{gate, x} -> x * sigmoid(gate), shape of x (element-wise)
    SIGMOID_MUL_HEAD,  // LFM3 per-head gate: inputs{gate [M,n_head], x [M,n_head*head_dim]}
                       // -> x[s,h*head_dim+d] *= sigmoid(gate[s,h]); shape of x.

    // Qwen3.5 linear-attention (Gated Delta Net) primitives — typed alternative
    // to the monolithic linear_attn closure. CUDA-only dst kernels; the builder
    // keeps the closure on CPU. Persistent conv/ssm state pointers are baked
    // into params (stable per seq_id; the graph is invalidated on seq change).
    SSM_PREPROCESS,       // inputs{alpha, beta} + dt_bias/ssm_a -> gate|beta, part param
    SSM_CONV1D,           // inputs{x} + conv_w/conv_state -> y [M, conv_channels]
    SSM_SILU_SPLIT,       // inputs{conv_out} -> q|k|v slice, part param
    SSM_L2NORM,           // inputs{x} -> per-head L2 norm, shape preserved
    // Decode-only effect node: preprocess + conv1d + silu_split + l2norm in one
    // launch. Multi-output scratch tensors are graph inputs baked into the node;
    // the planner gives this node a zero-size dst, so the legacy kernel path is
    // used without any allocation during capture.
    SSM_PROLOGUE_FUSED,
    SSM_GATED_DELTA_NET,  // inputs{q,k,v,gate,beta} + ssm_state -> [M, value_dim]
    SSM_GATED_NORM,       // inputs{delta, z} + norm_w -> gated RMS norm, shape preserved
    // Decode-only fused GDN + gated norm: inputs{q,k,v,gate,beta,z,norm_w} +
    // ssm_state -> final normalized [M, value_dim] in one launch.
    SSM_GDN_GATED_NORM_FUSED,

    // LFM2/LFM3 shortconv: in_proj emits "b|c|x" packed rows [M, 3H]; this op
    // yields one [M, H] part. params[0]: 0 -> bx = b ⊙ x, 1 -> gate = c.
    LFM_BCX_SPLIT,

    // Phimoe typed MoE (all-device grouped path, capture-safe). All four share
    // the param layout: [0]=seq_len [1]=n_expert_used [2]=n_expert [3]=K [4]=N.
    //   MOE_ROUTER  {logits [M, n_expert]} -> INT32 [2*M*k + M*e]:
    //               [0, M*k) expert indices, [M*k, 2*M*k) weights (float bits),
    //               tail = softmax scratch (transient).
    //   MOE_GATEUP  {x, gate3d, up3d, router} -> FP32 [2*M*k*N]: gate | up.
    //   MOE_SILU_MUL{gateup}                -> FP32 [M*k*N]: silu(gate) ⊙ up.
    //   MOE_DOWN    {gated, down3d, router} -> FP32 [M, N] (slot-order weighted sum).
    MOE_ROUTER,
    MOE_GATEUP,
    MOE_SILU_MUL,
    MOE_DOWN,

    // Fused SiLU gate: {gate, up} -> silu(gate) * up. Unlike SILU + MUL this
    // calls the single fused launcher ops::silu_multiply uses, so a typed graph
    // stays bit-identical to the imperative FFN path.
    SILU_MUL,

    // BailingMoE3 (Ling 3.0) stateful kernel groups, lifted out of the
    // whole-layer closure. Each dst kernel calls an engine stage method that
    // is ALSO used by the imperative path, so both run the same code.
    // CUDA only. Deliberately NOT in CudaGraphRunner's safe-op whitelist:
    // the underlying launchers target the legacy stream and use host-side
    // scratch/history, so these graphs stay in eager (non-captured) mode.
    BM3_MLA_ATTN,  // {q_flat, c_cur, gate}             -> [seq, hidden]
    BM3_GDN_CONV,  // {q,k,v,decay,beta,out_gate}       -> [seq, hidden]
    BM3_MOE,       // {ffn_normed, router_logits, shared, x} -> [seq, hidden]

    // Custom / user-defined
    CUSTOM,

    COUNT,
};

inline std::string op_type_name(OpType op) {
    switch (op) {
    case OpType::NONE:
        return "none";
    case OpType::VIEW:
        return "view";
    case OpType::PERMUTE:
        return "permute";
    case OpType::RESHAPE:
        return "reshape";
    case OpType::TRANSPOSE:
        return "transpose";
    case OpType::GET_ROWS:
        return "get_rows";
    case OpType::CPY:
        return "cpy";
    case OpType::CONT:
        return "cont";
    case OpType::REPEAT:
        return "repeat";
    case OpType::CONCAT:
        return "concat";
    case OpType::PAD:
        return "pad";
    case OpType::SILU:
        return "silu";
    case OpType::GELU:
        return "gelu";
    case OpType::GELU_TANH:
        return "gelu_tanh";
    case OpType::GELU_MUL:
        return "gelu_mul";
    case OpType::GELU_MUL_PER_LAYER:
        return "gelu_mul_per_layer";
    case OpType::RELU:
        return "relu";
    case OpType::NEG:
        return "neg";
    case OpType::SQR:
        return "sqr";
    case OpType::SQRT:
        return "sqrt";
    case OpType::EXP:
        return "exp";
    case OpType::LOG:
        return "log";
    case OpType::ADD:
        return "add";
    case OpType::SUB:
        return "sub";
    case OpType::MUL:
        return "mul";
    case OpType::DIV:
        return "div";
    case OpType::SCALE:
        return "scale";
    case OpType::ADD_BIAS:
        return "add_bias";
    case OpType::RMS_NORM:
        return "rms_norm";
    case OpType::LAYER_NORM:
        return "layer_norm";
    case OpType::GROUP_NORM:
        return "group_norm";
    case OpType::MUL_MAT:
        return "mul_mat";
    case OpType::MUL_MAT_TRANSB:
        return "mul_mat_transB";
    case OpType::GEMV_PAIR:
        return "gemv_pair";
    case OpType::SPLIT_PAIR_HALF:
        return "split_pair_half";
    case OpType::MUL_MAT_ID:
        return "mul_mat_id";
    case OpType::OUT_PROD:
        return "out_prod";
    case OpType::SOFT_MAX:
        return "soft_max";
    case OpType::SOFT_MAX_MASKED:
        return "soft_max_masked";
    case OpType::FLASH_ATTN_EXT:
        return "flash_attn_ext";
    case OpType::FLASH_ATTN_GQA:
        return "flash_attn_gqa";
    case OpType::ROPE:
        return "rope";
    case OpType::ROPE_MROPE:
        return "rope_mrope";
    case OpType::ROPE_LFM3:
        return "rope_lfm3";
    case OpType::ROPE_GEMMA4:
        return "rope_gemma4";
    case OpType::ROPE_PARTIAL:
        return "rope_partial";
    case OpType::EMBEDDING:
        return "embedding";
    case OpType::SUM:
        return "sum";
    case OpType::MEAN:
        return "mean";
    case OpType::ARGMAX:
        return "argmax";
    case OpType::GLU:
        return "glu";
    case OpType::CPY_K:
        return "cpy_k";
    case OpType::CPY_V:
        return "cpy_v";
    case OpType::GET_K:
        return "get_k";
    case OpType::GET_V:
        return "get_v";
    case OpType::RING_GATHER:
        return "ring_gather";
    case OpType::SHARED_X_QUANT:
        return "shared_x_quant";
    case OpType::FFN_UP_FUSED:
        return "ffn_up_fused";
    case OpType::FFN_DOWN_FUSED:
        return "ffn_down_fused";
    case OpType::OUTPUT_PROJ:
        return "output_proj";
    case OpType::SPLIT_Q:
        return "split_q";
    case OpType::SPLIT_Q_GATE:
        return "split_q_gate";
    case OpType::QK_NORM:
        return "qk_norm";
    case OpType::SIGMOID_MUL:
        return "sigmoid_mul";
    case OpType::SIGMOID_MUL_HEAD:
        return "sigmoid_mul_head";
    case OpType::SSM_PREPROCESS:
        return "ssm_preprocess";
    case OpType::SSM_CONV1D:
        return "ssm_conv1d";
    case OpType::SSM_SILU_SPLIT:
        return "ssm_silu_split";
    case OpType::SSM_L2NORM:
        return "ssm_l2norm";
    case OpType::SSM_PROLOGUE_FUSED:
        return "ssm_prologue_fused";
    case OpType::SSM_GATED_DELTA_NET:
        return "ssm_gated_delta_net";
    case OpType::SSM_GATED_NORM:
        return "ssm_gated_norm";
    case OpType::SSM_GDN_GATED_NORM_FUSED:
        return "ssm_gdn_gated_norm_fused";
    case OpType::LFM_BCX_SPLIT:
        return "lfm_bcx_split";
    case OpType::MOE_ROUTER:
        return "moe_router";
    case OpType::MOE_GATEUP:
        return "moe_gateup";
    case OpType::MOE_SILU_MUL:
        return "moe_silu_mul";
    case OpType::MOE_DOWN:
        return "moe_down";
    case OpType::SILU_MUL:
        return "silu_mul";
    case OpType::BM3_MLA_ATTN:
        return "bm3_mla_attn";
    case OpType::BM3_GDN_CONV:
        return "bm3_gdn_conv";
    case OpType::BM3_MOE:
        return "bm3_moe";
    case OpType::CUSTOM:
        return "custom";
    case OpType::COUNT:
        return "count";
    }
    return "unknown";
}

}  // namespace forge
