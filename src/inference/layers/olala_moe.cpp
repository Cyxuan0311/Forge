#include "forge/inference/layers/olala_moe.h"

#ifdef USE_CUDA
#include <cuda_runtime.h>
#include "forge/cuda_kernels.h"
#include "forge/cuda_olala.h"
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "cpu/common/thread_pool.h"
#include "forge/inference/tensor_device_utils.h"
#include "forge/operator_matmul.h"
#include "forge/quant_traits.h"

namespace forge {

namespace {
inline float sigmoid_f(float x) { return 1.0f/(1.0f+std::exp(-x)); }

std::vector<float> to_f32_vec(const TensorPtr& t) {
    std::vector<float> v;
    if (!t) return v;
    auto cpu = ensure_cpu(t);
    v.resize(cpu->numel());
    if (cpu->dtype() == DataType::FP32) {
        std::memcpy(v.data(), cpu->data(), cpu->numel()*sizeof(float));
    } else if (cpu->dtype() == DataType::BF16) {
        // BF16 is the high 16 bits of FP32. dequantize_weight leaves BF16
        // untouched, so reading it as FP32 yields NaN -- expand explicitly.
        const uint16_t* b = static_cast<const uint16_t*>(cpu->data());
        v.resize(cpu->numel());
        for (size_t i = 0; i < cpu->numel(); ++i) {
            uint32_t u = (uint32_t)b[i] << 16;
            std::memcpy(&v[i], &u, sizeof(float));
        }
    } else if (cpu->dtype() == DataType::FP16) {
        const uint16_t* h = static_cast<const uint16_t*>(cpu->data());
        v.resize(cpu->numel());
        for (size_t i = 0; i < cpu->numel(); ++i) {
            uint32_t sign=(h[i]>>15)&1, exp=(h[i]>>10)&0x1f, mant=h[i]&0x3ff;
            uint32_t u;
            if (exp==0) u=(sign<<31)|(mant==0?0:0x38800000u)|(mant<<13); // approx subnormal
            else if (exp==31) u=(sign<<31)|0x7f800000u|(mant<<13);
            else u=(sign<<31)|((exp+112)<<23)|(mant<<13);
            std::memcpy(&v[i], &u, sizeof(float));
        }
    } else {
        auto f = ops::dequantize_weight(cpu);
        auto fc = ensure_cpu(f);
        v.resize(fc->numel());
        std::memcpy(v.data(), fc->data(), fc->numel()*sizeof(float));
    }
    return v;
}

// Dequantize an arbitrary-rank quantized tensor by treating the last dim as
// the row length (ggml quantization blocks live along the last/innermost dim).
// ops::dequantize_weight assumes 2D and overflows on the 3D expert tensors.
std::vector<float> to_f32_nd(const TensorPtr& t) {
    std::vector<float> v;
    if (!t) return v;
    auto cpu = ensure_cpu(t);
    if (cpu->dtype() == DataType::FP32) {
        v.resize(cpu->numel());
        std::memcpy(v.data(), cpu->data(), cpu->numel()*sizeof(float));
        return v;
    }
    auto fn = get_dequant_row_fn(cpu->dtype());
    if (!fn) return v;
    const int64_t rows_dim = cpu->ndim() >= 2 ? cpu->shape()[cpu->ndim()-1] : cpu->numel();
    const int row_len = static_cast<int>(rows_dim);
    const int64_t n_rows = cpu->numel() / rows_dim;
    v.resize(cpu->numel());
    const uint8_t* qd = static_cast<const uint8_t*>(cpu->data());
    cpu::parallel_for(static_cast<int>(n_rows), [&](int n) {
        fn(qd, v.data() + (size_t)n*row_len, row_len, n);
    });
    return v;
}

// y[r] = sum_k W[r,k]*x[k], W is FP32 [rows, K] contiguous.
void gemv(const float* W, const float* x, float* y, int rows, int K) {
    cpu::parallel_for(rows, [&](int r) {
        const float* wr = W + (size_t)r*K;
        double s = 0.0;
        for (int k = 0; k < K; ++k) s += (double)wr[k]*x[k];
        y[r] = (float)s;
    });
}
}  // namespace

TensorPtr olala_moe(const TensorPtr& x_in, const LayerExecutionContext& lctx) {
#ifdef USE_CUDA
    if (x_in->device() == DeviceType::CUDA)
        return olala_moe_cuda(x_in, lctx);
#endif
    const auto& cfg = lctx.config;
    const auto& lw = lctx.weights;
    const int seq_len = lctx.seq_len();
    const int n_embd = static_cast<int>(x_in->shape()[1]);
    const int n_lat = cfg.moe_latent_size;
    const int n_ff = cfg.expert_feed_forward_length;      // 768
    const int n_ff_sh = cfg.expert_shared_feed_forward_length; // 1536
    const int n_expert = cfg.n_expert;
    const int k = cfg.n_expert_used;
    const float w_scale = cfg.moe_weights_scale;

    TensorPtr w_ld = lw.get("ffn_latent_down"), w_r = lw.get("ffn_gate_inp");
    TensorPtr r_bias = lw.get("ffn_exp_probs_b");
    TensorPtr w_up = lw.get("ffn_up_exps"), w_down = lw.get("ffn_down_exps");
    TensorPtr w_lu = lw.get("ffn_latent_up");
    TensorPtr w_us = lw.get("ffn_up_shexp"), w_ds = lw.get("ffn_down_shexp");
    if (!w_ld || !w_r || !r_bias || !w_up || !w_down || !w_lu || !w_us || !w_ds)
        return nullptr;

    auto nc = ensure_cpu(x_in);
    const float* xd = static_cast<const float*>(nc->data());

    // 2D projections via matmul_transB (handles quant)
    auto proj2d = [&](const TensorPtr& w) {
        auto p = ops::matmul_transB(nc, w);
        auto c = ensure_cpu(p);
        return std::vector<float>(static_cast<const float*>(c->data()),
                                  static_cast<const float*>(c->data())+c->numel());
    };
    auto lat = proj2d(w_ld);    // [L, n_lat]
    auto logits = proj2d(w_r);  // [L, n_expert]
    auto ush = proj2d(w_us);    // [L, n_ff_sh]

    auto bias = to_f32_vec(r_bias);
    // Expert weights dequantized to FP32 [n_expert, out, in] (3D -> nd helper).
    auto up_all = to_f32_nd(w_up);
    auto down_all = to_f32_nd(w_down);
    auto lu = to_f32_vec(w_lu);
    auto ds = to_f32_vec(w_ds);
    const size_t up_slab = (size_t)n_ff * n_lat;      // per expert
    const size_t down_slab = (size_t)n_lat * n_ff;

    auto out = std::make_shared<Tensor>(DataType::FP32,
        std::vector<int64_t>{seq_len, (int64_t)n_embd}, DeviceType::CPU);
    float* od = static_cast<float*>(out->data());

    // NOTE: ThreadPool is not re-entrant (dispatch uses shared members), so do
    // NOT wrap this in parallel_for: gemv() below calls parallel_for itself.
    // Iterate tokens serially; gemv parallelizes each GEMV independently.
    for (int t = 0; t < seq_len; ++t) {
        const float* xr = xd + (size_t)t*n_embd;
        const float* lr = logits.data() + (size_t)t*n_expert;
        (void)xr;
        // routing: scores = sigmoid(logit)+bias, top-k greedy (ties -> lower idx)
        std::vector<float> scores(n_expert);
        std::vector<char> taken(n_expert, 0);
        for (int e = 0; e < n_expert; ++e) scores[e] = sigmoid_f(lr[e]) + bias[e];
        std::vector<int> sel(k);
        for (int i = 0; i < k; ++i) {
            int best = -1; float bv = -1e30f;
            for (int e = 0; e < n_expert; ++e)
                if (!taken[e] && scores[e] > bv) { bv = scores[e]; best = e; }
            if (best < 0) best = i;
            taken[best] = 1; sel[i] = best;
        }
        float sumw = 0.0f; std::vector<float> wt(k);
        for (int i = 0; i < k; ++i) { wt[i] = sigmoid_f(lr[sel[i]]); sumw += wt[i]; }
        if (sumw < 6.103515625e-5f) sumw = 6.103515625e-5f;
        for (int i = 0; i < k; ++i) wt[i] = (wt[i]/sumw)*w_scale;

        // routed sum in latent space
        std::vector<float> routed(n_lat, 0.0f);
        const float* latr = lat.data() + (size_t)t*n_lat;
        std::vector<float> upbuf(n_ff), dnplace(n_lat), tmp(n_ff);
        for (int i = 0; i < k; ++i) {
            int e = sel[i];
            const float* Wup = up_all.data() + (size_t)e*up_slab;
            const float* Wdn = down_all.data() + (size_t)e*down_slab;
            gemv(Wup, latr, upbuf.data(), n_ff, n_lat);
            for (int j = 0; j < n_ff; ++j) { float r = upbuf[j] > 0 ? upbuf[j] : 0; tmp[j] = r*r; }
            gemv(Wdn, tmp.data(), dnplace.data(), n_lat, n_ff);
            for (int j = 0; j < n_lat; ++j) routed[j] += wt[i]*dnplace[j];
        }

        // latent up -> n_embd
        float* outr = od + (size_t)t*n_embd;
        gemv(lu.data(), routed.data(), outr, n_embd, n_lat);

        // shared expert: relu2(ush) -> ds -> n_embd, added
        const float* ur = ush.data() + (size_t)t*n_ff_sh;
        std::vector<float> uact(n_ff_sh);
        for (int j = 0; j < n_ff_sh; ++j) { float r = ur[j] > 0 ? ur[j] : 0; uact[j] = r*r; }
        std::vector<float> dsh(n_embd);
        gemv(ds.data(), uact.data(), dsh.data(), n_embd, n_ff_sh);
        for (int j = 0; j < n_embd; ++j) outr[j] += dsh[j];
    }

    if (std::getenv("OLALA_DUMP_Y")) {
        FILE* f = std::fopen("/tmp/ol_my_mlp.bin", "wb");
        if (f) { fwrite(od, sizeof(float), (size_t)seq_len*n_embd, f); fclose(f); }
    }
    return out;
}

#ifdef USE_CUDA
namespace {
TensorPtr mg(std::vector<int64_t> shape) {
    return std::make_shared<Tensor>(DataType::FP32, std::move(shape), DeviceType::CUDA);
}
}
TensorPtr olala_moe_cuda(const TensorPtr& x_in, const LayerExecutionContext& lctx) {
    const auto& cfg=lctx.config; const auto& lw=lctx.weights;
    const int L=lctx.seq_len();
    const int n_embd=(int)x_in->shape()[1];
    const int n_lat=cfg.moe_latent_size, n_ff=cfg.expert_feed_forward_length;
    const int n_ff_sh=cfg.expert_shared_feed_forward_length;
    const int ne=cfg.n_expert, k=cfg.n_expert_used;
    const float w_scale=cfg.moe_weights_scale;
    cudaStream_t stream=0;

    TensorPtr w_ld=lw.get("ffn_latent_down"), w_r=lw.get("ffn_gate_inp");
    TensorPtr rb=lw.get("ffn_exp_probs_b");
    TensorPtr w_up=lw.get("ffn_up_exps"), w_dn=lw.get("ffn_down_exps");
    TensorPtr w_lu=lw.get("ffn_latent_up");
    TensorPtr w_us=lw.get("ffn_up_shexp"), w_ds=lw.get("ffn_down_shexp");
    if(!w_ld||!w_r||!rb||!w_up||!w_dn||!w_lu||!w_us||!w_ds) return nullptr;
    auto on_gpu=[&](const TensorPtr& w){ if(w->device()==DeviceType::CUDA) return w;
        auto g=std::make_shared<Tensor>(w->dtype(),w->shape(),DeviceType::CUDA); g->copy_from(*w); return g; };

    // 1) projections
    auto lat=ops::matmul_transB(x_in,on_gpu(w_ld));     // [L,n_lat]
    auto logits=ops::matmul_transB(x_in,on_gpu(w_r));   // [L,ne]
    auto ush=ops::matmul_transB(x_in,on_gpu(w_us));     // [L,n_ff_sh]

    // 2) router (Olala math == llama.cpp router: sigmoid(logit)+bias select,
    //    weight=sigmoid(logit)/sum*w_scale). n_group=1, norm_w=1.
    auto idx=mg({(int64_t)L*k});  // need int tensor; allocate as int32 via raw
    // allocate int indices separately
    auto idx_t=std::make_shared<Tensor>(DataType::INT32,std::vector<int64_t>{(int64_t)L*k},DeviceType::CUDA);
    auto wt=mg({(int64_t)L*k});
    auto rb_g=on_gpu(rb);
    cuda::launch_moe_router_sigmoid((const float*)logits->data(),(const float*)rb_g->data(),
        (int*)idx_t->data(),(float*)wt->data(),ne,k,1,0,1,w_scale,L,stream);

    // 3) expert up: reuse gateup slots with gate=up (same Q8_0 weights).
    // out_gate is dummy, out_up holds per-slot up results [L*k, n_ff].
    auto dummy=mg({(int64_t)L*k*n_ff});
    auto upslots=mg({(int64_t)L*k*n_ff});
    cuda::launch_moe_expert_gateup_slots<DataType::Q8_0>(
        (const float*)lat->data(), (const void*)w_up->data(), (const void*)w_up->data(),
        (float*)dummy->data(), (float*)upslots->data(), (const int*)idx_t->data(),
        n_lat,n_ff,ne,k,L,stream);

    // 4) relu2 per slot
    auto act=mg({(int64_t)L*k*n_ff});
    cuda::launch_olala_relu2((const float*)upslots->data(),(float*)act->data(),(int)(L*k*n_ff),stream);

    // 5) expert down (Q6_K): per-slot input, weighted accumulate into [L,n_lat]
    auto routed=mg({(int64_t)L,(int64_t)n_lat});
    cudaMemsetAsync(routed->data(),0,(size_t)L*n_lat*sizeof(float),stream);
    cuda::launch_moe_expert_down_slots<DataType::Q6_K>(
        (const float*)act->data(),(const void*)w_dn->data(),(float*)routed->data(),
        (const int*)idx_t->data(),(const float*)wt->data(),n_ff,n_lat,ne,k,L,stream);

    // 6) latent up -> n_embd
    auto out=ops::matmul_transB(routed,on_gpu(w_lu));  // [L,n_embd]

    // 7) shared expert: relu2(ush) -> down_shexp -> n_embd, added
    auto ush_act=mg({(int64_t)L,(int64_t)n_ff_sh});
    cuda::launch_olala_relu2((const float*)ush->data(),(float*)ush_act->data(),(int)(L*n_ff_sh),stream);
    auto sh=ops::matmul_transB(ush_act,on_gpu(w_ds));  // [L,n_embd]
    // out += sh
    cuda::launch_add_bias((const float*)sh->data(),(float*)out->data(),(float*)out->data(),(int)(L*n_embd),stream);
    return out;
}
#endif  // USE_CUDA

}  // namespace forge
