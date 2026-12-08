#pragma once

// Internal CPU kernels for the SenseNova-Loop mHC router. Not part of the
// public include/forge API -- callers use forge::ops::mhc_route / mhc_merge
// (include/forge/operator_mhc.h), which dispatch to these via DeviceType.

namespace forge {
namespace cpu {

// a,b [seq,d]; w [2*d,8]; bias [8]; packed [seq,d+6].
void mhc_route_cpu(const float* a, const float* b, const float* w, const float* bias, float* packed,
                   int seq, int d);

// a,b,x [seq,d]; packed [seq,d+6]; merged [seq,2*d].
void mhc_merge_cpu(const float* a, const float* b, const float* x, const float* packed,
                   float* merged, int seq, int d);

}  // namespace cpu
}  // namespace forge
