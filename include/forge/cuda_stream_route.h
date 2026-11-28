#pragma once

// Stream routing override for CUDA Graph capture.
//
// Every kernel launch helper in Forge takes a stream parameter and the decode
// path passes the default (legacy) stream 0. cudaStreamBeginCapture is illegal
// on the legacy stream, so the batch-decode graph runner records on a side
// stream instead: it sets route_target for the capturing thread, and every
// launch helper maps stream 0 to the capture stream via route() at entry.
// Anything that forgets to call route() launches on the legacy stream, which
// under cudaStreamCaptureModeGlobal aborts the capture loudly -- the runner
// then falls back to the non-graph path. That failure mode is deliberate: a
// missed route() must be a loud error, not a silently incomplete graph.
//
// Usage: at the top of a launch helper that receives `cudaStream_t stream`:
//     stream = forge::cuda::route(stream);
// Explicit (non-zero) streams pass through untouched, so multi-stream code
// keeps its routing.

// Tensor.h already defines cudaStream_t for CPU-only builds as an opaque
// CUstream_st*. Use the same fallback here so host-side includers (tensor.cpp,
// graph runners, engine code) do not need the CUDA runtime headers.
#ifdef USE_CUDA
#    include <cuda_runtime.h>
#else
struct CUstream_st;
typedef CUstream_st* cudaStream_t;
#endif

namespace forge {
namespace cuda {

inline thread_local cudaStream_t route_target = nullptr;

inline cudaStream_t route(cudaStream_t s) {
    if (s == nullptr && route_target)
        return route_target;
    return s;
}

}  // namespace cuda
}  // namespace forge
