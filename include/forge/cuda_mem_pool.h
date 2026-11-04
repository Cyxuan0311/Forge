#pragma once

#include <cstddef>

namespace forge {
namespace cuda_mem {

// Caching allocator for CUDA device buffers used by Tensors.
//
// Buffers returned by allocate() are 256-byte aligned. deallocate() returns
// them to a bounded, size-bucketed free list instead of calling cudaFree,
// eliminating per-op driver overhead (~450 malloc/free per decoded token) and
// the device-sync stalls that raw cudaMalloc can trigger on a busy stream.
//
// The allocator is self-describing: deallocate(ptr) resolves the buffer size
// internally, so callers never need to pass it. Memory is returned to the
// driver once the cached total exceeds the cap or clear_cache() is called.
// All operations are thread-safe. No-ops when built without USE_CUDA.
void* allocate(size_t bytes);
void deallocate(void* ptr);

// Free every cached block back to the driver.
void clear_cache();

// ---- Capture scope (CUDA Graph support) ----
//
// begin_capture() moves the whole free list into a capture-private pool:
// while the scope is open, allocate() serves requests from that pool (misses
// fall through to cudaMalloc — legal during warmup, and an invalidating
// unsafe action during a live capture, which the runner treats as a fallback
// signal), and deallocate() returns blocks to that pool. Blocks owned by the
// capture scope are exclusively tracked: they are never handed to normal
// allocations and are freed only by release_capture(), because a captured
// CUDA Graph bakes buffer addresses into its kernels.
//
// begin_capture / end_capture nest by depth. Blocks stay reserved after
// end_capture(); call release_capture() when the captured graph is destroyed.
// Reserved blocks survive clear_cache().
void begin_capture();
void end_capture();      // leave the scope; blocks stay reserved
void release_capture();  // free all reserved blocks (graph destroyed)

// Diagnostics (peak working set is kept small by design).
size_t cached_bytes();
size_t alloc_count();   // total allocate() calls
size_t hit_count();     // reuses from the cache
size_t live_count();    // distinct buffers currently handed out or cached
void print_stats();

}  // namespace cuda_mem
}  // namespace forge