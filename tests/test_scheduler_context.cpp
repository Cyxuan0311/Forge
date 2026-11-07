// WP1 phase 0: an injected InferenceContext must be reused verbatim.
//
// Before this change RequestScheduler always built its own InferenceContext
// (and therefore its own engine / KV pool / prefix cache), which made it
// impossible for forge-server to hand the scheduler the context it already
// owns. This is a host-only, model-free identity test: it checks that the
// injected constructor binds to the caller's context, does not copy it, and
// never mutates its params. Running an actual request is covered by
// tests/test_scheduler_m1.py on the tiny .ninf fixture.

#include <cstdio>

#include "forge/context.h"
#include "forge/model.h"
#include "forge/request_scheduler.h"

using namespace forge;

int main() {
    Model model;
    InferenceContext ctx(model);

    // A distinctive value proves the scheduler reads the *caller's* params
    // rather than a freshly default-constructed copy.
    ctx.params_mut().n_batch = 321;

    RequestScheduler injected(model, ctx, /*max_num_seqs=*/1);

    if (&injected.context() != &ctx) {
        std::fprintf(stderr, "FAIL: scheduler did not bind to the injected context\n");
        return 1;
    }
    if (injected.context().params().n_batch != 321) {
        std::fprintf(stderr, "FAIL: scheduler sees different ContextParams (n_batch=%d)\n",
                     injected.context().params().n_batch);
        return 1;
    }
    if (ctx.params().n_batch != 321) {
        std::fprintf(stderr, "FAIL: injected constructor mutated caller params\n");
        return 1;
    }

    // Re-attaching a second scheduler to the same context must not replace the
    // engine or create a second KV pool (both see the same context object).
    RequestScheduler second(model, ctx, /*max_num_seqs=*/1);
    if (&second.context() != &ctx) {
        std::fprintf(stderr, "FAIL: second scheduler got a different context\n");
        return 1;
    }

    std::printf("scheduler-context: OK (injected context reused verbatim)\n");
    return 0;
}
