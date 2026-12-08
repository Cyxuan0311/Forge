// Thread probe diagnostics: print chosen threads for various model shapes.
#include <cstdio>

#include "forge/threads.h"
int main() {
    struct S {
        int h, i;
        const char* n;
    };
    S cases[] = {
        {4096, 14336, "Llama3-8B"}, {2048, 8192, "SenseNova-GDN"}, {4096, 12288, "SenseNova-FFN"},
        {2048, 6144, "Qwen3-4B"},   {2560, 9728, "Qwen2.5-7B"},    {5120, 13824, "Mistral-7B"},
    };
    for (auto& c : cases) {
        int t = forge::detect_best_cpu_threads(c.h, c.i);
        std::printf("%-18s hidden=%5d inter=%5d -> threads=%d\n", c.n, c.h, c.i, t);
    }
    return 0;
}
