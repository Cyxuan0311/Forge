// Registration gate for the minicpm5_moe architecture.
#include <cstdio>

#include "forge/arch_registry.h"
#include "forge/engine.h"

int main() {
    forge::force_link_arch_registrations();
    const char* arch = "minicpm5_moe";
    bool ok = true;
    auto check = [&](bool cond, const char* what) {
        std::printf("%s %s\n", cond ? "ok  " : "FAIL", what);
        ok &= cond;
    };

    check(forge::EngineRegistry::instance().has(arch), "engine registered");
    check(forge::ConfigParserRegistry::instance().has(arch), "config parser registered");
    check(forge::WeightInitRegistry::instance().has(arch), "weight init registered");
    check(forge::ArchCapabilityRegistry::instance().has(arch), "capability registered");

    auto cap = forge::ArchCapabilityRegistry::instance().get(arch);
    check(cap.use_gqa, "GQA capability");
    check(cap.use_neox_rope, "NeoX rope capability");

    std::printf("%s\n", ok ? "minicpm5 registration OK" : "minicpm5 registration FAILED");
    return ok ? 0 : 1;
}
