#pragma once

#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "forge/engines/expert_page_cache.h"
#include "forge/tensor.h"

namespace forge {

// Fixed-size GPU bank of expert weight slots. The monolithic expert tensors
// stay host-resident (mmap-backed); only routed experts are uploaded into the
// bank and reused via LRU. Intentionally qwen4exp-only for now: the GPU MoE
// path can consume plain 2-D views from the bank without a new CUDA kernel.
class ExpertSlotBank {
public:
    void configure(bool enabled, int64_t budget_bytes);
    bool enabled() const { return enabled_; }
    int64_t budget_bytes() const { return budget_bytes_; }

    // Materialise/upload the routed experts for `layer` into GPU slots.
    // `src3d` is the host-resident expert pool; `slots` names which weight each
    // tensor holds; `expert_dim` is the axis indexing experts.
    bool ensure(int layer, const std::vector<int>& active_experts,
                const std::vector<TensorPtr>& src3d, const std::vector<ExpertSlot>& slots,
                int expert_dim, int n_expert, DeviceTarget target);

    // 2-D GPU view of `expert` in the bank, or nullptr when not resident.
    TensorPtr weight(int layer, int expert, ExpertSlot slot) const;

    std::string format_report() const;

private:
    struct Bank {
        bool init = false;
        int n_slots = 0;
        int expert_dim = 0;
        int64_t bytes_per_expert = 0;
        std::vector<ExpertSlot> slots;
        std::vector<std::vector<int64_t>> shapes2;  // per weight type
        std::vector<TensorPtr> tensors;             // [n_slots] per weight type
        std::vector<int> slot_expert;               // [n_slots], -1 = free
        std::vector<int64_t> last_used;             // LRU stamp
        std::unordered_map<int, int> expert_slot;
        int64_t next_stamp = 0;
    };

    bool ensure_locked(int layer, const std::vector<int>& active_experts,
                       const std::vector<TensorPtr>& src3d, const std::vector<ExpertSlot>& slots,
                       int expert_dim, int n_expert, DeviceTarget target);
    bool init_locked(Bank& b, const std::vector<TensorPtr>& src3d,
                     const std::vector<ExpertSlot>& slots, int expert_dim, int n_expert,
                     DeviceTarget target);
    int alloc_slot_locked(Bank& b, const std::unordered_map<int, int>& active);
    void upload_locked(Bank& b, int slot, int expert, const std::vector<TensorPtr>& src3d,
                       DeviceTarget target);

    bool enabled_ = false;
    int64_t budget_bytes_ = 0;
    std::vector<Bank> banks_;
    int64_t hits_ = 0;
    int64_t misses_ = 0;
    int64_t evictions_ = 0;
    int64_t uploaded_bytes_ = 0;
    mutable std::mutex mu_;
};

}  // namespace forge
