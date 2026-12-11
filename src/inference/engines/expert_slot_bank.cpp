#include "forge/engines/expert_slot_bank.h"

#include <algorithm>
#include <cstring>
#include <sstream>

#include "forge/logger.h"
#ifdef USE_CUDA
#include <cuda_runtime.h>
#endif

namespace forge {
namespace {

struct ScopedDevice {
    int prev = 0;
    explicit ScopedDevice(DeviceTarget target) {
#ifdef USE_CUDA
        if (!target.is_cuda())
            return;
        cudaGetDevice(&prev);
        cudaSetDevice(target.device_id);
#else
        (void)target;
#endif
    }
    ~ScopedDevice() {
#ifdef USE_CUDA
        cudaSetDevice(prev);
#endif
    }
};

bool two_d_shape(const std::vector<int64_t>& s3, int expert_dim, std::vector<int64_t>& out) {
    if (s3.size() != 3 || expert_dim < 0 || expert_dim > 2)
        return false;
    out.clear();
    for (int d = 0; d < 3; ++d)
        if (d != expert_dim)
            out.push_back(s3[d]);
    return out.size() == 2;
}

bool contiguous(const Tensor& t) {
    const auto& shape = t.shape();
    const auto& strides = t.strides();
    if (shape.empty())
        return true;
    if (strides.size() != shape.size())
        return false;
    int64_t expected = 1;
    for (size_t i = shape.size(); i-- > 0;) {
        if (strides[i] != expected)
            return false;
        expected *= shape[i];
    }
    return true;
}

int slot_index(const std::vector<ExpertSlot>& slots, ExpertSlot want) {
    auto it = std::find(slots.begin(), slots.end(), want);
    return it == slots.end() ? -1 : static_cast<int>(it - slots.begin());
}

}  // namespace

void ExpertSlotBank::configure(bool enabled, int64_t budget_bytes) {
    std::lock_guard<std::mutex> lk(mu_);
    enabled_ = enabled;
    budget_bytes_ = budget_bytes;
}

bool ExpertSlotBank::ensure(int layer, const std::vector<int>& active_experts,
                            const std::vector<TensorPtr>& src3d,
                            const std::vector<ExpertSlot>& slots, int expert_dim, int n_expert,
                            DeviceTarget target) {
    if (!enabled_ || layer < 0 || active_experts.empty())
        return false;
    std::lock_guard<std::mutex> lk(mu_);
    if (static_cast<int>(banks_.size()) <= layer)
        banks_.resize(static_cast<size_t>(layer) + 1);
    return ensure_locked(layer, active_experts, src3d, slots, expert_dim, n_expert, target);
}

bool ExpertSlotBank::ensure_locked(int layer, const std::vector<int>& active_experts,
                                   const std::vector<TensorPtr>& src3d,
                                   const std::vector<ExpertSlot>& slots, int expert_dim,
                                   int n_expert, DeviceTarget target) {
    Bank& b = banks_[static_cast<size_t>(layer)];
    if (!b.init && !init_locked(b, src3d, slots, expert_dim, n_expert, target))
        return false;

    std::unordered_map<int, int> active;
    for (size_t i = 0; i < active_experts.size(); ++i) {
        if (active_experts[i] >= 0)
            active[active_experts[i]] = static_cast<int>(i);
    }

    for (const auto& kv : active) {
        const int expert = kv.first;
        const int64_t stamp = ++b.next_stamp;
        auto it = b.expert_slot.find(expert);
        if (it != b.expert_slot.end()) {
            b.last_used[static_cast<size_t>(it->second)] = stamp;
            ++hits_;
            continue;
        }

        const int slot = alloc_slot_locked(b, active);
        if (slot < 0)
            return false;
        upload_locked(b, slot, expert, src3d, target);
        if (b.slot_expert[static_cast<size_t>(slot)] >= 0)
            ++evictions_;
        b.slot_expert[static_cast<size_t>(slot)] = expert;
        b.expert_slot[expert] = slot;
        b.last_used[static_cast<size_t>(slot)] = stamp;
        ++misses_;
        uploaded_bytes_ += b.bytes_per_expert;
    }
    return true;
}

bool ExpertSlotBank::init_locked(Bank& b, const std::vector<TensorPtr>& src3d,
                                 const std::vector<ExpertSlot>& slots, int expert_dim,
                                 int n_expert, DeviceTarget target) {
    if (src3d.empty() || src3d.size() != slots.size() || n_expert <= 0 || expert_dim < 0) {
        LOG_WARN("expert slot bank: invalid source (src=" + std::to_string(src3d.size()) +
                 " slots=" + std::to_string(slots.size()) + " n_expert=" +
                 std::to_string(n_expert) + " dim=" + std::to_string(expert_dim) + ")");
        return false;
    }
    b.shapes2.clear();
    int64_t bytes = 0;
    for (size_t i = 0; i < src3d.size(); ++i) {
        const auto& t = src3d[i];
        if (!t || t->ndim() != 3 || t->shape()[expert_dim] < n_expert)
            return false;
        std::vector<int64_t> s2;
        if (!two_d_shape(t->shape(), expert_dim, s2)) {
            LOG_WARN("expert slot bank: expert tensor " + std::to_string(i) + " is not 3-D");
            return false;
        }
        b.shapes2.push_back(std::move(s2));
        bytes += static_cast<int64_t>(t->nbytes() / static_cast<size_t>(n_expert));
    }
    if (bytes <= 0) {
        LOG_WARN("expert slot bank: zero bytes per expert");
        return false;
    }

    const int64_t budget = budget_bytes_ > 0 ? budget_bytes_ : (256LL * 1024 * 1024);
    int n_slots = static_cast<int>(std::min<int64_t>(budget / bytes, n_expert));
    if (n_slots < 1)
        n_slots = 1;
    if (n_slots > 64)
        n_slots = 64;  // keep the bank bounded on huge budgets

    b.slots = slots;
    b.expert_dim = expert_dim;
    b.bytes_per_expert = bytes;
    b.n_slots = n_slots;
    b.tensors.clear();
    b.tensors.reserve(static_cast<size_t>(n_slots) * slots.size());
    {
        ScopedDevice dev(target);
        for (int s = 0; s < n_slots; ++s) {
            for (size_t i = 0; i < src3d.size(); ++i) {
                b.tensors.push_back(std::make_shared<Tensor>(src3d[i]->dtype(), b.shapes2[i],
                                                             DeviceType::CUDA));
            }
        }
    }
    b.slot_expert.assign(static_cast<size_t>(n_slots), -1);
    b.last_used.assign(static_cast<size_t>(n_slots), 0);
    b.expert_slot.clear();
    b.init = true;
    LOG_INFO("expert slot bank: " + std::to_string(n_slots) + " slots x " +
             std::to_string(bytes) + " B/expert, budget=" + std::to_string(budget));
    return true;
}

int ExpertSlotBank::alloc_slot_locked(Bank& b, const std::unordered_map<int, int>& active) {
    for (int s = 0; s < b.n_slots; ++s) {
        if (b.slot_expert[static_cast<size_t>(s)] < 0)
            return s;
    }
    int victim = -1;
    int64_t oldest = 0;
    for (int s = 0; s < b.n_slots; ++s) {
        const int e = b.slot_expert[static_cast<size_t>(s)];
        if (active.find(e) != active.end())
            continue;
        if (victim < 0 || b.last_used[static_cast<size_t>(s)] < oldest) {
            victim = s;
            oldest = b.last_used[static_cast<size_t>(s)];
        }
    }
    if (victim >= 0)
        b.expert_slot.erase(b.slot_expert[static_cast<size_t>(victim)]);
    return victim;
}

void ExpertSlotBank::upload_locked(Bank& b, int slot, int expert,
                                   const std::vector<TensorPtr>& src3d, DeviceTarget target) {
    const size_t nw = b.slots.size();
    ScopedDevice dev(target);
    for (size_t i = 0; i < src3d.size() && i < nw; ++i) {
        Tensor view = src3d[i]->slice(b.expert_dim, expert, expert + 1).view(b.shapes2[i]);
        if (!contiguous(view)) {
            LOG_WARN("expert slot bank: non-contiguous expert slice skipped");
            continue;
        }
        b.tensors[static_cast<size_t>(slot) * nw + i]->copy_from(view);
    }
}

TensorPtr ExpertSlotBank::weight(int layer, int expert, ExpertSlot slot) const {
    std::lock_guard<std::mutex> lk(mu_);
    if (!enabled_ || layer < 0 || layer >= static_cast<int>(banks_.size()))
        return nullptr;
    const Bank& b = banks_[static_cast<size_t>(layer)];
    if (!b.init)
        return nullptr;
    auto it = b.expert_slot.find(expert);
    if (it == b.expert_slot.end())
        return nullptr;
    const int wi = slot_index(b.slots, slot);
    if (wi < 0)
        return nullptr;
    (void)b.shapes2[static_cast<size_t>(wi)];  // shape already baked into the bank tensor
    return b.tensors[static_cast<size_t>(it->second) * b.slots.size() + static_cast<size_t>(wi)];
}

std::string ExpertSlotBank::format_report() const {
    std::lock_guard<std::mutex> lk(mu_);
    std::ostringstream os;
    os << "  Expert slot bank: enabled=" << (enabled_ ? 1 : 0) << " hits=" << hits_
       << " misses=" << misses_ << " evictions=" << evictions_
       << " uploaded=" << (uploaded_bytes_ / (1024.0 * 1024.0)) << " MiB\n";
    for (size_t l = 0; l < banks_.size(); ++l) {
        if (banks_[l].init)
            os << "    layer " << l << ": " << banks_[l].n_slots << " slots\n";
    }
    return os.str();
}

}  // namespace forge
