#pragma once

// WP1 连续批处理: batch_requests_ 条目的生命周期原语。
//
// request_id 来自可回收的 SeqIdAllocator, 且 rid 在 RequestScheduler::step()
// 内(release_seq_kv -> reclaim_live_seq)就归还了, 而旧 HTTP worker 要等到
// br->cv 被唤醒、drain 完 token、组装完结果才走到尾部清理。这中间新请求可以
// 复用同一个 rid 写入自己的 br。若旧 worker 无条件 erase(rid), 就会删掉新请求
// 的条目, 导致新请求的完成通知被 driver 丢弃、其 worker 永久挂在 cv.wait()。
//
// 这两条原语把「完成通知投递即解绑」与「尾部清理必须校验身份」两件事收敛到
// 一处, 供 ServerState 与无模型单测共用。调用方持有 ServerState::batch_mutex_。
// 用模板是为了让单测能用轻量替身, 不依赖 server.h / 整个 server 链接图。

#include <memory>
#include <unordered_map>

namespace forge {

// driver 线程: 取出 rid 对应的请求并立即解绑。返回 nullptr = 条目已不存在
// (异常路径, 调用方应记录可观测告警而不是静默吞掉完成通知)。
template <typename Request>
std::shared_ptr<Request> batch_claim_finished(
    std::unordered_map<int, std::shared_ptr<Request>>& table, int rid) {
    auto it = table.find(rid);
    if (it == table.end())
        return nullptr;
    auto br = it->second;
    table.erase(it);
    return br;
}

// HTTP worker 尾部: 仅当条目仍是本请求的 br 时才删除。rid 已被复用且写入了
// 别的 br 时返回 false 且不动表 —— 这是防止跨请求误删的关键。
template <typename Request>
bool batch_release_if_owner(std::unordered_map<int, std::shared_ptr<Request>>& table, int rid,
                            const std::shared_ptr<Request>& br) {
    auto it = table.find(rid);
    if (it == table.end() || it->second != br)
        return false;
    table.erase(it);
    return true;
}

}  // namespace forge
