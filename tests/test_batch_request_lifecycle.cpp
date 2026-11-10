// WP1 连续批处理挂死回归网(2026-11-10)。
//
// 症状: 固定 4 并发连续 ~2-9 轮后偶发 HTTP 请求永不返回, 无 ERROR 日志,
// server 仍响应 /health, 所有 worker 卡在 br->cv.wait()。
//
// 根因: request_id 来自可回收的 SeqIdAllocator, 且在 RequestScheduler::step()
// 内(release_seq_kv -> reclaim_live_seq)就归还。旧 HTTP worker 要等完成通知
// 唤醒、drain token、组装结果后才走到尾部 batch_requests_.erase(rid)。这中间
// 新请求可复用同一 rid 写入自己的 br, 旧 worker 的无条件 erase 就会删掉新请求
// 的条目 -> driver 的 get_finished() 找不到 br -> 完成通知被静默丢弃 ->
// 新 worker 永久挂在 cv.wait()。
//
// 本测试锁住 batch_request_lifecycle.h 的两条原语, 不需要模型 / GPU / server。
#include <cstdio>
#include <memory>
#include <unordered_map>

#include "forge/batch_request_lifecycle.h"

namespace {

int g_failures = 0;

void check(bool cond, const char* what) {
    if (!cond) {
        ++g_failures;
        printf("  FAIL: %s\n", what);
    } else {
        printf("  ok  : %s\n", what);
    }
}

struct DummyRequest {
    int tag = 0;
};

using Table = std::unordered_map<int, std::shared_ptr<DummyRequest>>;

void test_basic() {
    printf("\n[A] basic claim / release semantics\n");
    Table table;
    auto a = std::make_shared<DummyRequest>();
    a->tag = 1;
    table[2] = a;

    auto claimed = forge::batch_claim_finished(table, 2);
    check(claimed == a, "claim returns the owning request");
    check(table.empty(), "claim unbinds the entry immediately");
    check(forge::batch_claim_finished(table, 2) == nullptr,
          "second claim returns nullptr (no silent double delivery)");
    check(!forge::batch_release_if_owner(table, 2, a),
          "worker tail release is a no-op after driver claimed");

    Table t2;
    auto b = std::make_shared<DummyRequest>();
    t2[7] = b;
    check(!forge::batch_release_if_owner(t2, 7, a),
          "release refuses when the entry belongs to a different br");
    check(t2.size() == 1 && t2[7] == b, "refused release leaves the entry intact");
    check(forge::batch_release_if_owner(t2, 7, b), "release succeeds for the owner");
    check(t2.empty(), "owner release erases the entry");
    check(!forge::batch_release_if_owner(t2, 7, b), "release is idempotent on missing rid");
}

void test_rid_reuse_race() {
    printf("\n[B] rid reuse race (the hang)\n");
    Table table;

    // A submits with rid=2.
    auto a = std::make_shared<DummyRequest>();
    a->tag = 1;
    table[2] = a;

    // scheduler step(): A finishes, reclaim_live_seq(2) returns the id.
    // driver delivers A's completion notification and UNBINDS.
    auto delivered = forge::batch_claim_finished(table, 2);
    check(delivered == a, "A's completion notification is delivered to A");
    check(table.find(2) == table.end(), "A's entry is gone before B can submit");

    // B submits, acquires the recycled rid=2, writes its own br.
    auto b = std::make_shared<DummyRequest>();
    b->tag = 2;
    table[2] = b;

    // A's HTTP worker finally reaches its tail cleanup. With the old unconditional
    // erase(rid) this deleted B's entry; release_if_owner must refuse.
    check(!forge::batch_release_if_owner(table, 2, a),
          "A's tail cleanup refuses to delete B's entry");
    check(table.find(2) != table.end() && table[2] == b,
          "B's entry survives A's cleanup");

    // B finishes: its completion notification must still be deliverable.
    auto b_delivered = forge::batch_claim_finished(table, 2);
    check(b_delivered == b, "B's completion notification is delivered to B");
    check(table.empty(), "table is empty after both completions");
}

void test_broken_baseline_is_detected() {
    printf("\n[C] the test actually catches the old unconditional erase\n");
    Table table;
    auto a = std::make_shared<DummyRequest>();
    auto b = std::make_shared<DummyRequest>();
    table[2] = a;
    table[2] = b;  // rid reused by B

    // Old behaviour: table.erase(rid) regardless of owner.
    Table broken = table;
    broken.erase(2);
    check(broken.find(2) == broken.end(),
          "old erase(rid) does drop B's entry (so the hang is real)");

    // Fixed behaviour preserves it.
    check(!forge::batch_release_if_owner(table, 2, a),
          "fixed release_if_owner does not drop B's entry");
    check(table.find(2) != table.end() && table[2] == b,
          "B's completion notification remains deliverable");
}

void test_interleaved_many_rounds() {
    printf("\n[D] 200 rounds of completion / reuse / late cleanup\n");
    Table table;
    std::shared_ptr<DummyRequest> pending_late_cleanup;
    bool ok = true;
    for (int round = 0; round < 200; ++round) {
        const int rid = 1 + (round % 4);  // heavy id reuse, like the repro
        auto cur = std::make_shared<DummyRequest>();
        cur->tag = round;
        table[rid] = cur;

        // Previous round's worker is late and cleans up now.
        if (pending_late_cleanup) {
            (void)forge::batch_release_if_owner(table, 1 + ((round - 1) % 4),
                                                pending_late_cleanup);
            pending_late_cleanup.reset();
        }

        // driver delivers this round's completion.
        auto delivered = forge::batch_claim_finished(table, rid);
        if (delivered != cur) {
            ok = false;
            break;
        }
        pending_late_cleanup = cur;  // its worker tail will run next round
    }
    check(ok, "every round's completion notification reaches its own request");
    check(table.empty(), "no stale entries remain after 200 rounds");
}

}  // namespace

int main() {
    test_basic();
    test_rid_reuse_race();
    test_broken_baseline_is_detected();
    test_interleaved_many_rounds();
    printf("\n%s (%d failures)\n", g_failures == 0 ? "PASS" : "FAIL", g_failures);
    return g_failures == 0 ? 0 : 1;
}
