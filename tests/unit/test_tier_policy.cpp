#include "loom/tier_policy.hpp"

#include <cstdio>
#include <vector>

using namespace loom;

namespace {

int g_failures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        ++g_failures;
    }
}

void test_cold_scratch_does_not_evict_hot_perm() {
    ExpertCachePolicy pol;
    check(pol.init(/*L=*/2, /*E=*/16, /*K=*/4, /*perm=*/4, /*scratch=*/4, /*win=*/64), "init ok");

    // Pre-fill permanent slots with hot experts 0..3.
    for (uint32_t s = 0; s < 4; ++s) pol.mark_resident(0, s, static_cast<int32_t>(s));
    int32_t req1[4] = {0, 1, 2, 3};
    int32_t slots[4] = {};
    std::vector<ExpertCachePolicy::CopyOp> copies;
    check(pol.resolve_layer(0, req1, 4, slots, copies), "resolve hot hit");
    check(copies.empty(), "zero copies on full hot hit");
    pol.release_layer(0);

    // One-off cold burst 8,9,10,11 should go into scratch [4,8), leaving 0..3 untouched.
    int32_t cold[4] = {8, 9, 10, 11};
    check(pol.resolve_layer(0, cold, 4, slots, copies), "resolve cold burst");
    check(copies.size() == 4, "4 cold copies issued");
    for (size_t i = 0; i < 4; ++i) {
        check(!copies[i].is_promo && slots[i] >= 4 && slots[i] < 8, "cold miss staged in scratch");
    }
    check(pol.slot_of(0, 0) >= 0 && pol.slot_of(0, 3) >= 0, "hot perm experts preserved");
    pol.release_layer(0);

    // Repeat miss on 8 promotes it into permanent LRU slot [0,4).
    int32_t rep[4] = {8, 1, 2, 3};
    check(pol.resolve_layer(0, rep, 4, slots, copies), "resolve repeat miss");
    check(copies.size() == 1 && copies[0].is_promo && copies[0].expert == 8, "repeat miss promoted");
    check(pol.slot_of(0, 8) >= 0 && pol.slot_of(0, 8) < 4, "8 now in permanent slot");
    check(pol.slot_of(0, 0) == ExpertCachePolicy::kEmpty, "LRU victim 0 evicted");
    pol.release_layer(0);
}

void test_duplicate_ids_and_busy_invariant() {
    ExpertCachePolicy pol;
    check(pol.init(1, 8, 4, 2, 2, 64), "init ok");
    int32_t req[4] = {5, 5, 6, 6};
    int32_t slots[4] = {};
    std::vector<ExpertCachePolicy::CopyOp> copies;
    check(pol.resolve_layer(0, req, 4, slots, copies), "resolve with duplicates");
    check(copies.size() == 2, "only 2 copies for 4 duped entries");
    check(slots[0] == slots[1] && slots[2] == slots[3], "duplicates share identical slot");

    // While busy, prefetch must not steal active slots.
    int32_t preds[2] = {7, 4};
    std::vector<ExpertCachePolicy::CopyOp> pref;
    pol.plan_prefetch(0, preds, 2, 2, pref);
    check(pref.empty(), "prefetch skips busy slots");
    pol.release_layer(0);

    // After release, prefetch may place up to 2 predictions (none matching active tick if tick==stamp,
    // so bump tick via next layer or resolve on empty slot).
    ExpertCachePolicy pol2;
    check(pol2.init(1, 8, 2, 2, 2, 64), "init pol2");
    int32_t p2[2] = {3, 4};
    pol2.plan_prefetch(0, p2, 2, 2, pref);
    check(pref.size() == 2, "prefetch fills empty slots");
    pol2.release_layer(0);
    int32_t q[2] = {3, 4};
    check(pol2.resolve_layer(0, q, 2, slots, copies), "resolve after prefetch");
    check(copies.empty(), "prefetched experts count as zero-copy hits");
    check(pol2.stats().hits == 2, "stats recorded 2 hits");
    pol2.release_layer(0);
}

void test_out_of_range_and_full_residency() {
    ExpertCachePolicy pol;
    check(pol.init(1, 4, 2, 4, 2, 64), "init full residency clamps scratch to 0");
    check(pol.n_scratch() == 0 && pol.n_total() == 4, "n_scratch clamped");
    int32_t bad[2] = {0, 99};
    int32_t slots[2] = {};
    std::vector<ExpertCachePolicy::CopyOp> copies;
    check(!pol.resolve_layer(0, bad, 2, slots, copies), "rejects out-of-range expert id");
}

void test_fallback_when_all_cold_exceeds_scratch() {
    ExpertCachePolicy pol;
    check(pol.init(1, 16, 4, 4, 2, 64), "init small scratch");
    int32_t req[4] = {10, 11, 12, 13};
    int32_t slots[4] = {};
    std::vector<ExpertCachePolicy::CopyOp> copies;
    check(pol.resolve_layer(0, req, 4, slots, copies), "fallback steals perm slot when scratch exhausted");
    check(copies.size() == 4, "4 copies issued");
    for (int i = 0; i < 4; ++i) {
        for (int j = i + 1; j < 4; ++j) check(slots[i] != slots[j], "all 4 distinct slots");
    }
    pol.release_layer(0);
}

void test_per_layer_tick_and_pure_lru() {
    ExpertCachePolicy pol;
    check(pol.init(/*L=*/28, /*E=*/32, /*K=*/4, /*perm=*/8, /*scratch=*/4, /*win=*/4), "init per-layer win=4");
    for (uint32_t s = 0; s < 8; ++s) pol.mark_resident(0, s, static_cast<int32_t>(s));
    int32_t miss_l0[4] = {20, 1, 2, 3};
    int32_t slots[4] = {};
    std::vector<ExpertCachePolicy::CopyOp> copies;
    check(pol.resolve_layer(0, miss_l0, 4, slots, copies), "layer 0 initial cold miss");
    check(copies.size() == 1 && !copies[0].is_promo, "expert 20 staged in scratch");
    pol.release_layer(0);

    // Advance 27 other layers 3 times each (81 global calls, only 3 tokens on layer 0).
    int32_t other[4] = {0, 1, 2, 3};
    for (int t = 0; t < 3; ++t) {
        for (uint32_t l = 1; l < 28; ++l) {
            check(pol.resolve_layer(l, other, 4, slots, copies), "advance other layer");
            pol.release_layer(l);
        }
    }
    check(pol.layer_tick(0) == 1, "layer 0 tick unaffected by other layers");
    // Now on token 2 of layer 0 (delta=1 <= 4), expert 20 must promote!
    check(pol.resolve_layer(0, miss_l0, 4, slots, copies), "layer 0 repeat miss promotes");
    check(copies.size() == 1 && copies[0].is_promo && copies[0].expert == 20, "per-layer promote_window preserved");
    pol.release_layer(0);

    // Pure LRU mode (n_scratch == 0): every miss promotes directly with zero scratch stages.
    ExpertCachePolicy lru;
    check(lru.init(1, 16, 4, 8, 0, 64), "init pure LRU");
    int32_t req[4] = {10, 11, 12, 13};
    check(lru.resolve_layer(0, req, 4, slots, copies), "pure LRU resolve");
    check(copies.size() == 4 && lru.stats().scratch_stages == 0 && lru.stats().promotions == 4, "no scratch in pure LRU");
    lru.release_layer(0);
    check(lru.resolve_layer(0, req, 4, slots, copies), "pure LRU immediate hit");
    check(copies.empty() && lru.stats().hits == 4, "zero double-DMA on repeat");
    lru.release_layer(0);
}

void test_atomic_failure_and_sparse_verify() {
    ExpertCachePolicy pol;
    check(pol.init(1, 16, 4, 4, 0, 64), "init small pure LRU");
    for (uint32_t s = 0; s < 4; ++s) pol.mark_resident(0, s, static_cast<int32_t>(s));
    int32_t oob[4] = {10, 11, 99, 12};
    int32_t slots[4] = {};
    std::vector<ExpertCachePolicy::CopyOp> copies;
    check(!pol.resolve_layer(0, oob, 4, slots, copies), "OOB mid-array rejected");
    check(pol.slot_of(0, 10) == ExpertCachePolicy::kEmpty && pol.slot_of(0, 0) == 0, "OOB did not mutate slot_of");
    check(pol.stats().lookups == 0 && pol.layer_tick(0) == 0, "OOB did not mutate stats or tick");

    int32_t too_many[5] = {10, 11, 12, 13, 14};
    int32_t slots5[5] = {};
    check(!pol.resolve_layer(0, too_many, 5, slots5, copies), "capacity overflow rejected atomically");
    check(pol.slot_of(0, 10) == ExpertCachePolicy::kEmpty && pol.stats().lookups == 0, "overflow did not mutate state");

    // Sparse verify helpers: hits pinned, misses inserted only into unpinned slots.
    pol.begin_layer_step(0);
    check(pol.touch_resident_hit(0, 0) == 0, "verify hit on 0");
    check(pol.touch_resident_hit(0, 1) == 1, "verify hit on 1");
    check(pol.touch_resident_hit(0, 2) == 2, "verify hit on 2");
    check(pol.touch_resident_hit(0, 3) == 3, "verify hit on 3");
    check(pol.insert_if_unpinned(0, 12) == ExpertCachePolicy::kEmpty, "no eviction while all 4 busy");
    pol.release_layer(0);

    pol.begin_layer_step(0);
    check(pol.touch_resident_hit(0, 0) == 0, "pin slot 0");
    const int32_t ins = pol.insert_if_unpinned(0, 12);
    check(ins >= 1 && ins < 4, "miss cached in unpinned slot without touching hit 0");
    check(pol.slot_of(0, 0) == 0 && pol.slot_of(0, 12) == ins, "resident map updated");
    pol.release_layer(0);

    pol.reset_stats();
    check(pol.stats().lookups == 0 && pol.stats().hits == 0 && pol.stats().promotions == 0, "reset_stats clears counters");

    // Multi-token self-eviction regression: in one resolve_layer() batch, an early miss
    // must NOT evict an already-resident expert requested later in the same call.
    ExpertCachePolicy mp;
    check(mp.init(1, 16, 4, 4, 0, 64), "init multi-token self-evict test");
    for (uint32_t s = 0; s < 4; ++s) mp.mark_resident(0, s, static_cast<int32_t>(s));
    int32_t batch[4] = {10, 11, 0, 1}; // 0 and 1 are oldest LRU residents, requested AFTER misses 10, 11!
    check(mp.resolve_layer(0, batch, 4, slots, copies), "resolve batch with late hits");
    check(copies.size() == 2, "only 2 copies for 2 misses (late hits 0, 1 preserved)");
    check(mp.stats().hits == 2, "both late hits counted as hits, not self-evicted");
    check(mp.slot_of(0, 0) == 0 && mp.slot_of(0, 1) == 1, "late hits kept their original slots");
    mp.release_layer(0);
}

} // namespace

int main() {
    test_cold_scratch_does_not_evict_hot_perm();
    test_duplicate_ids_and_busy_invariant();
    test_out_of_range_and_full_residency();
    test_fallback_when_all_cold_exceeds_scratch();
    test_per_layer_tick_and_pure_lru();
    test_atomic_failure_and_sparse_verify();
    if (g_failures == 0) {
        std::printf("[test_tier_policy] ALL CHECKS PASSED\n");
        return 0;
    }
    std::fprintf(stderr, "[test_tier_policy] %d FAILURE(S)\n", g_failures);
    return 1;
}
