#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace loom {

// Pure-CPU MoE expert cache policy (no HIP dependency; unit-tested directly).
//
// Each MoE layer owns a disjoint slot range [0, n_perm + n_scratch):
//   - [0, n_perm)               : permanent LRU cache slots
//   - [n_perm, n_perm+n_scratch): non-evicting demand scratch slots for cold
//                                 first-time misses so one-off experts never
//                                 evict hot permanent residents (Basalt-style).
//
// Invariant: resolve_layer() never evicts a slot with `busy == true` or
// `stamp == tick` (used by the currently executing lookup).
class ExpertCachePolicy {
public:
    static constexpr uint32_t kDefaultPromoteWindow = 64u;
    static constexpr int32_t kEmpty = -1;

    struct CopyOp {
        int32_t slot = -1;
        int32_t expert = -1;
        bool is_promo = false;
    };

    struct Stats {
        uint64_t lookups = 0;
        uint64_t hits = 0;
        uint64_t cold_misses = 0;
        uint64_t promotions = 0;
        uint64_t scratch_stages = 0;
        uint64_t evictions = 0;
        uint64_t dup_reuses = 0;
        uint64_t prefetches_issued = 0;
        uint64_t prefetches_skipped = 0;
    };

    bool init(uint32_t n_layers, uint32_t n_experts, uint32_t top_k,
              uint32_t n_perm, uint32_t n_scratch,
              uint32_t promote_window = kDefaultPromoteWindow) {
        if (n_layers == 0 || n_experts == 0 || top_k == 0) return false;
        if (n_perm > n_experts) n_perm = n_experts;
        if (n_perm + n_scratch == 0) return false;
        // Full residency requires no scratch slots.
        if (n_perm == n_experts) n_scratch = 0;

        n_layers_ = n_layers;
        n_experts_ = n_experts;
        top_k_ = top_k;
        n_perm_ = n_perm;
        n_scratch_ = n_scratch;
        n_total_ = n_perm_ + n_scratch_;
        promote_window_ = promote_window;
        stats_ = Stats{};

        const size_t total_pairs = static_cast<size_t>(n_layers_) * n_experts_;
        const size_t total_slots = static_cast<size_t>(n_layers_) * n_total_;
        layer_tick_.assign(n_layers_, 0u);
        slot_of_.assign(total_pairs, kEmpty);
        last_miss_.assign(total_pairs, 0u);
        slot_owner_.assign(total_slots, kEmpty);
        slot_stamp_.assign(total_slots, 0u);
        slot_busy_.assign(total_slots, 0u);
        scratch_cursor_.assign(n_layers_, 0u);
        return true;
    }

    void reset() {
        stats_ = Stats{};
        std::fill(layer_tick_.begin(), layer_tick_.end(), 0u);
        std::fill(slot_of_.begin(), slot_of_.end(), kEmpty);
        std::fill(last_miss_.begin(), last_miss_.end(), 0u);
        std::fill(slot_owner_.begin(), slot_owner_.end(), kEmpty);
        std::fill(slot_stamp_.begin(), slot_stamp_.end(), 0u);
        std::fill(slot_busy_.begin(), slot_busy_.end(), 0u);
        std::fill(scratch_cursor_.begin(), scratch_cursor_.end(), 0u);
    }

    void reset_stats() {
        stats_ = Stats{};
    }

    // Resolves `req_ids[0..n_req)` for one layer into slot indices in [0, n_total_).
    // Strictly atomic: validates bounds and slot capacity before mutating cache state.
    // Duplicates within a single call reuse the already-assigned slot and emit no extra CopyOp.
    bool resolve_layer(uint32_t layer, const int32_t* req_ids, size_t n_req,
                       int32_t* out_slots, std::vector<CopyOp>& out_copies) {
        out_copies.clear();
        if (layer >= n_layers_ || (!req_ids && n_req > 0) || (!out_slots && n_req > 0)) {
            return false;
        }
        const size_t pair_base = static_cast<size_t>(layer) * n_experts_;
        const size_t slot_base = static_cast<size_t>(layer) * n_total_;

        // Pre-validate expert IDs and capacity before mutating any state.
        if (call_slot_.size() < n_experts_) call_slot_.assign(n_experts_, kEmpty);
        touched_experts_.clear();
        size_t unique_req = 0;
        for (size_t i = 0; i < n_req; ++i) {
            const int32_t e = req_ids[i];
            if (e < 0 || static_cast<uint32_t>(e) >= n_experts_) {
                for (int32_t te : touched_experts_) call_slot_[static_cast<size_t>(te)] = kEmpty;
                return false;
            }
            if (call_slot_[static_cast<size_t>(e)] == kEmpty) {
                call_slot_[static_cast<size_t>(e)] = 1; // temp seen marker
                touched_experts_.push_back(e);
                ++unique_req;
            }
        }
        const uint64_t now = layer_tick_[layer] + 1u;
        size_t available_slots = 0;
        for (uint32_t s = 0; s < n_total_; ++s) {
            const size_t sidx = slot_base + s;
            if (slot_busy_[sidx] == 0u && slot_stamp_[sidx] != now) ++available_slots;
        }
        // Reset temp seen markers before resolving (already-hit slots count as available for themselves).
        size_t already_resident_unbusy = 0;
        size_t already_resident_busy = 0;
        for (int32_t e : touched_experts_) {
            call_slot_[static_cast<size_t>(e)] = kEmpty;
            const int32_t s = slot_of_[pair_base + static_cast<size_t>(e)];
            if (s != kEmpty) {
                if (slot_busy_[slot_base + static_cast<size_t>(s)] != 0u) ++already_resident_busy;
                else ++already_resident_unbusy;
            }
        }
        const size_t misses_needed = unique_req - (already_resident_unbusy + already_resident_busy);
        const size_t free_for_misses = available_slots >= already_resident_unbusy
                                           ? (available_slots - already_resident_unbusy)
                                           : 0u;
        if (misses_needed > free_for_misses) {
            return false;
        }
        // Pre-pin all already-resident requested experts BEFORE allocating victims
        // for misses so an earlier miss in a multi-token batch (M > 1) never evicts
        // a hot expert needed by a later token in the very same resolve_layer() call.
        layer_tick_[layer] = now;
        for (int32_t e : touched_experts_) {
            const int32_t s = slot_of_[pair_base + static_cast<size_t>(e)];
            if (s != kEmpty) {
                const size_t sidx = slot_base + static_cast<size_t>(s);
                slot_stamp_[sidx] = now;
                slot_busy_[sidx] = 1u;
            }
        }
        touched_experts_.clear();

        for (size_t i = 0; i < n_req; ++i) {
            const int32_t e = req_ids[i];
            ++stats_.lookups;

            if (call_slot_[static_cast<size_t>(e)] != kEmpty) {
                out_slots[i] = call_slot_[static_cast<size_t>(e)];
                ++stats_.dup_reuses;
                continue;
            }

            const size_t pidx = pair_base + static_cast<size_t>(e);
            int32_t s = slot_of_[pidx];
            if (s != kEmpty) {
                // Permanent cache hit (also covers a prior LES prefetch hit!).
                slot_stamp_[slot_base + static_cast<size_t>(s)] = now;
                slot_busy_[slot_base + static_cast<size_t>(s)] = 1u;
                out_slots[i] = s;
                call_slot_[static_cast<size_t>(e)] = s;
                touched_experts_.push_back(e);
                ++stats_.hits;
                continue;
            }

            // Miss: decide whether to promote into [0, n_perm_) or stage into scratch.
            const uint64_t prev_miss = last_miss_[pidx];
            const bool repeat = (prev_miss != 0u) && ((now + 1u - prev_miss) <= promote_window_);
            // Also promote immediately if no scratch slots exist (pure LRU mode).
            const bool try_perm = (n_perm_ > 0) && (repeat || n_scratch_ == 0 || has_empty_perm(layer));

            int32_t chosen = kEmpty;
            bool is_promo = false;
            if (try_perm) {
                chosen = pick_lru_perm_victim(layer, now);
                if (chosen != kEmpty) is_promo = true;
            }
            if (chosen == kEmpty && n_scratch_ > 0) {
                chosen = pick_scratch_slot(layer, now);
            }
            if (chosen == kEmpty) {
                // Fallback: scratch exhausted (e.g. n_req > n_scratch), take LRU perm victim.
                chosen = pick_lru_perm_victim(layer, now);
                if (chosen != kEmpty) is_promo = true;
            }
            const size_t sidx = slot_base + static_cast<size_t>(chosen);
            if (is_promo) {
                const int32_t old_e = slot_owner_[sidx];
                if (old_e != kEmpty) {
                    slot_of_[pair_base + static_cast<size_t>(old_e)] = kEmpty;
                    ++stats_.evictions;
                }
                slot_owner_[sidx] = e;
                slot_of_[pidx] = chosen;
                ++stats_.promotions;
            } else {
                // Scratch slots are stateless across tokens: never enter slot_of_.
                ++stats_.scratch_stages;
            }
            slot_stamp_[sidx] = now;
            slot_busy_[sidx] = 1u;
            last_miss_[pidx] = now + 1u;

            out_slots[i] = chosen;
            call_slot_[static_cast<size_t>(e)] = chosen;
            touched_experts_.push_back(e);
            out_copies.push_back(CopyOp{chosen, e, is_promo});
            ++stats_.cold_misses;
        }

        for (int32_t e : touched_experts_) {
            call_slot_[static_cast<size_t>(e)] = kEmpty;
        }
        return true;
    }

    // Sparse multi-token verify helpers (when verify executes against an external
    // full-width staging buffer [0..n_experts) while keeping the permanent LRU warm):
    //   1. Call begin_layer_step(layer) once per layer invocation.
    //   2. Call touch_resident_hit(layer, e) for each unique expert; returns slot >= 0
    //      if already resident in [0, n_perm_) (and pins it busy for this step), else kEmpty.
    //   3. Call insert_if_unpinned(layer, e) for misses to optionally cache into an
    //      unpinned permanent LRU slot; returns slot >= 0 if assigned, else kEmpty.
    uint64_t begin_layer_step(uint32_t layer) {
        if (layer >= n_layers_) return 0u;
        return ++layer_tick_[layer];
    }

    int32_t touch_resident_hit(uint32_t layer, int32_t expert, bool count_stats = true) {
        if (layer >= n_layers_ || expert < 0 || static_cast<uint32_t>(expert) >= n_experts_) return kEmpty;
        if (count_stats) ++stats_.lookups;
        const size_t pair_base = static_cast<size_t>(layer) * n_experts_;
        const int32_t s = slot_of_[pair_base + static_cast<size_t>(expert)];
        if (s == kEmpty || static_cast<uint32_t>(s) >= n_perm_) {
            if (count_stats) ++stats_.cold_misses;
            return kEmpty;
        }
        const size_t sidx = static_cast<size_t>(layer) * n_total_ + static_cast<size_t>(s);
        slot_stamp_[sidx] = layer_tick_[layer];
        slot_busy_[sidx] = 1u;
        if (count_stats) ++stats_.hits;
        return s;
    }

    int32_t insert_if_unpinned(uint32_t layer, int32_t expert) {
        if (layer >= n_layers_ || n_perm_ == 0 || expert < 0 || static_cast<uint32_t>(expert) >= n_experts_) {
            return kEmpty;
        }
        const size_t pair_base = static_cast<size_t>(layer) * n_experts_;
        const size_t pidx = pair_base + static_cast<size_t>(expert);
        if (slot_of_[pidx] != kEmpty) return slot_of_[pidx];
        const uint64_t now = layer_tick_[layer];
        const int32_t vic = pick_lru_perm_victim(layer, now);
        if (vic == kEmpty) return kEmpty;
        const size_t sidx = static_cast<size_t>(layer) * n_total_ + static_cast<size_t>(vic);
        const int32_t old_e = slot_owner_[sidx];
        if (old_e != kEmpty) {
            slot_of_[pair_base + static_cast<size_t>(old_e)] = kEmpty;
            ++stats_.evictions;
        }
        slot_owner_[sidx] = expert;
        slot_of_[pidx] = vic;
        slot_stamp_[sidx] = now;
        slot_busy_[sidx] = 1u;
        ++stats_.promotions;
        return vic;
    }

    // Best-effort speculative prefetch (e.g. MiniCPM-style LES hints for layer L+1).
    // Never evicts busy slots or slots touched in the current layer tick.
    void plan_prefetch(uint32_t layer, const int32_t* pred_ids, size_t n_pred,
                       size_t max_copies, std::vector<CopyOp>& out_copies) {
        out_copies.clear();
        if (layer >= n_layers_ || n_perm_ == 0 || !pred_ids || max_copies == 0) return;
        const size_t pair_base = static_cast<size_t>(layer) * n_experts_;
        const size_t slot_base = static_cast<size_t>(layer) * n_total_;
        const uint64_t cur_tick = layer_tick_[layer];
        for (size_t i = 0; i < n_pred && out_copies.size() < max_copies; ++i) {
            const int32_t e = pred_ids[i];
            if (e < 0 || static_cast<uint32_t>(e) >= n_experts_) continue;
            const size_t pidx = pair_base + static_cast<size_t>(e);
            if (slot_of_[pidx] != kEmpty) continue; // Already resident.
            const int32_t vic = pick_lru_perm_victim(layer, cur_tick);
            if (vic == kEmpty) {
                ++stats_.prefetches_skipped;
                break;
            }
            const size_t sidx = slot_base + static_cast<size_t>(vic);
            const int32_t old_e = slot_owner_[sidx];
            if (old_e != kEmpty) {
                slot_of_[pair_base + static_cast<size_t>(old_e)] = kEmpty;
                ++stats_.evictions;
            }
            slot_owner_[sidx] = e;
            slot_of_[pidx] = vic;
            slot_stamp_[sidx] = cur_tick;
            slot_busy_[sidx] = 1u;
            out_copies.push_back(CopyOp{vic, e, true});
            ++stats_.prefetches_issued;
        }
    }

    // Marks all slots in `layer` unpinned once the GPU finishes reading them.
    void release_layer(uint32_t layer) {
        if (layer >= n_layers_) return;
        const size_t slot_base = static_cast<size_t>(layer) * n_total_;
        for (uint32_t s = 0; s < n_total_; ++s) {
            slot_busy_[slot_base + s] = 0u;
        }
    }

    int32_t slot_of(uint32_t layer, int32_t expert) const {
        if (layer >= n_layers_ || expert < 0 || static_cast<uint32_t>(expert) >= n_experts_) {
            return kEmpty;
        }
        return slot_of_[static_cast<size_t>(layer) * n_experts_ + static_cast<size_t>(expert)];
    }

    int32_t slot_owner(uint32_t layer, uint32_t slot) const {
        if (layer >= n_layers_ || slot >= n_total_) return kEmpty;
        return slot_owner_[static_cast<size_t>(layer) * n_total_ + slot];
    }

    uint64_t slot_stamp(uint32_t layer, uint32_t slot) const {
        if (layer >= n_layers_ || slot >= n_total_) return 0u;
        return slot_stamp_[static_cast<size_t>(layer) * n_total_ + slot];
    }

    void clear_layer_lru(uint32_t layer) {
        if (layer >= n_layers_) return;
        const size_t pair_base = static_cast<size_t>(layer) * n_experts_;
        const size_t slot_base = static_cast<size_t>(layer) * n_total_;
        for (uint32_t e = 0; e < n_experts_; ++e) slot_of_[pair_base + e] = kEmpty;
        for (uint32_t s = 0; s < n_total_; ++s) {
            slot_owner_[slot_base + s] = kEmpty;
            slot_stamp_[slot_base + s] = 0u;
            slot_busy_[slot_base + s] = 0u;
        }
        layer_tick_[layer] = 0u;
    }

    void restore_slot(uint32_t layer, uint32_t slot, int32_t expert, uint64_t stamp) {
        if (layer >= n_layers_ || slot >= n_total_) return;
        const size_t pair_base = static_cast<size_t>(layer) * n_experts_;
        const size_t slot_base = static_cast<size_t>(layer) * n_total_;
        slot_owner_[slot_base + slot] = expert;
        slot_stamp_[slot_base + slot] = stamp;
        slot_busy_[slot_base + slot] = 0u;
        if (expert >= 0 && static_cast<uint32_t>(expert) < n_experts_) {
            slot_of_[pair_base + static_cast<size_t>(expert)] = static_cast<int32_t>(slot);
        }
        if (stamp > layer_tick_[layer]) layer_tick_[layer] = stamp;
    }

    uint32_t n_layers() const { return n_layers_; }
    uint32_t n_experts() const { return n_experts_; }
    uint32_t top_k() const { return top_k_; }
    uint32_t n_perm() const { return n_perm_; }
    uint32_t n_scratch() const { return n_scratch_; }
    uint32_t n_total() const { return n_total_; }
    uint64_t layer_tick(uint32_t layer) const {
        return layer < layer_tick_.size() ? layer_tick_[layer] : 0u;
    }
    const Stats& stats() const { return stats_; }

    // Pre-populate permanent slots in ascending expert order (optional warm fill).
    void mark_resident(uint32_t layer, uint32_t slot, int32_t expert) {
        if (layer >= n_layers_ || slot >= n_perm_ || expert < 0 || static_cast<uint32_t>(expert) >= n_experts_) return;
        const size_t pair_base = static_cast<size_t>(layer) * n_experts_;
        const size_t slot_base = static_cast<size_t>(layer) * n_total_;
        const int32_t old = slot_owner_[slot_base + slot];
        if (old != kEmpty) slot_of_[pair_base + static_cast<size_t>(old)] = kEmpty;
        slot_owner_[slot_base + slot] = expert;
        slot_of_[pair_base + static_cast<size_t>(expert)] = static_cast<int32_t>(slot);
        slot_stamp_[slot_base + slot] = layer_tick_[layer];
        slot_busy_[slot_base + slot] = 0u;
    }

private:
    bool has_empty_perm(uint32_t layer) const {
        const size_t slot_base = static_cast<size_t>(layer) * n_total_;
        for (uint32_t s = 0; s < n_perm_; ++s) {
            if (slot_busy_[slot_base + s] == 0u && slot_owner_[slot_base + s] == kEmpty) return true;
        }
        return false;
    }

    int32_t pick_lru_perm_victim(uint32_t layer, uint64_t cur_tick) const {
        const size_t slot_base = static_cast<size_t>(layer) * n_total_;
        int32_t best_slot = kEmpty;
        uint64_t best_stamp = std::numeric_limits<uint64_t>::max();
        for (uint32_t s = 0; s < n_perm_; ++s) {
            const size_t sidx = slot_base + s;
            if (slot_busy_[sidx] != 0u) continue;
            const int32_t owner = slot_owner_[sidx];
            if (owner == kEmpty) return static_cast<int32_t>(s);
            const uint64_t st = slot_stamp_[sidx];
            if (st == cur_tick) continue; // In-use by this lookup.
            if (st < best_stamp) {
                best_stamp = st;
                best_slot = static_cast<int32_t>(s);
            }
        }
        return best_slot;
    }

    int32_t pick_scratch_slot(uint32_t layer, uint64_t cur_tick) {
        const size_t slot_base = static_cast<size_t>(layer) * n_total_;
        uint32_t& cur = scratch_cursor_[layer];
        for (uint32_t step = 0; step < n_scratch_; ++step) {
            const uint32_t rel = (cur + step) % n_scratch_;
            const uint32_t s = n_perm_ + rel;
            const size_t sidx = slot_base + s;
            if (slot_busy_[sidx] != 0u) continue;
            if (slot_stamp_[sidx] == cur_tick) continue;
            cur = (rel + 1u) % n_scratch_;
            return static_cast<int32_t>(s);
        }
        return kEmpty;
    }

    uint32_t n_layers_ = 0;
    uint32_t n_experts_ = 0;
    uint32_t top_k_ = 0;
    uint32_t n_perm_ = 0;
    uint32_t n_scratch_ = 0;
    uint32_t n_total_ = 0;
    uint32_t promote_window_ = kDefaultPromoteWindow;
    Stats stats_{};

    std::vector<uint64_t> layer_tick_;
    std::vector<int32_t> slot_of_;
    std::vector<uint64_t> last_miss_;
    std::vector<int32_t> slot_owner_;
    std::vector<uint64_t> slot_stamp_;
    std::vector<uint8_t> slot_busy_;
    std::vector<uint32_t> scratch_cursor_;
    std::vector<int32_t> call_slot_;
    std::vector<int32_t> touched_experts_;
};

} // namespace loom
