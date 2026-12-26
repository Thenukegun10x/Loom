"""Single-WG GPU-managed halving-LFU (LRU tie-break) paging planner for ExpertTier.

Resolves a batch of routed expert IDs (`TOPK_IDS [n_req]`, possibly containing
duplicates) directly on the GPU without host synchronization:
  1. Periodically halves per-expert frequency counters every 32 calls (hl=32)
     so the cache adapts cleanly across topic shifts.
  2. Pass 1 pre-pins all already-resident hits in the batch and increments their
     saturating frequency counters [0..15] so no hit can be evicted in the same step.
  3. Pass 2 resolves unique misses by picking the unpinned slot with the lowest
     `(freq, lru_stamp)` (empty slots always win first), updating device tables
     in place, and emitting `(expert, dst_slot, -1)` records into `OP_IDX` for
     `flydsl_expert_copy_batch_i32`.
  4. Trailing `OP_IDX` entries `[n_miss, max_moves)` are marked `-1` so fixed-grid
     copy blocks inside captured HIP Graphs exit immediately.

STATE layout (int32[3*E + 2*n_total + 5]):
  [0 .. E-1]                         locations[e]  (-1 if non-resident, else slot)
  [E .. 2*E-1]                       active_gen[e] (gen when pinned in current step)
  [2*E .. 2*E + n_total - 1]         owners[s]     (expert currently in slot s, or -1)
  [2*E + n_total .. 2*E+2*n_total-1] stamps[s]     (LRU tick of slot s)
  [2*E + 2*n_total + 0]              clock
  [2*E + 2*n_total + 1]              gen
  [2*E + 2*n_total + 2]              hits          (unique resident hits)
  [2*E + 2*n_total + 3]              misses        (cold expert loads)
  [2*E + 2*n_total + 4]              dup_reuses    (duplicate IDs within batch)
  [2*E + 2*n_total + 5 .. end]       freq[e]       (saturating hl=32 count [0..15])
"""

from __future__ import annotations

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith, scf

from linear_i4_w4a8 import _scf_for


def _scf_if(cond, then_fn):
    if_op = scf.IfOp(cond.ir_value(), [], has_else=False)
    with ir.InsertionPoint(if_op.then_block):
        then_fn()
        scf.yield_([])


def _scf_if_else(cond, then_fn, else_fn):
    if_op = scf.IfOp(cond.ir_value(), [], has_else=True)
    with ir.InsertionPoint(if_op.then_block):
        then_fn()
        scf.yield_([])
    with ir.InsertionPoint(if_op.else_block):
        else_fn()
        scf.yield_([])


def _scf_for_void(start: fx.Int32, stop: fx.Int32, body_fn):
    idx_ty = ir.IndexType.get()
    i32_ty = ir.IntegerType.get_signless(32)
    lb = arith.index_cast(idx_ty, start.ir_value())
    ub = arith.index_cast(idx_ty, stop.ir_value())
    st = arith.index_cast(idx_ty, fx.Int32(1).ir_value())
    for_op = scf.ForOp(lb, ub, st, [])
    with ir.InsertionPoint(for_op.body):
        iv = fx.Int32(arith.index_cast(i32_ty, for_op.induction_variable))
        body_fn(iv)
        scf.yield_([])


def make_expert_page_plan_launcher(dtype_str: str = "int32"):
    del dtype_str

    @flyc.kernel
    def _expert_page_plan_kernel(
        TOPK_IDS: fx.Pointer,
        STATE: fx.Pointer,
        SLOT_IDS: fx.Pointer,
        OP_IDX: fx.Pointer,
        n_req: fx.Int32,
        E: fx.Int32,
        n_total: fx.Int32,
        max_moves: fx.Int32,
    ):
        z = fx.Int32(0)
        one = fx.Int32(1)
        neg1 = fx.Int32(-1)
        three = fx.Int32(3)
        fifteen = fx.Int32(15)
        mask31 = fx.Int32(31)
        limit_val = fx.Int32(0x70000000)
        inf_val = fx.Int32(0x7FFFFFFF)

        loc_base = z
        act_base = E
        own_base = E + E
        st_base = own_base + n_total
        meta_base = st_base + n_total
        clk_idx = meta_base
        gen_idx = meta_base + one
        hits_idx = meta_base + fx.Int32(2)
        miss_idx = meta_base + fx.Int32(3)
        dup_idx = meta_base + fx.Int32(4)
        freq_base = meta_base + fx.Int32(5)

        def _store_s(idx, val):
            STATE[idx] = val

        def _store_slot(idx, val):
            SLOT_IDS[idx] = val

        def _bump_freq(e):
            f = STATE[freq_base + e]
            nf = (f < fifteen).select(f + one, fifteen)
            _store_s(freq_base + e, nf)

        # Advance batch pin generation (with overflow wrap guard).
        next_gen = STATE[gen_idx] + one

        def _wrap_gen():
            _scf_for_void(z, E, lambda i: _store_s(act_base + i, z))
            _store_s(gen_idx, one)

        def _keep_gen():
            _store_s(gen_idx, next_gen)

        _scf_if_else(next_gen >= limit_val, _wrap_gen, _keep_gen)
        cur_gen = STATE[gen_idx]

        # Halve frequency counters every 32 calls (hl=32) for topic adaptation.
        do_decay = fx.Int32(arith.andi(cur_gen.ir_value(), mask31.ir_value())) == z

        def _decay_freqs():
            _scf_for_void(
                z,
                E,
                lambda i: _store_s(
                    freq_base + i,
                    fx.Int32(arith.shrui(STATE[freq_base + i].ir_value(), one.ir_value())),
                ),
            )

        _scf_if(do_decay, _decay_freqs)

        # Pass 1: pre-pin all already-resident experts in this batch.
        def _pass1(r):
            e = TOPK_IDS[r]
            bad_e = (e < z) | (e >= E)

            def _on_bad():
                _store_slot(r, z)

            def _on_good():
                ag = STATE[act_base + e]

                def _on_dup():
                    _store_s(dup_idx, STATE[dup_idx] + one)
                    _store_slot(r, STATE[loc_base + e])

                def _on_first():
                    s = STATE[loc_base + e]

                    def _on_hit():
                        _store_s(act_base + e, cur_gen)
                        clk = STATE[clk_idx] + one
                        _store_s(clk_idx, clk)
                        _store_s(st_base + s, clk)
                        _bump_freq(e)
                        _store_s(hits_idx, STATE[hits_idx] + one)
                        _store_slot(r, s)

                    def _on_miss_mark():
                        _store_slot(r, neg1)

                    _scf_if_else(s >= z, _on_hit, _on_miss_mark)

                _scf_if_else(ag == cur_gen, _on_dup, _on_first)

            _scf_if_else(bad_e, _on_bad, _on_good)

        _scf_for_void(z, n_req, _pass1)

        # Pass 2: resolve unique misses via oldest unpinned LRU victim scan.
        def _pass2(r, acc):
            cur_m = acc[0]
            existing = SLOT_IDS[r]
            need_resolve = existing < z
            if_op = scf.IfOp(need_resolve.ir_value(), [ir.IntegerType.get_signless(32)], has_else=True)
            with ir.InsertionPoint(if_op.then_block):
                e = TOPK_IDS[r]
                s_now = STATE[loc_base + e]
                if_dup = scf.IfOp((s_now >= z).ir_value(), [ir.IntegerType.get_signless(32)], has_else=True)
                with ir.InsertionPoint(if_dup.then_block):
                    _store_s(dup_idx, STATE[dup_idx] + one)
                    _store_slot(r, s_now)
                    scf.yield_([cur_m.ir_value()])
                with ir.InsertionPoint(if_dup.else_block):
                    def _scan(cand, sc):
                        v_best = sc[0]
                        f_best = sc[1]
                        o_best = sc[2]
                        ow = STATE[own_base + cand]
                        st = STATE[st_base + cand]
                        is_empty = ow < z
                        safe_ow = is_empty.select(z, ow)
                        ow_pinned = (~is_empty) & (STATE[act_base + safe_ow] == cur_gen)
                        cf = is_empty.select(neg1, STATE[freq_base + safe_ow])
                        cs = is_empty.select(neg1, st)
                        better = (cf < f_best) | ((cf == f_best) & (cs < o_best))
                        take = (~ow_pinned) & better
                        return [
                            take.select(cand, v_best),
                            take.select(cf, f_best),
                            take.select(cs, o_best),
                        ]

                    found = _scf_for(z, n_total, one, [neg1, inf_val, inf_val], _scan)
                    victim_slot = found[0]
                    if_vic = scf.IfOp((victim_slot >= z).ir_value(), [ir.IntegerType.get_signless(32)], has_else=True)
                    with ir.InsertionPoint(if_vic.then_block):
                        old_e = STATE[own_base + victim_slot]
                        _scf_if(old_e >= z, lambda: _store_s(loc_base + old_e, neg1))
                        _store_s(loc_base + e, victim_slot)
                        _store_s(own_base + victim_slot, e)
                        _store_s(act_base + e, cur_gen)
                        clk = STATE[clk_idx] + one
                        _store_s(clk_idx, clk)
                        _store_s(st_base + victim_slot, clk)
                        _bump_freq(e)
                        _store_s(miss_idx, STATE[miss_idx] + one)
                        _store_slot(r, victim_slot)

                        def _emit_copy():
                            ob = cur_m * three
                            OP_IDX[ob] = e
                            OP_IDX[ob + one] = victim_slot
                            OP_IDX[ob + fx.Int32(2)] = neg1

                        _scf_if(cur_m < max_moves, _emit_copy)
                        scf.yield_([(cur_m + one).ir_value()])
                    with ir.InsertionPoint(if_vic.else_block):
                        _store_slot(r, z)
                        scf.yield_([cur_m.ir_value()])
                    scf.yield_([if_vic.results[0]])
                scf.yield_([if_dup.results[0]])
            with ir.InsertionPoint(if_op.else_block):
                scf.yield_([cur_m.ir_value()])
            return [fx.Int32(if_op.results[0])]

        n_miss = _scf_for(z, n_req, one, [z], _pass2)[0]

        # Deactivate trailing copy descriptors so fixed-grid copy blocks exit immediately.
        _scf_for_void(n_miss, max_moves, lambda m: OP_IDX.__setitem__(m * three, neg1))

        # Clock wrap guard: re-base stamps when clock nears INT32_MAX.
        def _renorm_clock():
            min_st = _scf_for(
                z,
                n_total,
                one,
                [inf_val],
                lambda cand, sc: [(STATE[st_base + cand] < sc[0]).select(STATE[st_base + cand], sc[0])],
            )[0]
            _scf_for_void(z, n_total, lambda cand: _store_s(st_base + cand, STATE[st_base + cand] - min_st))
            _store_s(clk_idx, STATE[clk_idx] - min_st)

        _scf_if(STATE[clk_idx] >= limit_val, _renorm_clock)

    @flyc.jit
    def launch_expert_page_plan(
        TOPK_IDS: fx.Pointer,
        STATE: fx.Pointer,
        SLOT_IDS: fx.Pointer,
        OP_IDX: fx.Pointer,
        n_req: fx.Int32,
        E: fx.Int32,
        n_total: fx.Int32,
        max_moves: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        _expert_page_plan_kernel(
            TOPK_IDS,
            STATE,
            SLOT_IDS,
            OP_IDX,
            n_req,
            E,
            n_total,
            max_moves,
        ).launch(
            grid=(1, 1, 1),
            block=(1, 1, 1),
            stream=stream,
        )

    def sample_args():
        p = flyc.from_c_void_p(fx.Int32, None, assumed_align=16)
        return (
            p, p, p, p,
            fx.Int32(16), fx.Int32(160), fx.Int32(62), fx.Int32(16),
            fx.Stream(None),
        )

    return launch_expert_page_plan, sample_args
