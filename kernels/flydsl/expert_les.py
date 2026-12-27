"""GPU-side LES tap/doorbell and non-polluting prefetch-aware paging planner.

Two tiny single-thread HIP-Graph-safe kernels for single-graph RAM+VRAM LES:
  1. `les_tap_f32`: copies `n_words` 32-bit words from device SRC to mapped
     pinned host DST+dst_off, then optionally issues a system-scope release
     fence + doorbell write (`*DOORBELL_OUT = *SEQ_IN`) so a CPU worker thread
     wakes up mid-forward (e.g., at ridx=15 while L16..L19 keep running).
  2. `expert_page_plan_les`: extends `hLFU32` (`expert_page.py`) with `pf_k`
     dedicated non-polluting prefetch slots held inside the same VRAM pool.
     On entry, writes `pf_enter = seq` (system release) and waits for
     `pf_done >= seq` (system acquire, zero wait when async H2D already beat
     L20). Pass 1 checks perm hits and prefetch hits. Pass 2 loads remaining
     demand misses only into `slot_role == 0` (perm) slots. Pass 3 promotes
     every hit prefetch slot into perm via a zero-copy logical slot-ID swap.

STATE layout (int32[3*E + 3*n_total + 5 + pf_k]):
  [0 .. E-1]                           locations[e]  (-1 if not in perm, else slot)
  [E .. 2*E-1]                         active_gen[e] (gen when pinned in current step)
  [2*E .. 2*E + nt - 1]                owners[s]     (expert in perm slot s, or -1)
  [2*E + nt .. 2*E + 2*nt - 1]         stamps[s]     (LRU tick of slot s)
  [2*E + 2*nt + 0..4]                  clock, gen, hits, misses, dups
  [2*E + 2*nt + 5 .. 3*E + 2*nt + 4]   freq[e]       (hl=32 saturating count [0..15])
  [3*E + 2*nt + 5 .. 3*E + 3*nt + 4]   slot_role[s]  (0 = perm, 1 = pf)
  [3*E + 3*nt + 5 .. end]              pf_used[p]    (0/1 scratch per step)

PF_META layout (mapped pinned host int32[6 + 3*pf_k]):
  [0]                      pf_enter     (written by GPU on entry = cur_seq)
  [1]                      pf_done      (written by CPU when layer j copies complete)
  [2 .. 2+pf_k-1]          pf_slots[p]  (VRAM slot index owned by pf slot p; swapped by GPU)
  [2+pf_k .. 2+2*pf_k-1]   pf_ids[p]    (logical expert ID loaded by CPU, or -1)
  [2+2*pf_k .. 2+3*pf_k-1] pf_seq[p]    (step seq when pf_ids[p] is valid)
  [2+3*pf_k + 0]           pf_hit_cnt   (cumulative prefetch hits)
  [2+3*pf_k + 1]           pf_swap_cnt  (cumulative zero-copy pf->perm swaps)
  [2+3*pf_k + 2]           pf_early_cnt (times pf_done >= seq on first poll)
  [2+3*pf_k + 3]           pf_spin_sum  (cumulative poll iterations waited)
"""

from __future__ import annotations

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith, scf
from flydsl.expr import llvm as fllvm

from linear_i4_w4a8 import _scf_for
from expert_page import _scf_if, _scf_if_else, _scf_for_void


def make_les_tap_launcher(dtype_str: str = "fp32"):
    del dtype_str

    @flyc.kernel
    def _les_tap_kernel(
        SRC: fx.Pointer,
        DST: fx.Pointer,
        SEQ_IN: fx.Pointer,
        DOORBELL_OUT: fx.Pointer,
        src_off: fx.Int32,
        dst_off: fx.Int32,
        n_words: fx.Int32,
        ring_doorbell: fx.Int32,
    ):
        # Single wave32 (32 lanes): coalesced 128-byte burst stores to mapped host RAM.
        z = fx.Int32(0)
        tid = fx.Int32(fx.thread_idx.x)
        stride = fx.Int32(32)

        def _copy_step(i):
            idx = i * stride + tid
            _scf_if(idx < n_words, lambda: DST.__setitem__(dst_off + idx, SRC[src_off + idx]))

        n_iters = fx.Int32(arith.shrui((n_words + fx.Int32(31)).ir_value(), fx.Int32(5).ir_value()))
        _scf_for_void(z, n_iters, _copy_step)
        # Mapped-pinned writes must be flushed system-scope even for taps that do
        # not ring the doorbell; otherwise the CPU worker can read stale taps.
        fllvm.memory_fence(
            syncscope=fllvm.SyncScope.System,
            ordering=fllvm.AtomicOrdering.Release,
        )

        def _ring():
            def _t0():
                cur_seq = fllvm.generic_load(
                    SEQ_IN,
                    dtype=fx.Int32,
                    memory_order=fllvm.AtomicOrdering.Acquire,
                    syncscope=fllvm.SyncScope.System,
                )
                fllvm.generic_store(
                    DOORBELL_OUT,
                    cur_seq,
                    memory_order=fllvm.AtomicOrdering.Release,
                    syncscope=fllvm.SyncScope.System,
                )

            _scf_if(tid == z, _t0)

        _scf_if(ring_doorbell != z, _ring)

    @flyc.jit
    def launch_les_tap(
        SRC: fx.Pointer,
        DST: fx.Pointer,
        SEQ_IN: fx.Pointer,
        DOORBELL_OUT: fx.Pointer,
        src_off: fx.Int32,
        dst_off: fx.Int32,
        n_words: fx.Int32,
        ring_doorbell: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        _les_tap_kernel(
            SRC, DST, SEQ_IN, DOORBELL_OUT,
            src_off, dst_off, n_words, ring_doorbell,
        ).launch(grid=(1, 1, 1), block=(32, 1, 1), stream=stream)

    def sample_args():
        p = flyc.from_c_void_p(fx.Int32, None, assumed_align=16)
        return (
            p, p, p, p,
            fx.Int32(0), fx.Int32(0), fx.Int32(128), fx.Int32(0),
            fx.Stream(None),
        )

    return launch_les_tap, sample_args


def make_expert_page_plan_les_launcher(dtype_str: str = "int32"):
    del dtype_str

    @flyc.kernel
    def _expert_page_plan_les_kernel(
        TOPK_IDS: fx.Pointer,
        STATE: fx.Pointer,
        SLOT_IDS: fx.Pointer,
        OP_IDX: fx.Pointer,
        PF_META: fx.Pointer,
        SEQ_IN: fx.Pointer,
        n_req: fx.Int32,
        E: fx.Int32,
        n_total: fx.Int32,
        max_moves: fx.Int32,
        pf_k: fx.Int32,
    ):
        z = fx.Int32(0)
        one = fx.Int32(1)
        two = fx.Int32(2)
        neg1 = fx.Int32(-1)
        three = fx.Int32(3)
        fifteen = fx.Int32(15)
        mask31 = fx.Int32(31)
        limit_val = fx.Int32(0x70000000)
        inf_val = fx.Int32(0x7FFFFFFF)
        max_spins = fx.Int32(50000000)

        loc_base = z
        act_base = E
        own_base = E + E
        st_base = own_base + n_total
        meta_base = st_base + n_total
        clk_idx = meta_base
        gen_idx = meta_base + one
        hits_idx = meta_base + two
        miss_idx = meta_base + three
        dup_idx = meta_base + fx.Int32(4)
        freq_base = meta_base + fx.Int32(5)
        role_base = freq_base + E
        pf_used_base = role_base + n_total

        pf_slots_base = two
        pf_ids_base = pf_slots_base + pf_k
        pf_seq_base = pf_ids_base + pf_k
        pf_hit_idx = pf_seq_base + pf_k
        pf_swap_idx = pf_hit_idx + one
        pf_early_idx = pf_hit_idx + two
        pf_spin_idx = pf_hit_idx + three

        def _store_s(idx, val):
            STATE[idx] = val

        def _store_slot(idx, val):
            SLOT_IDS[idx] = val

        def _bump_freq(e):
            f = STATE[freq_base + e]
            nf = (f < fifteen).select(f + one, fifteen)
            _store_s(freq_base + e, nf)

        # 0. System-scope handshake with CPU async H2D prefetch worker.
        # All PF_META fields shared with the CPU worker use system-scope atomics
        # so GPU caches cannot serve stale prefetch IDs/slots across steps.
        def _sys_ld(ptr):
            return fx.Int32(fllvm.generic_load(
                ptr,
                dtype=fx.Int32,
                memory_order=fllvm.AtomicOrdering.Acquire,
                syncscope=fllvm.SyncScope.System,
            ))

        def _sys_st(ptr, val):
            fllvm.generic_store(
                ptr,
                val,
                memory_order=fllvm.AtomicOrdering.Release,
                syncscope=fllvm.SyncScope.System,
            )

        cur_seq = _sys_ld(SEQ_IN)
        fllvm.generic_store(
            PF_META,  # pf_enter = PF_META[0]
            cur_seq,
            memory_order=fllvm.AtomicOrdering.Release,
            syncscope=fllvm.SyncScope.System,
        )
        done_ptr = PF_META + one
        done0 = _sys_ld(done_ptr)
        def _mark_early():
            PF_META[pf_early_idx] = PF_META[pf_early_idx] + one

        def _wait_pf():
            i32_ty = ir.IntegerType.get_signless(32)
            while_op = scf.WhileOp([i32_ty], [z.ir_value()])
            before = while_op.before.blocks.append(i32_ty)
            after = while_op.after.blocks.append(i32_ty)
            with ir.InsertionPoint(before):
                cnt = fx.Int32(before.arguments[0])
                dv = fx.Int32(fllvm.generic_load(
                    done_ptr,
                    dtype=fx.Int32,
                    memory_order=fllvm.AtomicOrdering.Acquire,
                    syncscope=fllvm.SyncScope.System,
                ))
                keep = (dv < cur_seq) & (cnt < max_spins)
                scf.condition(keep.ir_value(), [cnt.ir_value()])
            with ir.InsertionPoint(after):
                cnt = fx.Int32(after.arguments[0])
                scf.yield_([(cnt + one).ir_value()])
            spins = fx.Int32(while_op.results[0])
            PF_META[pf_spin_idx] = PF_META[pf_spin_idx] + spins

        _scf_if_else(done0 >= cur_seq, _mark_early, _wait_pf)

        pf_ok_seq = _sys_ld(done_ptr) >= cur_seq

        _scf_for_void(z, pf_k, lambda p: _store_s(pf_used_base + p, z))

        # 1. Advance batch pin generation & hl=32 frequency decay.
        next_gen = STATE[gen_idx] + one

        def _wrap_gen():
            _scf_for_void(z, E, lambda i: _store_s(act_base + i, z))
            _store_s(gen_idx, one)

        def _keep_gen():
            _store_s(gen_idx, next_gen)

        _scf_if_else(next_gen >= limit_val, _wrap_gen, _keep_gen)
        cur_gen = STATE[gen_idx]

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

        # 2. Pass 1: pre-pin perm hits AND detect valid prefetch hits.
        def _pass1(r):
            e = TOPK_IDS[r]
            bad_e = (e < z) | (e >= E)

            def _on_bad():
                _store_slot(r, z)

            def _on_good():
                ag = STATE[act_base + e]

                def _on_dup():
                    _store_s(dup_idx, STATE[dup_idx] + one)
                    # Note: dup could be in perm or in pf_slots (if pf hit already ran).
                    # Reuse first matching SLOT_IDS by scanning or checking loc[e].
                    s_perm = STATE[loc_base + e]

                    def _dup_perm():
                        _store_slot(r, s_perm)

                    def _dup_pf():
                        def _find_pf(p, acc):
                            found_s = acc[0]
                            pid = _sys_ld(PF_META + pf_ids_base + p)
                            pseq = _sys_ld(PF_META + pf_seq_base + p)
                            hit = pf_ok_seq & (pseq == cur_seq) & (pid == e)
                            pslot = _sys_ld(PF_META + pf_slots_base + p)
                            return [hit.select(pslot, found_s)]
                        fs = _scf_for(z, pf_k, one, [z], _find_pf)[0]
                        _store_slot(r, fs)

                    _scf_if_else(s_perm >= z, _dup_perm, _dup_pf)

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

                    def _on_not_perm():
                        def _find_pf(p, acc):
                            found_p = acc[0]
                            pid = _sys_ld(PF_META + pf_ids_base + p)
                            pseq = _sys_ld(PF_META + pf_seq_base + p)
                            hit = pf_ok_seq & (pseq == cur_seq) & (pid == e) & (found_p < z)
                            return [hit.select(p, found_p)]

                        hp = _scf_for(z, pf_k, one, [neg1], _find_pf)[0]

                        def _on_pf_hit():
                            pslot = _sys_ld(PF_META + pf_slots_base + hp)
                            old_ow = STATE[own_base + pslot]
                            _scf_if(old_ow >= z, lambda: _store_s(loc_base + old_ow, neg1))
                            _store_s(pf_used_base + hp, one)
                            _store_s(act_base + e, cur_gen)
                            _store_s(own_base + pslot, e)
                            _store_s(loc_base + e, pslot)
                            _store_s(role_base + pslot, z)
                            clk = STATE[clk_idx] + one
                            _store_s(clk_idx, clk)
                            _store_s(st_base + pslot, clk)
                            _bump_freq(e)
                            PF_META[pf_hit_idx] = PF_META[pf_hit_idx] + one
                            PF_META[pf_swap_idx] = PF_META[pf_swap_idx] + one
                            _store_slot(r, pslot)

                        def _on_miss_mark():
                            _store_slot(r, neg1)

                        _scf_if_else(hp >= z, _on_pf_hit, _on_miss_mark)

                    _scf_if_else(s >= z, _on_hit, _on_not_perm)

                _scf_if_else(ag == cur_gen, _on_dup, _on_first)

            _scf_if_else(bad_e, _on_bad, _on_good)

        _scf_for_void(z, n_req, _pass1)

        def _pick_perm_victim():
            # Flexible cache: an unused prefetch-role slot is preferred over any
            # perm slot (so failed predictions never shrink the effective cache);
            # otherwise pick the hLFU (freq, stamp) victim among unpinned slots.
            neg2 = fx.Int32(-2)

            def _scan(cand, sc):
                v_best = sc[0]
                f_best = sc[1]
                o_best = sc[2]
                is_pf = STATE[role_base + cand] != z
                ow = STATE[own_base + cand]
                st = STATE[st_base + cand]
                is_empty = ow < z
                safe_ow = is_empty.select(z, ow)
                ow_pinned = (~is_empty) & (STATE[act_base + safe_ow] == cur_gen)
                cf = is_empty.select(neg1, STATE[freq_base + safe_ow])
                cf = is_pf.select(neg2, cf)
                cs = is_empty.select(neg1, st)
                better = (cf < f_best) | ((cf == f_best) & (cs < o_best))
                take = (~ow_pinned) & better
                return [
                    take.select(cand, v_best),
                    take.select(cf, f_best),
                    take.select(cs, o_best),
                ]

            return _scf_for(z, n_total, one, [neg1, inf_val, inf_val], _scan)[0]

        # 3. Pass 2: resolve unique demand misses across all unpinned slots.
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
                    victim_slot = _pick_perm_victim()
                    if_vic = scf.IfOp((victim_slot >= z).ir_value(), [ir.IntegerType.get_signless(32)], has_else=True)
                    with ir.InsertionPoint(if_vic.then_block):
                        old_e = STATE[own_base + victim_slot]
                        _scf_if(old_e >= z, lambda: _store_s(loc_base + old_e, neg1))
                        _store_s(loc_base + e, victim_slot)
                        _store_s(own_base + victim_slot, e)
                        _store_s(role_base + victim_slot, z)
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
                            OP_IDX[ob + two] = neg1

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
        _scf_for_void(n_miss, max_moves, lambda m: OP_IDX.__setitem__(m * three, neg1))

        # 4. Pass 3: normalize to exactly pf_k prefetch-role slots for the next
        # CPU prefetch. Promoted hits already became perm in Pass 1; reclaim
        # lowest-value unpinned perm slots as future prefetch targets.
        n_pf = _scf_for(
            z,
            n_total,
            one,
            [z],
            lambda cand, acc: [acc[0] + (STATE[role_base + cand] == one).select(one, z)],
        )[0]
        deficit = pf_k - n_pf

        def _pick_demote_victim():
            def _scan(cand, sc):
                v_best = sc[0]
                f_best = sc[1]
                o_best = sc[2]
                is_perm = STATE[role_base + cand] == z
                ow = STATE[own_base + cand]
                st = STATE[st_base + cand]
                is_empty = ow < z
                safe_ow = is_empty.select(z, ow)
                ow_pinned = (~is_empty) & (STATE[act_base + safe_ow] == cur_gen)
                cf = is_empty.select(neg1, STATE[freq_base + safe_ow])
                cs = is_empty.select(neg1, st)
                better = (cf < f_best) | ((cf == f_best) & (cs < o_best))
                take = is_perm & (~ow_pinned) & better
                return [
                    take.select(cand, v_best),
                    take.select(cf, f_best),
                    take.select(cs, o_best),
                ]

            return _scf_for(z, n_total, one, [neg1, inf_val, inf_val], _scan)[0]

        def _demote_one(_it):
            s = _pick_demote_victim()

            def _do():
                old_e = STATE[own_base + s]
                _scf_if(old_e >= z, lambda: _store_s(loc_base + old_e, neg1))
                _store_s(own_base + s, neg1)
                _store_s(role_base + s, one)

            _scf_if(s >= z, _do)

        _scf_for_void(z, deficit, _demote_one)

        # Publish the pf_k prefetch slot IDs for the CPU worker's next step.
        def _emit_pf(cand, acc):
            idx = acc[0]
            is_pf = STATE[role_base + cand] == one
            take = is_pf & (idx < pf_k)
            _scf_if(take, lambda: _sys_st(PF_META + pf_slots_base + idx, cand))
            return [take.select(idx + one, idx)]

        _scf_for(z, n_total, one, [z], _emit_pf)

        # Ensure updated pf_slots are visible to the CPU worker on next token.
        fllvm.memory_fence(
            syncscope=fllvm.SyncScope.System,
            ordering=fllvm.AtomicOrdering.Release,
        )

        # Clock wrap guard.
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
    def launch_expert_page_plan_les(
        TOPK_IDS: fx.Pointer,
        STATE: fx.Pointer,
        SLOT_IDS: fx.Pointer,
        OP_IDX: fx.Pointer,
        PF_META: fx.Pointer,
        SEQ_IN: fx.Pointer,
        n_req: fx.Int32,
        E: fx.Int32,
        n_total: fx.Int32,
        max_moves: fx.Int32,
        pf_k: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        _expert_page_plan_les_kernel(
            TOPK_IDS, STATE, SLOT_IDS, OP_IDX, PF_META, SEQ_IN,
            n_req, E, n_total, max_moves, pf_k,
        ).launch(grid=(1, 1, 1), block=(1, 1, 1), stream=stream)

    def sample_args():
        p = flyc.from_c_void_p(fx.Int32, None, assumed_align=16)
        return (
            p, p, p, p, p, p,
            fx.Int32(8), fx.Int32(128), fx.Int32(13), fx.Int32(8), fx.Int32(4),
            fx.Stream(None),
        )

    return launch_expert_page_plan_les, sample_args
