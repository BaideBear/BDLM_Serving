"""SDAR B32 single-decision atlas sampler, with explicit execution boundaries.

Three trajectories: native full B32, uniform non-2B, and archived stock W2.
Stock W2 retains fixed physical64 and virtual tails in atlas_sampler_flow2.
The opt-in active W2 remains separately labelled active_w2. There is no
LLaDA T2T or resolved-token edit.

Each candidate forks tokens, RNG and already computed KV (no repeated prefill),
executes one real projection/settlement, and is discarded. F/Q are actual
projection receipts. M2T counts real MASK->nonMASK writes; delivery, padding
transitions, dirty validation and observational gate forwards are separate.

Default CLI mode check loads no weights. GPU execution needs --mode run AND
--allow-gpu; this implementation has only CPU unit qualification.
"""
from __future__ import annotations

import argparse
import copy
from hashlib import sha256
from importlib import import_module
import json
import os
from pathlib import Path
import random

from bdlm_serving.methods.t2t.active_coverage import ordinary_call
from bdlm_serving.methods.t2t.budget_family import Law
from bdlm_serving.methods.t2t.unified_rows import Block

B = 32
MENU = (4, 8, 16, 32)
_LAW = Law(1, 8)
PATHS = ("native", "flow2", "uniform")
CAP = 512
# Host fast path: the sampler's shape/dtype guards stay on the host, the three
# value-range guards move to device-side assertions so a wave no longer pays
# three synchronising reductions per request.  A violation still aborts at the
# next synchronising read (`tolist` below), only the Python frame that raises
# the message changes.  Off by default so the frozen receipts stay reproducible.
FAST = os.environ.get("SCHEDULER_SDAR_FAST") == "1"


class UnsupportedSdarAtlas(RuntimeError):
    pass


def _here_module(name):
    return import_module("experiments.sdar-serving." + name)


def digest(value):
    return sha256(json.dumps(value, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


class AtlasRequest:
    frozen_mixedq = False
    allow_new_joint = True

    def __init__(self, backend, prompt, *, cap, mask_id, eos_ids, special_ids=()):
        if (not prompt or mask_id in prompt or cap < 1 or not eos_ids
                or mask_id in eos_ids):
            raise ValueError("invalid prompt/cap/MASK/EOS")
        self.backend, self.origin, self.end = backend, len(prompt), len(prompt) + cap
        self.physical_end = (self.end + B - 1) // B * B
        if backend.bank.capacity != self.physical_end:
            raise ValueError("KV capacity must equal the rounded native canvas")
        self.mask_id, self.eos_ids = mask_id, frozenset(eos_ids)
        self.primary_eos_id = next(iter(eos_ids))
        self.special = frozenset(special_ids) | self.eos_ids | {mask_id}
        self.ids = list(prompt) + [mask_id] * (self.physical_end - self.origin)
        self.head = self.origin // B * B
        self.dirty, self.opened = set(), set()
        self.gate, self.done, self.stall = None, False, 0
        self.tokens, self.events = [], []
        # Same aligned committed-prefix prefill boundary as SerialKernel SDAR.
        self.prefill = dict(F=0, Q=0, phase="prefill")
        prefill_end = self.origin if self.frozen_mixedq else self.head
        if prefill_end:
            rows = tuple(range(prefill_end))
            _, self.prefill = backend.project(rows, self.ids[:prefill_end], set(rows), prefill_end, "prefill")

    def fork(self):
        other = copy.copy(self)
        other.backend = self.backend.fork()
        for field in ("ids", "tokens", "events"):
            setattr(other, field, list(getattr(self, field)))
        other.dirty, other.opened = set(self.dirty), set(self.opened)
        other.gate = copy.deepcopy(self.gate)
        return other

    def span(self, start=None):
        start = self.head if start is None else start
        return tuple(range(start, min(start + B, self.physical_end)))

    def masks(self, rows):
        return {r for r in rows if self.ids[r] == self.mask_id}

    def eos_in_head(self):
        return any(self.ids[r] in self.eos_ids for r in self.span() if self.origin <= r < self.end)

    def menu(self):
        # Quoting validates each offer against the menu and the allocator asks
        # for the list again; within one wave the answer cannot change.
        cached = getattr(self, "_menu_cache", None)
        if cached is not None:
            return cached
        value = tuple(self._compute_menu())
        self._menu_cache = value
        return value

    def _compute_menu(self):
        if self.done:
            return []
        if not self.allow_new_joint:
            return list(MENU)
        successor = self.head + B
        room = successor + B <= self.end
        resident = successor in self.opened
        cold = room and not (set(range(successor, successor + B)) & self.backend.bank.initialized)
        fired = bool(self.gate and self.gate.get("head") == self.head
                     and self.gate["complete"] and self.gate["fired"])
        legal = room and not self.eos_in_head() and (resident or (cold and fired))
        return list(MENU) + ([64] if legal else [])

    def snapshot(self):
        head = set(self.span())
        eligible = {r for r in head if self.origin <= r < self.end}
        return dict(head=self.head, origin=self.origin, end=self.end, physical_end=self.physical_end,
                    M=len(self.masks(eligible)), U=len(eligible - self.backend.bank.initialized),
                    D=len(eligible & self.dirty), valid=len(eligible),
                    prompt_uninitialized=len({r for r in head if r < self.origin}
                                             - self.backend.bank.initialized),
                    mask_rows=sorted(self.masks(head)), dirty=sorted(self.dirty),
                    initialized=sorted(self.backend.bank.initialized), opened=sorted(self.opened),
                    ids_sha256=digest(self.ids),
                    rng_sha256=digest(self.backend.generator.get_state().tolist()),
                    gate=copy.deepcopy(self.gate),
                    menu=self.menu(), done=self.done)

    def _project(self, rows, phase, keys=None, end=None):
        if keys is None:
            clean = (self.backend.bank.initialized - self.dirty) | set(rows)
            end = max(rows[-1] + 1, max((r + 1 for r in clean
                        if r < (rows[-1] // B + 1) * B), default=0))
            clean = {r for r in clean if r < end}
        else:
            # select() already built exactly this read set and end for the call.
            clean = keys
        return self.backend.project(rows, [self.ids[r] for r in rows], clean, end, phase)

    def _plan(self, q):
        if q not in self.menu():
            raise UnsupportedSdarAtlas(f"Q{q} is not legal in this exact state")
        spans = [self.span()]
        if q == 64:
            spans.append(self.span(self.head + B))
            # A legal 2B branch physically executes both blocks, even on drain.
            return tuple(r for span in spans for r in span)
        if q == B:
            return spans[0]
        rows = set(spans[0])
        block = Block(self.head, len(rows), frozenset(self.masks(rows)),
                      self.dirty & rows, self.backend.bank.initialized & rows)
        plan = ordinary_call(
            q, B, (block,), sampling_open=bool(block.masks), law=_LAW,
            frontier_width=0, separate_first_visits=True, resample_paid=True,
        )
        if not plan.rows:
            raise RuntimeError("no physical work available before retirement")
        return plan.rows

    def _observed_gate(self, rows, confidence, before):
        # Keep comparison in the sampler's tensor dtype (0.9 is not exactly
        # representable in float32/BF16); Python-float comparison changes ties.
        return self._gate_from_flags(rows, (confidence >= .9).tolist(), before)

    def _gate_from_flags(self, rows, flags, before):
        # ``before`` is a row->token mapping in ``step`` and the token list itself in ``shadow_gate``.
        token_at = before.get if hasattr(before, "get") else before.__getitem__
        masked = {r for r in self.span() if token_at(r) == self.mask_id}
        scores = dict(zip(rows, flags))
        seen = masked & scores.keys()
        num = sum(scores[r] for r in seen)
        complete = masked <= scores.keys()
        ratio = num / len(masked) if masked else 0.
        return dict(head=self.head, complete=complete, fired=complete and bool(masked) and ratio >= .8,
                    num=num, den=len(masked), seen=len(seen), ratio=ratio,
                    source="observed_mother", F=0, Q=0)

    def shadow_gate(self):
        """Read-only gate on a pre-mother fork, separately charged, no token writes."""
        fork = self.fork()
        rows = fork.span()
        logits, bill = fork._project(rows, "gate_observation")
        _, confidence = fork.backend.sample(logits)
        gate = fork._observed_gate(rows, confidence[0], fork.ids)
        gate.update(source="shadow_pre_mother", F=bill["F"], Q=bill["Q"])
        return gate

    def _invalidate_state_caches(self):
        for name in ("_block_cache", "_coverage_cache", "_menu_cache",
                     "_span_cache", "_span_set_cache"):
            setattr(self, name, None)

    def _retire(self):
        retired = []
        while not self.done:
            rows = set(self.span())
            if self.masks(rows) or rows & self.dirty or not rows <= self.backend.bank.initialized:
                break
            output = [self.ids[r] for r in sorted(rows) if self.origin <= r < self.end]
            eos = next((i for i, t in enumerate(output) if t in self.eos_ids), None)
            self.tokens.extend(output if eos is None else output[:eos + 1])
            retired.append(self.head)
            if eos is not None or self.head + B >= self.end:
                self.done = True
                break
            self.head += B
            self.opened.discard(self.head)
        if retired:
            # scan_frozen snapshots the fork before retiring it.  Any menus,
            # spans, blocks or coverages cached by that snapshot belong to the
            # old head and must not leak into the normalized probe state.
            self._invalidate_state_caches()
        return retired

    def step(self, q, scores=None, host_pack=None, planned=None):
        if self.stall >= 8 * B + 2:
            raise RuntimeError("SDAR head failed to retire within the explicit progress bound")
        # Only the live span is ever read back from this snapshot.
        before, head_before, delivered_before = {r: self.ids[r] for r in self.span()}, self.head, len(self.tokens)
        rows, sampled = (planned[0], planned[1]) if planned is not None else self._call_plan(q)
        mask_rows = self.masks(sampled)
        dirty_before = set(self.dirty)
        cold = set(rows) - self.backend.bank.initialized
        phase = ("denoise" if mask_rows else "validation" if set(rows) & dirty_before
                 else "context_initialization" if cold else "refresh")
        plan_keys = planned[2] if planned is not None and len(planned) > 2 else None
        plan_end = planned[3] if planned is not None and len(planned) > 3 else None
        logits, bill = self._project(rows, phase, plan_keys, plan_end)
        if q == 64:
            if bill["Q"] != len(rows) or (not self.frozen_mixedq and bill["Q"] != 64):
                raise RuntimeError("Q64 branch failed to project both B32 blocks")
            self.opened.add(self.head + B)
        self.dirty.difference_update(rows)
        updates, selected, gate = [], [], None
        if mask_rows:
            import torch
            if scores is None:
                subset = logits if sampled == rows else logits[:, [rows.index(r) for r in sampled]]
                proposed, confidence = self.backend.sample(subset)
            else:
                # Wave-level sampling: the caller already ran one argmax/softmax
                # over this request's sampled rows and handed back the slice.
                proposed, confidence = scores
            if (proposed.shape != confidence.shape or proposed.shape != (1, len(sampled))
                    or proposed.dtype != torch.long):
                raise RuntimeError("invalid SDAR sampler output")
            if not FAST and ((logits is not None
                              and not bool(((proposed >= 0) & (proposed < logits.shape[-1])).all()))
                             or not bool(confidence.isfinite().all())
                             or not bool(((confidence >= 0) & (confidence <= 1)).all())):
                # Throughput mode skips these three reductions: they cost about
                # 70 us of kernel launch per settlement and can never fire for
                # values this path produces (argmax ids, softmax probabilities).
                raise RuntimeError("invalid SDAR sampler output")
            # One device-to-host copy per wave (host_pack) or per request:
            # sampled token ids plus both threshold masks, computed on the
            # device in the sampler's dtype so ties stay identical.
            count = len(sampled)
            if host_pack is not None:
                draft, ge_flags, gt_flags = host_pack[0], host_pack[1], host_pack[2]
                if not (len(draft) == len(ge_flags) == len(gt_flags) == count):
                    raise RuntimeError("wave sampler pack differs from the frozen rows")
            else:
                packed = torch.cat((
                    proposed[0].to(torch.int32),
                    (confidence[0] >= .9).to(torch.int32),
                    (confidence[0] > .9).to(torch.int32),
                )).cpu().tolist()
                draft = packed[:count]
                ge_flags = packed[count:2*count]
                gt_flags = packed[2*count:3*count]
            gate = self._gate_from_flags(sampled, [bool(v) for v in ge_flags], before)
            high = [bool(v) for v in gt_flags]
            # SDAR fallback is per active B32 block, not LLaDA's T2T/write rule.
            picks = host_pack[3] if host_pack is not None and len(host_pack) > 3 else None
            for block_index, block in enumerate(sorted({r // B for r in mask_rows})):
                candidates = [i for i, r in enumerate(sampled) if r in mask_rows and r // B == block]
                take = [i for i in candidates if high[i]]
                if not take and picks is not None:
                    # The wave sampler already ran this block's device topk.
                    offsets = [sampled[i] % B for i in candidates]
                    take = [candidates[offsets.index(picks[block_index])]]
                if not take and getattr(self.backend, "native_block_fallback", False):
                    # Keep native topk tie-breaking in physical B32 coordinates.
                    scores = confidence.new_full((B,), -torch.inf)
                    offsets = [sampled[i] % B for i in candidates]
                    scores[offsets] = confidence[0, candidates]
                    take = [candidates[offsets.index(int(scores.topk(1).indices[0]))]]
                elif not take and (not self.frozen_mixedq or block == min(mask_rows) // B):
                    eligible = torch.zeros_like(confidence[0], dtype=torch.bool)
                    eligible[candidates] = True
                    scores = confidence[0].masked_fill(~eligible, -torch.inf)
                    take = ([int(scores.argmax())] if self.frozen_mixedq else
                            torch.topk(scores, k=1).indices.tolist())
                selected += [sampled[i] for i in take]
                for i in take:
                    r = sampled[i]
                    if draft[i] != self.mask_id:
                        self.ids[r] = int(draft[i])
                        updates.append([r, self.mask_id, int(draft[i])])
                        self.dirty.add(r)
        retired = self._retire()
        self.stall = 0 if retired else self.stall + 1
        self.gate = gate if self.head == head_before and not self.done else None
        actual = len(updates)
        in_cap = sum(self.origin <= r < self.end for r, _, _ in updates)
        event = dict(**bill, offer=q, head_before=head_before, head_after=self.head,
                     M2T=actual, M2T_in_cap=in_cap, padding_M2T=actual - in_cap, T2T=0,
                     TPF=actual / bill["F"],
                     accept_attempt_rows=selected, updates=updates,
                     sampled_rows=list(sampled) if mask_rows else [],
                     cold_rows=sorted(cold),
                     validation_rows=sorted(set(rows) & dirty_before),
                     dirty_after=sorted(self.dirty), retired=retired, done=self.done,
                     dN=sum(t not in self.special for t in self.tokens[delivered_before:]),
                     delivered_ids=self.tokens[delivered_before:],
                     gate=gate)
        self.events.append(event)
        self._block_cache = None
        self._coverage_cache = None
        self._menu_cache = None
        self._span_cache = None
        self._span_set_cache = None
        return event

    def _call_plan(self, q):
        rows = self._plan(q)
        return rows, rows


class FrozenAtlasRequest(AtlasRequest):
    """Mixed-Q probes/serving: LLaDA physical-row law, SDAR MASK-only sampler."""
    frozen_mixedq = True
    right_kv_refresh = False
    eos_stop = None

    def span(self, start=None):
        start = self.head if start is None else start
        cache = getattr(self, "_span_cache", None)
        if cache is None:
            cache = self._span_cache = {}
        hit = cache.get(start)
        if hit is None:
            hit = cache[start] = tuple(range(max(start, self.origin), min(start + B, self.end)))
        return hit

    def span_set(self, start=None):
        """Cached set view of ``span``; the allocator asks for it per offer."""
        start = self.head if start is None else start
        cache = getattr(self, "_span_set_cache", None)
        if cache is None:
            cache = self._span_set_cache = {}
        hit = cache.get(start)
        if hit is None:
            hit = cache[start] = frozenset(self.span(start))
        return hit

    def _block(self, start=None):
        """Head (or successor) Block for this decision point.

        The allocator quotes several offers and then executes the chosen one
        against the same state; rebuilding the Block for each offer is pure
        duplication. The cache is dropped at the end of every ``step``.
        """
        start = self.head if start is None else start
        cache = getattr(self, "_block_cache", None)
        if cache is None:
            cache = self._block_cache = {}
        hit = cache.get(start)
        if hit is not None:
            return hit
        span = self.span(start)
        active = self.span_set(start)
        block = Block(span[0], len(span), self.masks(span),
                      self.dirty & active, self.backend.bank.initialized & active)
        cache[start] = block
        return block

    def _coverage(self, start, block):
        cache = getattr(self, "_coverage_cache", None)
        if cache is None:
            cache = self._coverage_cache = {}
        hit = cache.get(start)
        if hit is not None:
            return hit
        from bdlm_serving.methods.t2t.active_coverage import prepare_coverage
        coverage = prepare_coverage((block,), B, frontier_width=0, separate_first_visits=False,
                                    refresh_right=self.right_kv_refresh)
        cache[start] = coverage
        return coverage

    def _call_plan(self, q):
        from bdlm_serving.methods.t2t.active_coverage import ordinary_from_coverage
        if q not in self.menu():
            raise UnsupportedSdarAtlas(f"Q{q} is not legal in this exact state")
        if self.eos_stop is not None:
            return tuple(sorted(self.dirty)[:q]), ()
        rows, sampled = [], []
        for start in ((self.head, self.head+B) if q == 64 else (self.head,)):
            span = self.span(start)
            block = self._block(start)
            call = ordinary_from_coverage(
                self._coverage(start, block), min(B, q), B,
                sampling_open=bool(block.masks), law=_LAW,
                separate_first_visits=False, resample_paid=False)
            rows.extend(span if q == 64 else call.rows)
            sampled.extend(p for p in call.sampled if p in block.masks)
        if not rows:
            raise RuntimeError("empty projection on a live Mixed-Q request")
        return tuple(rows), tuple(sampled)

    def _plan(self, q):
        return self._call_plan(q)[0]

    def _call_stats(self, q):
        """(n_rows, last_row, required_subset, has_sample) without materializing rows.

        The allocator prices every legal offer but executes exactly one, so the
        row tuple is only needed for the chosen offer. Every quantity here is
        derived from the same components ``ordinary_from_coverage`` uses, so a
        strict-mode check can compare it against ``_call_plan`` verbatim.
        """
        from bdlm_serving.methods.t2t.active_coverage import select_from_coverage
        if q not in self.menu():
            raise UnsupportedSdarAtlas(f"Q{q} is not legal in this exact state")
        if self.eos_stop is not None:
            d = sorted(self.dirty)
            take = d[:q]
            return len(take), (take[-1] if take else -1), len(take) == len(d), False
        if q == 64:
            # A 2B call charges both full spans; only the per-block ordinary
            # calls decide whether anything is sampled.
            total, sampled = 0, False
            for start in (self.head, self.head+B):
                span = self.span(start)
                total += len(span)
                sampled = sampled or bool(self._block(start).masks)
            return total, self.span(self.head+B)[-1], True, sampled
        total, last, covered, sampled = 0, -1, set(), False
        for start in (self.head,):
            span = self.span(start)
            block = self._block(start)
            coverage = self._coverage(start, block)
            decision = select_from_coverage(coverage, min(B, q), B,
                                            sampling_open=bool(block.masks), law=_LAW,
                                            allow_native=min(B, q) >= B)
            if decision.native_sample:
                rows = decision.rows
                total += len(rows)
                last = rows[-1]
                covered.update(rows)
                sampled = sampled or bool(rows)
                continue
            p = decision.sparse
            right = (coverage.right_refresh
                     if q < B and len(p.mask) > 1 and not p.cold else None)
            selected = coverage.rank[:len(p.mask) - (right is not None)]
            total += len(p.dirty) + len(p.cold) + len(p.mask) + len(p.prefix)
            for part in (p.dirty, p.cold, selected, p.prefix):
                if part and part[-1] > last:
                    last = part[-1]
                covered.update(part)
            if right is not None:
                covered.add(right)
                last = max(last, right)
            if block.masks and not p.drain_only:
                sampled = sampled or bool(p.cold) or bool(p.mask) or bool(p.prefix)
        head_span = self.span_set(self.head)
        required = (self.dirty & head_span) | (head_span - self.backend.bank.initialized)
        return total, last, required <= covered, sampled

    def quote_stats_many(self, qs):
        """``_quote_stats`` for several offers of one decision, sharing the block.

        Every tier of one menu quotes the same admitted block and coverage, so
        the per-call span/block/coverage lookups (and their attribute walks)
        are hoisted out of the loop. The arithmetic matches ``_quote_stats``
        tier by tier.
        """
        qs = tuple(qs)
        if not qs:
            return {}
        span = self.span(self.head)
        span_end = span[-1]
        out = {}
        if self.eos_stop is not None:
            ordered = sorted(self.dirty)
            total_dirty = len(ordered)
            for q in qs:
                take = ordered[:q]
                out[q] = (len(take), (take[-1] if take else -1), len(take) == total_dirty, False)
            return out
        block = self._block(self.head)
        coverage = self._coverage(self.head, block)
        has_mask = bool(block.masks)
        for q in qs:
            if q == 64:
                tail = self.span(self.head + B)
                out[q] = (len(span) + len(tail), tail[-1], True,
                          bool(block.masks or self._block(self.head + B).masks))
                continue
            if q >= B and has_mask:
                out[q] = (len(coverage.rows), span_end, True, True)
                continue
            d = min(q, len(coverage.dirty))
            room = q - d
            if not has_mask or room <= 0:
                out[q] = (d, span_end, d == len(coverage.dirty), False)
                continue
            cap = (min(room, B) * _LAW.num) // _LAW.den
            n_prefix = min(len(coverage.prefix), cap, room - 1)
            n_mask = min(len(coverage.mask_sorted), room - n_prefix)
            required_ok = d == len(coverage.dirty)
            if coverage.missing:
                n_drawn = n_mask - (q < B and n_mask > 1 and not coverage.sorted_cold
                                    and coverage.right_refresh is not None)
                required_ok = (required_ok and n_drawn > 0
                               and max(coverage.missing) <= coverage.rank[n_drawn - 1])
            out[q] = (d + n_mask + n_prefix, span_end, required_ok, (n_mask + n_prefix) > 0)
        return out

    def _quote_stats(self, q):
        """O(1) quote for one legal offer, from counts only.

        Mirrors ``ordinary_from_coverage`` on the same admitted block:
        ``rows = dirty[:q] + cold[:room] + mask[:room-len(prefix)] + prefix``,
        with the archived Law(1,8) cap on the clean prefix and the cold debt
        visited only through ``rank`` (masks minus dirty, ascending).
        ``last_row`` is the block end because every row of an offer <= B lies
        inside the head span; Q64 charges both full spans and is TAIL.
        """
        span = self.span(self.head)
        if self.eos_stop is not None:
            d = sorted(self.dirty)[:q]
            return len(d), (d[-1] if d else -1), len(d) == len(self.dirty), False
        block = self._block(self.head)
        coverage = self._coverage(self.head, block)
        if q == 64:
            tail = self.span(self.head + B)
            return (len(span) + len(tail), tail[-1], True,
                    bool(block.masks or self._block(self.head + B).masks))
        if q >= B and block.masks:
            # The native branch pays the whole admitted span and samples it.
            return len(coverage.rows), span[-1], True, bool(block.masks)
        d = min(q, len(coverage.dirty))
        room = q - d
        if not block.masks or room <= 0:
            return d, span[-1], d == len(coverage.dirty), False
        cap = (min(room, B) * _LAW.num) // _LAW.den
        n_prefix = min(len(coverage.prefix), cap, room - 1)
        n_mask = min(len(coverage.mask_sorted), room - n_prefix)
        required_ok = d == len(coverage.dirty)
        if coverage.missing:
            n_drawn = n_mask - (q < B and n_mask > 1 and not coverage.sorted_cold
                                and coverage.right_refresh is not None)
            required_ok = (required_ok and n_drawn > 0
                           and max(coverage.missing) <= coverage.rank[n_drawn - 1])
        return d + n_mask + n_prefix, span[-1], required_ok, (n_mask + n_prefix) > 0

    def _retire(self):
        before = (self.head, self.done, self.eos_stop)
        retired = []
        while self.eos_stop is None and not self.done:
            for pos in self.span():
                if self.ids[pos] == self.mask_id:
                    break
                if self.ids[pos] in self.eos_ids:
                    self.eos_stop = pos + 1
                    break
            if self.eos_stop is not None:
                break
            span = self.span()
            if self.masks(span) or self.dirty.intersection(span) or not self.backend.bank.initialized.issuperset(span):
                break
            self.tokens.extend(self.ids[pos] for pos in span)
            retired.append(self.head)
            if self.head+B >= self.end:
                self.done = True
            else:
                self.head += B
                self.opened.discard(self.head)
        if self.eos_stop is not None and not self.dirty:
            self.tokens.extend(self.ids[max(self.origin, self.head):self.eos_stop])
            self.done = True
        if (self.head, self.done, self.eos_stop) != before:
            self._invalidate_state_caches()
        return retired


def scan(request):
    """No wide-logit reuse: every candidate is a real forked forward."""
    before = request.snapshot()
    arms = []
    for q in request.menu():
        branch = request.fork()
        event = branch.step(q)
        arms.append(dict(event, after_ids_sha256=digest(branch.ids)))
    if request.snapshot() != before:
        raise RuntimeError("candidate scan contaminated the mother request")
    return arms


def collect(request, path, seed, emit, *, flow2_variant="stock", flowblock_source=None):
    if path not in PATHS:
        raise ValueError("unknown trajectory")
    if flow2_variant not in ("stock", "active"):
        raise ValueError("unknown flow2 variant")
    if path == "flow2" and flow2_variant == "stock":
        return _here_module("atlas_sampler_flow2").collect_stock(
            request, emit, source=flowblock_source)
    rng = random.Random(seed ^ 0x5EED)
    actual_path = "active_w2" if path == "flow2" else path
    gate_f = gate_q = probe_f = probe_q = 0
    while not request.done:
        state = request.snapshot()
        # response90 POST protocol: the first mother settles before scanning.
        arms = scan(request) if request.events else []
        probe_f += sum(a["F"] for a in arms)
        probe_q += sum(a["Q"] for a in arms)
        q = rng.choice(MENU) if path == "uniform" else (
            64 if path == "flow2" and 64 in request.menu() else B)
        pre = request.fork() if path == "uniform" else None
        mother = request.step(q)
        gate_bill = dict(F=0, Q=0)
        if (pre is not None and request.head == pre.head and not request.done
                and pre.masks(pre.span()) and pre.head + 2 * B <= pre.end
                and not request.eos_in_head()):
            gate = request.gate
            if gate is None or not gate["complete"]:
                request.gate = pre.shadow_gate()
                gate_bill = {k: request.gate[k] for k in ("F", "Q")}
        gate_f += gate_bill["F"]
        gate_q += gate_bill["Q"]
        if arms:
            paired = next(arm for arm in arms if arm["offer"] == q)
            if any(paired[k] != mother[k] for k in ("M2T", "Q", "F", "updates", "dN")):
                raise RuntimeError("same-state mother/candidate parity failed")
        emit(dict(kind="decision" if arms else "bootstrap_mother", path=actual_path,
                  requested_path=path,
                  variant="active_w2" if path == "flow2" else "sdar_native_acceptance",
                  state=state, scan=arms, mother=mother, gate_observation=gate_bill))
    forwards = sum(e["F"] for e in request.events)
    m2t = sum(e["M2T"] for e in request.events)
    return dict(path=actual_path, requested_path=path, status="complete", output_ids=list(request.tokens),
                F=forwards, Q=sum(e["Q"] for e in request.events),
                M2T=m2t, TPF=m2t / forwards if forwards else None,
                M2T_in_cap=sum(e["M2T_in_cap"] for e in request.events),
                padding_M2T=sum(e["padding_M2T"] for e in request.events),
                gate_observation_F=gate_f, gate_observation_Q=gate_q,
                probe_F=probe_f, probe_Q=probe_q,
                dN=sum(t not in request.special for t in request.tokens))


def frozen_inputs(original, extension, checkpoint):
    atlas = _here_module("atlas_inputs")
    frozen = atlas.qualify(Path(original), Path(extension), Path(checkpoint))
    from transformers import AutoTokenizer
    from bdlm_serving.evaluation.response_extension import load_tasks
    tok = AutoTokenizer.from_pretrained(checkpoint, trust_remote_code=True, local_files_only=True)
    rows = []
    for cohort, path in (("frozen90", original), ("extension90", extension)):
        for index, task in load_tasks(Path(path), cohort).items():
            ids = atlas.chat_ids(tok, task)
            rows.append(dict(task, index=index, cohort=cohort, input_ids=ids))
    if ([r["index"] for r in rows] != list(range(180))
            or digest([r["input_ids"] for r in rows]) != atlas.ORDERED_IDS_SHA
            or any(digest(r["input_ids"]) != e["input_sha256"]
                   for r, e in zip(rows, frozen["entries"]))):
        raise ValueError("frozen atlas inputs changed between qualification and collection")
    return tok, rows, frozen


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("original", "extension", "checkpoint"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--mode", choices=("check", "run"), default="check")
    p.add_argument("--output", type=Path)
    p.add_argument("--paths", nargs="+", choices=PATHS, default=list(PATHS))
    p.add_argument("--flow2-variant", choices=("stock", "active"), default="stock")
    p.add_argument("--flowblock-source", type=Path,
                   help="pinned dInfer/python/dinfer/decoding directory; defaults to submodule")
    p.add_argument("--indices", type=int, nargs="+", default=list(range(180)))
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--allow-gpu", action="store_true")
    a = p.parse_args(argv)
    if len(set(a.paths)) != len(a.paths) or len(set(a.indices)) != len(a.indices) or any(
            i not in range(180) for i in a.indices):
        p.error("paths/indices must be unique and indices must be in 0..179")
    stock_source = None
    device_uuid = None
    if a.mode == "run":
        if not a.allow_gpu or a.device != "cuda:0" or a.output is None:
            p.error("run requires a guarded single CUDA device and a fresh --output directory")
        device_uuid = _here_module("gpu_handoff").verify_device(int(os.environ.get("SDAR_PHYSICAL_GPU", "-1")))
        if "flow2" in a.paths and a.flow2_variant == "stock":
            # Verify immutable source before loading checkpoint weights.
            stock_source = _here_module("atlas_sampler_flow2").source_directory(a.flowblock_source)
    backend = _here_module("atlas_sampler_backend")
    protocol = backend.checkpoint_protocol(a.checkpoint)
    tok, rows, frozen = frozen_inputs(a.original, a.extension, a.checkpoint)
    report = dict(schema="sdar-atlas-sampler-v1", inputs=frozen, protocol=protocol, device_uuid=device_uuid,
                  checkpoint=str(a.checkpoint.resolve()),
                  input_sources=[str(a.original.resolve()), str(a.extension.resolve())],
                  backend="raw HF SDAR per-request projection reference; not serving throughput",
                  requested_paths=a.paths,
                  paths=["active_w2" if path == "flow2" and a.flow2_variant == "active"
                         else path for path in a.paths],
                  requested_indices=a.indices,
                  requested_trajectory_count=len(a.indices) * len(a.paths),
                  full_input_coverage=False, full_atlas_coverage=False,
                  cap=CAP, menu=list(MENU), conditional_budget=64,
                  flow2_variant=a.flow2_variant, stock_w2_supported=True,
                  flowblock_source=str(stock_source) if stock_source else (
                      str(a.flowblock_source) if a.flowblock_source else None),
                  stock_w2_source_verified=stock_source is not None,
                  frozen_three_path_ready=False,
                  stock_w2_qualification="CPU tensor/controller regression; no GPU numerical qualification",
                  row_selection="common response90 Law(1,8); dirty/cold first; no token editing",
                  M2T_scope="actual physical MASK->nonMASK; M2T_in_cap/padding_M2T/dN separate",
                  TPF_definition="sum(M2T)/generation F including validation; prefill/gate/probes separate",
                  code_sha256={Path(file).name: sha256(Path(file).read_bytes()).hexdigest()
                               for file in (__file__, backend.__file__,
                                            Path(__file__).with_name("atlas_sampler_flow2.py"))},
                  gpu_executed=False, numerical_gpu_qualification=False)
    if a.mode == "check":
        print(json.dumps(report, sort_keys=True))
        return 0
    a.output.mkdir(parents=True, exist_ok=False)
    report.update(status="initializing_model", gpu_executed=None, completed_trajectories=[])
    (a.output / "manifest.json").write_text(json.dumps(report, indent=2))
    import torch
    from transformers import AutoModelForCausalLM
    # No RMSNorm/attention implementation rewrite; use the pinned checkpoint.
    try:
        model = AutoModelForCausalLM.from_pretrained(
            a.checkpoint, trust_remote_code=True, local_files_only=True, dtype=torch.bfloat16,
        ).eval().to(a.device)
    except BaseException as exc:
        report.update(status="failed", stage="model_initialization",
                      error=f"{type(exc).__name__}: {exc}")
        (a.output / "manifest.json").write_text(json.dumps(report, indent=2))
        raise
    report.update(gpu_executed=True, status="model_loaded", completed_trajectories=[])
    (a.output / "manifest.json").write_text(json.dumps(report, indent=2))
    for row in rows:
        if row["index"] not in a.indices:
            continue
        capacity = (len(row["input_ids"]) + CAP + B - 1) // B * B
        try:
            executor = backend.SdarBackend(model, capacity, row["seed"])
            base = AtlasRequest(executor, row["input_ids"], cap=CAP, mask_id=protocol["mask_id"],
                                eos_ids=protocol["eos_ids"], special_ids=tok.all_special_ids)
        except BaseException as exc:
            report.update(status="failed", stage=f"request_initialization/{row['index']}",
                          error=f"{type(exc).__name__}: {exc}")
            (a.output / "manifest.json").write_text(json.dumps(report, indent=2))
            raise
        for path in a.paths:
            actual_path = ("active_w2" if path == "flow2" and a.flow2_variant == "active"
                           else path)
            with (a.output / f"{row['index']:03d}-{actual_path}.jsonl").open("x") as stream:
                def emit(value):
                    stream.write(json.dumps(value, separators=(",", ":"), allow_nan=False) + "\n")
                    stream.flush()
                emit(dict(kind="start", index=row["index"], cohort=row["cohort"],
                          task_id=row["task_id"], seed=row["seed"], path=actual_path,
                          requested_path=path,
                          input_sha256=digest(row["input_ids"]),
                          prefill=(None if path == "flow2" and a.flow2_variant == "stock"
                                   else base.prefill),
                          shared_request_prefill=base.prefill))
                try:
                    summary = collect(base.fork(), path, row["seed"], emit,
                                      flow2_variant=a.flow2_variant,
                                      flowblock_source=a.flowblock_source)
                    emit(dict(kind="summary", **summary))
                    report["completed_trajectories"].append([row["index"], actual_path])
                    (a.output / "manifest.json").write_text(json.dumps(report, indent=2))
                except BaseException as exc:
                    emit(dict(kind="failure", status="failed",
                              error=f"{type(exc).__name__}: {exc}", metrics=None))
                    report.update(status="failed", stage=f"trajectory/{row['index']}/{actual_path}",
                                  error=f"{type(exc).__name__}: {exc}")
                    (a.output / "manifest.json").write_text(json.dumps(report, indent=2))
                    raise
    expected = {(index, path) for index in a.indices for path in report["paths"]}
    completed = [tuple(pair) for pair in report["completed_trajectories"]]
    if set(completed) != expected or len(completed) != len(expected):
        raise RuntimeError("completed trajectories do not match the recorded requested subset")
    report.update(status="complete",
                  full_input_coverage={index for index, _ in completed} == set(range(180)),
                  full_atlas_coverage=set(completed) == {
                      (index, path) for index in range(180) for path in PATHS})
    (a.output / "manifest.json").write_text(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
