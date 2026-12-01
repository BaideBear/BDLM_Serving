"""LLaDA 2.1 B32 v5 controller. S/L is primary; D is boundary attribution."""
from dataclasses import asdict, dataclass

from bdlm_serving.methods.t2t.active_coverage import ordinary_call
from bdlm_serving.methods.t2t.budget_family import Law
from bdlm_serving.methods.t2t.unified_rows import Block

B = 32
OFFERS = (4, 8, 16)
SHARES = ((0, 1), (1, 8), (1, 4), (3, 8))
NONCONVERGENT = "No head retirement within 258 paid calls; not a valid completion"


def ordinary(offer, block, law):
    return ordinary_call(
        offer, B, (block,), sampling_open=bool(block.masks), law=law,
        frontier_width=0, separate_first_visits=False, resample_paid=False,
        allow_subblock_full=False,
    )


def allowed_keys(rows, initialized, dirty):
    """Keys used by this forward: committed-position IDs or fresh writes only."""
    return (set(initialized) - dirty) | set(rows)


@dataclass(frozen=True)
class Open:
    kind: str
    block_start: int
    parent_start: int
    parent_version: int
    after_F: int
    min_q: int = B


class Request:
    """A batch-one controller; projection and sampling are injected by the GPU backend.

    The sparse state preserves position-level KV validity, not dense replay
    equivalence. It never silently re-encodes a promoted block.
    """

    def __init__(self, backend, prompt, *, cap, q, arm, law, mask_id, eos_ids):
        if (type(q) is not int or q not in OFFERS or arm not in ("S", "D", "L")
                or type(cap) is not int or cap < 1 or not prompt
                or not isinstance(law, Law) or (law.num, law.den) not in SHARES or mask_id in prompt
                or not eos_ids or mask_id in eos_ids):
            raise ValueError("Expected registered OPEN32 geometry, share and unpadded prompt")
        self.backend, self.q, self.arm, self.law = backend, q, arm, law
        self.mask_id, self.eos_ids = mask_id, frozenset(eos_ids)
        self.origin, self.end = len(prompt), len(prompt) + cap
        self.ids = list(prompt) + [mask_id] * cap
        self.head = self.origin // B * B
        self.initialized, self.dirty = set(), set()
        self.pending, self.version = None, 0
        self.opened, self.promoted, self.discarded = set(), set(), set()
        self.records, self.signals, self.tokens = [], [], []
        self.done, self.failed, self.stall = False, False, 0
        self.prefill, _ = self._project(tuple(range(self.origin)), "prefill")

    def block(self, start):
        lo, hi = max(start, self.origin), min(start + B, self.end)
        rows = set(range(lo, hi))
        return Block(lo, hi - lo, frozenset(r for r in rows if self.ids[r] == self.mask_id),
                     self.dirty & rows, self.initialized & rows)

    def eos_in(self, start):
        return not self.eos_ids.isdisjoint(self.ids[max(start, self.origin):start+B])

    def _signal(self, kind, target, parent):
        if self.pending is not None or self.arm == "S":
            raise RuntimeError("Unexpected or duplicate pending OPEN")
        self.pending = Open(kind, target, parent, self.version, len(self.records))
        parent_block = self.block(parent)
        self.signals.append(dict(event="signal", **asdict(self.pending),
                                 unresolved=len(parent_block.masks), valid=parent_block.size))

    def _cold_full(self, start):
        return (start % B == 0 and self.origin <= start and start+B <= self.end
                and start not in self.opened
                and all(r not in self.initialized and self.ids[r] == self.mask_id
                        for r in range(start, start+B)))

    def _open_rejection(self, token, grant):
        if self.arm == "S" or (token.kind == "tail" and self.arm != "L"):
            return "ineligible_arm"
        if token.block_start in self.opened:
            return "duplicate"
        if (token.parent_version != self.version or token.after_F != len(self.records)
                or token.parent_start+B != token.block_start):
            return "expired"
        if self.done or self.eos_in(token.parent_start):
            return "eos"
        if token.min_q != B or not self._cold_full(token.block_start):
            return "not_full_cold_block"
        if token.kind == "tail":
            if token.parent_start != self.head:
                return "expired"
            parent = self.block(token.parent_start)
            if not 0 < 4 * len(parent.masks) <= parent.size:
                return "expired"
        elif token.kind != "boundary" or token.block_start != self.head:
            return "expired"
        if grant < B:
            return "short_grant"
        return None

    def _project(self, rows, phase):
        if not rows or rows != tuple(sorted(set(rows))) or not 0 <= rows[0] <= rows[-1] < self.end:
            raise RuntimeError("Invalid physical query set")
        keys = allowed_keys(rows, self.initialized, self.dirty)
        # A parked successor must not widen any A-only call, including after promotion.
        end = max(rows[-1] + 1, max((r for r in keys if r < (rows[-1] // B + 1) * B),
                                   default=-1) + 1)
        keys = {r for r in keys if r < end}
        proof, logits = self.backend.project(rows, [self.ids[r] for r in rows], keys, end)
        if (proof["q"] != len(rows) or proof["F"] != 1 or proof["visible_kv"] != end):
            raise RuntimeError("Physical query/forward accounting mismatch")
        self.initialized.update(rows)
        return dict(**proof, phase=phase, rows=list(rows),
                    masked_kv=sorted(set(range(end)) - keys)), logits

    def _retire(self):
        retired, promoted, dropped_debt = [], [], []
        while not self.done and self.head < self.end:
            block = self.block(self.head)
            if block.masks or block.dirty or len(block.resident) != block.size:
                break
            stop = block.start + block.size
            result = self.ids[block.start:stop]
            eos = next((i for i, t in enumerate(result) if t in self.eos_ids), None)
            self.tokens.extend(result if eos is None else result[:eos+1])
            retired.append(self.head)
            if eos is not None or stop == self.end:
                self.done = True
                if stop in self.opened:
                    self.discarded.add(stop)
                    dropped_debt.extend(sorted(r for r in self.dirty if r >= stop))
                    self.dirty.difference_update(dropped_debt)
                    self.initialized.difference_update(range(stop, min(stop+B, self.end)))
                break
            self.head = stop
            if stop in self.opened:
                self.promoted.add(stop)
                promoted.append(stop)
        return retired, promoted, dropped_debt

    def _call(self, rows, sampled, phase, *, head_rows=(), tail_rows=(), prefix=(), token=None):
        before = self.dirty.copy()
        cold = set(rows) - self.initialized
        event, logits = self._project(rows, phase)
        edits = self.backend.sample(
            logits, rows, sampled, [self.ids[r] for r in sampled], self.mask_id
        ) if sampled else {}
        if not set(edits) <= set(sampled) <= set(rows):
            raise RuntimeError("Attempted an unmeasured token change")
        updates = [(r, self.ids[r], v) for r, v in sorted(edits.items()) if self.ids[r] != v]
        for r, _, value in updates:
            self.ids[r] = value
        self.dirty = (before - set(rows)) | {r for r, _, _ in updates}
        head_before = self.head
        retired, promoted, dropped_debt = self._retire()
        self.stall = 0 if retired else self.stall+1
        self.version += 1
        event.update(F_index=len(self.records)+1, head_start=head_before, offer=self.q,
                     head_rows=list(head_rows), tail_rows=list(tail_rows), cold=sorted(cold),
                     sampled=list(sampled), prefix=list(prefix),
                     dirty_before=sorted(before), dirty_paid=sorted(before & set(rows)),
                     dirty_after=sorted(self.dirty), discarded_debt=dropped_debt,
                     updates=updates, retired=retired, promoted=promoted)
        if token is not None:
            event["open"] = asdict(token)
        self.records.append(event)
        if self.done or self.arm == "S":
            return event
        if self.head != head_before:
            if self._cold_full(self.head):
                self._signal("boundary", self.head, self.head-B)
        elif phase == "ordinary" and self.arm == "L":
            block = self.block(self.head)
            if (0 < 4*len(block.masks) <= block.size and not self.eos_in(self.head)
                    and self._cold_full(self.head+B)):
                self._signal("tail", self.head+B, self.head)
        return event

    def step(self, grant=B):
        """One decision and one paid F. A rejected OPEN falls back to ordinary work."""
        if self.done or self.failed or type(grant) is not int or grant < 0:
            raise ValueError("Expected a live request and a nonnegative integer grant")
        try:
            return self._step(grant)
        except BaseException:
            self.failed = True  # Scattered KV from a failed forward cannot be replayed.
            raise

    def _step(self, grant):
        if self.stall >= 8*B+2:
            raise RuntimeError(NONCONVERGENT)
        token, self.pending = self.pending, None
        if token is not None:
            rejected = self._open_rejection(token, grant)
            self.signals.append(dict(event="decision", **asdict(token), grant=grant,
                                     reason=rejected, decision_F=len(self.records)+1))
            if rejected is None:
                rows = tuple(range(token.block_start, token.block_start+B))
                self.opened.add(token.block_start)
                return self._call(rows, rows, "open32", token=token,
                                  head_rows=rows if token.kind == "boundary" else (),
                                  tail_rows=rows if token.kind == "tail" else ())

        head = ordinary(self.q, self.block(self.head), self.law)
        room = self.q - len(head.rows)
        successor = self.head+B
        if room and successor in self.opened and not self.eos_in(self.head):
            tail = ordinary(room, self.block(successor), self.law)
            return self._call(head.rows+tail.rows, head.sampled+tail.sampled, "ordinary",
                              head_rows=head.rows, tail_rows=tail.rows,
                              prefix=tuple(sorted(head.optional_prefix+tail.optional_prefix)))
        return self._call(head.rows, head.sampled, "ordinary", head_rows=head.rows,
                          prefix=head.optional_prefix)

    def report(self):
        if not (self.done or self.failed):
            raise ValueError("Cannot report an unfinished request")
        output = [] if self.failed else self.tokens
        opens = [r for r in self.records if r["phase"] == "open32"]
        ordinary_calls = [r for r in self.records if r["phase"] == "ordinary"]
        tail_calls = [e for e in self.records if e["tail_rows"]]
        waste = sum(len(e["tail_rows"]) for e in tail_calls if e["head_start"]+B in self.discarded)
        early_rows = {r for e in tail_calls for r in e["tail_rows"] if r//B*B in self.promoted}
        early_ids = {r: value for e in tail_calls for r, _, value in e["updates"]
                     if r in e["tail_rows"] and r//B*B in self.promoted}
        delivered = set(range(self.origin, self.origin+len(output)))
        return dict(output_ids=list(output), F=len(self.records), Q=sum(e["q"] for e in self.records),
                    ordinary_F=len(ordinary_calls), ordinary_Q=sum(e["q"] for e in ordinary_calls),
                    OPEN_F=len(opens), OPEN_Q=sum(e["q"] for e in opens),
                    early_OPEN_F=sum(e["open"]["kind"] == "tail" for e in opens),
                    boundary_OPEN_F=sum(e["open"]["kind"] == "boundary" for e in opens),
                    max_decoder_Q=max((e["q"] for e in self.records), default=0),
                    prefill_Q=self.prefill["q"], prefill_F=self.prefill["F"],
                    rebuild_Q=0, rebuild_F=0, discarded_tail_Q=waste,
                    tail_Q=sum(len(e["tail_rows"]) for e in tail_calls),
                    ordinary_tail_Q=sum(len(e["tail_rows"]) for e in ordinary_calls),
                    tail_rows_at_delivered_positions=len(early_rows & delivered),
                    tail_proposals_equal_final=sum(r in delivered and output[r-self.origin] == value
                                                   for r, value in early_ids.items()),
                    retirement_F={start: e["F_index"] for e in self.records for start in e["retired"]},
                    opened=sorted(self.opened), promoted=sorted(self.promoted),
                    discarded=sorted(self.discarded), signals=self.signals, trace=self.records)
