"""Fixed Q64 extension of the frozen v5 request; no successor OPEN protocol."""
from hashlib import sha256
import json

from .llada_open32 import B, NONCONVERGENT, OFFERS, Request, ordinary

Q = 2 * B
CAP = 2048
P = (1, 8)
PROTOCOL = "llada21-v5-fixed-2b-p1of8-v1"
A0 = "GPU-d3c3fc9c-b15d-9776-9094-7d3b85b705c1"
FROZEN_P_SHA = "e1f1b143b5bfe5eea340b5aba6ee27fdd78731b29389f12b487d75d03ad4036a"


def require(ok, why):
    if not ok:
        raise RuntimeError(why)


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                             allow_nan=False).encode()).hexdigest()


class FixedRequest(Request):
    _ordinary_head = staticmethod(ordinary)

    def __init__(self, backend, prompt, *, cap, law, mask_id, eos_ids, offer=Q):
        require(type(offer) is int and offer in (*OFFERS, B, Q)
                and (law.num, law.den) == P, "Not a fixed v5 offer/profile")
        # The inherited constructor does only prompt prefill, independent of Q.
        super().__init__(backend, prompt, cap=cap, q=offer if offer in OFFERS else OFFERS[-1],
                         arm="S", law=law, mask_id=mask_id, eos_ids=eos_ids)
        self.q = offer
        # This set is only the inherited retirement ledger. It never admits a block.
        self.early_resident = self.opened

    def step(self):
        return super().step(self.q)

    def _step(self, grant):
        require(grant == self.q and self.pending is None, "Unexpected external grant/OPEN")
        if self.stall >= 8 * B + 2:
            raise RuntimeError(NONCONVERGENT)
        a = self.block(self.head)
        split = self.head + B
        joint = self.q == Q and split + B <= self.end and not self.eos_in(self.head)
        head = self._ordinary_head(min(self.q, B), a, self.law)
        if not joint:
            return self._call(head.rows, head.sampled, "ordinary",
                              head_rows=head.rows, prefix=head.optional_prefix)

        b = self.block(split)
        tail = ordinary(B, b, self.law)
        ar, br = tuple(range(a.start, split)), tuple(range(split, split + B))
        # The joint window is always physically dense, but a block without
        # MASK remains writeback-only, even if the other block samples.
        return self._call(ar + br, head.sampled + tail.sampled, "dense_joint",
                          head_rows=ar, tail_rows=br)

    def _project(self, rows, phase):
        event, logits = super()._project(rows, phase)
        if phase == "dense_joint":
            self.early_resident.add(self.head + B)
        return event, logits

    def report(self):
        result = super().report()
        require(not self.pending and not result["signals"] and not result["OPEN_F"],
                "Unexpected OPEN state")
        result["early_resident"] = result.pop("opened")
        result["joint_F"] = sum(e["phase"] == "dense_joint" for e in result["trace"])
        result["joint_Q"] = result["Q"] - result["ordinary_Q"]
        return result


def audit(report, origin, cap, mask, eos, *, offer=Q):
    """Replay the rows, visibility, token writes, settlement and delivered IDs."""
    x = [mask] * cap
    end, head = origin + cap, origin // B * B
    resident, dirty = set(range(origin)), set()
    early, promoted_all, discarded = set(), set(), set()
    retirement, output = {}, []
    stall = joint_f = joint_q = tail_q = 0
    tail_bill = {}
    done = False
    trace = report["trace"]
    failure = report["failure"]
    require(type(origin) is int and origin > 0 and report["prefill_F"] == 1
            and report["prefill_Q"] == origin and report["F"] == len(trace)
            and report["rebuild_F"] == report["rebuild_Q"] == report["OPEN_F"]
            == report["OPEN_Q"] == report["early_OPEN_F"] == report["boundary_OPEN_F"] == 0
            and not report["signals"], "Prefill/F/OPEN ledger")

    def token(r):
        return x[r-origin]

    for i, e in enumerate(trace, 1):
        require(not done and stall < 8 * B + 2, "Forward after terminal state")
        lo, split = max(origin, head), head + B
        ar = list(range(lo, min(split, end)))
        joint = offer == Q and split + B <= end and eos not in map(token, ar)
        br = list(range(split, split + B)) if joint else []
        sampled, prefix = [], []
        if offer >= B:
            as_ = ar if any(token(p) == mask for p in ar) else []
            bs = br if any(token(p) == mask for p in br) else []
            head_rows = ar if joint or as_ else sorted(set(ar) & dirty)
            sampled = as_ + bs
        else:
            from bdlm_serving.methods.t2t.budget_family import Law
            from bdlm_serving.methods.t2t.unified_rows import Block
            h = set(ar)
            plan = ordinary(offer, Block(lo, len(h), {p for p in h if token(p) == mask},
                                         dirty & h, resident & h), Law(*P))
            head_rows, sampled, prefix = map(list, (plan.rows, plan.sampled, plan.optional_prefix))
        rows = head_rows + br
        n = len(rows)
        require(0 < n <= offer and e["rows"] == rows and e["F_index"] == i and e["F"] == 1
                and e["offer"] == offer and e["head_start"] == head and e["head_rows"] == head_rows
                and e["tail_rows"] == br and e["sampled"] == sampled and e["prefix"] == prefix
                and e["phase"] == ("dense_joint" if joint else "ordinary") and "open" not in e
                and e["q"] == e["lm_head_q"] == n
                and e["layer_physical_q"] == e["layer_kv_writes"] == [n]*20
                and e["expert_extra_calls"] == (19 if joint else 0), f"Forward geometry #{i}")
        projected = set(rows)
        clean = (resident - dirty) | projected
        visible = max(r for r in clean if r < (rows[-1]//B+1)*B) + 1
        require(e["visible_kv"] == visible and e["masked_kv"] == sorted(set(range(visible))-clean)
                and e["cold"] == sorted(projected-resident)
                and e["dirty_before"] == sorted(dirty) and e["dirty_paid"] == sorted(dirty & projected),
                f"Dirty/visible before #{i}")
        if joint:
            early.add(split)
            joint_f += 1
            joint_q += n
            tail_q += len(br)
            tail_bill[split] = tail_bill.get(split, 0) + len(br)
        resident |= projected
        dirty -= projected
        last_write = -1
        for r, old, value in e["updates"]:
            require(r > last_write and r in sampled and token(r) == old and old != value,
                    f"Unjustified/duplicate token write #{i}")
            x[r-origin] = value
            dirty.add(r)
            last_write = r
        retired, promoted, dropped = [], [], []
        while not done:
            stop = min(head+B, end)
            block = range(max(origin, head), stop)
            if any(p not in resident or p in dirty or token(p) == mask for p in block):
                break
            ids = [token(p) for p in block]
            retired.append(head)
            retirement[str(head)] = i
            if eos in ids or stop == end:
                output.extend(ids[:ids.index(eos)+1] if eos in ids else ids)
                done = True
                if stop in early:
                    discarded.add(stop)
                    dropped = sorted(p for p in dirty if p >= stop)
                    dirty.difference_update(dropped)
                    resident.difference_update(range(stop, min(stop+B, end)))
            else:
                output.extend(ids)
                head = stop
                if head in early:
                    promoted.append(head)
                    promoted_all.add(head)
        require(e["retired"] == retired and e["promoted"] == promoted
                and e["discarded_debt"] == dropped and e["dirty_after"] == sorted(dirty),
                f"Settlement/retirement #{i}")
        stall = 0 if retired else stall+1

    require((done and failure is None and report["output_ids"] == output)
            or (not done and stall == 8 * B + 2 and failure == NONCONVERGENT
                and report["output_ids"] == []), "Terminal state")
    require(report["Q"] == sum(e["q"] for e in trace) == joint_q + report["ordinary_Q"]
            and report["joint_F"] == joint_f and report["joint_Q"] == joint_q
            and report["ordinary_F"] + joint_f == report["F"]
            and report["max_decoder_Q"] == max(e["q"] for e in trace)
            and report["tail_Q"] == tail_q and report["ordinary_tail_Q"] == 0
            and report["early_resident"] == sorted(early)
            and report["promoted"] == sorted(promoted_all) and report["discarded"] == sorted(discarded)
            and report["discarded_tail_Q"] == sum(tail_bill[s] for s in discarded)
            and {str(k): v for k, v in report["retirement_F"].items()} == retirement,
            "Total decoder/tail/debt ledger")
