"""Replay ordinary selections on frozen GPU states; never infer new model scores."""
import argparse
import json
from collections import Counter
from pathlib import Path

from bdlm_serving.methods.t2t.active_coverage import ordinary_call
from bdlm_serving.methods.t2t.budget_family import Law
from bdlm_serving.methods.t2t.unified_rows import Block


class Counts:
    def __init__(self):
        self.counts, self.cases, self.first = Counter(), set(), None

    def compare(self, index, tick, plan, rows, sampled):
        self.cases.add(index)
        self.counts["ordinary_ticks"] += 1
        same_q = plan.rows == tuple(rows)
        same_sample = plan.sampled == tuple(sampled)
        self.counts["same_rows"] += same_q
        self.counts["same_sampled"] += same_sample
        self.counts["same_both"] += same_q and same_sample
        if self.first is None and not (same_q and same_sample):
            self.first = dict(index=index, tick=tick, full=plan.full, previous_rows=rows,
                              proposed_rows=plan.rows, previous_sampled=sampled, proposed_sampled=plan.sampled)

    def result(self):
        if self.cases != set(range(90)):
            raise ValueError("Incomplete frozen cohort")
        return dict(cases=len(self.cases), **self.counts, first_mismatch=self.first)


def llada(root):
    by_rule, seen = {False: Counts(), True: Counts()}, set()
    for p in sorted(root.glob("H[04]/case-*.json")):
        raw = json.loads(p.read_bytes())
        a = raw["arms"]["85"]
        i, origin, q = a["index"], a["prefill_Q"], a["q"]
        if i in seen or a["failure"] or q != 16:
            raise ValueError("Invalid Q16 input")
        seen.add(i)
        resident, resolved, debt = set(), set(), set()
        for e in a["trace"]:
            start = max(origin, 32*e["block"])
            end = min(origin+2048, 32*(1+e["block"]))
            span = set(range(start, end))
            masks = span-resolved
            if set(e["dirty_before"]) != debt or not debt <= span or e["tail_q"]:
                raise ValueError("Invalid single-head trace")
            block = Block(start, end-start, masks, debt, span & resident)
            for allow, tally in by_rule.items():
                call = ordinary_call(q, 32, [block], sampling_open=bool(masks), law=Law(0, 1),
                                     frontier_width=q, separate_first_visits=False, resample_paid=False,
                                     allow_subblock_full=allow)
                tally.compare(i, e["tick"], call, e["absolute_positions"], e["sampled"])
            resident.update(e["rows"])
            resolved.update(e["admitted"])
            resolved.difference_update(e["revoked"])
            debt = debt-set(e["rows"]) | set(e["written_absolute"])
    return {name: by_rule[allow].result() for allow, name in ((False, "physical_B"), (True, "valid_span"))}


def gemma(root):
    tally, seen = Counts(), set()
    for p in sorted(root.glob("A[02]/raw.log")):
        with p.open() as f:
            for line in f:
                if not line.startswith('{"kind":'):
                    continue
                a = json.loads(line)
                if a["kind"] != "arm" or a["dose"] != "1/4":
                    continue
                i = a["index"]
                if i in seen:
                    raise ValueError("Duplicate case")
                seen.add(i)
                trace = a["trace"]
                origin = len(trace["encoder"][0][0])
                resident, accepted, debt = set(), set(), set()
                for e in trace["steps"]:
                    h, = e["parts"]
                    start = origin+256*e["ordinal"]
                    span = set(range(start, start+256))
                    masks = span-accepted
                    if (sorted(debt) != e["dirty_before_absolute"] or len(masks) != e["head_mask_before"]
                            or len(resident) != e["head_initialized_before"] or e["offer"] != 64):
                        raise ValueError("Inconsistent previous canvas state")
                    if e["route"] in ("sparse", "drain"):
                        block = Block(start, 256, masks, debt, resident)
                        call = ordinary_call(64, 256, [block], sampling_open=bool(masks) and h["age_before"] < 48,
                                             law=Law(1, 4), frontier_width=0, separate_first_visits=True,
                                             resample_paid=True)
                        tally.compare(i, e["tick"], call, e["positions"], e["sampled_absolute"])
                    elif e["route"] in ("verify", "verify_paid", "verify_paid_prefix"):
                        tally.counts["verify_ticks_excluded"] += 1
                    else:
                        raise ValueError(f"Unexpected route {e['route']}")
                    resident.update(e["positions"])
                    accepted.update(start+j for j in h["admitted"])
                    accepted.difference_update(start+j for j in h["revoked"])
                    debt = debt-set(e["positions"]) | set(e["written_absolute"])
                    if e["encoded"]:
                        if debt:
                            raise ValueError("Encoder commit with unpaid debt")
                        resident, accepted = set(), set()
    return tally.result()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    print(json.dumps(dict(
        purpose="Same-state ordinary-call replay, not a GPU trajectory or a score",
        llada_q16=llada(args.results/"llada-q16-frontier-mask-grid-h0h4-frozen90-v1"),
        gemma_q64=gemma(args.results/"gemma-live-q64-close-prefix-dose-grid90-v1")), indent=2))
