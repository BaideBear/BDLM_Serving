"""Adjacent physical decoder calls only. The unit of observation is a native draw."""
from hashlib import sha256
import json
import math


def digest(value):
    return sha256(json.dumps(value, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


class Triple:
    def __init__(self):
        self.last = None
        self.previous = {}

    def observe(self, *, block, tick, positions, proposals, probabilities, native, excluded_ids):
        if list(positions) != sorted(set(positions)):
            raise ValueError("Unordered or duplicate paid MASK")
        prev = self.previous if self.last == (block, tick-1) else {}
        cur = {}
        for i, tok, p, accepted in zip(positions, proposals, probabilities, native, strict=True):
            if not math.isfinite(p) or not 0 <= p <= 1:
                raise ValueError("Invalid drawn-token probability")
            if accepted or tok in excluded_ids or p <= .5:
                continue
            old, k = prev.get(i, (None, 0))
            cur[i] = (tok, 1 + (k if tok == old else 0))
        self.previous, self.last = cur, (block, tick)
        return tuple(i for i, (_, k) in cur.items() if k >= 3)


SIX = [7, 13, 25, 33, 55, 71]
KEYS = ("ids", "D", "E", "Q", "F", "events", "route_F", "terminal_eos", "physical",
        "physical_positions", "encoder", "projection_widths_verified", "peak_decoder_Q")


def archived(case, special):
    ledger, hit, draws, den = Triple(), [], [], 0
    for s in case["tape"]:
        measured = [p for p in s["proposals"] if p["position"] in set(s["masks_before"])]
        assert s["rows"] == sorted(set(s["rows"])) and set(s["sampled"]) <= set(s["rows"])
        assert [p["position"] for p in s["proposals"]] == s["sampled"]
        den += len(measured)
        take = ledger.observe(block=s["head"], tick=s["tick"],
                              positions=[p["position"]-s["block"] for p in measured],
                              proposals=[p["draft_id"] for p in measured],
                              probabilities=[p["confidence"] for p in measured],
                              native=[p["accepted"] for p in measured], excluded_ids=special)
        if take:
            hit.append([s["tick"], list(take)])
        draws.append([[p["position"]-s["block"], p["old_id"], p["draft_id"], p["confidence"],
                       p["accepted"], p.get("live_next_id")] for p in s["proposals"]])
    return dict(index=case["index"], hits=hit, measured_masks=den, draws_sha=digest(draws))
