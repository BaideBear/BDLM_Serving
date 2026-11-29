"""Shared invariants for frozen Q64/Q128 boundary-only D."""
from hashlib import sha256

B, OPEN = 256, 32
EOS = {1, 50, 106}
SAMPLES_SHA = "bc9e457ddebd1eb0062c495f13f31cfc86b18e3cebbd90c3da08674f7ab65aed"
SCORER_SHA = "a72cec90206f69616b9de436d052f6df54cf075ba9abeac4a75a11e46587d692"


def need(ok, why):
    if not ok:
        raise RuntimeError(why)


def sig(obj):
    return sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"),
                             allow_nan=False).encode()).hexdigest()


def boundary_positions(origin, ordinal):
    start = origin + B * ordinal
    return tuple(range(start, start + OPEN))


class Auth:
    """One grant after each continuing encoder commit; consumed by next tick."""
    def __init__(self):
        self.pending = None
        self.used = []

    def observe(self, event, *, ready, ordinal):
        need(self.pending is None, "boundary authorization was not consumed")
        if event.get("encoded"):
            need(ready and ordinal == event["ordinal"] + 1
                 and event["encoder_F"] == 1 and event["encoder_Q"] == B,
                 "invalid encoded boundary commit")
            self.pending = (ordinal, event["tick"] + 1)

    def take(self, ordinal, tick):
        if self.pending != (ordinal, tick):
            if self.pending is not None:
                raise RuntimeError("stale boundary authorization")
            return False
        self.pending = None
        self.used.append(tick)
        return True


def check_boundaries(out, trace, boundaries):
    steps, positions = trace["steps"], trace["positions"]
    need(len(steps) == len(positions) == out["decoder_F"], "trace bill mismatch")
    expected = []
    for j, prev in enumerate(steps[:-1]):
        if not prev.get("encoded"):
            continue
        need(steps[j+1]["tick"] == j+1 and not steps[j+1].get("encoded"),
             "boundary is not the next paid tick")
        ordinal = prev["ordinal"] + 1
        origin = len(trace["encoder"][0][0])
        pos = boundary_positions(origin, ordinal)
        part, = steps[j+1]["parts"]
        need(steps[j+1]["ordinal"] == part["ordinal"] == ordinal
             and steps[j+1]["q"] == steps[j+1]["decoder_Q"] == OPEN
             and steps[j+1]["decoder_F"] == 1 and not steps[j+1]["encoder_F"]
             and part["phase"] == "sample"
             and part["rows"] == part["sampled"] == list(range(OPEN))
             and positions[j+1] == list(pos), "invalid boundary geometry")
        expected.append(j+1)
    need([e["tick"] for e in boundaries] == expected, "missed/extra boundary")
    need(len(boundaries) == out["encoder_F"], "boundary/encoder mismatch")
    return expected


def finalize_boundaries(out, trace, ledger):
    """Attach the execution ledger, then require it to match physical trace."""
    ticks = check_boundaries(out, trace, ledger)
    trace["boundaries"] = ledger
    return ticks


def mother_check(out, trace, mother):
    checks = dict(input_equal=out["input_sha256"] == mother["input_sha256"],
                  ids_equal=out["output_ids"] == mother["ids"],
                  tape_equal=out["tape"] == mother["tape"],
                  positions_equal=trace["positions"] == mother["projections"],
                  bills_equal=all(out[k] == mother[k] for k in
                      ("correct", "N", "F", "decoder_F", "encoder_F", "decoder_Q")))
    need(all(checks.values()), f"same-card S mother mismatch: {checks}")
    return checks


import json
