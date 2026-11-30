"""Parameterized same-card comparison for the Q8/Q16 paid-EOS small tiers.

This mirrors ``llada_paid_eos_formal.compare`` (released Q4 SHA untouched) but
takes the actual offer (8 or 16) instead of hard-coding Q4.  The final KV
settlement is checked against the real debt in chunks of exactly ``offer``.
"""
from . import llada_paid_eos_probe as probe
from .llada_eos_frontier import opportunity


def compare(parent, candidate, origin, offer, cap=probe.CAP):
    """Oracle replay vs the real same-card candidate at this offer."""
    if offer not in (8, 16):
        raise ValueError("small-tier offer must be 8 or 16")
    oracle = opportunity(dict(parent, origin=origin, cap=cap), offer=offer)
    s, e = parent["trace"], candidate["trace"]
    trigger, k = oracle["triggered"], oracle["signal_F"]
    signal = k if trigger else None
    expected = dict(eos_signal_F=signal, eos_stop=oracle["stop"],
                    output_ids=oracle["ids"], F=oracle["F"], Q=oracle["Q"],
                    eos_settle_F=oracle["pay_F"], eos_settle_Q=oracle["pay_Q"],
                    failure=None if trigger else parent["failure"])
    if (any(candidate[key] != val for key, val in expected.items())
            or len(e) != candidate["F"]
            or sum(v["q"] for v in e) != candidate["Q"]):
        raise ValueError("Real bill or delivered tokens differ from online replay")
    # Stock must be identical up to the decision; no-trigger compares all of it.
    if probe.digest(s[:k]) != probe.digest(e[:k]):
        raise ValueError("Measured trajectory changed before the decision")
    debt = oracle["debt"]
    for j, event in enumerate(e[k:]):
        rows = debt[j * offer:(j + 1) * offer]
        left = debt[(j + 1) * offer:]
        if (not rows or event["phase"] != "paid_eos" or event["updates"]
                or event["sampled"] or event["retired"] or event["promoted"]
                or event["discarded_debt"] or event["rows"] != rows
                or event["dirty_paid"] != rows
                or event["dirty_before"] != rows + left
                or event["dirty_after"] != left or event["F"] != 1
                or event["F_index"] != k + j + 1 or event["q"] != len(rows)
                or event["lm_head_q"] != len(rows)
                or event["layer_physical_q"] != [len(rows)] * 20
                or event["layer_kv_writes"] != [len(rows)] * 20):
            raise ValueError("Final KV write did not match measured debt")
    return dict(triggered=trigger, signal_F=signal, pay_F=oracle["pay_F"],
                pay_Q=oracle["pay_Q"], same_ids=oracle["same_ids"])
