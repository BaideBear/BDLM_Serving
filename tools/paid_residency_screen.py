"""Paired screen on top of the frozen paid-row driver; no change to Q selection."""
import runpy
import sys
from pathlib import Path
from unittest.mock import patch


def install(w):
    old_eval, old_select = w.evaluate, w.selector

    def evaluate(handle, task, arm):
        gates = []

        def select(ordinary, decision, states_n, opened, can_sample, full_live, accepted, pos, base):
            args = (ordinary, decision, states_n, opened, can_sample)
            tail = (accepted, pos, base)
            warm = old_select(*args, full_live, *tail)
            any_live = old_select(*args, True, *tail)
            new = any_live if not full_live else ()
            gates.append(dict(warm=bool(full_live), newly_eligible=list(new)))
            return warm if arm == "control" else any_live

        with patch.object(w, "selector", select):
            raw = old_eval(handle, task, "treatment")
        w.require(len(gates) == len(raw["calls"]), "missing per-forward residency receipt")
        for call, gate in zip(raw["calls"], gates):
            call["residency"] = gate
            if gate["newly_eligible"]:
                expected = [] if arm == "control" else gate["newly_eligible"]
                w.require(list(call["probe"]["applied"]) == expected, "cold reuse mismatch")
        return raw

    def pair(a, b):
        ac, bc = a["calls"], b["calls"]
        def hits(calls):
            return [i for i, c in enumerate(calls) if c["residency"]["newly_eligible"]]
        ah, bh = hits(ac), hits(bc)
        if ah or bh:
            w.require(ah and bh and ah[0] == bh[0], "unpaired first opportunity")
            i = ah[0]
            w.require(ac[:i] == bc[:i] and ac[i]["residency"] == bc[i]["residency"]
                      and ac[i]["widths"] == bc[i]["widths"] and ac[i]["measured"] == bc[i]["measured"],
                      "different prefix or physical Q before intervention")
        else:
            w.require(a == b, "different outputs or tape without exposure")
        return dict(index=a["result"]["index"], control=a["result"], treatment=b["result"],
                    stock_opportunities=len(ah), triggers=len(bh),
                    sampled=sum(len(bc[i]["probe"]["applied"]) for i in bh),
                    changed=sum(len(bc[i]["probe"]["changed"]) for i in bh),
                    admitted=sum(len(bc[i]["probe"]["admitted"]) for i in bh),
                    first=bh[0] if bh else None, ids_equal=a["ids"] == b["ids"], extra_Q=0)
    w.evaluate, w.pair = evaluate, pair


if __name__ == "__main__":
    import worker_pay as w
    install(w)
    mode = sys.argv.pop(1)
    root = Path(__file__).resolve().parent
    if mode == "run":
        import run_residency as runner
        runner.main()
    elif mode == "receive":
        runpy.run_path(str(root/"receive_confirm.py"), run_name="__main__")
    else:
        raise ValueError("expected run or receive")
