"""Hard Q64 compact Flow W2: veto an optional first open on live generated EOS."""
from tools import llada_flow_prefix_open_h0 as runner


NAME = "llada-flow-eos-open-veto-h0-six-v1"
POLICY = "generated_eos_veto_optional_open_no_latch"


def shot(values, *, lo, plen, cap, tick, ordinal, previous_slot, frontier, native):
    start, end = max(0, plen-lo), min(runner.B, plen+cap-lo)
    generated = values[start:end] if start < end else []
    eos_rows = [lo+start+j for j, v in enumerate(generated) if v==runner.EOS]
    return dict(tick=tick, head=lo, ordinal=ordinal, previous_slot=previous_slot,
                frontier=frontier, native=native, valid=len(generated), generated_eos=bool(eos_rows),
                generated_eos_rows=eos_rows, hold=native and bool(eos_rows))


def smoke():
    eos = runner.EOS
    a = [eos, 1, runner.MASK, eos, 2, eos]+[3]*26
    k = dict(lo=32, plen=33, cap=4, tick=2, ordinal=0, previous_slot=0, frontier=1.)
    b = shot(a, **k, native=True)
    runner.check(b["hold"] and b["generated_eos_rows"]==[35] and b["valid"]==4,
                 "Only cap-valid generated EOS is evidence, including after a hole")
    runner.check(not shot(a, **k, native=False)["hold"], "Native rejection is unchanged")
    a[3] = 4
    runner.check(not shot(a, **k, native=True)["hold"], "A withdrawn EOS must not latch")
    runner.check(not shot(a, **dict(k, plen=65), native=True)["hold"], "No valid generated rows")


if __name__ == "__main__":
    runner.main(name=NAME, decide=shot, policy=POLICY, smoke=smoke)
