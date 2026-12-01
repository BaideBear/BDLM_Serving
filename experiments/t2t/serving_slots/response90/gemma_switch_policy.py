"""A single optional Q256 grant per physical Gemma block, never on entry."""
from bdlm_serving.methods.t2t.closing_curve import action_key, exact_rate, gemma_close
from bdlm_serving.methods.t2t.first_step_curve import DEBT_MIN_QUESTIONS, debt_band, head_phase


ARMS = ("fixed128", "blind_second", "delayed_close", "curve_close")
TARGETS = ((0, 128), (0, 256), (128, 256))


def cell_key(lo, hi, mode, phase, name, group):
    return f"{lo}/{hi}/{mode}/{phase}/{name}/{group}"


def quotes(fold, *, mode, m, u, warm, dirty, cursor, rebuild):
    phase = head_phase(m, u, 256)
    plans = {q: gemma_close(q, missing_masks=m, rebuild=rebuild, cursor=cursor, dirty=dirty,
                            joint=False, parked_tail=False) for q in (128, 256)}
    rates = []
    for lo, hi in TARGETS:
        a, b = plans.get(lo), plans[hi]
        complete = b is not None and (not lo or a is not None)
        v = exact_rate(a, b) if complete else None
        if v is not None:
            rates.append([v, "exact", 0])
            continue
        key = action_key(a, b) if complete else None
        band = debt_band(warm, 256, (lo, hi))
        for name, group in (("action", key), ("band", band), ("parent", "")):
            if group is None:
                continue
            x = fold.get(cell_key(lo, hi, mode, phase, name, group))
            if x and x[1] >= (1 if name == "parent" else DEBT_MIN_QUESTIONS):
                rates.append([x[0], name, x[1]])
                break
        else:
            rates.append([None, "unsupported", 0])
    return plans, rates


def grant(arm, *, offset, seen_close, used, missing, plans, delta):
    if arm not in ARMS:
        raise ValueError("unregistered policy")
    if offset == 0 or used or arm == "fixed128":
        return 128
    if arm == "blind_second":
        return 256 if offset == 1 else 128
    if arm == "delayed_close":
        return 256 if missing == 0 and seen_close == 1 else 128
    return 256 if (plans[128] is not None and plans[128].kind != "full_verify"
                   and plans[256] is not None and plans[256].kind == "full_verify"
                   and delta is not None and delta > 0) else 128
