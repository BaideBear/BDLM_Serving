"""Audit pre-forward close plans, then evaluate the mixed curve on all sealed rows."""
import argparse
from collections import Counter, defaultdict
import csv
from functools import lru_cache
from math import fsum, isclose
from pathlib import Path

from bdlm_serving.methods.t2t.closing_curve import action_key, exact_rate, gemma_close, llada_writeback
from bdlm_serving.methods.t2t.first_step_curve import DEBT_MIN_QUESTIONS, debt_band
from tools.response90_empirical import decisions
from tools.response90_question_holdout import labels
from tools.response90_summary import BASE


def cursor_after(previous, head, mother_q):
    """Archived random mother has no cursor field. Use only its actual past action."""
    if previous is None or previous[0] != head["ordinal"]:
        return 0  # fresh canvas / encoder advanced
    _, old, old_dirty, old_cursor = previous
    if head["M"]:
        return None
    if old["M"]:
        return 0  # accepted changed; verify/drain cannot do this
    if old["rebuild"]:
        return old_cursor if mother_q < 256 else None
    work = gemma_close(mother_q, missing_masks=0, cursor=old_cursor, dirty=old_dirty,
                       rebuild=False, joint=False, parked_tail=False)
    if work is None:
        return None
    end = work.verify[1] if work.verify is not None else old_cursor
    if end == 256:
        raise ValueError("full verification cannot preserve a nonterminal head ordinal")
    return end


def audit(model, root, manifest, special, eos):
    obs, orig = [], set()
    prev_key = prev = None
    for i, old, path, mode, phase, header, row, arms, bills, frame in decisions(
            model, root, manifest, with_head_frame=True):
        if old:
            orig.add(i)
        state = row["state"]
        head = state["head"] if isinstance(state["head"], dict) else state
        _, ids, (_, dirty, eligible, initialized) = frame
        if (path, i) != prev_key:
            prev = None
        prev_key = (path, i)
        plans = {}
        if model == "gemma":
            cold = int(head["cold_write_debt_hex"], 16)
            if dirty is None or dirty & cold:
                raise ValueError("incomplete or duplicate head debt")
            dirty |= cold
            cursor = cursor_after(prev, head, row["mother_offer"]) if path == "uniform" else 0
            prev = (head["ordinal"], head, dirty, cursor)
        menu = BASE[model] + ((BASE[model][-1]*2,) if mode in ("can_open", "resident") else ())
        for q in menu:
            if model == "llada21":
                # Registered random source dispatches ordinary CombinedRequest. The
                # other two sources dispatch edit-enabled adapters on no-MASK heads.
                plan = llada_writeback(q, ordinary=path == "uniform", resident_tail=state.get("succ_resident"),
                                       pending_eos=state.get("eos_confirmed"), ids=ids, eligible=eligible,
                                       initialized=initialized, dirty=dirty, mask_id=header["mask_id"],
                                       eos_ids=eos, special_ids=special)
            else:
                plan = gemma_close(q, missing_masks=head["M"], cursor=cursor, dirty=dirty,
                                   rebuild=head["rebuild"], joint=q==512,
                                   parked_tail=q<512 and state["tail"] is not None)
            plans[q] = plan
        # Read targets and post-action telemetry only after predicting every sibling.
        for q, p in plans.items():
            if p is None:
                continue
            b, a = bills[q], arms[q]
            if (p.decoder_q, p.decoder_f) != (b["decoder_q"], b["decoder_f"]) or (
                    p.delivered is not None and p.delivered != b["dN"]):
                raise ValueError(f"work/delivery mismatch: {model}/{path}/{i}/Q{q}/{p}")
            if b["m2t"] or b["t2t"]:
                raise ValueError("unexpected edit in a close plan")
            if model == "llada21":
                if a["sampled_rows"] or a["phase"] != "ordinary":
                    raise ValueError("not the claimed writeback")
            else:
                e, = a["events"]
                if (e.get("verify_range") != (list(p.verify) if p.verify else None)
                        or any(part["sampled"] for part in e["parts"])):
                    raise ValueError(f"incorrect precomputed validation interval {path}/{i}/{q}/{p}")
        for target, y in labels(bills):
            lo, hi = target
            low, high = plans.get(lo), plans[hi]
            complete = high is not None and (not lo or low is not None)
            key = action_key(low, high) if complete else None
            exact = exact_rate(low, high) if complete else None
            if exact is not None and exact != y:
                raise ValueError("incorrect exact rate")
            band = debt_band(head["D"], BASE[model][-1], target)
            obs.append((i, path, (lo, hi, mode, phase), band, key, exact, y, complete))
    return obs, orig


def fit(obs, orig):
    sums = defaultdict(lambda: defaultdict(lambda: [0., 0]))
    for i, path, cell, band, key, _, y, _ in obs:
        for group in (("all", ""), ("band", band)) + ((("action", key),) if key else ()):
            a = sums[cell, group][i]
            a[0] += y
            a[1] += 1

    @lru_cache(None)
    def mean(cell, name, value, held):
        means = [s/n for j, (s, n) in sums[cell, (name, value)].items() if j != held]
        return (fsum(means)/len(means) if means else None), len(means)

    losses = defaultdict(lambda: defaultdict(Counter))
    for i, path, cell, band, key, exact, y, complete in obs:
        base, support = mean(cell, "band", band, i)
        if support < DEBT_MIN_QUESTIONS:
            base, _ = mean(cell, "all", "", i)
        value, learned = exact, False
        if value is None and key:
            estimate, support = mean(cell, "action", key, i)
            if support >= DEBT_MIN_QUESTIONS:
                value, learned = estimate, True
        if value is None:
            value = base
        for group in ("all", path):
            losses[cell[:2], group][i].update(dict(n=1, planned=int(complete), exact=int(exact is not None),
                                                    learned=int(learned), base=abs(base-y), mix=abs(value-y)))
    scores = []
    for ((lo, q), path), by_i in sorted(losses.items()):
        for cohort in ("full90", "original30", "new60"):
            xs = [v for i, v in by_i.items() if cohort == "full90" or (i in orig)==(cohort=="original30")]
            if not xs:
                continue
            scores.append(dict(cohort=cohort, path=path, low_q=lo, q=q, questions=len(xs),
                               states=sum(v["n"] for v in xs), planned=sum(v["planned"] for v in xs),
                               exact=sum(v["exact"] for v in xs), learned=sum(v["learned"] for v in xs),
                               debt_mae=fsum(v["base"]/v["n"] for v in xs)/len(xs),
                               action_mae=fsum(v["mix"]/v["n"] for v in xs)/len(xs),
                               better=sum(v["mix"] < v["base"]-1e-9 for v in xs),
                               worse=sum(v["mix"] > v["base"]+1e-9 for v in xs)))
    cells = []
    for (cell, (name, key)), qs in sorted(sums.items()):
        if name == "action":
            lo, q, mode, phase = cell
            value, n = mean(cell, name, key, None)
            cells.append(dict(low_q=lo, q=q, mode=mode, phase=phase, action=key, questions=n,
                              states=sum(v[1] for v in qs.values()), question_mean=value))
    return scores, cells


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=BASE)
    for k in ("root", "manifest", "debt_scores", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--special", type=int, nargs="+")
    p.add_argument("--eos", type=int, nargs="+")
    a = p.parse_args()
    if a.model == "llada21" and not (a.eos and a.special):
        p.error("pass checkpoint special and EOS IDs")
    scores, cells = fit(*audit(a.model, a.root, a.manifest, a.special, a.eos))
    with a.debt_scores.open() as f:
        ref = {(r["cohort"], r["path"], int(r["low_q"]), int(r["q"])): r for r in csv.DictReader(f)}
    for r in scores:
        base = ref.pop((r["cohort"], r["path"], r["low_q"], r["q"]))
        if (not isclose(r["debt_mae"], float(base["debt_mae"]), abs_tol=1e-10)
                or (r["questions"], r["states"]) != (int(base["questions"]), int(base["states"]))):
            raise ValueError("held-out parent curve mismatch")
    if ref:
        raise ValueError("missing reference groups")
    a.out.mkdir(exist_ok=False)
    for name, rows in (("scores", scores), ("cells", cells)):
        if rows:
            with (a.out/(a.model+"-closing-"+name+".csv")).open("x", newline="") as f:
                w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
                w.writeheader()
                w.writerows(rows)


if __name__ == "__main__":
    main()
