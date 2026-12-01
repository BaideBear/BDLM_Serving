"""Read-only lookup of the frozen response90 first-decision curves (no GPU)."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

from .closing_curve import action_key, exact_rate, gemma_close, llada_writeback


TABLES = {
    "llada21": (32, "ed204c3b5f5f9074923023b00ac1fce256b2e26ad531ed65c3ac9997a482f727"),
    "gemma": (256, "dddf6fab821a35ef5786743795aecce810436e2cbbc071c2fd8e3ef3db66a4f7"),
}
BLOCK_DIGESTS = {
    "llada21": "2c4b405bdef0f6a97ec4526bcd7d2edb137f49ac5ab8bbd6452669da25f5f585",
    "gemma": "7946c53c95486be97edcc34791c8284ae9dc2148dbb6579322c70d5c8a79eabf",
}
BLOCK_FIELDS = ("q", "sample", "m2t", "revoked", "t2t", "net")
DEBT_DIGESTS = {
    "llada21": "4bacae56e7ff14e2f39bf69e845b1fb02a1da1c3f58f18a7bde15498e5c560cb",
    "gemma": "a1f091a750a4abad22e9860fb5bb6467ba6c4e526eb80ffefb7c446634be23b4",
}
DEBT_MIN_QUESTIONS = 8
GEMMA_CLOSE_DIGEST = "6b706a56541bbca763d0085a91a23d892b0fc2c9835210112e85c109d8fabc34"


def debt_band(d, width, target):
    lo, hi = target
    cap = min(lo or hi, width)
    if type(d) is not int or not 0 <= d <= width or cap < 1:
        raise ValueError("invalid pre-decision debt or target")
    return "zero" if not d else "below" if d < cap else "at_or_above"


def _read_table(path, digest):
    blob = Path(path).read_bytes()
    if hashlib.sha256(blob).hexdigest() != digest:
        raise ValueError("not the frozen table for this model")
    return csv.DictReader(io.StringIO(blob.decode("ascii")))


def head_phase(m, u, width):
    if not m:
        return "no_masks"
    if u:
        return "unbuilt"
    return "tail" if 4*m <= width else "rolling"


def _block(width, block):
    if not isinstance(block, dict) or set(block) != {"valid", "M", "U", "D"}:
        raise ValueError("block must specify valid, M, U and D")
    n, m, u, d = (block[k] for k in ("valid", "M", "U", "D"))
    if any(type(x) is not int for x in (n, m, u, d)) or not (
            0 < n <= width and 0 <= m <= n and min(u, d) >= 0 and u+d <= n):
        raise ValueError("invalid physical block counts")


class FirstStepCurve:
    """Load a single sealed table once; each query is a pre-decision lookup."""

    def __init__(self, model, csv_path, cohort="full90", *, block_work_csv=None, debt_csv=None,
                 close_csv=None):
        if model not in TABLES or cohort not in ("full90", "original30"):
            raise ValueError("unknown model or cohort")
        self.model, self.cohort = model, cohort
        self.width, digest = TABLES[model]
        self._rows = {}
        for r in _read_table(csv_path, digest):
            if r["cohort"] == cohort and r["path"] == "all" and r["phase"] != "all":
                self._rows[r["mode"], r["phase"], int(r["q"])] = r
        self._blocks = None
        if block_work_csv is not None:
            self._blocks = {(r["mode"], r["phase"], int(r["q"])): r
                            for r in _read_table(block_work_csv, BLOCK_DIGESTS[model])
                            if r["cohort"] == cohort}
            if self._rows.keys() != self._blocks.keys():
                raise ValueError("curve group mismatch")
            for k, r in self._blocks.items():
                base = self._rows[k]
                if (r["questions"], r["states"]) != (base["questions"], base["anchors"]):
                    raise ValueError("curve support mismatch")
        self._debt = None
        if debt_csv is not None:
            if cohort != "full90":
                raise ValueError("debt estimates are fitted on full90 only")
            self._debt = {(r["mode"], r["phase"], int(r["low_q"]), int(r["q"]), r["band"]): r
                          for r in _read_table(debt_csv, DEBT_DIGESTS[model])}
        self._close = {}
        if close_csv is not None:
            if model != "gemma" or self._debt is None:
                raise ValueError("Gemma close estimates require the full90 debt table")
            self._close = {(r["mode"], r["phase"], int(r["low_q"]), int(r["q"]), r["action"]): r
                           for r in _read_table(close_csv, GEMMA_CLOSE_DIGEST)}

    def _debt_estimate(self, mode, phase, low, high, dirty):
        group = debt_band(dirty, self.width, (low, high))
        key = (mode, phase, low, high)
        child = self._debt.get((*key, group))
        support = int(child["questions"]) if child is not None else 0
        use_child = support >= DEBT_MIN_QUESTIONS
        r = child if use_child else self._debt.get((*key, "all"))
        if r is None:
            return None
        return dict(low_q=low, q=high, band=group, band_questions=support,
                    fallback=not use_child, questions=int(r["questions"]),
                    states=int(r["states"]), question_mean=float(r["question_mean"]))

    def query(self, *, head, tail, open_legal, tail_usable, terminal, settled):
        """Flags are resolved by the request engine, not inferred from M or from probes."""
        if terminal is not False or settled is not True:
            raise ValueError("query requires a settled, non-terminal decision")
        if type(open_legal) is not bool or type(tail_usable) is not bool:
            raise ValueError("unknown successor eligibility")
        _block(self.width, head)
        if tail is not None:
            _block(self.width, tail)
        if (tail is None and tail_usable) or (tail is not None and open_legal):
            raise ValueError("successor presence contradicts gate")
        mode = (("resident" if tail_usable else "parked") if tail is not None else
                ("can_open" if open_legal else "head_only"))
        phase = head_phase(head["M"], head["U"], self.width)
        menu = [self.width//8, self.width//4, self.width//2, self.width]
        if open_legal or tail_usable:
            menu.append(2*self.width)
        estimates = []
        for q in menu:
            r = self._rows.get((mode, phase, q))
            counts, metrics = (0, 0), None
            if r is not None:
                items, states = int(r["questions"]), int(r["anchors"])
                counts = items, states
                metrics = {
                    "question_mean_dN_per_F": float(r["question_mean"]),
                    "state_mean_dN_per_F": float(r["anchor_mean"]),
                    "state_mean": {out: int(r[k])/states for k, out in (
                        ("delivered", "dN"), ("forwards", "generation_F"),
                        ("decoder_q", "decoder_Q"), ("m2t", "M2T"), ("t2t", "T2T"))},
                }
                if self._blocks is not None:
                    work = self._blocks[mode, phase, q]
                    metrics["question_mean_block_work"] = {
                        role: {k: float(work[f"{role}_{k}_qmean"]) for k in BLOCK_FIELDS}
                        for role in ("head", "tail")}
            estimates.append(dict(q=q, questions=counts[0], states=counts[1], estimate=metrics))
        out = dict(model=self.model, cohort=self.cohort, successor_mode=mode,
                   head_phase=phase, arms=estimates)
        if self._debt is not None:
            # Paired deltas use the low arm's band on both siblings, not a subtraction
            # between predictions conditioned on two different groups of states.
            out["debt_conditioned"] = dict(
                rate=[self._debt_estimate(mode, phase, 0, q, head["D"]) for q in menu],
                paired_delta=[self._debt_estimate(mode, phase, lo, hi, head["D"])
                              for lo, hi in zip(menu, menu[1:])])
        if self._blocks is not None and menu[-1] == 2*self.width:
            lo, hi = (el["estimate"] for el in estimates[-2:])
            out["B_to_2B_question_mean_delta"] = None if hi is None or lo is None else {
                role: {k: hi["question_mean_block_work"][role][k]-lo["question_mean_block_work"][role][k]
                       for k in BLOCK_FIELDS} for role in ("head", "tail")}
        return out

    def query_closing(self, *, work_state=None, **state):
        """Return the one-step rates and same-state paired deltas; no budget selection.

        Supply CPU-side pre-action fields only. Omit work_state, or pass an
        unknown Gemma cursor, when the controller cannot establish the plan.
        """
        if self._debt is None:
            raise ValueError("closing lookup requires a full90 debt fallback")
        base = self.query(**state)
        mode, phase = base["successor_mode"], base["head_phase"]
        head, tail = state["head"], state["tail"]
        qs = [a["q"] for a in base["arms"]]
        plans = dict.fromkeys(qs)
        if work_state is not None and phase == "no_masks":
            if self.model == "llada21":
                v = work_state
                elig = v["eligible"]
                if (elig is not None and (bin(elig).count("1") != head["valid"]
                        or (v["initialized"] is not None and bin(elig & ~v["initialized"]).count("1") != head["U"])
                        or (v["dirty"] is not None and bin(elig & v["dirty"]).count("1") != head["D"])
                        or any(t == v["mask_id"] for j, t in enumerate(v["ids"]) if elig & (1 << j)))):
                    raise ValueError("head counts differ from physical rows")
                plans = {q: llada_writeback(q, resident_tail=tail is not None, **v) for q in qs}
            else:
                warm, cold = work_state["warm_dirty"], work_state["cold_dirty"]
                if (head["valid"] != self.width or any(type(x) is not int or
                        not 0 <= x < (1 << self.width) for x in (warm, cold)) or warm & cold
                        or bin(warm).count("1") != head["D"] or bin(cold).count("1") > head["U"]):
                    raise ValueError("invalid warm/cold debt")
                plans = {q: gemma_close(q, missing_masks=head["M"], rebuild=work_state["rebuild"],
                                        cursor=work_state["cursor"], dirty=warm|cold, joint=q==512,
                                        parked_tail=q<512 and tail is not None) for q in qs}
        def prediction(lo, hi):
            a, b = plans.get(lo), plans[hi]
            complete = b is not None and (not lo or a is not None)
            value = exact_rate(a, b) if complete else None
            if value is not None:
                return dict(low_q=lo, q=hi, value=value, source="exact", questions=None)
            key = action_key(a, b) if complete else None
            row = self._close.get((mode, phase, lo, hi, key))
            if row and int(row["questions"]) >= DEBT_MIN_QUESTIONS:
                return dict(low_q=lo, q=hi, value=float(row["question_mean"]), source="close_cell",
                            questions=int(row["questions"]))
            ref = self._debt_estimate(mode, phase, lo, hi, head["D"])
            return dict(low_q=lo, q=hi, value=None if ref is None else ref["question_mean"],
                        source="unsupported" if ref is None else "debt_fallback",
                        questions=0 if ref is None else ref["questions"])
        return dict(model=self.model, mode=mode, phase=phase, rate=[prediction(0, q) for q in qs],
                    paired_delta=[prediction(lo, hi) for lo, hi in zip(qs, qs[1:])],
                    plans={q: None if p is None else dict(kind=p.kind, decoder_q=p.decoder_q,
                                                          decoder_f=p.decoder_f, verify=p.verify,
                                                          exact_delivered=p.delivered)
                           for q, p in plans.items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=TABLES)
    p.add_argument("csv_path", type=Path)
    p.add_argument("state", help="JSON containing settled pre-decision state")
    p.add_argument("--cohort", choices=("full90", "original30"), default="full90")
    p.add_argument("--block-work", type=Path, help="optional frozen block-work CSV for this model")
    p.add_argument("--debt", type=Path, help="optional frozen full90 debt-cell CSV for this model")
    args = p.parse_args()
    try:
        print(json.dumps(FirstStepCurve(args.model, args.csv_path, args.cohort,
                                        block_work_csv=args.block_work, debt_csv=args.debt).query(
            **json.loads(args.state)), allow_nan=False, indent=2))
    except (ValueError, TypeError) as exc:
        p.error(str(exc))
