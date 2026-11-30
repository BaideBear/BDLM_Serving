"""Read-only lookup of the frozen response90 first-decision curves (no GPU)."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path


TABLES = {
    "llada21": (32, "ed204c3b5f5f9074923023b00ac1fce256b2e26ad531ed65c3ac9997a482f727"),
    "gemma": (256, "dddf6fab821a35ef5786743795aecce810436e2cbbc071c2fd8e3ef3db66a4f7"),
}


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

    def __init__(self, model, csv_path, cohort="full90"):
        if model not in TABLES or cohort not in ("full90", "original30"):
            raise ValueError("unknown model or cohort")
        self.model, self.cohort = model, cohort
        self.width, digest = TABLES[model]
        blob = Path(csv_path).read_bytes()
        if hashlib.sha256(blob).hexdigest() != digest:
            raise ValueError("not the frozen table for this model")
        self._rows = {}
        for r in csv.DictReader(io.StringIO(blob.decode("ascii"))):
            if r["cohort"] == cohort and r["path"] == "all" and r["phase"] != "all":
                self._rows[r["mode"], r["phase"], int(r["q"])] = r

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
            estimates.append(dict(q=q, questions=counts[0], states=counts[1], estimate=metrics))
        return dict(model=self.model, cohort=self.cohort, successor_mode=mode,
                    head_phase=phase, arms=estimates)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=TABLES)
    p.add_argument("csv_path", type=Path)
    p.add_argument("state", help="JSON containing settled pre-decision state")
    p.add_argument("--cohort", choices=("full90", "original30"), default="full90")
    args = p.parse_args()
    try:
        print(json.dumps(FirstStepCurve(args.model, args.csv_path, args.cohort).query(
            **json.loads(args.state)), allow_nan=False, indent=2))
    except (ValueError, TypeError) as exc:
        p.error(str(exc))
