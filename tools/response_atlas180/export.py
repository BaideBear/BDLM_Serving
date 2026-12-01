"""Stream a compact, hash-checked numeric projection on each archive host."""
from collections import Counter
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys


def summary(block):
    return [block.get("valid", block.get("size")), *(block[k] for k in ("M", "U", "D"))]


def extract(gemma, r, path, B):
    s = r["state"]
    h = s["head"]
    if not isinstance(h, dict):
        h = dict(s, start=h)
    t = s.get("tail") if gemma else s.get("successor")
    b = r["mother_bill"] if gemma else r["mother"]
    offers = r["offers"] if gemma else r["menu"]
    joint = 2*B in offers
    mode = (("resident" if joint else "parked") if t is not None else
            ("can_open" if joint else "head_only"))
    assert offers == [B//8, B//4, B//2, B] + ([2*B] if joint else [])
    for desc in (h, t) if t is not None else (h,):
        valid, m, u, d = summary(desc)
        assert 0 < valid <= B and 0 <= m <= valid and min(u,d) >= 0 and u+d <= valid
    if gemma:
        assert joint == bool(s["open_legal"] or s["tail_usable"])
        phase = ("rebuild" if h.get("rebuild") else "verify" if h["M"] == 0 else
                 "cold" if h["U"] else "warm")
        step = r["index"]
        q = r.get("mother_offer")
        f, qrows = b["decoder_f"], b["decoder_q"]
        # W2 always pads to 2B. Real lanes are derived from the previous
        # settled snapshot, not the physical width.
        mother_joint = False
        mother_open = False
        admission = None
        mother_m2t = b["m2t"]
        source = r["arms"]
        budget = [[source[str(Q)]["work"][key] for key in
                   ("m2t","decoder_f","encoder_f","decoder_q")] +
                  [source[str(Q)]["dN"]] for Q in offers]
    else:
        phase = ("post_edit" if r.get("action") == "refresh" else
                 "eos_debt" if b.get("phase") == "paid_eos" or s.get("eos_confirmed") else
                 "debt" if h["M"] == 0 else "cold" if h["U"] else "warm")
        step, q = r["decision"], r.get("offer")
        f, qrows = b["F"], b["Q"]
        mother_joint = path == "flow_w2" and b["active_blocks_before"] == 2
        mother_open = bool(b.get("opens"))
        admission = None
        if mother_open:
            live_after_commit = b["active_blocks_before"] - len(b["retired"])
            assert len(b["opens"]) == 1 and live_after_commit in (0, 1)
            assert (t is not None) == bool(live_after_commit)
            admission = "overlap" if live_after_commit else "replace"
        mother_m2t = b.get("m2t", b.get("M2T"))
        budget = [[a["m2t"], a["F"], a.get("encoder_f") or 0, a["Q"], a.get("dN")]
                  for a in r["scan"]]
    assert len(budget) == len(offers)
    for m2t, df, ef, actual_q, delivered in budget:
        assert min(m2t, ef) >= 0 and df > 0 and actual_q > 0
        assert delivered is None or delivered >= 0
    return [step, h["start"], summary(h),
            [t["start"], *summary(t)] if t is not None else None, mode, phase,
            [q, f, qrows, mother_joint, mother_open, mother_m2t, admission], budget]


def main(index, expected):
    index_file = Path(index).read_bytes()
    assert sha256(index_file).hexdigest() == expected
    data = json.loads(index_file)
    assert data["question_count"] == 180 and data["path_count"] == len(data["rows"]) == 540
    model = data["model"]
    gemma = model == "gemma"
    B = 256 if gemma else 32
    totals = Counter()
    seen = set()
    paths = []
    for src in data["rows"]:
        question, path = src["index"], src["path"]
        assert (question, path) not in seen
        seen.add((question, path))
        digest = sha256()
        compact = []
        with open(src["file"], "rb") as f:
            for raw in f:
                digest.update(raw)
                row = json.loads(raw)
                if row["kind"] == "decision" and not row.get("terminal") and not row.get("skip"):
                    item = extract(gemma, row, path, B)
                    if gemma and path == "flow_w2":
                        assert item[6][1:3] == [1, 2*B]
                        if compact:
                            prev = compact[-1]
                            assert item[0] == prev[0]+1
                            prior_live = {prev[1]}
                            if prev[3] is not None:
                                prior_live.add(prev[3][0])
                        else:
                            # W2 starts with one canvas, before the first anchor.
                            ordinal = row["state"]["head"]["ordinal"]
                            prior_live = {item[1]-ordinal*B}
                        item[6][3] = len(prior_live) == 2
                        if item[3] is not None and item[3][0] not in prior_live:
                            assert item[1] in prior_live
                            item[6][6] = "overlap"
                        elif item[1] not in prior_live:
                            assert item[3] is None
                            item[6][6] = "replace"
                        item[6][4] = item[6][6] is not None
                    compact.append(item)
        assert digest.hexdigest() == src["sha256"]
        n_arms = sum(len(z[-1]) for z in compact)
        assert (len(compact), n_arms) == (src["states"], src["legal_arms"])
        assert all(y[0] > x[0] and y[1] >= x[1] for x, y in zip(compact, compact[1:]))
        totals[(src["cohort"], "paths")] += 1
        totals[(src["cohort"], "states")] += len(compact)
        totals[(src["cohort"], "arms")] += n_arms
        paths.append([question, path, src["dataset"], src["cohort"], src["reason"], compact])
    assert seen == set(product(range(180), ("native", "flow_w2", "uniform")))
    print(json.dumps(dict(model=model, B=B, index_sha256=expected,
                          totals={f"{c}/{k}":v for (c,k),v in totals.items()}, paths=paths),
                     separators=(",", ":"), allow_nan=False))


if __name__ == "__main__":
    main(*sys.argv[1:])
