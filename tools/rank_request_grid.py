"""Rank already physically verified, fixed-budget paired GPU runs. No model calls."""
import argparse
import json
from fractions import Fraction
from pathlib import Path


def require(ok, message):
    if not ok:
        raise ValueError(message)


def rank(rows, manifest, *, model, q, arms, anchor):
    """Rows carry logged case identity, executor and physical metrics, not text."""
    tasks = {r["index"]: r for r in manifest["samples"]}
    require(len(manifest["samples"]) == 90 and set(tasks) == set(range(90)), "frozen90 required")
    require(len(set(arms)) == len(arms) >= 2 and anchor in arms, "invalid arm set")
    buckets = {arm: {} for arm in arms}
    pair_keys = {}
    for r in rows:
        arm, i = r["arm"], r["index"]
        require(arm in buckets and type(i) is int and i in tasks and i not in buckets[arm],
                "unknown/duplicate arm or index")
        require(r["model"] == model and r["q"] == q and r["verified"] is True, "unverified/mixed grid")
        require(all(r[k] == tasks[i][k] for k in ("task_id", "dataset", "seed", "prompt_sha256")),
                "frozen case mismatch")
        key = tuple(r[k] for k in ("device", "input_sha256", "executor_sha256"))
        require(all(key) and pair_keys.setdefault(i, key) == key, "unpaired device/input/executor")
        if pair_keys:
            require(key[2] == next(iter(pair_keys.values()))[2], "mixed executors")
        for k in ("N", "F", "decoder_F", "encoder_F", "decoder_Q", "peak_q"):
            require(type(r[k]) is int and r[k] >= 0, f"invalid {k}")
        require(type(r["correct"]) is bool and 0 < r["peak_q"] <= q and
                0 < r["decoder_F"] <= r["F"] == r["decoder_F"] + r["encoder_F"] and
                max(r["peak_q"], r["decoder_F"]) <= r["decoder_Q"] <= r["peak_q"] * r["decoder_F"],
                "physical ledger mismatch")
        buckets[arm][i] = r
    require(all(set(bucket) == set(tasks) for bucket in buckets.values()), "incomplete: no ranking")

    def reduce(arm, indices):
        samples = [buckets[arm][i] for i in indices]
        num, den = sum(r["N"] for r in samples), sum(r["decoder_Q"] for r in samples)
        score = sum(r["correct"] for r in samples)
        tpf = sum(Fraction(r["N"], r["F"]) for r in samples) / len(samples)
        te = Fraction(num, den)
        return (score, tpf, te), dict(
            n=len(samples), correct=score, macro_TPF=float(tpf), pooled_TE=float(te),
            N=num, F=sum(r["F"] for r in samples), decoder_Q=den,
            rescues=[i for i in indices if buckets[arm][i]["correct"] and not buckets[anchor][i]["correct"]],
            losses=[i for i in indices if not buckets[arm][i]["correct"] and buckets[anchor][i]["correct"]])

    groups, exact = {}, {}
    for name, indices in (("all90", range(90)), ("original30", range(30)), ("new60", range(30, 90))):
        groups[name] = {}
        for arm in arms:
            key, groups[name][arm] = reduce(arm, indices)
            if name == "all90":
                exact[arm] = key + (arm == anchor, -arms.index(arm))
    order = sorted(arms, key=exact.get, reverse=True)
    return dict(model=model, q=q, anchor=anchor, order=order, winner=order[0],
                selection_is_in_sample=True, cohorts=groups)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("jsonl", type=Path)
    p.add_argument("--manifest", type=Path, default=Path(__file__).resolve().parents[1] /
                   "benchmarks/frozen90/manifest.json")
    p.add_argument("--model", required=True)
    p.add_argument("--q", type=int, required=True)
    p.add_argument("--arms", nargs="+", required=True)
    p.add_argument("--anchor", required=True)
    a = p.parse_args()
    with a.jsonl.open() as f:
        print(json.dumps(rank((json.loads(line) for line in f if line.strip()),
                              json.loads(a.manifest.read_text()), model=a.model, q=a.q,
                              arms=a.arms, anchor=a.anchor), indent=2))
