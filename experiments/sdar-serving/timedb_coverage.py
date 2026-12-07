"""Read-only coverage of a running or sealed SDAR SGLang TimeDB on its host."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import median


def records(path, sealed):
    with path.open("rb") as f:
        for line in f:
            if not sealed and not line.endswith(b"\n"):
                break
            yield json.loads(line)


def summary(profile):
    env = json.loads((profile / "environment.json").read_bytes())
    cfg = env["config"]
    if cfg["model"] != "sdar" or cfg.get("request_policy") != "llada-frozen-rows-p1of8-sdar-mask-only-v1":
        raise ValueError("unregistered SDAR runtime")
    terminal = profile / "terminal.json"
    sealed = terminal.is_file()
    if sealed:
        term = json.loads(terminal.read_bytes())
        if term["status"] != "complete" or term["config_hash"] != env["config_hash"]:
            raise ValueError("inconsistent terminal receipt")
    w, n = env["warmup"], env["repeats"]
    trials, breaks, keys = defaultdict(dict), defaultdict(set), {}
    for r in records(profile / "raw_iterations.jsonl", sealed):
        case = r["case_id"]
        if r["config_hash"] != env["config_hash"]:
            raise ValueError("mixed runtime hash")
        if r["status"] != "measured":
            breaks[r["target_n"]].add((case, r["status"]))
            continue
        i = r["repeat_id"]
        key = (r["target_n"], r["S_phys"], r["phase"], "tail" in r["group_kinds"])
        sig = (key, tuple(r["q_offers"]), tuple(r["actual_q"]), r["transition_sha256"])
        if (i in trials[case] or keys.setdefault(case, sig) != sig or key[1] != sum(r["actual_q"])
                or len(r["actual_q"]) != key[0] or key[3] != r["quoted_tail"]
                or r["actual_q"] != r["quoted_q"] or r["physical_f"] != 1
                or r["semantic_check"] != "pass" or r["warmup"] != (i < w) or not 0 <= i < w+n):
            raise ValueError(f"inconsistent trial: {case}/{i}")
        trials[case][i] = (r["T_fwd_ms"], r["T_iter_ms"])
    points = defaultdict(dict)
    partial = Counter()
    for case, repeats in trials.items():
        bs, q, phase, tail = keys[case][0]
        if len(repeats) != w+n or any(c == case for c, status in breaks[bs]):
            partial[bs] += 1
            continue
        k = (q, phase, tail)
        if k in points[bs]:
            raise ValueError(f"duplicate completed coordinate: {bs}/{k}")
        points[bs][k] = tuple(median(repeats[i][j] for i in range(w, w+n)) for j in (0, 1))
    return dict(model=cfg["model"], prompt_length=cfg["prompt_length"],
                status="sealed" if sealed else "running-or-interrupted", config_hash=env["config_hash"],
                snapshot=cfg["snapshot"], warmup=w, repeats=n,
                batches=[dict(batch=b, complete=len(points[b]), partial=partial[b],
                              with_successor=sum(k[2] for k in points[b]),
                              statuses=dict(Counter(s for _, s in breaks[b])),
                              points=[dict(actual_Q=q, phase=ph, tail=tail, forward_ms=t[0],
                                           iteration_ms=t[1]) for (q, ph, tail), t in sorted(points[b].items())])
                         for b in env["requested_batches"]])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("profile", type=Path)
    p.add_argument("--points", action="store_true", help="include per-coordinate median timings")
    args = p.parse_args()
    report = summary(args.profile)
    if not args.points:
        for b in report["batches"]:
            del b["points"]
    print(json.dumps(report))
