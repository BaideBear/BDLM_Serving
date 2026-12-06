"""Assemble the online Gemma P256 timing input from sealed, on-cluster runs."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

ORIGINAL = {
    "timedb-spread-gemma-p256-h4-1796306930": "1f4d8a51fbc9b4a44011010c5edd6e1a230b81aa2502d9d6cc1b45148060674f",
    "timedb-per-batch200-gemma-p256-recovery-h4-1796308490": "38bdbd08826e5a7a4dfa5a2f34482ba09d2f6773e93af36267530db23ceb6e9b",
}
BS64 = "gm-bs64-timedb-spread-1206-h0"
NEW_SHA = "bdd485c0172c1ef54a69361251f8ea9d88c6cbffe2ad59ff8970a59ba44a5b24"
AUDIT_SHA = "6ba970bf55dbd24c0d1749f135b79d551f81791dc46ad453095270bd8b878afd"


def checked(path, digest):
    data = path.read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"source changed: {path}")
    return data


def case_summary(repeats):
    timed = [r for r in repeats if r["status"] == "measured" and not r["warmup"]]
    if len(timed) != 10 or sorted(r["repeat_id"] for r in timed) != list(range(3, 13)):
        return None
    coords = {(r["n_active"], r["S_phys"], r["phase"]) for r in timed}
    if len(coords) != 1 or not all(
        r["model_id"] == "gemma" and r["context"] == "prompt256"
        and r["split"] == "train" and r["semantic_check"] == "pass"
        and r["n_executed"] == r["n_active"] and r["S_phys"] == sum(r["actual_q"])
        and r["physical_f"] == 1 and r["T_iter_ms"] > 0 for r in timed
    ):
        raise ValueError("unstable or incompatible timing coordinate")
    n, q, phase = coords.pop()
    return dict(concurrency=n, total_q=q, phase=phase, context="prompt256",
                p50_ms=median(r["T_iter_ms"] for r in timed))


def groups(root, name, digest):
    cases = defaultdict(list)
    for line in checked(root / name / "profile/raw_iterations.jsonl", digest).splitlines():
        row = json.loads(line)
        cases[row["case_id"]].append(row)
    return cases


def assemble(root):
    audit = json.loads(checked(root / "gemma-timedb-tail-verified-coverage-1204.json", AUDIT_SHA))
    replaced = {}
    for source, count in audit["by_source"].items():
        run = source + "-run"
        labels = {r["case_id"]: (r["retests_source"], r["retests_case"]) for r in map(
            json.loads, (root / run / "profile/shape_manifest.jsonl").read_bytes().splitlines())}
        accepted = 0
        for case, repeats in groups(root, run, audit["audit"][source]["raw_sha256"]).items():
            item = case_summary(repeats)
            if item is None:
                continue
            key = labels[case]
            if key in replaced or key[0] not in ORIGINAL:
                raise ValueError(f"duplicate or foreign repair {key}")
            replaced[key] = item
            accepted += 1
        if accepted != count:
            raise ValueError(f"repair manifest disagrees with sealed coverage: {source}: {accepted}/{count}")
    if len(replaced) != audit["covered"] or audit["unresolved"]:
        raise ValueError("incomplete repairs")
    samples = list(replaced.values())
    blocked = set()
    for source, digest in {**ORIGINAL, BS64: NEW_SHA}.items():
        for case, repeats in groups(root, source, digest).items():
            if (source, case) in replaced:
                continue
            item = case_summary(repeats)
            if item:
                samples.append(item)
            elif any(r["status"] == "oom" for r in repeats):
                blocked.update((r["target_n"], r["quoted_S"]) for r in repeats if r["status"] == "oom")
    # If another shape at the same aggregate Q actually ran, retain that
    # measurement. A timing curve in total Q is not a universal OOM detector.
    measured = {(s["concurrency"], s["total_q"]) for s in samples}
    return dict(schema="gemma-fifo-time-input-v1", samples=samples,
                blocked=sorted(blocked - measured), case_counts=dict(sorted(
                    Counter(s["concurrency"] for s in samples).items())),
                replaced=len(replaced), audit_sha256=AUDIT_SHA, bs64_sha256=NEW_SHA)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    data = assemble(args.root)
    with args.out.open("x") as f:
        json.dump(data, f, separators=(",", ":"), allow_nan=False)
    print(json.dumps({k: v for k, v in data.items() if k not in ("samples", "blocked")}))
