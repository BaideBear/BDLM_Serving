"""Q8/Q16 same-device paid-EOS formal runner for A0-A3 (45 cases each).

One thin parameterized runner for both small tiers.  Each tier is split into
two balanced halves; every half has 45 tasks: 15 per dataset, 5 original and
10 new per dataset.  A0/A1 run the Q8 halves, A2/A3 the Q16 halves.

The settlement rule is unchanged: p=1/8, no block opening, .85/.50, same-side
EOS prefix, final KV settlement billed at the actual offer (8 or 16).  Cases
are never filtered by whether the EOS rule triggers; no-trigger pairs must
still complete and compare equal to the stock bill.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from hashlib import sha256
from pathlib import Path

from . import llada_paid_eos_probe as probe
from .llada_paid_eos_small_formal_compare import compare

TIERS = {"Q8": 8, "Q16": 16}
LANE_PLAN = {"A0": ("Q8", 0), "A1": ("Q8", 1), "A2": ("Q16", 0), "A3": ("Q16", 1)}
PROTOCOL = "llada-paid-eos-small-q8q16-v1"


def require(ok, why):
    if not ok:
        raise RuntimeError(why)


def sha256_file(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def half_indices(tasks, half):
    """Balanced 45: per dataset 5 original + 10 new; the two halves cover 90."""
    require(half in (0, 1), "half must be 0 or 1")
    rows = sorted(tasks, key=lambda r: r["index"])
    require([r["index"] for r in rows] == list(range(90)), "frozen90 order")
    out = []
    for dataset in sorted({r["dataset"] for r in rows}):
        subset = [r for r in rows if r["dataset"] == dataset]
        original = [r for r in subset if r["index"] < 30]
        new = [r for r in subset if r["index"] >= 30]
        require(len(original) == 10 and len(new) == 20, "dataset is not 10/20")
        out += [r["index"] for r in original[half * 5:(half + 1) * 5]]
        out += [r["index"] for r in new[half * 10:(half + 1) * 10]]
    return sorted(out)


def composition(tasks, indices):
    chosen = [r for r in tasks if r["index"] in set(indices)]
    per = {}
    for dataset in sorted({r["dataset"] for r in chosen}):
        rows = [r for r in chosen if r["dataset"] == dataset]
        per[dataset] = dict(cases=len(rows),
                            original=sum(r["index"] < 30 for r in rows),
                            new=sum(r["index"] >= 30 for r in rows))
    return per


def registration_for(root, lane, tier, half, tasks, samples_path):
    base = Path(root) / "experiments/t2t/serving_slots/ordered_p"
    need = ("llada_paid_eos_small_formal.py",
            "llada_paid_eos_small_formal_compare.py",
            "llada_paid_eos_probe.py", "llada_fixed_request.py",
            "llada_fixed_eos.py", "llada_eos_frontier.py",
            "llada_successor_writes.py")
    files = {}
    for name in need:
        path = base / name
        require(path.is_file(), "missing source: %s" % name)
        files["experiments/t2t/serving_slots/ordered_p/" + name] = sha256_file(path)
    require(files["experiments/t2t/serving_slots/ordered_p/llada_fixed_eos.py"]
            == probe.FIXED_EOS_SHA, "llada_fixed_eos.py SHA drift vs model-ready")
    require(files["experiments/t2t/serving_slots/ordered_p/llada_eos_frontier.py"]
            == probe.FRONTIER_SHA, "llada_eos_frontier.py SHA drift vs model-ready")
    manifest = Path(root) / "benchmarks/frozen90/manifest.json"
    require(manifest.is_file(), "missing frozen90 manifest")
    files["benchmarks/frozen90/manifest.json"] = sha256_file(manifest)
    samples_sha = sha256_file(samples_path)
    require(samples_sha == json.loads(manifest.read_text())["samples_sha256"],
            "samples file is not the registered frozen90 panel")
    offer = TIERS[tier]
    indices = half_indices(tasks, half)
    comp = composition(tasks, indices)
    require(sum(v["cases"] for v in comp.values()) == 45, "half is not 45")
    require(all(v["cases"] == 15 and v["original"] == 5 and v["new"] == 10
                for v in comp.values()), "half is not dataset/original balanced")
    other = half_indices(tasks, 1 - half)
    require(not (set(indices) & set(other)), "halves overlap")
    require(sorted(indices + other) == list(range(90)), "halves do not cover 90")
    return {
        "protocol": PROTOCOL, "lane": lane, "tier": tier, "offer": offer,
        "half": half, "indices": indices, "cases": len(indices),
        "composition": comp, "p": [1, 8], "thresholds": [.85, .50],
        "cap": probe.CAP, "block": probe.B, "mask": probe.MASK, "eos": probe.EOS,
        "arms": ["S:llada_fixed_request", "paid_eos:llada_fixed_eos"],
        "samples_sha256": samples_sha, "files": files,
        "source": probe.digest(files),
    }


def emit(kind, **data):
    print(json.dumps(dict(kind=kind, **data), separators=(",", ":"), allow_nan=False),
          flush=True)


def arm(report, tok, task):
    from bdlm_serving.evaluation.scoring import score
    ids = report["output_ids"]
    correct = (not report["failure"]
               and bool(score(tok.decode(ids, skip_special_tokens=True), task)["correct"]))
    special = set(tok.all_special_ids) | {probe.EOS, probe.MASK}
    return dict(N=sum(t not in special for t in ids), F=report["F"], Q=report["Q"],
                correct=bool(correct), failure=report["failure"],
                ids_sha256=probe.digest(ids), trace_sha256=probe.digest(report["trace"]))


def compact_row(handle, task, prompt, s, e, checks, lane, tier, half):
    return {
        "index": task["index"], "dataset": task["dataset"],
        "task_id": task["task_id"], "seed": task["seed"],
        "lane": lane, "tier": tier, "offer": TIERS[tier], "half": half,
        "origin": len(prompt), "input_sha256": probe.digest(prompt),
        "checks": checks, "S": arm(s, handle["tok"], task),
        "paid": arm(e, handle["tok"], task),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=("preflight", "run"))
    ap.add_argument("--lane", required=True, choices=tuple(LANE_PLAN))
    ap.add_argument("--tier", required=True, choices=tuple(TIERS))
    ap.add_argument("--half", type=int, required=True, choices=(0, 1))
    ap.add_argument("--samples", type=Path, required=True)
    ap.add_argument("--reference", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path)
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[4])
    args = ap.parse_args(argv)

    from bdlm_serving.evaluation import frozen90
    tasks_all = frozen90.load_tasks(args.samples)
    reg = registration_for(args.root, args.lane, args.tier, args.half,
                           tasks_all, args.samples)
    tasks, refs = probe._load_inputs(args.samples, args.reference, tuple(reg["indices"]))
    from . import llada_fixed_eos  # noqa: F401
    from .llada_fixed_request import open_request  # noqa: F401
    emit("registration", **reg)
    if args.command == "preflight":
        return 0

    require(args.checkpoint is not None, "--checkpoint is required for run")
    import torch
    from .. import shared_llada_worker as worker
    from ..shared_fixed_shard import DEVICES
    uuid = DEVICES["A800:%d" % int(args.lane[-1])]
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == uuid,
            "wrong physical GPU for %s" % args.lane)
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1,
            "exactly one visible GPU is required")
    handle = worker.load(args.checkpoint)
    actual = str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix("gpu-")
    require(actual == uuid[4:].lower(), "runtime GPU identity mismatch")
    require(handle["mask_id"] == probe.MASK and handle["eos_id"] == probe.EOS,
            "tokenizer identity drifted")
    prompts = {i: worker.canonical_prompt(handle["tok"], tasks[i], refs[i])[0]
               for i in reg["indices"]}
    emit("start", lane=args.lane, tier=args.tier, offer=reg["offer"], half=args.half,
         gpu=uuid, weights=handle["weights"], scorer=handle["scorer"])

    hashes, failures = [], []
    for i in reg["indices"]:
        try:
            s, e = probe._run_one(handle, tasks[i], prompts[i], reg["offer"],
                                  tasks[i]["seed"])
            checks = compare(s, e, len(prompts[i]), reg["offer"])
            row = compact_row(handle, tasks[i], prompts[i], s, e, checks,
                              args.lane, args.tier, args.half)
            hashes.append(probe.digest(row))
            emit("case", hash=hashes[-1], **row)
        except Exception as exc:
            import traceback
            failures.append(i)
            emit("case_error", lane=args.lane, index=i, error=repr(exc),
                 traceback=traceback.format_exc().splitlines()[-8:])
    passed = not failures and len(hashes) == len(reg["indices"])
    emit("complete", lane=args.lane, tier=args.tier, offer=reg["offer"],
         half=args.half, cases=hashes, failures=failures, passed=passed)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
