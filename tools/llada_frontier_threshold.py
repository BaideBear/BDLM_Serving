"""Paired fixed-offer frontier screen: change only the MASK admission threshold."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import statistics
import struct
import sys

SIX = (7, 13, 25, 33, 55, 71)
ARMS = {"control": .9, "treatment": .8}


def panel(cfg):
    if cfg.get("wave", "six") == "six":
        ids = SIX
    elif cfg["wave"] == "midpoint84":
        shards = {"A800:0": 0, "A800:1": 1, "A800:3": 2}
        require(cfg["offer"] == 16 and cfg["arms"] == {"control": .9, "treatment": .85},
                "wrong midpoint confirmation")
        ids = tuple(i for i in range(90) if i not in SIX)[shards[cfg["board"]]::3]
    elif cfg["wave"] == "q8-midpoint84":
        require(cfg["offer"] == 8 and cfg["arms"] == {"control": .9,"treatment": .85},
                "wrong Q8 midpoint confirmation")
        offset = {"A800:1": 0, "A800:3": 1}[cfg["board"]]
        ids = tuple(i for i in range(90) if i not in SIX)[offset::2]
    else:
        require(cfg["wave"] == "confirm84" and cfg["offer"] == 4, "unknown confirmation")
        shards = {"A800:1": 0, "A800:3": 1}
        ids = tuple(i for i in range(90) if i not in SIX)[shards[cfg["board"]]::2]
    require(list(ids) == cfg["indices"], "wrong registered panel")
    return ids


def f32(x):
    return struct.unpack("=f", struct.pack("=f", x))[0]


def require(ok, why):
    if not ok:
        raise ValueError(why)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def votes(e, arm, mask):
    sampled = e["sampled"]
    props = dict(zip(sampled, e.get("proposals", []), strict=True))
    groups = {}
    edits, revokes = {}, {}
    for pos, (old, draft, confidence, low, high) in props.items():
        require(low == (confidence > f32(.5)) and high == (confidence > f32(.9)), "proposal cutoff mismatch")
        if old == mask:
            groups.setdefault(pos // 32, []).append(pos)
        elif low and old != draft:
            (revokes if draft == mask else edits)[pos] = draft
    admits = {}
    fallback = []
    for group in groups.values():
        natural = [p for p in group if props[p][2] > f32(ARMS[arm])]
        if not natural:
            natural = [max(group, key=lambda p: props[p][2])]
            fallback += natural
        admits.update({p: props[p][1] for p in natural if props[p][1] != mask})
    for key, calculated in (("admitted", admits), ("edited", edits), ("revoked", revokes)):
        require(sorted(calculated) == sorted(e[key]), f"{key} differs from replay")
    writes = admits | edits | revokes
    require(sorted(writes) == sorted(e["written_absolute"]), "unaccounted write")
    return dict(admitted=admits, edited=edits, revoked=revokes, writes=writes, fallback=fallback)


def audit_pair(raw, mask, offer):
    a, b = (raw[k] for k in ARMS)
    for key in ("index", "dataset", "task_id", "seed", "input_sha256", "prefill_Q", "law"):
        require(a[key] == b[key], f"paired run differs in {key}")
    actual = {}
    for arm, r in raw.items():
        debt = set()
        steps = r["trace"]
        require(r["q"] == offer and r["encoder_Q"] == 0 and r["projection_modules"] == 20
                and r["F"] == len(steps) > 0 and sum(e["q"] for e in steps) == r["Q"] == r["decoder_Q"]
                and r["max_decoder_Q"] == max(e["q"] for e in steps), "invalid physical totals")
        edits = []
        for tick, e in enumerate(steps):
            rows = set(e["rows"])
            require(e["tick"] == tick and 0 < e["q"] == len(rows) == len(e["rows"]) <= offer
                    and e["offer"] == offer and e["physical_q"] == e["actual_q"] == e["q"]
                    and e["absolute_positions"] == e["rows"] and e["F"] == 1
                    and e["layer_physical_q"] == [e["q"]] * 20, "invalid physical step")
            require(e["dirty_before"] == sorted(debt)
                    and rows & debt == set(sorted(debt)[:offer])
                    and not e["prefix"] and not e["tail_opened"] and e["tail_q"] == 0,
                    "debt, prefix or successor contract differs")
            decision = votes(e, arm, mask)
            debt = (debt - rows) | set(decision["writes"])
            require(e["dirty_after"] == sorted(debt), "write ledger differs")
            edits.append(decision)
        actual[arm] = edits
    first = None
    after_write = {"admitted", "written_absolute", "dirty_after", "retired_blocks"}
    for i, (x, y) in enumerate(zip(a["trace"], b["trace"])):
        u, v = (actual[k][i] for k in ARMS)
        if u["writes"] == v["writes"]:
            require(x == y, "trajectory changed before any write change")
            continue
        require({k: val for k, val in x.items() if k not in after_write} ==
                {k: val for k, val in y.items() if k not in after_write},
                "first changed write has different rows, context, proposals or editing")
        require(u["edited"] == v["edited"] and u["revoked"] == v["revoked"],
                "first fork changed editing")
        props = dict(zip(x["sampled"], x["proposals"], strict=True))
        added = sorted(v["admitted"].keys() - u["admitted"].keys())
        removed = sorted(u["admitted"].keys() - v["admitted"].keys())
        require(all(f32(ARMS["treatment"]) < props[p][2] <= f32(ARMS["control"]) for p in added)
                and all(p in u["fallback"] for p in removed),
                "first fork is not explained by the threshold and unchanged fallback")
        first = dict(tick=i, Q=x["q"], added=[[p, props[p][1], props[p][2]] for p in added],
                     removed=[[p, props[p][1], props[p][2]] for p in removed],
                     physical={k: r["trace"][i] for k, r in raw.items()},
                     next_payment={k: ({t: r["trace"][i+1][t] for t in ("rows", "dirty_before", "q")}
                                       if i+1 < r["F"] else None) for k, r in raw.items()})
        break
    if first is None:
        require(a == b, "unexposed arms were not identical")
    return first


def run(args):
    from contextlib import redirect_stdout
    from unittest.mock import patch
    import importlib.util
    import os

    cwd = Path(__file__).resolve().parent
    sys.path.insert(0, str(cwd))
    from bdlm_serving.evaluation.frozen90 import load_tasks
    from bdlm_serving.methods.t2t import unified_rows
    from experiments.t2t.serving_slots import shared_llada_worker as w
    from experiments.t2t.serving_slots.shared_fixed_shard import check_board

    cfg = json.loads((cwd/"registration.json").read_bytes())
    require(sha(args.samples) == cfg["samples_sha256"], "wrong samples")
    frontier = cwd / "frontier_window.py"
    require(sha(frontier) == cfg["frontier_sha256"], "wrong frontier")
    spec = importlib.util.spec_from_file_location("bdlm_serving.methods.t2t.frontier_window", frontier)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    require(m._stock_plan is unified_rows.plan_rows, "frontier bound a foreign planner")
    tasks = load_tasks(args.samples)
    ids = panel(cfg)
    refs = {i: sha(w.reference_root()/f"{i:02}-native32.json") for i in ids}
    require(cfg["arms"] == ARMS and cfg["offer"] in (4, 8, 16, 32)
            and cfg["offer"] == cfg["frontier_width"], "wrong threshold or width")
    check_board(cfg["board"])
    with redirect_stdout(sys.stderr):
        handle = w.load(args.checkpoint)
    evaluate = w.evaluate_fixed
    sample = handle["model"]._sample_with_temperature_topk_topp

    def observed_sample(*args, **kw):
        import torch
        draft, conf = sample(*args, **kw)
        require(conf.dtype == torch.float32, "FP32 cutoff replay requires FP32 confidences")
        return draft, conf

    params = unified_rows.Params(0, 0)
    pid, gpu = os.getpid(), os.environ["CUDA_VISIBLE_DEVICES"]
    mask = handle["mask_id"]
    for j, i in enumerate(ids):
        raw = {}
        for arm in tuple(ARMS)[::1 if j % 2 == 0 else -1]:
            def tap(*a, **kw):
                require("admission" not in kw and kw.get("audit_admission") is True,
                        "changed shared evaluate path")
                r = evaluate(*a, **kw, admission=ARMS[arm])
                raw[arm] = r
                return r
            with redirect_stdout(sys.stderr), patch.object(unified_rows, "plan_rows", m.plan_rows), \
                    patch.object(w, "evaluate_fixed", tap), \
                    patch.object(handle["model"], "_sample_with_temperature_topk_topp", observed_sample):
                w.evaluate(handle, tasks[i], cfg["offer"], params)
        first = audit_pair(raw, mask, cfg["offer"])
        print(json.dumps(dict(index=i, pid=pid, gpu=gpu, mask_id=mask, reference_sha256=refs[i],
                              first=first, raw=raw), allow_nan=False, separators=(",", ":")), flush=True)


def audit(out):
    require((out/"pipeline.status").read_text().split() == ["0", "0", "0"], "pipeline failed")
    cfg = json.loads((out/"registration.json").read_bytes())
    require(cfg["arms"] == ARMS, "audit thresholds differ from registration")
    raw = (out/"progress.ndjson").read_bytes()
    pairs = [json.loads(line) for line in raw.splitlines()]
    require(tuple(p["index"] for p in pairs) == panel(cfg) and len({p["pid"] for p in pairs}) == 1
            and all(p["gpu"] == cfg["gpu"] for p in pairs), "wrong frozen pairs or process identity")
    by_arm = {k: [] for k in ARMS}
    fields = ("index", "arm", "N", "F", "Q", "correct", "failure", "peak_Q", "score",
              "first_write_tick", "first_extra_admissions")
    with (out/"verified-cases.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for p in pairs:
            first = audit_pair(p["raw"], p["mask_id"], cfg["offer"])
            require(first == p["first"], "worker fork receipt differs from replay")
            for arm in ARMS:
                r = p["raw"][arm]
                require(r["index"] == p["index"], "case identity drift")
                by_arm[arm].append(r)
                writer.writerow(dict(r, arm=arm, score=json.dumps(r["score"]),
                                     peak_Q=r["max_decoder_Q"],
                                     first_write_tick=first["tick"] if first else None,
                                     first_extra_admissions=len(first["added"]) if first else 0))
    summary = dict(pid=pairs[0]["pid"], pairs=len(pairs), raw_sha256=hashlib.sha256(raw).hexdigest(),
                   first={p["index"]: (None if p["first"] is None else
                          [p["first"]["tick"], len(p["first"]["added"]), len(p["first"]["removed"])])
                          for p in pairs}, arms={})
    for arm, rr in by_arm.items():
        totals = {k: sum(r[k] for r in rr) for k in ("correct", "N", "F", "Q")}
        summary["arms"][arm] = dict(**totals, mean_TPF=statistics.mean(r["N"]/r["F"] for r in rr),
                                   pooled_TE=totals["N"]/totals["Q"], layer_checks=20*totals["F"],
                                   peak_Q=max(r["max_decoder_Q"] for r in rr))
    (out/"verified-summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--audit", type=Path)
    parser.add_argument("--candidate-admission", type=float, choices=(.8,.85), default=.8)
    args = parser.parse_args()
    ARMS["treatment"] = args.candidate_admission
    audit(args.audit) if args.audit else run(args)
