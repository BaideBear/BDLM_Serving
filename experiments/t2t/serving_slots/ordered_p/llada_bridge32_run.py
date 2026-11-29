"""Foreground-only qualification and sealed case output for the strong W1 bridge.

Archive input is the original registration.json, summary.json, and
A1/grid/raw.stream + A3/grid/raw.stream. No GPU allocation, holder control,
alternate parents, or automatic retry. --preflight needs no torch.
"""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean

from .llada_bridge32 import (
    B, CAP, PARENT_FIELDS, REG_SHA, SAMPLES_SHA, SOURCE, SUMMARY_SHA, digest,
    pair_gate, parent_gate, require, sha, verified_source,
)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
PROTOCOL = "llada-b32-strong-stock-w1-tail-only-v1"


def read(path):
    return json.loads(path.read_bytes())


def load_archive(root):
    raw_registration = (root/"registration.json").read_bytes()
    raw_summary = (root/"summary.json").read_bytes()
    require(sha(raw_registration) == REG_SHA and sha(raw_summary) == SUMMARY_SHA,
            "Unsealed or different strong parent registration/summary")
    reg, summary = json.loads(raw_registration), json.loads(raw_summary)
    require(reg["id"] == SOURCE and summary["complete"] and summary["matched"] == 90
            and summary["endpoint"] == "stock Flow W1 only", "Wrong parent endpoint")
    cases = {}
    for lane in ("A1", "A3"):
        h = hashlib.sha256()
        worker = summary["workers"][lane]
        with (root/lane/"grid"/"raw.stream").open("rb") as stream:
            for line in stream:
                h.update(line)
                row = json.loads(line)
                if row["kind"] != "case" or row["threshold"] != .45:
                    continue
                i = row["index"]
                require(i not in cases and row["registration_sha256"] == REG_SHA
                        and row["uuid"] == worker["uuid"] and row["pid"] == worker["pid"]
                        and row["lane"] == lane and row["ids_sha"] == digest(row["raw"]["ids"])
                        and row["F"] == row["raw"]["F"] and row["Q"] == row["raw"]["Q"]
                        and row["Q"] == B*row["F"] and row["correct"] == row["score"]["correct"],
                        f"Invalid strong .45 parent receipt: {lane}/{i}")
                cases[i] = row
        require(h.hexdigest() == summary["streams"][lane], f"Parent raw stream drift: {lane}")
    require(sorted(cases) == list(range(90)) and sum(r["correct"] for r in cases.values()) == 79,
            "Incomplete/wrong 90-case .45 anchor")
    return cases


def account(report, arm):
    counts = {k: sum(c["kind"] == k for c in report["physical"])
              for k in ("ordinary", "tail", "boundary")}
    require(sum(counts.values()) == report["F"] and report["Q"] == B*report["F"]
            and all(len(c["rows"]) == B for c in report["physical"])
            and report["prefill_F"] == 1 and not report["encoder_F"] and not report["encoder_Q"],
            "Geometry or physical bill mismatch")
    for key, kind in (("ordinary", "ordinary"), ("tail_OPEN", "tail"),
                      ("boundary_OPEN", "boundary")):
        require((report[key+"_F"], report[key+"_Q"]) == (counts[kind], B*counts[kind]),
                f"Inconsistent {key} bill")
    require((arm == "L" or counts["tail"] == 0) and (arm == "D" or counts["boundary"] == 0)
            and not report["residual_Q"] and len(report["opens"]) == counts["tail"]+counts["boundary"],
            "State machine attribution drift")
    for op in report["opens"]:
        pos = op["physical_F"]-1
        require(0 < pos < report["F"] and report["physical"][pos]["kind"] == op["kind"]
                and report["physical"][pos]["rows"] == op["rows"]
                and op["rows"] == list(range(op["target"], op["target"]+B)),
                "OPEN did not execute a measured B-row forward")
        if op["kind"] == "tail":
            require(pos+1 < report["F"] and report["physical"][pos+1]["kind"] == "ordinary"
                    and report["physical"][pos+1]["rows"] == list(range(op["parent"], op["parent"]+B))
                    and report["physical"][pos-1]["rows"] == report["physical"][pos+1]["rows"]
                    and op["step"] == op["after_step"]+1 and not op["replacement"],
                    "OPEN was not between two unshrunk parent forwards")
        else:
            require(op["replacement"], "D must substitute an identical stock boundary call")
    return report


def gate_case(measure, archived, *, qualify=False):
    """Run stock and S before touching L/D. The caller provides a fresh-run thunk."""
    stock = account(measure("stock"), "stock")
    s = account(measure("S"), "S")
    parent_gate(stock, s, archived["raw"])
    l, d = account(measure("L"), "L"), account(measure("D"), "D")
    exposed = pair_gate(s, l, d)
    if qualify:
        require(exposed and l["promoted"] > 0 and d["boundary_OPEN_F"] > 0,
                "Qualification must expose and promote a real L OPEN and exercise D")
        changed = account(measure("L", perturb=True), "L")
        require(changed["perturb_count"] > 0, "No real masked-dirty-KV counterfactual")
        require({k: v for k, v in changed.items() if k != "perturb_count"} ==
                {k: v for k, v in l.items() if k != "perturb_count"},
                "Masked dirty K/V perturbation changed physical OPEN logits or trajectory")
        l["qualified_dirty_kv_perturbations"] = changed["perturb_count"]
    return dict(S=s, L=l, D=d), exposed


def summarize(cases):
    require(sorted(cases) == list(range(90)), "Formal point requires all 90 distinct S/L/D pairs")
    require(any(v["exposed"] for v in cases.values()), "No actual tail exposure in the panel")
    require(sum(v["arms"]["S"]["correct"] for v in cases.values()) == 79,
            "S disagrees with the strong archive")
    cohorts = {}
    for name, ids in (("original30", range(30)), ("new60", range(30, 90)), ("all90", range(90))):
        out = cohorts[name] = {"n": len(ids), "exposed": sum(cases[i]["exposed"] for i in ids)}
        for arm in ("S", "L", "D"):
            arm_rows = [cases[i]["arms"][arm] for i in ids]
            totals = {k: sum(r[k] for r in arm_rows) for k in (
                "correct", "N", "F", "Q", "tail_OPEN_F", "tail_OPEN_Q", "boundary_OPEN_F",
                "boundary_OPEN_Q", "promoted", "discarded", "discarded_tail_Q", "physical_padding_Q")}
            out[arm] = dict(**totals, macro_TPF=mean(r["N"]/r["F"] for r in arm_rows),
                            pooled_TE=totals["N"]/totals["Q"])
        out["rescued"] = [i for i in ids if not cases[i]["arms"]["S"]["correct"]
                          and cases[i]["arms"]["L"]["correct"]]
        out["lost"] = [i for i in ids if cases[i]["arms"]["S"]["correct"]
                       and not cases[i]["arms"]["L"]["correct"]]
    return cohorts


def merge_receipts(paths, anchored, source):
    """Merge terminal, disjoint GPU shards of the same registered experiment."""
    cases = {}
    shared = None
    qualifying_hw = set()
    for path in paths:
        qualification, stack, seal = None, None, None
        shard = {}
        with path.open("rb") as stream:
            for line in stream:
                row = json.loads(line)
                kind = row.pop("kind")
                require(seal is None, "Data after terminal shard seal")
                if kind == "qualification":
                    require(qualification is None and not shard, "Duplicate qualification")
                    stack, qcase = row["stack"], row["case"]
                    qualification = digest(dict(stack=stack, case=qcase))
                    require(qualification == row["sha256"] and qcase["exposed"]
                            and qcase["arms"]["L"]["promoted"] > 0 and
                            qcase["arms"]["L"]["qualified_dirty_kv_perturbations"] > 0 and
                            qcase["arms"]["D"]["boundary_OPEN_F"] > 0,
                            "Shard lacks an exposed qualification")
                    identity = {k: v for k, v in stack.items() if k != "gpu"}
                    require(identity["source"] == source and identity["protocol"] == PROTOCOL
                            and identity["parent_summary"] == SUMMARY_SHA
                            and identity["samples"] == SAMPLES_SHA and identity["cap"] == CAP
                            and (shared is None or identity == shared), "Shard stack drift")
                    shared = identity
                    qualifying_hw.add(stack["gpu"])
                elif kind == "case":
                    i = row["index"]
                    require(qualification and i in anchored and i not in cases and i not in shard
                            and row.pop("qualification_sha256") == qualification
                            and row.pop("case_sha256") == digest(row), "Duplicate or unsealed case")
                    a = anchored[i]
                    require(all(row[k] == a[k] for k in ("index", "dataset", "task_id", "seed", "prompt_sha"))
                            and (stack["checkpoint"], stack["scorer"]) == (a["checkpoint"], a["scorer"]),
                            "Case identity differs from strong archive")
                    s, l, d = (account(row["arms"][k], k) for k in ("S", "L", "D"))
                    require(all(s[k] == a["raw"][k] for k in PARENT_FIELDS)
                            and (s["correct"], s["N"]) == (a["correct"], a["N"])
                            and row["exposed"] is pair_gate(s, l, d), "Archived case parity failed")
                    shard[i] = row
                elif kind in ("partial", "complete"):
                    require(qualification and shard and row["stack"] == stack
                            and row["qualification_sha256"] == qualification
                            and row["cases"] == {str(i): digest(shard[i]) for i in sorted(shard)},
                            "Bad terminal shard seal")
                    seal = kind
                else:
                    raise ValueError(f"Unexpected receipt type: {kind}")
        require(seal is not None, f"Missing terminal seal: {path}")
        cases.update(shard)
    return dict(stack=shared, gpu=sorted(qualifying_hw), cohorts=summarize(cases),
                cases={i: digest(cases[i]) for i in sorted(cases)})


def emit(kind, **values):
    print(json.dumps(dict(kind=kind, **values), separators=(",", ":"), allow_nan=False), flush=True)


def source_identity():
    return digest({str(p.relative_to(ROOT)): sha(p.read_bytes()) for p in (
        HERE/"llada_bridge32.py", HERE/"llada_bridge32_cuda.py", HERE/"llada_bridge32_run.py",
        ROOT/"bdlm_serving/runtime/batch.py", ROOT/"bdlm_serving/runtime/serial.py",
        ROOT/"bdlm_serving/methods/flowblock/control.py")})


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--upstream", type=Path, required=True)
    p.add_argument("--samples", type=Path, required=True)
    p.add_argument("--preflight", action="store_true")
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--reference", type=Path)
    p.add_argument("--gpu-uuid")
    p.add_argument("--qualify-index", type=int)
    p.add_argument("--indices", type=int, nargs="+", default=[])
    p.add_argument("--merge", type=Path, nargs="+", help="Offline merge of terminal shard NDJSON files")
    args = p.parse_args(argv)
    verified_source(args.upstream)
    require(sha((ROOT/"bdlm_serving/methods/flowblock/control.py").read_bytes()) ==
            read(args.archive/"registration.json")["flow_control_sha256"], "Stock Flow wrapper drift")
    require(sha(args.samples.read_bytes()) == SAMPLES_SHA, "Frozen samples drift")
    anchored = load_archive(args.archive)
    source = source_identity()
    if args.preflight:
        emit("preflight", source=source, parent=SOURCE, cases=len(anchored), gpu=False)
        return
    if args.merge:
        emit("merged_complete", **merge_receipts(args.merge, anchored, source))
        return
    require(args.checkpoint and args.reference and args.gpu_uuid and args.qualify_index in anchored
            and len(set(args.indices)) == len(args.indices) and all(i in anchored for i in args.indices),
            "Explicit checkpoint/reference/UUID and qualification index are required")
    import os
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == args.gpu_uuid and args.gpu_uuid.startswith("GPU-"),
            "Caller must already own and pin a single GPU UUID")
    import torch
    import transformers
    from bdlm_serving.evaluation import scoring
    from bdlm_serving.evaluation.frozen90 import load_tasks
    from experiments.t2t.serving_slots import shared_llada_worker as worker
    from .llada_bridge32_cuda import measure

    require(torch.cuda.device_count() == 1, "Expected only the caller's GPU")
    actual = str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix("gpu-")
    require(actual == args.gpu_uuid.lower().removeprefix("gpu-"), "Wrong physical GPU")
    h = worker.load(args.checkpoint)
    tasks = load_tasks(args.samples)
    require(len(tasks) == 90 and all(i == t["index"] for i, t in enumerate(tasks)), "Wrong frozen indices")
    special = set(h["tok"].all_special_ids) | {h["mask_id"], h["eos_id"]}

    def run(i, qualify=False):
        t, a = tasks[i], anchored[i]
        require((h["fingerprint"], h["scorer"]) == (a["checkpoint"], a["scorer"])
                and all(t[k] == a[k] for k in ("index", "dataset", "task_id", "seed")),
                "Checkpoint, scorer, or task differs from the measured strong parent")
        ref = read(args.reference/f"{i:02}-native32.json")
        require(ref["generation_cap"] == CAP and ref["index"] == i, "Wrong prompt reference")
        ids, _ = worker.canonical_prompt(h["tok"], t, ref["prompt_ids"])
        require(digest(ids) == a["prompt_sha"], "Prompt IDs differ from the measured strong parent")
        reports, exposed = gate_case(
            lambda arm, **kw: measure(h["model"], ids, h["mask_id"], h["eos_id"], t["seed"], CAP,
                                      args.upstream, arm, **kw), a, qualify=qualify)
        for r in reports.values():
            r["N"] = sum(v not in special for v in r["ids"])
            r["correct"] = bool(scoring.score(h["tok"].decode(r["ids"], skip_special_tokens=True),
                                               t)["correct"])
        require((reports["S"]["N"], reports["S"]["correct"]) == (a["N"], a["correct"]),
                "Strong parent scoring drift")
        return dict(index=i, task_id=t["task_id"], dataset=t["dataset"], seed=t["seed"],
                    prompt_sha=a["prompt_sha"], exposed=exposed, arms=reports)

    qualified = run(args.qualify_index, qualify=True)
    stack = dict(protocol=PROTOCOL, source=source, parent_summary=SUMMARY_SHA, samples=SAMPLES_SHA,
                 checkpoint=h["fingerprint"], weights=h["weights"], scorer=h["scorer"],
                 gpu=args.gpu_uuid, torch=str(torch.__version__), transformers=transformers.__version__,
                 cuda=torch.version.cuda, cap=CAP)
    qualification = digest(dict(stack=stack, case=qualified))
    emit("qualification", stack=stack, sha256=qualification, case=qualified)
    cases = {}
    for i in args.indices:
        cases[i] = run(i)
        emit("case", qualification_sha256=qualification, case_sha256=digest(cases[i]), **cases[i])
    if len(cases) == 90:
        emit("complete", stack=stack, qualification_sha256=qualification, cohorts=summarize(cases),
             cases={i: digest(cases[i]) for i in sorted(cases)})
    elif cases:
        emit("partial", stack=stack, qualification_sha256=qualification, indices=sorted(cases),
             cases={i: digest(cases[i]) for i in sorted(cases)})


if __name__ == "__main__":
    main()
