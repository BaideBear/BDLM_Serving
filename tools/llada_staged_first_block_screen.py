"""Paired frozen-six readback for the staged first-block hard-cap factor."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

STAGE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(STAGE))

import numpy as np
import torch

from a1_meter import Audit, SAMPLES, digest, emit, file_sha, require
import gate_probe as gate
from bdlm_serving.evaluation.frozen90 import load_tasks
from bdlm_serving.evaluation.scoring import score
from experiments.t2t.serving_slots import shared_llada_worker as worker
from experiments.t2t.serving_slots.llada_frontier_accept import PROFILE
from experiments.t2t.serving_slots.llada_staged_first_block import open_staged_first_block
from bdlm_serving.methods.t2t.serving_profiles import open_strict_llada

CHECKPOINT = Path("/gs/models/LLaDA2.1-mini")
CASES = (7, 13, 25, 33, 55, 71)


def save(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("x") as f:
        json.dump(value, f, sort_keys=True, allow_nan=False)
        f.write("\n")
    tmp.rename(path)


def work(total):
    return dict(decoder_f=total.get("F", 0), decoder_q=total.get("Q", 0),
                encoder_f=0, encoder_q=0)


def tick(handle, q, probe, audit):
    mark = audit.mark()
    row = probe.step(handle, q)
    audit.check(mark, row["event"]["rows"], row["event"])
    observed = audit.observed(mark, q)["work"]
    expected = dict(decoder_f=1, decoder_q=len(row["event"]["rows"]),
                    encoder_f=0, encoder_q=0)
    require(observed == expected, "A1 hook and physical bill disagree")
    require(set(row["written"]) == set(row["event"]["written_absolute"]) <=
            set(row["event"]["sampled"]), "unmeasured or unsampled write")
    return row


def run_arm(handle, task, prompt, q, staged):
    model, tok = handle["model"], handle["tok"]
    mask, eos = handle["mask_id"], handle["eos_id"]
    special = set(tok.all_special_ids) | {mask, eos}
    torch.manual_seed(task["seed"])
    random.seed(task["seed"])
    np.random.seed(task["seed"])
    name = "staged" if staged else "strict"
    ids = error = handle_obj = close_error = None
    trace = []
    from contextlib import ExitStack
    with ExitStack() as stack:
        audit = Audit(model, stack)
        mark = audit.mark()
        try:
            ids_tensor = torch.tensor([prompt], device=model.device)
            if staged:
                handle_obj = open_staged_first_block(
                    model, ids_tensor, seed=task["seed"], mask_id=mask,
                    eos_ids=[eos], max_new_tokens=2048, q=q, profile=PROFILE)
            else:
                handle_obj = open_strict_llada(
                    model, ids_tensor, seed=task["seed"], mask_id=mask,
                    eos_ids=[eos], max_new_tokens=2048, profile=PROFILE)
            stack.callback(handle_obj.close)
            request = handle_obj._request
            request.audit_admission = True
            audit.check(mark, list(range(len(prompt))), request.prefill_record)
            probe = gate.Probe(model)
            while handle_obj.status == "ready":
                require(time.time() < DEADLINE, "deadline reached")
                trace.append(tick(handle_obj, q, probe, audit))
            require(handle_obj.status == "done" and not request.dirty,
                    "request did not retire clean")
            ids = list(handle_obj.result())
            require(ids and mask not in ids and eos not in ids[:-1] and
                    (ids[-1] == eos or len(ids) == 2048), "invalid terminal")
            quality = score(tok.decode(ids, skip_special_tokens=True), task)
        except Exception as exc:
            import traceback
            error = dict(type=type(exc).__name__, message=str(exc),
                         traceback=traceback.format_exc())
        finally:
            if handle_obj is not None and getattr(handle_obj, "status", "") == "ready":
                try:
                    handle_obj.close()
                except Exception as exc:
                    close_error = dict(type=type(exc).__name__, message=str(exc))
    hook_issue = None
    if not trace:
        hook_issue = "no physical decoder observations"
    row = dict(arm=name, q=q, index=task["index"], seed=task["seed"],
               task_id=task["task_id"], prompt_sha256=digest(prompt),
               N=None if ids is None else sum(t not in special for t in ids),
               F=len(trace), Q=sum(t["event"]["decoder_Q"] for t in trace),
               peak=max((t["event"]["decoder_Q"] for t in trace), default=0),
               over=sum(max(0, t["event"]["decoder_Q"] - q) for t in trace),
               correct=None if quality is None else bool(quality["correct"]),
               eos=None if ids is None else ids[-1] == eos,
               ids=None if ids is None else digest(ids), error=error,
               close_error=close_error, hook_issue=hook_issue)
    return row, trace, quality, ids


def confidence_check(row, evidence):
    proposals = dict(zip(row["event"]["sampled"], row["event"].get("proposals", ()),
                         strict=True))
    checked = {}
    for p in evidence["added_cold"]:
        require(p in proposals, "missing proposal for staged cold row")
        old, draft, confidence, low, high = proposals[p]
        require(old == MASK and isinstance(confidence, float) and 0 <= confidence <= 1
                and isinstance(high, bool), "bad native confidence metadata on staged row")
        checked[str(p)] = dict(old=old, draft=draft, confidence=confidence,
                               low_entropy=low, high_confidence=high)
    return checked


def read_trace(path):
    with Path(path).open() as f:
        return [json.loads(line) for line in f]


def compare(strict, staged, strict_raw, staged_raw, q):
    strict_trace, staged_trace = read_trace(strict_raw), read_trace(staged_raw)
    first = next((i for i, t in enumerate(staged_trace)
                  if t["event"].get("staged_first_block")), None)
    if first is None:
        require(strict_trace == staged_trace and strict["ids"] == staged["ids"] and
                strict["correct"] == staged["correct"],
                "unexposed pair has unexplained outcome divergence")
        return dict(index=strict["index"], exposed=False, first_tick=None,
                    opening_q=0, confidence={})
    require(first < len(strict_trace), "treatment admission after strict terminal")
    for i in range(first):
        require(strict_trace[i] == staged_trace[i],
                "strict and staged trajectories differ before intervention")
    srow, trow = strict_trace[first], staged_trace[first]
    se, te = srow["event"], trow["event"]
    evidence = te["staged_first_block"]
    require(evidence["q"] == q and se["decoder_F"] == te["decoder_F"] == 1 and
            len(se["rows"]) == len(te["rows"]) <= q and
            se["layer_physical_q"] == [len(se["rows"])] * 20 and
            te["layer_physical_q"] == [len(te["rows"])] * 20,
            "first staged forward changed F or hard-cap width")
    require(evidence["before_rows"] == se["rows"] and
            evidence["after_rows"] == te["rows"] and
            evidence["mandatory_debt"] == se["dirty_before"] and
            set(se["dirty_before"]) <= set(te["rows"]),
            "staged redirect did not preserve the strict plan and mandatory debt")
    require(len(evidence["added_cold"]) == len(evidence["removed_optional_warm"]) and
            evidence["added_cold"] and len(set(evidence["added_cold"])) == len(evidence["added_cold"]),
            "staged redirect did not replace optional warm seats one-for-one")
    require(evidence["added_cold"] == tuple(range(evidence["resident_end"],
              evidence["resident_end"] + len(evidence["added_cold"]))),
            "staged rows are not the earliest contiguous cold successor rows")
    strict_inputs = dict(zip(se["rows"], srow["ids"], strict=True))
    staged_inputs = dict(zip(te["rows"], trow["ids"], strict=True))
    require(all(staged_inputs[p] == v for p, v in strict_inputs.items()),
            "strict input tokens differ at first staged selection")
    require(all(staged_inputs[p] == MASK for p in evidence["added_cold"]),
            "staged rows are not cold MASK inputs")
    checked = confidence_check(trow, evidence)
    return dict(index=strict["index"], exposed=True, first_tick=te["tick"],
                strict_q=se["decoder_Q"], staged_q=te["decoder_Q"],
                opening_q=len(evidence["added_cold"]),
                continuity_seat=evidence["continuity_seat"],
                removed_optional_warm=list(evidence["removed_optional_warm"]),
                added_cold=list(evidence["added_cold"]), confidence=checked)


def main():
    global DEADLINE, MASK
    ap = argparse.ArgumentParser()
    ap.add_argument("--lane", required=True)
    ap.add_argument("--uuid", required=True)
    ap.add_argument("--q", type=int, choices=(4, 8, 16, 32, 64), required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--reference-root", type=Path, required=True)
    ap.add_argument("--cases", default=",".join(map(str, CASES)))
    ap.add_argument("--min-exposed", type=int, default=2)
    ap.add_argument("--deadline", type=int, required=True)
    args = ap.parse_args()
    indices = tuple(int(x) for x in args.cases.split(",") if x)
    require(indices and len(set(indices)) == len(indices) and
            all(0 <= x < 90 for x in indices), "invalid screen indices")
    DEADLINE = args.deadline
    require(os.environ["CUDA_VISIBLE_DEVICES"] == args.uuid and
            str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix("gpu-") ==
            args.uuid[4:], "wrong physical board")
    require(args.reference_root.is_dir() and
            all((args.reference_root/f"{ix:02}-native32.json").is_file() for ix in CASES),
            "frozen native reference evidence unavailable")
    args.out.mkdir(parents=False, exist_ok=False)
    registration = dict(schema="llada-staged-first-block-frozen-six-v1", lane=args.lane,
                        uuid=args.uuid, q=args.q, indices=list(indices),
                        parent_profile=PROFILE, arms=("strict", "staged"),
                        executor_sha256=file_sha(Path("experiments/t2t/serving_slots/llada_response_executor.py")),
                        factor_sha256=file_sha(Path("experiments/t2t/serving_slots/llada_staged_first_block.py")),
                        driver_sha256=file_sha(Path(__file__)),
                        samples_sha256=SAMPLES, checkpoint=CHECKPOINT.as_posix(),
                        reference_root=str(args.reference_root), pid=os.getpid(),
                        placement="physical selection only; treatment correctness never used")
    save(args.out/"registration.json", registration)
    emit("worker", **registration)
    handle = worker.load(CHECKPOINT)
    MASK = handle["mask_id"]
    tasks = load_tasks(Path("/gs/code/samples.json"))
    rows = []
    for ix in indices:
        require(time.time() < DEADLINE, "deadline reached")
        task = next(t for t in tasks if t["index"] == ix)
        ref = json.loads((args.reference_root/f"{ix:02}-native32.json").read_bytes())
        prompt, _ = worker.canonical_prompt(handle["tok"], task, ref["prompt_ids"])
        emit("case_start", index=ix, q=args.q, lane=args.lane)
        strict, strict_trace, strict_score, strict_ids = run_arm(
            handle, task, prompt, args.q, False)
        with (args.out/f"{ix:02}-strict.ndjson").open("x") as f:
            for item in strict_trace:
                f.write(json.dumps(item, separators=(",", ":")) + "\n")
        staged, staged_trace, staged_score, staged_ids = run_arm(
            handle, task, prompt, args.q, True)
        with (args.out/f"{ix:02}-staged.ndjson").open("x") as f:
            for item in staged_trace:
                f.write(json.dumps(item, separators=(",", ":")) + "\n")
        strict["raw"] = f"{ix:02}-strict.ndjson"
        strict["raw_sha256"] = file_sha(args.out/strict["raw"])
        staged["raw"] = f"{ix:02}-staged.ndjson"
        staged["raw_sha256"] = file_sha(args.out/staged["raw"])
        comparison = compare(strict, staged, args.out/strict["raw"],
                             args.out/staged["raw"], args.q)
        case = dict(schema=registration["schema"], index=ix, q=args.q,
                    task_id=task["task_id"], seed=task["seed"],
                    prompt_sha256=strict["prompt_sha256"], strict=strict,
                    staged=staged, comparison=comparison,
                    strict_score=strict_score, staged_score=staged_score,
                    strict_output_ids=strict_ids, staged_output_ids=staged_ids)
        path = args.out/f"case-{ix:02}.json"
        save(path, case)
        receipt = dict(index=ix, exposed=comparison["exposed"],
                      first_tick=comparison["first_tick"], opening_q=comparison["opening_q"],
                      strict_raw_sha256=strict["raw_sha256"],
                      staged_raw_sha256=staged["raw_sha256"],
                      strict_F=strict["F"], staged_F=staged["F"],
                      strict_Q=strict["Q"], staged_Q=staged["Q"],
                      strict_correct=strict["correct"],
                      staged_correct=staged["correct"])
        save(args.out/f"receipt-{ix:02}.json", receipt)
        rows.append(receipt)
        print("CASE " + json.dumps(receipt, sort_keys=True, separators=(",", ":"),
                                   allow_nan=False), flush=True)
    exposed = [x["index"] for x in rows if x["exposed"]]
    summary = dict(schema=registration["schema"], status="screen-complete",
                   q=args.q, cases=rows, exposed=exposed,
                   exposed_count=len(exposed), gpu=args.uuid, pid=os.getpid(),
                   registered=list(indices), min_exposed=args.min_exposed)
    require(len(exposed) >= args.min_exposed, "fewer than required divergent selections")
    save(args.out/"summary.json", summary)
    print("SUMMARY " + json.dumps(summary, sort_keys=True, separators=(",", ":"),
                                  allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
