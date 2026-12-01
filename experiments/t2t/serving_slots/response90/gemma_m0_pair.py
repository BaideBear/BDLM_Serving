"""Paired on-policy suffix test, not a mother or a counterfactual one-step trace."""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import torch

from .gemma_formal import (B, CAP, CKPT, COUNTERS, GPUS, SAMPLES, Meter, bill,
                           canonical, increment_bill, load, load_tasks, make_template,
                           meter_bill, non_special, observed_signal, sha, terminal_record,
                           uniform_gate)
from .gemma_close_control import CloseControl, common_close
from .gemma_switch_policy import ARMS as SWITCH_ARMS

PHYSICAL = ("decoder_f", "encoder_f", "decoder_q", "encoder_q")
PROFILES = {"paired_m0": ("joint", "cap_m0"), "paired_head": ("cap_m0", "head_only", "stock"),
            "paired_close": ("verify_close", "draft_close"), "paired_switch": SWITCH_ARMS}


def offer(arm, mode, missing):
    if arm not in {"joint", "cap_m0", "head_only"}:
        raise ValueError("Unknown Request policy")
    legal = mode in ("can_open", "resident")
    return 2*B if legal and (arm == "joint" or arm == "cap_m0" and missing > 0) else B


def write(path, record):
    tmp = path.with_suffix(".partial")
    tmp.write_text(canonical(record) + "\n")
    tmp.replace(path)


@torch.inference_mode()
def run_arm(handle, task, data, arm, *, trace_tail=False):
    torch.manual_seed(task["seed"])
    steps, signal = [], None
    with Meter(handle.model) as meter:
        req = make_template(handle, task, data)
        close_control = CloseControl(req, arm == "draft_close") if arm in PROFILES["paired_close"] else None
        if meter.events != [("encoder", data["input_ids"].shape[1])]:
            raise RuntimeError(f"Unexpected initial prefill: {meter.events}")
        initial = sha(req.sampler.ids[0].tolist())
        while req.status == "ready":
            if len(steps) >= 1024:
                raise RuntimeError("Stalled request, not a length cap")
            ordinal = req.ordinal
            mask = ~req.sampler.accepted[0].bool()
            missing = B - len(req.rows.accepted)
            if missing != int(mask.sum()):
                raise RuntimeError("Inconsistent mask count")
            can_open, evidence = uniform_gate(req, signal)
            mode = ("resident" if req.tail is not None and evidence["no_accepted_eos"]
                    else "parked" if req.tail is not None else "can_open" if can_open else "head")
            q = B if close_control else offer(arm, mode, missing)
            mark, n = len(meter.events), len(req.tokens)
            origin = req.origin + (ordinal + 1) * B
            event, close_info = close_control.step(req, q) if close_control else (req.step(q), {})
            signal = observed_signal(req, mask, event, ordinal)
            cost = bill([event])
            measured = increment_bill(meter.events[mark:])
            if any(cost[k] != measured[k] for k in PHYSICAL):
                raise RuntimeError(f"Physical work does not match event: {measured}, {cost}")
            steps.append(dict(ordinal=ordinal, M=missing, mode=mode, q=q,
                              route=event["route"], tail_q=sum(p >= origin for p in event["positions"]),
                              tail_sample=sum(len(p["sampled"]) for p in event["parts"]
                                              if p["ordinal"] == ordinal + 1),
                              encoded=event["encoded"], promoted=event.get("promoted"),
                              discarded=event.get("discarded"), epoch_refresh=event.get("epoch_refresh"),
                              dN=non_special(req.tokens[n:], handle.special_ids), **cost, **close_info))
            if trace_tail:
                steps[-1].update(opened=event["joint_admission"],
                                 tail_m2t=sum(len(p["admitted"]) for p in event["parts"]
                                              if p["ordinal"] == ordinal + 1))
        if req.status != "done":
            raise RuntimeError(f"Unexpected end: {req.status}")
        total = {k: sum(s[k] for s in steps) for k in COUNTERS}
        if any(total[k] != meter_bill(meter.events)[k] for k in PHYSICAL):
            raise RuntimeError("Whole-request meter mismatch")
        final = terminal_record(handle, task, arm, list(req.tokens), meter.events,
                                handle.special_ids, total)
        if ((final["reason"] == "cap" and len(req.tokens) != CAP) or
                sum(s["dN"] for s in steps) != final["final_non_special"]):
            raise RuntimeError("Incorrect final token accounting")
        return dict(initial=initial, steps=steps, **final)


@torch.inference_mode()
def run_stock(handle, task, data):
    torch.manual_seed(task["seed"])
    origin = data["input_ids"].shape[1]
    with Meter(handle.model) as meter:
        output = handle.model.generate(**data, max_new_tokens=CAP)
    ids = output.sequences[0, origin:].tolist()
    if not meter.events or meter.events[0] != ("encoder", origin):
        raise RuntimeError("Unexpected stock prefill")
    counts = meter_bill(meter.events)
    final = terminal_record(handle, task, "stock", ids, meter.events, handle.special_ids,
                            {k: counts[k] for k in PHYSICAL})
    if len(ids) > CAP or (final["reason"] == "cap" and len(ids) != CAP):
        raise RuntimeError("Unexpected stock termination")
    return final


def main(args):
    tasks = load_tasks(SAMPLES)
    indices = list(range(len(tasks))) if args.task is None else args.task
    uuid = str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix("gpu-")
    if (uuid != GPUS[args.gpu].lower().removeprefix("gpu-") or args.paths not in PROFILES
            or len(indices) != len(set(indices)) or any(i not in range(90) for i in indices)):
        raise ValueError("Invalid run identity")
    handle = load(CKPT)
    meta = dict(schema={"paired_m0": "gemma-m0-pair-v1", "paired_head": "gemma-head-triple-v1",
                        "paired_close": "gemma-close-pair-v1", "paired_switch": "gemma-switch-four-v1"}[args.paths],
                gpu=args.gpu, uuid=GPUS[args.gpu], cap=CAP,
                tasks=indices, samples_sha256=hashlib.sha256(SAMPLES.read_bytes()).hexdigest(),
                source_manifest_sha256=hashlib.sha256(Path("source.sha256").read_bytes()).hexdigest(),
                checkpoint=str(CKPT), pid=os.getpid())
    if args.paths == "paired_switch":
        from .gemma_switch import run as switch_run
        folds_file = Path("switch-folds.json")
        folds = json.loads(folds_file.read_bytes())
        if folds["schema"] != "gemma-close-loqo-v1" or set(folds["folds"]) != set(map(str, range(90))):
            raise ValueError("incorrect learning panel")
        meta["folds_sha256"] = hashlib.sha256(folds_file.read_bytes()).hexdigest()
    write(args.out/"manifest.json", dict(complete=False, **meta))
    args.ready.touch()
    while not args.go.exists():
        time.sleep(.2)
    for rank, i in enumerate(indices):
        task = tasks[i]
        data = handle.processor.apply_chat_template(
            [{"role": "user", "content": task["prompt"]}], tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors="pt").to(handle.device)
        names = PROFILES[args.paths]
        shift = rank % len(names)
        order = names[shift:] + names[:shift]
        arms = {arm: switch_run(handle, task, data, arm, folds["folds"][str(i)]) if args.paths == "paired_switch"
                else run_stock(handle, task, data) if arm == "stock"
                else run_arm(handle, task, data, arm, trace_tail=args.paths == "paired_head") for arm in order}
        a, b = (arms[name] for name in names[:2])
        if a["initial"] != b["initial"]:
            raise RuntimeError("Different starting canvas")
        if args.paths == "paired_switch":
            common = {}
            for k in names[1:]:
                y = arms[k]
                if a["initial"] != y["initial"]:
                    raise RuntimeError("different starting canvas")
                count = 0
                for left, right in zip(a["steps"], y["steps"]):
                    if left["q"] != right["q"]:
                        if any(left[f] != right[f] for f in ("ordinal","M","U","D","cursor","dirty_hex","quotes")):
                            raise RuntimeError("different prestate at first intervention")
                        break
                    if left != right:
                        raise RuntimeError("diverged before intervention")
                    count += 1
                else:
                    if a["output_ids"] != y["output_ids"] or len(a["steps"]) != len(y["steps"]):
                        raise RuntimeError("unexplained suffix")
                common[k] = count
        elif args.paths == "paired_close":
            common = common_close(a, b)
        else:
            common = common_budget(a, b, args.paths)
        identity = {k: task[k] for k in ("index", "seed", "dataset", "task_id")}
        write(args.out/f"pair-{i:02d}.json", dict(**identity, gpu=args.gpu, order=order, arms=arms,
              prompt_ids_sha256=sha(data["input_ids"][0].tolist()), common_steps=common))
        print(canonical(dict(event="pair_done", index=i, common_steps=common)), flush=True)
    write(args.out/"manifest.json", dict(complete=True, **meta))


def common_budget(a, b, profile):
    common = 0
    for x, y in zip(a["steps"], b["steps"]):
        if (x["mode"], x["M"], x["ordinal"]) != (y["mode"], y["M"], y["ordinal"]):
            raise RuntimeError("Diverged before policy intervention")
        if x["q"] != y["q"]:
            if ((x["q"], y["q"]) != (2*B, B) or x["mode"] not in ("can_open", "resident")
                    or ((x["M"] == 0) != (profile == "paired_m0"))):
                raise RuntimeError("Unregistered first intervention")
            break
        if x != y:
            raise RuntimeError("Different observed work before intervention")
        common += 1
    else:
        if (len(a["steps"]) != len(b["steps"]) or
                a["output_ids_sha256"] != b["output_ids_sha256"] or a["score"] != b["score"]):
            raise RuntimeError("No-intervention pair failed equality")
    return common


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--gpu", required=True, type=int, choices=tuple(GPUS))
    p.add_argument("--task", type=int, action="append")
    for key in ("out", "ready", "go"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--worker", required=True)
    p.add_argument("--paths", required=True)
    main(p.parse_args())
