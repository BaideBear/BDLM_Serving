"""Paired on-policy suffix test, not a mother or a counterfactual one-step trace."""
import argparse
import hashlib
import os
import time
from pathlib import Path

import torch

from .gemma_formal import (B, CAP, CKPT, COUNTERS, GPUS, SAMPLES, Meter, bill,
                           canonical, increment_bill, load, load_tasks, make_template,
                           meter_bill, non_special, observed_signal, sha, terminal_record,
                           uniform_gate)

PHYSICAL = ("decoder_f", "encoder_f", "decoder_q", "encoder_q")


def write(path, record):
    tmp = path.with_suffix(".partial")
    tmp.write_text(canonical(record) + "\n")
    tmp.replace(path)


@torch.inference_mode()
def run_arm(handle, task, data, arm):
    torch.manual_seed(task["seed"])
    steps, signal = [], None
    with Meter(handle.model) as meter:
        req = make_template(handle, task, data)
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
            legal = mode in ("can_open", "resident")
            q = 2*B if legal and not (arm == "cap_m0" and missing == 0) else B
            mark, n = len(meter.events), len(req.tokens)
            origin = req.origin + (ordinal + 1) * B
            event = req.step(q)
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
                              dN=non_special(req.tokens[n:], handle.special_ids), **cost))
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


def main(args):
    tasks = load_tasks(SAMPLES)
    indices = list(range(len(tasks))) if args.task is None else args.task
    uuid = str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix("gpu-")
    if (uuid != GPUS[args.gpu].lower().removeprefix("gpu-") or args.paths != "paired_m0"
            or len(indices) != len(set(indices)) or any(i not in range(90) for i in indices)):
        raise ValueError("Invalid run identity")
    handle = load(CKPT)
    meta = dict(schema="gemma-m0-pair-v1", gpu=args.gpu, uuid=GPUS[args.gpu], cap=CAP,
                tasks=indices, samples_sha256=hashlib.sha256(SAMPLES.read_bytes()).hexdigest(),
                source_manifest_sha256=hashlib.sha256(Path("source.sha256").read_bytes()).hexdigest(),
                checkpoint=str(CKPT), pid=os.getpid())
    write(args.out/"manifest.json", dict(complete=False, **meta))
    args.ready.touch()
    while not args.go.exists():
        time.sleep(.2)
    for rank, i in enumerate(indices):
        task = tasks[i]
        data = handle.processor.apply_chat_template(
            [{"role": "user", "content": task["prompt"]}], tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors="pt").to(handle.device)
        order = ("joint", "cap_m0") if rank % 2 == 0 else ("cap_m0", "joint")
        arms = {arm: run_arm(handle, task, data, arm) for arm in order}
        a, b = (arms[name] for name in ("joint", "cap_m0"))
        if a["initial"] != b["initial"]:
            raise RuntimeError("Different starting canvas")
        common = 0
        for x, y in zip(a["steps"], b["steps"]):
            if (x["mode"], x["M"], x["ordinal"]) != (y["mode"], y["M"], y["ordinal"]):
                raise RuntimeError("Diverged before policy intervention")
            if x["q"] != y["q"]:
                if (x["q"], y["q"], x["M"]) != (2*B, B, 0):
                    raise RuntimeError("Unregistered first intervention")
                break
            if x != y:
                raise RuntimeError("Different observed work before intervention")
            common += 1
        else:
            if (len(a["steps"]) != len(b["steps"]) or
                    a["output_ids_sha256"] != b["output_ids_sha256"] or a["score"] != b["score"]):
                raise RuntimeError("No-intervention pair failed equality")
        identity = {k: task[k] for k in ("index", "seed", "dataset", "task_id")}
        write(args.out/f"pair-{i:02d}.json", dict(**identity, gpu=args.gpu, order=order, arms=arms,
              prompt_ids_sha256=sha(data["input_ids"][0].tolist()), common_steps=common))
        print(canonical(dict(event="pair_done", index=i, common_steps=common)), flush=True)
    write(args.out/"manifest.json", dict(complete=True, **meta))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--gpu", required=True, type=int, choices=tuple(GPUS))
    p.add_argument("--task", type=int, action="append")
    for key in ("out", "ready", "go"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--worker", required=True)
    p.add_argument("--paths", required=True)
    main(p.parse_args())
