"""Trace all legal one-step budgets from cold entry through a single block."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import time

import torch

from bdlm_serving.evaluation.frozen90 import load_tasks
from experiments.t2t.serving_slots.response90 import llada_formal as lf
from experiments.t2t.serving_slots.response90 import llada_switch as ls


def require(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def llada_bill(record):
    require(not record.get("error") and record["F"] > 0, "LLaDA decision failed")
    return dict(q=record["offer"], Q=record["Q"], decoder_f=record["F"],
                encoder_f=0, dN=record["dN"], m2t=record["m2t"], t2t=record["t2t"])


def gemma_bill(q, work, delivered):
    require(work["decoder_f"] + work["encoder_f"] > 0, "Gemma decision had no forward")
    return dict(q=q, Q=work["decoder_q"], dN=delivered,
                **{k: work[k] for k in ("decoder_f", "encoder_f", "m2t", "t2t")})


def check_mother(arms, mother):
    branch = next(x for x in arms if x["q"] == mother["q"])
    require(branch == mother, f"B branch/mother bill mismatch: {branch} vs {mother}")


@torch.inference_mode()
def llada(handle, task, prompt):
    model, tok = handle["model"], handle["tok"]
    mask, eos = handle["mask_id"], handle["eos_id"]
    special = set(tok.all_special_ids) | {mask, eos}
    torch.manual_seed(task["seed"])
    req = lf.CombinedRequest(lf.MeasuredBackend(model, len(prompt) + lf.CAP), prompt, offer=lf.B,
                             cap=lf.CAP, law=lf.Law(*lf.P), mask_id=mask, eos_ids=[eos])
    first_full = ((len(prompt) + lf.B - 1) // lf.B) * lf.B
    while not req.done and req.head < first_full:
        lf.step_mother(req, lf.B, special)
        require(len(req.records) <= 64 and not req.failed, "cannot leave the partial prompt block")
    gate, states, reference_calls = None, [], 0
    require(not req.done and req.head == first_full, "no full generation block")
    while not req.done and req.head == first_full:
        st = lf.snapshot(req, gate)
        head = st["head"]
        menu = (*lf.BASE_ARMS, 2 * lf.B) if lf._q64_ok(req, gate) else lf.BASE_ARMS
        arms = [llada_bill(lf.scan_one(req, q, special)) for q in menu]
        may_signal = st["succ_openable"]
        before = lf.clone_request(req) if may_signal else None
        record = lf.step_mother(req, lf.B, special)
        mother = llada_bill(record)
        check_mother(arms, mother)
        states.append(dict(M=head["M"], U=head["U"], D=head["D"], arms=arms, mother=mother,
                           gate=2 * lf.B in menu))
        require(len(states) <= 128 and not req.failed, "block failed to close")
        gate = None
        if not req.done and req.head == first_full and lf.snapshot(req, None)["succ_openable"]:
            sample = req.backend.last_sample if record["sampled"] else {"sampled": [], "conf": []}
            observed = lf.observed_gate(sample, head["mask_rows"], first_full)
            def dense_reference():
                nonlocal reference_calls
                reference_calls += 1
                require(before is not None, "missing gate reference snapshot")
                with torch.random.fork_rng(devices=[model.device.index]):
                    return lf.shadow_gate(before, first_full)
            gate = lf.certify(observed, range(first_full, first_full + lf.B),
                              record["selected_rows"], dense_reference)
    return dict(width=lf.B, physical_block_offset=first_full // lf.B,
                end="request_end" if req.done else "head_advanced",
                skipped_prompt_block=(first_full != (len(prompt)//lf.B)*lf.B),
                gate_reference_forwards=reference_calls, states=states)


@torch.inference_mode()
def gemma(handle, task, data):
    from experiments.t2t.serving_slots.response90 import gemma_formal as gf
    from experiments.t2t.serving_slots.response90.gemma_response import observed_signal

    torch.manual_seed(task["seed"])
    special = handle.special_ids
    states, signal = [], None
    with gf.Meter(handle.model) as meter:
        req = gf.make_template(handle, task, data)
        require(meter.events == [("encoder", data["input_ids"].shape[1])], "prefill bill")
        ordinal = req.ordinal
        while req.status == "ready" and req.ordinal == ordinal:
            advance, _ = gf.uniform_gate(req, signal)
            state = gf.response_state(req, advance, special)
            record = gf.scan_serial(req, state, meter, special)
            arms = [gemma_bill(int(q), a["work"], a["dN"]) for q, a in record["arms"].items()]
            before_mask = ~req.sampler.accepted[0].bool()
            cursor_before = req.cursor
            mark, before = len(meter.events), len(req.tokens)
            event = req.step(gf.B)
            physical = gf.increment_bill(meter.events[mark:])
            work = gf.bill([event])
            require(all(physical[k] == work[k] for k in ("decoder_f", "decoder_q", "encoder_f", "encoder_q")),
                    "actual Gemma physical bill mismatch")
            signal = observed_signal(req, before_mask, event, ordinal)
            mother = gemma_bill(gf.B, work, gf.non_special(req.tokens[before:], special))
            check_mother(arms, mother)
            states.append(dict(**{k: state["head"][k] for k in ("M", "U", "D")},
                               cursor_before=cursor_before,
                               route=event["route"], arms=arms, mother=mother, gate=advance))
            require(len(states) <= 128, "block failed to close")
    return dict(width=gf.B, physical_block_offset=ordinal,
                end="request_end" if req.status == "done" else "head_advanced", states=states)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu", required=True, type=int, choices=(0, 4))
    p.add_argument("--paths", required=True, choices=("paired_block", "llada_block"))
    p.add_argument("--worker", required=True)
    p.add_argument("--task", type=int, action="append", required=True)
    for k in ("out", "ready", "go"):
        p.add_argument("--" + k, type=Path, required=True)
    a = p.parse_args()
    uuid = ls.UUID[a.gpu]
    props = torch.cuda.get_device_properties(0)
    require(a.worker == f"H{a.gpu}" and os.environ.get("CUDA_VISIBLE_DEVICES") == uuid
            and torch.cuda.device_count() == 1 and "H800" in props.name
            and str(props.uuid).lower().removeprefix("gpu-") == uuid.lower().removeprefix("gpu-"),
            "wrong physical device")
    samples = ls.BASE / "prefix90/samples.json"
    tasks = load_tasks(samples)
    is_llada = a.paths == "llada_block"
    if is_llada:
        handle = lf.load_handle(ls.CHECKPOINT)
    else:
        from experiments.t2t.serving_slots.response90 import gemma_formal as gf
        handle = gf.load(gf.CKPT)
    ls.publish(a.ready, dict(pid=os.getpid(), uuid=uuid))
    start = time.monotonic()
    while not a.go.exists():
        require(time.monotonic() - start < 400, "holder handoff timed out")
        time.sleep(.2)
    model = "llada21" if is_llada else "gemma"
    panels = []
    for index in a.task:
        task = tasks[index]
        if is_llada:
            reference = ls.BASE / "frozen90-native/llada21" / f"{index:02d}-native32.json"
            prompt = lf.canonical_prompt(handle["tok"], task, json.loads(reference.read_bytes())["prompt_ids"])
            result = llada(handle, task, prompt)
        else:
            data = handle.processor.apply_chat_template(
                [{"role": "user", "content": task["prompt"]}], tokenize=True, add_generation_prompt=True,
                return_dict=True, return_tensors="pt").to(handle.device)
            result = gemma(handle, task, data)
        width = result["width"]
        first = result["states"][0]
        require((first["M"], first["U"], first["D"], first["gate"]) == (width, width, 0, False),
                "first decision is not a cold full generation block")
        require(result["end"] in ("request_end", "head_advanced"), "missing closure")
        require(sum(x["mother"]["dN"] for x in result["states"]) > 0, "block delivered nothing")
        panels.append(dict(task=index, seed=task["seed"], **result))
        print(json.dumps(dict(task=index, model=model, steps=len(result["states"]))), flush=True)
    ls.publish(a.out / "manifest.json", dict(model=model, gpu=a.gpu, uuid=uuid, panels=panels,
               samples_sha256=sha256(samples.read_bytes()).hexdigest(),
               source_sha256=sha256(Path("source.sha256").read_bytes()).hexdigest()))


if __name__ == "__main__":
    main()
