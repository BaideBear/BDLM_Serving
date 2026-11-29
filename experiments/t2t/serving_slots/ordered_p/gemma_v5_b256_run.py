"""A3-only runner for the unified fixed-budget Q=B S-recursion point.

The request is the frozen small-tier Gemma S engine with p=1/4 and partial
close optimization off.  At Q=B the frozen planner takes its native-span
branch, so every denoising call projects the whole 256-row head; the S
protocol still owns its sampler, SC state, terminal EOS sweep, dirty-only
writeback and KV epoch.

No GPU, torch or model import happens at module import time.  ``preflight``
runs on a CPU-only host; ``qualify`` and ``run`` refuse to start unless the
caller owns exactly the A3 UUID.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys

from .gemma_v5_b256 import (
    B, Q, NUM, DEN, CLOSE, PROFILE, EOS, V5Error, need, digest,
    audit_case, audit_physical, audit_panel,
)

A3_UUID = "GPU-94c61e79-d80b-cae2-d85f-6bd2a2c99a1c"
# Fixed, pre-registered qualification panel.  These are ordinary frozen cases,
# not the old native same-device parent test.
QUALIFY = (7, 13, 25, 33, 55, 71)


def emit(kind, **fields):
    print(json.dumps(dict(kind=kind, **fields), separators=(",", ":"),
                     allow_nan=False), flush=True)


def file_sha(path):
    h = sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def apps(gpu):
    return subprocess.check_output(
        ["nvidia-smi", "-i", gpu, "--query-compute-apps=pid,gpu_uuid",
         "--format=csv,noheader,nounits"], text=True).strip()


def require_a3(torch):
    need(os.environ.get("CUDA_VISIBLE_DEVICES") == A3_UUID,
         "must run on the dedicated A3 UUID")
    need(torch.cuda.device_count() == 1, "expected one visible A3 GPU")
    uuid = str(torch.cuda.get_device_properties(0).uuid)
    need(uuid.lower().removeprefix("gpu-") == A3_UUID.lower().removeprefix("gpu-"),
         "visible GPU is not A3")
    current = apps(A3_UUID)
    need(current in ("", f"{os.getpid()}, {A3_UUID}"), "A3 is not free")


def compact_step(event):
    part, = event["parts"]
    return dict(
        tick=event["tick"], ordinal=event["ordinal"], offer=event["offer"],
        q=event["q"], route=event["route"], positions=list(event["positions"]),
        encoded=bool(event["encoded"]), encoder_F=event["encoder_F"],
        encoder_Q=event["encoder_Q"], decoder_F=event["decoder_F"],
        decoder_Q=event["decoder_Q"], opened=event.get("opened"),
        promoted=event.get("promoted"),
        parts=[dict(ordinal=part["ordinal"], phase=part["phase"],
                    rows=list(part["rows"]), sampled=list(part["sampled"]),
                    dirty_before=list(part["dirty_before"]),
                    dirty_after=list(part["dirty_after"]),
                    admitted=list(part["admitted"]), revoked=list(part["revoked"]),
                    input_changed=list(part["input_changed"]),
                    age_before=part["age_before"], age_after=part["age_after"])],
    )


def run_case(model, proc, data, task):
    """Run one frozen case through the small-tier S engine at Q=B."""
    import torch
    from bdlm_serving.evaluation import scoring
    from bdlm_serving.methods.t2t.budget_family import Law
    from bdlm_serving.methods.t2t.serving_profiles import open_strict_gemma
    from bdlm_serving.runtime.diffusiongemma import observe
    from experiments.t2t.serving_slots.gemma_strict_eval import encoder_tape
    from experiments.t2t.serving_slots.gemma_unified_audit import projectors
    from experiments.t2t.serving_slots.mask_pair_gemma import input_digest

    origin = int(data["input_ids"].shape[1])
    key = input_digest(data)
    torch.manual_seed(task["seed"])
    steps = []
    # The prefill encoder runs while the request is constructed, so the whole
    # construction-and-decode lifetime must stay inside the physical meter.
    with torch.inference_mode(), observe(model) as meter, \
            projectors(model) as (_, positions), encoder_tape(model) as enc:
        handle = open_strict_gemma(model, data, seed=task["seed"], initial_offer=Q,
                                   profile=PROFILE)
        request = handle._request
        need(request.full_head_at_b is True, "S profile did not bind the full-head branch")
        need(request.fixed_q == Q and Q in handle.offers
             and handle.offers[handle.offers.index(Q)] == Q, "unexpected offer schedule")
        # Lock the frozen share at the Q=B slot.  open_strict_gemma sets 1/8
        # there; the unified fixed-budget point under audit is p=1/4.
        handle._laws = tuple(Law(NUM, DEN) if c == Q else law
                             for c, law in zip(handle.offers, handle._laws))
        need((handle._laws[handle.offers.index(Q)].num,
              handle._laws[handle.offers.index(Q)].den) == (NUM, DEN), "share not locked")
        while handle.status == "ready":
            event = handle.step(Q)
            steps.append(compact_step(event))
        ids = handle.result()
    need(input_digest(data) == key, "frozen input mutated during the request")
    special = set(proc.tokenizer.all_special_ids) | set(EOS) | {
        model.generation_config.pad_token_id}
    n = sum(t not in special for t in ids)
    text = proc.tokenizer.decode(ids, skip_special_tokens=True)
    decoder_F = sum(e["decoder_F"] for e in steps)
    encoder_F = sum(e["encoder_F"] for e in steps)
    decoder_Q = sum(e["decoder_Q"] for e in steps)
    encoder_Q = sum(e["encoder_Q"] for e in steps)
    row = dict(
        index=task["index"], seed=task["seed"], dataset=task["dataset"],
        task_id=task["task_id"], input_sha=key, origin=origin,
        p=[NUM, DEN], q=Q, close=CLOSE,
        correct=bool(scoring.score(text, task)["correct"]), N=n,
        F=decoder_F + encoder_F, decoder_F=decoder_F, encoder_F=encoder_F,
        decoder_Q=decoder_Q, encoder_Q=encoder_Q,
        verify_D=sum(e["route"] in ("verify", "verify_paid") for e in steps),
        ids=list(ids), ids_sha=digest(list(ids)), steps=steps,
    )
    audit_case(row)
    audit_physical(meter, origin=origin, decoder_F=decoder_F,
                   encoder_F=encoder_F, decoder_Q=decoder_Q)
    need(meter[0] == ("encoder", origin), "prefill meter changed")
    need(len(enc) == encoder_F + 1, "encoder tape does not cover prefill plus epochs")
    need(positions and len(positions) == decoder_F, "position tape does not cover decoders")
    need(all(p == e["positions"] for p, e in zip(positions, steps)),
         "physical projection positions differ from the S receipt")
    return row


def load_context(checkpoint, samples, torch):
    from bdlm_serving.evaluation.frozen90 import load_tasks
    from transformers import AutoProcessor, DiffusionGemmaForBlockDiffusion

    tasks = load_tasks(samples)
    need(len(tasks) == 90, "frozen manifest is not 90 tasks")
    proc = AutoProcessor.from_pretrained(checkpoint, local_files_only=True)
    model = DiffusionGemmaForBlockDiffusion.from_pretrained(
        checkpoint, local_files_only=True, dtype=torch.bfloat16,
        attn_implementation="sdpa", experts_implementation="grouped_mm",
        device_map={"": "cuda:0"}).eval()
    need(model.config.canvas_length == B, "unexpected physical block")
    need(set(model.generation_config.eos_token_id) == set(EOS), "EOS set changed")
    return tasks, proc, model


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("preflight", "qualify", "run"))
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--samples", type=Path)
    a = p.parse_args(argv)

    if a.mode == "preflight":
        need(a.samples is not None and a.samples.is_file(), "missing samples")
        emit("preflight", samples=a.samples.name, samples_sha=file_sha(a.samples),
             q=Q, b=B, p=[NUM, DEN], close=CLOSE, profile=PROFILE,
             contract=Path(__file__).with_name("gemma_v5_b256.py").name)
        return 0

    need(a.checkpoint is not None and a.samples is not None, "missing inputs")
    import torch
    require_a3(torch)
    tasks, proc, model = load_context(a.checkpoint, a.samples, torch)
    need(apps(A3_UUID) == f"{os.getpid()}, {A3_UUID}", "A3 ownership changed after load")
    panel = QUALIFY if a.mode == "qualify" else tuple(range(90))
    emit("start", mode=a.mode, gpu=A3_UUID, pid=os.getpid(), q=Q, p=[NUM, DEN],
         close=CLOSE, profile=PROFILE, indices=list(panel),
         samples_sha=file_sha(a.samples), sources={
             Path(x).name: file_sha(x) for x in
             (Path(__file__), Path(__file__).with_name("gemma_v5_b256.py"))})
    rows = []
    for i in panel:
        task = tasks[i]
        data = proc.apply_chat_template(
            [dict(role="user", content=task["prompt"])], tokenize=True,
            add_generation_prompt=True, return_dict=True, return_tensors="pt"
        ).to(model.device)
        row = run_case(model, proc, data, task)
        rows.append(row)
        emit("case", **row)
    if a.mode == "run":
        panel_doc = audit_panel(rows)
        emit("complete", cases=90, cohorts=panel_doc["cohorts"])
    else:
        emit("complete", cases=len(rows), qualified=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
