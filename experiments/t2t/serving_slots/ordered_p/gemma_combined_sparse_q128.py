"""H0 fixed Q128 only; qualify the exact candidate, not the failed parent."""
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import mean
import sys

from gemma_combined_sparse import (
    ANCHORS, B, BILLS, CAP, EOS, GPU, PANEL, digest, emit, need, run_case, store,
)

Q = 128
PROTOCOL = "gemma-combined-sparse-q128-h0-standalone-v1"
BASE = Path("/data1/project_data/gx-erqw-20261123")
OLD = BASE / "results/gemma-combined-sparse-h0.0ERJQb17"
REQUEST = "experiments/t2t/serving_slots/ordered_p/gemma_combined_request.py"
BEHAVIOR_SHA = "79ca51f357460219e8d4e368cf8a75aa9299bc5479616b3cd2626e8a26712655"
PINS = {
    "source.sha256": "a322af01e7bd6e107f8e61a936a938c02951d725c6860e953ebbdf6e710b8b8b",
    "H0/events.ndjson": "4cbe4e71544d9f5d1cb1f2e6e5c979af21f52c412df60d4718275b0d8ead588d",
    "H0/worker.stderr": "b57e8b8c487810cef80775dac270ada3966d0b2498843a43e907088b27874414",
    "H0/registration.json": "ce8b9c5aacc21395518153b071c229d59eafa3df1351e4a6e567fd490a81ee00",
}


def first_blocked():
    for name, pin in PINS.items():
        need(sha256((OLD / name).read_bytes()).hexdigest() == pin, f"old evidence drift: {name}")
    log = [json.loads(line) for line in (OLD / "H0/events.ndjson").read_bytes().splitlines()]
    found = [r for r in log if r.get("q") == Q]
    arm = dict(q=Q, arm="fused", index=1)
    need(found == [dict(kind="arm", **arm), dict(kind="blocked", reason="AssertionError: ", **arm)]
         and (OLD / "H0/worker.exit").read_text().strip() == "1"
         and not list((OLD / "H0/Q128").glob("[0-9][0-9].json")), "wrong initial failure witness")
    need(b"assert req.law == Law(1,8)" in (OLD / "H0/worker.stderr").read_bytes(),
         "missing original assertion")
    return dict(**arm, first_blocked_level="legacy_parent_initialization",
                asserted_p=[1, 8], parent_constructor_p=[1, 4],
                candidate_called=False, decoder_fork_observed=False, comparison="not_measured",
                old_stage=str(OLD), pins=PINS)


def receipt(task, integrity, frames, eos, bill, ids):
    need(bill["decoder_F"] == len(frames) and
         bill["decoder_Q"] == sum(len(f["rows"]) for f in frames) and
         all(0 < len(f["rows"]) <= Q for f in frames) and
         bill["F"] == bill["decoder_F"] + bill["encoder_F"] and bill["encoder_Q"] == B*bill["encoder_F"],
         "independent decoder / encoder bill mismatch")
    need(frames and not frames[-1]["debt_after"] and
         (eos is not None or len(ids) == CAP), "incomplete stop")
    for f in frames:
        if f["verify"] is not None:
            need(not f["sampled"] and not f["rng_sc"] and not f["debt_after"],
                 "sample or unpaid debt in verification")
    if eos is not None:
        last = frames[-1]
        need(ids[-1] in EOS and eos["eos_id"] == ids[-1] and eos["output_length"] == len(ids)
             and eos["tick"] == len(frames)-1 and last["eos"] == eos["eos_local_end"]
             and eos["sealed_prefix"] == last["verify"] and last["encoded"] is None
             and len(ids) == B*eos["head"] + eos["eos_local_end"],
             "EOS differs from physically verified full output")
    return dict(q=Q, index=task["index"], task_id=task["task_id"], seed=task["seed"],
                input_sha256=integrity, eos=eos, output_length=len(ids), output_sha256=digest(ids),
                physical_trace_sha256=digest(frames), max_decoder_width=max(len(f["rows"]) for f in frames),
                **bill)


def summary(rows):
    return dict(cases=len(rows), eos=sum(r["eos"] is not None for r in rows),
                cap=sum(r["eos"] is None for r in rows), TPF=mean(r["N"]/r["F"] for r in rows),
                TE=sum(r["N"] for r in rows)/sum(r["decoder_Q"] for r in rows),
                **{k: sum(r[k] for r in rows) for k in BILLS})


def main(mode, root):
    import torch
    from transformers import DiffusionGemmaForBlockDiffusion
    from bdlm_serving.evaluation import frozen90
    from experiments.t2t.serving_slots.mask_pair_gemma import input_digest
    from experiments.t2t.serving_slots.ordered_p import gemma_combined_request
    import gemma_q32_closing_run as base

    audit, proc, _, data, reg = base.preflight("H0")
    witness = first_blocked()
    tasks = frozen90.load_tasks(base.SAMPLES)
    identities = [dict(frozen90.register(t), input_sha256=input_digest(data[i])) for i, t in enumerate(tasks)]
    old_cases = json.loads((OLD / "H0/registration.json").read_bytes())["cases"]
    need(identities == old_cases, "original registered inputs changed")
    actual = base.fsha(gemma_combined_request.__file__)
    need(actual == BEHAVIOR_SHA == base.fsha(OLD / "source" / REQUEST), "candidate byte drift")
    contract = dict(protocol=PROTOCOL, gpu=GPU, q=Q, p=[1, 4], cap=CAP, fixed=True, opens=False,
                    scope="standalone formal candidate measurement; no parent parity claim",
                    combined_sha256=actual, sources=os.environ["GEMMA_CLOSING_SOURCE"], witness=witness,
                    samples=reg["samples"], checkpoint=reg["checkpoint"], scorer=reg["scorer"],
                    anchors=list(ANCHORS), cases=identities)
    if mode == "preflight":
        need(torch.cuda.device_count() == 0, "preflight saw CUDA")
        print(json.dumps(contract, sort_keys=True))
        return
    need(mode == "run" and json.loads((root / "registration.json").read_bytes()) == contract
         and os.environ.get("CUDA_VISIBLE_DEVICES") == GPU and torch.cuda.device_count() == 1
         and str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix("gpu-") == GPU[4:]
         and not audit.apps(GPU), "wrong H0 handoff")
    torch.zeros(1, device="cuda:0")
    base.check_devices(GPU)
    store(root / "first-blocked.json", witness)
    emit("start", q=Q, pid=os.getpid(), gpu=GPU, sources=contract["sources"])
    model = DiffusionGemmaForBlockDiffusion.from_pretrained(base.WEIGHTS, local_files_only=True,
        dtype=torch.bfloat16, attn_implementation="sdpa", experts_implementation="grouped_mm",
        device_map={"": "cuda:0"}).eval()
    need(model.config.canvas_length == B and set(model.generation_config.eos_token_id) == EOS
         and all(p.dtype == torch.bfloat16 and p.device == torch.device("cuda:0") for p in model.parameters()),
         "model dtype, CUDA or EOS geometry drift")
    out = root / "Q128"
    out.mkdir()
    rows = []
    for i in PANEL:
        base.check_devices(GPU)
        emit("case", q=Q, index=i)
        try:
            row = receipt(tasks[i], identities[i]["input_sha256"], *run_case(
                model, proc, data[i].to("cuda:0"), tasks[i], Q, audit, True))
        except Exception as exc:
            failure = dict(q=Q, index=i, cause=f"{type(exc).__name__}: {exc}")
            store(out / "failure.json", failure)
            emit("blocked", **failure)
            raise
        store(out / f"{i:02d}.json", row)
        rows.append(row)
        emit("measured", q=Q, index=i, eos=row["eos"], F=row["F"], decoder_Q=row["decoder_Q"])
        if len(rows) == len(ANCHORS):
            evidence = [dict(index=r["index"], **r["eos"]) for r in rows if r["eos"] is not None]
            need(evidence, "no measured EOS among registered anchors")
            gate = dict(protocol=PROTOCOL, q=Q, gpu=GPU, cases=list(ANCHORS), physical_eos=evidence,
                        sources=contract["sources"], equality_to_parent="not tested")
            store(out / "qualification.json", gate)
            emit("qualified", **gate)
    need(sorted(r["index"] for r in rows) == list(range(90)), "frozen90 incomplete")
    rows.sort(key=lambda r: r["index"])
    final = dict(protocol=PROTOCOL, q=Q, gpu=GPU, sources=contract["sources"], equality_to_parent="not tested",
                 registration_sha256=base.fsha(root/"registration.json"),
                 cohorts=dict(all90=summary(rows), original30=summary(rows[:30]), new60=summary(rows[30:])),
                 cases_sha256={str(r["index"]): base.fsha(out/f'{r["index"]:02d}.json') for r in rows},
                 pairs=0, measured_cases=90)
    store(out / "complete.json", final)
    emit("complete", q=Q, cohorts=final["cohorts"])


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]))
