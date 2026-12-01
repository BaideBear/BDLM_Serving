"""A800 worker. JSONL goes to the remote archive via the guarded shell driver."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import socket

from . import llada_combined_qualify as v

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
HIST = {4: "11bce4fedcc90c0ad6811b15a6e540f6bd11cba4c4421ca5624a3949571dd9c9",
        8: "ca2c96e1b830f514c8c28c0b97ed5ece637ab6ddaa2bbd0af84941db562f8511",
        16: "46fef7d07487cbb9b719b04e957b48ae1b60af42a7e6dfcd23bcaf8b52b58752"}


def emit(kind, **data):
    print(json.dumps(dict(kind=kind, **data), separators=(",", ":"), allow_nan=False), flush=True)


def historical(q):
    raw = (HERE/"paired_results"/f"llada-paid-eos-q{q}.json").read_bytes()
    v.need(sha256(raw).hexdigest() == HIST[q], "historical seal drift")
    return json.loads(raw)


def one(handle, task, prompt, q, arm):
    import torch
    from .llada_combined_request import open_combined_request
    from .llada_fixed_request import open_request, OrderedBackend
    from .llada_fixed_eos import open_eos_request
    from .llada_joint_factor import FactorRequest
    from .llada_open32 import Law, NONCONVERGENT

    model = handle["model"]
    args = (model, prompt, q, v.CAP, v.MASK, [v.EOS])
    with torch.inference_mode(), torch.random.fork_rng(devices=[model.device.index]):
        torch.manual_seed(task["seed"])
        if arm == "wb":
            req = FactorRequest(OrderedBackend(model, len(prompt)+v.CAP), prompt, cap=v.CAP,
                                offer=q, law=Law(1, 8), mask_id=v.MASK, eos_ids=[v.EOS],
                                resample_writeback=True)
        else:
            req = dict(fixed=open_request, paid=open_eos_request, combined=open_combined_request)[arm](*args)
        failure = None
        while not req.done:
            try:
                req.step()
            except RuntimeError as exc:
                if str(exc) != NONCONVERGENT:
                    raise
                failure = NONCONVERGENT
                break
        return dict(req.report(), failure=failure)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=("run", "preflight"))
    ap.add_argument("lane", choices=("A2", "A3"))
    a = ap.parse_args()
    from .llada_v5_2b_run import load_inputs, SAMPLES_SHA
    from .llada_open32_run import freeze
    from .llada_v5_2b import FROZEN_P_SHA
    from .llada_paid_eos_formal import arm as score_arm
    from .. import shared_llada_worker as worker
    lane, uuid = a.lane, v.GPUS[a.lane]
    law = freeze(Path("/dev/shm/llada-v5-2b-A0.ZNxuztGy/frozen-p.json"), FROZEN_P_SHA)
    v.need((law.num, law.den) == (1, 8), "wrong p")
    tasks, refs = load_inputs(Path("/gs/code/samples.json"), Path("/dev/shm/llada-refs/llada21"))
    complete_prefix = int(os.environ.get("LLADA_COMBINED_COMPLETE_PREFIX", "0"))
    full_plan = v.plan(lane)
    v.need(0 <= complete_prefix < len(full_plan), "invalid case boundary")
    p = full_plan[complete_prefix:]
    source = sha256((ROOT.parent/"source.sha256").read_bytes()).hexdigest()
    v.need(sha256((HERE/"llada_combined_request.py").read_bytes()).hexdigest() ==
           "a8c0fd368ee589115163295f7130679aa86e26ef30b1b487656d94af87bd54a8", "wrong candidate")
    resume = dict(complete_prefix=complete_prefix) if complete_prefix else {}
    emit("registration", **resume, protocol=v.PROTOCOL, base=v.BASE, source=source, lane=lane, uuid=uuid,
         plan=p, samples=SAMPLES_SHA, reference=v.digest(refs), p=[1, 8], cap=v.CAP,
         thresholds=[.85, .50], history=HIST)
    if a.mode == "preflight":
        return
    import torch
    import transformers
    v.need(socket.gethostname().split(".")[0] == "n1" and os.environ.get("CUDA_VISIBLE_DEVICES") == uuid
           and torch.cuda.device_count() == 1 and "A800" in torch.cuda.get_device_name(0)
           and str(torch.cuda.get_device_properties(0).uuid).lower().replace("gpu-", "") == uuid[4:].lower(),
           "not the authorized physical A800")
    handle = worker.load(Path("/gs/models/LLaDA2.1-mini"))
    v.need((handle["mask_id"], handle["eos_id"]) == (v.MASK, v.EOS), "tokenizer mismatch")
    emit("start", lane=lane, uuid=uuid, host="n1", device=torch.cuda.get_device_name(0),
         torch=torch.__version__, cuda=torch.version.cuda, transformers=transformers.__version__,
         weights=handle["weights"], fingerprint=handle["fingerprint"], scorer=handle["scorer"])
    hashes = []
    for q, i in p:
        task = tasks[i]
        prompt, _ = worker.canonical_prompt(handle["tok"], task, refs[i])
        ident = dict(lane=lane, q=q, index=i, seed=task["seed"], task_id=task["task_id"],
                     dataset=task["dataset"], origin=len(prompt), input_sha256=v.digest(prompt))
        reports, scores = {}, {}
        for name in v.arms(q, i):
            reports[name] = one(handle, task, prompt, q, name)
            scores[name] = score_arm(reports[name], handle["tok"], task)
            emit("arm", **ident, arm=name, score=scores[name], report=reports[name])
        checks = v.qualify(reports, len(prompt), q, i, ident["input_sha256"])
        if q in HIST:
            old = next(r for r in historical(q)["rows"] if r["index"] == i)
            v.need(all(old[k] == ident[k] for k in ("lane", "seed", "task_id", "input_sha256")),
                   "small probe not comparable with historical row")
            checks["matches_historical_paid"] = old["paid"] == scores["paid"]
        row = dict(**ident, checks=checks, arms=scores)
        hashes.append(v.digest(row))
        emit("case", **row, hash=hashes[-1])
    emit("complete", lane=lane, hashes=hashes)


if __name__ == "__main__":
    main()
