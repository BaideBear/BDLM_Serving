"""New physical registration for the twelve interrupted A0 groups."""
import argparse
import json
import os
from hashlib import sha256
from pathlib import Path
import socket

from . import llada_combined_qualify as v
from .llada_combined_run import one, emit, HERE, ROOT
from .llada_v5_2b_run import load_inputs, SAMPLES_SHA

UUID = "GPU-d3bdc2bc-d19d-e98f-ac79-ab9c6e887e0e"
INDICES = (68, 72, 76, 80, 84, 88)
PLAN = [(q, i) for i in INDICES for q in (32, 64)]
BASE = Path("/data1/project_data/gx-erqw-20261123")
REFERENCE = BASE/"runtime/t2t-native-1125/frozen90-native/llada21"
SAMPLES = BASE/"runtime/t2t-native-1125/prefix90/samples.json"
CHECKPOINT = Path("/data0/ysy/models/LLaDA2.1-mini")
H4_STACK = BASE/"results/ordered-mask-right-prefix-1130-v1/llada-q64-secondary-fallback-h-v1/H4/registration.json"


def sha(p):
    return sha256(p.read_bytes()).hexdigest()


def registration():
    from .. import shared_llada_worker as worker
    tasks, refs = load_inputs(SAMPLES, REFERENCE)
    v.need(sha(H4_STACK) == "733ac7fd5d595adfb96782a862245a3e351355288dd20076e914890265d397cb", "H4 reference stack")
    stack = json.loads(H4_STACK.read_bytes())["stack"]
    v.need(stack["gpu"] == UUID and worker.fingerprint(CHECKPOINT) == stack["checkpoint"] and
           worker.weight_manifest() == stack["weights"], "H4 checkpoint identity drift")
    v.need(sha(HERE/"llada_combined_request.py") ==
           "a8c0fd368ee589115163295f7130679aa86e26ef30b1b487656d94af87bd54a8" and
           sha(ROOT.parent/"source.sha256") ==
           "e14865554da5ca968e65c0753652faa6481145342c9ba29ed56dd2a7ee0be7d9" and
           v.digest(refs) == "58fbe363ed75c648f5ed6e0014cd55023133a09d19e8cb751c328781de6ddbea",
           "source or reference drift")
    reg = dict(protocol="llada-combined-moved-H4-v1", origin_lane="A0", lane="H4", uuid=UUID,
               host=socket.gethostname(), base=v.BASE, checkpoint=str(CHECKPOINT), samples=SAMPLES_SHA,
               reference=v.digest(refs), p=[1, 8], thresholds=[.85, .50], cap=v.CAP,
               candidate=sha(HERE/"llada_combined_request.py"), source=sha(ROOT.parent/"source.sha256"),
               overlay=sha(ROOT.parent/"overlay.sha256"), h4_stack=sha(H4_STACK),
               checkpoint_fingerprint=stack["checkpoint"], plan=[
                   dict(q=q, index=i, arm_order=v.arms(q, i), task_id=tasks[i]["task_id"],
                        seed=tasks[i]["seed"], input_sha256=v.digest(refs[i])) for q, i in PLAN])
    return reg, tasks, refs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("register", "run"))
    a = ap.parse_args()
    reg, tasks, refs = registration()
    emit("registration", **reg)
    if a.mode == "register":
        return
    import torch
    import transformers
    from .. import shared_llada_worker as worker
    from .llada_paid_eos_formal import arm as score_arm
    v.need(reg == {k: x for k, x in json.loads((ROOT.parent/"H4/registration.json").read_bytes()).items()
                   if k != "kind"}, "preflight drift")
    v.need(os.environ.get("CUDA_VISIBLE_DEVICES") == UUID and torch.cuda.device_count() == 1
           and str(torch.cuda.get_device_properties(0).uuid).lower().replace("gpu-", "") == UUID[4:].lower()
           and "H800" in torch.cuda.get_device_name(0), "wrong H4")
    handle = worker.load(CHECKPOINT)
    v.need((handle["mask_id"], handle["eos_id"]) == (v.MASK, v.EOS) and
           handle["fingerprint"] == reg["checkpoint_fingerprint"]
           and (torch.__version__, torch.version.cuda, transformers.__version__) ==
           ("2.9.0+cu128", "12.8", "4.57.1"), "runtime or tokenizer drift")
    emit("start", lane="H4", uuid=UUID, device=torch.cuda.get_device_name(0),
         torch=torch.__version__, cuda=torch.version.cuda, transformers=transformers.__version__,
         weights=handle["weights"], fingerprint=handle["fingerprint"], scorer=handle["scorer"])
    hashes = []
    for q, i in PLAN:
        task = tasks[i]
        prompt, _ = worker.canonical_prompt(handle["tok"], task, refs[i])
        v.need(list(prompt) == refs[i], "canonical input mismatch")
        ident = dict(lane="H4", uuid=UUID, origin_lane="A0", q=q, index=i, seed=task["seed"],
                     task_id=task["task_id"], dataset=task["dataset"], origin=len(prompt),
                     input_sha256=v.digest(prompt))
        reports, scores = {}, {}
        for name in v.arms(q, i):
            reports[name] = one(handle, task, prompt, q, name)
            scores[name] = score_arm(reports[name], handle["tok"], task)
            emit("arm", **ident, arm=name, score=scores[name], report=reports[name])
        checks = v.qualify(reports, len(prompt), q, i, ident["input_sha256"])
        row = dict(**ident, arms=scores, checks=checks)
        hashes.append(v.digest(row))
        emit("case", **row, hash=hashes[-1])
    emit("complete", lane="H4", uuid=UUID, hashes=hashes)


if __name__ == "__main__":
    main()
