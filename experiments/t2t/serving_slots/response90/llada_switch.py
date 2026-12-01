"""Real H800 four-arm LLaDA run. Output token IDs stay on n164."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import socket
import time

import torch

from bdlm_serving.evaluation import frozen90
from bdlm_serving.evaluation.scoring import score
from ..ordered_p.llada_combined_request import open_combined_request
from .llada_formal import canonical_prompt, load_handle
from .llada_switch_policy import SwitchPolicy

BASE = Path("/data1/project_data/gx-erqw-20261123/runtime/t2t-native-1125")
UUID = {0: "GPU-ceadb3cd-e63f-1446-a2d5-a291144f8efb",
        4: "GPU-d3bdc2bc-d19d-e98f-ac79-ab9c6e887e0e"}
CHECKPOINT = Path("/data0/ysy/models/LLaDA2.1-mini")
CAP = 512
ARMS = ("fixed16", "fixed32", "blind", "debt")


def encoded(value):
    return json.dumps(value, separators=(",", ":"), allow_nan=False).encode()


def publish(path, value):
    tmp = path.with_suffix(path.suffix + ".partial")
    with tmp.open("xb") as f:
        f.write(encoded(value))
        f.flush()
        os.fsync(f.fileno())
    os.link(tmp, path)
    tmp.unlink()


def verify(ok, message):
    if not ok:
        raise RuntimeError(message)


@torch.inference_mode()
def run_arm(name, handle, task, prompt):
    seed = task["seed"]
    tok, model = handle["tok"], handle["model"]
    mask, eos = handle["mask_id"], handle["eos_id"]
    special = set(tok.all_special_ids) | {eos, mask}
    policy = SwitchPolicy(name, seed)
    steps, work = [], Counter()
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(seed)
        req = open_combined_request(model, prompt, 16 if name == "fixed16" else 32,
                                    CAP, mask, [eos])
        verify(req.prefill["F"] == 1 and req.prefill["q"] == len(prompt), "prefill bill")
        while not req.done:
            block = req.block(req.head)
            m, d, pending = len(block.masks), len(block.dirty), req.eos_stop is not None
            req.q = policy.offer(m, d, pending)
            before = len(req.tokens)
            ev = req.step()
            actual = ev["q"]
            verify(0 < actual <= req.q and ev["F"] == 1 and ev["offer"] == req.q
                   and ev["F_index"] == len(steps) + 1 and not ev["tail_rows"]
                   and ev["phase"] in ("ordinary", "paid_eos")
                   and actual == ev["lm_head_q"] == len(ev["rows"])
                   and ev["layer_physical_q"] == ev["layer_kv_writes"] == [actual] * 20,
                   "decoder projection bill")
            dn = sum(t not in special for t in req.tokens[before:])
            steps.append([m, d, pending, req.q, actual, dn])
            work["m2t"] += sum(old == mask and new != mask for _, old, new in ev["updates"])
            work["t2t"] += sum(old != mask and new != mask for _, old, new in ev["updates"])
            if not ev["sampled"]:
                work["write_only_F"] += 1
                work["write_only_Q"] += actual
        ids = list(req.tokens)
        verify(not req.failed and not req.dirty and 0 < len(ids) <= CAP and mask not in ids,
               "unsettled terminal state")
        reason = "eos" if ids[-1] == eos else "cap"
        verify(eos not in ids[:-1] and (reason == "eos" or len(ids) == CAP), "no EOS or cap")
    n = sum(s[-1] for s in steps)
    verify(n == sum(t not in special for t in ids), "invalid delivered-token bill")
    return dict(steps=steps, N=n, F=len(steps), Q=sum(s[4] for s in steps),
                prefill_F=1, prefill_Q=len(prompt), work=dict(work),
                score=score(tok.decode(ids, skip_special_tokens=True), task)["correct"],
                ids_sha=sha256(encoded(ids)).hexdigest(), reason=reason, output_ids=ids,
                eos_id=eos, special=sorted(special))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu", type=int, required=True, choices=sorted(UUID))
    p.add_argument("--worker", required=True)
    p.add_argument("--paths", required=True, choices=["llada_debt"])
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--task", action="append", type=int)
    p.add_argument("--ready", required=True, type=Path)
    p.add_argument("--go", required=True, type=Path)
    a = p.parse_args()
    uuid = UUID[a.gpu]
    verify(socket.gethostname().split(".")[0] == "amax" and a.worker == f"H{a.gpu}"
           and os.environ.get("CUDA_VISIBLE_DEVICES") == uuid and torch.cuda.device_count() == 1
           and "H800" in torch.cuda.get_device_name(0), "wrong host/device")
    indices = list(range(a.gpu // 4, 90, 2))
    verify(a.task is None or a.task == indices, "expected entire even/odd shard")
    samples = BASE / "prefix90/samples.json"
    tasks = frozen90.load_tasks(samples)
    manifest = dict(schema="llada-switch-pairs-v1", gpu=a.gpu, uuid=uuid, tasks=indices,
                    cap=CAP, samples=sha256(samples.read_bytes()).hexdigest(),
                    checkpoint=str(CHECKPOINT), source=sha256(Path("source.sha256").read_bytes()).hexdigest())
    handle = load_handle(CHECKPOINT)
    verify(handle["model"].device.type == "cuda", "weights not loaded")
    prompts = {}
    for i in indices:
        ref = BASE / "frozen90-native/llada21" / f"{i:02d}-native32.json"
        prompts[i] = canonical_prompt(handle["tok"], tasks[i], json.loads(ref.read_bytes())["prompt_ids"])
    publish(a.ready, dict(pid=os.getpid(), uuid=uuid))
    started = time.monotonic()
    while not a.go.is_file():
        verify(time.monotonic() - started < 400, "holder handoff timed out")
        time.sleep(.2)
    for i in indices:
        task, prompt = tasks[i], prompts[i]
        k = (i // 2) % len(ARMS)
        order = ARMS[k:] + ARMS[:k]
        arms = {}
        for name in order:
            t = time.monotonic()
            arms[name] = run_arm(name, handle, task, prompt)
            print(json.dumps(dict(index=i, arm=name, wall_s=round(time.monotonic() - t, 2),
                                  F=arms[name]["F"], N=arms[name]["N"], Q=arms[name]["Q"])), flush=True)
        publish(a.out / f"pair-{i:02d}.json", dict(index=i, dataset=task["dataset"],
                task_id=task["task_id"], seed=task["seed"], gpu=a.gpu,
                prompt_sha=sha256(encoded(prompt)).hexdigest(), order=order, arms=arms))
    publish(a.out / "manifest.json", dict(manifest, complete=True))


if __name__ == "__main__":
    main()
