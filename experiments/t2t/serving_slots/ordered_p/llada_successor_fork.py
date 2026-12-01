"""One-write fork on the Q64 no-secondary-fallback parent. No new decoder."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from unittest.mock import patch

from .llada_v5_2b import B, Q, FROZEN_P_SHA, digest, require


PROTOCOL = "q64-first-natural-single-write-fork-v1"
PARENT = "ff2d84c6a1cb807a865fe4b21a49a1f396837df612dfa92da455122bf73b7dc3"


def choose(rows, sampled, old, edits, drafts, passes, mask):
    head = rows[0] // B
    if not any(r // B == head and t == mask for r, t in zip(sampled, old)):
        return None
    return next((i for i, (r, t) in enumerate(zip(sampled, old))
                 if r // B == head+1 and t == mask and passes[i] and
                 r in edits and edits[r] == drafts[i] != mask), None)


def observer(raw, defer, log):
    from .llada_joint_fallback import instrument
    # "single" is the archived parent. Observing it must never resample logits.
    parent = instrument(raw, [], True)
    def sample(self, logits, rows, sampled, old, mask):
        pos = log["target"]
        if log["next"] is not None or (pos is not None and pos["row"] not in sampled):
            return parent(self, logits, rows, sampled, old, mask)
        captured = []
        native = self.model._sample_with_temperature_topk_topp
        def capture(*args, **kwargs):
            ids, conf = native(*args, **kwargs)
            captured.append((ids[0].tolist(), conf[0].tolist(), (conf[0] > .85).tolist()))
            return ids, conf
        with patch.object(self.model, "_sample_with_temperature_topk_topp", capture):
            edits = parent(self, logits, rows, sampled, old, mask)
        require(len(captured) == 1, "Expected one original sampler invocation")
        ids, conf, passes = captured[0]
        if pos is None:
            log["prefix"].append(digest((rows, sampled, old, captured[0])))
            j = choose(rows, sampled, old, edits, ids, passes, mask)
            if j is not None:
                r = sampled[j]
                log["target"] = dict(row=r, token=ids[j], conf=conf[j], head=rows[0]//B)
                if defer:
                    del edits[r]
        else:
            j = sampled.index(pos["row"])
            log["next"] = dict(old=old[j], is_mask=old[j] == mask, token=ids[j],
                               same_token=ids[j] == pos["token"], passes=passes[j],
                               conf=conf[j], head=rows[0]//B, written=pos["row"] in edits)
            if defer:
                require(old[j] == mask, "Not a second measured MASK prediction")
        return edits
    return sample


def verify(a, b, x, y):
    require(x["target"] == y["target"] and x["prefix"] == y["prefix"], "Pre-fork proposal drift")
    if x["target"] is None:
        require(a == b, "Arms changed without a target")
        return None
    target = x["target"]
    r, t = target["row"], target["token"]
    ids = [i for i,e in enumerate(a["trace"]) if e["sampled"]]
    i = ids[len(x["prefix"])-1]
    require(a["trace"][:i] == b["trace"][:i], "Different trajectory before fork")
    ex, ey = a["trace"][i], b["trace"][i]
    for k in ("F","q","F_index","phase","rows","sampled","cold","dirty_before",
              "masked_kv","dirty_paid","layer_physical_q","layer_kv_writes"):
        require(ex[k] == ey[k], "Different first-fork geometry: "+k)
    require(ex["phase"] == "dense_joint" and r in ex["tail_rows"] and
            [u for u in ex["updates"] if u[0] != r] == ey["updates"] and
            [u[2] for u in ex["updates"] if u[0] == r] == [t], "Not a one-write fork")
    next_i = next((j for j,e in enumerate(b["trace"][i+1:], i+1) if r in e["sampled"]), None)
    require((next_i is None) == (y["next"] is None), "Missing second observation")
    stop = next_i if next_i is not None else len(b["trace"])-1
    head_edits = {u[0] for u in ey["updates"] if u[0] in ey["head_rows"]}
    paid = set().union(*(set(e["dirty_paid"]) for e in b["trace"][i+1:stop+1]))
    return dict(**target, F=i+1, cold=r in ex["cold"],
                next_F=None if next_i is None else next_i+1, measured=y["next"],
                intervening_head_writes=len(head_edits), paid_head_writes=len(head_edits & paid))


def check_archive(root, i, case, uuid):
    raw = (root/"paired-sealed.json").read_bytes()
    require(sha256(raw).hexdigest() == PARENT, "Incorrect H archive")
    lane = "H4" if i%2 else "H0"
    base = root/lane
    reg = (base/"registration.json").read_bytes()
    require(sha256(reg).hexdigest() == json.loads(raw)["registration_sha256"][lane]
            and json.loads(reg)["stack"]["gpu"] == uuid, "Wrong archived GPU")
    name = f"{i:02d}.json"
    receipt = (base/name).read_bytes()
    require(sha256(receipt).hexdigest() == json.loads((base/"complete.json").read_bytes())["files"][name],
            "Modified archived record")
    # Disk receipts have string object keys and lists (in-memory traces also
    # contain integer retirement keys and tuple updates). Compare on one schema.
    require(json.loads(json.dumps(case)) == json.loads(receipt)["single"]["case"],
            "Parent did not reproduce")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for arg in ("checkpoint","samples","reference","frozen-p"):
        ap.add_argument("--"+arg, type=Path, required=True)
    ap.add_argument("--indices", required=True)
    ap.add_argument("--gpu-uuid", required=True)
    ap.add_argument("--archive-parent", type=Path)
    a = ap.parse_args()
    import torch
    from experiments.t2t.serving_slots import shared_llada_worker as worker
    from . import llada_open32_cuda as cuda, llada_v5_2b_run as frozen
    from .llada_open32_run import freeze, stack_identity, SAMPLES_SHA
    def emit(kind, **kw):
        print(json.dumps(dict(kind=kind, protocol=PROTOCOL, **kw), allow_nan=False), flush=True)
    require(os.environ["CUDA_VISIBLE_DEVICES"] == a.gpu_uuid and torch.cuda.device_count()==1 and
            str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix("gpu-") ==
            a.gpu_uuid.lower().removeprefix("gpu-"), "GPU binding mismatch")
    ix = list(map(int,a.indices.split(",")))
    require(len(set(ix)) == len(ix) and all(0 <= i < 90 for i in ix), "Invalid task set")
    tasks, refs = frozen.load_inputs(a.samples, a.reference)
    law = freeze(a.frozen_p, FROZEN_P_SHA)
    handle = worker.load(a.checkpoint)
    a.q = Q
    emit("registration", indices=ix, stack=stack_identity(handle, a, law), panel=SAMPLES_SHA,
         source=sha256(Path(__file__).read_bytes()).hexdigest(), gate=frozen.qualify(handle, law))
    raw = cuda.CudaBackend.sample
    hashes = []
    for i in ix:
        task = tasks[i]
        prompt = worker.canonical_prompt(handle["tok"], task, refs[i])[0]
        cases, logs = {}, {}
        for arm in (("base","defer") if i%2 == 0 else ("defer","base")):
            log = dict(prefix=[], target=None, next=None)
            with patch.object(cuda.CudaBackend,"sample",observer(raw, arm=="defer", log)):
                cases[arm] = frozen.run_case(handle, task, prompt, law)
            logs[arm] = log
        fork = verify(cases["base"], cases["defer"], logs["base"], logs["defer"])
        if a.archive_parent:
            check_archive(a.archive_parent, i, cases["base"], a.gpu_uuid)
        arr = {arm:{**{k:case[k] for k in ("correct","N","F","Q","failure")},
                    "output_digest":digest(case["output_ids"])} for arm,case in cases.items()}
        row = dict(index=i, seed=task["seed"], task_id=task["task_id"],
                   legacy_parent_checked=bool(a.archive_parent), fork=fork, **arr)
        hashes.append(digest(row))
        emit("case", **row)
    emit("complete", indices=ix, cases=hashes)


if __name__ == "__main__":
    main()
