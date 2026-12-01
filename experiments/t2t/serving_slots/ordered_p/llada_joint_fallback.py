"""Count and optionally remove *only* the successor's second weak MASK fallback."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from unittest.mock import patch

from . import llada_open32_cuda as cuda
from . import llada_v5_2b_run as frozen
from .llada_open32_run import freeze, stack_identity, write
from .llada_v5_2b import B, FROZEN_P_SHA, Q, digest, require


def secondary_fallback(rows, sampled, old, draft, passes, conf, mask):
    """Use the native tensor comparison bits (not a Python float cutoff)."""
    head = rows[0] // B
    if not any(r // B == head and t == mask for r, t in zip(sampled, old)):
        return None
    tail = [i for i, (r, t) in enumerate(zip(sampled, old))
            if r // B == head+1 and t == mask]
    if not tail or any(passes[i] for i in tail):
        return None
    j = max(tail, key=conf.__getitem__)
    return None if draft[j] == mask else (sampled[j], draft[j], conf[j])


def instrument(raw_sample, observations, suppress):
    def sample(self, logits, rows, sampled, old_ids, mask_id):
        if rows[0] // B == rows[-1] // B:
            return raw_sample(self, logits, rows, sampled, old_ids, mask_id)
        original = self.model._sample_with_temperature_topk_topp
        record = []

        def capture(*args, **kwargs):
            ids, conf = original(*args, **kwargs)
            record.append((ids[0].tolist(), (conf[0] > .85).tolist(), conf[0].tolist()))
            return ids, conf

        with patch.object(self.model, "_sample_with_temperature_topk_topp", capture):
            edits = raw_sample(self, logits, rows, sampled, old_ids, mask_id)
        require(len(record) == 1, "Native sampler must execute exactly once")
        proposal = secondary_fallback(rows, sampled, old_ids, *record[0], mask_id)
        if proposal is not None:
            r, t, _ = proposal
            require(edits.get(r) == t, "Secondary choice disagrees with native fallback")
            if suppress:
                del edits[r]
        observations.append(dict(head=rows[0]//B*B, rows=list(rows), sampled=list(sampled),
                                 native_digest=digest(record[0]), proposal=proposal))
        return edits
    return sample


def validate_pair(a, b):
    x, y = a["case"], b["case"]
    o, p = a["observe"], b["observe"]
    j = next((j for j,e in enumerate(o) if e["proposal"] is not None), None)
    if j is None:
        require(a == b, "Arms diverged without exposure")
        return None
    require(o[:j+1] == p[:j+1], "Sampled distributions diverged before treatment")
    # The observer is called only for sampled joint calls.
    events = [i for i,e in enumerate(x["trace"]) if e["phase"] == "dense_joint" and e["sampled"]]
    require(len(events) == len(o), "Observation count vs real forward count")
    i = events[j]
    require(x["trace"][:i] == y["trace"][:i], "Pre-fork trajectory mismatch")
    ex, ey = x["trace"][i], y["trace"][i]
    for k in ("q", "F", "sampled", "rows", "dirty_paid", "masked_kv", "layer_kv_writes"):
        require(ex[k] == ey[k], f"Different geometry before the first fork: {k}")
    r, t, confidence = o[j]["proposal"]
    diff = [v for v in ex["updates"] if v[0] == r]
    require(len(diff) == 1 and diff[0][2] == t
            and [v for v in ex["updates"] if v[0] != r] == ey["updates"],
            "Expected precisely one suppressed write, not a sampling/threshold change")
    return dict(f=i+1, row=r, confidence=confidence)


def main():
    from experiments.t2t.serving_slots import shared_llada_worker as worker
    import torch
    ap = argparse.ArgumentParser()
    for arg in ("out", "samples", "reference", "checkpoint", "frozen-p", "parent-stack"):
        ap.add_argument("--"+arg, type=Path, required=True)
    ap.add_argument("--shard", type=int, choices=(0, 1), required=True)
    a = ap.parse_args()
    uuids = ("GPU-ceadb3cd-e63f-1446-a2d5-a291144f8efb", "GPU-d3bdc2bc-d19d-e98f-ac79-ab9c6e887e0e")
    require(os.environ["CUDA_VISIBLE_DEVICES"] == uuids[a.shard] and torch.cuda.device_count()==1
            and str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix("gpu-")
            == uuids[a.shard].lower().removeprefix("gpu-"), "Wrong GPU")
    law = freeze(a.frozen_p, FROZEN_P_SHA)
    tasks, refs = frozen.load_inputs(a.samples, a.reference)
    indices = list(range(a.shard, 90, 2))
    parent = json.loads(a.parent_stack.read_bytes())["stack"]
    handle = worker.load(a.checkpoint)
    a.q = Q
    stack = stack_identity(handle, a, law)
    for k in ("gpu", "checkpoint", "weights", "files", "scorer", "torch", "cuda", "transformers"):
        require(stack[k] == parent[k], "H parent changed: "+k)
    source = {p.name:sha256(p.read_bytes()).hexdigest() for p in
              (Path(__file__), Path(frozen.__file__), Path(frozen.__file__).with_name("llada_v5_2b.py"))}
    write(a.out/"registration.json", dict(stack=stack, indices=indices, sources=source,
                                          samples=frozen.SAMPLES_SHA, gate=frozen.qualify(handle, law),
                                          protocol="q64-secondary-fallback-v1"))
    print(f"QUALIFIED {len(indices)} pairs", flush=True)
    sums = {}
    raw = cuda.CudaBackend.sample
    for i in indices:
        task = tasks[i]
        prompt = worker.canonical_prompt(handle["tok"], task, refs[i])[0]
        pair = {}
        for name in (("stock","single") if i//2%2==0 else ("single","stock")):
            obs = []
            with patch.object(cuda.CudaBackend, "sample", instrument(raw, obs, name=="single")):
                case = frozen.run_case(handle, task, prompt, law)
            pair[name] = dict(case=case, observe=obs)
        fork = validate_pair(pair["stock"], pair["single"])
        path = a.out/f"{i:02d}.json"
        write(path, dict(index=i, first_fork=fork, **pair))
        sums[path.name] = sha256(path.read_bytes()).hexdigest()
        print(f"PAIR {i} fork={fork is not None}", flush=True)
    write(a.out/"complete.json", dict(files=sums))


if __name__ == "__main__":
    main()
