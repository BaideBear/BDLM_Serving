"""A0-only, fail-closed CUDA qualification and frozen90 stream."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path

from bdlm_serving.evaluation import frozen90

from .llada_open32_run import REQUIRED_SOURCE, ROOT, SAMPLES_SHA, freeze, stack_identity
from .llada_v5_2b import A0, B, CAP, FROZEN_P_SHA, NONCONVERGENT, OFFERS, P, PROTOCOL, Q
from .llada_v5_2b import FixedRequest, audit, digest, require


def load_inputs(samples, reference):
    require(sha256(samples.read_bytes()).hexdigest() == SAMPLES_SHA, "Wrong frozen90")
    tasks = frozen90.load_tasks(samples)
    require([t["index"] for t in tasks] == list(range(90)), "Frozen task order")
    refs = []
    for i in range(90):
        ref = json.loads((reference/f"{i:02d}-native32.json").read_bytes())
        ids = ref["prompt_ids"]
        require(ref["index"] == i and ref["generation_cap"] == CAP and ids
                and all(type(t) is int and t >= 0 for t in ids), "Bad native prompt reference")
        refs.append(ids)
    return tasks, refs


def emit(kind, **data):
    print(json.dumps(dict(kind=kind, **data), separators=(",", ":"), allow_nan=False),
          flush=True)


def qualify(handle, law):
    import torch
    from .llada_open32 import Request
    from .llada_open32_cuda import CudaBackend
    from .llada_open32_probe import _causality, _physical, _same_single_block

    model, tok, mask, eos = (handle[k] for k in ("model", "tok", "mask_id", "eos_id"))
    ids = [i for i in dict.fromkeys(tok.encode("The quick brown fox crosses the bridge.",
                                              add_special_tokens=False))
           if i not in set(tok.all_special_ids) | {mask, eos}]
    a, b = ids[:2]
    prompt = (ids*B)[:B]
    _causality(model, prompt, a, b)

    @torch.inference_mode()
    def counter(head=a, tail=a, poison=None):
        backend = CudaBackend(model, 4*B)
        backend.project(tuple(range(B)), prompt, set(range(B)), B)
        if poison is not None:
            for _, v in backend.bank.buffers:
                v[..., poison, :].fill_(17.)
        rows = tuple(range(B, 3*B))
        e, logits = backend.project(rows, [head]*B + [tail]*B, set(range(3*B))-{B-1}, 3*B)
        _physical(e, Q)
        require(e["expert_extra_calls"] == 19 and bool(logits.isfinite().all()),
                "Missing per-block expert dispatch or non-finite output")
        return logits

    base, repeat = counter(), counter()
    future, parent, blocked, legal = counter(tail=b), counter(head=b), counter(poison=B-1), counter(poison=B-2)
    require(torch.equal(base, repeat) and torch.equal(base, blocked)
            and torch.equal(base[:, :B], future[:, :B])
            and not torch.equal(base[:, B:], future[:, B:])
            and not torch.equal(base[:, B:], parent[:, B:]) and not torch.equal(base, legal),
            "Fixed 64-row CUDA counterfactual failed")

    def trajectory(cls, q, prompt_ids, cap):
        rng_dev = [model.device.index]
        with torch.inference_mode(), torch.random.fork_rng(devices=rng_dev):
            torch.manual_seed(811)
            kw = dict(q=q, arm="S") if cls is Request else dict(offer=q)
            req = cls(CudaBackend(model, len(prompt_ids)+cap), prompt_ids,
                      cap=cap, law=law, mask_id=mask, eos_ids=[eos], **kw)
            for _ in range(12):
                if req.done:
                    break
                req.step()
            # The only diagnostic field allowed to differ in the dense single-block
            # comparison is the registered offer, not the amount it projected.
            rows = [dict(e, offer=None) for e in req.records]
            require(bool(rows) and all(not e["tail_rows"] for e in rows), "Not a single block")
            return (req.prefill, rows, req.ids, req.tokens, req.done,
                    torch.cuda.get_rng_state(model.device).tolist())

    parity = {}
    for q in OFFERS:
        anchor = _same_single_block(model, prompt, q, law, mask, eos)
        src = trajectory(Request, q, prompt, B)
        require(src == trajectory(FixedRequest, q, prompt, B), f"Frozen v5 mismatch at Q{q}")
        parity[str(q)] = dict(v5_forwards=len(src[1]), frozen_p_parent_forwards=anchor)
    for name, p, n in (("aligned", prompt, B), ("ragged", prompt+[a]*7, B-7)):
        ref = trajectory(FixedRequest, B, p, n)
        require(ref == trajectory(FixedRequest, Q, p, n), f"Q64 single-block drift: {name}")
        parity[name] = dict(q32_vs_q64_forwards=len(ref[1]), retired=ref[4])
    return dict(status="pass", parity=parity, physical_F=1, physical_Q=Q,
                projection_layers=20, expert_extra_calls=19, repeat_exact=True,
                future_head_bitwise_equal=True, future_changes_own_block=True,
                legal_head_changes_successor=True, dirty_kv_exact=True, legal_cached_kv_effect=True)


def run_case(handle, task, prompt, law):
    import torch
    from bdlm_serving.evaluation.scoring import score
    from .llada_open32_cuda import CudaBackend

    model, tok, mask, eos = (handle[k] for k in ("model", "tok", "mask_id", "eos_id"))
    failure = None
    with torch.inference_mode(), torch.random.fork_rng(devices=[model.device.index]):
        torch.manual_seed(task["seed"])
        r = FixedRequest(CudaBackend(model, len(prompt) + CAP), prompt, cap=CAP,
                         law=law, mask_id=mask, eos_ids=[eos])
        while not r.done:
            try:
                r.step()
            except RuntimeError as e:
                if str(e) != NONCONVERGENT:
                    raise
                failure = NONCONVERGENT
                break
        row = dict(r.report(), failure=failure)
    audit(row, len(prompt), CAP, mask, eos)
    output = row["output_ids"]
    scoring = (dict(correct=False, reason="generation_failed") if failure else
               score(tok.decode(output, skip_special_tokens=True), task))
    return dict(**{k: task[k] for k in ("index", "dataset", "task_id", "seed")},
                origin=len(prompt), input_sha256=digest(prompt), **row, score=scoring,
                correct=bool(scoring["correct"]), N=sum(t not in set(tok.all_special_ids) | {mask, eos}
                                                        for t in output))


WITNESS_ORDER = (1, 0, 2, 3, 4, 5)


def witness_ok(w):
    return not w["failure"] and any(
        e["phase"] == "dense_joint" and e["q"] == len(e["sampled"]) == Q
        and any(r in e["tail_rows"] for r, _, _ in e["updates"])
        and e["head_start"] + B in w["promoted"] for e in w["trace"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("samples", "frozen-p", "v5-stack"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--preflight", action="store_true")
    args = p.parse_args()
    law = freeze(args.frozen_p, FROZEN_P_SHA)
    old = json.loads(args.v5_stack.read_bytes())["stack"]
    require(old["protocol"] == "llada21-tail-open32-v5-no-E" and old["q"] in OFFERS
            and old["p"] == list(P) and old["m2t"] == .85 and old["t2t"] == .50,
            "Wrong v5 source registration")
    tasks, refs = load_inputs(args.samples, args.reference)
    files = {n: sha256((ROOT/n).read_bytes()).hexdigest() for n in REQUIRED_SOURCE}
    require(files == old["files"], "Source drift versus frozen small-Q v5")
    inputs = (Path(__file__), Path(__file__).with_name("llada_v5_2b.py"),
              frozen90.MANIFEST, frozen90.frozen.MANIFEST,
              Path(frozen90.__file__), Path(frozen90.frozen.__file__))
    files.update({str(path.relative_to(ROOT)): sha256(path.read_bytes()).hexdigest()
                  for path in inputs})
    registration = dict(protocol=PROTOCOL, cap=CAP, q=Q, p=list(P), m2t=.85, t2t=.50,
                        files=files, source=digest(files), samples=SAMPLES_SHA,
                        frozen_p=FROZEN_P_SHA, small_stack=sha256(args.v5_stack.read_bytes()).hexdigest(),
                        admission="eager_full_successor_eos_veto_no_open",
                        sampling="v5_per_block_no_sampling_on_pure_writeback",
                        reference_prompts=digest(refs), preflight_cases=len(tasks),
                        witness_order=list(WITNESS_ORDER))
    emit("preflight", registration=registration)
    if args.preflight:
        return

    require(args.checkpoint and os.environ.get("CUDA_VISIBLE_DEVICES") == A0,
            "Requires A0-only launch guard")
    import torch
    from experiments.t2t.serving_slots import shared_llada_worker as worker

    require(torch.cuda.device_count() == 1 and
            str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix("gpu-")
            == A0.lower().removeprefix("gpu-"), "Not the registered A0 card")
    handle = worker.load(args.checkpoint)
    args.q = Q
    stack = stack_identity(handle, args, law)
    require(all(stack[k] == old[k] for k in ("checkpoint", "weights", "scorer", "torch",
                                            "transformers", "cuda")), "Frozen v5 stack drift")
    stack.update(registration, mask_id=handle["mask_id"], eos_id=handle["eos_id"])
    # Resolve every canonical input before allowing any formal case to be written.
    prompts = [worker.canonical_prompt(handle["tok"], task, ids)[0]
               for task, ids in zip(tasks, refs, strict=True)]
    stack["inputs"] = [digest(prompt) for prompt in prompts]
    emit("physical_gate", checks=(physical := qualify(handle, law)))

    # Independent receipt, not a formal result. Both physical blocks must have
    # sampled and the successor must have reached retirement through promotion.
    rejected = []
    for i in WITNESS_ORDER:
        witness = run_case(handle, tasks[i], prompts[i], law)
        if witness_ok(witness):
            break
        detail = dict(index=i, failure=witness["failure"], F=witness["F"], Q=witness["Q"],
                      joint_F=witness["joint_F"], promoted=len(witness["promoted"]),
                      full64_sampled_F=sum(e["q"] == len(e["sampled"]) == Q
                                           for e in witness["trace"]))
        rejected.append(detail)
        emit("witness_ineligible", **detail)
    else:
        raise RuntimeError("No real dense64, sampled and promoted witness; no formal launch")
    gate = dict(stack=stack, physical=physical, witness=witness, rejected=rejected)
    seal = digest(gate)
    emit("qualification", qualification_sha256=seal, **gate)
    hashes = []
    for task, prompt in zip(tasks, prompts, strict=True):
        row = run_case(handle, task, prompt, law)
        hashes.append(digest(row))
        emit("case", qualification_sha256=seal, case_sha256=hashes[-1], **row)
    emit("complete", qualification_sha256=seal, cases=hashes)


if __name__ == "__main__":
    main()
