"""Isolated Q=B extension of v5. The frozen small-Q modules are unchanged."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from .llada_open32 import B, NONCONVERGENT, Request, ordinary
from .llada_open32_run import REQUIRED_SOURCE, ROOT, SAMPLES_SHA, freeze, stack_identity

PROTOCOL = "llada21-tail-open32-v5-b32-p1of8"
FROZEN_P_SHA = "e1f1b143b5bfe5eea340b5aba6ee27fdd78731b29389f12b487d75d03ad4036a"
A1 = "GPU-861c9b5d-1e73-2550-f832-b73988bc64ff"
CAP = 2048


def require(ok, why):
    if not ok:
        raise RuntimeError(why)


def digest(v):
    return sha256(json.dumps(v, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def emit(kind, **row):
    print(json.dumps(dict(kind=kind, **row), separators=(",", ":"), allow_nan=False), flush=True)


class RequestB(Request):
    def __init__(self, backend, prompt, *, cap, arm, law, mask_id, eos_ids):
        require((law.num, law.den) == (1, 8) and arm in ("S", "L"), "Fixed B32 policy")
        # v5's constructor only prefills; q is never used to plan that operation.
        super().__init__(backend, prompt, cap=cap, q=16, arm=arm, law=law,
                         mask_id=mask_id, eos_ids=eos_ids)
        require(not self.records and self.version == 0 and self.prefill["q"] == len(prompt),
                "Unexpected offer-dependent prefill")
        self.q = B

    def _call(self, rows, sampled, phase, *, head_rows=(), tail_rows=(), prefix=(), token=None):
        ordinary_head = ordinary(B, self.block(self.head), self.law)
        if phase == "ordinary" or token.kind == "boundary":
            expected = ordinary_head
            require(tuple(head_rows) == expected.rows and tuple(r for r in sampled if r in head_rows)
                    == expected.sampled, "B32 head rows/samples differ from the registered planner")
            require(len(rows) <= B and (not tail_rows or
                    self.head+B in self.opened and len(tail_rows) <= B-len(head_rows)),
                    "Ordinary successor displaced head rows")
            if token is not None:
                require(expected.full and tuple(rows) == expected.rows and not tail_rows,
                        "Boundary label would change the ordinary dense call")
        event = super()._call(rows, sampled, phase, head_rows=head_rows,
                              tail_rows=tail_rows, prefix=prefix, token=token)
        event["head_dense"] = (ordinary_head.full if head_rows else False)
        return event


def account(report, origin, cap, mask, arm):
    trace = report["trace"]
    require(report["prefill_F"] == 1 and report["prefill_Q"] == origin
            and report["F"] == len(trace) and report["Q"] == sum(e["q"] for e in trace)
            and report["rebuild_F"] == report["rebuild_Q"] == 0, "F/Q accounting")
    end = origin+cap
    dirty, init = set(), set(range(origin))
    opened = set()
    decisions = {e["decision_F"]: e for e in report["signals"] if e["event"] == "decision"}
    for i, e in enumerate(trace, 1):
        rows, sampled, n = set(e["rows"]), set(e["sampled"]), e["q"]
        require(e["F_index"] == i and e["F"] == 1 and e["offer"] == B and 0 < n <= B
                and len(rows) == n == e["lm_head_q"] and e["layer_physical_q"] ==
                e["layer_kv_writes"] == [n]*20 and sampled <= rows
                and origin <= min(rows) <= max(rows) < end, "Physical rows/sampling bill")
        hi = (max(rows)//B+1)*B
        clean = (init-dirty) | rows
        visible = max(max(r for r in clean if r < hi)+1, max(rows)+1)
        require(e["visible_kv"] == visible and set(e["masked_kv"]) == set(range(visible))-clean
                and set(e["dirty_before"]) == dirty and set(e["dirty_paid"]) == (dirty & rows),
                "Dirty keys were read or paid incorrectly")
        head, tail = set(e["head_rows"]), set(e["tail_rows"])
        require(not (head & tail) and rows == head | tail and
                all(p//B*B == e["head_start"] for p in head) and
                all(p//B*B == e["head_start"]+B for p in tail), "Wrong head/tail geometry")
        if e["phase"] == "open32":
            op = e["open"]
            start = op["block_start"]
            d = decisions.get(i)
            require(arm == "L" and i > 1 and op["after_F"] == i-1 and d and d["reason"] is None
                    and d["grant"] == B and start not in opened and start % B == 0
                    and start == op["parent_start"]+B and origin <= start <= end-B
                    and rows == sampled == set(range(start, start+B))
                    and all(x[1] == mask for x in e["updates"]), "Invalid tagged OPEN32")
            if op["kind"] == "tail":
                prev = trace[i-2]
                require(not head and prev["phase"] == "ordinary"
                        and prev["head_start"] == e["head_start"] == op["parent_start"]
                        and any(s["event"] == "signal" and s["after_F"] == i-1 and
                                0 < 4*s["unresolved"] <= s["valid"] for s in report["signals"]
                                if s["block_start"] == start), "Tail did not use prior ordinary signal")
            else:
                require(op["kind"] == "boundary" and head == rows and e["head_dense"],
                        "Invalid boundary attribution")
            opened.add(start)
        elif tail:
            require(e["head_start"]+B in opened and len(tail) <= B-len(head), "Unopened successor work")
        if e["head_dense"]:
            require(head == set(range(max(e["head_start"], origin), min(e["head_start"]+B, end)))
                    and head <= sampled, "Dense fallback was artificially thinned")
        discarded_debt = set(e["discarded_debt"])
        dirty = ((dirty-rows) | {p for p, _, _ in e["updates"]}) - discarded_debt
        require(dirty == set(e["dirty_after"]), "Unbilled edits or EOF debt")
        init.update(rows)
    require(sorted(opened) == report["opened"] and
            set(report["promoted"]) | set(report["discarded"]) <= opened
            and not (set(report["promoted"]) & set(report["discarded"])) and
            report["discarded_tail_Q"] == sum(len(e["tail_rows"]) for e in trace
                if e["head_start"]+B in report["discarded"]), "OPEN promotion/discard bill")
    return report


def parent_gate(parent, s, origin):
    for key in ("output_ids", "correct", "N", "F", "Q", "prefill_Q", "failure"):
        require(parent[key] == s[key], f"S parent drift: {key}")
    for i, (a, b, plan) in enumerate(zip(parent["trace"], s["trace"], parent["ordinary"], strict=True)):
        for key in ("rows", "sampled", "dirty_before", "dirty_after", "layer_physical_q"):
            require(a[key] == b[key], f"S parent step {i}: {key}")
        # The parent uses Plan.prefix for resolved dense seats, not only for
        # optional refresh. Compare the original planner's explicit fields.
        require(plan["optional_prefix"] == b["prefix"] and plan["paid_dirty"] == b["dirty_paid"]
                and plan["full"] == b["head_dense"] and not plan["opened_now"]
                and plan["tail_start"] is None, f"S parent step {i}: ordinary row roles")
        writes = set(a["written_absolute"])
        updates = [(p, t[0], t[1]) for p, t in zip(a["sampled"], a.get("proposals", ()), strict=True)
                   if p in writes]
        require(updates == [tuple(x) for x in b["updates"]] and
                [block*B for block in a["retired_blocks"]] == b["retired"]
                and a["visible_kv"] == b["visible_kv"] and
                b["head_start"] >= origin//B*B and not b["masked_kv"],
                f"S parent step {i}: writes, visibility or retirement")


def pair_gate(s, l):
    def normalize(e):
        out = dict(e)
        if e["phase"] == "open32" and e["open"]["kind"] == "boundary":
            out["phase"] = "ordinary"
            out.pop("open")
        return out

    first = next((i for i, e in enumerate(l["trace"]) if e.get("open", {}).get("kind") == "tail"), None)
    n = first if first is not None else len(l["trace"])
    require(n <= len(s["trace"]) and s["trace"][:n] == [normalize(e) for e in l["trace"][:n]],
            "L diverged before the first real tail exposure")
    if first is None:
        require((s["output_ids"], s["F"], s["Q"]) == (l["output_ids"], l["F"], l["Q"]),
                "Boundary-only L changed S")
    return first is not None


def complete_report(handle, task, prompt, cap, parent_or_arm, law):
    import torch
    from bdlm_serving.evaluation.scoring import score
    from bdlm_serving.methods.t2t.llada_ordinary_request import LLaDAOrdinaryRequest, Profile
    from .llada_open32_cuda import CudaBackend

    model, tok, mask, eos = (handle[k] for k in ("model", "tok", "mask_id", "eos_id"))
    failure = None
    with torch.inference_mode(), torch.random.fork_rng(devices=[model.device.index]):
        torch.manual_seed(task["seed"])
        if parent_or_arm == "parent":
            req = LLaDAOrdinaryRequest(model, torch.tensor([prompt], device=model.device),
                mask_id=mask, eos_ids=[eos], max_new_tokens=cap, seed=task["seed"], law=law,
                profile=Profile(prefix=law), confidence_threshold=.85, editing_threshold=.50,
                audit_admission=True)
            req._record_ordinary = []
            done, step = lambda: req.status == "done", lambda: req.step(B)
        else:
            req = RequestB(CudaBackend(model, len(prompt)+cap), prompt, cap=cap, arm=parent_or_arm,
                           law=law, mask_id=mask, eos_ids=[eos])
            done, step = lambda: req.done, req.step
        while not done():
            try:
                step()
            except RuntimeError as exc:
                if str(exc) != NONCONVERGENT:
                    raise
                failure = NONCONVERGENT
                break
        rng = digest(torch.cuda.get_rng_state(model.device).tolist())
    if parent_or_arm == "parent":
        result = dict(output_ids=[] if failure else req.tokens, F=len(req.records),
                      Q=sum(e["q"] for e in req.records), prefill_Q=req.prefill_record["physical_q"],
                      trace=req.records, ordinary=req._record_ordinary)
    else:
        result = account(req.report(), len(prompt), cap, mask, parent_or_arm)
    ids = result["output_ids"]
    require(failure or (ids and mask not in ids and eos not in ids[:-1] and
                         (len(ids) == cap or ids[-1] == eos)), "Invalid final delivery")
    special = set(tok.all_special_ids) | {mask, eos}
    return dict(**result, failure=failure, N=sum(t not in special for t in ids),
                correct=False if failure else bool(score(tok.decode(ids, skip_special_tokens=True),
                                                       task)["correct"]), rng=rng)


def qualify_physical(handle):
    import torch
    from .llada_open32_cuda import CudaBackend
    from .llada_open32_probe import _causality, _physical

    model, tok, mask = (handle[k] for k in ("model", "tok", "mask_id"))
    tokens = list(dict.fromkeys(tok.encode("The quick brown fox crosses the bridge.",
                                         add_special_tokens=False)))
    a, b, *_ = [t for t in tokens if t not in set(tok.all_special_ids)]
    prompt = (tokens*B)[:B]
    _causality(model, prompt, a, b)

    @torch.inference_mode()
    def f(change, successor_id):
        bank = CudaBackend(model, 3*B)
        bank.project(tuple(range(B)), prompt, set(range(B)), B)
        bank.project(tuple(range(B, 2*B)), [a]*B,
                     set(range(2*B)), 2*B)
        if change is not None:
            for _, value in bank.bank.buffers:
                value[..., change, :].fill_(17.)
        tail = tuple(range(2*B, 3*B))
        e, x = bank.project(tail, [mask]*(B-1)+[successor_id], set(range(3*B))-{B}, 3*B)
        _physical(e, B)
        head = tuple(range(B, 2*B))
        e, y = bank.project(head, [a]*B, set(range(2*B)), 2*B)
        _physical(e, B)
        return x, y

    base, head = f(None, mask)
    dirty, _ = f(B, mask)
    legal, _ = f(B+1, mask)
    future, repeated_head = f(None, b)
    require(torch.equal(base, dirty) and not torch.equal(base, legal)
            and not torch.equal(base[:, :1], future[:, :1]) and torch.equal(head, repeated_head),
            "Full-width OPEN dirty or same-shape head/successor causality")
    return dict(full_shape=B, mixed_shape=3, masked_dirty_exact=True, legal_parent_effect=True,
                successor_in_block_effect=True, successor_invisible_to_head=True)


def summarize(cases):
    out = {}
    for name, selected in (("original30", cases[:30]), ("new60", cases[30:]), ("all90", cases)):
        result = {"n": len(selected), "exposed": sum(c["exposed"] for c in selected)}
        for arm in ("S", "L"):
            reports = [c["arms"][arm] for c in selected]
            keys = ("correct", "N", "F", "Q", "ordinary_F", "ordinary_Q", "early_OPEN_F",
                    "boundary_OPEN_F", "ordinary_tail_Q", "discarded_tail_Q", "prefill_Q")
            totals = {k: sum(r[k] for r in reports) for k in keys}
            totals.update(macro_TPF=mean(r["N"]/r["F"] for r in reports),
                          pooled_TE=totals["N"]/totals["Q"],
                          promoted=sum(len(r["promoted"]) for r in reports),
                          discarded=sum(len(r["discarded"]) for r in reports),
                          failures=Counter(r["failure"] for r in reports if r["failure"]),
                          ordinary_prefix_Q=sum(len(e["prefix"]) for r in reports for e in r["trace"]))
            result[arm] = totals
        result.update(rescued=[c["index"] for c in selected if c["arms"]["L"]["correct"]
                               and not c["arms"]["S"]["correct"]],
                      lost=[c["index"] for c in selected if c["arms"]["S"]["correct"]
                            and not c["arms"]["L"]["correct"]])
        out[name] = result
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--v5-stack", type=Path, required=True)
    p.add_argument("--frozen-p", type=Path, required=True)
    p.add_argument("--samples", type=Path, required=True)
    p.add_argument("--reference", type=Path)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--preflight", action="store_true")
    args = p.parse_args()
    law = freeze(args.frozen_p, FROZEN_P_SHA)
    require(sha256(args.samples.read_bytes()).hexdigest() == SAMPLES_SHA, "Wrong frozen samples")
    old = read(args.v5_stack)["stack"]
    require(old["protocol"] == "llada21-tail-open32-v5-no-E" and old["p"] == [1,8]
            and old["m2t"] == .85 and old["t2t"] == .50, "Wrong v5 source registration")
    old_files = {n: sha256((ROOT/n).read_bytes()).hexdigest() for n in REQUIRED_SOURCE}
    require(old_files == old["files"], "Source drift versus measured small-Q v5")
    from bdlm_serving.methods.t2t import llada_ordinary_plan
    parent_names = ("bdlm_serving/methods/t2t/llada_ordinary_plan.py",
                    "bdlm_serving/methods/t2t/llada_ordinary_request.py")
    extra = {n: sha256((ROOT/n).read_bytes()).hexdigest() for n in parent_names}
    source = dict(**old_files, **extra, **{str(Path(__file__).relative_to(ROOT)):
                                         sha256(Path(__file__).read_bytes()).hexdigest()})
    emit("preflight", protocol=PROTOCOL, source=digest(source), files=source,
         q=B, p=[law.num, law.den], threshold=[.85,.50], samples=SAMPLES_SHA,
         frozen_p=FROZEN_P_SHA)
    if args.preflight:
        return

    require(args.checkpoint and args.reference and os.environ.get("CUDA_VISIBLE_DEVICES") == A1,
            "Requires separately guarded A1")
    import torch
    from bdlm_serving.evaluation.frozen90 import load_tasks
    from experiments.t2t.serving_slots import shared_llada_worker as worker

    require(torch.cuda.device_count() == 1 and
            str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix("gpu-")
            == A1.lower().removeprefix("gpu-"), "Not the registered A1 card")
    handle = worker.load(args.checkpoint)
    args.q = B
    stack = stack_identity(handle, args, law)
    require(all(stack[k] == old[k] for k in ("checkpoint", "weights", "scorer", "torch",
                                            "transformers", "cuda")), "Measured v5 stack drift")
    stack.update(protocol=PROTOCOL, source=digest(source), files=source, cap=CAP)
    tasks = load_tasks(args.samples)
    require([t["index"] for t in tasks] == list(range(90)), "Frozen case identities")

    def run(i):
        task = tasks[i]
        ref = read(args.reference/f"{i:02d}-native32.json")
        require(ref["index"] == i and ref["generation_cap"] == CAP, "Wrong prompt reference")
        prompt, _ = worker.canonical_prompt(handle["tok"], task, ref["prompt_ids"])
        # At Q=B a sampling call fits one complete valid span, so the lower
        # budget ranking is dormant. Bind the independent parent explicitly to
        # v5 order and prove that both parent selectors return the same call.
        original = llada_ordinary_plan.ordinary_call

        def registered(q, b, blocks, **kw):
            a = original(q, b, blocks, **kw)
            result = original(q, b, blocks, **dict(kw, frontier_width=0))
            require(a == result, "The Q=B parent changed when using v5 address order")
            return result

        with patch.object(llada_ordinary_plan, "ordinary_call", registered):
            parent = complete_report(handle, task, prompt, CAP, "parent", law)
        s = complete_report(handle, task, prompt, CAP, "S", law)
        parent_gate(parent, s, len(prompt))
        require(parent["rng"] == s["rng"], "S changed the parent RNG trajectory")
        l = complete_report(handle, task, prompt, CAP, "L", law)
        exposed = pair_gate(s, l)
        return dict(index=i, dataset=task["dataset"], task_id=task["task_id"], seed=task["seed"],
                    origin=len(prompt), input_sha256=digest(prompt), exposed=exposed,
                    same_device_parent_sha256=digest(parent), arms={"S": s, "L": l})

    probe = qualify_physical(handle)
    emit("physical_gate", **probe)
    for i in (1, 0, 2, 3, 4, 5):
        witness = run(i)
        l = witness["arms"]["L"]
        tails = [e for e in l["trace"] if e.get("open", {}).get("kind") == "tail"]
        if witness["exposed"] and not l["failure"] and any(
                e["updates"] and e["open"]["block_start"] in l["promoted"] for e in tails):
            break
        emit("qualification_ineligible", index=i, tail_opens=len(tails), promoted=len(l["promoted"]))
    else:
        raise RuntimeError("No real billed, sampled and promoted tail witness; no formal launch")
    qualification = digest(dict(stack=stack, probe=probe, case=witness))
    emit("qualification", sha256=qualification, stack=stack, probe=probe, case=witness)
    cases = []
    hashes = {}
    for i in range(90):
        row = run(i)
        cases.append(row)
        hashes[i] = digest(row)
        emit("case", qualification_sha256=qualification, case_sha256=hashes[i], **row)
    emit("complete", qualification_sha256=qualification, cases=hashes, cohorts=summarize(cases))


if __name__ == "__main__":
    main()
