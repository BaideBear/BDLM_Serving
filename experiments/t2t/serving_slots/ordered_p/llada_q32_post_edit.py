"""Q32 .85/.50 single factor: one paid post-edit on a mask-free dirty writeback.

Parent: the sealed ``llada21-v5-b32-p1of8`` S request (``.85/.50``, p=1/8,
no early OPEN, Q=32).  When the current physical head has no MASK, the parent
plans a pure dirty writeback: it projects exactly the dirty rows and samples
nothing.  The treatment adds exactly one thing:

    on the first such mask-free dirty writeback of each physical head, send
    those already-projected dirty rows to the same native sampler once.

No row, no Q, no prefix and no KV geometry is added; ``epsilon=0``.  Writes are
T2T edits (the head has no MASK) and are charged as dirty debt in the next
forward.  The factor fires at most once per physical head, so it cannot loop.
Control and treatment are the same-card pair on H4.
"""

import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from .llada_v5_b32 import B, CAP, FROZEN_P_SHA, qualify_physical, require, digest
from .llada_open32_run import ROOT, SAMPLES_SHA, freeze, stack_identity


PROTOCOL = "llada21-q32-maskfree-post-edit-v1"
PARENT_PROTOCOL = "llada21-tail-open32-v5-b32-p1of8"
H4 = "GPU-d3bdc2bc-d19d-e98f-ac79-ab9c6e887e0e"
SEALED_S = ("/data1/project_data/gx-erqw-20261123/results/ordered-mask-right-prefix-1130-v1/"
            "llada-v5-b32-A1-r3.rGG52I")
ARMS = ("control", "treatment")


def dirty_edit_trigger(*, sampled, masks, stopping, rows, dirty, fired, head_start, q):
    """True exactly on a partial mask-free dirty writeback, once per head."""
    return bool(not sampled and not masks and not stopping and rows
                and fired != head_start and len(dirty) < q and set(rows) <= set(dirty))


def is_dirty_edit(receipt):
    return bool(receipt["head_mask_count"] == 0 and receipt["sampled"]
                and list(receipt["sampled"]) == list(receipt["rows"]))


def audit_compact(case, arm, mask, q=B):
    """Replay the shared ordinary trace and prove the factor used only the projection."""
    trace, ordinary = case["trace"], case["ordinary"]
    require(len(trace) == len(ordinary) == case["F"] and case["F"] > 0, "F/record chain")
    require(case["Q"] == sum(e["q"] for e in trace), "Q sum")
    dirty, fired = set(), set()
    edits = []
    for i, (e, o) in enumerate(zip(trace, ordinary), 1):
        rows, sampled = set(e["rows"]), set(e["sampled"])
        n = e["q"]
        require(0 < n <= q and n == len(rows) == e["actual_q"]
                and e["layer_physical_q"] == [n] * 20, f"physical width #{i}")
        require(sampled <= rows, f"sampled outside projection #{i}")
        require(e["dirty_before"] == sorted(dirty)
                and set(e["dirty"]) == dirty & rows, f"dirty payment #{i}")
        writes = set(e["written_absolute"])
        require(writes <= sampled, f"write outside sampled #{i}")
        require(writes == set(e["admitted"]) | set(e["edited"]) | set(e["revoked"]),
                f"write ledger #{i}")
        dirty = (dirty - rows) | writes
        require(e["dirty_after"] == sorted(dirty), f"dirty chain #{i}")
        edit = is_dirty_edit(o)
        require(set(e["sampled"]) == set(o["sampled"]), f"receipt/trace sample #{i}")
        if edit:
            require(arm == "treatment", f"control sampled a mask-free writeback #{i}")
            require(o["rows"] == o["paid_dirty"] and len(o["rows"]) < q,
                    f"factor is not a partial dirty-only projection #{i}")
            require(o["head_start"] not in fired, f"second edit for head #{i}")
            require(rows == set(o["rows"]) == sampled, f"factor changed rows #{i}")
            require(not e["admitted"], f"factor admitted a MASK #{i}")
            fired.add(o["head_start"])
            edits.append(dict(F=i, head_start=o["head_start"], rows=sorted(rows),
                              edited=list(e["edited"]), revoked=list(e["revoked"]), q=n))
    return dict(edit_events=edits, heads=len(fired),
                total_edits=sum(len(x["edited"]) + len(x["revoked"]) for x in edits),
                total_edited=sum(len(x["edited"]) for x in edits),
                total_revoked=sum(len(x["revoked"]) for x in edits))


def compare(control, treatment, mask):
    """First fork must be only 'the same dirty projection now samples'."""
    xt, yt = control["trace"], treatment["trace"]
    i = next((k for k, (a, b) in enumerate(zip(xt, yt)) if a != b), None)
    if i is None:
        require(control["output_ids"] == treatment["output_ids"], "Arms diverged without a fork")
        return None
    require(xt[:i] == yt[:i], "Trajectory differs before the first fork")
    ex, ey = xt[i], yt[i]
    for k in ("q", "F", "rows", "dirty_before", "dirty", "cold", "mask",
              "prefix", "visible_kv", "layer_physical_q", "offer", "tick"):
        require(ex[k] == ey[k], "First fork changed geometry: " + k)
    xs, ys = list(ex["sampled"]), list(ey["sampled"])
    require(not xs and ys == ex["rows"] and ys == sorted(ys),
            "Fork is not the empty-to-same-projection edit")
    require(not ex["written_absolute"], "Control wrote on the fork")
    oc, ot = control["ordinary"][i], treatment["ordinary"][i]
    require(is_dirty_edit(ot) and not oc["sampled"] and ot["rows"] == ot["paid_dirty"]
            and len(ot["rows"]) < B and ot["head_start"] == oc["head_start"],
            "Fork receipt is not a partial dirty-only edit")
    require(set(ey["written_absolute"]) <= set(ys), "Factor wrote outside its projection")
    require(not ey["admitted"], "Factor admitted a MASK")
    return dict(F=i + 1, rows=ys, edited=list(ey["edited"]), revoked=list(ey["revoked"]),
                head_start=oc["head_start"])


_TREATMENT = None


def request_class():
    """The only new execution class; imports torch lazily for CPU tests."""
    global _TREATMENT
    if _TREATMENT is None:
        from bdlm_serving.methods.t2t.llada_ordinary_request import LLaDAOrdinaryRequest
        from bdlm_serving.methods.t2t.llada_ordinary_plan import select

        class DirtyEditRequest(LLaDAOrdinaryRequest):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self._dirty_edit_fired = None

            def _switch_plan(self, q):
                split = min(self.head + B, self.end)
                head, ids = self._live(max(self.head, self.origin), split)
                tail = None
                if not self.stopping and split < self.end:
                    tail, _ = self._live(split, min(split + B, self.end))
                admitted = tail is not None and self._successor == tail.start
                has_eos = bool(set(ids) & self.eos_ids)
                plan, call, opened_now = select(
                    q, head, tail, admitted=admitted, generated_eos=has_eos,
                    stopping=self.stopping, profile=self.profile,
                    previous=self._previous_acceptance, tick=len(self.records),
                    context=self.head // B)
                if opened_now:
                    self._successor = tail.start
                elif not admitted:
                    self._successor = None
                if q >= B:
                    self._switch_evidence = dict(
                        head_masks=len(head.masks), opened=admitted or opened_now,
                        tail_resident=len(tail.resident) if admitted else 0)
                if dirty_edit_trigger(sampled=call.sampled, masks=head.masks,
                                      stopping=self.stopping, rows=call.rows,
                                      dirty=self.dirty, fired=self._dirty_edit_fired,
                                      head_start=head.start, q=q):
                    call = replace(call, sampled=tuple(call.rows))
                    plan = replace(plan, drain_only=False)
                    self._dirty_edit_fired = head.start
                self._ordinary_receipt = dict(
                    rows=list(call.rows), sampled=list(call.sampled),
                    paid_dirty=list(call.paid_dirty),
                    optional_prefix=list(call.optional_prefix), full=call.full,
                    head_start=head.start, head_size=head.size,
                    head_mask_count=len(head.masks),
                    tail_start=tail.start if admitted or opened_now else None,
                    tail_size=tail.size if admitted or opened_now else None,
                    opened_now=opened_now, generated_eos=has_eos, stopping=self.stopping,
                    dirty_edit=bool(not head.masks and call.sampled
                                    and list(call.sampled) == list(call.rows)))
                if self.profile.open_signal == "last_acceptance":
                    self._ordinary_head_sampled_masks = head.masks.intersection(call.sampled)
                    self._ordinary_receipt.update(
                        head_resident=len(head.resident), tail_exists=tail is not None,
                        prior_admitted=admitted,
                        head_sampled_masks=sorted(self._ordinary_head_sampled_masks),
                        previous_acceptance=(vars(self._previous_acceptance).copy()
                                             if self._previous_acceptance is not None else None))
                phase = "dense_joint" if call.full else "sample" if call.sampled else "drain"
                return plan, call.sampled, phase, q

        _TREATMENT = DirtyEditRequest
    return _TREATMENT


def parent_report(handle, task, prompt, law, cls, arm):
    """Control/treatment request on the sealed parent geometry; audit before scoring."""
    import torch
    from bdlm_serving.evaluation.scoring import score
    from bdlm_serving.methods.t2t.llada_ordinary_request import LLaDAOrdinaryRequest, Profile
    from bdlm_serving.methods.t2t import llada_ordinary_plan

    model, tok, mask, eos = (handle[k] for k in ("model", "tok", "mask_id", "eos_id"))
    original = llada_ordinary_plan.ordinary_call

    def registered(q, b, blocks, **kw):
        a = original(q, b, blocks, **kw)
        result = original(q, b, blocks, **dict(kw, frontier_width=0))
        require(a == result, "The Q=B parent changed when using v5 address order")
        return result

    failure = None
    with torch.inference_mode(), torch.random.fork_rng(devices=[model.device.index]), \
            patch.object(llada_ordinary_plan, "ordinary_call", registered):
        torch.manual_seed(task["seed"])
        req = cls(model, torch.tensor([prompt], device=model.device),
                  mask_id=mask, eos_ids=[eos], max_new_tokens=CAP, seed=task["seed"],
                  law=law, profile=Profile(prefix=law), confidence_threshold=.85,
                  editing_threshold=.50, audit_admission=True)
        req._record_ordinary = []
        while req.status != "done":
            try:
                req.step(B)
            except RuntimeError as exc:
                if str(exc) != "No head retirement within 258 paid calls; not a valid completion":
                    raise
                failure = str(exc)
                break
    row = dict(output_ids=[] if failure else req.tokens, F=len(req.records),
               Q=sum(e["q"] for e in req.records),
               prefill_Q=req.prefill_record["physical_q"],
               trace=req.records, ordinary=req._record_ordinary, failure=failure)
    audit = audit_compact(row, arm, mask)
    require(failure or (row["output_ids"] and mask not in row["output_ids"]
                        and eos not in row["output_ids"][:-1]), "Invalid delivery")
    special = set(tok.all_special_ids) | {mask, eos}
    n = sum(t not in special for t in row["output_ids"])
    scoring = (dict(correct=False, reason="generation_failed") if failure
               else score(tok.decode(row["output_ids"], skip_special_tokens=True), task))
    return dict(row, N=n, correct=bool(scoring["correct"]), audit=audit, score=scoring)


def summarize(rows):
    out = {}
    for cohort, part in (("all90", rows), ("original30", rows[:30]), ("new60", rows[30:])):
        require(len(part) == (90 if cohort == "all90" else 30 if cohort == "original30" else 60),
                "Wrong cohort size")
        block = {"cases": len(part)}
        for arm in ARMS:
            cs = [r[arm] for r in part]
            block[arm] = dict(
                correct=sum(c["correct"] for c in cs), N=sum(c["N"] for c in cs),
                F=sum(c["F"] for c in cs), Q=sum(c["Q"] for c in cs),
                macro_TPF=sum(c["N"] / c["F"] for c in cs) / len(cs),
                decoder_TE=sum(c["N"] for c in cs) / sum(c["Q"] for c in cs),
                failures=sum(c["failure"] is not None for c in cs),
                edit_events=sum(len(c["audit"]["edit_events"]) for c in cs),
                edits=sum(c["audit"]["total_edits"] for c in cs))
        block["treatment_only"] = sum(r["treatment"]["correct"] and not r["control"]["correct"]
                                      for r in part)
        block["control_only"] = sum(r["control"]["correct"] and not r["treatment"]["correct"]
                                    for r in part)
        both = [r for r in part if r["control"]["correct"] and r["treatment"]["correct"]]
        block["both_correct"] = dict(
            cases=len(both),
            control_macro_TPF=mean(r["control"]["N"] / r["control"]["F"] for r in both),
            treatment_macro_TPF=mean(r["treatment"]["N"] / r["treatment"]["F"] for r in both),
            median_F_delta=sorted(r["treatment"]["F"] - r["control"]["F"] for r in both)[
                len(both) // 2])
        out[cohort] = block
    return out


def _emit(kind, **row):
    print(json.dumps(dict(kind=kind, **row), separators=(",", ":"), allow_nan=False), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "samples", "reference", "checkpoint", "frozen-p"):
        ap.add_argument("--" + name, type=Path, required=True)
    ap.add_argument("--preflight", action="store_true")
    a = ap.parse_args()

    law = freeze(a.frozen_p, FROZEN_P_SHA)
    require((law.num, law.den) == (1, 8), "Fixed p=1/8")
    from bdlm_serving.evaluation.frozen90 import load_tasks
    tasks = load_tasks(a.samples)
    require([t["index"] for t in tasks] == list(range(90)), "Frozen case identities")
    require(__import__("hashlib").sha256(a.samples.read_bytes()).hexdigest() == SAMPLES_SHA,
            "Wrong frozen samples")
    source = {str(p.relative_to(ROOT)): __import__("hashlib").sha256(p.read_bytes()).hexdigest()
              for p in (Path(__file__),
                        Path(__file__).with_name("llada_v5_b32.py"),
                        Path(__file__).with_name("llada_v5_b32_seal.py"))}
    registration = dict(protocol=PROTOCOL, parent=PARENT_PROTOCOL, q=B, p=[law.num, law.den],
                        m2t=.85, t2t=.50, cap=CAP, samples=SAMPLES_SHA,
                        frozen_p=FROZEN_P_SHA, card="H4", arms=list(ARMS),
                        factor="first mask-free dirty writeback samples its same projected rows once",
                        epsilon="no extra rows or Q; edits paid as debt",
                        primary_endpoints=["macro_TPF", "decoder_TE", "correct", "F", "Q",
                                           "both_correct_macro_TPF"],
                        witness_order=[1, 3, 5], sources=source)
    _emit("preflight", registration=registration)
    if a.preflight:
        return
    require(a.checkpoint and a.reference and os.environ.get("CUDA_VISIBLE_DEVICES") == H4,
            "Requires the registered H4 card")
    import torch
    from experiments.t2t.serving_slots import shared_llada_worker as worker

    require(torch.cuda.device_count() == 1 and
            str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix("gpu-")
            == H4.lower().removeprefix("gpu-"), "Not the registered H4 card")
    handle = worker.load(a.checkpoint)
    a.q = B
    stack = stack_identity(handle, a, law)
    stack.update(protocol=PROTOCOL, source=digest(source), files=source, cap=CAP)
    probe = qualify_physical(handle)
    _emit("physical_gate", checks=probe, stack=stack)

    def prompt(i):
        ref = json.loads((a.reference / f"{i:02d}-native32.json").read_bytes())
        require(ref["index"] == i and ref["generation_cap"] == CAP, "Wrong prompt reference")
        return worker.canonical_prompt(handle["tok"], tasks[i], ref["prompt_ids"])[0]

    control_cls = None
    treat_cls = request_class()
    from bdlm_serving.methods.t2t.llada_ordinary_request import LLaDAOrdinaryRequest
    control_cls = LLaDAOrdinaryRequest
    pilot = []
    for i in (1, 3, 5):
        p = prompt(i)
        pair = {}
        for arm in (("control", "treatment") if i % 2 == 0 else ("treatment", "control")):
            cls = control_cls if arm == "control" else treat_cls
            pair[arm] = parent_report(handle, tasks[i], p, law, cls, arm)
        fork = compare(pair["control"], pair["treatment"], handle["mask_id"])
        require(fork is not None, f"Pilot case {i} had no mask-free writeback exposure")
        pilot.append(dict(index=i, fork=fork))
        _emit("pilot", index=i, fork=fork)
    require(any(x["fork"]["edited"] or x["fork"]["revoked"] for x in pilot), "No real post-edit on the pilot")

    hashes = []
    for i in range(90):
        p = prompt(i)
        raw = {}
        for arm in (("control", "treatment") if i % 2 == 0 else ("treatment", "control")):
            cls = control_cls if arm == "control" else treat_cls
            raw[arm] = parent_report(handle, tasks[i], p, law, cls, arm)
        fork = compare(raw["control"], raw["treatment"], handle["mask_id"])
        row = dict(index=i, dataset=tasks[i]["dataset"], task_id=tasks[i]["task_id"],
                   seed=tasks[i]["seed"], origin=len(p), fork=fork,
                   control=raw["control"], treatment=raw["treatment"])
        path = a.out / f"{i:02d}.json"
        path.write_text(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
        hashes.append(__import__("hashlib").sha256(path.read_bytes()).hexdigest())
        print(f"PAIR {i} fork={fork is not None} edits={len(fork['edited'])+len(fork['revoked']) if fork else 0}",
              flush=True)
    rows = [json.loads((a.out / f"{i:02d}.json").read_bytes()) for i in range(90)]
    (a.out / "complete.json").write_text(
        json.dumps(dict(files=hashes, summary=summarize(rows)), sort_keys=True,
                   allow_nan=False) + "\n")
    _emit("complete", cases=hashes, summary=summarize(rows))


if __name__ == "__main__":
    main()
