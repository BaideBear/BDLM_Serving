"""Single-factor Q64 dense-joint test: co-sample the first paid writeback of a block.

Parent: the sealed no-secondary-fallback Q64 policy (``.85/.50``, ``p=1/8``,
two whole physical blocks in one block-causal, split-MoE forward, no separate
OPEN call).  The treatment adds exactly one thing:

    on the first dense-joint call where a physical block has no unresolved
    MASK but still has paid dirty rows, pass those resolved dirty rows
    through the same native sampler too.

The projected ``rows``, ``q``, attention/KV geometry, thresholds, admission
rule and per-block fallback are untouched.  A treatment edit is a normal
T2T write: it is charged as new dirty debt in later forwards.  The factor
fires at most once per physical block, so it cannot oscillate forever on the
same writeback.  The control arm is the parent itself.

Analysis focus is the *actual* Q/trajectory: forwards, decoder Q, head/tail
Q split, edits per paid forward, and the both-correct TPF gap.  It is not a
correctness-only or idle-slot count.

This runs on one H4 card only; the launcher proves the card identity, stops
the registered holder, and restores it from an EXIT trap.
"""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from unittest.mock import patch

from . import llada_v5_2b_run as frozen
from .llada_open32_run import freeze, stack_identity, write
from .llada_v5_2b import (
    B,
    CAP,
    FROZEN_P_SHA,
    NONCONVERGENT,
    Q,
    digest,
    require,
)


PROTOCOL = "q64-writeback-resample-v1"
H4 = "GPU-d3bdc2bc-d19d-e98f-ac79-ab9c6e887e0e"
PARENT_PROTOCOL = "q64-secondary-fallback-v1"
PARENT_SEAL = "ff2d84c6a1cb807a865fe4b21a49a1f396837df612dfa92da455122bf73b7dc3"


def writeback_rows(block, sampled, fired):
    """Dirty rows a writeback-only block newly sends to the sampler.

    Mutates ``fired`` exactly in the live path and in the audit so both
    state machines fire at most once per physical block start.
    """
    if sampled or block.start in fired:
        return ()
    rows = tuple(sorted(block.dirty))
    if rows:
        fired.add(block.start)
    return rows


def merge_block(base, extra):
    """Sorted block-local sampler positions; never reorder across blocks."""
    return tuple(sorted(set(base) | set(extra))) if extra else tuple(base)


def expected_sampled(head_start, split, ar, br, head_sampled, tail_sampled,
                     dirty, fired, resample):
    """Reconstruct the exact ordered sampler list recorded by the runner."""
    head, tail = tuple(head_sampled), tuple(tail_sampled)
    if resample:
        head_extra = tail_extra = ()
        for start, rows, taken in ((head_start, ar, head), (split, br, tail)):
            if taken or start in fired:
                continue
            extra = tuple(sorted(set(rows) & set(dirty)))
            if extra:
                fired.add(start)
                if start == head_start:
                    head_extra = extra
                else:
                    tail_extra = extra
        head, tail = merge_block(head, head_extra), merge_block(tail, tail_extra)
    return list(head) + list(tail)


class FactorRequest(frozen.FixedRequest):
    """The no-fallback parent, optionally co-sampling a first paid writeback."""

    def __init__(self, *args, resample_writeback, **kwargs):
        super().__init__(*args, **kwargs)
        self.resample_writeback = bool(resample_writeback)
        self.writeback_fired = set()

    def _step(self, grant):
        require(grant == self.q and self.pending is None, "Unexpected external grant/OPEN")
        if self.stall >= 8 * B + 2:
            raise RuntimeError(NONCONVERGENT)
        a = self.block(self.head)
        split = self.head + B
        joint = self.q == Q and split + B <= self.end and not self.eos_in(self.head)
        head = ordinary(min(self.q, B), a, self.law)
        if not joint:
            return self._call(head.rows, head.sampled, "ordinary",
                              head_rows=head.rows, prefix=head.optional_prefix)

        b = self.block(split)
        tail = ordinary(B, b, self.law)
        ar, br = tuple(range(a.start, split)), tuple(range(split, split + B))
        head_part, tail_part = head.sampled, tail.sampled
        if self.resample_writeback:
            head_part = merge_block(head_part,
                                    writeback_rows(a, head_part, self.writeback_fired))
            tail_part = merge_block(tail_part,
                                    writeback_rows(b, tail_part, self.writeback_fired))
        return self._call(ar + br, head_part + tail_part, "dense_joint",
                          head_rows=ar, tail_rows=br)


def ordinary(offer, block, law):
    from .llada_open32 import ordinary as parent_ordinary
    return parent_ordinary(offer, block, law)


def audit(report, origin, cap, mask, eos, *, offer=Q, resample_writeback=False):
    """Replay rows, visibility, writes, settlement and delivered IDs.

    Same contract as ``llada_v5_2b.audit`` except that a writeback-only
    physical block may also carry its paid dirty rows into the sampler the
    first time it appears.  New writes are never waived: an edit becomes
    dirty and must be paid by a later forward.
    """
    from bdlm_serving.methods.t2t.budget_family import Law
    from bdlm_serving.methods.t2t.unified_rows import Block

    x = [mask] * cap
    end, head = origin + cap, origin // B * B
    resident, dirty = set(range(origin)), set()
    early, promoted_all, discarded = set(), set(), set()
    retirement, output = {}, []
    stall = joint_f = joint_q = tail_q = 0
    tail_bill = {}
    fired = set()
    done = False
    trace = report["trace"]
    failure = report["failure"]
    require(type(origin) is int and origin > 0 and report["prefill_F"] == 1
            and report["prefill_Q"] == origin and report["F"] == len(trace)
            and report["rebuild_F"] == report["rebuild_Q"] == report["OPEN_F"]
            == report["OPEN_Q"] == report["early_OPEN_F"] == report["boundary_OPEN_F"] == 0
            and not report["signals"], "Prefill/F/OPEN ledger")

    def token(r):
        return x[r - origin]

    for i, e in enumerate(trace, 1):
        require(not done and stall < 8 * B + 2, "Forward after terminal state")
        lo, split = max(origin, head), head + B
        ar = list(range(lo, min(split, end)))
        joint = offer == Q and split + B <= end and eos not in map(token, ar)
        br = list(range(split, split + B)) if joint else []
        sampled, prefix = [], []
        if offer >= B:
            as_ = ar if any(token(p) == mask for p in ar) else []
            bs = br if any(token(p) == mask for p in br) else []
            head_rows = ar if joint or as_ else sorted(set(ar) & dirty)
            if joint:
                sampled = expected_sampled(lo, split, ar, br, as_, bs, dirty,
                                           fired, resample_writeback)
            else:
                sampled = as_ + bs
        else:
            h = set(ar)
            plan = ordinary(offer, Block(lo, len(h), {p for p in h if token(p) == mask},
                                         dirty & h, resident & h), Law(1, 8))
            head_rows, sampled, prefix = map(list, (plan.rows, plan.sampled,
                                                    plan.optional_prefix))
        rows = head_rows + br
        n = len(rows)
        require(0 < n <= offer and e["rows"] == rows and e["F_index"] == i and e["F"] == 1
                and e["offer"] == offer and e["head_start"] == head and e["head_rows"] == head_rows
                and e["tail_rows"] == br and e["sampled"] == sampled and e["prefix"] == prefix
                and e["phase"] == ("dense_joint" if joint else "ordinary") and "open" not in e
                and e["q"] == e["lm_head_q"] == n
                and e["layer_physical_q"] == e["layer_kv_writes"] == [n] * 20
                and e["expert_extra_calls"] == (19 if joint else 0), f"Forward geometry #{i}")
        projected = set(rows)
        clean = (resident - dirty) | projected
        visible = max(r for r in clean if r < (rows[-1] // B + 1) * B) + 1
        require(e["visible_kv"] == visible and e["masked_kv"] == sorted(set(range(visible)) - clean)
                and e["cold"] == sorted(projected - resident)
                and e["dirty_before"] == sorted(dirty) and e["dirty_paid"] == sorted(dirty & projected),
                f"Dirty/visible before #{i}")
        if joint:
            early.add(split)
            joint_f += 1
            joint_q += n
            tail_q += len(br)
            tail_bill[split] = tail_bill.get(split, 0) + len(br)
        resident |= projected
        dirty -= projected
        last_write = -1
        for r, old, value in e["updates"]:
            require(r > last_write and r in sampled and token(r) == old and old != value,
                    f"Unjustified/duplicate token write #{i}")
            x[r - origin] = value
            dirty.add(r)
            last_write = r
        retired, promoted, dropped = [], [], []
        while not done:
            stop = min(head + B, end)
            block = range(max(origin, head), stop)
            if any(p not in resident or p in dirty or token(p) == mask for p in block):
                break
            ids = [token(p) for p in block]
            retired.append(head)
            retirement[str(head)] = i
            if eos in ids or stop == end:
                output.extend(ids[:ids.index(eos) + 1] if eos in ids else ids)
                done = True
                if stop in early:
                    discarded.add(stop)
                    dropped = sorted(p for p in dirty if p >= stop)
                    dirty.difference_update(dropped)
                    resident.difference_update(range(stop, min(stop + B, end)))
            else:
                output.extend(ids)
                head = stop
                if head in early:
                    promoted.append(head)
                    promoted_all.add(head)
        require(e["retired"] == retired and e["promoted"] == promoted
                and e["discarded_debt"] == dropped and e["dirty_after"] == sorted(dirty),
                f"Settlement/retirement #{i}")
        stall = 0 if retired else stall + 1

    require((done and failure is None and report["output_ids"] == output)
            or (not done and stall == 8 * B + 2 and failure == NONCONVERGENT
                and report["output_ids"] == []), "Terminal state")
    require(report["Q"] == sum(e["q"] for e in trace) == joint_q + report["ordinary_Q"]
            and report["joint_F"] == joint_f and report["joint_Q"] == joint_q
            and report["ordinary_F"] + joint_f == report["F"]
            and report["max_decoder_Q"] == max(e["q"] for e in trace)
            and report["tail_Q"] == tail_q and report["ordinary_tail_Q"] == 0
            and report["early_resident"] == sorted(early)
            and report["promoted"] == sorted(promoted_all) and report["discarded"] == sorted(discarded)
            and report["discarded_tail_Q"] == sum(tail_bill[s] for s in discarded)
            and {str(k): v for k, v in report["retirement_F"].items()} == retirement,
            "Total decoder/tail/debt ledger")


def compare(control, treatment, mask):
    """Validate the candidate trace against the control trace.

    Returns ``None`` for a bit-identical pair, otherwise a record of the
    first structural fork and the resolved-row edits it produced.
    """
    x, y = control["case"], treatment["case"]
    require(x["origin"] == y["origin"] and x["input_sha256"] == y["input_sha256"],
            "Paired cases have different prompts")
    xt, yt = x["trace"], y["trace"]
    i = next((k for k, (a, b) in enumerate(zip(xt, yt)) if a != b), None)
    if i is None:
        require(len(xt) == len(yt) and x["output_ids"] == y["output_ids"],
                "One arm stopped early without a trace fork")
        return None
    require(xt[:i] == yt[:i], "Trajectory differs before the first trace fork")
    ex, ey = xt[i], yt[i]
    for k in ("q", "F", "F_index", "visible_kv", "layer_physical_q", "expert_extra_calls",
              "layer_kv_writes", "phase", "rows", "masked_kv", "head_start", "head_rows",
              "tail_rows", "cold", "prefix", "dirty_before", "dirty_paid"):
        require(ex[k] == ey[k], "First fork changed geometry: " + k)
    require(ex["phase"] == "dense_joint", "Treatment forked outside a dense joint call")
    xs, ys = list(ex["sampled"]), list(ey["sampled"])
    require(xs == sorted(xs) and ys == sorted(ys),
            "Sampler positions are not block-sorted")
    require(set(xs) < set(ys),
            "Treatment sampling is not a strict superset at the fork")
    added = sorted(set(ys) - set(xs))
    require(all(r in ex["rows"] for r in added) and
            all(r in ex["dirty_paid"] for r in added),
            "Newly sampled rows are not already paid dirty rows")
    head = set(ex["head_rows"])
    tail = set(ex["tail_rows"])
    for block in (head, tail):
        group = [r for r in added if r in block]
        require(not group or not (set(xs) & block),
                "Treatment sampled inside a block the control had already sampled")
    require([u for u in ey["updates"] if u[0] not in added]
            == [u for u in ex["updates"] if u[0] not in added],
            "A non-added write changed")
    extra = [u for u in ey["updates"] if u[0] in added]
    require(all(u[1] != mask and u[2] != mask for u in extra),
            "Treatment wrote a MASK on a resolved writeback row")
    return dict(F=i + 1, added=added, edits=extra, head_start=ex["head_start"],
                tail_start=ex["head_start"] + B)


def attach_identity(row, prompt):
    """Add the pairing identity used by ``compare`` before any scoring."""
    return dict(row, origin=len(prompt), input_sha256=digest(prompt))


def run_request(handle, task, prompt, law, *, resample_writeback):
    """Run one arm and audit it.  No scoring happens here."""
    import torch
    from . import llada_open32_cuda as cuda

    model = handle["model"]
    mask, eos = handle["mask_id"], handle["eos_id"]
    failure = None
    with torch.inference_mode(), torch.random.fork_rng(devices=[model.device.index]):
        torch.manual_seed(task["seed"])
        r = FactorRequest(cuda.CudaBackend(model, len(prompt) + CAP), prompt, cap=CAP,
                          law=law, mask_id=mask, eos_ids=[eos],
                          resample_writeback=resample_writeback)
        while not r.done:
            try:
                r.step()
            except RuntimeError as exc:
                if str(exc) != NONCONVERGENT:
                    raise
                failure = NONCONVERGENT
                break
        row = attach_identity(dict(r.report(), failure=failure), prompt)
    audit(row, len(prompt), CAP, mask, eos, resample_writeback=resample_writeback)
    return row


def finish_case(handle, task, prompt, row):
    """Attach task identity and score only after the arm has been audited."""
    from bdlm_serving.evaluation.scoring import score

    tok = handle["tok"]
    mask, eos = handle["mask_id"], handle["eos_id"]
    output = row["output_ids"]
    scoring = (dict(correct=False, reason="generation_failed") if row["failure"]
               else score(tok.decode(output, skip_special_tokens=True), task))
    return dict(**{k: task[k] for k in ("index", "dataset", "task_id", "seed")},
                **row, score=scoring, correct=bool(scoring["correct"]),
                N=sum(t not in set(tok.all_special_ids) | {mask, eos} for t in output))


REPORT_KEYS = ("output_ids", "F", "Q", "trace", "origin", "input_sha256", "joint_F",
               "joint_Q", "ordinary_F", "ordinary_Q", "tail_Q", "discarded_tail_Q",
               "promoted", "discarded", "failure")


def summary(rows):
    out = {}
    for cohort, part in (("all90", rows), ("original30", rows[:30]), ("new60", rows[30:])):
        require(len(part) == (90 if cohort == "all90" else 30 if cohort == "original30" else 60),
                "Wrong paired cohort size")
        block = {}
        for arm in ("control", "treatment"):
            cases = [r[arm] for r in part]
            block[arm] = dict(
                correct=sum(c["correct"] for c in cases),
                N=sum(c["N"] for c in cases),
                F=sum(c["F"] for c in cases),
                Q=sum(c["Q"] for c in cases),
                macro_TPF=sum(c["N"] / c["F"] for c in cases) / len(cases),
                decoder_TE=sum(c["N"] for c in cases) / sum(c["Q"] for c in cases),
                failures=sum(c["failure"] is not None for c in cases),
            )
        both = [r for r in part if r["control"]["correct"] and r["treatment"]["correct"]]
        block["both_correct"] = dict(
            cases=len(both),
            macro_TPF=sum(r["control"]["N"] / r["control"]["F"] for r in both) / len(both)
            if both else None,
            treatment_macro_TPF=sum(r["treatment"]["N"] / r["treatment"]["F"] for r in both) / len(both)
            if both else None,
            median_F_delta=sorted(r["treatment"]["F"] - r["control"]["F"] for r in both)[len(both)//2]
            if both else None,
        )
        block["treatment_only"] = sum(r["treatment"]["correct"] and not r["control"]["correct"]
                                      for r in part)
        block["control_only"] = sum(r["control"]["correct"] and not r["treatment"]["correct"]
                                    for r in part)
        block["treated_cases"] = sum(r["fork"] is not None for r in part)
        block["edit_cases"] = sum(bool(r["fork"] and r["fork"]["edits"]) for r in part)
        block["added_rows"] = sum(len(r["fork"]["added"]) for r in part if r["fork"])
        block["added_Q"] = block["added_rows"]
        block["control_head_Q"] = sum(sum(len(e["head_rows"]) for e in r["control"]["trace"])
                                      for r in part)
        block["control_tail_Q"] = sum(sum(len(e["tail_rows"]) for e in r["control"]["trace"])
                                      for r in part)
        out[cohort] = block
    return out


def _emit(kind, **data):
    print(json.dumps(dict(kind=kind, protocol=PROTOCOL, **data),
                     separators=(",", ":"), allow_nan=False), flush=True)


def _parent_case(archive, index):
    name = f"{index:02d}.json"
    receipt = archive / ("H4" if index % 2 else "H0") / name
    require(receipt.is_file(), f"Missing archived parent case {name}")
    return json.loads(receipt.read_bytes())["single"]["case"]


def main():
    from experiments.t2t.serving_slots import shared_llada_worker as worker
    from . import llada_open32_cuda as cuda
    from .llada_joint_fallback import instrument
    import torch

    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "samples", "reference", "checkpoint", "frozen-p",
                 "parent-stack", "archive"):
        ap.add_argument("--" + name, type=Path, required=True)
    ap.add_argument("--preflight", action="store_true")
    a = ap.parse_args()

    law = freeze(a.frozen_p, FROZEN_P_SHA)
    tasks, refs = frozen.load_inputs(a.samples, a.reference)
    parent = json.loads(a.parent_stack.read_bytes())
    require(parent.get("protocol") == PARENT_PROTOCOL and parent["stack"].get("p") == [1, 8]
            and parent["stack"].get("q") == Q
            and parent.get("gate", {}).get("status") == "pass",
            "Wrong no-second-fallback parent registration")
    sealed = (a.archive / "paired-sealed.json").read_bytes()
    require(sha256(sealed).hexdigest() == PARENT_SEAL, "Wrong parent archive seal")

    source = {str(p.relative_to(frozen.ROOT)): sha256(p.read_bytes()).hexdigest()
              for p in (Path(__file__), Path(__file__).with_name("llada_joint_fallback.py"),
                        Path(frozen.__file__), Path(frozen.__file__).with_name("llada_v5_2b.py"))}
    registration = dict(
        protocol=PROTOCOL, q=Q, p=[1, 8], m2t=.85, t2t=.50, cap=CAP,
        samples=frozen.SAMPLES_SHA, frozen_p=FROZEN_P_SHA, parent_protocol=PARENT_PROTOCOL,
        parent_seal=PARENT_SEAL, archive=str(a.archive), sources=source,
        indices=list(range(90)), card="H4", admission="eager_full_successor_eos_veto_no_open",
        sampling="parent_no_second_fallback_plus_first_paid_writeback_resample",
        primary_endpoints=["both_correct_macro_TPF", "decoder_TE", "F", "Q",
                           "head_Q", "tail_Q", "edits_per_paid_forward"],
        witness_order=[1, 3, 5])
    _emit("preflight", registration=registration)
    if a.preflight:
        return
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == H4 and torch.cuda.device_count() == 1
            and str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix("gpu-")
            == H4.lower().removeprefix("gpu-"), "Requires the registered H4 card")
    handle = worker.load(a.checkpoint)
    a.q = Q
    stack = stack_identity(handle, a, law)
    for k in ("gpu", "checkpoint", "weights", "files", "scorer", "torch", "cuda", "transformers"):
        require(stack[k] == parent["stack"][k], "H parent changed: " + k)
    physical = frozen.qualify(handle, law)
    _emit("physical_gate", checks=physical)

    prompts = [worker.canonical_prompt(handle["tok"], task, ids)[0]
               for task, ids in zip(tasks, refs, strict=True)]
    raw = cuda.CudaBackend.sample
    pilot = []
    for i in (1, 3, 5):
        pair = {}
        for arm in (("control", "treatment") if i % 2 == 0 else ("treatment", "control")):
            obs = []
            with patch.object(cuda.CudaBackend, "sample", instrument(raw, obs, True)):
                pair[arm] = dict(case=run_request(handle, tasks[i], prompts[i], law,
                                                  resample_writeback=arm == "treatment"))
        fork = compare(pair["control"], pair["treatment"], handle["mask_id"])
        old = _parent_case(a.archive, i)
        # JSON-normalize before the check: in-memory traces use tuples and
        # integer retirement keys, disk receipts use lists and strings.
        got = json.loads(json.dumps({k: pair["control"]["case"][k] for k in REPORT_KEYS}))
        require(got == {k: old[k] for k in REPORT_KEYS},
                f"Control did not reproduce archived parent case {i}")
        require(fork is not None, f"Pilot case {i} had no writeback exposure")
        pilot.append(dict(index=i, fork=fork))
        _emit("pilot", index=i, fork=fork)
    require(any(p["fork"]["edits"] for p in pilot),
            "No treatment edit on any pilot writeback; factor is inert")

    hashes = []
    for i in range(90):
        raw_pair = {}
        for arm in (("control", "treatment") if i % 2 == 0 else ("treatment", "control")):
            obs = []
            with patch.object(cuda.CudaBackend, "sample", instrument(raw, obs, True)):
                raw_pair[arm] = run_request(handle, tasks[i], prompts[i], law,
                                            resample_writeback=arm == "treatment")
        fork = compare(dict(case=raw_pair["control"]), dict(case=raw_pair["treatment"]),
                       handle["mask_id"])
        pair = {arm: finish_case(handle, tasks[i], prompts[i], raw_pair[arm])
                for arm in ("control", "treatment")}
        write(a.out / f"{i:02d}.json", dict(index=i, fork=fork, **pair))
        hashes.append(sha256((a.out / f"{i:02d}.json").read_bytes()).hexdigest())
        print(f"PAIR {i} fork={fork is not None} edits={len(fork['edits']) if fork else 0}",
              flush=True)
    rows = [json.loads((a.out / f"{i:02d}.json").read_bytes()) for i in range(90)]
    write(a.out / "complete.json", dict(files=hashes, summary=summary(rows)))
    _emit("complete", cases=hashes, summary=summary(rows))


if __name__ == "__main__":
    main()
