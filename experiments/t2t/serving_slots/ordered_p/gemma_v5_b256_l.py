"""Same-mother Q=B L: the frozen S request plus one independent OPEN32.

At Q=B the ordinary call already projects every 256 head rows, so L can never
borrow an unused ordinary seat.  Every OPEN is therefore a *separate* 32-row
physical call on the cold successor prefix, followed by a paid 32-row rebuild
after the head commits.  The S side of every pair is the sealed Q=B S receipt;
this module never recomputes the full S panel.

No native parent, no dense reference and no per-case special casing.
"""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
import sys
from unittest.mock import patch

from .gemma_v5_b256 import (
    B, Q, NUM, DEN, CLOSE, PROFILE, EOS, V5Error, need, digest,
)

OPEN = 32
QUALIFY = (66, 19, 16, 51, 67, 61)


class _Boundary(BaseException):
    """Intentional hand-off from the stock S replay to the L policy."""


def _sig(event):
    part, = event["parts"]
    return digest(dict(
        tick=event["tick"], ordinal=event["ordinal"], offer=event["offer"],
        q=event["q"], route=event["route"], positions=event["positions"],
        encoded=event["encoded"], encoder_F=event["encoder_F"],
        encoder_Q=event["encoder_Q"], decoder_F=event["decoder_F"],
        decoder_Q=event["decoder_Q"],
        part={k: part[k] for k in (
            "ordinal", "phase", "rows", "sampled", "dirty_before", "dirty_after",
            "admitted", "revoked", "input_changed", "age_before", "age_after")},
    ))


def _absolute(req, canvas, rows):
    return sorted(req.origin + B * canvas.ordinal + i for i in rows)


def _dirty_first(dirty, missing, offer=Q):
    dirty, missing = set(dirty), set(missing)
    need(len(dirty) == len(set(dirty)) and len(missing) == len(set(missing)),
         "duplicate rebuild debt")
    need(bool(missing) and dirty <= missing and offer == Q, "invalid rebuild debt")
    return tuple(sorted((sorted(dirty) + sorted(missing - dirty))[:offer]))


def open_signal(req, event, head):
    """The frozen 1/4 tail state after a real ordinary S forward."""
    return (event is not None
            and event.get("route") in ("sparse", "dense_single", "dense_head_debt")
            and bool(event.get("sampled_absolute"))
            and event["ordinal"] == req.ordinal
            and 0 < B - len(req.rows.accepted) <= B // 4
            and not req.rebuild and req.cursor == 0
            and req._no_accepted_eos(head)
            and req.ordinal + 1 < req.max_new_tokens // B)


def _opportunities(steps):
    accepted, n = set(), 0
    for e in steps:
        p, = e["parts"]
        if e["route"] in ("dense_single", "dense_head_debt"):
            accepted = (accepted | set(p["admitted"])) - set(p["revoked"])
            if 0 < B - len(accepted) <= B // 4 and e["ordinal"] + 1 < 8:
                n += 1
        if e["encoded"]:
            accepted = set()
    return n


def load_s(log_path):
    rows = {}
    for line in Path(log_path).read_bytes().splitlines():
        if not line.startswith(b'{"kind":"case"'):
            continue
        r = json.loads(line)
        need(r["index"] not in rows, "duplicate S case")
        steps = r["steps"]
        rows[r["index"]] = dict(
            index=r["index"], seed=r["seed"], dataset=r["dataset"],
            task_id=r["task_id"], input_sha=r["input_sha"], origin=r["origin"],
            ids_sha=r["ids_sha"], correct=r["correct"], N=r["N"], F=r["F"],
            decoder_F=r["decoder_F"], encoder_F=r["encoder_F"],
            decoder_Q=r["decoder_Q"], encoder_Q=r["encoder_Q"],
            verify_D=r["verify_D"], steps=steps,
            projections=[e["positions"] for e in steps],
            tape=[_sig(e) for e in steps],
            open_opportunities=_opportunities(steps),
        )
    need(sorted(rows) == list(range(90)), "S receipt is not the frozen 90")
    return rows


class _OpenPolicy:
    """One parked cold successor; no ordinary-seat borrowing at Q=B."""

    def __init__(self, req):
        from experiments.t2t.serving_slots.gemma_fixed_dual import Canvas

        self.req, self.canvas = req, Canvas
        self.stock_step = req.step
        self.stock_apply = req._apply
        self.stock_commit = req._commit
        self.native_apply = type(req)._apply.__get__(req)
        self.rear = None
        self.opened, self.promoted, self.discarded = set(), set(), set()
        self.previous = None

    def head(self):
        req = self.req
        return self.canvas(req.ordinal, req.rows, req.sampler)

    def step(self, q=Q):
        import torch
        from .gemma_stock_open_parent_lqual import mask_tape

        req = self.req
        need(q == Q and __debug__ and req.tail is None,
             "expected fixed Q=B and a head-only planner")
        a = self.head()
        if req.rebuild:
            need(self.rear is None, "cannot open during an epoch rebuild")
            missing = set(_absolute(req, a, a.rows.initialized)) - set(req.bank.live)
            debt = _absolute(req, a, a.rows.dirty)
            pos = _dirty_first(debt, missing)
            event = self.native_apply([a], pos, (), (), (), Q, "rebuild")
            remain = sorted(set(debt) - set(pos))
            part, = event["parts"]
            need(not event["encoded"] and not part["sampled"]
                 and part["age_after"] == part["age_before"]
                 and _absolute(req, a, a.rows.dirty) == remain
                 and req.rebuild == bool(missing - set(pos)),
                 "rebuild sampled or skipped epoch debt")
            event.update(rebuild_missing=sorted(missing),
                         dirty_before_absolute=debt,
                         dirty_after_absolute=remain,
                         sampled_absolute=[], opened=None)
            return event
        if self.rear is None and open_signal(req, self.previous, a):
            c = self.rear = req._spawn()
            need(c.ordinal not in self.opened and not c.rows.initialized
                 and not c.rows.accepted and c.sampler.age == 0
                 and c.sampler.rng is not a.sampler.rng, "non-cold OPEN32")
            start = req.origin + B * c.ordinal
            pos = tuple(range(start, start + OPEN))
            rng = a.sampler.rng.get_state().clone()
            stamp = (a.sampler.age, a.rows.age, a.rows.accepted,
                     a.rows.dirty, req.cursor, len(req.tokens))
            # The head is passed only for the observer's ordinal/epoch check;
            # no head row is projected in this independent call.
            with mask_tape(req, pos) as masks:
                event = self.native_apply([a, c], pos, pos, (), pos, Q, "sparse")
            part, = event["parts"]
            need(all(masks.values()) and part["ordinal"] == c.ordinal
                 and part["sampled"] == list(range(OPEN))
                 and c.sampler.age == 1 and not event["encoded"]
                 and torch.equal(rng, a.sampler.rng.get_state())
                 and stamp == (a.sampler.age, a.rows.age, a.rows.accepted,
                               a.rows.dirty, req.cursor, len(req.tokens)),
                 "OPEN32 changed the head or failed to sample the cold tail")
            self.opened.add(c.ordinal)
            return dict(event, route="open32", opened=c.ordinal, grant=OPEN,
                        head_Q=0, tail_Q=OPEN, tail_sampled_Q=OPEN,
                        sampled_absolute=list(pos), mask_layers=len(masks))
        event = self.stock_step(q)
        self.previous = event
        if req.status == "done" and self.rear is not None:
            self.discarded.add(self.rear.ordinal)
            event["discarded"] = [self.rear.ordinal]
            self.rear = None
        return event

    def commit(self):
        req, c = self.req, self.rear
        if c is None:
            return self.stock_commit()
        old_bank = req.bank
        req.tail = c
        try:
            encoded = self.stock_commit()
        finally:
            req.tail = None
        if encoded:
            need(req.ordinal == c.ordinal and req.sampler is c.sampler
                 and req.rows is c.rows and req.rebuild
                 and req.bank is not old_bank and not req.bank.live,
                 "promotion did not invalidate old K/V and retain the tail sampler")
            self.promoted.add(c.ordinal)
        else:
            self.discarded.add(c.ordinal)
        self.rear = None
        return encoded

    def apply(self, states, pos, sampled, prefix, cold, offer, route):
        from .gemma_stock_open_parent_lqual import mask_tape

        req, tail = self.req, self.rear
        if tail is None:
            return self.stock_apply(states, pos, sampled, prefix, cold, offer, route)
        a, = states
        pos = tuple(pos)
        need(offer == Q and (route != "drain" or not sampled),
             "invalid stock head offer or drain clock")
        # Q=B leaves no residual seat, so the ordinary call is head-only and
        # must not read the parked successor.
        with mask_tape(req, pos) as masks:
            event = self.native_apply(states, pos, sampled, prefix, cold, offer, route)
        need(all(masks.values()), "head-only call could read the parked successor")
        return event


def stock_boundary(model, data, task):
    """Replay the S engine up to the first legal live OPEN signal."""
    from bdlm_serving.methods.t2t import serving_profiles
    from bdlm_serving.methods.t2t.budget_family import Law
    from experiments.t2t.serving_slots.gemma_fixed_dual import Canvas

    native_open = serving_profiles.open_strict_gemma
    handle = None
    prefix = []
    transfer = False

    def instrument(*args, **kwargs):
        nonlocal handle
        need(handle is None, "unexpected second stock handle")
        handle = native_open(*args, **kwargs)
        handle._laws = tuple(Law(NUM, DEN) if c == Q else law
                             for c, law in zip(handle.offers, handle._laws))
        step, close = handle.step, handle.close

        def observed(q):
            nonlocal transfer
            req = handle._request
            if prefix and open_signal(req, prefix[-1],
                                      Canvas(req.ordinal, req.rows, req.sampler)):
                transfer = True
                raise _Boundary()
            event = step(q)
            prefix.append(event)
            return event

        handle.step = observed
        handle.close = lambda: None if transfer else close()
        return handle

    try:
        with patch.object(serving_profiles, "open_strict_gemma", instrument):
            h = instrument(model, data, seed=task["seed"], initial_offer=Q,
                           profile=PROFILE)
            while h.status == "ready":
                h.step(Q)
    except _Boundary:
        need(transfer and handle.status == "ready", "stock boundary damaged the handle")
        return handle, prefix
    finally:
        if handle is not None:
            del handle.step, handle.close
    return None, prefix


def _l_row(task, s_row, *, ids, opened, promoted, discarded, prefix_F, trace,
           physical, positions, encoder, sites, correct, n):
    decoder_F = sum(e["decoder_F"] for e in trace)
    encoder_F = sum(e["encoder_F"] for e in trace)
    decoder_Q = sum(e["decoder_Q"] for e in trace)
    encoder_Q = sum(e["encoder_Q"] for e in trace)
    open_Q = sum(e["decoder_Q"] for e in trace if e["route"] == "open32")
    rebuild_Q = sum(e["decoder_Q"] for e in trace if e["route"] == "rebuild")
    widths = [e["decoder_Q"] for e in trace]
    expected = [("encoder", len(encoder[0][0]))]
    for e in trace:
        expected.append(("decoder", e["decoder_Q"]))
        if e["encoder_F"]:
            expected.append(("encoder", B))
    need(physical == expected
         and positions == [e["positions"] for e in trace]
         and len(sites) == 85 and all(w == widths for w in sites.values())
         and len(encoder) == encoder_F + 1,
         "L physical meter disagrees with the request")
    return dict(
        index=task["index"], seed=task["seed"], dataset=task["dataset"],
        task_id=task["task_id"], input_sha=s_row["input_sha"], origin=s_row["origin"],
        ids_sha=digest(list(ids)), correct=bool(correct), N=n,
        F=decoder_F + encoder_F, decoder_F=decoder_F, encoder_F=encoder_F,
        decoder_Q=decoder_Q, encoder_Q=encoder_Q,
        verify_D=sum(e["route"] in ("verify", "verify_paid") for e in trace),
        open_F=sum(e["route"] == "open32" for e in trace),
        open_Q=open_Q, rebuild_F=sum(e["route"] == "rebuild" for e in trace),
        rebuild_Q=rebuild_Q, prefix_F=prefix_F,
        opened=sorted(opened), promoted=sorted(promoted), discarded=sorted(discarded),
        ids_equal=digest(list(ids)) == s_row["ids_sha"],
    )


def treatment(model, proc, data, task, s_row):
    """Run L from the same S state, then return one compact L row."""
    import torch
    from bdlm_serving.evaluation import scoring
    from bdlm_serving.runtime.diffusiongemma import observe
    from experiments.t2t.serving_slots.gemma_strict_eval import encoder_tape
    from experiments.t2t.serving_slots.gemma_unified_audit import projectors
    from experiments.t2t.serving_slots.mask_pair_gemma import input_digest

    need(input_digest(data) == s_row["input_sha"], "L prompt/input changed")
    torch.manual_seed(task["seed"])
    with torch.inference_mode(), observe(model) as physical, \
            projectors(model) as (sites, positions), encoder_tape(model) as encoder:
        h, events = stock_boundary(model, data, task)
        prefix = len(events)
        need([_sig(e) for e in events] == s_row["tape"][:prefix]
             and positions == s_row["projections"][:prefix],
             "L diverged from the sealed S prefix before OPEN32")
        if h is None:
            return None  # no live OPEN; the S receipt is the L result
        req = h._request
        policy = _OpenPolicy(req)
        policy.previous = events[-1]
        with ExitStack() as stack:
            for name in ("step", "apply", "commit"):
                stack.enter_context(patch.object(
                    req, name if name == "step" else "_" + name,
                    getattr(policy, name)))
            while h.status == "ready":
                need(len(events) < 4096, "L failed to terminate")
                e = h.step(Q)
                width = e["decoder_Q"]
                need(e["tick"] == len(events) and e["offer"] == Q
                     and 0 < width <= Q and e["decoder_F"] == 1
                     and e["history_Q"] == width == len(e["positions"])
                     and e["encoder_F"] == int(e["encoded"])
                     and e["encoder_Q"] == B * e["encoder_F"],
                     "L ledger differs from the S geometry")
                events.append(e)
            ids = list(h.result())
        need(policy.rear is None
             and policy.opened == policy.promoted | policy.discarded
             and not policy.promoted & policy.discarded
             and ids and (ids[-1] in req.eos or len(ids) == req.max_new_tokens),
             "invalid L lifecycle or EOS")
        need(all(e["route"] in ("dense_single", "dense_head_debt", "verify",
                                "verify_paid", "rebuild", "open32") for e in events),
             "unexpected L route")
        need(all(e["offer"] == Q and e["decoder_Q"] == 256 for e in events
                 if e["route"] in ("dense_single", "dense_head_debt", "verify", "verify_paid")),
             "ordinary S row is not the full head")
        special = set(proc.tokenizer.all_special_ids) | set(EOS) | {
            model.generation_config.pad_token_id}
        n = sum(t not in special for t in ids)
        correct = bool(scoring.score(proc.tokenizer.decode(ids, skip_special_tokens=True),
                                     task)["correct"])
        return _l_row(task, s_row, ids=ids, opened=policy.opened,
                      promoted=policy.promoted, discarded=policy.discarded,
                      prefix_F=prefix, trace=events, physical=physical,
                      positions=positions, encoder=encoder, sites=sites,
                      correct=correct, n=n)


def cohort(rows):
    return dict(cases=len(rows), correct=sum(bool(r["correct"]) for r in rows),
                macro_TPF=mean(r["N"] / r["F"] for r in rows),
                pooled_TE=sum(r["N"] for r in rows) / sum(r["decoder_Q"] for r in rows),
                N=sum(r["N"] for r in rows), F=sum(r["F"] for r in rows),
                decoder_F=sum(r["decoder_F"] for r in rows),
                encoder_F=sum(r["encoder_F"] for r in rows),
                decoder_Q=sum(r["decoder_Q"] for r in rows),
                encoder_Q=sum(r["encoder_Q"] for r in rows),
                open_F=sum(r["open_F"] for r in rows),
                open_Q=sum(r["open_Q"] for r in rows),
                rebuild_F=sum(r["rebuild_F"] for r in rows),
                rebuild_Q=sum(r["rebuild_Q"] for r in rows))


def paired(s_rows, l_rows):
    s = {r["index"]: r for r in s_rows}
    out = []
    for l in l_rows:
        a = s[l["index"]]
        out.append(dict(index=l["index"], dataset=l["dataset"],
                        S=dict(correct=a["correct"], N=a["N"], F=a["F"],
                               decoder_Q=a["decoder_Q"]),
                        L=dict(correct=l["correct"], N=l["N"], F=l["F"],
                               decoder_Q=l["decoder_Q"]),
                        ids_equal=l["ids_equal"], opened=l["opened"],
                        promoted=l["promoted"], discarded=l["discarded"],
                        prefix_F=l["prefix_F"]))
    need(sorted(x["index"] for x in out) == list(range(90)), "pair panel is not 90")
    return out


def emit(kind, **fields):
    print(json.dumps(dict(kind=kind, **fields), separators=(",", ":"),
                     allow_nan=False), flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=("check", "preflight", "qualify", "run"))
    ap.add_argument("--s-log", type=Path)
    ap.add_argument("--checkpoint", type=Path)
    ap.add_argument("--samples", type=Path)
    a = ap.parse_args(argv)
    if a.mode == "check":
        need(a.s_log is not None and a.s_log.is_file(), "missing S receipt")
        s = load_s(a.s_log)
        opp = {i: r["open_opportunities"] for i, r in s.items()}
        emit("check", cases=len(s), q=Q, b=B, p=[NUM, DEN], open_rows=OPEN,
             close=CLOSE, profile=PROFILE,
             cases_with_opportunity=sum(v > 0 for v in opp.values()),
             qualify=[[i, opp[i]] for i in QUALIFY],
             native_parent=False, recomputes_s=False)
        return 0
    need(a.s_log and a.checkpoint and a.samples, "missing inputs")
    s = load_s(a.s_log)
    if a.mode == "preflight":
        emit("preflight", cases=len(s), q=Q, b=B, p=[NUM, DEN], open_rows=OPEN,
             qualify=list(QUALIFY), s_log_sha=sha256(a.s_log.read_bytes()).hexdigest(),
             samples_sha=sha256(a.samples.read_bytes()).hexdigest())
        return 0

    import os
    import torch
    from bdlm_serving.evaluation.frozen90 import load_tasks
    from transformers import AutoProcessor, DiffusionGemmaForBlockDiffusion

    uuid = "GPU-94c61e79-d80b-cae2-d85f-6bd2a2c99a1c"
    need(os.environ.get("CUDA_VISIBLE_DEVICES") == uuid, "must run on dedicated A3")
    need(torch.cuda.device_count() == 1, "expected one A3 GPU")
    tasks = load_tasks(a.samples)
    proc = AutoProcessor.from_pretrained(a.checkpoint, local_files_only=True)
    model = DiffusionGemmaForBlockDiffusion.from_pretrained(
        a.checkpoint, local_files_only=True, dtype=torch.bfloat16,
        attn_implementation="sdpa", experts_implementation="grouped_mm",
        device_map={"": "cuda:0"}).eval()
    panel = QUALIFY if a.mode == "qualify" else tuple(range(90))
    emit("start", mode=a.mode, gpu=uuid, pid=os.getpid(), q=Q, p=[NUM, DEN],
         open_rows=OPEN, close=CLOSE, profile=PROFILE, indices=list(panel),
         s_log_sha=sha256(a.s_log.read_bytes()).hexdigest(),
         samples_sha=sha256(a.samples.read_bytes()).hexdigest(),
         native_parent=False, recomputes_s=False)
    rows = []
    no_open = 0
    for i in panel:
        task = tasks[i]
        s_row = s[i]
        if s_row["open_opportunities"] == 0:
            # No mask-count opportunity in the sealed S tape: L is identical.
            no_open += 1
            row = dict(s_row)
            row.update(ids_sha=s_row["ids_sha"], open_F=0, open_Q=0,
                       rebuild_F=0, rebuild_Q=0, prefix_F=len(s_row["steps"]),
                       opened=[], promoted=[], discarded=[], ids_equal=True)
            rows.append(row)
            emit("case", **{k: row[k] for k in (
                "index", "seed", "dataset", "task_id", "input_sha", "ids_sha",
                "correct", "N", "F", "decoder_F", "encoder_F", "decoder_Q",
                "encoder_Q", "verify_D", "open_F", "open_Q", "rebuild_F",
                "rebuild_Q", "prefix_F", "opened", "promoted", "discarded",
                "ids_equal")})
            continue
        data = proc.apply_chat_template(
            [dict(role="user", content=task["prompt"])], tokenize=True,
            add_generation_prompt=True, return_dict=True, return_tensors="pt"
        ).to(model.device)
        row = treatment(model, proc, data, task, s_row)
        if row is None:
            no_open += 1
            row = dict(s_row)
            row.update(ids_sha=s_row["ids_sha"], open_F=0, open_Q=0,
                       rebuild_F=0, rebuild_Q=0, prefix_F=len(s_row["steps"]),
                       opened=[], promoted=[], discarded=[], ids_equal=True)
        rows.append(row)
        emit("case", **{k: row[k] for k in (
            "index", "seed", "dataset", "task_id", "input_sha", "ids_sha",
            "correct", "N", "F", "decoder_F", "encoder_F", "decoder_Q",
            "encoder_Q", "verify_D", "open_F", "open_Q", "rebuild_F",
            "rebuild_Q", "prefix_F", "opened", "promoted", "discarded",
            "ids_equal")})
    if a.mode == "run":
        need(len(rows) == 90, "formal panel is not 90")
        s_rows = [s[i] for i in range(90)]
        doc = dict(all90=cohort(rows),
                   original30=cohort(rows[:30]),
                   new60=cohort(rows[30:]),
                   gsm8k=cohort([r for r in rows if r["dataset"] == "gsm8k"]),
                   math500=cohort([r for r in rows if r["dataset"] == "math500"]),
                   humaneval=cohort([r for r in rows if r["dataset"] == "humaneval"]))
        emit("complete", cases=90, no_open=no_open, cohorts=doc,
             paired=paired(s_rows, rows), recomputes_s=False, native_parent=False)
    else:
        need(len(rows) == len(panel), "qualification incomplete")
        opened = [i for i, r in zip(panel, rows) if r["open_F"]]
        promoted = [i for i, r in zip(panel, rows) if r["promoted"]]
        rebuilt = [i for i, r in zip(panel, rows) if r["rebuild_F"]]
        need(opened and promoted and rebuilt,
             "qualification did not witness independent OPEN, promotion and rebuild")
        emit("qualified", cases=len(rows), opened=opened, promoted=promoted,
             rebuilt=rebuilt, open_F=sum(r["open_F"] for r in rows),
             open_Q=sum(r["open_Q"] for r in rows),
             rebuild_F=sum(r["rebuild_F"] for r in rows),
             rebuild_Q=sum(r["rebuild_Q"] for r in rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
