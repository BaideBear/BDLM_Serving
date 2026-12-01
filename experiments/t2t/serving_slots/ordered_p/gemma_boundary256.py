"""Gemma Q=B=256 v5 boundary-only D: one independent 32-row OPEN at a block boundary.

The S mother is the frozen ``gemma_v5_b256`` point (``dense_stop_joint_verified_eos``,
``p=1/4``, ``Q=B=256``).  ``L`` already opens the successor after the 1/4 tail
state.  This module adds the complementary attribution arm ``D``:

* trigger only when an ordinary S step has just committed the head and the next
  head is a full cold block;
* execute exactly one independent 32-row decoder call on that head's first 32
  rows, sample all 32 rows, and charge the call;
* never open the successor, never rebuild, never borrow ordinary Q seats;
* otherwise run the stock S step unchanged.

No threshold or ratio is searched.  The frozen S receipts are replayed before
the first boundary open; zero-boundary requests reuse the sealed S row exactly.
CPU-only contracts live here; the A3 runner is ``gemma_boundary256_run``.
"""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
import sys
from statistics import mean
from unittest.mock import patch

from .gemma_v5_b256 import (
    B, Q, NUM, DEN, CLOSE, PROFILE, EOS, V5Error, need, digest,
    expected_positions, audit_step,
)
from .gemma_v5_b256_l import (
    OPEN, _Boundary, _sig, _absolute, _l_row, load_s, cohort,
)

PROTOCOL = "gemma-v5-b256-boundary-d-v1"
COMPACT_SCHEMA = "gemma-v5-b256-boundary-d-compact-v1"
SEALED_SCHEMA = "gemma-v5-b256-boundary-d-sealed-v1"
OPEN_ROUTE = "open32"
QUALIFY = (7, 13, 25, 33, 55, 71)
A3_UUID = "GPU-94c61e79-d80b-cae2-d85f-6bd2a2c99a1c"

DEPENDENCIES = (
    "experiments/t2t/serving_slots/ordered_p/gemma_boundary256.py",
    "experiments/t2t/serving_slots/ordered_p/gemma_boundary256_run.py",
    "experiments/t2t/serving_slots/ordered_p/gemma_boundary256_seal.py",
    "experiments/t2t/serving_slots/ordered_p/gemma_v5_b256.py",
    "experiments/t2t/serving_slots/ordered_p/gemma_v5_b256_l.py",
    "experiments/t2t/serving_slots/gemma_fixed_dual.py",
    "experiments/t2t/serving_slots/gemma_unified_audit.py",
    "experiments/t2t/serving_slots/gemma_wave_kv.py",
    "experiments/t2t/serving_slots/gemma_strict_eval.py",
    "experiments/t2t/serving_slots/mask_pair_gemma.py",
    "experiments/t2t/serving_slots/ordered_p/gemma_stock_open_parent_lqual.py",
    "bdlm_serving/methods/t2t/serving_profiles.py",
    "bdlm_serving/methods/t2t/budget_family.py",
    "bdlm_serving/runtime/diffusiongemma.py",
    "bdlm_serving/evaluation/frozen90.py",
    "bdlm_serving/evaluation/scoring.py",
)


def file_sha(path):
    h = sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def boundary_opportunities(steps):
    """Number of committed head boundaries followed by at least one more step.

    A boundary open is only legal when the new head is a full cold block and
    the request is still ready.  The S tape records the commit on the event
    whose ``ordinal`` is the block that just ended; the next event starts the
    new head.  A final commit with no following step is not an opportunity.
    """
    return sum(1 for i, e in enumerate(steps)
               if e.get("encoded") and i + 1 < len(steps))


def source_manifest(root):
    root = Path(root)
    return {name: file_sha(root / name) for name in DEPENDENCIES}


def audit_case_d(row):
    """Audit one D receipt: stock S steps plus boundary-only 32-row opens."""
    i = row["index"]
    need(type(i) is int and 0 <= i < 90, "case index outside the frozen 90")
    need(tuple(row["p"]) == (NUM, DEN) and row["q"] == Q, "not the frozen p=1/4, Q=256 point")
    need(row["close"] is CLOSE, "partial-close optimization must be off")
    origin = row["origin"]
    need(type(origin) is int and origin > 0, "missing prefill origin")
    steps = row["steps"]
    need(isinstance(steps, list) and steps, "empty generation tape")
    ordinal, cursor = 0, 0
    ordinary_F = open_F = verify_D = 0
    opened = []
    for tick, event in enumerate(steps):
        need(event["tick"] == tick, "step clock changed")
        if event.get("route") == OPEN_ROUTE:
            need(event.get("open_kind") == "boundary", "D executed a non-boundary OPEN")
            need(event["ordinal"] == ordinal, "boundary OPEN changed the head ordinal")
            base = origin + B * ordinal
            need(event["positions"] == list(range(base, base + OPEN)),
                 "boundary OPEN is not the first 32 rows of the current head")
            need(event["q"] == event["decoder_Q"] == OPEN and event["decoder_F"] == 1,
                 "boundary OPEN is not exactly one 32-row decoder call")
            need(event["encoder_F"] == event["encoder_Q"] == 0 and not event["encoded"],
                 "boundary OPEN charged an encoder or committed")
            part, = event["parts"]
            need(part["ordinal"] == ordinal and part["phase"] == "sample"
                 and part["rows"] == list(range(OPEN))
                 and part["sampled"] == list(range(OPEN)),
                 "boundary OPEN did not sample exactly the cold head prefix")
            need(part["age_after"] == part["age_before"] + 1,
                 "boundary OPEN did not advance exactly one sampler clock")
            need(cursor == 0, "boundary OPEN after terminal verification began")
            need(tick > 0 and steps[tick - 1].get("encoded")
                 and steps[tick - 1]["ordinal"] == ordinal - 1,
                 "boundary OPEN did not follow a real head commit")
            need(base not in opened, "duplicate boundary OPEN")
            opened.append(base)
            open_F += 1
            continue
        need(event.get("route") in ("dense_single", "dense_head_debt", "verify", "verify_paid"),
             f"unexpected D route {event.get('route')!r}")
        need(event["ordinal"] == ordinal, "stock step changed the head ordinal")
        need(event["positions"] == expected_positions(origin, ordinal),
             "stock step is not the full absolute head")
        cursor = audit_step(event, ordinal=ordinal, cursor=cursor)
        ordinary_F += 1
        verify_D += int(event["route"] in ("verify", "verify_paid"))
        if event["encoded"]:
            ordinal += 1
            cursor = 0
    need(ordinal == row["encoder_F"], "encoder bill does not match block epochs")
    need(len(steps) == row["decoder_F"], "decoder bill does not match the tape")
    need(row["decoder_F"] == ordinary_F + open_F, "ordinary/open decoder F mismatch")
    need(row["decoder_Q"] == Q * ordinary_F + OPEN * open_F, "decoder Q has padding or wrong OPEN width")
    need(row["encoder_Q"] == B * row["encoder_F"], "encoder Q has padding")
    need(row["F"] == row["decoder_F"] + row["encoder_F"], "total F mismatch")
    need(row["open_F"] == open_F and row["open_Q"] == OPEN * open_F,
         "open ledger does not match the tape")
    need(row["rebuild_F"] == row["rebuild_Q"] == 0, "D must not rebuild")
    need(row["opened"] == opened and row["promoted"] == row["discarded"] == [],
         "D lifecycle differs from boundary opens")
    need(row["verify_D"] == verify_D, "verify count mismatch")
    return dict(index=i, steps=len(steps), decoder_F=row["decoder_F"],
                encoder_F=row["encoder_F"], decoder_Q=row["decoder_Q"],
                open_F=open_F, open_Q=OPEN * open_F, verify_D=verify_D,
                padding_Q=0)


def audit_panel_d(rows):
    need(sorted(r["index"] for r in rows) == list(range(90)), "panel is not the frozen 90")
    checks = [audit_case_d(r) for r in rows]
    cohorts = {
        "all90": cohort(rows),
        "original30": cohort(rows[:30]),
        "new60": cohort(rows[30:]),
        "gsm8k": cohort([r for r in rows if r["dataset"] == "gsm8k"]),
        "math500": cohort([r for r in rows if r["dataset"] == "math500"]),
        "humaneval": cohort([r for r in rows if r["dataset"] == "humaneval"]),
    }
    for name in ("gsm8k", "math500", "humaneval"):
        need(cohorts[name]["cases"] == 30, f"wrong {name} cohort")
    need(sum(c["decoder_F"] for c in checks) == cohorts["all90"]["decoder_F"],
         "per-case tape total disagrees with the bill")
    need(sum(c["open_F"] for c in checks) == cohorts["all90"]["open_F"],
         "per-case open total disagrees with the cohort")
    return dict(schema=COMPACT_SCHEMA, q=Q, b=B, p=list((NUM, DEN)),
                close=CLOSE, profile=PROFILE, open_rows=OPEN,
                cohorts=cohorts, per_case=checks)


class BoundaryPolicy:
    """One 32-row boundary open per committed head; otherwise stock S."""

    def __init__(self, req):
        from experiments.t2t.serving_slots.gemma_fixed_dual import Canvas

        self.req, self.Canvas = req, Canvas
        self.stock_step = req.step
        self.stock_apply = req._apply
        self.stock_commit = req._commit
        self.native_apply = type(req)._apply.__get__(req)
        self.opened: set[int] = set()
        self.pending = True  # transfer happened immediately after a head commit
        self.boundary_events: list[dict] = []

    def _open(self):
        req = self.req
        need(req.status == "ready" and req.tail is None, "boundary OPEN needs a live head-only request")
        a = self.Canvas(req.ordinal, req.rows, req.sampler)
        base = req.origin + B * a.ordinal
        need(not a.rows.initialized and not a.rows.accepted and not a.rows.dirty,
             "boundary OPEN is not a full cold head")
        need(base not in self.opened, "duplicate boundary OPEN")
        pos = tuple(range(base, base + OPEN))
        before = (int(a.sampler.age), len(a.rows.initialized), len(a.rows.accepted))
        event = self.native_apply([a], pos, pos, (), pos, Q, "sparse")
        after = (int(a.sampler.age), len(a.rows.initialized), len(a.rows.accepted))
        part, = event["parts"]
        need(event["q"] == event["decoder_Q"] == OPEN
             and event["decoder_F"] == 1 and event["encoder_F"] == event["encoder_Q"] == 0
             and event["positions"] == list(pos) and not event["encoded"]
             and event["ordinal"] == a.ordinal,
             "boundary OPEN physical receipt is not one 32-row decoder call")
        need(part["ordinal"] == a.ordinal and part["phase"] == "sample"
             and part["rows"] == list(range(OPEN))
             and part["sampled"] == list(range(OPEN))
             and part["age_before"] == before[0]
             and part["age_after"] == before[0] + 1,
             "boundary OPEN did not sample exactly the cold head prefix")
        event.update(route=OPEN_ROUTE, phase="open32", open_kind="boundary",
                     opened=base, head_start=base, grant=OPEN,
                     head_Q=OPEN, tail_Q=0, sampled_absolute=list(pos),
                     head_sampler_age_before=before[0], head_sampler_age_after=after[0],
                     head_initialized_before=before[1], head_initialized_after=after[1],
                     head_accepted_before=before[2], head_accepted_after=after[2],
                     commit_len=0, eos_stop=False)
        self.opened.add(base)
        self.boundary_events.append(event)
        self.pending = False
        return event

    def step(self, q=Q):
        req = self.req
        need(q == Q and __debug__ and req.tail is None,
             "boundary D expects the fixed Q=B head-only planner")
        if self.pending:
            return self._open()
        before = req.ordinal
        event = self.stock_step(q)
        if (req.status == "ready" and req.ordinal > before
                and not req.rows.initialized and not req.rows.accepted and not req.rows.dirty):
            self.pending = True
        return event

    def commit(self):
        return self.stock_commit()

    def apply(self, states, pos, sampled, prefix, cold, offer, route):
        return self.stock_apply(states, pos, sampled, prefix, cold, offer, route)


def stock_boundary_d(model, data, task):
    """Replay S until the first committed head whose successor head is cold."""
    from bdlm_serving.methods.t2t import serving_profiles
    from bdlm_serving.methods.t2t.budget_family import Law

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
        step = handle.step

        def observed(q):
            nonlocal transfer
            before = handle._request.ordinal
            event = step(q)
            prefix.append(event)
            req = handle._request
            if (req.status == "ready" and req.ordinal > before
                    and not req.rows.initialized and not req.rows.accepted and not req.rows.dirty):
                transfer = True
                raise _Boundary()
            return event

        handle.step = observed
        return handle

    try:
        with patch.object(serving_profiles, "open_strict_gemma", instrument):
            h = instrument(model, data, seed=task["seed"], initial_offer=Q,
                           profile=PROFILE)
            while h.status == "ready":
                h.step(Q)
    except _Boundary:
        need(transfer and handle is not None and handle.status == "ready",
             "stock boundary damaged the handle")
        return handle, prefix
    finally:
        if handle is not None:
            del handle.step
    return None, prefix


def treatment(model, proc, data, task, s_row):
    """Run boundary D from the same S state; return one compact row or None."""
    import torch
    from bdlm_serving.evaluation import scoring
    from bdlm_serving.runtime.diffusiongemma import observe
    from experiments.t2t.serving_slots.gemma_strict_eval import encoder_tape
    from experiments.t2t.serving_slots.gemma_unified_audit import projectors
    from experiments.t2t.serving_slots.mask_pair_gemma import input_digest

    need(input_digest(data) == s_row["input_sha"], "D prompt/input changed")
    torch.manual_seed(task["seed"])
    with torch.inference_mode(), observe(model) as physical, \
            projectors(model) as (sites, positions), encoder_tape(model) as encoder:
        h, events = stock_boundary_d(model, data, task)
        prefix = len(events)
        need([_sig(e) for e in events] == s_row["tape"][:prefix]
             and positions == s_row["projections"][:prefix],
             "D diverged from the sealed S prefix before the boundary OPEN")
        if h is None:
            return None  # no committed boundary; the S receipt is the D result
        req = h._request
        policy = BoundaryPolicy(req)
        with ExitStack() as stack:
            stack.enter_context(patch.object(req, "step", policy.step))
            stack.enter_context(patch.object(req, "_apply", policy.apply))
            stack.enter_context(patch.object(req, "_commit", policy.commit))
            while h.status == "ready":
                need(len(events) < 4096, "D failed to terminate")
                e = h.step(Q)
                width = e["decoder_Q"]
                need(e["tick"] == len(events) and e["offer"] == Q
                     and 0 < width <= Q and e["decoder_F"] == 1
                     and e["history_Q"] == width == len(e["positions"])
                     and e["encoder_F"] == int(e["encoded"])
                     and e["encoder_Q"] == B * e["encoder_F"],
                     "D ledger differs from the S geometry")
                events.append(e)
            ids = list(h.result())
        need(not any(e.get("route") == "rebuild" for e in events[prefix:]),
             "D performed a rebuild")
        need(ids and (ids[-1] in req.eos or len(ids) == req.max_new_tokens),
             "invalid D stopping or EOS")
        need(all(e["route"] in ("dense_single", "dense_head_debt", "verify",
                                "verify_paid", OPEN_ROUTE) for e in events),
             "unexpected D route")
        need(all(e["offer"] == Q and e["decoder_Q"] == Q for e in events
                 if e["route"] in ("dense_single", "dense_head_debt", "verify", "verify_paid")),
             "ordinary D row is not the full head")
        special = set(proc.tokenizer.all_special_ids) | set(EOS) | {
            model.generation_config.pad_token_id}
        n = sum(t not in special for t in ids)
        correct = bool(scoring.score(proc.tokenizer.decode(ids, skip_special_tokens=True),
                                     task)["correct"])
        row = _l_row(task, s_row, ids=ids, opened=policy.opened,
                     promoted=set(), discarded=set(), prefix_F=prefix,
                     trace=events, physical=physical, positions=positions,
                     encoder=encoder, sites=sites, correct=correct, n=n)
        row.update(p=[NUM, DEN], q=Q, close=CLOSE, steps=events)
        audit_case_d(row)
        return row


def register(s_log, samples, checkpoint, scan, root, out=None, *,
             scorer_tmp="/dev/shm/gemma-boundary256-tmp"):
    """Compute the frozen registration.  CPU only."""
    s = load_s(s_log)
    manifest = source_manifest(root)
    doc = dict(
        schema=PROTOCOL,
        status="registered",
        model="gemma",
        q=Q, b=B, p=[NUM, DEN], close=CLOSE, profile=PROFILE,
        open_rows=OPEN, boundary_only=True, threshold_search=False,
        a3_uuid=A3_UUID,
        samples_sha256=file_sha(samples),
        s_log_sha256=file_sha(s_log),
        checkpoint=str(checkpoint),
        scorer_tmp=scorer_tmp,
        qualify=list(QUALIFY),
        cases=90,
        boundary_opportunities={str(i): boundary_opportunities(s[i]["steps"]) for i in range(90)},
        source=manifest,
        equivalent_scan=scan,
    )
    if out is not None:
        Path(out).write_text(json.dumps(doc, sort_keys=True, separators=(",", ":"),
                                        allow_nan=False) + "\n")
    return doc


def verify_registration(doc, root, s_log, samples):
    need(doc.get("schema") == PROTOCOL and doc.get("status") == "registered",
         "not a boundary-D registration")
    need(doc.get("boundary_only") is True and doc.get("threshold_search") is False,
         "registration relaxed the boundary-only or no-search contract")
    need((doc.get("q"), doc.get("b"), tuple(doc.get("p", ())), doc.get("close"))
         == (Q, B, (NUM, DEN), CLOSE), "registration changed the frozen S point")
    need(doc.get("open_rows") == OPEN and doc.get("a3_uuid") == A3_UUID,
         "registration changed the 32-row grant or A3")
    need(file_sha(samples) == doc["samples_sha256"], "samples digest changed")
    need(file_sha(s_log) == doc["s_log_sha256"], "S receipt digest changed")
    need(source_manifest(root) == doc["source"], "source manifest changed")
    need(doc.get("qualify") == list(QUALIFY), "qualification panel changed")
    need(isinstance(doc.get("scorer_tmp"), str)
         and doc["scorer_tmp"].startswith("/dev/shm/")
         and doc["scorer_tmp"] != "/dev/shm",
         "registration did not bind a traversable /dev/shm scorer parent")
    scan = doc.get("equivalent_scan") or {}
    need(scan.get("none_found") is True, "an equivalent D result was not ruled out")
    return doc


def emit(kind, **fields):
    print(json.dumps(dict(kind=kind, **fields), separators=(",", ":"),
                     allow_nan=False), flush=True)


def _reuse(s_row):
    row = dict(s_row)
    row.update(ids_sha=s_row["ids_sha"], open_F=0, open_Q=0,
               rebuild_F=0, rebuild_Q=0, prefix_F=len(s_row["steps"]),
               opened=[], promoted=[], discarded=[], ids_equal=True)
    return row


def reuse_row(s_row):
    """The exact sealed S row, audited under the D tape contract."""
    row = _reuse(s_row)
    row.update(p=[NUM, DEN], q=Q, close=CLOSE, steps=s_row["steps"])
    audit_case_d(row)
    return row


def emit_case(row, kind="case"):
    emit(kind, **{k: row[k] for k in (
        "index", "seed", "dataset", "task_id", "input_sha", "ids_sha",
        "correct", "N", "F", "decoder_F", "encoder_F", "decoder_Q",
        "encoder_Q", "verify_D", "open_F", "open_Q", "rebuild_F",
        "rebuild_Q", "prefix_F", "opened", "promoted", "discarded",
        "ids_equal")})


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=("check", "register"))
    ap.add_argument("--s-log", type=Path, required=True)
    ap.add_argument("--samples", type=Path)
    ap.add_argument("--checkpoint", type=Path)
    ap.add_argument("--scan-json", type=Path)
    ap.add_argument("--scorer-tmp", default="/dev/shm/gemma-boundary256-tmp")
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    s = load_s(a.s_log)
    if a.mode == "check":
        opp = {i: boundary_opportunities(s[i]["steps"]) for i in s}
        emit("check", cases=len(s), q=Q, b=B, p=[NUM, DEN], open_rows=OPEN,
             boundary_only=True, cases_with_opportunity=sum(v > 0 for v in opp.values()),
             qualify=[[i, opp[i]] for i in QUALIFY])
        return 0
    need(a.samples and a.checkpoint and a.scan_json, "register needs samples, checkpoint and scan")
    scan = json.loads(a.scan_json.read_text())
    doc = register(a.s_log, a.samples, a.checkpoint, scan, a.root, a.out,
                   scorer_tmp=a.scorer_tmp)
    emit("registered", registration=digest(doc), cases=doc["cases"],
         cases_with_opportunity=sum(v > 0 for v in doc["boundary_opportunities"].values()),
         source=doc["source"], out=str(a.out) if a.out else None)
    return 0


if __name__ == "__main__":
    sys.exit(main())
