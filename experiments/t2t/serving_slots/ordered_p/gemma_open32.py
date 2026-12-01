"""DiffusionGemma OPEN32: S (no open) vs L (tail open), D boundary attribution.

This is the Gemma B256 counterpart of ``llada_open32``.  The controller owns
only the OPEN32 decision and the independent 32-row grant; projection, the
48-step selected-row sampler, KV, encoder epochs and commit stay in the
existing Gemma request stack.

Arms
----
``S``  never opens.  This is the control and the only arm allowed while the
       clean-prefix share ``p`` is being searched.
``L``  tail-open: after an ordinary forward ends with
       ``0 < 4 * unresolved <= B`` (the 1/4 tail state), the next independent
       call may open the first 32 rows of the next physical block.  A boundary
       open at a fresh block is also legal, exactly as in ``llada_open32``.
``D``  boundary attribution only.  It uses the same 32-row grant at the
       ordinary boundary and never at the tail.  It is an extra attribution
       arm; it cannot replace ``S`` in the primary contrast.

Frozen ``p``
------------
``p`` is the ordered clean-prefix share ``Law(num, den)`` in
``((0,1), (1,8), (1,4), (3,8))``.  ``S`` and ``L`` must use exactly the same
frozen ``p``; the paired audit rejects any digest mismatch.  The p search is
``S``-only: ``run_p_search`` refuses any other arm, and a p-search tape that
contains an OPEN event is a hard failure (``E_P_SEARCH_OPEN``).

Partial commit (C)
------------------
Gemma does **not** support a partial commit.  ``SelectedRowSampler.commit()``
returns only a fully sealed B-row block, and ``StrictRequest._commit`` publishes
that whole block.  ``gemma_partial_close`` only extends ordered *verification* to
128 rows; the commit itself is still all-or-nothing.  Therefore OPEN32 is a
partial **open** of 32 cold rows, never a partial commit.  The GPU probe checks
that no commit publishes ``0 < n < B`` rows unless EOS truncates the final
block, and it separately attempts a partial ``sampler.commit()`` and requires
the specific "Incomplete terminal sweep" failure.

No dense reference
------------------
The probe never runs a dense B-row reference and never compares against a dense
replay.  Correctness is established from physical receipts: every projection
width equals the paid row count, the OPEN call is exactly 32 rows, the head is
untouched by a tail open, and the pre-open trace of ``L`` equals ``S``.

Failure codes
-------------
``E_P_MISMATCH``            S and L do not use the same frozen p.
``E_ARM_MISMATCH``          a tape is audited under the wrong arm.
``E_S_OPENED``              the S control opened a block.
``E_D_TAIL_OPEN``           D performed a tail open.
``E_OPEN_OFFER``            an OPEN grant was not 32 rows.
``E_OPEN_AT``               a tail signal fired outside the 1/4 tail state.
``E_NEXT_CALL_WIDTH``       the independent call after t was not 32 rows.
``E_HEAD_AGE_CHANGED``      a tail open advanced the head sampler clock.
``E_HEAD_ROWS_CHANGED``     a tail open changed head residency/acceptance.
``E_DENSE_WIDTH``           an OPEN-window projection exceeded its paid rows.
``E_PARTIAL_COMMIT``        a commit published ``0 < n < B`` rows.
``E_PRE_OPEN_DIVERGENCE``   L diverged from S before the first OPEN.
``E_P_SEARCH_OPEN``         the p search ran an open block.
``E_D_AS_CONTROL``          D was used as the S control.
``E_TAPE_MISMATCH``         planner rows and physical positions disagree.

Commands
--------
CPU interface check (no model, no GPU, no card):
  ../venv/bin/python -m experiments.t2t.serving_slots.ordered_p.gemma_open32 check

GPU probe (the caller owns the device; this module never sets
``CUDA_VISIBLE_DEVICES`` and refuses CPU):
  ../venv/bin/python -u -m experiments.t2t.serving_slots.ordered_p.gemma_open32_cuda \
    probe --checkpoint "$DG_CHECKPOINT" --samples "$DATA/samples.json" \
    --index 0 --p 1/4 --q 32

  ../venv/bin/python -u -m experiments.t2t.serving_slots.ordered_p.gemma_open32_cuda \
    partial-commit --checkpoint "$DG_CHECKPOINT" --samples "$DATA/samples.json" \
    --index 0 --p 1/4 --q 32

Formal paired S/L (optional D) run path, with a frozen S-only p registration:
  ../venv/bin/python -u -m experiments.t2t.serving_slots.ordered_p.gemma_open32_run \
    probe --checkpoint "$DG_CHECKPOINT" --q 32 --p 1/4 --out "$OUT/probe.json"

  ../venv/bin/python -u -m experiments.t2t.serving_slots.ordered_p.gemma_open32_run \
    formal --checkpoint "$DG_CHECKPOINT" --q 32 --frozen-p "$OUT/frozen-p.json" \
    --frozen-p-sha256 "$SHA" --qualification "$OUT/probe.json" \
    --samples "$DATA/samples.json" --indices 0 10 20 --out "$OUT/formal"
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import sys

from bdlm_serving.methods.t2t.budget_family import choose


B = 256
OPEN_ROWS = 32
OFFERS = (32, 64, 128)
SHARES = ((0, 1), (1, 8), (1, 4), (3, 8))
ARMS = ("S", "D", "L")
PRIMARY = ("S", "L")
FULL = frozenset(range(B))

FAILURES = (
    "E_P_MISMATCH", "E_ARM_MISMATCH", "E_S_OPENED", "E_D_TAIL_OPEN",
    "E_OPEN_OFFER", "E_OPEN_AT", "E_NEXT_CALL_WIDTH", "E_HEAD_AGE_CHANGED",
    "E_HEAD_ROWS_CHANGED", "E_DENSE_WIDTH", "E_PARTIAL_COMMIT",
    "E_PRE_OPEN_DIVERGENCE", "E_P_SEARCH_OPEN", "E_D_AS_CONTROL",
    "E_TAPE_MISMATCH",
)


class Open32Error(RuntimeError):
    """A named OPEN32 invariant failure."""

    def __init__(self, code, detail=""):
        super().__init__(f"{code}: {detail}" if detail else code)
        self.code, self.detail = code, detail


@dataclass(frozen=True)
class P:
    """The frozen ordered clean-prefix share."""

    num: int
    den: int

    def __post_init__(self):
        if (self.num, self.den) not in SHARES:
            raise ValueError(f"Expected a registered p in {SHARES}, got {self.num}/{self.den}")

    @property
    def law(self):
        from bdlm_serving.methods.t2t.budget_family import Law

        return Law(self.num, self.den)

    def digest(self):
        return hashlib.sha256(f"{self.num}/{self.den}".encode()).hexdigest()[:16]

    def __str__(self):
        return f"{self.num}/{self.den}"

    @classmethod
    def parse(cls, text):
        num, den = str(text).split("/")
        return cls(int(num), int(den))


@dataclass(frozen=True)
class OpenToken:
    """One legal independent 32-row OPEN grant."""

    kind: str          # "tail" or "boundary"
    block_start: int
    parent_start: int
    parent_version: int
    after_F: int


def tail_ready(head_masks, head_size=B, *, eos_in_head=False, cold_full_next=False):
    """The 1/4 tail state: 0 < unresolved <= floor(valid_span/4)."""
    return 0 < 4 * head_masks <= head_size and not eos_in_head and bool(cold_full_next)


def boundary_ready(head_advanced, cold_full_new_head):
    """D uses the same grant only at an ordinary boundary."""
    return bool(head_advanced and cold_full_new_head)


def open_rejection(token, *, arm, head_start, head_masks, head_size=B, opened=(),
                   done=False, eos_in_head=False, grant=OPEN_ROWS, tail_exists=False,
                   cold_full=False, version=0, tick=0):
    """Return a rejection reason, or None when the OPEN may execute."""
    if arm not in ARMS:
        raise ValueError(f"Unknown OPEN32 arm: {arm}")
    if arm == "S" or (token.kind == "tail" and arm != "L"):
        return "ineligible_arm"
    if token.block_start in opened:
        return "duplicate"
    if (token.parent_version != version or token.after_F != tick
            or token.parent_start + B != token.block_start):
        return "expired"
    if done or eos_in_head:
        return "eos"
    if grant != OPEN_ROWS:
        return "short_grant"
    if token.kind == "tail":
        if token.parent_start != head_start:
            return "expired"
        if not 0 < 4 * head_masks <= head_size:
            return "expired"
        if tail_exists:
            return "expired"
    elif token.kind != "boundary" or token.block_start != head_start:
        return "expired"
    if token.kind == "boundary" and tail_exists:
        return "expired"
    if not cold_full:
        return "not_full_cold_block"
    return None


def _sampled_ids(states, event):
    """Token IDs after the call for every sampled row, in physical order."""
    out = []
    for canvas, part in zip(states, event["parts"]):
        rows = part["sampled"]
        if not rows:
            continue
        ids = canvas.sampler.ids
        if hasattr(ids, "detach"):
            out.extend(int(ids[0, r]) for r in rows)
        else:
            out.extend(int(ids[r]) for r in rows)
    return out


class Open32Mixin:
    """OPEN32 decision layer over the existing Gemma request stack.

    The base class must provide ``_apply``, ``_spawn``, ``_head_canvas``,
    ``_clean_prefix`` and ``_no_accepted_eos``.  The production base is
    ``AblationRequest``; CPU tests use a fake base and set
    ``verify_projections = False``.
    """

    def _open32_init(self, *, arm, p, open_q):
        if arm not in ARMS:
            raise ValueError(f"Unknown OPEN32 arm: {arm}")
        if not isinstance(p, P):
            raise ValueError("Expected a frozen P")
        if type(open_q) is not int or open_q not in OFFERS:
            raise ValueError(f"Expected a Gemma ordinary offer in {OFFERS}")
        self.arm, self.p, self.open_q = arm, p, open_q
        self.pending = None
        self.opened, self.promoted, self.discarded = set(), set(), set()
        self.signals, self.records = [], []
        self.open_F = self.open_Q = self.ordinary_F = self.ordinary_Q = 0
        self.tail_opened = False

    # -- decision ---------------------------------------------------------
    def step(self, q=None):
        q = self.open_q if q is None else q
        if self.status != "ready" or type(q) is not int or q != self.open_q:
            raise ValueError("Expected a ready OPEN32 request at its fixed ordinary offer")
        try:
            if self.pending is not None:
                token, self.pending = self.pending, None
                reason = self._reject(token)
                self.signals.append(dict(event="decision", **asdict(token), grant=OPEN_ROWS,
                                         reason=reason, decision_F=self.tick + 1, arm=self.arm))
                if reason is None:
                    event = self._open_call(token)
                    self.open_F += 1
                    self.open_Q += event["q"]
                    self.records.append(event)
                    return event
            tokens_before = len(self.tokens)
            head_before, tail_before = self.ordinal, self.tail
            event = self._advance(q)
            self._after_ordinary(event, q, head_before, tail_before, tokens_before)
            self.records.append(event)
            return event
        except BaseException:
            self.status = "failed"
            raise

    def _reject(self, token):
        head_start = self.origin + B * self.ordinal
        head_masks = B - len(self.rows.accepted)
        return open_rejection(
            token, arm=self.arm, head_start=head_start, head_masks=head_masks,
            head_size=B, opened=self.opened, done=self.status == "done",
            eos_in_head=not self._no_accepted_eos(self._head_canvas()),
            grant=OPEN_ROWS, tail_exists=self.tail is not None,
            cold_full=self._cold_full(token.block_start),
            version=self.tick, tick=self.tick)

    def _head_canvas(self):
        from experiments.t2t.serving_slots.gemma_fixed_dual import Canvas

        return Canvas(self.ordinal, self.rows, self.sampler)

    def _cold_full(self, start):
        end = self.origin + self.max_new_tokens
        if start < self.origin or start + B > end or start in self.opened:
            return False
        head_start = self.origin + B * self.ordinal
        if start == head_start:
            head = self._head_canvas()
            return not head.rows.initialized and not head.rows.accepted
        if start == head_start + B:
            return self.tail is None
        return False

    def _signal(self, kind, target, parent):
        if self.pending is not None or self.arm == "S":
            raise RuntimeError("Unexpected or duplicate pending OPEN")
        unresolved = B - len(self.rows.accepted) if kind == "tail" else 0
        self.pending = OpenToken(kind, target, parent, self.tick, self.tick)
        self.signals.append(dict(event="signal", kind=kind, block_start=target,
                                 parent_start=parent, parent_version=self.tick,
                                 after_F=self.tick, unresolved=unresolved, valid=B,
                                 arm=self.arm))

    def _open_call(self, token):
        if token.kind == "tail":
            if self.tail is not None:
                raise RuntimeError("Tail already exists")
            target = self._spawn()
            self.tail = target
            self.tail_opened = True
        else:
            target = self._head_canvas()
            if self.tail is not None:
                raise RuntimeError("Boundary OPEN with a parked tail")
        start = token.block_start
        pos = tuple(range(start, start + OPEN_ROWS))
        head_age = self.sampler.age
        head_init = len(self.rows.initialized)
        head_acc = len(self.rows.accepted)
        event = self._run([target], pos, set(pos), (), pos, OPEN_ROWS, "sparse")
        event.update(route="open32", phase="open32", open_kind=token.kind, opened=start,
                     head_start=self.origin + B * self.ordinal,
                     head_mask_before=B - head_acc,
                     head_sampler_age_before=head_age,
                     head_sampler_age_after=self.sampler.age,
                     head_initialized_before=head_init,
                     head_initialized_after=len(self.rows.initialized),
                     head_accepted_before=head_acc,
                     head_accepted_after=len(self.rows.accepted),
                     commit_len=0, eos_stop=False)
        if event["q"] != OPEN_ROWS or event["positions"] != list(pos):
            raise Open32Error("E_NEXT_CALL_WIDTH",
                              f"OPEN32 executed {event['q']} rows, expected {OPEN_ROWS}")
        self.opened.add(start)
        return event

    # -- ordinary execution ----------------------------------------------
    def _advance(self, q):
        head = self._head_canvas()
        base = self.origin + B * self.ordinal
        if self.rebuild:
            missing = sorted(base + i for i in head.rows.initialized
                             if base + i not in self.bank.live)
            return self._run([head], missing[:q], (), (), (), q, "rebuild")
        if head.rows.status == "incomplete":
            raise RuntimeError("Denoising clock exhausted before covering the head canvas")
        if head.sampler.phase != "sample" or not head.can_sample:
            return self._terminal(q, head, base)
        return self._ordinary(q, head, base)

    def _ordinary(self, q, head, base):
        self.tail_opened = self.tail_opened and self.tail is not None
        head_debt = {base + i for i in head.rows.dirty}
        head_masks = {base + i for i in FULL - head.rows.accepted}
        head_cold = {base + i for i in FULL - head.rows.initialized}
        head_prefix = self._clean_prefix(head, FULL - head.rows.accepted, base)
        head_plan = choose(q, B, head_debt, head_masks, head_prefix, law=self.law, cold=head_cold)
        pos = list(head_plan.rows)
        sample = [] if head_plan.drain_only else [
            p for p in (head_plan.cold or head_plan.rows) if base <= p < base + B]
        prefix = list(head_plan.prefix)
        cold = list(head_plan.cold)
        room = q - len(pos)
        tail = self.tail
        tail_debt = set()
        if room and tail is not None and self.tail_opened and not self._eos_in_head(head):
            tail_base = base + B
            tail_debt = {tail_base + i for i in tail.rows.dirty}
            tail_masks = {tail_base + i for i in FULL - tail.rows.accepted}
            tail_cold = {tail_base + i for i in FULL - tail.rows.initialized}
            tail_prefix = self._clean_prefix(tail, FULL - tail.rows.accepted, tail_base)
            tail_plan = choose(room, B, tail_debt, tail_masks, tail_prefix,
                               law=self.law, cold=tail_cold)
            pos.extend(tail_plan.rows)
            sample.extend(() if tail_plan.drain_only else
                          [p for p in (tail_plan.cold or tail_plan.rows)
                           if tail_base <= p < tail_base + B])
            prefix.extend(tail_plan.prefix)
            cold.extend(tail_plan.cold)
        pos, sample = tuple(sorted(pos)), tuple(sorted(sample))
        if (not 0 < len(pos) <= q or pos != tuple(sorted(set(pos)))
                or not set(sorted(head_debt)[:q]).issubset(pos)):
            raise RuntimeError("Unpaid writes, invalid positions or physical width")
        states = [head] + ([tail] if tail is not None and self.tail_opened else [])
        return self._run(states, pos, sample, prefix, cold, q,
                         "sparse" if sample else "drain")

    def _terminal(self, q, head, base):
        debt = {base + i for i in head.rows.dirty}
        if debt:
            return self._run([head], sorted(debt)[:q], (), (), (), q, "drain")
        return self._run([head], range(base + self.cursor, base + min(B, self.cursor + q)),
                         (), (), (), q, "verify")

    def _eos_in_head(self, head):
        return not self._no_accepted_eos(head)

    def _run(self, states, positions, sampled, prefix, cold, q, route):
        pos = tuple(positions)
        if not 0 < len(pos) <= q or pos != tuple(sorted(set(pos))):
            raise RuntimeError("Invalid physical rows")
        if getattr(self, "verify_projections", True):
            from experiments.t2t.serving_slots.gemma_unified_audit import projectors

            with projectors(self.model) as (widths, positions_seen):
                event = self._apply(states, pos, set(sampled), tuple(prefix),
                                    tuple(cold), q, route)
            if (positions_seen != [list(pos)] or len(widths) != 85
                    or any(w != [len(pos)] for w in widths.values())):
                raise Open32Error("E_TAPE_MISMATCH",
                                  "physical projection differs from the paid rows")
            event["projection_widths"] = {f"{layer}:{name}": list(w)
                                          for (layer, name), w in widths.items()}
        else:
            event = self._apply(states, pos, set(sampled), tuple(prefix),
                                tuple(cold), q, route)
        event.update(sampled_absolute=[
                        self.origin + B * part["ordinal"] + i
                        for part in event["parts"] for i in part["sampled"]],
                    sampled_ids=_sampled_ids(states, event),
                    written_absolute=sorted({
                        self.origin + B * part["ordinal"] + i
                        for part in event["parts"]
                        for key in ("input_changed", "admitted", "revoked")
                        for i in part[key]}))
        return event

    def _after_ordinary(self, event, q, head_before, tail_before, tokens_before):
        self.ordinary_F += 1
        self.ordinary_Q += event["q"]
        event["commit_len"] = len(self.tokens) - tokens_before
        event["eos_stop"] = self.status == "done" and event["commit_len"] < B
        if self.status == "done":
            if tail_before is not None:
                self.discarded.add(self.origin + B * tail_before.ordinal)
            return
        if self.arm == "S":
            return
        head_start = self.origin + B * self.ordinal
        if self.ordinal != head_before:
            if tail_before is not None and tail_before.ordinal == self.ordinal:
                self.promoted.add(head_start)
            if boundary_ready(True, self._cold_full(head_start)):
                self._signal("boundary", head_start, head_start - B)
        elif (self.arm == "L" and event["sampled_absolute"]
              and tail_ready(B - len(self.rows.accepted), B,
                             eos_in_head=self._eos_in_head(self._head_canvas()),
                             cold_full_next=self._cold_full(head_start + B))):
            self._signal("tail", head_start + B, head_start)

    # -- report -----------------------------------------------------------
    def report(self):
        if self.status not in ("done", "failed"):
            raise ValueError("Cannot report an unfinished request")
        output = list(self.tokens) if self.status == "done" else []
        opens = [e for e in self.records if e.get("route") == "open32"]
        ordinary = [e for e in self.records if e.get("route") != "open32"]
        return dict(arm=self.arm, p=str(self.p), p_sha=self.p.digest(), q=self.open_q,
                    status=self.status, output_ids=output, F=len(self.records),
                    Q=sum(e["q"] for e in self.records),
                    ordinary_F=len(ordinary), ordinary_Q=sum(e["q"] for e in ordinary),
                    open_F=len(opens), open_Q=sum(e["q"] for e in opens),
                    max_decoder_Q=max((e["q"] for e in self.records), default=0),
                    opened=sorted(self.opened), promoted=sorted(self.promoted),
                    discarded=sorted(self.discarded), signals=self.signals,
                    trace=self.records)


def request_class():
    """Bind the mixin to the production AblationRequest (imports torch lazily)."""
    inject_stage()
    from experiments.t2t.serving_slots.gemma_fixed_dual import AblationRequest

    class Open32Request(Open32Mixin, AblationRequest):
        def __init__(self, model, data, *, arm, p, q, seed, max_new_tokens=2048):
            if arm not in ARMS or not isinstance(p, P) or type(q) is not int or q not in OFFERS:
                raise ValueError("Expected a registered arm, frozen P and Gemma ordinary offer")
            super().__init__(model, data, q=q, seed=seed, ablation="00",
                             max_new_tokens=max_new_tokens, law=p.law,
                             top_gate="off", prefix_order="right", fuse_first_verify=False)
            self._open32_init(arm=arm, p=p, open_q=q)

    return Open32Request


def inject_stage(here=None):
    """Prefer a flat staged checkout's copies of the Gemma sampler modules.

    The A800 p-only stage is a flat directory: ``gemma_fixed_dual.py``,
    ``active_coverage.py`` and ``unified_rows.py`` live beside the runner, not
    inside the repository tree.  The p-only runner injects that directory into
    the ``experiments.t2t.serving_slots`` and ``bdlm_serving.methods.t2t``
    search paths before importing.  OPEN32 must do the same to run on the same
    stack.  In the worktree this is a no-op: ``ordered_p`` contains no copy of
    those modules, so the repository versions are used.
    """
    from pathlib import Path as _Path

    here = _Path(here or __file__).resolve().parent
    import bdlm_serving.methods.t2t as methods
    import experiments.t2t.serving_slots as slots

    for package in (slots, methods):
        if str(here) not in package.__path__:
            package.__path__ = [str(here), *package.__path__]
    return here


# -- pure audit -----------------------------------------------------------
def audit_report(report, *, arm, p):
    """Audit one arm's tape.  Returns a sorted list of failure codes."""
    if arm not in ARMS:
        raise ValueError(f"Unknown OPEN32 arm: {arm}")
    failures = []
    if report["arm"] != arm:
        failures.append("E_ARM_MISMATCH")
    if report["p_sha"] != p.digest():
        failures.append("E_P_MISMATCH")
    opens = [e for e in report["trace"] if e.get("route") == "open32"]
    if arm == "S" and (opens or report["opened"]):
        failures.append("E_S_OPENED")
    if arm == "D" and any(e.get("open_kind") == "tail" for e in opens):
        failures.append("E_D_TAIL_OPEN")
    for event in opens:
        if event["q"] != OPEN_ROWS or len(event["positions"]) != OPEN_ROWS:
            failures.append("E_NEXT_CALL_WIDTH")
        if event["q"] > OPEN_ROWS:
            failures.append("E_DENSE_WIDTH")
        widths = event.get("projection_widths") or {}
        if any(max(w) > OPEN_ROWS for w in widths.values()):
            failures.append("E_DENSE_WIDTH")
        if any(w != [len(event["positions"])] for w in widths.values()):
            failures.append("E_TAPE_MISMATCH")
        if event.get("open_kind") == "tail":
            if event["head_sampler_age_before"] != event["head_sampler_age_after"]:
                failures.append("E_HEAD_AGE_CHANGED")
            if event["head_initialized_before"] != event["head_initialized_after"]:
                failures.append("E_HEAD_ROWS_CHANGED")
    for event in report["trace"]:
        if 0 < event.get("commit_len", 0) < B and not event.get("eos_stop"):
            failures.append("E_PARTIAL_COMMIT")
    for signal in report["signals"]:
        if signal.get("event") == "signal" and signal.get("kind") == "tail":
            if not 0 < 4 * signal["unresolved"] <= B:
                failures.append("E_OPEN_AT")
        if signal.get("event") == "decision" and signal.get("reason") is None:
            if signal.get("grant") != OPEN_ROWS:
                failures.append("E_OPEN_OFFER")
    return sorted(set(failures))


def audit_pair(report_s, report_l, *, p):
    """Primary S/L contrast.  Returns ``(failures, exposed)``.

    ``exposed`` is False when L never opens; that is a legitimate negative
    control and the two tapes must then agree exactly.
    """
    failures = list(audit_report(report_s, arm="S", p=p))
    failures += audit_report(report_l, arm="L", p=p)
    if report_s["p_sha"] != report_l["p_sha"]:
        failures.append("E_P_MISMATCH")
    opens = [i for i, e in enumerate(report_l["trace"]) if e.get("route") == "open32"]
    if not opens:
        if report_s["output_ids"] != report_l["output_ids"]:
            failures.append("E_PRE_OPEN_DIVERGENCE")
        return sorted(set(failures)), False
    k = opens[0]
    for a, b in zip(report_s["trace"][:k], report_l["trace"][:k]):
        if (a["positions"], a["sampled_absolute"], a.get("sampled_ids")) != (
                b["positions"], b["sampled_absolute"], b.get("sampled_ids")):
            failures.append("E_PRE_OPEN_DIVERGENCE")
            break
    first = report_l["trace"][k]
    if first["q"] != OPEN_ROWS or len(first["positions"]) != OPEN_ROWS:
        failures.append("E_NEXT_CALL_WIDTH")
    return sorted(set(failures)), True


def require_control(arm):
    """D is attribution only; it can never be used as the S control."""
    if arm != "S":
        raise Open32Error("E_D_AS_CONTROL", f"the control must be S, got {arm}")


def run_p_search(arm, p, evaluate):
    """The p search is S-only: it must never run an open block."""
    if arm != "S":
        raise Open32Error("E_P_SEARCH_OPEN",
                          f"the p search is S-only; arm {arm} is not allowed")
    if not isinstance(p, P):
        raise ValueError("Expected a frozen P")
    tape = evaluate(arm, p)
    if tape.get("open_F") or tape.get("opened"):
        raise Open32Error("E_P_SEARCH_OPEN", "the p search produced an open block")
    return tape


def check():
    """CPU-only interface report: no model, no GPU, no card, no holder."""
    here = Path(__file__).resolve()
    return dict(module=str(here), repo=str(here.parents[4]),
                model="DiffusionGemma", block=B, open_rows=OPEN_ROWS,
                offers=list(OFFERS), shares=[f"{a}/{b}" for a, b in SHARES],
                arms={arm: ("control" if arm == "S" else
                            "attribution only" if arm == "D" else "tail open")
                      for arm in ARMS},
                primary=list(PRIMARY),
                p_search="S only; an open block in a p-search tape is E_P_SEARCH_OPEN",
                partial_commit="unsupported by SelectedRowSampler.commit(); "
                               "OPEN32 is a 32-row partial open, never a partial commit",
                dense_reference="none; correctness uses physical receipts and the S/L pre-open trace",
                sources={f.name: hashlib.sha256(f.read_bytes()).hexdigest()
                         for f in sorted(here.parent.glob("gemma_open32*.py"))},
                failure_codes=list(FAILURES))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("check",))
    args = parser.parse_args(argv)
    print(json.dumps(check(), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
