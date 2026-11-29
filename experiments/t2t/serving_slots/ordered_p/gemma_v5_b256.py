"""Unified fixed-budget Q=B point: the frozen small-tier S recursion at 256.

Pure contracts and audits only. No torch, CUDA, model or sampler import lives
here, so this module is importable on CPU and from the frozen-90 gate.

The small-tier Gemma S mother is the no-early-open request with a right-edge
clean-prefix share.  The selected share for the fixed-budget study is p=1/4.
At Q=B=256 the frozen row planner's native-span rule applies: one physical call
may cover the whole active head (``select_active_rows`` uses
``allow_native = q >= b``).  The S request therefore projects every 256 head
rows, samples every row, and still writes back only dirty rows.  It is *not*
the stored native-argmax parent: the sampler, SC state, terminal EOS check and
KV epoch are the small-tier request's own, and a terminal verify call is part
of the S protocol.
"""

from __future__ import annotations

from collections import Counter
from hashlib import sha256
import json
from statistics import mean

B = 256
Q = 256
NUM, DEN = 1, 4
P = (NUM, DEN)
CLOSE = False
CAP = 2048
EOS = (1, 50, 106)
PROFILE = "dense_stop_joint_verified_eos"
ROUTES_SAMPLE = ("dense_single", "dense_head_debt")
ROUTES_VERIFY = ("verify", "verify_paid")


class V5Error(RuntimeError):
    """Fail closed; never relabel an old native or a sparse parent."""


def need(ok, reason):
    if not ok:
        raise V5Error(reason)


def digest(obj):
    return sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"),
                             allow_nan=False).encode()).hexdigest()


def expected_positions(origin, ordinal):
    base = origin + B * ordinal
    return list(range(base, base + B))


def frozen_share(q=Q, b=B):
    """The frozen planner's share at this offer, ``min(q/b, 1/4)``."""
    need(0 < q <= 2 * b, "offer outside the planner domain")
    return min(q / b, NUM / DEN)


def covers_full_block(q=Q, b=B):
    """The frozen selector's native-span condition at the physical block."""
    return q >= b


def audit_step(event, *, ordinal, cursor):
    """Verify one physical S step on a full Q=B head.

    Returns the updated sentence cursor.  ``cursor`` is the number of terminal
    rows already verified in the current head; it resets after an encoder
    commit.  At Q=B a terminal sweep always covers the remaining 256-cursor
    rows, so a partial sweep is rejected as padding.
    """
    route = event["route"]
    need(event["decoder_F"] == 1, "decoder call must be one forward")
    need(event["decoder_Q"] == event["q"] == len(event["positions"]),
         "physical Q must equal selected rows (no padding)")
    need(event["q"] == Q, "Q=B point changed its physical width")
    need(event["encoder_F"] in (0, 1) and event["encoder_Q"] == B * event["encoder_F"],
         "encoder bill is not one full block")
    need(len(set(event["positions"])) == len(event["positions"]) == Q,
         "positions are not 256 unique rows")
    need(len(event["parts"]) == 1 and event["parts"][0]["ordinal"] == ordinal,
         "expected exactly the current head")
    part = event["parts"][0]
    local = part["rows"]
    need(local == list(range(Q)), "selected rows are not the whole head")
    need(all(type(i) is int and 0 <= i < B for i in
             (*part["sampled"], *part["dirty_before"], *part["dirty_after"],
              *part["admitted"], *part["revoked"], *part["input_changed"])),
         "row index outside the physical block")
    rows, sampled = set(local), set(part["sampled"])
    owe = set(part["dirty_before"])
    writes = set(part["admitted"]) | set(part["revoked"]) | set(part["input_changed"])
    need(writes <= sampled <= rows, "writeback or sampling outside the selected rows")
    need(set(part["dirty_after"]) == (owe - rows) | writes,
         "partial dirty writeback lifecycle changed")
    need(part["age_after"] == part["age_before"] + bool(sampled),
         "sampler clock advanced on a drain/verify")

    if route in ROUTES_SAMPLE:
        need(part["phase"] == "sample", "sample route with non-sample phase")
        need(sampled == rows, "full head was not sampled")
        need(cursor == 0, "sampled a head after terminal verification began")
    elif route in ROUTES_VERIFY:
        need(part["phase"] == "verify", "verify route with non-verify phase")
        need(not sampled and not writes, "terminal verification sampled or wrote")
        need(cursor == 0, "terminal sweep started after a partial sweep")
        cursor = Q
    else:
        raise V5Error(f"unexpected Q=B route {route!r}")
    return cursor


def audit_case(row):
    """Audit one compact Q=B S receipt and return its per-case counters."""
    i = row["index"]
    need(type(i) is int and 0 <= i < 90, "case index outside the frozen 90")
    need(tuple(row["p"]) == P and row["q"] == Q, "not the frozen p=1/4, Q=256 point")
    need(row["close"] is CLOSE, "partial-close optimization must be off")
    origin = row["origin"]
    need(type(origin) is int and origin > 0, "missing prefill origin")
    steps = row["steps"]
    need(isinstance(steps, list) and steps, "empty generation tape")
    ordinal, cursor, verify_d = 0, 0, 0
    route_counts = Counter()
    for tick, event in enumerate(steps):
        need(event["tick"] == tick and event["ordinal"] == ordinal,
             "step clock or block ordinal changed")
        need(event["positions"] == expected_positions(origin, ordinal),
             "positions are not the full absolute head (padding or wrong epoch)")
        need(event.get("opened") in (None,) and event.get("promoted") in (None,),
             "the S point opened or promoted a successor")
        cursor = audit_step(event, ordinal=ordinal, cursor=cursor)
        route_counts[event["route"]] += 1
        verify_d += int(event["route"] in ROUTES_VERIFY)
        if event["encoded"]:
            need(event["route"] in ROUTES_VERIFY and cursor == Q,
                 "encoder commit did not follow a full terminal sweep")
            ordinal += 1
            cursor = 0
    need(ordinal == row["encoder_F"], "encoder bill does not match block epochs")
    need(len(steps) == row["decoder_F"], "decoder bill does not match the tape")
    need(row["decoder_Q"] == Q * row["decoder_F"], "decoder Q has padding")
    need(row["encoder_Q"] == B * row["encoder_F"], "encoder Q has padding")
    need(row["F"] == row["decoder_F"] + row["encoder_F"], "total F mismatch")
    need(row["verify_D"] == verify_d, "verify count mismatch")
    need(sum(route_counts.values()) == len(steps), "route count mismatch")
    return dict(index=i, steps=len(steps), decoder_F=row["decoder_F"],
                encoder_F=row["encoder_F"], decoder_Q=row["decoder_Q"],
                verify_D=verify_d, padding_Q=0, routes=dict(route_counts))


def cohort(rows):
    correct = sum(bool(r["correct"]) for r in rows)
    tpf = mean(r["N"] / r["F"] for r in rows)
    te = sum(r["N"] for r in rows) / sum(r["decoder_Q"] for r in rows)
    return dict(cases=len(rows), correct=correct, macro_TPF=tpf, pooled_TE=te,
                N=sum(r["N"] for r in rows), F=sum(r["F"] for r in rows),
                decoder_F=sum(r["decoder_F"] for r in rows),
                encoder_F=sum(r["encoder_F"] for r in rows),
                decoder_Q=sum(r["decoder_Q"] for r in rows),
                encoder_Q=sum(r["encoder_Q"] for r in rows),
                verify_D=sum(r["verify_D"] for r in rows))


def audit_panel(rows):
    """Audit exactly the frozen 90 and return cohorts plus a compact roll-up."""
    need(sorted(r["index"] for r in rows) == list(range(90)), "panel is not the frozen 90")
    checks = [audit_case(r) for r in rows]
    cohorts = {
        "all90": cohort(rows),
        "original30": cohort([r for r in rows if r["index"] < 30]),
        "new60": cohort([r for r in rows if r["index"] >= 30]),
    }
    for name in ("gsm8k", "math500", "humaneval"):
        group = [r for r in rows if r["dataset"] == name]
        need(len(group) == 30, f"wrong {name} cohort")
        cohorts[name] = cohort(group)
    need(sum(c["steps"] for c in checks) == cohorts["all90"]["decoder_F"],
         "per-case tape total disagrees with the bill")
    return dict(schema="gemma-v5-b256-s-recursion-v1", q=Q, b=B, p=list(P),
                close=CLOSE, profile=PROFILE, cohorts=cohorts,
                per_case=checks)


def audit_physical(events, *, origin, decoder_F, encoder_F, decoder_Q):
    """Reconcile the runtime meter with a compact case bill."""
    need(events and events[0] == ("encoder", origin), "missing prefill meter")
    dec = [q for phase, q in events[1:] if phase == "decoder"]
    enc = [q for phase, q in events[1:] if phase == "encoder"]
    need(len(dec) == decoder_F and sum(dec) == decoder_Q, "decoder meter mismatch")
    need(len(enc) == encoder_F and all(q == B for q in enc), "encoder meter mismatch")
    need(decoder_Q == Q * decoder_F, "decoder Q is not a whole number of heads")
    return dict(decoder_F=len(dec), decoder_Q=sum(dec),
                encoder_F=len(enc), encoder_Q=B * len(enc))


def compare_native(rows, native):
    """Classify the exact difference between this S point and an old native 90."""
    old = {r["index"]: r for r in native}
    need(sorted(old) == list(range(90)), "old native panel is not 90")
    same = Counter()
    flips = []
    diffs = []
    for r in rows:
        h = old[r["index"]]
        token = dict(
            input=h.get("input_sha") == r.get("input_sha"),
            task=h.get("task_id") == r.get("task_id"),
            seed=h.get("seed") == r.get("seed"),
            ids=h.get("ids_sha") == r.get("ids_sha"),
            F=h.get("F") == r.get("F"),
            correct=h.get("correct") == r.get("correct"),
        )
        for key, ok in token.items():
            same[key] += int(ok)
        if not all(token[k] for k in ("input", "task", "seed")):
            raise V5Error(f"panel identity differs at {r['index']}")
        changed = sorted(k for k, ok in token.items() if not ok)
        if changed:
            diffs.append(dict(index=r["index"], dataset=r.get("dataset"), fields=changed))
        if token["correct"] is False:
            flips.append(dict(index=r["index"], dataset=r.get("dataset"),
                              old=h.get("correct"), s=r.get("correct")))
    return dict(cases=90, same=dict(same), changed=diffs, score_changes=flips)


def compact(rows, panel, *, sources=None):
    """Small, integration-ready metadata; never the public matrix."""
    return dict(
        schema="gemma-v5-b256-compact-v1",
        q=Q, b=B, block_share=list(P), close=CLOSE, profile=PROFILE,
        scope="frozen small-tier S recursion at Q=B, not the native-argmax parent",
        sources=sources or {},
        cohorts=panel["cohorts"],
        rows=[dict(index=r["index"], seed=r["seed"], dataset=r["dataset"],
                   task_id=r["task_id"], input_sha=r["input_sha"],
                   ids_sha=r["ids_sha"], correct=r["correct"], N=r["N"],
                   F=r["F"], decoder_F=r["decoder_F"], encoder_F=r["encoder_F"],
                   decoder_Q=r["decoder_Q"], encoder_Q=r["encoder_Q"],
                   verify_D=r["verify_D"], origin=r["origin"])
              for r in sorted(rows, key=lambda x: x["index"])],
    )
