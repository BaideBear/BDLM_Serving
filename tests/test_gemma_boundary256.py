from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path

import pytest

from experiments.t2t.serving_slots.ordered_p import gemma_boundary256 as D
from experiments.t2t.serving_slots.ordered_p.gemma_v5_b256 import B, Q


ORIGIN = 48


def part(ordinal, phase, rows, sampled=(), dirty_before=(), dirty_after=(),
         age_before=0, age_after=0):
    return dict(ordinal=ordinal, phase=phase, rows=list(rows), sampled=list(sampled),
                dirty_before=list(dirty_before), dirty_after=list(dirty_after),
                admitted=[], revoked=[], input_changed=[],
                age_before=age_before, age_after=age_after)


def sample_event(ordinal, *, age_before=0, tick=0):
    base = ORIGIN + B * ordinal
    rows = list(range(base, base + B))
    return dict(tick=tick, ordinal=ordinal, offer=Q, q=B, route="dense_single",
                positions=rows, encoded=False, encoder_F=0, encoder_Q=0,
                decoder_F=1, decoder_Q=B,
                parts=[part(ordinal, "sample", range(B), range(B),
                            age_before=age_before, age_after=age_before + 1)])


def commit_event(ordinal, *, tick=0):
    base = ORIGIN + B * ordinal
    rows = list(range(base, base + B))
    return dict(tick=tick, ordinal=ordinal, offer=Q, q=B, route="verify",
                positions=rows, encoded=True, encoder_F=1, encoder_Q=B,
                decoder_F=1, decoder_Q=B,
                parts=[part(ordinal, "verify", range(B), ())])


def open_event(ordinal, *, tick=1, width=32, kind="boundary", age_before=0):
    base = ORIGIN + B * ordinal
    pos = list(range(base, base + width))
    return dict(tick=tick, ordinal=ordinal, offer=Q, q=width, route="open32",
                open_kind=kind, positions=pos, encoded=False, encoder_F=0,
                encoder_Q=0, decoder_F=1, decoder_Q=width,
                opened=base, head_start=base, grant=width,
                head_Q=width, tail_Q=0, sampled_absolute=pos,
                head_sampler_age_before=age_before,
                head_sampler_age_after=age_before + 1,
                head_initialized_before=0, head_initialized_after=width,
                head_accepted_before=0, head_accepted_after=0,
                commit_len=0, eos_stop=False,
                parts=[part(ordinal, "sample", range(width), range(width),
                            age_before=age_before, age_after=age_before + 1)])


def row(steps, *, index=0, opened=(), dataset="gsm8k"):
    opened = list(opened)
    decoder_F = sum(e["decoder_F"] for e in steps)
    encoder_F = sum(e["encoder_F"] for e in steps)
    decoder_Q = sum(e["decoder_Q"] for e in steps)
    encoder_Q = sum(e["encoder_Q"] for e in steps)
    open_F = sum(e["route"] == D.OPEN_ROUTE for e in steps)
    return dict(index=index, seed=17000 + index, dataset=dataset,
                task_id=f"{dataset}/{index}", input_sha="in",
                ids_sha="ids", origin=ORIGIN, p=[1, 4], q=Q, close=False,
                correct=True, N=10, F=decoder_F + encoder_F,
                decoder_F=decoder_F, encoder_F=encoder_F,
                decoder_Q=decoder_Q, encoder_Q=encoder_Q,
                verify_D=sum(e["route"] in ("verify", "verify_paid") for e in steps),
                open_F=open_F, open_Q=32 * open_F,
                rebuild_F=0, rebuild_Q=0, prefix_F=len(steps),
                opened=opened, promoted=[], discarded=[],
                ids_equal=True, steps=steps)


def test_boundary_opportunities_counts_commits_with_a_following_step():
    steps = [dict(encoded=False), dict(encoded=True), dict(encoded=False),
             dict(encoded=True)]
    assert D.boundary_opportunities(steps) == 1
    assert D.boundary_opportunities([dict(encoded=True)]) == 0


def test_audit_accepts_stock_s_row_and_boundary_row():
    s = row([sample_event(0)])
    D.audit_case_d(s)

    a = row([commit_event(0, tick=0), open_event(1, tick=1),
             sample_event(1, age_before=1, tick=2)],
            opened=[ORIGIN + B])
    stats = D.audit_case_d(a)
    assert stats["open_F"] == 1 and stats["open_Q"] == 32
    assert stats["decoder_F"] == 3


def test_audit_rejects_tail_open_wrong_width_and_rebuild():
    bad = row([commit_event(0, tick=0), open_event(1, tick=1, kind="tail"),
               sample_event(1, age_before=1, tick=2)], opened=[ORIGIN + B])
    with pytest.raises(Exception):
        D.audit_case_d(bad)

    bad = row([commit_event(0, tick=0), open_event(1, tick=1, width=64),
               sample_event(1, age_before=1, tick=2)], opened=[ORIGIN + B])
    with pytest.raises(Exception):
        D.audit_case_d(bad)

    bad = row([commit_event(0, tick=0), open_event(1, tick=1),
               sample_event(1, age_before=1, tick=2)], opened=[ORIGIN + B])
    bad["rebuild_F"] = 1
    with pytest.raises(Exception):
        D.audit_case_d(bad)


def test_audit_rejects_open_without_a_real_commit():
    bad = row([open_event(0, tick=0), sample_event(0, age_before=1, tick=1)],
              opened=[ORIGIN])
    with pytest.raises(Exception):
        D.audit_case_d(bad)


def test_reuse_row_is_audited_as_zero_open():
    s = row([sample_event(0)])
    reused = D.reuse_row(s)
    assert reused["open_F"] == reused["open_Q"] == 0
    assert reused["p"] == [1, 4] and reused["q"] == Q


def test_audit_panel_requires_the_full_frozen_90():
    datasets = ["gsm8k"] * 30 + ["math500"] * 30 + ["humaneval"] * 30
    rows = [row([sample_event(0)], index=i, dataset=datasets[i]) for i in range(90)]
    panel = D.audit_panel_d(rows)
    assert panel["cohorts"]["all90"]["cases"] == 90
    assert panel["cohorts"]["gsm8k"]["cases"] == 30


def test_registration_requires_a_proven_no_equivalent_scan(tmp_path):
    root = Path(__file__).resolve().parents[1]
    s_log = tmp_path / "s.log"
    samples = tmp_path / "samples.json"
    s_log.write_text("s\n")
    samples.write_text("m\n")
    doc = dict(
        schema=D.PROTOCOL, status="registered", q=Q, b=B, p=[1, 4],
        close=False, profile=D.PROFILE, open_rows=D.OPEN, boundary_only=True,
        threshold_search=False, a3_uuid=D.A3_UUID,
        samples_sha256=sha256(samples.read_bytes()).hexdigest(),
        s_log_sha256=sha256(s_log.read_bytes()).hexdigest(),
        scorer_tmp="/dev/shm/gemma-boundary256-test",
        qualify=list(D.QUALIFY), source=D.source_manifest(root),
        equivalent_scan=dict(none_found=True, dirs=[], matches=[]),
    )
    D.verify_registration(doc, root, s_log, samples)
    doc["equivalent_scan"] = dict(none_found=False, dirs=["x"], matches=["y"])
    with pytest.raises(Exception):
        D.verify_registration(doc, root, s_log, samples)
