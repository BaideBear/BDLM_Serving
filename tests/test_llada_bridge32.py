from copy import deepcopy
import io
import json
from types import SimpleNamespace

import pytest

from experiments.t2t.serving_slots.ordered_p.llada_bridge32 import (
    Admission, B, BridgeFailure, CAP, Geometry, PARENT_FIELDS, SAMPLES_SHA,
    SUMMARY_SHA, digest, packed_visible, pair_gate, parent_gate,
)
from experiments.t2t.serving_slots.ordered_p.llada_bridge32_run import (
    PROTOCOL, account, gate_case, merge_receipts, summarize,
)

MASK, EOS = 0, 9


def tail(valid_masks=8):
    return [2]*(B-valid_masks) + [MASK]*valid_masks


@pytest.mark.parametrize("grant", [0, 31, 32])
def test_l_grant_consumes_next_tick_and_never_duplicates(grant):
    a = Admission("L", Geometry(32, 96), MASK, EOS)
    a.signal(4, 32, [MASK]*B, tail(), retired=False, done=False)
    result = a.consume(5, 32, [MASK]*B, grant)
    assert bool(result) is (grant == B)
    assert a.consume(6, 32, [MASK]*B, B) is None
    if result:
        assert result.kind == "tail" and result.dirty == tuple(range(32, 56))
        a.signal(5, 32, tail(), tail(4), retired=False, done=False)
        assert a.events[-1]["reason"] == "already_opened"


def test_missed_l_boundary_is_normal_and_d_only_uses_boundary():
    for arm in ("S", "L", "D"):
        a = Admission(arm, Geometry(32, 64), MASK, EOS)
        a.signal(4, 32, [MASK]*B, [2]*B, retired=True, done=False)
        op = a.consume(5, 64, [MASK]*B, B)
        assert (op.kind if op else None) == ("boundary" if arm == "D" else None)


def test_ragged_geometry_uses_valid_rows_not_tile_width():
    g = Geometry(35, 80)
    assert (g.first, g.end, g.padded) == (32, 115, 128)
    assert len(g.valid(32)) == 29 and len(g.valid(96)) == 19 and not g.full(96)
    a = Admission("L", g, MASK, EOS)
    a.signal(1, 32, [MASK]*B, tail(8), retired=False, done=False)
    assert a.events == []                       # 8 fits B/4 but not floor(29/4).
    a.signal(2, 32, tail(8), tail(7), retired=False, done=False)
    assert a.pending and a.pending.target == 64
    assert a.consume(4, 32, [MASK]*B, 32) is None
    assert a.events[-1]["reason"] == "expired"
    a.signal(5, 64, [MASK]*B, tail(), retired=False, done=False)
    assert a.events[-1]["reason"] == "not_full_successor"


def test_eos_suppresses_tail_even_if_still_contains_masks():
    a = Admission("L", Geometry(35, 80), MASK, EOS)
    head = tail(7)
    head[0] = EOS                              # Stock W1 includes physical prompt rows.
    a.signal(2, 32, tail(8), head, retired=False, done=False)
    assert a.pending is None and a.events[-1]["reason"] == "eos"


def test_masks_separate_authoritative_head_and_open_scratch():
    ordinary = set(packed_visible(64, 128))
    early = set(packed_visible(64, 128, (65, 90), early=True))
    assert ordinary == set(range(64)) | set(range(96, 128))
    assert early == set(range(128)) - {65, 90}
    with pytest.raises(BridgeFailure, match="dirty"):
        packed_visible(64, 128, (63,), early=True)
    with pytest.raises(BridgeFailure, match="alias"):
        packed_visible(64, 127, early=True)


def tape():
    r = {k: [] for k in PARENT_FIELDS}
    calls = [dict(kind="ordinary", rows=list(range(i, i+B))) for i in (32, 32, 64)]
    r.update(F=3, Q=96, prefill_F=1, encoder_Q=0, encoder_F=0, ordinary_F=3,
             ordinary_Q=96, tail_OPEN_F=0, tail_OPEN_Q=0, boundary_OPEN_F=0,
             boundary_OPEN_Q=0, physical=calls, residual_Q=0, signals=[], opens=[],
             ordinary=[dict(head=32, tick=1), dict(head=32, tick=2), dict(head=64, tick=3)])
    return r


def test_parent_failure_never_runs_treatment():
    stock = tape()
    s = deepcopy(stock)
    s["ids"] = [99]
    ran = []

    def measure(arm):
        ran.append(arm)
        return {"stock": stock, "S": s}[arm]

    with pytest.raises(BridgeFailure, match="Strong stock W1 parity failed: ids"):
        gate_case(measure, dict(raw=stock))
    assert ran == ["stock", "S"]
    with pytest.raises(BridgeFailure, match="Archived .45 stock W1 drift"):
        parent_gate(s, s, archived=stock)


def test_unexposed_l_requires_entire_path_even_when_output_matches():
    s = tape()
    l = deepcopy(s)
    l["ordinary"].pop()
    with pytest.raises(BridgeFailure, match="Unexposed"):
        pair_gate(s, l)


def test_pair_and_paid_schedule_require_unchanged_w1_parent():
    s = tape()
    l = deepcopy(s)
    l["physical"].insert(1, dict(kind="tail", rows=list(range(64, 96))))
    l["opens"] = [dict(kind="tail", rows=list(range(64, 96)), parent=32, target=64,
                       physical_F=2, step=2, after_step=1, replacement=False)]
    l.update(F=4, Q=128, tail_OPEN_F=1, tail_OPEN_Q=32)
    assert account(l, "L") is l and pair_gate(s, l)
    l["ordinary"][1]["tick"] = 99
    with pytest.raises(BridgeFailure, match="still-live parent"):
        pair_gate(s, l)
    l["physical"][2]["rows"].pop()
    with pytest.raises(BridgeFailure, match="Geometry"):
        account(l, "L")


def test_partial_cannot_make_a_formal_point():
    with pytest.raises(BridgeFailure, match="90 distinct"):
        summarize({})


def test_merger_checks_terminal_case_seal_and_disjoint_indices():
    stack = dict(protocol=PROTOCOL, source="bridge", parent_summary=SUMMARY_SHA,
                 samples=SAMPLES_SHA, cap=CAP, gpu="one", checkpoint="ckpt", scorer="judge")
    report = dict(tape(), correct=True, N=13)
    row = dict(index=0, dataset="d", task_id="t", seed=1, prompt_sha="ids", exposed=False,
               arms={a: report for a in ("S", "L", "D")})
    a = dict(row, checkpoint="ckpt", scorer="judge", raw=report, correct=True, N=13)
    qual_case = dict(exposed=True, arms={
        "L": dict(promoted=1, qualified_dirty_kv_perturbations=1), "D": dict(boundary_OPEN_F=1)})
    qsha = digest(dict(stack=stack, case=qual_case))
    rows = [dict(kind="qualification", stack=stack, case=qual_case, sha256=qsha),
            dict(kind="case", qualification_sha256=qsha, case_sha256=digest(row), **row),
            dict(kind="partial", stack=stack, qualification_sha256=qsha, cases={"0": digest(row)})]

    def receipt(records):
        blob = b"".join((json.dumps(r)+"\n").encode() for r in records)
        return SimpleNamespace(open=lambda _mode: io.BytesIO(blob))

    with pytest.raises(BridgeFailure, match="90 distinct"):
        merge_receipts([receipt(rows)], {0: a}, "bridge")
    with pytest.raises(BridgeFailure, match="Missing terminal"):
        merge_receipts([receipt(rows[:-1])], {0: a}, "bridge")
    with pytest.raises(BridgeFailure, match="Duplicate or unsealed"):
        merge_receipts([receipt(rows), receipt(rows)], {0: a}, "bridge")
