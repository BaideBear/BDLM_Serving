"""Regression tests for the independent small-budget EOS-prefix adapter."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.t2t.serving_slots.ordered_p import llada_eos_frontier as F
from experiments.t2t.serving_slots.ordered_p import llada_eos_small as A

EOS, MASK = 156892, 156895


def _event(i, q, updates, retired=None, head_start=32, dirty=None):
    return {"F_index": i, "F": 1, "q": q, "updates": updates,
            "retired": retired or [], "head_start": head_start,
            "dirty_after": dirty or []}


def _case(n_events=5, dirty=(36, 37), output=None, correct=True):
    upd = [[32, MASK, 500], [33, MASK, 501], [34, MASK, 502], [35, MASK, EOS]]
    trace = [_event(1, 4, upd, retired=[], dirty=list(dirty))]
    trace += [_event(i, 4, [], retired=[0]) for i in range(2, n_events + 1)]
    out = [500, 501, 502, EOS] if output is None else output
    return {
        "index": 0, "task_id": "toy", "seed": 1, "origin": 32,
        "output_ids": out, "trace": trace, "F": len(trace),
        "Q": sum(e["q"] for e in trace), "N": 3, "correct": correct,
        "failure": None, "cap": 64,
    }


def test_frontier_interface_is_public():
    assert (F.B, F.MASK, F.EOS) == (32, 156895, 156892)
    for name in ("opportunity", "compact", "summarize"):
        assert callable(getattr(F, name))
    result = F.opportunity(_case(), eos=EOS, mask=MASK, offer=4)
    for key in ("triggered", "signal_F", "signal_Q", "pay_F", "pay_Q",
                "F", "Q", "stop", "debt", "ids", "same_ids"):
        assert key in result


def test_check_bill_rejects_wrong_F_or_Q():
    bad = _case()
    bad["F"] += 1
    with pytest.raises(ValueError):
        A._check_bill(bad)
    bad = _case()
    bad["Q"] += 1
    with pytest.raises(ValueError):
        A._check_bill(bad)


def test_case_from_receipt_uses_prefill_as_origin():
    c = _case()
    receipt = {
        "index": 7, "task_id": "t", "seed": 3, "arm": "S",
        "prefill_Q": c["origin"], "prefill_F": 1,
        "output_ids": c["output_ids"], "trace": c["trace"],
        "F": c["F"], "Q": c["Q"], "N": c["N"], "correct": True,
        "failure": None,
    }
    built = A.case_from_receipt(receipt, cap=64)
    assert built["origin"] == 32
    assert built["index"] == 7 and built["cap"] == 64
    receipt["arm"] = "D"
    with pytest.raises(ValueError):
        A.case_from_receipt(receipt)


def test_case_from_q32_uses_case_origin_and_s_arm():
    c = _case()
    case = {
        "index": 2, "task_id": "t", "seed": 5, "origin": c["origin"],
        "arms": {"S": {"output_ids": c["output_ids"], "trace": c["trace"],
                       "F": c["F"], "Q": c["Q"], "N": c["N"], "correct": True,
                       "failure": None, "prefill_Q": c["origin"],
                       "prefill_F": 1}},
    }
    built = A.case_from_q32(case, cap=64)
    assert built["origin"] == 32 and built["index"] == 2
    case["arms"]["S"]["prefill_Q"] = 31
    with pytest.raises(ValueError):
        A.case_from_q32(case)


def test_measure_triggers_and_bills_dirty_settlement():
    block = A.measure({0: _case(n_events=5, dirty=(36, 37))}, offer=4)
    assert block["triggered"] == 1
    assert block["same_ids"] == 1 and block["matched"] == 1
    assert block["pay_F"] == 1 and block["pay_Q"] == 2
    assert block["f"]["full"] == 5
    assert block["f"]["early"] == 2  # 1 signal + ceil(2/4) settlement
    assert block["f"]["delta"] == 3
    assert block["q"]["early"] == 4 + 2
    row = block["rows"][0]
    assert row == [0, 1, 5, 2, 1, 1, 1, 1, 2]
    summ = block["frontier_summarize"]
    assert summ["original"]["F"] == 5 and summ["proposed"]["F"] == 2
    assert summ["original"]["correct"] == summ["proposed"]["correct"] == 1


def test_offer_sets_number_of_settlement_forwards():
    debt5 = (40, 41, 42, 43, 44)
    b4 = A.measure({0: _case(n_events=10, dirty=debt5)}, offer=4)
    b8 = A.measure({0: _case(n_events=10, dirty=debt5)}, offer=8)
    assert b4["pay_F"] == 2 and b4["f"]["early"] == 3 and b4["pay_Q"] == 5
    assert b8["pay_F"] == 1 and b8["f"]["early"] == 2


def test_no_trigger_when_only_last_event_has_eos():
    upd = [[32, MASK, 500], [33, MASK, 501], [34, MASK, 502], [35, MASK, EOS]]
    trace = [_event(1, 4, []), _event(2, 4, []), _event(3, 4, upd, retired=[0])]
    c = {"index": 0, "task_id": "t", "seed": 1, "origin": 32,
         "output_ids": [500, 501, 502, EOS], "trace": trace, "F": 3,
         "Q": 12, "N": 3, "correct": True, "failure": None, "cap": 64}
    block = A.measure({0: c}, offer=4)
    assert block["triggered"] == 0
    assert block["same_ids"] == 1
    assert block["f"]["delta"] == 0


def test_mask_before_eos_blocks_then_later_forward_triggers():
    e1 = [[32, MASK, 500], [33, MASK, 501], [35, MASK, EOS]]
    e2 = [[34, MASK, 502]]
    trace = [_event(1, 4, e1), _event(2, 4, e2, retired=[0]),
             _event(3, 4, [], retired=[0]), _event(4, 4, [], retired=[0])]
    c = {"index": 0, "task_id": "t", "seed": 1, "origin": 32,
         "output_ids": [500, 501, 502, EOS], "trace": trace, "F": 4,
         "Q": 16, "N": 3, "correct": True, "failure": None, "cap": 64}
    result = F.opportunity(c, eos=EOS, mask=MASK, offer=4)
    assert result["triggered"] and result["signal_F"] == 2
    assert result["pay_F"] == 0 and result["ids"] == [500, 501, 502, EOS]


def test_unmatched_output_is_listed_not_scored():
    c = _case(n_events=5, output=[500, 501, 502, EOS, 999])
    block = A.measure({0: c}, offer=4)
    assert block["same_ids"] == 0
    assert block["matched"] == 0 and block["rows"] == []
    assert len(block["unmatched"]) == 1
    assert block["unmatched"][0]["index"] == 0
    assert block["frontier_summarize"] is None
    # F is still well defined even though quality is not claimed.
    assert block["f"]["delta"] == 3


def test_compact_rejects_wrong_non_special_count():
    c = _case(n_events=5)
    result = F.opportunity(c, eos=EOS, mask=MASK, offer=4)
    bad = dict(c, N=4)
    with pytest.raises(ValueError):
        F.compact(bad, result, {EOS, MASK}, A._must_score)
    row = F.compact(c, result, {EOS, MASK}, A._must_score)
    assert row["proposed"]["N"] == 3 == c["N"]


def test_digest_shas_is_order_independent():
    a = A.digest_shas({2: "bb", 0: "aa", 1: "cc"})
    b = A.digest_shas({0: "aa", 1: "cc", 2: "bb"})
    assert a == b
    assert a != A.digest_shas({0: "aa", 1: "cc", 2: "dd"})


def _write_receipt(path, index):
    c = _case(n_events=2)
    receipt = {"index": index, "task_id": "t", "seed": index, "arm": "S",
               "prefill_Q": c["origin"], "prefill_F": 1,
               "output_ids": c["output_ids"], "trace": c["trace"],
               "F": c["F"], "Q": c["Q"], "N": c["N"], "correct": True,
               "failure": None}
    path.write_text(json.dumps(receipt))


def test_discover_paired_flags_missing_budget(tmp_path, monkeypatch):
    monkeypatch.setattr(A, "NCASES", 3)
    base = tmp_path / A.PAIRED_DIR
    for lane, indices in (("H0", [0, 2]), ("H4", [1])):
        d = base / lane / "q4"
        d.mkdir(parents=True)
        for i in indices:
            _write_receipt(d / ("%02d-S.json" % i), i)
    cases, shas, reason = A.discover_paired(base, 4)
    assert reason is None and sorted(cases) == [0, 1, 2]
    assert set(shas) == {0, 1, 2}
    none, _, reason = A.discover_paired(base, 8)
    assert none is None and "no S receipts" in reason


def _fake_q32(tmp_path, n, corrupt=False, monkeypatch=None):
    if monkeypatch:
        monkeypatch.setattr(A, "NCASES", n)
    run = tmp_path / "q32run"
    run.mkdir()
    shas, lines = {}, []
    case_hashes, sums = {}, {"F": 0, "Q": 0, "N": 0, "correct": 0}
    for i in range(n):
        c = _case(n_events=2)
        real_sha = A.sha256_bytes(("case-%d" % i).encode())
        case = {"kind": "case", "index": i, "task_id": "t", "seed": i,
                "origin": c["origin"], "case_sha256": real_sha,
                "arms": {"S": {"output_ids": c["output_ids"], "trace": c["trace"],
                               "F": c["F"], "Q": c["Q"], "N": c["N"],
                               "correct": True, "failure": None,
                               "prefill_Q": c["origin"], "prefill_F": 1}}}
        lines.append(json.dumps(case))
        case_hashes[str(i)] = ("0" * 64 if corrupt and i == 0 else real_sha)
        for k in sums:
            sums[k] += c[k]
    (run / "run.log").write_text("\n".join(lines) + "\n")
    seal = {"status": "complete", "verified_count": n, "missing": [],
            "protocol": "toy", "case_hashes": case_hashes,
            "cohorts": {"all90": {"S": sums}}}
    (run / "formal-v5-b32-frozen90.json").write_text(json.dumps(seal))
    return run


def test_discover_q32_matches_case_hashes(tmp_path, monkeypatch):
    run = _fake_q32(tmp_path, 4, monkeypatch=monkeypatch)
    cases, shas, meta = A.discover_q32(run, cap=64)
    assert sorted(cases) == [0, 1, 2, 3]
    assert meta["seal_sha256"] == A.sha256_file(
        run / "formal-v5-b32-frozen90.json")
    assert set(shas) == {0, 1, 2, 3}


def test_discover_q32_rejects_case_hash_drift(tmp_path, monkeypatch):
    run = _fake_q32(tmp_path, 3, corrupt=True, monkeypatch=monkeypatch)
    with pytest.raises(ValueError):
        A.discover_q32(run, cap=64)


def test_discover_q32_pins_expected_seal(tmp_path, monkeypatch):
    run = _fake_q32(tmp_path, 3, monkeypatch=monkeypatch)
    with pytest.raises(ValueError):
        A.discover_q32(run, cap=64, expect_seal="f" * 64)


def test_build_audit_cross_budget_and_schema():
    b4 = A.measure({0: _case()}, offer=4)
    b8 = A.measure({0: _case()}, offer=8)
    audit = A.build_audit({"4": b4, "8": b8}, {"4": {}, "8": {}}, [], {}, "h")
    assert audit["schema"] == "llada-eos-small-v1"
    assert [c["budget"] for c in audit["cross_budget"]] == [4, 8]
    assert audit["cross_budget"][0]["f_delta"] == 3
    assert audit["eos"] == EOS and audit["mask"] == MASK
