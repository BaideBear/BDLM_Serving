"""CPU-only tests for the parameterized Q8/Q16 paid-EOS runner."""
import copy
import json
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.t2t.serving_slots.ordered_p import llada_paid_eos_small_formal as R
from experiments.t2t.serving_slots.ordered_p import llada_paid_eos_small_formal_compare as C

MANIFEST = ROOT / "benchmarks/frozen90/manifest.json"
MASK, EOS = 156895, 156892
ORIGIN, CAP = 32, 64


def _ev(i, q, updates, *, retired=(), dirty=(), phase="ordinary", rows=None,
        sampled=None, lm_head_q=None, dirty_before=None, dirty_paid=None):
    updates = [list(u) for u in updates]
    return {
        "F_index": i, "F": 1, "q": q, "updates": updates,
        "retired": list(retired), "head_start": 32, "dirty_after": list(dirty),
        "dirty_before": list(dirty_before or []), "dirty_paid": list(dirty_paid or []),
        "discarded_debt": [], "phase": phase,
        "rows": list(rows if rows is not None else [u[0] for u in updates]),
        "sampled": list(sampled if sampled is not None else [u[0] for u in updates]),
        "lm_head_q": q if lm_head_q is None else lm_head_q,
        "layer_physical_q": [q] * 20, "layer_kv_writes": [q] * 20,
        "head_rows": [], "tail_rows": [], "prefix": [], "promoted": [],
        "visible_kv": 64, "masked_kv": [], "cold": [],
    }


def _q8_pair():
    debt = list(range(36, 46))  # 10 dirty rows
    ev1 = _ev(1, 8, [[32, MASK, 500], [33, MASK, 501], [34, MASK, 502], [35, MASK, EOS]],
              dirty=debt, rows=list(range(32, 40)), sampled=[32, 33, 34, 35])
    parent = {"index": 0, "task_id": "t", "seed": 1, "F": 5, "Q": 40,
              "trace": [ev1] + [_ev(i, 8, [], retired=(32,), rows=[36, 37, 38, 39],
                                    sampled=[]) for i in range(2, 6)],
              "output_ids": [500, 501, 502, EOS], "failure": None}
    s1 = _ev(2, 8, [], phase="paid_eos", rows=debt[:8], sampled=[], lm_head_q=8,
             dirty=debt[8:], dirty_before=debt, dirty_paid=debt[:8])
    s2 = _ev(3, 2, [], phase="paid_eos", rows=debt[8:], sampled=[], lm_head_q=2,
             dirty_before=debt[8:], dirty_paid=debt[8:])
    cand = {"F": 3, "Q": 18, "trace": [copy.deepcopy(ev1), s1, s2],
            "output_ids": [500, 501, 502, EOS], "eos_signal_F": 1,
            "eos_settle_F": 2, "eos_settle_Q": 10, "eos_stop": ORIGIN + 4,
            "failure": None}
    return parent, cand


def test_half_split_is_balanced():
    tasks = json.loads(MANIFEST.read_text())["samples"]
    h0 = R.half_indices(tasks, 0)
    h1 = R.half_indices(tasks, 1)
    assert len(h0) == len(h1) == 45
    assert not (set(h0) & set(h1))
    assert sorted(h0 + h1) == list(range(90))
    for idx in (h0, h1):
        comp = R.composition(tasks, idx)
        assert set(comp) == {"gsm8k", "humaneval", "math500"}
        assert all(v == {"cases": 15, "original": 5, "new": 10} for v in comp.values())


def test_lane_plan():
    assert R.LANE_PLAN == {"A0": ("Q8", 0), "A1": ("Q8", 1),
                           "A2": ("Q16", 0), "A3": ("Q16", 1)}


def test_compare_offer8_settles_in_chunks_of_offer():
    parent, cand = _q8_pair()
    checks = C.compare(parent, cand, ORIGIN, 8)
    assert checks == {"triggered": True, "signal_F": 1, "pay_F": 2,
                      "pay_Q": 10, "same_ids": True}


def test_compare_offer8_no_trigger_must_succeed():
    ev_end = _ev(3, 8, [[32, MASK, 500], [33, MASK, 501], [34, MASK, 502], [35, MASK, EOS]])
    trace = [_ev(1, 8, []), _ev(2, 8, []), ev_end]
    parent = {"index": 0, "task_id": "t", "seed": 1, "F": 3, "Q": 24,
              "trace": trace, "output_ids": [500, 501, 502, EOS], "failure": None}
    cand = {"F": 3, "Q": 24, "trace": copy.deepcopy(trace),
            "output_ids": [500, 501, 502, EOS], "eos_signal_F": None,
            "eos_settle_F": 0, "eos_settle_Q": 0, "eos_stop": None, "failure": None}
    checks = C.compare(parent, cand, ORIGIN, 8)
    assert checks == {"triggered": False, "signal_F": None, "pay_F": 0,
                      "pay_Q": 0, "same_ids": True}


def test_compare_rejects_wrong_chunk_or_sampling():
    parent, cand = _q8_pair()
    cand["trace"][1]["rows"] = list(range(36, 43))
    with pytest.raises(ValueError, match="Final KV write"):
        C.compare(parent, cand, ORIGIN, 8)
    parent, cand = _q8_pair()
    cand["trace"][1]["sampled"] = [36]
    with pytest.raises(ValueError, match="Final KV write"):
        C.compare(parent, cand, ORIGIN, 8)
    parent, cand = _q8_pair()
    cand["trace"][1]["phase"] = "ordinary"
    with pytest.raises(ValueError, match="Final KV write"):
        C.compare(parent, cand, ORIGIN, 8)
    parent, cand = _q8_pair()
    cand["trace"][1]["layer_physical_q"] = [7] * 20
    with pytest.raises(ValueError, match="Final KV write"):
        C.compare(parent, cand, ORIGIN, 8)


def test_compare_rejects_bill_and_prefix_drift():
    parent, cand = _q8_pair()
    cand["F"] = 4
    with pytest.raises(ValueError, match="Real bill"):
        C.compare(parent, cand, ORIGIN, 8)
    parent, cand = _q8_pair()
    cand["trace"][0]["updates"] = [[32, MASK, 999]]
    with pytest.raises(ValueError, match="trajectory changed"):
        C.compare(parent, cand, ORIGIN, 8)


def test_compare_offer16_accepts_16_row_chunks():
    debt = list(range(36, 56))  # 20 rows -> 2 chunks at offer 16
    ev1 = _ev(1, 16, [[32, MASK, 500], [33, MASK, 501], [34, MASK, 502], [35, MASK, EOS]],
              dirty=debt, rows=list(range(32, 48)), sampled=[32, 33, 34, 35])
    parent = {"index": 0, "task_id": "t", "seed": 1, "F": 4, "Q": 64,
              "trace": [ev1] + [_ev(i, 16, [], retired=(32,), rows=[36, 37, 38, 39],
                                    sampled=[]) for i in range(2, 5)],
              "output_ids": [500, 501, 502, EOS], "failure": None}
    s1 = _ev(2, 16, [], phase="paid_eos", rows=debt[:16], sampled=[], lm_head_q=16,
             dirty=debt[16:], dirty_before=debt, dirty_paid=debt[:16])
    s2 = _ev(3, 4, [], phase="paid_eos", rows=debt[16:], sampled=[], lm_head_q=4,
             dirty_before=debt[16:], dirty_paid=debt[16:])
    cand = {"F": 3, "Q": 16 + 20, "trace": [copy.deepcopy(ev1), s1, s2],
            "output_ids": [500, 501, 502, EOS], "eos_signal_F": 1,
            "eos_settle_F": 2, "eos_settle_Q": 20, "eos_stop": ORIGIN + 4,
            "failure": None}
    checks = C.compare(parent, cand, ORIGIN, 16)
    assert checks["pay_F"] == 2 and checks["pay_Q"] == 20 and checks["triggered"]


def _fake_root(tmp_path):
    root = tmp_path
    dst = root / "experiments/t2t/serving_slots/ordered_p"
    dst.mkdir(parents=True)
    src = ROOT / "experiments/t2t/serving_slots/ordered_p"
    for name in ("llada_paid_eos_small_formal.py", "llada_paid_eos_small_formal_compare.py",
                 "llada_paid_eos_probe.py", "llada_fixed_request.py", "llada_fixed_eos.py",
                 "llada_eos_frontier.py", "llada_successor_writes.py"):
        shutil.copy(src / name, dst / name)
    (root / "benchmarks/frozen90").mkdir(parents=True)
    manifest = json.loads(MANIFEST.read_text())
    (root / "samples.json").write_text(json.dumps({"samples": manifest["samples"]}))
    import hashlib
    manifest["samples_sha256"] = hashlib.sha256((root / "samples.json").read_bytes()).hexdigest()
    (root / "benchmarks/frozen90/manifest.json").write_text(json.dumps(manifest))
    return root, manifest["samples"]


def test_registration_pins_and_offer(tmp_path):
    root, tasks = _fake_root(tmp_path)
    reg = R.registration_for(root, "A0", "Q8", 0, tasks, root / "samples.json")
    assert reg["offer"] == 8 and reg["cases"] == 45 and reg["tier"] == "Q8"
    assert all(v == {"cases": 15, "original": 5, "new": 10}
               for v in reg["composition"].values())
    assert reg["files"]["experiments/t2t/serving_slots/ordered_p/llada_fixed_eos.py"] == \
        R.probe.FIXED_EOS_SHA
    q16 = R.registration_for(root, "A2", "Q16", 0, tasks, root / "samples.json")
    assert q16["offer"] == 16 and q16["indices"] == reg["indices"]


def test_launcher_small_static_contract():
    sh = (ROOT / "experiments/t2t/serving_slots/ordered_p/llada_paid_eos_a.sh").read_text()
    for mode in ("deploysmall", "checksmall", "relaysmall", "workersmall",
                 "remote-checksmall"):
        assert mode in sh
    assert "llada_paid_eos_small_formal" in sh and "llada_paid_eos_small_formal_compare" in sh
    assert "A0) tier=Q8; half=0" in sh and "A1) tier=Q8; half=1" in sh
    assert "A2) tier=Q16; half=0" in sh and "A3) tier=Q16; half=1" in sh
    assert "SMALL PLAN OK" in sh and 'kinds.count("case") == want' in sh
    assert "/Users/" not in sh
