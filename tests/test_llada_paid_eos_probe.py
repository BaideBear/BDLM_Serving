"""CPU-only tests for the A800 paid-EOS Q4 gate adapter and launcher."""
import copy
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.t2t.serving_slots.ordered_p import llada_paid_eos_probe as P
from experiments.t2t.serving_slots.ordered_p import llada_eos_frontier as F

MASK, EOS = 156895, 156892
ORIGIN, CAP, OFFER = 32, 64, 4


def _ev(i, q, updates, *, retired=(), dirty=(), phase="ordinary", rows=None,
        sampled=None, lm_head_q=None, head_rows=(), tail_rows=(), dirty_before=(),
        dirty_paid=()):
    updates = [list(u) for u in updates]
    return {
        "F_index": i, "F": 1, "q": q, "updates": updates,
        "retired": list(retired), "head_start": 32, "dirty_after": list(dirty),
        "dirty_before": list(dirty_before), "dirty_paid": list(dirty_paid),
        "discarded_debt": [], "phase": phase,
        "rows": list(rows if rows is not None else [u[0] for u in updates]),
        "sampled": list(sampled if sampled is not None else [u[0] for u in updates]),
        "lm_head_q": q if lm_head_q is None else lm_head_q,
        "layer_physical_q": [q] * 20, "layer_kv_writes": [q] * 20,
        "head_rows": list(head_rows), "tail_rows": list(tail_rows), "prefix": [],
        "visible_kv": 64, "masked_kv": [], "cold": [], "promoted": [],
    }


def _fixtures():
    """signal at F=2, two dirty rows settled in one paid_eos forward."""
    ev1 = _ev(1, 4, [[32, MASK, 500], [33, MASK, 501]])
    ev2 = _ev(2, 4, [[34, MASK, 502], [35, MASK, EOS]], dirty=(36, 37))
    settle = _ev(3, 2, [], phase="paid_eos", rows=(36, 37), sampled=[],
                 lm_head_q=0, head_rows=(36, 37), dirty_before=(36, 37),
                 dirty_paid=(36, 37))
    tail = [_ev(i, 4, [], retired=(32,), rows=(36, 37, 38, 39), sampled=[])
            for i in range(3, 7)]
    s = {"index": 0, "task_id": "toy", "seed": 7, "F": 6, "Q": 24,
         "trace": [ev1, ev2] + tail, "output_ids": [500, 501, 502, EOS]}
    e = {"index": 0, "task_id": "toy", "seed": 7, "F": 3, "Q": 10,
         "trace": [copy.deepcopy(ev1), copy.deepcopy(ev2), settle],
         "output_ids": [500, 501, 502, EOS], "eos_signal_F": 2,
         "eos_settle_F": 1, "eos_settle_Q": 2, "eos_stop": ORIGIN + 4,
         "ordinary_F": 2, "joint_F": 0, "ordinary_Q": 8, "joint_Q": 0}
    return s, e


def test_oracle_pins_and_import():
    assert P.FIXED_EOS_SHA.startswith("ba7565fc")
    assert P.FRONTIER_SHA.startswith("3b6ca8f6")
    assert (F.B, F.MASK, F.EOS) == (32, MASK, EOS)


def test_check_pair_passes_and_matches_replay():
    s, e = _fixtures()
    checks = P.check_pair(s, e, origin=ORIGIN, offer=OFFER)
    assert checks["signal_F"] == 2 and checks["settle_F"] == 1
    assert checks["settle_Q"] == 2 and checks["prefix_forwards"] == 1
    assert checks["eos_stop_convention"] == "absolute"
    assert checks["paid_phase_fields"] == {"phase": 1}
    assert checks["replay"] == {"F": 3, "Q": 10, "signal_F": 2,
                                "pay_F": 1, "pay_Q": 2, "stop": 36}


def test_relative_eos_stop_is_accepted():
    s, e = _fixtures()
    e["eos_stop"] = 4
    checks = P.check_pair(s, e, origin=ORIGIN, offer=OFFER)
    assert checks["eos_stop_convention"] == "relative"


def test_pre_signal_drift_detected():
    s, e = _fixtures()
    e["trace"][0]["updates"] = [[32, MASK, 999], [33, MASK, 501]]
    with pytest.raises(RuntimeError, match="pre-signal decision drift"):
        P.check_pair(s, e, origin=ORIGIN, offer=OFFER)


def test_signal_forward_physical_drift_detected():
    s, e = _fixtures()
    e["trace"][1]["updates"] = [[34, MASK, 999], [35, MASK, EOS]]
    with pytest.raises(RuntimeError, match="signal-forward projection"):
        P.check_pair(s, e, origin=ORIGIN, offer=OFFER)


def test_sampling_during_settlement_rejected():
    s, e = _fixtures()
    e["trace"][2]["sampled"] = [36]
    with pytest.raises(RuntimeError, match="sampling during settlement"):
        P.check_pair(s, e, origin=ORIGIN, offer=OFFER)


def test_token_update_during_settlement_rejected():
    s, e = _fixtures()
    e["trace"][2]["updates"] = [[36, MASK, 1]]
    with pytest.raises(RuntimeError, match="token update during settlement"):
        P.check_pair(s, e, origin=ORIGIN, offer=OFFER)


def test_settlement_phase_required():
    s, e = _fixtures()
    e["trace"][2]["phase"] = "ordinary"
    with pytest.raises(RuntimeError, match="not phase paid_eos"):
        P.check_pair(s, e, origin=ORIGIN, offer=OFFER)


def test_settlement_phase_alias_is_recorded():
    s, e = _fixtures()
    ev = e["trace"][2]
    ev.pop("phase")
    ev["stage"] = "paid_eos"
    checks = P.check_pair(s, e, origin=ORIGIN, offer=OFFER)
    assert checks["paid_phase_fields"] == {"stage": 1}


def test_settle_F_and_Q_must_match_trace():
    s, e = _fixtures()
    e["eos_settle_F"] = 2
    with pytest.raises(RuntimeError, match="eos_settle_F"):
        P.check_pair(s, e, origin=ORIGIN, offer=OFFER)
    s, e = _fixtures()
    e["eos_settle_Q"] = 3
    with pytest.raises(RuntimeError, match="eos_settle_Q"):
        P.check_pair(s, e, origin=ORIGIN, offer=OFFER)


def test_settlement_width_must_equal_rows():
    s, e = _fixtures()
    e["trace"][2]["layer_physical_q"] = [3] * 20
    with pytest.raises(RuntimeError, match="physical layer rows"):
        P.check_pair(s, e, origin=ORIGIN, offer=OFFER)


def test_output_must_end_at_first_eos():
    s, e = _fixtures()
    e["output_ids"] = [500, 501, 502, 503]
    with pytest.raises(RuntimeError, match="trailing EOS"):
        P.check_pair(s, e, origin=ORIGIN, offer=OFFER)
    s, e = _fixtures()
    e["output_ids"] = [500, 501, 502, EOS, 999]
    with pytest.raises(RuntimeError, match="trailing EOS"):
        P.check_pair(s, e, origin=ORIGIN, offer=OFFER)


def test_eos_stop_must_match_a_known_convention():
    s, e = _fixtures()
    e["eos_stop"] = 33
    with pytest.raises(RuntimeError, match="eos_stop"):
        P.check_pair(s, e, origin=ORIGIN, offer=OFFER)


def test_no_opportunity_is_an_error_not_a_silent_pass():
    s, e = _fixtures()
    e["eos_signal_F"] = None
    with pytest.raises(RuntimeError, match="no early-stop opportunity"):
        P.check_pair(s, e, origin=ORIGIN, offer=OFFER)


def test_ledger_reconciliation():
    s, e = _fixtures()
    e["ordinary_Q"] = 9
    with pytest.raises(RuntimeError, match="ordinary_Q"):
        P.check_pair(s, e, origin=ORIGIN, offer=OFFER)
    s, e = _fixtures()
    e["ordinary_F"] = 3
    with pytest.raises(RuntimeError, match="ordinary_F"):
        P.check_pair(s, e, origin=ORIGIN, offer=OFFER)


def test_replay_bill_mismatch_detected():
    s, e = _fixtures()
    ev = e["trace"][2]
    ev["q"] = 3
    ev["rows"] = [36, 37, 38]
    ev["layer_physical_q"] = [3] * 20
    ev["layer_kv_writes"] = [3] * 20
    e["Q"] = 11
    e["eos_settle_Q"] = 3
    e["ordinary_Q"] = 8
    with pytest.raises(RuntimeError, match="replay pay_Q"):
        P.check_pair(s, e, origin=ORIGIN, offer=OFFER)


def test_registration_pins_model_ready_files():
    reg = P.registration_for(ROOT, OFFER, (0, 1, 30, 31), "A0")
    assert reg["protocol"] == P.PROTOCOL
    assert reg["indices"] == [0, 1, 30, 31]
    assert reg["files"]["experiments/t2t/serving_slots/ordered_p/llada_fixed_eos.py"] == \
        P.FIXED_EOS_SHA
    assert reg["files"]["experiments/t2t/serving_slots/ordered_p/llada_eos_frontier.py"] == \
        P.FRONTIER_SHA
    with pytest.raises(RuntimeError, match="missing source"):
        P.registration_for(ROOT / "does-not-exist")


def test_launcher_static_contract():
    sh = (ROOT / "experiments/t2t/serving_slots/ordered_p/llada_paid_eos_a.sh").read_text()
    assert "A800-80g-2" in sh and "n164" in sh
    assert "ordered-mask-right-prefix-1130-v1" in sh
    assert "gpu-a${idx}.lock" in sh and "flock -n" in sh
    assert "--indices \"$index\"" in sh and "--offer 4" in sh
    # One frozen90 index per card: A0:0, A1:1, A2:30, A3:31 (not 4 per card).
    assert "A0) printf '0" in sh and "A1) printf '1" in sh
    assert "A2) printf '30" in sh and "A3) printf '31" in sh
    assert 'kinds.count("case") == 1' in sh
    assert "paid_eos" in sh and "llada_paid_eos_probe" in sh
    assert "/Users/" not in sh  # never write large results to the Mac
    for uuid in ("GPU-d3c3fc9c-b15d-9776-9094-7d3b85b705c1",
                 "GPU-861c9b5d-1e73-2550-f832-b73988bc64ff",
                 "GPU-1d5b27ea-c99d-15a4-af2b-fd82c414a0c5",
                 "GPU-94c61e79-d80b-cae2-d85f-6bd2a2c99a1c"):
        assert uuid in sh


def test_cards_mode_is_read_only_and_lane_limited():
    sh = (ROOT / "experiments/t2t/serving_slots/ordered_p/llada_paid_eos_a.sh").read_text()
    assert "cards" in sh
    # The cards path must not launch the probe or claim a holder.
    assert "nvidia-smi -i \"$uuid\" --query-compute-apps=pid" in sh
    assert "gpu_reserver" not in sh and "gpu-holders" not in sh
