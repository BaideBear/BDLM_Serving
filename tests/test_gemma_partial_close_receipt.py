import hashlib
import json
from pathlib import Path
from statistics import mean

import pytest

from experiments.t2t.serving_slots.gemma_partial_close import prefix_width
from tools.summarize_gemma_partial_close import unchanged_work_bound


ROOT = Path(__file__).resolve().parents[1]
SLOTS = ROOT / "experiments/t2t/serving_slots"


def test_partial_close_uses_a_contiguous_prefix_only_if_it_fits():
    assert not prefix_width(set())
    assert not prefix_width(set(range(129)))
    assert not prefix_width({0, 5})  # Ordinary full first verification already fits.
    for debt in ({200}, {0, 126, 200}, {0, 180, 207, 250}, set(range(128, 256))):
        k = prefix_width(debt)
        rows = set(range(k)) | debt
        assert len(rows) == 128 < len(rows | {k})


def test_compact_receipt_matches_native_parent_and_ibs():
    path = SLOTS / "controls/frontier-window/gemma-live-q128-partial-close90.json"
    r = json.loads(path.read_bytes())
    cases = r["cases"]
    assert [x["index"] for x in cases] == list(range(90))
    assert r["hashes"]["factor.py"] == hashlib.sha256((SLOTS / "gemma_partial_close.py").read_bytes()).hexdigest()
    assert r["physical_verified"] and not r["exact_gate"]
    assert len([x for x in cases if not x["ids_equal"]]) == 8
    assert all(x["historical_exact"] and x["control"]["correct"] == x["treatment"]["correct"] for x in cases)
    for arm in ("control", "treatment", "ibs"):
        summary = r["cohorts"]["all90"][arm]
        assert summary["macro_TPF"] == pytest.approx(mean(x[arm]["N"]/x[arm]["F"] for x in cases))
        assert summary["TE"] == pytest.approx(sum(x[arm]["N"] for x in cases)/sum(x[arm]["Q"] for x in cases))
    assert len(r["cohorts"]["all90"]["rescued_vs_historical_ibs"]) == 9
    assert not r["cohorts"]["all90"]["lost_vs_historical_ibs"]
    native = json.loads((SLOTS / "controls/fixed-step-endpoints/frozen90.json").read_bytes())["per_case"]["gemma_q256"]
    assert len(native) == len(cases)
    assert [v["index"] for v in native] == [x["index"] for x in cases]
    pairs = list(zip(native, cases, strict=True))
    assert all(x["treatment"]["correct"] for v, x in pairs if v["correct"])
    assert [v["index"] for v, x in pairs if not v["correct"] and x["treatment"]["correct"]] == [16, 23, 86]
    upper = unchanged_work_bound([x["treatment"] for x in cases], 128)
    assert upper == r["unchanged_work_treatment_bound"]
    assert upper["min_possible_F"] == 2100
    assert upper["max_possible_macro_TPF"] == pytest.approx(14.7550248192)
