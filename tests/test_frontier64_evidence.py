"""The published Q64 summary must be reproducible from its 90 paired rows."""
import json
from math import isclose
from pathlib import Path
from statistics import mean


CONTROL = (Path(__file__).resolve().parents[1] / "experiments/t2t/serving_slots"
           / "controls/frontier-window")


def test_two_block_family_cohorts():
    data = json.loads((CONTROL / "llada-q64-admission90.json").read_bytes())
    rows = data["rows"]
    assert [r["index"] for r in rows] == list(range(90))
    screen = {7, 13, 25, 33, 55, 71}
    for name, group in (("all90", rows), ("original30", rows[:30]), ("new60", rows[30:]),
                        ("outside84", [r for r in rows if r["index"] not in screen]),
                        ("screening6", [r for r in rows if r["index"] in screen])):
        for arm in ("admission08", "admission09"):
            arms = [r["arms"][arm] for r in group]
            summary = data["cohorts"][name]["arms"][arm]
            assert summary["requests"] == len(group)
            for key in ("N", "F", "Q", "correct", "dual_F", "full64_F", "tail_Q"):
                assert summary[key] == sum(a[key] for a in arms)
            assert isclose(summary["macro_TPF"], mean(a["N"] / a["F"] for a in arms))
            assert isclose(summary["pooled_TE"], summary["N"] / summary["Q"])
            assert max(a["max_decoder_Q"] for a in arms) == 64
            assert all(0 <= a["full64_F"] <= a["dual_F"] <= a["F"] for a in arms)


def test_ibs64_never_exceeded_one_block_on_this_panel():
    data = json.loads((CONTROL / "llada-ibs64-width90.json").read_bytes())
    counts = {int(k): v for k, v in data["generation_Q_histogram"].items()}
    s = data["cohorts"]["frozen90"]
    assert data["hard_cap_enabled"] is False
    assert 0 < min(counts) <= max(counts) == data["max_generation_Q"] == 32
    assert s["F"] == sum(counts.values())
    assert s["Q"] == sum(k * v for k, v in counts.items())
    assert isclose(s["pooled_TE"], s["N"] / s["Q"])
