"""Pure CPU integrity gates for the artifact consumed by the chart generator."""
from collections import Counter
import hashlib
import json
import sys

import pytest

from experiments.t2t.serving_slots.ordered_p import llada_combined_chart_export as chart
from experiments.t2t.serving_slots.ordered_p import llada_combined_qualify as v


def fixture(monkeypatch):
    cases = []
    for lane in v.GPUS:
        for q, i in v.plan(lane):
            actual = "H4" if lane == "A0" and i in chart.MOVED and q >= 32 else lane
            cases.append(dict(q=q, index=i, lane=actual, arms=dict.fromkeys(v.arms(q, i))))
    # Numeric reductions are tested against real data on n164; here test only the boundary.
    monkeypatch.setattr(chart, "summarize_tier", lambda rs, q: len(rs))
    tiers = {str(q):sum(r["q"] == q for r in cases) for q in (4, 8, 16, 32, 64)}
    return dict(protocol="llada-combined-mixed-device-v1", scope="all", case_count=186, cases=cases,
                tiers=tiers, by_device_offer=dict(Counter(f'{r["lane"]}/Q{r["q"]}' for r in cases)),
                receipts={lane:dict(registration=dict(samples=chart.SAMPLES, candidate=chart.CANDIDATE))
                          for lane in (*v.GPUS,"H4")})


@pytest.mark.parametrize("damage, message", [
    ("scope","final"), ("lane","coverage"), ("duplicate","coverage"), ("arms","arm order"),
    ("by_device","device counts"), ("tiers","tier totals"), ("samples","source drift")])
def test_chart_never_labels_incomplete_or_mixed_pairs_as_all(monkeypatch, tmp_path, damage, message):
    panel = fixture(monkeypatch)
    if damage == "scope":
        panel["scope"] = "h4"
    elif damage == "lane":
        next(x for x in panel["cases"] if x["lane"] == "H4")["lane"] = "A0"
    elif damage == "duplicate":
        panel["cases"][0] = panel["cases"][1]
    elif damage == "arms":
        panel["cases"][0]["arms"].pop("combined")
    elif damage == "by_device":
        panel["by_device_offer"]["H4/Q32"] = 5
    elif damage == "tiers":
        panel["tiers"]["64"] = 89
    else:
        panel["receipts"]["H4"]["registration"]["samples"] = "bad"
    with pytest.raises(ValueError, match=message):
        chart.project(panel, "0"*64, tmp_path/"panel.json")


def test_chart_publication_is_hash_bound_and_never_overwrites(monkeypatch, tmp_path):
    d = tmp_path
    (d/"seal.exit").write_text("0")
    for name in ("h4.json","compact.json"):
        (d/name).write_text("{}")
    (d/"panel.json").write_text(json.dumps(fixture(monkeypatch)))
    files = ("h4.json","compact.json","panel.json")
    digest = lambda name: hashlib.sha256((d/name).read_bytes()).hexdigest()
    (d/"receipts.sha256").write_text("".join(f"{digest(n)}  {n}\n" for n in files))
    monkeypatch.setattr(sys, "argv", ["chart",str(d)])
    chart.main()
    out = json.loads((d/chart.FILENAME).read_bytes())
    assert out["audit_sha256"] == digest("panel.json") and out["tiers"]["32"] == 90
    assert out["by_device_offer"]["H4/Q32"] == 6 and "cases" not in out
    with pytest.raises(FileExistsError):
        chart.main()
    (d/"panel.json").write_text("{}")
    with pytest.raises(ValueError, match="changed"):
        chart.main()
