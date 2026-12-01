import csv
import hashlib
import json
from copy import deepcopy
from statistics import mean
from xml.etree import ElementTree as ET

import pytest

from experiments.t2t.serving_slots.ordered_p.gemma_full2b_report import extract, report, route_bills


def read(name):
    with (report.HERE / name).open(newline="") as f:
        return list(csv.DictReader(f))


def test_registered_bill_excludes_prefill_but_includes_encoder_forward():
    task = dict(index=0, dataset="gsm8k", task_id="gsm8k/167", seed=17000)
    raw = dict(task, model="diffusiongemma", policy="flow_w2", status="success",
               events=[["encoder", 67], ["decoder", 512], ["encoder", 256], ["decoder", 512]],
               trace=[{"q": 512, "active": 1}, {"q": 512, "active": 2}], output_tokens=6,
               generation_forwards=3, generation_physical_padded_rows=1280, tpf=2)
    assert extract.w2_bill(raw, raw, task) == dict(N=6, F=3, decoder_Q=1024, encoder_Q=256, decoder_F=2, encoder_F=1)
    active = dict(raw, policy="active_w2")
    with pytest.raises(ValueError, match="packed flow_w2"):
        extract.w2_bill(active, active, task)
    with pytest.raises(ValueError, match="packed flow_w2"):
        extract.w2_bill(raw, dict(raw, seed=1), task)
    with pytest.raises(ValueError, match="identity"):
        extract.w2_bill(raw, raw, dict(task, task_id="wrong"))
    bad = dict(raw, trace=[{"q": 256, "active": 1}, {"q": 512, "active": 2}])
    with pytest.raises(AssertionError):
        extract.w2_bill(bad, bad, task)


def test_macro_tpf_and_pooled_decoder_efficiency_have_different_weighting():
    rows = [dict(q512_correct=1, q512_N=12, q512_F=3, q512_decoder_F=2, q512_encoder_F=1,
                 q512_decoder_Q=100, q512_encoder_Q=256),
            dict(q512_correct=0, q512_N=8, q512_F=4, q512_decoder_F=4, q512_encoder_F=0,
                 q512_decoder_Q=50, q512_encoder_Q=0)]
    s = report.stats(rows, "q512")
    assert s["accuracy"] == .5 and s["macro_TPF"] == 3 and s["pooled_TE"] == 20/150
    assert s["F"] == 7 and s["Q"] == 406
    tied = dict(q512_N="42", q512_F="6", w2_N="21", w2_F="3")
    assert report.outcome(tied, "macro_TPF") == "tie"


@pytest.mark.parametrize("error", ["no_original", "duplicate", "wrong_seed", "unsafe_width"])
def test_reject_incomplete_or_misaligned_pairs(error):
    pairs = read("pairs.csv")
    if error == "no_original":
        pairs = pairs[30:]
    if error == "duplicate":
        pairs[1] = deepcopy(pairs[0])
    if error == "wrong_seed":
        pairs[39]["seed"] = pairs[40]["seed"]
    if error == "unsafe_width":
        pairs[20]["w2_decoder_Q"] = str(int(pairs[20]["w2_decoder_Q"]) - 256)
    with pytest.raises(ValueError):
        report.validate(pairs, json.loads(report.MANIFEST.read_bytes()))


def test_raw_seals_and_full_cohort_bills():
    pairs = read("pairs.csv")
    assert not {"trace", "events", "output_ids", "output_text", "prompt"} & pairs[0].keys()
    assert report.ordered(pairs, "q512_gzip_sha256") == "10526e4a83cd5eea52d3482e605710b17b3590ab7ee91da2e150e354962ac235"
    assert report.ordered(pairs, "w2_json_sha256") == report.ordered(pairs, "w2_reference_json_sha256") == extract.W2_SHA
    assert pairs[0]["q512_gzip_sha256"] == "4c4e987d1558fa4a41eb5c71b85295a8fef50f53bda3b9f78e7eb44370e89ea4"
    summary, paired = report.tables(pairs)
    by_key = {(r["cohort"], r["arm"]): r for r in summary}
    q, w = [by_key["frozen90", k] for k in ("direct_q512", "flow_w2")]
    assert (q["correct"], q["N"], q["F"], q["decoder_Q"]) == (84, 32361, 1586, 574670)
    assert (w["correct"], w["N"], w["F"], w["decoder_Q"]) == (84, 32504, 1494, 720896)
    assert all(r["wins"] + r["losses"] + r["ties"] == {"original30":30, "new60":60, "frozen90":90}[r["cohort"]] for r in paired)
    quality = [r for r in paired if r["metric"] == "accuracy"]
    assert [(r["wins"], r["losses"], r["both_correct"], r["both_wrong"]) for r in quality] == [
        (0, 0, 29, 1), (3, 3, 52, 2), (3, 3, 81, 3)]
    assert (quality[-1]["win_indices"], quality[-1]["loss_indices"]) == ("41 51 81", "53 59 78")


def test_local_rebuild_matches_published_artifacts(tmp_path):
    report.generate(report.HERE / "pairs.csv", tmp_path)
    for name in ("cohorts.csv", "paired_outcomes.csv", "comparison.svg", "provenance.json"):
        assert (tmp_path / name).read_bytes() == (report.HERE / name).read_bytes()
    provenance = json.loads((tmp_path / "provenance.json").read_bytes())
    assert hashlib.sha256((report.HERE / "pairs.csv").read_bytes()).hexdigest() == provenance["pairs_csv_sha256"]
    chart = ET.parse(tmp_path / "comparison.svg")
    assert chart.getroot().tag == "{http://www.w3.org/2000/svg}svg"
    assert all(x in list(chart.getroot().itertext()) for x in (
        "Accuracy (%)", "Macro tokens per forward", "Pooled decoder TE (%)", "Original 30", "All 90"))


def test_route_bills_reconcile_independently_with_published_pairs():
    result = json.loads((report.HERE / "route_bills.json").read_bytes())
    pairs = read("pairs.csv")
    for label, rows in (("original30", pairs[:30]), ("new60", pairs[30:]), ("frozen90", pairs)):
        output = result[label]
        parts = output["macro_TPF_accounting_terms"]
        assert output["requests"] == len(rows)
        for method, key in (("q512", "q512_decoder_F_by_route"), ("w2", "w2_decoder_F_by_active_block_count")):
            assert sum(output[key].values()) == sum(int(r[method + "_decoder_F"]) for r in rows)
        arm = lambda r, k: tuple(int(r[k + "_" + col]) for col in ("N", "decoder_F", "encoder_F"))
        for j, term in enumerate(("N", "decoder_F", "encoder_F")):
            assert sum(arm(r, "q512")[j] - arm(r, "w2")[j] for r in rows) == output["q512_minus_w2_totals"][term]
            assert parts[term] == pytest.approx(mean(route_bills.split_tpf(arm(r, "q512"), arm(r, "w2"))[term] for r in rows))
        delta = mean(int(r["q512_N"])/int(r["q512_F"]) - int(r["w2_N"])/int(r["w2_F"]) for r in rows)
        assert sum(parts.values()) == pytest.approx(delta)
        assert output["macro_TPF_q512_minus_w2"] == pytest.approx(delta)


def test_accounting_terms_change_only_for_changed_metric():
    assert route_bills.split_tpf((12, 3, 1), (8, 3, 1)) == {"N": 1, "decoder_F": 0, "encoder_F": 0}
    assert route_bills.split_tpf((12, 3, 1), (12, 5, 1)) == {"N": 0, "decoder_F": 1, "encoder_F": 0}
