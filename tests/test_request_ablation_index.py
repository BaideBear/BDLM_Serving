import csv
from io import StringIO

from tools.request_ablation_index import OUT, make


def test_archived_panels_preserve_experiment_identity():
    text = make()
    assert text == OUT.read_text()
    data = list(csv.DictReader(StringIO(text)))
    full = {(r["series"], r["model"], r["q"], r["arm"]): r
            for r in data if r["cohort"] == "all90"}
    assert len(full) * 3 == len(data) == 570
    q4 = [full["ordered_parent_matrix", "llada21", "4", f"S p={p}"] for p in ("0", "1/8")]
    assert all(q4[0][k] == q4[1][k] for k in ("correct", "macro_TPF", "decoder_TE_fraction"))
    assert full["ordered_parent_matrix", "gemma", "128", "S p=1/4"]["correct"] == "88"
    assert full["release_not_ablation", "gemma", "128", "Fixed Request v1"]["correct"] == "82"
    assert full["frontier_mask_threshold", "llada21", "16", "0.85"]["correct"] == "77"
    assert full["early_global_mask_threshold", "llada21", "16", "0.5"]["correct"] == "42"
    assert full["flow_w1_mask_threshold", "llada21", "32", "0.45"]["correct"] == "79"
    assert full["compact_w2_open_threshold", "llada21", "64", "0.8"]["correct"] == "77"
