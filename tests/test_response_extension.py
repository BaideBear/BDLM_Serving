from collections import Counter
import json

from bdlm_serving.evaluation import response_extension as extension
from bdlm_serving.evaluation.scoring import score


def test_manifest_replays_random_draw_order():
    manifest = json.loads(extension.MANIFEST.read_text())
    rows = manifest["samples"]
    assert [r["index"] for r in rows] == list(range(90, 180))
    assert len({r["task_id"] for r in rows}) == 90
    for name, count in (("mmlu", 60), ("mbpp", 30)):
        source = manifest["sources"][name]
        pool = [r for r in rows if r["dataset"] == name]
        assert [r["source_index"] for r in pool] == extension.sample_indices(
            source["population"], count, source["seed"]
        )
        assert len({r["source_index"] for r in pool}) == count
    assert manifest["sources"]["mmlu"]["subject_counts"] == Counter(
        r["subject"] for r in rows if r["dataset"] == "mmlu"
    )


def test_mmlu_scores_a_single_option_only():
    task = {"dataset": "mmlu", "reference": "B"}
    assert score("Answer: B.", task)["correct"]
    assert not score("A or B", task)["correct"]
    assert not score("C", task)["correct"]
