from pathlib import Path

import pytest

from tools.plot_native_budget_targets import CONTROLS_REL, build, sha256

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def report(tmp_path_factory):
    return build(ROOT, output_dir=tmp_path_factory.mktemp("native-targets"))


def test_partial_cohort_mapping_is_complete_and_portable(report):
    rows, points, png, outdir = report
    partial = [r for r in rows if r["method"] == "Close-prefix partial90"]
    assert {r["cohort"] for r in partial} == {"frozen90", "original30", "new60"}
    assert len(partial) == 3
    for r in partial:
        assert r["cohort_n"] == r["cohort_expected"] == r["cohort_valid_pairs"]
        assert r["physical_verified"] is True
    text = points.read_text(encoding="utf-8")
    assert "/private/" not in text
    assert str(ROOT) not in text


def test_two_block_note_is_restricted_to_ibs_rows(report):
    rows, points, png, outdir = report
    two_b = [r for r in rows if int(r["budget"]) == 2 * (32 if r["model"] == "llada21" else 256)]
    assert two_b
    for r in two_b:
        if r["method"].startswith("IBS"):
            assert r["physical_block_note"] == "2B IBS run saturates to one physical block"
        else:
            assert "physical_block_note" not in r


def test_native_targets_are_present_for_all_selected_rows(report):
    rows, points, png, outdir = report
    assert all(r["target_method"] == "Native" for r in rows)
    assert all(r["target_source_repo_relative"] == str(CONTROLS_REL / "block-history90-matrix.csv") for r in rows)
    assert all(float(r["TPF_retention_vs_default_native"]) > 0 for r in rows)
    assert png.is_file()
    assert all(sha256(ROOT / r["source_repo_relative"]) == r["source_sha256"] for r in rows)
    full = {r["method"]: r for r in rows if r["cohort"] == "frozen90"}
    for name, q, correct in (("Compact W2", 64, 78), ("Full candidate window", 16, 76),
                             ("Live prefix 1/4", 64, 85), ("Close-prefix partial90", 128, 88),
                             ("EOS open guard", 512, 85)):
        assert (full[name]["budget"], full[name]["correct"]) == (q, correct)
