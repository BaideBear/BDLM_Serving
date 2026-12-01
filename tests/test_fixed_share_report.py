import csv
import json
from pathlib import Path

import pytest

from tools.fixed_share_report import COHORTS, SHARES, UNIFORM, UNIFORM_LAWS, load_rows, plot, tables


@pytest.fixture
def matrix(tmp_path):
    # Deliberately artificial records for exercising the report, never published.
    files = []
    for model, qs in SHARES.items():
        tiers = {}
        for q, arms in qs.items():
            groups = {}
            for cohort, (_, n) in COHORTS.items():
                groups[cohort] = {"arms": {a:dict(n=n, correct=n//2, macro_TPF=1.25, N=n, F=n,
                                                       decoder_Q=n*4, pooled_TE=.25) for a in arms}}
            tiers[str(q)] = {"cohorts":groups}
        p = tmp_path / (model + ".json")
        p.write_text(json.dumps(dict(model=model,tiers=tiers)))
        files.append(p)
    return files


def test_table_and_plot(matrix, tmp_path):
    data = load_rows(matrix)
    assert len(data) == (24+16)*3
    assert ("gemma",512,"IBS capped","","frozen90") not in data
    assert ("gemma",512,"IBS nominal","","frozen90") in data
    tables(data,tmp_path)
    with (tmp_path/"fixed-share-comparison.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 120 and all(Path(r["source"]).name for r in rows)
    assert sum(r["method"] == "Native" and r["cohort"] == "frozen90" for r in rows) == 2
    text = (tmp_path/"fixed-share-comparison.md").read_text()
    assert "| LLaDA 2.1 | 4 | 0, 1/8, 1/4 |" in text and "TE vs control" in text
    plot(data,tmp_path)
    assert (tmp_path/"fixed-share-comparison.png").stat().st_size > 1024
    assert (tmp_path/"fixed-share-values.png").stat().st_size > 1024


def test_reject_incomplete_or_duplicate(matrix, tmp_path):
    with pytest.raises(ValueError,match="not complete"):
        load_rows(matrix[:1])
    with pytest.raises(ValueError,match="conflicting repeat"):
        load_rows([*matrix,matrix[0]])
    d = json.loads(matrix[0].read_text())
    d["tiers"]["4"]["cohorts"]["all90"]["arms"]["1/8"]["n"] = 89
    bad = tmp_path/"bad.json"
    bad.write_text(json.dumps(d))
    with pytest.raises(ValueError,match="invalid study point"):
        load_rows([bad,matrix[1]])


def test_uniform_requires_each_real_budget_share(matrix,tmp_path):
    with pytest.raises(ValueError,match="not complete"):
        load_rows(matrix,UNIFORM)
    for file in matrix:
        doc = json.loads(file.read_bytes())
        model = doc["model"]
        ref = next(iter(doc["tiers"].values()))
        for q in UNIFORM[model]:
            t = doc["tiers"].setdefault(str(q),json.loads(json.dumps(ref)))
            for g in t["cohorts"].values():
                old = g["arms"]["0"]
                g["arms"] = {a:old for a in UNIFORM_LAWS}
        file.write_text(json.dumps(doc))
    rows = load_rows(matrix,UNIFORM)
    assert len(rows) == 3*(40+16)
    tables(rows,tmp_path,UNIFORM)
    text = (tmp_path/"fixed-share-comparison.md").read_text()
    assert "40 configurations" in text and "at all ten budgets" in text and "3/8" in text


@pytest.mark.parametrize("field,reason", [("correct","cohort totals"),("F","cohort totals"),
                                          ("macro_TPF","cohort macro TPF")])
def test_reject_split_drift(matrix,field,reason):
    file = matrix[0]
    doc = json.loads(file.read_text())
    doc["tiers"]["4"]["cohorts"]["new60"]["arms"]["0"][field] += 1
    file.write_text(json.dumps(doc))
    with pytest.raises(ValueError,match=reason):
        load_rows(matrix)
