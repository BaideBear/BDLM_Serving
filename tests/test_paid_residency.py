import json

import pytest

from tools.residency_confirmation import compare_ibs, digest, summarize, with_ibs
from tools.stage_paid_residency import placements


@pytest.mark.parametrize("q", (32, 64, 128))
def test_each_registered_panel_once(q):
    ids = [i for phase in ("six", "confirm", "assist")
           for offer, cases in placements(phase).values() if offer == q for i in cases]
    assert sorted(ids) == list(range(90))


def test_macro_not_pooled_tpf():
    def pair(i, n, f, q, a, b):
        rows = dict(N=n, F=f, decoder_Q=q, encoder_F=0)
        return dict(index=i, control=dict(rows, correct=a), treatment=dict(rows, correct=b),
                    triggers=i, ids_equal=False)
    a = pair(0, 12, 2, 24, True, False)
    b = pair(1, 12, 6, 72, False, True)
    summary = summarize([a, b])
    assert summary["arms"]["control"]["macro_TPF"] == 4
    assert summary["arms"]["control"]["pooled_TE"] == .25
    assert summary["improved"] == [1] and summary["regressed"] == [0]
    with pytest.raises(ValueError, match="duplicate"):
        summarize([a, a])


def test_ibs_pairs_use_original_identity_and_cap(tmp_path):
    ledger = tmp_path / "ledger.ndjson"
    rows = [dict(index=i, task_id=f"set/{i}", seed=i+17, dataset="set", prompt_sha256=str(i),
                 ibs=dict(N=10, F=5, Q=40, correct=False, max_decoder_Q=8, status="success"))
            for i in range(90)]
    ledger.write_text("".join(json.dumps(r)+"\n" for r in rows))
    expected = dict(ledger_sha256=digest(ledger))
    pair = dict(index=2, control=dict(rows[2], offer=8), treatment=dict(correct=True, N=9, F=4))
    joined = with_ibs([pair], ledger, expected)
    group = dict(arms=dict(ibs=dict(requests=1, N=10, F=5, Q=40, correct=0, macro_TPF=2, pooled_TE=.25)))
    summary = compare_ibs(joined, group)
    assert summary["candidate_correct_only"] == [2] and summary["candidate_TPF_greater"] == 1
    with pytest.raises(ValueError, match="cohort"):
        compare_ibs(joined, {"arms": {"ibs": dict(group["arms"]["ibs"], N=11)}})
    with pytest.raises(ValueError, match="ledger"):
        with_ibs([pair], ledger, dict(ledger_sha256="bad"))
    for field, bad, reason in (("prompt_sha256","different","request"),("offer",7,"bill")):
        changed = dict(pair, control={**pair["control"],field:bad})
        with pytest.raises(ValueError, match=reason):
            with_ibs([changed], ledger, expected)
