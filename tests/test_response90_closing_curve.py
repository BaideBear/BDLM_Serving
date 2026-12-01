from pathlib import Path
import pytest

from bdlm_serving.methods.t2t.closing_curve import gemma_close, llada_writeback
from bdlm_serving.methods.t2t.first_step_curve import FirstStepCurve
from tools.response90_closing_curve import cursor_after, fit

DATA = Path(__file__).resolve().parents[1] / "docs/ablations/first-step-response"


def api(model):
    return FirstStepCurve(model, DATA/(model+".csv"), debt_csv=DATA/(model+"-debt-cells.csv"),
                          close_csv=DATA/"gemma-closing-cells.csv" if model == "gemma" else None)


def state(valid, d):
    return dict(head=dict(valid=valid, M=0, U=0, D=d), tail=None, tail_usable=False,
                open_legal=False, settled=True, terminal=False)


def test_ragged_head_exactly_counts_non_special_generated_ids():
    v = dict(ordinary=True, pending_eos=False, ids=(7, 7, 9, 8, 8, 8, 8), eligible=124,
             initialized=127, dirty=124, mask_id=10, eos_ids={7}, special_ids={7, 9, 10})
    r = api("llada21").query_closing(**state(5, 5), work_state=v)
    assert [a["value"] for a in r["rate"]] == [0, 4, 4, 4]
    assert [a["value"] for a in r["paired_delta"]] == [4, 0, 0]
    assert r["plans"][8]["decoder_q"] == 5
    for changes in (dict(ordinary=False), dict(pending_eos=True), dict(initialized=0),
                    dict(dirty=None), dict(ids=(8, 8, 7, 8, 8, 8, 8))):
        assert llada_writeback(8, resident_tail=False, **dict(v, **changes)) is None
    assert llada_writeback(8, resident_tail=True, **v) is None


def test_gemma_debt_overlapping_verification_and_eos_opportunity():
    kw = dict(missing_masks=0, rebuild=False, cursor=0, parked_tail=False, joint=False)
    assert gemma_close(32, dirty=(1 << 33)-1, **kw).verify is None
    assert gemma_close(32, dirty=(1 << 32)-1, **kw).verify == (0, 32)
    p = gemma_close(32, dirty=1 << 255, **kw)
    assert (p.verify, p.kind, p.delivered, p.decoder_q) == ((0, 31), "partial_no_stop", 0, 32)
    assert gemma_close(32, dirty=1 << 255, **dict(kw, parked_tail=True)).delivered == 0
    assert gemma_close(64, dirty=0, **dict(kw, cursor=240)).decoder_q == 16
    assert gemma_close(64, dirty=0, **dict(kw, rebuild=True)) is None
    assert gemma_close(64, dirty=0, **dict(kw, cursor=None)) is None


def test_gemma_api_close_vs_unobserved_cursor_and_missing_plan():
    c = api("gemma")
    v = dict(warm_dirty=0, cold_dirty=0, cursor=224, rebuild=False)
    base = state(256, 0)
    r = c.query_closing(**base, work_state=v)
    assert r["plans"][32]["verify"] == (224, 256)
    assert r["rate"][0]["source"] == "close_cell" and r["rate"][0]["questions"] == 19
    fallback = c.query_closing(**base, work_state=dict(v, cursor=None))
    assert all(x["source"] == "debt_fallback" for x in fallback["rate"])
    assert c.query_closing(**base)["rate"] == fallback["rate"]
    with pytest.raises(ValueError):
        c.query_closing(**base, work_state=dict(v, warm_dirty=1))
    s = state(256, 0)
    s["head"]["U"] = 1
    r = c.query_closing(**s, work_state=dict(v, cold_dirty=1 << 255, cursor=0))
    assert r["rate"][0]["source"] == "exact" and r["rate"][0]["value"] == 0


def test_cursor_tracks_only_settled_mother_transition():
    h = dict(ordinal=1, M=0, rebuild=False)
    assert cursor_after(None, h, 256) == 0
    assert cursor_after((1, h, 1 << 255, 0), h, 32) == 31
    assert cursor_after((1, dict(h, M=1), 0, None), h, 32) == 0
    assert cursor_after((0, h, 0, 255), h, 32) == 0
    with pytest.raises(ValueError):
        cursor_after((1, h, 0, 224), h, 32)


def test_training_keeps_all_held_question_paths_out_of_action_cells():
    cell = (0, 32, "head_only", "no_masks")
    obs = [(i, p, cell, "zero", "partial_eos", None, float(i), True)
           for i in range(8) for p in ("uniform", "native")]
    scores, _ = fit(obs, {0})
    s = next(r for r in scores if r["cohort"] == "full90" and r["path"] == "all")
    assert s["states"] == 16 and s["learned"] == 0 and s["debt_mae"] == s["action_mae"]
