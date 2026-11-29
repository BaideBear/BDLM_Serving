from copy import deepcopy

import pytest

from experiments.t2t.serving_slots.ordered_p import gemma_q512_s_run as run
from experiments.t2t.serving_slots.ordered_p import gemma_q512_s_seal as seal
from experiments.t2t.serving_slots.ordered_p.gemma_q512_s import geometry, terminal


def test_absolute_geometry_only_narrows_at_cap():
    assert geometry(33, 0, 2048) == tuple(range(33, 545))
    assert geometry(33, 6, 2048) == tuple(range(1569, 2081))
    assert geometry(33, 7, 2048) == tuple(range(1825, 2081))
    with pytest.raises(RuntimeError):
        geometry(33, 8, 2048)


def test_terminal_is_first_paid_eos_not_sampled_or_partial():
    assert terminal([7] * 40 + [50] + [7] * 215, {1, 50, 106}) == 41
    assert terminal([7] * 256, {1, 50, 106}) is None
    with pytest.raises(RuntimeError, match="full head"):
        terminal([50], {1, 50, 106})


def fixture():
    b, q, start = 256, 512, 17
    positions = list(geometry(start, 0, 2048))
    draft = [7, 50] + [8] * 254
    top = draft + [1] * b
    part = dict(rows=list(range(b)), age_before=0, age_after=1, sampled=list(range(b)))
    head = dict(part, ordinal=0)
    tail = dict(part, ordinal=1)
    common = dict(q=q, ordinal=0, offer=q, positions=positions, encoded=False,
                  epoch_refresh=False, open_F=0, sampled_head_eos=False)
    sample = dict(common, tick=0, route="s_full_sample", joint_admission=True,
                  parts=[head, tail], dirty_before_absolute=[], written_absolute=[start],
                  dirty_after_absolute=[start])
    verify = dict(common, tick=1, route="s_full_verify", joint_admission=False,
                  sampled_head_eos=True, verified_eos_end=2, promoted=None, discarded=[1],
                  verified_head_ids=draft, dirty_before_absolute=[start], written_absolute=[],
                  dirty_after_absolute=[], parts=[dict(p, sampled=[], age_before=1)
                                                  for p in [head, tail]])
    return dict(trace=[sample, verify], origin=start, input_ids=[2]*start, cap=2048,
                output=[7, 50], widths=[q, q], pos=[positions, positions], tops=[top, top],
                phys=[("encoder", start), ("decoder", q), ("decoder", q)],
                enc=[([2]*start, list(range(start)))], proj={i: [q, q] for i in range(85)},
                expert_tape=[{"expert_group_calls": 60}]*2,
                projection_tape=[dict(mask_layers=30)]*2)


def test_paid_eos_discards_uncommitted_successor():
    r = run.audit(**fixture())
    assert (r["decoder_F"], r["decoder_Q"], r["encoder_F"]) == (2, 1024, 0)
    assert r["measured_eos"] == 2 and r["sampled_eos_while_dual"] == 1


@pytest.mark.parametrize("field, bad, message", [
    ("open_F", 1, "OPEN accounting"),
    ("verified_eos_end", 1, "Unverified EOS"),
    ("dirty_before_absolute", [], "debt"),
    ("joint_admission", True, "OPEN accounting"),
    ("route", "open32", "Unexpected route"),
])
def test_mutated_receipt_fails_closed(field, bad, message):
    r = deepcopy(fixture())
    r["trace"][-1][field] = bad
    with pytest.raises(RuntimeError, match=message):
        run.audit(**r)


def test_actual_layer_width_mismatch_is_not_an_offer():
    r = fixture()
    r["proj"][84][-1] = 256
    with pytest.raises(RuntimeError, match="QKV bill"):
        run.audit(**r)


def sealed_fixture():
    f = fixture()
    for j, e in enumerate(f["trace"]):
        dirty = [0] if j == 1 else []
        e["parts"][0].update(phase="verify" if j else "sample", dirty_before=dirty,
                             dirty_after=[] if j else [0], input_changed=[] if j else [0])
        e["parts"][1].update(phase="drain" if j else "sample", dirty_before=[], dirty_after=[])
        e.setdefault("discarded", [])
        e.setdefault("promoted", None)
    row = run.audit(**f)
    row.update(cap=f["cap"], trace=f["trace"], output_ids=f["output"], encoder=[],
               projection=[dict(mask_layers=30, sc_rows=[0, 0]), dict(mask_layers=30, sc_rows=[256, 256])])
    return row


def test_archive_replay_rejects_unverified_delivery():
    row = sealed_fixture()
    seal.verify_work(row, 17)
    row["output_ids"][0] = 99
    with pytest.raises(RuntimeError, match="Output, encoder or work"):
        seal.verify_work(row, 17)


def test_cohorts_keep_macro_tpf_and_pooled_decoder_te_distinct():
    rows = []
    for i in range(90):
        # Asymmetric requests make pooled N/F visibly different from macro TPF.
        d, n = (1, 10) if i < 30 else (2, 2)
        arm = dict(N=n, F=d+1, decoder_F=d, decoder_Q=512*d, encoder_F=1,
                   encoder_Q=256, Q=512*d+256, correct=1)
        rows.append(dict(index=i, **{label: arm for label in seal.LABELS}))
    res = seal.cohorts(rows)
    m = res["all90"]["metrics"]["S_Q512"]
    assert [res[c]["metrics"]["S_Q512"]["cases"] for c in ("original30", "new60", "all90")] == [30, 60, 90]
    assert m["macro_TPF"] == pytest.approx((30*5+60*(2/3))/90)
    assert m["pooled_decoder_TE"] == 420/76800
