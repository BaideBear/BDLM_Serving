from copy import deepcopy

import pytest

from experiments.t2t.serving_slots.ordered_p import gemma_h0_ibs_q64 as audit


def one_ibs_block():
    trace = []
    for start in range(0, 256, 64):
        rows = list(range(start, start + 64))
        for paying in (False, True):
            trace.append(dict(block=0, step=len(trace), tick=len(trace), positions=rows, q=64, offer=64,
                              proposed_q=65 if paying and start == 0 else 64,
                              admitted=[] if paying else rows, accepted=0 if paying else 64,
                              ready=start + (64 if paying else 0), cross=0, visible_end=start + 64))
    return dict(policy="ibs_cap_64", status="success", trace=trace,
                events=[("encoder", 14)] + [("decoder", 64)] * len(trace),
                generation_forwards=len(trace), generation_query_rows=512,
                generation_physical_padded_rows=512, max_q=64, max_decoder_q=64)


def test_ibs_distinguishes_ordinary_drain_and_post_admission_close():
    work, events, binds = audit.ibs_work(one_ibs_block())
    assert dict(work) == dict(ordinary_sample_F=4, ordinary_sample_Q=256, ordinary_no_sample_F=3,
                              ordinary_no_sample_Q=192, close_F=1, close_Q=64)
    assert events["admissions"] == events["admissions_paid"] == events["sampled_rows"] == 256
    assert events["admissions_paid_in_ordinary_no_sample"] == 192
    assert events["accepted_id_edits_paid"] == events["revocations_paid"] == 0
    assert dict(binds) == {"calls": 1, "proposed_rows_removed": 1}


def test_ibs_rejects_payment_skipped_before_sampling():
    bad = deepcopy(one_ibs_block())
    bad["trace"].pop(1)
    bad["events"].pop()
    bad["generation_forwards"] -= 1
    for key in ("generation_query_rows", "generation_physical_padded_rows"):
        bad[key] -= 64
    for step, event in enumerate(bad["trace"]):
        event["step"] = event["tick"] = step
    with pytest.raises(ValueError, match="mandatory replay|next-payment"):
        audit.ibs_work(bad)


def test_ordered_counts_only_physical_calls_and_root_payment_keys():
    counts = {}
    for route, values in {
        "cold/sparse": (1, 48, 48, 1), "cold/drain": (1, 64, 0, 0),
        "fused_close/verify_paid": (1, 12, 0, 0),
    }.items():
        counts.update({f"{route}/{k}": v for k, v in zip(("F", "Q", "sampled_Q", "clock"), values)})
    counts.update({"cold/drain/paid/admit/Q": 9, "fused_close/verify_paid/paid/admit/Q": 5,
                   "cold/drain/paid/admit/next/fused_close/verify_paid/Q": 1,
                   "cold/drain/paid/edit/Q": 2, "cold/drain/paid/revoke/Q": 3})
    work, events = audit.ordered_work(dict(bill={"encoder_F": 1, "encoder_Q": 256}, counts=counts))
    assert work["ordinary_no_sample_Q"] == 64
    assert work["ordinary_sample_Q"] == events["sampled_rows"] == 48
    assert work["close_Q"] == 12
    assert events["admissions"] == events["admissions_paid"] == 14
    assert events["admissions_paid_in_ordinary_no_sample"] == 9
    assert events["accepted_id_edits_paid"] == 2
    assert events["revocations_paid"] == 3


def test_symmetric_tpf_decomposition_and_total_q():
    ordered = dict(correct=True, N=90, F=15, decoder_Q=40, total_Q=40)
    ibs = dict(correct=False, N=100, F=10, decoder_Q=60, total_Q=316)
    result = audit.pair(0, ordered, ibs, "1", "2", {})
    assert result["delta"] == dict(N=-10, F=5, decoder_Q=-20, total_Q=-276)
    assert sum(result["TPF_delta"].values()) == pytest.approx(90/15 - 100/10)
    reverse = audit.pair(0, ibs, ordered, "1", "2", {})
    assert all(result["TPF_delta"][k] == -reverse["TPF_delta"][k] for k in result["TPF_delta"])
