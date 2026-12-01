from types import SimpleNamespace
from pathlib import Path

import pytest

from experiments.t2t.serving_slots.ordered_p.gemma_ordinary_factor import B, Q, install, summarize
from experiments.t2t.serving_slots.ordered_p.gemma_ordinary_factor_receipt import (
    GPU, H0_STAGE, compact, verify_h0_exception,
)


def event(tick, route, *, sample=False, before=(), after=(), changed=(), admit=()):
    return dict(tick=tick, route=route, decoder_Q=2, parts=[
        dict(ordinal=0, rows=[0, 1], sampled=[0, 1] if sample else [],
             dirty_before=before, dirty_after=after, age_before=0, age_after=int(sample),
             admitted=admit, edited=[], revoked=[], input_changed=changed)])


def test_paid_join_reports_only_next_projection_and_tracks_censoring():
    trace = dict(steps=[
        event(0, "sparse", sample=True, after=(0, 1), changed=(0, 1), admit=(0,)),
        event(1, "drain", before=(0, 1)),
        event(2, "verify"),
    ], physical_argmax=[[0, 0], [5, 6], [5, 7]])
    init = [0] * B
    paid = [5, 4] + init[2:]
    counts = summarize(trace, [(init, 0, True), (paid, 2, True), (paid, B, False)])
    assert counts["cold/drain/paid/admit/top_differs_from_paid_input"] == 0
    assert counts["cold/drain/paid/cold_noise/top_differs_from_paid_input"] == 1
    assert counts["cold/drain/paid/admit/next/verify/verify/same_input_top_equal"] == 1
    assert counts["cold/drain/paid/cold_noise/next/verify/verify/top_equal"] == 0
    assert counts["cold/sparse/clock"] == 1 and counts["cold/drain/clock"] == 0
    trace["steps"].pop()
    trace["physical_argmax"].pop()
    censored = summarize(trace, [(init, 0, True), (paid, 2, True)])
    assert censored["cold/drain/paid/admit/no_later_projection"] == 1


def test_missing_payments_fail_closed():
    trace = dict(steps=[event(0, "sparse", sample=True, after=(0,), changed=(0,))],
                 physical_argmax=[[0, 0]])
    with pytest.raises(RuntimeError, match="unpaid terminal"):
        summarize(trace, [([0] * B, 0, True)])


def test_instrumentation_passes_same_arguments_and_detects_rng_movement():
    result, rng, frames = object(), [0], []
    head = SimpleNamespace(sampler=SimpleNamespace(ids=[range(B)]),
                           rows=SimpleNamespace(initialized={0, 1}), can_sample=True)
    head.sampler.ids = [SimpleNamespace(tolist=lambda: list(range(B)))]
    args = ([head], (3, 9), set(), (), (), Q, "drain")

    def apply(*got):
        assert all(a is b for a, b in zip(got, args))
        return result

    req = SimpleNamespace(tick=0, tail=None, rebuild=False, _apply=apply)
    install(req, frames, lambda _: rng[0])
    assert req._apply(*args) is result
    assert frames == [(list(range(B)), 2, True)]

    def change(*_):
        rng[0] += 1
        return result

    req._apply = change
    install(req, [], lambda _: rng[0])
    with pytest.raises(RuntimeError, match="RNG advanced"):
        req._apply(*args)


def test_compact_reducer_reconciles_payment_and_censored_observations():
    label = "warm/drain/paid/warm_noise"
    pair = dict(gpu=GPU, identical=True,
                bill=dict(correct=True, N=1, F=1, decoder_F=1, decoder_Q=2,
                          encoder_F=0, encoder_Q=0, terminal="eos"),
                counts={"warm/drain/F": 1, "warm/drain/Q": 2, label + "/Q": 2,
                        label + "/next/warm/sparse/Q": 1, label + "/no_later_projection": 1})
    assert compact([pair])["bill"]["TE"] == 0.5
    del pair["counts"][label + "/no_later_projection"]
    with pytest.raises(ValueError, match="next projection ledger"):
        compact([pair])


def test_terminal_exception_does_not_apply_to_other_stages_or_exit_codes(tmp_path):
    holder = dict(gpu_uuid=GPU, before_pid=2217168, after_pid=2434423, sole_compute_pid=2434423)
    with pytest.raises(ValueError, match="exact H0 terminal exception"):
        verify_h0_exception(tmp_path, {}, {"worker": 0, "launcher": 70}, holder)
    with pytest.raises(ValueError, match="exact H0 terminal exception"):
        verify_h0_exception(H0_STAGE, {}, {"worker": 0, "launcher": 0}, holder)


def test_guard_worker_verification_needs_neither_cuda_nor_a_holder(tmp_path, monkeypatch, capsys):
    # Flat module layout matches the guarded deployment on n164.
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] /
        "experiments/t2t/serving_slots/ordered_p"))
    import gemma_ordinary_factor_receipt as receipt
    import gemma_ordinary_factor_run as runner

    def check(root, mode):
        assert root == tmp_path and mode == "verify-lane"
        return {"status": "worker_verified_before_handoff"}

    monkeypatch.setattr(receipt, "read", check)
    runner.run("verify-lane", "H0", tmp_path/"H0")
    assert "worker_verified_before_handoff" in capsys.readouterr().out
    with pytest.raises(ValueError, match="H0 output directory"):
        runner.run("verify-lane", "H4", tmp_path/"H4")
