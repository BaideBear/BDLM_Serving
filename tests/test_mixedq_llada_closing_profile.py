import pytest

from tools.mixedq_llada_closing_profile import (
    PHASES, code_fingerprint, compare_abba, evaluate, summarize_bind, summarize_phases,
)


def run(q, seed, *, error=0.0):
    wall = (10 + q/10)*(1 + error)
    wave = dict(profile_prospective_phase="closing", observed_phase="closing",
                actual_Q=q, iteration_wall_ms=wall, forward_cuda_ms=wall-2,
                M2T=2, committed=1, prefill_Q=0,
                requests=[dict(actual_rows=q)])
    return dict(receipt=dict(n=8, seed=seed, queue_sha256=str(seed), target_Q=q, trace_sha256=f"{seed}-{q}"),
                runtime={"gpu": "h4"}, waves=[wave | {"round": i} for i in range(3)])


def test_independent_holdout_has_no_extrapolation():
    train = [run(q, 1) for q in (80, 120, 160)]
    passing = evaluate(train, [run(100, 2), run(140, 2)])
    assert passing["pooled"]["covered"] == 6
    assert passing["pooled"]["errors"]["iter"]["p95_pct"] == pytest.approx(0)
    assert passing["passes_holdout_gate"]
    assert not passing["candidate"]["service_validated"]
    outside = evaluate(train, [run(100, 2), run(161, 2)])
    assert outside["pooled"]["covered"] == 3
    assert not outside["passes_holdout_gate"]


def test_fifo_seed_overlap_and_per_run_error_cannot_pass():
    train = [run(q, 1) for q in (80, 120, 160)]
    with pytest.raises(ValueError, match="FIFO leakage"):
        evaluate(train, [run(100, 1), run(140, 2)])
    report = evaluate(train, [run(100, 2), run(140, 2, error=.2)])
    assert report["pooled"]["covered"] == 6
    assert not report["passes_holdout_gate"]


def test_wall_phase_breakdown_joins_submit_and_readback_without_extrapolating():
    train = [run(q, 1) for q in (80, 120, 160)]
    holdout = [run(q, 2) for q in (100, 170)]
    for arm in train + holdout:
        for wave in arm["waves"]:
            wall = wave["iteration_wall_ms"]
            marks = dict.fromkeys((mark for fields in PHASES.values() for mark in fields), 0.)
            marks["worker_and_bind"] = 8 if arm["receipt"]["seed"] == 2 else 4
            marks["model_submit"] = 2 if arm["receipt"]["seed"] == 2 else 10
            marks["logit_checks_and_kv_ledger"] = wall - marks["worker_and_bind"] - marks["model_submit"]
            wave["phase_wall_ms"] = marks
    report = evaluate(train, holdout)
    covered, outside = summarize_phases((train, holdout), report)
    assert covered["by_phase"]["bind"]["absolute_error"]["p95_ms"] == 4
    assert covered["by_phase"]["submit_through_logits"]["actual"]["p50_ms"] == 12
    assert outside["by_phase"] == {}
    holdout[0]["waves"][0]["phase_wall_ms"]["worker_and_bind"] += 1
    with pytest.raises(ValueError, match="do not partition"):
        summarize_phases((train, holdout), report)


def test_snapshot_paths_do_not_hide_code_drift(tmp_path):
    a, b = tmp_path/"run-a", tmp_path/"run-b"
    manifest = tmp_path/"code.sha256"
    manifest.write_text(f"{'0'*64}  {a}/lib/runner.so\n")
    source = code_fingerprint(manifest, a)
    manifest.write_text(f"{'0'*64}  {b}/lib/runner.so\n")
    assert source == code_fingerprint(manifest, b)
    manifest.write_text(f"{'1'*64}  {b}/lib/runner.so\n")
    assert source != code_fingerprint(manifest, b)


def test_binding_probe_separates_pending_prefills():
    arm = run(480, 1)
    for i, wave in enumerate(arm["waves"]):
        wave["phase_wall_ms"] = {"worker_and_bind": 3+i}
        wave["decoder_bind_split"] = dict(prompt_pending=i == 0, stages={
            name: dict(wall_ms=i+1., thread_ms=.8)
            for name in ("forward_batch", "fa2_plan", "ownership_operands")
        })
    pending, other = summarize_bind([arm])
    assert pending["waves"] == 1
    assert other["waves"] == 2
    assert other["by_stage"]["forward_batch"]["wall_ms"]["p50_ms"] == 2.5
    del arm["waves"][1]["decoder_bind_split"]["stages"]["fa2_plan"]
    with pytest.raises(ValueError, match="missing binding"):
        summarize_bind([arm])


def test_abba_only_pairs_identical_work():
    arms = [run(120, seed, error=i/100) for i, seed in enumerate((1, 2, 2, 1))]
    for i, arm in enumerate(arms):
        arm["receipt"]["trace_sha256"] = str(i)
    paired = compare_abba(arms)
    assert all(arm["identical_work"] for arm in paired["repeats"])
    assert paired["repeats"][0]["median_absolute_paired_pct"]["iter"] == pytest.approx(3)
    arms[3]["waves"][0]["prefill_Q"] = 1
    assert not compare_abba(arms)["repeats"][0]["identical_work"]
