import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from experiments.t2t.serving_slots.ordered_p import full2b_runner as runner


def args(**overrides):
    base = dict(
        model="llada21",
        checkpoint=Path("/nonexistent"),
        samples=Path("/nonexistent"),
        reference=None,
        index=0,
        indices=(0,),
        out=Path("/tmp/full2b-should-not-exist"),
        gate_control=False,
        gpu_uuid=None,
        confirm_own_card=False,
        skip_idle_check=False,
        idle=None,
    )
    base.update(overrides)
    return SimpleNamespace(**base)


def test_run_requires_explicit_card_confirmation():
    with pytest.raises(SystemExit):
        runner.run(args(confirm_own_card=False))


def test_run_requires_gpu_uuid():
    with pytest.raises(SystemExit):
        runner.run(args(confirm_own_card=True, gpu_uuid=None))


def test_run_requires_matching_visible_device(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-other")
    with pytest.raises(SystemExit):
        runner.run(args(confirm_own_card=True, gpu_uuid="GPU-wanted"))


def test_repo_root_and_sources_exist():
    assert runner.REPO.name == "bdlm-p-only-1130" or (runner.REPO / "pytest.ini").is_file()
    for name in ("full2b_common.py", "full2b_exec.py", "full2b_probe.py"):
        assert (Path(runner.__file__).with_name(name)).is_file()


def test_save_new_is_atomic_and_refuses_overwrite(tmp_path):
    target = tmp_path / "case.json"
    runner._save_new(target, {"index": 0, "correct": True})
    assert json.loads(target.read_text()) == {"index": 0, "correct": True}
    with pytest.raises(FileExistsError):
        runner._save_new(target, {"index": 0})


def _row(index, correct=True, tpf=2.0, te=0.2):
    return dict(
        index=index, correct=correct, N=100, F=50, Q=400, decoder_Q=500,
        TPF=tpf, TE=te, probe=dict(ok=True, dual_events=1, full_ab_events=1,
                                   gate_witness=1),
    )


def test_summary_reports_cohorts_and_probe_counts():
    rows = [_row(i) for i in range(90)]
    out = runner._summarise(rows, "llada21")
    assert out["schema"] == "full2b-v1"
    assert out["original30"]["requests"] == 30
    assert out["new60"]["requests"] == 60
    assert out["full90"]["correct"] == 90
    assert out["full90"]["probe_ok"] is True
    assert out["full90"]["dual_events"] == 90
    assert out["full90"]["full_ab_events"] == 90
    assert out["full90"]["gate_witness"] == 90
    assert out["full90"]["macro_TPF"] == 2.0
    assert out["full90"]["pooled_TE"] == 100 / 500


def test_summary_does_not_hide_probe_failure():
    rows = [_row(i) for i in range(90)]
    rows[7]["probe"]["ok"] = False
    out = runner._summarise(rows, "gemma")
    assert out["full90"]["probe_ok"] is False
