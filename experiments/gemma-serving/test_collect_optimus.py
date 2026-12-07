from importlib import import_module
from hashlib import sha256
import json

import pytest

check_rows = import_module("experiments.gemma-serving.collect_optimus").check_rows
verified_oom = import_module("experiments.gemma-serving.collect_optimus").verified_oom


def phase(owners):
    groups = [dict(rid=rid, q=q, q_source=source) for rid, q, source in owners]
    n = sum(g["q"] for g in groups)
    return dict(physical_forwards=1, physical_q_total=n, reconciliation={"ok": True},
                m2t_complete=True, waves=[dict(physical_forward=1, decoder_q=n,
                rows_agree=True, active=len(groups), groups=groups)])


def test_measured_row_sources():
    check_rows(phase([("a", 32, "single_request_wave")]))
    check_rows(phase([("a", 32, "decoder_ownership"), ("b", 64, "decoder_ownership")]))


def test_client_occupancy_is_not_physical_occupancy():
    report = phase([("a", 8, "single_request_wave")])
    report.update(batch_size=2, window=dict(started_ns=10, ended_ns=20),
                  requests=[dict(arrival_ns=10, finish_ns=20),
                            dict(arrival_ns=11, finish_ns=15),
                            dict(arrival_ns=15, finish_ns=18)])
    report["waves"][0]["work_remaining_after"] = 1
    summary = import_module("experiments.gemma-serving.collect_optimus").refill_diagnostic(report)
    assert summary["client_full_wall_fraction"] == 0.7
    assert summary["queued_forward_hist"] == {1: 1}
    assert summary["partial_while_queued"] == 1


@pytest.mark.parametrize("field", ["ambiguous_split", "physical_q", "physical_f",
                                   "duplicate_owner", "input_row_mismatch", "missing_m2t"])
def test_invalid_rows_are_not_exportable(field):
    p = phase([("a", 32, "decoder_ownership"), ("b", 64, "decoder_ownership")])
    w = p["waves"][0]
    if field == "ambiguous_split":
        w["groups"][0]["q_source"] = "single_request_wave"
    elif field == "physical_q":
        w["groups"][1]["q"] -= 1
    elif field == "physical_f":
        p["physical_forwards"] += 1
    elif field == "duplicate_owner":
        w["groups"][1]["rid"] = "a"
    elif field == "input_row_mismatch":
        w["rows_agree"] = False
    else:
        p["m2t_complete"] = False
    with pytest.raises(ValueError):
        check_rows(p)


@pytest.mark.parametrize("fault", [None, "timeout", "unrestored", "phase",
                                   "different_release", "not_typed", "tampered"])
def test_export_oom_only_with_terminal_evidence(tmp_path, fault):
    binding = dict(batch_size=64, mode="formal", release_sha256="release")
    journal = dict(binding, ok=False, holder_restored=fault != "unrestored",
                   restoration_required=False, gpu_started=True, formal_exit_code=1)
    error = dict(oom_witnessed=True, status="oom", exception_type=(
        "builtins.RuntimeError" if fault == "not_typed" else "torch.OutOfMemoryError"))
    outcome = dict(binding, **error, formal_result=False, packed_observer=False, stage="measurement")
    phase = dict(binding, **error, phase="measurement")
    if fault == "different_release":
        outcome["release_sha256"] = "other"
    if fault == "phase":
        phase.update(status="not_started")
    digest = lambda p: sha256(p.read_bytes()).hexdigest()
    records = {"formal-outcome.json": outcome, "handoff.json": journal, "measurement-receipt.json": phase}
    for name, record in records.items():
        (tmp_path / name).write_text(json.dumps(record))
    terminal = dict(binding, status="timeout" if fault == "timeout" else "failed",
                    backend_launched=True, holder_restored=True, formal_result=False,
                    phases={"measurement": {"terminal_status": "oom"}},
                    files={name: digest(tmp_path / name) for name in records})
    (tmp_path / "formal-guard-receipt.json").write_text(json.dumps(terminal))
    if fault == "tampered":
        (tmp_path / "formal-outcome.json").write_text(json.dumps(outcome) + "\n")
    args = (tmp_path, binding, journal, lambda p: json.loads(p.read_bytes()), digest)
    if fault is not None:
        with pytest.raises(ValueError):
            verified_oom(*args)
    else:
        record = verified_oom(*args)
        assert record["status"] == "oom" and record["stage"] == "measurement"
        assert "tpf" not in record and "tokens_per_second" not in record
