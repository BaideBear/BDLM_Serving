"""CPU-only queue safety: order, PID identity, handoff and no OOM retry."""
from importlib import import_module
import json

import pytest

matrix = import_module("experiments.gemma-serving.native_matrix")


def test_only_authorized_gpu0_wrapper_and_batch_sizes_can_launch():
    for bs in (16, 32, 4, 2):
        label = f"gm-native-fifo-bs{bs}-formal-v1"
        assert matrix.run_command(bs, label) == [
            "bash", "experiments/gemma-serving/mixedq_run.sh", "0", str(bs), "formal", label, "native"]
    for bs in (64, 8, 3):
        with pytest.raises(ValueError, match="only permits"):
            matrix.run_command(bs, "forbidden")
    with pytest.raises(ValueError):
        matrix.run_command(16, "bad;label")


def test_owned_descendants_exclude_foreign_process_and_reused_guard_pid(monkeypatch):
    guard = matrix.Process(100, 1, 10)
    rows = {100: guard, 101: matrix.Process(101, 100, 11),
            102: matrix.Process(102, 101, 12), 200: matrix.Process(200, 1, 20)}
    monkeypatch.setattr(matrix, "process", rows.get)
    assert matrix.descendant(102, guard)
    assert not matrix.descendant(200, guard)
    rows[100] = matrix.Process(100, 1, 999)
    assert not matrix.descendant(102, guard)


def test_guard_exit_alone_cannot_authorize_handoff_without_restored_holder(monkeypatch):
    monkeypatch.setattr(matrix, "holder_snapshot", lambda uuid: None)
    monkeypatch.setattr(matrix, "gpu_pids", lambda: (999,))
    with pytest.raises(matrix.QueueStopped, match="exclusive verified"):
        matrix.wait_for_handoff(None, "expected")


def test_advancing_exclusive_holder_is_required_before_launch(monkeypatch):
    replies = iter([
        {"pid": 8, "heartbeat": {"iterations": 100}},
        {"pid": 8, "heartbeat": {"iterations": 101}},
    ])
    monkeypatch.setattr(matrix, "holder_snapshot", lambda uuid: next(replies))
    monkeypatch.setattr(matrix.time, "sleep", lambda seconds: None)
    assert matrix.wait_for_handoff(None, "expected")["iterations"] == 101


def test_foreign_compute_stops_queue_while_authorized_guard_is_running(monkeypatch):
    guard = matrix.Process(10, 1, 1)
    monkeypatch.setattr(matrix, "process", lambda pid: guard)
    monkeypatch.setattr(matrix, "gpu_pids", lambda: (999,))
    monkeypatch.setattr(matrix, "descendant", lambda pid, guard: False)
    monkeypatch.setattr(matrix, "registered_holder_pid", lambda uuid: None)
    with pytest.raises(matrix.QueueStopped, match="third-party"):
        matrix.wait_for_handoff(guard, "expected")


def test_transient_foreign_pid_is_not_erased_by_later_clean_holder(monkeypatch):
    monkeypatch.setattr(matrix, "descendant", lambda pid, guard: False)
    monkeypatch.setattr(matrix, "registered_holder_pid", lambda uuid: 8)
    with pytest.raises(matrix.QueueStopped, match="third-party"):
        matrix.check_compute((8, 999), None, "expected")
    with pytest.raises(matrix.QueueStopped, match="third-party"):
        matrix.check_compute((999,), None, "expected")
    # Registered startup holder may be observed before readiness/heartbeat.
    matrix.check_compute((8,), None, "expected")


def test_wrapper_runtime_is_read_without_running_handoff(tmp_path):
    script = tmp_path / "experiments/gemma-serving/mixedq_run.sh"
    script.parent.mkdir(parents=True)
    script.write_text("r=/cluster/root\nd=$r/runtime/frozen\n")
    assert matrix.wrapper_runtime(tmp_path) == matrix.Path("/cluster/root/runtime/frozen")
    script.write_text("r=$UNVERIFIED\nd=$r/runtime/frozen\n")
    with pytest.raises(matrix.QueueStopped, match="verify"):
        matrix.wrapper_runtime(tmp_path)


def test_registered_starting_holder_identity_does_not_imply_ready(monkeypatch):
    live = matrix.Process(123, 1, 456)
    state = dict(running=False, phase="starting", pid=123,
                 instance=dict(gpu=0, gpu_uuid="expected", pid=123,
                               uid=matrix.os.getuid(), start_ticks=456))
    monkeypatch.setattr(matrix, "checked", lambda *args, **kwargs: json.dumps([state]))
    monkeypatch.setattr(matrix, "process", lambda pid: live)
    assert matrix.registered_holder_pid("expected") == 123
    assert matrix.holder_snapshot("expected") is None
    # A stale registration with the same PID cannot identify a reused process.
    state["instance"]["start_ticks"] = 455
    assert matrix.registered_holder_pid("expected") is None


def test_nonadvancing_holder_cannot_authorize_next_experiment(monkeypatch):
    state = {"pid": 8, "heartbeat": {"iterations": 100}}
    monkeypatch.setattr(matrix, "holder_snapshot", lambda uuid: state)
    monkeypatch.setattr(matrix.time, "sleep", lambda seconds: None)
    with pytest.raises(matrix.QueueStopped, match="did not advance"):
        matrix.wait_for_handoff(None, "expected")


def test_existing_oom_is_found_without_confusing_bs2_with_bs32(tmp_path):
    failure = tmp_path / "gm-native-fifo-bs32-formal-v1" / "fifo/failure.json"
    failure.parent.mkdir(parents=True)
    failure.write_text(json.dumps({"status": "oom_excluded"}))
    assert matrix.previous_oom(tmp_path, 32) == failure
    assert matrix.previous_oom(tmp_path, 2) is None
