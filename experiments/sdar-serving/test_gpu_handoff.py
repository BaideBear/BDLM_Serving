from importlib import import_module
import fcntl
from types import SimpleNamespace as NS

import pytest

guard = import_module("experiments.sdar-serving.gpu_handoff")


def test_child_cannot_override_qualified_device_or_output(tmp_path):
    for option in ("--dev", "--device=cuda:1", "--gpu", "--mode", "--", "--out"):
        with pytest.raises(ValueError):
            guard.child_args("atlas", 0, tmp_path, [option])
    atlas = guard.child_args("atlas", 4, tmp_path, ["--indices", "0"])
    assert atlas[-4:] == ["--mode", "run", "--device", "cuda:0"]
    optimus = guard.child_args("optimus", 4, tmp_path, ["--batch-size", "32"])
    assert optimus[-4:] == ["--mode", "smoke", "--gpu", "4"]


def test_mixedq_fifo_has_guard_owned_run_mode_and_independent_output(tmp_path):
    args = guard.child_args("mixedq-fifo", 4, tmp_path, ["--indices", "1"])
    assert args[:4] == ["-B", "-u", "-m", "experiments.sdar-serving.mixedq_cli"]
    assert args[-7:] == [
        "--allow-gpu", "--output", str(tmp_path / "mixedq-fifo"),
        "--mode", "run", "--device", "cuda:0",
    ]
    assert str(tmp_path / "atlas") not in args
    for option in ("--output", "--mode=check", "--allow-gpu", "--device=cuda:1"):
        with pytest.raises(ValueError):
            guard.child_args("mixedq-fifo", 4, tmp_path, [option])


def test_stock_w2_is_a_separate_guarded_modelrunner_route(tmp_path):
    args = guard.child_args("stock-w2", 4, tmp_path, ["--indices", "0"])
    assert args[3] == "experiments.sdar-serving.sglang_stock_w2"
    assert args[-7:] == ["--allow-gpu", "--output", str(tmp_path/"stock-w2"),
                         "--mode", "run", "--device", "cuda:0"]


@pytest.mark.parametrize("kind,module,mode,leaf", [
    ("native-smoke", "native_sdar_sglang", "smoke", "native"),
    ("native-fifo", "native_sdar_sglang", "fifo", "native"),
    ("optimus-fifo", "optimus_sdar_fifo", "run", "optimus.json"),
])
def test_native_and_optimus_routes(kind, module, mode, leaf, tmp_path):
    command = guard.child_args(kind, 0, tmp_path, ["--batch-size", "16"])
    assert command[3] == "experiments.sdar-serving." + module
    assert command[-7:] == ["--allow-gpu", "--output", str(tmp_path/leaf),
                            "--mode", mode, "--gpu", "0"]


def test_uuid_lease_and_cuda_runtime_must_all_agree(tmp_path, monkeypatch):
    directory = tmp_path / "state"
    directory.mkdir()
    uuid = guard.UUID[4]
    cuda = NS(device_count=lambda: 1, get_device_properties=lambda i: NS(uuid=uuid[4:]))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", uuid)
    with (directory / "gpu-4.lock").open("w") as lock, (directory / "other").open("w") as wrong:
        monkeypatch.setenv("SDAR_HOLDER_FD", str(wrong.fileno()))
        with pytest.raises(ValueError, match="lease"):
            guard.verify_device(4, torch_module=NS(cuda=cuda), holder=tmp_path)
        monkeypatch.setenv("SDAR_HOLDER_FD", str(lock.fileno()))
        with pytest.raises(ValueError, match="was not locked"):
            guard.verify_device(4, torch_module=NS(cuda=cuda), holder=tmp_path)
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert guard.verify_device(4, torch_module=NS(cuda=cuda), holder=tmp_path) == uuid
        with pytest.raises(ValueError, match="selected by"):
            guard.verify_device(0, torch_module=NS(cuda=cuda), holder=tmp_path)
        cuda.get_device_properties = lambda i: NS(uuid=guard.UUID[0])
        with pytest.raises(ValueError, match="CUDA runtime"):
            guard.verify_device(4, torch_module=NS(cuda=cuda), holder=tmp_path)
