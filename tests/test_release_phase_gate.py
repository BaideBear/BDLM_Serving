import os
from pathlib import Path
import subprocess
import sys

import pytest

from release.phase_gate import acquire


def test_lanes_can_measure_together_and_exclude_grading(tmp_path):
    path = tmp_path / "gate"
    a, b = acquire(path, "measure"), acquire(path, "measure")
    try:
        with pytest.raises(BlockingIOError):
            acquire(path, "score")
    finally:
        os.close(a)
    try:
        with pytest.raises(BlockingIOError):
            acquire(path, "score")
    finally:
        os.close(b)
    grader = acquire(path, "score")
    try:
        with pytest.raises(BlockingIOError):
            acquire(path, "measure")
    finally:
        os.close(grader)


def test_direct_gsm_scorer_refuses_before_opening_inputs(tmp_path):
    root = Path(__file__).resolve().parents[1]
    for cli in ([str(root / "release/gsm8k_workload.py")], ["-m", "release.gsm8k_workload"]):
        proc = subprocess.run(
            [sys.executable, "-m", "release.phase_gate", "measure", "--",
             sys.executable, *cli, "score", "--manifest", "no-manifest",
             "--outputs", "no-answers", "--scorer", "no-scorer",
             "--output", str(tmp_path / "score.json")],
            cwd=root, capture_output=True, text=True)
        assert proc.returncode == 75, proc.stderr
        assert not (tmp_path / "score.json").exists()


def test_nested_offline_guard_inherits_wrapper_lock():
    proc = subprocess.run(
        [sys.executable, "-m", "release.phase_gate", "score", "--", sys.executable, "-c",
         "from release.phase_gate import offline_scoring; import os\n"
         "with offline_scoring(): assert os.environ['CUDA_VISIBLE_DEVICES'] == ''"],
        cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
