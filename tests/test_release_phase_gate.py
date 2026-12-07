import os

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
