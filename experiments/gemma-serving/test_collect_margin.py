from hashlib import sha256
from importlib import import_module
import json

import pytest

terminal = import_module("experiments.gemma-serving.collect_margin").terminal


def test_only_sealed_observed_ooms_or_complete_runs(tmp_path):
    name = "gm-mixedq-quoted-v2-h20-bs64"
    run = tmp_path / name
    run.mkdir()
    target = run / "64.json"
    seals = tmp_path / "gm-quoted-v2-cells"
    seals.mkdir()
    mark = seals / (name + ".done")
    def write(obj):
        target.write_text(json.dumps(obj))
        mark.write_text(f"{sha256(target.read_bytes()).hexdigest()}  {target}\n")
    assert terminal(tmp_path, 20, 64) is None
    (tmp_path / (name + ".launch.log")).write_text("restored holder 4\n")
    write(dict(status="oom_excluded", stage="measurement", error="OutOfMemoryError('CUDA')"))
    assert terminal(tmp_path, 20, 64)["stage"] == "measurement"
    target.write_text("{}")
    with pytest.raises(ValueError, match="mismatch"):
        terminal(tmp_path, 20, 64)
    write(dict(status="oom_excluded", stage="warmup", error="capacity guard"))
    with pytest.raises(ValueError, match="witnessed"):
        terminal(tmp_path, 20, 64)
    write(dict(status="complete", measured_requests=2048))
    assert terminal(tmp_path, 20, 64) == run
