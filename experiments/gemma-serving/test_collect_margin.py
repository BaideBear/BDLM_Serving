from hashlib import sha256
from importlib import import_module
import json

import pytest

terminal = import_module("experiments.gemma-serving.collect_margin").terminal
paired = import_module("experiments.gemma-serving.collect_margin").paired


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


def test_pair_does_not_confuse_different_ids_with_different_lengths(tmp_path):
    def cell(pct, output, extra_wave=False):
        run = tmp_path / str(pct)
        run.mkdir()
        (run / "gpu.uuid").write_text(f"GPU-00000000-0000-0000-0000-{pct:012x}\n")
        (run / "code.sha256").write_text("1"*64 + "  runner.py\n")
        path = run / "2-measurement.json"
        wave = dict(active=["r"], admitted=["r"], completed=["r"], decoder_q=4, decoder_forwards=1)
        report = dict(contract_sha256="same", measurement_input_sha256="same",
                      input_manifest_sha256="same", time_sha256="t", response_sha256="r",
                      request_order=["r"], results=[dict(
                          rid="r", output_ids=output, stop="eos", committed_tokens=2,
                          decoder_q=8 if extra_wave else 4, decoder_forwards=1+int(extra_wave),
                          decoder_m2t=2)], dispatches=[wave])
        if extra_wave:
            report["dispatches"] = [dict(wave, completed=[]), dict(wave, admitted=[])]
        path.write_text(json.dumps(report))
        return dict(method="mixedq", status="measured", batch_size=2, run=run.name,
                    headroom_percent=pct, result_sha256=sha256(path.read_bytes()).hexdigest())
    a, b = cell(0, [11, 12]), cell(10, [12, 11], True)
    out = paired(tmp_path, a, b)
    assert out["different_requests"] == dict(output_ids=1, stop=0, committed_tokens=0,
                                              decoder_q=1, decoder_forwards=1, decoder_m2t=0, any=1)
    assert out["different_waves_by_ordinal"]["completed"] == 1
    assert out["unmatched_trailing_waves"] == 1
    assert out["same_physical_gpu"] is False
    with pytest.raises(ValueError, match="changed since audit"):
        paired(tmp_path, a, dict(b, result_sha256="wrong"))
    (tmp_path / b["run"] / "gpu.uuid").write_bytes((tmp_path / a["run"] / "gpu.uuid").read_bytes())
    assert paired(tmp_path, a, b)["same_physical_gpu"] is True
    (tmp_path / b["run"] / "code.sha256").write_text("2"*64 + "  runner.py\n")
    with pytest.raises(ValueError, match="different code manifests"):
        paired(tmp_path, a, b)
