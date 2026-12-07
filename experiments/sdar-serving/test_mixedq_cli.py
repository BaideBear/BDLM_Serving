from importlib import import_module
import json
from types import SimpleNamespace

import numpy as np
import pytest


cli = import_module("experiments.sdar-serving.mixedq_cli")


def test_guarded_mixedq_command_parses(tmp_path):
    guard = import_module("experiments.sdar-serving.gpu_handoff")
    inputs = [arg for name in ("timing", "gains", "checkpoint", "checkout", "corpus", "reference")
              for arg in ("--"+name, str(tmp_path/name))]
    inputs += [arg for name in ("timing", "gains", "atlas") for arg in ("--"+name+"-sha256", "a"*64)]
    command = guard.child_args("mixedq-fifo", 4, tmp_path, [*inputs, "--batch", "256"])
    assert command[:4] == ["-B", "-u", "-m", cli.__name__]
    parsed = cli.parse_args(command[4:])
    assert parsed.allow_gpu and parsed.mode == "run" and parsed.device == "cuda:0"
    assert parsed.batch == 256 and parsed.output == tmp_path/"mixedq-fifo"


def test_replay_binds_measured_input_order(monkeypatch):
    native = import_module("experiments.sdar-serving.native_fifo")
    plans = {phase: [cli.mixedq_fifo.Admission(f"{phase}:{i}", (i,), 512, i) for i in range(n)]
             for phase, n in (("warmup", 256), ("measurement", 2048))}
    for phase, plan in plans.items():
        baseline = [[r.rid, r.input_ids, r.seed, r.max_new_tokens] for r in plan]
        monkeypatch.setitem(cli.PHASE_SHA, phase, native.canonical_sha256(baseline))
    monkeypatch.setattr(cli.mixedq_fifo, "phase_plan", lambda frozen, phase: plans[phase])
    assert cli.check_replay(None)["measurement"]["count"] == 2048
    plans["measurement"].reverse()
    with pytest.raises(ValueError, match="measurement"):
        cli.check_replay(None)


def test_report_distinguishes_wave_m2t_delivery_and_participation():
    result = dict(decoder_forwards=3, decoder_query_rows=16, decoder_m2t=6,
                  decoder_request_participations=4, committed_non_special_tokens=5,
                  wall_seconds=2, completed_requests=2, decoder_occupancy_histogram={1:2,2:1},
                  input_manifest_sha256="test", truncations=0, results=[
                      dict(committed_tokens=3, decoder_m2t=4, decoder_q=12, decoder_forwards=3),
                      dict(committed_tokens=2, decoder_m2t=2, decoder_q=4, decoder_forwards=1)])
    row = cli.metrics(result)
    assert (row["tpf"], row["delivered_tokens_per_second"], row["actual_q_per_participation"]) == (2, 2.5, 4)
    with pytest.raises(ValueError, match="ledger"):
        cli.metrics(dict(result, decoder_occupancy_histogram={1:1, 2:2}))


def test_qualified_inputs_are_model_specific_and_bound_to_batch(tmp_path, monkeypatch):
    cfg = {"architectures": ["SDARForCausalLM"]}
    (tmp_path/"config.json").write_text(json.dumps(cfg))
    table = dict(schema="sdar-fifo-time-input-v1", model="sdar", clock="T_iter_ms", required_batches=[16],
                 runtime=dict(runtime_row_limit=8192, checkpoint_config=cli.policy_timing.fingerprint(cfg)),
                 blocked=[], samples=[dict(concurrency=16,total_q=128,p50_ms=2.)])
    time = tmp_path/"timing.json"
    time.write_text(json.dumps(table))
    path = tmp_path/"gains.npz"
    a = SimpleNamespace(gains=path, atlas_sha256="a"*64, timing=time, timing_sha256=cli.digest(time),
                        batch=16, corpus=None, reference=None, checkpoint=tmp_path)
    monkeypatch.setattr(cli.qualify_inputs, "_qualify", lambda *args: ("fixture", {}))
    vals = np.zeros((33,33,33,5))
    def save(model):
        np.savez_compressed(path, gains=vals, atlas_sha256=a.atlas_sha256, model=model,
                            offers=cli.policy_timing.OFFERS)
        a.gains_sha256 = cli.digest(path)
    save("sdar")
    gains, db, frozen, _, _ = cli.load_inputs(a)
    assert frozen == "fixture" and db.slice_for(16).keys == (128,) and gains.get(0,0,0,4) == 0
    a.batch = 32
    with pytest.raises(ValueError, match="concurrency"):
        cli.load_inputs(a)
    a.batch = 16
    vals[..., -1] = -1
    save("sdar")
    with pytest.raises(ValueError, match="Q64"):
        cli.load_inputs(a)
    save("llada21")
    with pytest.raises(ValueError, match="frozen atlas"):
        cli.load_inputs(a)
