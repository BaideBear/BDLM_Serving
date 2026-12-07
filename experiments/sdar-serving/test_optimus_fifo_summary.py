import json
from importlib import import_module

import pytest

audit = import_module("experiments.sdar-serving.optimus_fifo_summary")


def test_audit_recomputes_physical_and_delivery_counts(tmp_path):
    ids = [f"sdar-fifo-measure-{i:05d}" for i in range(2048)]
    warm = [f"sdar-fifo-warm-{i:05d}" for i in range(256)]
    def receipt(phase, roster):
        return dict(phase=phase, status="complete", separate=True, rids=roster, requests=len(roster))
    eos, alt = audit.GENERATION_EOS_IDS
    rows = [dict(rid=r, raw_output_ids=[42, eos], output_ids=[42], stream_semantics="incremental",
                 delivery_audit={"special_ids_applied": [7, eos, alt]}, decoder_q=4,
                 decoder_forwards=1, m2t=2, output_tokens=1, error=None,
                 finish_reason="eos", cap_exact=True) for r in ids]
    rows[0].update(raw_output_ids=[7, 42, alt] + [7]*31 + [99, eos], output_ids=[42, 99], output_tokens=2)
    rows[1].update(raw_output_ids=[42])
    groups = [dict(rid=r, q=4, m2t=2) for r in ids]
    waves = [dict(q=64, m2t=32, active=16, groups=groups[i:i+16]) for i in range(0, 2048, 16)]
    window = dict(started_ns=10, ended_ns=1000000010, wall_seconds=1.,
                  decoder_forwards=128, m2t_total=4096, decoder_rows=8192)
    phase = dict(phase="measurement", batch_size=16, fifo_admission_ok=True, m2t_complete=True,
                 runner_errors=[], reconciliation={"ok": True}, receipt=receipt("measurement", ids),
                 planned=ids, admitted=ids, finished=ids, requests=rows, waves=waves, window=window,
                 packed_model_audit=dict(prompt_rows=4, packed_model_rows=8196,
                                         decoder_forwards=128, m2t=4096, decoder_rows=8192))
    data = dict(device_uuid=audit.UUID[0], status="run", batch_size=16, phase=phase,
                warmup_receipt=receipt("warmup", warm), frozen_inputs=dict(
                    ordered_ids_sha256=audit.FROZEN_IDS_SHA256, output_cap=512, seed=20261206, count=90,
                    generation_eos_ids=[eos, alt]))
    h = dict(kind="optimus-fifo", gpu=0, uuid=audit.UUID[0], ok=True, exit_code=0,
             gpu_started=True, holder_restored=True, restoration_required=False)
    (tmp_path / "handoff.json").write_text(json.dumps(h))
    result = tmp_path / "optimus.json"
    result.write_text(json.dumps(data))
    out = audit.summarize(tmp_path, 16)
    assert (out["TPF"], out["mean_q"], out["tokens_per_second"]) == (32, 4, 2048)
    assert (out["requests_with_visible_eos"], out["requests_with_post_eos_non_special"],
            out["post_eos_non_special_tokens"], out["stream_non_special_tokens"]) == (2047, 1, 1, 2049)
    assert out["requests_with_non_special_at_least_one_block_past_eos"] == 1
    rows[0]["decoder_q"] = 5
    result.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="invalid request"):
        audit.summarize(tmp_path, 16)
    rows[0]["decoder_q"] = 4
    groups[0]["rid"] = warm[0]
    result.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="coverage"):
        audit.summarize(tmp_path, 16)
