from hashlib import sha256
import json
from pathlib import Path

import pytest

from release import eval_manifest, sharegpt_workload
from release.sharegpt import audit_outputs, report
from release.verify_sharegpt_pair import from_sdar, verify_phases


def test_selection_is_distinct_reproducible_and_checks_both_templates():
    def row(prompt):
        return {"conversations": [{"from": "human", "value": prompt},
                                  {"from": "gpt", "value": "reply"}]}

    rows = [row("repeat"), row("repeat"), row("second"), row("long"), row("[MASK]")]
    lengths = lambda s: (20, 900 if s == "long" else 24)
    a = sharegpt_workload.sample(rows, lengths, count=2, seed=5)
    assert sharegpt_workload.sample(rows, lengths, count=2, seed=5) == a
    assert {item["prompt"] for item in a[0]} == {"repeat", "second"}
    assert len(set(a[1])) == 2


def test_manifest_requires_byte_exact_pin(tmp_path, monkeypatch):
    rows = [{"task_id": f"sharegpt/{i}", "prompt": str(i),
             "seed": i, "reference": {"scoring": "not_applicable"}} for i in range(1024)]
    manifest = dict(schema=sharegpt_workload.SCHEMA, task="sharegpt", count=1024,
                    max_new_tokens=512, samples=rows, samples_sha256=sha256(
                        sharegpt_workload.canonical(rows)).hexdigest())
    file = tmp_path / "manifest.json"
    blob = sharegpt_workload.canonical(manifest)
    file.write_bytes(blob)
    monkeypatch.setenv("BDLM_SHAREGPT_MANIFEST_SHA256", sha256(blob).hexdigest())
    assert eval_manifest.checked(file, manifest)
    file.write_bytes(blob + b"\n")
    with pytest.raises(ValueError, match="same pinned manifest"):
        eval_manifest.checked(file, manifest)


def test_phase_accounting_for_mixed_only():
    zero = dict(forwards=0, cuda_ms=0., prompt_q=0, decode_q=0)
    mixed = dict(forwards=2, cuda_ms=12., prompt_q=3, decode_q=64)
    payload = {"schema": "sharegpt-forward-cuda/v1",
               "phases": {"prefill": zero.copy(), "decode": zero.copy(), "mixed": mixed}}
    assert verify_phases(payload)["mixed"] == mixed
    payload["phases"]["prefill"] = dict(forwards=1, cuda_ms=1., prompt_q=0, decode_q=32)
    with pytest.raises(ValueError, match="leaked rows"):
        verify_phases(payload)


def test_report_wont_publish_missing_pairs(tmp_path):
    with pytest.raises(ValueError, match="10 unverified pairs"):
        report.collect(tmp_path)
    partial = report.collect(tmp_path, allow_incomplete=True)
    assert "0/10" in report.markdown(partial)
    selection = json.loads(Path(__file__).with_name("selection.json").read_bytes())
    assert selection["count"] == len(set(selection["source_indexes"])) == 1024


def test_decode_throughput_preserves_mixed_forward_cost():
    row = dict(delivered=240, wall_seconds=20, phase_cuda={
        "prefill": {"cuda_ms": 4000}, "decode": {"cuda_ms": 3000},
        "mixed": {"cuda_ms": 5000},
    })
    assert report.decode_rates(row) == (30., 15.)


def test_audit_output_rows_checks_order_stop_and_cap(tmp_path):
    expected = [dict(task_id=f"sharegpt/{i}", seed=i) for i in range(2)]
    rows = [dict(sample, phase="measurement", ordinal=i, queue_index=i,
                 first_pass=True, rid=f"r{i}", output_ids=[7, 8][:i + 1])
            for i, sample in enumerate(expected)]
    rows[0]["stop"] = "eos"
    rows[1]["finish_reason"] = "length"
    path = tmp_path / "outputs.jsonl"

    def write(data):
        path.write_text("".join(json.dumps(row) + "\n" for row in data))

    write(rows)
    checked = audit_outputs.audit_rows(path, expected, cap=2)
    assert len(checked.pop("measurement_output_identity_sha256")) == 64
    assert checked == {
        "measured_requests": 2, "termination": {"eos": 1, "cap": 1},
        "mean_output_ids": 1.5, "empty_outputs": 0,
    }
    write(rows[::-1])
    with pytest.raises(ValueError, match="measurement queue"):
        audit_outputs.audit_rows(path, expected, cap=2)
    write([rows[0], dict(rows[1], output_ids=[7])])
    with pytest.raises(ValueError, match="wrong token count"):
        audit_outputs.audit_rows(path, expected, cap=2)
    write([rows[0], dict(rows[1], output_ids=[7, 8, 9])])
    with pytest.raises(ValueError, match="over-cap"):
        audit_outputs.audit_rows(path, expected, cap=2)
    write(rows[:1])
    with pytest.raises(ValueError, match="Incomplete output coverage"):
        audit_outputs.audit_rows(path, expected, cap=2)


def test_audit_checks_full_queue_within_pair_and_measured_queue_across_batches(
        tmp_path, monkeypatch):
    monkeypatch.setattr(audit_outputs, "MODELS", ("llada",))
    monkeypatch.setattr(audit_outputs, "BATCHES", (128, 256))
    expected = [dict(task_id="sharegpt/1", seed=123)]
    for bs in (128, 256):
        point = tmp_path / "llada" / f"bs{bs}"
        receipt = {"model": "llada", "batch": bs}
        for arm in audit_outputs.ARMS:
            receipt[arm] = {"queue_sha256": f"warmup-plus-measured-{bs}"}
            path = audit_outputs.output_path(point, "llada", bs, arm)
            path.parent.mkdir(parents=True)
            row = dict(expected[0], phase="measurement", ordinal=0, queue_index=0,
                       first_pass=True, rid=f"{bs}-{arm}", output_ids=[7], stop="eos")
            path.write_text(json.dumps(row) + "\n")
        (point / "pair.json").write_text(json.dumps(receipt))
    runs, missing = audit_outputs.audit(tmp_path, expected)
    assert len(runs) == 4 and not missing
    assert len({run["measurement_output_identity_sha256"] for run in runs}) == 1

    path = audit_outputs.output_path(point, "llada", 256, "mixedq")
    path.write_text(json.dumps(dict(row, seed=0)) + "\n")
    with pytest.raises(ValueError, match="measurement queue"):
        audit_outputs.audit(tmp_path, expected)

    receipt["mixedq"]["queue_sha256"] = "different-within-pair"
    (point / "pair.json").write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="Paired queue fingerprints"):
        audit_outputs.audit(tmp_path, expected)


def test_report_uses_decode_positions_and_keeps_original_native_ledger(tmp_path):
    phase = dict(
        prefill={"decode_q": 0}, decode={"decode_q": 16},
        mixed={"decode_q": 48, "prompt_q": 10},
    )
    path = tmp_path / "sdar" / "bs16" / "pair.json"
    path.parent.mkdir(parents=True)
    point = dict(gpu_uuid="GPU-test", phase_cuda=phase, m2t=32)
    pair = dict(model="sdar", batch=16,
                native=dict(point, decoder_q=74), mixedq=dict(point, decoder_q=64))
    path.write_text(json.dumps(pair))
    result = report.collect(tmp_path, allow_incomplete=True)["pairs"][0]
    assert result["native"]["decoder_q"] == 74
    assert result["native"]["ledger_token_efficiency"] == 32 / 74
    for arm in ("native", "mixedq"):
        assert result[arm]["decode_position_q"] == 64
        assert result[arm]["token_efficiency"] == .5
    pair["native"]["decoder_q"] = 75
    path.write_text(json.dumps(pair))
    with pytest.raises(ValueError, match="Decoder Q ledger cannot be reconciled"):
        report.collect(tmp_path, allow_incomplete=True)


def test_sdar_mixedq_runner_uuid_must_match_handoff(tmp_path):
    point = tmp_path / "bs16"
    (point / "sdar-gsm").mkdir(parents=True)
    (point / "handoff.json").write_text(json.dumps(dict(
        exit_code=0, holder_restored=True, gpu_started=True, uuid="GPU-test")))
    receipt = dict(runner={"gpu_uuid": "test"}, status="complete", outputs_exported=True,
                   batch=16, cap=512, queue_sha256="queue", max_total_tokens=100,
                   headroom_percent=0, summary={
                       "warmup": {"completed_requests": 256},
                       "measurement": dict(
                           completed_requests=1024, wall_seconds=10,
                           delivered_non_special=20, decoder_forwards=1, decoder_m2t=1,
                           decoder_q=32, decoder_t2t=0, forward_cuda={
                               "schema": "sharegpt-forward-cuda/v1",
                               "phases": {
                                   "prefill": dict(forwards=1, cuda_ms=1, prompt_q=32, decode_q=0),
                                   "decode": dict(forwards=1, cuda_ms=1, prompt_q=0, decode_q=32),
                                   "mixed": dict(forwards=0, cuda_ms=0, prompt_q=0, decode_q=0),
                               },
                           }),
                   })
    path = point / "sdar-gsm" / "receipt.json"
    path.write_text(json.dumps(receipt))
    assert from_sdar(tmp_path, 16)["gpu_uuid"] == "test"
    receipt["runner"]["gpu_uuid"] = "wrong"
    path.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="GPU receipt and handoff differ"):
        from_sdar(tmp_path, 16)
