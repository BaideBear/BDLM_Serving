import json

import pytest

from tools.mixedq_serving_speed_report import (
    COUNT, ar_decode_samples, flowblock_generate_wall, load_point, markdown, summarize,
)


def write_flowblock(root, queue, offsets=None, *, batch=16, name="speed-matrix-flowblock-v1-h4"):
    lane = root / name
    static = lane / f"b{batch}" / "static"
    static.mkdir(parents=True)
    (lane / f"b{batch}.exit").write_text("0\n")
    (static / "summary.json").write_text(json.dumps(dict(
        status="complete", method="FlowBlock W2 (static batch)", model="llada21-mini",
        upstream="fixture-pin", batch_size=batch, request_count=COUNT, seed=20261206,
        warmup_requests=max(256, 2 * batch), wall_seconds=64.0, requests_per_s=32.0,
        native_generated_tokens=1280, native_lengths_over_cap=1,
        capped_output_tokens=1024, capped_output_tokens_per_s=16.0,
        batches=[{"offset": k, "n": batch} for k in
                 (offsets if offsets is not None else range(0, COUNT, batch))],
        queue_sha256=queue,
    )))
    return lane


def test_partial_report_distinguishes_success_failure_and_pending(tmp_path):
    lane = write_flowblock(tmp_path, "same")
    (lane / "b32.exit").write_text("92\n")
    points = summarize(tmp_path, "v1-h4")
    flow = next(p for p in points if p["method"] == "flowblock" and p["batch"] == 16)
    assert flow["output_tokens_per_s"] == 16.0
    assert flow["native_token_rate"] == 20.0
    assert flow["tpf"] is None
    assert "failed (92)" in markdown(points)
    assert sum(p["status"] == "pending" for p in points) == 18


def test_b256_retry_preserves_original_failure_and_uses_only_its_own_probe(tmp_path):
    original = write_flowblock(tmp_path, "same")
    (original / "b256.exit").write_text("1\n")
    original_probe = tmp_path / "original-probe"
    original_probe.mkdir()
    (original_probe / "b256.exit").write_text("1\n")
    retry = write_flowblock(tmp_path, "same", batch=256, name="allocator-retry")
    points = summarize(
        tmp_path, "v1-h4", original_probe, flowblock_b256_retry_lane=retry,
        flowblock_b256_retry_m2t_lane=tmp_path / "allocator-retry-probe",
    )
    old, new = [p for p in points if p["method"] == "flowblock" and p["batch"] == 256]
    assert old["status"] == "failed" and old["m2t_status"] == "probe_failed"
    assert new["status"] == "complete" and new["m2t_status"] == "pending"
    assert new["summary"] == "allocator-retry/b256/static/summary.json"
    assert "FlowBlock W2 (static) + expandable segments" in markdown(points)
    with pytest.raises(ValueError, match="retry probe lane must differ"):
        summarize(tmp_path, "v1-h4", original_probe, flowblock_b256_retry_lane=retry,
                  flowblock_b256_retry_m2t_lane=original_probe)


def test_static_batch_ledger_must_cover_all_requests_in_order(tmp_path):
    lane = write_flowblock(tmp_path, "same", offsets=list(range(16, COUNT, 16)) + [0])
    with pytest.raises(ValueError, match="static batch ledger"):
        load_point(lane, "flowblock", 16)


def test_instrumented_flowblock_run_is_not_a_speed_receipt(tmp_path):
    lane = write_flowblock(tmp_path, "same")
    summary = lane / "b16" / "static" / "summary.json"
    data = json.loads(summary.read_text())
    data["m2t_probe"] = {"wall_is_instrumented": True}
    summary.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="instrumented FlowBlock run"):
        load_point(lane, "flowblock", 16)


@pytest.mark.parametrize("mismatch", [None, "answer", "forward"])
@pytest.mark.parametrize("retry", [False, True])
def test_probe_only_attaches_tpf_after_full_output_and_forward_match(tmp_path, mismatch, retry):
    batch = 256 if retry else 16
    warmup = max(256, 2 * batch)
    ref_lane = write_flowblock(tmp_path, "same", batch=batch,
                               name="allocator-retry" if retry else "speed-matrix-flowblock-v1-h4")
    probe_lane = tmp_path / "flowblock-probe"
    ref = ref_lane / f"b{batch}" / "static"
    probe = probe_lane / f"b{batch}" / "static"
    probe.mkdir(parents=True)
    (probe_lane / f"b{batch}.exit").write_text("0\n")
    data = json.loads((ref / "summary.json").read_text())
    n = COUNT // batch
    data["wall_seconds"] = 1000  # Must not reach the speed report.
    data["m2t_probe"] = {
        "batches": [{"decoder_forwards": 4, "m2t": 8} for _ in range(n)],
        "decoder_forwards": 4 * n, "m2t": 8 * n,
        "tpf": 2.0, "wall_is_instrumented": True,
    }
    (probe / "summary.json").write_text(json.dumps(data))
    outputs = [json.dumps({"answer": "x", "generated_length": 1})] * (warmup + COUNT)
    (ref / "upstream.jsonl").write_text("\n".join(outputs))
    if mismatch == "answer":
        outputs[-1] = json.dumps({"answer": "y", "generated_length": 1})
    (probe / "upstream.jsonl").write_text("\n".join(outputs))
    (ref / "flowblock_blocks_rank_0.jsonl").write_text("\n".join(
        json.dumps({"mode": "flowblock_joint_packed", "sorted_sample_index": warmup + k,
                    "window_size": 2, "block_length": 32,
                    "total_forward_calls": 5 if mismatch == "forward" and k == 0 else 4})
        for k in range(0, COUNT, batch)
    ))

    if retry:
        points = summarize(tmp_path, "v1-h4", flowblock_b256_retry_lane=ref_lane,
                           flowblock_b256_retry_m2t_lane=probe_lane)
    else:
        points = summarize(tmp_path, "v1-h4", probe_lane)
    point = next(p for p in points if p["method"] == "flowblock" and p["batch"] == batch
                 and p["status"] == "complete")
    assert point["wall_seconds"] == 64
    expected_forwards = 4 * n + int(mismatch == "forward")
    assert point["native_decoder_forwards"] == expected_forwards
    assert point["native_packed_projected_q_rows"] == expected_forwards * batch * 64
    if mismatch is None:
        assert point["tpf"] == 2.0
        assert point["m2t_status"] == "validated"
        assert "2.00 (probe)" in markdown(points)
    else:
        assert point["tpf"] is None
        assert point["independent_probe_tpf"] == 2.0
        assert point["m2t_status"] == "parity_not_verified"


def test_queue_hash_must_match_across_diffusion_methods(tmp_path):
    write_flowblock(tmp_path, "flow")
    lane = tmp_path / "speed-matrix-optimus-v1-h4"
    path = lane / "b16" / "elastic"
    path.mkdir(parents=True)
    (lane / "b16.exit").write_text("0\n")
    (path / "summary.json").write_text(json.dumps(dict(
        status="complete", n_target=16, request_count=COUNT, seed=20261206,
        warmup_requests=256, wall_ms=64000.0, requests_per_s=32.0,
        physical_decoder_F=64, m2t=512, tpf=8.0, committed=384,
        committed_tps=6.0, actual_q=1024, occupancy_when_work_remains={"16": 1},
        queue_sha256="different",
    )))
    with pytest.raises(ValueError, match="queues disagree"):
        summarize(tmp_path, "v1-h4")


def test_ar_log_counts_samples_only_inside_finished_measurement(tmp_path):
    path = tmp_path / "ar.log"
    path.write_text(
        "Decode batch, #running-req: 16, #queue-req: 8\n"
        "AR_BEGIN_MEASUREMENT\n"
        "Prefill batch, #running-req: 10, #queue-req: 17\n"
        "Decode batch, #running-req: 8, #queue-req: 3\n"
        "Decode batch, #running-req: 5, #queue-req: 0\n"
        "Decode batch, #running-req: 8\n"
    )
    assert ar_decode_samples(path) == {}
    with path.open("a") as out:
        out.write("AR_END_MEASUREMENT\nDecode batch, #running-req: 2\n")
    assert ar_decode_samples(path) == {
        "all": {5: 1, 8: 2}, "backlogged": {8: 1},
        "queue_empty": {5: 1}, "queue_unknown": {8: 1},
    }


def test_flowblock_sums_generate_time_only_for_counted_batches(tmp_path):
    log = tmp_path / "flowblock.log"
    log.write_text(
        "[iter  240]nfe=  99, token number= 500, sample_time=5.0000\n"
        "[iter  256]nfe=  29, token number= 100, sample_time=2.2500\n"
        "[iter  272]nfe=  33, token number= 200, sample_time=3.0000\n"
    )
    assert flowblock_generate_wall(log, 256, [0, 16], 300) == 5.25
    with pytest.raises(ValueError, match="batch roster"):
        flowblock_generate_wall(log, 256, [0, 32], 300)
    with pytest.raises(ValueError, match="token ledger"):
        flowblock_generate_wall(log, 256, [0, 16], 299)
