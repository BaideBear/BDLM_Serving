import json

import pytest

from tools.mixedq_serving_speed_report import (
    COUNT, ar_decode_samples, flowblock_generate_wall, load_point, markdown, summarize,
)


def write_flowblock(root, queue, offsets=None):
    lane = root / "speed-matrix-flowblock-v1-h4"
    static = lane / "b16" / "static"
    static.mkdir(parents=True)
    (lane / "b16.exit").write_text("0\n")
    (static / "summary.json").write_text(json.dumps(dict(
        status="complete", method="FlowBlock W2 (static batch)", model="llada21-mini",
        upstream="fixture-pin", batch_size=16, request_count=COUNT, seed=20261206,
        warmup_requests=256, wall_seconds=64.0, requests_per_s=32.0,
        native_generated_tokens=1280, native_lengths_over_cap=1,
        capped_output_tokens=1024, capped_output_tokens_per_s=16.0,
        batches=[{"offset": k, "n": 16} for k in
                 (offsets if offsets is not None else range(0, COUNT, 16))],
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
def test_probe_only_attaches_tpf_after_full_output_and_forward_match(tmp_path, mismatch):
    ref_lane = write_flowblock(tmp_path, "same")
    probe_lane = tmp_path / "flowblock-probe"
    ref = ref_lane / "b16" / "static"
    probe = probe_lane / "b16" / "static"
    probe.mkdir(parents=True)
    (probe_lane / "b16.exit").write_text("0\n")
    data = json.loads((ref / "summary.json").read_text())
    n = COUNT // 16
    data["wall_seconds"] = 1000  # Must not reach the speed report.
    data["m2t_probe"] = {
        "batches": [{"decoder_forwards": 4, "m2t": 8} for _ in range(n)],
        "decoder_forwards": 4 * n, "m2t": 8 * n,
        "tpf": 2.0, "wall_is_instrumented": True,
    }
    (probe / "summary.json").write_text(json.dumps(data))
    outputs = [json.dumps({"answer": "x", "generated_length": 1})] * (256 + COUNT)
    (ref / "upstream.jsonl").write_text("\n".join(outputs))
    if mismatch == "answer":
        outputs[-1] = json.dumps({"answer": "y", "generated_length": 1})
    (probe / "upstream.jsonl").write_text("\n".join(outputs))
    (ref / "flowblock_blocks_rank_0.jsonl").write_text("\n".join(
        json.dumps({"mode": "flowblock_joint_packed", "sorted_sample_index": 256 + k,
                    "window_size": 2, "block_length": 32,
                    "total_forward_calls": 5 if mismatch == "forward" and k == 0 else 4})
        for k in range(0, COUNT, 16)
    ))

    points = summarize(tmp_path, "v1-h4", probe_lane)
    point = next(p for p in points if p["method"] == "flowblock" and p["batch"] == 16)
    assert point["wall_seconds"] == 64
    expected_forwards = 4 * n + int(mismatch == "forward")
    assert point["native_decoder_forwards"] == expected_forwards
    assert point["native_packed_projected_q_rows"] == expected_forwards * 16 * 64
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
