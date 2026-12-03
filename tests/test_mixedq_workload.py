import hashlib
import json

import pytest

from tools.mixedq_workload import Request, Step, describe, physical_geometry, simulate, trace_request
from tools.mixedq_live_workload import (
    Arrival, arrival_digest, audit_http_coverage, gemma_admission_coverage, make_arrivals, physical_shape, summarize,
)


def test_replay_preserves_per_request_order_and_defers_admission():
    traces = {
        (i, "uniform"): Request(i, "uniform", "gsm8k", prefix, 2, 32, "eos", str(i),
                                tuple(Step(1, q, 0, 0, 16, "decode") for q in qs))
        for i, prefix, qs in ((0, 40, [8, 9, 7]), (1, 72, [16, 15, 14]), (2, 24, [4, 4, 4]))
    }
    replay = simulate(traces, lane="uniform", max_active=2, burst=1, interval=1, seed=45)
    summary = describe(traces, replay)
    assert summary["work"] == dict(decoder_f=9, decoder_q=81, encoder_f=0, encoder_q=0)
    assert summary["mixed_q_and_unequal_prompt_waves"] > 0
    assert summary["pending_ticks"]["max"] > 0
    for (i, lane), req in traces.items():
        steps = [s for w in replay["waves"] if w["kind"] == "decision" for s in w["requests"] if s["index"] == i]
        assert [s["step"] for s in steps] == list(range(len(req.steps)))
        assert [s["decoder_q"] for s in steps] == [s.decoder_q for s in req.steps]


def test_gemma_encoder_boundary_and_opaque_terminal_bill():
    task = dict(index=0, seed=17000, dataset="gsm8k", task_id="gsm8k/example")
    source = dict(task, path="uniform", reason="eos", sha256="sealed")
    head = dict(kind="header", task=task, cap=1024)
    first = dict(kind="decision", mother_offer=32, mother_bill=dict(
        decoder_f=2, decoder_q=64, encoder_f=1, encoder_q=256), state=dict(cache_epoch=311))
    next_step = dict(kind="decision", mother_offer=64, mother_bill=dict(
        decoder_f=1, decoder_q=64, encoder_f=0, encoder_q=0), state=dict(cache_epoch=311))
    tail = dict(kind="terminal", decisions=2, output_ids=[1, 2], mother_bill=dict(
        decoder_f=4, decoder_q=144, encoder_f=1, encoder_q=256))
    result = trace_request("gemma", source, [head, first, next_step, tail])
    assert result.prompt_q == 55
    assert result.steps == (Step(2, 64, 1, 256, 32, "encoder_transition", 55),
                            Step(1, 64, 0, 0, 64, "decoder", 311),
                            Step(1, 16, 0, 0, None, "terminal_unresolved", 311))
    report = describe({(0, "uniform"): result}, simulate({(0, "uniform"): result}, lane="uniform",
                                                        max_active=4, burst=1, interval=1, seed=3))
    assert report["single_decoder_waves"] == 2
    assert report["physical_visible_k_observations"] == 0
    with pytest.raises(ValueError, match="cache growth"):
        trace_request("gemma", source, [head, first, {**next_step, "state": {"cache_epoch": 310}}, tail])


def test_physical_export_preserves_head_and_tail_and_rejects_missing_q(tmp_path):
    file = tmp_path / "gpu.json"
    request = dict(request_id="late", head_q=17, tail_q=32, groups=[
        dict(kind="tail", read_count=96), dict(kind="head", read_count=64)])
    tick = dict(tick=8, admitted=["late"], retired=["late"], actual_q=[49])
    data = dict(mode="llada21_dynamic_workload", status="pass", gpu_uuid="gpu0", workload_cases=[62],
                audited_arms={"fa2": dict(decoder_waves=[[request]], batch_ticks=[tick])})
    file.write_text(json.dumps(data))
    shape = physical_geometry(file)["arms"]["fa2"][0]
    assert shape["q"] == [49]
    assert [(g["kind"], g["q"], g["k"]["decoder"]) for g in shape["groups"]] == [
        ("tail", 32, 96), ("head", 17, 64)
    ]
    tick["actual_q"] = [50]
    file.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="did not reconcile"):
        physical_geometry(file)


def test_operating_models_use_identical_arrivals_and_normalized_tiers():
    tasks = {i: {"dataset": "mmlu"} for i in range(80)}
    l = make_arrivals(tasks, "llada21", "burst")
    g = make_arrivals(tasks, "gemma", "burst")
    assert [(a.index, a.offset_ms, a.budget*8) for a in l] == [
        (a.index, a.offset_ms, a.budget) for a in g
    ]
    assert len({a.index for a in l}) == len(tasks)
    assert len({a.offset_ms for a in l[:12]}) == 1
    assert l[12].offset_ms > 0
    assert arrival_digest(l) == arrival_digest(make_arrivals(tasks, "llada21", "burst"))
    slower = make_arrivals(tasks, "llada21", "burst", interval_ms=1000)
    assert [a.index for a in slower] == [a.index for a in l]
    assert all(a.budget == b.budget for a, b in zip(l, slower))
    assert 750 <= slower[12].offset_ms <= 1250


def test_online_workload_accounts_for_actual_q_and_two_visible_groups():
    arrivals = make_arrivals({0: {"dataset": "mmlu"}}, "llada21", "burst")
    a = arrivals[0]
    responses = [dict(rid=a.rid, status=200, prompt=100, output=2, finish={"type": "stop"},
                      sent_ns=1000, sent_ms=0., latency_ms=60.)]
    trace = [
        dict(kind="prefill", requests=[dict(rid=a.rid, q=100)]),
        dict(kind="decoder", monotonic_ns=50_001_000, finished=[a.rid], groups=[
            dict(rid=a.rid, offer=a.budget, q=4, k=[128, 160],
                 parts=[dict(kind="head", q=1, k=128), dict(kind="tail", q=3, k=160)])]),
    ]
    stats = summarize(arrivals, responses, trace)
    assert stats["total_decoder_q"] == 4
    assert stats["visible_qk_pairs"] == 608
    assert stats["dual_group_requests"] == 1
    assert stats["first_decoder_receipt_ms"]["p50"] == 50
    with pytest.raises(RuntimeError, match="decoder requested"):
        summarize(arrivals, responses, trace + trace[1:])


def test_online_geometry_export_requires_a_sealed_server_trace(tmp_path):
    receipt = tmp_path / "fa2.json"
    trace_file = receipt.with_suffix(".jsonl")
    (tmp_path / "gpu.uuid").write_text("h800-uuid\n")
    trace = dict(kind="decoder", turn=12, admitted=["workload-001"], finished=["workload-001"],
                 groups=[dict(rid="workload-001", q=7, parts=[dict(kind="head", q=7, k=64)])])
    raw = json.dumps(trace) + "\n"
    trace_file.write_text(raw)
    receipt.write_text(json.dumps(dict(mode="registered-arrivals", status="pass", backend="flashinfer_fa2",
        stats=dict(waves=1, requests=1), trace_sha256=hashlib.sha256(raw.encode()).hexdigest())))
    shapes = physical_geometry(receipt)
    assert shapes["workload_cases"] == [1]
    assert shapes["gpu"] == "h800-uuid"
    assert shapes["arms"]["flashinfer_fa2"][0]["groups"][0]["k"] == {"decoder": 64}
    trace_file.write_text(raw + raw)
    with pytest.raises(ValueError, match="trace digest mismatch"):
        physical_geometry(receipt)


def test_http_coverage_deduplicates_physical_work_and_counts_dual_groups(tmp_path):
    one = dict(rid="workload-001", offer=512, q=32, route="s_full_sample",
               parts=[dict(kind="head", q=32, k=320, sliding_k=300, prefix=64)])
    two = dict(rid="workload-002", offer=512, q=512, route="s_full_sample",
               parts=[dict(kind="head", q=256, k=368, sliding_k=352, prefix=112),
                      dict(kind="tail", q=256, k=624, sliding_k=608, prefix=112)])
    same_work = [two, dict(one, offer=32, route="sparse")]
    shape, counts = physical_shape([one, two], 256)
    assert physical_shape(same_work, 256)[0] == shape
    assert counts["head_only_2b_offers"] == counts["dual_requests"] == counts["full_2b_requests"] == 1
    with pytest.raises(ValueError, match="ineligible offer"):
        physical_shape([dict(two, offer=256)], 256)

    arrivals = [Arrival(i, "gsm8k", 0, 512, 1024) for i in (1, 2)]
    rids = [a.rid for a in arrivals]
    responses = [dict(rid=rid, status=200, prompt=64, output=1, finish={"type": "stop"},
                      sent_ms=0, sent_ns=0, latency_ms=30) for rid in rids]
    rows = [dict(kind="prefill", requests=[dict(rid=rid, q=64) for rid in rids])]
    rows.extend(dict(kind="decoder", backend="fa2/triton", groups=groups, finished=finished,
                     monotonic_ns=1_000_000, turn=turn)
                for turn, (groups, finished) in enumerate((([one, two], []), ([two, one], rids)), start=1))
    raw = "\n".join(map(json.dumps, rows)).encode()
    path = tmp_path / "decode.json"
    path.with_suffix(".jsonl").write_bytes(raw)
    (tmp_path / "gpu.uuid").write_text("h800-uuid\n")
    path.with_suffix(".http.json").write_text(json.dumps(dict(arrivals=[vars(a) for a in arrivals],
                                                               responses=responses)))
    path.write_text(json.dumps(dict(status="pass", mode="registered-arrivals", family="gemma", max_active=2,
        kv_slots=4096, trace_sha256=hashlib.sha256(raw).hexdigest(), stats=summarize(arrivals, responses, rows))))
    witnesses = tmp_path / "witnesses.jsonl"
    summary = audit_http_coverage([path], witness_path=witnesses)
    assert summary["models"]["gemma"] == dict(waves=2, distinct_shapes=1, distinct_context_phase_shapes=1,
                                             distinct_paid_histograms=1, distinct_dual_shapes=1)
    assert summary["sources"][0]["dual_requests"] == 2
    assert summary["witness_index"]["entries"] == 1
    assert json.loads(witnesses.read_bytes())["turn"] == 1
    with pytest.raises(ValueError, match="duplicate HTTP source"):
        audit_http_coverage([path, path])


def test_admission_witness_requires_one_physically_mixed_wave_at_the_measured_size():
    small = dict(rid="small", q=32, offer=32, query_upper_bound=512, parts=[dict(kind="head", k=300)])
    large = dict(rid="large", q=256, offer=256, query_upper_bound=256, parts=[dict(kind="head", k=720)])
    first = dict(turn=9, physical_f=1, query_capacity=8192, groups=[small, large],
                 admitted=["small", "large"], finished=["large"],
                 reserved_query_rows=768, remaining_reserved_query_rows=512)
    last = dict(turn=10, physical_f=2, query_capacity=8192, groups=[small], admitted=[], finished=["small"],
                reserved_query_rows=512, remaining_reserved_query_rows=0)
    summary = gemma_admission_coverage([first, last])
    assert summary["mixed_active_counts"] == {2: 1}
    assert summary["largest_mixed_wave"]["actual_q"] == 288
    assert summary["largest_mixed_wave"]["reserved_q"] == 768
    assert summary["largest_mixed_wave"]["physical_forward"] == 1
    with pytest.raises(ValueError, match="retirement ledger"):
        gemma_admission_coverage([first, dict(last, groups=[dict(small, query_upper_bound=32)])])
