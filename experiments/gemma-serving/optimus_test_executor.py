"""CPU tests for the finite-FIFO Gemma IBS executor.

The real SGLang forward is intentionally not exercised here.  These tests
cover the executable contract around it: GPU guard, pilot contract slicing,
request tallies, common-offer legality, wave ledger construction, and the
`fifo_contract.summarize_fifo_result` integration.

Run explicitly::

    python3 -m pytest -q experiments/gemma-serving/optimus_test_executor.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import fifo_contract as fifo  # noqa: E402
import optimus_executor as ex  # noqa: E402


class _FakeTokenizer:
    def apply_chat_template(
        self,
        messages,
        *,
        tokenize,
        add_generation_prompt,
        return_dict=False,
    ):
        del return_dict
        prompt = messages[0]["content"]
        return [hashlib.sha256(prompt.encode()).digest()[0] + 1, 2, 3]


def _extension90_fixture():
    rows = []
    for index in range(90, 180):
        prompt = f"executor extension task {index}"
        rows.append(
            {
                "index": index,
                "dataset": "extension90",
                "task_id": f"task/{index}",
                "prompt": prompt,
                "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
            }
        )
    return rows


@pytest.fixture(scope="module")
def contract_bs4():
    return fifo.build_fifo_contract(
        _extension90_fixture(),
        _FakeTokenizer(),
        batch_size=4,
        corpus_manifest_sha256="manifest",
    )


def _eos_tokens(count=7):
    return [11] * (count - 1) + [1]


def _synthetic_run(contract, wave_sizes):
    tallies = {
        request.rid: ex.RequestTally(request.rid)
        for request in contract.measurement_requests
    }
    waves = []
    offset = 0
    for wave_index, size in enumerate(wave_sizes):
        groups = []
        for local in range(size):
            request = contract.measurement_requests[offset + local]
            q = 100 if wave_index % 2 == 0 else 200
            event = {
                "decoder_F": 1,
                "decoder_Q": q,
                "encoder_F": 0,
                "encoder_Q": 0,
                "parts": [{"admitted": [local]}],
            }
            tallies[request.rid].observe(event)
            groups.append({"rid": request.rid, "q": q, "m2t": 1})
        waves.append(
            {
                "physical_forward": 1,
                "groups": groups,
                "active": len(groups),
                "encoder_calls": 0,
                "encoder_q": 0,
                "work_remaining_after": len(contract.measurement_requests)
                - offset
                - size,
                "policy_q": 128,
                "wave_q": 128,
                "fallback": None,
                "admitted": [group["rid"] for group in groups],
            }
        )
        offset += size
    for tally in tallies.values():
        tally.finish(_eos_tokens(), cap=contract.generation_cap)
    return {
        "waves": waves,
        "requests": tallies,
        "started_monotonic_ns": 0,
        "finished_monotonic_ns": 4_000_000_000,
        "forward_calls": len(waves),
    }


def _warm_receipt(contract):
    return {
        "status": "complete",
        "separate": True,
        "rids": [request.rid for request in contract.warmup_requests],
        "input_sha256": contract.warmup_input_sha256,
        "forward_calls": 0,
    }


def test_gpu_guard_refuses_0_and_4_by_default():
    assert ex.validate_gpu(1) == 1
    assert ex.validate_gpu(2) == 2
    assert ex.validate_gpu(3) == 3
    for gpu in (0, 4):
        with pytest.raises(ex.GpuGuardError, match="reserved"):
            ex.validate_gpu(gpu)
        assert ex.validate_gpu(gpu, allow_gpu_0_4=True) == gpu
    with pytest.raises(ex.GpuGuardError):
        ex.validate_gpu(-1)
    with pytest.raises(ex.GpuGuardError):
        ex.validate_gpu(True)  # type: ignore[arg-type]


def test_slice_contract_is_self_consistent(contract_bs4):
    pilot = ex.slice_contract(
        contract_bs4, warmup_count=8, measurement_count=8
    )
    assert pilot.warmup_count == 8
    assert pilot.measurement_count == 8
    assert [r.rid for r in pilot.warmup_requests] == [
        r.rid for r in contract_bs4.warmup_requests[:8]
    ]
    assert [r.rid for r in pilot.measurement_requests] == [
        r.rid for r in contract_bs4.measurement_requests[:8]
    ]
    assert pilot.warmup_input_sha256 == ex._request_digest(pilot.warmup_requests)
    assert pilot.measurement_input_sha256 == ex._request_digest(
        pilot.measurement_requests
    )
    assert pilot.contract_sha256 != contract_bs4.contract_sha256


def test_slicing_the_full_contract_preserves_its_digest(contract_bs4):
    same = ex.slice_contract(
        contract_bs4,
        warmup_count=contract_bs4.warmup_count,
        measurement_count=contract_bs4.measurement_count,
    )
    assert same.contract_sha256 == contract_bs4.contract_sha256
    assert same.measurement_input_sha256 == contract_bs4.measurement_input_sha256


def test_request_tally_observes_and_terminates():
    tally = ex.RequestTally("r1")
    tally.observe(
        {
            "decoder_F": 1,
            "decoder_Q": 128,
            "encoder_F": 1,
            "encoder_Q": 256,
            "parts": [
                {"admitted": [1, 2, 3]},
                {"admitted": [4]},
            ],
        }
    )
    assert (tally.decoder_forwards, tally.decoder_q, tally.m2t) == (1, 128, 4)
    assert (tally.encoder_calls, tally.encoder_q) == (1, 256)
    tally.finish([11, 12, 1], cap=512)
    row = tally.row()
    assert row["finish_reason"] == "eos"
    assert row["output_tokens"] == 3
    assert row["output_ids"] == [11, 12, 1]
    assert row["decoder_forwards"] == 1
    assert row["decoder_q"] == 128
    assert row["m2t"] == 4

    length = ex.RequestTally("r2")
    length.finish([11] * 512, cap=512)
    assert length.row()["finish_reason"] == "length"
    with pytest.raises(ex.ExecutorError, match="length stop below cap"):
        ex.RequestTally("r3").finish([11, 12], cap=512)


def _live(rid, legal):
    class Req:
        def validate_offer(self, q):
            if q not in legal:
                raise ValueError(f"illegal {q}")

    return ex.LiveRequest(
        request=SimpleNamespace(rid=rid),
        req=Req(),
        adapter=SimpleNamespace(),
        lane=SimpleNamespace(),
        owner=0,
        slot_base=0,
    )


def test_common_offer_uses_policy_when_legal():
    live = [_live("a", {64, 128, 256}), _live("b", {128, 256})]
    assert ex.common_offer(live, 128) == (128, None)


def test_common_offer_falls_back_to_lower_legal_tier():
    live = [_live("a", {32, 64}), _live("b", {64})]
    q, reason = ex.common_offer(live, 128)
    assert q == 64
    assert "fell back" in reason


def test_common_offer_raises_when_only_higher_tier_is_legal():
    live = [_live("a", {256}), _live("b", {256, 512})]
    q, reason = ex.common_offer(live, 128)
    assert q == 256
    assert "raised" in reason


def test_common_offer_raises_when_no_tier_is_legal():
    live = [_live("a", set()), _live("b", set())]
    with pytest.raises(ex.ExecutorError, match="no common legal"):
        ex.common_offer(live, 128)


def test_build_result_is_accepted_by_fifo_contract(contract_bs4):
    pilot = ex.slice_contract(
        contract_bs4, warmup_count=8, measurement_count=8
    )
    run = _synthetic_run(pilot, [4, 4])
    result = ex.build_result(pilot, run, _warm_receipt(pilot))
    summary = fifo.summarize_fifo_result(pilot, result)
    assert summary["accepted"] is True
    assert summary["measurement_count"] == 8
    assert summary["wall_seconds"] == 4.0
    assert summary["decoder_forward_count"] == 2
    assert summary["physical_decoder_q"]["total"] == 4 * 100 + 4 * 200
    assert summary["output_ledger"]["committed_tokens"] == 8 * 7


def test_partial_wave_with_pending_work_is_rejected(contract_bs4):
    pilot = ex.slice_contract(
        contract_bs4, warmup_count=8, measurement_count=7
    )
    run = _synthetic_run(pilot, [3, 4])
    result = ex.build_result(pilot, run, _warm_receipt(pilot))
    with pytest.raises(
        fifo.ResultRejected, match="partial while .* work remain"
    ):
        fifo.summarize_fifo_result(pilot, result)


def test_cli_parser_rejects_nonregistered_batch_size():
    parser = ex._parser()
    with pytest.raises(SystemExit):
        parser.parse_args(
            [
                "--gpu",
                "1",
                "--batch-size",
                "3",
                "--checkpoint",
                ".",
                "--corpus",
                ".",
                "--output",
                ".",
            ]
        )


def test_cli_fixed_q_rejects_mixedq_2b_tier():
    parser = ex._parser()
    with pytest.raises(SystemExit):
        parser.parse_args(
            [
                "--gpu",
                "1",
                "--batch-size",
                "8",
                "--checkpoint",
                ".",
                "--corpus",
                ".",
                "--output",
                ".",
                "--policy",
                "fixed",
                "--fixed-q",
                "512",
            ]
        )


def test_full_mode_is_fail_closed(tmp_path):
    with pytest.raises(ex.ExecutorError, match="fail-closed"):
        ex.main(
            [
                "--gpu",
                "1",
                "--batch-size",
                "8",
                "--checkpoint",
                ".",
                "--corpus",
                ".",
                "--output",
                str(tmp_path / "out"),
                "--mode",
                "full",
            ]
        )
    assert not (tmp_path / "out").exists()


def test_pilot_proxy_requires_explicit_opt_in(tmp_path):
    with pytest.raises(ex.ExecutorError, match="allow-packed-proxy"):
        ex.main(
            [
                "--gpu",
                "1",
                "--batch-size",
                "8",
                "--checkpoint",
                ".",
                "--corpus",
                ".",
                "--output",
                str(tmp_path / "out"),
                "--mode",
                "pilot",
            ]
        )
    assert not (tmp_path / "out").exists()


def test_gpu_guard_runs_before_contract_build(tmp_path):
    # main() must reject GPU 0 before touching the corpus/tokenizer.
    with pytest.raises(ex.GpuGuardError, match="reserved"):
        ex.main(
            [
                "--gpu",
                "0",
                "--batch-size",
                "4",
                "--checkpoint",
                str(tmp_path),
                "--corpus",
                str(tmp_path / "missing.json"),
                "--output",
                str(tmp_path / "out"),
            ]
        )
    assert not (tmp_path / "out").exists()
