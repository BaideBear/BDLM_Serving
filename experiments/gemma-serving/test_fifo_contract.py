import hashlib
import json
import pytest

import fifo_contract as fifo


class FakeNativeGemmaTokenizer:
    def __init__(self):
        self.calls = []

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, return_dict):
        assert return_dict is False
        self.calls.append(
            {
                "messages": messages,
                "tokenize": tokenize,
                "add_generation_prompt": add_generation_prompt,
            }
        )
        prompt = messages[0]["content"]
        return [hashlib.sha256(prompt.encode()).digest()[0] + 1, 2, 3]


EXPECTED_SHUFFLED_TASK_INDICES = [
    156, 106, 162, 100, 179, 103, 172, 155, 170, 110, 132, 118, 171, 135,
    115, 128, 93, 144, 178, 145, 157, 151, 174, 152, 147, 126, 113, 119,
    142, 160, 105, 163, 96, 117, 167, 95, 125, 143, 146, 176, 94, 169,
    150, 108, 102, 161, 137, 138, 122, 165, 127, 101, 104, 175, 136, 91,
    120, 90, 123, 112, 164, 133, 114, 107, 177, 99, 111, 158, 116, 140,
    168, 154, 141, 109, 131, 153, 149, 97, 129, 148, 92, 121, 139, 134,
    159, 130, 173, 124, 98, 166,
]


def extension90_fixture():
    rows = []
    for index in range(90, 180):
        prompt = f"extension task {index}"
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
def tokenizer():
    return FakeNativeGemmaTokenizer()


@pytest.fixture(scope="module")
def contract_bs64(tokenizer):
    return fifo.build_fifo_contract(
        extension90_fixture(),
        tokenizer,
        batch_size=64,
        corpus_manifest_sha256="manifest",
    )


@pytest.fixture(scope="module")
def contract_bs32(tokenizer):
    return fifo.build_fifo_contract(
        extension90_fixture(),
        tokenizer,
        batch_size=32,
        corpus_manifest_sha256="manifest",
    )


def accepted_result(contract):
    per_wave = contract.batch_size
    wave_count = contract.measurement_count // per_wave
    requests = {request.rid: request for request in contract.measurement_requests}
    ordered_ids = [request.rid for request in contract.measurement_requests]
    tallies = {rid: {"f": 0, "q": 0, "m2t": 0} for rid in ordered_ids}
    waves = []
    for wave_index in range(wave_count):
        rids = ordered_ids[wave_index * per_wave : (wave_index + 1) * per_wave]
        q = 100 if wave_index % 2 == 0 else 200
        groups = [{"rid": rid, "q": q, "m2t": 1} for rid in rids]
        waves.append(
            {
                "physical_forward": 1,
                "groups": groups,
                "encoder_calls": 0,
                "encoder_q": 0,
                "work_remaining_after": contract.measurement_count
                - (wave_index + 1) * per_wave,
            }
        )
        for rid in rids:
            tallies[rid]["f"] += 1
            tallies[rid]["q"] += q
            tallies[rid]["m2t"] += 1

    request_rows = []
    for rid in ordered_ids:
        request_rows.append(
            {
                "rid": rid,
                "phase": "measurement",
                "output_tokens": 7,
                "output_ids": [11] * 7,
                "finish_reason": "eos",
                "decoder_forwards": tallies[rid]["f"],
                "decoder_q": tallies[rid]["q"],
                "m2t": tallies[rid]["m2t"],
                "encoder_calls": 0,
                "encoder_q": 0,
            }
        )
    return {
        "status": "complete",
        "batch_size": contract.batch_size,
        "contract_sha256": contract.contract_sha256,
        "warmup": {
            "status": "complete",
            "separate": True,
            "rids": [request.rid for request in contract.warmup_requests],
            "input_sha256": contract.warmup_input_sha256,
        },
        "started_monotonic_ns": 0,
        "finished_monotonic_ns": 4_000_000_000,
        "waves": waves,
        "requests": request_rows,
        "m2t_ledger": {
            "source": "independent_actual",
            "total": contract.measurement_count,
        },
        "output_ledger": {
            "source": "independent_actual",
            "committed_tokens": 7 * contract.measurement_count,
        },
    }


def test_contract_fixes_finite_fifo_fixture(contract_bs64, contract_bs32):
    assert contract_bs64.cohort == "extension90"
    assert contract_bs64.workload_seed == 20261206
    assert contract_bs64.generation_cap == 512
    assert contract_bs64.template_kind == "gemma_native_chat_template"
    assert contract_bs64.measurement_count == 2048
    assert contract_bs64.warmup_count == max(256, 2 * 64)
    assert contract_bs32.warmup_count == max(256, 2 * 32)

    warm_ids = [request.rid for request in contract_bs64.warmup_requests]
    measure_ids = [request.rid for request in contract_bs64.measurement_requests]
    assert len(warm_ids) == len(set(warm_ids))
    assert len(measure_ids) == len(set(measure_ids))
    assert set(warm_ids).isdisjoint(measure_ids)
    assert all(request.max_new_tokens == 512 for request in contract_bs64.measurement_requests)
    assert all(request.template_kind == "gemma_native_chat_template" for request in contract_bs64.measurement_requests)
    seeds = [request.seed for request in contract_bs64.measurement_requests]
    assert len(seeds) == len(set(seeds))
    assert contract_bs64.measurement_input_sha256 == contract_bs32.measurement_input_sha256
    assert contract_bs64.contract_sha256 != contract_bs32.contract_sha256


def test_exact_llada_20261206_shuffle_once():
    order = fifo.llada_extension90_task_order(extension90_fixture())
    indices = [task["index"] for task in order]
    assert indices == EXPECTED_SHUFFLED_TASK_INDICES
    assert len(indices) == 90
    assert hashlib.sha256(
        json.dumps(indices, separators=(",", ":")).encode()
    ).hexdigest() == fifo.SHUFFLED_TASK_INDEX_SHA256


def test_warmup_and_measurement_restart_same_llada_order(contract_bs64, contract_bs32):
    expected_head = EXPECTED_SHUFFLED_TASK_INDICES
    assert [request.task_index for request in contract_bs64.warmup_requests[:90]] == expected_head
    assert [request.task_index for request in contract_bs64.measurement_requests[:90]] == expected_head
    assert contract_bs64.warmup_requests[90].task_index == expected_head[0]
    assert contract_bs64.measurement_requests[90].task_index == expected_head[0]

    warm64 = contract_bs64.warmup_requests[:len(contract_bs32.warmup_requests)]
    for left, right in zip(warm64, contract_bs32.warmup_requests):
        assert left.task_index == right.task_index
        assert left.prompt == right.prompt
        assert left.input_ids == right.input_ids
        assert left.seed == right.seed
        assert left.max_new_tokens == right.max_new_tokens


def test_native_template_is_used_without_wrapping(contract_bs64, tokenizer):
    first = tokenizer.calls[0]
    assert first["tokenize"] is True
    assert first["add_generation_prompt"] is True
    assert first["messages"] == [
        {"role": "user", "content": contract_bs64.warmup_requests[0].prompt}
    ]
    assert contract_bs64.warmup_requests[0].input_ids == (73, 2, 3)


def test_summary_keeps_output_m2t_and_q_ledgers_independent(contract_bs64):
    result = accepted_result(contract_bs64)
    summary = fifo.summarize_fifo_result(contract_bs64, result)

    assert summary["accepted"] is True
    assert summary["warmup_separate"] is True
    assert summary["decoder_forward_count"] == 2048 // 64
    assert summary["active_participations"] == 2048
    assert summary["m2t_ledger"]["total"] == 2048
    assert summary["m2t_ledger"]["per_decoder_forward"] == 64.0
    assert summary["output_ledger"]["committed_tokens"] == 7 * 2048
    assert summary["output_ledger"]["committed_tokens_per_second"] == pytest.approx(3584.0)
    assert summary["output_ledger"]["source"] == "independent_actual"

    q = summary["physical_decoder_q"]
    assert q["total"] == 150 * 2048
    assert q["q_per_forward"] == 9600.0
    assert q["q_per_active"] == 150.0
    assert summary["metric_definitions"]["q_per_forward"] != summary["metric_definitions"]["q_per_active"]
    assert summary["occupancy"]["full_waves"] == 2048 // 64
    assert summary["occupancy"]["drain_waves"] == 0
    assert summary["occupancy"]["active_histogram"] == {64: 32}


def test_reject_backlogged_partial_batch(contract_bs64):
    result = accepted_result(contract_bs64)
    partial_wave = result["waves"][-1]
    partial_wave["groups"] = partial_wave["groups"][:-1]
    partial_wave["work_remaining_after"] = 1
    with pytest.raises(fifo.ResultRejected, match="partial while"):
        fifo.summarize_fifo_result(contract_bs64, result)


def test_reject_contract_mismatch(contract_bs64):
    result = accepted_result(contract_bs64)
    result["contract_sha256"] = "different"
    with pytest.raises(fifo.ResultRejected, match="FIFO contract"):
        fifo.summarize_fifo_result(contract_bs64, result)


def test_client_cap_and_physical_width_are_distinct():
    ds = [dict(admitted=["a", "b"], completed=["a"], active_before_wait=2, pending=1),
          dict(admitted=["c"], completed=["b", "c"], active_before_wait=2, pending=0)]
    fifo.validate_client_dispatches(ds, ["a", "b", "c"], 2)
    for key, bad in (("admitted", ["b"]), ("completed", ["c"]),
                     ("active_before_wait", 1), ("pending", 0)):
        with pytest.raises(fifo.ResultRejected):
            fifo.validate_client_dispatches([dict(ds[0], **{key: bad}), ds[1]], ["a", "b", "c"], 2)
    with pytest.raises(fifo.ResultRejected, match="drained"):
        fifo.validate_client_dispatches(ds[:1], ["a", "b", "c"], 2)


def test_backlogged_split_forward_not_discarded_in_client_report(contract_bs64):
    result = accepted_result(contract_bs64)
    dispatches = []
    for wave in result["waves"]:
        ids = [g["rid"] for g in wave["groups"]]
        dispatches.append(dict(admitted=ids, completed=ids, active_before_wait=len(ids),
                               pending=wave["work_remaining_after"]))
    result["client_dispatches"] = dispatches
    first = result["waves"][0]
    result["waves"][:1] = [dict(first, groups=first["groups"][:1]),
                           dict(first, groups=first["groups"][1:])]
    with pytest.raises(fifo.ResultRejected, match="partial while"):
        fifo.summarize_fifo_result(contract_bs64, result)
    summary = fifo.summarize_fifo_result(contract_bs64, result, occupancy_basis="max_live_requests")
    assert summary["occupancy"]["partial_while_queued"] == 2
    assert summary["occupancy"]["drain_waves"] == 0
    assert summary["m2t_ledger"]["per_decoder_forward"] == 2048 / 33
    assert summary["physical_decoder_q"]["q_per_active"] == 150


def test_oom_has_no_performance_data(contract_bs64):
    result = accepted_result(contract_bs64)
    result["status"] = "oom"
    result["reason"] = "allocator OOM"
    with pytest.raises(fifo.OomExcluded) as caught:
        fifo.summarize_fifo_result(contract_bs64, result)
    receipt = caught.value.receipt
    assert receipt["accepted"] is False
    assert receipt["status"] == "oom_excluded"
    assert receipt["metrics"] is None
    assert not set(receipt) & {"wall_seconds", "q_per_forward", "q_per_active", "m2t_per_forward"}
