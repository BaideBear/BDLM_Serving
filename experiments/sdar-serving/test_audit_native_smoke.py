import importlib
import json

import pytest

m = importlib.import_module("experiments.sdar-serving.audit_native_smoke")


@pytest.fixture
def files(tmp_path):
    native = tmp_path / "native"
    native.mkdir()
    h = dict(ok=True, gpu_started=True, holder_restored=True, restoration_required=False,
             exit_code=0, kind="native-smoke", gpu=4, uuid=m.UUID[4])
    ids = ["a", "b"]
    plan = dict(block_size=32, threshold=.9, generation_cap=512, warmup_count=256,
                measurement_count=2048, measurement_request_ids=ids, warmup_request_ids=["w"])
    s = dict(completed_requests=2, decoder_forwards=2, decoder_query_rows=96, decoder_m2t=5,
             request_order=ids, committed_non_special_tokens=3, results=[
                 dict(rid=r, decoder_q=32*f, decoder_forwards=f, decoder_m2t=n,
                      committed_tokens=len(tokens), output_ids=tokens, stop="eos")
                 for r, f, n, tokens in [("a", 1, 2, [42]), ("b", 2, 3, [11, 12])]])
    ledger = dict(physical_forwards=2, physical_q=96, mask_to_token=5,
                  rows_by_seq={"a": 32, "b": 64}, m2t_by_seq={"a": 2, "b": 3})
    events = [
        dict(record="prompt_forward", physical_q=0),
        dict(record="physical_forward", physical_q=64, rows_by_seq={"a": 32, "b": 32}),
        dict(record="physical_forward", physical_q=32, rows_by_seq={"b": 32}),
        dict(record="dllm_scheduler_call", mask_to_token=5, m2t_by_seq={"a": 2, "b": 3}),
    ]
    report = dict(run=dict(plan=plan, mode="smoke", gpu_uuid=m.UUID[4], gpu_started=True,
                           status="complete", formal=False), smoke=s, physical_ledger=ledger)

    def write():
        (tmp_path / "handoff.json").write_text(json.dumps(h))
        (native / "result.json").write_text(json.dumps(report))
        (native / "physical-ledger.jsonl").write_text(
            "\n".join(json.dumps(e | {"unknown_pool_indices": 0}) for e in events))
        return tmp_path

    return write, report, events


def test_two_request_packed_forward(files):
    write, _, _ = files
    assert m.audit(write()) == dict(gpu=4, requests=2, F=2, Q=96, M2T=5, formal=False)


@pytest.mark.parametrize("fault", ["uuid", "warmup", "receipt", "row_owner", "edits"])
def test_invalid_evidence(files, fault):
    write, report, events = files
    if fault == "uuid":
        report["run"]["gpu_uuid"] = m.UUID[0]
    elif fault == "warmup":
        report["run"]["plan"]["warmup_request_ids"] = ["a"]
    elif fault == "receipt":
        report["smoke"]["results"][0]["rid"] = "b"
    elif fault == "row_owner":
        events[2]["rows_by_seq"] = {"a": 32}
    else:
        events[3]["m2t_by_seq"] = {"a": 3, "b": 2}
    with pytest.raises(ValueError):
        m.audit(write())
