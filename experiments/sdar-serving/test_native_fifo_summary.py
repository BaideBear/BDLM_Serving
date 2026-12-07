import importlib
import json

import pytest

m = importlib.import_module("experiments.sdar-serving.native_fifo_summary")


def write_run(root, fault=None):
    native = root / "native"
    native.mkdir()
    def save(path, obj):
        path.write_text(json.dumps(obj))
    save(root / "handoff.json", dict(kind="native-fifo", ok=True, gpu_started=True,
         holder_restored=True, restoration_required=False, exit_code=0, gpu=4, uuid=m.UUID[4]))
    plan = dict(algorithm="LowConfidence", block_size=32, threshold=.9, generation_cap=512,
                warmup_count=256, measurement_count=2048)
    report = dict(run=dict(mode="fifo", formal=True, status="complete", gpu_uuid=m.UUID[4],
                  source_contract_sha256="test", plan=plan, output_special_ids=[99]))
    with (native / "physical-ledger.jsonl").open("w") as raw:
        def event(record, **kw):
            print(json.dumps(dict(record=record, unknown_pool_indices=0, **kw)), file=raw)
        for phase, short, n, length in [("warmup", "warm", 256, 1), ("measurement", "measure", 2048, 2)]:
            ids = [f"sdar-fifo-{short}-{i:05d}" for i in range(n)]
            plan[f"{phase}_request_ids"] = ids
            plan[f"{phase}_input_sha256"] = sha = m.MEASURE_DIGEST if phase == "measurement" else "warm"
            results = [dict(rid=i, decoder_q=32, decoder_m2t=length, decoder_forwards=1,
                            output_ids=[3]*length+[99], stop="eos", committed_tokens=length) for i in ids]
            report[phase] = dict(results=results, request_order=ids, completed_requests=n, max_active_limit=16,
                decoder_occupancy_histogram={"16": n//16},
                input_manifest_sha256=sha, decoder_forwards=n//16, decoder_query_rows=32*n,
                decoder_m2t=n*length, decoder_request_participations=n, committed_non_special_tokens=n*length,
                wall_seconds=4 if phase == "measurement" else 200)
            event("prompt_forward", physical_q=0, rows_by_seq={})
            for i in range(0, n, 16):
                rids = ids[i:i+16]
                event("physical_forward", active_requests=16, physical_q=512, rows_by_seq=dict.fromkeys(rids, 32))
                event("dllm_scheduler_call", mask_to_token=16*length, m2t_by_seq=dict.fromkeys(rids, length))
    if fault == "delivery":
        report["measurement"]["results"][10]["committed_tokens"] += 1
    elif fault == "phase":
        report["measurement"]["request_order"] = plan["warmup_request_ids"]
    save(native / "result.json", report)


@pytest.mark.parametrize("fault", [None, "delivery", "phase"])
def test_paired_native_summary(tmp_path, fault):
    write_run(tmp_path, fault)
    if fault:
        with pytest.raises(ValueError):
            m.summarize(tmp_path, 16)
    else:
        s = m.summarize(tmp_path, 16)
        assert (s["F"], s["TPF"], s["tokens_per_second"], s["mean_q"]) == (128, 32, 1024, 32)
