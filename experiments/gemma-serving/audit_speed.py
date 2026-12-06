"""Audit a completed SGLang native or Mixed-Q FIFO run on the cluster."""
import argparse
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
import json
import math
from pathlib import Path

from .fifo_contract import build_fifo_contract, load_extension90_snapshot
from .native_fifo import NativeRequest


def require(ok, description):
    if not ok:
        raise ValueError(description)


def audit_phase(report, expected, bs, backend):
    ids = [r.rid for r in expected]
    raw = [asdict(NativeRequest(r.rid, r.input_ids, r.seed, r.max_new_tokens))
           for r in expected]
    digest = sha256(json.dumps(raw, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    require(report["input_manifest_sha256"] == digest, "actual FIFO inputs differ")
    require(report["backend"]["backend"] == backend, "wrong runtime")
    require(report["request_order"] == ids and report["completed_requests"] == len(ids),
            "unexpected FIFO population or order")
    require(report["max_active_limit"] == bs, "wrong concurrency")
    require(report["m2t_status"] == "observed", "M2T was not observed")
    rows = report["results"]
    require([r["rid"] for r in rows] == ids, "wrong completion ledger")
    require(all(r["stop"] in ("cap", "eos") and 0 <= r["committed_tokens"]
                <= len(r["output_ids"]) <= e.max_new_tokens and
                (r["stop"] != "cap" or len(r["output_ids"]) == e.max_new_tokens)
                and r["prefill_q"] == len(e.input_ids)
                for r, e in zip(rows, expected)), "wrong terminal/cap/prompt")
    active = []
    cursor = forwards = total_q = participations = 0
    for dispatch in report["dispatches"]:
        added = dispatch["admitted"]
        require(added == ids[cursor:cursor + len(added)], "non-FIFO admission")
        cursor += len(added)
        active.extend(added)
        require(active == dispatch["active"] and len(active) <= bs and
                (len(active) == bs or cursor == len(ids)), "incorrect refill")
        done = set(dispatch["completed"])
        require(len(done) == len(dispatch["completed"]) and done <= set(active),
                "invalid completion")
        active = [rid for rid in active if rid not in done]
        forwards += dispatch["decoder_forwards"]
        total_q += dispatch["decoder_q"]
        participations += dispatch["decoder_participations"]
    require(not active and cursor == len(ids), "incomplete drain")
    hist = Counter({int(k): v for k, v in report["decoder_occupancy_histogram"].items()})
    require(all(0 < k <= bs and v > 0 for k, v in hist.items()) and hist[bs] > 0,
            "target decoder occupancy never reached")
    require(forwards == sum(hist.values()) == report["decoder_forwards"], "F mismatch")
    require(total_q == sum(r["decoder_q"] for r in rows) == report["decoder_query_rows"],
            "physical Q mismatch")
    require(participations == sum(k*v for k, v in hist.items()) ==
            sum(r["decoder_forwards"] for r in rows) == report["decoder_request_participations"],
            "participation mismatch")
    m2t = sum(r["decoder_m2t"] for r in rows)
    tokens = sum(r["committed_tokens"] for r in rows)
    seconds = report["wall_seconds"]
    require(m2t == report["decoder_m2t"] and tokens == report["committed_non_special_tokens"]
            and math.isfinite(seconds) and seconds > 0, "invalid M2T/output/time")
    return dict(requests=len(ids), full_waves=hist[bs], decoder_F=forwards,
                physical_Q=total_q, participations=participations, m2t=m2t,
                delivered_tokens=tokens, seconds=seconds, tpf=m2t/forwards,
                tokens_per_second=tokens/seconds, mean_q=total_q/participations)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("method", choices=("mixedq", "native"))
    p.add_argument("bs", type=int, choices=(2, 4, 8, 16, 32, 64))
    p.add_argument("--headroom-percent", type=int, choices=(0, 10, 20, 30))
    for name in ("run", "corpus", "checkpoint"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    from transformers import AutoProcessor
    tasks, src = load_extension90_snapshot(a.corpus)
    tok = AutoProcessor.from_pretrained(a.checkpoint, local_files_only=True).tokenizer
    contract = build_fifo_contract(tasks, tok, batch_size=a.bs, corpus_manifest_sha256=src)
    native = a.method == "native"
    def load(name):
        return json.loads((a.run / name).read_bytes())
    if native:
        qual = load("fifo/qualification.json")
        require(qual["performance_qualified"], "native failed qualification")
    warm_path = a.run / ("fifo/warmup.json" if native else f"{a.bs}-warmup.json")
    report_path = a.run / ("fifo/result.json" if native else f"{a.bs}-measurement.json")
    warm_bytes, report_bytes = warm_path.read_bytes(), report_path.read_bytes()
    warm, report = json.loads(warm_bytes), json.loads(report_bytes)
    require(report["status"] == "complete" and report["formal_finite_fifo"] is True and
            report["measurement_input_sha256"] == contract.measurement_input_sha256 and
            report["contract_sha256"] == contract.contract_sha256, "not a formal contract run")
    fields = {}
    if native:
        require(a.headroom_percent is None, "native does not have a headroom setting")
        require(report["memory_mode"] == "v4", "not frozen native runtime")
    else:
        if a.headroom_percent is not None:
            pct = a.headroom_percent
            for phase in (warm, report):
                ledger = phase["planning"]
                require(phase["backend"]["policy"] == "edge-r2-quoted-default-v2" and
                        phase["policy_arm"] == ("include_zero" if pct else "control") and
                        phase["latency_margin"] == pct/100 and
                        ledger["waves"] == phase["decoder_forwards"] and
                        ledger["base_rows"] + ledger["additional_rows"] == phase["decoder_query_rows"] and
                        (pct or not (ledger["upgraded_requests"] or ledger["additional_rows"])),
                        "headroom setting/physical ledger mismatch")
            fields.update(headroom_percent=pct, planning=report["planning"])
        else:
            require(report["backend"]["policy"] == "edge-r2-include-zero", "specify headroom for a v2 run")
            fields["diagnostic_only"] = True
        require(report["time_sha256"] == "c3c1016e7abd43877606b583b85c45aa72ea4148a30ed93dac03ca3c301b3515" and
                report["response_sha256"] == "a20e081d2e6b186b4e75b5e51cca683bd57e21efbadac57efa72d83da9ed46db",
                "not frozen Mixed-Q policy/input")
    backend = "sglang_dense_native_generate" if native else "mixedq_sglang_gemma"
    audit_phase(warm, contract.warmup_requests, a.bs, backend)
    out = audit_phase(report, contract.measurement_requests, a.bs, backend)
    print(json.dumps(dict(schema="gemma-serving-audit-v1", status="measured",
                          method=a.method, batch_size=a.bs, run=a.run.name,
                          measurement_input_sha256=contract.measurement_input_sha256,
                          warmup_sha256=sha256(warm_bytes).hexdigest(),
                          result_sha256=sha256(report_bytes).hexdigest(),
                          **fields, **out)))


if __name__ == "__main__":
    main()
