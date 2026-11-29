"""Project the sealed n164 merge to a compact ledger, or reduce that ledger offline."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import mean
import sys


MERGE_SHA = "0815c6da0832fa6deb52d54f3d9f3eca86f2fc8209b1d3af5380a243f925df6b"
SCHEMA = "gemma-q256-verify-compact90-v1"
ARMS = ("fill_head", "verify_paid", "native_historical", "ibs_cap_256_historical")
BILLS = ("D", "D_Q", "E", "E_Q", "F", "N", "Q", "correct")
SIX = (7, 13, 25, 33, 55, 71)
V2 = (51, 54, 58, 61, 64, 67, 70, 74, 77, 80, 83, 86, 89)
COHORTS = {
    "all90": range(90),
    "original30": range(30),
    "new60": range(30, 90),
    "outside84": [i for i in range(90) if i not in SIX],
    "screening6": SIX,
}
FLAGS = ("historical_replay_exact", "same_output_ids", "score_equal",
         "full_verify_logits_equal", "verify_retained")


def need(condition, message):
    if not condition:
        raise ValueError(message)


def digest(value):
    canonical = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode()).hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n",
                    encoding="utf-8")


def project_row(row):
    compact = {k: row[k] for k in (
        "index", "seed", "dataset", "task_id", "lane", "gpu_uuid", "tokenized_input_sha",
        "certificate_version", "raw_sha", "fused_F", "verify_count", "saved_decoder_Q", *FLAGS)}
    compact["arms"] = {
        arm: {k: m[k] for k in (*BILLS, "status", "peak_Q", "prefill_Q", "verify_F",
                               "output_ids_sha", "raw_sha") if k in m}
        for arm, m in row["arms"].items()
    }
    verified = row["full_verifies"]
    v2 = row["certificate_version"] == "v2"
    layers = row.get("physical_verify_layers")
    need(len(verified) == row["verify_count"] and (layers is not None) == v2,
         f"bad verification coverage: {row['index']}")
    if v2:
        need(len(layers) == len(verified), f"missing v2 layer receipts: {row['index']}")
        compact["historical_raw_sha"] = row["historical_raw_sha"]
    events = []
    for j, event in enumerate(verified):
        left, right = (event[a] for a in ARMS[:2])
        need(left["actual_Q"] == right["actual_Q"] == 256
             and left["logits"] == right["logits"] and left["argmax_sha"] == right["argmax_sha"],
             f"verification differs: {row['index']}/{j}")
        item = dict(head=event["head"], epoch=event["epoch"], actual_Q=256,
                    fill_head_tick=left["tick"], verify_paid_tick=right["tick"],
                    fused=right["fused"], logits=left["logits"], argmax_sha=left["argmax_sha"])
        if v2:
            receipt = layers[j]
            need([v["layer"] for v in receipt] == list(range(30))
                 and {v["kind"] for v in receipt} == {"full_attention", "sliding_attention"}
                 and all(v["q"] == 256 and v["logical_epoch"] == event["epoch"]
                         and v["column_end"] == event["epoch"] + 256
                         and v["column_start"] == event["epoch"] - v["physical_prefix"] >= 0
                         and v["K"]["shape"][-2] == v["V"]["shape"][-2] == v["physical_prefix"] + 256
                         and v["wave_mask"]["dtype"] == "torch.bool"
                         and v["wave_mask"]["shape"] == [1, 1, 256, v["physical_prefix"] + 256]
                         and v["native_K_equals_wave_K"] and v["native_V_equals_wave_V"]
                         for v in receipt), f"invalid v2 layer receipt: {row['index']}/{j}")
            item["physical_v2"] = dict(
                layers=len(receipt), layer_receipt_sha256=digest(receipt),
                column_starts=sorted({v["column_start"] for v in receipt}),
                physical_prefixes=sorted({v["physical_prefix"] for v in receipt}))
        events.append(item)
    compact["full_verifies"] = events
    return compact


def project(source_bytes):
    need(hashlib.sha256(source_bytes).hexdigest() == MERGE_SHA, "n164 merge SHA256 differs")
    source = json.loads(source_bytes)
    need(source["complete"] and not source["uniform_v2"], "expected complete mixed merge")
    proof = source["evidence"]["a3_v2"]["proof"]
    return {
        "schema": SCHEMA, "decoder_offer": 256, "source_merge_sha256": MERGE_SHA,
        "source_merge_schema": source["schema"], "source_merger_sha256": source["source_sha"],
        "scope": source["scope"], "visibility_counterexample": source["visibility_counterexample"],
        "sources": {
            "prior_v1": source["evidence"]["prior_v1"],
            "a3_v2": {k: v for k, v in source["evidence"]["a3_v2"].items() if k != "proof"}
            | {"proof": {k: proof[k] for k in ("gpu_uuid", "pid", "start_ticks", "registration",
                                               "source_entry", "verify_overlay")}},
            "historical_references": source["evidence"]["historical_references"],
        },
        "rows": [project_row(r) for r in source["rows"]],
    }, source["cohorts"]


def reduce(data):
    rows = data["rows"]
    need(data["schema"] == SCHEMA and data["decoder_offer"] == 256
         and data["source_merge_sha256"] == MERGE_SHA, "unexpected compact ledger")
    need([r["index"] for r in rows] == list(range(90)), "missing, duplicated or unordered indices")
    need(tuple(r["index"] for r in rows if r["certificate_version"] == "v2") == V2,
         "wrong v2 panel")
    for r in rows:
        i, version = r["index"], r["certificate_version"]
        a, b = (r["arms"][k] for k in ARMS[:2])
        need(version in ("v1", "v2") and all(r[k] is True for k in FLAGS),
             f"missing paired evidence: {i}")
        need((version != "v2" or r["lane"] == "A3")
             and set(r["raw_sha"]) == set(ARMS[:2]) and set(r["arms"]) == set(ARMS),
             f"bad arm provenance: {i}")
        for name, m in r["arms"].items():
            need(all(type(m[k]) is int and m[k] >= 0 for k in BILLS if k != "correct")
                 and type(m["correct"]) is bool and m["F"] == m["D"] + m["E"] > 0
                 and m["Q"] == m["D_Q"] + m["E_Q"] and m["E_Q"] == 256*m["E"]
                 and m["D_Q"] <= 256*m["D"], f"bad {name} physical bill: {i}")
        need(a["output_ids_sha"] == b["output_ids_sha"]
             and all(a[k] == b[k] for k in ("N", "E", "E_Q", "prefill_Q", "correct"))
             and 0 < a["peak_Q"] <= 256 and 0 < b["peak_Q"] <= 256
             and a["F"]-b["F"] == r["fused_F"]
             and a["D_Q"]-b["D_Q"] == r["saved_decoder_Q"] >= 0, f"paired mismatch: {i}")
        events = r["full_verifies"]
        need(a["verify_F"] == b["verify_F"] == r["verify_count"] == len(events)
             and sum(e["fused"] for e in events) == r["fused_F"]
             and all(e["actual_Q"] == 256 and
                     (("physical_v2" in e) == (version == "v2")) and
                     (version != "v2" or e["physical_v2"]["layers"] == 30)
                     for e in events), f"bad retained-verify evidence: {i}")
    cohorts = {}
    for name, ids in COHORTS.items():
        cases = [rows[i] for i in ids]
        counts = Counter(r["certificate_version"] for r in cases)
        arms, transitions, flips = {}, {}, {}
        for arm in ARMS:
            ms = [r["arms"][arm] for r in cases]
            s = {k: sum(m[k] for m in ms) for k in BILLS}
            arms[arm] = dict(s, requests=len(ms), macro_TPF=mean(m["N"]/m["F"] for m in ms),
                             pooled_TE_decoder_Q=s["N"]/s["D_Q"], pooled_TE_total_Q=s["N"]/s["Q"])
            moves = [(r["index"], m["correct"], r["arms"]["verify_paid"]["correct"])
                     for r, m in zip(cases, ms)]
            transitions[arm] = {
                "gains": [i for i, x, y in moves if not x and y],
                "losses": [i for i, x, y in moves if x and not y],
            }
            flips[arm] = [i for i, x, y in moves if x != y]
        cohorts[name] = dict(
            coverage=len(cases), certificate_counts={v: counts[v] for v in ("v1", "v2")},
            arms=arms, quality_flips=flips, verify_paid_vs_reference=transitions,
            fused_F=sum(r["fused_F"] for r in cases),
            retained_verify_F=sum(r["verify_count"] for r in cases),
            saved_decoder_Q=sum(r["saved_decoder_Q"] for r in cases))
    return dict(schema="gemma-q256-verify-comparison-v1", decoder_offer=256,
                source_merge_sha256=MERGE_SHA, cohorts=cohorts)


def check_source(summary, expected):
    actual = summary["cohorts"]
    need(actual.keys() == expected.keys(), "wrong source cohorts")
    for cohort, s in expected.items():
        need({k: actual[cohort][k] for k in s} == s, f"source aggregates differ: {cohort}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", help="Compact ledger path, or the sealed merge with --compact-out; '-' is stdin")
    p.add_argument("--compact-out", type=Path)
    p.add_argument("--summary-out", type=Path, required=True)
    a = p.parse_args()
    payload = sys.stdin.buffer.read() if a.input == "-" else Path(a.input).read_bytes()
    if a.compact_out:
        data, expected = project(payload)
        summary = reduce(data)
        check_source(summary, expected)
        write_json(a.compact_out, data)
    else:
        summary = reduce(json.loads(payload))
    write_json(a.summary_out, summary)


if __name__ == "__main__":
    main()
