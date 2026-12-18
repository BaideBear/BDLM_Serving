#!/usr/bin/env python3
"""Collect completed TP1 LLaDA SLO retests and recompute the published metrics."""

from __future__ import annotations

from collections import Counter
import csv
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
import re
from runpy import run_path
import sys

MODELS = ("llada20", "llada21")
CORPORA = ("sharegpt", "wildchat", "longbench")
RATES = tuple(range(1, 11))
FIELDS = (
    "model",
    "corpus",
    "method",
    "source_cohort",
    "nominal_rate",
    "actual_rate",
    "seed",
    "host",
    "gpu_uuid",
    "trace_sha256",
    "receipt_sha256",
    "prewarm_receipt_sha256",
    "concurrency_cap",
    "formal_arrivals",
    "successful_nonempty",
    "policy",
    "same_gpu_as_mixedq",
    "empty_success",
    "unsuccessful",
    "p90_tpot_ms",
    "p90_including_wait_ms",
    "p90_including_wait_all_arrivals_ms",
    "p90_wait_common_ms",
    "common_nonempty",
    "goodput_req_s",
    "slo_attainment",
    "stable",
    "joint_slo",
    "prewarm",
    "prewarm_same_engine",
    "prewarm_timeout",
    "effective_kv",
    "output_tok_s",
    "peak_active",
    "nonempty_finished_in_window",
    "queue_growth",
    "mask_threshold",
    "edit_threshold",
    "time_headroom",
    "soft_row_cap_enabled",
    "source",
)
LABEL = re.compile(
    r"^(\d+)-slo-pd-burst-(llada20|llada21)-(sharegpt|wildchat|longbench)-"
    r"(\d+)\.000-s0\.summary\.json$"
)


def normalize_uuid(value: str | None) -> str:
    if not value:
        return ""
    value = value.strip()
    return value if value.startswith("GPU-") else f"GPU-{value}"


def host_for(root: Path) -> str:
    text = str(root.resolve())
    if text.startswith("/data0/gs/"):
        return "n33"
    if text.startswith("/data1/project_data/"):
        return "n164"
    return "local"


def score_window(trace: dict, receipt: dict, summary: dict, threshold: float, accounting: dict) -> dict:
    warm_end, load_end, window_s = (accounting[k] for k in ("WARM_END", "LOAD_END", "WINDOW_S"))
    cap = receipt["admission_schedule"]["active_watermark"]
    calculated = accounting["summarize"](trace, receipt["requests"], cap, threshold)
    # The upstream writer computes longest_at_cap_s with the engine batch
    # (256), while the policy admission cap is 128. Recompute stability under
    # the admission cap and compare every cap-independent published field.
    for key, value in json.loads(json.dumps(calculated)).items():
        if key in ("longest_at_cap_s", "stable"):
            continue
        if summary.get(key) != value:
            raise ValueError(
                f"published window summary disagrees with the per-request receipt: {key}"
            )
    arrivals = {row["rid"]: int(row["arrival_ns"]) for row in trace["requests"]}
    records = {row["rid"]: row for row in receipt["requests"]}
    in_window = {
        rid: arrival
        for rid, arrival in arrivals.items()
        if warm_end <= arrival < load_end
    }
    if set(records) != set(arrivals):
        raise ValueError("receipt/request roster mismatch")
    waits = {}
    finished = sum(
        row["status"] == "ok" and row["output_tokens"] > 0
        and warm_end <= row["finished_ns"] < load_end
        for row in records.values()
    )
    by_status = Counter()
    for rid, arrival in in_window.items():
        row = records[rid]
        by_status[row["status"]] += 1
        tokens = int(row["output_tokens"])
        if row["status"] == "ok" and tokens > 0 and row.get("chunks"):
            waits[rid] = (int(row["chunks"][-1]["at_ns"]) - arrival) / (tokens * 1e6)
    population = len(in_window)
    good = sum(wait <= threshold for wait in waits.values())
    stable = bool(calculated["stable"] and finished >= 0.95 * population)
    rank = ceil(0.9 * population)
    all_arrival = sorted(waits.values())[rank - 1] if len(waits) >= rank else None
    return {
        "formal_arrivals": population,
        "successful_nonempty": len(waits),
        "empty_success": by_status["ok"] - len(waits),
        "unsuccessful": population - by_status["ok"],
        "p90_tpot_ms": summary["p90_tpot_ms"],
        "p90_including_wait_ms": accounting["percentile90"](waits.values()),
        "p90_including_wait_all_arrivals_ms": all_arrival,
        "goodput_req_s": good / window_s,
        "slo_attainment": good / population,
        "stable": stable,
        "joint_slo": stable and good >= 0.9 * population,
        "nonempty_finished_in_window": finished,
        "queue_growth": summary["backlog_at_window_end"] - summary["backlog_at_window_start"],
    }


def scan_root(root: Path, trace_root: Path) -> list[dict]:
    rows = []
    markers = sorted((root / "slo").glob("*/*.exit"))
    if not markers:
        return rows
    accounting_file = root / "online" / "online-accounting.py"
    if not accounting_file.is_file():
        accounting_file = Path(__file__).resolve().parent / "online" / "online-accounting.py"
    accounting = run_path(str(accounting_file))
    for marker in markers:
        model = marker.parent.name
        corpus = marker.name[:-5]
        if model not in MODELS or corpus not in CORPORA or marker.read_text().strip() != "0":
            continue
        run = marker.with_name(corpus)
        online = run / "evaluation" / "online"
        by_rate = {rate: [] for rate in RATES}
        for path in sorted(online.glob("*.summary.json")):
            match = LABEL.fullmatch(path.name)
            if match is None or match.group(2) != model or match.group(3) != corpus:
                continue
            by_rate[int(match.group(4))].append((int(match.group(1)), path))
        for rate in RATES:
            entries = sorted(by_rate[rate])
            if len(entries) != 2 or entries[1][0] != entries[0][0] + 1:
                raise ValueError(f"expected prewarm+formal pair for {model}/{corpus} rate {rate}: {entries}")
            warm_summary_path = entries[0][1]
            formal_summary_path = entries[1][1]
            warm_receipt_path = warm_summary_path.with_name(warm_summary_path.name.replace(".summary.json", ".receipt.json"))
            formal_receipt_path = formal_summary_path.with_name(formal_summary_path.name.replace(".summary.json", ".receipt.json"))
            warm_summary = json.loads(warm_summary_path.read_text())
            formal_summary = json.loads(formal_summary_path.read_text())
            warm_receipt_raw = warm_receipt_path.read_bytes()
            formal_receipt_raw = formal_receipt_path.read_bytes()
            warm_receipt = json.loads(warm_receipt_raw)
            formal_receipt = json.loads(formal_receipt_raw)
            trace_path = trace_root / f"{model}-{corpus}-{rate}.000-s0.json"
            trace_raw = trace_path.read_bytes()
            trace = json.loads(trace_raw)
            digest = sha256(trace_raw).hexdigest()
            for receipt in (warm_receipt, formal_receipt):
                if receipt["trace_sha256"] != digest:
                    raise ValueError(f"trace SHA mismatch: {trace_path}")
            threshold = 100.0 if corpus == "longbench" else 50.0
            score = score_window(trace, formal_receipt, formal_summary, threshold, accounting)
            score_window(trace, warm_receipt, warm_summary, threshold, accounting)
            same_engine = (
                formal_receipt["interleaved_window"]["process"]
                == warm_receipt["interleaved_window"]["process"]
            )
            rows.append(
                {
                    "model": model,
                    "corpus": corpus,
                    "method": "mixedq",
                    "source_cohort": "tp1-retest-20261218",
                    "nominal_rate": rate,
                    "actual_rate": score["formal_arrivals"] / accounting["WINDOW_S"],
                    "seed": trace["seed"],
                    "host": host_for(root),
                    "gpu_uuid": normalize_uuid(formal_receipt.get("gpu_uuid")),
                    "trace_sha256": digest,
                    "receipt_sha256": sha256(formal_receipt_raw).hexdigest(),
                    "prewarm_receipt_sha256": sha256(warm_receipt_raw).hexdigest(),
                    "concurrency_cap": formal_receipt["admission_schedule"]["active_watermark"],
                    "policy": formal_receipt["online_policy"],
                    "same_gpu_as_mixedq": True,
                    **score,
                    "p90_wait_common_ms": "",
                    "common_nonempty": "",
                    "prewarm": "独立同负载预演" if same_engine else "同负载预演后引擎重启",
                    "prewarm_same_engine": same_engine,
                    "prewarm_timeout": warm_summary["measurement_status_counts"].get("timeout", 0),
                    "effective_kv": formal_receipt["effective_kv"],
                    "output_tok_s": formal_summary["output_tok_s"],
                    "peak_active": formal_summary["peak_active"],
                    "mask_threshold": formal_summary["mask_threshold"],
                    "edit_threshold": formal_summary["edit_threshold"],
                    "time_headroom": formal_summary["time_headroom"],
                    "soft_row_cap_enabled": formal_summary["soft_row_cap_enabled"],
                    "source": str(formal_receipt_path),
                }
            )
    return rows


def main() -> int:
    if len(sys.argv) < 4:
        raise SystemExit("collect_slo.py OUTPUT.csv TRACES_DIR ROOT [ROOT ...]")
    output = Path(sys.argv[1])
    traces = Path(sys.argv[2])
    roots = [Path(value) for value in sys.argv[3:]]
    rows = []
    for root in roots:
        rows.extend(scan_root(root, traces))
    rows.sort(key=lambda row: (MODELS.index(row["model"]), CORPORA.index(row["corpus"]), row["nominal_rate"]))
    keys = {(row["model"], row["corpus"], row["nominal_rate"]) for row in rows}
    if len(keys) != len(rows):
        raise SystemExit("duplicate SLO results")
    expected = {(m, c, r) for m in MODELS for c in CORPORA for r in RATES}
    missing = expected - keys
    bad_headroom = [row for row in rows if abs(float(row["time_headroom"]) - 1.0) > 1e-9]
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(
        json.dumps(
            {
                "rows": len(rows),
                "expected": len(expected),
                "missing": len(missing),
                "bad_headroom": len(bad_headroom),
                "output": str(output),
            },
            indent=2,
        )
    )
    return 1 if missing or bad_headroom else 0


if __name__ == "__main__":
    raise SystemExit(main())
