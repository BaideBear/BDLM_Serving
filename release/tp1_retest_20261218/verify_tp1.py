#!/usr/bin/env python3
"""Verify completeness and historical-protocol agreement of LLaDA TP1 retests."""

from __future__ import annotations

import ast
import csv
import json
from pathlib import Path
import statistics
import sys

MODELS = ("llada20", "llada21")
DATASETS = ("sharegpt", "wildchat", "longbench")
DISPLAY = {"sharegpt": "ShareGPT", "wildchat": "WildChat", "longbench": "LongBench"}
BATCHES = (1, 2, 4, 8, 16, 32, 64, 128, 256)
RATES = tuple(range(1, 11))


def rows(path: Path) -> list[dict]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def inner_summary(root: Path) -> dict:
    matches = [
        path
        for path in root.rglob("summary.json")
        if path.parent.name.endswith("tuned_decoder_moe")
    ]
    if len(matches) != 1:
        raise RuntimeError(f"expected one summary under {root}, got {matches}")
    return json.loads(matches[0].read_text())


def main() -> int:
    if len(sys.argv) not in (6, 7):
        raise SystemExit(
            "verify_tp1.py SPEED.csv SLO.csv HIST_SPEED.csv HIST_SLO.csv AB_ROOT [REPORT.json]"
        )
    speed = rows(Path(sys.argv[1]))
    slo = rows(Path(sys.argv[2]))
    hist_speed = rows(Path(sys.argv[3]))
    hist_slo = rows(Path(sys.argv[4]))
    ab_root = Path(sys.argv[5])
    errors: list[str] = []
    expected_speed = {(m, d, b) for m in MODELS for d in DATASETS for b in BATCHES}
    speed_keys = {(r["model"], r["dataset"], int(r["batch"])) for r in speed}
    if len(speed) != 54 or speed_keys != expected_speed:
        errors.append("speed rows are not the complete 2x3x9 matrix")
    hist_speed_index = {
        (r["cohort"], r["dataset"].lower(), int(r["batch"])): r for r in hist_speed
    }
    for row in speed:
        key = (row["model"], row["dataset"], int(row["batch"]))
        old = hist_speed_index.get(key)
        if old is None:
            errors.append(f"speed {key}: missing historical row")
            continue
        if abs(float(row["time_headroom_pct"])) > 1e-9:
            errors.append(f"speed {key}: time_headroom_pct={row['time_headroom_pct']}")
        if row["soft_row_cap_enabled"].lower() != "false":
            errors.append(f"speed {key}: soft Q cap enabled")
        if row["requests"] != old["requests"] or row["warmup"] != old["warmup"]:
            errors.append(f"speed {key}: request/warmup changed")
        if row["manifest_sha256"] != old["manifest_sha256"]:
            errors.append(f"speed {key}: manifest hash changed")
        if row["sampled_vocab_rows"].lower() != "true":
            errors.append(f"speed {key}: sampled_vocab_rows={row['sampled_vocab_rows']}")
        try:
            tp = ast.literal_eval(row["tensor_parallel"])
            if int(tp.get("size", -1)) != 1:
                errors.append(f"speed {key}: not TP1: {row['tensor_parallel']}")
        except (ValueError, SyntaxError):
            errors.append(f"speed {key}: bad tensor_parallel={row['tensor_parallel']!r}")
        want_graph = 256 if int(row["batch"]) <= 8 else 0
        if int(row["graph_max_q"]) != want_graph:
            errors.append(f"speed {key}: graph_max_q={row['graph_max_q']} expected {want_graph}")

    expected_slo = {(m, d, r) for m in MODELS for d in DATASETS for r in RATES}
    slo_keys = {(r["model"], r["corpus"], int(r["nominal_rate"])) for r in slo}
    if len(slo) != 60 or slo_keys != expected_slo:
        errors.append("SLO rows are not the complete 2x3x10 matrix")
    hist_slo_index = {
        (r["model"], r["corpus"], int(r["nominal_rate"])): r for r in hist_slo
    }
    for row in slo:
        key = (row["model"], row["corpus"], int(row["nominal_rate"]))
        old = hist_slo_index.get(key)
        if old is None:
            errors.append(f"SLO {key}: missing historical row")
            continue
        if abs(float(row["time_headroom"]) - 1.0) > 1e-9:
            errors.append(f"SLO {key}: time_headroom={row['time_headroom']}")
        if row["concurrency_cap"] != "128" or row["policy"] != "slo-pd-burst":
            errors.append(f"SLO {key}: unexpected cap/policy")
        for field in ("trace_sha256", "seed", "formal_arrivals"):
            if row[field] != old[field]:
                errors.append(f"SLO {key}: {field} differs from historical {row[field]!r} != {old[field]!r}")
        if abs(float(row["actual_rate"]) - float(old["actual_rate"])) > 1e-9:
            errors.append(f"SLO {key}: actual arrival rate differs from historical")
        if row["soft_row_cap_enabled"].lower() != "false":
            errors.append(f"SLO {key}: soft Q cap enabled")
        expected_threshold = ("0.95", "1.0") if row["model"] == "llada20" else ("0.85", "0.5")
        if (float(row["mask_threshold"]), float(row["edit_threshold"])) != tuple(map(float, expected_threshold)):
            errors.append(f"SLO {key}: unexpected thresholds")
        if row["prewarm_same_engine"].lower() != "true":
            errors.append(f"SLO {key}: prewarm used a restarted engine")

    ab = {}
    for model in MODELS:
        off_root = ab_root / model / "off"
        on_root = ab_root / model / "on"
        if not off_root.exists() or not on_root.exists():
            errors.append(f"A/B {model}: missing off/on")
            continue
        off = inner_summary(off_root)
        on = inner_summary(on_root)
        for tag, value in (("off", off), ("on", on)):
            if abs(float(value["time_headroom"]) - 1.0) > 1e-9:
                errors.append(f"A/B {model} {tag}: headroom={value['time_headroom']}")
        if off["request_count"] != on["request_count"]:
            errors.append(f"A/B {model}: request counts differ")
        ab[model] = {
            "batch": 1,
            "request_count": off["request_count"],
            "off_wall_s": off["wall_ms"] / 1000.0,
            "on_wall_s": on["wall_ms"] / 1000.0,
            "wall_speedup": off["wall_ms"] / on["wall_ms"],
            "off_cuda_s": off["forward_cuda_ms"] / 1000.0,
            "on_cuda_s": on["forward_cuda_ms"] / 1000.0,
            "cuda_speedup": off["forward_cuda_ms"] / on["forward_cuda_ms"],
            "same_output_sha": off["output_sha256"] == on["output_sha256"],
            "same_counts": (
                off["committed"] == on["committed"]
                and off["decoder_F"] == on["decoder_F"]
                and off["actual_Q"] == on["actual_Q"]
                and off["M2T"] == on["M2T"]
            ),
        }
        if ab[model]["wall_speedup"] <= 1.0:
            errors.append(f"A/B {model}: graph did not improve wall time")

    comparable = [
        float(row["global_tps"]) / float(hist_speed_index[(row["model"], row["dataset"], int(row["batch"]))]["global_tps"])
        for row in speed
        if row["global_tps"] and hist_speed_index.get((row["model"], row["dataset"], int(row["batch"])))
    ]
    report = {
        "speed_rows": len(speed),
        "slo_rows": len(slo),
        "speed_global_ratio_geomean": statistics.geometric_mean(comparable) if comparable else None,
        "ab": ab,
        "errors": errors,
    }
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if len(sys.argv) == 7:
        Path(sys.argv[6]).write_text(text + "\n")
    print(text)
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
