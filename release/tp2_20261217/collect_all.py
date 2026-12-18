#!/usr/bin/env python3
"""Collect the complete TP2 speed matrix and audit the zero-headroom invariant.

    collect_all.py RESULTS_ROOT LEGACY_SHAREGPT_CSV OUT.csv [--strict]

RESULTS_ROOT is the remote sweeps-v1 directory.  The legacy ShareGPT native
baseline is the unchanged upstream-SGLang TP2 measurement from the previous
release; only missing native rows are taken from it.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import re
import sys

LEGACY_DIR = Path(__file__).resolve().parent.parent / "tp2_20261216"
sys.path.insert(0, str(LEGACY_DIR))
import collect as legacy  # noqa: E402

BATCHES = (1, 2, 4, 8, 16, 32, 64, 128, 256)
MODELS = ("sdar30b", "llada21")
ARMS = ("mixedq", "native")
DATASETS = ("sharegpt", "longbench", "wildchat")
FIELDS = (
    *legacy.FIELDS,
    "dataset",
    "provenance",
    "delivered_tpf",
    "token_efficiency_pct",
    "global_speedup_vs_native",
    "decode_cuda_speedup_vs_native",
)
RESULT_RE = re.compile(
    r"(sdar30b|llada21)-(mixedq|native)-bs(\d+)\.exit$"
)


def dataset_for(path: Path, root: Path) -> str:
    relative = path.relative_to(root)
    for part in relative.parts:
        lowered = part.lower()
        for dataset in DATASETS:
            if lowered == dataset or lowered.startswith(dataset + "-"):
                return dataset
    raise ValueError(f"cannot infer dataset from {relative}")


def scan(root: Path) -> list[dict]:
    rows = []
    for exit_file in sorted(root.rglob("*-*-bs*.exit")):
        match = RESULT_RE.fullmatch(exit_file.name)
        if match is None or exit_file.read_text().strip() != "0":
            continue
        model, arm, batch = match.group(1), match.group(2), int(match.group(3))
        run = exit_file.with_name(exit_file.name[:-5])
        row = legacy.READERS[model, arm](run)
        row.update(
            model=model,
            arm=arm,
            batch=batch,
            dataset=dataset_for(exit_file, root),
            host=row.get("host") or "n164",
            provenance="current_zero_headroom",
        )
        rows.append(row)
    return rows


def legacy_sharegpt_native(path: Path) -> list[dict]:
    rows = []
    with path.open(newline="") as handle:
        for raw in csv.DictReader(handle):
            if raw["model"] not in ("sdar30b", "llada21") or raw["arm"] != "native":
                continue
            row = {
                field: raw.get(field)
                for field in legacy.FIELDS
            }
            row["batch"] = int(raw["batch"])
            row["requests"] = int(raw["requests"])
            row["warmup_requested"] = int(raw["warmup_requested"])
            row["dataset"] = "sharegpt"
            row["provenance"] = "legacy_tp2_20261216_native"
            rows.append(row)
    return rows


def enrich_speedups(rows: list[dict]) -> None:
    indexed = {
        (row["dataset"], row["model"], row["arm"], int(row["batch"])): row
        for row in rows
    }
    for row in rows:
        delivered = int(row["delivered_tokens"])
        row["delivered_tpf"] = delivered / int(row["decode_forwards"])
        row["token_efficiency_pct"] = 100 * delivered / int(row["decode_q"])
        key = (row["dataset"], row["model"], "native", int(row["batch"]))
        native = indexed.get(key)
        mixed = row if row["arm"] == "mixedq" else None
        if mixed is None and row["arm"] == "native":
            mixed = indexed.get(
                (row["dataset"], row["model"], "mixedq", int(row["batch"]))
            )
        if mixed is None or native is None:
            row["global_speedup_vs_native"] = None
            row["decode_cuda_speedup_vs_native"] = None
            continue
        mixed_global = float(mixed["global_tps"])
        native_global = float(native["global_tps"])
        mixed_decode = float(mixed["decode_cuda_tps"])
        native_decode = float(native["decode_cuda_tps"])
        row["global_speedup_vs_native"] = mixed_global / native_global
        row["decode_cuda_speedup_vs_native"] = mixed_decode / native_decode


def audit(rows: list[dict], *, strict: bool) -> list[str]:
    errors = []
    keys = set()
    for row in rows:
        key = (
            row["dataset"],
            row["model"],
            row["arm"],
            int(row["batch"]),
        )
        if key in keys:
            errors.append(f"duplicate result {key}")
        keys.add(key)
        if row["arm"] == "mixedq":
            margin = row.get("time_headroom_pct")
            if margin is None or abs(float(margin)) > 1e-9:
                errors.append(f"{key}: nonzero or missing time_headroom_pct={margin!r}")
            if row.get("ranks_agree") not in (True, "True", "true"):
                errors.append(f"{key}: ranks_agree={row.get('ranks_agree')!r}")
    expected = {
        (dataset, model, arm, batch)
        for dataset in DATASETS
        for model in MODELS
        for arm in ARMS
        for batch in BATCHES
    }
    missing = sorted(expected - keys)
    if strict and missing:
        errors.append(f"missing {len(missing)} configurations: {missing[:12]}")
    return errors


def main() -> int:
    if len(sys.argv) < 4:
        raise SystemExit(
            "collect_all.py RESULTS_ROOT LEGACY_SHAREGPT_CSV OUT.csv [--strict]"
        )
    root, legacy_csv, output = map(Path, sys.argv[1:4])
    strict = "--strict" in sys.argv[4:]
    rows = scan(root)
    current_keys = {
        (row["dataset"], row["model"], row["arm"], int(row["batch"]))
        for row in rows
    }
    for row in legacy_sharegpt_native(legacy_csv):
        key = (row["dataset"], row["model"], row["arm"], int(row["batch"]))
        if key not in current_keys:
            rows.append(row)
    enrich_speedups(rows)
    errors = audit(rows, strict=strict)
    dataset_order = {name: index for index, name in enumerate(DATASETS)}
    model_order = {name: index for index, name in enumerate(MODELS)}
    arm_order = {name: index for index, name in enumerate(ARMS)}
    rows.sort(
        key=lambda row: (
            dataset_order.get(row["dataset"], 99),
            model_order.get(row["model"], 99),
            arm_order.get(row["arm"], 99),
            int(row["batch"]),
        )
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=FIELDS, extrasaction="ignore", lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)
    report = {
        "rows": len(rows),
        "expected": 3 * 2 * 2 * 9,
        "strict": strict,
        "errors": errors,
        "output": str(output),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
