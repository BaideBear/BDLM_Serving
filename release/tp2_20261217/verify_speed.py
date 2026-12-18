#!/usr/bin/env python3
"""Audit the complete TP2 speed CSV and compare repeatable SDAR trajectories."""

from __future__ import annotations

import csv
import hashlib
import json
from math import isclose
from pathlib import Path
import sys

BATCHES = (1, 2, 4, 8, 16, 32, 64, 128, 256)
DATASETS = ("sharegpt", "longbench", "wildchat")
MODELS = ("sdar30b", "llada21")
ARMS = ("mixedq", "native")
REQUIRED_DEVICES = ("ceadb3cd", "d3bdc2bc")


def normalized_outputs(path: Path) -> tuple[str, int]:
    """Hash output tokens and accounting while excluding wall-time timestamps."""
    digest = hashlib.sha256()
    count = 0
    with path.open() as handle:
        for line in handle:
            row = json.loads(line)
            for key in ("admitted_ns", "finished_ns"):
                row.pop(key, None)
            encoded = json.dumps(
                row, ensure_ascii=False, sort_keys=True, separators=(",", ":")
            ).encode()
            digest.update(len(encoded).to_bytes(8, "big"))
            digest.update(encoded)
            count += 1
    return digest.hexdigest(), count


def compare_sdar_outputs(old_root: Path, new_root: Path) -> list[str]:
    checked = []
    for batch in BATCHES:
        old = (
            old_root
            / f"sdar30b-mixedq-bs{batch}"
            / "sdar-gsm"
            / "outputs.jsonl"
        )
        new = (
            new_root
            / "sharegpt"
            / "sdar30b-mixedq"
            / f"sdar30b-mixedq-bs{batch}"
            / "sdar-gsm"
            / "outputs.jsonl"
        )
        if not old.is_file() or not new.is_file():
            raise RuntimeError(f"SDAR output evidence missing for BS{batch}: {old} / {new}")
        old_hash, old_count = normalized_outputs(old)
        new_hash, new_count = normalized_outputs(new)
        if (old_hash, old_count) == (new_hash, new_count):
            checked.append(f"BS{batch} exact ({new_count} outputs)")
        else:
            raise RuntimeError(
                f"SDAR trajectory changed at BS{batch}: "
                f"old={old_hash}/{old_count} new={new_hash}/{new_count}"
            )
    return checked


def main() -> int:
    if len(sys.argv) not in (4, 5):
        raise SystemExit(
            "verify_speed.py RESULTS.csv OLD_SPEED_DIR NEW_SWEEP_ROOT [AB.csv]"
        )
    rows_path = Path(sys.argv[1])
    old_root = Path(sys.argv[2])
    new_root = Path(sys.argv[3])
    with rows_path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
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
            errors.append(f"duplicate {key}")
        keys.add(key)
        if row["arm"] == "mixedq":
            margin = row.get("time_headroom_pct", "")
            if margin == "" or abs(float(margin)) > 1e-9:
                errors.append(f"{key}: time_headroom_pct={margin!r}")
        uuids = row.get("device_uuids", "")
        if not all(value in uuids for value in REQUIRED_DEVICES):
            errors.append(f"{key}: unexpected device UUIDs {uuids!r}")
        if str(row.get("ranks_agree", "")).lower() != "true":
            errors.append(f"{key}: ranks_agree={row.get('ranks_agree')!r}")
        requests = 256 if key[-1] <= 8 else 1024
        if int(row["requests"]) != requests:
            errors.append(f"{key}: expected {requests} measured requests, got {row['requests']}")
        delivered = int(row["delivered_tokens"])
        for metric, denominator, multiplier in (
            ("global_tps", "wall_seconds", 1),
            ("decode_cuda_tps", "decode_cuda_seconds", 1),
            ("delivered_tpf", "decode_forwards", 1),
            ("token_efficiency_pct", "decode_q", 100),
        ):
            divisor = float(row[denominator])
            if divisor <= 0 or not isclose(float(row[metric]), multiplier * delivered / divisor):
                errors.append(f"{key}: inconsistent {metric}")
    expected = {
        (dataset, model, arm, batch)
        for dataset in DATASETS
        for model in MODELS
        for arm in ARMS
        for batch in BATCHES
    }
    missing = sorted(expected - keys)
    if missing:
        errors.append(f"missing {len(missing)} rows, first: {missing[:8]}")
    if keys - expected:
        errors.append(f"unexpected configurations: {sorted(keys - expected)}")
    try:
        matched = compare_sdar_outputs(old_root, new_root)
    except RuntimeError as error:
        errors.append(str(error))
        matched = []
    ab_rows = 0
    if len(sys.argv) == 5:
        with Path(sys.argv[4]).open(newline="") as handle:
            ab = list(csv.DictReader(handle))
        ab_rows = len(ab)
        for row in ab:
            for key in ("time_headroom_base", "time_headroom_optimized"):
                if abs(float(row[key]) - 1.0) > 1e-9:
                    errors.append(
                        f"A/B {row['model']} BS{row['batch']} {key}={row[key]!r}"
                    )
    report = {
        "rows": len(rows),
        "expected": len(expected),
        "ab_rows": ab_rows,
        "sdar_sharegpt_exact_outputs": matched,
        "errors": errors,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
