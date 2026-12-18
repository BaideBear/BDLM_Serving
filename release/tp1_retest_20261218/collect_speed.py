#!/usr/bin/env python3
"""Collect completed LLaDA TP1 fixed-speed retests into one CSV."""

from __future__ import annotations

import csv
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

MODELS = ("llada20", "llada21")
DATASETS = ("sharegpt", "wildchat", "longbench")
BATCHES = (1, 2, 4, 8, 16, 32, 64, 128, 256)
FIELDS = (
    "model",
    "dataset",
    "batch",
    "method",
    "host",
    "gpu_uuid",
    "requests",
    "warmup",
    "wall_seconds",
    "delivered_tokens",
    "global_tps",
    "decode_cuda_seconds",
    "decode_cuda_tps",
    "tpf",
    "delivered_tpf",
    "token_efficiency_pct",
    "decode_forwards",
    "decode_q",
    "decode_m2t",
    "mean_q_per_forward",
    "time_headroom_pct",
    "soft_row_cap_enabled",
    "output_sha256",
    "queue_sha256",
    "manifest_sha256",
    "graph_max_q",
    "sampled_vocab_rows",
    "tensor_parallel",
    "summary_sha256",
    "source",
)


def inner_summary(run: Path) -> Path:
    found = [
        path
        for path in (run / "fifo").rglob("summary.json")
        if path.parent.name.endswith("tuned_decoder_moe")
    ]
    if len(found) != 1:
        raise RuntimeError(f"expected one tuned summary under {run}, got {found}")
    return found[0]


def host_for(root: Path) -> str:
    text = str(root.resolve())
    if text.startswith("/data0/gs/"):
        return "n33"
    if text.startswith("/data1/project_data/"):
        return "n164"
    return "local"


def normalize_uuid(value: str | None) -> str:
    if not value:
        return ""
    value = value.strip()
    return value if value.startswith("GPU-") else f"GPU-{value}"


def scan_root(root: Path) -> list[dict]:
    rows = []
    for marker in sorted((root / "speed").glob("*/*/bs*.exit")):
        model = marker.parent.parent.name
        dataset = marker.parent.name
        batch_text = marker.name[:-5]
        match = re.fullmatch(r"bs(\d+)", batch_text)
        if model not in MODELS or dataset not in DATASETS or match is None:
            continue
        if marker.read_text().strip() != "0":
            continue
        batch = int(match.group(1))
        run = marker.with_name(batch_text)
        summary_path = inner_summary(run)
        summary_raw = summary_path.read_bytes()
        summary = json.loads(summary_raw)
        environment = json.loads((summary_path.parent / "environment.json").read_text())
        wall = float(summary["wall_ms"]) / 1000.0
        delivered = int(summary["committed"])
        cuda = float(summary["forward_cuda_ms"]) / 1000.0
        rows.append(
            {
                "model": model,
                "dataset": dataset,
                "batch": batch,
                "method": "mixedq",
                "host": host_for(root),
                "gpu_uuid": normalize_uuid(environment.get("gpu_uuid")),
                "requests": summary["request_count"],
                "warmup": summary.get("warmup_requests"),
                "wall_seconds": wall,
                "delivered_tokens": delivered,
                "global_tps": delivered / wall,
                "decode_cuda_seconds": cuda,
                "decode_cuda_tps": delivered / cuda,
                "tpf": summary["tpf"],
                "delivered_tpf": delivered / summary["decoder_F"],
                "token_efficiency_pct": 100 * delivered / summary["actual_Q"],
                "decode_forwards": summary["decoder_F"],
                "decode_q": summary["actual_Q"],
                "decode_m2t": summary["M2T"],
                "mean_q_per_forward": summary["actual_Q"] / summary["decoder_F"],
                "time_headroom_pct": 100.0 * (float(summary["time_headroom"]) - 1.0),
                "soft_row_cap_enabled": summary["soft_row_cap_enabled"],
                "output_sha256": summary["output_sha256"],
                "queue_sha256": summary.get("queue_sha256"),
                "manifest_sha256": environment.get("corpus_sha256"),
                "graph_max_q": 256 if batch <= 8 else 0,
                "sampled_vocab_rows": environment.get("sampled_vocab_rows"),
                "tensor_parallel": environment.get("tensor_parallel"),
                "summary_sha256": sha256(summary_raw).hexdigest(),
                "source": str(summary_path),
            }
        )
    return rows


def main() -> int:
    if len(sys.argv) < 3:
        raise SystemExit("collect_speed.py OUTPUT.csv ROOT [ROOT ...]")
    output = Path(sys.argv[1])
    rows = []
    for root in map(Path, sys.argv[2:]):
        rows.extend(scan_root(root))
    rows.sort(key=lambda row: (MODELS.index(row["model"]), DATASETS.index(row["dataset"]), row["batch"]))
    keys = {(row["model"], row["dataset"], row["batch"]) for row in rows}
    if len(keys) != len(rows):
        raise SystemExit("duplicate speed results")
    expected = {(m, d, b) for m in MODELS for d in DATASETS for b in BATCHES}
    missing = expected - keys
    nonzero = [row for row in rows if abs(float(row["time_headroom_pct"])) > 1e-9]
    if nonzero:
        raise SystemExit(f"nonzero time headroom rows: {nonzero[:3]}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({"rows": len(rows), "expected": len(expected), "missing": len(missing), "output": str(output)}, indent=2))
    return 1 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
