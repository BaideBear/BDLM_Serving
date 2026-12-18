#!/usr/bin/env python3
"""Collect the TP2 ShareGPT sweep results into one CSV.

    collect.py RESULTS_ROOT OUT.csv

Each result directory is named  <model>-<arm>-bs<batch>  (model: sdar8b/sdar30b/llada20/llada21,
arm: mixedq/native) and holds the run's exit file  <dir>.exit  (0 = complete).
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
import re
import sys

FIELDS = ("model", "arm", "batch", "requests", "warmup_requested", "wall_seconds", "delivered_tokens",
          "global_tps", "decode_cuda_seconds", "decode_cuda_tps", "tpf", "decode_forwards", "decode_q",
          "decode_m2t", "mean_q_per_forward", "time_headroom_pct", "ranks_agree", "host",
          "device_uuids", "source")


def _receipt(root: Path) -> dict:
    return json.loads((root / "sdar-gsm" / "receipt.json").read_text())


def _native_stage(ledger: Path, phase: str = "measurement") -> dict:
    """Decode CUDA time recorded by the rank-0 scheduler observer (SDAR native)."""
    forwards = rows = 0
    cuda_ms = 0.0
    with ledger.open() as handle:
        for line in handle:
            record = json.loads(line)
            if record.get("phase") != phase:
                continue
            for call in record.get("model", []):
                if call["decoder_q"] > 0:
                    forwards += 1
                    rows += call["decoder_q"]
                    cuda_ms += call["stream_span_ms"]
    return {"decode_forwards": forwards, "decode_q": rows, "decode_cuda_seconds": cuda_ms / 1000.0}


def sdar_mixedq(root: Path) -> dict:
    r = _receipt(root)
    m = r["summary"]["measurement"]
    wall = m["wall_seconds"]
    delivered = m["delivered_non_special"]
    cuda = m["forward_cuda_ms"] / 1000.0
    return dict(requests=m["completed_requests"],
                warmup_requested=r["summary"]["warmup"]["completed_requests"],
                wall_seconds=wall, delivered_tokens=delivered,
                global_tps=delivered / wall, decode_cuda_seconds=cuda, decode_cuda_tps=delivered / cuda,
                tpf=m["tpf"], decode_forwards=m["decoder_forwards"], decode_q=m["decoder_q"],
                decode_m2t=m["decoder_m2t"], mean_q_per_forward=m["decoder_q"] / m["decoder_forwards"],
                time_headroom_pct=r.get("headroom_percent"),
                ranks_agree=r.get("tensor_parallel", {}).get("ranks_agree"),
                device_uuids=",".join(u[4:12] for u in r["tensor_parallel"]["devices"]),
                source=str(Path(r["outputs_path"]).parent if "outputs_path" in r else root / "sdar-gsm"))


def sdar_native(root: Path) -> dict:
    r = _receipt(root)
    m = r["summary"]["measurement"]
    wall = m["wall_seconds"]
    delivered = m["delivered_non_special"]
    timing = _native_stage(root / "sdar-gsm" / "native-stage-ledger.jsonl")
    cuda = timing["decode_cuda_seconds"]
    return dict(requests=m["completed_requests"],
                warmup_requested=r["summary"]["warmup"]["completed_requests"],
                wall_seconds=wall, delivered_tokens=delivered,
                global_tps=delivered / wall, decode_cuda_seconds=cuda,
                decode_cuda_tps=delivered / cuda if cuda else None,
                tpf=m["decoder_m2t"] / timing["decode_forwards"] if timing["decode_forwards"] else None,
                decode_forwards=timing["decode_forwards"], decode_q=timing["decode_q"],
                decode_m2t=m["decoder_m2t"],
                mean_q_per_forward=timing["decode_q"] / timing["decode_forwards"] if timing["decode_forwards"] else None,
                time_headroom_pct=None,
                ranks_agree=True, device_uuids=",".join(u[4:12] for u in r.get("gpu_uuids", [])),
                source=str(root / "sdar-gsm"))


def _llada_summary(root: Path) -> Path:
    found = sorted((root / "fifo").glob("*/summary.json"))
    tuned = [path for path in found if path.parent.name.endswith("tuned_decoder_moe")]
    if len(tuned) == 1:
        return tuned[0]
    if len(found) == 1:
        return found[0]
    single = root / "fifo" / "summary.json"
    if single.exists():
        return single
    raise RuntimeError(f"expected one LLaDA summary under {root}/fifo")


def llada_mixedq(root: Path) -> dict:
    found = [_llada_summary(root)]
    s = json.loads(found[0].read_text())
    wall = s["wall_ms"] / 1000.0
    delivered = s["committed"]
    cuda = s["forward_cuda_ms"] / 1000.0
    tp = root / "fifo" / "tensor-parallel.json"
    if not tp.exists():
        tp = root / "tensor-parallel.json"
    agreement = json.loads(tp.read_text()) if tp.exists() else {}
    return dict(requests=s["request_count"], warmup_requested=s.get("warmup_requests"),
                wall_seconds=wall, delivered_tokens=delivered,
                global_tps=delivered / wall, decode_cuda_seconds=cuda, decode_cuda_tps=delivered / cuda,
                tpf=s["tpf"], decode_forwards=s["decoder_F"], decode_q=s["actual_Q"], decode_m2t=s["M2T"],
                mean_q_per_forward=s["actual_Q"] / s["decoder_F"],
                time_headroom_pct=(float(s["time_headroom"]) - 1.0) * 100.0,
                ranks_agree=agreement.get("ranks_agree"),
                device_uuids=",".join(u[4:12] for u in agreement.get("devices", [])),
                source=str(found[0]))


def llada_native(root: Path) -> dict:
    s = json.loads((root / "native-gsm" / "summary.json").read_text())
    m = s["measurement"]
    wall = m["wall_seconds"]
    delivered = m["delivered_non_special"]
    timing = s.get("decode_timing", {})
    cuda = timing.get("measurement", {}).get("decode_cuda_seconds") or 0.0
    receipt = json.loads((root / "native-gsm" / "receipt.json").read_text())
    return dict(requests=m["request_count"], warmup_requested=s.get("warmup_count"),
                wall_seconds=wall, delivered_tokens=delivered,
                global_tps=delivered / wall, decode_cuda_seconds=cuda,
                decode_cuda_tps=delivered / cuda if cuda else None, tpf=None,
                decode_forwards=timing.get("measurement", {}).get("decode_forwards"),
                decode_q=timing.get("measurement", {}).get("decode_q"), decode_m2t=None,
                mean_q_per_forward=None, time_headroom_pct=None, ranks_agree=True,
                device_uuids=",".join(u[4:12] for u in receipt.get("gpu_uuids", [])),
                source=str(root / "native-gsm"))


READERS = {("sdar8b", "mixedq"): sdar_mixedq, ("sdar8b", "native"): sdar_native,
           ("sdar30b", "mixedq"): sdar_mixedq, ("sdar30b", "native"): sdar_native,
           ("llada20", "mixedq"): llada_mixedq, ("llada20", "native"): llada_native,
           ("llada21", "mixedq"): llada_mixedq, ("llada21", "native"): llada_native}


def main():
    root = Path(sys.argv[1])
    rows = []
    for exit_file in sorted(root.glob("*-*-bs*.exit")):
        if exit_file.read_text().strip() != "0":
            continue
        name = exit_file.name[:-5]
        match = re.fullmatch(r"(sdar8b|sdar30b|llada20|llada21)-(mixedq|native)-bs(\d+)", name)
        if match is None:
            continue
        model, arm, batch = match.group(1), match.group(2), int(match.group(3))
        run = root / name
        row = {"model": model, "arm": arm, "batch": batch, "host": "n164",
               "warmup_requested": "", "source": ""}
        row.update(READERS[model, arm](run))
        rows.append(row)
    rows.sort(key=lambda r: (r["model"], r["arm"], r["batch"]))
    with open(sys.argv[2], "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} rows -> {sys.argv[2]}")


if __name__ == "__main__":
    main()
