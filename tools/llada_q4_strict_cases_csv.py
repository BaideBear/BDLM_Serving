#!/usr/bin/env python3
"""Emit the compact cases90.csv for a Q4 strict fixed90 staging result.

Column set is identical to the sealed Q8 control so the two tables merge
without reconciliation.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


COLUMNS = [
    "index", "dataset", "task_id", "seed", "offer", "mode", "N", "F", "Q",
    "decoder_F", "decoder_Q", "correct", "terminal", "output_ids", "TPF",
    "peak", "prompt_sha256", "ref_sha256", "ids_sha", "raw_sha256",
    "case_sha256", "producer_seal", "global_complete",
    "native_prompt_verified", "official_rescore_verified",
]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", type=Path)
    ap.add_argument("out", type=Path)
    a = ap.parse_args()
    stage = json.loads(a.stage.read_text())
    cases = stage["cases"]
    if stage["status"] != "complete90":
        raise SystemExit(f"refusing to emit: status={stage['status']}")
    if sorted(int(k) for k in cases) != list(range(90)):
        raise SystemExit("refusing to emit: case set is not 0..89")
    with a.out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS, lineterminator="\n")
        w.writeheader()
        for i in range(90):
            row = cases[str(i)]
            # Raw values only: curves are plotted from this file.
            w.writerow({k: row[k] for k in COLUMNS})
    print(f"{a.out} rows={len(cases)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
