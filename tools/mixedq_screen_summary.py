"""Condense immutable on-cluster GPU receipts without copying raw runs locally."""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path


def summarize(paths):
    for path in sorted(paths):
        raw = path.read_bytes()
        rec = json.loads(raw)
        ident = dict(run=path.parent.name, sha256=hashlib.sha256(raw).hexdigest(),
                     backend=rec["backend"], status=rec["status"])
        if rec["status"] != "ok":
            yield dict(ident, case="failed", error=rec.get("error", ""))
        for label, row in rec.get("rows", {}).items():
            yield dict(ident, scope="operator", case=label, n=len(row["q"]), S=row["S"],
                       prefix=rec["prefix"], P=row["P"], median_us=row["median_us"],
                       p95_us=row["p95_us"], max_abs=row["max_abs"], cosine=row["cosine"])
        for pair in rec.get("cases", []):
            for label in ("uniform", "mixed"):
                row = pair[label]
                yield dict(ident, scope="SRT-layer", case=label, **{k: row[k] for k in
                    ("n", "S", "prefix", "P", "median_us", "p95_us", "max_abs", "cosine",
                     "cold_bind_ms")})
        dual = rec.get("dual_correctness")
        if dual:
            yield dict(ident, scope="SRT-layer", case="dual-correctness-only",
                       **{k: dual[k] for k in ("n","S","prefix","P","max_abs","cosine")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipts", nargs="+", type=Path)
    args = parser.parse_args()
    columns = ("run sha256 backend status scope case n S prefix P median_us p95_us "
               "max_abs cosine cold_bind_ms error").split()
    writer = csv.DictWriter(sys.stdout, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    writer.writerows(summarize(args.receipts))
