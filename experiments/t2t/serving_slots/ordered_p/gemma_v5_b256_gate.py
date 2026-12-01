"""CPU gate for the Q=B S-recursion point.  No torch, model, CUDA or writes by default."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .gemma_v5_b256 import (
    Q, B, NUM, DEN, CLOSE, PROFILE, V5Error, need, audit_case, audit_panel,
    compare_native, compact,
)


def read_kind(path, kind):
    rows = []
    for line in Path(path).read_bytes().splitlines():
        line = line.strip()
        if not line.startswith(b'{"kind":'):
            continue
        row = json.loads(line)
        if row.get("kind") == kind:
            rows.append(row)
    return rows


def native_rows(path):
    """Accept either compact case rows or the old ``arms.S`` receipt rows."""
    text = Path(path).read_text()
    data = None
    if text.lstrip().startswith("["):
        data = json.loads(text)
    if data is not None:
        return data
    by_index = {}
    for row in read_kind(path, "case") or \
            [json.loads(line) for line in text.splitlines() if line.strip()]:
        if "arms" in row:
            s = row["arms"]["S"]
            item = dict(index=row["index"], dataset=row.get("dataset"),
                        task_id=row["task_id"], seed=row["seed"],
                        input_sha=s["input_sha"], ids_sha=s["ids_sha"],
                        F=s["F"], correct=s["correct"])
        else:
            item = row
        # Qualification and formal sections can repeat an index; the formal
        # frozen90 section is emitted last, so it wins.
        by_index[item["index"]] = item
    return [by_index[i] for i in sorted(by_index)]


def gate(log, *, native=None, qualify=False):
    rows = read_kind(log, "case")
    want = list(range(90)) if not qualify else sorted(r["index"] for r in rows)
    need(len(want) == (90 if not qualify else len(rows)), "wrong panel size")
    need(sorted(r["index"] for r in rows) == want, "missing or duplicate cases")
    for r in rows:
        need(r["q"] == Q and tuple(r["p"]) == (NUM, DEN) and r["close"] is CLOSE,
             f"case {r['index']} is not the frozen Q=B S point")
        need(r["steps"], f"case {r['index']} has no tape")
    checks = [audit_case(r) for r in rows]
    need(all(c["padding_Q"] == 0 for c in checks), "padding appeared")
    out = dict(panel=("qualify" if qualify else "frozen90"),
               cases=len(rows), q=Q, b=B, p=[NUM, DEN], close=CLOSE,
               profile=PROFILE, all_steps_full_head=True, padding_Q=0)
    if not qualify:
        panel = audit_panel(rows)
        out["cohorts"] = panel["cohorts"]
        out["compact"] = compact(rows, panel)
    if native is not None:
        out["native_compare"] = compare_native(rows, native_rows(native))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("log", type=Path)
    ap.add_argument("--native", type=Path, help="old native case rows (jsonl or json array)")
    ap.add_argument("--qualify", action="store_true", help="audit the fixed qualification panel")
    ap.add_argument("--out", type=Path, help="write compact JSON here; stdout by default")
    a = ap.parse_args(argv)
    try:
        doc = gate(a.log, native=a.native, qualify=a.qualify)
    except V5Error as exc:
        print(json.dumps(dict(status="fail", error=str(exc))), file=sys.stderr)
        return 2
    raw = json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False)
    if a.out:
        a.out.write_text(raw + "\n")
        print(json.dumps(dict(status="pass", cases=doc["cases"], out=str(a.out))))
    else:
        print(raw)
    return 0


if __name__ == "__main__":
    sys.exit(main())
