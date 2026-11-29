"""Combine the two A2/A3 lane compacts into the final 90-case Q4 validation."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

SHARDS = {"A2": tuple(range(0, 90, 2)), "A3": tuple(range(1, 90, 2))}
Q = 4


class FinalError(RuntimeError):
    pass


def need(ok, why):
    if not ok:
        raise FinalError(why)


def file_sha(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def cohort(rows):
    n = len(rows)
    return dict(cases=n, L_correct=sum(r["L"]["correct"] for r in rows),
                C_correct=sum(r["C"]["correct"] for r in rows),
                L_N=sum(r["L"]["N"] for r in rows), C_N=sum(r["C"]["N"] for r in rows),
                L_F=sum(r["L"]["F"] for r in rows), C_F=sum(r["C"]["F"] for r in rows),
                L_Q=sum(r["L"]["Q"] for r in rows), C_Q=sum(r["C"]["Q"] for r in rows),
                C_prepay_F=sum(r["C"]["prepay_F"] for r in rows),
                C_prepay_Q=sum(r["C"]["prepay_Q"] for r in rows),
                audit_errors=sum(not r["audit_ok"] for r in rows))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--a2", type=Path, required=True)
    ap.add_argument("--a3", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    try:
        docs = {}
        for lane, path in (("A2", a.a2), ("A3", a.a3)):
            d = json.loads(path.read_bytes())
            need(d.get("schema") == "llada21-clean-open-q4-L-C-v1", f"{lane} schema")
            need(d.get("status") == "pass" and d.get("lane") == lane, f"{lane} status")
            need(d.get("q") == Q and d.get("p") == [1, 8], f"{lane} q/p")
            need(d.get("same_card_S") is False, f"{lane} same-card S claim")
            need(d.get("physical_index") in (2, 3) and d.get("gpu_name")
                 and d.get("torch_uuid"), f"{lane} missing physical GPU")
            rows = d["rows"]
            need(len(rows) == 45, f"{lane} is not 45 cases")
            need(sorted(r["index"] for r in rows) == list(SHARDS[lane]),
                 f"{lane} is not the registered shard")
            docs[lane] = d
        rows = docs["A2"]["rows"] + docs["A3"]["rows"]
        need(len(rows) == 90 and sorted(r["index"] for r in rows) == list(range(90)),
             "final panel is not the 90")
        need(docs["A2"]["physical_index"] != docs["A3"]["physical_index"],
             "both lanes used one physical GPU")
        doc = dict(schema="llada21-clean-open-q4-final-v1", status="pass",
                   cases=90, q=Q, p=[1, 8],
                   lanes={lane: dict(gpu=d["gpu"], physical_index=d["physical_index"],
                                     gpu_name=d["gpu_name"], torch_uuid=d["torch_uuid"],
                                     cases=len(d["rows"]),
                                     compact_sha256=file_sha(p))
                          for lane, d, p in (("A2", docs["A2"], a.a2),
                                             ("A3", docs["A3"], a.a3))},
                   same_card_S=False, s_source="frozen llada21-S-evidence",
                   stats=dict(all90=cohort(rows),
                              gsm8k=cohort([r for r in rows if r["dataset"] == "gsm8k"]),
                              math500=cohort([r for r in rows if r["dataset"] == "math500"]),
                              humaneval=cohort([r for r in rows if r["dataset"] == "humaneval"])),
                   rows=rows)
        a.out.write_text(json.dumps(doc, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False) + "\n")
        print(json.dumps(dict(status="pass", cases=90, out=str(a.out),
                              sha256=file_sha(a.out),
                              stats=doc["stats"]["all90"])))
        return 0
    except FinalError as exc:
        print(json.dumps(dict(status="fail", error=str(exc))), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
