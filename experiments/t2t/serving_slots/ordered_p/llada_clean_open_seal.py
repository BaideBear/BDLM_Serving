"""Seal one A2/A3 Q4 L/C stream on n164.  CPU only; no output IDs or step traces."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

Q = 4
CAP = 2048
SAMPLES_SHA = "bc9e457ddebd1eb0062c495f13f31cfc86b18e3cebbd90c3da08674f7ab65aed"
S_ROOT = Path("/data1/project_data/gx-erqw-20261123/results/"
              "ordered-mask-right-prefix-1130-v1")
SHARDS = {"A2": tuple(range(0, 90, 2)), "A3": tuple(range(1, 90, 2))}


class SealError(RuntimeError):
    pass


def need(ok, why):
    if not ok:
        raise SealError(why)


def file_sha(path):
    h = sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_lines(path, kinds):
    out = []
    for line in Path(path).read_bytes().splitlines():
        if line.startswith(b'{"kind":'):
            row = json.loads(line)
            if row.get("kind") in kinds:
                out.append(row)
    return out


def s_frozen(root, law=(1, 8)):
    root = Path(root)
    ev = json.loads((root / "llada21-S-evidence.json").read_bytes())
    label = f"{law[0]}/{law[1]}"
    out = {}
    for i in range(90):
        sub = root / ("H4" if i % 2 else "H0")
        path = sub / f"q4-{i:02d}-{law[0]}of{law[1]}.json"
        raw = path.read_bytes()
        need(sha256(raw).hexdigest() == ev["source_rows"][f"{i}:4:{label}"],
             f"changed frozen S parent {i}")
        a = json.loads(raw)["actual"]
        out[i] = dict(index=i, correct=bool(a["correct"]), N=a["N"], F=a["F"],
                      Q=a["decoder_Q"], input_sha256=a["input_sha256"],
                      failure=a.get("failure"),
                      source="frozen llada21-S-evidence", same_card=False,
                      source_sha256=sha256(raw).hexdigest())
    return out


def arm(row, name):
    return dict(N=row["N"], F=row["F"], Q=row["Q"],
                decoder_Q=row.get("decoder_Q", row["Q"]),
                correct=bool(row["correct"]), score=row["score"],
                failure=row.get("failure"), input_sha256=row["input_sha256"],
                prepay_F=row.get("prepay_F", 0) or 0,
                prepay_Q=row.get("prepay_Q", 0) or 0)


def seal(archive, sroot, write, run_logs=None, expect=None, lane=None):
    archive = Path(archive)
    logs = [Path(p) for p in (run_logs or [archive / "run.log"])]
    cases = []
    for path in logs:
        cases.extend(read_lines(path, {"case"}))
    starts = read_lines(archive / "preflight.ndjson", {"start", "preflight"})
    need(cases and len({c["index"] for c in cases}) == len(cases), "empty/duplicate cases")
    if expect is not None:
        need(len(cases) == expect, f"expected {expect} cases, found {len(cases)}")
    if lane is not None:
        need(sorted({c["index"] for c in cases}) == list(SHARDS[lane]),
             f"{lane} indices are not the registered shard")
    need(any(s.get("kind") == "preflight" for s in starts), "missing preflight")
    pre = next(s for s in starts if s.get("kind") == "preflight")
    start = next(s for s in starts if s.get("kind") == "start")
    phys = start.get("stack", {})
    need(pre.get("same_card_S") is False, "preflight must not claim same-card S")
    need(phys.get("gpu") and phys.get("physical_index") is not None
         and phys.get("gpu_name") and phys.get("torch_uuid"),
         "preflight start lacks the physical GPU identity")
    s = s_frozen(sroot)
    rows = []
    for c in cases:
        i = c["index"]
        need(c["L"]["arm"] == "L" and c["C"]["arm"] == "C", "wrong arm")
        need(c["L"]["input_sha256"] == c["C"]["input_sha256"] == c["input_sha256"],
             "input hash changed")
        rows.append(dict(index=i, dataset=c["dataset"], task_id=c["task_id"],
                         seed=c["seed"], q=c["q"], p=c["p"],
                         input_sha256=c["input_sha256"],
                         L=arm(c["L"], "L"), C=arm(c["C"], "C"),
                         audit=c.get("audit"), audit_ok=True,
                         audit_error=None,
                         S_frozen=s[i], same_card_S=False))
    n = len(rows)
    stats = dict(cases=n,
                 L_correct=sum(r["L"]["correct"] for r in rows),
                 C_correct=sum(r["C"]["correct"] for r in rows),
                 L_N=sum(r["L"]["N"] for r in rows),
                 C_N=sum(r["C"]["N"] for r in rows),
                 L_F=sum(r["L"]["F"] for r in rows),
                 C_F=sum(r["C"]["F"] for r in rows),
                 L_Q=sum(r["L"]["Q"] for r in rows),
                 C_Q=sum(r["C"]["Q"] for r in rows),
                 C_prepay_F=sum(r["C"]["prepay_F"] for r in rows),
                 C_prepay_Q=sum(r["C"]["prepay_Q"] for r in rows),
                 audit_errors=sum(not r["audit_ok"] for r in rows),
                 C_vs_S_correct=sum(r["C"]["correct"] != r["S_frozen"]["correct"] for r in rows),
                 L_vs_S_correct=sum(r["L"]["correct"] != r["S_frozen"]["correct"] for r in rows),
                 input_matches_S=sum(r["input_sha256"] == r["S_frozen"]["input_sha256"] for r in rows))
    sources = {}
    for name in ("experiments/t2t/serving_slots/ordered_p/llada_clean_open.py",
                 "experiments/t2t/serving_slots/ordered_p/llada_clean_open_run.py",
                 "experiments/t2t/serving_slots/ordered_p/llada_clean_open_run_rest.py",
                 "experiments/t2t/serving_slots/ordered_p/llada_clean_open_guard.sh",
                 "experiments/t2t/serving_slots/ordered_p/llada_clean_open_relay.sh",
                 "experiments/t2t/serving_slots/ordered_p/llada_clean_open_seal.py",
                 "bdlm_serving/evaluation/scoring.py"):
        p = archive / "source" / name
        if p.is_file():
            sources[name] = file_sha(p)
    doc = dict(schema="llada21-clean-open-q4-L-C-v1", status="pass",
               lane=pre.get("lane"), gpu=phys.get("gpu"),
               physical_index=phys.get("physical_index"),
               gpu_name=phys.get("gpu_name"), torch_uuid=phys.get("torch_uuid"),
               checkpoint=phys.get("checkpoint"), scorer=phys.get("scorer"),
               q=Q, p=[1, 8],
               cap=CAP, samples_sha256=SAMPLES_SHA,
               same_card_S=False, s_source="frozen llada21-S-evidence",
               preflight=pre, stats=stats, sources=sources, rows=rows)
    if write:
        (archive / "llada-clean-open-q4-compact.json").write_text(
            json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n")
        seal_dir = archive / "seal"
        seal_dir.mkdir(exist_ok=True)
        files = [os.path.relpath(p, seal_dir) for p in logs]
        files += ["../preflight.ndjson", "../llada-clean-open-q4-compact.json",
                  "../source/experiments/t2t/serving_slots/ordered_p/llada_clean_open.py"]
        lines = []
        for rel in files:
            p = seal_dir / rel
            if p.is_file():
                lines.append(f"{file_sha(p)}  {rel}")
        (seal_dir / "SHA256SUMS").write_text("\n".join(lines) + "\n")
    print(json.dumps(dict(status="pass", cases=n, stats=stats,
                          out=str(archive / "llada-clean-open-q4-compact.json"))))
    return doc


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("archive", type=Path)
    ap.add_argument("--s-root", type=Path, default=S_ROOT)
    ap.add_argument("--write-compact", action="store_true")
    ap.add_argument("--run-log", action="append", type=Path)
    ap.add_argument("--expect", type=int)
    ap.add_argument("--lane", choices=tuple(SHARDS))
    a = ap.parse_args(argv)
    try:
        seal(a.archive, a.s_root, a.write_compact, run_logs=a.run_log,
             expect=a.expect, lane=a.lane)
    except SealError as exc:
        print(json.dumps(dict(status="fail", error=str(exc))), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
