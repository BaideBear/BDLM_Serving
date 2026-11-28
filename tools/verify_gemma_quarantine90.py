"""Verify sealed quarantine runs in place. Emit compact metrics, never model outputs."""
import argparse
import json
import math
from hashlib import sha256
from pathlib import Path
from statistics import mean

SCREEN = {7, 13, 25, 33, 55, 71}
ARMS = ("parent", "quarantine", "ibs")


def check(condition, why):
    if not condition:
        raise ValueError(why)


def checked_bytes(path, digest):
    data = Path(path).read_bytes()
    check(sha256(data).hexdigest() == digest, f"hash changed: {path}")
    return data


def verify(directory):
    report = json.loads((directory / "summary90.json").read_bytes())
    q = report["offer"]
    check(report["confirm_arms_validated"] == 168 and report["screened_arms_validated"] == 12,
          "incomplete 6+84")
    checked_bytes(directory / "complete.json", report["receipt_seal_sha256"])
    checked_bytes(directory / "progress.ndjson", report["progress_sha256"])
    checked_bytes(directory.parent / "registration.json", report["registration_sha256"])
    ledger = checked_bytes(directory / "ledger90.ndjson", report["ledger_sha256"])
    cases = [json.loads(line) for line in ledger.splitlines()]
    check([r["index"] for r in cases] == list(range(90)), "missing or reordered cases")
    for i, r in enumerate(cases):
        check(r["cohort"] == ("screened6" if i in SCREEN else "confirm84"), "cohort mismatch")
        for arm in ARMS:
            m = r[arm]
            raw = json.loads(checked_bytes(m["raw_path"], m["sha256"]))
            if arm == "ibs":
                events = raw["events"]
                check(events[0][0] == "encoder", "missing IBS prefill")
                widths = [w for name, w in events[1:] if name == "decoder"]
                n, f = raw["output_tokens"], len(events) - 1
                identity = raw
            else:
                identity = raw["result"]
                n = sum(t not in raw["special_ids"] for t in raw["output_ids"])
                widths = []
                for c in raw["calls"]:
                    pos, = c["measured_positions"]
                    w = len(pos)
                    physical = c["projection_widths"]
                    check(len(set(pos)) == w and len(physical) == 85
                          and all(v == [w] for v in physical.values()), f"projection mismatch {q}/{i}")
                    widths.append(w)
                enc = raw["encoder"]
                check(enc[0]["prefill"] and not any(e["prefill"] for e in enc[1:]), "prefill")
                f = len(widths) + sum(e["F"] for e in enc[1:])
                check(identity["correct"] == m["correct"], "score")
            check(all(identity[k] == r[k] for k in ("index", "seed", "task_id", "dataset")), "identity")
            check((n, f, sum(widths), max(widths)) == (m["N"], m["F"], m["Q"], m["max_decoder_Q"])
                  and 0 < min(widths) <= max(widths) <= q, f"physical bill {q}/{i}/{arm}")
    for cohort, rows in (("full90", cases), ("original30", cases[:30]), ("new60", cases[30:]),
                         ("screened6", [r for r in cases if r["index"] in SCREEN]),
                         ("confirm84", [r for r in cases if r["index"] not in SCREEN])):
        for arm in ARMS:
            a = report["groups"][cohort]["arms"][arm]
            sums = {k: sum(r[arm][k] for r in rows) for k in ("N", "F", "Q", "correct")}
            check(a["requests"] == len(rows) and not a["failures"] and all(a[k] == v for k, v in sums.items())
                  and math.isclose(mean(r[arm]["N"] / r[arm]["F"] for r in rows), a["macro_TPF"])
                  and math.isclose(sums["N"] / sums["Q"], a["pooled_TE"]), "aggregate mismatch")
    return {k: report[k] for k in ("offer", "ledger_sha256", "original_gate", "groups",
                                     "registration_sha256", "report_code_sha256", "receipt_seal_sha256")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", nargs="+", type=Path)
    args = parser.parse_args()
    audits = [verify(d) for d in args.directories]
    check(len({r["offer"] for r in audits}) == len(audits), "duplicate offer")
    print(json.dumps({str(r["offer"]): r for r in audits}, separators=(",", ":"), sort_keys=True))
