"""Build the sealed compact receipts for the Q64 paid-writeback cell.

Read-only over one finished run directory.  No model, no GPU.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import median


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def arm_payload(arm):
    return {k: arm[k] for k in ("correct", "N", "F", "Q", "output_ids")}


def arm_compact(arm):
    return dict(correct=bool(arm["correct"]), N=arm["N"], F=arm["F"], Q=arm["Q"],
                case_sha256=sha(json.dumps(arm_payload(arm), sort_keys=True,
                                           separators=(",", ":")).encode()))


def cohort(rows):
    out = {"cases": len(rows)}
    for name in ("control", "treatment"):
        cases = [r[name] for r in rows]
        out[name] = dict(
            correct=sum(c["correct"] for c in cases),
            N=sum(c["N"] for c in cases),
            F=sum(c["F"] for c in cases),
            Q=sum(c["Q"] for c in cases),
            macro_TPF=sum(c["N"] / c["F"] for c in cases) / len(cases),
            decoder_TE=sum(c["N"] for c in cases) / sum(c["Q"] for c in cases),
            failures=sum(c["failure"] is not None for c in cases),
        )
    both = [r for r in rows if r["control"]["correct"] and r["treatment"]["correct"]]
    out["both_correct"] = dict(
        cases=len(both),
        control_macro_TPF=sum(r["control"]["N"] / r["control"]["F"] for r in both) / len(both),
        treatment_macro_TPF=sum(r["treatment"]["N"] / r["treatment"]["F"] for r in both) / len(both),
        median_F_delta=int(median(r["treatment"]["F"] - r["control"]["F"] for r in both)),
    )
    out["treatment_only"] = sum(r["treatment"]["correct"] and not r["control"]["correct"] for r in rows)
    out["control_only"] = sum(r["control"]["correct"] and not r["treatment"]["correct"] for r in rows)
    out["treated_cases"] = sum(r["fork"] is not None for r in rows)
    out["edit_cases"] = sum(bool(r["fork"] and r["fork"]["edits"]) for r in rows)
    out["added_rows"] = sum(len(r["fork"]["added"]) for r in rows if r["fork"])
    out["sum_F_delta"] = sum(r["treatment"]["F"] - r["control"]["F"] for r in rows)
    out["sum_Q_delta"] = sum(r["treatment"]["Q"] - r["control"]["Q"] for r in rows)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    a = ap.parse_args()
    run = a.run.resolve()
    lane = run / "H4"
    complete = json.loads((lane / "complete.json").read_bytes())
    exit_tokens = (lane / "exit").read_text().split()
    rows = []
    for i in range(90):
        path = lane / f"{i:02d}.json"
        raw = path.read_bytes()
        require = complete["files"][i] == sha(raw)
        if not require:
            raise SystemExit(f"case {i} hash mismatch")
        case = json.loads(raw)
        if case["index"] != i:
            raise SystemExit(f"case {i} index mismatch")
        rows.append(dict(index=i, dataset=case["control"]["dataset"],
                         task_id=case["control"]["task_id"], seed=case["control"]["seed"],
                         control=dict(case["control"], **arm_compact(case["control"])),
                         treatment=dict(case["treatment"], **arm_compact(case["treatment"])),
                         fork=case["fork"], pair_sha256=sha(raw)))
    registration = json.loads((run / "preregistration.ndjson").read_bytes())["registration"]
    holder_after = json.loads((lane / "holder-after.json").read_bytes())[0]
    receipts = {"worker_pid": int((lane / "worker.pid").read_text()),
                "dispatcher_pid": int((run / "dispatcher.pid").read_text()),
                "sha256": {name: sha((lane / name).read_bytes())
                           for name in ("worker.jsonl", "worker.stderr", "complete.json",
                                        "holder-before.json", "holder-stop.json", "holder-after.json")}}
    out = dict(
        schema="llada-joint-factor-q64-compact-v1", protocol=registration["protocol"],
        run=str(run), lane="H4", gpu_uuid=holder_after["instance"]["gpu_uuid"],
        q=registration["q"], p=registration["p"], m2t=registration["m2t"], t2t=registration["t2t"],
        samples_sha256=registration["samples"],
        preregistration_sha256=sha((run / "preregistration.ndjson").read_bytes()),
        source_sha256=registration["sources"],
        parent=dict(protocol=registration["parent_protocol"], seal=registration["parent_seal"]),
        control="no-second-fallback parent",
        treatment="first paid writeback of each physical block co-sampled once",
        cohorts={"all90": cohort(rows), "original30": cohort(rows[:30]), "new60": cohort(rows[30:])},
        cases=[dict({k: r[k] for k in ("index", "dataset", "task_id", "seed")},
                    control=arm_compact(r["control"]),
                    treatment=arm_compact(r["treatment"]),
                    fork=r["fork"], pair_sha256=r["pair_sha256"]) for r in rows],
        exit={"worker_exit_file": int(exit_tokens[0]) if exit_tokens else None,
              "file": "H4/exit", "launcher_exit": None,
              "dispatcher_pid": int((run / "dispatcher.pid").read_text()),
              "dispatcher_present": bool(__import__("os").path.exists(f"/proc/{int((run / 'dispatcher.pid').read_text())}"))},
        receipts=receipts,
        verified=dict(cases=len(rows), pair_files_match=True, audits="runner audit per case",
                      holder_restored=bool(holder_after.get("running")),
                      worker_exit_zero=bool(exit_tokens) and int(exit_tokens[0]) == 0,
                      launcher_exit_claimed=False),
        notes=dict(
            exit_file="H4/exit is the waited worker rc written by the launcher; it is not an independent launcher receipt.",
            added_rows="co-sampled already-paid positions, not additional projected Q; never read complete.json summary.added_Q as Q.",
            holder="trap persisted; verified existing holder, no restart, no change to exit/holder-after."),
    )
    (lane / "llada_joint_factor_q64_compact.json").write_text(
        json.dumps(out, sort_keys=True, indent=1, allow_nan=False) + "\n")
    with (lane / "llada_joint_factor_q64_pairs.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["index", "dataset", "task_id", "seed",
                    "control_correct", "control_N", "control_F", "control_Q",
                    "treatment_correct", "treatment_N", "treatment_F", "treatment_Q",
                    "fork_F", "added_rows", "edits", "pair_sha256"])
        for r in rows:
            w.writerow([r["index"], r["dataset"], r["task_id"], r["seed"],
                        r["control"]["correct"], r["control"]["N"], r["control"]["F"], r["control"]["Q"],
                        r["treatment"]["correct"], r["treatment"]["N"], r["treatment"]["F"],
                        r["treatment"]["Q"], (r["fork"] or {}).get("F"),
                        len(r["fork"]["added"]) if r["fork"] else 0,
                        len(r["fork"]["edits"]) if r["fork"] else 0, r["pair_sha256"]])
    with (lane / "llada_joint_factor_q64_cohorts.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "q", "method", "cohort", "n", "correct", "macro_TPF",
                    "decoder_TE", "source"])
        for co, g in out["cohorts"].items():
            for arm, label in (("control", "No second fallback"),
                               ("treatment", "No second fallback + paid writeback")):
                w.writerow(["llada21", 64, label, co, g["cases"], g[arm]["correct"],
                            f"{g[arm]['macro_TPF']:.9f}", f"{g[arm]['decoder_TE']:.9f}",
                            "llada_joint_factor_q64_compact.json"])
    print(json.dumps({k: out[k] for k in ("schema", "exit", "verified")}, sort_keys=True))
    print(json.dumps(out["cohorts"], sort_keys=True))


if __name__ == "__main__":
    main()
