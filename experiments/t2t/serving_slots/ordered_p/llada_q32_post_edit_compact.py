"""Build the sealed Q32 mask-free post-edit compact. Read-only, no GPU."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

from .llada_q32_post_edit import PROTOCOL, summarize


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def arm_compact(arm):
    payload = {k: arm[k] for k in ("correct", "N", "F", "Q", "output_ids")}
    return dict(correct=bool(arm["correct"]), N=arm["N"], F=arm["F"], Q=arm["Q"],
                case_sha256=sha(json.dumps(payload, sort_keys=True,
                                           separators=(",", ":")).encode()))


REFERENCES = {
    "q32_s_parent": dict(correct=76, macro_TPF=5.106107963786951, decoder_TE=0.130283741180003,
                         F=11651, Q=333050, n=90, source="llada21-v5-b32.json",
                         note="sealed A1 RequestB S; this run uses the H4 same-card LLaDAOrdinaryRequest control"),
    "flow_w1": dict(correct=75, macro_TPF=7.111364906001894, decoder_TE=0.17301765200336228,
                    n=90, source="llada-flow-w1-calls90.json"),
    "strong_w1_45_post16": dict(correct=79, macro_TPF=7.175621184177886,
                                decoder_TE=0.17699951442841289, n=90,
                                source="llada21-bridge-b.json"),
    "close_fullhead_edit_once_90": dict(correct=74, macro_TPF=4.937, decoder_TE=0.1625, n=90,
                                        source="controls/llada-close/README.md",
                                        note=".90/.50 full-head edit, not this .85 same-projection cell"),
}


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
        raw = (lane / f"{i:02d}.json").read_bytes()
        if sha(raw) != complete["files"][i]:
            raise SystemExit(f"case {i} hash mismatch")
        case = json.loads(raw)
        if case["index"] != i:
            raise SystemExit(f"case {i} index mismatch")
        rows.append(dict(index=i, dataset=case["dataset"], task_id=case["task_id"],
                         seed=case["seed"], control=case["control"],
                         treatment=case["treatment"], fork=case["fork"], pair_sha256=sha(raw)))
    reg = json.loads((run / "preregistration.ndjson").read_bytes())["registration"]
    holder = json.loads((lane / "holder-restore-independent.json").read_bytes())
    comp = summarize(rows)
    out = dict(
        schema="llada-q32-post-edit-compact-v1", protocol=PROTOCOL, run=str(run), lane="H4",
        gpu_uuid=holder["uuid"], q=reg["q"], p=reg["p"], m2t=reg["m2t"], t2t=reg["t2t"],
        cap=reg["cap"], samples_sha256=reg["samples"], preregistration_sha256=sha(
            (run / "preregistration.ndjson").read_bytes()),
        sources=reg["sources"], factor=reg["factor"], epsilon=reg["epsilon"],
        control="H4 same-card .85/.50 S (LLaDAOrdinaryRequest, no early OPEN, p=1/8, no mask-free sampling)",
        treatment="same dirty-only projection, one native T2T pass once per head",
        cohorts=comp, references=REFERENCES,
        cases=[dict({k: r[k] for k in ("index", "dataset", "task_id", "seed")},
                    control=arm_compact(r["control"]),
                    treatment=arm_compact(r["treatment"]), fork=r["fork"],
                    pair_sha256=r["pair_sha256"]) for r in rows],
        exit={"worker_exit_file": int(exit_tokens[0]) if exit_tokens else None,
              "file": "H4/exit", "launcher_exit": None,
              "dispatcher_pid": int((run / "dispatcher.pid").read_text()),
              "dispatcher_present": os.path.exists(
                  f"/proc/{int((run / 'dispatcher.pid').read_text())}")},
        receipts=dict(
            worker_pid=int((lane / "worker.pid").read_text()),
            sha256={name: sha((lane / name).read_bytes())
                    for name in ("worker.jsonl", "worker.stderr", "complete.json",
                                 "holder-before.json", "holder-stop.json", "holder-after.json",
                                 "holder-restore-independent.json")}),
        verified=dict(cases=len(rows), pair_files_match=True, audits="module audit per case",
                      holder_restored=bool(holder["holder_running"]),
                      holder_sole_compute=bool(holder["only_holder_compute"]),
                      worker_exit_zero=bool(exit_tokens) and int(exit_tokens[0]) == 0,
                      launcher_exit_claimed=False),
        notes=dict(exit_file="H4/exit is the waited worker rc; not an independent launcher receipt.",
                   pair_sha256="sha256 of the raw NN.json receipt"))
    (lane / "llada_q32_post_edit_compact.json").write_text(
        json.dumps(out, sort_keys=True, indent=1, allow_nan=False) + "\n")
    with (lane / "llada_q32_post_edit_pairs.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["index", "dataset", "task_id", "seed", "control_correct", "control_N",
                    "control_F", "control_Q", "treatment_correct", "treatment_N", "treatment_F",
                    "treatment_Q", "fork_F", "edited", "revoked", "pair_sha256"])
        for r in rows:
            fk = r["fork"] or {}
            w.writerow([r["index"], r["dataset"], r["task_id"], r["seed"],
                        r["control"]["correct"], r["control"]["N"], r["control"]["F"],
                        r["control"]["Q"], r["treatment"]["correct"], r["treatment"]["N"],
                        r["treatment"]["F"], r["treatment"]["Q"], fk.get("F"),
                        len(fk.get("edited", [])), len(fk.get("revoked", [])), r["pair_sha256"]])
    with (lane / "llada_q32_post_edit_cohorts.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "q", "method", "cohort", "n", "correct", "macro_TPF",
                    "decoder_TE", "source"])
        for co, g in comp.items():
            for arm, label in (("control", "S p=1/8 mask-free no sampling"),
                               ("treatment", "S p=1/8 mask-free one paid post-edit")):
                w.writerow(["llada21", 32, label, co, g["cases"], g[arm]["correct"],
                            f"{g[arm]['macro_TPF']:.9f}", f"{g[arm]['decoder_TE']:.9f}",
                            "llada_q32_post_edit_compact.json"])
    print(json.dumps({k: out[k] for k in ("schema", "exit", "verified")}, sort_keys=True))
    print(json.dumps(comp, sort_keys=True))


if __name__ == "__main__":
    main()
