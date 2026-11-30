"""Read compact H0 receipts; do not export or modify a run's raw streams."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

if __package__:
    from .gemma_combined_sparse import ANCHORS, BILLS, GPU, ORDER, PANEL, digest, need
else:
    from gemma_combined_sparse import ANCHORS, BILLS, GPU, ORDER, PANEL, digest, need


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def totals(rows):
    return dict(cases=len(rows), TPF=mean(r["N"]/r["F"] for r in rows),
                TE=sum(r["N"] for r in rows)/sum(r["decoder_Q"] for r in rows),
                **{k: sum(r[k] for r in rows) for k in BILLS})


def tier(out, q, reg):
    paths = sorted(out.glob("[0-9][0-9].json"))
    rows = [read(p) for p in paths]
    seen = {int(p.stem): r for p, r in zip(paths, rows)}
    need(set(seen) == set(PANEL[:len(rows)]) and all(r["index"] == i and
         all(r[k] == reg["cases"][i][k] for k in ("task_id", "seed")) and
         r["F"] == r["decoder_F"]+r["encoder_F"] and r["encoder_Q"] == 256*r["encoder_F"]
         and 0 < r["decoder_F"] <= r["decoder_Q"] <= q*r["decoder_F"]
         and all(len(r[k]) == 64 for k in ("output_sha256", "trace_sha256"))
         for i, r in seen.items()), f"invalid pair identities or bills: Q{q}")
    result = dict(q=q, pairs=len(rows), state="not_started" if not out.exists() else "qualifying")
    gate, complete, failed = (out / x for x in ("qualification.json", "complete.json", "failure.json"))
    if gate.exists():
        g = read(gate)
        eos = [dict(index=i, **seen[i]["eos"]) for i in ANCHORS if seen[i]["eos"] is not None]
        need(eos and g == dict(q=q, gpu=GPU, indices=list(ANCHORS), eos_cases=eos,
                               pairs=len(ANCHORS), source_manifest=reg["sources"]),
             f"invalid EOS qualification: Q{q}")
        result.update(state="formal_running", qualification_sha256=sha(gate), eos_cases=eos)
    if failed.exists():
        need(not complete.exists(), "conflicting terminal receipts")
        result.update(state="failed", failure=read(failed))
    if complete.exists():
        c = read(complete)
        need(gate.exists() and len(rows) == 90 and c == dict(q=q, gpu=GPU, source_manifest=reg["sources"],
            pairs_sha256=digest(rows), cohorts=dict(all90=totals(rows), original30=totals(rows[:30]),
            new60=totals(rows[30:]))), f"invalid terminal receipt: Q{q}")
        result.update(state="formal_complete", cohorts=c["cohorts"], complete_sha256=sha(complete))
    return result


def status(stage):
    out = stage / "H0"
    reg_path = out / "registration.json"
    reg = read(reg_path)
    need(reg["protocol"] == "gemma-combined-sparse-h0-v1" and reg["gpu"] == GPU
         and reg["sources"] == sha(stage / "source.sha256")
         and reg["offers"] == list(ORDER) and reg["cap"] == 2048 and reg["p"] == [1, 4]
         and [r["index"] for r in reg["cases"]] == list(range(90)), "wrong H0 registration")
    exits = {k: int((out / f"{k}.exit").read_text()) if (out / f"{k}.exit").exists() else None
             for k in ("worker", "launcher")}
    checks = [tier(out / f"Q{q}", q, reg) for q in ORDER]
    heartbeat_path = out / "holder-heartbeat.txt"
    beat = None
    if heartbeat_path.exists():
        pid, start, first, second = map(int, heartbeat_path.read_text().split())
        need(pid > 0 and start > 0 and second > first, "holder did not advance")
        beat = dict(pid=pid, start_ticks=start, heartbeat_before=first, heartbeat_after=second)
    if exits["worker"] == 0:
        need(all(c["state"] == "formal_complete" for c in checks), "successful worker has incomplete tiers")
    if exits["worker"] not in (None, 0):
        for check in checks:
            if check["state"] in ("formal_running", "qualifying"):
                check.update(state="stopped_incomplete", worker_exit=exits["worker"])
    if exits["launcher"] == 0:
        need(exits["worker"] == 0 and beat is not None, "missing successful worker or holder handoff")
    return dict(run=str(stage), gpu=GPU, registration_sha256=sha(reg_path), source_manifest=reg["sources"],
                tiers=checks, exits=exits, holder=beat)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    args = parser.parse_args()
    print(json.dumps(status(args.stage), sort_keys=True))
