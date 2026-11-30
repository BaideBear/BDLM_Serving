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


def standalone_q128(stage):
    if __package__:
        # The sealed standalone runner is launched as a script.
        protocol = "gemma-combined-sparse-q128-h0-standalone-v1"
    else:
        from gemma_combined_sparse_q128 import PROTOCOL as protocol

    out = stage / "H0"
    reg_path = out / "registration.json"
    reg = read(reg_path)
    need(reg["protocol"] == protocol and reg["gpu"] == GPU and reg["q"] == 128
         and reg["p"] == [1, 4] and reg["cap"] == 2048 and reg["fixed"] and not reg["opens"]
         and reg["sources"] == sha(stage / "source.sha256")
         and [r["index"] for r in reg["cases"]] == list(range(90)), "wrong standalone registration")
    witness_path = out / "first-blocked.json"
    if witness_path.exists():
        need(read(witness_path) == reg["witness"] and not reg["witness"]["candidate_called"],
             "old parent initialization witness changed")
    tier = out / "Q128"
    paths = sorted(tier.glob("[0-9][0-9].json"))
    seen = {int(p.stem): read(p) for p in paths}
    need(set(seen) == set(PANEL[:len(seen)]), "unexpected standalone case set")
    for i, r in seen.items():
        need(r["q"] == 128 and r["index"] == i
             and all(r[k] == reg["cases"][i][k] for k in ("task_id", "seed", "input_sha256"))
             and r["F"] == r["decoder_F"]+r["encoder_F"] and r["encoder_Q"] == 256*r["encoder_F"]
             and 0 < r["max_decoder_width"] <= 128
             and r["max_decoder_width"] <= r["decoder_Q"] <= r["max_decoder_width"]*r["decoder_F"]
             and all(len(r[k]) == 64 for k in ("output_sha256", "physical_trace_sha256")),
             f"bad standalone Q128 bill at case {i}")
        e = r["eos"]
        if e is None:
            need(r["output_length"] == 2048, f"bad cap at case {i}")
        else:
            start, end = e["sealed_prefix"]
            stop = e["eos_local_end"]
            # An EOS in the initial short fused prefix is acted on only
            # after the following physically paid verification call.
            in_final_chunk = start < stop <= end
            in_initial_fused = 0 < stop <= start < 128 and end == start + 128
            need(0 <= start < end <= 256 and (in_final_chunk or in_initial_fused)
                 and end-start <= e["physical_decoder_width"] <= r["max_decoder_width"]
                 and e["tick"] == r["decoder_F"]-1 and e["head"] == r["encoder_F"]
                 and e["eos_id"] in (1, 50, 106)
                 and r["output_length"] == e["output_length"] == 256*e["head"]+e["eos_local_end"],
                 f"bad EOS at case {i}")
    answer = dict(stage=str(stage), q=128, gpu=GPU, measured_cases=len(seen), pairs=0,
                  equality_to_parent="not tested", registration_sha256=sha(reg_path),
                  state="qualifying", source_manifest=reg["sources"])
    gate, complete, failure = (tier/n for n in ("qualification.json", "complete.json", "failure.json"))
    if gate.exists():
        eos = [dict(index=i, **seen[i]["eos"]) for i in ANCHORS if seen[i]["eos"] is not None]
        need(eos and read(gate) == dict(protocol=protocol, q=128, gpu=GPU, cases=list(ANCHORS),
            physical_eos=eos, sources=reg["sources"], equality_to_parent="not tested"), "invalid standalone EOS gate")
        answer.update(state="formal_running", qualification_sha256=sha(gate), eos_cases=eos)
    if failure.exists():
        need(not complete.exists(), "conflicting Q128 terminal markers")
        answer.update(state="failed", failure=read(failure))
    if complete.exists():
        need(gate.exists() and len(seen) == 90, "incomplete Q128 formal run")
        rows = list(seen.values())
        cohorts = {
            label: dict(totals(rs), eos=sum(r["eos"] is not None for r in rs), cap=sum(r["eos"] is None for r in rs))
            for label, rs in (("all90", rows), ("original30", rows[:30]), ("new60", rows[30:]))
        }
        need(read(complete) == dict(protocol=protocol, q=128, gpu=GPU, sources=reg["sources"],
             equality_to_parent="not tested", registration_sha256=sha(reg_path), cohorts=cohorts,
             cases_sha256={str(int(p.stem)): sha(p) for p in paths}, pairs=0, measured_cases=90),
             "standalone completion or cohort totals differ")
        answer.update(state="formal_complete", cohorts=cohorts, complete_sha256=sha(complete))
    exits = {k: int((out/f"{k}.exit").read_text()) if (out/f"{k}.exit").exists() else None
             for k in ("worker", "launcher")}
    heartbeat = out / "holder-heartbeat.txt"
    if heartbeat.exists():
        pid, start, first, second = map(int, heartbeat.read_text().split())
        need(pid > 0 and start > 0 and second > first, "H0 restore heartbeat did not advance")
        answer["holder"] = dict(pid=pid, start_ticks=start, heartbeat_before=first, heartbeat_after=second)
    if exits["worker"] == 0:
        need(answer["state"] == "formal_complete", "successful standalone worker without formal result")
    elif exits["worker"] is not None and answer["state"] in ("qualifying", "formal_running"):
        answer.update(state="stopped_incomplete")
    if exits["launcher"] == 0:
        need(exits["worker"] == 0 and "holder" in answer, "launcher exit without verified worker / holder")
    return dict(answer, exits=exits)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    parser.add_argument("--standalone-q128", action="store_true")
    args = parser.parse_args()
    report = standalone_q128 if args.standalone_q128 else status
    print(json.dumps(report(args.stage), sort_keys=True))
