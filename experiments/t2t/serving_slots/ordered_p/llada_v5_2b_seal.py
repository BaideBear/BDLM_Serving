"""Replay the frozen90 stream on CPU; write a compact only after both exits."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

from experiments.t2t.serving_slots.ordered_p.llada_open32_run import REQUIRED_SOURCE, SAMPLES_SHA
from experiments.t2t.serving_slots.ordered_p.llada_v5_2b import (
    A0, CAP, FROZEN_P_SHA, P, PROTOCOL, Q, audit, digest, require,
)
from experiments.t2t.serving_slots.ordered_p.llada_v5_2b_run import WITNESS_ORDER, witness_ok


def emitted_case(row):
    # Runtime sorted these keys as absolute integer positions before JSON
    # serialization. Restore their type before reproducing that hash.
    return dict(row, retirement_F={int(k): v for k, v in row["retirement_F"].items()})


def summarize(rows):
    f = sum(row["F"] for row in rows)
    q = sum(row["Q"] for row in rows)
    n = sum(row["N"] for row in rows)
    return dict(cases=len(rows), correct=sum(row["correct"] for row in rows),
                failures=[row["index"] for row in rows if row["failure"]], N=n, F=f, Q=q,
                macro_TPF=mean(row["N"]/row["F"] for row in rows), pooled_TE=n/q,
                **{k: sum(row[k] for row in rows) for k in
                   ("prefill_F", "prefill_Q", "joint_F", "joint_Q", "ordinary_F", "ordinary_Q",
                    "tail_Q", "discarded_tail_Q", "OPEN_F", "OPEN_Q")},
                full64_F=sum(e["q"] == Q for row in rows for e in row["trace"]),
                sampled_Q=sum(len(e["sampled"]) for row in rows for e in row["trace"]),
                dirty_paid_Q=sum(len(e["dirty_paid"]) for row in rows for e in row["trace"]),
                optional_prefix_Q=sum(len(e["prefix"]) for row in rows for e in row["trace"]),
                block_moe_extra_calls=sum(e["expert_extra_calls"] for row in rows for e in row["trace"]),
                promoted=sum(len(row["promoted"]) for row in rows),
                discarded=sum(len(row["discarded"]) for row in rows))


def check_case(row, stack):
    i = row["index"]
    require(0 <= i < 90 and row["input_sha256"] == stack["inputs"][i] and
            type(row["N"]) is int and 0 <= row["N"] <= len(row["output_ids"]) <= CAP
            and type(row["correct"]) is bool and row["correct"] == row["score"]["correct"]
            and (not row["failure"] or not row["correct"]), "Broken case identity or score")
    audit(row, row["origin"], CAP, stack["mask_id"], stack["eos_id"])


def check_gate(gate, registration, root):
    s, p = gate["stack"], gate["physical"]
    require(all(s[k] == v for k, v in registration.items()) and
            s["gpu"] == A0 and s["host"] == "n1" and s["batch"] == 1
            and len(s["inputs"]) == 90 and s["source"] == digest(s["files"]), "Bad stack")
    anchor = root/"v5-stack.json"
    require(sha256(anchor.read_bytes()).hexdigest() == s["small_stack"] and
            sha256((root/"frozen-p.json").read_bytes()).hexdigest() == FROZEN_P_SHA,
            "Changed v5 anchors")
    old = json.loads(anchor.read_bytes())["stack"]
    require(all(s[k] == old[k] for k in ("checkpoint", "weights", "scorer", "torch",
                                        "transformers", "cuda"))
            and {n: s["files"][n] for n in REQUIRED_SOURCE} == old["files"], "Stack drift")
    require(all(sha256((root/"source"/name).read_bytes()).hexdigest() == h
                for name, h in s["files"].items()), "Measured source drift")
    flags = ("repeat_exact", "future_head_bitwise_equal", "future_changes_own_block",
             "legal_head_changes_successor", "dirty_kv_exact", "legal_cached_kv_effect")
    require(all(p[k] is True for k in flags) and p["status"] == "pass"
            and (p["physical_F"], p["physical_Q"], p["projection_layers"],
                 p["expert_extra_calls"]) == (1, Q, 20, 19)
            and all(p["parity"][str(q)][k] > 0 for q in (4, 8, 16)
                    for k in ("v5_forwards", "frozen_p_parent_forwards"))
            and all(p["parity"][k]["q32_vs_q64_forwards"] > 0 for k in ("aligned", "ragged")),
            "Qualification did not pass")
    w = gate["witness"]
    check_case(w, s)
    checked = [r["index"] for r in gate["rejected"]] + [w["index"]]
    require(checked == list(WITNESS_ORDER[:len(checked)]) and witness_ok(w),
            "Missing real promotion witness")


def verify(root):
    require((root/"exit").read_text().split() == ["0", "0"], "Nonzero worker/relay status")
    registration = physical = qualification = complete = None
    cases, hashes, rejected = [], [], []
    log = root/"run.log"
    with log.open() as f:
        for line in f:
            if not line.startswith('{"kind":'):
                continue
            row = json.loads(line)
            kind = row.pop("kind")
            require(complete is None, "Data after complete marker")
            if kind == "preflight":
                require(registration is None, "Duplicate preflight")
                registration = row["registration"]
                expected = dict(protocol=PROTOCOL, q=Q, cap=CAP, p=list(P),
                                m2t=.85, t2t=.50, samples=SAMPLES_SHA, frozen_p=FROZEN_P_SHA,
                                admission="eager_full_successor_eos_veto_no_open",
                                sampling="v5_per_block_no_sampling_on_pure_writeback",
                                preflight_cases=90, witness_order=list(WITNESS_ORDER))
                require(all(registration[k] == v for k, v in expected.items()), "Wrong protocol")
            elif kind == "physical_gate":
                require(registration is not None and physical is None, "Unexpected physical gate")
                physical = row["checks"]
            elif kind == "witness_ineligible":
                require(qualification is None and physical is not None, "Unexpected witness diagnostic")
                rejected.append(row)
            elif kind == "qualification":
                require(qualification is None and physical is not None, "Unexpected qualification")
                qualification = row.pop("qualification_sha256")
                require(qualification == digest(dict(row, witness=emitted_case(row["witness"])))
                        and physical == row["physical"]
                        and rejected == row["rejected"],
                        "Qualification hash/gate mismatch")
                check_gate(row, registration, root)
                stack = row["stack"]
                witness_index = row["witness"]["index"]
            elif kind == "case":
                require(qualification is not None and row.pop("qualification_sha256") == qualification
                        and row["index"] == len(cases), "Wrong qualification or case order")
                actual = row.pop("case_sha256")
                require(actual == digest(emitted_case(row)), "Case hash mismatch")
                check_case(row, stack)
                cases.append(row)
                hashes.append(actual)
            elif kind == "complete":
                require(len(cases) == 90 and row["cases"] == hashes and
                        row["qualification_sha256"] == qualification, "Incomplete frozen90")
                complete = row
            else:
                raise RuntimeError(f"Unknown stream event {kind}")
    require(complete is not None, "Missing terminal complete marker")
    return dict(status="complete", protocol=PROTOCOL, gpu=A0, q=Q, p=list(P), m2t=.85, t2t=.50,
                source=stack["source"], frozen_samples=SAMPLES_SHA, verified_count=len(cases),
                qualification_sha256=qualification, physical_gate=physical,
                witness_index=witness_index, witness_ineligible=rejected,
                run_log_sha256=sha256(log.read_bytes()).hexdigest(),
                cohorts=dict(all90=summarize(cases), original30=summarize(cases[:30]),
                             new60=summarize(cases[30:])))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--write-compact", action="store_true")
    args = cli.parse_args()
    text = json.dumps(verify(args.root), indent=2, allow_nan=False)
    if args.write_compact:
        with (args.root/"compact-verified.json").open("x") as f:
            f.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
