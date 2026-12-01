"""CPU-only verification of the existing A3 relay, with optional terminal seal."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import sys


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("--seal", action="store_true")
    args = p.parse_args()
    run = args.run
    snapshot = run.with_name("llada-bridge32-qual-A3")
    sys.path.insert(0, str(snapshot))
    from experiments.t2t.serving_slots.ordered_p import llada_bridge32_run as r
    from experiments.t2t.serving_slots.ordered_p.llada_bridge32 import packed_visible

    req = r.require
    source = r.source_identity()
    root = run.parent.parent / r.SOURCE
    anchored = r.load_archive(root)
    compact = r.read(run / "qualification-compact.json")
    raw = run / "qualification-formal-A3.log"
    exit_path = run / "exit"
    exit_status = [int(x) for x in exit_path.read_text().split()] if exit_path.is_file() else None
    starts, ends, warnings = [], [], []
    cases, hashes, extras = {}, {}, {}
    qstack = qhash = qcase = terminal = preflight = None
    h = sha256()
    last_case_line = None
    ignored_partial_bytes = 0
    broken_receipt_line = None

    def audit(case):
        i = case["index"]
        a = anchored[i]
        req(all(case[k] == a[k] for k in ("index", "dataset", "task_id", "seed", "prompt_sha"))
            and (qstack["checkpoint"], qstack["scorer"]) == (a["checkpoint"], a["scorer"]),
            f"#{i} incorrect case identity")
        s, l, d = (r.account(case["arms"][k], k) for k in ("S", "L", "D"))
        req(all(s[k] == a["raw"][k] for k in r.PARENT_FIELDS)
            and (s["correct"], s["N"]) == (a["correct"], a["N"])
            and case["exposed"] is r.pair_gate(s, l, d)
            and not s["signals"], f"#{i} parent or pair gate")
        req((s["correct"], s["N"]) == (d["correct"], d["N"])
            and [dict(phys, kind="ordinary") for phys in d["physical"]] == s["physical"],
            f"#{i} D added or altered a paid forward")
        for k, rep in (("S", s), ("L", l), ("D", d)):
            bill = [rep["prefill_Q"]] + [r.B] * rep["F"]
            req(rep["decoder_F"] == rep["F"] and rep["decoder_Q"] == rep["Q"]
                and [x["physical_rows"] for x in rep["calls"]] == bill
                and len(rep["layers"]) == len(rep["sdpa_widths"]) == 20
                and all(x == bill for x in rep["layers"] + rep["sdpa_widths"])
                and r.digest(rep["ids"]) == rep["ids_sha"],
                f"#{i}/{k} layer bill or output identity")
            req(rep["physical_padding_Q"] == sum(o["physical_padding"] for o in rep["ordinary"])
                and not rep["rebuild_F"] and not rep["rebuild_Q"],
                f"#{i}/{k} padding or rebuild bill")
            for o in rep["ordinary"]:
                rows, valid, pm = o["rows"], o["valid"], o["sample"][2]
                req(len(rows) == len(pm) == r.B and rows == list(range(o["head"], o["head"] + r.B))
                    and valid == sorted(set(valid)) and set(valid) <= set(rows)
                    and not any(is_prompt and pos in valid for pos, is_prompt in zip(rows, pm))
                    and o["physical_padding"] == r.B - sum(pm) - len(valid)
                    and o["physical"]["visible"] == list(packed_visible(o["head"], o["physical"]["kv"])),
                    f"#{i}/{k} ordinary physical/valid geometry")
        promotions = []
        open_details = []
        for o in l["opens"]:
            parent = l["ordinary"][o["after_step"] - 1]
            phys = l["physical"][o["physical_F"] - 1]
            dirty = [pos for pos, a0, a1 in zip(parent["rows"], *parent["sample"][:2]) if a0 != a1]
            masks = set(o["sample"][0])
            req(len(masks) == 1 and all(len(sample) == r.B for sample in o["sample"]),
                f"#{i} invalid cold canvas")
            mask, = masks
            unresolved = sum(parent["sample"][1][j-parent["head"]] == mask for j in parent["valid"])
            req(parent["head"] == o["parent"] and o["target"] == o["parent"] + r.B
                and 0 < 4 * unresolved <= len(parent["valid"])
                and o["dirty_excluded"] == dirty
                and phys["visible"] == list(packed_visible(o["parent"], phys["kv"], dirty, early=True))
                and o["accepted_at_open"] == sum(x != mask for x in o["sample"][1]) > 0,
                f"#{i} invalid early OPEN trigger, physical mask, or same-call acceptance")
            decisions = [e for e in l["signals"] if e["event"] == "decision"
                         and e["step"] == o["after_step"] and e["target"] == o["target"]]
            req(len(decisions) == 1 and decisions[0]["reason"] is None
                and decisions[0]["grant"] == r.B and decisions[0]["decision_step"] == o["step"],
                f"#{i} OPEN without usable grant")
            if o["status"] == "promoted":
                step = o["promotion_step"]
                first = l["ordinary"][step-1]
                req(step >= o["step"] + 1 and first["head"] == o["target"]
                    and first["valid"] == first["rows"] == o["rows"]
                    and first["sample"][0] == o["sample"][1]
                    and o["promotion_kv"] == "stock_full_head_projection",
                    f"#{i} invalid promotion")
                promotions.append(step)
            else:
                req(o["status"] == "discarded" and not any(x["head"] == o["target"] for x in l["ordinary"]),
                    f"#{i} discarded target advanced")
            detail = {k: v for k, v in o.items() if k not in ("sample", "rows", "dirty_excluded")}
            open_details.append(dict(detail, unresolved=unresolved, valid=len(parent["valid"]),
                                     dirty_excluded_Q=len(dirty)))
        req(l["promoted"] == len(promotions) and l["discarded"] == len(open_details) - len(promotions)
            and l["discarded_tail_Q"] == r.B * l["discarded"],
            f"#{i} unbilled terminal discard")
        normal = []
        visits = Counter()
        for arm, rep in (("S", s), ("L", l), ("D", d)):
            previous = None
            for step, o in enumerate(rep["ordinary"], 1):
                if o["head"] == previous:
                    continue
                full = o["valid"] == o["rows"]
                visits[(arm, "whole" if full else "partial")] += 1
                if arm == "L" and previous is not None and step not in promotions:
                    normal.append({"head": o["head"], "step": step, "valid": len(o["valid"]),
                                   "label": "ordinary_stock_boundary_no_L_OPEN"})
                previous = o["head"]
        return dict(visits={a: {k: visits[a, k] for k in ("whole", "partial")} for a in ("S", "L", "D")},
                    opens=open_details, ordinary_transitions_no_L_open=normal)

    with raw.open("rb") as f:
        for n, line in enumerate(f, 1):
            h.update(line)
            # A killed writer can leave an unterminated line; it is never a receipt.
            if not line.endswith(b"\n"):
                ignored_partial_bytes = len(line)
                break
            if not line.startswith(b"{"):
                if line.startswith(b"START "):
                    starts.append(line.decode().strip())
                elif line.startswith(b"END "):
                    ends.append(line.decode().strip())
                elif b"Traceback" in line or b"BridgeFailure" in line:
                    warnings.append(line.decode(errors="replace").strip())
                continue
            req(broken_receipt_line is None, f"Unexpected receipt after broken line {broken_receipt_line}")
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                # The wrapper's END may be attached to a write interrupted by timeout.
                req(exit_status is not None and exit_status != [0, 0] and terminal is None and qhash,
                    f"Malformed receipt on line {n}")
                suffix = re.search(rb"END timeout_pid=\d+ worker_rc=\d+ [^\r\n]*\n$", line)
                if suffix:
                    ends.append(suffix.group().decode().strip())
                broken_receipt_line = n
                ignored_partial_bytes = suffix.start() if suffix else len(line)
                continue
            kind = row.pop("kind")
            req(terminal is None and not ends, f"Receipt after terminal at line {n}")
            if kind == "preflight":
                req(preflight is None and not starts and row == dict(source=source, parent=r.SOURCE,
                    cases=90, gpu=False), "Bad preflight")
                preflight = row
            elif kind == "qualification":
                req(preflight and len(starts) == 1 and qcase is None, "Qualification out of order")
                qstack, qcase = row["stack"], row["case"]
                qhash = r.digest(dict(stack=qstack, case=qcase))
                req(qhash == row["sha256"] == compact["qualification_sha256"]
                    and qstack == compact["stack"] and qcase["index"] == compact["index"] == 1
                    and qstack["source"] == source and qstack["protocol"] == r.PROTOCOL
                    and qstack["parent_summary"] == r.SUMMARY_SHA and qstack["samples"] == r.SAMPLES_SHA
                    and qstack["cap"] == r.CAP, "Qualification hash or stack drift")
                qa = qcase["arms"]
                req(qcase["exposed"] and qa["L"]["promoted"] > 0
                    and qa["L"]["qualified_dirty_kv_perturbations"] > 0
                    and qa["D"]["boundary_OPEN_F"] > 0, "Qualification mechanism failure")
                audit(qcase)
            elif kind == "case":
                i = row["index"]
                req(qhash and i in anchored and i == len(cases)
                    and row.pop("qualification_sha256") == qhash, "Incorrect formal index or qualification")
                case_hash = row.pop("case_sha256")
                req(case_hash == r.digest(row), f"#{i} case hash drift")
                extras[i] = audit(row)
                cases[i], hashes[i], last_case_line = row, case_hash, n
            elif kind in ("complete", "partial"):
                req(qhash and row["stack"] == qstack and row["qualification_sha256"] == qhash
                    and row["cases"] == {str(i): h for i, h in hashes.items()}, "Terminal map drift")
                terminal = kind, row
            else:
                raise ValueError(f"Unexpected receipt type {kind} on line {n}")
    req(len(starts) == 1 and f'worker_pid={compact["worker_pid"]} ' in starts[0]
        and qstack and f'uuid={qstack["gpu"]} ' in starts[0], "Worker PID/UUID drift")
    complete = bool(terminal and terminal[0] == "complete" and exit_status == [0, 0]
                    and len(ends) == 1 and re.search(r"\bworker_rc=0\b", ends[0]) and not warnings
                    and not ignored_partial_bytes)
    if complete:
        cohorts = r.summarize(cases)
        req(terminal[1]["cohorts"] == cohorts, "Runner cohorts do not reconcile")
    else:
        cohorts = None
    extras_summary = {}
    for key, indices in (("original30", range(30)), ("new60", range(30, 90)), ("all90", range(90))):
        subset = [extras[i] for i in indices if i in extras]
        details = [val for row in subset for val in row["opens"]]
        normal = [val for row in subset for val in row["ordinary_transitions_no_L_open"]]
        extras_summary[key] = dict(
            n=len(subset), promoted_cases=sum(any(v["status"] == "promoted" for v in x["opens"]) for x in subset),
            discarded_cases=sum(any(v["status"] == "discarded" for v in x["opens"]) for x in subset),
            paid_tail_acceptances=sum(v["accepted_at_open"] for v in details),
            paid_tail_acceptances_matching_delivery=sum(v.get("accepted_equal_delivery", 0) for v in details),
            normal_L_boundary_no_early_open_whole=sum(v["valid"] == r.B for v in normal),
            normal_L_boundary_no_early_open_partial=sum(v["valid"] < r.B for v in normal),
            head_visits={a: {k: sum(row["visits"][a][k] for row in subset) for k in ("whole", "partial")}
                         for a in ("S", "L", "D")})
    highlight = {}
    for i in (1, 71):
        if i not in cases:
            continue
        c = cases[i]
        highlight[i] = dict(exposed=c["exposed"], arms={
            a: {k: v[k] for k in ("correct", "N", "F", "Q", "boundary_OPEN_F", "tail_OPEN_F",
                                 "promoted", "discarded", "discarded_tail_Q")} for a, v in c["arms"].items()},
            **extras[i])
    audit_file = Path(__file__)
    result = dict(status="complete" if complete else ("partial_exit" if exit_status is not None else "running"),
                  verified_count=len(cases), missing=sorted(set(anchored)-set(cases)),
                  last_complete_index=max(cases, default=None), last_case_line=last_case_line,
                  ignored_partial_bytes=ignored_partial_bytes, broken_receipt_line=broken_receipt_line,
                  verifier_sha256=r.sha(audit_file.read_bytes()) if audit_file.is_file() else None,
                  source_sha256=source,
                  source_files={str(file.relative_to(snapshot)): r.sha(file.read_bytes()) for file in (
                      r.HERE/"llada_bridge32.py", r.HERE/"llada_bridge32_cuda.py", r.HERE/"llada_bridge32_run.py",
                      snapshot/"bdlm_serving/runtime/batch.py", snapshot/"bdlm_serving/runtime/serial.py",
                      snapshot/"bdlm_serving/methods/flowblock/control.py")},
                  qualification_sha256=qhash, stack=qstack, preflight=preflight, start=starts[0],
                  end=ends, exit=exit_status, errors=warnings, terminal_kind=terminal[0] if terminal else None,
                  raw_sha256=h.hexdigest(), raw_name=raw.name, case_hashes=hashes,
                  cohorts=cohorts, accounting=extras_summary, highlight=highlight)
    if args.seal:
        req(exit_status is not None, "Do not seal a growing relay")
        target = run / ("formal-frozen90-seal.json" if complete else "formal-partial-seal.json")
        payload = json.dumps(result, indent=2, sort_keys=True, allow_nan=False).encode() + b"\n"
        if target.exists():
            req(target.read_bytes() == payload, "Existing seal differs; refusing overwrite")
        else:
            with target.open("xb") as out:
                out.write(payload)
        print(f"seal={target} sha256={r.sha(payload)}")
    print(json.dumps({k: v for k, v in result.items() if k not in ("case_hashes", "stack")}, indent=2))


if __name__ == "__main__":
    main()
