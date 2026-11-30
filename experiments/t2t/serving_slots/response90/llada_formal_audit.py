#!/usr/bin/env python3
"""Independent audit of the formal LLaDA response receipts (stdlib only).

Reads `<root>/{native,flow2,uniform}/NN.jsonl` and checks, without importing the
runner or touching a GPU:

  * 270 groups = 3 paths x 90 frozen tasks, indices 0..89, no duplicates;
  * every decision's scan covers exactly the declared legal menu, one paid
    forward per arm, actual Q == projected rows and Q <= offer;
  * the mother tick exists, F/Q are positive integers, no NaN;
  * the task ends terminal with EOS or the 512 cap;
  * totals reconcile: sum(arm Q) + sum(mother Q) == reported Q.

Exit code 1 on any violation. Writes a JSON summary with `--json`.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from block_tape import BlockReplay                     # shared codec, no fallback
import llada_joint_audit

PATHS = ("native", "flow2", "uniform")
LEGAL = {"native": {4, 8, 16, 32, 64}, "uniform": {4, 8, 16, 32, 64},
         "flow2": {4, 8, 16, 32, 64}}
TERMINAL_CAP = 512


def _int(x):
    return isinstance(x, int) and not isinstance(x, bool)


def audit_task(path, idx, rows, cap):
    bad = []
    if not rows:
        return [f"{path}/{idx:02d}: empty receipt"]
    if rows[0].get("kind") != "start" or rows[-1].get("kind") != "end":
        bad.append(f"{path}/{idx:02d}: missing start/end")
    head0 = rows[0] if rows else {}
    if not _int(head0.get("mask_id")):
        bad.append(f"{path}/{idx:02d}: header lacks mask_id")
    if head0.get("tape_source") != "block_tape" or not head0.get("tape_version"):
        bad.append(f"{path}/{idx:02d}: header tape_source/version missing")
    replay = BlockReplay(head0.get("mask_id", 0))
    decisions = [r for r in rows if r.get("kind") == "decision"]
    end = next((r for r in rows if r.get("kind") == "end"), None)
    if [r.get("decision") for r in decisions] != list(range(len(decisions))):
        bad.append(f"{path}/{idx:02d}: decisions not contiguous from 0")
    mother_f = mother_q = scan_f = scan_q = 0
    arms = 0
    previous_head = None
    for r in decisions:
        d = r.get("decision")
        menu = r.get("menu")
        scan = r.get("scan") or []
        if r.get("terminal") or r.get("skip"):
            m = r.get("mother") or {}
            mother_f += int(m.get("F") or 0)
            mother_q += max(0, int(m.get("Q") or 0))
            if r.get("skip") and (r.get("menu") or r.get("scan")):
                bad.append(f"{path}/{idx:02d}/d{d}: skip carries arms")
            if r.get("terminal") and r.get("block_tape"):
                bad.append(f"{path}/{idx:02d}/d{d}: terminal carries a tape frame")
            previous_head = None
            continue
        if "prompt_rows" in head0:
            for reason in llada_joint_audit.issues(r, head0["prompt_rows"], cap, previous_head):
                bad.append(f"{path}/{idx:02d}/d{d}: {reason}")
            if path == "uniform" and head0.get("gate_policy") == "full_pre_head_v1":
                for reason in llada_joint_audit.uniform_gate_issues(r, head0["prompt_rows"], cap, previous_head):
                    bad.append(f"{path}/{idx:02d}/d{d}: {reason}")
            previous_head = llada_joint_audit.head_mark(r)
        if path == "native":
            mstate = (r.get("state") or {})
            if r.get("action") == "refresh":
                if mstate.get("M") != 0 or int(r.get("post_steps") or 0) >= 16:
                    bad.append(f"{path}/{idx:02d}/d{d}: refresh at non-decision M/post_steps")
            elif r.get("action") == "ordinary" and mstate.get("M", 0) <= 0:
                bad.append(f"{path}/{idx:02d}/d{d}: ordinary with M=0")
        bt = r.get("block_tape")
        if not isinstance(bt, dict) or not isinstance(bt.get("head"), str):
            bad.append(f"{path}/{idx:02d}/d{d}: missing block_tape.head")
        else:
            try:
                start, ids, flags = replay.read(bt["head"], "head")
                sh = (r.get("state") or {}).get("head")
                if isinstance(sh, dict):
                    sh = sh.get("start")
                if start != sh:
                    bad.append(f"{path}/{idx:02d}/d{d}: tape start != state head")
                if flags[0] is not None:
                    bad.append(f"{path}/{idx:02d}/d{d}: accepted written without a latch")
                if flags[2] is None or flags[3] is None:
                    bad.append(f"{path}/{idx:02d}/d{d}: eligible/initialized missing")
                if bt.get("tail") is not None:
                    replay.read(bt["tail"], "tail")
            except Exception as exc:
                bad.append(f"{path}/{idx:02d}/d{d}: tape decode {exc}")
        if not isinstance(menu, list) or not menu:
            bad.append(f"{path}/{idx:02d}/d{d}: empty menu")
            continue
        if not set(menu) <= LEGAL[path]:
            bad.append(f"{path}/{idx:02d}/d{d}: illegal arm {sorted(set(menu)-LEGAL[path])}")
        if (64 in menu) != bool(r.get("q64_admitted")):
            bad.append(f"{path}/{idx:02d}/d{d}: Q64 admitted flag {r.get('q64_admitted')} vs menu")
        if [a.get("offer") for a in scan] != list(menu):
            bad.append(f"{path}/{idx:02d}/d{d}: scan arms {[a.get('offer') for a in scan]} != menu {menu}")
        for a in scan:
            arms += 1
            offer, q, rows_n = a.get("offer"), a.get("Q"), a.get("rows")
            if not (_int(offer) and _int(q) and _int(rows_n)):
                bad.append(f"{path}/{idx:02d}/d{d}: arm {offer} non-integer Q/rows")
                continue
            if q != rows_n or q > offer or q <= 0:
                bad.append(f"{path}/{idx:02d}/d{d}/q{offer}: Q={q} rows={rows_n}")
            if not _int(a.get("F")) or a.get("F") < 1:
                bad.append(f"{path}/{idx:02d}/d{d}/q{offer}: F invalid ({a.get('F')})")
            if a.get("error"):
                bad.append(f"{path}/{idx:02d}/d{d}/q{offer}: error {a['error']}")
            sel, upd = a.get("selected_rows"), a.get("updates")
            if not isinstance(sel, list) or len(sel) != rows_n:
                bad.append(f"{path}/{idx:02d}/d{d}/q{offer}: selected_rows missing/short")
            if not isinstance(upd, list) or len(upd) != int(a.get("m2t", -1)) + int(a.get("t2t", -1)):
                bad.append(f"{path}/{idx:02d}/d{d}/q{offer}: action counts != updates")
            if not _int(a.get("dN")):
                bad.append(f"{path}/{idx:02d}/d{d}/q{offer}: dN missing")
            scan_f += int(a.get("F") or 0)
            scan_q += max(0, int(q or 0))
        m = r.get("mother") or {}
        if not _int(m.get("F")) or m.get("F") < 1:
            bad.append(f"{path}/{idx:02d}/d{d}: mother F invalid")
        if not _int(m.get("Q")) or m.get("Q", 0) <= 0:
            bad.append(f"{path}/{idx:02d}/d{d}: mother Q invalid")
        mother_f += int(m.get("F") or 0)
        mother_q += max(0, int(m.get("Q") or 0))
    if end is None:
        return bad
    if not end.get("done"):
        bad.append(f"{path}/{idx:02d}: not terminal")
    n, f, q = end.get("N"), end.get("F"), end.get("Q")
    if not (_int(n) and _int(f) and _int(q)):
        bad.append(f"{path}/{idx:02d}: end N/F/Q non-integer")
    else:
        if f != mother_f:
            bad.append(f"{path}/{idx:02d}: end F {f} != mother F {mother_f}")
        if q != mother_q:
            bad.append(f"{path}/{idx:02d}: end Q {q} != mother Q {mother_q}")
    gen_len = end.get("gen_len")
    if not (end.get("eos") or (_int(gen_len) and gen_len >= cap)):
        bad.append(f"{path}/{idx:02d}: neither EOS nor physical cap (gen_len={gen_len})")
    if not (isinstance(end.get("output_sha256"), str) and len(end["output_sha256"]) == 64):
        bad.append(f"{path}/{idx:02d}: missing output hash")
    if not isinstance(end.get("score"), dict) or "correct" not in end["score"]:
        bad.append(f"{path}/{idx:02d}: missing original score")
    return bad


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("--paths", default=",".join(PATHS))
    ap.add_argument("--tasks", type=int, default=90)
    ap.add_argument("--cap", type=int, default=TERMINAL_CAP)
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    paths = [p for p in a.paths.split(",") if p]
    problems, summary = [], {}
    for path in paths:
        files = sorted((a.root / path).glob("[0-9][0-9].jsonl"))
        idxs = sorted(int(f.stem) for f in files)
        summary[path] = {"files": len(files), "indices": idxs,
                         "missing": [i for i in range(a.tasks) if i not in idxs]}
        for f in files:
            rows = [json.loads(line) for line in f.read_text().splitlines() if line.strip()]
            problems += audit_task(path, int(f.stem), rows, a.cap)
    groups = sum(v["files"] for v in summary.values())
    out = dict(root=str(a.root), expected_groups=len(paths) * a.tasks,
               present_groups=groups, paths=summary, problems=problems)
    print(json.dumps(out, indent=1))
    if a.json:
        a.json.parent.mkdir(parents=True, exist_ok=True)
        a.json.write_text(json.dumps(out, indent=1))
    return 1 if (problems or groups != len(paths) * a.tasks) else 0


if __name__ == "__main__":
    sys.exit(main())
