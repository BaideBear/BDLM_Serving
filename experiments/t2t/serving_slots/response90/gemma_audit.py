"""Independent, read-only response90 Gemma path audit and summary."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

from .block_tape import BlockReplay


PATHS = {"native", "flow_w2", "uniform"}
BASE = (32, 64, 128, 256)
COUNTERS = ("decoder_f", "encoder_f", "decoder_q", "encoder_q", "m2t", "t2t")


def load_jsonl(path):
    rows = []
    with path.open() as stream:
        for line_no, line in enumerate(stream, 1):
            try:
                rows.append(json.loads(line))
            except Exception as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
    return rows


def digest(value):
    return hashlib.sha256(json.dumps(
        value, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def valid_bill(bill):
    return (isinstance(bill, dict) and set(bill) == set(COUNTERS)
            and all(type(bill[k]) is int and bill[k] >= 0 for k in COUNTERS))


def event_bill(events):
    out = {k: 0 for k in COUNTERS}
    for e in events:
        out["decoder_f"] += e.get("decoder_F", 0)
        out["encoder_f"] += e.get("encoder_F", 0)
        out["decoder_q"] += e.get("decoder_Q", 0)
        out["encoder_q"] += e.get("encoder_Q", 0)
        out["m2t"] += sum(len(p.get("admitted", [])) for p in e.get("parts", []))
        out["t2t"] += sum(len(p.get("edited", [])) for p in e.get("parts", []))
    return out


def expected_offers(state):
    if state["terminal"] or not state.get("settled"):
        raise ValueError("non-settled decision")
    gate, usable = state["open_legal"], state["tail_usable"]
    if gate not in (None, True, False) or type(usable) is not bool:
        raise ValueError("gate is not tri-state or tail usability is not boolean")
    if usable and state["tail"] is None:
        raise ValueError("usable successor is absent")
    if state["tail"] is not None and gate is True:
        raise ValueError("attempt to open a third block")
    return (*BASE, 512) if gate is True or usable else BASE


def audit_decision(row, issues, stats, replay=None):
    index = row["index"]
    state = row["state"]
    want = expected_offers(state)
    if state["open_legal"] is None:
        issues.append(f"decision {index}: formal gate may not be unknown")
    if "gate_evidence" in row:
        evidence = row["gate_evidence"]
        signal = evidence["signal"]
        if signal is not None:
            ratio = signal["numerator"]/max(1, signal["denominator"])
            if abs(signal["ratio"]-ratio) > 1e-12:
                issues.append(f"decision {index}: gate ratio disagrees with observed accepts")
        else:
            ratio = 0.0
        allowed = ratio >= .8 and evidence["no_accepted_eos"] and evidence["room_for_successor"]
        if allowed != state["open_legal"]:
            issues.append(f"decision {index}: EOS, capacity or threshold gate inverted")
    tape = row.get("block_tape")
    if not isinstance(tape, dict) or not isinstance(tape.get("head"), str):
        issues.append(f"decision {index}: missing lossless head block_tape")
    elif replay is not None:
        for role in ("head", "tail"):
            block = state.get(role)
            if block is None:
                if role in tape:
                    issues.append(f"decision {index}: unexpected {role} tape")
                continue
            if not isinstance(tape.get(role), str):
                issues.append(f"decision {index}: missing {role} tape")
                continue
            try:
                frame = replay.read(tape[role], role)
            except (ValueError, TypeError) as exc:
                issues.append(f"decision {index}: invalid {role} tape: {exc}")
                continue
            start, ids, flags = frame
            valid = block["valid"]
            if start != block["start"] or len(ids) != valid:
                issues.append(f"decision {index}: {role} tape geometry differs from state")
            accepted, dirty, eligible, initialized = flags
            checks = (
                (accepted is not None and bin(accepted).count("1") == valid-block["M"]),
                (dirty is not None and bin(dirty).count("1") == block["D"]),
                (eligible is not None and bin(eligible).count("1") == valid),
                (initialized is not None and bin(initialized).count("1") == valid-block["U"]))
            if not all(checks):
                issues.append(f"decision {index}: {role} tape flags differ from M/U/D")
            if "cold_write_debt_hex" in block and initialized is not None and dirty is not None:
                cold = int(block["cold_write_debt_hex"], 16)
                if (dirty & ~initialized or cold < 0 or cold >> valid or cold & initialized
                        or block["U"]+block["D"]+block["H"] != valid):
                    issues.append(f"decision {index}: {role} physical KV partition is inconsistent")
    if tuple(row["offers"]) != want:
        issues.append(f"decision {index}: offers {row['offers']} != legal {want}")
    if set(row["arms"]) != {str(q) for q in want}:
        issues.append(f"decision {index}: arm keys differ from legal offers")
    if row.get("mother_unchanged") is not True:
        issues.append(f"decision {index}: mother mutation not checked")
    if not valid_bill(row["mother_bill"]):
        issues.append(f"decision {index}: invalid mother bill")
    if row["mother_bill"]["decoder_f"]+row["mother_bill"]["encoder_f"] < 1 or (
            row["mother_bill"]["decoder_q"]+row["mother_bill"]["encoder_q"] < 1):
        issues.append(f"decision {index}: empty mother bill/prefill-only anchor")
    for q in want:
        arm = row["arms"].get(str(q))
        if arm is None:
            continue
        if arm.get("status") != "discarded_after_one_decision" or arm.get("no_suffix") is not True:
            issues.append(f"decision {index} Q{q}: suffix or non-discarded candidate")
        events = arm["events"]
        if not events:
            issues.append(f"decision {index} Q{q}: no physical event")
            continue
        if "cold_write_debt_hex" in state["head"]:
            details = arm.get("details", [])
            raw_growth = (details[-1]["tokens_after"]-details[0]["tokens_before"]) if details else -1
            if type(arm.get("dN")) is not int or not 0 <= arm["dN"] <= raw_growth:
                issues.append(f"decision {index} Q{q}: invalid non-special delivery delta")
        if not valid_bill(arm["work"]) or arm["work"] != event_bill(events):
            issues.append(f"decision {index} Q{q}: work does not match events")
        for e in events:
            if (e.get("decoder_F") != 1 or len(e["positions"]) != e["decoder_Q"]
                    or e["q"] != e["decoder_Q"] or e["offer"] != q):
                issues.append(f"decision {index} Q{q}: inconsistent event geometry")
        physical_q = sum(c["lane_used_rows"] if "lane_used_rows" in c else c["used_rows"]
                         for c in arm["physical_calls"])
        if physical_q != arm["work"]["decoder_q"]:
            issues.append(f"decision {index} Q{q}: physical Q {physical_q} != billed {arm['work']['decoder_q']}")
        for call in arm["physical_calls"]:
            if (call["paid_rows"] != call["batch"]*call["qpad"]
                    or call["used_rows"] != sum(call["widths"])
                    or call["padding_rows"] != call["paid_rows"]-call["used_rows"]):
                issues.append(f"decision {index} Q{q}: inconsistent physical padding")
        if len(arm["details"]) != len(events):
            issues.append(f"decision {index} Q{q}: missing per-event sampled IDs/rows")
        for detail in arm["details"]:
            for part in detail["parts"]:
                if part["phase"] == "sample" and part["sampled"]:
                    if part.get("sampled_ids_before") is None and not part.get("canvas_opened_this_step"):
                        issues.append(f"decision {index} Q{q}: missing sampled IDs")
                if part.get("sampled_ids_after") is not None and len(part["sampled_ids_after"]) != len(part["sampled"]):
                    issues.append(f"decision {index} Q{q}: sampled ID/row length mismatch")
        if state["head"].get("rebuild") and q < 256:
            if (any(e["route"] != "rebuild" for e in events)
                    or arm["work"]["decoder_q"] != 256
                    or any(e.get("sampled_absolute") for e in events)):
                issues.append(f"decision {index} Q{q}: new-epoch small-Q rebuild not fully billed")
        stats["arms"] += 1
        for k in COUNTERS:
            stats[k] += arm["work"][k]
    shared = {}
    for arm in row["arms"].values():
        for call in arm["physical_calls"]:
            if "group_id" not in call:
                issues.append(f"decision {index}: physical call lacks shared group_id")
                continue
            identity = {k: v for k, v in call.items() if k != "lane_used_rows"}
            if call["group_id"] in shared and shared[call["group_id"]] != identity:
                issues.append(f"decision {index}: inconsistent shared group {call['group_id']}")
            shared[call["group_id"]] = identity
    global_q = 0
    for call in shared.values():
        if (call["used_rows"] != sum(call["widths"])
                or call["paid_rows"] != call["batch"]*call["qpad"]
                or call["padding_rows"] != call["paid_rows"]-call["used_rows"]):
            issues.append(f"decision {index}: invalid shared physical geometry")
        global_q += call["used_rows"]
    if global_q != sum(arm["work"]["decoder_q"] for arm in row["arms"].values()):
        issues.append(f"decision {index}: shared physical Q differs from logical arm Q")
    stats["shared_calls"] += len(shared)
    stats["physical_paid_rows"] += sum(c["paid_rows"] for c in shared.values())
    stats["physical_used_rows"] += global_q
    stats["decisions"] += 1


def audit_path(path, expected_task, expected_path, issues, *, manifest_identity=None, manifest_task=None):
    rows = load_jsonl(path)
    if not rows or rows[0].get("kind") != "header":
        issues.append(f"{path}: missing header")
        return None
    header = rows[0]
    if manifest_identity is not None and header.get("identity") != manifest_identity:
        issues.append(f"{path}: file header identity differs from shard manifest")
        return None
    if manifest_task is not None and any(
            k not in manifest_task or header.get("task", {}).get(k) != manifest_task[k]
            for k in ("index", "dataset", "task_id", "seed")):
        issues.append(f"{path}: file task identity differs from shard manifest")
        return None
    if (header["path"] != expected_path or header["task"]["index"] != expected_task
            or header["cap"] != 1024 or type(header.get("mask_id")) is not int
            or header["mask_id"] < 0):
        issues.append(f"{path}: header identity/cap mismatch")
    replay = BlockReplay(header.get("mask_id", 0))
    decisions = [r for r in rows[1:] if r.get("kind") == "decision"]
    terminals = [r for r in rows if r.get("kind") == "terminal"]
    if len(terminals) != 1:
        issues.append(f"{path}: expected one terminal, got {len(terminals)}")
        return None
    if [d["index"] for d in decisions] != list(range(len(decisions))):
        issues.append(f"{path}: non-contiguous decisions")
    stats = dict(decisions=0, arms=0, decoder_f=0, encoder_f=0, decoder_q=0, encoder_q=0, m2t=0, t2t=0,
                 shared_calls=0, physical_paid_rows=0, physical_used_rows=0)
    for d in decisions:
        try:
            audit_decision(d, issues, stats, replay)
        except (KeyError, TypeError, ValueError) as exc:
            issues.append(f"{path} decision {d.get('index')}: {exc}")
    terminal = terminals[0]
    if terminal["decisions"] != len(decisions):
        issues.append(f"{path}: terminal decision count mismatch")
    if terminal["reason"] not in ("eos", "cap") or not valid_bill(terminal["mother_bill"]):
        issues.append(f"{path}: invalid terminal reason/bill")
    if decisions and "cold_write_debt_hex" in decisions[0]["state"]["head"]:
        fields = {k: sum(r["mother_bill"][k] for r in decisions) for k in COUNTERS}
        if any(fields[k] > terminal["mother_bill"][k] for k in fields):
            issues.append(f"{path}: terminal bill smaller than work already charged at anchors")
        if expected_path == "uniform" and terminal["mother_bill"]["decoder_f"] <= fields["decoder_f"]:
            issues.append(f"{path}: terminal uniform decode is missing from total")
    if terminal["output_ids_sha256"] != digest(terminal["output_ids"]):
        issues.append(f"{path}: output digest mismatch")
    stats.update(reason=terminal["reason"], output_tokens=terminal["final_non_special"],
                 score=terminal["score"], mother_bill=terminal["mother_bill"])
    return stats


def bind_replacement(seen, primary_manifest, replacement_dir, ids):
    """Replace assignments, never files. An old output must be quarantined first."""
    addition = json.loads((replacement_dir/"manifest.json").read_text())
    a, b = primary_manifest["identity"], addition["identity"]
    location = {"hostname", "pid", "gpu", "gpu_uuid", "worker"}
    required = {"source_sha256", "backend_sha256", "checkpoint_manifest_sha256", "samples_sha256",
                "model", "torch", "cap", "paths"}
    if (not required <= a.keys() or not all(a[k] for k in required)
            or {k: v for k, v in a.items() if k not in location} !=
               {k: v for k, v in b.items() if k not in location}
            or addition["cap"] != primary_manifest["cap"] or addition["paths"] != primary_manifest["paths"]):
        raise ValueError("replacement protocol or code identity differs")
    tasks = addition["tasks"]
    if not ids or len(tasks) != len(ids) or {t["index"] for t in tasks} != ids:
        raise ValueError("replacement task assignment differs from requested IDs")
    updates = {}
    for task in tasks:
        for path in addition["paths"]:
            key = (task["index"], path)
            if key not in seen or seen[key][2] != task:
                raise ValueError(f"replacement question/seed differs: {key}")
            original = seen[key][0]
            if original.exists() or original.is_symlink():
                raise ValueError(f"primary still contains a replacement receipt: {key}")
            updates[key] = (replacement_dir/"paths"/original.name, b, task)
    seen.update(updates)
    return addition


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--expect-tasks", type=int, default=90)
    p.add_argument("--allow-partial", action="store_true")
    p.add_argument("--output", type=Path, help="write the audit outside the raw shard if desired")
    p.add_argument("--replacement-root", type=Path, help="separate raw shard for a registered subset")
    p.add_argument("--replace-tasks", type=int, nargs="+", help="exact task IDs assigned to the replacement")
    a = p.parse_args()
    if bool(a.replacement_root) != bool(a.replace_tasks):
        p.error("provide both --replacement-root and --replace-tasks")
    issues, manifests = [], sorted(a.root.rglob("manifest.json"))
    if not manifests:
        raise SystemExit("no manifests")
    expected, seen, all_closed = set(), {}, True
    for mp in manifests:
        m = json.loads(mp.read_text())
        if not isinstance(m.get("identity"), dict) or not m["identity"]:
            issues.append(f"{mp}: missing shard identity")
            continue
        if m.get("complete") is not True or m.get("failures"):
            all_closed = False
            if not a.allow_partial:
                issues.append(f"{mp}: shard did not close successfully")
        for task in m["tasks"]:
            for path in m["paths"]:
                key = (task["index"], path)
                if key in expected:
                    issues.append(f"duplicate assignment: {key}")
                expected.add(key)
                seen[key] = (mp.parent/"paths"/f"task-{task['index']:03d}-{path}.jsonl", m["identity"], task)
    if a.replacement_root:
        if (len(manifests) != 1 or a.replacement_root.resolve() == manifests[0].parent.resolve()
                or len(a.replace_tasks) != len(set(a.replace_tasks))):
            p.error("replacement requires one distinct primary shard and unique task IDs")
        try:
            addition = bind_replacement(seen, m, a.replacement_root, set(a.replace_tasks))
        except (KeyError, ValueError, OSError, TypeError) as exc:
            p.error(f"cannot combine shards: {exc}")
        if addition.get("complete") is not True or addition.get("failures"):
            all_closed = False
            if not a.allow_partial:
                issues.append("replacement shard did not close successfully")
    if len({i for i, _ in expected}) != a.expect_tasks:
        issues.append(f"expected {a.expect_tasks} tasks, got {len({i for i, _ in expected})}")
    complete, per_path = set(), {}
    for key in sorted(expected):
        path, ident, task = seen[key]
        if not path.exists():
            if not a.allow_partial:
                issues.append(f"missing path file: {path}")
            continue
        before = len(issues)
        stats = audit_path(path, key[0], key[1], issues, manifest_identity=ident, manifest_task=task)
        if stats is not None and len(issues) == before:
            complete.add(key)
            per_path.setdefault(key[1], []).append(stats)
    if not a.allow_partial and complete != expected:
        issues.append(f"incomplete paths: {sorted(expected-complete)[:20]}")
    summary = dict(
        schema="response90-gemma-audit-v1", root=str(a.root), generated_at=time.time(),
        expected_tasks=a.expect_tasks, expected_groups=len(expected),
        complete_groups=len(complete), qualified=not issues and all_closed and complete == expected,
        valid_present=not issues, issues=issues,
        per_path={})
    if a.replacement_root:
        summary.update(replacement_root=str(a.replacement_root), replacement_tasks=sorted(a.replace_tasks))
    for path in sorted(PATHS):
        rows = per_path.get(path, [])
        summary["per_path"][path] = dict(
            groups=len(rows), decisions=sum(r["decisions"] for r in rows),
            arms=sum(r["arms"] for r in rows),
            decoder_f=sum(r["decoder_f"] for r in rows),
            encoder_f=sum(r["encoder_f"] for r in rows),
            decoder_q=sum(r["decoder_q"] for r in rows),
            encoder_q=sum(r["encoder_q"] for r in rows),
            shared_calls=sum(r["shared_calls"] for r in rows),
            physical_paid_rows=sum(r["physical_paid_rows"] for r in rows),
            physical_used_rows=sum(r["physical_used_rows"] for r in rows),
            eos=sum(r["reason"] == "eos" for r in rows),
            cap=sum(r["reason"] == "cap" for r in rows),
            correct=sum(r["score"] for r in rows))
    out = a.output if a.output is not None else a.root/"audit-summary.json"
    out.write_text(json.dumps(summary, ensure_ascii=True, sort_keys=True, indent=2)+"\n")
    print(json.dumps(summary, ensure_ascii=True, sort_keys=True))
    if issues:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
