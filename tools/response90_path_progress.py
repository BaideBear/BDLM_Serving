"""Read compact progress from cluster-side JSONL files without loading answers or traces.

Only count paths with a registered frozen identity, correct cap and terminal
footer. This is a liveness/coverage monitor, not a per-anchor semantic audit.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


CAP = {"gemma": 1024, "llada21": 512}
PATHS = {"native": "native", "uniform": "uniform", "flow2": "flow_w2", "flow_w2": "flow_w2"}
FROZEN_SHA256 = "bc9e457ddebd1eb0062c495f13f31cfc86b18e3cebbd90c3da08674f7ab65aed"


def ends(path):
    with path.open("rb") as stream:
        first = json.loads(stream.readline())
        stream.seek(0, 2)
        size = stream.tell()
        read = max(0, size - 8192)
        while True:
            stream.seek(read)
            tail = stream.read().rstrip(b"\r\n")
            if b"\n" in tail or read == 0:
                break
            read = max(0, read - 65536)
    return first, json.loads(tail.rsplit(b"\n", 1)[-1])


def coverage(model, roots, panel):
    found, errors, incomplete = {}, [], 0
    excluded = set()
    shapes = ("paths/task-*.jsonl",) if model == "gemma" else (
        "native/[0-9][0-9].jsonl", "uniform/[0-9][0-9].jsonl",
        "flow2/[0-9][0-9].jsonl", "flow_w2/[0-9][0-9].jsonl")
    for root in roots:
        if not root.is_dir():
            errors.append(str(root) + ": missing result root")
            continue
        for spec in shapes:
            directory = root / spec.split("/", 1)[0]
            marked = next((p for p in (directory, *directory.parents)
                           if (p/"INVALIDATED.json").is_file()), None)
            if marked is not None:
                excluded.add(str(marked))
                continue
            incomplete += sum(1 for _ in root.glob(spec+".partial"))
            for file in root.glob(spec):
                try:
                    h, end = ends(file)
                    case = h.get("task", h)
                    i = case["index"]
                    name = PATHS[h["path"]]
                    if not (h["kind"] in ("start", "header") and h["cap"] == CAP[model]
                            and type(i) is int and 0 <= i < len(panel)
                            and all(case[k] == panel[i][k] for k in ("index", "task_id", "seed"))):
                        raise ValueError("unexpected identity")
                    if end.get("kind") not in ("terminal", "end"):
                        incomplete += 1
                        continue
                    if h.get("link_test") or end.get("link_test"):
                        raise ValueError("link-test receipt is not formal coverage")
                    if h["kind"] == "start" and end.get("done") is not True:
                        raise ValueError("incomplete terminal footer")
                    if h["kind"] == "header" and (not end.get("terminal") or end.get("reason") not in ("eos", "cap")):
                        raise ValueError("invalid terminal reason")
                    if (name, i) in found:
                        raise ValueError("duplicate terminal receipt")
                    found[name, i] = True
                except (OSError, ValueError, KeyError, TypeError) as e:
                    errors.append(f"{file}: {e}")
    return dict(terminal_files=len(found), expected=3*len(panel),
                per_path=dict(Counter(p for p, _ in found)),
                pending_files=incomplete, excluded_paths=sorted(excluded),
                errors=errors, semantic_audit_required=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--samples", type=Path, required=True)
    for m in CAP:
        p.add_argument("--"+m, type=Path, action="append", default=[])
    args = p.parse_args()
    raw = args.samples.read_bytes()
    if hashlib.sha256(raw).hexdigest() != FROZEN_SHA256:
        p.error("unregistered frozen 90 panel")
    panel = json.loads(raw)["samples"]
    print(json.dumps({m: coverage(m, getattr(args, m), panel) for m in CAP}, sort_keys=True))


if __name__ == "__main__":
    main()
