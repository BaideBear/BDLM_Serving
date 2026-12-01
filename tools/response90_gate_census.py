"""Count legacy sparse-context gates separately from measured full-context flips."""
import argparse
from collections import Counter
import json
from pathlib import Path


def census(root):
    counts = Counter()
    sources = []
    for path in sorted(root.glob("[0-9][0-9].jsonl")):
        local = Counter()
        with path.open("rb") as f:
            header = json.loads(next(f))
            if (header["kind"], header["path"], header["index"], header["link_test"]) != (
                    "start", "uniform", int(path.stem), False):
                raise ValueError(f"{path.name}: unexpected header")
            done = False
            for line in f:
                r = json.loads(line)
                if r["kind"] == "end":
                    done = r["done"] and not r["link_test"]
                    break
                if r["kind"] != "decision" or r.get("terminal") or r.get("skip"):
                    continue
                st, g = r["state"], r.get("gate") or {}
                if not st["succ_openable"] or not g.get("den"):
                    continue
                head = st["head"]["start"]
                expect = list(range(max(head, header["prompt_rows"]),
                                    min(head+32, header["prompt_rows"]+header["cap"])))
                if (g.get("source") == "mother" and g.get("complete")
                        and r["mother"]["selected_rows"] != expect):
                    local["uncertified_sparse"] += 1
                    local["offered" if 64 in r["menu"] else "not_offered"] += 1
                if g.get("context") == "full_reference":
                    sparse, full = g["mother_fired"], g["fired"]
                    if type(full) is not bool or (sparse is not None and type(sparse) is not bool):
                        raise ValueError(f"{path.name}: invalid gate verdict")
                    if sparse is None:
                        local["reference_only"] += 1
                    else:
                        local["paired_sparse"] += 1
                        local["measured_flips"] += sparse != full
                        local["sparse_allow_full_deny"] += sparse and not full
                        local["sparse_deny_full_allow"] += not sparse and full
                        local["both_allow"] += sparse and full
                        local["both_deny"] += not sparse and not full
            if not done:
                continue
        if local["uncertified_sparse"]:
            sources.append(header["index"])
        counts.update(local)
        counts["archived_paths"] += 1
        counts["paths_with_flips"] += bool(local["measured_flips"])
    return dict(counts=counts, task_indices_with_uncertified_sparse=sources,
                scope="full five-budget menu only; a different projection is not a measured gate flip")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    result = census(p.parse_args().root)
    print(json.dumps(result, sort_keys=True))
    raise SystemExit(int(not result["counts"]["archived_paths"]))
