"""Compare native or uniform mothers, not their treatments, across archived runs."""
import argparse
from collections import Counter
from itertools import zip_longest
import json
from pathlib import Path

from experiments.t2t.serving_slots.response90.block_tape import BlockReplay


def fields(row, keys):
    return tuple(row[k] for k in keys.split())


def frames(path, index, mother="native"):
    with path.open("rb") as stream:
        h = json.loads(next(stream, b"{}"))
        if fields(h, "kind index path link_test") != ("start", index, mother, False):
            raise ValueError("not a formal receipt for this mother and index")
        yield {"identity": fields(h, "path index task_id dataset seed cap prompt_rows input_sha256 mask_id")}
        replay = BlockReplay(h["mask_id"])
        n = f = q = 0
        terminal = False
        for line in stream:
            r = json.loads(line)
            if fields(r, "index path") != (index, mother):
                raise ValueError("foreign row")
            if r["kind"] == "end":
                if (not terminal or not r["done"] or r["link_test"]
                        or fields(r, "decisions F Q") != (n, f, q)
                        or not (r["eos"] or r["gen_len"] == h["cap"])
                        or stream.read(1)):
                    raise ValueError("invalid or nonfinal footer")
                yield {"endpoint": fields(r, "output_sha256 N eos gen_len tokens score"),
                       "bill": fields(r, "F Q decisions")}
                return
            if terminal or fields(r, "kind decision") != ("decision", n) or r.get("skip"):
                raise ValueError("unexpected decision sequence")
            m = r["mother"]
            frame = {"bill": fields(m, "F Q phase")}
            if mother == "uniform":
                frame["mother_action"] = (r["offer"], fields(m, "offer selected_rows sampled "
                    "updates roles dN m2t t2t dirty_after retired promoted done"))
            n += 1
            f += m["F"]
            q += m["Q"]
            terminal = r.get("terminal", False)
            if not terminal:
                if mother == "native":
                    frame["state"] = (r["state"], r["action"], r["post_steps"], m["post_steps"])
                else:
                    frame["state"] = {k: v for k, v in r["state"].items() if k != "gate"}
                frame["tape"] = {role: replay.read(packet, role)
                                 for role, packet in r["block_tape"].items()}
                if "head" not in frame["tape"]:
                    raise ValueError("missing active head")
            yield frame
    raise ValueError("missing footer")


def check(reference, repair, expected=90, mother="native"):
    if reference.resolve() == repair.resolve() or not reference.is_dir():
        raise ValueError("specify distinct reference and repair directories")
    matched = anchors = 0
    missing = {"reference": [], "repair": []}
    issues = []
    for i in range(expected):
        a, b = (d / f"{i:02d}.jsonl" for d in (reference, repair))
        if not a.is_file():
            missing["reference"].append(i)
        if not b.is_file():
            missing["repair"].append(i)
        if not (a.is_file() and b.is_file()):
            continue
        counts = Counter()
        first = {}
        local_anchors = 0
        try:
            if a.samefile(b):
                raise ValueError("same underlying receipt")
            for seq, (old, new) in enumerate(zip_longest(frames(a, i, mother), frames(b, i, mother))):
                if old is not None and new is not None and "tape" in old and "tape" in new:
                    local_anchors += 1
                diffs = (["length"] if old is None or new is None else
                         [k for k in old.keys() | new.keys() if old.get(k) != new.get(k)])
                for k in diffs:
                    counts[k] += 1
                    first.setdefault(k, seq)
        except (OSError, KeyError, TypeError, ValueError) as exc:
            issues.append({"index": i, "error": str(exc)})
            continue
        if counts:
            issues.append({"index": i, "differing_records": counts, "first_record": first})
        else:
            matched += 1
            anchors += local_anchors
    return dict(mother=mother, expected=expected, matched=matched, matched_anchors=anchors,
                missing=missing, issues=issues)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("repair", type=Path)
    parser.add_argument("--mother", choices=("native", "uniform"), default="native")
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    report = check(args.reference, args.repair, mother=args.mother)
    print(json.dumps(report, sort_keys=True))
    raise SystemExit(int(bool(report["issues"] or report["missing"]["reference"])
                         or not report["matched"]
                         or (args.require_complete and report["matched"] != 90)))
