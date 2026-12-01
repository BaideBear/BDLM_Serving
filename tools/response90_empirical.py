"""Paired one-decision responses on the two sealed response90 archives. No fitting."""
import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys

from tools import response90_summary as summary
from tools.response90_support import cell


SEALED = {
    "llada21": "a1be30886931a6623ff9fbc6af80194a7d3c2bd221c0af28b7d4fb566e35a8c1",
    "gemma": "3d6e5adfd256f298448cf16a39f15feb2273e1f3ce843671e217a0197a9ccf9c",
}
REPORTS = {
    "llada21": "51aefeab991ccf657a2c4936aaa14e3f4fba0b640ecc0d4a3c4ee2376be4f5e1",
    "gemma": "37f20fb1a73ee5d7f8b746c1a006761ea0baf29f033dcb208e6f673ed5026089",
}


def stage(model, row, prompt):
    width = summary.BASE[model][-1]
    mode, _, _ = cell(model, row, prompt, summary.CAPS[model])
    state = row["state"]
    h = state["head"] if isinstance(state["head"], dict) else state
    # Physical B, not the current action width. No post-action fields.
    phase = ("no_masks" if not h["M"] else "unbuilt" if h["U"] else
             "tail" if 4*h["M"] <= width else "rolling")
    return mode, phase


def record(acc, i, values):
    last = None
    for q, v in sorted(values.items()):
        n = v["dN"]
        f = v["decoder_f"] + (v["encoder_f"] or 0)
        if type(n) is not int or n < 0 or f <= 0:
            raise ValueError("missing branch delivery or generation forward")
        x = acc[q][i]
        x.update(dict(anchors=1, rate=n/f, delivered=n, forwards=f, decoder_q=v["decoder_q"],
                      m2t=v["m2t"], t2t=v["t2t"]))
        if last is not None:
            old_n, old_f = last
            diff = n*old_f-old_n*f
            x["up" if diff > 0 else "down" if diff < 0 else "tie"] += 1
        last = n, f


def reduce_group(acc):
    rows = []
    reference = None
    for q, cases in sorted(acc.items()):
        support = {i: x["anchors"] for i, x in cases.items()}
        if reference is not None and reference != support:
            raise ValueError("unpaired curve")
        reference = support
        c = Counter()
        for x in cases.values():
            c.update(x)
        rows.append(dict(q=q, questions=len(cases), anchors=c["anchors"],
                         question_mean=sum(x["rate"]/x["anchors"] for x in cases.values())/len(cases),
                         anchor_mean=c["rate"]/c["anchors"], delivered=c["delivered"],
                         forwards=c["forwards"], decoder_q=c["decoder_q"], m2t=c["m2t"], t2t=c["t2t"],
                         up=c["up"], tie=c["tie"], down=c["down"]))
    if any(r["anchors"] != rows[0]["anchors"] or r["questions"] != rows[0]["questions"]
           or (i and r["up"]+r["tie"]+r["down"] != r["anchors"]) for i, r in enumerate(rows)):
        raise ValueError("unpaired curve")
    return rows


def reconcile(model, rows, report):
    """Tie the disjoint mode totals back to every sealed (cohort, mother, Q) bill."""
    for mother, cohorts in report["models"][model]["paths"].items():
        for cohort, ref in cohorts.items():
            for q, arm in ref["by_q"].items():
                part = [r for r in rows if r["phase"] == "all" and r["path"] == mother
                        and r["cohort"] == cohort and r["q"] == int(q)]
                m = arm["metrics"]
                expected = dict(anchors=arm["arms"], delivered=m["dN"]["total"] or 0,
                                forwards=(m["decoder_f"]["total"] or 0)+(m["encoder_f"]["total"] or 0),
                                decoder_q=m["decoder_q"]["total"] or 0,
                                m2t=m["m2t"]["total"] or 0, t2t=m["t2t"]["total"] or 0)
                for key, want in expected.items():
                    if sum(r[key] for r in part) != want:
                        raise ValueError(f"sealed {model}/{cohort}/{mother}/Q{q} {key} mismatch")


def decisions(model, root, manifest, *, with_head_frame=False):
    """Yield fully measured sibling arms. Consume to exhaustion before publishing any result."""
    blob = manifest.read_bytes()
    if sha256(blob).hexdigest() != SEALED[model]:
        raise ValueError("not the sealed final checksum index")
    panel, orig, _, _ = summary.membership()
    seen = set()
    for line in blob.decode().splitlines():
        digest, rel = line.split("  ", 1)
        name = root/rel
        hashed = sha256()
        with name.open("rb") as f:
            raw = next(f)
            hashed.update(raw)
            header = json.loads(raw)
            path = header["path"]
            if path == "flow2":
                path = "flow_w2"
            task = summary.task_key(header.get("task", header))
            i = task[0]
            if task != panel[i] or (i, path) in seen or path not in summary.PATHS:
                raise ValueError("unexpected or duplicate mother")
            seen.add((i, path))
            replay = summary.tape_audit.BlockReplay(header["mask_id"])
            prompt = header.get("prompt_rows")
            for raw in f:
                hashed.update(raw)
                row = json.loads(raw)
                if row["kind"] != "decision" or row.get("terminal") or row.get("skip"):
                    continue
                arms, v = (summary.gemma_decision(row, replay) if model == "gemma"
                           else summary.llada_decision(row, replay, prompt, header["cap"]))
                mode, phase = stage(model, row, prompt)
                menu = summary.BASE[model]
                if mode in ("can_open", "resident"):
                    menu += (2*menu[-1],)
                if tuple(sorted(v)) != menu:
                    raise ValueError("state and measured menu disagree")
                item = (i, task in orig, path, mode, phase, header, row, arms, v)
                yield item + (replay.last["head"],) if with_head_frame else item
        if hashed.hexdigest() != digest:
            raise ValueError(f"changed receipt: {name}")
    if seen != {(i, p) for i in panel for p in summary.PATHS}:
        raise ValueError("incomplete dataset")


def summarize(model, root, manifest):
    groups = defaultdict(lambda: defaultdict(lambda: defaultdict(Counter)))
    for i, orig, path, mode, phase, _, _, _, v in decisions(model, root, manifest):
        for cohort in (("full90", "original30") if orig else ("full90",)):
            for mother in (path, "all"):
                for bucket in (phase, "all"):
                    record(groups[cohort, mother, mode, bucket], i, v)
    for (cohort, path, mode, phase), acc in sorted(groups.items()):
        for row in reduce_group(acc):
            yield dict(model=model, cohort=cohort, path=path, mode=mode, phase=phase, **row)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=SEALED)
    p.add_argument("root", type=Path, help="base for relative paths in the checksum index")
    p.add_argument("manifest", type=Path)
    a = p.parse_args()
    rows = list(summarize(a.model, a.root, a.manifest))
    report = a.manifest.with_suffix(".json").read_bytes()
    if sha256(report).hexdigest() != REPORTS[a.model]:
        raise ValueError("not the sealed final accounting report")
    reconcile(a.model, rows, json.loads(report))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
