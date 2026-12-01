"""Summarize verified on-policy Gemma pairs without exporting answers or trajectories."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
from statistics import mean


def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def fold(rows):
    if not rows:
        return {}
    q = sum(r["mother_bill"]["decoder_q"] for r in rows)
    n = sum(r["final_non_special"] for r in rows)
    return dict(questions=len(rows), correct=sum(r["score"] for r in rows), N=n,
                macro_TPF=mean(tpf(r) for r in rows), TE=n/q, terminal=dict(Counter(r["reason"] for r in rows)),
                **{k: sum(r["mother_bill"][k] for r in rows)
                   for k in ("decoder_f", "encoder_f", "decoder_q", "encoder_q")})


def tpf(r):
    return r["final_non_special"] / (r["mother_bill"]["decoder_f"] + r["mother_bill"]["encoder_f"])


def compare(rows):
    signs = {k: Counter() for k in ("score", "TPF", "decoder_q")}
    direct = remainder = triggered = same = 0
    for r in rows:
        a, b = (r["arms"][k] for k in ("joint", "cap_m0"))
        i = r["common_steps"]
        same += a["output_ids_sha256"] == b["output_ids_sha256"]
        if i < len(a["steps"]):
            triggered += 1
            direct += b["steps"][i]["decoder_q"] - a["steps"][i]["decoder_q"]
            remainder += (sum(s["decoder_q"] for s in b["steps"][i+1:])
                          - sum(s["decoder_q"] for s in a["steps"][i+1:]))
        for k, d in (("score", int(b["score"])-int(a["score"])), ("TPF", tpf(b)-tpf(a)),
                     ("decoder_q", b["mother_bill"]["decoder_q"]-a["mother_bill"]["decoder_q"])):
            signs[k]["higher" if d > 0 else "lower" if d < 0 else "equal"] += 1
    net = sum(r["arms"]["cap_m0"]["mother_bill"]["decoder_q"] -
              r["arms"]["joint"]["mother_bill"]["decoder_q"] for r in rows)
    if net != direct + remainder:
        raise ValueError("First intervention and later Q do not reconcile")
    return dict(triggered=triggered, identical_final_ids=same, pair_signs=signs,
                first_intervention_delta_Q=direct, later_delta_Q=remainder, total_delta_Q=net)


def run(roots, native_manifest):
    paired, versions, receipt_hashes = {}, set(), {}
    for root in roots:
        meta = json.loads((root/"manifest.json").read_text())
        if not meta["complete"] or meta["cap"] != 1024 or meta["schema"] != "gemma-m0-pair-v1":
            raise ValueError("Wrong or incomplete shard")
        versions.add((meta["source_manifest_sha256"], meta["samples_sha256"]))
        for i in meta["tasks"]:
            path = root/f"pair-{i:02d}.json"
            r = json.loads(path.read_text())
            if i in paired or r["index"] != i or meta["gpu"] != r["gpu"]:
                raise ValueError("Duplicate or wrong case")
            paired[i], receipt_hashes[i] = r, digest(path)
    if set(paired) != set(range(90)) or len(versions) != 1:
        raise ValueError("Not the full registered cohort")
    originals = {"native": {}, "flow_w2": {}}
    for line in native_manifest.read_text().splitlines():
        want, rel = line.split()
        f = native_manifest.parent.parent/rel
        m = re.fullmatch(r"task-(\d{3})-(native|flow_w2)\.jsonl", f.name)
        if not m:
            continue
        i, name = int(m[1]), m[2]
        if digest(f) != want or i in originals[name]:
            raise ValueError("Duplicate or unverified native receipt")
        with f.open() as src:
            header = json.loads(next(src))
            for last in src:
                pass
        row = json.loads(last)
        if (row["path"] != name or not row["terminal"]
                or any(header["task"][k] != paired[i][k] for k in ("index", "task_id", "dataset", "seed"))):
            raise ValueError("Mismatched reference")
        originals[name][i] = row
    if any(set(v) != set(paired) for v in originals.values()):
        raise ValueError("Incomplete reference")
    sections = {}
    for name, ids in (("full90", range(90)), ("original30", range(30)), ("new60", range(30, 90))):
        rows = [paired[i] for i in ids]
        sections[name] = dict(
            arms={**{k: fold([r["arms"][k] for r in rows]) for k in ("joint", "cap_m0")},
                  **{k: fold([v[i] for i in ids]) for k, v in originals.items()}},
            comparison=compare(rows))
    return dict(schema="gemma-m0-comparison-v1", sections=sections,
                source_and_samples=list(versions)[0], reference_manifest=digest(native_manifest),
                paired_receipts=receipt_hashes)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, action="append", required=True)
    p.add_argument("--reference-manifest", type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(run(a.root, a.reference_manifest), sort_keys=True, indent=2))
