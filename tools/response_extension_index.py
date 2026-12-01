"""Audit extension receipts and join them to verified frozen90 history."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

from bdlm_serving.evaluation import frozen90, response_extension
from tools import response90_summary as summary


def inspect(model, path, partition, panel, sample_sha):
    with path.open("rb") as f:
        header = json.loads(next(f))
        last = next(f)
        for last in f:
            pass
        terminal = json.loads(last)
    g = model == "gemma"
    task = summary.task_key(header["task"] if g else header)
    index = task[0]
    mother = "flow_w2" if header["path"] == "flow2" else header["path"]
    summary.need(task == panel[index] and mother in summary.PATHS, "wrong_question_or_path")
    identity = None
    if g:
        shard = json.loads((path.parent.parent / "manifest.json").read_text())
        identity = shard["identity"]
        summary.need(shard["complete"] is True and identity == header["identity"]
                     and identity["samples_sha256"] == sample_sha and mother in shard["paths"]
                     and task in map(summary.task_key, shard["tasks"]), "wrong_gemma_shard")
        if partition == "extension90":
            summary.need(identity["cohort"] == partition, "wrong_gemma_cohort")
            if index in (90, 120) and mother != "uniform":
                summary.need(terminal["stock_replay"]["match"] is True, "missing_stock_replay")
    elif partition == "extension90":
        summary.need(header["samples_sha256"] == sample_sha, "wrong_llada_cohort")
        summary.need(terminal["output_sha256"] == sha256(
            str(terminal["output_ids"]).encode()).hexdigest(), "wrong_llada_output_hash")
    stats = summary.profile(model, mother, path, task, identity)
    info = dict(index=index, path=mother, cohort=partition, dataset=task[1], task_id=task[2],
                seed=task[3], file=str(path), sha256=stats["digest"], reason=stats["reason"],
                states=stats["counts"]["states"], legal_arms=stats["counts"]["arms"],
                correct=stats["terminal"]["correct"], wall_s=stats["path_wall_s"])
    summary.need(not stats["counts"]["skipped_decision_rows"], "skipped_decision")
    return info, stats


def inventory(a):
    extension, _ = summary.read(response_extension.MANIFEST)
    original, _ = summary.read(frozen90.MANIFEST)
    panels = {
        "extension90": {t["index"]: summary.task_key(t) for t in extension["samples"]},
        "frozen90": {t["index"]: summary.task_key(t) for t in original["samples"]},
    }
    summary.need(extension["original90_sha256"] == original["samples_sha256"], "old_panel_changed")
    roots = list(sorted({p.resolve() for root in a.new_root for p in root.rglob("*.jsonl")}))
    entries = [(p, "extension90", None) for p in roots]
    if bool(a.history_root) != bool(a.history_checksums):
        raise ValueError("Provide both history root and checksums")
    if a.history_root:
        for line in a.history_checksums.read_text().splitlines():
            digest, name = line.split(maxsplit=1)
            p = (a.history_root / name).resolve()
            if a.history_root.resolve() not in p.parents:
                raise ValueError("History entry escapes its archive root")
            entries.append((p, "frozen90", digest))
    seen, files, buckets = set(), [], defaultdict(Counter)
    for path, cohort, want in entries:
        summary.need(not summary.invalidated(path), "invalidated_receipt")
        sample_hash = (extension if cohort == "extension90" else original)["samples_sha256"]
        row, stats = inspect(a.model, path, cohort, panels[cohort], sample_hash)
        key = row["index"], row["path"]
        summary.need(key not in seen and (want is None or row["sha256"] == want),
                     f"duplicate or SHA-256 mismatch: {path}")
        seen.add(key)
        files.append(row)
        for name in (cohort, row["dataset"], "all"):
            b = buckets[name, row["path"]]
            b.update(paths=1, states=row["states"], arms=row["legal_arms"], correct=row["correct"],
                     output_non_special=stats["terminal"]["output_non_special"],
                     F=stats["generation_f"], **{row["reason"]: 1})
            for q, vals in stats["by_q"].items():
                b.update({f"q{q}_arms": vals["arms"], f"q{q}_m2t": vals["m2t"]})
    required = {int(i) for i in a.expect.split(",")} if a.expect else set(panels["extension90"])
    if a.history_root:
        required.update(panels["frozen90"])
    summary.need(seen == {(i, path) for i in required for path in summary.PATHS},
                 f"path coverage differs: {len(seen)} observed vs {len(required) * 3} required")
    stats = {f"{cohort}/{path}": dict(v) for (cohort, path), v in sorted(buckets.items())}
    return dict(schema="response-extension-index-v1", model=a.model,
                question_count=len(required), path_count=len(files),
                sources={k: v["samples_sha256"] for k, v in (("frozen90", original), ("extension90", extension))},
                rows=sorted(files, key=lambda x: (x["index"], x["path"])), stats=stats)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=summary.CAPS)
    p.add_argument("--new-root", action="append", type=Path, required=True)
    p.add_argument("--history-root", type=Path)
    p.add_argument("--history-checksums", type=Path)
    p.add_argument("--expect", help="comma-separated indices for a pilot-only audit")
    args = p.parse_args()
    print(json.dumps(inventory(args), sort_keys=True, separators=(",", ":")))


if __name__ == "__main__":
    main()
