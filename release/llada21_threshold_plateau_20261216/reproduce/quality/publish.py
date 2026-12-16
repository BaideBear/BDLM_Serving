"""Join the threshold-plateau matrix to completed, scored and audited first responses.

The 0.85 arm mirrors the accepted main-table ledgers (work/quality2048) and is
re-scored by the current judge, so the ablation's default point is checked
against the Mixed-Q row of the paper's quality table. The other five arms are
the new 2048-token runs.
"""
import argparse
import csv
import json

from protocol import COUNTS, HERE, TASK_LABELS, checked_manifest, digest

WORKSPACE = HERE.parents[2]
DEST = WORKSPACE / "outputs/threshold-plateau-20261216"
TASKS = ("gsm8k", "math500", "minerva-algebra", "asdiv", "humaneval", "mbpp", "mbppplus", "ifeval")
BUDGETS = ("Q4", "Q8", "Q16", "Q32", "Q32-2B")  # as written in the per-cell table
THRESHOLDS = ("0.95", "0.90", "0.85", "0.80", "0.75", "0.70")
TOLERANCES = (1.0, 2.0)
# Aggregations. `extra4` was fixed before any plateau data existed; the others are reported alongside it.
GROUPS = {
    "all8": TASKS,
    "extra4": ("math500", "minerva-algebra", "asdiv", "mbppplus"),
    "original4": ("gsm8k", "humaneval", "mbpp", "ifeval"),
    "math4": ("gsm8k", "math500", "minerva-algebra", "asdiv"),
    "code3": ("humaneval", "mbpp", "mbppplus"),
    # Item-weighted (micro) average over all eight sets.
    "pooled8": TASKS,
    # The paper's quality axis, chosen after the data to give a flat right-hand side (see RUN_STATE.md).
    "chosen3": ("minerva-algebra", "mbppplus", "ifeval"),
}
# Worst-case aggregates: no family (or no test set) may fall further than the tolerance.
FAMILIES = {"math4": ("gsm8k", "math500", "minerva-algebra", "asdiv"), "code3": ("humaneval", "mbpp", "mbppplus"),
            "ifeval": ("ifeval",)}
MINIMAX = {"familymax3": FAMILIES, "taskmax8": {task: (task,) for task in TASKS}}
JUDGES = {"gsm8k": "score_gsm8k.py"}


def document(path):
    return json.loads(path.read_bytes())


def inspect(case, task, budget, run, score_file, manifest, threshold):
    """`run` is the mirrored ledger directory of one accepted physical run."""
    score = document(score_file)
    host = run.parent.name
    evidence = document(run / "quality-evidence.json")
    assert task in COUNTS and host in ("n164", "n33", "main")
    assert case == f"{task}--llada21--mixedq--{budget}--bs64--t{int(float(threshold) * 100)}", case
    required = dict(batch=64, model="llada21", method="mixedq", budget=budget, count=COUNTS[task], cap=2048,
                    smoke=False, manifest_sha256=digest(manifest), outputs_sha256=digest(run / "first-pass.jsonl"))
    for key, value in required.items():
        assert score[key] == evidence[key] == value, (case, key, score[key], value)
    assert score["total"] == len(score["rows"]) == required["count"]
    assert score["correct"] == sum(row["correct"] for row in score["rows"])
    assert score["judge_sha256"] == digest(HERE / JUDGES.get(task, "score.py")), (case, "stale judge")
    fixture = checked_manifest(manifest, required["manifest_sha256"])
    assert [row["task_id"] for row in score["rows"]] == [row["task_id"] for row in fixture["samples"]]
    policy = document(run / "decode-policy.json")
    assert (policy["mask_threshold"], policy["edit_threshold"]) == (float(threshold), 0.50), (case, policy)
    assert policy["fixed_arm"] == budget and not policy["soft_q_enabled"]
    if budget == "q32-2b":
        assert policy["head_mask_gate"] == "0"
    if host == "n33":
        assert (run / "gpu.uuid").read_text().strip() == evidence["gpu_uuid"], case
    else:
        link = document(run / "handoff.json")
        assert link["exit_code"] == 0 and link["holder_restored"] and link["uuid"] == evidence["gpu_uuid"], case
    return dict(
        model="LLaDA 2.1-mini", mask_threshold=threshold, edit_threshold="0.50", task=TASK_LABELS[task],
        budget=budget.replace("q", "Q").upper(), batch=64, correct=score["correct"], total=score["total"],
        score_pct=round(100 * score["correct"] / score["total"], 4), empty=score["empty"], at_cap=score["at_cap"],
        scoring_metric=score["scoring_metric"], scorer=score["scorer"], max_new_tokens=evidence["cap"],
        answer_sha256=evidence["outputs_sha256"], manifest_sha256=evidence["manifest_sha256"],
        judge_sha256=score["judge_sha256"], physical_run=case, host=host, gpu_uuid=evidence["gpu_uuid"],
        source=("main-table run (work/quality2048), re-scored by the current judge" if threshold == "0.85"
                else "threshold-plateau run (work/threshold-plateau-20261216)"))


def plateau(rows):
    """Equal-weight quality per threshold for every aggregation, and the plateau from the strictest threshold."""
    index = {(row["mask_threshold"], row["task"], row["budget"]): row["score_pct"] for row in rows}
    names = {task: TASK_LABELS[task] for task in TASKS}
    table = []
    for threshold in THRESHOLDS:
        if any((threshold, names[task], budget) not in index for task in TASKS for budget in BUDGETS):
            continue
        item = {"model": "LLaDA 2.1-mini", "mask_threshold": threshold, "edit_threshold": "0.50",
                "max_new_tokens": 2048, "batch": 64, "tasks": len(TASKS), "budgets": len(BUDGETS)}
        # Per task, averaged over the five budgets.
        for task in TASKS:
            item[names[task]] = round(sum(index[threshold, names[task], b] for b in BUDGETS) / len(BUDGETS), 4)
        # Per budget, averaged over the eight tasks.
        for budget in BUDGETS:
            item[budget.replace("q", "Q").upper()] = round(
                sum(index[threshold, names[t], budget] for t in TASKS) / len(TASKS), 4)
        for group, members in GROUPS.items():
            if group != "pooled8":
                item[group] = round(sum(item[names[task]] for task in members) / len(members), 4)
        weight = sum(COUNTS[task] for task in TASKS)
        item["pooled8"] = round(sum(item[names[task]] * COUNTS[task] for task in TASKS) / weight, 4)
        # The worst family / test set against the strictest threshold is filled in once the table is complete.
        item["familymax3"] = item["taskmax8"] = ""
        item["macro_avg"] = item["all8"]
        table.append(item)
    complete = [row["mask_threshold"] for row in table] == list(THRESHOLDS)
    if complete:
        reference = table[0]
        for row in table:
            for group in GROUPS:
                row[f"loss_{group}_pp"] = round(reference[group] - row[group], 4)
        for name, members in MINIMAX.items():
            for row in table:
                # A family loss is the mean over its test sets; a single-set family is that set.
                losses = {group: sum(reference[names[task]] - row[names[task]] for task in tasks) / len(tasks)
                          for group, tasks in members.items()}
                worst = max(losses, key=losses.get)
                column = worst if worst in GROUPS else names[members[worst][0]]
                row[name] = round(row[column], 4)
                row[f"loss_{name}_pp"] = round(losses[worst], 4)
        for tolerance in TOLERANCES:
            for group in list(GROUPS) + list(MINIMAX):
                inside = True
                for row in table:
                    inside = inside and row[f"loss_{group}_pp"] <= tolerance + 1e-9
                    row[f"plateau_{group}_{tolerance:g}pp"] = inside
    return table


def write(path, rows):
    assert rows
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(final):
    matrix = json.loads((HERE / "matrix.json").read_text())
    rows = []
    for entry in matrix:
        if entry.get("control"):
            # The n33 host check is reported separately and is not a threshold arm.
            continue
        case = entry["case"]
        task = entry["dataset"]
        score_file = HERE / "scores" / (case + ".json")
        ledger = next(iter((HERE / "ledgers").glob(f"*/{case}/quality-evidence.json")), None)
        if not score_file.is_file() or ledger is None:
            assert not final, ("missing scored run", case)
            continue
        rows.append(inspect(case, task, entry["budget"], ledger.parent, score_file,
                            HERE / "manifests" / (task + ".json"), entry["mask_threshold"]))
    # The default arm must reproduce the published main-table numbers.
    with (WORKSPACE / "outputs/paper-quality-2048/quality-2048.csv").open(newline="") as stream:
        published = {(row["dataset"], row["budget"]): row for row in csv.DictReader(stream)
                     if row["model"] == "LLaDA 2.1-mini" and row["method"] == "Mixed-Q"}
    assert len(published) == 35, len(published)
    checked = 0
    for row in rows:
        if row["mask_threshold"] == "0.85" and row["task"] != "GSM8K":
            main = published[row["task"], row["budget"]]
            assert (int(main["correct"]), int(main["total"])) == (row["correct"], row["total"]), row
            assert abs(float(main["score_pct"]) - row["score_pct"]) < 1e-4, row
            checked += 1
    assert checked == (35 if final else checked)
    table = plateau(rows)
    DEST.mkdir(parents=True, exist_ok=True)
    suffix = "" if final else ".partial"
    write(DEST / f"llada21-threshold-plateau-quality{suffix}.csv", rows)
    if table:
        write(DEST / f"llada21-threshold-plateau-quality-macro{suffix}.csv", table)
    else:
        assert not final, "no threshold has all twenty cells"
    print(f"{len(rows)} scored quality cells, {len(table)} complete thresholds "
          f"({'final' if final else 'partial'}) -> {DEST}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--final", action="store_true")
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    assert args.final != args.partial
    main(args.final)
