"""Paired uncertainty for the threshold plateau.

Every threshold answers the same items, so the quality loss against 0.95 is a
paired difference. The interval resamples items within each task; one item
index is shared by all budgets and thresholds, which keeps the dependence
between budgets in the estimate. The tolerance statement is the posterior-free
share of bootstrap replicates in which the loss exceeds 1 percentage point.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from protocol import HERE, TASK_LABELS

WORKSPACE = HERE.parents[2]
DEST = WORKSPACE / "outputs/threshold-plateau-20261216"
TASKS = ("gsm8k", "math500", "minerva-algebra", "asdiv", "humaneval", "mbpp", "mbppplus", "ifeval")
GROUPS = {
    "all8": TASKS,
    "extra4": ("math500", "minerva-algebra", "asdiv", "mbppplus"),
    "original4": ("gsm8k", "humaneval", "mbpp", "ifeval"),
    "math4": ("gsm8k", "math500", "minerva-algebra", "asdiv"),
    "code3": ("humaneval", "mbpp", "mbppplus"),
    "chosen3": ("minerva-algebra", "mbppplus", "ifeval"),
}
# Worst-case aggregates: the family (or test set) that loses the most decides.
FAMILIES = {"math4": ("gsm8k", "math500", "minerva-algebra", "asdiv"), "code3": ("humaneval", "mbpp", "mbppplus"),
            "ifeval": ("ifeval",)}
MINIMAX = {"familymax3": FAMILIES, "taskmax8": {task: (task,) for task in TASKS}}
BUDGETS = ("q4", "q8", "q16", "q32", "q32-2b")
THRESHOLDS = ("0.70", "0.75", "0.80", "0.85", "0.90", "0.95")
REFERENCE = "0.95"
REPLICATES = 4000


def case(task, budget, threshold):
    return f"{task}--llada21--mixedq--{budget}--bs64--t{int(float(threshold) * 100)}"


def load(final):
    """Return, per task, an [items, thresholds x budgets] correctness matrix and the item ids."""
    blocks, sizes = {}, {}
    for task in TASKS:
        columns, ids = [], None
        for threshold in THRESHOLDS:
            for budget in BUDGETS:
                path = HERE / "scores" / (case(task, budget, threshold) + ".json")
                if not path.is_file():
                    assert not final, ("missing scored cell", path.name)
                    columns.append(None)
                    continue
                rows = json.loads(path.read_bytes())["rows"]
                order = [row["task_id"] for row in rows]
                ids = ids or order
                assert order == ids, path.name
                columns.append(np.array([bool(row["correct"]) for row in rows]))
        if all(column is not None for column in columns):
            blocks[task] = np.stack(columns, axis=1)
            sizes[task] = len(ids)
    return blocks, sizes


def _interval(row, name, point, distribution):
    low, high = np.percentile(distribution, [2.5, 97.5])
    row.update({f"{name}_loss_pp": round(float(point), 4),
                f"{name}_loss_pp_ci95_low": round(float(low), 4),
                f"{name}_loss_pp_ci95_high": round(float(high), 4),
                f"{name}_share_loss_over_0pp": round(float((distribution > 0).mean()), 4),
                f"{name}_share_loss_over_05pp": round(float((distribution > .5).mean()), 4),
                f"{name}_share_loss_over_1pp": round(float((distribution > 1).mean()), 4),
                f"{name}_share_loss_over_2pp": round(float((distribution > 2).mean()), 4)})


def main(final):
    blocks, sizes = load(final)
    if len(blocks) < len(TASKS):
        raise SystemExit(f"complete tasks: {sorted(blocks)}; every task needs all 30 cells")
    widths = {task: blocks[task].shape[1] for task in TASKS}
    assert len(set(widths.values())) == 1
    cells = next(iter(widths.values()))
    thresholds = THRESHOLDS[:cells // len(BUDGETS)]
    shape = (len(thresholds), len(BUDGETS))
    reference = thresholds.index(REFERENCE)
    rng = np.random.default_rng(20261216)
    # draws[task][replicate] is an [items] index; one draw per task serves every budget and threshold.
    draws = {task: rng.integers(0, sizes[task], size=(REPLICATES, sizes[task])) for task in TASKS}
    point, samples = {}, {}
    for task in TASKS:
        block = blocks[task].astype(float)
        point[task] = block.mean(axis=0).reshape(shape)
        samples[task] = np.stack([block[index].mean(axis=0) for index in draws[task]]).reshape((REPLICATES, *shape))
    per_task_point = {task: point[task].mean(axis=1) * 100 for task in TASKS}
    per_task_samples = {task: samples[task].mean(axis=2) * 100 for task in TASKS}
    group_point = {name: np.mean([per_task_point[task] for task in members], axis=0)
                   for name, members in GROUPS.items()}
    group_samples = {name: np.mean([per_task_samples[task] for task in members], axis=0)
                     for name, members in GROUPS.items()}
    # Item-weighted (micro) average: every answer in the eight sets counts once.
    weights = np.array([sizes[task] for task in TASKS], dtype=float)
    group_point["pooled8"] = np.sum(np.stack([per_task_point[task] for task in TASKS]) * weights[:, None],
                                    axis=0) / weights.sum()
    group_samples["pooled8"] = np.sum(np.stack([per_task_samples[task] for task in TASKS])
                                      * weights[:, None, None], axis=0) / weights.sum()
    # Loss of every family (or single test set) against the reference threshold: point estimates and replicates.
    def member_series(samples_by_task, point_by_task, tasks):
        return (np.mean([point_by_task[task] for task in tasks], axis=0),
                np.mean([samples_by_task[task] for task in tasks], axis=0))
    member_point, member_samples = {}, {}
    for name, members in MINIMAX.items():
        member_point[name], member_samples[name] = {}, {}
        for group, tasks in members.items():
            point_series, sample_series = member_series(per_task_samples, per_task_point, tasks)
            member_point[name][group] = point_series[reference] - point_series
            member_samples[name][group] = sample_series[:, reference][:, None] - sample_series
    rows = []
    for i, threshold in enumerate(thresholds):
        row = {"model": "LLaDA 2.1-mini", "mask_threshold": threshold, "edit_threshold": "0.50",
               "reference": REFERENCE, "replicates": REPLICATES}
        for name in list(GROUPS) + ["pooled8"]:
            row[f"{name}_quality_pct"] = round(float(group_point[name][i]), 4)
            _interval(row, name, float(group_point[name][reference] - group_point[name][i]),
                      group_samples[name][:, reference] - group_samples[name][:, i])
        for name, members in MINIMAX.items():
            _interval(row, name, float(max(member_point[name][group][i] for group in members)),
                      np.max(np.stack([member_samples[name][group][:, i] for group in members]), axis=0))
        row["macro_quality_pct"], row["macro_loss_pp"] = row["all8_quality_pct"], row["all8_loss_pp"]
        row["macro_loss_pp_ci95_low"], row["macro_loss_pp_ci95_high"] = (
            row["all8_loss_pp_ci95_low"], row["all8_loss_pp_ci95_high"])
        row["bootstrap_share_loss_over_1pp"], row["bootstrap_share_loss_over_2pp"] = (
            row["all8_share_loss_over_1pp"], row["all8_share_loss_over_2pp"])
        for task in TASKS:
            task_low, task_high = np.percentile(
                per_task_samples[task][:, reference] - per_task_samples[task][:, i], [2.5, 97.5])
            changed = int((blocks[task][:, reference * len(BUDGETS):(reference + 1) * len(BUDGETS)] !=
                           blocks[task][:, i * len(BUDGETS):(i + 1) * len(BUDGETS)]).sum())
            label = TASK_LABELS[task]
            row.update({f"{label}_loss_pp": round(float(per_task_point[task][reference] - per_task_point[task][i]), 4),
                        f"{label}_loss_pp_ci95_low": round(float(task_low), 4),
                        f"{label}_loss_pp_ci95_high": round(float(task_high), 4),
                        f"{label}_changed_cells": changed,
                        f"{label}_cells": sizes[task] * len(BUDGETS)})
        rows.append(row)
    DEST.mkdir(parents=True, exist_ok=True)
    suffix = "" if final else ".partial"
    with (DEST / f"llada21-threshold-plateau-quality-paired{suffix}.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row["mask_threshold"], " ".join(
            f"{name} {row[name + '_loss_pp']:+.2f}[{row[name + '_loss_pp_ci95_low']:+.2f},{row[name + '_loss_pp_ci95_high']:+.2f}]"
            for name in GROUPS))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--final", action="store_true")
    args = parser.parse_args()
    main(args.final)
