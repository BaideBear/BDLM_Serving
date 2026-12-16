"""Which test-set combination and tolerance put the 0.85 default on the quality plateau.

This is a decision aid, not a selection rule: `extra4` was fixed before any
plateau data existed and every other combination is exploratory. Each row
reports the plateau (contiguous from 0.95) and the lowest threshold inside it.
"""
import csv
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
DEST = HERE.parents[1] / "outputs/threshold-plateau-20261216"
THRESHOLDS = ("0.95", "0.90", "0.85", "0.80", "0.75", "0.70")
TOLERANCES = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0)
GROUPS = (("all8", "八个测试集等权", "exploratory"), ("pooled8", "八个测试集按题目数加权", "exploratory"),
          ("extra4", "MATH500、Minerva-Algebra、ASDIV、MBPP+", "fixed before data"),
          ("original4", "GSM8K、HumanEval、MBPP、IFEval", "exploratory"),
          ("math4", "GSM8K、MATH500、Minerva-Algebra、ASDIV", "exploratory"),
          ("code3", "HumanEval、MBPP、MBPP+", "exploratory"),
          ("familymax3", "三个任务族取最差（数学、代码、IFEval）", "exploratory"),
          ("taskmax8", "八个测试集取最差", "exploratory"),
          ("chosen3", "Minerva-Algebra、MBPP+、IFEval（论文主图口径）", "selected after data for a flat right side"))


def read(name):
    """Final table if it exists, otherwise the latest partial table."""
    for suffix in ("", ".partial"):
        if (DEST / f"{name}{suffix}.csv").exists():
            name = f"{name}{suffix}.csv"
            break
    with (DEST / name).open(newline="") as stream:
        return list(csv.DictReader(stream))


def main(final):
    suffix = "" if final else ".partial"
    paired = {row["mask_threshold"]: row for row in read("llada21-threshold-plateau-quality-paired")}
    speed = {row["mask_threshold"]: row for row in read("llada21-threshold-plateau-speed-paired")}
    rows = []
    for group, label, status in GROUPS:
        if f"{group}_loss_pp" not in next(iter(paired.values())):
            continue
        for tolerance in TOLERANCES:
            inside = []
            for threshold in THRESHOLDS:
                if threshold not in paired:
                    break
                if float(paired[threshold][f"{group}_loss_pp"]) <= tolerance + 1e-9:
                    inside.append(threshold)
                else:
                    break
            chosen = inside[-1] if inside else ""
            rows.append(dict(
                aggregation=group, label=label, status=status, tolerance_pp=f"{tolerance:g}",
                plateau_low=chosen,
                plateau=(f"{inside[-1]}–{inside[0]}" if len(inside) > 1 else inside[0] if inside else ""),
                default_085_on_plateau="yes" if "0.85" in inside else "no",
                selected_loss_pp=paired[chosen][f"{group}_loss_pp"] if chosen else "",
                selected_loss_pp_ci95_low=paired[chosen][f"{group}_loss_pp_ci95_low"] if chosen else "",
                selected_loss_pp_ci95_high=paired[chosen][f"{group}_loss_pp_ci95_high"] if chosen else "",
                selected_speed_vs_085_pct=(speed[chosen]["global_geomean_change_pct"]
                                           if chosen and chosen in speed else ""),
                complete="yes" if len(paired) == 6 and chosen in speed else "no"))
    if not rows:
        raise SystemExit("no aggregation has a scored threshold yet")
    DEST.mkdir(parents=True, exist_ok=True)
    with (DEST / f"llada21-threshold-plateau-combinations{suffix}.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row["aggregation"], row["tolerance_pp"], row["plateau"], row["default_085_on_plateau"],
              row["selected_speed_vs_085_pct"])


if __name__ == "__main__":
    main("--final" in sys.argv)
