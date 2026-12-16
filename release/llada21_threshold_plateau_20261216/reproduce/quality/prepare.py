"""Freeze the LLaDA 2.1 M2T threshold-plateau quality matrix over all eight paper test sets.

The matrix reuses the 2048-token quality protocol of the main table
(work/quality2048): the same manifests, BS64, five Mixed-Q budgets, greedy
decoding and the unchanged scorers. Only the M2T mask threshold varies.
The 0.85 arm is not regenerated where the main table already holds the run:
those accepted ledgers are mirrored and re-scored by the current judge, then
checked against the published table. GSM8K has no 2048-token main-table run,
so its 0.85 arm is generated together with the other five thresholds.
"""
import json
import shutil

from protocol import HERE, encoded

TASKS_A = ("math500", "minerva-algebra", "asdiv", "mbppplus")
TASKS_B = ("gsm8k", "humaneval", "mbpp", "ifeval")
BUDGETS = ("q32-2b", "q32", "q16", "q8", "q4")
N164 = ("0.95", "0.90")
N33 = ("0.75", "0.70", "0.80")
ALL = ("0.95", "0.90", "0.85", "0.80", "0.75", "0.70")
REFERENCE = "0.85"
# The n164 cards join the extension about 1.5 hours before n33 and pay a holder handoff per case.
N164_EXTENSION = 62
# The same 0.85 case as the main table, regenerated on n33 and compared answer by answer.
CONTROL = dict(model="LLaDA 2.1-mini", profile="llada21", method="Mixed-Q", runner="mixedq", budget="q32",
               batch=64, threshold="0.85 / 0.50", mask_threshold="0.85", dataset="math500", run_profile="llada21",
               reference=False, control="n33 host check against the main-table n164 run",
               case="math500--llada21--mixedq--q32--bs64--t85n33")


def cases(thresholds, tasks, reference=False):
    rows = []
    for threshold in thresholds:
        for budget in BUDGETS:
            for task in tasks:
                code = int(round(float(threshold) * 100))
                rows.append(dict(
                    model="LLaDA 2.1-mini", profile="llada21", method="Mixed-Q", runner="mixedq",
                    budget=budget, batch=64, threshold=f"{threshold} / 0.50", mask_threshold=threshold,
                    dataset=task, run_profile="llada21", reference=reference,
                    case=f"{task}--llada21--mixedq--{budget}--bs64--t{code}"))
    return rows


def mirror(row):
    main = HERE.parent.parent / "quality2048" / "ledgers"
    sources = list(main.glob(f"*/{row['case'].rsplit('--', 1)[0]}/quality-evidence.json"))
    assert len(sources) == 1, row["case"]
    target = HERE / "ledgers" / "main" / row["case"]
    target.mkdir(parents=True, exist_ok=True)
    for name in ("first-pass.jsonl", "quality-evidence.json", "decode-policy.json", "handoff.json"):
        shutil.copyfile(sources[0].parent / name, target / name)


def main():
    forward = cases(N164, TASKS_A)
    assist = cases(N33, TASKS_A)
    reference_a = cases((REFERENCE,), TASKS_A, reference=True)
    extension = cases(ALL, TASKS_B)
    mirrored = [row for row in extension
                if row["mask_threshold"] == REFERENCE and row["dataset"] != "gsm8k"]
    fresh = [row for row in extension if row not in mirrored]
    assert len(forward) == 40 and len(assist) == 60 and len(reference_a) == 20
    assert len(extension) == 120 and len(mirrored) == 15 and len(fresh) == 105
    for row in reference_a + mirrored:
        row["reference"] = True
        mirror(row)
    matrix = forward + assist + reference_a + [dict(CONTROL)] + fresh + mirrored
    assert len(matrix) == len({row["case"] for row in matrix}) == 241
    (HERE / "matrix.json").write_bytes(encoded(matrix))
    head, tail = fresh[:N164_EXTENSION], fresh[N164_EXTENSION:]
    plans = {
        "n164-gpu0": [row["case"] for row in head],
        # The second n164 dispatcher starts with one GSM8K case (first use of the 2048-token GSM8K manifest),
        # walks the running 40 cases, then meets the GPU0 dispatcher inside the extension.
        "n164-gpu4": [head[0]["case"]] + [row["case"] for row in reversed(forward)]
        + [row["case"] for row in reversed(head[1:])],
        "n33-gpu2": [row["case"] for row in tail],
    }
    for lane, names in plans.items():
        (HERE / "plans" / (lane + ".txt")).write_text("".join(name + "\n" for name in names))
        print(lane, len(names), names[0], names[-1])


if __name__ == "__main__":
    main()
