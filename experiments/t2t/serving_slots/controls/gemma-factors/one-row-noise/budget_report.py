"""Publish matched 90-case results; do not interpolate unmeasured offers."""
import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
COHORTS = {"frozen90": 90, "original30": 30, "new60": 60}
Q32_SPLITS = dict(zip(COHORTS, ("all-0-89", "original-0-29", "added-30-89")))
ARMS = ("Strict parent", "Defer one write", "Capped IBS")


def normalize(row, count):
    def get(*keys):
        return next(row[k] for k in keys if k in row)

    n = int(row.get("n", count))
    correct, N, F, Q = (int(x) for x in (row["correct"], row["N"], row["F"],
                                          get("decoder_Q", "history_Q", "Q")))
    tpf, te = float(get("macro_TPF", "TPF")), float(get("TE", "pooled_TE", "token_efficiency"))
    if not (n == count and 0 <= correct <= n and F >= n and Q > 0 and tpf > 0
            and math.isclose(te, N / Q, rel_tol=1e-9)):
        raise ValueError("inconsistent measured counts or efficiency")
    return dict(correct=correct, TPF=tpf, TE=te, N=N, F=F, Q=Q)


def load(offers):
    with (ROOT.parents[1] / "fixed-request-comparison" / "metrics.csv").open() as f:
        baselines = {(int(r["budget"]), r["cohort"]): r for r in csv.DictReader(f)
                     if r["model"] == "gemma" and r["method"] == "IBS capped"}
    results = {}
    for q in offers:
        source = json.loads((ROOT / f"q{q}-deferred-frozen90.json").read_bytes())
        for cohort, n in COHORTS.items():
            ibs = normalize(baselines[q, cohort], n)
            if q == 32:
                cut = source["cohorts"][Q32_SPLITS[cohort]]
                parent, test = cut["strict"], cut["treatment"]
                assert normalize(cut["IBS"], n) == ibs
            elif q == 64:
                cut = source[cohort]
                assert cut["requests"] == n
                parent, test = cut["stock"], cut["treatment"]
            else:
                cut = source["cohorts"][cohort]
                assert not cut["failed_pairs"]
                parent, test = cut["totals"]["stock"], cut["totals"]["treatment"]
                assert normalize(cut["totals"]["capped_ibs"], n) == ibs
            results[q, cohort] = [normalize(parent, n), normalize(test, n), ibs]
        for i in range(3):
            for key in ("correct", "N", "F", "Q"):
                assert results[q, "frozen90"][i][key] == sum(results[q, c][i][key]
                                                              for c in ("original30", "new60"))
    return results


def main():
    offers = [q for q in (32, 64, 128) if (ROOT / f"q{q}-deferred-frozen90.json").is_file()]
    results = load(offers)
    with (ROOT / "deferred-by-budget.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(("budget", "cohort", "method", "n", "correct", "macro_TPF",
                         "token_efficiency", "output_N", "generation_F", "decoder_history_Q"))
        for (q, cohort), rows in results.items():
            for name, r in zip(ARMS, rows):
                writer.writerow((q, cohort, name, COHORTS[cohort], *r.values()))

    colors = ["#19608a", "#a6461a", "#54605b"]
    fig, axes = plt.subplots(3, len(offers), figsize=(2.9 * len(offers) + 1, 6.6),
                             sharey="row", squeeze=False, layout="constrained")
    for j, q in enumerate(offers):
        rows = results[q, "frozen90"]
        for i, (key, title, factor, fmt) in enumerate((
            ("correct", "Correct / 90", 1, ".0f"), ("TPF", "Tokens / forward", 1, ".3f"),
            ("TE", "Token efficiency (%)", 100, ".2f"),
        )):
            ax = axes[i, j]
            vals = [r[key] * factor for r in rows]
            ax.bar([0, 1], vals[:2], color=colors[:2], width=.62)
            ax.hlines(vals[2], 1.65, 2.35, color=colors[2], linewidth=2.2, linestyles="dashed")
            for x, val in enumerate(vals):
                ax.annotate(format(val, fmt), (x, val), xytext=(0, 3), textcoords="offset points",
                            fontsize=9, ha="center")
            ax.set_xticks([0, 1, 2], ["Strict", "Defer", "IBS"] if i == 2 else [""] * 3)
            ceiling = max(r[key] * factor for u in offers for r in results[u, "frozen90"])
            ax.set_ylim(0, 100 if i == 0 else ceiling * 1.25)
            ax.spines[["top", "right"]].set_visible(False)
            if i == 0:
                ax.set_title(f"Fixed Q{q}")
            if j == 0:
                ax.set_ylabel(title)
    fig.suptitle("DiffusionGemma: defer one rejected-row write by one forward", fontsize=13)
    fig.supxlabel("90 frozen requests per offer. Dashed: historical capped Optimus IBS.", fontsize=9)
    fig.savefig(ROOT / "deferred-by-budget.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    main()
