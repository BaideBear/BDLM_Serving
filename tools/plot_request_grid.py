"""Plot only complete 90-case grids with historical single-budget references."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
CONTROL = ROOT / "experiments/t2t/serving_slots/controls"
GRID = CONTROL / "coverage-profile-search"
PANELS = [
    ("llada21", 4, "llada-q4", "MASK threshold"), ("llada21", 8, "llada-q8", "MASK threshold"),
    ("llada21", 16, "llada-q16", "MASK threshold"), ("llada21", 32, "llada-q32", "MASK threshold"),
    ("llada21", 64, "llada-q64", "Open threshold"),
    ("gemma", 32, "gemma-q32", "Warm prefix"), ("gemma", 64, "gemma-q64", "Warm prefix"),
    ("gemma", 128, "gemma-q128", "Warm prefix"), ("gemma", 256, "gemma-q256", "Paired equivalence"),
    ("gemma", 512, "gemma-q512", "Open threshold"),
]


def load_panels():
    with (CONTROL / "quality-first-shortlist/numbers.csv").open() as f:
        refs = [r for r in csv.DictReader(f) if r["cohort"] == "frozen90"]
    panels = []
    for model, q, stem, title in PANELS:
        path = GRID / (stem + ".json")
        if not path.exists():
            continue
        result = json.loads(path.read_text())
        group = result["cohorts"]["all90"]
        if result.get("kind") == "paired_equivalence":
            assert q == 256 and result["exact_same_device"] == 90
            rows = []
            for k, label in (("fit", "Public full block"), ("native", "Same-card native"), ("historical", "Historical native")):
                r = group[k]
                assert r["cases"] == 90
                rows.append((label, None if k == "historical" else False, r["correct"],
                             r["macro_TPF"], r["pooled_decoder_TE"]))
            for r in refs:
                if r["model"] == model and r["role"] in ("ibs", "flow") and int(r["q"]) == q:
                    rows.append((r["label"], None, int(r["correct"]), float(r["macro_TPF"]), float(r["TE"])))
            panels.append(("DiffusionGemma   Q256", title, rows))
            continue
        variants = [k for k, r in group.items() if isinstance(r, dict) and k != "native_q256"]
        assert len(variants) == 3 and result["winner"] in variants
        if "/" in variants[0]:
            from fractions import Fraction
            variants.sort(key=Fraction)
        else:
            variants.sort(key=float)
        rows = []
        for arm in variants:
            r = group[arm]
            assert r.get("n", group.get("pairs")) == 90
            num = arm if "/" in arm else f"{float(arm)/(100 if float(arm)>1 else 1):.2f}"
            rows.append((num, arm == result["winner"], r["correct"], r["macro_TPF"], r["pooled_TE"]))
        for name, role in (("IBS", "ibs"), ("Flow W2", "flow"), ("Native", "native")):
            matches = [r for r in refs if r["model"] == model and r["role"] == role
                       and (role == "native" or int(r["q"]) == q)]
            for r in matches:
                label = r["label"] if role == "flow" else name + (f" Q{r['q']}" if role == "native" else "")
                if role == "ibs" and q == (64 if model == "llada21" else 512):
                    label += " (nominal)"
                rows.append((label, None, int(r["correct"]), float(r["macro_TPF"]), float(r["TE"])))
        panels.append((f"{'LLaDA 2.1' if model=='llada21' else 'DiffusionGemma'}   Q{q}", title, rows))
    return panels


def main():
    panels = load_panels()
    fig, axes = plt.subplots(len(panels), 3, figsize=(10.5, 2.1*len(panels)+1.0),
                             squeeze=False, layout="constrained")
    colors = {True: "#16715c", False: "#5089b3", None: "#7a7e86"}
    for axisrow, (title, factor, rows) in zip(axes, panels):
        for col, (ax, metric) in enumerate(zip(axisrow, ("Correct / 90", "Macro TPF", "Token efficiency"))):
            vals = [x[col+2]*(100 if col == 2 else 1) for x in rows]
            spread = max(max(vals)-min(vals), max(vals)*0.12, 1)
            for i, ((label, selected, *_), val) in enumerate(zip(rows, vals)):
                ax.scatter(val, i, color=colors[selected], s=31 if selected else 21,
                           marker="D" if selected else ("|" if selected is None else "o"), zorder=3)
                ax.annotate(f"{val:.0f}" if col == 0 else (f"{val:.2f}%" if col == 2 else f"{val:.3f}"),
                            (val, i), xytext=(6, 0), textcoords="offset points", va="center", fontsize=8)
            ax.set(xlim=(min(vals)-spread*.1, max(vals)+spread*.53), ylim=(len(rows)-.6,-.6))
            ax.set_yticks(range(len(rows)), [x[0] for x in rows] if col == 0 else [])
            ax.axhline(next(i for i, r in enumerate(rows) if r[1] is None)-.5,
                       color="#a7aeb4", lw=.7, ls="--")
            ax.grid(axis="x", color="#edeeef"); ax.spines[:].set_visible(False)
            ax.tick_params(length=0, labelsize=8)
            ax.set_title(f"{title}  |  {factor}" if col==0 else metric, loc="left", fontsize=10)
            if col==0:
                ax.set_xlabel(metric, fontsize=8)
    fig.suptitle("Fixed-budget local search and Q256 equivalence  |  90 paired cases per arm\n"
                 "Diamond: quality-first choice. Below dashed line: historical references.",
                 fontsize=12)
    fig.savefig(GRID / "paired-grids.png", dpi=160, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
