"""Render measured fixed-budget panels. Never extrapolate the sparse recommendation."""
import csv
import json
from fractions import Fraction
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "experiments/t2t/serving_slots/controls"
GRID = BASE / "coverage-profile-search"
OUT = GRID / "one-budget-rule"
BLOCK = {"llada21": 32, "gemma": 256}
DISPLAY = {"llada21": "LLaDA 2.1", "gemma": "DiffusionGemma"}
COLORS = {"sparse": "#00745e", "old": "#777a88", "ibs": "#2860a6", "native": "#b55719",
          "flow": "#8a559d"}
LABEL = {"sparse": "Sparse rule", "old": "Old shared planner", "ibs": "Optimus IBS (cap)",
         "native": "Native (at B)", "flow": "FlowBlock W1/W2"}
METRICS = ["correct", "macro_TPF", "token_efficiency"]
TITLES = ["Correct answers / 90", "Tokens per forward", "Token efficiency (%)"]


def read_json(path):
    return json.loads(path.read_text())


def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def collect():
    rows = []

    def add(model, q, series, cohort, correct, tpf, te, source):
        rows.append(dict(model=model, q=int(q), series=series, cohort=cohort,
                         correct=int(correct), macro_TPF=float(tpf), token_efficiency=float(te),
                         source=str(source.relative_to(BASE))))

    for q in (4, 8, 16):
        f = GRID / f"llada-q{q}.json"
        for cohort, arms in read_json(f)["cohorts"].items():
            a = arms["85"]
            assert not a["failures"] and a["peak_Q"] <= q
            add("llada21", q, "sparse", "frozen90" if cohort == "all90" else cohort,
                a["correct"], a["macro_TPF"], a["pooled_TE"], f)
    f = BASE / "frontier-window/gemma-subblock-pressure.json"
    for a in read_json(f)["rows"]:
        assert Fraction(a["prefix_fraction"]) == min(Fraction(a["q"], 256), Fraction(1, 4))
        add("gemma", a["q"], "sparse", a["cohort"], a["correct"], a["macro_tpf"], a["decoder_te"], f)
    for name, lookup in [
        ("shared-request/formal90/metrics.csv", {"Shared planner": "old"}),
        ("fixed-request-comparison/metrics.csv",
         {"IBS capped": "ibs", "Native": "native", "Flow W1": "flow", "Flow W2": "flow"}),
    ]:
        f = BASE / name
        for a in read_csv(f):
            if a["method"] in lookup and a["model"] in BLOCK:
                add(a["model"], a["budget"], lookup[a["method"]], a["cohort"], a["correct"],
                    a["macro_TPF"], a["token_efficiency"], f)
    keys = {(r["model"], r["q"], r["series"], r["cohort"]): r for r in rows}
    assert len(keys) == len(rows)
    for m, b in BLOCK.items():
        for s, qs in {"sparse": [b//8, b//4, b//2], "old": [b//8, b//4, b//2, b, 2*b],
                      "ibs": [b//8, b//4, b//2, b], "native": [b], "flow": [b, 2*b]}.items():
            for q in qs:
                all90, orig, new = [keys[m, q, s, c] for c in ("frozen90", "original30", "new60")]
                assert all90["correct"] == orig["correct"] + new["correct"]
                assert abs(all90["macro_TPF"] - (orig["macro_TPF"] + 2*new["macro_TPF"])/3) < 1e-6
    return rows


def plot(model, rows):
    b = BLOCK[model]
    qs = [b//8, b//4, b//2, b, b*2]
    data = {(r["series"], r["q"]): r for r in rows if r["model"] == model and r["cohort"] == "frozen90"}
    fig, axes = plt.subplots(1, 3, figsize=(12.3, 5.7))
    fig.subplots_adjust(left=.055, right=.985, top=.75, bottom=.46, wspace=.25)
    fig.text(.055, .943, DISPLAY[model] + "   |   One rule across sparse budgets",
             fontsize=19, weight="bold", color="#172630")
    subtitle = ("Fixed MASK threshold 0.85; optional prefix share 0."
                if model == "llada21" else "Prefix share min(Q/B, 1/4); no partial closing verification.")
    fig.text(.055, .885, "Frozen 90  /  " + subtitle, fontsize=11, color="#384853")
    order = ["sparse", "ibs", "native", "flow", "old"]
    style = {"sparse": ("-", "o"), "ibs": ("--", "s"), "native": (":", "D"),
             "flow": ("--", "^"), "old": ("-", "x")}
    for col, (ax, key) in enumerate(zip(axes, METRICS)):
        for s in reversed(order):
            xs = [j for j, q in enumerate(qs) if (s, q) in data]
            ys = [data[s, qs[j]][key]*(100 if col == 2 else 1) for j in xs]
            ls, mk = style[s]
            if s == "native":
                ax.axhline(ys[0], color=COLORS[s], ls=":", lw=1.1, alpha=.9)
            ax.plot(xs, ys, ls=ls, marker=mk, color=COLORS[s], ms=6 if s == "sparse" else 4.8,
                    lw=2.7 if s == "sparse" else 1.4, zorder=5 if s == "sparse" else 2)
        ax.set_title(TITLES[col], fontsize=12, loc="left", weight="bold")
        ax.set_xticks(range(5), [str(q) for q in qs])
        ax.tick_params(axis="both", labelsize=9, length=0)
        ax.set_xlabel("Fixed Q offer", fontsize=9)
        ax.grid(axis="y", color="#dbe0e2", lw=.7)
        ax.spines[["right", "top", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#c5cbcd")
        ax.margins(x=.10, y=.18)
    handles = [Line2D([], [], color=COLORS[s], ls=style[s][0], marker=style[s][1], label=LABEL[s])
               for s in order]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.048, .862), ncol=5,
               frameon=False, fontsize=9.5)
    ax = fig.add_axes([.055, .075, .927, .281])
    ax.axis("off")
    body = []
    for s in order:
        vals = []
        for q in qs:
            if (s, q) not in data:
                vals.append("-")
                continue
            d = data[s, q]
            vals.append(f"{d['correct']}  /  {d['macro_TPF']:.3f}  /  {100*d['token_efficiency']:.2f}%")
        body.append([LABEL[s], *vals])
    table = ax.table(cellText=body, colLabels=["Correct / TPF / TE", *[f"Q{q}" for q in qs]],
                     cellLoc="center", bbox=(0, 0, 1, 1), colWidths=[.18]+[.164]*5)
    table.auto_set_font_size(False)
    table.set_fontsize(9.0)
    for (i, j), cell in table.get_celld().items():
        cell.set_edgecolor("white")
        cell.set_facecolor("#e7eef0" if i == 0 else "#e7f3ef" if i == 1 else "#f5f7f8" if i % 2 == 0 else "white")
        if i == 0 or i == 1 or j == 0:
            cell.get_text().set_weight("bold")
        if i and j == 0:
            cell.get_text().set_color(COLORS[order[i-1]])
    fig.text(.055, .025, "Native dotted line = B reference only. Blank sparse endpoints have no matched 90-case result; no switches evaluated.",
             fontsize=9, color="#45545e")
    fig.savefig(OUT / f"{model}.png", dpi=155, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    rows = collect()
    with (OUT / "metrics.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for model in BLOCK:
        plot(model, rows)
