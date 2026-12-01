"""Render the state and response figures from the compact atlas exports."""
import argparse
import json
from math import ceil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LogNorm, PowerNorm, SymLogNorm
from matplotlib.patches import Patch
import numpy as np


PATHS = {"native": "Native B", "flow_w2": "FlowBlock W2", "uniform": "Random non-2B"}
MODE = {"head_only": ("Head only", "#46668e"), "can_open": ("May open", "#c17732"),
        "resident": ("Two active", "#108379"), "parked": ("Tail parked", "#944f70")}
MODELS = {"llada21": "LLaDA 2.1", "gemma": "DiffusionGemma"}
BANDS = ["0", "(0,¼]", "(¼,¾]", "(¾,1)", "1"]
MASK_TICKS = ("0", "0–⅛", "⅛–¼", "¼–½", "½–¾", "¾–1", "1")
PHASE_COLORS = ["#b94334", "#824d92", "#2268a1", "#0b807d", "#648127", "#8c7134", "#556879"]
INK, MUTED, MISSING = "#192731", "#526574", "#e8ecef"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.titleweight": "bold",
                     "axes.labelcolor": MUTED, "text.color": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#becbd2", "pdf.fonttype": 42})


def titled(fig, number, title, detail):
    fig.suptitle(f"{number:02d}   {title}\n{detail}", fontsize=16, fontweight="bold", linespacing=1.4)


def grid(ax, xlabels, ylabels):
    ax.set_xticks(range(len(xlabels)), xlabels)
    ax.set_yticks(range(len(ylabels)), ylabels)
    ax.tick_params(length=0)
    ax.set_xticks(np.arange(-.5, len(xlabels)), minor=True)
    ax.set_yticks(np.arange(-.5, len(ylabels)), minor=True)
    ax.grid(which="minor", color="white", lw=.8)
    ax.tick_params(which="minor", length=0)


def tiles(ax, values, norm, palette, fmt, fontsize=9):
    cmap = matplotlib.colormaps[palette].with_extremes(bad=MISSING)
    image = ax.imshow(values, origin="lower", aspect="auto", cmap=cmap, norm=norm)
    for (y, x), value in np.ndenumerate(values):
        if not np.isfinite(value):
            continue
        r, g, b, _ = cmap(norm(value))
        color = INK if .21*r + .72*g + .07*b > .53 else "white"
        ax.text(x, y, fmt(value), ha="center", va="center", color=color, fontsize=fontsize)
    return image


def density(data, view, path, field):
    a = np.full((5, 7), np.nan)
    for r in data["density"]:
        if (r["view"], r["path"]) == (view, path):
            a[r["y"], r["m"]] = r[field]
    return a


def distribution(datasets):
    fig, axs = plt.subplots(2, 3, figsize=(15, 7.6), layout="constrained")
    titled(fig, 1, "Where do the decisions land?", "Head MASK and unbuilt KV, by mother path")
    matrices = [[density(d, "MU", p, "anchors") for p in PATHS] for d in datasets]
    vmax = max(np.nanmax(a) for row in matrices for a in row)
    for j, (d, row) in enumerate(zip(datasets, matrices)):
        for ax, (path, label), a in zip(axs[j], PATHS.items(), row):
            im = tiles(ax, a, LogNorm(1, vmax), "Blues", lambda x: f"{x:,.0f}")
            grid(ax, MASK_TICKS, BANDS)
            ax.set_title(f"{MODELS[d['model']]}  ·  {label}\n{np.nansum(a):,.0f} decisions", fontsize=11)
            ax.set_xlabel("Remaining MASK / B")
            if path == "native":
                ax.set_ylabel("Unbuilt KV / B")
    fig.colorbar(im, ax=axs, shrink=.67, label="Decisions per cell · log color")
    return fig


def debt_support(datasets):
    fig, axs = plt.subplots(2, 2, figsize=(12, 7.8), layout="constrained")
    titled(fig, 2, "Where are the KV refresh states supported?",
           "Three mother paths combined · each question counted once per cell in the right panels")
    vmax = max(np.nanmax(density(d, "MD", "all", "anchors")) for d in datasets)
    for j, d in enumerate(datasets):
        for k, (field, label) in enumerate((("anchors", "Decisions"), ("questions", "Distinct questions"))):
            ax = axs[j, k]
            q = field == "questions"
            im = tiles(ax, density(d, "MD", "all", field),
                       LogNorm(1, vmax) if not q else PowerNorm(.7, 1, 90),
                       "Blues" if not q else "YlGn", lambda x: f"{x:,.0f}")
            grid(ax, MASK_TICKS, BANDS)
            ax.set_title(f"{MODELS[d['model']]}  ·  {label}", fontsize=11)
            ax.set_xlabel("Remaining MASK / B")
            ax.set_ylabel("Warm KV debt / B")
            if j == 0:
                fig.colorbar(im, ax=axs[:, k], shrink=.67, label=label)
    return fig


def route_coverage(datasets):
    fig, axs = plt.subplots(2, 2, figsize=(13, 8.1), layout="constrained", width_ratios=[1.15, 1])
    titled(fig, 3, "Which paths add new states or expose 2B?",
           "Left: exact membership of the observed coarse cells · Right: all decision points")
    path_short = {"native": "Native", "flow_w2": "W2", "uniform": "Random"}
    overlaps = [("native",), ("flow_w2",), ("uniform",), ("native", "flow_w2"),
                ("native", "uniform"), ("flow_w2", "uniform"), tuple(PATHS)]
    labels = [" + ".join(path_short[p] for p in group) for group in overlaps]
    for d, (left, right) in zip(datasets, axs):
        counts = {frozenset(r["paths"]): r for r in d["source_overlap"]}
        all_ = [counts.get(frozenset(p), {}).get("cells", 0) for p in overlaps]
        eligible = [counts.get(frozenset(p), {}).get("eligible_2b", 0) for p in overlaps]
        y = np.arange(len(overlaps))
        left.barh(y, all_, color="#dae5ee", height=.62, label="All observed")
        left.barh(y, eligible, color="#117e70", height=.32, label="2B eligible")
        for i, (n, joint) in enumerate(zip(all_, eligible)):
            left.text(n + max(all_) * .022, i, f"{n}  /  {joint}", va="center", fontsize=9)
        left.set(yticks=y, yticklabels=labels, xlim=(0, max(all_)*1.25),
                 xlabel="Distinct coarse cells  ·  labels: all / 2B eligible")
        left.invert_yaxis()
        left.set_title(MODELS[d["model"]], loc="left")
        left.legend(loc="lower right", frameon=False, fontsize=9)

        by_mode = {(r["path"], r["mode"]): r["anchors"] for r in d["modes"]}
        for i, p in enumerate(PATHS):
            total = sum(by_mode.get((p, m), 0) for m in MODE)
            offset = 0.
            for m, (_, color) in MODE.items():
                n = by_mode.get((p, m), 0)
                pct = 100 * n / total
                right.barh(i, pct, left=offset, height=.44, color=color)
                if pct >= 12:
                    right.text(offset+pct/2, i, f"{n:,}", color="white", ha="center", va="center", fontsize=9)
                offset += pct
            joint = sum(by_mode.get((p, m), 0) for m in ("can_open", "resident"))
            right.text(102, i, f"{joint:,} 2B", va="center", fontsize=9)
        right.set(yticks=range(3), yticklabels=list(PATHS.values()), xlim=(0, 124),
                  xticks=(0, 25, 50, 75, 100), xlabel="Share of decisions (%)")
        right.invert_yaxis()
        right.set_title(f"{MODELS[d['model']]}  ·  successor status", loc="left")
        right.legend(handles=[Patch(color=c, label=label) for label, c in MODE.values()],
                     loc="lower center", bbox_to_anchor=(.5, -.33), ncol=2, frameon=False, fontsize=9)
    return fig


def curves(datasets):
    fig, axs = plt.subplots(2, 2, figsize=(13, 10), layout="constrained")
    titled(fig, 4, "How does the Q–TPF curve change with head state?",
           "MASK-to-token transitions per decision · equal weight per question inside each line")
    for d, axes in zip(datasets, axs):
        q = d["budgets"][:-1]
        for cold, ax in enumerate(axes):
            rows = [r for r in d["response"] if r["cold"] == cold]
            for m, label in enumerate(d["mask_labels"]):
                points = sorted((r for r in rows if r["m"] == m), key=lambda r: r["q"])
                if not points:
                    continue
                ax.plot(range(len(q)), [r["m2t_mean"] for r in points], color=PHASE_COLORS[m],
                        marker="o", ms=4.6, lw=2.4 if m == 0 else 1.35, alpha=1 if m == 0 else .82,
                        label=f"{label}  ·  {points[0]['anchors']:,}")
                if m != 0 and max(r["m2t_mean"] for r in points) == max(r["m2t_mean"] for r in rows):
                    for x, r in enumerate(points):
                        if r["m2t_mean"] >= .4:
                            ax.annotate(f"{r['m2t_mean']:.1f}", (x, r["m2t_mean"]), xytext=(0, 8),
                                        textcoords="offset points", ha="center", fontsize=9)
            ax.set_ylim(bottom=-.03 * d["width"], top=max(r["m2t_mean"] for r in rows) * 1.2)
            ax.set_xlim(-.22, 3.23)
            ax.set_xticks(range(4), q)
            ax.grid(axis="y", alpha=.25)
            ax.set_ylabel("M2T per decision")
            ax.set_xlabel("Available Q")
            ax.set_title(f"{MODELS[d['model']]}  ·  " + ("Some KV unbuilt" if cold else "All KV initialized"),
                         loc="left")
            ax.legend(title="MASK/B  ·  decisions", frameon=False, fontsize=8, title_fontsize=9,
                      loc="upper center", bbox_to_anchor=(.5, -.17), ncol=3)
    return fig


def paired_gain(datasets):
    fig, axs = plt.subplots(2, 2, figsize=(12.8, 9.3), layout="constrained")
    titled(fig, 5, "What is gained by spending the next budget tier?",
           "Matched decisions · cells show mean ΔM2T and the share with strictly positive Δ")
    for d, axes in zip(datasets, axs):
        q = d["budgets"][:-1]
        cap = max(abs(r["gain"]) for r in d["response"])
        norm = SymLogNorm(.1, vmin=-cap, vmax=cap, base=10)
        for cold, ax in enumerate(axes):
            values = np.full((7, 3), np.nan)
            cells = {}
            for r in d["response"]:
                if r["cold"] == cold and r["q"] != q[0]:
                    key = (r["m"], q.index(r["q"])-1)
                    values[key] = r["gain"]
                    cells[key] = r
            cmap = matplotlib.colormaps["RdBu"].with_extremes(bad=MISSING)
            im = ax.imshow(values, origin="lower", aspect="auto", cmap=cmap, norm=norm)
            for (y, x), r in cells.items():
                gain = r["gain"]
                display = f"{gain:+.2f}" if abs(gain) >= .005 else ("≈0" if gain else "0")
                pct = 100*r["more"]/r["anchors"]
                text = f"{display}\n{pct:.1f}% improve"
                r_, g_, b_, _ = cmap(norm(gain))
                color = INK if .21*r_+.72*g_+.07*b_ > .52 else "white"
                ax.text(x, y, text, ha="center", va="center", color=color, fontsize=9)
            grid(ax, [f"{a} → {b}" for a, b in zip(q, q[1:])], d["mask_labels"])
            ax.set_xlabel("Adjacent Q pair")
            ax.set_ylabel("Remaining MASK / B")
            ax.set_title(f"{MODELS[d['model']]}  ·  " + ("Some KV unbuilt" if cold else "All KV initialized"))
        fig.colorbar(im, ax=axes, shrink=.77, label="Mean paired gain · symlog color")
    return fig


def two_blocks(datasets):
    fig, axs = plt.subplots(2, 2, figsize=(13, 7.8), layout="constrained", width_ratios=[1.1, 1])
    titled(fig, 6, "When 2B is available, what does the extra computation buy?",
           "B and 2B measured from exactly the same state")
    for d, (left, right) in zip(datasets, axs):
        rows = sorted((r for r in d["joint"] if r["path"] == "all"), key=lambda r: r["mode"])
        labels = [f"{MODE[r['mode']][0]}  ·  {r['anchors']:,}" for r in rows]
        y = np.arange(len(rows))
        for j, r in enumerate(rows):
            offset = 0
            for sign, color in (("less", "#b94334"), ("same", "#9badba"), ("more", "#117e70")):
                pct = 100*r.get(sign, 0)/r["anchors"]
                left.barh(j, pct, left=offset, height=.37, color=color)
                offset += pct
            left.text(0, j-.26, " / ".join(f"{r.get(k, 0):,}" for k in ("more", "same", "less")),
                      color=MUTED, fontsize=9, ha="left")
        left.set(yticks=y, yticklabels=labels, xlim=(0, 100), ylim=(1.55, -.58),
                 xlabel="Paired decisions (%)   ·   counts: higher / same / lower")
        left.set_title(f"{MODELS[d['model']]}  ·  newly decoded positions", loc="left")
        left.legend(handles=[Patch(color=c, label=l) for c, l in
                             (("#117e70", "Higher"), ("#9badba", "Same"), ("#b94334", "Lower"))],
                    frameon=False, loc="lower right", ncol=3, fontsize=8)
        for j, r in enumerate(rows):
            for i, (metric, name, color) in enumerate((("decoder_q", "Decoder Q", "#365e8d"),
                                                       ("m2t", "M2T", "#c17732"))):
                scale = r[f"2B_{metric}"]/r[f"B_{metric}"]
                ly = 2*j+i
                right.plot([1, scale], [ly, ly], color=color, linewidth=3, alpha=.6)
                right.scatter(scale, ly, color=color, s=28)
                right.annotate(f"{scale:.2f}×", (scale, ly), xytext=(6, 0), textcoords="offset points",
                               va="center", fontsize=9)
        right.set_xscale("log")
        right.set(yticks=range(4), yticklabels=[f"{MODE[r['mode']][0]} · {label}" for r in rows
                                               for label in ("decoder Q", "M2T")],
                  xlim=(.96, 74), ylim=(3.5, -.5), xlabel="Ratio of totals, 2B / B  ·  log scale")
        right.axvline(1, color="#728795", lw=1)
        right.set_xticks([1, 2, 5, 10, 20, 50], ["1×", "2×", "5×", "10×", "20×", "50×"])
        right.set_title("Decoder rows and newly accepted positions", loc="left", fontsize=11)
    return fig


def trajectories(d, number):
    fig, axs = plt.subplots(3, 2, figsize=(14, 10), layout="constrained", width_ratios=[1, 1.18])
    titled(fig, number, f"{MODELS[d['model']]} across one real request",
           f"Frozen question #{d['trace_index']:02d}  ·  dashed lines mark a new head block")
    norm = PowerNorm(.54, vmin=0, vmax=max(v for p in d["traces"].values()
                                          for s in p for v in s["m2t"]))
    cmap = matplotlib.colormaps["YlGnBu"].with_extremes(bad=MISSING)
    b = d["width"]
    for (path, label), (left, right) in zip(PATHS.items(), axs):
        steps = d["traces"][path]
        x = np.arange(1, len(steps)+1)
        boundaries = [i+.5 for i, (a, s) in enumerate(zip(steps, steps[1:]), start=1)
                      if a["block"] != s["block"]]
        for k, color, style in (("M", "#365e8d", "-"), ("U", "#c17732", "--"), ("D", "#117e70", ":")):
            left.step(x, [s[k]/b for s in steps], where="mid", color=color, ls=style, lw=1.9,
                      label=f"{k}/B")
        left.set(ylim=(-.04, 1.06), ylabel="Fraction of physical B", yticks=[0, .25, .5, .75, 1])
        left.grid(axis="y", alpha=.22)
        left.set_title(f"{label}  ·  {len(steps)} decisions", loc="left")
        left.legend(frameon=False, ncol=3, fontsize=9, loc="upper right")
        data = np.full((5, len(steps)), np.nan)
        for i, s in enumerate(steps):
            data[:len(s["m2t"]), i] = s["m2t"]
        im = right.imshow(data, aspect="auto", cmap=cmap, norm=norm, origin="lower",
                          extent=(.5, len(steps)+.5, -.5, 4.5), interpolation="none")
        right.set(yticks=range(5), yticklabels=d["budgets"], ylabel="Budget Q")
        right.set_title("Budget response at each observed decision", loc="left")
        for i, s in enumerate(steps, start=1):
            if s["mode"] != "head_only":
                right.plot(i, 4.37, marker="_", color=MODE[s["mode"]][1], ms=6, mew=1.5)
        for ax in (left, right):
            for at in boundaries:
                ax.axvline(at, color="#73828b", lw=.8, ls="--", alpha=.8)
            ax.set_xlim(.5, len(steps)+.5)
            ax.set_xlabel("Decision index on this mother path")
    fig.colorbar(im, ax=axs[:, 1], shrink=.8, label="M2T per decision · shared scale within model")
    return fig


def block_trace(data, number):
    panel, = data["panels"]
    steps = panel["states"]
    width = panel["width"]
    budgets = sorted({arm["q"] for step in steps for arm in step["arms"]} | {2*width})
    count = len(steps)
    cols = min(4, count)
    rows = ceil(count/cols)
    fig, axs = plt.subplots(rows, cols, figsize=(max(8, cols*3.35), 1.14+rows*2.55),
                            layout="constrained", sharey=True, squeeze=False)
    titled(fig, number, f"{MODELS[data['model']]}  |  from cold entry to block close",
           f"Frozen question #{panel['task']:02d}  ·  one block  ·  mother always advances at Q{width}")
    max_rate = max(arm["m2t"] for state in steps for arm in state["arms"])
    for i, ax in enumerate(axs.flat):
        if i >= count:
            ax.set_visible(False)
            continue
        step = steps[i]
        mother = step["mother"]
        m, u, d = (step[k] for k in ("M", "U", "D"))
        f_mother = mother["decoder_f"] + mother["encoder_f"]
        found = {a["q"]: a["m2t"] for a in step["arms"]}
        y = [found.get(q, np.nan) for q in budgets]
        ax.axhline(0, color="#b2c1c8", lw=.7)
        ax.plot(range(len(budgets)), y, color="#126d73", marker="o", lw=1.9, ms=4.5)
        ax.scatter(budgets.index(width), found[width], color="#c17732", s=34, zorder=4)
        for x, value in enumerate(y):
            if np.isfinite(value) and value > 0:
                ax.annotate(f"{value:g}", (x, value), textcoords="offset points",
                            xytext=(0, 5), ha="center", fontsize=8)
        ax.set_xticks(range(len(budgets)), budgets, fontsize=9)
        ax.set_xlim(-.24, len(budgets)-.76)
        if budgets[-1] not in found:
            ax.get_xticklabels()[-1].set_color("#a2aeb4")
        ax.set_ylim(-max_rate*.095, max_rate*1.28)
        ax.set_title(f"After {i} step{'s' if i != 1 else ''}  ·  M/U/D {m}/{u}/{d}", loc="left", fontsize=10)
        ax.set_xlabel(f"Q   ·   mother: {mother['m2t']} M2T, {f_mother} F", fontsize=9)
        if i % cols == 0:
            ax.set_ylabel("M2T per decision", fontsize=9)
        ax.grid(axis="y", alpha=.22)
    return fig


def block_progression(datasets):
    fig, axs = plt.subplots(2, 2, figsize=(12.5, 7), layout="constrained")
    titled(fig, 11, "Actual progress along the fixed-B mother path",
           "The steps on this page are the mother decisions, including the block-closing step")
    for data, (left, right) in zip(datasets, axs):
        panel, = data["panels"]
        states = panel["states"]
        width = panel["width"]
        x = np.arange(len(states)+1)
        for k, color, marker in (
                ("M", "#365e8d", "o"), ("U", "#c17732", "s"), ("D", "#117e70", "^")):
            counts = [s[k] for s in states]
            left.plot(x[:-1], counts, color=color, marker=marker, lw=1.6, ms=4, label=k)
        left.set(xticks=x[:-1], xlabel="Completed decisions, before the next decision",
                 ylabel="Head block rows")
        left.set_title(f"{MODELS[data['model']]}  ·  input states", loc="left")
        left.legend(frameon=False, ncol=3, loc="upper right")
        bills = [state["mother"] for state in states]
        n = np.array([step["m2t"] for step in bills])
        f = np.array([step["decoder_f"] + step["encoder_f"] for step in bills])
        cumulative = np.cumsum(n) / np.cumsum(f)
        right.plot(x[1:], n, color="#c17732", marker="o", lw=1.9, label="This decision: M2T")
        right.plot(x[1:], cumulative, color="#126d73", marker="s", lw=1.9,
                   label="Since block entry: ΣM2T / ΣF")
        for value, color in ((n[-1], "#c17732"), (cumulative[-1], "#126d73")):
            right.annotate(f"{value:g}", (x[-1], value), textcoords="offset points",
                           xytext=(6, 0), ha="left", va="center", color=color)
        right.set(xticks=x[1:], xlim=(.7, x[-1]+.85), xlabel="Completed decisions",
                  ylabel="M2T per decision or per F")
        right.set_title(f"Measured mother at Q{width}", loc="left")
        right.legend(frameon=False, loc="upper left", fontsize=9)
        for ax in (left, right):
            ax.grid(axis="y", alpha=.22)
    return fig


def partial_kv_progression(datasets):
    fig, axs = plt.subplots(2, 2, figsize=(15, 8.8), layout="constrained",
                            width_ratios=(1, 1.45))
    titled(fig, 12, "How does the budget response change as KV is initialized?",
           "Same physical block from U=B to U=0 · measured random-budget mother paths")
    for dataset, (left, right) in zip(datasets, axs):
        states = dataset["states"]
        width = dataset["width"]
        x = np.arange(len(states))
        name = MODELS[dataset["model"]]
        for key, color, marker in (("M", "#365e8d", "o"), ("U", "#c17732", "s"),
                                    ("D", "#117e70", "^")):
            left.step(x, [s[key] for s in states], where="post", color=color, lw=1.8, label=key)
            left.scatter(x, [s[key] for s in states], color=color, marker=marker, s=18)
        left.set(xticks=x, xlim=(-.3, x[-1]+.3), ylabel="Rows in the head block",
                 ylim=(-.05*width, 1.15*width), xlabel="Decisions since entering this block")
        left.legend(frameon=False, ncol=3, loc="upper right")
        left.grid(axis="y", alpha=.25)
        left.set_title(f"{name}  ·  question #{dataset['question']:02d}", loc="left")

        budgets = [width//8, width//4, width//2, width, 2*width]
        values = np.full((len(budgets), len(states)), np.nan)
        for i, state in enumerate(states):
            for arm in state["arms"]:
                values[budgets.index(arm["q"]), i] = arm["m2t"]
        im = tiles(right, values, PowerNorm(.75, vmin=0, vmax=max(1, np.nanmax(values))),
                   "YlGnBu", lambda z: str(int(z)))
        grid(right, [str(i) for i in x], [str(q) for q in budgets])
        right.set(xlabel="Decisions since entering this block  ·  actual next Q outlined",
                  ylabel="Q offered to the probe")
        for i, next_state in enumerate(states[1:]):
            q = next_state["arrival"]["q"]
            y = budgets.index(q)
            right.add_patch(plt.Rectangle((i-.45, y-.45), .9, .9, fill=False,
                                          edgecolor="#c16526", linewidth=1.9))
        right.set_title("M2T measured from each state", loc="left")
        fig.colorbar(im, ax=right, shrink=.86, label="M2T per decision")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="Directory with llada21.json and gemma.json")
    args = parser.parse_args()
    datasets = [json.loads((args.data / f"{model}.json").read_text()) for model in MODELS]
    if any(d["metric"] != "m2t_per_decision" for d in datasets):
        parser.error("expected M2T export for both models")
    figures = [
        ("01-state-density", distribution, (datasets,)),
        ("02-kv-debt-support", debt_support, (datasets,)),
        ("03-path-and-gate", route_coverage, (datasets,)),
        ("04-state-curves", curves, (datasets,)),
        ("05-paired-gain", paired_gain, (datasets,)),
        ("06-two-blocks", two_blocks, (datasets,)),
        ("07-llada-trajectory", trajectories, (datasets[0], 7)),
        ("08-gemma-trajectory", trajectories, (datasets[1], 8)),
    ]
    cold_blocks = []
    for index, model in enumerate(MODELS, start=9):
        source = args.data / f"{model}-cold-block.json"
        if source.is_file():
            data = json.loads(source.read_text())
            cold_blocks.append(data)
            figures.append((f"{index:02d}-{model}-cold-block", block_trace, (data, index)))
    if len(cold_blocks) == len(MODELS):
        figures.append(("11-block-progress", block_progression, (cold_blocks,)))
    partial_kv_paths = [args.data / f"{model}-partial-kv.json" for model in MODELS]
    if all(path.is_file() for path in partial_kv_paths):
        partial_kv = [json.loads(path.read_text()) for path in partial_kv_paths]
        figures.append(("12-partial-kv", partial_kv_progression, (partial_kv,)))
    with PdfPages(args.data / "tpf-state-atlas.pdf", metadata={"Title": "Q Budget - TPF State Atlas"}) as pdf:
        for name, render, payload in figures:
            fig = render(*payload)
            fig.savefig(args.data / f"{name}.png", facecolor="white", dpi=155)
            pdf.savefig(fig, facecolor="white")
            plt.close(fig)


if __name__ == "__main__":
    main()
