"""Plot and cross-check aggregate W2 witnesses and single-step 2B probe admissions."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def series(root, model, cohort):
    def load(suffix):
        return json.loads((root/f"{model}-{suffix}.json").read_text())

    rows = load("w2-offset")[cohort]["bands"]
    assert [r["band"] for r in rows] == list(range(4))
    old = load("w2-retention")[cohort]
    for key, dest in (("witnesses", "positions"), ("same", "same"), ("changed", "changed"),
                      ("beyond_eos", "beyond_eos"), ("final_eos_same","final_eos_same"),
                      ("final_eos_changed", "final_eos_changed")):
        assert sum(r[key] for r in rows) == old["outcomes"]["all"].get(dest, 0)
    for key, dest in (("unknown", "possible_unwitnessed_positions"),
                      ("unknown_in_output", "possible_unwitnessed_before_stop")):
        assert sum(r[key] for r in rows) == old["coverage"].get(dest, 0)
    groups = load("probe-offset")["groups"]
    work = load("joint-work")["groups"]
    probes = []
    for mode in ("can_open", "resident"):
        pick = lambda r: (r["cohort"], r["path"], r["mode"]) == (cohort, "all", mode)
        probe, = filter(pick, groups)
        original, = filter(pick, work)
        assert probe["anchors"] == original["anchors"]
        for k in ("q", "sample", "m2t", "revoked", "t2t"):
            assert sum(b[k] for b in probe["bands"]) == original[f"two_b_tail_{k}"]
        probes.append([b["m2t"] for b in probe["bands"]])
    return [[r["same"] for r in rows], *probes]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--cohort", choices=("full90", "original30"), default="full90")
    a = p.parse_args()
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 5.0), sharey=True)
    fig.subplots_adjust(left=.075, right=.985, top=.72, bottom=.21, wspace=.12)
    fig.suptitle("Where does early successor work land?", x=.075, y=.98, ha="left",
                 fontsize=19, fontweight="bold")
    fig.text(.075, .895, ("Frozen 90" if a.cohort == "full90" else "Original 30") +
             " questions  |  Each series sums to 100% within its model", fontsize=11)
    styles = (("W2: same final ID before EOS", "#147368"),
              ("2B probe: M2T at opening", "#8b4c26"), ("2B probe: M2T while resident", "#5479b6"))
    for ax, model, title, step in zip(axes, ("llada21","gemma"), ("LLaDA 2.1","DiffusionGemma"), (8,64)):
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=.21)
        for i, (values, (label, color)) in enumerate(zip(series(a.data, model, a.cohort), styles)):
            bars = ax.bar([k+(i-1)*.267 for k in range(4)], [100*n/sum(values) for n in values],
                          width=.25, color=color, label=label)
            ax.bar_label(bars, fmt="%.1f", fontsize=8, padding=2)
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_xticks(range(4), [f"{k*step}-{(k+1)*step-1}" for k in range(4)])
        ax.set_xlabel("Position within physical successor block")
        ax.set_ylim(0, 108)
        ax.spines[["top","right"]].set_visible(False)
    axes[0].set_ylabel("Share of each series (%)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(.068,.875),
               frameon=False, ncol=3)
    fig.text(.075, .04, "W2 counts distinct observed physical positions. Probe series count one-step "
             "acceptance events, not final outputs.", fontsize=10)
    fig.savefig(a.output, dpi=145, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
