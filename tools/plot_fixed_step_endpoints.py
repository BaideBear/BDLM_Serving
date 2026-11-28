"""Plot paired physical-block endpoints; each pair has identical measured values."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot(source, dest, w2=None, llada_w2=None):
    d = json.loads(source.read_bytes())
    pairs = [("LLaDA 2.1 | Q32","llada_q32","Flow W1"), ("DiffusionGemma | Q256","gemma_q256","Native")]
    if llada_w2:
        d["llada_q64"] = json.loads(llada_w2.read_bytes())["llada_q64"]
        pairs.insert(1, ("LLaDA 2.1 | Q64","llada_q64","Active W2"))
    if w2:
        d["gemma_q512"] = json.loads(w2.read_bytes())["gemma_q512"]
        pairs.append(("DiffusionGemma | Q512","gemma_q512","Active W2"))
    fig, axs = plt.subplots(len(pairs), 3, figsize=(9, 2.4*len(pairs)), layout="constrained")
    for axes, (name, key, ref) in zip(axs, pairs):
        m = d[key]["all90"]
        for ax, (label, value, txt) in zip(axes, (
            ("Quality / 90",m["correct"],str(m["correct"])),
            ("Tokens / forward",m["macro_TPF"],f'{m["macro_TPF"]:.3f}'),
            ("Token efficiency (%)",m["pooled_TE"]*100,f'{m["pooled_TE"]*100:.2f}%'))):
            ax.bar((0,1),(value,value),width=.53,color=("#84919b","#197771"))
            ax.set_xticks((0,1),(ref,"Step"))
            ax.set_ylim(0, value*1.26)
            ax.set_title(label, fontsize=10)
            for x in (0,1):
                ax.text(x,value*1.03,txt,ha="center",fontsize=10)
            ax.spines[["top","right"]].set_visible(False)
        axes[0].set_ylabel(name)
    fig.suptitle("One external step per physical forward | 90 paired requests")
    fig.savefig(dest, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--w2", type=Path)
    p.add_argument("--llada-w2", type=Path)
    a=p.parse_args()
    plot(a.source,a.dest,a.w2,a.llada_w2)
