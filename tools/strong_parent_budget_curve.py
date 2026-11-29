"""Reconcile the three previously measured fixed Gemma configs, without merging runs."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

from bdlm_serving.methods.t2t.prefix_pressure import prefix_law


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def reconcile(repo):
    base = repo / "experiments/t2t/serving_slots/controls"
    g = base / "gemma-factors"
    meta = json.loads((repo/"benchmarks/frozen90/manifest.json").read_bytes())
    refs = read(base/"fixed-request-comparison/metrics.csv")
    flat = []
    signature = None
    sources = {}
    for q in (32, 64, 128):
        dose = q == 64
        path = g/"eos-prefix-dose-q64" if dose else g/"verified-eos"/f"q{q}"
        pr = json.loads((path/"provenance.json").read_bytes())
        seed = pr["registration"] if dose else pr
        sign = (seed["gpu"], seed["base"] if dose else seed["source"],
                seed["samples"] if dose else seed["samples_sha256"])
        if signature is None:
            signature = sign
        assert sign == signature and sign[2] == meta["samples_sha256"]
        # verified_eos_eval checks the registered historical dose; Q64 uses the intervention.
        den = seed["denominators"][1] if dose else (4 if q == 128 else 8)
        law = prefix_law(q, 256)
        assert (law.num, law.den) == (1, den)
        pairs = read(path/"pairs.csv")
        rows = {}
        for p in pairs:
            i = int(p["index"])
            m = meta["samples"][i]
            assert int(p["seed"]) == m["seed"] and all(p[k] == m[k] for k in ("task_id", "dataset"))
            if dose:
                assert int(p["on_max_Q"]) <= q
            else:
                assert int(p["q"]) == q
            assert i not in rows and int(p["on_decoder_F"]) + int(p["on_encoder_F" if dose else "encoder_F"]) == int(p["on_F"])
            rows[i] = tuple(int(p[k]) for k in (
                "on_correct" if dose else "correct", "on_N" if dose else "N", "on_F", "on_decoder_Q"))
        assert set(rows) == set(range(90))
        sources[q] = dict(pairs_sha256=sha256((path/"pairs.csv").read_bytes()).hexdigest(),
                          proof_sha256=sha256((path/"provenance.json").read_bytes()).hexdigest(),
                          source=str(path.relative_to(repo)))
        for cohort, indices in (("original30", range(30)), ("new60", range(30, 90)), ("frozen90", range(90))):
            values = [rows[i] for i in indices]
            correct, n, f, decoder_q = map(sum, zip(*values))
            ref, = [x for x in refs if (x["model"], x["method"], x["cohort"], int(x["budget"])) ==
                    ("gemma", "IBS capped", cohort, q)]
            assert int(ref["peak_decoder_Q"]) == q and len(values) == int(ref["n"])
            flat.append(dict(q=q, prefix_fraction=f"1/{den}", cohort=cohort,
                             correct=correct, N=n, F=f, decoder_Q=decoder_q,
                             macro_tpf=mean(v[1]/v[2] for v in values), decoder_te=n/decoder_q,
                             historical_ibs=dict(correct=int(ref["correct"]), macro_tpf=float(ref["macro_TPF"]),
                                                 decoder_te=float(ref["token_efficiency"]))))
    return dict(scope="Retrospective configuration match; not a new GPU run or a switched path.",
                gpu=signature[0], common_executor_sources=signature[1], sources=sources, rows=flat)


def plot(results, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [x for x in results["rows"] if x["cohort"] == "frozen90"]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.55))
    for ax, (key, label, scale, fmt) in zip(axes, [
            ("correct", "Correct / 90", 1, ".0f"),
            ("macro_tpf", "Tokens per forward", 1, ".2f"),
            ("decoder_te", "Token efficiency (%)", 100, ".2f")]):
        for is_ibs in (False, True):
            vals = [(x["historical_ibs"] if is_ibs else x)[key]*scale for x in rows]
            color = "#80562e" if is_ibs else "#155765"
            ax.plot(range(len(rows)), vals, "s--" if is_ibs else "o-", color=color,
                    label="Optimus IBS (hard cap)" if is_ibs else "Verified-EOS Live")
            above = is_ibs != (key == "correct")
            for j, v in enumerate(vals):
                ax.annotate(format(v, fmt), (j, v), textcoords="offset points",
                            xytext=(0, 5 if above else -7), va="bottom" if above else "top",
                            ha="center", color=color, fontsize=9)
        ax.set_xticks(range(len(rows)), [str(x["q"]) for x in rows])
        ax.set_xlabel("Fixed decoder Q budget")
        ax.set_title(label, fontsize=11)
        ax.grid(axis="y", alpha=.18)
        ax.spines[["right", "top"]].set_visible(False)
        ax.margins(x=.14, y=.35)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.5,.94),
               ncol=2, frameon=False)
    fig.suptitle("DiffusionGemma | same 90 requests at three fixed budgets", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, .83))
    fig.savefig(output, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("repo", type=Path)
    p.add_argument("--plot", type=Path)
    args = p.parse_args()
    result = reconcile(args.repo)
    if args.plot:
        plot(result, args.plot)
    print(json.dumps(result, indent=2))
