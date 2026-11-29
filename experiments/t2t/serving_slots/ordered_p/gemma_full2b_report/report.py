"""Rebuild cohort tables, comparison figure and provenance from paired counts."""
import argparse
import csv
import hashlib
import json
from math import isclose
from pathlib import Path
from statistics import mean
from xml.etree import ElementTree as ET

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
MANIFEST = ROOT / "benchmarks/frozen90/manifest.json"
REFERENCE = HERE.parents[1] / "controls/llada-flow-active-w2/gemma-decoder-bills.json"
COHORTS = (("original30", 0, 30), ("new60", 30, 90), ("frozen90", 0, 90))
ARMS = {"q512": "direct_q512", "w2": "flow_w2"}
METRICS = ("accuracy", "macro_TPF", "pooled_TE")
AMOUNTS = ("correct", "N", "F", "decoder_F", "encoder_F", "decoder_Q", "encoder_Q")


def validate(pairs, manifest):
    if len(manifest["samples"]) != 90 or len(pairs) != 90:
        raise ValueError("expected 90 pairs, including original30")
    for i, (row, task) in enumerate(zip(pairs, manifest["samples"])):
        if row["index"] != str(i) or any(row[k] != str(task[k]) for k in ("index", "seed", "dataset", "task_id")):
            raise ValueError(f"paired frozen identity mismatch at {i}")
        for arm in ARMS:
            n = {k: int(row[arm + "_" + k]) for k in AMOUNTS}
            if (min(n.values()) < 0 or n["correct"] not in (0, 1) or not n["decoder_F"]
                    or not n["decoder_Q"] or n["F"] != n["decoder_F"] + n["encoder_F"]
                    or n["encoder_Q"] != 256 * n["encoder_F"]
                    or (arm == "w2" and n["decoder_Q"] != 512 * n["decoder_F"])):
                raise ValueError(f"invalid {arm} bill at {i}")
        if row["quality_outcome"] != outcome(row, "accuracy"):
            raise ValueError(f"mislabelled correctness pair at {i}")


def stats(part, arm):
    def values(k):
        return [int(r[arm + "_" + k]) for r in part]
    t = {k: sum(values(k)) for k in AMOUNTS}
    return dict(requests=len(part), **t, Q=t["decoder_Q"] + t["encoder_Q"],
                accuracy=t["correct"] / len(part), macro_TPF=mean(n / f for n, f in zip(values("N"), values("F"))),
                pooled_TE=t["N"] / t["decoder_Q"])


def outcome(row, metric):
    # Compare exact integer fractions. Case TE wins are not the pooled cohort TE.
    numerator, denom = {"accuracy": ("correct", None), "macro_TPF": ("N", "F"),
                        "pooled_TE": ("N", "decoder_Q")}[metric]
    def get(arm, key):
        return int(row[arm + "_" + key]) if key else 1
    diff = get("q512", numerator) * get("w2", denom) - get("w2", numerator) * get("q512", denom)
    return "win" if diff > 0 else "loss" if diff < 0 else "tie"


def tables(pairs):
    summary, paired = [], []
    for label, lo, hi in COHORTS:
        part = pairs[lo:hi]
        for arm, title in ARMS.items():
            summary.append(dict(cohort=label, arm=title, **stats(part, arm)))
        for metric in METRICS:
            keys = {k: [r["index"] for r in part if outcome(r, metric) == k] for k in ("win", "loss", "tie")}
            correct_ties = sum(int(r["q512_correct"]) == int(r["w2_correct"]) == 1 for r in part)
            paired.append(dict(cohort=label, metric=metric, wins=len(keys["win"]), losses=len(keys["loss"]),
                               ties=len(keys["tie"]), both_correct=correct_ties if metric == "accuracy" else "",
                               both_wrong=len(keys["tie"])-correct_ties if metric == "accuracy" else "",
                               win_indices=" ".join(map(str, keys["win"])), loss_indices=" ".join(map(str, keys["loss"]))))
    return summary, paired


def ordered(pairs, key):
    hashes = [bytes.fromhex(r[key]) for r in pairs]
    if any(len(h) != 32 for h in hashes):
        raise ValueError(f"invalid SHA256 in {key}")
    return hashlib.sha256(b"".join(hashes)).hexdigest()


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def chart(path, summary, paired):
    # All axes begin at zero; per-panel units differ. Bottom bars aggregate *paired* outcomes.
    svg = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", viewBox="0 0 1080 545",
                     width="1080", height="545", role="img", attrib={"aria-labelledby": "title desc"})
    ET.SubElement(svg, "title", id="title").text = "Gemma direct Q512 versus packed Flow W2"
    ET.SubElement(svg, "desc", id="desc").text = (
        "Top: accuracy, macro tokens per forward, pooled decoder efficiency. "
        "Bottom: head-to-head wins, ties and losses on the same frozen tasks.")
    ink, muted, rule = "#182736", "#405666", "#dbe1e5"
    colors = {"direct_q512": "#076864", "flow_w2": "#57659c"}
    svg.set("font-family", "system-ui, sans-serif")

    def rect(x, y, w, h, fill):
        ET.SubElement(svg, "rect", x=str(x), y=str(y), width=f"{w:.3f}", height=str(h), fill=fill)

    def text(x, y, s, size=13, color=ink, weight="normal"):
        ET.SubElement(svg, "text", x=str(x), y=str(y), fill=color,
                      attrib={"font-size": str(size), "font-weight": weight}).text = str(s)

    rect(0, 0, 1080, 545, "#ffffff")
    text(24, 34, "Gemma Q512  /  direct full blocks vs packed Flow W2", 24, weight="bold")
    rect(24, 52, 12, 12, colors["direct_q512"]); text(42, 63, "Direct Q512")
    rect(148, 52, 12, 12, colors["flow_w2"]); text(166, 63, "Flow W2")
    text(284, 63, "Same 90 frozen requests; original 30 and new 60 are disjoint.", color=muted)
    labels = ["Original 30", "New 60", "All 90"]
    for j, (metric, name, scale, cap, fmt) in enumerate(zip(
            METRICS, ("Accuracy (%)", "Macro tokens per forward", "Pooled decoder TE (%)"),
            (100, 1, 100), (100, 30, 7), (".1f", ".2f", ".2f"))):
        x = 24 + 355*j
        text(x, 102, name, 17, weight="bold")
        for i, (cohort, _, _) in enumerate(COHORTS):
            y = 133 + 65*i
            text(x, y+12, labels[i], 13)
            entries = [r for r in summary if r["cohort"] == cohort]
            for n, r in enumerate(entries):
                v = r[metric] * scale
                w = 168*v/cap
                rect(x+84, y+18*n, 168, 10, "#f1f4f5")
                rect(x+84, y+18*n, w, 10, colors[r["arm"]])
                text(x+260, y+10+18*n, format(v, fmt), 12)
        text(x+84, 303, "0", 11, muted); text(x+232, 303, str(cap), 11, muted)
    rect(24, 322, 1030, 1, rule)
    text(24, 354, "Paired outcomes", 18, weight="bold")
    text(187, 354, "Direct Q512 wins / ties / losses against Flow W2, in task counts", 14, muted)
    outcome_colors = ("#076864", "#cdd6db", "#9c5041")
    for j, metric in enumerate(METRICS):
        x = 24 + 355*j
        text(x, 387, ["Correctness", "Per-task N / F", "Per-task N / decoder Q"][j], 14, weight="bold")
        for i, r in enumerate(item for item in paired if item["metric"] == metric):
            y = 405 + i*34
            counts = (r["wins"], r["ties"], r["losses"])
            text(x, y+11, labels[i], 13)
            left = x+84
            for v, color in zip(counts, outcome_colors):
                width = 145*v/sum(counts)
                rect(left, y, width, 12, color)
                left += width
            text(x+238, y+11, " / ".join(str(c) for c in counts), 13)
    text(24, 530, "F includes paid decoder and post-prefill encoder forwards. TE excludes encoder rows; it is not tokens/s.", 13, muted)
    ET.ElementTree(svg).write(path, encoding="utf-8", xml_declaration=True)


def generate(source, out):
    with source.open(newline="", encoding="utf8") as stream:
        pairs = list(csv.DictReader(stream))
    validate(pairs, json.loads(MANIFEST.read_bytes()))
    summary, paired = tables(pairs)
    canonical = json.loads(REFERENCE.read_bytes())["flow_w2"]
    seals = {k: ordered(pairs, k) for k in ("q512_gzip_sha256", "q512_json_sha256", "w2_json_sha256",
                                            "w2_reference_json_sha256")}
    if seals["w2_json_sha256"] != canonical["ordered_source_sha256"]:
        raise ValueError("wrong ordered W2 source")
    for row in (r for r in summary if r["arm"] == "flow_w2"):
        registered = canonical[row["cohort"]]
        for k in ("N", "F", "decoder_F", "encoder_F", "decoder_Q", "encoder_Q", "requests", "macro_TPF", "pooled_TE"):
            if not isclose(row[k], registered["efficiency" if k == "pooled_TE" else k], rel_tol=1e-12):
                raise ValueError("W2 disagrees with registered decoder bills: " + k)
    out.mkdir(exist_ok=True, parents=True)
    write_csv(out / "cohorts.csv", summary)
    write_csv(out / "paired_outcomes.csv", paired)
    chart(out / "comparison.svg", summary, paired)
    provenance = dict(ordered_raw_sha256=seals, pairs_csv_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                      frozen_manifest_sha256=hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
                      w2_biller_sha256=hashlib.sha256((ROOT/"tools/w2_decoder_bills.py").read_bytes()).hexdigest(),
                      scorer_sha256=hashlib.sha256((ROOT/"bdlm_serving/evaluation/scoring.py").read_bytes()).hexdigest())
    (out / "provenance.json").write_text(json.dumps(provenance, sort_keys=True, indent=2)+"\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("pairs", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    generate(args.pairs, args.out)
