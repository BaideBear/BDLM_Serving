"""Assemble published fixed-offer cells; no inference, new grading, or pooling."""
import argparse
import csv
import io
import json
import subprocess
from collections import defaultdict
from math import isclose
from pathlib import Path

from tools.fixed_request_v1_table import BASE, GROUPS, RESULTS, release_rows


ROOT = BASE.parents[3]
SEARCH = BASE.parent / "controls/coverage-profile-search"
OUT = ROOT / "docs/ablations/core-metrics.csv"
FIELDS = ("series", "model", "q", "arm", "cohort", "n", "correct", "macro_TPF",
          "decoder_TE_fraction", "table_file", "source_record")


def make():
    out = []

    def add(series, model, q, arm, g, n, correct, tpf, te, path, record=""):
        out.append(dict(zip(FIELDS, (series, model, int(q), arm, g, int(n), int(correct),
                                     float(tpf), float(te), path.relative_to(ROOT), record))))

    def read(path):
        with path.open() as f:
            return list(csv.DictReader(f))

    matrix = BASE / "paired_results/matrix.csv"
    for row in read(matrix):
        method = row["method"]
        is_ref = method in ("Native", "Flow W1/W2", "IBS capped", "IBS nominal")
        add("reference" if is_ref else "ordered_parent_matrix", row["model"], row["q_offer"],
            method, row["cohort"], row["n"], row["correct"], row["macro_TPF"],
            row["pooled_decoder_TE"], matrix, row["source"])

    path = SEARCH / "fixed-share-comparison.csv"
    for r in read(path):
        if r["method"] == "Request":
            add("exploratory_share", r["model"], r["q_offer"], r["optional_share"],
                {"frozen90":"all90"}.get(r["cohort"],r["cohort"]), r["n"], r["correct"],
                r["macro_TPF"], r["token_efficiency"], path, r["source"])

    for family, model, budgets in (("llada","llada21",(4,8,16,32,64)),("gemma","gemma",(512,))):
        for q in budgets:
            path = SEARCH / f"{family}-q{q}.json"
            series = ("frontier_mask_threshold" if q < 32 else
                      "flow_w1_mask_threshold" if q == 32 else "compact_w2_open_threshold")
            for cohort, arms in json.loads(path.read_bytes())["cohorts"].items():
                for label, a in arms.items():
                    x = float(label)
                    add(series,model,q,str(x if x < 1 else x/100),cohort,a["n"],a["correct"],
                        a["macro_TPF"],a["pooled_TE"],path)

    for q in (16, 32, 64):
        path = SEARCH.parent / f"llada-admission/c{q}.json"
        cohorts = json.loads(path.read_bytes())["cohorts"]
        for g in GROUPS:
            a = cohorts["frozen90" if g == "all90" else g]
            for label, threshold in (("high","0.9"),("low","0.5")):
                r = a[label]
                add("early_global_mask_threshold","llada21",q,threshold,g,a["paired"],
                    r["correct"],r["macro_TPF"],r["TE"],path)

    for name, model in (("llada-strict90","llada21"),("gemma-carry90","gemma"),
                        ("gemma-q32-carry90","gemma")):
        path = SEARCH / f"{name}.json"
        for q, cohorts in json.loads(path.read_bytes())["tiers"].items():
            for cohort in GROUPS:
                for label,a in cohorts[cohort]["arms"].items():
                    add("confidence_feedback",model,q,label,cohort,a["n"],a["correct"],
                        a["macro_TPF"],a["pooled_TE"],path)

    path = SEARCH / "gemma-close.json"
    for q, cohorts in json.loads(path.read_bytes())["cohorts"].items():
        for g, a in cohorts.items():
            for label in ("control", "treatment"):
                r = a[label]
                add("gemma_partial_close","gemma",q,label,g,a["pairs"],r["correct"],
                    r["macro_TPF"],r["pooled_TE"],path)

    path = RESULTS / "llada-large-complete.json"
    tiers = json.loads(path.read_bytes())["tiers"]
    for q in ("32", "64"):
        for g, cell in tiers[q].items():
            arms = {}
            for pair, a in cell["pairs"].items():
                for label, value in zip(pair.split(":"), ("control", "candidate")):
                    if arms.setdefault(label, a[value]) != a[value]:
                        raise ValueError(f"Inconsistent writeback arm: {q}, {g}, {label}")
            for label, r in arms.items():
                add("llada_final_eos_writeback","llada21",q,label,g,GROUPS[g],r["correct"],
                    r["macro_TPF"],r["decoder_TE"],path)

    path = SEARCH.parent / "fixed-request-comparison/metrics.csv"
    for r in read(path):
        if r["method"] in {"Request", "Live profile", "Active window", "Paid MASK",
                           "Paid repeat", "Paid frontier"}:
            add("earlier_live_profile",r["model"],r["budget"],r["method"],
                {"frozen90":"all90"}.get(r["cohort"],r["cohort"]),r["n"],r["correct"],
                r["macro_TPF"],r["token_efficiency"],path,r["source"])

    for (model,q,g), a in release_rows(RESULTS).items():
        add("release_not_ablation",model,q,"Fixed Request v1",g,a["n"],a["correct"],
            a["tpf"],a["te"],RESULTS/a["source"])

    groups = defaultdict(dict)
    for r in out:
        key = tuple(r[k] for k in FIELDS[:4])
        g = r["cohort"]
        if (g in groups[key] or r["n"] != GROUPS[g] or not 0 <= r["correct"] <= r["n"]
                or not (0 < r["decoder_TE_fraction"] <= 1 and r["macro_TPF"] > 0)):
            raise ValueError((key, r))
        groups[key][g] = r
    for k, by_g in groups.items():
        whole, old, new = (by_g[g] for g in ("all90","original30","new60"))
        # The legacy dense Gemma Q256 report prints only 3–4 decimal places.
        tolerance = (5.5e-4 if k[:3] == ("earlier_live_profile","gemma",256)
                     else 1e-6 if k[0] == "earlier_live_profile" else 1e-9)
        if (whole["correct"] != old["correct"] + new["correct"] or not
                isclose(whole["macro_TPF"], (old["macro_TPF"]+2*new["macro_TPF"])/3,
                        abs_tol=tolerance)):
            raise ValueError(f"Cohort drift: {k}")
    for model, qs in (("llada21",(4,8,16)), ("gemma",(32,64,128))):
        for q in qs:
            if any(("ordered_parent_matrix",model,q,f"S p={p}") not in groups
                   for p in ("0","1/8","1/4","3/8")):
                raise ValueError("Incomplete no-OPEN share grid")
    buf = io.StringIO()
    w = csv.DictWriter(buf, FIELDS, lineterminator="\n")
    w.writeheader()
    w.writerows(sorted(out,key=lambda r:(r["series"],r["model"],r["q"],r["arm"],
                                         tuple(GROUPS).index(r["cohort"]))))
    return buf.getvalue()


def source_map():
    """Index tracked studies, not every runner and not just successful treatments."""
    names = subprocess.check_output(
        ["git","ls-files","-z","experiments"], cwd=ROOT
    ).decode().rstrip("\0").split("\0")
    sections = defaultdict(list)
    for name in names:
        path = Path(name)
        if path.suffix != ".md":
            continue
        parts = path.parts
        group = " / ".join(parts[1:min(len(parts)-1, 3)])
        if parts[2:4] == ("serving_slots", "controls"):
            group = "serving_slots / controls"
            if len(parts)>5 and parts[4]=="gemma-factors":
                group += " / gemma-factors"
        elif parts[2:4] == ("serving_slots", "ordered_p"):
            group = "serving_slots / ordered_p"
        title = next((line[2:].strip() for line in (ROOT/path).read_text().splitlines()
                      if line.startswith("# ")), path.stem)
        sections[group].append((title.replace("[", r"\[").replace("]", r"\]"), name))
    text = ["# 实验资料地图", "",
            "按研究目录收录 Git 已跟踪的实验 Markdown，包括负结果、资格检查和方案。收录不代表已经获得正式 90 题成绩。每篇保留自己的数据、样本数、指标口径和代码入口。没有报告的单项原始表可从[全部机制对照目录](../../experiments/t2t/serving_slots/controls/)查阅。", ""]
    for group, records in sorted(sections.items()):
        text.extend((f"## {group}", ""))
        text.extend(f"- [{title}](../../{name})" for title, name in records)
        text.append("")
    return "\n".join(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    check = parser.parse_args().check
    for target, text in ((OUT, make()), (OUT.with_name("sources.md"), source_map())):
        if check:
            if target.read_text() != text:
                raise SystemExit(f"Archived contents differ: {target.name}")
        else:
            target.parent.mkdir(exist_ok=True, parents=True)
            target.write_text(text)
