"""Make the fixed-release comparison from formal receipts, never from pilots."""
import csv
import json
from math import isclose
from pathlib import Path

BASE = Path(__file__).resolve().parents[1] / "experiments/t2t/serving_slots/ordered_p"
RESULTS = BASE / "fixed_request_v1_results"
OFFERS = {"llada21": (4,8,16,32,64), "gemma": (32,64,128,256,512)}
NAMES = {"llada21": "LLaDA 2.1", "gemma": "DiffusionGemma"}
GROUPS = {"all90": 90, "original30": 30, "new60": 60}
GEMMA = "79ca51f357460219e8d4e368cf8a75aa9299bc5479616b3cd2626e8a26712655"
LLADA = "a8c0fd368ee589115163295f7130679aa86e26ef30b1b487656d94af87bd54a8"
PANEL = "bc9e457ddebd1eb0062c495f13f31cfc86b18e3cebbd90c3da08674f7ab65aed"


def need(ok, why):
    if not ok:
        raise ValueError(why)


def release_rows(folder):
    points = {}
    for p in sorted(folder.glob("*-complete.json")):
        data = json.loads(p.read_bytes())
        if data.get("schema") == "gemma-combined-h4-complete-v1":
            q = data["q"]
            need(q in (256,512) and data["formal"] is True and len(set(data["cases"])) == 90
                 and data["version"]["request_sha256"] == GEMMA
                 and data["version"]["samples_sha256"] == PANEL, p.name)
            tables = {("gemma",q): {g:x["combined"] for g,x in data["cohorts"].items()}}
        elif data.get("protocol") == "llada-fixed-small-eos-release90-v1":
            need(data["formal"] is True and data["candidate"] == LLADA and data["samples_sha256"] == PANEL
                 and set(data["tiers"]) == {"4","8","16"}, p.name)
            tables = {("llada21",int(q)): t for q,t in data["tiers"].items()}
        elif data.get("protocol") == "llada-combined-a800-v1":
            # The reducer emits small probes as well. Only its two full tiers are eligible.
            tables = {("llada21",q): {g:dict(x["pairs"]["fixed:combined"]["candidate"],
                       cases=x["pairs"]["fixed:combined"]["cases"]) for g,x in data["tiers"][str(q)].items()}
                      for q in (32,64)}
        elif "pairs_sha256" in data and "source_manifest" in data:
            q = data["q"]
            need(q in (32,64,128) and len(data["pairs_sha256"]) == 64 and data["gpu"] ==
                 "GPU-ceadb3cd-e63f-1446-a2d5-a291144f8efb" and data["source_manifest"] ==
                 "a322af01e7bd6e107f8e61a936a938c02951d725c6860e953ebbdf6e710b8b8b", p.name)
            tables = {("gemma",q): data["cohorts"]}
        else:
            raise ValueError("Unrecognized formal protocol: "+p.name)
        for (model,q), table in tables.items():
            need(set(table) == set(GROUPS), p.name)
            for g,x in table.items():
                n, rows = GROUPS[g], x.get("decoder_Q", x.get("Q"))
                eff = x.get("decoder_TE", x.get("TE"))
                tpf = x.get("macro_TPF", x.get("TPF"))
                key = model, q, g
                need(key not in points and x.get("cases", x.get("n")) == n and 0 <= x["correct"] <= n
                     and 0 < tpf <= q and rows > 0 and x["F"] > 0 and isclose(eff,x["N"]/rows), p.name)
                points[key] = dict(n=n, correct=x["correct"], tpf=tpf, te=eff, source=p.name)
    return points


def render(folder=RESULTS, matrix=BASE/"paired_results/matrix.csv"):
    pts = release_rows(folder)
    with matrix.open() as f:
        refs = {(r["model"],int(r["q_offer"]),r["cohort"],r["method"]):dict(
                correct=int(r["correct"]), n=int(r["n"]), tpf=float(r["macro_TPF"]),
                te=float(r["pooled_decoder_TE"])) for r in csv.DictReader(f)
                if r["method"] in ("Native","IBS nominal","IBS capped","Flow W1/W2")}
    lines = ["# Fixed Request v1: frozen 90", "",
             "Each cell is **correct / cases · macro TPF · decoder token efficiency**. "
             "Pending means no formal release receipt is included, not zero or a reused parent score.",
             "", "IBS at 2B is the archived **nominal** IBS point. It is not a measured hard cap. "
             "Native and Flow are shown only at their actual budgets. No wall-clock claims.", ""]
    def fmt(x):
        return f"{x['correct']}/{x['n']} · {x['tpf']:.3f} · {100*x['te']:.2f}%"
    for group in GROUPS:
        lines.extend([f"## {group}", "", "| Model | Fixed Q | Release | Optimus IBS | Native | FlowBlock |",
                      "|---|---:|---|---|---|---|"])
        for model,qs in OFFERS.items():
            for q in qs:
                k = model,q,group
                row = pts.get(k)
                ref = lambda method: fmt(refs[(*k,method)]) if (*k,method) in refs else "—"
                ibs = "IBS nominal" if q == qs[-1] else "IBS capped"
                lines.append(f"| {NAMES[model]} | {q} | "
                             + (f"[{fmt(row)}]({row['source']})" if row else "Pending")
                             + f" | {ref(ibs)} | {ref('Native')} | {ref('Flow W1/W2')} |")
        lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    (RESULTS/"README.md").write_text(render(), encoding="utf-8")
