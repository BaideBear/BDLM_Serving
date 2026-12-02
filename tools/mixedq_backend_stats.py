"""Reduce the pinned H800 receipts in place; export only aggregate statistics."""
import csv
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path
from statistics import median

FIELDS = ("suite model scope backend layer prefix n S visible_K Q_hist shape order pair_id "
          "qk_pairs heads_kv_bytes strict_mix_over_uniform warm repeat median_us p95_us "
          "physical_Q_per_s run receipt sha256").split()


def hist(qs):
    return " ".join(f"{q}x{count}" for q, count in sorted(Counter(qs).items()))


def p95(values):
    return sorted(values)[math.ceil(.95*len(values))-1]


def reduce(root):
    rows = []

    def source(pattern, *, lines=False):
        for path in sorted(root.glob(pattern)):
            raw = path.read_bytes()
            data = [json.loads(s) for s in raw.splitlines()] if lines else json.loads(raw)
            yield dict(run=path.parent.name, receipt=path.name, sha256=hashlib.sha256(raw).hexdigest()), data

    def add(src, suite, backend, qs, times=None, **kw):
        row = dict(src, suite=suite, model="LLaDA2.1-mini", layer="decoder",
                   scope="resident_operator", backend=backend)
        if qs is not None:
            row.update(n=len(qs), S=sum(qs), Q_hist=hist(qs))
        row.update(kw)
        if times is not None:
            row.update(repeat=len(times), median_us=median(times), p95_us=p95(times))
        if row.get("S") and row.get("median_us") and row["scope"] != "request_wall":
            row["physical_Q_per_s"] = round(row["S"]*1e6/row["median_us"], 1)
        rows.append(row)

    for src, x in source("layer-1796137559/*.json"):
        for c in x["cases"]:
            for shape in ("uniform", "mixed"):
                r = c[shape]
                add(src, "srt-layer", x["backend"], r["budgets"], r["us"], shape=shape, warm=x["warmup"],
                    scope="layer_with_kv_write", prefix=r["prefix"], visible_K=r["K"][0], qk_pairs=r["P"])
    for src, x in source("optimus-matched-1796142034/matched.json"):
        for c in x["pairs"]:
            assert c["matched"]["strict_match"] and c["status"] == "measured"
            for b, pair in c["times"].items():
                for sh in ("uniform", "mixed"):
                    add(src, "five-backend", b, c["arms"][sh]["request_q"], pair[sh]["raw_us"], shape=sh,
                        prefix=c["prefix"], visible_K=c["prefix"]+32, warm=x["warmup"],
                        qk_pairs=c["matched"]["visible_qk_pairs_all_heads"], heads_kv_bytes=c["matched"]["unique_kv_bytes"],
                        strict_mix_over_uniform=pair["median_paired_ratio"] if sh == "mixed" else "")
    manifest = {p["pair_id"]: p for p in json.loads((root/"shape-head-h4-1796145131-plan.json").read_text())["pairs"]}
    for folder in ("shape-head-h4-1796145131", "shape-skew-h4-1796188068", "shape-2048-skews-h4-1796197434",
                   "shape-five-open-h4-1796199043"):
        for src, group in source(f"{folder}/*.jsonl", lines=True):
            head, *cases = group
            for c in cases:
                spec = manifest[c["pair_id"]]
                for sh, r in c["arms"].items():
                    assert r["actual_q"] == spec[sh+"_q"] and c["status"] == "ok"
                    add(src, "skew-grid", head["backend"], r["actual_q"], [1000*t for t in r["samples_ms"]],
                        shape=sh, order=spec["permutation"], pair_id=c["pair_id"], prefix=spec["prefix"],
                        visible_K="/".join(str(k) for k, _ in r["rows_by_visible_k"]), warm=head["warmup"],
                        qk_pairs=r["visible_pairs"], heads_kv_bytes=r["unique_kv_bytes"],
                        strict_mix_over_uniform=(c["comparison"]["strict_ratio"] if sh == "mixed" else ""))
    for src, x in source("paired-speed-h4-1796145300/paired-speed.json"):
        for b in x["timed_backends"]:
            for sh, qs in (("uniform", [16]*4), ("mixed", [32,16,8,8])):
                ts = [e["ms"]*1000 for e in x["samples"] if e["backend"]==b and e["shape"]==sh]
                add(src, "full-forward", b, qs, ts, scope="model_forward", prefix=0,
                    visible_K=x["K_per_request"], shape=sh, warm=x["warmup_per_shape"],
                    strict_mix_over_uniform=x["summary"][b]["median_paired_ratio"] if sh == "mixed" else "")
    for src, x in source("request-backends-h4-1796182105/transport-paired.json"):
        for b, arm in x["audited_arms"].items():
            ts = [1000*t["ms"] for t in x["timed_cohorts"] if t["backend"]==b]
            add(src, "short-requests", b, None, ts, n=2, S=88, Q_hist="budget:8x1 16x1", scope="request_wall",
                warm=1, shape="2 requests / 8 waves", prefix="/".join(str(r["prompt_tokens"]) for r in arm["requests"].values()))
    for src, x in source("gemma-real-op-finite-1796143101/gemma.json"):
        for q, c in x["cases"].items():
            for layer, r in c["operators"].items():
                for b, m in r["backends"].items():
                    add(src, "gemma-cold-input", b, [int(q)], median_us=m["median_us"], repeat=21, warm=7,
                        model="DiffusionGemma", layer={"0":"sliding","5":"full"}[layer], shape="cold_canvas",
                        prefix=x["prompt_length"], visible_K=r["kv"], qk_pairs=int(q)*16*r["kv"])
    for name, layer in (("h0","sliding"), ("h4","full")):
        for src, x in source(f"gemma-attn-grid-{name}-1796203883/{layer}.json"):
            assert x["layer"] == layer and len(x["cases"]) == 27
            for c in x["cases"]:
                for b, ts in c["samples_us"].items():
                    assert len(ts) == x["repeats"] and c["max_row_rel_l2"][b] < .02
                    add(src, "gemma-resident", b, c["q_per_request"], ts, warm=x["warm"], prefix=c["prefix"],
                        model="DiffusionGemma", layer=layer, shape=c["name"], visible_K=c["visible_k"],
                        qk_pairs=c["pairs_all_heads"])
    for src, x in source("gemma-live-speed-h0-1796201862/cohort-speed.json"):
        for arm in ("serial", "mixed"):
            records = [t for t in x["observations"] if t["arm"] == arm and not t["warmup"]]
            assert len(records) == 2 and records[0]["request_Q"] == records[1]["request_Q"]
            add(src, "live-cohort", x["packed_attention"], None, model="DiffusionGemma", scope="request_wall",
                shape=arm, n=5, S=sum(records[0]["request_Q"]), Q_hist="budget:32/64/128/256/512", warm=1,
                repeat=2, median_us=median(t["seconds"] for t in records)*1e6)
    counts = Counter(r["suite"] for r in rows)
    if counts != {"srt-layer":72, "five-backend":70, "skew-grid":76, "full-forward":8, "short-requests":2,
                  "gemma-cold-input":16, "gemma-resident":108, "live-cohort":2}:
        raise ValueError(f"partial, duplicate or unexpected receipts: {counts}")
    return rows


if __name__ == "__main__":
    writer = csv.DictWriter(sys.stdout, FIELDS, lineterminator="\n")
    result = reduce(Path(sys.argv[1]))
    writer.writeheader()
    writer.writerows(result)
