"""H4 matched-six diagnostic: combined vs same-card stock Flow W1/W2.

W1 is run fresh on H4 only for the six missing indices with the existing stock
W1 port/adapter (adapter.py unchanged); W2 uses the complete H4 per-question
reference; Q32 pairs with W1 and Q64 pairs with W2.  No candidate rerun, no
algorithm search.
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

H4 = "GPU-d3bdc2bc-d19d-e98f-ac79-ab9c6e887e0e"
W1_PORT = Path("/data1/project_data/gx-erqw-20261123/results/llada-flow-w1-port-h4-six-v1")
SRC = Path("/data1/project_data/gx-erqw-20261123/runtime/llada-ibs-q16-paid-agreement-frozen90-h0-v1")
COMBINED = Path("/data1/project_data/gx-erqw-20261123/results/ordered-mask-right-prefix-1130-v1/"
                "llada-combined-move-H4.Eh3Bii1h/H4/worker.jsonl")
W2 = Path("/data1/project_data/gx-erqw-20261123/results/llada-flow-active-w2-h4-v1")
OUT = Path("/data1/project_data/gx-erqw-20261123/results/llada-flow-w1-port-h4-matched6-v1")
INDICES = [68, 72, 76, 80, 84, 88]

sys.path[:0] = [str(W1_PORT), str(SRC)]
import adapter  # noqa: E402
import study  # noqa: E402


def need(ok, why):
    if not ok:
        raise RuntimeError(why)


def sha(obj):
    return sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def run_w1():
    import torch
    need(os.environ.get("CUDA_VISIBLE_DEVICES") == H4 and torch.cuda.device_count() == 1 and
         str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix("gpu-") == H4[4:],
         "not the registered H4 card")
    tasks = study.load_tasks(study.DATA / "samples.json")
    history = study.baseline(tasks)
    OUT.mkdir(parents=True, exist_ok=True)
    h = study.worker.load(study.CKPT)
    need(h["fingerprint"] == study.REG["checkpoint"] and h["scorer"] == study.REG["scorer"], "runtime")
    rows = []
    with patch.object(study.control, "control_directory", lambda _: study.CONTROLS):
        for i in INDICES:
            old = study.read(study.ARCH / f"{i:02d}-flow_w1.json")
            ids, _ = study.worker.canonical_prompt(h["tok"], tasks[i], old["prompt_ids"])
            rec = study.one(h, tasks[i], ids, "stock")
            st = study.audit(rec, tasks[i])
            src = history["rows"][i]
            exact = (rec["seq"] == old["output_ids"] and rec["prompt"] == old["prompt_ids"]
                     and all(st[k] == src[k] for k in ("N", "F", "Q", "prefill_Q", "correct")))
            compact = dict(index=i, seed=tasks[i]["seed"], dataset=tasks[i]["dataset"],
                           task_id=tasks[i]["task_id"], prompt_sha=sha(ids), seq_sha=sha(rec["seq"]),
                           N=st["N"], F=st["F"], Q=st["Q"], prefill_Q=st["prefill_Q"],
                           correct=st["correct"], exact_history=exact,
                           pay={k: st["pay"][k] for k in
                                ("writes_M2T", "writes_T2T", "paid_M2T", "paid_T2T", "closes",
                                 "terminal_closes", "eos_closes", "step_bound", "dirty_closes",
                                 "dirty_close_rows", "dirty_stop_rows")})
            (OUT / f"case-{i:02d}.json").write_text(json.dumps(compact, sort_keys=True) + "\n")
            rows.append(compact)
            print(json.dumps(compact, sort_keys=True), flush=True)
    result = dict(schema="llada-flow-w1-port-matched6-v1", device=H4, indices=INDICES,
                  requests=len(rows), ordered_hash=sha(rows), cases=[r["index"] for r in rows],
                  arms=dict(stock=dict(
                      N=sum(r["N"] for r in rows), F=sum(r["F"] for r in rows),
                      Q=sum(r["Q"] for r in rows), prefill_Q=sum(r["prefill_Q"] for r in rows),
                      correct=sum(r["correct"] for r in rows),
                      macro_TPF=sum(r["N"] / r["F"] for r in rows) / len(rows),
                      TE=sum(r["N"] for r in rows) / sum(r["Q"] for r in rows))))
    (OUT / "complete.json").write_text(json.dumps(result, sort_keys=True) + "\n")


def load_combined():
    cases = {}
    for line in COMBINED.read_text().splitlines():
        d = json.loads(line)
        if d.get("kind") == "case" and d.get("index") in INDICES:
            cases[(d["index"], d["q"])] = d
    need(len(cases) == 12, "combined six x Q32/Q64 missing")
    return cases


def w2_row(i, task):
    d = json.loads((W2 / f"{i:02d}-flow_w2.json").read_bytes())
    m, = d["official"]
    return dict(index=i, seed=d["seed"], prompt_sha=sha(d["prompt_ids"]),
                N=d["N"], F=m["total_forward_calls"],
                Q=sum(c["physical_rows"] for c in d["calls"][1:]),
                correct=bool(study.scoring.score(d["output_text"], task)["correct"]),
                ticks=len(d["ticks"]), widths=sorted({t["physical_width"] for t in d["ticks"]}),
                multi_block_ticks=sum(t["open"] == 2 for t in d["ticks"]),
                single_block_ticks=sum(t["open"] == 1 for t in d["ticks"]),
                commits=sum(1 for j, t in enumerate(d["ticks"])
                            if j == 0 or t["commit"] != d["ticks"][j-1]["commit"]),
                written_kv=sum(t["written_KV"] for t in d["ticks"]))


def combined_row(case):
    a = case["arms"]["combined"]
    p = case["checks"]["physical"]["combined"]
    return dict(index=case["index"], q=case["q"], seed=case["seed"],
                prompt_sha=case["input_sha256"], N=a["N"], F=a["F"], Q=a["Q"],
                correct=a["correct"], ids_sha=a["ids_sha256"],
                dense_joint_F=p.get("dense_joint_F", 0), dense_joint_Q=p.get("dense_joint_Q", 0),
                wb_sample_F=p.get("wb_sample_F", 0), wb_sample_rows=p.get("wb_sample_rows", 0),
                wb_edits=p.get("wb_edits", 0), wb_blocks=p.get("wb_blocks", 0),
                ordinary_F=p.get("ordinary_F", 0), ordinary_Q=p.get("ordinary_Q", 0))


def pair(combined, flow, name):
    c, f = combined, flow
    tpf_c, tpf_f = c["N"] / c["F"], f["N"] / f["F"]
    d = tpf_c - tpf_f
    n_effect = (c["N"] - f["N"]) / f["F"]
    f_effect = c["N"] * (1 / c["F"] - 1 / f["F"])
    need(abs(d - (n_effect + f_effect)) < 1e-9, "decomposition")
    same_input = c["prompt_sha"] == f["prompt_sha"]
    same_seed = c["seed"] == f["seed"]
    return dict(reference=name, index=c["index"], q=c["q"], same_input=same_input,
                same_seed=same_seed, combined=c, flow=f, tpf_combined=tpf_c,
                tpf_flow=tpf_f, gap=d, N_effect=n_effect, F_effect=f_effect,
                dN=c["N"] - f["N"], dF=c["F"] - f["F"], dQ=c["Q"] - f["Q"])


def report():
    tasks = study.load_tasks(study.DATA / "samples.json")
    cases = load_combined()
    w1 = {r["index"]: r for r in
          (json.loads((OUT / f"case-{i:02d}.json").read_bytes()) for i in INDICES)}
    pairs = []
    for i in INDICES:
        c32, c64 = combined_row(cases[(i, 32)]), combined_row(cases[(i, 64)])
        w1r = dict(w1[i], prompt_sha=w1[i]["prompt_sha"], N=w1[i]["N"], F=w1[i]["F"],
                   Q=w1[i]["Q"], correct=w1[i]["correct"], seed=w1[i]["seed"])
        w2r = w2_row(i, tasks[i])
        pairs.append(dict(index=i, q32_vs_w1=pair(c32, w1r, "w1"), q64_vs_w2=pair(c64, w2r, "w2"),
                          cross_q32_vs_w2=pair(c32, w2r, "w2"), cross_q64_vs_w1=pair(c64, w1r, "w1")))
    def agg(which):
        ps = [p[which] for p in pairs]
        return dict(cases=len(ps),
                    mean_tpf_combined=sum(p["tpf_combined"] for p in ps) / len(ps),
                    mean_tpf_flow=sum(p["tpf_flow"] for p in ps) / len(ps),
                    mean_gap=sum(p["gap"] for p in ps) / len(ps),
                    mean_N_effect=sum(p["N_effect"] for p in ps) / len(ps),
                    mean_F_effect=sum(p["F_effect"] for p in ps) / len(ps),
                    sum_dN=sum(p["dN"] for p in ps), sum_dF=sum(p["dF"] for p in ps),
                    sum_dQ=sum(p["dQ"] for p in ps),
                    all_same_input=all(p["same_input"] for p in ps),
                    all_same_seed=all(p["same_seed"] for p in ps))
    out = dict(schema="llada-flow-h4-matched6-v1", device=H4, indices=INDICES,
               combined_source=str(COMBINED), w1_source=str(OUT), w2_source=str(W2),
               same_card=True, pairs=pairs,
               aggregate=dict(q32_vs_w1=agg("q32_vs_w1"), q64_vs_w2=agg("q64_vs_w2"),
                              cross_q32_vs_w2=agg("cross_q32_vs_w2"),
                              cross_q64_vs_w1=agg("cross_q64_vs_w1")),
               counts=dict(
                   w1={i: {k: v for k, v in w1[i]["pay"].items()} for i in INDICES},
                   w2={i: {k: w2_row(i, tasks[i])[k] for k in
                           ("ticks", "widths", "multi_block_ticks", "single_block_ticks",
                            "commits", "written_kv")} for i in INDICES},
                   combined={str((i, q)): {k: combined_row(cases[(i, q)])[k] for k in
                                          ("dense_joint_F", "dense_joint_Q", "wb_sample_F",
                                           "wb_sample_rows", "wb_edits", "wb_blocks",
                                           "ordinary_F", "ordinary_Q")}
                             for i in INDICES for q in (32, 64)}))
    path = OUT / "llada_flow_h4_matched6.json"
    path.write_text(json.dumps(out, sort_keys=True, indent=1) + "\n")
    print(json.dumps(out["aggregate"], sort_keys=True, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("run-w1", "report"))
    a = ap.parse_args()
    if a.mode == "run-w1":
        run_w1()
    else:
        report()
