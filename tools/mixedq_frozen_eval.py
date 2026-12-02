"""Collect or score the registered frozen 90 cases through the LLaDA SRT queue."""
from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from statistics import mean

from tools.mixedq_live_workload import Arrival, run_http, summarize


TIERS = (4, 8, 16, 32, 64)
CAP = 2048


class FixedArrival(Arrival):
    @property
    def rid(self):
        return f"fixed-q{self.budget}-{self.index:03d}"


def collect(proc, base, trace, args, *, call, wait_for, read_trace):
    from transformers import AutoTokenizer
    from bdlm_serving.evaluation.frozen90 import load_tasks

    tasks = load_tasks(args.frozen_corpus)
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True, trust_remote_code=False)
    prompts = {t["index"]: tokenizer.apply_chat_template(
        [{"role": "user", "content": t["prompt"]}], tokenize=True, add_generation_prompt=True,
    ) for t in tasks}
    special = set(tokenizer.all_special_ids) | {156892, 156895}
    wait_for(proc, lambda: call(base, "/health", timeout=2)[0] == 200, 220)
    runs = {}
    for q in TIERS:
        # Same frozen order and capability in each arm; only the requested Q changes.
        arrivals = [FixedArrival(t["index"], t["dataset"], 0, q, CAP) for t in tasks]
        responses = run_http(base, call, arrivals, prompts, capture_output=True)
        source = args.out.with_name(f"{args.out.stem}-q{q}-private.json")
        with source.open("x") as f:
            json.dump(dict(arrivals=[asdict(a) for a in arrivals], responses=responses), f, allow_nan=False)
        events = []
        for row in read_trace(trace):
            if row["kind"] == "decoder" and row["groups"] and row["groups"][0]["offer"] == q:
                events.append(row)
            elif row["kind"] == "prefill":
                selected = [r for r in row["requests"] if r["rid"].startswith(f"fixed-q{q}-")]
                if selected:
                    events.append(dict(row, requests=selected))
        stats = summarize(arrivals, responses, events)
        bills = {a.rid: [0, 0] for a in arrivals}
        for event in events:
            for r in event.get("groups", ()):
                bill = bills[r["rid"]]
                bill[0] += 1
                bill[1] += r["q"]
        if call(base, "/flush_cache", {})[0] != 200:
            raise RuntimeError("native request and KV pools not idle at fixed tier boundary")
        cases = args.out.with_name(f"{args.out.stem}-q{q}-cases.jsonl")
        with cases.open("x") as f:
            for a, response in zip(arrivals, responses, strict=True):
                ids = response["output_ids"]
                fwd, rows = bills[a.rid]
                item = dict(index=a.index, dataset=a.dataset, output_ids=ids, N=sum(t not in special for t in ids),
                            decoder_F=fwd, decoder_Q=rows, finish=response["finish"], cap=CAP,
                            budget=q, seed=tasks[a.index]["seed"])
                print(json.dumps(item, separators=(",", ":")), file=f)
        runs[q] = dict(stats=stats, cases=cases.name, sha256=hashlib.sha256(cases.read_bytes()).hexdigest())
        print("sealed Q", q, stats["requests"], stats["finished"], flush=True)
    return dict(status="pass", mode="fixed90-uniform", backend=args.backend, cap=CAP, runs=runs,
                trace_sha256=hashlib.sha256(trace.read_bytes()).hexdigest())


def evaluate(cases, tasks, tokenizer, cut):
    from bdlm_serving.evaluation.scoring import score

    if [x["index"] for x in cases] != list(range(len(tasks))):
        raise ValueError("missing or duplicate frozen case")
    out = []
    for case, task in zip(cases, tasks, strict=True):
        if case["dataset"] != task["dataset"] or case["seed"] != task["seed"] or case["cap"] != CAP:
            raise ValueError("frozen task identity differs from generation receipt")
        text = tokenizer.decode(case["output_ids"], skip_special_tokens=True)
        scored = score(text, task)
        out.append(dict(case, task_id=task["task_id"], correct=bool(scored["correct"])))
    aggregates = {}
    for name, group in (("full90", out), ("original30", out[:cut])):
        tokens = sum(r["N"] for r in group)
        forwards = sum(r["decoder_F"] for r in group)
        rows = sum(r["decoder_Q"] for r in group)
        aggregates[name] = dict(cases=len(group), correct=sum(r["correct"] for r in group),
                                mean_tpf=mean(r["N"]/r["decoder_F"] for r in group),
                                pooled_tpf=tokens/forwards, token_efficiency=tokens/rows)
    return out, aggregates


def main():
    from transformers import AutoTokenizer
    from bdlm_serving.evaluation.frozen90 import load_tasks

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path, help="completed fixed90 collection receipt")
    p.add_argument("--corpus", required=True, type=Path)
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    tasks = load_tasks(a.corpus)
    tokenizer = AutoTokenizer.from_pretrained(a.checkpoint, local_files_only=True, trust_remote_code=False)
    run = json.loads(a.run.read_text())
    if run["mode"] != "fixed90-uniform" or run["status"] != "pass" or set(map(int, run["runs"])) != set(TIERS):
        raise ValueError("expected all five registered sweeps")
    with a.out.open("x") as fh:
        for q in TIERS:
            source = run["runs"][str(q)]
            raw = (a.run.parent / source["cases"]).read_bytes()
            if hashlib.sha256(raw).hexdigest() != source["sha256"]:
                raise ValueError("changed case receipt")
            rows, stats = evaluate([json.loads(s) for s in raw.splitlines()], tasks, tokenizer, 30)
            print(json.dumps(dict(budget=q, source_sha256=source["sha256"], summary=stats,
                                  correct_indices=[r["index"] for r in rows if r["correct"]])), file=fh, flush=True)


if __name__ == "__main__":
    main()
