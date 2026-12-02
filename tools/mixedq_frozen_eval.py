"""Collect or score the registered frozen90 cases on the pinned SGLang paths."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import time
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
import shlex
from statistics import mean

from tools.mixedq_live_workload import Arrival, run_http, summarize


TIERS = (4, 8, 16, 32, 64)
GEMMA_TIERS = (32, 64, 128, 256, 512)
CAP = 2048
GEMMA_MANIFEST_SHA = "ceb951734eb354728d7ba984093739119addbeda981b554af46d5dc105071f53"
SCORING_SHA = "ac9e1bec3eb3677a56ecd47493c91fb188884c45f58e9c6ce43113391c7f7354"


def gemma_identity(checkpoint):
    from bdlm_serving.runtime.diffusiongemma import ROOT, check_snapshot

    manifest = ROOT / "benchmarks/checkpoints/diffusiongemma.json"
    if hashlib.sha256(manifest.read_bytes()).hexdigest() != GEMMA_MANIFEST_SHA:
        raise ValueError("changed Gemma benchmark manifest")
    check_snapshot(checkpoint, verify_weights=False)
    return dict(path=str(checkpoint.resolve()), manifest_sha256=GEMMA_MANIFEST_SHA,
                validation="registered size and all non-weight content")


def check_scorer():
    from bdlm_serving.evaluation import scoring

    math_version = version("math-verify")
    sha = hashlib.sha256(Path(scoring.__file__).read_bytes()).hexdigest()
    if math_version != "0.8.0" or sha != SCORING_SHA:
        raise ValueError("frozen scorer or MathVerify version drift")
    return dict(source_sha256=sha, math_verify=math_version)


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


def gemma_case(task, request, q, special, eos=None):
    ids = request["tokens"]
    trace = request["trace"]
    if (not trace or request["offer"] != q or request["stop"] not in {"eos", "cap"}
            or not 0 < len(ids) <= CAP or (request["stop"] == "cap" and len(ids) != CAP)):
        raise ValueError("incomplete Gemma frozen request")
    if eos is not None:
        ends = [i for i, token in enumerate(ids) if token in eos]
        if ends != ([len(ids)-1] if request["stop"] == "eos" else []):
            raise ValueError("Gemma terminal reason disagrees with the first committed EOS")
    for step in trace:
        if (step["decoder_F"] != 1 or not 0 < step["decoder_Q"] == step["q"] <= q
                or step["offer"] != q or step["encoder_F"] not in (0, 1)
                or step["encoder_Q"] != 256 * step["encoder_F"]):
            raise ValueError("invalid Gemma physical step bill")
    return dict(index=task["index"], dataset=task["dataset"], seed=task["seed"], cap=CAP,
                budget=q, output_ids=ids, N=sum(t not in special for t in ids),
                decoder_F=len(trace), decoder_Q=sum(s["decoder_Q"] for s in trace),
                encoder_F=sum(s["encoder_F"] for s in trace), encoder_Q=sum(s["encoder_Q"] for s in trace),
                finish=request["stop"])


def collect_gemma(runner, args):
    import torch
    from transformers import AutoProcessor

    from bdlm_serving.evaluation.frozen90 import load_tasks
    from bdlm_serving.methods.t2t.fixed_request_v1 import _execution_context, _GEMMA_EOS
    from bdlm_serving.runtime.mixedq_gemma_reference import tokenize_prompt
    from integrations.sglang.gemma_cohort import run_fixed_cohort

    tasks = load_tasks(args.workload_corpus)
    processor = AutoProcessor.from_pretrained(args.checkpoint, local_files_only=True)
    model = runner.model.hf_model
    eos = set(_GEMMA_EOS)
    special = set(processor.tokenizer.all_special_ids) | eos | {model.generation_config.pad_token_id}
    inputs = {t["index"]: tokenize_prompt(processor, t["prompt"], device=str(model.device)) for t in tasks}
    model_runner_identity = gemma_identity(args.checkpoint)
    corpus_sha = hashlib.sha256(args.workload_corpus.read_bytes()).hexdigest()
    runner.model._packed_decoder._reserve(
        (max(row["input_ids"].shape[-1] for row in inputs.values()) + CAP) * args.workload_active
    )
    runs = {}
    for q in args.fixed_tiers:
        cases = args.out.with_name(f"{args.out.stem}-q{q}-cases.jsonl")
        bill = cases.with_name(f"{args.out.stem}-q{q}-waves.jsonl")
        observed, wall, physical = [], 0., 0
        torch.cuda.reset_peak_memory_stats()
        with cases.open("x") as f, bill.open("x") as wf:
            for first in range(0, len(tasks), 15):
                cohort = tasks[first:first+15]
                specs = [(f"fixed-q{q}-{t['index']:03d}", inputs[t["index"]], q, t["seed"], CAP) for t in cohort]
                start = time.perf_counter()
                encoded = []
                def observe_encoder(_module, _args, kwargs):
                    ids = kwargs["input_ids"]
                    if ids.ndim != 2 or ids.shape[0] != 1:
                        raise RuntimeError("unexpected Gemma encoder input")
                    encoded.append(ids.shape[-1])

                hook = model.model.encoder.register_forward_pre_hook(observe_encoder, with_kwargs=True)
                try:
                    with _execution_context(model, 20261202):
                        result = run_fixed_cohort(runner, specs, max_active=args.workload_active, validate_logits=True)
                finally:
                    hook.remove()
                torch.cuda.synchronize()
                wall += time.perf_counter() - start
                physical += result["model_runner_forward_calls"]
                generation_f = 0
                for (rid, *_), task in zip(specs, cohort, strict=True):
                    case = gemma_case(task, result["requests"][rid], q, special, eos)
                    generation_f += case["encoder_F"]
                    print(json.dumps(case, separators=(",", ":")), file=f)
                    observed.append({k: v for k, v in case.items() if k != "output_ids"})
                prefills = [inputs[t["index"]]["input_ids"].shape[-1] for t in cohort]
                if Counter(encoded) != Counter(prefills + [256]*generation_f):
                    raise RuntimeError("actual native Gemma encoder calls differ from paid request events")
                print(json.dumps(dict(first=first, encoder_observations=encoded, input_prefill=prefills,
                                      physical_waves=result["waves"]), separators=(",", ":")), file=wf)
                f.flush()
                wf.flush()
                print(f"Gemma Q{q} sealed {len(observed)}/90 in {wall:.1f}s", flush=True)
        work = {k: sum(r[k] for r in observed) for k in ("decoder_F", "decoder_Q", "encoder_F", "encoder_Q")}
        stats = dict(work, requests=len(observed), finished=dict(Counter(r["finish"] for r in observed)),
                     physical_decoder_waves=physical, wall_ms=wall*1000,
                     peak_allocated_bytes=torch.cuda.max_memory_allocated())
        runs[q] = dict(stats=stats, cases=cases.name, sha256=hashlib.sha256(cases.read_bytes()).hexdigest(),
                       waves=bill.name, wave_sha256=hashlib.sha256(bill.read_bytes()).hexdigest())
        seal = cases.with_name(f"{args.out.stem}-q{q}-sealed.json")
        tmp = seal.with_suffix(".tmp")
        with tmp.open("x") as f:
            json.dump(dict(runs[q], budget=q, checkpoint=model_runner_identity, samples_sha256=corpus_sha,
                           cap=CAP, execution_path="modelrunner_cohort", gpu_uuid=str(
                               torch.cuda.get_device_properties(0).uuid)), f)
        tmp.replace(seal)
    return dict(status="pass", mode="fixed90-uniform", family="gemma", cap=CAP, runs=runs,
                samples_sha256=corpus_sha, checkpoint=model_runner_identity, execution_path="modelrunner_cohort",
                missing_tiers=sorted(set(GEMMA_TIERS)-runs.keys()),
                max_active=args.workload_active, consecutive_cohort_size=15)


def evaluate(cases, tasks, tokenizer, cut):
    from bdlm_serving.evaluation.scoring import score

    if [x["index"] for x in cases] != list(range(len(tasks))):
        raise ValueError("missing or duplicate frozen case")
    out = []
    for case, task in zip(cases, tasks):
        if case["dataset"] != task["dataset"] or case["seed"] != task["seed"] or case["cap"] != CAP:
            raise ValueError("frozen task identity differs from generation receipt")
        text = tokenizer.decode(case["output_ids"], skip_special_tokens=True)
        scored = score(text, task)
        out.append(dict(case, task_id=task["task_id"], correct=bool(scored["correct"]),
                        score_status="timeout" if scored.get("timeout") else "scored"))
    aggregates = {}
    for name, group in (("full90", out), ("original30", out[:cut])):
        tokens = sum(r["N"] for r in group)
        fs = [r["decoder_F"] + r.get("encoder_F", 0) for r in group]
        forwards = sum(fs)
        rows = sum(r["decoder_Q"] for r in group)
        aggregates[name] = dict(cases=len(group), correct=sum(r["correct"] for r in group),
                                mean_tpf=mean(r["N"]/f for r, f in zip(group, fs)),
                                pooled_tpf=tokens/forwards, token_efficiency=tokens/rows)
    return out, aggregates


def main():
    from transformers import AutoProcessor, AutoTokenizer
    from bdlm_serving.evaluation.frozen90 import load_tasks

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path, help="completed fixed90 collection receipt")
    p.add_argument("--corpus", required=True, type=Path)
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--other-run", action="append", default=[], type=Path)
    p.add_argument("--checkpoint-audit", type=Path, help="full registered shard verification receipt for Gemma")
    p.add_argument("--command-witness", type=Path, help="live command lines for older Gemma collector receipts")
    p.add_argument("--allow-partial", action="store_true", help="label and score an explicitly incomplete set")
    a = p.parse_args()
    tasks = load_tasks(a.corpus)
    corpus_sha = hashlib.sha256(a.corpus.read_bytes()).hexdigest()
    sources, routes = {}, []
    gemma = None
    identity = audit = None
    audit_sha = witness_sha = None
    commands = {}
    if a.command_witness:
        raw = a.command_witness.read_bytes()
        witness_sha = hashlib.sha256(raw).hexdigest()
        for line in raw.decode().splitlines():
            args = shlex.split(line)
            commands[Path(args[args.index("--out") + 1]).resolve()] = Path(args[args.index("--checkpoint") + 1]).resolve()
    for path in (a.run, *a.other_run):
        raw = path.read_bytes()
        run = json.loads(raw)
        this_gemma = run.get("family") == "gemma"
        if gemma is None:
            gemma = this_gemma
        if (this_gemma != gemma or run["mode"] != "fixed90-uniform" or run["status"] != "pass"
                or run["cap"] != CAP or (gemma and run["samples_sha256"] != corpus_sha)):
            raise ValueError("inconsistent registered sweep identity")
        if gemma:
            if identity is None:
                identity = gemma_identity(a.checkpoint)
                if a.checkpoint_audit is None:
                    raise ValueError("Gemma scoring needs an independent full checkpoint audit")
                audit_raw = a.checkpoint_audit.read_bytes()
                audit_sha = hashlib.sha256(audit_raw).hexdigest()
                audit = json.loads(audit_raw)
                if (audit["status"] != "all_registered_hashes_passed"
                        or audit["manifest_sha256"] != GEMMA_MANIFEST_SHA
                        or Path(audit["checkpoint"]) != a.checkpoint.resolve()):
                    raise ValueError("checkpoint audit differs from registered Gemma model")
            if run.get("checkpoint") != identity:
                if run.get("checkpoint") or commands.get(path.resolve()) != a.checkpoint.resolve():
                    raise ValueError("Gemma generation checkpoint identity is missing or differs")
            routes.append(run["packed_attention_by_layer_type"])
        for q, receipt in run["runs"].items():
            tier = int(q)
            if tier in sources or receipt["stats"]["requests"] != 90:
                raise ValueError("duplicate or incomplete budget tier")
            sources[tier] = (path, run, receipt, hashlib.sha256(raw).hexdigest())
    required = set(GEMMA_TIERS if gemma else TIERS)
    tiers = sorted(sources)
    complete = set(tiers) == required
    if (not tiers or not set(tiers).issubset(required)
            or (not complete and not a.allow_partial)
            or (gemma and any(r != routes[0] for r in routes))):
        raise ValueError("expected exactly five sealed tiers at one attention route")
    scorer = check_scorer()
    if gemma:
        tokenizer = AutoProcessor.from_pretrained(a.checkpoint, local_files_only=True).tokenizer
    else:
        tokenizer = AutoTokenizer.from_pretrained(a.checkpoint, local_files_only=True, trust_remote_code=False)
    with a.out.open("x") as fh:
        for q in tiers:
            path, run, source, run_sha = sources[q]
            raw = (path.parent / source["cases"]).read_bytes()
            if hashlib.sha256(raw).hexdigest() != source["sha256"]:
                raise ValueError("changed case receipt")
            cases = [json.loads(s) for s in raw.splitlines()]
            if any(c["budget"] != q for c in cases):
                raise ValueError("case budget differs from registered arm")
            rows, stats = evaluate(cases, tasks, tokenizer, 30)
            print(json.dumps(dict(budget=q, source_sha256=source["sha256"], summary=stats,
                                  complete_five_tiers=complete, run_sha256=run_sha, samples_sha256=corpus_sha,
                                  gpu_uuid=run.get("gpu_uuid"), scorer=scorer, checkpoint_audit_sha256=audit_sha,
                                  command_witness_sha256=witness_sha,
                                  correct_indices=[r["index"] for r in rows if r["correct"]],
                                  timeout_indices=[r["index"] for r in rows if r["score_status"] == "timeout"])),
                  file=fh, flush=True)


if __name__ == "__main__":
    main()
