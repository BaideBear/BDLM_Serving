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


def gemma_http_group(tasks, arrivals, prompts, responses, trace, *, capacity, first_wave, special, eos):
    from collections import defaultdict

    stats = summarize(arrivals, responses, trace)
    ids = {a.rid: a.index for a in arrivals}
    prefill, encoders, bills, terminal = {}, {}, defaultdict(list), {}
    last = None
    for row in trace:
        if row["kind"] == "prefill":
            encoders[row["turn"]] = [r["q"] for r in row["requests"]]
            prefill.update((r["rid"], r) for r in row["requests"])
            continue
        first_wave += 1
        if row["physical_f"] != first_wave:
            raise ValueError("missing or duplicate physical Gemma HTTP forward receipt")
        expected = encoders.pop(row["turn"], []) + [256] * sum(p["encoder_f"] for p in row["groups"])
        if Counter(row["encoder_inputs"]) != Counter(expected):
            raise ValueError("observed HTTP generation/prefill encoder work differs from its bill")
        if set(row["terminal_ids_sha256"]) != set(row["finished"]) or terminal.keys() & row["terminal_ids_sha256"].keys():
            raise ValueError("Gemma HTTP returned duplicate or unmatched terminal receipts")
        terminal.update(row["terminal_ids_sha256"])
        for p in row["groups"]:
            bills[p["rid"]].append(dict(offer=p["offer"], q=p["q"], decoder_F=1, decoder_Q=p["q"],
                                         encoder_F=p["encoder_f"], encoder_Q=p["encoder_q"]))
        last = row
    if encoders or last is None or last["pool"] != capacity or last["queued"]:
        raise RuntimeError("Gemma HTTP cohort finished with an outstanding request or KV lease")
    for rid, r in prefill.items():
        i = ids[rid]
        if (r["prompt_ids_sha256"] != hashlib.sha256(json.dumps(prompts[i]).encode()).hexdigest()
                or r["seed"] != tasks[i]["seed"] or r["cap"] != CAP):
            raise ValueError("Gemma service changed a registered prompt, seed, or generation cap")
    result = []
    for arrival, reply in zip(arrivals, responses):
        if (reply["rid"] != arrival.rid or reply["output"] != len(reply["output_ids"])
                or reply["finish"]["type"] not in ("stop", "length")):
            raise ValueError("Gemma HTTP response does not match terminal generation accounting")
        tokens = reply["output_ids"]
        if terminal.get(arrival.rid) != hashlib.sha256(json.dumps(tokens).encode()).hexdigest():
            raise ValueError("native HTTP output IDs differ from the committed Gemma generation")
        stop = "eos" if reply["finish"]["type"] == "stop" else "cap"
        if stop == "eos" and (not tokens or reply["finish"]["matched"] != tokens[-1]):
            raise ValueError("Gemma HTTP stop token differs from its generation output")
        if stop == "cap" and reply["finish"]["length"] != CAP:
            raise ValueError("Gemma HTTP end-of-length metadata differs from its registered cap")
        request = dict(tokens=tokens, trace=bills[arrival.rid], offer=arrival.budget, stop=stop)
        case = gemma_case(tasks[arrival.index], request, arrival.budget, special, eos)
        if case["encoder_F"] != (len(tokens)-1)//256:
            raise ValueError("Gemma generation encoder bill differs from its committed prior blocks")
        result.append(case)
    return result, stats, first_wave


def collect_gemma_http(proc, base, trace, args, *, call, wait_for, read_trace):
    from transformers import AutoProcessor

    from bdlm_serving.evaluation.frozen90 import load_tasks
    from bdlm_serving.methods.t2t.fixed_request_v1 import _GEMMA_EOS
    from bdlm_serving.runtime.mixedq_gemma_reference import tokenize_prompt

    tasks = load_tasks(args.frozen_corpus)
    processor = AutoProcessor.from_pretrained(args.checkpoint, local_files_only=True)
    prompts = {t["index"]: tokenize_prompt(processor, t["prompt"], device="cpu")["input_ids"][0].tolist() for t in tasks}
    seeds = {t["index"]: t["seed"] for t in tasks}
    eos = set(_GEMMA_EOS)
    pad = json.loads((args.checkpoint/"generation_config.json").read_text())["pad_token_id"]
    special = set(processor.tokenizer.all_special_ids) | eos | {pad}
    capacity = {"request_rows": args.max_active, "kv_slots": args.kv_slots}
    identity = gemma_identity(args.checkpoint)
    corpus_sha = hashlib.sha256(args.frozen_corpus.read_bytes()).hexdigest()
    routes = {"sliding_attention": args.backend, "full_attention": args.gemma_full_backend}
    physical_route = f"{args.backend}/{args.gemma_full_backend}"
    gpu = (args.out.parent/"gpu.uuid").read_text().strip()
    wait_for(proc, lambda: call(base, "/health", timeout=2)[0] == 200, 280)
    source = dict(family="gemma", cap=CAP, mode="fixed90-uniform", samples_sha256=corpus_sha,
                  checkpoint=identity, execution_path="sglang_http", packed_attention_by_layer_type=routes,
                  gpu_uuid=gpu, consecutive_cohort_size=15, max_active=args.max_active, kv_slots=args.kv_slots)
    runs, count, physical = {}, 0, 0
    for q in args.fixed_tiers:
        cases = args.out.with_name(f"{args.out.stem}-q{q}-cases.jsonl")
        wave_start = physical
        observed, wall, peak = [], 0., 0
        with cases.open("x") as f:
            for first in range(0, len(tasks), 15):
                arrivals = [FixedArrival(t["index"], t["dataset"], 0, q, CAP) for t in tasks[first:first+15]]
                responses = run_http(base, call, arrivals, prompts, capture_output=True, seeds=seeds, timeout=900)
                rows = read_trace(trace)
                cohort_trace = rows[count:]
                count = len(rows)
                if any(r["backend"] != physical_route for r in cohort_trace):
                    raise ValueError("Gemma request trace changed its observed attention route")
                output, stats, physical = gemma_http_group(tasks, arrivals, prompts, responses, cohort_trace,
                    capacity=capacity, first_wave=physical, special=special, eos=eos)
                wall += stats["wall_ms"]
                peak = max(peak, *(r["peak_allocated_bytes"] for r in cohort_trace if r["kind"] == "decoder"))
                observed.extend({k:v for k,v in row.items() if k!="output_ids"} for row in output)
                for row in output:
                    print(json.dumps(row, separators=(",", ":")), file=f)
                f.flush()
                print(f"Gemma HTTP Q{q} sealed {len(observed)}/90 in {wall/1000:.1f}s", flush=True)
        work = {k:sum(r[k] for r in observed) for k in ("decoder_F", "decoder_Q", "encoder_F", "encoder_Q")}
        stats = dict(work, requests=len(observed), finished=dict(Counter(r["finish"] for r in observed)),
                     physical_decoder_waves=physical-wave_start, wall_ms=wall, peak_allocated_bytes=peak)
        runs[q] = dict(stats=stats, cases=cases.name, sha256=hashlib.sha256(cases.read_bytes()).hexdigest())
        seal = args.out.with_name(f"{args.out.stem}-q{q}-sealed.json")
        tmp = seal.with_suffix(".tmp")
        with tmp.open("x") as f:
            json.dump(dict(source, status="pass", runs={q:runs[q]}, budget=q), f)
        tmp.replace(seal)
    try:
        flush = call(base, "/flush_cache", {}, timeout=90)[0]
    except TimeoutError:
        flush = "timeout"
    return dict(source, status="pass", runs=runs, cache_flush=flush,
                trace_sha256=hashlib.sha256(trace.read_bytes()).hexdigest())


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


def load_prior(paths, score_path, corpus_sha):
    prior = {}
    for path in paths:
        run = json.loads(path.read_bytes())
        if (run["status"] != "pass" or run["mode"] != "fixed90-uniform" or run["family"] != "gemma"
                or run.get("execution_path", "modelrunner_cohort") != "modelrunner_cohort"
                or run["samples_sha256"] != corpus_sha or run["cap"] != CAP):
            raise ValueError("prior regression is not the registered in-process Gemma cohort")
        for q, row in run["runs"].items():
            if int(q) in prior:
                raise ValueError("duplicate budget in prior regressions")
            raw = (path.parent/row["cases"]).read_bytes()
            if hashlib.sha256(raw).hexdigest() != row["sha256"]:
                raise ValueError("prior regression case digest changed")
            prior[int(q)] = (row["sha256"], [json.loads(line) for line in raw.splitlines()])
    scored = {}
    for line in score_path.read_bytes().splitlines():
        row = json.loads(line)
        q = row["budget"]
        if (q in scored or q not in prior or row["source_sha256"] != prior[q][0]
                or row["samples_sha256"] != corpus_sha or not row["complete_five_tiers"]):
            raise ValueError("prior scores do not correspond to the complete original case receipts")
        scored[q] = row["correct_indices"]
    if set(prior) != set(scored) or set(prior) != set(GEMMA_TIERS):
        raise ValueError("incomplete prior regression comparator")
    return {q:(prior[q][1], set(scored[q])) for q in prior}


def compare_prior(current, baseline, correct_before):
    if len(current) != len(baseline):
        raise ValueError("different case counts in prior regression")
    details = []
    for now, before in zip(current, baseline):
        if any(now[k] != before[k] for k in ("index", "dataset", "seed", "cap", "budget")):
            raise ValueError("baseline and current regression used different frozen cases")
        a, b = before["output_ids"], now["output_ids"]
        first = next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y), min(len(a),len(b)) if len(a)!=len(b) else None)
        details.append(dict(index=now["index"], prior_correct=now["index"] in correct_before,
                            http_correct=now["correct"], first_token_difference=first,
                            stop_before=before["finish"], stop_http=now["finish"],
                            delta_decoder_F=now["decoder_F"]-before["decoder_F"],
                            delta_decoder_Q=now["decoder_Q"]-before["decoder_Q"],
                            delta_encoder_F=now["encoder_F"]-before["encoder_F"]))
    summary = {}
    for label, rows in (("full90",details),("original30",details[:30])):
        summary[label] = dict(exact_ids=sum(r["first_token_difference"] is None for r in rows),
                              fixed=sum(not r["prior_correct"] and r["http_correct"] for r in rows),
                              regressed=sum(r["prior_correct"] and not r["http_correct"] for r in rows),
                              changed_termination=sum(r["stop_before"]!=r["stop_http"] for r in rows))
    return dict(summary=summary, details=details)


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
    p.add_argument("--prior-run", action="append", default=[], type=Path)
    p.add_argument("--prior-scores", type=Path, help="sealed in-process Gemma scores for paired error transitions")
    a = p.parse_args()
    tasks = load_tasks(a.corpus)
    corpus_sha = hashlib.sha256(a.corpus.read_bytes()).hexdigest()
    sources, routes = {}, []
    execution_paths = set()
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
            execution_paths.add(run.get("execution_path", "modelrunner_cohort"))
            if run.get("execution_path") == "sglang_http" and "trace_sha256" in run:
                if hashlib.sha256(path.with_suffix(".jsonl").read_bytes()).hexdigest() != run["trace_sha256"]:
                    raise ValueError("Gemma HTTP physical audit trace digest changed")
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
            or (gemma and (len(execution_paths) != 1 or any(r != routes[0] for r in routes)))):
        raise ValueError("expected exactly five sealed tiers at one attention route and execution path")
    scorer = check_scorer()
    if bool(a.prior_run) != bool(a.prior_scores) or (a.prior_scores and execution_paths != {"sglang_http"}):
        p.error("prior comparison requires HTTP Gemma receipts and both prior cohort receipts and scores")
    prior = load_prior(a.prior_run, a.prior_scores, corpus_sha) if a.prior_scores else None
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
            pair = compare_prior(rows, *prior[q]) if prior else None
            print(json.dumps(dict(budget=q, source_sha256=source["sha256"], summary=stats,
                                  complete_five_tiers=complete, run_sha256=run_sha, samples_sha256=corpus_sha,
                                  gpu_uuid=run.get("gpu_uuid"), scorer=scorer, checkpoint_audit_sha256=audit_sha,
                                  execution_path=run.get("execution_path", "modelrunner_cohort" if gemma else "sglang_http"),
                                  prior_comparison=pair,
                                  command_witness_sha256=witness_sha,
                                  correct_indices=[r["index"] for r in rows if r["correct"]],
                                  timeout_indices=[r["index"] for r in rows if r["score_status"] == "timeout"])),
                  file=fh, flush=True)


if __name__ == "__main__":
    main()
