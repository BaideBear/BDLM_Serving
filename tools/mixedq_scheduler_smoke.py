"""Exercise the opt-in SRT queue through loopback HTTP on one guarded H800."""
import argparse
import hashlib
import json
import math
import os
import signal
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from tools.mixedq_llada_runner import check_checkpoint, check_checkout, ROOT


def call(base, route, payload=None, timeout=20):
    data = json.dumps(payload).encode() if payload is not None else None
    request = Request(base + route, data, headers={"Content-Type": "application/json"})
    try:
        with urlopen(request, timeout=timeout) as reply:
            text = reply.read()
            return reply.status, json.loads(text) if text.startswith(b"{") else text.decode()
    except HTTPError as exc:
        return exc.code, exc.read().decode()


def read_trace(path):
    if not path.exists():
        return []
    lines = path.read_text().splitlines(keepends=True)
    return [json.loads(line) for line in lines if line.endswith("\n")]


def wait_for(proc, predicate, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"loopback SGLang exited rc={proc.returncode}")
        try:
            result = predicate()
            if result:
                return result
        except (URLError, TimeoutError):
            pass
        time.sleep(.005)
    raise TimeoutError("SGLang did not reach the expected queue state")


def stop(proc):
    # The HTTP subprocess owns its own process group. A failed launch can
    # leave scheduler/detokenizer children after the HTTP leader exits.
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        proc.wait()
        return
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    proc.wait()


def interrupted(signum, _frame):
    raise InterruptedError(f"stopped by signal {signum}")


def run(args):
    import torch

    if torch.cuda.device_count() != 1 or "H800" not in torch.cuda.get_device_name():
        raise RuntimeError("requires one H800 from the handoff guard")
    gemma = args.family == "gemma"
    if gemma:
        from tools.mixedq_frozen_eval import gemma_identity

        gemma_identity(args.checkpoint)
    else:
        check_checkpoint(args.checkpoint, ROOT / "benchmarks/checkpoints/llada21.json")
    ns = check_checkout(args.checkout, require_transport=True)
    import sglang

    if Path(sglang.__file__).resolve() != ns.resolve():
        raise RuntimeError("child must use the pinned and patched SGLang checkout")
    patch = ROOT / "integrations/sglang/0003-bdlm-mixedq-scheduler.patch"
    subprocess.run(["git", "-C", str(args.checkout), "apply", "--reverse", "--check", str(patch)], check=True)
    if gemma:
        subprocess.run(["git", "-C", str(args.checkout), "apply", "--reverse", "--check",
                        str(patch.with_name("0004-bdlm-gemma-service.patch"))], check=True)
        if os.environ.get("BDLM_MIXEDQ_GEMMA_INDEX_POOL") == "1":
            subprocess.run(["git", "-C", str(args.checkout), "apply", "--reverse", "--check",
                            str(patch.with_name("0007-bdlm-gemma-slot-index-pool.patch"))], check=True)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    trace = args.out.with_suffix(".jsonl")
    log = args.out.with_suffix(".server.log")
    live = args.profile is not None or args.fixed90
    cmd = [sys.executable, "-m", "sglang.launch_server", "--model-path", str(args.checkpoint),
           "--host", "127.0.0.1", "--port", str(port), "--dtype", "bfloat16",
           "--attention-backend", "torch_native" if gemma else "triton", "--disable-cuda-graph", "--disable-radix-cache",
           "--disable-overlap-schedule", "--disable-custom-all-reduce",
           "--max-total-tokens", str(args.kv_slots if live else (4096 if gemma else 2048)),
           "--max-running-requests", str(args.max_active if live else (1 if args.queue_check else 4)),
           "--mem-fraction-static", "0.8", "--skip-server-warmup"]
    env = dict(os.environ, BDLM_MIXEDQ_BACKEND="gemma" if gemma else args.backend, BDLM_MIXEDQ_TRACE=str(trace),
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    if gemma:
        cmd += ["--disable-hybrid-swa-memory", "--model-impl", "sglang"]
        env.update(SGLANG_EXTERNAL_MODEL_PACKAGE="integrations.sglang", BDLM_MIXEDQ_GEMMA_SLIDING=args.backend,
                   BDLM_MIXEDQ_GEMMA_FULL=args.gemma_full_backend)
        if args.fixed90:
            env["BDLM_MIXEDQ_FROZEN90"] = "1"
    else:
        cmd.append("--trust-remote-code")
    if args.llada_plan:
        env["BDLM_MIXEDQ_PROFILE"] = "1"
        env["BDLM_MIXEDQ_SINGLE_PLAN"] = "1" if args.llada_plan == "single" else "0"
    if args.budget_check in ("external", "dynamic"):
        budget_trace = args.out.with_suffix(".budget.json")
        config = dict(schema="mixedq-budget-trace-v1", requests={
            rid: schedule for rid, _, _, _, schedule in budget_cases(args.family, args.budget_check)
        })
        if args.budget_check == "dynamic":
            from bdlm_serving.runtime.mixedq_gemma_dynamic import CONTRACT

            config["request_contract"] = CONTRACT
        with budget_trace.open("x") as fp:
            json.dump(config, fp, sort_keys=True)
        env["BDLM_MIXEDQ_BUDGET_TRACE"] = str(budget_trace)
    elif args.budget_check == "fixed":
        env.pop("BDLM_MIXEDQ_BUDGET_TRACE", None)
    if args.queue_check:
        cmd += ["--max-queued-requests", "1"]
    if live or gemma or args.budget_check:
        # Readiness checks must not introduce unregistered one-token requests
        # into the measured workload. The standalone smoke still uses them.
        env["SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION"] = "false"
    with log.open("x") as fp:
        previous = signal.signal(signal.SIGTERM, interrupted)
        proc = None
        try:
            proc = subprocess.Popen(cmd, env=env, stdout=fp, stderr=subprocess.STDOUT, start_new_session=True)
            if args.fixed90:
                from tools.mixedq_frozen_eval import collect, collect_gemma_http

                collector = collect_gemma_http if gemma else collect
                return collector(proc, base, trace, args, call=call, wait_for=wait_for, read_trace=read_trace)
            if live:
                return registered_workload(proc, base, trace, args)
            if args.budget_check:
                return exercise_budget(proc, base, trace, args)
            if args.queue_check:
                return exercise_queue(proc, base, trace, args.backend)
            return exercise(proc, base, trace, args)
        finally:
            try:
                if proc is not None:
                    stop(proc)
            finally:
                signal.signal(signal.SIGTERM, previous)


def budget_cases(family, mode):
    long = "List each integer from 1 through 500 in ascending order. Put one number on each line."
    short = "Answer with one word. What is the capital of France?"
    if family == "gemma":
        fixed = [(f"vector-q{q}", short, q, 512,
                  dict(prefix=[], after=q, permit_head_only_2b=q == 512))
                 for q in (32, 64, 128, 256, 512)]
        if mode == "dynamic":
            fixed.extend([
                ("vector-switch", short, 512, 512,
                 dict(prefix=[512, 32, 512, 64, 128, 256], after=512, permit_head_only_2b=True)),
                ("vector-late", "Answer with one word. What is the capital of Italy?", 256, 512,
                 dict(prefix=[], after=256)),
            ])
        return fixed
    return [
        ("vector-switch", long, 32, 512, dict(prefix=[64, 4, 64, 8, 16], after=32)),
        ("vector-late", short, 8, 64, dict(prefix=[], after=8)),
    ]


def exercise_budget(proc, base, trace, args):
    cases = budget_cases(args.family, args.budget_check)
    external = args.budget_check != "fixed"
    wait_for(proc, lambda: call(base, "/health", timeout=2)[0] == 200, 280)

    def generate(case):
        rid, prompt, q, cap, _ = case
        status, reply = call(base, "/generate", dict(rid=rid, text=prompt, stream=False,
            sampling_params=dict(temperature=0, max_new_tokens=cap, custom_params={"bdlm_q_budget": q})),
            timeout=180)
        if status != 200 or reply["meta_info"]["finish_reason"]["type"] not in ("stop", "length"):
            raise RuntimeError(f"external budget fixture {rid} did not complete normally")
        return dict(finish=reply["meta_info"]["finish_reason"],
                    output_sha256=hashlib.sha256(json.dumps(reply["output_ids"]).encode()).hexdigest(),
                    output_tokens=len(reply["output_ids"]))

    if args.family == "llada21":
        with ThreadPoolExecutor(max_workers=2) as clients:
            first = clients.submit(generate, cases[0])
            wait_for(proc, lambda: any(r["kind"] == "decoder" for r in read_trace(trace)), 40)
            second = clients.submit(generate, cases[1])
            results = [first.result(), second.result()]
    elif args.budget_check == "dynamic":
        # Preserve the one-request geometry of the frozen five-tier reference.
        results = [generate(case) for case in cases[:-2]]
        with ThreadPoolExecutor(max_workers=2) as clients:
            first = clients.submit(generate, cases[-2])
            wait_for(proc, lambda: any(g["rid"] == "vector-switch" for row in read_trace(trace)
                                      for g in row.get("groups", ())), 40)
            second = clients.submit(generate, cases[-1])
            results.extend((first.result(), second.result()))
    else:
        # Fix the physical cohort at one request to compare seeded IDs across runs.
        results = [generate(case) for case in cases]
    if call(base, "/flush_cache", {}, timeout=90)[0] != 200:
        raise RuntimeError("budget replay did not return all requests and leases")
    rows = [r for r in read_trace(trace) if r["kind"] == "decoder"]
    runtime_evidence = {}
    expected_storage = os.environ.get("BDLM_MIXEDQ_GEMMA_LOGIT_STORAGE")
    if args.family == "gemma" and expected_storage is not None:
        if any(row.get("logit_storage") != expected_storage for row in rows):
            raise RuntimeError("Gemma decoder did not report the selected logit storage in every wave")
        runtime_evidence["logit_storage"] = expected_storage
    if args.family == "gemma":
        from tools.mixedq_live_workload import gemma_admission_coverage

        runtime_evidence["decoder_admission"] = gemma_admission_coverage(rows)
        for env, field in (
            ("BDLM_MIXEDQ_GEMMA_REUSE_CANONICAL", "canonical_plan_reused"),
            ("BDLM_MIXEDQ_GEMMA_SHARE_ENCODER_REQUIREMENTS", "encoder_requirements_shared"),
        ):
            expected = os.environ.get(env)
            if expected is not None:
                if any(row.get(field) is not (expected == "1") for row in rows):
                    raise RuntimeError(f"Gemma decoder did not report {env} in every wave")
                runtime_evidence[f"{field}_waves"] = sum(row[field] for row in rows)
    cap = {"request_rows": 4, "kv_slots": 4096 if args.family == "gemma" else 2048}
    if not rows or rows[-1]["pool"] != cap:
        raise RuntimeError("external budget replay leaked allocator capacity")
    requests = {}
    for (rid, _, fixed, _, schedule), output in zip(cases, results):
        calls = [g for row in rows for g in row["groups"] if g["rid"] == rid]
        expected = [schedule["prefix"][i] if i < len(schedule["prefix"]) else schedule["after"]
                    for i in range(len(calls))] if external else [fixed] * len(calls)
        if not calls or [g["offer"] for g in calls] != expected or any(not 0 < g["q"] <= g["offer"] for g in calls):
            raise RuntimeError(f"external offer or physical Q differs for {rid}")
        if external and [g["budget_state"]["revision"] for g in calls] != list(range(len(calls))):
            raise RuntimeError(f"external budget revisions do not reconcile for {rid}")
        groups = [dict({k: v for k, v in g.items() if k != "query_upper_bound"}, budget_state=None) for g in calls]
        requests[rid] = dict(output, F=len(calls), Q=sum(g["q"] for g in calls),
                             wave_sha256=hashlib.sha256(json.dumps(groups, sort_keys=True).encode()).hexdigest(),
                             encoder_F=sum(g.get("encoder_f", 0) for g in calls))
        if args.family == "llada21" and external and rid == "vector-switch":
            joint, low, resumed = calls[:3]
            a, b, c = (g["budget_state"] for g in (joint, low, resumed))
            if (len({g["prefix"] for g in calls[:3]}) != 1 or not b["parked"] or b["successor_resident"] is False
                    or b["successor_slots"] != c["successor_slots"] or len(c["successor_slots"]) != 32
                    or not set(c["successor_slots"]) <= set(a["writes"]) & set(c["writes"])
                    or set(b["writes"]) & set(b["successor_slots"])
                    or [len(g["parts"]) for g in calls[:3]] != [2, 1, 2]):
                raise RuntimeError("real trace did not prove same-block Q64 -> Q4 -> Q64 with parked KV")
            requests[rid]["same_head_switch"] = [dict(offer=g["offer"], actual_q=g["q"],
                phase=g["phase"], head=g["prefix"], parked=g["budget_state"]["parked"],
                revision=g["budget_state"]["revision"], k=g["k"]) for g in calls[:3]]
        if args.budget_check == "dynamic" and rid == "vector-switch":
            joint, low, resumed = calls[:3]
            a, b, c = (g["budget_state"] for g in (joint, low, resumed))
            if (len({g["epoch"] for g in calls[:3]}) != 1 or b["parked_successor"] is None
                    or a["projection_writes"] != c["projection_writes"]
                    or not set(b["projection_writes"]) <= set(a["projection_writes"][:256])
                    or [g["q"] for g in calls[:3]] != [512, 32, 512]
                    or set(b["withheld_dirty"]) & set(b["visible_canvas"])):
                raise RuntimeError("Gemma did not park and resume the same physical successor")
            requests[rid]["switch"] = [dict(offer=g["offer"], actual_q=g["q"], epoch=g["epoch"],
                parked=g["budget_state"]["parked_successor"], route=g["route"],
                withheld_dirty=len(g["budget_state"]["withheld_dirty"])) for g in calls[:6]]
    mixed_waves = sum(len({g["offer"] for g in row["groups"]}) > 1 for row in rows)
    if args.family == "llada21" and not mixed_waves:
        raise RuntimeError("the asynchronous requests never had unlike offers in one native forward")
    if args.budget_check == "dynamic" and not mixed_waves:
        raise RuntimeError("Gemma schedules never shared a mixed-offer native forward")
    return dict(status="pass", mode=args.budget_check, family=args.family, backend=args.backend,
                requests=requests, mixed_waves=mixed_waves, physical_waves=len(rows), pool=cap,
                trace_sha256=hashlib.sha256(trace.read_bytes()).hexdigest(),
                budget_trace_sha256=hashlib.sha256(trace.with_suffix(".budget.json").read_bytes()).hexdigest()
                if external else None, **runtime_evidence)


def exercise(proc, base, trace, args):
    wait_for(proc, lambda: call(base, "/health", timeout=2)[0] == 200, 220)
    gemma = args.family == "gemma"
    first_q, late_q, cancel_q, reuse_q = (32, 512, 64, 128) if gemma else (4, 64, 8, 16)

    def generate(rid, prompt, q, cap):
        payload = {"text": prompt} if isinstance(prompt, str) else {"input_ids": prompt}
        return call(base, "/generate", dict(rid=rid, **payload, stream=False,
                    sampling_params=dict(temperature=0, max_new_tokens=cap, custom_params={"bdlm_q_budget": q})),
                    timeout=120)

    def seen(predicate):
        return next((r for r in read_trace(trace) if predicate(r)), None)

    long = "Write each integer from 1 through 500 on its own line, in order, without skipping any."
    short = "Reply with only one word. What is the capital of France?"
    with ThreadPoolExecutor(max_workers=3) as pool:
        a = pool.submit(generate, "bdlm-first", long, first_q, 512)

        def first_or_rejected():
            if a.done() and a.result()[0] != 200:
                raise RuntimeError(f"first request was rejected: {a.result()}")
            return seen(lambda r: "bdlm-first" in r.get("admitted", []))

        first = wait_for(proc, first_or_rejected, 30)
        b = pool.submit(generate, "bdlm-late", short, late_q, 512 if gemma else 64)
        c = pool.submit(generate, "bdlm-cancel", long + " Do not stop early.", cancel_q, 512)
        mixed = wait_for(proc, lambda: seen(lambda r: len({g["q"] for g in r.get("groups", [])}) > 1
                         and len({tuple(g["k"]) for g in r["groups"]}) > 1
                         and {"bdlm-first", "bdlm-late"} <= {g["rid"] for g in r["groups"]}), 40)
        wait_for(proc, lambda: seen(lambda r: "bdlm-cancel" in r.get("admitted", [])), 35)
        if call(base, "/abort_request", {"rid": "bdlm-cancel"})[0] != 200:
            raise RuntimeError("native abort endpoint rejected request")
        aborted = wait_for(proc, lambda: seen(lambda r: "bdlm-cancel" in r.get("rids", [])), 35)
        results = [a.result(timeout=120), b.result(timeout=120), c.result(timeout=120)]
    post = generate("bdlm-reuse", "Reply with a single digit. What is two plus two?", reuse_q, 256 if gemma else 32)
    invalid = generate("bdlm-invalid-q", short, 6, 256 if gemma else 8)
    if not all(response[0] == 200 for response in (*results[:2], post)) or invalid[0] != 400:
        raise RuntimeError(f"unexpected native status: {[r[0] for r in (*results, post, invalid)]}")
    if mixed["turn"] <= first["turn"]:
        raise RuntimeError("late request was not admitted during live decoding")
    gemma_checks = {}
    if gemma:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
        ids = tokenizer(short)["input_ids"]
        # The invalid cap is rejected at ingress. The same ID must be reusable.
        bad_cap = generate("bdlm-cap", short, 256, 32)
        text = generate("bdlm-cap", short, 256, 256)
        ids_reply = generate("bdlm-token-ids", ids, 256, 256)
        if [bad_cap[0], text[0], ids_reply[0]] != [400, 200, 200] or text[1]["output_ids"] != ids_reply[1]["output_ids"]:
            raise RuntimeError("Gemma input token or abort-cleanup parity failed")
        digest = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
        for rid in ("bdlm-cap", "bdlm-token-ids"):
            observed = seen(lambda r: any(p["rid"] == rid for p in r.get("requests", ())))
            if not observed or not any(p["rid"] == rid and p["prompt_ids_sha256"] == digest for p in observed["requests"]):
                raise RuntimeError("native tokenizer produced a different prompt")
        gemma_checks = dict(tokenizer_prompt_sha256=digest, same_tokens_for_text_and_ids=True,
                            ingress_invalid_cap_status=bad_cap[0], reuse_after_invalid_cap_status=text[0])
    if call(base, "/flush_cache", {})[0] != 200:
        raise RuntimeError("native cache flush could not run after all Mixed-Q owners retired")
    rows = read_trace(trace)
    if any(g["rid"] == "bdlm-cancel" for r in rows if r["turn"] > aborted["turn"] for g in r.get("groups", [])):
        raise RuntimeError("aborted request re-entered the next physical wave")
    return dict(status="pass", family=args.family, backend=args.backend, first_turn=first["turn"], mixed=mixed, cancellation=aborted,
                last_pool=rows[-1]["pool"], decoder_turns=sum(r["kind"] == "decoder" for r in rows),
                http_status=[x[0] for x in (*results, post, invalid)],
                completion=[x[1]["meta_info"]["finish_reason"] for x in (*results[:2], post)],
                trace_sha256=hashlib.sha256(trace.read_bytes()).hexdigest(), **gemma_checks)


def workload_inputs(args):
    from tools.mixedq_live_workload import make_arrivals, registered_tasks

    if getattr(args, "timedb_inputs", None):
        from dataclasses import replace
        from bdlm_serving.runtime.mixedq_timedb import fingerprint

        rows = [json.loads(line) for line in args.timedb_inputs.read_text().splitlines()]
        if (not rows or len({r["prompt_sha256"] for r in rows}) != len(rows)
                or any(r["split"] != "service" or r["prompt_sha256"] != fingerprint(r["token_ids"])
                       or r["prompt_len"] != len(r["token_ids"]) for r in rows)):
            raise ValueError("HTTP TimeDB workload needs unique fixed inputs from the service split")
        tasks = {i: dict(dataset="timedb-service") for i in range(len(rows))}
        arrivals = make_arrivals(tasks, args.family, args.profile, limit=args.limit,
                                 interval_ms=args.interval_ms, start=args.workload_start)
        arrivals = [replace(a, cap=rows[a.index]["cap"]) for a in arrivals]
        prompts = {a.index: rows[a.index]["token_ids"] for a in arrivals}
        seeds = {a.index: rows[a.index]["seed"] for a in arrivals} if args.family == "gemma" else None
        return arrivals, prompts, seeds

    tasks = registered_tasks(args.frozen_corpus, args.extension_corpus)
    arrivals = make_arrivals(tasks, args.family, args.profile, limit=args.limit, interval_ms=args.interval_ms,
                             start=getattr(args,"workload_start",0))
    seeds = None
    if args.family == "gemma":
        from transformers import AutoProcessor
        from bdlm_serving.runtime.mixedq_gemma_reference import tokenize_prompt

        processor = AutoProcessor.from_pretrained(args.checkpoint, local_files_only=True)
        prompts = {a.index: tokenize_prompt(processor, tasks[a.index]["prompt"], device="cpu")["input_ids"][0].tolist()
                   for a in arrivals}
        seeds = {a.index: tasks[a.index]["seed"] for a in arrivals}
    else:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True, trust_remote_code=False)
        prompts = {a.index: tokenizer.apply_chat_template(
            [{"role": "user", "content": tasks[a.index]["prompt"]}], tokenize=True, add_generation_prompt=True,
        ) for a in arrivals}
    return arrivals, prompts, seeds


def workload_receipt(trace, args, arrivals, prompts, responses):
    from tools.mixedq_live_workload import gemma_admission_coverage, summarize

    rows = read_trace(trace)
    stats = summarize(arrivals, responses, rows)
    if args.family == "gemma":
        observed = {r["rid"]: r["prompt_ids_sha256"] for row in rows if row["kind"] == "prefill" for r in row["requests"]}
        expected = {a.rid: hashlib.sha256(json.dumps(prompts[a.index]).encode()).hexdigest() for a in arrivals}
        if expected != observed:
            raise RuntimeError("Gemma mixed service altered registered input IDs")
        dec = [row for row in rows if row["kind"] == "decoder"]
        if ([row["physical_f"] for row in dec] != list(range(1, len(dec)+1))
                or dec[-1]["pool"] != {"request_rows": args.max_active, "kv_slots": args.kv_slots}):
            raise RuntimeError("Gemma service lost physical waves or SGLang leases")
        stats.update(peak_queue=max(len(row["queued"]) for row in dec),
                     **gemma_admission_coverage(dec),
                     five_tier_waves=sum(len({g["offer"] for g in row["groups"]}) == 5 for row in dec),
                     generation_encoder_f=sum(g["encoder_f"] for row in dec for g in row["groups"]),
                     generation_encoder_q=sum(g["encoder_q"] for row in dec for g in row["groups"]))
    timed = [row["timing"] for row in rows if "timing" in row]
    if timed and ([r["sample"] for r in timed] != list(range(1, stats["waves"]+1))
                  or not all(0 < r["forward_cuda_ms"] <= r["iteration_wall_ms"] for r in timed)):
        raise RuntimeError("invalid or missing registered GPU timing samples")
    detail = os.environ.get("BDLM_MIXEDQ_PROFILE_DETAIL") == "1"
    if detail:
        layers = 30 if args.family == "gemma" else 20
        if not timed:
            raise RuntimeError("no detailed timing samples")
        for sample in timed:
            counts = sample["phase_device_calls"]
            durations = sample["phase_device_ms"]
            if (counts.keys() != durations.keys() or counts.get("kv_write") != layers
                    or sum(n for k, n in counts.items() if k.startswith("attention.")) != layers
                    or any(not math.isfinite(d) or d < 0 for d in durations.values())):
                raise RuntimeError("the detailed timing sample does not cover every model layer")
    if args.llada_plan:
        if not timed or any(not r.get("phase_wall_ms") or
                            abs(sum(r["phase_wall_ms"].values())-r["iteration_wall_ms"]) > .001 for r in timed):
            raise RuntimeError("plan comparison needs a complete timed phase receipt")
        if rows[-1]["pool"] != {"request_rows": args.max_active, "kv_slots": args.kv_slots}:
            raise RuntimeError("LLaDA plan comparison did not restore the SGLang pools")
    return dict(status="timing_validated" if timed else "responses_validated", family=args.family,
                backend=args.backend, mode="registered-arrivals", profile=args.profile, timed_iterations=bool(timed),
                interval_override_ms=args.interval_ms, max_active=args.max_active, kv_slots=args.kv_slots, stats=stats,
                trace_sha256=hashlib.sha256(trace.read_bytes()).hexdigest(),
                **({"detail_timing_validated": True} if detail else {}),
                **({"llada_plan": args.llada_plan} if args.llada_plan else {}))


def registered_workload(proc, base, trace, args):
    from dataclasses import asdict

    from tools.mixedq_live_workload import run_http

    arrivals, prompts, seeds = workload_inputs(args)
    startup_timeout = 480 if args.family == "gemma" else 220
    wait_for(proc, lambda: call(base, "/health", timeout=2)[0] == 200, startup_timeout)
    responses = run_http(base, call, arrivals, prompts, seeds=seeds, capture_output=bool(args.llada_plan),
                         timeout=900 if seeds is not None else 300)
    with args.out.with_suffix(".http.json").open("x") as fp:
        json.dump(dict(arrivals=[asdict(a) for a in arrivals], responses=responses), fp, allow_nan=False)
    receipt = workload_receipt(trace, args, arrivals, prompts, responses)
    if receipt["timed_iterations"]:
        with trace.with_suffix(".profile.json").open("x") as fp:
            json.dump(receipt, fp, allow_nan=False)
    if getattr(args, "timedb_inputs", None):
        receipt["service_input_sha256"] = hashlib.sha256(args.timedb_inputs.read_bytes()).hexdigest()
    if call(base, "/flush_cache", {}, timeout=90)[0] != 200:
        raise RuntimeError("SGLang pools were not idle after the registered workload")
    return dict(receipt, status="pass")


def exercise_queue(proc, base, trace, backend):
    """Backpressure and cancellation before a request has any device lease."""
    wait_for(proc, lambda: call(base, "/health", timeout=2)[0] == 200, 220)

    def generate(rid, text, q, cap):
        return call(base, "/generate", dict(rid=rid, text=text, stream=False, sampling_params=dict(
            temperature=0, max_new_tokens=cap, custom_params={"bdlm_q_budget": q})), timeout=160)

    def first(predicate):
        return next((row for row in read_trace(trace) if predicate(row)), None)

    short = "Reply with only one word. What is the capital of France?"
    long = "Write the integers 1 through 5000 on separate lines, in ascending order. Do not skip any."
    with ThreadPoolExecutor(max_workers=2) as clients:
        active = clients.submit(generate, "queue-active", long, 32, 1024)
        wait_for(proc, lambda: first(lambda r: "queue-active" in r.get("admitted", ())), 30)
        waiting = clients.submit(generate, "queue-waiting", short, 256, 256)
        backpressure = wait_for(proc, lambda: first(lambda r: "queue-waiting" in r.get("queued", ())), 30)
        overflow_status, _ = generate("queue-overflow", short, 256, 256)
        if overflow_status != 503 or call(base, "/abort_request", {"rid": "queue-waiting"})[0] != 200:
            raise RuntimeError("native queue did not limit or cancel the waiting request")
        status, reply = waiting.result(timeout=30)
        if (status != 200 or reply["meta_info"]["finish_reason"]["type"] != "abort"
                or first(lambda r: "queue-waiting" in r.get("admitted", ()))):
            raise RuntimeError("cancelled waiting request obtained a lease or failed to return an abort")
        reused = clients.submit(generate, "queue-waiting", short, 256, 256)
        statuses = [active.result(timeout=160)[0], reused.result(timeout=45)[0]]
    rows = read_trace(trace)
    final = rows[-1]["pool"]
    if (statuses != [200, 200] or final != {"request_rows": 1, "kv_slots": 4096}
            or call(base, "/flush_cache", {})[0] != 200):
        raise RuntimeError("queue remained blocked after cancellation or native pool did not recover")
    return dict(status="pass", backend=backend, family="gemma", mode="queued-abort",
                first_waiting_turn=backpressure["turn"], waiting_pool=backpressure["pool"],
                overflow_status=overflow_status, waiting_finish="abort", new_owner_http_status=statuses[1],
                final_pool=final, trace_sha256=hashlib.sha256(trace.read_bytes()).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("flashinfer_fa2", "sgl_fa3"))
    parser.add_argument("--family", choices=("llada21", "gemma"), default="llada21")
    parser.add_argument("--gemma-full-backend", choices=("sglang_triton", "sglang_triton_bucketed", "sglang_triton_compact"),
                        default="sglang_triton")
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--checkout", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    from tools.mixedq_live_workload import PROFILES

    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--profile", choices=PROFILES)
    mode.add_argument("--fixed90", action="store_true")
    mode.add_argument("--queue-check", action="store_true")
    mode.add_argument("--budget-check", choices=("fixed", "external", "dynamic"))
    parser.add_argument("--frozen-corpus", type=Path)
    parser.add_argument("--extension-corpus", type=Path)
    parser.add_argument("--timedb-inputs", type=Path, help="independent token-ID manifest for TimeDB service validation")
    parser.add_argument("--max-active", type=int, default=16)
    parser.add_argument("--kv-slots", type=int, default=32768)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workload-start", type=int, default=0, help="skip this many registered shuffled requests")
    parser.add_argument("--interval-ms", type=int)
    parser.add_argument("--fixed-tiers", type=int, nargs="+", choices=(32,64,128,256,512))
    parser.add_argument("--llada-plan", choices=("dual", "single"),
                        help="profile the LLaDA native plan path and retain response IDs for paired comparison")
    args = parser.parse_args()
    if args.budget_check == "dynamic" and args.family != "gemma":
        parser.error("the dynamic contract fixture is for DiffusionGemma")
    if args.llada_plan and (args.family != "llada21" or not args.profile):
        parser.error("native plan comparison needs the registered LLaDA HTTP workload")
    if args.workload_start and not args.profile:
        parser.error("workload offset requires a registered arrival profile")
    if args.fixed_tiers and (not args.fixed90 or args.family != "gemma"
                             or len(set(args.fixed_tiers)) != len(args.fixed_tiers)):
        parser.error("explicit fixed tiers require distinct Gemma frozen90 budgets")
    if args.family == "gemma" and args.fixed90 and not args.fixed_tiers:
        from tools.mixedq_frozen_eval import GEMMA_TIERS

        args.fixed_tiers = GEMMA_TIERS
    if args.queue_check and args.family != "gemma":
        parser.error("queue check requires the Gemma service")
    if args.timedb_inputs and (not args.profile or args.frozen_corpus or args.extension_corpus):
        parser.error("TimeDB service inputs replace both corpora in a registered arrival profile")
    if args.profile and (min(args.max_active, args.kv_slots) <= 0
                         or not (args.timedb_inputs or (args.frozen_corpus and args.extension_corpus))):
        parser.error("registered arrivals require an input source and positive capacity limits")
    if args.fixed90 and (not args.frozen_corpus or args.limit or min(args.max_active, args.kv_slots) <= 0):
        parser.error("fixed90 requires the registered frozen90 corpus and all cases")
    with args.out.open("x") as fp:
        try:
            json.dump(run(args), fp, indent=2)
        except Exception as exc:
            json.dump(dict(status="failed", error=str(exc)), fp, indent=2)
            raise


if __name__ == "__main__":
    main()
