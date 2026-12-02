"""Exercise the opt-in SRT queue through loopback HTTP on one guarded H800."""
import argparse
import hashlib
import json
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
    if proc.poll() is None:
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()


def run(args):
    import torch

    if torch.cuda.device_count() != 1 or "H800" not in torch.cuda.get_device_name():
        raise RuntimeError("requires one H800 from the handoff guard")
    check_checkpoint(args.checkpoint, ROOT / "benchmarks/checkpoints/llada21.json")
    ns = check_checkout(args.checkout, require_transport=True)
    import sglang

    if Path(sglang.__file__).resolve() != ns.resolve():
        raise RuntimeError("child must use the pinned and patched SGLang checkout")
    patch = ROOT / "integrations/sglang/0003-bdlm-mixedq-scheduler.patch"
    subprocess.run(["git", "-C", str(args.checkout), "apply", "--reverse", "--check", str(patch)], check=True)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    trace = args.out.with_suffix(".jsonl")
    log = args.out.with_suffix(".server.log")
    live = args.profile is not None or args.fixed90
    cmd = [sys.executable, "-m", "sglang.launch_server", "--model-path", str(args.checkpoint),
           "--host", "127.0.0.1", "--port", str(port), "--trust-remote-code", "--dtype", "bfloat16",
           "--attention-backend", "triton", "--disable-cuda-graph", "--disable-radix-cache",
           "--disable-overlap-schedule", "--disable-custom-all-reduce",
           "--max-total-tokens", str(args.kv_slots if live else 2048),
           "--max-running-requests", str(args.max_active if live else 4),
           "--mem-fraction-static", "0.8", "--skip-server-warmup"]
    env = dict(os.environ, BDLM_MIXEDQ_BACKEND=args.backend, BDLM_MIXEDQ_TRACE=str(trace),
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    if live:
        # Readiness checks must not introduce unregistered one-token requests
        # into the measured workload. The standalone smoke still uses them.
        env["SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION"] = "false"
    with log.open("x") as fp:
        proc = subprocess.Popen(cmd, env=env, stdout=fp, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            if args.fixed90:
                from tools.mixedq_frozen_eval import collect

                return collect(proc, base, trace, args, call=call, wait_for=wait_for, read_trace=read_trace)
            if live:
                return registered_workload(proc, base, trace, args)
            return exercise(proc, base, trace, args.backend)
        finally:
            stop(proc)


def exercise(proc, base, trace, backend):
    wait_for(proc, lambda: call(base, "/health", timeout=2)[0] == 200, 220)

    def generate(rid, prompt, q, cap):
        return call(base, "/generate", dict(rid=rid, text=prompt, stream=False,
                    sampling_params=dict(temperature=0, max_new_tokens=cap, custom_params={"bdlm_q_budget": q})),
                    timeout=120)

    def seen(predicate):
        return next((r for r in read_trace(trace) if predicate(r)), None)

    long = "Write each integer from 1 through 500 on its own line, in order, without skipping any."
    short = "Reply with only one word. What is the capital of France?"
    with ThreadPoolExecutor(max_workers=3) as pool:
        a = pool.submit(generate, "bdlm-first", long, 4, 512)

        def first_or_rejected():
            if a.done() and a.result()[0] != 200:
                raise RuntimeError(f"first request was rejected: {a.result()}")
            return seen(lambda r: "bdlm-first" in r.get("admitted", []))

        first = wait_for(proc, first_or_rejected, 30)
        b = pool.submit(generate, "bdlm-late", short, 64, 64)
        c = pool.submit(generate, "bdlm-cancel", long + " Do not stop early.", 8, 512)
        mixed = wait_for(proc, lambda: seen(lambda r: len({g["q"] for g in r.get("groups", [])}) > 1
                         and len({tuple(g["k"]) for g in r["groups"]}) > 1
                         and {"bdlm-first", "bdlm-late"} <= {g["rid"] for g in r["groups"]}), 40)
        wait_for(proc, lambda: seen(lambda r: "bdlm-cancel" in r.get("admitted", [])), 35)
        if call(base, "/abort_request", {"rid": "bdlm-cancel"})[0] != 200:
            raise RuntimeError("native abort endpoint rejected request")
        aborted = wait_for(proc, lambda: seen(lambda r: "bdlm-cancel" in r.get("rids", [])), 35)
        results = [a.result(timeout=120), b.result(timeout=120), c.result(timeout=120)]
    post = generate("bdlm-reuse", "Reply with a single digit. What is two plus two?", 16, 32)
    invalid = generate("bdlm-invalid-q", short, 6, 8)
    if not all(response[0] == 200 for response in (*results[:2], post)) or invalid[0] != 400:
        raise RuntimeError(f"unexpected native status: {[r[0] for r in (*results, post, invalid)]}")
    if mixed["turn"] <= first["turn"]:
        raise RuntimeError("late request was not admitted during live decoding")
    if call(base, "/flush_cache", {})[0] != 200:
        raise RuntimeError("native cache flush could not run after all Mixed-Q owners retired")
    rows = read_trace(trace)
    return dict(status="pass", backend=backend, first_turn=first["turn"], mixed=mixed, cancellation=aborted,
                last_pool=rows[-1]["pool"], decoder_turns=sum(r["kind"] == "decoder" for r in rows),
                http_status=[x[0] for x in (*results, post, invalid)],
                completion=[x[1]["meta_info"]["finish_reason"] for x in (*results[:2], post)],
                trace_sha256=hashlib.sha256(trace.read_bytes()).hexdigest())


def registered_workload(proc, base, trace, args):
    from dataclasses import asdict

    from transformers import AutoTokenizer

    from tools.mixedq_live_workload import make_arrivals, registered_tasks, run_http, summarize

    tasks = registered_tasks(args.frozen_corpus, args.extension_corpus)
    arrivals = make_arrivals(tasks, "llada21", args.profile, limit=args.limit, interval_ms=args.interval_ms)
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True, trust_remote_code=False)
    prompts = {a.index: tokenizer.apply_chat_template(
        [{"role": "user", "content": tasks[a.index]["prompt"]}], tokenize=True, add_generation_prompt=True,
    ) for a in arrivals}
    wait_for(proc, lambda: call(base, "/health", timeout=2)[0] == 200, 220)
    responses = run_http(base, call, arrivals, prompts)
    with args.out.with_suffix(".http.json").open("x") as fp:
        json.dump(dict(arrivals=[asdict(a) for a in arrivals], responses=responses), fp, allow_nan=False)
    stats = summarize(arrivals, responses, read_trace(trace))
    if call(base, "/flush_cache", {})[0] != 200:
        raise RuntimeError("SGLang pools were not idle after the registered workload")
    return dict(status="pass", backend=args.backend, mode="registered-arrivals", profile=args.profile,
                interval_override_ms=args.interval_ms, max_active=args.max_active, kv_slots=args.kv_slots, stats=stats,
                trace_sha256=hashlib.sha256(trace.read_bytes()).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("flashinfer_fa2", "sgl_fa3"))
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--checkout", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    from tools.mixedq_live_workload import PROFILES

    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--profile", choices=PROFILES)
    mode.add_argument("--fixed90", action="store_true")
    parser.add_argument("--frozen-corpus", type=Path)
    parser.add_argument("--extension-corpus", type=Path)
    parser.add_argument("--max-active", type=int, default=16)
    parser.add_argument("--kv-slots", type=int, default=32768)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--interval-ms", type=int)
    args = parser.parse_args()
    if args.profile and (not args.frozen_corpus or not args.extension_corpus
                         or min(args.max_active, args.kv_slots) <= 0):
        parser.error("registered arrivals require both corpora and positive capacity limits")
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
