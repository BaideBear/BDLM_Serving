"""Run real LLaDA 2.1 requests to EOS or token cap on a guarded H800."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter

from tools import mixedq_llada_runner as loader

PROMPTS = (
    "Answer with exactly one word and no punctuation. What is the capital of France?",
    "Give a short answer without explanation. For example, the answer to "
    "'What is the opposite of hot?' is 'cold'. What is the opposite of up?",
)
MASK_ID = 156895  # LLaDA2.1 checkpoint generate() default.
FIVE_Q = (4, 8, 16, 32, 64)
FIVE_PROMPT = "List the integers from 1 to 50 in increasing order."
REPLAY_CASES = (0, 10, 20, 31, 62)
REPLAY_TICKS = (0, 1, 1, 3, 8)
TRACE_KEYS = ("prefill_waves", "decoder_waves", "requests")


def logical_ticks(receipt):
    """Compare ownership by request, allowing the native free-list order to change."""
    leases = {}
    logical = []
    for step in receipt["batch_ticks"]:
        rows = step["request_rows"]
        if len(rows) != len(set(rows.values())):
            raise RuntimeError("Logical replay contains aliased live request rows")
        for rid, row in rows.items():
            if leases.setdefault(rid, row) != row:
                raise RuntimeError("Logical replay moved a live request to a different row")
        logical.append(dict(step, request_rows=list(rows)))
    return logical


def _compare_requests(runner, run_arm, report, names, repeats):
    import torch

    audits = report["audited_arms"] = {}
    samples = report["timed_cohorts"] = []
    report["timing_scope"] = (
        "Synchronized wall time for the cohort from admission through pool reclaim, "
        "including prefill, sampling, transport and driver checks; excludes model load, "
        "tokenization and per-layer KV audit. Not server latency."
    )
    for name in names:
        audits[name] = {}
        run_arm(audits[name], name, True)
    trace_keys = TRACE_KEYS + (("batch_ticks",) if "batch_ticks" in audits[names[0]] else ())
    report["audit_comparison"] = {
        key: audits[names[0]][key] == audits[names[1]][key] for key in trace_keys
    }
    # Discard one untimed warmup per arm; alternate order within pairs thereafter.
    for i in range(repeats + 1):
        order = names if i % 2 else names[::-1]
        for name in order:
            arm = {}
            torch.cuda.synchronize(runner.device)
            start = perf_counter()
            run_arm(arm, name, False)
            torch.cuda.synchronize(runner.device)
            ms = 1000 * (perf_counter() - start)
            equal = all(arm[k] == audits[name][k] for k in trace_keys if k != "batch_ticks")
            if "batch_ticks" in trace_keys:
                equal = equal and logical_ticks(arm) == logical_ticks(audits[name])
            if not equal:
                report["unexpected_trace"] = {"arm": name, "round": i, "receipt": arm}
                raise RuntimeError("Unaudited cohort changed from this backend's audited trajectory")
            if i:
                samples.append(dict(round=i, backend=name, ms=ms))
    report["median_ms"] = {name: median(x["ms"] for x in samples if x["backend"] == name)
                           for name in names}


def _exercise(args, config, expected_import, report):
    from bdlm_serving.runtime.mixedq_request import RequestSpec

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        args.checkpoint, local_files_only=True, trust_remote_code=False,
    )
    eos = tokenizer.eos_token_id
    if eos != config["pad_token_id"] or eos != 156892:
        raise RuntimeError("Tokenizer EOS does not match the LLaDA2.1 checkpoint")
    specs = []
    for i, (text, q) in enumerate(zip(args.prompts, args.q), start=1):
        ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": text}],
            tokenize=True, add_generation_prompt=True,
        )
        specs.append(RequestSpec(f"request-{i}", tuple(ids), q, args.max_new_tokens))
    report.update(
        attention_backend=args.backend if not args.compare_backend else "paired",
        eos_ids=[eos], mask_id=MASK_ID,
        tokenizer_sha256={
            name: hashlib.file_digest((args.checkpoint / name).open("rb"), "sha256").hexdigest()
            for name in ("tokenizer.json", "tokenizer_config.json")
        },
    )

    def exercise_loaded(runner, runner_config, receipt, bind):
        from bdlm_serving.runtime.mixedq_request_srt import run_requests

        def run_arm(arm, name, audit, *, single_plan=False, budget_source=None):
            run_requests(runner, runner_config, bind, specs, MASK_ID, [eos], arm,
                         schedule_transport=args.schedule_transport, backend=name, audit_kv=audit,
                         frozen=args.frozen_five or args.frozen_edges or bool(args.workload_corpus),
                         prefill_backend=args.prefill_backend, arrival_ticks=args.arrival_ticks,
                         single_schedule_plan=single_plan, budget_source=budget_source)
            mixed_waves = sum(len({x["actual_q"] for x in wave}) > 1 for wave in arm["decoder_waves"])
            if not mixed_waves:
                raise RuntimeError("The requests never shared a physical decoder wave with unequal Q")
            arm["mixed_actual_q_waves"] = mixed_waves
            if args.workload_corpus:
                real_k = 0
                for wave in arm["decoder_waves"]:
                    read_sizes = {g["read_count"] for r in wave for g in r["groups"] if g["kind"] == "head"}
                    real_k += len(read_sizes) > 1 and len({r["actual_q"] for r in wave}) > 1
                if not real_k or not any(t["admitted"] and len(t["request_rows"]) > len(t["admitted"])
                                        for t in arm["batch_ticks"]):
                    raise RuntimeError("replay did not cover late admission and unequal actual Q/K")
                arm["mixed_q_and_head_k_waves"] = real_k
            if args.frozen_edges:
                if (len(arm["prefill_waves"]) != 1 or not any(len(s.prompt_ids) > 32 for s in specs)
                        or any(r["stop"] != "eos" or r["pending_kv"] for r in arm["requests"].values())):
                    raise RuntimeError("Boundary fixture did not cover multi-block prefill and debt-free EOS")
            if args.frozen_five:
                hits = [i for i, wave in enumerate(arm["decoder_waves"], start=1)
                        if tuple(row["actual_q"] for row in wave) == FIVE_Q]
                arm["strict_five_q_waves"] = hits
                if not hits:
                    raise RuntimeError("No single physical forward contained all five actual Q tiers")

        if args.compare_backend:
            _compare_requests(runner, run_arm, receipt, (args.backend, args.compare_backend),
                              args.repeats)
            arms = receipt["audited_arms"].values()
        elif args.compare_schedule_plan or args.compare_external_vector:
            run_arm(receipt, args.backend, True)
            candidate = {}
            trace = None
            if args.compare_external_vector:
                from bdlm_serving.runtime.mixedq_budget_input import BudgetTrace

                trace = BudgetTrace({s.request_id: dict(prefix=[], after=s.q, permit_head_only_2b=s.q == 64)
                                     for s in specs}, FIVE_Q)
            run_arm(candidate, args.backend, True, single_plan=args.compare_schedule_plan, budget_source=trace)
            if trace is not None:
                revisions = {s.request_id:0 for s in specs}
                for step, wave in enumerate(candidate["decoder_waves"]):
                    for row in wave:
                        rid = row["request_id"]
                        observed = row.pop("budget_state")
                        if (observed["wave"], observed["revision"], observed["next_revision"]) != (
                                step, revisions[rid], revisions[rid]+1):
                            raise RuntimeError("fixed-equivalent external trace skipped or repeated a revision")
                        revisions[rid] += 1
            compared = (*TRACE_KEYS, "allocator_before", "allocator_after", "allocator_restored")
            differences = [key for key in compared if receipt[key] != candidate[key]]
            if logical_ticks(receipt) != logical_ticks(candidate):
                differences.append("logical_batch_ticks")
            key = "external_vector_comparison" if trace is not None else "single_plan_comparison"
            if differences:
                receipt[key] = dict(status="diverged", fields=differences, candidate=candidate)
                raise RuntimeError(f"{key} changed the frozen execution: {differences}")
            receipt[key] = dict(status="exact", fields=(*compared, "logical_batch_ticks"),
                same_numeric_request_rows=receipt["batch_ticks"] == candidate["batch_ticks"],
                audited_layers=candidate["kv_layers_audited_per_forward"], decoder_waves=len(candidate["decoder_waves"]),
                requests=len(candidate["requests"]), mixed_q_and_head_k_waves=candidate["mixed_q_and_head_k_waves"],
                dual_block_waves=sum(any(r["tail_q"] for r in w) for w in candidate["decoder_waves"]))
            if trace is not None:
                receipt[key]["consumed_by_request"] = revisions
            arms = [receipt]
        else:
            run_arm(receipt, args.backend, True)
            arms = [receipt]
        for arm in arms:
            for spec, text in zip(specs, args.prompts):
                result = arm["requests"][spec.request_id]
                result["prompt"] = text
                result["output_text"] = tokenizer.decode(result["output_ids"], skip_special_tokens=True)

    loader.run(
        args, config, report, expected_import, exercise_loaded=exercise_loaded,
        max_tokens=max(512, sum(len(s.prompt_ids) + s.max_new_tokens for s in specs)),
        max_requests=len(specs),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--sglang-checkout", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="fresh JSON receipt")
    parser.add_argument("--prompts", nargs=2, default=PROMPTS)
    parser.add_argument("--q", nargs=2, type=int, choices=(4, 8, 16, 32), default=(8, 16))
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--frozen-five", action="store_true",
                        help="run the frozen Request v1 cohort instead of the legacy two-prompt smoke")
    parser.add_argument("--frozen-edges", action="store_true",
                        help="two frozen short-answer requests including Q64, to exercise EOS")
    parser.add_argument("--workload-corpus", type=Path,
                        help="admit five registered frozen90 prompts across successive waves")
    parser.add_argument("--schedule-transport", action="store_true",
                        help="transport every decoder wave via real SGLang worker batch metadata")
    parser.add_argument("--backend", choices=loader.BACKENDS, default="sglang_triton")
    parser.add_argument("--prefill-backend", choices=loader.BACKENDS,
                        help="frozen prefill control; by default matches decoder backend")
    parser.add_argument("--compare-backend", choices=loader.BACKENDS)
    experiment = parser.add_mutually_exclusive_group()
    experiment.add_argument("--compare-schedule-plan", action="store_true",
                        help="compare one and two native planning passes on identical admitted batches")
    experiment.add_argument("--compare-external-vector", action="store_true",
                            help="compare externally supplied constant offers against the same fixed requests")
    parser.add_argument("--repeats", type=int, default=10, help="even number of timed pairs")
    args = parser.parse_args()
    args.arrival_ticks = None
    if args.workload_corpus:
        if args.frozen_five or args.frozen_edges or tuple(args.prompts) != PROMPTS or tuple(args.q) != (8, 16):
            parser.error("the workload corpus fixes prompts, arrival ticks and offers")
        from bdlm_serving.evaluation.frozen90 import load_tasks

        corpus = load_tasks(args.workload_corpus)
        args.prompts = tuple(corpus[i]["prompt"] for i in REPLAY_CASES)
        args.q, args.arrival_ticks = FIVE_Q, REPLAY_TICKS
        args.schedule_transport = True
    if args.prefill_backend and not (args.frozen_five or args.frozen_edges or args.workload_corpus):
        parser.error("the legacy smoke uses native prefill")
    if args.frozen_edges:
        if args.frozen_five or tuple(args.prompts) != PROMPTS or tuple(args.q) != (8, 16):
            parser.error("the boundary fixture fixes prompts and offers")
        args.q = (8, 64)
    if args.frozen_five:
        if tuple(args.prompts) != PROMPTS or tuple(args.q) != (8, 16):
            parser.error("the frozen five-tier fixture fixes both prompts and offers")
        args.prompts, args.q = (FIVE_PROMPT,) * len(FIVE_Q), FIVE_Q
    if args.compare_backend and (args.compare_backend == args.backend or
                                 args.repeats < 2 or args.repeats % 2):
        parser.error("paired comparison requires different backends and an even >=2 repeat count")
    if (args.compare_schedule_plan or args.compare_external_vector) and (not args.workload_corpus or args.compare_backend):
        parser.error("native plan and external vector comparisons require the same arrival replay and one route")
    if args.q[0] == args.q[1] or args.max_new_tokens < 1:
        parser.error("provide distinct Q offers and a positive generation cap")
    args.benchmark = False
    args.checkpoint = args.checkpoint.resolve()
    mode = ("llada21_dynamic_workload" if args.workload_corpus else
            "llada21_frozen_five" if args.frozen_five else
            "llada21_frozen_edges" if args.frozen_edges else "llada21_fixed_head_request_to_stop")
    report = {"mode": mode,
              "status": "running"}
    with args.out.open("x") as out:
        try:
            config, metadata = loader.check_checkpoint(
                args.checkpoint, loader.ROOT / "benchmarks/checkpoints/llada21.json",
            )
            report.update(metadata)
            if args.workload_corpus:
                report.update(workload_cases=REPLAY_CASES, arrival_ticks=REPLAY_TICKS)
            expected_import = loader.check_checkout(args.sglang_checkout.resolve(),
                                                    require_transport=args.schedule_transport)
            _exercise(args, config, expected_import, report)
            report["status"] = "pass"
        except Exception as exc:
            report.update(status="failed", error_type=type(exc).__name__, error=str(exc))
            raise
        finally:
            json.dump(report, out, indent=2, allow_nan=False)
            out.write("\n")
    print(f"{report['status']}: request receipt written to {args.out}", flush=True)


if __name__ == "__main__":
    main()
