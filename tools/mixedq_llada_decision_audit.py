"""Replay real Q64 request decisions at fixed states in SGLang and Transformers."""

import argparse
from copy import deepcopy
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

from tools import mixedq_llada_hf_reference as reference
from tools import mixedq_llada_runner as loader
from tools.mixedq_request_smoke import MASK_ID, REPLAY_CASES

ROUTES = ("flashinfer_fa2", "sgl_fa3")
CAP = 96
EOS = 156892
PREFILL_BATCH = 16


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def quote_signature(call):
    record = asdict(call)
    record["keys"] = sorted(call.keys)
    return digest(record)


def state_signature(state):
    c = state.ctrl
    return digest((state.ids, c.head, sorted(c.initialized), sorted(c.dirty),
                   sorted(c.early_resident), sorted(c.resampled_blocks), c.eos_stop,
                   c.tokens, c.done, c.version))


def decision(state, call, logits):
    """Measure the frozen transition without advancing the active request."""
    trial = deepcopy(state)
    draft = logits.argmax(-1).tolist()
    _, retired = trial.finish(call, logits)
    updates = trial.last_event["updates"]
    return dict(draft=draft, transition=state_signature(trial), changes=digest(updates),
                m2t=sum(old == MASK_ID for _, old, _ in updates),
                t2t=sum(old != MASK_ID for _, old, _ in updates),
                eos_writes=sum(new == EOS for _, _, new in updates),
                eos_armed=trial.ctrl.eos_stop is not None, retired=retired, stopped=trial.done), updates


def capture(args):
    import torch
    from transformers import AutoTokenizer
    from bdlm_serving.evaluation.frozen90 import load_tasks
    from bdlm_serving.runtime.mixedq_llada_v1 import FrozenState
    from bdlm_serving.runtime.mixedq_request import RequestSpec
    from bdlm_serving.runtime import mixedq_request_srt as transport

    tasks = load_tasks(args.corpus)
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
    reference.require(tokenizer.eos_token_id == EOS, "unexpected EOS")
    prompts = [tuple(tokenizer.apply_chat_template([{"role": "user", "content": tasks[i]["prompt"]}],
                     tokenize=True, add_generation_prompt=True)) for i in REPLAY_CASES]
    config, info = reference.checkpoint_info(args.checkpoint)
    row_limit = max(args.counts)*64
    report = dict(schema="mixedq-llada-decision-capture-v1", checkpoint=info, prefill_batch=PREFILL_BATCH,
                  probe_row_limit=row_limit, corpus_sha256=reference.sha256(args.corpus),
                  task_indices=REPLAY_CASES, cohorts=[])

    def exercise(runner, config, receipt, bind):
        for count in args.counts:
            driver = transport._Driver(runner, config, bind, {}, schedule_transport=True,
                                       backend=ROUTES[0], prefill_backend="sglang_triton", audit_kv=False,
                                       frozen=True, single_schedule_plan=True)
            before = driver.available()
            cohort = dict(n=count, requests={}, waves=[])
            report["cohorts"].append(cohort)
            probes = {0, count//2, count-1}
            try:
                for i in range(count):
                    spec = RequestSpec(f"req-{i}", prompts[i % len(prompts)], 64, CAP)
                    driver.admit(FrozenState(spec, MASK_ID, (EOS,), driver.vocab))
                    if i in probes:
                        cohort["requests"][spec.request_id] = dict(prompt=spec.prompt_ids, steps=[])
                    if (i+1) % PREFILL_BATCH == 0 or i+1 == count:
                        driver.prefill()
                for _ in range(args.waves):
                    live = [r for r in driver.live if not r.state.done]
                    if not live:
                        break
                    calls = [r.state.select() for r in live]
                    selected = [(r, call, call.end) for r, call in zip(live, calls, strict=True)]
                    jobs = []
                    for r, call, end in selected:
                        driver.reserve(r, end)
                        jobs.append((r, call.rows, end, end-len(call.rows)))
                    pick = {i: cohort["requests"][r.state.spec.request_id] for i, r in enumerate(live)
                            if r.state.spec.request_id in cohort["requests"]}
                    rows = [len(call.rows) for _, call, _ in selected]
                    cohort["waves"].append(dict(n=len(live), S=sum(rows), requests_with_tail=0))
                    steps = {}
                    for i, sample in pick.items():
                        state, call = live[i].state, selected[i][1]
                        steps[i] = dict(state=state_signature(state), quote=quote_signature(call),
                                        phase=call.phase, rows=len(call.rows), sampled=len(call.sampled),
                                        masked=sum(state.ids[p] == MASK_ID for p in call.sampled), arms={})
                        sample["steps"].append(steps[i])
                    # Every probe uses the same state and slots. Finish with the advancing
                    # batch so its logits and resident writes come from the same forward.
                    for route in reversed(ROUTES):
                        driver.backend = route
                        for i, step in steps.items():
                            r, call, _ = selected[i]
                            solo, _ = driver.forward([jobs[i]], selected=[selected[i]])
                            step["arms"][f"{route}/solo"], _ = decision(r.state, call, solo)
                            del solo
                        logits, plan = driver.forward(jobs, selected=selected)
                        cohort["waves"][-1]["requests_with_tail"] = sum(r.tail_q > 0 for r in plan.requests)
                        for i, step in steps.items():
                            r, call, _ = selected[i]
                            low, high = plan.request_qo_indptr[i:i+2]
                            step["arms"][f"{route}/batch"], updates = decision(r.state, call, logits[low:high])
                            if route == ROUTES[0]:
                                step["teacher_updates"] = updates
                        if route != ROUTES[0]:
                            del logits
                    for i, (r, call, _) in enumerate(selected):
                        low, high = plan.request_qo_indptr[i:i+2]
                        r.state.finish(call, logits[low:high])
                        if i in steps and state_signature(r.state) != steps[i]["arms"][f"{ROUTES[0]}/batch"]["transition"]:
                            raise RuntimeError("Replaying the advancing arm changed the decoder transition")
                    del logits
            finally:
                torch.cuda.synchronize(runner.device)
                for r in driver.live:
                    driver.release(r)
            reference.require(driver.available() == before, "decision audit leaked resident slots")
            print(f"SGLang n={count} sealed {len(cohort['waves'])} waves", flush=True)

    args.benchmark = False
    count = max(args.counts)
    decoder_receipt = transport._decoder_receipt

    def probe_receipt(selected, frozen):
        return replace(decoder_receipt(selected, frozen), max_query_rows=row_limit)

    # Lift the serving admission ceiling for this capacity diagnostic alone.
    with patch.object(transport, "_decoder_receipt", probe_receipt):
        loader.run(args, config, report, loader.check_checkout(args.sglang_checkout, require_transport=True),
                   exercise_loaded=exercise, max_tokens=count*(max(map(len, prompts))+CAP)+32, max_requests=count)
    report["status"] = "pass"
    return report


def compare(args):
    from bdlm_serving.runtime.mixedq_llada_v1 import FrozenState, _Payment
    from bdlm_serving.runtime.mixedq_request import RequestSpec
    from bdlm_serving.runtime.serial import install_llada_rectangular_mask
    from experiments.t2t.serving_slots.ordered_p.llada_open32_cuda import CudaBackend

    captured = json.loads(args.capture.read_text())
    config, info = reference.checkpoint_info(args.checkpoint)
    reference.require(captured["schema"] == "mixedq-llada-decision-capture-v1" and
                      captured["status"] == "pass" and digest(captured["checkpoint"]) == digest(info),
                      "capture and Transformers did not use the same checkpoint")
    model, execution = reference.load_native(args, config, info, stage_on_cpu=True)
    reference.require(captured["gpu_uuid"] == execution["gpu_uuid"], "reference GPU differs from capture")
    install_llada_rectangular_mask(model, allow_selected_cache=True)
    output = dict(schema="mixedq-llada-decision-comparison-v1", capture_sha256=reference.sha256(args.capture),
                  transformers=execution["transformers"], sglang=captured["sglang_sha"],
                  reference_device="cuda:0", reference_dtype=execution["dtype"],
                  gpu_uuid=execution["gpu_uuid"], task_indices=captured["task_indices"],
                  prefill_batch=captured["prefill_batch"], probe_row_limit=captured["probe_row_limit"],
                  corpus_sha256=captured["corpus_sha256"],
                  comparisons=[], cohorts=[])
    for cohort in captured["cohorts"]:
        output["cohorts"].append(dict(n=cohort["n"], waves=cohort["waves"]))
        for rid, req in cohort["requests"].items():
            prompt = tuple(req["prompt"])
            spec = RequestSpec(rid, prompt, 64, CAP)
            state = FrozenState(spec, MASK_ID, (EOS,), config["vocab_size"])
            backend = CudaBackend(model, len(prompt)+CAP)
            positions = tuple(range(len(prompt)))
            backend.project(positions, prompt, set(positions), len(prompt))
            state.finish_prefill(len(prompt))
            for wave, step in enumerate(req["steps"]):
                call = state.select()
                reference.require(state_signature(state) == step["state"] and quote_signature(call) == step["quote"],
                                  "replay did not recover the captured prompt and frozen block state")
                _, scores = backend.project(call.rows, call.inputs, call.keys, call.end)
                oracle, _ = decision(state, call, scores[0])
                comparisons = {}
                for route, arm in step["arms"].items():
                    readout = {key: arm[key] for key in ("m2t", "t2t", "eos_writes", "eos_armed", "retired", "stopped")}
                    comparisons[route] = dict(**readout, draft_diff_vs_hf=sum(a != b for a, b in
                        zip(arm["draft"], oracle["draft"], strict=True)), writes_exact_vs_hf=arm["changes"] == oracle["changes"],
                        state_exact_vs_hf=arm["transition"] == oracle["transition"])
                for route in ROUTES:
                    batch, solo = (step["arms"][f"{route}/{mode}"] for mode in ("batch", "solo"))
                    comparisons[f"{route}/batch"]["state_exact_vs_solo"] = batch["transition"] == solo["transition"]
                output["comparisons"].append(dict(n=cohort["n"], slot=int(rid.removeprefix("req-")), wave=wave,
                    prompt_len=len(prompt), phase=step["phase"], rows=step["rows"], sampled=step["sampled"],
                    masked=step["masked"], comparators=comparisons, transformers={key: oracle[key] for key in
                        ("m2t", "t2t", "eos_writes", "eos_armed", "retired", "stopped")}))
                # Use the previous FA2 state transition as the teacher for the next quote.
                # The oracle computes its own KV from the exact same projection inputs.
                teacher = {p: new for p, _, new in step["teacher_updates"]}
                with patch.object(_Payment, "sample", return_value=teacher):
                    state.finish(call, scores[0])
                reference.require(state_signature(state) == step["arms"][f"{ROUTES[0]}/batch"]["transition"],
                                  "teacher updates did not recover the advancing state")
    return output


def compare_prefill_width(args):
    """Replay the sealed first decoder wave using the same rows and KV slots."""
    import torch
    from bdlm_serving.runtime.mixedq_llada_v1 import FrozenState
    from bdlm_serving.runtime.mixedq_request import RequestSpec
    from bdlm_serving.runtime.mixedq_request_srt import _Driver
    from bdlm_serving.runtime.mixedq_timedb import fingerprint
    from tools.mixedq_scheduler32 import workload

    env = json.loads((args.window/"environment.json").read_bytes())
    sealed = json.loads((args.window/"summary.json").read_bytes())
    prompts, _ = workload(args.corpus, args.checkpoint, env["seed"], env["cohort"])
    first = sealed["warmup"][0]
    admissions = sealed["initial_prefill"]["admitted"]
    by_task = dict(prompts)
    if (not env["prefill_kv_only"] or fingerprint(prompts) != env["queue_sha256"]
            or first["round"] != -env["warmup_decoder_F"]
            or [rid for rid, _ in admissions] != [r["rid"] for r in first["requests"]]):
        raise ValueError("the probe needs the sealed KV-only admission and first budget vector")
    specs = [RequestSpec(rid, by_task[int(rid.rsplit("-", 1)[1])], 32, env["cap"]) for rid, _ in admissions]
    if [len(spec.prompt_ids) for spec in specs] != [length for _, length in admissions]:
        raise ValueError("prefill probe prompt lengths differ from the source window")
    config, _ = loader.check_checkpoint(args.checkpoint, loader.ROOT/"benchmarks/checkpoints/llada21.json")
    result = dict(status="pass", widths=[16, 32], requests=len(specs), source_round=first["round"],
                  sealed_summary_sha256=reference.sha256(args.window/"summary.json"))

    def exercise(runner, cfg, _report, bind):
        driver = _Driver(runner, cfg, bind, {}, schedule_transport=True, backend="flashinfer_fa2",
                         prefill_backend="sglang_triton", audit_kv=False, frozen=True, single_schedule_plan=True,
                         batch_frozen_sampling=True, use_committed_prefix=True, reduce_logit_extrema=True,
                         prefill_kv_only=True)
        capacity = driver.available()
        samples, snapshots = {}, []
        try:
            for spec in specs:
                driver.admit(FrozenState(spec, MASK_ID, (EOS,), driver.vocab, observe_spawn=True))
                driver.reserve(driver.live[-1], len(spec.prompt_ids))
            indices = torch.tensor([slot for live in driver.live[:32] for slot in live.slots], device=runner.device)
            result["checked_prompt_rows"] = indices.numel()
            for width in (16, 32):
                jobs = []
                for live, spec in zip(driver.live, specs, strict=True):
                    live.state = FrozenState(spec, MASK_ID, (EOS,), driver.vocab, observe_spawn=True)
                    live.kv_ids.clear()
                    rows = tuple(range(len(spec.prompt_ids)))
                    jobs.append((live, rows, len(rows), 0))
                for start in range(0, len(jobs), width):
                    driver.forward(jobs[start:start+width])
                for live, _, end, _ in jobs:
                    live.state.finish_prefill(end)

                layers = []
                for i in range(driver.layers):
                    keys, values = (t.index_select(0, indices) for t in runner.token_to_kv_pool.get_kv_buffer(i))
                    if width == 16:
                        snapshots.append((keys, values))
                    else:
                        base_k, base_v = snapshots[i]
                        layers.append(dict(layer=i, key_diff=int((base_k != keys).sum().item()),
                                           value_diff=int((base_v != values).sum().item()),
                                           elements_per_tensor=keys.numel()))
                if width == 32:
                    result["prompt_kv_comparison"] = layers

                calls = [live.state.select(bill["offer"]) for live, bill in zip(driver.live, first["requests"], strict=True)]
                selected = [(live, call, call.end) for live, call in zip(driver.live, calls, strict=True)]
                paid = [len(call.rows) for call in calls]
                if paid != [r["actual_rows"] for r in first["requests"]]:
                    raise RuntimeError("the probe did not preserve each request's sealed first-wave Q")
                decoder = []
                for live, call, end in selected:
                    driver.reserve(live, end)
                    decoder.append((live, call.rows, end, end-len(call.rows)))
                logits, plan = driver.forward(decoder, selected=selected)
                scores = driver.sampled_scores(logits, calls, plan)
                samples[width] = []
                for i, (live, call, _) in enumerate(selected):
                    left, right = plan.request_qo_indptr[i:i+2]
                    live.state.finish(call, logits[left:right], sampled_scores=scores[i])
                    updates = live.state.last_event["updates"]
                    samples[width].append((updates, sum(prev == MASK_ID for _, prev, _ in updates)))
                del logits
            result.update(first_decoder_Q=sum(paid),
                          update_requests_differ=sum(a[0] != b[0] for a, b in zip(samples[16], samples[32], strict=True)),
                          m2t_requests_differ=sum(a[1] != b[1] for a, b in zip(samples[16], samples[32], strict=True)),
                          gpu_uuid=str(torch.cuda.get_device_properties(0).uuid))
        finally:
            torch.cuda.synchronize(runner.device)
            for live in driver.live:
                driver.release(live)
        reference.require(driver.available() == capacity, "prefill width probe leaked resident slots")

    args.benchmark = False
    loader.run(args, config, {}, loader.check_checkout(args.sglang_checkout, require_transport=True),
               exercise_loaded=exercise, max_requests=len(specs),
               max_tokens=sum(len(spec.prompt_ids)+spec.max_new_tokens for spec in specs))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("capture", "compare", "prefill-width"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sglang-checkout", type=Path)
    parser.add_argument("--corpus", type=Path)
    parser.add_argument("--counts", nargs="+", type=int, default=(128, 416))
    parser.add_argument("--waves", type=int, default=2)
    parser.add_argument("--capture", type=Path)
    parser.add_argument("--window", type=Path)
    args = parser.parse_args()
    if args.action == "capture" and (not args.sglang_checkout or not args.corpus or min(args.counts) < 1 or args.waves < 1):
        parser.error("capture requires the pinned checkout, registered corpus and positive counts/waves")
    if args.action == "compare" and not args.capture:
        parser.error("compare requires an existing capture")
    if args.action == "compare" and not args.capture.stat().st_size:
        raise SystemExit("SGLang capture failed before it sealed any results")
    if args.action == "prefill-width" and not (args.sglang_checkout and args.corpus and args.window):
        parser.error("prefill-width needs the pinned checkout, registered corpus and source window")
    with args.out.open("x") as dst:
        result = {"capture": capture, "compare": compare, "prefill-width": compare_prefill_width}[args.action](args)
        json.dump(result, dst, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
