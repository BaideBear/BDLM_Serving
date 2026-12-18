"""Serve the current SDAR Mixed-Q policy with timestamped open-loop arrivals."""

import argparse
from contextlib import nullcontext
import gc
from hashlib import sha256
from importlib import import_module
import json
import os
from pathlib import Path
from runpy import run_path
from types import SimpleNamespace
from time import monotonic_ns

from online_fifo import run_trace
from online_slo_fifo import run_trace as run_deadline_trace
from paced_admission import admission_policy
from online_window_plan import window_label, window_plan


SCHEDULE = run_path(str(Path(__file__).with_name("online-accounting.py")))
MAX_ACTIVE = 256
TIMING_SHA = "70b088e921e8c92926a954fdd63d7ba5048e3c4b1b096e5c608991509dde25e3"
GAINS_SHA = "8cb321ec98edb3083f3fb00140016888525bdd01f6d7ba60d93186ca06f8950c"
ATLAS_SHA = "766e9d4969d4b42e52c5ba3a036e9e616de8c96b4dfa89064d32bad49b873947"


def run(args):
    import torch
    from bdlm_serving.runtime.mixedq_request_srt import _Driver
    from release.benchmark_queue import resident_kv_bound
    from release.sdar_gsm.runner_common import write_json
    from release.sdar_gsm.runner_mixedq import _backend_class, load_mixedq_inputs
    from release.sdar_gsm.workload import CAP, _tokenize, load_workload
    from tools import mixedq_llada_runner as srt
    from transformers import AutoTokenizer

    if os.environ.get("SDAR_SINGLE_BLOCK") != "1" or "SDAR_EXPERIMENT_SOFT_Q_TARGET" in os.environ:
        raise ValueError("SDAR online serving requires the published single-block soft budget configuration")
    if torch.cuda.device_count() != 1 or str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix("gpu-") != (
            args.gpu_uuid.lower().removeprefix("gpu-")):
        raise ValueError("CUDA visibility differs from the selected physical GPU")
    expected = srt.check_checkout(args.checkout, require_transport=True)
    fast = os.environ.get("ONLINE_SDAR_RUNTIME", "0") == "1"
    buffered_kv = os.environ.get("ONLINE_SDAR_BUFFERED_KV") == "1"
    kv_only_prefill = os.environ.get("ONLINE_SDAR_KV_ONLY_PREFILL") == "1"
    calibrated = os.environ.get("ONLINE_SDAR_ESTIMATOR", "archived") == "joint-open"
    timing_sha = sha256(args.timing.read_bytes()).hexdigest() if calibrated else TIMING_SHA
    gains_sha = sha256(args.gains.read_bytes()).hexdigest() if calibrated else GAINS_SHA
    atlas_sha = args.gains.with_suffix(".sha256").read_text().strip() if calibrated else ATLAS_SHA
    gains, timing, _, config = load_mixedq_inputs(checkpoint=args.checkpoint, timing=args.timing,
                                                  timing_sha256=timing_sha, gains=args.gains,
                                                  gains_sha256=gains_sha, atlas_sha256=atlas_sha, batch=MAX_ACTIVE)
    budget = import_module("experiments.sdar-serving.budget_wave")
    fifo = import_module("experiments.gemma-serving.native_fifo")
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True, trust_remote_code=True)
    workload = load_workload(args.manifest)
    prompt_rows = {r.task_id: (_tokenize(tokenizer, r.prompt)[0], r.seed) for r in workload.samples}
    manifest_sha = sha256(args.manifest.read_bytes()).hexdigest()
    traces = []
    for path in args.trace:
        raw = path.read_bytes()
        trace = json.loads(raw)
        if (trace["schema"], trace["model"], trace["manifest_sha256"]) != (1, "sdar", manifest_sha):
            raise ValueError("trace does not match the selected model and frozen manifest")
        requests = {row["rid"]: fifo.NativeRequest(row["rid"], *prompt_rows[row["sample_id"]], CAP)
                    for row in trace["requests"]}
        traces.append((path.stem, trace, sha256(raw).hexdigest(), requests))
    overlap_policy, packed_policy = "slo-pd-overlap-prefill", "slo-pd-overlap-packed"
    pinned_policy = "slo-pd-overlap-packed-pinned-prefill"
    packed_policies = (packed_policy, pinned_policy)
    overlap_policies = (overlap_policy, *packed_policies)
    policies, interleaved = window_plan(len(traces), args.policy, extra_policies=overlap_policies)
    kv = args.kv_capacity or resident_kv_bound((len(ids) for ids, _ in prompt_rows.values()),
                                               MAX_ACTIVE, CAP, alignment=32) + 64
    special = set(tokenizer.all_special_ids) | {151643, 151645, 151669}
    args.output.mkdir()

    def exercise(runner, cfg, report, bind):
        driver = _Driver(runner, cfg, bind, {}, schedule_transport=True, frozen=True, audit_kv=False,
                         single_schedule_plan=True, use_committed_prefix=True, setwise_slot_checks=True,
                         reuse_read_prefix=True, sealed_active_window=True, backend="flashinfer_fa2",
                         prefill_backend="sglang_triton", prefill_max_requests=16,
                         compact_prefix_fa2=fast, external_decoder_readback=fast,
                         prefill_kv_only=kv_only_prefill, unique_prompt_ownership=kv_only_prefill)
        if kv_only_prefill:
            if not runner.model.pp_group.is_last_rank or runner.model.pp_group.world_size != 1:
                raise ValueError("KV-only online prefill requires a single-stage SDAR model")
            driver.packed_prompt_metadata = True
            driver.packed_prompt_groups = 0
            processor = runner.model.logits_processor
            project_vocab = processor.forward

            def skip_unused_prompt_logits(input_ids, hidden_states, lm_head, batch, *args, **kwargs):
                if getattr(batch, "bdlm_prefill_kv_only", False):
                    return hidden_states
                return project_vocab(input_ids, hidden_states, lm_head, batch, *args, **kwargs)

            processor.forward = skip_unused_prompt_logits
        policy = budget.make_policy(timing, MAX_ACTIVE, margin_percent=0,
                                    row_target=timing.runtime_row_limit if calibrated else None)
        backend = _backend_class()(driver, policy, gains, device=runner.device, special_ids=special,
                                   synchronize=lambda: torch.cuda.synchronize(runner.device))
        if fast:
            def release_many(finished):
                if len(finished) == 1:
                    backend.release(finished[0])
                    return
                ids = {id(live) for live in finished}
                driver.release_wave(finished)
                driver.live[:] = [live for live in driver.live if id(live) not in ids]
                for live in finished:
                    rid = live.state.spec.request_id
                    del backend.ledger[rid]
                    backend.t2t_by_rid.pop(rid, None)
            backend.release_many = release_many
        warm = [fifo.NativeRequest(f"priming/{i}", ids, seed, CAP)
                for i, (ids, seed) in enumerate(list(prompt_rows.values())[-4:])]
        fifo.run_fifo(warm, backend, max_active=MAX_ACTIVE)
        if os.environ.get("SDAR_GC_OFF") == "1":
            gc.collect()
            gc.disable()
        pay_prompt_jobs = driver.pay_prompt_jobs
        prefill_accounting = {}
        prefill_observer = None

        packed_upload = None
        if any(name in packed_policies for name in policies):
            from sdar_transport_upload import PackedDecoderUpload
            packed_upload = PackedDecoderUpload()
        overlap = None
        if any(name in overlap_policies for name in policies):
            from sdar_prefill_overlap import DeferredPrefillCheck
            if kv_only_prefill:
                raise ValueError("overlap compares identical last-logit prompt forwards")
            overlap = DeferredPrefillCheck(driver)

        prompt_upload = None
        if pinned_policy in policies:
            from prompt_metadata_upload import PromptMetadataUpload
            prompt_upload = PromptMetadataUpload(wrap_driver=False)

        def measure_prompt_jobs(jobs, **kwargs):
            start = monotonic_ns()
            try:
                group = prompt_upload.group(jobs) if prompt_upload is not None else nullcontext()
                with group:
                    if overlap is not None:
                        return overlap.pay(pay_prompt_jobs, jobs, **kwargs)
                    return pay_prompt_jobs(jobs, **kwargs)
            finally:
                prefill_accounting["batches"] += 1
                prefill_accounting["requests"] += len(jobs)
                elapsed_ns = monotonic_ns() - start
                rows = sum(len(rows) for _, rows, _, _ in jobs)
                prefill_accounting["query_rows"] += rows
                prefill_accounting["host_elapsed_ns"] += elapsed_ns
                if prefill_observer is not None:
                    prefill_observer(rows, elapsed_ns)

        driver.pay_prompt_jobs = measure_prompt_jobs
        initial_available = driver.available()
        overlap_proof = prompt_proof = None
        if overlap is not None:
            audit_prompts = [
                fifo.NativeRequest(f"prefill-overlap-audit/{i}", request.input_ids, request.seed, CAP)
                for i, request in enumerate(list(traces[0][3].values())[:8])
            ]
            proofs = []
            variants = ((False, False), (True, False), (True, True)) if packed_upload else ((False, False), (True, False))
            variants = tuple((*variant, False) for variant in variants)
            if prompt_upload is not None:
                variants += ((True, True, True),)
            prompt_counts = []
            for defer, packed, pinned in variants:
                overlap.enabled = defer
                overlap.deferred = 0
                prefill_accounting.update(batches=0, requests=0, query_rows=0, host_elapsed_ns=0)
                backend.policy = budget.make_policy(timing, MAX_ACTIVE, margin_percent=0,
                                                   row_target=timing.runtime_row_limit if calibrated else None)
                prompt_scope = prompt_upload.scope(pinned) if prompt_upload else nullcontext()
                with prompt_scope, packed_upload.scope(packed) if packed_upload else nullcontext():
                    verified = fifo.run_fifo(audit_prompts, backend, max_active=len(audit_prompts))
                if prompt_upload is not None:
                    tally = prompt_upload.receipt(pinned, {})
                    prompt_counts.append((tally["prompt_batches"], tally["prompt_rows"]))
                if packed and not packed_upload.submitted == packed_upload.consumed > 0:
                    raise RuntimeError("packed decoder metadata was not fully consumed in the static replay")
                proofs.append((verified["results"], verified["dispatches"]))
                if (driver.live or backend.ledger or driver.available() != initial_available
                        or driver.pending_prompt_check is not None or bool(overlap.deferred) != defer):
                    raise RuntimeError("prefill overlap static replay failed its state checks")
            if any(reference != proofs[0] for reference in proofs[1:]):
                raise RuntimeError("prefill overlap changed static FIFO output or work")
            overlap_proof = {"requests": len(audit_prompts), "same_output_and_work": True}
            if prompt_counts:
                if len(set(prompt_counts)) != 1:
                    raise RuntimeError("packed SDAR prompt changed prompt grouping or work")
                prompt_proof = {**overlap_proof, "static_prompt_batches": prompt_counts[0][0],
                                "static_prompt_rows": prompt_counts[0][1]}
        for index, ((label, trace, trace_sha, requests), window_policy) in enumerate(zip(traces, policies, strict=True), 1):
            if interleaved:
                if driver.live or backend.ledger or driver.available() != initial_available:
                    raise RuntimeError("previous online replay retained SDAR state")
                for key in ("requests", "prefill_waves", "decoder_waves"):
                    if key in driver.report:
                        driver.report[key].clear()
                backend.policy = budget.make_policy(timing, MAX_ACTIVE, margin_percent=0,
                                                   row_target=timing.runtime_row_limit if calibrated else None)
            backend.t2t_by_rid.clear()
            groups_before = getattr(driver, "packed_prompt_groups", 0)
            prefill_accounting.update(batches=0, requests=0, query_rows=0, host_elapsed_ns=0)
            slo_ms = 100 if trace["corpus"] == "longbench" else 50
            candidate = window_policy != "fifo"
            admission_name = "slo-pd-burst" if window_policy in overlap_policies else window_policy
            if overlap is not None:
                overlap.enabled = window_policy in overlap_policies
                overlap.deferred = 0
            trace_runner = run_deadline_trace if candidate else run_trace
            options = {"admission": admission_policy(
                slo_ms, policy=admission_name, active_watermark=args.active_watermark)} if candidate else {}
            prefill_observer = getattr(options.get("admission"), "observe_prefill", None)
            if candidate and os.environ.get("ONLINE_SLO_PHASE_PROFILE") == "1":
                options["profile"] = (SCHEDULE["WARM_END"], SCHEDULE["LOAD_END"],
                                      lambda: prefill_accounting["host_elapsed_ns"])
            free_pages = nullcontext()
            if buffered_kv:
                from kv_free_pages import append_free_pages

                if driver.host_kv_leases is not None:
                    raise ValueError("buffered KV reclamation requires the native device allocator")
                free_pages = append_free_pages(driver.allocator)
            window_start_ns = monotonic_ns()
            packed = window_policy in packed_policies
            upload_scope = packed_upload.scope(packed) if packed_upload else nullcontext()
            pinned = window_policy == pinned_policy
            prompt_scope = prompt_upload.scope(pinned) if prompt_upload else nullcontext()
            with free_pages as appender, upload_scope, prompt_scope:
                answer = trace_runner(backend, trace, trace_sha, requests, lambda live: live.state.controller.tokens,
                                      special, cap=MAX_ACTIVE, drain_end_ns=SCHEDULE["DRAIN_END"], **options)
            if overlap is not None:
                expected_checks = prefill_accounting["batches"] if overlap.enabled else 0
                if overlap.deferred != expected_checks or driver.pending_prompt_check is not None:
                    raise RuntimeError("prefill overlap replay did not drain its deferred checks")
                answer["prefill_overlap"] = {
                    **overlap_proof, "enabled": overlap.enabled, "prefill_checks": overlap.deferred,
                }
            if packed_upload is not None:
                if packed and not packed_upload.submitted == packed_upload.consumed > 0:
                    raise RuntimeError("packed decoder metadata was not fully consumed")
                answer["packed_decoder_upload"] = {
                    "enabled": packed, "checks": packed_upload.consumed, "same_output_and_work": True,
                }
            if prompt_upload is not None:
                result = prompt_upload.receipt(pinned, prompt_proof)
                if (result["prompt_batches"] != prefill_accounting["batches"]
                        or result["prompt_rows"] != prefill_accounting["query_rows"]):
                    raise RuntimeError("SDAR prompt upload did not account for all standalone groups")
                answer["pinned_prompt_metadata"] = result
            if appender is not None:
                answer["buffered_kv_free"] = appender.counters()
            if kv_only_prefill:
                answer["kv_only_prefill"] = True
                answer["packed_prompt_groups"] = driver.packed_prompt_groups - groups_before
                if answer["packed_prompt_groups"] != prefill_accounting["batches"]:
                    raise RuntimeError("KV-only trace did not use packed layout for every prefill")
            summary = SCHEDULE["summarize"](trace, answer["requests"], MAX_ACTIVE,
                                            slo_ms)
            answer.update(gpu_uuid=args.gpu_uuid, threshold=0.90, headroom_percent=0,
                          soft_query_row_target=policy.row_target, effective_kv=runner.max_total_num_tokens,
                          online_policy=window_policy, prefill_accounting=prefill_accounting.copy(),
                          optimized_runtime=fast, timing_sha256=timing_sha, gains_sha256=gains_sha)
            if interleaved:
                if driver.live or backend.ledger or driver.available() != initial_available:
                    raise RuntimeError("online replay leaked SDAR state")
                metadata = {"index": index, "trace": label, "policy": window_policy,
                            "process": os.getpid(), "start_ns": window_start_ns, "end_ns": monotonic_ns()}
                answer["interleaved_window"] = metadata
                summary["interleaved_window"] = metadata
            label = window_label(label, index, window_policy, interleaved)
            write_json(args.output / f"{label}.receipt.json", answer)
            write_json(args.output / f"{label}.summary.json", {**summary, "trace_sha256": trace_sha})

    settings = SimpleNamespace(benchmark=False, checkpoint=args.checkpoint, deterministic=False)
    srt.run(settings, config, {}, expected, exercise_loaded=exercise, max_requests=MAX_ACTIVE, max_tokens=kv,
            model_identity=("SDARForCausalLM", "mixedq_sdar_models.sdar"), mem_fraction_static=0.80)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--trace", type=Path, nargs="+", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--checkout", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gains", type=Path, required=True)
    parser.add_argument("--timing", type=Path, required=True)
    parser.add_argument("--gpu-uuid", required=True)
    parser.add_argument("--kv-capacity", type=int)
    parser.add_argument("--policy", choices=("fifo", "decode-deadline", "bounded-deadline", "tpot-priority", "tpot-tight", "slo-pd", "slo-pd-burst", "slo-pd-cohort", "slo-pd-cohort-drain", "slo-pd-cost", "slo-pd-backlog", "slo-pd-relief", "slo-pd-occupancy6", "slo-pd-occupancy7", "slo-pd-slot-cohort", "slo-pd-first-block"),
                        required=True)
    parser.add_argument("--active-watermark", type=int)
    run(parser.parse_args())
