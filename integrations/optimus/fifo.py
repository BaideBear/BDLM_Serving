"""Measure the original Optimus elastic scheduler with continuously replenished sessions."""

import asyncio
from collections import Counter, deque
from hashlib import sha256
from itertools import count, cycle
import json
from time import perf_counter_ns

from tools.mixedq_scheduler32 import CAP, MEASURED, WARMUP, workload
from bdlm_serving.runtime.mixedq_timedb import fingerprint


SCENARIO = "dataset_sharegpt.model_llada_mini.tp_1"


async def run(checkpoint, source, corpus, seed, cohort, concurrency, out, *,
              prefill_rows=8192, backlog=None, trace_admission=False, profile_forward=False,
              framework_shape_rounds=(), profile_planner=False, steady_windows=1,
              request_count=None):
    from lmdeploy.messages import GenerationConfig, PytorchEngineConfig
    from lmdeploy.pytorch.engine import Engine
    from lmdeploy.pytorch.engine.engine_loop import EngineLoop
    from lmdeploy.pytorch.engine.inputs_maker import InputsMakerAsync
    from lmdeploy.pytorch.paging.scheduler import Scheduler
    from scheduler.scheduler import (ChunkedDecodeScheduler, ESTIMATOR_CONFIG_DIR,
                                     _resolve_estimator_artifact_paths)

    required = ("fwd_llada_mini_tp1.json", "unmask_llada_mini_sharegpt.json")
    loaded_artifacts = {name: sha256((ESTIMATOR_CONFIG_DIR/name).read_bytes()).hexdigest()
                        for name in required}
    if ESTIMATOR_CONFIG_DIR.resolve() != (source/"scheduler/estimator_configs").resolve():
        raise RuntimeError("Optimus is importing a different scheduler snapshot")
    actual_paths = _resolve_estimator_artifact_paths(SCENARIO, unmask_artifact_path="",
                                                   forward_time_artifact_path="")
    if set(map(str, actual_paths)) != {str(ESTIMATOR_CONFIG_DIR/name) for name in required}:
        raise RuntimeError("Optimus did not resolve both registered LLaDA 2.1 artifacts")
    prompts, special = workload(corpus, checkpoint, seed, cohort)
    generator = zip(count(), cycle(prompts))
    decisions, active = deque(), {}
    rows = []
    steady = []
    admission = []
    prefill_forward_ms = []
    forward_shapes = []
    planning_rows = deque()
    current_plan = None
    cutoff = asyncio.Event()
    waves = 0
    start = finish = steady_boundary = None
    measured = steady_windows*MEASURED
    prefills = 0
    if request_count is not None and (request_count < 2*concurrency or steady_windows != 1
                                     or trace_admission or profile_forward or profile_planner
                                     or framework_shape_rounds):
        raise ValueError("fixed-request run needs at least two batches and no wave-window profiling")
    finite_capture = False
    submitted = finite_cursor = 0
    completions = []
    original_schedule = ChunkedDecodeScheduler.schedule
    original_outputs = EngineLoop._make_infer_outputs
    original_admission = Scheduler.schedule
    original_inputs = InputsMakerAsync.create_model_inputs
    original_filler = InputsMakerAsync._resolve_processing_buffer_filler

    def queue_state(scheduler):
        return dict(waiting=scheduler.num_waiting(), ready=scheduler.num_ready(),
                    running=scheduler.num_running(), free_pages=scheduler.block_manager.get_num_free_gpu_blocks(),
                    total_pages=scheduler.block_manager.num_gpu_blocks)

    def observed_admission(scheduler, is_prefill, prealloc_size=0):
        if cutoff.is_set():
            return original_admission(scheduler, is_prefill, prealloc_size)
        before = queue_state(scheduler)
        result = original_admission(scheduler, is_prefill, prealloc_size)
        row = dict(completed_decoder_waves=waves, prefill=is_prefill, clients=len(active),
                   selected=len(result.running), before=before, after=queue_state(scheduler))
        if is_prefill:
            row["selected_prefill_rows"] = sum(msg.get_prefill_token_count() for msg in result.running)
        admission.append(row)
        return result

    def schedule(scheduler, batch_size):
        timestamp = perf_counter_ns() if current_plan is not None else 0
        chunk = original_schedule(scheduler, batch_size)
        if current_plan is not None:
            current_plan["chunk_selection_ms"] = (perf_counter_ns()-timestamp)/1e6
        if request_count is None or finite_capture:
            decisions.append((batch_size, chunk))
        return chunk

    def resolve_filler(maker, *args, **kwargs):
        kind, fill = original_filler(maker, *args, **kwargs)

        def measured_fill(*inputs, **options):
            timestamp = perf_counter_ns()
            result = fill(*inputs, **options)
            if current_plan is not None:
                current_plan["physical_rows_ms"] = (perf_counter_ns()-timestamp)/1e6
                current_plan["selected_physical_q"] = result[0]
            return result

        return kind, measured_fill

    def create_inputs(maker, messages, is_prefill):
        nonlocal current_plan
        if is_prefill or cutoff.is_set():
            return original_inputs(maker, messages, is_prefill)
        current_plan = dict(n=len(messages))
        timestamp = perf_counter_ns()
        try:
            result = original_inputs(maker, messages, is_prefill)
            current_plan["model_inputs_wall_ms"] = (perf_counter_ns()-timestamp)/1e6
            planning_rows.append(current_plan)
            return result
        finally:
            current_plan = None

    def observed(loop, batched_outputs, running, model_inputs):
        nonlocal waves, start, finish, prefills, steady_boundary
        if cutoff.is_set() or (request_count is not None and not finite_capture):
            return original_outputs(loop, batched_outputs, running, model_inputs)
        before = [msg.num_new_tokens for msg in running]
        result = original_outputs(loop, batched_outputs, running, model_inputs)
        forward_ms = None
        if profile_forward:
            record = batched_outputs.forward_pass_record
            phase = "decode" if model_inputs.is_decoding else "prefill"
            if record is None or record.phase != phase or record.forward_time_sec <= 0:
                raise RuntimeError("Optimus did not return its registered forward profile")
            forward_ms = 1000*record.forward_time_sec
        if not model_inputs.is_decoding:
            if any(msg.num_new_tokens != old for msg, old in zip(running, before, strict=True)):
                raise RuntimeError("Optimus delivered during unconfirmed T2T prefill")
            prefills += start is not None
            if profile_forward and start is not None:
                prefill_forward_ms.append(forward_ms)
            return result
        q, n = map(int, batched_outputs.decode_forward_tokens.tolist())
        offers_n, chunk = decisions.popleft()
        planner = planning_rows.popleft() if profile_planner else None
        m2t = int(batched_outputs.decode_unmasked_token_counts.item())
        confirmed = batched_outputs.extra_outputs.t2t_confirmed.tolist()
        if offers_n != n or n != len(running) or n > concurrency or not 0 <= m2t <= q:
            raise RuntimeError("physical Optimus decode does not reconcile with its elastic decision")
        if planner is not None and (planner["n"] != n or planner.get("selected_physical_q") != q
                                   or "chunk_selection_ms" not in planner):
            raise RuntimeError("Optimus planning profile differs from the physical decode")
        delivered = 0
        for msg, old, ready in zip(running, before, confirmed, strict=True):
            if msg.num_new_tokens < old or (msg.num_new_tokens > old and not ready):
                raise RuntimeError("a decoded Optimus wave attempted unconfirmed delivery")
            delivered += sum(int(t) not in special for t in msg.generated_ids[old:])
        waves += 1
        if request_count is not None:
            rows.append(dict(round=waves, actual_n=n, actual_q=q, m2t=m2t, committed=delivered,
                             chunk=chunk, remaining_at_start=request_count-len(completions),
                             submitted=submitted))
            return result
        if waves == WARMUP:
            start = perf_counter_ns()
            steady_boundary = start
        elif waves > WARMUP:
            rows.append(dict(round=waves-WARMUP, actual_n=n, decoder_F=1, chunk=chunk,
                             actual_q=q, m2t=m2t, committed=delivered,
                             request_ids=[msg.session_id for msg in running],
                             task_indices=[active[msg.session_id] for msg in running]))
            if profile_forward:
                rows[-1]["forward_profile_ms"] = forward_ms
            if planner is not None:
                rows[-1]["planner"] = planner
            if waves-WARMUP in framework_shape_rounds:
                trace = batched_outputs.dllm_step_trace
                if (trace is None or len(trace.sequences) != n or sum(record.seq_length) != q
                        or any(model_inputs.num_ignored_history.tolist())):
                    raise RuntimeError("Optimus shape trace does not match the billed forward")
                shape = []
                for seq, size, history in zip(trace.sequences, record.seq_length, record.kv_length, strict=True):
                    positions = seq.forward_positions_local
                    if (not size or len(positions) != size or len(seq.forward_token_ids) != size
                            or history != seq.history_length or positions != sorted(set(positions))
                            or not 0 <= positions[0] <= positions[-1] < seq.row_width):
                        raise RuntimeError("invalid native forward shape or token positions")
                    shape.append(dict(history=history, width=seq.row_width, positions=positions,
                                      query_ids=seq.forward_token_ids, visible_k=history+positions[-1]+1))
                forward_shapes.append(dict(round=waves-WARMUP, n=n, actual_q=q,
                                           forward_wall_ms=forward_ms, requests=shape))
            if steady_windows > 1 and (waves-WARMUP) % MEASURED == 0:
                stamp = perf_counter_ns()
                steady.append(dict(first_round=waves-WARMUP-MEASURED, decoder_F=MEASURED,
                                   wall_ms=(stamp-steady_boundary)/1e6))
                steady_boundary = stamp
            if waves == WARMUP+measured:
                finish = perf_counter_ns()
                cutoff.set()
        return result

    prefill_rows = max(prefill_rows, 32*concurrency)
    config = PytorchEngineConfig(
        tp=1, max_batch_size=concurrency, eager_mode=True, enable_prefix_caching=False,
        cache_max_entry_count=.9, max_prefill_token_num=prefill_rows,
        dllm_block_length=32, dllm_denoising_steps=32, dllm_confidence_threshold=.9,
        dllm_enable_delayed_cache=True, dllm_chunked_decode_enabled=True,
        dllm_chunked_decode_use_scheduler=True, dllm_chunk_size=32, scenario_name=SCENARIO,
        enable_forward_pass_profiling=profile_forward, dllm_trace=bool(framework_shape_rounds),
    )
    ChunkedDecodeScheduler.schedule = schedule
    EngineLoop._make_infer_outputs = observed
    if trace_admission:
        Scheduler.schedule = observed_admission
    if profile_planner:
        InputsMakerAsync.create_model_inputs = create_inputs
        InputsMakerAsync._resolve_processing_buffer_filler = resolve_filler
    engine = None
    tasks = []
    done = None

    async def supply(finite_size=None, *, sid_base=0):
        nonlocal finite_cursor, submitted
        client = engine.create_instance()
        settings = GenerationConfig(max_new_tokens=CAP, stop_token_ids=[156892], temperature=1., top_k=1)
        while not cutoff.is_set():
            if finite_size is None:
                sid, (task, ids) = next(generator)
            else:
                if finite_cursor >= finite_size:
                    return
                offset = finite_cursor
                finite_cursor += 1
                sid = sid_base+offset
                task, ids = prompts[offset % len(prompts)]
                submitted_at = perf_counter_ns()
                if finite_capture:
                    submitted += 1
            active[sid] = task
            stream = client.async_stream_infer(sid, input_ids=list(ids), gen_config=settings,
                                               sequence_start=True, sequence_end=True, stream_output=True)
            last = None
            try:
                async for output in stream:
                    if output.status.name not in {"SUCCESS", "FINISH"}:
                        raise RuntimeError(f"Optimus session {sid} returned {output.status.name}")
                    last = output.status.name
            finally:
                await stream.aclose()
                await client.async_end(sid)
                active.pop(sid)
            if finite_size is not None and last != "FINISH":
                raise RuntimeError(f"Optimus session {sid} ended without FINISH")
            if finite_capture:
                completions.append(dict(offset=offset, task=task,
                                        elapsed_ms=(perf_counter_ns()-submitted_at)/1e6))

    try:
        engine = Engine.from_pretrained(str(checkpoint), engine_config=config)
        # Keep a FIFO backlog behind the engine's own admission cap. Releasing a
        # client only after its terminal notification leaves the native prefetch
        # with nothing to admit during the intervening decoder steps.
        suppliers = concurrency + (min(concurrency, 32) if backlog is None else backlog)
        if request_count is None:
            tasks = [asyncio.create_task(supply()) for _ in range(suppliers)]
            done = asyncio.create_task(cutoff.wait())
            completed, _ = await asyncio.wait([done, *tasks], return_when=asyncio.FIRST_COMPLETED)
            for task in completed:
                task.result()
            if not cutoff.is_set() or len(rows) != measured:
                raise RuntimeError("Optimus did not complete its measured decoder window")
        else:
            warm_count = max(256, 2*concurrency)
            warm_start = perf_counter_ns()
            tasks = [asyncio.create_task(supply(warm_count)) for _ in range(suppliers)]
            await asyncio.gather(*tasks)
            warm_seconds = (perf_counter_ns()-warm_start)/1e9
            finite_cursor = 0
            finite_capture = True
            start = perf_counter_ns()
            tasks = [asyncio.create_task(supply(request_count, sid_base=warm_count)) for _ in range(suppliers)]
            await asyncio.gather(*tasks)
            finish = perf_counter_ns()
            finite_capture = False
            if (submitted != request_count or not rows or active
                    or sorted(x["offset"] for x in completions) != list(range(request_count))):
                raise RuntimeError("Optimus did not finish the registered fixed workload")
    finally:
        for task in tasks:
            task.cancel()
        if done is not None:
            done.cancel()
        try:
            await asyncio.gather(*tasks, return_exceptions=True)
        finally:
            if engine is not None:
                engine.close()
            ChunkedDecodeScheduler.schedule = original_schedule
            EngineLoop._make_infer_outputs = original_outputs
            if profile_planner:
                InputsMakerAsync.create_model_inputs = original_inputs
                InputsMakerAsync._resolve_processing_buffer_filler = original_filler
            if trace_admission:
                Scheduler.schedule = original_admission
                with (out/"admission.jsonl").open("x") as stream:
                    for event in admission:
                        print(json.dumps(event), file=stream)
            with (out/"rounds.jsonl").open("x") as stream:
                for row in rows:
                    print(json.dumps(row), file=stream)

    wall = (finish-start)/1e9
    m2t = sum(r["m2t"] for r in rows)
    committed = sum(r["committed"] for r in rows)
    report = dict(status="complete", method="Optimus-IBS LLaDA2.1 T2T",
                  model="llada21-mini", seed=seed, cohort=cohort, cap=CAP, n_target=concurrency,
                  fifo_backlog=suppliers-concurrency, prefill_row_limit=prefill_rows,
                  admission_trace=trace_admission,
                  physical_decoder_F=len(rows), prefill_batches=prefills,
                  actual_n_hist=dict(Counter(r["actual_n"] for r in rows)),
                  chunks=dict(Counter(r["chunk"] for r in rows)), queue_sha256=fingerprint(prompts),
                  m2t=m2t, committed=committed, tpf=m2t/len(rows), committed_tps=committed/wall,
                  wall_ms=1000*wall, actual_q=sum(r["actual_q"] for r in rows),
                  artifacts_sha256=loaded_artifacts,
                  window_boundaries=f"after completed decoder waves {WARMUP} and {WARMUP+measured}")
    if request_count is not None:
        eligible = [r for r in rows if r["remaining_at_start"] >= concurrency]
        report.update(request_count=request_count, requests_per_s=request_count/wall,
                      warmup_requests=warm_count, warmup_seconds=warm_seconds,
                      window_boundaries="first submit through all measured sessions closed",
                      occupancy_when_work_remains=dict(Counter(r["actual_n"] for r in eligible)))
        with (out/"completions.jsonl").open("x") as stream:
            for row in completions:
                print(json.dumps(row), file=stream)
    if steady:
        for block in steady:
            start_ix = block["first_round"]
            sample = rows[start_ix:start_ix+MEASURED]
            block.update(committed=sum(r["committed"] for r in sample), M2T=sum(r["m2t"] for r in sample),
                         actual_Q=sum(r["actual_q"] for r in sample), request_rounds=sum(r["actual_n"] for r in sample),
                         underfilled=sum(r["actual_n"] < concurrency for r in sample))
        report["steady_windows"] = steady
    if profile_forward:
        report["forward_profile"] = dict(
            scope="stock synchronized model forward around _async_model_forward",
            decoder_ms=sum(row["forward_profile_ms"] for row in rows),
            prefill_ms=sum(prefill_forward_ms), prefill_count=len(prefill_forward_ms),
        )
    if profile_planner:
        report["planner_scope"] = {
            "chunk_selection_ms": "original ChunkedDecodeScheduler.schedule",
            "physical_rows_ms": "original full-batch delayed-cache buffer fill",
            "model_inputs_wall_ms": "original create_model_inputs, includes both stages",
        }
    if framework_shape_rounds:
        if [r["round"] for r in forward_shapes] != sorted(framework_shape_rounds):
            raise RuntimeError("missing registered framework comparison shapes")
        (out/"forward-shapes.json").write_text(json.dumps(forward_shapes, allow_nan=False) + "\n")
    (out/"summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report, flush=True)
