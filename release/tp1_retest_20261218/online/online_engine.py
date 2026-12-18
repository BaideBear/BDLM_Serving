"""Open-loop token streaming for the published SGLang and FOCUS engines."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
import os
from pathlib import Path
from time import monotonic_ns
from uuid import uuid4

from online_stream import StreamLedger


def run_scheduler_with_admissions(*args, **kwargs):
    """Record each online request's first scheduler forward in the child process."""
    from sglang.srt.managers.scheduler import Scheduler, run_scheduler_process

    sink = os.open(os.environ["BDLM_ONLINE_ADMISSIONS"], os.O_CREAT | os.O_APPEND | os.O_WRONLY, 0o600)
    run_batch = Scheduler.run_batch
    seen = set()

    def observed_run_batch(self, batch, *run_args, **run_kwargs):
        new = [req.rid for req in batch.reqs if req.rid.startswith("online/") and req.rid not in seen]
        if new:
            at = monotonic_ns()
            seen.update(new)
            os.write(sink, "".join(f"{rid}\t{at}\n" for rid in new).encode())
        return run_batch(self, batch, *run_args, **run_kwargs)

    Scheduler.run_batch = observed_run_batch
    try:
        return run_scheduler_process(*args, **kwargs)
    finally:
        Scheduler.run_batch = run_batch
        os.close(sink)


@dataclass
class Result:
    submitted: int | None = None
    finished: int | None = None
    status: str | None = None
    chunks: list[tuple[int, list[int]]] = field(default_factory=list)
    final_ids: list[int] | None = None


async def run_trace(engine, trace, trace_sha256, tokenized, sampling_params, special_ids,
                    admission_file, *, load_end_ns, drain_end_ns):
    """Replay the clocked trace against an engine emitting cumulative token IDs."""
    run_id = uuid4().hex
    requests = trace["requests"]
    times = [row["arrival_ns"] for row in requests]
    if not times or not 0 <= times[0] <= times[-1] < load_end_ns < drain_end_ns or times != sorted(times):
        raise ValueError("trace does not fit the engine measurement window")
    prompts = {row["rid"]: tokenized[row["sample_id"]] for row in requests}
    results = {row["rid"]: Result() for row in requests}
    events = {f"online/{run_id}/{rid}": rid for rid in results}
    epoch = monotonic_ns()

    async def until(at):
        remaining = at - (monotonic_ns() - epoch)
        while remaining > 0:
            await asyncio.sleep(remaining / 1e9)
            remaining = at - (monotonic_ns() - epoch)

    async def submit(rid, engine_id):
        result = results[rid]
        result.submitted = monotonic_ns() - epoch
        if result.submitted >= drain_end_ns:
            result.submitted = None
            return
        generated = 0
        stream = await engine.async_generate(input_ids=prompts[rid], rid=engine_id, stream=True,
                                             sampling_params=dict(sampling_params))
        async for response in stream:
            at = monotonic_ns() - epoch
            if at > drain_end_ns:
                return
            metadata = response["meta_info"]
            cumulative = response["output_ids"]
            if len(cumulative) < generated:
                raise RuntimeError(f"engine did not stream cumulative output IDs for {rid}")
            if len(cumulative) > generated:
                result.chunks.append((at, list(cumulative[generated:])))
                generated = len(cumulative)
            reason = metadata.get("finish_reason")
            if reason is not None:
                result.finished = at
                if reason["type"] in ("stop", "length"):
                    result.status, result.final_ids = "ok", list(cumulative)
                else:
                    result.status = "rejected" if reason.get("status_code") in (429, 503) else "error"
                return
        result.finished, result.status = min(monotonic_ns() - epoch, drain_end_ns), "error"

    tasks = {}
    for row in requests:
        await until(row["arrival_ns"])
        rid = row["rid"]
        engine_id = f"online/{run_id}/{rid}"
        tasks[asyncio.create_task(submit(rid, engine_id))] = engine_id
    await until(load_end_ns)
    _, pending = await asyncio.wait(tasks, timeout=max(0, (epoch + drain_end_ns - monotonic_ns()) / 1e9))
    unfinished = [engine_id for engine_id, rid in events.items() if results[rid].finished is None]
    if unfinished:
        engine.tokenizer_manager.abort_request(abort_all=True)
    for task in pending:
        task.cancel()
    outcomes = await asyncio.gather(*tasks, return_exceptions=True)
    for outcome in outcomes:
        if isinstance(outcome, Exception):
            raise outcome
    needs_reset = False
    if unfinished:
        async def wait_for_abort():
            while any(rid in engine.tokenizer_manager.rid_to_state for rid in unfinished):
                await asyncio.sleep(0.01)

        try:
            await asyncio.wait_for(wait_for_abort(), timeout=3)
        except asyncio.TimeoutError:
            # The pinned dLLM scheduler can retain active requests in its staging queue.
            # Their measured deadline stays fixed. Rebuild the engine before the next trace.
            needs_reset = True

    admissions = {}
    for line in Path(admission_file).read_text().splitlines():
        engine_id, absolute = line.split("\t")
        if engine_id in events:
            at = int(absolute) - epoch
            if at <= drain_end_ns:
                admissions[events[engine_id]] = at
    ledger = StreamLedger(results, trace_sha256, special_ids, epoch)
    for rid, result in results.items():
        if result.submitted is not None:
            ledger.submit(rid, result.submitted)
        if rid in admissions:
            ledger.admit(rid, admissions[rid])
        for at, ids in result.chunks:
            ledger.emit(rid, ids, at)
        if result.finished is None:
            ledger.finish(rid, "timeout", at_ns=drain_end_ns)
        else:
            ledger.finish(rid, result.status, final_ids=result.final_ids, at_ns=result.finished)
    return {**ledger.receipt(), "engine_reset_required": needs_reset}
