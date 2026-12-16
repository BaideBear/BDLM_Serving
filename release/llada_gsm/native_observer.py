"""Physical ledger and decode CUDA events for the native SGLang LLaDA engine.

The observers live in the scheduler process and wrap three methods; the native
methods are always called first-class:

* ``ScheduleBatch.prepare_for_extend`` maps request-pool rows to request IDs;
* ``JointThreshold.run`` marks the block-denoising iterations, so only forwards
  issued by the algorithm count as decode forwards (prompt prefill stays outside);
* ``ModelRunner.forward`` records one CUDA event pair per physical forward.

SGLang replicates the scheduler on every tensor parallel rank. Only rank 0 keeps
the ledger, so a two-rank engine is never counted twice and the other rank carries
no device-to-host observation copies.
"""
from __future__ import annotations

from collections import defaultdict
import json
import os
from pathlib import Path

STATE = {"ledger": None, "rids": {}, "decode": None, "patched": False}


def _write(record):
    if STATE["ledger"] is None:
        raise RuntimeError("native LLaDA observer has no ledger")
    with open(STATE["ledger"], "a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n")


def install(ledger: str) -> None:
    if STATE["patched"]:
        return
    import torch
    import sglang.srt.managers.schedule_batch as schedule_batch
    import sglang.srt.model_executor.model_runner as model_runner_module
    from sglang.srt.dllm.algorithm.joint_threshold import JointThreshold

    STATE["ledger"] = ledger
    original_prepare = schedule_batch.ScheduleBatch.prepare_for_extend
    original_run = JointThreshold.run
    original_forward = model_runner_module.ModelRunner.forward
    calls = []

    def observed_prepare(self, *args, **kwargs):
        result = original_prepare(self, *args, **kwargs)
        indices = getattr(self, "req_pool_indices", None)
        reqs = getattr(self, "reqs", None)
        if indices is not None and reqs is not None and len(indices) == len(reqs):
            for index, req in zip(indices.detach().cpu().tolist(), reqs):
                STATE["rids"][int(index)] = req.rid
        return result

    def observed_forward(self, forward_batch, *args, **kwargs):
        if STATE["decode"] is None:
            # Prompt prefill and engine start-up are not decode forwards.
            return original_forward(self, forward_batch, *args, **kwargs)
        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        begin.record()
        result = original_forward(self, forward_batch, *args, **kwargs)
        end.record()
        calls.append((int(forward_batch.input_ids.numel()), begin, end))
        return result

    def observed_run(self, model_runner, forward_batch):
        indices = getattr(forward_batch, "req_pool_indices", None)
        rids = [STATE["rids"].get(int(index)) for index in indices.detach().cpu().tolist()] \
            if indices is not None else []
        if not rids or any(rid is None for rid in rids):
            raise RuntimeError("cannot map native LLaDA blocks to admitted requests")
        calls.clear()
        STATE["decode"] = True
        try:
            result = original_run(self, model_runner, forward_batch)
        finally:
            STATE["decode"] = None
        # The algorithm's own control flow reads device scalars every iteration, so the
        # last recorded event is complete; this synchronize is a no-op in practice.
        if calls:
            calls[-1][2].synchronize()
        _write({
            "record": "dllm_run", "forward_mode": str(forward_batch.forward_mode),
            "phase": "measurement" if any(rid.startswith("llada-gsm-m-") for rid in rids) else "warmup",
            "requests": len(rids), "forwards": len(calls),
            "physical_q": sum(rows for rows, _, _ in calls),
            "cuda_ms": sum(begin.elapsed_time(end) for _, begin, end in calls),
        })
        return result

    schedule_batch.ScheduleBatch.prepare_for_extend = observed_prepare
    model_runner_module.ModelRunner.forward = observed_forward
    JointThreshold.run = observed_run
    STATE["patched"] = True


def scheduler_process(*args, **kwargs):
    """Rebuild the observer in the spawned scheduler before native execution."""
    rank = args[3] if len(args) > 3 else int(kwargs.get("tp_rank", 0))
    ledger = os.environ.get("LLADA_NATIVE_STAGE_LEDGER")
    if int(rank) == 0 and ledger:
        Path(ledger).touch()
        install(ledger)
    from sglang.srt.managers.scheduler import run_scheduler_process

    return run_scheduler_process(*args, **kwargs)


def observed_engine_class():
    from sglang.srt.entrypoints.engine import Engine

    class ObservedEngine(Engine):
        run_scheduler_process_func = staticmethod(scheduler_process)

    return ObservedEngine


def summarize(path: str | os.PathLike) -> dict:
    phases = defaultdict(lambda: {"dllm_runs": 0, "decode_forwards": 0, "decode_q": 0, "decode_cuda_ms": 0.0})
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row.get("record") != "dllm_run":
                continue
            phase = phases[row["phase"]]
            phase["dllm_runs"] += 1
            phase["decode_forwards"] += row["forwards"]
            phase["decode_q"] += row["physical_q"]
            phase["decode_cuda_ms"] += row["cuda_ms"]
    return {phase: dict(values) for phase, values in phases.items()}
