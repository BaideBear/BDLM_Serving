"""External CUDA phase timing for the pinned FOCUS SGLang scheduler.

Importing this module has no GPU side effect.  ``install_native()`` is invoked
only inside the Engine's scheduler process.  This is runtime instrumentation,
not an edit to FOCUS source files.
"""
from __future__ import annotations

from collections import deque
from functools import wraps
import json
import os
from pathlib import Path
from time import monotonic, sleep


KINDS = ("prefill", "decode", "mixed")


class CudaPhases:
    def __init__(self) -> None:
        self.pending: deque[tuple[object, object, int, object]] = deque()
        self.reuse: list[tuple[object, object]] = []
        self.stats = {
            kind: {"forwards": 0, "prompt_q": 0, "decode_q": 0, "cuda_ms": 0.0}
            for kind in KINDS
        }
        self.calls = 0

    def collect_ready(self) -> None:
        while self.pending and self.pending[0][1].query():
            start, end, total_q, prompt = self.pending.popleft()
            prompt_q = prompt if isinstance(prompt, int) else int(prompt[0].item())
            decode_q = total_q - prompt_q
            if not 0 <= prompt_q <= total_q:
                raise ValueError("invalid forward row counts")
            kind = "mixed" if prompt_q and decode_q else "prefill" if prompt_q else "decode"
            row = self.stats[kind]
            row["forwards"] += 1
            row["prompt_q"] += prompt_q
            row["decode_q"] += decode_q
            row["cuda_ms"] += start.elapsed_time(end)
            self.reuse.append((start, end))

    def result(self) -> dict:
        self.collect_ready()
        forwards = sum(row["forwards"] for row in self.stats.values())
        if self.pending or forwards != self.calls:
            raise RuntimeError("phase counter is not complete")
        return {
            "schema": "focus-sharegpt-forward-cuda/v1",
            "phases": self.stats,
            "total_forwards": forwards,
        }

    def call(self, fn, device, total_q: int, prompt, *args, **kwargs):
        import torch

        if total_q <= 0:
            raise ValueError("invalid forward row counts")
        if len(self.pending) >= 32:
            self.collect_ready()
        if self.reuse:
            start, end = self.reuse.pop()
        else:
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        stream = torch.cuda.current_stream(device)
        start.record(stream)
        value = fn(*args, **kwargs)
        end.record(stream)
        self.pending.append((start, end, total_q, prompt))
        self.calls += 1
        return value


def native_query_rows(batch):
    """Return scheduler prompt/query rows without relying on ForwardMode alone."""
    if batch.forward_mode.is_idle() or batch.forward_mode.is_prebuilt():
        return None
    if batch.forward_mode.is_decode_or_idle():
        raise RuntimeError("unexpected autoregressive decode mode for FOCUS")
    spans = list(zip(batch.reqs, batch.prefix_lens, batch.extend_lens, strict=True))
    rows = sum(width for _, _, width in spans)
    if rows != batch.extend_num_tokens:
        raise RuntimeError("native scheduler query-row count differs from extend spans")
    if not rows:
        return None
    prompt = sum(
        max(0, min(width, len(req.origin_input_ids) - offset))
        for req, offset, width in spans
    )
    return rows, prompt, tuple(len(req.origin_input_ids) for req, _, _ in spans)


def compacted_prompt_rows(forward_batch, prompt_ends, actual):
    """Count retained prompt positions without synchronizing the scheduler."""
    import torch

    positions = forward_batch.positions
    if positions.ndim != 1 or positions.numel() != actual:
        raise RuntimeError("FOCUS compacted input has unexpected position metadata")
    lengths = forward_batch.extend_seq_lens
    if lengths is None or lengths.numel() != len(prompt_ends):
        raise RuntimeError("FOCUS compaction changed request membership")
    ends_host = torch.tensor(prompt_ends, dtype=positions.dtype, pin_memory=True)
    ends = ends_host.to(positions.device, non_blocking=True)
    ends_per_row = torch.repeat_interleave(ends, lengths.to(torch.long), output_size=actual)
    count = (positions < ends_per_row).sum(dtype=torch.int32)
    result = torch.empty((), dtype=torch.int32, pin_memory=True)
    result.copy_(count, non_blocking=True)
    return result, ends_host


def install_native(*args, **kwargs):
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.managers.scheduler import run_scheduler_process
    from sglang.srt.dllm.focus import focus_enabled
    from sglang.srt.model_executor.model_runner import ModelRunner

    out = Path(os.environ["BDLM_SHAREGPT_NATIVE_PHASE_DIR"])
    request = out / "cuda-phase-request"
    receipt = out / "cuda-phase-receipt"
    timer = CudaPhases()
    context = None
    next_poll = 0.0
    focus_forwards = 0
    original_run = Scheduler.run_batch
    original_next = Scheduler.get_next_batch_to_run
    original_forward = ModelRunner.forward

    @wraps(original_run)
    def run(self, batch, *args, **kwargs):
        nonlocal context
        context = native_query_rows(batch)
        try:
            return original_run(self, batch, *args, **kwargs)
        finally:
            context = None

    @wraps(original_forward)
    def forward(self, forward_batch, *args, **kwargs):
        nonlocal focus_forwards
        if context is None:
            return original_forward(self, forward_batch, *args, **kwargs)
        rows, prompt, prompt_ends = context
        actual = forward_batch.input_ids.numel()
        if prompt and (actual != rows or forward_batch.dllm_processing_positions is not None):
            prompt = compacted_prompt_rows(forward_batch, prompt_ends, actual)
        focus_forwards += int(focus_enabled(forward_batch))
        return timer.call(
            original_forward,
            forward_batch.input_ids.device,
            actual, prompt,
            self,
            forward_batch,
            *args,
            **kwargs,
        )

    @wraps(original_next)
    def next_batch(self, *args, **kwargs):
        nonlocal next_poll, timer, focus_forwards
        plan = original_next(self, *args, **kwargs)
        if plan.batch_to_run is None and (now := monotonic()) >= next_poll:
            next_poll = now + 0.05
            if request.exists():
                timer.collect_ready()
                if not timer.pending:
                    payload = {"window": request.read_text(),
                               "focus_enabled_forwards": focus_forwards, **timer.result()}
                    temp = receipt.with_suffix(".new")
                    temp.write_text(json.dumps(payload))
                    timer = CudaPhases()
                    focus_forwards = 0
                    request.unlink()
                    temp.replace(receipt)
        return plan

    Scheduler.run_batch = run
    Scheduler.get_next_batch_to_run = next_batch
    ModelRunner.forward = forward
    return run_scheduler_process(*args, **kwargs)


def finish_native(output: str | Path, window: str, *, require_focus=True) -> dict:
    """Drain CUDA events after the primary wall clock has stopped."""
    output = Path(output)
    request = output / "cuda-phase-request"
    receipt = output / "cuda-phase-receipt"
    if receipt.exists():
        receipt.unlink()
    temp = request.with_suffix(".new")
    temp.write_text(window)
    temp.replace(request)
    deadline = monotonic() + 20.0
    while monotonic() < deadline:
        if receipt.exists():
            result = json.loads(receipt.read_bytes())
            if result.pop("window") != window:
                raise RuntimeError("phase receipt belongs to another window")
            if not any(row["prompt_q"] for row in result["phases"].values()):
                raise RuntimeError("observed no native prompt rows")
            if not any(row["decode_q"] for row in result["phases"].values()):
                raise RuntimeError("observed no native decode rows")
            if (require_focus and not result["focus_enabled_forwards"]
                    and os.environ.get("FOCUS_ALLOW_NO_FOCUS") != "1"):
                raise RuntimeError("FOCUS eviction was not enabled in any forward")
            return result
        sleep(0.05)
    raise TimeoutError(f"native scheduler did not publish {window} phase time")
