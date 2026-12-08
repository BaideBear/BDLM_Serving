"""Phase CUDA time for the ShareGPT replay, independent of FIFO wall time."""
from collections import deque
from functools import wraps
import json
import os
from pathlib import Path
from time import monotonic, sleep

KINDS = ("prefill", "decode", "mixed")


def enabled():
    return os.getenv("BDLM_SHAREGPT_PHASES") == "1"


class CudaPhases:
    def __init__(self):
        self.pending = deque()
        self.reuse = []
        self.stats = {kind: dict(forwards=0, prompt_q=0, decode_q=0, cuda_ms=0.)
                      for kind in KINDS}
        self.calls = 0

    def collect_ready(self):
        while self.pending and self.pending[0][1].query():
            start, end, kind, prompt_q, decode_q = self.pending.popleft()
            row = self.stats[kind]
            row["forwards"] += 1
            row["prompt_q"] += prompt_q
            row["decode_q"] += decode_q
            row["cuda_ms"] += start.elapsed_time(end)
            self.reuse.append((start, end))

    def result(self):
        self.collect_ready()
        if self.pending or sum(row["forwards"] for row in self.stats.values()) != self.calls:
            raise RuntimeError("phase counter is not complete")
        return {"schema": "sharegpt-forward-cuda/v1", "phases": self.stats}

    def call(self, fn, device, prompt_q, decode_q, *args, **kwargs):
        import torch

        if prompt_q < 0 or decode_q < 0 or not (prompt_q + decode_q):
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
        kind = "mixed" if prompt_q and decode_q else "prefill" if prompt_q else "decode"
        self.pending.append((start, end, kind, prompt_q, decode_q))
        self.calls += 1
        return value


_mixedq = None


def begin_mixedq():
    global _mixedq
    _mixedq = CudaPhases()


def end_mixedq():
    global _mixedq
    result = _mixedq.result()
    _mixedq = None
    return result


def wrap_mixedq(fn, batch, prompt_q, decode_q):
    if _mixedq is None:
        raise RuntimeError("forward outside an active Mixed-Q measurement")
    return _mixedq.call(fn, batch.input_ids.device, prompt_q, decode_q, batch)


def native_query_rows(batch):
    """Count prompt rows by their sequence positions, not ForwardMode alone."""
    if batch.forward_mode.is_idle() or batch.forward_mode.is_prebuilt():
        return None
    if batch.forward_mode.is_decode_or_idle():
        return 0, len(batch.reqs)
    spans = list(zip(batch.reqs, batch.prefix_lens, batch.extend_lens, strict=True))
    rows = sum(width for _, _, width in spans)
    if rows != batch.extend_num_tokens:
        raise RuntimeError("native scheduler query-row count differs from extend spans")
    if not rows:
        return None
    prompt = sum(max(0, min(width, len(req.origin_input_ids) - offset))
                 for req, offset, width in spans)
    return prompt, rows - prompt


def install_native():
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.model_executor.model_runner import ModelRunner

    out = Path(os.environ["BDLM_SHAREGPT_NATIVE_PHASE_DIR"])
    request = out / "cuda-phase-request"
    receipt = out / "cuda-phase-receipt"
    timer = CudaPhases()
    context = None
    next_poll = 0.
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
        if context is None:
            return original_forward(self, forward_batch, *args, **kwargs)
        if forward_batch.input_ids.numel() != sum(context):
            raise RuntimeError("model and scheduler query row counts differ")
        return timer.call(original_forward, forward_batch.input_ids.device, *context,
                          self, forward_batch, *args, **kwargs)

    @wraps(original_next)
    def next_batch(self):
        nonlocal next_poll, timer
        batch = original_next(self)
        if batch is None and (now := monotonic()) >= next_poll:
            next_poll = now + 0.05
            if request.exists():
                timer.collect_ready()
                if not timer.pending:
                    payload = {"window": request.read_text(), **timer.result()}
                    temp = receipt.with_suffix(".new")
                    temp.write_text(json.dumps(payload) + "\n")
                    timer = CudaPhases()
                    request.unlink()
                    temp.replace(receipt)
        return batch

    Scheduler.run_batch = run
    Scheduler.get_next_batch_to_run = next_batch
    ModelRunner.forward = forward


def finish_native(output, window):
    """Called after the FIFO wall clock (and before submitting the next window)."""
    request = output / "cuda-phase-request"
    receipt = output / "cuda-phase-receipt"
    if receipt.exists():
        receipt.unlink()
    tmp = request.with_suffix(".new")
    tmp.write_text(window)
    tmp.replace(request)
    deadline = monotonic() + 20
    while monotonic() < deadline:
        if receipt.exists():
            result = json.loads(receipt.read_bytes())
            assert result.pop("window") == window
            if not any(row["prompt_q"] for row in result["phases"].values()):
                raise RuntimeError("observed no native prompt rows")
            if not any(row["decode_q"] for row in result["phases"].values()):
                raise RuntimeError("observed no native decode rows")
            return result
        sleep(0.05)
    raise TimeoutError(f"native scheduler did not publish {window} phase time")


def llada_scheduler(*args, **kwargs):
    from sglang.srt.managers.scheduler import run_scheduler_process

    install_native()
    return run_scheduler_process(*args, **kwargs)


def llada_engine():
    from sglang.srt.entrypoints.engine import Engine

    class ObservedEngine(Engine):
        run_scheduler_process_func = staticmethod(llada_scheduler)

    return ObservedEngine
