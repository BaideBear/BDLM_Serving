"""Piecewise CUDA Graph replay for the static MLP part of Mixed-Q decoding.

Mixed-Q attention remains eager because its query groups and KV reads change
every wave.  Transformer MLPs, however, depend only on the hidden-state shape
and a few fixed dispatch flags.  Capturing that subgraph removes the host-side
launch gaps between attention and the next layer while leaving all scheduling
and numerical operations unchanged.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import os

import torch


_DECODER_GRAPH_ACTIVE = ContextVar(
    "bdlm_mixedq_decoder_graph_active", default=False
)


@contextmanager
def decoder_graph_scope(active):
    """Mark the caller's model forward as an active Mixed-Q decode wave."""
    token = _DECODER_GRAPH_ACTIVE.set(bool(active))
    try:
        yield
    finally:
        _DECODER_GRAPH_ACTIVE.reset(token)


@dataclass
class _GraphEntry:
    graph: object
    input: torch.Tensor
    output: torch.Tensor


def _forward_batch(args, kwargs):
    value = kwargs.get("forward_batch")
    if value is not None:
        return value
    for item in args[1:]:
        if hasattr(item, "bdlm_mixedq") or hasattr(item, "forward_mode"):
            return item
    return None


def _is_sampled_decoder(forward_batch):
    layout = getattr(forward_batch, "bdlm_mixedq", None)
    if layout is None:
        return False
    mode = getattr(forward_batch, "forward_mode", None)
    is_extend = getattr(mode, "is_dllm_extend", None)
    if not callable(is_extend) or not is_extend():
        return False
    return (
        getattr(layout, "sampled_logit_rows", None) is not None
        or getattr(layout, "decoder_logit_rows", None) is not None
    )


def _hidden_and_location(args, kwargs):
    if args and isinstance(args[0], torch.Tensor):
        return args[0], True
    hidden = kwargs.get("hidden_states")
    if isinstance(hidden, torch.Tensor):
        return hidden, False
    return None, False


def _substitute_hidden(args, kwargs, static_input):
    if args and isinstance(args[0], torch.Tensor):
        return (static_input, *args[1:]), kwargs
    replaced = dict(kwargs)
    replaced["hidden_states"] = static_input
    return args, replaced


def _scalar_signature(args, kwargs, hidden_location):
    values = []
    rest = args[1:] if hidden_location else args
    for index, value in enumerate(rest):
        if hasattr(value, "bdlm_mixedq") or hasattr(value, "forward_mode"):
            values.append(("forward_batch_arg", index))
        elif isinstance(value, (bool, int, float, str, type(None))):
            values.append(("arg", index, value))
        else:
            return None
    for name, value in sorted(kwargs.items()):
        if name in ("hidden_states", "forward_batch"):
            continue
        if isinstance(value, (bool, int, float, str, type(None))):
            values.append(("kwarg", name, value))
        else:
            return None
    return tuple(values)


class MixedQMLPGraphManager:
    """Install one persistent graph cache per transformer MLP in a runner."""

    def __init__(
        self,
        *,
        max_query_rows,
        buckets,
        pool=None,
        capture_stream=None,
    ):
        if max_query_rows < 1 or not buckets:
            raise ValueError("MLP graph limits must be positive")
        self.max_query_rows = int(max_query_rows)
        self.buckets = tuple(sorted(set(int(value) for value in buckets)))
        if any(value < 1 for value in self.buckets):
            raise ValueError("MLP graph buckets must be positive")
        self.pool = pool
        self.capture_stream = capture_stream
        self.disabled = False

    def _ensure_capture_resources(self):
        if self.pool is None:
            self.pool = torch.cuda.graph_pool_handle()
        if self.capture_stream is None:
            self.capture_stream = torch.cuda.Stream()

    def capture(self, original, args, kwargs, hidden, bucket):
        """Capture one MLP invocation and return its reusable graph entry."""
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("cannot nest an MLP graph inside another graph")
        self._ensure_capture_resources()
        static_input = torch.zeros(
            (bucket, *hidden.shape[1:]),
            dtype=hidden.dtype,
            device=hidden.device,
        )
        capture_args, capture_kwargs = _substitute_hidden(
            args, kwargs, static_input
        )
        # Initialize every kernel shape before capture. This runs on the normal
        # execution path and does not modify weights.
        original(*capture_args, **capture_kwargs)
        graph = torch.cuda.CUDAGraph()
        from sglang.srt.distributed.parallel_state import graph_capture

        with graph_capture(stream=self.capture_stream) as capture_context:
            with torch.cuda.graph(
                cuda_graph=graph,
                pool=self.pool,
                stream=capture_context.stream,
                capture_error_mode="thread_local",
            ):
                output = original(*capture_args, **capture_kwargs)
        if (
            not isinstance(output, torch.Tensor)
            or tuple(output.shape) != (bucket, *hidden.shape[1:])
        ):
            raise RuntimeError("captured MLP changed its output tensor contract")
        return _GraphEntry(graph=graph, input=static_input, output=output)


class _MLPGraphWrapper:
    def __init__(self, manager, original):
        self.manager = manager
        self.original = original
        self.entries = {}

    def _eligible(self, hidden, forward_batch):
        return bool(
            not self.manager.disabled
            and (_DECODER_GRAPH_ACTIVE.get() or _is_sampled_decoder(forward_batch))
            and hidden is not None
            and hidden.ndim == 2
            and hidden.is_cuda
            and hidden.is_contiguous()
            and hidden.dtype in (torch.bfloat16, torch.float16)
            and hidden.shape[0] <= self.manager.max_query_rows
        )

    def _bucket_for(self, rows):
        for bucket in self.manager.buckets:
            if rows <= bucket:
                return bucket
        return None

    def __call__(self, *args, **kwargs):
        hidden, hidden_location = _hidden_and_location(args, kwargs)
        forward_batch = _forward_batch(args, kwargs)
        if not self._eligible(hidden, forward_batch):
            return self.original(*args, **kwargs)
        scalar_signature = _scalar_signature(args, kwargs, hidden_location)
        if scalar_signature is None:
            return self.original(*args, **kwargs)
        bucket = self._bucket_for(hidden.shape[0])
        if bucket is None:
            return self.original(*args, **kwargs)
        signature = (
            hidden.shape[1:],
            hidden.dtype,
            hidden.device,
            scalar_signature,
        )
        entries = self.entries.get(signature)
        entry = None if entries is None else entries.get(bucket)
        if entry is not None:
            entry.input[: hidden.shape[0]].copy_(hidden)
            entry.graph.replay()
            return entry.output[: hidden.shape[0]]

        # Run the original path once to initialize kernels and produce the
        # first result. Then build every row bucket once so measurement does
        # not pay lazy capture cost whenever the dynamic Q shape changes.
        output = self.original(*args, **kwargs)
        if entries is None:
            entries = self.entries[signature] = {}
        for candidate in self.manager.buckets:
            if candidate not in entries:
                entries[candidate] = self.manager.capture(
                    self.original, args, kwargs, hidden, candidate
                )
        return output


def install_mixedq_mlp_graphs(runner):
    """Install persistent Mixed-Q MLP graph wrappers when explicitly enabled."""
    max_rows = int(os.environ.get("SCHEDULER_MIXEDQ_MLP_GRAPH_MAX_Q", "0"))
    if max_rows <= 0:
        return None
    existing = getattr(runner, "_bdlm_mixedq_mlp_graph", None)
    if existing is not None:
        return existing
    tp_size = int(getattr(runner, "tp_size", 1))
    try:
        from sglang.srt.layers.moe import get_moe_a2a_backend

        if not get_moe_a2a_backend().is_none():
            return None
    except (ImportError, AttributeError):
        return None
    if tp_size > 1:
        try:
            from sglang.srt.distributed.parallel_state import get_tp_group

            group = get_tp_group()
            communicators = (
                getattr(group, "ca_comm", None),
                getattr(group, "pynccl_comm", None),
                getattr(group, "qr_comm", None),
                getattr(group, "pymscclpp_comm", None),
                getattr(group, "torch_symm_mem_comm", None),
            )
            if not any(
                communicator is not None
                and not getattr(communicator, "disabled", False)
                for communicator in communicators
            ):
                # A plain torch.distributed collective cannot be captured by
                # SGLang's graph mode. Fall back to eager MLP execution.
                return None
        except (ImportError, AttributeError):
            return None
    default_buckets = (
        4, 8, 12, 16, 24, 32, 48, 64,
        96, 128, 192, 256, 384, 512, 768, 1024,
    )
    raw_buckets = os.environ.get("SCHEDULER_MIXEDQ_MLP_GRAPH_BUCKETS")
    buckets = (
        tuple(
            value for value in (
                int(item) for item in raw_buckets.split(",") if item.strip()
            )
            if value <= max_rows
        )
        if raw_buckets is not None
        else tuple(value for value in default_buckets if value <= max_rows)
    )
    if not buckets or max(buckets) < max_rows:
        buckets = (*buckets, max_rows)
    manager = MixedQMLPGraphManager(
        max_query_rows=max_rows,
        buckets=buckets,
    )
    wrapped = []
    for module in runner.model.modules():
        mlp = getattr(module, "mlp", None)
        if (
            mlp is not None
            and isinstance(mlp, torch.nn.Module)
            and hasattr(module, "layer_communicator")
            and not hasattr(mlp, "_bdlm_mixedq_graph_wrapper")
        ):
            original = mlp.forward
            wrapper = _MLPGraphWrapper(manager, original)
            mlp._bdlm_mixedq_graph_wrapper = wrapper
            mlp.forward = wrapper
            wrapped.append((mlp, wrapper))
    if not wrapped:
        return None
    manager.wrapped = wrapped
    runner._bdlm_mixedq_mlp_graph = manager
    return manager
