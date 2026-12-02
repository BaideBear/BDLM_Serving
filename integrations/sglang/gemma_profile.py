"""Diagnostic NVTX scopes; not installed during the unprofiled speed gate."""
from contextlib import ExitStack, contextmanager
from functools import wraps
from unittest.mock import patch

import torch


def _covered_ms(spans):
    end = -1
    nanos = 0
    for a, b in sorted(spans):
        nanos += max(0, b - max(a, end))
        end = max(end, b)
    return nanos / 1e6


def summarize(sqlite_path):
    """Summarize two synchronized arms without adding overlapping GPU work or nested host scopes."""
    import sqlite3
    from collections import defaultdict
    from pathlib import Path

    db = sqlite3.connect(Path(sqlite_path).resolve(strict=True).as_uri() + "?mode=ro", uri=True)
    try:
        rows = list(db.execute("""
            SELECT n.start, n.end, coalesce(n.text,s.value) AS label
            FROM NVTX_EVENTS n LEFT JOIN StringIds s ON n.textId=s.id
            WHERE n.end > n.start AND coalesce(n.text,s.value) LIKE 'bdlm/%'
        """))
        arms = [(a,b,n[9:]) for a,b,n in rows if n.startswith("bdlm/arm/")]
        if sorted(n for _,_,n in arms) != ["mixed","serial"]:
            raise ValueError("expected exactly one captured range per arm")
        result = {}
        for a,b,name in arms:
            nested = defaultdict(list)
            for x,y,n in rows:
                if a <= x < y <= b and not n.startswith("bdlm/arm/"):
                    nested[n[5:]].append((x,y))
            kernels = list(db.execute(
                "SELECT start,end FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE start>=? AND end<=?", (a,b)))
            if not kernels or not nested["runner"]:
                raise ValueError("incomplete NVTX/CUDA kernel capture")
            result[name] = dict(wall_ms=(b-a)/1e6, gpu_kernel_union_ms=_covered_ms(kernels),
                kernel_count=len(kernels), scopes={n:dict(n=len(z), inclusive_ms=_covered_ms(z))
                                                   for n,z in sorted(nested.items())})
        return result
    finally:
        db.close()


def sample_runtime(sqlite_path):
    """Attribute CUDA API time inside sampler markers on the calling thread."""
    import sqlite3
    from collections import defaultdict
    from pathlib import Path

    with sqlite3.connect(Path(sqlite_path).resolve(strict=True).as_uri() + "?mode=ro", uri=True) as db:
        rows = db.execute("""
            WITH marks AS (
                SELECT n.start,n.end,n.globalTid,coalesce(n.text,s.value) AS label
                FROM NVTX_EVENTS n LEFT JOIN StringIds s ON n.textId=s.id
                WHERE n.end > n.start
            ), samples AS (
                SELECT substr(a.label,10) AS arm,m.start,m.end,m.globalTid
                FROM marks m JOIN marks a ON m.start>=a.start AND m.end<=a.end
                WHERE m.label='bdlm/sample' AND a.label LIKE 'bdlm/arm/%'
            )
            SELECT m.arm, s.value, max(m.start,r.start), min(m.end,r.end)
            FROM samples m JOIN CUPTI_ACTIVITY_KIND_RUNTIME r
                ON r.globalTid=m.globalTid AND r.start<m.end AND r.end>m.start
            JOIN StringIds s ON r.nameId=s.id
        """).fetchall()
    groups = defaultdict(list)
    for arm, api, start, end in rows:
        groups[arm, api].append((start, end))
    if {arm for arm, _ in groups} != {"mixed", "serial"}:
        raise ValueError("expected CUDA runtime API activity in both sampler arms")
    result = {"mixed": {}, "serial": {}}
    for (arm, api), durations in sorted(groups.items()):
        result[arm][api] = dict(n=len(durations), host_sum_ms=sum(b-a for a, b in durations)/1e6,
                                longest_ms=max(b-a for a, b in durations)/1e6)
    return result


@contextmanager
def allocation_history():
    """Capture sampler segment stacks without a whole decoder's trace evicting them."""
    from experiments.t2t.serving_slots.gemma_strict_sampler import SelectedRowSampler

    keys = ("num_device_alloc", "num_device_free", "num_alloc_retries", "num_ooms",
            "allocated_bytes.all.current", "reserved_bytes.all.current",
            "inactive_split_bytes.all.current")
    limit = 24_000
    stat = torch.cuda.memory_stats
    record = torch.cuda.memory._record_memory_history
    original = SelectedRowSampler.consume
    affected = []
    call_index = 0

    @wraps(original)
    def consume(sampler, rows, logits, **kwargs):
        nonlocal call_index
        call_index += 1
        age = sampler.age
        before = stat()
        record(enabled="all", context="all", stacks="all", max_entries=limit, clear_history=True)
        try:
            result = original(sampler, rows, logits, **kwargs)
            after = stat()
            added = after["num_device_alloc"] - before["num_device_alloc"]
            freed = after["num_device_free"] - before["num_device_free"]
            if added or freed:
                snapshot = torch.cuda.memory._snapshot()
                history, = snapshot["device_traces"]
                affected.append(dict(call=call_index, age=age, q=len(rows), added=added, freed=freed,
                                     trace_events=len(history), ring_full=len(history) >= limit,
                                     segments=_segment_events(history)))
            return result
        finally:
            record(enabled=None)

    before = stat()
    receipt = {}
    with patch.object(SelectedRowSampler, "consume", consume):
        yield receipt
    after = stat()
    receipt.update(before={k: before[k] for k in keys}, after={k: after[k] for k in keys},
                   sampler_calls=call_index, sampler_calls_with_device_activity=affected)


def _segment_events(history):
    segments = []
    pending = {}
    for event in history:
        action = event["action"]
        address = event.get("addr")
        if action == "alloc" and address in pending:
            pending.pop(address)["first_same_address_alloc_bytes"] = event["size"]
        elif action in ("segment_alloc", "segment_free", "segment_map", "segment_unmap", "oom"):
            segment = {key: event[key] for key in ("action", "size", "frames")}
            segments.append(segment)
            if action in ("segment_alloc", "segment_map") and address is not None:
                pending[address] = segment
            elif action in ("segment_free", "segment_unmap"):
                pending.pop(address, None)
    return segments


@contextmanager
def profile_arm(runner, arm):
    from bdlm_serving.runtime import mixedq_gemma_packed as packed
    from . import gemma_cohort, gemma_fixed
    from experiments.t2t.serving_slots.gemma_strict_sampler import SelectedRowSampler
    from experiments.t2t.serving_slots.gemma_strict_request import StrictRequest

    with ExitStack() as stack:
        def mark(obj, name, label):
            fn = getattr(obj, name)
            @wraps(fn)
            def wrapper(*a, **kw):
                with torch.cuda.nvtx.range("bdlm/" + label):
                    return fn(*a, **kw)
            stack.enter_context(patch.object(obj, name, wrapper))

        for mod in (gemma_cohort, gemma_fixed):
            mark(mod, "build_plan", "plan/" + mod.__name__.split(".")[-1])
            mark(mod, "make_forward_batch", "forward_batch")
        mark(gemma_cohort, "pack_wave", "pack_wave")
        mark(packed, "build_plan", "plan/recheck")
        for method in ("_check_plan", "_encoder_reads", "_load_encoder",
                       "_prepare_attention", "_reserve", "_forward"):
            mark(packed.GemmaPackedDecoder, method, method)
        mark(runner, "forward", "runner")
        mark(StrictRequest, "_encode", "encode")
        mark(SelectedRowSampler, "consume", "sample")
        model = runner.model.hf_model
        for layer in model.model.decoder.layers:
            mark(layer.experts, "forward", "experts")
        mark(model.model.decoder.self_conditioning, "forward", "conditioning")
        mark(model.lm_head, "forward", "lm_head")
        mark(runner.model._packed_decoder, "_project_logits", "logit_projection")
        with torch.cuda.nvtx.range("bdlm/arm/" + arm):
            yield


if __name__ == "__main__":
    import argparse
    import json
    ap = argparse.ArgumentParser()
    ap.add_argument("sqlite")
    ap.add_argument("--sample-runtime", action="store_true")
    args = ap.parse_args()
    reducer = sample_runtime if args.sample_runtime else summarize
    print(json.dumps(reducer(args.sqlite), indent=2))
