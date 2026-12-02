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
        with torch.cuda.nvtx.range("bdlm/arm/" + arm):
            yield


if __name__ == "__main__":
    import argparse
    import json
    ap = argparse.ArgumentParser()
    ap.add_argument("sqlite")
    print(json.dumps(summarize(ap.parse_args().sqlite), indent=2))
