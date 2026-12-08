"""Isolated GPU4 diagnostic. Reuses the completed BS16 run's exact artifacts."""
import argparse
from collections import Counter
from dataclasses import replace
from functools import wraps
from importlib import import_module
import json
import os
from pathlib import Path
import sys
from time import perf_counter


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("guard", "child"))
    p.add_argument("reference", type=Path)
    p.add_argument("destination", type=Path)
    args = p.parse_args()
    hand = import_module("experiments.sdar-serving.gpu_handoff")
    if args.action == "guard":
        hand.ENTRIES["sdar-profile"] = __name__
        hand.child_args = lambda *_: ["-B", "-u", "-m", "release.sdar_gsm.kernel_profile",
                                       "child", str(args.reference), str(args.destination)]
        hand.main(["sdar-profile", "--gpu", "4", "--python", os.environ["PROFILE_PYTHON"],
                   "--run-dir", str(args.destination), "--timeout", "1200", "--execute", "--"])
        return
    hand.verify_device(4)
    import torch
    from . import cli, runner_mixedq
    from .workload import load_workload, build_queue
    from bdlm_serving.runtime import mixedq_request_srt as req
    if os.environ.get("SDAR_PROFILE_FROZEN_PREFIX") == "1":
        from .profile_prefix import install
        install(req)
    ref = json.loads((args.reference / "sdar-gsm/receipt.json").read_text())
    argv = json.loads((args.reference / "handoff.json").read_text())["command"]
    cfg = cli.parse_args(argv[argv.index("--workload"):])
    assert ref["status"] == "complete" and ref["batch"] == 16 and ref["headroom_percent"] == 0
    tok = cli._tokenizer(cfg.checkpoint)
    full = build_queue(load_workload(cfg.workload), tok, batch=16)
    assert full.queue_sha256 == ref["queue_sha256"]
    short = replace(full, warmup=full.warmup[:16], measurement=full.measurement[:64],
                    count=64, unique_count=64)
    dest = args.destination
    stage = []
    exclusive = Counter()
    current = None
    captured = set()
    rows = []

    def wrap(obj, attr, name):
        orig = getattr(obj, attr)
        @wraps(orig)
        def timed(*a, **k):
            if current is None:
                return orig(*a, **k)
            tag = name if name != "forward" else ("prompt.forward" if "prefill" in stage else "decode.forward")
            if name == "forward" and "prefill" in stage:
                current["prompt_rows"] += sum(len(job[1]) for job in a[1])
            parent = stage[-1] if stage else "other"
            stage.append(tag)
            start = perf_counter()
            try:
                with torch.profiler.record_function(tag) if current["trace"] else nullcontext():
                    return orig(*a, **k)
            finally:
                dt = (perf_counter() - start) * 1000
                exclusive[tag] += dt
                exclusive[parent] -= dt
                stage.pop()
        setattr(obj, attr, timed)

    from contextlib import nullcontext
    wave = import_module("experiments.sdar-serving.srt_wave")
    budget = import_module("experiments.sdar-serving.budget_wave")
    for obj, attr, tag in ((req._Driver, "prefill", "prefill"), (req._Driver, "forward", "forward"),
                           (req, "_finite_logits_flag", "finite"), (budget, "advance", "budget"),
                           (budget, "menu_for", "menu"), (wave, "execute", "execute"),
                           (wave.ServingRequest, "settle", "settle"),
                           (wave._PaidBackend, "sample", "sampler")):
        wrap(obj, attr, tag)
    from sglang.srt.model_executor.model_runner import ModelRunner
    wrap(ModelRunner, "forward", "model")
    from sglang.srt.layers.logits_processor import LogitsProcessor
    wrap(LogitsProcessor, "forward", "lm_head")
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    wrap(req, "_decoder_receipt", "row_receipt")
    wrap(req, "_check_decoder_visibility", "visibility")
    wrap(ScheduleBatch, "prepare_for_bdlm_mixedq", "schedule_prepare")
    wrap(ScheduleBatch, "get_model_worker_batch", "worker_batch")
    base = runner_mixedq._backend_class()
    class Diag(base):
        def advance(self, active):
            nonlocal current
            measured = active[0].state.spec.request_id.startswith("sdar-gsm-m-")
            if not measured:
                return super().advance(active)
            prompt = sum(x.state.cached_end < x.state.origin for x in active)
            key = "decode" if not prompt else "refill" if prompt == 1 else "multiple"
            trace = len(active) == 16 and key not in captured and key != "multiple" and len(rows) >= 4
            current = dict(i=len(rows), n=len(active), incoming=prompt, prompt_rows=0, trace=trace)
            exclusive.clear()
            prof = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                       torch.profiler.ProfilerActivity.CUDA]) if trace else nullcontext()
            with prof:
                start = perf_counter()
                result = super().advance(active)
                wall = (perf_counter() - start) * 1000
            exclusive["other"] += wall
            current.update(wall_ms=wall, exclusive_ms=dict(exclusive), q=result.decoder_q)
            if trace:
                captured.add(key)
                prof.export_chrome_trace(str(dest / (key + ".trace.json")))
            rows.append(current)
            current = None
            return result
    runner_mixedq._backend_class = lambda: Diag
    try:
        runner_mixedq.run_mixedq(plan=short, checkpoint=cfg.checkpoint, checkout=cfg.checkout,
                                 timing=cfg.timing, timing_sha256=cfg.timing_sha256, gains=cfg.gains,
                                 gains_sha256=cfg.gains_sha256, atlas_sha256=cfg.atlas_sha256,
                                 output=dest / "diagnostic-only", tokenizer=tok,
                                 max_total_tokens=ref["max_total_tokens"])
    finally:
        (dest / "waves.json").write_text(json.dumps(rows))


if __name__ == "__main__":
    main()
