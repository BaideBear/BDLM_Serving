"""Stage timing for a sealed SDAR Mixed-Q run, without per-wave synchronization."""

import argparse
from collections import Counter
from dataclasses import replace
from functools import wraps
from importlib import import_module
import json
import os
from pathlib import Path
from time import perf_counter_ns


def profile(reference, destination, gpu, count):
    import torch
    from bdlm_serving.runtime import mixedq_request_srt as req
    from . import cli, runner_mixedq
    from .workload import build_queue, load_workload
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.managers.schedule_batch import ScheduleBatch

    hand = import_module("experiments.sdar-serving.gpu_handoff")
    hand.verify_device(gpu)
    receipt = json.loads((reference / "sdar-gsm/receipt.json").read_text())
    argv = json.loads((reference / "handoff.json").read_text())["command"]
    cfg = cli.parse_args(argv[argv.index("--workload"):])
    tok = cli._tokenizer(cfg.checkpoint)
    full = build_queue(load_workload(cfg.workload), tok, batch=cfg.batch)
    if (receipt["status"] != "complete" or receipt["arm"] != "mixedq"
            or full.queue_sha256 != receipt["queue_sha256"]
            or not cfg.batch <= count <= full.count):
        raise ValueError("profile does not match a completed Mixed-Q reference")
    plan = replace(full, measurement=full.measurement[:count],
                   count=count, unique_count=min(full.unique_count, count))

    rows = []
    gpu_events = []
    stack = []
    current = None

    def wrap(obj, attr, label, *, gpu_clock=False):
        original = getattr(obj, attr)

        @wraps(original)
        def timed(*a, **kw):
            if current is None:
                return original(*a, **kw)
            tag = "prompt." if "prefill" in stack else "decode."
            tag = label if label == "prefill" else tag + label
            parent = stack[-1] if stack else "other"
            stack.append(tag)
            start = perf_counter_ns()
            event = None
            try:
                if gpu_clock:
                    begin = torch.cuda.Event(enable_timing=True)
                    end = torch.cuda.Event(enable_timing=True)
                    begin.record()
                    batch = a[1] if len(a) > 1 else kw["forward_batch"]
                    event = (current["index"], tag, batch.input_ids.numel(), begin, end)
                return original(*a, **kw)
            finally:
                if event is not None:
                    event[-1].record()
                    gpu_events.append(event)
                elapsed = perf_counter_ns() - start
                current["exclusive_ns"][tag] += elapsed
                current["exclusive_ns"][parent] -= elapsed
                stack.pop()
        setattr(obj, attr, timed)

    budget = import_module("experiments.sdar-serving.budget_wave")
    wave = import_module("experiments.sdar-serving.srt_wave")
    policy = import_module("experiments.gemma-serving.mixedq_policy")
    for obj, attr, label in (
        (req._Driver, "prefill", "prefill"),
        (req._Driver, "forward", "driver_forward"),
        (req, "_finite_logits_flag", "finite"),
        (req, "_decoder_receipt", "row_receipt"),
        (req, "_check_decoder_visibility", "visibility"),
        (ScheduleBatch, "prepare_for_bdlm_mixedq", "schedule_prepare"),
        (ScheduleBatch, "get_model_worker_batch", "worker_batch"),
        (budget, "menu_for", "menu"),
        (policy.EdgeR2Policy, "plan_menus", "planner"),
        (wave, "execute", "execute"),
        (wave.ServingRequest, "settle", "settle"),
        (wave._PaidBackend, "sample", "sampler"),
    ):
        wrap(obj, attr, label)
    wrap(ModelRunner, "forward", "model", gpu_clock=True)
    base = runner_mixedq._backend_class()

    class TimedBackend(base):
        def advance(self, active):
            nonlocal current
            if not active[0].state.spec.request_id.startswith("sdar-gsm-m-"):
                return super().advance(active)
            rec = current = dict(
                index=len(rows), active=len(active), exclusive_ns=Counter(),
                incoming=sum(x.state.cached_end < x.state.origin for x in active),
            )
            start = perf_counter_ns()
            try:
                output = super().advance(active)
                rec["decoder_q"] = output.decoder_q
                return output
            finally:
                rec["wall_ns"] = perf_counter_ns() - start
                rec["exclusive_ns"]["other"] += rec["wall_ns"]
                rows.append(rec)
                current = None

    runner_mixedq._backend_class = lambda: TimedBackend
    result = runner_mixedq.run_mixedq(
        plan=plan, checkpoint=cfg.checkpoint, checkout=cfg.checkout,
        timing=cfg.timing, timing_sha256=cfg.timing_sha256, gains=cfg.gains,
        gains_sha256=cfg.gains_sha256, atlas_sha256=cfg.atlas_sha256,
        output=destination / "diagnostic-only", tokenizer=tok,
        max_total_tokens=receipt["max_total_tokens"], headroom_percent=0,
    )
    # CUDA spans are a second view of the timeline, not added to wall durations.
    # run_mixedq drains and synchronizes the FIFO before returning.
    for index, tag, q, begin, end in gpu_events:
        rows[index].setdefault("cuda", []).append(
            dict(stage=tag, q=q, stream_span_ms=begin.elapsed_time(end))
        )
    reference_prefix = []
    with (reference / "sdar-gsm/outputs.jsonl").open() as source:
        for i, line in enumerate(source):
            if i == count:
                break
            reference_prefix.append(json.loads(line))
    with (destination / "diagnostic-only/outputs.jsonl").open() as source:
        outputs = [json.loads(line) for line in source]
    compare = ("rid", "output_ids", "decoder_q", "decoder_forwards", "decoder_m2t", "stop")
    (destination / "stages.json").write_text(json.dumps(dict(
        batch=cfg.batch, count=count, source_queue_sha256=full.queue_sha256,
        matching_reference_requests=sum(all(a[k] == b[k] for k in compare)
                                        for a, b in zip(reference_prefix, outputs, strict=True)),
        summary=result["summary"]["measurement"], waves=rows), separators=(",", ":")))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("guard", "child"))
    p.add_argument("reference", type=Path)
    p.add_argument("destination", type=Path)
    p.add_argument("--gpu", type=int, choices=(0, 4), required=True)
    p.add_argument("--count", type=int, default=512)
    args = p.parse_args()
    if args.action == "child":
        profile(args.reference, args.destination, args.gpu, args.count)
        return
    hand = import_module("experiments.sdar-serving.gpu_handoff")
    hand.ENTRIES["sdar-stage-profile"] = __name__
    hand.child_args = lambda *_: [
        "-B", "-u", "-m", "release.sdar_gsm.profile_large_batch", "child",
        str(args.reference), str(args.destination), "--gpu", str(args.gpu),
        "--count", str(args.count),
    ]
    hand.main(["sdar-stage-profile", "--gpu", str(args.gpu),
               "--python", os.environ["PROFILE_PYTHON"],
               "--run-dir", str(args.destination), "--timeout", "1800", "--execute", "--"])


if __name__ == "__main__":
    main()
