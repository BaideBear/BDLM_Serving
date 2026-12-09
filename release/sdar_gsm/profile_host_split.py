"""Host/GPU split for a sealed SDAR Mixed-Q run (diagnostic only).

Same replay contract as ``profile_large_batch``: run a prefix of a completed
reference run, verify delivered tokens, then write per-wave stage timings.
The difference is the clock: every stage records both wall time and the
calling thread's CPU time, so a stage that is mostly waiting on the device
shows ``wall >> cpu`` and one that is pure Python shows ``wall ~= cpu``.

No algorithm code is modified; wrappers only observe.
"""

import argparse
import cProfile
from collections import Counter
from dataclasses import replace
from functools import wraps
from importlib import import_module
import json
import os
from pathlib import Path
from time import perf_counter_ns, thread_time_ns


def profile(reference, destination, gpu, count):
    import torch
    from bdlm_serving.runtime import mixedq_request_srt as req
    from bdlm_serving.runtime import mixedq_transport as tx
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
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

    def wrap(obj, attr, label, *, gpu_clock=False, static=False):
        original = getattr(obj, attr)

        @wraps(original)
        def timed(*a, **kw):
            if current is None:
                return original(*a, **kw)
            tag = ("prompt." if "prefill" in stack else "decode.") + label
            if label == "prefill":
                tag = "prompt.prefill"
            parent = stack[-1] if stack else "other"
            wall0, cpu0 = perf_counter_ns(), thread_time_ns()
            event = None
            stack.append(tag)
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
                wall = perf_counter_ns() - wall0
                cpu = thread_time_ns() - cpu0
                current["wall_ns"][tag] += wall
                current["cpu_ns"][tag] += cpu
                current["wall_ns"][parent] -= wall
                current["cpu_ns"][parent] -= cpu
                stack.pop()

        setattr(obj, attr, staticmethod(timed) if static else timed)

    budget = import_module("experiments.sdar-serving.budget_wave")
    wave = import_module("experiments.sdar-serving.srt_wave")
    atlas = import_module("experiments.sdar-serving.atlas_sampler")
    open32 = import_module("experiments.t2t.serving_slots.ordered_p.llada_open32")
    policy = import_module("experiments.gemma-serving.mixedq_policy")
    for obj, attr, label, kwargs in (
        (req._Driver, "prefill", "prefill", {}),
        (req._Driver, "forward", "driver_forward", {}),
        (req, "_forward_batch", "row_build", {}),
        (req, "_finite_logits_flag", "finite", {}),
        (req, "_decoder_receipt", "row_receipt", {}),
        (req, "_check_decoder_visibility", "visibility", {}),
        (ScheduleBatch, "prepare_for_bdlm_mixedq", "schedule_prepare", {}),
        (ScheduleBatch, "get_model_worker_batch", "worker_batch", {}),
        (ScheduleBatch, "__init__", "sched_init", {}),
        (tx, "build_plan", "build_plan", {}),
        (ForwardBatch, "init_new", "fb_init", {"static": True}),
        (ForwardBatch, "__init__", "fb_ctor", {}),
        (tx.MixedQTransport, "receive", "tx_recv", {}),
        (tx.MixedQTransport, "set_positions", "tx_pos", {}),
        (tx.MixedQTransport, "attach", "tx_attach", {}),
        (tx.MixedQTransport, "begin_forward", "tx_begin", {}),
        (budget, "menu_for", "menu", {}),
        (policy.EdgeR2Policy, "plan_menus", "planner", {}),
        (wave, "execute", "execute", {}),
        (wave.ServingRequest, "select", "select", {}),
        (wave.ServingRequest, "settle", "settle", {}),
        (atlas.FrozenAtlasRequest, "step", "step", {}),
        (atlas.FrozenAtlasRequest, "_call_plan", "call_plan", {}),
        (atlas.AtlasRequest, "_retire", "retire", {}),
        (atlas.AtlasRequest, "_observed_gate", "gate", {}),
        (open32, "ordinary", "ordinary", {}),
        (wave._PaidBackend, "_native_greedy", "sampler", {"static": True}),
    ):
        wrap(obj, attr, label, **kwargs)
    wrap(ModelRunner, "forward", "model", gpu_clock=True)

    base = runner_mixedq._backend_class()

    class TimedBackend(base):
        def advance(self, active):
            nonlocal current
            if not active[0].state.spec.request_id.startswith("sdar-gsm-m-"):
                return super().advance(active)
            rec = current = dict(
                index=len(rows), active=len(active),
                incoming=sum(x.state.cached_end < x.state.origin for x in active),
                wall_ns=Counter(), cpu_ns=Counter(),
            )
            start = perf_counter_ns()
            try:
                output = super().advance(active)
                rec["decoder_q"] = output.decoder_q
                return output
            finally:
                rec["wave_ns"] = perf_counter_ns() - start
                rows.append(rec)
                current = None

    runner_mixedq._backend_class = lambda: TimedBackend
    prof = cProfile.Profile() if os.environ.get("PROFILE_CPROFILE") == "1" else None
    if prof is not None:
        prof.enable()
    try:
        result = runner_mixedq.run_mixedq(
            plan=plan, checkpoint=cfg.checkpoint, checkout=cfg.checkout,
            timing=cfg.timing, timing_sha256=cfg.timing_sha256, gains=cfg.gains,
            gains_sha256=cfg.gains_sha256, atlas_sha256=cfg.atlas_sha256,
            output=destination / "diagnostic-only", tokenizer=tok,
            max_total_tokens=receipt["max_total_tokens"], headroom_percent=0,
        )
    finally:
        if prof is not None:
            prof.disable()
            prof.dump_stats(str(destination / "prof.out"))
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
    hand.ENTRIES["sdar-host-split"] = __name__
    hand.child_args = lambda *_: [
        "-B", "-u", "-m", "release.sdar_gsm.profile_host_split", "child",
        str(args.reference), str(args.destination), "--gpu", str(args.gpu),
        "--count", str(args.count),
    ]
    hand.main(["sdar-host-split", "--gpu", str(args.gpu),
               "--python", os.environ["PROFILE_PYTHON"],
               "--run-dir", str(args.destination), "--timeout", "1800", "--execute", "--"])


if __name__ == "__main__":
    main()
