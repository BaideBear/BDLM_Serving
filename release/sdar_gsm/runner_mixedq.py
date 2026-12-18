"""SDAR Mixed-Q arm for the formal GSM8K queue.

The registered ``MixedQBackend`` is subclassed, not edited, so the historical
256/2048 SDAR replay and its validators remain intact.  The subclass adds the
per-request T2T count that the SDAR controller already emits.
"""
from __future__ import annotations

import importlib
import json
import os
import atexit
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping

from .runner_common import combine_phases, output_rows, write_json, write_jsonl
from .workload import QueuePlan

_ADVANCE_TRACE = os.environ.get("SDAR_WAVE_TIMING")
_ADVANCE_ROWS: list[dict] = []
_HOST_PROFILE = os.environ.get("SDAR_HOST_PROFILE")
if _HOST_PROFILE:
    _HOST_PROFILE_PATH, _profile_start, _profile_count = _HOST_PROFILE.rsplit(":", 2)
    _HOST_PROFILE_START, _HOST_PROFILE_COUNT = int(_profile_start), int(_profile_count)
else:
    _HOST_PROFILE_PATH = None
    _HOST_PROFILE_START = _HOST_PROFILE_COUNT = 0
_HOST_PROFILER = None
_HOST_SEEN = 0


def _dump_advance_rows():
    if not _ADVANCE_TRACE or not _ADVANCE_ROWS:
        return
    with open(f"{_ADVANCE_TRACE}.advance.json", "w", encoding="utf-8") as handle:
        json.dump({"rows": _ADVANCE_ROWS}, handle)


def _dump_host_profile():
    if _HOST_PROFILER is None or not _HOST_PROFILE_PATH:
        return
    import pstats
    with open(f"{_HOST_PROFILE_PATH}.txt", "w", encoding="utf-8") as handle:
        pstats.Stats(_HOST_PROFILER, stream=handle).sort_stats("tottime").print_stats(45)


atexit.register(_dump_advance_rows)
atexit.register(_dump_host_profile)


def _digest(path: str | Path) -> str:
    from hashlib import sha256

    digest = sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_mixedq_inputs(*, checkpoint: str | Path, timing: str | Path,
                       timing_sha256: str, gains: str | Path,
                       gains_sha256: str, atlas_sha256: str, batch: int):
    from bdlm_serving.runtime.mixedq_gain_table import GainTable

    policy_timing = importlib.import_module("experiments.sdar-serving.policy_timing")
    if _digest(timing) != timing_sha256:
        raise ValueError("SDAR timing input digest mismatch")
    if _digest(gains) != gains_sha256:
        raise ValueError("SDAR gain-table digest mismatch")
    table = GainTable(gains, atlas_sha256=atlas_sha256, block_size=32,
                      offers=policy_timing.OFFERS, model="sdar")
    if any(table.get(32, 32, 0, q) is None for q in policy_timing.OFFERS):
        raise ValueError("SDAR gain table lacks a legal budget")
    db = policy_timing.load_policy_time(timing, timing_sha256)
    timing_payload = json.loads(Path(timing).read_bytes())
    config = json.loads((Path(checkpoint) / "config.json").read_bytes())
    if policy_timing.fingerprint(config) != timing_payload["runtime"]["checkpoint_config"]:
        raise ValueError("SDAR timing table and serving checkpoint differ")
    if batch not in timing_payload["required_batches"]:
        # Tiny batches have no same-batch slice; StaticTimeDB.slice_for clamps to
        # the smallest measured batch under MIXEDQ_CROSS_N (default on). Recorded
        # as an explicit approximation for the BS1/2/4/8 probes.
        if not (batch < 16 and os.environ.get("SDAR_TINY_BATCH_NEAREST_SLICE", "1") == "1"):
            raise ValueError(f"SDAR timing input has no required slice for BS{batch}")
    if not db.slice_for(batch).points:
        raise ValueError(f"SDAR timing input has no qualified points for BS{batch}")
    return table, db, timing_payload, config


def _backend_class(fixed_quality=None):
    base = importlib.import_module("experiments.sdar-serving.mixedq_fifo").MixedQBackend

    class GSMMixedQBackend(base):
        """MixedQBackend with an observed per-request T2T ledger."""

        resident_eos_drain = True

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.t2t_by_rid: dict[str, int] = {}
            self.t2t_total = 0
            self.forward_cuda_ms = 0.0
            self.prefill_wall_ms = 0.0
            self.timed = None
            self.q64_counts = None
            self.advance_budget = (self.budget.advance if fixed_quality is None
                                   else fixed_quality.advance)

        def open(self, request):
            live = super().open(request)
            live.state.backend.use_native_greedy()
            self.ledger[request.rid] = [0, 0, 0, 0]
            self.t2t_by_rid[request.rid] = 0
            return live

        def advance(self, active):
            fifo = importlib.import_module("experiments.gemma-serving.native_fifo")
            if not active or tuple(map(id, active)) != tuple(map(id, self.driver.live)):
                raise RuntimeError("FIFO and SGLang rosters differ")
            global _HOST_PROFILER, _HOST_SEEN
            profiling = False
            if _HOST_PROFILE_PATH:
                profiling = (_HOST_PROFILE_START <= _HOST_SEEN
                             < _HOST_PROFILE_START + _HOST_PROFILE_COUNT)
                _HOST_SEEN += 1
                if profiling and _HOST_PROFILER is None:
                    import cProfile
                    _HOST_PROFILER = cProfile.Profile()
                    try:
                        with open(f"{_HOST_PROFILE_PATH}.started", "w", encoding="ascii") as mark:
                            mark.write(f"advance={_HOST_SEEN}\n")
                    except OSError:
                        pass
            if profiling:
                _HOST_PROFILER.enable()
            marked = _ADVANCE_TRACE is not None
            if marked:
                import time
                probe_clock = time.perf_counter_ns
                probe0 = probe_clock()
            if self.timed is not None:
                import time
                prefill_tick = time.perf_counter_ns()
            self.driver.prefill()
            if marked:
                probe1 = probe_clock()
            if self.timed is not None:
                self.prefill_wall_ms += (time.perf_counter_ns()-prefill_tick)/1e6
                self.timed[0].record()
            decision, _, events, _ = self.advance_budget(
                self.driver, self.policy, self.gains, reserve=True,
            )
            if self.q64_counts is not None:
                self.q64_counts["q64_selected_requests"] += sum(action["offer"] == 64 for action in decision["actions"])
                self.q64_counts["q64_physical_requests"] += sum(event["Q"] == 64 for event in events)
            if marked:
                probe2 = probe_clock()
            completed = []
            wave_t2t = 0
            for live, event in zip(active, events):
                state = live.state
                ctrl = state.controller
                rid = state.spec.request_id
                counts = self.ledger[rid]
                for i, key in enumerate(("F", "Q", "M2T", "T2T")):
                    counts[i] += event[key]
                self.t2t_by_rid[rid] = counts[3]
                wave_t2t += event["T2T"]
                if ctrl.done:
                    tokens = tuple(ctrl.tokens)
                    completed.append(fifo.NativeResult(
                        rid=rid,
                        output_ids=tokens,
                        committed_tokens=sum(t not in ctrl.special for t in tokens),
                        stop="eos" if ctrl.eos_stop is not None else "cap",
                        decoder_forwards=counts[0],
                        decoder_q=counts[1],
                        decoder_m2t=counts[2],
                        generation_encoder_forwards=0,
                        generation_encoder_q=0,
                        prefill_q=ctrl.prefill["Q"],
                    ))
            self.t2t_total += wave_t2t
            if marked:
                probe3 = probe_clock()
            self.synchronize()
            if marked:
                probe4 = probe_clock()
                marks = getattr(self.driver, "budget_wave_marks", (0.0, 0.0, 0.0, 0))
                menu_ms, solve_ms, validate_ms = marks[:3]
                decision_q = marks[3] if len(marks) > 3 else 0
                open_total = getattr(self, "open_ms_total", 0.0)
                open_delta = open_total - getattr(self, "_open_seen", 0.0)
                self._open_seen = open_total
                _ADVANCE_ROWS.append(dict(
                    forward=int(self.driver.physical_forwards), active=len(active),
                    prefill_ms=(probe1 - probe0) / 1e6,
                    execute_ms=(probe2 - probe1) / 1e6,
                    settle_ms=(probe3 - probe2) / 1e6,
                    sync_ms=(probe4 - probe3) / 1e6,
                    menu_ms=menu_ms, solve_ms=solve_ms, validate_ms=validate_ms,
                    open_ms=open_delta, q=decision_q))
            if self.timed is not None:
                self.timed[1].record()
                self.timed[1].synchronize()
                self.forward_cuda_ms += self.timed[0].elapsed_time(self.timed[1])
            if profiling:
                _HOST_PROFILER.disable()
                if _HOST_SEEN == _HOST_PROFILE_START + _HOST_PROFILE_COUNT:
                    _dump_host_profile()
            return fifo.NativeWave(
                tuple(completed),
                decision["actual_q"],
                (len(active),),
                sum(event["M2T"] for event in events),
            )

    return GSMMixedQBackend


def run_mixedq(
    *,
    plan: QueuePlan,
    checkpoint: str | Path,
    checkout: str | Path,
    timing: str | Path,
    timing_sha256: str,
    gains: str | Path,
    gains_sha256: str,
    atlas_sha256: str,
    output: str | Path,
    tokenizer,
    max_total_tokens: int,
    headroom_percent: int = 0,
    mem_fraction_static: float = 0.80,
    group=None,
) -> dict[str, Any]:
    """Run the Mixed-Q arm; ``group`` is this process's tensor parallel rank, if any.

    Every rank executes the same controller on one GPU. Only the model forward is sharded,
    so the decode time of record is the one observed on rank 0.
    """
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    srt = importlib.import_module("tools.mixedq_llada_runner")
    policy_timing = importlib.import_module("experiments.sdar-serving.policy_timing")
    budget_wave = importlib.import_module("experiments.sdar-serving.budget_wave")
    fifo = importlib.import_module("experiments.gemma-serving.native_fifo")
    gains_table, db, timing_payload, config = load_mixedq_inputs(
        checkpoint=checkpoint,
        timing=timing,
        timing_sha256=timing_sha256,
        gains=gains,
        gains_sha256=gains_sha256,
        atlas_sha256=atlas_sha256,
        batch=plan.batch,
    )
    expected_import = srt.check_checkout(Path(checkout), require_transport=True)
    receipt: dict[str, Any] = {
        "schema": "sdar-gsm-mixedq-greedy-receipt-v2",
        "decode": {"token": "argmax", "confidence": "unfiltered_softmax",
                   "threshold": 0.9, "comparison": "strict_gt", "do_sample": False,
                   "fallback": "topk1_per_eligible_physical_block", "t2t": False},
        "arm": "mixedq",
        "status": "starting",
        "gpu_started": False,
        "batch": plan.batch,
        "queue_count": plan.count,
        "unique_count": plan.unique_count,
        "cap": plan.cap,
        "headroom_percent": headroom_percent,
        "kv_layout": "sealed-prefix-two-active-blocks-v1",
        "resident_eos_drain": True,
        "timing_sha256": timing_sha256,
        "gains_sha256": gains_sha256,
        "atlas_sha256": atlas_sha256,
        "checkout": str(checkout),
        "queue_sha256": plan.queue_sha256,
        "max_total_tokens": int(max_total_tokens),
        "mem_fraction_static": mem_fraction_static,
        "checkpoint_config_fingerprint": policy_timing.fingerprint(config),
        "timing_runtime": timing_payload["runtime"],
        "tensor_parallel": group.to_dict() if group is not None else {"size": 1, "rank": 0},
    }
    captured: dict[str, Any] = {}
    from release.fixed_quality.policy import SDARFixed, configured_arm

    fixed_arm = configured_arm()
    if fixed_arm is not None and plan.warmup:
        raise ValueError("fixed-budget quality requires MIXEDQ_WARMUP_COUNT=0")
    row_target = os.environ.get("SDAR_EXPERIMENT_SOFT_Q_TARGET")
    if row_target is not None:
        if fixed_arm is not None or not row_target.isascii() or not row_target.isdecimal():
            raise ValueError("SDAR_EXPERIMENT_SOFT_Q_TARGET requires a positive dynamic budget")
        row_target = int(row_target)
        if not 1 <= row_target <= db.runtime_row_limit:
            raise ValueError("experimental SDAR soft Q target exceeds the supported bounds")
    fixed_quality = SDARFixed(fixed_arm) if fixed_arm is not None else None
    backend_cls = _backend_class(fixed_quality)

    def factory():
        policy = budget_wave.make_policy(db, plan.batch, margin_percent=headroom_percent,
                                         row_target=row_target)
        receipt["soft_query_row_target"] = policy.row_target
        return policy

    def exercise_loaded(runner, config, report, bind):
        import torch
        from bdlm_serving.runtime.mixedq_request_srt import _Driver
        from bdlm_serving.runtime.mixedq_srt import selective_decoder_logits

        sampled_logits = os.environ.get("SDAR_SAMPLED_LOGITS", "1") == "1"
        logits_context = lambda: selective_decoder_logits(
            runner, sampled_rows=sampled_logits
        )
        receipt["effective_max_total_tokens"] = runner.max_total_num_tokens
        if runner.max_total_num_tokens != max_total_tokens:
            raise RuntimeError(
                f"Mixed-Q allocated {runner.max_total_num_tokens} KV rows; "
                f"expected {max_total_tokens}"
            )
        driver = _Driver(
            runner, config, bind, {},
            schedule_transport=True,
            frozen=True,
            audit_kv=False,
            single_schedule_plan=True,
            use_committed_prefix=True,
            setwise_slot_checks=True,
            reuse_read_prefix=True,
            sealed_active_window=True,
            compact_prefix_fa2=os.environ.get("SDAR_COMPACT_PREFIX_FA2") == "1",
            external_decoder_readback=os.environ.get("SDAR_PACKED_DECODER_CHECK") == "1",
            use_sampled_logits=sampled_logits,
            backend="flashinfer_fa2",
            prefill_backend="sglang_triton",
            prefill_max_requests=16,
        )
        if (
            os.environ.get("SDAR_FA2_WORKSPACE_REUSE", "0") == "1"
            and os.environ.get("SDAR_COMPACT_PREFIX_FA2") == "1"
        ):
            from bdlm_serving.runtime.mixedq_backends import DecoderFA2Workspace
            driver.decoder_fa2_workspace = DecoderFA2Workspace(runner.device)
        backend = backend_cls(
            driver,
            factory(),
            gains_table,
            device=runner.device,
            special_ids=tokenizer.all_special_ids,
            synchronize=lambda: torch.cuda.synchronize(runner.device),
        )
        warmup = None
        if plan.warmup:
            with logits_context():
                warmup = fifo.run_fifo(
                    plan.warmup_requests(), backend, max_active=plan.batch
                )
        if os.environ.get("SDAR_GC_OFF") == "1":
            import gc
            gc.collect()
            gc.disable()
        import importlib as _il
        _srt_wave = _il.import_module("experiments.sdar-serving.srt_wave")
        _srt_wave.FORWARD_EVENTS = []
        backend.timed = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        if os.environ.get("SCHEDULER_RECORD_Q64_COUNTS") == "1":
            backend.q64_counts = dict(q64_selected_requests=0, q64_physical_requests=0)
        before = (backend.forward_cuda_ms, backend.prefill_wall_ms)
        with logits_context():
            measurement = fifo.run_fifo(
                plan.measurement_requests(), backend, max_active=plan.batch,
            )
        backend.timed = None
        torch.cuda.synchronize(runner.device)
        pure_forward_ms = sum(a.elapsed_time(b) for a, b in _srt_wave.FORWARD_EVENTS)
        _srt_wave.FORWARD_EVENTS = None
        captured["decode_timing"] = dict(
            forward_cuda_ms=pure_forward_ms,
            decode_span_ms=backend.forward_cuda_ms-before[0],
            prefill_wall_ms=backend.prefill_wall_ms-before[1])
        if backend.q64_counts is not None:
            captured["q64_counts"] = backend.q64_counts
        if driver.live or backend.ledger:
            raise RuntimeError("SDAR GSM FIFO leaked a request or KV slot")
        captured["warmup"] = warmup
        captured["measurement"] = measurement
        captured["t2t_by_rid"] = dict(backend.t2t_by_rid)
        captured["t2t_warmup"] = sum(
            backend.t2t_by_rid.get(item.rid, 0) for item in plan.warmup
        )
        captured["t2t_measurement"] = sum(
            backend.t2t_by_rid.get(item.rid, 0) for item in plan.measurement
        )
        report["gpu_started"] = True
        report["sglang_patch_import"] = str(expected_import)

    # The dense 8B and the 30B-A3B MoE checkpoint share the SDAR controller; only the
    # registered SGLang model class differs.
    architecture = (config.get("architectures") or [None])[0]
    model_identity = {
        "SDARForCausalLM": ("SDARForCausalLM", "mixedq_sdar_models.sdar"),
        "SDARMoeForCausalLM": ("SDARMoeForCausalLM", "mixedq_sdar_models.sdar_moe"),
    }.get(architecture)
    if model_identity is None:
        raise ValueError(f"unsupported SDAR architecture {architecture!r}")
    args = SimpleNamespace(
        benchmark=False,
        checkpoint=Path(checkpoint),
        deterministic=False,
    )
    try:
        runner_report: dict[str, Any] = {}
        srt.run(
            args,
            config,
            runner_report,
            expected_import,
            exercise_loaded=exercise_loaded,
            max_requests=plan.batch,
            max_tokens=int(max_total_tokens),
            model_identity=model_identity,
            mem_fraction_static=mem_fraction_static,
        )
        if "measurement" not in captured:
            raise RuntimeError("Mixed-Q exercise did not run the formal measurement")
        summary = combine_phases(
            captured["warmup"],
            captured["measurement"],
            warmup_t2t=captured["t2t_warmup"],
            measurement_t2t=captured["t2t_measurement"],
        )
        summary["measurement"].update(captured["decode_timing"])
        if "q64_counts" in captured:
            summary["measurement"].update(captured["q64_counts"])
        outputs = output_rows(
            plan,
            captured["measurement"],
            t2t_by_rid=captured["t2t_by_rid"],
            output_source="mixedq-controller",
        )
        write_jsonl(output / "outputs.jsonl", outputs)
        write_jsonl(output / "queue-manifest.jsonl",
                    [item.manifest() for item in (*plan.warmup, *plan.measurement)])
        if fixed_quality is not None:
            fixed_receipt = fixed_quality.ledger.receipt()
            if fixed_receipt["requests"] != plan.count:
                raise RuntimeError("fixed quality budget ledger has an incomplete roster")
            receipt["fixed_quality"] = fixed_receipt
        receipt.update(status="complete", runner=runner_report, summary=summary,
                       outputs_exported=True)
        return receipt
    except Exception as exc:
        receipt.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        write_json(output / "receipt.json", receipt)
