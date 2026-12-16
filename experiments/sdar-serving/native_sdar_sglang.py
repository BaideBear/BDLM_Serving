"""Real native SGLang SDAR backend, physical ledger, and FIFO CLI.

GPU is never started by import or tests.  On a qualified GPU run this module:
* launches the unmodified SGLang SDAR engine with LowConfidence B32/0.9;
* injects observation wrappers in the scheduler process (not source edits);
* writes one JSON line per physical ``ModelRunner.forward``;
* writes one JSON line per native LowConfidence scheduler call with the actual
  MASK-to-token transitions;
* drives the frozen 256 warmup / 2048 timed finite FIFO using the shared LLaDA
  accounting driver.

No sampler is changed.  LowConfidence remains its upstream argmax/confidence
algorithm; the checkpoint's temperature/top-k/top-p recommendation is recorded
as an unmatched condition by ``native_contract``.
"""
from __future__ import annotations

from concurrent import futures
from dataclasses import dataclass
import argparse
import importlib.util
import asyncio
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any, Iterable, Mapping, Sequence

ROOT = Path(os.environ.get(
    "SDAR_REPO_ROOT", Path(__file__).resolve().parents[2]
))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

def _load_shared(name: str, path: Path):
    unique = f"_sdar_native_{name}"
    if unique in sys.modules:
        return sys.modules[unique]
    spec = importlib.util.spec_from_file_location(unique, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {name} from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[unique] = module
    spec.loader.exec_module(module)
    return module


_fifo = _load_shared(
    "fifo_contract",
    Path(os.environ.get(
        "SDAR_FIFO_CONTRACT_PATH",
        ROOT / "experiments/gemma-serving/fifo_contract.py",
    )),
)
_driver = _load_shared(
    "fifo",
    Path(os.environ.get(
        "SDAR_NATIVE_FIFO_PATH",
        ROOT / "experiments/gemma-serving/native_fifo.py",
    )),
)
_contract = _load_shared(
    "native_contract",
    Path(__file__).resolve().with_name("native_contract.py"),
)
NativeRequest = _driver.NativeRequest
run_fifo = _driver.run_fifo
run_warmed_fifo = _driver.run_warmed_fifo

MASK_ID = 151669
BLOCK_SIZE = 32
THRESHOLD = 0.9
ALGORITHM = "LowConfidence"
WARMUP_REQUESTS = 256
MEASUREMENT_REQUESTS = 2048
GENERATION_CAP = 512
BACKEND_SCHEMA = "sdar-sglang-native-backend-v1"

_SCHEDULER_PROCESS = "sglang.srt.managers.scheduler.run_scheduler_process"
_MODEL_RUNNER = "sglang.srt.model_executor.model_runner.ModelRunner"
_LOW_CONFIDENCE = "sglang.srt.dllm.algorithm.low_confidence.LowConfidence"
_SCHEDULE_BATCH = "sglang.srt.managers.schedule_batch.ScheduleBatch"


def load_frozen_tasks(corpus_path: str | Path):
    return _fifo.load_extension90_snapshot(corpus_path)


def algorithm_config_payload(*, block_size=BLOCK_SIZE, threshold=THRESHOLD):
    if type(block_size) is not int or block_size != BLOCK_SIZE:
        raise ValueError(f"qualified SDAR serving pins block_size={BLOCK_SIZE}")
    if type(threshold) not in (int, float) or not 0.0 < float(threshold) < 1.0:
        raise ValueError("threshold must be in (0,1)")
    return {"block_size": int(block_size), "threshold": float(threshold)}


def write_algorithm_config(path: str | Path, **kwargs: Any) -> dict[str, Any]:
    payload = algorithm_config_payload(**kwargs)
    Path(path).write_text(json.dumps(payload, sort_keys=True) + "\n")
    return payload


def build_server_args(
    *,
    checkpoint: str | Path,
    algorithm_config_path: str | Path,
    max_active: int,
    **overrides: Any,
):
    """Build the real SGLang ServerArgs without constructing an Engine."""
    from sglang.srt.server_args import ServerArgs

    if type(max_active) is not int or max_active <= 0:
        raise ValueError("max_active must be a positive integer")
    kwargs = {
        "model_path": str(checkpoint),
        "trust_remote_code": True,  # Offline SDAR checkpoint supplies its own SDARConfig.
        "dllm_algorithm": ALGORITHM,
        "dllm_algorithm_config": str(algorithm_config_path),
        "max_running_requests": max_active,
        "disable_overlap_schedule": True,
        "disable_radix_cache": True,
        # DLLM scheduling uses its own staged prefill/decode path.
        "enable_mixed_chunk": False,
    }
    kwargs.update(overrides)
    args = ServerArgs(**kwargs)
    if args.model_path != str(checkpoint):
        raise RuntimeError("server args model path changed")
    if args.dllm_algorithm != ALGORITHM:
        raise RuntimeError("server args algorithm changed")
    if args.max_running_requests != max_active:
        raise RuntimeError("server args max-running-requests changed")
    return args


# ---------------------------------------------------------------------------
# Scheduler-process observers.  These functions are picked up by module name in
# the spawned scheduler and wrap methods; native methods are always called.
# ---------------------------------------------------------------------------
_OBSERVER_STATE: dict[str, Any] = {
    "ledger_path": None,
    "call_seq": 0,
    "scheduler_seq": 0,
    "rid_by_pool_index": {},
    "patched": False,
}


def _ledger_write(record: Mapping[str, Any]) -> None:
    path = _OBSERVER_STATE.get("ledger_path")
    if not path:
        raise RuntimeError("SDAR scheduler observer has no ledger")
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n")


def _row_rids(forward_batch: Any) -> tuple[list[str], list[int]]:
    """Map each flattened block row to its native request ID where known."""
    pool_indices = getattr(forward_batch, "req_pool_indices", None)
    if pool_indices is None:
        raise RuntimeError("missing native request pool indices")
    values = pool_indices.detach().cpu().tolist()
    mapping = _OBSERVER_STATE["rid_by_pool_index"]
    rids = [mapping.get(int(index)) for index in values]
    unknown = [index for index, rid in zip(values, rids) if rid is None]
    lengths = getattr(forward_batch, "extend_seq_lens_cpu", None)
    if lengths is None:
        # 0.5.9 LowConfidence.run explicitly reshapes the packed B32 blocks.
        if forward_batch.input_ids.numel() != len(rids) * BLOCK_SIZE:
            raise RuntimeError("cannot attribute non-B32 forward without segment lengths")
        lengths = [BLOCK_SIZE] * len(rids)
    if len(lengths) != len(rids) or sum(lengths) != forward_batch.input_ids.numel():
        raise RuntimeError("SGLang segment lengths disagree with physical Q rows")
    return [rid for rid, length in zip(rids, lengths) for _ in range(length)], unknown


def _rows_by_seq(rids: Sequence[str | None]) -> dict[str, int]:
    rows: dict[str, int] = {}
    unknown = 0
    for rid in rids:
        if rid is None:
            unknown += 1
        else:
            rows[rid] = rows.get(rid, 0) + 1
    if unknown:
        rows["__unknown__"] = rows.get("__unknown__", 0) + unknown
    return rows


def _install_observers() -> None:
    if _OBSERVER_STATE["patched"]:
        return
    import sglang.srt.managers.schedule_batch as schedule_batch
    import sglang.srt.model_executor.model_runner as model_runner_module
    from sglang.srt.dllm.algorithm.low_confidence import LowConfidence

    original_model_forward = model_runner_module.ModelRunner.forward
    original_low_run = LowConfidence.run
    original_prepare = schedule_batch.ScheduleBatch.prepare_for_extend
    stage_path = os.environ.get("SDAR_NATIVE_STAGE_LEDGER")
    if stage_path:
        from torch.cuda import Event
        model_calls = []

    def observed_prepare_for_extend(self, *args, **kwargs):
        result = original_prepare(self, *args, **kwargs)
        req_pool_indices = getattr(self, "req_pool_indices", None)
        reqs = getattr(self, "reqs", None)
        if req_pool_indices is not None and reqs is not None:
            indices = req_pool_indices.detach().cpu().tolist()
            if len(indices) == len(reqs):
                for index, req in zip(indices, reqs):
                    _OBSERVER_STATE["rid_by_pool_index"][int(index)] = req.rid
        return result

    def observed_model_forward(self, forward_batch, *args, **kwargs):
        context = _OBSERVER_STATE.get("decode_context")
        if context is None:
            # Engine model initialization and graph capture are outside the
            # registered DLLM iteration; they must never become measured Q.
            return original_model_forward(self, forward_batch, *args, **kwargs)
        active_rows, logical_rids = context
        _OBSERVER_STATE["call_seq"] += 1
        scheduler_seq = _OBSERVER_STATE["scheduler_seq"]
        counts = _rows_by_seq([rid for rid in logical_rids if rid in active_rows])
        record = {
            "record": "physical_forward" if counts else "prompt_forward",
            "call_seq": _OBSERVER_STATE["call_seq"],
            "scheduler_seq": scheduler_seq,
            "total_physical_q": len(logical_rids),
            "physical_q": sum(counts.values()),
            "active_requests": len(counts),
            "rows_by_seq": counts,
            "prompt_rows": len(logical_rids)-sum(counts.values()),
            "unknown_pool_indices": 0,
            "forward_mode": str(forward_batch.forward_mode),
        }
        _ledger_write(record)
        if not stage_path:
            return original_model_forward(self, forward_batch, *args, **kwargs)
        begin, end = Event(enable_timing=True), Event(enable_timing=True)
        begin.record()
        start = time.perf_counter_ns()
        result = original_model_forward(self, forward_batch, *args, **kwargs)
        host_ns = time.perf_counter_ns() - start
        end.record()
        model_calls.append((record["physical_q"], record["prompt_rows"], host_ns, begin, end,
                            bool(getattr(result, "can_run_graph", False))))
        return result

    def observed_low_confidence_run(self, model_runner, forward_batch):
        _OBSERVER_STATE["scheduler_seq"] += 1
        scheduler_seq = _OBSERVER_STATE["scheduler_seq"]
        before = forward_batch.input_ids.detach().cpu().tolist()
        rids, unknown = _row_rids(forward_batch)
        if unknown or len(rids) != len(before):
            raise RuntimeError("cannot map native DLLM rows to admitted requests")
        decoding = {rid for rid, token in zip(rids, before, strict=True) if token == self.mask_id}
        _OBSERVER_STATE["decode_context"] = (decoding, rids)
        if stage_path:
            call_start = time.perf_counter_ns()
        try:
            result = original_low_run(self, model_runner, forward_batch)
        finally:
            _OBSERVER_STATE["decode_context"] = None
        if stage_path:
            low_confidence_ns = time.perf_counter_ns() - call_start
        after = forward_batch.input_ids.detach().cpu().tolist()
        if stage_path:
            phase = "measurement" if any(r and r.startswith("sdar-gsm-m-") for r in rids) else "warmup"
            # The existing same-stream D2H read above drains the event records.
            record = dict(
                phase=phase, scheduler_seq=scheduler_seq, low_confidence_ns=low_confidence_ns,
                model=[dict(decoder_q=d, prompt_rows=p, host_ns=t, stream_span_ms=b.elapsed_time(e),
                            graph=graph) for d, p, t, b, e, graph in model_calls],
            )
            with open(stage_path, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, separators=(",", ":")) + "\n")
            model_calls.clear()
        per_rid = dict.fromkeys(decoding, 0)
        total_m2t = 0
        for row, (old, new) in enumerate(zip(before, after)):
            if int(old) == self.mask_id and int(new) != self.mask_id:
                total_m2t += 1
                rid = rids[row] if row < len(rids) else None
                key = rid or "__unknown__"
                per_rid[key] = per_rid.get(key, 0) + 1
        _ledger_write({
            "record": "dllm_scheduler_call",
            "scheduler_seq": scheduler_seq,
            "mask_to_token": total_m2t,
            "m2t_by_seq": per_rid,
            "rows": len(after),
            "unknown_pool_indices": len(unknown),
        })
        return result

    schedule_batch.ScheduleBatch.prepare_for_extend = observed_prepare_for_extend
    model_runner_module.ModelRunner.forward = observed_model_forward
    LowConfidence.run = observed_low_confidence_run
    _OBSERVER_STATE["patched"] = True


def observed_scheduler_process(*args, **kwargs):
    """Rebuild observers in the spawned scheduler before native execution.

    SGLang replicates the scheduler on every tensor parallel rank. Only rank 0 keeps the
    physical ledger and the CUDA events, so a two-rank engine is not counted twice and the
    other rank carries no device-to-host observation copies.
    """
    rank = args[3] if len(args) > 3 else int(kwargs.get("tp_rank", 0))
    _OBSERVER_STATE["tp_rank"] = int(rank)
    if int(rank) != 0:
        from sglang.srt.managers.scheduler import run_scheduler_process

        return run_scheduler_process(*args, **kwargs)
    _OBSERVER_STATE["ledger_path"] = os.environ["SDAR_NATIVE_LEDGER"]
    _install_observers()
    from sglang.srt.managers.scheduler import run_scheduler_process

    return run_scheduler_process(*args, **kwargs)


def observed_engine_class():
    from sglang.srt.entrypoints.engine import Engine

    class _ObservedEngine(Engine):
        run_scheduler_process_func = staticmethod(observed_scheduler_process)

    return _ObservedEngine


@dataclass
class _Lane:
    request: NativeRequest
    future: futures.Future
    chunks: list[dict[str, Any]] = None
    output_ids: list[int] = None

    def __post_init__(self):
        self.chunks = []
        self.output_ids = []


class SGLangNativeBackend:
    """Run frozen requests through the real SGLang Engine.

    ``observer`` can override the JSONL ledger reader in tests.  Production
    backend tails records emitted by the scheduler-process observers.
    """

    def __init__(
        self,
        engine: Any,
        *,
        max_active: int,
        special_ids: Iterable[int],
        ledger_path: str | Path,
        physical_observer: Any = None,
        poll_seconds: float = 0.02,
    ):
        self.engine = engine
        self.max_active = int(max_active)
        self.special_ids = set(int(value) for value in special_ids)
        self.ledger_path = Path(ledger_path)
        self.physical_observer = physical_observer
        self.poll_seconds = float(poll_seconds)
        self.identity = {
            "backend": "sglang_native_sdar",
            "algorithm": ALGORITHM,
            "block_size": BLOCK_SIZE,
            "threshold": THRESHOLD,
            "mask_id": MASK_ID,
            "ledger_path": str(self.ledger_path),
            "physical_ledger": "scheduler_process_model_runner_forward",
        }
        self._lanes: dict[str, _Lane] = {}
        self._ledger_offset = 0
        self._pending_m2t: dict[str, int] = {}
        self._physical_q_by_seq: dict[str, int] = {}
        self._physical_forwards_by_seq: dict[str, int] = {}
        self._loop = None
        self._loop_thread = None
        self._loop_ready = threading.Event()

    def _run_loop(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._loop = loop
        self._loop_ready.set()
        try:
            loop.run_forever()
        finally:
            loop.close()

    def _ensure_loop(self):
        if self._loop_thread is None:
            thread = threading.Thread(
                target=self._run_loop, name="sdar-sglang-backend-loop", daemon=True,
            )
            thread.start()
            self._loop_ready.wait()
        return self._loop

    @staticmethod
    def _finish_reason(result: Mapping[str, Any]) -> str:
        meta = result.get("meta_info") or {}
        reason = meta.get("finish_reason")
        if isinstance(reason, Mapping):
            kind = reason.get("type") or reason.get("name")
        else:
            kind = reason
        text = str(kind or "").lower()
        if "length" in text:
            return "cap"
        return "eos"

    @staticmethod
    def _output_ids(result: Mapping[str, Any]) -> tuple[int, ...]:
        ids = result.get("output_ids")
        if ids is None:
            meta = result.get("meta_info") or {}
            ids = meta.get("output_ids", [])
        if hasattr(ids, "tolist"):
            ids = ids.tolist()
        return tuple(int(value) for value in ids)

    def open(self, request: NativeRequest) -> _Lane:
        loop = self._ensure_loop()
        lane_future = futures.Future()

        async def consume():
            try:
                iterator = self.engine.async_generate(
                    input_ids=list(request.input_ids),
                    sampling_params={
                        "max_new_tokens": request.max_new_tokens,
                        # Native LowConfidence ignores sampler fields; do not
                        # pretend to inject checkpoint sampling here.
                        "temperature": 0.0,
                        "top_p": 1.0,
                        "top_k": -1,
                    },
                    rid=request.rid,
                    stream=False,
                )
                result = await iterator
                output_ids = self._output_ids(result)
                lane_future.set_result((result, tuple(output_ids)))
            except BaseException as exc:
                lane_future.set_exception(exc)

        task = asyncio.run_coroutine_threadsafe(consume(), loop)
        lane = _Lane(request=request, future=lane_future)
        lane.task = task
        self._lanes[request.rid] = lane
        return request.rid

    def _ledger_records(self) -> tuple[list[dict[str, Any]], int]:
        if self.physical_observer is not None:
            return self.physical_observer(self._ledger_offset)
        records = []
        offset = self._ledger_offset
        if not self.ledger_path.exists():
            return records, offset
        with self.ledger_path.open("r", encoding="utf-8") as handle:
            handle.seek(offset)
            for line in handle:
                if not line.endswith("\n"):
                    break
                records.append(json.loads(line))
                offset += len(line.encode("utf-8"))
        return records, offset

    def advance(self, active: tuple[Any, ...]) -> Any:
        active_handles = tuple(self._lanes[handle] for handle in active)
        # The engine schedules continuously. Wake on a real completion so the
        # outer FIFO can refill; never manufacture a forward for an IPC reply.
        done, _ = futures.wait([lane.future for lane in active_handles],
                               return_when=futures.FIRST_COMPLETED)
        for fut in done:
            fut.result()
        records, self._ledger_offset = self._ledger_records()
        physical = [row for row in records if row.get("record") == "physical_forward"]
        scheduler = [row for row in records if row.get("record") == "dllm_scheduler_call"]
        unknown_rows = sum(
            int(row.get("unknown_pool_indices", 0)) for row in physical + scheduler
        )
        if unknown_rows:
            raise RuntimeError(
                f"physical ledger contains {unknown_rows} unattributed native rows"
            )
        active_counts = tuple(int(row["active_requests"]) for row in physical)
        if max(active_counts, default=0) > getattr(self, "engine_limit", self.max_active):
            raise RuntimeError("physical decoder width exceeded the engine limit")
        decoder_q = sum(int(row["physical_q"]) for row in physical)
        for row in physical:
            if sum(row["rows_by_seq"].values()) != row["physical_q"]:
                raise RuntimeError("native physical Q attribution mismatch")
            for rid, count in row.get("rows_by_seq", {}).items():
                self._physical_q_by_seq[rid] = (
                    self._physical_q_by_seq.get(rid, 0) + int(count)
                )
                self._physical_forwards_by_seq[rid] = (
                    self._physical_forwards_by_seq.get(rid, 0) + 1
                )
        m2t_by_seq: dict[str, int] = {}
        for row in scheduler:
            for rid, count in row.get("m2t_by_seq", {}).items():
                m2t_by_seq[rid] = m2t_by_seq.get(rid, 0) + int(count)
        for rid, count in m2t_by_seq.items():
            self._pending_m2t[rid] = self._pending_m2t.get(rid, 0) + count

        completed_results = []
        consumed_rids = set()
        for lane in active_handles:
            if lane.future not in done:
                continue
            exc = lane.future.exception()
            if exc is not None:
                raise exc
            result, output_ids = lane.future.result()
            finish = self._finish_reason(result)
            if finish == "cap" and len(output_ids) != lane.request.max_new_tokens:
                raise RuntimeError(
                    f"{lane.request.rid}: SGLang cap completion has "
                    f"{len(output_ids)} IDs"
                )
            delivered = tuple(
                value for value in output_ids if value not in self.special_ids
            )
            m2t = self._pending_m2t.get(lane.request.rid)
            if m2t is None:
                raise RuntimeError(
                    f"{lane.request.rid}: no scheduler M2T ledger row"
                )
            forward_rows = self._physical_forwards_by_seq.get(lane.request.rid, 0)
            if forward_rows <= 0:
                raise RuntimeError(
                    f"{lane.request.rid}: no physical row ledger participation"
                )
            completed_results.append(_driver.NativeResult(
                rid=lane.request.rid,
                output_ids=tuple(output_ids),
                committed_tokens=len(delivered),
                stop=finish,
                decoder_forwards=forward_rows,
                decoder_q=self._physical_q_by_seq.get(lane.request.rid, 0),
                generation_encoder_forwards=0,
                generation_encoder_q=0,
                prefill_q=len(lane.request.input_ids),
                decoder_m2t=m2t,
            ))
            consumed_rids.add(lane.request.rid)
        for rid in consumed_rids:
            self._pending_m2t.pop(rid, None)
        wave_decoder_m2t = sum(m2t_by_seq.values())
        return _driver.NativeWave(
            completed=tuple(completed_results),
            decoder_q=decoder_q,
            decoder_active_counts=active_counts,
            decoder_m2t=wave_decoder_m2t,
        )

    allow_completion_only = True

    def release(self, handle: Any) -> None:
        lane = self._lanes.pop(handle, None)
        if lane is not None and not lane.future.done():
            lane.future.cancel()

    def synchronize(self) -> None:
        pending = [lane.future for lane in self._lanes.values()]
        if pending:
            futures.wait(pending, timeout=600)
            for lane in self._lanes.values():
                if lane.future.done() and lane.future.exception() is not None:
                    raise lane.future.exception()

    def close(self) -> None:
        try:
            self.synchronize()
        finally:
            for lane in self._lanes.values():
                lane.future.cancel()
            self._lanes.clear()
            if self._loop is not None:
                self._loop.call_soon_threadsafe(self._loop.stop)
            if self._loop_thread is not None:
                self._loop_thread.join(timeout=2)
            self._loop_thread = None
            self._loop = None
            shutdown = getattr(self.engine, "shutdown", None)
            if callable(shutdown):
                shutdown()


def ledger_summary(path: str | Path) -> dict[str, Any]:
    records = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            records.append(json.loads(line))
    physical = [row for row in records if row.get("record") == "physical_forward"]
    scheduler = [row for row in records if row.get("record") == "dllm_scheduler_call"]
    rows_by_seq: dict[str, int] = {}
    for row in physical:
        for rid, count in row.get("rows_by_seq", {}).items():
            rows_by_seq[rid] = rows_by_seq.get(rid, 0) + int(count)
    m2t_by_seq: dict[str, int] = {}
    for row in scheduler:
        for rid, count in row.get("m2t_by_seq", {}).items():
            m2t_by_seq[rid] = m2t_by_seq.get(rid, 0) + int(count)
    return {
        "schema": "sdar-sglang-physical-ledger-summary-v1",
        "physical_forwards": len(physical),
        "physical_q": sum(int(row["physical_q"]) for row in physical),
        "scheduler_calls": len(scheduler),
        "mask_to_token": sum(int(row["mask_to_token"]) for row in scheduler),
        "rows_by_seq": rows_by_seq,
        "m2t_by_seq": m2t_by_seq,
    }


def prepare_run(
    *,
    checkpoint: str | Path,
    output: str | Path,
    max_active: int,
) -> dict[str, Any]:
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    config_path = output / "dllm-algorithm.yaml"
    payload = write_algorithm_config(config_path)
    ledger_path = output / "physical-ledger.jsonl"
    ledger_path.touch()
    return {
        "algorithm_config_path": str(config_path),
        "algorithm_config": payload,
        "ledger_path": str(ledger_path),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--sglang-root", type=Path,
                        default=_contract.DEFAULT_SGLANG_ROOT)
    parser.add_argument("--output", "--out", dest="out", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--client-backlog", type=int, default=0)
    parser.add_argument("--disable-cuda-graph", action="store_true")
    parser.add_argument("--mem-fraction-static", type=float)
    parser.add_argument("--warmup-count", type=int, default=WARMUP_REQUESTS)
    parser.add_argument("--measure-count", type=int, default=MEASUREMENT_REQUESTS)
    parser.add_argument("--source-contract", type=Path)
    parser.add_argument("--mode", choices=("fifo", "smoke", "prepare"), default="prepare")
    parser.add_argument("--allow-gpu", action="store_true")
    parser.add_argument("--gpu", type=int, choices=(0, 4))
    parser.add_argument(
        "--server-override", action="append", default=[],
        help="key=value forwarded to native ServerArgs; explicit overrides only",
    )
    args = parser.parse_args(argv)
    if args.mem_fraction_static is not None and not 0 < args.mem_fraction_static <= 1:
        parser.error("mem-fraction-static must be in (0,1]")
    if not 0 <= args.client_backlog <= args.batch_size:
        parser.error("client backlog must be between zero and the engine batch size")
    client_limit = args.batch_size + args.client_backlog
    if args.mode != "prepare":
        from .gpu_handoff import verify_device
        if not args.allow_gpu or args.gpu is None:
            parser.error("native execution requires a guarded GPU")
        device_uuid = verify_device(args.gpu)

    from transformers import AutoTokenizer

    source = json.loads(args.source_contract.read_text()) if args.source_contract else (
        _contract.build_source_contract(
            sglang_root=args.sglang_root, checkpoint_root=args.checkpoint,
        )
    )
    prepared = prepare_run(
        checkpoint=args.checkpoint, output=args.out, max_active=args.batch_size,
    )
    tasks, corpus_sha = load_frozen_tasks(args.corpus)
    tokenizer = AutoTokenizer.from_pretrained(
        args.checkpoint, local_files_only=True, trust_remote_code=True,
    )
    planner = _load_shared(
        "sdar_fifo", Path(__file__).resolve().with_name("native_fifo.py"),
    )
    plan, built = planner.build_sdar_fifo_plan(
        tasks, tokenizer, source_contract=source,
        warmup_count=args.warmup_count,
        measurement_count=args.measure_count,
    )
    receipt = {
        "schema": BACKEND_SCHEMA,
        "mode": args.mode,
        "plan": plan.to_dict(),
        "source_contract_sha256": source["contract_sha256"],
        "corpus_manifest_sha256": corpus_sha,
        "prepared": prepared,
        "gpu_started": False,
        "engine_limit": args.batch_size,
        "client_limit": client_limit,
        "disable_cuda_graph_requested": args.disable_cuda_graph,
        "mem_fraction_static_requested": args.mem_fraction_static,
        "flashinfer_workspace_bytes_env": os.environ.get("SGLANG_FLASHINFER_WORKSPACE_SIZE"),
    }
    (args.out / "run-receipt.json").write_text(
        json.dumps(receipt, sort_keys=True, indent=2) + "\n"
    )
    if args.mode == "prepare":
        print(json.dumps(receipt, sort_keys=True))
        return 0
    if args.warmup_count != WARMUP_REQUESTS or args.measure_count != MEASUREMENT_REQUESTS:
        raise ValueError("formal SDAR FIFO pins 256 warmup / 2048 measured requests")
    overrides = {}
    for item in args.server_override:
        key, value = item.split("=", 1)
        overrides[key] = value
    if args.disable_cuda_graph:
        overrides["disable_cuda_graph"] = True
    if args.mem_fraction_static is not None:
        overrides["mem_fraction_static"] = args.mem_fraction_static
    server_args = build_server_args(
        checkpoint=args.checkpoint,
        algorithm_config_path=prepared["algorithm_config_path"],
        max_active=args.batch_size,
        **overrides,
    )
    os.environ["SDAR_NATIVE_LEDGER"] = str(Path(prepared["ledger_path"]).resolve())
    receipt["gpu_uuid"] = device_uuid
    engine = observed_engine_class()(server_args=server_args)
    receipt["gpu_started"] = True
    special_ids = set(tokenizer.all_special_ids) | {MASK_ID}
    receipt["output_special_ids"] = sorted(special_ids)
    backend = SGLangNativeBackend(
        engine,
        max_active=client_limit,
        special_ids=special_ids,
        ledger_path=prepared["ledger_path"],
    )
    try:
        backend.engine_limit = args.batch_size
        if args.mode == "smoke":
            report = {"smoke": planner.run_fifo(built["measurement_requests"][:2], backend,
                                               max_active=min(2, args.batch_size))}
        else:
            report = planner.run_phases(built["warmup_requests"], built["measurement_requests"],
                                        backend, max_active=client_limit)
        report["source_contract_sha256"] = source["contract_sha256"]
        report["measurement_input_sha256"] = plan.measurement_input_sha256
        report["warmup_input_sha256"] = plan.warmup_input_sha256
        report["physical_ledger"] = ledger_summary(prepared["ledger_path"])
        phases = ("smoke",) if args.mode == "smoke" else ("warmup", "measurement")
        for key, source in (("physical_forwards", "decoder_forwards"), ("physical_q", "decoder_query_rows"),
                            ("mask_to_token", "decoder_m2t")):
            if sum(report[p][source] for p in phases) != report["physical_ledger"][key]:
                raise RuntimeError(f"native phase and scheduler {key} disagree")
        receipt.update(status="complete", formal=args.mode == "fifo")
        report["run"] = receipt
        (args.out / "result.json").write_text(
            json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n"
        )
        print(json.dumps({key: report[phases[-1]][key] for key in (
            "completed_requests", "wall_seconds", "committed_tokens_per_second",
            "decoder_forwards", "decoder_query_rows", "decoder_m2t",
        )}, sort_keys=True))
        return 0
    except Exception as exc:
        receipt.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        (args.out / "run-receipt.json").write_text(json.dumps(receipt, sort_keys=True) + "\n")
        backend.close()


if __name__ == "__main__":
    raise SystemExit(main())
