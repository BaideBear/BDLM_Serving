"""SDAR native Optimus IBS FIFO baseline: real entry and CPU verification.

Scope
    * upstream is ``$D/optimus-native-source-7343a37-1204``, the clean checkout
      that carries the real ``pytorch/models/sdar.py`` support;
    * batch sizes 16/32/64/128/256;
    * **B32 is not amplified**: the native selector's integer output is used
      as-is (``SDAR_Q_RATIO = 1``).  The x8 mapping belongs to Gemma/LLaDA and
      must not appear here;
    * row selection, the controller and the unmasker are the native ones -- no
      Gemma adapter is installed and no Mixed-Q path is used to pick tokens.

Reuse
    The generic FIFO machinery in ``experiments/gemma-serving/optimus_lmdeploy_fifo``
    is model-agnostic (phase windows, delivery rows, model-forward F/Q, the
    aligned-mask M2T tap, admission reconciliation), so this module imports it
    instead of duplicating it.

Not claimed
    Nothing here is GPU-verified.  Everything is CPU preflight plus unit tests;
    any measurement claim needs the real engine on the cluster.
"""
from __future__ import annotations

import asyncio
from dataclasses import asdict
from enum import Enum
from hashlib import sha256
import json
import sys
from pathlib import Path
from typing import Any, Sequence
from unittest.mock import patch


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
for _path in (str(REPO), str(REPO / "experiments" / "gemma-serving")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import importlib  # noqa: E402

# the shared directory name contains a hyphen, so it cannot be a dotted import
fifo = importlib.import_module("experiments.gemma-serving.optimus_lmdeploy_fifo")
counters = importlib.import_module("experiments.sdar-serving.optimus_counters")


# SDAR native IBS: B32 is the native block, so no scaling factor applies.
SDAR_BATCH_SIZES = (16, 32, 64, 128, 256)
SDAR_BLOCK = 32
SDAR_Q_RATIO = 1
SDAR_BATCHES = SDAR_BATCH_SIZES
SDAR_UNMASKING_STRATEGY = fifo.DLLM_UNMASKING_STRATEGY
UPSTREAM_SOURCE = "/data1/project_data/gx-erqw-20261123/runtime/mixedq-srt-1201/optimus-native-source-7343a37-1204"

SCHEMA = "optimus-sdar-fifo-v1"
UPSTREAM_COMMIT = "7343a37b2a69337caa452f17b59727dc6665f039"


class SdarFifoError(RuntimeError):
    """The SDAR baseline cannot be built as configured."""


def upstream_identity(upstream, *, load=importlib.import_module):
    root = Path(upstream).resolve(strict=True)
    if (root / "upstream.commit").read_text().strip() != UPSTREAM_COMMIT:
        raise SdarFifoError("unexpected Optimus revision")
    controls = json.loads((REPO / "third_party/controls.json").read_bytes())["Optimus"]["files"]
    files = {}
    for module in (
        "lmdeploy.pytorch.strategies.dllm.sequence", "lmdeploy.pytorch.strategies.dllm.unmasking",
        "lmdeploy.pytorch.engine.inputs_maker", "lmdeploy.pytorch.models.sdar",
        "scheduler.scheduler", "scheduler.estimators",
    ):
        rel = Path(*module.split(".")).with_suffix(".py")
        expected = root / ("engine" if module.startswith("lmdeploy.") else "") / rel
        actual = Path(load(module).__file__).resolve(strict=True)
        if actual != expected:
            raise SdarFifoError(f"{module} imported from unexpected path: {actual}")
        digest = sha256(actual.read_bytes()).hexdigest()
        if module.startswith("lmdeploy.pytorch.strategies.") and digest != controls[actual.name]:
            raise SdarFifoError(f"native selection/unmasking source mismatch: {module}")
        files[str(actual.relative_to(root))] = digest
    for name in ("fwd_default", "unmask_default"):
        rel = Path("scheduler/estimator_configs") / (name + ".json")
        if rel.resolve() != root / rel:
            raise SdarFifoError(f"run from the upstream root to resolve the native estimator: {rel}")
        files[str(rel)] = sha256(rel.read_bytes()).hexdigest()
    return dict(upstream_commit=UPSTREAM_COMMIT, files=files)


def check_live_scheduler(maker):
    cls = importlib.import_module("scheduler.scheduler").ChunkedDecodeScheduler
    actual = getattr(maker, "chunked_decode_scheduler", None)
    if type(actual) is not cls or actual._use_fix_scheduling:
        raise SdarFifoError("live maker has no upstream elastic chunk scheduler")
    return dict(scheduler_class=f"{cls.__module__}.{cls.__qualname__}",
                min_chunk=actual._min_chunk_size, max_chunk=actual._max_chunk_size)


def budget_units(batch_size: int, native_chunk: int) -> int:
    """B32 must never be amplified: the native integer is used unchanged."""
    if batch_size not in SDAR_BATCH_SIZES:
        raise SdarFifoError(
            f"batch size {batch_size} not in the frozen SDAR set {SDAR_BATCH_SIZES}"
        )
    if SDAR_Q_RATIO != 1:
        raise SdarFifoError("SDAR must not scale the native budget")
    return int(native_chunk)


def dllm_overrides(chunk_size: int = SDAR_BLOCK) -> dict[str, Any]:
    """Native DLLM flags for the SDAR engine (no Gemma policy involved)."""
    return {
        "dllm_block_length": SDAR_BLOCK,
        "dllm_enable_delayed_cache": True,
        "dllm_chunked_decode_enabled": True,
        "dllm_chunk_size": int(chunk_size),
        "dllm_chunked_decode_use_scheduler": True,
        "dllm_unmasking_strategy": SDAR_UNMASKING_STRATEGY,
        "dllm_confidence_threshold": 0.9,
        "dllm_denoising_steps": SDAR_BLOCK,
    }


def engine_config_kwargs(batch_size: int, chunk_size: int = SDAR_BLOCK) -> dict[str, Any]:
    """Full PytorchEngineConfig kwargs for one SDAR arm.

    Deliberately *not* ``optimus_gemma_config.engine_config``: SDAR must not go
    through the Gemma policy or its adapter installation.
    """
    if batch_size not in SDAR_BATCH_SIZES:
        raise SdarFifoError(
            f"batch size {batch_size} not in the frozen SDAR set {SDAR_BATCH_SIZES}"
        )
    return {
        "max_batch_size": int(batch_size),
        "session_len": 1024,
        "block_size": 16,
        **dllm_overrides(chunk_size),
    }


def build_engine(model_path: str, *, batch_size: int, engine_factory: Any = None):
    """Construct the native engine for SDAR without any Gemma adapter."""
    factory = engine_factory
    if factory is None:
        from lmdeploy.messages import PytorchEngineConfig
        from lmdeploy.pytorch.engine.engine import Engine

        factory = Engine
        config = PytorchEngineConfig(**engine_config_kwargs(batch_size))
    else:
        config = engine_config_kwargs(batch_size)
    return factory.from_pretrained(model_path, engine_config=config), config


def plan_from_frozen_inputs(inputs: Any, phase: str = "measurement") -> list["fifo.PlannedRequest"]:
    """Frozen SDAR ids -> the FIFO plan, ids passed through unchanged.

    Accepts the typed ``qualify_inputs.FrozenSdarInputs`` or any object exposing
    the same attributes; rejects anything without typed, non-empty ids.
    """
    rows = getattr(inputs, "ordered_ids", None)
    cap = getattr(inputs, "output_cap", None)
    seed = getattr(inputs, "seed", None)
    if not isinstance(rows, (list, tuple)) or not rows:
        raise SdarFifoError("frozen SDAR inputs must expose a non-empty ordered_ids")
    if type(cap) is not int or cap <= 0:
        raise SdarFifoError("frozen SDAR inputs must carry an integer output_cap")
    if type(seed) is not int:
        raise SdarFifoError("frozen SDAR inputs must carry an integer seed")
    for index, ids in enumerate(rows):
        if not isinstance(ids, (list, tuple)) or not ids:
            raise SdarFifoError(f"frozen input {index} has no token ids")
        if any(type(t) is not int for t in ids):
            raise SdarFifoError(f"frozen input {index} must be raw integer ids")
    builder = importlib.import_module("experiments.sdar-serving.qualify_inputs")
    if cap != builder.SDAR_OUTPUT_CAP or seed != builder.SDAR_SEED or len(rows) != 90:
        raise SdarFifoError("SDAR requires the frozen 90 prompts, seed and cap")
    return list(builder.phase_requests(rows, phase, fifo.PlannedRequest))


def attach_native_scheduler(engine: Any, *, budget_units: Any = None,
                            calibration: Any = None):
    """Leave the native chunk scheduler in place, or mount a calibrated one.

    SDAR B32 is unamplified, so the default is "do not mount anything": the
    engine's own ``build_inputs_maker`` scheduler is used verbatim.  A wrapper is
    only mounted when the caller supplies the module, and the mount refuses any
    object that would change the native integer.
    """
    if budget_units is None:
        return None
    mount = fifo.ChunkedBudgetMount(budget_units, calibration)
    mount.install()
    return mount


def physical_ledger(snapshot: dict[str, Any]) -> dict[str, Any]:
    """Physical accounting straight from the FIFO snapshot (no re-derivation)."""
    waves = snapshot.get("waves") or []
    rows = snapshot.get("requests") or []
    if not waves or not rows or snapshot.get("m2t_complete") is False:
        raise SdarFifoError("no complete physical decoder ledger")
    if snapshot.get("runner_errors") or snapshot.get("reconciliation", {}).get("ok") is False:
        detail = {
            "phase": snapshot.get("phase"),
            "runner_errors": snapshot.get("runner_errors", [])[:8],
            "reconciliation": snapshot.get("reconciliation", {}).get("problems", [])[:8],
        }
        raise SdarFifoError(f"FIFO delivery or request reconciliation failed: {detail}")
    for key in ("batch_tap_errors", "forward_tap_errors", "unmask_errors", "admission_errors"):
        if snapshot.get("hooks", {}).get(key):
            raise SdarFifoError(f"incomplete native observations: {key}")
    for i, wave in enumerate(waves):
        if type(wave.get("m2t")) is not int or wave["m2t"] < 0:
            raise SdarFifoError(f"missing or invalid M2T at decoder forward {i}")
        if "groups" in wave and (not wave["groups"] or any(
                type(group.get("m2t")) is not int or group["m2t"] < 0
                for group in wave["groups"]) or sum(
                    group["m2t"] for group in wave["groups"]) != wave["m2t"]):
            raise SdarFifoError(f"incomplete per-request M2T at decoder forward {i}")
    return {
        "schema": "sdar-physical-ledger-v1",
        "decoder_forwards": len(waves),
        "physical_decoder_q": sum(int(w["q"]) for w in waves),
        "m2t_total": sum(w["m2t"] for w in waves),
        "active_participations": sum(int(w["active"]) for w in waves),
        "delivered_tokens": sum(int(r["output_tokens"]) for r in rows),
        "requests": [
            {
                "rid": r["rid"],
                "decoder_forwards": r["decoder_forwards"],
                "decoder_q": r["decoder_q"],
                "m2t": r["m2t"],
                "output_tokens": r["output_tokens"],
                "finish_reason": r["finish_reason"],
            }
            for r in rows
        ],
        "q_ratio": SDAR_Q_RATIO,
    }


def generation_kwargs(request, eos_ids):
    return dict(max_new_tokens=request.max_new_tokens, random_seed=request.seed,
                do_sample=True, temperature=0.6, top_k=20, top_p=0.95,
                stop_token_ids=list(eos_ids))


async def run_phase(engine: Any, plan: Sequence["fifo.PlannedRequest"], *, batch_size: int,
                    phase: str, maker: Any, eos_ids, special_ids) -> dict[str, Any]:
    """One timed FIFO phase on the native engine (no Gemma glue)."""
    from lmdeploy.messages import GenerationConfig
    from lmdeploy.pytorch.engine import model_agent

    scheduler_identity = check_live_scheduler(maker)
    instance = engine.create_instance()
    session_base = 257 if phase == "measurement" else 1
    batches = counters.BatchTap({session_base + i: len(req.input_ids)
                                 for i, req in enumerate(plan)})
    forwards = counters.ForwardTap(batches)
    runner = counters.Runner(
        instance,
        plan,
        batch_size=batch_size,
        inputs_maker=maker,
        model_agent_module=model_agent,
        strategy=getattr(engine, "seq_strategy", None),
        scheduler=getattr(engine, "scheduler", None),
        special_ids=special_ids,
        gen_config_factory=lambda req: GenerationConfig(**generation_kwargs(req, eos_ids)),
        session_id_base=session_base,
        batch_tap=batches,
        forward_tap=forwards,
        unmask_tap=(counters.NativeCountAudit if phase == "smoke" else counters.UnmaskTap)(batches),
    )
    runner.finish_native_session = instance.async_end
    runner.begin_phase(phase)
    snapshot = await runner.run()
    snapshot["window"] = runner.end_phase()
    snapshot["packed_model_audit"] = forwards.audit(snapshot)
    if phase == "smoke":
        snapshot["independent_m2t_audit"] = runner.unmask_tap.summary()
        snapshot["dispatch_clock_ns"] = [forwards.forward_ns[f.index] for f in forwards.records]
    snapshot["chunk_scheduler"] = scheduler_identity
    snapshot["phase"] = phase
    snapshot["receipt"] = runner.phase_receipt(phase)
    return snapshot


async def run_engine_phases(engine, phases, *, maker_module, batch_size, eos_ids, special_ids,
                            phase_fn=run_phase):
    """Capture the upstream factory result without changing its selection policy."""
    original = maker_module.build_inputs_maker
    live = []

    def observe(owner):
        maker = original(owner)
        if owner is engine:
            live.append(maker)
        return maker

    try:
        with patch.object(maker_module, "build_inputs_maker", observe):
            engine.start()
            await asyncio.sleep(0)
            task = engine.req_manager._loop_task
            if task.done():
                task.result()
            if len(live) != 1 or not callable(getattr(live[0], "create_model_inputs", None)):
                raise SdarFifoError("native engine did not construct one live inputs maker")
        results = {}
        for name, requests in phases:
            result = await phase_fn(engine, requests, batch_size=batch_size, phase=name,
                                    maker=live[0], eos_ids=eos_ids, special_ids=special_ids)
            physical_ledger(result)
            results[name] = result
        return results
    finally:
        engine.stop()
        try:
            await engine.wait_tasks()
        except asyncio.CancelledError:
            # Upstream Engine.stop cancels its main loop; preserve the phase's
            # result/exception while still propagating external cancellation.
            if asyncio.current_task().cancelling():
                raise


def dependencies(*, upstream: str = UPSTREAM_SOURCE) -> dict[str, Any]:
    """What still blocks a real SDAR measurement (CPU-checkable)."""
    missing: list[dict[str, str]] = []
    try:
        import lmdeploy  # noqa: F401
    except Exception as exc:  # noqa: BLE001
        missing.append({"name": "lmdeploy", "why": f"{type(exc).__name__}: {exc}"})
    for rel in ("engine/lmdeploy/pytorch/models/sdar.py",
                "engine/lmdeploy/pytorch/configurations/sdar.py"):
        if not Path(upstream, rel).is_file():
            missing.append({"name": rel, "why": f"absent under {upstream}"})
    return {"schema": SCHEMA, "upstream": upstream, "missing": missing,
            "ready": not missing, "batch_sizes": list(SDAR_BATCH_SIZES),
            "q_ratio": SDAR_Q_RATIO}


def smoke_plan(plan: Sequence["fifo.PlannedRequest"], count: int = 2):
    """First N frozen requests, seeds and cap untouched (no synthetic input)."""
    picked = list(plan)[: max(1, int(count))]
    if not picked:
        raise SdarFifoError("no frozen requests to smoke")
    return picked


def main(argv: Sequence[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("preflight", "smoke", "run"), default="preflight")
    parser.add_argument("--upstream", default=UPSTREAM_SOURCE)
    parser.add_argument("--model-path", default=None)
    parser.add_argument("--corpus", type=Path, default=None)
    parser.add_argument("--reference", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--client-backlog", type=int, default=0)
    parser.add_argument("--smoke-requests", type=int, default=2)
    parser.add_argument("--gpu", type=int, default=None)
    parser.add_argument("--allow-gpu", action="store_true")
    args = parser.parse_args(argv)
    if not 0 <= args.client_backlog <= args.batch_size:
        parser.error("client backlog must be between zero and the engine batch size")
    client_limit = args.batch_size + args.client_backlog

    if args.batch_size not in SDAR_BATCH_SIZES:
        print(json.dumps({"schema": SCHEMA, "ok": False,
                          "error": f"batch size must be one of {SDAR_BATCH_SIZES}"}))
        return 2

    report = dependencies(upstream=args.upstream)
    if report["ready"]:
        report["source_identity"] = upstream_identity(args.upstream)
    if args.mode == "preflight":
        print(json.dumps(report, indent=1, sort_keys=True))
        return 0 if report["ready"] else 3

    try:
        fifo.require_run_permission(allow_gpu=args.allow_gpu, mode=args.mode)
        if args.gpu is None:
            raise fifo.FifoGuardError(f"--mode {args.mode} needs --gpu")
        device_uuid = importlib.import_module("experiments.sdar-serving.gpu_handoff").verify_device(args.gpu)
        fifo.validate_gpu(args.gpu, allow_reserved=True)
    except (fifo.FifoGuardError, ValueError, OSError) as exc:
        print(json.dumps({"schema": SCHEMA, "ok": False, "error": str(exc)}))
        return 2

    if not report["ready"]:
        print(json.dumps({"schema": SCHEMA, "status": "blocked", "ok": False,
                          "missing_dependencies": report["missing"]}, indent=1,
                         sort_keys=True))
        return 3
    if args.model_path is None or args.corpus is None or args.reference is None:
        print(json.dumps({"schema": SCHEMA, "status": "blocked", "ok": False,
                          "error": "need --model-path, --corpus and --reference"}))
        return 3

    order_frozen_ids = importlib.import_module(
        "experiments.sdar-serving.qualify_inputs"
    ).order_frozen_ids

    frozen = order_frozen_ids(args.corpus, Path(args.model_path), args.reference)
    plan = plan_from_frozen_inputs(frozen, "measurement")
    if args.mode == "smoke":
        plan = smoke_plan(plan, args.smoke_requests)

    from lmdeploy.pytorch.engine import inputs_maker
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True,
                                        trust_remote_code=True)
    eos = frozen.generation_eos_ids
    special = set(tok.all_special_ids) | set(eos) | {frozen.mask_id}
    phase = "measurement" if args.mode == "run" else "smoke"
    phases = ([("warmup", plan_from_frozen_inputs(frozen, "warmup"))]
              if args.mode == "run" else []) + [(phase, plan)]

    async def execute():
        engine, config = build_engine(args.model_path, batch_size=args.batch_size)
        results = await run_engine_phases(engine, phases, maker_module=inputs_maker,
                                          batch_size=client_limit, eos_ids=eos,
                                          special_ids=sorted(special))
        return asdict(config), results

    config, results = asyncio.run(execute())
    snapshot = results[phase]
    for result in results.values():
        if any(wave["active"] > args.batch_size for wave in result["waves"]):
            raise SdarFifoError("physical decoder width exceeded the engine limit")

    payload = {
        "schema": SCHEMA,
        "status": args.mode,
        "device_uuid": device_uuid,
        "source_identity": report["source_identity"],
        "formal_result": False,  # Native GPU counters and the serving path must be qualified first.
        "batch_size": args.batch_size,
        "engine_limit": args.batch_size,
        "client_limit": client_limit,
        "engine_config": config,
        "frozen_inputs": {
            "ordered_ids_sha256": frozen.ordered_ids_sha256,
            "count": len(frozen),
            "output_cap": frozen.output_cap,
            "seed": frozen.seed,
            "generation_eos_ids": list(frozen.generation_eos_ids),
        },
        "physical_ledger": physical_ledger(snapshot),
        "phase": snapshot,
        "warmup_receipt": results.get("warmup", {}).get("receipt"),
    }
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        def encode_config_value(value):
            if isinstance(value, Enum):
                return value.value
            raise TypeError(f"Unexpected receipt value: {type(value).__name__}")

        args.output.write_text(json.dumps(payload, indent=1, sort_keys=True,
                                          default=encode_config_value, allow_nan=False))
    print(json.dumps({"schema": SCHEMA, "status": args.mode,
                      "output": str(args.output) if args.output else None,
                      "decoder_forwards": payload["physical_ledger"]["decoder_forwards"]},
                     indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
