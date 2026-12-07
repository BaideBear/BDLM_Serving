"""Real Optimus LMDeploy FIFO execution entry (warmup + measurement + audit).

This is the executable arm, not a preflight.  It builds the native engine,
submits the shared corpus workload through the real session API, observes the
real model forwards, runs the warmup/measurement split, and writes a result
that ``fifo_contract.summarize_fifo_result`` accepts.

Accounting rules enforced here:

* **F and physical rows** come from ``model_forward`` **after** the real model
  call (``optimus_lmdeploy_fifo.ModelForwardTap``).  One scheduler step can
  contain several real forwards (``loop_count = prefill_interval`` while
  decoding, ``get_num_loops`` for DLLM), so neither input dispatches nor maker
  calls are used as a forward count.
* **Padding is never inferred on the CPU side.**  The physical row count is the
  ``ModelInputs`` the model consumed, cross-checked against ``input_ids.numel()``.
* **M2T** compares the native aligned ``extra_outputs.dllm_mask`` with the prior
  per-sequence window, so a post-rollover mask is never mixed into the diff.

Missing dependencies are reported as a structured ``blocked`` payload instead of
an unconditional error, so the launcher can distinguish "not configured yet"
from "ran and failed".
"""
from __future__ import annotations

import argparse
import asyncio
import dataclasses
import importlib
import json
import os
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Sequence


HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import optimus_lmdeploy_fifo as fifo  # noqa: E402


SCHEMA = "optimus-lmdeploy-cli-v1"


# ----------------------------------------------------------------------
# dependency gate: report, never unconditionally fail
# ----------------------------------------------------------------------
def _try_import(name: str) -> tuple[bool, str | None]:
    try:
        importlib.import_module(name)
        return True, None
    except Exception as exc:  # noqa: BLE001
        return False, f"{type(exc).__name__}: {exc}"


def check_dependencies(
    *,
    model_path: str | None,
    corpus: Path | None,
    require_budget_units: bool = True,
) -> dict[str, Any]:
    """Collect what is actually missing; nothing here starts the engine."""
    missing: list[dict[str, str]] = []
    present: list[str] = []

    for name in ("lmdeploy", "torch", "transformers"):
        ok, err = _try_import(name)
        (present if ok else missing).append(name if ok else {"name": name, "why": err})

    if require_budget_units:
        ok, err = _try_import(fifo.BUDGET_UNITS_MODULE)
        if ok:
            present.append(fifo.BUDGET_UNITS_MODULE)
        else:
            missing.append(
                {
                    "name": fifo.BUDGET_UNITS_MODULE,
                    "why": f"{err}; provides "
                           f"{fifo.BUDGET_UNITS_FACTORY}(native, calibration) and owns "
                           "the native->x8 budget mapping",
                }
            )

    ok, err = _try_import("qualify_inputs")
    if ok:
        module = importlib.import_module("qualify_inputs")
        if callable(getattr(module, "load_frozen_contract", None)):
            present.append("qualify_inputs.load_frozen_contract")
        else:
            missing.append(
                {
                    "name": "qualify_inputs.load_frozen_contract",
                    "why": "qualify_inputs is importable but has no "
                           "load_frozen_contract(corpus, model_path, batch_size); "
                           "the CLI must not re-render inputs itself",
                }
            )
    else:
        missing.append(
            {
                "name": "qualify_inputs",
                "why": f"{err}; provides load_frozen_contract(corpus, model_path, "
                       "batch_size) built from the pinned AutoProcessor manifests",
            }
        )

    ok, err = _try_import("optimus_prefill")
    if ok:
        present.append("optimus_prefill")
    else:
        missing.append(
            {
                "name": "optimus_prefill",
                "why": f"{err}; provides read_initial_prefill for the prefill "
                       "encoder/decoder split",
            }
        )

    if model_path is None:
        missing.append({"name": "--model-path", "why": "checkpoint path not given"})
    elif not Path(model_path).exists():
        missing.append({"name": "--model-path", "why": f"{model_path} does not exist"})

    if corpus is None:
        missing.append({"name": "--corpus", "why": "extension90 corpus not given"})
    elif not Path(corpus).exists():
        missing.append({"name": "--corpus", "why": f"{corpus} does not exist"})

    if os.environ.get("CUDA_VISIBLE_DEVICES", "").strip() == "":
        missing.append(
            {"name": "CUDA_VISIBLE_DEVICES", "why": "no visible device for a real run"}
        )

    return {
        "schema": SCHEMA,
        "phase": "dependency_gate",
        "present": present,
        "missing": missing,
        "ready": not missing,
    }


# ----------------------------------------------------------------------
# prefill geometry: delegate to the shared helper
# ----------------------------------------------------------------------
def build_prefill_geometry(module: Any = None, *, prompt_lookup=None):
    """Adapt ``optimus_prefill.read_initial_prefill`` to the tap signature.

    The helper is owned elsewhere; this adapter only forwards its result and
    never re-derives the suffix length (it is geometry, not a Q or M2T count).
    """
    module = module or importlib.import_module("optimus_prefill")
    read = getattr(module, "read_initial_prefill", None)
    if not callable(read):
        raise fifo.NativeFifoUnavailable(
            "optimus_prefill has no read_initial_prefill()"
        )
    masked = fifo.DLLM_MASKED
    unmasked = fifo.DLLM_UNMASKED

    def geometry(index, messages, model_inputs):
        encoder_rows = 0
        exact = True
        for message in messages:
            prompt = prompt_lookup(message.session_id) if prompt_lookup else None
            if prompt is None:
                return (0, 0, False)
            try:
                split = read(message, prompt, masked=masked, unmasked=unmasked)
            except Exception:  # noqa: BLE001 - not a first prefill for this seq
                return (0, 0, False)
            encoder_rows += int(split.prompt_rows)
        return (encoder_rows, 0, exact)

    return geometry


# ----------------------------------------------------------------------
# phase runner
# ----------------------------------------------------------------------
def _reset(runner: fifo.NativeOptimusFifoRunner) -> None:
    """Reset every counter between phases, delegating to the runner."""
    runner.reset_counters()


# Live-object path only.  ``Installation.adapter_class`` is a *class*; binding
# it would call an unbound/classmethod and silently glue the wrong object, so it
# is never used as a bridge source.
BRIDGE_UNWRAP_ATTRS = ("model", "module", "_model")
BRIDGE_UNWRAP_DEPTH = 4
BIND_METHOD = "bind_engine_glue"


def _is_live_bridge(candidate: Any) -> tuple[bool, str]:
    """Accept only a real instance that owns the bind method itself."""
    if candidate is None:
        return False, "absent"
    if isinstance(candidate, type):
        # The exact false positive this guard exists for: Installation.adapter_class
        return False, "rejected: is a class, not a live worker/model instance"
    method = getattr(candidate, BIND_METHOD, None)
    if not callable(method):
        return False, f"rejected: no callable {BIND_METHOD}"
    owner = getattr(method, "__self__", None)
    if owner is not None and owner is not candidate:
        # classmethod reached through an instance, i.e. binding the class
        return False, "rejected: method is bound to another object (class binding)"
    return True, "ok"


def bridge_candidates(engine: Any, installation: Any = None) -> list[tuple[str, Any]]:
    """Ordered (path, object) walk from the live engine to the model instance."""
    found: list[tuple[str, Any]] = []
    executor = getattr(engine, "executor", None)
    agent = getattr(executor, "model_agent", None)
    node = getattr(agent, "patched_model", None)
    path = "engine.executor.model_agent.patched_model"
    for _ in range(BRIDGE_UNWRAP_DEPTH):
        if node is None:
            break
        found.append((path, node))
        nxt = None
        for attr in BRIDGE_UNWRAP_ATTRS:
            value = getattr(node, attr, None)
            if value is not None:
                nxt, path = value, f"{path}.{attr}"
                break
        if nxt is None:
            break
        node = nxt
    # explicit non-sources kept only so the diagnostic can name them
    if installation is not None:
        found.append(("installation.adapter_class", getattr(installation, "adapter_class", None)))
    return found


def resolve_engine_bridge(
    engine: Any, installation: Any = None
) -> tuple[Any, str, list[dict[str, Any]]]:
    """Return (bridge, reason, trail) using only live instances."""
    trail: list[dict[str, Any]] = []
    for path, candidate in bridge_candidates(engine, installation):
        ok, why = _is_live_bridge(candidate)
        trail.append(
            {
                "path": path,
                "type": type(candidate).__name__ if candidate is not None else None,
                "accepted": ok,
                "reason": why,
            }
        )
        if ok:
            return candidate, "ok", trail
    return None, "no live bridge instance exposing " + BIND_METHOD, trail


def gemma_stop_ids(checkpoint):
    ids = json.loads((Path(checkpoint) / "generation_config.json").read_bytes())["eos_token_id"]
    if ids != [1, 106, 50]:
        raise ValueError(f"unexpected Gemma generation EOS IDs: {ids}")
    return tuple(ids)


def audit_gemma_stops(rows, stop_ids):
    witnesses = 0
    for row in rows:
        raw = row["raw_output_ids"]
        first = next((i for i, token in enumerate(raw) if token in stop_ids), None)
        if first is not None and first != len(raw) - 1:
            raise ValueError(f"{row['rid']}: native output continued past a generated EOS "
                             f"(id={raw[first]}, index={first}, trailing={len(raw)-1-first})")
        witnesses += int(bool(raw) and raw[-1] in stop_ids)
    return {"stop_token_ids": list(stop_ids), "streams_ending_in_eos": witnesses}


def resolve_special_ids(
    model_path: str | None, contract: Any = None, tokenizer: Any = None
) -> tuple[tuple[int, ...], str]:
    """Special ids of the INSTALLED Gemma tokenizer, never an implicit empty set.

    An empty tuple means "no special ids", which silently changes the delivered
    counts, so an unresolvable tokenizer is an error rather than a default.
    """
    declared = getattr(contract, "special_ids", None)
    if declared is not None:
        ids = tuple(int(t) for t in declared)   # exact list, order preserved
        if ids:
            return ids, "contract.special_ids"
    if tokenizer is not None:
        ids = tuple(int(t) for t in (tokenizer.all_special_ids or ()))
        if not ids:
            raise fifo.NativeFifoUnavailable(
                "the supplied tokenizer reported no special ids; refusing to "
                "run with an implicit empty filter"
            )
        return ids, "tokenizer.all_special_ids"
    if model_path is None:
        raise fifo.NativeFifoUnavailable(
            "special ids need the installed Gemma tokenizer or a model path"
        )
    try:
        from transformers import AutoProcessor  # noqa: PLC0415

        processor = AutoProcessor.from_pretrained(
            model_path, local_files_only=True
        )
        ids = tuple(int(t) for t in (processor.tokenizer.all_special_ids or ()))
    except Exception as exc:  # noqa: BLE001
        raise fifo.NativeFifoUnavailable(
            f"cannot read the installed Gemma tokenizer special ids: "
            f"{type(exc).__name__}: {exc}"
        ) from exc
    if not ids:
        raise fifo.NativeFifoUnavailable(
            "the installed tokenizer reported no special ids; refusing to run "
            "with an implicit empty filter"
        )
    return ids, "AutoProcessor.tokenizer.all_special_ids"


def build_lifecycle_glue(bridge: Any, prompt_by_session, seed_by_session):
    """One fresh glue per phase: session/seed state never leaks across phases."""
    from optimus_engine_glue import EngineLifecycleGlue  # noqa: PLC0415

    return EngineLifecycleGlue(
        bridge,
        prompt_by_session=prompt_by_session,
        seed_by_session=seed_by_session,
    )


def run_phase(
    engine: Any,
    requests: Sequence[Any],
    *,
    batch_size: int,
    phase: str,
    decoder_bridge: Any = None,
    inputs_maker_module: Any = None,
    model_agent_module: Any = None,
    gen_config_factory: Any = None,
    generation_stop_ids: Sequence[int] | None = None,
    contract: Any = None,
    optimus_source: str | None = None,
    controls: str | None = None,
    bridge: Any = None,
    special_ids: Sequence[int] | None = None,
    run_coroutine=asyncio.run,
) -> dict[str, Any]:
    """Submit one phase through the real session API and return its ledger.

    ``decoder_bridge`` is the explicit in/out contract with the model side: it
    receives the ``ModelForwardTap`` and must call
    ``tap.report_decoder(DecoderStep(...))`` from inside the adapter whenever the
    decoder really executes.  Forwards that never report are encoder-only and
    contribute no decoder F.
    """
    if inputs_maker_module is None:
        raise fifo.NativeFifoUnavailable("FIFO needs the running engine's inputs maker")
    if model_agent_module is None:
        from lmdeploy.pytorch.engine import model_agent as model_agent_module  # noqa: PLC0415

    instance = engine.create_instance()
    plan = [
        fifo.PlannedRequest(
            rid=str(request.rid),
            input_ids=tuple(int(t) for t in request.input_ids),
            max_new_tokens=int(request.max_new_tokens),
            seed=getattr(request, "seed", None),
        )
        for request in requests
    ]
    prompt_by_session = {}
    seed_by_session = {}
    for index, request in enumerate(plan):
        prompt_by_session[index + 1] = request.input_ids
        if getattr(request, "seed", None) is not None:
            seed_by_session[index + 1] = request.seed

    geometry = None
    geometry_error = None
    try:
        geometry = build_prefill_geometry(prompt_lookup=prompt_by_session.get)
    except Exception as exc:  # noqa: BLE001 - encoder split degrades to inexact
        geometry_error = f"{type(exc).__name__}: {exc}"
    batch_tap = fifo.ModelBatchTap(prefill_geometry=geometry)
    forward_tap = fifo.ModelForwardTap(
        optimus_source=optimus_source, controls=controls
    )
    runner = fifo.NativeOptimusFifoRunner(
        instance,
        plan,
        batch_size=batch_size,
        inputs_maker=inputs_maker_module,
        model_agent_module=model_agent_module,
        strategy=getattr(engine, "seq_strategy", None),
        scheduler=getattr(engine, "scheduler", None),
        batch_tap=batch_tap,
        forward_tap=forward_tap,
        gen_config_factory=gen_config_factory,
        special_ids=tuple(special_ids or ()),
        optimus_source=optimus_source,
        controls=controls,
    )
    if decoder_bridge is not None:
        decoder_bridge.attach(forward_tap)

    glue = None
    if bridge is not None:
        # The engine lifecycle glue owns the batch/unmask taps, the native
        # prefill suffix and the seed/session mapping.  A fresh glue per phase
        # is the reset.
        glue = build_lifecycle_glue(
            bridge, prompt_by_session.get, seed_by_session.get
        )
        glue.generation_stop_ids = tuple(generation_stop_ids or ())
        glue.bind_runner(runner)
        glue.attach_forward_tap(forward_tap)
        runner.forward_tap = forward_tap

    runner.begin_phase(phase)
    if glue is not None and gen_config_factory is not None:
        with gemma_stop_boundary(inputs_maker_module.model_agent_strategy, prompt_by_session):
            snapshot = run_coroutine(runner.run())
    else:
        snapshot = run_coroutine(runner.run())
    snapshot["window"] = runner.end_phase()
    snapshot["phase"] = phase
    snapshot["seeds"] = snapshot["window"]["seeds"]
    snapshot["prefill_geometry"] = (
        "supplied" if geometry is not None else f"absent: {geometry_error}"
    )
    snapshot["controller_check"] = forward_tap.controller_check
    snapshot["receipt"] = runner.phase_receipt(phase)
    if generation_stop_ids is not None:
        from fifo_contract import validate_client_dispatches
        validate_client_dispatches(snapshot["client_dispatches"], snapshot["planned"], batch_size)
        snapshot["generation_stop_audit"] = audit_gemma_stops(snapshot["requests"], generation_stop_ids)
        snapshot["generation_stop_audit"]["native_stop_positions_corrected"] = glue.adjusted_eos_rows if glue is not None else 0
    snapshot["special_ids"] = list(special_ids or ())
    snapshot["lifecycle_glue"] = (
        {
            "status": "bound",
            "prefill_events": len(getattr(glue, "prefill_events", [])),
            "unmask_events": len(getattr(glue.unmask_tap, "unmask_events", [])),
            "commit_events": len(getattr(glue.unmask_tap, "commit_events", [])),
        }
        if glue is not None
        else {"status": "absent"}
    )
    return snapshot


@contextmanager
def gemma_stop_boundary(strategy, prompts):
    """Only correct the output origin in the per-forward stopping metadata."""
    original = strategy.make_stopping_criteria
    override = vars(strategy).get("make_stopping_criteria")

    def make(seqs):
        result = original(seqs)
        origins = [len(prompts[s.session_id]) for s in seqs]
        for s, start in zip(seqs, origins):
            if s.num_valid_ids - s.num_new_tokens != start:
                raise ValueError(f"Gemma session {s.session_id}: output origin differs from frozen prompt")
        result.output_start_pos = result.output_start_pos.new_tensor(origins)
        return result

    strategy.make_stopping_criteria = make
    try:
        yield
    finally:
        if override is None:
            del strategy.make_stopping_criteria
        else:
            strategy.make_stopping_criteria = override


@contextmanager
def native_phase_loop(engine, mount):
    """Keep the engine, request queue and both FIFO phases on their owner loop."""
    async def start():
        engine.start()
        # Engine.async_loop constructs the maker before its first suspension.
        await asyncio.sleep(0)
        task = engine.req_manager._loop_task
        if task.done():
            task.result()
            raise fifo.NativeFifoUnavailable("native engine stopped during startup")
        maker = mount.live_inputs_maker
        if not callable(getattr(maker, "create_model_inputs", None)):
            raise fifo.NativeFifoUnavailable("native engine did not build its live inputs maker")
        return maker

    with asyncio.Runner() as loop:
        try:
            maker = loop.run(start())
            yield dict(inputs_maker_module=maker, run_coroutine=loop.run)
        finally:
            engine.stop()
            mount.uninstall()


SMOKE_REQUESTS = 2
SMOKE_MAX_NEW_TOKENS = 512


def smoke_output_path(output: Path) -> Path:
    """Physically separate smoke artifacts from the formal result file."""
    output = Path(output)
    return output.parent / f"{output.name}.smoke" / "smoke.json"


def smoke_requests(contract: Any, count: int = SMOKE_REQUESTS):
    """First N frozen measurement requests, unchanged seeds, capped length."""
    requests = list(getattr(contract, "measurement_requests", []))[: max(1, count)]
    if not requests:
        raise fifo.FifoLedgerError("contract has no measurement requests for smoke")
    capped = []
    for request in requests:
        limit = min(int(request.max_new_tokens), SMOKE_MAX_NEW_TOKENS)
        # frozen dataclass (the real FifoRequest) -> dataclasses.replace
        if dataclasses.is_dataclass(request):
            capped.append(dataclasses.replace(request, max_new_tokens=limit))
        else:
            clone = SimpleNamespace(**vars(request))
            clone.max_new_tokens = limit
            capped.append(clone)
    return capped


def assert_smoke_isolated(output: Path) -> Path:
    """Refuse to let a smoke run target the formal result path."""
    target = smoke_output_path(output)
    if target.resolve() == Path(output).resolve():
        raise fifo.FifoLedgerError("smoke output must not be the formal output")
    return target


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode", choices=("preflight", "smoke", "run"), default="preflight"
    )
    parser.add_argument("--native-python", type=Path, default=None)
    parser.add_argument("--model-path", default=None)
    parser.add_argument("--corpus", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=fifo.DEFAULT_BATCH_SIZE)
    parser.add_argument("--block-length", type=int, default=256)
    parser.add_argument("--chunk-size", type=int, default=256)
    parser.add_argument("--gpu", type=int, default=None)
    parser.add_argument("--allow-gpu", action="store_true")
    parser.add_argument("--allow-gpu-0-4", action="store_true")
    parser.add_argument("--calibration", default=None)
    parser.add_argument("--smoke-requests", type=int, default=SMOKE_REQUESTS)
    parser.add_argument(
        "--optimus-source",
        default=os.environ.get("OPTIMUS_SOURCE"),
        help="Optimus checkout whose imported dllm modules must be verified "
             "(or set OPTIMUS_SOURCE)",
    )
    parser.add_argument("--controls", default=None,
                        help="controls.json (default: repo third_party/controls.json)")
    args = parser.parse_args(argv)

    if args.mode == "preflight":
        if args.native_python is None:
            parser.error("--native-python is required for --mode preflight")
        report = fifo.probe_native_api(args.native_python)
        expected, occupancy = fifo._contract_validators()
        waves = fifo._synthetic_waves(args.batch_size)
        try:
            views = [expected(i, w) for i, w in enumerate(waves)]
            occupancy(waves, views, max(1, args.batch_size))
            report["contract_schema"] = {"ok": True, "waves": len(waves)}
        except Exception as exc:  # noqa: BLE001
            report["contract_schema"] = {"ok": False, "error": str(exc)}
        report["ok"] = bool(report["ok"] and report["contract_schema"]["ok"])
        print(json.dumps(report, indent=1, sort_keys=True))
        return 0 if report["ok"] else 1

    # ---- run: gate first, report the gap, do not raise unconditionally ----
    try:
        fifo.require_run_permission(allow_gpu=args.allow_gpu, mode=args.mode)
        if args.gpu is None:
            raise fifo.FifoGuardError(f"--mode {args.mode} needs --gpu")
        fifo.validate_gpu(args.gpu, allow_reserved=args.allow_gpu_0_4)
    except fifo.FifoGuardError as exc:
        print(json.dumps({"schema": SCHEMA, "ok": False, "error": str(exc)}))
        return 2

    if not args.optimus_source:
        print(json.dumps({
            "schema": SCHEMA, "status": "blocked", "ok": False,
            "error": "controller verification needs an explicit Optimus source: "
                     "pass --optimus-source or set OPTIMUS_SOURCE",
        }, indent=1, sort_keys=True))
        return 3

    # Verify the imported controller BEFORE any engine object exists.
    controller = fifo.ModelForwardTap(
        optimus_source=args.optimus_source, controls=args.controls
    )
    try:
        controller_check = controller.check_controller("pre_engine")
    except fifo.NativeFifoUnavailable as exc:
        print(json.dumps({"schema": SCHEMA, "status": "blocked", "ok": False,
                          "stage": "pre_engine", "error": str(exc)}, indent=1,
                         sort_keys=True))
        return 3

    gate = check_dependencies(model_path=args.model_path, corpus=args.corpus)
    if not gate["ready"]:
        print(
            json.dumps(
                {
                    "schema": SCHEMA,
                    "status": "blocked",
                    "ok": False,
                    "missing_dependencies": gate["missing"],
                    "present": gate["present"],
                    "next": "install/sync the missing pieces, then re-run the same "
                            "command; nothing was started",
                },
                indent=1,
                sort_keys=True,
            )
        )
        return 3

    if args.output is None:
        print(json.dumps({"schema": SCHEMA, "ok": False,
                          "error": f"--mode {args.mode} needs --output"}))
        return 2

    # Everything below needs real weights + a visible device.
    #
    # The contract comes from the frozen phase-input manifests, produced with a
    # pinned AutoProcessor.  LMDeploy's Tokenizer has no apply_chat_template, and
    # re-rendering here would silently change the inputs, so this CLI never
    # renders: it forwards the frozen raw token ids unchanged.
    import fifo_contract  # noqa: PLC0415 - summary only, no tokenizer

    from qualify_inputs import load_frozen_contract  # noqa: PLC0415

    contract = load_frozen_contract(args.corpus, args.model_path, args.batch_size)

    try:
        budget_units = fifo.load_budget_units()
        engine, config, mount, _installation = fifo.build_native_engine(
            args.model_path,
            batch_size=args.batch_size,
            block_length=args.block_length,
            chunk_size=args.chunk_size,
            budget_units=budget_units,
            calibration=args.calibration,
        )
    except fifo.NativeFifoUnavailable as exc:
        # Fail closed: no engine, no forwards, no result file.
        print(json.dumps({"schema": SCHEMA, "status": "blocked", "ok": False,
                          "error": str(exc)}, indent=1, sort_keys=True))
        return 3
    try:
        special_ids, special_source = resolve_special_ids(args.model_path, contract)
    except fifo.NativeFifoUnavailable as exc:
        try:
            engine.stop()
        except Exception:  # noqa: BLE001
            pass
        print(json.dumps({"schema": SCHEMA, "status": "blocked", "ok": False,
                          "stage": "special_ids", "error": str(exc)},
                         indent=1, sort_keys=True))
        return 3

    bridge, bridge_reason, bridge_trail = resolve_engine_bridge(engine, _installation)
    if bridge is None:
        try:
            engine.stop()
        except Exception:  # noqa: BLE001
            pass
        print(json.dumps({
            "schema": SCHEMA, "status": "blocked", "ok": False,
            "stage": "engine_glue",
            "error": "the engine lifecycle glue needs a live bridge instance: "
                     + bridge_reason,
            "trail": bridge_trail,
        }, indent=1, sort_keys=True))
        return 3

    from lmdeploy.messages import GenerationConfig
    stop_ids = gemma_stop_ids(args.model_path)

    def generation_config(req):
        return GenerationConfig(max_new_tokens=req.max_new_tokens, temperature=0.0,
                                random_seed=req.seed, stop_token_ids=list(stop_ids))

    with native_phase_loop(engine, mount) as execution:
        execution = {**execution, "gen_config_factory": generation_config,
                     "generation_stop_ids": stop_ids}
        if args.mode == "smoke":
            # Real prefill -> packed decode -> commit/EOS on a frozen slice.
            phase = run_phase(
                engine, smoke_requests(contract, args.smoke_requests),
                batch_size=args.batch_size, phase="smoke",
                optimus_source=args.optimus_source, controls=args.controls,
                bridge=bridge, special_ids=special_ids, **execution,
            )
            warmup = measurement = None
        else:
            warmup = run_phase(
                engine, contract.warmup_requests,
                batch_size=args.batch_size, phase="warmup",
                optimus_source=args.optimus_source, controls=args.controls,
                bridge=bridge, special_ids=special_ids, **execution,
            )
            measurement = run_phase(
                engine, contract.measurement_requests,
                batch_size=args.batch_size, phase="measurement",
                optimus_source=args.optimus_source, controls=args.controls,
                bridge=bridge, special_ids=special_ids, **execution,
            )
            phase = None

    if phase is not None and not phase["generation_stop_audit"]["streams_ending_in_eos"]:
        raise ValueError("frozen Gemma smoke did not witness generation EOS")

    engine_block = {
        "dllm_block_length": config.dllm_block_length,
        "dllm_chunk_size": config.dllm_chunk_size,
        "dllm_chunked_decode_use_scheduler": config.dllm_chunked_decode_use_scheduler,
        "block_size": config.block_size,
        "session_len": config.session_len,
        "num_gpu_blocks": config.num_gpu_blocks,
        "max_prefill_token_num": config.max_prefill_token_num,
        "budget_mount": mount.snapshot() if mount is not None else None,
    }

    if args.mode == "smoke":
        # Smoke is not a formal result: separate file, separate status, and it
        # never goes through summarize_fifo_result.
        target = assert_smoke_isolated(args.output)
        ok = bool(phase.get("reconciliation", {}).get("ok", True)) and not phase.get(
            "runner_errors"
        )
        payload = {
            "schema": SCHEMA,
            "status": "smoke",
            "formal_result": False,
            "not_a_formal_result": True,
            "batch_size": args.batch_size,
            "smoke_requests": [r.rid for r in smoke_requests(contract, args.smoke_requests)],
            "engine_config": engine_block,
            "controller_check": {
                "pre_engine": controller_check,
                "first_decoder": phase.get("controller_check"),
            },
            "special_ids": {"ids": list(special_ids), "source": special_source},
            "lifecycle_glue": phase.get("lifecycle_glue"),
            "phase": phase,
            "identity_ok": bool(
                phase.get("reconciliation", {}).get("ok", False)
                and phase.get("fifo_admission_ok", False)
            ),
            "physical_forwards": phase.get("physical_forwards"),
            "m2t_complete": phase.get("m2t_complete"),
        }
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(payload, indent=1, sort_keys=True))
        print(json.dumps({"schema": SCHEMA, "status": "smoke",
                          "formal_result": False, "identity_ok": payload["identity_ok"],
                          "output": str(target)}, indent=1, sort_keys=True))
        return 0 if ok else 1

    payload = {
        "schema": SCHEMA,
        "status": "complete",
        "formal_result": True,
        "batch_size": args.batch_size,
        "engine_config": engine_block,
        "controller_check": {
            "pre_engine": controller_check,
            "first_decoder": measurement.get("controller_check"),
        },
        "special_ids": {"ids": list(special_ids), "source": special_source},
        "lifecycle_glue": {
            "warmup": warmup.get("lifecycle_glue"),
            "measurement": measurement.get("lifecycle_glue"),
        },
        "warmup": warmup,
        "measurement": measurement,
    }
    summary = None
    try:
        summary = fifo_contract.summarize_fifo_result(
            contract,
            {
                "status": "complete",
                "batch_size": args.batch_size,
                "contract_sha256": contract.contract_sha256,
                "started_monotonic_ns": measurement["window"]["started_ns"],
                "finished_monotonic_ns": measurement["window"]["ended_ns"],
                "warmup": (warmup or {}).get("receipt", {}),
                "waves": measurement["waves"],
                "requests": measurement["requests"],
                "client_dispatches": measurement["client_dispatches"],
            },
            special_ids=special_ids,
            occupancy_basis="max_live_requests",
        )
    except Exception as exc:  # noqa: BLE001 - the audit outcome is data
        payload["summary_error"] = f"{type(exc).__name__}: {exc}"
    payload["summary"] = summary

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=1, sort_keys=True))
    print(json.dumps({"schema": SCHEMA, "status": payload["status"],
                      "output": str(args.output),
                      "summary_ok": summary is not None}, indent=1))
    return 0 if summary is not None else 1


if __name__ == "__main__":
    raise SystemExit(main())
