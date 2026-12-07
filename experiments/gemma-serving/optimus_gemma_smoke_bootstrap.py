"""Controlled bootstrap for qualification smoke and gated formal native CLI.

--mode check uses CPU only, never constructs an Engine, never queries a GPU,
and emits deployment_ok separately from gpu_smoke_ready. --mode smoke is an
internal entry requiring a UUID and an inherited handoff lease from our guard.
--mode formal additionally requires a sealed smoke receipt for this release;
it records native phase returns without attaching the packed observation probe.
The FIFO CLI and model bridge remain unmodified snapshot copies.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import types

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from optimus_gemma_smoke_deploy import MODULES, sha
import optimus_gemma_formal as formal


def read_release(release):
    release = Path(release).resolve(strict=True)
    data = json.loads((release / "release.json").read_text())
    if data["schema"] != "optimus-gemma-smoke-release-v1":
        raise ValueError("unknown release schema")
    for rel, digest in data["files"].items():
        path = (release / rel).resolve(strict=True)
        try:
            path.relative_to(release)  # parent launcher may be system Python 3.8
        except ValueError:
            raise ValueError(f"release path escapes bundle: {rel}") from None
        if sha(path) != digest:
            raise ValueError(f"release content mismatch: {rel}")
    return data


def controlled_env(release, *, visible=""):
    data = read_release(release)
    r = data["runtime"]
    env = dict(os.environ)
    # Do not inherit a calibration, SGLang or unrelated repo on PYTHONPATH.
    env.pop("PYTHONHOME", None)
    env.pop("SGLANG_EXTERNAL_MODEL_PACKAGE", None)
    env.update(
        PYTHONPATH=os.pathsep.join((
            str(Path(release) / "repo"), str(Path(release) / "repo/experiments/gemma-serving"),
            r["hf_deps"], str(Path(r["native_root"]) / "engine"), r["native_root"],
        )),
        PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1",
        HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
        CUDA_VISIBLE_DEVICES=visible, OPTIMUS_SOURCE=r["native_root"],
        # make_dummy() has no request identity or Gemma noise canvas.
        # The independent, real-request FIFO warmup is still mandatory.
        LMDEPLOY_SKIP_WARMUP="1",
    )
    return env


def bind(name, module):
    old = sys.modules.get(name)
    if old is not None and old is not module:
        raise ValueError(f"module identity already occupied: {name}")
    sys.modules[name] = module


def bootstrap(release):
    data = read_release(release)
    module_dir = Path(release) / "repo/experiments/gemma-serving"
    expected = controlled_env(release)["PYTHONPATH"]
    if os.environ.get("PYTHONPATH") != expected:
        raise ValueError("must re-exec with the controlled release PYTHONPATH")
    import lmdeploy.pytorch.models as native_models
    import lmdeploy.pytorch.models.utils as utils
    import lmdeploy.pytorch.models.utils.cudagraph as cudagraph

    package = types.ModuleType("gemma_smoke_overlay")
    package.__path__ = [str(module_dir)]
    bind(package.__name__, package)
    bind("gemma_smoke_overlay.utils", utils)
    bind("gemma_smoke_overlay.utils.cudagraph", cudagraph)
    packed = importlib.import_module("optimus_packed")
    bind("gemma_smoke_overlay.packed_batch", packed)
    bind("lmdeploy.pytorch.models.packed_batch", packed)
    native_models.packed_batch = packed
    # Import the bridge under a real package so ModelSlot cannot silently
    # become object. All aliases point to the same classes, including dataclasses.
    for name in (
        "optimus_canvas", "optimus_request_identity", "optimus_gemma_state",
        "optimus_gemma_encoder", "gemma_wave_kv", "optimus_gemma_packed_wave_kv",
        "optimus_diffusion_gemma_adapter", "optimus_gemma_model_bridge",
    ):
        module = importlib.import_module("gemma_smoke_overlay." + name)
        bind(name, module)
        if name == "optimus_diffusion_gemma_adapter":
            bind("gemma_smoke_overlay.diffusion_gemma", module)
    # The prefill helper also uses this package-qualified spelling.
    fifo_contract = importlib.import_module("fifo_contract")
    bind("experiments.gemma-serving.fifo_contract", fifo_contract)
    return data


def check(release, batch_size=2):
    if batch_size not in formal.BATCH_SIZES:
        raise ValueError("unsupported batch size")
    data = bootstrap(release)
    r = data["runtime"]
    native = Path(r["native_root"]).resolve(strict=True)
    calibration = Path(r["calibration_root"]).resolve(strict=True)
    if native == calibration or native.is_relative_to(calibration) or calibration.is_relative_to(native):
        raise ValueError("native and calibration roots must be disjoint")
    if (native / "upstream.commit").read_text().strip() != data["source_commit"]:
        raise ValueError("native upstream commit mismatch")
    for name, digest in data["native_controller_sha256"].items():
        if sha(native / "engine/lmdeploy/pytorch/strategies/dllm" / name) != digest:
            raise ValueError(f"native controller changed: {name}")
    controls = Path(release) / "repo/third_party/controls.json"
    from optimus_row_check import verify_loaded_controller
    controllers = verify_loaded_controller(native, controls)
    import lmdeploy
    import torch
    import transformers
    import optimus_budget_units as budgets
    import optimus_gemma_config as cfg
    import optimus_gemma_model_bridge as bridge
    import optimus_diffusion_gemma_adapter as adapter
    import optimus_lmdeploy_cli as cli
    from lmdeploy.pytorch.config import ModelConfig
    from lmdeploy.pytorch.envs import skip_warmup

    if not skip_warmup:
        raise ValueError("Gemma cannot forward identity-free LMDeploy startup dummy inputs")

    for name in ("lmdeploy", "scheduler.scheduler", "scheduler.estimators"):
        module = importlib.import_module(name)
        if not Path(module.__file__).resolve().is_relative_to(native):
            raise ValueError(f"{name} imported outside clean native root: {module.__file__}")
    if not Path(transformers.__file__).resolve().is_relative_to(Path(r["hf_deps"]).resolve()):
        raise ValueError("Transformers did not resolve to the qualified HF dependencies")
    # Real scheduler initialization using calibration DATA only.
    artifact_dir = calibration / "scheduler/estimator_configs"
    wrapper = budgets.from_original(native, artifact_dir)
    if Path.cwd().resolve() != native:
        raise ValueError("native scheduler startup needs the upstream working directory")
    scheduler_api = importlib.import_module("scheduler.scheduler")
    initial_scheduler = scheduler_api.build_chunked_decode_scheduler()
    if type(initial_scheduler) is not scheduler_api.ChunkedDecodeScheduler:
        raise ValueError("native default scheduler calibration failed in the worker cwd")
    packed = importlib.import_module("optimus_packed")
    assert importlib.import_module("lmdeploy.pytorch.models.packed_batch") is packed
    assert importlib.import_module("gemma_smoke_overlay.packed_batch") is packed
    assert issubclass(bridge.OptimusGemmaModelBridge, adapter.DiffusionGemmaForBlockDiffusion)
    assert bridge.OptimusGemmaModelBridge.__mro__[1] is not object
    locations = {}
    for name in MODULES:
        module = importlib.import_module(name)
        path = Path(module.__file__).resolve()
        if not path.is_relative_to(Path(release).resolve()):
            raise ValueError(f"{name} escaped release: {path}")
        bind("gemma_smoke_overlay." + name, module)
        locations[name] = str(path)
    installation = cfg.install(adapter_class=bridge.OptimusGemmaModelBridge)
    blockers = []
    try:
        policy = cfg.Policy(max_batches=batch_size, cache_owner="hf")
        try:
            engine_cfg = cfg.engine_config(policy, **cli.fifo.native_dllm_kwargs())
            from lmdeploy.pytorch.engine.config_builder import ConfigBuilder
            dllm = ConfigBuilder.build_misc_config(engine_cfg).dllm_config
            if not (dllm.chunked_decode_enabled and dllm.chunked_decode_use_scheduler):
                blockers.append("worker did not enable the native chunked scheduler")
        except Exception as error:
            blockers.append(f"production FIFO engine_config: {type(error).__name__}: {error}")
            engine_cfg = cfg.engine_config(policy)
        model_cfg = ModelConfig.from_pretrained(r["checkpoint"], dtype="auto")
        memory = cfg.memory_plan(
            model_cfg.hf_config, policy,
            checkpoint_bytes=cfg.checkpoint_size(r["checkpoint"]), device_bytes=80 * cfg.GiB,
        )
    finally:
        installation.close()
    # CPU-only frozen contract check, no new token rendering decisions.
    from qualify_inputs import load_frozen_contract
    contract = load_frozen_contract(Path(r["corpus"]), r["checkpoint"], batch_size)
    if getattr(bridge.OptimusGemmaModelBridge, "optimus_kv_cache_owner", None) != "hf":
        blockers.append("bridge must implement and declare optimus_kv_cache_owner='hf'")
    if not memory["fits_reservation"]:
        blockers.append(f"BS{batch_size} planned memory exceeds the explicit 80 GiB audit budget")
    if torch.cuda.is_initialized():
        raise ValueError("CPU deployment check initialized CUDA")
    return {
        "schema": "optimus-gemma-smoke-deployment-v1",
        "batch_size": batch_size,
        "deployment_ok": True, "gpu_smoke_ready": not blockers, "blockers": blockers,
        "lmdeploy_dummy_warmup_skipped": bool(skip_warmup),
        "gpu_executed": False, "cuda_initialized": False, "modules": locations,
        "native_root": str(native), "calibration_data_directory": str(artifact_dir),
        "scheduler_startup_cwd": str(Path.cwd()), "initial_scheduler_verified": True,
        "controllers": controllers, "packed_alias_identity": True,
        "bridge_base": bridge.OptimusGemmaModelBridge.__mro__[1].__name__,
        "versions": dict(lmdeploy=lmdeploy.__version__, torch=torch.__version__,
                         transformers=transformers.__version__),
        "model_config_type": type(model_cfg).__module__ + "." + type(model_cfg).__name__,
        "logical_blocks": engine_cfg.num_gpu_blocks, "memory_plan": memory,
        "frozen_input_contract": contract.contract_sha256,
        "native_bs2_offer": wrapper.schedule(2),
        "native_batch_offer": wrapper.schedule(batch_size),
        "holder_api_sha256": sha(r["holder_api"]),
        "release_sha256": sha(Path(release) / "release.json"),
    }


@contextmanager
def observe_stops(events):
    from lmdeploy.pytorch.strategies.dllm.model_agent import DLLMStoppingCriteria
    original = DLLMStoppingCriteria.step

    def observed(self, token_ids, stop_words, inputs=None, extra_inputs=None):
        result = original(self, token_ids, stop_words, inputs, extra_inputs)
        stopped, pos, _ = result
        n = stopped.numel()
        ids = token_ids.reshape(n, -1)[:, :self.block_length]
        if stop_words is None:
            words = [[] for _ in range(n)]
        else:
            w = stop_words.detach().cpu()
            words = (w.reshape(1, -1).expand(n, -1) if w.ndim == 1 else
                     w.reshape(n, -1, w.shape[-1])[:, 0]).tolist()
        for i, row in enumerate(ids.detach().cpu().tolist()):
            valid = {v for v in words[i] if v >= 0}
            matches = [j for j, t in enumerate(row) if t in valid]
            events.append(dict(history=int(inputs.history_lengths[i]),
                               output_start=int(self.output_start_pos[i]),
                               stop_ids=sorted(valid), first_match=matches[0] if matches else None,
                               stopped=bool(stopped[i]), returned_pos=int(pos[i])))
        return result

    DLLMStoppingCriteria.step = observed
    try:
        yield
    finally:
        DLLMStoppingCriteria.step = original


@contextmanager
def observe_packed(bridge_class, events):
    original = bridge_class._decoder_packed

    def observed(self, views, *args, **kwargs):
        result = original(self, views, *args, **kwargs)
        events.append({
            "requests": len(views), "q_lengths": [int(v.q_len) for v in views],
            "stats": dict(self.last_packed_stats),
        })
        return result

    bridge_class._decoder_packed = observed
    try:
        yield
    finally:
        bridge_class._decoder_packed = original


def smoke(release, run_dir, uuid, lease_fd, *, mode="smoke", batch_size=2,
          smoke_receipt=None):
    if mode not in ("smoke", "formal") or batch_size not in formal.BATCH_SIZES:
        raise ValueError("invalid mode or batch size")
    if mode == "smoke" and batch_size != 2:
        raise ValueError("qualification smoke requires BS2")
    gate = None
    if mode == "formal":
        if smoke_receipt is None:
            raise ValueError("formal requires an exact-release verified smoke receipt")
        gate = formal.verify_smoke(release, smoke_receipt)
    run_dir = Path(run_dir)
    # Guard creates a new directory. This exclusive marker also prevents a
    # controlled child from being replayed in the same transaction directory.
    with (run_dir / "backend-entry.json").open("x") as entry:
        json.dump(dict(**formal.binding(release, batch_size, mode),
                       smoke_gate=gate), entry, indent=2)
    # A caller cannot accidentally select smoke by omitting the guard.
    os.fstat(lease_fd)
    import fcntl
    fcntl.flock(lease_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != uuid or not uuid.startswith("GPU-"):
        raise ValueError("guard must select the device by exact UUID")
    report = check(release, batch_size)
    if not report["gpu_smoke_ready"]:
        raise ValueError("deployment not smoke-ready: " + "; ".join(report["blockers"]))
    import optimus_lmdeploy_cli as cli
    import optimus_gemma_model_bridge as bridge
    import torch

    def device_receipt():
        if torch.cuda.device_count() != 1:
            raise ValueError("guarded run must see exactly one CUDA device")
        properties = torch.cuda.get_device_properties(0)
        actual_uuid = str(properties.uuid)
        if actual_uuid.lower().removeprefix("gpu-") != uuid.lower().removeprefix("gpu-"):
            raise ValueError(f"CUDA runtime selected unexpected UUID: {actual_uuid}")
        formal.write(run_dir / "device.json", {
            "expected_uuid": uuid, "actual_uuid": actual_uuid,
            "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
            "logical_device": 0, "name": properties.name,
            "physical_index": int(os.environ["OPTIMUS_SMOKE_PHYSICAL_GPU"]),
        })
    data = read_release(release)
    r = data["runtime"]
    events = []
    # CLI validates the physical-index permission, while CUDA uses UUID mapping.
    args = formal.cli_args(release, r, report, run_dir,
                           os.environ["OPTIMUS_SMOKE_PHYSICAL_GPU"], batch_size, mode=mode)
    if mode == "formal":
        return formal.execute_formal(
            cli, args, run_dir, formal.binding(release, batch_size, mode),
            (torch.cuda.OutOfMemoryError,), prepare=device_receipt,
        )
    device_receipt()
    try:
        stop_events = []
        with observe_packed(bridge.OptimusGemmaModelBridge, events), observe_stops(stop_events):
            rc = cli.main(args)
    finally:
        (run_dir / "stop-observation.json").write_text(json.dumps(stop_events))
        (run_dir / "packed-observation.json").write_text(json.dumps({
            "schema": "optimus-gemma-packed-observation-v1", "calls": events,
            "formal_result": False,
        }, indent=2))
    (run_dir / "smoke-entry.json").write_text(json.dumps({
        "output": str(cli.smoke_output_path(run_dir / "result.json").resolve()),
        "cli_exit_code": rc,
    }, indent=2))
    if rc:
        raise RuntimeError(f"native smoke CLI returned {rc}")
    return {"cli_exit_code": rc, "formal_result": False}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--release", type=Path, required=True)
    p.add_argument("--mode", choices=("check", "smoke", "formal"), default="check")
    p.add_argument("--batch-size", type=int, choices=formal.BATCH_SIZES, default=2)
    p.add_argument("--smoke-receipt", type=Path)
    p.add_argument("--report", type=Path)
    p.add_argument("--run-dir", type=Path)
    p.add_argument("--uuid")
    p.add_argument("--lease-fd", type=int)
    p.add_argument("--controlled-child", action="store_true", help=argparse.SUPPRESS)
    a = p.parse_args(argv)
    formal.matching_launcher(a.release, __file__)
    if not a.controlled_child:
        if a.mode != "check":
            p.error("GPU modes are available only through the handoff guard")
        r = read_release(a.release)["runtime"]
        command = [
            r["native_python"], "-B", str(HERE / Path(__file__).name),
            "--release", str(a.release.resolve()), "--mode", "check", "--controlled-child",
            "--batch-size", str(a.batch_size),
        ]
        if a.report:
            command += ["--report", str(a.report.absolute())]
        return subprocess.run(command, env=controlled_env(a.release),
                              cwd=r["native_root"], check=False).returncode
    try:
        if a.mode == "check":
            result = check(a.release, a.batch_size)
        else:
            if a.lease_fd is None or a.run_dir is None or a.uuid is None:
                p.error("guard lease, run directory and UUID required")
            result = smoke(a.release, a.run_dir, a.uuid, a.lease_fd,
                           mode=a.mode, batch_size=a.batch_size, smoke_receipt=a.smoke_receipt)
        rc = 0
    except Exception as error:
        result = {"deployment_ok": False, "gpu_smoke_ready": False,
                  "error": f"{type(error).__name__}: {error}"}
        rc = 1
    if a.report:
        a.report.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
