"""No-GPU tests of real native config/executor/worker and meta cache allocation.

The CPU construction check runs the real UniExecutor constructor, native
BaseModelAgent.__init__/build_model/build_cache_engine and registry resolution.
Only CUDA resources are substituted: three CPU streams, a never-used event,
meta allocations for KV/state pools, explicit CPU model device/empty weights,
and an explicit simulated post-weight memory capacity for update_configs.
This proves model selection, construction and reservation wiring, NOT CUDA
execution or an actual full checkpoint weight transfer.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack, contextmanager
from dataclasses import replace
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import pickle
import struct
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch
from transformers import AutoConfig

import optimus_gemma_config as config

CHECKPOINT = None
ADAPTER_FILE = None
NATIVE_SOURCE = None
LAST_BUILD = None

CONTROLS = (
    "sequence.py", "unmasking.py", "engine.py", "model_agent.py",
    "model_inputs.py", "sampling.py",
)


def audit_logging():
    """Keep JSON on stdout; route the real native logger to stderr for CLIs."""
    import logging
    from lmdeploy.utils import get_logger

    for handler in get_logger("lmdeploy").handlers:
        if isinstance(handler, logging.StreamHandler):
            handler.setStream(sys.stderr)


def control_hashes(source):
    root = Path(source) / "engine/lmdeploy/pytorch/strategies/dllm"
    return {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in CONTROLS}


def check_headers(checkpoint, state, index):
    """Check the actual worker model's shapes against all real shard headers."""
    weight_map = index["weight_map"]
    seen = set()
    hashes = {}
    total_bytes = 0
    for shard in sorted(set(weight_map.values())):
        path = (Path(checkpoint) / shard).resolve()
        if path.parent != Path(checkpoint).resolve():
            raise config.GemmaConfigError("shard path escapes checkpoint directory")
        with path.open("rb") as handle:
            prefix = handle.read(8)
            size = struct.unpack("<Q", prefix)[0]
            if size > 64 * 1024 * 1024:
                raise config.GemmaConfigError("invalid safetensors header size")
            raw = handle.read(size)
        hashes[shard] = hashlib.sha256(prefix + raw).hexdigest()
        for name, meta in json.loads(raw).items():
            if name == "__metadata__":
                continue
            assert name not in seen and weight_map[name] == shard
            assert tuple(meta["shape"]) == tuple(state[name].shape)
            assert meta["dtype"] == "BF16"
            start, end = meta["data_offsets"]
            assert 0 <= start <= end and 8 + size + end <= path.stat().st_size
            total_bytes += end - start
            seen.add(name)
    assert seen == set(weight_map)
    assert total_bytes == index["metadata"]["total_size"]
    return {
        "shards": len(hashes), "keys": len(seen), "tensor_bytes": total_bytes,
        "all_shapes_match_actual_worker": True, "tensor_payloads_read": False,
        "shard_header_sha256": hashes,
        "index_sha256": hashlib.sha256(
            (Path(checkpoint) / "model.safetensors.index.json").read_bytes()
        ).hexdigest(),
    }


@contextmanager
def cpu_resources():
    """Explicit CPU-only boundary; accidental CUDA allocations fail the test."""
    calls = Counter()
    cpu_stream = torch.Stream

    class CPUStreamResource:
        # All torch CPU streams have ID zero. Preserve separate resource
        # identities for CacheEngine's "cache stream != current stream" check.
        def __init__(self):
            self.cpu_stream = cpu_stream(device="cpu")

    def stream(*args, **kwargs):
        calls["cpu_stream_substitutions"] += 1
        return CPUStreamResource()

    class NeverUsedEvent:
        def __init__(self, *args, **kwargs):
            calls["event_substitutions"] += 1

        def record(self, *args, **kwargs):
            raise AssertionError("CPU build must not execute native async GPU work")

    def forbidden(*args, **kwargs):
        raise AssertionError("CUDA execution is forbidden in this qualification")

    def guard_allocator(original):
        def allocate(*args, **kwargs):
            device = kwargs.get("device")
            if device is not None and torch.device(device).type == "cuda":
                raise AssertionError("unexpected CUDA tensor allocation")
            return original(*args, **kwargs)
        return allocate

    with ExitStack() as stack:
        for name in ("empty", "zeros", "ones", "full", "tensor"):
            stack.enter_context(patch.object(torch, name, guard_allocator(getattr(torch, name))))
        stack.enter_context(patch.object(torch.cuda, "Stream", stream))
        stack.enter_context(patch.object(torch.cuda, "Event", NeverUsedEvent))
        stack.enter_context(patch.object(torch.cuda, "current_stream", lambda *a, **k: None))
        for name in ("init", "set_device", "synchronize", "mem_get_info"):
            stack.enter_context(patch.object(torch.cuda, name, forbidden))
        yield calls


def cpu_checkpoint_build(checkpoint, adapter_file, native_source, policy, device_bytes):
    if config._INSTALLATION is not None:
        raise config.GemmaConfigError(
            "CPU audit requires a fresh process/installation; caller registry is preserved"
        )
    from lmdeploy.pytorch.config import ModelConfig
    from lmdeploy.pytorch.models.patch import _get_model_class, _get_module_map
    from lmdeploy.pytorch.engine.model_agent import BaseModelAgent
    from lmdeploy.pytorch.engine.cache_engine import StateCacheEngine

    before = control_hashes(native_source)
    original_adapter_sha = hashlib.sha256(Path(adapter_file).read_bytes()).hexdigest()
    installation = config.install(adapter_file=adapter_file)
    try:
        installation.policy = policy
        real_cfg = ModelConfig.from_pretrained(str(checkpoint), dtype="auto")
        plan = config.memory_plan(
            real_cfg.hf_config, policy,
            checkpoint_bytes=config.checkpoint_size(checkpoint), device_bytes=device_bytes,
        )
        # A small device budget should be returned as a rejected reservation;
        # do not proceed with construction if even the arithmetic cannot fit.
        if not plan["fits_reservation"]:
            raise config.GemmaConfigError("CPU memory reservation rejects this batch/device budget")
        post_weight_free = device_bytes - plan["checkpoint_tensor_bytes"]
        state_allocate = StateCacheEngine.allocate_caches
        with cpu_resources() as resources:
            executor = config.build_executor(checkpoint, policy, adapter_file=adapter_file)
            worker = executor.model_agent
            # The native constructor itself ran; only its build target and
            # weight-population switch are changed for this CPU/meta audit.
            worker.device = torch.device("cpu")
            worker.misc_config.empty_init = True
            executor.build_model()
            with patch.object(BaseModelAgent, "get_free_mem", return_value=post_weight_free):
                executor.update_configs()
            executor.cache_config._gemma_probe_device = "meta"
            with patch.object(
                StateCacheEngine, "allocate_caches",
                side_effect=lambda num_caches, state_shapes, device:
                    state_allocate(num_caches, state_shapes, device="meta"),
            ):
                executor.build_cache_engine()
            model = worker.patched_model
            buffers = list(model.model.buffers())
            state = model.model.state_dict(keep_vars=True)
            index = json.loads((Path(checkpoint) / "model.safetensors.index.json").read_text())
            headers = check_headers(checkpoint, state, index)
            names = set(index["weight_map"])
            groups = model._weight_groups
            uncovered = [v for v in groups.values() if not set(v) & names]
            actual_class = _get_model_class(real_cfg.hf_config, _get_module_map())
            cache = worker.cache_engine
            layer_shapes = [
                [list(k.shape), list(v.shape)] for k, v in cache.gpu_cache
            ]
            cache_bytes = sum(
                tensor.numel() * tensor.element_size()
                for pair in cache.gpu_cache for tensor in pair
            )
            assert cache_bytes == plan["native_physical_kv_bytes"]
            assert executor.cache_config.num_gpu_blocks == policy.logical_blocks
            assert not uncovered
            assert all(parameter.is_meta for parameter in model.parameters())
            assert all(not value.is_meta for value in buffers)
            assert actual_class is type(model)
            # Prove config identity/geometry survive worker serialization.
            restored = pickle.loads(pickle.dumps(real_cfg))
            assert restored.gemma_layers == real_cfg.gemma_layers
            report = {
                "schema": "optimus-gemma-config-cpu-build-v1",
                "actual_types": {
                    "executor": type(executor).__module__ + "." + type(executor).__name__,
                    "worker": type(worker).__module__ + "." + type(worker).__name__,
                    "model_config": type(real_cfg).__module__ + "." + type(real_cfg).__name__,
                    "model": type(model).__module__ + "." + type(model).__name__,
                    "hf_model": type(model.model).__module__ + "." + type(model.model).__name__,
                    "cache_engine": type(cache).__module__ + "." + type(cache).__name__,
                    "strategy": type(worker.strategy_factory).__module__ + "." + type(worker.strategy_factory).__name__,
                },
                "native_config": {
                    name: getattr(real_cfg, name) for name in
                    ("hidden_size", "num_layers", "num_attention_heads", "num_key_value_heads",
                     "head_dim", "sliding_window", "model_paradigm", "dllm_mask_token",
                     "dllm_block_length", "bos_token_id", "eos_token_id", "vocab_size")
                },
                "dtype": str(real_cfg.dtype),
                "layer_types": dict(Counter(r.kind for r in real_cfg.gemma_layers)),
                "layer_cache_shapes": layer_shapes,
                "weight_state_names": len(state), "checkpoint_index_keys": len(names),
                "checkpoint_headers": headers,
                "independent_tensor_groups": len(groups), "uncovered_tensor_groups": len(uncovered),
                "meta_parameter_count": len(list(model.parameters())),
                "parameters_materialized": False,
                "weights_transferred": False,
                "nonpersistent_buffers_preserved": True,
                "memory_plan": plan,
                "engine_num_gpu_blocks_after_update": executor.cache_config.num_gpu_blocks,
                "allocated_native_cache_meta_bytes": cache_bytes,
                "resource_substitutions": dict(resources),
                "gpu_free_memory_measured": False,
                "cuda_initialized": torch.cuda.is_initialized(),
                "formal_timing_qualified": False,
                "adapter_sha256": original_adapter_sha,
            }
        after = control_hashes(native_source)
        report["controller_source_sha256"] = after
        report["controller_sources_unchanged"] = before == after
        report["adapter_source_unchanged"] = (
            original_adapter_sha == hashlib.sha256(Path(adapter_file).read_bytes()).hexdigest()
        )
        report["ok"] = bool(
            before == after and report["adapter_source_unchanged"]
            and not report["cuda_initialized"]
        )
        return report
    finally:
        installation.close()


class ConfigTests(unittest.TestCase):
    def setUp(self):
        if CHECKPOINT is None:
            self.skipTest("run the dedicated CPU CLI with checkpoint/source arguments")

    def tearDown(self):
        if config._INSTALLATION is not None:
            config._INSTALLATION.close()

    def hf(self):
        return AutoConfig.from_pretrained(CHECKPOINT, local_files_only=True)

    def install(self, policy=None, adapter_class=None):
        receipt = config.install(adapter_file=ADAPTER_FILE, adapter_class=adapter_class)
        if policy is not None:
            receipt.policy = policy
        return receipt

    def test_real_checkpoint_worker_build(self):
        global LAST_BUILD
        LAST_BUILD = cpu_checkpoint_build(
            CHECKPOINT, ADAPTER_FILE, NATIVE_SOURCE, config.Policy(), 80 * config.GiB,
        )
        self.assertTrue(LAST_BUILD["ok"])
        self.assertEqual(LAST_BUILD["meta_parameter_count"], 985)
        self.assertEqual(LAST_BUILD["checkpoint_index_keys"], 1047)

    def test_actual_model_config_and_layer_shapes(self):
        self.install()
        from lmdeploy.pytorch.config import ModelConfig
        from lmdeploy.pytorch.engine.config_builder import ConfigBuilder
        from optimus_gemma_config_worker import GemmaCacheEngine, GemmaModelConfig

        native = ModelConfig.from_pretrained(str(CHECKPOINT))
        self.assertIsInstance(native, GemmaModelConfig)
        self.assertEqual((native.hidden_size, native.num_layers, native.vocab_size), (2816, 30, 262144))
        self.assertEqual(native.llm_config.model_type, "diffusion_gemma_text")
        self.assertEqual(native.hf_config.model_type, "diffusion_gemma")
        cfg = ConfigBuilder.build_cache_config(config.engine_config(config.Policy()))
        caches = GemmaCacheEngine.layer_caches(native, cfg, cfg.num_gpu_blocks, "meta")
        self.assertEqual(tuple(caches[0][0].shape[1:]), (32, 8, 256))
        self.assertEqual(tuple(caches[5][0].shape[1:]), (32, 2, 512))
        self.assertEqual(GemmaCacheEngine.get_cache_block_size(cfg, native), 7_208_960)
        self.assertEqual(
            sum(t.numel() * t.element_size() for pair in caches for t in pair),
            7_208_960 * cfg.num_gpu_blocks,
        )

    def test_model_checker_without_config_install_reproduces_native_failure(self):
        self.assertIsNone(config._INSTALLATION)
        from lmdeploy.pytorch.check_env.model import ModelChecker
        from lmdeploy.pytorch.config import ModelConfig

        hf = self.hf()
        with self.assertRaisesRegex(
            AttributeError,
            "'DiffusionGemmaConfig' object has no attribute 'hidden_size'",
        ):
            ModelConfig.from_hf_config(hf, model_path=str(CHECKPOINT), dtype="auto")
        checker = ModelChecker(
            model_path=str(CHECKPOINT),
            trust_remote_code=True,
            dtype="auto",
            device_type="cpu",
        )
        self.assertEqual(checker.check_config("5.12.0").model_type, "diffusion_gemma")

    def test_real_cpu_model_checker_uses_spawn_safe_gemma_builder(self):
        self.install()
        import optimus_gemma_config_worker as worker
        import lmdeploy.pytorch.engine.engine_checker as engine_checker
        from lmdeploy.pytorch.check_env.model import ModelChecker
        from lmdeploy.pytorch.config import ModelConfig
        from optimus_gemma_config_worker import GemmaModelConfig

        self.assertIs(
            engine_checker.EngineChecker.handle,
            worker.gemma_engine_checker_handle,
        )
        checker = ModelChecker(
            model_path=str(CHECKPOINT),
            trust_remote_code=True,
            dtype="auto",
            device_type="cpu",
        )
        # Real checker body: transformers config, version compatibility, and
        # ModelConfig.from_hf_config/check_dtype.  No CUDA is entered.
        checker.check()
        native = ModelConfig.from_pretrained(str(CHECKPOINT), dtype="auto")
        self.assertIsInstance(native, GemmaModelConfig)
        self.assertEqual(native.hidden_size, 2816)
        self.assertEqual(native.model_paradigm, "dllm")
        self.assertEqual(native.dllm_mask_token, 0)
        self.assertFalse(torch.cuda.is_initialized())

    def test_real_spawned_engine_checker_rebuilds_registry_and_policy(self):
        self.install()
        import multiprocessing as mp
        import os
        from concurrent.futures import ProcessPoolExecutor
        import optimus_gemma_config_worker as worker
        import lmdeploy.pytorch.engine.engine_checker as engine_checker
        from lmdeploy.pytorch.check_env.model import ModelChecker

        # Production dispatch submits this module-level function plus the
        # explicit EngineChecker; no dynamically assigned bound method crosses
        # spawn.
        self.assertIs(
            engine_checker.EngineChecker.handle,
            worker.gemma_engine_checker_handle,
        )
        policy = config.Policy(
            max_batches=7,
            cache_owner="hf",
        )
        engine_cfg = config.engine_config(
            policy,
        )
        parent_checker = engine_checker.EngineChecker(
            model_path=str(CHECKPOINT),
            engine_config=engine_cfg,
            trust_remote_code=True,
        )
        # A CPU-only spawned regression does not need Triton/CUDA or native
        # distribution checks.  Keep the real EngineChecker type and its real
        # check(), but attach only its real ModelChecker dependency.
        from lmdeploy.pytorch.check_env.model import ModelChecker

        model_dependency = ModelChecker(
            model_path=str(CHECKPOINT),
            trust_remote_code=True,
            dtype="auto",
            device_type="cpu",
        )
        parent_checker._required_checker[:] = [model_dependency]
        self.assertIs(type(parent_checker), engine_checker.EngineChecker)
        self.assertEqual(
            [type(item) for item in parent_checker._required_checker],
            [ModelChecker],
        )
        self.assertEqual(
            parent_checker.engine_config.max_batch_size,
            policy.max_batches,
        )
        parent_pid = os.getpid()
        context = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=1, mp_context=context) as executor:
            future = executor.submit(
                worker.gemma_engine_checker_spawn,
                parent_checker,
            )
            observed = future.result(timeout=120)
        self.assertNotEqual(observed["pid"], parent_pid)
        self.assertEqual(
            observed["model_config_type"],
            "optimus_gemma_config_worker.GemmaModelConfig",
        )
        self.assertEqual(observed["hidden_size"], 2816)
        self.assertEqual(observed["num_layers"], 30)
        self.assertEqual(observed["vocab_size"], 262144)
        self.assertEqual(observed["model_paradigm"], "dllm")
        self.assertEqual(observed["dllm_mask_token"], 0)
        self.assertEqual(observed["optimus_kv_cache_owner"], "hf")
        self.assertEqual(observed["policy_max_batches"], 7)
        self.assertIn("OptimusGemmaModelBridge", observed["registry_adapter_mro"])
        self.assertFalse(observed["packed_alias_in_child"])
        self.assertFalse(torch.cuda.is_initialized())

    def test_registry_idempotent_and_restored(self):
        from lmdeploy.pytorch.configurations import AutoModelConfigBuilder
        from lmdeploy.pytorch.models.module_map import CUSTOM_MODULE_MAP
        from lmdeploy.pytorch.engine import model_agent

        before = list(AutoModelConfigBuilder._sub_classes)
        old_map = dict(CUSTOM_MODULE_MAP)
        old_factory = model_agent.build_model_agent
        receipt = self.install()
        self.assertIs(receipt, self.install())
        receipt.close()
        self.assertEqual(before, AutoModelConfigBuilder._sub_classes)
        self.assertEqual(old_map, CUSTOM_MODULE_MAP)
        self.assertIs(old_factory, model_agent.build_model_agent)

    def test_failed_registration_rolls_back_its_builder(self):
        from lmdeploy.pytorch.configurations import AutoModelConfigBuilder
        from lmdeploy.pytorch.models.module_map import CUSTOM_MODULE_MAP

        class DiffusionGemmaConflictingBuilder(AutoModelConfigBuilder):
            @classmethod
            def condition(cls, cfg):
                return False

        before = list(AutoModelConfigBuilder._sub_classes)
        maps = dict(CUSTOM_MODULE_MAP)
        try:
            with self.assertRaisesRegex(config.GemmaConfigError, "another DiffusionGemma"):
                self.install()
            self.assertIsNone(config._INSTALLATION)
            self.assertEqual(before, AutoModelConfigBuilder._sub_classes)
            self.assertEqual(maps, CUSTOM_MODULE_MAP)
        finally:
            AutoModelConfigBuilder._sub_classes.remove(DiffusionGemmaConflictingBuilder)

    def test_distinct_engine_policies_cannot_overlap(self):
        receipt = self.install()
        first = config.Policy()
        cfg = config.engine_config(first)
        # Same cache geometry, different reservation: previously silently
        # replaced the first engine's budget.
        second = replace(first, workspace_bytes=first.workspace_bytes + config.GiB)
        with self.assertRaisesRegex(config.GemmaConfigError, "another policy"):
            config.engine_config(second)
        self.assertEqual(receipt.policy, first)
        self.assertEqual(cfg.num_gpu_blocks, first.logical_blocks)

    def test_stale_receipt_cannot_clear_new_installation(self):
        first = self.install()
        first.close()
        second = self.install()
        first.close()
        self.assertIs(config._INSTALLATION, second)
        self.assertIs(config.install(adapter_file=ADAPTER_FILE), second)

    def test_cpu_audit_preserves_callers_installation(self):
        receipt = self.install()
        policy = config.Policy()
        config.engine_config(policy)
        with self.assertRaisesRegex(config.GemmaConfigError, "fresh process/installation"):
            cpu_checkpoint_build(
                CHECKPOINT, ADAPTER_FILE, NATIVE_SOURCE, policy, 80 * config.GiB,
            )
        self.assertIs(config._INSTALLATION, receipt)
        self.assertEqual(receipt.policy, policy)

    def test_non_gemma_builder_is_unchanged(self):
        self.install()
        from transformers import LlamaConfig
        from lmdeploy.pytorch.config import ModelConfig
        from optimus_gemma_config_worker import GemmaModelConfig

        result = ModelConfig.from_hf_config(LlamaConfig(
            hidden_size=64, intermediate_size=128, num_attention_heads=4,
            num_key_value_heads=2, num_hidden_layers=2,
            architectures=["LlamaForCausalLM"],
        ))
        self.assertNotIsInstance(result, GemmaModelConfig)
        self.assertEqual(result.num_layers, 2)

    def test_hf_mode_zero_native_pool_but_requires_real_ownership(self):
        policy = replace(config.Policy(), cache_owner="hf")
        self.install(policy)
        from lmdeploy.pytorch.config import ModelConfig
        from lmdeploy.pytorch.engine.config_builder import ConfigBuilder
        from optimus_gemma_config_worker import GemmaCacheEngine

        native = ModelConfig.from_pretrained(str(CHECKPOINT))
        cache = ConfigBuilder.build_cache_config(config.engine_config(policy))
        self.assertEqual(GemmaCacheEngine.get_cache_block_size(cache, native), 0)
        buffers = GemmaCacheEngine.layer_caches(native, cache, cache.num_gpu_blocks, "meta")
        self.assertEqual(sum(t.numel() for pair in buffers for t in pair), 0)
        with cpu_resources() as calls:
            with self.assertRaisesRegex(config.GemmaConfigError, "optimus_kv_cache_owner"):
                config.build_executor(CHECKPOINT, policy, adapter_file=ADAPTER_FILE)
        self.assertEqual(calls["cpu_stream_substitutions"], 0)

    def test_memory_plan_rejects_bs64_and_preserves_sliding_bound(self):
        hf = self.hf()
        size = config.checkpoint_size(CHECKPOINT)
        plan = config.memory_plan(
            hf, config.Policy(max_batches=64), checkpoint_bytes=size,
            device_bytes=80 * config.GiB,
        )
        self.assertFalse(plan["fits_reservation"])
        self.assertEqual(plan["canvas_fp32_reservation_bytes"], 32 * config.GiB)
        hf_plan = config.memory_plan(
            hf, config.Policy(cache_owner="hf", max_session_tokens=4096),
            checkpoint_bytes=size,
        )
        layers = config.layer_specs(hf)
        self.assertEqual(layers[0].retained_history, 1023)
        self.assertIsNone(layers[5].retained_history)
        self.assertGreater(hf_plan["hf_encoder_kv_reservation_bytes"], 0)
        self.assertEqual(hf_plan["native_physical_kv_bytes"], 0)

    def test_engine_auto_growth_and_tp_are_rejected(self):
        self.install()
        from lmdeploy.pytorch.config import ModelConfig
        from lmdeploy.pytorch.configurations import AutoModelConfigBuilder
        from lmdeploy.pytorch.engine.config_builder import ConfigBuilder
        from optimus_gemma_config_worker import GemmaCacheEngine

        native = ModelConfig.from_pretrained(str(CHECKPOINT))
        cache = ConfigBuilder.build_cache_config(config.engine_config(config.Policy()))
        cache.num_gpu_blocks = 0
        with self.assertRaisesRegex(config.GemmaConfigError, "fixed Gemma memory policy"):
            GemmaCacheEngine.get_cache_block_size(cache, native)
        with self.assertRaisesRegex(config.GemmaConfigError, "TP1"):
            AutoModelConfigBuilder.build(self.hf(), str(CHECKPOINT), tp=2)
        with self.assertRaisesRegex(config.GemmaConfigError, "conflicts"):
            config.engine_config(config.Policy(), num_gpu_blocks=0)
        with self.assertRaisesRegex(config.GemmaConfigError, "conflicts"):
            config.engine_config(config.Policy(), enable_mp_engine=True)

    def test_reservation_guard_rejects_before_cache_allocation(self):
        self.install()
        from lmdeploy.pytorch.config import ModelConfig
        from lmdeploy.pytorch.engine.model_agent import BaseModelAgent
        from optimus_gemma_config_worker import GemmaModelAgent, kv_plan

        native = ModelConfig.from_pretrained(str(CHECKPOINT))
        worker = object.__new__(GemmaModelAgent)
        worker.model_config = native
        required = kv_plan(native)["additional_reservation_bytes"]
        with patch.object(BaseModelAgent, "get_free_mem", return_value=required - 1):
            with self.assertRaisesRegex(config.GemmaConfigError, "post-weight free bytes"):
                worker.get_free_mem()
        with patch.object(BaseModelAgent, "get_free_mem", return_value=required):
            remaining = worker.get_free_mem()
        plan = kv_plan(native)
        self.assertEqual(
            remaining,
            plan["native_physical_kv_bytes"] + plan["native_prefill_runtime_estimate_bytes"],
        )

    def test_gemma_swap_and_migration_are_rejected(self):
        self.install()
        from lmdeploy.pytorch.config import ModelConfig
        from optimus_gemma_config_worker import GemmaCacheEngine

        # Isolate these guard methods; no cache constructor/GPU is needed.
        cache = object.__new__(GemmaCacheEngine)
        cache.model_config = ModelConfig.from_pretrained(str(CHECKPOINT))
        with self.assertRaisesRegex(config.GemmaConfigError, "flat-pool swap"):
            cache._swap([], [], {0: 1})
        with self.assertRaisesRegex(config.GemmaConfigError, "P/D migration"):
            cache.p2p_initialize(None)


def main(argv=None):
    global CHECKPOINT, ADAPTER_FILE, NATIVE_SOURCE
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--adapter-file", type=Path, required=True)
    parser.add_argument("--native-source", type=Path, required=True)
    args = parser.parse_args(argv)
    CHECKPOINT, ADAPTER_FILE, NATIVE_SOURCE = args.checkpoint, args.adapter_file, args.native_source
    audit_logging()
    result = unittest.TextTestRunner(verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(ConfigTests)
    )
    report = LAST_BUILD or {}
    report.update(
        tests_run=result.testsRun, tests_ok=result.wasSuccessful(),
        cuda_initialized=torch.cuda.is_initialized(),
    )
    report["ok"] = report.get("ok", False) and result.wasSuccessful() and not torch.cuda.is_initialized()
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
