"""Model-specific native worker/cache dispatch for optimus_gemma_config.

Runtime injection only. No source edits, controller overrides, or CUDA graph
qualification. Non-Gemma configs delegate to the original native functions.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import functools
import inspect

import torch
from lmdeploy.pytorch.config import ModelConfig
from lmdeploy.pytorch.engine.cache_engine import CacheEngine as NativeCacheEngine
from lmdeploy.pytorch.engine.model_agent import BaseModelAgent

from optimus_gemma_config import (
    ARCH, BLOCK, GemmaConfigError, Policy, checkpoint_size, layer_specs, memory_plan,
)


@dataclass
class GemmaModelConfig(ModelConfig):
    gemma_layers: tuple = ()
    gemma_policy: Policy | None = None
    gemma_checkpoint_bytes: int = 0


def validate_cache(config, cache):
    policy = config.gemma_policy
    if config.dtype not in (torch.float16, torch.bfloat16):
        raise GemmaConfigError("Gemma worker qualifies only 16-bit model/KV storage")
    if (cache.block_size != policy.block_size
            or cache.max_batches != policy.max_batches
            or cache.num_gpu_blocks != policy.logical_blocks
            or cache.num_cpu_blocks != 0 or cache.quant_policy != 0
            or cache.enable_prefix_caching):
        raise GemmaConfigError("native cache config differs from fixed Gemma memory policy")
    if tuple(layer_specs(config.hf_config)) != config.gemma_layers:
        raise GemmaConfigError("HF overrides changed layer geometry after config construction")


def _install_gemma_checker_registry(max_batches: int | None = None):
    import optimus_gemma_config as config
    if config._INSTALLATION is None:
        from optimus_gemma_model_bridge import OptimusGemmaModelBridge
        receipt = config.install(adapter_class=OptimusGemmaModelBridge)
        # The CUDA checker child starts with no registry.  Rebuild the
        # controlled HF-ownership policy, not the Installation default.
        policy_kwargs = {"cache_owner": "hf"}
        if max_batches is not None:
            policy_kwargs["max_batches"] = int(max_batches)
        receipt.policy = config.Policy(**policy_kwargs)
    elif getattr(config._INSTALLATION.adapter_class, "optimus_kv_cache_owner", None) != "hf":
        raise config.GemmaConfigError("installed Gemma adapter does not own HF KV")


def gemma_engine_checker_spawn(checker):
    """Explicit module-level target for native CUDA checker spawn.

    A bound replacement of ``_handle_impl`` is not spawn-portable: pickle
    reconstructs it by ``getattr(checker, name)`` in a fresh child whose
    imported native class lacks that dynamic attribute.  Submitting this
    module function plus the explicit checker rebuilds the controlled Gemma
    registry first, then runs all original registered checks.
    """
    engine_config = getattr(checker, "engine_config", None)
    max_batches = getattr(engine_config, "max_batch_size", None)
    _install_gemma_checker_registry(max_batches)
    from lmdeploy.pytorch.check_env.base import BaseChecker
    BaseChecker.handle(checker)
    # EngineChecker does not retain model_path at top level; its required
    # ModelChecker does.  Find that explicit checker for the observed result.
    from lmdeploy.pytorch.check_env.model import ModelChecker

    model_checker = checker
    if not hasattr(model_checker, "trust_remote_code"):
        pending = [checker]
        model_checker = None
        while pending and model_checker is None:
            current = pending.pop()
            if isinstance(current, ModelChecker):
                model_checker = current
                continue
            pending.extend(getattr(current, "_required_checker", ()))
        if model_checker is None:
            raise RuntimeError("native EngineChecker has no registered ModelChecker")
    from lmdeploy.pytorch.config import ModelConfig
    from lmdeploy.pytorch.transformers import config_from_pretrained
    import optimus_gemma_config as config
    import os
    import sys
    hf_config = config_from_pretrained(
        model_checker.model_path,
        trust_remote_code=model_checker.trust_remote_code,
    )
    model_config = ModelConfig.from_hf_config(
        hf_config,
        model_path=model_checker.model_path,
        dtype=model_checker.dtype,
    )
    return {
        "pid": os.getpid(),
        "model_config_type": type(model_config).__module__ + "." + type(model_config).__name__,
        "hidden_size": model_config.hidden_size,
        "num_layers": model_config.num_layers,
        "vocab_size": model_config.vocab_size,
        "model_paradigm": model_config.model_paradigm,
        "dllm_mask_token": model_config.dllm_mask_token,
        "optimus_kv_cache_owner": model_config.gemma_policy.cache_owner,
        "policy_max_batches": model_config.gemma_policy.max_batches,
        "registry_adapter_mro": [
            cls.__name__ for cls in config._INSTALLATION.adapter_class.__mro__
        ],
        "packed_alias_in_child": (
            "lmdeploy.pytorch.models.packed_batch" in sys.modules
        ),
    }


def gemma_engine_checker_handle(checker):
    """Runtime replacement preserving native checks and spawn semantics.

    This preserves native spawn dispatch.  ``BaseChecker.handle`` in the child
    calls the real ``EngineChecker.check`` and all registered dependencies; no
    validation is duplicated here.
    """
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    from lmdeploy.pytorch import envs

    if not envs.enable_check_env:
        return
    device_type = checker.engine_config.device_type
    current = mp.current_process()
    if not current.daemon and device_type == "cuda":
        context = mp.get_context("spawn")
        with ProcessPoolExecutor(mp_context=context) as executor:
            try:
                return executor.submit(gemma_engine_checker_spawn, checker).result()
            except SystemExit:
                exit(1)
            except BaseException as exc:
                checker.log_and_exit(exc, mod_name="Engine")
    _install_gemma_checker_registry(checker.engine_config.max_batch_size)
    from lmdeploy.pytorch.check_env.base import BaseChecker
    return BaseChecker.handle(checker)


def kv_plan(config, *, device_bytes=None):
    return memory_plan(
        config.hf_config, config.gemma_policy,
        checkpoint_bytes=config.gemma_checkpoint_bytes,
        device_bytes=device_bytes, itemsize=config.dtype.itemsize,
    )


class GemmaCacheEngine(NativeCacheEngine):
    """Per-layer native KV buffers; bounded global block IDs, no envelope pool."""

    @classmethod
    def get_cache_block_size(cls, cache_config, model_config, world_size=1):
        if not isinstance(model_config, GemmaModelConfig):
            return NativeCacheEngine.get_cache_block_size(cache_config, model_config, world_size)
        validate_cache(model_config, cache_config)
        if world_size != 1:
            raise GemmaConfigError("Gemma adapter/cache is TP1 only")
        if model_config.gemma_policy.cache_owner == "hf":
            return 0
        return sum(
            row.bytes_per_token(model_config.dtype.itemsize) * cache_config.block_size
            for row in model_config.gemma_layers
        )

    @staticmethod
    def layer_caches(config, cache, num_blocks, device):
        validate_cache(config, cache)
        if config.gemma_policy.cache_owner == "hf":
            num_blocks = 0
        caches = []
        for row in config.gemma_layers:
            local = replace(
                config, num_key_value_heads=row.heads, head_dim=row.head_dim,
                k_head_dim=row.head_dim, v_head_dim=row.head_dim,
            )
            # Resolve the actual native backend layout, rather than assuming
            # that every supported backend uses the paged adapter's layout.
            k_desc = NativeCacheEngine.get_k_cache_desc(local, cache)
            v_desc = NativeCacheEngine.get_v_cache_desc(local, cache)
            expected = (cache.block_size, row.heads, row.head_dim)
            if tuple(k_desc.shape) != expected or tuple(v_desc.shape) != expected:
                raise GemmaConfigError(
                    "native backend KV layout is incompatible with preserved Gemma adapter"
                )
            caches.append((
                torch.empty((num_blocks, *k_desc.shape), device=device, dtype=k_desc.dtype),
                torch.empty((num_blocks, *v_desc.shape), device=device, dtype=v_desc.dtype),
            ))
        return caches

    def allocate_gpu_cache(self):
        if not isinstance(self.model_config, GemmaModelConfig):
            return super().allocate_gpu_cache()
        # CPU qualification sets only this private allocation device to meta.
        # Normal native CacheConfig has no such field and uses CUDA.
        device = getattr(self.cache_config, "_gemma_probe_device", "cuda")
        self.full_gpu_cache = torch.empty(0, dtype=torch.uint8, device=device)
        return self.layer_caches(
            self.model_config, self.cache_config, self.num_gpu_blocks, device,
        )

    def allocate_cpu_cache(self):
        if not isinstance(self.model_config, GemmaModelConfig):
            return super().allocate_cpu_cache()
        self.full_cpu_cache = torch.empty(0, dtype=torch.uint8)
        return self.layer_caches(self.model_config, self.cache_config, 0, "cpu")

    def _swap(self, src, dst, src_to_dst):
        if isinstance(self.model_config, GemmaModelConfig):
            raise GemmaConfigError("Gemma heterogeneous pools do not support native flat-pool swap")
        return super()._swap(src, dst, src_to_dst)

    def p2p_initialize(self, *args, **kwargs):
        if isinstance(self.model_config, GemmaModelConfig):
            raise GemmaConfigError("Gemma heterogeneous pools do not support native P/D migration")
        return super().p2p_initialize(*args, **kwargs)

    def p2p_connect(self, *args, **kwargs):
        if isinstance(self.model_config, GemmaModelConfig):
            raise GemmaConfigError("Gemma heterogeneous pools do not support native P/D migration")
        return super().p2p_connect(*args, **kwargs)

    async def migrate(self, *args, **kwargs):
        if isinstance(self.model_config, GemmaModelConfig):
            raise GemmaConfigError("Gemma heterogeneous pools do not support native P/D migration")
        return await super().migrate(*args, **kwargs)


class GemmaModelAgent(BaseModelAgent):
    def __init__(self, *args, **kwargs):
        bound = inspect.signature(BaseModelAgent.__init__).bind(self, *args, **kwargs)
        config = bound.arguments["model_config"]
        cache = bound.arguments["cache_config"]
        misc = bound.arguments["misc_config"]
        validate_cache(config, cache)
        if bound.arguments.get("adapters") is not None:
            raise GemmaConfigError("LoRA is not qualified for this adapter")
        if bound.arguments.get("specdecode_config") is not None:
            raise GemmaConfigError("speculative decoding is not qualified for this adapter")
        if misc.model_format or misc.hf_overrides or misc.custom_module_map:
            raise GemmaConfigError("format/HF/custom-map overrides require a separate qualification")
        if misc.dllm_config.block_length != BLOCK:
            raise GemmaConfigError("native DLLM block length must remain B256")
        if config.gemma_policy.cache_owner == "hf":
            from optimus_gemma_config import _INSTALLATION

            if getattr(_INSTALLATION.adapter_class, "optimus_kv_cache_owner", None) != "hf":
                raise GemmaConfigError(
                    "zero native KV requires adapter.optimus_kv_cache_owner='hf'; "
                    "the preserved paged adapter cannot consume empty native KV"
                )
        super().__init__(*args, **kwargs)

    def get_free_mem(self):
        """Reserve HF/conditioning memory before native Executor.update_configs."""
        free = super().get_free_mem()
        plan = kv_plan(self.model_config)
        if plan["additional_reservation_bytes"] > free:
            raise GemmaConfigError(
                "Gemma memory reservation exceeds observed post-weight free bytes: "
                f"need={plan['additional_reservation_bytes']} free={free}"
            )
        self.gemma_memory_plan = plan
        return free - (
            plan["hf_encoder_kv_reservation_bytes"]
            + plan["canvas_fp32_reservation_bytes"]
            + plan["workspace_reservation_bytes"]
        )


class Installation:
    def __init__(self, adapter_class):
        self.adapter_class = adapter_class
        self._policy = Policy()
        self._policy_bound = False
        self.saved = []
        self.builder = None
        self.map_written = False

    @property
    def policy(self):
        return self._policy

    @policy.setter
    def policy(self, value):
        if not isinstance(value, Policy):
            raise GemmaConfigError("installation requires a Gemma Policy")
        if self._policy_bound and value != self._policy:
            raise GemmaConfigError(
                "installation already bound to another policy; close and reinstall "
                "before constructing a different engine"
            )
        self._policy = value
        self._policy_bound = True

    def _replace(self, obj, key, value):
        old = getattr(obj, key)
        self.saved.append((obj, key, old, value))
        setattr(obj, key, value)

    def install(self):
        import lmdeploy.pytorch.engine.model_agent as agent
        import lmdeploy.pytorch.engine.executor.uni_executor as uni
        import lmdeploy.pytorch.engine.executor.base as executor_base
        import lmdeploy.pytorch.engine.engine_checker as engine_checker
        import lmdeploy.pytorch.models.module_map as maps
        from lmdeploy.pytorch.configurations import AutoModelConfigBuilder

        installation = self
        base = self.adapter_class

        class ConfiguredGemmaAdapter(base):
            def __init__(self, config, ctx_mgr, dtype=None, device=None, **kwargs):
                # The CPU checkpoint build also uses empty parameters. Buffers
                # remain real as implemented in the preserved adapter loader.
                kwargs["weight_init"] = "empty"
                super().__init__(config, ctx_mgr, dtype=dtype, device=device, **kwargs)

        ConfiguredGemmaAdapter.__module__ = __name__
        ConfiguredGemmaAdapter.__qualname__ = "ConfiguredGemmaAdapter"
        globals()["ConfiguredGemmaAdapter"] = ConfiguredGemmaAdapter

        class GemmaModelConfigBuilder(AutoModelConfigBuilder):
            @classmethod
            def condition(cls, hf_config):
                return getattr(hf_config, "model_type", None) == "diffusion_gemma"

            @classmethod
            def build(cls, hf_config, model_path=None, **kwargs):
                installation.policy = installation.policy
                if kwargs.get("tp", 1) != 1:
                    raise GemmaConfigError("full HF Gemma adapter supports TP1 only")
                if kwargs.get("is_draft_model", False):
                    raise GemmaConfigError("Gemma draft-model adaptation is not qualified")
                layers = layer_specs(hf_config)
                text = hf_config.text_config
                if installation.policy.max_session_tokens > text.max_position_embeddings:
                    raise GemmaConfigError("session capacity exceeds checkpoint position range")
                hf_config._attn_implementation = "sdpa"
                # Envelope only for common attention metadata; storage uses
                # gemma_layers, never this homogeneous maximum.
                return GemmaModelConfig(
                    hidden_size=text.hidden_size, num_layers=text.num_hidden_layers,
                    num_attention_heads=text.num_attention_heads,
                    num_key_value_heads=max(r.heads for r in layers),
                    head_dim=max(r.head_dim for r in layers),
                    k_head_dim=max(r.head_dim for r in layers),
                    v_head_dim=max(r.head_dim for r in layers),
                    bos_token_id=text.bos_token_id,
                    eos_token_id=list(hf_config.eos_token_id),
                    vocab_size=text.vocab_size, sliding_window=-1,
                    hf_config=hf_config, llm_config=text, model_paradigm="dllm",
                    dllm_block_length=BLOCK, dllm_mask_token=0,
                    gemma_layers=layers, gemma_policy=installation.policy,
                    gemma_checkpoint_bytes=checkpoint_size(model_path),
                )

        self.builder = GemmaModelConfigBuilder
        # Fail if another model-specific builder would take precedence.
        for builder in AutoModelConfigBuilder._sub_classes:
            if builder is not self.builder and "DiffusionGemma" in builder.__name__:
                raise GemmaConfigError("another DiffusionGemma config builder is registered")
        self.old_map = maps.CUSTOM_MODULE_MAP.get(ARCH)
        maps.CUSTOM_MODULE_MAP[ARCH] = f"{__name__}.ConfiguredGemmaAdapter"
        self.maps = maps
        self.map_written = True

        original = agent.build_model_agent
        signature = inspect.signature(original)

        @functools.wraps(original)
        def dispatch(*args, **kwargs):
            bound = signature.bind(*args, **kwargs)
            config = bound.arguments["model_config"]
            if not isinstance(config, GemmaModelConfig):
                if getattr(config.hf_config, "model_type", None) == "diffusion_gemma":
                    raise GemmaConfigError("Gemma builder selection was displaced by another registry")
                return original(*args, **kwargs)
            from lmdeploy.pytorch.devices import get_device_manager
            from lmdeploy.pytorch.distributed import get_dist_manager

            bound.apply_defaults()
            values = dict(bound.arguments)
            values["device_ctx"] = values["device_ctx"] or get_device_manager().current_context()
            values["dist_ctx"] = values["dist_ctx"] or get_dist_manager().current_context()
            if values["dist_ctx"].dist_config.world_size != 1:
                raise GemmaConfigError("Gemma worker dispatch supports only world_size=1")
            return GemmaModelAgent(**values)

        self._replace(agent, "build_model_agent", dispatch)
        self._replace(uni, "build_model_agent", dispatch)
        self._replace(agent, "CacheEngine", GemmaCacheEngine)
        self._replace(executor_base, "CacheEngine", GemmaCacheEngine)
        self._replace(
            engine_checker.EngineChecker,
            "handle",
            gemma_engine_checker_handle,
        )

    def close(self):
        from lmdeploy.pytorch.configurations import AutoModelConfigBuilder
        import optimus_gemma_config as config_module

        for obj, key, old, installed in self.saved:
            if getattr(obj, key) is not installed:
                raise GemmaConfigError(f"registry ownership changed for {key}; refusing to overwrite it")
        if self.map_written and self.maps.CUSTOM_MODULE_MAP.get(ARCH) != (
            f"{__name__}.ConfiguredGemmaAdapter"
        ):
            raise GemmaConfigError("model-map ownership changed; refusing to overwrite it")
        for obj, key, old, installed in reversed(self.saved):
            setattr(obj, key, old)
        self.saved.clear()
        if self.map_written:
            if self.old_map is None:
                self.maps.CUSTOM_MODULE_MAP.pop(ARCH, None)
            else:
                self.maps.CUSTOM_MODULE_MAP[ARCH] = self.old_map
            self.map_written = False
        if self.builder in AutoModelConfigBuilder._sub_classes:
            AutoModelConfigBuilder._sub_classes.remove(self.builder)
        if config_module._INSTALLATION is self:
            config_module._INSTALLATION = None
