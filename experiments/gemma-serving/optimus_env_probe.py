"""CPU-only interface probe: does the Gemma adapter load on native LMDeploy?

Run this under *each* candidate environment.  It never touches the GPU, never
imports the model weights, and reports every step separately so the actual
interface conflict is visible rather than guessed.

Steps (each independently reported):
  versions      torch / transformers / lmdeploy
  native_import lmdeploy.pytorch.model_inputs (StepContext) + models package
  hf_class      transformers.DiffusionGemmaForBlockDiffusion availability
  hf_tiny       build a tiny DiffusionGemmaConfig + instantiate the HF model
  adapter       import the adapter module from the native models package
  adapter_tiny  instantiate DiffusionGemmaForBlockDiffusion(config, ctx_mgr)
  register      the model is reachable through module_map

Exit code 0 when the adapter can be imported *and* instantiated on CPU.
"""
from __future__ import annotations

import json
import sys
import traceback
from types import SimpleNamespace

STEPS: list[dict] = []


def step(name, fn):
    try:
        value = fn()
        STEPS.append({"step": name, "ok": True, "detail": value})
        return value
    except Exception as exc:  # noqa: BLE001 - the point is to record anything
        STEPS.append(
            {
                "step": name,
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
                "trace": traceback.format_exc(limit=3).splitlines()[-3:],
            }
        )
        return None


def versions():
    import torch
    import transformers

    info = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "transformers": transformers.__version__,
    }
    try:
        import lmdeploy

        info["lmdeploy"] = getattr(lmdeploy, "__version__", "unknown")
    except Exception as exc:  # noqa: BLE001
        info["lmdeploy"] = f"import failed: {type(exc).__name__}: {exc}"
    try:
        import transformers.models.diffusion_gemma  # noqa: F401

        info["diffusion_gemma_module"] = True
    except Exception as exc:  # noqa: BLE001
        info["diffusion_gemma_module"] = f"{type(exc).__name__}: {exc}"
    return info


def native_import():
    from lmdeploy.pytorch.model_inputs import StepContext, StepContextManager

    return {
        "StepContext": StepContext.__name__,
        "StepContextManager": StepContextManager.__name__,
        # StepContext fields the adapter depends on
        "fields": [f for f in ("q_seqlens", "q_start_loc", "block_offsets",
                               "history_lengths", "position_ids", "input_ids",
                               "attn_metadata") if hasattr(StepContext, f)],
    }


def deep_import():
    """Import the pieces the real run needs, one by one."""
    results = {}
    for name in (
        "lmdeploy.pytorch.model_inputs",
        "lmdeploy.pytorch.models.module_map",
        "lmdeploy.pytorch.strategies.dllm.sequence",
        "lmdeploy.pytorch.strategies.dllm.unmasking",
        "lmdeploy.pytorch.engine",
    ):
        try:
            __import__(name)
            results[name] = "ok"
        except Exception as exc:  # noqa: BLE001
            results[name] = f"{type(exc).__name__}: {exc}"
    return results


def hf_class():
    from transformers import DiffusionGemmaForBlockDiffusion

    return DiffusionGemmaForBlockDiffusion.__name__


def tiny_config():
    from transformers import DiffusionGemmaConfig

    cfg = DiffusionGemmaConfig(
        canvas_length=256,
        text_config=dict(
            vocab_size=64,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_experts=4,
            top_k_experts=2,
            moe_intermediate_size=8,
            num_attention_heads=2,
            num_key_value_heads=1,
            num_global_key_value_heads=1,
            head_dim=8,
            global_head_dim=8,
            sliding_window=12,
            layer_types=["sliding_attention", "full_attention"],
        ),
        vision_config=dict(
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=8,
        ),
    )
    cfg._attn_implementation = "sdpa"
    return cfg


def hf_tiny():
    from transformers import DiffusionGemmaForBlockDiffusion

    model = DiffusionGemmaForBlockDiffusion(tiny_config())
    return {"params": sum(p.numel() for p in model.parameters())}


def adapter_module():
    from lmdeploy.pytorch.models import diffusion_gemma

    return {
        "module": diffusion_gemma.__file__,
        "block_length": diffusion_gemma.BLOCK_LENGTH,
        "ibs_q_tiers": list(diffusion_gemma.IBS_Q_TIERS),
    }


def adapter_tiny():
    from lmdeploy.pytorch.models.diffusion_gemma import (
        DiffusionGemmaForBlockDiffusion as Adapter,
    )

    ctx_mgr = SimpleNamespace(
        build_ctx=SimpleNamespace(dllm_config=SimpleNamespace(block_length=256))
    )
    model = Adapter(tiny_config(), ctx_mgr, dtype=None, device="cpu")
    return {
        "params": sum(p.numel() for p in model.parameters()),
        "ibs_q_tiers": list(model.ibs_q_tiers),
        "has_last_packed_stats": hasattr(model, "last_packed_stats"),
    }


def register():
    from lmdeploy.pytorch.models.module_map import MODULE_MAP

    return {
        "module_map_keys": [
            key for key in MODULE_MAP if "DiffusionGemma" in key
        ],
        "target": MODULE_MAP.get("DiffusionGemmaForBlockDiffusion"),
    }


def main() -> int:
    step("versions", versions)
    step("native_import", native_import)
    step("deep_import", deep_import)
    step("hf_class", hf_class)
    step("hf_tiny", hf_tiny)
    step("adapter_module", adapter_module)
    step("adapter_tiny", adapter_tiny)
    step("register", register)

    by_name = {entry["step"]: entry for entry in STEPS}
    ok = bool(
        by_name.get("adapter_module", {}).get("ok")
        and by_name.get("adapter_tiny", {}).get("ok")
    )
    print(
        json.dumps(
            {
                "schema": "optimus-env-probe-v1",
                "python_executable": sys.executable,
                "gpu_used": False,
                "steps": STEPS,
                "adapter_ready_cpu": ok,
            },
            indent=1,
            sort_keys=True,
        )
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
