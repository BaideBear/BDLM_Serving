"""Non-GPU import/config check for the DiffusionGemma native Optimus adapter.

Run with the native venv and ``CUDA_VISIBLE_DEVICES=""``.  It imports the
independent clean-source clone, verifies module registration and Q tiers, and
checks that native selection/scheduler/unmask/EOS files are byte-identical to
the clean source.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path


os.environ["CUDA_VISIBLE_DEVICES"] = ""


CONTROL_SHA256 = {
    "sequence.py": "99c80047d517113579e04fd57443471a759a738dc30b206ba1342e0d4f9b3da2",
    "unmasking.py": "bbc3c3328e5497aa08aed6e04150ab0383f95dc06b4ff570a69adaed4a769746",
}
UNCHANGED = (
    "engine/lmdeploy/pytorch/strategies/dllm/sequence.py",
    "engine/lmdeploy/pytorch/strategies/dllm/unmasking.py",
    "engine/lmdeploy/pytorch/strategies/dllm/engine.py",
    "engine/lmdeploy/pytorch/strategies/dllm/model_agent.py",
    "engine/lmdeploy/pytorch/strategies/dllm/model_inputs.py",
    "engine/lmdeploy/pytorch/strategies/dllm/sampling.py",
)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--clean", type=Path, required=True)
    args = parser.parse_args(argv)
    source = args.source.resolve()
    clean = args.clean.resolve()
    checks: dict[str, object] = {}
    problems: list[str] = []

    adapter = source / "engine/lmdeploy/pytorch/models/diffusion_gemma.py"
    checks["adapter_exists"] = adapter.is_file()
    if not adapter.is_file():
        problems.append("adapter file missing")

    for relative, expected in CONTROL_SHA256.items():
        path = source / "engine/lmdeploy/pytorch/strategies/dllm" / relative
        actual = _sha(path)
        checks[f"{relative}_sha256"] = actual
        if actual != expected:
            problems.append(f"{relative} differs from frozen upstream")
    for relative in UNCHANGED:
        a, b = source / relative, clean / relative
        if not a.is_file() or not b.is_file():
            problems.append(f"missing {relative}")
        elif _sha(a) != _sha(b):
            problems.append(f"native file changed: {relative}")

    sys.path.insert(0, str(source / "engine"))
    sys.path.insert(0, str(source))
    import lmdeploy
    import transformers
    from lmdeploy.pytorch.models import diffusion_gemma as dg
    from lmdeploy.pytorch.models.module_map import MODULE_MAP

    checks["lmdeploy"] = getattr(lmdeploy, "__version__", None)
    checks["transformers"] = getattr(transformers, "__version__", None)
    checks["model_instantiation_ready"] = hasattr(
        transformers, "DiffusionGemmaForBlockDiffusion"
    )
    checks["registered"] = MODULE_MAP.get("DiffusionGemmaForBlockDiffusion")
    checks["block_length"] = dg.BLOCK_LENGTH
    checks["ibs_q_tiers"] = list(dg.IBS_Q_TIERS)
    checks["ibs_q_ratio"] = dg.IBS_Q_RATIO
    if checks["registered"] != (
        "lmdeploy.pytorch.models.diffusion_gemma.DiffusionGemmaForBlockDiffusion"
    ):
        problems.append("module_map registration mismatch")
    if tuple(checks["ibs_q_tiers"]) != (32, 64, 128, 256):
        problems.append("IBS Q tiers are not 32/64/128/256")
    if checks["ibs_q_ratio"] != 8:
        problems.append("IBS Q ratio is not 8")
    checks["remaining_gpu_blockers"] = []
    if not checks["model_instantiation_ready"]:
        checks["remaining_gpu_blockers"].append(
            "native venv transformers "
            f"{checks['transformers']} lacks DiffusionGemmaForBlockDiffusion; "
            "model instantiation/forward needs transformers 5.12.0 or a "
            "vendored compatible class"
        )
    checks["problems"] = problems
    checks["ok"] = not problems
    print(json.dumps(checks, indent=1, sort_keys=True))
    return 0 if checks["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
