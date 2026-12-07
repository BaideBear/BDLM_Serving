"""Check SDAR profiler dependencies on n164 without opening a CUDA device."""
import argparse
from hashlib import sha256
from importlib import import_module
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory


def check(checkpoint, checkout, plugin_root, upstream, inputs):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("preflight requires CUDA_VISIBLE_DEVICES=''")
    from tools.mixedq_llada_runner import check_checkout
    from tools.mixedq_timedb_profile import read_fixed_inputs
    from . import atlas_sampler_backend, stage_mixedq_model
    import torch

    origin = check_checkout(checkout, require_transport=True)
    from importlib.util import find_spec

    spec = find_spec("sglang")
    if spec is None or Path(spec.origin).resolve() != origin:
        raise ValueError("unexpected SGLang checkout import path")
    name = stage_mixedq_model.PACKAGE
    staged = find_spec(name)
    if (os.environ.get("SGLANG_EXTERNAL_MODEL_PACKAGE") != name or staged is None
            or Path(staged.origin).resolve() != (plugin_root / name / "__init__.py").resolve()):
        raise ValueError("SDAR model plugin resolves outside the registered package")
    with TemporaryDirectory() as temp:
        reference = stage_mixedq_model.stage(upstream, Path(temp))
        plugin_sha = {}
        for file in reference.glob("*.py"):
            payload = (plugin_root / name / file.name).read_bytes()
            if payload != file.read_bytes():
                raise ValueError(f"staged SDAR plugin mismatch: {file.name}")
            plugin_sha[file.name] = sha256(payload).hexdigest()
    protocol = atlas_sampler_backend.checkpoint_protocol(checkpoint)
    import_module("experiments.sdar-serving.timedb_case")
    digest = sha256(inputs.read_bytes()).hexdigest()
    if digest != "cca1d4bf7e0305f91bcac4936d2b003d7b2d0bb291b25698967e34f2f66ee2ef":
        raise ValueError("wrong input manifest")
    pools = read_fixed_inputs(inputs, [dict(split=s, target_n=256) for s in ("train", "holdout")], 32)
    if torch.cuda.is_initialized():
        raise RuntimeError("CPU preflight initialized CUDA")
    return dict(schema="sdar-timedb-source-check-v1", gpu_executed=False, plugin_sha256=plugin_sha,
                checkpoint_sha256=protocol["checkpoint_sha256"], inputs_sha256=digest,
                split_sizes={s: len(p) for s, p in pools.items()}, sglang_import=str(origin))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("checkpoint", "checkout", "plugin-root", "upstream", "inputs"):
        p.add_argument("--" + arg, required=True, type=Path)
    print(json.dumps(check(**vars(p.parse_args())), sort_keys=True))
