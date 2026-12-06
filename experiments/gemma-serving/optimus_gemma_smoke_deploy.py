"""Create an immutable, self-contained Optimus Gemma smoke release; no GPU use.

Run locally with --output pointing to a NEW directory, then copy that directory
to a NEW path on n164. External runtime paths describe n164, and are
checked there by optimus_gemma_smoke_bootstrap.py --mode check. This script only
copies source/metadata; it never installs packages, edits upstream, or starts a
holder. Snapshot again to a new directory after other agents finish changes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

BASE = "/data1/project_data/gx-erqw-20261123"
RUNTIME = BASE + "/runtime/mixedq-srt-1201"
COMMIT = "7343a37b2a69337caa452f17b59727dc6665f039"
MODULES = (
    "optimus_packed", "optimus_canvas", "optimus_request_identity",
    "optimus_gemma_state", "optimus_gemma_encoder", "optimus_gemma_packed_wave_kv",
    "optimus_diffusion_gemma_adapter", "optimus_gemma_model_bridge",
    "optimus_gemma_config", "optimus_gemma_config_worker",
    "optimus_engine_glue", "optimus_budget_units", "optimus_prefill",
    "optimus_row_check", "optimus_lmdeploy_fifo", "optimus_lmdeploy_cli",
    "fifo_contract", "qualify_inputs",
)
OWN = (
    "optimus_gemma_smoke_deploy.py", "optimus_gemma_smoke_bootstrap.py",
    "optimus_gemma_smoke_handoff.py", "optimus_gemma_smoke_test.py",
    "optimus_gemma_formal.py", "optimus_gemma_formal_matrix.py",
    "optimus_gemma_formal_test.py",
)
NATIVE_HASHES = {
    "sequence.py": "99c80047d517113579e04fd57443471a759a738dc30b206ba1342e0d4f9b3da2",
    "unmasking.py": "bbc3c3328e5497aa08aed6e04150ab0383f95dc06b4ff570a69adaed4a769746",
    "engine.py": "7ed5116fd75fd65c11a00532c87470fa1f7794d7f418cb7ffd16e7df88b76ef0",
    "model_agent.py": "5ea73a930b57755aea7fdaf5231eba061d5b7c0ebe12680c891d19be2e9d757d",
    "model_inputs.py": "9158d8fafa2fdfec5ec8c06da6535d54cf782a78393cb5b07f25959a97f9b84f",
    "sampling.py": "81b89b488a30d9457a999e76ef5064a8abcdd822460d010f0691070e4902d20b",
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def stage(repo, output, runtime):
    repo, output = Path(repo).resolve(), Path(output).absolute()
    if output.exists():
        raise ValueError("release destination must be new")
    source = repo / "experiments/gemma-serving"
    paths = [f"experiments/gemma-serving/{name}.py" for name in MODULES]
    paths += [f"experiments/gemma-serving/{name}" for name in OWN]
    paths += [
        "bdlm_serving/__init__.py", "bdlm_serving/evaluation/__init__.py",
        "bdlm_serving/evaluation/frozen.py", "bdlm_serving/evaluation/frozen90.py",
        "bdlm_serving/evaluation/response_extension.py", "third_party/controls.json",
        "benchmarks/response_extension/manifest.json",
    ]
    if not source.is_dir():
        raise ValueError("repo must contain experiments/gemma-serving")
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix=output.name + ".building-", dir=output.parent))
    try:
        hashes = {}
        for rel in paths:
            dest = temp / "repo" / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            content = (repo / rel).read_bytes()
            dest.write_bytes(content)
            hashes["repo/" + rel] = hashlib.sha256(content).hexdigest()
        wave = "repo/experiments/gemma-serving/gemma_wave_kv.py"
        content = (repo / "experiments/t2t/serving_slots/gemma_wave_kv.py").read_bytes()
        (temp / wave).write_bytes(content)
        hashes[wave] = hashlib.sha256(content).hexdigest()
        for rel in paths:
            if sha(repo / rel) != hashes["repo/" + rel]:
                raise ValueError(f"source changed during snapshot: {rel}; make a fresh release")
        if sha(repo / "experiments/t2t/serving_slots/gemma_wave_kv.py") != hashes[wave]:
            raise ValueError("WaveKV changed during snapshot")
        manifest = {
            "schema": "optimus-gemma-smoke-release-v1", "runtime": runtime,
            "source_commit": COMMIT, "native_controller_sha256": NATIVE_HASHES,
            "files": hashes, "gpu_executed": False,
        }
        (temp / "release.json").write_text(json.dumps(manifest, indent=2) + "\n")
        os.rename(temp, output)
        return {"release": str(output), "manifest_sha256": sha(output / "release.json"),
                "files": len(hashes), "gpu_executed": False}
    except BaseException:
        shutil.rmtree(temp)
        raise


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo-root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--native-root", default=RUNTIME + "/optimus-native-source-7343a37-1204")
    p.add_argument("--calibration-root", default=RUNTIME + "/optimus-t2t-ibs-7343a37-calibration-1204-v3")
    p.add_argument("--native-python", default=RUNTIME + "/optimus-native-venv-7343a37-1204/bin/python")
    p.add_argument("--hf-deps", default=BASE + "/runtime/diffusiongemma-native-20261125/deps")
    p.add_argument("--checkpoint", default=BASE + "/models/diffusiongemma-cd40195")
    p.add_argument("--corpus", default=BASE + "/runtime/response-extension-20261201/samples.json")
    p.add_argument("--holder-api", default="/data1/project_data/gx-megrez-20261122/gpu-holders/gpu_hold.py")
    p.add_argument("--holder-python", default="/data1/project_data/gx-megrez-20261122/dbo-v0112/venv/bin/python")
    a = p.parse_args(argv)
    settings = {k: str(v) for k, v in vars(a).items() if k not in ("repo_root", "output")}
    print(json.dumps(stage(a.repo_root, a.output, settings), indent=2))


if __name__ == "__main__":
    main()
