"""Opt in with MIXEDQ_GEMMA_CHECKPOINT and MIXEDQ_GEMMA_SGLANG_CHECKOUT."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


ARCH = "DiffusionGemmaForBlockDiffusion"
CONFIG_SHA256 = "13b11d2fe87302cc2332c64eb9eb4ac305d9b8a123ffe9c5cb5b1920fc70c506"


@pytest.fixture
def checkpoint():
    path = os.environ.get("MIXEDQ_GEMMA_CHECKPOINT")
    if not path:
        pytest.skip("set MIXEDQ_GEMMA_CHECKPOINT to the original local checkpoint")
    return Path(path).resolve()


@pytest.fixture
def srt_checkout():
    path = os.environ.get("MIXEDQ_GEMMA_SGLANG_CHECKOUT")
    if not path:
        pytest.skip("set MIXEDQ_GEMMA_SGLANG_CHECKOUT to the pinned SGLang checkout")
    path = Path(path).resolve()
    assert subprocess.check_output(
        ["git", "-C", str(path), "rev-parse", "HEAD"], text=True
    ).strip() == "5c8bd8b51b53b9b39eb1edec582ee43b21002106"
    return path


def _probe(stage, checkpoint, *, srt=None, external=False):
    env = os.environ.copy()
    env.update(
        CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", HF_HUB_DISABLE_PROGRESS_BARS="1",
        OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", PYTHONDONTWRITEBYTECODE="1",
    )
    env.pop("SGLANG_EXTERNAL_MODEL_PACKAGE", None)
    env.pop("SGLANG_DISABLED_MODEL_ARCHS", None)
    if srt is not None:
        env["PYTHONPATH"] = os.pathsep.join(filter(None, (
            str(srt / "python"), env.get("PYTHONPATH"),
        )))
    if external:
        env.update(
            SGLANG_EXTERNAL_MODEL_PACKAGE="integrations.sglang",
            SGLANG_DISABLED_MODEL_ARCHS="test_hook,test_transport",
        )
    return subprocess.run(
        [sys.executable, "-m", "integrations.sglang.gemma_entry_probe", stage, str(checkpoint)],
        env=env, capture_output=True, text=True, timeout=600,
    )


def _receipt(result, stage):
    assert result.returncode == 0, result.stderr
    receipt = json.loads(result.stdout)
    assert receipt["stage"] == stage
    assert receipt["architecture"] == ARCH
    assert receipt["config_sha256"] == CONFIG_SHA256
    assert receipt["model_runner"] is False
    return receipt


def test_stock_loader_fails_closed_without_instantiating_hf():
    pytest.importorskip("torch")
    from integrations.sglang.gemma_entry import EntryClass

    assert EntryClass.__name__ == ARCH
    with pytest.raises(RuntimeError, match="stock SRT loader"):
        EntryClass(config=None, quant_config=None)


def test_causal_checkpoint_is_rejected_before_runtime_import(tmp_path):
    pytest.importorskip("torch")
    from bdlm_serving.runtime.mixedq_gemma import UnsupportedGemmaArchitecture
    from integrations.sglang.gemma_entry import resolve_srt_entry

    (tmp_path / "config.json").write_text(json.dumps({"architectures": ["GemmaForCausalLM"]}))
    with pytest.raises(UnsupportedGemmaArchitecture):
        resolve_srt_entry(tmp_path)


def test_native_checkpoint_class(checkpoint):
    receipt = _receipt(_probe("hf-class", checkpoint), "hf-class")
    assert receipt["hf_class"] == f"transformers.models.diffusion_gemma.modeling_diffusion_gemma.{ARCH}"
    assert receipt["transformers_version"] == "5.12.0"
    assert not receipt["registry_resolved"]
    assert not receipt["weights_loaded"]


def test_pinned_registry_discovery_requires_external_package(checkpoint, srt_checkout):
    without = _probe("registry", checkpoint, srt=srt_checkout)
    assert without.returncode != 0
    assert f"{ARCH} is not registered" in without.stderr
    receipt = _receipt(_probe("registry", checkpoint, srt=srt_checkout, external=True), "registry")
    assert receipt["registry_path"] == str(srt_checkout / "python/sglang/srt/models/registry.py")
    assert receipt["entry_class"] == f"integrations.sglang.gemma_entry.{ARCH}"
    assert receipt["registry_resolved"]
    assert not receipt["weights_loaded"]


def test_real_weights_encode_and_project_through_registry(checkpoint, srt_checkout):
    receipt = _receipt(
        _probe("srt-project", checkpoint, srt=srt_checkout, external=True), "srt-project",
    )
    assert receipt["registry_resolved"] and receipt["weights_loaded"]
    assert receipt["device"] == "cpu" and receipt["encoder_tokens"] > 0
    assert receipt["encoder_kv_unchanged"]
    assert receipt["steps"] == [
        {"logits_shape": [1, 3, 262144], "selected_rows": [0, 127, 255],
         "live_rows": [0, 127, 255], "decoder_layers": 30},
        {"logits_shape": [1, 2, 262144], "selected_rows": [127, 191],
         "live_rows": [0, 127, 191, 255], "decoder_layers": 30},
    ]


def test_real_hf_dense_control_is_not_the_registry_path(checkpoint):
    receipt = _receipt(_probe("hf-control", checkpoint), "hf-control")
    assert receipt["weights_loaded"] and not receipt["registry_resolved"]
    assert receipt["device"] == "cpu" and receipt["encoder_tokens"] > 0
    assert receipt["logits_shape"] == [1, 256, 262144]
