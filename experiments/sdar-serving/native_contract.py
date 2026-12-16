"""Source/config contract for native SGLang SDAR-8B-Chat-b32 serving.

The CPU contract pins the n164 SGLang source, checkpoint generation options,
the DLLM algorithm accepted by this release, and explicitly records where the
checkpoint's sampling recommendation is not implemented by the native DLLM
algorithm.  It never rewrites the upstream algorithm.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from typing import Any, Mapping

DEFAULT_SGLANG_ROOT = Path(os.environ.get(
    "SDAR_SGLANG_ROOT",
    "/data1/project_data/gx-erqw-20261123/runtime/mixedq-srt-1201/sglang-upstream-native-059-v1/site/sglang",
))
DEFAULT_CHECKPOINT = Path(os.environ.get(
    "SDAR_CHECKPOINT", "/data1/project_data/gx-erqw-20261123/models/SDAR-8B-Chat-b32"
))
ARCHITECTURE = "SDARForCausalLM"
MOE_ARCHITECTURE = "SDARMoeForCausalLM"
ALGORITHM = "LowConfidence"
REQUESTED_BLOCK_SIZE = 32
MASK_ID = 151669
DEFAULT_NATIVE_BLOCK_SIZE = 4
DEFAULT_THRESHOLD = 0.95
EXPERIMENT_THRESHOLD = 0.9
GENERATION_EOS_IDS = (151645, 151643)
CONFIG_EOS_ID = 151643
VOCAB_SIZE = 151936

SOURCE_FILES = {
    "models/sdar.py": (
        "fd3362daf3230f3a8bb786ba223693fa8637eb95801d674d2ecb2872de97dfa8"
    ),
    "dllm/config.py": (
        "df4efbf252a3a403ce92d6e4cc3599246dc91ff53e1a63f5de4c196034682cbf"
    ),
    "dllm/algorithm/low_confidence.py": (
        "cebe3fc99eedf989c30f669f054df680e4a953b7c52fbd61e27ef5a0f97f5db2"
    ),
    "dllm/mixin/req.py": (
        "2454cd822f176bd56b7337f60bf772ffa2128ff4b9643b9c291e3ae0923b37f5"
    ),
    "dllm/mixin/scheduler.py": (
        "4b83192a6696fe2b636d9c6f4eae1676aa2318e5bc064a740db68fe84b358743"
    ),
    "managers/scheduler_output_processor_mixin.py": (
        "f952a413f19aebb927903616ca059694ac1c70c778bed7c60216d2a264172377"
    ),
}

MOE_SOURCE_FILES = {
    "models/sdar_moe.py": (
        "3c92ae78feb6cbff66aa0daa3bedd04b58bb82ad1b66c700f0a84dbe88ba874c"
    ),
}


class SdarSourceContractError(ValueError):
    """The candidate SGLang source/config is not the pinned native contract."""


def _read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except OSError as exc:
        raise SdarSourceContractError(f"cannot read {path}: {exc}") from exc


def _one(pattern: str, text: str, description: str) -> re.Match[str]:
    match = re.search(pattern, text, re.MULTILINE)
    if match is None:
        raise SdarSourceContractError(f"native source lacks {description}")
    return match


def _sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_sdar_model_source(
    text: str, architecture: str = ARCHITECTURE,
) -> dict[str, Any]:
    if architecture not in (ARCHITECTURE, MOE_ARCHITECTURE):
        raise SdarSourceContractError(f"unsupported SDAR architecture {architecture!r}")
    _one(rf"class\s+{re.escape(architecture)}\s*\(", text, architecture)
    _one(rf"EntryClass\s*=\s*{re.escape(architecture)}", text, "SGLang entry class")
    _one(r"return_full_logits\s*=\s*True", text, "full-logits DLLM entry")
    return {
        "architecture": architecture,
        "entry_class": architecture,
        "return_full_logits": True,
    }


def parse_dllm_config_source(
    text: str, architecture: str = ARCHITECTURE,
) -> dict[str, Any]:
    block = _one(
        rf'"{re.escape(architecture)}":\s*\{{\s*"block_size":\s*(\d+),'
        rf'\s*"mask_id":\s*(\d+)',
        text,
        "SDAR native DLLM parameters",
    )
    override = _one(
        r'block_size\s*=\s*algorithm_config\.get\(\s*"block_size",\s*block_size\s*\)',
        text,
        "YAML block-size override",
    )
    default_block = int(block.group(1))
    mask_id = int(block.group(2))
    if default_block != DEFAULT_NATIVE_BLOCK_SIZE or mask_id != MASK_ID:
        raise SdarSourceContractError("unexpected native SDAR block/mask defaults")
    if override is None:
        raise SdarSourceContractError("native source cannot override block size")
    return {
        "default_block_size": default_block,
        "requested_block_size": REQUESTED_BLOCK_SIZE,
        "block_size_override_supported": True,
        "mask_id": mask_id,
        "mask_token": "<|MASK|>",
    }


def parse_low_confidence_source(text: str) -> dict[str, Any]:
    _one(r"class\s+LowConfidence\s*\(", text, "LowConfidence algorithm")
    threshold = _one(
        r'threshold\s*=\s*config\.algorithm_config\.get\(\s*"threshold",\s*'
        r"([0-9.]+)\s*\)",
        text,
        "threshold default",
    )
    _one(r"forward_batch\.input_ids\s*==\s*self\.mask_id", text, "mask selector")
    _one(r"x\s*=\s*torch\.argmax\(curr_logits,\s*dim=-1\)", text, "argmax proposal")
    _one(
        r"F\.softmax\(curr_logits,\s*dim=-1\)",
        text,
        "argmax probability confidence",
    )
    _one(r"confidence\s*>\s*self\.threshold", text, "strict confidence threshold")
    _one(
        r"select_index\s*=\s*torch\.topk\(confidence,\s*k=1\)",
        text,
        "one-token fallback",
    )
    default_threshold = float(threshold.group(1))
    if default_threshold != DEFAULT_THRESHOLD:
        raise SdarSourceContractError("unexpected LowConfidence threshold default")
    return {
        "algorithm": ALGORITHM,
        "default_threshold": default_threshold,
        "experiment_threshold": EXPERIMENT_THRESHOLD,
        "threshold_comparison": "confidence > threshold",
        "proposal": "argmax(logits)",
        "confidence": "softmax probability of argmax",
        "fallback_per_block_step": "top-1 confidence",
        "supports_generation_sampling": False,
        "sampling_semantics": (
            "deterministic argmax confidence; temperature/top-k/top-p are not applied"
        ),
    }


def parse_dllm_req_source(text: str) -> dict[str, Any]:
    _one(
        r"self\.dllm_ids\s*=\s*\(\s*self\.origin_input_ids\s*\+\s*"
        r"\[self\.dllm_config\.mask_id\]\s*\*\s*self\.dllm_config\.block_size\s*\)",
        text,
        "prompt plus masked native block",
    )
    _one(
        r"mask_id\s+not\s+in\s+input_block",
        text,
        "resolved-block prefill classification",
    )
    return {
        "initial_suffix": "one block of mask_id",
        "prompt_shorter_than_block": "classified INCOMING_DECODE before suffix append",
        "mask_selection": "input_ids == mask_id; no row rewrite",
    }


def parse_scheduler_output_source(text: str) -> dict[str, Any]:
    _one(
        r"def\s+process_batch_result_dllm",
        text,
        "DLLM result processing",
    )
    _one(r"req\.output_ids\.append\(next_token_id\)", text, "block token append")
    _one(r"req\.check_finished\(\)", text, "per-token EOS/stop handling")
    return {
        "completion": "each returned block token is appended and checked in order",
        "eos_implementation": "Req.check_finished / EOS token ids",
    }


def _load_json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(_read(path))
    except json.JSONDecodeError as exc:
        raise SdarSourceContractError(f"invalid JSON in {path}: {exc}") from exc


def _checkpoint_contract(checkpoint: Mapping[str, Any], generation: Mapping[str, Any]) -> dict[str, Any]:
    architectures = checkpoint.get("architectures")
    if architectures not in ([ARCHITECTURE], [MOE_ARCHITECTURE]):
        raise SdarSourceContractError(f"checkpoint architectures are {architectures!r}")
    architecture = architectures[0]
    eos = generation.get("eos_token_id")
    if tuple(eos or ()) != GENERATION_EOS_IDS:
        raise SdarSourceContractError(f"generation EOS set is {eos!r}")
    if checkpoint.get("eos_token_id") != CONFIG_EOS_ID:
        raise SdarSourceContractError("config EOS differs from pinned checkpoint")
    if checkpoint.get("vocab_size") != VOCAB_SIZE:
        raise SdarSourceContractError("checkpoint vocab_size differs")
    sampling = {
        key: generation.get(key)
        for key in ("do_sample", "temperature", "top_k", "top_p")
    }
    if sampling != {
        "do_sample": True, "temperature": 0.6, "top_k": 20, "top_p": 0.95,
    }:
        raise SdarSourceContractError("checkpoint sampling recommendation differs")
    return {
        "architecture": architecture,
        "config_eos_token_id": CONFIG_EOS_ID,
        "generation_eos_ids": list(GENERATION_EOS_IDS),
        "resolved_eos_set": sorted(set(GENERATION_EOS_IDS)),
        "recommended_sampling": sampling,
    }


def build_source_contract(
    *,
    sglang_root: str | Path = DEFAULT_SGLANG_ROOT,
    checkpoint_root: str | Path = DEFAULT_CHECKPOINT,
    verify_hashes: bool = True,
) -> dict[str, Any]:
    """Build a JSON-safe source/config contract; no model or CUDA is touched."""
    root, checkpoint = Path(sglang_root), Path(checkpoint_root)
    checkpoint_path = checkpoint / "config.json"
    generation_path = checkpoint / "generation_config.json"
    checkpoint_cfg = _load_json(checkpoint_path)
    generation_cfg = _load_json(generation_path)
    architectures = checkpoint_cfg.get("architectures")
    if architectures not in ([ARCHITECTURE], [MOE_ARCHITECTURE]):
        raise SdarSourceContractError(f"checkpoint architectures are {architectures!r}")
    architecture = architectures[0]
    model_file = "models/sdar.py"
    model_hash = SOURCE_FILES[model_file]
    if architecture == MOE_ARCHITECTURE:
        model_file = "models/sdar_moe.py"
        model_hash = MOE_SOURCE_FILES[model_file]
    required_files = {
        name: digest for name, digest in SOURCE_FILES.items()
        if not name.startswith("models/")
    }
    required_files[model_file] = model_hash
    file_hashes: dict[str, str] = {}
    texts: dict[str, str] = {}
    for relative, expected in required_files.items():
        path = root / "srt" / relative
        text = _read(path)
        actual = _sha256(path)
        if verify_hashes and actual != expected:
            raise SdarSourceContractError(
                f"{relative}: source hash {actual} != pinned {expected}"
            )
        file_hashes[relative] = actual
        texts[relative] = text

    facts = {}
    facts.update(parse_sdar_model_source(texts[model_file], architecture))
    facts.update(parse_dllm_config_source(texts["dllm/config.py"], architecture))
    facts.update(parse_low_confidence_source(texts["dllm/algorithm/low_confidence.py"]))
    facts.update(parse_dllm_req_source(texts["dllm/mixin/req.py"]))
    facts.update(parse_scheduler_output_source(
        texts["managers/scheduler_output_processor_mixin.py"]
    ))
    facts.update(_checkpoint_contract(checkpoint_cfg, generation_cfg))
    facts.update({
        "schema": "sdar-sglang-native-source-contract-v1",
        "sglang_root": str(root),
        "checkpoint_root": str(checkpoint),
        "source_files_sha256": file_hashes,
        "algorithm_launch": (
            "--dllm-algorithm LowConfidence "
            "--dllm-algorithm-config <yaml with block_size: 32, threshold: 0.9>"
        ),
        "algorithm_config": {
            "block_size": REQUESTED_BLOCK_SIZE,
            "threshold": EXPERIMENT_THRESHOLD,
        },
        "condition_mismatches": [
            {
                "condition": "checkpoint recommended sampling",
                "checkpoint": (
                    "do_sample=true, temperature=0.6, top_k=20, top_p=0.95"
                ),
                "native_dllm": (
                    "LowConfidence uses argmax probability only; sampler options "
                    "are not consumed by this algorithm"
                ),
                "resolution": "recorded; do not patch upstream algorithm",
            },
            {
                "condition": "B32",
                "upstream_default": DEFAULT_NATIVE_BLOCK_SIZE,
                "resolution": (
                    "explicit YAML block_size override to 32; file presence "
                    "alone is not a GPU qualification"
                ),
            },
        ],
    })
    contract_material = json.dumps(facts, sort_keys=True, separators=(",", ":")).encode()
    facts["contract_sha256"] = sha256(contract_material).hexdigest()
    return facts


def write_source_contract(path: str | Path, **kwargs: Any) -> dict[str, Any]:
    facts = build_source_contract(**kwargs)
    Path(path).write_text(json.dumps(facts, sort_keys=True, indent=2) + "\n")
    return facts


def contract_summary(**kwargs: Any) -> dict[str, Any]:
    facts = build_source_contract(**kwargs)
    keys = (
        "schema", "architecture", "entry_class", "algorithm", "mask_id",
        "mask_token", "default_block_size", "requested_block_size",
        "default_threshold", "experiment_threshold", "proposal", "confidence",
        "supports_generation_sampling", "resolved_eos_set",
        "algorithm_launch", "condition_mismatches", "contract_sha256",
    )
    return {key: facts[key] for key in keys if key in facts}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sglang-root", type=Path, default=DEFAULT_SGLANG_ROOT)
    parser.add_argument("--checkpoint-root", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--no-verify-hashes", action="store_true")
    args = parser.parse_args()
    result = contract_summary(
        sglang_root=args.sglang_root,
        checkpoint_root=args.checkpoint_root,
        verify_hashes=not args.no_verify_hashes,
    )
    text = json.dumps(result, sort_keys=True, indent=2)
    if args.output:
        args.output.write_text(text + "\n")
    print(text)
