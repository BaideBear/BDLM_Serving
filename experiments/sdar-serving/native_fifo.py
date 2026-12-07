"""Runnable finite-FIFO preparation/entry for native SGLang SDAR-8B-Chat-b32.

This module reuses the LLaDA native finite-FIFO accounting driver and the
frozen extension90 text/order.  It does not implement a new diffusion algorithm
and does not start SGLang or CUDA.  A later GPU run must supply the native
SGLang engine/observation backend; a backend that cannot prove physical decoder
Q/forwards is rejected before a formal comparison can be recorded.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any, Iterable, Mapping, Sequence

ROOT = Path(os.environ.get(
    "SDAR_REPO_ROOT", Path(__file__).resolve().parents[2]
))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import importlib.util


def _load_shared_module(name: str, path: Path):
    unique = f"_sdar_native_{name}"
    if unique in sys.modules:
        return sys.modules[unique]
    spec = importlib.util.spec_from_file_location(unique, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load shared module {name} from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[unique] = module
    spec.loader.exec_module(module)
    return module


_fifo_contract = _load_shared_module(
    "fifo_contract", Path(os.environ.get(
        "SDAR_FIFO_CONTRACT_PATH",
        ROOT / "experiments/gemma-serving/fifo_contract.py",
    ))
)
_native_fifo = _load_shared_module(
    "fifo", Path(os.environ.get(
        "SDAR_NATIVE_FIFO_PATH",
        ROOT / "experiments/gemma-serving/native_fifo.py",
    ))
)
GENERATION_CAP = _fifo_contract.GENERATION_CAP
WORKLOAD_SEED = _fifo_contract.WORKLOAD_SEED
canonical_sha256 = _fifo_contract.canonical_sha256
load_extension90_snapshot = _fifo_contract.load_extension90_snapshot
llada_extension90_task_order = _fifo_contract.llada_extension90_task_order
_validate_extension90_tasks = _fifo_contract._validate_extension90_tasks
NativeRequest = _native_fifo.NativeRequest
run_warmed_fifo = _native_fifo.run_warmed_fifo
run_fifo = _native_fifo.run_fifo
_native_contract = _load_shared_module(
    "native_contract", ROOT / "experiments/sdar-serving/native_contract.py"
)

WARMUP_REQUESTS = 256
MEASUREMENT_REQUESTS = 2048
SDAR_BLOCK_SIZE = 32
SDAR_THRESHOLD = 0.9
SDAR_MASK_ID = 151669
SDAR_ALGORITHM = "LowConfidence"
TEMPLATE_KIND = "sdar_native_chat_template"
QUEUE_PROTOCOL = "finite_fifo_closed_loop_refill_and_drain"
PLAN_SCHEMA = "sdar-sglang-native-fifo-plan-v1"
SOURCE_CONTRACT_SCHEMA = "sdar-sglang-native-source-contract-v1"


class SdarFifoPlanError(ValueError):
    """The requested SDAR FIFO plan is not the frozen comparison fixture."""


def _task_rows(tasks: Mapping[int, Mapping[str, Any]] | Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return _validate_extension90_tasks(tasks)


def apply_sdar_chat_template(tokenizer: Any, prompt: str) -> tuple[int, ...]:
    """Use the checkpoint tokenizer's own chat template; no local wrapper."""
    apply = getattr(tokenizer, "apply_chat_template", None)
    if not callable(apply):
        raise SdarFifoPlanError("SDAR input requires tokenizer.apply_chat_template")
    messages = [{"role": "user", "content": prompt}]
    direct = apply(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=False,
    )
    if hasattr(direct, "tolist"):
        direct = direct.tolist()
    rendered = None
    render = getattr(tokenizer, "apply_chat_template", None)
    if callable(render):
        try:
            rendered = render(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception:
            rendered = None
    if rendered is not None:
        encoded = tokenizer.encode(rendered, add_special_tokens=False)
        if list(direct) != list(encoded):
            raise SdarFifoPlanError(
                "SDAR chat-template tokenize/direct paths disagree"
            )
    if (
        not isinstance(direct, list)
        or not direct
        or any(type(item) is not int or item < 0 for item in direct)
    ):
        raise SdarFifoPlanError("native SDAR template did not return integer IDs")
    return tuple(direct)


def validate_sdar_tokenizer(tokenizer: Any, *, mask_id: int = SDAR_MASK_ID) -> dict[str, Any]:
    mask_attr = getattr(tokenizer, "mask_token_id", None)
    mask_token = getattr(tokenizer, "mask_token", None)
    if type(mask_attr) is not int or mask_attr != mask_id:
        raise SdarFifoPlanError(f"tokenizer mask_token_id is {mask_attr!r}, not {mask_id}")
    if mask_token is None or tokenizer.convert_ids_to_tokens(mask_attr) != mask_token:
        raise SdarFifoPlanError("mask token/id round trip failed")
    encoded = tokenizer.encode(mask_token, add_special_tokens=False)
    if list(encoded) != [mask_attr]:
        raise SdarFifoPlanError("mask_token text is not one native token")
    return {"mask_token": mask_token, "mask_id": mask_attr}


def _validate_frozen_tasks(tasks: Mapping[int, Mapping[str, Any]] | Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    rows = _task_rows(tasks)
    ordered = llada_extension90_task_order(rows)
    index_digest = sha256(json.dumps(
        [task["index"] for task in ordered], separators=(",", ":")
    ).encode()).hexdigest()
    if index_digest != (
        "b9d2da03e78e0cde17df49f9c16d259adef2e2a250e740d8c9e0ac621747ed65"
    ):
        raise SdarFifoPlanError("frozen SDAR 90 order differs from LLaDA workload")
    return ordered


def build_sdar_requests(
    tasks: Mapping[int, Mapping[str, Any]] | Iterable[Mapping[str, Any]],
    tokenizer: Any,
    *,
    warmup_count: int = WARMUP_REQUESTS,
    measurement_count: int = MEASUREMENT_REQUESTS,
    mask_id: int = SDAR_MASK_ID,
) -> dict[str, Any]:
    """Tokenize the frozen 90-text cyclic order into 256 warmup/2048 timed IDs."""
    if type(warmup_count) is not int or warmup_count != WARMUP_REQUESTS:
        raise SdarFifoPlanError("this comparison pins warmup_count=256")
    if type(measurement_count) is not int or measurement_count != MEASUREMENT_REQUESTS:
        raise SdarFifoPlanError("this comparison pins measurement_count=2048")
    ordered = _validate_frozen_tasks(tasks)
    tokenizer_facts = validate_sdar_tokenizer(tokenizer, mask_id=mask_id)
    builder = _load_shared_module("sdar_inputs", ROOT / "experiments/sdar-serving/qualify_inputs.py")
    ids = tuple(apply_sdar_chat_template(tokenizer, task["prompt"]) for task in ordered)
    phases: dict[str, tuple[NativeRequest, ...]] = {}
    phase_digests: dict[str, str] = {}
    for phase, count in (("warmup", warmup_count), ("measurement", measurement_count)):
        requests = builder.phase_requests(ids, phase, NativeRequest)
        phases[phase] = requests
        identities = [asdict(request) for request in requests]
        phase_digests[phase] = canonical_sha256(identities)
    warm_ids = {request.rid for request in phases["warmup"]}
    measured_ids = {request.rid for request in phases["measurement"]}
    if warm_ids & measured_ids or len(warm_ids) != warmup_count or len(measured_ids) != measurement_count:
        raise SdarFifoPlanError("warmup/measurement RIDs are not disjoint and unique")
    return {
        "ordered_tasks": ordered,
        "warmup_requests": phases["warmup"],
        "measurement_requests": phases["measurement"],
        "warmup_input_sha256": phase_digests["warmup"],
        "measurement_input_sha256": phase_digests["measurement"],
        "tokenizer": tokenizer_facts,
        "ordered_text_sha256": canonical_sha256(
            [task["prompt"] for task in ordered]
        ),
        "ordered_task_indices": [task["index"] for task in ordered],
    }


@dataclass(frozen=True)
class SdarFifoPlan:
    schema: str
    block_size: int
    algorithm: str
    threshold: float
    warmup_count: int
    measurement_count: int
    generation_cap: int
    workload_seed: int
    template_kind: str
    queue_protocol: str
    mask_id: int
    ordered_text_sha256: str
    warmup_input_sha256: str
    measurement_input_sha256: str
    warmup_request_ids: tuple[str, ...]
    measurement_request_ids: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_sdar_fifo_plan(
    tasks: Mapping[int, Mapping[str, Any]] | Iterable[Mapping[str, Any]],
    tokenizer: Any,
    *,
    warmup_count: int = WARMUP_REQUESTS,
    measurement_count: int = MEASUREMENT_REQUESTS,
    mask_id: int = SDAR_MASK_ID,
    source_contract: Mapping[str, Any] | None = None,
) -> tuple[SdarFifoPlan, dict[str, Any]]:
    built = build_sdar_requests(
        tasks,
        tokenizer,
        warmup_count=warmup_count,
        measurement_count=measurement_count,
        mask_id=mask_id,
    )
    if source_contract is not None:
        if source_contract.get("schema") != SOURCE_CONTRACT_SCHEMA:
            raise SdarFifoPlanError("source contract schema differs")
        if source_contract.get("mask_id") != mask_id:
            raise SdarFifoPlanError("source and tokenizer MASK IDs differ")
        if source_contract.get("requested_block_size") != SDAR_BLOCK_SIZE:
            raise SdarFifoPlanError("source contract is not B32")
    plan = SdarFifoPlan(
        schema=PLAN_SCHEMA,
        block_size=SDAR_BLOCK_SIZE,
        algorithm=SDAR_ALGORITHM,
        threshold=SDAR_THRESHOLD,
        warmup_count=warmup_count,
        measurement_count=measurement_count,
        generation_cap=GENERATION_CAP,
        workload_seed=WORKLOAD_SEED,
        template_kind=TEMPLATE_KIND,
        queue_protocol=QUEUE_PROTOCOL,
        mask_id=mask_id,
        ordered_text_sha256=built["ordered_text_sha256"],
        warmup_input_sha256=built["warmup_input_sha256"],
        measurement_input_sha256=built["measurement_input_sha256"],
        warmup_request_ids=tuple(x.rid for x in built["warmup_requests"]),
        measurement_request_ids=tuple(x.rid for x in built["measurement_requests"]),
    )
    return plan, built


def load_frozen_tasks(corpus_path: str | Path) -> tuple[list[dict[str, Any]], str]:
    return load_extension90_snapshot(corpus_path)


def run_phases(warmup, measurement, backend, *, max_active, **clock_options):
    """SDAR pins the request count, including at concurrency 256."""
    warmup, measurement = tuple(warmup), tuple(measurement)
    if len(warmup) != WARMUP_REQUESTS or len(measurement) != MEASUREMENT_REQUESTS:
        raise SdarFifoPlanError("SDAR entry requires exactly 256 warmup/2048 timed requests")
    if {r.rid for r in warmup} & {r.rid for r in measurement}:
        raise SdarFifoPlanError("warmup and measurement request IDs overlap")
    return {phase: run_fifo(requests, backend, max_active=max_active, **clock_options)
            for phase, requests in (("warmup", warmup), ("measurement", measurement))}


def run_prepared_fifo(
    warmup: Sequence[NativeRequest],
    measurement: Sequence[NativeRequest],
    backend: Any,
    *,
    max_active: int,
    **clock_options: Any,
) -> dict[str, Any]:
    """Run the pinned split with the shared LLaDA native accounting driver."""
    if len(warmup) != WARMUP_REQUESTS or len(measurement) != MEASUREMENT_REQUESTS:
        raise SdarFifoPlanError("SDAR entry requires exactly 256 warmup/2048 timed requests")
    if not callable(getattr(backend, "physical_ledger", None)):
        raise SdarFifoPlanError(
            "native SGLang backend must expose an observed physical ledger; "
            "client active counts are not decoder Q/forwards"
        )
    report = run_phases(
        warmup,
        measurement,
        backend,
        max_active=max_active,
        **clock_options,
    )
    report["schema"] = "sdar-sglang-native-fifo-v1"
    report["dynamic_fifo"] = {
        "block_size": SDAR_BLOCK_SIZE,
        "algorithm": SDAR_ALGORITHM,
        "threshold": SDAR_THRESHOLD,
        "mask_id": SDAR_MASK_ID,
        "warmup_requests": WARMUP_REQUESTS,
        "measurement_requests": MEASUREMENT_REQUESTS,
    }
    return report


def _fake_tasks() -> list[dict[str, Any]]:
    return [
        {
            "index": index,
            "dataset": "fixture",
            "task_id": str(index),
            "prompt": f"fixture prompt {index}",
        }
        for index in range(90, 180)
    ]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--sglang-root", type=Path,
                        default=_native_contract.DEFAULT_SGLANG_ROOT)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--mode", choices=("plan", "source-contract"), default="plan",
    )
    args = parser.parse_args(argv)
    if args.mode == "source-contract":
        result = _native_contract.contract_summary(
            sglang_root=args.sglang_root, checkpoint_root=args.checkpoint,
        )
    else:
        from transformers import AutoTokenizer

        source = _native_contract.build_source_contract(
            sglang_root=args.sglang_root,
            checkpoint_root=args.checkpoint,
        )
        tasks, corpus_sha = load_frozen_tasks(args.corpus)
        tokenizer = AutoTokenizer.from_pretrained(
            args.checkpoint, local_files_only=True, trust_remote_code=True,
        )
        plan, built = build_sdar_fifo_plan(
            tasks, tokenizer, source_contract=source,
        )
        result = plan.to_dict() | {
            "source_contract_sha256": source["contract_sha256"],
            "corpus_manifest_sha256": corpus_sha,
            "shortest_prompt_ids": min(len(x.input_ids) for x in built["warmup_requests"]),
            "longest_prompt_ids": max(len(x.input_ids) for x in built["warmup_requests"]),
        }
    text = json.dumps(result, sort_keys=True, indent=2)
    if args.output:
        args.output.write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
