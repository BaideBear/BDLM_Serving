"""No-GPU launch contract printer for the two LLaDA GSM8K entry paths."""
from __future__ import annotations

import argparse
from hashlib import sha256
import importlib
import json
import os
from pathlib import Path

BATCHES = (16, 32, 64, 128, 256)
def formal_count(workload, batch):
    from .workload import load_workload, measurement_count
    tasks = load_workload(workload, require_manifest=True)
    return measurement_count(tasks.unique_count, batch)


def _file(path: str) -> Path:
    value = Path(path).expanduser()
    if not value.is_file():
        raise ValueError(f"required file is missing: {value}")
    return value.resolve()


def _absolute(path: str) -> Path:
    return Path(path).expanduser().resolve()


def native(args, target: Path, repo: Path) -> dict:
    workload = _file(args.workload)
    checkpoint = _absolute(args.checkpoint)
    if not checkpoint.is_dir():
        raise ValueError(f"checkpoint directory is missing: {checkpoint}")
    holder = importlib.import_module("experiments.sdar-serving.gpu_handoff")
    if args.gpu not in holder.UUID:
        raise ValueError("native physical GPU must be registered as 0 or 4")
    child = [
        "-B", "-u", "-m", "release.llada_gsm.cli", "--mode", "run", "--arm", "native",
        "--allow-gpu", "--workload", str(workload), "--checkpoint", str(checkpoint),
        "--batch", str(args.batch),
        "--mem-fraction-static", str(args.mem_fraction_static),
    ]
    if args.max_total_tokens is not None:
        child += ["--max-total-tokens", str(args.max_total_tokens)]
    run_dir = Path(args.run_dir) if args.run_dir else Path(args.output) / "holder"
    return {
        "schema": "llada-gsm-launch-contract-v1", "arm": "native", "dry_run": True,
        "gpu_started": False, "batch": args.batch,
        "measurement_count": formal_count(workload, args.batch),
        "workload": str(workload), "checkpoint": str(checkpoint), "output": str(_absolute(args.output)),
        "holder": {
            "module": "release.llada_gsm.holder", "physical_gpu": args.gpu,
            "uuid": holder.UUID[args.gpu], "run_dir": str(run_dir),
            "holder_python": holder.HOLDER_PY, "child_python": args.python,
            "foreign_process_watch": True, "restore_on_exit": True,
            "child_fd": "SDAR_HOLDER_FD",
        },
        "phase_gate": ["release.phase_gate", "measure"],
        "child_module_args": child + ["--gpu", str(args.gpu), "--gpu-uuid", holder.UUID[args.gpu]],
        "counter_contract": {
            "F": "unavailable; no estimate", "Q": "unavailable; no estimate",
            "M2T": "unavailable; no estimate", "T2T": "unavailable; no estimate",
        },
    }


def mixedq(args, target: Path, repo: Path) -> dict:
    workload = _file(args.workload)
    code_root = _absolute(args.code_root)
    historical = code_root / "tools" / "mixedq_scheduler32.py"
    h800 = code_root / "tools" / "mixedq_h800_screen.sh"
    shadow = target / "tools" / "mixedq_scheduler32.py"
    sitecustomize = target / "sitecustomize.py"
    if (code_root / "sitecustomize.py").exists():
        raise ValueError("CODE_ROOT already owns sitecustomize; the guarded shadow cannot be ordered")
    for path in (historical, h800, shadow, sitecustomize):
        if not path.is_file():
            raise ValueError(f"required launcher path is missing: {path}")
    # Runtime still enforces the frozen edge-r2 scheduler hash before imports.
    digest = sha256(historical.read_bytes()).hexdigest()
    final_python_path = [str(code_root), str(target), str(repo)]
    return {
        "schema": "llada-gsm-launch-contract-v1", "arm": "mixedq", "dry_run": True,
        "gpu_started": False, "batch": args.batch,
        "measurement_count": formal_count(workload, args.batch),
        "workload": str(workload), "code_root": str(code_root), "output": str(_absolute(args.output)),
        "edge_r2_scheduler_sha256_observed": digest,
        "edge_r2_scheduler_sha256_runtime_expected": (
            "4df05a24e171805dbc4fd0b5dd4a68883d1a95da08c91194df88d453859ca070"),
        "shadow": {
            "module": "tools.mixedq_scheduler32", "target": str(shadow),
            "sitecustomize": str(sitecustomize),
            "sitecustomize_guard": "LLADA_GSM_MIXEDQ_SHADOW=1",
            "h800_prepends_code_root": True,
            "final_sys_path_before_sitecustomize": final_python_path,
            "effective_sys_path_after_sitecustomize": [str(target), *final_python_path[1:]],
            "effective_module": str(shadow),
        },
        "holder": {
            "module": "tools.mixedq_h800_screen.sh", "path": str(h800),
            "physical_gpu": args.gpu, "release_stop_and_restore": True,
            "uuid_verified": True, "foreign_process_guard": True,
        },
        "phase_gate": ["release.phase_gate", "measure"],
        "entry_env": {"MIXEDQ_ENTRY": "tools.mixedq_scheduler32"},
    }


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--arm", choices=("native", "mixedq"), required=True)
parser.add_argument("--workload", required=True)
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--output", required=True)
parser.add_argument("--batch", type=int, choices=BATCHES, required=True)
parser.add_argument("--gpu", type=int, choices=(0, 4), required=True)
parser.add_argument("--python")
parser.add_argument("--run-dir")
parser.add_argument("--code-root")
parser.add_argument("--mem-fraction-static", type=float, default=0.85)
parser.add_argument("--max-total-tokens", type=int)


def main() -> int:
    args = parser.parse_args()
    target = Path(__file__).resolve().parent
    repo = target.parent.parent
    if args.arm == "native":
        if not args.python:
            parser.error("--python is required for native")
        result = native(args, target, repo)
    else:
        if not args.code_root:
            parser.error("--code-root is required for mixedq")
        args.python = args.python or ""
        result = mixedq(args, target, repo)
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
