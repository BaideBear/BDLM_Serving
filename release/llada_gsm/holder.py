"""Native LLaDA wrapper for the registered n164 H800 holder.

This does not replace the holder.  It extends the existing
``experiments/sdar-serving/gpu_handoff.py`` entry table in-process, inheriting
its lock acquisition, UUID match, foreign-process watch, child termination and
restore logic.  Mixed-Q does not use this wrapper because the historical
``tools/mixedq_h800_screen.sh`` already owns the same holder lifecycle.
"""
from __future__ import annotations

import importlib
import os
from pathlib import Path
from typing import Any

MODULE = "release.llada_gsm.cli"


def install_entry(handoff: Any) -> None:
    handoff.ENTRIES["llada-gsm-native"] = MODULE
    original_child_args = handoff.child_args

    def child_args(kind: str, gpu: int, run: Path, args: list[str]):
        if kind != "llada-gsm-native":
            return original_child_args(kind, gpu, run, args)
        protected = {"--gpu", "--device", "--allow-gpu", "--output", "--mode", "--arm"}
        for arg in args:
            if arg.split("=", 1)[0] in protected:
                raise ValueError(f"{arg} is owned by the LLaDA GSM holder guard")
        return [
            "-B", "-u", "-m", MODULE, *args,
            "--mode", "run", "--arm", "native", "--allow-gpu",
            "--output", str(run / "native-gsm"),
            "--gpu", str(gpu), "--gpu-uuid", handoff.UUID[gpu],
        ]

    handoff.child_args = child_args


def contract(gpu: int, run_dir: str | Path, python: str, child_args: list[str]) -> dict:
    handoff = importlib.import_module("experiments.sdar-serving.gpu_handoff")
    if gpu not in handoff.UUID:
        raise ValueError("native LLaDA requires registered physical GPU 0 or 4")
    if not os.path.isabs(python) or not os.path.exists(python):
        raise ValueError("native child interpreter must be an absolute existing path")
    return {
        "schema": "llada-gsm-native-holder-contract-v1",
        "holder": {
            "python": handoff.HOLDER_PY,
            "state": str(handoff.HOLDER / "state"),
            "physical_gpu": gpu,
            "uuid": handoff.UUID[gpu],
            "child_inherits_fd": "SDAR_HOLDER_FD",
            "foreign_process_watch": True,
            "restore_on_exit": True,
        },
        "run_dir": str(Path(run_dir)),
        "child_interpreter": str(python),
        "child_module_args": child_args,
        "phase_gate": "release.phase_gate measure wraps this holder process",
        "gpu_started_in_contract": False,
    }


def main(argv=None) -> None:
    import sys
    handoff = importlib.import_module("experiments.sdar-serving.gpu_handoff")
    install_entry(handoff)
    handoff.main(["llada-gsm-native", *(sys.argv[1:] if argv is None else argv)])


if __name__ == "__main__":
    main()
