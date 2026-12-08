"""Launch the GSM8K entry under the registered SDAR GPU lease.

The repository's ``gpu_handoff`` owns the lease, subreaper and restoration
logic.  Its entry table is intentionally small; this wrapper extends that table
for the two GSM8K arms without editing the historical module.
"""
from __future__ import annotations

import importlib
import os
import sys


def main(argv=None) -> None:
    handoff = importlib.import_module("experiments.sdar-serving.gpu_handoff")

    arm_by_kind = {
        "sdar-gsm-native": "native",
        "sdar-gsm-mixedq": "mixedq",
    }
    handoff.ENTRIES.update({kind: "release.sdar_gsm.cli" for kind in arm_by_kind})
    original_child_args = handoff.child_args

    def child_args(kind, gpu, run, args):
        if kind not in arm_by_kind:
            return original_child_args(kind, gpu, run, args)
        protected = {"--gpu", "--device", "--allow-gpu", "--output", "--mode", "--arm"}
        for arg in args:
            if arg.split("=", 1)[0] in protected:
                raise ValueError(f"{arg} is owned by the GSM8K guard")
        target = run / "sdar-gsm"
        return [
            "-B", "-u", "-m", "release.sdar_gsm.cli",
            *args,
            "--mode", "run",
            "--arm", arm_by_kind[kind],
            "--allow-gpu",
            "--output", str(target),
            "--gpu", str(gpu),
        ]

    handoff.child_args = child_args
    # The registered n164 holder publishes progress every two seconds.
    interval = 2.5 if os.getenv("BDLM_FIXED_Q_ARM") else 1.0
    handoff.main(argv, holder_interval=interval)


if __name__ == "__main__":
    main()
