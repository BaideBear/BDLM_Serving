"""Continue the registered n164 SDAR lane on the same GPU; never retry a run."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time


BATCHES = (16, 32, 64, 128, 256)


def check_lane(root, task, arm, gpu):
    for batch in BATCHES:
        path = root / f"{task}-{arm}" / f"bs{batch}"
        handoff = json.loads((path / "handoff.json").read_bytes())
        receipt = json.loads((path / "sdar-gsm/receipt.json").read_bytes())
        if (handoff.get("gpu") != gpu or not handoff.get("holder_restored")
                or receipt.get("batch") != batch or receipt.get("arm") != arm):
            raise ValueError(f"unverified handoff/identity: {path}")
        if receipt.get("status") == "failed" and "OutOfMemoryError" in receipt.get("error", ""):
            continue
        if not (receipt.get("status") == "complete" and handoff.get("exit_code") == 0
                and receipt["caliber"]["dataset"] == task and receipt.get("outputs_exported")
                and (path / "sdar-gsm/outputs.jsonl").stat().st_size):
            raise ValueError(f"unverified export: {path}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--gpu", type=int, required=True, choices=(0, 4))
    p.add_argument("--after-native-humaneval-pid", required=True, type=int)
    a = p.parse_args()
    root = a.root.resolve(strict=True)
    proc = Path("/proc") / str(a.after_native_humaneval_pid) / "cmdline"
    required = [b"native", str(a.gpu).encode(), os.fsencode(root / "humaneval-native")]
    while proc.exists():
        try:
            argv = proc.read_bytes().split(b"\0")
        except FileNotFoundError:
            break
        if not all(x in argv for x in required):
            break  # terminal state must still be established from all receipts
        time.sleep(3)
    for arm in ("native", "mixedq"):
        check_lane(root, "humaneval", arm, a.gpu)
    for task in ("mbpp", "ifeval"):
        for arm in ("mixedq", "native"):
            dest = root / f"{task}-{arm}"
            if dest.exists():
                raise FileExistsError(dest)
            env = dict(os.environ, GSM_WORKLOAD=str(root / "manifests" / f"{task}.json"))
            if arm == "native":
                env["SGLANG_FLASHINFER_WORKSPACE_SIZE"] = str(2 << 30)
            with (root / f"{task}-{arm}.log").open("x") as log:
                subprocess.run(["bash", str(root / "code/release/sdar_gsm/run_lane.sh"),
                                arm, str(a.gpu), str(dest), *map(str, BATCHES)],
                               check=True, stdout=log, stderr=subprocess.STDOUT, env=env)
            check_lane(root, task, arm, a.gpu)


if __name__ == "__main__":
    main()
