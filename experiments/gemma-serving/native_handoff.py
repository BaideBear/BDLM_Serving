"""Run native_cli on H800-4 through the registered holder script, restoring it.

No unknown process is stopped. UUID, exclusive holder PID, fresh heartbeat and
advancing heartbeat iterations are checked before release and after restore.
Usage: python -m experiments.gemma-serving.native_handoff --receipt FRESH_DIR --
       --checkpoint ... --sglang-checkout ... --out ... --mode qualify
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HOLDER = "/data1/project_data/gx-megrez-20261122/gpu-holders/gpu-hold"


def _run(argv):
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    return subprocess.check_output(argv, text=True, env=env, timeout=30).strip()


def gpu_pids():
    output = _run(["nvidia-smi", "-i", "4", "--query-compute-apps=pid", "--format=csv,noheader,nounits"])
    return tuple(int(x) for x in output.splitlines() if x.strip())


def holder_snapshot():
    rows = json.loads(_run([HOLDER, "status", "4"]))
    row, = rows
    h = row.get("heartbeat") or {}
    instance = row.get("instance") or {}
    if (not row.get("running") or row.get("phase") != "running"
            or h.get("pid") != row.get("pid") or h.get("gpu_uuid") != instance.get("gpu_uuid")
            or not 0 <= time.time() - h.get("updated_at", 0) <= 15
            or gpu_pids() != (row["pid"],)):
        raise RuntimeError("GPU4 is not exclusively owned by a verified live holder")
    return row


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("native_cli arguments are required after --")
    args.receipt.mkdir(parents=True, exist_ok=False)
    first = holder_snapshot()
    time.sleep(0.3)
    second = holder_snapshot()
    if (first["pid"] != second["pid"]
            or second["heartbeat"]["iterations"] <= first["heartbeat"]["iterations"]):
        raise RuntimeError("holder identity/iteration check failed")
    uuid = second["instance"]["gpu_uuid"]
    actual = _run(["nvidia-smi", "-i", "4", "--query-gpu=uuid", "--format=csv,noheader"])
    if actual != uuid:
        raise RuntimeError("holder UUID differs from physical GPU4")
    (args.receipt / "before.json").write_text(json.dumps(second, indent=2))
    code = 2
    try:
        subprocess.run([HOLDER, "stop", "4"], check=True, timeout=30,
                       env={k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")})
        for _ in range(30):
            remaining = gpu_pids()
            if not remaining:
                break
            if remaining != (second["pid"],):
                raise RuntimeError(f"GPU4 acquired by another process: {remaining}")
            time.sleep(0.3)
        else:
            raise RuntimeError("holder PID did not leave GPU4")
        env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=uuid,
                   SGLANG_EXTERNAL_MODEL_PACKAGE="integrations.sglang")
        with (args.receipt / "run.log").open("w") as log:
            child = subprocess.Popen([sys.executable, "-u", "-m",
                                      "experiments.gemma-serving.native_cli", *command],
                                     stdout=log, stderr=subprocess.STDOUT, env=env)
            print(f"native child PID {child.pid}, GPU4 {uuid}", flush=True)
            code = child.wait()
        (args.receipt / "exit").write_text(str(code) + "\n")
    finally:
        # Never reclaim a card from any surviving/foreign compute process.
        for _ in range(30):
            remaining = gpu_pids()
            if not remaining:
                break
            time.sleep(0.3)
        if remaining:
            raise RuntimeError(f"cannot restore holder while GPU4 has compute processes: {remaining}")
        subprocess.run([HOLDER, "start", "4", "--timeout", "90"], check=True, timeout=100,
                       env={k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")})
        first = holder_snapshot()
        time.sleep(0.5)
        second = holder_snapshot()
        if (first["pid"] != second["pid"] or second["instance"]["gpu_uuid"] != uuid
                or second["heartbeat"]["iterations"] <= first["heartbeat"]["iterations"]):
            raise RuntimeError("restored holder did not pass identity/iteration checks")
        (args.receipt / "restored.json").write_text(json.dumps(second, indent=2))
        print(f"restored GPU4 holder {second['pid']}", flush=True)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
