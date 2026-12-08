"""Continue a running LLaDA native lane with paired Mixed-Q and later datasets."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

from release.benchmark_queue import measurement_count

BATCHES = (16, 32, 64, 128, 256)


def read(path):
    return json.loads(path.read_bytes())


def check_native(path, manifest, batch, gpu, workload):
    handoff = read(path / "handoff.json")
    cmd = handoff["command"]
    if not (handoff["gpu"] == gpu and handoff["holder_restored"]
            and Path(cmd[cmd.index("--workload") + 1]) == workload):
        raise ValueError(f"wrong workload or incomplete handoff: {path}")
    if handoff["exit_code"] != 0:
        log = (path / "run.log").read_text(errors="replace")
        if "OutOfMemoryError" in log or "CUDA out of memory" in log:
            return
        raise ValueError(f"native failed: {path}")
    out = path / "native-gsm"
    d = read(out / "summary.json")
    if not (read(out / "receipt.json")["status"] == d["status"] == "complete"
            and d["batch"] == batch and d["arm"] == "native"
            and d["manifest_samples_sha256"] == manifest["samples_sha256"]
            and d["measurement_count"] == measurement_count(manifest["count"], batch)
            and (out / "outputs.jsonl").stat().st_size):
        raise ValueError(f"incomplete native export: {out}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "manifests", "sealed-root", "runtime", "checkpoint"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--gpu", choices=(0, 4), type=int, required=True)
    p.add_argument("--after-pid", type=int, required=True)
    p.add_argument("--task", choices=("mbpp", "ifeval"),
                   help="Run one new dataset lane without replaying completed datasets")
    a = p.parse_args()
    root = a.root.resolve(strict=True)
    code = root / "code"
    first = root / "humaneval-native"
    proc = Path("/proc", str(a.after_pid), "cmdline")
    while proc.exists():
        try:
            argv = proc.read_bytes().split(b"\0")
        except FileNotFoundError:
            break
        if os.fsencode(first) not in argv or str(a.gpu).encode() not in argv:
            break
        time.sleep(3)

    env = dict(os.environ, SDAR_RUNTIME=str(a.runtime),
               LLADA_GSM_MIXEDQ_CODE_ROOT=str(a.sealed_root))
    for task in ((a.task,) if a.task else ("humaneval", "mbpp", "ifeval")):
        workload = (a.manifests / f"{task}.json").resolve(strict=True)
        manifest = read(workload)
        if manifest["task"] != task:
            raise ValueError(f"wrong dataset: {workload}")
        env["GSM_WORKLOAD"] = str(workload)
        native = root / f"{task}-native"
        if native != first:
            with (root / f"{task}-native.log").open("x") as log:
                subprocess.run(["bash", "release/llada_gsm/native_lane.sh", str(a.gpu),
                                str(native), *map(str, BATCHES)], cwd=code, env=env,
                               stdout=log, stderr=subprocess.STDOUT, check=True)
        for b in BATCHES:
            check_native(native / f"bs{b}", manifest, b, a.gpu, workload)
        mixed = root / f"{task}-mixedq"
        mixed.mkdir(mode=0o700)
        for b in BATCHES:
            dest = mixed / f"bs{b}"
            with (mixed / f"bs{b}.log").open("x") as log:
                rc = subprocess.run(["bash", "release/llada_gsm/run.sh", "--arm", "mixedq",
                                     "--gpu", str(a.gpu), "--batch", str(b), "--workload",
                                     str(workload), "--checkpoint", str(a.checkpoint),
                                     "--output", str(dest)], cwd=code, env=env,
                                    stdout=log, stderr=subprocess.STDOUT).returncode
            inner = dest / f"b{b}"
            log = (mixed / f"bs{b}.log").read_text(errors="replace")
            if "restored holder " not in log or rc == 92:
                raise ValueError(f"unverified GPU restoration: {dest}")
            if rc:
                detail = (inner / f"{b}.log").read_text(errors="replace")
                if "OutOfMemoryError" in detail or "CUDA out of memory" in detail:
                    print(f"{task} mixedq BS{b}: OOM", flush=True)
                    continue
                raise RuntimeError(f"mixedq failed: {dest}")
            out = inner / f"n{b}"
            summary = read(out / "summary.json")
            audit = summary["_llada_gsm_audit"]
            n = manifest["count"]
            if not (summary["status"] == "complete" and audit["batch"] == b
                    and audit["manifest_samples_sha256"] == manifest["samples_sha256"]
                    and audit["headroom_percent"] == 10 and audit["output_export"]["written"]
                    and audit["output_export"]["first_pass_rows"] == n
                    and audit["output_export"]["rows"] == measurement_count(n, b)
                    and (out / "outputs.jsonl").stat().st_size):
                raise ValueError(f"incomplete mixedq export: {out}")
            print(f"{task} mixedq BS{b}: complete", flush=True)


if __name__ == "__main__":
    main()
