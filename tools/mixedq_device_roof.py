"""Measure H800 BF16 GEMM and streaming bandwidth; probe NCU without privileges."""
import argparse
import json
import os
from pathlib import Path
import shutil
from statistics import median
import subprocess
import sys

import triton
import triton.language as tl


@triton.jit
def streaming(src, dst, COPY: tl.constexpr, TILE: tl.constexpr):
    i = tl.program_id(0)
    x = tl.load(src + i*TILE + tl.arange(0, TILE))
    if COPY:
        tl.store(dst + i*TILE + tl.arange(0, TILE), x)
    else:
        tl.store(dst+i, tl.sum(x, 0))


def workload(label):
    import torch

    if label.startswith("gemm"):
        n = int(label[4:])
        a, b, c = (torch.empty((n, n), device="cuda", dtype=torch.bfloat16) for _ in range(3))
        a.normal_()
        b.normal_()
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        return lambda: torch.mm(a, b, out=c), dict(n=n, useful_flops=2*n**3)
    if label not in ("read", "copy"):
        raise ValueError(label)
    n, tile = 2**27, 1024
    x = torch.ones(n, dtype=torch.float32, device="cuda")
    y = torch.empty(n if label == "copy" else n//tile, dtype=x.dtype, device=x.device)
    return (lambda: streaming[(n//tile,)](x, y, label == "copy", tile),
            dict(source_bytes=x.nbytes, dest_bytes=y.nbytes, logical_bytes=x.nbytes+y.nbytes))


def run(report, directory):
    import torch

    props = torch.cuda.get_device_properties(0)
    if torch.cuda.device_count() != 1 or "H800" not in props.name:
        raise ValueError("Need one guard-selected H800")
    report.update(gpu=props.name, uuid=str(props.uuid), torch=torch.__version__, measurements={},
                  warmup=15, repeats=51, l2_bytes=getattr(props, "L2_cache_size", None),
                  clock_and_power=subprocess.check_output(["nvidia-smi", "-i", os.environ["CUDA_VISIBLE_DEVICES"],
                      "--query-gpu=driver_version,clocks.max.sm,clocks.max.memory,power.limit",
                      "--format=csv,noheader"], text=True).strip())
    torch.manual_seed(112)
    for label in ("gemm2048", "gemm4096", "gemm6144", "gemm8192", "read", "copy"):
        fn, geometry = workload(label)
        for _ in range(report["warmup"]):
            fn()
        torch.cuda.synchronize()
        events = []
        for _ in range(report["repeats"]):
            begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            begin.record()
            fn()
            end.record()
            events.append((begin,end))
        torch.cuda.synchronize()
        ms = [a.elapsed_time(b) for a,b in events]
        t = median(ms)
        r = dict(geometry, raw_ms=ms, median_ms=t)
        if "useful_flops" in r:
            r["dense_BF16_TFLOPs"] = r["useful_flops"]/(t*1e9)
        else:
            r["logical_TBps"] = r["logical_bytes"]/(t*1e9)
        report["measurements"][label] = r
        print(label, t, flush=True)
        del fn
    ncu = shutil.which("ncu") or "/opt/nvidia/nsight-compute/2024.3.2/ncu"
    if not Path(ncu).is_file():
        report["counter_status"] = "ncu_not_found"
        return
    metrics = "gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum"
    report["ncu"] = subprocess.check_output([ncu, "--version"],text=True).strip()
    for label in ("copy", "read"):
        cmd = [ncu, "--profile-from-start", "off", "--kernel-name", "regex:streaming",
               "--launch-count", "1", "--csv", "--page", "raw", "--metrics", metrics,
               sys.executable, "-m", "tools.mixedq_device_roof", "counter-child", "--target", label]
        cp = subprocess.run(cmd, text=True, stderr=subprocess.STDOUT, stdout=subprocess.PIPE, timeout=90)
        log = directory / f"ncu-{label}.csv"
        with log.open("x") as f:
            f.write(cp.stdout)
        if "ERR_NVGPUCTRPERM" in cp.stdout:
            report["counter_status"] = "ERR_NVGPUCTRPERM"
            break
        if cp.returncode or "dram__bytes_read" not in cp.stdout:
            report["counter_status"] = "counter_probe_failed"
            break
    else:
        report["counter_status"] = "raw_csv_collected_verify_before_use"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("roof", "counter-child"))
    p.add_argument("--target", choices=("copy","read"))
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if a.mode == "counter-child":
        import torch
        fn, _ = workload(a.target)
        fn()
        torch.cuda.synchronize()
        with torch.cuda.profiler.profile():
            fn()
            torch.cuda.synchronize()
        return
    r = {}
    with a.out.open("x") as f:
        try:
            run(r, a.out.parent)
            r["status"] = "timed"
        except Exception as exc:
            r.update(status="failed", error=str(exc))
            raise
        finally:
            json.dump(r, f, allow_nan=False)


if __name__ == "__main__":
    main()
