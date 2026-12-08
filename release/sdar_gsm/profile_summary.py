"""Summarize diagnostic waves and attribute CUDA kernels by their launch."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean, median


def kernels(path):
    events = json.loads(path.read_text())["traceEvents"]
    regions = [x for x in events if x.get("cat") == "user_annotation"]
    calls = {x["args"]["correlation"]: x for x in events
             if x.get("cat") in ("cuda_runtime", "cuda_driver") and "correlation" in x.get("args", {})}
    times, counts = Counter(), Counter()
    for x in events:
        if x.get("cat") != "kernel":
            continue
        call = calls.get(x["args"]["correlation"])
        parents = sorted((r for r in regions if call and r["tid"] == call["tid"]
                          and r["ts"] <= call["ts"] < r["ts"] + r["dur"]), key=lambda r: -r["dur"])
        scope = "/".join(r["name"] for r in parents) or "unattributed"
        times[scope] += x["dur"] / 1000
        counts[scope] += 1
    return {k: {"launches": counts[k], "kernel_ms": round(ms, 3)} for k, ms in times.most_common()}


def summarize(path):
    waves = json.loads((path / "waves.json").read_text())
    result = {"waves": len(waves)}
    for name, incoming in (("decode", 0), ("refill", 1)):
        sample = [x for x in waves if x["n"] == 16 and x["incoming"] == incoming and not x["trace"]]
        result[name] = {
            "n": len(sample), "wall_ms_median": median(x["wall_ms"] for x in sample),
            "wall_ms_mean": mean(x["wall_ms"] for x in sample),
            "exclusive_host_ms_mean": {k: mean(x["exclusive_ms"].get(k, 0) for x in sample)
                                       for k in sorted(set().union(*(x["exclusive_ms"] for x in sample)))},
            "traced_wave": next((x for x in waves if x["trace"] and x["incoming"] == incoming), None),
            "kernels": kernels(path / (name + ".trace.json"))}
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("probe", type=Path)
    print(json.dumps(summarize(p.parse_args().probe), indent=2))
