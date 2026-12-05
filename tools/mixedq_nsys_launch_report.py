"""Attribute prompt model time in an Nsight SQLite or PyTorch Chrome trace."""
import argparse
import json
from pathlib import Path
import sqlite3


def merged(intervals, start, end):
    result = []
    for lo, hi in sorted((max(start, a), min(end, b)) for a, b in intervals if a < end and b > start):
        if hi <= lo:
            continue
        if result and result[-1][1] >= lo:
            result[-1] = result[-1][0], max(result[-1][1], hi)
        else:
            result.append((lo, hi))
    return result


def gaps(intervals, start, end):
    before = start
    for lo, hi in intervals:
        if before < lo:
            yield before, lo
        before = hi
    if before < end:
        yield before, end


def read_trace(db, limit):
    tables = {name for name, in db.execute("select name from sqlite_master where type='table'")}
    labels = []
    if "NVTX_EVENTS" in tables:
        labels = db.execute("""
            select e.start,e.end,e.globalTid,coalesce(e.text,s.value)
            from NVTX_EVENTS e left join StringIds s on s.id=e.textId
            where coalesce(e.text,s.value) like 'mixedq-%'
            order by e.start
        """).fetchall()
    wave_by_thread, spans, result = {}, [], []
    for start, end, tid, label in labels:
        if label.startswith("mixedq-wave|"):
            wave_by_thread[tid] = int(label.split("|", 1)[1])
        elif tid in wave_by_thread and label == "mixedq-host|prompt_model":
            spans.append((start, end, tid, label, wave_by_thread[tid]))
    if not labels:
        raise ValueError("export has no NVTX events; prompt/wave attribution is unavailable")
    for start, end, tid, label, wave in spans:
        if label != "mixedq-host|prompt_model" or end is None or end <= start:
            continue
        runtime = db.execute("""
            select r.start,r.end,s.value from CUPTI_ACTIVITY_KIND_RUNTIME r
            join StringIds s on s.id=r.nameId where r.globalTid=? and r.start<? and r.end>?
        """, (tid, end, start)).fetchall()
        gpu = []
        for kind in ("KERNEL", "MEMCPY", "MEMSET"):
            table = f"CUPTI_ACTIVITY_KIND_{kind}"
            if table in tables:
                gpu.extend(db.execute(
                    f"select start,end from {table} where start<? and end>?", (end, start)))
        result.append(summarize(wave, start, end, gpu, runtime))
    if not result:
        raise ValueError("export is missing prompt ranges or matching wave marks")
    return dict(source="nvtx", prompt_ranges=len(result),
                longest=sorted(result, key=lambda r: r["model_wall_ms"], reverse=True)[:limit])


def summarize(wave, start, end, gpu, runtime):
    device = merged(gpu, start, end)
    idle = max(gaps(device, start, end), key=lambda span: span[1]-span[0], default=(start, start))
    coverage = merged(((a, b) for a, b, _ in runtime), *idle)
    api = sorted(((min(b, end)-max(a, start), name)
                  for a, b, name in runtime if a < end and b > start), reverse=True)
    gap_api = sorted(((min(b, idle[1])-max(a, idle[0]), name)
                      for a, b, name in runtime if a < idle[1] and b > idle[0]), reverse=True)
    return dict(wave=wave, model_wall_ms=(end-start)/1e6,
                active_cuda_ms=sum(b-a for a, b in device)/1e6,
                longest_no_traced_cuda_ms=(idle[1]-idle[0])/1e6,
                cuda_api_over_longest_gap_ms=sum(b-a for a, b in coverage)/1e6,
                top_cuda_api_ms=[(name, ns/1e6) for ns, name in api[:3]],
                top_cuda_api_in_gap_ms=[(name, ns/1e6) for ns, name in gap_api[:3]])


def read_chrome(trace, limit):
    labels, gpu, runtime = [], [], {}
    for event in trace["traceEvents"]:
        if event.get("ph") != "X":
            continue
        name, category = event["name"], event.get("cat")
        start = round(1000 * event["ts"])
        end = start + round(1000 * event["dur"])
        if category in {"kernel", "gpu_memcpy", "gpu_memset"}:
            gpu.append((start, end))
        elif category in {"cuda_runtime", "cuda_driver", "cuda_sync"}:
            runtime.setdefault((event["pid"], event["tid"]), []).append((start, end, name))
        elif name.startswith("mixedq-"):
            labels.append((start, end, (event["pid"], event["tid"]), name))
    if not gpu or not runtime:
        raise ValueError("Chrome trace lacks CUDA activity or CPU launch events")
    result, wave_by_thread = [], {}
    for start, end, thread, name in sorted(labels):
        if name.startswith("mixedq-wave|"):
            wave_by_thread[thread] = int(name.split("|", 1)[1])
        elif name == "mixedq-host|prompt_model" and end > start and thread in wave_by_thread:
            result.append(summarize(wave_by_thread[thread], start, end, gpu, runtime.get(thread, [])))
    if not result:
        raise ValueError("Chrome trace lacks prompt phases with wave markers")
    return dict(source="torch_profiler", prompt_ranges=len(result),
                longest=sorted(result, key=lambda row: row["model_wall_ms"], reverse=True)[:limit])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace_file", type=Path)
    parser.add_argument("--chrome", action="store_true")
    parser.add_argument("--limit", type=int, default=5)
    args = parser.parse_args()
    if args.chrome:
        with args.trace_file.open(encoding="utf-8") as stream:
            result = read_chrome(json.load(stream), args.limit)
    else:
        with sqlite3.connect(f"{args.trace_file.resolve().as_uri()}?mode=ro", uri=True) as db:
            result = read_trace(db, args.limit)
    print(json.dumps(result, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
