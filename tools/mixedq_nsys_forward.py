"""Reduce an NVTX decoder-forward capture to per-sample host and GPU timings."""

import argparse
import hashlib
import json
import sqlite3
from bisect import bisect_right
from collections import defaultdict
from pathlib import Path


def span_stats(activities):
    """Union of GPU intervals, including transfers, and the largest internal gap."""
    ordered = sorted(activities)
    start, end, prior = ordered[0]
    active = end-start
    largest_gap, gap_edges = 0, None
    for first, last, name in ordered[1:]:
        gap = max(0, first-end)
        if gap > largest_gap:
            largest_gap, gap_edges = gap, [prior, name]
        if last > end:
            active += last-max(first, end)
            end, prior = last, name
    return dict(gpu_span_ms=(end-start)/1e6, gpu_active_ms=active/1e6,
                gpu_internal_gap_ms=(end-start-active)/1e6, largest_gpu_gap_ms=largest_gap/1e6,
                largest_gpu_gap_edges=gap_edges, gpu_activities=len(ordered))


def summarize(database, receipt):
    raw = receipt.read_bytes()
    row, = map(json.loads, raw.splitlines())
    if row.get("timing_instrumentation") != "nsys_diagnostic":
        raise ValueError("expected a single sealed Nsight forward diagnostic")
    expected = {(route.rsplit("/", 1)[0], route.rsplit("/", 1)[1], i): ms
                for route, arm in row["arms"].items() if arm["status"] == "measured"
                for i, ms in enumerate(arm["samples_ms"])}

    with sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True) as db:
        names = dict(db.execute("SELECT id,value FROM StringIds"))
        tables = {name for name, in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        regions = defaultdict(list)
        records = {}
        for start, end, thread, text in db.execute(
            "SELECT n.start,n.end,n.globalTid,COALESCE(n.text,s.value) FROM NVTX_EVENTS n "
            "LEFT JOIN StringIds s ON n.textId=s.id "
            "WHERE n.end > n.start AND COALESCE(n.text,s.value) LIKE 'mixedq-forward|%' "
            "ORDER BY n.start"
        ):
            _, case, rep, route, arm = text.split("|")
            key = route, arm, int(rep)
            if case != row["case"] or key not in expected or key in records:
                raise ValueError(f"unexpected or duplicate NVTX forward: {text}")
            regions[thread].append((start, end, key))
            records[key] = dict(route=route, arm=arm, repeat=int(rep), event_ms=expected[key],
                                host_submit_ms=(end-start)/1e6)
        if records.keys() != expected.keys() or not records:
            raise ValueError("NVTX forwards do not reconcile with measured samples")
        starts = {thread: [start for start, _, _ in series] for thread, series in regions.items()}

        def enclosing_forward(thread, start, end):
            if thread not in starts:
                return None
            index = bisect_right(starts[thread], start)-1
            if index < 0:
                return None
            _, region_end, key = regions[thread][index]
            return key if end <= region_end else None

        for start, end, thread, phase in db.execute(
            "SELECT n.start,n.end,n.globalTid,COALESCE(n.text,s.value) FROM NVTX_EVENTS n "
            "LEFT JOIN StringIds s ON n.textId=s.id "
            "WHERE n.end > n.start AND COALESCE(n.text,s.value) LIKE 'mixedq-host|%'"
        ):
            key = enclosing_forward(thread, start, end)
            if key is None:
                raise ValueError(f"unexpected host NVTX phase outside a forward: {phase}")
            name = phase.split("|", 1)[1]
            phases = records[key].setdefault("host_phases_ms", {})
            if name in phases:
                raise ValueError(f"duplicate host phase in one forward: {phase}")
            phases[name] = (end-start)/1e6

        correlations = {}
        api_totals = defaultdict(lambda: defaultdict(float))
        api_max = {}
        for table in ("CUPTI_ACTIVITY_KIND_RUNTIME", "CUPTI_ACTIVITY_KIND_DRIVER"):
            if table not in tables:
                continue
            for start, end, thread, corr, name_id in db.execute(
                f"SELECT start,end,globalTid,correlationId,nameId FROM {table}"
            ):
                key = enclosing_forward(thread, start, end)
                if key is None:
                    continue
                owner = correlations.setdefault(corr, key)
                if owner != key:
                    raise ValueError(f"ambiguous CUDA correlation: {corr}")
                name, duration = names[name_id], (end-start)/1e6
                api_totals[key][name] += duration
                if duration > api_max.get(key, ("", 0))[1]:
                    api_max[key] = name, duration

        workloads = defaultdict(list)
        for kind in ("KERNEL", "MEMCPY", "MEMSET"):
            table = f"CUPTI_ACTIVITY_KIND_{kind}"
            if table not in tables:
                continue
            name_expr = "shortName" if kind == "KERNEL" else "NULL"
            for start, end, corr, name_id in db.execute(
                f"SELECT start,end,correlationId,{name_expr} FROM {table}"
            ):
                if corr in correlations:
                    workloads[correlations[corr]].append((start, end, names.get(name_id, kind)))
        if workloads.keys() != records.keys():
            raise ValueError("a timed forward has no correlated GPU activity")
        for key, record in records.items():
            record.update(span_stats(workloads[key]))
            record["slowest_host_cuda_calls"] = sorted(api_totals[key].items(),
                                                        key=lambda item: -item[1])[:5]
            record["longest_host_cuda_call"] = api_max.get(key)

    with database.open("rb") as trace:
        digest = hashlib.sha256()
        for chunk in iter(lambda: trace.read(1 << 20), b""):
            digest.update(chunk)
    return dict(run=receipt.resolve().parent.name, receipt_sha256=hashlib.sha256(raw).hexdigest(),
                sqlite_sha256=digest.hexdigest(), model=row["model"], case=row["case"],
                timing_scope="nsys_diagnostic", geometry_trace_sha256=row["source"]["trace_sha256"],
                samples=list(records.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.database, args.receipt), indent=2, allow_nan=False))
