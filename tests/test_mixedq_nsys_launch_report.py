import sqlite3

import pytest

from tools.mixedq_nsys_launch_report import read_chrome, read_trace


def test_trace_separates_cuda_gaps_and_api_waits():
    db = sqlite3.connect(":memory:")
    db.executescript("""
        create table NVTX_EVENTS(start, end, globalTid, text, textId);
        create table StringIds(id, value);
        create table CUPTI_ACTIVITY_KIND_RUNTIME(start, end, globalTid, nameId);
        create table CUPTI_ACTIVITY_KIND_KERNEL(start, end);
        create table CUPTI_ACTIVITY_KIND_MEMCPY(start, end);
        insert into StringIds values (1,'cudaLaunchKernel');
        insert into NVTX_EVENTS values (0,null,7,'mixedq-wave|37',null),
            (1000000,10000000,7,'mixedq-host|prompt_model',null);
        insert into CUPTI_ACTIVITY_KIND_RUNTIME values (3000000,6000000,7,1),
            (1000000,10000000,8,1);
        insert into CUPTI_ACTIVITY_KIND_KERNEL values (0,3000000),(7000000,9000000);
        insert into CUPTI_ACTIVITY_KIND_MEMCPY values (7000000,8000000);
    """)
    wave, = read_trace(db, 5)["longest"]
    assert wave["wave"] == 37
    assert wave["active_cuda_ms"] == 4
    assert wave["longest_no_traced_cuda_ms"] == 4
    assert wave["cuda_api_over_longest_gap_ms"] == 3
    assert wave["top_cuda_api_ms"] == [("cudaLaunchKernel", 3)]


def test_missing_nvtx_does_not_infer_attribution():
    with pytest.raises(ValueError, match="no NVTX events"):
        read_trace(sqlite3.connect(":memory:"), 5)


def test_chrome_attributes_the_longest_gpu_gap_to_the_host_thread():
    def event(name, category, ts, dur, pid=7, tid=13):
        return dict(ph="X", name=name, cat=category, ts=ts, dur=dur, pid=pid, tid=tid)

    trace = {"traceEvents": [
        event("mixedq-wave|1", "user_annotation", 1000, 1),
        event("mixedq-host|prompt_model", "user_annotation", 2000, 9000),
        event("compute", "kernel", 1000, 3000, pid=0, tid=1),
        event("compute", "kernel", 9000, 1500, pid=0, tid=1),
        event("cudaMalloc", "cuda_runtime", 4300, 4000),
        event("irrelevant thread", "cuda_runtime", 4500, 4400, tid=999),
    ]}
    row, = read_chrome(trace, 2)["longest"]
    assert row["wave"] == 1
    assert row["active_cuda_ms"] == 3.5
    assert row["longest_no_traced_cuda_ms"] == 5
    assert row["top_cuda_api_in_gap_ms"] == [("cudaMalloc", 4)]
