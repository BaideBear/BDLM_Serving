"""Small CPU fixtures for the max-live audit, including the physical-width gap."""

import copy
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest


SPEC = importlib.util.spec_from_file_location(
    "audit_optimus_max_live", Path(__file__).with_name("audit_optimus_max_live.py")
)
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


def fixture():
    rids = ["warm-0", "warm-1"]
    requests = [SimpleNamespace(rid=rid, seed=i + 10, max_new_tokens=4)
                for i, rid in enumerate(rids)]
    rows = []
    waves = []
    for i, rid in enumerate(rids):
        raw = [12, 106] if i == 0 else [12, 13, 14, 15]
        rows.append({
            "rid": rid, "phase": "warmup", "error": None, "cap_exact": True,
            "cap_hit": len(raw) == 4, "stream_semantics": "incremental",
            "raw_output_ids": raw, "raw_output_tokens": len(raw),
            "output_ids": [t for t in raw if t != 106],
            "output_tokens": len(raw) - (106 in raw),
            "delivery_audit": {
                "delivered_matches_filter": True, "raw_count_matches_ids": True,
                "delivered_recomputed": [t for t in raw if t != 106],
            },
            "decoder_forwards": 1, "decoder_q": 3, "m2t": 2,
            "encoder_q": 1, "encoder_calls": 1,
            "finish_reason": "eos" if i == 0 else "length",
            "arrival_ns": 10, "finish_ns": 20 + i,
        })
        waves.append({
            "groups": [{"rid": rid, "q": 3, "m2t": 2, "padded_q": 0,
                        "q_source": "single_request_wave"}],
            "rows_agree": True, "physical_forward": 1, "active": 1,
            "q": 3, "decoder_q": 3, "m2t": 2, "padded_q": 0,
            "encoder_q": 1, "encoder_calls": 1,
        })
    window = {
        "phase": "warmup", "started_ns": 5, "ended_ns": 30,
        "wall_seconds": 25 / 1e9, "seeds": dict(zip(rids, (10, 11))),
        "decoder_forwards": 2, "decoder_rows": 6, "m2t_total": 4,
        "encoder_forwards": 2, "encoder_rows": 2,
    }
    phase = {
        "phase": "warmup", "batch_size": 2, "planned": rids,
        "admitted": rids, "finished": rids[::-1], "requests": rows,
        "waves": waves, "client_dispatches": [
            {"admitted": rids, "completed": rids, "pending": 0,
             "active_before_wait": 2}
        ],
        "receipt": {"status": "complete", "separate": True, "phase": "warmup",
                    "rids": rids, "requests": 2, "oom": False},
        "reconciliation": {"ok": True, "problems": []},
        "fifo_admission_ok": True, "runner_errors": [], "m2t_complete": True,
        "gpu_started": True, "special_ids": [106],
        "hooks": {k: [] for k in ("forward_tap_errors", "batch_tap_errors",
                                "unmask_errors", "admission_errors")},
        "window": window, "phase_windows": [
            {**window, "ended_ns": None, "wall_seconds": None}
        ], "seeds": window["seeds"],
        "generation_stop_audit": {
            "stop_token_ids": [106], "streams_ending_in_eos": 1,
        },
        "physical_forwards": 2, "model_calls": 2, "physical_q_total": 6,
    }
    return phase, requests


def check(phase, requests):
    return audit.audit_phase(phase, requests, "warmup", 2, [106], {106})


def test_max_live_two_accepts_only_one_wide_physical_waves():
    phase, requests = fixture()
    summary = check(phase, requests)
    assert summary["max_live_dispatch"] == 2
    assert summary["max_live_timed"] == 2
    assert summary["physical_wave_peak"] == 1
    assert summary["physical_q"] == 6


@pytest.mark.parametrize("mutation", [
    lambda p: p["client_dispatches"][0].update(active_before_wait=1),
    lambda p: p["waves"][0]["groups"][0].update(q=4),
    lambda p: p["requests"][0].update(raw_output_ids=[106, 12]),
    lambda p: p["requests"][1].update(raw_output_ids=[12, 13, 14]),
    lambda p: p["requests"][0].update(output_ids=[12, 106]),
])
def test_rejects_live_q_eos_cap_and_filter_corruption(mutation):
    phase, requests = fixture()
    corrupt = copy.deepcopy(phase)
    mutation(corrupt)
    with pytest.raises(ValueError):
        check(corrupt, requests)
