from importlib import import_module

import pytest


audit = import_module("experiments.sdar-serving.mixedq_fifo_summary")


@pytest.mark.parametrize("fault", [None, "count", "eos", "order", "participations"])
def test_wave_audit_and_windows(fault):
    ids = ["a", "b", "c"]
    waves = [
        dict(active=["a", "b"], admitted=["a", "b"], completed=["a"],
             decoder_forwards=1, decoder_m2t=3, decoder_q=6, decoder_participations=2),
        dict(active=["b", "c"], admitted=["c"], completed=["b", "c"],
             decoder_forwards=1, decoder_m2t=2, decoder_q=4, decoder_participations=2),
    ]
    rows = [dict(rid=i, output_ids=[3, 151645], stop="eos", committed_tokens=1,
                 decoder_forwards=f, decoder_q=q, decoder_m2t=m)
            for i, f, q, m in zip(ids, [1, 2, 1], [2, 5, 3], [1, 2, 2])]
    p = dict(request_order=ids, results=rows, dispatches=waves, completed_requests=3,
             max_active_limit=2, decoder_forwards=2, decoder_query_rows=10,
             decoder_m2t=5, decoder_request_participations=4, committed_non_special_tokens=3,
             decoder_occupancy_histogram={"2": 2}, wall_seconds=2.)
    if fault == "count":
        waves[1]["decoder_m2t"] = 1
    elif fault == "order":
        waves[0]["admitted"].reverse()
    elif fault == "eos":
        rows[0]["output_ids"].reverse()
    elif fault == "participations":
        rows[0]["decoder_forwards"] += 1
    if fault:
        with pytest.raises(ValueError):
            audit.phase_stats(p, 2, ids, {151669, 151645, 151643})
    else:
        s = audit.phase_stats(p, 2, ids, {151669, 151645, 151643})
        assert (s["TPF"], s["q_per_forward"], s["tokens_per_second"]) == (2.5, 5, 1.5)
        assert s["windows"]["pending"]["full"] == 1
        assert s["windows"]["all_admitted"]["M2T"] == 2
