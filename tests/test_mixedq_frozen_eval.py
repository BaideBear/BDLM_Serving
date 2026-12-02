import hashlib
import json
from types import SimpleNamespace

import pytest

from bdlm_serving.evaluation import scoring
from tools.mixedq_frozen_eval import CAP, FixedArrival, evaluate, gemma_case, gemma_http_group


def test_gemma_generation_encoder_counts_only_toward_tpf(monkeypatch):
    task = dict(index=0, dataset="gsm8k", seed=17000, task_id="toy")
    trace = [dict(decoder_F=1, decoder_Q=64, q=64, offer=64, encoder_F=f, encoder_Q=f*256)
             for f in (1, 0)]
    request = dict(tokens=[10, 11, 1], trace=trace, offer=64, stop="eos")
    row = gemma_case(task, request, 64, {1})
    monkeypatch.setattr(scoring, "score", lambda text, task: {"correct": True})
    _, stats = evaluate([row], [task], SimpleNamespace(decode=lambda ids, **kw: ""), 1)
    assert row["N"] == 2
    assert stats["full90"]["mean_tpf"] == 2/3
    assert stats["full90"]["token_efficiency"] == 2/128
    with pytest.raises(ValueError, match="physical step bill"):
        gemma_case(task, dict(request, trace=[dict(trace[0], encoder_Q=0)]), 64, {1})


def test_short_cap_receipt_is_not_valid_terminal():
    task = dict(index=0, dataset="gsm8k", seed=17000)
    trace = [dict(decoder_F=1, decoder_Q=64, q=64, offer=64, encoder_F=0, encoder_Q=0)]
    with pytest.raises(ValueError, match="incomplete"):
        gemma_case(task, dict(tokens=[10]*(CAP-1), trace=trace, offer=64, stop="cap"), 64, set())


def test_gemma_http_checks_committed_ids_including_eos_before_scoring():
    def digest(ids):
        return hashlib.sha256(json.dumps(ids).encode()).hexdigest()

    task = dict(index=0, dataset="gsm8k", seed=17000)
    arrival = FixedArrival(0, "gsm8k", 0, 32, CAP)
    rid, prompt, tokens = arrival.rid, [5,6], [9,8,1]
    reply = dict(rid=rid, status=200, prompt=2, output=3, output_ids=tokens,
                 finish=dict(type="stop",matched=1),sent_ms=0,sent_ns=10,latency_ms=3)
    free = dict(request_rows=6,kv_slots=16384)
    pref = dict(rid=rid,q=2,seed=task["seed"],cap=CAP,prompt_ids_sha256=digest(prompt))
    group = dict(rid=rid,q=32,offer=32,encoder_f=0,encoder_q=0,parts=[dict(kind="head",q=32,k=34)])
    trace = [dict(kind="prefill",turn=10,requests=[pref]),
             dict(kind="decoder",turn=10,physical_f=4,encoder_inputs=[2],groups=[group],
                  terminal_ids_sha256={rid:digest(tokens)},finished=[rid],queued=[],pool=free,monotonic_ns=300)]
    kw = dict(capacity=free,first_wave=3,special={1},eos={1,50,106})
    rows, _, next_wave = gemma_http_group([task],[arrival],{0:prompt},[reply],trace,**kw)
    assert next_wave == 4 and rows[0]["output_ids"] == tokens and rows[0]["N"] == 2
    with pytest.raises(ValueError, match="differ from the committed"):
        gemma_http_group([task],[arrival],{0:prompt},[dict(reply,output_ids=[8,9,1])],trace,**kw)
