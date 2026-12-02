from types import SimpleNamespace

import pytest

from bdlm_serving.evaluation import scoring
from tools.mixedq_frozen_eval import CAP, evaluate, gemma_case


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
