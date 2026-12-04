from types import SimpleNamespace

import pytest

from bdlm_serving.runtime.mixedq_scheduler import BUDGET_FIELD, MixedQScheduler, _QueueDriver


def request(q, **changes):
    values = dict(max_new_tokens=64, custom_params={BUDGET_FIELD: q}, n=1, top_k=1, top_p=1,
                  temperature=1, min_p=0, frequency_penalty=0, presence_penalty=0,
                  repetition_penalty=1, stop_strs=[], stop_regex_strs=[], stop_token_ids=None,
                  min_new_tokens=0, ignore_eos=False, logit_bias=None)
    params = SimpleNamespace(**{**values, **changes})
    return SimpleNamespace(rid="case", origin_input_ids=[1, 2, 3], sampling_params=params,
                           return_logprob=False, stream=False, grammar=None, lora_id=None,
                           multimodal_inputs=None, input_embeds=None,
                           custom_logit_processor=None, return_hidden_states=False)


@pytest.fixture
def scheduler():
    obj = MixedQScheduler.__new__(MixedQScheduler)
    obj.driver = SimpleNamespace(vocab=160000)
    return obj


def test_distinct_ingress_budgets_feed_same_frozen_state(scheduler):
    for q in (4, 8, 16, 32, 64):
        state = scheduler._request(request(q))
        assert state.spec.q == q
        assert scheduler._credit(state) == 67
        assert state.ctrl is None


@pytest.mark.parametrize("q", [True, 0, 6, 65, "8"])
def test_unregistered_budget_rejected_before_allocating(scheduler, q):
    with pytest.raises(ValueError):
        scheduler._request(request(q))


def test_alternative_sampling_cannot_silently_override_frozen_algorithm(scheduler):
    with pytest.raises(ValueError, match="final-only greedy"):
        scheduler._request(request(8, top_k=2))
    with pytest.raises(ValueError, match="final-only greedy"):
        scheduler._request(request(8, min_new_tokens=3))


def test_native_req_backreference_is_accepted(scheduler):
    req = request(8)
    req.sampling_params.custom_params["__req__"] = req
    assert scheduler._request(req).spec.q == 8
    req.sampling_params.custom_params["unknown"] = True
    with pytest.raises(ValueError, match="supported custom parameter"):
        scheduler._request(req)


def test_live_scheduler_selects_opt_in_runtime_options(monkeypatch):
    runner = SimpleNamespace(req_to_token_pool=object(), token_to_kv_pool_allocator=object())
    config = SimpleNamespace(to_dict=lambda: {"vocab_size": 160000, "num_hidden_layers": 1})
    scheduler = SimpleNamespace(tp_worker=SimpleNamespace(model_runner=runner),
                                model_config=SimpleNamespace(hf_config=config))
    monkeypatch.delenv("BDLM_MIXEDQ_SETWISE_SLOT_CHECKS", raising=False)
    monkeypatch.delenv("BDLM_MIXEDQ_PREFILL_MAX_REQUESTS", raising=False)
    monkeypatch.delenv("BDLM_MIXEDQ_REUSE_PROJECTION_PREFIX", raising=False)
    monkeypatch.delenv("BDLM_MIXEDQ_DIRECT_PROJECTION_ROWS", raising=False)
    monkeypatch.delenv("BDLM_MIXEDQ_REUSE_PAID_PREFIX", raising=False)
    default = _QueueDriver(scheduler, "flashinfer_fa2", {})
    assert not default.setwise_slot_checks
    assert default.prefill_max_requests is None
    assert not default.reuse_projection_prefix and not default.direct_projection_rows
    assert not default.reuse_paid_prefix
    monkeypatch.setenv("BDLM_MIXEDQ_SETWISE_SLOT_CHECKS", "1")
    monkeypatch.setenv("BDLM_MIXEDQ_PREFILL_MAX_REQUESTS", "32")
    monkeypatch.setenv("BDLM_MIXEDQ_REUSE_PROJECTION_PREFIX", "1")
    monkeypatch.setenv("BDLM_MIXEDQ_DIRECT_PROJECTION_ROWS", "1")
    monkeypatch.setenv("BDLM_MIXEDQ_REUSE_PAID_PREFIX", "1")
    enabled = _QueueDriver(scheduler, "flashinfer_fa2", {})
    assert enabled.setwise_slot_checks
    assert enabled.prefill_max_requests == 32
    assert enabled.reuse_projection_prefix and enabled.direct_projection_rows
    assert enabled.reuse_paid_prefix
