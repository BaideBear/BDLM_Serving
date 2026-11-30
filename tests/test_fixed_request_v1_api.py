from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from bdlm_serving.methods.t2t.fixed_request_v1 import run_fixed_request


MODEL = SimpleNamespace(generation_config=SimpleNamespace(pad_token_id=0))
TOK = SimpleNamespace(all_special_ids=(1, 2))
OFFERS = {"llada21": (4, 8, 16, 32, 64), "gemma": (32, 64, 128, 256, 512)}


class LLaDARequest:
    def __init__(self, events, tokens=(7, 8)):
        self.events, self.tokens = list(events), list(tokens)
        self.done = self.failed = False
        self.steps = 0

    def step(self):
        if not self.events:
            raise AssertionError("LLaDA request stepped after its script")
        self.steps += 1
        e = self.events.pop(0)
        if self.steps == 1 and e.get("raise"):
            raise RuntimeError("runtime failure")
        if not self.events:
            self.done = True
        return {k: v for k, v in e.items() if k != "raise"}


class GemmaRequest:
    def __init__(self, events, tokens=(7, 8), status="ready"):
        self.events, self.tokens, self.status = list(events), list(tokens), status
        self.steps = 0

    def step(self):
        if not self.events:
            raise AssertionError("Gemma request stepped after its script")
        self.steps += 1
        e = self.events.pop(0)
        if self.steps == 1 and e.get("raise"):
            raise RuntimeError("runtime failure")
        if not self.events:
            self.status = e.get("next_status", "done")
        return {k: v for k, v in e.items() if k not in ("raise", "next_status")}


def patch_request(monkeypatch, request):
    seen = {"open": 0, "entered": 0, "closed": 0}

    @contextmanager
    def context(model, seed):
        seen["entered"] += 1
        try:
            yield
        finally:
            seen["closed"] += 1

    def open_request(family, model, inputs, q, seed, cap):
        seen.update(family=family, inputs=inputs, q=q, seed=seed, cap=cap)
        seen["open"] += 1
        return request

    monkeypatch.setattr(
        "bdlm_serving.methods.t2t.fixed_request_v1._execution_context", context
    )
    monkeypatch.setattr(
        "bdlm_serving.methods.t2t.fixed_request_v1._open", open_request
    )
    return seen


def llada_event(q, width):
    return dict(F=1, q=width, offer=q, rows=list(range(width)))


def gemma_event(q, width, encoder_F=0):
    return dict(q=width, offer=q, positions=list(range(width)),
                decoder_F=1, decoder_Q=width,
                encoder_F=encoder_F, encoder_Q=256 * encoder_F)


@pytest.mark.parametrize("family,q", [(f, q) for f, qs in OFFERS.items() for q in qs])
def test_all_ten_valid_offers_open_one_request(monkeypatch, family, q):
    if family == "llada21":
        req = LLaDARequest([llada_event(q, q)])
    else:
        req = GemmaRequest([gemma_event(q, q)])
    seen = patch_request(monkeypatch, req)

    out = run_fixed_request(family, MODEL, {"prompt": family}, q=q, seed=17,
                            tokenizer=TOK, cap=256)

    assert seen["open"] == seen["entered"] == seen["closed"] == 1
    assert (seen["family"], seen["q"], seen["seed"], seen["cap"]) == (family, q, 17, 256)
    assert out == dict(output_ids=[7, 8], N=2, F=1, decoder_F=1,
                       decoder_Q=q, encoder_F=0, encoder_Q=0)


@pytest.mark.parametrize(
    "family,q",
    [("other", 32), ("llada21", True), ("llada21", 3), ("llada21", 65),
     ("gemma", True), ("gemma", 33), ("gemma", 513)],
)
def test_invalid_offers_reject_before_runtime(monkeypatch, family, q):
    seen = patch_request(monkeypatch, None)

    with pytest.raises(ValueError, match="registered fixed offer"):
        run_fixed_request(family, MODEL, {}, q=q, seed=1, tokenizer=TOK)

    assert seen["open"] == seen["entered"] == seen["closed"] == 0


@pytest.mark.parametrize(
    "family,q,change,match",
    [("llada21", 8, {"q": 9, "rows": list(range(9))}, "decoder projection"),
     ("llada21", 8, {"rows": list(range(7))}, "decoder projection"),
     ("gemma", 32, {"q": 33, "positions": list(range(33)),
                    "decoder_Q": 33}, "decoder projection"),
     ("gemma", 32, {"decoder_Q": 30}, "decoder or encoder bill"),
     ("gemma", 32, {"encoder_F": 1, "encoder_Q": 255}, "decoder or encoder bill")],
)
def test_inconsistent_rows_and_bills_fail_before_retry(monkeypatch, family, q, change, match):
    event = llada_event(q, q) if family == "llada21" else gemma_event(q, q)
    req = (LLaDARequest if family == "llada21" else GemmaRequest)([{**event, **change}])
    seen = patch_request(monkeypatch, req)

    with pytest.raises(RuntimeError, match=match):
        run_fixed_request(family, MODEL, {}, q=q, seed=7, tokenizer=TOK)

    assert req.steps == 1 and seen["open"] == seen["closed"] == 1


def test_llada_partial_widths_are_the_actual_projection_rows(monkeypatch):
    widths, q = (4, 4, 1), 4
    req = LLaDARequest([llada_event(q, n) for n in widths], tokens=range(9))
    seen = patch_request(monkeypatch, req)

    out = run_fixed_request("llada21", MODEL, [1, 2, 3], q=q, seed=2, tokenizer=TOK)

    assert req.steps == 3 and req.events == []
    assert (out["decoder_F"], out["decoder_Q"], out["F"]) == (3, 9, 3)
    assert (out["encoder_F"], out["encoder_Q"]) == (0, 0)
    assert seen["closed"] == 1


def test_gemma_F_counts_encoder_calls_and_decoder_Q_does_not(monkeypatch):
    q = 32
    widths = (30, 32, 31)
    encoders = (1, 0, 1)
    req = GemmaRequest([gemma_event(q, n, f) for n, f in zip(widths, encoders)],
                       tokens=range(20))
    patch_request(monkeypatch, req)

    out = run_fixed_request("gemma", MODEL, {"input_ids": [1]}, q=q, seed=3, tokenizer=TOK)

    assert (out["decoder_F"], out["decoder_Q"]) == (3, 93)
    assert (out["encoder_F"], out["encoder_Q"]) == (2, 512)
    assert out["F"] == 5


@pytest.mark.parametrize(
    "family,tokens,expected",
    [("llada21", [10, 156895, 156892, 11], 2),
     ("gemma", [10, 1, 50, 106, 0, 11, 2], 2)],
)
def test_EOS_mask_pad_and_special_ids_leave_N_but_keep_ids(monkeypatch, family, tokens, expected):
    if family == "llada21":
        req = LLaDARequest([llada_event(8, 8)], tokens=tokens)
    else:
        req = GemmaRequest([gemma_event(32, 32)], tokens=tokens)
    patch_request(monkeypatch, req)

    out = run_fixed_request(family, MODEL, {}, q=(8 if family == "llada21" else 32),
                            seed=4, tokenizer=TOK)

    assert out["output_ids"] == tokens and out["N"] == expected


@pytest.mark.parametrize("family", ("llada21", "gemma"))
def test_runtime_failure_propagates_without_retry_and_closes_context(monkeypatch, family):
    q = 8 if family == "llada21" else 32
    event = {**llada_event(q, q), "raise": True} if family == "llada21" else \
            {**gemma_event(q, q), "raise": True}
    req = (LLaDARequest if family == "llada21" else GemmaRequest)([event])
    seen = patch_request(monkeypatch, req)

    with pytest.raises(RuntimeError, match="runtime failure"):
        run_fixed_request(family, MODEL, {}, q=q, seed=5, tokenizer=TOK)

    assert req.steps == 1 and seen["open"] == 1 and seen["closed"] == 1


@pytest.mark.parametrize("family", ("llada21", "gemma"))
def test_done_and_bad_statuses_are_consistent_without_extra_work(monkeypatch, family):
    q = 8 if family == "llada21" else 32
    event = dict(llada_event(q, q)) if family == "llada21" else \
            dict(gemma_event(q, q), next_status="stranded")
    req = (LLaDARequest if family == "llada21" else GemmaRequest)([event])
    seen = patch_request(monkeypatch, req)

    if family == "llada21":
        req.failed = True
        with pytest.raises(RuntimeError, match="did not finish"):
            run_fixed_request(family, MODEL, {}, q=q, seed=6, tokenizer=TOK)
        assert req.steps == 0 and seen["open"] == seen["closed"] == 1
    else:
        with pytest.raises(RuntimeError, match="did not finish"):
            run_fixed_request(family, MODEL, {}, q=q, seed=6, tokenizer=TOK)
        assert req.steps == 1 and seen["open"] == 1 and seen["closed"] == 1
