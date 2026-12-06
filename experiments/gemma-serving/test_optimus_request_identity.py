from importlib import import_module
from types import SimpleNamespace as NS

import pytest

m = import_module("experiments.gemma-serving.optimus_request_identity")


class Maker:
    def create_model_inputs(self, messages, is_prefill):
        self.calls += 1
        self.last = NS(model_metas=[x.model_meta for x in messages],
                       processing_indices=self.selection, is_prefill=is_prefill)
        return self.last


def test_refill_reorder_repeat_and_no_selection_side_effect():
    maker = Maker()
    maker.calls, maker.selection = 0, object()
    a = NS(session_id=1, seq_id=55, model_meta={"dllm_processed_tokens": 9})
    b = NS(session_id=9, seq_id=56, model_meta=None)
    with m.identity_transport(maker):
        for order, prefill in (([b, a], True), ([a, b], False), ([a, b], False)):
            out = maker.create_model_inputs(order, prefill)
            assert out is maker.last and out.processing_indices is maker.selection
            assert m.read_identities(out.model_metas) == tuple((x.session_id, x.seq_id) for x in order)
        assert out.model_metas[0]["dllm_processed_tokens"] == 9
    assert maker.calls == 3 and "create_model_inputs" not in vars(maker)
    assert a.model_meta == {"dllm_processed_tokens": 9} and b.model_meta is None


def test_reject_wrong_owner_or_duplicate_before_mutation():
    a = NS(session_id=1, seq_id=55)
    for metas, messages in (([{m.KEY: (2, 55)}], [a]), ([None, None], [a, a]), ([], [a])):
        inputs = NS(model_metas=metas)
        with pytest.raises(ValueError):
            m.bind_identities(messages, inputs)
        assert inputs.model_metas is metas
