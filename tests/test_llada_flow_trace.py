import pytest
import torch
from transformers.cache_utils import DynamicCache

from bdlm_serving.methods.flowblock.control import TailCache
from bdlm_serving.runtime.batch import BatchCache
from experiments.t2t.serving_slots.response90 import llada_flow_trace as trace
from experiments.t2t.serving_slots.response90.llada_packed import PackedBank


def test_physical_ledger_counts_input_ids_embeds_and_branch_padding():
    class Fake(torch.nn.Module):
        def forward(self, *args, **kwargs):
            return None

    model = Fake()
    prefill = BatchCache([{"execution_cache": DynamicCache()}], 32, 32)
    mother = BatchCache([{"execution_cache": TailCache(torch.zeros(1, 2, 1, 1, 96, 1), 64)}], 64, 96)
    branch = PackedBank([], [], 64)
    with trace.physical_calls(model) as calls:
        model(torch.zeros(1, 32), position_ids=torch.zeros(1, 32),
              attention_mask=torch.zeros(1, 1, 32, 32), past_key_values=prefill)
        model(inputs_embeds=torch.zeros(1, 64, 2), position_ids=torch.zeros(1, 64),
              attention_mask=torch.zeros(1, 1, 64, 96), past_key_values=mother)
        model(input_ids=torch.zeros(5, 64), position_ids=torch.zeros(5, 64),
              attention_mask=torch.zeros(5, 1, 64, 64), past_key_values=branch)
        with pytest.raises(RuntimeError, match="unclassified checkpoint"):
            model(past_key_values=object())
    assert [(c["role"], c["rows"]) for c in calls] == [
        ("prefill", 32), ("mother", 64), ("branch", 320)]
    assert not model._forward_hooks


def test_formal_output_convention_keeps_first_generated_eos_only():
    assert trace.stock_output([9, 2, 3, 9, 9, 4], 2, 4, 9) == [3, 9]
    assert trace.stock_output([9, 2, 3, 4, 5, 9], 2, 3, 9) == [3, 4, 5]
    with pytest.raises(RuntimeError, match="neither generated EOS nor full cap"):
        trace.stock_output([9, 2, 3], 2, 4, 9)


def test_missing_terminal_forward_is_a_divergence_not_just_a_prefix():
    p, m, b = (dict(role=role, q=q, rows=rows)
               for role, q, rows in [("prefill", 32, 32), ("mother", 64, 64), ("branch", 32, 128)])
    ids = [1, 9]
    original = dict(calls=[p, m, m], ids=ids, N=1, termination="eos", provenance={})
    observed = dict(calls=[p, m, b, m], provenance={}, out=dict(
        output_ids=ids, output_sha256=trace.flow._output_hash(ids),
        N=1, F=2, Q=128, gen_len=2, termination="eos"))
    assert trace.compare(original, observed)["passed"]
    observed["calls"].pop()
    diff = trace.compare(original, observed)
    assert not diff["passed"] and diff["first_divergence"] == 1
    assert diff["output_equal"] and not diff["bill_equal"] and diff["branch_physical_Q"] == 128
