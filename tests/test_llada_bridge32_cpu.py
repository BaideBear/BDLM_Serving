"""Exercise the real pinned W1 AST, packed cache and SDPA on a tiny CPU model."""
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers.cache_utils")

from experiments.t2t.serving_slots.ordered_p.llada_bridge32 import pair_gate, parent_gate
from experiments.t2t.serving_slots.ordered_p.llada_bridge32_cuda import measure
from experiments.t2t.serving_slots.ordered_p.llada_bridge32_run import gate_case


class Attention(torch.nn.Module):
    def __init__(self, i):
        super().__init__()
        self.layer_idx = i
        self.query_key_value = torch.nn.Identity()

    def forward(self, x, *, position_ids, attention_mask, past_key_value):
        q = self.query_key_value(x).unsqueeze(1)
        k, v = past_key_value.update(q, q, self.layer_idx)
        return torch.nn.functional.scaled_dot_product_attention(
            q, k, v, attn_mask=attention_mask).squeeze(1)


class Native(torch.nn.Module):
    device = torch.device("cpu")

    def __init__(self, *, trigger_eos=False, alternate_edits=False):
        super().__init__()
        self.trigger_eos, self.alternate_edits = trigger_eos, alternate_edits
        self.embedding = torch.nn.Embedding(10, 2)
        with torch.no_grad():
            self.embedding.weight[:, 0] = torch.arange(10)
            self.embedding.weight[:, 1] = 1.
        self.model = SimpleNamespace(
            layers=[SimpleNamespace(attention=Attention(i)) for i in range(20)],
            word_embeddings=self.embedding)

    def get_input_embeddings(self):
        return self.embedding

    def forward(self, *, inputs_embeds, position_ids, attention_mask, past_key_values, **_):
        bias = torch.zeros_like(attention_mask, dtype=inputs_embeds.dtype).masked_fill_(
            ~attention_mask, torch.finfo(inputs_embeds.dtype).min)
        active = inputs_embeds
        for item in self.model.layers:
            result = item.attention(active, position_ids=position_ids, attention_mask=bias,
                                    past_key_value=past_key_values)
            active = inputs_embeds + result*.01
        # Fresh head accepts the first 24; the next tick accepts the last 8.
        # Logits also read the attention result, so excluded KV matters to this test.
        family = (inputs_embeds[..., 0] == 2).sum() >= 1
        certain = (position_ids % 32 < 24) | family
        logits = active[..., 0, None]*.01 + torch.zeros((*position_ids.shape, 10))
        logits[..., 2] += certain*10.
        if self.trigger_eos and family:
            logits[..., 9] += (position_ids == 63)*20.
        if self.alternate_edits:
            logits[..., 3] += (inputs_embeds[..., 0] == 2)*20.
        return SimpleNamespace(logits=logits)

    def _sample_with_temperature_topk_topp(self, logits, **_):
        ids = logits.argmax(-1)
        return ids, logits.softmax(-1).gather(-1, ids[..., None]).squeeze(-1)


@pytest.fixture
def upstream():
    directory = Path(os.environ.get("LLADA_BRIDGE32_TEST_UPSTREAM", Path(__file__).resolve().parents[1] /
                     "third_party/FlowBlock/dInfer/python/dinfer/decoding"))
    if not (directory/"flowblock_packed.py").is_file():
        pytest.skip("Pinned stock W1 upstream not populated")
    return directory


def test_pinned_w1_cpu_real_projection(upstream):
    model = Native().eval()

    def run(arm, **kw):
        return measure(model, [1]*35, 0, 9, 4, 96, upstream, arm, cpu_fixture=True, **kw)

    archived = run("stock")
    reports, exposed = gate_case(run, dict(raw=archived), qualify=True)
    assert exposed and reports["L"]["promoted"] > 0 and reports["D"]["boundary_OPEN_F"] > 0
    assert reports["L"]["qualified_dirty_kv_perturbations"] > 0
    assert reports["S"]["physical_padding_Q"] > 0
    assert parent_gate(archived, run("S"), archived)
    assert all(r["residual_Q"] == 0 for r in reports.values())


def test_eos_discards_paid_speculation_without_delivering_tail(upstream):
    model = Native(trigger_eos=True).eval()
    s, l = [measure(model, [1]*32, 0, 9, 0, 70, upstream, arm, cpu_fixture=True)
            for arm in ("S", "L")]
    assert pair_gate(s, l)
    assert l["ids"] == s["ids"] and l["ids"][-1] == 9
    assert l["discarded"] == 1 and l["promoted"] == 0
    assert l["F"] == s["F"]+1 and l["Q"] == s["Q"]+32 == s["Q"]+l["discarded_tail_Q"]


def test_stock_post16_exhaustion_is_not_early_retirement(upstream):
    model = Native(alternate_edits=True).eval()
    stock, s = [measure(model, [1]*32, 0, 9, 0, 32, upstream, arm, cpu_fixture=True)
                for arm in ("stock", "S")]
    assert parent_gate(stock, s)
    assert s["post_edit_F"] == 17
    assert s["steps"][-1][0] == s["steps"][-1][1]
    assert s["steps"][-1][3:5] == [17, True]
