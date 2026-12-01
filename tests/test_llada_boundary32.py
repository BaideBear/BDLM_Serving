import json

import pytest

from experiments.t2t.serving_slots.ordered_p.llada_boundary32 import (
    B, EOS, MASK, Law, RequestB, replay,
)


class Fill:
    def __init__(self, eos_at):
        self.eos_at = eos_at

    def project(self, rows, inputs, keys, end):
        n = len(rows)
        return dict(F=1, q=n, layer_physical_q=[n]*20, layer_kv_writes=[n]*20,
                    lm_head_q=n, visible_kv=end, expert_extra_calls=0), None

    def sample(self, logits, rows, sampled, old_ids, mask):
        return {p: EOS if p == self.eos_at else 7
                for p, old in zip(sampled, old_ids) if old == mask}


def tape(origin, cap, eos_at=None):
    prompt = [17]*origin
    req = RequestB(Fill(eos_at), prompt, cap=cap, arm="S", law=Law(1, 8),
                   mask_id=MASK, eos_ids=[EOS])
    while not req.done:
        req.step()
    report = req.report()
    report.update(failure=None, N=sum(t != EOS for t in req.tokens))
    return json.loads(json.dumps(report)), prompt


@pytest.mark.parametrize("origin,cap,eos,starts,ragged", [
    (32, 96, None, [64, 96], 0),     # Full first and final blocks; no post-cap grant.
    (35, 64, None, [64], 1),          # Short initial span and three-row final span.
    (35, 64, 63, [], 0),              # Already EOS in the preceding head.
    (35, 93, 64, [64], 0),            # Cold head generates EOS on its first physical call.
    (32, 32, None, [], 0),            # An aligned prompt is still not a paid boundary.
])
def test_only_post_retirement_cold_full_heads(origin, cap, eos, starts, ragged):
    stock, prompt = tape(origin, cap, eos)
    grants, short = replay(stock, prompt, cap)
    assert [p for _, p in grants] == starts and short == ragged


@pytest.mark.parametrize("field", ["sampled", "cold", "layer_kv_writes", "visible_kv"])
def test_same_total_bill_is_insufficient(field):
    stock, prompt = tape(32, 96)
    boundary = next(e for e in stock["trace"] if e["head_start"] == 64)
    if field in ("sampled", "cold"):
        boundary[field].pop()
    elif field == "layer_kv_writes":
        boundary[field][-1] -= 1
    else:
        boundary[field] -= 1
    with pytest.raises(RuntimeError, match="cold full|physical receipt"):
        replay(stock, prompt, 96)


def test_future_open_cannot_hide_in_bookkeeping(monkeypatch):
    stock, prompt = tape(32, 96)
    step = RequestB.step

    def leaky(req):
        e = step(req)
        if req.arm == "D" and e["phase"] == "open32":
            req.opened.add(req.head+B)
        return e

    monkeypatch.setattr(RequestB, "step", leaky)
    with pytest.raises(RuntimeError, match="leaked"):
        replay(stock, prompt, 96)


@pytest.mark.parametrize("field", ["output_ids", "prefill_Q", "ordinary_F"])
def test_reconstructed_output_and_bill(field):
    stock, prompt = tape(32, B)
    if field == "output_ids":
        stock[field][-1] = 13
    else:
        stock[field] += 1
    with pytest.raises(RuntimeError, match="bill drift|partition"):
        replay(stock, prompt, B)
