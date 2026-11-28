import pytest
import torch

from experiments.t2t.serving_slots.gemma_reject_kv_quarantine import (
    classify, close_refresh, compact, eligible,
)


def test_rejection_requires_both_states_false_and_real_noise_change():
    tape = classify(range(5), [False, True, False, True, False],
                   [False, False, True, True, False], [5]*5, [6, 7, 8, 9, 5])
    assert eligible(tape) == {0}


def test_compaction_removes_old_keys_and_values_at_every_layer():
    for layer in range(30):
        prefix = 2 + (layer % 3)
        k = torch.arange(prefix+4, dtype=torch.float32).view(1,1,-1,1)
        v = k+10
        mask = torch.ones(1,1,2,prefix+4,dtype=torch.bool)
        mask[...,0] = False
        k2,v2,m2,visible = compact(k,v,mask,live=(10,11,14,15),written=(11,15),hidden={10,15},prefix=prefix)
        assert visible == (11,14,15)
        ix = [*range(prefix), prefix+1, prefix+2, prefix+3]
        assert torch.equal(k2,k[...,ix,:])
        assert torch.equal(v2,v[...,ix,:])
        assert torch.equal(m2,mask[...,ix])
        query = torch.zeros(1,1,2,1)
        # A hidden old value can be arbitrary without affecting real attention.
        v[...,prefix,:] = 1e5
        out = torch.nn.functional.scaled_dot_product_attention(query,k2,v2,attn_mask=m2)
        assert torch.allclose(out, v[...,[i for i in ix if i],:].mean(dim=-2,keepdim=True))


def test_final_refresh_uses_only_remaining_capacity_and_never_spends_hard_seat():
    assert close_refresh({2,3,4,5},{8,9,10},4) == {2}
    assert close_refresh({2},{8,9,10},3) == set()
    with pytest.raises(RuntimeError):
        close_refresh({8},{8,9,10},4)
    with pytest.raises(RuntimeError):
        close_refresh({2},{8,9,10},2)


def test_compaction_rejects_corrupt_address_or_mask():
    k = torch.zeros(1,1,2,1)
    with pytest.raises(RuntimeError):
        compact(k,k,k,live=(10,12),written=(12,),hidden={10},prefix=0)
    with pytest.raises(RuntimeError):
        compact(k,k,k.bool().transpose(-1,-2),live=(10,12),written=(12,),hidden={99},prefix=0)
