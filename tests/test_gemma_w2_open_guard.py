import inspect
from types import SimpleNamespace

import pytest
import torch

from experiments.t2t.serving_slots.gemma_flow_w2_step import B, accepted_eos_in_head, suspended


def test_optional_open_follows_current_acceptance():
    mask = torch.zeros((1, B), dtype=torch.bool)
    arg = torch.zeros((1, B), dtype=torch.long)
    eos = torch.tensor([3, 5])
    arg[0, 9] = 5
    head = SimpleNamespace(age=1, done=False, previous=mask[0].clone(), arg=arg,
                           sampler=SimpleNamespace(accepted_token_mask=mask))
    assert not accepted_eos_in_head(head, eos)
    mask[0, 9] = True
    with pytest.raises(ValueError, match="current head draft"):
        accepted_eos_in_head(head, eos)
    head.previous = mask[0].clone()
    assert accepted_eos_in_head(head, eos)
    mask[0, 9] = False
    head.previous = mask[0].clone()
    assert not accepted_eos_in_head(head, eos)


def test_guard_is_opt_in_on_the_pinned_wave():
    for enabled in (False, True):
        wave = suspended(enabled)
        assert inspect.isgeneratorfunction(wave)
        assert ("_eos_in_head" in wave.__code__.co_names) is enabled
