from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
from integrations.optimus.t2t import finish_step, selected_edits


def test_selected_edits_use_ragged_request_offsets_and_exclude_prompt_and_mask():
    inputs = SimpleNamespace(
        processing_q_lens=torch.tensor([2, 3]), processing_indices=torch.tensor([0, 3, 1, 2, 3]),
        input_ids=torch.tensor([[1, 2, 3, 6], [4, 7, 9, 8]]),
        history_lengths=torch.tensor([0, 32]))
    proposals = torch.nn.functional.one_hot(torch.tensor([[2, 3, 6, 5, 1]]), 10).float() * 18
    dense, values = selected_edits(inputs, proposals, lambda x: x, torch.tensor([2, 34]), mask_id=9)
    assert dense.tolist() == [3, 7]
    assert values.tolist() == [3, 1]
    dense, values = selected_edits(inputs, proposals, lambda x: x, torch.tensor([2, 34]), mask_id=9,
                                   edit_allowed=torch.tensor([False, True]))
    assert dense.tolist() == [7]
    assert values.tolist() == [1]


def test_last_edit_blocks_delivery_even_when_the_old_head_was_complete():
    masked, unmasked, cached = 0, 1, 2
    before = torch.tensor([1, 1, 1, 1, 0, 1, 1, 0])
    prior_result = torch.tensor([2, 2, 2, 2, 1, 1, 1, 0])
    tokens = torch.tensor([5, 8, 7, 6, 3, 4, 5, 9])
    dirty, confirm, m2t = finish_step(before, tokens, prior_result, torch.tensor([1]),
                                      4, 2, 9, masked, unmasked, cached)
    assert dirty.nonzero().flatten().tolist() == [1]
    assert confirm.tolist() == [False, False]
    assert prior_result.tolist() == [1, 1, 1, 1, 1, 1, 1, 0]
    assert m2t.item() == 1

    before = prior_result.clone()
    dirty, confirm, m2t = finish_step(before, tokens, prior_result, torch.empty(0, dtype=torch.long),
                                      4, 2, 9, masked, unmasked, cached)
    assert not dirty.any()
    assert confirm.tolist() == [True, False]
    assert prior_result.tolist() == [2, 2, 2, 2, 1, 1, 1, 0]
    assert m2t.item() == 0
