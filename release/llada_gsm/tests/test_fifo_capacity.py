import pytest

from release.llada_gsm.tools.mixedq_scheduler32 import fifo_slots


def test_finite_fifo_capacity_counts_repeats_and_block_rounding():
    prompts = [(0, range(1025)), (1, range(1)), (2, range(33))]
    assert fifo_slots(prompts, 2, 512, 32, 2) == 2144
    assert fifo_slots(prompts, 2, 512, 32, 4) == 3168
    with pytest.raises(ValueError, match="finite full-batch"):
        fifo_slots(prompts, 2, 512, 32, None)
