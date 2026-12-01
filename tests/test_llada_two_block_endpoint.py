from copy import deepcopy

import pytest

from tools.llada_two_block_endpoint import geometry


def example():
    slot = {"ids": [0]*32, "new": [1]*32}
    return {"upstream_sources": {"block_size": 32, "window": 2},
            "layers": [[96, 32, 64] for _ in range(20)],
            "events": [{"q_tokens": 96}, *[{"absolute_positions": list(range(96, 96+w)),
                       "q_tokens": w, "physical_forwards": 1, "physical_layer_attention_calls": 20}
                       for w in (32, 64)]],
            "ticks": [{"head": 96, "right": n+3, "commit": 3, "open": n,
                       "slots": [slot]*n, "physical_width": 32*n} for n in (1, 2)],
            "calls": [{}, *[{"batch": 1, "physical_rows": w} for w in (32, 64)]]}


def test_reject_wrong_block_width_even_with_unchanged_bill():
    row = example()
    assert geometry(row)["dual_F"] == 1 and geometry(row)["decoder_Q"] == 96
    row["upstream_sources"] = {"block_size": 64, "window": 1}
    with pytest.raises(ValueError, match="B32"):
        geometry(row)


def test_crosscheck_positions_and_every_layer():
    row = example()
    bad = deepcopy(row)
    bad["events"][2]["absolute_positions"][-1] -= 1
    with pytest.raises(ValueError, match="absolute"):
        geometry(bad)
    row["layers"][19][-1] = 32
    with pytest.raises(ValueError, match="projection"):
        geometry(row)
