import pytest

from experiments.t2t.serving_slots.response90.gemma_m0_pair import offer


@pytest.mark.parametrize("mode", ["head", "parked", "can_open", "resident"])
@pytest.mark.parametrize("missing", [0, 1, 128, 256])
def test_only_registered_interventions(mode, missing):
    legal = mode in {"can_open", "resident"}
    assert offer("joint", mode, missing) == (512 if legal else 256)
    assert offer("cap_m0", mode, missing) == (512 if legal and missing else 256)
    assert offer("head_only", mode, missing) == 256
