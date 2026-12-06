"""Native-response boundary tests without torch/CUDA or model generation."""
from importlib import import_module
from types import SimpleNamespace

import pytest

native = import_module("experiments.gemma-serving.native_acceptance")


class Bits:
    shape = (1, 256)

    def __init__(self, selected=()):
        self.selected = set(selected)

    def detach(self):
        return self

    def clone(self):
        return Bits(self.selected)

    def __invert__(self):
        return Bits(set(range(256)) - self.selected)

    def __and__(self, other):
        return Bits(self.selected & other.selected)

    def sum(self):
        return SimpleNamespace(item=lambda: len(self.selected))


def test_all_physical_positions_count_and_reacceptance_is_not_monotonic():
    assert native.mask_transition_count(None, Bits({0, 1, 255})) == 3
    assert native.mask_transition_count(Bits({0, 1}), Bits({1, 2})) == 1
    assert native.mask_transition_count(Bits({1, 2}), Bits({0, 1, 2})) == 1
    assert native.mask_transition_count(Bits(range(256)), Bits(range(256))) == 0
    # A new sampler/canvas starts from None, independent of the previous canvas.
    assert native.mask_transition_count(None, Bits({0, 1})) == 2


def test_observer_returns_identical_result_clones_before_mutation_restores_owner():
    result = object()

    class Model:
        def _denoising_step(self, *, sampler):
            sampler.accepted_token_mask.selected.discard(3)
            sampler.accepted_token_mask.selected.add(255)
            return result

    model, sampler, counts = Model(), SimpleNamespace(accepted_token_mask=Bits({3})), []
    original = model._denoising_step.__func__
    with native.observe_acceptance(model, lambda kw, n: counts.append(n)):
        assert model._denoising_step(sampler=sampler) is result
    assert counts == [1]  # cloned old mask, not an alias to the mutated sampler
    assert sampler.accepted_token_mask.selected == {255}
    assert "_denoising_step" not in vars(model)
    assert model._denoising_step.__func__ is original


def test_observer_restores_preexisting_instance_override_on_failure():
    model = SimpleNamespace()
    def fail(**kwargs):
        raise RuntimeError("sampler failed")
    model._denoising_step = fail
    with pytest.raises(RuntimeError, match="sampler failed"):
        with native.observe_acceptance(model, lambda kw, n: pytest.fail("counted a failed step")):
            model._denoising_step(sampler=SimpleNamespace(accepted_token_mask=None))
    assert model._denoising_step is fail


def test_wrong_width_rejected():
    wrong = Bits()
    wrong.shape = (1, 32)
    with pytest.raises(ValueError, match="B256"):
        native.mask_transition_count(None, wrong)
